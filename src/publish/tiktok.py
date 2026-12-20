"""Official TikTok Content Posting API v2 adapter supporting Direct Post and Inbox/Drafts mode."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import httpx

from src.models import RenderedVideoRecord
from src.publish.base import PublishResult, Publisher, load_secret, redact_secrets, sha256_file

TIKTOK_API_BASE = "https://open.tiktokapis.com/v2"
TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}
TIKTOK_MAX_SINGLE_CHUNK_BYTES = 64 * 1024 * 1024  # 64 MiB official TikTok single-chunk max
TIKTOK_DEFAULT_CHUNK_BYTES = 10 * 1024 * 1024  # 10 MiB (strictly inside 5-64 MiB official range)


def _compute_tiktok_chunks(
    file_size: int,
    *,
    chunk_size_bytes: int = TIKTOK_DEFAULT_CHUNK_BYTES,
    max_single_chunk_bytes: int = TIKTOK_MAX_SINGLE_CHUNK_BYTES,
) -> tuple[int, int]:
    """Return (chunk_size, total_chunk_count) following TikTok Content Posting API v2 rules.

    TikTok rules:
    - Files <= 64 MiB may be uploaded as 1 chunk (chunk_size = video_size, total_chunk_count = 1).
    - Larger files use fixed chunk_size in [5 MiB, 64 MiB] with total_chunk_count = video_size // chunk_size
      (trailing remainder bytes are merged into the final chunk).
    """
    if file_size <= 0:
        return 0, 0
    if file_size <= max_single_chunk_bytes:
        return file_size, 1
    csize = max(1, min(chunk_size_bytes, file_size))
    count = max(1, file_size // csize)
    return csize, count


def _format_tiktok_caption(caption: str, hashtags: list[str]) -> str:
    base = caption.strip()
    base_lower = base.lower()
    tags = list(
        dict.fromkeys(
            [t.strip() if t.strip().startswith("#") else f"#{t.strip()}" for t in hashtags if t.strip()]
        )
    )
    missing = [t for t in tags if t.lower() not in base_lower]
    if missing:
        combined = f"{base} {' '.join(missing)}".strip()
    else:
        combined = base
    return combined[:2200]


class TikTokPublisher(Publisher):
    """Official TikTok Content Posting API v2 publisher (direct + inbox modes)."""

    platform = "tiktok"

    def __init__(
        self,
        *,
        access_token: str | None = None,
        open_id: str | None = None,
        post_mode: Literal["direct", "inbox"] = "direct",
        credentials_path: Path | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout_sec: float = 90.0,
        poll_interval_sec: float = 2.0,
        poll_timeout_sec: float = 60.0,
        max_poll_attempts: int = 120,
        max_retries: int = 3,
        retry_backoff_sec: float = 1.0,
        chunk_size_bytes: int = TIKTOK_DEFAULT_CHUNK_BYTES,
        max_single_chunk_bytes: int = TIKTOK_MAX_SINGLE_CHUNK_BYTES,
    ) -> None:
        self.access_token = access_token or load_secret(
            "TIKTOK_ACCESS_TOKEN", "tiktok_access_token", credentials_path
        )
        self.account_id = (
            open_id
            or load_secret("TIKTOK_OPEN_ID", "tiktok_open_id", credentials_path)
            or "default"
        )
        self.default_post_mode = post_mode
        self._transport = transport
        self.timeout_sec = timeout_sec
        self.poll_interval_sec = poll_interval_sec
        self.poll_timeout_sec = poll_timeout_sec
        self.max_poll_attempts = max(1, max_poll_attempts)
        self.max_retries = max(1, max_retries)
        self.retry_backoff_sec = retry_backoff_sec
        self.chunk_size_bytes = max(1, chunk_size_bytes)
        self.max_single_chunk_bytes = max(1, max_single_chunk_bytes)

    def validate_credentials(self) -> tuple[bool, list[str]]:
        if not self.access_token:
            return False, [
                "Missing TIKTOK_ACCESS_TOKEN (OAuth 2.0 token with video.publish or video.upload scope)."
            ]
        return True, []

    def _request_with_retry(
        self,
        client: httpx.Client,
        method: str,
        url: str,
        **kwargs: Any,
    ) -> httpx.Response:
        last_exc: Exception | None = None
        attempts = max(1, self.max_retries)
        for attempt in range(attempts):
            try:
                resp = client.request(method, url, **kwargs)
                if resp.status_code in TRANSIENT_HTTP_CODES and attempt + 1 < attempts:
                    if self.retry_backoff_sec > 0:
                        time.sleep(self.retry_backoff_sec * (2**attempt))
                    continue
                return resp
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt + 1 < attempts and self.retry_backoff_sec > 0:
                    time.sleep(self.retry_backoff_sec * (2**attempt))
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("TikTok API request failed after retries")

    def _fail(
        self,
        *,
        video_id: str,
        video_hash: str,
        dry_run: bool,
        schedule_iso: str | None,
        error: str,
        warnings: list[str] | None = None,
    ) -> PublishResult:
        return PublishResult(
            video_id=video_id,
            video_sha256=video_hash,
            platform=self.platform,
            account_id=self.account_id,
            status="failed",
            dry_run=dry_run,
            scheduled_at=schedule_iso,
            error=redact_secrets(error, self.access_token),
            warnings=warnings or [],
        )

    def schedule_or_publish(
        self,
        video_entry: RenderedVideoRecord,
        schedule_at: datetime | None = None,
        dry_run: bool = True,
        **options: Any,
    ) -> PublishResult:
        mode = str(options.get("post_mode") or self.default_post_mode).lower()
        video_path = Path(video_entry.output_path)
        is_file = video_path.is_file()
        video_hash = sha256_file(video_path) if is_file else ""
        file_size = video_path.stat().st_size if is_file else 0

        if mode not in {"direct", "inbox"}:
            return self._fail(
                video_id=video_entry.video_id,
                video_hash=video_hash,
                dry_run=dry_run,
                schedule_iso=None,
                error=f"Invalid TikTok post_mode '{mode}'. Must be 'direct' or 'inbox'.",
            )

        if schedule_at is not None and schedule_at.tzinfo is None:
            return self._fail(
                video_id=video_entry.video_id,
                video_hash=video_hash,
                dry_run=dry_run,
                schedule_iso=None,
                error="TikTok schedule_at must be timezone-aware (UTC).",
            )

        schedule_iso = (
            schedule_at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            if schedule_at is not None
            else None
        )
        warnings: list[str] = []
        if schedule_iso is not None:
            warnings.append(
                "TikTok Content Posting API does not support native future publish timestamps; "
                "schedule_at is stored in the ledger for external scheduling or Inbox review."
            )

        caption = _format_tiktok_caption(video_entry.caption, video_entry.hashtags)
        chunk_size, total_chunks = _compute_tiktok_chunks(
            file_size,
            chunk_size_bytes=self.chunk_size_bytes,
            max_single_chunk_bytes=self.max_single_chunk_bytes,
        )

        source_info = {
            "source": "FILE_UPLOAD",
            "video_size": file_size,
            "chunk_size": chunk_size,
            "total_chunk_count": total_chunks,
        }

        if mode == "direct":
            init_endpoint = f"{TIKTOK_API_BASE}/post/publish/video/init/"
            init_body: dict[str, Any] = {
                "post_info": {
                    "title": caption,
                    "privacy_level": "PUBLIC_TO_EVERYONE",
                    "disable_duet": False,
                    "disable_comment": False,
                    "disable_stitch": False,
                },
                "source_info": source_info,
            }
        else:
            init_endpoint = f"{TIKTOK_API_BASE}/post/publish/inbox/video/init/"
            init_body = {"source_info": source_info}

        if dry_run:
            return PublishResult(
                video_id=video_entry.video_id,
                video_sha256=video_hash,
                platform=self.platform,
                account_id=self.account_id,
                status="dry_run",
                dry_run=True,
                scheduled_at=schedule_iso,
                warnings=warnings,
                metadata={"post_mode": mode, "init_endpoint": init_endpoint, "planned_payload": init_body},
            )

        # Refuse premature live Direct Post when a future schedule_at is requested
        if (
            mode == "direct"
            and schedule_at is not None
            and schedule_at.astimezone(timezone.utc) > datetime.now(timezone.utc) + timedelta(seconds=60)
        ):
            return self._fail(
                video_id=video_entry.video_id,
                video_hash=video_hash,
                dry_run=False,
                schedule_iso=schedule_iso,
                error=(
                    "TikTok Direct Post does not support native future scheduling; refusing premature live "
                    "publish. Use --post-mode inbox, use --dry-run to queue in ledger, or omit --schedule-at."
                ),
                warnings=warnings,
            )

        ok, issues = self.validate_credentials()
        if not ok:
            return self._fail(
                video_id=video_entry.video_id,
                video_hash=video_hash,
                dry_run=False,
                schedule_iso=schedule_iso,
                error="; ".join(issues),
                warnings=warnings,
            )

        if not is_file or file_size <= 0:
            return self._fail(
                video_id=video_entry.video_id,
                video_hash=video_hash,
                dry_run=False,
                schedule_iso=schedule_iso,
                error=f"Video file missing or empty: {video_path}",
                warnings=warnings,
            )

        auth_headers = {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json; charset=UTF-8",
        }

        try:
            with httpx.Client(transport=self._transport, timeout=self.timeout_sec) as client:
                init_resp = self._request_with_retry(
                    client,
                    "POST",
                    init_endpoint,
                    headers=auth_headers,
                    json=init_body,
                )
                if init_resp.status_code not in (200, 201):
                    err_msg = f"TikTok {mode} init failed (HTTP {init_resp.status_code}): {init_resp.text[:300]}"
                    if mode == "direct" and "unaudited" in init_resp.text.lower():
                        err_msg += " Retry with --post-mode inbox while TikTok app audit is pending."
                    return self._fail(
                        video_id=video_entry.video_id,
                        video_hash=video_hash,
                        dry_run=False,
                        schedule_iso=schedule_iso,
                        error=err_msg,
                        warnings=warnings,
                    )

                init_data = init_resp.json()
                err_obj = init_data.get("error") or {}
                if err_obj.get("code") and err_obj.get("code") != "ok":
                    code = err_obj.get("code")
                    msg = err_obj.get("message", "")
                    extra = (
                        " Retry with --post-mode inbox to upload to TikTok Drafts/Inbox."
                        if mode == "direct"
                        else ""
                    )
                    return self._fail(
                        video_id=video_entry.video_id,
                        video_hash=video_hash,
                        dry_run=False,
                        schedule_iso=schedule_iso,
                        error=f"TikTok API error ({code}): {msg}.{extra}",
                        warnings=warnings,
                    )

                data_block = init_data.get("data") or {}
                publish_id = data_block.get("publish_id")
                upload_url = data_block.get("upload_url")
                if not publish_id or not upload_url:
                    return self._fail(
                        video_id=video_entry.video_id,
                        video_hash=video_hash,
                        dry_run=False,
                        schedule_iso=schedule_iso,
                        error="TikTok init response missing publish_id or upload_url.",
                        warnings=warnings,
                    )

                # Stream upload in spec-compliant chunks (last chunk absorbs trailing remainder)
                with video_path.open("rb") as fh:
                    offset = 0
                    for chunk_idx in range(total_chunks):
                        if chunk_idx == total_chunks - 1:
                            chunk = fh.read(file_size - offset)
                        else:
                            chunk = fh.read(chunk_size)
                        if not chunk:
                            break
                        end_byte = offset + len(chunk) - 1
                        up_resp = self._request_with_retry(
                            client,
                            "PUT",
                            upload_url,
                            headers={
                                "Content-Type": "video/mp4",
                                "Content-Length": str(len(chunk)),
                                "Content-Range": f"bytes {offset}-{end_byte}/{file_size}",
                            },
                            content=chunk,
                        )
                        if up_resp.status_code not in (200, 201, 206):
                            return self._fail(
                                video_id=video_entry.video_id,
                                video_hash=video_hash,
                                dry_run=False,
                                schedule_iso=schedule_iso,
                                error=(
                                    f"TikTok binary upload failed on chunk {chunk_idx + 1}/{total_chunks} "
                                    f"(HTTP {up_resp.status_code}): {up_resp.text[:250]}"
                                ),
                                warnings=warnings,
                            )
                        offset += len(chunk)

                if mode == "inbox":
                    warnings.append(
                        "Uploaded to TikTok Inbox/Drafts. Open the TikTok mobile app notifications/Inbox "
                        "to review caption/disclosure and finalize posting."
                    )
                    return PublishResult(
                        video_id=video_entry.video_id,
                        video_sha256=video_hash,
                        platform=self.platform,
                        account_id=self.account_id,
                        status="inbox_uploaded",
                        dry_run=False,
                        platform_post_id=str(publish_id),
                        scheduled_at=schedule_iso,
                        warnings=warnings,
                        metadata={"post_mode": "inbox", "total_chunks": total_chunks},
                    )

                # Direct mode: poll publish status with bounded timeout AND attempt cap
                deadline = time.monotonic() + self.poll_timeout_sec
                last_status = "PROCESSING_UPLOAD"
                poll_attempts = 0
                while True:
                    poll_attempts += 1
                    st_resp = self._request_with_retry(
                        client,
                        "POST",
                        f"{TIKTOK_API_BASE}/post/publish/status/fetch/",
                        headers=auth_headers,
                        json={"publish_id": publish_id},
                    )
                    if st_resp.status_code != 200:
                        return self._fail(
                            video_id=video_entry.video_id,
                            video_hash=video_hash,
                            dry_run=False,
                            schedule_iso=schedule_iso,
                            error=f"TikTok status poll failed (HTTP {st_resp.status_code}): {st_resp.text[:250]}",
                            warnings=warnings,
                        )
                    st_json = st_resp.json()
                    st_err = st_json.get("error") or {}
                    if st_err.get("code") and st_err.get("code") != "ok":
                        return self._fail(
                            video_id=video_entry.video_id,
                            video_hash=video_hash,
                            dry_run=False,
                            schedule_iso=schedule_iso,
                            error=f"TikTok status poll API error ({st_err.get('code')}): {st_err.get('message', '')}",
                            warnings=warnings,
                        )
                    st_data = st_json.get("data") or {}
                    last_status = str(st_data.get("status", "")).upper()
                    if last_status == "PUBLISH_COMPLETE":
                        return PublishResult(
                            video_id=video_entry.video_id,
                            video_sha256=video_hash,
                            platform=self.platform,
                            account_id=self.account_id,
                            status="published",
                            dry_run=False,
                            platform_post_id=str(publish_id),
                            scheduled_at=schedule_iso,
                            warnings=warnings,
                            metadata={"post_mode": "direct", "tiktok_status": st_data, "total_chunks": total_chunks},
                        )
                    if last_status == "FAILED":
                        return self._fail(
                            video_id=video_entry.video_id,
                            video_hash=video_hash,
                            dry_run=False,
                            schedule_iso=schedule_iso,
                            error=f"TikTok direct publish failed: {st_data.get('fail_reason', st_data)}",
                            warnings=warnings,
                        )
                    if time.monotonic() >= deadline or poll_attempts >= self.max_poll_attempts:
                        return self._fail(
                            video_id=video_entry.video_id,
                            video_hash=video_hash,
                            dry_run=False,
                            schedule_iso=schedule_iso,
                            error=(
                                f"TikTok direct publish status timed out after {self.poll_timeout_sec}s / "
                                f"{poll_attempts} polls (last={last_status})."
                            ),
                            warnings=warnings,
                        )
                    if self.poll_interval_sec > 0:
                        time.sleep(self.poll_interval_sec)
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            return self._fail(
                video_id=video_entry.video_id,
                video_hash=video_hash,
                dry_run=False,
                schedule_iso=schedule_iso,
                error=f"TikTok publish error: {exc}",
                warnings=warnings,
            )
