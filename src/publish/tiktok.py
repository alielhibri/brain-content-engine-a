"""Official TikTok Content Posting API v2 adapter supporting Direct Post and Inbox/Drafts mode."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx

from src.models import RenderedVideoRecord
from src.publish.base import PublishResult, Publisher, load_secret, sha256_file

TIKTOK_API_BASE = "https://open.tiktokapis.com/v2"
TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}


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
        max_retries: int = 3,
        retry_backoff_sec: float = 1.0,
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
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec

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
        for attempt in range(self.max_retries):
            try:
                resp = client.request(method, url, **kwargs)
                if resp.status_code in TRANSIENT_HTTP_CODES and attempt + 1 < self.max_retries:
                    if self.retry_backoff_sec > 0:
                        time.sleep(self.retry_backoff_sec * (2**attempt))
                    continue
                return resp
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt + 1 < self.max_retries and self.retry_backoff_sec > 0:
                    time.sleep(self.retry_backoff_sec * (2**attempt))
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("TikTok API request failed after retries")

    def schedule_or_publish(
        self,
        video_entry: RenderedVideoRecord,
        schedule_at: datetime | None = None,
        dry_run: bool = True,
        **options: Any,
    ) -> PublishResult:
        mode = str(options.get("post_mode") or self.default_post_mode).lower()
        if mode not in {"direct", "inbox"}:
            return PublishResult(
                video_id=video_entry.video_id,
                platform=self.platform,
                account_id=self.account_id,
                status="failed",
                dry_run=dry_run,
                error=f"Invalid TikTok post_mode '{mode}'. Must be 'direct' or 'inbox'.",
            )

        video_path = Path(video_entry.output_path)
        video_hash = sha256_file(video_path) if video_path.exists() else ""
        file_size = video_path.stat().st_size if video_path.exists() else 0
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

        tags = " ".join(
            dict.fromkeys([t if t.startswith("#") else f"#{t}" for t in video_entry.hashtags if t.strip()])
        )
        caption = f"{video_entry.caption.strip()} {tags}".strip()[:2200]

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
                "source_info": {
                    "source": "FILE_UPLOAD",
                    "video_size": file_size,
                    "chunk_size": file_size,
                    "total_chunk_count": 1,
                },
            }
        else:
            init_endpoint = f"{TIKTOK_API_BASE}/post/publish/inbox/video/init/"
            init_body = {
                "source_info": {
                    "source": "FILE_UPLOAD",
                    "video_size": file_size,
                    "chunk_size": file_size,
                    "total_chunk_count": 1,
                }
            }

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

        ok, issues = self.validate_credentials()
        if not ok:
            return PublishResult(
                video_id=video_entry.video_id,
                video_sha256=video_hash,
                platform=self.platform,
                account_id=self.account_id,
                status="failed",
                dry_run=False,
                scheduled_at=schedule_iso,
                error="; ".join(issues),
                warnings=warnings,
            )

        video_bytes = video_path.read_bytes()
        auth_headers = {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json; charset=UTF-8",
        }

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
                return PublishResult(
                    video_id=video_entry.video_id,
                    video_sha256=video_hash,
                    platform=self.platform,
                    account_id=self.account_id,
                    status="failed",
                    dry_run=False,
                    scheduled_at=schedule_iso,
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
                return PublishResult(
                    video_id=video_entry.video_id,
                    video_sha256=video_hash,
                    platform=self.platform,
                    account_id=self.account_id,
                    status="failed",
                    dry_run=False,
                    scheduled_at=schedule_iso,
                    error=f"TikTok API error ({code}): {msg}.{extra}",
                    warnings=warnings,
                )

            data_block = init_data.get("data") or {}
            publish_id = data_block.get("publish_id")
            upload_url = data_block.get("upload_url")
            if not publish_id or not upload_url:
                return PublishResult(
                    video_id=video_entry.video_id,
                    video_sha256=video_hash,
                    platform=self.platform,
                    account_id=self.account_id,
                    status="failed",
                    dry_run=False,
                    scheduled_at=schedule_iso,
                    error="TikTok init response missing publish_id or upload_url.",
                    warnings=warnings,
                )

            # Upload video bytes to TikTok upload_url
            total_len = len(video_bytes)
            up_resp = self._request_with_retry(
                client,
                "PUT",
                upload_url,
                headers={
                    "Content-Type": "video/mp4",
                    "Content-Length": str(total_len),
                    "Content-Range": f"bytes 0-{total_len - 1}/{total_len}",
                },
                content=video_bytes,
            )
            if up_resp.status_code not in (200, 201, 206):
                return PublishResult(
                    video_id=video_entry.video_id,
                    video_sha256=video_hash,
                    platform=self.platform,
                    account_id=self.account_id,
                    status="failed",
                    dry_run=False,
                    scheduled_at=schedule_iso,
                    error=f"TikTok binary upload failed (HTTP {up_resp.status_code}): {up_resp.text[:250]}",
                    warnings=warnings,
                )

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
                    metadata={"post_mode": "inbox"},
                )

            # Direct mode: poll publish status with bounded timeout
            deadline = time.monotonic() + self.poll_timeout_sec
            last_status = "PROCESSING_UPLOAD"
            while True:
                st_resp = self._request_with_retry(
                    client,
                    "POST",
                    f"{TIKTOK_API_BASE}/post/publish/status/fetch/",
                    headers=auth_headers,
                    json={"publish_id": publish_id},
                )
                if st_resp.status_code != 200:
                    return PublishResult(
                        video_id=video_entry.video_id,
                        video_sha256=video_hash,
                        platform=self.platform,
                        account_id=self.account_id,
                        status="failed",
                        dry_run=False,
                        scheduled_at=schedule_iso,
                        error=f"TikTok status poll failed (HTTP {st_resp.status_code}): {st_resp.text[:250]}",
                        warnings=warnings,
                    )
                st_data = (st_resp.json().get("data") or {})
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
                        metadata={"post_mode": "direct", "tiktok_status": st_data},
                    )
                if last_status == "FAILED":
                    return PublishResult(
                        video_id=video_entry.video_id,
                        video_sha256=video_hash,
                        platform=self.platform,
                        account_id=self.account_id,
                        status="failed",
                        dry_run=False,
                        scheduled_at=schedule_iso,
                        error=f"TikTok direct publish failed: {st_data.get('fail_reason', st_data)}",
                        warnings=warnings,
                    )
                if time.monotonic() >= deadline:
                    return PublishResult(
                        video_id=video_entry.video_id,
                        video_sha256=video_hash,
                        platform=self.platform,
                        account_id=self.account_id,
                        status="failed",
                        dry_run=False,
                        scheduled_at=schedule_iso,
                        error=f"TikTok direct publish status timed out after {self.poll_timeout_sec}s (last={last_status}).",
                        warnings=warnings,
                    )
                if self.poll_interval_sec > 0:
                    time.sleep(self.poll_interval_sec)
