"""Official YouTube Data API v3 Shorts resumable upload & scheduled publishing adapter."""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from src.models import RenderedVideoRecord
from src.publish.base import PublishResult, Publisher, load_secret, redact_secrets, sha256_file

YOUTUBE_UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos"
TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}
DEFAULT_YT_CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB (multiple of 256 KiB per YouTube resumable upload spec)


def _format_shorts_title(title: str) -> str:
    clean = title.strip()
    if not clean:
        return "#Shorts"
    if "#shorts" not in clean.lower():
        if len(clean) + 8 <= 100:
            clean = f"{clean} #Shorts"
        else:
            clean = clean[:92].rstrip() + " #Shorts"
    return clean[:100]


def _format_shorts_description(caption: str, hashtags: list[str]) -> str:
    tags = list(dict.fromkeys([t.strip() if t.strip().startswith("#") else f"#{t.strip()}" for t in hashtags if t.strip()]))
    if not any(t.lower() == "#shorts" for t in tags):
        tags.append("#Shorts")
    body = caption.strip()
    body_lower = body.lower()
    missing_tags = [t for t in tags if t.lower() not in body_lower]
    if missing_tags:
        return f"{body}\n\n{' '.join(missing_tags)}".strip()
    return body


def _clean_tags(hashtags: list[str]) -> list[str]:
    out: list[str] = []
    for t in hashtags:
        stripped = t.strip().lstrip("#")
        if stripped and stripped.lower() not in {x.lower() for x in out}:
            out.append(stripped)
    if "Shorts" not in out and "shorts" not in {x.lower() for x in out}:
        out.append("Shorts")
    return out[:30]


class YouTubeShortsPublisher(Publisher):
    """Official YouTube Data API v3 resumable uploader with publishAt scheduling."""

    platform = "youtube"

    def __init__(
        self,
        *,
        access_token: str | None = None,
        channel_id: str | None = None,
        project_verified: bool | None = None,
        credentials_path: Path | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout_sec: float = 120.0,
        max_retries: int = 3,
        retry_backoff_sec: float = 1.0,
        chunk_size_bytes: int = DEFAULT_YT_CHUNK_SIZE,
    ) -> None:
        self.access_token = access_token or load_secret(
            "YOUTUBE_OAUTH_ACCESS_TOKEN", "youtube_access_token", credentials_path
        )
        self.account_id = (
            channel_id
            or load_secret("YOUTUBE_CHANNEL_ID", "youtube_channel_id", credentials_path)
            or "default"
        )
        if project_verified is None:
            raw_flag = os.environ.get("YOUTUBE_API_VERIFIED_PROJECT", "").strip().lower()
            self.project_verified = raw_flag in {"1", "true", "yes"}
        else:
            self.project_verified = project_verified
        self._transport = transport
        self.timeout_sec = timeout_sec
        self.max_retries = max(1, max_retries)
        self.retry_backoff_sec = retry_backoff_sec
        self.chunk_size_bytes = max(1, chunk_size_bytes)

    def validate_credentials(self) -> tuple[bool, list[str]]:
        issues: list[str] = []
        if not self.access_token:
            issues.append(
                "Missing YOUTUBE_OAUTH_ACCESS_TOKEN (OAuth 2.0 token with youtube.upload scope)."
            )
            return False, issues
        if not self.project_verified:
            issues.append(
                "WARNING: YOUTUBE_API_VERIFIED_PROJECT is not set to 'true'. Unverified Google API "
                "projects created after July 28, 2020 are locked by YouTube to privacyStatus='private' "
                "until Google API audit/verification is completed."
            )
        return True, issues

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
        raise RuntimeError("YouTube HTTP request failed after retries")

    def _fail(
        self,
        *,
        video_id: str,
        video_hash: str,
        dry_run: bool,
        schedule_iso: str | None,
        error: str,
        warnings: list[str],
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
            warnings=warnings,
        )

    def schedule_or_publish(
        self,
        video_entry: RenderedVideoRecord,
        schedule_at: datetime | None = None,
        dry_run: bool = True,
        **options: Any,
    ) -> PublishResult:
        del options
        video_path = Path(video_entry.output_path)
        is_file = video_path.is_file()
        video_hash = sha256_file(video_path) if is_file else ""
        warnings: list[str] = []

        if not self.project_verified:
            warnings.append(
                "Unverified Google API project warning: YouTube may force uploaded videos to remain "
                "'private' until your Google Cloud project completes YouTube API Services audit."
            )

        now_utc = datetime.now(timezone.utc)
        schedule_iso: str | None = None
        status_body: dict[str, Any] = {
            "selfDeclaredMadeForKids": False,
        }
        if schedule_at is not None:
            if schedule_at.tzinfo is None:
                return self._fail(
                    video_id=video_entry.video_id,
                    video_hash=video_hash,
                    dry_run=dry_run,
                    schedule_iso=None,
                    error="YouTube schedule_at must be timezone-aware (UTC).",
                    warnings=warnings,
                )
            sched_utc = schedule_at.astimezone(timezone.utc)
            if sched_utc <= now_utc:
                return self._fail(
                    video_id=video_entry.video_id,
                    video_hash=video_hash,
                    dry_run=dry_run,
                    schedule_iso=None,
                    error=f"YouTube publishAt must be in the future (got {sched_utc.isoformat()}).",
                    warnings=warnings,
                )
            schedule_iso = sched_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
            # Official YouTube Data API v3 requirement: privacyStatus MUST be 'private' when publishAt is set
            status_body["privacyStatus"] = "private"
            status_body["publishAt"] = schedule_iso
        else:
            status_body["privacyStatus"] = "public" if self.project_verified else "private"

        payload = {
            "snippet": {
                "title": _format_shorts_title(video_entry.title),
                "description": _format_shorts_description(video_entry.caption, video_entry.hashtags),
                "tags": _clean_tags(video_entry.hashtags),
                "categoryId": "22",
            },
            "status": status_body,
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
                metadata={"planned_payload": payload},
            )

        ok, cred_msgs = self.validate_credentials()
        if not ok:
            return self._fail(
                video_id=video_entry.video_id,
                video_hash=video_hash,
                dry_run=False,
                schedule_iso=schedule_iso,
                error="; ".join(cred_msgs),
                warnings=warnings,
            )

        if not is_file or video_path.stat().st_size <= 0:
            return self._fail(
                video_id=video_entry.video_id,
                video_hash=video_hash,
                dry_run=False,
                schedule_iso=schedule_iso,
                error=f"Video file missing or empty: {video_path}",
                warnings=warnings,
            )

        total_len = video_path.stat().st_size
        init_headers = {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Length": str(total_len),
            "X-Upload-Content-Type": "video/mp4",
        }

        try:
            with httpx.Client(transport=self._transport, timeout=self.timeout_sec) as client:
                init_resp = self._request_with_retry(
                    client,
                    "POST",
                    f"{YOUTUBE_UPLOAD_URL}?uploadType=resumable&part=snippet,status",
                    headers=init_headers,
                    json=payload,
                )
                if init_resp.status_code not in (200, 201):
                    return self._fail(
                        video_id=video_entry.video_id,
                        video_hash=video_hash,
                        dry_run=False,
                        schedule_iso=schedule_iso,
                        error=f"YouTube resumable init failed (HTTP {init_resp.status_code}): {init_resp.text[:300]}",
                        warnings=warnings,
                    )

                upload_uri = init_resp.headers.get("Location") or init_resp.headers.get("location")
                if not upload_uri:
                    return self._fail(
                        video_id=video_entry.video_id,
                        video_hash=video_hash,
                        dry_run=False,
                        schedule_iso=schedule_iso,
                        error="YouTube resumable init response missing Location header.",
                        warnings=warnings,
                    )

                # Streaming chunked resumable upload (handles single-PUT small files and multi-chunk HTTP 308)
                final_resp: httpx.Response | None = None
                with video_path.open("rb") as fh:
                    offset = 0
                    while offset < total_len:
                        chunk = fh.read(self.chunk_size_bytes)
                        if not chunk:
                            break
                        end_byte = offset + len(chunk) - 1
                        is_last = (offset + len(chunk)) >= total_len
                        put_headers = {
                            "Authorization": f"Bearer {self.access_token}",
                            "Content-Type": "video/mp4",
                            "Content-Length": str(len(chunk)),
                        }
                        if total_len > self.chunk_size_bytes:
                            put_headers["Content-Range"] = f"bytes {offset}-{end_byte}/{total_len}"

                        upload_resp = self._request_with_retry(
                            client,
                            "PUT",
                            upload_uri,
                            headers=put_headers,
                            content=chunk,
                        )
                        if not is_last and upload_resp.status_code == 308:
                            offset += len(chunk)
                            continue
                        if upload_resp.status_code in (200, 201):
                            final_resp = upload_resp
                            break
                        return self._fail(
                            video_id=video_entry.video_id,
                            video_hash=video_hash,
                            dry_run=False,
                            schedule_iso=schedule_iso,
                            error=f"YouTube video upload failed at byte {offset} (HTTP {upload_resp.status_code}): {upload_resp.text[:300]}",
                            warnings=warnings,
                        )

                if final_resp is None:
                    return self._fail(
                        video_id=video_entry.video_id,
                        video_hash=video_hash,
                        dry_run=False,
                        schedule_iso=schedule_iso,
                        error="YouTube video upload ended without final 200/201 response.",
                        warnings=warnings,
                    )

                resp_data = final_resp.json()
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            return self._fail(
                video_id=video_entry.video_id,
                video_hash=video_hash,
                dry_run=False,
                schedule_iso=schedule_iso,
                error=f"YouTube upload error: {exc}",
                warnings=warnings,
            )

        yt_video_id = resp_data.get("id")
        actual_privacy = (resp_data.get("status") or {}).get("privacyStatus", "")
        if schedule_at is None and actual_privacy == "private":
            warnings.append(
                "YouTube returned privacyStatus='private'. This typically indicates an unverified "
                "Google API project lock; complete YouTube API audit to publish publicly."
            )

        return PublishResult(
            video_id=video_entry.video_id,
            video_sha256=video_hash,
            platform=self.platform,
            account_id=self.account_id,
            status="scheduled" if schedule_iso else "published",
            dry_run=False,
            platform_post_id=yt_video_id,
            scheduled_at=schedule_iso,
            warnings=warnings,
            metadata={"privacy_status": actual_privacy, "youtube_response": resp_data},
        )
