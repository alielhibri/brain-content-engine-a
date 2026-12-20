"""Official YouTube Data API v3 Shorts resumable upload & scheduled publishing adapter."""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from src.models import RenderedVideoRecord
from src.publish.base import PublishResult, Publisher, load_secret, sha256_file

YOUTUBE_UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos"
TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}


def _format_shorts_title(title: str) -> str:
    clean = title.strip()
    if "#shorts" not in clean.lower():
        if len(clean) + 8 <= 100:
            clean = f"{clean} #Shorts"
        else:
            clean = clean[:92].rstrip() + " #Shorts"
    return clean[:100]


def _format_shorts_description(caption: str, hashtags: list[str]) -> str:
    tags = list(dict.fromkeys([t if t.startswith("#") else f"#{t}" for t in hashtags if t.strip()]))
    if not any(t.lower() == "#shorts" for t in tags):
        tags.append("#Shorts")
    tag_line = " ".join(tags)
    body = caption.strip()
    if tag_line and tag_line.lower() not in body.lower():
        return f"{body}\n\n{tag_line}".strip()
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
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec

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
        raise RuntimeError("YouTube HTTP request failed after retries")

    def schedule_or_publish(
        self,
        video_entry: RenderedVideoRecord,
        schedule_at: datetime | None = None,
        dry_run: bool = True,
        **options: Any,
    ) -> PublishResult:
        del options
        video_path = Path(video_entry.output_path)
        video_hash = sha256_file(video_path) if video_path.exists() else ""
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
            sched_utc = schedule_at.astimezone(timezone.utc)
            if sched_utc <= now_utc:
                return PublishResult(
                    video_id=video_entry.video_id,
                    video_sha256=video_hash,
                    platform=self.platform,
                    account_id=self.account_id,
                    status="failed",
                    dry_run=dry_run,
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
            return PublishResult(
                video_id=video_entry.video_id,
                video_sha256=video_hash,
                platform=self.platform,
                account_id=self.account_id,
                status="failed",
                dry_run=False,
                scheduled_at=schedule_iso,
                error="; ".join(cred_msgs),
                warnings=warnings,
            )

        video_bytes = video_path.read_bytes()
        init_headers = {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Length": str(len(video_bytes)),
            "X-Upload-Content-Type": "video/mp4",
        }

        with httpx.Client(transport=self._transport, timeout=self.timeout_sec) as client:
            init_resp = self._request_with_retry(
                client,
                "POST",
                f"{YOUTUBE_UPLOAD_URL}?uploadType=resumable&part=snippet,status",
                headers=init_headers,
                json=payload,
            )
            if init_resp.status_code not in (200, 201):
                return PublishResult(
                    video_id=video_entry.video_id,
                    video_sha256=video_hash,
                    platform=self.platform,
                    account_id=self.account_id,
                    status="failed",
                    dry_run=False,
                    scheduled_at=schedule_iso,
                    error=f"YouTube resumable init failed (HTTP {init_resp.status_code}): {init_resp.text[:300]}",
                    warnings=warnings,
                )

            upload_uri = init_resp.headers.get("Location") or init_resp.headers.get("location")
            if not upload_uri:
                return PublishResult(
                    video_id=video_entry.video_id,
                    video_sha256=video_hash,
                    platform=self.platform,
                    account_id=self.account_id,
                    status="failed",
                    dry_run=False,
                    scheduled_at=schedule_iso,
                    error="YouTube resumable init response missing Location header.",
                    warnings=warnings,
                )

            upload_resp = self._request_with_retry(
                client,
                "PUT",
                upload_uri,
                headers={
                    "Authorization": f"Bearer {self.access_token}",
                    "Content-Type": "video/mp4",
                    "Content-Length": str(len(video_bytes)),
                },
                content=video_bytes,
            )
            if upload_resp.status_code not in (200, 201):
                return PublishResult(
                    video_id=video_entry.video_id,
                    video_sha256=video_hash,
                    platform=self.platform,
                    account_id=self.account_id,
                    status="failed",
                    dry_run=False,
                    scheduled_at=schedule_iso,
                    error=f"YouTube video upload failed (HTTP {upload_resp.status_code}): {upload_resp.text[:300]}",
                    warnings=warnings,
                )

            resp_data = upload_resp.json()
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
