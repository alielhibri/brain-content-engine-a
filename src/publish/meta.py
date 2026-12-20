"""Official Meta Graph API Reels adapter for Instagram Reels (with Trial Reels fallback) & Facebook Reels."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

from src.models import RenderedVideoRecord
from src.publish.base import PublishResult, Publisher, load_secret, redact_secrets, sha256_file

META_GRAPH_BASE = "https://graph.facebook.com/v21.0"
TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}
TRIAL_ELIGIBILITY_KEYWORDS = (
    "trial_params",
    "trial reel",
    "not eligible",
    "capability",
    "unsupported post request",
)
FB_MIN_SCHEDULE_LEAD_SEC = 600  # Official Meta Reels API minimum: 10 minutes
FB_MAX_SCHEDULE_LEAD_DAYS = 30  # Official Meta Reels API maximum: 30 days


def _format_caption(caption: str, hashtags: list[str]) -> str:
    tags = list(dict.fromkeys([t.strip() if t.strip().startswith("#") else f"#{t.strip()}" for t in hashtags if t.strip()]))
    base = caption.strip()
    base_lower = base.lower()
    missing = [t for t in tags if t.lower() not in base_lower]
    if missing:
        return f"{base}\n\n{' '.join(missing)}".strip()
    return base


def _is_valid_public_https_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        return False
    host = (parsed.hostname or "").lower()
    if host in {"localhost", "127.0.0.1", "0.0.0.0", "::1"}:
        return False
    return True


def _is_trial_eligibility_error(status_code: int, body_text: str) -> bool:
    if status_code not in (400, 403):
        return False
    lower = body_text.lower()
    if any(kw in lower for kw in TRIAL_ELIGIBILITY_KEYWORDS):
        return True
    try:
        err = json.loads(body_text).get("error", {})
        code = int(err.get("code", -1))
        msg = str(err.get("message", "")).lower()
        if code in {10, 100, 200} and (
            "trial" in msg or "eligible" in msg or "capability" in msg or "permission" in msg
        ):
            return True
    except Exception:
        pass
    return False


def write_trial_reel_handoff_packet(
    *,
    handoff_dir: Path,
    video_entry: RenderedVideoRecord,
    schedule_at: str | None,
    api_error: str,
) -> list[str]:
    """Generate a ready-to-upload manual Instagram Trial Reels handoff packet (JSON + Markdown)."""
    handoff_dir.mkdir(parents=True, exist_ok=True)
    caption_full = _format_caption(video_entry.caption, video_entry.hashtags)
    safe_api_error = redact_secrets(api_error)

    json_path = handoff_dir / f"{video_entry.video_id}_trial_reel_handoff.json"
    md_path = handoff_dir / f"{video_entry.video_id}_trial_reel_handoff.md"

    packet = {
        "handoff_type": "instagram_trial_reel_manual_upload",
        "video_id": video_entry.video_id,
        "local_video_path": video_entry.output_path,
        "hook_style": video_entry.hook_style,
        "hook_banner_text": video_entry.hook_banner_text,
        "title": video_entry.title,
        "caption": caption_full,
        "hashtags": video_entry.hashtags,
        "recommended_schedule_at_utc": schedule_at,
        "api_fallback_reason": safe_api_error,
    }
    json_path.write_text(json.dumps(packet, indent=2) + "\n", encoding="utf-8")

    md = (
        f"# Manual Instagram Trial Reel Handoff — `{video_entry.video_id}`\n\n"
        f"> **Fallback Reason:** Meta Graph API rejected `trial_params` ({safe_api_error}).\n\n"
        f"## Upload Checklist\n"
        f"- [ ] Open Instagram App -> **+** -> **Reel**\n"
        f"- [ ] Select video file: `{video_entry.output_path}`\n"
        f"- [ ] Toggle **Trial Reel** ON (show to non-followers first)\n"
        f"- [ ] Paste caption below (includes required campaign hashtags & disclosure)\n"
        f"- [ ] Target publish time (UTC): `{schedule_at or 'Immediate'}`\n"
        f"- [ ] Confirm post and update `manifest.json` `published` gate once live\n\n"
        f"## Hook Metadata\n"
        f"- **Hook Style:** {video_entry.hook_style}\n"
        f"- **3s Banner:** {video_entry.hook_banner_text}\n\n"
        f"## Caption to Copy\n"
        f"```text\n{caption_full}\n```\n"
    )
    md_path.write_text(md, encoding="utf-8")
    return [str(json_path), str(md_path)]


class MetaReelsPublisher(Publisher):
    """Official Meta Graph API Reels publisher for Instagram Reels and Facebook Reels."""

    def __init__(
        self,
        *,
        platform: Literal["instagram", "facebook"] = "instagram",
        access_token: str | None = None,
        ig_account_id: str | None = None,
        fb_page_id: str | None = None,
        media_base_url: str | None = None,
        credentials_path: Path | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout_sec: float = 60.0,
        poll_interval_sec: float = 2.0,
        poll_timeout_sec: float = 90.0,
        max_poll_attempts: int = 120,
        max_retries: int = 3,
        retry_backoff_sec: float = 1.0,
    ) -> None:
        self.platform = platform
        self.access_token = access_token or load_secret(
            "META_ACCESS_TOKEN", "meta_access_token", credentials_path
        )
        self.ig_account_id = ig_account_id or load_secret(
            "INSTAGRAM_BUSINESS_ACCOUNT_ID", "instagram_business_account_id", credentials_path
        )
        self.fb_page_id = fb_page_id or load_secret(
            "FACEBOOK_PAGE_ID", "facebook_page_id", credentials_path
        )
        self.account_id = (
            (self.ig_account_id if platform == "instagram" else self.fb_page_id) or "default"
        )
        self.media_base_url = media_base_url or load_secret(
            "META_MEDIA_BASE_URL", "meta_media_base_url", credentials_path
        )
        self._transport = transport
        self.timeout_sec = timeout_sec
        self.poll_interval_sec = poll_interval_sec
        self.poll_timeout_sec = poll_timeout_sec
        self.max_poll_attempts = max(1, max_poll_attempts)
        self.max_retries = max(1, max_retries)
        self.retry_backoff_sec = retry_backoff_sec

    def validate_credentials(self) -> tuple[bool, list[str]]:
        issues: list[str] = []
        if not self.access_token:
            issues.append("Missing META_ACCESS_TOKEN.")
        if self.platform == "instagram" and not self.ig_account_id:
            issues.append("Missing INSTAGRAM_BUSINESS_ACCOUNT_ID for Instagram Reels publishing.")
        if self.platform == "facebook" and not self.fb_page_id:
            issues.append("Missing FACEBOOK_PAGE_ID for Facebook Reels publishing.")
        return len(issues) == 0, issues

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
        raise RuntimeError("Meta Graph API request failed after retries")

    def _fail(
        self,
        *,
        video_id: str,
        video_hash: str,
        platform: Literal["instagram", "facebook"],
        dry_run: bool,
        schedule_iso: str | None,
        error: str,
        warnings: list[str] | None = None,
    ) -> PublishResult:
        return PublishResult(
            video_id=video_id,
            video_sha256=video_hash,
            platform=platform,
            account_id=self.account_id,
            status="failed",
            dry_run=dry_run,
            scheduled_at=schedule_iso,
            error=redact_secrets(error, self.access_token),
            warnings=warnings or [],
        )

    def _resolve_video_url(self, video_entry: RenderedVideoRecord, options: dict[str, Any]) -> str | None:
        explicit = options.get("media_url")
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
        base = options.get("media_base_url") or self.media_base_url
        if isinstance(base, str) and base.strip():
            filename = Path(video_entry.output_path).name
            return f"{base.rstrip('/')}/{filename}"
        return None

    def _publish_instagram(
        self,
        video_entry: RenderedVideoRecord,
        video_hash: str,
        schedule_at: datetime | None,
        schedule_iso: str | None,
        dry_run: bool,
        options: dict[str, Any],
    ) -> PublishResult:
        trial_reel = bool(options.get("trial_reel", False))
        handoff_dir = Path(options.get("handoff_dir", "output/handoff"))
        caption = _format_caption(video_entry.caption, video_entry.hashtags)
        video_url = self._resolve_video_url(video_entry, options)
        warnings: list[str] = []

        if schedule_iso is not None:
            warnings.append(
                "Instagram Content Publishing API publishes containers immediately on media_publish; "
                "schedule_at is recorded in the ledger for external scheduler orchestration."
            )

        container_payload: dict[str, Any] = {
            "media_type": "REELS",
            "caption": caption,
            "video_url": video_url or "<REQUIRES_PUBLIC_VIDEO_URL>",
        }
        if trial_reel:
            container_payload["trial_params"] = json.dumps({"graduation_strategy": "MANUAL"})

        if dry_run:
            return PublishResult(
                video_id=video_entry.video_id,
                video_sha256=video_hash,
                platform="instagram",
                account_id=self.account_id,
                status="dry_run",
                dry_run=True,
                scheduled_at=schedule_iso,
                warnings=warnings,
                metadata={"planned_container": container_payload, "trial_reel": trial_reel},
            )

        # Refuse premature live publication when a future schedule_at is requested
        if schedule_at is not None and schedule_at.astimezone(timezone.utc) > datetime.now(timezone.utc) + timedelta(seconds=60):
            return self._fail(
                video_id=video_entry.video_id,
                video_hash=video_hash,
                platform="instagram",
                dry_run=False,
                schedule_iso=schedule_iso,
                error=(
                    "Instagram Graph API does not support native future scheduling; refusing premature live "
                    "publish. Use --dry-run to queue schedule_at in the ledger or omit --schedule-at to publish now."
                ),
                warnings=warnings,
            )

        ok, issues = self.validate_credentials()
        if not ok:
            return self._fail(
                video_id=video_entry.video_id,
                video_hash=video_hash,
                platform="instagram",
                dry_run=False,
                schedule_iso=schedule_iso,
                error="; ".join(issues),
                warnings=warnings,
            )

        if not video_url or not _is_valid_public_https_url(video_url):
            return self._fail(
                video_id=video_entry.video_id,
                video_hash=video_hash,
                platform="instagram",
                dry_run=False,
                schedule_iso=schedule_iso,
                error=(
                    "Instagram Reels API requires a publicly reachable HTTPS video_url. "
                    "Pass --media-base-url https://... or set META_MEDIA_BASE_URL."
                ),
                warnings=warnings,
            )

        auth_headers = {"Authorization": f"Bearer {self.access_token}"}

        try:
            with httpx.Client(transport=self._transport, timeout=self.timeout_sec) as client:
                # 1. Create media container
                create_params = {**container_payload, "access_token": self.access_token}
                create_resp = self._request_with_retry(
                    client,
                    "POST",
                    f"{META_GRAPH_BASE}/{self.ig_account_id}/media",
                    data=create_params,
                )
                if create_resp.status_code not in (200, 201):
                    if trial_reel and _is_trial_eligibility_error(create_resp.status_code, create_resp.text):
                        safe_err = redact_secrets(
                            f"HTTP {create_resp.status_code}: {create_resp.text[:250]}",
                            self.access_token,
                        )
                        files = write_trial_reel_handoff_packet(
                            handoff_dir=handoff_dir,
                            video_entry=video_entry,
                            schedule_at=schedule_iso,
                            api_error=safe_err,
                        )
                        warnings.append(
                            "Account not eligible/permitted for Instagram trial_params API; "
                            "generated manual Trial Reels handoff packet."
                        )
                        return PublishResult(
                            video_id=video_entry.video_id,
                            video_sha256=video_hash,
                            platform="instagram",
                            account_id=self.account_id,
                            status="handoff_required",
                            dry_run=False,
                            scheduled_at=schedule_iso,
                            warnings=warnings,
                            handoff_files=files,
                            metadata={"trial_reel_fallback": True},
                        )
                    return self._fail(
                        video_id=video_entry.video_id,
                        video_hash=video_hash,
                        platform="instagram",
                        dry_run=False,
                        schedule_iso=schedule_iso,
                        error=f"Instagram container creation failed (HTTP {create_resp.status_code}): {create_resp.text[:300]}",
                        warnings=warnings,
                    )

                creation_id = create_resp.json().get("id")
                if not creation_id:
                    return self._fail(
                        video_id=video_entry.video_id,
                        video_hash=video_hash,
                        platform="instagram",
                        dry_run=False,
                        schedule_iso=schedule_iso,
                        error="Instagram container creation response missing 'id'.",
                        warnings=warnings,
                    )

                # 2. Poll container processing status with bounded timeout AND attempt cap (token in header, not URL)
                deadline = time.monotonic() + self.poll_timeout_sec
                status_code_val = "IN_PROGRESS"
                poll_attempts = 0
                while True:
                    poll_attempts += 1
                    poll_resp = self._request_with_retry(
                        client,
                        "GET",
                        f"{META_GRAPH_BASE}/{creation_id}",
                        headers=auth_headers,
                        params={"fields": "status_code,status"},
                    )
                    if poll_resp.status_code != 200:
                        return self._fail(
                            video_id=video_entry.video_id,
                            video_hash=video_hash,
                            platform="instagram",
                            dry_run=False,
                            schedule_iso=schedule_iso,
                            error=f"Instagram status poll failed (HTTP {poll_resp.status_code}): {poll_resp.text[:250]}",
                            warnings=warnings,
                        )
                    poll_data = poll_resp.json()
                    status_code_val = str(poll_data.get("status_code", "")).upper()
                    if status_code_val == "FINISHED":
                        break
                    if status_code_val in {"ERROR", "EXPIRED"}:
                        return self._fail(
                            video_id=video_entry.video_id,
                            video_hash=video_hash,
                            platform="instagram",
                            dry_run=False,
                            schedule_iso=schedule_iso,
                            error=f"Instagram container processing failed: {poll_data}",
                            warnings=warnings,
                        )
                    if time.monotonic() >= deadline or poll_attempts >= self.max_poll_attempts:
                        return self._fail(
                            video_id=video_entry.video_id,
                            video_hash=video_hash,
                            platform="instagram",
                            dry_run=False,
                            schedule_iso=schedule_iso,
                            error=(
                                f"Instagram container processing timed out after {self.poll_timeout_sec}s / "
                                f"{poll_attempts} polls (last status={status_code_val})."
                            ),
                            warnings=warnings,
                        )
                    if self.poll_interval_sec > 0:
                        time.sleep(self.poll_interval_sec)

                # 3. Publish finished container
                pub_resp = self._request_with_retry(
                    client,
                    "POST",
                    f"{META_GRAPH_BASE}/{self.ig_account_id}/media_publish",
                    data={"creation_id": creation_id, "access_token": self.access_token},
                )
                if pub_resp.status_code not in (200, 201):
                    return self._fail(
                        video_id=video_entry.video_id,
                        video_hash=video_hash,
                        platform="instagram",
                        dry_run=False,
                        schedule_iso=schedule_iso,
                        error=f"Instagram media_publish failed (HTTP {pub_resp.status_code}): {pub_resp.text[:300]}",
                        warnings=warnings,
                    )

                post_id = pub_resp.json().get("id")
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            return self._fail(
                video_id=video_entry.video_id,
                video_hash=video_hash,
                platform="instagram",
                dry_run=False,
                schedule_iso=schedule_iso,
                error=f"Instagram publish error: {exc}",
                warnings=warnings,
            )

        return PublishResult(
            video_id=video_entry.video_id,
            video_sha256=video_hash,
            platform="instagram",
            account_id=self.account_id,
            status="published",
            dry_run=False,
            platform_post_id=post_id,
            scheduled_at=schedule_iso,
            warnings=warnings,
            metadata={"creation_id": creation_id, "trial_reel": trial_reel},
        )

    def _publish_facebook(
        self,
        video_entry: RenderedVideoRecord,
        video_hash: str,
        schedule_at: datetime | None,
        schedule_iso: str | None,
        dry_run: bool,
    ) -> PublishResult:
        caption = _format_caption(video_entry.caption, video_entry.hashtags)
        finish_payload: dict[str, Any] = {
            "upload_phase": "finish",
            "description": caption,
            "video_state": "SCHEDULED" if schedule_at is not None else "PUBLISHED",
        }
        if schedule_at is not None:
            now_utc = datetime.now(timezone.utc)
            sched_utc = schedule_at.astimezone(timezone.utc)
            min_sched = now_utc + timedelta(seconds=FB_MIN_SCHEDULE_LEAD_SEC)
            max_sched = now_utc + timedelta(days=FB_MAX_SCHEDULE_LEAD_DAYS)
            if sched_utc < min_sched or sched_utc > max_sched:
                return self._fail(
                    video_id=video_entry.video_id,
                    video_hash=video_hash,
                    platform="facebook",
                    dry_run=dry_run,
                    schedule_iso=schedule_iso,
                    error=(
                        f"Facebook Reels scheduled_publish_time must be between 10 minutes and "
                        f"30 days in the future (got {sched_utc.isoformat()})."
                    ),
                )
            finish_payload["scheduled_publish_time"] = int(sched_utc.timestamp())

        if dry_run:
            return PublishResult(
                video_id=video_entry.video_id,
                video_sha256=video_hash,
                platform="facebook",
                account_id=self.account_id,
                status="dry_run",
                dry_run=True,
                scheduled_at=schedule_iso,
                metadata={"planned_finish": finish_payload},
            )

        ok, issues = self.validate_credentials()
        if not ok:
            return self._fail(
                video_id=video_entry.video_id,
                video_hash=video_hash,
                platform="facebook",
                dry_run=False,
                schedule_iso=schedule_iso,
                error="; ".join(issues),
            )

        video_path = Path(video_entry.output_path)
        if not video_path.is_file() or video_path.stat().st_size <= 0:
            return self._fail(
                video_id=video_entry.video_id,
                video_hash=video_hash,
                platform="facebook",
                dry_run=False,
                schedule_iso=schedule_iso,
                error=f"Video file missing or empty: {video_path}",
            )

        video_bytes = video_path.read_bytes()
        try:
            with httpx.Client(transport=self._transport, timeout=self.timeout_sec) as client:
                # 1. Start Facebook Reels upload session
                start_resp = self._request_with_retry(
                    client,
                    "POST",
                    f"{META_GRAPH_BASE}/{self.fb_page_id}/video_reels",
                    data={"upload_phase": "start", "access_token": self.access_token},
                )
                if start_resp.status_code not in (200, 201):
                    return self._fail(
                        video_id=video_entry.video_id,
                        video_hash=video_hash,
                        platform="facebook",
                        dry_run=False,
                        schedule_iso=schedule_iso,
                        error=f"Facebook Reels start failed (HTTP {start_resp.status_code}): {start_resp.text[:300]}",
                    )

                start_data = start_resp.json()
                fb_video_id = start_data.get("video_id")
                upload_url = start_data.get("upload_url")
                if not fb_video_id or not upload_url:
                    return self._fail(
                        video_id=video_entry.video_id,
                        video_hash=video_hash,
                        platform="facebook",
                        dry_run=False,
                        schedule_iso=schedule_iso,
                        error="Facebook Reels start response missing video_id or upload_url.",
                    )

                # 2. Upload binary video bytes
                up_resp = self._request_with_retry(
                    client,
                    "POST",
                    upload_url,
                    headers={
                        "Authorization": f"OAuth {self.access_token}",
                        "offset": "0",
                        "file_size": str(len(video_bytes)),
                        "Content-Type": "application/octet-stream",
                    },
                    content=video_bytes,
                )
                if up_resp.status_code not in (200, 201):
                    return self._fail(
                        video_id=video_entry.video_id,
                        video_hash=video_hash,
                        platform="facebook",
                        dry_run=False,
                        schedule_iso=schedule_iso,
                        error=f"Facebook Reels binary upload failed (HTTP {up_resp.status_code}): {up_resp.text[:300]}",
                    )

                # 3. Finish & schedule/publish
                fin_resp = self._request_with_retry(
                    client,
                    "POST",
                    f"{META_GRAPH_BASE}/{self.fb_page_id}/video_reels",
                    data={
                        **finish_payload,
                        "video_id": fb_video_id,
                        "access_token": self.access_token,
                    },
                )
                if fin_resp.status_code not in (200, 201):
                    return self._fail(
                        video_id=video_entry.video_id,
                        video_hash=video_hash,
                        platform="facebook",
                        dry_run=False,
                        schedule_iso=schedule_iso,
                        error=f"Facebook Reels finish failed (HTTP {fin_resp.status_code}): {fin_resp.text[:300]}",
                    )

                fin_data = fin_resp.json()
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            return self._fail(
                video_id=video_entry.video_id,
                video_hash=video_hash,
                platform="facebook",
                dry_run=False,
                schedule_iso=schedule_iso,
                error=f"Facebook Reels publish error: {exc}",
            )

        return PublishResult(
            video_id=video_entry.video_id,
            video_sha256=video_hash,
            platform="facebook",
            account_id=self.account_id,
            status="scheduled" if schedule_at is not None else "published",
            dry_run=False,
            platform_post_id=str(fb_video_id),
            scheduled_at=schedule_iso,
            metadata={"facebook_response": fin_data},
        )

    def schedule_or_publish(
        self,
        video_entry: RenderedVideoRecord,
        schedule_at: datetime | None = None,
        dry_run: bool = True,
        **options: Any,
    ) -> PublishResult:
        video_path = Path(video_entry.output_path)
        video_hash = sha256_file(video_path) if video_path.is_file() else ""
        if schedule_at is not None and schedule_at.tzinfo is None:
            return self._fail(
                video_id=video_entry.video_id,
                video_hash=video_hash,
                platform=self.platform,
                dry_run=dry_run,
                schedule_iso=None,
                error="Meta schedule_at must be timezone-aware (UTC).",
            )
        schedule_iso = (
            schedule_at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            if schedule_at is not None
            else None
        )
        if self.platform == "instagram":
            return self._publish_instagram(video_entry, video_hash, schedule_at, schedule_iso, dry_run, options)
        return self._publish_facebook(video_entry, video_hash, schedule_at, schedule_iso, dry_run)
