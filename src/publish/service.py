"""Publishing orchestration service enforcing approval, QA, disclosure, and dedup gates."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from src.models import RenderedVideoRecord, RunManifest
from src.publish.base import (
    LIVE_SUCCESS_STATUSES,
    PublishPlatform,
    PublishResult,
    Publisher,
    parse_iso8601_utc,
    redact_secrets,
    sha256_file,
)
from src.publish.ledger import ContentLedger, DEFAULT_DB_PATH, update_manifest_published_gate
from src.publish.meta import MetaReelsPublisher
from src.publish.tiktok import TikTokPublisher
from src.publish.youtube import YouTubeShortsPublisher


@dataclass
class PublishBatchReport:
    run_id: str
    manifest_path: str
    platform: PublishPlatform
    dry_run: bool
    approved: bool
    results: list[PublishResult] = field(default_factory=list)
    manifest_published_gate_updated: bool = False

    @property
    def live_success_count(self) -> int:
        return sum(1 for r in self.results if not r.dry_run and r.status in LIVE_SUCCESS_STATUSES)

    @property
    def failed_or_rejected_count(self) -> int:
        return sum(
            1
            for r in self.results
            if r.status in {"failed", "rejected_qa", "rejected_disclosure"}
        )


def _check_campaign_disclosures_and_hashtags(
    video: RenderedVideoRecord,
    campaign_dict: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Verify required campaign disclosures and hashtags are present before publishing."""
    missing: list[str] = []
    req_disclosures = campaign_dict.get("required_disclosures") or []
    caption_lower = (video.caption or "").lower()
    for disc in req_disclosures:
        if str(disc).strip() and str(disc).strip().lower() not in caption_lower:
            missing.append(f"missing disclosure '{disc}'")

    req_hashtags = campaign_dict.get("required_hashtags") or []
    video_tags_lower = {
        (t.strip() if t.strip().startswith("#") else f"#{t.strip()}").lower()
        for t in (video.hashtags or [])
        if str(t).strip()
    }
    for tag in req_hashtags:
        clean_tag = str(tag).strip()
        if not clean_tag:
            continue
        norm = (clean_tag if clean_tag.startswith("#") else f"#{clean_tag}").lower()
        if norm not in video_tags_lower and norm not in caption_lower:
            missing.append(f"missing required hashtag '{norm}'")

    return len(missing) == 0, missing


def create_publisher(
    platform: PublishPlatform,
    *,
    post_mode: Literal["direct", "inbox"] = "direct",
    media_base_url: str | None = None,
    credentials_path: Path | None = None,
) -> Publisher:
    """Instantiate the official API Publisher adapter for the requested platform."""
    if platform == "youtube":
        return YouTubeShortsPublisher(credentials_path=credentials_path)
    if platform in ("instagram", "facebook"):
        return MetaReelsPublisher(
            platform=platform,
            media_base_url=media_base_url,
            credentials_path=credentials_path,
        )
    if platform == "tiktok":
        return TikTokPublisher(post_mode=post_mode, credentials_path=credentials_path)
    raise ValueError(f"Unsupported publish platform: {platform}")


def publish_from_manifest(
    *,
    manifest_path: Path | str,
    platform: PublishPlatform,
    schedule_at: str | datetime | None = None,
    approve: bool = False,
    dry_run: bool = True,
    trial_reel: bool = False,
    post_mode: Literal["direct", "inbox"] = "direct",
    media_base_url: str | None = None,
    video_ids: list[str] | None = None,
    publisher: Publisher | None = None,
    ledger: ContentLedger | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> PublishBatchReport:
    """Validate and schedule/publish videos from a RunManifest with mandatory safety gates.

    Safety rules:
    - Defaults to dry_run=True. Live API calls ONLY occur when approve=True AND dry_run=False.
    - Never publishes a video whose QA gate failed (video.qa.passed != True).
    - Never publishes a video missing required campaign disclosures or hashtags.
    - Never duplicates a live upload of the same video SHA-256 to the same platform/account.
    - Updates manifest.json commercial_validation_gates.published = True on confirmed live success.
    """
    m_path = Path(manifest_path)
    if not m_path.exists():
        raise FileNotFoundError(f"Manifest not found: {m_path}")

    raw_manifest = json.loads(m_path.read_text(encoding="utf-8"))
    manifest = RunManifest.model_validate(raw_manifest)

    # Strict approval gate: unless explicitly approved AND not dry-run, stay in dry-run mode
    effective_dry_run = True if (dry_run or not approve) else False

    parsed_schedule: datetime | None = None
    if isinstance(schedule_at, str) and schedule_at.strip():
        parsed_schedule = parse_iso8601_utc(schedule_at)
    elif isinstance(schedule_at, datetime):
        if schedule_at.tzinfo is None:
            raise ValueError(
                "schedule_at datetime must be timezone-aware (e.g. timezone.utc)."
            )
        parsed_schedule = schedule_at.astimezone(timezone.utc)

    active_publisher = publisher or create_publisher(
        platform,
        post_mode=post_mode,
        media_base_url=media_base_url,
    )
    active_ledger = ledger or ContentLedger(db_path=db_path)

    selected_videos = manifest.videos
    if video_ids:
        available_ids = {v.video_id for v in manifest.videos}
        unknown_ids = sorted(set(video_ids) - available_ids)
        if unknown_ids:
            raise ValueError(
                f"Unknown video_id(s) not present in manifest {m_path}: {', '.join(unknown_ids)}"
            )
        wanted = set(video_ids)
        selected_videos = [v for v in selected_videos if v.video_id in wanted]

    handoff_dir = m_path.parent / "handoff"
    report = PublishBatchReport(
        run_id=manifest.run_id,
        manifest_path=str(m_path),
        platform=platform,
        dry_run=effective_dry_run,
        approved=approve,
    )

    any_live_success = False

    try:
        for video in selected_videos:
            video_path = Path(video.output_path)
            if not video_path.is_absolute() and not video_path.is_file() and ".." not in video_path.parts:
                candidate_vp = m_path.resolve().parent / "videos" / video_path.name
                if candidate_vp.is_file() and not candidate_vp.is_symlink():
                    video_path = candidate_vp
                    video = video.model_copy(update={"output_path": str(candidate_vp)})
            is_valid_file = video_path.is_file() and video_path.stat().st_size > 0
            video_hash = sha256_file(video_path) if is_valid_file else ""

            # Gate 1: Mandatory QA pass check (never publish a video that failed src/qa.py or errored during render)
            if not video.qa.passed or video.render_error:
                err_detail = "; ".join(video.qa.errors) or video.render_error or "qa.passed=False"
                res = PublishResult(
                    video_id=video.video_id,
                    video_sha256=video_hash,
                    platform=platform,
                    account_id=active_publisher.account_id,
                    status="rejected_qa",
                    dry_run=effective_dry_run,
                    error=f"Blocked by QA gate: video failed deterministic QA ({err_detail}).",
                )
                active_ledger.record_publication(run_id=manifest.run_id, manifest_path=m_path, result=res)
                report.results.append(res)
                continue

            # Gate 2: Video file must exist as a non-empty regular file on disk
            if not is_valid_file:
                res = PublishResult(
                    video_id=video.video_id,
                    video_sha256="",
                    platform=platform,
                    account_id=active_publisher.account_id,
                    status="failed",
                    dry_run=effective_dry_run,
                    error=f"Video file missing or empty on disk: {video_path}",
                )
                active_ledger.record_publication(run_id=manifest.run_id, manifest_path=m_path, result=res)
                report.results.append(res)
                continue

            # Gate 3: Campaign disclosure & required hashtag verification
            disc_ok, missing_items = _check_campaign_disclosures_and_hashtags(video, manifest.campaign)
            if not disc_ok:
                res = PublishResult(
                    video_id=video.video_id,
                    video_sha256=video_hash,
                    platform=platform,
                    account_id=active_publisher.account_id,
                    status="rejected_disclosure",
                    dry_run=effective_dry_run,
                    error=f"Blocked by campaign compliance check: {', '.join(missing_items)}.",
                )
                active_ledger.record_publication(run_id=manifest.run_id, manifest_path=m_path, result=res)
                report.results.append(res)
                continue

            # Gate 4: Duplicate-upload guard (same video SHA-256 + platform + account)
            existing = active_ledger.has_live_publication(
                video_sha256=video_hash,
                platform=platform,
                account_id=active_publisher.account_id,
            )
            if existing is not None:
                res = PublishResult(
                    video_id=video.video_id,
                    video_sha256=video_hash,
                    platform=platform,
                    account_id=active_publisher.account_id,
                    status="skipped_duplicate",
                    dry_run=effective_dry_run,
                    platform_post_id=existing.get("platform_post_id"),
                    scheduled_at=existing.get("scheduled_at"),
                    warnings=[
                        f"Duplicate upload prevented: video SHA-256 already {existing['status']} "
                        f"on {platform}/{active_publisher.account_id} (post_id={existing.get('platform_post_id')})."
                    ],
                )
                active_ledger.record_publication(run_id=manifest.run_id, manifest_path=m_path, result=res)
                report.results.append(res)
                continue

            # Execute publisher adapter with exception isolation so partial batch successes are preserved
            try:
                res = active_publisher.schedule_or_publish(
                    video,
                    schedule_at=parsed_schedule,
                    dry_run=effective_dry_run,
                    trial_reel=trial_reel,
                    post_mode=post_mode,
                    media_base_url=media_base_url,
                    handoff_dir=handoff_dir,
                )
            except Exception as exc:
                secret_token = getattr(active_publisher, "access_token", None)
                res = PublishResult(
                    video_id=video.video_id,
                    video_sha256=video_hash,
                    platform=platform,
                    account_id=active_publisher.account_id,
                    status="failed",
                    dry_run=effective_dry_run,
                    scheduled_at=(
                        parsed_schedule.strftime("%Y-%m-%dT%H:%M:%SZ")
                        if parsed_schedule is not None
                        else None
                    ),
                    error=redact_secrets(f"Publisher adapter error: {exc}", secret_token),
                )

            if not res.video_sha256:
                res.video_sha256 = video_hash
            if effective_dry_run:
                res.dry_run = True

            active_ledger.record_publication(run_id=manifest.run_id, manifest_path=m_path, result=res)
            report.results.append(res)

            if not effective_dry_run and res.status in LIVE_SUCCESS_STATUSES:
                any_live_success = True
    finally:
        if any_live_success:
            update_manifest_published_gate(m_path, published=True)
            report.manifest_published_gate_updated = True

    return report
