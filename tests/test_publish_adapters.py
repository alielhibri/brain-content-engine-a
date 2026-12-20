"""Unit & integration tests for official API publishing adapters, ledger, and safety gates."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

from src.cli import main as cli_main
from src.models import (
    CommercialValidationGates,
    CostLedger,
    QAResult,
    RenderedVideoRecord,
    RunManifest,
    VariantStrategySummary,
)
from src.publish.ledger import ContentLedger
from src.publish.meta import MetaReelsPublisher
from src.publish.service import publish_from_manifest
from src.publish.tiktok import TikTokPublisher
from src.publish.youtube import YouTubeShortsPublisher


def _make_video_record(
    video_path: Path,
    *,
    video_id: str = "clip01_v01",
    qa_passed: bool = True,
    caption: str = "High-retention clip. Sponsored by Brain Content Division.",
    hashtags: list[str] | None = None,
) -> RenderedVideoRecord:
    video_path.parent.mkdir(parents=True, exist_ok=True)
    if not video_path.exists():
        video_path.write_bytes(b"fake-mp4-video-content-" + video_id.encode("utf-8"))
    return RenderedVideoRecord(
        video_id=video_id,
        clip_index=1,
        variant_index=1,
        hook_style="Curiosity",
        hook_banner_text="NOBODY NOTICED THIS",
        opening_sfx="whoosh",
        visual_variation="zoom_punch",
        start_sec=0.0,
        end_sec=32.0,
        duration_sec=32.0,
        title="Hidden Detail Everyone Missed",
        caption=caption,
        hashtags=hashtags if hashtags is not None else ["#ad", "#braincontent"],
        output_path=str(video_path),
        subtitle_path=str(video_path.with_suffix(".ass")),
        encoder_used="libx264",
        render_duration_sec=12.5,
        file_size_bytes=video_path.stat().st_size,
        qa=QAResult(
            passed=qa_passed,
            checks={},
            errors=[] if qa_passed else ["resolution: wrong size"],
        ),
    )


def _write_test_manifest(
    tmp_path: Path,
    videos: list[RenderedVideoRecord],
) -> Path:
    manifest = RunManifest(
        run_id="test_pub_run",
        input_source="source.mp4",
        resolved_video_path=str(tmp_path / "source.mp4"),
        transcript_source="sidecar_subtitles",
        renderer_name="ffmpeg_pillow_ass",
        campaign={
            "campaign_name": "test_campaign",
            "platform": "youtube_shorts",
            "required_hashtags": ["#ad", "#braincontent"],
            "required_disclosures": ["Sponsored by Brain Content Division."],
        },
        variant_strategy=VariantStrategySummary(
            num_clips=1,
            variants_per_clip=len(videos),
            total_expected_videos=len(videos),
            total_rendered_videos=len(videos),
            total_qa_passed=sum(1 for v in videos if v.qa.passed),
            label=f"1x{len(videos)}",
        ),
        videos=videos,
        cost_ledger=CostLedger(llm_provider="mock", llm_model="mock-v1"),
        commercial_validation_gates=CommercialValidationGates(finished=True, published=False),
    )
    m_path = tmp_path / "run" / "manifest.json"
    m_path.parent.mkdir(parents=True, exist_ok=True)
    m_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return m_path


def test_youtube_scheduled_publish_at_and_retry_and_unverified_warning(tmp_path: Path) -> None:
    vid = _make_video_record(tmp_path / "v1.mp4")
    future_dt = datetime.now(timezone.utc) + timedelta(hours=6)

    calls: list[tuple[str, str]] = []
    init_payload_captured: dict[str, Any] = {}
    attempts = {"init": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        if request.method == "POST" and "upload/youtube/v3/videos" in str(request.url):
            attempts["init"] += 1
            if attempts["init"] == 1:
                return httpx.Response(503, text="Temporary backend error")
            init_payload_captured.update(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                headers={"Location": "https://upload.example.test/session/abc123"},
            )
        if request.method == "PUT" and "upload.example.test/session/abc123" in str(request.url):
            return httpx.Response(
                200,
                json={"id": "yt_vid_999", "status": {"privacyStatus": "private"}},
            )
        return httpx.Response(404)

    pub = YouTubeShortsPublisher(
        access_token="fake-yt-token",
        channel_id="UC_TEST",
        project_verified=False,
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
    )
    res = pub.schedule_or_publish(vid, schedule_at=future_dt, dry_run=False)

    assert res.status == "scheduled"
    assert res.platform_post_id == "yt_vid_999"
    assert attempts["init"] == 2  # retried transient 503
    assert init_payload_captured["status"]["privacyStatus"] == "private"
    assert init_payload_captured["status"]["publishAt"].endswith("Z")
    assert "#Shorts" in init_payload_captured["snippet"]["title"]
    assert any("Unverified Google API project" in w for w in res.warnings)


def test_youtube_rejects_past_schedule_timestamp(tmp_path: Path) -> None:
    vid = _make_video_record(tmp_path / "v1.mp4")
    past_dt = datetime.now(timezone.utc) - timedelta(hours=1)
    pub = YouTubeShortsPublisher(access_token="tok", project_verified=True)
    res = pub.schedule_or_publish(vid, schedule_at=past_dt, dry_run=True)
    assert res.status == "failed"
    assert "future" in (res.error or "").lower()


def test_meta_instagram_reels_poll_and_publish_success(tmp_path: Path) -> None:
    vid = _make_video_record(tmp_path / "ig1.mp4")
    poll_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.method == "POST" and url.endswith("/17841400001/media"):
            return httpx.Response(200, json={"id": "creation_123"})
        if request.method == "GET" and "/creation_123" in url:
            poll_count["n"] += 1
            status = "IN_PROGRESS" if poll_count["n"] == 1 else "FINISHED"
            return httpx.Response(200, json={"status_code": status})
        if request.method == "POST" and url.endswith("/17841400001/media_publish"):
            return httpx.Response(200, json={"id": "ig_post_555"})
        return httpx.Response(404)

    pub = MetaReelsPublisher(
        platform="instagram",
        access_token="meta-tok",
        ig_account_id="17841400001",
        media_base_url="https://cdn.example.com/clips",
        transport=httpx.MockTransport(handler),
        poll_interval_sec=0.0,
        retry_backoff_sec=0.0,
    )
    res = pub.schedule_or_publish(vid, dry_run=False)
    assert res.status == "published"
    assert res.platform_post_id == "ig_post_555"
    assert poll_count["n"] == 2


def test_meta_instagram_trial_reel_ineligible_falls_back_to_handoff_packet(tmp_path: Path) -> None:
    vid = _make_video_record(tmp_path / "ig_trial.mp4")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and "/media" in str(request.url):
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Invalid parameter: trial_params not eligible for this account",
                        "code": 100,
                    }
                },
            )
        return httpx.Response(404)

    pub = MetaReelsPublisher(
        platform="instagram",
        access_token="meta-tok",
        ig_account_id="17841400001",
        media_base_url="https://cdn.example.com/clips",
        transport=httpx.MockTransport(handler),
        poll_interval_sec=0.0,
        retry_backoff_sec=0.0,
    )
    handoff_dir = tmp_path / "handoff"
    res = pub.schedule_or_publish(vid, dry_run=False, trial_reel=True, handoff_dir=handoff_dir)
    assert res.status == "handoff_required"
    assert len(res.handoff_files) == 2
    for fp in res.handoff_files:
        assert Path(fp).exists()
    md_text = Path([f for f in res.handoff_files if f.endswith(".md")][0]).read_text(encoding="utf-8")
    assert "Manual Instagram Trial Reel Handoff" in md_text
    assert "Sponsored by Brain Content Division." in md_text


def test_meta_facebook_reels_scheduled_publish(tmp_path: Path) -> None:
    vid = _make_video_record(tmp_path / "fb1.mp4")
    future_dt = datetime.now(timezone.utc) + timedelta(hours=3)
    captured_finish: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.method == "POST" and url.endswith("/page_777/video_reels"):
            body = request.content.decode("utf-8")
            if "upload_phase=start" in body:
                return httpx.Response(
                    200,
                    json={"video_id": "fb_reel_888", "upload_url": "https://rupload.facebook.com/upload/fb_reel_888"},
                )
            if "upload_phase=finish" in body:
                captured_finish["body"] = body
                return httpx.Response(200, json={"success": True, "video_id": "fb_reel_888"})
        if request.method == "POST" and "rupload.facebook.com" in url:
            return httpx.Response(200, json={"success": True})
        return httpx.Response(404)

    pub = MetaReelsPublisher(
        platform="facebook",
        access_token="meta-tok",
        fb_page_id="page_777",
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
    )
    res = pub.schedule_or_publish(vid, schedule_at=future_dt, dry_run=False)
    assert res.status == "scheduled"
    assert res.platform_post_id == "fb_reel_888"
    assert "video_state=SCHEDULED" in captured_finish["body"]
    assert "scheduled_publish_time=" in captured_finish["body"]


def test_tiktok_direct_and_inbox_modes(tmp_path: Path) -> None:
    vid = _make_video_record(tmp_path / "tt1.mp4")
    poll_n = {"count": 0}

    def direct_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/post/publish/video/init/"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "publish_id": "tt_pub_direct_1",
                        "upload_url": "https://open-upload.tiktokapis.com/upload/1",
                    },
                    "error": {"code": "ok"},
                },
            )
        if "open-upload.tiktokapis.com" in url and request.method == "PUT":
            return httpx.Response(201)
        if url.endswith("/post/publish/status/fetch/"):
            poll_n["count"] += 1
            st = "PROCESSING_UPLOAD" if poll_n["count"] == 1 else "PUBLISH_COMPLETE"
            return httpx.Response(200, json={"data": {"status": st}, "error": {"code": "ok"}})
        return httpx.Response(404)

    pub_direct = TikTokPublisher(
        access_token="tt-tok",
        open_id="tt_user_1",
        post_mode="direct",
        transport=httpx.MockTransport(direct_handler),
        poll_interval_sec=0.0,
        retry_backoff_sec=0.0,
    )
    res_direct = pub_direct.schedule_or_publish(vid, dry_run=False, post_mode="direct")
    assert res_direct.status == "published"
    assert res_direct.platform_post_id == "tt_pub_direct_1"
    assert poll_n["count"] == 2

    def inbox_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/post/publish/inbox/video/init/"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "publish_id": "tt_pub_inbox_2",
                        "upload_url": "https://open-upload.tiktokapis.com/upload/2",
                    },
                    "error": {"code": "ok"},
                },
            )
        if "open-upload.tiktokapis.com" in url and request.method == "PUT":
            return httpx.Response(200)
        return httpx.Response(404)

    pub_inbox = TikTokPublisher(
        access_token="tt-tok",
        open_id="tt_user_1",
        post_mode="inbox",
        transport=httpx.MockTransport(inbox_handler),
        retry_backoff_sec=0.0,
    )
    res_inbox = pub_inbox.schedule_or_publish(vid, dry_run=False, post_mode="inbox")
    assert res_inbox.status == "inbox_uploaded"
    assert res_inbox.platform_post_id == "tt_pub_inbox_2"
    assert any("Inbox/Drafts" in w for w in res_inbox.warnings)


def test_publish_service_gates_qa_disclosure_approval_dedup_and_manifest_update(tmp_path: Path) -> None:
    good_vid = _make_video_record(tmp_path / "good.mp4", video_id="clip01_v01", qa_passed=True)
    qa_fail_vid = _make_video_record(tmp_path / "bad_qa.mp4", video_id="clip01_v02", qa_passed=False)
    disc_fail_vid = _make_video_record(
        tmp_path / "bad_disc.mp4",
        video_id="clip01_v03",
        qa_passed=True,
        caption="No disclosure here",
        hashtags=["#other"],
    )
    manifest_path = _write_test_manifest(tmp_path, [good_vid, qa_fail_vid, disc_fail_vid])
    db_path = tmp_path / "data" / "content.db"
    ledger = ContentLedger(db_path=db_path)
    assert ledger.journal_mode() == "wal"

    live_calls = {"count": 0}

    def yt_handler(request: httpx.Request) -> httpx.Response:
        live_calls["count"] += 1
        if request.method == "POST":
            return httpx.Response(200, headers={"Location": "https://upload.example.test/s1"})
        return httpx.Response(200, json={"id": "yt_live_001", "status": {"privacyStatus": "private"}})

    publisher = YouTubeShortsPublisher(
        access_token="tok",
        channel_id="UC_MAIN",
        project_verified=True,
        transport=httpx.MockTransport(yt_handler),
        retry_backoff_sec=0.0,
    )

    # 1. Default dry-run: zero HTTP calls, manifest gate remains False, QA & disclosure still enforced
    future_iso = (datetime.now(timezone.utc) + timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
    dry_report = publish_from_manifest(
        manifest_path=manifest_path,
        platform="youtube",
        schedule_at=future_iso,
        approve=False,
        dry_run=True,
        publisher=publisher,
        ledger=ledger,
    )
    assert live_calls["count"] == 0
    assert dry_report.manifest_published_gate_updated is False
    by_id = {r.video_id: r for r in dry_report.results}
    assert by_id["clip01_v01"].status == "dry_run"
    assert by_id["clip01_v02"].status == "rejected_qa"
    assert by_id["clip01_v03"].status == "rejected_disclosure"
    assert json.loads(manifest_path.read_text())["commercial_validation_gates"]["published"] is False

    # 2. Live approved run: only clip01_v01 uploads, manifest published gate flips to True
    live_report = publish_from_manifest(
        manifest_path=manifest_path,
        platform="youtube",
        schedule_at=future_iso,
        approve=True,
        dry_run=False,
        publisher=publisher,
        ledger=ledger,
    )
    assert live_calls["count"] == 2  # init + PUT for clip01_v01 only
    assert live_report.live_success_count == 1
    assert live_report.manifest_published_gate_updated is True
    assert json.loads(manifest_path.read_text())["commercial_validation_gates"]["published"] is True

    # 3. Second live run of same manifest: duplicate-upload guard blocks clip01_v01 (zero new HTTP calls)
    dup_report = publish_from_manifest(
        manifest_path=manifest_path,
        platform="youtube",
        schedule_at=future_iso,
        approve=True,
        dry_run=False,
        publisher=publisher,
        ledger=ledger,
        video_ids=["clip01_v01"],
    )
    assert live_calls["count"] == 2  # no additional HTTP calls!
    assert dup_report.results[0].status == "skipped_duplicate"


def test_cli_publish_defaults_to_dry_run(tmp_path: Path) -> None:
    good_vid = _make_video_record(tmp_path / "cli_good.mp4", video_id="clip01_v01", qa_passed=True)
    manifest_path = _write_test_manifest(tmp_path, [good_vid])
    db_path = tmp_path / "cli_content.db"
    future_iso = (datetime.now(timezone.utc) + timedelta(hours=5)).strftime("%Y-%m-%dT%H:%M:%SZ")

    rc = cli_main(
        [
            "publish",
            "--manifest",
            str(manifest_path),
            "--platform",
            "youtube",
            "--schedule-at",
            future_iso,
            "--db-path",
            str(db_path),
        ]
    )
    assert rc == 0
    rows = ContentLedger(db_path).list_publications(platform="youtube")
    assert len(rows) == 1
    assert rows[0]["status"] == "dry_run"
    assert rows[0]["dry_run"] == 1
