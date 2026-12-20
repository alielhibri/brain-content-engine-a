"""Unit & integration tests for Goal 4 Tailscale Web Review Gallery & Control Room."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from src.models import (
    CommercialValidationGates,
    CostLedger,
    QACheckDetail,
    QAResult,
    RenderedVideoRecord,
    RunManifest,
    VariantStrategySummary,
)
from src.publish.ledger import ContentLedger
from src.publish.youtube import YouTubeShortsPublisher
from src.web.app import create_app


def _make_real_mp4(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x568:rate=15:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check=True,
    )


def _seed_sample_run(out_dir: Path, run_id: str = "20261220T100000Z_demo_run") -> Path:
    run_dir = out_dir / run_id
    v_good_path = run_dir / "videos" / "clip01_v01.mp4"
    v_bad_path = run_dir / "videos" / "clip01_v02.mp4"
    _make_real_mp4(v_good_path)
    _make_real_mp4(v_bad_path)

    good_vid = RenderedVideoRecord(
        video_id="clip01_v01",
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
        caption="High retention breakdown. Sponsored by Brain Content Division.",
        hashtags=["#ad", "#braincontent"],
        output_path=str(v_good_path),
        subtitle_path=str(run_dir / "subtitles" / "clip01.ass"),
        encoder_used="libx264",
        render_duration_sec=14.2,
        file_size_bytes=v_good_path.stat().st_size,
        qa=QAResult(
            passed=True,
            checks={
                "resolution": QACheckDetail(passed=True, message="1080x1920", value="1080x1920"),
                "audio_non_silent": QACheckDetail(passed=True, message="-18dB", value=-18.0),
            },
            errors=[],
        ),
    )
    bad_vid = RenderedVideoRecord(
        video_id="clip01_v02",
        clip_index=1,
        variant_index=2,
        hook_style="Bold Claim",
        hook_banner_text="FAILED QA TEST",
        opening_sfx="impact",
        visual_variation="cut_in",
        start_sec=0.0,
        end_sec=32.0,
        duration_sec=32.0,
        title="Broken Video",
        caption="Sponsored by Brain Content Division.",
        hashtags=["#ad", "#braincontent"],
        output_path=str(v_bad_path),
        subtitle_path=str(run_dir / "subtitles" / "clip01.ass"),
        encoder_used="libx264",
        render_duration_sec=11.0,
        file_size_bytes=v_bad_path.stat().st_size,
        qa=QAResult(passed=False, checks={}, errors=["audio_non_silent: silent"]),
    )

    manifest = RunManifest(
        run_id=run_id,
        input_source="source.mp4",
        resolved_video_path=str(run_dir / "source.mp4"),
        transcript_source="sidecar_subtitles",
        renderer_name="ffmpeg_pillow_ass",
        campaign={
            "campaign_name": "demo_campaign",
            "platform": "youtube_shorts",
            "required_hashtags": ["#ad", "#braincontent"],
            "required_disclosures": ["Sponsored by Brain Content Division."],
        },
        variant_strategy=VariantStrategySummary(
            num_clips=1,
            variants_per_clip=2,
            total_expected_videos=2,
            total_rendered_videos=2,
            total_qa_passed=1,
            label="1x2",
        ),
        videos=[good_vid, bad_vid],
        cost_ledger=CostLedger(
            llm_provider="deepseek",
            llm_model="deepseek-chat",
            input_tokens=2000,
            output_tokens=600,
            total_tokens=2600,
            llm_cost_usd=0.0012,
            total_cost_usd=0.0012,
            cost_per_video_usd=0.0006,
            total_render_duration_sec=25.2,
            avg_render_duration_sec=12.6,
        ),
        commercial_validation_gates=CommercialValidationGates(finished=False, published=False),
    )
    m_path = run_dir / "manifest.json"
    m_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return m_path


def test_auth_enforcement_token_set_vs_unset(tmp_path: Path) -> None:
    out_dir = tmp_path / "output"
    db_path = tmp_path / "data" / "content.db"
    _seed_sample_run(out_dir)

    # 1. Unset token -> open access
    open_client = TestClient(create_app(output_dir=out_dir, db_path=db_path, ui_token=""))
    assert open_client.get("/").status_code == 200
    assert open_client.get("/healthz").json() == {"status": "ok"}

    # 2. Token set -> blocks unauthenticated requests, allows Bearer & login cookie
    secret = "brain-tailscale-secret-token-99"
    auth_client = TestClient(create_app(output_dir=out_dir, db_path=db_path, ui_token=secret))

    assert auth_client.get("/", follow_redirects=False).status_code == 303
    assert auth_client.get("/runs/20261220T100000Z_demo_run/media/clip01_v01.mp4").status_code == 401
    assert auth_client.post(
        "/api/runs/20261220T100000Z_demo_run/videos/clip01_v01/review",
        json={"decision": "approved"},
    ).status_code == 401

    # Wrong token fails
    assert auth_client.get("/", headers={"Authorization": "Bearer wrong-token"}, follow_redirects=False).status_code == 303
    assert auth_client.post("/login", data={"token": "wrong"}).status_code == 401

    # Valid Bearer header works
    assert auth_client.get("/", headers={"Authorization": f"Bearer {secret}"}).status_code == 200

    # Valid login form sets cookie session
    login_resp = auth_client.post("/login", data={"token": secret}, follow_redirects=False)
    assert login_resp.status_code == 303
    assert auth_client.get("/").status_code == 200


def test_path_traversal_and_http_range_206_streaming(tmp_path: Path) -> None:
    out_dir = tmp_path / "output"
    db_path = tmp_path / "data" / "content.db"
    _seed_sample_run(out_dir)
    # Put a sensitive file outside output_dir
    (tmp_path / "secret.txt").write_text("TOP_SECRET", encoding="utf-8")

    client = TestClient(create_app(output_dir=out_dir, db_path=db_path, ui_token=""))

    # Path traversal attempts must be strictly blocked (403 or 404)
    for bad_url in (
        "/runs/..%2Fsecret.txt",
        "/runs/20261220T100000Z_demo_run/media/..%2F..%2Fsecret.txt",
        "/runs/20261220T100000Z_demo_run/media/manifest.json",
    ):
        resp = client.get(bad_url)
        assert resp.status_code in (403, 404), f"Unexpected status {resp.status_code} for {bad_url}"
        assert "TOP_SECRET" not in resp.text

    # Real HTTP Range 206 Partial Content streaming on real .mp4
    media_url = "/runs/20261220T100000Z_demo_run/media/clip01_v01.mp4"
    full_size = (out_dir / "20261220T100000Z_demo_run" / "videos" / "clip01_v01.mp4").stat().st_size

    r206 = client.get(media_url, headers={"Range": "bytes=0-1023"})
    assert r206.status_code == 206
    assert r206.headers["accept-ranges"] == "bytes"
    assert r206.headers["content-range"] == f"bytes 0-1023/{full_size}"
    assert len(r206.content) == 1024

    # Invalid/unsatisfiable range -> 416
    r416 = client.get(media_url, headers={"Range": f"bytes={full_size + 500}-"})
    assert r416.status_code == 416


def test_xss_escaping_on_untrusted_reel_inbox_text(tmp_path: Path) -> None:
    out_dir = tmp_path / "output"
    db_path = tmp_path / "data" / "content.db"
    ledger = ContentLedger(db_path=db_path)

    # Directly insert raw HTML/XSS payload into SQLite to prove template autoescaping protects UI
    xss_payload = '<script>window.__xss=1</script><img src=x onerror="alert(1)">'
    ledger.upsert_research_reference(
        source_type="reel_inbox",
        external_id="xss_1",
        creator_handle="@evil<script>",
        url="https://instagram.com/reel/1",
        untrusted_title=xss_payload,
        untrusted_caption=xss_payload,
        untrusted_transcript=xss_payload,
        tags=["#<script>"],
        content_sha256="xss_test_hash_001",
    )

    client = TestClient(create_app(output_dir=out_dir, db_path=db_path, ui_token=""))
    resp = client.get("/research")
    assert resp.status_code == 200
    assert "<script>window.__xss=1</script>" not in resp.text
    assert "&lt;script&gt;window.__xss=1&lt;/script&gt;" in resp.text
    assert "UNTRUSTED_EXTERNAL_DATA" in resp.text


def test_human_review_gates_revenue_and_publish_safety_enforcement(tmp_path: Path) -> None:
    out_dir = tmp_path / "output"
    db_path = tmp_path / "data" / "content.db"
    run_id = "20261220T100000Z_demo_run"
    manifest_path = _seed_sample_run(out_dir, run_id=run_id)

    live_http_calls = {"n": 0}

    def yt_handler(request: httpx.Request) -> httpx.Response:
        live_http_calls["n"] += 1
        if request.method == "POST":
            return httpx.Response(200, headers={"Location": "https://upload.example.test/s1"})
        return httpx.Response(200, json={"id": "yt_web_live_77", "status": {"privacyStatus": "private"}})

    def pub_factory(platform: str, **_kwargs):
        assert platform == "youtube"
        return YouTubeShortsPublisher(
            access_token="fake-yt-tok",
            channel_id="UC_WEB",
            project_verified=True,
            transport=httpx.MockTransport(yt_handler),
            retry_backoff_sec=0.0,
        )

    client = TestClient(
        create_app(
            output_dir=out_dir,
            db_path=db_path,
            ui_token="",
            publisher_factory=pub_factory,
        )
    )
    future_iso = (datetime.now(timezone.utc) + timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. QA-failed video (clip01_v02) is blocked from publish
    r_qa_fail = client.post(
        f"/api/runs/{run_id}/videos/clip01_v02/publish",
        json={"platform": "youtube", "schedule_at": future_iso, "approve": False},
    )
    assert r_qa_fail.status_code == 400
    assert "QA gate" in r_qa_fail.json()["detail"]

    # 2. Live publish blocked when NOT human-approved yet
    r_no_human = client.post(
        f"/api/runs/{run_id}/videos/clip01_v01/publish",
        json={"platform": "youtube", "schedule_at": future_iso, "approve": True, "confirm_live": True},
    )
    assert r_no_human.status_code == 400
    assert "human approval gate" in r_no_human.json()["detail"].lower()
    assert live_http_calls["n"] == 0

    # 3. Default dry-run works without live calls
    r_dry = client.post(
        f"/api/runs/{run_id}/videos/clip01_v01/publish",
        json={"platform": "youtube", "schedule_at": future_iso},
    )
    assert r_dry.status_code == 200
    assert r_dry.json()["dry_run"] is True
    assert r_dry.json()["result"]["status"] == "dry_run"
    assert live_http_calls["n"] == 0

    # 4. Human Reject with reason persists to SQLite, then Approve overrides cleanly
    r_rej = client.post(
        f"/api/runs/{run_id}/videos/clip01_v02/review",
        json={"decision": "rejected", "rejection_reason": "weak hook"},
    )
    assert r_rej.status_code == 200
    assert r_rej.json()["review"]["rejection_reason"] == "weak hook"

    r_app = client.post(
        f"/api/runs/{run_id}/videos/clip01_v01/review",
        json={"decision": "approved"},
    )
    assert r_app.status_code == 200
    assert r_app.json()["review"]["decision"] == "approved"

    # 5. Live publish blocked if confirm_live is False
    r_no_conf = client.post(
        f"/api/runs/{run_id}/videos/clip01_v01/publish",
        json={"platform": "youtube", "schedule_at": future_iso, "approve": True, "confirm_live": False},
    )
    assert r_no_conf.status_code == 400

    # 6. Live publish SUCCEEDS once QA passed + human approved + confirm_live=True
    r_live = client.post(
        f"/api/runs/{run_id}/videos/clip01_v01/publish",
        json={"platform": "youtube", "schedule_at": future_iso, "approve": True, "confirm_live": True},
    )
    assert r_live.status_code == 200
    body = r_live.json()
    assert body["dry_run"] is False
    assert body["result"]["status"] == "scheduled"
    assert body["result"]["platform_post_id"] == "yt_web_live_77"
    assert body["manifest_published_gate_updated"] is True
    assert live_http_calls["n"] == 2
    assert json.loads(manifest_path.read_text())["commercial_validation_gates"]["published"] is True

    # 7. Manual commercial gates & EUR revenue persistence
    r_gates = client.post(
        f"/api/runs/{run_id}/gates",
        json={
            "accepted": True,
            "paid": True,
            "profitable_batch": True,
            "repeated_profitable": False,
            "revenue_amount": 250.50,
            "revenue_currency": "EUR",
            "notes": "Invoice #104 paid",
        },
    )
    assert r_gates.status_code == 200
    gates_saved = json.loads(manifest_path.read_text())["commercial_validation_gates"]
    assert gates_saved["accepted"] is True
    assert gates_saved["paid"] is True
    assert gates_saved["profitable_batch"] is True
    assert gates_saved["repeated_profitable"] is False

    ledger = ContentLedger(db_path=db_path)
    fin = ledger.get_run_financials(run_id)
    assert fin is not None
    assert fin["revenue_amount"] == 250.50
    assert fin["revenue_currency"] == "EUR"

    # 8. Overview, Run Detail, and Ledger pages all render cleanly with persisted state
    assert "Invoice #104 paid" in client.get("/").text
    assert "weak hook" in client.get("/ledger").text
    assert "NOBODY NOTICED THIS" in client.get(f"/runs/{run_id}").text
