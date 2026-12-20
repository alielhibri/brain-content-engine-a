"""Adversarial security & reliability regression tests for Goal 4."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from src.cli import main as cli_main
from src.models import (
    CommercialValidationGates,
    CostLedger,
    QACheckDetail,
    QAResult,
    RenderedVideoRecord,
    RunManifest,
    VariantStrategySummary,
)
from src.publish.ledger import (
    ContentLedger,
    update_manifest_manual_gates,
    update_manifest_published_gate,
)
from src.publish.youtube import YouTubeShortsPublisher
from src.web.app import create_app


def _write_dummy_mp4(path: Path, data: bytes = b"\x00\x00\x00\x18ftypmp42" + b"A" * 2048) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _seed_run(
    out_dir: Path,
    run_id: str = "20261220T120000Z_audit_run",
    *,
    qa_passed: bool = True,
    render_error: str | None = None,
    title: str = "Audit Test Video",
    caption: str = "Breakdown. Sponsored by Brain Content Division.",
    hook_banner_text: str = "HOOK TEXT",
    qa_message: str = "ok",
    output_path_override: str | None = None,
    mp4_bytes: bytes = b"\x00\x00\x00\x18ftypmp42" + b"X" * 2048,
) -> Path:
    run_dir = out_dir / run_id
    video_path = run_dir / "videos" / "clip01_v01.mp4"
    _write_dummy_mp4(video_path, data=mp4_bytes)

    good = RenderedVideoRecord(
        video_id="clip01_v01",
        clip_index=1,
        variant_index=1,
        hook_style="Curiosity",
        hook_banner_text=hook_banner_text,
        opening_sfx="whoosh",
        visual_variation="zoom_punch",
        start_sec=0.0,
        end_sec=20.0,
        duration_sec=20.0,
        title=title,
        caption=caption,
        hashtags=["#ad", "#braincontent"],
        output_path=output_path_override if output_path_override is not None else str(video_path),
        subtitle_path=str(run_dir / "subtitles" / "clip01.ass"),
        encoder_used="libx264",
        render_duration_sec=5.0,
        file_size_bytes=len(mp4_bytes),
        qa=QAResult(
            passed=qa_passed,
            checks={"resolution": QACheckDetail(passed=qa_passed, message=qa_message, value="1080x1920")},
            errors=[] if qa_passed else ["qa_failed"],
        ),
        render_error=render_error,
    )
    manifest = RunManifest(
        run_id=run_id,
        input_source="source.mp4",
        resolved_video_path=str(run_dir / "source.mp4"),
        transcript_source="sidecar_subtitles",
        renderer_name="ffmpeg_pillow_ass",
        campaign={
            "campaign_name": "audit_campaign",
            "platform": "youtube_shorts",
            "required_hashtags": ["#ad", "#braincontent"],
            "required_disclosures": ["Sponsored by Brain Content Division."],
        },
        variant_strategy=VariantStrategySummary(
            num_clips=1,
            variants_per_clip=1,
            total_expected_videos=1,
            total_rendered_videos=1,
            total_qa_passed=1 if qa_passed else 0,
            label="1x1",
        ),
        videos=[good],
        cost_ledger=CostLedger(
            llm_provider="deepseek",
            llm_model="deepseek-chat",
            total_cost_usd=0.001,
            cost_per_video_usd=0.001,
        ),
        commercial_validation_gates=CommercialValidationGates(finished=True, published=False),
    )
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest_path


def _extract_csrf(html: str) -> str:
    m = re.search(r'<meta\s+name="csrf-token"\s+content="([a-f0-9]+)"', html)
    assert m is not None, "Expected csrf-token meta tag in authenticated HTML"
    return m.group(1)


# ---- 1. Auth, CSRF, Session & Header Security ----


def test_auth_covers_all_routes_and_derives_opaque_cookie(tmp_path: Path) -> None:
    out_dir = tmp_path / "output"
    db_path = tmp_path / "data" / "content.db"
    run_id = "20261220T120000Z_audit_run"
    _seed_run(out_dir, run_id=run_id)
    secret = "super-secret-ui-token-xyz-123"

    client = TestClient(create_app(output_dir=out_dir, db_path=db_path, ui_token=secret))

    # Public endpoints
    assert client.get("/healthz").status_code == 200
    assert client.get("/login").status_code == 200

    # Protected HTML pages redirect to /login (or 401 for Accept: application/json)
    for page in ("/", f"/runs/{run_id}", "/research", "/ledger"):
        r = client.get(page, follow_redirects=False)
        assert r.status_code == 303, page
        assert r.headers["location"] == "/login"
        r_json = client.get(page, headers={"Accept": "application/json"}, follow_redirects=False)
        assert r_json.status_code == 401, page

    # Protected media and API routes return 401
    assert client.get(f"/runs/{run_id}/media/clip01_v01.mp4").status_code == 401
    assert client.head(f"/runs/{run_id}/media/clip01_v01.mp4").status_code == 401
    assert client.post(f"/api/runs/{run_id}/videos/clip01_v01/review", json={"decision": "approved"}).status_code == 401
    assert client.post(f"/api/runs/{run_id}/gates", json={"accepted": True}).status_code == 401
    assert client.post(f"/api/runs/{run_id}/videos/clip01_v01/publish", json={"platform": "youtube"}).status_code == 401

    # Non-ASCII tokens must NOT cause HTTP 500 TypeError in hmac.compare_digest
    assert client.get(
        f"/runs/{run_id}/media/clip01_v01.mp4",
        headers={b"authorization": b"Bearer \xe9-non-ascii-token"},
    ).status_code == 401
    assert client.post("/login", data={"token": "é-non-ascii"}).status_code == 401

    # Reflected ?error= query string must NOT spoof login page content
    login_html = client.get("/login?error=PHISHING_SEND_TOKEN_TO_EVIL").text
    assert "PHISHING_SEND_TOKEN_TO_EVIL" not in login_html

    # Login sets opaque HMAC-derived cookie (never raw BRAIN_UI_TOKEN) with strict attributes
    login_resp = client.post("/login", data={"token": secret}, follow_redirects=False)
    assert login_resp.status_code == 303
    set_cookie = login_resp.headers.get("set-cookie", "")
    assert "httponly" in set_cookie.lower()
    assert "samesite=strict" in set_cookie.lower()
    assert secret not in set_cookie

    # Security headers present on HTML and API responses
    home = client.get("/")
    assert home.status_code == 200
    assert home.headers["x-content-type-options"] == "nosniff"
    assert home.headers["x-frame-options"] == "DENY"
    assert home.headers["referrer-policy"] == "same-origin"
    assert "script-src 'self'" in home.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in home.headers["content-security-policy"]


def test_whitespace_token_treated_as_unset_and_login_sets_no_cookie(tmp_path: Path) -> None:
    out_dir = tmp_path / "output"
    db_path = tmp_path / "data" / "content.db"
    _seed_run(out_dir)

    client = TestClient(create_app(output_dir=out_dir, db_path=db_path, ui_token="   "))
    assert client.get("/").status_code == 200
    resp = client.post("/login", data={"token": "arbitrary"}, follow_redirects=False)
    assert resp.status_code == 303
    assert "set-cookie" not in {k.lower() for k in resp.headers.keys()}


def test_csrf_protection_on_cookie_auth_and_cross_origin(tmp_path: Path) -> None:
    out_dir = tmp_path / "output"
    db_path = tmp_path / "data" / "content.db"
    run_id = "20261220T120000Z_audit_run"
    _seed_run(out_dir, run_id=run_id)
    secret = "csrf-test-token-777"

    client = TestClient(create_app(output_dir=out_dir, db_path=db_path, ui_token=secret))

    # Cross-origin login blocked
    assert client.post(
        "/login",
        data={"token": secret},
        headers={"Origin": "https://evil.example"},
    ).status_code == 403
    assert client.post(
        "/login",
        data={"token": secret},
        headers={"Origin": "null"},
    ).status_code == 403

    # Authenticate via cookie
    assert client.post("/login", data={"token": secret}, follow_redirects=False).status_code == 303
    csrf = _extract_csrf(client.get("/").text)

    # Cookie-authenticated POST without CSRF token -> 403
    for path, body in (
        (f"/api/runs/{run_id}/videos/clip01_v01/review", {"decision": "approved"}),
        (f"/api/runs/{run_id}/gates", {"accepted": True}),
        (f"/api/runs/{run_id}/videos/clip01_v01/publish", {"platform": "youtube"}),
    ):
        assert client.post(path, json=body).status_code == 403, path
        assert client.post(path, json=body, headers={"X-CSRF-Token": "wrong"}).status_code == 403, path

    # Cross-origin / different-port / Sec-Fetch-Site blocked even WITH valid CSRF token
    for bad_hdrs in (
        {"X-CSRF-Token": csrf, "Origin": "https://evil.example"},
        {"X-CSRF-Token": csrf, "Origin": "http://testserver:9999"},
        {"X-CSRF-Token": csrf, "Origin": "null"},
        {"X-CSRF-Token": csrf, "Referer": "https://evil.example/page"},
        {"X-CSRF-Token": csrf, "Sec-Fetch-Site": "cross-site"},
    ):
        assert client.post(
            f"/api/runs/{run_id}/videos/clip01_v01/review",
            json={"decision": "approved"},
            headers=bad_hdrs,
        ).status_code == 403

    # Same-origin + valid CSRF token succeeds
    ok = client.post(
        f"/api/runs/{run_id}/videos/clip01_v01/review",
        json={"decision": "approved"},
        headers={"X-CSRF-Token": csrf, "Origin": "http://testserver"},
    )
    assert ok.status_code == 200

    # Logout CSRF blocked without token, allowed with token
    assert client.post("/logout", follow_redirects=False).status_code == 403
    assert client.post("/logout", data={"csrf_token": csrf}, follow_redirects=False).status_code == 303

    # Non-cookie Bearer / X-Brain-Token API calls work without CSRF token
    bearer_client = TestClient(create_app(output_dir=out_dir, db_path=db_path, ui_token=secret))
    assert bearer_client.post(
        f"/api/runs/{run_id}/videos/clip01_v01/review",
        json={"decision": "rejected", "rejection_reason": "test"},
        headers={"Authorization": f"Bearer {secret}"},
    ).status_code == 200
    assert bearer_client.post(
        f"/api/runs/{run_id}/gates",
        json={"accepted": True},
        headers={"X-Brain-Token": secret},
    ).status_code == 200


def test_secret_redaction_and_no_stack_trace_leak(tmp_path: Path) -> None:
    out_dir = tmp_path / "output"
    db_path = tmp_path / "data" / "content.db"
    run_id = "20261220T120000Z_audit_run"
    _seed_run(out_dir, run_id=run_id)
    ui_secret = "ui-secret-token-should-never-leak"

    def exploding_factory(platform: str, **_kwargs):
        raise RuntimeError(f"boom with token={ui_secret} and https://api.test/?access_token=abc123secret")

    client = TestClient(
        create_app(output_dir=out_dir, db_path=db_path, ui_token=ui_secret, publisher_factory=exploding_factory)
    )
    r = client.post(
        f"/api/runs/{run_id}/videos/clip01_v01/publish",
        json={"platform": "youtube"},
        headers={"Authorization": f"Bearer {ui_secret}"},
    )
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert ui_secret not in detail
    assert "abc123secret" not in detail
    assert "[REDACTED_SECRET]" in detail
    assert "Traceback" not in detail

    # Corrupted manifest.json returns clean 500 without file paths or tracebacks
    bad_dir = out_dir / "corrupt_run"
    bad_dir.mkdir(parents=True)
    (bad_dir / "manifest.json").write_text("{not valid json", encoding="utf-8")
    r_bad = client.get("/runs/corrupt_run", headers={"Authorization": f"Bearer {ui_secret}"})
    assert r_bad.status_code == 500
    assert str(tmp_path) not in r_bad.text
    assert "Traceback" not in r_bad.text


def test_cli_serve_port_validation_and_non_loopback_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("BRAIN_UI_TOKEN", raising=False)
    # Invalid port fails cleanly
    rc = cli_main(["serve", "--port", "99999", "--output-dir", str(tmp_path / "out")])
    assert rc == 1
    assert "Invalid port" in capsys.readouterr().err

    # Non-loopback host without BRAIN_UI_TOKEN emits warning
    called = {}
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: called.update(kw))
    rc2 = cli_main(
        ["serve", "--host", "100.73.120.42", "--port", "8787", "--output-dir", str(tmp_path / "out"), "--db-path", str(tmp_path / "d.db")]
    )
    assert rc2 == 0
    assert called.get("server_header") is False
    assert "without BRAIN_UI_TOKEN" in capsys.readouterr().err


# ---- 2. Path Traversal, Symlinks & HTTP Range Edge Cases ----


def test_path_traversal_and_symlink_defenses(tmp_path: Path) -> None:
    out_dir = tmp_path / "output"
    db_path = tmp_path / "data" / "content.db"
    run_id = "20261220T120000Z_audit_run"
    _seed_run(out_dir, run_id=run_id)

    outside_secret = tmp_path / "outside_secret.mp4"
    outside_secret.write_bytes(b"OUTSIDE_SECRET_BYTES")

    videos_dir = out_dir / run_id / "videos"
    # 1. Symlink pointing outside output_dir
    (videos_dir / "escape.mp4").symlink_to(outside_secret)
    # 2. Symlink pointing INSIDE output_dir to non-.mp4 manifest.json!
    (videos_dir / "sneaky.mp4").symlink_to(out_dir / run_id / "manifest.json")
    # 3. Non-.mp4 regular file inside videos/
    (videos_dir / "notes.txt").write_text("INTERNAL_NOTE", encoding="utf-8")
    # 4. Symlinked run directory pointing outside output_dir
    outside_run = tmp_path / "outside_run"
    outside_run.mkdir()
    (outside_run / "manifest.json").write_text("{}", encoding="utf-8")
    (out_dir / "linked_run").symlink_to(outside_run)

    # 5. Tampered manifest video referencing sneaky.mp4
    m_path = out_dir / run_id / "manifest.json"
    m_data = json.loads(m_path.read_text(encoding="utf-8"))
    m_data["videos"][0]["output_path"] = str(videos_dir / "sneaky.mp4")
    m_path.write_text(json.dumps(m_data), encoding="utf-8")

    client = TestClient(create_app(output_dir=out_dir, db_path=db_path, ui_token=""))

    for bad_url in (
        f"/runs/{run_id}/media/escape.mp4",
        f"/runs/{run_id}/media/sneaky.mp4",
        f"/runs/{run_id}/media/notes.txt",
        f"/runs/{run_id}/media/..%2f..%2foutside_secret.mp4",
        f"/runs/{run_id}/media/%2e%2e%2fmanifest.json",
        "/runs/..%2foutside_secret.mp4",
        "/runs/linked_run",
        "/runs/linked_run/media/escape.mp4",
    ):
        resp = client.get(bad_url)
        assert resp.status_code in (403, 404), f"{bad_url} -> {resp.status_code}"
        assert b"OUTSIDE_SECRET_BYTES" not in resp.content
        assert b"INTERNAL_NOTE" not in resp.content
        assert b"audit_campaign" not in resp.content

    # Run detail page must NOT emit media_url for symlinked video
    detail = client.get(f"/runs/{run_id}")
    assert detail.status_code == 200
    assert "sneaky.mp4" not in detail.text
    assert "Video file unavailable on disk" in detail.text


def test_http_range_edge_cases_and_empty_file(tmp_path: Path) -> None:
    out_dir = tmp_path / "output"
    db_path = tmp_path / "data" / "content.db"
    run_id = "20261220T120000Z_audit_run"
    payload = bytes(range(256)) * 4  # 1024 bytes
    _seed_run(out_dir, run_id=run_id, mp4_bytes=payload)
    empty_path = out_dir / run_id / "videos" / "empty.mp4"
    empty_path.write_bytes(b"")

    client = TestClient(create_app(output_dir=out_dir, db_path=db_path, ui_token=""))
    media_url = f"/runs/{run_id}/media/clip01_v01.mp4"

    # Malformed / unsatisfiable / huge-integer Range headers -> 416 (never 500)
    for bad_range in (
        "bytes=500-100",
        "bytes=999999999-",
        "bytes=0-1,2-3",
        "bytes=-",
        "bytes=-0",
        "bytes=abc-def",
        "items=0-10",
        f"bytes={'9' * 5000}-",
    ):
        r = client.get(media_url, headers={"Range": bad_range})
        assert r.status_code == 416, f"{bad_range[:40]} -> {r.status_code}"
        assert r.headers["content-range"] == f"bytes */{len(payload)}"

    # Valid suffix range -> last 100 bytes
    r_suf = client.get(media_url, headers={"Range": "bytes=-100"})
    assert r_suf.status_code == 206
    assert r_suf.headers["content-range"] == f"bytes {len(payload) - 100}-{len(payload) - 1}/{len(payload)}"
    assert r_suf.content == payload[-100:]
    assert r_suf.headers["x-content-type-options"] == "nosniff"
    assert "inline" in r_suf.headers["content-disposition"]

    # Case-insensitive range unit
    r_ci = client.get(media_url, headers={"Range": "BYTES=0-9"})
    assert r_ci.status_code == 206
    assert r_ci.content == payload[:10]

    # HEAD returns headers without body
    r_head = client.head(media_url, headers={"Range": "bytes=0-9"})
    assert r_head.status_code == 206
    assert r_head.headers["content-length"] == "10"
    assert r_head.content == b""

    # Empty file edge cases
    empty_url = f"/runs/{run_id}/media/empty.mp4"
    r_empty = client.get(empty_url)
    assert r_empty.status_code == 200
    assert r_empty.headers["content-length"] == "0"
    assert r_empty.content == b""
    assert client.get(empty_url, headers={"Range": "bytes=-100"}).status_code == 416
    assert client.get(empty_url, headers={"Range": "bytes=0-0"}).status_code == 416


# ---- 3. XSS & Untrusted Data Rendering ----


def test_xss_escaping_across_all_templates_and_malformed_research(tmp_path: Path) -> None:
    out_dir = tmp_path / "output"
    db_path = tmp_path / "data" / "content.db"
    run_id = "20261220T120000Z_xss_run"
    xss = '<script>alert("xss")</script><img src=x onerror=alert(1)>'
    _seed_run(
        out_dir,
        run_id=run_id,
        title=xss,
        caption=f"{xss} Sponsored by Brain Content Division.",
        hook_banner_text=xss,
        qa_message=xss,
    )

    ledger = ContentLedger(db_path=db_path)
    ledger.upsert_video_review(run_id=run_id, video_id="clip01_v01", decision="rejected", rejection_reason=xss)
    ledger.upsert_run_financials(run_id=run_id, revenue_amount=10.0, revenue_currency="USD", notes=xss)
    # Insert Reel Inbox entry with malformed non-list tags_json
    ledger.upsert_research_reference(
        source_type="reel_inbox",
        external_id="x1",
        creator_handle=xss,
        url="javascript:alert(1)",
        untrusted_title=xss,
        untrusted_caption=xss,
        untrusted_transcript=xss,
        tags=[],
        content_sha256="hash_xss_2",
    )
    with ledger._connect() as conn:
        conn.execute("UPDATE research_references SET tags_json = '123' WHERE content_sha256 = 'hash_xss_2'")

    # Malformed outlier report + valid XSS outlier report
    res_dir = out_dir / "research"
    res_dir.mkdir(parents=True)
    (res_dir / "outliers_bad.json").write_text('{"niche_name": "broken", "outliers": "nope"}', encoding="utf-8")
    (res_dir / "outliers_good.json").write_text(
        json.dumps(
            {
                "niche_name": xss,
                "generated_at": "2026-12-20T12:00:00Z",
                "quota": {"units_used": 10, "daily_quota_cap": 1000},
                "outliers": [
                    {
                        "rank": 1,
                        "outlier_score": 4.2,
                        "channel_title": xss,
                        "view_count": 50000,
                        "age_hours": 12.0,
                        "title": xss,
                        "why_flagged": xss,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    client = TestClient(create_app(output_dir=out_dir, db_path=db_path, ui_token=""))
    for page in ("/", f"/runs/{run_id}", "/research", "/ledger"):
        resp = client.get(page)
        assert resp.status_code == 200, page
        assert '<script>alert("xss")</script>' not in resp.text, page
        assert 'onerror=alert(1)' not in resp.text or '&lt;img' in resp.text, page
        assert 'javascript:alert(1)' not in resp.text, page

    # Verify static app.js has no dangerous DOM injection sinks and sends X-CSRF-Token
    app_js = Path("src/web/static/app.js").read_text(encoding="utf-8")
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert sink not in app_js
    assert "X-CSRF-Token" in app_js


# ---- 4. Publish Gate & Ledger Integrity ----


def test_publish_gates_cannot_be_bypassed(tmp_path: Path) -> None:
    out_dir = tmp_path / "output"
    db_path = tmp_path / "data" / "content.db"
    run_id_err = "20261220T120000Z_render_err"
    _seed_run(out_dir, run_id=run_id_err, qa_passed=True, render_error="ffmpeg exit 1")

    run_id_ext = "20261220T120000Z_outside_vid"
    outside_mp4 = tmp_path / "ext.mp4"
    _write_dummy_mp4(outside_mp4)
    _seed_run(out_dir, run_id=run_id_ext, output_path_override=str(outside_mp4))

    run_id_ok = "20261220T120000Z_ok"
    _seed_run(out_dir, run_id=run_id_ok)

    live_calls = {"n": 0}

    def yt_handler(request: httpx.Request) -> httpx.Response:
        live_calls["n"] += 1
        return httpx.Response(200, json={"id": "yt_1"})

    def pub_factory(platform: str, **_kw):
        return YouTubeShortsPublisher(
            access_token="tok",
            channel_id="UC",
            project_verified=True,
            transport=httpx.MockTransport(yt_handler),
            retry_backoff_sec=0.0,
        )

    client = TestClient(
        create_app(output_dir=out_dir, db_path=db_path, ui_token="", publisher_factory=pub_factory)
    )
    future_iso = (datetime.now(timezone.utc) + timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")

    # render_error blocks publish even if qa.passed=True
    r_err = client.post(f"/api/runs/{run_id_err}/videos/clip01_v01/publish", json={"platform": "youtube"})
    assert r_err.status_code == 400
    assert "QA gate" in r_err.json()["detail"]

    # Video output_path outside output_dir blocked
    r_ext = client.post(f"/api/runs/{run_id_ext}/videos/clip01_v01/publish", json={"platform": "youtube"})
    assert r_ext.status_code == 403

    # Extra dry_run field rejected with 422
    assert client.post(
        f"/api/runs/{run_id_ok}/videos/clip01_v01/publish",
        json={"platform": "youtube", "dry_run": False},
    ).status_code == 422

    # Non-boolean approve/confirm_live coercion rejected with 422
    assert client.post(
        f"/api/runs/{run_id_ok}/videos/clip01_v01/publish",
        json={"platform": "youtube", "approve": "yes", "confirm_live": 1},
    ).status_code == 422

    # Non-HTTPS media_base_url rejected with 422
    for bad_url in ("http://169.254.169.254/latest", "file:///etc/passwd", "javascript:alert(1)"):
        assert client.post(
            f"/api/runs/{run_id_ok}/videos/clip01_v01/publish",
            json={"platform": "instagram", "media_base_url": bad_url},
        ).status_code == 422

    # confirm_live=True with approve=False stays dry-run (0 live calls)
    r_dry = client.post(
        f"/api/runs/{run_id_ok}/videos/clip01_v01/publish",
        json={"platform": "youtube", "schedule_at": future_iso, "approve": False, "confirm_live": True},
    )
    assert r_dry.status_code == 200
    assert r_dry.json()["dry_run"] is True
    assert live_calls["n"] == 0

    # Approve then reject -> live publish must be blocked
    assert client.post(f"/api/runs/{run_id_ok}/videos/clip01_v01/review", json={"decision": "approved"}).status_code == 200
    assert client.post(
        f"/api/runs/{run_id_ok}/videos/clip01_v01/review",
        json={"decision": "rejected", "rejection_reason": "changed mind"},
    ).status_code == 200
    assert client.post(
        f"/api/runs/{run_id_ok}/videos/clip01_v01/publish",
        json={"platform": "youtube", "schedule_at": future_iso, "approve": True, "confirm_live": True},
    ).status_code == 400
    assert live_calls["n"] == 0


def test_review_and_gates_input_validation_and_ledger_guards(tmp_path: Path) -> None:
    out_dir = tmp_path / "output"
    db_path = tmp_path / "data" / "content.db"
    run_id = "20261220T120000Z_audit_run"
    manifest_path = _seed_run(out_dir, run_id=run_id)
    client = TestClient(create_app(output_dir=out_dir, db_path=db_path, ui_token=""))

    # Review invalid status, unknown field, null byte -> 422
    assert client.post(f"/api/runs/{run_id}/videos/clip01_v01/review", json={"decision": "maybe"}).status_code == 422
    assert client.post(
        f"/api/runs/{run_id}/videos/clip01_v01/review",
        json={"decision": "approved", "extra": "x"},
    ).status_code == 422
    assert client.post(
        f"/api/runs/{run_id}/videos/clip01_v01/review",
        json={"decision": "rejected", "rejection_reason": "bad\x00byte"},
    ).status_code == 422

    # Gates unknown / non-manual keys rejected with 422
    for bad_gates in (
        {"finished": False},
        {"published": True},
        {"bogus_gate": True},
        {"accepted": "false"},
        {"revenue_amount": -5.0},
        {"revenue_amount": True},
        {"revenue_currency": "GBP"},
        {"notes": "bad\x00note"},
    ):
        r = client.post(f"/api/runs/{run_id}/gates", json=bad_gates)
        assert r.status_code == 422, f"{bad_gates} -> {r.status_code}"

    # Non-standard JSON NaN / Infinity / 1e309 / malformed JSON -> 422 (never 500)
    for raw_body in (
        '{"revenue_amount": NaN}',
        '{"revenue_amount": Infinity}',
        '{"revenue_amount": -Infinity}',
        '{"revenue_amount": 1e309}',
        "{malformed json",
    ):
        r = client.post(
            f"/api/runs/{run_id}/gates",
            content=raw_body,
            headers={"Content-Type": "application/json"},
        )
        assert r.status_code == 422, f"{raw_body} -> {r.status_code}"

    # Direct ContentLedger & manifest gate updater guards
    ledger = ContentLedger(db_path=db_path)
    for bad_amt in (math.nan, math.inf, -math.inf, -0.01, True, False, "abc"):
        with pytest.raises(ValueError):
            ledger.upsert_run_financials(run_id=run_id, revenue_amount=bad_amt)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        ledger.upsert_video_review(run_id=run_id, video_id="clip01_v01", decision=123)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        update_manifest_manual_gates(manifest_path, {"accepted": "false"})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        update_manifest_manual_gates(manifest_path, {"published": True})
    with pytest.raises(ValueError):
        update_manifest_published_gate(manifest_path, "false")  # type: ignore[arg-type]


def test_login_page_does_not_leak_csrf_token_and_relative_output_path_publish(tmp_path: Path) -> None:
    out_dir = tmp_path / "output"
    db_path = tmp_path / "data" / "content.db"
    run_id = "20261220T120000Z_rel_run"
    _seed_run(
        out_dir,
        run_id=run_id,
        output_path_override=f"output/{run_id}/videos/clip01_v01.mp4",
    )
    run_id_trav = "20261220T120000Z_trav_run"
    _seed_run(
        out_dir,
        run_id=run_id_trav,
        output_path_override="../outside.mp4",
    )

    secret = "audit-login-csrf-secret-999"
    client = TestClient(create_app(output_dir=out_dir, db_path=db_path, ui_token=secret))

    # Unauthenticated /login must NOT expose the derived CSRF token
    login_html = client.get("/login").text
    assert 'name="csrf-token"' not in login_html

    # Authenticate and extract CSRF token from authenticated overview page
    assert client.post("/login", data={"token": secret}, follow_redirects=False).status_code == 303
    csrf = _extract_csrf(client.get("/").text)
    hdrs = {"X-CSRF-Token": csrf, "Origin": "http://testserver"}

    # Relative output_path inside run's videos/ resolves cleanly across working directories
    r_ok = client.post(
        f"/api/runs/{run_id}/videos/clip01_v01/publish",
        json={"platform": "youtube"},
        headers=hdrs,
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["ok"] is True
    assert r_ok.json()["result"]["status"] == "dry_run"

    # Relative traversal path ("..") is still strictly blocked with 403
    r_trav = client.post(
        f"/api/runs/{run_id_trav}/videos/clip01_v01/publish",
        json={"platform": "youtube"},
        headers=hdrs,
    )
    assert r_trav.status_code == 403

