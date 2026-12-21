"""Tests for Dead-Space/Loudness QA, Gemini Multimodal Video Critic + Web UI, and Engine C Polish."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.cli import main as cli_main
from src.config import CampaignConfig, FramingMode, Platform, ResourceConfig
from src.engines.physics_2d import generate_physics_video
from src.manifest import build_run_manifest, write_manifest
from src.models import LLMUsage, QAResult, RenderedVideoRecord
from src.publish.ledger import ContentLedger
from src.qa import run_qa_checks
from src.review.video_critic import (
    GeminiVideoCritic,
    MockVideoCritic,
    TimestampedDefect,
    VideoCritique,
    critique_manifest,
)
from src.web.app import create_app


def _make_campaign(min_dur: float = 5.0, max_dur: float = 12.0) -> CampaignConfig:
    return CampaignConfig(
        campaign_name="qa_test",
        platform=Platform.YOUTUBE_SHORTS,
        min_clip_duration_sec=min_dur,
        max_clip_duration_sec=max_dur,
        framing_mode=FramingMode.PODCAST_CENTER,
        num_clips=1,
        variants_per_clip=1,
    )


def _run_ffmpeg(args: list[str]) -> None:
    proc = subprocess.run(["ffmpeg", "-y", "-v", "error", *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr}")


# ---------------------------------------------------------------------------
# Part 1: Deterministic Dead-Space & Loudness QA
# ---------------------------------------------------------------------------


def test_qa_rejects_frozen_tail_video(tmp_path: Path) -> None:
    """Video animated for 2s then frozen for 4s must fail no_frozen_tail."""
    frozen_mp4 = tmp_path / "frozen_tail.mp4"
    _run_ffmpeg(
        [
            "-f", "lavfi", "-i", "testsrc2=size=1080x1920:rate=30:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=6",
            "-vf", "tpad=stop_mode=clone:stop_duration=4",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-t", "6",
            str(frozen_mp4),
        ]
    )
    qa = run_qa_checks(frozen_mp4, _make_campaign(5.0, 10.0), max_frozen_tail_sec=2.5)
    assert qa.passed is False
    assert qa.checks["no_frozen_tail"].passed is False
    assert "Frozen tail" in qa.checks["no_frozen_tail"].message


def test_qa_rejects_mid_video_silence_gap_and_reports_lufs(tmp_path: Path) -> None:
    """Video with a 3s mid-video silence gap must fail no_silence_gaps; LUFS must be reported."""
    gap_mp4 = tmp_path / "silence_gap.mp4"
    # 1.5s tone + 3.0s digital silence + 1.5s tone = 6.0s
    _run_ffmpeg(
        [
            "-f", "lavfi", "-i", "testsrc2=size=1080x1920:rate=30:duration=6",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1.5",
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000:d=3.0",
            "-f", "lavfi", "-i", "sine=frequency=523:sample_rate=48000:duration=1.5",
            "-filter_complex", "[1:a]aformat=channel_layouts=stereo[a1];[3:a]aformat=channel_layouts=stereo[a3];[a1][2:a][a3]concat=n=3:v=0:a=1[aout]",
            "-map", "0:v", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-t", "6",
            str(gap_mp4),
        ]
    )
    qa = run_qa_checks(gap_mp4, _make_campaign(5.0, 10.0), max_silence_gap_sec=2.0)
    assert qa.passed is False
    assert qa.checks["no_silence_gaps"].passed is False
    assert "audio_loudness_lufs" in qa.checks
    assert isinstance(qa.checks["audio_loudness_lufs"].value, float)


def test_qa_rejects_whisper_quiet_lufs(tmp_path: Path) -> None:
    """Audio attenuated to -55 dB must fail audio_loudness_lufs."""
    quiet_mp4 = tmp_path / "quiet.mp4"
    _run_ffmpeg(
        [
            "-f", "lavfi", "-i", "testsrc2=size=1080x1920:rate=30:duration=5",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=5",
            "-af", "volume=-55dB",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-t", "5",
            str(quiet_mp4),
        ]
    )
    qa = run_qa_checks(quiet_mp4, _make_campaign(5.0, 10.0), min_integrated_lufs=-42.0)
    assert qa.passed is False
    assert qa.checks["audio_loudness_lufs"].passed is False


# ---------------------------------------------------------------------------
# Part 2: Reference-Anchored Multimodal Gemini Video Critic + Web UI
# ---------------------------------------------------------------------------


def test_video_critique_verdict_enforcement() -> None:
    c_pass = VideoCritique(
        video_id="v_pass",
        model="gemini-helium",
        hook_score=8.0,
        framing_score=8.0,
        caption_score=8.0,
        pacing_score=7.5,
        audio_score=8.0,
        overall_score=7.5,
        verdict="REJECT",  # validator overrides based on deterministic gate
        critical_defects=[],
    )
    assert c_pass.verdict == "PASS_TO_HUMAN"

    c_defect = VideoCritique(
        video_id="v_defect",
        model="gemini-helium",
        hook_score=9.0,
        framing_score=9.0,
        caption_score=9.0,
        pacing_score=9.0,
        audio_score=9.0,
        overall_score=8.8,
        verdict="PASS_TO_HUMAN",
        critical_defects=[
            TimestampedDefect(timestamp_sec=12.0, category="pacing", description="Frozen ending")
        ],
    )
    assert c_defect.verdict == "REJECT"

    c_low = VideoCritique(
        video_id="v_low",
        model="gemini-helium",
        hook_score=7.0,
        framing_score=7.0,
        caption_score=7.0,
        pacing_score=7.0,
        audio_score=7.0,
        overall_score=7.4,
        verdict="PASS_TO_HUMAN",
        critical_defects=[],
    )
    assert c_low.verdict == "REJECT"


def test_gemini_video_critic_multi_video_upload_cost_and_cleanup(tmp_path: Path) -> None:
    """Verify candidate + 2 reference uploads, X-Goog-Api-Key header only, JSON parse, and DELETE cleanup."""
    cand = tmp_path / "candidate.mp4"
    ref1 = tmp_path / "ref1.mp4"
    ref2 = tmp_path / "ref2.mp4"
    for p in (cand, ref1, ref2):
        p.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 128)

    api_key = "AIzaSyTEST_GEMINI_CRITIC_SECRET_KEY"
    uploaded_names: list[str] = []
    deleted_names: list[str] = []
    upload_counter = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal upload_counter
        # Never leak API key in query string
        assert "key=" not in str(request.url)
        assert request.headers.get("X-Goog-Api-Key") == api_key

        url_str = str(request.url)
        if request.method == "POST" and "/upload/v1beta/files" in url_str:
            upload_counter += 1
            return httpx.Response(
                200,
                headers={"x-goog-upload-url": f"https://generativelanguage.googleapis.com/upload_session/{upload_counter}"},
            )
        if request.method in ("POST", "PUT") and "/upload_session/" in url_str:
            idx = url_str.rsplit("/", 1)[-1]
            fname = f"files/mock_vid_{idx}"
            uploaded_names.append(fname)
            return httpx.Response(
                200,
                json={
                    "file": {
                        "name": fname,
                        "uri": f"https://generativelanguage.googleapis.com/v1beta/{fname}",
                        "state": "ACTIVE",
                    }
                },
            )
        if request.method == "POST" and ":generateContent" in url_str:
            body = json.loads(request.content.decode("utf-8"))
            parts = body["contents"][0]["parts"]
            file_parts = [pt for pt in parts if "file_data" in pt]
            assert len(file_parts) == 3  # 2 refs + 1 candidate
            critique_payload = {
                "hook_score": 8.6,
                "framing_score": 8.4,
                "caption_score": 8.2,
                "pacing_score": 8.5,
                "audio_score": 8.1,
                "overall_score": 8.4,
                "verdict": "PASS_TO_HUMAN",
                "critical_defects": [],
                "actionable_fixes": ["Slightly boost opening visual pop"],
                "reference_comparison_notes": "Matches reference pacing closely.",
            }
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {"content": {"parts": [{"text": json.dumps(critique_payload)}]}}
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 4200,
                        "candidatesTokenCount": 180,
                        "totalTokenCount": 4380,
                    },
                },
            )
        if request.method == "DELETE" and "/v1beta/files/" in url_str:
            fname = "files/" + url_str.rsplit("/files/", 1)[-1]
            deleted_names.append(fname)
            return httpx.Response(200, json={})
        return httpx.Response(404, text=f"unexpected {request.method} {url_str}")

    critic = GeminiVideoCritic(
        api_key=api_key,
        model="gemini-helium",
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        poll_interval_sec=0.0,
    )
    res = critic.critique_video(
        candidate_path=cand,
        video_id="cand_01",
        reference_paths=[ref1, ref2],
    )
    assert res.verdict == "PASS_TO_HUMAN"
    assert res.overall_score == pytest.approx(8.4)
    assert res.uncalibrated_no_references is False
    assert res.reference_count == 2
    assert res.input_tokens == 4200
    assert res.output_tokens == 180
    assert res.estimated_cost_usd > 0.0
    assert sorted(deleted_names) == sorted(uploaded_names)
    assert len(deleted_names) == 3


def test_gemini_video_critic_cleans_up_and_redacts_secrets_on_error(tmp_path: Path) -> None:
    """When generateContent errors with an echoed key, files are still deleted and key is redacted."""
    cand = tmp_path / "cand.mp4"
    cand.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 64)

    secret = "AIzaSyDO_NOT_LEAK_CRITIC_98765"
    deleted: list[str] = []

    def failing_handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if request.method == "POST" and "/upload/v1beta/files" in url_str:
            return httpx.Response(
                200,
                headers={"x-goog-upload-url": "https://generativelanguage.googleapis.com/upload_session/1"},
            )
        if request.method in ("POST", "PUT") and "/upload_session/" in url_str:
            return httpx.Response(
                200,
                json={
                    "file": {
                        "name": "files/err_cand_1",
                        "uri": "https://generativelanguage.googleapis.com/v1beta/files/err_cand_1",
                        "state": "ACTIVE",
                    }
                },
            )
        if request.method == "POST" and ":generateContent" in url_str:
            return httpx.Response(403, text=f"Invalid API key {secret} provided")
        if request.method == "DELETE" and "/v1beta/files/" in url_str:
            deleted.append("files/" + url_str.rsplit("/files/", 1)[-1])
            return httpx.Response(200, json={})
        return httpx.Response(404)

    critic = GeminiVideoCritic(
        api_key=secret,
        transport=httpx.MockTransport(failing_handler),
        max_retries=1,
        retry_backoff_sec=0.0,
        poll_interval_sec=0.0,
    )
    with pytest.raises(RuntimeError) as exc_info:
        critic.critique_video(candidate_path=cand, video_id="err_01", reference_paths=[])
    assert secret not in str(exc_info.value)
    assert "AIzaSy" not in str(exc_info.value)
    assert deleted == ["files/err_cand_1"]


def test_critique_cli_persistence_and_web_ui_filtering_and_xss(tmp_path: Path) -> None:
    """Verify critique CLI updates SQLite + manifest, and Web UI renders/filters/escapes cleanly."""
    output_dir = tmp_path / "output"
    db_path = tmp_path / "content.db"
    run_dir = output_dir / "run_critic_ui"
    videos_dir = run_dir / "videos"
    videos_dir.mkdir(parents=True)

    # Create two dummy mp4 files
    v1_mp4 = videos_dir / "clip_01_v1_pass.mp4"
    v2_mp4 = videos_dir / "clip_01_v2_reject.mp4"
    v1_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"1" * 128)
    v2_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"2" * 128)

    camp = CampaignConfig(
        campaign_name="critic_ui_test",
        platform=Platform.YOUTUBE_SHORTS,
        min_clip_duration_sec=5.0,
        max_clip_duration_sec=12.0,
        framing_mode=FramingMode.PODCAST_CENTER,
        num_clips=1,
        variants_per_clip=2,
    )
    rec1 = RenderedVideoRecord(
        video_id="clip_01_v1_pass",
        clip_index=1,
        variant_index=1,
        hook_style="curiosity",
        hook_banner_text="PASSING HOOK",
        opening_sfx="whoosh",
        visual_variation="zoom",
        start_sec=0.0,
        end_sec=8.0,
        duration_sec=8.0,
        title="Passing Video",
        caption="Caption 1",
        hashtags=["#shorts"],
        output_path=str(v1_mp4),
        subtitle_path="",
        encoder_used="libx264",
        render_duration_sec=1.2,
        file_size_bytes=144,
        qa=QAResult(passed=True, checks={}, errors=[]),
    )
    rec2 = RenderedVideoRecord(
        video_id="clip_01_v2_reject",
        clip_index=1,
        variant_index=2,
        hook_style="question",
        hook_banner_text="REJECTED HOOK",
        opening_sfx="pop",
        visual_variation="cut",
        start_sec=0.0,
        end_sec=8.0,
        duration_sec=8.0,
        title="Rejected Video",
        caption="Caption 2",
        hashtags=["#shorts"],
        output_path=str(v2_mp4),
        subtitle_path="",
        encoder_used="libx264",
        render_duration_sec=1.1,
        file_size_bytes=144,
        qa=QAResult(passed=True, checks={}, errors=[]),
    )
    manifest = build_run_manifest(
        run_id="run_critic_ui",
        input_source="test",
        resolved_video_path=v1_mp4,
        transcript_source="mock",
        transcription_cost_usd=0.0,
        renderer_name="ffmpeg",
        campaign=camp,
        llm_usage=LLMUsage(provider="mock", model="mock", input_tokens=0, output_tokens=0, total_tokens=0, cost_usd=0.0),
        videos=[rec1, rec2],
        dry_run=False,
    )
    manifest_path = write_manifest(manifest, run_dir / "manifest.json")

    # Run CLI critique with --mock-critic (0 references -> uncalibrated_no_references=True)
    rc = cli_main(
        [
            "critique",
            "--manifest", str(manifest_path),
            "--db-path", str(db_path),
            "--mock-critic",
        ]
    )
    assert rc == 0

    # Verify manifest updated atomically
    updated = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert updated["videos"][0]["critique"]["verdict"] == "PASS_TO_HUMAN"
    assert updated["videos"][0]["critique"]["uncalibrated_no_references"] is True

    # Override second video's critique in SQLite to REJECT with XSS payload to test filtering & escaping
    ledger = ContentLedger(db_path)
    xss_critique = VideoCritique(
        video_id="clip_01_v2_reject",
        model="mock-gemini-helium",
        hook_score=4.0,
        framing_score=4.5,
        caption_score=4.2,
        pacing_score=4.0,
        audio_score=4.3,
        overall_score=4.2,
        verdict="REJECT",
        critical_defects=[
            TimestampedDefect(
                timestamp_sec=5.5,
                category="pacing",
                description="<script>alert('xss')</script> Dead tail",
            )
        ],
        actionable_fixes=["Trim ending <b>immediately</b>"],
        reference_comparison_notes="Much slower than reference",
        uncalibrated_no_references=True,
        provider="mock_critic",
    )
    ledger.upsert_video_critique(
        run_id="run_critic_ui",
        video_id="clip_01_v2_reject",
        model=xss_critique.model,
        verdict=xss_critique.verdict,
        overall_score=xss_critique.overall_score,
        hook_score=xss_critique.hook_score,
        framing_score=xss_critique.framing_score,
        caption_score=xss_critique.caption_score,
        pacing_score=xss_critique.pacing_score,
        audio_score=xss_critique.audio_score,
        uncalibrated_no_references=xss_critique.uncalibrated_no_references,
        estimated_cost_usd=xss_critique.estimated_cost_usd,
        critique_payload=xss_critique.model_dump(mode="json"),
    )

    app = create_app(output_dir=output_dir, db_path=db_path)
    client = TestClient(app)

    # Show All -> both videos appear, badges rendered, XSS escaped, uncalibrated warning shown
    resp_all = client.get("/runs/run_critic_ui")
    assert resp_all.status_code == 200
    html_all = resp_all.text
    assert "PASS 8.4" in html_all
    assert "REJECT 4.2" in html_all
    assert "UNCALIBRATED: NO REFERENCE VIDEOS" in html_all
    assert "<script>alert(" not in html_all
    assert "&lt;script&gt;alert(" in html_all
    assert "clip_01_v1_pass" in html_all
    assert "clip_01_v2_reject" in html_all

    # Show Passing Only -> only clip_01_v1_pass appears
    resp_pass = client.get("/runs/run_critic_ui?filter=passing")
    assert resp_pass.status_code == 200
    html_pass = resp_pass.text
    assert "clip_01_v1_pass" in html_pass
    assert "clip_01_v2_reject" not in html_pass


# ---------------------------------------------------------------------------
# Part 3: Engine C Real-Feedback Polish
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["shrinking_ring_escape", "marble_survival_race"])
def test_engine_c_polish_zero_dead_tail_music_bed_and_motion(tmp_path: Path, fmt: str) -> None:
    """Verify both Engine C formats pass dead-tail QA, have driving LUFS audio, and animate cleanly."""
    manifest, m_path = generate_physics_video(
        physics_format=fmt,  # type: ignore[arg-type]
        seed=42,
        duration_sec=16.0,
        output_root=tmp_path / "out_c",
        run_id=f"polish_{fmt}",
        resources=ResourceConfig(use_nice=False, x264_preset="ultrafast"),
    )
    assert m_path.exists()
    rec = manifest.videos[0]
    assert rec.qa.passed is True, f"QA errors: {rec.qa.errors}"
    assert rec.qa.checks["no_frozen_tail"].passed is True
    assert rec.qa.checks["no_silence_gaps"].passed is True
    assert rec.qa.checks["audio_loudness_lufs"].passed is True
    # Driving synth bed should put integrated loudness comfortably above -30 LUFS
    assert float(rec.qa.checks["audio_loudness_lufs"].value) > -30.0
    assert rec.duration_sec <= 16.0

    # Verify visual frames change meaningfully across start and near-end
    mp4 = Path(rec.output_path)
    p1 = tmp_path / f"{fmt}_early.png"
    p2 = tmp_path / f"{fmt}_late.png"
    _run_ffmpeg(["-ss", "1.0", "-i", str(mp4), "-frames:v", "1", str(p1)])
    _run_ffmpeg(["-ss", f"{max(2.0, rec.duration_sec - 1.0):.2f}", "-i", str(mp4), "-frames:v", "1", str(p2)])
    arr1 = np.asarray(Image.open(p1).convert("RGB"), dtype=np.float32)
    arr2 = np.asarray(Image.open(p2).convert("RGB"), dtype=np.float32)
    assert float(np.mean(np.abs(arr1 - arr2))) > 1.0
