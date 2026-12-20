"""Unit tests for .ass word-pop subtitle generation, manifest builder, and commercial gates."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import CampaignConfig, Platform
from src.manifest import build_run_manifest, write_manifest
from src.models import LLMUsage, QAResult, RenderedVideoRecord, WordTimestamp
from src.subtitles import build_ass_subtitles, chunk_words, format_ass_time


def test_format_ass_time_precision() -> None:
    assert format_ass_time(0.0) == "0:00:00.00"
    assert format_ass_time(65.432) == "0:01:05.43"
    assert format_ass_time(3661.05) == "1:01:01.05"


def test_word_chunking_groups_2_to_3_words() -> None:
    words = [
        WordTimestamp(word=f"w{i}", start=i * 0.3, end=i * 0.3 + 0.25)
        for i in range(8)
    ]
    chunks = chunk_words(words, min_words=2, max_words=3)
    assert [len(c) for c in chunks] == [3, 3, 2]


def test_ass_subtitle_shifts_timestamps_and_highlights_active_word() -> None:
    words = [
        WordTimestamp(word="ignore", start=2.0, end=2.5),
        WordTimestamp(word="this", start=10.0, end=10.4),
        WordTimestamp(word="is", start=10.4, end=10.7),
        WordTimestamp(word="huge", start=10.7, end=11.2),
        WordTimestamp(word="after", start=45.0, end=45.5),
    ]
    ass = build_ass_subtitles(
        words,
        clip_start_sec=10.0,
        clip_end_sec=40.0,
        platform=Platform.INSTAGRAM_REELS,
    )
    assert "PlayResX: 1080" in ass
    assert "PlayResY: 1920" in ass
    assert "IGNORE" not in ass
    assert "AFTER" not in ass
    # First word should start at 0:00:00.00 with active highlight tag
    assert "Dialogue: 0,0:00:00.00,0:00:00.40,WordPop" in ass
    assert r"{\c&H0000E5FF&\fscx108\fscy108}THIS{\r} IS HUGE" in ass
    assert r"THIS {\c&H0000E5FF&\fscx108\fscy108}IS{\r} HUGE" in ass
    assert r"THIS IS {\c&H0000E5FF&\fscx108\fscy108}HUGE{\r}" in ass


def test_manifest_cost_ledger_and_six_commercial_gates(tmp_path: Path) -> None:
    campaign = CampaignConfig(
        campaign_name="ledger_test",
        num_clips=1,
        variants_per_clip=2,
    )
    usage = LLMUsage(
        provider="deepseek",
        model="deepseek-chat",
        input_tokens=4000,
        output_tokens=1000,
        cached_tokens=1000,
        total_tokens=5000,
        cost_usd=0.002,
    )

    def _rec(vid: str, qa_ok: bool, secs: float) -> RenderedVideoRecord:
        return RenderedVideoRecord(
            video_id=vid,
            clip_index=1,
            variant_index=1 if vid.endswith("1") else 2,
            hook_style="Curiosity",
            hook_banner_text="HOOK",
            opening_sfx="whoosh",
            visual_variation="zoom_punch",
            start_sec=0.0,
            end_sec=30.0,
            duration_sec=30.0,
            title="T",
            caption="C",
            hashtags=["#ad"],
            output_path=f"/tmp/{vid}.mp4",
            subtitle_path="/tmp/sub.ass",
            encoder_used="libx264",
            render_duration_sec=secs,
            file_size_bytes=500_000,
            qa=QAResult(passed=qa_ok, checks={}, errors=[] if qa_ok else ["resolution: wrong"]),
        )

    # All pass -> finished gate True
    m_pass = build_run_manifest(
        run_id="run_ok",
        input_source="input.mp4",
        resolved_video_path=Path("input.mp4"),
        transcript_source="sidecar_subtitles",
        transcription_cost_usd=0.0,
        renderer_name="ffmpeg_pillow_ass",
        campaign=campaign,
        llm_usage=usage,
        videos=[_rec("clip01_v01", True, 4.0), _rec("clip01_v02", True, 6.0)],
    )
    assert m_pass.cost_ledger.cost_per_video_usd == 0.001
    assert m_pass.cost_ledger.total_render_duration_sec == 10.0
    assert m_pass.cost_ledger.avg_render_duration_sec == 5.0
    gates = m_pass.commercial_validation_gates
    assert gates.finished is True
    assert gates.published is False
    assert gates.accepted is False
    assert gates.paid is False
    assert gates.profitable_batch is False
    assert gates.repeated_profitable is False

    out_path = write_manifest(m_pass, tmp_path / "manifest.json")
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert set(loaded["commercial_validation_gates"].keys()) == {
        "finished",
        "published",
        "accepted",
        "paid",
        "profitable_batch",
        "repeated_profitable",
    }

    # One QA failure -> finished gate False
    m_fail = build_run_manifest(
        run_id="run_fail",
        input_source="input.mp4",
        resolved_video_path=Path("input.mp4"),
        transcript_source="sidecar_subtitles",
        transcription_cost_usd=0.0,
        renderer_name="ffmpeg_pillow_ass",
        campaign=campaign,
        llm_usage=usage,
        videos=[_rec("clip01_v01", True, 4.0), _rec("clip01_v02", False, 6.0)],
    )
    assert m_fail.commercial_validation_gates.finished is False
