"""Regression tests for Engine A live YouTube fixes:
  1. Clean YouTube VTT captions (html.unescape, inline <c> word timestamps, speaker/non-speech stripping, rolling dedup)
  2. Smart face-aware & 2-person split-screen framing (podcast_smart)
  3. Dead-on caption timing sync (PTS-STARTPTS, caption_offset_ms, per-clip faster-whisper realignment)
"""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from src.config import CampaignConfig, FramingMode, Platform, load_campaign_config
from src.ingest import parse_srt_or_vtt, realign_clip_words_with_whisper
from src.models import ClipPlan, HookVariant, LLMUsage, WordTimestamp
from src.pipeline import run_pipeline
from src.providers.base import LLMProvider, LLMResponse
from src.qa import run_qa_checks
from src.renderers.base import RenderJob
from src.renderers.ffmpeg_renderer import (
    FFmpegRenderer,
    SmartFramingPlan,
    analyze_clip_smart_framing,
    build_podcast_smart_filtergraph,
)
from src.subtitles import build_ass_subtitles, write_ass_subtitles


# ---------------------------------------------------------------------------
# Fix 1: Clean YouTube VTT Captions
# ---------------------------------------------------------------------------


def test_vtt_html_unescape_speaker_markers_and_non_speech_stripped(tmp_path: Path) -> None:
    vtt = tmp_path / "yt_sample.en.vtt"
    vtt.write_text(
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:04.000\n"
        "&gt;&gt; [Music] It&#39;s Q&amp;A time &quot;now&quot; [Applause]\n\n"
        "00:00:04.200 --> 00:00:06.500\n"
        "&gt;&gt;&gt; [Laughter] Welcome back!\n",
        encoding="utf-8",
    )
    transcript = parse_srt_or_vtt(vtt, duration_sec=10.0, source="yt_dlp_subtitles")
    words = [w.word for w in transcript.words]
    joined = " ".join(words)

    assert "&gt;" not in joined
    assert "&amp;" not in joined
    assert "&#39;" not in joined
    assert "&quot;" not in joined
    assert ">>" not in joined
    assert "[Music]" not in joined
    assert "[Applause]" not in joined
    assert "[Laughter]" not in joined
    assert words == ["It's", "Q&A", "time", '"now"', "Welcome", "back!"]


def test_vtt_inline_word_timestamps_and_rolling_dedup(tmp_path: Path) -> None:
    vtt = tmp_path / "yt_rolling.en.vtt"
    vtt.write_text(
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:03.000\n"
        "welcome<00:00:01.400><c> back</c><00:00:01.850><c> to</c><00:00:02.300><c> that</c>\n\n"
        "00:00:02.300 --> 00:00:04.500\n"
        "welcome back to that\n"
        "that<00:00:02.900><c> exact</c><00:00:03.500><c> moment</c>\n",
        encoding="utf-8",
    )
    transcript = parse_srt_or_vtt(vtt, duration_sec=10.0, source="yt_dlp_subtitles")
    words = [w.word for w in transcript.words]

    # Rolling carried-over line and boundary duplicate "that" must be deduplicated
    assert words == ["welcome", "back", "to", "that", "exact", "moment"]
    # Verify inline <c> timestamps were preserved rather than evenly interpolated
    by_word = {w.word: w for w in transcript.words}
    assert by_word["welcome"].start == pytest.approx(1.0, abs=0.05)
    assert by_word["back"].start == pytest.approx(1.4, abs=0.05)
    assert by_word["to"].start == pytest.approx(1.85, abs=0.05)
    assert by_word["that"].start == pytest.approx(2.3, abs=0.05)
    assert by_word["exact"].start == pytest.approx(2.9, abs=0.05)
    assert by_word["moment"].start == pytest.approx(3.5, abs=0.05)


# ---------------------------------------------------------------------------
# Fix 2: Smart Face-Aware & 2-Person Split-Screen Framing (podcast_smart)
# ---------------------------------------------------------------------------


def test_podcast_campaign_defaults_to_podcast_smart() -> None:
    cfg = load_campaign_config("campaigns/podcast_center_5x2.json")
    assert cfg.framing_mode == FramingMode.PODCAST_SMART
    assert cfg.realign_clip_captions is True
    assert cfg.caption_offset_ms == 0


def test_podcast_smart_filtergraph_all_three_branches() -> None:
    # 1. Two-person stacked split-screen with 2px horizontal divider
    fg_two = build_podcast_smart_filtergraph(
        SmartFramingPlan(layout="two_person_split", left_center_x=0.22, right_center_x=0.78)
    )
    assert "setpts=PTS-STARTPTS" in fg_two
    assert "vstack=inputs=2" in fg_two
    assert "drawbox=x=0:y=959:w=1080:h=2" in fg_two
    assert "iw*0.2200" in fg_two
    assert "iw*0.7800" in fg_two

    # 2. Single-person smoothed face-centered horizontal crop
    fg_one = build_podcast_smart_filtergraph(
        SmartFramingPlan(layout="single_face_center", single_center_x=0.68)
    )
    assert "setpts=PTS-STARTPTS" in fg_one
    assert "iw*0.6800-540" in fg_one

    # 3. Zero-face blurred letterbox (16:9 centered over Gaussian-blurred 9:16)
    fg_zero = build_podcast_smart_filtergraph(
        SmartFramingPlan(layout="zero_face_blur_letterbox")
    )
    assert "setpts=PTS-STARTPTS" in fg_zero
    assert "gblur=sigma=24" in fg_zero
    assert "overlay=(W-w)/2:(H-h)/2" in fg_zero


def test_podcast_smart_zero_face_detection_on_synthetic_video(tmp_path: Path) -> None:
    # Solid dark frame with geometric bars -> 0 faces -> zero_face_blur_letterbox
    vid = tmp_path / "no_face.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=0x1e293b:s=1280x720:r=15:d=3",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(vid),
        ],
        check=True,
    )
    plan = analyze_clip_smart_framing(vid, start_sec=0.0, end_sec=3.0)
    assert plan.layout == "zero_face_blur_letterbox"
    assert plan.sampled_frames >= 1


def test_podcast_smart_two_person_split_render_puts_left_top_and_right_bottom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Render a real 2-person synthetic interview (left=coral, center=empty black, right=cyan)
    through podcast_smart two_person_split and verify top half=coral, bottom half=cyan, and QA passes.
    """
    src_mp4 = tmp_path / "two_person.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=0x10141c:s=1280x720:r=30:d=7",
            "-f", "lavfi", "-i", "sine=frequency=320:duration=7",
            "-vf", (
                # Left speaker subject (vivid coral-orange) at x=120..440
                "drawbox=x=120:y=110:w=320:h=500:color=0xff5a36:t=fill,"
                # Right speaker subject (vivid cyan-blue) at x=840..1160
                "drawbox=x=840:y=110:w=320:h=500:color=0x00c8ff:t=fill,"
                "noise=alls=8:allf=t"
            ),
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "48000", "-ac", "2", "-shortest",
            str(src_mp4),
        ],
        check=True,
    )

    sub_ass = tmp_path / "clip.ass"
    write_ass_subtitles(
        sub_ass,
        [WordTimestamp(word="split", start=0.5, end=1.2), WordTimestamp(word="screen", start=1.2, end=2.0)],
        clip_start_sec=0.0,
        clip_end_sec=6.0,
        platform=Platform.YOUTUBE_SHORTS,
    )

    campaign = CampaignConfig(
        campaign_name="smart_split_test",
        platform=Platform.YOUTUBE_SHORTS,
        min_clip_duration_sec=5.0,
        max_clip_duration_sec=10.0,
        framing_mode=FramingMode.PODCAST_SMART,
        num_clips=1,
        variants_per_clip=1,
        hook_duration_sec=2.0,
    )
    clip = ClipPlan(
        clip_index=1,
        start_sec=0.0,
        end_sec=6.0,
        retention_reason="2-person debate",
        variants=[
            HookVariant(
                variant_index=1,
                hook_style="Curiosity",
                hook_banner_text="TWO SPEAKERS",
                opening_sfx="whoosh",
                visual_variation="static_bold",
                title="Two Speaker Split",
                caption="Two speaker test",
                hashtags=["#shorts"],
            )
        ],
    )

    # Return a deterministic two_person_split plan matching left (0.22) and right (0.78) speakers
    monkeypatch.setattr(
        "src.renderers.ffmpeg_renderer.analyze_clip_smart_framing",
        lambda *_a, **_kw: SmartFramingPlan(
            layout="two_person_split",
            left_center_x=0.22,
            right_center_x=0.78,
            sampled_frames=12,
            two_face_ratio=1.0,
        ),
    )

    out_mp4 = tmp_path / "out_split.mp4"
    renderer = FFmpegRenderer()
    res = renderer.render_variant(
        RenderJob(
            video_id="split_v1",
            source_video=src_mp4,
            output_path=out_mp4,
            subtitle_path=sub_ass,
            work_dir=tmp_path / "work",
            clip=clip,
            variant=clip.variants[0],
            campaign=campaign,
        )
    )
    assert res.output_path.exists()
    qa = run_qa_checks(out_mp4, campaign)
    assert qa.passed is True, f"QA errors: {qa.errors}"

    # Extract frame at t=4.0s (after 2s hook banner) and verify top=coral (R>G,B), bottom=cyan (B>R)
    frame_png = tmp_path / "split_frame.png"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", "4.0", "-i", str(out_mp4), "-frames:v", "1", str(frame_png)],
        check=True,
    )
    arr = np.asarray(Image.open(frame_png).convert("RGB"), dtype=np.float32)
    assert arr.shape == (1920, 1080, 3)
    top_center = arr[400:560, 440:640].mean(axis=(0, 1))
    bot_center = arr[1360:1520, 440:640].mean(axis=(0, 1))
    # Top half should be coral-orange (high R, lower B); bottom half should be cyan (high B, low R)
    assert top_center[0] > 180 and top_center[0] > top_center[2] + 80
    assert bot_center[2] > 180 and bot_center[2] > bot_center[0] + 80


# ---------------------------------------------------------------------------
# Fix 3: Dead-On Caption Timing Sync (PTS-STARTPTS, caption_offset_ms, realignment)
# ---------------------------------------------------------------------------


def test_caption_offset_ms_shifts_and_clamps_to_zero() -> None:
    words = [
        WordTimestamp(word="hello", start=10.1, end=10.5),
        WordTimestamp(word="world", start=10.5, end=11.0),
    ]
    # Negative offset (-300ms): 10.1 - 10.0 - 0.3 = -0.2 -> clamped to 0:00:00.00
    ass_neg = build_ass_subtitles(
        words,
        clip_start_sec=10.0,
        clip_end_sec=20.0,
        caption_offset_ms=-300,
    )
    assert "Dialogue: 0,0:00:00.00,0:00:00.20,WordPop" in ass_neg

    # Positive offset (+500ms): 10.1 - 10.0 + 0.5 = 0.60s
    ass_pos = build_ass_subtitles(
        words,
        clip_start_sec=10.0,
        clip_end_sec=20.0,
        caption_offset_ms=500,
    )
    assert "Dialogue: 0,0:00:00.60,0:00:01.00,WordPop" in ass_pos


def test_ffmpeg_cmd_emits_pts_and_asetpts_startpts(tmp_path: Path) -> None:
    src = tmp_path / "src.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=15:d=3",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest",
            str(src),
        ],
        check=True,
    )
    sub = tmp_path / "sub.ass"
    sub.write_text("", encoding="utf-8")
    banner = tmp_path / "b.png"
    Image.new("RGBA", (10, 10)).save(banner)

    camp = CampaignConfig(campaign_name="pts", min_clip_duration_sec=5.0, max_clip_duration_sec=10.0)
    clip = ClipPlan(
        clip_index=1, start_sec=0.5, end_sec=2.5, retention_reason="ok",
        variants=[
            HookVariant(
                variant_index=1, hook_style="Curiosity", hook_banner_text="HOOK",
                opening_sfx="whoosh", title="Test Title", caption="Test Caption", hashtags=["#a"],
            )
        ],
    )
    job = RenderJob(
        video_id="v1", source_video=src, output_path=tmp_path / "o.mp4",
        subtitle_path=sub, work_dir=tmp_path, clip=clip, variant=clip.variants[0], campaign=camp,
    )
    cmd = FFmpegRenderer()._build_ffmpeg_cmd(job, banner, use_vaapi=False)
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "setpts=PTS-STARTPTS" in fc
    assert "asetpts=PTS-STARTPTS" in fc


def test_per_clip_whisper_realignment_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "clip_src.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=blue:s=320x180:r=15:d=15",
            "-f", "lavfi", "-i", "sine=frequency=300:duration=15",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest",
            str(src),
        ],
        check=True,
    )

    class _FakeWord:
        def __init__(self, word: str, start: float, end: float) -> None:
            self.word = word
            self.start = start
            self.end = end

    class _FakeSeg:
        def __init__(self) -> None:
            self.start = 0.2
            self.end = 1.4
            self.text = "locked timing"
            self.words = [_FakeWord("locked", 0.2, 0.7), _FakeWord("timing", 0.7, 1.4)]

    class _FakeModel:
        def __init__(self, *_a, **_kw) -> None:
            pass

        def transcribe(self, audio, word_timestamps=True, vad_filter=True):
            assert audio.size > 0
            assert word_timestamps is True
            return iter([_FakeSeg()]), types.SimpleNamespace(language="en")

    fake_mod = types.ModuleType("faster_whisper")
    fake_mod.WhisperModel = _FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_mod)

    aligned = realign_clip_words_with_whisper(src, clip_start_sec=5.0, clip_end_sec=11.0)
    assert [w.word for w in aligned] == ["locked", "timing"]
    # Words must be shifted back into source coordinates (+5.0s)
    assert aligned[0].start == pytest.approx(5.2, abs=0.02)
    assert aligned[1].end == pytest.approx(6.4, abs=0.02)
