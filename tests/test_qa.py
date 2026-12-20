"""Tests verifying deterministic QA gate failure detection across all failure modes."""

from __future__ import annotations

import subprocess
from pathlib import Path

from src.config import CampaignConfig
from src.qa import run_qa_checks


def _run_ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True)


def test_qa_detects_empty_file(tmp_path: Path) -> None:
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    res = run_qa_checks(empty, CampaignConfig(campaign_name="qa"))
    assert res.passed is False
    assert res.checks["file_size"].passed is False


def test_qa_detects_wrong_resolution_and_short_duration(tmp_path: Path) -> None:
    bad_mp4 = tmp_path / "wrong_res.mp4"
    _run_ffmpeg(
        [
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=4",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            str(bad_mp4),
        ]
    )
    campaign = CampaignConfig(
        campaign_name="qa",
        min_clip_duration_sec=25.0,
        max_clip_duration_sec=55.0,
    )
    res = run_qa_checks(bad_mp4, campaign)
    assert res.passed is False
    assert res.checks["resolution"].passed is False
    assert res.checks["duration_bounds"].passed is False
    assert res.checks["video_codec"].passed is True
    assert res.checks["audio_codec"].passed is True


def test_qa_detects_silent_audio_and_black_video(tmp_path: Path) -> None:
    bad_mp4 = tmp_path / "silent_black.mp4"
    _run_ffmpeg(
        [
            "-f", "lavfi", "-i", "color=c=black:s=1080x1920:r=30:d=6",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=6",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest",
            str(bad_mp4),
        ]
    )
    campaign = CampaignConfig(
        campaign_name="qa",
        min_clip_duration_sec=5.0,
        max_clip_duration_sec=10.0,
    )
    res = run_qa_checks(bad_mp4, campaign)
    assert res.passed is False
    assert res.checks["resolution"].passed is True
    assert res.checks["duration_bounds"].passed is True
    assert res.checks["audio_non_silent"].passed is False
    assert res.checks["no_blank_frames"].passed is False


def test_qa_passes_valid_1080x1920_clip(tmp_path: Path) -> None:
    good_mp4 = tmp_path / "good.mp4"
    _run_ffmpeg(
        [
            "-f", "lavfi", "-i", "testsrc2=size=1080x1920:rate=30:duration=6",
            "-f", "lavfi", "-i", "sine=frequency=330:duration=6",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "48000", "-ac", "2", "-shortest",
            str(good_mp4),
        ]
    )
    campaign = CampaignConfig(
        campaign_name="qa",
        min_clip_duration_sec=5.0,
        max_clip_duration_sec=10.0,
    )
    res = run_qa_checks(good_mp4, campaign)
    assert res.passed is True, f"Unexpected QA errors: {res.errors}"
