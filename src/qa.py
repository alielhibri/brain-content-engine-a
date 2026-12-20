"""Step 4 — Deterministic QA Gate.

Inspects every rendered .mp4 via ffprobe and FFmpeg to enforce:
  1. File exists and non-zero file size
  2. Exact 1080x1920 resolution
  3. Valid H.264 video stream + valid AAC audio stream
  4. Duration within campaign [min_clip_duration_sec, max_clip_duration_sec]
  5. Non-silent audio track (volumedetect check)
  6. No blank/blackout video or corrupted/undecodable frames
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from src.config import CampaignConfig
from src.models import QACheckDetail, QAResult

_MEAN_VOL_RE = re.compile(r"mean_volume:\s*(-?[\d.]+)\s*dB")
_MAX_VOL_RE = re.compile(r"max_volume:\s*(-?[\d.]+)\s*dB")
_BLACK_DUR_RE = re.compile(r"black_duration:([\d.]+)")


def _safe_float(val: object) -> float:
    try:
        return float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0


def _safe_int(val: object) -> int:
    try:
        return int(val)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return 0


def run_qa_checks(
    video_path: Path,
    campaign: CampaignConfig,
    *,
    duration_tolerance_sec: float = 0.5,
    min_max_volume_db: float = -45.0,
    min_mean_volume_db: float = -65.0,
    max_black_ratio: float = 0.25,
) -> QAResult:
    """Run all deterministic QA checks on a single rendered video file."""
    checks: dict[str, QACheckDetail] = {}
    errors: list[str] = []

    def record(name: str, passed: bool, message: str, value: object = None) -> None:
        checks[name] = QACheckDetail(passed=passed, message=message, value=value)
        if not passed:
            errors.append(f"{name}: {message}")

    # 1. File existence & non-zero size
    if not video_path.exists():
        record("file_size", False, f"File does not exist: {video_path}", 0)
        return QAResult(passed=False, checks=checks, errors=errors)

    size_bytes = video_path.stat().st_size
    if size_bytes <= 0:
        record("file_size", False, "Rendered file is empty (0 bytes)", 0)
        return QAResult(passed=False, checks=checks, errors=errors)
    record("file_size", True, f"Non-zero file size ({size_bytes} bytes)", size_bytes)

    # 2. ffprobe stream & format inspection
    probe_cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(video_path),
    ]
    probe = subprocess.run(probe_cmd, capture_output=True, text=True)
    if probe.returncode != 0:
        record("ffprobe_valid", False, f"ffprobe failed: {probe.stderr.strip()}")
        return QAResult(passed=False, checks=checks, errors=errors)

    try:
        info = json.loads(probe.stdout)
    except json.JSONDecodeError:
        record("ffprobe_valid", False, "ffprobe returned unparseable output")
        return QAResult(passed=False, checks=checks, errors=errors)
    streams = info.get("streams", [])
    fmt = info.get("format", {})

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    # Video codec & resolution
    if v_stream is None:
        record("video_codec", False, "No video stream found")
        record("resolution", False, "No video stream found")
    else:
        v_codec = v_stream.get("codec_name", "")
        record(
            "video_codec",
            v_codec == "h264",
            f"Video codec is '{v_codec}' (expected 'h264')",
            v_codec,
        )
        width = _safe_int(v_stream.get("width"))
        height = _safe_int(v_stream.get("height"))
        record(
            "resolution",
            width == 1080 and height == 1920,
            f"Resolution is {width}x{height} (expected 1080x1920)",
            f"{width}x{height}",
        )

    # Audio codec
    if a_stream is None:
        record("audio_codec", False, "No audio stream found")
    else:
        a_codec = a_stream.get("codec_name", "")
        record(
            "audio_codec",
            a_codec == "aac",
            f"Audio codec is '{a_codec}' (expected 'aac')",
            a_codec,
        )

    # Duration bounds
    duration = _safe_float(fmt.get("duration"))
    min_allowed = campaign.min_clip_duration_sec - duration_tolerance_sec
    max_allowed = campaign.max_clip_duration_sec + duration_tolerance_sec
    dur_ok = min_allowed <= duration <= max_allowed
    record(
        "duration_bounds",
        dur_ok,
        f"Duration {duration:.2f}s (bounds {campaign.min_clip_duration_sec:.1f}-{campaign.max_clip_duration_sec:.1f}s ±{duration_tolerance_sec:.1f}s)",
        round(duration, 3),
    )

    # 3. Audio non-silence check (volumedetect)
    if a_stream is not None:
        vol_cmd = [
            "ffmpeg",
            "-v",
            "info",
            "-i",
            str(video_path),
            "-af",
            "volumedetect",
            "-vn",
            "-f",
            "null",
            "-",
        ]
        vol_proc = subprocess.run(vol_cmd, capture_output=True, text=True)
        mean_m = _MEAN_VOL_RE.search(vol_proc.stderr)
        max_m = _MAX_VOL_RE.search(vol_proc.stderr)
        if mean_m and max_m:
            mean_db = float(mean_m.group(1))
            max_db = float(max_m.group(1))
            audio_ok = max_db >= min_max_volume_db and mean_db >= min_mean_volume_db
            record(
                "audio_non_silent",
                audio_ok,
                f"mean_volume={mean_db:.1f}dB, max_volume={max_db:.1f}dB",
                {"mean_volume_db": mean_db, "max_volume_db": max_db},
            )
        else:
            record("audio_non_silent", False, "Could not measure audio volume via volumedetect")
    else:
        record("audio_non_silent", False, "Cannot check audio loudness without audio stream")

    # 4. Frame decode integrity & blank/blackout detection
    if v_stream is not None:
        # Check decode errors
        err_cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-f",
            "null",
            "-",
        ]
        err_proc = subprocess.run(err_cmd, capture_output=True, text=True)
        decode_errors = err_proc.stderr.strip()
        record(
            "stream_integrity",
            err_proc.returncode == 0 and not decode_errors,
            "Clean decode with zero corrupted frames" if not decode_errors else f"Decode errors: {decode_errors[:200]}",
        )

        # Check black/blank frames using blackdetect
        blk_cmd = [
            "ffmpeg",
            "-v",
            "info",
            "-i",
            str(video_path),
            "-vf",
            "blackdetect=d=0.5:pix_th=0.10",
            "-an",
            "-f",
            "null",
            "-",
        ]
        blk_proc = subprocess.run(blk_cmd, capture_output=True, text=True)
        black_total = sum(float(m.group(1)) for m in _BLACK_DUR_RE.finditer(blk_proc.stderr))
        black_ratio = (black_total / duration) if duration > 0 else 1.0
        no_blank_ok = black_ratio <= max_black_ratio
        record(
            "no_blank_frames",
            no_blank_ok,
            f"Black duration {black_total:.2f}s / {duration:.2f}s ({black_ratio * 100:.1f}%)",
            {"black_duration_sec": round(black_total, 3), "black_ratio": round(black_ratio, 4)},
        )
    else:
        record("stream_integrity", False, "No video stream to decode")
        record("no_blank_frames", False, "No video stream to inspect")

    return QAResult(passed=len(errors) == 0, checks=checks, errors=errors)
