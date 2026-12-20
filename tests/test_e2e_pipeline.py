"""Full End-to-End Integration Test (Stage A+B).

Generates a synthetic 120-second 1280x720 test video + speech-like modulated audio
+ sidecar SRT transcript + sample SFX + optional BGM via FFmpeg, then runs the
complete CLI pipeline in --mock-llm mode for a 2x3 batch (6 finished 1080x1920 .mp4
videos) and asserts every video passes all deterministic QA checks.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from src.cli import main as cli_main


def _generate_synthetic_120s_source(work_dir: Path) -> tuple[Path, Path, Path]:
    """Generate a 120s 1280x720 test video with speech-like audio, sidecar SRT, and SFX dir."""
    video_path = work_dir / "synthetic_120s.mp4"
    srt_path = work_dir / "synthetic_120s.srt"
    sfx_dir = work_dir / "sfx"
    sfx_dir.mkdir(parents=True, exist_ok=True)

    # 120s 1280x720 animated video (testsrc2 + bright facecam-like box in top-right)
    # and speech-like amplitude-modulated multi-harmonic audio
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1280x720:rate=30:duration=120",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc='0.35*(0.5+0.5*sin(2*PI*3.2*t))*(sin(2*PI*190*t)+0.5*sin(2*PI*380*t)+0.25*sin(2*PI*760*t))':d=120:s=48000",
            "-vf",
            "drawbox=x=920:y=28:w=320:h=216:color=dodgerblue@0.85:t=fill,"
            "drawbox=x=940:y=48:w=280:h=176:color=white@0.25:t=4",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-shortest",
            str(video_path),
        ],
        check=True,
    )

    # Generate 120s sidecar SRT with realistic spoken lines every 3 seconds
    phrases = [
        "Most creators waste hours editing clips that nobody watches past second two.",
        "Here is the exact hook structure that doubles three-second retention.",
        "First you split the screen so the facecam drives immediate human connection.",
        "Then you fire a distinct visual punch and sound effect right at frame zero.",
        "Every variant tests a completely different angle without re-recording anything.",
        "Finally our deterministic QA gate checks resolution audio and frame integrity.",
    ]
    srt_lines: list[str] = []
    cue_idx = 1
    for sec in range(0, 120, 3):
        h0, m0, s0 = sec // 3600, (sec % 3600) // 60, sec % 60
        end_s = min(120, sec + 3)
        h1, m1, s1 = end_s // 3600, (end_s % 3600) // 60, end_s % 60
        phrase = phrases[(cue_idx - 1) % len(phrases)]
        srt_lines.append(
            f"{cue_idx}\n{h0:02d}:{m0:02d}:{s0:02d},000 --> {h1:02d}:{m1:02d}:{s1:02d},000\n{phrase}\n"
        )
        cue_idx += 1
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    # Generate sample SFX WAVs via FFmpeg
    for name, freq, dur in [
        ("whoosh", 800, 0.35),
        ("vine_boom", 70, 0.50),
        ("impact", 120, 0.30),
        ("pop", 600, 0.15),
        ("riser", 420, 0.60),
    ]:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={freq}:duration={dur}",
                "-af",
                f"afade=t=out:st=0.05:d={max(0.05, dur - 0.05):.2f},volume=0.7",
                "-ar",
                "48000",
                "-ac",
                "2",
                str(sfx_dir / f"{name}.wav"),
            ],
            check=True,
        )

    return video_path, srt_path, sfx_dir


def test_full_end_to_end_pipeline_2x3_mock_llm(tmp_path: Path) -> None:
    video_path, _srt_path, sfx_dir = _generate_synthetic_120s_source(tmp_path)

    # Also generate a short BGM loop to exercise ducked BGM mixing end-to-end
    bgm_path = tmp_path / "bgm.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=146.83:duration=8",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(bgm_path),
        ],
        check=True,
    )

    campaign_path = tmp_path / "campaign_2x3.json"
    campaign_path.write_text(
        json.dumps(
            {
                "campaign_name": "e2e_streamer_2x3",
                "platform": "tiktok",
                "min_clip_duration_sec": 25.0,
                "max_clip_duration_sec": 55.0,
                "framing_mode": "streamer_split",
                "facecam_box": {"x": 0.72, "y": 0.04, "width": 0.25, "height": 0.30},
                "streamer_top_ratio": 0.42,
                "num_clips": 2,
                "variants_per_clip": 3,
                "bgm": {
                    "path": str(bgm_path),
                    "base_volume_db": -24.0,
                    "ducked_volume_db": -30.0,
                },
                "required_hashtags": ["#ad", "#braincontent"],
                "required_disclosures": ["Sponsored by Brain Content Division."],
                "sfx_dir": str(sfx_dir),
                "resources": {
                    "local_cpu_slots": 1,
                    "use_nice": True,
                    "nice_level": 19,
                    "prefer_vaapi": False,
                    "x264_preset": "veryfast",
                    "x264_crf": 23,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "output"
    exit_code = cli_main(
        [
            "run",
            "--input",
            str(video_path),
            "--campaign",
            str(campaign_path),
            "--output-dir",
            str(out_dir),
            "--mock-llm",
            "--run-id",
            "e2e_test_run",
        ]
    )
    assert exit_code == 0

    manifest_path = out_dir / "e2e_test_run" / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Verify variant strategy & counts
    assert manifest["variant_strategy"]["label"] == "2x3"
    assert manifest["variant_strategy"]["total_expected_videos"] == 6
    assert manifest["variant_strategy"]["total_rendered_videos"] == 6
    assert manifest["variant_strategy"]["total_qa_passed"] == 6

    # Verify all 6 commercial validation gates present & finished=True
    gates = manifest["commercial_validation_gates"]
    assert gates["finished"] is True
    assert gates["published"] is False
    assert gates["accepted"] is False
    assert gates["paid"] is False
    assert gates["profitable_batch"] is False
    assert gates["repeated_profitable"] is False

    # Verify cost & render timing telemetry
    ledger = manifest["cost_ledger"]
    assert ledger["input_tokens"] > 0
    assert ledger["output_tokens"] > 0
    assert ledger["total_render_duration_sec"] > 0.0
    assert ledger["avg_render_duration_sec"] > 0.0

    # Verify every rendered .mp4 exists, passed all QA checks, and variants differ
    videos = manifest["videos"]
    assert len(videos) == 6
    clip1_sizes = set()
    for v in videos:
        mp4 = Path(v["output_path"])
        assert mp4.exists()
        assert mp4.stat().st_size > 10_000
        assert v["qa"]["passed"] is True
        assert v["qa"]["checks"]["resolution"]["value"] == "1080x1920"
        assert v["qa"]["checks"]["video_codec"]["value"] == "h264"
        assert v["qa"]["checks"]["audio_codec"]["value"] == "aac"
        assert v["qa"]["checks"]["audio_non_silent"]["passed"] is True
        assert v["qa"]["checks"]["no_blank_frames"]["passed"] is True
        assert v["qa"]["checks"]["stream_integrity"]["passed"] is True
        if v["clip_index"] == 1:
            clip1_sizes.add(v["file_size_bytes"])

    # Variants of the same clip must produce distinct outputs (different banners/SFX/visual variation)
    assert len(clip1_sizes) == 3
