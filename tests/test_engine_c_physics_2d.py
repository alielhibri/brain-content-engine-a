"""End-to-end tests for Engine C (Zero-Cost 2D Python Physics Challenge Generator)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.cli import main as cli_main
from src.publish.service import publish_from_manifest


def _extract_frame_array(video_path: Path, timestamp_sec: float, out_png: Path) -> np.ndarray:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            f"{timestamp_sec:.2f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            str(out_png),
        ],
        check=True,
    )
    return np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32)


@pytest.mark.parametrize(
    ("fmt", "hook_text"),
    [
        ("shrinking_ring_escape", "Can the ball escape in 8 seconds?"),
        ("marble_survival_race", "Which marble wins the obstacle race?"),
    ],
)
def test_engine_c_physics_formats_render_qa_pass_and_animate(
    tmp_path: Path, fmt: str, hook_text: str
) -> None:
    out_dir = tmp_path / "out_c"
    run_id = f"phys_{fmt}"
    rc = cli_main(
        [
            "generate-physics",
            "--format",
            fmt,
            "--seed",
            "42",
            "--duration",
            "8",
            "--hook-text",
            hook_text,
            "--output-dir",
            str(out_dir),
            "--run-id",
            run_id,
        ]
    )
    assert rc == 0

    manifest_path = out_dir / run_id / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Zero AI token cost verified
    assert manifest["cost_ledger"]["total_tokens"] == 0
    assert manifest["cost_ledger"]["total_cost_usd"] == 0.0
    assert manifest["commercial_validation_gates"]["finished"] is True
    assert manifest["variant_strategy"]["total_qa_passed"] == 1

    video_rec = manifest["videos"][0]
    mp4_path = Path(video_rec["output_path"])
    assert mp4_path.exists()
    assert video_rec["qa"]["passed"] is True
    assert video_rec["qa"]["checks"]["resolution"]["value"] == "1080x1920"
    assert video_rec["qa"]["checks"]["video_codec"]["value"] == "h264"
    assert video_rec["qa"]["checks"]["audio_codec"]["value"] == "aac"
    assert video_rec["qa"]["checks"]["audio_non_silent"]["passed"] is True
    assert video_rec["qa"]["checks"]["no_blank_frames"]["passed"] is True
    assert video_rec["qa"]["checks"]["stream_integrity"]["passed"] is True

    # Verify frames actually move/change over time (not frozen or blank)
    f1 = _extract_frame_array(mp4_path, 1.0, tmp_path / f"{fmt}_f1.png")
    f2 = _extract_frame_array(mp4_path, 5.0, tmp_path / f"{fmt}_f2.png")
    mean_abs_diff = float(np.mean(np.abs(f1 - f2)))
    assert mean_abs_diff > 0.5, f"Frames at 1s and 5s appear frozen (diff={mean_abs_diff})"

    # Verify manifest flows directly into Goal 2 publisher dry-run
    pub_report = publish_from_manifest(
        manifest_path=manifest_path,
        platform="youtube",
        approve=False,
        dry_run=True,
        db_path=tmp_path / f"{fmt}_pub.db",
    )
    assert len(pub_report.results) == 1
    assert pub_report.results[0].status == "dry_run"
