"""Synthetic ground-truth validation suite for src/analysis/ measurement tools.

Validates:
  1. Hard cut detection at exact timestamps (zero false positives on intra-shot motion)
  2. Slow smooth horizontal pan (20 px/s), slow gradual zoom (1.0x -> 1.15x), and static control
  3. Face trajectory tracking, real Haar cascade loader + NMS, corner HUD flicker, and caption band
  4. Audio LUFS target (-16 LUFS), true peak, and exact 1.5s silence gap detection
  5. Collector popular+recent deduplication, rulebook/report/context schemas, and offline CLI E2E
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.analysis.audio_script import analyze_video_audio_script
from src.analysis.collector import select_popular_and_recent
from src.analysis.vision import analyze_video_vision


def _make_textured_canvas(w: int, h: int, seed: int, palette: str) -> np.ndarray:
    """Create a deterministic high-texture canvas suitable for optical flow tracking."""
    rng = np.random.default_rng(seed)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    if palette == "warm":
        canvas[:, :] = (40, 80, 175)
        for x in range(0, w, 40):
            color = (int(rng.integers(30, 100)), int(rng.integers(100, 180)), int(rng.integers(180, 250)))
            cv2.rectangle(canvas, (x, 0), (x + 18, h), color, -1)
        for _ in range(90):
            cx = int(rng.integers(0, w))
            cy = int(rng.integers(0, h))
            r = int(rng.integers(8, 28))
            col = (int(rng.integers(20, 240)), int(rng.integers(80, 250)), int(rng.integers(180, 255)))
            cv2.circle(canvas, (cx, cy), r, col, -1)
    elif palette == "cool":
        canvas[:, :] = (165, 110, 35)
        for y in range(0, h, 36):
            for x in range(0, w, 36):
                if ((x // 36) + (y // 36)) % 2 == 0:
                    cv2.rectangle(canvas, (x, y), (x + 36, y + 36), (220, 180, 70), -1)
        for _ in range(60):
            cx = int(rng.integers(0, w))
            cy = int(rng.integers(0, h))
            cv2.circle(canvas, (cx, cy), int(rng.integers(6, 20)), (250, 245, 220), 2)
    else:
        canvas[:, :] = (45, 145, 55)
        cx, cy = w // 2, h // 2
        for r in range(20, max(w, h), 34):
            cv2.circle(canvas, (cx, cy), r, (25, 215, 235) if (r // 34) % 2 == 0 else (30, 95, 40), 10)
        for _ in range(80):
            x0 = int(rng.integers(0, w - 30))
            y0 = int(rng.integers(0, h - 30))
            cv2.rectangle(canvas, (x0, y0), (x0 + 24, y0 + 24), (240, 220, 60), 2)
    return canvas


def _write_mp4_from_frames(path: Path, frames: list[np.ndarray], fps: float = 30.0) -> None:
    """Encode BGR numpy frames to H.264 yuv420p MP4 via FFmpeg rawvideo pipe."""
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps:.3f}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    stderr = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
    rc = proc.wait()
    assert rc == 0, f"FFmpeg encode failed: {stderr}"


def test_hard_cut_detection_ground_truth(tmp_path: Path) -> None:
    w, h, fps = 540, 960, 30.0
    scene_a = _make_textured_canvas(w, h, seed=1, palette="warm")
    scene_b = _make_textured_canvas(w, h, seed=2, palette="cool")
    scene_c = _make_textured_canvas(w, h, seed=3, palette="green")

    frames: list[np.ndarray] = []
    # 0.0..2.0s (frames 0..59): Scene A
    for _ in range(60):
        frames.append(scene_a.copy())
    # 2.0..5.0s (frames 60..149): Scene B with moving foreground block (must NOT trigger false cut)
    for i in range(90):
        f = scene_b.copy()
        bx = int(40 + (i / 89.0) * 340)
        cv2.rectangle(f, (bx, 380), (bx + 110, 490), (255, 255, 255), -1)
        frames.append(f)
    # 5.0..8.0s (frames 150..239): Scene C
    for _ in range(90):
        frames.append(scene_c.copy())

    video_path = tmp_path / "cuts_gt.mp4"
    _write_mp4_from_frames(video_path, frames, fps=fps)

    m = analyze_video_vision(
        video_path,
        video_id="cuts_gt",
        visuals_dir=tmp_path / "vis",
        save_artifacts=True,
    )
    assert m.total_frames_processed == 240
    assert m.cut_count == 2, f"Expected 2 cuts, got {m.cut_count}: {m.cut_timestamps_sec}"
    assert abs(m.cut_timestamps_sec[0] - 2.0) <= 0.15
    assert abs(m.cut_timestamps_sec[1] - 5.0) <= 0.15
    assert m.time_to_first_cut_sec is not None and abs(m.time_to_first_cut_sec - 2.0) <= 0.15
    assert 13.5 <= m.cuts_per_minute <= 16.5
    assert Path(m.contact_sheet_path).exists()
    assert "cut_before" in m.representative_frames and "cut_after" in m.representative_frames


def test_smooth_pan_and_gradual_zoom_ground_truth(tmp_path: Path) -> None:
    w, h, fps = 540, 960, 30.0
    # 1. Slow smooth horizontal pan at exact 20.0 px/s over 5.0s (100 px total shift)
    big_pan_canvas = _make_textured_canvas(w + 200, h, seed=11, palette="warm")
    pan_frames: list[np.ndarray] = []
    for i in range(150):
        t = i / fps
        x0 = 40 + int(round(20.0 * t))
        pan_frames.append(big_pan_canvas[:, x0 : x0 + w].copy())
    pan_mp4 = tmp_path / "smooth_pan_gt.mp4"
    _write_mp4_from_frames(pan_mp4, pan_frames, fps=fps)

    m_pan = analyze_video_vision(pan_mp4, video_id="pan_gt", save_artifacts=False)
    assert m_pan.cut_count == 0
    assert m_pan.dominant_motion_class == "smooth_pan_track", (
        f"Pan misclassified: {m_pan.dominant_motion_class}, share={m_pan.motion_time_share}, "
        f"intervals={[iv.model_dump() for iv in m_pan.intervals]}"
    )
    assert m_pan.motion_time_share.get("smooth_pan_track", 0.0) >= 0.70
    assert m_pan.motion_time_share.get("static", 0.0) <= 0.25
    assert 12.0 <= m_pan.median_pan_speed_px_per_sec <= 28.0

    # 2. Slow gradual zoom push-in: 1.00x -> 1.15x over 5.0s
    base_zoom = _make_textured_canvas(w, h, seed=12, palette="cool")
    zoom_frames: list[np.ndarray] = []
    for i in range(150):
        t = i / fps
        zf = 1.0 + 0.15 * (t / 5.0)
        cw = w / zf
        ch = h / zf
        x0 = (w - cw) * 0.5
        y0 = (h - ch) * 0.5
        src_pts = np.float32([[x0, y0], [x0 + cw, y0], [x0, y0 + ch]])
        dst_pts = np.float32([[0, 0], [w, 0], [0, h]])
        mat = cv2.getAffineTransform(src_pts, dst_pts)
        zoom_frames.append(cv2.warpAffine(base_zoom, mat, (w, h), flags=cv2.INTER_LINEAR))
    zoom_mp4 = tmp_path / "gradual_zoom_gt.mp4"
    _write_mp4_from_frames(zoom_mp4, zoom_frames, fps=fps)

    m_zoom = analyze_video_vision(zoom_mp4, video_id="zoom_gt", save_artifacts=False)
    assert m_zoom.cut_count == 0
    assert m_zoom.dominant_motion_class == "gradual_zoom", (
        f"Zoom misclassified: {m_zoom.dominant_motion_class}, share={m_zoom.motion_time_share}, "
        f"intervals={[iv.model_dump() for iv in m_zoom.intervals]}"
    )
    assert m_zoom.motion_time_share.get("gradual_zoom", 0.0) >= 0.60
    assert 1.08 <= m_zoom.max_zoom_ratio <= 1.24

    # 3. Static camera control with small oscillating rectangle (~4% area)
    static_base = _make_textured_canvas(w, h, seed=13, palette="green")
    static_frames: list[np.ndarray] = []
    for i in range(120):
        f = static_base.copy()
        ox = 200 + int(30 * np.sin(i * 0.25))
        cv2.rectangle(f, (ox, 420), (ox + 120, 560), (240, 240, 240), -1)
        static_frames.append(f)
    static_mp4 = tmp_path / "static_ctrl.mp4"
    _write_mp4_from_frames(static_mp4, static_frames, fps=fps)

    m_stat = analyze_video_vision(static_mp4, video_id="static_ctrl", save_artifacts=False)
    assert m_stat.cut_count == 0
    assert m_stat.dominant_motion_class == "static", f"Static misclassified: {m_stat.motion_time_share}"
    assert m_stat.motion_time_share.get("static", 0.0) >= 0.75


def test_face_trajectory_hud_and_caption_band_ground_truth(tmp_path: Path) -> None:
    w, h, fps = 540, 960, 30.0
    bg = np.full((h, w, 3), 28, dtype=np.uint8)
    # Subtle static texture in background so bottom_left stays calm
    for y in range(0, h, 80):
        cv2.line(bg, (0, y), (w, y), (38, 38, 42), 1)

    caption_texts = [
        "FIRST LINE",
        "WAIT NO WAY",
        "LOOK AT THIS",
        "SO INSANE",
        "WHAT HAPPENED",
        "HOLD EVERYTHING",
        "BRO STOP",
        "NEXT CLIP",
        "UNBELIEVABLE",
        "REAL TALK",
    ]
    frames: list[np.ndarray] = []
    for i in range(150):  # 5.0s
        f = bg.copy()
        t = i / fps
        # Moving bright face circle sliding from x=0.30 -> x=0.70 at y=0.32
        fx = int(w * (0.30 + 0.40 * (t / 5.0)))
        fy = int(h * 0.32)
        cv2.circle(f, (fx, fy), 42, (200, 170, 150), -1)

        # Flickering high-contrast HUD/chat lines strictly inside top_right (x>=0.72, y<=0.24)
        phase = i // 3
        rng = np.random.default_rng(1000 + phase)
        cv2.rectangle(f, (int(w * 0.72), int(h * 0.02)), (int(w * 0.98), int(h * 0.24)), (15, 15, 20), -1)
        for line_idx in range(6):
            yy = int(h * 0.04) + line_idx * 30
            col = (245, 245, 245) if (line_idx + phase) % 2 == 0 else (40, 235, 90)
            x_end = int(w * 0.74) + int(rng.integers(45, 125))
            cv2.rectangle(f, (int(w * 0.74), yy), (x_end, yy + 14), col, -1)

        # Dynamic high-contrast caption centered inside y in [0.70, 0.80]
        cap = caption_texts[(i // 15) % len(caption_texts)]
        cv2.rectangle(f, (60, int(h * 0.71)), (w - 60, int(h * 0.79)), (0, 0, 0), -1)
        cv2.putText(
            f,
            cap,
            (80, int(h * 0.765)),
            cv2.FONT_HERSHEY_DUPLEX,
            1.15,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )
        frames.append(f)

    video_path = tmp_path / "hud_cap_face.mp4"
    _write_mp4_from_frames(video_path, frames, fps=fps)

    # Verify real OpenCV multi-angle Haar cascades load cleanly in this environment
    from src.renderers.ffmpeg_renderer import _load_face_cascades
    frontals, profile = _load_face_cascades(cv2)
    assert len(frontals) >= 1
    assert profile is not None

    # Detect the moving bright face circle via simple deterministic injected detector
    def _circle_face_detector(work_gray: np.ndarray) -> list[tuple[int, int, int, int]]:
        mask = (work_gray >= 150) & (work_gray <= 215)
        # Restrict away from top_right HUD corner (y<=0.24) and caption band
        rh, rw = mask.shape[:2]
        mask[: int(rh * 0.26), :] = False
        mask[int(rh * 0.55) :, :] = False
        ys, xs = np.where(mask)
        if xs.size < 20:
            return []
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        return [(x0, y0, max(10, x1 - x0), max(10, y1 - y0))]

    vis_dir = tmp_path / "visuals"
    m = analyze_video_vision(
        video_path,
        video_id="hud_cap_face",
        visuals_dir=vis_dir,
        face_detector_fn=_circle_face_detector,
        save_artifacts=True,
    )
    assert "top_right" in m.detected_hud_zones, f"HUD scores: {m.hud_zone_scores}"
    assert "bottom_left" not in m.detected_hud_zones
    assert m.caption_detected is True
    assert m.caption_y_center_pct is not None and 0.64 <= m.caption_y_center_pct <= 0.86
    assert len(m.face_trajectory_summary) >= 5
    assert 0.22 <= m.face_trajectory_summary[0]["cx"] <= 0.38
    assert 0.62 <= m.face_trajectory_summary[-1]["cx"] <= 0.78
    assert Path(m.contact_sheet_path).exists()
    assert "caption_crop" in m.representative_frames and Path(m.representative_frames["caption_crop"]).exists()
    # Verify NO raw frame dump directory was created
    saved_pngs = list(vis_dir.rglob("*.png"))
    assert len(saved_pngs) <= 10


def test_audio_lufs_and_silence_gap_ground_truth(tmp_path: Path) -> None:
    mp4 = tmp_path / "audio_gt.mp4"
    # 0..2.0s active tone, 2.0..3.5s exact 1.50s digital silence, 3.5..6.0s active tone; normalized to -16 LUFS
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=navy:s=360x640:r=30:d=6",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=2.0",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=48000:cl=mono:d=1.5",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=523.25:sample_rate=48000:duration=2.5",
        "-filter_complex",
        "[1:a][2:a][3:a]concat=n=3:v=0:a=1,aformat=channel_layouts=stereo,loudnorm=I=-16:TP=-1.5:LRA=7[aout]",
        "-map",
        "0:v",
        "-map",
        "[aout]",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        "48000",
        "-shortest",
        str(mp4),
    ]
    subprocess.run(cmd, check=True)

    m = analyze_video_audio_script(mp4, video_id="audio_gt", skip_whisper=True)
    assert m.has_audio is True
    assert m.integrated_lufs is not None and -17.5 <= m.integrated_lufs <= -14.5, f"LUFS={m.integrated_lufs}"
    assert m.audio_silence_count >= 1
    assert 1.35 <= m.audio_silence_max_sec <= 1.65, f"max_silence={m.audio_silence_max_sec}"
    assert m.true_peak_dbfs is not None and m.true_peak_dbfs <= 0.0


def test_collector_dedup_rulebook_and_cli_local_dir_e2e(tmp_path: Path) -> None:
    entries = [
        {"id": "v1", "view_count": 500000, "title": "recent viral"},
        {"id": "v2", "view_count": 1200, "title": "recent normal"},
        {"id": "v3", "view_count": 800000, "title": "old viral"},
        {"id": "v4", "view_count": 500, "title": "old low"},
    ]
    sel = select_popular_and_recent(entries, popular_count=2, recent_count=2)
    cohorts = {e["video_id"]: e["cohort"] for e in sel}
    assert cohorts == {"v3": "popular", "v1": "both", "v2": "recent"}

    # Build a tiny valid synthetic local dataset with sidecar manifest + sidecar VTT
    local_dir = tmp_path / "local_vids"
    local_dir.mkdir()
    for vid in ("clip_pop", "clip_rec"):
        mp4 = local_dir / f"{vid}.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=360x640:rate=30:duration=3",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=3",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-c:a",
                "aac",
                "-shortest",
                str(mp4),
            ],
            check=True,
        )
        (local_dir / f"{vid}.vtt").write_text(
            "WEBVTT\n\n00:00:00.000 --> 00:00:01.400\nWait did you see that\n\n"
            "00:00:01.450 --> 00:00:02.900\nit actually worked cleanly\n",
            encoding="utf-8",
        )
    (local_dir / "dataset_manifest.json").write_text(
        json.dumps(
            {
                "videos": [
                    {"video_id": "clip_pop", "cohort": "popular", "view_count": 100000},
                    {"video_id": "clip_rec", "cohort": "recent", "view_count": 2000},
                ]
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "analysis_out"
    ds_dir = tmp_path / "ds_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.cli",
            "analyze-channel",
            "--local-dir",
            str(local_dir),
            "--slug",
            "synth_clipping_e2e",
            "--output-dir",
            str(out_dir),
            "--dataset-dir",
            str(ds_dir),
            "--skip-whisper",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"CLI failed: {proc.stderr}\n{proc.stdout}"

    rb_path = out_dir / "synth_clipping_e2e" / "style_rulebook.json"
    rp_path = out_dir / "synth_clipping_e2e" / "REPORT.md"
    cx_path = out_dir / "synth_clipping_e2e" / "CONTEXT.md"
    cs_dir = out_dir / "synth_clipping_e2e" / "contact_sheets"

    assert rb_path.exists() and rp_path.exists() and cx_path.exists()
    rb = json.loads(rb_path.read_text(encoding="utf-8"))
    assert rb["schema_version"] == "1.0.0"
    assert "verified_quantitative" in rb
    assert "visual_inspection" in rb
    assert "hypotheses" in rb
    assert "engine_a_targets" in rb and len(rb["engine_a_targets"]) >= 8
    assert rb["verified_quantitative"]["sample_summary"]["videos_processed"] == 2
    assert len(cx_path.read_text(encoding="utf-8").splitlines()) <= 150
    assert len(list(cs_dir.glob("*.png"))) >= 1


def test_view_count_parser_and_cohort_merge() -> None:
    from src.analysis.collector import _parse_view_count_text, merge_popular_and_recent_lists

    assert _parse_view_count_text("25M views") == 25_000_000
    assert _parse_view_count_text("7.8M views") == 7_800_000
    assert _parse_view_count_text("27K views") == 27_000
    assert _parse_view_count_text("Some title, 27 thousand views - play Short") == 27_000
    assert _parse_view_count_text("1,234 views") == 1_234
    assert _parse_view_count_text("No views") == 0

    merged = merge_popular_and_recent_lists(
        [{"video_id": "p1", "view_count": 100}, {"video_id": "both1", "view_count": 90}],
        [{"video_id": "both1", "view_count": 90}, {"video_id": "r1", "view_count": 10}],
        popular_count=2,
        recent_count=2,
    )
    assert [(m["video_id"], m["cohort"]) for m in merged] == [
        ("p1", "popular"),
        ("both1", "both"),
        ("r1", "recent"),
    ]


def test_degraded_metadata_vtt_zero_pollution(tmp_path: Path) -> None:
    from src.analysis.audio_script import analyze_vtt_only_transcript
    from src.analysis.models import DatasetManifest, VideoAnalysisRecord, VideoManifestEntry, VisionMetrics
    from src.analysis.rulebook import build_rulebook, render_context_md, render_report_md

    vtt = tmp_path / "demo.vtt"
    vtt.write_text(
        "WEBVTT\n\n00:00:00.100 --> 00:00:01.600\nWait look at what happened\n\n"
        "00:00:02.100 --> 00:00:04.200\nhe actually did it right now\n",
        encoding="utf-8",
    )
    entry = VideoManifestEntry(
        video_id="demo_403",
        url="https://www.youtube.com/shorts/demo_403",
        cohort="popular",
        view_count=500_000,
        like_count=25_000,
        duration_sec=10.0,
        width=1080,
        height=1920,
        native_fps=60.0,
        audio_language="en",
        local_subtitle_path=str(vtt),
        download_status="blocked_bot_check",
    )
    vision = VisionMetrics(
        video_id="demo_403",
        width=1080,
        height=1920,
        native_fps=60.0,
        total_frames_processed=0,
        duration_sec=10.0,
    )
    audio = analyze_vtt_only_transcript(vtt, video_id="demo_403", duration_sec=10.0, audio_language_tag="en")
    assert audio.has_audio is False
    assert audio.integrated_lufs is None
    assert audio.word_count == 11
    assert audio.opening_3s_wps is not None and audio.opening_3s_wps > 0.0

    manifest = DatasetManifest(
        slug="clippingmaniaa_test",
        source_url="https://www.youtube.com/@clippingmaniaa/shorts",
        access_limited=True,
        access_note="HTTP 403",
        videos=[entry],
    )
    rec = VideoAnalysisRecord(manifest=entry, vision=vision, audio=audio)
    rb = build_rulebook(manifest, [rec], analysis_dir=tmp_path, format_profile="clipping")
    pop = rb["verified_quantitative"]["cohorts"]["popular"]
    assert pop["duration_sec"]["median"] == 10.0
    assert pop["native_fps"]["median"] == 60.0
    assert pop["like_to_view_ratio"]["median"] == pytest.approx(0.05, abs=1e-4)
    assert pop["words_per_minute"]["n"] == 1
    assert pop["opening_3s_wps"]["n"] == 1
    # Pixel & waveform metrics MUST remain strictly n=0, median=None (zero pollution)
    for forbidden in (
        "cuts_per_minute",
        "motion_share_static",
        "caption_y_center_pct",
        "integrated_lufs",
        "true_peak_dbfs",
        "audio_silence_max_sec",
    ):
        assert pop[forbidden]["n"] == 0, f"{forbidden} polluted: {pop[forbidden]}"
        assert pop[forbidden]["median"] is None
    assert pop["caption_detected_rate"] is None
    assert pop["ending_style_counts"] == {}
    report = render_report_md(rb, [rec])
    ctx = render_context_md(rb)
    assert "n/a (403)" in report
    assert "Residential-IP Local WSL Rerun Command" in report
    assert len(ctx.splitlines()) <= 150


def test_visual_cross_verification_regressions(tmp_path: Path) -> None:
    w, h, fps = 540, 960, 30.0

    # Case A: 10s slow gradual zoom (1.00x -> 1.15x) must NOT collapse to static
    base_zoom = _make_textured_canvas(w, h, seed=21, palette="cool")
    zoom10_frames: list[np.ndarray] = []
    for i in range(300):
        t = i / fps
        zf = 1.0 + 0.15 * (t / 10.0)
        cw = w / zf
        ch = h / zf
        x0 = (w - cw) * 0.5
        y0 = (h - ch) * 0.5
        src_pts = np.float32([[x0, y0], [x0 + cw, y0], [x0, y0 + ch]])
        dst_pts = np.float32([[0, 0], [w, 0], [0, h]])
        mat = cv2.getAffineTransform(src_pts, dst_pts)
        zoom10_frames.append(cv2.warpAffine(base_zoom, mat, (w, h), flags=cv2.INTER_LINEAR))
    zoom10_mp4 = tmp_path / "slow_zoom_10s.mp4"
    _write_mp4_from_frames(zoom10_mp4, zoom10_frames, fps=fps)

    mz = analyze_video_vision(zoom10_mp4, video_id="slow_zoom_10s", save_artifacts=False)
    assert mz.dominant_motion_class == "gradual_zoom", f"share={mz.motion_time_share}"
    assert mz.motion_time_share.get("gradual_zoom", 0.0) >= 0.70
    assert 1.09 <= mz.max_zoom_ratio <= 1.22, f"max_zoom={mz.max_zoom_ratio}"

    # Case B: Horizontal background grid lines + flickering bottom_right HUD + zero captions/banner
    grid_bg = np.full((h, w, 3), 26, dtype=np.uint8)
    for y in range(0, h, 48):
        cv2.line(grid_bg, (0, y), (w, y), (72, 72, 82), 1)
    case_b_frames: list[np.ndarray] = []
    for i in range(180):
        f = grid_bg.copy()
        phase = i // 3
        rng = np.random.default_rng(2000 + phase)
        cv2.rectangle(f, (int(w * 0.72), int(h * 0.76)), (int(w * 0.98), int(h * 0.98)), (15, 15, 20), -1)
        for line_idx in range(6):
            yy = int(h * 0.78) + line_idx * 28
            col = (245, 245, 245) if (line_idx + phase) % 2 == 0 else (40, 235, 90)
            x_end = int(w * 0.74) + int(rng.integers(45, 125))
            cv2.rectangle(f, (int(w * 0.74), yy), (x_end, yy + 14), col, -1)
        case_b_frames.append(f)
    case_b_mp4 = tmp_path / "grid_hud_only.mp4"
    _write_mp4_from_frames(case_b_mp4, case_b_frames, fps=fps)

    mb = analyze_video_vision(case_b_mp4, video_id="grid_hud_only", save_artifacts=False)
    assert "bottom_right" in mb.detected_hud_zones, f"hud={mb.hud_zone_scores}"
    assert mb.caption_detected is False
    assert mb.top_banner_detected is False
    assert mb.split_screen_ratio == 0.0

    # Case C: True 50/50 split-screen + 3.0s opening top hook banner inside a 12s video
    split_base = np.zeros((h, w, 3), dtype=np.uint8)
    split_base[: h // 2, :] = (40, 85, 185)  # warm orange-red top half
    split_base[h // 2 :, :] = (175, 105, 35)  # cool blue bottom half
    case_c_frames: list[np.ndarray] = []
    for i in range(360):
        f = split_base.copy()
        if i < 90:  # 0.0..3.0s (25% of 12s clip)
            cv2.rectangle(f, (int(w * 0.18), int(h * 0.08)), (int(w * 0.82), int(h * 0.21)), (18, 18, 22), -1)
            cv2.putText(
                f,
                "WAIT FOR IT",
                (int(w * 0.22), int(h * 0.135)),
                cv2.FONT_HERSHEY_DUPLEX,
                1.25,
                (255, 255, 255),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                f,
                "CRAZY MOMENT",
                (int(w * 0.20), int(h * 0.185)),
                cv2.FONT_HERSHEY_DUPLEX,
                1.10,
                (255, 230, 60),
                3,
                cv2.LINE_AA,
            )
        case_c_frames.append(f)
    case_c_mp4 = tmp_path / "split_opening_banner.mp4"
    _write_mp4_from_frames(case_c_mp4, case_c_frames, fps=fps)

    mc = analyze_video_vision(case_c_mp4, video_id="split_opening_banner", save_artifacts=False)
    assert mc.split_screen_ratio >= 0.80, f"split_ratio={mc.split_screen_ratio}"
    assert mc.split_screen_seam_y is not None and 0.45 <= mc.split_screen_seam_y <= 0.55
    assert mc.top_banner_detected is True, f"top_banner={mc.top_banner_detected}, dur={mc.top_banner_duration_sec}"
    assert 2.2 <= mc.top_banner_duration_sec <= 3.8, f"dur={mc.top_banner_duration_sec}"


def test_reusable_profile_isolation_and_opening_tags(tmp_path: Path) -> None:
    from src.analysis.audio_script import _detect_opening_pattern_tags
    from src.analysis.models import DatasetManifest
    from src.analysis.rulebook import build_rulebook

    for generic_slug in ("ricksclips3000", "satisfying_shape5"):
        m_gen = DatasetManifest(slug=generic_slug, source_url=f"https://www.youtube.com/@{generic_slug}/shorts")
        rb_gen = build_rulebook(m_gen, [], analysis_dir=tmp_path / generic_slug, format_profile="auto")
        assert rb_gen["format_profile"] == "generic"
        assert "engine_a_targets" not in rb_gen

    m_clip = DatasetManifest(
        slug="other_clipping_channel",
        source_url="https://www.youtube.com/@otherclips/shorts",
        access_limited=True,
    )
    rb_clip = build_rulebook(m_clip, [], analysis_dir=tmp_path / "empty_notes", format_profile="clipping")
    targets_blob = json.dumps(rb_clip["engine_a_targets"])
    for leaked in ("clippingmaniaa", "11 posters", "14/15", "16/20", "MQFyJ1dRPxk"):
        assert leaked not in targets_blob, f"Leaked channel-specific string: {leaked}"
    by_dim = {t["dimension"]: t for t in rb_clip["engine_a_targets"]}
    assert by_dim["Caption Vertical Band (y center)"]["channel_target_popular"] == "n/a"
    assert by_dim["Top Hook Banner Coverage"]["channel_target_popular"] == "n/a"

    tags = _detect_opening_pattern_tags("I'm in your city, wait what?")
    assert "question" in tags
    assert "exclamatory_or_interrupt" in tags
    assert "direct_address_or_pov" in tags
