"""Unit & integration tests for dynamic active-speaker & movement-following camera tracking."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from src.config import CampaignConfig, FramingMode, Platform
from src.models import ClipPlan, HookVariant, WordTimestamp
from src.qa import run_qa_checks
from src.renderers.base import RenderJob
from src.renderers.ffmpeg_renderer import (
    CameraSegment,
    FFmpegRenderer,
    SmartFramingPlan,
    _nms_face_boxes,
    analyze_dynamic_speaker_timeline,
    build_piecewise_crop_x_expr,
    build_podcast_smart_filtergraph,
    score_lower_face_motion,
    stabilize_camera_timeline,
)
from src.subtitles import write_ass_subtitles


def test_deadband_filtering_and_min_hold_prevent_flicker() -> None:
    # Small < 5% jitter around x=0.50 -> must collapse to 1 single stable segment
    jitter_samples = [(i * 0.33, 0.50 + (0.03 if i % 2 == 0 else -0.02)) for i in range(24)]
    crop_w, crop_h, segs = stabilize_camera_timeline(
        jitter_samples,
        clip_duration_sec=8.0,
        frame_width=1280,
        frame_height=720,
        deadband_norm=0.08,
        min_hold_sec=1.5,
    )
    assert crop_w == 404
    assert crop_h == 720
    assert len(segs) == 1
    assert segs[0].t_start == 0.0
    assert segs[0].t_end == 8.0

    # Single subject moving from right (0.75) in t=0..4s to left (0.25) in t=4..8s
    move_samples = [(t * 0.33, 0.75 if t * 0.33 < 4.0 else 0.25) for t in range(25)]
    _, _, move_segs = stabilize_camera_timeline(
        move_samples,
        clip_duration_sec=8.0,
        frame_width=1280,
        frame_height=720,
        deadband_norm=0.08,
        min_hold_sec=1.5,
    )
    assert len(move_segs) == 2
    assert move_segs[0].center_x == pytest.approx(0.75, abs=0.02)
    assert move_segs[1].center_x == pytest.approx(0.25, abs=0.02)
    assert move_segs[0].crop_x_px > move_segs[1].crop_x_px + 400
    assert move_segs[0].t_end >= 3.9

    # Rapid alternation every 0.5s must respect min_hold_sec=1.5s
    rapid_samples = [(i * 0.5, 0.25 if i % 2 == 0 else 0.75) for i in range(16)]
    _, _, rapid_segs = stabilize_camera_timeline(
        rapid_samples,
        clip_duration_sec=8.0,
        frame_width=1280,
        frame_height=720,
        deadband_norm=0.08,
        min_hold_sec=1.5,
    )
    for seg in rapid_segs[:-1]:
        assert (seg.t_end - seg.t_start) >= 1.5 - 1e-6


def test_piecewise_crop_expr_escapes_commas_and_nms_dedups() -> None:
    segs = [
        CameraSegment(t_start=0.0, t_end=3.5, center_x=0.75, crop_x_px=758),
        CameraSegment(t_start=3.5, t_end=6.0, center_x=0.25, crop_x_px=118),
        CameraSegment(t_start=6.0, t_end=8.0, center_x=0.50, crop_x_px=438),
    ]
    expr = build_piecewise_crop_x_expr(segs)
    # Every comma inside if(...) must be escaped with \, for FFmpeg filter_complex
    assert "if(lt(t\\,3.500)\\,758\\,if(lt(t\\,6.000)\\,118\\,438))" == expr

    fg = build_podcast_smart_filtergraph(
        SmartFramingPlan(
            layout="dynamic_track",
            frame_width=1280,
            frame_height=720,
            crop_width=404,
            crop_height=720,
            segments=tuple(segs),
        )
    )
    assert f"crop=w=404:h=720:x='{expr}':y=0" in fg
    assert "setpts=PTS-STARTPTS" in fg

    # NMS deduplicates overlapping boxes from frontal + alt2 + profile cascades
    deduped = _nms_face_boxes(
        [(100, 100, 80, 80), (105, 104, 78, 78), (340, 100, 80, 80)],
        iou_thresh=0.35,
    )
    assert len(deduped) == 2


def test_two_person_active_speaker_lower_face_motion_switches_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two-person scene: Speaker A (left, x=0.25) has mouth motion in t=0..4s,
    Speaker B (right, x=0.75) has mouth motion in t=4..8s -> timeline switches from A to B.
    """
    src_mp4 = tmp_path / "two_speakers_active.mp4"
    writer = cv2.VideoWriter(
        str(src_mp4),
        cv2.VideoWriter_fourcc(*"mp4v"),
        15.0,
        (640, 360),
    )
    try:
        for f_idx in range(120):  # 8 seconds at 15 fps
            t = f_idx / 15.0
            frame = np.full((360, 640, 3), 24, dtype=np.uint8)
            # Speaker A face box (left: x=110..210, y=90..210 -> cx=160/640=0.25)
            cv2.rectangle(frame, (110, 90), (210, 210), (180, 170, 160), -1)
            # Speaker B face box (right: x=430..530, y=90..210 -> cx=480/640=0.75)
            cv2.rectangle(frame, (430, 90), (530, 210), (180, 170, 160), -1)

            # Animate lower 40% (mouth/jaw region y=162..210) of active speaker
            mouth_open = (f_idx % 2 == 0)
            if t < 4.0:
                col_a = (20, 20, 20) if mouth_open else (240, 240, 240)
                cv2.rectangle(frame, (130, 170), (190, 204), col_a, -1)
            else:
                col_b = (20, 20, 20) if mouth_open else (240, 240, 240)
                cv2.rectangle(frame, (450, 170), (510, 204), col_b, -1)
            writer.write(frame)
    finally:
        writer.release()

    # Return both speaker face boxes (scaled to downscale_width=480 -> scale=0.75)
    def _fake_detect(_cv2, gray, _frontals, _profile):
        sw = gray.shape[1]
        sh = gray.shape[0]
        box_a = (int(sw * 110 / 640), int(sh * 90 / 360), int(sw * 100 / 640), int(sh * 120 / 360))
        box_b = (int(sw * 430 / 640), int(sh * 90 / 360), int(sw * 100 / 640), int(sh * 120 / 360))
        return [box_a, box_b]

    monkeypatch.setattr("src.renderers.ffmpeg_renderer._detect_multi_angle_faces", _fake_detect)

    plan = analyze_dynamic_speaker_timeline(
        src_mp4,
        start_sec=0.0,
        end_sec=8.0,
        sample_fps=3.0,
        min_hold_sec=1.5,
    )
    assert plan.layout == "dynamic_track"
    assert len(plan.segments) == 2
    # Segment 1 locked on Speaker A (~0.25), Segment 2 switched cleanly to Speaker B (~0.75)
    assert plan.segments[0].center_x == pytest.approx(0.25, abs=0.05)
    assert plan.segments[1].center_x == pytest.approx(0.75, abs=0.05)
    assert 3.8 <= plan.segments[0].t_end <= 5.2


def test_moving_subject_right_to_left_real_render_follows_subject(tmp_path: Path) -> None:
    """Render a real 8s 1280x720 video where a subject moves from right (x=0.75, coral) in t=0..4s
    to left (x=0.25, cyan) in t=4..8s, and verify the 9:16 dynamic crop follows right -> left and passes QA.
    """
    raw_vid = tmp_path / "moving_raw.mp4"
    writer = cv2.VideoWriter(str(raw_vid), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1280, 720))
    try:
        for f_idx in range(240):  # 8s at 30fps
            t = f_idx / 30.0
            # Studio slate background (non-black)
            frame = np.full((720, 1280, 3), (68, 50, 40), dtype=np.uint8)
            wobble = int(28 * np.sin(8.0 * t))
            if t < 4.0:
                # Vivid coral-orange subject (BGR: 54, 90, 255) on RIGHT (cx ~ 960 = 0.75)
                cx = 960 + wobble
                cv2.rectangle(frame, (cx - 120, 260), (cx + 120, 680), (54, 90, 255), -1)
                cv2.circle(frame, (cx, 190), 75, (165, 195, 245), -1)
            else:
                # Vivid cyan-blue subject (BGR: 255, 200, 0) on LEFT (cx ~ 320 = 0.25)
                cx = 320 + wobble
                cv2.rectangle(frame, (cx - 120, 260), (cx + 120, 680), (255, 200, 0), -1)
                cv2.circle(frame, (cx, 190), 75, (165, 195, 245), -1)
            writer.write(frame)
    finally:
        writer.release()

    src_mp4 = tmp_path / "moving_subject.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(raw_vid),
            "-f", "lavfi", "-i", "sine=frequency=340:duration=8",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "48000", "-ac", "2", "-shortest",
            str(src_mp4),
        ],
        check=True,
    )

    sub_ass = tmp_path / "sub.ass"
    write_ass_subtitles(
        sub_ass,
        [WordTimestamp(word="FOLLOW", start=1.5, end=2.5), WordTimestamp(word="SUBJECT", start=5.5, end=6.5)],
        clip_start_sec=0.0,
        clip_end_sec=8.0,
        platform=Platform.YOUTUBE_SHORTS,
    )
    campaign = CampaignConfig(
        campaign_name="dynamic_follow_test",
        platform=Platform.YOUTUBE_SHORTS,
        min_clip_duration_sec=5.0,
        max_clip_duration_sec=12.0,
        framing_mode=FramingMode.PODCAST_SMART,
        num_clips=1,
        variants_per_clip=1,
        hook_duration_sec=1.5,
    )
    clip = ClipPlan(
        clip_index=1,
        start_sec=0.0,
        end_sec=8.0,
        retention_reason="dynamic motion test",
        variants=[
            HookVariant(
                variant_index=1,
                hook_style="Curiosity",
                hook_banner_text="DYNAMIC CAMERA",
                opening_sfx="whoosh",
                visual_variation="static_bold",
                title="Moving Subject Test",
                caption="Dynamic camera tracking test",
                hashtags=["#shorts"],
            )
        ],
    )

    out_mp4 = tmp_path / "followed.mp4"
    renderer = FFmpegRenderer()
    res = renderer.render_variant(
        RenderJob(
            video_id="dyn_v1",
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
    assert qa.passed is True, f"QA failed: {qa.errors}"

    # Verify frame at t=2.0s is centered on the RIGHT coral subject (high R, low B)
    f2_png = tmp_path / "t2.png"
    f6_png = tmp_path / "t6.png"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "2.0", "-i", str(out_mp4), "-frames:v", "1", str(f2_png)], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "6.0", "-i", str(out_mp4), "-frames:v", "1", str(f6_png)], check=True)

    arr2 = np.asarray(Image.open(f2_png).convert("RGB"), dtype=np.float32)
    arr6 = np.asarray(Image.open(f6_png).convert("RGB"), dtype=np.float32)
    c2 = arr2[700:1100, 340:740].mean(axis=(0, 1))
    c6 = arr6[700:1100, 340:740].mean(axis=(0, 1))
    assert c2[0] > 180 and c2[0] > c2[2] + 80, f"Expected coral subject at t=2s, got RGB={c2}"
    assert c6[2] > 180 and c6[2] > c6[0] + 80, f"Expected cyan subject at t=6s, got RGB={c6}"


def test_explicit_podcast_split_mode_uses_two_person_split(tmp_path: Path) -> None:
    src = tmp_path / "src.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=0x1e293b:s=1280x720:r=15:d=3",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(src),
        ],
        check=True,
    )
    camp = CampaignConfig(
        campaign_name="explicit_split",
        framing_mode=FramingMode.PODCAST_SPLIT,
        min_clip_duration_sec=5.0,
        max_clip_duration_sec=10.0,
    )
    clip = ClipPlan(
        clip_index=1, start_sec=0.0, end_sec=3.0, retention_reason="split",
        variants=[
            HookVariant(
                variant_index=1, hook_style="Curiosity", hook_banner_text="SPLIT",
                opening_sfx="whoosh", title="Split Title", caption="Split Caption", hashtags=["#a"],
            )
        ],
    )
    job = RenderJob(
        video_id="s1", source_video=src, output_path=tmp_path / "o.mp4",
        subtitle_path=tmp_path / "s.ass", work_dir=tmp_path, clip=clip, variant=clip.variants[0], campaign=camp,
    )
    fg = FFmpegRenderer()._build_base_framing_chain(job)
    assert "vstack=inputs=2" in fg
    assert "drawbox=x=0:y=959:w=1080:h=2" in fg
