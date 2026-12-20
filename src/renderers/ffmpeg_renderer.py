"""Step 3B — FFmpeg + Pillow + .ASS Renderer (Intel i7-7600U optimized).

Produces 1080x1920 H.264/AAC vertical videos with:
- streamer_split (configurable facecam bounding box) or podcast_center framing
- Pillow-rendered top hook banner cards for the first 3 seconds (distinct per variant)
- Distinct first-3-second visual variation (zoom_punch, cut_in, subtle_push, pan_drift, static_bold)
- Opening SFX from assets/sfx/ mixed at t=0
- Optional watermark overlay and ducked background music
- Optional Intel QuickSync (h264_vaapi) with automatic fallback to libx264 -preset veryfast
- Configurable nice -n 19 CPU scheduling
"""

from __future__ import annotations

import shutil
import subprocess
import textwrap
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.config import FramingMode, ResourceConfig, WatermarkConfig
from src.renderers.base import Renderer, RenderJob, RenderResult

TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920

# Distinct accent colors (RGB) per hook style for immediate visual differentiation
HOOK_STYLE_COLORS: dict[str, tuple[int, int, int]] = {
    "curiosity": (0, 209, 255),
    "controversial": (255, 59, 92),
    "bold claim": (255, 184, 0),
    "question": (168, 85, 247),
    "climax-tease": (16, 185, 129),
    "pattern-interrupt": (255, 107, 0),
    "data-shock": (59, 130, 246),
}

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
]


def _load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _accent_for_style(hook_style: str) -> tuple[int, int, int]:
    lower = hook_style.lower()
    for key, rgb in HOOK_STYLE_COLORS.items():
        if key in lower:
            return rgb
    return (255, 196, 0)


def generate_hook_banner_png(
    *,
    output_path: Path,
    hook_style: str,
    banner_text: str,
    width: int = 960,
    height: int = 260,
) -> Path:
    """Render a crisp transparent RGBA PNG hook banner card using Pillow."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    accent = _accent_for_style(hook_style)
    # Main dark translucent rounded card with accent border
    draw.rounded_rectangle(
        [(8, 8), (width - 8, height - 8)],
        radius=28,
        fill=(14, 17, 26, 232),
        outline=(*accent, 255),
        width=6,
    )

    # Top style pill badge
    badge_font = _load_bold_font(28)
    badge_label = hook_style.upper()[:28]
    badge_bbox = draw.textbbox((0, 0), badge_label, font=badge_font)
    badge_w = (badge_bbox[2] - badge_bbox[0]) + 44
    badge_h = 48
    badge_x0 = (width - badge_w) // 2
    badge_y0 = 24
    draw.rounded_rectangle(
        [(badge_x0, badge_y0), (badge_x0 + badge_w, badge_y0 + badge_h)],
        radius=16,
        fill=(*accent, 255),
    )
    draw.text(
        (width // 2, badge_y0 + badge_h // 2),
        badge_label,
        fill=(12, 14, 20, 255),
        font=badge_font,
        anchor="mm",
    )

    # Main hook headline text (wrapped up to 2 lines)
    # Control chars / newlines collapse to spaces; fit text inside the card (never silently drop words)
    clean_text = " ".join("".join(ch if ch.isprintable() else " " for ch in banner_text).upper().split())
    if not clean_text:
        clean_text = "WATCH THIS"
    max_text_w = width - 90
    wrapped: list[str] = []
    text_font = _load_bold_font(46)
    for size, wrap_w in ((46, 26), (40, 30), (34, 36), (30, 42)):
        text_font = _load_bold_font(size)
        wrapped = textwrap.wrap(clean_text, width=wrap_w, break_long_words=True)
        fits = len(wrapped) <= 2 and all(
            draw.textlength(line, font=text_font) <= max_text_w for line in wrapped
        )
        if fits:
            break
    else:
        wrapped = textwrap.wrap(clean_text, width=42, break_long_words=True)[:2]
        if wrapped:
            wrapped[-1] = wrapped[-1][:39].rstrip() + "..."

    y_start = 112 if len(wrapped) == 2 else 142
    line_gap = 58
    for idx, line in enumerate(wrapped):
        y_pos = y_start + idx * line_gap
        # Subtle shadow for crisp legibility
        draw.text((width // 2 + 2, y_pos + 2), line, fill=(0, 0, 0, 200), font=text_font, anchor="mm")
        draw.text((width // 2, y_pos), line, fill=(255, 255, 255, 255), font=text_font, anchor="mm")

    img.save(output_path, format="PNG")
    return output_path


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a file path for FFmpeg filter options like ass='...'."""
    s = str(path.resolve())
    return s.replace("\\", r"\\").replace(":", r"\:").replace("'", r"\'")


def _resolve_sfx_path(sfx_dir: str, sfx_tag: str) -> Path | None:
    base = Path(sfx_dir)
    for ext in (".wav", ".mp3", ".m4a", ".ogg"):
        cand = base / f"{sfx_tag}{ext}"
        if cand.exists() and cand.stat().st_size > 0:
            return cand
    return None


def _vaapi_available(device: str) -> bool:
    if not Path(device).exists():
        return False
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0 and "h264_vaapi" in proc.stdout


def _has_audio_stream(path: Path) -> bool:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
         "stream=index", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0 and bool(proc.stdout.strip())


def _even(val: int) -> int:
    return val if val % 2 == 0 else val - 1


def _watermark_overlay_expr(wm: WatermarkConfig) -> str:
    m = wm.margin_px
    if wm.position == "top_left":
        return f"x={m}:y={m}"
    if wm.position == "top_right":
        return f"x=W-w-{m}:y={m}"
    if wm.position == "bottom_left":
        return f"x={m}:y=H-h-{m}"
    return f"x=W-w-{m}:y=H-h-{m}"


from dataclasses import dataclass
import statistics
from typing import Any, Literal


@dataclass(frozen=True)
class CameraSegment:
    """A stable horizontal crop segment in clip-relative seconds [t_start, t_end]."""

    t_start: float
    t_end: float
    center_x: float
    crop_x_px: int


@dataclass(frozen=True)
class SmartFramingPlan:
    """Result of lightweight CPU face-aware / dynamic speaker analysis."""

    layout: Literal[
        "dynamic_track",
        "two_person_split",
        "single_face_center",
        "zero_face_blur_letterbox",
        "fallback_center",
    ]
    left_center_x: float = 0.25
    right_center_x: float = 0.75
    single_center_x: float = 0.50
    sampled_frames: int = 0
    two_face_ratio: float = 0.0
    single_face_ratio: float = 0.0
    frame_width: int = 1280
    frame_height: int = 720
    crop_width: int = 404
    crop_height: int = 720
    segments: tuple[CameraSegment, ...] = ()


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = (aw * ah) + (bw * bh) - inter
    return inter / float(union) if union > 0 else 0.0


def _nms_face_boxes(
    boxes: list[tuple[int, int, int, int]],
    iou_thresh: float = 0.35,
) -> list[tuple[int, int, int, int]]:
    """Deduplicate overlapping multi-cascade detections via area-sorted IoU NMS."""
    if not boxes:
        return []
    ranked = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept: list[tuple[int, int, int, int]] = []
    for box in ranked:
        if all(_box_iou(box, prev) < iou_thresh for prev in kept):
            kept.append(box)
    return kept


def score_lower_face_motion(
    prev_gray: Any,
    curr_gray: Any,
    box: tuple[int, int, int, int],
) -> float:
    """Measure frame-to-frame grayscale difference energy in the lower 40% (mouth/jaw) of a face box."""
    import numpy as np

    h_img, w_img = curr_gray.shape[:2]
    x, y, w, h = box
    x0 = max(0, x)
    x1 = min(w_img, x + w)
    y0 = max(0, y + int(h * 0.60))
    y1 = min(h_img, y + h)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    diff = np.abs(
        curr_gray[y0:y1, x0:x1].astype(np.float32) - prev_gray[y0:y1, x0:x1].astype(np.float32)
    )
    return float(np.mean(diff))


def detect_motion_centroid_x(
    prev_gray: Any,
    curr_gray: Any,
    *,
    pixel_diff_thresh: float = 18.0,
    min_motion_ratio: float = 0.005,
) -> float | None:
    """Return normalized horizontal centroid (0..1) of significant foreground motion, or None."""
    import numpy as np

    diff = np.abs(curr_gray.astype(np.float32) - prev_gray.astype(np.float32))
    mask = diff >= pixel_diff_thresh
    motion_pixels = int(np.count_nonzero(mask))
    total_pixels = int(mask.size)
    if total_pixels == 0 or (motion_pixels / float(total_pixels)) < min_motion_ratio:
        return None
    col_weights = np.sum(mask, axis=0).astype(np.float64)
    total_w = float(np.sum(col_weights))
    if total_w <= 0.0:
        return None
    xs = np.arange(mask.shape[1], dtype=np.float64)
    cx = float(np.sum(xs * col_weights) / total_w)
    return max(0.0, min(1.0, cx / float(mask.shape[1])))


def _center_x_to_crop_x(center_x: float, frame_width: int, crop_width: int) -> int:
    max_x = max(0, frame_width - crop_width)
    raw_x = center_x * float(frame_width) - (crop_width / 2.0)
    return int(round(max(0.0, min(float(max_x), raw_x))))


def stabilize_camera_timeline(
    samples: list[tuple[float, float]],
    *,
    clip_duration_sec: float,
    frame_width: int,
    frame_height: int,
    deadband_norm: float = 0.08,
    min_hold_sec: float = 1.5,
    max_segments: int = 40,
) -> tuple[int, int, list[CameraSegment]]:
    """Convert raw (t_sec, center_x_norm) samples into clean, watchable camera cut segments.

    Enforces:
      - horizontal deadband (ignores < deadband_norm jitter)
      - minimum hold duration (min_hold_sec) before cutting to a new speaker/position
      - adjacent segment merging for near-identical crop_x_px
      - hard cap on total segments (<= max_segments) for compact FFmpeg expressions
    """
    crop_h = _even(frame_height)
    crop_w = min(_even(frame_width), _even(int(round(crop_h * TARGET_WIDTH / float(TARGET_HEIGHT)))))
    crop_w = max(2, crop_w)

    if not samples:
        cx = 0.5
        return crop_w, crop_h, [
            CameraSegment(
                t_start=0.0,
                t_end=round(clip_duration_sec, 3),
                center_x=cx,
                crop_x_px=_center_x_to_crop_x(cx, frame_width, crop_w),
            )
        ]

    # Step 1: Deadband + minimum hold state machine
    cur_cx = samples[0][1]
    seg_start = 0.0
    raw_segments: list[CameraSegment] = []

    for t_sec, target_cx in samples[1:]:
        if abs(target_cx - cur_cx) < deadband_norm:
            continue
        if (t_sec - seg_start) < min_hold_sec:
            continue
        raw_segments.append(
            CameraSegment(
                t_start=round(seg_start, 3),
                t_end=round(t_sec, 3),
                center_x=round(cur_cx, 4),
                crop_x_px=_center_x_to_crop_x(cur_cx, frame_width, crop_w),
            )
        )
        cur_cx = target_cx
        seg_start = t_sec

    raw_segments.append(
        CameraSegment(
            t_start=round(seg_start, 3),
            t_end=round(max(seg_start + 0.05, clip_duration_sec), 3),
            center_x=round(cur_cx, 4),
            crop_x_px=_center_x_to_crop_x(cur_cx, frame_width, crop_w),
        )
    )

    # Step 2: Merge adjacent segments with near-identical crop_x_px
    merged: list[CameraSegment] = []
    for seg in raw_segments:
        if merged and abs(merged[-1].crop_x_px - seg.crop_x_px) <= 8:
            prev = merged[-1]
            merged[-1] = CameraSegment(
                t_start=prev.t_start,
                t_end=seg.t_end,
                center_x=prev.center_x,
                crop_x_px=prev.crop_x_px,
            )
        else:
            merged.append(seg)

    # Step 3: Cap total segments <= max_segments by absorbing shortest segments into neighbors
    while len(merged) > max_segments:
        idx = min(range(len(merged)), key=lambda i: merged[i].t_end - merged[i].t_start)
        if idx == 0:
            nxt = merged[1]
            merged[1] = CameraSegment(
                t_start=merged[0].t_start,
                t_end=nxt.t_end,
                center_x=nxt.center_x,
                crop_x_px=nxt.crop_x_px,
            )
            merged.pop(0)
        else:
            prev = merged[idx - 1]
            merged[idx - 1] = CameraSegment(
                t_start=prev.t_start,
                t_end=merged[idx].t_end,
                center_x=prev.center_x,
                crop_x_px=prev.crop_x_px,
            )
            merged.pop(idx)

    return crop_w, crop_h, merged


def build_piecewise_crop_x_expr(segments: list[CameraSegment] | tuple[CameraSegment, ...]) -> str:
    """Build a comma-escaped FFmpeg piecewise if(lt(t\\,T)\\,X\\,...) expression for crop x."""
    if not segments:
        return "0"
    if len(segments) == 1:
        return str(segments[0].crop_x_px)

    expr = str(segments[-1].crop_x_px)
    for seg in reversed(segments[:-1]):
        expr = f"if(lt(t\\,{seg.t_end:.3f})\\,{seg.crop_x_px}\\,{expr})"
    return expr


def _load_face_cascades(cv2: Any) -> tuple[list[Any], Any | None]:
    """Load bundled frontal (default + alt2) and profile Haar cascades if present."""
    cascade_dir = Path(cv2.data.haarcascades)
    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    if cascade_cls is None:
        return [], None

    frontals: list[Any] = []
    for name in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
        p = cascade_dir / name
        if p.exists():
            clf = cascade_cls(str(p))
            if not clf.empty():
                frontals.append(clf)

    profile = None
    prof_path = cascade_dir / "haarcascade_profileface.xml"
    if prof_path.exists():
        p_clf = cascade_cls(str(prof_path))
        if not p_clf.empty():
            profile = p_clf

    return frontals, profile


def _detect_multi_angle_faces(
    cv2: Any,
    gray: Any,
    frontals: list[Any],
    profile: Any | None,
) -> list[tuple[int, int, int, int]]:
    """Run frontal + right-profile + flipped left-profile cascades and deduplicate via NMS."""
    h_img, w_img = gray.shape[:2]
    raw_boxes: list[tuple[int, int, int, int]] = []

    for clf in frontals:
        dets = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
        for x, y, w, h in dets:
            raw_boxes.append((int(x), int(y), int(w), int(h)))

    if profile is not None:
        dets_r = profile.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
        for x, y, w, h in dets_r:
            raw_boxes.append((int(x), int(y), int(w), int(h)))

        flipped = cv2.flip(gray, 1)
        dets_l = profile.detectMultiScale(flipped, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
        for x, y, w, h in dets_l:
            orig_x = max(0, w_img - int(x) - int(w))
            raw_boxes.append((orig_x, int(y), int(w), int(h)))

    return _nms_face_boxes(raw_boxes, iou_thresh=0.35)


def analyze_dynamic_speaker_timeline(
    video_path: Path,
    *,
    start_sec: float,
    end_sec: float,
    sample_fps: float = 3.0,
    downscale_width: int = 480,
    deadband_norm: float = 0.08,
    min_hold_sec: float = 1.5,
    hold_lost_sec: float = 2.0,
    max_segments: int = 40,
) -> SmartFramingPlan:
    """Sample clip at ~3 FPS, track multi-angle faces + lower-face speaking motion + motion fallback.

    Returns a SmartFramingPlan with layout='dynamic_track' and stabilized CameraSegments,
    or 'zero_face_blur_letterbox' when neither faces nor meaningful motion appear,
    or 'fallback_center' if OpenCV/cascades are unavailable.
    """
    try:
        import cv2
    except ImportError:
        return SmartFramingPlan(layout="fallback_center")

    frontals, profile = _load_face_cascades(cv2)
    if not frontals and profile is None:
        return SmartFramingPlan(layout="fallback_center")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return SmartFramingPlan(layout="fallback_center")

    clip_dur = max(0.5, end_sec - start_sec)
    step_sec = 1.0 / max(1.0, sample_fps)
    num_samples = max(1, int(round(clip_dur * sample_fps)))
    # Bound extreme clip lengths while maintaining ~3 FPS on 25-55s shorts
    num_samples = min(num_samples, 240)
    sample_rel_times = [min(clip_dur, i * (clip_dur / num_samples)) for i in range(num_samples)]

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

    prev_gray = None
    prev_tracks: list[tuple[int, float, float]] = []  # (track_id, cx_norm, ema_motion)
    next_track_id = 1
    active_track_id: int | None = None

    last_valid_cx: float | None = None
    last_valid_t: float = -999.0
    first_detected_idx: int | None = None
    any_face_frames = 0
    two_face_frames = 0
    any_motion_frames = 0
    two_face_lefts: list[float] = []
    two_face_rights: list[float] = []
    timeline_samples: list[tuple[float, float]] = []
    valid_frames = 0

    try:
        for rel_t in sample_rel_times:
            cap.set(cv2.CAP_PROP_POS_MSEC, (start_sec + rel_t) * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            valid_frames += 1

            fh, fw = frame.shape[:2]
            if fw > 0 and fh > 0:
                src_w, src_h = fw, fh

            scale = min(1.0, float(downscale_width) / float(fw))
            small = cv2.resize(frame, (int(fw * scale), int(fh * scale))) if scale < 1.0 else frame
            sw = float(small.shape[1])
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            boxes = _detect_multi_angle_faces(cv2, gray, frontals, profile)

            target_cx: float | None = None
            motion_cx: float | None = None
            if boxes:
                any_face_frames += 1
                # Nearest-centroid matching to previous frame's face tracks
                new_tracks: list[tuple[int, float, float]] = []
                used_prev: set[int] = set()
                for box in boxes:
                    cx_norm = (float(box[0]) + float(box[2]) / 2.0) / sw
                    motion_e = (
                        score_lower_face_motion(prev_gray, gray, box)
                        if prev_gray is not None
                        else 0.0
                    )
                    best_idx = -1
                    best_dist = 0.18
                    for pi, (tid, pcx, _pema) in enumerate(prev_tracks):
                        if pi in used_prev:
                            continue
                        d = abs(cx_norm - pcx)
                        if d < best_dist:
                            best_dist = d
                            best_idx = pi
                    if best_idx >= 0:
                        used_prev.add(best_idx)
                        tid, _pcx, pema = prev_tracks[best_idx]
                        ema = 0.55 * motion_e + 0.45 * pema
                    else:
                        tid = next_track_id
                        next_track_id += 1
                        ema = motion_e
                    new_tracks.append((tid, cx_norm, ema))

                prev_tracks = new_tracks

                if len(new_tracks) >= 2:
                    cxs = sorted(t[1] for t in new_tracks)
                    if cxs[-1] - cxs[0] >= 0.20:
                        two_face_frames += 1
                        two_face_lefts.append(cxs[0])
                        two_face_rights.append(cxs[-1])

                    # Active-speaker selection via lower-40% mouth/jaw motion energy
                    best_track = max(new_tracks, key=lambda t: t[2])
                    cur_active = next((t for t in new_tracks if t[0] == active_track_id), None)
                    # Require meaningful margin over current speaker to avoid tie flicker
                    if cur_active is not None and best_track[2] <= cur_active[2] * 1.15 + 0.5:
                        chosen = cur_active
                    else:
                        chosen = best_track
                    active_track_id = chosen[0]
                    target_cx = chosen[1]
                else:
                    active_track_id = new_tracks[0][0]
                    target_cx = new_tracks[0][1]

                last_valid_cx = target_cx
                last_valid_t = rel_t
                if first_detected_idx is None:
                    first_detected_idx = len(timeline_samples)
            else:
                prev_tracks = []
                # Movement fallback when no face is detected
                motion_cx = (
                    detect_motion_centroid_x(prev_gray, gray)
                    if prev_gray is not None
                    else None
                )
                if motion_cx is not None:
                    any_motion_frames += 1
                    target_cx = motion_cx
                    last_valid_cx = target_cx
                    last_valid_t = rel_t
                    if first_detected_idx is None:
                        first_detected_idx = len(timeline_samples)
                elif last_valid_cx is not None and (rel_t - last_valid_t) <= hold_lost_sec:
                    target_cx = last_valid_cx
                else:
                    target_cx = 0.50

            timeline_samples.append((rel_t, target_cx))
            prev_gray = gray
    finally:
        cap.release()

    if valid_frames == 0:
        return SmartFramingPlan(layout="fallback_center")

    two_ratio = two_face_frames / float(valid_frames)
    single_ratio = max(0.0, (any_face_frames - two_face_frames) / float(valid_frames))

    # Zero faces AND zero meaningful motion across clip -> blurred 16:9 letterbox
    if any_face_frames == 0 and any_motion_frames == 0:
        return SmartFramingPlan(
            layout="zero_face_blur_letterbox",
            sampled_frames=valid_frames,
            frame_width=src_w,
            frame_height=src_h,
        )

    # Backfill leading samples (e.g. frame 0 before prev_gray existed) with first real detection
    if first_detected_idx is not None and first_detected_idx > 0:
        first_cx = timeline_samples[first_detected_idx][1]
        for i in range(first_detected_idx):
            timeline_samples[i] = (timeline_samples[i][0], first_cx)

    crop_w, crop_h, segments = stabilize_camera_timeline(
        timeline_samples,
        clip_duration_sec=clip_dur,
        frame_width=src_w,
        frame_height=src_h,
        deadband_norm=deadband_norm,
        min_hold_sec=min_hold_sec,
        max_segments=max_segments,
    )

    med_left = max(0.15, min(0.45, float(statistics.median(two_face_lefts)))) if two_face_lefts else 0.25
    med_right = max(0.55, min(0.85, float(statistics.median(two_face_rights)))) if two_face_rights else 0.75

    return SmartFramingPlan(
        layout="dynamic_track",
        left_center_x=round(med_left, 4),
        right_center_x=round(med_right, 4),
        single_center_x=segments[0].center_x if segments else 0.50,
        sampled_frames=valid_frames,
        two_face_ratio=round(two_ratio, 3),
        single_face_ratio=round(single_ratio, 3),
        frame_width=src_w,
        frame_height=src_h,
        crop_width=crop_w,
        crop_height=crop_h,
        segments=tuple(segments),
    )


def analyze_clip_smart_framing(
    video_path: Path,
    *,
    start_sec: float,
    end_sec: float,
    sample_interval_sec: float = 0.33,
    max_samples: int = 240,
) -> SmartFramingPlan:
    """Analyze clip framing using dynamic multi-angle face + active-speaker + motion tracking."""
    del max_samples
    sample_fps = max(1.0, 1.0 / max(0.1, sample_interval_sec))
    return analyze_dynamic_speaker_timeline(
        video_path,
        start_sec=start_sec,
        end_sec=end_sec,
        sample_fps=sample_fps,
    )


def build_podcast_smart_filtergraph(plan: SmartFramingPlan) -> str:
    """Build the 1080x1920 [v_framed] FFmpeg filter chain for a SmartFramingPlan."""
    if plan.layout == "dynamic_track" and plan.segments:
        x_expr = build_piecewise_crop_x_expr(plan.segments)
        return (
            f"[0:v]setpts=PTS-STARTPTS,"
            f"crop=w={plan.crop_width}:h={plan.crop_height}:x='{x_expr}':y=0,"
            f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:flags=lanczos,"
            f"setsar=1,fps=30,format=yuv420p[v_framed]"
        )

    if plan.layout == "two_person_split":
        half_h = TARGET_HEIGHT // 2  # 960 (even for yuv420p)
        lx = plan.left_center_x
        rx = plan.right_center_x
        return (
            f"[0:v]setpts=PTS-STARTPTS,split=2[v_lraw][v_rraw];"
            f"[v_lraw]crop=w='iw*0.50':h='ih':"
            f"x='min(max(0,iw*{lx:.4f}-iw*0.25),iw-iw*0.50)':y=0,"
            f"scale={TARGET_WIDTH}:{half_h}:force_original_aspect_ratio=increase,"
            f"crop={TARGET_WIDTH}:{half_h},setsar=1[v_top];"
            f"[v_rraw]crop=w='iw*0.50':h='ih':"
            f"x='min(max(0,iw*{rx:.4f}-iw*0.25),iw-iw*0.50)':y=0,"
            f"scale={TARGET_WIDTH}:{half_h}:force_original_aspect_ratio=increase,"
            f"crop={TARGET_WIDTH}:{half_h},setsar=1[v_bot];"
            f"[v_top][v_bot]vstack=inputs=2,"
            f"drawbox=x=0:y={half_h - 1}:w={TARGET_WIDTH}:h=2:color=0xd8dde6@0.95:t=fill,"
            f"fps=30,format=yuv420p[v_framed]"
        )

    if plan.layout == "single_face_center":
        cx = plan.single_center_x
        return (
            f"[0:v]setpts=PTS-STARTPTS,"
            f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=increase,"
            f"crop={TARGET_WIDTH}:{TARGET_HEIGHT}:"
            f"'min(max(0,iw*{cx:.4f}-{TARGET_WIDTH // 2}),iw-{TARGET_WIDTH})':"
            f"'(ih-{TARGET_HEIGHT})/2',"
            f"setsar=1,fps=30,format=yuv420p[v_framed]"
        )

    if plan.layout == "zero_face_blur_letterbox":
        return (
            f"[0:v]setpts=PTS-STARTPTS,split=2[v_bg_raw][v_fg_raw];"
            f"[v_bg_raw]scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=increase,"
            f"crop={TARGET_WIDTH}:{TARGET_HEIGHT},gblur=sigma=24,eq=brightness=-0.08[v_bg];"
            f"[v_fg_raw]scale={TARGET_WIDTH}:-2:force_original_aspect_ratio=decrease[v_fg];"
            f"[v_bg][v_fg]overlay=(W-w)/2:(H-h)/2,setsar=1,fps=30,format=yuv420p[v_framed]"
        )

    # fallback_center
    return (
        f"[0:v]setpts=PTS-STARTPTS,"
        f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=increase,"
        f"crop={TARGET_WIDTH}:{TARGET_HEIGHT},setsar=1,fps=30,format=yuv420p[v_framed]"
    )


class FFmpegRenderer(Renderer):
    """FFmpeg + Pillow + .ASS renderer tuned for low-core Ubuntu servers."""

    renderer_name = "ffmpeg_pillow_ass"

    def __init__(self) -> None:
        self._smart_cache: dict[tuple[str, float, float], SmartFramingPlan] = {}

    def _get_smart_framing_plan(self, job: RenderJob) -> SmartFramingPlan:
        key = (str(job.source_video.resolve()), job.clip.start_sec, job.clip.end_sec)
        if key not in self._smart_cache:
            self._smart_cache[key] = analyze_clip_smart_framing(
                job.source_video,
                start_sec=job.clip.start_sec,
                end_sec=job.clip.end_sec,
            )
        return self._smart_cache[key]

    def _build_base_framing_chain(self, job: RenderJob) -> str:
        """Build filtergraph converting [0:v] into a 1080x1920 [v_framed] stream with exact PTS=0."""
        campaign = job.campaign
        if campaign.framing_mode == FramingMode.STREAMER_SPLIT:
            top_h = _even(int(TARGET_HEIGHT * campaign.streamer_top_ratio))
            bot_h = TARGET_HEIGHT - top_h
            box = campaign.facecam_box
            return (
                f"[0:v]setpts=PTS-STARTPTS,split=2[v_cam_raw][v_game_raw];"
                f"[v_cam_raw]crop=w='iw*{box.width:.4f}':h='ih*{box.height:.4f}':"
                f"x='iw*{box.x:.4f}':y='ih*{box.y:.4f}',"
                f"scale={TARGET_WIDTH}:{top_h}:force_original_aspect_ratio=increase,"
                f"crop={TARGET_WIDTH}:{top_h},setsar=1[v_top];"
                f"[v_game_raw]scale={TARGET_WIDTH}:{bot_h}:force_original_aspect_ratio=increase,"
                f"crop={TARGET_WIDTH}:{bot_h},setsar=1[v_bot];"
                f"[v_top][v_bot]vstack=inputs=2,fps=30,format=yuv420p[v_framed]"
            )

        if campaign.framing_mode == FramingMode.PODCAST_SPLIT:
            detected = self._get_smart_framing_plan(job)
            split_plan = SmartFramingPlan(
                layout="two_person_split",
                left_center_x=detected.left_center_x,
                right_center_x=detected.right_center_x,
            )
            return build_podcast_smart_filtergraph(split_plan)

        if campaign.framing_mode == FramingMode.PODCAST_SMART:
            plan = self._get_smart_framing_plan(job)
            return build_podcast_smart_filtergraph(plan)

        # Default: podcast_center
        return (
            f"[0:v]setpts=PTS-STARTPTS,"
            f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=increase,"
            f"crop={TARGET_WIDTH}:{TARGET_HEIGHT},setsar=1,fps=30,format=yuv420p[v_framed]"
        )

    def _build_opening_variation_chain(self, variation: str, hook_dur: float) -> str:
        """Apply distinct visual motion/framing in the first hook_dur seconds of [v_framed] -> [v_var]."""
        if variation == "zoom_punch":
            hook_fx = f"scale=1210:2150,crop={TARGET_WIDTH}:{TARGET_HEIGHT}:65:115,setsar=1"
        elif variation == "cut_in":
            hook_fx = f"scale=1166:2074,crop={TARGET_WIDTH}:{TARGET_HEIGHT}:70:50,setsar=1"
        elif variation == "subtle_push":
            hook_fx = f"scale=1144:2034,crop={TARGET_WIDTH}:{TARGET_HEIGHT}:32:57,setsar=1"
        elif variation == "pan_drift":
            hook_fx = (
                f"scale=1188:2112,"
                f"crop={TARGET_WIDTH}:{TARGET_HEIGHT}:'min(108,t*36)':96,setsar=1"
            )
        else:  # static_bold
            hook_fx = "eq=contrast=1.08:saturation=1.14:brightness=0.02,setsar=1"

        return (
            f"[v_framed]split=2[v_hsrc][v_bsrc];"
            f"[v_hsrc]trim=0:{hook_dur:.3f},setpts=PTS-STARTPTS,{hook_fx}[v_hook];"
            f"[v_bsrc]trim={hook_dur:.3f},setpts=PTS-STARTPTS[v_body];"
            f"[v_hook][v_body]concat=n=2:v=1:a=0[v_var]"
        )

    def _build_ffmpeg_cmd(
        self,
        job: RenderJob,
        banner_png: Path,
        *,
        use_vaapi: bool,
    ) -> list[str]:
        res: ResourceConfig = job.campaign.resources
        clip_dur = round(job.clip.end_sec - job.clip.start_sec, 3)
        hook_dur = min(job.campaign.hook_duration_sec, max(1.0, clip_dur - 0.5))

        sfx_path = _resolve_sfx_path(job.campaign.sfx_dir, job.variant.opening_sfx)
        wm_cfg = job.campaign.watermark
        wm_path = Path(wm_cfg.path) if (wm_cfg and Path(wm_cfg.path).exists()) else None
        bgm_cfg = job.campaign.bgm
        bgm_path = Path(bgm_cfg.path) if (bgm_cfg and Path(bgm_cfg.path).exists()) else None

        cmd: list[str] = []
        if res.use_nice and shutil.which("nice"):
            cmd.extend(["nice", "-n", str(res.nice_level)])

        cmd.extend(["ffmpeg", "-y", "-v", "error"])
        if use_vaapi:
            cmd.extend(["-vaapi_device", res.vaapi_device])

        # Input 0: source video slice
        cmd.extend(
            [
                "-ss",
                f"{job.clip.start_sec:.3f}",
                "-t",
                f"{clip_dur:.3f}",
                "-i",
                str(job.source_video),
            ]
        )
        # Input 1: Pillow hook banner PNG
        cmd.extend(["-loop", "1", "-t", f"{clip_dur:.3f}", "-i", str(banner_png)])

        next_idx = 2
        sfx_idx: int | None = None
        wm_idx: int | None = None
        bgm_idx: int | None = None

        if sfx_path is not None:
            cmd.extend(["-i", str(sfx_path)])
            sfx_idx = next_idx
            next_idx += 1

        if wm_path is not None:
            cmd.extend(["-i", str(wm_path)])
            wm_idx = next_idx
            next_idx += 1

        if bgm_path is not None:
            cmd.extend(["-stream_loop", "-1", "-t", f"{clip_dur:.3f}", "-i", str(bgm_path)])
            bgm_idx = next_idx
            next_idx += 1

        # Build filter_complex
        filters: list[str] = [
            self._build_base_framing_chain(job),
            self._build_opening_variation_chain(job.variant.visual_variation, hook_dur),
            # Overlay Pillow hook banner during the first hook_dur seconds
            f"[v_var][1:v]overlay=(W-w)/2:145:enable='between(t,0,{hook_dur:.3f})'[v_hooked]",
        ]

        current_v = "v_hooked"
        if wm_idx is not None and wm_cfg is not None:
            pos = _watermark_overlay_expr(wm_cfg)
            filters.append(
                f"[{wm_idx}:v]scale={wm_cfg.scale_width}:-1,format=rgba,"
                f"colorchannelmixer=aa={wm_cfg.opacity:.2f}[wm_scaled]"
            )
            filters.append(f"[{current_v}][wm_scaled]overlay={pos}[v_wm]")
            current_v = "v_wm"

        # Burn .ass word-pop captions
        escaped_ass = _escape_ffmpeg_filter_path(job.subtitle_path)
        filters.append(f"[{current_v}]ass='{escaped_ass}'[v_subbed]")
        current_v = "v_subbed"

        if use_vaapi:
            filters.append(f"[{current_v}]format=nv12,hwupload[v_out]")
        else:
            filters.append(f"[{current_v}]format=yuv420p[v_out]")

        # Audio chain: speech + optional opening SFX + optional ducked BGM
        if _has_audio_stream(job.source_video):
            filters.append("[0:a]asetpts=PTS-STARTPTS,aresample=48000,aformat=channel_layouts=stereo[a_speech]")
        else:
            filters.append(
                f"anullsrc=r=48000:cl=stereo,atrim=duration={clip_dur:.3f},asetpts=PTS-STARTPTS[a_speech]"
            )
        main_audio = "a_speech"

        if sfx_idx is not None:
            filters.append(
                f"[{sfx_idx}:a]aresample=48000,aformat=channel_layouts=stereo,volume=-4dB[a_sfx]"
            )
            filters.append(
                f"[{main_audio}][a_sfx]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[a_with_sfx]"
            )
            main_audio = "a_with_sfx"

        if bgm_idx is not None and bgm_cfg is not None:
            filters.append(
                f"[{bgm_idx}:a]aresample=48000,aformat=channel_layouts=stereo,"
                f"volume={bgm_cfg.base_volume_db:.1f}dB[a_bgm_raw]"
            )
            filters.append(f"[{main_audio}]asplit=2[a_main_mix][a_main_sc]")
            filters.append(
                "[a_bgm_raw][a_main_sc]sidechaincompress=threshold=0.02:ratio=6:attack=20:release=250[a_bgm_ducked]"
            )
            filters.append(
                "[a_main_mix][a_bgm_ducked]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[a_out]"
            )
        else:
            filters.append(f"[{main_audio}]anull[a_out]")

        cmd.extend(["-filter_complex", ";".join(filters)])
        cmd.extend(["-map", "[v_out]", "-map", "[a_out]"])

        if use_vaapi:
            cmd.extend(["-c:v", "h264_vaapi", "-qp", "23"])
        else:
            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    res.x264_preset,
                    "-crf",
                    str(res.x264_crf),
                    "-pix_fmt",
                    "yuv420p",
                    "-threads",
                    str(max(1, min(4, res.local_cpu_slots * 2))),
                ]
            )

        cmd.extend(
            [
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                "-shortest",
                str(job.output_path),
            ]
        )
        return cmd

    def render_variant(self, job: RenderJob) -> RenderResult:
        job.output_path.parent.mkdir(parents=True, exist_ok=True)
        job.work_dir.mkdir(parents=True, exist_ok=True)

        banner_png = job.work_dir / f"{job.video_id}_banner.png"
        generate_hook_banner_png(
            output_path=banner_png,
            hook_style=job.variant.hook_style,
            banner_text=job.variant.hook_banner_text,
        )

        res = job.campaign.resources
        try_vaapi = res.prefer_vaapi and _vaapi_available(res.vaapi_device)
        encoder_used = "h264_vaapi" if try_vaapi else "libx264"

        t0 = time.perf_counter()
        try:
            proc = None
            if try_vaapi:
                proc = subprocess.run(
                    self._build_ffmpeg_cmd(job, banner_png, use_vaapi=True),
                    capture_output=True,
                    text=True,
                )
                if proc.returncode != 0:
                    # Clean fallback to libx264 (discard any partial VAAPI output)
                    encoder_used = "libx264"
                    job.output_path.unlink(missing_ok=True)
                    proc = None
            if proc is None:
                proc = subprocess.run(
                    self._build_ffmpeg_cmd(job, banner_png, use_vaapi=False),
                    capture_output=True,
                    text=True,
                )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"FFmpeg render failed for {job.video_id} ({encoder_used}): "
                    f"{proc.stderr.strip()[-2000:]}"
                )
        except BaseException:
            job.output_path.unlink(missing_ok=True)  # never leave truncated .mp4 behind
            raise
        finally:
            banner_png.unlink(missing_ok=True)

        elapsed = round(time.perf_counter() - t0, 3)
        file_size = job.output_path.stat().st_size if job.output_path.exists() else 0

        return RenderResult(
            video_id=job.video_id,
            output_path=job.output_path,
            subtitle_path=job.subtitle_path,
            encoder_used=encoder_used,
            render_duration_sec=elapsed,
            file_size_bytes=file_size,
        )
