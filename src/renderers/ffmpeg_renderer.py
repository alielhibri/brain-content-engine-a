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
from typing import Literal


@dataclass(frozen=True)
class SmartFramingPlan:
    """Result of lightweight CPU face-aware analysis for podcast_smart mode."""

    layout: Literal[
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


def analyze_clip_smart_framing(
    video_path: Path,
    *,
    start_sec: float,
    end_sec: float,
    sample_interval_sec: float = 0.5,
    max_samples: int = 24,
) -> SmartFramingPlan:
    """Sample frames every ~0.5s across [start_sec, end_sec] using lightweight CPU Haar face detection.

    Gracefully falls back to 'fallback_center' if OpenCV or the cascade file is unavailable.
    """
    try:
        import cv2
    except ImportError:
        return SmartFramingPlan(layout="fallback_center")

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not cascade_path.exists():
        return SmartFramingPlan(layout="fallback_center")

    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        return SmartFramingPlan(layout="fallback_center")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return SmartFramingPlan(layout="fallback_center")

    clip_dur = max(0.5, end_sec - start_sec)
    raw_steps = max(1, int(clip_dur / max(0.2, sample_interval_sec)))
    num_samples = min(max_samples, raw_steps)
    sample_times = [
        start_sec + (i + 0.5) * (clip_dur / num_samples)
        for i in range(num_samples)
    ]

    two_face_lefts: list[float] = []
    two_face_rights: list[float] = []
    single_centers: list[float] = []
    valid_frames = 0

    try:
        for ts in sample_times:
            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            valid_frames += 1

            h, w = frame.shape[:2]
            if w <= 0 or h <= 0:
                continue

            # Downscale to 640px wide for fast CPU detection on Intel i7-7600U
            scale = min(1.0, 640.0 / float(w))
            if scale < 1.0:
                small = cv2.resize(frame, (int(w * scale), int(h * scale)))
            else:
                small = frame
            sw = float(small.shape[1])
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(28, 28),
            )
            if len(faces) == 0:
                continue

            # Sort detected faces by area (largest first) and compute normalized center X
            ranked = sorted(faces, key=lambda b: int(b[2]) * int(b[3]), reverse=True)
            # Check if we have two well-separated faces (left & right speakers)
            found_pair = False
            if len(ranked) >= 2:
                f0 = ranked[0]
                cx0 = (float(f0[0]) + float(f0[2]) / 2.0) / sw
                for f1 in ranked[1:]:
                    cx1 = (float(f1[0]) + float(f1[2]) / 2.0) / sw
                    if abs(cx0 - cx1) >= 0.20:
                        left_x, right_x = sorted((cx0, cx1))
                        two_face_lefts.append(left_x)
                        two_face_rights.append(right_x)
                        found_pair = True
                        break
            if not found_pair:
                f0 = ranked[0]
                cx0 = (float(f0[0]) + float(f0[2]) / 2.0) / sw
                single_centers.append(cx0)
    finally:
        cap.release()

    if valid_frames == 0:
        return SmartFramingPlan(layout="fallback_center")

    two_ratio = len(two_face_lefts) / float(valid_frames)
    any_ratio = (len(two_face_lefts) + len(single_centers)) / float(valid_frames)

    if two_ratio >= 0.25 and two_face_lefts and two_face_rights:
        med_left = max(0.15, min(0.45, float(statistics.median(two_face_lefts))))
        med_right = max(0.55, min(0.85, float(statistics.median(two_face_rights))))
        return SmartFramingPlan(
            layout="two_person_split",
            left_center_x=round(med_left, 4),
            right_center_x=round(med_right, 4),
            sampled_frames=valid_frames,
            two_face_ratio=round(two_ratio, 3),
            single_face_ratio=round(len(single_centers) / float(valid_frames), 3),
        )

    if any_ratio >= 0.25:
        all_cx = single_centers + two_face_lefts
        med_cx = max(0.0, min(1.0, float(statistics.median(all_cx))))
        return SmartFramingPlan(
            layout="single_face_center",
            single_center_x=round(med_cx, 4),
            sampled_frames=valid_frames,
            two_face_ratio=round(two_ratio, 3),
            single_face_ratio=round(len(single_centers) / float(valid_frames), 3),
        )

    return SmartFramingPlan(
        layout="zero_face_blur_letterbox",
        sampled_frames=valid_frames,
        two_face_ratio=round(two_ratio, 3),
        single_face_ratio=round(len(single_centers) / float(valid_frames), 3),
    )


def build_podcast_smart_filtergraph(plan: SmartFramingPlan) -> str:
    """Build the 1080x1920 [v_framed] FFmpeg filter chain for a SmartFramingPlan."""
    if plan.layout == "two_person_split":
        half_h = TARGET_HEIGHT // 2  # 960 (even for yuv420p)
        lx = plan.left_center_x
        rx = plan.right_center_x
        # Crop each speaker around their smoothed horizontal center into 1080x960,
        # stack top/bottom, and draw a crisp 2px horizontal divider at y=959.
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
