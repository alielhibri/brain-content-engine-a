"""Engine A (clipping format) baseline reader and numeric upgrade target generator.

Kept strictly separate from universal measurement modules so `src/analysis/`
remains format-agnostic for future channels (2D-in-3D storytelling, physics sims).
"""

from __future__ import annotations

from typing import Any

from src.config import CampaignConfig, Platform
from src.subtitles import PLATFORM_SAFE_MARGINS


def read_engine_a_baseline() -> dict[str, Any]:
    """Read current Engine A numeric defaults directly from repo config/constants."""
    cfg = CampaignConfig(campaign_name="baseline_probe")
    yt_margins = PLATFORM_SAFE_MARGINS[Platform.YOUTUBE_SHORTS]
    # In 1080x1920 PlayRes with Alignment=2 (bottom center), bottom of text sits at 1920 - MarginV
    cap_y_bottom_pct = round((1920.0 - yt_margins["margin_v"]) / 1920.0, 3)
    cap_y_top_pct = round((1920.0 - yt_margins["margin_v"] - 90.0) / 1920.0, 3)
    # Hook banner in FFmpegRenderer: overlay=(W-w)/2:145 with height=260 on 1920px canvas
    banner_y_min = round(145.0 / 1920.0, 3)
    banner_y_max = round((145.0 + 260.0) / 1920.0, 3)

    return {
        "min_clip_duration_sec": cfg.min_clip_duration_sec,
        "max_clip_duration_sec": cfg.max_clip_duration_sec,
        "hook_duration_sec": cfg.hook_duration_sec,
        "top_hook_banner_y_min_pct": banner_y_min,
        "top_hook_banner_y_max_pct": banner_y_max,
        "caption_margin_v_px_yt": yt_margins["margin_v"],
        "caption_margin_l_px_yt": yt_margins["margin_l"],
        "caption_margin_r_px_yt": yt_margins["margin_r"],
        "caption_y_min_pct_yt": cap_y_top_pct,
        "caption_y_max_pct_yt": cap_y_bottom_pct,
        "caption_max_words_per_chunk": 3,
        "caption_font_size_px": 74,
        "camera_tracking_mode": "hard_cut_piecewise_crop_only",
        "camera_min_hold_sec": 1.5,
        "camera_deadband_norm": 0.08,
        "camera_smooth_easing": False,
        "hud_chat_masking": False,
        "audio_loudness_normalization": False,
        "qa_min_integrated_lufs": -42.0,
        "qa_max_silence_gap_sec": 2.0,
        "output_fps": 30,
        "output_resolution": "1080x1920",
    }


def _fmt_med(summary: dict[str, Any] | None, unit: str = "", mult: float = 1.0, decimals: int = 2) -> str:
    if not summary or summary.get("median") is None:
        return "n/a"
    val = float(summary["median"]) * mult
    iqr = summary.get("iqr")
    n = summary.get("n", 0)
    if iqr is not None:
        return f"{val:.{decimals}f}{unit} (IQR {float(iqr)*mult:.{decimals}f}, n={n})"
    return f"{val:.{decimals}f}{unit} (n={n})"


def build_engine_a_upgrade_targets(
    verified_quantitative: dict[str, Any],
    visual_inspection: dict[str, Any],
) -> list[dict[str, Any]]:
    """Map current Engine A defaults against measured channel targets."""
    base = read_engine_a_baseline()
    cohorts = verified_quantitative.get("cohorts") or {}
    pop = cohorts.get("popular") or verified_quantitative.get("overall") or {}
    rec = cohorts.get("recent") or {}
    overall = verified_quantitative.get("overall") or {}

    targets: list[dict[str, Any]] = []

    def _add(
        dimension: str,
        current: str,
        pop_key: str,
        rec_key: str,
        *,
        unit: str = "",
        mult: float = 1.0,
        decimals: int = 2,
        priority: str,
        code_change: str,
        custom_gap: str = "",
    ) -> None:
        p_sum = pop.get(pop_key)
        r_sum = rec.get(rec_key)
        p_txt = _fmt_med(p_sum, unit=unit, mult=mult, decimals=decimals)
        r_txt = _fmt_med(r_sum, unit=unit, mult=mult, decimals=decimals)
        gap = custom_gap
        if not gap and p_sum and p_sum.get("median") is not None:
            gap = f"Target median {_fmt_med(p_sum, unit=unit, mult=mult, decimals=decimals)} vs current {current}"
        elif not gap:
            gap = "Awaiting channel sample data."
        targets.append(
            {
                "dimension": dimension,
                "engine_a_current": current,
                "channel_target_popular": p_txt,
                "channel_target_recent": r_txt,
                "delta_and_gap": gap,
                "priority": priority,
                "concrete_code_change": code_change,
            }
        )

    pop_dur = pop.get("duration_sec") or {}
    if (
        pop_dur.get("min") is not None
        and pop_dur.get("max") is not None
        and pop_dur.get("median") is not None
        and float(pop_dur["median"]) < base["min_clip_duration_sec"]
    ):
        dur_change = (
            f"Lower min_clip_duration_sec to {max(8.0, float(pop_dur['min'])):.1f}s and "
            f"max_clip_duration_sec to {float(pop_dur['max']):.1f}s in clipping campaigns/*.json "
            f"and src/config.py (popular median {float(pop_dur['median']):.1f}s < current "
            f"{base['min_clip_duration_sec']:.0f}s min)."
        )
    else:
        dur_change = (
            "Align min_clip_duration_sec and max_clip_duration_sec in clipping campaigns/*.json "
            "and src/config.py to channel popular duration IQR."
        )
    _add(
        "Clip Duration",
        f"{base['min_clip_duration_sec']:.0f}-{base['max_clip_duration_sec']:.0f}s",
        "duration_sec",
        "duration_sec",
        unit="s",
        decimals=1,
        priority="P0",
        code_change=dur_change,
    )

    pop_fps = pop.get("native_fps") or {}
    if pop_fps.get("median") is not None and float(pop_fps["median"]) > base["output_fps"] + 5:
        target_fps = int(round(float(pop_fps["median"])))
        fps_change = (
            f"Parameterize fps={base['output_fps']} -> target_fps={target_fps} in "
            f"src/renderers/ffmpeg_renderer.py and CampaignConfig (channel popular median {target_fps} fps)."
        )
    else:
        fps_change = (
            "Parameterize output target_fps in src/renderers/ffmpeg_renderer.py and "
            "CampaignConfig to match channel native FPS."
        )
    _add(
        "Output Frame Rate (FPS)",
        f"{base['output_fps']} fps hardcoded in ffmpeg_renderer.py",
        "native_fps",
        "native_fps",
        unit=" fps",
        decimals=0,
        priority="P0",
        code_change=fps_change,
    )

    pop_o3 = pop.get("opening_3s_wps") or {}
    if pop_o3.get("median") is not None:
        o3_change = (
            f"Require time_to_first_word_sec <= 0.15s, dead_tail_sec <= 0.10s, and rank "
            f"candidates by opening_3s_wps >= {float(pop_o3['median']):.2f} in src/ideate.py."
        )
    else:
        o3_change = (
            "Require time_to_first_word_sec <= 0.15s, dead_tail_sec <= 0.10s, and rank "
            "candidates by opening_3s_wps in src/ideate.py."
        )
    _add(
        "Opening 3s Hook Density & Lead-In",
        "Unconstrained (follows raw transcript clip start)",
        "opening_3s_wps",
        "opening_3s_wps",
        unit=" WPS",
        decimals=2,
        priority="P1",
        code_change=o3_change,
    )
    _add(
        "Cut Cadence (cuts/min)",
        "~source cuts + hard piecewise crop (min_hold=1.5s)",
        "cuts_per_minute",
        "cuts_per_minute",
        unit=" cpm",
        decimals=1,
        priority="P1",
        code_change="Tune stabilize_camera_timeline min_hold_sec and shot-selection density in src/renderers/ffmpeg_renderer.py.",
    )
    _add(
        "Smooth Pan / Camera Tracking Share",
        f"{base['camera_tracking_mode']} (easing=False)",
        "motion_share_smooth_pan_track",
        "motion_share_smooth_pan_track",
        unit="%",
        mult=100.0,
        decimals=1,
        priority="P1",
        code_change="Replace step-function if(lt(t,T),x0,x1) crop with eased linear/smoothstep crop expression when subject drifts.",
    )
    cap_spec = visual_inspection.get("caption_visual_spec") or {}
    overlay_spec = visual_inspection.get("overlay_visual_spec") or {}
    cap_pop = pop.get("caption_y_center_pct")
    cap_curr = f"{base['caption_y_min_pct_yt']*100:.1f}-{base['caption_y_max_pct_yt']*100:.1f}% (MarginV={base['caption_margin_v_px_yt']}px)"
    if cap_pop and cap_pop.get("median") is not None:
        _add(
            "Caption Vertical Band (y center)",
            cap_curr,
            "caption_y_center_pct",
            "caption_y_center_pct",
            unit="%",
            mult=100.0,
            decimals=1,
            priority="P1",
            code_change="Calibrate PLATFORM_SAFE_MARGINS[YOUTUBE_SHORTS]['margin_v'] and alignment in src/subtitles.py.",
        )
    elif cap_spec.get("observed_y_band_estimate_pct"):
        vis_band = str(cap_spec["observed_y_band_estimate_pct"])
        n_vis = len(visual_inspection.get("inspected_videos") or [])
        vis_tag = f"visual, {n_vis} frames; MP4 automated pending" if n_vis > 0 else "visual; MP4 automated pending"
        targets.append(
            {
                "dimension": "Caption Vertical Band (y center)",
                "engine_a_current": cap_curr,
                "channel_target_popular": f"{vis_band} ({vis_tag})",
                "channel_target_recent": f"{vis_band} ({vis_tag})",
                "delta_and_gap": str(
                    cap_spec.get("delta_note")
                    or "Visual inspection indicates caption vertical band differs from Engine A lower-third."
                ),
                "priority": "P1",
                "concrete_code_change": str(
                    cap_spec.get("band_code_change")
                    or "Calibrate PLATFORM_SAFE_MARGINS[YOUTUBE_SHORTS]['margin_v'] and alignment in src/subtitles.py."
                ),
            }
        )
    else:
        _add(
            "Caption Vertical Band (y center)",
            cap_curr,
            "caption_y_center_pct",
            "caption_y_center_pct",
            unit="%",
            mult=100.0,
            decimals=1,
            priority="P1",
            code_change="Calibrate PLATFORM_SAFE_MARGINS[YOUTUBE_SHORTS]['margin_v'] and alignment in src/subtitles.py.",
        )

    tb_pop = pop.get("top_banner_coverage_ratio")
    tb_curr = f"y={base['top_hook_banner_y_min_pct']*100:.1f}-{base['top_hook_banner_y_max_pct']*100:.1f}%, {base['hook_duration_sec']:.1f}s fixed"
    if tb_pop and tb_pop.get("median") is not None:
        _add(
            "Top Hook Banner Coverage",
            tb_curr,
            "top_banner_coverage_ratio",
            "top_banner_coverage_ratio",
            unit="%",
            mult=100.0,
            decimals=1,
            priority="P1",
            code_change="Make hook banner duration, y-position, and optional disable configurable in CampaignConfig + FFmpegRenderer.",
        )
    elif overlay_spec.get("top_hook_banner_card"):
        tb_obs = str(overlay_spec["top_hook_banner_card"])
        targets.append(
            {
                "dimension": "Top Hook Banner Coverage",
                "engine_a_current": tb_curr,
                "channel_target_popular": f"{tb_obs} (visual; MP4 automated pending)",
                "channel_target_recent": f"{tb_obs} (visual; MP4 automated pending)",
                "delta_and_gap": f"Engine A forces a top hook card for {base['hook_duration_sec']:.1f}s; visual inspection observed: {tb_obs}.",
                "priority": "P1",
                "concrete_code_change": "Add enable_top_hook_banner: bool = False option for clipping campaigns in CampaignConfig + FFmpegRenderer.",
            }
        )
    else:
        _add(
            "Top Hook Banner Coverage",
            tb_curr,
            "top_banner_coverage_ratio",
            "top_banner_coverage_ratio",
            unit="%",
            mult=100.0,
            decimals=1,
            priority="P1",
            code_change="Make hook banner duration, y-position, and optional disable configurable in CampaignConfig + FFmpegRenderer.",
        )

    _add(
        "Speech Pacing (WPM)",
        "Unconstrained (follows raw source clip)",
        "words_per_minute",
        "words_per_minute",
        unit=" WPM",
        decimals=1,
        priority="P2",
        code_change="Score/rank candidate clips by opening_3s_wps and active_speaking_wps in src/ideate.py prompt criteria.",
    )
    _add(
        "Max Silence Gap",
        f"QA limit {base['qa_max_silence_gap_sec']:.1f}s, no auto-trim",
        "audio_silence_max_sec",
        "audio_silence_max_sec",
        unit="s",
        decimals=2,
        priority="P1",
        code_change="Tighten QA max_silence_gap_sec in src/qa.py and add dead-air jump-cut trimming prior to FFmpeg render.",
    )
    _add(
        "Integrated Loudness (LUFS)",
        f"Unnormalized pass-through (QA min {base['qa_min_integrated_lufs']:.1f} LUFS)",
        "integrated_lufs",
        "integrated_lufs",
        unit=" LUFS",
        decimals=1,
        priority="P0",
        code_change="Add FFmpeg loudnorm=I=-14:TP=-1.0:LRA=7 (or channel median LUFS) in src/renderers/ffmpeg_renderer.py audio chain.",
    )
    _add(
        "True Peak (dBFS)",
        "No limiter/true-peak cap",
        "true_peak_dbfs",
        "true_peak_dbfs",
        unit=" dBFS",
        decimals=1,
        priority="P1",
        code_change="Pair loudnorm with TP cap and verify true_peak_dbfs <= -0.5 in src/qa.py.",
    )
    _add(
        "Primary Face Eye-Line (y%)",
        "No vertical crop offset (y=0 full height)",
        "primary_face_eye_y_median",
        "primary_face_eye_y_median",
        unit="%",
        mult=100.0,
        decimals=1,
        priority="P2",
        code_change="Add vertical eye-line framing target in build_podcast_smart_filtergraph / streamer_split.",
    )

    hud_freq = overall.get("hud_zone_frequency") or {}
    active_hud = [k for k, v in sorted(hud_freq.items(), key=lambda kv: kv[1], reverse=True) if v >= 0.25]
    twitch_obs = str(overlay_spec.get("twitch_chat_visible") or "")
    if active_hud:
        hud_target = ", ".join(active_hud)
        hud_gap = f"Active zones detected in >=25% of sample: {hud_freq}"
    elif twitch_obs:
        hud_target = f"{twitch_obs} (visual; MP4 automated pending)"
        hud_gap = f"Visual inspection noted corner overlay ({twitch_obs}); automated corner frequency awaits full MP4 run."
    else:
        hud_target = "none >=25% frequency"
        hud_gap = "No HUD zones measured."
    targets.append(
        {
            "dimension": "HUD / Chat Zone Masking",
            "engine_a_current": "No HUD/chat masking (full source corner pass-through)",
            "channel_target_popular": hud_target,
            "channel_target_recent": hud_target,
            "delta_and_gap": hud_gap,
            "priority": "P2",
            "concrete_code_change": "Add optional corner crop/mask box in CampaignConfig to exclude scrolling chat/HUD overlays.",
        }
    )
    if cap_spec:
        targets.append(
            {
                "dimension": "Caption Typography & Chunking (Visual)",
                "engine_a_current": f"DejaVu Sans {base['caption_font_size_px']}px, 2-3 words uppercase, gold active highlight",
                "channel_target_popular": str(cap_spec.get("summary") or "see visual_inspection"),
                "channel_target_recent": str(cap_spec.get("summary") or "see visual_inspection"),
                "delta_and_gap": str(cap_spec.get("delta_note") or "Cross-verified from representative frames."),
                "priority": "P1",
                "concrete_code_change": str(
                    cap_spec.get("recommended_code_change")
                    or "Update chunk_words max_words, primary color, outline, and vertical alignment preset in src/subtitles.py to match visual_inspection.caption_visual_spec."
                ),
            }
        )
    return targets
