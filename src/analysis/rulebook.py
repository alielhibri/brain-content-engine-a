"""Rulebook aggregator, cohort comparator, REPORT.md and CONTEXT.md generator."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.analysis.engine_a_baseline import build_engine_a_upgrade_targets, read_engine_a_baseline
from src.analysis.models import (
    DatasetManifest,
    NumericSummary,
    VideoAnalysisRecord,
    VisualInspectionNotes,
)

# Numeric metric extractors: (key, getter_fn)
# Vision pixel extractors return None when total_frames_processed == 0.
# Audio waveform extractors return None when has_audio is False.
_METRIC_EXTRACTORS: list[tuple[str, Any]] = [
    ("duration_sec", lambda r: (r.vision.duration_sec or r.manifest.duration_sec) if (r.vision.duration_sec or r.manifest.duration_sec) > 0 else None),
    ("view_count", lambda r: float(r.manifest.view_count) if r.manifest.view_count is not None else None),
    ("like_count", lambda r: float(r.manifest.like_count) if r.manifest.like_count is not None else None),
    ("comment_count", lambda r: float(r.manifest.comment_count) if r.manifest.comment_count is not None else None),
    (
        "like_to_view_ratio",
        lambda r: (float(r.manifest.like_count) / float(r.manifest.view_count))
        if (r.manifest.like_count is not None and r.manifest.view_count is not None and r.manifest.view_count > 0)
        else None,
    ),
    ("native_fps", lambda r: (r.vision.native_fps or r.manifest.native_fps) if (r.vision.native_fps or r.manifest.native_fps) > 0 else None),
    ("cuts_per_minute", lambda r: r.vision.cuts_per_minute if r.vision.total_frames_processed > 0 else None),
    ("cut_count", lambda r: float(r.vision.cut_count) if r.vision.total_frames_processed > 0 else None),
    ("shot_duration_median_sec", lambda r: r.vision.shot_duration_median_sec if r.vision.total_frames_processed > 0 else None),
    ("time_to_first_cut_sec", lambda r: r.vision.time_to_first_cut_sec if r.vision.total_frames_processed > 0 else None),
    ("whip_or_gradual_transition_count", lambda r: float(r.vision.whip_or_gradual_transition_count) if r.vision.total_frames_processed > 0 else None),
    ("motion_share_static", lambda r: r.vision.motion_time_share.get("static", 0.0) if r.vision.total_frames_processed > 0 else None),
    ("motion_share_smooth_pan_track", lambda r: r.vision.motion_time_share.get("smooth_pan_track", 0.0) if r.vision.total_frames_processed > 0 else None),
    ("motion_share_zoom_punch", lambda r: r.vision.motion_time_share.get("zoom_punch", 0.0) if r.vision.total_frames_processed > 0 else None),
    ("motion_share_gradual_zoom", lambda r: r.vision.motion_time_share.get("gradual_zoom", 0.0) if r.vision.total_frames_processed > 0 else None),
    ("motion_share_hard_cut_switch", lambda r: r.vision.motion_time_share.get("hard_cut_switch", 0.0) if r.vision.total_frames_processed > 0 else None),
    ("median_pan_speed_px_per_sec", lambda r: r.vision.median_pan_speed_px_per_sec if r.vision.total_frames_processed > 0 else None),
    ("median_pan_speed_pct_per_sec", lambda r: r.vision.median_pan_speed_pct_per_sec if r.vision.total_frames_processed > 0 else None),
    ("max_zoom_ratio", lambda r: r.vision.max_zoom_ratio if r.vision.total_frames_processed > 0 else None),
    ("zoom_punch_count", lambda r: float(r.vision.zoom_punch_count) if r.vision.total_frames_processed > 0 else None),
    ("gradual_zoom_count", lambda r: float(r.vision.gradual_zoom_count) if r.vision.total_frames_processed > 0 else None),
    ("smooth_pan_count", lambda r: float(r.vision.smooth_pan_count) if r.vision.total_frames_processed > 0 else None),
    ("mean_acceleration_smoothness", lambda r: r.vision.mean_acceleration_smoothness if r.vision.total_frames_processed > 0 else None),
    ("face_zero_ratio", lambda r: r.vision.face_count_distribution.get("0", 0.0) if r.vision.total_frames_processed > 0 else None),
    ("face_one_ratio", lambda r: r.vision.face_count_distribution.get("1", 0.0) if r.vision.total_frames_processed > 0 else None),
    ("face_two_plus_ratio", lambda r: r.vision.face_count_distribution.get("2+", 0.0) if r.vision.total_frames_processed > 0 else None),
    ("primary_face_cx_mean", lambda r: r.vision.primary_face_cx_mean if r.vision.total_frames_processed > 0 else None),
    ("primary_face_cy_mean", lambda r: r.vision.primary_face_cy_mean if r.vision.total_frames_processed > 0 else None),
    ("primary_face_eye_y_median", lambda r: r.vision.primary_face_eye_y_median if r.vision.total_frames_processed > 0 else None),
    ("primary_face_head_top_y_median", lambda r: r.vision.primary_face_head_top_y_median if r.vision.total_frames_processed > 0 else None),
    ("primary_face_occupancy_median", lambda r: r.vision.primary_face_occupancy_median if r.vision.total_frames_processed > 0 else None),
    ("split_screen_ratio", lambda r: r.vision.split_screen_ratio if r.vision.total_frames_processed > 0 else None),
    ("caption_y_min_pct", lambda r: r.vision.caption_y_min_pct if r.vision.total_frames_processed > 0 else None),
    ("caption_y_max_pct", lambda r: r.vision.caption_y_max_pct if r.vision.total_frames_processed > 0 else None),
    ("caption_y_center_pct", lambda r: r.vision.caption_y_center_pct if r.vision.total_frames_processed > 0 else None),
    ("caption_presence_ratio", lambda r: r.vision.caption_presence_ratio if r.vision.total_frames_processed > 0 else None),
    ("caption_change_hz", lambda r: r.vision.caption_change_hz if r.vision.total_frames_processed > 0 else None),
    ("top_banner_duration_sec", lambda r: r.vision.top_banner_duration_sec if r.vision.total_frames_processed > 0 else None),
    ("top_banner_coverage_ratio", lambda r: r.vision.top_banner_coverage_ratio if r.vision.total_frames_processed > 0 else None),
    ("brightness_median", lambda r: r.vision.brightness_median if r.vision.total_frames_processed > 0 else None),
    ("contrast_std_median", lambda r: r.vision.contrast_std_median if r.vision.total_frames_processed > 0 else None),
    ("saturation_median", lambda r: r.vision.saturation_median if r.vision.total_frames_processed > 0 else None),
    ("color_temp_warmth_median", lambda r: r.vision.color_temp_warmth_median if r.vision.total_frames_processed > 0 else None),
    ("dynamic_range_p98_p02_median", lambda r: r.vision.dynamic_range_p98_p02_median if r.vision.total_frames_processed > 0 else None),
    ("fg_bg_contrast_median", lambda r: r.vision.fg_bg_contrast_median if r.vision.total_frames_processed > 0 else None),
    ("words_per_second", lambda r: r.audio.words_per_second if r.audio.word_count > 0 else None),
    ("words_per_minute", lambda r: r.audio.words_per_minute if r.audio.word_count > 0 else None),
    ("active_speaking_wps", lambda r: r.audio.active_speaking_wps if r.audio.word_count > 0 else None),
    ("opening_3s_word_count", lambda r: float(r.audio.opening_3s_word_count) if r.audio.word_count > 0 else None),
    ("opening_3s_wps", lambda r: r.audio.opening_3s_wps if r.audio.word_count > 0 else None),
    ("time_to_first_word_sec", lambda r: r.audio.time_to_first_word_sec if r.audio.word_count > 0 else None),
    ("dead_tail_sec", lambda r: r.audio.dead_tail_sec if r.audio.word_count > 0 else None),
    ("sentence_length_median_words", lambda r: r.audio.sentence_length_median_words if r.audio.word_count > 0 else None),
    ("audio_silence_count", lambda r: float(r.audio.audio_silence_count) if r.audio.has_audio else None),
    ("audio_silence_median_sec", lambda r: r.audio.audio_silence_median_sec if r.audio.has_audio else None),
    ("audio_silence_max_sec", lambda r: r.audio.audio_silence_max_sec if r.audio.has_audio else None),
    ("audio_dead_tail_sec", lambda r: r.audio.audio_dead_tail_sec if r.audio.has_audio else None),
    ("speech_pause_max_sec", lambda r: r.audio.speech_pause_max_sec if r.audio.word_count > 0 else None),
    ("integrated_lufs", lambda r: r.audio.integrated_lufs if r.audio.has_audio else None),
    ("true_peak_dbfs", lambda r: r.audio.true_peak_dbfs if r.audio.has_audio else None),
    ("loudness_range_lu", lambda r: r.audio.loudness_range_lu if r.audio.has_audio else None),
    ("speech_to_bg_ratio_db", lambda r: r.audio.speech_to_bg_ratio_db if r.audio.has_audio else None),
    ("bgm_presence_ratio", lambda r: r.audio.bgm_presence_ratio if r.audio.has_audio else None),
    ("time_to_first_escalation_sec", lambda r: r.audio.time_to_first_escalation_sec if r.audio.has_audio else None),
    ("ending_energy_delta_db", lambda r: r.audio.ending_energy_delta_db if r.audio.has_audio else None),
]


def _summarize(values: list[float]) -> NumericSummary:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(clean)
    if n == 0:
        return NumericSummary(n=0, confidence="low")
    arr = np.asarray(clean, dtype=np.float64)
    p10, p25, med, p75, p90 = np.percentile(arr, [10, 25, 50, 75, 90])
    conf = "high" if n >= 10 else ("medium" if n >= 4 else "low")
    return NumericSummary(
        n=n,
        median=round(float(med), 4),
        mean=round(float(np.mean(arr)), 4),
        p10=round(float(p10), 4),
        p25=round(float(p25), 4),
        p75=round(float(p75), 4),
        p90=round(float(p90), 4),
        iqr=round(float(p75 - p25), 4),
        min=round(float(np.min(arr)), 4),
        max=round(float(np.max(arr)), 4),
        confidence=conf,  # type: ignore[arg-type]
    )


def _summarize_cohort(records: list[VideoAnalysisRecord]) -> dict[str, Any]:
    vis_recs = [r for r in records if r.vision.total_frames_processed > 0]
    aud_recs = [r for r in records if r.audio.has_audio]
    tr_recs = [r for r in records if r.audio.word_count > 0]
    out: dict[str, Any] = {
        "video_count": len(records),
        "full_video_count": len(vis_recs),
        "audio_waveform_count": len(aud_recs),
        "transcript_count": len(tr_recs),
    }
    for key, fn in _METRIC_EXTRACTORS:
        vals: list[float] = []
        for r in records:
            v = fn(r)
            if v is not None:
                vals.append(float(v))
        out[key] = _summarize(vals).model_dump()

    # Vision categorical distributions strictly over videos with decoded native frames
    if vis_recs:
        vn = float(len(vis_recs))
        out["caption_detected_rate"] = round(sum(1 for r in vis_recs if r.vision.caption_detected) / vn, 3)
        out["top_banner_detected_rate"] = round(sum(1 for r in vis_recs if r.vision.top_banner_detected) / vn, 3)
        hud_counts: dict[str, int] = {}
        strat_counts: dict[str, int] = {}
        dom_motion_counts: dict[str, int] = {}
        vrule_counts: dict[str, int] = {}
        for r in vis_recs:
            for z in r.vision.detected_hud_zones:
                hud_counts[z] = hud_counts.get(z, 0) + 1
            strat_counts[r.vision.two_person_strategy] = strat_counts.get(r.vision.two_person_strategy, 0) + 1
            dom_motion_counts[r.vision.dominant_motion_class] = dom_motion_counts.get(r.vision.dominant_motion_class, 0) + 1
            vrule_counts[r.vision.vertical_framing_rule] = vrule_counts.get(r.vision.vertical_framing_rule, 0) + 1
        out["hud_zone_frequency"] = {k: round(v / vn, 3) for k, v in sorted(hud_counts.items())}
        out["two_person_strategy_counts"] = strat_counts
        out["dominant_motion_class_counts"] = dom_motion_counts
        out["vertical_framing_rule_counts"] = vrule_counts
    else:
        out["caption_detected_rate"] = None
        out["top_banner_detected_rate"] = None
        out["hud_zone_frequency"] = {}
        out["two_person_strategy_counts"] = {}
        out["dominant_motion_class_counts"] = {}
        out["vertical_framing_rule_counts"] = {}

    end_counts: dict[str, int] = {}
    for r in aud_recs:
        end_counts[r.audio.ending_style] = end_counts.get(r.audio.ending_style, 0) + 1
    out["ending_style_counts"] = end_counts

    lang_counts: dict[str, int] = {}
    tr_src_counts: dict[str, int] = {}
    open_tag_counts: dict[str, int] = {}
    for r in records:
        if r.audio.detected_language and r.audio.detected_language != "unknown":
            lang_counts[r.audio.detected_language] = lang_counts.get(r.audio.detected_language, 0) + 1
        tr_src_counts[r.audio.transcript_source] = tr_src_counts.get(r.audio.transcript_source, 0) + 1
        for tag in r.audio.opening_pattern_tags:
            open_tag_counts[tag] = open_tag_counts.get(tag, 0) + 1
    out["detected_language_counts"] = lang_counts
    out["transcript_sources_counts"] = tr_src_counts
    out["opening_pattern_tag_counts"] = open_tag_counts

    return out


def _compute_cohort_deltas(pop: dict[str, Any], rec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    compare_keys = (
        "duration_sec",
        "like_to_view_ratio",
        "native_fps",
        "cuts_per_minute",
        "shot_duration_median_sec",
        "time_to_first_cut_sec",
        "motion_share_smooth_pan_track",
        "motion_share_static",
        "motion_share_zoom_punch",
        "motion_share_gradual_zoom",
        "median_pan_speed_px_per_sec",
        "max_zoom_ratio",
        "primary_face_eye_y_median",
        "primary_face_occupancy_median",
        "caption_y_center_pct",
        "caption_change_hz",
        "top_banner_coverage_ratio",
        "brightness_median",
        "contrast_std_median",
        "saturation_median",
        "words_per_second",
        "words_per_minute",
        "active_speaking_wps",
        "opening_3s_wps",
        "time_to_first_word_sec",
        "dead_tail_sec",
        "speech_pause_max_sec",
        "sentence_length_median_words",
        "audio_silence_max_sec",
        "audio_dead_tail_sec",
        "integrated_lufs",
        "true_peak_dbfs",
        "speech_to_bg_ratio_db",
        "time_to_first_escalation_sec",
    )
    deltas: dict[str, dict[str, Any]] = {}
    for k in compare_keys:
        p_med = (pop.get(k) or {}).get("median")
        r_med = (rec.get(k) or {}).get("median")
        diff = round(float(p_med) - float(r_med), 4) if (p_med is not None and r_med is not None) else None
        deltas[k] = {"popular_median": p_med, "recent_median": r_med, "popular_minus_recent": diff}
    return deltas


def _load_visual_inspection_notes(analysis_dir: Path) -> VisualInspectionNotes:
    notes_path = analysis_dir / "visual_inspection_notes.json"
    if notes_path.exists():
        try:
            raw = json.loads(notes_path.read_text(encoding="utf-8"))
            return VisualInspectionNotes.model_validate(raw)
        except Exception:
            pass
    return VisualInspectionNotes()


def build_rulebook(
    manifest: DatasetManifest,
    records: list[VideoAnalysisRecord],
    *,
    analysis_dir: Path,
    format_profile: str = "auto",
    validation_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build versioned style_rulebook.json dictionary separating verified, visual, and hypotheses."""
    pop_recs = [r for r in records if r.manifest.cohort in {"popular", "both"}]
    rec_recs = [r for r in records if r.manifest.cohort in {"recent", "both"}]
    rec_only_recs = [r for r in records if r.manifest.cohort == "recent"]

    overall_sum = _summarize_cohort(records)
    pop_sum = _summarize_cohort(pop_recs)
    rec_sum = _summarize_cohort(rec_recs)
    rec_only_sum = _summarize_cohort(rec_only_recs)

    full_mp4_recs = [r for r in records if r.vision.total_frames_processed > 0]
    vtt_tr_recs = [r for r in records if r.audio.word_count > 0]
    poster_count = sum(1 for v in manifest.videos if v.local_poster_path)
    total_frames = sum(r.vision.total_frames_processed for r in records)
    verified_quantitative: dict[str, Any] = {
        "measurement_methods": {
            "frames": "100% native-frame sequential in-memory OpenCV/NumPy stream (zero FPS resampling, zero raw frame dumps)",
            "cuts": "Dual-signal HSV histogram correlation + fast box-filter SSIM + MAD with adaptive rolling MAD peak thresholding",
            "camera_motion": "Sparse Lucas-Kanade + RANSAC estimateAffinePartial2D + dense Farneback radial least-squares + ~0.5s multi-frame anchor accumulation",
            "faces": "Multi-angle Haar cascades (frontal default, alt2, profile right + flipped left) + IoU NMS (0.35) at ~5 Hz",
            "captions": "4 Hz morphological gradient + local contrast stroke map weighted by temporal XOR turnover across 64 vertical bins",
            "hud": "6-zone Sobel edge density + frame-to-frame flicker activity vs central interior reference",
            "audio": "FFmpeg single-pass volumedetect + silencedetect (-40 dB, >=0.30s) + ebur128 (true peak) + 16 kHz PCM faster-whisper CPU int8 (or VTT-only fallback when MP4 blocked)",
        },
        "sample_summary": {
            "videos_in_manifest": len(manifest.videos),
            "videos_processed": len(full_mp4_recs),
            "metadata_records_analyzed": len(records),
            "vtt_transcripts_analyzed": len(vtt_tr_recs),
            "poster_frames_collected": poster_count,
            "popular_processed": len(pop_recs),
            "recent_processed": len(rec_recs),
            "recent_only_processed": len(rec_only_recs),
            "total_native_frames_processed": total_frames,
            "access_limited": manifest.access_limited,
            "access_note": manifest.access_note,
        },
        "overall": overall_sum,
        "cohorts": {
            "popular": pop_sum,
            "recent": rec_sum,
            "recent_only": rec_only_sum,
        },
        "cohort_deltas": _compute_cohort_deltas(pop_sum, rec_sum),
    }
    if validation_summary:
        verified_quantitative["ground_truth_validation"] = validation_summary

    visual_notes = _load_visual_inspection_notes(analysis_dir).model_dump()

    hypotheses: list[dict[str, str]] = [
        {
            "id": "H1",
            "statement": "Popular-vs-Recent cohort deltas are correlational only; upload recency, topic selection, and external audience momentum are unmeasured confounders.",
            "verification_needed": "Controlled A/B/N batch publish tests using Engine A variants.",
        },
        {
            "id": "H2",
            "statement": "Non-speech background RMS above -45 dBFS conflates background music, game audio, and crowd noise.",
            "verification_needed": "Manual audio spot-check or source-separation stem check before adding BGM automatically.",
        },
        {
            "id": "H3",
            "statement": "Haar face detection can miss heavily occluded, dark, extreme-profile, or fast-moving streamer facecams; treat face occupancy/eye-line as lower-bound recall until visually verified.",
            "verification_needed": "Compare detected boxes against full-resolution hook and mid-action frames.",
        },
    ]

    include_engine_a = format_profile == "clipping" or (
        format_profile == "auto" and "clipping" in manifest.slug.lower()
    )
    rulebook: dict[str, Any] = {
        "schema_version": "1.0.0",
        "slug": manifest.slug,
        "source_url": manifest.source_url,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "format_profile": "clipping" if include_engine_a else "generic",
        "verified_quantitative": verified_quantitative,
        "visual_inspection": visual_notes,
        "hypotheses": hypotheses,
    }
    if include_engine_a:
        rulebook["engine_a_baseline"] = read_engine_a_baseline()
        rulebook["engine_a_targets"] = build_engine_a_upgrade_targets(verified_quantitative, visual_notes)

    return rulebook


def _fmt_val(summary_dict: dict[str, Any] | None, key: str, unit: str = "", mult: float = 1.0, dec: int = 2) -> str:
    s = (summary_dict or {}).get(key)
    if not s or s.get("median") is None:
        return "n/a"
    med = float(s["median"]) * mult
    iqr = s.get("iqr")
    iqr_part = f" (IQR {float(iqr)*mult:.{dec}f})" if iqr is not None else ""
    return f"{med:.{dec}f}{unit}{iqr_part}"


def _fmt_delta(deltas: dict[str, Any], key: str, unit: str = "", mult: float = 1.0, dec: int = 2) -> str:
    d = deltas.get(key) or {}
    val = d.get("popular_minus_recent")
    if val is None:
        return "n/a"
    return f"{float(val)*mult:+.{dec}f}{unit}"


def render_report_md(rulebook: dict[str, Any], records: list[VideoAnalysisRecord]) -> str:
    vq = rulebook["verified_quantitative"]
    ss = vq["sample_summary"]
    pop = vq["cohorts"]["popular"]
    rec = vq["cohorts"]["recent"]
    overall = vq["overall"]
    deltas = vq["cohort_deltas"]
    vis = rulebook["visual_inspection"]
    slug = rulebook["slug"]

    lines: list[str] = [
        f"# Quantitative Video Style Analysis Report: `{slug}`",
        "",
        f"- Generated (UTC): `{rulebook['generated_at_utc']}`",
        f"- Schema version: `{rulebook['schema_version']}`",
        f"- Source URL: `{rulebook.get('source_url') or 'local_dir'}`",
        f"- Format profile: `{rulebook['format_profile']}`",
        f"- Videos in manifest: `{ss['videos_in_manifest']}` | Full MP4 processed: `{ss['videos_processed']}` | Metadata records: `{ss.get('metadata_records_analyzed', ss['videos_processed'])}` | Transcripts analyzed: `{ss.get('vtt_transcripts_analyzed', 0)}` | Posters collected: `{ss.get('poster_frames_collected', 0)}`",
        f"- Cohorts: popular=`{ss['popular_processed']}`, recent=`{ss['recent_processed']}`, recent_only=`{ss['recent_only_processed']}`",
        f"- Total native frames processed: `{ss['total_native_frames_processed']:,}`",
        f"- Access limited: `{ss['access_limited']}`",
    ]
    if ss.get("access_note"):
        lines.append(f"- Access note: {ss['access_note']}")

    if ss["videos_processed"] < ss["videos_in_manifest"] and ss.get("access_limited") and rulebook.get("source_url"):
        lines.extend(
            [
                "",
                "## Residential-IP Local WSL Rerun Command",
                "",
                "```bash",
                f'python -m src.cli analyze-channel --url "{rulebook["source_url"]}" --slug {slug} --popular 15 --recent 5',
                "```",
            ]
        )

    if vq.get("ground_truth_validation"):
        gtv = vq["ground_truth_validation"]
        lines.extend(
            [
                "",
                "## Synthetic Ground-Truth Pipeline Validation",
                "",
                f"- Status: `{gtv.get('status', 'unknown')}`",
                f"- Summary: {gtv.get('summary', '')}",
            ]
        )

    lines.extend(
        [
            "",
            "## Cohort Comparison: Popular vs Recent",
            "",
            "| Metric | Overall Median (IQR) | Popular Median (IQR) | Recent Median (IQR) | Popular - Recent |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    rows = [
        ("Duration", "duration_sec", "s", 1.0, 1),
        ("Like-to-view ratio", "like_to_view_ratio", "%", 100.0, 2),
        ("Native FPS (declared/probed)", "native_fps", "", 1.0, 1),
        ("Cuts / min", "cuts_per_minute", "", 1.0, 1),
        ("Shot duration", "shot_duration_median_sec", "s", 1.0, 2),
        ("Time to first cut", "time_to_first_cut_sec", "s", 1.0, 2),
        ("Motion share: static", "motion_share_static", "%", 100.0, 1),
        ("Motion share: smooth_pan_track", "motion_share_smooth_pan_track", "%", 100.0, 1),
        ("Motion share: zoom_punch", "motion_share_zoom_punch", "%", 100.0, 1),
        ("Motion share: gradual_zoom", "motion_share_gradual_zoom", "%", 100.0, 1),
        ("Pan speed (smooth)", "median_pan_speed_px_per_sec", " px/s", 1.0, 1),
        ("Max zoom ratio", "max_zoom_ratio", "x", 1.0, 2),
        ("Face eye-line y", "primary_face_eye_y_median", "%", 100.0, 1),
        ("Face occupancy", "primary_face_occupancy_median", "%", 100.0, 2),
        ("Caption band y center", "caption_y_center_pct", "%", 100.0, 1),
        ("Caption turnover rate", "caption_change_hz", " Hz", 1.0, 2),
        ("Top banner coverage", "top_banner_coverage_ratio", "%", 100.0, 1),
        ("Brightness", "brightness_median", "", 1.0, 1),
        ("Contrast std", "contrast_std_median", "", 1.0, 1),
        ("Saturation", "saturation_median", "", 1.0, 1),
        ("Words / sec", "words_per_second", "", 1.0, 2),
        ("Words / min", "words_per_minute", "", 1.0, 1),
        ("Active speaking WPS", "active_speaking_wps", "", 1.0, 2),
        ("Opening 3s WPS", "opening_3s_wps", "", 1.0, 2),
        ("Time to first word", "time_to_first_word_sec", "s", 1.0, 2),
        ("Transcript dead tail", "dead_tail_sec", "s", 1.0, 2),
        ("Max speech pause", "speech_pause_max_sec", "s", 1.0, 2),
        ("Sentence length", "sentence_length_median_words", " words", 1.0, 1),
        ("Max audio silence gap", "audio_silence_max_sec", "s", 1.0, 2),
        ("Audio dead tail", "audio_dead_tail_sec", "s", 1.0, 2),
        ("Integrated loudness", "integrated_lufs", " LUFS", 1.0, 1),
        ("True peak", "true_peak_dbfs", " dBFS", 1.0, 1),
        ("Speech-to-BG ratio", "speech_to_bg_ratio_db", " dB", 1.0, 1),
        ("Time to first escalation", "time_to_first_escalation_sec", "s", 1.0, 2),
    ]
    for label, key, unit, mult, dec in rows:
        lines.append(
            f"| {label} | {_fmt_val(overall, key, unit, mult, dec)} | "
            f"{_fmt_val(pop, key, unit, mult, dec)} | "
            f"{_fmt_val(rec, key, unit, mult, dec)} | "
            f"{_fmt_delta(deltas, key, unit, mult, dec)} |"
        )

    lines.extend(
        [
            "",
            "## Categorical Distributions (Overall)",
            "",
            f"- Caption detected rate (full MP4s only): `{overall.get('caption_detected_rate')}`",
            f"- Top banner detected rate (full MP4s only): `{overall.get('top_banner_detected_rate')}`",
            f"- HUD zone frequency (full MP4s only): `{json.dumps(overall.get('hud_zone_frequency', {}))}`",
            f"- Dominant motion classes (full MP4s only): `{json.dumps(overall.get('dominant_motion_class_counts', {}))}`",
            f"- Vertical framing rules (full MP4s only): `{json.dumps(overall.get('vertical_framing_rule_counts', {}))}`",
            f"- Two-person strategies (full MP4s only): `{json.dumps(overall.get('two_person_strategy_counts', {}))}`",
            f"- Ending styles (audio waveforms only): `{json.dumps(overall.get('ending_style_counts', {}))}`",
            f"- Transcript sources: `{json.dumps(overall.get('transcript_sources_counts', {}))}`",
            f"- Opening pattern tags: `{json.dumps(overall.get('opening_pattern_tag_counts', {}))}`",
            f"- Detected audio languages: `{json.dumps(overall.get('detected_language_counts', {}))}`",
            "",
            "## Per-Video Quantitative Telemetry",
            "",
        ]
    )
    if ss["videos_processed"] > 0:
        lines.extend(
            [
                "| video_id | Cohort | Views | Dur | Frames | FPS | Cuts/m | Dom. Motion | Face 0/1/2+ | Cap y% | WPM | MaxSil | LUFS | HUD |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for r in records:
            v = r.vision
            a = r.audio
            m = r.manifest
            views = f"{m.view_count:,}" if m.view_count is not None else "n/a"
            if v.total_frames_processed > 0:
                fc = f"{v.face_count_distribution.get('0',0):.2f}/{v.face_count_distribution.get('1',0):.2f}/{v.face_count_distribution.get('2+',0):.2f}"
                cap_y = f"{v.caption_y_center_pct*100:.0f}%" if v.caption_y_center_pct is not None else "n/a"
                cuts = f"{v.cuts_per_minute:.1f}"
                dom = v.dominant_motion_class
                hud = ",".join(v.detected_hud_zones) if v.detected_hud_zones else "-"
            else:
                fc = cap_y = cuts = dom = hud = "n/a (403)"
            wpm = f"{a.words_per_minute:.0f}" if a.words_per_minute is not None else "n/a"
            max_sil = f"{a.audio_silence_max_sec:.2f}s" if a.has_audio else "n/a"
            lufs = f"{a.integrated_lufs:.1f}" if (a.has_audio and a.integrated_lufs is not None) else "n/a"
            fps_val = v.native_fps or m.native_fps
            dur_val = v.duration_sec or m.duration_sec
            lines.append(
                f"| `{m.video_id}` | {m.cohort} | {views} | {dur_val:.1f}s | {v.total_frames_processed} | "
                f"{fps_val:.1f} | {cuts} | {dom} | {fc} | {cap_y} | "
                f"{wpm} | {max_sil} | {lufs} | {hud} |"
            )
    else:
        lines.extend(
            [
                "| video_id | Cohort | Views | Likes | Dur | FPS | WPM | Open3s WPS | TTFW | DeadTail | Pixel/LUFS | Hook Text (VTT) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for r in records:
            v = r.vision
            a = r.audio
            m = r.manifest
            views = f"{m.view_count:,}" if m.view_count is not None else "n/a"
            likes = f"{m.like_count:,}" if m.like_count is not None else "n/a"
            dur_val = v.duration_sec or m.duration_sec
            fps_val = v.native_fps or m.native_fps
            wpm = f"{a.words_per_minute:.0f}" if a.words_per_minute is not None else "n/a"
            o3 = f"{a.opening_3s_wps:.2f}" if a.opening_3s_wps is not None else "n/a"
            ttfw = f"{a.time_to_first_word_sec:.2f}s" if a.time_to_first_word_sec is not None else "n/a"
            dt = f"{a.dead_tail_sec:.2f}s" if a.dead_tail_sec is not None else "n/a"
            hook = a.hook_text.replace("|", "/").replace("\n", " ")[:60] if a.hook_text else "-"
            lines.append(
                f"| `{m.video_id}` | {m.cohort} | {views} | {likes} | {dur_val:.1f}s | {fps_val:.0f} | "
                f"{wpm} | {o3} | {ttfw} | {dt} | n/a (403) | {hook} |"
            )

    lines.extend(
        [
            "",
            "## Visual Inspection & Cross-Verification",
            "",
            f"- Status: `{vis['status']}`",
        ]
    )
    if vis.get("inspection_scope"):
        lines.append(f"- Scope: `{vis['inspection_scope']}`")
        if ss["videos_processed"] > 0 and "mp4_blocked" in str(vis["inspection_scope"]).lower():
            lines.append(
                "- Warning: visual_inspection_notes.json predates full MP4 decoding; re-inspect generated 2-second contact sheets and update visual_inspection_notes.json."
            )
    lines.extend(
        [
            f"- Inspected videos: `{len(vis.get('inspected_videos') or [])}`",
            f"- Inspected artifact files: `{len(vis.get('inspected_files') or [])}`",
        ]
    )
    if vis.get("inspected_files"):
        lines.append("- Files inspected:")
        for p in vis["inspected_files"]:
            lines.append(f"  - `{p}`")
    if vis.get("confirmed_findings"):
        lines.append("")
        lines.append("### Confirmed Findings")
        for f in vis["confirmed_findings"]:
            lines.append(f"- {f}")
    if vis.get("contradictions_and_corrections"):
        lines.append("")
        lines.append("### Contradictions & Corrections")
        for c in vis["contradictions_and_corrections"]:
            lines.append(
                f"- **{c.get('area', 'general')}**: automated={c.get('automated', '')} | "
                f"visual={c.get('visual', '')} | action={c.get('action', '')}"
            )

    lines.extend(["", "## Hypotheses (Non-Causal / Pending Experiment)", ""])
    for h in rulebook.get("hypotheses") or []:
        lines.append(f"- **{h['id']}**: {h['statement']} (Verify: {h['verification_needed']})")

    if rulebook.get("engine_a_targets"):
        lines.extend(
            [
                "",
                "## Concrete Engine A Upgrade Target Table",
                "",
                "| Priority | Dimension | Engine A Current | Popular Target | Recent Target | Code Change |",
                "| :---: | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for t in rulebook["engine_a_targets"]:
            lines.append(
                f"| {t['priority']} | {t['dimension']} | {t['engine_a_current']} | "
                f"{t['channel_target_popular']} | {t['channel_target_recent']} | {t['concrete_code_change']} |"
            )

    lines.append("")
    return "\n".join(lines)


def _truncate_words(text: str, limit: int = 125) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= limit:
        return clean
    cut = clean[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-")
    if not cut:
        cut = clean[:limit]
    return cut + "..."


def render_context_md(rulebook: dict[str, Any]) -> str:
    """Render concise <=150-line hierarchical Brain context summary."""
    vq = rulebook["verified_quantitative"]
    ss = vq["sample_summary"]
    pop = vq["cohorts"]["popular"]
    rec = vq["cohorts"]["recent"]
    vis = rulebook["visual_inspection"]
    slug = rulebook["slug"]

    lines: list[str] = [
        f"# Brain Style Context: `{slug}`",
        "",
        f"Schema `{rulebook['schema_version']}` | Profile `{rulebook['format_profile']}` | Updated `{rulebook['generated_at_utc'][:10]}`",
        "",
        "## Authoritative Artifacts",
        f"- Rulebook: `analysis/{slug}/style_rulebook.json`",
        f"- Full report: `analysis/{slug}/REPORT.md`",
        f"- Contact sheets: `analysis/{slug}/contact_sheets/`",
        "",
        "## Dataset Status",
        f"- Source: `{rulebook.get('source_url') or 'local_dir'}`",
        f"- Full MP4 processed: {ss['videos_processed']}/{ss['videos_in_manifest']} ({ss['total_native_frames_processed']:,} native frames)",
        f"- Metadata/VTT/Posters: {ss.get('metadata_records_analyzed', 0)} metadata | {ss.get('vtt_transcripts_analyzed', 0)} VTTs | {ss.get('poster_frames_collected', 0)} posters",
        f"- Cohorts: popular={ss['popular_processed']}, recent={ss['recent_processed']}, recent_only={ss['recent_only_processed']}",
        f"- Access limited: `{ss['access_limited']}`" + (f" ({_truncate_words(ss['access_note'], 135)})" if ss.get("access_note") else ""),
        f"- Visual inspection: `{vis['status']}`" + (f" | scope=`{vis['inspection_scope']}`" if vis.get("inspection_scope") else ""),
        "",
        "## Key Quantitative Targets (Popular / Recent Medians)",
        f"- Duration: {_fmt_val(pop, 'duration_sec', 's', dec=1)} / {_fmt_val(rec, 'duration_sec', 's', dec=1)}",
        f"- Like/View: {_fmt_val(pop, 'like_to_view_ratio', '%', 100.0, 2)} / {_fmt_val(rec, 'like_to_view_ratio', '%', 100.0, 2)}",
        f"- Native FPS: {_fmt_val(pop, 'native_fps', dec=0)} / {_fmt_val(rec, 'native_fps', dec=0)}",
        f"- Cuts/min: {_fmt_val(pop, 'cuts_per_minute', dec=1)} / {_fmt_val(rec, 'cuts_per_minute', dec=1)}",
        f"- Smooth pan share: {_fmt_val(pop, 'motion_share_smooth_pan_track', '%', 100.0, 1)} / {_fmt_val(rec, 'motion_share_smooth_pan_track', '%', 100.0, 1)}",
        f"- Static share: {_fmt_val(pop, 'motion_share_static', '%', 100.0, 1)} / {_fmt_val(rec, 'motion_share_static', '%', 100.0, 1)}",
        f"- Caption y-center: {_fmt_val(pop, 'caption_y_center_pct', '%', 100.0, 1)} / {_fmt_val(rec, 'caption_y_center_pct', '%', 100.0, 1)}",
        f"- Face eye-line y: {_fmt_val(pop, 'primary_face_eye_y_median', '%', 100.0, 1)} / {_fmt_val(rec, 'primary_face_eye_y_median', '%', 100.0, 1)}",
        f"- WPM: {_fmt_val(pop, 'words_per_minute', dec=1)} / {_fmt_val(rec, 'words_per_minute', dec=1)}",
        f"- Opening 3s WPS: {_fmt_val(pop, 'opening_3s_wps', dec=2)} / {_fmt_val(rec, 'opening_3s_wps', dec=2)}",
        f"- Time to first word: {_fmt_val(pop, 'time_to_first_word_sec', 's', dec=2)} / {_fmt_val(rec, 'time_to_first_word_sec', 's', dec=2)}",
        f"- Dead tail (VTT): {_fmt_val(pop, 'dead_tail_sec', 's', dec=2)} / {_fmt_val(rec, 'dead_tail_sec', 's', dec=2)}",
        f"- Max silence gap: {_fmt_val(pop, 'audio_silence_max_sec', 's', dec=2)} / {_fmt_val(rec, 'audio_silence_max_sec', 's', dec=2)}",
        f"- Loudness: {_fmt_val(pop, 'integrated_lufs', ' LUFS', dec=1)} / {_fmt_val(rec, 'integrated_lufs', ' LUFS', dec=1)}",
        f"- True peak: {_fmt_val(pop, 'true_peak_dbfs', ' dBFS', dec=1)} / {_fmt_val(rec, 'true_peak_dbfs', ' dBFS', dec=1)}",
    ]

    if vis.get("contradictions_and_corrections"):
        lines.extend(["", "## Key Visual Corrections"])
        for c in vis["contradictions_and_corrections"][:6]:
            lines.append(f"- {c.get('area', 'general')}: {_truncate_words(str(c.get('visual', '')), 125)}")

    if rulebook.get("engine_a_targets"):
        lines.extend(["", "## Top Engine A Upgrades"])
        for t in rulebook["engine_a_targets"][:8]:
            lines.append(f"- [{t['priority']}] {t['dimension']}: {t['channel_target_popular']} (curr: {t['engine_a_current']})")

    if ss["videos_processed"] < ss["videos_in_manifest"] and ss.get("access_limited") and rulebook.get("source_url"):
        lines.extend(
            [
                "",
                "## Residential-IP Rerun",
                f"`python -m src.cli analyze-channel --url \"{rulebook['source_url']}\" --slug {slug} --popular 15 --recent 5`",
            ]
        )

    lines.append("")
    return "\n".join(lines[:149]) + "\n"


def write_rulebook_outputs(
    rulebook: dict[str, Any],
    records: list[VideoAnalysisRecord],
    analysis_dir: Path,
) -> tuple[Path, Path, Path]:
    """Write style_rulebook.json, REPORT.md, and CONTEXT.md cleanly."""
    analysis_dir.mkdir(parents=True, exist_ok=True)
    rb_path = analysis_dir / "style_rulebook.json"
    rp_path = analysis_dir / "REPORT.md"
    cx_path = analysis_dir / "CONTEXT.md"

    rb_path.write_text(json.dumps(rulebook, indent=2), encoding="utf-8")
    rp_path.write_text(render_report_md(rulebook, records), encoding="utf-8")
    cx_path.write_text(render_context_md(rulebook), encoding="utf-8")
    return rb_path, rp_path, cx_path
