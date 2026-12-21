"""Pydantic v2 schemas for reusable quantitative video style analysis."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


class VideoManifestEntry(BaseModel):
    """Metadata and local file status for a single reference video."""

    video_id: str
    url: str = ""
    title: str = ""
    upload_date: str = ""
    cohort: Literal["popular", "recent", "both", "local"] = "local"
    view_count: int | None = None
    like_count: int | None = None
    comment_count: int | None = None
    duration_sec: float = 0.0
    width: int = 0
    height: int = 0
    native_fps: float = 0.0
    audio_language: str = "unknown"
    audio_stream_index: int = 0
    audio_stream_title: str = ""
    local_video_path: str = ""
    local_subtitle_path: str = ""
    local_poster_path: str = ""
    download_status: Literal["downloaded", "local", "blocked_bot_check", "error", "skipped"] = "skipped"
    error_message: str = ""


class DatasetManifest(BaseModel):
    """Dataset-level manifest produced by the reference collector."""

    schema_version: str = "1.0.0"
    slug: str
    source_url: str = ""
    local_dir: str = ""
    collected_at_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    requested_popular: int = 15
    requested_recent: int = 5
    access_limited: bool = False
    access_note: str = ""
    videos: list[VideoManifestEntry] = Field(default_factory=list)


class NumericSummary(BaseModel):
    """Distribution summary statistics across a cohort of videos."""

    n: int = 0
    median: float | None = None
    mean: float | None = None
    p10: float | None = None
    p25: float | None = None
    p75: float | None = None
    p90: float | None = None
    iqr: float | None = None
    min: float | None = None
    max: float | None = None
    confidence: Literal["high", "medium", "low"] = "low"


class CameraInterval(BaseModel):
    """Classified camera motion segment inside a single shot."""

    start_sec: float
    end_sec: float
    duration_sec: float
    motion_class: Literal[
        "static",
        "smooth_pan_track",
        "zoom_punch",
        "gradual_zoom",
        "hard_cut_switch",
    ]
    vx_px_per_sec: float = 0.0
    vy_px_per_sec: float = 0.0
    speed_px_per_sec: float = 0.0
    speed_pct_frame_per_sec: float = 0.0
    total_pan_x_px: float = 0.0
    total_pan_y_px: float = 0.0
    zoom_ratio: float = 1.0
    zoom_rate_per_sec: float = 0.0
    smoothness_score: float = 0.0
    inlier_ratio: float = 0.0


class VisionMetrics(BaseModel):
    """Full native-frame visual, camera, face, overlay, caption, and color metrics."""

    video_id: str
    width: int = 0
    height: int = 0
    native_fps: float = 0.0
    total_frames_processed: int = 0
    duration_sec: float = 0.0

    # Hard cuts & shot pacing
    cut_timestamps_sec: list[float] = Field(default_factory=list)
    cut_frame_indices: list[int] = Field(default_factory=list)
    cut_count: int = 0
    cuts_per_minute: float = 0.0
    shot_durations_sec: list[float] = Field(default_factory=list)
    shot_duration_median_sec: float | None = None
    shot_duration_mean_sec: float | None = None
    shot_duration_p10_sec: float | None = None
    shot_duration_p90_sec: float | None = None
    time_to_first_cut_sec: float | None = None
    whip_or_gradual_transition_count: int = 0

    # Camera motion & zooming
    intervals: list[CameraInterval] = Field(default_factory=list)
    motion_time_share: dict[str, float] = Field(default_factory=dict)
    dominant_motion_class: str = "static"
    median_pan_speed_px_per_sec: float = 0.0
    median_pan_speed_pct_per_sec: float = 0.0
    p90_pan_speed_px_per_sec: float = 0.0
    max_zoom_ratio: float = 1.0
    zoom_punch_count: int = 0
    gradual_zoom_count: int = 0
    smooth_pan_count: int = 0
    hard_cut_switch_count: int = 0
    mean_acceleration_smoothness: float = 0.0
    median_transition_duration_sec: float | None = None

    # Face, subject & framing
    face_sampled_frames: int = 0
    face_count_distribution: dict[str, float] = Field(
        default_factory=lambda: {"0": 1.0, "1": 0.0, "2+": 0.0}
    )
    primary_face_cx_mean: float | None = None
    primary_face_cx_std: float | None = None
    primary_face_cy_mean: float | None = None
    primary_face_cy_std: float | None = None
    primary_face_eye_y_median: float | None = None
    primary_face_head_top_y_median: float | None = None
    primary_face_occupancy_median: float | None = None
    primary_face_occupancy_p90: float | None = None
    vertical_framing_rule: str = "no_face"
    two_person_strategy: Literal[
        "single_subject",
        "stacked_split_screen",
        "hard_cut_switching",
        "smooth_pan_tracking",
        "side_by_side_two_shot",
        "no_face_content",
    ] = "no_face_content"
    split_screen_seam_y: float | None = None
    split_screen_ratio: float = 0.0
    face_trajectory_summary: list[dict[str, float]] = Field(default_factory=list)

    # HUD / corner overlays
    hud_zone_scores: dict[str, dict[str, Any]] = Field(default_factory=dict)
    detected_hud_zones: list[str] = Field(default_factory=list)

    # Captions & top banner
    caption_detected: bool = False
    caption_y_min_pct: float | None = None
    caption_y_max_pct: float | None = None
    caption_y_center_pct: float | None = None
    caption_x_min_pct: float | None = None
    caption_x_max_pct: float | None = None
    caption_presence_ratio: float = 0.0
    caption_change_hz: float = 0.0
    top_banner_detected: bool = False
    top_banner_y_min_pct: float | None = None
    top_banner_y_max_pct: float | None = None
    top_banner_duration_sec: float = 0.0
    top_banner_coverage_ratio: float = 0.0

    # Color, contrast & lighting
    brightness_median: float | None = None
    contrast_std_median: float | None = None
    saturation_median: float | None = None
    color_temp_warmth_median: float | None = None
    dominant_hue_deg: float | None = None
    shadow_ratio_median: float | None = None
    midtone_ratio_median: float | None = None
    highlight_ratio_median: float | None = None
    black_level_p02_median: float | None = None
    white_level_p98_median: float | None = None
    dynamic_range_p98_p02_median: float | None = None
    fg_bg_contrast_median: float | None = None

    # Visual artifacts
    contact_sheet_path: str = ""
    representative_frames: dict[str, str] = Field(default_factory=dict)


class AudioScriptMetrics(BaseModel):
    """Audio loudness, silence, transcription, and structural pacing metrics."""

    video_id: str
    duration_sec: float = 0.0
    has_audio: bool = False
    audio_stream_index: int = 0
    audio_language_tag: str = "unknown"
    transcript_source: Literal["faster_whisper", "sidecar_subtitles", "none"] = "none"
    detected_language: str = "unknown"
    language_probability: float | None = None

    # Speech & transcript pacing
    word_count: int = 0
    words_per_second: float | None = None
    words_per_minute: float | None = None
    active_speaking_wps: float | None = None
    opening_3s_word_count: int = 0
    opening_3s_wps: float | None = None
    time_to_first_word_sec: float | None = None
    dead_tail_sec: float | None = None
    sentence_count: int = 0
    sentence_length_median_words: float | None = None
    sentence_length_mean_words: float | None = None
    hook_text: str = ""
    full_transcript_preview: str = ""
    opening_pattern_tags: list[str] = Field(default_factory=list)

    # Silence & pauses
    audio_silence_count: int = 0
    audio_silence_total_sec: float = 0.0
    audio_silence_median_sec: float | None = None
    audio_silence_max_sec: float = 0.0
    audio_dead_tail_sec: float = 0.0
    speech_pause_count: int = 0
    speech_pause_median_sec: float | None = None
    speech_pause_max_sec: float = 0.0

    # Loudness & dynamics
    integrated_lufs: float | None = None
    true_peak_dbfs: float | None = None
    loudness_range_lu: float | None = None
    mean_volume_db: float | None = None
    max_volume_db: float | None = None
    speech_rms_db: float | None = None
    background_rms_db: float | None = None
    speech_to_bg_ratio_db: float | None = None
    bgm_presence_ratio: float | None = None

    # Structural pacing
    opening_3s_rms_db: float | None = None
    overall_rms_db: float | None = None
    time_to_first_escalation_sec: float | None = None
    ending_energy_delta_db: float | None = None
    ending_style: Literal[
        "abrupt_high_energy_cut",
        "punchline_cut",
        "trailing_fade_or_dead_tail",
        "no_audio",
    ] = "no_audio"


class VideoAnalysisRecord(BaseModel):
    """Combined manifest, vision, and audio/script record for one video."""

    manifest: VideoManifestEntry
    vision: VisionMetrics
    audio: AudioScriptMetrics


class VisualInspectionNotes(BaseModel):
    """Structured record of manual visual inspection and cross-verification."""

    status: Literal["pending_manual_visual_inspection", "completed"] = "pending_manual_visual_inspection"
    inspection_scope: str = ""
    inspected_at_utc: str = ""
    inspected_videos: list[str] = Field(default_factory=list)
    inspected_files: list[str] = Field(default_factory=list)
    confirmed_findings: list[str] = Field(default_factory=list)
    contradictions_and_corrections: list[dict[str, str]] = Field(default_factory=list)
    caption_visual_spec: dict[str, Any] = Field(default_factory=dict)
    framing_visual_spec: dict[str, Any] = Field(default_factory=dict)
    overlay_visual_spec: dict[str, Any] = Field(default_factory=dict)
