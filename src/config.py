"""Campaign, experiment, and runtime resource configuration schemas."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Platform(str, Enum):
    TIKTOK = "tiktok"
    INSTAGRAM_REELS = "instagram_reels"
    YOUTUBE_SHORTS = "youtube_shorts"
    GENERIC_VERTICAL = "generic_vertical"


class FramingMode(str, Enum):
    STREAMER_SPLIT = "streamer_split"
    PODCAST_CENTER = "podcast_center"
    PODCAST_SMART = "podcast_smart"
    PODCAST_SPLIT = "podcast_split"


class FacecamBox(BaseModel):
    """Normalized (0.0-1.0) bounding box for the facecam region in streamer_split mode."""

    x: float = Field(default=0.72, ge=0.0, lt=1.0)
    y: float = Field(default=0.04, ge=0.0, lt=1.0)
    width: float = Field(default=0.25, gt=0.0, le=1.0)
    height: float = Field(default=0.30, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_bounds(self) -> FacecamBox:
        if self.x + self.width > 1.0001:
            raise ValueError("facecam_box x + width must be <= 1.0")
        if self.y + self.height > 1.0001:
            raise ValueError("facecam_box y + height must be <= 1.0")
        return self


class WatermarkConfig(BaseModel):
    """Optional watermark/logo overlay configuration."""

    path: str = Field(..., description="Path to PNG/WebP logo image")
    position: Literal["top_left", "top_right", "bottom_left", "bottom_right"] = "top_right"
    opacity: float = Field(default=0.75, gt=0.0, le=1.0)
    scale_width: int = Field(default=160, ge=32, le=540)
    margin_px: int = Field(default=36, ge=0, le=200)


class BgmConfig(BaseModel):
    """Optional background music ducked cleanly under speech and SFX."""

    path: str = Field(..., description="Path to audio file (.mp3/.wav/.m4a)")
    base_volume_db: float = Field(default=-22.0, ge=-45.0, le=-6.0)
    ducked_volume_db: float = Field(default=-28.0, ge=-50.0, le=-10.0)


class ResourceConfig(BaseModel):
    """Hardware-aware concurrency, nice priority, and hardware acceleration settings."""

    local_cpu_slots: int = Field(default=1, ge=1, le=16)
    use_nice: bool = Field(default=True)
    nice_level: int = Field(default=19, ge=0, le=19)
    prefer_vaapi: bool = Field(default=False, description="Attempt Intel QuickSync h264_vaapi before libx264 fallback")
    vaapi_device: str = Field(default="/dev/dri/renderD128")
    x264_preset: str = Field(default="veryfast")
    x264_crf: int = Field(default=23, ge=14, le=35)
    whisper_model: Literal["tiny", "base", "small", "medium"] = Field(default="base")
    whisper_compute_type: Literal["int8", "int8_float32", "float32"] = Field(default="int8")


class CampaignConfig(BaseModel):
    """Campaign & experiment configuration loaded from campaigns/<name>.json."""

    campaign_name: str = Field(..., min_length=1)
    platform: Platform = Field(default=Platform.TIKTOK)
    min_clip_duration_sec: float = Field(default=25.0, ge=5.0, le=180.0)
    max_clip_duration_sec: float = Field(default=55.0, ge=10.0, le=180.0)
    framing_mode: FramingMode = Field(default=FramingMode.PODCAST_CENTER)
    facecam_box: FacecamBox = Field(default_factory=FacecamBox)
    streamer_top_ratio: float = Field(
        default=0.42,
        ge=0.25,
        le=0.65,
        description="Fraction of vertical 1920px height allocated to facecam in streamer_split mode",
    )
    num_clips: int = Field(default=2, ge=1, le=50)
    variants_per_clip: int = Field(default=5, ge=1, le=20)
    watermark: WatermarkConfig | None = None
    bgm: BgmConfig | None = None
    required_hashtags: list[str] = Field(default_factory=list)
    required_disclosures: list[str] = Field(default_factory=list)
    sfx_dir: str = Field(default="assets/sfx")
    hook_duration_sec: float = Field(default=3.0, ge=1.5, le=5.0)
    realign_clip_captions: bool = Field(
        default=True,
        description="Run fast per-clip faster-whisper word alignment when source captions came from VTT/SRT",
    )
    caption_offset_ms: int = Field(
        default=0,
        ge=-5000,
        le=5000,
        description="Optional signed millisecond offset applied to .ass caption timestamps (clamped >= 0s)",
    )
    resources: ResourceConfig = Field(default_factory=ResourceConfig)

    @model_validator(mode="after")
    def validate_durations(self) -> CampaignConfig:
        if self.min_clip_duration_sec >= self.max_clip_duration_sec:
            raise ValueError("min_clip_duration_sec must be strictly less than max_clip_duration_sec")
        return self

    @property
    def variant_strategy_label(self) -> str:
        return f"{self.num_clips}x{self.variants_per_clip}"

    @property
    def total_expected_videos(self) -> int:
        return self.num_clips * self.variants_per_clip


def load_campaign_config(
    path: str | Path,
    *,
    clips_override: int | None = None,
    variants_override: int | None = None,
    cpu_slots_override: int | None = None,
    prefer_vaapi_override: bool | None = None,
    use_nice_override: bool | None = None,
) -> CampaignConfig:
    """Load and validate a campaign JSON config with optional CLI overrides."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Campaign config not found: {config_path}")

    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if clips_override is not None:
        raw["num_clips"] = clips_override
    if variants_override is not None:
        raw["variants_per_clip"] = variants_override

    resources = raw.setdefault("resources", {})
    if cpu_slots_override is not None:
        resources["local_cpu_slots"] = cpu_slots_override
    if prefer_vaapi_override is not None:
        resources["prefer_vaapi"] = prefer_vaapi_override
    if use_nice_override is not None:
        resources["use_nice"] = use_nice_override

    return CampaignConfig.model_validate(raw)
