"""Core data models shared across ingestion, ideation, rendering, QA, and manifest."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


class WordTimestamp(BaseModel):
    word: str
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)


class TranscriptSegment(BaseModel):
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    text: str
    words: list[WordTimestamp] = Field(default_factory=list)


class Transcript(BaseModel):
    source: Literal["sidecar_subtitles", "embedded_subtitles", "yt_dlp_subtitles", "faster_whisper"]
    language: str = "en"
    duration_sec: float = Field(..., gt=0.0)
    segments: list[TranscriptSegment] = Field(default_factory=list)
    words: list[WordTimestamp] = Field(default_factory=list)
    cost_usd: float = Field(default=0.0, ge=0.0)

    def full_text(self) -> str:
        if self.segments:
            return " ".join(seg.text.strip() for seg in self.segments if seg.text.strip())
        return " ".join(w.word.strip() for w in self.words if w.word.strip())

    def words_in_range(self, start_sec: float, end_sec: float) -> list[WordTimestamp]:
        return [
            w for w in self.words
            if w.end > start_sec and w.start < end_sec
        ]


class HookVariant(BaseModel):
    variant_index: int = Field(..., ge=1)
    hook_style: str = Field(..., min_length=1)
    hook_banner_text: str = Field(..., min_length=2, max_length=120)
    opening_sfx: str = Field(..., min_length=1, description="SFX tag name without extension, e.g. 'whoosh'")
    visual_variation: Literal[
        "zoom_punch",
        "subtle_push",
        "cut_in",
        "static_bold",
        "pan_drift",
    ] = "zoom_punch"
    title: str = Field(..., min_length=2, max_length=160)
    caption: str = Field(..., min_length=2, max_length=2200)
    hashtags: list[str] = Field(default_factory=list)


class ClipPlan(BaseModel):
    clip_index: int = Field(..., ge=1)
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    retention_reason: str = Field(..., min_length=2)
    variants: list[HookVariant] = Field(..., min_length=1)

    @property
    def duration_sec(self) -> float:
        return round(self.end_sec - self.start_sec, 3)


class IdeationPlan(BaseModel):
    clips: list[ClipPlan] = Field(..., min_length=1)


class LLMUsage(BaseModel):
    provider: str
    model: str
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_sec: float = Field(default=0.0, ge=0.0)


class QACheckDetail(BaseModel):
    passed: bool
    message: str
    value: Any = None


class QAResult(BaseModel):
    passed: bool
    checks: dict[str, QACheckDetail] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)


class RenderedVideoRecord(BaseModel):
    video_id: str
    clip_index: int
    variant_index: int
    hook_style: str
    hook_banner_text: str
    opening_sfx: str
    visual_variation: str
    start_sec: float
    end_sec: float
    duration_sec: float
    title: str
    caption: str
    hashtags: list[str]
    output_path: str
    subtitle_path: str
    encoder_used: str
    render_duration_sec: float
    file_size_bytes: int
    qa: QAResult
    render_error: str | None = None


class CostLedger(BaseModel):
    llm_provider: str
    llm_model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0
    llm_cost_usd: float = 0.0
    transcription_cost_usd: float = 0.0
    tts_provider: str | None = None
    tts_char_count: int = 0
    tts_cost_usd: float = 0.0
    total_cost_usd: float = 0.0
    cost_per_video_usd: float = 0.0
    total_render_duration_sec: float = 0.0
    avg_render_duration_sec: float = 0.0


class CommercialValidationGates(BaseModel):
    """The 6 commercial validation gates for Brain Content Division Stage A+B."""

    finished: bool = False
    published: bool = False
    accepted: bool = False
    paid: bool = False
    profitable_batch: bool = False
    repeated_profitable: bool = False


class VariantStrategySummary(BaseModel):
    num_clips: int
    variants_per_clip: int
    total_expected_videos: int
    total_rendered_videos: int
    total_qa_passed: int
    label: str


class RunManifest(BaseModel):
    run_id: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    input_source: str
    resolved_video_path: str
    transcript_source: str
    renderer_name: str
    dry_run: bool = False
    campaign: dict[str, Any]
    variant_strategy: VariantStrategySummary
    videos: list[RenderedVideoRecord] = Field(default_factory=list)
    cost_ledger: CostLedger
    commercial_validation_gates: CommercialValidationGates
