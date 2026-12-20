"""Pluggable Renderer abstract interface for Brain Content Division.

Future renderers (e.g., HyperFramesRenderer, ThreeJSRenderer) implement this
interface and drop directly into the pipeline without changing orchestration,
ideation, QA, or manifest generation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from src.config import CampaignConfig
from src.models import ClipPlan, HookVariant


@dataclass(frozen=True)
class RenderJob:
    """Self-contained specification for rendering a single clip variant."""

    video_id: str
    source_video: Path
    output_path: Path
    subtitle_path: Path
    work_dir: Path
    clip: ClipPlan
    variant: HookVariant
    campaign: CampaignConfig


@dataclass(frozen=True)
class RenderResult:
    """Measured outcome of rendering a single RenderJob."""

    video_id: str
    output_path: Path
    subtitle_path: Path
    encoder_used: str
    render_duration_sec: float
    file_size_bytes: int


class Renderer(ABC):
    """Abstract renderer interface."""

    renderer_name: str

    @abstractmethod
    def render_variant(self, job: RenderJob) -> RenderResult:
        """Render a single 1080x1920 vertical video variant and return measured metrics."""
        raise NotImplementedError
