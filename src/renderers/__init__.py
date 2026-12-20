"""Pluggable renderer implementations (FFmpegRenderer now; HyperFrames/ThreeJS later)."""

from src.renderers.base import Renderer, RenderJob, RenderResult
from src.renderers.ffmpeg_renderer import FFmpegRenderer

__all__ = ["Renderer", "RenderJob", "RenderResult", "FFmpegRenderer"]
