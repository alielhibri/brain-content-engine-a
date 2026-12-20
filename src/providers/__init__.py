"""Pluggable LLM provider layer (compatible with future Brain centralized LLM/TTS bus)."""

from src.providers.base import LLMProvider, LLMResponse
from src.providers.deepseek import DeepSeekProvider
from src.providers.mock import MockLLMProvider

__all__ = ["LLMProvider", "LLMResponse", "DeepSeekProvider", "MockLLMProvider"]
