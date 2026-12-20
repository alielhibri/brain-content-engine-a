"""Abstract LLM provider interface for Brain Content Division."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from src.models import LLMUsage


@dataclass
class LLMResponse:
    """Structured response from an LLM provider including measured token usage & cost."""

    content: str
    parsed_json: dict[str, Any] | None
    usage: LLMUsage


class LLMProvider(ABC):
    """Pluggable LLM provider interface so DeepSeek, Mock, or Brain's centralized LLM bus can drop in."""

    provider_name: str
    model_name: str

    @abstractmethod
    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        context: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Generate a JSON-formatted response and return exact token usage & estimated USD cost."""
        raise NotImplementedError
