"""DeepSeek API LLM provider with exact token & cache-hit USD cost accounting."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from src.models import LLMUsage
from src.providers.base import LLMProvider, LLMResponse

# Published DeepSeek API pricing per 1M tokens (USD).
# Can be overridden via pricing_table argument if pricing changes.
DEFAULT_DEEPSEEK_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "deepseek-chat": {
        "input_cache_miss": 0.27,
        "input_cache_hit": 0.07,
        "output": 1.10,
    },
    "deepseek-reasoner": {
        "input_cache_miss": 0.55,
        "input_cache_hit": 0.14,
        "output": 2.19,
    },
}


class DeepSeekProvider(LLMProvider):
    """DeepSeek OpenAI-compatible Chat Completions provider via DEEPSEEK_API_KEY."""

    provider_name = "deepseek"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "deepseek-chat",
        base_url: str = "https://api.deepseek.com",
        timeout_sec: float = 90.0,
        pricing_table: dict[str, dict[str, float]] | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "DEEPSEEK_API_KEY is not set. Export DEEPSEEK_API_KEY or run with --mock-llm."
            )
        self.model_name = model
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.pricing_table = pricing_table or DEFAULT_DEEPSEEK_PRICING_PER_1M

    def estimate_cost_usd(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
    ) -> float:
        rates = self.pricing_table.get(
            self.model_name,
            DEFAULT_DEEPSEEK_PRICING_PER_1M["deepseek-chat"],
        )
        uncached_input = max(0, input_tokens - cached_tokens)
        cost = (
            (uncached_input / 1_000_000.0) * rates["input_cache_miss"]
            + (cached_tokens / 1_000_000.0) * rates["input_cache_hit"]
            + (output_tokens / 1_000_000.0) * rates["output"]
        )
        return round(cost, 8)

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
        del json_schema, context  # Schema instructions are embedded in prompts for DeepSeek json_object mode

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }

        t0 = time.perf_counter()
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        latency = round(time.perf_counter() - t0, 4)

        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(content)

        usage_raw = data.get("usage", {})
        input_tokens = int(usage_raw.get("prompt_tokens", 0))
        output_tokens = int(usage_raw.get("completion_tokens", 0))
        cached_tokens = int(
            usage_raw.get("prompt_cache_hit_tokens")
            or (usage_raw.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            or 0
        )
        total_tokens = int(usage_raw.get("total_tokens", input_tokens + output_tokens))

        cost_usd = self.estimate_cost_usd(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
        )

        usage = LLMUsage(
            provider=self.provider_name,
            model=self.model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            total_tokens=total_tokens,
            cost_usd=cost_usd,
            latency_sec=latency,
        )
        return LLMResponse(content=content, parsed_json=parsed, usage=usage)
