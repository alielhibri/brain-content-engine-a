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
        max_retries: int = 3,
        backoff_sec: float = 2.0,
        transport: httpx.BaseTransport | None = None,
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
        self.max_retries = max(0, min(max_retries, 6))
        self.backoff_sec = backoff_sec
        self._transport = transport
        self.pricing_table = pricing_table or DEFAULT_DEEPSEEK_PRICING_PER_1M

    def estimate_cost_usd(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
    ) -> float:
        rates = self.pricing_table.get(self.model_name)
        if rates is None:
            raise ValueError(
                f"No pricing configured for model '{self.model_name}'. Pass pricing_table= with "
                f"input_cache_miss/input_cache_hit/output USD per 1M tokens; refusing to guess cost."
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
        data: dict[str, Any] | None = None
        last_err: Exception | None = None
        with httpx.Client(timeout=self.timeout_sec, transport=self._transport) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    resp = client.post(url, headers=headers, json=payload)
                    if resp.status_code in (408, 429) or resp.status_code >= 500:
                        raise httpx.HTTPStatusError(
                            f"retryable status {resp.status_code}", request=resp.request, response=resp
                        )
                    resp.raise_for_status()  # other 4xx (auth, bad request) are not retried
                    data = resp.json()
                    break
                except (httpx.TransportError, ValueError) as exc:
                    last_err = exc
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code not in (408, 429) and exc.response.status_code < 500:
                        raise
                    last_err = exc
                if attempt < self.max_retries:
                    time.sleep(self.backoff_sec * (2**attempt))
        if data is None:
            raise RuntimeError(
                f"DeepSeek request failed after {self.max_retries + 1} attempts: {last_err}"
            ) from last_err
        latency = round(time.perf_counter() - t0, 4)

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(f"Malformed DeepSeek response (no choices/content): {str(data)[:300]}") from exc
        try:
            parsed = json.loads(content)
        except (TypeError, json.JSONDecodeError) as exc:
            # Tokens were still billed; surface usage via error so callers can ledger it
            err = ValueError(f"DeepSeek returned non-JSON content: {str(content)[:300]}")
            err.usage = self._usage_from(data, latency)  # type: ignore[attr-defined]
            raise err from exc
        if not isinstance(parsed, dict):
            err = ValueError("DeepSeek JSON root must be an object")
            err.usage = self._usage_from(data, latency)  # type: ignore[attr-defined]
            raise err
        return LLMResponse(content=content, parsed_json=parsed, usage=self._usage_from(data, latency))

    def _usage_from(self, data: dict[str, Any], latency: float) -> LLMUsage:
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
        return usage
