"""Regression tests for defects found in the adversarial audit."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx
import pytest

from src.config import CampaignConfig
from src.ideate import generate_ideation_plan
from src.models import LLMUsage, Transcript
from src.providers.base import LLMProvider, LLMResponse
from src.providers.deepseek import DeepSeekProvider
from src.providers.mock import MockLLMProvider
from src.qa import run_qa_checks
from src.renderers.ffmpeg_renderer import generate_hook_banner_png
from src.subtitles import build_ass_subtitles
from src.models import WordTimestamp


def _ok_body(content: str) -> dict:
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500,
                  "prompt_cache_hit_tokens": 200},
    }


def _provider(handler, **kw) -> DeepSeekProvider:
    return DeepSeekProvider(api_key="k", backoff_sec=0.0, transport=httpx.MockTransport(handler), **kw)


def test_deepseek_retries_on_5xx_then_succeeds_and_costs_from_usage() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, json={"error": "busy"})
        return httpx.Response(200, json=_ok_body('{"clips": []}'))

    resp = _provider(handler).generate_json(system_prompt="s", user_prompt="u")
    assert calls["n"] == 3
    expected = 800 / 1e6 * 0.27 + 200 / 1e6 * 0.07 + 500 / 1e6 * 1.10
    assert resp.usage.cost_usd == pytest.approx(expected, rel=1e-6)


def test_deepseek_does_not_retry_auth_errors_and_bounds_retries() -> None:
    calls = {"n": 0}

    def h401(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(401, json={})

    with pytest.raises(httpx.HTTPStatusError):
        _provider(h401).generate_json(system_prompt="s", user_prompt="u")
    assert calls["n"] == 1

    calls["n"] = 0

    def h500(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(500)

    with pytest.raises(RuntimeError):
        _provider(h500, max_retries=2).generate_json(system_prompt="s", user_prompt="u")
    assert calls["n"] == 3


def test_deepseek_unknown_model_refuses_to_guess_cost() -> None:
    p = DeepSeekProvider(api_key="k", model="deepseek-future")
    with pytest.raises(ValueError):
        p.estimate_cost_usd(input_tokens=1, output_tokens=1)


def test_deepseek_non_json_content_rejected() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_ok_body("not json"))

    with pytest.raises(ValueError) as ei:
        _provider(handler).generate_json(system_prompt="s", user_prompt="u")
    assert ei.value.usage.total_tokens == 1500  # type: ignore[attr-defined]


class _FlakyProvider(LLMProvider):
    provider_name = "flaky"
    model_name = "flaky-1"

    def __init__(self) -> None:
        self.calls = 0
        self.mock = MockLLMProvider()

    def generate_json(self, **kw) -> LLMResponse:  # type: ignore[override]
        self.calls += 1
        usage = LLMUsage(provider="flaky", model="flaky-1", input_tokens=10, output_tokens=5,
                         total_tokens=15, cost_usd=0.01)
        if self.calls == 1:
            return LLMResponse(content="{}", parsed_json={"clips": []}, usage=usage)
        real = self.mock.generate_json(**kw)
        return LLMResponse(content=real.content, parsed_json=real.parsed_json, usage=usage)


def test_ideation_retries_invalid_plan_and_sums_cost_of_all_attempts() -> None:
    campaign = CampaignConfig(campaign_name="c", num_clips=2, variants_per_clip=3)
    tr = Transcript(source="sidecar_subtitles", duration_sec=120.0)
    prov = _FlakyProvider()
    res = generate_ideation_plan(transcript=tr, campaign=campaign, provider=prov)
    assert prov.calls == 2
    assert res.usage.cost_usd == pytest.approx(0.02)
    assert res.usage.total_tokens == 30


def test_ideation_rejects_duplicate_hooks() -> None:
    campaign = CampaignConfig(campaign_name="c", num_clips=1, variants_per_clip=2)
    tr = Transcript(source="sidecar_subtitles", duration_sec=120.0)

    class Dup(MockLLMProvider):
        def generate_json(self, **kw):  # type: ignore[override]
            r = super().generate_json(**kw)
            for v in r.parsed_json["clips"][0]["variants"]:
                v["hook_style"] = "Same"
                v["hook_banner_text"] = "SAME TEXT"
            return r

    with pytest.raises(ValueError):
        generate_ideation_plan(transcript=tr, campaign=campaign, provider=Dup())


def test_banner_long_and_special_text_not_dropped(tmp_path: Path) -> None:
    out = generate_hook_banner_png(
        output_path=tmp_path / "b.png",
        hook_style="Bold Claim",
        banner_text="It's \"quoted\": 100% {weird}\n\\n a very long banner headline that previously lost words",
    )
    assert out.stat().st_size > 0


def test_ass_escapes_dangerous_chars() -> None:
    words = [WordTimestamp(word=w, start=i * 0.3, end=i * 0.3 + 0.25)
             for i, w in enumerate(["a\\Nb", "{\\an9}x", "it's", '"q"', "50%", "x,y"])]
    ass = build_ass_subtitles(words, clip_start_sec=0.0, clip_end_sec=3.0)
    body = ass.split("[Events]")[1]
    assert "{\\an9}" not in body
    assert "A/NB" in body


def test_qa_detects_truncated_file(tmp_path: Path) -> None:
    good = tmp_path / "good.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=1080x1920:rate=30:duration=8",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=8", "-c:v", "libx264", "-preset", "ultrafast",
         "-c:a", "aac", str(good)],
        check=True,
    )
    campaign = CampaignConfig(campaign_name="q", min_clip_duration_sec=5.0, max_clip_duration_sec=10.0)
    assert run_qa_checks(good, campaign).passed is True
    data = good.read_bytes()
    trunc = tmp_path / "trunc.mp4"
    trunc.write_bytes(data[: len(data) // 2])
    assert run_qa_checks(trunc, campaign).passed is False
    garbage = tmp_path / "garbage.mp4"
    garbage.write_bytes(b"\x00not a video" * 100)
    assert run_qa_checks(garbage, campaign).passed is False
    assert json.dumps(run_qa_checks(garbage, campaign).errors)
