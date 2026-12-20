"""Unit & integration tests for Engine B (Faceless Script-to-Short Factory)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from src.cli import main as cli_main
from src.engines.script_to_short import (
    generate_and_critique_script,
    load_niche_template,
    run_script_to_short,
)
from src.models import LLMUsage
from src.providers.base import LLMProvider, LLMResponse
from src.providers.mock import MockLLMProvider
from src.publish.service import publish_from_manifest
from src.tts.mock import MockTTSProvider


class _LowThenHighCriticLLM(LLMProvider):
    """Stub LLM that returns a configurable Critic hook_score to verify rewrite-once & cost summing."""

    provider_name = "stub_writer_critic"
    model_name = "stub-v1"

    def __init__(self, critic_score: int) -> None:
        self.critic_score = critic_score
        self.passes_seen: list[str] = []
        self._mock = MockLLMProvider()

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
        ctx = dict(context or {})
        stage = str(ctx.get("pass", "writer"))
        self.passes_seen.append(stage)
        if stage == "critic":
            ctx["mock_critic_score"] = self.critic_score
        resp = self._mock.generate_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_schema=json_schema,
            temperature=temperature,
            max_tokens=max_tokens,
            context=ctx,
        )
        # Assign exact non-zero token/cost numbers per pass to verify accumulation
        resp.usage = LLMUsage(
            provider=self.provider_name,
            model=self.model_name,
            input_tokens=500,
            output_tokens=200,
            cached_tokens=100,
            total_tokens=700,
            cost_usd=0.001,
            latency_sec=0.05,
        )
        return resp


def test_all_three_niche_templates_load_cleanly() -> None:
    for name in ("tech_ai.json", "faceless_lifestyle.json", "roblox_brainrot.json"):
        tpl = load_niche_template(Path("templates") / name)
        assert tpl.template_name == name.replace(".json", "")
        assert tpl.min_duration_sec == 35.0
        assert tpl.max_duration_sec == 55.0
        assert tpl.resources.local_cpu_slots == 1
        assert tpl.resources.use_nice is True


def test_writer_critic_rewrites_once_when_score_below_8_and_sums_costs() -> None:
    tpl = load_niche_template("templates/tech_ai.json", scripts_override=1, variants_override=2)

    # Low critic score (6 < 8) -> triggers rewrite once (3 passes total)
    low_llm = _LowThenHighCriticLLM(critic_score=6)
    script_rw, critique_rw, usage_rw, was_rw = generate_and_critique_script(
        topic="Local AI Video Pipeline",
        script_index=1,
        template=tpl,
        provider=low_llm,
    )
    assert was_rw is True
    assert critique_rw.hook_score == 6
    assert low_llm.passes_seen == ["writer", "critic", "writer_rewrite"]
    assert usage_rw.input_tokens == 1500
    assert usage_rw.output_tokens == 600
    assert usage_rw.cached_tokens == 300
    assert usage_rw.cost_usd == pytest.approx(0.003, rel=1e-6)
    assert "Stop scrolling" in script_rw.hook

    # High critic score (9 >= 8) -> no rewrite (2 passes total)
    high_llm = _LowThenHighCriticLLM(critic_score=9)
    _, critique_hi, usage_hi, was_rw_hi = generate_and_critique_script(
        topic="Local AI Video Pipeline",
        script_index=1,
        template=tpl,
        provider=high_llm,
    )
    assert was_rw_hi is False
    assert critique_hi.hook_score == 9
    assert high_llm.passes_seen == ["writer", "critic"]
    assert usage_hi.cost_usd == pytest.approx(0.002, rel=1e-6)


@pytest.mark.parametrize(("scripts", "variants"), [(2, 5), (5, 2), (10, 1)])
def test_engine_b_n_by_m_variant_strategies_dry_run(
    tmp_path: Path, scripts: int, variants: int
) -> None:
    broll = tmp_path / "broll.mp4"
    broll.write_bytes(b"dummy-broll")
    tpl = load_niche_template(
        "templates/roblox_brainrot.json",
        scripts_override=scripts,
        variants_override=variants,
    )
    manifest, m_path = run_script_to_short(
        template=tpl,
        topic="Top 3 Roblox Obby Glitches",
        broll_path=broll,
        llm_provider=MockLLMProvider(),
        tts_provider=MockTTSProvider(),
        output_root=tmp_path / "out",
        dry_run=True,
    )
    assert m_path.exists()
    assert manifest.variant_strategy.label == f"{scripts}x{variants}"
    assert manifest.variant_strategy.total_expected_videos == scripts * variants
    assert manifest.cost_ledger.tts_char_count > 0


def test_engine_b_e2e_render_1080x1920_passes_qa_and_publish_dry_run(tmp_path: Path) -> None:
    # Generate a 10s synthetic 1280x720 B-roll clip via FFmpeg (Engine B loops it cleanly)
    broll = tmp_path / "broll_loop.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1280x720:rate=30:duration=10",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(broll),
        ],
        check=True,
    )

    out_dir = tmp_path / "out_b"
    rc = cli_main(
        [
            "generate-short",
            "--template",
            "templates/tech_ai.json",
            "--topic",
            "How Local AI Cuts Video Costs to Zero",
            "--broll",
            str(broll),
            "--scripts",
            "1",
            "--variants",
            "2",
            "--mock-llm",
            "--mock-tts",
            "--output-dir",
            str(out_dir),
            "--run-id",
            "engine_b_e2e",
        ]
    )
    assert rc == 0

    manifest_path = out_dir / "engine_b_e2e" / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["variant_strategy"]["label"] == "1x2"
    assert manifest["variant_strategy"]["total_qa_passed"] == 2
    assert manifest["commercial_validation_gates"]["finished"] is True
    assert manifest["cost_ledger"]["tts_char_count"] > 100
    assert len(manifest["videos"]) == 2
    for v in manifest["videos"]:
        assert v["qa"]["passed"] is True
        assert v["qa"]["checks"]["resolution"]["value"] == "1080x1920"
        assert v["qa"]["checks"]["video_codec"]["value"] == "h264"
        assert v["qa"]["checks"]["audio_codec"]["value"] == "aac"
        assert v["qa"]["checks"]["audio_non_silent"]["passed"] is True
        assert v["qa"]["checks"]["no_blank_frames"]["passed"] is True

    # Confirm manifest flows directly into Goal 2 publisher dry-run with disclosures intact
    pub_report = publish_from_manifest(
        manifest_path=manifest_path,
        platform="youtube",
        approve=False,
        dry_run=True,
        db_path=tmp_path / "pub.db",
    )
    assert all(r.status == "dry_run" for r in pub_report.results)
