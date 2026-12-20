"""Step 5 — Run Manifest, Cost Ledger & 6 Commercial Validation Gates."""

from __future__ import annotations

from pathlib import Path

from src.config import CampaignConfig
from src.models import (
    CommercialValidationGates,
    CostLedger,
    LLMUsage,
    RenderedVideoRecord,
    RunManifest,
    VariantStrategySummary,
)


def build_run_manifest(
    *,
    run_id: str,
    input_source: str,
    resolved_video_path: Path,
    transcript_source: str,
    transcription_cost_usd: float,
    renderer_name: str,
    campaign: CampaignConfig,
    llm_usage: LLMUsage,
    videos: list[RenderedVideoRecord],
    dry_run: bool = False,
    tts_provider: str | None = None,
    tts_char_count: int = 0,
    tts_cost_usd: float = 0.0,
) -> RunManifest:
    """Assemble the complete RunManifest with measured costs, render timings, and 6 commercial gates."""
    total_expected = campaign.total_expected_videos
    total_rendered = sum(1 for v in videos if v.render_error is None)
    total_qa_passed = sum(1 for v in videos if v.qa.passed)

    total_render_sec = round(sum(v.render_duration_sec for v in videos), 3)
    avg_render_sec = round(total_render_sec / total_rendered, 3) if total_rendered > 0 else 0.0

    total_cost_usd = round(llm_usage.cost_usd + transcription_cost_usd + tts_cost_usd, 8)
    cost_per_video_usd = (
        round(total_cost_usd / total_rendered, 8) if total_rendered > 0 else 0.0
    )

    cost_ledger = CostLedger(
        llm_provider=llm_usage.provider,
        llm_model=llm_usage.model,
        input_tokens=llm_usage.input_tokens,
        output_tokens=llm_usage.output_tokens,
        cached_tokens=llm_usage.cached_tokens,
        total_tokens=llm_usage.total_tokens,
        llm_cost_usd=round(llm_usage.cost_usd, 8),
        transcription_cost_usd=round(transcription_cost_usd, 8),
        tts_provider=tts_provider,
        tts_char_count=tts_char_count,
        tts_cost_usd=round(tts_cost_usd, 8),
        total_cost_usd=total_cost_usd,
        cost_per_video_usd=cost_per_video_usd,
        total_render_duration_sec=total_render_sec,
        avg_render_duration_sec=avg_render_sec,
    )

    strategy = VariantStrategySummary(
        num_clips=campaign.num_clips,
        variants_per_clip=campaign.variants_per_clip,
        total_expected_videos=total_expected,
        total_rendered_videos=total_rendered,
        total_qa_passed=total_qa_passed,
        label=campaign.variant_strategy_label,
    )

    # Gate 1 ('finished') is true iff not a dry run, all expected videos rendered, and all passed QA.
    finished_gate = (
        not dry_run
        and total_rendered == total_expected
        and total_qa_passed == total_expected
    )
    gates = CommercialValidationGates(
        finished=finished_gate,
        published=False,
        accepted=False,
        paid=False,
        profitable_batch=False,
        repeated_profitable=False,
    )

    return RunManifest(
        run_id=run_id,
        input_source=input_source,
        resolved_video_path=str(resolved_video_path),
        transcript_source=transcript_source,
        renderer_name=renderer_name,
        dry_run=dry_run,
        campaign=campaign.model_dump(mode="json"),
        variant_strategy=strategy,
        videos=videos,
        cost_ledger=cost_ledger,
        commercial_validation_gates=gates,
    )


def write_manifest(manifest: RunManifest, output_path: Path) -> Path:
    """Persist RunManifest as formatted JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return output_path
