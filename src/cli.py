"""CLI entrypoint: python -m src.cli run --input ... --campaign ..."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config import load_campaign_config
from src.models import RunManifest
from src.pipeline import run_pipeline
from src.providers.base import LLMProvider
from src.providers.deepseek import DeepSeekProvider
from src.providers.mock import MockLLMProvider
from src.renderers.ffmpeg_renderer import FFmpegRenderer


def _format_summary(manifest: RunManifest, manifest_path: Path) -> str:
    vs = manifest.variant_strategy
    cl = manifest.cost_ledger
    gates = manifest.commercial_validation_gates

    lines = [
        "=" * 72,
        "BRAIN CONTENT DIVISION — ENGINE A (STAGE A+B) RUN SUMMARY",
        "=" * 72,
        f"Run ID:            {manifest.run_id}",
        f"Campaign:          {manifest.campaign['campaign_name']} ({manifest.campaign['platform']})",
        f"Strategy:          {vs.label} ({vs.num_clips} clips x {vs.variants_per_clip} variants = {vs.total_expected_videos} videos)",
        f"Mode:              {'DRY RUN (no video render)' if manifest.dry_run else 'FULL RENDER'}",
        f"Transcript Source: {manifest.transcript_source}",
        f"Renderer:          {manifest.renderer_name}",
        f"LLM Provider:      {cl.llm_provider} ({cl.llm_model})",
        "-" * 72,
        f"Videos Rendered:   {vs.total_rendered_videos} / {vs.total_expected_videos}",
        f"QA Passed:         {vs.total_qa_passed} / {vs.total_rendered_videos}",
        f"Render Time:       total={cl.total_render_duration_sec:.2f}s | avg={cl.avg_render_duration_sec:.2f}s/video",
        "-" * 72,
        f"Tokens:            in={cl.input_tokens} | out={cl.output_tokens} | cached={cl.cached_tokens} | total={cl.total_tokens}",
        f"Cost Ledger (USD): llm=${cl.llm_cost_usd:.6f} | transcribe=${cl.transcription_cost_usd:.6f} | "
        f"total=${cl.total_cost_usd:.6f} | per_video=${cl.cost_per_video_usd:.6f}",
        "-" * 72,
        "Commercial Validation Gates:",
        f"  [1] finished:            {gates.finished}",
        f"  [2] published:           {gates.published}",
        f"  [3] accepted:            {gates.accepted}",
        f"  [4] paid:                {gates.paid}",
        f"  [5] profitable_batch:    {gates.profitable_batch}",
        f"  [6] repeated_profitable: {gates.repeated_profitable}",
        "-" * 72,
        f"Manifest:          {manifest_path}",
        "=" * 72,
    ]
    if manifest.videos:
        lines.append("Per-Video Results:")
        for v in manifest.videos:
            status = "PASS" if v.qa.passed else "FAIL"
            lines.append(
                f"  - {v.video_id} [{status}] {v.duration_sec:.1f}s | {v.hook_style} | "
                f"{v.encoder_used} | {v.render_duration_sec:.2f}s | {v.file_size_bytes // 1024} KB"
            )
            if not v.qa.passed:
                for err in v.qa.errors:
                    lines.append(f"      ! {err}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Brain Content Division — Engine A: Paid Commercial Auto-Clipper & Variant Generator",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run the full auto-clipper & variant generator pipeline")
    run_p.add_argument("--input", required=True, help="Path to local .mp4 video or remote URL (yt-dlp)")
    run_p.add_argument("--campaign", required=True, help="Path to campaign JSON file (e.g. campaigns/streamer_split_2x5.json)")
    run_p.add_argument("--output-dir", default="output", help="Base output directory (default: output)")
    run_p.add_argument("--mock-llm", action="store_true", help="Use offline deterministic MockLLMProvider ($0)")
    run_p.add_argument("--dry-run", action="store_true", help="Run ingestion, ideation, subtitles, and manifest without rendering .mp4 files")
    run_p.add_argument("--clips", type=int, default=None, help="Override campaign num_clips")
    run_p.add_argument("--variants", type=int, default=None, help="Override campaign variants_per_clip")
    run_p.add_argument("--cpu-slots", type=int, default=None, help="Override local_cpu_slots concurrency (default: 1)")
    run_p.add_argument("--vaapi", action="store_true", default=None, help="Attempt Intel QuickSync h264_vaapi before libx264 fallback")
    run_p.add_argument("--no-nice", action="store_true", help="Disable nice -n 19 wrapper on FFmpeg")
    run_p.add_argument("--deepseek-model", default="deepseek-chat", help="DeepSeek model name (default: deepseek-chat)")
    run_p.add_argument("--run-id", default=None, help="Optional explicit run ID")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        campaign = load_campaign_config(
            args.campaign,
            clips_override=args.clips,
            variants_override=args.variants,
            cpu_slots_override=args.cpu_slots,
            prefer_vaapi_override=True if args.vaapi else None,
            use_nice_override=False if args.no_nice else None,
        )

        provider: LLMProvider
        if args.mock_llm:
            provider = MockLLMProvider()
        else:
            provider = DeepSeekProvider(model=args.deepseek_model)

        manifest, manifest_path = run_pipeline(
            input_source=args.input,
            campaign=campaign,
            provider=provider,
            renderer=FFmpegRenderer(),
            output_root=Path(args.output_dir),
            dry_run=args.dry_run,
            run_id=args.run_id,
        )
        print(_format_summary(manifest, manifest_path))
        if not args.dry_run and not manifest.commercial_validation_gates.finished:
            return 2
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
