"""CLI entrypoint: python -m src.cli <run|generate-short|generate-physics|publish|research|serve> ..."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.campaigns.registry import (
    CampaignEligibilityError,
    CampaignRegistry,
    CommercialCampaign,
)
from src.config import FramingMode, Platform, ResourceConfig, load_campaign_config
from src.engines.physics_2d import generate_physics_video
from src.engines.script_to_short import load_niche_template, run_script_to_short
from src.health import check_host_health
from src.models import RunManifest
from src.pipeline import run_pipeline
from src.providers.base import LLMProvider
from src.providers.deepseek import DeepSeekProvider
from src.providers.mock import MockLLMProvider
from src.publish.ledger import DEFAULT_DB_PATH
from src.publish.service import PublishBatchReport, publish_from_manifest
from src.renderers.ffmpeg_renderer import FFmpegRenderer
from src.research.reel_inbox import import_reel_inbox
from src.research.youtube_outliers import load_research_config, run_outlier_research
from src.tts.base import TTSProvider
from src.tts.gcp_tts import GoogleCloudTTSProvider
from src.tts.mock import MockTTSProvider
from src.tts.piper import PiperTTSProvider


def _format_summary(manifest: RunManifest, manifest_path: Path) -> str:
    vs = manifest.variant_strategy
    cl = manifest.cost_ledger
    gates = manifest.commercial_validation_gates

    if manifest.renderer_name.startswith("engine_b_"):
        banner_title = "BRAIN CONTENT DIVISION — ENGINE B (SCRIPT-TO-SHORT) RUN SUMMARY"
    elif manifest.renderer_name.startswith("engine_c_"):
        banner_title = "BRAIN CONTENT DIVISION — ENGINE C (2D PHYSICS) RUN SUMMARY"
    else:
        banner_title = "BRAIN CONTENT DIVISION — ENGINE A (STAGE A+B) RUN SUMMARY"

    tts_part = (
        f" | tts=${cl.tts_cost_usd:.6f} ({cl.tts_char_count} chars)"
        if cl.tts_provider
        else ""
    )

    lines = [
        "=" * 72,
        banner_title,
        "=" * 72,
        f"Run ID:            {manifest.run_id}",
        f"Campaign:          {manifest.campaign['campaign_name']} ({manifest.campaign['platform']})",
        f"Strategy:          {vs.label} ({vs.num_clips} clips x {vs.variants_per_clip} variants = {vs.total_expected_videos} videos)",
        f"Mode:              {'DRY RUN (no video render)' if manifest.dry_run else 'FULL RENDER'}",
        f"Transcript Source: {manifest.transcript_source}",
        f"Renderer:          {manifest.renderer_name}",
        f"LLM Provider:      {cl.llm_provider} ({cl.llm_model})",
        *( [f"TTS Provider:      {cl.tts_provider}"] if cl.tts_provider else [] ),
        "-" * 72,
        f"Videos Rendered:   {vs.total_rendered_videos} / {vs.total_expected_videos}",
        f"QA Passed:         {vs.total_qa_passed} / {vs.total_rendered_videos}",
        f"Render Time:       total={cl.total_render_duration_sec:.2f}s | avg={cl.avg_render_duration_sec:.2f}s/video",
        "-" * 72,
        f"Tokens:            in={cl.input_tokens} | out={cl.output_tokens} | cached={cl.cached_tokens} | total={cl.total_tokens}",
        f"Cost Ledger (USD): llm=${cl.llm_cost_usd:.6f} | transcribe=${cl.transcription_cost_usd:.6f}"
        f"{tts_part} | total=${cl.total_cost_usd:.6f} | per_video=${cl.cost_per_video_usd:.6f}",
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


def _format_publish_summary(report: PublishBatchReport) -> str:
    mode_label = "DRY RUN (no live API calls)" if report.dry_run else "LIVE APPROVED"
    lines = [
        "=" * 72,
        "BRAIN CONTENT DIVISION — SCHEDULED PUBLISHING REPORT",
        "=" * 72,
        f"Run ID:            {report.run_id}",
        f"Platform:          {report.platform}",
        f"Mode:              {mode_label}",
        f"Manifest:          {report.manifest_path}",
        f"Published Gate:    {'UPDATED -> True' if report.manifest_published_gate_updated else 'unchanged'}",
        f"Total Processed:   {len(report.results)} | Live Success: {report.live_success_count} | Failed/Rejected: {report.failed_or_rejected_count}",
        "-" * 72,
    ]
    for r in report.results:
        post_part = f" | post_id={r.platform_post_id}" if r.platform_post_id else ""
        sched_part = f" | schedule={r.scheduled_at}" if r.scheduled_at else ""
        lines.append(f"  - {r.video_id} [{r.status.upper()}]{post_part}{sched_part}")
        if r.error:
            lines.append(f"      ! ERROR: {r.error}")
        for w in r.warnings:
            lines.append(f"      * WARN:  {w}")
        for hf in r.handoff_files:
            lines.append(f"      > HANDOFF: {hf}")
    lines.append("=" * 72)
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Brain Content Division — Engines A/B/C, Official Publishing, Outlier Research & Control Room",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- Subcommand 1: run (Engine A Stage A+B) ----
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

    # ---- Subcommand 2: publish (Goal 2 Part 1) ----
    pub_p = sub.add_parser(
        "publish",
        help="Schedule or publish QA-passed videos from manifest.json via official APIs (defaults to --dry-run)",
    )
    pub_p.add_argument("--manifest", required=True, help="Path to output/<run_id>/manifest.json")
    pub_p.add_argument(
        "--platform",
        required=True,
        choices=["youtube", "instagram", "facebook", "tiktok"],
        help="Target publishing platform",
    )
    pub_p.add_argument(
        "--schedule-at",
        default=None,
        help="Optional future ISO-8601 UTC timestamp (e.g. 2026-12-25T15:00:00Z)",
    )
    pub_p.add_argument(
        "--trial-reel",
        action="store_true",
        help="Enable Instagram Trial Reels (falls back to manual handoff packet if ineligible)",
    )
    pub_p.add_argument(
        "--post-mode",
        choices=["direct", "inbox"],
        default="direct",
        help="TikTok Content Posting API mode: direct (audited apps) or inbox (Drafts/Inbox)",
    )
    pub_p.add_argument(
        "--media-base-url",
        default=None,
        help="Public HTTPS base URL where rendered videos are hosted (for Instagram Reels API)",
    )
    pub_p.add_argument(
        "--db-path",
        default=str(DEFAULT_DB_PATH),
        help="SQLite WAL publication ledger path (default: data/content.db)",
    )
    pub_p.add_argument(
        "--video-id",
        action="append",
        dest="video_ids",
        default=None,
        help="Optional specific video_id(s) from manifest to publish (repeatable)",
    )
    approval_grp = pub_p.add_mutually_exclusive_group()
    approval_grp.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate QA, disclosures, and payloads without making live API calls (default)",
    )
    approval_grp.add_argument(
        "--approve",
        action="store_true",
        default=False,
        help="Explicitly approve live publishing API calls after QA & disclosure checks pass",
    )

    # ---- Subcommand 3: research (Goal 2 Part 2) ----
    res_p = sub.add_parser(
        "research",
        help="YouTube Shorts outlier research engine & Reel Inbox reference importer",
    )
    res_sub = res_p.add_subparsers(dest="research_command", required=True)

    out_p = res_sub.add_parser("outliers", help="Run YouTube Shorts account-normalized outlier tracker")
    out_p.add_argument("--config", required=True, help="Path to research_configs/<niche>.json")
    out_p.add_argument(
        "--output-dir",
        default="output/research",
        help="Output directory for JSON and Markdown outlier reports (default: output/research)",
    )
    out_p.add_argument(
        "--mock-api",
        action="store_true",
        help="Run offline with deterministic synthetic multi-channel data (no YOUTUBE_API_KEY needed)",
    )

    imp_p = res_sub.add_parser(
        "import-reels",
        help="Import locally exported Reel Inbox JSON/Markdown files as untrusted reference data",
    )
    imp_p.add_argument("--input", required=True, help="Path to local Reel Inbox .json or .md export")
    imp_p.add_argument(
        "--db-path",
        default=str(DEFAULT_DB_PATH),
        help="SQLite WAL database path (default: data/content.db)",
    )

    # ---- Subcommand 4: generate-short (Goal 3 Engine B) ----
    gen_s = sub.add_parser(
        "generate-short",
        help="Engine B: Faceless Script-to-Short Factory (2-pass Writer+Critic + commercial-safe TTS)",
    )
    gen_s.add_argument("--template", required=True, help="Path to niche template JSON (e.g. templates/tech_ai.json)")
    gen_s.add_argument("--topic", required=True, help="Topic/angle for the faceless short script(s)")
    gen_s.add_argument("--broll", required=True, help="Path to B-roll .mp4 file or directory of .mp4 files")
    gen_s.add_argument("--output-dir", default="output", help="Base output directory (default: output)")
    gen_s.add_argument("--scripts", type=int, default=None, help="Override template num_scripts (N)")
    gen_s.add_argument("--variants", type=int, default=None, help="Override template variants_per_script (M)")
    gen_s.add_argument("--mock-llm", action="store_true", help="Use offline deterministic MockLLMProvider ($0)")
    gen_s.add_argument("--mock-tts", action="store_true", help="Use offline FFmpeg MockTTSProvider ($0)")
    gen_s.add_argument(
        "--tts-provider",
        choices=["piper", "gcp", "mock"],
        default="piper",
        help="Commercial-safe TTS provider (default: piper; overridden by --mock-tts)",
    )
    gen_s.add_argument("--piper-model", default=None, help="Path to Piper .onnx voice model (or set PIPER_VOICE_MODEL)")
    gen_s.add_argument("--gcp-voice", default="en-US-Neural2-J", help="Google Cloud TTS voice name (Neural2/Chirp)")
    gen_s.add_argument("--deepseek-model", default="deepseek-chat", help="DeepSeek model name (default: deepseek-chat)")
    gen_s.add_argument("--dry-run", action="store_true", help="Run scripts, TTS, subtitles, and manifest without rendering .mp4")
    gen_s.add_argument("--cpu-slots", type=int, default=None, help="Override local_cpu_slots concurrency (default: 1)")
    gen_s.add_argument("--vaapi", action="store_true", default=None, help="Attempt Intel QuickSync h264_vaapi before libx264 fallback")
    gen_s.add_argument("--no-nice", action="store_true", help="Disable nice -n 19 wrapper on FFmpeg")
    gen_s.add_argument("--run-id", default=None, help="Optional explicit run ID")

    # ---- Subcommand 5: generate-physics (Goal 3 Engine C) ----
    gen_p = sub.add_parser(
        "generate-physics",
        help="Engine C: Zero-Cost 2D Python Physics Challenge Generator ($0 AI tokens)",
    )
    gen_p.add_argument(
        "--format",
        required=True,
        choices=["shrinking_ring_escape", "marble_survival_race"],
        help="2D physics challenge format",
    )
    gen_p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    gen_p.add_argument("--duration", type=float, default=28.0, help="Target video duration in seconds (default: 28.0)")
    gen_p.add_argument("--hook-text", default=None, help="Optional custom top hook title card text")
    gen_p.add_argument("--output-dir", default="output", help="Base output directory (default: output)")
    gen_p.add_argument("--no-nice", action="store_true", help="Disable nice -n 19 wrapper on FFmpeg")
    gen_p.add_argument("--run-id", default=None, help="Optional explicit run ID")

    # ---- Subcommand 6: serve (Goal 4 Tailscale Web Review Gallery) ----
    srv_p = sub.add_parser(
        "serve",
        help="Start the lightweight Tailscale web review gallery, approval queue, and cost/gate dashboard",
    )
    srv_p.add_argument("--output-dir", default="output", help="Directory containing run manifests and videos (default: output)")
    srv_p.add_argument("--db-path", default=str(DEFAULT_DB_PATH), help="SQLite WAL database path (default: data/content.db)")
    srv_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1; pass Tailscale IP for remote phone review)")
    srv_p.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")

    # ---- Subcommand 7: campaigns (Commercial Campaign Registry & Eligibility Tracker) ----
    camp_p = sub.add_parser(
        "campaigns",
        help="Manage commercial campaigns, eligibility gates, and Engine A config exports",
    )
    camp_sub = camp_p.add_subparsers(dest="campaigns_command", required=True)

    c_add = camp_sub.add_parser("add", help="Add or update a commercial campaign in SQLite")
    c_add.add_argument("--id", dest="campaign_id", default="", help="Optional slug ID (auto-derived from --name if omitted)")
    c_add.add_argument("--name", required=True, help="Campaign display name")
    c_add.add_argument("--platform", default="whop", help="Commercial platform (e.g. whop, direct)")
    c_add.add_argument("--brand", default="", help="Sponsor or brand name")
    elig_grp = c_add.add_mutually_exclusive_group()
    elig_grp.add_argument("--eligible", dest="eligible", action="store_true", default=True, help="Mark campaign eligible (default)")
    elig_grp.add_argument("--ineligible", dest="eligible", action="store_false", help="Mark campaign ineligible")
    c_add.add_argument("--eligibility-notes", default="", help="Eligibility rules or rejection rationale")
    c_add.add_argument(
        "--payout-model",
        choices=["per_1k_views", "fixed_per_video", "affiliate"],
        default="per_1k_views",
        help="Payout structure",
    )
    c_add.add_argument("--payout-rate-usd", type=float, default=0.0, help="Rate in USD")
    c_add.add_argument("--max-payout-usd", type=float, default=0.0, help="Max payout cap in USD")
    c_add.add_argument("--remaining-budget-usd", type=float, default=0.0, help="Remaining campaign budget in USD")
    c_add.add_argument("--deadline-utc", default="", help="Optional ISO-8601 UTC deadline")
    c_add.add_argument("--min-duration", type=float, default=25.0, help="Minimum clip duration in seconds (default: 25)")
    c_add.add_argument("--max-duration", type=float, default=55.0, help="Maximum clip duration in seconds (default: 55)")
    c_add.add_argument("--disclosures", default="", help="Comma-separated required disclosures (e.g. '#ad,Paid partnership')")
    c_add.add_argument("--authorized-sources", default="", help="Comma-separated authorized source URLs or channel IDs")
    c_add.add_argument(
        "--status",
        choices=["active", "paused", "closed", "ineligible"],
        default="active",
        help="Campaign lifecycle status",
    )
    c_add.add_argument("--priority-score", type=float, default=0.0, help="Numeric priority score (higher appears first)")
    c_add.add_argument("--db-path", default=str(DEFAULT_DB_PATH), help="SQLite WAL database path (default: data/content.db)")

    c_list = camp_sub.add_parser("list", help="List commercial campaigns from SQLite")
    c_list.add_argument("--eligible-only", action="store_true", help="Show only eligible campaigns")
    c_list.add_argument(
        "--status",
        choices=["active", "paused", "closed", "ineligible"],
        default=None,
        help="Filter by lifecycle status",
    )
    c_list.add_argument("--json", dest="as_json", action="store_true", help="Print JSON array")
    c_list.add_argument("--db-path", default=str(DEFAULT_DB_PATH), help="SQLite WAL database path (default: data/content.db)")

    c_exp = camp_sub.add_parser("export-config", help="Export an Engine A CampaignConfig JSON from a DB campaign")
    c_exp.add_argument("--id", dest="campaign_id", required=True, help="Campaign ID to export")
    c_exp.add_argument("--out", required=True, help="Destination JSON path (e.g. campaigns/<slug>.json)")
    c_exp.add_argument("--force", action="store_true", help="Override eligibility/status gate with a warning")
    c_exp.add_argument(
        "--target-platform",
        choices=[p.value for p in Platform],
        default=Platform.YOUTUBE_SHORTS.value,
        help="Target short-form video platform (default: youtube_shorts)",
    )
    c_exp.add_argument(
        "--framing-mode",
        choices=[m.value for m in FramingMode],
        default=FramingMode.PODCAST_SMART.value,
        help="Framing mode for exported Engine A config (default: podcast_smart)",
    )
    c_exp.add_argument("--clips", type=int, default=5, help="num_clips in exported config (default: 5)")
    c_exp.add_argument("--variants", type=int, default=2, help="variants_per_clip in exported config (default: 2)")
    c_exp.add_argument("--db-path", default=str(DEFAULT_DB_PATH), help="SQLite WAL database path (default: data/content.db)")

    # ---- Subcommand 8: health (Dell Pre-Render Host Health Guard) ----
    hlth_p = sub.add_parser(
        "health",
        help="Run lightweight Linux pre-render host health check (disk, RAM, CPU temperature)",
    )
    hlth_p.add_argument("--output-dir", default="output", help="Output directory to check disk space on (default: output)")
    hlth_p.add_argument("--min-disk-gb", type=float, default=10.0, help="Minimum free disk space in GB (default: 10.0)")
    hlth_p.add_argument("--min-ram-gb", type=float, default=2.0, help="Minimum available RAM in GB (default: 2.0)")
    hlth_p.add_argument("--warn-temp-c", type=float, default=80.0, help="CPU warning temperature in Celsius (default: 80.0)")
    hlth_p.add_argument("--block-temp-c", type=float, default=90.0, help="CPU render-block temperature in Celsius (default: 90.0)")
    hlth_p.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "run":
            return _run_command(args)

        if args.command == "health":
            rep = check_host_health(
                output_dir=Path(args.output_dir),
                min_disk_gb=args.min_disk_gb,
                min_ram_gb=args.min_ram_gb,
                warn_temp_c=args.warn_temp_c,
                block_temp_c=args.block_temp_c,
            )
            if args.as_json:
                print(json.dumps(rep.to_dict(), indent=2))
            else:
                ram_str = (
                    f"{rep.ram_available_gb:.2f}/{rep.ram_total_gb:.2f} GB"
                    if rep.ram_available_gb is not None and rep.ram_total_gb is not None
                    else "unavailable"
                )
                temp_str = f"{rep.cpu_temp_c:.1f}C ({rep.cpu_temp_status})" if rep.cpu_temp_c is not None else "unavailable"
                print(f"Host Health: {rep.status.upper()} (can_render={rep.can_render})")
                print(f"  Disk ({rep.output_dir}): {rep.disk_free_gb:.2f}/{rep.disk_total_gb:.2f} GB free (min {rep.min_disk_gb:.1f} GB)")
                print(f"  RAM:        {ram_str} free (min {rep.min_ram_gb:.1f} GB)")
                print(f"  CPU Temp:   {temp_str} (warn {rep.warn_temp_c:.0f}C / block {rep.block_temp_c:.0f}C)")
                for w in rep.warnings:
                    print(f"  WARN:  {w}")
                for b in rep.blockers:
                    print(f"  BLOCK: {b}")
            return 0 if rep.can_render else 2

        if args.command == "campaigns":
            registry = CampaignRegistry(db_path=Path(args.db_path))
            if args.campaigns_command == "add":
                camp = CommercialCampaign(
                    campaign_id=args.campaign_id,
                    name=args.name,
                    platform=args.platform,
                    brand=args.brand,
                    eligible=bool(args.eligible),
                    eligibility_notes=args.eligibility_notes,
                    payout_model=args.payout_model,
                    payout_rate_usd=args.payout_rate_usd,
                    max_payout_usd=args.max_payout_usd,
                    remaining_budget_usd=args.remaining_budget_usd,
                    deadline_utc=args.deadline_utc,
                    min_duration_sec=args.min_duration,
                    max_duration_sec=args.max_duration,
                    required_disclosures=args.disclosures,
                    authorized_sources=args.authorized_sources,
                    status=args.status,
                    priority_score=args.priority_score,
                )
                saved = registry.upsert(camp)
                print(
                    f"Saved campaign '{saved.campaign_id}' ({saved.name}) | platform={saved.platform} "
                    f"| eligible={saved.eligible} | status={saved.status} | priority={saved.priority_score:.1f}"
                )
                return 0

            if args.campaigns_command == "list":
                items = registry.list(eligible_only=bool(args.eligible_only), status=args.status)
                if args.as_json:
                    print(json.dumps([c.model_dump(mode="json") for c in items], indent=2))
                else:
                    if not items:
                        print("No campaigns found.")
                    else:
                        for c in items:
                            elig_tag = "ELIGIBLE" if c.eligible else "INELIGIBLE"
                            print(
                                f"- {c.campaign_id} [{elig_tag} | {c.status.upper()}] {c.name} "
                                f"({c.platform}/{c.brand or 'n/a'}) | {c.payout_model} ${c.payout_rate_usd:.2f} "
                                f"| budget=${c.remaining_budget_usd:.2f} | prio={c.priority_score:.1f}"
                            )
                return 0

            if args.campaigns_command == "export-config":
                cfg, dest, warnings = registry.export_engine_a_config(
                    campaign_id=args.campaign_id,
                    out_path=Path(args.out),
                    force=bool(args.force),
                    target_platform=Platform(args.target_platform),
                    framing_mode=FramingMode(args.framing_mode),
                    num_clips=args.clips,
                    variants_per_clip=args.variants,
                )
                for w in warnings:
                    print(f"WARNING: {w}", file=sys.stderr)
                print(f"Exported Engine A CampaignConfig for '{cfg.campaign_name}' -> {dest}")
                return 0

        if args.command == "serve":
            import os
            import uvicorn
            from src.web.app import create_app

            if not (1 <= args.port <= 65535):
                raise ValueError(f"Invalid port {args.port}; must be between 1 and 65535.")
            token_set = bool(os.environ.get("BRAIN_UI_TOKEN", "").strip())
            if args.host in {"0.0.0.0", "::"}:
                print(
                    "WARNING: Binding to 0.0.0.0 exposes the review UI on all interfaces. "
                    "Prefer binding to 127.0.0.1 or your specific Tailscale IP (e.g. --host 100.73.120.42) "
                    "and set BRAIN_UI_TOKEN.",
                    file=sys.stderr,
                )
            elif args.host not in {"127.0.0.1", "localhost", "::1"} and not token_set:
                print(
                    f"WARNING: Binding to non-loopback host {args.host} without BRAIN_UI_TOKEN set. "
                    "Set BRAIN_UI_TOKEN to require authentication for remote review.",
                    file=sys.stderr,
                )
            app = create_app(output_dir=Path(args.output_dir), db_path=Path(args.db_path))
            uvicorn.run(app, host=args.host, port=args.port, log_level="info", server_header=False)
            return 0

        if args.command == "generate-short":
            template = load_niche_template(
                args.template,
                scripts_override=args.scripts,
                variants_override=args.variants,
                cpu_slots_override=args.cpu_slots,
                prefer_vaapi_override=True if args.vaapi else None,
                use_nice_override=False if args.no_nice else None,
            )
            llm_provider: LLMProvider = (
                MockLLMProvider() if args.mock_llm else DeepSeekProvider(model=args.deepseek_model)
            )
            tts_choice = "mock" if args.mock_tts else args.tts_provider
            tts_provider: TTSProvider
            if tts_choice == "mock":
                tts_provider = MockTTSProvider()
            elif tts_choice == "gcp":
                tts_provider = GoogleCloudTTSProvider(voice_name=args.gcp_voice)
            else:
                tts_provider = PiperTTSProvider(
                    model_path=args.piper_model,
                    use_nice=template.resources.use_nice,
                    nice_level=template.resources.nice_level,
                )
            manifest, manifest_path = run_script_to_short(
                template=template,
                topic=args.topic,
                broll_path=Path(args.broll),
                llm_provider=llm_provider,
                tts_provider=tts_provider,
                output_root=Path(args.output_dir),
                dry_run=bool(args.dry_run),
                run_id=args.run_id,
            )
            print(_format_summary(manifest, manifest_path))
            if not args.dry_run and not manifest.commercial_validation_gates.finished:
                return 2
            return 0

        if args.command == "generate-physics":
            res_cfg = ResourceConfig(use_nice=not bool(args.no_nice))
            manifest, manifest_path = generate_physics_video(
                physics_format=args.format,
                seed=args.seed,
                duration_sec=args.duration,
                hook_text=args.hook_text,
                output_root=Path(args.output_dir),
                resources=res_cfg,
                run_id=args.run_id,
            )
            print(_format_summary(manifest, manifest_path))
            if not manifest.commercial_validation_gates.finished:
                return 2
            return 0

        if args.command == "publish":
            # Default to dry-run unless --approve is explicitly passed
            effective_dry_run = not bool(args.approve)
            report = publish_from_manifest(
                manifest_path=Path(args.manifest),
                platform=args.platform,
                schedule_at=args.schedule_at,
                approve=bool(args.approve),
                dry_run=effective_dry_run,
                trial_reel=bool(args.trial_reel),
                post_mode=args.post_mode,
                media_base_url=args.media_base_url,
                video_ids=args.video_ids,
                db_path=Path(args.db_path),
            )
            print(_format_publish_summary(report))
            if report.failed_or_rejected_count > 0:
                return 2
            return 0

        if args.command == "research":
            if args.research_command == "outliers":
                cfg = load_research_config(args.config)
                report, json_path, md_path = run_outlier_research(
                    config=cfg,
                    output_dir=Path(args.output_dir),
                    mock_api=bool(args.mock_api),
                )
                print("=" * 72)
                print(f"YOUTUBE SHORTS OUTLIER RESEARCH — {report.niche_name}")
                print("=" * 72)
                print(
                    f"Quota Used:     {report.quota.units_used} / {report.quota.daily_quota_cap} units "
                    f"({report.quota.units_remaining} remaining)"
                )
                print(f"Channels:       {len(report.channel_baselines)} | Outliers: {len(report.outliers)}")
                print(f"JSON Report:    {json_path}")
                print(f"Markdown:       {md_path}")
                if report.outliers:
                    print("-" * 72)
                    for o in report.outliers[:5]:
                        print(f"  #{o.rank} [{o.outlier_score:.2f}x] {o.channel_title}: {o.title} ({o.view_count:,} views)")
                print("=" * 72)
                return 0

            if args.research_command == "import-reels":
                summary = import_reel_inbox(
                    input_path=Path(args.input),
                    db_path=Path(args.db_path),
                )
                print("=" * 72)
                print("REEL INBOX REFERENCE IMPORT COMPLETE")
                print("=" * 72)
                print(f"Input File:         {summary.input_path}")
                print(f"Trust Label:        {summary.trust_label}")
                print(f"Parsed Entries:     {summary.total_parsed}")
                print(f"Inserted New:       {summary.inserted_new}")
                print(f"Skipped Duplicates: {summary.skipped_duplicates}")
                print("=" * 72)
                return 0
    except (ValueError, KeyError, RuntimeError, FileNotFoundError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 1


def _run_command(args: argparse.Namespace) -> int:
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


if __name__ == "__main__":
    sys.exit(main())
