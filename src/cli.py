"""CLI entrypoint: python -m src.cli <run|generate-short|generate-physics|publish|research|serve|critique|analyze-channel> ..."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config import ResourceConfig, load_campaign_config
from src.engines.physics_2d import generate_physics_video
from src.engines.script_to_short import load_niche_template, run_script_to_short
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
    gen_p.add_argument("--duration", type=float, default=35.0, help="Target max video duration in seconds (default: 35.0)")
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

    # ---- Subcommand 7: critique (Multimodal Gemini Video Critic) ----
    crt_p = sub.add_parser(
        "critique",
        help="Run reference-anchored multimodal Gemini video critic on every video in manifest.json",
    )
    crt_p.add_argument("--manifest", required=True, help="Path to output/<run_id>/manifest.json")
    crt_p.add_argument("--references-dir", default=None, help="Optional directory of up to 3 reference .mp4 videos (e.g. references/<niche>)")
    crt_p.add_argument("--model", default="gemini-helium", help="Gemini multimodal model name (default: gemini-helium)")
    crt_p.add_argument("--db-path", default=str(DEFAULT_DB_PATH), help="SQLite WAL database path (default: data/content.db)")
    crt_p.add_argument("--mock-critic", action="store_true", help="Use offline deterministic MockVideoCritic ($0)")

    # ---- Subcommand 8: analyze-channel (Reusable Quantitative Video Style Analysis) ----
    ana_p = sub.add_parser(
        "analyze-channel",
        help="Run reusable native-frame quantitative video style analysis on a YouTube Shorts channel or local directory",
    )
    ana_p.add_argument("--url", default=None, help="YouTube channel or Shorts URL (e.g. https://www.youtube.com/@clippingmaniaa/shorts)")
    ana_p.add_argument("--slug", required=True, help="Output folder slug under analysis/<slug>/ (e.g. clippingmaniaa)")
    ana_p.add_argument("--popular", type=int, default=15, help="Number of most popular Shorts to collect (default: 15)")
    ana_p.add_argument("--recent", type=int, default=5, help="Number of most recent Shorts to collect (default: 5)")
    ana_p.add_argument("--local-dir", default=None, help="Optional offline directory of .mp4 files")
    ana_p.add_argument("--output-dir", default="analysis", help="Output directory for rulebook/report/context (default: analysis)")
    ana_p.add_argument("--dataset-dir", default=None, help="Optional dataset cache directory (default: reference_datasets/<slug>)")
    ana_p.add_argument("--sleep-interval", type=float, default=2.0, help="Polite yt-dlp sleep interval in seconds (default: 2.0)")
    ana_p.add_argument("--whisper-model", default="base", help="faster-whisper CPU model size (default: base)")
    ana_p.add_argument("--skip-whisper", action="store_true", help="Skip Whisper transcription (use sidecar captions if present)")
    ana_p.add_argument("--force", action="store_true", help="Re-analyze videos even if cached per-video JSON metrics exist")
    ana_p.add_argument(
        "--format-profile",
        choices=["auto", "clipping", "generic"],
        default="auto",
        help="Rulebook comparison profile: auto, clipping (includes Engine A upgrade spec), or generic",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "run":
            return _run_command(args)

        if args.command == "analyze-channel":
            from src.analysis.runner import analyze_channel

            if not args.url and not args.local_dir:
                raise ValueError("analyze-channel requires either --url or --local-dir.")

            manifest, records, rulebook, rb_path, rp_path, cx_path = analyze_channel(
                slug=args.slug,
                url=args.url,
                local_dir=Path(args.local_dir) if args.local_dir else None,
                popular_count=args.popular,
                recent_count=args.recent,
                output_dir=Path(args.output_dir),
                dataset_dir=Path(args.dataset_dir) if args.dataset_dir else None,
                sleep_interval=args.sleep_interval,
                whisper_model=args.whisper_model,
                skip_whisper=bool(args.skip_whisper),
                force=bool(args.force),
                format_profile=args.format_profile,
            )
            ss = rulebook["verified_quantitative"]["sample_summary"]
            print("=" * 72)
            print(f"BRAIN CONTENT DIVISION — CHANNEL STYLE ANALYSIS ({args.slug})")
            print("=" * 72)
            print(f"Source:            {args.url or args.local_dir}")
            print(f"Videos Processed:  {ss['videos_processed']} / {ss['videos_in_manifest']} (popular={ss['popular_processed']}, recent={ss['recent_processed']})")
            print(f"Native Frames:     {ss['total_native_frames_processed']:,}")
            print(f"Access Limited:    {ss['access_limited']}")
            if ss.get("access_note"):
                print(f"Access Note:       {ss['access_note']}")
            print(f"Rulebook JSON:     {rb_path}")
            print(f"Report MD:         {rp_path}")
            print(f"Context MD:        {cx_path}")
            print("=" * 72)
            return 0

        if args.command == "critique":
            from src.review.video_critic import (
                GeminiVideoCritic,
                MockVideoCritic,
                VideoCriticProvider,
                critique_manifest,
            )

            critic: VideoCriticProvider = (
                MockVideoCritic() if args.mock_critic else GeminiVideoCritic(model=args.model)
            )
            results = critique_manifest(
                manifest_path=Path(args.manifest),
                critic=critic,
                references_dir=Path(args.references_dir) if args.references_dir else None,
                db_path=Path(args.db_path),
            )
            print("=" * 72)
            print("BRAIN CONTENT DIVISION — MULTIMODAL VIDEO CRITIC REPORT")
            print("=" * 72)
            print(f"Manifest:   {args.manifest}")
            print(f"Model:      {critic.model_name}")
            print(f"Evaluated:  {len(results)} video(s)")
            for c in results:
                uncal = " [UNCALIBRATED: 0 refs]" if c.uncalibrated_no_references else f" [{c.reference_count} refs]"
                print(
                    f"  - {c.video_id} [{c.verdict}] overall={c.overall_score:.1f} "
                    f"(hook={c.hook_score:.1f} frame={c.framing_score:.1f} cap={c.caption_score:.1f} "
                    f"pace={c.pacing_score:.1f} aud={c.audio_score:.1f}) "
                    f"cost=${c.estimated_cost_usd:.5f}{uncal}"
                )
            print("=" * 72)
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
    except (ValueError, RuntimeError, FileNotFoundError, OSError) as exc:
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
