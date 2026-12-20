"""End-to-end Stage A+B Pipeline Orchestrator (Engine A)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from src.config import CampaignConfig
from src.ideate import generate_ideation_plan
from src.ingest import ingest_media, realign_clip_words_with_whisper
from src.manifest import build_run_manifest, write_manifest
from src.models import QAResult, RenderedVideoRecord, RunManifest
from src.providers.base import LLMProvider
from src.qa import run_qa_checks
from src.renderers.base import Renderer, RenderJob
from src.renderers.ffmpeg_renderer import FFmpegRenderer
from src.subtitles import write_ass_subtitles


def _make_run_id(campaign_name: str) -> str:
    slug = "".join(ch if ch.isalnum() else "_" for ch in campaign_name.lower()).strip("_")[:24]
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short_uid = uuid4().hex[:6]
    return f"{ts}_{slug}_{short_uid}"


def run_pipeline(
    *,
    input_source: str,
    campaign: CampaignConfig,
    provider: LLMProvider,
    renderer: Renderer | None = None,
    output_root: Path = Path("output"),
    dry_run: bool = False,
    run_id: str | None = None,
) -> tuple[RunManifest, Path]:
    """Execute Steps 1 through 5 and return (RunManifest, manifest_path)."""
    active_renderer: Renderer = renderer or FFmpegRenderer()
    resolved_run_id = run_id or _make_run_id(campaign.campaign_name)

    run_dir = Path(output_root).resolve() / resolved_run_id
    work_dir = run_dir / "_work"
    subtitles_dir = run_dir / "subtitles"
    videos_dir = run_dir / "videos"
    run_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Ingestion & Transcript
    ingested = ingest_media(input_source, work_dir=work_dir, resources=campaign.resources)

    # Save transcript snapshot for auditability
    (work_dir / "transcript.json").write_text(
        ingested.transcript.model_dump_json(indent=2), encoding="utf-8"
    )

    # Step 2: Moment Picker & Hook Variant Generator
    ideation = generate_ideation_plan(
        transcript=ingested.transcript,
        campaign=campaign,
        provider=provider,
    )
    (work_dir / "ideation_plan.json").write_text(
        ideation.plan.model_dump_json(indent=2), encoding="utf-8"
    )

    # Step 3A: Generate .ass subtitles & prepare RenderJobs
    should_realign = (
        campaign.realign_clip_captions
        and not dry_run
        and provider.provider_name != "mock"
        and ingested.transcript.source in {"sidecar_subtitles", "embedded_subtitles", "yt_dlp_subtitles"}
    )
    jobs: list[RenderJob] = []
    for clip in ideation.plan.clips:
        clip_sub_path = subtitles_dir / f"clip{clip.clip_index:02d}.ass"
        clip_words = ingested.transcript.words
        if should_realign:
            realigned = realign_clip_words_with_whisper(
                ingested.video_path,
                clip_start_sec=clip.start_sec,
                clip_end_sec=clip.end_sec,
                resources=campaign.resources,
            )
            if realigned:
                clip_words = realigned
        write_ass_subtitles(
            clip_sub_path,
            clip_words,
            clip_start_sec=clip.start_sec,
            clip_end_sec=clip.end_sec,
            platform=campaign.platform,
            caption_offset_ms=campaign.caption_offset_ms,
        )
        for variant in clip.variants:
            video_id = f"clip{clip.clip_index:02d}_v{variant.variant_index:02d}"
            out_mp4 = videos_dir / f"{video_id}.mp4"
            jobs.append(
                RenderJob(
                    video_id=video_id,
                    source_video=ingested.video_path,
                    output_path=out_mp4,
                    subtitle_path=clip_sub_path,
                    work_dir=work_dir,
                    clip=clip,
                    variant=variant,
                    campaign=campaign,
                )
            )

    # Step 3B + Step 4: Render & Deterministic QA (respecting local_cpu_slots concurrency)
    rendered_records: list[RenderedVideoRecord] = []
    if not dry_run:
        def _render_and_qa(job: RenderJob) -> RenderedVideoRecord:
            try:
                res = active_renderer.render_variant(job)
            except Exception as exc:  # record the failure; never lose the manifest/other videos
                return RenderedVideoRecord(
                    video_id=job.video_id,
                    clip_index=job.clip.clip_index,
                    variant_index=job.variant.variant_index,
                    hook_style=job.variant.hook_style,
                    hook_banner_text=job.variant.hook_banner_text,
                    opening_sfx=job.variant.opening_sfx,
                    visual_variation=job.variant.visual_variation,
                    start_sec=job.clip.start_sec,
                    end_sec=job.clip.end_sec,
                    duration_sec=job.clip.duration_sec,
                    title=job.variant.title,
                    caption=job.variant.caption,
                    hashtags=job.variant.hashtags,
                    output_path=str(job.output_path),
                    subtitle_path=str(job.subtitle_path),
                    encoder_used="none",
                    render_duration_sec=0.0,
                    file_size_bytes=0,
                    qa=QAResult(passed=False, errors=[f"render: {exc}"]),
                    render_error=str(exc)[:2000],
                )
            qa_res = run_qa_checks(res.output_path, campaign)
            return RenderedVideoRecord(
                video_id=job.video_id,
                clip_index=job.clip.clip_index,
                variant_index=job.variant.variant_index,
                hook_style=job.variant.hook_style,
                hook_banner_text=job.variant.hook_banner_text,
                opening_sfx=job.variant.opening_sfx,
                visual_variation=job.variant.visual_variation,
                start_sec=job.clip.start_sec,
                end_sec=job.clip.end_sec,
                duration_sec=job.clip.duration_sec,
                title=job.variant.title,
                caption=job.variant.caption,
                hashtags=job.variant.hashtags,
                output_path=str(res.output_path),
                subtitle_path=str(res.subtitle_path),
                encoder_used=res.encoder_used,
                render_duration_sec=res.render_duration_sec,
                file_size_bytes=res.file_size_bytes,
                qa=qa_res,
            )

        max_workers = max(1, campaign.resources.local_cpu_slots)
        if max_workers == 1:
            for job in jobs:
                rendered_records.append(_render_and_qa(job))
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {pool.submit(_render_and_qa, job): job.video_id for job in jobs}
                for fut in as_completed(futures):
                    rendered_records.append(fut.result())
            rendered_records.sort(key=lambda r: (r.clip_index, r.variant_index))

    # Step 5: Manifest, Cost Ledger & 6 Commercial Validation Gates
    manifest = build_run_manifest(
        run_id=resolved_run_id,
        input_source=input_source,
        resolved_video_path=ingested.video_path,
        transcript_source=ingested.transcript.source,
        transcription_cost_usd=ingested.transcript.cost_usd,
        renderer_name=active_renderer.renderer_name,
        campaign=campaign,
        llm_usage=ideation.usage,
        videos=rendered_records,
        dry_run=dry_run,
    )
    manifest_path = write_manifest(manifest, run_dir / "manifest.json")
    return manifest, manifest_path
