"""End-to-end orchestrator for reusable quantitative channel style analysis."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from PIL import Image

from src.analysis.audio_script import analyze_video_audio_script, load_whisper_model
from src.analysis.collector import collect_local_directory, collect_youtube_channel
from src.analysis.models import DatasetManifest, VideoAnalysisRecord
from src.analysis.rulebook import build_rulebook, write_rulebook_outputs
from src.analysis.vision import analyze_video_vision


def _save_compact_contact_sheet(src_path: Path, dst_path: Path, max_bytes: int = 600_000) -> None:
    """Copy contact sheet PNG to analysis dir, resizing down cleanly if > max_bytes."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if src_path.stat().st_size <= max_bytes:
        shutil.copy2(src_path, dst_path)
        return
    img = Image.open(src_path).convert("RGB")
    scale = 0.85
    while scale >= 0.35:
        w = max(200, int(img.width * scale))
        h = max(200, int(img.height * scale))
        resized = img.resize((w, h), Image.Resampling.LANCZOS)
        resized.save(dst_path, format="PNG", optimize=True)
        if dst_path.stat().st_size <= max_bytes:
            return
        scale -= 0.12


def _export_sample_contact_sheets(records: list[VideoAnalysisRecord], analysis_dir: Path) -> list[str]:
    """Export up to 6 compact sample contact sheets (top 4 popular + 2 recent/local)."""
    cs_dir = analysis_dir / "contact_sheets"
    cs_dir.mkdir(parents=True, exist_ok=True)

    pop = sorted(
        [r for r in records if r.manifest.cohort in {"popular", "both"} and r.vision.contact_sheet_path],
        key=lambda r: int(r.manifest.view_count or 0),
        reverse=True,
    )
    rec = [r for r in records if r.manifest.cohort == "recent" and r.vision.contact_sheet_path]
    loc = [r for r in records if r.manifest.cohort == "local" and r.vision.contact_sheet_path]

    chosen: list[VideoAnalysisRecord] = []
    seen: set[str] = set()
    for grp, limit in ((pop, 4), (rec, 2), (loc, 6)):
        taken = 0
        for r in grp:
            if r.manifest.video_id in seen:
                continue
            chosen.append(r)
            seen.add(r.manifest.video_id)
            taken += 1
            if taken >= limit or len(chosen) >= 6:
                break
        if len(chosen) >= 6:
            break

    exported: list[str] = []
    for r in chosen:
        src = Path(r.vision.contact_sheet_path)
        if src.exists():
            dst = cs_dir / f"{r.manifest.cohort}_{r.manifest.video_id}.png"
            _save_compact_contact_sheet(src, dst)
            exported.append(str(dst))
    return exported


def analyze_channel(
    *,
    slug: str,
    url: str | None = None,
    local_dir: Path | None = None,
    popular_count: int = 15,
    recent_count: int = 5,
    output_dir: Path = Path("analysis"),
    dataset_dir: Path | None = None,
    sleep_interval: float = 2.0,
    whisper_model: str = "base",
    skip_whisper: bool = False,
    force: bool = False,
    format_profile: str = "auto",
) -> tuple[DatasetManifest, list[VideoAnalysisRecord], dict[str, Any], Path, Path, Path]:
    """Collect, analyze every native frame + audio/transcript, and write rulebook/report/context."""
    if not url and local_dir is None:
        raise ValueError("Provide either --url or --local-dir.")

    ds_dir = (dataset_dir or (Path("reference_datasets") / slug)).resolve()
    analysis_dir = (output_dir / slug).resolve()
    metrics_dir = ds_dir / "metrics"
    visuals_dir = ds_dir / "visuals"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    visuals_dir.mkdir(parents=True, exist_ok=True)

    if local_dir is not None:
        manifest = collect_local_directory(local_dir, dataset_dir=ds_dir, slug=slug)
    else:
        assert url is not None
        manifest = collect_youtube_channel(
            url,
            dataset_dir=ds_dir,
            slug=slug,
            popular_count=popular_count,
            recent_count=recent_count,
            sleep_interval=sleep_interval,
        )

    whisper_instance: Any | None = None
    if not skip_whisper and any(v.local_video_path for v in manifest.videos):
        try:
            whisper_instance = load_whisper_model(whisper_model, compute_type="int8", cpu_threads=2)
        except Exception:
            whisper_instance = None

    records: list[VideoAnalysisRecord] = []
    for entry in manifest.videos:
        if entry.download_status not in {"downloaded", "local"} or not entry.local_video_path:
            continue
        vid_path = Path(entry.local_video_path)
        if not vid_path.exists():
            continue

        cache_path = metrics_dir / f"{entry.video_id}.json"
        if not force and cache_path.exists():
            try:
                cached = VideoAnalysisRecord.model_validate_json(cache_path.read_text(encoding="utf-8"))
                # Refresh manifest metadata (cohort/views) in case dataset selection changed
                cached.manifest = entry
                records.append(cached)
                continue
            except Exception:
                pass

        vision_m = analyze_video_vision(
            vid_path,
            video_id=entry.video_id,
            visuals_dir=visuals_dir,
            save_artifacts=True,
        )
        sub_path = Path(entry.local_subtitle_path) if entry.local_subtitle_path else None
        audio_m = analyze_video_audio_script(
            vid_path,
            video_id=entry.video_id,
            subtitle_path=sub_path,
            whisper_model_name=whisper_model,
            whisper_model_instance=whisper_instance,
            skip_whisper=skip_whisper,
        )
        rec = VideoAnalysisRecord(manifest=entry, vision=vision_m, audio=audio_m)
        cache_path.write_text(rec.model_dump_json(indent=2), encoding="utf-8")
        records.append(rec)

    _export_sample_contact_sheets(records, analysis_dir)
    rulebook = build_rulebook(
        manifest,
        records,
        analysis_dir=analysis_dir,
        format_profile=format_profile,
    )
    rb_path, rp_path, cx_path = write_rulebook_outputs(rulebook, records, analysis_dir)
    return manifest, records, rulebook, rb_path, rp_path, cx_path


def rebuild_rulebook_from_cache(
    *,
    slug: str,
    dataset_dir: Path | None = None,
    output_dir: Path = Path("analysis"),
    format_profile: str = "auto",
) -> tuple[dict[str, Any], Path, Path, Path]:
    """Rebuild style_rulebook.json, REPORT.md, and CONTEXT.md from cached per-video JSON metrics."""
    ds_dir = (dataset_dir or (Path("reference_datasets") / slug)).resolve()
    analysis_dir = (output_dir / slug).resolve()
    manifest_path = ds_dir / "dataset_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Cached manifest not found: {manifest_path}")
    manifest = DatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    metrics_dir = ds_dir / "metrics"
    records: list[VideoAnalysisRecord] = []
    for entry in manifest.videos:
        cp = metrics_dir / f"{entry.video_id}.json"
        if cp.exists():
            rec = VideoAnalysisRecord.model_validate_json(cp.read_text(encoding="utf-8"))
            rec.manifest = entry
            records.append(rec)

    _export_sample_contact_sheets(records, analysis_dir)
    rulebook = build_rulebook(manifest, records, analysis_dir=analysis_dir, format_profile=format_profile)
    rb_path, rp_path, cx_path = write_rulebook_outputs(rulebook, records, analysis_dir)
    return rulebook, rb_path, rp_path, cx_path
