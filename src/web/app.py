"""FastAPI application for Brain Content Division — Tailscale Review Gallery & Control Room."""

from __future__ import annotations

import hmac
import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Form, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.models import RunManifest
from src.publish.base import PublishPlatform, Publisher, redact_secrets
from src.publish.ledger import (
    ContentLedger,
    DEFAULT_DB_PATH,
    MANUAL_COMMERCIAL_GATES,
    update_manifest_manual_gates,
)
from src.publish.service import publish_from_manifest

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,180}$")
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_COOKIE_NAME = "brain_ui_token"
_WEB_DIR = Path(__file__).resolve().parent


class ReviewPayload(BaseModel):
    decision: Literal["approved", "rejected"]
    rejection_reason: str = Field(default="", max_length=300)


class GatesAndRevenuePayload(BaseModel):
    accepted: bool | None = None
    paid: bool | None = None
    profitable_batch: bool | None = None
    repeated_profitable: bool | None = None
    revenue_amount: float | None = Field(default=None, ge=0.0)
    revenue_currency: Literal["USD", "EUR"] = "USD"
    notes: str = Field(default="", max_length=500)


class PublishActionPayload(BaseModel):
    platform: PublishPlatform
    schedule_at: str | None = None
    trial_reel: bool = False
    post_mode: Literal["direct", "inbox"] = "direct"
    media_base_url: str | None = None
    approve: bool = False
    confirm_live: bool = False


def _validate_safe_segment(value: str, label: str) -> str:
    if not value or "/" in value or "\\" in value or ".." in value or "\x00" in value:
        raise HTTPException(status_code=403, detail=f"Invalid {label}")
    if not _SAFE_SEGMENT_RE.match(value):
        raise HTTPException(status_code=403, detail=f"Invalid {label}")
    return value


def _resolve_within(root: Path, *parts: str) -> Path:
    root_resolved = root.resolve()
    candidate = root_resolved.joinpath(*parts).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError:
        raise HTTPException(status_code=403, detail="Path traversal denied") from None
    return candidate


def _classify_engine(renderer_name: str) -> str:
    lower = (renderer_name or "").lower()
    if "engine_c" in lower or "physics" in lower:
        return "ENGINE C"
    if "engine_b" in lower or "script_to_short" in lower:
        return "ENGINE B"
    return "ENGINE A"


def _discover_runs(output_dir: Path) -> list[dict[str, Any]]:
    if not output_dir.exists():
        return []
    runs: list[dict[str, Any]] = []
    for manifest_path in output_dir.glob("*/manifest.json"):
        try:
            resolved = manifest_path.resolve()
            resolved.relative_to(output_dir.resolve())
            raw = json.loads(resolved.read_text(encoding="utf-8"))
            manifest = RunManifest.model_validate(raw)
        except Exception:
            continue
        runs.append(
            {
                "run_id": manifest.run_id,
                "dir_name": manifest_path.parent.name,
                "manifest_path": resolved,
                "manifest": manifest,
                "engine_badge": _classify_engine(manifest.renderer_name),
            }
        )
    runs.sort(key=lambda r: r["manifest"].created_at, reverse=True)
    return runs


def _load_single_run(output_dir: Path, run_id: str) -> tuple[Path, RunManifest]:
    safe_id = _validate_safe_segment(run_id, "run_id")
    manifest_path = _resolve_within(output_dir, safe_id, "manifest.json")
    if not manifest_path.is_file():
        raise HTTPException(status_code=404, detail=f"Run not found: {safe_id}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    return manifest_path, RunManifest.model_validate(raw)


def _discover_outlier_reports(output_dir: Path) -> list[dict[str, Any]]:
    research_dir = output_dir / "research"
    if not research_dir.exists():
        return []
    reports: list[dict[str, Any]] = []
    for p in sorted(research_dir.glob("outliers_*.json"), reverse=True):
        try:
            resolved = p.resolve()
            resolved.relative_to(output_dir.resolve())
            data = json.loads(resolved.read_text(encoding="utf-8"))
            reports.append({"filename": p.name, "data": data})
        except Exception:
            continue
    return reports


def _iter_file_range(file_path: Path, start: int, end: int, chunk_size: int = 65536) -> Iterator[bytes]:
    with file_path.open("rb") as f:
        f.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            chunk = f.read(min(chunk_size, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def create_app(
    *,
    output_dir: Path | str = Path("output"),
    db_path: Path | str = DEFAULT_DB_PATH,
    ui_token: str | None = None,
    publisher_factory: Any | None = None,
) -> FastAPI:
    """Create the lightweight FastAPI review gallery & operational control-room app."""
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    ledger = ContentLedger(db_path=db_path)

    resolved_token = ui_token if ui_token is not None else os.environ.get("BRAIN_UI_TOKEN", "").strip()
    token_required = bool(resolved_token)

    app = FastAPI(
        title="Brain Content Division — Control Room",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.mount("/static", StaticFiles(directory=str(_WEB_DIR / "static")), name="static")
    templates = Jinja2Templates(directory=str(_WEB_DIR / "templates"))
    # Strict Jinja2 autoescaping is enabled by default for .html; assert explicitly for clarity
    templates.env.autoescape = True

    def _is_authenticated(request: Request) -> bool:
        if not token_required:
            return True
        candidates: list[str] = []
        auth_hdr = request.headers.get("authorization", "")
        if auth_hdr.lower().startswith("bearer "):
            candidates.append(auth_hdr[7:].strip())
        x_tok = request.headers.get("x-brain-token", "").strip()
        if x_tok:
            candidates.append(x_tok)
        cookie_tok = (request.cookies.get(_COOKIE_NAME) or "").strip()
        if cookie_tok:
            candidates.append(cookie_tok)
        return any(hmac.compare_digest(cand, resolved_token) for cand in candidates if cand)

    def _require_auth_api(request: Request) -> None:
        if not _is_authenticated(request):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required (set Authorization: Bearer <BRAIN_UI_TOKEN> or log in).",
            )

    def _require_auth_page(request: Request) -> RedirectResponse | None:
        if not _is_authenticated(request):
            if "application/json" in request.headers.get("accept", "").lower():
                raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")
            return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
        return None

    # ---- Health & Auth Routes ----
    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/login", response_class=HTMLResponse)
    def login_page(request: Request, error: str = "") -> Response:
        if not token_required or _is_authenticated(request):
            return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={"error": error, "token_required": token_required, "active_nav": "login"},
        )

    @app.post("/login")
    def login_submit(request: Request, token: str = Form(...)) -> Response:
        if token_required and not hmac.compare_digest(token.strip(), resolved_token):
            return templates.TemplateResponse(
                request=request,
                name="login.html",
                context={"error": "Invalid token.", "token_required": token_required, "active_nav": "login"},
                status_code=status.HTTP_401_UNAUTHORIZED,
            )
        resp = RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
        resp.set_cookie(
            key=_COOKIE_NAME,
            value=token.strip(),
            httponly=True,
            samesite="lax",
            max_age=60 * 60 * 24 * 14,
        )
        return resp

    @app.post("/logout")
    def logout() -> Response:
        resp = RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
        resp.delete_cookie(_COOKIE_NAME)
        return resp

    # ---- Page 1: Run & Batch Overview ----
    @app.get("/", response_class=HTMLResponse)
    def overview_page(request: Request) -> Response:
        redir = _require_auth_page(request)
        if redir is not None:
            return redir

        runs = _discover_runs(out_root)
        all_reviews = ledger.list_video_reviews()
        reviews_by_run: dict[str, dict[str, dict[str, Any]]] = {}
        for rev in all_reviews:
            reviews_by_run.setdefault(rev["run_id"], {})[rev["video_id"]] = rev

        financials_by_run = {f["run_id"]: f for f in ledger.list_run_financials()}
        recent_pubs = list(reversed(ledger.list_publications()))[:12]

        total_runs = len(runs)
        total_videos = 0
        total_qa_passed = 0
        total_reviewed = 0
        total_approved = 0
        total_spend_usd = 0.0

        enriched_runs: list[dict[str, Any]] = []
        for entry in runs:
            m: RunManifest = entry["manifest"]
            run_revs = reviews_by_run.get(m.run_id, {})
            approved_cnt = sum(1 for r in run_revs.values() if r["decision"] == "approved")
            rejected_cnt = sum(1 for r in run_revs.values() if r["decision"] == "rejected")

            total_videos += m.variant_strategy.total_rendered_videos
            total_qa_passed += m.variant_strategy.total_qa_passed
            total_reviewed += len(run_revs)
            total_approved += approved_cnt
            total_spend_usd += float(m.cost_ledger.total_cost_usd)

            enriched_runs.append(
                {
                    **entry,
                    "approved_count": approved_cnt,
                    "rejected_count": rejected_cnt,
                    "pending_count": max(0, len(m.videos) - approved_cnt - rejected_cnt),
                    "financials": financials_by_run.get(m.run_id),
                }
            )

        qa_rate = (total_qa_passed / total_videos * 100.0) if total_videos > 0 else 0.0
        approval_rate = (total_approved / total_reviewed * 100.0) if total_reviewed > 0 else 0.0
        live_pub_count = sum(1 for p in recent_pubs if p["dry_run"] == 0 and p["status"] in {"scheduled", "published", "inbox_uploaded"})

        return templates.TemplateResponse(
            request=request,
            name="overview.html",
            context={
                "active_nav": "overview",
                "token_required": token_required,
                "runs": enriched_runs,
                "stats": {
                    "total_runs": total_runs,
                    "total_videos": total_videos,
                    "total_qa_passed": total_qa_passed,
                    "qa_rate": round(qa_rate, 1),
                    "total_reviewed": total_reviewed,
                    "total_approved": total_approved,
                    "approval_rate": round(approval_rate, 1),
                    "total_spend_usd": round(total_spend_usd, 6),
                    "recent_pub_count": len(recent_pubs),
                    "live_pub_count": live_pub_count,
                },
                "recent_pubs": recent_pubs[:5],
            },
        )

    # ---- Page 2: Mobile-First 9:16 Video Review Gallery ----
    @app.get("/runs/{run_id}", response_class=HTMLResponse)
    def run_detail_page(request: Request, run_id: str) -> Response:
        redir = _require_auth_page(request)
        if redir is not None:
            return redir

        manifest_path, manifest = _load_single_run(out_root, run_id)
        run_dir = manifest_path.parent
        reviews_map = {r["video_id"]: r for r in ledger.list_video_reviews(run_id=manifest.run_id)}
        pubs_by_video: dict[str, list[dict[str, Any]]] = {}
        for p in ledger.list_publications(run_id=manifest.run_id):
            pubs_by_video.setdefault(p["video_id"], []).append(p)
        financials = ledger.get_run_financials(manifest.run_id)

        videos_ctx: list[dict[str, Any]] = []
        for v in manifest.videos:
            media_filename = Path(v.output_path).name
            media_exists = (run_dir / "videos" / media_filename).is_file() or (
                Path(v.output_path).resolve().is_file()
                and Path(v.output_path).resolve().is_relative_to(out_root)
            )
            videos_ctx.append(
                {
                    "video": v,
                    "media_url": f"/runs/{run_dir.name}/media/{media_filename}" if media_exists else None,
                    "review": reviews_map.get(v.video_id),
                    "publications": list(reversed(pubs_by_video.get(v.video_id, [])))[:4],
                }
            )

        return templates.TemplateResponse(
            request=request,
            name="run_detail.html",
            context={
                "active_nav": "overview",
                "token_required": token_required,
                "run_dir_name": run_dir.name,
                "manifest": manifest,
                "engine_badge": _classify_engine(manifest.renderer_name),
                "videos": videos_ctx,
                "financials": financials,
            },
        )

    # ---- Secure HTTP Range (206 Partial Content) Video Streaming ----
    @app.get("/runs/{run_id}/media/{filename}")
    def stream_media(request: Request, run_id: str, filename: str) -> Response:
        _require_auth_api(request)
        safe_run = _validate_safe_segment(run_id, "run_id")
        safe_file = _validate_safe_segment(filename, "filename")
        if not safe_file.lower().endswith(".mp4"):
            raise HTTPException(status_code=403, detail="Only .mp4 media streaming is permitted")

        video_path = _resolve_within(out_root, safe_run, "videos", safe_file)
        if not video_path.is_file():
            raise HTTPException(status_code=404, detail="Media file not found")

        file_size = video_path.stat().st_size
        range_header = request.headers.get("range")

        if range_header:
            m = _RANGE_RE.match(range_header.strip())
            if not m:
                return Response(
                    status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
                    headers={"Content-Range": f"bytes */{file_size}"},
                )
            start_s, end_s = m.group(1), m.group(2)
            if start_s == "" and end_s == "":
                return Response(
                    status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
                    headers={"Content-Range": f"bytes */{file_size}"},
                )
            if start_s == "":
                suffix_len = int(end_s)
                start = max(0, file_size - suffix_len)
                end = file_size - 1
            else:
                start = int(start_s)
                end = int(end_s) if end_s else file_size - 1

            if start >= file_size or end < start:
                return Response(
                    status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
                    headers={"Content-Range": f"bytes */{file_size}"},
                )
            end = min(end, file_size - 1)
            content_len = end - start + 1
            headers = {
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(content_len),
                "Cache-Control": "private, max-age=600",
            }
            return StreamingResponse(
                _iter_file_range(video_path, start, end),
                status_code=status.HTTP_206_PARTIAL_CONTENT,
                media_type="video/mp4",
                headers=headers,
            )

        return StreamingResponse(
            _iter_file_range(video_path, 0, max(0, file_size - 1)),
            status_code=status.HTTP_200_OK,
            media_type="video/mp4",
            headers={
                "Accept-Ranges": "bytes",
                "Content-Length": str(file_size),
                "Cache-Control": "private, max-age=600",
            },
        )

    # ---- Page 3: Research Tab (Outliers + Sanitized Reel Inbox) ----
    @app.get("/research", response_class=HTMLResponse)
    def research_page(request: Request) -> Response:
        redir = _require_auth_page(request)
        if redir is not None:
            return redir

        outlier_reports = _discover_outlier_reports(out_root)
        reel_refs = ledger.list_research_references()
        for ref in reel_refs:
            try:
                ref["tags"] = json.loads(ref.get("tags_json") or "[]")
            except Exception:
                ref["tags"] = []

        return templates.TemplateResponse(
            request=request,
            name="research.html",
            context={
                "active_nav": "research",
                "token_required": token_required,
                "outlier_reports": outlier_reports,
                "reel_refs": list(reversed(reel_refs)),
            },
        )

    # ---- Page 4: Publication & Revenue Ledger Tab ----
    @app.get("/ledger", response_class=HTMLResponse)
    def ledger_page(request: Request) -> Response:
        redir = _require_auth_page(request)
        if redir is not None:
            return redir

        publications = list(reversed(ledger.list_publications()))
        reviews = ledger.list_video_reviews()
        financials = ledger.list_run_financials()

        return templates.TemplateResponse(
            request=request,
            name="ledger.html",
            context={
                "active_nav": "ledger",
                "token_required": token_required,
                "publications": publications,
                "reviews": reviews,
                "financials": financials,
            },
        )

    # ---- API: Human Approve / Reject Video ----
    @app.post("/api/runs/{run_id}/videos/{video_id}/review")
    def api_review_video(
        request: Request,
        run_id: str,
        video_id: str,
        payload: ReviewPayload,
    ) -> JSONResponse:
        _require_auth_api(request)
        _, manifest = _load_single_run(out_root, run_id)
        if not any(v.video_id == video_id for v in manifest.videos):
            raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found in run")

        record = ledger.upsert_video_review(
            run_id=manifest.run_id,
            video_id=video_id,
            decision=payload.decision,
            rejection_reason=payload.rejection_reason,
        )
        return JSONResponse({"ok": True, "review": record})

    # ---- API: Update Manual Commercial Gates & Received Revenue ----
    @app.post("/api/runs/{run_id}/gates")
    def api_update_gates(
        request: Request,
        run_id: str,
        payload: GatesAndRevenuePayload,
    ) -> JSONResponse:
        _require_auth_api(request)
        manifest_path, manifest = _load_single_run(out_root, run_id)

        gate_updates: dict[str, bool] = {}
        for field_name in MANUAL_COMMERCIAL_GATES:
            val = getattr(payload, field_name)
            if val is not None:
                gate_updates[field_name] = bool(val)

        updated_gates = (
            update_manifest_manual_gates(manifest_path, gate_updates)
            if gate_updates
            else manifest.commercial_validation_gates.model_dump()
        )

        fin_record = None
        if payload.revenue_amount is not None:
            fin_record = ledger.upsert_run_financials(
                run_id=manifest.run_id,
                revenue_amount=payload.revenue_amount,
                revenue_currency=payload.revenue_currency,
                notes=payload.notes,
            )

        return JSONResponse(
            {
                "ok": True,
                "run_id": manifest.run_id,
                "commercial_validation_gates": updated_gates,
                "financials": fin_record,
            }
        )

    # ---- API: One-Click Dry-Run & Approved Live Scheduling ----
    @app.post("/api/runs/{run_id}/videos/{video_id}/publish")
    def api_publish_video(
        request: Request,
        run_id: str,
        video_id: str,
        payload: PublishActionPayload,
    ) -> JSONResponse:
        _require_auth_api(request)
        manifest_path, manifest = _load_single_run(out_root, run_id)
        video = next((v for v in manifest.videos if v.video_id == video_id), None)
        if video is None:
            raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found in run")

        # Always block QA-failed videos before attempting live or approved publish
        if not video.qa.passed:
            raise HTTPException(
                status_code=400,
                detail="Blocked by QA gate: video failed deterministic QA and cannot be published.",
            )

        effective_approve = False
        effective_dry_run = True
        if payload.approve:
            if not payload.confirm_live:
                raise HTTPException(
                    status_code=400,
                    detail="Live publishing requires explicit confirm_live=true confirmation.",
                )
            review = ledger.get_video_review(run_id=manifest.run_id, video_id=video_id)
            if review is None or review.get("decision") != "approved":
                raise HTTPException(
                    status_code=400,
                    detail="Blocked by human approval gate: approve this video in the review gallery before live scheduling.",
                )
            effective_approve = True
            effective_dry_run = False

        custom_publisher: Publisher | None = None
        if publisher_factory is not None:
            custom_publisher = publisher_factory(
                payload.platform,
                post_mode=payload.post_mode,
                media_base_url=payload.media_base_url,
            )

        try:
            report = publish_from_manifest(
                manifest_path=manifest_path,
                platform=payload.platform,
                schedule_at=payload.schedule_at,
                approve=effective_approve,
                dry_run=effective_dry_run,
                trial_reel=payload.trial_reel,
                post_mode=payload.post_mode,
                media_base_url=payload.media_base_url,
                video_ids=[video_id],
                publisher=custom_publisher,
                ledger=ledger,
            )
        except (ValueError, RuntimeError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=redact_secrets(str(exc))) from None

        res_list = [r.model_dump(mode="json") for r in report.results]
        for r in res_list:
            if r.get("error"):
                r["error"] = redact_secrets(str(r["error"]))
        return JSONResponse(
            {
                "ok": report.failed_or_rejected_count == 0,
                "dry_run": report.dry_run,
                "approved": report.approved,
                "manifest_published_gate_updated": report.manifest_published_gate_updated,
                "result": res_list[0] if res_list else None,
            }
        )

    return app
