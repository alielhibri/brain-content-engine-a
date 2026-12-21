"""FastAPI application for Brain Content Division — Tailscale Review Gallery & Control Room."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO, Literal
from urllib.parse import quote, urlsplit

from fastapi import FastAPI, Form, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError, field_validator

from src.campaigns.registry import CampaignRegistry, CommercialCampaign
from src.health import check_host_health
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
_RANGE_RE = re.compile(r"^bytes=(\d{0,20})-(\d{0,20})$", re.IGNORECASE)
_COOKIE_NAME = "brain_ui_token"
_CSRF_HEADER_NAME = "x-csrf-token"
_WEB_DIR = Path(__file__).resolve().parent
_CSP_HEADER = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "media-src 'self'; img-src 'self' data:; object-src 'none'; "
    "frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
)


def _derive_token(secret: str, domain: bytes) -> str:
    return hmac.new(secret.encode("utf-8"), domain, hashlib.sha256).hexdigest()


def _safe_digest_eq(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


class ReviewPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["approved", "rejected"]
    rejection_reason: str = Field(default="", max_length=300)

    @field_validator("rejection_reason")
    @classmethod
    def _no_nul_reason(cls, v: str) -> str:
        if "\x00" in v:
            raise ValueError("rejection_reason must not contain null bytes")
        return v


class GatesAndRevenuePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    accepted: StrictBool | None = None
    paid: StrictBool | None = None
    profitable_batch: StrictBool | None = None
    repeated_profitable: StrictBool | None = None
    revenue_amount: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    revenue_currency: Literal["USD", "EUR"] = "USD"
    notes: str = Field(default="", max_length=500)

    @field_validator("revenue_amount", mode="before")
    @classmethod
    def _reject_bool_or_nonfinite_revenue(cls, v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, bool):
            raise ValueError("revenue_amount must be a finite number, not a boolean")
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError("revenue_amount must be a finite number >= 0")
        return v

    @field_validator("notes")
    @classmethod
    def _no_nul_notes(cls, v: str) -> str:
        if "\x00" in v:
            raise ValueError("notes must not contain null bytes")
        return v


class PublishActionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    platform: PublishPlatform
    schedule_at: str | None = Field(default=None, max_length=64)
    trial_reel: StrictBool = False
    post_mode: Literal["direct", "inbox"] = "direct"
    media_base_url: str | None = Field(default=None, max_length=512)
    approve: StrictBool = False
    confirm_live: StrictBool = False

    @field_validator("schedule_at")
    @classmethod
    def _no_nul_schedule(cls, v: str | None) -> str | None:
        if v is not None and "\x00" in v:
            raise ValueError("schedule_at must not contain null bytes")
        return v

    @field_validator("media_base_url")
    @classmethod
    def _validate_media_base_url(cls, v: str | None) -> str | None:
        if v is None or v.strip() == "":
            return None
        cleaned = v.strip()
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
            raise ValueError("media_base_url contains invalid control characters")
        parsed = urlsplit(cleaned)
        if parsed.scheme.lower() != "https" or not parsed.netloc:
            raise ValueError("media_base_url must be a valid https:// URL")
        return cleaned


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


def _reject_symlink_chain(root: Path, *parts: str) -> Path:
    """Verify no path component under root is a symlink and return the resolved path."""
    root_resolved = root.resolve()
    cur = root_resolved
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise HTTPException(status_code=403, detail="Symlink access denied")
    resolved = cur.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError:
        raise HTTPException(status_code=403, detail="Path traversal denied") from None
    return resolved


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
    out_resolved = output_dir.resolve()
    runs: list[dict[str, Any]] = []
    for manifest_path in output_dir.glob("*/manifest.json"):
        try:
            if manifest_path.is_symlink() or manifest_path.parent.is_symlink():
                continue
            resolved = manifest_path.resolve()
            resolved.relative_to(out_resolved)
            if not resolved.is_file():
                continue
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
    manifest_path = _reject_symlink_chain(output_dir, safe_id, "manifest.json")
    if not manifest_path.is_file():
        raise HTTPException(status_code=404, detail="Run not found")
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = RunManifest.model_validate(raw)
    except (json.JSONDecodeError, ValidationError, OSError, UnicodeDecodeError):
        raise HTTPException(status_code=500, detail="Run manifest is invalid or unreadable") from None
    return manifest_path, manifest


def _discover_outlier_reports(output_dir: Path) -> list[dict[str, Any]]:
    out_resolved = output_dir.resolve()
    research_dir = out_resolved / "research"
    if research_dir.is_symlink() or not research_dir.is_dir():
        return []
    reports: list[dict[str, Any]] = []
    for p in sorted(research_dir.glob("outliers_*.json"), reverse=True):
        try:
            if p.is_symlink():
                continue
            resolved = p.resolve()
            resolved.relative_to(out_resolved)
            if not resolved.is_file():
                continue
            data = json.loads(resolved.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            quota = data.get("quota")
            outliers = data.get("outliers")
            if not isinstance(quota, dict) or not isinstance(outliers, list):
                continue
            if not isinstance(data.get("generated_at"), str):
                data["generated_at"] = ""
            quota.setdefault("units_used", 0)
            quota.setdefault("daily_quota_cap", 0)
            safe_outliers = []
            for item in outliers:
                if not isinstance(item, dict):
                    continue
                try:
                    score = float(item.get("outlier_score", 0.0))
                    age = float(item.get("age_hours", 0.0))
                    views = int(item.get("view_count", 0))
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(score) and math.isfinite(age)):
                    continue
                safe_outliers.append(
                    {
                        **item,
                        "outlier_score": score,
                        "age_hours": age,
                        "view_count": views,
                    }
                )
            data["outliers"] = safe_outliers
            reports.append({"filename": p.name, "data": data})
        except Exception:
            continue
    return reports


def _open_regular_nofollow(file_path: Path) -> tuple[BinaryIO, int]:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(file_path), flags)
    try:
        st = os.fstat(fd)
        import stat as stat_mod

        if not stat_mod.S_ISREG(st.st_mode):
            os.close(fd)
            raise HTTPException(status_code=403, detail="Only regular files may be streamed")
        fh = os.fdopen(fd, "rb")
        return fh, st.st_size
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def _iter_open_file_range(fh: BinaryIO, start: int, end: int, chunk_size: int = 65536) -> Iterator[bytes]:
    try:
        fh.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            chunk = fh.read(min(chunk_size, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk
    finally:
        fh.close()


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
    campaign_registry = CampaignRegistry(db_path=db_path)

    resolved_token = (ui_token if ui_token is not None else os.environ.get("BRAIN_UI_TOKEN", "")).strip()
    token_required = bool(resolved_token)
    session_cookie_value = _derive_token(resolved_token, b"brain-ui-session-v1") if token_required else ""
    csrf_token_value = _derive_token(resolved_token, b"brain-ui-csrf-v1") if token_required else ""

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
    templates.env.globals["csrf_token"] = csrf_token_value
    templates.env.globals["get_host_health"] = lambda: check_host_health(output_dir=out_root)

    @app.middleware("http")
    async def _security_headers_middleware(request: Request, call_next: Any) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault("Content-Security-Policy", _CSP_HEADER)
        return response

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Strip raw "input" values so NaN/Infinity never crash JSON serialization and secrets never echo back
        safe_errors = []
        for err in exc.errors():
            safe_errors.append(
                {
                    "loc": [str(part) for part in err.get("loc", ())],
                    "msg": str(err.get("msg", "Invalid input")),
                    "type": str(err.get("type", "value_error")),
                }
            )
        return JSONResponse(status_code=422, content={"detail": safe_errors})

    @app.exception_handler(Exception)
    async def _unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error"},
        )

    def _auth_method(request: Request) -> str | None:
        """Return 'header', 'cookie', 'open', or None."""
        if not token_required:
            return "open"
        auth_hdr = request.headers.get("authorization", "")
        if auth_hdr.lower().startswith("bearer "):
            bearer = auth_hdr[7:].strip()
            if bearer and _safe_digest_eq(bearer, resolved_token):
                return "header"
        x_tok = request.headers.get("x-brain-token", "").strip()
        if x_tok and _safe_digest_eq(x_tok, resolved_token):
            return "header"
        cookie_tok = (request.cookies.get(_COOKIE_NAME) or "").strip()
        if cookie_tok and _safe_digest_eq(cookie_tok, session_cookie_value):
            return "cookie"
        return None

    def _is_authenticated(request: Request) -> bool:
        return _auth_method(request) is not None

    def _verify_same_origin(request: Request) -> None:
        sec_fetch_site = request.headers.get("sec-fetch-site", "").strip().lower()
        if sec_fetch_site == "cross-site":
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cross-site request blocked")
        expected_host = (request.headers.get("host") or request.url.netloc).strip().lower()
        origin = request.headers.get("origin")
        if origin is not None:
            origin_clean = origin.strip()
            if not origin_clean or origin_clean.lower() == "null":
                raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid request origin")
            parsed = urlsplit(origin_clean)
            if parsed.scheme.lower() not in {"http", "https"} or parsed.netloc.lower() != expected_host:
                raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cross-origin request blocked")
            return
        referer = request.headers.get("referer")
        if referer is not None:
            referer_clean = referer.strip()
            parsed = urlsplit(referer_clean)
            if parsed.scheme.lower() not in {"http", "https"} or parsed.netloc.lower() != expected_host:
                raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cross-origin referer blocked")

    def _verify_csrf_api(request: Request, auth_kind: str) -> None:
        _verify_same_origin(request)
        if auth_kind == "cookie":
            supplied = (request.headers.get(_CSRF_HEADER_NAME) or "").strip()
            if not supplied or not _safe_digest_eq(supplied, csrf_token_value):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Missing or invalid CSRF token",
                )

    def _require_auth_api(request: Request, *, state_changing: bool = False) -> str:
        auth_kind = _auth_method(request)
        if auth_kind is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required (set Authorization: Bearer <BRAIN_UI_TOKEN> or log in).",
            )
        if state_changing:
            _verify_csrf_api(request, auth_kind)
        return auth_kind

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
    def login_page(request: Request) -> Response:
        if not token_required or _is_authenticated(request):
            return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={"error": "", "token_required": token_required, "active_nav": "login"},
        )

    @app.post("/login")
    def login_submit(request: Request, token: str = Form(..., max_length=512)) -> Response:
        _verify_same_origin(request)
        if not token_required:
            return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
        cleaned_token = token.strip()
        if not cleaned_token or not _safe_digest_eq(cleaned_token, resolved_token):
            return templates.TemplateResponse(
                request=request,
                name="login.html",
                context={"error": "Invalid token.", "token_required": token_required, "active_nav": "login"},
                status_code=status.HTTP_401_UNAUTHORIZED,
            )
        resp = RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
        resp.set_cookie(
            key=_COOKIE_NAME,
            value=session_cookie_value,
            httponly=True,
            samesite="strict",
            secure=request.url.scheme == "https",
            path="/",
            max_age=60 * 60 * 24 * 14,
        )
        return resp

    @app.post("/logout")
    def logout(request: Request, csrf_token: str = Form(default="")) -> Response:
        _verify_same_origin(request)
        auth_kind = _auth_method(request)
        if auth_kind == "cookie":
            supplied = (csrf_token or request.headers.get(_CSRF_HEADER_NAME) or "").strip()
            if not supplied or not _safe_digest_eq(supplied, csrf_token_value):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Missing or invalid CSRF token",
                )
        resp = RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
        resp.delete_cookie(_COOKIE_NAME, path="/", httponly=True, samesite="strict")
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
        videos_dir = run_dir / "videos"
        for v in manifest.videos:
            media_filename = Path(v.output_path).name
            media_exists = False
            if (
                not videos_dir.is_symlink()
                and _SAFE_SEGMENT_RE.match(media_filename)
                and ".." not in media_filename
                and media_filename.lower().endswith(".mp4")
            ):
                candidate = videos_dir / media_filename
                if not candidate.is_symlink() and candidate.is_file():
                    try:
                        candidate.resolve().relative_to(videos_dir.resolve())
                        media_exists = True
                    except ValueError:
                        media_exists = False
            videos_ctx.append(
                {
                    "video": v,
                    "media_url": (
                        f"/runs/{quote(run_dir.name, safe='')}/media/{quote(media_filename, safe='')}"
                        if media_exists
                        else None
                    ),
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
    @app.api_route("/runs/{run_id}/media/{filename}", methods=["GET", "HEAD"])
    def stream_media(request: Request, run_id: str, filename: str) -> Response:
        _require_auth_api(request)
        safe_run = _validate_safe_segment(run_id, "run_id")
        safe_file = _validate_safe_segment(filename, "filename")
        if not safe_file.lower().endswith(".mp4"):
            raise HTTPException(status_code=403, detail="Only .mp4 media streaming is permitted")

        videos_dir = _reject_symlink_chain(out_root, safe_run, "videos")
        video_path = _reject_symlink_chain(out_root, safe_run, "videos", safe_file)
        try:
            video_path.relative_to(videos_dir)
        except ValueError:
            raise HTTPException(status_code=403, detail="Path traversal denied") from None
        if not video_path.name.lower().endswith(".mp4"):
            raise HTTPException(status_code=403, detail="Only .mp4 media streaming is permitted")
        if not video_path.is_file():
            raise HTTPException(status_code=404, detail="Media file not found")

        try:
            fh, file_size = _open_regular_nofollow(video_path)
        except OSError:
            raise HTTPException(status_code=403, detail="Media file cannot be opened safely") from None

        base_headers = {
            "Accept-Ranges": "bytes",
            "Cache-Control": "private, max-age=600",
            "Content-Disposition": f'inline; filename="{safe_file}"',
            "X-Content-Type-Options": "nosniff",
        }
        range_header = request.headers.get("range")
        is_head = request.method == "HEAD"

        if range_header:
            m = _RANGE_RE.match(range_header.strip())
            if not m:
                fh.close()
                return Response(
                    status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
                    headers={"Content-Range": f"bytes */{file_size}", "Accept-Ranges": "bytes"},
                )
            start_s, end_s = m.group(1), m.group(2)
            if start_s == "" and end_s == "":
                fh.close()
                return Response(
                    status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
                    headers={"Content-Range": f"bytes */{file_size}", "Accept-Ranges": "bytes"},
                )
            if start_s == "":
                suffix_len = int(end_s)
                start = max(0, file_size - suffix_len)
                end = file_size - 1
            else:
                start = int(start_s)
                end = int(end_s) if end_s else file_size - 1

            if start >= file_size or end < start:
                fh.close()
                return Response(
                    status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
                    headers={"Content-Range": f"bytes */{file_size}", "Accept-Ranges": "bytes"},
                )
            end = min(end, file_size - 1)
            content_len = end - start + 1
            headers = {
                **base_headers,
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Content-Length": str(content_len),
            }
            if is_head:
                fh.close()
                return Response(
                    status_code=status.HTTP_206_PARTIAL_CONTENT,
                    media_type="video/mp4",
                    headers=headers,
                )
            return StreamingResponse(
                _iter_open_file_range(fh, start, end),
                status_code=status.HTTP_206_PARTIAL_CONTENT,
                media_type="video/mp4",
                headers=headers,
            )

        headers = {**base_headers, "Content-Length": str(file_size)}
        if is_head:
            fh.close()
            return Response(status_code=status.HTTP_200_OK, media_type="video/mp4", headers=headers)
        return StreamingResponse(
            _iter_open_file_range(fh, 0, max(0, file_size - 1)),
            status_code=status.HTTP_200_OK,
            media_type="video/mp4",
            headers=headers,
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
                parsed_tags = json.loads(ref.get("tags_json") or "[]")
                ref["tags"] = [str(t) for t in parsed_tags] if isinstance(parsed_tags, list) else []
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

    # ---- Page 5: Commercial Campaign Registry & Eligibility Tab ----
    @app.get("/campaigns", response_class=HTMLResponse)
    def campaigns_page(request: Request, eligible_only: bool = False) -> Response:
        redir = _require_auth_page(request)
        if redir is not None:
            return redir

        campaigns = campaign_registry.list(eligible_only=eligible_only)
        eligible_count = sum(1 for c in campaigns if c.eligible and c.status != "ineligible")
        return templates.TemplateResponse(
            request=request,
            name="campaigns.html",
            context={
                "active_nav": "campaigns",
                "token_required": token_required,
                "campaigns": campaigns,
                "eligible_only": eligible_only,
                "eligible_count": eligible_count,
                "error": "",
            },
        )

    @app.post("/campaigns", response_class=HTMLResponse)
    def campaigns_form_submit(
        request: Request,
        csrf_token: str = Form(default=""),
        campaign_id: str = Form(default="", max_length=96),
        name: str = Form(..., max_length=160),
        platform: str = Form(default="whop", max_length=64),
        brand: str = Form(default="", max_length=120),
        eligible: str = Form(default=""),
        eligibility_notes: str = Form(default="", max_length=500),
        payout_model: str = Form(default="per_1k_views"),
        payout_rate_usd: float = Form(default=0.0),
        max_payout_usd: float = Form(default=0.0),
        remaining_budget_usd: float = Form(default=0.0),
        deadline_utc: str = Form(default="", max_length=64),
        min_duration_sec: float = Form(default=25.0),
        max_duration_sec: float = Form(default=55.0),
        required_disclosures: str = Form(default="", max_length=500),
        authorized_sources: str = Form(default="", max_length=1000),
        status_val: str = Form(default="active", alias="status"),
        priority_score: float = Form(default=0.0),
    ) -> Response:
        _verify_same_origin(request)
        auth_kind = _auth_method(request)
        if auth_kind is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required",
            )
        if auth_kind == "cookie":
            supplied = (csrf_token or request.headers.get(_CSRF_HEADER_NAME) or "").strip()
            if not supplied or not _safe_digest_eq(supplied, csrf_token_value):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Missing or invalid CSRF token",
                )

        is_eligible = eligible.strip().lower() in {"1", "true", "on", "yes"}
        try:
            camp = CommercialCampaign(
                campaign_id=campaign_id,
                name=name,
                platform=platform,
                brand=brand,
                eligible=is_eligible,
                eligibility_notes=eligibility_notes,
                payout_model=payout_model,  # type: ignore[arg-type]
                payout_rate_usd=payout_rate_usd,
                max_payout_usd=max_payout_usd,
                remaining_budget_usd=remaining_budget_usd,
                deadline_utc=deadline_utc,
                min_duration_sec=min_duration_sec,
                max_duration_sec=max_duration_sec,
                required_disclosures=required_disclosures,
                authorized_sources=authorized_sources,
                status=status_val,  # type: ignore[arg-type]
                priority_score=priority_score,
            )
            campaign_registry.upsert(camp)
        except (ValidationError, ValueError) as exc:
            campaigns = campaign_registry.list()
            eligible_count = sum(1 for c in campaigns if c.eligible and c.status != "ineligible")
            return templates.TemplateResponse(
                request=request,
                name="campaigns.html",
                context={
                    "active_nav": "campaigns",
                    "token_required": token_required,
                    "campaigns": campaigns,
                    "eligible_only": False,
                    "eligible_count": eligible_count,
                    "error": redact_secrets(str(exc), resolved_token),
                },
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            )
        return RedirectResponse(url="/campaigns", status_code=status.HTTP_303_SEE_OTHER)

    @app.get("/api/campaigns")
    def api_list_campaigns(request: Request, eligible_only: bool = False) -> JSONResponse:
        _require_auth_api(request)
        items = campaign_registry.list(eligible_only=eligible_only)
        return JSONResponse({"ok": True, "campaigns": [c.model_dump(mode="json") for c in items]})

    @app.post("/api/campaigns")
    def api_upsert_campaign(request: Request, payload: CommercialCampaign) -> JSONResponse:
        _require_auth_api(request, state_changing=True)
        saved = campaign_registry.upsert(payload)
        return JSONResponse({"ok": True, "campaign": saved.model_dump(mode="json")})

    @app.get("/api/health")
    def api_host_health(request: Request) -> JSONResponse:
        _require_auth_api(request)
        rep = check_host_health(output_dir=out_root)
        return JSONResponse(rep.to_dict())

    # ---- API: Human Approve / Reject Video ----
    @app.post("/api/runs/{run_id}/videos/{video_id}/review")
    def api_review_video(
        request: Request,
        run_id: str,
        video_id: str,
        payload: ReviewPayload,
    ) -> JSONResponse:
        _require_auth_api(request, state_changing=True)
        _, manifest = _load_single_run(out_root, run_id)
        if not any(v.video_id == video_id for v in manifest.videos):
            raise HTTPException(status_code=404, detail="Video not found in run")

        try:
            record = ledger.upsert_video_review(
                run_id=manifest.run_id,
                video_id=video_id,
                decision=payload.decision,
                rejection_reason=payload.rejection_reason,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=redact_secrets(str(exc), resolved_token)) from None
        return JSONResponse({"ok": True, "review": record})

    # ---- API: Update Manual Commercial Gates & Received Revenue ----
    @app.post("/api/runs/{run_id}/gates")
    def api_update_gates(
        request: Request,
        run_id: str,
        payload: GatesAndRevenuePayload,
    ) -> JSONResponse:
        _require_auth_api(request, state_changing=True)
        manifest_path, manifest = _load_single_run(out_root, run_id)

        gate_updates: dict[str, bool] = {}
        for field_name in MANUAL_COMMERCIAL_GATES:
            val = getattr(payload, field_name)
            if val is not None:
                gate_updates[field_name] = val

        try:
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
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=redact_secrets(str(exc), resolved_token)) from None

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
        _require_auth_api(request, state_changing=True)
        manifest_path, manifest = _load_single_run(out_root, run_id)
        video = next((v for v in manifest.videos if v.video_id == video_id), None)
        if video is None:
            raise HTTPException(status_code=404, detail="Video not found in run")

        # Always block QA-failed or render-errored videos before attempting publish
        if not video.qa.passed or video.render_error:
            raise HTTPException(
                status_code=400,
                detail="Blocked by QA gate: video failed deterministic QA and cannot be published.",
            )

        # Ensure video output path stays strictly within output_dir and is a non-symlink .mp4
        raw_vp = Path(video.output_path)
        if not raw_vp.is_absolute():
            if ".." in raw_vp.parts:
                raise HTTPException(status_code=403, detail="Video path outside output directory denied")
            safe_vid_name = _validate_safe_segment(raw_vp.name, "filename")
            raw_vp = _reject_symlink_chain(out_root, manifest_path.parent.name, "videos", safe_vid_name)
        if raw_vp.is_symlink():
            raise HTTPException(status_code=403, detail="Symlink video target denied")
        resolved_vp = raw_vp.resolve()
        try:
            resolved_vp.relative_to(out_root)
        except ValueError:
            raise HTTPException(status_code=403, detail="Video path outside output directory denied") from None
        if resolved_vp.suffix.lower() != ".mp4":
            raise HTTPException(status_code=403, detail="Only .mp4 files may be published")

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
        try:
            if publisher_factory is not None:
                custom_publisher = publisher_factory(
                    payload.platform,
                    post_mode=payload.post_mode,
                    media_base_url=payload.media_base_url,
                )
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
            raise HTTPException(status_code=400, detail=redact_secrets(str(exc), resolved_token)) from None

        res_list = [r.model_dump(mode="json") for r in report.results]
        for r in res_list:
            if r.get("error"):
                r["error"] = redact_secrets(str(r["error"]), resolved_token)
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
