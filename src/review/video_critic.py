"""Reference-Anchored Multimodal Video Critic (Gemini Files API + Offline Mock).

Uploads the candidate .mp4 plus up to 3 real reference .mp4 videos from references/<niche>/
via the official Gemini Files API (header-only X-Goog-Api-Key auth, redact_secrets on errors,
bounded retries, guaranteed DELETE cleanup in finally), scores the video across 5 dimensions,
and persists structured scorecards into SQLite (video_critiques) and manifest.json.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field, model_validator

from src.models import RunManifest
from src.publish.base import load_secret, redact_secrets
from src.publish.ledger import ContentLedger, DEFAULT_DB_PATH, _atomic_write_json

GEMINI_API_BASE = "https://generativelanguage.googleapis.com"
TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}

# Configurable Gemini pricing per 1M tokens (USD)
DEFAULT_GEMINI_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gemini-helium": {"input": 0.30, "output": 2.50},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
}


class TimestampedDefect(BaseModel):
    timestamp_sec: float = Field(..., ge=0.0)
    category: str = Field(..., min_length=1, max_length=64)
    severity: Literal["critical", "major", "minor"] = "critical"
    description: str = Field(..., min_length=2, max_length=400)


class VideoCritique(BaseModel):
    """Structured multimodal scorecard for a rendered vertical short."""

    video_id: str
    model: str
    hook_score: float = Field(..., ge=1.0, le=10.0)
    framing_score: float = Field(..., ge=1.0, le=10.0)
    caption_score: float = Field(..., ge=1.0, le=10.0)
    pacing_score: float = Field(..., ge=1.0, le=10.0)
    audio_score: float = Field(..., ge=1.0, le=10.0)
    overall_score: float = Field(..., ge=1.0, le=10.0)
    verdict: Literal["PASS_TO_HUMAN", "REJECT"] = "REJECT"
    critical_defects: list[TimestampedDefect] = Field(default_factory=list)
    actionable_fixes: list[str] = Field(default_factory=list)
    reference_comparison_notes: str = ""
    reference_count: int = Field(default=0, ge=0)
    uncalibrated_no_references: bool = False
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def enforce_verdict_gate(self) -> VideoCritique:
        """Deterministically enforce PASS_TO_HUMAN iff overall_score >= 7.5 and zero critical defects."""
        has_critical = any(d.severity == "critical" for d in self.critical_defects)
        if self.overall_score >= 7.5 and not has_critical:
            self.verdict = "PASS_TO_HUMAN"
        else:
            self.verdict = "REJECT"
        return self


class VideoCriticProvider(ABC):
    """Pluggable multimodal video critic interface."""

    provider_name: str
    model_name: str

    @abstractmethod
    def critique_video(
        self,
        *,
        candidate_path: Path,
        video_id: str,
        reference_paths: list[Path] | None = None,
        context: dict[str, Any] | None = None,
    ) -> VideoCritique:
        raise NotImplementedError


def discover_reference_videos(references_dir: Path | str | None, *, max_refs: int = 3) -> list[Path]:
    """Return up to max_refs .mp4 reference videos from references/<niche>/."""
    if references_dir is None:
        return []
    ref_root = Path(references_dir)
    if not ref_root.exists() or not ref_root.is_dir():
        return []
    mp4s = sorted(
        p for p in ref_root.iterdir()
        if p.is_file() and p.suffix.lower() == ".mp4" and p.stat().st_size > 0
    )
    return mp4s[:max_refs]


class GeminiVideoCritic(VideoCriticProvider):
    """Official Gemini Files API + generateContent multimodal video critic."""

    provider_name = "gemini"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "gemini-helium",
        credentials_path: Path | None = None,
        pricing_table: dict[str, dict[str, float]] | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout_sec: float = 120.0,
        poll_interval_sec: float = 2.0,
        poll_timeout_sec: float = 120.0,
        max_retries: int = 3,
        retry_backoff_sec: float = 1.0,
    ) -> None:
        self.api_key = api_key or load_secret("GEMINI_API_KEY", "gemini_api_key", credentials_path)
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Export GEMINI_API_KEY or run with --mock-critic."
            )
        self.model_name = model
        self.pricing_table = pricing_table or DEFAULT_GEMINI_PRICING_PER_1M
        self._transport = transport
        self.timeout_sec = timeout_sec
        self.poll_interval_sec = poll_interval_sec
        self.poll_timeout_sec = poll_timeout_sec
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec

    def estimate_cost_usd(self, *, input_tokens: int, output_tokens: int) -> float:
        rates = self.pricing_table.get(
            self.model_name,
            DEFAULT_GEMINI_PRICING_PER_1M["gemini-helium"],
        )
        cost = (
            (max(0, input_tokens) / 1_000_000.0) * rates["input"]
            + (max(0, output_tokens) / 1_000_000.0) * rates["output"]
        )
        return round(cost, 8)

    def _auth_headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        hdrs = {"X-Goog-Api-Key": self.api_key or ""}
        if extra:
            hdrs.update(extra)
        return hdrs

    def _request_with_retry(
        self,
        client: httpx.Client,
        method: str,
        url: str,
        **kwargs: Any,
    ) -> httpx.Response:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = client.request(method, url, **kwargs)
                if resp.status_code in TRANSIENT_HTTP_CODES and attempt + 1 < self.max_retries:
                    if self.retry_backoff_sec > 0:
                        time.sleep(self.retry_backoff_sec * (2**attempt))
                    continue
                return resp
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt + 1 < self.max_retries and self.retry_backoff_sec > 0:
                    time.sleep(self.retry_backoff_sec * (2**attempt))
        if last_exc is not None:
            raise RuntimeError(
                f"Gemini API transport error: {redact_secrets(str(last_exc), self.api_key)}"
            ) from None
        raise RuntimeError("Gemini API request failed after retries")

    def _upload_file(self, client: httpx.Client, path: Path, display_name: str) -> tuple[str, str]:
        """Upload an .mp4 via Gemini Files API resumable upload and wait until ACTIVE.

        Returns (file_resource_name, file_uri).
        """
        data = path.read_bytes()
        start_resp = self._request_with_retry(
            client,
            "POST",
            f"{GEMINI_API_BASE}/upload/v1beta/files",
            headers=self._auth_headers(
                {
                    "X-Goog-Upload-Protocol": "resumable",
                    "X-Goog-Upload-Command": "start",
                    "X-Goog-Upload-Header-Content-Length": str(len(data)),
                    "X-Goog-Upload-Header-Content-Type": "video/mp4",
                    "Content-Type": "application/json",
                }
            ),
            json={"file": {"display_name": display_name}},
        )
        if start_resp.status_code not in (200, 201):
            raise RuntimeError(
                f"Gemini Files API upload start failed (HTTP {start_resp.status_code}): "
                f"{redact_secrets(start_resp.text[:300], self.api_key)}"
            )

        upload_url = (
            start_resp.headers.get("X-Goog-Upload-URL")
            or start_resp.headers.get("x-goog-upload-url")
        )
        if not upload_url:
            raise RuntimeError("Gemini Files API start response missing X-Goog-Upload-URL header.")

        put_resp = self._request_with_retry(
            client,
            "PUT",
            upload_url,
            headers=self._auth_headers(
                {
                    "Content-Length": str(len(data)),
                    "X-Goog-Upload-Offset": "0",
                    "X-Goog-Upload-Command": "upload, finalize",
                    "Content-Type": "video/mp4",
                }
            ),
            content=data,
        )
        if put_resp.status_code not in (200, 201):
            raise RuntimeError(
                f"Gemini Files API upload finalize failed (HTTP {put_resp.status_code}): "
                f"{redact_secrets(put_resp.text[:300], self.api_key)}"
            )

        file_info = put_resp.json().get("file") or put_resp.json()
        file_name = str(file_info.get("name") or "")
        file_uri = str(file_info.get("uri") or "")
        state = str(file_info.get("state") or "ACTIVE").upper()
        if not file_name or not file_uri:
            raise RuntimeError("Gemini Files API response missing file name or uri.")

        # Poll until ACTIVE with bounded timeout
        deadline = time.monotonic() + self.poll_timeout_sec
        while state == "PROCESSING":
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Gemini file processing timed out for {file_name}")
            if self.poll_interval_sec > 0:
                time.sleep(self.poll_interval_sec)
            poll_resp = self._request_with_retry(
                client,
                "GET",
                f"{GEMINI_API_BASE}/v1beta/{file_name}",
                headers=self._auth_headers(),
            )
            if poll_resp.status_code != 200:
                raise RuntimeError(
                    f"Gemini file poll failed (HTTP {poll_resp.status_code}): "
                    f"{redact_secrets(poll_resp.text[:250], self.api_key)}"
                )
            info_now = poll_resp.json()
            state = str(info_now.get("state") or "").upper()
            if state == "FAILED":
                raise RuntimeError(f"Gemini file processing FAILED for {file_name}")

        return file_name, file_uri

    def _delete_file_quietly(self, client: httpx.Client, file_name: str) -> None:
        try:
            client.delete(
                f"{GEMINI_API_BASE}/v1beta/{file_name}",
                headers=self._auth_headers(),
                timeout=15.0,
            )
        except Exception:
            pass

    def critique_video(
        self,
        *,
        candidate_path: Path,
        video_id: str,
        reference_paths: list[Path] | None = None,
        context: dict[str, Any] | None = None,
    ) -> VideoCritique:
        if not candidate_path.exists():
            raise FileNotFoundError(f"Candidate video not found: {candidate_path}")

        refs = [p for p in (reference_paths or []) if p.exists()][:3]
        uncalibrated = len(refs) == 0
        uploaded_names: list[str] = []

        with httpx.Client(transport=self._transport, timeout=self.timeout_sec) as client:
            try:
                parts: list[dict[str, Any]] = []
                for idx, ref_path in enumerate(refs, start=1):
                    r_name, r_uri = self._upload_file(client, ref_path, f"ref_{idx}_{ref_path.name}")
                    uploaded_names.append(r_name)
                    parts.append({"text": f"REFERENCE BENCHMARK VIDEO #{idx} ({ref_path.name}):"})
                    parts.append({"file_data": {"mime_type": "video/mp4", "file_uri": r_uri}})

                c_name, c_uri = self._upload_file(client, candidate_path, f"candidate_{video_id}.mp4")
                uploaded_names.append(c_name)
                parts.append({"text": f"CANDIDATE VIDEO TO CRITIQUE ({video_id}):"})
                parts.append({"file_data": {"mime_type": "video/mp4", "file_uri": c_uri}})

                ctx_note = json.dumps(context or {}, ensure_ascii=False)
                prompt = (
                    "You are a ruthless commercial short-form video quality critic.\n"
                    f"Reference videos provided: {len(refs)}.\n"
                    f"Metadata context: {ctx_note}\n"
                    "Evaluate the CANDIDATE VIDEO strictly against the reference benchmarks (if provided) "
                    "on 5 axes (1.0 to 10.0): hook_score, framing_score, caption_score, pacing_score, audio_score, "
                    "plus overall_score (1.0 to 10.0).\n"
                    "Flag any critical defects with exact timestamp_sec (e.g. dead tail, frozen video, "
                    "awkward crop cutting off speaker, unreadable/lagging captions, silent/dry audio).\n"
                    "Return ONLY valid JSON matching:\n"
                    '{"hook_score": 8.0, "framing_score": 8.0, "caption_score": 8.0, "pacing_score": 8.0, '
                    '"audio_score": 8.0, "overall_score": 8.0, "verdict": "PASS_TO_HUMAN", '
                    '"critical_defects": [{"timestamp_sec": 0.0, "category": "framing", "severity": "critical", "description": "..."}], '
                    '"actionable_fixes": ["..."], "reference_comparison_notes": "..."}'
                )
                parts.append({"text": prompt})

                gen_resp = self._request_with_retry(
                    client,
                    "POST",
                    f"{GEMINI_API_BASE}/v1beta/models/{self.model_name}:generateContent",
                    headers=self._auth_headers({"Content-Type": "application/json"}),
                    json={
                        "contents": [{"role": "user", "parts": parts}],
                        "generationConfig": {
                            "responseMimeType": "application/json",
                            "temperature": 0.2,
                        },
                    },
                )
                if gen_resp.status_code != 200:
                    raise RuntimeError(
                        f"Gemini generateContent failed (HTTP {gen_resp.status_code}): "
                        f"{redact_secrets(gen_resp.text[:350], self.api_key)}"
                    )

                resp_json = gen_resp.json()
                text_out = (
                    resp_json.get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                )
                parsed = json.loads(text_out)

                usage = resp_json.get("usageMetadata") or {}
                in_tok = int(usage.get("promptTokenCount", 0))
                out_tok = int(usage.get("candidatesTokenCount", 0))
                tot_tok = int(usage.get("totalTokenCount", in_tok + out_tok))
                cost_usd = self.estimate_cost_usd(input_tokens=in_tok, output_tokens=out_tok)

                return VideoCritique.model_validate(
                    {
                        **parsed,
                        "video_id": video_id,
                        "model": self.model_name,
                        "reference_count": len(refs),
                        "uncalibrated_no_references": uncalibrated,
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "total_tokens": tot_tok,
                        "estimated_cost_usd": cost_usd,
                    }
                )
            finally:
                # ALWAYS delete every uploaded Gemini Files API handle, even on errors
                for fname in uploaded_names:
                    self._delete_file_quietly(client, fname)


class MockVideoCritic(VideoCriticProvider):
    """Deterministic offline multimodal video critic for pytest & --mock-critic runs."""

    provider_name = "mock_critic"
    model_name = "mock-video-critic-v1"

    def __init__(self, *, default_overall_score: float = 8.4, fail_video_ids: set[str] | None = None) -> None:
        self.default_overall_score = default_overall_score
        self.fail_video_ids = fail_video_ids or set()

    def critique_video(
        self,
        *,
        candidate_path: Path,
        video_id: str,
        reference_paths: list[Path] | None = None,
        context: dict[str, Any] | None = None,
    ) -> VideoCritique:
        del candidate_path, context
        refs = [p for p in (reference_paths or []) if p.exists()][:3]
        uncalibrated = len(refs) == 0

        if video_id in self.fail_video_ids:
            return VideoCritique(
                video_id=video_id,
                model=self.model_name,
                hook_score=4.5,
                framing_score=5.0,
                caption_score=6.0,
                pacing_score=3.5,
                audio_score=4.0,
                overall_score=4.2,
                verdict="REJECT",
                critical_defects=[
                    TimestampedDefect(
                        timestamp_sec=24.0,
                        category="pacing",
                        severity="critical",
                        description="Action ended early leaving a static dead tail.",
                    )
                ],
                actionable_fixes=["Trim ending to 1.8s after payoff", "Add driving synth bed"],
                reference_comparison_notes="Pacing and audio energy lag behind reference benchmarks.",
                reference_count=len(refs),
                uncalibrated_no_references=uncalibrated,
                input_tokens=1200,
                output_tokens=220,
                total_tokens=1420,
                estimated_cost_usd=0.0,
            )

        s = self.default_overall_score
        return VideoCritique(
            video_id=video_id,
            model=self.model_name,
            hook_score=min(10.0, round(s + 0.2, 1)),
            framing_score=s,
            caption_score=min(10.0, round(s + 0.1, 1)),
            pacing_score=s,
            audio_score=max(1.0, round(s - 0.1, 1)),
            overall_score=s,
            verdict="PASS_TO_HUMAN",
            critical_defects=[],
            actionable_fixes=["Ready for human final sign-off."],
            reference_comparison_notes=(
                f"Calibrated against {len(refs)} reference video(s): strong 3s hook and clean framing."
                if refs
                else "No reference videos supplied (uncalibrated)."
            ),
            reference_count=len(refs),
            uncalibrated_no_references=uncalibrated,
            input_tokens=1200,
            output_tokens=180,
            total_tokens=1380,
            estimated_cost_usd=0.0,
        )


def critique_manifest(
    *,
    manifest_path: Path | str,
    critic: VideoCriticProvider,
    references_dir: Path | str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[VideoCritique]:
    """Critique every rendered video in manifest.json, persist in SQLite, and update manifest.json atomically."""
    m_path = Path(manifest_path)
    if not m_path.exists():
        raise FileNotFoundError(f"Manifest not found: {m_path}")

    raw_manifest = json.loads(m_path.read_text(encoding="utf-8"))
    manifest = RunManifest.model_validate(raw_manifest)
    ref_paths = discover_reference_videos(references_dir, max_refs=3)
    ledger = ContentLedger(db_path=db_path)

    critiques: list[VideoCritique] = []
    critiques_by_vid: dict[str, dict[str, Any]] = {}

    for video in manifest.videos:
        v_path = Path(video.output_path)
        if not v_path.exists():
            continue
        scorecard = critic.critique_video(
            candidate_path=v_path,
            video_id=video.video_id,
            reference_paths=ref_paths,
            context={
                "run_id": manifest.run_id,
                "hook_style": video.hook_style,
                "hook_banner_text": video.hook_banner_text,
                "duration_sec": video.duration_sec,
            },
        )
        critiques.append(scorecard)
        payload = scorecard.model_dump(mode="json")
        critiques_by_vid[video.video_id] = payload
        ledger.upsert_video_critique(
            run_id=manifest.run_id,
            video_id=video.video_id,
            model=scorecard.model,
            verdict=scorecard.verdict,
            overall_score=scorecard.overall_score,
            hook_score=scorecard.hook_score,
            framing_score=scorecard.framing_score,
            caption_score=scorecard.caption_score,
            pacing_score=scorecard.pacing_score,
            audio_score=scorecard.audio_score,
            uncalibrated_no_references=scorecard.uncalibrated_no_references,
            estimated_cost_usd=scorecard.estimated_cost_usd,
            critique_payload=payload,
        )

    # Atomically attach critiques to manifest.json
    for v_raw in raw_manifest.get("videos", []):
        vid = v_raw.get("video_id")
        if vid in critiques_by_vid:
            v_raw["critique"] = critiques_by_vid[vid]
    _atomic_write_json(m_path, raw_manifest)
    return critiques
