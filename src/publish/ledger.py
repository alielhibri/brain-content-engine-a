"""Lightweight SQLite (WAL mode) publication & research ledger + manifest gate updater."""

from __future__ import annotations

import contextlib
import json
import math
import os
import sqlite3
import tempfile
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.publish.base import LIVE_SUCCESS_STATUSES, PublishResult

DEFAULT_DB_PATH = Path("data/content.db")


class ContentLedger:
    """SQLite WAL-mode ledger for scheduled/published posts and untrusted research references."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        live_sql_vals = ", ".join(f"'{s}'" for s in sorted(LIVE_SUCCESS_STATUSES))
        with self._connect() as conn:
            conn.executescript(
                f"""
                CREATE TABLE IF NOT EXISTS publications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    manifest_path TEXT NOT NULL,
                    video_id TEXT NOT NULL,
                    video_sha256 TEXT NOT NULL,
                    platform TEXT NOT NULL,
                    account_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    dry_run INTEGER NOT NULL,
                    platform_post_id TEXT,
                    scheduled_at TEXT,
                    error TEXT,
                    metadata_json TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_publications_dedup
                    ON publications (video_sha256, platform, account_id, dry_run, status);

                CREATE UNIQUE INDEX IF NOT EXISTS idx_publications_live_unique
                    ON publications (video_sha256, platform, account_id)
                    WHERE dry_run = 0 AND video_sha256 != '' AND status IN ({live_sql_vals});

                CREATE TABLE IF NOT EXISTS research_references (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    imported_at TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    external_id TEXT,
                    creator_handle TEXT,
                    url TEXT,
                    untrusted_title TEXT,
                    untrusted_caption TEXT,
                    untrusted_transcript TEXT,
                    tags_json TEXT,
                    trust_label TEXT NOT NULL DEFAULT 'UNTRUSTED_EXTERNAL_DATA',
                    content_sha256 TEXT NOT NULL UNIQUE,
                    raw_metadata_json TEXT
                );

                CREATE TABLE IF NOT EXISTS video_reviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    updated_at TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    video_id TEXT NOT NULL,
                    decision TEXT NOT NULL CHECK(decision IN ('approved', 'rejected')),
                    rejection_reason TEXT NOT NULL DEFAULT '',
                    UNIQUE(run_id, video_id)
                );

                CREATE TABLE IF NOT EXISTS run_financials (
                    run_id TEXT PRIMARY KEY,
                    updated_at TEXT NOT NULL,
                    revenue_amount REAL NOT NULL DEFAULT 0.0 CHECK(revenue_amount >= 0.0),
                    revenue_currency TEXT NOT NULL DEFAULT 'USD' CHECK(revenue_currency IN ('USD', 'EUR')),
                    notes TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS campaigns (
                    campaign_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    name TEXT NOT NULL,
                    platform TEXT NOT NULL,
                    brand TEXT NOT NULL DEFAULT '',
                    eligible INTEGER NOT NULL DEFAULT 1 CHECK(eligible IN (0, 1)),
                    eligibility_notes TEXT NOT NULL DEFAULT '',
                    payout_model TEXT NOT NULL DEFAULT 'per_1k_views'
                        CHECK(payout_model IN ('per_1k_views', 'fixed_per_video', 'affiliate')),
                    payout_rate_usd REAL NOT NULL DEFAULT 0.0 CHECK(payout_rate_usd >= 0.0),
                    max_payout_usd REAL NOT NULL DEFAULT 0.0 CHECK(max_payout_usd >= 0.0),
                    remaining_budget_usd REAL NOT NULL DEFAULT 0.0 CHECK(remaining_budget_usd >= 0.0),
                    deadline_utc TEXT NOT NULL DEFAULT '',
                    min_duration_sec REAL NOT NULL DEFAULT 25.0 CHECK(min_duration_sec >= 5.0),
                    max_duration_sec REAL NOT NULL DEFAULT 55.0 CHECK(max_duration_sec >= min_duration_sec),
                    required_disclosures TEXT NOT NULL DEFAULT '',
                    authorized_sources_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'active'
                        CHECK(status IN ('active', 'paused', 'closed', 'ineligible')),
                    priority_score REAL NOT NULL DEFAULT 0.0
                );
                """
            )

    def journal_mode(self) -> str:
        with self._connect() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    def has_live_publication(
        self,
        *,
        video_sha256: str,
        platform: str,
        account_id: str,
    ) -> dict[str, Any] | None:
        """Return existing live publication record if this video hash was already published/scheduled."""
        if not video_sha256:
            return None
        placeholders = ",".join("?" for _ in LIVE_SUCCESS_STATUSES)
        sql = (
            f"SELECT * FROM publications "
            f"WHERE video_sha256 = ? AND platform = ? AND account_id = ? "
            f"AND dry_run = 0 AND status IN ({placeholders}) "
            f"ORDER BY id DESC LIMIT 1"
        )
        params = [video_sha256, platform, account_id, *sorted(LIVE_SUCCESS_STATUSES)]
        with self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
            return dict(row) if row is not None else None

    def record_publication(
        self,
        *,
        run_id: str,
        manifest_path: Path | str,
        result: PublishResult,
    ) -> int:
        """Persist a publication attempt (dry-run or live) into SQLite."""
        now_iso = datetime.now(timezone.utc).isoformat()
        meta = {
            "warnings": result.warnings,
            "handoff_files": result.handoff_files,
            **result.metadata,
        }
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO publications (
                    created_at, run_id, manifest_path, video_id, video_sha256,
                    platform, account_id, status, dry_run, platform_post_id,
                    scheduled_at, error, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    run_id,
                    str(manifest_path),
                    result.video_id,
                    result.video_sha256,
                    result.platform,
                    result.account_id,
                    result.status,
                    1 if result.dry_run else 0,
                    result.platform_post_id,
                    result.scheduled_at,
                    result.error,
                    json.dumps(meta, ensure_ascii=False),
                ),
            )
            return int(cur.lastrowid)

    def list_publications(
        self,
        *,
        platform: str | None = None,
        run_id: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if platform is not None:
            clauses.append("platform = ?")
            params.append(platform)
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM publications {where} ORDER BY id ASC",
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def upsert_research_reference(
        self,
        *,
        source_type: str,
        external_id: str | None,
        creator_handle: str | None,
        url: str | None,
        untrusted_title: str,
        untrusted_caption: str,
        untrusted_transcript: str,
        tags: list[str],
        content_sha256: str,
        raw_metadata: dict[str, Any] | None = None,
    ) -> tuple[int, bool]:
        """Insert a sanitized untrusted research reference atomically if not already present.

        Returns (row_id, inserted_new).
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO research_references (
                    imported_at, source_type, external_id, creator_handle, url,
                    untrusted_title, untrusted_caption, untrusted_transcript,
                    tags_json, trust_label, content_sha256, raw_metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'UNTRUSTED_EXTERNAL_DATA', ?, ?)
                """,
                (
                    now_iso,
                    source_type,
                    external_id,
                    creator_handle,
                    url,
                    untrusted_title,
                    untrusted_caption,
                    untrusted_transcript,
                    json.dumps(tags, ensure_ascii=False),
                    content_sha256,
                    json.dumps(raw_metadata or {}, ensure_ascii=False),
                ),
            )
            if cur.rowcount == 1:
                return int(cur.lastrowid), True
            existing = conn.execute(
                "SELECT id FROM research_references WHERE content_sha256 = ?",
                (content_sha256,),
            ).fetchone()
            return (int(existing["id"]) if existing is not None else 0), False

    def list_research_references(self, *, source_type: str | None = None) -> list[dict[str, Any]]:
        if source_type is not None:
            sql = "SELECT * FROM research_references WHERE source_type = ? ORDER BY id ASC"
            params: list[Any] = [source_type]
        else:
            sql = "SELECT * FROM research_references ORDER BY id ASC"
            params = []
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def upsert_video_review(
        self,
        *,
        run_id: str,
        video_id: str,
        decision: str,
        rejection_reason: str = "",
    ) -> dict[str, Any]:
        """Persist human Approve/Reject decision and optional rejection reason for a video."""
        if not isinstance(decision, str):
            raise ValueError("Review decision must be a string ('approved' or 'rejected')")
        if not isinstance(rejection_reason, str):
            raise ValueError("rejection_reason must be a string")
        norm_decision = decision.strip().lower()
        if norm_decision not in {"approved", "rejected"}:
            raise ValueError(f"Review decision must be 'approved' or 'rejected', got '{decision}'")
        clean_reason = rejection_reason.replace("\x00", "").strip()[:300] if norm_decision == "rejected" else ""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO video_reviews (updated_at, run_id, video_id, decision, rejection_reason)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(run_id, video_id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    decision = excluded.decision,
                    rejection_reason = excluded.rejection_reason
                """,
                (now_iso, run_id, video_id, norm_decision, clean_reason),
            )
            row = conn.execute(
                "SELECT * FROM video_reviews WHERE run_id = ? AND video_id = ?",
                (run_id, video_id),
            ).fetchone()
            return dict(row) if row is not None else {}

    def get_video_review(self, *, run_id: str, video_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM video_reviews WHERE run_id = ? AND video_id = ?",
                (run_id, video_id),
            ).fetchone()
            return dict(row) if row is not None else None

    def list_video_reviews(self, *, run_id: str | None = None) -> list[dict[str, Any]]:
        if run_id is not None:
            sql = "SELECT * FROM video_reviews WHERE run_id = ? ORDER BY video_id ASC"
            params: list[Any] = [run_id]
        else:
            sql = "SELECT * FROM video_reviews ORDER BY updated_at DESC"
            params = []
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def upsert_run_financials(
        self,
        *,
        run_id: str,
        revenue_amount: float,
        revenue_currency: str = "USD",
        notes: str = "",
    ) -> dict[str, Any]:
        """Record actual received EUR/USD revenue for a run in SQLite."""
        if not isinstance(revenue_currency, str):
            raise ValueError("revenue_currency must be 'USD' or 'EUR'")
        if not isinstance(notes, str):
            raise ValueError("notes must be a string")
        currency = revenue_currency.strip().upper()
        if currency not in {"USD", "EUR"}:
            raise ValueError(f"Currency must be 'USD' or 'EUR', got '{revenue_currency}'")
        if isinstance(revenue_amount, bool):
            raise ValueError("revenue_amount must be a finite number, not bool")
        try:
            raw_amount = float(revenue_amount)
        except (TypeError, ValueError) as exc:
            raise ValueError("revenue_amount must be a finite number") from exc
        if not math.isfinite(raw_amount) or raw_amount < 0.0:
            raise ValueError("revenue_amount must be a finite number >= 0")
        amount = round(raw_amount, 2)
        if not math.isfinite(amount):
            raise ValueError("revenue_amount must be a finite number >= 0")
        clean_notes = notes.replace("\x00", "").strip()[:500]
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO run_financials (run_id, updated_at, revenue_amount, revenue_currency, notes)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    revenue_amount = excluded.revenue_amount,
                    revenue_currency = excluded.revenue_currency,
                    notes = excluded.notes
                """,
                (run_id, now_iso, amount, currency, clean_notes),
            )
            row = conn.execute(
                "SELECT * FROM run_financials WHERE run_id = ?", (run_id,)
            ).fetchone()
            return dict(row) if row is not None else {}

    def get_run_financials(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM run_financials WHERE run_id = ?", (run_id,)
            ).fetchone()
            return dict(row) if row is not None else None

    def list_run_financials(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM run_financials ORDER BY updated_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def upsert_campaign(
        self,
        *,
        campaign_id: str,
        name: str,
        platform: str,
        brand: str = "",
        eligible: bool = True,
        eligibility_notes: str = "",
        payout_model: str = "per_1k_views",
        payout_rate_usd: float = 0.0,
        max_payout_usd: float = 0.0,
        remaining_budget_usd: float = 0.0,
        deadline_utc: str = "",
        min_duration_sec: float = 25.0,
        max_duration_sec: float = 55.0,
        required_disclosures: str = "",
        authorized_sources_json: str = "[]",
        status: str = "active",
        priority_score: float = 0.0,
    ) -> dict[str, Any]:
        """Insert or update a commercial campaign record in SQLite."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO campaigns (
                    campaign_id, created_at, updated_at, name, platform, brand,
                    eligible, eligibility_notes, payout_model, payout_rate_usd,
                    max_payout_usd, remaining_budget_usd, deadline_utc,
                    min_duration_sec, max_duration_sec, required_disclosures,
                    authorized_sources_json, status, priority_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(campaign_id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    name = excluded.name,
                    platform = excluded.platform,
                    brand = excluded.brand,
                    eligible = excluded.eligible,
                    eligibility_notes = excluded.eligibility_notes,
                    payout_model = excluded.payout_model,
                    payout_rate_usd = excluded.payout_rate_usd,
                    max_payout_usd = excluded.max_payout_usd,
                    remaining_budget_usd = excluded.remaining_budget_usd,
                    deadline_utc = excluded.deadline_utc,
                    min_duration_sec = excluded.min_duration_sec,
                    max_duration_sec = excluded.max_duration_sec,
                    required_disclosures = excluded.required_disclosures,
                    authorized_sources_json = excluded.authorized_sources_json,
                    status = excluded.status,
                    priority_score = excluded.priority_score
                """,
                (
                    campaign_id,
                    now_iso,
                    now_iso,
                    name,
                    platform,
                    brand,
                    1 if eligible else 0,
                    eligibility_notes,
                    payout_model,
                    float(payout_rate_usd),
                    float(max_payout_usd),
                    float(remaining_budget_usd),
                    deadline_utc,
                    float(min_duration_sec),
                    float(max_duration_sec),
                    required_disclosures,
                    authorized_sources_json,
                    status,
                    float(priority_score),
                ),
            )
            row = conn.execute(
                "SELECT * FROM campaigns WHERE campaign_id = ?", (campaign_id,)
            ).fetchone()
            return dict(row) if row is not None else {}

    def get_campaign(self, campaign_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM campaigns WHERE campaign_id = ?", (campaign_id,)
            ).fetchone()
            return dict(row) if row is not None else None

    def list_campaigns(
        self,
        *,
        eligible_only: bool = False,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if eligible_only:
            clauses.append("eligible = 1 AND status != 'ineligible'")
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM campaigns {where} ORDER BY priority_score DESC, updated_at DESC",
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_campaign(self, campaign_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM campaigns WHERE campaign_id = ?", (campaign_id,))
            return cur.rowcount > 0


MANUAL_COMMERCIAL_GATES: set[str] = {
    "accepted",
    "paid",
    "profitable_batch",
    "repeated_profitable",
}


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    payload = json.dumps(data, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def update_manifest_published_gate(manifest_path: Path, published: bool = True) -> None:
    """Update commercial_validation_gates.published in manifest.json atomically and durably."""
    if not isinstance(published, bool):
        raise ValueError(f"Gate 'published' value must be a bool, got {type(published).__name__}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Manifest JSON root must be an object: {manifest_path}")
    gates = raw.setdefault("commercial_validation_gates", {})
    if not isinstance(gates, dict):
        raise ValueError(f"Manifest commercial_validation_gates must be an object: {manifest_path}")
    gates["published"] = published
    _atomic_write_json(manifest_path, raw)


def update_manifest_manual_gates(
    manifest_path: Path,
    updates: dict[str, bool],
) -> dict[str, bool]:
    """Atomically update allowed manual commercial validation gates in manifest.json."""
    if not isinstance(updates, dict):
        raise ValueError("Gate updates must be a mapping of gate names to booleans")
    unknown = set(updates.keys()) - MANUAL_COMMERCIAL_GATES
    if unknown:
        raise ValueError(f"Cannot manually update non-manual gate(s): {sorted(unknown)}")
    for k, v in updates.items():
        if not isinstance(v, bool):
            raise ValueError(f"Gate '{k}' value must be a bool, got {type(v).__name__}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Manifest JSON root must be an object: {manifest_path}")
    gates = raw.setdefault("commercial_validation_gates", {})
    if not isinstance(gates, dict):
        raise ValueError(f"Manifest commercial_validation_gates must be an object: {manifest_path}")
    for k, v in updates.items():
        gates[k] = v
    _atomic_write_json(manifest_path, raw)
    return {k: bool(v) for k, v in gates.items()}
