"""Lightweight SQLite (WAL mode) publication & research ledger + manifest gate updater."""

from __future__ import annotations

import json
import sqlite3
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

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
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
        """Insert a sanitized untrusted research reference if not already present.

        Returns (row_id, inserted_new).
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM research_references WHERE content_sha256 = ?",
                (content_sha256,),
            ).fetchone()
            if existing is not None:
                return int(existing["id"]), False

            cur = conn.execute(
                """
                INSERT INTO research_references (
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
            return int(cur.lastrowid), True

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


def update_manifest_published_gate(manifest_path: Path, published: bool = True) -> None:
    """Update commercial_validation_gates.published in manifest.json atomically."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    gates = raw.setdefault("commercial_validation_gates", {})
    gates["published"] = bool(published)
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(manifest_path)
