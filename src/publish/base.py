"""Pluggable Publisher interface, request/result models, and local credential helpers."""

from __future__ import annotations

import hashlib
import json
import os
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.models import RenderedVideoRecord

PublishPlatform = Literal["youtube", "instagram", "facebook", "tiktok"]
PublishStatus = Literal[
    "dry_run",
    "scheduled",
    "published",
    "inbox_uploaded",
    "handoff_required",
    "skipped_duplicate",
    "rejected_qa",
    "rejected_disclosure",
    "failed",
]

LIVE_SUCCESS_STATUSES: set[str] = {"scheduled", "published", "inbox_uploaded"}


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a local file in streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_iso8601_utc(ts: str) -> datetime:
    """Parse an ISO-8601 timestamp string and normalize to timezone-aware UTC."""
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        raise ValueError(
            f"Timestamp '{ts}' must include an explicit timezone offset (e.g. '2026-12-25T15:00:00Z')."
        )
    return dt.astimezone(timezone.utc)


def redact_secrets(text: str, *secrets: str | None) -> str:
    """Redact any secret tokens/keys and query-string auth parameters from error/log text."""
    redacted = str(text)
    for sec in secrets:
        if sec and len(sec) >= 4:
            redacted = redacted.replace(sec, "[REDACTED_SECRET]")
    # Also scrub common query-string secret parameters if present in URLs
    import re

    redacted = re.sub(
        r"(?i)([?&](?:access_token|key|api_key|token|client_secret)=)[^&\s'\"]+",
        r"\1[REDACTED_SECRET]",
        redacted,
    )
    return redacted


def load_secret(
    env_var: str,
    cred_key: str | None = None,
    credentials_path: Path | None = None,
) -> str | None:
    """Load a secret strictly from environment variables or a gitignored local JSON file."""
    val = os.environ.get(env_var, "").strip()
    if val:
        return val

    candidate_path = credentials_path
    if candidate_path is None:
        env_cred_path = os.environ.get("BRAIN_CREDENTIALS_FILE", "").strip()
        if env_cred_path:
            candidate_path = Path(env_cred_path)
        else:
            default_local = Path(".secrets/credentials.json")
            if default_local.exists():
                candidate_path = default_local

    if candidate_path is not None and candidate_path.exists():
        data = json.loads(candidate_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Credentials file must contain a JSON object: {candidate_path}")
        lookup_key = cred_key or env_var
        raw = data.get(lookup_key) or data.get(env_var)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return None


class PublishResult(BaseModel):
    """Outcome of scheduling or publishing a single video entry."""

    video_id: str
    video_sha256: str = ""
    platform: PublishPlatform
    account_id: str = "default"
    status: PublishStatus
    dry_run: bool = True
    platform_post_id: str | None = None
    scheduled_at: str | None = None
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)
    handoff_files: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Publisher(ABC):
    """Pluggable official-API publisher interface."""

    platform: PublishPlatform
    account_id: str = "default"

    @abstractmethod
    def validate_credentials(self) -> tuple[bool, list[str]]:
        """Validate that required API credentials/tokens are present and structurally valid."""
        raise NotImplementedError

    @abstractmethod
    def schedule_or_publish(
        self,
        video_entry: RenderedVideoRecord,
        schedule_at: datetime | None = None,
        dry_run: bool = True,
        **options: Any,
    ) -> PublishResult:
        """Schedule or publish a single QA-verified video entry."""
        raise NotImplementedError
