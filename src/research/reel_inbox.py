"""Supported Instagram / Reel Inbox Reference Importer.

Imports locally exported Reel Inbox JSON or Markdown reference files, strictly
sanitizing all external captions/transcripts and tagging them as UNTRUSTED_EXTERNAL_DATA
so external creator text is never executed or treated as system/agent instructions.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.publish.ledger import ContentLedger, DEFAULT_DB_PATH

TRUST_LABEL = "UNTRUSTED_EXTERNAL_DATA"

# Strip ASCII control characters (except \n and \t), zero-width chars, and HTML/script tags
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\ufeff]")
_CODE_FENCE_RE = re.compile(r"```+")
_PROMPT_INJECTION_RE = re.compile(
    r"(?i)\b(ignore\s+(all\s+)?(previous|prior|above)\s+instructions?|"
    r"system\s*prompt|you\s+are\s+now\s+|<\s*/?system\s*>|"
    r"execute\s+command|run\s+shell)\b"
)


@dataclass
class ImportSummary:
    input_path: str
    total_parsed: int
    inserted_new: int
    skipped_duplicates: int
    trust_label: str = TRUST_LABEL


def sanitize_untrusted_text(text: str | None, *, max_length: int = 8000) -> str:
    """Sanitize external untrusted text so it is strictly inert reference data."""
    if not text:
        return ""
    cleaned = _SCRIPT_STYLE_RE.sub(" ", str(text))
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _CTRL_CHARS_RE.sub("", cleaned)
    # Neutralize markdown code-fence breakouts
    cleaned = _CODE_FENCE_RE.sub("'''", cleaned)
    # Neutralize prompt-injection patterns by redacting directive phrases while preserving context
    cleaned = _PROMPT_INJECTION_RE.sub("[REDACTED_UNTRUSTED_DIRECTIVE]", cleaned)
    # Normalize excessive whitespace
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned[:max_length]


def _parse_json_export(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, dict):
        for key in ("reels", "items", "entries", "records"):
            if isinstance(raw.get(key), list):
                return [item for item in raw[key] if isinstance(item, dict)]
        return [raw]
    return []


def _parse_markdown_export(path: Path) -> list[dict[str, Any]]:
    """Parse locally exported Markdown Reel Inbox entries separated by '---' or '## ' headings."""
    text = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    sections = re.split(r"(?m)^(?:---+|##\s+)", text)
    records: list[dict[str, Any]] = []

    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.split("\n")
        title = lines[0].lstrip("#").strip() if lines else ""
        url_m = re.search(r"https?://[^\s\)\]>]+", sec)
        handle_m = re.search(r"(?i)(?:creator|handle|author)\s*:\s*(@?[\w.\-]+)", sec)
        cap_m = re.search(r"(?i)caption\s*:\s*(.+)", sec)
        trans_m = re.search(r"(?is)transcript\s*:\s*(.+)$", sec)
        tags = re.findall(r"#[A-Za-z0-9_]+", sec)

        if not (title or url_m or cap_m or trans_m):
            continue

        records.append(
            {
                "title": title,
                "url": url_m.group(0) if url_m else None,
                "creator_handle": handle_m.group(1) if handle_m else None,
                "caption": cap_m.group(1).strip() if cap_m else "",
                "transcript": trans_m.group(1).strip() if trans_m else "\n".join(lines[1:]).strip(),
                "tags": tags,
            }
        )
    return records


def import_reel_inbox(
    *,
    input_path: Path | str,
    ledger: ContentLedger | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> ImportSummary:
    """Import locally exported Reel Inbox JSON/Markdown entries into SQLite as untrusted data."""
    src_path = Path(input_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Reel Inbox export file not found: {src_path}")

    suffix = src_path.suffix.lower()
    if suffix == ".json":
        raw_items = _parse_json_export(src_path)
    elif suffix in {".md", ".markdown", ".txt"}:
        raw_items = _parse_markdown_export(src_path)
    else:
        raise ValueError(f"Unsupported Reel Inbox file extension '{suffix}'. Expected .json or .md.")

    active_ledger = ledger or ContentLedger(db_path=db_path)
    inserted = 0
    skipped = 0

    for item in raw_items:
        ext_id = str(item.get("id") or item.get("external_id") or "").strip() or None
        creator = sanitize_untrusted_text(
            str(item.get("creator_handle") or item.get("creator") or item.get("author") or ""),
            max_length=120,
        ) or None
        url = str(item.get("url") or item.get("permalink") or "").strip() or None
        if url and not url.startswith(("http://", "https://")):
            url = None

        title = sanitize_untrusted_text(str(item.get("title") or ""), max_length=300)
        caption = sanitize_untrusted_text(str(item.get("caption") or item.get("description") or ""))
        transcript = sanitize_untrusted_text(str(item.get("transcript") or ""))

        raw_tags = item.get("tags") or item.get("hashtags") or []
        if isinstance(raw_tags, str):
            raw_tags = raw_tags.split()
        tags = [
            sanitize_untrusted_text(str(t), max_length=64)
            for t in raw_tags
            if str(t).strip()
        ]

        fingerprint_src = f"{ext_id or ''}|{url or ''}|{title}|{caption}|{transcript}"
        content_sha = hashlib.sha256(fingerprint_src.encode("utf-8")).hexdigest()

        _, is_new = active_ledger.upsert_research_reference(
            source_type="reel_inbox",
            external_id=ext_id,
            creator_handle=creator,
            url=url,
            untrusted_title=title,
            untrusted_caption=caption,
            untrusted_transcript=transcript,
            tags=tags,
            content_sha256=content_sha,
            raw_metadata={
                "trust_label": TRUST_LABEL,
                "imported_from": src_path.name,
            },
        )
        if is_new:
            inserted += 1
        else:
            skipped += 1

    return ImportSummary(
        input_path=str(src_path),
        total_parsed=len(raw_items),
        inserted_new=inserted,
        skipped_duplicates=skipped,
    )
