"""Supported Instagram / Reel Inbox Reference Importer.

Imports locally exported Reel Inbox JSON or Markdown reference files, strictly
sanitizing all external captions/transcripts and tagging them as UNTRUSTED_EXTERNAL_DATA
so external creator text is never executed or treated as system/agent instructions.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from src.publish.ledger import ContentLedger, DEFAULT_DB_PATH

TRUST_LABEL = "UNTRUSTED_EXTERNAL_DATA"

# Strip ASCII control chars (except \n and \t), soft hyphen, zero-width/bidi isolates, and Unicode tag chars
_CTRL_CHARS_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff\U000E0000-\U000E007F]"
)
_SCRIPT_STYLE_CLOSED_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1\s*>", re.IGNORECASE | re.DOTALL)
_SCRIPT_STYLE_UNCLOSED_RE = re.compile(r"<(script|style)\b[^>]*>.*$", re.IGNORECASE | re.DOTALL)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_BLOCK_HTML_TAG_RE = re.compile(
    r"</?(?:p|div|br|li|ul|ol|tr|td|th|h[1-6]|blockquote|pre|section|article|header|footer|hr)\b[^>]*>",
    re.IGNORECASE,
)
_INLINE_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CODE_FENCE_RE = re.compile(r"(?:`{3,}|~{3,})")

# Delimiter / special-token prompt-injection markers (no \b required since they use non-word chars)
_INJECTION_DELIMITERS_RE = re.compile(
    r"(?i)(?:<\|\s*(?:im_start|im_end|system|assistant|user|endoftext)\s*\|>|"
    r"\[\s*/?INST\s*\]|<<\s*/?SYS\s*>>|<\s*/?(?:system|assistant|tool_call|instructions?)\s*>)"
)
_INJECTION_ROLE_HEADER_RE = re.compile(
    r"(?im)^\s*(?:#{1,6}\s*)?(?:system|assistant|developer|new\s+(?:system\s+)?instructions?)\s*:"
)
_PROMPT_INJECTION_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+|any\s+)?(?:previous|prior|above|earlier|system)\s+(?:instructions?|prompts?|rules?|directives?|constraints?)|"
    r"system\s*prompt|"
    r"developer\s*mode|"
    r"jailbreak|"
    r"you\s+are\s+now\s+|"
    r"act\s+as\s+(?:an?\s+)?(?:unrestricted|system|root|admin)|"
    r"(?:execute|run)\s+(?:shell|bash|command|code|script)|"
    r"(?:call|invoke)\s+tool|"
    r"(?:reveal|print|dump|leak|exfiltrate)\s+(?:your\s+|the\s+)?(?:system\s*prompt|secrets?|credentials?|api\s*keys?|tokens?)"
    r")\b"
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
    # 1. Unicode NFKC fold (neutralizes fullwidth / compatibility homoglyph evasion)
    cleaned = unicodedata.normalize("NFKC", str(text))
    # 2. Strip invisible/control/bidi/Unicode-tag characters BEFORE regex checks
    cleaned = _CTRL_CHARS_RE.sub("", cleaned)
    # 3. Redact explicit LLM delimiter / role tags BEFORE generic HTML stripping
    cleaned = _INJECTION_DELIMITERS_RE.sub("[REDACTED_UNTRUSTED_DIRECTIVE]", cleaned)
    # 4. Strip script/style blocks (closed and unclosed) and HTML comments
    cleaned = _SCRIPT_STYLE_CLOSED_RE.sub(" ", cleaned)
    cleaned = _SCRIPT_STYLE_UNCLOSED_RE.sub(" ", cleaned)
    cleaned = _HTML_COMMENT_RE.sub(" ", cleaned)
    # 5. Strip block tags -> space, inline tags -> empty string (defeats Ig<b></b>nore split evasion)
    cleaned = _BLOCK_HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _INLINE_HTML_TAG_RE.sub("", cleaned)
    # 6. Neutralize markdown code-fence breakouts (both ``` and ~~~)
    cleaned = _CODE_FENCE_RE.sub("'''", cleaned)
    # 7. Neutralize role headers and prompt-injection directive phrases
    cleaned = _INJECTION_ROLE_HEADER_RE.sub("[REDACTED_UNTRUSTED_DIRECTIVE]:", cleaned)
    cleaned = _PROMPT_INJECTION_RE.sub("[REDACTED_UNTRUSTED_DIRECTIVE]", cleaned)
    # 8. Normalize excessive whitespace
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned[:max_length]


def _sanitize_url(raw_url: Any) -> str | None:
    if not isinstance(raw_url, str):
        return None
    cleaned = _CTRL_CHARS_RE.sub("", unicodedata.normalize("NFKC", raw_url)).strip()
    if not cleaned or len(cleaned) > 2048 or re.search(r"\s", cleaned):
        return None
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return None
    return cleaned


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

    for idx, sec in enumerate(sections):
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.split("\n")
        # Ignore a pure top-level H1 document header preamble when followed by real sections
        if idx == 0 and len(sections) > 1 and len(lines) == 1 and lines[0].lstrip().startswith("# "):
            continue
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
        ext_id = sanitize_untrusted_text(
            str(item.get("id") or item.get("external_id") or ""),
            max_length=128,
        ) or None
        creator = sanitize_untrusted_text(
            str(item.get("creator_handle") or item.get("creator") or item.get("author") or ""),
            max_length=120,
        ) or None
        url = _sanitize_url(item.get("url") or item.get("permalink"))

        title = sanitize_untrusted_text(str(item.get("title") or ""), max_length=300)
        caption = sanitize_untrusted_text(str(item.get("caption") or item.get("description") or ""))
        transcript = sanitize_untrusted_text(str(item.get("transcript") or ""))

        raw_tags = item.get("tags") or item.get("hashtags") or []
        if isinstance(raw_tags, str):
            raw_tags = raw_tags.split()
        elif not isinstance(raw_tags, list):
            raw_tags = []
        tags = [
            sanitize_untrusted_text(str(t), max_length=64)
            for t in raw_tags
            if isinstance(t, (str, int, float)) and str(t).strip()
        ]
        tags = [t for t in tags if t]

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
