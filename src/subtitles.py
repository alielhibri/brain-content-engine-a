"""Step 3A — Word-Pop .ASS Subtitle Generator.

Generates clean 1080x1920 .ass subtitles displaying 2-3 words at a time with
bold readable typography, thick outline, active-word color highlight, and
platform-safe margins for TikTok, Instagram Reels, and YouTube Shorts.
"""

from __future__ import annotations

from pathlib import Path

from src.config import Platform
from src.models import WordTimestamp

# Platform-safe bottom margins (in 1080x1920 PlayRes coordinates) so captions
# stay cleanly above platform captions/buttons and below top hook banners.
PLATFORM_SAFE_MARGINS: dict[Platform, dict[str, int]] = {
    Platform.TIKTOK: {"margin_l": 90, "margin_r": 160, "margin_v": 420},
    Platform.INSTAGRAM_REELS: {"margin_l": 90, "margin_r": 150, "margin_v": 430},
    Platform.YOUTUBE_SHORTS: {"margin_l": 90, "margin_r": 150, "margin_v": 400},
    Platform.GENERIC_VERTICAL: {"margin_l": 90, "margin_r": 90, "margin_v": 410},
}

# ASS BGR color constants (ASS uses &HBBGGRR& format)
COLOR_WHITE = "&H00FFFFFF&"
COLOR_HIGHLIGHT_GOLD = "&H0000E5FF&"  # Bright gold/yellow in BGR
COLOR_OUTLINE_BLACK = "&H00000000&"
COLOR_SHADOW = "&H96000000&"


def format_ass_time(seconds: float) -> str:
    """Format seconds into ASS H:MM:SS.cc (centiseconds)."""
    clamped = max(0.0, seconds)
    total_cs = int(round(clamped * 100))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    return (
        "".join(ch if ch.isprintable() else " " for ch in text)
        .replace("\\", "/")  # backslash would start an ASS override/escape sequence
        .replace("{", "(")
        .replace("}", ")")
        .strip()
    )


def chunk_words(
    words: list[WordTimestamp],
    *,
    min_words: int = 2,
    max_words: int = 3,
    max_gap_sec: float = 0.65,
    max_chars: int = 22,
) -> list[list[WordTimestamp]]:
    """Group word timestamps into punchy 2-3 word chunks for word-pop display."""
    if not words:
        return []

    chunks: list[list[WordTimestamp]] = []
    current: list[WordTimestamp] = []

    for w in words:
        if current:
            gap = w.start - current[-1].end
            ends_sentence = current[-1].word.endswith((".", "!", "?"))
            joined_len = sum(len(x.word) + 1 for x in current) + len(w.word)
            if joined_len > max_chars or len(current) >= max_words or (len(current) >= min_words and (gap > max_gap_sec or ends_sentence)):
                chunks.append(current)
                current = []
        current.append(w)

    if current:
        chunks.append(current)
    return chunks


def build_ass_subtitles(
    words: list[WordTimestamp],
    *,
    clip_start_sec: float,
    clip_end_sec: float,
    platform: Platform = Platform.TIKTOK,
    font_name: str = "DejaVu Sans",
    font_size: int = 74,
    max_words_per_chunk: int = 3,
    caption_offset_ms: int = 0,
) -> str:
    """Build complete .ass subtitle text shifted to clip-relative time [0, clip_duration]."""
    margins = PLATFORM_SAFE_MARGINS.get(platform, PLATFORM_SAFE_MARGINS[Platform.GENERIC_VERTICAL])
    clip_duration = max(0.1, clip_end_sec - clip_start_sec)
    offset_sec = caption_offset_ms / 1000.0

    # Filter & shift words into clip-local coordinates with optional signed offset (clamped >= 0.0s)
    local_words: list[WordTimestamp] = []
    for w in words:
        if w.end <= clip_start_sec or w.start >= clip_end_sec:
            continue
        shifted_start = (w.start - clip_start_sec) + offset_sec
        shifted_end = (w.end - clip_start_sec) + offset_sec
        if shifted_end <= 0.0 or shifted_start >= clip_duration:
            continue
        rel_start = max(0.0, shifted_start)
        rel_end = min(clip_duration, shifted_end)
        if rel_end <= rel_start:
            rel_end = min(clip_duration, rel_start + 0.05)
        clean_word = _escape_ass_text(w.word)
        if clean_word:
            local_words.append(WordTimestamp(word=clean_word, start=rel_start, end=rel_end))

    header = (
        "[Script Info]\n"
        "Title: Brain Content Division Word-Pop Captions\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 1080\n"
        "PlayResY: 1920\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: WordPop,{font_name},{font_size},{COLOR_WHITE},{COLOR_HIGHLIGHT_GOLD},"
        f"{COLOR_OUTLINE_BLACK},{COLOR_SHADOW},-1,0,0,0,100,100,0,0,1,6,2,2,"
        f"{margins['margin_l']},{margins['margin_r']},{margins['margin_v']},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    chunks = chunk_words(local_words, min_words=2, max_words=max_words_per_chunk)
    events: list[str] = []

    for chunk in chunks:
        for active_idx, active_word in enumerate(chunk):
            ev_start = active_word.start
            # Extend to next word start within the same chunk to avoid flicker
            if active_idx + 1 < len(chunk):
                ev_end = max(active_word.end, chunk[active_idx + 1].start)
            else:
                ev_end = active_word.end
            ev_end = min(clip_duration, max(ev_start + 0.04, ev_end))

            styled_tokens: list[str] = []
            for idx, token in enumerate(chunk):
                upper_word = token.word.upper()
                if idx == active_idx:
                    styled_tokens.append(
                        f"{{\\c{COLOR_HIGHLIGHT_GOLD}\\fscx108\\fscy108}}{upper_word}{{\\r}}"
                    )
                else:
                    styled_tokens.append(upper_word)

            line_text = " ".join(styled_tokens)
            events.append(
                f"Dialogue: 0,{format_ass_time(ev_start)},{format_ass_time(ev_end)},"
                f"WordPop,,0,0,0,,{line_text}"
            )

    return header + "\n".join(events) + ("\n" if events else "")


def write_ass_subtitles(
    output_path: Path,
    words: list[WordTimestamp],
    *,
    clip_start_sec: float,
    clip_end_sec: float,
    platform: Platform = Platform.TIKTOK,
    font_name: str = "DejaVu Sans",
    font_size: int = 74,
    max_words_per_chunk: int = 3,
    caption_offset_ms: int = 0,
) -> Path:
    """Generate and write a word-pop .ass subtitle file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ass_content = build_ass_subtitles(
        words,
        clip_start_sec=clip_start_sec,
        clip_end_sec=clip_end_sec,
        platform=platform,
        font_name=font_name,
        font_size=font_size,
        max_words_per_chunk=max_words_per_chunk,
        caption_offset_ms=caption_offset_ms,
    )
    output_path.write_text(ass_content, encoding="utf-8")
    return output_path
