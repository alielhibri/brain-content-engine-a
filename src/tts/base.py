"""Pluggable commercial-safe TTS provider interface for Brain Content Division."""

from __future__ import annotations

import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.models import WordTimestamp


@dataclass(frozen=True)
class TTSResult:
    """Result returned by a TTSProvider.synthesize call."""

    audio_path: Path
    word_timestamps: list[WordTimestamp]
    char_count: int
    estimated_cost_usd: float
    duration_sec: float
    provider_name: str
    voice_name: str

    def as_tuple(self) -> tuple[Path, list[WordTimestamp], int, float]:
        """Return the canonical 4-tuple (audio_path, word_timestamps, char_count, estimated_cost_usd)."""
        return (
            self.audio_path,
            self.word_timestamps,
            self.char_count,
            self.estimated_cost_usd,
        )


def probe_wav_duration(wav_path: Path) -> float:
    """Read exact duration of a PCM WAV file using Python's stdlib wave module."""
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        if rate <= 0:
            return 0.0
        return round(frames / float(rate), 3)


def sanitize_tts_text(text: str) -> str:
    """Strip NUL bytes and non-printable control characters, collapsing whitespace."""
    cleaned = "".join(ch if (ch.isprintable() and ch != "\x00") else " " for ch in text)
    return " ".join(cleaned.split()).strip()


def estimate_word_timestamps(
    text: str,
    duration_sec: float,
    *,
    offset_sec: float = 0.0,
) -> list[WordTimestamp]:
    """Deterministically align words across a known audio duration with punctuation weighting."""
    tokens = [tok.strip() for tok in text.split() if tok.strip()]
    if not tokens or duration_sec <= 0.0:
        return []

    weights: list[float] = []
    for tok in tokens:
        w = float(max(2, len(tok)))
        if tok.endswith((".", "!", "?")):
            w += 3.0
        elif tok.endswith((",", ";", ":")):
            w += 1.5
        weights.append(w)

    total_w = sum(weights)
    cursor = 0.0
    out: list[WordTimestamp] = []
    max_end = round(offset_sec + duration_sec, 3)
    for idx, (tok, w) in enumerate(zip(tokens, weights)):
        seg_dur = duration_sec * (w / total_w)
        start = round(offset_sec + cursor, 3)
        if out and start < out[-1].start:
            start = out[-1].start
        if start > max_end:
            start = max_end
        raw_end = offset_sec + duration_sec if idx == len(tokens) - 1 else offset_sec + min(duration_sec, cursor + seg_dur)
        end = round(min(max_end, raw_end), 3)
        if end < start:
            end = start
        elif end == start and start < max_end:
            end = round(min(max_end, start + 0.03), 3)
        out.append(WordTimestamp(word=tok, start=start, end=end))
        cursor += seg_dur
    return out


class TTSProvider(ABC):
    """Abstract commercial-safe TTS provider interface."""

    provider_name: str
    voice_name: str

    @abstractmethod
    def synthesize(
        self,
        text: str,
        output_path: Path,
        **options: Any,
    ) -> TTSResult:
        """Synthesize text to audio and return TTSResult with timestamps, char count, and USD cost."""
        raise NotImplementedError
