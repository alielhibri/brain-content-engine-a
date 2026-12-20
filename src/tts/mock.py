"""Offline synthetic speech-like TTS provider via FFmpeg for deterministic testing."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from src.tts.base import (
    TTSProvider,
    TTSResult,
    estimate_word_timestamps,
    probe_wav_duration,
    sanitize_tts_text,
)


class MockTTSProvider(TTSProvider):
    """Generates non-silent speech-like modulated WAV audio via FFmpeg + deterministic word timestamps."""

    provider_name = "mock_tts"
    voice_name = "mock-neural-v1"

    def __init__(
        self,
        *,
        words_per_sec: float = 2.6,
        min_duration_sec: float = 4.0,
        max_duration_sec: float = 55.0,
    ) -> None:
        self.words_per_sec = words_per_sec
        self.min_duration_sec = min_duration_sec
        self.max_duration_sec = max_duration_sec

    def synthesize(
        self,
        text: str,
        output_path: Path,
        **options: Any,
    ) -> TTSResult:
        clean_text = sanitize_tts_text(text)
        if not clean_text:
            raise ValueError("Cannot synthesize empty text with MockTTSProvider.")

        word_count = len(clean_text.split())
        target_dur = options.get("target_duration_sec")
        if target_dur is not None:
            dur = max(0.5, float(target_dur))
        else:
            dur = max(self.min_duration_sec, min(self.max_duration_sec, word_count / self.words_per_sec))
        dur = round(dur, 2)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        wav_path = output_path if output_path.suffix.lower() == ".wav" else output_path.with_suffix(".wav")

        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{wav_path.stem}_",
            suffix=".tmp.wav",
            dir=str(wav_path.parent),
        )
        os.close(fd)
        tmp_path = Path(tmp_name)

        try:
            # Synthesize speech-like multi-harmonic cadence WAV at 48kHz stereo
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    (
                        f"aevalsrc='0.34*(0.55+0.45*sin(2*PI*3.4*t))*"
                        f"(sin(2*PI*185*t)+0.45*sin(2*PI*370*t)+0.22*sin(2*PI*740*t))'"
                        f":d={dur:.2f}:s=48000"
                    ),
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    str(tmp_path),
                ],
                check=True,
            )
            actual_dur = probe_wav_duration(tmp_path)
            os.replace(tmp_path, wav_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

        timestamps = estimate_word_timestamps(clean_text, actual_dur)
        return TTSResult(
            audio_path=wav_path,
            word_timestamps=timestamps,
            char_count=len(clean_text),
            estimated_cost_usd=0.0,
            duration_sec=actual_dur,
            provider_name=self.provider_name,
            voice_name=self.voice_name,
        )
