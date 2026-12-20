"""Local open-source Piper TTS provider (commercial-safe, $0/video, CPU-only)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

from src.tts.base import (
    TTSProvider,
    TTSResult,
    estimate_word_timestamps,
    probe_wav_duration,
    sanitize_tts_text,
)


class PiperTTSProvider(TTSProvider):
    """Wrapper around local Piper CLI (MIT/commercial-safe neural TTS running on CPU)."""

    provider_name = "piper"

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        piper_bin: str = "piper",
        speaker_id: int | None = None,
        length_scale: float = 0.95,
        use_nice: bool = True,
        nice_level: int = 19,
        timeout_sec: float = 120.0,
    ) -> None:
        resolved_model = model_path or os.environ.get("PIPER_VOICE_MODEL", "")
        self.model_path = Path(resolved_model) if resolved_model else None
        self.piper_bin = piper_bin
        self.speaker_id = speaker_id
        self.length_scale = length_scale
        self.use_nice = use_nice
        self.nice_level = nice_level
        self.timeout_sec = timeout_sec
        self.voice_name = self.model_path.stem if self.model_path else "piper-unset"

    def validate_installation(self) -> None:
        bin_path = Path(self.piper_bin)
        has_exec = bool(shutil.which(self.piper_bin)) or (
            bin_path.is_file() and os.access(bin_path, os.X_OK)
        )
        if not has_exec:
            raise FileNotFoundError(
                f"Piper TTS binary '{self.piper_bin}' not found or not executable. "
                "Install Piper (`pip install piper-tts` or download the Linux x86_64 release) "
                "or run with --mock-tts."
            )
        if self.model_path is None or not self.model_path.is_file():
            raise FileNotFoundError(
                f"Piper ONNX voice model not found ({self.model_path or 'PIPER_VOICE_MODEL unset'}). "
                "Download a commercial-safe voice (e.g. en_US-lessac-medium.onnx + .onnx.json) "
                "and set PIPER_VOICE_MODEL=/path/to/voice.onnx, or run with --mock-tts."
            )

    def synthesize(
        self,
        text: str,
        output_path: Path,
        **options: Any,
    ) -> TTSResult:
        del options
        self.validate_installation()
        assert self.model_path is not None

        clean_text = sanitize_tts_text(text)
        if not clean_text:
            raise ValueError("Cannot synthesize empty text with PiperTTSProvider.")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        wav_path = output_path if output_path.suffix.lower() == ".wav" else output_path.with_suffix(".wav")

        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{wav_path.stem}_",
            suffix=".tmp.wav",
            dir=str(wav_path.parent),
        )
        os.close(fd)
        tmp_path = Path(tmp_name)

        cmd: list[str] = []
        if self.use_nice and shutil.which("nice"):
            cmd.extend(["nice", "-n", str(self.nice_level)])

        cmd.extend(
            [
                self.piper_bin,
                "--model",
                str(self.model_path),
                "--output_file",
                str(tmp_path),
                "--length_scale",
                f"{self.length_scale:.2f}",
            ]
        )
        if self.speaker_id is not None:
            cmd.extend(["--speaker", str(self.speaker_id)])

        try:
            try:
                proc = subprocess.run(
                    cmd,
                    input=clean_text,
                    text=True,
                    capture_output=True,
                    timeout=self.timeout_sec,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"Piper TTS synthesis timed out after {self.timeout_sec:.1f}s"
                ) from exc

            if proc.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size == 0:
                stderr_tail = (proc.stderr or "").strip()[-400:]
                raise RuntimeError(
                    f"Piper TTS synthesis failed (exit {proc.returncode}): {stderr_tail}"
                )

            try:
                duration_sec = probe_wav_duration(tmp_path)
            except (wave.Error, EOFError, OSError) as exc:
                raise RuntimeError(f"Piper TTS produced corrupted WAV audio: {exc}") from exc

            if duration_sec <= 0.0:
                raise RuntimeError("Piper TTS produced zero-duration WAV audio.")

            os.replace(tmp_path, wav_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

        timestamps = estimate_word_timestamps(clean_text, duration_sec)
        return TTSResult(
            audio_path=wav_path,
            word_timestamps=timestamps,
            char_count=len(clean_text),
            estimated_cost_usd=0.0,
            duration_sec=duration_sec,
            provider_name=self.provider_name,
            voice_name=self.voice_name,
        )
