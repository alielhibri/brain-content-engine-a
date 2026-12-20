"""Local open-source Piper TTS provider (commercial-safe, $0/video, CPU-only)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from src.tts.base import TTSProvider, TTSResult, estimate_word_timestamps, probe_wav_duration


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
    ) -> None:
        resolved_model = model_path or os.environ.get("PIPER_VOICE_MODEL", "")
        self.model_path = Path(resolved_model) if resolved_model else None
        self.piper_bin = piper_bin
        self.speaker_id = speaker_id
        self.length_scale = length_scale
        self.use_nice = use_nice
        self.nice_level = nice_level
        self.voice_name = self.model_path.stem if self.model_path else "piper-unset"

    def validate_installation(self) -> None:
        if not shutil.which(self.piper_bin) and not Path(self.piper_bin).exists():
            raise FileNotFoundError(
                f"Piper TTS binary '{self.piper_bin}' not found on PATH. "
                "Install Piper (`pip install piper-tts` or download the Linux x86_64 release) "
                "or run with --mock-tts."
            )
        if self.model_path is None or not self.model_path.exists():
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

        clean_text = " ".join(text.split()).strip()
        if not clean_text:
            raise ValueError("Cannot synthesize empty text with PiperTTSProvider.")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        wav_path = output_path if output_path.suffix.lower() == ".wav" else output_path.with_suffix(".wav")

        cmd: list[str] = []
        if self.use_nice and shutil.which("nice"):
            cmd.extend(["nice", "-n", str(self.nice_level)])

        cmd.extend(
            [
                self.piper_bin,
                "--model",
                str(self.model_path),
                "--output_file",
                str(wav_path),
                "--length_scale",
                f"{self.length_scale:.2f}",
            ]
        )
        if self.speaker_id is not None:
            cmd.extend(["--speaker", str(self.speaker_id)])

        proc = subprocess.run(
            cmd,
            input=clean_text,
            text=True,
            capture_output=True,
        )
        if proc.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size == 0:
            raise RuntimeError(
                f"Piper TTS synthesis failed (exit {proc.returncode}): {proc.stderr.strip()[:300]}"
            )

        duration_sec = probe_wav_duration(wav_path)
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
