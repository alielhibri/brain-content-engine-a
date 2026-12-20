"""Unit tests for the commercial-safe TTS layer (Piper, Google Cloud TTS, Mock)."""

from __future__ import annotations

import base64
import io
import wave
from pathlib import Path

import httpx
import numpy as np
import pytest

from src.tts.gcp_tts import GoogleCloudTTSProvider
from src.tts.mock import MockTTSProvider
from src.tts.piper import PiperTTSProvider


def _make_sample_wav_bytes(duration_sec: float = 1.5, sample_rate: int = 24000) -> bytes:
    n = int(duration_sec * sample_rate)
    t = np.arange(n) / sample_rate
    pcm = (0.35 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_mock_tts_provider_generates_wav_and_word_timestamps(tmp_path: Path) -> None:
    tts = MockTTSProvider()
    text = "Stop scrolling right now because this workflow saves hours every week."
    res = tts.synthesize(text, tmp_path / "out.wav")
    audio_path, words, char_count, cost_usd = res.as_tuple()

    assert audio_path.exists()
    assert audio_path.stat().st_size > 10_000
    assert char_count == len(text)
    assert cost_usd == 0.0
    assert len(words) == len(text.split())
    assert words[0].start == 0.0
    assert words[-1].end <= res.duration_sec + 0.05


def test_piper_tts_raises_clear_error_when_binary_or_model_missing(tmp_path: Path) -> None:
    missing_bin = PiperTTSProvider(piper_bin="/nonexistent/piper-bin", model_path=tmp_path / "voice.onnx")
    with pytest.raises(FileNotFoundError, match="Piper TTS binary"):
        missing_bin.synthesize("hello world", tmp_path / "p.wav")

    # Existing executable (python3) but missing .onnx model file
    missing_model = PiperTTSProvider(piper_bin="python3", model_path=tmp_path / "missing.onnx")
    with pytest.raises(FileNotFoundError, match="ONNX voice model"):
        missing_model.synthesize("hello world", tmp_path / "p.wav")


def test_gcp_tts_uses_header_auth_logs_chars_and_redacts_secrets(tmp_path: Path) -> None:
    wav_b64 = base64.b64encode(_make_sample_wav_bytes(2.0)).decode("ascii")
    captured_headers: dict[str, str] = {}
    captured_url: list[str] = []

    def ok_handler(request: httpx.Request) -> httpx.Response:
        captured_url.append(str(request.url))
        captured_headers.update(dict(request.headers))
        return httpx.Response(200, json={"audioContent": wav_b64})

    secret_key = "AIzaSySUPER_SECRET_GCP_KEY_98765"
    gcp = GoogleCloudTTSProvider(
        api_key=secret_key,
        voice_name="en-US-Chirp3-HD-Charon",
        transport=httpx.MockTransport(ok_handler),
    )
    text = "Commercial safe voice synthesis with exact character tracking."
    res = gcp.synthesize(text, tmp_path / "gcp.wav")

    # Must NEVER put key in query string; must use X-Goog-Api-Key header
    assert secret_key not in captured_url[0]
    assert "?" not in captured_url[0]
    assert captured_headers.get("x-goog-api-key") == secret_key
    assert res.char_count == len(text)
    assert res.estimated_cost_usd == pytest.approx((len(text) / 1_000_000.0) * 30.0, rel=1e-5)
    assert res.audio_path.exists()
    assert len(res.word_timestamps) == len(text.split())

    # Verify redact_secrets scrubs echoed secrets from HTTP error responses
    def err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            text=f"Forbidden for key={secret_key} at https://api.test/v1?access_token=tok_leak_123",
        )

    gcp_err = GoogleCloudTTSProvider(
        api_key=secret_key,
        voice_name="en-US-Neural2-J",
        transport=httpx.MockTransport(err_handler),
    )
    with pytest.raises(RuntimeError) as exc_info:
        gcp_err.synthesize("test", tmp_path / "err.wav")
    msg = str(exc_info.value)
    assert secret_key not in msg
    assert "tok_leak_123" not in msg
    assert "[REDACTED_SECRET]" in msg
