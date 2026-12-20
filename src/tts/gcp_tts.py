"""Official Google Cloud Text-to-Speech REST adapter (Neural2 / Chirp voices).

Uses Authorization: Bearer or X-Goog-Api-Key headers (never query-string secret leakage),
applies redact_secrets() on all error paths, and tracks exact character counts and USD cost.
"""

from __future__ import annotations

import base64
import binascii
import io
import os
import re
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

import httpx

from src.publish.base import load_secret, redact_secrets
from src.tts.base import (
    TTSProvider,
    TTSResult,
    estimate_word_timestamps,
    probe_wav_duration,
    sanitize_tts_text,
)

GCP_TTS_ENDPOINT = "https://texttospeech.googleapis.com/v1/text:synthesize"
GCP_TTS_MAX_BYTES = 5000  # Official Google Cloud TTS hard limit per request (UTF-8 bytes)
TRANSIENT_HTTP_CODES = {408, 429, 500, 502, 503, 504}
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Published Google Cloud TTS pricing per 1M characters (USD) after monthly free tier.
DEFAULT_GCP_TTS_PRICING_PER_1M: dict[str, float] = {
    "standard": 4.00,
    "wavenet": 16.00,
    "neural2": 16.00,
    "chirp": 30.00,
    "studio": 160.00,
}


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def split_text_for_gcp_byte_limit(text: str, max_bytes: int = GCP_TTS_MAX_BYTES) -> list[str]:
    """Split text into chunks strictly <= max_bytes UTF-8 bytes at sentence/word/char boundaries."""
    if max_bytes < 16:
        raise ValueError("max_bytes must be >= 16")
    clean = sanitize_tts_text(text)
    if not clean:
        return []
    if _utf8_len(clean) <= max_bytes:
        return [clean]

    def _split_long_token(token: str) -> list[str]:
        parts: list[str] = []
        buf: list[str] = []
        buf_bytes = 0
        for ch in token:
            ch_b = _utf8_len(ch)
            if buf and buf_bytes + ch_b > max_bytes:
                parts.append("".join(buf))
                buf = [ch]
                buf_bytes = ch_b
            else:
                buf.append(ch)
                buf_bytes += ch_b
        if buf:
            parts.append("".join(buf))
        return parts

    def _pack_units(units: list[str], sep: str) -> list[str]:
        chunks: list[str] = []
        current = ""
        sep_b = _utf8_len(sep)
        for unit in units:
            unit = unit.strip()
            if not unit:
                continue
            u_b = _utf8_len(unit)
            if u_b > max_bytes:
                if current:
                    chunks.append(current)
                    current = ""
                if sep == " ":
                    # Single word exceeds byte limit; split on UTF-8 character boundaries
                    chunks.extend(_split_long_token(unit))
                else:
                    # Single sentence exceeds byte limit; split by words
                    chunks.extend(_pack_units(unit.split(), " "))
                continue
            if not current:
                current = unit
            elif _utf8_len(current) + sep_b + u_b <= max_bytes:
                current = f"{current}{sep}{unit}"
            else:
                chunks.append(current)
                current = unit
        if current:
            chunks.append(current)
        return chunks

    sentences = _SENTENCE_SPLIT_RE.split(clean)
    return _pack_units(sentences, " ")


def _parse_wav_chunk(wav_bytes: bytes) -> tuple[tuple[int, int, int], bytes, float]:
    """Parse a PCM WAV byte buffer and return ((nchannels, sampwidth, framerate), frames, duration_sec)."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            frames = wf.readframes(nframes)
    except (wave.Error, EOFError, OSError) as exc:
        raise RuntimeError(f"Google Cloud TTS returned invalid WAV audio: {exc}") from None

    if framerate <= 0 or nframes <= 0:
        raise RuntimeError("Google Cloud TTS returned zero-duration WAV audio.")
    duration_sec = nframes / float(framerate)
    return (nchannels, sampwidth, framerate), frames, duration_sec


class GoogleCloudTTSProvider(TTSProvider):
    """Official Google Cloud Text-to-Speech REST provider (Neural2 / Chirp)."""

    provider_name = "gcp_tts"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        access_token: str | None = None,
        voice_name: str = "en-US-Neural2-J",
        language_code: str = "en-US",
        speaking_rate: float = 1.05,
        sample_rate_hz: int = 24000,
        credentials_path: Path | None = None,
        pricing_per_1m: dict[str, float] | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout_sec: float = 45.0,
        max_retries: int = 3,
        retry_backoff_sec: float = 1.0,
        max_bytes_per_request: int = GCP_TTS_MAX_BYTES,
    ) -> None:
        self.access_token = access_token or load_secret(
            "GOOGLE_CLOUD_TTS_ACCESS_TOKEN", "gcp_tts_access_token", credentials_path
        )
        self.api_key = api_key or load_secret(
            "GOOGLE_CLOUD_TTS_API_KEY", "gcp_tts_api_key", credentials_path
        )
        if not self.access_token and not self.api_key:
            raise ValueError(
                "Missing Google Cloud TTS credentials. Set GOOGLE_CLOUD_TTS_ACCESS_TOKEN "
                "or GOOGLE_CLOUD_TTS_API_KEY, or use PiperTTSProvider / --mock-tts."
            )
        self.voice_name = voice_name
        self.language_code = language_code
        self.speaking_rate = speaking_rate
        self.sample_rate_hz = sample_rate_hz
        self.pricing_per_1m = pricing_per_1m or DEFAULT_GCP_TTS_PRICING_PER_1M
        self._transport = transport
        self.timeout_sec = timeout_sec
        self.max_retries = max(0, min(max_retries, 6))
        self.retry_backoff_sec = max(0.0, retry_backoff_sec)
        self.max_bytes_per_request = max(64, min(max_bytes_per_request, GCP_TTS_MAX_BYTES))

    def _voice_tier(self) -> str:
        lower = self.voice_name.lower()
        if "chirp" in lower:
            return "chirp"
        if "neural2" in lower:
            return "neural2"
        if "wavenet" in lower:
            return "wavenet"
        if "studio" in lower:
            return "studio"
        return "standard"

    def estimate_cost_usd(self, char_count: int) -> float:
        tier = self._voice_tier()
        rate = self.pricing_per_1m.get(tier, DEFAULT_GCP_TTS_PRICING_PER_1M["neural2"])
        return round((max(0, char_count) / 1_000_000.0) * rate, 8)

    def _redact(self, text: str, max_len: int = 300) -> str:
        # Always redact BEFORE truncating so secrets spanning the truncation boundary never leak
        return redact_secrets(text, self.access_token, self.api_key)[:max_len]

    def _synthesize_chunk(
        self,
        client: httpx.Client,
        headers: dict[str, str],
        chunk_text: str,
    ) -> bytes:
        payload = {
            "input": {"text": chunk_text},
            "voice": {
                "languageCode": self.language_code,
                "name": self.voice_name,
            },
            "audioConfig": {
                "audioEncoding": "LINEAR16",
                "sampleRateHertz": self.sample_rate_hz,
                "speakingRate": self.speaking_rate,
            },
        }

        resp: httpx.Response | None = None
        last_err: str | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = client.post(GCP_TTS_ENDPOINT, headers=headers, json=payload)
            except httpx.HTTPError as exc:
                last_err = self._redact(str(exc))
                if attempt < self.max_retries:
                    if self.retry_backoff_sec > 0:
                        time.sleep(self.retry_backoff_sec * (2**attempt))
                    continue
                raise RuntimeError(
                    f"Google Cloud TTS request error after {self.max_retries + 1} attempts: {last_err}"
                ) from None

            if resp.status_code in TRANSIENT_HTTP_CODES:
                safe_body = self._redact(resp.text)
                last_err = f"HTTP {resp.status_code}: {safe_body}"
                if attempt < self.max_retries:
                    delay = self.retry_backoff_sec * (2**attempt)
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after:
                        try:
                            delay = min(30.0, max(0.0, float(retry_after)))
                        except ValueError:
                            pass
                    if delay > 0:
                        time.sleep(delay)
                    continue
                raise RuntimeError(
                    f"Google Cloud TTS API failed after {self.max_retries + 1} attempts ({last_err})"
                )

            if resp.status_code != 200:
                safe_body = self._redact(resp.text)
                raise RuntimeError(
                    f"Google Cloud TTS API failed (HTTP {resp.status_code}): {safe_body}"
                )
            break

        assert resp is not None
        try:
            data = resp.json()
        except ValueError:
            safe_body = self._redact(resp.text)
            raise RuntimeError(
                f"Google Cloud TTS returned non-JSON response: {safe_body}"
            ) from None

        if not isinstance(data, dict):
            raise RuntimeError("Google Cloud TTS JSON response root must be an object.")
        audio_b64 = data.get("audioContent")
        if not isinstance(audio_b64, str) or not audio_b64.strip():
            raise RuntimeError("Google Cloud TTS response missing 'audioContent'.")

        try:
            return base64.b64decode(audio_b64, validate=True)
        except (binascii.Error, ValueError):
            raise RuntimeError("Google Cloud TTS returned invalid base64 in 'audioContent'.") from None

    def synthesize(
        self,
        text: str,
        output_path: Path,
        **options: Any,
    ) -> TTSResult:
        del options
        chunks = split_text_for_gcp_byte_limit(text, max_bytes=self.max_bytes_per_request)
        if not chunks:
            raise ValueError("Cannot synthesize empty text with GoogleCloudTTSProvider.")

        headers: dict[str, str] = {"Content-Type": "application/json; charset=UTF-8"}
        if self.access_token:
            headers["Authorization"] = f"Bearer {self.access_token}"
        elif self.api_key:
            headers["X-Goog-Api-Key"] = self.api_key

        wav_params: tuple[int, int, int] | None = None
        pcm_parts: list[bytes] = []
        all_timestamps = []
        offset_sec = 0.0

        with httpx.Client(transport=self._transport, timeout=self.timeout_sec) as client:
            for chunk_text in chunks:
                wav_bytes = self._synthesize_chunk(client, headers, chunk_text)
                params, frames, chunk_dur = _parse_wav_chunk(wav_bytes)
                if wav_params is None:
                    wav_params = params
                elif params != wav_params:
                    raise RuntimeError(
                        f"Google Cloud TTS returned mismatched WAV format across chunks: "
                        f"{params} vs {wav_params}"
                    )
                pcm_parts.append(frames)
                all_timestamps.extend(
                    estimate_word_timestamps(chunk_text, chunk_dur, offset_sec=offset_sec)
                )
                offset_sec += chunk_dur

        assert wav_params is not None
        nchannels, sampwidth, framerate = wav_params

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
            with wave.open(str(tmp_path), "wb") as wf:
                wf.setnchannels(nchannels)
                wf.setsampwidth(sampwidth)
                wf.setframerate(framerate)
                for part in pcm_parts:
                    wf.writeframes(part)
            duration_sec = probe_wav_duration(tmp_path)
            if duration_sec <= 0.0:
                raise RuntimeError("Google Cloud TTS produced zero-duration WAV output.")
            os.replace(tmp_path, wav_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

        char_count = sum(len(c) for c in chunks)
        cost_usd = self.estimate_cost_usd(char_count)

        return TTSResult(
            audio_path=wav_path,
            word_timestamps=all_timestamps,
            char_count=char_count,
            estimated_cost_usd=cost_usd,
            duration_sec=duration_sec,
            provider_name=self.provider_name,
            voice_name=self.voice_name,
        )
