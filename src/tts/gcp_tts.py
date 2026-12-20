"""Official Google Cloud Text-to-Speech REST adapter (Neural2 / Chirp voices).

Uses Authorization: Bearer or X-Goog-Api-Key headers (never query-string secret leakage),
applies redact_secrets() on all error paths, and tracks exact character counts and USD cost.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import httpx

from src.publish.base import load_secret, redact_secrets
from src.tts.base import TTSProvider, TTSResult, estimate_word_timestamps, probe_wav_duration

GCP_TTS_ENDPOINT = "https://texttospeech.googleapis.com/v1/text:synthesize"

# Published Google Cloud TTS pricing per 1M characters (USD) after monthly free tier.
DEFAULT_GCP_TTS_PRICING_PER_1M: dict[str, float] = {
    "standard": 4.00,
    "wavenet": 16.00,
    "neural2": 16.00,
    "chirp": 30.00,
    "studio": 160.00,
}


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

    def synthesize(
        self,
        text: str,
        output_path: Path,
        **options: Any,
    ) -> TTSResult:
        del options
        clean_text = " ".join(text.split()).strip()
        if not clean_text:
            raise ValueError("Cannot synthesize empty text with GoogleCloudTTSProvider.")

        headers: dict[str, str] = {"Content-Type": "application/json; charset=UTF-8"}
        if self.access_token:
            headers["Authorization"] = f"Bearer {self.access_token}"
        elif self.api_key:
            headers["X-Goog-Api-Key"] = self.api_key

        payload = {
            "input": {"text": clean_text},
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

        try:
            with httpx.Client(transport=self._transport, timeout=self.timeout_sec) as client:
                resp = client.post(GCP_TTS_ENDPOINT, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            safe_msg = redact_secrets(str(exc), self.access_token, self.api_key)
            raise RuntimeError(f"Google Cloud TTS request error: {safe_msg}") from None

        if resp.status_code != 200:
            safe_body = redact_secrets(resp.text[:300], self.access_token, self.api_key)
            raise RuntimeError(
                f"Google Cloud TTS API failed (HTTP {resp.status_code}): {safe_body}"
            )

        data = resp.json()
        audio_b64 = data.get("audioContent")
        if not audio_b64:
            raise RuntimeError("Google Cloud TTS response missing 'audioContent'.")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        wav_path = output_path if output_path.suffix.lower() == ".wav" else output_path.with_suffix(".wav")
        wav_path.write_bytes(base64.b64decode(audio_b64))

        duration_sec = probe_wav_duration(wav_path)
        char_count = len(clean_text)
        cost_usd = self.estimate_cost_usd(char_count)
        timestamps = estimate_word_timestamps(clean_text, duration_sec)

        return TTSResult(
            audio_path=wav_path,
            word_timestamps=timestamps,
            char_count=char_count,
            estimated_cost_usd=cost_usd,
            duration_sec=duration_sec,
            provider_name=self.provider_name,
            voice_name=self.voice_name,
        )
