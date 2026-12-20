"""Pluggable commercial-safe TTS layer (Piper local CPU, Google Cloud TTS, Mock)."""

from src.tts.base import TTSProvider, TTSResult, estimate_word_timestamps, probe_wav_duration
from src.tts.gcp_tts import GoogleCloudTTSProvider
from src.tts.mock import MockTTSProvider
from src.tts.piper import PiperTTSProvider

__all__ = [
    "GoogleCloudTTSProvider",
    "MockTTSProvider",
    "PiperTTSProvider",
    "TTSProvider",
    "TTSResult",
    "estimate_word_timestamps",
    "probe_wav_duration",
]
