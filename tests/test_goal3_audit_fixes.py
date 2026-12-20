"""Regression tests for all confirmed Goal 3 adversarial audit fixes."""

from __future__ import annotations

import base64
import io
import json
import stat
import subprocess
import wave
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import numpy as np
import pytest
from PIL import Image

from src.config import BgmConfig, ResourceConfig, WatermarkConfig
from src.engines.physics_2d import (
    SoundEvent,
    _simulate_marble_survival_race,
    _simulate_shrinking_ring_escape,
    _synthesize_procedural_audio,
    generate_physics_video,
)
from src.engines.script_to_short import (
    CardTheme,
    NicheTemplateConfig,
    generate_and_critique_script,
    generate_visual_card_png,
    load_niche_template,
    run_script_to_short,
)
from src.models import LLMUsage
from src.providers.base import LLMProvider, LLMResponse
from src.providers.mock import MockLLMProvider
from src.tts.base import estimate_word_timestamps, probe_wav_duration
from src.tts.gcp_tts import GoogleCloudTTSProvider, split_text_for_gcp_byte_limit
from src.tts.mock import MockTTSProvider
from src.tts.piper import PiperTTSProvider


def _make_wav_bytes(duration_sec: float = 0.8, sample_rate: int = 24000, freq: float = 440.0) -> bytes:
    n = int(round(duration_sec * sample_rate))
    t = np.arange(n) / sample_rate
    pcm = (0.35 * np.sin(2.0 * np.pi * freq * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Commercial-Safe TTS Layer (gcp_tts.py & piper.py)
# ---------------------------------------------------------------------------


def test_gcp_tts_chunks_over_5000_utf8_bytes_and_concatenates_wav(tmp_path: Path) -> None:
    # Multi-byte UTF-8 text: ~2200 chars, >6000 UTF-8 bytes (3-byte em-dashes + CJK)
    sentence = "Breaking AI update—local pipelines cut cloud spend completely! こんにちは世界. "
    long_text = sentence * 90
    assert len(long_text.encode("utf-8")) > 5000

    chunks = split_text_for_gcp_byte_limit(long_text, max_bytes=5000)
    assert len(chunks) >= 2
    assert all(len(c.encode("utf-8")) <= 5000 for c in chunks)

    seen_payload_bytes: list[int] = []
    chunk_wav_b64 = base64.b64encode(_make_wav_bytes(0.5)).decode("ascii")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        txt = body["input"]["text"]
        b_len = len(txt.encode("utf-8"))
        assert b_len <= 5000
        seen_payload_bytes.append(b_len)
        return httpx.Response(200, json={"audioContent": chunk_wav_b64})

    gcp = GoogleCloudTTSProvider(
        api_key="AIzaSyTEST_BYTE_LIMIT_KEY",
        voice_name="en-US-Neural2-J",
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
    )
    res = gcp.synthesize(long_text, tmp_path / "chunked.wav")
    assert len(seen_payload_bytes) == len(chunks)
    assert res.audio_path.exists()
    assert res.duration_sec == pytest.approx(0.5 * len(chunks), abs=0.05)
    assert res.char_count == sum(len(c) for c in chunks)
    assert res.estimated_cost_usd == pytest.approx((res.char_count / 1_000_000.0) * 16.0, rel=1e-6)
    # Timestamps must be monotonic across chunks
    assert len(res.word_timestamps) > 10
    for prev, nxt in zip(res.word_timestamps, res.word_timestamps[1:]):
        assert nxt.start >= prev.start
        assert nxt.end >= nxt.start


def test_gcp_tts_retries_on_429_and_5xx_but_not_403_and_redacts_across_boundary(tmp_path: Path) -> None:
    calls = 0
    wav_b64 = base64.b64encode(_make_wav_bytes(1.0)).decode("ascii")

    def flaky_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, text="rate limited", headers={"Retry-After": "0"})
        if calls == 2:
            return httpx.Response(503, text="backend unavailable")
        return httpx.Response(200, json={"audioContent": wav_b64})

    gcp = GoogleCloudTTSProvider(
        access_token="ya29.SECRET_OAUTH_TOKEN_XYZ",
        voice_name="en-US-Neural2-J",
        transport=httpx.MockTransport(flaky_handler),
        max_retries=3,
        retry_backoff_sec=0.0,
    )
    res = gcp.synthesize("Retry test phrase.", tmp_path / "retry_ok.wav")
    assert calls == 3
    assert res.audio_path.exists()

    # Verify non-retryable 403 does NOT retry and redacts secret straddling the 300-char boundary
    secret = "AIzaSyBOUNDARY_SECRET_TOKEN_99999"
    boundary_body = ("x" * 290) + secret + " trailing"
    err_calls = 0

    def auth_err_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal err_calls
        err_calls += 1
        return httpx.Response(403, text=boundary_body)

    gcp_err = GoogleCloudTTSProvider(
        api_key=secret,
        transport=httpx.MockTransport(auth_err_handler),
        max_retries=3,
        retry_backoff_sec=0.0,
    )
    with pytest.raises(RuntimeError) as exc_info:
        gcp_err.synthesize("Auth fail", tmp_path / "no_leak.wav")
    assert err_calls == 1
    assert "AIzaSy" not in str(exc_info.value)
    assert "BOUNDARY_SECRET" not in str(exc_info.value)
    assert not (tmp_path / "no_leak.wav").exists()


def test_gcp_tts_cleans_up_on_corrupt_audio_response(tmp_path: Path) -> None:
    bad_b64 = base64.b64encode(b"not-a-valid-wav-file").decode("ascii")
    gcp = GoogleCloudTTSProvider(
        api_key="AIzaSyCORRUPT_TEST_KEY",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"audioContent": bad_b64})),
    )
    out_wav = tmp_path / "corrupt.wav"
    with pytest.raises(RuntimeError, match="invalid WAV"):
        gcp.synthesize("Hello world", out_wav)
    assert not out_wav.exists()
    assert list(tmp_path.glob("*.tmp.wav")) == []


def test_piper_tts_validates_exec_cleans_temp_on_failure_and_handles_special_chars(tmp_path: Path) -> None:
    # Directory passed as binary or model must fail cleanly
    fake_dir = tmp_path / "a_dir"
    fake_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="Piper TTS binary"):
        PiperTTSProvider(piper_bin=str(fake_dir), model_path=tmp_path / "m.onnx").validate_installation()

    non_exec = tmp_path / "not_exec_piper"
    non_exec.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    non_exec.chmod(0o644)
    model = tmp_path / "voice.onnx"
    model.write_bytes(b"onnx")
    with pytest.raises(FileNotFoundError, match="not executable"):
        PiperTTSProvider(piper_bin=str(non_exec), model_path=model).validate_installation()

    # Failing piper script that writes partial garbage then exits 1 must leave zero files behind
    fail_bin = tmp_path / "fail_piper.py"
    fail_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "out = sys.argv[sys.argv.index('--output_file') + 1]\n"
        "open(out, 'wb').write(b'partial-corrupt')\n"
        "sys.stderr.write('simulated piper crash\\n')\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    fail_bin.chmod(fail_bin.stat().st_mode | stat.S_IEXEC)
    out_fail = tmp_path / "should_not_exist.wav"
    piper_fail = PiperTTSProvider(piper_bin=str(fail_bin), model_path=model, use_nice=False)
    with pytest.raises(RuntimeError, match="simulated piper crash"):
        piper_fail.synthesize("hello world", out_fail)
    assert not out_fail.exists()
    assert list(tmp_path.glob("*.tmp.wav")) == []

    # Working fake piper script handles NUL bytes, quotes, shell chars, newlines cleanly
    ok_bin = tmp_path / "ok_piper.py"
    sample_wav_b64 = base64.b64encode(_make_wav_bytes(1.2)).decode("ascii")
    ok_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import base64, sys\n"
        "stdin_data = sys.stdin.read()\n"
        "assert '\\x00' not in stdin_data\n"
        "out = sys.argv[sys.argv.index('--output_file') + 1]\n"
        f"open(out, 'wb').write(base64.b64decode('{sample_wav_b64}'))\n",
        encoding="utf-8",
    )
    ok_bin.chmod(ok_bin.stat().st_mode | stat.S_IEXEC)
    piper_ok = PiperTTSProvider(piper_bin=str(ok_bin), model_path=model, use_nice=False)

    # Empty / control-char-only text rejected
    with pytest.raises(ValueError, match="empty text"):
        piper_ok.synthesize(" \x00\n\t ", tmp_path / "empty.wav")

    res = piper_ok.synthesize('Wait!\x00 "100%" $(echo hi) \n works.', tmp_path / "clean.wav")
    assert res.audio_path.exists()
    assert res.duration_sec == pytest.approx(1.2, abs=0.05)
    assert len(res.word_timestamps) == 5
    assert list(tmp_path.glob("*.tmp.wav")) == []


def test_estimate_word_timestamps_monotonic_on_short_audio() -> None:
    words = estimate_word_timestamps("one two three four five six seven eight nine ten", 0.05)
    assert len(words) == 10
    for prev, nxt in zip(words, words[1:]):
        assert nxt.start >= prev.start
        assert nxt.end >= nxt.start
        assert nxt.end <= 0.05


# ---------------------------------------------------------------------------
# 2. Engine B (script_to_short.py)
# ---------------------------------------------------------------------------


class _FlakyWriterCriticLLM(LLMProvider):
    """Fails first writer call with malformed JSON + billed usage, then succeeds cleanly."""

    provider_name = "flaky_deepseek"
    model_name = "deepseek-chat"

    def __init__(self) -> None:
        self._mock = MockLLMProvider()
        self.calls: list[str] = []

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        context: dict[str, Any] | None = None,
    ) -> LLMResponse:
        stage = str((context or {}).get("pass", "writer"))
        self.calls.append(stage)
        billed = LLMUsage(
            provider=self.provider_name,
            model=self.model_name,
            input_tokens=400,
            output_tokens=150,
            cached_tokens=50,
            total_tokens=550,
            cost_usd=0.002,
            latency_sec=0.1,
        )
        # First writer attempt raises ValueError with billed usage (just like DeepSeekProvider)
        if stage == "writer" and self.calls.count("writer") == 1:
            err = ValueError("Malformed non-JSON from LLM")
            err.usage = billed  # type: ignore[attr-defined]
            raise err
        # First critic attempt returns invalid schema (hook_score=99)
        if stage == "critic" and self.calls.count("critic") == 1:
            return LLMResponse(
                content='{"hook_score": 99, "critique_notes": "bad range"}',
                parsed_json={"hook_score": 99, "critique_notes": "bad range"},
                usage=billed,
            )
        resp = self._mock.generate_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_schema=json_schema,
            temperature=temperature,
            max_tokens=max_tokens,
            context=context,
        )
        resp.usage = billed
        return resp


def test_engine_b_retries_malformed_json_and_sums_billed_failed_attempts() -> None:
    tpl = load_niche_template("templates/tech_ai.json", scripts_override=1, variants_override=2)
    llm = _FlakyWriterCriticLLM()
    script, critique, usage, was_rw = generate_and_critique_script(
        topic="AI Cost Accounting",
        script_index=1,
        template=tpl,
        provider=llm,
    )
    assert was_rw is False
    assert critique.hook_score == 9
    assert len(script.variants) == 2
    # 2 writer calls (1 failed + 1 ok) + 2 critic calls (1 invalid + 1 ok) = 4 billed calls
    assert llm.calls == ["writer", "writer", "critic", "critic"]
    assert usage.input_tokens == 4 * 400
    assert usage.output_tokens == 4 * 150
    assert usage.cost_usd == pytest.approx(4 * 0.002, rel=1e-6)


def test_engine_b_template_duration_validation_and_visual_card_edge_cases(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="min_duration_sec"):
        NicheTemplateConfig(
            template_name="bad",
            niche="bad",
            min_duration_sec=50.0,
            max_duration_sec=40.0,
        )

    # Visual card with empty/whitespace bullets, NUL/newlines, symbols, and long text must not crash
    out_png = tmp_path / "edge_card.png"
    generate_visual_card_png(
        output_path=out_png,
        title='  "100% UNBREAKABLE"\x00\n SUPER LONG VISUAL CALLOUT TITLE WITH $1,000,000 NUMBERS & SYMBOLS!  ',
        bullets=[
            "",
            "   \n\t  ",
            'Bullet #1: "Quotes" & 100% super-long explanation that must auto-fit cleanly inside card borders',
            "Bullet #2:\x00 control\nchars\tsanitized cleanly",
            "Bullet #3: Normal point",
        ],
        theme=CardTheme(style="sticker_pop"),
    )
    assert out_png.exists()
    with Image.open(out_png) as im:
        assert im.size == (860, 340)


def test_engine_b_per_video_error_isolation_missing_optional_assets_and_odd_broll(tmp_path: Path) -> None:
    broll_dir = tmp_path / "brolls"
    broll_dir.mkdir()
    # Script 1 gets valid odd-dimension B-roll (333x555); Script 2 gets corrupt 0-byte B-roll
    good_broll = broll_dir / "01_odd.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=333x555:rate=30:duration=4",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv444p",
            str(good_broll),
        ],
        check=True,
    )
    bad_broll = broll_dir / "02_corrupt.mp4"
    bad_broll.write_bytes(b"corrupt-mp4-bytes")

    tpl = NicheTemplateConfig(
        template_name="resilience_test",
        niche="Tech",
        min_duration_sec=10.0,
        max_duration_sec=15.0,
        num_scripts=2,
        variants_per_script=1,
        sfx_dir=str(tmp_path / "missing_sfx_dir"),
        watermark=WatermarkConfig(path=str(tmp_path / "missing_logo.png")),
        bgm=BgmConfig(path=str(tmp_path / "missing_bgm.mp3")),
        resources=ResourceConfig(local_cpu_slots=1, use_nice=False, x264_preset="ultrafast"),
    )
    manifest, m_path = run_script_to_short(
        template=tpl,
        topic="Batch Error Isolation",
        broll_path=broll_dir,
        llm_provider=MockLLMProvider(),
        tts_provider=MockTTSProvider(),
        output_root=tmp_path / "out",
        dry_run=False,
        run_id="engine_b_isolation",
    )
    assert m_path.exists()
    assert len(manifest.videos) == 2
    assert manifest.variant_strategy.total_expected_videos == 2
    assert manifest.variant_strategy.total_rendered_videos == 1
    assert manifest.variant_strategy.total_qa_passed == 1
    assert manifest.commercial_validation_gates.finished is False

    v1, v2 = manifest.videos
    assert v1.qa.passed is True
    assert Path(v1.output_path).exists()
    assert v2.render_error is not None
    assert v2.qa.passed is False
    # Failed video must NOT leave partial .mp4 or banner PNG behind
    assert not Path(v2.output_path).exists()
    assert list((tmp_path / "out" / "engine_b_isolation" / "_work").glob("*_banner.png")) == []


# ---------------------------------------------------------------------------
# 3. Engine C (physics_2d.py)
# ---------------------------------------------------------------------------


def test_engine_c_duration_validation_and_error_cleanup(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duration_sec"):
        generate_physics_video(physics_format="shrinking_ring_escape", duration_sec=3.0, output_root=tmp_path)
    with pytest.raises(ValueError, match="duration_sec"):
        generate_physics_video(physics_format="shrinking_ring_escape", duration_sec=200.0, output_root=tmp_path)

    # Simulate mux failure -> verify temp_video, audio_wav, and output_mp4 are all cleaned up
    with patch("src.engines.physics_2d._mux_video_and_audio", side_effect=RuntimeError("mux boom")):
        with pytest.raises(RuntimeError, match="mux boom"):
            generate_physics_video(
                physics_format="shrinking_ring_escape",
                seed=7,
                duration_sec=6.0,
                output_root=tmp_path,
                run_id="fail_cleanup",
                resources=ResourceConfig(use_nice=False, x264_preset="ultrafast"),
            )
    run_dir = tmp_path / "fail_cleanup"
    assert list((run_dir / "videos").glob("*.mp4")) == []
    assert list((run_dir / "_work").glob("*_video_only.mp4")) == []
    assert list((run_dir / "_work").glob("*_audio.wav")) == []


def test_engine_c_determinism_short_duration_long_hook_and_audio_safety(tmp_path: Path) -> None:
    # Audio NaN/inf/clipping guard
    wav_path = tmp_path / "audio_guard.wav"
    _synthesize_procedural_audio(
        events=[
            SoundEvent(time_sec=0.1, freq_hz=440.0, amplitude=5.0),
            SoundEvent(time_sec=0.2, freq_hz=float("nan"), amplitude=1.0),
            SoundEvent(time_sec=0.3, freq_hz=float("inf"), amplitude=1.0),
            SoundEvent(time_sec=0.4, freq_hz=523.25, duration_sec=0.5, amplitude=10.0, kind="fanfare"),
        ],
        duration_sec=2.0,
        output_wav=wav_path,
    )
    assert probe_wav_duration(wav_path) == pytest.approx(2.0, abs=0.02)
    with wave.open(str(wav_path), "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float64) / 32768.0
    assert not np.isnan(pcm).any()
    assert float(np.max(np.abs(pcm))) < 0.95  # soft-limited well below digital clipping

    # Identical seed produces identical simulation outcomes and sound events
    res_cfg = ResourceConfig(use_nice=False, x264_preset="ultrafast")
    hook = 'Can the "UNSTOPPABLE"\x00 100% ball escape \'THE SHRINKING RING\' in 6s?!'
    ev_r1, out_r1 = _simulate_shrinking_ring_escape(
        seed=99, duration_sec=6.0, hook_text=hook, temp_video=tmp_path / "r1.mp4", resources=res_cfg
    )
    ev_r2, out_r2 = _simulate_shrinking_ring_escape(
        seed=99, duration_sec=6.0, hook_text=hook, temp_video=tmp_path / "r2.mp4", resources=res_cfg
    )
    assert out_r1 == out_r2
    assert ev_r1 == ev_r2

    ev_m1, out_m1 = _simulate_marble_survival_race(
        seed=99, duration_sec=6.0, hook_text=hook, temp_video=tmp_path / "m1.mp4", resources=res_cfg
    )
    ev_m2, out_m2 = _simulate_marble_survival_race(
        seed=99, duration_sec=6.0, hook_text=hook, temp_video=tmp_path / "m2.mp4", resources=res_cfg
    )
    assert out_m1 == out_m2
    assert ev_m1 == ev_m2

    # Short valid duration (6.0s < previous 8s crash threshold) succeeds end-to-end & passes QA
    manifest, m_path = generate_physics_video(
        physics_format="shrinking_ring_escape",
        seed=99,
        duration_sec=6.0,
        hook_text=hook,
        output_root=tmp_path / "short_c",
        resources=res_cfg,
    )
    assert m_path.exists()
    assert manifest.commercial_validation_gates.finished is True
    assert manifest.videos[0].qa.passed is True
