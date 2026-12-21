"""Audio loudness, silence, transcription, and structural pacing analyzer."""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from src.analysis.collector import select_original_audio_stream
from src.analysis.models import AudioScriptMetrics
from src.ingest import parse_srt_or_vtt
from src.models import WordTimestamp

_MEAN_VOL_RE = re.compile(r"mean_volume:\s*(-?[\d.]+)\s*dB")
_MAX_VOL_RE = re.compile(r"max_volume:\s*(-?[\d.]+)\s*dB")
_SILENCE_START_RE = re.compile(r"silence_start:\s*(-?[\d.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*(-?[\d.]+)\s*\|\s*silence_duration:\s*([\d.]+)")
_LUFS_I_RE = re.compile(r"^\s*I:\s*(-?[\d.]+)\s*LUFS\s*$", re.MULTILINE)
_LUFS_LRA_RE = re.compile(r"^\s*LRA:\s*(-?[\d.]+)\s*LU\s*$", re.MULTILINE)
_TRUE_PEAK_RE = re.compile(r"True peak:\s*\n\s*Peak:\s*(-?[\d.]+)\s*dBFS", re.MULTILINE)
_ALT_PEAK_RE = re.compile(r"^\s*Peak:\s*(-?[\d.]+)\s*dBFS\s*$", re.MULTILINE)
_SENT_SPLIT_RE = re.compile(r"[.!?]+")


def _probe_audio_info(video_path: Path) -> tuple[bool, int, str, float]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return False, 0, "none", 0.0
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    try:
        dur = float(fmt.get("duration") or 0.0)
    except (TypeError, ValueError):
        dur = 0.0
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not a_streams:
        return False, 0, "none", dur
    idx, lang, _title = select_original_audio_stream(a_streams)
    return True, idx, lang, dur


def _parse_silences(stderr: str, duration_sec: float) -> list[tuple[float, float, float]]:
    """Return list of (start, end, duration) silence intervals."""
    intervals: list[tuple[float, float, float]] = []
    open_start: float | None = None
    for line in stderr.splitlines():
        ms = _SILENCE_START_RE.search(line)
        if ms:
            open_start = max(0.0, float(ms.group(1)))
            continue
        me = _SILENCE_END_RE.search(line)
        if me:
            s_end = max(0.0, float(me.group(1)))
            s_dur = max(0.0, float(me.group(2)))
            s_start = open_start if open_start is not None else max(0.0, s_end - s_dur)
            intervals.append((s_start, s_end, s_dur))
            open_start = None
    if open_start is not None and duration_sec > open_start:
        intervals.append((open_start, duration_sec, duration_sec - open_start))
    return intervals


def _rms_db(samples: np.ndarray) -> float:
    if samples.size == 0:
        return -90.0
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if rms <= 1e-9:
        return -90.0
    return max(-90.0, 20.0 * math.log10(rms))


def _bandpass_speech_energy_mask(audio: np.ndarray, sample_rate: int = 16000) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-50ms-frame total RMS (dBFS) and speech-band (300-3400 Hz) ratio via FFT."""
    hop = int(sample_rate * 0.05)  # 800 samples = 50 ms
    if audio.size < hop:
        db = _rms_db(audio)
        return np.array([db], dtype=np.float64), np.array([0.0], dtype=np.float64)
    n_frames = audio.size // hop
    frames = audio[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-18)
    frame_db = np.maximum(-90.0, 20.0 * np.log10(rms))

    window = np.hanning(hop)
    spec = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    freqs = np.fft.rfftfreq(hop, d=1.0 / sample_rate)
    speech_band = (freqs >= 300.0) & (freqs <= 3400.0)
    total_e = np.sum(spec, axis=1) + 1e-18
    speech_e = np.sum(spec[:, speech_band], axis=1)
    speech_ratio = speech_e / total_e
    return frame_db, speech_ratio


def _detect_opening_pattern_tags(hook_text: str) -> list[str]:
    lower = hook_text.strip().lower()
    if not lower:
        return []
    tags: list[str] = []
    if "?" in lower or re.match(r"^(why|how|what|who|when|did|do|can|would|is|are)\b", lower):
        tags.append("question")
    if re.search(r"\b(no|never|stop|don't|dont|wait|bro|yo|oh my|wtf|crazy|insane)\b", lower):
        tags.append("exclamatory_or_interrupt")
    if re.search(r"\b(this|that|he|she|they)\b", lower) and len(lower.split()) <= 10:
        tags.append("mid_action_pronoun_open")
    if re.search(r"\b(\d+|million|thousand|hundred|percent|dollars|\$)\b", lower):
        tags.append("number_or_stakes")
    if re.search(r"\b(i|i'm|we|we're|my|you|you're|y'all)\b", lower):
        tags.append("direct_address_or_pov")
    if not tags:
        tags.append("statement_open")
    return tags


def load_whisper_model(model_name: str = "base", compute_type: str = "int8", cpu_threads: int = 2) -> Any:
    """Load a reusable faster-whisper CPU model instance."""
    from faster_whisper import WhisperModel

    return WhisperModel(model_name, device="cpu", compute_type=compute_type, cpu_threads=cpu_threads)


def _decode_pcm_16k(video_path: Path, audio_stream_index: int) -> np.ndarray:
    dec = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-map",
            f"0:a:{audio_stream_index}",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
    )
    if dec.returncode != 0 or not dec.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(dec.stdout, dtype=np.float32)


def _run_ffmpeg_audio_telemetry(video_path: Path, audio_stream_index: int, duration_sec: float) -> dict[str, Any]:
    cmd = [
        "ffmpeg",
        "-v",
        "info",
        "-i",
        str(video_path),
        "-map",
        f"0:a:{audio_stream_index}",
        "-af",
        "volumedetect,silencedetect=n=-40dB:d=0.30,ebur128=peak=true:framelog=quiet",
        "-vn",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    stderr = proc.stderr or ""

    mean_m = _MEAN_VOL_RE.search(stderr)
    max_m = _MAX_VOL_RE.search(stderr)
    lufs_matches = _LUFS_I_RE.findall(stderr)
    lra_matches = _LUFS_LRA_RE.findall(stderr)
    tp_match = _TRUE_PEAK_RE.search(stderr) or _ALT_PEAK_RE.search(stderr)

    silences = _parse_silences(stderr, duration_sec)
    silence_durs = [d for _, _, d in silences]
    audio_dead_tail = 0.0
    for _s, e, d in silences:
        if duration_sec > 0 and e >= duration_sec - 0.15:
            audio_dead_tail = max(audio_dead_tail, d)

    return {
        "mean_volume_db": round(float(mean_m.group(1)), 2) if mean_m else None,
        "max_volume_db": round(float(max_m.group(1)), 2) if max_m else None,
        "integrated_lufs": round(float(lufs_matches[-1]), 2) if lufs_matches else None,
        "loudness_range_lu": round(float(lra_matches[-1]), 2) if lra_matches else None,
        "true_peak_dbfs": round(float(tp_match.group(1)), 2) if tp_match else None,
        "audio_silence_count": len(silence_durs),
        "audio_silence_total_sec": round(sum(silence_durs), 3),
        "audio_silence_median_sec": round(float(np.median(silence_durs)), 3) if silence_durs else None,
        "audio_silence_max_sec": round(max(silence_durs), 3) if silence_durs else 0.0,
        "audio_dead_tail_sec": round(audio_dead_tail, 3),
    }


def analyze_video_audio_script(
    video_path: Path,
    *,
    video_id: str,
    subtitle_path: Path | None = None,
    whisper_model_name: str = "base",
    whisper_model_instance: Any | None = None,
    skip_whisper: bool = False,
) -> AudioScriptMetrics:
    """Analyze audio loudness, silence gaps, transcript pacing, and energy structure."""
    has_audio, audio_idx, lang_tag, duration_sec = _probe_audio_info(video_path)
    metrics = AudioScriptMetrics(
        video_id=video_id,
        duration_sec=round(duration_sec, 3),
        has_audio=has_audio,
        audio_stream_index=audio_idx,
        audio_language_tag=lang_tag,
    )
    if not has_audio:
        return metrics

    telemetry = _run_ffmpeg_audio_telemetry(video_path, audio_idx, duration_sec)
    metrics.mean_volume_db = telemetry["mean_volume_db"]
    metrics.max_volume_db = telemetry["max_volume_db"]
    metrics.integrated_lufs = telemetry["integrated_lufs"]
    metrics.loudness_range_lu = telemetry["loudness_range_lu"]
    metrics.true_peak_dbfs = telemetry["true_peak_dbfs"]
    metrics.audio_silence_count = telemetry["audio_silence_count"]
    metrics.audio_silence_total_sec = telemetry["audio_silence_total_sec"]
    metrics.audio_silence_median_sec = telemetry["audio_silence_median_sec"]
    metrics.audio_silence_max_sec = telemetry["audio_silence_max_sec"]
    metrics.audio_dead_tail_sec = telemetry["audio_dead_tail_sec"]

    audio_pcm = _decode_pcm_16k(video_path, audio_idx)
    if audio_pcm.size > 0 and duration_sec <= 0.0:
        duration_sec = audio_pcm.size / 16000.0
        metrics.duration_sec = round(duration_sec, 3)

    # Transcription: prefer faster-whisper on exact original PCM track unless skipped
    words: list[WordTimestamp] = []
    full_text = ""
    transcript_source: str = "none"
    detected_lang = lang_tag if lang_tag not in {"und", "unknown", "none"} else "unknown"
    lang_prob: float | None = None

    if not skip_whisper and audio_pcm.size > 1600:
        try:
            model = whisper_model_instance or load_whisper_model(whisper_model_name)
            seg_iter, info = model.transcribe(audio_pcm, word_timestamps=True, vad_filter=True)
            segments_list = list(seg_iter)
            detected_lang = str(getattr(info, "language", detected_lang) or detected_lang)
            raw_prob = getattr(info, "language_probability", None)
            if isinstance(raw_prob, (int, float)):
                lang_prob = round(float(raw_prob), 3)
            texts: list[str] = []
            for seg in segments_list:
                if seg.text and seg.text.strip():
                    texts.append(seg.text.strip())
                if seg.words:
                    for w in seg.words:
                        wt = (w.word or "").strip()
                        if not wt:
                            continue
                        w_start = max(0.0, float(w.start))
                        w_end = max(w_start + 0.02, float(w.end))
                        words.append(WordTimestamp(word=wt, start=round(w_start, 3), end=round(w_end, 3)))
            full_text = " ".join(texts).strip()
            transcript_source = "faster_whisper"
        except Exception:
            transcript_source = "none"

    # Fallback to sidecar subtitles if Whisper was skipped or returned no text
    if not words and subtitle_path is not None and subtitle_path.exists():
        try:
            tr = parse_srt_or_vtt(
                subtitle_path,
                duration_sec=max(0.5, duration_sec),
                source="sidecar_subtitles",
            )
            if tr.words:
                words = tr.words
                full_text = tr.full_text()
                transcript_source = "sidecar_subtitles"
                if detected_lang == "unknown":
                    detected_lang = tr.language
        except Exception:
            pass

    metrics.transcript_source = transcript_source  # type: ignore[assignment]
    metrics.detected_language = detected_lang
    metrics.language_probability = lang_prob

    if words:
        metrics.word_count = len(words)
        if duration_sec > 0:
            metrics.words_per_second = round(len(words) / duration_sec, 3)
            metrics.words_per_minute = round((len(words) / duration_sec) * 60.0, 1)

        speech_span = max(0.1, words[-1].end - words[0].start)
        metrics.active_speaking_wps = round(len(words) / speech_span, 3)
        metrics.time_to_first_word_sec = round(words[0].start, 3)
        metrics.dead_tail_sec = round(max(0.0, duration_sec - words[-1].end), 3)

        open_words = [w for w in words if w.start < 3.0]
        metrics.opening_3s_word_count = len(open_words)
        open_dur = min(3.0, max(0.5, duration_sec))
        metrics.opening_3s_wps = round(len(open_words) / open_dur, 3)

        # Inter-word pauses >= 0.35s
        pauses = [
            round(words[i].start - words[i - 1].end, 3)
            for i in range(1, len(words))
            if (words[i].start - words[i - 1].end) >= 0.35
        ]
        metrics.speech_pause_count = len(pauses)
        metrics.speech_pause_median_sec = round(float(np.median(pauses)), 3) if pauses else None
        metrics.speech_pause_max_sec = round(max(pauses), 3) if pauses else 0.0

        hook_words = [w.word for w in words if w.start <= 3.5]
        metrics.hook_text = " ".join(hook_words).strip()[:220]
        metrics.full_transcript_preview = (full_text or " ".join(w.word for w in words))[:500]
        metrics.opening_pattern_tags = _detect_opening_pattern_tags(metrics.hook_text)

        raw_sents = [s.strip() for s in _SENT_SPLIT_RE.split(full_text or " ".join(w.word for w in words)) if s.strip()]
        sent_lens = [len(s.split()) for s in raw_sents if s.split()]
        if sent_lens:
            metrics.sentence_count = len(sent_lens)
            metrics.sentence_length_median_words = round(float(np.median(sent_lens)), 2)
            metrics.sentence_length_mean_words = round(float(np.mean(sent_lens)), 2)

    # Energy envelope & speech-vs-background estimate
    if audio_pcm.size > 0:
        frame_db, _speech_ratio = _bandpass_speech_energy_mask(audio_pcm, 16000)
        n_frames = frame_db.size
        frame_times = np.arange(n_frames, dtype=np.float64) * 0.05

        speech_mask = np.zeros(n_frames, dtype=bool)
        if words:
            for w in words:
                speech_mask |= (frame_times >= w.start) & (frame_times <= w.end)
        else:
            valid = frame_db > -60.0
            if np.any(valid):
                thresh = float(np.percentile(frame_db[valid], 50.0))
                speech_mask = frame_db >= thresh

        non_speech_mask = ~speech_mask
        speech_vals = frame_db[speech_mask]
        bg_vals = frame_db[non_speech_mask]

        if speech_vals.size > 0:
            metrics.speech_rms_db = round(float(np.median(speech_vals)), 2)
        if bg_vals.size > 0:
            metrics.background_rms_db = round(float(np.median(bg_vals)), 2)
            metrics.bgm_presence_ratio = round(float(np.mean(bg_vals > -45.0)), 3)
        if metrics.speech_rms_db is not None and metrics.background_rms_db is not None:
            metrics.speech_to_bg_ratio_db = round(metrics.speech_rms_db - metrics.background_rms_db, 2)

        overall_db = _rms_db(audio_pcm)
        metrics.overall_rms_db = round(overall_db, 2)
        open_samples = audio_pcm[: min(audio_pcm.size, 3 * 16000)]
        metrics.opening_3s_rms_db = round(_rms_db(open_samples), 2)

        # 0.5s RMS windows for escalation & ending style
        win = 8000
        if audio_pcm.size >= win:
            n_win = audio_pcm.size // win
            win_dbs = np.array(
                [_rms_db(audio_pcm[i * win : (i + 1) * win]) for i in range(n_win)],
                dtype=np.float64,
            )
            esc_thresh = float(np.median(win_dbs)) + 4.0
            esc_idx = next((i for i, v in enumerate(win_dbs) if v >= esc_thresh and i >= 1), None)
            if esc_idx is not None:
                metrics.time_to_first_escalation_sec = round(esc_idx * 0.5, 2)
            else:
                metrics.time_to_first_escalation_sec = round(int(np.argmax(win_dbs)) * 0.5, 2)

            tail_samples = audio_pcm[max(0, audio_pcm.size - 16000) :]
            tail_db = _rms_db(tail_samples)
            delta = round(tail_db - overall_db, 2)
            metrics.ending_energy_delta_db = delta
            if metrics.audio_dead_tail_sec >= 0.8 or (metrics.dead_tail_sec is not None and metrics.dead_tail_sec >= 1.2 and delta < -8.0):
                metrics.ending_style = "trailing_fade_or_dead_tail"
            elif delta >= -4.5:
                metrics.ending_style = "abrupt_high_energy_cut"
            else:
                metrics.ending_style = "punchline_cut"
        else:
            metrics.ending_style = "punchline_cut"

    return metrics


def analyze_vtt_only_transcript(
    subtitle_path: Path | None,
    *,
    video_id: str,
    duration_sec: float,
    audio_language_tag: str = "unknown",
) -> AudioScriptMetrics:
    """Compute transcript-only pacing metrics from sidecar .vtt/.srt when audio stream is unavailable.

    Leaves has_audio=False and all waveform/LUFS/true-peak/silence fields strictly None/0.
    """
    metrics = AudioScriptMetrics(
        video_id=video_id,
        duration_sec=round(duration_sec, 3),
        has_audio=False,
        audio_language_tag=audio_language_tag,
        detected_language=audio_language_tag if audio_language_tag not in {"und", "unknown", "none"} else "unknown",
        ending_style="no_audio",
    )
    if subtitle_path is None or not subtitle_path.exists():
        return metrics

    try:
        tr = parse_srt_or_vtt(
            subtitle_path,
            duration_sec=max(0.5, duration_sec if duration_sec > 0 else 1.0),
            source="sidecar_subtitles",
        )
    except Exception:
        return metrics

    words = tr.words
    if not words:
        return metrics

    eff_dur = duration_sec if duration_sec > 0 else max(0.5, words[-1].end)
    metrics.duration_sec = round(eff_dur, 3)
    metrics.transcript_source = "sidecar_subtitles"
    if metrics.detected_language == "unknown":
        metrics.detected_language = tr.language
    metrics.word_count = len(words)
    metrics.words_per_second = round(len(words) / eff_dur, 3)
    metrics.words_per_minute = round((len(words) / eff_dur) * 60.0, 1)

    speech_span = max(0.1, words[-1].end - words[0].start)
    metrics.active_speaking_wps = round(len(words) / speech_span, 3)
    metrics.time_to_first_word_sec = round(words[0].start, 3)
    metrics.dead_tail_sec = round(max(0.0, eff_dur - words[-1].end), 3)

    open_words = [w for w in words if w.start < 3.0]
    metrics.opening_3s_word_count = len(open_words)
    open_dur = min(3.0, max(0.5, eff_dur))
    metrics.opening_3s_wps = round(len(open_words) / open_dur, 3)

    pauses = [
        round(words[i].start - words[i - 1].end, 3)
        for i in range(1, len(words))
        if (words[i].start - words[i - 1].end) >= 0.35
    ]
    metrics.speech_pause_count = len(pauses)
    metrics.speech_pause_median_sec = round(float(np.median(pauses)), 3) if pauses else None
    metrics.speech_pause_max_sec = round(max(pauses), 3) if pauses else 0.0

    full_text = tr.full_text() or " ".join(w.word for w in words)
    hook_words = [w.word for w in words if w.start <= 3.5]
    metrics.hook_text = " ".join(hook_words).strip()[:220]
    metrics.full_transcript_preview = full_text[:500]
    metrics.opening_pattern_tags = _detect_opening_pattern_tags(metrics.hook_text)

    raw_sents = [s.strip() for s in _SENT_SPLIT_RE.split(full_text) if s.strip()]
    sent_lens = [len(s.split()) for s in raw_sents if s.split()]
    if sent_lens:
        metrics.sentence_count = len(sent_lens)
        metrics.sentence_length_median_words = round(float(np.median(sent_lens)), 2)
        metrics.sentence_length_mean_words = round(float(np.mean(sent_lens)), 2)
    return metrics

