"""Step 1 — Media Ingestion & Word-Level Transcript Extraction.

Accepts a local video file or remote URL via yt-dlp.
Prefers existing captions/subtitles first ($0, instant):
  1. Sidecar .srt / .vtt next to local video (or downloaded by yt-dlp)
  2. Embedded subtitle stream inside the video container (via ffprobe/ffmpeg)
  3. Fallback to faster-whisper (base/small, CPU int8) with word-level timestamps.
"""

from __future__ import annotations

import html
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from src.config import ResourceConfig
from src.models import Transcript, TranscriptSegment, WordTimestamp


@dataclass
class IngestedMedia:
    input_source: str
    video_path: Path
    duration_sec: float
    transcript: Transcript


_TIMESTAMP_RE = re.compile(
    r"(?P<start>(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3})\s*-->\s*(?P<end>(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3})"
)
_INLINE_VTT_TS_RE = re.compile(r"<((?:\d{1,2}:)?\d{2}:\d{2}\.\d{3})>")
_TAG_RE = re.compile(r"<[^>]+>")
_SPEAKER_MARKER_RE = re.compile(r"(?:^|\s)>{2,}\s*")
_NON_SPEECH_BRACKET_RE = re.compile(r"\[[^\]]{1,40}\]")
_WORD_NORM_RE = re.compile(r"[^a-z0-9']+")


def is_url(source: str) -> bool:
    return source.startswith(("http://", "https://"))


def probe_video_duration(video_path: Path) -> float:
    """Return video duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise ValueError(f"ffprobe could not read {video_path}: {proc.stderr.strip()[:300]}")
    data = json.loads(proc.stdout or "{}")
    try:
        duration = float(data.get("format", {}).get("duration", 0.0))
    except (TypeError, ValueError):
        duration = 0.0
    if duration <= 0.0:
        raise ValueError(f"Could not determine positive duration for {video_path}")
    return round(duration, 3)


def _parse_timestamp_to_sec(ts: str) -> float:
    ts = ts.strip().replace(",", ".")
    parts = ts.split(":")
    if len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600.0 + int(m) * 60.0 + float(s)
    if len(parts) == 2:
        m, s = parts
        return int(m) * 60.0 + float(s)
    return float(ts)


def _clean_caption_text(raw: str) -> str:
    """Strip VTT/HTML tags, unescape HTML entities, remove speaker markers (>>) and [Music] tags."""
    without_tags = _TAG_RE.sub("", raw)
    unescaped = html.unescape(without_tags)
    no_speakers = _SPEAKER_MARKER_RE.sub(" ", unescaped)
    no_brackets = _NON_SPEECH_BRACKET_RE.sub(" ", no_speakers)
    return " ".join(no_brackets.replace("\n", " ").split()).strip()


def _norm_word_key(word: str) -> str:
    return _WORD_NORM_RE.sub("", word.lower())


def _interpolate_words(text: str, start: float, end: float) -> list[WordTimestamp]:
    clean = _clean_caption_text(text)
    tokens = [tok for tok in clean.split() if tok]
    if not tokens:
        return []
    duration = max(0.05, end - start)
    # Weight each word proportionally by character length (min 2 chars) for natural pacing
    weights = [max(2, len(t)) for t in tokens]
    total_w = float(sum(weights))
    cursor = start
    words: list[WordTimestamp] = []
    for tok, w in zip(tokens, weights):
        seg_dur = duration * (w / total_w)
        w_start = round(cursor, 3)
        w_end = round(min(end, cursor + seg_dur), 3)
        if w_end <= w_start:
            w_end = round(w_start + 0.02, 3)
        words.append(WordTimestamp(word=tok, start=w_start, end=w_end))
        cursor += seg_dur
    return words


def _parse_vtt_inline_words(raw_text: str, cue_start: float, cue_end: float) -> list[WordTimestamp]:
    """Parse YouTube inline <HH:MM:SS.mmm><c> word</c> timing tags when present."""
    if not _INLINE_VTT_TS_RE.search(raw_text):
        return _interpolate_words(raw_text, cue_start, cue_end)

    # Split into alternating [text_before, ts1, text1, ts2, text2, ...]
    parts = _INLINE_VTT_TS_RE.split(raw_text)
    timed_chunks: list[tuple[float, str]] = []
    lead_text = _clean_caption_text(parts[0])
    if lead_text:
        timed_chunks.append((cue_start, lead_text))

    for i in range(1, len(parts), 2):
        ts_sec = _parse_timestamp_to_sec(parts[i])
        chunk_text = _clean_caption_text(parts[i + 1]) if i + 1 < len(parts) else ""
        if chunk_text:
            timed_chunks.append((max(cue_start, ts_sec), chunk_text))

    if not timed_chunks:
        return []

    words: list[WordTimestamp] = []
    for idx, (chunk_start, chunk_text) in enumerate(timed_chunks):
        next_start = timed_chunks[idx + 1][0] if idx + 1 < len(timed_chunks) else cue_end
        chunk_end = max(chunk_start + 0.04, min(cue_end, next_start) if next_start > chunk_start else cue_end)
        words.extend(_interpolate_words(chunk_text, chunk_start, chunk_end))
    return words


def _deduplicate_rolling_words(
    existing_words: list[WordTimestamp],
    new_words: list[WordTimestamp],
) -> list[WordTimestamp]:
    """Remove overlapping boundary words or repeated rolling lines across consecutive VTT cues."""
    if not existing_words or not new_words:
        return new_words

    # Only deduplicate when cues are contiguous or overlapping in time
    if new_words[0].start > existing_words[-1].end + 1.5:
        return new_words

    max_k = min(len(existing_words), len(new_words), 16)
    existing_keys = [_norm_word_key(w.word) for w in existing_words[-max_k:]]
    new_keys = [_norm_word_key(w.word) for w in new_words[:max_k]]

    overlap = 0
    for k in range(max_k, 0, -1):
        if existing_keys[-k:] == new_keys[:k] and any(new_keys[:k]):
            overlap = k
            break

    trimmed = new_words[overlap:]
    # Also collapse a residual boundary duplicate (e.g. rolling line + repeated boundary word "that")
    last_key = _norm_word_key(existing_words[-1].word)
    while trimmed and last_key and _norm_word_key(trimmed[0].word) == last_key:
        trimmed = trimmed[1:]
    return trimmed


def parse_srt_or_vtt(
    subtitle_path: Path,
    *,
    duration_sec: float,
    source: Literal["sidecar_subtitles", "embedded_subtitles", "yt_dlp_subtitles"] = "sidecar_subtitles",
) -> Transcript:
    """Parse an SRT or WebVTT file into a clean Transcript with word-level timestamps."""
    raw = subtitle_path.read_text(encoding="utf-8", errors="replace")
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n{2,}", raw)

    segments: list[TranscriptSegment] = []
    all_words: list[WordTimestamp] = []

    for block in blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        ts_idx = -1
        match = None
        for idx, line in enumerate(lines):
            m = _TIMESTAMP_RE.search(line)
            if m:
                ts_idx = idx
                match = m
                break
        if match is None:
            continue

        start = _parse_timestamp_to_sec(match.group("start"))
        end = _parse_timestamp_to_sec(match.group("end"))
        if end <= start:
            end = start + 0.1
        text_lines = lines[ts_idx + 1 :]
        if not text_lines:
            continue

        # In rolling YouTube VTT cues, if one line has inline <c> timestamps and an earlier line
        # does not, keep all lines but let rolling deduplication strip the carried-over prefix.
        raw_text = " ".join(text_lines)
        parsed_words = _parse_vtt_inline_words(raw_text, start, end)
        if not parsed_words:
            continue

        deduped_words = _deduplicate_rolling_words(all_words, parsed_words)
        if not deduped_words:
            continue

        clean_text = " ".join(w.word for w in deduped_words).strip()
        if not clean_text:
            continue

        segments.append(
            TranscriptSegment(
                start=round(deduped_words[0].start, 3),
                end=round(deduped_words[-1].end, 3),
                text=clean_text,
                words=deduped_words,
            )
        )
        all_words.extend(deduped_words)

    return Transcript(
        source=source,
        language="en",
        duration_sec=duration_sec,
        segments=segments,
        words=all_words,
        cost_usd=0.0,
    )


def _find_sidecar_subtitle(video_path: Path) -> Path | None:
    stem = video_path.stem
    parent = video_path.parent
    candidates = [
        parent / f"{stem}.srt",
        parent / f"{stem}.vtt",
        parent / f"{stem}.en.srt",
        parent / f"{stem}.en.vtt",
    ]
    for cand in candidates:
        if cand.exists() and cand.stat().st_size > 0:
            return cand
    return None


def _extract_embedded_subtitle(video_path: Path, work_dir: Path) -> Path | None:
    """Check if video container has a text subtitle stream and extract it to SRT."""
    probe_cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "s",
        "-show_entries",
        "stream=index,codec_name",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(probe_cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return None
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        return None
    streams = data.get("streams", [])
    if not streams:
        return None

    out_srt = work_dir / f"{video_path.stem}_embedded.srt"
    extract_cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-map",
        "0:s:0",
        str(out_srt),
    ]
    ext_proc = subprocess.run(extract_cmd, capture_output=True, text=True)
    if ext_proc.returncode == 0 and out_srt.exists() and out_srt.stat().st_size > 0:
        return out_srt
    return None


def _download_with_yt_dlp(url: str, work_dir: Path) -> tuple[Path, Path | None]:
    """Download video and any available subtitles using yt-dlp."""
    try:
        import yt_dlp  # Lazy import so unit tests without network stay lightweight
    except ImportError as exc:
        raise RuntimeError(
            "URL input requires 'yt-dlp' (pip install yt-dlp); or pass a local .mp4 path."
        ) from exc

    work_dir.mkdir(parents=True, exist_ok=True)
    outtmpl = str(work_dir / "source_%(id)s.%(ext)s")
    ydl_opts = {
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "outtmpl": outtmpl,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["en", "en-orig"],
        "subtitlesformat": "vtt/srt/best",
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        video_file = Path(ydl.prepare_filename(info))
        if not video_file.exists():
            mp4_alt = video_file.with_suffix(".mp4")
            if mp4_alt.exists():
                video_file = mp4_alt

    sub_file = _find_sidecar_subtitle(video_file)
    if sub_file is None:
        # Check any vtt/srt downloaded alongside in work_dir
        for ext in ("*.en.vtt", "*.vtt", "*.en.srt", "*.srt"):
            matches = sorted(work_dir.glob(f"{video_file.stem}{ext[1:]}"))
            if matches:
                sub_file = matches[0]
                break

    return video_file, sub_file


def _transcribe_with_faster_whisper(
    video_path: Path,
    duration_sec: float,
    resources: ResourceConfig,
) -> Transcript:
    """Fallback transcription via faster-whisper on CPU int8 with word timestamps."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "No captions were found for this video and the optional dependency 'faster-whisper' "
            "is not installed. Install it (pip install faster-whisper) or provide a sidecar "
            ".srt/.vtt next to the video."
        ) from exc

    model = WhisperModel(
        resources.whisper_model,
        device="cpu",
        compute_type=resources.whisper_compute_type,
        cpu_threads=max(1, min(4, resources.local_cpu_slots * 2)),
    )
    # Decode audio with FFmpeg ourselves (16 kHz mono float32 PCM) and pass a numpy array:
    # independent of PyAV version quirks (av.open(metadata_errors=...) crashes on some installs).
    import numpy as np

    dec = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
        capture_output=True,
    )
    if dec.returncode != 0 or not dec.stdout:
        raise RuntimeError(
            f"Could not extract audio for transcription: {dec.stderr.decode(errors='replace').strip()[:300]}"
        )
    audio = np.frombuffer(dec.stdout, dtype=np.float32)
    raw_segments_iter, info = model.transcribe(audio, word_timestamps=True, vad_filter=True)
    raw_segments = list(raw_segments_iter)

    segments: list[TranscriptSegment] = []
    all_words: list[WordTimestamp] = []

    for seg in raw_segments:
        seg_words: list[WordTimestamp] = []
        if seg.words:
            for w in seg.words:
                word_text = (w.word or "").strip()
                if not word_text:
                    continue
                wt = WordTimestamp(
                    word=word_text,
                    start=round(max(0.0, float(w.start)), 3),
                    end=round(max(float(w.start) + 0.02, float(w.end)), 3),
                )
                seg_words.append(wt)
                all_words.append(wt)
        else:
            seg_words = _interpolate_words(seg.text, float(seg.start), float(seg.end))
            all_words.extend(seg_words)

        segments.append(
            TranscriptSegment(
                start=round(max(0.0, float(seg.start)), 3),
                end=round(max(float(seg.start) + 0.05, float(seg.end)), 3),
                text=seg.text.strip(),
                words=seg_words,
            )
        )

    return Transcript(
        source="faster_whisper",
        language=getattr(info, "language", "en") or "en",
        duration_sec=duration_sec,
        segments=segments,
        words=all_words,
        cost_usd=0.0,
    )


def realign_clip_words_with_whisper(
    video_path: Path,
    *,
    clip_start_sec: float,
    clip_end_sec: float,
    resources: ResourceConfig | None = None,
) -> list[WordTimestamp]:
    """Run fast per-clip faster-whisper word alignment on ONLY the trimmed clip audio.

    Returns word timestamps shifted back into source-video coordinates [clip_start_sec, clip_end_sec],
    or an empty list if faster-whisper is unavailable or audio decoding fails.
    """
    clip_dur = round(clip_end_sec - clip_start_sec, 3)
    if clip_dur <= 0.1 or not video_path.exists():
        return []
    try:
        from faster_whisper import WhisperModel
        import numpy as np
    except ImportError:
        return []

    res = resources or ResourceConfig()
    dec = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{clip_start_sec:.3f}",
            "-t",
            f"{clip_dur:.3f}",
            "-i",
            str(video_path),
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
        return []

    audio = np.frombuffer(dec.stdout, dtype=np.float32)
    if audio.size == 0:
        return []

    try:
        model = WhisperModel(
            res.whisper_model,
            device="cpu",
            compute_type=res.whisper_compute_type,
            cpu_threads=max(1, min(4, res.local_cpu_slots * 2)),
        )
        raw_segments_iter, _info = model.transcribe(audio, word_timestamps=True, vad_filter=True)
        aligned: list[WordTimestamp] = []
        for seg in raw_segments_iter:
            if seg.words:
                for w in seg.words:
                    text = _clean_caption_text(w.word or "")
                    if not text:
                        continue
                    w_start = round(clip_start_sec + max(0.0, float(w.start)), 3)
                    w_end = round(
                        min(clip_end_sec, clip_start_sec + max(float(w.start) + 0.02, float(w.end))),
                        3,
                    )
                    if w_end > w_start:
                        aligned.append(WordTimestamp(word=text, start=w_start, end=w_end))
            else:
                seg_words = _interpolate_words(
                    seg.text,
                    clip_start_sec + max(0.0, float(seg.start)),
                    min(clip_end_sec, clip_start_sec + max(float(seg.start) + 0.05, float(seg.end))),
                )
                aligned.extend(seg_words)
        return aligned
    except Exception:
        return []


def ingest_media(
    input_source: str,
    work_dir: Path,
    resources: ResourceConfig | None = None,
) -> IngestedMedia:
    """Ingest local .mp4 or URL, preferring existing subtitles before faster-whisper."""
    work_dir.mkdir(parents=True, exist_ok=True)
    res_cfg = resources or ResourceConfig()

    yt_sub_path: Path | None = None
    if is_url(input_source):
        video_path, yt_sub_path = _download_with_yt_dlp(input_source, work_dir)
    else:
        video_path = Path(input_source).expanduser().resolve()
        if not video_path.exists():
            raise FileNotFoundError(f"Input video not found: {video_path}")

    duration_sec = probe_video_duration(video_path)

    # Priority 1: yt-dlp downloaded subtitles or local sidecar .srt/.vtt ($0, instant)
    if yt_sub_path is not None:
        transcript = parse_srt_or_vtt(
            yt_sub_path, duration_sec=duration_sec, source="yt_dlp_subtitles"
        )
        if transcript.words:
            return IngestedMedia(
                input_source=input_source,
                video_path=video_path,
                duration_sec=duration_sec,
                transcript=transcript,
            )

    sidecar = _find_sidecar_subtitle(video_path)
    if sidecar is not None:
        transcript = parse_srt_or_vtt(
            sidecar, duration_sec=duration_sec, source="sidecar_subtitles"
        )
        if transcript.words:
            return IngestedMedia(
                input_source=input_source,
                video_path=video_path,
                duration_sec=duration_sec,
                transcript=transcript,
            )

    # Priority 2: embedded subtitle track in container ($0, instant)
    embedded = _extract_embedded_subtitle(video_path, work_dir)
    if embedded is not None:
        transcript = parse_srt_or_vtt(
            embedded, duration_sec=duration_sec, source="embedded_subtitles"
        )
        if transcript.words:
            return IngestedMedia(
                input_source=input_source,
                video_path=video_path,
                duration_sec=duration_sec,
                transcript=transcript,
            )

    # Priority 3: local CPU faster-whisper (int8, $0 API cost)
    transcript = _transcribe_with_faster_whisper(video_path, duration_sec, res_cfg)
    return IngestedMedia(
        input_source=input_source,
        video_path=video_path,
        duration_sec=duration_sec,
        transcript=transcript,
    )
