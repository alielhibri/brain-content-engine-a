"""Reference media collector for YouTube Shorts channels and local video directories."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from src.analysis.models import DatasetManifest, VideoManifestEntry

_BOT_CHECK_PATTERNS = (
    "sign in to confirm",
    "not a bot",
    "http error 429",
    "too many requests",
    "captcha",
    "login required",
    "cookies-from-browser",
)


def _is_bot_check_error(message: str) -> bool:
    lower = (message or "").lower()
    return any(pat in lower for pat in _BOT_CHECK_PATTERNS)


def _sanitize_error(message: str, limit: int = 360) -> str:
    clean = " ".join((message or "").replace("\r", " ").replace("\n", " ").split())
    return clean[:limit]


def _normalize_shorts_url(url: str) -> str:
    """Normalize a YouTube channel URL to its /shorts tab when no tab is specified."""
    stripped = url.strip().rstrip("/")
    parsed = urlparse(stripped)
    if "youtube.com" not in parsed.netloc.lower() and "youtu.be" not in parsed.netloc.lower():
        return stripped
    path = parsed.path.rstrip("/")
    # Already points to /shorts, /videos, /streams, /playlists, or a watch/playlist URL
    if any(path.endswith(suffix) for suffix in ("/shorts", "/videos", "/streams", "/featured")):
        return stripped
    if path.startswith(("/watch", "/playlist", "/shorts/")):
        return stripped
    if re.match(r"^/(@[^/]+|channel/[^/]+|c/[^/]+|user/[^/]+)$", path):
        return f"{stripped}/shorts"
    return stripped


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str in {"0/0", "N/A"}:
        return 0.0
    try:
        frac = Fraction(rate_str)
        return round(float(frac), 3) if frac > 0 else 0.0
    except (ValueError, ZeroDivisionError):
        try:
            val = float(rate_str)
            return round(val, 3) if val > 0 else 0.0
        except ValueError:
            return 0.0


def select_original_audio_stream(audio_streams: list[dict[str, Any]]) -> tuple[int, str, str]:
    """Choose the original non-dubbed audio stream index (0-based within audio streams).

    Returns (audio_stream_index, language_tag, stream_title).
    """
    if not audio_streams:
        return 0, "unknown", ""

    best_idx = 0
    best_score = -999
    best_lang = "unknown"
    best_title = ""

    for idx, stream in enumerate(audio_streams):
        tags = stream.get("tags") or {}
        disp = stream.get("disposition") or {}
        lang = str(tags.get("language") or "und").strip() or "und"
        title = str(tags.get("title") or tags.get("handler_name") or "").strip()
        title_l = title.lower()
        lang_l = lang.lower()

        score = 0
        if "original" in title_l:
            score += 50
        if "dub" in title_l or "auto-dubbed" in title_l:
            score -= 40
        if disp.get("default"):
            score += 15
        if disp.get("original"):
            score += 30
        if lang_l in {"en", "en-us", "en-gb", "en-orig"}:
            score += 5
        if lang_l == "und":
            score += 1

        if score > best_score:
            best_score = score
            best_idx = idx
            best_lang = lang
            best_title = title

    return best_idx, best_lang, best_title


def probe_media_metadata(video_path: Path) -> dict[str, Any]:
    """Inspect a local video file with ffprobe and return core stream/format metadata."""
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
        raise ValueError(f"ffprobe failed for {video_path}: {_sanitize_error(proc.stderr)}")

    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or []
    fmt = data.get("format") or {}

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]

    width = int(v_stream.get("width") or 0) if v_stream else 0
    height = int(v_stream.get("height") or 0) if v_stream else 0
    fps = 0.0
    if v_stream:
        fps = _parse_fps(v_stream.get("avg_frame_rate")) or _parse_fps(v_stream.get("r_frame_rate"))

    try:
        duration_sec = round(float(fmt.get("duration") or 0.0), 3)
    except (TypeError, ValueError):
        duration_sec = 0.0
    if duration_sec <= 0.0 and v_stream:
        try:
            duration_sec = round(float(v_stream.get("duration") or 0.0), 3)
        except (TypeError, ValueError):
            duration_sec = 0.0

    audio_idx, audio_lang, audio_title = select_original_audio_stream(a_streams)
    return {
        "duration_sec": duration_sec,
        "width": width,
        "height": height,
        "native_fps": fps,
        "has_audio": len(a_streams) > 0,
        "audio_stream_index": audio_idx,
        "audio_language": audio_lang if a_streams else "none",
        "audio_stream_title": audio_title,
    }


def select_popular_and_recent(
    entries: list[dict[str, Any]],
    *,
    popular_count: int = 15,
    recent_count: int = 5,
) -> list[dict[str, Any]]:
    """Select top popular_count by view_count plus first recent_count entries, deduplicated.

    Cohort tags:
      - 'popular': in top popular_count only
      - 'recent': in first recent_count only
      - 'both': in both sets
    """
    valid: list[dict[str, Any]] = []
    seen_input: set[str] = set()
    for raw in entries:
        if not raw:
            continue
        vid = str(raw.get("id") or raw.get("video_id") or "").strip()
        if not vid or vid in seen_input:
            continue
        seen_input.add(vid)
        item = dict(raw)
        item["video_id"] = vid
        valid.append(item)

    recent_slice = valid[: max(0, recent_count)]
    recent_ids = {e["video_id"] for e in recent_slice}

    # Sort candidates with numeric view_count descending; entries missing view_count rank last
    popular_sorted = sorted(
        valid,
        key=lambda e: (
            1 if isinstance(e.get("view_count"), (int, float)) else 0,
            float(e.get("view_count") or 0),
        ),
        reverse=True,
    )
    popular_slice = popular_sorted[: max(0, popular_count)]
    popular_ids = {e["video_id"] for e in popular_slice}

    ordered_ids: list[str] = []
    by_id: dict[str, dict[str, Any]] = {e["video_id"]: e for e in valid}
    for e in popular_slice + recent_slice:
        vid = e["video_id"]
        if vid not in ordered_ids:
            ordered_ids.append(vid)

    selected: list[dict[str, Any]] = []
    for vid in ordered_ids:
        item = dict(by_id[vid])
        in_pop = vid in popular_ids
        in_rec = vid in recent_ids
        if in_pop and in_rec:
            item["cohort"] = "both"
        elif in_pop:
            item["cohort"] = "popular"
        else:
            item["cohort"] = "recent"
        selected.append(item)
    return selected


def _find_downloaded_subtitle(videos_dir: Path, video_id: str) -> Path | None:
    for pattern in (
        f"{video_id}.en-orig.vtt",
        f"{video_id}.en.vtt",
        f"{video_id}.*.vtt",
        f"{video_id}.en-orig.srt",
        f"{video_id}.en.srt",
        f"{video_id}.*.srt",
    ):
        matches = sorted(videos_dir.glob(pattern))
        for m in matches:
            if m.is_file() and m.stat().st_size > 0:
                return m
    return None


def _save_manifest(manifest: DatasetManifest, dataset_dir: Path) -> Path:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    out = dataset_dir / "dataset_manifest.json"
    out.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return out


_VIEW_TEXT_RE = re.compile(
    r"([\d,.]+)\s*(billion|million|thousand|[bmk])?\b",
    re.IGNORECASE,
)


def _parse_view_count_text(text: str | None) -> int | None:
    """Parse YouTube compact/accessibility view count strings like '25M views' or '27 thousand views'."""
    if not text:
        return None
    lower = text.strip().lower()
    if "no views" in lower:
        return 0
    # Prefer the segment mentioning "view" when given full accessibilityText
    view_match = re.search(r"([\d,.]+)\s*(billion|million|thousand|[bmk])?\s+views?\b", lower)
    if view_match:
        num_str, mult_str = view_match.group(1), view_match.group(2)
    else:
        m = _VIEW_TEXT_RE.search(lower)
        if not m:
            return None
        num_str, mult_str = m.group(1), m.group(2)
    try:
        base = float(num_str.replace(",", ""))
    except ValueError:
        return None
    mult_map = {
        "k": 1_000.0,
        "thousand": 1_000.0,
        "m": 1_000_000.0,
        "million": 1_000_000.0,
        "b": 1_000_000_000.0,
        "billion": 1_000_000_000.0,
    }
    mult = mult_map.get((mult_str or "").lower(), 1.0)
    return int(round(base * mult))


def _find_all_by_key(node: Any, target_key: str, out: list[Any]) -> None:
    if isinstance(node, dict):
        if target_key in node:
            out.append(node[target_key])
        for v in node.values():
            _find_all_by_key(v, target_key, out)
    elif isinstance(node, list):
        for item in node:
            _find_all_by_key(item, target_key, out)


def _extract_shorts_from_tree(node: Any) -> list[dict[str, Any]]:
    """Extract ordered Shorts metadata from YouTube shortsLockupViewModel nodes."""
    raw_items: list[Any] = []
    _find_all_by_key(node, "shortsLockupViewModel", raw_items)
    seen: set[str] = set()
    entries: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        vid = (
            (item.get("onTap") or {})
            .get("innertubeCommand", {})
            .get("reelWatchEndpoint", {})
            .get("videoId")
        )
        if not vid or not isinstance(vid, str) or vid in seen:
            continue
        seen.add(vid)
        om = item.get("overlayMetadata") or {}
        title = str((om.get("primaryText") or {}).get("content") or "").strip()
        view_text = ""
        parts = (om.get("secondRow") or {}).get("metadataParts") or []
        if parts and isinstance(parts[0], dict):
            view_text = str((parts[0].get("text") or {}).get("content") or "")
        if not view_text:
            view_text = str((om.get("secondaryText") or {}).get("content") or "")
        if not view_text:
            view_text = str(item.get("accessibilityText") or "")
        entries.append(
            {
                "video_id": vid,
                "url": f"https://www.youtube.com/shorts/{vid}",
                "title": title,
                "view_count": _parse_view_count_text(view_text),
            }
        )
    return entries


def merge_popular_and_recent_lists(
    popular_entries: list[dict[str, Any]],
    recent_entries: list[dict[str, Any]],
    *,
    popular_count: int = 15,
    recent_count: int = 5,
) -> list[dict[str, Any]]:
    """Merge pre-sorted popular and recent Shorts lists with deduplication and cohort tags."""
    pop_slice = popular_entries[: max(0, popular_count)]
    rec_slice = recent_entries[: max(0, recent_count)]
    pop_ids = {str(e.get("video_id") or e.get("id") or "") for e in pop_slice}
    rec_ids = {str(e.get("video_id") or e.get("id") or "") for e in rec_slice}

    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in pop_slice + rec_slice:
        vid = str(raw.get("video_id") or raw.get("id") or "").strip()
        if not vid or vid in seen:
            continue
        seen.add(vid)
        item = dict(raw)
        item["video_id"] = vid
        if vid in pop_ids and vid in rec_ids:
            item["cohort"] = "both"
        elif vid in pop_ids:
            item["cohort"] = "popular"
        else:
            item["cohort"] = "recent"
        merged.append(item)
    return merged


def fetch_youtube_shorts_popular_and_recent(
    shorts_url: str,
    *,
    popular_count: int = 15,
    recent_count: int = 5,
    timeout_sec: float = 20.0,
) -> list[dict[str, Any]]:
    """Fetch Latest Shorts + official Popular sort chip via public /shorts page and InnerTube browse.

    Raises RuntimeError if YouTube returns a bot-check/sign-in page; returns [] if layout lacks chip.
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }
    req = urllib.request.Request(shorts_url, headers=headers)
    try:
        html = urllib.request.urlopen(req, timeout=timeout_sec).read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP error {exc.code} fetching {shorts_url}: {exc.reason}") from exc

    m_data = re.search(r"var ytInitialData = (\{.*?\});</script>", html)
    if not m_data:
        return []
    try:
        initial_data = json.loads(m_data.group(1))
    except json.JSONDecodeError:
        return []

    recent_entries = _extract_shorts_from_tree(initial_data)
    if not recent_entries:
        return []

    # Locate the official "Popular" sort chip continuation token
    chips: list[Any] = []
    _find_all_by_key(initial_data, "chipViewModel", chips)
    pop_chip = next((c for c in chips if isinstance(c, dict) and str(c.get("text") or "").strip().lower() == "popular"), None)
    if pop_chip is None:
        return []

    tokens: list[Any] = []
    _find_all_by_key(pop_chip, "token", tokens)
    m_key = re.search(r'"INNERTUBE_API_KEY":"([^"]+)"', html)
    m_ver = re.search(r'"INNERTUBE_CLIENT_VERSION":"([^"]+)"', html)
    if not tokens or not m_key or not m_ver:
        return []

    body = json.dumps(
        {
            "context": {
                "client": {
                    "clientName": "WEB",
                    "clientVersion": m_ver.group(1),
                    "hl": "en",
                    "gl": "US",
                }
            },
            "continuation": str(tokens[0]),
        }
    ).encode("utf-8")
    browse_req = urllib.request.Request(
        f"https://www.youtube.com/youtubei/v1/browse?key={m_key.group(1)}",
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": headers["User-Agent"]},
    )
    browse_raw = urllib.request.urlopen(browse_req, timeout=timeout_sec).read().decode("utf-8", errors="replace")
    browse_json = json.loads(browse_raw)
    popular_entries = _extract_shorts_from_tree(browse_json)
    if not popular_entries:
        return []

    return merge_popular_and_recent_lists(
        popular_entries,
        recent_entries,
        popular_count=popular_count,
        recent_count=recent_count,
    )


def _download_public_poster(video_id: str, posters_dir: Path, timeout_sec: float = 15.0) -> Path | None:
    """Fetch public YouTube poster frame (frame0.jpg / hqdefault.jpg) for single-frame visual review."""
    posters_dir.mkdir(parents=True, exist_ok=True)
    out_path = posters_dir / f"{video_id}.jpg"
    if out_path.exists() and out_path.stat().st_size > 1000:
        return out_path
    headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}
    for name in ("frame0.jpg", "hqdefault.jpg"):
        url = f"https://i.ytimg.com/vi/{video_id}/{name}"
        try:
            req = urllib.request.Request(url, headers=headers)
            data = urllib.request.urlopen(req, timeout=timeout_sec).read()
            if data and len(data) > 1000:
                out_path.write_bytes(data)
                return out_path
        except Exception:
            continue
    return None


def _populate_metadata_and_vtt_only(
    ydl_module: Any,
    entry: VideoManifestEntry,
    videos_dir: Path,
    posters_dir: Path,
    js_runtimes: dict[str, dict[str, Any]],
    sleep_interval: float,
) -> None:
    """Fetch public metadata, original VTT captions, and poster thumbnail without downloading MP4."""
    meta_opts: dict[str, Any] = {
        "skip_download": True,
        "outtmpl": str(videos_dir / f"{entry.video_id}.%(ext)s"),
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["en-orig", "en"],
        "subtitlesformat": "vtt/srt/best",
        "sleep_interval_requests": max(0.5, min(1.5, sleep_interval / 2.0)),
        "quiet": True,
        "no_warnings": True,
        "retries": 1,
    }
    if js_runtimes:
        meta_opts["js_runtimes"] = js_runtimes
    try:
        with ydl_module.YoutubeDL(meta_opts) as ydl:
            vinfo = ydl.extract_info(entry.url, download=True)
        if isinstance(vinfo, dict):
            entry.title = str(vinfo.get("title") or entry.title)
            entry.upload_date = str(vinfo.get("upload_date") or entry.upload_date)
            if isinstance(vinfo.get("view_count"), (int, float)):
                entry.view_count = int(vinfo["view_count"])
            if isinstance(vinfo.get("like_count"), (int, float)):
                entry.like_count = int(vinfo["like_count"])
            if isinstance(vinfo.get("comment_count"), (int, float)):
                entry.comment_count = int(vinfo["comment_count"])
            if isinstance(vinfo.get("duration"), (int, float)) and vinfo["duration"] > 0:
                entry.duration_sec = round(float(vinfo["duration"]), 3)
            if isinstance(vinfo.get("width"), int) and vinfo["width"] > 0:
                entry.width = vinfo["width"]
            if isinstance(vinfo.get("height"), int) and vinfo["height"] > 0:
                entry.height = vinfo["height"]
            if isinstance(vinfo.get("fps"), (int, float)) and vinfo["fps"] > 0:
                entry.native_fps = round(float(vinfo["fps"]), 3)
            if vinfo.get("language"):
                entry.audio_language = str(vinfo["language"])
    except Exception:
        pass

    sub = _find_downloaded_subtitle(videos_dir, entry.video_id)
    if sub is not None:
        entry.local_subtitle_path = str(sub.resolve())
    poster = _download_public_poster(entry.video_id, posters_dir)
    if poster is not None:
        entry.local_poster_path = str(poster.resolve())


def collect_youtube_channel(
    url: str,
    *,
    dataset_dir: Path,
    slug: str,
    popular_count: int = 15,
    recent_count: int = 5,
    sleep_interval: float = 2.0,
    max_playlist_scan: int = 400,
    reuse_existing: bool = True,
) -> DatasetManifest:
    """Collect metadata and download popular + recent Shorts politely via yt-dlp.

    Never attempts anti-bot bypassing or cookie extraction. Stops MP4 attempts cleanly if gated,
    collecting only public metadata, original captions (.vtt), and poster thumbnails.
    """
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("yt-dlp is required for YouTube collection (pip install yt-dlp).") from exc

    norm_url = _normalize_shorts_url(url)
    videos_dir = dataset_dir / "videos"
    posters_dir = dataset_dir / "posters"
    videos_dir.mkdir(parents=True, exist_ok=True)
    posters_dir.mkdir(parents=True, exist_ok=True)

    manifest = DatasetManifest(
        slug=slug,
        source_url=norm_url,
        requested_popular=popular_count,
        requested_recent=recent_count,
    )

    selected: list[dict[str, Any]] = []
    # Strategy 1: YouTube /shorts HTML + official "Popular" chip InnerTube browse (exact popular + latest order)
    if "/shorts" in urlparse(norm_url).path:
        try:
            selected = fetch_youtube_shorts_popular_and_recent(
                norm_url,
                popular_count=popular_count,
                recent_count=recent_count,
            )
        except Exception as exc:
            err = _sanitize_error(str(exc))
            if _is_bot_check_error(err):
                manifest.access_limited = True
                manifest.access_note = f"YouTube bot-check/sign-in gate encountered during Shorts listing: {err}"
                _save_manifest(manifest, dataset_dir)
                return manifest
            selected = []

    # Strategy 2: Fallback to yt-dlp flat playlist extraction + local popular/recent sorting
    if not selected:
        flat_opts: dict[str, Any] = {
            "extract_flat": "in_playlist",
            "playlistend": max_playlist_scan,
            "sleep_interval_requests": max(1.0, sleep_interval / 2.0),
            "quiet": True,
            "no_warnings": True,
            "ignoreerrors": False,
        }
        try:
            with yt_dlp.YoutubeDL(flat_opts) as ydl:
                info = ydl.extract_info(norm_url, download=False)
        except Exception as exc:
            err = _sanitize_error(str(exc))
            manifest.access_limited = True
            if _is_bot_check_error(err):
                manifest.access_note = f"YouTube bot-check/sign-in gate encountered during channel listing: {err}"
            else:
                manifest.access_note = f"Channel listing failed: {err}"
            _save_manifest(manifest, dataset_dir)
            return manifest

        raw_entries = list((info or {}).get("entries") or [])
        if not raw_entries:
            manifest.access_limited = True
            manifest.access_note = f"No entries returned by yt-dlp for URL: {norm_url}"
            _save_manifest(manifest, dataset_dir)
            return manifest

        selected = select_popular_and_recent(
            raw_entries,
            popular_count=popular_count,
            recent_count=recent_count,
        )

    js_runtimes: dict[str, dict[str, Any]] = {}
    for rt in ("deno", "node", "bun"):
        if shutil.which(rt):
            js_runtimes[rt] = {}

    consecutive_bot_blocks = 0
    consecutive_403 = 0
    for item in selected:
        vid = item["video_id"]
        vid_url = str(item.get("url") or f"https://www.youtube.com/shorts/{vid}")
        if not vid_url.startswith("http"):
            vid_url = f"https://www.youtube.com/shorts/{vid}"

        entry = VideoManifestEntry(
            video_id=vid,
            url=vid_url,
            title=str(item.get("title") or ""),
            upload_date=str(item.get("upload_date") or ""),
            cohort=item["cohort"],
            view_count=int(item["view_count"]) if isinstance(item.get("view_count"), (int, float)) else None,
            like_count=int(item["like_count"]) if isinstance(item.get("like_count"), (int, float)) else None,
            comment_count=int(item["comment_count"]) if isinstance(item.get("comment_count"), (int, float)) else None,
            duration_sec=round(float(item.get("duration") or 0.0), 3),
        )

        existing_mp4 = videos_dir / f"{vid}.mp4"
        if reuse_existing and existing_mp4.exists() and existing_mp4.stat().st_size > 0:
            try:
                meta = probe_media_metadata(existing_mp4)
                entry.duration_sec = meta["duration_sec"] or entry.duration_sec
                entry.width = meta["width"]
                entry.height = meta["height"]
                entry.native_fps = meta["native_fps"]
                entry.audio_language = meta["audio_language"]
                entry.audio_stream_index = meta["audio_stream_index"]
                entry.audio_stream_title = meta["audio_stream_title"]
                entry.local_video_path = str(existing_mp4.resolve())
                sub = _find_downloaded_subtitle(videos_dir, vid)
                if sub is not None:
                    entry.local_subtitle_path = str(sub.resolve())
                poster = _download_public_poster(vid, posters_dir)
                if poster is not None:
                    entry.local_poster_path = str(poster.resolve())
                entry.download_status = "downloaded"
                manifest.videos.append(entry)
                consecutive_bot_blocks = 0
                consecutive_403 = 0
                continue
            except Exception:
                pass

        if consecutive_bot_blocks >= 2 or consecutive_403 >= 3:
            entry.download_status = "blocked_bot_check"
            entry.error_message = "MP4 download skipped after repeated HTTP 403/bot-check responses; public metadata/VTT/poster collected."
            _populate_metadata_and_vtt_only(yt_dlp, entry, videos_dir, posters_dir, js_runtimes, sleep_interval)
            manifest.videos.append(entry)
            _save_manifest(manifest, dataset_dir)
            continue

        dl_opts: dict[str, Any] = {
            "format": (
                "bestvideo[ext=mp4][vcodec^=avc1][height<=1920]+bestaudio[format_note*=original][ext=m4a]/"
                "bestvideo[ext=mp4][vcodec^=avc1][height<=1920]+bestaudio[language*=-orig][ext=m4a]/"
                "bestvideo[ext=mp4][vcodec^=avc1][height<=1920]+bestaudio[format_note!*='dubbed'][ext=m4a]/"
                "bestvideo[ext=mp4][vcodec^=avc1][height<=1920]+bestaudio[ext=m4a]/"
                "bestvideo[ext=mp4][height<=1920]+bestaudio[ext=m4a]/"
                "best[ext=mp4]/best"
            ),
            "merge_output_format": "mp4",
            "outtmpl": str(videos_dir / f"{vid}.%(ext)s"),
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": ["en-orig", "en"],
            "subtitlesformat": "vtt/srt/best",
            "sleep_interval": max(0.5, sleep_interval),
            "max_sleep_interval": max(1.0, sleep_interval + 2.0),
            "sleep_interval_requests": max(0.5, sleep_interval / 2.0),
            "quiet": True,
            "no_warnings": True,
            "retries": 1,
        }
        if js_runtimes:
            dl_opts["js_runtimes"] = js_runtimes
        try:
            with yt_dlp.YoutubeDL(dl_opts) as ydl:
                vinfo = ydl.extract_info(vid_url, download=True)
            if isinstance(vinfo, dict):
                entry.title = str(vinfo.get("title") or entry.title)
                entry.upload_date = str(vinfo.get("upload_date") or entry.upload_date)
                if isinstance(vinfo.get("view_count"), (int, float)):
                    entry.view_count = int(vinfo["view_count"])
                if isinstance(vinfo.get("like_count"), (int, float)):
                    entry.like_count = int(vinfo["like_count"])
                if isinstance(vinfo.get("comment_count"), (int, float)):
                    entry.comment_count = int(vinfo["comment_count"])
                if isinstance(vinfo.get("duration"), (int, float)) and vinfo["duration"] > 0:
                    entry.duration_sec = round(float(vinfo["duration"]), 3)
                if isinstance(vinfo.get("width"), int) and vinfo["width"] > 0:
                    entry.width = vinfo["width"]
                if isinstance(vinfo.get("height"), int) and vinfo["height"] > 0:
                    entry.height = vinfo["height"]
                if isinstance(vinfo.get("fps"), (int, float)) and vinfo["fps"] > 0:
                    entry.native_fps = round(float(vinfo["fps"]), 3)
                if vinfo.get("language"):
                    entry.audio_language = str(vinfo["language"])

            mp4_path = existing_mp4
            if not mp4_path.exists():
                alt_matches = sorted(p for p in videos_dir.glob(f"{vid}.*") if p.suffix.lower() in {".mp4", ".mkv", ".webm"})
                if alt_matches:
                    mp4_path = alt_matches[0]

            if not mp4_path.exists() or mp4_path.stat().st_size == 0:
                entry.download_status = "error"
                entry.error_message = "Downloaded file missing or empty."
            else:
                meta = probe_media_metadata(mp4_path)
                entry.duration_sec = meta["duration_sec"] or entry.duration_sec
                entry.width = meta["width"]
                entry.height = meta["height"]
                entry.native_fps = meta["native_fps"]
                if meta["audio_language"] not in {"und", "unknown"}:
                    entry.audio_language = meta["audio_language"]
                elif entry.audio_language == "unknown":
                    entry.audio_language = meta["audio_language"]
                entry.audio_stream_index = meta["audio_stream_index"]
                entry.audio_stream_title = meta["audio_stream_title"]
                entry.local_video_path = str(mp4_path.resolve())
                sub = _find_downloaded_subtitle(videos_dir, vid)
                if sub is not None:
                    entry.local_subtitle_path = str(sub.resolve())
                poster = _download_public_poster(vid, posters_dir)
                if poster is not None:
                    entry.local_poster_path = str(poster.resolve())
                entry.download_status = "downloaded"
                consecutive_bot_blocks = 0
                consecutive_403 = 0
        except Exception as exc:
            err = _sanitize_error(str(exc))
            entry.error_message = err
            if _is_bot_check_error(err):
                entry.download_status = "blocked_bot_check"
                consecutive_bot_blocks += 1
                manifest.access_limited = True
                manifest.access_note = f"YouTube bot-check/sign-in gate encountered during video download: {err}"
                _populate_metadata_and_vtt_only(yt_dlp, entry, videos_dir, posters_dir, js_runtimes, sleep_interval)
            elif "http error 403" in err.lower() or "403: forbidden" in err.lower() or "downloaded file is empty" in err.lower():
                entry.download_status = "blocked_bot_check"
                consecutive_403 += 1
                manifest.access_limited = True
                manifest.access_note = f"YouTube googlevideo CDN returned HTTP 403 Forbidden (or empty stream): {err}"
                _populate_metadata_and_vtt_only(yt_dlp, entry, videos_dir, posters_dir, js_runtimes, sleep_interval)
            else:
                entry.download_status = "error"

        manifest.videos.append(entry)
        _save_manifest(manifest, dataset_dir)

    _save_manifest(manifest, dataset_dir)
    return manifest


def collect_local_directory(
    local_dir: Path,
    *,
    dataset_dir: Path,
    slug: str,
) -> DatasetManifest:
    """Build a DatasetManifest from a local directory of .mp4 files."""
    resolved = local_dir.expanduser().resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise FileNotFoundError(f"Local video directory not found: {resolved}")

    sidecar_meta: dict[str, dict[str, Any]] = {}
    sidecar_path = resolved / "dataset_manifest.json"
    if sidecar_path.exists():
        try:
            raw = json.loads(sidecar_path.read_text(encoding="utf-8"))
            for v in raw.get("videos") or []:
                vid = str(v.get("video_id") or "")
                if vid:
                    sidecar_meta[vid] = v
        except Exception:
            sidecar_meta = {}

    mp4s = sorted(p for p in resolved.iterdir() if p.is_file() and p.suffix.lower() == ".mp4")
    manifest = DatasetManifest(
        slug=slug,
        local_dir=str(resolved),
        requested_popular=0,
        requested_recent=0,
    )

    for mp4 in mp4s:
        vid = mp4.stem
        sc = sidecar_meta.get(vid, {})
        meta = probe_media_metadata(mp4)
        sub = _find_downloaded_subtitle(resolved, vid)
        cohort_val = sc.get("cohort", "local")
        if cohort_val not in {"popular", "recent", "both", "local"}:
            cohort_val = "local"
        manifest.videos.append(
            VideoManifestEntry(
                video_id=vid,
                url=str(sc.get("url") or ""),
                title=str(sc.get("title") or vid),
                upload_date=str(sc.get("upload_date") or ""),
                cohort=cohort_val,
                view_count=sc.get("view_count"),
                like_count=sc.get("like_count"),
                comment_count=sc.get("comment_count"),
                duration_sec=meta["duration_sec"],
                width=meta["width"],
                height=meta["height"],
                native_fps=meta["native_fps"],
                audio_language=meta["audio_language"],
                audio_stream_index=meta["audio_stream_index"],
                audio_stream_title=meta["audio_stream_title"],
                local_video_path=str(mp4.resolve()),
                local_subtitle_path=str(sub.resolve()) if sub else "",
                download_status="local",
            )
        )

    _save_manifest(manifest, dataset_dir)
    return manifest
