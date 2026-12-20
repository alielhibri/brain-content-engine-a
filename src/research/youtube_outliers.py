"""Official YouTube Data API v3 Shorts Outlier Research Engine.

Tracks competitor channels listed in research_configs/<niche>.json using YOUTUBE_API_KEY,
enforces a deterministic daily YouTube API quota unit cap (default 5,000 units),
computes account-normalized, age-adjusted outlier scores, and writes ranked JSON + Markdown reports.
"""

from __future__ import annotations

import json
import re
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field, model_validator

from src.publish.base import load_secret

YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"

# Official YouTube Data API v3 quota unit costs
YOUTUBE_QUOTA_COSTS: dict[str, int] = {
    "channels.list": 1,
    "playlistItems.list": 1,
    "videos.list": 1,
    "search.list": 100,  # Intentionally avoided; included for completeness
}

_ISO_DURATION_RE = re.compile(
    r"^PT(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?$"
)


class QuotaCapExceededError(RuntimeError):
    """Raised deterministically before a YouTube API call would exceed daily_quota_cap."""


class ChannelTarget(BaseModel):
    """Competitor channel specified by YouTube channel ID (UC...) or @handle."""

    channel_id: str | None = None
    handle: str | None = None
    label: str | None = None

    @model_validator(mode="after")
    def validate_identifier(self) -> ChannelTarget:
        if not self.channel_id and not self.handle:
            raise ValueError("ChannelTarget must specify either channel_id or handle")
        return self


class OutlierResearchConfig(BaseModel):
    """Configuration loaded from research_configs/<niche>.json."""

    niche_name: str = Field(..., min_length=1)
    channels: list[ChannelTarget] = Field(..., min_length=1)
    shorts_per_channel: int = Field(default=30, ge=1, le=50)
    max_short_duration_sec: int = Field(default=60, ge=15, le=180)
    daily_quota_cap: int = Field(default=5000, ge=1, le=10000)
    min_outlier_score: float = Field(default=1.5, ge=0.1)
    top_n: int = Field(default=25, ge=1, le=200)
    age_decay_exponent: float = Field(default=0.65, gt=0.0, le=1.0)


class ShortVideoSample(BaseModel):
    video_id: str
    channel_id: str
    channel_title: str
    title: str
    published_at: str
    duration_sec: int
    view_count: int = Field(..., ge=0)
    like_count: int = Field(default=0, ge=0)
    comment_count: int = Field(default=0, ge=0)


class ChannelBaseline(BaseModel):
    channel_id: str
    channel_title: str
    sampled_shorts: int
    median_views: float
    median_views_per_hour: float
    median_age_adjusted_rate: float


class ScoredOutlier(BaseModel):
    rank: int = 0
    video_id: str
    url: str
    channel_id: str
    channel_title: str
    title: str
    published_at: str
    duration_sec: int
    age_hours: float
    view_count: int
    like_count: int
    comment_count: int
    views_per_hour: float
    channel_median_views: float
    channel_median_vph: float
    raw_views_ratio: float
    vph_ratio: float
    outlier_score: float
    why_flagged: str


class QuotaSummary(BaseModel):
    daily_quota_cap: int
    units_used: int
    units_remaining: int
    calls_by_endpoint: dict[str, int] = Field(default_factory=dict)


class OutlierReport(BaseModel):
    niche_name: str
    generated_at: str
    mock_api: bool = False
    quota: QuotaSummary
    channel_baselines: list[ChannelBaseline] = Field(default_factory=list)
    outliers: list[ScoredOutlier] = Field(default_factory=list)


class YouTubeQuotaTracker:
    """Deterministic YouTube Data API v3 quota unit counter enforcing daily_quota_cap."""

    def __init__(self, daily_quota_cap: int = 5000) -> None:
        self.daily_quota_cap = daily_quota_cap
        self.units_used = 0
        self.calls_by_endpoint: dict[str, int] = {}

    def consume(self, endpoint: str, units: int | None = None) -> int:
        cost = units if units is not None else YOUTUBE_QUOTA_COSTS.get(endpoint, 1)
        if self.units_used + cost > self.daily_quota_cap:
            raise QuotaCapExceededError(
                f"YouTube API daily quota cap ({self.daily_quota_cap} units) would be exceeded "
                f"by {endpoint} (+{cost} units; already used {self.units_used})."
            )
        self.units_used += cost
        self.calls_by_endpoint[endpoint] = self.calls_by_endpoint.get(endpoint, 0) + 1
        return self.units_used

    def summary(self) -> QuotaSummary:
        return QuotaSummary(
            daily_quota_cap=self.daily_quota_cap,
            units_used=self.units_used,
            units_remaining=max(0, self.daily_quota_cap - self.units_used),
            calls_by_endpoint=dict(self.calls_by_endpoint),
        )


def parse_iso8601_duration_sec(duration: str) -> int:
    """Parse YouTube ISO-8601 duration (e.g. 'PT45S', 'PT1M2S') into integer seconds."""
    m = _ISO_DURATION_RE.match(duration.strip())
    if not m:
        return 0
    hours = int(m.group("hours") or 0)
    minutes = int(m.group("minutes") or 0)
    seconds = int(m.group("seconds") or 0)
    return hours * 3600 + minutes * 60 + seconds


def _parse_utc(ts: str) -> datetime:
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def score_channel_outliers(
    samples_by_channel: dict[str, list[ShortVideoSample]],
    *,
    now_utc: datetime | None = None,
    age_decay_exponent: float = 0.65,
    min_outlier_score: float = 1.5,
    top_n: int = 25,
) -> tuple[list[ChannelBaseline], list[ScoredOutlier]]:
    """Compute account-normalized, age-adjusted outlier scores across channels.

    Scoring formula:
      age_hours = max(1.0, (now_utc - published_at).total_seconds() / 3600.0)
      age_adjusted_rate = view_count / (age_hours ** age_decay_exponent)
      channel_baseline = max(1.0, median(age_adjusted_rate for channel Shorts))
      outlier_score = age_adjusted_rate / channel_baseline

    This ensures a small channel's 10x breakout Short decisively outranks a large
    channel's 0.5x underperforming Short, while normalizing fairly across video age.
    """
    ref_now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    baselines: list[ChannelBaseline] = []
    scored_all: list[ScoredOutlier] = []

    for channel_id, videos in samples_by_channel.items():
        if not videos:
            continue

        metrics: list[tuple[ShortVideoSample, float, float, float]] = []
        for v in videos:
            pub_dt = _parse_utc(v.published_at)
            age_hours = max(1.0, (ref_now - pub_dt).total_seconds() / 3600.0)
            vph = v.view_count / age_hours
            adj_rate = v.view_count / (age_hours**age_decay_exponent)
            metrics.append((v, age_hours, vph, adj_rate))

        med_views = float(statistics.median(v.view_count for v, _, _, _ in metrics))
        med_vph = float(statistics.median(vph for _, _, vph, _ in metrics))
        med_adj = max(1.0, float(statistics.median(adj for _, _, _, adj in metrics)))
        ch_title = videos[0].channel_title

        baselines.append(
            ChannelBaseline(
                channel_id=channel_id,
                channel_title=ch_title,
                sampled_shorts=len(videos),
                median_views=round(med_views, 2),
                median_views_per_hour=round(med_vph, 2),
                median_age_adjusted_rate=round(med_adj, 3),
            )
        )

        for v, age_hours, vph, adj_rate in metrics:
            score = round(adj_rate / med_adj, 3)
            if score < min_outlier_score:
                continue
            raw_ratio = round(v.view_count / max(1.0, med_views), 2)
            vph_ratio = round(vph / max(0.01, med_vph), 2)
            why = (
                f"{score:.2f}x channel age-adjusted baseline "
                f"({v.view_count:,} views in {age_hours:.1f}h = {vph:,.1f} views/hr "
                f"vs channel median {med_views:,.0f} views / {med_vph:,.1f} views/hr)"
            )
            scored_all.append(
                ScoredOutlier(
                    video_id=v.video_id,
                    url=f"https://www.youtube.com/shorts/{v.video_id}",
                    channel_id=channel_id,
                    channel_title=ch_title,
                    title=v.title,
                    published_at=v.published_at,
                    duration_sec=v.duration_sec,
                    age_hours=round(age_hours, 2),
                    view_count=v.view_count,
                    like_count=v.like_count,
                    comment_count=v.comment_count,
                    views_per_hour=round(vph, 2),
                    channel_median_views=round(med_views, 2),
                    channel_median_vph=round(med_vph, 2),
                    raw_views_ratio=raw_ratio,
                    vph_ratio=vph_ratio,
                    outlier_score=score,
                    why_flagged=why,
                )
            )

    scored_all.sort(key=lambda o: (o.outlier_score, o.vph_ratio, o.view_count), reverse=True)
    ranked = scored_all[:top_n]
    for idx, item in enumerate(ranked, start=1):
        item.rank = idx

    return baselines, ranked


def _generate_mock_samples(
    config: OutlierResearchConfig,
    now_utc: datetime,
    quota: YouTubeQuotaTracker,
) -> dict[str, list[ShortVideoSample]]:
    """Generate deterministic offline multi-channel Shorts data for --mock-api testing."""
    samples_by_channel: dict[str, list[ShortVideoSample]] = {}
    for ch_idx, ch in enumerate(config.channels, start=1):
        # Account for official API calls that would have occurred (channels + playlistItems + videos)
        quota.consume("channels.list", 1)
        quota.consume("playlistItems.list", 1)
        quota.consume("videos.list", 1)

        ch_id = ch.channel_id or f"UC_MOCK_CH_{ch_idx:02d}"
        ch_title = ch.label or ch.handle or ch_id
        # Mix small channels (median ~1,500) and large channels (median ~120,000)
        base_views = 1500 if ch_idx % 2 == 1 else 120_000
        ch_videos: list[ShortVideoSample] = []

        count = min(config.shorts_per_channel, 10)
        for v_idx in range(1, count + 1):
            age_h = 24.0 * v_idx
            pub_iso = (now_utc - timedelta(hours=age_h)).strftime("%Y-%m-%dT%H:%M:%SZ")
            # Make video #1 on odd (small) channels a 9x breakout, and video #2 a 3.5x winner
            if v_idx == 1 and ch_idx % 2 == 1:
                views = int(base_views * 9.5 * ((age_h / 72.0) ** 0.65))
                title = f"Nobody talks about this {config.niche_name} shortcut #Shorts"
            elif v_idx == 2 and ch_idx % 2 == 0:
                views = int(base_views * 3.8 * ((age_h / 72.0) ** 0.65))
                title = f"Stop doing this one {config.niche_name} mistake #Shorts"
            else:
                views = int(base_views * (0.85 + 0.05 * (v_idx % 4)) * ((age_h / 72.0) ** 0.65))
                title = f"Daily {config.niche_name} breakdown #{v_idx} #Shorts"

            ch_videos.append(
                ShortVideoSample(
                    video_id=f"mock_{ch_idx:02d}_{v_idx:02d}",
                    channel_id=ch_id,
                    channel_title=ch_title,
                    title=title,
                    published_at=pub_iso,
                    duration_sec=34 + (v_idx % 18),
                    view_count=max(50, views),
                    like_count=max(5, views // 18),
                    comment_count=max(1, views // 140),
                )
            )
        samples_by_channel[ch_id] = ch_videos
    return samples_by_channel


def _fetch_live_channel_shorts(
    config: OutlierResearchConfig,
    api_key: str,
    quota: YouTubeQuotaTracker,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, list[ShortVideoSample]]:
    """Fetch latest Shorts per channel via official YouTube Data API v3 (channels -> playlistItems -> videos)."""
    samples_by_channel: dict[str, list[ShortVideoSample]] = {}

    with httpx.Client(transport=transport, timeout=30.0) as client:
        for ch in config.channels:
            # 1. Resolve channel ID & uploads playlist ID (1 quota unit)
            quota.consume("channels.list", 1)
            ch_params: dict[str, Any] = {
                "part": "snippet,contentDetails",
                "key": api_key,
            }
            if ch.channel_id:
                ch_params["id"] = ch.channel_id
            else:
                ch_params["forHandle"] = (ch.handle or "").lstrip("@")

            ch_resp = client.get(f"{YOUTUBE_API_BASE}/channels", params=ch_params)
            ch_resp.raise_for_status()
            items = ch_resp.json().get("items") or []
            if not items:
                continue

            ch_item = items[0]
            resolved_id = ch_item["id"]
            ch_title = (ch_item.get("snippet") or {}).get("title") or ch.label or resolved_id
            uploads_playlist = (
                (ch_item.get("contentDetails") or {})
                .get("relatedPlaylists", {})
                .get("uploads")
            )
            if not uploads_playlist:
                continue

            # 2. Fetch recent uploads video IDs from uploads playlist (1 quota unit per page, up to 50)
            quota.consume("playlistItems.list", 1)
            pl_resp = client.get(
                f"{YOUTUBE_API_BASE}/playlistItems",
                params={
                    "part": "contentDetails",
                    "playlistId": uploads_playlist,
                    "maxResults": min(50, max(config.shorts_per_channel, 30)),
                    "key": api_key,
                },
            )
            pl_resp.raise_for_status()
            video_ids = [
                it["contentDetails"]["videoId"]
                for it in (pl_resp.json().get("items") or [])
                if (it.get("contentDetails") or {}).get("videoId")
            ]
            if not video_ids:
                continue

            # 3. Fetch video stats & durations in a single batched videos.list call (1 quota unit)
            quota.consume("videos.list", 1)
            vid_resp = client.get(
                f"{YOUTUBE_API_BASE}/videos",
                params={
                    "part": "snippet,contentDetails,statistics",
                    "id": ",".join(video_ids[:50]),
                    "key": api_key,
                },
            )
            vid_resp.raise_for_status()

            shorts: list[ShortVideoSample] = []
            for v_item in vid_resp.json().get("items") or []:
                dur_sec = parse_iso8601_duration_sec(
                    (v_item.get("contentDetails") or {}).get("duration", "")
                )
                if dur_sec <= 0 or dur_sec > config.max_short_duration_sec:
                    continue
                snippet = v_item.get("snippet") or {}
                stats = v_item.get("statistics") or {}
                shorts.append(
                    ShortVideoSample(
                        video_id=v_item["id"],
                        channel_id=resolved_id,
                        channel_title=ch_title,
                        title=snippet.get("title", ""),
                        published_at=snippet.get("publishedAt", datetime.now(timezone.utc).isoformat()),
                        duration_sec=dur_sec,
                        view_count=int(stats.get("viewCount", 0)),
                        like_count=int(stats.get("likeCount", 0)),
                        comment_count=int(stats.get("commentCount", 0)),
                    )
                )
                if len(shorts) >= config.shorts_per_channel:
                    break

            if shorts:
                samples_by_channel[resolved_id] = shorts

    return samples_by_channel


def render_outlier_markdown(report: OutlierReport) -> str:
    """Render a concise Markdown summary explaining why each outlier was flagged."""
    lines = [
        f"# YouTube Shorts Outlier Research — `{report.niche_name}`",
        "",
        f"- **Generated (UTC):** `{report.generated_at}`",
        f"- **Mode:** `{'MOCK API (offline)' if report.mock_api else 'LIVE YouTube Data API v3'}`",
        f"- **API Quota Used:** `{report.quota.units_used} / {report.quota.daily_quota_cap}` units "
        f"(`{report.quota.units_remaining}` remaining)",
        f"- **Channels Analyzed:** `{len(report.channel_baselines)}` | **Outliers Flagged:** `{len(report.outliers)}`",
        "",
        "## Top Ranked Outliers (Account-Normalized & Age-Adjusted)",
        "",
        "| Rank | Score | Channel | Views | Age (h) | Views/hr | Title |",
        "| :---: | :---: | :--- | ---: | ---: | ---: | :--- |",
    ]
    for o in report.outliers:
        safe_title = o.title.replace("|", "\\|")[:72]
        lines.append(
            f"| #{o.rank} | **{o.outlier_score:.2f}x** | {o.channel_title} | "
            f"{o.view_count:,} | {o.age_hours:.1f} | {o.views_per_hour:,.1f} | [{safe_title}]({o.url}) |"
        )

    lines.extend(["", "## Why Each Outlier Was Flagged", ""])
    if not report.outliers:
        lines.append("_No Shorts exceeded the configured `min_outlier_score` threshold._")
    else:
        for o in report.outliers:
            lines.append(f"- **#{o.rank} [{o.title}]({o.url})** (`{o.channel_title}`): {o.why_flagged}.")

    lines.extend(["", "## Channel Baselines", ""])
    for ch in report.channel_baselines:
        lines.append(
            f"- **{ch.channel_title}** (`{ch.channel_id}`): {ch.sampled_shorts} Shorts sampled | "
            f"median `{ch.median_views:,.0f}` views | median `{ch.median_views_per_hour:,.1f}` views/hr"
        )
    return "\n".join(lines) + "\n"


def load_research_config(path: Path | str) -> OutlierResearchConfig:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Research config not found: {cfg_path}")
    return OutlierResearchConfig.model_validate(json.loads(cfg_path.read_text(encoding="utf-8")))


def run_outlier_research(
    *,
    config: OutlierResearchConfig,
    output_dir: Path | str = Path("output/research"),
    mock_api: bool = False,
    api_key: str | None = None,
    credentials_path: Path | None = None,
    transport: httpx.BaseTransport | None = None,
    now_utc: datetime | None = None,
) -> tuple[OutlierReport, Path, Path]:
    """Run the YouTube Shorts outlier tracker and write JSON + Markdown reports."""
    ref_now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    quota = YouTubeQuotaTracker(daily_quota_cap=config.daily_quota_cap)

    if mock_api:
        samples = _generate_mock_samples(config, ref_now, quota)
    else:
        resolved_key = api_key or load_secret("YOUTUBE_API_KEY", "youtube_api_key", credentials_path)
        if not resolved_key:
            raise ValueError(
                "YOUTUBE_API_KEY is not set. Export YOUTUBE_API_KEY or run with --mock-api."
            )
        samples = _fetch_live_channel_shorts(config, resolved_key, quota, transport=transport)

    baselines, outliers = score_channel_outliers(
        samples,
        now_utc=ref_now,
        age_decay_exponent=config.age_decay_exponent,
        min_outlier_score=config.min_outlier_score,
        top_n=config.top_n,
    )

    report = OutlierReport(
        niche_name=config.niche_name,
        generated_at=ref_now.isoformat(),
        mock_api=mock_api,
        quota=quota.summary(),
        channel_baselines=baselines,
        outliers=outliers,
    )

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    slug = "".join(c if c.isalnum() else "_" for c in config.niche_name.lower()).strip("_")
    date_str = ref_now.strftime("%Y-%m-%d")

    json_path = out_root / f"outliers_{slug}_{date_str}.json"
    md_path = out_root / f"outliers_{slug}_{date_str}.md"

    json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_outlier_markdown(report), encoding="utf-8")
    return report, json_path, md_path
