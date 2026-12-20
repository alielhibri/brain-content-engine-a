# Brain Content Division — Engine A (Stage A+B) & Goal 2

**Paid Commercial Auto-Clipper, Variant Generator, Official API Scheduled Publisher & YouTube Shorts Outlier Research Engine**, engineered for low-core Ubuntu Server hardware (Intel i7-7600U, 2 cores / 4 threads, 16 GB RAM, Intel HD 620, no discrete GPU).

## Architecture

Engine A uses a lightweight **Python 3.11+ + FFmpeg + Pillow + `.ass` + SQLite (WAL)** stack behind clean pluggable interfaces so future renderers (`HyperFramesRenderer`, `ThreeJSRenderer`) and Brain's centralized LLM/TTS provider layer drop in without rewriting the core pipeline:

```text
src/
├── config.py                     # CampaignConfig, ResourceConfig, N x M variant strategy loader
├── models.py                     # Shared Pydantic models (Transcript, IdeationPlan, QAResult, RunManifest)
├── providers/
│   ├── base.py                   # Pluggable LLMProvider ABC
│   ├── deepseek.py               # DeepSeek API provider (DEEPSEEK_API_KEY, exact token & cache-hit USD ledger)
│   └── mock.py                   # Deterministic offline MockLLMProvider ($0)
├── renderers/
│   ├── base.py                   # Pluggable Renderer ABC (RenderJob / RenderResult)
│   └── ffmpeg_renderer.py        # FFmpeg + Pillow hook banners + .ass word-pop + VAAPI/libx264 fallback
├── publish/
│   ├── base.py                   # Pluggable Publisher ABC, SHA-256 helper, local env/file secret loader
│   ├── ledger.py                 # SQLite WAL ledger (data/content.db) + manifest.json published gate updater
│   ├── youtube.py                # Official YouTube Data API v3 resumable upload + publishAt scheduling
│   ├── meta.py                   # Official Meta Graph API Instagram Reels (+ Trial Reels handoff) & FB Reels
│   ├── tiktok.py                 # Official TikTok Content Posting API v2 (direct + inbox modes)
│   └── service.py                # Approval (--dry-run vs --approve), QA, disclosure, & duplicate-upload gates
├── research/
│   ├── youtube_outliers.py       # Official YouTube Data API v3 Shorts outlier tracker + quota cap
│   └── reel_inbox.py             # Reel Inbox JSON/Markdown importer (UNTRUSTED_EXTERNAL_DATA sanitizer)
├── ingest.py                     # Step 1: local .mp4 or yt-dlp URL; captions first ($0), faster-whisper CPU int8 fallback
├── ideate.py                     # Step 2: N clips x M 3-second hook variants with strict schema validation
├── subtitles.py                  # Step 3A: 2-3 word .ass word-pop captions with active-word highlight & safe margins
├── qa.py                         # Step 4: Deterministic ffprobe/FFmpeg QA gate (1080x1920, codecs, audio, blank/decode)
├── manifest.py                   # Step 5: output/<run_id>/manifest.json, cost ledger, 6 commercial validation gates
├── pipeline.py                   # End-to-end orchestrator (default local_cpu_slots=1, nice -n 19)
└── cli.py                        # CLI entrypoint: python -m src.cli <run|publish|research> ...
```

## Ubuntu 24.04 Installation (`brain-server`)

```bash
# 1. System packages (FFmpeg, readable bold fonts, Python venv, optional Intel QuickSync VAAPI)
sudo apt-get update
sudo apt-get install -y \
  python3 python3-venv python3-pip \
  ffmpeg fonts-dejavu-core fonts-liberation \
  intel-media-va-driver vainfo

# 2. Clone repository
git clone https://github.com/alielhibri/brain-content-engine-a.git
cd brain-content-engine-a

# 3. Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"

# 4. (Optional) Verify Intel QuickSync VAAPI availability on Intel HD 620
vainfo --display drm --device /dev/dri/renderD128
```

## Quick Start — Engine A (Auto-Clipper & Variant Generator)

### Offline test run (`--mock-llm`, \$0 API cost)

```bash
python -m src.cli run \
  --input /path/to/source.mp4 \
  --campaign campaigns/streamer_split_2x5.json \
  --mock-llm
```

### Live DeepSeek run with arbitrary `N x M` overrides

```bash
export DEEPSEEK_API_KEY="sk-..."

# 5 clips x 2 variants = 10 videos
python -m src.cli run \
  --input "https://www.youtube.com/watch?v=EXAMPLE" \
  --campaign campaigns/podcast_center_5x2.json \
  --clips 5 --variants 2

# 10 clips x 1 variant = 10 videos, attempting Intel QuickSync VAAPI (falls back to libx264 veryfast)
python -m src.cli run \
  --input /path/to/source.mp4 \
  --campaign campaigns/streamer_split_2x5.json \
  --clips 10 --variants 1 --vaapi

# Dry run (ingestion + ideation + .ass subtitles + manifest only, no video encode)
python -m src.cli run \
  --input /path/to/source.mp4 \
  --campaign campaigns/streamer_split_2x5.json \
  --mock-llm --dry-run
```

---

## Goal 2 — Official API Credentials Setup (Zero Secrets in Git)

All API keys and OAuth tokens are loaded strictly from environment variables or a gitignored local JSON file (default `.secrets/credentials.json`, or set `BRAIN_CREDENTIALS_FILE=/path/to/credentials.json`). Never commit `.secrets/`, `credentials/`, `data/`, or `*.token.json`.

### 1. YouTube Data API v3 (Shorts Publishing + Outlier Research)
1. In **Google Cloud Console**, enable **YouTube Data API v3**.
2. **For Outlier Research (`research outliers`):** Create an API key and export `YOUTUBE_API_KEY`.
   - Daily quota cap defaults to `5,000` units (safely under the `10,000` free units/day ceiling). Engine A avoids `search.list` (100 units) and uses `channels.list` + `playlistItems.list` + batched `videos.list` (~3 units/channel).
3. **For Scheduled Shorts Upload (`publish --platform youtube`):** Create an OAuth 2.0 Client ID with `https://www.googleapis.com/auth/youtube.upload` scope and export:
   ```bash
   export YOUTUBE_OAUTH_ACCESS_TOKEN="ya29...."
   export YOUTUBE_CHANNEL_ID="UC..."
   # Set to "true" ONLY after completing Google's YouTube API Services audit;
   # unverified Google projects created after July 28, 2020 are locked to privacyStatus="private".
   export YOUTUBE_API_VERIFIED_PROJECT="false"
   ```

### 2. Meta Graph API (Instagram Reels + Trial Reels + Facebook Reels)
1. In **Meta for Developers**, create a Business App with **Instagram Graph API** (`instagram_basic`, `instagram_content_publish`) and/or **Facebook Pages** (`pages_show_list`, `pages_manage_posts`, `publish_video`) permissions.
2. Export:
   ```bash
   export META_ACCESS_TOKEN="EAAG..."
   export INSTAGRAM_BUSINESS_ACCOUNT_ID="178414..."
   export FACEBOOK_PAGE_ID="102938..."
   # Required for Instagram Reels container creation (public HTTPS URL serving rendered clips):
   export META_MEDIA_BASE_URL="https://cdn.yourdomain.com/clips"
   ```
3. **Instagram Trial Reels (`--trial-reel`):** Passes `trial_params` to `/{ig_user_id}/media`. If Meta rejects `trial_params` due to account eligibility or permissions, Engine A cleanly writes a manual **Trial Reels Handoff Packet** (`.json` + `.md` checklist under `<run_dir>/handoff/`) without crashing the batch.

### 3. TikTok Content Posting API v2
1. In **TikTok for Developers**, add **Content Posting API** (`video.publish` for Direct Post on audited apps, or `video.upload` for Drafts/Inbox).
2. Export:
   ```bash
   export TIKTOK_ACCESS_TOKEN="act...."
   export TIKTOK_OPEN_ID="open_id_..."
   ```
3. Use `--post-mode inbox` while TikTok app audit is pending, or `--post-mode direct` once audited.

---

## Goal 2 — CLI Examples

### Scheduled Publishing (`publish`)

> **Safety Gate:** `publish` ALWAYS defaults to `--dry-run`. Live API calls require explicit `--approve`, passing `src/qa.py` checks, verified campaign disclosures/hashtags, and passing the SQLite (`data/content.db`, WAL mode) SHA-256 duplicate-upload guard. On confirmed live success, `commercial_validation_gates.published` is automatically updated to `true` in `manifest.json`.

```bash
# 1. Dry-run validation (default — zero live API calls)
python -m src.cli publish \
  --manifest output/<run_id>/manifest.json \
  --platform youtube \
  --schedule-at 2026-12-25T15:00:00Z

# 2. Approved live YouTube Shorts scheduled upload (privacyStatus=private + publishAt)
python -m src.cli publish \
  --manifest output/<run_id>/manifest.json \
  --platform youtube \
  --schedule-at 2026-12-25T15:00:00Z \
  --approve

# 3. Approved Instagram Trial Reels (auto-falls back to manual handoff packet if ineligible)
python -m src.cli publish \
  --manifest output/<run_id>/manifest.json \
  --platform instagram \
  --media-base-url https://cdn.yourdomain.com/clips \
  --trial-reel \
  --approve

# 4. Approved TikTok Drafts/Inbox upload (or --post-mode direct for audited apps)
python -m src.cli publish \
  --manifest output/<run_id>/manifest.json \
  --platform tiktok \
  --post-mode inbox \
  --approve
```

### YouTube Shorts Outlier Research & Reel Inbox Importer (`research`)

```bash
# Offline test run with synthetic multi-channel Shorts data ($0, no API key needed)
python -m src.cli research outliers \
  --config research_configs/ai_creator_tools.json \
  --mock-api

# Live YouTube Data API v3 outlier run (writes JSON + Markdown to output/research/)
export YOUTUBE_API_KEY="AIza..."
python -m src.cli research outliers \
  --config research_configs/ai_creator_tools.json

# Import locally exported Reel Inbox JSON or Markdown (sanitized & tagged UNTRUSTED_EXTERNAL_DATA)
python -m src.cli research import-reels \
  --input /path/to/reel_inbox_export.json
```

---

## Sample Campaign Config (`campaigns/streamer_split_2x5.json`)

```json
{
  "campaign_name": "brain_streamer_launch_2x5",
  "platform": "tiktok",
  "min_clip_duration_sec": 25.0,
  "max_clip_duration_sec": 55.0,
  "framing_mode": "streamer_split",
  "facecam_box": {
    "x": 0.72,
    "y": 0.04,
    "width": 0.25,
    "height": 0.30
  },
  "streamer_top_ratio": 0.42,
  "num_clips": 2,
  "variants_per_clip": 5,
  "required_hashtags": ["#ad", "#braincontent"],
  "required_disclosures": ["Sponsored by Brain Content Division."],
  "sfx_dir": "assets/sfx",
  "hook_duration_sec": 3.0,
  "resources": {
    "local_cpu_slots": 1,
    "use_nice": true,
    "nice_level": 19,
    "prefer_vaapi": false,
    "vaapi_device": "/dev/dri/renderD128",
    "x264_preset": "veryfast",
    "x264_crf": 23,
    "whisper_model": "base",
    "whisper_compute_type": "int8"
  }
}
```

## Verified Test Results & Measured Render Times

Executed with `python3 -m pytest -v` on Ubuntu 24.04 (CPU-only `libx264 -preset veryfast`, `nice -n 19`, `local_cpu_slots=1`, 2 encoder threads):

- **Full Test Suite:** **`33 passed in 267.11s (0:04:27)`** (100% pass, zero regressions)
  - Engine A Config, `2x5`/`5x2`/`10x1`/`3x4` variant generation, DeepSeek cache-hit USD cost math, pluggable `LLMProvider` & `Renderer` drop-in: **9 passed**
  - Engine A Deterministic QA failure detection (empty, wrong resolution, out-of-bounds duration, silent audio, blank frames, valid clip pass): **4 passed**
  - Engine A `.ass` word-pop timing/highlighting & manifest cost ledger + 6 commercial gates: **4 passed**
  - Engine A Full 120s synthetic video end-to-end `2x3` batch (`streamer_split` + Pillow hook banners + opening SFX + ducked BGM + `.ass` captions + QA): **1 passed (6/6 videos passed QA)**
  - Goal 2 Official Publishing Adapters (YouTube `publishAt` + retry + unverified warning, Meta IG Reels poll/publish + Trial Reels handoff fallback + FB Reels scheduled, TikTok `direct` & `inbox`, SQLite WAL ledger, QA/disclosure/approval/duplicate gates, manifest `published` gate update, CLI default `--dry-run`): **8 passed**
  - Goal 2 Outlier Research & Reel Inbox Importer (small-channel 10x beats large-channel 0.5x, age-adjustment math, quota cap enforcement, mocked YouTube API filtering + JSON/MD output, CLI `--mock-api`, Reel Inbox untrusted-input sanitization + SQLite dedup/persistence): **7 passed**

### Measured End-to-End `2x3` Batch Render Telemetry

| Video ID | Clip Duration | Hook Style | Encoder | Render Time | Output Size | QA Status |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `clip01_v01` | 35.5s | Curiosity | `libx264` | 28.54s | 13,411 KB | PASS |
| `clip01_v02` | 35.5s | Controversial | `libx264` | 28.46s | 13,473 KB | PASS |
| `clip01_v03` | 35.5s | Bold Claim | `libx264` | 30.40s | 13,404 KB | PASS |
| `clip02_v01` | 35.5s | Curiosity | `libx264` | 29.73s | 13,413 KB | PASS |
| `clip02_v02` | 35.5s | Controversial | `libx264` | 28.73s | 13,480 KB | PASS |
| `clip02_v03` | 35.5s | Bold Claim | `libx264` | 28.38s | 13,414 KB | PASS |

- **Total Render Time (6 videos):** `174.23s` (**avg `29.04s / video`**, ~0.82x realtime)
- **Mock LLM Token Usage:** `in=1405 | out=961 | cached=0 | total=2366` (`$0.000000` actual spend)
- **Commercial Validation Gates Initial State:** `finished=True`, `published=False` (auto-flips to `True` upon approved live publish), `accepted=False`, `paid=False`, `profitable_batch=False`, `repeated_profitable=False`
