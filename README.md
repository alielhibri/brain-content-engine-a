# Brain Content Division — Engines A, B & C + Official Publishing & Outlier Research

Full commercial short-form production & publishing suite engineered for low-core Ubuntu Server hardware (Intel i7-7600U, 2 cores / 4 threads, 16 GB RAM, Intel HD 620, no discrete GPU):

- **Engine A:** Paid Commercial Auto-Clipper & `N x M` Variant Generator (`run`)
- **Goal 2:** Official API Scheduled Posting Adapters (`publish`) & YouTube Shorts Outlier Research Engine (`research`)
- **Goal 3:** Commercial-Safe TTS Layer (`src/tts/`), **Engine B** Faceless Script-to-Short Factory (`generate-short`), and **Engine C** Zero-Cost 2D Python Physics Challenge Generator (`generate-physics`)
- **Goal 4:** Lightweight Tailscale Web Review Gallery, Approval Queue & Cost/Gate Dashboard (`serve`, FastAPI + Uvicorn + server-rendered HTML/CSS/vanilla JS, zero Node.js required)

## Architecture

```text
src/
├── config.py                     # CampaignConfig, ResourceConfig, N x M variant strategy loader
├── models.py                     # Shared Pydantic models (Transcript, IdeationPlan, QAResult, CostLedger, RunManifest)
├── providers/
│   ├── base.py                   # Pluggable LLMProvider ABC
│   ├── deepseek.py               # DeepSeek API provider (DEEPSEEK_API_KEY, exact token & cache-hit USD ledger)
│   └── mock.py                   # Deterministic offline MockLLMProvider ($0)
├── tts/
│   ├── base.py                   # Pluggable commercial-safe TTSProvider ABC (audio, timestamps, chars, USD)
│   ├── piper.py                  # Local CPU Piper TTS wrapper (commercial-safe, $0/video, nice -n 19)
│   ├── gcp_tts.py                # Official Google Cloud TTS REST adapter (Neural2/Chirp, header auth, redact_secrets)
│   └── mock.py                   # Offline FFmpeg speech-like MockTTSProvider ($0)
├── renderers/
│   ├── base.py                   # Pluggable Renderer ABC (RenderJob / RenderResult)
│   └── ffmpeg_renderer.py        # FFmpeg + Pillow hook banners + .ass word-pop + VAAPI/libx264 fallback
├── engines/
│   ├── script_to_short.py        # Engine B: 2-pass Writer+Critic, swappable templates, Pillow cards, TTS, QA, manifest
│   └── physics_2d.py             # Engine C: Zero-cost headless pymunk+pygame 2D physics ($0 AI tokens)
├── publish/
│   ├── base.py                   # Pluggable Publisher ABC, SHA-256 helper, redact_secrets, local secret loader
│   ├── ledger.py                 # SQLite WAL ledger (data/content.db): publications, reviews, revenue & gate updater
│   ├── youtube.py                # Official YouTube Data API v3 chunked resumable upload + publishAt scheduling
│   ├── meta.py                   # Official Meta Graph API Instagram Reels (+ Trial Reels handoff) & FB Reels
│   ├── tiktok.py                 # Official TikTok Content Posting API v2 (direct + inbox modes)
│   └── service.py                # Approval (--dry-run vs --approve), QA, disclosure, & duplicate-upload gates
├── research/
│   ├── youtube_outliers.py       # Official YouTube Data API v3 Shorts outlier tracker + persisted daily quota cap
│   └── reel_inbox.py             # Reel Inbox JSON/Markdown importer (UNTRUSTED_EXTERNAL_DATA sanitizer)
├── analysis/
│   ├── models.py                 # Pydantic v2 schemas for manifest, vision, audio, rulebook & visual inspection
│   ├── collector.py              # YouTube Shorts Popular+Recent collector (official chip continuation) + local dir
│   ├── vision.py                 # 100% native-frame in-memory cuts, LK+Farneback motion, Haar faces, HUD, captions, color
│   ├── audio_script.py           # FFmpeg LUFS/true-peak/silence + PCM faster-whisper CPU int8 + VTT-only fallback
│   ├── engine_a_baseline.py      # Clipping-specific Engine A defaults & numeric upgrade target spec
│   ├── rulebook.py               # Cohort comparator (Popular vs Recent), style_rulebook.json, REPORT.md, CONTEXT.md
│   └── runner.py                 # End-to-end orchestrator, per-video caching & compact contact sheet export
├── web/
│   ├── app.py                    # FastAPI control room, BRAIN_UI_TOKEN auth, path guards, HTTP Range 206 streaming
│   ├── templates/                # Editorial charcoal/ink Jinja2 views (overview, run_detail, research, ledger, login)
│   └── static/                   # Mobile-first (390x844) CSS & vanilla JS (styles.css, app.js)
├── ingest.py / ideate.py / subtitles.py / qa.py / manifest.py / pipeline.py
└── cli.py                        # CLI entrypoint: python -m src.cli <run|generate-short|generate-physics|publish|research|serve|critique|analyze-channel>

templates/                        # Engine B swappable niche templates
├── tech_ai.json                  # Dark UI callout cards, comparison bullets, affiliate disclosure
├── faceless_lifestyle.json       # Editorial product cards, aesthetic typography, ad disclosure
└── roblox_brainrot.json          # Sticker pop cards, high-energy SFX cues, punchy captions

deploy/
└── brain-content-ui.service      # Minimal systemd unit for Tailscale Web Review Gallery (user: ali)
.env.example                      # Clean environment variable template (copy to gitignored .env)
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
pip install -e .             # Runtime install (or `pip install -e ".[dev]"` for pytest)

# 4. Configure environment secrets (.env is gitignored; never commit real tokens)
cp .env.example .env
chmod 600 .env
# Edit .env and set BRAIN_UI_TOKEN (e.g. `python3 -c "import secrets; print(secrets.token_urlsafe(32))"`)

# 5. (Optional) Install systemd service for the Tailscale Control Room (update --host if Tailscale IP changes)
sudo cp deploy/brain-content-ui.service /etc/systemd/system/brain-content-ui.service
sudo systemctl daemon-reload
sudo systemctl enable --now brain-content-ui.service
sudo systemctl status brain-content-ui.service

# 6. (Optional) Verify Intel QuickSync VAAPI availability on Intel HD 620
vainfo --display drm --device /dev/dri/renderD128
```

---

## Engine A — Auto-Clipper & Variant Generator (`run`)

```bash
# Offline test run (--mock-llm, $0 API cost)
python -m src.cli run \
  --input /path/to/source.mp4 \
  --campaign campaigns/streamer_split_2x5.json \
  --mock-llm

# Live DeepSeek run with arbitrary N x M overrides (e.g. 5x2 or 10x1)
export DEEPSEEK_API_KEY="sk-..."
python -m src.cli run \
  --input "https://www.youtube.com/watch?v=EXAMPLE" \
  --campaign campaigns/podcast_center_5x2.json \
  --clips 5 --variants 2
```

---

## Goal 3 — Commercial-Safe TTS Setup & Engines B + C

### Commercial-Safe TTS Providers (No `edge-tts` Default)
1. **Local CPU Piper TTS (default for `generate-short`, commercial-safe, \$0/video):**
   ```bash
   pip install piper-tts
   # Download a commercial-safe ONNX voice model (e.g. en_US-lessac-medium.onnx + .onnx.json)
   export PIPER_VOICE_MODEL="/path/to/en_US-lessac-medium.onnx"
   ```
2. **Official Google Cloud Text-to-Speech (Neural2 / Chirp voices):**
   - Enable **Cloud Text-to-Speech API** in Google Cloud Console.
   - Authenticate via header-only credentials (never query-string keys; errors scrubbed via `redact_secrets`):
   ```bash
   # Option A: OAuth 2.0 Bearer token
   export GOOGLE_CLOUD_TTS_ACCESS_TOKEN="ya29...."
   # Option B: API key sent via X-Goog-Api-Key header
   export GOOGLE_CLOUD_TTS_API_KEY="AIza..."
   ```
   - Pass `--tts-provider gcp --gcp-voice en-US-Neural2-J` (or `en-US-Chirp3-HD-Charon`). Exact character count and estimated USD cost are logged to `manifest.json`.
3. **Offline Mock TTS (`--mock-tts`):** Synthesizes speech-like modulated WAV audio via FFmpeg + deterministic word timestamps (\$0, no network).

### Engine B — Faceless Script-to-Short Factory (`generate-short`)

Runs a 2-pass **Writer + Critic** script loop (rewriting once if Critic hook score < 8), synthesizes commercial-safe TTS, generates `.ass` word-pop captions + Pillow `[VISUAL_CARD]` overlays + opening hook banners/SFX, validates every `.mp4` via `src/qa.py`, and writes a publish-ready `manifest.json`.

```bash
# Offline test run (1 script x 2 variants, tech_ai template)
python -m src.cli generate-short \
  --template templates/tech_ai.json \
  --topic "How Local AI Cuts Video Costs to Zero" \
  --broll /path/to/broll_dir_or_mp4 \
  --scripts 1 --variants 2 \
  --mock-llm --mock-tts

# Live run with DeepSeek + local Piper TTS (5 scripts x 2 variants, faceless_lifestyle template)
export DEEPSEEK_API_KEY="sk-..."
export PIPER_VOICE_MODEL="/path/to/en_US-lessac-medium.onnx"
python -m src.cli generate-short \
  --template templates/faceless_lifestyle.json \
  --topic "5 Minimalist Desk Upgrades Under $30" \
  --broll /path/to/aesthetic_broll/ \
  --scripts 5 --variants 2
```

### Engine C — Zero-Cost 2D Python Physics Challenge Generator (`generate-physics`)

Headless (`SDL_VIDEODRIVER=dummy`), deterministic (`--seed`), procedural `pymunk` + `pygame` + NumPy bounce audio + FFmpeg 1080x1920 30fps `.mp4`, costing **\$0.00 in AI tokens per video**. Automatically verified by `src/qa.py` and packaged into `manifest.json` for `src/publish/`.

```bash
# Format 1: Shrinking Rotating Ring Escape
python -m src.cli generate-physics \
  --format shrinking_ring_escape \
  --seed 42 \
  --duration 30 \
  --hook-text "Can the ball escape in 30 seconds?"

# Format 2: Marble Survival Race
python -m src.cli generate-physics \
  --format marble_survival_race \
  --seed 108 \
  --duration 30 \
  --hook-text "Which marble survives the obstacle race?"
```

---

## Goal 2 — Official API Publishing & Outlier Research

All API keys and OAuth tokens are loaded strictly from environment variables or a gitignored local JSON file (`.secrets/credentials.json` or `BRAIN_CREDENTIALS_FILE`).

- **YouTube Data API v3:** `YOUTUBE_API_KEY` (research, 5,000-unit daily cap), `YOUTUBE_OAUTH_ACCESS_TOKEN`, `YOUTUBE_CHANNEL_ID`, `YOUTUBE_API_VERIFIED_PROJECT=false|true`.
- **Meta Graph API:** `META_ACCESS_TOKEN`, `INSTAGRAM_BUSINESS_ACCOUNT_ID`, `FACEBOOK_PAGE_ID`, `META_MEDIA_BASE_URL` (Instagram Trial Reels `--trial-reel` falls back cleanly to a manual handoff packet if ineligible).
- **TikTok Content Posting API v2:** `TIKTOK_ACCESS_TOKEN`, `TIKTOK_OPEN_ID` (`--post-mode direct` or `--post-mode inbox`).

```bash
# Scheduled publishing (defaults to --dry-run; live API calls require --approve + QA pass + disclosures)
python -m src.cli publish \
  --manifest output/<run_id>/manifest.json \
  --platform youtube \
  --schedule-at 2026-12-25T15:00:00Z \
  --approve

# YouTube Shorts account-normalized outlier tracker (--mock-api for $0 offline run)
python -m src.cli research outliers \
  --config research_configs/ai_creator_tools.json \
  --mock-api

# Reel Inbox untrusted reference importer (sanitizes & tags UNTRUSTED_EXTERNAL_DATA in SQLite)
python -m src.cli research import-reels \
  --input /path/to/reel_inbox_export.json
```

---

## Goal 4 — Tailscale Web Review Gallery & Control Room (`serve`)

Lightweight, mobile-first (`390x844` + desktop) FastAPI + Uvicorn control room for reviewing 9:16 renders from your phone over Tailscale, recording Approve/Reject feedback in SQLite (`data/content.db`), updating manual commercial gates (`accepted`, `paid`, `profitable_batch`, `repeated_profitable`) + EUR/USD revenue, and triggering Dry-Run or human-approved Live Scheduling.

```bash
# 1. Localhost only (default safe bind)
python -m src.cli serve \
  --output-dir output \
  --db-path data/content.db \
  --host 127.0.0.1 \
  --port 8787

# 2. Private Tailscale access on brain-server (open http://100.73.120.42:8787 on phone/laptop)
export BRAIN_UI_TOKEN="replace-with-long-random-token"
python -m src.cli serve \
  --output-dir output \
  --db-path data/content.db \
  --host 100.73.120.42 \
  --port 8787
```

- **Security:** Defaults to `127.0.0.1` (warns on `0.0.0.0` or non-loopback without `BRAIN_UI_TOKEN`), constant-time `BRAIN_UI_TOKEN` Bearer/opaque HMAC-derived `HttpOnly; SameSite=Strict` cookie auth, CSRF token + same-origin enforcement on state-changing requests, strict path-traversal and symlink rejection on `/runs/{run_id}` and `/runs/{run_id}/media/{filename}`, HTTP `Range` (`206 Partial Content`) scrubbing for mobile Safari/Chrome, strict Jinja2 autoescaping + CSP headers on untrusted Reel Inbox text, and live publish blocked unless QA passed + human approved + explicit confirmation checkbox.

---

## Reusable Quantitative Video Style Analysis (`analyze-channel`)

Format-agnostic native-frame video analysis engine (`src/analysis/`) for reverse-engineering reference YouTube Shorts channels (`@clippingmaniaa/shorts`, future `@RicksClips3000`, `@Satisfying_Shape5/shorts`) or offline local `.mp4` directories without dumping raw frames to disk.

```bash
# Analyze a YouTube Shorts channel (15 most popular + 5 most recent, polite sleep interval)
python -m src.cli analyze-channel \
  --url "https://www.youtube.com/@clippingmaniaa/shorts" \
  --slug clippingmaniaa \
  --popular 15 --recent 5

# Analyze an offline local directory of .mp4 files (optional sidecar dataset_manifest.json + .vtt)
python -m src.cli analyze-channel \
  --local-dir /path/to/videos \
  --slug my_format \
  --format-profile generic
```

- **Outputs committed under `analysis/<slug>/`:** `style_rulebook.json`, `REPORT.md`, `CONTEXT.md` (`<= 150` lines), and compact sample PNG contact sheets (`contact_sheets/`).
- **Raw media stays gitignored:** downloaded `.mp4` files, `.vtt` captions, poster frames, per-video metrics cache, and full-res inspection PNGs live in `reference_datasets/<slug>/`.
- **No anti-bot bypassing:** if `googlevideo.com` blocks a cloud VM IP with HTTP 403 or a bot-check/sign-in gate, MP4 downloads stop cleanly and the command collects public metadata, original `.vtt` transcripts, and poster frames honestly with `access_limited: true`. Run the same command locally on a residential IP to complete full pixel/waveform analysis.

---

## Verified Test Results & Measured Render Times

Executed with `pytest -q` on Ubuntu 24.04 (CPU-only `libx264 -preset veryfast`, `nice -n 19`, `local_cpu_slots=1`):

- **Full Test Suite:** **`122 passed`** (100% pass, zero failures across existing 113 tests + 9 ground-truth and regression `src/analysis/` tests)
  - Existing Engines A/B/C, TTS, Publish, Research, Critic, Audit Fixes & Web UI: **113 passed**
  - Reusable Channel Style Analyzer (`tests/test_channel_analyzer.py`): **9 passed** (synthetic ground-truth cuts, 20 px/s smooth pan, 1.15x gradual zoom, static control, face trajectory + Haar cascade loading, `top_right` HUD flicker, caption vertical band, -16 LUFS + exact 1.5s silence gap, view-count parser & Popular/Recent dedup, degraded metadata/VTT zero-pollution, visual cross-verification regressions, profile isolation & opening pattern tags, and offline CLI E2E)

### Measured End-to-End CPU Render Times (1080x1920 30fps H.264/AAC)

| Engine / Format | Clip Duration | Render Time | Output Size | AI Token Cost | QA Gate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Engine A** (`streamer_split`, `2x3` batch avg) | 35.5s | **29.04s / video** | ~13.4 MB | \$0.00 (mock) | 6/6 PASS |
| **Engine B** (`tech_ai` script-to-short, `1x2` avg) | 40.5s | **38.68s / video** | ~10.5 MB | \$0.00 (mock) | 2/2 PASS |
| **Engine C** (`shrinking_ring_escape`, seed 42) | 8.0s | **7.61s** (~0.95x RT) | 730 KB | **\$0.00** | 1/1 PASS |
| **Engine C** (`marble_survival_race`, seed 42) | 8.0s | **8.15s** (~1.02x RT) | 1,115 KB | **\$0.00** | 1/1 PASS |
