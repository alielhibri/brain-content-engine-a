# Brain Content Division — Engine A (Stage A+B)

**Paid Commercial Auto-Clipper & Variant Generator** engineered for low-core Ubuntu Server hardware (Intel i7-7600U, 2 cores / 4 threads, 16 GB RAM, Intel HD 620, no discrete GPU).

## Architecture

Engine A uses a lightweight **Python 3.11+ + FFmpeg + Pillow + `.ass`** stack behind clean pluggable interfaces so future renderers (`HyperFramesRenderer`, `ThreeJSRenderer`) and Brain's centralized LLM/TTS provider layer drop in without rewriting the core pipeline:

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
├── ingest.py                     # Step 1: local .mp4 or yt-dlp URL; captions first ($0), faster-whisper CPU int8 fallback
├── ideate.py                     # Step 2: N clips x M 3-second hook variants with strict schema validation
├── subtitles.py                  # Step 3A: 2-3 word .ass word-pop captions with active-word highlight & safe margins
├── qa.py                         # Step 4: Deterministic ffprobe/FFmpeg QA gate (1080x1920, codecs, audio, blank/decode)
├── manifest.py                   # Step 5: output/<run_id>/manifest.json, cost ledger, 6 commercial validation gates
├── pipeline.py                   # End-to-end orchestrator (default local_cpu_slots=1, nice -n 19)
└── cli.py                        # CLI entrypoint: python -m src.cli run ...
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

## Quick Start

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

Executed with `python3 -m pytest -v -s` on Ubuntu 24.04 (CPU-only `libx264 -preset veryfast`, `nice -n 19`, `local_cpu_slots=1`, 2 encoder threads):

- **Test Suite:** `18 passed in 243.37s (0:04:03)`
  - Config & schema validation, CLI overrides, `2x5` / `5x2` / `10x1` / `3x4` variant generation, DeepSeek cache-hit USD cost math, pluggable `LLMProvider` & `Renderer` drop-in tests: **9 passed**
  - Deterministic QA failure detection (empty file, wrong resolution, out-of-bounds duration, silent audio, blank frames, valid clip pass): **4 passed**
  - `.ass` word-pop timing/highlighting & manifest cost ledger + 6 commercial validation gates: **4 passed**
  - Full 120s synthetic video end-to-end `2x3` batch (`streamer_split` + Pillow hook banners + opening SFX + ducked BGM + `.ass` captions + deterministic QA): **1 passed (6/6 videos passed QA)**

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
- **Commercial Validation Gates Initial State:** `finished=True`, `published=False`, `accepted=False`, `paid=False`, `profitable_batch=False`, `repeated_profitable=False`
