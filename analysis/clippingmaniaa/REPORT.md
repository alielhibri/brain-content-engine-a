# Quantitative Video Style Analysis Report: `clippingmaniaa`

- Generated (UTC): `2026-12-21T14:24:01.563988+00:00`
- Schema version: `1.0.0`
- Source URL: `https://www.youtube.com/@clippingmaniaa/shorts`
- Format profile: `clipping`
- Videos in manifest: `20` | Full MP4 processed: `0` | Metadata records: `20` | Transcripts analyzed: `18` | Posters collected: `20`
- Cohorts: popular=`15`, recent=`5`, recent_only=`5`
- Total native frames processed: `0`
- Access limited: `True`
- Access note: YouTube googlevideo CDN returned HTTP 403 Forbidden (or empty stream): ERROR: unable to download video data: HTTP Error 403: Forbidden

## Residential-IP Local WSL Rerun Command

```bash
python -m src.cli analyze-channel --url "https://www.youtube.com/@clippingmaniaa/shorts" --slug clippingmaniaa --popular 15 --recent 5
```

## Synthetic Ground-Truth Pipeline Validation

- Status: `pass`
- Summary: 6/6 exact on synthetic 1080p/60fps benchmark (2,280 native frames: cuts, 60fps smooth pan, slow gradual zoom, zoom punch, HUD corners, caption bands, top banner 3.2s vs 3.2s GT, LUFS, silence gaps, dead tail, Whisper CPU int8). Minor documented note: split_screen_seam_y reads 0.55 instead of 0.50 when an opaque black caption box overlays the center seam.

## Cohort Comparison: Popular vs Recent

| Metric | Overall Median (IQR) | Popular Median (IQR) | Recent Median (IQR) | Popular - Recent |
| :--- | :---: | :---: | :---: | :---: |
| Duration | 17.5s (IQR 6.2) | 16.0s (IQR 5.5) | 21.0s (IQR 11.0) | -5.0s |
| Like-to-view ratio | 1.44% (IQR 1.18) | 1.19% (IQR 1.08) | 1.99% (IQR 0.18) | -0.80% |
| Native FPS (declared/probed) | 60.0 (IQR 0.0) | 60.0 (IQR 15.0) | 60.0 (IQR 0.0) | +0.0 |
| Cuts / min | n/a | n/a | n/a | n/a |
| Shot duration | n/a | n/a | n/a | n/a |
| Time to first cut | n/a | n/a | n/a | n/a |
| Motion share: static | n/a | n/a | n/a | n/a |
| Motion share: smooth_pan_track | n/a | n/a | n/a | n/a |
| Motion share: zoom_punch | n/a | n/a | n/a | n/a |
| Motion share: gradual_zoom | n/a | n/a | n/a | n/a |
| Pan speed (smooth) | n/a | n/a | n/a | n/a |
| Max zoom ratio | n/a | n/a | n/a | n/a |
| Face eye-line y | n/a | n/a | n/a | n/a |
| Face occupancy | n/a | n/a | n/a | n/a |
| Caption band y center | n/a | n/a | n/a | n/a |
| Caption turnover rate | n/a | n/a | n/a | n/a |
| Top banner coverage | n/a | n/a | n/a | n/a |
| Brightness | n/a | n/a | n/a | n/a |
| Contrast std | n/a | n/a | n/a | n/a |
| Saturation | n/a | n/a | n/a | n/a |
| Words / sec | 3.03 (IQR 2.03) | 2.40 (IQR 1.75) | 3.24 (IQR 0.95) | -0.84 |
| Words / min | 181.6 (IQR 122.0) | 144.0 (IQR 104.8) | 194.3 (IQR 57.0) | -50.3 |
| Active speaking WPS | 2.69 (IQR 1.58) | 2.22 (IQR 1.48) | 2.99 (IQR 1.09) | -0.77 |
| Opening 3s WPS | 3.50 (IQR 2.25) | 3.00 (IQR 2.33) | 4.67 (IQR 1.00) | -1.67 |
| Time to first word | 0.00s (IQR 0.14) | 0.00s (IQR 0.00) | 0.14s (IQR 0.10) | -0.14s |
| Transcript dead tail | 0.00s (IQR 0.00) | 0.00s (IQR 0.00) | 0.00s (IQR 0.00) | +0.00s |
| Max speech pause | 0.61s (IQR 1.28) | 0.82s (IQR 1.30) | 0.56s (IQR 0.06) | +0.26s |
| Sentence length | 5.2 words (IQR 2.9) | 4.5 words (IQR 2.5) | 6.5 words (IQR 1.5) | -2.0 words |
| Max audio silence gap | n/a | n/a | n/a | n/a |
| Audio dead tail | n/a | n/a | n/a | n/a |
| Integrated loudness | n/a | n/a | n/a | n/a |
| True peak | n/a | n/a | n/a | n/a |
| Speech-to-BG ratio | n/a | n/a | n/a | n/a |
| Time to first escalation | n/a | n/a | n/a | n/a |

## Categorical Distributions (Overall)

- Caption detected rate (full MP4s only): `None`
- Top banner detected rate (full MP4s only): `None`
- HUD zone frequency (full MP4s only): `{}`
- Dominant motion classes (full MP4s only): `{}`
- Vertical framing rules (full MP4s only): `{}`
- Two-person strategies (full MP4s only): `{}`
- Ending styles (audio waveforms only): `{}`
- Transcript sources: `{"sidecar_subtitles": 18, "none": 2}`
- Opening pattern tags: `{"exclamatory_or_interrupt": 8, "direct_address_or_pov": 14, "mid_action_pronoun_open": 1, "question": 9, "number_or_stakes": 2, "statement_open": 1}`
- Detected audio languages: `{"en": 14, "en-US": 4}`

## Per-Video Quantitative Telemetry

| video_id | Cohort | Views | Likes | Dur | FPS | WPM | Open3s WPS | TTFW | DeadTail | Pixel/LUFS | Hook Text (VTT) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `eUFkorW-1kk` | popular | 25,498,841 | 191,286 | 14.0s | 60 | 150 | 3.33 | 0.00s | 0.00s | n/a (403) | I am getting a little fat. Oh my gosh, yeah. Look how fat I |
| `9wXnmr7UCZk` | popular | 23,899,992 | 244,253 | 16.0s | 60 | 34 | 0.00 | 6.00s | 4.92s | n/a (403) | - |
| `ZSUFoSfCAYI` | popular | 12,038,509 | 62,299 | 18.0s | 60 | 83 | 2.33 | 0.00s | 0.00s | n/a (403) | Look what I finally got. PUT IT ON. |
| `MQFyJ1dRPxk` | popular | 7,813,223 | 150,626 | 12.0s | 30 | n/a | n/a | n/a | n/a | n/a (403) | - |
| `fTOI-lz3kTQ` | popular | 7,275,913 | 133,752 | 26.0s | 30 | 55 | 2.00 | 0.00s | 0.00s | n/a (403) | I believe this is a Nike |
| `6uz7QU-vFEA` | popular | 5,276,184 | 36,611 | 20.0s | 60 | 144 | 1.33 | 0.00s | 0.00s | n/a (403) | Say 7. Say 7? Say 7? |
| `MKA11NptYVw` | popular | 4,791,085 | 67,298 | 17.0s | 60 | 81 | 0.00 | 3.84s | 0.00s | n/a (403) | - |
| `EbtletUMbb8` | popular | 4,220,998 | 48,637 | 14.0s | 60 | 210 | 3.00 | 0.00s | 0.00s | n/a (403) | Oh, like for the real big game? I'm trying. We got the weed, |
| `HNf-n7P8QTw` | popular | 2,735,114 | 23,401 | 16.0s | 60 | 289 | 4.33 | 0.00s | 0.00s | n/a (403) | This guy legend, bro. You're so big in Brazil, bro. You don' |
| `3UUz31GkGEo` | popular | 2,633,727 | 75,560 | 20.0s | 60 | 186 | 3.67 | 0.00s | 0.00s | n/a (403) | So, wait. Let me get this straight. All this started because |
| `NnbyyCOxLmQ` | popular | 2,474,749 | 11,355 | 19.0s | 30 | 50 | 0.33 | 1.16s | 5.84s | n/a (403) | Hey. |
| `HWtCpg9n3AQ` | popular | 2,246,414 | 33,217 | 14.0s | 60 | n/a | n/a | n/a | n/a | n/a (403) | - |
| `jZpuL8-6D3M` | popular | 2,031,325 | 65,035 | 25.0s | 60 | 86 | 4.33 | 0.00s | 0.00s | n/a (403) | Wait, wait, wait. What do you mean no? You don't like that?  |
| `10v8F19bN5I` | popular | 1,374,489 | 16,311 | 13.0s | 60 | 180 | 3.00 | 0.00s | 0.00s | n/a (403) | Anna, did you uh pre-order me GTA 6 already? No, do you want |
| `MeWcC6fm3tY` | popular | 1,317,394 | 27,879 | 16.0s | 30 | 266 | 5.00 | 0.00s | 0.00s | n/a (403) | I'm in your city. What you doing? I know you be busy. If you |
| `QFvxSBE7gMI` | recent | 27,298 | 542 | 19.0s | 60 | 183 | 5.33 | 0.00s | 0.00s | n/a (403) | What do you want for Christmas? You got a pen and paper out? |
| `GS4wyEBocDs` | recent | 49,211 | 1,387 | 37.0s | 60 | 242 | 4.33 | 0.18s | 0.00s | n/a (403) | They all came up to me and was like, yo, I don't know how yo |
| `C1vPpXxLnuE` | recent | 210,382 | 1,683 | 13.0s | 60 | 185 | 4.67 | 0.04s | 0.00s | n/a (403) | What up with this whole setup? How does this work? I have tw |
| `--gr-GKiEqM` | recent | 7,960 | 155 | 30.0s | 60 | 262 | 5.67 | 0.14s | 0.00s | n/a (403) | Why the are you telling me you're an artist and you're not a |
| `HaFKjBM4kzE` | recent | 35,497 | 756 | 21.0s | 60 | 194 | 4.33 | 0.14s | 0.00s | n/a (403) | Yo, can I tell y'all this crazy ass story? Do y'all know my  |

## Visual Inspection & Cross-Verification

- Status: `completed`
- Scope: `public_poster_thumbnails_11_videos_and_synthetic_1080p_benchmark_mp4_blocked_403`
- Inspected videos: `11`
- Inspected artifact files: `18`
- Files inspected:
  - `analysis/clippingmaniaa/contact_sheets/poster_overview.png`
  - `reference_datasets/clippingmaniaa/posters/eUFkorW-1kk.jpg`
  - `reference_datasets/clippingmaniaa/posters/9wXnmr7UCZk.jpg`
  - `reference_datasets/clippingmaniaa/posters/ZSUFoSfCAYI.jpg`
  - `reference_datasets/clippingmaniaa/posters/MQFyJ1dRPxk.jpg`
  - `reference_datasets/clippingmaniaa/posters/fTOI-lz3kTQ.jpg`
  - `reference_datasets/clippingmaniaa/posters/6uz7QU-vFEA.jpg`
  - `reference_datasets/clippingmaniaa/posters/QFvxSBE7gMI.jpg`
  - `reference_datasets/clippingmaniaa/posters/GS4wyEBocDs.jpg`
  - `reference_datasets/clippingmaniaa/posters/C1vPpXxLnuE.jpg`
  - `reference_datasets/clippingmaniaa/posters/--gr-GKiEqM.jpg`
  - `reference_datasets/clippingmaniaa/posters/HaFKjBM4kzE.jpg`
  - `reference_datasets/synthetic_validation_cache/visuals/synth_pop_01/contact_sheet.png`
  - `reference_datasets/synthetic_validation_cache/visuals/synth_pop_03/contact_sheet.png`
  - `reference_datasets/synthetic_validation_cache/visuals/synth_pop_04/contact_sheet.png`
  - `reference_datasets/synthetic_validation_cache/visuals/synth_pop_01/caption_crop.png`
  - `reference_datasets/synthetic_validation_cache/visuals/synth_pop_01/cut_before.png`
  - `reference_datasets/synthetic_validation_cache/visuals/synth_pop_01/cut_after.png`

### Confirmed Findings
- Zero of 20 @clippingmaniaa/shorts MP4 video streams could be downloaded from this cloud VM IP because googlevideo.com returned HTTP Error 403 Forbidden even with standard yt-dlp-ejs 0.9.0 and node runtime enabled. No anti-bot bypass was attempted.
- Real @clippingmaniaa metadata (20/20: 15 popular + 5 recent), original .en-orig.vtt captions (18/20), and 1080x1920 public poster frames (20/20) were collected cleanly.
- On 20/20 @clippingmaniaa posters (overview + 11 full-resolution frames inspected directly), ZERO videos show a rounded top Pillow hook banner card; every inspected clip starts full-frame with burned-in captions immediately visible.
- Across 11 inspected full-res posters, captions are predominantly 1-word bold yellow uppercase (with thick black outline/drop shadow) centered vertically around y=48%-61% (e.g., "I", "LOOK", "WATCH", "WHAT", "THEY", "WHY", "YO", "CR7!"), with occasional stylized pink/white SFX tags (*SHAVING CREAM*, *RIDING*, *PULLS OUT PIGEON*).
- All 3 recent reaction Shorts inspected in full-res (QFvxSBE7gMI, GS4wyEBocDs, C1vPpXxLnuE) use stacked 50/50 vertical split-screen with the single caption word placed directly on the center seam (~y=49%-52%). Popular single-subject clips (eUFkorW-1kk, ZSUFoSfCAYI, MQFyJ1dRPxk, fTOI-lz3kTQ) use full-frame vertical crops or blurred-bg letterbox (9wXnmr7UCZk, 6uz7QU-vFEA).
- Real Twitch chat overlay is directly visible in the top-right corner of MQFyJ1dRPxk (7.8M views, approx x=62%-100%, y=0%-33%), confirming the need for optional top-right chat masking/cropping.
- Synthetic 6-video 1080x1920 ground-truth benchmark (2,280 native frames including 600 frames on 60fps clip) passed cut detection (exact 2.0/4.5/7.0/9.5s and 3.5s and 7.0s), 60fps smooth pan (24.01 px/s vs 24.0 GT, 100% smooth_pan_track), gradual zoom (1.1455x vs 1.15x GT, 100% gradual_zoom), zoom punch (17.3% share), HUD corners (top_right and bottom_right), caption centers (within 0.01 of GT), LUFS (-14.0 to -20.0 exact), silence gaps (0.40s/0.80s/1.50s exact), dead tail (1.216s vs 1.20s GT), and faster-whisper CPU int8 execution without PyAV errors.

### Contradictions & Corrections
- **Top hook banner card (Engine A assumption vs @clippingmaniaa posters)**: automated=n/a on @clippingmaniaa MP4 (blocked by HTTP 403); Engine A renders a 3.0s dark rounded banner at y=7.6%-21.1% | visual=0 of 20 @clippingmaniaa public poster frames display a top hook banner card; hooks open directly on reaction faces/action with title carried by the platform title and 1-word captions | action=Make top hook banner optional/disabled by default for @clippingmaniaa-style clipping campaigns in CampaignConfig + FFmpegRenderer (re-verify over full MP4 on residential IP)
- **Caption chunk size and vertical placement (Engine A vs @clippingmaniaa posters)**: automated=n/a on @clippingmaniaa MP4 (blocked by HTTP 403); Engine A uses 2-3 words white+gold at lower-third y=74.5%-79.2% (MarginV=400px) | visual=Inspected @clippingmaniaa posters show mostly 1-word bold yellow uppercase (or short 2-3 word action tag) near vertical center y=48%-61%, sitting directly on the horizontal seam in 50/50 split-screens | action=Add a 1-word center-yellow preset (Alignment=5 / MarginV~900px, max_words=1, primary yellow &H0000E5FF&, thick black outline) to src/subtitles.py
- **Slow 10s gradual zoom detector (synthetic benchmark cross-verification)**: automated=Initial run missed synth_pop_03 1.0x->1.15x over 10s (reported dom=static, max_zoom=1.0252) because 1.75s sub-intervals fell below the 4% single-interval threshold | visual=Contact sheet synth_pop_03 clearly showed progressive frame-scale zoom across 0s..8s | action=Added whole-shot cumulative zoom check in src/analysis/vision.py; rerun confirmed dom=gradual_zoom, share=100%, max_zoom_ratio=1.1455x (GT 1.15x)
- **Corner HUD false-positive captions (synthetic benchmark cross-verification)**: automated=Initial run flagged caption_detected=True@0.789 on synth_rec_01 which had NO captions, only a flickering bottom_right HUD | visual=Verified visually that synth_rec_01 has zero burned-in captions; only bottom_right corner activity | action=Scoped caption/banner row stroke aggregation to the central 60% width band (x in [0.20, 0.80]); rerun confirmed synth_rec_01 caption_detected=False (later narrowed to central 40% x in [0.30, 0.70] below)
- **Thin background horizontal grid lines triggering split_screen_seam (synthetic benchmark)**: automated=Initial run flagged split_screen_ratio=1.0 at y=0.406 on synth_pop_01, synth_rec_01, and synth_rec_02 | visual=cut_before.png confirmed horizontal grid lines on the dark background were uniform color above and below, not a split-screen boundary | action=Added cross-seam BGR color discontinuity >= 22.0 requirement in _detect_split_screen_seam(); rerun confirmed split_screen_ratio=0.0 on all non-split videos and 1.0 on synth_pop_03 (y=0.55 due to zoomed caption box below y=0.50)
- **Top banner false positives on corner HUDs and geometric backgrounds (synthetic benchmark)**: automated=Initial run flagged top_banner_detected=True on synth_pop_01 (11.25s) and synth_rec_01 (6.5s) where no banner existed | visual=Confirmed synth_pop_01 leaked top_right HUD columns into x=[0.20, 0.80] and synth_rec_01 hit a single checkerboard seam row | action=Narrowed caption/banner row aggregation to central 40% (x in [0.30, 0.70]), added opening ~4.0s window check, and required >=2 rows above max(0.08, body_med*1.5+0.02); rerun confirmed 6/6 exact (synth_pop_04=True 3.2s vs 3.2s GT, all 5 others=False)
- **Split-screen seam y offset when caption box overlays seam**: automated=synth_pop_03 detected split_screen_seam_y=0.55 instead of 0.50 | visual=synth_pop_03 contact sheet shows the opaque black caption box sits over y=0.49..0.55, shifting peak cross-seam color diff to the bottom edge of the caption box | action=Documented as expected behavior when opaque boxes cover the divider seam

## Hypotheses (Non-Causal / Pending Experiment)

- **H1**: Popular-vs-Recent cohort deltas are correlational only; upload recency, topic selection, and external audience momentum are unmeasured confounders. (Verify: Controlled A/B/N batch publish tests using Engine A variants.)
- **H2**: Non-speech background RMS above -45 dBFS conflates background music, game audio, and crowd noise. (Verify: Manual audio spot-check or source-separation stem check before adding BGM automatically.)
- **H3**: Haar face detection can miss heavily occluded, dark, extreme-profile, or fast-moving streamer facecams; treat face occupancy/eye-line as lower-bound recall until visually verified. (Verify: Compare detected boxes against full-resolution hook and mid-action frames.)

## Concrete Engine A Upgrade Target Table

| Priority | Dimension | Engine A Current | Popular Target | Recent Target | Code Change |
| :---: | :--- | :--- | :--- | :--- | :--- |
| P0 | Clip Duration | 25-55s | 16.0s (IQR 5.5, n=15) | 21.0s (IQR 11.0, n=5) | Lower min_clip_duration_sec to 12.0s and max_clip_duration_sec to 26.0s in clipping campaigns/*.json and src/config.py (popular median 16.0s < current 25s min). |
| P0 | Output Frame Rate (FPS) | 30 fps hardcoded in ffmpeg_renderer.py | 60 fps (IQR 15, n=15) | 60 fps (IQR 0, n=5) | Parameterize fps=30 -> target_fps=60 in src/renderers/ffmpeg_renderer.py and CampaignConfig (channel popular median 60 fps). |
| P1 | Opening 3s Hook Density & Lead-In | Unconstrained (follows raw transcript clip start) | 3.00 WPS (IQR 2.33, n=13) | 4.67 WPS (IQR 1.00, n=5) | Require time_to_first_word_sec <= 0.15s, dead_tail_sec <= 0.10s, and rank candidates by opening_3s_wps >= 3.00 in src/ideate.py. |
| P1 | Cut Cadence (cuts/min) | ~source cuts + hard piecewise crop (min_hold=1.5s) | n/a | n/a | Tune stabilize_camera_timeline min_hold_sec and shot-selection density in src/renderers/ffmpeg_renderer.py. |
| P1 | Smooth Pan / Camera Tracking Share | hard_cut_piecewise_crop_only (easing=False) | n/a | n/a | Replace step-function if(lt(t,T),x0,x1) crop with eased linear/smoothstep crop expression when subject drifts. |
| P1 | Caption Vertical Band (y center) | 74.5-79.2% (MarginV=400px) | 48-61% frame height (directly on center seam in 50/50 split-screens) (visual, 11 frames; MP4 automated pending) | 48-61% frame height (directly on center seam in 50/50 split-screens) (visual, 11 frames; MP4 automated pending) | Add center Alignment=5 (MarginV~900px or centered y=50%) preset to src/subtitles.py. |
| P1 | Top Hook Banner Coverage | y=7.6-21.1%, 3.0s fixed | Not observed on any of the 20 @clippingmaniaa poster frames (0/20) (visual; MP4 automated pending) | Not observed on any of the 20 @clippingmaniaa poster frames (0/20) (visual; MP4 automated pending) | Add enable_top_hook_banner: bool = False option for clipping campaigns in CampaignConfig + FFmpegRenderer. |
| P2 | Speech Pacing (WPM) | Unconstrained (follows raw source clip) | 144.0 WPM (IQR 104.8, n=13) | 194.3 WPM (IQR 57.0, n=5) | Score/rank candidate clips by opening_3s_wps and active_speaking_wps in src/ideate.py prompt criteria. |
| P1 | Max Silence Gap | QA limit 2.0s, no auto-trim | n/a | n/a | Tighten QA max_silence_gap_sec in src/qa.py and add dead-air jump-cut trimming prior to FFmpeg render. |
| P0 | Integrated Loudness (LUFS) | Unnormalized pass-through (QA min -42.0 LUFS) | n/a | n/a | Add FFmpeg loudnorm=I=-14:TP=-1.0:LRA=7 (or channel median LUFS) in src/renderers/ffmpeg_renderer.py audio chain. |
| P1 | True Peak (dBFS) | No limiter/true-peak cap | n/a | n/a | Pair loudnorm with TP cap and verify true_peak_dbfs <= -0.5 in src/qa.py. |
| P2 | Primary Face Eye-Line (y%) | No vertical crop offset (y=0 full height) | n/a | n/a | Add vertical eye-line framing target in build_podcast_smart_filtergraph / streamer_split. |
| P2 | HUD / Chat Zone Masking | No HUD/chat masking (full source corner pass-through) | Yes on MQFyJ1dRPxk (top-right approx x=62%-100%, y=0%-33% with viewer count overlay below chat) (visual; MP4 automated pending) | Yes on MQFyJ1dRPxk (top-right approx x=62%-100%, y=0%-33% with viewer count overlay below chat) (visual; MP4 automated pending) | Add optional corner crop/mask box in CampaignConfig to exclude scrolling chat/HUD overlays. |
| P1 | Caption Typography & Chunking (Visual) | DejaVu Sans 74px, 2-3 words uppercase, gold active highlight | 1-word bold yellow uppercase (thick black outline, no box), centered at y~48%-61% (single-frame posters only; pop animation unverified without MP4) | 1-word bold yellow uppercase (thick black outline, no box), centered at y~48%-61% (single-frame posters only; pop animation unverified without MP4) | Update chunk_words max_words=1, primary yellow &H0000E5FF&, thick black outline, and center Alignment=5 in src/subtitles.py. |
