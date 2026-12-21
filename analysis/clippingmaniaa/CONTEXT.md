# Brain Style Context: `clippingmaniaa`

Schema `1.0.0` | Profile `clipping` | Updated `2026-12-21`

## Authoritative Artifacts
- Rulebook: `analysis/clippingmaniaa/style_rulebook.json`
- Full report: `analysis/clippingmaniaa/REPORT.md`
- Contact sheets: `analysis/clippingmaniaa/contact_sheets/`

## Dataset Status
- Source: `https://www.youtube.com/@clippingmaniaa/shorts`
- Full MP4 processed: 20/20 (20,582 native frames)
- Metadata/VTT/Posters: 20 metadata | 20 VTTs | 20 posters
- Cohorts: popular=15, recent=5, recent_only=5
- Access limited: `False`
- Visual inspection: `completed` | scope=`public_poster_thumbnails_11_videos_and_synthetic_1080p_benchmark_mp4_blocked_403`

## Key Quantitative Targets (Popular / Recent Medians)
- Duration: 16.4s (IQR 5.8) / 21.1s (IQR 10.7)
- Like/View: 1.19% (IQR 1.08) / 1.98% (IQR 0.17)
- Native FPS: 60 (IQR 15) / 60 (IQR 0)
- Cuts/min: 33.3 (IQR 17.9) / 37.1 (IQR 0.2)
- Smooth pan share: 23.1% (IQR 19.1) / 21.6% (IQR 12.5)
- Static share: 0.0% (IQR 15.1) / 0.2% (IQR 5.0)
- Caption y-center: 56.2% (IQR 10.2) / 50.0% (IQR 0.0)
- Face eye-line y: 28.7% (IQR 9.2) / 42.2% (IQR 14.8)
- WPM: 96.8 (IQR 139.9) / 209.9 (IQR 61.2)
- Opening 3s WPS: 3.33 (IQR 1.67) / 4.67 (IQR 1.00)
- Time to first word: 0.00s (IQR 0.00) / 0.00s (IQR 0.00)
- Dead tail (VTT): 0.66s (IQR 8.38) / 0.76s (IQR 1.42)
- Max silence gap: 0.00s (IQR 0.00) / 0.00s (IQR 0.00)
- Loudness: -13.3 LUFS (IQR 4.7) / -17.7 LUFS (IQR 5.2)
- True peak: 0.0 dBFS (IQR 0.6) / 0.4 dBFS (IQR 4.4)

## Key Visual Corrections
- Top hook banner card (Engine A assumption vs @clippingmaniaa posters): 0 of 20 @clippingmaniaa public poster frames display a top hook banner card; hooks open directly on reaction faces/action...
- Caption chunk size and vertical placement (Engine A vs @clippingmaniaa posters): Inspected @clippingmaniaa posters show mostly 1-word bold yellow uppercase (or short 2-3 word action tag) near vertical...
- Slow 10s gradual zoom detector (synthetic benchmark cross-verification): Contact sheet synth_pop_03 clearly showed progressive frame-scale zoom across 0s..8s
- Corner HUD false-positive captions (synthetic benchmark cross-verification): Verified visually that synth_rec_01 has zero burned-in captions; only bottom_right corner activity
- Thin background horizontal grid lines triggering split_screen_seam (synthetic benchmark): cut_before.png confirmed horizontal grid lines on the dark background were uniform color above and below, not a split-screen...
- Top banner false positives on corner HUDs and geometric backgrounds (synthetic benchmark): Confirmed synth_pop_01 leaked top_right HUD columns into x=[0.20, 0.80] and synth_rec_01 hit a single checkerboard seam row

## Top Engine A Upgrades
- [P0] Clip Duration: 16.4s (IQR 5.8, n=15) (curr: 25-55s)
- [P0] Output Frame Rate (FPS): 60 fps (IQR 15, n=15) (curr: 30 fps hardcoded in ffmpeg_renderer.py)
- [P1] Opening 3s Hook Density & Lead-In: 3.33 WPS (IQR 1.67, n=15) (curr: Unconstrained (follows raw transcript clip start))
- [P1] Cut Cadence (cuts/min): 33.3 cpm (IQR 17.9, n=15) (curr: ~source cuts + hard piecewise crop (min_hold=1.5s))
- [P1] Smooth Pan / Camera Tracking Share: 23.1% (IQR 19.1, n=15) (curr: hard_cut_piecewise_crop_only (easing=False))
- [P1] Caption Vertical Band (y center): 56.2% (IQR 10.2, n=15) (curr: 74.5-79.2% (MarginV=400px))
- [P1] Top Hook Banner Coverage: 0.0% (IQR 0.0, n=15) (curr: y=7.6-21.1%, 3.0s fixed)
- [P2] Speech Pacing (WPM): 96.8 WPM (IQR 139.9, n=15) (curr: Unconstrained (follows raw source clip))

