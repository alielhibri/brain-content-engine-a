# Brain Style Context: `clippingmaniaa`

Schema `1.0.0` | Profile `clipping` | Updated `2026-12-21`

## Authoritative Artifacts
- Rulebook: `analysis/clippingmaniaa/style_rulebook.json`
- Full report: `analysis/clippingmaniaa/REPORT.md`
- Contact sheets: `analysis/clippingmaniaa/contact_sheets/`

## Dataset Status
- Source: `https://www.youtube.com/@clippingmaniaa/shorts`
- Full MP4 processed: 0/20 (0 native frames)
- Metadata/VTT/Posters: 20 metadata | 18 VTTs | 20 posters
- Cohorts: popular=15, recent=5, recent_only=5
- Access limited: `True` (YouTube googlevideo CDN returned HTTP 403 Forbidden (or empty stream): ERROR: unable to download video data: HTTP Error 403: Forbidden)
- Visual inspection: `completed` | scope=`public_poster_thumbnails_11_videos_and_synthetic_1080p_benchmark_mp4_blocked_403`

## Key Quantitative Targets (Popular / Recent Medians)
- Duration: 16.0s (IQR 5.5) / 21.0s (IQR 11.0)
- Like/View: 1.19% (IQR 1.08) / 1.99% (IQR 0.18)
- Native FPS: 60 (IQR 15) / 60 (IQR 0)
- Cuts/min: n/a / n/a
- Smooth pan share: n/a / n/a
- Static share: n/a / n/a
- Caption y-center: n/a / n/a
- Face eye-line y: n/a / n/a
- WPM: 144.0 (IQR 104.8) / 194.3 (IQR 57.0)
- Opening 3s WPS: 3.00 (IQR 2.33) / 4.67 (IQR 1.00)
- Time to first word: 0.00s (IQR 0.00) / 0.14s (IQR 0.10)
- Dead tail (VTT): 0.00s (IQR 0.00) / 0.00s (IQR 0.00)
- Max silence gap: n/a / n/a
- Loudness: n/a / n/a
- True peak: n/a / n/a

## Key Visual Corrections
- Top hook banner card (Engine A assumption vs @clippingmaniaa posters): 0 of 20 @clippingmaniaa public poster frames display a top hook banner card; hooks open directly on reaction faces/actio
- Caption chunk size and vertical placement (Engine A vs @clippingmaniaa posters): Inspected @clippingmaniaa posters show mostly 1-word bold yellow uppercase (or short 2-3 word action tag) near vertical 
- Slow 10s gradual zoom detector (synthetic benchmark cross-verification): Contact sheet synth_pop_03 clearly showed progressive frame-scale zoom across 0s..8s
- Corner HUD false-positive captions (synthetic benchmark cross-verification): Verified visually that synth_rec_01 has zero burned-in captions; only bottom_right corner activity
- Thin background horizontal grid lines triggering split_screen_seam (synthetic benchmark): cut_before.png confirmed horizontal grid lines on the dark background were uniform color above and below, not a split-sc
- Residual known limitation: top_banner_detected false positive on textured stripes/checkerboard: Confirmed synth_pop_01 and synth_rec_01 contain dense high-contrast vertical stripes/checkerboard patterns across y=0.02

## Top Engine A Upgrades
- [P1] Clip Duration: 16.0s (IQR 5.5, n=15) (curr: 25-55s)
- [P1] Cut Cadence (cuts/min): n/a (curr: ~source cuts + hard piecewise crop (min_hold=1.5s))
- [P1] Smooth Pan / Camera Tracking Share: n/a (curr: hard_cut_piecewise_crop_only (easing=False))
- [P1] Caption Vertical Band (y center): n/a (curr: 74.5-79.2% (MarginV=400px))
- [P2] Top Hook Banner Coverage: n/a (curr: y=7.6-21.1%, 3.0s fixed)
- [P2] Speech Pacing (WPM): 144.0 WPM (IQR 104.8, n=13) (curr: Unconstrained (follows raw source clip))
- [P1] Max Silence Gap: n/a (curr: QA limit 2.0s, no auto-trim)
- [P0] Integrated Loudness (LUFS): n/a (curr: Unnormalized pass-through (QA min -42.0 LUFS))

## Residential-IP Rerun
`python -m src.cli analyze-channel --url "https://www.youtube.com/@clippingmaniaa/shorts" --slug clippingmaniaa --popular 15 --recent 5`

