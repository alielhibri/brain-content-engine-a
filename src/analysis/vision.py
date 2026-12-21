"""Full native-frame in-memory vision, camera motion, framing, overlay, caption, and color analyzer."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.analysis.models import CameraInterval, VisionMetrics
from src.renderers.ffmpeg_renderer import _detect_multi_angle_faces, _load_face_cascades

FaceDetectorFn = Callable[[np.ndarray], list[tuple[int, int, int, int]]]

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
)

_MOTION_CLASSES = (
    "static",
    "smooth_pan_track",
    "zoom_punch",
    "gradual_zoom",
    "hard_cut_switch",
)


def _load_label_font(size: int = 16) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in _FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _fast_ssim(gray_a: np.ndarray, gray_b: np.ndarray) -> float:
    """Compute fast global mean SSIM using 7x7 box filters on float32 grayscale images."""
    a = gray_a.astype(np.float32)
    b = gray_b.astype(np.float32)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu_a = cv2.boxFilter(a, cv2.CV_32F, (7, 7))
    mu_b = cv2.boxFilter(b, cv2.CV_32F, (7, 7))
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sig_a2 = np.maximum(0.0, cv2.boxFilter(a * a, cv2.CV_32F, (7, 7)) - mu_a2)
    sig_b2 = np.maximum(0.0, cv2.boxFilter(b * b, cv2.CV_32F, (7, 7)) - mu_b2)
    sig_ab = cv2.boxFilter(a * b, cv2.CV_32F, (7, 7)) - mu_ab

    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    ssim_map = num / (den + 1e-6)
    return float(np.clip(np.mean(ssim_map), -1.0, 1.0))


def _hsv_hist_features(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return normalized (hs_hist, v_hist, hsv_image)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hs_hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hs_hist, hs_hist, 1.0, 0.0, cv2.NORM_L1)
    v_hist = cv2.calcHist([hsv], [2], None, [16], [0, 256])
    cv2.normalize(v_hist, v_hist, 1.0, 0.0, cv2.NORM_L1)
    return hs_hist, v_hist, hsv


def _hist_distance(hs_a: np.ndarray, v_a: np.ndarray, hs_b: np.ndarray, v_b: np.ndarray) -> float:
    corr_hs = float(cv2.compareHist(hs_a, hs_b, cv2.HISTCMP_CORREL))
    corr_v = float(cv2.compareHist(v_a, v_b, cv2.HISTCMP_CORREL))
    # Handle constant-color histograms where OpenCV can return 0 or NaN
    if not math.isfinite(corr_hs):
        corr_hs = 1.0 if np.allclose(hs_a, hs_b) else 0.0
    if not math.isfinite(corr_v):
        corr_v = 1.0 if np.allclose(v_a, v_b) else 0.0
    avg_corr = 0.5 * (corr_hs + corr_v)
    return float(np.clip(1.0 - avg_corr, 0.0, 2.0))


def _estimate_affine_lk(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    scale_to_native: float,
) -> tuple[float, float, float, float, int, float]:
    """Sparse Lucas-Kanade + RANSAC partial affine estimation.

    Returns (tx_native, ty_native, zoom_scale, inlier_ratio, inlier_count, lk_mag_median).
    """
    pts_prev = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=150,
        qualityLevel=0.015,
        minDistance=7,
        blockSize=5,
    )
    if pts_prev is None or len(pts_prev) < 8:
        return 0.0, 0.0, 1.0, 0.0, 0, 0.0

    pts_curr, status, _err = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        pts_prev,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    if pts_curr is None or status is None:
        return 0.0, 0.0, 1.0, 0.0, 0, 0.0

    good_prev = pts_prev[status.flatten() == 1]
    good_curr = pts_curr[status.flatten() == 1]
    if len(good_prev) < 8:
        return 0.0, 0.0, 1.0, 0.0, 0, 0.0

    disp = (good_curr - good_prev).reshape(-1, 2)
    lk_mag_med = float(np.median(np.hypot(disp[:, 0], disp[:, 1]))) if disp.size > 0 else 0.0

    mat, inliers = cv2.estimateAffinePartial2D(
        good_prev,
        good_curr,
        method=cv2.RANSAC,
        ransacReprojThreshold=2.0,
        maxIters=500,
    )
    if mat is None or inliers is None:
        return 0.0, 0.0, 1.0, 0.0, 0, lk_mag_med

    inlier_count = int(np.sum(inliers))
    inlier_ratio = inlier_count / float(max(1, len(good_prev)))
    a, b = float(mat[0, 0]), float(mat[0, 1])
    c, d = float(mat[1, 0]), float(mat[1, 1])
    tx_work, ty_work = float(mat[0, 2]), float(mat[1, 2])
    scale = math.sqrt(max(1e-6, (a * a + c * c + b * b + d * d) * 0.5))

    # Convert translation around image center so radial zoom does not look like pan
    h, w = prev_gray.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    new_cx = a * cx + b * cy + tx_work
    new_cy = c * cx + d * cy + ty_work
    center_tx = (new_cx - cx) * scale_to_native
    center_ty = (new_cy - cy) * scale_to_native

    return center_tx, center_ty, scale, inlier_ratio, inlier_count, lk_mag_med


def _estimate_farneback_radial(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    scale_to_native: float,
) -> tuple[float, float, float, float]:
    """Dense Farneback optical flow with robust radial least-squares affine fit.

    Model: fx ≈ a*(x-cx) + tx, fy ≈ a*(y-cy) + ty -> zoom_scale ≈ 1.0 + a.
    Returns (tx_native, ty_native, zoom_scale, flow_mag_mean).
    """
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=2,
        poly_n=5,
        poly_sigma=1.1,
        flags=0,
    )
    h, w = prev_gray.shape[:2]
    step = max(2, min(h, w) // 24)
    ys, xs = np.mgrid[step : h - step : step, step : w - step : step]
    fx = flow[ys, xs, 0].astype(np.float64)
    fy = flow[ys, xs, 1].astype(np.float64)
    mag = np.sqrt(fx * fx + fy * fy)
    mean_mag = float(np.mean(mag)) if mag.size > 0 else 0.0

    if fx.size < 16:
        return 0.0, 0.0, 1.0, mean_mag

    cx, cy = w * 0.5, h * 0.5
    dx = (xs - cx).astype(np.float64).ravel()
    dy = (ys - cy).astype(np.float64).ravel()
    fx_r = fx.ravel()
    fy_r = fy.ravel()

    # Robust trim of extreme outliers (moving foreground block / flickering corner HUD)
    med_fx = float(np.median(fx_r))
    med_fy = float(np.median(fy_r))
    resid = np.sqrt((fx_r - med_fx) ** 2 + (fy_r - med_fy) ** 2)
    mad = float(np.median(resid)) + 0.35
    keep = resid <= max(2.5, 3.0 * mad)
    if np.count_nonzero(keep) < 12:
        return med_fx * scale_to_native, med_fy * scale_to_native, 1.0, mean_mag

    dx_k = dx[keep]
    dy_k = dy[keep]
    fx_k = fx_r[keep]
    fy_k = fy_r[keep]

    denom = float(np.sum(dx_k * dx_k + dy_k * dy_k))
    if denom < 1e-6:
        return med_fx * scale_to_native, med_fy * scale_to_native, 1.0, mean_mag

    # Centered least squares for uniform scale slope `a`
    tx = float(np.mean(fx_k))
    ty = float(np.mean(fy_k))
    dx_c = dx_k - np.mean(dx_k)
    dy_c = dy_k - np.mean(dy_k)
    denom_c = float(np.sum(dx_c * dx_c + dy_c * dy_c))
    if denom_c < 1e-6:
        a = 0.0
    else:
        a = float(np.sum(dx_c * (fx_k - tx) + dy_c * (fy_k - ty)) / denom_c)

    # Re-center translation to exact image center
    tx_center = tx - a * float(np.mean(dx_k))
    ty_center = ty - a * float(np.mean(dy_k))
    scale = float(np.clip(1.0 + a, 0.5, 2.0))
    return tx_center * scale_to_native, ty_center * scale_to_native, scale, mean_mag


def _estimate_motion_pair(
    prev_work: np.ndarray,
    curr_work: np.ndarray,
    prev_flow: np.ndarray,
    curr_flow: np.ndarray,
    work_to_native: float,
    flow_to_native: float,
    *,
    force_farneback: bool = False,
) -> tuple[float, float, float, float, float]:
    """Combine sparse LK+RANSAC with dense Farneback radial affine fallback.

    Returns (tx_native, ty_native, zoom_scale, inlier_ratio, flow_mag_mean).
    """
    tx_lk, ty_lk, sc_lk, inlier_ratio, inlier_count, lk_mag_med = _estimate_affine_lk(
        prev_work, curr_work, work_to_native
    )
    lk_ok = inlier_count >= 12 and inlier_ratio >= 0.35 and 0.6 <= sc_lk <= 1.6
    if lk_ok and not force_farneback:
        # Scale LK magnitude (in work_w px) to flow_w px so whip-pan thresholds remain consistent
        scale_work_to_flow = work_to_native / max(flow_to_native, 1e-6)
        return tx_lk, ty_lk, sc_lk, inlier_ratio, lk_mag_med * scale_work_to_flow

    tx_fb, ty_fb, sc_fb, flow_mag = _estimate_farneback_radial(
        prev_flow, curr_flow, flow_to_native
    )
    if lk_ok:
        return tx_lk, ty_lk, sc_lk, inlier_ratio, flow_mag
    return tx_fb, ty_fb, sc_fb, inlier_ratio, flow_mag


def _detect_hard_cuts(
    hist_dists: np.ndarray,
    ssim_dists: np.ndarray,
    mads: np.ndarray,
    flow_mags: np.ndarray,
    fps: float,
) -> tuple[list[int], int]:
    """Dual-signal adaptive peak detector for hard cuts + whip/gradual transition counter."""
    n = len(hist_dists)
    if n < 2:
        return [], 0

    scores = 0.45 * hist_dists + 0.40 * ssim_dists + 0.15 * np.minimum(1.0, mads * 2.5)
    win = max(12, int(round(fps)))
    min_gap = max(2, int(round(fps * 0.20)))

    candidates: list[tuple[int, float]] = []
    for i in range(1, n):
        lo = max(1, i - win)
        hi = min(n, i + win + 1)
        # Exclude ±2 frames around candidate so the cut spike does not inflate local baseline
        mask = np.ones(hi - lo, dtype=bool)
        rel_i = i - lo
        mask[max(0, rel_i - 2) : min(hi - lo, rel_i + 3)] = False
        neighbors = scores[lo:hi][mask]
        if neighbors.size >= 4:
            loc_med = float(np.median(neighbors))
            loc_mad = float(np.median(np.abs(neighbors - loc_med)))
        else:
            loc_med = float(np.median(scores[1:]))
            loc_mad = float(np.median(np.abs(scores[1:] - loc_med)))

        thresh = loc_med + max(0.16, 4.0 * loc_mad)
        h_d = float(hist_dists[i])
        s_d = float(ssim_dists[i])
        m_d = float(mads[i])

        strong_dual = (h_d >= 0.22 and s_d >= 0.25)
        strong_hist = (h_d >= 0.42 and m_d >= 0.07)
        strong_struct = (s_d >= 0.52 and m_d >= 0.12)
        if scores[i] > thresh and (strong_dual or strong_hist or strong_struct):
            candidates.append((i, float(scores[i])))

    # Non-maximum suppression within min_gap frames
    cuts: list[int] = []
    for idx, sc in candidates:
        if cuts and (idx - cuts[-1]) < min_gap:
            prev_idx = cuts[-1]
            if sc > scores[prev_idx]:
                cuts[-1] = idx
        else:
            cuts.append(idx)

    # Count whip-pan / gradual transition bursts (3-10 frames high flow + structural shift, no hard cut)
    cut_set = set(cuts)
    whip_count = 0
    if flow_mags.size > 6:
        fm_med = float(np.median(flow_mags[1:]))
        fm_thresh = max(3.5, fm_med * 3.0)
        run_start: int | None = None
        for i in range(1, n):
            if flow_mags[i] >= fm_thresh and ssim_dists[i] >= 0.12:
                if run_start is None:
                    run_start = i
            else:
                if run_start is not None:
                    run_len = i - run_start
                    if 3 <= run_len <= 10 and not any(c in cut_set for c in range(run_start - 1, i + 1)):
                        if float(np.sum(hist_dists[run_start:i])) >= 0.28:
                            whip_count += 1
                    run_start = None
        if run_start is not None:
            run_len = n - run_start
            if 3 <= run_len <= 10 and not any(c in cut_set for c in range(run_start - 1, n)):
                if float(np.sum(hist_dists[run_start:n])) >= 0.28:
                    whip_count += 1

    return cuts, whip_count


@dataclass
class _AnchorSegmentData:
    start_frame: int
    end_frame: int
    tx: float
    ty: float
    scale: float
    inlier_ratio: float


def _build_shot_intervals(
    cut_frames: list[int],
    total_frames: int,
    fps: float,
    orig_w: int,
    orig_h: int,
    frame_tx: np.ndarray,
    frame_ty: np.ndarray,
    frame_scale: np.ndarray,
    frame_inliers: np.ndarray,
    anchor_segments: list[_AnchorSegmentData],
) -> tuple[list[CameraInterval], dict[str, float], int, int, int, int]:
    """Partition shots into intervals and classify camera motion using frame + anchor accumulation."""
    boundaries = [0] + [c for c in cut_frames if 0 < c < total_frames] + [total_frames]
    cut_frame_set = set(cut_frames)
    intervals: list[CameraInterval] = []

    zoom_punch_count = 0
    gradual_zoom_count = 0
    smooth_pan_count = 0
    hard_cut_switch_count = len(cut_frames)

    for s_idx in range(len(boundaries) - 1):
        shot_start = boundaries[s_idx]
        shot_end = boundaries[s_idx + 1]
        shot_len = shot_end - shot_start
        if shot_len <= 1:
            continue
        shot_dur = shot_len / fps
        bounded_both = (shot_start in cut_frame_set) and (shot_end in cut_frame_set)
        eff_shot_start = shot_start + 1 if shot_start in cut_frame_set else max(1, shot_start)

        # Compute whole-shot cumulative zoom so slow 10s zooms (e.g. 1.0x -> 1.15x)
        # are not missed by the 1.75s sub-interval threshold.
        shot_anchors = [
            a for a in anchor_segments if a.end_frame > eff_shot_start and a.start_frame < shot_end
        ]
        shot_zoom = 1.0
        if shot_anchors:
            s_log = 0.0
            for a in shot_anchors:
                ov_lo = max(a.start_frame, eff_shot_start)
                ov_hi = min(a.end_frame, shot_end)
                frac = (ov_hi - ov_lo) / float(max(1, a.end_frame - a.start_frame))
                s_log += math.log(max(0.5, min(2.0, a.scale))) * frac
            shot_zoom = math.exp(s_log)
        if shot_end > eff_shot_start:
            raw_shot_sc = float(np.prod(np.clip(frame_scale[eff_shot_start:shot_end], 0.85, 1.18)))
            if abs(raw_shot_sc - 1.0) > abs(shot_zoom - 1.0):
                shot_zoom = raw_shot_sc
        shot_zoom_rate = abs(shot_zoom - 1.0) / max(shot_dur, 1e-3)
        shot_zoom_dir = 1 if shot_zoom >= 1.0 else -1
        shot_has_slow_zoom = (
            abs(shot_zoom - 1.0) >= 0.045 and shot_zoom_rate >= 0.010 and shot_dur >= 2.0
        )

        # Keep shots <= 2.5s intact; subdivide longer shots into ~1.75s intervals
        sub_ranges: list[tuple[int, int]] = []
        if shot_dur <= 2.5:
            sub_ranges.append((shot_start, shot_end))
        else:
            step = max(2, int(round(fps * 1.75)))
            cur = shot_start
            while cur < shot_end:
                nxt = min(shot_end, cur + step)
                if (shot_end - nxt) < max(2, int(round(fps * 0.6))):
                    nxt = shot_end
                sub_ranges.append((cur, nxt))
                cur = nxt

        for r_start, r_end in sub_ranges:
            dur = max(1e-3, (r_end - r_start) / fps)
            # Exclude cut boundary frame (r_start) when r_start is a cut
            eff_start = r_start + 1 if r_start in cut_frame_set else max(1, r_start)
            eff_end = r_end
            if eff_end <= eff_start:
                continue

            tx_sum = float(np.sum(frame_tx[eff_start:eff_end]))
            ty_sum = float(np.sum(frame_ty[eff_start:eff_end]))
            # Product of per-frame scales (clamped to prevent outlier blow-up)
            safe_sc = np.clip(frame_scale[eff_start:eff_end], 0.85, 1.18)
            zoom_prod = float(np.prod(safe_sc))
            inlier_mean = float(np.mean(frame_inliers[eff_start:eff_end]))

            # Multi-frame anchor accumulation overlapping this interval corrects sub-pixel drift
            overlapping_anchors = [
                a for a in anchor_segments if a.end_frame > eff_start and a.start_frame < eff_end
            ]
            if overlapping_anchors:
                anc_tx = 0.0
                anc_ty = 0.0
                anc_log_sc = 0.0
                anc_dur_total = 0.0
                for a in overlapping_anchors:
                    ov_lo = max(a.start_frame, eff_start)
                    ov_hi = min(a.end_frame, eff_end)
                    frac = (ov_hi - ov_lo) / float(max(1, a.end_frame - a.start_frame))
                    anc_tx += a.tx * frac
                    anc_ty += a.ty * frac
                    anc_log_sc += math.log(max(0.5, min(2.0, a.scale))) * frac
                    anc_dur_total += (ov_hi - ov_lo) / fps
                anc_zoom = math.exp(anc_log_sc)
                # Prefer anchor estimate when it reveals stronger coherent slow motion or higher agreement
                if abs(anc_zoom - 1.0) > abs(zoom_prod - 1.0) and anc_dur_total >= 0.4:
                    zoom_prod = anc_zoom
                anc_disp = math.hypot(anc_tx, anc_ty)
                sum_disp = math.hypot(tx_sum, ty_sum)
                if anc_disp > sum_disp and anc_dur_total >= 0.4:
                    tx_sum = anc_tx
                    ty_sum = anc_ty

            net_disp = math.hypot(tx_sum, ty_sum)
            path_len = float(
                np.sum(np.hypot(frame_tx[eff_start:eff_end], frame_ty[eff_start:eff_end]))
            )
            coherence = (net_disp / max(path_len, 1e-3)) if path_len > 0.0 else 0.0
            # Anchor confirmation relaxes per-frame coherence noise on slow sub-pixel pans
            if overlapping_anchors and net_disp >= 10.0:
                coherence = max(coherence, 0.55)

            vx = tx_sum / dur
            vy = ty_sum / dur
            speed_px = math.hypot(vx, vy)
            speed_pct = (speed_px / max(1.0, float(orig_w))) * 100.0
            zoom_rate = abs(zoom_prod - 1.0) / dur

            # Acceleration smoothness (1 - normalized jerk of velocity vector)
            if (eff_end - eff_start) >= 4:
                dx_arr = frame_tx[eff_start:eff_end] * fps
                dy_arr = frame_ty[eff_start:eff_end] * fps
                ax = np.diff(dx_arr)
                ay = np.diff(dy_arr)
                accel_mag = np.hypot(ax, ay)
                vel_scale = max(25.0, float(np.median(np.hypot(dx_arr, dy_arr))) * 2.0)
                smoothness = float(np.clip(1.0 - (float(np.std(accel_mag)) / vel_scale), 0.0, 1.0))
            else:
                smoothness = 0.5

            # Check fast sub-window zoom punch (e.g., >=6% scale shift over <=0.5s)
            has_fast_punch = False
            punch_win = max(2, min(int(round(fps * 0.5)), eff_end - eff_start))
            if (eff_end - eff_start) >= punch_win:
                log_sc = np.log(np.clip(frame_scale[eff_start:eff_end], 0.80, 1.25))
                csum = np.concatenate([[0.0], np.cumsum(log_sc)])
                win_zoom = np.abs(csum[punch_win:] - csum[:-punch_win])
                if win_zoom.size > 0 and float(np.max(win_zoom)) >= math.log(1.06):
                    has_fast_punch = True

            # Classification order
            iv_zoom_dir = 1 if zoom_prod >= 1.0 else -1
            is_gradual_zoom = (
                abs(zoom_prod - 1.0) >= 0.035 and zoom_rate >= 0.015 and dur >= 0.7
            ) or (
                shot_has_slow_zoom
                and iv_zoom_dir == shot_zoom_dir
                and abs(zoom_prod - 1.0) >= 0.012
                and zoom_rate >= 0.008
            )
            if has_fast_punch or (abs(zoom_prod - 1.0) >= 0.06 and zoom_rate >= 0.12):
                m_class = "zoom_punch"
                zoom_punch_count += 1
            elif is_gradual_zoom:
                m_class = "gradual_zoom"
                gradual_zoom_count += 1
            elif (
                (speed_px >= 10.0 or speed_pct >= 1.0)
                and net_disp >= max(10.0, 0.012 * float(orig_w))
                and coherence >= 0.45
            ):
                m_class = "smooth_pan_track"
                smooth_pan_count += 1
            elif bounded_both and shot_dur <= 1.2 and len(sub_ranges) == 1:
                m_class = "hard_cut_switch"
            else:
                m_class = "static"

            intervals.append(
                CameraInterval(
                    start_sec=round(r_start / fps, 3),
                    end_sec=round(r_end / fps, 3),
                    duration_sec=round(dur, 3),
                    motion_class=m_class,  # type: ignore[arg-type]
                    vx_px_per_sec=round(vx, 2),
                    vy_px_per_sec=round(vy, 2),
                    speed_px_per_sec=round(speed_px, 2),
                    speed_pct_frame_per_sec=round(speed_pct, 2),
                    total_pan_x_px=round(tx_sum, 2),
                    total_pan_y_px=round(ty_sum, 2),
                    zoom_ratio=round(zoom_prod, 4),
                    zoom_rate_per_sec=round(zoom_rate, 4),
                    smoothness_score=round(smoothness, 3),
                    inlier_ratio=round(inlier_mean, 3),
                )
            )

    total_dur = sum(iv.duration_sec for iv in intervals)
    share = {k: 0.0 for k in _MOTION_CLASSES}
    if total_dur > 0:
        for iv in intervals:
            share[iv.motion_class] = share.get(iv.motion_class, 0.0) + iv.duration_sec
        share = {k: round(v / total_dur, 4) for k, v in share.items()}
    else:
        share["static"] = 1.0

    return (
        intervals,
        share,
        zoom_punch_count,
        gradual_zoom_count,
        smooth_pan_count,
        hard_cut_switch_count,
    )


def _zone_slices(w: int, h: int) -> dict[str, tuple[slice, slice]]:
    return {
        "top_left": (slice(0, max(1, int(h * 0.25))), slice(0, max(1, int(w * 0.30)))),
        "top_right": (slice(0, max(1, int(h * 0.25))), slice(int(w * 0.70), w)),
        "bottom_left": (slice(int(h * 0.75), h), slice(0, max(1, int(w * 0.30)))),
        "bottom_right": (slice(int(h * 0.75), h), slice(int(w * 0.70), w)),
        "left_strip": (slice(int(h * 0.25), int(h * 0.75)), slice(0, max(1, int(w * 0.22)))),
        "right_strip": (slice(int(h * 0.25), int(h * 0.75)), slice(int(w * 0.78), w)),
    }


def _detect_split_screen_seam(work_bgr: np.ndarray, work_gray: np.ndarray) -> float | None:
    """Detect a crisp horizontal divider across >=65% width in y in [0.35, 0.65] with real cross-seam color shift."""
    h, w = work_gray.shape[:2]
    y0, y1 = int(h * 0.35), int(h * 0.65)
    if y1 <= y0 + 2 or h < 40:
        return None
    sobel_y = np.abs(cv2.Sobel(work_gray, cv2.CV_32F, 0, 1, ksize=3))
    band = sobel_y[y0:y1, :]
    row_active = np.mean(band >= 45.0, axis=1)
    cand_rels = np.where(row_active >= 0.65)[0]
    if cand_rels.size == 0:
        return None

    bgr_f = work_bgr.astype(np.float32)
    best_y: int | None = None
    best_diff = 0.0
    for rel in cand_rels:
        yy = y0 + int(rel)
        if yy < 16 or yy + 16 >= h:
            continue
        above = np.mean(bgr_f[yy - 14 : yy - 4, :, :], axis=(0, 1))
        below = np.mean(bgr_f[yy + 4 : yy + 14, :, :], axis=(0, 1))
        color_diff = float(np.mean(np.abs(above - below)))
        if color_diff >= 22.0 and color_diff > best_diff:
            best_diff = color_diff
            best_y = yy
    return (best_y / float(h)) if best_y is not None else None


def _compute_caption_and_banner_metrics(
    row_turnover_samples: list[np.ndarray],
    row_stroke_samples: list[np.ndarray],
    grid_turnover_samples: list[np.ndarray],
    sample_hz: float,
    duration_sec: float,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "caption_detected": False,
        "caption_y_min_pct": None,
        "caption_y_max_pct": None,
        "caption_y_center_pct": None,
        "caption_x_min_pct": None,
        "caption_x_max_pct": None,
        "caption_presence_ratio": 0.0,
        "caption_change_hz": 0.0,
        "top_banner_detected": False,
        "top_banner_y_min_pct": None,
        "top_banner_y_max_pct": None,
        "top_banner_duration_sec": 0.0,
        "top_banner_coverage_ratio": 0.0,
    }
    if not row_stroke_samples:
        return out

    strokes = np.stack(row_stroke_samples, axis=0)  # (T, 64)
    n_t, n_rows = strokes.shape
    turnovers = (
        np.stack(row_turnover_samples, axis=0)
        if row_turnover_samples
        else np.zeros((1, n_rows), dtype=np.float32)
    )

    # Dynamic caption band in y in [0.32, 0.92]
    r_lo = int(0.32 * n_rows)
    r_hi = int(0.92 * n_rows)
    mean_stroke = np.mean(strokes, axis=0)
    mean_turn = np.mean(turnovers, axis=0)
    score = mean_stroke * (mean_turn + 0.002)
    band_score = score[r_lo:r_hi]
    if band_score.size > 0 and float(np.max(band_score)) >= 0.0008 and float(np.max(mean_turn[r_lo:r_hi])) >= 0.012:
        peak_val = float(np.max(band_score))
        peak_idx = r_lo + int(np.argmax(band_score))
        thresh = max(0.0006, peak_val * 0.30)

        lo = peak_idx
        while lo > r_lo and score[lo - 1] >= thresh:
            lo -= 1
        hi = peak_idx
        while hi < r_hi - 1 and score[hi + 1] >= thresh:
            hi += 1

        out["caption_detected"] = True
        out["caption_y_min_pct"] = round(lo / float(n_rows), 3)
        out["caption_y_max_pct"] = round((hi + 1) / float(n_rows), 3)
        out["caption_y_center_pct"] = round(((lo + hi + 1) * 0.5) / float(n_rows), 3)

        # Presence & change rate inside detected caption band
        band_stroke_t = np.mean(strokes[:, lo : hi + 1], axis=1)
        present = band_stroke_t >= max(0.025, float(np.max(band_stroke_t)) * 0.35)
        out["caption_presence_ratio"] = round(float(np.mean(present)), 3)

        if turnovers.shape[0] > 0:
            band_turn_t = np.mean(turnovers[:, lo : hi + 1], axis=1)
            changes = int(np.sum(band_turn_t >= max(0.02, float(np.median(band_turn_t)) * 1.8)))
            out["caption_change_hz"] = round(changes / max(duration_sec, 0.5), 2)

        # Horizontal safe span from turnover activity scoped strictly to detected caption rows
        if grid_turnover_samples:
            grid_stack = np.stack(grid_turnover_samples, axis=0)  # (T, 64, 32)
            col_mean = np.mean(grid_stack[:, lo : hi + 1, :], axis=(0, 1))
            if float(np.max(col_mean)) > 0.0:
                col_thresh = float(np.max(col_mean)) * 0.25
                active_cols = np.where(col_mean >= col_thresh)[0]
                if active_cols.size > 0:
                    out["caption_x_min_pct"] = round(float(active_cols[0]) / 32.0, 3)
                    out["caption_x_max_pct"] = round(float(active_cols[-1] + 1) / 32.0, 3)

    # Persistent top banner in y in [0.02, 0.30] (high stroke density exceeding mid-body background, low turnover)
    tb_lo = max(1, int(0.02 * n_rows))
    tb_hi = int(0.30 * n_rows)
    tb_stroke = mean_stroke[tb_lo:tb_hi]
    tb_turn = mean_turn[tb_lo:tb_hi]
    body_med = float(np.median(mean_stroke[int(0.32 * n_rows) : int(0.68 * n_rows)]))
    full_mask = (tb_stroke >= max(0.08, body_med * 1.5 + 0.02)) & (tb_turn <= tb_stroke * 0.45)

    # Also inspect the opening ~4.0s window so a 2-4s opening hook banner on a 15-60s Short is detected
    open_n = min(n_t, max(6, int(round(sample_hz * 4.0))))
    open_stroke = np.mean(strokes[:open_n], axis=0)
    open_turn_n = min(turnovers.shape[0], max(1, open_n - 1))
    open_turn = np.mean(turnovers[:open_turn_n], axis=0)
    open_body_med = float(np.median(open_stroke[int(0.32 * n_rows) : int(0.68 * n_rows)]))
    open_tb_stroke = open_stroke[tb_lo:tb_hi]
    open_tb_turn = open_turn[tb_lo:tb_hi]
    open_mask = (open_tb_stroke >= max(0.08, open_body_med * 1.5 + 0.02)) & (
        open_tb_turn <= open_tb_stroke * 0.45
    )

    chosen_mask = full_mask if int(np.count_nonzero(full_mask)) >= 2 else open_mask
    if int(np.count_nonzero(chosen_mask)) >= 2:
        idx_arr = np.where(chosen_mask)[0] + tb_lo
        row_thresh = max(0.06, body_med * 1.3 + 0.01)
        row_active_t = np.mean(strokes[:, idx_arr] >= row_thresh, axis=1)
        banner_present = row_active_t >= 0.65
        banner_dur = float(np.sum(banner_present)) / max(sample_hz, 1.0)
        if banner_dur >= 1.5:
            out["top_banner_detected"] = True
            out["top_banner_y_min_pct"] = round(int(idx_arr[0]) / float(n_rows), 3)
            out["top_banner_y_max_pct"] = round(int(idx_arr[-1] + 1) / float(n_rows), 3)
            out["top_banner_duration_sec"] = round(banner_dur, 2)
            out["top_banner_coverage_ratio"] = round(min(1.0, banner_dur / max(duration_sec, 0.5)), 3)

    return out


def _render_contact_sheet(
    tiles: list[tuple[int, float, np.ndarray]],
    output_path: Path,
    *,
    cols: int = 5,
    max_tiles: int = 35,
) -> str:
    """Save a labeled chronological contact sheet PNG from compact in-memory tiles."""
    if not tiles:
        return ""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected = tiles[:max_tiles]
    if len(tiles) > max_tiles:
        step = len(tiles) / float(max_tiles)
        selected = [tiles[min(len(tiles) - 1, int(i * step))] for i in range(max_tiles)]

    tile_h, tile_w = selected[0][2].shape[:2]
    header_h = 26
    pad = 4
    rows = math.ceil(len(selected) / float(cols))
    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = rows * (tile_h + header_h) + (rows + 1) * pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    font = _load_label_font(14)

    for idx, (frame_no, t_sec, bgr_tile) in enumerate(selected):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (tile_h + header_h + pad)
        label = f"t={t_sec:04.1f}s | f={frame_no}"
        draw.rectangle([(x0, y0), (x0 + tile_w, y0 + header_h)], fill=(32, 36, 44))
        draw.text((x0 + 6, y0 + 5), label, fill=(240, 242, 246), font=font)
        rgb = cv2.cvtColor(bgr_tile, cv2.COLOR_BGR2RGB)
        if rgb.shape[1] != tile_w or rgb.shape[0] != tile_h:
            rgb = cv2.resize(rgb, (tile_w, tile_h))
        canvas.paste(Image.fromarray(rgb), (x0, y0 + header_h))

    canvas.save(output_path, format="PNG", optimize=True)
    return str(output_path.resolve())


def _save_png(bgr: np.ndarray, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), bgr)
    return str(path.resolve())


def analyze_video_vision(
    video_path: Path,
    *,
    video_id: str,
    visuals_dir: Path | None = None,
    face_detector_fn: FaceDetectorFn | None = None,
    save_artifacts: bool = True,
) -> VisionMetrics:
    """Stream EVERY native frame in-memory and compute full vision & camera metrics."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not math.isfinite(fps) or fps <= 1.0 or fps > 240.0:
        fps = 30.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    # Load multi-angle Haar cascades unless a custom detector function is injected
    frontals: list[Any] = []
    profile: Any | None = None
    if face_detector_fn is None:
        frontals, profile = _load_face_cascades(cv2)

    def _detect_faces(work_gray: np.ndarray) -> list[tuple[int, int, int, int]]:
        if face_detector_fn is not None:
            return face_detector_fn(work_gray)
        if not frontals and profile is None:
            return []
        return _detect_multi_angle_faces(cv2, work_gray, frontals, profile)

    # Frame-to-frame series (length == total_frames, index 0 unused for deltas)
    hist_dists: list[float] = [0.0]
    ssim_dists: list[float] = [0.0]
    mads: list[float] = [0.0]
    frame_tx: list[float] = [0.0]
    frame_ty: list[float] = [0.0]
    frame_scale: list[float] = [1.0]
    frame_inliers: list[float] = [1.0]
    flow_mags: list[float] = [0.0]

    # Multi-frame anchor tracking (~0.5s windows)
    anchor_step = max(4, int(round(fps * 0.5)))
    anchor_idx = 0
    anchor_work: np.ndarray | None = None
    anchor_flow: np.ndarray | None = None
    anchor_segments: list[_AnchorSegmentData] = []

    # HUD / corner activity accumulators
    hud_names = ("top_left", "top_right", "bottom_left", "bottom_right", "left_strip", "right_strip")
    hud_edge_sums = {k: 0.0 for k in hud_names}
    hud_flicker_sums = {k: 0.0 for k in hud_names}
    hud_center_flicker_sum = 0.0
    hud_pair_count = 0
    zone_map: dict[str, tuple[slice, slice]] = {}
    center_slice: tuple[slice, slice] = (slice(0, 1), slice(0, 1))

    # Color / lighting per-frame medians
    b_list: list[float] = []
    c_list: list[float] = []
    s_list: list[float] = []
    warm_list: list[float] = []
    hue_sin_sum = 0.0
    hue_cos_sum = 0.0
    hue_weight_sum = 0.0
    shad_list: list[float] = []
    mid_list: list[float] = []
    hi_list: list[float] = []
    p02_list: list[float] = []
    p98_list: list[float] = []
    fgbg_list: list[float] = []

    # Face & split-screen sampling (~5 Hz)
    face_step = max(1, int(round(fps / 5.0)))
    face_samples: list[dict[str, Any]] = []
    face_count_0 = 0
    face_count_1 = 0
    face_count_2p = 0
    split_seam_hits: list[float] = []

    # Caption / banner sampling (~4 Hz)
    cap_hz = 4.0
    cap_step = max(1, int(round(fps / cap_hz)))
    prev_stroke_mask: np.ndarray | None = None
    row_stroke_samples: list[np.ndarray] = []
    row_turnover_samples: list[np.ndarray] = []
    grid_turnover_samples: list[np.ndarray] = []
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    box5_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    # Visual artifacts retained strictly compactly in memory
    tile_step = max(1, int(round(fps * 2.0)))
    tiles: list[tuple[int, float, np.ndarray]] = []
    hook_frame_bgr: np.ndarray | None = None
    mid_frame_bgr: np.ndarray | None = None
    two_person_bgr: np.ndarray | None = None
    strongest_cut_score = 0.0
    strongest_cut_before: np.ndarray | None = None
    strongest_cut_after: np.ndarray | None = None
    strongest_cut_idx = -1
    prev_full_bgr: np.ndarray | None = None
    early_track_candidates: list[tuple[int, float, np.ndarray]] = []

    prev_work: np.ndarray | None = None
    prev_flow: np.ndarray | None = None
    prev_blur: np.ndarray | None = None
    prev_hs: np.ndarray | None = None
    prev_v: np.ndarray | None = None

    work_w = 0
    work_h = 0
    flow_w = 0
    flow_h = 0
    work_to_native = 1.0
    flow_to_native = 1.0

    est_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    mid_target_idx = est_total_frames // 2 if est_total_frames > 0 else int(fps * 15.0)
    hook_target_idx = max(0, int(round(fps * 0.5)))

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            fh, fw = frame.shape[:2]
            if frame_idx == 0:
                orig_w, orig_h = fw, fh
                work_w = min(360, orig_w)
                work_h = max(2, int(round(orig_h * (work_w / float(orig_w)))))
                flow_w = min(180, orig_w)
                flow_h = max(2, int(round(orig_h * (flow_w / float(orig_w)))))
                work_to_native = orig_w / float(work_w)
                flow_to_native = orig_w / float(flow_w)
                zone_map = _zone_slices(work_w, work_h)
                center_slice = (
                    slice(int(work_h * 0.30), int(work_h * 0.70)),
                    slice(int(work_w * 0.30), int(work_w * 0.70)),
                )

            work_bgr = cv2.resize(frame, (work_w, work_h)) if work_w < orig_w else frame
            work_gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
            flow_bgr = cv2.resize(frame, (flow_w, flow_h)) if flow_w < orig_w else frame
            flow_gray = cv2.cvtColor(flow_bgr, cv2.COLOR_BGR2GRAY)
            blur_gray = cv2.GaussianBlur(flow_gray, (5, 5), 0)
            hs_hist, v_hist, hsv_small = _hsv_hist_features(flow_bgr)

            # Color & lighting metrics on every native frame (fast 180px buffer)
            fg_gray_f = flow_gray.astype(np.float32)
            b_list.append(float(np.mean(fg_gray_f)))
            c_list.append(float(np.std(fg_gray_f)))
            s_list.append(float(np.mean(hsv_small[:, :, 1])))
            b_ch = flow_bgr[:, :, 0].astype(np.float32)
            r_ch = flow_bgr[:, :, 2].astype(np.float32)
            warm_list.append(float(np.mean(r_ch - b_ch) / 255.0))

            sat_mask = hsv_small[:, :, 1] >= 40
            if np.any(sat_mask):
                h_rad = hsv_small[:, :, 0][sat_mask].astype(np.float64) * (2.0 * math.pi / 180.0)
                w_sat = hsv_small[:, :, 1][sat_mask].astype(np.float64) / 255.0
                hue_sin_sum += float(np.sum(np.sin(h_rad) * w_sat))
                hue_cos_sum += float(np.sum(np.cos(h_rad) * w_sat))
                hue_weight_sum += float(np.sum(w_sat))

            total_px = float(fg_gray_f.size)
            shad_list.append(float(np.count_nonzero(flow_gray < 64)) / total_px)
            mid_list.append(float(np.count_nonzero((flow_gray >= 64) & (flow_gray <= 192))) / total_px)
            hi_list.append(float(np.count_nonzero(flow_gray > 192)) / total_px)
            p02, p98 = np.percentile(flow_gray, [2, 98])
            p02_list.append(float(p02))
            p98_list.append(float(p98))

            cy0, cy1 = int(flow_h * 0.25), int(flow_h * 0.75)
            cx0, cx1 = int(flow_w * 0.25), int(flow_w * 0.75)
            center_mean = float(np.mean(fg_gray_f[cy0:cy1, cx0:cx1]))
            border_mask = np.ones((flow_h, flow_w), dtype=bool)
            border_mask[cy0:cy1, cx0:cx1] = False
            border_mean = float(np.mean(fg_gray_f[border_mask])) if np.any(border_mask) else center_mean
            fgbg_list.append(abs(center_mean - border_mean))

            # HUD / corner edge & flicker activity on every native frame
            if prev_work is not None and prev_flow is not None and prev_blur is not None and prev_hs is not None and prev_v is not None:
                h_d = _hist_distance(prev_hs, prev_v, hs_hist, v_hist)
                s_d = 1.0 - _fast_ssim(prev_blur, blur_gray)
                mad = float(np.mean(cv2.absdiff(flow_gray, prev_flow))) / 255.0

                hist_dists.append(h_d)
                ssim_dists.append(s_d)
                mads.append(mad)

                tx, ty, sc, inl_r, fmag = _estimate_motion_pair(
                    prev_work, work_gray, prev_flow, flow_gray, work_to_native, flow_to_native
                )
                frame_tx.append(tx)
                frame_ty.append(ty)
                frame_scale.append(sc)
                frame_inliers.append(inl_r)
                flow_mags.append(fmag)

                # Track strongest instantaneous cut candidate for before/after visual artifacts
                comp_score = 0.45 * h_d + 0.40 * s_d + 0.15 * min(1.0, mad * 2.5)
                is_cut_candidate = (
                    (h_d >= 0.22 and s_d >= 0.25)
                    or (h_d >= 0.42 and mad >= 0.07)
                    or (s_d >= 0.52 and mad >= 0.12)
                )
                if save_artifacts and comp_score > strongest_cut_score and is_cut_candidate:
                    strongest_cut_score = comp_score
                    strongest_cut_idx = frame_idx
                    if prev_full_bgr is not None:
                        strongest_cut_before = prev_full_bgr.copy()
                    strongest_cut_after = frame.copy()

                # HUD flicker + edge density
                diff_work = cv2.absdiff(work_gray, prev_work)
                sobel_x = cv2.Sobel(work_gray, cv2.CV_16S, 1, 0, ksize=3)
                sobel_y = cv2.Sobel(work_gray, cv2.CV_16S, 0, 1, ksize=3)
                edge_mag = cv2.convertScaleAbs(cv2.addWeighted(cv2.absdiff(sobel_x, 0), 0.5, cv2.absdiff(sobel_y, 0), 0.5, 0))
                edge_bin = (edge_mag >= 42).astype(np.float32)

                for zname in hud_names:
                    sy, sx = zone_map[zname]
                    hud_edge_sums[zname] += float(np.mean(edge_bin[sy, sx]))
                    hud_flicker_sums[zname] += float(np.mean(diff_work[sy, sx]))
                hud_center_flicker_sum += float(np.mean(diff_work[center_slice]))
                hud_pair_count += 1

                # Multi-frame anchor transform every ~0.5s (reset on strong cut jump)
                is_probable_cut = comp_score > 0.35 and is_cut_candidate
                if is_probable_cut:
                    anchor_idx = frame_idx
                    anchor_work = work_gray.copy()
                    anchor_flow = flow_gray.copy()
                elif anchor_work is not None and anchor_flow is not None and (frame_idx - anchor_idx) >= anchor_step:
                    atx, aty, asc, ainl, _afm = _estimate_motion_pair(
                        anchor_work,
                        work_gray,
                        anchor_flow,
                        flow_gray,
                        work_to_native,
                        flow_to_native,
                        force_farneback=True,
                    )
                    anchor_segments.append(
                        _AnchorSegmentData(
                            start_frame=anchor_idx,
                            end_frame=frame_idx,
                            tx=atx,
                            ty=aty,
                            scale=asc,
                            inlier_ratio=ainl,
                        )
                    )
                    anchor_idx = frame_idx
                    anchor_work = work_gray.copy()
                    anchor_flow = flow_gray.copy()
            else:
                anchor_idx = 0
                anchor_work = work_gray.copy()
                anchor_flow = flow_gray.copy()

            # Face & split-screen sampling (~5 Hz)
            if frame_idx % face_step == 0:
                boxes = _detect_faces(work_gray)
                if not boxes:
                    face_count_0 += 1
                elif len(boxes) == 1:
                    face_count_1 += 1
                else:
                    face_count_2p += 1
                    if save_artifacts and two_person_bgr is None:
                        two_person_bgr = frame.copy()

                if boxes:
                    # Primary face = largest box
                    bx, by, bw, bh = max(boxes, key=lambda b: b[2] * b[3])
                    cx_n = (bx + bw * 0.5) / float(work_w)
                    cy_n = (by + bh * 0.5) / float(work_h)
                    eye_y_n = (by + bh * 0.35) / float(work_h)
                    head_y_n = by / float(work_h)
                    occ = (bw * bh) / float(work_w * work_h)
                    face_samples.append(
                        {
                            "t": round(frame_idx / fps, 3),
                            "count": len(boxes),
                            "cx": round(cx_n, 4),
                            "cy": round(cy_n, 4),
                            "w": round(bw / float(work_w), 4),
                            "h": round(bh / float(work_h), 4),
                            "eye_y": round(eye_y_n, 4),
                            "head_y": round(head_y_n, 4),
                            "occ": round(occ, 4),
                        }
                    )

                seam = _detect_split_screen_seam(work_bgr, work_gray)
                if seam is not None:
                    split_seam_hits.append(seam)

            # Caption / top banner high-contrast stroke map (~4 Hz)
            if frame_idx % cap_step == 0:
                grad = cv2.morphologyEx(work_gray, cv2.MORPH_GRADIENT, morph_kernel)
                local_max = cv2.dilate(work_gray, box5_kernel)
                local_min = cv2.erode(work_gray, box5_kernel)
                local_contrast = cv2.subtract(local_max, local_min)
                stroke_mask = (grad >= 45) & (local_contrast >= 110)

                # Restrict row profiles to the central 40% column band (strictly between 0..0.30 and 0.70..1.00
                # corner HUD/chat boxes) so corner overlays never trigger false captions or top hook banners.
                cx0_cap = int(work_w * 0.30)
                cx1_cap = max(cx0_cap + 1, int(work_w * 0.70))
                stroke_center = stroke_mask[:, cx0_cap:cx1_cap].astype(np.float32)
                row_bins = cv2.resize(stroke_center, (1, 64), interpolation=cv2.INTER_AREA).flatten()
                row_stroke_samples.append(row_bins)
                if prev_stroke_mask is not None:
                    turn_mask = np.logical_xor(stroke_mask, prev_stroke_mask).astype(np.float32)
                    turn_center = turn_mask[:, cx0_cap:cx1_cap]
                    r_turn = cv2.resize(turn_center, (1, 64), interpolation=cv2.INTER_AREA).flatten()
                    g_turn = cv2.resize(turn_mask, (32, 64), interpolation=cv2.INTER_AREA)
                    row_turnover_samples.append(r_turn)
                    grid_turnover_samples.append(g_turn)
                prev_stroke_mask = stroke_mask

            # Compact visual artifacts in memory
            if save_artifacts:
                if frame_idx % tile_step == 0:
                    tw = 216
                    th = max(2, int(round(orig_h * (tw / float(orig_w)))))
                    tiles.append((frame_idx, frame_idx / fps, cv2.resize(frame, (tw, th))))
                if frame_idx == hook_target_idx or (hook_frame_bgr is None and frame_idx == 0):
                    hook_frame_bgr = frame.copy()
                if frame_idx == mid_target_idx:
                    mid_frame_bgr = frame.copy()
                if frame_idx in {int(round(fps * 1.0)), int(round(fps * 2.0)), int(round(fps * 3.0))}:
                    early_track_candidates.append((frame_idx, frame_idx / fps, frame.copy()))
                prev_full_bgr = frame

            prev_work = work_gray
            prev_flow = flow_gray
            prev_blur = blur_gray
            prev_hs = hs_hist
            prev_v = v_hist
            frame_idx += 1
    finally:
        cap.release()

    total_frames = frame_idx
    if total_frames == 0:
        raise ValueError(f"Video contained zero decodable frames: {video_path}")

    if save_artifacts and mid_frame_bgr is None:
        if early_track_candidates:
            mid_frame_bgr = early_track_candidates[len(early_track_candidates) // 2][2]
        elif prev_full_bgr is not None:
            mid_frame_bgr = prev_full_bgr

    # Close trailing anchor segment if video ended mid-window
    if (
        anchor_work is not None
        and anchor_flow is not None
        and prev_work is not None
        and prev_flow is not None
        and (total_frames - 1 - anchor_idx) >= 3
    ):
        atx, aty, asc, ainl, _afm = _estimate_motion_pair(
            anchor_work,
            prev_work,
            anchor_flow,
            prev_flow,
            work_to_native,
            flow_to_native,
            force_farneback=True,
        )
        anchor_segments.append(
            _AnchorSegmentData(
                start_frame=anchor_idx,
                end_frame=total_frames - 1,
                tx=atx,
                ty=aty,
                scale=asc,
                inlier_ratio=ainl,
            )
        )

    duration_sec = round(total_frames / fps, 3)
    hist_arr = np.asarray(hist_dists, dtype=np.float64)
    ssim_arr = np.asarray(ssim_dists, dtype=np.float64)
    mad_arr = np.asarray(mads, dtype=np.float64)
    fmag_arr = np.asarray(flow_mags, dtype=np.float64)
    tx_arr = np.asarray(frame_tx, dtype=np.float64)
    ty_arr = np.asarray(frame_ty, dtype=np.float64)
    sc_arr = np.asarray(frame_scale, dtype=np.float64)
    inl_arr = np.asarray(frame_inliers, dtype=np.float64)

    # 1. Hard cuts
    cut_frames, whip_count = _detect_hard_cuts(hist_arr, ssim_arr, mad_arr, fmag_arr, fps)
    cut_timestamps = [round(c / fps, 3) for c in cut_frames]
    boundaries = [0.0] + cut_timestamps + [duration_sec]
    shot_durs = [round(boundaries[i + 1] - boundaries[i], 3) for i in range(len(boundaries) - 1) if boundaries[i + 1] > boundaries[i]]
    cuts_per_min = round((len(cut_frames) / max(duration_sec, 0.1)) * 60.0, 2)

    # 2. Camera motion & zooms
    (
        intervals,
        motion_share,
        zoom_punch_count,
        gradual_zoom_count,
        smooth_pan_count,
        hard_cut_switch_count,
    ) = _build_shot_intervals(
        cut_frames,
        total_frames,
        fps,
        orig_w,
        orig_h,
        tx_arr,
        ty_arr,
        sc_arr,
        inl_arr,
        anchor_segments,
    )
    dominant_motion = max(motion_share.items(), key=lambda kv: kv[1])[0] if motion_share else "static"
    pan_speeds = [iv.speed_px_per_sec for iv in intervals if iv.motion_class == "smooth_pan_track"]
    pan_pcts = [iv.speed_pct_frame_per_sec for iv in intervals if iv.motion_class == "smooth_pan_track"]
    all_speeds = [iv.speed_px_per_sec for iv in intervals]
    zoom_ratios = [iv.zoom_ratio for iv in intervals]
    # Multiply contiguous same-direction zoom intervals inside the same shot (no cut between them)
    cut_ts_set = set(cut_timestamps)
    cumulative_zooms: list[float] = list(zoom_ratios)
    run_zoom = 1.0
    run_dir = 0
    prev_end: float | None = None
    for iv in intervals:
        is_zoom = iv.motion_class in {"gradual_zoom", "zoom_punch"}
        iv_dir = 1 if iv.zoom_ratio >= 1.0 else -1
        has_cut_between = prev_end is not None and any(
            (prev_end - 0.05) <= ct <= (iv.start_sec + 0.05) for ct in cut_ts_set
        )
        if is_zoom and not has_cut_between and (run_dir == 0 or iv_dir == run_dir):
            run_zoom *= iv.zoom_ratio
            run_dir = iv_dir
            cumulative_zooms.append(run_zoom)
        elif is_zoom:
            run_zoom = iv.zoom_ratio
            run_dir = iv_dir
            cumulative_zooms.append(run_zoom)
        else:
            run_zoom = 1.0
            run_dir = 0
        prev_end = iv.end_sec

    if cumulative_zooms:
        strongest_zoom = max(cumulative_zooms, key=lambda z: abs(z - 1.0))
        max_zoom_ratio = strongest_zoom if abs(strongest_zoom - 1.0) > 0.04 else max(cumulative_zooms)
    else:
        max_zoom_ratio = 1.0

    # Compute transition durations between camera motion shifts
    trans_durs = [iv.duration_sec for iv in intervals if iv.motion_class != "static"]

    # 3. Face & framing stats
    face_total = face_count_0 + face_count_1 + face_count_2p
    face_dist = (
        {
            "0": round(face_count_0 / float(face_total), 3),
            "1": round(face_count_1 / float(face_total), 3),
            "2+": round(face_count_2p / float(face_total), 3),
        }
        if face_total > 0
        else {"0": 1.0, "1": 0.0, "2+": 0.0}
    )

    cx_vals = [f["cx"] for f in face_samples]
    cy_vals = [f["cy"] for f in face_samples]
    eye_vals = [f["eye_y"] for f in face_samples]
    head_vals = [f["head_y"] for f in face_samples]
    occ_vals = [f["occ"] for f in face_samples]

    eye_med = round(float(np.median(eye_vals)), 3) if eye_vals else None
    if eye_med is None:
        v_rule = "no_face"
    elif eye_med < 0.28:
        v_rule = "upper_quarter_headroom_tight"
    elif eye_med <= 0.42:
        v_rule = "upper_third_rule"
    elif eye_med <= 0.58:
        v_rule = "center_frame"
    else:
        v_rule = "lower_half"

    split_ratio = round(len(split_seam_hits) / float(max(1, face_total)), 3)
    split_seam_y = round(float(np.median(split_seam_hits)), 3) if split_seam_hits else None

    if face_dist["2+"] >= 0.15:
        if split_ratio >= 0.35:
            two_strategy = "stacked_split_screen"
        elif cuts_per_min >= 18.0:
            two_strategy = "hard_cut_switching"
        elif motion_share.get("smooth_pan_track", 0.0) >= 0.30:
            two_strategy = "smooth_pan_tracking"
        else:
            two_strategy = "side_by_side_two_shot"
    elif face_dist["1"] >= 0.15 or len(face_samples) >= 2:
        two_strategy = "stacked_split_screen" if split_ratio >= 0.50 else "single_subject"
    else:
        two_strategy = "no_face_content"

    # Compact trajectory summary (max 30 points)
    if len(face_samples) > 30:
        step = len(face_samples) / 30.0
        traj_compact = [
            {k: float(face_samples[int(i * step)][k]) for k in ("t", "cx", "cy", "w", "h")}
            for i in range(30)
        ]
    else:
        traj_compact = [
            {k: float(s[k]) for k in ("t", "cx", "cy", "w", "h")} for s in face_samples
        ]

    # 4. HUD / corner zones
    hud_scores: dict[str, dict[str, Any]] = {}
    detected_hud: list[str] = []
    center_flick = (hud_center_flicker_sum / max(1, hud_pair_count)) + 0.01
    for zname in hud_names:
        ed = hud_edge_sums[zname] / max(1, hud_pair_count)
        fl = hud_flicker_sums[zname] / max(1, hud_pair_count)
        rel = fl / center_flick
        active = bool(ed >= 0.055 and (fl >= 3.5 or (fl >= 1.5 and rel >= 1.65)))
        hud_scores[zname] = {
            "edge_density": round(ed, 4),
            "flicker_activity": round(fl, 2),
            "relative_activity": round(rel, 2),
            "active": active,
        }
        if active:
            detected_hud.append(zname)

    # 5. Captions & top banner
    eff_cap_hz = fps / float(cap_step)
    cap_info = _compute_caption_and_banner_metrics(
        row_turnover_samples, row_stroke_samples, grid_turnover_samples, eff_cap_hz, duration_sec
    )

    # 6. Color & lighting summary
    dominant_hue: float | None = None
    if hue_weight_sum > 1e-3:
        ang = math.degrees(math.atan2(hue_sin_sum, hue_cos_sum))
        dominant_hue = round(ang % 360.0, 1)

    p02_med = round(float(np.median(p02_list)), 1) if p02_list else None
    p98_med = round(float(np.median(p98_list)), 1) if p98_list else None
    dyn_med = round(p98_med - p02_med, 1) if (p02_med is not None and p98_med is not None) else None

    # 7. Save compact contact sheet & full-res representative frames ONLY
    contact_sheet_path = ""
    rep_frames: dict[str, str] = {}
    if save_artifacts and visuals_dir is not None:
        vdir = visuals_dir / video_id
        vdir.mkdir(parents=True, exist_ok=True)
        contact_sheet_path = _render_contact_sheet(tiles, vdir / "contact_sheet.png")
        if hook_frame_bgr is not None:
            rep_frames["hook_0.5s"] = _save_png(hook_frame_bgr, vdir / "hook_0.5s.png")
        if mid_frame_bgr is not None:
            rep_frames["mid_action"] = _save_png(mid_frame_bgr, vdir / "mid_action.png")
        if strongest_cut_before is not None and strongest_cut_after is not None and strongest_cut_idx in set(cut_frames):
            rep_frames["cut_before"] = _save_png(strongest_cut_before, vdir / "cut_before.png")
            rep_frames["cut_after"] = _save_png(strongest_cut_after, vdir / "cut_after.png")
        if two_person_bgr is not None:
            rep_frames["two_person"] = _save_png(two_person_bgr, vdir / "two_person.png")
        for idx_t, (fno, tsec, bgr_t) in enumerate(early_track_candidates[:3], start=1):
            rep_frames[f"track_seq_{idx_t}"] = _save_png(bgr_t, vdir / f"track_seq_{idx_t}.png")
        # High-res caption band crop from mid_action (or hook)
        crop_src = mid_frame_bgr if mid_frame_bgr is not None else hook_frame_bgr
        if crop_src is not None:
            ch, cw = crop_src.shape[:2]
            if cap_info["caption_detected"] and cap_info["caption_y_min_pct"] is not None and cap_info["caption_y_max_pct"] is not None:
                y0 = max(0, int((cap_info["caption_y_min_pct"] - 0.04) * ch))
                y1 = min(ch, int((cap_info["caption_y_max_pct"] + 0.04) * ch))
            else:
                y0, y1 = int(0.60 * ch), int(0.88 * ch)
            if y1 > y0 + 8:
                rep_frames["caption_crop"] = _save_png(crop_src[y0:y1, 0:cw], vdir / "caption_crop.png")

    return VisionMetrics(
        video_id=video_id,
        width=orig_w,
        height=orig_h,
        native_fps=round(fps, 3),
        total_frames_processed=total_frames,
        duration_sec=duration_sec,
        cut_timestamps_sec=cut_timestamps,
        cut_frame_indices=cut_frames,
        cut_count=len(cut_frames),
        cuts_per_minute=cuts_per_min,
        shot_durations_sec=shot_durs,
        shot_duration_median_sec=round(float(np.median(shot_durs)), 3) if shot_durs else None,
        shot_duration_mean_sec=round(float(np.mean(shot_durs)), 3) if shot_durs else None,
        shot_duration_p10_sec=round(float(np.percentile(shot_durs, 10)), 3) if shot_durs else None,
        shot_duration_p90_sec=round(float(np.percentile(shot_durs, 90)), 3) if shot_durs else None,
        time_to_first_cut_sec=cut_timestamps[0] if cut_timestamps else None,
        whip_or_gradual_transition_count=whip_count,
        intervals=intervals,
        motion_time_share=motion_share,
        dominant_motion_class=dominant_motion,
        median_pan_speed_px_per_sec=round(float(np.median(pan_speeds)), 2) if pan_speeds else 0.0,
        median_pan_speed_pct_per_sec=round(float(np.median(pan_pcts)), 2) if pan_pcts else 0.0,
        p90_pan_speed_px_per_sec=round(float(np.percentile(all_speeds, 90)), 2) if all_speeds else 0.0,
        max_zoom_ratio=round(max_zoom_ratio, 4),
        zoom_punch_count=zoom_punch_count,
        gradual_zoom_count=gradual_zoom_count,
        smooth_pan_count=smooth_pan_count,
        hard_cut_switch_count=hard_cut_switch_count,
        mean_acceleration_smoothness=round(
            float(np.mean([iv.smoothness_score for iv in intervals])), 3
        )
        if intervals
        else 0.0,
        median_transition_duration_sec=round(float(np.median(trans_durs)), 3) if trans_durs else None,
        face_sampled_frames=face_total,
        face_count_distribution=face_dist,
        primary_face_cx_mean=round(float(np.mean(cx_vals)), 3) if cx_vals else None,
        primary_face_cx_std=round(float(np.std(cx_vals)), 3) if cx_vals else None,
        primary_face_cy_mean=round(float(np.mean(cy_vals)), 3) if cy_vals else None,
        primary_face_cy_std=round(float(np.std(cy_vals)), 3) if cy_vals else None,
        primary_face_eye_y_median=eye_med,
        primary_face_head_top_y_median=round(float(np.median(head_vals)), 3) if head_vals else None,
        primary_face_occupancy_median=round(float(np.median(occ_vals)), 4) if occ_vals else None,
        primary_face_occupancy_p90=round(float(np.percentile(occ_vals, 90)), 4) if occ_vals else None,
        vertical_framing_rule=v_rule,
        two_person_strategy=two_strategy,  # type: ignore[arg-type]
        split_screen_seam_y=split_seam_y,
        split_screen_ratio=split_ratio,
        face_trajectory_summary=traj_compact,
        hud_zone_scores=hud_scores,
        detected_hud_zones=detected_hud,
        caption_detected=bool(cap_info["caption_detected"]),
        caption_y_min_pct=cap_info["caption_y_min_pct"],
        caption_y_max_pct=cap_info["caption_y_max_pct"],
        caption_y_center_pct=cap_info["caption_y_center_pct"],
        caption_x_min_pct=cap_info["caption_x_min_pct"],
        caption_x_max_pct=cap_info["caption_x_max_pct"],
        caption_presence_ratio=float(cap_info["caption_presence_ratio"]),
        caption_change_hz=float(cap_info["caption_change_hz"]),
        top_banner_detected=bool(cap_info["top_banner_detected"]),
        top_banner_y_min_pct=cap_info["top_banner_y_min_pct"],
        top_banner_y_max_pct=cap_info["top_banner_y_max_pct"],
        top_banner_duration_sec=float(cap_info["top_banner_duration_sec"]),
        top_banner_coverage_ratio=float(cap_info["top_banner_coverage_ratio"]),
        brightness_median=round(float(np.median(b_list)), 2) if b_list else None,
        contrast_std_median=round(float(np.median(c_list)), 2) if c_list else None,
        saturation_median=round(float(np.median(s_list)), 2) if s_list else None,
        color_temp_warmth_median=round(float(np.median(warm_list)), 4) if warm_list else None,
        dominant_hue_deg=dominant_hue,
        shadow_ratio_median=round(float(np.median(shad_list)), 3) if shad_list else None,
        midtone_ratio_median=round(float(np.median(mid_list)), 3) if mid_list else None,
        highlight_ratio_median=round(float(np.median(hi_list)), 3) if hi_list else None,
        black_level_p02_median=p02_med,
        white_level_p98_median=p98_med,
        dynamic_range_p98_p02_median=dyn_med,
        fg_bg_contrast_median=round(float(np.median(fgbg_list)), 2) if fgbg_list else None,
        contact_sheet_path=contact_sheet_path,
        representative_frames=rep_frames,
    )
