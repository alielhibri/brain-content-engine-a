"""Engine C — Zero-Cost 2D Python Physics Challenge Generator.

Pure deterministic Python (pymunk + headless pygame + procedural NumPy bounce audio
+ FFmpeg 1080x1920 30fps H.264/AAC) costing $0.00 in AI tokens per video.

Supported parameterized formats:
  1. shrinking_ring_escape: Ball bouncing inside a rotating/shrinking ring with a gap,
     escalating speed and musical pitch on every bounce, top hook card, and payoff reveal.
  2. marble_survival_race: Multi-color marbles racing down a Plinko + rotating-spinner
     obstacle course with live leader/elimination HUD and winner reveal.
"""

from __future__ import annotations

import math
import os
import random
import shutil
import subprocess
import textwrap
import time
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import numpy as np

from src.config import CampaignConfig, FramingMode, Platform, ResourceConfig
from src.manifest import build_run_manifest, write_manifest
from src.models import LLMUsage, RenderedVideoRecord, RunManifest
from src.qa import run_qa_checks

WIDTH = 1080
HEIGHT = 1920
FPS = 30
SAMPLE_RATE = 48000
POST_CLIMAX_HOLD_SEC = 1.8

PhysicsFormat = Literal["shrinking_ring_escape", "marble_survival_race"]

# Musical pentatonic frequencies (Hz) for pleasing escalating bounce audio
PENTATONIC_HZ = [
    261.63, 293.66, 329.63, 392.00, 440.00,
    523.25, 587.33, 659.25, 783.99, 880.00,
    1046.50, 1174.66, 1318.51,
]


@dataclass
class SoundEvent:
    time_sec: float
    freq_hz: float
    duration_sec: float = 0.14
    amplitude: float = 0.45
    kind: Literal["bounce", "fanfare", "tick"] = "bounce"


def _init_headless_pygame():
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    import pygame

    if not pygame.get_init():
        pygame.init()
    if not pygame.font.get_init():
        pygame.font.init()
    return pygame


def _load_pygame_font(pygame, size: int, bold: bool = True):
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(candidate).exists():
            return pygame.font.Font(candidate, size)
    return pygame.font.SysFont("dejavusans", size, bold=bold)


def _sanitize_text(text: str) -> str:
    cleaned = "".join(ch if (ch.isprintable() and ch != "\x00") else " " for ch in text)
    return " ".join(cleaned.split()).strip()


def _truncate_pygame_line(font, text: str, max_width: int) -> str:
    if font.size(text)[0] <= max_width:
        return text
    ellipsis = "..."
    out = text
    while len(out) > 1 and font.size(out.rstrip() + ellipsis)[0] > max_width:
        out = out[:-1]
    return out.rstrip() + ellipsis


def _build_grid_background(pygame, *, tint_rgb: tuple[int, int, int] = (10, 14, 26)):
    """Pre-render a dark geometric grid background surface once (lightweight CPU & RAM)."""
    bg = pygame.Surface((WIDTH, HEIGHT))
    r0, g0, b0 = tint_rgb
    # Smooth vertical gradient using 24px horizontal bands
    band_h = 24
    for y in range(0, HEIGHT, band_h):
        frac = y / float(HEIGHT)
        lift = int(10 * math.sin(frac * math.pi))
        col = (min(255, r0 + lift // 2), min(255, g0 + lift), min(255, b0 + int(lift * 1.4)))
        pygame.draw.rect(bg, col, pygame.Rect(0, y, WIDTH, band_h))

    # Subtle 54px geometric grid lines + intersection dots
    grid_col = (min(255, r0 + 13), min(255, g0 + 18), min(255, b0 + 28))
    dot_col = (min(255, r0 + 24), min(255, g0 + 34), min(255, b0 + 50))
    step = 54
    for gx in range(0, WIDTH, step):
        pygame.draw.line(bg, grid_col, (gx, 0), (gx, HEIGHT), 1)
    for gy in range(0, HEIGHT, step):
        pygame.draw.line(bg, grid_col, (0, gy), (WIDTH, gy), 1)
    for gx in range(0, WIDTH, step * 2):
        for gy in range(0, HEIGHT, step * 2):
            pygame.draw.circle(bg, dot_col, (gx, gy), 2)
    return bg


def _make_glow_sprite(
    pygame,
    rgb: tuple[int, int, int],
    outer_radius: int,
    *,
    peak_intensity: float = 0.52,
):
    """Precompute a soft radial neon halo sprite for additive BLEND_RGB_ADD blitting."""
    diam = outer_radius * 2 + 2
    surf = pygame.Surface((diam, diam))
    surf.fill((0, 0, 0))
    cx = diam // 2
    cy = diam // 2
    # Draw concentric rings from outside in with smooth quadratic falloff
    steps = 18
    for i in range(steps, 0, -1):
        frac = i / float(steps)
        rad = max(2, int(outer_radius * frac))
        weight = peak_intensity * ((1.0 - frac) ** 2.1)
        col = (
            min(255, int(rgb[0] * weight)),
            min(255, int(rgb[1] * weight)),
            min(255, int(rgb[2] * weight)),
        )
        pygame.draw.circle(surf, col, (cx, cy), rad)
    return surf


def _render_shadow_text(font, text: str, color: tuple[int, int, int], shadow_offset: int = 3):
    """Render crisp text with a subtle dark drop shadow for viral readability."""
    fg = font.render(text, True, color)
    sh = font.render(text, True, (6, 8, 14))
    out = fg.copy()
    out.fill((0, 0, 0, 0))
    surf_w = fg.get_width() + shadow_offset
    surf_h = fg.get_height() + shadow_offset
    import pygame

    composed = pygame.Surface((surf_w, surf_h), pygame.SRCALPHA)
    composed.blit(sh, (shadow_offset, shadow_offset))
    composed.blit(fg, (0, 0))
    return composed


def _draw_hook_card(
    pygame,
    surface,
    font_cache: dict[int, object],
    font_sm,
    hook_text: str,
    subtitle_badge: str,
    accent_rgb: tuple[int, int, int],
) -> None:
    card_rect = pygame.Rect(56, 66, WIDTH - 112, 194)
    # Subtle drop shadow behind card
    shadow_rect = card_rect.move(0, 6)
    pygame.draw.rect(surface, (4, 6, 12), shadow_rect, border_radius=26)
    pygame.draw.rect(surface, (14, 18, 32), card_rect, border_radius=26)
    pygame.draw.rect(surface, accent_rgb, card_rect, width=4, border_radius=26)
    inner_rect = card_rect.inflate(-10, -10)
    pygame.draw.rect(surface, (30, 38, 62), inner_rect, width=1, border_radius=21)

    clean_badge = _sanitize_text(subtitle_badge).upper() or "PHYSICS CHALLENGE"
    badge_surf = font_sm.render(clean_badge, True, (10, 14, 22))
    badge_w = min(card_rect.width - 40, badge_surf.get_width() + 40)
    badge_rect = pygame.Rect((WIDTH - badge_w) // 2, 82, badge_w, 36)
    pygame.draw.rect(surface, accent_rgb, badge_rect, border_radius=14)
    surface.blit(badge_surf, badge_surf.get_rect(center=badge_rect.center))

    clean_hook = _sanitize_text(hook_text).upper() or "PHYSICS CHALLENGE"
    max_text_w = card_rect.width - 76
    chosen_font = None
    lines: list[str] = []
    for size, wrap_w, max_lines in ((42, 25, 2), (36, 30, 2), (30, 36, 3), (24, 44, 3)):
        fnt = font_cache.get(size)
        if fnt is None:
            fnt = _load_pygame_font(pygame, size)
            font_cache[size] = fnt
        cand = textwrap.wrap(clean_hook, width=wrap_w, break_long_words=True)
        if cand and len(cand) <= max_lines and all(fnt.size(ln)[0] <= max_text_w for ln in cand):
            chosen_font = fnt
            lines = cand
            break

    if chosen_font is None:
        chosen_font = font_cache.get(24) or _load_pygame_font(pygame, 24)
        font_cache[24] = chosen_font
        cand = textwrap.wrap(clean_hook, width=44, break_long_words=True)[:3]
        if cand:
            cand[-1] = _truncate_pygame_line(chosen_font, cand[-1], max_text_w)
            lines = cand
        else:
            lines = ["PHYSICS CHALLENGE"]

    if len(lines) == 1:
        y0, step = 188, 0
    elif len(lines) == 2:
        y0, step = 160, 48
    else:
        y0, step = 148, 36

    for idx, line in enumerate(lines):
        txt = _render_shadow_text(chosen_font, line, (248, 251, 255), shadow_offset=3)
        surface.blit(txt, txt.get_rect(center=(WIDTH // 2, y0 + idx * step)))


def _synthesize_procedural_audio(
    events: list[SoundEvent],
    duration_sec: float,
    output_wav: Path,
) -> Path:
    """Synthesize stereo 48kHz procedural driving synth bed + ducked bounce/thump SFX in NumPy."""
    num_samples = max(SAMPLE_RATE, int(round(duration_sec * SAMPLE_RATE)))
    t_all = np.arange(num_samples, dtype=np.float64) / SAMPLE_RATE

    # ---- 1. Driving 124 BPM dark-synth music bed (zero copyright, deterministic) ----
    bpm = 124.0
    beat_sec = 60.0 / bpm
    eighth_sec = beat_sec * 0.5
    sixteenth_sec = beat_sec * 0.25

    # 4-bar chord roots in A minor (A1, F1, G1, E1)
    bass_roots_hz = (55.00, 43.65, 49.00, 41.20)
    arp_notes_hz = (220.00, 261.63, 329.63, 392.00, 440.00, 392.00, 329.63, 261.63)

    beat_phase = np.mod(t_all, beat_sec)
    eighth_phase = np.mod(t_all, eighth_sec)
    sixteenth_phase = np.mod(t_all, sixteenth_sec)
    bar_idx = (np.floor(t_all / (beat_sec * 4.0)).astype(np.int64)) % len(bass_roots_hz)
    step16_idx = (np.floor(t_all / sixteenth_sec).astype(np.int64)) % len(arp_notes_hz)

    # Tight punchy kick drum on every beat
    kick_freq = 46.0 + 95.0 * np.exp(-34.0 * beat_phase)
    kick_env = np.exp(-16.0 * beat_phase) * np.minimum(1.0, beat_phase / 0.003)
    kick = 0.22 * np.sin(2.0 * np.pi * kick_freq * beat_phase) * kick_env

    # Driving 8th-note synth bassline (warm fundamental + 2nd/3rd harmonics)
    bass_hz = np.array(bass_roots_hz, dtype=np.float64)[bar_idx]
    bass_env = np.exp(-7.5 * eighth_phase) * np.minimum(1.0, eighth_phase / 0.006)
    bass_wave = (
        0.72 * np.sin(2.0 * np.pi * bass_hz * t_all)
        + 0.22 * np.sin(2.0 * np.pi * (bass_hz * 2.0) * t_all)
        + 0.08 * np.sin(2.0 * np.pi * (bass_hz * 3.0) * t_all)
    )
    bass = 0.20 * bass_wave * bass_env

    # Subtle 16th-note arpeggio pluck with stereo width
    arp_hz = np.array(arp_notes_hz, dtype=np.float64)[step16_idx]
    arp_env = np.exp(-18.0 * sixteenth_phase) * np.minimum(1.0, sixteenth_phase / 0.004)
    arp_core = (
        0.75 * np.sin(2.0 * np.pi * arp_hz * t_all)
        + 0.25 * np.sin(2.0 * np.pi * (arp_hz * 2.0) * t_all)
    ) * arp_env
    pan_lfo = 0.5 + 0.32 * np.sin(2.0 * np.pi * 0.45 * t_all)
    bed_left = kick + bass + 0.11 * arp_core * (1.0 - 0.35 * pan_lfo)
    bed_right = kick + bass + 0.11 * arp_core * (0.65 + 0.35 * pan_lfo)

    # ---- 2. Crisp collision SFX + dynamic ducking envelope ----
    sfx_left = np.zeros(num_samples, dtype=np.float64)
    sfx_right = np.zeros(num_samples, dtype=np.float64)
    duck = np.ones(num_samples, dtype=np.float64)

    for ev_idx, ev in enumerate(events):
        if not (
            math.isfinite(ev.time_sec)
            and math.isfinite(ev.freq_hz)
            and math.isfinite(ev.duration_sec)
            and math.isfinite(ev.amplitude)
        ):
            continue
        if ev.freq_hz <= 0.0 or ev.duration_sec <= 0.0 or ev.amplitude <= 0.0:
            continue
        start_idx = int(ev.time_sec * SAMPLE_RATE)
        if start_idx < 0 or start_idx >= num_samples:
            continue
        ev_len = min(int(ev.duration_sec * SAMPLE_RATE), num_samples - start_idx)
        if ev_len <= 8:
            continue
        t = np.arange(ev_len, dtype=np.float64) / SAMPLE_RATE
        if ev.kind == "fanfare":
            # Celebratory bright major-9th swell chord
            env = np.exp(-2.8 * t) * np.minimum(1.0, t / 0.012)
            wave_data = (
                0.38 * np.sin(2.0 * np.pi * ev.freq_hz * t)
                + 0.30 * np.sin(2.0 * np.pi * (ev.freq_hz * 1.25) * t)
                + 0.24 * np.sin(2.0 * np.pi * (ev.freq_hz * 1.5) * t)
                + 0.16 * np.sin(2.0 * np.pi * (ev.freq_hz * 2.0) * t)
            ) * env * ev.amplitude
            pan = 0.5
        elif ev.kind == "tick":
            env = np.exp(-32.0 * t)
            wave_data = np.sin(2.0 * np.pi * ev.freq_hz * t) * env * ev.amplitude
            pan = 0.5
        else:
            # Crisp marimba/pluck hit + tactile low-end impact thump
            pluck_env = np.exp(-15.0 * t) * np.minimum(1.0, t / 0.003)
            pluck = (
                0.66 * np.sin(2.0 * np.pi * ev.freq_hz * t)
                + 0.24 * np.sin(2.0 * np.pi * (ev.freq_hz * 2.0) * t)
                + 0.10 * np.sin(2.0 * np.pi * (ev.freq_hz * 3.98) * t)
            ) * pluck_env
            thump_env = np.exp(-42.0 * t) * np.minimum(1.0, t / 0.002)
            thump = 0.26 * np.sin(2.0 * np.pi * (92.0 * np.exp(-18.0 * t) + 48.0) * t) * thump_env
            wave_data = (pluck + thump) * ev.amplitude
            pan = 0.42 if (ev_idx % 2 == 0) else 0.58

        sfx_left[start_idx : start_idx + ev_len] += wave_data * (1.0 - 0.3 * pan)
        sfx_right[start_idx : start_idx + ev_len] += wave_data * (0.7 + 0.3 * pan)

        # Clean sidechain ducking on the music bed under each collision hit
        duck_len = min(int(0.16 * SAMPLE_RATE), num_samples - start_idx)
        if duck_len > 8:
            td = np.arange(duck_len, dtype=np.float64) / SAMPLE_RATE
            dip = 1.0 - 0.55 * np.exp(-18.0 * td) * np.minimum(1.0, td / 0.005)
            duck[start_idx : start_idx + duck_len] = np.minimum(
                duck[start_idx : start_idx + duck_len], dip
            )

    mix_left = bed_left * duck + sfx_left
    mix_right = bed_right * duck + sfx_right

    # Guard against any non-finite values and apply soft limiter + 8ms edge fades
    np.nan_to_num(mix_left, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.nan_to_num(mix_right, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    mix_left = np.tanh(mix_left * 1.10) * 0.86
    mix_right = np.tanh(mix_right * 1.10) * 0.86

    fade_len = min(int(0.008 * SAMPLE_RATE), num_samples // 4)
    if fade_len > 1:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_len, dtype=np.float64) / fade_len))
        mix_left[:fade_len] *= ramp
        mix_left[-fade_len:] *= ramp[::-1]
        mix_right[:fade_len] *= ramp
        mix_right[-fade_len:] *= ramp[::-1]

    pcm_l = np.clip(np.round(mix_left * 32767.0), -32768, 32767).astype(np.int16)
    pcm_r = np.clip(np.round(mix_right * 32767.0), -32768, 32767).astype(np.int16)
    stereo = np.column_stack((pcm_l, pcm_r)).ravel()

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(stereo.tobytes())
    return output_wav


def _open_ffmpeg_video_pipe(temp_video: Path, resources: ResourceConfig) -> subprocess.Popen:
    cmd: list[str] = []
    if resources.use_nice and shutil.which("nice"):
        cmd.extend(["nice", "-n", str(resources.nice_level)])
    cmd.extend(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            resources.x264_preset,
            "-crf",
            str(resources.x264_crf),
            "-pix_fmt",
            "yuv420p",
            "-threads",
            str(max(1, min(4, resources.local_cpu_slots * 2))),
            str(temp_video),
        ]
    )
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def _close_ffmpeg_video_pipe(proc: subprocess.Popen, *, had_error: bool) -> None:
    """Safely close FFmpeg stdin/stderr, reap child process, and avoid masking prior exceptions."""
    if proc.stdin is not None:
        try:
            proc.stdin.close()
        except OSError:
            pass
    if had_error:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass
        return

    stderr_text = ""
    if proc.stderr is not None:
        try:
            stderr_text = proc.stderr.read().decode("utf-8", errors="replace")
        finally:
            try:
                proc.stderr.close()
            except OSError:
                pass
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg video pipe failed (exit {rc}): {stderr_text.strip()[-1000:]}")


def _mux_video_and_audio(
    temp_video: Path,
    audio_wav: Path,
    output_mp4: Path,
    duration_sec: float,
    resources: ResourceConfig,
) -> None:
    cmd: list[str] = []
    if resources.use_nice and shutil.which("nice"):
        cmd.extend(["nice", "-n", str(resources.nice_level)])
    cmd.extend(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(temp_video),
            "-i",
            str(audio_wav),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "2",
            "-t",
            f"{duration_sec:.3f}",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg mux failed: {proc.stderr.strip()[-1000:]}")


def _simulate_shrinking_ring_escape(
    *,
    seed: int,
    duration_sec: float,
    hook_text: str,
    temp_video: Path,
    resources: ResourceConfig,
    out_meta: dict[str, Any] | None = None,
) -> tuple[list[SoundEvent], str]:
    """Render shrinking_ring_escape format and return (sound_events, outcome_summary)."""
    import pymunk

    pygame = _init_headless_pygame()
    rng = random.Random(seed)
    surface = pygame.Surface((WIDTH, HEIGHT))
    bg_surface = _build_grid_background(pygame, tint_rgb=(9, 13, 25))
    ball_glow = _make_glow_sprite(pygame, (255, 70, 150), 76, peak_intensity=0.58)

    font_cache: dict[int, object] = {}
    font_sm = _load_pygame_font(pygame, 24)
    font_hud = _load_pygame_font(pygame, 32)
    font_payoff = _load_pygame_font(pygame, 48)

    space = pymunk.Space()
    space.gravity = (0.0, 980.0)

    cx, cy = WIDTH / 2.0, HEIGHT * 0.49
    ring_radius = 400.0
    min_radius = 180.0
    base_gap_rad = math.radians(42.0)
    gap_rad = base_gap_rad
    num_arc_segs = 44
    angular_speed = 1.18 if seed % 2 == 0 else -1.18

    ring_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
    ring_body.position = (cx, cy)
    # Start gap at the top so the ball builds genuine bounces before escaping
    ring_body.angle = -math.pi / 2.0
    space.add(ring_body)

    ring_shapes: list[pymunk.Segment] = []

    def _rebuild_ring(radius: float, current_gap_rad: float) -> None:
        nonlocal ring_shapes
        for sh in ring_shapes:
            space.remove(sh)
        ring_shapes = []
        arc_span = 2.0 * math.pi - current_gap_rad
        step = arc_span / num_arc_segs
        for i in range(num_arc_segs):
            a0 = current_gap_rad / 2.0 + i * step
            a1 = a0 + step
            p0 = (radius * math.cos(a0), radius * math.sin(a0))
            p1 = (radius * math.cos(a1), radius * math.sin(a1))
            seg = pymunk.Segment(ring_body, p0, p1, 9.0)
            seg.elasticity = 1.03
            seg.friction = 0.02
            seg.collision_type = 2
            space.add(seg)
            ring_shapes.append(seg)

    _rebuild_ring(ring_radius, gap_rad)

    # Dynamic ball
    ball_radius = 28.0
    ball_mass = 1.0
    ball_body = pymunk.Body(ball_mass, pymunk.moment_for_circle(ball_mass, 0, ball_radius))
    ball_body.position = (cx + rng.uniform(-90, 90), cy - 110 + rng.uniform(-40, 40))
    ball_body.velocity = (rng.choice([-1, 1]) * rng.uniform(220, 340), rng.uniform(-160, 40))
    ball_shape = pymunk.Circle(ball_body, ball_radius)
    ball_shape.elasticity = 1.02
    ball_shape.friction = 0.01
    ball_shape.collision_type = 1
    space.add(ball_body, ball_shape)

    bounces = 0
    ring_flash = 0.0
    shake_frames = 0
    shake_xy = (0, 0)
    escaped_at: float | None = None
    last_bounce_t = -1.0
    current_t = 0.0
    events: list[SoundEvent] = []
    trail: list[tuple[int, int]] = []
    # Spark format: [x, y, vx, vy, life, prev_x, prev_y, r, g, b]
    particles: list[list[float]] = []

    def _spawn_sparks(
        sx: float,
        sy: float,
        count: int,
        speed_lo: float,
        speed_hi: float,
        rgb: tuple[int, int, int],
    ) -> None:
        for _ in range(count):
            ang = rng.uniform(0.0, 2.0 * math.pi)
            pspd = rng.uniform(speed_lo, speed_hi)
            particles.append(
                [sx, sy, math.cos(ang) * pspd, math.sin(ang) * pspd, 1.0, sx, sy, float(rgb[0]), float(rgb[1]), float(rgb[2])]
            )

    def _on_bounce(_arbiter, _space, _data) -> None:
        nonlocal bounces, ring_flash, last_bounce_t, ring_radius, shake_frames, shake_xy
        if current_t - last_bounce_t < 0.06:
            return
        last_bounce_t = current_t
        bounces += 1
        ring_flash = 1.0
        shake_frames = 2
        shake_xy = (rng.randint(-5, 5), rng.randint(-5, 5))
        # Progressive shrink on every bounce down to min_radius
        shrink_step = 3.0 if duration_sec <= 15.0 else 2.6
        ring_radius = max(min_radius, ring_radius - shrink_step)
        freq = PENTATONIC_HZ[(bounces - 1) % len(PENTATONIC_HZ)]
        events.append(SoundEvent(time_sec=current_t, freq_hz=freq, duration_sec=0.17, amplitude=0.56))
        # Clamp max speed so physics stays stable
        vx, vy = ball_body.velocity
        spd = math.hypot(vx, vy)
        if spd > 1350.0:
            scale = 1350.0 / spd
            ball_body.velocity = (vx * scale, vy * scale)
        bx, by = ball_body.position
        _spawn_sparks(bx, by, 10, 120.0, 360.0, (255, 230, 95))

    # pymunk 7 uses space.on_collision; fall back cleanly if older pymunk 6 API
    if hasattr(space, "on_collision"):
        space.on_collision(1, 2, post_solve=_on_bounce)
    else:
        h = space.add_collision_handler(1, 2)
        h.post_solve = _on_bounce

    total_frames = int(round(duration_sec * FPS))
    min_stop_frames = int(round(min(duration_sec, 5.5) * FPS))
    stop_frame = total_frames
    frames_written = 0
    dt = 1.0 / FPS
    substeps = 4
    prev_built_radius = ring_radius
    prev_built_gap = gap_rad

    proc = _open_ffmpeg_video_pipe(temp_video, resources)
    assert proc.stdin is not None
    had_error = False
    try:
        for frame_idx in range(total_frames):
            if frame_idx >= stop_frame:
                break
            current_t = frame_idx * dt

            # Gradually widen gap in the final 45% of the budget so long runs build to a real escape
            if escaped_at is None and duration_sec > 12.0 and current_t > duration_sec * 0.55:
                prog = min(1.0, (current_t - duration_sec * 0.55) / (duration_sec * 0.35))
                gap_rad = base_gap_rad + math.radians(24.0) * prog

            # Rotate ring & rebuild if radius or gap changed noticeably
            ring_body.angle += angular_speed * dt
            if escaped_at is None and (
                abs(ring_radius - prev_built_radius) >= 3.0 or abs(gap_rad - prev_built_gap) >= 0.04
            ):
                _rebuild_ring(ring_radius, gap_rad)
                prev_built_radius = ring_radius
                prev_built_gap = gap_rad

            for _ in range(substeps):
                space.step(dt / substeps)

            bx, by = ball_body.position
            dist_from_center = math.hypot(bx - cx, by - cy)
            if escaped_at is None and dist_from_center > ring_radius + ball_radius + 24.0:
                escaped_at = current_t
                shake_frames = 3
                shake_xy = (rng.randint(-7, 7), rng.randint(-7, 7))
                events.append(
                    SoundEvent(time_sec=current_t, freq_hz=523.25, duration_sec=0.85, amplitude=0.72, kind="fanfare")
                )
                _spawn_sparks(bx, by, 44, 150.0, 560.0, (90, 255, 195))
                _spawn_sparks(bx, by, 24, 100.0, 420.0, (255, 235, 100))
                stop_frame = min(
                    total_frames,
                    max(min_stop_frames, frame_idx + int(round(POST_CLIMAX_HOLD_SEC * FPS))),
                )

            # Keep escaped ball strictly inside visible safe viewport borders (never pinned off-screen)
            if escaped_at is not None:
                min_x = ball_radius + 28.0
                max_x = WIDTH - ball_radius - 28.0
                min_y = 355.0 + ball_radius
                max_y = 1365.0 - ball_radius
                vx, vy = ball_body.velocity
                clamped_x, clamped_y = bx, by
                if clamped_x < min_x:
                    clamped_x = min_x
                    vx = max(210.0, abs(vx) * 0.90)
                elif clamped_x > max_x:
                    clamped_x = max_x
                    vx = -max(210.0, abs(vx) * 0.90)
                if clamped_y < min_y:
                    clamped_y = min_y
                    vy = abs(vy) * 0.88
                elif clamped_y > max_y:
                    clamped_y = max_y
                    vy = -max(300.0, abs(vy) * 0.88)
                if clamped_x != bx or clamped_y != by:
                    ball_body.position = (clamped_x, clamped_y)
                    ball_body.velocity = (vx, vy)
                    bx, by = clamped_x, clamped_y
                    _spawn_sparks(bx, by, 8, 90.0, 280.0, (120, 255, 210))
                elif frame_idx % 8 == 0:
                    _spawn_sparks(bx, by, 5, 80.0, 240.0, (255, 120, 185))

            trail.append((int(bx), int(by)))
            if len(trail) > 28:
                trail.pop(0)

            # Impact screen-shake offset (arena elements only; hook card stays locked)
            if shake_frames > 0:
                ox, oy = shake_xy
                shake_frames -= 1
            else:
                ox, oy = 0, 0

            # ---- Render Frame ----
            surface.blit(bg_surface, (0, 0))
            # Subtle pulsing concentric guide rings
            pulse_r = int(4 * math.sin(current_t * 4.0))
            for r_bg in (210, 325, 435):
                pygame.draw.circle(surface, (22, 32, 56), (int(cx) + ox, int(cy) + oy), r_bg + pulse_r, width=2)

            # Draw layered glowing neon ring segments
            ring_rgb = (
                min(255, int(10 + 245 * ring_flash)),
                min(255, int(222 + 33 * ring_flash)),
                255,
            )
            ring_glow_rgb = (
                min(255, int(0 + 110 * ring_flash)),
                min(255, int(115 + 70 * ring_flash)),
                175,
            )
            ring_flash = max(0.0, ring_flash - 0.12)
            for seg in ring_shapes:
                p0 = ring_body.local_to_world(seg.a)
                p1 = ring_body.local_to_world(seg.b)
                q0 = (int(p0.x) + ox, int(p0.y) + oy)
                q1 = (int(p1.x) + ox, int(p1.y) + oy)
                pygame.draw.line(surface, ring_glow_rgb, q0, q1, 24)
                pygame.draw.line(surface, ring_rgb, q0, q1, 13)
                pygame.draw.line(surface, (225, 250, 255), q0, q1, 3)

            # Fading neon motion trail
            n_trail = len(trail)
            for i, (tx, ty) in enumerate(trail):
                ratio = (i + 1) / float(n_trail)
                rad = max(3, int(ball_radius * (ratio ** 1.15) * 0.88))
                col = (
                    int(95 + 160 * ratio),
                    int(28 + 65 * (ratio ** 1.3)),
                    int(130 + 60 * ratio),
                )
                pygame.draw.circle(surface, col, (tx + ox, ty + oy), rad)

            # Soft radial glow sprite + glowing ball core
            bx_i, by_i = int(bx) + ox, int(by) + oy
            surface.blit(
                ball_glow,
                (bx_i - ball_glow.get_width() // 2, by_i - ball_glow.get_height() // 2),
                special_flags=pygame.BLEND_RGB_ADD,
            )
            pygame.draw.circle(surface, (255, 72, 142), (bx_i, by_i), int(ball_radius))
            pygame.draw.circle(surface, (255, 160, 200), (bx_i, by_i), int(ball_radius - 6), width=3)
            pygame.draw.circle(surface, (255, 235, 245), (bx_i - 8, by_i - 8), 8)

            # Update & draw directional burst sparks
            alive_particles: list[list[float]] = []
            for p in particles:
                p[5], p[6] = p[0], p[1]
                p[0] += p[2] * dt
                p[1] += p[3] * dt
                p[3] += 420.0 * dt
                p[2] *= 0.96
                p[4] -= dt * 1.9
                if p[4] > 0.0:
                    alive_particles.append(p)
                    life = p[4]
                    col = (int(p[7] * life), int(p[8] * life), int(p[9] * life))
                    pygame.draw.line(
                        surface,
                        col,
                        (int(p[5]) + ox, int(p[6]) + oy),
                        (int(p[0]) + ox, int(p[1]) + oy),
                        max(2, int(4 * life)),
                    )
                    pygame.draw.circle(surface, col, (int(p[0]) + ox, int(p[1]) + oy), max(2, int(5 * life)))
            particles = alive_particles

            # Top hook card
            _draw_hook_card(
                pygame, surface, font_cache, font_sm,
                hook_text=hook_text,
                subtitle_badge="PHYSICS CHALLENGE",
                accent_rgb=(0, 220, 255),
            )

            # Live HUD pill
            hud_pill = pygame.Rect(110, 280, WIDTH - 220, 48)
            pygame.draw.rect(surface, (15, 21, 38), hud_pill, border_radius=14)
            pygame.draw.rect(surface, (36, 52, 84), hud_pill, width=2, border_radius=14)
            rem = max(0.0, duration_sec - current_t)
            hud_text = f"BOUNCES: {bounces:02d}   |   TIME: {rem:04.1f}s"
            hud_surf = _render_shadow_text(font_hud, hud_text, (226, 240, 255), shadow_offset=2)
            surface.blit(hud_surf, hud_surf.get_rect(center=hud_pill.center))

            # Payoff banner positioned cleanly below ring and above TikTok/IG/Shorts bottom safe zone (y<=1520)
            if escaped_at is not None:
                pulse = 0.5 + 0.5 * math.sin((current_t - escaped_at) * 14.0)
                border_col = (int(16 + 90 * pulse), min(255, int(220 + 35 * pulse)), int(140 + 60 * pulse))
                banner_rect = pygame.Rect(92, 1390, WIDTH - 184, 118)
                pygame.draw.rect(surface, (12, 38, 28), banner_rect, border_radius=24)
                pygame.draw.rect(surface, border_col, banner_rect, width=5, border_radius=24)
                pay_txt = _render_shadow_text(font_payoff, f"ESCAPED IN {escaped_at:.1f}s!", (160, 255, 210), 3)
                surface.blit(pay_txt, pay_txt.get_rect(center=banner_rect.center))
            elif rem <= 2.2:
                banner_rect = pygame.Rect(92, 1390, WIDTH - 184, 118)
                pygame.draw.rect(surface, (44, 14, 24), banner_rect, border_radius=24)
                pygame.draw.rect(surface, (255, 75, 110), banner_rect, width=5, border_radius=24)
                pay_txt = _render_shadow_text(font_payoff, f"TRAPPED! {bounces} BOUNCES", (255, 200, 215), 3)
                surface.blit(pay_txt, pay_txt.get_rect(center=banner_rect.center))

            proc.stdin.write(pygame.image.tobytes(surface, "RGB"))
            frames_written += 1
    except BaseException:
        had_error = True
        raise
    finally:
        _close_ffmpeg_video_pipe(proc, had_error=had_error)

    actual_duration_sec = round(max(1.0, frames_written / float(FPS)), 3)
    if out_meta is not None:
        out_meta["actual_duration_sec"] = actual_duration_sec
        out_meta["climax_at_sec"] = escaped_at

    outcome = f"Escaped at {escaped_at:.1f}s after {bounces} bounces" if escaped_at else f"Stayed trapped ({bounces} bounces)"
    return events, outcome


def _simulate_marble_survival_race(
    *,
    seed: int,
    duration_sec: float,
    hook_text: str,
    temp_video: Path,
    resources: ResourceConfig,
    out_meta: dict[str, Any] | None = None,
) -> tuple[list[SoundEvent], str]:
    """Render marble_survival_race format and return (sound_events, outcome_summary)."""
    import pymunk

    pygame = _init_headless_pygame()
    rng = random.Random(seed)
    surface = pygame.Surface((WIDTH, HEIGHT))
    bg_surface = _build_grid_background(pygame, tint_rgb=(11, 14, 28))

    font_cache: dict[int, object] = {}
    font_sm = _load_pygame_font(pygame, 24)
    font_hud_lg = _load_pygame_font(pygame, 26)
    font_hud_sm = _load_pygame_font(pygame, 22)
    font_payoff = _load_pygame_font(pygame, 48)

    space = pymunk.Space()
    # Tuned gravity + dense obstacle course so races build real lead changes and last ~10-24s
    space.gravity = (0.0, 340.0)

    arena_top = 324
    arena_bottom = 1370
    finish_y = 1295.0

    # Outer walls (kept cleanly above winner banner & platform bottom safe margin)
    wall_segments = [
        ((55, arena_top), (55, arena_bottom)),
        ((WIDTH - 55, arena_top), (WIDTH - 55, arena_bottom)),
        ((55, arena_bottom), (WIDTH - 55, arena_bottom)),
    ]
    for a, b in wall_segments:
        s = pymunk.Segment(space.static_body, a, b, 10.0)
        s.elasticity = 0.86
        s.friction = 0.05
        s.collision_type = 2
        space.add(s)

    # Plinko peg rows (7 staggered rows inside arena for richer suspense)
    pegs: list[tuple[int, int]] = []
    for row_idx, y_pos in enumerate(range(435, 1225, 130)):
        cols = 7 if row_idx % 2 == 0 else 6
        margin_x = 140 if cols == 7 else 205
        spacing = (WIDTH - 2 * margin_x) / max(1, cols - 1)
        for c in range(cols):
            px = int(margin_x + c * spacing)
            pegs.append((px, y_pos))
            pin = pymunk.Circle(space.static_body, 15.0, (px, y_pos))
            pin.elasticity = 0.94
            pin.friction = 0.04
            pin.collision_type = 2
            space.add(pin)

    # Rotating obstacle spinners positioned between peg rows
    spinners: list[tuple[pymunk.Body, pymunk.Segment, float]] = []
    spinner_specs = [
        (310, 500, 105, 1.9),
        (770, 500, 105, -1.9),
        (540, 760, 150, 1.6),
        (290, 890, 110, -2.1),
        (790, 890, 110, 2.1),
        (540, 1150, 135, -1.8),
    ]
    for sx, sy, half_len, omega in spinner_specs:
        sb = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        sb.position = (sx, sy)
        seg = pymunk.Segment(sb, (-half_len, 0), (half_len, 0), 11.0)
        seg.elasticity = 0.96
        seg.friction = 0.05
        seg.collision_type = 2
        space.add(sb, seg)
        spinners.append((sb, seg, omega))

    # 6 vibrant marbles + precomputed radial glow sprites
    marble_specs = [
        ("CRIMSON", (255, 65, 95)),
        ("CYAN", (0, 218, 255)),
        ("GOLD", (255, 200, 0)),
        ("EMERALD", (24, 224, 140)),
        ("VIOLET", (185, 105, 255)),
        ("CORAL", (255, 130, 55)),
    ]
    rng.shuffle(marble_specs)
    glow_sprites = {name: _make_glow_sprite(pygame, rgb, 58, peak_intensity=0.50) for name, rgb in marble_specs}
    marbles: list[dict] = []
    for i, (name, rgb) in enumerate(marble_specs):
        mb = pymunk.Body(1.0, pymunk.moment_for_circle(1.0, 0, 24.0))
        mb.position = (190 + i * 140 + rng.uniform(-12, 12), 362 + rng.uniform(-8, 8))
        mb.velocity = (rng.uniform(-45, 45), rng.uniform(10, 50))
        ms = pymunk.Circle(mb, 24.0)
        ms.elasticity = 0.89
        ms.friction = 0.03
        ms.collision_type = 1
        space.add(mb, ms)
        marbles.append({"name": name, "rgb": rgb, "body": mb, "finished_at": None, "trail": []})

    events: list[SoundEvent] = []
    particles: list[list[float]] = []
    current_t = 0.0
    last_ping_t = -1.0
    ping_idx = 0
    shake_frames = 0
    shake_xy = (0, 0)
    winner_name: str | None = None
    winner_at: float | None = None

    def _spawn_sparks(
        sx: float,
        sy: float,
        count: int,
        speed_lo: float,
        speed_hi: float,
        rgb: tuple[int, int, int],
    ) -> None:
        for _ in range(count):
            ang = rng.uniform(0.0, 2.0 * math.pi)
            pspd = rng.uniform(speed_lo, speed_hi)
            particles.append(
                [sx, sy, math.cos(ang) * pspd, math.sin(ang) * pspd, 1.0, sx, sy, float(rgb[0]), float(rgb[1]), float(rgb[2])]
            )

    def _on_hit(arbiter, _space, _data) -> None:
        nonlocal last_ping_t, ping_idx, shake_frames, shake_xy
        if current_t - last_ping_t < 0.075:
            return
        last_ping_t = current_t
        freq = PENTATONIC_HZ[ping_idx % len(PENTATONIC_HZ)]
        ping_idx += 1
        events.append(SoundEvent(time_sec=current_t, freq_hz=freq, duration_sec=0.12, amplitude=0.40))
        shake_frames = 2
        shake_xy = (rng.randint(-3, 3), rng.randint(-3, 3))
        if arbiter.contact_point_set.points:
            cp = arbiter.contact_point_set.points[0].point_a
            _spawn_sparks(float(cp.x), float(cp.y), 4, 70.0, 210.0, (255, 220, 120))

    if hasattr(space, "on_collision"):
        space.on_collision(1, 2, post_solve=_on_hit)
    else:
        h = space.add_collision_handler(1, 2)
        h.post_solve = _on_hit

    total_frames = int(round(duration_sec * FPS))
    min_stop_frames = int(round(min(duration_sec, 5.5) * FPS))
    stop_frame = total_frames
    frames_written = 0
    dt = 1.0 / FPS
    substeps = 4
    ranked = marbles

    proc = _open_ffmpeg_video_pipe(temp_video, resources)
    assert proc.stdin is not None
    had_error = False
    try:
        for frame_idx in range(total_frames):
            if frame_idx >= stop_frame:
                break
            current_t = frame_idx * dt
            for sb, _seg, omega in spinners:
                sb.angle += omega * dt

            for _ in range(substeps):
                space.step(dt / substeps)

            # Check finishes & anti-stall nudge
            for m in marbles:
                bx, by = m["body"].position
                if m["finished_at"] is None and by >= finish_y:
                    m["finished_at"] = current_t
                    if winner_name is None:
                        winner_name = m["name"]
                        winner_at = current_t
                        shake_frames = 3
                        shake_xy = (rng.randint(-6, 6), rng.randint(-6, 6))
                        events.append(
                            SoundEvent(time_sec=current_t, freq_hz=587.33, duration_sec=0.90, amplitude=0.72, kind="fanfare")
                        )
                        _spawn_sparks(bx, by, 42, 140.0, 520.0, m["rgb"])
                        _spawn_sparks(bx, by, 20, 100.0, 380.0, (255, 245, 160))
                        stop_frame = min(
                            total_frames,
                            max(min_stop_frames, frame_idx + int(round(POST_CLIMAX_HOLD_SEC * FPS))),
                        )
                elif m["finished_at"] is None:
                    # Prevent any marble getting permanently balanced on a pin
                    vx, vy = m["body"].velocity
                    if abs(vx) < 10.0 and abs(vy) < 10.0:
                        m["body"].velocity = (rng.choice([-95.0, 95.0]), 65.0)

                m["trail"].append((int(bx), int(by)))
                if len(m["trail"]) > 16:
                    m["trail"].pop(0)

            # Periodic celebratory sparks during post-winner hold
            if winner_at is not None and frame_idx % 8 == 0:
                lead_m = next((m for m in marbles if m["name"] == winner_name), marbles[0])
                lx, ly = lead_m["body"].position
                _spawn_sparks(float(lx), float(ly) - 10.0, 8, 90.0, 260.0, lead_m["rgb"])

            # Rank marbles by finish time then vertical progress
            ranked = sorted(
                marbles,
                key=lambda m: (
                    0 if m["finished_at"] is not None else 1,
                    m["finished_at"] if m["finished_at"] is not None else -m["body"].position.y,
                ),
            )
            leader = ranked[0]

            if shake_frames > 0:
                ox, oy = shake_xy
                shake_frames -= 1
            else:
                ox, oy = 0, 0

            # ---- Render Frame ----
            surface.blit(bg_surface, (0, 0))
            # Course arena border
            pygame.draw.rect(
                surface,
                (34, 46, 78),
                pygame.Rect(55 + ox, arena_top + oy, WIDTH - 110, arena_bottom - arena_top),
                width=4,
                border_radius=18,
            )

            # Finish line checkered strip
            for sq_i, x_sq in enumerate(range(60, WIDTH - 70, 32)):
                col = (245, 248, 255) if sq_i % 2 == 0 else (28, 34, 52)
                pygame.draw.rect(surface, col, pygame.Rect(x_sq + ox, int(finish_y) + oy, 32, 18))

            # Draw pegs with subtle metallic rim
            for px, py in pegs:
                pygame.draw.circle(surface, (60, 76, 118), (px + ox, py + oy), 17)
                pygame.draw.circle(surface, (118, 140, 190), (px + ox, py + oy), 14)
                pygame.draw.circle(surface, (215, 232, 255), (px - 4 + ox, py - 4 + oy), 4)

            # Draw rotating neon spinners
            for sb, seg, _omega in spinners:
                p0 = sb.local_to_world(seg.a)
                p1 = sb.local_to_world(seg.b)
                q0 = (int(p0.x) + ox, int(p0.y) + oy)
                q1 = (int(p1.x) + ox, int(p1.y) + oy)
                pygame.draw.line(surface, (145, 82, 0), q0, q1, 24)
                pygame.draw.line(surface, (255, 178, 20), q0, q1, 15)
                pygame.draw.line(surface, (255, 238, 170), q0, q1, 4)
                pygame.draw.circle(surface, (255, 245, 200), (int(sb.position.x) + ox, int(sb.position.y) + oy), 11)

            # Draw marbles + fading neon trails + radial glow
            for m in marbles:
                rgb = m["rgb"]
                t_len = len(m["trail"])
                for ti, (tx, ty) in enumerate(m["trail"]):
                    ratio = (ti + 1) / float(t_len)
                    pygame.draw.circle(
                        surface,
                        (int(rgb[0] * ratio * 0.65), int(rgb[1] * ratio * 0.65), int(rgb[2] * ratio * 0.65)),
                        (tx + ox, ty + oy),
                        max(3, int(20 * (ratio ** 1.15))),
                    )
                mx, my = int(m["body"].position.x) + ox, int(m["body"].position.y) + oy
                gs = glow_sprites[m["name"]]
                surface.blit(
                    gs,
                    (mx - gs.get_width() // 2, my - gs.get_height() // 2),
                    special_flags=pygame.BLEND_RGB_ADD,
                )
                pygame.draw.circle(surface, rgb, (mx, my), 24)
                pygame.draw.circle(surface, (255, 255, 255), (mx - 6, my - 6), 6)
                if m is leader:
                    ring_r = 30 + int(2 * math.sin(current_t * 10.0))
                    pygame.draw.circle(surface, (255, 255, 255), (mx, my), ring_r, width=3)

            # Update & draw burst sparks
            alive_particles: list[list[float]] = []
            for p in particles:
                p[5], p[6] = p[0], p[1]
                p[0] += p[2] * dt
                p[1] += p[3] * dt
                p[3] += 360.0 * dt
                p[2] *= 0.96
                p[4] -= dt * 2.0
                if p[4] > 0.0:
                    alive_particles.append(p)
                    life = p[4]
                    col = (int(p[7] * life), int(p[8] * life), int(p[9] * life))
                    pygame.draw.line(
                        surface,
                        col,
                        (int(p[5]) + ox, int(p[6]) + oy),
                        (int(p[0]) + ox, int(p[1]) + oy),
                        max(2, int(4 * life)),
                    )
            particles = alive_particles

            # Top hook card
            _draw_hook_card(
                pygame, surface, font_cache, font_sm,
                hook_text=hook_text,
                subtitle_badge="MARBLE SURVIVAL RACE",
                accent_rgb=(255, 196, 0),
            )

            # Live leader HUD strip (auto-fitted cleanly inside bar with padding)
            hud_bar = pygame.Rect(60, 270, WIDTH - 120, 44)
            pygame.draw.rect(surface, (16, 22, 38), hud_bar, border_radius=12)
            pygame.draw.rect(surface, (36, 48, 78), hud_bar, width=2, border_radius=12)
            hud_str = f"LEADER: {leader['name']}  |  2ND: {ranked[1]['name']}  |  3RD: {ranked[2]['name']}"
            hud_font = font_hud_lg if font_hud_lg.size(hud_str)[0] <= hud_bar.width - 40 else font_hud_sm
            lead_txt = _render_shadow_text(hud_font, hud_str, leader["rgb"], shadow_offset=2)
            surface.blit(lead_txt, lead_txt.get_rect(center=hud_bar.center))

            # Winner reveal banner cleanly below finish chute & arena, strictly above platform bottom safe zone (y<=1520)
            if winner_name is not None or current_t >= duration_sec - 2.0:
                win_label = winner_name or leader["name"]
                pulse = 0.5 + 0.5 * math.sin(current_t * 14.0)
                lrgb = leader["rgb"]
                bcol = (
                    min(255, int(lrgb[0] * (0.75 + 0.25 * pulse))),
                    min(255, int(lrgb[1] * (0.75 + 0.25 * pulse))),
                    min(255, int(lrgb[2] * (0.75 + 0.25 * pulse))),
                )
                banner_rect = pygame.Rect(92, 1390, WIDTH - 184, 118)
                pygame.draw.rect(surface, (14, 20, 36), banner_rect, border_radius=24)
                pygame.draw.rect(surface, bcol, banner_rect, width=6, border_radius=24)
                w_txt = _render_shadow_text(font_payoff, f"WINNER: {win_label}!", lrgb, shadow_offset=3)
                surface.blit(w_txt, w_txt.get_rect(center=banner_rect.center))

            proc.stdin.write(pygame.image.tobytes(surface, "RGB"))
            frames_written += 1
    except BaseException:
        had_error = True
        raise
    finally:
        _close_ffmpeg_video_pipe(proc, had_error=had_error)

    actual_duration_sec = round(max(1.0, frames_written / float(FPS)), 3)
    if out_meta is not None:
        out_meta["actual_duration_sec"] = actual_duration_sec
        out_meta["climax_at_sec"] = winner_at

    final_winner = winner_name or ranked[0]["name"]
    return events, f"Winner: {final_winner}"


def generate_physics_video(
    *,
    physics_format: PhysicsFormat,
    seed: int = 42,
    duration_sec: float = 35.0,
    hook_text: str | None = None,
    platform: Platform = Platform.YOUTUBE_SHORTS,
    output_root: Path = Path("output"),
    resources: ResourceConfig | None = None,
    run_id: str | None = None,
) -> tuple[RunManifest, Path]:
    """Generate a deterministic 1080x1920 2D physics challenge video ($0 AI tokens), run QA, and write manifest.json."""
    if not math.isfinite(duration_sec) or duration_sec < 5.0 or duration_sec > 180.0:
        raise ValueError(
            f"duration_sec must be between 5.0 and 180.0 seconds (got {duration_sec})."
        )
    if physics_format not in ("shrinking_ring_escape", "marble_survival_race"):
        raise ValueError(f"Unsupported physics format: {physics_format}")

    res_cfg = resources or ResourceConfig()
    # Validate CampaignConfig bounds up front so invalid parameters fail before rendering
    max_bound = max(10.0, min(180.0, duration_sec + 2.0))
    min_bound = max(5.0, min(max_bound - 1.0, duration_sec - 2.0))
    campaign = CampaignConfig(
        campaign_name=f"engine_c_{physics_format}",
        platform=platform,
        min_clip_duration_sec=min_bound,
        max_clip_duration_sec=max_bound,
        framing_mode=FramingMode.PODCAST_CENTER,
        num_clips=1,
        variants_per_clip=1,
        required_hashtags=["#physics", "#satisfying", "#shorts"],
        required_disclosures=[],
        resources=res_cfg,
    )

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    resolved_run_id = run_id or f"{ts}_physics_{physics_format}_s{seed}_{uuid4().hex[:6]}"

    run_dir = Path(output_root).resolve() / resolved_run_id
    work_dir = run_dir / "_work"
    videos_dir = run_dir / "videos"
    work_dir.mkdir(parents=True, exist_ok=True)
    videos_dir.mkdir(parents=True, exist_ok=True)

    default_hook = (
        f"Can the ball escape in {int(round(duration_sec))} seconds?"
        if physics_format == "shrinking_ring_escape"
        else "Which marble survives the obstacle race?"
    )
    resolved_hook = _sanitize_text(hook_text or default_hook) or default_hook

    video_id = f"{physics_format}_seed{seed}"
    temp_video = work_dir / f"{video_id}_video_only.mp4"
    audio_wav = work_dir / f"{video_id}_audio.wav"
    output_mp4 = videos_dir / f"{video_id}.mp4"

    t0 = time.perf_counter()
    sim_meta: dict[str, Any] = {}
    try:
        if physics_format == "shrinking_ring_escape":
            events, outcome = _simulate_shrinking_ring_escape(
                seed=seed,
                duration_sec=duration_sec,
                hook_text=resolved_hook,
                temp_video=temp_video,
                resources=res_cfg,
                out_meta=sim_meta,
            )
        else:
            events, outcome = _simulate_marble_survival_race(
                seed=seed,
                duration_sec=duration_sec,
                hook_text=resolved_hook,
                temp_video=temp_video,
                resources=res_cfg,
                out_meta=sim_meta,
            )

        actual_duration_sec = float(sim_meta.get("actual_duration_sec", duration_sec))
        _synthesize_procedural_audio(events, actual_duration_sec, audio_wav)
        _mux_video_and_audio(temp_video, audio_wav, output_mp4, actual_duration_sec, res_cfg)
    except BaseException:
        # Never leave partial/corrupted outputs behind on error
        output_mp4.unlink(missing_ok=True)
        audio_wav.unlink(missing_ok=True)
        raise
    finally:
        temp_video.unlink(missing_ok=True)

    elapsed = round(time.perf_counter() - t0, 3)

    # Align campaign duration bounds to actual trimmed duration (auto-ended ~1.8s after climax)
    actual_max = max(10.0, min(180.0, actual_duration_sec + 2.0))
    actual_min = max(5.0, min(actual_max - 1.0, actual_duration_sec - 2.0))
    campaign = campaign.model_copy(
        update={
            "min_clip_duration_sec": actual_min,
            "max_clip_duration_sec": actual_max,
        }
    )

    qa_res = run_qa_checks(output_mp4, campaign)
    file_size = output_mp4.stat().st_size if output_mp4.exists() else 0

    record = RenderedVideoRecord(
        video_id=video_id,
        clip_index=1,
        variant_index=1,
        hook_style=physics_format,
        hook_banner_text=resolved_hook,
        opening_sfx="procedural_synth",
        visual_variation=f"seed_{seed}",
        start_sec=0.0,
        end_sec=actual_duration_sec,
        duration_sec=actual_duration_sec,
        title=f"{resolved_hook} #Shorts",
        caption=f"{resolved_hook} ({outcome}) #physics #satisfying #shorts",
        hashtags=["#physics", "#satisfying", "#shorts"],
        output_path=str(output_mp4),
        subtitle_path="",
        encoder_used="libx264",
        render_duration_sec=elapsed,
        file_size_bytes=file_size,
        qa=qa_res,
    )

    zero_llm = LLMUsage(
        provider="none",
        model="procedural_physics_2d",
        input_tokens=0,
        output_tokens=0,
        cached_tokens=0,
        total_tokens=0,
        cost_usd=0.0,
        latency_sec=0.0,
    )

    manifest = build_run_manifest(
        run_id=resolved_run_id,
        input_source=f"physics:{physics_format}:seed={seed}",
        resolved_video_path=output_mp4.resolve(),
        transcript_source="none_procedural",
        transcription_cost_usd=0.0,
        renderer_name=f"engine_c_physics_2d:{physics_format}",
        campaign=campaign,
        llm_usage=zero_llm,
        videos=[record],
        dry_run=False,
    )
    manifest_path = write_manifest(manifest, run_dir / "manifest.json")
    return manifest, manifest_path
