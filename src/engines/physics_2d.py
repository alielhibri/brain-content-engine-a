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
from typing import Literal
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


def _draw_hook_card(
    pygame,
    surface,
    font_cache: dict[int, object],
    font_sm,
    hook_text: str,
    subtitle_badge: str,
    accent_rgb: tuple[int, int, int],
) -> None:
    card_rect = pygame.Rect(60, 68, WIDTH - 120, 192)
    pygame.draw.rect(surface, (16, 20, 34), card_rect, border_radius=26)
    pygame.draw.rect(surface, accent_rgb, card_rect, width=5, border_radius=26)

    clean_badge = _sanitize_text(subtitle_badge).upper() or "PHYSICS CHALLENGE"
    badge_surf = font_sm.render(clean_badge, True, (12, 16, 24))
    badge_w = min(card_rect.width - 40, badge_surf.get_width() + 36)
    badge_rect = pygame.Rect((WIDTH - badge_w) // 2, 82, badge_w, 36)
    pygame.draw.rect(surface, accent_rgb, badge_rect, border_radius=14)
    surface.blit(badge_surf, badge_surf.get_rect(center=badge_rect.center))

    clean_hook = _sanitize_text(hook_text).upper() or "PHYSICS CHALLENGE"
    max_text_w = card_rect.width - 72
    chosen_font = None
    lines: list[str] = []
    for size, wrap_w, max_lines in ((40, 26, 2), (34, 32, 2), (28, 38, 3), (24, 46, 3)):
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
        cand = textwrap.wrap(clean_hook, width=46, break_long_words=True)[:3]
        if cand:
            cand[-1] = _truncate_pygame_line(chosen_font, cand[-1], max_text_w)
            lines = cand
        else:
            lines = ["PHYSICS CHALLENGE"]

    if len(lines) == 1:
        y0, step = 186, 0
    elif len(lines) == 2:
        y0, step = 160, 48
    else:
        y0, step = 148, 36

    for idx, line in enumerate(lines):
        txt = chosen_font.render(line, True, (248, 250, 255))
        surface.blit(txt, txt.get_rect(center=(WIDTH // 2, y0 + idx * step)))


def _synthesize_procedural_audio(
    events: list[SoundEvent],
    duration_sec: float,
    output_wav: Path,
) -> Path:
    """Synthesize crisp stereo 48kHz procedural bounce + fanfare audio in NumPy."""
    num_samples = max(SAMPLE_RATE, int(round(duration_sec * SAMPLE_RATE)))
    mix = np.zeros(num_samples, dtype=np.float64)

    # Subtle rhythmic low-energy ambient pulse so quiet stretches never drop to digital silence
    t_all = np.arange(num_samples, dtype=np.float64) / SAMPLE_RATE
    pulse_env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 2.0 * t_all)
    mix += 0.045 * pulse_env * np.sin(2.0 * np.pi * 110.0 * t_all)

    for ev in events:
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
            # Major triad celebratory chord
            env = np.exp(-3.2 * t) * np.minimum(1.0, t / 0.015)
            wave_data = (
                0.45 * np.sin(2.0 * np.pi * ev.freq_hz * t)
                + 0.35 * np.sin(2.0 * np.pi * (ev.freq_hz * 1.25) * t)
                + 0.30 * np.sin(2.0 * np.pi * (ev.freq_hz * 1.5) * t)
            ) * env * ev.amplitude
        elif ev.kind == "tick":
            env = np.exp(-28.0 * t)
            wave_data = np.sin(2.0 * np.pi * ev.freq_hz * t) * env * ev.amplitude
        else:
            # Crisp harmonic bounce pluck
            env = np.exp(-16.0 * t) * np.minimum(1.0, t / 0.004)
            wave_data = (
                0.70 * np.sin(2.0 * np.pi * ev.freq_hz * t)
                + 0.25 * np.sin(2.0 * np.pi * (ev.freq_hz * 2.0) * t)
                + 0.10 * np.sin(2.0 * np.pi * (ev.freq_hz * 3.0) * t)
            ) * env * ev.amplitude
        mix[start_idx : start_idx + ev_len] += wave_data

    # Guard against any non-finite values and apply soft limiter + 5ms edge fades
    np.nan_to_num(mix, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    mix = np.tanh(mix * 1.15) * 0.88
    fade_len = min(int(0.005 * SAMPLE_RATE), num_samples // 4)
    if fade_len > 1:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_len, dtype=np.float64) / fade_len))
        mix[:fade_len] *= ramp
        mix[-fade_len:] *= ramp[::-1]

    pcm = np.clip(np.round(mix * 32767.0), -32768, 32767).astype(np.int16)
    stereo = np.column_stack((pcm, pcm)).ravel()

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
) -> tuple[list[SoundEvent], str]:
    """Render shrinking_ring_escape format and return (sound_events, outcome_summary)."""
    import pymunk

    pygame = _init_headless_pygame()
    rng = random.Random(seed)
    surface = pygame.Surface((WIDTH, HEIGHT))
    font_cache: dict[int, object] = {}
    font_sm = _load_pygame_font(pygame, 24)
    font_hud = _load_pygame_font(pygame, 34)
    font_payoff = _load_pygame_font(pygame, 50)

    space = pymunk.Space()
    space.gravity = (0.0, 980.0)

    cx, cy = WIDTH / 2.0, HEIGHT * 0.49
    ring_radius = 390.0
    min_radius = 195.0
    gap_rad = math.radians(44.0)
    num_arc_segs = 44
    angular_speed = 1.15 if seed % 2 == 0 else -1.15

    ring_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
    ring_body.position = (cx, cy)
    # Start gap at the top so the ball builds genuine bounces before escaping
    ring_body.angle = -math.pi / 2.0
    space.add(ring_body)

    ring_shapes: list[pymunk.Segment] = []

    def _rebuild_ring(radius: float) -> None:
        nonlocal ring_shapes
        for sh in ring_shapes:
            space.remove(sh)
        ring_shapes = []
        arc_span = 2.0 * math.pi - gap_rad
        step = arc_span / num_arc_segs
        for i in range(num_arc_segs):
            a0 = gap_rad / 2.0 + i * step
            a1 = a0 + step
            p0 = (radius * math.cos(a0), radius * math.sin(a0))
            p1 = (radius * math.cos(a1), radius * math.sin(a1))
            seg = pymunk.Segment(ring_body, p0, p1, 9.0)
            seg.elasticity = 1.03
            seg.friction = 0.02
            seg.collision_type = 2
            space.add(seg)
            ring_shapes.append(seg)

    _rebuild_ring(ring_radius)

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
    escaped_at: float | None = None
    last_bounce_t = -1.0
    current_t = 0.0
    events: list[SoundEvent] = []
    trail: list[tuple[int, int]] = []
    particles: list[list[float]] = []

    def _on_bounce(arbiter, _space, _data) -> None:
        nonlocal bounces, ring_flash, last_bounce_t, ring_radius
        if current_t - last_bounce_t < 0.06:
            return
        last_bounce_t = current_t
        bounces += 1
        ring_flash = 1.0
        # Slight shrink on every bounce down to min_radius
        ring_radius = max(min_radius, ring_radius - 3.2)
        freq = PENTATONIC_HZ[(bounces - 1) % len(PENTATONIC_HZ)]
        events.append(SoundEvent(time_sec=current_t, freq_hz=freq, duration_sec=0.16, amplitude=0.52))
        # Clamp max speed so physics stays stable
        vx, vy = ball_body.velocity
        spd = math.hypot(vx, vy)
        if spd > 1350.0:
            scale = 1350.0 / spd
            ball_body.velocity = (vx * scale, vy * scale)
        # Spawn impact particles
        bx, by = ball_body.position
        for _ in range(7):
            ang = rng.uniform(0, 2.0 * math.pi)
            pspd = rng.uniform(90, 280)
            particles.append([bx, by, math.cos(ang) * pspd, math.sin(ang) * pspd, 1.0])

    # pymunk 7 uses space.on_collision; fall back cleanly if older pymunk 6 API
    if hasattr(space, "on_collision"):
        space.on_collision(1, 2, post_solve=_on_bounce)
    else:
        h = space.add_collision_handler(1, 2)
        h.post_solve = _on_bounce

    total_frames = int(round(duration_sec * FPS))
    dt = 1.0 / FPS
    substeps = 4
    prev_built_radius = ring_radius

    proc = _open_ffmpeg_video_pipe(temp_video, resources)
    assert proc.stdin is not None
    had_error = False
    try:
        for frame_idx in range(total_frames):
            current_t = frame_idx * dt
            # Rotate ring & rebuild if shrunk noticeably
            ring_body.angle += angular_speed * dt
            if abs(ring_radius - prev_built_radius) >= 3.0 and escaped_at is None:
                _rebuild_ring(ring_radius)
                prev_built_radius = ring_radius

            for _ in range(substeps):
                space.step(dt / substeps)

            bx, by = ball_body.position
            dist_from_center = math.hypot(bx - cx, by - cy)
            if escaped_at is None and dist_from_center > ring_radius + ball_radius + 24.0:
                escaped_at = current_t
                events.append(SoundEvent(time_sec=current_t, freq_hz=523.25, duration_sec=0.75, amplitude=0.72, kind="fanfare"))
                for _ in range(36):
                    ang = rng.uniform(0, 2.0 * math.pi)
                    pspd = rng.uniform(120, 480)
                    particles.append([bx, by, math.cos(ang) * pspd, math.sin(ang) * pspd, 1.0])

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
                    vx = max(180.0, abs(vx) * 0.88)
                elif clamped_x > max_x:
                    clamped_x = max_x
                    vx = -max(180.0, abs(vx) * 0.88)
                if clamped_y < min_y:
                    clamped_y = min_y
                    vy = abs(vy) * 0.85
                elif clamped_y > max_y:
                    clamped_y = max_y
                    vy = -max(260.0, abs(vy) * 0.86)
                if clamped_x != bx or clamped_y != by:
                    ball_body.position = (clamped_x, clamped_y)
                    ball_body.velocity = (vx, vy)
                    bx, by = clamped_x, clamped_y

            trail.append((int(bx), int(by)))
            if len(trail) > 22:
                trail.pop(0)

            # ---- Render Frame ----
            surface.fill((11, 15, 28))
            # Subtle background concentric rings
            for r_bg in (210, 325, 435):
                pygame.draw.circle(surface, (20, 28, 48), (int(cx), int(cy)), r_bg, width=2)

            # Draw rotating neon ring segments
            ring_rgb = (
                min(255, int(0 + 255 * ring_flash)),
                min(255, int(215 + 40 * ring_flash)),
                255,
            )
            ring_flash = max(0.0, ring_flash - 0.12)
            for seg in ring_shapes:
                p0 = ring_body.local_to_world(seg.a)
                p1 = ring_body.local_to_world(seg.b)
                pygame.draw.line(surface, ring_rgb, (int(p0.x), int(p0.y)), (int(p1.x), int(p1.y)), 14)

            # Motion trail
            for i, (tx, ty) in enumerate(trail):
                ratio = (i + 1) / len(trail)
                rad = max(4, int(ball_radius * ratio * 0.85))
                col = (int(255 * ratio), int(95 * ratio), int(150 * ratio))
                pygame.draw.circle(surface, col, (tx, ty), rad)

            # Main glowing ball
            pygame.draw.circle(surface, (255, 80, 140), (int(bx), int(by)), int(ball_radius))
            pygame.draw.circle(surface, (255, 220, 235), (int(bx) - 7, int(by) - 7), 8)

            # Update & draw particles
            alive_particles: list[list[float]] = []
            for p in particles:
                p[0] += p[2] * dt
                p[1] += p[3] * dt
                p[4] -= dt * 1.8
                if p[4] > 0:
                    alive_particles.append(p)
                    prad = max(2, int(7 * p[4]))
                    pygame.draw.circle(surface, (255, 230, 80), (int(p[0]), int(p[1])), prad)
            particles = alive_particles

            # Top hook card
            _draw_hook_card(
                pygame, surface, font_cache, font_sm,
                hook_text=hook_text,
                subtitle_badge="PHYSICS CHALLENGE",
                accent_rgb=(0, 215, 255),
            )

            # Live HUD bar
            rem = max(0.0, duration_sec - current_t)
            hud_text = f"BOUNCES: {bounces:02d}   |   TIME LEFT: {rem:04.1f}s"
            hud_surf = font_hud.render(hud_text, True, (220, 235, 255))
            surface.blit(hud_surf, hud_surf.get_rect(center=(WIDTH // 2, 306)))

            # Payoff banner positioned cleanly below ring and above TikTok/IG/Shorts bottom safe zone (y<=1520)
            if escaped_at is not None:
                banner_rect = pygame.Rect(95, 1390, WIDTH - 190, 115)
                pygame.draw.rect(surface, (14, 42, 30), banner_rect, border_radius=24)
                pygame.draw.rect(surface, (16, 220, 140), banner_rect, width=5, border_radius=24)
                pay_txt = font_payoff.render(f"ESCAPED IN {escaped_at:.1f}s!", True, (140, 255, 200))
                surface.blit(pay_txt, pay_txt.get_rect(center=banner_rect.center))
            elif rem <= 2.5:
                banner_rect = pygame.Rect(95, 1390, WIDTH - 190, 115)
                pygame.draw.rect(surface, (46, 16, 26), banner_rect, border_radius=24)
                pygame.draw.rect(surface, (255, 75, 110), banner_rect, width=5, border_radius=24)
                pay_txt = font_payoff.render(f"TRAPPED! {bounces} BOUNCES", True, (255, 195, 210))
                surface.blit(pay_txt, pay_txt.get_rect(center=banner_rect.center))

            proc.stdin.write(pygame.image.tobytes(surface, "RGB"))
    except BaseException:
        had_error = True
        raise
    finally:
        _close_ffmpeg_video_pipe(proc, had_error=had_error)

    outcome = f"Escaped at {escaped_at:.1f}s after {bounces} bounces" if escaped_at else f"Stayed trapped ({bounces} bounces)"
    return events, outcome


def _simulate_marble_survival_race(
    *,
    seed: int,
    duration_sec: float,
    hook_text: str,
    temp_video: Path,
    resources: ResourceConfig,
) -> tuple[list[SoundEvent], str]:
    """Render marble_survival_race format and return (sound_events, outcome_summary)."""
    import pymunk

    pygame = _init_headless_pygame()
    rng = random.Random(seed)
    surface = pygame.Surface((WIDTH, HEIGHT))
    font_cache: dict[int, object] = {}
    font_sm = _load_pygame_font(pygame, 24)
    font_hud_lg = _load_pygame_font(pygame, 26)
    font_hud_sm = _load_pygame_font(pygame, 22)
    font_payoff = _load_pygame_font(pygame, 50)

    space = pymunk.Space()
    space.gravity = (0.0, 480.0)

    arena_top = 324
    arena_bottom = 1370
    finish_y = 1285.0

    # Outer walls (kept cleanly above winner banner & platform bottom safe margin)
    wall_segments = [
        ((55, arena_top), (55, arena_bottom)),
        ((WIDTH - 55, arena_top), (WIDTH - 55, arena_bottom)),
        ((55, arena_bottom), (WIDTH - 55, arena_bottom)),
    ]
    for a, b in wall_segments:
        s = pymunk.Segment(space.static_body, a, b, 10.0)
        s.elasticity = 0.85
        s.friction = 0.05
        s.collision_type = 2
        space.add(s)

    # Plinko peg rows (6 staggered rows inside arena)
    pegs: list[tuple[int, int]] = []
    for row_idx, y_pos in enumerate(range(445, 1200, 145)):
        cols = 6 if row_idx % 2 == 0 else 5
        margin_x = 165 if cols == 6 else 235
        spacing = (WIDTH - 2 * margin_x) / max(1, cols - 1)
        for c in range(cols):
            px = int(margin_x + c * spacing)
            pegs.append((px, y_pos))
            pin = pymunk.Circle(space.static_body, 15.0, (px, y_pos))
            pin.elasticity = 0.92
            pin.friction = 0.04
            pin.collision_type = 2
            space.add(pin)

    # Rotating obstacle spinners positioned between peg rows
    spinners: list[tuple[pymunk.Body, pymunk.Segment, float]] = []
    spinner_specs = [
        (320, 662, 110, 1.8),
        (760, 662, 110, -1.8),
        (540, 808, 140, 1.5),
        (330, 1098, 110, -2.0),
        (750, 1098, 110, 2.0),
    ]
    for sx, sy, half_len, omega in spinner_specs:
        sb = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        sb.position = (sx, sy)
        seg = pymunk.Segment(sb, (-half_len, 0), (half_len, 0), 11.0)
        seg.elasticity = 0.95
        seg.friction = 0.05
        seg.collision_type = 2
        space.add(sb, seg)
        spinners.append((sb, seg, omega))

    # 6 vibrant marbles
    marble_specs = [
        ("CRIMSON", (255, 65, 95)),
        ("CYAN", (0, 218, 255)),
        ("GOLD", (255, 200, 0)),
        ("EMERALD", (24, 224, 140)),
        ("VIOLET", (185, 105, 255)),
        ("CORAL", (255, 130, 55)),
    ]
    rng.shuffle(marble_specs)
    marbles: list[dict] = []
    for i, (name, rgb) in enumerate(marble_specs):
        mb = pymunk.Body(1.0, pymunk.moment_for_circle(1.0, 0, 24.0))
        mb.position = (190 + i * 140 + rng.uniform(-12, 12), 362 + rng.uniform(-8, 8))
        mb.velocity = (rng.uniform(-45, 45), rng.uniform(10, 50))
        ms = pymunk.Circle(mb, 24.0)
        ms.elasticity = 0.88
        ms.friction = 0.03
        ms.collision_type = 1
        space.add(mb, ms)
        marbles.append({"name": name, "rgb": rgb, "body": mb, "finished_at": None, "trail": []})

    events: list[SoundEvent] = []
    current_t = 0.0
    last_ping_t = -1.0
    ping_idx = 0
    winner_name: str | None = None

    def _on_hit(_arbiter, _space, _data) -> None:
        nonlocal last_ping_t, ping_idx
        if current_t - last_ping_t < 0.07:
            return
        last_ping_t = current_t
        freq = PENTATONIC_HZ[ping_idx % len(PENTATONIC_HZ)]
        ping_idx += 1
        events.append(SoundEvent(time_sec=current_t, freq_hz=freq, duration_sec=0.11, amplitude=0.38))

    if hasattr(space, "on_collision"):
        space.on_collision(1, 2, post_solve=_on_hit)
    else:
        h = space.add_collision_handler(1, 2)
        h.post_solve = _on_hit

    total_frames = int(round(duration_sec * FPS))
    dt = 1.0 / FPS
    substeps = 4

    proc = _open_ffmpeg_video_pipe(temp_video, resources)
    assert proc.stdin is not None
    had_error = False
    try:
        for frame_idx in range(total_frames):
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
                        events.append(
                            SoundEvent(time_sec=current_t, freq_hz=587.33, duration_sec=0.85, amplitude=0.72, kind="fanfare")
                        )
                elif m["finished_at"] is None:
                    # Prevent any marble getting permanently balanced on a pin
                    vx, vy = m["body"].velocity
                    if abs(vx) < 8.0 and abs(vy) < 8.0:
                        m["body"].velocity = (rng.choice([-85.0, 85.0]), 60.0)

                m["trail"].append((int(bx), int(by)))
                if len(m["trail"]) > 10:
                    m["trail"].pop(0)

            # Rank marbles by finish time then vertical progress
            ranked = sorted(
                marbles,
                key=lambda m: (
                    0 if m["finished_at"] is not None else 1,
                    m["finished_at"] if m["finished_at"] is not None else -m["body"].position.y,
                ),
            )
            leader = ranked[0]

            # ---- Render Frame ----
            surface.fill((13, 16, 30))
            # Course arena border
            pygame.draw.rect(
                surface,
                (28, 36, 62),
                pygame.Rect(55, arena_top, WIDTH - 110, arena_bottom - arena_top),
                width=4,
                border_radius=18,
            )

            # Finish line checkered strip
            for sq_i, x_sq in enumerate(range(60, WIDTH - 70, 32)):
                col = (245, 245, 250) if sq_i % 2 == 0 else (30, 35, 50)
                pygame.draw.rect(surface, col, pygame.Rect(x_sq, int(finish_y), 32, 18))

            # Draw pegs
            for px, py in pegs:
                pygame.draw.circle(surface, (110, 130, 175), (px, py), 15)
                pygame.draw.circle(surface, (200, 220, 255), (px - 4, py - 4), 4)

            # Draw rotating spinners
            for sb, seg, _omega in spinners:
                p0 = sb.local_to_world(seg.a)
                p1 = sb.local_to_world(seg.b)
                pygame.draw.line(surface, (255, 168, 0), (int(p0.x), int(p0.y)), (int(p1.x), int(p1.y)), 18)
                pygame.draw.circle(surface, (255, 240, 180), (int(sb.position.x), int(sb.position.y)), 12)

            # Draw marbles + trails
            for m in marbles:
                rgb = m["rgb"]
                for ti, (tx, ty) in enumerate(m["trail"]):
                    ratio = (ti + 1) / len(m["trail"])
                    pygame.draw.circle(
                        surface,
                        (int(rgb[0] * ratio * 0.6), int(rgb[1] * ratio * 0.6), int(rgb[2] * ratio * 0.6)),
                        (tx, ty),
                        max(4, int(18 * ratio)),
                    )
                mx, my = int(m["body"].position.x), int(m["body"].position.y)
                pygame.draw.circle(surface, rgb, (mx, my), 24)
                pygame.draw.circle(surface, (255, 255, 255), (mx - 6, my - 6), 6)
                if m is leader:
                    pygame.draw.circle(surface, (255, 255, 255), (mx, my), 30, width=3)

            # Top hook card
            _draw_hook_card(
                pygame, surface, font_cache, font_sm,
                hook_text=hook_text,
                subtitle_badge="MARBLE SURVIVAL RACE",
                accent_rgb=(255, 196, 0),
            )

            # Live leader HUD strip (auto-fitted cleanly inside bar with padding)
            hud_bar = pygame.Rect(60, 270, WIDTH - 120, 44)
            pygame.draw.rect(surface, (20, 26, 44), hud_bar, border_radius=12)
            hud_str = f"LEADER: {leader['name']}  |  2ND: {ranked[1]['name']}  |  3RD: {ranked[2]['name']}"
            hud_font = font_hud_lg if font_hud_lg.size(hud_str)[0] <= hud_bar.width - 40 else font_hud_sm
            lead_txt = hud_font.render(hud_str, True, leader["rgb"])
            surface.blit(lead_txt, lead_txt.get_rect(center=hud_bar.center))

            # Winner reveal banner cleanly below finish chute & arena, strictly above platform bottom safe zone (y<=1520)
            if winner_name is not None or current_t >= duration_sec - 2.0:
                win_label = winner_name or leader["name"]
                banner_rect = pygame.Rect(95, 1390, WIDTH - 190, 115)
                pygame.draw.rect(surface, (16, 22, 40), banner_rect, border_radius=24)
                pygame.draw.rect(surface, leader["rgb"], banner_rect, width=6, border_radius=24)
                w_txt = font_payoff.render(f"WINNER: {win_label}!", True, leader["rgb"])
                surface.blit(w_txt, w_txt.get_rect(center=banner_rect.center))

            proc.stdin.write(pygame.image.tobytes(surface, "RGB"))
    except BaseException:
        had_error = True
        raise
    finally:
        _close_ffmpeg_video_pipe(proc, had_error=had_error)

    final_winner = winner_name or ranked[0]["name"]
    return events, f"Winner: {final_winner}"


def generate_physics_video(
    *,
    physics_format: PhysicsFormat,
    seed: int = 42,
    duration_sec: float = 28.0,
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
    try:
        if physics_format == "shrinking_ring_escape":
            events, outcome = _simulate_shrinking_ring_escape(
                seed=seed,
                duration_sec=duration_sec,
                hook_text=resolved_hook,
                temp_video=temp_video,
                resources=res_cfg,
            )
        else:
            events, outcome = _simulate_marble_survival_race(
                seed=seed,
                duration_sec=duration_sec,
                hook_text=resolved_hook,
                temp_video=temp_video,
                resources=res_cfg,
            )

        _synthesize_procedural_audio(events, duration_sec, audio_wav)
        _mux_video_and_audio(temp_video, audio_wav, output_mp4, duration_sec, res_cfg)
    except BaseException:
        # Never leave partial/corrupted outputs behind on error
        output_mp4.unlink(missing_ok=True)
        audio_wav.unlink(missing_ok=True)
        raise
    finally:
        temp_video.unlink(missing_ok=True)

    elapsed = round(time.perf_counter() - t0, 3)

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
        end_sec=duration_sec,
        duration_sec=duration_sec,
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
