"""Engine B — Faceless Script-to-Short Factory.

2-Pass Writer + Critic LLM script engine -> commercial-safe TTS -> Pillow [VISUAL_CARD]
pop-ups + hook banners + .ass word-pop captions + B-roll assembly -> deterministic QA
gate -> manifest.json compatible with src/publish/.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from PIL import Image, ImageDraw
from pydantic import BaseModel, Field, model_validator

from src.config import (
    BgmConfig,
    CampaignConfig,
    FramingMode,
    Platform,
    ResourceConfig,
    WatermarkConfig,
)
from src.manifest import build_run_manifest, write_manifest
from src.models import HookVariant, LLMUsage, QAResult, RenderedVideoRecord, RunManifest
from src.providers.base import LLMProvider
from src.qa import run_qa_checks
from src.renderers.ffmpeg_renderer import (
    TARGET_HEIGHT,
    TARGET_WIDTH,
    _escape_ffmpeg_filter_path,
    _load_bold_font,
    _resolve_sfx_path,
    _vaapi_available,
    _watermark_overlay_expr,
    generate_hook_banner_png,
)
from src.subtitles import write_ass_subtitles
from src.tts.base import TTSProvider

MAX_SCRIPT_LLM_RETRIES = 2  # retries after first attempt per pass (bounded cost)


class CardTheme(BaseModel):
    style: Literal["dark_ui_callout", "editorial_product", "sticker_pop"] = "dark_ui_callout"
    bg_rgb: tuple[int, int, int] = (15, 20, 32)
    accent_rgb: tuple[int, int, int] = (0, 212, 255)
    text_rgb: tuple[int, int, int] = (245, 248, 255)


class NicheTemplateConfig(BaseModel):
    """Swappable niche template loaded from templates/<name>.json."""

    template_name: str = Field(..., min_length=1)
    niche: str = Field(..., min_length=1)
    platform: Platform = Field(default=Platform.YOUTUBE_SHORTS)
    min_duration_sec: float = Field(default=35.0, ge=10.0, le=120.0)
    max_duration_sec: float = Field(default=55.0, ge=15.0, le=180.0)
    num_scripts: int = Field(default=2, ge=1, le=50)
    variants_per_script: int = Field(default=3, ge=1, le=20)
    hook_duration_sec: float = Field(default=3.0, ge=1.5, le=5.0)
    caption_font_size: int = Field(default=72, ge=36, le=120)
    card_theme: CardTheme = Field(default_factory=CardTheme)
    watermark: WatermarkConfig | None = None
    bgm: BgmConfig | None = None
    required_hashtags: list[str] = Field(default_factory=list)
    required_disclosures: list[str] = Field(default_factory=list)
    sfx_dir: str = Field(default="assets/sfx")
    resources: ResourceConfig = Field(default_factory=ResourceConfig)

    @model_validator(mode="after")
    def validate_durations(self) -> NicheTemplateConfig:
        if self.min_duration_sec >= self.max_duration_sec:
            raise ValueError("min_duration_sec must be strictly less than max_duration_sec")
        return self


class ScriptBeat(BaseModel):
    beat_index: int = Field(..., ge=1)
    spoken_text: str = Field(..., min_length=4)
    visual_card_title: str = Field(..., min_length=2, max_length=90)
    visual_card_bullets: list[str] = Field(default_factory=list)
    sfx_cue: str = Field(default="pop")


class FacelessScript(BaseModel):
    script_index: int = Field(..., ge=1)
    hook: str = Field(..., min_length=4)
    beats: list[ScriptBeat] = Field(..., min_length=1)
    loop_ending: str = Field(..., min_length=4)
    title: str = Field(..., min_length=2, max_length=160)
    caption: str = Field(..., min_length=2, max_length=2200)
    hashtags: list[str] = Field(default_factory=list)
    variants: list[HookVariant] = Field(..., min_length=1)

    def full_narration_text(self) -> str:
        parts = [self.hook.strip()]
        for b in self.beats:
            parts.append(b.spoken_text.strip())
        parts.append(self.loop_ending.strip())
        return " ".join(p for p in parts if p)


class HookCritique(BaseModel):
    hook_score: int = Field(..., ge=1, le=10)
    critique_notes: str = Field(..., min_length=2)
    improved_hook: str | None = None


def load_niche_template(
    path: str | Path,
    *,
    scripts_override: int | None = None,
    variants_override: int | None = None,
    cpu_slots_override: int | None = None,
    prefer_vaapi_override: bool | None = None,
    use_nice_override: bool | None = None,
) -> NicheTemplateConfig:
    """Load and validate a swappable niche template JSON with optional CLI overrides."""
    tpl_path = Path(path)
    if not tpl_path.exists():
        raise FileNotFoundError(f"Template config not found: {tpl_path}")
    raw = json.loads(tpl_path.read_text(encoding="utf-8"))
    if scripts_override is not None:
        raw["num_scripts"] = scripts_override
    if variants_override is not None:
        raw["variants_per_script"] = variants_override
    res = raw.setdefault("resources", {})
    if cpu_slots_override is not None:
        res["local_cpu_slots"] = cpu_slots_override
    if prefer_vaapi_override is not None:
        res["prefer_vaapi"] = prefer_vaapi_override
    if use_nice_override is not None:
        res["use_nice"] = use_nice_override
    return NicheTemplateConfig.model_validate(raw)


def _sum_llm_usages(usages: list[LLMUsage]) -> LLMUsage:
    if not usages:
        return LLMUsage(provider="none", model="none")
    return LLMUsage(
        provider=usages[0].provider,
        model=usages[0].model,
        input_tokens=sum(u.input_tokens for u in usages),
        output_tokens=sum(u.output_tokens for u in usages),
        cached_tokens=sum(u.cached_tokens for u in usages),
        total_tokens=sum(u.total_tokens for u in usages),
        cost_usd=round(sum(u.cost_usd for u in usages), 8),
        latency_sec=round(sum(u.latency_sec for u in usages), 4),
    )


def _enforce_template_compliance(script: FacelessScript, template: NicheTemplateConfig) -> FacelessScript:
    if not script.hook.strip() or not script.loop_ending.strip():
        raise ValueError(f"Script {script.script_index} hook and loop_ending must be non-empty")

    beat_indices = [b.beat_index for b in script.beats]
    if len(set(beat_indices)) != len(beat_indices):
        raise ValueError(f"Script {script.script_index} beat_index values must be unique")
    for b in script.beats:
        if not b.spoken_text.strip() or not b.visual_card_title.strip():
            raise ValueError(
                f"Script {script.script_index} beat {b.beat_index} must have non-empty spoken_text and visual_card_title"
            )

    if len(script.variants) != template.variants_per_script:
        raise ValueError(
            f"Script {script.script_index} returned {len(script.variants)} variants, "
            f"expected {template.variants_per_script}"
        )

    if sorted(v.variant_index for v in script.variants) != list(range(1, len(script.variants) + 1)):
        raise ValueError(
            f"Script {script.script_index} variant_index values must be unique 1..{template.variants_per_script}"
        )

    hook_styles = [v.hook_style.strip().lower() for v in script.variants]
    banners = [" ".join(v.hook_banner_text.split()).lower() for v in script.variants]
    if len(set(hook_styles)) != len(hook_styles) or len(set(banners)) != len(banners):
        raise ValueError(
            f"Script {script.script_index} variants must have distinct hook_style and hook_banner_text"
        )

    for var in script.variants:
        norm_tags = [t if t.startswith("#") else f"#{t}" for t in var.hashtags if t.strip()]
        for req in template.required_hashtags:
            n_req = req if req.startswith("#") else f"#{req}"
            if n_req.lower() not in {t.lower() for t in norm_tags}:
                norm_tags.append(n_req)
        var.hashtags = norm_tags
        for disc in template.required_disclosures:
            if disc.strip() and disc.lower() not in var.caption.lower():
                var.caption = f"{var.caption.rstrip()} {disc}".strip()
    return script


_WRITER_SCHEMA_HINT: dict[str, Any] = {
    "script_index": 1,
    "hook": "Strong opening 3-second hook line",
    "beats": [
        {
            "beat_index": 1,
            "spoken_text": "Spoken narration for beat 1",
            "visual_card_title": "SHORT CARD TITLE",
            "visual_card_bullets": ["Bullet 1", "Bullet 2", "Bullet 3"],
            "sfx_cue": "whoosh",
        }
    ],
    "loop_ending": "Closing sentence that loops cleanly into the hook",
    "title": "Short video title",
    "caption": "Video caption with required disclosures",
    "hashtags": ["#tag1", "#tag2"],
    "variants": [
        {
            "variant_index": 1,
            "hook_style": "Curiosity",
            "hook_banner_text": "SHORT 3S BANNER",
            "opening_sfx": "whoosh",
            "visual_variation": "zoom_punch",
            "title": "Variant post title",
            "caption": "Variant caption with required disclosures",
            "hashtags": ["#tag1", "#tag2"],
        }
    ],
}

_CRITIC_SCHEMA_HINT: dict[str, Any] = {
    "hook_score": 8,
    "critique_notes": "Concrete feedback on scroll-stop power and curiosity gap",
    "improved_hook": "Optional sharper opening hook if hook_score < 8",
}


def _call_json_with_retries(
    *,
    provider: LLMProvider,
    system_prompt: str,
    user_prompt: str,
    json_schema: dict[str, Any],
    context: dict[str, Any],
    validator: Any,
    usages: list[LLMUsage],
    stage_label: str,
    max_retries: int = MAX_SCRIPT_LLM_RETRIES,
) -> Any:
    """Invoke LLMProvider.generate_json with bounded retries, always accumulating billed usage."""
    last_err: Exception | None = None
    for _attempt in range(1 + max_retries):
        retry_note = (
            ""
            if last_err is None
            else f"\n\nYour previous JSON response was rejected ({last_err}). Fix it and return ONLY valid JSON."
        )
        try:
            resp = provider.generate_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt + retry_note,
                json_schema=json_schema,
                context=context,
            )
        except ValueError as exc:
            billed = getattr(exc, "usage", None)
            if isinstance(billed, LLMUsage):
                usages.append(billed)
            last_err = exc
            continue

        usages.append(resp.usage)
        try:
            raw = resp.parsed_json if resp.parsed_json is not None else json.loads(resp.content)
            if not isinstance(raw, dict):
                raise ValueError(f"{stage_label} JSON root must be an object")
            return validator(raw)
        except (ValueError, TypeError) as exc:
            last_err = exc
            continue

    raise ValueError(
        f"Engine B {stage_label} failed after {1 + max_retries} attempts: {last_err}"
    ) from last_err


def generate_and_critique_script(
    *,
    topic: str,
    script_index: int,
    template: NicheTemplateConfig,
    provider: LLMProvider,
    max_retries: int = MAX_SCRIPT_LLM_RETRIES,
) -> tuple[FacelessScript, HookCritique, LLMUsage, bool]:
    """Run 2-pass Writer + Critic engine; rewrite once if Critic hook_score < 8.

    Returns (final_script, critique, combined_llm_usage, was_rewritten).
    """
    usages: list[LLMUsage] = []
    base_ctx: dict[str, Any] = {
        "engine": "script_to_short",
        "topic": topic,
        "niche": template.niche,
        "template_name": template.template_name,
        "script_index": script_index,
        "variants_per_script": template.variants_per_script,
        "required_hashtags": template.required_hashtags,
        "required_disclosures": template.required_disclosures,
    }

    # Pass 1: Writer drafts structured 35-55s script
    writer_sys = (
        "You are a viral short-form scriptwriter for Brain Content Division.\n"
        "Draft a 35-55 second faceless vertical short script as strict JSON containing "
        "hook, timed beats with [VISUAL_CARD] titles/bullets and sfx_cue, loop_ending, "
        "and distinct opening hook variants. Return ONLY valid JSON."
    )
    writer_user = (
        f"Niche: {template.niche} (template: {template.template_name})\n"
        f"Topic: {topic}\n"
        f"Script index: {script_index}\n"
        f"Target duration: {template.min_duration_sec:.0f}-{template.max_duration_sec:.0f} seconds "
        "(~95-140 spoken words)\n"
        f"Variants required: {template.variants_per_script} (unique variant_index 1..{template.variants_per_script}, "
        "distinct hook_style and hook_banner_text)\n"
        f"Required hashtags: {template.required_hashtags}\n"
        f"Required disclosures: {template.required_disclosures}\n\n"
        f"Required JSON structure:\n{json.dumps(_WRITER_SCHEMA_HINT, indent=2)}\n"
    )

    def _validate_script(raw: dict[str, Any]) -> FacelessScript:
        return _enforce_template_compliance(FacelessScript.model_validate(raw), template)

    script: FacelessScript = _call_json_with_retries(
        provider=provider,
        system_prompt=writer_sys,
        user_prompt=writer_user,
        json_schema=FacelessScript.model_json_schema(),
        context={**base_ctx, "pass": "writer"},
        validator=_validate_script,
        usages=usages,
        stage_label="writer",
        max_retries=max_retries,
    )

    # Pass 2: Critic scores the hook 1-10
    critic_sys = (
        "You are a strict short-form retention critic. Score the opening 3-second hook 1-10 "
        "for scroll-stop power, clarity, and curiosity gap. Return ONLY valid JSON with "
        "hook_score (1-10), critique_notes, and optional improved_hook."
    )
    critic_user = (
        f"Topic: {topic}\nNiche: {template.niche}\nDraft Hook: {script.hook}\n"
        f"First Beat: {script.beats[0].spoken_text}\n\n"
        f"Required JSON structure:\n{json.dumps(_CRITIC_SCHEMA_HINT, indent=2)}\n"
    )
    critique: HookCritique = _call_json_with_retries(
        provider=provider,
        system_prompt=critic_sys,
        user_prompt=critic_user,
        json_schema=HookCritique.model_json_schema(),
        context={**base_ctx, "pass": "critic"},
        validator=HookCritique.model_validate,
        usages=usages,
        stage_label="critic",
        max_retries=max_retries,
    )

    # Rewrite ONCE if hook_score < 8
    was_rewritten = False
    if critique.hook_score < 8:
        was_rewritten = True
        rewrite_user = (
            f"{writer_user}\n"
            f"Previous hook scored {critique.hook_score}/10.\n"
            f"Critic feedback: {critique.critique_notes}\n"
            f"Suggested hook direction: {critique.improved_hook or 'Sharpen tension in first 2 seconds.'}\n"
            "Rewrite the full JSON script with a stronger 9+/10 opening hook."
        )
        script = _call_json_with_retries(
            provider=provider,
            system_prompt=writer_sys,
            user_prompt=rewrite_user,
            json_schema=FacelessScript.model_json_schema(),
            context={**base_ctx, "pass": "writer_rewrite"},
            validator=_validate_script,
            usages=usages,
            stage_label="writer_rewrite",
            max_retries=max_retries,
        )

    return script, critique, _sum_llm_usages(usages), was_rewritten


def _sanitize_card_text(text: str) -> str:
    cleaned = "".join(ch if (ch.isprintable() and ch != "\x00") else " " for ch in text)
    return " ".join(cleaned.split()).strip()


def _truncate_to_pixel_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: Any,
    max_width: float,
) -> str:
    if draw.textlength(text, font=font) <= max_width:
        return text
    ellipsis = "..."
    ell_w = draw.textlength(ellipsis, font=font)
    target = max(10.0, max_width - ell_w)
    out = text
    while len(out) > 1 and draw.textlength(out, font=font) > target:
        out = out[:-1]
    return out.rstrip() + ellipsis


def generate_visual_card_png(
    *,
    output_path: Path,
    title: str,
    bullets: list[str],
    theme: CardTheme,
    width: int = 860,
    height: int = 340,
) -> Path:
    """Render a template-styled [VISUAL_CARD] PNG pop-up via Pillow with pixel-accurate fitting."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    bg = (*theme.bg_rgb, 232)
    accent = (*theme.accent_rgb, 255)
    fg = (*theme.text_rgb, 255)

    border_w = 8 if theme.style == "sticker_pop" else 5
    radius = 36 if theme.style == "sticker_pop" else 24
    draw.rounded_rectangle(
        [(8, 8), (width - 8, height - 8)],
        radius=radius,
        fill=bg,
        outline=accent,
        width=border_w,
    )

    # Top accent bar
    draw.rounded_rectangle([(28, 22), (width - 28, 34)], radius=6, fill=accent)

    # Auto-fit title up to 2 lines cleanly inside card bounds
    clean_title = _sanitize_card_text(title).upper() or "KEY TAKEAWAY"
    max_title_w = width - 84
    title_font = _load_bold_font(38)
    title_lines: list[str] = []
    for size, wrap_w in ((38, 28), (34, 32), (30, 36), (26, 42)):
        title_font = _load_bold_font(size)
        cand = textwrap.wrap(clean_title, width=wrap_w, break_long_words=True)
        if cand and len(cand) <= 2 and all(draw.textlength(ln, font=title_font) <= max_title_w for ln in cand):
            title_lines = cand
            break
    if not title_lines:
        title_font = _load_bold_font(26)
        cand = textwrap.wrap(clean_title, width=42, break_long_words=True)[:2]
        if cand:
            cand[-1] = _truncate_to_pixel_width(draw, cand[-1], title_font, max_title_w)
            title_lines = cand
        else:
            title_lines = ["KEY TAKEAWAY"]

    if len(title_lines) == 1:
        draw.text((width // 2, 74), title_lines[0], fill=accent, font=title_font, anchor="mm")
        y_cursor = 136
        bullet_gap = 58
    else:
        draw.text((width // 2, 64), title_lines[0], fill=accent, font=title_font, anchor="mm")
        draw.text((width // 2, 100), title_lines[1], fill=accent, font=title_font, anchor="mm")
        y_cursor = 152
        bullet_gap = 54

    # Auto-fit up to 3 non-empty bullets strictly within horizontal margins
    clean_bullets = [_sanitize_card_text(b) for b in bullets]
    clean_bullets = [b for b in clean_bullets if b][:3]
    max_bullet_w = width - 108
    for b in clean_bullets:
        line_text = f"•  {b}"
        chosen_font = _load_bold_font(30)
        for b_size in (30, 26, 23, 20):
            cand_font = _load_bold_font(b_size)
            if draw.textlength(line_text, font=cand_font) <= max_bullet_w:
                chosen_font = cand_font
                break
        else:
            chosen_font = _load_bold_font(20)
            line_text = _truncate_to_pixel_width(draw, line_text, chosen_font, max_bullet_w)
        draw.text((54, y_cursor), line_text, fill=fg, font=chosen_font, anchor="lm")
        y_cursor += bullet_gap

    img.save(output_path, format="PNG")
    return output_path


def _resolve_broll_files(broll_path: Path) -> list[Path]:
    if not broll_path.exists():
        raise FileNotFoundError(f"B-roll path not found: {broll_path}")
    if broll_path.is_file():
        return [broll_path]
    files = sorted(
        p for p in broll_path.iterdir()
        if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}
    )
    if not files:
        raise FileNotFoundError(f"No B-roll video files found in directory: {broll_path}")
    return files


def _render_script_variant(
    *,
    video_id: str,
    broll_video: Path,
    narration_wav: Path,
    duration_sec: float,
    subtitle_path: Path,
    visual_cards: list[tuple[Path, float, float]],
    variant: HookVariant,
    template: NicheTemplateConfig,
    output_path: Path,
    work_dir: Path,
) -> tuple[str, float, int]:
    """Assemble 1080x1920 H.264/AAC short from B-roll, TTS narration, hook banner, visual cards, SFX, and .ass."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    banner_png = work_dir / f"{video_id}_banner.png"
    generate_hook_banner_png(
        output_path=banner_png,
        hook_style=variant.hook_style,
        banner_text=variant.hook_banner_text,
    )

    res = template.resources
    hook_dur = min(template.hook_duration_sec, max(1.0, duration_sec - 0.5))
    sfx_path = _resolve_sfx_path(template.sfx_dir, variant.opening_sfx)
    wm_cfg = template.watermark
    wm_path = (
        Path(wm_cfg.path)
        if (wm_cfg and Path(wm_cfg.path).is_file() and Path(wm_cfg.path).stat().st_size > 0)
        else None
    )
    bgm_cfg = template.bgm
    bgm_path = (
        Path(bgm_cfg.path)
        if (bgm_cfg and Path(bgm_cfg.path).is_file() and Path(bgm_cfg.path).stat().st_size > 0)
        else None
    )
    try_vaapi = res.prefer_vaapi and _vaapi_available(res.vaapi_device)

    def _build_cmd(use_vaapi: bool) -> list[str]:
        cmd: list[str] = []
        if res.use_nice and shutil.which("nice"):
            cmd.extend(["nice", "-n", str(res.nice_level)])
        cmd.extend(["ffmpeg", "-y", "-v", "error"])
        if use_vaapi:
            cmd.extend(["-vaapi_device", res.vaapi_device])

        # Input 0: looped B-roll
        cmd.extend(["-stream_loop", "-1", "-t", f"{duration_sec:.3f}", "-i", str(broll_video)])
        # Input 1: TTS narration WAV
        cmd.extend(["-i", str(narration_wav)])
        # Input 2: Hook banner PNG
        cmd.extend(["-loop", "1", "-t", f"{duration_sec:.3f}", "-i", str(banner_png)])

        next_idx = 3
        card_inputs: list[tuple[int, float, float]] = []
        for card_png, c_start, c_end in visual_cards:
            if not card_png.is_file() or c_end <= c_start + 0.05:
                continue
            cmd.extend(["-loop", "1", "-t", f"{duration_sec:.3f}", "-i", str(card_png)])
            card_inputs.append((next_idx, c_start, c_end))
            next_idx += 1

        sfx_idx: int | None = None
        if sfx_path is not None:
            cmd.extend(["-i", str(sfx_path)])
            sfx_idx = next_idx
            next_idx += 1

        wm_idx: int | None = None
        if wm_path is not None:
            cmd.extend(["-i", str(wm_path)])
            wm_idx = next_idx
            next_idx += 1

        bgm_idx: int | None = None
        if bgm_path is not None:
            cmd.extend(["-stream_loop", "-1", "-t", f"{duration_sec:.3f}", "-i", str(bgm_path)])
            bgm_idx = next_idx
            next_idx += 1

        # Distinct opening 3s visual variation
        var_name = variant.visual_variation
        if var_name == "zoom_punch":
            hook_fx = f"scale=1210:2150,crop={TARGET_WIDTH}:{TARGET_HEIGHT}:65:115,setsar=1"
        elif var_name == "cut_in":
            hook_fx = f"scale=1166:2074,crop={TARGET_WIDTH}:{TARGET_HEIGHT}:70:50,setsar=1"
        elif var_name == "subtle_push":
            hook_fx = f"scale=1144:2034,crop={TARGET_WIDTH}:{TARGET_HEIGHT}:32:57,setsar=1"
        elif var_name == "pan_drift":
            hook_fx = f"scale=1188:2112,crop={TARGET_WIDTH}:{TARGET_HEIGHT}:'min(108,t*36)':96,setsar=1"
        else:
            hook_fx = "eq=contrast=1.08:saturation=1.14:brightness=0.02,setsar=1"

        filters: list[str] = [
            f"[0:v]scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=increase:force_divisible_by=2,"
            f"crop={TARGET_WIDTH}:{TARGET_HEIGHT},setsar=1,fps=30,format=yuv420p[v_base]",
            "[v_base]split=2[v_hsrc][v_bsrc]",
            f"[v_hsrc]trim=0:{hook_dur:.3f},setpts=PTS-STARTPTS,{hook_fx}[v_hook]",
            f"[v_bsrc]trim={hook_dur:.3f},setpts=PTS-STARTPTS[v_body]",
            "[v_hook][v_body]concat=n=2:v=1:a=0[v_var]",
            f"[v_var][2:v]overlay=(W-w)/2:145:enable='between(t,0,{hook_dur:.3f})'[v_cur0]",
        ]

        cur_label = "v_cur0"
        for i, (c_idx, c_start, c_end) in enumerate(card_inputs, start=1):
            next_label = f"v_cur{i}"
            filters.append(
                f"[{cur_label}][{c_idx}:v]overlay=(W-w)/2:430:enable='between(t,{c_start:.2f},{c_end:.2f})'[{next_label}]"
            )
            cur_label = next_label

        if wm_idx is not None and wm_cfg is not None:
            pos = _watermark_overlay_expr(wm_cfg)
            filters.append(
                f"[{wm_idx}:v]scale={wm_cfg.scale_width}:-1,format=rgba,"
                f"colorchannelmixer=aa={wm_cfg.opacity:.2f}[wm_scaled]"
            )
            filters.append(f"[{cur_label}][wm_scaled]overlay={pos}[v_wm]")
            cur_label = "v_wm"

        escaped_ass = _escape_ffmpeg_filter_path(subtitle_path)
        filters.append(f"[{cur_label}]ass='{escaped_ass}'[v_sub]")
        if use_vaapi:
            filters.append("[v_sub]format=nv12,hwupload[v_out]")
        else:
            filters.append("[v_sub]format=yuv420p[v_out]")

        # Audio: TTS narration + optional opening SFX + optional ducked BGM
        filters.append("[1:a]aresample=48000,aformat=channel_layouts=stereo[a_narr]")
        main_audio = "a_narr"
        if sfx_idx is not None:
            filters.append(f"[{sfx_idx}:a]aresample=48000,aformat=channel_layouts=stereo,volume=-5dB[a_sfx]")
            filters.append(
                f"[{main_audio}][a_sfx]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[a_with_sfx]"
            )
            main_audio = "a_with_sfx"

        if bgm_idx is not None and bgm_cfg is not None:
            filters.append(
                f"[{bgm_idx}:a]aresample=48000,aformat=channel_layouts=stereo,"
                f"volume={bgm_cfg.base_volume_db:.1f}dB[a_bgm_raw]"
            )
            filters.append(f"[{main_audio}]asplit=2[a_main_mix][a_main_sc]")
            filters.append(
                "[a_bgm_raw][a_main_sc]sidechaincompress=threshold=0.02:ratio=6:attack=20:release=250[a_bgm_ducked]"
            )
            filters.append(
                "[a_main_mix][a_bgm_ducked]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[a_out]"
            )
        else:
            filters.append(f"[{main_audio}]anull[a_out]")

        cmd.extend(["-filter_complex", ";".join(filters)])
        cmd.extend(["-map", "[v_out]", "-map", "[a_out]"])

        if use_vaapi:
            cmd.extend(["-c:v", "h264_vaapi", "-qp", "23"])
        else:
            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    res.x264_preset,
                    "-crf",
                    str(res.x264_crf),
                    "-pix_fmt",
                    "yuv420p",
                    "-threads",
                    str(max(1, min(4, res.local_cpu_slots * 2))),
                ]
            )
        cmd.extend(
            [
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                "-t",
                f"{duration_sec:.3f}",
                str(output_path),
            ]
        )
        return cmd

    encoder_used = "h264_vaapi" if try_vaapi else "libx264"
    t0 = time.perf_counter()
    try:
        proc = None
        if try_vaapi:
            proc = subprocess.run(_build_cmd(True), capture_output=True, text=True)
            if proc.returncode != 0:
                encoder_used = "libx264"
                output_path.unlink(missing_ok=True)
                proc = None
        if proc is None:
            proc = subprocess.run(_build_cmd(False), capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Engine B render failed for {video_id} ({encoder_used}): "
                f"{proc.stderr.strip()[-2000:]}"
            )
    except BaseException:
        output_path.unlink(missing_ok=True)
        raise
    finally:
        banner_png.unlink(missing_ok=True)

    elapsed = round(time.perf_counter() - t0, 3)
    size = output_path.stat().st_size if output_path.exists() else 0
    return encoder_used, elapsed, size


def run_script_to_short(
    *,
    template: NicheTemplateConfig,
    topic: str,
    broll_path: Path | str,
    llm_provider: LLMProvider,
    tts_provider: TTSProvider,
    output_root: Path = Path("output"),
    dry_run: bool = False,
    run_id: str | None = None,
) -> tuple[RunManifest, Path]:
    """Execute Engine B end-to-end (Writer+Critic -> TTS -> .ass -> Cards -> Render -> QA -> Manifest)."""
    broll_files = _resolve_broll_files(Path(broll_path))
    slug = "".join(c if c.isalnum() else "_" for c in template.template_name.lower()).strip("_")[:20]
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    resolved_run_id = run_id or f"{ts}_engineb_{slug}_{uuid4().hex[:6]}"

    run_dir = Path(output_root).resolve() / resolved_run_id
    work_dir = run_dir / "_work"
    subtitles_dir = run_dir / "subtitles"
    videos_dir = run_dir / "videos"
    run_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Synthetic CampaignConfig mirror so Engine B flows directly into src/qa.py, src/manifest.py, and src/publish/
    campaign = CampaignConfig(
        campaign_name=f"engine_b_{template.template_name}",
        platform=template.platform,
        min_clip_duration_sec=template.min_duration_sec,
        max_clip_duration_sec=template.max_duration_sec,
        framing_mode=FramingMode.PODCAST_CENTER,
        num_clips=template.num_scripts,
        variants_per_clip=template.variants_per_script,
        watermark=template.watermark,
        bgm=template.bgm,
        required_hashtags=template.required_hashtags,
        required_disclosures=template.required_disclosures,
        sfx_dir=template.sfx_dir,
        hook_duration_sec=template.hook_duration_sec,
        resources=template.resources,
    )

    all_llm_usages: list[LLMUsage] = []
    total_tts_chars = 0
    total_tts_cost = 0.0
    render_tasks: list[dict[str, Any]] = []
    scripts_audit: list[dict[str, Any]] = []

    for s_idx in range(1, template.num_scripts + 1):
        script, critique, s_usage, rewritten = generate_and_critique_script(
            topic=topic,
            script_index=s_idx,
            template=template,
            provider=llm_provider,
        )
        all_llm_usages.append(s_usage)
        scripts_audit.append(
            {
                "script_index": s_idx,
                "hook_score": critique.hook_score,
                "was_rewritten": rewritten,
                "script": script.model_dump(mode="json"),
            }
        )

        # Synthesize commercial-safe TTS narration once per script (shared across its hook variants)
        narration_text = script.full_narration_text()
        target_mid_dur = round((template.min_duration_sec + template.max_duration_sec) * 0.5, 2)
        target_dur = min(
            template.max_duration_sec - 0.5,
            max(template.min_duration_sec + 0.5, target_mid_dur),
        )
        tts_out = work_dir / f"script{s_idx:02d}_narration.wav"
        tts_res = tts_provider.synthesize(
            narration_text,
            tts_out,
            target_duration_sec=target_dur,
        )
        total_tts_chars += tts_res.char_count
        total_tts_cost += tts_res.estimated_cost_usd

        # Generate word-pop .ass subtitles via existing src/subtitles.py
        sub_path = subtitles_dir / f"script{s_idx:02d}.ass"
        write_ass_subtitles(
            sub_path,
            tts_res.word_timestamps,
            clip_start_sec=0.0,
            clip_end_sec=tts_res.duration_sec,
            platform=template.platform,
            font_size=template.caption_font_size,
        )

        # Render timed [VISUAL_CARD] PNG pop-ups evenly spaced after the clamped hook banner
        card_entries: list[tuple[Path, float, float]] = []
        clamped_hook_dur = min(template.hook_duration_sec, max(1.0, tts_res.duration_sec - 0.5))
        body_start = clamped_hook_dur + 0.4
        body_end_limit = tts_res.duration_sec - 0.5
        body_span = body_end_limit - body_start
        if body_span > 0.5:
            slot_len = body_span / max(1, len(script.beats))
            for b_i, beat in enumerate(script.beats):
                c_start = round(body_start + b_i * slot_len, 2)
                c_end = round(min(body_end_limit, c_start + min(4.2, slot_len * 0.72)), 2)
                if c_end <= c_start + 0.1:
                    continue
                card_png = work_dir / f"script{s_idx:02d}_card{beat.beat_index:02d}.png"
                generate_visual_card_png(
                    output_path=card_png,
                    title=beat.visual_card_title,
                    bullets=beat.visual_card_bullets,
                    theme=template.card_theme,
                )
                card_entries.append((card_png, c_start, c_end))

        broll_file = broll_files[(s_idx - 1) % len(broll_files)]
        for var in script.variants:
            video_id = f"script{s_idx:02d}_v{var.variant_index:02d}"
            render_tasks.append(
                {
                    "video_id": video_id,
                    "script_index": s_idx,
                    "variant": var,
                    "broll_video": broll_file,
                    "narration_wav": tts_res.audio_path,
                    "duration_sec": tts_res.duration_sec,
                    "subtitle_path": sub_path,
                    "visual_cards": card_entries,
                    "output_path": videos_dir / f"{video_id}.mp4",
                }
            )

    (work_dir / "scripts_audit.json").write_text(
        json.dumps(scripts_audit, indent=2) + "\n", encoding="utf-8"
    )

    rendered_records: list[RenderedVideoRecord] = []
    if not dry_run:
        def _exec_task(task: dict[str, Any]) -> RenderedVideoRecord:
            var: HookVariant = task["variant"]
            out_path: Path = task["output_path"]
            try:
                enc, elapsed, size_bytes = _render_script_variant(
                    video_id=task["video_id"],
                    broll_video=task["broll_video"],
                    narration_wav=task["narration_wav"],
                    duration_sec=task["duration_sec"],
                    subtitle_path=task["subtitle_path"],
                    visual_cards=task["visual_cards"],
                    variant=var,
                    template=template,
                    output_path=out_path,
                    work_dir=work_dir,
                )
            except Exception as exc:
                # Isolate per-video failure; ensure no partial .mp4 remains and manifest still writes
                out_path.unlink(missing_ok=True)
                return RenderedVideoRecord(
                    video_id=task["video_id"],
                    clip_index=task["script_index"],
                    variant_index=var.variant_index,
                    hook_style=var.hook_style,
                    hook_banner_text=var.hook_banner_text,
                    opening_sfx=var.opening_sfx,
                    visual_variation=var.visual_variation,
                    start_sec=0.0,
                    end_sec=task["duration_sec"],
                    duration_sec=task["duration_sec"],
                    title=var.title,
                    caption=var.caption,
                    hashtags=var.hashtags,
                    output_path=str(out_path),
                    subtitle_path=str(task["subtitle_path"]),
                    encoder_used="none",
                    render_duration_sec=0.0,
                    file_size_bytes=0,
                    qa=QAResult(passed=False, errors=[f"render: {exc}"]),
                    render_error=str(exc)[:2000],
                )
            qa_res = run_qa_checks(out_path, campaign)
            return RenderedVideoRecord(
                video_id=task["video_id"],
                clip_index=task["script_index"],
                variant_index=var.variant_index,
                hook_style=var.hook_style,
                hook_banner_text=var.hook_banner_text,
                opening_sfx=var.opening_sfx,
                visual_variation=var.visual_variation,
                start_sec=0.0,
                end_sec=task["duration_sec"],
                duration_sec=task["duration_sec"],
                title=var.title,
                caption=var.caption,
                hashtags=var.hashtags,
                output_path=str(out_path),
                subtitle_path=str(task["subtitle_path"]),
                encoder_used=enc,
                render_duration_sec=elapsed,
                file_size_bytes=size_bytes,
                qa=qa_res,
            )

        max_workers = max(1, template.resources.local_cpu_slots)
        if max_workers == 1:
            for t in render_tasks:
                rendered_records.append(_exec_task(t))
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_exec_task, t) for t in render_tasks]
                for fut in as_completed(futs):
                    rendered_records.append(fut.result())
            rendered_records.sort(key=lambda r: (r.clip_index, r.variant_index))

    combined_llm = _sum_llm_usages(all_llm_usages)
    manifest = build_run_manifest(
        run_id=resolved_run_id,
        input_source=f"topic:{topic}|broll:{broll_path}",
        resolved_video_path=broll_files[0].resolve(),
        transcript_source=f"tts:{tts_provider.provider_name}",
        transcription_cost_usd=0.0,
        renderer_name=f"engine_b_script_to_short:{template.template_name}",
        campaign=campaign,
        llm_usage=combined_llm,
        videos=rendered_records,
        dry_run=dry_run,
        tts_provider=f"{tts_provider.provider_name}:{tts_provider.voice_name}",
        tts_char_count=total_tts_chars,
        tts_cost_usd=round(total_tts_cost, 8),
    )
    manifest_path = write_manifest(manifest, run_dir / "manifest.json")
    return manifest, manifest_path
