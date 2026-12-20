"""Deterministic offline mock LLM provider for testing any N x M variant configuration."""

from __future__ import annotations

import json
import time
from typing import Any

from src.models import LLMUsage
from src.providers.base import LLMProvider, LLMResponse

HOOK_TEMPLATES: list[dict[str, str]] = [
    {
        "hook_style": "Curiosity",
        "banner_prefix": "NOBODY NOTICED THIS",
        "opening_sfx": "whoosh",
        "visual_variation": "zoom_punch",
        "title_prefix": "The Hidden Detail Everyone Missed",
    },
    {
        "hook_style": "Controversial",
        "banner_prefix": "UNPOPULAR OPINION:",
        "opening_sfx": "vine_boom",
        "visual_variation": "cut_in",
        "title_prefix": "Why Most Creators Get This Dead Wrong",
    },
    {
        "hook_style": "Bold Claim",
        "banner_prefix": "THIS CHANGES EVERYTHING",
        "opening_sfx": "impact",
        "visual_variation": "subtle_push",
        "title_prefix": "The 1 Shift That 10x'd Results",
    },
    {
        "hook_style": "Question",
        "banner_prefix": "WOULD YOU DO THIS?",
        "opening_sfx": "pop",
        "visual_variation": "pan_drift",
        "title_prefix": "Can You Spot the Real Mistake Here?",
    },
    {
        "hook_style": "Climax-Tease",
        "banner_prefix": "WAIT FOR THE ENDING...",
        "opening_sfx": "riser",
        "visual_variation": "static_bold",
        "title_prefix": "Wait Until You Hear What Happened Next",
    },
    {
        "hook_style": "Pattern-Interrupt",
        "banner_prefix": "STOP SCROLLING RIGHT NOW",
        "opening_sfx": "whoosh",
        "visual_variation": "zoom_punch",
        "title_prefix": "Stop Doing This Immediately",
    },
    {
        "hook_style": "Data-Shock",
        "banner_prefix": "99% FAIL THIS STEP",
        "opening_sfx": "impact",
        "visual_variation": "cut_in",
        "title_prefix": "The Stat Nobody Wants to Admit",
    },
]


class MockLLMProvider(LLMProvider):
    """Offline deterministic LLM provider producing valid IdeationPlan JSON for any N x M."""

    provider_name = "mock"
    model_name = "mock-ideator-v1"

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        context: dict[str, Any] | None = None,
    ) -> LLMResponse:
        del json_schema, temperature, max_tokens
        t0 = time.perf_counter()

        ctx = context or {}
        if ctx.get("engine") == "script_to_short":
            return self._generate_script_to_short(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                ctx=ctx,
                t0=t0,
            )

        num_clips = int(ctx.get("num_clips", 2))
        variants_per_clip = int(ctx.get("variants_per_clip", 5))
        min_dur = float(ctx.get("min_clip_duration_sec", 25.0))
        max_dur = float(ctx.get("max_clip_duration_sec", 55.0))
        video_duration = float(ctx.get("video_duration_sec", 120.0))
        campaign_name = str(ctx.get("campaign_name", "campaign"))
        required_hashtags = list(ctx.get("required_hashtags", []))
        required_disclosures = list(ctx.get("required_disclosures", []))

        # Pick target clip duration safely within campaign bounds and video length
        target_dur = min(max_dur - 1.0, max(min_dur + 2.0, min_dur + (max_dur - min_dur) * 0.35))
        if target_dur > video_duration:
            target_dur = max(1.0, video_duration - 0.5)

        usable_span = max(0.0, video_duration - target_dur)
        clips: list[dict[str, Any]] = []

        for clip_idx in range(1, num_clips + 1):
            if num_clips == 1 or usable_span <= 0.1:
                start_sec = 0.0
            else:
                # Evenly space clip starts across the source video
                start_sec = round((clip_idx - 1) * (usable_span / (num_clips - 1)), 2)
            end_sec = round(min(video_duration, start_sec + target_dur), 2)
            if end_sec - start_sec < min_dur and video_duration >= min_dur:
                start_sec = round(max(0.0, end_sec - min_dur), 2)

            variants: list[dict[str, Any]] = []
            for var_idx in range(1, variants_per_clip + 1):
                tpl = HOOK_TEMPLATES[(var_idx - 1) % len(HOOK_TEMPLATES)]
                suffix = f" #{var_idx}" if var_idx > len(HOOK_TEMPLATES) else ""
                style_name = f"{tpl['hook_style']}{suffix}"
                banner_text = f"{tpl['banner_prefix']} (CLIP {clip_idx}{suffix.replace(' #', ' V') if suffix else ''})"
                disclosure_str = (" " + " ".join(required_disclosures)) if required_disclosures else ""
                hashtags = list(
                    dict.fromkeys(
                        required_hashtags + ["#shorts", f"#{campaign_name.lower().replace(' ', '_')}"]
                    )
                )
                variants.append(
                    {
                        "variant_index": var_idx,
                        "hook_style": style_name,
                        "hook_banner_text": banner_text,
                        "opening_sfx": tpl["opening_sfx"],
                        "visual_variation": tpl["visual_variation"],
                        "title": f"{tpl['title_prefix']} — Clip {clip_idx} V{var_idx}",
                        "caption": (
                            f"[{style_name}] High-retention moment from Clip {clip_idx} "
                            f"({start_sec:.0f}s-{end_sec:.0f}s).{disclosure_str}"
                        ).strip(),
                        "hashtags": hashtags,
                    }
                )

            clips.append(
                {
                    "clip_index": clip_idx,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "retention_reason": (
                        f"High-energy narrative arc with strong opening tension and payoff "
                        f"({start_sec:.1f}s to {end_sec:.1f}s)."
                    ),
                    "variants": variants,
                }
            )

        payload = {"clips": clips}
        content = json.dumps(payload, indent=2)

        # Deterministic token approximation (~4 chars/token) with $0.00 actual spend
        input_tokens = max(1, (len(system_prompt) + len(user_prompt)) // 4)
        output_tokens = max(1, len(content) // 4)
        usage = LLMUsage(
            provider=self.provider_name,
            model=self.model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=0,
            total_tokens=input_tokens + output_tokens,
            cost_usd=0.0,
            latency_sec=round(time.perf_counter() - t0, 4),
        )
        return LLMResponse(content=content, parsed_json=payload, usage=usage)

    def _generate_script_to_short(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        ctx: dict[str, Any],
        t0: float,
    ) -> LLMResponse:
        stage = str(ctx.get("pass", "writer"))
        topic = str(ctx.get("topic", "AI workflow automation"))
        niche = str(ctx.get("niche", "Tech & AI"))
        script_idx = int(ctx.get("script_index", 1))
        variants_per_script = int(ctx.get("variants_per_script", 3))
        required_hashtags = list(ctx.get("required_hashtags", []))
        required_disclosures = list(ctx.get("required_disclosures", []))

        if stage == "critic":
            # Deterministic high score (9/10) for mock runs; tests can override via custom provider
            score = int(ctx.get("mock_critic_score", 9))
            payload: dict[str, Any] = {
                "hook_score": score,
                "critique_notes": (
                    "Strong pattern interrupt and curiosity gap."
                    if score >= 8
                    else "Hook needs sharper tension in the first 2 seconds."
                ),
                "improved_hook": None if score >= 8 else f"Stop everything—this {topic} trick changes the game.",
            }
        else:
            disclosure_str = (" " + " ".join(required_disclosures)) if required_disclosures else ""
            hashtags = list(dict.fromkeys(required_hashtags + ["#shorts", f"#script{script_idx}"]))
            variants: list[dict[str, Any]] = []
            for v_idx in range(1, variants_per_script + 1):
                tpl = HOOK_TEMPLATES[(v_idx - 1) % len(HOOK_TEMPLATES)]
                suffix = f" #{v_idx}" if v_idx > len(HOOK_TEMPLATES) else ""
                style_name = f"{tpl['hook_style']}{suffix}"
                variants.append(
                    {
                        "variant_index": v_idx,
                        "hook_style": style_name,
                        "hook_banner_text": f"{tpl['banner_prefix']} (S{script_idx} V{v_idx})",
                        "opening_sfx": tpl["opening_sfx"],
                        "visual_variation": tpl["visual_variation"],
                        "title": f"{topic[:48]} — {tpl['title_prefix']} (S{script_idx} V{v_idx})",
                        "caption": f"[{niche}] {topic} breakdown ({style_name}).{disclosure_str}".strip(),
                        "hashtags": hashtags,
                    }
                )

            hook_text = (
                f"Most people completely miss this {topic} breakthrough, and it is costing them hours every single week."
                if stage != "writer_rewrite"
                else f"Stop scrolling—this single {topic} shift saves five hours a week starting today."
            )
            payload = {
                "script_index": script_idx,
                "hook": hook_text,
                "beats": [
                    {
                        "beat_index": 1,
                        "spoken_text": (
                            f"First, look at what actually happens when you approach {topic} the old manual way. "
                            "You burn half your energy switching tabs and repeating steps that software handles in milliseconds."
                        ),
                        "visual_card_title": "THE OLD WAY VS NEW WAY",
                        "visual_card_bullets": [
                            "Manual: 45 min per batch",
                            "Automated: under 30 sec",
                            "Zero extra GPU needed",
                        ],
                        "sfx_cue": "whoosh",
                    },
                    {
                        "beat_index": 2,
                        "spoken_text": (
                            f"Second, here is the three-part {niche} system top creators use right now. "
                            "Lock your opening three-second hook, pair it with crisp visual callout cards, "
                            "and test multiple variants from the exact same core script."
                        ),
                        "visual_card_title": "3-STEP RETENTION SYSTEM",
                        "visual_card_bullets": [
                            "1. Pattern-interrupt 3s hook",
                            "2. Timed visual callout cards",
                            "3. Multi-variant A/B testing",
                        ],
                        "sfx_cue": "pop",
                    },
                    {
                        "beat_index": 3,
                        "spoken_text": (
                            "Third, track your actual cost per finished video and run every render through an automated "
                            "quality gate before scheduling so broken frames or silent audio never reach your audience."
                        ),
                        "visual_card_title": "ZERO-LEAK QA + COST LEDGER",
                        "visual_card_bullets": [
                            "Exact token + TTS tracking",
                            "1080x1920 deterministic QA",
                            "Official API scheduling",
                        ],
                        "sfx_cue": "impact",
                    },
                ],
                "loop_ending": (
                    f"And once you plug this back into your daily workflow, you will immediately see why..."
                ),
                "title": f"{topic[:60]} — {niche} Breakdown #{script_idx}",
                "caption": f"{topic} full {niche} breakdown.{disclosure_str}".strip(),
                "hashtags": hashtags,
                "variants": variants,
            }

        content = json.dumps(payload, indent=2)
        input_tokens = max(1, (len(system_prompt) + len(user_prompt)) // 4)
        output_tokens = max(1, len(content) // 4)
        usage = LLMUsage(
            provider=self.provider_name,
            model=self.model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=0,
            total_tokens=input_tokens + output_tokens,
            cost_usd=0.0,
            latency_sec=round(time.perf_counter() - t0, 4),
        )
        return LLMResponse(content=content, parsed_json=payload, usage=usage)
