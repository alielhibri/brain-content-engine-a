"""Step 2 — Moment Picker & Hook Variant Generator.

Uses the pluggable LLMProvider with strict Pydantic JSON schema validation
to select the top `num_clips` moments within campaign duration bounds and
generate `variants_per_clip` distinct 3-second opening hook variants per clip.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from src.config import CampaignConfig
from src.models import IdeationPlan, LLMUsage, Transcript
from src.providers.base import LLMProvider

AVAILABLE_SFX_TAGS = ["whoosh", "vine_boom", "impact", "pop", "riser"]
AVAILABLE_VISUAL_VARIATIONS = ["zoom_punch", "subtle_push", "cut_in", "static_bold", "pan_drift"]


@dataclass
class IdeationResult:
    plan: IdeationPlan
    usage: LLMUsage


def _format_transcript_for_llm(transcript: Transcript, max_chars: int = 24000) -> str:
    lines: list[str] = []
    total = 0
    for seg in transcript.segments:
        line = f"[{seg.start:06.2f}s - {seg.end:06.2f}s] {seg.text}"
        if total + len(line) > max_chars:
            lines.append("... [transcript truncated for context budget]")
            break
        lines.append(line)
        total += len(line) + 1
    if not lines and transcript.words:
        joined = " ".join(f"{w.word}({w.start:.1f})" for w in transcript.words[:400])
        return joined
    return "\n".join(lines)


def _build_prompts(campaign: CampaignConfig, transcript: Transcript) -> tuple[str, str]:
    system_prompt = (
        "You are an elite short-form commercial video producer for Brain Content Division.\n"
        "Select the highest-retention clip moments from a timestamped transcript and create "
        "distinct 3-second opening hook variants for A/B/N testing.\n"
        "Return ONLY valid JSON matching the requested schema. No markdown fences or commentary."
    )

    schema_hint = {
        "clips": [
            {
                "clip_index": 1,
                "start_sec": 10.0,
                "end_sec": 45.0,
                "retention_reason": "Why this moment holds viewer attention",
                "variants": [
                    {
                        "variant_index": 1,
                        "hook_style": "Curiosity | Controversial | Bold Claim | Question | Climax-Tease",
                        "hook_banner_text": "SHORT PUNCHY 3-SECOND TOP BANNER (3-7 WORDS)",
                        "opening_sfx": "one of: " + ", ".join(AVAILABLE_SFX_TAGS),
                        "visual_variation": "one of: " + ", ".join(AVAILABLE_VISUAL_VARIATIONS),
                        "title": "Platform post title",
                        "caption": "Engaging caption including required disclosures",
                        "hashtags": ["#tag1", "#tag2"],
                    }
                ],
            }
        ]
    }

    user_prompt = (
        f"Campaign: {campaign.campaign_name}\n"
        f"Platform: {campaign.platform.value}\n"
        f"Source video duration: {transcript.duration_sec:.2f}s\n"
        f"Required clip count (num_clips): {campaign.num_clips}\n"
        f"Required variants per clip (variants_per_clip): {campaign.variants_per_clip}\n"
        f"Clip duration bounds: {campaign.min_clip_duration_sec:.1f}s to {campaign.max_clip_duration_sec:.1f}s\n"
        f"Required hashtags (MUST appear in every variant): {campaign.required_hashtags}\n"
        f"Required disclosures (MUST appear in every caption): {campaign.required_disclosures}\n\n"
        f"Strict JSON structure:\n{json.dumps(schema_hint, indent=2)}\n\n"
        f"Rules:\n"
        f"- Output EXACTLY {campaign.num_clips} clips.\n"
        f"- Each clip MUST have EXACTLY {campaign.variants_per_clip} distinct variants.\n"
        f"- Every clip must satisfy {campaign.min_clip_duration_sec} <= (end_sec - start_sec) <= {campaign.max_clip_duration_sec} "
        f"and 0 <= start_sec < end_sec <= {transcript.duration_sec:.2f}.\n"
        f"- Each variant within a clip MUST use a distinct hook_style and hook_banner_text.\n\n"
        f"Transcript:\n{_format_transcript_for_llm(transcript)}"
    )
    return system_prompt, user_prompt


def _validate_and_enforce_campaign_rules(
    plan: IdeationPlan,
    campaign: CampaignConfig,
    video_duration_sec: float,
) -> IdeationPlan:
    """Strictly validate clip counts, variant counts, duration bounds, and required metadata."""
    if len(plan.clips) != campaign.num_clips:
        raise ValueError(
            f"Ideation returned {len(plan.clips)} clips, expected exactly {campaign.num_clips}"
        )

    for clip in plan.clips:
        if len(clip.variants) != campaign.variants_per_clip:
            raise ValueError(
                f"Clip {clip.clip_index} returned {len(clip.variants)} variants, "
                f"expected exactly {campaign.variants_per_clip}"
            )

        if clip.end_sec > video_duration_sec + 0.25:
            raise ValueError(
                f"Clip {clip.clip_index} end_sec={clip.end_sec} exceeds video duration {video_duration_sec}"
            )
        dur = clip.end_sec - clip.start_sec
        if dur < campaign.min_clip_duration_sec - 0.5 or dur > campaign.max_clip_duration_sec + 0.5:
            raise ValueError(
                f"Clip {clip.clip_index} duration {dur:.2f}s outside campaign bounds "
                f"[{campaign.min_clip_duration_sec}, {campaign.max_clip_duration_sec}]"
            )

        # Enforce required hashtags and disclosures deterministically
        for var in clip.variants:
            normalized_tags = [
                t if t.startswith("#") else f"#{t}" for t in var.hashtags if t.strip()
            ]
            for req_tag in campaign.required_hashtags:
                norm_req = req_tag if req_tag.startswith("#") else f"#{req_tag}"
                if norm_req.lower() not in {t.lower() for t in normalized_tags}:
                    normalized_tags.append(norm_req)
            var.hashtags = normalized_tags

            for disc in campaign.required_disclosures:
                if disc.lower() not in var.caption.lower():
                    var.caption = f"{var.caption.rstrip()} {disc}".strip()

    return plan


def generate_ideation_plan(
    *,
    transcript: Transcript,
    campaign: CampaignConfig,
    provider: LLMProvider,
) -> IdeationResult:
    """Run Step 2 ideation via the given LLMProvider and validate against campaign rules."""
    system_prompt, user_prompt = _build_prompts(campaign, transcript)
    context: dict[str, Any] = {
        "num_clips": campaign.num_clips,
        "variants_per_clip": campaign.variants_per_clip,
        "min_clip_duration_sec": campaign.min_clip_duration_sec,
        "max_clip_duration_sec": campaign.max_clip_duration_sec,
        "video_duration_sec": transcript.duration_sec,
        "campaign_name": campaign.campaign_name,
        "required_hashtags": campaign.required_hashtags,
        "required_disclosures": campaign.required_disclosures,
    }

    response = provider.generate_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        json_schema=IdeationPlan.model_json_schema(),
        context=context,
    )

    raw_json = response.parsed_json if response.parsed_json is not None else json.loads(response.content)
    plan = IdeationPlan.model_validate(raw_json)
    plan = _validate_and_enforce_campaign_rules(plan, campaign, transcript.duration_sec)
    return IdeationResult(plan=plan, usage=response.usage)
