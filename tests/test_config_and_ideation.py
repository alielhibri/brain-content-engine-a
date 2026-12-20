"""Unit tests for CampaignConfig schema, N x M variant strategies, and pluggable interfaces."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.config import CampaignConfig, FacecamBox, FramingMode, Platform, load_campaign_config
from src.ideate import generate_ideation_plan
from src.models import LLMUsage, Transcript, TranscriptSegment, WordTimestamp
from src.pipeline import run_pipeline
from src.providers.base import LLMProvider, LLMResponse
from src.providers.deepseek import DeepSeekProvider
from src.providers.mock import MockLLMProvider
from src.renderers.base import Renderer, RenderJob, RenderResult


def _make_sample_transcript(duration_sec: float = 120.0) -> Transcript:
    segments: list[TranscriptSegment] = []
    words: list[WordTimestamp] = []
    t = 0.0
    idx = 0
    while t < duration_sec - 1.0:
        seg_words = []
        for w in ["This", "moment", "breaks", "every", "rule"]:
            wt = WordTimestamp(word=f"{w}{idx}", start=round(t, 2), end=round(t + 0.35, 2))
            seg_words.append(wt)
            words.append(wt)
            t += 0.4
        segments.append(
            TranscriptSegment(
                start=seg_words[0].start,
                end=seg_words[-1].end,
                text=" ".join(sw.word for sw in seg_words),
                words=seg_words,
            )
        )
        idx += 1
    return Transcript(
        source="sidecar_subtitles",
        language="en",
        duration_sec=duration_sec,
        segments=segments,
        words=words,
        cost_usd=0.0,
    )


def test_campaign_config_validation_rejects_bad_durations() -> None:
    with pytest.raises(ValidationError):
        CampaignConfig(
            campaign_name="bad",
            min_clip_duration_sec=50.0,
            max_clip_duration_sec=30.0,
        )


def test_facecam_box_validation_rejects_out_of_bounds() -> None:
    with pytest.raises(ValidationError):
        FacecamBox(x=0.8, y=0.1, width=0.3, height=0.2)


def test_load_campaign_config_with_cli_overrides(tmp_path: Path) -> None:
    cfg_path = tmp_path / "camp.json"
    cfg_path.write_text(
        json.dumps(
            {
                "campaign_name": "override_test",
                "platform": "youtube_shorts",
                "framing_mode": "streamer_split",
                "num_clips": 2,
                "variants_per_clip": 5,
            }
        ),
        encoding="utf-8",
    )
    cfg = load_campaign_config(
        cfg_path,
        clips_override=5,
        variants_override=2,
        cpu_slots_override=2,
        prefer_vaapi_override=True,
        use_nice_override=False,
    )
    assert cfg.num_clips == 5
    assert cfg.variants_per_clip == 2
    assert cfg.variant_strategy_label == "5x2"
    assert cfg.total_expected_videos == 10
    assert cfg.resources.local_cpu_slots == 2
    assert cfg.resources.prefer_vaapi is True
    assert cfg.resources.use_nice is False


@pytest.mark.parametrize(
    ("num_clips", "variants_per_clip"),
    [(2, 5), (5, 2), (10, 1), (3, 4)],
)
def test_variant_strategies_n_by_m(num_clips: int, variants_per_clip: int) -> None:
    campaign = CampaignConfig(
        campaign_name=f"exp_{num_clips}x{variants_per_clip}",
        platform=Platform.TIKTOK,
        min_clip_duration_sec=25.0,
        max_clip_duration_sec=55.0,
        num_clips=num_clips,
        variants_per_clip=variants_per_clip,
        required_hashtags=["#ad", "#brain"],
        required_disclosures=["Paid sponsorship."],
    )
    transcript = _make_sample_transcript(duration_sec=120.0)
    result = generate_ideation_plan(
        transcript=transcript,
        campaign=campaign,
        provider=MockLLMProvider(),
    )

    assert len(result.plan.clips) == num_clips
    total_variants = sum(len(c.variants) for c in result.plan.clips)
    assert total_variants == num_clips * variants_per_clip

    for clip in result.plan.clips:
        assert campaign.min_clip_duration_sec <= clip.duration_sec <= campaign.max_clip_duration_sec
        assert len(clip.variants) == variants_per_clip
        banner_texts = {v.hook_banner_text for v in clip.variants}
        assert len(banner_texts) == variants_per_clip
        for var in clip.variants:
            assert "#ad" in var.hashtags
            assert "#brain" in var.hashtags
            assert "Paid sponsorship." in var.caption


def test_deepseek_cost_estimation_accounts_for_cache_hits() -> None:
    provider = DeepSeekProvider(api_key="test-key-not-used", model="deepseek-chat")
    # 1M input (500k cached + 500k uncached) + 100k output
    # = 0.5 * 0.27 + 0.5 * 0.07 + 0.1 * 1.10 = 0.135 + 0.035 + 0.11 = 0.28
    cost = provider.estimate_cost_usd(
        input_tokens=1_000_000,
        output_tokens=100_000,
        cached_tokens=500_000,
    )
    assert abs(cost - 0.28) < 1e-6


class _CustomStubLLMProvider(LLMProvider):
    provider_name = "custom_brain_bus"
    model_name = "brain-llm-v2"

    def generate_json(self, **kwargs) -> LLMResponse:
        payload = {
            "clips": [
                {
                    "clip_index": 1,
                    "start_sec": 5.0,
                    "end_sec": 35.0,
                    "retention_reason": "Strong hook",
                    "variants": [
                        {
                            "variant_index": 1,
                            "hook_style": "Curiosity",
                            "hook_banner_text": "CUSTOM PROVIDER TEST",
                            "opening_sfx": "whoosh",
                            "visual_variation": "zoom_punch",
                            "title": "Test Title",
                            "caption": "Test caption",
                            "hashtags": ["#custom"],
                        }
                    ],
                }
            ]
        }
        return LLMResponse(
            content=json.dumps(payload),
            parsed_json=payload,
            usage=LLMUsage(
                provider=self.provider_name,
                model=self.model_name,
                input_tokens=1200,
                output_tokens=300,
                cached_tokens=200,
                total_tokens=1500,
                cost_usd=0.000614,
                latency_sec=0.12,
            ),
        )


class _DummyFutureRenderer(Renderer):
    """Simulates a future HyperFramesRenderer or ThreeJSRenderer dropping into the pipeline."""

    renderer_name = "hyperframes_stub"

    def __init__(self) -> None:
        self.received_jobs: list[RenderJob] = []

    def render_variant(self, job: RenderJob) -> RenderResult:
        self.received_jobs.append(job)
        job.output_path.parent.mkdir(parents=True, exist_ok=True)
        job.output_path.write_bytes(b"stub-video-bytes")
        return RenderResult(
            video_id=job.video_id,
            output_path=job.output_path,
            subtitle_path=job.subtitle_path,
            encoder_used="hyperframes_gpu",
            render_duration_sec=0.25,
            file_size_bytes=16,
        )


def test_pluggable_provider_and_renderer_interfaces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dummy_mp4 = tmp_path / "source.mp4"
    dummy_mp4.write_bytes(b"fake")
    dummy_srt = tmp_path / "source.srt"
    dummy_srt.write_text(
        "1\n00:00:00,000 --> 00:00:40,000\nHello world this is a pluggable test clip.\n",
        encoding="utf-8",
    )

    monkeypatch.setattr("src.ingest.probe_video_duration", lambda _p: 60.0)

    campaign = CampaignConfig(
        campaign_name="pluggable_check",
        framing_mode=FramingMode.PODCAST_CENTER,
        num_clips=1,
        variants_per_clip=1,
        min_clip_duration_sec=25.0,
        max_clip_duration_sec=55.0,
    )
    stub_renderer = _DummyFutureRenderer()
    manifest, manifest_path = run_pipeline(
        input_source=str(dummy_mp4),
        campaign=campaign,
        provider=_CustomStubLLMProvider(),
        renderer=stub_renderer,
        output_root=tmp_path / "out",
        dry_run=True,
    )

    assert manifest_path.exists()
    assert manifest.renderer_name == "hyperframes_stub"
    assert manifest.cost_ledger.llm_provider == "custom_brain_bus"
    assert manifest.cost_ledger.input_tokens == 1200
    assert manifest.cost_ledger.cached_tokens == 200
    assert abs(manifest.cost_ledger.llm_cost_usd - 0.000614) < 1e-9
    assert manifest.commercial_validation_gates.finished is False
