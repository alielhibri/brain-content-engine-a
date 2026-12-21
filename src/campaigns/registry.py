"""Commercial Campaign Registry & Eligibility Tracker (SQLite + Engine A config export)."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.config import CampaignConfig, FramingMode, Platform
from src.publish.ledger import ContentLedger, DEFAULT_DB_PATH, _atomic_write_json

PayoutModel = Literal["per_1k_views", "fixed_per_video", "affiliate"]
CampaignStatus = Literal["active", "paused", "closed", "ineligible"]

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_SAFE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,95}$")


class CampaignEligibilityError(ValueError):
    """Raised when attempting to export or launch a campaign marked ineligible."""


def slugify_campaign_id(name: str) -> str:
    slug = _SLUG_RE.sub("_", name.strip().lower()).strip("_")
    slug = slug[:80].strip("_")
    if not slug or not slug[0].isalnum():
        slug = f"camp_{slug}" if slug else "campaign"
    return slug


def _parse_str_list(raw: str | list[str] | None) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    text = str(raw).strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except json.JSONDecodeError:
            pass
    return [part.strip() for part in re.split(r"[,;\n]+", text) if part.strip()]


class CommercialCampaign(BaseModel):
    """Structured commercial campaign record (Section 2.4–2.5)."""

    model_config = ConfigDict(extra="forbid")

    campaign_id: str = Field(default="", max_length=96)
    name: str = Field(..., min_length=1, max_length=160)
    platform: str = Field(default="whop", min_length=1, max_length=64)
    brand: str = Field(default="", max_length=120)
    eligible: bool = True
    eligibility_notes: str = Field(default="", max_length=500)
    payout_model: PayoutModel = "per_1k_views"
    payout_rate_usd: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    max_payout_usd: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    remaining_budget_usd: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    deadline_utc: str = Field(default="", max_length=64)
    min_duration_sec: float = Field(default=25.0, ge=5.0, le=180.0, allow_inf_nan=False)
    max_duration_sec: float = Field(default=55.0, ge=5.0, le=180.0, allow_inf_nan=False)
    required_disclosures: list[str] = Field(default_factory=list)
    authorized_sources: list[str] = Field(default_factory=list)
    status: CampaignStatus = "active"
    priority_score: float = Field(default=0.0, ge=-1000.0, le=1000.0, allow_inf_nan=False)
    created_at: str = ""
    updated_at: str = ""

    @field_validator("required_disclosures", "authorized_sources", mode="before")
    @classmethod
    def _coerce_lists(cls, v: Any) -> list[str]:
        return _parse_str_list(v)

    @field_validator("name", "platform", "brand", "eligibility_notes", "deadline_utc")
    @classmethod
    def _strip_and_reject_nul(cls, v: str) -> str:
        if "\x00" in v:
            raise ValueError("Field must not contain NUL bytes")
        return v.strip()

    @field_validator("deadline_utc")
    @classmethod
    def _validate_deadline(cls, v: str) -> str:
        if not v:
            return ""
        try:
            datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"deadline_utc must be a valid ISO-8601 timestamp (got {v!r})") from exc
        return v

    @model_validator(mode="after")
    def _validate_bounds_and_id(self) -> CommercialCampaign:
        if not self.campaign_id:
            self.campaign_id = slugify_campaign_id(self.name)
        else:
            cleaned = self.campaign_id.strip().lower()
            if not _SAFE_ID_RE.match(cleaned):
                raise ValueError(
                    f"campaign_id must match ^[a-z0-9][a-z0-9_-]{{0,95}}$ (got {self.campaign_id!r})"
                )
            self.campaign_id = cleaned

        for fld in ("payout_rate_usd", "max_payout_usd", "remaining_budget_usd", "priority_score"):
            val = getattr(self, fld)
            if not math.isfinite(val):
                raise ValueError(f"{fld} must be finite")

        if self.max_duration_sec < self.min_duration_sec:
            raise ValueError("max_duration_sec must be >= min_duration_sec")

        if not self.eligible and self.status == "active":
            self.status = "ineligible"
        return self

    def to_engine_a_config(
        self,
        *,
        target_platform: Platform = Platform.YOUTUBE_SHORTS,
        framing_mode: FramingMode = FramingMode.PODCAST_SMART,
        num_clips: int = 5,
        variants_per_clip: int = 2,
    ) -> CampaignConfig:
        """Build a validated Engine A CampaignConfig from this commercial campaign record."""
        return CampaignConfig(
            campaign_name=self.campaign_id,
            platform=target_platform,
            min_clip_duration_sec=self.min_duration_sec,
            max_clip_duration_sec=self.max_duration_sec,
            framing_mode=framing_mode,
            num_clips=num_clips,
            variants_per_clip=variants_per_clip,
            required_hashtags=["#shorts"],
            required_disclosures=list(self.required_disclosures),
        )


def _row_to_campaign(row: dict[str, Any]) -> CommercialCampaign:
    return CommercialCampaign(
        campaign_id=str(row["campaign_id"]),
        name=str(row["name"]),
        platform=str(row["platform"]),
        brand=str(row.get("brand") or ""),
        eligible=bool(row.get("eligible", 0)),
        eligibility_notes=str(row.get("eligibility_notes") or ""),
        payout_model=row.get("payout_model", "per_1k_views"),
        payout_rate_usd=float(row.get("payout_rate_usd") or 0.0),
        max_payout_usd=float(row.get("max_payout_usd") or 0.0),
        remaining_budget_usd=float(row.get("remaining_budget_usd") or 0.0),
        deadline_utc=str(row.get("deadline_utc") or ""),
        min_duration_sec=float(row.get("min_duration_sec") or 25.0),
        max_duration_sec=float(row.get("max_duration_sec") or 55.0),
        required_disclosures=_parse_str_list(row.get("required_disclosures")),
        authorized_sources=_parse_str_list(row.get("authorized_sources_json")),
        status=row.get("status", "active"),
        priority_score=float(row.get("priority_score") or 0.0),
        created_at=str(row.get("created_at") or ""),
        updated_at=str(row.get("updated_at") or ""),
    )


class CampaignRegistry:
    """High-level interface for commercial campaign tracking and eligibility-gated export."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.ledger = ContentLedger(db_path=db_path)

    def upsert(self, campaign: CommercialCampaign) -> CommercialCampaign:
        row = self.ledger.upsert_campaign(
            campaign_id=campaign.campaign_id,
            name=campaign.name,
            platform=campaign.platform,
            brand=campaign.brand,
            eligible=campaign.eligible,
            eligibility_notes=campaign.eligibility_notes,
            payout_model=campaign.payout_model,
            payout_rate_usd=campaign.payout_rate_usd,
            max_payout_usd=campaign.max_payout_usd,
            remaining_budget_usd=campaign.remaining_budget_usd,
            deadline_utc=campaign.deadline_utc,
            min_duration_sec=campaign.min_duration_sec,
            max_duration_sec=campaign.max_duration_sec,
            required_disclosures=json.dumps(campaign.required_disclosures, ensure_ascii=False),
            authorized_sources_json=json.dumps(campaign.authorized_sources, ensure_ascii=False),
            status=campaign.status,
            priority_score=campaign.priority_score,
        )
        return _row_to_campaign(row)

    def get(self, campaign_id: str) -> CommercialCampaign | None:
        row = self.ledger.get_campaign(campaign_id.strip().lower())
        return _row_to_campaign(row) if row is not None else None

    def list(
        self,
        *,
        eligible_only: bool = False,
        status: CampaignStatus | None = None,
    ) -> list[CommercialCampaign]:
        rows = self.ledger.list_campaigns(eligible_only=eligible_only, status=status)
        return [_row_to_campaign(r) for r in rows]

    def delete(self, campaign_id: str) -> bool:
        return self.ledger.delete_campaign(campaign_id.strip().lower())

    def export_engine_a_config(
        self,
        *,
        campaign_id: str,
        out_path: Path | str,
        force: bool = False,
        target_platform: Platform = Platform.YOUTUBE_SHORTS,
        framing_mode: FramingMode = FramingMode.PODCAST_SMART,
        num_clips: int = 5,
        variants_per_clip: int = 2,
    ) -> tuple[CampaignConfig, Path, list[str]]:
        """Export an Engine A CampaignConfig JSON after enforcing the eligibility gate."""
        camp = self.get(campaign_id)
        if camp is None:
            raise KeyError(f"Campaign not found: {campaign_id}")

        warnings: list[str] = []
        if not camp.eligible or camp.status == "ineligible":
            reason = camp.eligibility_notes or "marked ineligible"
            if not force:
                raise CampaignEligibilityError(
                    f"Campaign '{camp.campaign_id}' is ineligible ({reason}). "
                    "Pass --force to override eligibility gate."
                )
            warnings.append(
                f"ELIGIBILITY OVERRIDE: Exporting ineligible campaign '{camp.campaign_id}' ({reason})."
            )
        elif camp.status in ("paused", "closed"):
            if not force:
                raise CampaignEligibilityError(
                    f"Campaign '{camp.campaign_id}' has status '{camp.status}'. "
                    "Pass --force to override."
                )
            warnings.append(
                f"STATUS OVERRIDE: Exporting {camp.status} campaign '{camp.campaign_id}'."
            )

        cfg = camp.to_engine_a_config(
            target_platform=target_platform,
            framing_mode=framing_mode,
            num_clips=num_clips,
            variants_per_clip=variants_per_clip,
        )
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(dest, cfg.model_dump(mode="json"))
        return cfg, dest, warnings
