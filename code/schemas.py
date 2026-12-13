"""Strict Pydantic v2 contracts for everything a model is allowed to return."""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    """Reject unknown keys so schema drift fails loudly."""
    model_config = ConfigDict(extra="forbid")


class Placement(Strict):
    ad_variant_id: str
    scope_id: str


class Allocation(Placement):
    allocation_usd: float = Field(ge=0)


class ContributionOverride(Strict):
    """Ad-specific signed terms found in the question text. Python does the arithmetic."""
    ad_variant_id: str
    net_contribution_per_outcome_usd: float = Field(description="Per qualifying outcome, after incentives, before media spend")
    source: str = Field(description="The words in the question that establish this term")


class CreativeRecommendation(Strict):
    ad_variant_id: Optional[str] = None
    element: str
    reference: str
    proposed_change: str
    reason: str
    source_id: str


class Comparison(Strict):
    status: Literal["analyzed", "proposed"]
    comparison_id: Optional[str] = None
    arms: List[str]
    varied: List[str]
    held_fixed: List[str]
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    estimated_cost_usd: Optional[float] = None
    available_for_test_usd: Optional[float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None


class EvidenceRef(Strict):
    source_id: str
    detail: str


class CampaignPlan(Strict):
    allocations: List[Allocation]
    unallocated_budget_usd: float = Field(ge=0)
    contribution_overrides: List[ContributionOverride]
    metric_placements: List[Placement] = Field(description="Every placement to report in decision_metrics")
    creative_recommendations: List[CreativeRecommendation]
    comparisons: List[Comparison]
    evidence_refs: List[EvidenceRef]
    rationale: str


class MediaInspection(Strict):
    ad_id: str
    media_type: str
    summary: str
    visual_elements: List[str]
    on_screen_text: List[str]
    key_timestamps: List[str]
    potential_issues_or_hooks: List[str]


class EvalVerdict(Strict):
    verdict: Literal["PASS", "WARN", "FAIL"]
    rationale_quality: int = Field(ge=1, le=5)
    grounding: int = Field(ge=1, le=5)
    unsupported_claims: List[str]
    reason: str
