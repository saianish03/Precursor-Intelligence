"""The data endpoints' responses (docs/AGENTS_PLAN.md K6, and the frontend's G1, G2, G5): ``Status``,
``FacilityProfile``, ``FacilityPage``, ``Overview`` and ``Ops`` in ``frontend/src/api/openapi.yaml``, field for field. Nested records leave out what the page doesn't need (``v``,
``gold_run_id``, ``ccn``): ``data_as_of`` says the month and the gold run once."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

from precursorintelligence.evidence.contract import EvidenceManifest


class DataAsOf(BaseModel):
    v: str = Field(pattern=r"^20[0-9]{2}-[0-9]{2}$")
    score_month: date
    model_version: int
    gold_run_id: str

    @classmethod
    def of(cls, m: EvidenceManifest) -> DataAsOf:
        """The data version of the month an evidence build is for (A5)."""
        return cls(
            v=m.v,
            score_month=date.fromisoformat(f"{m.v}-01"),
            model_version=m.model_version,
            gold_run_id=m.gold_run_id,
        )


class Status(DataAsOf):
    model_name: str
    candidate: str
    scored_at: str
    gold_verified: bool
    stale_refresh: bool
    n_facilities: int
    flags: list[str]
    decision: str | None
    base_rate: float = Field(description="the champion's test-month base rate")


class FacilityRow(BaseModel):
    ccn: str
    name: str | None
    city: str | None
    state: str | None
    chain_id: str | None
    chain_name: str | None
    beds: float | None
    p: float
    risk_percentile: float
    risk_decile: int = Field(ge=1, le=10, description="1 is the riskiest tenth of the month")


class Facility(FacilityRow):
    address: str | None
    zip: str | None


class Score(BaseModel):
    evidence_id: str
    p: float
    risk_percentile: float
    risk_decile: int


class Reason(BaseModel):
    evidence_id: str
    direction: Literal["raises", "lowers"]
    rank: int
    feature: str
    label: str
    feature_value: str | None
    contribution_logodds: float


class Citation(BaseModel):
    evidence_id: str
    survey_date: date
    ftag: str
    deficiency_category: str
    scope_severity: str = Field(pattern=r"^[A-L]$")
    is_standard: bool
    is_complaint: bool
    correction_date: date | None


class Penalty(BaseModel):
    evidence_id: str
    penalty_date: date
    penalty_type: str
    fine_amount: float | None
    payment_denial_start_date: date | None
    payment_denial_length_days: float | None


class Chain(BaseModel):
    evidence_id: str
    chain_id: str
    chain_name: str | None
    n_facilities: int
    beds: float
    expected_facilities_with_event: float
    p_any_event: float
    bed_weighted_mean_p: float | None
    max_p: float
    worst_ccn: str
    share_top_decile: float


class FacilityProfile(BaseModel):
    data_as_of: DataAsOf
    facility: Facility
    score: Score
    reasons: list[Reason]
    citations: list[Citation] = Field(description="last 36 months, newest first")
    penalties: list[Penalty] = Field(description="last 36 months, newest first")
    chain: Chain | None


class FacilityPage(BaseModel):
    items: list[FacilityRow]
    total: int
    offset: int
    limit: int
    data_as_of: DataAsOf
    missing_ccns: list[str] | None = Field(
        default=None,
        description="Only with ccns, in the order given; the requested CCNs that have no score this month.",
    )


class DecileCount(BaseModel):
    risk_decile: int
    n: int
    mean_p: float


class StateCount(BaseModel):
    state: str | None
    n: int
    n_top_decile: int
    mean_p: float


class Overview(BaseModel):
    data_as_of: DataAsOf
    deciles: list[DecileCount]
    states: list[StateCount]
    riskiest: list[FacilityRow]
    chains: list[Chain]


class Ops(BaseModel):
    """The model page's view of the ops files (``evidence.ops_view``): monitor's status as written, the selected
    candidate's evaluation and the registering gate run's results."""

    status: dict[str, Any] = Field(description="monitor's status/latest.json as written")
    evaluation: dict[str, Any]
    gates: dict[str, Any] | None


class Interval(BaseModel):
    estimate: float
    ci_low: float
    ci_high: float


class PublicRanking(BaseModel):
    base_rate: float
    pr_auc: float
    precision_at_10: float = Field(
        description="the share of the riskiest tenth that had a G to L citation"
    )
    lift_at_10: float = Field(description="precision_at_10 over the base rate")


class PublicEvaluation(BaseModel):
    """The held-out test as the signed-out page shows it (``evidence.ops_view.public_evaluation``)."""

    test_months: list[str]
    rows: int
    positives: int
    ranking: PublicRanking
    pr_auc_interval: Interval
    ece: float
    baselines: dict[str, float] = Field(description="each simple rule's PR-AUC on the same months")


class PublicSummary(BaseModel):
    """``GET /api/v1/public/summary``: the month's aggregates for the signed-out page; no facility-level data."""

    data_as_of: DataAsOf
    scored_at: str
    n_facilities: int
    deciles: list[DecileCount]
    evaluation: PublicEvaluation
