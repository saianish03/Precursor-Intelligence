"""The data endpoints' responses (docs/AGENTS_PLAN.md K6): ``Status`` and ``FacilityProfile`` in
``frontend/src/api/openapi.yaml``, field for field. Nested records leave out what the page doesn't need (``v``,
``gold_run_id``, ``ccn``): ``data_as_of`` says the month and the gold run once."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class DataAsOf(BaseModel):
    v: str = Field(pattern=r"^20[0-9]{2}-[0-9]{2}$")
    score_month: date
    model_version: int
    gold_run_id: str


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
