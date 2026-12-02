"""The brief endpoints' requests and responses (docs/AGENTS_PLAN.md K3). A brief is the agent's answer with its
``data_as_of`` widened to the full data version (A5): the month, the model version and the gold run, from the
evidence manifest of the month it was written from."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from precursorintelligence.agents.facility_investigation import QuestionType

from .data import DataAsOf


class BriefRequest(BaseModel):
    """What to brief on: a ``question_type`` from Agent 1's fixed list, never free text (cache keys, L11)."""

    model_config = ConfigDict(extra="forbid")

    question_type: QuestionType = "overview"


class Risk(BaseModel):
    p: float
    risk_decile: int = Field(description="1 is the riskiest tenth of the month")
    risk_percentile: float
    evidence_id: str


class Driver(BaseModel):
    label: str = Field(description="the reason record's own wording, copied from it")
    direction: Literal["raises", "lowers"]
    evidence_id: str


class Section(BaseModel):
    title: str
    body: str
    evidence_ids: list[str]


class FacilityBrief(BaseModel):
    """Agent 1's ``InvestigationBrief``, as served."""

    ccn: str
    question_type: QuestionType
    risk: Risk | None = Field(description="null for a facility with no score this month")
    summary: str
    drivers: list[Driver]
    sections: list[Section] = Field(
        description='"Recent citations", "Penalties" and "What to look at", each with the records it rests on'
    )
    evidence_ids: list[str]
    data_as_of: DataAsOf
    caveat: str
    fallback: bool = Field(
        description="true when the fixed template answered instead of the model (B9)"
    )
