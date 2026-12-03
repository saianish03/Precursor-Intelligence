"""The response bodies of the LLM endpoints (docs/AGENTS_PLAN.md K3-K5): an agent's answer as the API serves it.

They match ``frontend/src/api/openapi.yaml``. An agent's output type hides from the model's schema what ``run_agent``
stamps or the code fills (``data_as_of``, the caveat, ``fallback``, Agent 3's facts), so the API declares its own
body with every field visible, and ``data_as_of`` as the full data-version object (A5).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from precursorintelligence.agents.facility_investigation import InvestigationBrief, QuestionType
from precursorintelligence.agents.model_ops import (
    ChampionFacts,
    DecisionFacts,
    DriftFacts,
    GateFact,
    OpsFile,
    OpsReport,
)
from precursorintelligence.agents.outputs import Section

from .data import DataAsOf


class OpsReportBody(BaseModel):
    """``GET /api/v1/ops/report`` (K5): Agent 3's ``OpsReport``. The facts (champion, last decision, gates, drift,
    missing files) come from the ops records in code; the summary and the section are the model's (or the fallback
    template's, when ``fallback`` is true)."""

    summary: str
    sections: list[Section]
    champion: ChampionFacts | None
    last_decision: DecisionFacts | None
    gates: list[GateFact]
    drift: DriftFacts | None
    missing: list[OpsFile]
    gold_verified: bool | None
    evidence_ids: list[str]
    caveat: str
    fallback: bool
    data_as_of: DataAsOf

    @classmethod
    def of(cls, report: OpsReport, data_as_of: DataAsOf) -> OpsReportBody:
        return cls.model_validate(
            {**report.model_dump(exclude={"data_as_of"}), "data_as_of": data_as_of.model_dump()}
        )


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


class FacilityBrief(BaseModel):
    """``POST /api/v1/facilities/{ccn}/brief`` (K3): Agent 1's ``InvestigationBrief``."""

    ccn: str
    question_type: QuestionType
    risk: Risk | None = Field(description="copied from the facility's score record")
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

    @classmethod
    def of(cls, brief: InvestigationBrief, data_as_of: DataAsOf) -> FacilityBrief:
        return cls.model_validate(
            {**brief.model_dump(exclude={"data_as_of"}), "data_as_of": data_as_of.model_dump()}
        )
