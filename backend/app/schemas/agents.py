"""The response bodies of the LLM endpoints (docs/AGENTS_PLAN.md K3-K5): an agent's answer as the API serves it.

They match ``frontend/src/api/openapi.yaml``. An agent's output type hides from the model's schema what ``run_agent``
stamps or the code fills (``data_as_of``, the caveat, ``fallback``, Agent 3's facts), so the API declares its own
body with every field visible, and ``data_as_of`` as the full data-version object (A5).
"""

from __future__ import annotations

from typing import Annotated, Literal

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
from precursorintelligence.agents.portfolio_briefing import (
    BookFacts,
    ChainFact,
    ExecutiveBrief,
    TopFacility,
)
from precursorintelligence.agents.tools.evidence import Mover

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


class PortfolioRequest(BaseModel):
    """An insurer's book: CCNs, 1 to ``inputs.portfolio_max_ccns`` (500). Each is checked and repeats count once; a
    malformed one, an empty book or one too long is a 400 before any model call."""

    model_config = ConfigDict(extra="forbid")

    # a hard bound on the request itself, far above the book limit (checked by Agent 4's input, B1), so a huge body
    # is refused before every item is read
    ccns: list[Annotated[str, Field(max_length=16)]] = Field(min_length=1, max_length=5000)


class PortfolioBrief(BaseModel):
    """``POST /api/v1/portfolio/brief`` (K3, H3): Agent 4's ``ExecutiveBrief``. The facts (``book``, ``chains``,
    ``top``, ``movers``) come from the month's records in code; ``summary`` and the three sections are the model's
    (or the fallback template's, when ``fallback`` is true)."""

    book: BookFacts | None
    chains: list[ChainFact]
    top: list[TopFacility] = Field(
        description="the book's riskiest facilities; `briefed` false (and no summary) when no Agent 1 brief is "
        "cached for one yet"
    )
    movers: list[Mover] = Field(
        description="the book's largest rises in estimated probability since `book.prev_v`; empty without one"
    )
    summary: str
    sections: list[Section] = Field(
        description='"Risk mix", "Riskiest facilities" and "Chains", each with the records it rests on'
    )
    evidence_ids: list[str]
    data_as_of: DataAsOf
    caveat: str
    fallback: bool = Field(
        description="true when the fixed template answered instead of the model (B9)"
    )

    @classmethod
    def of(cls, brief: ExecutiveBrief, data_as_of: DataAsOf) -> PortfolioBrief:
        return cls.model_validate(
            {**brief.model_dump(exclude={"data_as_of"}), "data_as_of": data_as_of.model_dump()}
        )
