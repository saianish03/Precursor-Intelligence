"""The response bodies of the LLM endpoints (docs/AGENTS_PLAN.md K3-K5): an agent's answer as the API serves it.

They match ``frontend/src/api/openapi.yaml``. An agent's output type hides from the model's schema what ``run_agent``
stamps or the code fills (``data_as_of``, the caveat, ``fallback``, Agent 3's facts), so the API declares its own
body with every field visible, and ``data_as_of`` as the full data-version object (A5).
"""

from __future__ import annotations

from pydantic import BaseModel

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
