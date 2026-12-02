"""K3 (docs/AGENTS_PLAN.md): the brief endpoints, on ``LLM_ROUTERS`` (sign-in, the daily cap, one log line per call).

- ``POST /api/v1/facilities/{ccn}/brief``: Agent 1's brief on one facility (body: a ``question_type``).

The agent runs on the app's one runtime (``llm.run_llm``) over the month's evidence (``evidence.evidence_of``), with
its tools bound to the path's CCN. A CCN with no score this month has nothing in the evidence (citations and
penalties are kept for scored facilities only), so it is a 404 before any model call. ``POST /portfolio/brief``
comes with Agent 4 (H3).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Path, Request

from precursorintelligence.agents.facility_investigation import (
    InvestigationTools,
    facility_investigation,
)
from precursorintelligence.agents.tools.evidence import ToolTimeout

from ..errors import ApiError
from ..evidence import evidence_of
from ..llm import run_llm
from ..schemas.brief import BriefRequest, FacilityBrief
from ..schemas.data import DataAsOf

router = APIRouter(tags=["briefs"])

AGENT_1 = facility_investigation()  # without Agent 2 until it runs on run_agent (F3)

CcnPath = Annotated[str, Path(pattern=r"^[0-9A-Z]{6}$", description="6 characters, 0-9 and A-Z")]


@router.post("/facilities/{ccn}/brief", summary="Agent 1's brief on why one facility is risky")
async def facility_brief(request: Request, ccn: CcnPath, body: BriefRequest) -> FacilityBrief:
    evidence = await evidence_of(request)
    try:
        scored = await evidence.tools.get_facility_score(ccn) is not None
    except ToolTimeout:
        raise ApiError(
            503, "evidence_unavailable", "This month's data can't be read right now."
        ) from None
    if not scored:
        raise ApiError(404, "not_found", f"No facility with CCN {ccn} was scored this month.")
    outcome = await run_llm(
        request,
        AGENT_1,
        {"ccn": ccn, "question_type": body.question_type},
        data=evidence.data,
        tools=InvestigationTools(evidence.tools, ccn),
    )
    brief = outcome.output
    return FacilityBrief.model_validate(
        {**brief.model_dump(), "data_as_of": DataAsOf.of(evidence.source.manifest)}
    )
