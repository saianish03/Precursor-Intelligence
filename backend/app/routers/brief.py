"""K3 (docs/AGENTS_PLAN.md): the brief endpoints, on ``LLM_ROUTERS`` (sign-in, the daily cap, one log line per call).

- ``POST /api/v1/facilities/{ccn}/brief``: Agent 1's brief on one facility (body: a ``question_type``).

The agent runs on the app's one runtime (``llm.run_llm``) over the month's evidence (``evidence.evidence_of``), with
its tools bound to the path's CCN. The request is built by ``facility_investigation.brief_request``, as L11's
pre-build builds it, so an ``overview`` the pre-build cached is this endpoint's cache hit (one key, built in one place). A CCN with no score this month has nothing in the evidence (citations and
penalties are kept for scored facilities only), so it is a 404 before any model call. ``POST /portfolio/brief``
comes with Agent 4 (H3).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Body, Request

from precursorintelligence.agents.facility_investigation import brief_request
from precursorintelligence.agents.tools.evidence import ToolTimeout

from ..errors import ApiError
from ..evidence import evidence_of
from ..llm import run_llm
from ..schemas.agents import BriefRequest, FacilityBrief
from ..schemas.data import DataAsOf
from .data import CcnPath

router = APIRouter(tags=["agents"])


@router.post("/facilities/{ccn}/brief", summary="Agent 1's brief on why one facility is risky")
async def facility_brief(
    request: Request,
    ccn: CcnPath,
    body: Annotated[BriefRequest, Body(default_factory=BriefRequest)],  # no body: an overview
) -> FacilityBrief:
    evidence = await evidence_of(request)
    try:
        scored = await evidence.tools.get_facility_score(ccn) is not None
    except ToolTimeout:
        raise ApiError(
            503, "evidence_unavailable", "This month's data can't be read right now."
        ) from None
    if not scored:
        raise ApiError(404, "not_found", f"No facility with CCN {ccn} was scored this month.")
    # without Agent 2 until it runs on run_agent (F3); when it joins, pass it here and the pre-build takes it alike
    req = brief_request(evidence.tools, evidence.data, ccn, body.question_type)
    outcome = await run_llm(request, req.definition, req.raw_input, data=req.data, tools=req.tools)
    return FacilityBrief.of(outcome.output, DataAsOf.of(evidence.source.manifest))
