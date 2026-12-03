"""K5 (docs/AGENTS_PLAN.md): ``GET /api/v1/ops/report``, Agent 3's report on the model that scored the served month.

An LLM endpoint: it is on ``main.LLM_ROUTERS`` (sign-in, and a **429** past the daily cap) and runs the agent through
``llm.run_llm`` (the log lines, the trace, the answer cache). The agent reads only the month's ops evidence
(``evidence.evidence_of``), never Postgres or the run folders.

- **503** ``evidence_outdated`` when the build has **none** of the three ops files (``ops_status``, ``ops_gates``,
  ``ops_evaluation``): there is nothing to report on until build-evidence runs again. No run is counted. When only
  some are missing, the report is served and says which (``missing``), so a month without a monitor status still
  gets a report that says drift wasn't checked. ``GET /api/v1/ops`` differs: it answers 503 whenever the gates or
  the evaluation file is missing, since its page shows both.
- **503** ``evidence_unavailable`` when the month's evidence can't be opened at all.
"""

from __future__ import annotations

from fastapi import APIRouter, Request

from precursorintelligence.agents.model_ops import model_ops
from precursorintelligence.agents.tools.ops import OpsTools
from precursorintelligence.evidence.contract import OPS_FILES

from ..errors import ApiError
from ..evidence import evidence_of
from ..llm import run_llm
from ..schemas.agents import OpsReportBody
from ..schemas.data import DataAsOf

router = APIRouter(tags=["agents"])

AGENT = model_ops()


@router.get(
    "/ops/report",
    summary="The Model Ops Analyst's report on the scoring model (an AI answer)",
    responses={503: {"description": "None of the month's ops files are in its evidence build"}},
)
async def ops_report(request: Request) -> OpsReportBody:
    evidence = await evidence_of(request)
    source = evidence.source
    if all(source.ops(name) is None for name in OPS_FILES):
        raise ApiError(
            503, "evidence_outdated", "This month's model data is being rebuilt. Try again later."
        )
    runtime = await request.app.state.runtime.get()
    tools = OpsTools(source, timeout_s=runtime.settings.tools.timeout_s)
    outcome = await run_llm(request, AGENT, {}, data=evidence.data, tools=tools)
    return OpsReportBody.of(outcome.output, DataAsOf.of(source.manifest))
