"""``POST /api/v1/evidence/search`` (docs/AGENTS_PLAN.md K4): Agent 2, the Regulatory Evidence Retriever.

An LLM endpoint (``main.LLM_ROUTERS``): sign-in and the 429 come with the router. Agent 2 still runs on Pydantic AI,
so this endpoint calls ``services.evidence.search_evidence`` rather than ``llm.run_llm``; it uses the same runtime,
cache, daily cap and log hooks (see that module). An abstention (``abstained: true``) is a normal answer, a 200.
"""

from __future__ import annotations

from fastapi import APIRouter, Request

from ..schemas.evidence import EvidenceSearchRequest, EvidenceSet
from ..services.evidence import search_evidence

router = APIRouter(tags=["evidence"])


@router.post(
    "/evidence/search",
    summary="What the CMS nursing-home requirements say about one question or claim (Agent 2)",
    description=(
        "Exact quotes from the CMS deficiency-tag descriptions, each with its passage ID, and the claims they "
        "support; or `abstained: true` with the reason when the passages don't answer it. `fallback: true` "
        "marks an answer built from the search alone, when the model's answer couldn't be used."
    ),
)
async def evidence_search(request: Request, body: EvidenceSearchRequest) -> EvidenceSet:
    return await search_evidence(request, body)
