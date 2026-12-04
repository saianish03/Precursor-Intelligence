"""``GET /api/v1/public/summary``: the month's aggregates for the signed-out page, with no sign-in, the second open path
after ``/health`` (docs/adr/0001-ui-hosting-and-auth.md). Aggregates only: no facility, CCN, chain or state is in it,
and no model call is behind it. It reads the month's evidence as every data endpoint does."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response

from precursorintelligence.agents.tools.source import EvidenceSource
from precursorintelligence.evidence.facility_views import decile_counts, facility_rows
from precursorintelligence.evidence.ops_view import public_evaluation

from ..evidence import evidence_of
from ..schemas.data import DataAsOf, PublicSummary
from .data import _outdated

router = APIRouter(tags=["public"])


@router.get("/public/summary", summary="The month's aggregates for the signed-out page, no sign-in")
async def public_summary(request: Request, response: Response) -> PublicSummary:
    evidence = await evidence_of(request)
    sha = evidence.data.evidence_manifest_sha
    # built once per evidence build: the page is open to anyone, so a repeat hit reads no table
    memo: tuple[str, PublicSummary] | None = getattr(request.app.state, "public_summary", None)
    if memo is None or memo[0] != sha:
        memo = (sha, _summary(evidence.source))
        request.app.state.public_summary = memo
    # the month changes once a month; a few minutes in a shared cache spares the evidence reads
    response.headers["Cache-Control"] = "public, max-age=300"
    return memo[1]


def _summary(source: EvidenceSource) -> PublicSummary:
    m = source.manifest
    evaluation = source.ops("ops_evaluation")
    if m.scored_at is None or evaluation is None:
        raise _outdated()
    try:
        public = public_evaluation(evaluation)
    except (KeyError, TypeError, AttributeError):
        raise _outdated() from None  # a file of another shape is as outdated as a missing one
    rows = facility_rows(source.table("facility_scores"), source.table("facilities"))
    return PublicSummary(
        data_as_of=DataAsOf.of(m),
        scored_at=m.scored_at,
        n_facilities=m.rows["facility_scores"],
        deciles=decile_counts(rows),  # type: ignore[arg-type]
        evaluation=public,  # type: ignore[arg-type]
    )
