"""K6 (docs/AGENTS_PLAN.md): the read-only data endpoints the dashboard needs without an LLM.

- ``GET /api/v1/status``: the month being served and its model, from the evidence manifest and the ops files.
- ``GET /api/v1/facilities/{ccn}``: one facility's score, reasons, citations, penalties and chain.

Both read only the month's evidence (``evidence.evidence_of``). The profile's records come from the agents' own tools
(``agents/tools/evidence.py``), so its evidence IDs are exactly the ones an agent's answer cites. The facility's name,
address and beds come from the evidence's display-only ``facilities`` table.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Path, Request

from precursorintelligence.agents.tools.evidence import ToolTimeout
from precursorintelligence.evidence.contract import EvidenceManifest

from ..errors import ApiError
from ..evidence import evidence_of
from ..schemas.data import (
    Chain,
    Citation,
    DataAsOf,
    Facility,
    FacilityProfile,
    Penalty,
    Reason,
    Score,
    Status,
)

router = APIRouter(tags=["data"])


def _outdated() -> ApiError:
    """A build from before the manifest carried the scores' model fields: build-evidence must run again."""
    return ApiError(
        503, "evidence_outdated", "This month's data is being rebuilt. Try again later."
    )


CcnPath = Annotated[str, Path(pattern=r"^[0-9A-Z]{6}$", description="6 characters, 0-9 and A-Z")]


def _data_as_of(m: EvidenceManifest) -> DataAsOf:
    return DataAsOf(
        v=m.v,
        score_month=f"{m.v}-01",  # type: ignore[arg-type]
        model_version=m.model_version,
        gold_run_id=m.gold_run_id,
    )


@router.get("/status", summary="The month being served and its model")
async def status(request: Request) -> Status:
    evidence = await evidence_of(request)
    source = evidence.source
    m = source.manifest
    if (
        m.model_name is None
        or m.candidate is None
        or m.scored_at is None
        or m.stale_refresh is None
    ):
        raise _outdated()
    ops_status: dict[str, Any] = source.ops("ops_status") or {}
    evaluation = source.ops("ops_evaluation")
    if evaluation is None:
        raise _outdated()
    return Status(
        **_data_as_of(m).model_dump(),
        model_name=m.model_name,
        candidate=m.candidate,
        scored_at=m.scored_at,
        gold_verified=m.gold_verified,
        stale_refresh=m.stale_refresh,
        n_facilities=m.rows["facility_scores"],
        # monitor's latest status, as the fixtures record it (its own v can be another month)
        flags=ops_status.get("flags", []),
        decision=ops_status.get("decision"),
        base_rate=evaluation["candidates"][evaluation["selected"]]["ranking"]["base_rate"],
    )


@router.get(
    "/facilities/{ccn}", summary="One facility's score, reasons, citations, penalties and chain"
)
async def facility(request: Request, ccn: CcnPath) -> FacilityProfile:
    evidence = await evidence_of(request)
    tools, source = evidence.tools, evidence.source
    try:
        score = await tools.get_facility_score(ccn)
        if score is None:
            raise ApiError(404, "not_found", f"No facility with CCN {ccn} was scored this month.")
        reasons = await tools.get_reasons(ccn)
        citations = await tools.get_citations(ccn)
        penalties = await tools.get_penalties(ccn)
        chain = await tools.get_chain(score.chain_id) if score.chain_id else None
    except ToolTimeout:
        raise ApiError(
            503, "evidence_unavailable", "This month's data can't be read right now."
        ) from None

    rows = source.rows("facilities", "ccn", [ccn])
    ident: dict[str, Any] = rows.row(0, named=True) if rows.height else {}
    chain_name = ident.get("chain_name")
    return FacilityProfile(
        data_as_of=_data_as_of(source.manifest),
        facility=Facility(
            ccn=score.ccn,
            name=ident.get("provider_name"),
            city=ident.get("city"),
            state=score.state,
            chain_id=score.chain_id,
            chain_name=chain_name,
            beds=ident.get("certified_beds"),
            p=score.p,
            risk_percentile=score.risk_percentile,
            risk_decile=score.risk_decile,
            address=ident.get("provider_address"),
            zip=ident.get("zip"),
        ),
        score=Score.model_validate(score, from_attributes=True),
        reasons=[Reason.model_validate(r, from_attributes=True) for r in reasons],
        citations=[Citation.model_validate(c, from_attributes=True) for c in citations],
        penalties=[Penalty.model_validate(p, from_attributes=True) for p in penalties],
        chain=(
            Chain.model_validate({**chain.model_dump(), "chain_name": chain_name})
            if chain is not None
            else None
        ),
    )
