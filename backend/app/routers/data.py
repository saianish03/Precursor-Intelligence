"""K6 (docs/AGENTS_PLAN.md) and the frontend's G1, G2, G5: the read-only data endpoints the dashboard needs without
an LLM.

- ``GET /api/v1/status``: the month being served and its model, from the evidence manifest and the ops files.
- ``GET /api/v1/facilities``: search and page the month's scored facilities, or one insurer's book (``ccns``).
- ``GET /api/v1/facilities/{ccn}``: one facility's score, reasons, citations, penalties and chain.
- ``GET /api/v1/overview``: the month at a glance.
- ``GET /api/v1/ops``: the ops evidence of the scoring model (``evidence.ops_view``).

All read only the month's evidence (``evidence.evidence_of``); the counting is in ``evidence.facility_views``. The profile's records come from the agents' own tools
(``agents/tools/evidence.py``), so its evidence IDs are exactly the ones an agent's answer cites. The facility's name,
address and beds come from the evidence's display-only ``facilities`` table.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Path, Query, Request

from precursorintelligence.agents.tools.evidence import ToolTimeout
from precursorintelligence.common.config import load_ml_config
from precursorintelligence.evidence.contract import EvidenceManifest
from precursorintelligence.evidence.facility_views import (
    Sort,
    facility_rows,
    list_facilities,
    overview,
)
from precursorintelligence.evidence.ops_view import ops_view

from ..errors import ApiError
from ..evidence import evidence_of
from ..schemas.data import (
    Chain,
    Citation,
    DataAsOf,
    Facility,
    FacilityPage,
    FacilityProfile,
    Ops,
    Overview,
    Penalty,
    Reason,
    Score,
    Status,
)

router = APIRouter(tags=["data"])


def _outdated() -> ApiError:
    """A build from before the manifest carried the scores' model fields, or without its ops files: build-evidence
    must run again."""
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


@router.get("/facilities", summary="Search and page this month's scored facilities")
async def facilities(
    request: Request,
    q: Annotated[str | None, Query(max_length=80, description="name, city or CCN")] = None,
    state: Annotated[str | None, Query(pattern=r"^[A-Z]{2}$")] = None,
    decile: Annotated[int | None, Query(ge=1, le=10)] = None,
    ccns: Annotated[
        str | None,
        Query(
            pattern=r"^[0-9A-Z]{6}(,[0-9A-Z]{6}){0,499}$",
            description="A book: only these facilities, comma-separated, at most 500; the response also lists "
            "the ones not scored this month in missing_ccns",
        ),
    ] = None,
    chain: Annotated[str | None, Query(pattern=r"^[0-9]{1,10}$", description="a chain_id")] = None,
    sort: Sort = "p_desc",
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> FacilityPage:
    source = (await evidence_of(request)).source
    rows = facility_rows(source.table("facility_scores"), source.table("facilities"))
    page = list_facilities(
        rows,
        q=q,
        state=state,
        decile=decile,
        chain=chain,
        ccns=ccns.split(",") if ccns else None,
        sort=sort,
        offset=offset,
        limit=limit,
    )
    return FacilityPage(
        items=page.items,  # type: ignore[arg-type]
        total=page.total,
        offset=offset,
        limit=limit,
        data_as_of=_data_as_of(source.manifest),
        missing_ccns=page.missing_ccns,
    )


@router.get("/overview", summary="This month at a glance, counted from the evidence")
async def month_overview(request: Request) -> Overview:
    source = (await evidence_of(request)).source
    rows = facility_rows(source.table("facility_scores"), source.table("facilities"))
    view = overview(rows, source.table("chain_scores"), rows.select("chain_id", "chain_name"))
    v = source.manifest.v
    chains = [{**c, "evidence_id": f"chain:{c['chain_id']}:{v}"} for c in view["chains"]]
    return Overview(data_as_of=_data_as_of(source.manifest), **{**view, "chains": chains})


@router.get("/ops", summary="The ops evidence of the scoring model, no LLM")
async def ops(request: Request) -> Ops:
    source = (await evidence_of(request)).source
    evaluation, gates = source.ops("ops_evaluation"), source.ops("ops_gates")
    if evaluation is None or gates is None:
        raise _outdated()
    return Ops.model_validate(
        ops_view(
            source.ops("ops_status") or {},
            evaluation,
            gates,
            oe_abs_max=load_ml_config().bias.oe_abs_max,
        )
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
