"""The month-wide views of the evidence the API serves: ``FacilityPage`` (``GET /api/v1/facilities``) and
``Overview`` (``GET /api/v1/overview``) in frontend/src/api/openapi.yaml. Counted here in polars, from one month's
evidence build: the scores, the chain roll-ups and the display-only ``facilities`` table.

The list follows the frontend's fixture server (frontend/fixtures/server.ts), which the UI was built against: ``q``
matches a CCN exactly or a name or city as a case-insensitive substring; ``name_asc`` ignores case (CMS writes both
"PALM GARDEN OF MATTOON" and "Nexus at Alton") and puts facilities without a name first. The overview follows ``scripts/record_ui_fixtures.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import polars as pl

Sort = Literal["p_desc", "p_asc", "name_asc"]

ROW_COLUMNS = (
    "ccn",
    "name",
    "city",
    "state",
    "chain_id",
    "chain_name",
    "beds",
    "p",
    "risk_percentile",
    "risk_decile",
)
RISKIEST = 25
"""Facilities the overview lists, the highest p first."""
TOP_CHAINS = 10
"""Chains the overview lists, the most expected facilities with a serious citation first."""


def facility_rows(scores: pl.DataFrame, facilities: pl.DataFrame) -> pl.DataFrame:
    """One ``FacilityRow`` per scored facility: its score, and its name, city, chain name and beds when the vintage's
    identity has them (nulls otherwise)."""
    ident = facilities.select(
        "ccn",
        pl.col("provider_name").alias("name"),
        "city",
        "chain_name",
        pl.col("certified_beds").cast(pl.Float64).alias("beds"),
    )
    return scores.join(ident, on="ccn", how="left").select(ROW_COLUMNS)


@dataclass(frozen=True)
class Page:
    items: list[dict[str, Any]]
    total: int
    missing_ccns: list[str] | None


def list_facilities(
    rows: pl.DataFrame,
    *,
    q: str | None = None,
    state: str | None = None,
    decile: int | None = None,
    chain: str | None = None,
    ccns: Sequence[str] | None = None,
    sort: Sort = "p_desc",
    offset: int = 0,
    limit: int = 50,
) -> Page:
    """The rows that match every filter given, sorted, from ``offset``, at most ``limit``. With ``ccns`` (a book),
    ``missing_ccns`` lists the requested CCNs with no score this month, in the order given, each once."""
    df = rows
    if q := (q or "").strip().lower():
        df = df.filter(
            (pl.col("ccn").str.to_lowercase() == q)
            | pl.col("name").str.to_lowercase().str.contains(q, literal=True).fill_null(False)
            | pl.col("city").str.to_lowercase().str.contains(q, literal=True).fill_null(False)
        )
    if state:
        df = df.filter(pl.col("state") == state)
    if decile is not None:
        df = df.filter(pl.col("risk_decile") == decile)
    if chain:
        df = df.filter(pl.col("chain_id") == chain)
    book = list(dict.fromkeys(ccns)) if ccns is not None else None
    if book is not None:
        df = df.filter(pl.col("ccn").is_in(book))
    if sort == "p_desc":
        df = df.sort(["p", "ccn"], descending=[True, False])
    elif sort == "p_asc":
        df = df.sort(["p", "ccn"])
    else:
        df = df.sort([pl.col("name").fill_null("").str.to_lowercase(), pl.col("ccn")])
    missing = None
    if book is not None:
        scored = set(rows.filter(pl.col("ccn").is_in(book))["ccn"].to_list())
        missing = [c for c in book if c not in scored]
    return Page(items=df.slice(offset, limit).to_dicts(), total=df.height, missing_ccns=missing)


def decile_counts(rows: pl.DataFrame) -> list[dict[str, Any]]:
    """Facilities and mean p per risk decile, 1 (the riskiest tenth) first."""
    return (
        rows.group_by("risk_decile")
        .agg(pl.len().alias("n"), pl.col("p").mean().alias("mean_p"))
        .sort("risk_decile")
        .to_dicts()
    )


def overview(rows: pl.DataFrame, chains: pl.DataFrame, chain_names: pl.DataFrame) -> dict[str, Any]:
    """The month at a glance: facilities and mean p per decile and per state (with how many are in the riskiest
    tenth), the riskiest facilities, and the chains with the most expected facilities with a serious citation.
    ``chain_names`` maps ``chain_id`` to ``chain_name`` (the facility rows); a chain without one has null."""
    states = (
        rows.group_by("state")
        .agg(
            pl.len().alias("n"),
            (pl.col("risk_decile") == 1).sum().alias("n_top_decile"),
            pl.col("p").mean().alias("mean_p"),
        )
        .sort(["n_top_decile", "state"], descending=[True, False], nulls_last=True)
    )
    names = (
        chain_names.filter(pl.col("chain_id").is_not_null())
        .sort(["chain_id", "chain_name"], nulls_last=True)
        .unique("chain_id", keep="first")
    )
    top_chains = (
        chains.sort(["expected_facilities_with_event", "chain_id"], descending=[True, False])
        .head(TOP_CHAINS)
        .join(names, on="chain_id", how="left")
    )
    return {
        "deciles": decile_counts(rows),
        "states": states.to_dicts(),
        "riskiest": rows.sort(["p", "ccn"], descending=[True, False]).head(RISKIEST).to_dicts(),
        "chains": top_chains.to_dicts(),
    }
