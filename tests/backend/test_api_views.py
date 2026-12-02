"""GET /api/v1/facilities, /overview and /ops (the frontend's G1, G2, G5), on a local evidence build. No network."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parents[1] / "agents"))  # evidence_fakes
sys.path.insert(0, str(Path(__file__).parents[1] / "evidence"))  # test_ops_view
sys.path.insert(0, str(Path(__file__).parent))  # test_api_data

from evidence_fakes import V, toy_tables  # noqa: E402
from test_api_data import MODEL_FIELDS, Harness, contract_fields, error_of  # noqa: E402
from test_ops_view import GATES, evaluation  # noqa: E402

OPS = {
    "ops_status": {"v": V, "flags": ["skew:state"], "decision": "HOLD"},
    "ops_evaluation": evaluation(),
    "ops_gates": GATES,
}


def numeric_chains(tables: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """The toy evidence with CMS-style numeric chain ids (C1 -> 101, C2 -> 202), as the chain filter expects."""
    ids = {"C1": "101", "C2": "202"}

    def remap(df: pl.DataFrame, col: str) -> pl.DataFrame:
        return df.with_columns(pl.col(col).replace(ids))

    return {
        **tables,
        "facility_scores": remap(tables["facility_scores"], "chain_id"),
        "chain_scores": remap(tables["chain_scores"], "chain_id"),
    }


@pytest.fixture
def h(tmp_path) -> Harness:
    harness = Harness(tmp_path)
    harness.write(numeric_chains(toy_tables()), manifest=MODEL_FIELDS, ops=OPS)
    return harness


def ccns(body: dict[str, Any]) -> list[str]:
    return [r["ccn"] for r in body["items"]]


# ----------------------------------------------------------------------------- GET /facilities


def test_the_page_answers_with_every_field_the_frontend_expects(h):
    body = h.get("/facilities").json()
    assert set(body) - {"missing_ccns"} == contract_fields("FacilityPage") - {"missing_ccns"}
    assert all(set(r) == contract_fields("FacilityRow") for r in body["items"])
    assert (body["total"], body["offset"], body["limit"]) == (4, 0, 50)
    assert body["data_as_of"]["v"] == V
    assert body["missing_ccns"] is None
    first = body["items"][0]
    assert (first["ccn"], first["name"], first["chain_name"], first["beds"]) == (
        "015009",
        "Oak Grove Care",
        "Chain One",
        120.0,
    )


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ("", ["015009", "450123", "01A193", "450124"]),  # the highest p first
        ("?sort=p_asc", ["450124", "01A193", "450123", "015009"]),
        (
            "?sort=name_asc",
            ["450124", "450123", "015009", "01A193"],
        ),  # no name first, as the fixtures do
        ("?q=mobile", ["015009", "01A193"]),  # a city, ignoring case
        ("?q=pine", ["01A193"]),  # part of a name
        ("?q=450123", ["450123"]),  # a CCN, exactly
        ("?q=45012", []),  # part of a CCN matches no name or city
        ("?state=TX", ["450123"]),
        ("?decile=5", ["01A193"]),
        ("?chain=101", ["015009", "01A193"]),
        ("?state=AL&decile=1", ["015009"]),
        ("?offset=1&limit=2", ["450123", "01A193"]),
    ],
)
def test_filters_sort_and_paging(h, params, expected):
    assert ccns(h.get(f"/facilities{params}").json()) == expected


def test_name_asc_ignores_case(tmp_path):
    harness = Harness(tmp_path)
    tables = numeric_chains(toy_tables())
    tables["facilities"] = tables["facilities"].with_columns(
        provider_name=pl.Series(["PALM GARDEN OF MATTOON", "Palisades Care", "oak grove", None])
    )
    harness.write(tables, manifest=MODEL_FIELDS, ops=OPS)
    names = [r["name"] for r in harness.get("/facilities?sort=name_asc").json()["items"]]
    assert names == [None, "oak grove", "Palisades Care", "PALM GARDEN OF MATTOON"]


def test_a_page_past_the_end_is_empty_with_the_total(h):
    body = h.get("/facilities?offset=10").json()
    assert (body["items"], body["total"]) == ([], 4)


def test_a_book_lists_its_scored_facilities_and_the_missing_ones_in_the_order_given(h):
    body = h.get("/facilities?ccns=999999,450123,015009,888888,999999").json()
    assert ccns(body) == ["015009", "450123"]
    assert body["total"] == 2
    assert body["missing_ccns"] == ["999999", "888888"]  # in the order given, each once


def test_a_book_combines_with_the_other_filters(h):
    body = h.get("/facilities?ccns=450123,015009&state=AL").json()
    assert ccns(body) == ["015009"]
    assert body["missing_ccns"] == []  # 450123 is scored, only filtered out


@pytest.mark.parametrize(
    "params",
    [
        "?state=al",
        "?decile=11",
        "?limit=101",
        "?offset=-1",
        "?sort=risk",
        "?chain=C1",
        "?ccns=01500",
        "?ccns=" + ",".join(["015009"] * 501),
        "?q=" + "x" * 81,
    ],
)
def test_a_bad_parameter_is_a_400(h, params):
    r = h.get(f"/facilities{params}")
    assert r.status_code == 400
    assert error_of(r)["code"] == "invalid_request"


# ----------------------------------------------------------------------------- GET /overview


def test_the_overview_answers_with_every_field_the_frontend_expects(h):
    body = h.get("/overview").json()
    assert set(body) == contract_fields("Overview")
    assert all(set(r) == contract_fields("FacilityRow") for r in body["riskiest"])
    assert all(set(c) == contract_fields("Chain") for c in body["chains"])


def test_the_overview_counts_the_month(h):
    body = h.get("/overview").json()
    assert [(d["risk_decile"], d["n"]) for d in body["deciles"]] == [(1, 1), (3, 1), (5, 1), (8, 1)]
    states = {s["state"]: (s["n"], s["n_top_decile"]) for s in body["states"]}
    assert states == {"AL": (2, 1), "TX": (1, 0), None: (1, 0)}
    assert body["states"][0]["state"] == "AL"  # the most in the riskiest tenth first
    assert [r["ccn"] for r in body["riskiest"]] == ["015009", "450123", "01A193", "450124"]
    chains = body["chains"]
    assert [c["chain_id"] for c in chains] == [
        "101",
        "202",
    ]  # the most expected facilities with an event first
    assert (chains[0]["chain_name"], chains[0]["evidence_id"]) == ("Chain One", f"chain:101:{V}")
    assert chains[1]["chain_name"] is None  # its only facility has no identity row


# ----------------------------------------------------------------------------- GET /ops


def test_ops_answers_with_every_field_the_frontend_expects(h):
    body = h.get("/ops").json()
    assert set(body) == contract_fields("Ops")
    assert body["status"] == OPS["ops_status"]  # as written
    assert body["gates"]["results"] and all(
        set(g) == {"gate", "status", "reason"} for g in body["gates"]["results"]
    )
    assert body["evaluation"]["selected"] == OPS["ops_evaluation"]["selected"]


def test_ops_without_a_monitor_status_has_an_empty_one(tmp_path):
    harness = Harness(tmp_path)
    ops = {k: v for k, v in OPS.items() if k != "ops_status"}
    harness.write(numeric_chains(toy_tables()), manifest=MODEL_FIELDS, ops=ops)
    assert harness.get("/ops").json()["status"] == {}


@pytest.mark.parametrize("dropped", ["ops_evaluation", "ops_gates"])
def test_a_build_without_its_evaluation_or_gates_is_a_503_until_rebuilt(tmp_path, dropped):
    harness = Harness(tmp_path)
    harness.write(
        numeric_chains(toy_tables()),
        manifest=MODEL_FIELDS,
        ops={k: v for k, v in OPS.items() if k != dropped},
    )
    r = harness.get("/ops")
    assert r.status_code == 503
    assert error_of(r)["code"] == "evidence_outdated"


# ----------------------------------------------------------------------------- an old build and sign-in


def test_a_build_from_before_the_facilities_table_lists_facilities_without_names(tmp_path):
    harness = Harness(tmp_path)
    tables = numeric_chains(toy_tables())
    del tables["facilities"]
    harness.write(tables, manifest=MODEL_FIELDS, ops=OPS)
    body = harness.get("/facilities").json()
    assert body["total"] == 4 and all(r["name"] is None for r in body["items"])
    assert harness.get("/overview").json()["chains"][0]["chain_name"] is None


@pytest.mark.parametrize("path", ["/facilities", "/overview", "/ops"])
def test_the_views_need_sign_in(h, path):
    assert h.get(path, token="bad").status_code == 401


def test_the_app_lists_the_views_in_its_openapi_document(tmp_path):
    from backend.app.main import create_app
    from backend.app.settings import ApiSettings
    from test_api_data import fake_verifier

    app = create_app(
        ApiSettings(
            oauth_client_id="c", email_allowlist="a@b.c", frontend_dist=tmp_path, docs=True
        ),
        verifier=fake_verifier,
    )
    paths = TestClient(app).get("/api/v1/openapi.json").json()["paths"]
    assert {"/api/v1/facilities", "/api/v1/overview", "/api/v1/ops"} <= set(paths)
