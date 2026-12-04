"""GET /api/v1/public/summary: the signed-out page's aggregates, open, on a local evidence build. No network."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parents[1] / "agents"))  # evidence_fakes
sys.path.insert(0, str(Path(__file__).parent))

from evidence_fakes import GOLD, VERSION, V  # noqa: E402
from test_api_data import MODEL_FIELDS, Harness, contract_fields, error_of  # noqa: E402

EVALUATION = {
    "selected": "lgbm",
    "test_months": ["2025-02"],
    "rows": 14643,
    "positives": 3750,
    "candidates": {
        "lgbm": {
            "ranking": {
                "base_rate": 0.256,
                "pr_auc": 0.470,
                "precision_at_10": 0.569,
                "lift_at_10": 2.22,
                "roc_auc": 0.706,
            },
            "intervals": {"pr_auc": {"estimate": 0.470, "ci_low": 0.454, "ci_high": 0.486}},
            "probability": {"ece": 0.028, "brier": 0.17},
        }
    },
    "baselines": {
        "severity_24m": {"ranking": {"pr_auc": 0.395}},
        "star_rating": {"ranking": {"pr_auc": 0.330}},
    },
    "ml_run_id": "run-1",
    "flags": ["a flag the public never sees"],
}
OPS = {"ops_evaluation": EVALUATION}


def keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in keys(v)}
    if isinstance(value, list):
        return {k for v in value for k in keys(v)}
    return set()


def test_the_summary_is_open_and_has_every_field_the_frontend_expects(tmp_path):
    h = Harness(tmp_path)
    h.write(ops=OPS)
    r = h.client.get("/api/v1/public/summary")  # no Authorization header at all
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == contract_fields("PublicSummary")
    assert body["data_as_of"] == {
        "v": V,
        "score_month": f"{V}-01",
        "model_version": VERSION,
        "gold_run_id": GOLD,
    }
    assert (body["scored_at"], body["n_facilities"]) == (MODEL_FIELDS["scored_at"], 4)
    assert sum(d["n"] for d in body["deciles"]) == 4
    assert [d["risk_decile"] for d in body["deciles"]] == sorted(
        d["risk_decile"] for d in body["deciles"]
    )
    assert body["evaluation"] == {
        "test_months": ["2025-02"],
        "rows": 14643,
        "positives": 3750,
        "ranking": {
            "base_rate": 0.256,
            "pr_auc": 0.470,
            "precision_at_10": 0.569,
            "lift_at_10": 2.22,
        },
        "pr_auc_interval": {"estimate": 0.470, "ci_low": 0.454, "ci_high": 0.486},
        "ece": 0.028,
        "baselines": {"severity_24m": 0.395, "star_rating": 0.330},
    }
    assert r.headers["Cache-Control"] == "public, max-age=300"


def test_the_summary_holds_no_facility_level_data_or_run_internals(tmp_path):
    h = Harness(tmp_path)
    h.write(ops=OPS)
    body = h.client.get("/api/v1/public/summary").json()
    assert not keys(body) & {
        "ccn",
        "name",
        "city",
        "state",
        "chain_id",
        "chain_name",
        "ml_run_id",
        "flags",
    }
    assert "015009" not in str(body)


def test_a_build_without_the_evaluation_is_a_503_until_rebuilt(tmp_path):
    h = Harness(tmp_path)
    h.write(ops={})
    r = h.client.get("/api/v1/public/summary")
    assert r.status_code == 503
    assert error_of(r)["code"] == "evidence_outdated"


def test_a_bad_token_is_ignored_not_refused(tmp_path):
    h = Harness(tmp_path)
    h.write(ops=OPS)
    assert h.get("/public/summary", token="bad").status_code == 200


def test_an_evaluation_of_an_unexpected_shape_is_a_503_not_a_500(tmp_path):
    # #186 review: a file that's there but not as expected reads as outdated, like a missing one
    for broken in (
        {"selected": "lgbm"},
        {**EVALUATION, "selected": "xgb"},
        {**EVALUATION, "baselines": None},
    ):
        h = Harness(tmp_path / str(len(str(broken))))
        h.write(ops={"ops_evaluation": broken})
        r = h.client.get("/api/v1/public/summary")
        assert r.status_code == 503, broken
        assert error_of(r)["code"] == "evidence_outdated"


def test_the_summary_is_built_once_per_evidence_build(tmp_path, monkeypatch):
    # #186 review: the page is open to anyone, so a repeat hit on the same build reads no table
    from backend.app.routers import public

    calls = []
    real = public.facility_rows
    monkeypatch.setattr(public, "facility_rows", lambda *a: calls.append(1) or real(*a))
    h = Harness(tmp_path)
    h.write(ops=OPS)
    first, second = (h.client.get("/api/v1/public/summary") for _ in range(2))
    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()
    assert second.headers["Cache-Control"] == "public, max-age=300"
    assert len(calls) == 1
