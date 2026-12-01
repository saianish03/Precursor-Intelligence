"""The model page's view of the ops evidence: one function for the UI fixtures and the API's GET /api/v1/ops (K6)."""

from precursorintelligence.evidence.ops_view import ops_view

RANKING = {
    "base_rate": 0.25,
    "pr_auc": 0.47,
    "pr_auc_lift": 1.88,
    "roc_auc": 0.7,
    "precision_at_5": 0.64,
    "precision_at_10": 0.57,
    "lift_at_10": 2.2,
    "not_shown": 1.0,
}
PROBABILITY = {
    "brier": 0.17,
    "brier_skill": 0.1,
    "ece": 0.03,
    "calibration_slope": 0.83,
    "not_shown": 1.0,
}


def evaluation(**extra):
    return {
        "ml_run_id": "run-2",
        "selected": "lgbm",
        "test_months": ["2025-02"],
        "rows": 100,
        "positives": 25,
        "candidates": {
            "lgbm": {
                "ranking": RANKING,
                "probability": PROBABILITY,
                "intervals": {"pr_auc": {"estimate": 0.47}},
            },
            "lr": {"ranking": {}, "probability": {}, "intervals": {}},
        },
        "baselines": {"prior_gplus_rule": {"ranking": {"pr_auc": 0.31}}},
        "reliability": {
            "calibrated": [{"bin": 1, "rows": 10, "mean_predicted": 0.1, "observed_rate": 0.1}]
        },
        "sanity": {"shuffled_label_roc": 0.52, "uncleared_leakage_flags": [], "other": 1},
        "flags": ["psi:x"],
        **extra,
    }


GATES = {
    "schema_version": 1,
    "model_version": 2,
    "ml_run_id": "run-2",
    "v": "2026-10",
    "action": "promote",
    "gate_outcome": "pass",
    "gate_results": {
        "schema_version": 1,
        "results": [
            {"gate": "G1", "status": "pass", "reason": "ok", "values": {"x": 1}},
            {"gate": "G7", "status": "pass", "reason": "68 tests", "values": {"compared": 68}},
        ],
    },
}


def test_the_selected_candidate_metrics_only_and_status_as_written():
    status = {"v": "2026-10", "flags": ["skew:x"]}
    out = ops_view(status, evaluation(), GATES, oe_abs_max=0.05)
    e = out["evaluation"]
    assert out["status"] is status
    assert e["ranking"] == {k: v for k, v in RANKING.items() if k != "not_shown"}
    assert e["probability"] == {k: v for k, v in PROBABILITY.items() if k != "not_shown"}
    assert e["baselines"] == {"prior_gplus_rule": 0.31}
    assert e["sanity"] == {"shuffled_label_roc": 0.52, "uncleared_leakage_flags": []}
    assert e["reliability"] == evaluation()["reliability"]["calibrated"]
    assert e["state_shrinkage"] is None  # a run without state shrinkage


def test_each_gate_keeps_its_status_and_reason_not_its_values():
    g = ops_view({}, evaluation(), GATES, oe_abs_max=0.05)["gates"]
    assert g == {
        "ml_run_id": "run-2",
        "model_version": 2,
        "action": "promote",
        "gate_outcome": "pass",
        "results": [
            {"gate": "G1", "status": "pass", "reason": "ok"},
            {"gate": "G7", "status": "pass", "reason": "68 tests"},
        ],
    }


def test_a_gate_row_without_results_has_none():
    g = ops_view({}, evaluation(), {**GATES, "gate_results": None}, oe_abs_max=0.05)["gates"]
    assert g["results"] == []


def test_state_shrinkage_carries_the_limit_it_was_read_with():
    sh = {
        "k": 2,
        "q": 3.0,
        "tau2": 0.004,
        "mu": -0.01,
        "i2": 0.5,
        "states": [{"state": "OR", "homes": 127, "oe": -0.185, "oe_se": 0.03, "oe_shrunk": -0.137}],
    }
    out = ops_view({}, evaluation(state_shrinkage=sh), GATES, oe_abs_max=0.07)["evaluation"][
        "state_shrinkage"
    ]
    assert out == {
        "k": 2,
        "mu": -0.01,
        "tau2": 0.004,
        "limit": 0.07,
        "states": [{"state": "OR", "homes": 127, "oe": -0.185, "oe_shrunk": -0.137}],
    }
