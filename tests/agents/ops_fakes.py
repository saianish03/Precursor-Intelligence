"""Toy ops evidence for Agent 3 (docs/AGENTS_PLAN.md I1), in the shapes ``build-evidence`` writes: ``ops_status`` (the
monitor's status/latest.json), ``ops_gates`` (the registering gate row) and ``ops_evaluation`` (its evaluation.json).
A module of its own (not conftest.py), like evidence_fakes."""

from __future__ import annotations

import copy
from typing import Any

from evidence_fakes import VERSION, V

STATUS: dict[str, Any] = {
    "v": V,
    "v_labels": "2025-04",
    "scored_at": "2026-10-15T06:00:00Z",
    "model_name": "precursor-risk",
    "model_version": VERSION,
    "candidate": "lgbm",
    "gold_run_id": "gold-20261015T000000Z",
    "gold_verified": True,
    "stale_refresh": False,
    "decision": "SCORE",
    "gate_outcome": "pass",
    "failed_gates": [],
    "n_facilities": 14523,
    "flags": [],
    "retune_requested": False,
    "score_drift": {"psi": 0.04, "mean_shift": 0.003},
    "performance_trend": None,
    "skew_scope": "full",
    "ml_run_id": "run-2026-10",
    "note": None,
}

GATES: dict[str, Any] = {
    "schema_version": 1,
    "model_version": VERSION,
    "ml_run_id": "run-2026-07",
    "v": "2026-07",
    "action": "promote",
    "gate_outcome": "pass",
    "gate_results": {
        "schema_version": 1,
        "results": [
            {"gate": "G1", "status": "pass", "reason": "gold verified", "values": {}},
            {
                "gate": "G2",
                "status": "pass",
                "reason": "pr_auc_lift 1.88 over the 1.5 floor",
                "values": {"pr_auc_lift": 1.88, "floor": 1.5},
            },
            {"gate": "G5", "status": "skip", "reason": "no champion to compare with", "values": {}},
        ],
    },
}

EVALUATION: dict[str, Any] = {
    "ml_run_id": "run-2026-07",
    "selected": "lgbm",
    "test_months": ["2025-01", "2025-02"],
    "rows": 28000,
    "positives": 7000,
    "candidates": {
        "lgbm": {
            "ranking": {
                "base_rate": 0.25,
                "pr_auc": 0.47012,
                "pr_auc_lift": 1.88,
                "roc_auc": 0.71,
                "precision_at_5": 0.64,
                "precision_at_10": 0.57,
                "lift_at_10": 2.2,
            },
            "probability": {
                "brier": 0.171,
                "brier_skill": 0.09,
                "ece": 0.031,
                "calibration_slope": 0.83,
            },
            "intervals": {
                "pr_auc": {"estimate": 0.47012, "ci_low": 0.452, "ci_high": 0.489},
                "brier": {"estimate": 0.171, "ci_low": 0.166, "ci_high": 0.176},
            },
        },
        "lr": {"ranking": {}, "probability": {}, "intervals": {}},
    },
    "baselines": {"prior_gplus_rule": {"ranking": {"pr_auc": 0.31}}},
    "reliability": {"calibrated": []},
    "sanity": {"shuffled_label_roc": 0.5, "uncleared_leakage_flags": []},
    "flags": [],
}


def ops(**changes: Any) -> dict[str, dict[str, Any]]:
    """The three ops files, each a fresh copy; ``ops_status={...}`` merges into a file, ``ops_status=None`` drops it."""
    files = {
        "ops_status": copy.deepcopy(STATUS),
        "ops_gates": copy.deepcopy(GATES),
        "ops_evaluation": copy.deepcopy(EVALUATION),
    }
    for name, change in changes.items():
        if change is None:
            files.pop(name)
        else:
            files[name] = {**files[name], **change}
    return files
