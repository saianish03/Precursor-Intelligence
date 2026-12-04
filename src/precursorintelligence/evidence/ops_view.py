"""The model page's view of a month's ops evidence: ``Ops`` in frontend/src/api/openapi.yaml.

One function for both places that serve it: ``scripts/record_ui_fixtures.py`` (the UI fixtures) and the API's
``GET /api/v1/ops`` (AGENTS_PLAN K6). Its inputs are the ops files ``build-evidence`` writes (``evidence.contract``
``OPS_FILES``): ``ops_status``, ``ops_evaluation`` and ``ops_gates``.

``oe_abs_max`` is ``bias.oe_abs_max`` when the view is built, not when the run was gated: if the config changes, the
page's limit and the run's stored model card can differ for the same run.
"""

from __future__ import annotations

from typing import Any

RANKING = (
    "base_rate",
    "pr_auc",
    "pr_auc_lift",
    "roc_auc",
    "precision_at_5",
    "precision_at_10",
    "lift_at_10",
)
PROBABILITY = ("brier", "brier_skill", "ece", "calibration_slope")
PUBLIC_RANKING = ("base_rate", "pr_auc", "precision_at_10", "lift_at_10")


def ops_view(
    status: dict[str, Any], evaluation: dict[str, Any], gates: dict[str, Any], *, oe_abs_max: float
) -> dict[str, Any]:
    """``{"status", "evaluation", "gates"}``: the status as written, the selected candidate's evaluation and each
    gate's status and reason."""
    return {
        "status": status,
        "evaluation": _evaluation(evaluation, oe_abs_max),
        "gates": _gates(gates),
    }


def public_evaluation(e: dict[str, Any]) -> dict[str, Any]:
    """What the signed-out page shows of the held-out test (``GET /api/v1/public/summary``): its months and counts, the
    selected candidate's ranking figures and calibration error, and each baseline's PR-AUC. No run ids, flags, gates
    or per-state results."""
    c = e["candidates"][e["selected"]]
    return {
        "test_months": e["test_months"],
        "rows": e["rows"],
        "positives": e["positives"],
        "ranking": {k: c["ranking"][k] for k in PUBLIC_RANKING},
        "pr_auc_interval": c["intervals"]["pr_auc"],
        "ece": c["probability"]["ece"],
        "baselines": {k: v["ranking"]["pr_auc"] for k, v in e["baselines"].items()},
    }


def _gates(g: dict[str, Any]) -> dict[str, Any]:
    """The gate row of the run that registered the scoring model: each gate's status and reason, not its values."""
    results = (g.get("gate_results") or {}).get("results", [])
    return {
        "ml_run_id": g["ml_run_id"],
        "model_version": g["model_version"],
        "action": g["action"],
        "gate_outcome": g["gate_outcome"],
        "results": [
            {"gate": r["gate"], "status": r["status"], "reason": r["reason"]} for r in results
        ],
    }


def _evaluation(e: dict[str, Any], oe_abs_max: float) -> dict[str, Any]:
    c = e["candidates"][e["selected"]]
    sh = e.get("state_shrinkage")
    return {
        "ml_run_id": e["ml_run_id"],
        "selected": e["selected"],
        "test_months": e["test_months"],
        "rows": e["rows"],
        "positives": e["positives"],
        "ranking": {k: c["ranking"][k] for k in RANKING},
        "probability": {k: c["probability"][k] for k in PROBABILITY},
        "intervals": c["intervals"],
        "baselines": {k: v["ranking"]["pr_auc"] for k, v in e["baselines"].items()},
        "reliability": e["reliability"]["calibrated"],
        "sanity": {
            "shuffled_label_roc": e["sanity"]["shuffled_label_roc"],
            "uncleared_leakage_flags": e["sanity"]["uncleared_leakage_flags"],
        },
        "flags": e["flags"],
        "state_shrinkage": (
            {
                "k": sh["k"],
                "mu": sh["mu"],
                "tau2": sh["tau2"],
                "limit": oe_abs_max,
                "states": [
                    {k: x[k] for k in ("state", "homes", "oe", "oe_shrunk")} for x in sh["states"]
                ],
            }
            if sh
            else None
        ),
    }
