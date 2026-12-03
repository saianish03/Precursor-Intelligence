"""Agent 3, the Model Ops Analyst, and its suite (docs/AGENTS_PLAN.md I4).

Its golden set is ``evals/model_ops/golden.yaml``: about 15 scenarios of the model's state (a healthy month, a hold,
drift, a stale champion, no champion yet, a skip, a failed or skipped gate, a missing ops file, a status file of
another month, a planted instruction in a record...), each with the four ops records its gather step reads. The
records replay through ``RecordedTools`` with ``OpsTools``'s methods, which take no arguments.

Scored on citation validity, numeric consistency (100% for this agent, ``configs/agents_eval.yaml``) and the
fallback rate. Run offline with ``python -m precursorintelligence.agents.eval model_ops``.
"""

from __future__ import annotations

from ...model_ops import model_ops
from ...tools.ops import Drift, GateResults, ModelCard, OpsStatus, OpsTools
from ..suite import Suite

SUITE = Suite(
    definition=model_ops(),
    metrics=("citation_validity", "numeric_consistency", "fallback_rate", "first_answer_clean"),
    interface=OpsTools,
    result_types={
        "get_status": OpsStatus,
        "get_gate_results": GateResults,
        "get_model_card": ModelCard,
        "get_drift": Drift,
    },
)
