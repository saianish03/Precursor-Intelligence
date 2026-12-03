"""Agent 1, Facility Investigation, and its suite (docs/AGENTS_PLAN.md F4).

Its golden set is ``evals/facility_investigation/golden.yaml``, recorded from a real month's evidence by
``scripts/record_investigation_golden.py``. Agent 1's tools are bound to one CCN (``InvestigationTools``), so the
replay wraps the case's recorded outputs in the same binding: the agent calls exactly what it calls in production.
Agent 2 isn't wired into Agent 1 yet (F3), so no case calls it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from ...facility_investigation import InvestigationTools, facility_investigation
from ...ledger import EvidenceLedger
from ...tools.evidence import (
    Chain,
    Citation,
    EvidenceTools,
    FacilityScore,
    Penalty,
    Reason,
)
from ..suite import Case, RecordedTools, Replay, Suite

RESULT_TYPES: dict[str, Any] = {
    "get_facility_score": FacilityScore | None,
    "get_reasons": list[Reason],
    "get_citations": list[Citation],
    "get_penalties": list[Penalty],
    "get_chain": Chain | None,
}


@dataclass(frozen=True)
class RecordedInvestigation(InvestigationTools):
    """The bound tools over one case's recorded outputs; ``ledger`` is what the replay handed out."""

    ledger: EvidenceLedger = field(default_factory=EvidenceLedger)


def make_tools(case: Case, suite_dir: Path) -> Replay:
    recorded = RecordedTools(EvidenceTools, case.tools, RESULT_TYPES)
    tools = RecordedInvestigation(
        evidence=cast(EvidenceTools, recorded), ccn=case.input["ccn"], ledger=recorded.ledger
    )
    # its ledger is read-only (a frozen dataclass); the harness only reads it
    return cast(Replay, tools)


SUITE = Suite(
    definition=facility_investigation(),
    metrics=(
        "citation_validity",
        "numeric_consistency",
        "driver_direction",
        "fallback_rate",
        "first_answer_clean",
    ),
    make_tools=make_tools,
)
