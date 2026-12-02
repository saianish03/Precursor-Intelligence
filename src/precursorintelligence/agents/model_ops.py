"""Agent 3, the Model Ops Analyst: "is the model healthy?" for the system (docs/AGENTS_PLAN.md I1-I3).

The answer is an ``OpsReport``. It **explains and never recommends**: promoting, rolling back, deploying, retraining
or re-tuning the model is a person's decision, and B8 has a rule for this agent alone that sends such advice back
(``configs/agents_language.yaml``). What it offers instead is "what a person should check": checks, never actions.

**Who writes what (I2).** The facts are filled in code from the four ops records (``complete``, marked
``FROM_EVIDENCE``), so they are exact and never in the model's schema: the champion (version and age), the last
decision, each gate (pass, fail or skip, and its reason), the drift flags (or that drift wasn't checked) and which
ops files the build is missing. The model writes only the explanation: ``summary`` and the section "What a person
should check", each number in them checked against the cited records by B4 (``configs/agents_numbers.yaml`` has the
rounding of every ops field), each ID by B3.

The checks of its own: the structure (B7), that the text cites the ops records, and that it says out loud what the
facts flag: a status file from another month (its month), drift that wasn't checked, and the ops files missing.
"""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict
from pydantic.json_schema import SkipJsonSchema

from .errors import ModelRetry
from .guardrails import FROM_EVIDENCE, TextLimits, model_written_text, structure
from .ledger import EvidenceLedger
from .outputs import AgentOutput, Section
from .tools.ops import Drift, GateResults, ModelCard, OpsStatus, ops_id

AGENT = "model_ops"

OPS_CAVEAT = "Explains the model's state from this month's ops evidence; decisions about the model are a person's."
"""Agent 3's caveat, stamped on every answer (A5): the score caveat of Agents 1 and 4 doesn't fit a model report."""

CHECK_SECTION = "What a person should check"
SECTIONS: dict[str, TextLimits] = {CHECK_SECTION: TextLimits(min_chars=20, max_chars=1200)}
SUMMARY = TextLimits(min_chars=20, max_chars=1000)

OpsFile = Literal["status", "gates", "evaluation"]
"""An ops file the build can lack: ``ops_status``, ``ops_gates`` or ``ops_evaluation``."""


class _Fact(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChampionFacts(_Fact):
    """The version that scored this month, and its age: the months since the month its gate run registered it."""

    version: int
    age_months: int | None
    registered_v: str | None
    evidence_id: str


class DecisionFacts(_Fact):
    """The monitor's last decision and the champion's gate outcome. ``status_v`` is the status file's own month,
    which can be another than the served one (``status_from_other_month``)."""

    decision: str | None
    gate_outcome: str | None
    status_v: str | None
    status_from_other_month: bool
    retune_requested: bool | None
    evidence_id: str


class GateFact(_Fact):
    gate: str
    status: Literal["pass", "fail", "skip"]
    why: str  # the gate's own reason, as the gate run wrote it
    evidence_id: str


class DriftFacts(_Fact):
    """The monitor's flags; ``checked`` is false when the build has no status file, and then nothing here was
    checked."""

    checked: bool
    feature_drift: list[str]
    skew: list[str]
    regime: list[str]
    score_drift_flags: list[str]
    lift_drop_months: list[str]
    stale_champion_lag_months: int | None
    evidence_id: str


class OpsReport(AgentOutput):
    """Agent 3's answer. The facts (``FROM_EVIDENCE``) are filled in code from the ops records; the model writes the
    ``summary`` and the section "What a person should check"."""

    caveat: SkipJsonSchema[str] = OPS_CAVEAT
    champion: Annotated[ChampionFacts | None, FROM_EVIDENCE] = None
    last_decision: Annotated[DecisionFacts | None, FROM_EVIDENCE] = None
    gates: Annotated[list[GateFact], FROM_EVIDENCE] = []
    drift: Annotated[DriftFacts | None, FROM_EVIDENCE] = None
    missing: Annotated[list[OpsFile], FROM_EVIDENCE] = []
    summary: str
    sections: list[Section] = []


# ----------------------------------------------------------------------------- I2: the facts, from the records


def report_facts(
    status: OpsStatus | None,
    gates: GateResults | None,
    card: ModelCard | None,
    drift: Drift | None,
) -> dict[str, object]:
    """The ``FROM_EVIDENCE`` fields of an ``OpsReport``, from the run's four ops records (a record the run didn't
    read leaves its facts empty)."""
    missing: list[OpsFile] = []
    if status is not None and not status.available:
        missing.append("status")
    if gates is not None and not gates.available:
        missing.append("gates")
    if card is not None and not card.available:
        missing.append("evaluation")
    return {
        "champion": (
            ChampionFacts(
                version=status.champion_version,
                age_months=status.champion_age_months,
                registered_v=status.champion_registered_v,
                evidence_id=status.evidence_id,
            )
            if status is not None and status.champion_version is not None
            else None
        ),
        "last_decision": (
            DecisionFacts(
                decision=status.decision,
                gate_outcome=status.gate_outcome,
                status_v=status.status_v,
                status_from_other_month=status.status_from_other_month,
                retune_requested=status.retune_requested,
                evidence_id=status.evidence_id,
            )
            if status is not None
            else None
        ),
        "gates": (
            [
                GateFact(gate=g.gate, status=g.status, why=g.reason, evidence_id=gates.evidence_id)
                for g in gates.results
            ]
            if gates is not None
            else []
        ),
        "drift": (
            DriftFacts(
                checked=drift.checked,
                feature_drift=list(drift.feature_drift),
                skew=list(drift.skew),
                regime=list(drift.regime),
                score_drift_flags=list(drift.score_drift_flags),
                lift_drop_months=[d.month for d in drift.lift_drops],
                stale_champion_lag_months=drift.stale_champion_lag_months,
                evidence_id=drift.evidence_id,
            )
            if drift is not None
            else None
        ),
        "missing": missing,
    }


def facts_from_ledger(ledger: EvidenceLedger, v: str) -> dict[str, object]:
    """``report_facts`` for the records the run's ledger holds under the month's four ops IDs."""
    status = ledger.record_of(ops_id("status", v))
    gates = ledger.record_of(ops_id("gates", v))
    card = ledger.record_of(ops_id("card", v))
    drift = ledger.record_of(ops_id("drift", v))
    return report_facts(
        status if isinstance(status, OpsStatus) else None,
        gates if isinstance(gates, GateResults) else None,
        card if isinstance(card, ModelCard) else None,
        drift if isinstance(drift, Drift) else None,
    )


# ----------------------------------------------------------------------------- I2: the checks

check_structure = structure(sections=SECTIONS, fields={"summary": SUMMARY})
"""Validator 5 (B7) for Agent 3: the summary and the one section, within their limits."""


def check_cites(output: OpsReport, deps: object) -> None:
    """The text rests on the ops records: the answer cites at least one, and so does the section."""
    problems = []
    if not any(i.startswith("ops:") for i in output.evidence_ids):
        problems.append("the answer's `evidence_ids` cite no ops record")
    for s in output.sections:
        if not any(i.startswith("ops:") for i in s.evidence_ids):
            problems.append(f"the section {s.title!r} cites no ops record")
    if problems:
        raise ModelRetry("Cite the ops records the text rests on: " + "; ".join(problems) + ".")


NOT_CHECKED = re.compile(
    r"\b(?:not|never|n't|n’t)\s+(?:been\s+)?checked\b|\bunchecked\b|\bno\s+(?:drift|monitor)\b",
    re.IGNORECASE,
)
FILE_WORDS: dict[OpsFile, re.Pattern[str]] = {
    "status": re.compile(r"\b(?:status|monitor)\b", re.IGNORECASE),
    "gates": re.compile(r"\bgates?\b", re.IGNORECASE),
    "evaluation": re.compile(r"\b(?:evaluation|model\s+card|metrics)\b", re.IGNORECASE),
}


def check_states_gaps(output: OpsReport, deps: object) -> None:
    """What the facts flag is said in the text too, so a reader of the summary alone isn't misled: a status file of
    another month (its month is named), drift that wasn't checked, and each missing ops file."""
    text = " ".join(t for _, t in model_written_text(output))
    problems = []
    d = output.last_decision
    if d is not None and d.status_from_other_month and d.status_v and d.status_v not in text:
        problems.append(
            f"the monitor's status file is from {d.status_v}, not this month: say so, naming {d.status_v}"
        )
    said = bool(re.search(r"\bdrift\b", text, re.IGNORECASE) and NOT_CHECKED.search(text))
    if output.drift is not None and not output.drift.checked and not said:
        problems.append("drift wasn't checked in this build: say so (\"drift wasn't checked\")")
    for name in output.missing:
        if not FILE_WORDS[name].search(text):
            problems.append(f"the build has no {name} file: say what that leaves unknown")
    if problems:
        raise ModelRetry(
            "The text leaves out what the evidence flags: " + "; ".join(problems) + "."
        )


VALIDATORS = (check_structure, check_cites, check_states_gaps)
