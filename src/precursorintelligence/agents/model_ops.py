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
from datetime import date
from typing import Annotated, Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.json_schema import SkipJsonSchema

from .errors import ModelRetry
from .guardrails import DASHES_AND_SPACES, FROM_EVIDENCE, TextLimits, model_written_text, structure
from .ledger import EvidenceLedger
from .outputs import AgentOutput, Section
from .runner import AgentDefinition, RunDeps
from .tools.ops import Drift, GateResults, ModelCard, OpsStatus, ops_id

AGENT = "model_ops"

OPS_CAVEAT = "Explains the model's state from this month's ops evidence; decisions about the model are a person's."
"""Agent 3's caveat, stamped on every answer (A5): the score caveat of Agents 1 and 4 doesn't fit a model report."""

CHECK_SECTION: Final = "What a person should check"
SECTIONS: dict[str, TextLimits] = {CHECK_SECTION: TextLimits(min_chars=20, max_chars=1200)}


class OpsSection(Section):
    """Agent 3's one section, "What a person should check"."""

    title: Literal["What a person should check"]  # CHECK_SECTION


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
    # whether the gold this month's scores came from passed the data checks; None when the run read no status record
    gold_verified: Annotated[bool | None, FROM_EVIDENCE] = None
    summary: str
    sections: list[OpsSection] = Field(min_length=1, max_length=1)  # exactly the one (#175 review)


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
        "gold_verified": status.gold_verified if status is not None else None,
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
    # not "no drift": "No drift was flagged" says drift was checked (#156 review)
    r"(?:\bnot|\bnever|n't|n’t)\s+(?:\w+\s+){0,2}?checked\b|\bunchecked\b|\bno\s+monitor\b",
    re.IGNORECASE,
)
# the ways of saying the gold isn't verified (#156 review): "unverified", "not (yet) verified", "never verified",
# "didn't pass the data checks", "published without passing the data checks", "failed its verification",
# "verification of the gold failed". Gate talk ("G5 failed its checks") matches some of these, so says_unverified
# also needs the word "gold" in the text, as the drift check needs "drift".
UNVERIFIED = re.compile(
    r"\bunverified\b"
    r"|(?:\bnot|\bnever|n't|n’t)\s+(?:\w+\s+){0,2}?verified\b"
    r"|(?:\bnot|\bnever|n't|n’t|\bwithout)\s+(?:\w+\s+){0,2}?pass(?:ed|ing)?\s+(?:\w+\s+){0,2}?"
    r"(?:data\s+)?(?:checks?|verification)\b"
    r"|\bfail(?:ed|s|ing)?\s+(?:\w+\s+){0,2}?(?:data\s+)?(?:checks?|verification)\b"
    r"|\bverification\s+(?:\w+\s+){0,3}?failed\b",
    re.IGNORECASE,
)


def says_drift_unchecked(text: str) -> bool:
    return bool(re.search(r"\bdrift\b", text, re.IGNORECASE) and NOT_CHECKED.search(text))


def names_month(text: str, v: str) -> bool:
    """Whether ``text`` names the month ``v`` ("2026-09"): as written (gpt-oss's U+2011 hyphen too), or in words
    ("September 2026", "Sep 2026")."""
    text = text.translate(DASHES_AND_SPACES)
    if v in text:
        return True
    if not re.fullmatch(r"\d{4}-\d{2}", v):
        return False
    d = date.fromisoformat(f"{v}-01")
    return bool(re.search(rf"\b(?:{d:%B}|{d:%b})\.?,?\s+{d.year}\b", text, re.IGNORECASE))


def says_unverified(text: str) -> bool:
    return bool(re.search(r"\bgold\b", text, re.IGNORECASE) and UNVERIFIED.search(text))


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
    if (
        d is not None
        and d.status_from_other_month
        and d.status_v
        and not names_month(text, d.status_v)
    ):
        problems.append(
            f"the monitor's status file is from {d.status_v}, not this month: say so, naming {d.status_v}"
        )
    if output.drift is not None and not output.drift.checked and not says_drift_unchecked(text):
        problems.append("drift wasn't checked in this build: say so (\"drift wasn't checked\")")
    if output.gold_verified is False and not says_unverified(text):
        problems.append("this month's scores come from gold that isn't verified: say so")
    for name in output.missing:
        if not FILE_WORDS[name].search(text):
            problems.append(f"the build has no {name} file: say what that leaves unknown")
    if problems:
        raise ModelRetry(
            "The text leaves out what the evidence flags: " + "; ".join(problems) + "."
        )


VALIDATORS = (check_structure, check_cites, check_states_gaps)


# ----------------------------------------------------------------------------- I3: the agent


class OpsInput(BaseModel):
    """Agent 3 takes no input: it reports on the model that scored the served month."""

    model_config = ConfigDict(extra="forbid")


REQUEST = "Report on the state of the model that scored this month."


async def gather_ops(inp: OpsInput, deps: RunDeps) -> dict[str, Any]:
    """The four ops records, fetched in code before the model is asked (A3: Agents 2-4 gather): the same functions as
    the tools in the plan's table, called by our code. ``deps.tools`` is ``OpsTools`` (the eval's recorded tools have
    the same methods)."""
    t = deps.tools
    return {
        "status": await t.get_status(),
        "gates": await t.get_gate_results(),
        "card": await t.get_model_card(),
        "drift": await t.get_drift(),
    }


def complete(output: OpsReport, deps: RunDeps) -> OpsReport:
    """Fills the facts (``FROM_EVIDENCE``) from the run's four ops records, over anything the model put there."""
    return output.model_copy(update=facts_from_ledger(deps.ledger, deps.data.v))


# ----------------------------------------------------------------------------- I3: the fallback (B9)

MAX_CHECKS = 4


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _champion(s: OpsStatus) -> str:
    if s.champion_version is None:
        return "There is no champion yet: no model version is registered to score."
    age = (
        f", {s.champion_age_months} months old (registered in {s.champion_registered_v})"
        if s.champion_age_months is not None
        else ""
    )
    return f"Version {s.champion_version} is the champion{age}."


def _decision(s: OpsStatus) -> str:
    if not s.available:
        return "The build has no monitor status, so the last decision and drift weren't checked."
    when = (
        f", in its status file of {s.status_v}, not this month's"
        if s.status_from_other_month
        else ""
    )
    said = (
        f"The monitor's last decision was {s.decision}{when}."
        if s.decision
        else f"The monitor's status records no decision{when}."
    )
    return said + (" A retune was requested." if s.retune_requested else "")


def _gold(s: OpsStatus) -> str:
    if s.gold_verified:
        return ""
    return "This month's scores come from gold that isn't verified: it was published without passing the data checks."


def _gates(g: GateResults) -> str:
    if not g.available:
        return "The build has no gate results for the champion."
    parts = [f"{g.n_passed} gates passed"]
    if g.n_failed:
        parts.append(f"{g.n_failed} failed ({_join(g.failed)})")
    if g.n_skipped:
        parts.append(f"{g.n_skipped} were skipped ({_join(g.skipped)})")
    outcome = f"; the gate outcome was {g.gate_outcome}" if g.gate_outcome else ""
    return f"On its gates, {_join(parts)}{outcome}."


def _card(c: ModelCard) -> str:
    if not c.available:
        return "The build has no evaluation, so the champion's test metrics are unknown."
    parts = []
    if c.pr_auc is not None:
        iv = c.intervals.get("pr_auc")
        ci = (
            f" ({iv.ci_low:.2f} to {iv.ci_high:.2f})"
            if iv is not None and iv.ci_low is not None and iv.ci_high is not None
            else ""
        )
        parts.append(f"a PR-AUC of {c.pr_auc:.2f}{ci}")
    if c.pr_auc_lift is not None:
        parts.append(f"a lift of {c.pr_auc_lift:.2f} over the base rate")
    if c.brier is not None:
        parts.append(f"a Brier score of {c.brier:.2f}")
    if not parts:
        return "The evaluation records no headline metrics."
    return f"On its test months the champion had {_join(parts)}."


def _drift(d: Drift) -> str:
    if not d.checked:
        return ""  # said with the decision: the build has no status file
    parts = []
    if d.feature_drift:
        parts.append(f"feature drift in {_join(d.feature_drift)}")
    if d.skew:
        parts.append(
            f"training-to-scoring skew in {_join(d.skew)} (the ops evidence doesn't say which of these the model "
            "uses: the monitor also watches features the model excludes)"
        )
    if d.regime:
        parts.append(f"a regime change in {_join(d.regime)}")
    if d.score_drift_flags and d.score_drift is not None:
        sd = d.score_drift
        values = [
            *([f"a PSI of {sd.psi:.2f}"] if sd.psi is not None else []),
            *([f"a mean shift of {sd.mean_shift:.3f}"] if sd.mean_shift is not None else []),
        ]
        parts.append("score drift" + (f" ({_join(values)})" if values else ""))
    if d.lift_drops:
        parts.append(f"a lift drop in {_join([x.month for x in d.lift_drops])}")
    if d.stale_champion_lag_months is not None:
        parts.append(
            f"a stale champion, {d.stale_champion_lag_months} months behind the latest labels"
        )
    if not parts:
        return "The monitor flagged no drift."
    return f"The monitor flagged {_join(parts)}."


def _checks(s: OpsStatus, g: GateResults, c: ModelCard, d: Drift) -> list[str]:
    checks = []
    missing = [
        name
        for name, ok in (
            ("monitor status", s.available),
            ("gate", g.available),
            ("evaluation", c.available),
        )
        if not ok
    ]
    if missing:
        noun = "file" if len(missing) == 1 else "files"
        checks.append(f"Check why the build lacks its {_join(missing)} {noun}.")
    if s.status_from_other_month:
        checks.append(f"Check why the monitor's latest status is from {s.status_v}, not {s.v}.")
    if not s.gold_verified:
        # a gold built before the data checks existed has no verification report (#156 review)
        checks.append(
            "Check why the gold isn't verified: its gold run's verification report, or, for a gold built before "
            "the data checks existed, whether it is still the gold to score from."
        )
    if s.champion_version is None:
        checks.append("Check where the first candidate stands on its gates.")
    checks += [f"Check why gate {gate} failed." for gate in g.failed]
    checks += [f"Check that skipping gate {gate} was expected." for gate in g.skipped]
    if d.feature_drift or d.score_drift_flags:
        checks.append("Check whether the drift holds in next month's scores.")
    if d.lift_drops:
        months = _join([x.month for x in d.lift_drops])
        checks.append(f"Check whether the lift drop in {months} holds in the next test months.")
    if d.stale_champion_lag_months is not None:
        checks.append("Check how far the champion's training labels are behind the latest ones.")
    if not checks:
        checks.append("Check next month's monitor status for new flags.")
    return checks[:MAX_CHECKS]


async def fallback_report(inp: OpsInput, deps: RunDeps) -> OpsReport:
    """The report from the four ops records alone (B9), in fixed plain sentences."""
    t = deps.tools
    s: OpsStatus = deps.use(await t.get_status())
    g: GateResults = deps.use(await t.get_gate_results())
    c: ModelCard = deps.use(await t.get_model_card())
    d: Drift = deps.use(await t.get_drift())
    ids = [s.evidence_id, g.evidence_id, c.evidence_id, d.evidence_id]
    summary = " ".join(
        # unverified gold first, as the prompt asks
        p
        for p in (_gold(s), _champion(s), _decision(s), _gates(g), _card(c), _drift(d))
        if p
    )
    return OpsReport(
        summary=summary,
        sections=[
            OpsSection(title=CHECK_SECTION, body=" ".join(_checks(s, g, c, d)), evidence_ids=ids)
        ],
        evidence_ids=ids,
    )


def model_ops() -> AgentDefinition[OpsInput, OpsReport]:
    """Agent 3: the four ops records gathered in code, one structured model call, the facts filled in code."""
    return AgentDefinition(
        name=AGENT,
        input_type=OpsInput,
        output_type=OpsReport,
        fallback=fallback_report,
        gather=gather_ops,
        validators=VALIDATORS,
        user_prompt=lambda inp: REQUEST,
        complete=complete,
    )
