"""The evaluation metrics (docs/AGENTS_PLAN.md J2): each scores one case, then ``summarize`` turns every case's
scores into rates and holds them to the targets in ``configs/agents_eval.yaml``.

Four of the six metrics are the answer checks ``run_agent`` runs (part B), scored by how often **the model** got them
right:

- **citation validity**: validator 1 (B3, ``ledger.check_evidence_ids``): every evidence ID the answer cites, in an
  ID field or written in its text, was returned by a tool in the run;
- **numeric consistency**: validator 2 (B4, ``guardrails.number_problems``);
- **driver direction**: validator 3 (B5, ``guardrails.direction_problems``);
- **quote fidelity**: validator 4 (B6, ``guardrails.quote_problems``).

``run_agent`` sends an answer that fails one back to the model once, then answers with the fallback template, so every
answer a user sees passes them. These four score **the final answer**, the one a user sees: a number the model gets
wrong first and fixes on the retry passes numeric consistency (a problem on the final answer means the run's checks
and these disagree). A case the template answered (a fallback) is the exception: the retry didn't fix the model's
answers, so every problem they had counts against these four (``from_failures``), as invented evidence IDs must fail
citation validity even though the template's answer passes. How often the model needed the retry is reported (``first_answer_clean``, held only to an agent's
loose floor), and how often the retry failed too is the fallback rate. (#161: a live run had no fallback and every final answer valid, but
6 of 42 first answers had a slip, each a different one, which the retry fixed.)

Three are new, because no single answer can show them:

- **abstention**: the answer abstained exactly when the golden case says it should (an answer with no ``abstained``
  field never abstains);
- **fallback rate**: the share of answers the template wrote (B9) instead of the model;
- **first answer clean**: the run's first answer passed every check, with no retry (its ``validation_failures`` is
  empty). Every report shows it, with each slip the checks found as the case's problems. It has no default
  target; an agent whose retries a user waits for gets a loose floor (Agent 1: 0.75, ``configs/agents_eval.yaml``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from precursorintelligence.common.config import _load_model, _Strict, project_root

from ..errors import ModelRetry
from ..guardrails import (
    DirectionWords,
    EvidenceInconsistent,
    NumberRules,
    QuoteRules,
    RecordLookup,
    direction_problems,
    number_problems,
    quote_problems,
)
from ..ledger import EvidenceLedger, check_evidence_ids

MetricName = Literal[
    "citation_validity",
    "numeric_consistency",
    "driver_direction",
    "quote_fidelity",
    "abstention",
    "fallback_rate",
    "first_answer_clean",
]
METRICS: tuple[MetricName, ...] = (
    "citation_validity",
    "numeric_consistency",
    "driver_direction",
    "quote_fidelity",
    "abstention",
    "fallback_rate",
    "first_answer_clean",
)


@dataclass(frozen=True)
class Check:
    """One metric on one answer: it passed when there are no problems."""

    metric: MetricName
    problems: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return not self.problems


# ----------------------------------------------------------------------------- one answer


def citation_validity(output: Any, ledger: EvidenceLedger) -> Check:
    """B3: every evidence ID the answer cites was returned by a tool in the run."""
    try:
        check_evidence_ids(output, ledger)
    except ModelRetry as exc:
        return Check("citation_validity", (str(exc),))
    return Check("citation_validity")


def numeric_consistency(output: Any, ledger: RecordLookup, rules: NumberRules) -> Check:
    """B4: every number the answer writes matches a record it cites."""
    return Check("numeric_consistency", tuple(number_problems(output, ledger, rules)))


def driver_direction(output: Any, ledger: RecordLookup, words: DirectionWords) -> Check:
    """B5: every driver's "raises" or "lowers" matches its reason's SHAP sign. A recorded reason that contradicts
    its own sign is a broken golden case, reported as a problem of the case."""
    try:
        return Check("driver_direction", tuple(direction_problems(output, ledger, words)))
    except EvidenceInconsistent as exc:
        return Check("driver_direction", (f"data error in the recorded tool outputs: {exc}",))


def quote_fidelity(output: Any, ledger: RecordLookup, rules: QuoteRules) -> Check:
    """B6: every quote is an exact piece of the stored text it cites."""
    return Check("quote_fidelity", tuple(quote_problems(output, ledger, rules)))


FROM_FAILURES: dict[MetricName, str] = {
    "citation_validity": "B3",
    "numeric_consistency": "B4",
    "driver_direction": "B5",
    "quote_fidelity": "B6",
}
"""The metrics that are ``run_agent``'s B checks, and their prefix in ``validation_failures``."""

COMBINED = re.compile(r"^The answer has \d+ problems; fix them all:$")


def first_answer(validation_failures: Iterable[str]) -> Check:
    """``first_answer_clean`` for a case: passed when the run's first answer passed every check. Its problems are
    every problem the checks found on an earlier answer: an answer with several is one entry ("The answer has N
    problems; fix them all:\n1. B5: ..."), so each of its numbered lines counts as its own."""
    lines = (line for f in validation_failures for line in f.splitlines())
    return Check(
        "first_answer_clean",
        tuple(
            re.sub(r"^\d+\. ", "", line)
            for line in lines
            if line.strip() and not COMBINED.match(line)
        ),
    )


def from_failures(final: Check, validation_failures: Iterable[str]) -> Check:
    """One of the four B metrics for a case the template answered: every problem the run's checks found on the model's
    answers (each ``validation_failures`` entry starts with its check, ``"B4: ..."``), plus any problem ``final``
    (the same check on the final answer) still finds, which should never happen."""
    prefix = FROM_FAILURES[final.metric] + ":"
    # an answer with several problems is one entry, "The answer has N problems; fix them all:\n1. B5: ...", so
    # each of its numbered lines counts as its own problem
    problems = (
        re.sub(r"^\d+\. ", "", line) for f in validation_failures for line in f.splitlines()
    )
    during = tuple(p for p in problems if p.startswith(prefix))
    after = tuple(f"final answer: {p}" for p in final.problems)
    return Check(final.metric, during + after)


def abstention(output: Any, should_abstain: bool) -> Check:
    """The answer abstained exactly when the golden case says it should."""
    abstained = bool(getattr(output, "abstained", False))
    if abstained == should_abstain:
        return Check("abstention")
    want = "abstain" if should_abstain else "answer"
    return Check("abstention", (f"should {want}, but {'abstained' if abstained else 'answered'}",))


def fallback(output: Any) -> Check:
    """Whether the template wrote the answer (B9). The metric is a rate over cases: a "problem" here marks one
    fallback answer."""
    if getattr(output, "fallback", False):
        return Check("fallback_rate", ("the fallback template answered",))
    return Check("fallback_rate")


# ----------------------------------------------------------------------------- targets


class Target(_Strict):
    """A rate's bound: at least ``min`` (a share of cases passing) or at most ``max`` (the fallback rate)."""

    min: float | None = Field(default=None, ge=0, le=1)
    max: float | None = Field(default=None, ge=0, le=1)

    def met(self, rate: float) -> bool:
        return (self.min is None or rate >= self.min) and (self.max is None or rate <= self.max)

    def describe(self) -> str:
        parts = [
            f">= {self.min:.0%}" if self.min is not None else "",
            f"<= {self.max:.0%}" if self.max is not None else "",
        ]
        return " and ".join(p for p in parts if p)


class CostCfg(_Strict):
    """The hard cap on one live evaluation run (J3), in USD."""

    default_cap_usd: float = Field(gt=0)
    max_cap_usd: float = Field(gt=0)  # llm-eval.yml refuses a cap above this


class EvalConfig(_Strict):
    """``configs/agents_eval.yaml``."""

    version: Literal[1]
    targets: dict[MetricName, Target]
    agents: dict[str, dict[MetricName, Target]] = Field(default_factory=dict)
    # per agent, the case categories that must pass every metric in every attempt (an injection, an abstention)
    protected: dict[str, list[str]] = Field(default_factory=dict)
    cost: CostCfg

    def targets_for(self, agent: str) -> dict[MetricName, Target]:
        return {**self.targets, **self.agents.get(agent, {})}


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The 95 % Wilson interval of a share ``successes / n``. The unit is the case, not the attempt: repeated attempts
    at one case are not independent evidence about new cases, so ``n`` counts cases."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return (round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4))


def load_eval_config(path: str | Path | None = None) -> EvalConfig:
    return _load_model(EvalConfig, path or project_root() / "configs" / "agents_eval.yaml")


# ----------------------------------------------------------------------------- every case


@dataclass(frozen=True)
class MetricSummary:
    metric: MetricName
    rate: float | None  # None: no case was scored on it
    cases: int
    target: Target | None
    failing: tuple[str, ...] = field(default=())  # case ids

    @property
    def met(self) -> bool:
        """No target, or no case scored: nothing to miss."""
        return self.target is None or self.rate is None or self.target.met(self.rate)


def summarize(
    scores: Mapping[str, Iterable[Check]],
    targets: Mapping[MetricName, Target],
    metrics: Sequence[MetricName] = METRICS,
) -> list[MetricSummary]:
    """Each metric's rate over the cases scored on it, against its target. ``scores``: case id -> its checks.

    For ``fallback_rate`` the rate is the share of fallback answers (lower is better); for every other metric it is
    the share of cases that passed."""
    out = []
    for metric in metrics:
        checks = {cid: c for cid, cs in scores.items() for c in cs if c.metric == metric}
        failing = tuple(cid for cid, c in checks.items() if not c.passed)
        rate: float | None = None
        if checks:
            share_failing = len(failing) / len(checks)
            rate = round(share_failing if metric == "fallback_rate" else 1 - share_failing, 4)
        out.append(MetricSummary(metric, rate, len(checks), targets.get(metric), failing))
    return out
