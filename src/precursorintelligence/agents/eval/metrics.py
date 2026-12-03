"""The evaluation metrics (docs/AGENTS_PLAN.md J2): each scores one case, then ``summarize`` turns every case's
scores into rates and holds them to the targets in ``configs/agents_eval.yaml``.

Four of the six metrics are the answer checks ``run_agent`` runs (part B), scored by how often **the model** got them
right:

- **citation validity**: validator 1 (B3, ``ledger.check_evidence_ids``): every evidence ID the answer cites, in an
  ID field or written in its text, was returned by a tool in the run;
- **numeric consistency**: validator 2 (B4, ``guardrails.number_problems``);
- **driver direction**: validator 3 (B5, ``guardrails.direction_problems``);
- **quote fidelity**: validator 4 (B6, ``guardrails.quote_problems``).

``run_agent`` sends an answer that fails one back to the model once, then answers with the fallback template, so the
final answer always passes them. A case therefore passes one of these four only when **none** of its answers failed
that check: the run's ``validation_failures`` hold every problem, prefixed with its check (``B3:`` ... ``B6:``,
``FROM_FAILURES``). A first answer that misses B4 and a retry that fixes it still fails numeric consistency. The
final answer is also checked again (``final_answer``); it should always pass, and a problem there means the run's
checks and these disagree, so it fails the case too.

Two are new, because no single answer can show them:

- **abstention**: the answer abstained exactly when the golden case says it should (an answer with no ``abstained``
  field never abstains);
- **fallback rate**: the share of answers the template wrote (B9) instead of the model.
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
]
METRICS: tuple[MetricName, ...] = (
    "citation_validity",
    "numeric_consistency",
    "driver_direction",
    "quote_fidelity",
    "abstention",
    "fallback_rate",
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
"""The metrics scored from the run's ``validation_failures``, and the check whose prefix marks theirs."""


def from_failures(final: Check, validation_failures: Iterable[str]) -> Check:
    """One of the four B metrics for a case: every problem the run's checks found on any of its answers (each
    ``validation_failures`` entry starts with its check, ``"B4: ..."``), plus any problem ``final`` (the same check
    on the final answer) still finds, which should never happen."""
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
    cost: CostCfg

    def targets_for(self, agent: str) -> dict[MetricName, Target]:
        return {**self.targets, **self.agents.get(agent, {})}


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
