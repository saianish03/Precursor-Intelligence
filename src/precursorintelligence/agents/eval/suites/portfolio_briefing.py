"""Agent 4, Portfolio Briefing, and its suite (docs/AGENTS_PLAN.md H4).

Its golden set is ``evals/portfolio_briefing/golden.yaml``, recorded from a real month's evidence by
``scripts/record_portfolio_golden.py``: about a dozen books (insurers' portfolios), each with the records the gather
step reads. ``portfolio_stats`` and ``get_chain`` replay through ``RecordedTools`` with ``EvidenceTools``'s methods.
The top facilities' cached Agent 1 briefs replay too, under ``get_facility_brief`` (``args: {ccn}``, ``result``
a ``BriefRecord`` or null for not briefed yet): production reads them from the answer cache, which the harness
starts empty for each case, so ``RecordedPortfolio.brief`` answers from the case instead.

Scored on citation validity, numeric consistency (100% for this agent, ``configs/agents_eval.yaml``), the fallback
rate and a clean first answer. Run offline with ``python -m precursorintelligence.agents.eval portfolio_briefing``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from pydantic import TypeAdapter

from ...ledger import EvidenceLedger
from ...portfolio_briefing import BriefRecord, PortfolioTools, portfolio_briefing
from ...runner import RunDeps
from ...tools.evidence import Chain, EvidenceTools, PortfolioStats, ToolInputError, normalize_ccn
from ..suite import Case, RecordedCall, RecordedTools, Replay, Suite

RESULT_TYPES: dict[str, Any] = {
    "portfolio_stats": PortfolioStats,
    "get_chain": Chain | None,
}
BRIEFS = "get_facility_brief"
_BRIEF = TypeAdapter(BriefRecord | None)


@dataclass(frozen=True)
class RecordedPortfolio(PortfolioTools):
    """``PortfolioTools`` over one case's recorded outputs; ``ledger`` is what the replay handed out."""

    ledger: EvidenceLedger = field(default_factory=EvidenceLedger)
    briefs: tuple[RecordedCall, ...] = ()

    async def brief(self, ccn: str, deps: RunDeps) -> BriefRecord | None:
        ccn = normalize_ccn(ccn)
        for rec in self.briefs:
            if rec.args == {"ccn": ccn}:
                value = _BRIEF.validate_python(rec.result)
                self.ledger.record(value)
                return value
        raise ToolInputError(f"no recorded {BRIEFS}({ccn!r}) in this golden case")


def make_tools(case: Case, suite_dir: Path) -> Replay:
    evidence = {k: v for k, v in case.tools.items() if k != BRIEFS}
    recorded = RecordedTools(EvidenceTools, evidence, RESULT_TYPES)
    tools = RecordedPortfolio(
        evidence=cast(EvidenceTools, recorded),
        ledger=recorded.ledger,
        briefs=tuple(case.tools.get(BRIEFS, ())),
    )
    return cast(Replay, tools)


SUITE = Suite(
    definition=portfolio_briefing(),
    metrics=("citation_validity", "numeric_consistency", "fallback_rate", "first_answer_clean"),
    make_tools=make_tools,
)
