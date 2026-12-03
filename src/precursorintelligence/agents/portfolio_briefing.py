"""Agent 4, Portfolio Briefing: "how risky is this insurer's book?" for a list of CCNs (docs/AGENTS_PLAN.md H1, H2).

The answer is an ``ExecutiveBrief``. **Who writes what (H1).** The facts are filled in code from the run's records
(``complete``, marked ``FROM_EVIDENCE``), so they are exact and never in the model's schema: the book's size and its
mix by risk decile, its chains and the top N facilities, all from ``portfolio_stats`` (counting is done in polars,
never by the model), and each top facility's summary from its cached Agent 1 brief. The model writes only the
``summary`` and the sections, each number in them checked against the cited records by B4, each ID by B3.

**The top N come from the cache, never from live Agent 1 runs (H2).** ``get_facility_brief`` reads, read-only, the
cache entry a user's ``overview`` request for the facility writes (and L11 pre-builds), under the same key, and
returns it as ``brief:<ccn>:<v>``; the brief's own evidence IDs join this run's ledger with it. A facility with no
cached brief is **not briefed yet**: listed with no summary, which isn't a fallback. Live, one Agent 1 brief is up
to 1 + k runs and 40-60 s, so a book's top 10 would be far past the request timeout: a Portfolio brief is one run.

Not yet: the book's top movers (H1). The evidence holds one month's scores, so a change since last month needs the
previous month's scores in the build (E2) first.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .errors import ModelRetry
from .facility_investigation import SERVED, InvestigationBrief, InvestigationInput, Risk
from .guardrails import FROM_EVIDENCE, CcnBook, TextLimits, structure
from .ledger import EvidenceLedger
from .outputs import AgentOutput, Driver, Section
from .runner import AgentDefinition, RunDeps, build_cache_key
from .tools.evidence import (
    Chain,
    EvidenceTools,
    FacilityScore,
    PortfolioStats,
    Record,
    ToolInputError,
)
from .tools.source import EvidenceError

AGENT = "portfolio_briefing"

log = logging.getLogger(__name__)

BRIEF_QUESTION = "overview"
"""The Agent 1 brief a Portfolio brief reads: the one L11 pre-builds and a user's facility request defaults to."""

MAX_CHAINS = 3
"""The chains of the book a brief names, most facilities first."""

SECTIONS: dict[str, TextLimits] = {
    "Risk mix": TextLimits(max_chars=800),
    "Riskiest facilities": TextLimits(max_chars=1500),
    "Chains": TextLimits(max_chars=800),
}
SUMMARY = TextLimits(min_chars=20, max_chars=800)


# ----------------------------------------------------------------------------- H2: a cached Agent 1 brief


class BriefRecord(Record):
    """``brief:<ccn>:<v>``: a cached Agent 1 ``overview`` brief, as Agent 4 reads it. Its ``evidence_ids`` (and its
    risk's and drivers') join the run's ledger with it, so an answer may cite them (B3)."""

    ccn: str
    summary: str
    risk: Risk | None
    drivers: list[Driver]
    evidence_ids: list[str]


@dataclass(frozen=True)
class PortfolioTools:
    """What a Portfolio run reads. ``investigation`` is Agent 1's definition as the API serves it
    (``facility_investigation.SERVED``), so the cache key is the one a user's facility request (and L11) writes."""

    evidence: EvidenceTools
    investigation: AgentDefinition[Any, Any] = SERVED


def brief_id(ccn: str, v: str) -> str:
    return f"brief:{ccn}:{v}"


async def get_facility_brief(ccn: str, deps: RunDeps) -> BriefRecord | None:
    """The facility's cached Agent 1 ``overview`` brief for this run's month, or None when there is none (not
    briefed yet). Read-only: it never runs Agent 1, and a fallback answer is never in the cache."""
    t = _tools(deps)
    inp = InvestigationInput.model_validate({"ccn": ccn, "question_type": BRIEF_QUESTION})
    key = build_cache_key(deps.runtime, t.investigation, inp, deps.data)
    cached = await deps.runtime.cache.get(key.digest())
    if cached is None:
        return None
    try:
        brief = InvestigationBrief.model_validate(cached)
    except ValidationError as exc:
        # an entry that no longer fits the brief (its output model changed without a prompt bump): Agent 1 writes a
        # fresh one on its next run; until then the facility shows as not briefed yet
        log.warning(
            "cached %s brief for %s doesn't fit InvestigationBrief: %s",
            BRIEF_QUESTION,
            inp.ccn,
            exc,
        )
        return None
    v = t.evidence.v  # the month of the evidence the brief's key was built on (its manifest sha)
    return BriefRecord(
        evidence_id=brief_id(inp.ccn, v),
        v=v,
        gold_run_id=t.evidence.gold_run_id,
        ccn=inp.ccn,
        summary=brief.summary,
        risk=brief.risk,
        drivers=brief.drivers,
        evidence_ids=brief.evidence_ids,
    )


def _tools(deps: RunDeps) -> PortfolioTools:
    if not isinstance(deps.tools, PortfolioTools):
        raise TypeError(f"{AGENT} needs PortfolioTools, got {type(deps.tools).__name__}")
    return deps.tools


# ----------------------------------------------------------------------------- H1: the answer and its facts


class PortfolioInput(BaseModel):
    """An insurer's book: CCNs, each checked, repeats dropped, at most ``inputs.portfolio_max_ccns`` (B1)."""

    model_config = ConfigDict(extra="forbid")

    ccns: CcnBook


class _Fact(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BookFacts(_Fact):
    """The book's size and its mix, as ``portfolio_stats`` counted them."""

    n_requested: int
    n_scored: int
    unscored_ccns: list[str]
    decile_counts: dict[int, int] = Field(
        description="every decile 1-10, 1 is the riskiest tenth of the month"
    )
    mean_p: float | None
    expected_facilities_with_event: float
    evidence_id: str


class ChainFact(_Fact):
    chain_id: str
    facilities_in_book: int
    n_facilities: (
        int | None
    )  # the whole chain's, from its roll-up; None when the run has no roll-up for it
    evidence_id: str  # the chain record when the run has one, else the portfolio record


class TopFacility(_Fact):
    """One of the book's riskiest facilities. ``briefed`` is false when no Agent 1 brief is cached for it yet: it
    then has no summary."""

    ccn: str
    p: float
    risk_decile: int
    risk_percentile: float
    briefed: bool
    summary: str | None
    evidence_id: str  # its score record
    brief_id: str | None


class ExecutiveBrief(AgentOutput):
    """Agent 4's answer. The facts (``FROM_EVIDENCE``) are filled in code from the run's records; the model writes the
    ``summary`` and the sections."""

    book: Annotated[BookFacts | None, FROM_EVIDENCE] = None
    chains: Annotated[list[ChainFact], FROM_EVIDENCE] = []
    top: Annotated[list[TopFacility], FROM_EVIDENCE] = []
    summary: str
    sections: list[Section] = []


def brief_facts(
    stats: PortfolioStats | None,
    briefs: dict[str, BriefRecord],
    chains: dict[str, Chain],
) -> dict[str, object]:
    """The ``FROM_EVIDENCE`` fields of an ``ExecutiveBrief``: copied from ``stats`` (none when the run has none), with
    each top facility's cached brief and each named chain's roll-up."""
    if stats is None:
        return {"book": None, "chains": [], "top": []}
    return {
        "book": BookFacts(
            n_requested=stats.n_requested,
            n_scored=stats.n_scored,
            unscored_ccns=list(stats.unscored_ccns),
            decile_counts=dict(stats.decile_counts),
            mean_p=stats.mean_p,
            expected_facilities_with_event=stats.expected_facilities_with_event,
            evidence_id=stats.evidence_id,
        ),
        "chains": [
            ChainFact(
                chain_id=chain_id,
                facilities_in_book=n,
                n_facilities=chains[chain_id].n_facilities if chain_id in chains else None,
                evidence_id=chains[chain_id].evidence_id
                if chain_id in chains
                else stats.evidence_id,
            )
            for chain_id, n in list(stats.chain_counts.items())[:MAX_CHAINS]
        ],
        "top": [_top(s, briefs.get(s.ccn)) for s in stats.top],
    }


def _top(score: FacilityScore, brief: BriefRecord | None) -> TopFacility:
    return TopFacility(
        ccn=score.ccn,
        p=score.p,
        risk_decile=score.risk_decile,
        risk_percentile=score.risk_percentile,
        briefed=brief is not None,
        summary=brief.summary if brief is not None else None,
        evidence_id=score.evidence_id,
        brief_id=brief.evidence_id if brief is not None else None,
    )


def facts_from_ledger(ledger: EvidenceLedger, v: str) -> dict[str, object]:
    """``brief_facts`` for the records the run's ledger holds: its portfolio record of month ``v``, and the briefs and
    chain roll-ups of the facilities and chains it names. ``EvidenceError`` unless there is exactly one portfolio
    record: the gather step always fetches one, so none (or two) is a bug, never "no facts"."""
    found = [
        r
        for i in sorted(ledger.ids)
        if isinstance(r := ledger.record_of(i), PortfolioStats) and r.v == v
    ]
    if len(found) != 1:
        raise EvidenceError(
            f"the run holds {len(found)} portfolio records of {v}; it needs exactly one"
        )
    stats = found[0]
    briefs = {
        s.ccn: b
        for s in stats.top
        if isinstance(b := ledger.record_of(brief_id(s.ccn, stats.v)), BriefRecord)
    }
    chains = {
        c: r
        for c in stats.chain_counts
        if isinstance(r := ledger.record_of(f"chain:{c}:{stats.v}"), Chain)
    }
    return brief_facts(stats, briefs, chains)


# ----------------------------------------------------------------------------- H1: the checks

check_structure = structure(sections=SECTIONS, fields={"summary": SUMMARY})
"""Validator 5 (B7) for Agent 4: the three sections, each once, and the summary within its limits."""


def check_cites(output: ExecutiveBrief, deps: RunDeps) -> None:
    """The text rests on the run's own records: the answer cites the portfolio record, each section cites a record, and
    every cited ID is a record the run read (the portfolio, a score, a chain or a brief). A cached brief's own IDs
    (its citations, penalties and reasons) join the ledger only as the brief's provenance: B3 would accept them, but
    the run holds no record behind them, so a facility's details are cited through its ``brief:<ccn>:<v>``."""
    problems = []
    if not any(i.startswith("portfolio:") for i in output.evidence_ids):
        problems.append("the answer's `evidence_ids` don't cite the portfolio record")
    problems += [
        f"the section {s.title!r} cites no record" for s in output.sections if not s.evidence_ids
    ]
    cited = dict.fromkeys(
        [*output.evidence_ids, *(i for s in output.sections for i in s.evidence_ids)]
    )
    if nested := [i for i in cited if i in deps.ledger and deps.ledger.record_of(i) is None]:
        problems.append(
            f"{nested} are inside a facility's cached brief, not records of this run: cite the brief "
            "(brief:<ccn>:<v>) instead"
        )
    if problems:
        raise ModelRetry("Cite the records the text rests on: " + "; ".join(problems) + ".")


# ----------------------------------------------------------------------------- H2: the evidence, gathered in code


async def gather_portfolio(inp: PortfolioInput, deps: RunDeps) -> dict[str, Any]:
    """The book's counts, its top N facilities' cached briefs and its largest chains' roll-ups, fetched in code before
    the model is asked (A3: Agents 2-4 gather). The top N is ``portfolio.top_n`` in configs/agents_runtime.yaml."""
    t = _tools(deps)
    stats = await t.evidence.portfolio_stats(inp.ccns, top_n=deps.runtime.settings.portfolio.top_n)
    briefs = await asyncio.gather(*(get_facility_brief(s.ccn, deps) for s in stats.top))
    chains = await asyncio.gather(*(_chain(t, c) for c in list(stats.chain_counts)[:MAX_CHAINS]))
    return {
        "portfolio": stats,
        "briefs": [b for b in briefs if b is not None],
        "chains": [c for c in chains if c is not None],
    }


async def _chain(t: PortfolioTools, chain_id: str) -> Chain | None:
    try:
        return await t.evidence.get_chain(chain_id)
    except ToolInputError:  # an id the tool can't look up: the chain is listed without its roll-up
        return None


def complete(output: ExecutiveBrief, deps: RunDeps) -> ExecutiveBrief:
    """Fills the facts (``FROM_EVIDENCE``) from the run's records, over anything the model put there."""
    return output.model_copy(update=facts_from_ledger(deps.ledger, deps.data.v))
