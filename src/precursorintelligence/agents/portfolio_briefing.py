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
import re
from dataclasses import dataclass
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .errors import ModelRetry
from .facility_investigation import SERVED, InvestigationBrief, InvestigationInput, Risk
from .guardrails import FROM_EVIDENCE, CcnBook, TextLimits, model_written_text, structure
from .ledger import EvidenceLedger, prose_evidence_ids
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

CHAIN_NAMED = re.compile(
    r"\bchain\s+(?:ID\s+)?#?([A-Za-z0-9_.-]*\d[A-Za-z0-9_.-]*)\b", re.IGNORECASE
)
"""A chain named in the text by its id ("chain 88", "chain C1"): an id holds a digit, so "chain roll-up" isn't one."""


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

    async def brief(self, ccn: str, deps: RunDeps) -> BriefRecord | None:
        """The facility's cached Agent 1 brief (``get_facility_brief``). A method, so the evaluation can replay a
        case's recorded briefs (agents/eval/suites/portfolio_briefing.py) without a filled cache."""
        return await get_facility_brief(ccn, deps)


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
    n_unscored: int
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
    # exactly the three, as the schema the model fills states: required isn't non-empty (#175), and B7 still checks
    # each title appears once and its length
    sections: list[Section] = Field(min_length=3, max_length=3)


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
            n_unscored=stats.n_unscored,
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
        [
            *output.evidence_ids,
            *(i for s in output.sections for i in s.evidence_ids),
            *prose_evidence_ids(output),
        ]
    )

    if nested := [i for i in cited if i in deps.ledger and deps.ledger.record_of(i) is None]:
        problems.append(
            f"{nested} are inside a facility's cached brief, not records of this run: cite the brief "
            "(brief:<ccn>:<v>) instead"
        )
    # B4 never reads "chain 88" as a number (it is a name), so a chain the text names must be one of the book's
    stats = [r for i in cited if isinstance(r := deps.ledger.record_of(i), PortfolioStats)]
    book_chains = {c for r in stats for c in r.chain_counts}
    text = " ".join(t for _, t in model_written_text(output))
    if unknown := sorted({c for c in CHAIN_NAMED.findall(text) if c not in book_chains}):
        problems.append(
            f"the text names {', '.join('chain ' + c for c in unknown)}, which isn't among the book's chains "
            f"({', '.join(sorted(book_chains)) or 'none'})"
        )
    if problems:
        raise ModelRetry("Cite the records the text rests on: " + "; ".join(problems) + ".")


# ----------------------------------------------------------------------------- H2: the evidence, gathered in code


async def gather_portfolio(inp: PortfolioInput, deps: RunDeps) -> dict[str, Any]:
    """The book's counts, its top N facilities' cached briefs and its largest chains' roll-ups, fetched in code before
    the model is asked (A3: Agents 2-4 gather). The top N is ``portfolio.top_n`` in configs/agents_runtime.yaml."""
    t = _tools(deps)
    stats = await t.evidence.portfolio_stats(inp.ccns, top_n=deps.runtime.settings.portfolio.top_n)
    briefs = await asyncio.gather(*(t.brief(s.ccn, deps) for s in stats.top))
    if None in briefs:
        # an answer that says "not briefed yet" turns false when the brief lands (L11, or a user's request): it is
        # answered again rather than served from the cache for the rest of the month
        deps.not_cacheable = "a top facility isn't briefed yet"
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


# ----------------------------------------------------------------------------- H3: the fallback (B9)

MAX_LISTED = 8
"""Unscored CCNs the fallback names; the rest are counted."""
MAX_RISKIEST = 5
"""Top facilities the fallback names in its text (all of them are in the ``top`` facts)."""


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def ordinal(n: int) -> str:
    """91 as "91st", 92 as "92nd", 93 as "93rd", 11 to 13 as "11th" to "13th"."""
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _book_summary(s: PortfolioStats) -> str:
    if s.n_requested == 1:
        if not s.n_scored:
            return "The one facility in the book has no score this month."
        f = s.top[0] if s.top else None
        where = f", the {ordinal(round(f.risk_percentile))} percentile" if f else ""
        return (
            f"The one facility in the book has a score this month: a {s.mean_p:.0%} estimated probability of a "
            f"serious health citation within 12 months{where}."
        )
    if not s.n_scored:
        return f"None of the {s.n_requested} facilities in the book has a score this month."
    top = s.decile_counts.get(1, 0)
    return (
        f"{s.n_scored} of the {s.n_requested} facilities in the book have a score this month, {top} of them in "
        f"the riskiest tenth of facilities. Their mean estimated probability of a serious health citation within "
        f"12 months is {s.mean_p:.0%}, and the expected number of facilities with a serious health citation "
        f"within 12 months is {s.expected_facilities_with_event:.2f}."
    )


def _mix(s: PortfolioStats) -> str:
    parts = [f"decile {d}: {n}" for d, n in sorted(s.decile_counts.items()) if n]
    mix = (
        f"By risk decile, where decile 1 is the riskiest tenth of facilities: {'; '.join(parts)}."
        if parts
        else "No facility in the book has a score this month."
    )
    if s.unscored_ccns:
        listed = _join(s.unscored_ccns[:MAX_LISTED])
        if s.n_unscored == 1:
            mix += f" 1 has no score this month: {listed}."
        else:
            among = "among them" if s.n_unscored > MAX_LISTED else "they are"
            mix += f" {s.n_unscored} have no score this month; {among} {listed}."
    return mix


def _riskiest(s: PortfolioStats, briefed: set[str]) -> str:
    if not s.top:
        return "No facility in the book has a score this month."
    parts = [
        f"{f.ccn} at a {f.p:.0%} estimated probability, the {ordinal(round(f.risk_percentile))} percentile"
        + ("" if f.ccn in briefed else " (not briefed yet)")
        for f in s.top[:MAX_RISKIEST]
    ]
    return f"The riskiest facilities in the book: {'; '.join(parts)}."


def _chains(s: PortfolioStats, chains: dict[str, Chain]) -> str:
    named = list(s.chain_counts.items())[:MAX_CHAINS]
    if not named:
        return "No scored facility in the book belongs to a chain."
    parts = [
        f"chain {chain_id} has {n} of the book's scored facilities"
        + (f", of {chains[chain_id].n_facilities} in the chain" if chain_id in chains else "")
        for chain_id, n in named
    ]
    return f"The largest chains in the book: {'; '.join(parts)}."


async def fallback_brief(inp: PortfolioInput, deps: RunDeps) -> ExecutiveBrief:
    """The brief from the run's records alone (B9), in fixed plain sentences. The cached summaries aren't repeated:
    they are in the facts (``top``)."""
    gathered = deps.use(await gather_portfolio(inp, deps))
    s: PortfolioStats = gathered["portfolio"]
    briefed = {b.ccn for b in gathered["briefs"]}
    chains = {c.chain_id: c for c in gathered["chains"]}
    top_ids = [f.evidence_id for f in s.top[:MAX_RISKIEST]]
    chain_ids = [c.evidence_id for c in gathered["chains"]]
    return ExecutiveBrief(
        summary=_book_summary(s),
        sections=[
            Section(title="Risk mix", body=_mix(s), evidence_ids=[s.evidence_id]),
            Section(
                title="Riskiest facilities",
                body=_riskiest(s, briefed),
                evidence_ids=top_ids or [s.evidence_id],
            ),
            Section(
                title="Chains", body=_chains(s, chains), evidence_ids=[s.evidence_id, *chain_ids]
            ),
        ],
        evidence_ids=[s.evidence_id, *top_ids, *chain_ids],
    )


# ----------------------------------------------------------------------------- H3: the agent


def portfolio_briefing() -> AgentDefinition[PortfolioInput, ExecutiveBrief]:
    """Agent 4: the book's records gathered in code (its cached Agent 1 briefs included), one structured model call,
    the facts filled in code. It never runs Agent 1, so one Portfolio brief is one run."""
    return AgentDefinition(
        name=AGENT,
        input_type=PortfolioInput,
        output_type=ExecutiveBrief,
        fallback=fallback_brief,
        gather=gather_portfolio,
        validators=[check_structure, check_cites],
        complete=complete,
    )
