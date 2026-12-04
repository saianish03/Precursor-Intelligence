"""L11: pre-building Agent 1's briefs after ``build-evidence`` (docs/AGENTS_PLAN.md L11, H2).

Agent 4 (Portfolio Briefing) never runs Agent 1 live: it summarises the briefs already in the answer cache, through
``get_facility_brief`` (H2). This job puts them there once a month: Agent 1's ``overview`` brief of

- the demo book's ``prebuild.book_top_n`` riskiest (``configs/demo_book.yaml``), the ones the demo opens and Agent 4
  summarises, first, and then
- the month's ``prebuild.top`` riskiest facilities (50) not already among them.

Both are ranked by ``portfolio_stats``, so in the order Agent 4's ``top`` lists them (``p`` descending, then CCN). The
book goes first so that, if the spend stop ends the job early, what it skips is the tail of the month's riskiest.

**The same key as a user request.** Every brief is built by ``facility_investigation.brief_request``, the helper
K3's endpoint (``backend/app/routers/brief.py``) builds its request with too, and run through ``run_agent`` itself,
over the ``DataVersion`` of the month ``EvidenceHolder`` opens, as the API's. So a brief is cached under exactly the
key (D1) a ``POST /facilities/{ccn}/brief`` for the ``overview`` reads: same agent (Agent 2 attached or not), prompt
version, model, input, evidence manifest sha, corpus version and wording rules. ``tests/backend/test_api_brief.py``
serves a pre-built brief through the endpoint as a cache hit.

**Its own limit, never the users' cap (D3).** The job's runtime has its own counter (``JobLimit``), not the users'
daily counter: at most ``briefs × (1 + k)`` runs started (Agent 1 plus up to k nested Agent 2 runs each, D4) and
``prebuild.spend_stop_usd``; the users' counter is never built, read or written.

**The spend stop holds.** A brief starts only while the job's estimated cost so far, plus the most every brief in
flight can still cost, plus the most this one can cost (``brief_max_cost_usd``: 1 + k runs at D4's token limits),
stays within ``spend_stop_usd``. When it doesn't fit, the job waits for the briefs in flight and checks again; when
it doesn't fit with none in flight, the job stops: that brief and every later one are **skipped** (not failed, so
the exit code stays 0), and the summary lists what is in the cache and what was skipped. So the job's estimated cost
(at D4's token limits, which ``run_agent`` checks after each reply, so a run can pass them by its last reply; the
1 + k reservation covers that while a brief is one run, without Agent 2) never passes the stop, unlike the users' daily stop (D3), which the runs in flight can overshoot. ``JobLimit`` still
refuses a run past the run limit or the spend stop, as a backstop (that brief fails).

**Idempotent.** A brief already in the cache is a cache hit in ``run_agent``: no run, no model call, no cost. A
fallback answer is never cached (``run_agent``'s rule, D1), so a rerun tries it again. One brief's failure never
stops the others.

**Bounded.** ``prebuild.concurrency`` briefs at a time (5), within the Vertex quota.

One summary line at the end: built, cached-hit, fallback, failed, skipped, runs and cost.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import field_validator

from precursorintelligence.common.config import _load_model, _Strict, project_root
from precursorintelligence.common.io.object_store import ObjectStore

from .cache import AnswerCache, InMemoryAnswerCache
from .counter import DailyCapReached, DailyUsage
from .evidence_holder import EvidenceHolder
from .facility_investigation import PREBUILT_QUESTION_TYPE, brief_request
from .model import ModelPair
from .runner import AgentDefinition, DataVersion, RunHooks, Runtime, run_agent
from .settings import AgentsSettings, PrebuildCfg
from .tools.evidence import EvidenceTools, normalize_ccn
from .tools.source import EvidenceSource

log = logging.getLogger(__name__)

Outcome = Literal["built", "cached", "fallback", "failed"]


class DemoBook(_Strict):
    """``configs/demo_book.yaml``: the demo book's CCNs."""

    ccns: list[str]

    @field_validator("ccns")
    @classmethod
    def _ccns(cls, v: list[str]) -> list[str]:
        return list(dict.fromkeys(normalize_ccn(c) for c in v))


def load_demo_book(path: str | Path) -> list[str]:
    """The book's CCNs, normalized, repeats once; a relative path is from the repo root."""
    p = Path(path)
    return _load_model(DemoBook, p if p.is_absolute() else project_root() / p).ccns


class JobLimit:
    """The job's own ``DailyCounter`` (L11): it caps the runs the job **starts**, ``run_limit``, and its estimated
    spend, never the users' daily counter (D3). A fallback's run isn't given back, so the limit bounds every run
    the job makes. One counter for the whole job, whatever the day: a job that runs past midnight UTC gets no
    second limit."""

    def __init__(self, *, run_limit: int, spend_stop_usd: float) -> None:
        self.run_limit = run_limit
        self.spend_stop_usd = spend_stop_usd
        self.runs = 0
        self.cost_usd = 0.0
        self._lock = asyncio.Lock()

    def _usage(self, day: date) -> DailyUsage:
        return DailyUsage(day, self.runs, self.cost_usd)

    async def reserve_run(self, day: date) -> DailyUsage:
        async with self._lock:
            if self.runs >= self.run_limit:
                raise DailyCapReached("runs", self._usage(day))
            if self.cost_usd >= self.spend_stop_usd:
                raise DailyCapReached("spend", self._usage(day))
            self.runs += 1
            return self._usage(day)

    async def release_run(self, day: date) -> DailyUsage:
        return self._usage(day)  # the limit counts runs started: a fallback's run stays counted

    async def add_cost(self, day: date, cost_usd: float) -> DailyUsage:
        if cost_usd < 0:
            raise ValueError(f"a cost can't be negative: {cost_usd}")
        async with self._lock:
            self.cost_usd += cost_usd
            return self._usage(day)

    async def usage(self, day: date) -> DailyUsage:
        return self._usage(day)


def run_limit(briefs: int, settings: AgentsSettings) -> int:
    """The job's run limit: each brief is one Agent 1 run and at most k Agent 2 runs (D4)."""
    return briefs * (1 + settings.limits.max_subagent_calls)


def brief_max_cost_usd(settings: AgentsSettings) -> float:
    """The most one brief can cost: 1 + k runs (D4), each at most D4's input and output token limits, at the highest
    listed price (§7: about $0.04 a run, so about $0.12 a brief)."""
    lim = settings.limits
    one_run = max(
        settings.cost_usd(m, lim.input_tokens_limit, lim.output_tokens_limit)
        for m in settings.prices
    )
    return (1 + lim.max_subagent_calls) * one_run


async def select_ccns(
    tools: EvidenceTools, source: EvidenceSource, *, top: int, book: Sequence[str], book_top_n: int
) -> list[str]:
    """The book's ``book_top_n`` riskiest first (the demo's), then the month's ``top`` riskiest not already among
    them; both ranked by ``portfolio_stats``, as Agent 4 ranks its book. A book CCN with no score this month isn't
    briefed."""
    every = source.table("facility_scores")["ccn"].to_list()
    in_book = (
        (await tools.portfolio_stats(book, top_n=book_top_n)).top if book_top_n and book else []
    )
    riskiest = (await tools.portfolio_stats(every, top_n=top)).top if top and every else []
    return list(dict.fromkeys(s.ccn for s in [*in_book, *riskiest]))


@dataclass
class PrebuildSummary:
    v: str
    briefs: int
    run_limit: int
    built: int = 0
    cached: int = 0
    fallback: int = 0
    failed: int = 0
    runs: int = 0
    cost_usd: float = 0.0
    spend_stop_usd: float = 0.0
    failures: dict[str, str] = field(default_factory=dict)
    fallback_ccns: list[str] = field(default_factory=list)  # answered by the fallback: not cached
    in_cache: list[str] = field(default_factory=list)  # built now or already cached
    # never started: the spend stop ended the job
    skipped_ccns: list[str] = field(default_factory=list)

    @property
    def skipped(self) -> int:
        return len(self.skipped_ccns)

    def line(self) -> str:
        stop = f" (the ${self.spend_stop_usd:.2f} spend stop)" if self.skipped else ""
        return (
            f"prebuild-briefs {self.v}: {self.briefs} briefs: {self.built} built, {self.cached} cached-hit, "
            f"{self.fallback} fallback, {self.failed} failed, {self.skipped} skipped{stop}; "
            f"{self.runs}/{self.run_limit} runs, ${self.cost_usd:.4f}"
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "v": self.v,
            "briefs": self.briefs,
            "built": self.built,
            "cached_hit": self.cached,
            "fallback": self.fallback,
            "failed": self.failed,
            "skipped": self.skipped,
            "runs": self.runs,
            "run_limit": self.run_limit,
            "cost_usd": round(self.cost_usd, 6),
            "spend_stop_usd": self.spend_stop_usd,
        }


async def prebuild_briefs(
    runtime: Runtime,
    evidence: EvidenceTools,
    data: DataVersion,
    ccns: Sequence[str],
    *,
    concurrency: int,
    retriever: AgentDefinition[Any, Any] | None = None,
    regulation: Any = None,
) -> PrebuildSummary:
    """Run Agent 1's ``overview`` brief of each of ``ccns``, in order, on ``runtime`` (whose counter must be the job's
    ``JobLimit``), ``concurrency`` at a time, and count the outcomes. A brief starts only while the spend stop has
    room for it and every brief in flight at their most (``brief_max_cost_usd``); with none in flight and still no
    room, the job stops and that brief and the rest are skipped. ``retriever`` and ``regulation`` as K3's request
    passes them (``brief_request``)."""
    if concurrency < 1:
        raise ValueError(f"concurrency must be at least 1: {concurrency}")
    if not isinstance(runtime.counter, JobLimit):
        raise TypeError(
            "the pre-build runs on its own JobLimit, never on the users' daily counter (D3)"
        )
    limit = runtime.counter
    summary = PrebuildSummary(
        v=data.v, briefs=len(ccns), run_limit=limit.run_limit, spend_stop_usd=limit.spend_stop_usd
    )
    per_brief = brief_max_cost_usd(runtime.settings)
    # guards in_flight; notified whenever a brief ends (its cost already added)
    room = asyncio.Condition()
    in_flight = 0

    async def build(ccn: str) -> None:
        try:
            req = brief_request(
                evidence,
                data,
                ccn,
                PREBUILT_QUESTION_TYPE,
                retriever=retriever,
                regulation=regulation,
            )
            out = await run_agent(
                runtime,
                req.definition,
                req.raw_input,
                data=req.data,
                tools=req.tools,
                request_id=f"prebuild-{data.v}-{ccn}",
            )
        except Exception as exc:  # one facility's failure never stops the others
            summary.failed += 1
            summary.failures[ccn] = f"{type(exc).__name__}: {exc}"
            log.warning("prebuild-briefs: %s failed: %s: %s", ccn, type(exc).__name__, exc)
            return
        if out.cache_hit:
            summary.cached += 1
            summary.in_cache.append(ccn)
        elif out.fallback:
            summary.fallback += 1  # never cached (D1): a rerun tries it again
            summary.fallback_ccns.append(ccn)
        elif out.cacheable:
            summary.built += 1
            summary.in_cache.append(ccn)
        else:  # answered, but by the fallback model or on an uncacheable Agent 2 answer: not in the cache
            summary.failed += 1
            summary.failures[ccn] = (
                "answered, but not cacheable (the fallback model or Agent 2 answered)"
            )
            log.warning("prebuild-briefs: %s was answered but not cached", ccn)

    async def one(ccn: str) -> None:
        nonlocal in_flight
        try:
            await build(ccn)
        finally:
            async with room:
                in_flight -= 1
                room.notify_all()

    def fits() -> bool:
        return limit.cost_usd + (in_flight + 1) * per_brief <= limit.spend_stop_usd

    def may_go_on() -> bool:  # a slot with room, or nothing in flight (then fits() decides)
        return in_flight == 0 or (in_flight < concurrency and fits())

    tasks: list[asyncio.Task[None]] = []
    for i, ccn in enumerate(ccns):
        async with room:
            await room.wait_for(may_go_on)
            if not fits():  # nothing in flight and still no room: stop here
                summary.skipped_ccns.extend(ccns[i:])
                log.warning(
                    "prebuild-briefs: the spend stop: $%.4f spent, and a brief can cost up to $%.4f, so no room "
                    "within $%.2f; skipping %d briefs from %s on",
                    limit.cost_usd,
                    per_brief,
                    limit.spend_stop_usd,
                    len(ccns) - i,
                    ccn,
                )
                break
            in_flight += 1
        tasks.append(asyncio.create_task(one(ccn)))
    await asyncio.gather(*tasks)
    summary.runs, summary.cost_usd = limit.runs, limit.cost_usd
    log.info(summary.line())
    log.info("prebuild-briefs: in the cache: %s", " ".join(summary.in_cache) or "none")
    if summary.skipped_ccns:
        log.info("prebuild-briefs: skipped: %s", " ".join(summary.skipped_ccns))
    return summary


def build_cache(settings: AgentsSettings) -> AnswerCache:
    """The shared answer cache of ``cache.backend``, the one the API reads (D1). Only the cache: the users' daily
    counter is never built here (D3)."""
    if settings.cache.backend == "memory":
        log.warning(
            "cache.backend is memory: the pre-built briefs live only as long as this process; set "
            "PI_AGENTS_CACHE_BACKEND=gcs to fill the API's cache"
        )
        return InMemoryAnswerCache()
    from .gcs import GcsAnswerCache, GcsBlobs

    return GcsAnswerCache(GcsBlobs(settings.cache.bucket))


@dataclass(frozen=True)
class PrebuildPlan:
    """The job's resolved settings: ``prebuild`` with the command line's overrides."""

    top: int
    book: list[str]
    book_top_n: int
    concurrency: int
    spend_stop_usd: float

    @classmethod
    def of(
        cls,
        cfg: PrebuildCfg,
        *,
        top: int | None = None,
        book: str | None = None,
        book_top_n: int | None = None,
        concurrency: int | None = None,
    ) -> PrebuildPlan:
        return cls(
            top=cfg.top if top is None else top,
            book=load_demo_book(cfg.book if book is None else book),
            book_top_n=cfg.book_top_n if book_top_n is None else book_top_n,
            concurrency=cfg.concurrency if concurrency is None else concurrency,
            spend_stop_usd=cfg.spend_stop_usd,
        )


async def run_job(
    store: ObjectStore,
    evidence_prefix: str,
    settings: AgentsSettings,
    plan: PrebuildPlan,
    *,
    model: ModelPair | Callable[[], ModelPair],
    cache: AnswerCache,
    hooks: RunHooks | None = None,
) -> PrebuildSummary:
    """The whole job: open the month in ``_current.json`` as the API does (``EvidenceHolder``, so the same
    ``DataVersion``), pick the facilities, and pre-build their briefs on a runtime with the job's own limit.
    ``model`` may be a factory, called only when there is a brief to build: with ``top`` and ``book_top_n`` 0 (the
    DAG's local runs) the job needs no Vertex credentials and makes no call."""
    holder = EvidenceHolder(
        store,
        evidence_prefix,
        timeout_s=settings.tools.timeout_s,
        recheck_s=settings.tools.evidence_recheck_s,
    )
    ev = await holder.get()
    ccns = await select_ccns(
        ev.tools, ev.source, top=plan.top, book=plan.book, book_top_n=plan.book_top_n
    )
    limit = JobLimit(run_limit=run_limit(len(ccns), settings), spend_stop_usd=plan.spend_stop_usd)
    if not ccns:
        summary = PrebuildSummary(
            v=ev.data.v, briefs=0, run_limit=0, spend_stop_usd=plan.spend_stop_usd
        )
        log.info(summary.line())
        return summary
    runtime = Runtime(
        settings=settings,
        model=model if isinstance(model, ModelPair) else model(),
        cache=cache,
        counter=limit,
        hooks=hooks if hooks is not None else RunHooks(),
    )
    log.info(
        "prebuild-briefs %s: %d facilities (top %d, book top %d of %d), %d at a time, at most %d runs",
        ev.data.v,
        len(ccns),
        plan.top,
        plan.book_top_n,
        len(plan.book),
        plan.concurrency,
        limit.run_limit,
    )
    return await prebuild_briefs(runtime, ev.tools, ev.data, ccns, concurrency=plan.concurrency)
