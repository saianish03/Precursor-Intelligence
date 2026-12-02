"""L11: pre-building Agent 1's briefs after ``build-evidence`` (docs/AGENTS_PLAN.md L11, H2).

Agent 4 (Portfolio Briefing) never runs Agent 1 live: it summarises the briefs already in the answer cache, through
``get_facility_brief`` (H2). This job puts them there once a month: Agent 1's ``overview`` brief of

- the month's ``prebuild.top`` riskiest facilities (50), and
- the demo book's ``prebuild.book_top_n`` riskiest (N, ``configs/demo_book.yaml``), the ones Agent 4 summarises.

Both are ranked by ``portfolio_stats``, so in the order Agent 4's ``top`` lists them (``p`` descending, then CCN).

**The same key as a user request.** Every brief is built by ``facility_investigation.brief_request``, the helper
K3's endpoint and ``get_facility_brief`` use, and run through ``run_agent`` itself, so it is cached under exactly
the key (D1) a ``POST /facilities/{ccn}/brief`` for the ``overview`` would read: same agent, prompt version, model,
input, evidence manifest sha, corpus version and wording rules.

**Its own limit, never the users' cap (D3).** The job's runtime has its own counter (``JobLimit``), not the users'
daily counter: at most ``briefs × (1 + k)`` runs started (Agent 1 plus up to k nested Agent 2 runs each, D4) and
``prebuild.spend_stop_usd``. A run refused by it ends that brief (counted as failed); the users' counter is never
built, read or written.

**Idempotent.** A brief already in the cache is a cache hit in ``run_agent``: no run, no model call, no cost. A
fallback answer is never cached (``run_agent``'s rule, D1), so a rerun tries it again. One brief's failure never
stops the others.

**Bounded.** ``prebuild.concurrency`` briefs at a time (5), within the Vertex quota.

One summary line at the end: built, cached-hit, fallback, failed, runs and cost.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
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


async def select_ccns(
    tools: EvidenceTools, source: EvidenceSource, *, top: int, book: Sequence[str], book_top_n: int
) -> list[str]:
    """The month's ``top`` riskiest, then the book's ``book_top_n`` riskiest not already among them; both ranked by
    ``portfolio_stats``, as Agent 4 ranks its book. A book CCN with no score this month isn't briefed."""
    every = source.table("facility_scores")["ccn"].to_list()
    riskiest = (await tools.portfolio_stats(every, top_n=top)).top if top and every else []
    in_book = (
        (await tools.portfolio_stats(book, top_n=book_top_n)).top if book_top_n and book else []
    )
    return list(dict.fromkeys(s.ccn for s in [*riskiest, *in_book]))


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
    failures: dict[str, str] = field(default_factory=dict)

    def line(self) -> str:
        return (
            f"prebuild-briefs {self.v}: {self.briefs} briefs: {self.built} built, {self.cached} cached-hit, "
            f"{self.fallback} fallback, {self.failed} failed; {self.runs}/{self.run_limit} runs, "
            f"${self.cost_usd:.4f}"
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "v": self.v,
            "briefs": self.briefs,
            "built": self.built,
            "cached_hit": self.cached,
            "fallback": self.fallback,
            "failed": self.failed,
            "runs": self.runs,
            "run_limit": self.run_limit,
            "cost_usd": round(self.cost_usd, 6),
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
    """Run Agent 1's ``overview`` brief of each of ``ccns`` on ``runtime`` (whose counter must be the job's
    ``JobLimit``), ``concurrency`` at a time, and count the outcomes. ``retriever`` and ``regulation`` as K3's
    request passes them (``brief_request``)."""
    if concurrency < 1:
        raise ValueError(f"concurrency must be at least 1: {concurrency}")
    if not isinstance(runtime.counter, JobLimit):
        raise TypeError(
            "the pre-build runs on its own JobLimit, never on the users' daily counter (D3)"
        )
    limit = runtime.counter
    summary = PrebuildSummary(v=data.v, briefs=len(ccns), run_limit=limit.run_limit)
    gate = asyncio.Semaphore(concurrency)

    async def one(ccn: str) -> None:
        async with gate:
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
            elif out.fallback:
                summary.fallback += 1  # never cached (D1): a rerun tries it again
            elif out.cacheable:
                summary.built += 1
            else:  # answered, but by the fallback model or on an uncacheable Agent 2 answer: not in the cache
                summary.failed += 1
                summary.failures[ccn] = (
                    "answered, but not cacheable (the fallback model or Agent 2 answered)"
                )
                log.warning("prebuild-briefs: %s was answered but not cached", ccn)

    await asyncio.gather(*(one(c) for c in ccns))
    summary.runs, summary.cost_usd = limit.runs, limit.cost_usd
    log.info(summary.line())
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
    model: ModelPair,
    cache: AnswerCache,
    hooks: RunHooks | None = None,
) -> PrebuildSummary:
    """The whole job: open the month in ``_current.json`` as the API does (``EvidenceHolder``, so the same
    ``DataVersion``), pick the facilities, and pre-build their briefs on a runtime with the job's own limit."""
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
    runtime = Runtime(
        settings=settings,
        model=model,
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
