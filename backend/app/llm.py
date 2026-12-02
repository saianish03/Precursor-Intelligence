"""LLM endpoints (docs/AGENTS_PLAN.md K2): every endpoint that runs an agent calls ``run_llm``.

``run_llm`` runs the agent on the app's one shared ``Runtime``, with the request's id, so:

- **the daily cap (D3)**: ``run_agent`` reserves a run before any model call, or raises ``DailyCapReached``, which
  the app answers with a **429** (``retry_after_s`` and a ``Retry-After`` header: the seconds until the counter's
  UTC day ends). A cache hit is free and a fallback answer gives its run back, so neither counts;
- **the log lines (C2)**: the runtime's hooks are ``JsonLogHooks``: one JSON line per model call and one per run,
  each carrying the request id;
- **the traces (C1)**: with ``tracing.exporter`` set (Cloud Run: ``cloud_trace``), the hooks also make one trace
  per request (``agents/tracing.py``), and the app's lifespan sends what is still queued when the instance stops;
- a bad input is an ``AgentInputError``, a **400**, before any model call.

The runtime is built on the first LLM request, not at startup, so the app starts (and ``/api/v1/health`` answers)
without Google credentials. ``cache.backend`` in ``configs/agents_runtime.yaml`` picks the answer cache and the
daily counter: ``gcs`` (Cloud Run) shares both across instances in the cache bucket (D1, D3); ``memory`` (the
default, for local runs) gives each instance its own. A run the shared counter can't count is a **503**.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any, TypeVar

from fastapi import FastAPI, Request
from pydantic import BaseModel

from precursorintelligence.agents.cache import AnswerCache, InMemoryAnswerCache
from precursorintelligence.agents.counter import DailyCounter, InMemoryDailyCounter
from precursorintelligence.agents.gcs import Blobs, GcsAnswerCache, GcsBlobs, GcsDailyCounter
from precursorintelligence.agents.logline import JsonLogHooks
from precursorintelligence.agents.runner import (
    AgentDefinition,
    DataVersion,
    RunOutcome,
    Runtime,
    run_agent,
)
from precursorintelligence.agents.settings import AgentsSettings

from .request_id import request_id_of

log = logging.getLogger(__name__)

InT = TypeVar("InT", bound=BaseModel)
OutT = TypeVar("OutT", bound=BaseModel)

RuntimeFactory = Callable[[], Runtime]


def build_runtime() -> Runtime:
    """The production runtime: settings from ``configs/agents_runtime.yaml``, the Vertex models, the JSON log
    lines with the traces ``tracing.exporter`` picks, and the cache and counter ``cache.backend`` picks."""
    from precursorintelligence.agents.model import build_models
    from precursorintelligence.agents.settings import load_agents_settings
    from precursorintelligence.agents.tracing import tracing_hooks

    settings = load_agents_settings()
    cache, counter = build_cache_and_counter(settings)
    return Runtime(
        settings=settings,
        model=build_models(settings),
        cache=cache,
        counter=counter,
        hooks=tracing_hooks(settings, JsonLogHooks()),
    )


def build_cache_and_counter(
    settings: AgentsSettings, *, blobs: Blobs | None = None
) -> tuple[AnswerCache, DailyCounter]:
    """The answer cache and daily counter of ``cache.backend``. With ``gcs``, both share one bucket client
    (``blobs``: tests pass a fake)."""
    caps = settings.cost_control
    if settings.cache.backend == "memory":
        return InMemoryAnswerCache(), InMemoryDailyCounter(
            run_cap=caps.daily_run_cap, spend_stop_usd=caps.daily_spend_stop_usd
        )
    shared = blobs if blobs is not None else GcsBlobs(settings.cache.bucket)
    return GcsAnswerCache(shared), GcsDailyCounter(
        shared, run_cap=caps.daily_run_cap, spend_stop_usd=caps.daily_spend_stop_usd
    )


class RuntimeHolder:
    """Builds the runtime once, on first use, for the whole app (one counter and one cache per instance)."""

    def __init__(self, factory: RuntimeFactory) -> None:
        self._factory = factory
        self._runtime: Runtime | None = None
        self._lock = asyncio.Lock()

    async def get(self) -> Runtime:
        if self._runtime is None:
            async with self._lock:
                if self._runtime is None:
                    self._runtime = await asyncio.to_thread(self._factory)
        return self._runtime

    async def close(self) -> None:
        """Flush the hooks of a runtime that was built (the traces still queued), off the event loop. A failure is
        logged, never raised: the instance is stopping anyway."""
        if self._runtime is None:
            return
        try:
            await asyncio.to_thread(self._runtime.hooks.shutdown)
        except Exception:
            log.warning("flushing the agents' hooks on shutdown failed", exc_info=True)


def install_runtime(app: FastAPI, factory: RuntimeFactory) -> None:
    app.state.runtime = RuntimeHolder(factory)


async def run_llm(
    request: Request,
    definition: AgentDefinition[InT, OutT],
    raw_input: Any,
    *,
    data: DataVersion,
    tools: Any = None,
) -> RunOutcome[OutT]:
    """Run ``definition`` for this request. Call it from an endpoint on an LLM router (``main.LLM_ROUTERS``)."""
    runtime = await request.app.state.runtime.get()
    return await run_agent(
        runtime, definition, raw_input, data=data, request_id=request_id_of(request), tools=tools
    )
