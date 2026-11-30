"""LLM endpoints (docs/AGENTS_PLAN.md K2): every endpoint that runs an agent calls ``run_llm``.

``run_llm`` runs the agent on the app's one shared ``Runtime``, with the request's id, so:

- **the daily cap (D3)**: ``run_agent`` reserves a run before any model call, or raises ``DailyCapReached``, which
  the app answers with a **429** (``retry_after_s`` and a ``Retry-After`` header: the seconds until the counter's
  UTC day ends). A cache hit is free and a fallback answer gives its run back, so neither counts;
- **the log lines (C2)**: the runtime's hooks are ``JsonLogHooks``: one JSON line per model call and one per run,
  each carrying the request id;
- a bad input is an ``AgentInputError``, a **400**, before any model call.

The runtime is built on the first LLM request, not at startup, so the app starts (and ``/api/v1/health`` answers)
without Google credentials. Until D1 and D3 bring the shared GCS cache and counter, both are in memory: each
instance has its own.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any, TypeVar

from fastapi import FastAPI, Request
from pydantic import BaseModel

from precursorintelligence.agents.cache import InMemoryAnswerCache
from precursorintelligence.agents.counter import InMemoryDailyCounter
from precursorintelligence.agents.logline import JsonLogHooks
from precursorintelligence.agents.runner import (
    AgentDefinition,
    DataVersion,
    RunOutcome,
    Runtime,
    run_agent,
)

from .request_id import request_id_of

InT = TypeVar("InT", bound=BaseModel)
OutT = TypeVar("OutT", bound=BaseModel)

RuntimeFactory = Callable[[], Runtime]


def build_runtime() -> Runtime:
    """The production runtime: settings from ``configs/agents_runtime.yaml``, the Vertex models, the JSON log
    lines, and (until D1 and D3) the in-memory cache and counter."""
    from precursorintelligence.agents.model import build_models
    from precursorintelligence.agents.settings import load_agents_settings

    settings = load_agents_settings()
    return Runtime(
        settings=settings,
        model=build_models(settings),
        cache=InMemoryAnswerCache(),
        counter=InMemoryDailyCounter(
            run_cap=settings.cost_control.daily_run_cap,
            spend_stop_usd=settings.cost_control.daily_spend_stop_usd,
        ),
        hooks=JsonLogHooks(),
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
