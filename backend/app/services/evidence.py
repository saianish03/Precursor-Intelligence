"""Agent 2 for the API (docs/AGENTS_PLAN.md K4), until it is ported onto ``run_agent``.

Agent 2 (``agents/evidence_retriever.py``, #114) still runs on Pydantic AI, so it can't go through ``llm.run_llm``:
``run_agent`` takes a LangChain ``AgentDefinition``, and the port (a gathered search instead of the model's own
tools, a new prompt version and a golden-set run on the real model, J4) is its own PR. Until then ``search_evidence``
gives the endpoint what ``run_llm`` gives every other LLM endpoint, on the app's one shared ``Runtime``:

- **input checks first** (B1): the request model refuses a bad question, and an ``as_of`` with no wording in force
  is a 400, before any model call;
- **the language check** (B8): Agent 2's output validator checks the claims and the abstain_reason against
  ``runtime.language``, so a banned phrase gets the run's one retry and a second one the fallback, never the cache.
  B2 (tool output marked as data, ``DATA_RULE``) needs a new prompt version and waits for the port;
- **the answer cache** (D1): ``runtime.cache``, keyed like ``run_agent``'s (the agent, prompt version, model, the
  validated input, the corpus version and the wording rules). A hit is free, so it is served over the cap. Only an
  answer the model wrote and the validators passed is stored, never a fallback;
- **the daily cap and spend stop** (D3): one run reserved on ``runtime.counter`` before the model is called, or
  ``DailyCapReached``, which the app answers with its 429 (``CounterUnavailable``, when the shared counter can't
  count the run, is its 503). A fallback gives its run back; the run's estimated cost
  (C3, ``settings.cost_usd``) is added either way;
- **the log lines** (C2): one ``agent_run`` line through ``runtime.hooks`` with the request id and, for a run that
  called the model, one ``llm_call`` line with the run's totals (``call: 1``, ``phase: "answer"``), so C4's call
  and spend metrics and the spend alert, which sum ``llm_call`` lines, include Agent 2. Pydantic AI's calls aren't
  seen one by one, so it is one line per run until the port brings a line per call.

The model is the runtime's primary model, through the same OpenAI client (and Google token) LangChain uses, with no
fallback model: Agent 2 has its own deterministic fallback answer (B9). This module goes when the port lands; the
endpoint then calls ``run_llm`` like the others.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from pydantic import ValidationError
from pydantic_ai.models import Model
from pydantic_ai.usage import RunUsage

from precursorintelligence.agents.cache import CacheKey
from precursorintelligence.agents.corpus import DEFAULT_PREFIX, Corpus, CorpusError, load_corpus
from precursorintelligence.agents.counter import CounterUnavailable, DailyCapReached
from precursorintelligence.agents.evidence_retriever import (
    AGENT_NAME,
    MAX_TOKENS,
    USAGE_LIMITS,
    EvidenceSet,
    Prompt,
    arun_evidence_retriever,
    check_as_of,
    load_prompt,
)
from precursorintelligence.agents.guardrails import rules_digest
from precursorintelligence.agents.runner import CallLog, RunLog, Runtime, _safe_hook

from ..errors import ApiError
from ..request_id import request_id_of
from ..schemas.evidence import EvidenceSearchRequest

log = logging.getLogger(__name__)

CorpusFactory = Callable[[], Corpus]
RetrieverModelFactory = Callable[[Runtime], Model]


def load_current_corpus(env: str = "dev", *, env_path: str | Path | None = None) -> Corpus:
    """The corpus ``agents/corpus/_current.json`` points at, in the object store of ``configs/<env>.yaml``.

    Only the ``object_store`` block is read: the full settings would also expand prod's ``${PI_DATABASE_URL}``,
    which Cloud Run, with no metadata store, doesn't set."""
    from precursorintelligence.common.config import load_object_store_cfg
    from precursorintelligence.common.io.object_store import (
        FsspecObjectStore,
        LocalObjectStore,
        ObjectStore,
    )

    cfg = load_object_store_cfg(env, env_path=env_path)
    store: ObjectStore
    if cfg.kind == "local":
        store = LocalObjectStore(cfg.root, immutable=cfg.immutable or "chmod")
    else:  # gcs, memory: as common/io/registry.py builds them
        store = FsspecObjectStore(
            cfg.root, immutable=cfg.immutable, storage_options=cfg.storage_options
        )
    return load_corpus(store, prefix=DEFAULT_PREFIX)


def vertex_retriever_model(runtime: Runtime) -> Model:
    """A Pydantic AI model for the runtime's primary model id, on the runtime's own OpenAI client (Vertex's
    OpenAI-compatible endpoint, with the refreshed Google token, ``agents/model.py``).

    No ``response_format`` is sent: Agent 2 asks for its answer as JSON text (``PromptedOutput``), and a
    ``json_object`` format on a request that also offers tools is untested on Vertex, so each request is the plain
    tool-calling one L4 checked."""
    from openai import AsyncOpenAI
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.profiles import ModelProfile
    from pydantic_ai.providers.openai import OpenAIProvider

    client = getattr(runtime.model.primary, "root_async_client", None)
    if not isinstance(client, AsyncOpenAI):
        raise RuntimeError("the runtime's primary model has no OpenAI client for Agent 2")
    return OpenAIChatModel(
        runtime.model.primary_id,
        provider=OpenAIProvider(openai_client=client),
        # merged over the provider's profile
        profile=ModelProfile(supports_json_object_output=False),
    )


class RetrieverHolder:
    """Loads the corpus, the prompt and the model once, on the first search, for the whole app (like the runtime:
    the app starts, and ``/api/v1/health`` answers, without the object store or Google credentials). The corpus
    is kept for the instance's life; a rebuilt corpus is picked up by the next instance. A corpus that can't be
    read (none published yet, ``CorpusError``, or the object store failing) is a 503 ``evidence_unavailable``, with
    the reason in the log; it isn't kept, so the next search tries again."""

    def __init__(self, corpus_factory: CorpusFactory, model_factory: RetrieverModelFactory) -> None:
        self._corpus_factory = corpus_factory
        self._model_factory = model_factory
        self._loaded: tuple[Corpus, Prompt, Model] | None = None
        self._lock = asyncio.Lock()

    async def get(self, runtime: Runtime) -> tuple[Corpus, Prompt, Model]:
        if self._loaded is None:
            async with self._lock:
                if self._loaded is None:
                    try:
                        corpus = await asyncio.to_thread(self._corpus_factory)
                    except (CorpusError, OSError):
                        log.exception("Agent 2's corpus couldn't be loaded")
                        raise ApiError(
                            503,
                            "evidence_unavailable",
                            "Evidence search isn't available: the CMS requirements corpus can't be read. "
                            "Try again later.",
                        ) from None
                    prompt = await asyncio.to_thread(load_prompt)
                    self._loaded = (corpus, prompt, self._model_factory(runtime))
        return self._loaded


def install_retriever(
    app: FastAPI, corpus_factory: CorpusFactory, model_factory: RetrieverModelFactory
) -> None:
    app.state.retriever = RetrieverHolder(corpus_factory, model_factory)


def _cost_usd(runtime: Runtime, usage: RunUsage) -> tuple[int, int, float, bool]:
    """The run's tokens, estimated cost on the primary model, and whether the tokens are an estimate. A run whose
    calls reported no tokens is priced at its limits, never at $0, so it can't slip past the spend stop (as
    ``run_agent`` does)."""
    tokens_in, tokens_out = usage.input_tokens, usage.output_tokens
    estimated = bool(usage.requests and not (tokens_in or tokens_out))
    if estimated:
        tokens_in = USAGE_LIMITS.input_tokens_limit or 0
        tokens_out = usage.requests * MAX_TOKENS
    model = runtime.settings.model.primary
    return tokens_in, tokens_out, runtime.settings.cost_usd(model, tokens_in, tokens_out), estimated


async def search_evidence(request: Request, body: EvidenceSearchRequest) -> EvidenceSet:
    """Answer one search for this request; see the module docstring for the steps."""
    runtime: Runtime = await request.app.state.runtime.get()
    corpus, prompt, model = await request.app.state.retriever.get(runtime)
    rid = request_id_of(request)
    started = time.perf_counter()

    def emit(
        outcome: Literal["answered", "cache_hit", "fallback", "capped", "error"],
        *,
        usage: RunUsage | None = None,
        failures: list[str] | None = None,
        error: str | None = None,
    ) -> float:
        tokens_in, tokens_out, cost, estimated = (
            _cost_usd(runtime, usage) if usage else (0, 0, 0.0, False)
        )
        latency_ms = (time.perf_counter() - started) * 1000
        if usage and usage.requests:
            call = CallLog(
                agent=AGENT_NAME,
                prompt_version=prompt.version,
                model=runtime.settings.model.primary,
                request_id=rid,
                parent=None,
                call=1,
                phase="answer",
                input_tokens=tokens_in,
                output_tokens=tokens_out,
                cost_usd=cost,
                latency_ms=latency_ms,
                estimated=estimated,
                tool_calls=usage.tool_calls,
                error=error,
            )
            _safe_hook("call", runtime.hooks.call, call)
        line = RunLog(
            agent=AGENT_NAME,
            prompt_version=prompt.version,
            model=runtime.settings.model.primary,
            request_id=rid,
            parent=None,
            outcome=outcome,
            cache_hit=outcome == "cache_hit",
            fallback=outcome == "fallback",
            requests=usage.requests if usage else 0,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            cost_usd=cost,
            latency_ms=latency_ms,
            validation_failures=tuple(failures or ()),
            error=error,
        )
        _safe_hook("log", runtime.hooks.log, line)  # logging never costs the user an answer
        return cost

    # 1. input checks: the request model has checked the question; as_of needs the corpus
    try:
        as_of = check_as_of(body.as_of, corpus)
    except ValueError:
        raise ApiError(
            400, "invalid_input", "Invalid input: as_of: no CMS wording is in force for that month."
        ) from None

    with runtime.hooks.span(f"agent.{AGENT_NAME}", {"agent": AGENT_NAME, "request_id": rid}):
        # 2. the answer cache: free, so before the cap
        digest = CacheKey(
            agent=AGENT_NAME,
            prompt_version=prompt.version,
            model=runtime.settings.model.primary,
            question_type=None,
            input={"question": body.question, "as_of": as_of},
            evidence_manifest_sha="",  # Agent 2 reads only the corpus, not the month's evidence
            corpus_version=corpus.version,
            guardrails_sha=rules_digest(runtime.language, AGENT_NAME),
        ).digest()
        cached = await runtime.cache.get(digest)
        if cached is not None:
            try:
                hit = EvidenceSet.model_validate(cached)
            except ValidationError:
                hit = None
            if hit is not None:
                emit("cache_hit")
                return hit

        # 3. the daily cap
        day = runtime.today()
        try:
            await runtime.counter.reserve_run(day)
        except DailyCapReached as exc:
            emit("capped", error=str(exc))
            raise
        except CounterUnavailable as exc:
            # a run the shared counter can't count isn't made (the app's 503, as in run_agent)
            emit("error", error=f"CounterUnavailable: {exc}")
            raise

        # 4. the run; a model failure is the fallback answer, never an error
        usage = RunUsage()
        outcome: Literal["answered", "fallback", "error"] = "error"
        error: str | None = None
        failures: list[str] = []
        try:
            run = await arun_evidence_retriever(
                body.question,
                corpus,
                model,
                as_of=as_of,
                prompt=prompt,
                language=runtime.language,
                timeout_s=runtime.settings.tools.api_run_timeout_s,  # under Cloud Run's request timeout
            )
            usage, answer = run.usage, run.evidence
            failures = answer.validator_failures
            if answer.fallback:
                await runtime.counter.release_run(day)
                outcome = "fallback"
            else:
                await runtime.cache.put(digest, answer.model_dump(mode="json"))
                outcome = "answered"
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            cost = emit(outcome, usage=usage, failures=failures, error=error)
            if cost:
                await asyncio.shield(runtime.counter.add_cost(day, cost))
        return answer
