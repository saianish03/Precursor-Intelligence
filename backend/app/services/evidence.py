"""Agent 2 for the API (docs/AGENTS_PLAN.md K4): the corpus it reads, and the search through ``llm.run_llm``.

``search_evidence`` checks ``as_of`` against the corpus (a 400 before any model call), then runs Agent 2
(``agents/evidence_retriever.py``) through ``run_llm`` like every LLM endpoint: the answer cache (D1), the daily cap
and spend stop (D3: a 429, or a 503 when the shared counter can't count the run), the fallback (B9), the
``llm_call`` and ``agent_run`` log lines (C2) and the trace span all come from ``run_agent``. The corpus is the run's
tools, and its version joins the cache key. Why a model answer was rejected stays in the ``agent_run`` log line,
not the response.

A corpus that can't be read (none published yet, ``CorpusError``, or the object store failing) is a 503
``evidence_unavailable``, with the reason in the log, never in the response.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path

from fastapi import FastAPI, Request

from precursorintelligence.agents.corpus import DEFAULT_PREFIX, Corpus, CorpusError, load_corpus
from precursorintelligence.agents.evidence_retriever import (
    AGENT_NAME,
    check_as_of,
    corpus_data_version,
    evidence_retriever,
)
from precursorintelligence.agents.runner import Runtime

from ..errors import ApiError
from ..llm import run_llm
from ..schemas.evidence import EvidenceSearchRequest, EvidenceSearchResponse

log = logging.getLogger(__name__)

CorpusFactory = Callable[[], Corpus]

RETRIEVER = evidence_retriever()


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


class CorpusHolder:
    """Loads the corpus once, on the first search, for the whole app (like the runtime: the app starts, and
    ``/api/v1/health`` answers, without the object store). It is kept for the instance's life; a rebuilt corpus is
    picked up by the next instance. A corpus that can't be read is a 503 ``evidence_unavailable``, with the reason in
    the log; it isn't kept, so the next search tries again."""

    def __init__(self, factory: CorpusFactory) -> None:
        self._factory = factory
        self._corpus: Corpus | None = None
        self._lock = asyncio.Lock()

    async def get(self) -> Corpus:
        if self._corpus is None:
            async with self._lock:
                if self._corpus is None:
                    try:
                        self._corpus = await asyncio.to_thread(self._factory)
                    except (CorpusError, OSError):
                        log.exception("Agent 2's corpus couldn't be loaded")
                        raise ApiError(
                            503,
                            "evidence_unavailable",
                            "Evidence search isn't available: the CMS requirements corpus can't be read. "
                            "Try again later.",
                        ) from None
        return self._corpus


def install_corpus(app: FastAPI, factory: CorpusFactory) -> None:
    app.state.corpus = CorpusHolder(factory)


async def search_evidence(request: Request, body: EvidenceSearchRequest) -> EvidenceSearchResponse:
    """Answer one search for this request; see the module docstring."""
    corpus = await request.app.state.corpus.get()
    try:
        as_of = check_as_of(body.as_of, corpus)
    except ValueError:
        raise ApiError(
            400, "invalid_input", "Invalid input: as_of: no CMS wording is in force for that month."
        ) from None
    outcome = await run_llm(
        request,
        RETRIEVER,
        {"question": body.question, "as_of": as_of},
        data=corpus_data_version(corpus),
        tools=corpus,
    )
    runtime: Runtime = await request.app.state.runtime.get()
    return EvidenceSearchResponse(
        **outcome.output.model_dump(),
        corpus_version=corpus.version,
        prompt_version=runtime.prompt(AGENT_NAME).version,
    )
