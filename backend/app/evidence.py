"""The month's evidence for the API (docs/AGENTS_PLAN.md D2, K6): one ``EvidenceHolder`` per instance.

The holder is built on the first request that needs it, not at startup, so the app starts (and ``/api/v1/health``
answers) without Google credentials. It then keeps the opened month in memory and re-reads only ``_current.json``
every ``tools.evidence_recheck_s`` (D2). When the evidence can't be opened (no credentials, no pointer, a bad build),
the endpoint answers **503** ``evidence_unavailable`` and the reason goes to the log, never to the user.

The evidence is read from the object store of ``configs/<PI_API_ENV>.yaml`` (``ApiSettings.env``), the same one
Agent 2's corpus (K4) comes from: the data bucket in prod (``sa-api`` may read only its ``agents/`` objects, L1),
``./data`` in dev. Only that file's ``object_store`` block is read, so prod's ``PI_DATABASE_URL`` needn't be set.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path

from fastapi import FastAPI, Request

from precursorintelligence.agents.evidence_holder import Evidence, EvidenceHolder
from precursorintelligence.agents.settings import load_agents_settings
from precursorintelligence.common.config import load_agents_config, load_object_store_cfg
from precursorintelligence.common.io.object_store import (
    FsspecObjectStore,
    LocalObjectStore,
    ObjectStore,
)

from .errors import ApiError

log = logging.getLogger(__name__)

EvidenceFactory = Callable[[], EvidenceHolder]


def object_store(env: str, *, env_path: str | Path | None = None) -> ObjectStore:
    """The object store of ``configs/<env>.yaml`` (or ``env_path``), built as ``common/io/registry.py`` builds it
    (gcsfs with the service's own identity in prod: no keys). Agent 2's corpus (K4) is read from it too."""
    cfg = load_object_store_cfg(env, env_path=env_path)
    if cfg.kind == "local":
        return LocalObjectStore(cfg.root, immutable=cfg.immutable or "chmod")
    return FsspecObjectStore(cfg.root, immutable=cfg.immutable, storage_options=cfg.storage_options)


def evidence_factory(env: str) -> EvidenceFactory:
    """The production holder over ``env``'s object store: the prefix from ``configs/agents.yaml``, the tool timeout
    and the re-check period from ``configs/agents_runtime.yaml``."""

    def build() -> EvidenceHolder:
        tools = load_agents_settings().tools
        return EvidenceHolder(
            object_store(env),
            load_agents_config().evidence.prefix,
            timeout_s=tools.timeout_s,
            recheck_s=tools.evidence_recheck_s,
        )

    return build


class EvidenceAccess:
    """Builds the holder once, on first use, for the whole app."""

    def __init__(self, factory: EvidenceFactory) -> None:
        self._factory = factory
        self._holder: EvidenceHolder | None = None
        self._lock = asyncio.Lock()

    async def get(self) -> Evidence:
        try:
            if self._holder is None:
                async with self._lock:
                    if self._holder is None:
                        self._holder = await asyncio.to_thread(self._factory)
            return await self._holder.get()
        except Exception:
            log.exception("the evidence couldn't be opened")
            raise ApiError(
                503,
                "evidence_unavailable",
                "This month's data can't be read right now. Try again in a few minutes.",
            ) from None


def install_evidence(app: FastAPI, factory: EvidenceFactory) -> None:
    app.state.evidence = EvidenceAccess(factory)


async def evidence_of(request: Request) -> Evidence:
    """The open month, for a data endpoint: ``evidence = await evidence_of(request)``."""
    access: EvidenceAccess = request.app.state.evidence
    return await access.get()
