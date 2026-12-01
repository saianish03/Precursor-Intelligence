"""D2: the month's evidence, kept in memory once per instance (docs/AGENTS_PLAN.md D2).

``ParquetEvidenceSource.open`` reads every table of the month into memory, and the tools never touch the store again.
``EvidenceHolder`` keeps that opened source for the life of the instance, so a request reads nothing from GCS: the
parquet files don't change within a month (a new month or a rebuild is a new folder and a new ``_current.json``).

At most every ``recheck_s`` seconds, the next request re-reads only ``_current.json`` (a few hundred bytes). When it
names another build, the new month is opened and served; until it opens, requests keep the old one. A failed
re-read or a bad new build is logged, and the month already open keeps being served: it is still valid evidence,
and the answer's ``data_as_of`` says which month it is.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

from precursorintelligence.common.io.object_store import ObjectStore

from .runner import DataVersion
from .tools.evidence import EvidenceTools
from .tools.source import EvidenceSource, ParquetEvidenceSource, read_pointer

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Evidence:
    """One opened month: the tools over it, the ``DataVersion`` a run (and its cache key) uses, and the source itself
    (for the API's data endpoints, K6)."""

    tools: EvidenceTools
    data: DataVersion
    source: EvidenceSource


class EvidenceHolder:
    """The month in ``<prefix>_current.json``, opened on first use and kept."""

    def __init__(
        self,
        store: ObjectStore,
        prefix: str,
        *,
        timeout_s: float,
        recheck_s: float,
        clock: Callable[[], float] = time.monotonic,
        opener: Callable[[ObjectStore, str], EvidenceSource] = ParquetEvidenceSource.open,
    ) -> None:
        if recheck_s <= 0:
            raise ValueError(f"recheck_s must be positive: {recheck_s}")
        self._store = store
        self._prefix = prefix
        self._timeout_s = timeout_s
        self._recheck_s = recheck_s
        self._clock = clock
        self._opener = opener
        self._current: Evidence | None = None
        self._checked_at = 0.0
        self._lock = asyncio.Lock()

    def _open(self) -> Evidence:
        source = self._opener(self._store, self._prefix)
        data = DataVersion(
            v=source.pointer.v, evidence_manifest_sha=source.pointer.evidence_manifest_sha256
        )
        return Evidence(
            tools=EvidenceTools(source, timeout_s=self._timeout_s), data=data, source=source
        )

    async def get(self) -> Evidence:
        """The open month: opened on the first call (an error here is raised), re-checked every ``recheck_s``."""
        current = self._current
        if current is not None and self._clock() - self._checked_at < self._recheck_s:
            return current
        async with self._lock:
            if self._current is None:
                self._current = await asyncio.to_thread(self._open)
                self._checked_at = self._clock()
                return self._current
            if self._clock() - self._checked_at >= self._recheck_s:
                self._checked_at = self._clock()  # one re-check per period, even if it fails
                try:
                    pointer = await asyncio.to_thread(read_pointer, self._store, self._prefix)
                    if pointer.evidence_manifest_sha256 != self._current.data.evidence_manifest_sha:
                        self._current = await asyncio.to_thread(self._open)
                        log.info("now serving evidence %s", self._current.data.v)
                except Exception as exc:  # the store, or a bad new build
                    log.error(
                        "the evidence pointer couldn't be re-checked; still serving %s: %s",
                        self._current.data.v,
                        exc,
                    )
            return self._current
