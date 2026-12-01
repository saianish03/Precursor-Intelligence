"""D2: the month's evidence is opened once per instance and kept; only ``_current.json`` is re-read, now and then."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from evidence_fakes import PREFIX, V, write_evidence

from precursorintelligence.agents.evidence_holder import EvidenceHolder
from precursorintelligence.agents.tools.source import EvidenceError


class CountingStore:
    """The store, counting every read."""

    def __init__(self, inner: Any) -> None:
        self.inner, self.reads, self.fail = inner, [], False

    def exists(self, key: str) -> bool:
        if self.fail:
            raise OSError("the store is unreachable")
        return self.inner.exists(key)

    def open_read(self, key: str) -> Any:
        self.reads.append(key)
        return self.inner.open_read(key)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def holder(store: CountingStore, clock: list[float]) -> EvidenceHolder:
    return EvidenceHolder(store, PREFIX, timeout_s=5, recheck_s=300, clock=lambda: clock[0])


def test_a_second_request_reads_nothing_from_the_store(store):
    write_evidence(store)
    counting, now = CountingStore(store), [0.0]
    h = holder(counting, now)
    first = asyncio.run(h.get())
    opened = len(counting.reads)
    assert opened > 2  # the pointer, the manifest and the tables
    now[0] = 299.0
    second = asyncio.run(h.get())
    assert second is first and len(counting.reads) == opened
    assert first.data.v == V
    score = asyncio.run(first.tools.get_facility_score("015009"))
    assert score is not None and score.p == 0.42 and len(counting.reads) == opened


def test_after_the_recheck_period_only_the_pointer_is_read(store):
    write_evidence(store)
    counting, now = CountingStore(store), [0.0]
    h = holder(counting, now)
    first = asyncio.run(h.get())
    opened = len(counting.reads)
    now[0] = 301.0
    assert asyncio.run(h.get()) is first
    assert counting.reads[opened:] == [f"{PREFIX}_current.json"]


def test_a_new_build_is_opened_and_served_with_its_own_data_version(store):
    write_evidence(store)
    counting, now = CountingStore(store), [0.0]
    h = holder(counting, now)
    first = asyncio.run(h.get())
    write_evidence(store, v="2026-11", build="ba9876543210")
    now[0] = 301.0
    newer = asyncio.run(h.get())
    assert newer is not first
    assert newer.data.v == "2026-11"
    assert newer.data.evidence_manifest_sha != first.data.evidence_manifest_sha


def test_a_failed_recheck_keeps_serving_the_open_month_and_waits_a_period(store, caplog):
    write_evidence(store)
    counting, now = CountingStore(store), [0.0]
    h = holder(counting, now)
    first = asyncio.run(h.get())
    counting.fail = True
    now[0] = 301.0
    assert asyncio.run(h.get()) is first
    assert "still serving 2026-10" in caplog.text
    reads = len(counting.reads)
    now[0] = 302.0
    assert asyncio.run(h.get()) is first and len(counting.reads) == reads  # not on every request


def test_the_first_open_fails_loudly(store):
    with pytest.raises(EvidenceError, match="_current.json is missing"):
        asyncio.run(holder(CountingStore(store), [0.0]).get())
