"""The GCS answer cache (D1) and daily counter (D3), on a fake bucket: no network, no Google credentials.

The fake keeps GCS's generation rules: every write gives the object a new generation, and a write with
``if_generation_match`` succeeds only when the object's generation is that one (0: when it doesn't exist).
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import date
from typing import Any

import pytest
from google.api_core import exceptions

from precursorintelligence.agents.counter import CounterUnavailable, DailyCapReached
from precursorintelligence.agents.gcs import (
    Blob,
    BlobUnavailable,
    GcsAnswerCache,
    GcsBlobs,
    GcsDailyCounter,
    GenerationMismatch,
)
from precursorintelligence.agents.testing import FakeBlobs

DAY = date(2026, 12, 1)
NAME = "counter/2026-12-01.json"


def counter_of(blobs: FakeBlobs, name: str) -> dict[str, Any]:
    return dict(json.loads(blobs.objects[name].data))


def counter(
    blobs: FakeBlobs, *, run_cap: int = 10, spend: float = 2.0, **kw: Any
) -> GcsDailyCounter:
    # others_max_age_s=0: every reserve reads the other instances again, so a test sees them at once
    kw = {"write_every_s": 0.0, "others_max_age_s": 0.0, **kw}
    return GcsDailyCounter(blobs, run_cap=run_cap, spend_stop_usd=spend, **kw)


# ----------------------------------------------------------------------------- D1: the answer cache


def test_an_answer_is_stored_under_its_key_and_read_back():
    blobs = FakeBlobs()
    cache = GcsAnswerCache(blobs)
    assert asyncio.run(cache.get("abc")) is None
    asyncio.run(cache.put("abc", {"summary": "ok", "evidence_ids": ["score:015009:2026-10"]}))
    assert "answers/abc.json" in blobs.objects
    assert asyncio.run(cache.get("abc")) == {
        "summary": "ok",
        "evidence_ids": ["score:015009:2026-10"],
    }
    asyncio.run(
        cache.put("abc", {"summary": "newer"})
    )  # an entry that no longer fits is overwritten
    assert asyncio.run(cache.get("abc")) == {"summary": "newer"}


def test_the_answer_cache_never_fails_a_request(caplog):
    blobs = FakeBlobs()
    cache = GcsAnswerCache(blobs)
    blobs.objects["answers/bad.json"] = Blob(data=b"not json", generation=1)
    assert asyncio.run(cache.get("bad")) is None
    blobs.down = True
    assert asyncio.run(cache.get("abc")) is None  # a miss
    asyncio.run(cache.put("abc", {"summary": "ok"}))  # logged, not raised
    assert "treated as a miss" in caplog.text and "isn't cached" in caplog.text


# ----------------------------------------------------------------------------- D3: the daily counter


def test_runs_and_cost_are_counted_in_the_instances_own_object():
    blobs = FakeBlobs()
    c = counter(blobs, instance="a")
    asyncio.run(c.reserve_run(DAY))
    asyncio.run(c.reserve_run(DAY))
    asyncio.run(c.add_cost(DAY, 0.012))
    asyncio.run(c.release_run(DAY))  # a fallback gives its run back
    assert counter_of(blobs, "counter/2026-12-01/a.json") == {
        "day": "2026-12-01",
        "instance": "a",
        "runs": 1,
        "cost_usd": 0.012,
    }
    assert NAME not in blobs.objects  # the old shared object is only read
    u = asyncio.run(c.usage(DAY))
    assert (u.runs, u.cost_usd) == (1, 0.012)
    with pytest.raises(ValueError, match="negative"):
        asyncio.run(c.add_cost(DAY, -1.0))


def test_the_cap_and_the_spend_stop_refuse_a_run_and_count_nothing():
    blobs = FakeBlobs()
    c = counter(blobs, run_cap=2, spend=0.05, instance="a")
    asyncio.run(c.reserve_run(DAY))
    asyncio.run(c.reserve_run(DAY))
    with pytest.raises(DailyCapReached) as exc:
        asyncio.run(c.reserve_run(DAY))
    assert (
        exc.value.reason == "runs" and counter_of(blobs, "counter/2026-12-01/a.json")["runs"] == 2
    )

    other = date(2026, 12, 2)
    asyncio.run(c.add_cost(other, 0.05))
    with pytest.raises(DailyCapReached) as exc:
        asyncio.run(c.reserve_run(other))
    assert (
        exc.value.reason == "spend" and counter_of(blobs, "counter/2026-12-02/a.json")["runs"] == 0
    )


def test_the_day_is_the_sum_of_every_instance_and_the_old_shared_object():
    blobs = FakeBlobs()
    blobs.objects[NAME] = Blob(
        data=b'{"day":"2026-12-01","runs":3,"cost_usd":0.03,"ops":[]}', generation=1
    )
    a, b = counter(blobs, run_cap=6, instance="a"), counter(blobs, run_cap=6, instance="b")
    asyncio.run(a.reserve_run(DAY))
    asyncio.run(b.reserve_run(DAY))
    asyncio.run(b.add_cost(DAY, 0.01))
    u = asyncio.run(a.usage(DAY))
    assert (u.runs, round(u.cost_usd, 6)) == (5, 0.04)
    asyncio.run(a.reserve_run(DAY))  # the 6th of the day
    for c in (a, b):  # each sees the others' runs: the cap is the day's, not an instance's
        with pytest.raises(DailyCapReached):
            asyncio.run(c.reserve_run(DAY))
    assert counter_of(blobs, "counter/2026-12-01/a.json")["runs"] == 2
    assert counter_of(blobs, "counter/2026-12-01/b.json")["runs"] == 1


def test_a_burst_in_one_instance_is_a_few_writes_and_every_run_counts():
    # the burst test of 2026-12-07: 30 runs at once on one shared object waited a median 12 s, and some were refused
    blobs = FakeBlobs()
    c = counter(blobs, run_cap=100, instance="a", write_every_s=0.05)

    async def burst() -> float:
        started = time.perf_counter()
        await asyncio.gather(*(c.reserve_run(DAY) for _ in range(30)))
        return time.perf_counter() - started

    took = asyncio.run(burst())
    assert counter_of(blobs, "counter/2026-12-01/a.json")["runs"] == 30
    assert (
        len(blobs.writes) <= 3
    )  # the runs that arrive while a write waits go into the next one together
    assert took < 1.0


def test_two_instances_bursting_at_once_lose_no_run():
    blobs = FakeBlobs()
    a = counter(blobs, run_cap=100, instance="a", write_every_s=0.05)
    b = counter(blobs, run_cap=100, instance="b", write_every_s=0.05)

    async def burst() -> None:
        await asyncio.gather(*(c.reserve_run(DAY) for c in (a, b) for _ in range(15)))

    asyncio.run(burst())
    assert counter_of(blobs, "counter/2026-12-01/a.json")["runs"] == 15
    assert counter_of(blobs, "counter/2026-12-01/b.json")["runs"] == 15
    assert asyncio.run(a.usage(DAY)).runs == 30


def test_instances_write_at_most_once_per_interval():
    blobs = FakeBlobs()
    c = counter(blobs, instance="a", write_every_s=0.2)

    async def three_apart() -> list[float]:
        times = []
        for _ in range(3):
            await c.reserve_run(DAY)
            times.append(time.perf_counter())
        return times

    t = asyncio.run(three_apart())
    assert len(blobs.writes) == 3
    assert t[1] - t[0] >= 0.18 and t[2] - t[1] >= 0.18


def test_a_counter_that_cant_be_reached_refuses_the_run_but_never_a_finished_one(caplog):
    blobs = FakeBlobs()
    c = counter(blobs, instance="a")
    asyncio.run(c.reserve_run(DAY))
    blobs.down = True
    with pytest.raises(CounterUnavailable, match="can't be reached"):
        asyncio.run(c.reserve_run(DAY))
    # after a run: logged, and the run's answer still goes back
    asyncio.run(c.add_cost(DAY, 0.02))
    asyncio.run(c.release_run(DAY))
    assert "couldn't be added" in caplog.text and "couldn't be given back" in caplog.text
    # back up: the refused reserve isn't counted, and the cost and the release kept in memory are saved
    blobs.down = False
    asyncio.run(c.reserve_run(DAY))
    assert counter_of(blobs, "counter/2026-12-01/a.json") == {
        "day": "2026-12-01",
        "instance": "a",
        "runs": 1,
        "cost_usd": 0.02,
    }


def test_a_failed_write_refuses_every_reserve_it_held_and_counts_none():
    blobs = FakeBlobs()
    # the others' counts stay fresh for the whole test, so only the write can fail
    c = counter(blobs, instance="a", write_every_s=0.05, others_max_age_s=60.0)

    async def burst() -> list[Any]:
        await c.reserve_run(DAY)  # the day's first write lands; the next one waits for the interval
        blobs.down = True  # GCS goes down while the burst's write waits
        return await asyncio.gather(*(c.reserve_run(DAY) for _ in range(5)), return_exceptions=True)

    results = asyncio.run(burst())
    assert all(isinstance(r, CounterUnavailable) for r in results)
    blobs.down = False
    assert asyncio.run(c.usage(DAY)).runs == 1
    asyncio.run(c.add_cost(DAY, 0.0))  # the next write
    assert counter_of(blobs, "counter/2026-12-01/a.json")["runs"] == 1


def test_a_stalled_bucket_is_a_quick_503_for_every_waiting_run():
    # review 1: a throttled or slow GCS must not hold the lock while others wait: each change has one deadline
    blobs = FakeBlobs(read_delay_s=1.0)
    blobs.objects[NAME] = Blob(
        data=b'{"runs":0,"cost_usd":0}', generation=1
    )  # so a reserve reads (slowly)
    c = counter(blobs, deadline_s=0.2)

    async def two() -> tuple[float, list[Any]]:
        started = time.perf_counter()
        results = await asyncio.gather(
            c.reserve_run(DAY), c.reserve_run(DAY), return_exceptions=True
        )
        return time.perf_counter() - started, results

    took, results = asyncio.run(two())
    assert took < 0.6  # both answered at the deadline; neither waited out the other's stalled read
    assert all(isinstance(r, CounterUnavailable) for r in results)
    assert "didn't answer within 0.2 s" in str(results[0])


def test_an_unreadable_counter_object_refuses_the_run():
    blobs = FakeBlobs()
    blobs.objects["counter/2026-12-01/b.json"] = Blob(data=b"{}", generation=7)
    with pytest.raises(CounterUnavailable, match="can't be read"):
        asyncio.run(counter(blobs, instance="a").reserve_run(DAY))


# ----------------------------------------------------------------------------- GcsBlobs on google-cloud-storage


class FakeGoogleBlob:
    def __init__(self, bucket: FakeGoogleBucket, name: str) -> None:
        self.bucket, self.name, self.generation = bucket, name, None

    def download_as_bytes(self, *, timeout: Any, retry: Any) -> bytes:
        self.bucket.calls.append((timeout, retry))
        if self.bucket.error:
            raise self.bucket.error
        if self.name not in self.bucket.objects:
            raise exceptions.NotFound("no such object")
        data, self.generation = self.bucket.objects[self.name]
        return data

    def upload_from_string(
        self, data: bytes, *, content_type: str, if_generation_match: Any, timeout: Any, retry: Any
    ) -> None:
        self.bucket.calls.append((timeout, retry))
        if self.bucket.error:
            raise self.bucket.error
        current = self.bucket.objects.get(self.name)
        if if_generation_match is not None and if_generation_match != (
            current[1] if current else 0
        ):
            raise exceptions.PreconditionFailed("conditionNotMet")
        self.generation = (current[1] if current else 0) + 1
        self.bucket.objects[self.name] = (data, self.generation)
        self.bucket.uploads.append((content_type, if_generation_match))


class FakeGoogleBucket:
    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, int]] = {}
        self.uploads: list[tuple[str, Any]] = []
        self.calls: list[tuple[Any, Any]] = []  # (timeout, retry) of each call
        self.error: Exception | None = None

    def blob(self, name: str) -> FakeGoogleBlob:
        return FakeGoogleBlob(self, name)


class FakeGoogleClient:
    def __init__(self) -> None:
        self.buckets: dict[str, FakeGoogleBucket] = {}

    def bucket(self, name: str) -> FakeGoogleBucket:
        return self.buckets.setdefault(name, FakeGoogleBucket())


def test_gcs_blobs_maps_googles_answers_to_ours():
    client = FakeGoogleClient()
    blobs = GcsBlobs("precursor-intel-mlops-agents-cache", client=client)
    assert blobs.read(NAME) is None  # NotFound
    assert blobs.write(NAME, b"{}", if_generation_match=0) == 1
    assert blobs.read(NAME) == Blob(data=b"{}", generation=1)
    with pytest.raises(GenerationMismatch):  # 412
        blobs.write(NAME, b"{}", if_generation_match=0)
    assert blobs.write(NAME, b"[]", if_generation_match=1) == 2
    assert client.buckets["precursor-intel-mlops-agents-cache"].uploads[0] == (
        "application/json",
        0,
    )
    # review 1: every call has a short budget, not the library's 120 s default
    calls = client.buckets["precursor-intel-mlops-agents-cache"].calls
    assert calls and all(t == 5.0 and r.timeout == 10.0 for t, r in calls)
    client.buckets["precursor-intel-mlops-agents-cache"].error = exceptions.ServiceUnavailable(
        "down"
    )
    for call in (lambda: blobs.read(NAME), lambda: blobs.write(NAME, b"{}")):
        with pytest.raises(BlobUnavailable, match="gs://precursor-intel-mlops-agents-cache/"):
            call()
