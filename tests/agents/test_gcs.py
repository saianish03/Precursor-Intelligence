"""The GCS answer cache (D1) and daily counter (D3), on a fake bucket: no network, no Google credentials.

The fake keeps GCS's generation rules: every write gives the object a new generation, and a write with
``if_generation_match`` succeeds only when the object's generation is that one (0: when it doesn't exist).
"""

from __future__ import annotations

import asyncio
import json
import threading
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


def counter_of(blobs: FakeBlobs, name: str = NAME) -> dict[str, Any]:
    """The day's object without its op ids."""
    raw = json.loads(blobs.objects[name].data)
    assert isinstance(raw.pop("ops"), list)
    return raw


async def no_sleep(seconds: float) -> None:
    return None


def counter(
    blobs: FakeBlobs, *, run_cap: int = 10, spend: float = 2.0, **kw: Any
) -> GcsDailyCounter:
    return GcsDailyCounter(blobs, run_cap=run_cap, spend_stop_usd=spend, sleep=no_sleep, **kw)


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


def test_runs_and_cost_are_counted_in_the_days_object():
    blobs = FakeBlobs()
    c = counter(blobs)
    asyncio.run(c.reserve_run(DAY))
    asyncio.run(c.reserve_run(DAY))
    asyncio.run(c.add_cost(DAY, 0.012))
    asyncio.run(c.release_run(DAY))  # a fallback gives its run back
    assert counter_of(blobs) == {"day": "2026-12-01", "runs": 1, "cost_usd": 0.012}
    u = asyncio.run(c.usage(DAY))
    assert (u.runs, u.cost_usd) == (1, 0.012)
    with pytest.raises(ValueError, match="negative"):
        asyncio.run(c.add_cost(DAY, -1.0))


def test_the_cap_and_the_spend_stop_refuse_a_run_and_count_nothing():
    blobs = FakeBlobs()
    c = counter(blobs, run_cap=2, spend=0.05)
    asyncio.run(c.reserve_run(DAY))
    asyncio.run(c.reserve_run(DAY))
    with pytest.raises(DailyCapReached) as exc:
        asyncio.run(c.reserve_run(DAY))
    assert exc.value.reason == "runs" and counter_of(blobs)["runs"] == 2

    other = date(2026, 12, 2)
    asyncio.run(c.add_cost(other, 0.05))
    with pytest.raises(DailyCapReached) as exc:
        asyncio.run(c.reserve_run(other))
    assert exc.value.reason == "spend" and counter_of(blobs, "counter/2026-12-02.json")["runs"] == 0


def test_the_days_first_write_only_creates_the_object():
    blobs = FakeBlobs()
    asyncio.run(counter(blobs).reserve_run(DAY))
    assert blobs.writes == [(NAME, 0)]  # if_generation_match=0: only if it doesn't exist yet
    asyncio.run(counter(blobs).reserve_run(DAY))
    assert blobs.writes[-1] == (NAME, blobs.objects[NAME].generation - 1)


def test_two_instances_creating_the_days_object_at_midnight_dont_overwrite_each_other():
    blobs = FakeBlobs()
    a, b = counter(blobs), counter(blobs)
    # b creates the object between a's read (nothing there) and a's write (generation 0)
    blobs.before_write = lambda: asyncio.run(b.reserve_run(DAY))
    asyncio.run(a.reserve_run(DAY))
    assert blobs.mismatches == 1  # a's create was refused, then retried on b's object
    assert counter_of(blobs)["runs"] == 2


def test_a_write_that_loses_the_race_reads_again_and_nothing_is_lost():
    blobs = FakeBlobs()
    a, b = counter(blobs), counter(blobs)
    asyncio.run(a.reserve_run(DAY))
    blobs.before_write = lambda: asyncio.run(b.add_cost(DAY, 0.01))
    asyncio.run(a.reserve_run(DAY))
    assert blobs.mismatches == 1
    assert counter_of(blobs) == {"day": "2026-12-01", "runs": 2, "cost_usd": 0.01}


def test_two_instances_racing_count_every_run_and_stop_exactly_at_the_cap():
    blobs = FakeBlobs(read_delay_s=0.002)
    instances = [
        GcsDailyCounter(blobs, run_cap=30, spend_stop_usd=2.0, retries=50, backoff_s=0.001)
        for _ in range(2)
    ]

    def both() -> list[bool]:
        # each instance on its own event loop thread, as two Cloud Run instances would be
        results: list[list[bool]] = [[], []]

        def run(i: int) -> None:
            async def mine() -> list[bool]:
                async def one() -> bool:
                    try:
                        await instances[i].reserve_run(DAY)
                    except DailyCapReached:
                        return False
                    return True

                return await asyncio.gather(*(one() for _ in range(25)))

            results[i] = asyncio.run(mine())

        threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return results[0] + results[1]

    ok = both()
    assert sum(ok) == 30 and ok.count(False) == 20
    assert counter_of(blobs)["runs"] == 30
    assert blobs.mismatches > 0  # they did race


def test_inside_one_instance_changes_wait_in_line_so_only_instances_race():
    blobs = FakeBlobs(read_delay_s=0.002)
    c = counter(blobs, run_cap=100)

    async def many() -> None:
        await asyncio.gather(*(c.reserve_run(DAY) for _ in range(20)))

    asyncio.run(many())
    assert counter_of(blobs)["runs"] == 20 and blobs.mismatches == 0


def test_when_the_retries_run_out_the_run_is_refused_not_run_uncounted():
    blobs = FakeBlobs()
    other = counter(blobs, run_cap=100)
    c = counter(blobs, retries=3)

    def always_first() -> None:
        asyncio.run(other.add_cost(DAY, 0.001))
        blobs.before_write = always_first  # and again, every time

    blobs.before_write = always_first
    with pytest.raises(CounterUnavailable, match="3 times in a row"):
        asyncio.run(c.reserve_run(DAY))
    blobs.before_write = None
    assert counter_of(blobs)["runs"] == 0  # c's run was never counted, so it isn't made


def test_a_counter_that_cant_be_reached_refuses_the_run_but_never_a_finished_one(caplog):
    blobs = FakeBlobs()
    c = counter(blobs)
    asyncio.run(c.reserve_run(DAY))
    blobs.down = True
    with pytest.raises(CounterUnavailable, match="can't be reached"):
        asyncio.run(c.reserve_run(DAY))
    # after a run: logged, and the run's answer still goes back
    asyncio.run(c.add_cost(DAY, 0.02))
    asyncio.run(c.release_run(DAY))
    assert "couldn't be added" in caplog.text and "couldn't be given back" in caplog.text


@pytest.mark.parametrize(
    ("call", "expected_runs"),
    [("reserve_run", 2), ("release_run", 0), ("add_cost", 1)],
)
def test_a_write_that_landed_but_lost_its_answer_is_applied_once(call, expected_runs):
    # review 2: the library retries a write whose answer was lost; the retry is refused (412), and the counter must
    # see its own op id instead of applying the change again
    blobs = FakeBlobs()
    c = counter(blobs)
    asyncio.run(c.reserve_run(DAY))
    blobs.lose_answers = 1
    args = (DAY, 0.01) if call == "add_cost" else (DAY,)
    asyncio.run(getattr(c, call)(*args))
    assert counter_of(blobs)["runs"] == expected_runs
    assert counter_of(blobs)["cost_usd"] == (0.01 if call == "add_cost" else 0.0)
    assert blobs.mismatches == 0  # the fake's own refusals; the lost answer isn't one


def test_our_landed_write_is_recognized_even_after_another_instance_wrote_on_top():
    blobs = FakeBlobs()
    b = counter(blobs)

    async def b_writes_while_a_backs_off(seconds: float) -> None:
        await b.reserve_run(DAY)  # on top of a's landed write, before a reads again

    a = GcsDailyCounter(blobs, run_cap=10, spend_stop_usd=2.0, sleep=b_writes_while_a_backs_off)
    blobs.lose_answers = 1
    asyncio.run(a.reserve_run(DAY))
    assert counter_of(blobs)["runs"] == 2  # a's and b's, a's not twice


def test_a_stalled_bucket_is_a_quick_503_for_every_waiting_run():
    # review 1: a throttled or slow GCS must not hold the lock while others wait: each change has one deadline
    blobs = FakeBlobs(read_delay_s=1.0)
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
    blobs.objects[NAME] = Blob(data=b"{}", generation=7)
    with pytest.raises(CounterUnavailable, match="can't be read"):
        asyncio.run(counter(blobs).reserve_run(DAY))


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
