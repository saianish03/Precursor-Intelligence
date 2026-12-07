"""The agents' bucket (docs/AGENTS_PLAN.md D1, D3): a small blob interface with generation numbers, the real one on
``google-cloud-storage``, and the two things kept there.

- ``GcsAnswerCache`` (D1): ``answers/<key>.json``, one validated answer per cache key.
- ``GcsDailyCounter`` (D3): the runs and estimated cost of one UTC day, shared by every Cloud Run instance. Each
  instance counts in its own object, ``counter/<YYYY-MM-DD>/<instance>.json``; the day's usage is the sum of them all.

GCS takes about one write a second to one object name. When every instance changed one shared object per day, a burst
of runs queued on it: 30 runs at once waited a median 12 s on the counter, and 1 to 4 of them were refused (the burst
test of 2026-12-07, at 2 and 6 instances). So each instance is the only writer of its own object, and writes it at
most once every ``COUNTER_WRITE_EVERY_S``: a change is applied in memory at once, and the changes that arrive while a
write waits go into the next one together. Every change still waits until a write that holds it has landed, so a
run is never made uncounted. Each write is the instance's whole count, not a step, so a write the library retries
after its answer was lost is harmless.

A run is reserved against the sum: this instance's count, the other instances' objects (read again when this
instance's copy is over ``COUNTER_OTHERS_MAX_AGE_S`` old) and ``counter/<YYYY-MM-DD>.json``, the one shared object the
counter wrote before, read only (a day that began on the old code). So the run cap and the spend stop can overshoot
by the runs other instances reserved within that age, as the spend stop already could by the runs in flight.

Everything is bounded, so a throttled or slow GCS is a quick 503, not a stalled request. Each GCS call gets a short
retry budget (``GCS_RETRY_S``, ``GCS_CALL_TIMEOUT_S``) instead of the library's 120 s, and each counter change, the
wait for the lock and the write included, gets ``COUNTER_DEADLINE_S``. When a change runs out of time or GCS can't
be reached, a run is refused (``CounterUnavailable``, the API's 503) rather than run uncounted. Giving a run back
and adding a run's cost come after the model calls were made, so a failure there is logged and the run's answer
still goes back; the change stays in this instance's count and the next write saves it.

The answer cache never fails a request: a read that fails is a miss, a write that fails is logged.

The bucket's 45-day lifecycle rule (L2) deletes old answers and counters. The blob calls are blocking, so they run in
a worker thread.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any, Protocol

from .counter import CounterUnavailable, DailyCapReached, DailyUsage

log = logging.getLogger(__name__)

ANSWERS_PREFIX = "answers/"
COUNTER_PREFIX = "counter/"
COUNTER_DEADLINE_S = 15.0
"""The most one counter change may take, the wait for the instance's lock and its write included, before the run is
refused (503): well inside Cloud Run's 120 s request timeout."""
COUNTER_WRITE_EVERY_S = 1.0
"""The least time between two writes of an instance's counter object: GCS takes about one write a second to one
object."""
COUNTER_OTHERS_MAX_AGE_S = 1.0
"""How old this instance's copy of the other instances' counts may be when it reserves a run."""
GCS_CALL_TIMEOUT_S = 5.0
"""The timeout of one HTTP attempt to GCS."""
GCS_RETRY_S = 10.0
"""How long the library may retry one GCS call (429, 5xx, a reset connection), instead of its default 120 s."""


class BlobUnavailable(RuntimeError):
    """The bucket couldn't be read or written (network, permissions, a GCS outage)."""


class GenerationMismatch(Exception):
    """A conditional write was refused: the object changed (or appeared) since it was read (GCS's 412)."""


@dataclass(frozen=True)
class Blob:
    data: bytes
    generation: int


class Blobs(Protocol):
    """The calls the agents make on their bucket. Blocking; ``generation`` 0 means "the object doesn't exist"."""

    def read(self, name: str) -> Blob | None:
        """The object and its generation, or None when it doesn't exist. ``BlobUnavailable`` on any other error."""
        ...

    def write(self, name: str, data: bytes, *, if_generation_match: int | None = None) -> int:
        """Write the object and return its new generation. With ``if_generation_match``, only when the object's
        generation is that one (0: only when it doesn't exist), else ``GenerationMismatch``."""
        ...

    def list(self, prefix: str) -> list[str]:
        """The names of the objects under ``prefix``. ``BlobUnavailable`` on any error."""
        ...


class GcsBlobs:
    """``Blobs`` on one bucket with ``google-cloud-storage``. The client is made on first use, with the service
    account's default credentials (``sa-api`` on Cloud Run)."""

    def __init__(
        self,
        bucket: str,
        *,
        client: Any = None,
        timeout_s: float = GCS_CALL_TIMEOUT_S,
        retry_s: float = GCS_RETRY_S,
    ) -> None:
        self._bucket_name = bucket
        self._client = client
        self._bucket: Any = None
        self._timeout_s = timeout_s
        self._retry_s = retry_s

    def _retry(self) -> Any:
        from google.cloud.storage.retry import DEFAULT_RETRY

        return DEFAULT_RETRY.with_timeout(self._retry_s)

    def _get_bucket(self) -> Any:
        if self._bucket is None:
            if self._client is None:
                from google.cloud import storage

                self._client = storage.Client()
            self._bucket = self._client.bucket(self._bucket_name)
        return self._bucket

    def read(self, name: str) -> Blob | None:
        from google.api_core import exceptions

        try:
            blob = self._get_bucket().blob(name)
            data = blob.download_as_bytes(timeout=self._timeout_s, retry=self._retry())
        except exceptions.NotFound:
            return None
        except Exception as exc:  # any GCS or transport error
            raise BlobUnavailable(f"gs://{self._bucket_name}/{name}: {exc}") from exc
        return Blob(data=data, generation=int(blob.generation))

    def write(self, name: str, data: bytes, *, if_generation_match: int | None = None) -> int:
        from google.api_core import exceptions

        try:
            blob = self._get_bucket().blob(name)
            # the retry is safe: the counter writes its instance's whole count, so a write that landed and is retried
            # writes the same thing again
            blob.upload_from_string(
                data,
                content_type="application/json",
                if_generation_match=if_generation_match,
                timeout=self._timeout_s,
                retry=self._retry(),
            )
        except exceptions.PreconditionFailed as exc:
            raise GenerationMismatch(name) from exc
        except Exception as exc:
            raise BlobUnavailable(f"gs://{self._bucket_name}/{name}: {exc}") from exc
        return int(blob.generation)

    def list(self, prefix: str) -> list[str]:
        """The names of the objects under ``prefix`` (the API's access requests, backend/app/routers/admin.py)."""
        try:
            blobs = self._get_bucket().list_blobs(
                prefix=prefix, timeout=self._timeout_s, retry=self._retry()
            )
            return [b.name for b in blobs]
        except Exception as exc:  # any GCS or transport error
            raise BlobUnavailable(f"gs://{self._bucket_name}/{prefix}: {exc}") from exc


# ----------------------------------------------------------------------------- D1: the answer cache


class GcsAnswerCache:
    """``AnswerCache`` in the bucket: ``answers/<key>.json``. Shared by every instance."""

    def __init__(self, blobs: Blobs) -> None:
        self._blobs = blobs

    async def get(self, key: str) -> dict[str, Any] | None:
        try:
            blob = await asyncio.to_thread(self._blobs.read, f"{ANSWERS_PREFIX}{key}.json")
        except BlobUnavailable as exc:
            log.warning("answer cache read failed, treated as a miss: %s", exc)
            return None
        if blob is None:
            return None
        try:
            answer = json.loads(blob.data)
        except ValueError:
            log.warning("answer cache entry %s isn't JSON, treated as a miss", key)
            return None
        return answer if isinstance(answer, dict) else None

    async def put(self, key: str, answer: dict[str, Any]) -> None:
        data = json.dumps(answer, separators=(",", ":")).encode("utf-8")
        try:
            # a plain write: an entry that no longer fits the output type is overwritten by the fresh answer
            await asyncio.to_thread(self._blobs.write, f"{ANSWERS_PREFIX}{key}.json", data)
        except BlobUnavailable as exc:
            log.warning("answer cache write failed, the answer isn't cached: %s", exc)


# ----------------------------------------------------------------------------- D3: the daily counter


def _decode(day: date, blob: Blob | None) -> DailyUsage:
    if blob is None:
        return DailyUsage(day, 0, 0.0)
    raw = json.loads(blob.data)
    return DailyUsage(day, int(raw["runs"]), float(raw["cost_usd"]))


def _encode(u: DailyUsage, instance: str) -> bytes:
    return json.dumps(
        {"day": u.day.isoformat(), "instance": instance, "runs": u.runs, "cost_usd": u.cost_usd},
        separators=(",", ":"),
    ).encode("utf-8")


def _plus(a: DailyUsage, b: DailyUsage) -> DailyUsage:
    return DailyUsage(a.day, a.runs + b.runs, a.cost_usd + b.cost_usd)


class GcsDailyCounter:
    """``DailyCounter`` in the bucket: this instance's own object per day, summed with every other instance's (the
    module docstring). ``instance`` names this one's object (a fresh random id per process by default)."""

    def __init__(
        self,
        blobs: Blobs,
        *,
        run_cap: int,
        spend_stop_usd: float,
        deadline_s: float = COUNTER_DEADLINE_S,
        write_every_s: float = COUNTER_WRITE_EVERY_S,
        others_max_age_s: float = COUNTER_OTHERS_MAX_AGE_S,
        instance: str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if deadline_s <= 0:
            raise ValueError(f"deadline_s must be positive: {deadline_s}")
        self._blobs = blobs
        self._run_cap = run_cap
        self._spend_stop_usd = spend_stop_usd
        self._deadline_s = deadline_s
        self._write_every_s = write_every_s
        self._others_max_age_s = others_max_age_s
        self._instance = instance or uuid.uuid4().hex[:12]
        self._clock = clock
        self._lock = asyncio.Lock()  # one change at a time in this instance
        self._mine: dict[
            date, DailyUsage
        ] = {}  # this instance's count, ahead of its object until the next write
        self._others: dict[date, tuple[float, DailyUsage]] = {}  # (read at, the other objects' sum)
        self._changes: dict[date, int] = {}  # changes applied so far, numbered
        self._saved: dict[date, int] = {}  # the last change a landed write held
        self._writing: dict[date, asyncio.Future[None]] = {}
        self._wrote_at: dict[date, float] = {}

    @staticmethod
    def name(day: date) -> str:
        """The one shared object the counter wrote before each instance had its own: read only."""
        return f"{COUNTER_PREFIX}{day.isoformat()}.json"

    def own_name(self, day: date) -> str:
        return f"{COUNTER_PREFIX}{day.isoformat()}/{self._instance}.json"

    async def _change(
        self, day: date, change: Callable[[DailyUsage], DailyUsage], *, check: bool
    ) -> DailyUsage:
        """Apply ``change`` to the day's total (it may raise ``DailyCapReached``) as a change to this instance's
        count, then wait until a write holds it. ``check``: read the other instances' counts first (a reserve);
        otherwise this instance's copy of them is enough. A reserve whose write fails is taken back out."""
        applied: tuple[int, float] | None = None
        try:
            async with asyncio.timeout(self._deadline_s):
                async with self._lock:
                    others = await self._others_of(day) if check else self._known_others(day)
                    mine = self._mine.get(day, DailyUsage(day, 0, 0.0))
                    before = _plus(others, mine)
                    after = change(before)
                    applied = (after.runs - before.runs, after.cost_usd - before.cost_usd)
                    self._mine[day] = DailyUsage(
                        day, max(mine.runs + applied[0], 0), mine.cost_usd + applied[1]
                    )
                    number = self._changes[day] = self._changes.get(day, 0) + 1
                await self._saved_through(day, number)
                return after
        except TimeoutError as exc:
            failure = CounterUnavailable(
                f"the daily counter didn't answer within {self._deadline_s:g} s"
            )
            failure.__cause__ = exc
        except CounterUnavailable as exc:
            failure = exc
        if check and applied is not None:
            # the reserve is refused, so it mustn't count: take it back; the next write saves that
            mine = self._mine[day]
            self._mine[day] = DailyUsage(
                day, max(mine.runs - applied[0], 0), mine.cost_usd - applied[1]
            )
        raise failure

    async def _saved_through(self, day: date, number: int) -> None:
        """Wait until a write that holds change ``number`` has landed, starting one when none is under way."""
        while self._saved.get(day, 0) < number:
            writing = self._writing.get(day)
            if writing is None or writing.done():
                writing = self._writing[day] = asyncio.ensure_future(self._write(day))
            # shielded: a caller that gives up (its deadline) doesn't cancel the write the others wait on
            await asyncio.shield(writing)

    async def _write(self, day: date) -> None:
        wait = self._wrote_at.get(day, -math.inf) + self._write_every_s - self._clock()
        if wait > 0:
            await asyncio.sleep(wait)  # the changes that arrive meanwhile join this write
        number, mine = self._changes[day], self._mine[day]
        try:
            await asyncio.to_thread(
                self._blobs.write, self.own_name(day), _encode(mine, self._instance)
            )
        except BlobUnavailable as exc:
            raise CounterUnavailable(f"the daily counter can't be reached: {exc}") from exc
        finally:
            self._wrote_at[day] = self._clock()
        self._saved[day] = max(self._saved.get(day, 0), number)

    def _known_others(self, day: date) -> DailyUsage:
        known = self._others.get(day)
        return known[1] if known else DailyUsage(day, 0, 0.0)

    async def _others_of(self, day: date) -> DailyUsage:
        """The other instances' counts and the old shared object, from this instance's copy when it's fresh."""
        known = self._others.get(day)
        if known is not None and self._clock() - known[0] < self._others_max_age_s:
            return known[1]
        total = await self._read_others(day)
        self._others[day] = (self._clock(), total)
        return total

    async def _read_others(self, day: date) -> DailyUsage:
        try:
            names = await asyncio.to_thread(self._blobs.list, f"{COUNTER_PREFIX}{day.isoformat()}/")
            others = [n for n in names if n != self.own_name(day)]
            blobs = await asyncio.gather(
                *(asyncio.to_thread(self._blobs.read, n) for n in [self.name(day), *others])
            )
            total = DailyUsage(day, 0, 0.0)
            for blob in blobs:
                total = _plus(total, _decode(day, blob))
            return total
        except BlobUnavailable as exc:
            raise CounterUnavailable(f"the daily counter can't be reached: {exc}") from exc
        except (ValueError, KeyError, TypeError) as exc:
            raise CounterUnavailable(f"a counter object for {day} can't be read: {exc}") from exc

    async def reserve_run(self, day: date) -> DailyUsage:
        def reserve(u: DailyUsage) -> DailyUsage:
            if u.runs >= self._run_cap:
                raise DailyCapReached("runs", u)
            if u.cost_usd >= self._spend_stop_usd:
                raise DailyCapReached("spend", u)
            return DailyUsage(day, u.runs + 1, u.cost_usd)

        return await self._change(day, reserve, check=True)

    async def release_run(self, day: date) -> DailyUsage:
        try:
            return await self._change(
                day, lambda u: DailyUsage(day, max(u.runs - 1, 0), u.cost_usd), check=False
            )
        except CounterUnavailable as exc:
            # after the run: the answer goes back; this instance's count has the change, and the next write saves it
            log.error("a fallback's run couldn't be given back: %s", exc)
            return self._last_known(day)

    async def add_cost(self, day: date, cost_usd: float) -> DailyUsage:
        if cost_usd < 0:
            raise ValueError(f"a cost can't be negative: {cost_usd}")
        try:
            return await self._change(
                day, lambda u: DailyUsage(day, u.runs, u.cost_usd + cost_usd), check=False
            )
        except CounterUnavailable as exc:
            # after the run: its model calls were made, so the answer goes back; the next write saves the cost
            log.error("a run's cost of $%.6f couldn't be added to the counter: %s", cost_usd, exc)
            return self._last_known(day)

    def _last_known(self, day: date) -> DailyUsage:
        return _plus(self._known_others(day), self._mine.get(day, DailyUsage(day, 0, 0.0)))

    async def usage(self, day: date) -> DailyUsage:
        """The day's total, read fresh: every other instance's object and this instance's count."""
        return _plus(await self._read_others(day), self._mine.get(day, DailyUsage(day, 0, 0.0)))
