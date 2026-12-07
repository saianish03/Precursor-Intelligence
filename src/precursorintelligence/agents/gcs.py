"""The agents' bucket (docs/AGENTS_PLAN.md D1, D3): a small blob interface with generation numbers, the real one on
``google-cloud-storage``, and the two things kept there.

- ``GcsAnswerCache`` (D1): ``answers/<key>.json``, one validated answer per cache key.
- ``GcsDailyCounter`` (D3): ``counter/<YYYY-MM-DD>.json``, the runs and estimated cost of one UTC day, shared by
  every Cloud Run instance.

Every change to a day's counter reads the object with its **generation** (GCS's version number for it), changes
it, and writes it back only if the generation is still the one read (``if_generation_match``). When another
instance wrote in between, GCS refuses the write (412) and the counter reads again and retries, so no change is
lost. The first write of a day uses ``if_generation_match=0``: "only if the object doesn't exist yet", so two
instances creating it at midnight can't overwrite each other. Inside one instance an ``asyncio.Lock`` puts the
counter's changes in a line, so only the instances race.

Each write also carries a fresh op id, and the object keeps the last few. When GCS applies a write but its answer is
lost, the library's retry of it is refused (412) as if another instance had written; the counter then finds its own
op id in the object and stops, so a change is never applied twice.

Everything is bounded, so a throttled or slow GCS is a quick 503, not a stalled request. Each GCS call gets a short
retry budget (``GCS_RETRY_S``, ``GCS_CALL_TIMEOUT_S``) instead of the library's 120 s, and each counter change, the
wait for the lock included, gets ``COUNTER_DEADLINE_S``. When a change runs out of time or retries, or GCS can't be
reached, a run is refused (``CounterUnavailable``, the API's 503) rather than run uncounted. (A write that landed
just after its deadline counts a refused run: the cap bites early, never late.) Giving a run back and adding a
run's cost come after the model calls were made, so a failure there is logged and the run's answer still goes back.

GCS allows about one write a second to one object name. An Agent 1 run with k = 2 Agent 2 calls makes about 6 counter
writes (a reserve and a cost per run), so a burst is throttled (429) and its runs get the 503. If traffic grows, the
fix is fewer writes per run (the cost and a release in one write) or one counter object per instance, summed on
read.

The answer cache never fails a request: a read that fails is a miss, a write that fails is logged.

The bucket's 45-day lifecycle rule (L2) deletes old answers and counters. The blob calls are blocking, so they run in
a worker thread.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any, Protocol

from .counter import CounterUnavailable, DailyCapReached, DailyUsage

log = logging.getLogger(__name__)

ANSWERS_PREFIX = "answers/"
COUNTER_PREFIX = "counter/"
COUNTER_RETRIES = 8
"""How many times a counter change is tried before the run is refused. With 2 instances and one lock each, a write
loses only to the other instance's, so this is far more than needed."""
COUNTER_DEADLINE_S = 15.0
"""The most one counter change may take, the wait for the instance's lock included, before the run is refused (503):
well inside Cloud Run's 120 s request timeout."""
GCS_CALL_TIMEOUT_S = 5.0
"""The timeout of one HTTP attempt to GCS."""
GCS_RETRY_S = 10.0
"""How long the library may retry one GCS call (429, 5xx, a reset connection), instead of its default 120 s."""
RECENT_OPS = 16
"""How many of the latest op ids a counter object keeps, to recognize a write of ours that landed."""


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
            # the retry is safe for the counter's conditional writes: a write that landed and is retried is refused
            # (412), and GcsDailyCounter recognizes its own op id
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


def _decode(day: date, blob: Blob | None) -> tuple[DailyUsage, list[str]]:
    """The day's usage and its latest op ids."""
    if blob is None:
        return DailyUsage(day, 0, 0.0), []
    raw = json.loads(blob.data)
    ops = raw.get("ops", [])
    if not isinstance(ops, list):
        raise TypeError(f"ops is {type(ops).__name__}, not a list")
    return DailyUsage(day, int(raw["runs"]), float(raw["cost_usd"])), [str(o) for o in ops]


def _encode(u: DailyUsage, ops: list[str]) -> bytes:
    return json.dumps(
        {"day": u.day.isoformat(), "runs": u.runs, "cost_usd": u.cost_usd, "ops": ops},
        separators=(",", ":"),
    ).encode("utf-8")


class GcsDailyCounter:
    """``DailyCounter`` in the bucket: ``counter/<YYYY-MM-DD>.json``, changed only with a generation-match write."""

    def __init__(
        self,
        blobs: Blobs,
        *,
        run_cap: int,
        spend_stop_usd: float,
        retries: int = COUNTER_RETRIES,
        deadline_s: float = COUNTER_DEADLINE_S,
        backoff_s: float = 0.05,
        sleep: Callable[[float], Any] = asyncio.sleep,
    ) -> None:
        if retries < 1:
            raise ValueError(f"retries must be at least 1: {retries}")
        if deadline_s <= 0:
            raise ValueError(f"deadline_s must be positive: {deadline_s}")
        self._deadline_s = deadline_s
        self._blobs = blobs
        self._run_cap = run_cap
        self._spend_stop_usd = spend_stop_usd
        self._retries = retries
        self._backoff_s = backoff_s
        self._sleep = sleep
        self._lock = (
            asyncio.Lock()
        )  # one change at a time in this instance: only the instances race

    @staticmethod
    def name(day: date) -> str:
        return f"{COUNTER_PREFIX}{day.isoformat()}.json"

    async def _change(self, day: date, change: Callable[[DailyUsage], DailyUsage]) -> DailyUsage:
        """Read the day's counter, apply ``change`` (which may raise ``DailyCapReached``), and write it back only
        if nobody wrote in between; retried on a mismatch. ``CounterUnavailable`` when GCS can't be reached, or the
        retries or ``deadline_s`` (the wait for the lock included) run out."""
        try:
            async with asyncio.timeout(self._deadline_s):
                async with self._lock:
                    return await self._attempts(day, change)
        except TimeoutError as exc:
            raise CounterUnavailable(
                f"the daily counter didn't answer within {self._deadline_s:g} s"
            ) from exc

    async def _attempts(self, day: date, change: Callable[[DailyUsage], DailyUsage]) -> DailyUsage:
        name = self.name(day)
        refused: list[str] = []  # the op ids of our writes that came back refused
        for attempt in range(self._retries):
            op = uuid.uuid4().hex
            try:
                blob = await asyncio.to_thread(self._blobs.read, name)
                usage, ops = _decode(day, blob)
                if any(o in ops for o in refused):
                    # a write of ours landed and only its answer was lost (the retry was refused): it counted
                    return usage
                new = change(usage)
                await asyncio.to_thread(
                    self._blobs.write,
                    name,
                    _encode(new, [*ops, op][-RECENT_OPS:]),
                    # 0 for the day's first write: two instances creating it can't overwrite each other
                    if_generation_match=blob.generation if blob is not None else 0,
                )
                return new
            except GenerationMismatch:
                # another instance wrote first, or our own write landed: read again, after a short random wait
                refused.append(op)
                await self._sleep(self._backoff_s * (attempt + 1) * random.uniform(0.5, 1.5))
            except BlobUnavailable as exc:
                raise CounterUnavailable(f"the daily counter can't be reached: {exc}") from exc
            except (ValueError, KeyError, TypeError) as exc:
                raise CounterUnavailable(f"{name} can't be read: {exc}") from exc
        raise CounterUnavailable(
            f"the daily counter was changed by another instance {self._retries} times in a row"
        )

    async def reserve_run(self, day: date) -> DailyUsage:
        def reserve(u: DailyUsage) -> DailyUsage:
            if u.runs >= self._run_cap:
                raise DailyCapReached("runs", u)
            if u.cost_usd >= self._spend_stop_usd:
                raise DailyCapReached("spend", u)
            return DailyUsage(day, u.runs + 1, u.cost_usd)

        return await self._change(day, reserve)

    async def release_run(self, day: date) -> DailyUsage:
        try:
            return await self._change(
                day, lambda u: DailyUsage(day, max(u.runs - 1, 0), u.cost_usd)
            )
        except CounterUnavailable as exc:
            # after the run: the answer goes back; the day keeps one run too many
            log.error("a fallback's run couldn't be given back: %s", exc)
            return await self._last_known(day)

    async def add_cost(self, day: date, cost_usd: float) -> DailyUsage:
        if cost_usd < 0:
            raise ValueError(f"a cost can't be negative: {cost_usd}")
        try:
            return await self._change(day, lambda u: DailyUsage(day, u.runs, u.cost_usd + cost_usd))
        except CounterUnavailable as exc:
            # after the run: its model calls were made, so the answer goes back; the cost is only in the log line
            log.error("a run's cost of $%.6f couldn't be added to the counter: %s", cost_usd, exc)
            return await self._last_known(day)

    async def _last_known(self, day: date) -> DailyUsage:
        try:
            return await self.usage(day)
        except CounterUnavailable:
            return DailyUsage(day, 0, 0.0)

    async def usage(self, day: date) -> DailyUsage:
        try:
            blob = await asyncio.to_thread(self._blobs.read, self.name(day))
            return _decode(day, blob)[0]
        except (BlobUnavailable, ValueError, KeyError, TypeError) as exc:
            raise CounterUnavailable(f"the daily counter can't be read: {exc}") from exc
