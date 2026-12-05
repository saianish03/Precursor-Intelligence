"""The signed-in user's watchlist and the signed-out access request (docs/adr/0001-ui-hosting-and-auth.md decision 2):
small JSON objects in the agents bucket (``cache.bucket`` in configs/agents_runtime.yaml), beside the answer cache.

- ``GET`` and ``PUT /api/v1/watchlist``: the user's watched CCNs, newest first, at most ``WATCHLIST_MAX``. One object per
  user, ``watchlists/<sha256 of the email>.json``, so no email is in a name. ``PUT`` replaces the whole list.
- ``POST /api/v1/access-requests``: open, like ``/public/summary``. A work email and a company, one object each under
  ``access_requests/``; the answer only says it was received. At most ``ACCESS_REQUESTS_PER_HOUR`` per instance.

The bucket deletes every object ``KEEP_DAYS`` days after it was written. A save rewrites the watchlist, which starts
its days again, so the answer says when it expires (``expires_at``) and, from ``RESAVE_DAYS`` days before
(``resave_from``), that it should be saved again (``resave_due``): saving the same list keeps it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any
from uuid import uuid4

from fastapi import APIRouter, Depends, FastAPI, Request

from precursorintelligence.agents.gcs import Blob, BlobUnavailable, GcsBlobs
from precursorintelligence.agents.settings import load_agents_settings

from ..auth import User, require_user
from ..errors import ApiError
from ..schemas.accounts import (
    KEEP_DAYS,
    RESAVE_DAYS,
    AccessRequest,
    AccessRequestReceived,
    Watchlist,
    WatchlistUpdate,
)

ACCESS_REQUESTS_PER_HOUR = 30

BlobsFactory = Callable[[], Any]
"""Builds the bucket client (a ``gcs.Blobs``) on first use."""


class MemoryBlobs:
    """``gcs.Blobs`` in a dict, for the memory backend (tests and local runs): nothing outlives the process."""

    def __init__(self) -> None:
        self._objects: dict[str, bytes] = {}
        self._lock = threading.Lock()

    def read(self, name: str) -> Blob | None:
        with self._lock:
            data = self._objects.get(name)
        return None if data is None else Blob(data=data, generation=1)

    def write(self, name: str, data: bytes, *, if_generation_match: int | None = None) -> int:
        with self._lock:
            self._objects[name] = data
        return 1


def default_blobs() -> Any:
    """The agents bucket when the cache is on GCS (Cloud Run), else a ``MemoryBlobs``."""
    cache = load_agents_settings().cache
    return GcsBlobs(cache.bucket) if cache.backend == "gcs" else MemoryBlobs()


def install_accounts(
    app: FastAPI, factory: BlobsFactory | None = None, now: Callable[[], datetime] | None = None
) -> None:
    app.state.account_blobs_factory = factory or default_blobs
    app.state.account_blobs = None
    app.state.account_now = now or (lambda: datetime.now(UTC))
    app.state.access_requests = (
        deque()
    )  # when each recent access request came in, for the hourly limit


def _blobs(request: Request) -> Any:
    if request.app.state.account_blobs is None:
        request.app.state.account_blobs = request.app.state.account_blobs_factory()
    return request.app.state.account_blobs


async def _call(what: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return await asyncio.to_thread(fn, *args, **kwargs)
    except BlobUnavailable:
        raise ApiError(
            503, "storage_unavailable", f"{what} can't be reached right now. Try again shortly."
        ) from None


# ----------------------------------------------------------------------------- the watchlist

watchlist_router = APIRouter(tags=["watchlist"])


def _name(user: User) -> str:
    return f"watchlists/{hashlib.sha256(user.email.encode()).hexdigest()}.json"


def _answer(ccns: list[str], saved_at: datetime | None, now: datetime) -> Watchlist:
    if saved_at is None:
        return Watchlist(
            ccns=ccns, saved_at=None, expires_at=None, resave_from=None, resave_due=False
        )
    expires_at = saved_at + timedelta(days=KEEP_DAYS)
    resave_from = expires_at - timedelta(days=RESAVE_DAYS)
    return Watchlist(
        ccns=ccns,
        saved_at=saved_at,
        expires_at=expires_at,
        resave_from=resave_from,
        resave_due=now >= resave_from,
    )


@watchlist_router.get(
    "/watchlist", summary="The signed-in user's watchlist, and when it needs saving again"
)
async def get_watchlist(
    request: Request, user: Annotated[User, Depends(require_user)]
) -> Watchlist:
    blob = await _call("Your watchlist", _blobs(request).read, _name(user))
    now = request.app.state.account_now()
    if blob is None:  # never saved, or deleted by the bucket after KEEP_DAYS
        return _answer([], None, now)
    try:
        stored = json.loads(blob.data)
        return _answer(list(stored["ccns"]), datetime.fromisoformat(stored["saved_at"]), now)
    except (ValueError, KeyError, TypeError):
        raise ApiError(
            503, "storage_unavailable", "Your watchlist can't be read right now."
        ) from None


@watchlist_router.put("/watchlist", summary="Save the signed-in user's watchlist (the whole list)")
async def put_watchlist(
    request: Request, body: WatchlistUpdate, user: Annotated[User, Depends(require_user)]
) -> Watchlist:
    ccns = list(dict.fromkeys(c.upper() for c in body.ccns))  # newest first; a repeat counts once
    saved_at = request.app.state.account_now()
    data = json.dumps({"ccns": ccns, "saved_at": saved_at.isoformat()}).encode()
    await _call("Your watchlist", _blobs(request).write, _name(user), data)
    return _answer(ccns, saved_at, saved_at)


# ----------------------------------------------------------------------------- access requests

access_router = APIRouter(tags=["public"])


@access_router.post(
    "/access-requests",
    status_code=202,
    summary="Ask the Precursor team for access, no sign-in",
)
async def request_access(request: Request, body: AccessRequest) -> AccessRequestReceived:
    now: datetime = request.app.state.account_now()
    recent: deque[datetime] = request.app.state.access_requests
    while recent and now - recent[0] >= timedelta(hours=1):
        recent.popleft()
    if len(recent) >= ACCESS_REQUESTS_PER_HOUR:
        wait = recent[0] + timedelta(hours=1) - now
        raise ApiError(
            429,
            "too_many_requests",
            "Too many access requests right now. Try again later.",
            retry_after_s=max(1, int(wait.total_seconds()) + 1),
        )
    recent.append(now)
    data = json.dumps(
        {"email": body.email, "company": body.company, "received_at": now.isoformat()}
    ).encode()
    name = f"access_requests/{now:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}.json"
    await _call("Access requests", _blobs(request).write, name, data, if_generation_match=0)
    return AccessRequestReceived()
