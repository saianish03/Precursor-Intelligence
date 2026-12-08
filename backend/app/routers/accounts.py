"""The signed-in user's watchlist and the signed-out access request (docs/adr/0001-ui-hosting-and-auth.md decision 2):
small JSON objects in the agents bucket (``cache.bucket`` in configs/agents_runtime.yaml), beside the answer cache.

- ``GET`` and ``PUT /api/v1/watchlist``: the user's watched CCNs, newest first, at most ``WATCHLIST_MAX``. One object per
  user, ``watchlists/<sha256 of the email>.json``, so no email is in a name. ``PUT`` replaces the whole list.
- ``POST /api/v1/access-requests``: open, like ``/public/summary``. A work email and a company, one object each under
  ``access_requests/``; the answer only says it was received. At most ``ACCESS_REQUESTS_PER_IP`` an hour from one
  address and ``ACCESS_REQUESTS_PER_HOUR`` in all, per instance. Each one logs an ``access_request_received`` line
  (no email), which an alert fires on (infra/terraform/envs/prod/observability.tf); docs/runbooks/agents.md says how
  to read them.

The bucket deletes every object ``KEEP_DAYS`` days after it was written. A save rewrites the watchlist, which starts
its days again: the app saves the same list once a day when the user visits, so it lasts ``KEEP_DAYS`` days after
their last visit. The answer says when it would expire (``expires_at``).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import threading
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, FastAPI, Request
from pydantic import BaseModel

from precursorintelligence.agents.gcs import Blob, BlobUnavailable, GcsBlobs
from precursorintelligence.agents.settings import load_agents_settings

from ..auth import User, require_user
from ..errors import ApiError
from ..request_id import request_id_of
from ..schemas.accounts import (
    KEEP_DAYS,
    AccessRequest,
    AccessRequestReceived,
    Watchlist,
    WatchlistUpdate,
)
from ..welcome import site_of

ACCESS_REQUESTS_PER_HOUR = 30
ACCESS_REQUESTS_PER_IP = 3  # an hour, from one client address
HOUR = timedelta(hours=1)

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

    def list(self, prefix: str) -> list[str]:
        with self._lock:
            return sorted(n for n in self._objects if n.startswith(prefix))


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
    # when each access request of the last hour came in: all of them, and by client address
    app.state.access_requests = deque()
    app.state.access_by_ip = {}


def blobs_of(app: FastAPI) -> Any:
    """The agents bucket's client, built on first use (the watchlists, the access requests and the sessions)."""
    if app.state.account_blobs is None:
        app.state.account_blobs = app.state.account_blobs_factory()
    return app.state.account_blobs


def _blobs(request: Request) -> Any:
    return blobs_of(request.app)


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


def _answer(ccns: list[str], saved_at: datetime | None) -> Watchlist:
    expires_at = None if saved_at is None else saved_at + timedelta(days=KEEP_DAYS)
    return Watchlist(ccns=ccns, saved_at=saved_at, expires_at=expires_at)


@watchlist_router.get(
    "/watchlist", summary="The signed-in user's watchlist, and when it would expire"
)
async def get_watchlist(
    request: Request, user: Annotated[User, Depends(require_user)]
) -> Watchlist:
    blob = await _call("Your watchlist", _blobs(request).read, _name(user))
    if blob is None:  # never saved, or deleted by the bucket after KEEP_DAYS
        return _answer([], None)
    try:
        stored = json.loads(blob.data)
        return _answer(list(stored["ccns"]), datetime.fromisoformat(stored["saved_at"]))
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
    return _answer(ccns, saved_at)


# ----------------------------------------------------------------------------- access requests

access_router = APIRouter(tags=["public"])


class AccessRequestLine(BaseModel):
    """The JSON line each access request writes on stdout (Cloud Logging's jsonPayload): what the access-request alert
    in infra/terraform/envs/prod/observability.tf counts (tests/agents/test_observability_tf.py keeps the two equal).
    The stored object's name, never the email."""

    severity: Literal["NOTICE"] = "NOTICE"
    message: str
    event: Literal["access_request_received"] = "access_request_received"
    object: str
    request_id: str


def _forget_old(times: deque[datetime], now: datetime) -> None:
    while times and now - times[0] >= HOUR:
        times.popleft()


@access_router.post(
    "/access-requests",
    status_code=202,
    summary="Ask the Precursor team for access, no sign-in",
)
async def request_access(request: Request, body: AccessRequest) -> AccessRequestReceived:
    now: datetime = request.app.state.account_now()
    recent: deque[datetime] = request.app.state.access_requests
    by_ip: dict[str, deque[datetime]] = request.app.state.access_by_ip
    _forget_old(recent, now)
    for address in list(by_ip):
        _forget_old(by_ip[address], now)
        if not by_ip[address]:
            del by_ip[address]
    # the address uvicorn reports: with FORWARDED_ALLOW_IPS=* the first X-Forwarded-For entry, which a client can set,
    # so the per-address limit only stops a careless script; the instance's limit stays the backstop
    ip = request.client.host if request.client else "unknown"
    for times, limit in (
        (by_ip.get(ip, deque()), ACCESS_REQUESTS_PER_IP),
        (recent, ACCESS_REQUESTS_PER_HOUR),
    ):
        if len(times) >= limit:
            raise ApiError(
                429,
                "too_many_requests",
                "Too many access requests right now. Try again later.",
                retry_after_s=max(1, int((times[0] + HOUR - now).total_seconds()) + 1),
            )
    recent.append(now)
    by_ip.setdefault(ip, deque()).append(now)
    # the address they asked from, so the approval email's link works where they are (welcome.site_of)
    data = json.dumps(
        {
            "email": body.email,
            "company": body.company,
            "received_at": now.isoformat(),
            "site": site_of(request),
        }
    ).encode()
    name = f"access_requests/{now:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}.json"
    await _call("Access requests", _blobs(request).write, name, data, if_generation_match=0)
    line = AccessRequestLine(
        message=f"access request received: {name}", object=name, request_id=request_id_of(request)
    )
    sys.stdout.write(line.model_dump_json() + "\n")
    sys.stdout.flush()
    return AccessRequestReceived()
