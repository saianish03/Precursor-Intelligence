"""Server-side sessions for the browser (docs/adr/0001-ui-hosting-and-auth.md, decision 3 as amended 2026-12-05).

The app trades a Google ID token for a session once (``POST /api/v1/session``). From then on the browser holds only
an opaque, random session ID in an HttpOnly cookie that page scripts can't read, and the session lasts
``SESSION_TTL`` (a working day), not the ID token's hour.

- **The cookie:** ``__Host-pi_session``. The prefix makes the browser insist on ``Secure``, ``Path=/`` and no
  ``Domain``, so the cookie can't be set or read by another host. ``HttpOnly`` and ``SameSite=Lax``: a cross-site
  request carries it only on a top-level GET navigation. No ``Max-Age``: the browser forgets it when it closes
  (amendment of 2026-12-08; the app also asks for sign-in again in a tab it wasn't signed in to), and the session
  itself still ends after ``SESSION_TTL``.
- **The store:** each session is ``sessions/<sha256 of the ID>.json`` in the agents bucket, beside the answer cache
  and the watchlists. The bucket holds only the hash, so a read of it reveals no usable cookie. Sign-out overwrites
  the object with a revoked marker; the bucket's 45-day lifecycle deletes old ones. A session is a plain object, so
  ending one (or all of a user's) is a write, and the allowlist is checked on every request, so removing an email
  ends that person's access at once.
- **The cache:** each instance keeps a session it has read for ``CACHE_S`` seconds, so a page's burst of requests
  reads the bucket once. A sign-out on another instance therefore takes at most ``CACHE_S`` to reach this one.
- **Cross-site requests:** a request that changes state with the cookie (anything but GET, HEAD or OPTIONS) must
  come from the app's own origin (``same_origin``): defence in depth on top of ``SameSite=Lax``.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

from fastapi import Request

SESSION_COOKIE = "__Host-pi_session"
SESSION_TTL = timedelta(hours=12)
CACHE_S = 30.0
CACHE_MAX = 10_000  # sessions an instance remembers before it starts again
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_ID_MAX = 128  # a session ID is 43 characters; anything far longer isn't one


@dataclass(frozen=True)
class Session:
    email: str
    expires_at: datetime


class SessionStore:
    """Sessions in a bucket (``blobs()`` returns a ``gcs.Blobs``). The calls block: callers run them in a worker
    thread (a plain ``def`` endpoint or dependency). Bucket errors propagate as ``gcs.BlobUnavailable``."""

    def __init__(
        self,
        blobs: Callable[[], Any],
        now: Callable[[], datetime],
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._blobs = blobs
        self._now = now
        self._clock = clock
        self._cache: dict[str, tuple[float, Session]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def name(session_id: str) -> str:
        return f"sessions/{hashlib.sha256(session_id.encode()).hexdigest()}.json"

    def create(self, email: str) -> tuple[str, Session]:
        """A new session for ``email``: its ID (for the cookie only) and its record."""
        session_id = secrets.token_urlsafe(32)
        now = self._now()
        session = Session(email=email, expires_at=now + SESSION_TTL)
        data = {
            "email": email,
            "created_at": now.isoformat(),
            "expires_at": session.expires_at.isoformat(),
        }
        self._blobs().write(self.name(session_id), json.dumps(data).encode(), if_generation_match=0)
        self._remember(session_id, session)
        return session_id, session

    def get(self, session_id: str) -> Session | None:
        """The live session, or None: never created, revoked, expired, or not an ID at all."""
        if not session_id or len(session_id) > _ID_MAX:
            return None
        key = self.name(session_id)
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None and cached[0] > self._clock():
            session: Session | None = cached[1]
        else:
            session = self._read(key)
            if session is None:
                with self._lock:
                    self._cache.pop(key, None)
            else:
                self._remember(session_id, session)
        if session is None or session.expires_at <= self._now():
            return None
        return session

    def revoke(self, session_id: str) -> None:
        """Ends the session: its object becomes a revoked marker, and this instance forgets it at once."""
        if not session_id or len(session_id) > _ID_MAX:
            return
        self.revoke_named(self.name(session_id))

    def revoke_named(self, key: str) -> None:
        """Ends the session stored under ``key`` (``name``), as ``revoke``: for ending a user's other sessions,
        whose IDs the app never keeps."""
        with self._lock:
            self._cache.pop(key, None)
        marker = {"revoked": True, "revoked_at": self._now().isoformat()}
        self._blobs().write(key, json.dumps(marker).encode())

    def _read(self, key: str) -> Session | None:
        blob = self._blobs().read(key)
        if blob is None:
            return None
        try:
            stored = json.loads(blob.data)
            if stored.get("revoked"):
                return None
            return Session(
                email=str(stored["email"]), expires_at=datetime.fromisoformat(stored["expires_at"])
            )
        except (ValueError, KeyError, TypeError, AttributeError):
            return None  # not a session we wrote: treat it as no session

    def _remember(self, session_id: str, session: Session) -> None:
        with self._lock:
            if len(self._cache) >= CACHE_MAX:
                self._cache.clear()
            self._cache[self.name(session_id)] = (self._clock() + CACHE_S, session)


def same_origin(request: Request) -> bool:
    """Whether the request came from a page on the app's own origin. Browsers send ``Sec-Fetch-Site`` (and an
    ``Origin`` on every non-GET fetch); a request with neither isn't from the app."""
    site = request.headers.get("sec-fetch-site")
    if site is not None:
        return site in ("same-origin", "none")
    origin = request.headers.get("origin")
    if origin:
        return urlsplit(origin).netloc == request.headers.get("host")
    return False
