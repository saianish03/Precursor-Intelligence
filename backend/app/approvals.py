"""The emails the team approved from the access requests (``routers/admin.py``): who may sign in besides the allowlist.

The allowlist secret (``PI_API_EMAIL_ALLOWLIST``) is the team: they may sign in and approve others. An approved email
may sign in but not approve. Approvals are one object in the agents bucket, ``access/approved.json``, so a new one
works at once, with no new secret version and no new revision:

    {"emails": {"<email>": {"approved_at": "...", "approved_by": "...", "request": "<request id>"}}, "saved_at": "..."}

Each instance keeps the set ``CACHE_FOR`` long, so an approval made on one instance reaches the others within that
time (at once on the instance that made it). The bucket deletes every object 45 days after it was written, so a read
of a list saved more than ``REFRESH_AFTER`` ago saves it again, which starts its days again. That read happens only
when an approved user signs in or the team opens the page: with neither for 45 days the bucket deletes the list and
every approval goes (approved users get 403 until they ask and are approved again; docs/runbooks/agents.md section 8). A write is
conditional on the generation it read, so two approvals at once both land.
"""

from __future__ import annotations

import contextlib
import json
import threading
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

from precursorintelligence.agents.gcs import BlobUnavailable, GenerationMismatch

APPROVED = "access/approved.json"
CACHE_FOR = timedelta(seconds=60)
REFRESH_AFTER = timedelta(days=7)
WRITE_ATTEMPTS = 5


class ApprovedEmails:
    """The approved emails, lower-case. ``blobs`` builds the bucket client (``accounts.blobs_of``), ``now`` the
    app's clock. Calls block: run them in a worker thread."""

    def __init__(self, blobs: Callable[[], Any], now: Callable[[], datetime]) -> None:
        self._blobs = blobs
        self._now = now
        self._lock = threading.Lock()
        self._cached: frozenset[str] | None = None
        self._read_at: datetime | None = None

    def _load(self) -> tuple[dict[str, Any], int]:
        """The stored list and its generation (0 when there is none). ``BlobUnavailable`` passes up."""
        blob = self._blobs().read(APPROVED)
        if blob is None:
            return {"emails": {}, "saved_at": None}, 0
        stored = json.loads(blob.data)
        return stored, blob.generation

    def _save(self, stored: dict[str, Any], generation: int) -> None:
        stored["saved_at"] = self._now().isoformat()
        data = json.dumps(stored, sort_keys=True).encode()
        self._blobs().write(APPROVED, data, if_generation_match=generation)

    def _remember(self, stored: dict[str, Any]) -> frozenset[str]:
        emails = frozenset(stored["emails"])
        with self._lock:
            self._cached, self._read_at = emails, self._now()
        return emails

    def emails(self) -> frozenset[str]:
        """The approved emails, from this instance's copy if it is under ``CACHE_FOR`` old."""
        now = self._now()
        with self._lock:
            fresh = self._read_at is not None and now - self._read_at < CACHE_FOR
            if self._cached is not None and fresh:
                return self._cached
        stored, generation = self._load()
        saved_at = stored.get("saved_at")
        if stored["emails"] and saved_at and now - datetime.fromisoformat(saved_at) > REFRESH_AFTER:
            # starts the bucket's 45 days again. A mismatch means another instance saved it first; an outage here
            # mustn't sign anyone out, since the read worked: the next read past CACHE_FOR tries again
            with contextlib.suppress(GenerationMismatch, BlobUnavailable):
                self._save(stored, generation)
        return self._remember(stored)

    def contains(self, email: str) -> bool:
        return email.lower() in self.emails()

    def approve(self, email: str, *, by: str, request: str) -> tuple[datetime, bool]:
        """Add ``email``: when it was approved (the first time, if it already was), and whether this call added it.
        The write is conditional, so of two approvals racing on different instances exactly one adds it."""
        email = email.lower()
        for _ in range(WRITE_ATTEMPTS):
            stored, generation = self._load()
            if email in stored["emails"]:
                self._remember(stored)
                return datetime.fromisoformat(stored["emails"][email]["approved_at"]), False
            approved_at = self._now()
            stored["emails"][email] = {
                "approved_at": approved_at.isoformat(),
                "approved_by": by,
                "request": request,
            }
            try:
                self._save(stored, generation)
            except GenerationMismatch:
                continue  # another approval landed between the read and the write: read again
            self._remember(stored)
            return approved_at, True
        raise GenerationMismatch(APPROVED)
