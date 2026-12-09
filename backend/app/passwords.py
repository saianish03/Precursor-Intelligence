"""Email + password accounts (docs/adr/0001-ui-hosting-and-auth.md, amendment of 2026-12-08), beside Google sign-in.

Who may have one is unchanged: an email on the allowlist or approved by the team (``auth.allowed_user``, checked on
every request). A password only proves who is signing in.

- **Where:** one object per account, ``accounts/<sha256 of the email>.json``, in the accounts bucket
  (``PI_API_ACCOUNTS_BUCKET``), which never deletes objects on its own:

      {"email", "password": {"salt", "hash", "n", "r", "p"} | null, "failures", "locked_until",
       "link": <sha256 of the newest link's secret> | null, "link_purpose", "link_expires_at", "link_sent_at",
       "links_day", "links_today", "sessions": [the session objects its password sign-ins made, newest last]}

- **The hash:** scrypt (``hashlib``), N=2^15, r=8, p=3: one of OWASP's settings, 32 MiB a hash. The parameters are
  stored with each hash, so they can change without breaking old ones.
- **Links:** setting a password (on approval, ``SET_LINK_TTL``) or resetting one (``RESET_LINK_TTL``) needs a link
  emailed to the address. The token is ``<account key>.<secret>``; the account keeps only the secret's hash. A new link
  replaces the old one, and using one is a write conditional on the account's generation that clears it, so a link
  works once even when two tabs use it at once. At most one link per ``RESEND_AFTER`` and ``LINKS_PER_DAY`` a day, so
  "Forgot password?" can't flood a mailbox or the project's inbox, or keep killing someone's link.
- **Lockout:** ``MAX_FAILURES`` wrong passwords in a row lock the account for ``LOCK_FOR``. Each attempt is counted
  before its password is checked, so a burst of parallel guesses still gets only ``MAX_FAILURES``. Locked and wrong
  answer alike (``check``), so the lock doesn't show an account exists in the answer; one bucket write still makes a
  real account's answer slightly slower. Anyone who knows an email can lock it
  for 15 minutes; "Forgot password?" unlocks it.
- **A new password ends the account's other sessions:** the sessions its password sign-ins made are revoked (not
  Google sign-in's: a password reset says nothing about the Google account).

Calls block (bucket reads and writes, scrypt): run them in a worker thread. Bucket errors pass up as
``gcs.BlobUnavailable``.
"""

from __future__ import annotations

import base64
import contextlib
import contextvars
import hashlib
import hmac
import json
import os
import re
import secrets
import string
import threading
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta
from typing import Any, Literal

from precursorintelligence.agents.gcs import GenerationMismatch

PASSWORD_MIN = 8
PASSWORD_MAX = 128
MAX_FAILURES = 5
LOCK_FOR = timedelta(minutes=15)
SET_LINK_TTL = timedelta(hours=24)
RESET_LINK_TTL = timedelta(hours=1)
RESEND_AFTER = timedelta(
    minutes=15
)  # a second "Forgot password?" within this sends no second email
LINKS_PER_DAY = 5
SESSIONS_MAX = 20
WRITE_ATTEMPTS = 5
SCRYPT = {"n": 2**15, "r": 8, "p": 3}
_MAXMEM = 64 * 1024 * 1024
# 32 MiB a hash: about 40 worker threads hashing at once would need more than the instance's 1 GiB
HASHES_AT_ONCE = 4
HASH_WAIT_S = 5.0
_hashing = threading.BoundedSemaphore(HASHES_AT_ONCE)
_slot_held: contextvars.ContextVar[bool] = contextvars.ContextVar("slot_held", default=False)
# hashed against when there's no password to check, so every answer takes as long
_DUMMY = {"salt": "AAAAAAAAAAAAAAAAAAAAAA==", "hash": "", **SCRYPT}
_KEY = re.compile(r"[0-9a-f]{64}")

Purpose = Literal["set", "reset"]
Check = Literal["ok", "wrong"]


def rule_problem(password: str, email: str) -> str | None:
    """Why ``password`` can't be used, or None: 8 to 128 characters, 3 of lower case, upper case, digits and
    symbols, and not the email or the name before its @."""
    if not PASSWORD_MIN <= len(password) <= PASSWORD_MAX:
        return f"Use {PASSWORD_MIN} to {PASSWORD_MAX} characters."
    kinds = [
        any(c.islower() for c in password),
        any(c.isupper() for c in password),
        any(c in string.digits for c in password),
        any(not c.isalnum() for c in password),
    ]
    if sum(kinds) < 3:
        return "Use at least 3 of: lower-case letters, capital letters, digits and symbols."
    email = email.strip().lower()
    name = email.partition("@")[0]
    if password.strip().lower() == email or (len(name) >= 3 and name in password.lower()):
        return "Your password can't be or contain your email."
    return None


class Busy(Exception):
    """Every hashing slot stayed taken for ``HASH_WAIT_S``: a burst of sign-ins, answered 503 rather than queued."""


@contextlib.contextmanager
def _hash_slot() -> Iterator[None]:
    """One of the ``HASHES_AT_ONCE`` slots, or ``Busy`` after ``HASH_WAIT_S``. Held across a sign-in's whole check,
    so a busy answer comes before the attempt is counted (a busy answer to the right password must not lock it)."""
    if _slot_held.get():
        yield  # this call already holds one: a second would wait on itself
        return
    if not _hashing.acquire(timeout=HASH_WAIT_S):
        raise Busy
    token = _slot_held.set(True)
    try:
        yield
    finally:
        _slot_held.reset(token)
        _hashing.release()


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    with _hash_slot():
        return hashlib.scrypt(password.encode(), salt=salt, n=n, r=r, p=p, dklen=32, maxmem=_MAXMEM)


def hash_password(password: str) -> dict[str, Any]:
    salt = os.urandom(16)
    digest = _scrypt(password, salt, **SCRYPT)
    return {"salt": _b64(salt), "hash": _b64(digest), **SCRYPT}


def matches(password: str, stored: dict[str, Any]) -> bool:
    salt = base64.b64decode(stored["salt"])
    digest = _scrypt(password, salt, int(stored["n"]), int(stored["r"]), int(stored["p"]))
    return hmac.compare_digest(digest, base64.b64decode(stored["hash"]))


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


class Accounts:
    """The accounts in a bucket. ``blobs()`` returns a ``gcs.Blobs``; ``now`` is the app's clock."""

    def __init__(self, blobs: Callable[[], Any], now: Callable[[], datetime]) -> None:
        self._blobs = blobs
        self._now = now

    @staticmethod
    def key(email: str) -> str:
        return _sha(email.lower())

    @staticmethod
    def name(key: str) -> str:
        return f"accounts/{key}.json"

    def _load(self, key: str) -> tuple[dict[str, Any] | None, int]:
        blob = self._blobs().read(self.name(key))
        return (None, 0) if blob is None else (json.loads(blob.data), blob.generation)

    def _update(
        self, key: str, change: Callable[[dict[str, Any] | None], dict[str, Any] | None]
    ) -> dict[str, Any] | None:
        """Apply ``change`` to the account and save what it returns (None: nothing to save). Conditional on the
        generation it read, so a concurrent change is read again rather than lost."""
        for _ in range(WRITE_ATTEMPTS):
            stored, generation = self._load(key)
            changed = change(None if stored is None else dict(stored))
            if changed is None:
                return stored
            data = json.dumps(changed, sort_keys=True).encode()
            try:
                self._blobs().write(self.name(key), data, if_generation_match=generation)
            except GenerationMismatch:
                continue
            return changed
        raise GenerationMismatch(self.name(key))

    def check(self, email: str, password: str) -> Check:
        """``ok`` if ``password`` is the account's, else ``wrong``: also no account, no password yet, or locked. The
        attempt is counted before the password is checked (and forgiven if it's right), so parallel guesses can't
        slip past the lock."""
        key, now = self.key(email), self._now()
        allowed = False

        def reserve(s: dict[str, Any] | None) -> dict[str, Any] | None:
            nonlocal allowed
            allowed = False
            if s is None or not s.get("password"):
                return None
            until = _time(s.get("locked_until"))
            if until is not None and until > now:
                return None
            allowed = True
            failures = int(s.get("failures") or 0) + 1
            if failures >= MAX_FAILURES:
                return {**s, "failures": 0, "locked_until": (now + LOCK_FOR).isoformat()}
            return {**s, "failures": failures, "locked_until": None}

        with _hash_slot():
            saved = self._update(key, reserve)
            if not allowed or saved is None:
                matches(password, _DUMMY)
                return "wrong"
            if not matches(password, saved["password"]):
                return "wrong"
        self._update(key, lambda s: s and {**s, "failures": 0, "locked_until": None})
        return "ok"

    def new_link(self, email: str, purpose: Purpose) -> str | None:
        """A new link token for ``email`` (the old one stops working), or None if one went out under
        ``RESEND_AFTER`` ago or ``LINKS_PER_DAY`` went out today."""
        key, now = self.key(email), self._now()
        secret = secrets.token_urlsafe(32)
        ttl = SET_LINK_TTL if purpose == "set" else RESET_LINK_TTL

        def add(s: dict[str, Any] | None) -> dict[str, Any] | None:
            s = s or {"email": email.lower(), "password": None, "failures": 0, "sessions": []}
            sent_at = _time(s.get("link_sent_at"))
            if sent_at is not None and now - sent_at < RESEND_AFTER:
                return None
            today = now.date().isoformat()
            sent_today = int(s.get("links_today") or 0) if s.get("links_day") == today else 0
            if sent_today >= LINKS_PER_DAY:
                return None
            return {
                **s,
                "link": _sha(secret),
                "link_purpose": purpose,
                "link_expires_at": (now + ttl).isoformat(),
                "link_sent_at": now.isoformat(),
                "links_day": today,
                "links_today": sent_today + 1,
            }

        saved = self._update(key, add)
        return (
            f"{key}.{secret}" if saved is not None and saved.get("link") == _sha(secret) else None
        )

    def link_email(self, token: str) -> str | None:
        """The email a link is for while it still works (for checking the new password against it), else None."""
        key, _, secret = token.partition(".")
        if not _KEY.fullmatch(key) or not secret:
            return None
        stored, _ = self._load(key)
        if stored is None or not _live_link(stored, secret, self._now()):
            return None
        return str(stored["email"])

    def use_link(self, token: str, password: str) -> tuple[str, list[str]] | None:
        """Set the password a link is for: the account's email and the sessions to end, or None when the link is
        unknown, used, replaced or expired. The caller checked ``rule_problem``."""
        key, _, secret = token.partition(".")
        if not _KEY.fullmatch(key) or not secret:
            return None
        now = self._now()
        ended: list[str] = []
        mine = secrets.token_hex(
            8
        )  # marks this call's write, to tell it from another use of the same link

        def use(s: dict[str, Any] | None) -> dict[str, Any] | None:
            if s is None or not _live_link(s, secret, now):
                return None
            ended[:] = list(s.get("sessions") or [])
            return {
                **s,
                "password": hash_password(password),
                "set_at": now.isoformat(),
                "set_by": mine,
                "failures": 0,
                "locked_until": None,
                "link": None,
                "link_purpose": None,
                "link_expires_at": None,
                "sessions": [],
            }

        saved = self._update(key, use)
        # another use's record (the link was already used), or a write of ours whose answer was lost and which a
        # re-read found
        if saved is None or saved.get("set_by") != mine:
            return None
        return str(saved["email"]), ended

    def add_session(self, email: str, session_name: str) -> list[str]:
        """Note a password session on the account, for a later reset to end: the sessions that fell off the list's
        ``SESSIONS_MAX``, which the caller ends now (a reset could no longer reach them)."""
        dropped: list[str] = []

        def add(s: dict[str, Any] | None) -> dict[str, Any] | None:
            if s is None:
                return None
            sessions = [*(s.get("sessions") or []), session_name]
            dropped[:] = sessions[:-SESSIONS_MAX]
            return {**s, "sessions": sessions[-SESSIONS_MAX:]}

        self._update(self.key(email), add)
        return dropped


def _live_link(stored: dict[str, Any], secret: str, now: datetime) -> bool:
    link, expires = stored.get("link"), _time(stored.get("link_expires_at"))
    return (
        bool(link)
        and hmac.compare_digest(str(link), _sha(secret))
        and expires is not None
        and expires > now
    )


def _time(value: Any) -> datetime | None:
    return datetime.fromisoformat(value) if isinstance(value, str) and value else None
