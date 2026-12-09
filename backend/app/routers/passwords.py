"""Email + password sign-in (``passwords.py``; docs/adr/0001-ui-hosting-and-auth.md, amendment of 2026-12-08).

- ``POST /api/v1/session/password``: sign in with an email and a password; the same session cookie as Google sign-in
  (``routers/session.py``). 401 for a wrong email or password or a locked account (one answer for all three, so it
  says nothing about which emails have accounts), 429 when this address tried too often, 403 when the email has no
  access.
- ``POST /api/v1/password/forgot``: email a reset link (an hour, once) if the email may sign in. The answer is the
  same whether or not it may, and always takes ``FORGOT_TAKES_S`` (the email is sent inside the request), so neither
  its body nor its timing says who has an account.
- ``POST /api/v1/password/set``: set the password a link is for, then sign in. Ends the account's other password
  sessions. 400 ``link_expired`` for a link that's used, replaced or out of time; 400 ``wrong_email`` when the email
  given isn't the link's (it is asked for so the browser saves the login with it); 400 ``weak_password`` for a password
  that breaks the rule.

Only served with ``PI_API_PASSWORD_SIGNIN`` on (``settings.py``). Open paths, like ``/session``: only from the app's
own origin. Each is limited per client address and instance
(``SIGN_INS_PER_IP``, ``LINKS_PER_IP``). The address is the last ``X-Forwarded-For`` entry, the one Google's front end
adds in front of Cloud Run (``client_address``), not the first, which the client writes. Plain ``def`` endpoints: scrypt and the bucket block, so FastAPI
runs them in a worker thread.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import deque
from datetime import datetime, timedelta

from fastapi import APIRouter, Request, Response

from precursorintelligence.agents.gcs import BlobUnavailable, GenerationMismatch

from ..auth import allowed_user
from ..errors import ApiError
from ..passwords import Accounts, Busy, rule_problem
from ..schemas.passwords import PasswordForgot, PasswordLinkRequested, PasswordSet, PasswordSignIn
from ..schemas.session import SessionInfo
from ..sessions import SessionStore
from ..welcome import password_link, reset_message, send, site_of
from .session import _from_the_app, start_session

SIGN_INS_PER_IP = 20  # sign-ins and password sets, per WINDOW
WINDOW = timedelta(minutes=15)
LINKS_PER_IP = 5  # reset emails asked for, per LINK_WINDOW
LINK_WINDOW = timedelta(hours=1)
LIMITS_MAX = 10_000  # addresses remembered per kind before starting again
FORGOT_TAKES_S = 4.0  # longer than a normal send from Gmail; a slower one still answers late

router = APIRouter(tags=["session"])
log = logging.getLogger(__name__)
_limits_lock = threading.Lock()


def client_address(request: Request) -> str:
    """The caller's address: the last X-Forwarded-For entry (Cloud Run's front end appends the real one), else the
    connection's. Right for Cloud Run served directly, as precursor.site is (a domain mapping). Behind an external
    Application Load Balancer the last entry is the balancer's own, and every caller would share one limit: take the
    one before it then. Checked on the first deploy against the request log's ``remoteIp``."""
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[-1].strip()
    return forwarded or (request.client.host if request.client else "unknown")


def _limit(request: Request, kind: str, limit: int, window: timedelta) -> None:
    now: datetime = request.app.state.account_now()
    ip = client_address(request)
    with _limits_lock:
        seen: dict[str, deque[datetime]] = request.app.state.password_limits.setdefault(kind, {})
        if len(seen) >= LIMITS_MAX:
            seen.clear()
        for address in list(seen):
            times = seen[address]
            while times and now - times[0] >= window:
                times.popleft()
            if not times:
                del seen[address]
        times = seen.setdefault(ip, deque())
        if len(times) >= limit:
            raise ApiError(
                429,
                "too_many_requests",
                "Too many tries from here right now. Try again later.",
                retry_after_s=max(1, int((times[0] + window - now).total_seconds()) + 1),
            )
        times.append(now)


def _unavailable() -> ApiError:
    return ApiError(
        503, "sign_in_unavailable", "Sign-in can't be completed right now. Try again shortly."
    )


def _busy() -> ApiError:
    return ApiError(
        503, "sign_in_busy", "Too many people are signing in right now. Try again in a moment."
    )


def _link_expired() -> ApiError:
    return ApiError(
        400,
        "link_expired",
        'This link has expired or was already used. Ask for a new one with "Forgot password?".',
    )


def _sign_in(request: Request, response: Response, email: str) -> SessionInfo:
    """A session for ``email`` if it may sign in (else 403 or 503), noted on the account for a later reset."""
    user = allowed_user(request, email)
    info, name = start_session(request, response, user.email)
    accounts: Accounts = request.app.state.passwords
    sessions: SessionStore = request.app.state.sessions
    try:
        for old in accounts.add_session(user.email, name):
            sessions.revoke_named(old)  # off the account's list, so a reset couldn't end it
    except (BlobUnavailable, GenerationMismatch):
        # the sign-in stands; only a later reset can't end this session (it still ends after 12 hours)
        log.warning("a password session couldn't be noted on its account")
    return info


@router.post("/session/password", status_code=201, summary="Sign in with an email and a password")
def password_session(request: Request, response: Response, body: PasswordSignIn) -> SessionInfo:
    _from_the_app(request)
    _limit(request, "sign_in", SIGN_INS_PER_IP, WINDOW)
    accounts: Accounts = request.app.state.passwords
    try:
        result = accounts.check(body.email, body.password)
    except (BlobUnavailable, GenerationMismatch):
        raise _unavailable() from None
    except Busy:
        raise _busy() from None
    if result != "ok":
        raise ApiError(
            401,
            "wrong_password",
            "That email and password don't match. After 5 wrong tries the account is locked for 15 minutes;"
            ' "Forgot password?" unlocks it.',
        )
    return _sign_in(request, response, body.email)


@router.post(
    "/password/forgot",
    status_code=202,
    summary="Email a password reset link, if the email may sign in",
)
async def forgot_password(request: Request, body: PasswordForgot) -> PasswordLinkRequested:
    _from_the_app(request)
    _limit(request, "links", LINKS_PER_IP, LINK_WINDOW)
    started = time.monotonic()
    try:
        await asyncio.to_thread(_send_reset, request, body.email.lower())
    finally:
        # the wait holds no worker thread, so many of these don't block the other endpoints
        await asyncio.sleep(max(0.0, FORGOT_TAKES_S - (time.monotonic() - started)))
    return PasswordLinkRequested()


def _send_reset(request: Request, email: str) -> None:
    try:
        allowed_user(request, email)
    except ApiError as e:
        if e.status != 403:
            raise
        return  # no access: the same answer, and no email
    accounts: Accounts = request.app.state.passwords
    try:
        token = accounts.new_link(email, "reset")
    except (BlobUnavailable, GenerationMismatch):
        raise _unavailable() from None
    if token is not None:  # None: one went out in the last 15 minutes, or 5 today
        site = site_of(request)
        link = password_link(site, token)
        send(
            request.app,
            lambda sender: reset_message(email, sender, site, link),
            "password reset",
            "an account",
        )


@router.post(
    "/password/set", status_code=201, summary="Set a password from an emailed link, and sign in"
)
def set_password(request: Request, response: Response, body: PasswordSet) -> SessionInfo:
    _from_the_app(request)
    _limit(request, "sign_in", SIGN_INS_PER_IP, WINDOW)
    accounts: Accounts = request.app.state.passwords
    try:
        email = accounts.link_email(body.token)
        if email is None:
            raise _link_expired()
        if email != body.email.strip().lower():
            raise ApiError(400, "wrong_email", "That isn't the email this link was sent to.")
        problem = rule_problem(body.password, email)
        if problem:
            raise ApiError(400, "weak_password", problem)
        used = accounts.use_link(body.token, body.password)
    except (BlobUnavailable, GenerationMismatch):
        raise _unavailable() from None
    except Busy:
        raise _busy() from None
    if used is None:
        raise _link_expired()
    email, ended = used
    sessions: SessionStore = request.app.state.sessions
    for name in ended:
        try:
            sessions.revoke_named(name)
        except BlobUnavailable:
            log.warning("an old password session couldn't be ended; it still ends after 12 hours")
    return _sign_in(request, response, email)
