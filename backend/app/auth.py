"""Google sign-in (docs/AGENTS_PLAN.md K1, docs/adr/0001-ui-hosting-and-auth.md).

Every signed-in endpoint depends on ``require_user``, which takes either of two credentials:

- **The browser's session cookie** (``sessions.py``): the React app trades the user's Google ID token for a server
  session once (``POST /api/v1/session``) and from then on sends only the HttpOnly cookie. A request that changes
  state with it must come from the app's own origin.
- **A Google ID token** as ``Authorization: Bearer <token>``, checked on every request: for scripts and API clients
  (docs/runbooks/agents.md), and what ``POST /api/v1/session`` checks before it starts a session.

The answers:
- no credential, a token that fails verification (signature, audience = our OAuth client ID, issuer, expiry), or a
  session that has ended: **401**;
- a token whose ``email_verified`` claim isn't true, an email that isn't on the allowlist (checked on every request,
  so removing an email ends a session's access too), or a cookie request from another site: **403**;
- Google's signing certificates or the session store can't be reached: **503** (our outage, not the user's sign-in).

``GoogleVerifier`` keeps one transport for the app's life and caches Google's signing certificates for as long as
Google's ``Cache-Control: max-age`` allows (hours), so a request doesn't fetch them again. ``clock_skew_in_seconds``
is 10, for a token checked a moment before its ``iat`` on a server whose clock is slightly behind.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Protocol

from fastapi import Depends, Request
from fastapi.security import APIKeyCookie, HTTPAuthorizationCredentials, HTTPBearer

from precursorintelligence.agents.gcs import BlobUnavailable

from .errors import ApiError
from .sessions import SAFE_METHODS, SESSION_COOKIE, SessionStore, same_origin

CLOCK_SKEW_S = 10
CERTS_DEFAULT_MAX_AGE_S = 300  # when a certificate response carries no max-age


class TokenVerifier(Protocol):
    def __call__(self, token: str) -> Mapping[str, Any]:
        """The token's claims, or ``InvalidToken``; ``SignInUnavailable`` when the check itself couldn't run."""
        ...


class InvalidToken(Exception):
    pass


class SignInUnavailable(Exception):
    pass


@dataclass(frozen=True)
class User:
    email: str


class _CachedResponse:
    def __init__(self, status: int, headers: Mapping[str, str], data: bytes) -> None:
        self.status, self.headers, self.data = status, headers, data


_MAX_AGE = re.compile(r"max-age=(\d+)")


class CachingRequest:
    """A google-auth transport ``Request`` that caches successful GETs (Google's signing certificates) until their
    ``Cache-Control: max-age`` runs out. ``inner`` is one transport, kept for the app's life (by default a
    ``google.auth.transport.requests.Request`` over one ``requests`` session)."""

    def __init__(self, inner: Any = None, *, clock: Callable[[], float] = time.monotonic) -> None:
        if inner is None:
            import requests
            from google.auth.transport.requests import Request as GoogleRequest

            inner = GoogleRequest(session=requests.Session())
        self._inner = inner
        self._clock = clock
        self._cache: dict[str, tuple[float, _CachedResponse]] = {}
        self._lock = threading.Lock()

    def __call__(self, url: str, method: str = "GET", **kwargs: Any) -> Any:
        if method != "GET" or kwargs.get("body") is not None:
            return self._inner(url, method=method, **kwargs)
        now = self._clock()
        with self._lock:
            cached = self._cache.get(url)
            if cached is not None and cached[0] > now:
                return cached[1]
        response = self._inner(url, method=method, **kwargs)
        if response.status == 200:
            match = _MAX_AGE.search(response.headers.get("cache-control", "") or "")
            max_age = int(match.group(1)) if match else CERTS_DEFAULT_MAX_AGE_S
            copy = _CachedResponse(response.status, dict(response.headers), response.data)
            with self._lock:
                self._cache[url] = (now + max_age, copy)
        return response


class GoogleVerifier:
    """Verifies a Google ID token for ``client_id`` with ``google.oauth2.id_token``."""

    def __init__(self, client_id: str, *, request: Any = None) -> None:
        self.client_id = client_id
        self.request = request if request is not None else CachingRequest()

    def __call__(self, token: str) -> Mapping[str, Any]:
        from google.auth import exceptions
        from google.oauth2 import id_token

        try:
            claims: Mapping[str, Any] = id_token.verify_oauth2_token(  # type: ignore[no-untyped-call]
                token, self.request, audience=self.client_id, clock_skew_in_seconds=CLOCK_SKEW_S
            )
            return claims
        except exceptions.TransportError as exc:
            raise SignInUnavailable(str(exc)) from exc
        except (ValueError, exceptions.GoogleAuthError) as exc:
            # a malformed token, a bad signature, the wrong audience, an expired token, the wrong issuer
            raise InvalidToken(str(exc)) from exc


bearer = HTTPBearer(
    auto_error=False,
    scheme_name="GoogleIdToken",
    description="A Google ID token for the app's OAuth client, from Google sign-in.",
)

# Declared so the OpenAPI document lists the cookie beside the Bearer token (either one signs a request in);
# session_user reads the cookie itself.
session_cookie = APIKeyCookie(
    name=SESSION_COOKIE,
    auto_error=False,
    scheme_name="SessionCookie",
    description="The browser's session, set by POST /api/v1/session (HttpOnly, Secure, SameSite=Lax).",
)

_SIGN_IN = {"WWW-Authenticate": "Bearer"}


def verified_user(request: Request, token: str) -> User:
    """The allowlisted user a Google ID token belongs to, or a 401, 403 or 503."""
    verifier: TokenVerifier = request.app.state.verifier
    try:
        claims = verifier(token)
    except InvalidToken as exc:
        raise ApiError(
            401,
            "invalid_token",
            "Your sign-in is invalid or has expired. Sign in again.",
            headers=_SIGN_IN,
        ) from exc
    except SignInUnavailable as exc:
        raise _unavailable() from exc
    email = claims.get("email")
    if claims.get("email_verified") is not True or not isinstance(email, str):
        raise _forbidden()
    return allowed_user(request, email)


def allowed_user(request: Request, email: str) -> User:
    """``email`` as the signed-in user if it is on the allowlist (the team) or the team approved it
    (``approvals.py``), else a 403. The approved list is read only for an email that isn't the team's."""
    allowed: frozenset[str] = request.app.state.allowed_emails
    if email.lower() not in allowed:
        try:
            approved = request.app.state.approved.contains(email)
        except BlobUnavailable as exc:
            raise _unavailable() from exc
        if not approved:
            raise _forbidden()
    user = User(email=email.lower())
    request.state.user = user
    return user


def session_user(request: Request) -> User:
    """The user of the request's session cookie, or a 401, 403 or 503."""
    session_id = request.cookies.get(SESSION_COOKIE)
    if not session_id:
        raise ApiError(401, "unauthenticated", "Sign in to continue.", headers=_SIGN_IN)
    if request.method not in SAFE_METHODS and not same_origin(request):
        raise ApiError(403, "cross_site", "This request didn't come from the app.")
    store: SessionStore = request.app.state.sessions
    try:
        session = store.get(session_id)
    except BlobUnavailable as exc:
        raise _unavailable() from exc
    if session is None:
        raise ApiError(
            401, "session_ended", "Your session has ended. Sign in again.", headers=_SIGN_IN
        )
    request.state.session = session
    return allowed_user(request, session.email)


def require_user(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    _cookie: Annotated[str | None, Depends(session_cookie)] = None,
) -> User:
    """The signed-in user, from a Bearer ID token if the request has one, else from the session cookie. A plain
    ``def``: the checks can fetch certificates or read the session store, so FastAPI runs it in a worker thread."""
    if credentials is not None and credentials.credentials:
        return verified_user(request, credentials.credentials)
    return session_user(request)


def require_team(request: Request, user: Annotated[User, Depends(require_user)]) -> User:
    """The signed-in user if they are on the allowlist (the team, who approve access requests), else a 403."""
    if user.email not in request.app.state.allowed_emails:
        raise ApiError(403, "team_only", "Only the Precursor team can open this page.")
    return user


def _forbidden() -> ApiError:
    return ApiError(403, "forbidden", "This account doesn't have access.")


def _unavailable() -> ApiError:
    return ApiError(
        503, "sign_in_unavailable", "Sign-in can't be checked right now. Try again shortly."
    )
