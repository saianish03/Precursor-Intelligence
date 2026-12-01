"""Google sign-in (docs/AGENTS_PLAN.md K1, docs/adr/0001-ui-hosting-and-auth.md).

The React app sends the user's Google ID token as ``Authorization: Bearer <token>``. Every endpoint except
``/api/v1/health`` depends on ``require_user``:

- no token, or one that fails verification (signature, audience = our OAuth client ID, issuer, expiry): **401**;
- a valid token whose ``email_verified`` claim isn't true, or whose email isn't on the allowlist: **403**;
- Google's signing certificates can't be fetched: **503** (our outage, not the user's sign-in).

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
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .errors import ApiError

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

_SIGN_IN = {"WWW-Authenticate": "Bearer"}


def require_user(
    request: Request, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]
) -> User:
    """The signed-in user, or a 401, 403 or 503. A plain ``def``: the check can fetch certificates, so FastAPI runs
    it in a worker thread."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise ApiError(401, "unauthenticated", "Sign in to continue.", headers=_SIGN_IN)
    verifier: TokenVerifier = request.app.state.verifier
    try:
        claims = verifier(credentials.credentials)
    except InvalidToken as exc:
        raise ApiError(
            401,
            "invalid_token",
            "Your sign-in is invalid or has expired. Sign in again.",
            headers=_SIGN_IN,
        ) from exc
    except SignInUnavailable as exc:
        raise ApiError(
            503, "sign_in_unavailable", "Sign-in can't be checked right now. Try again shortly."
        ) from exc
    email = claims.get("email")
    allowed: frozenset[str] = request.app.state.allowed_emails
    if (
        claims.get("email_verified") is not True
        or not isinstance(email, str)
        or email.lower() not in allowed
    ):
        raise ApiError(403, "forbidden", "This account doesn't have access.")
    user = User(email=email.lower())
    request.state.user = user
    return user
