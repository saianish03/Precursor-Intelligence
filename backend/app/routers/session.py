"""The browser's session (``sessions.py``; docs/adr/0001-ui-hosting-and-auth.md, decision 3).

- ``POST /api/v1/session``: trade a Google ID token for a session. The token is checked as for a Bearer request
  (signature, audience, issuer, expiry, a verified email on the allowlist), then the answer sets the HttpOnly
  session cookie. Only from the app's own origin, so another site can't sign a visitor in to an account it chose.
- ``GET /api/v1/session``: the session the cookie names, so the app knows who is signed in when a page loads.
- ``DELETE /api/v1/session``: sign out. Ends the session in the store and clears the cookie.

Open paths: they are how a browser gets or ends a session, so they can't depend on one. Plain ``def`` endpoints,
since the token check and the store block: FastAPI runs them in a worker thread.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Request, Response

from precursorintelligence.agents.gcs import BlobUnavailable

from ..auth import session_user, verified_user
from ..errors import ApiError
from ..schemas.session import SessionCreate, SessionInfo
from ..sessions import SESSION_COOKIE, SESSION_TTL, SessionStore, same_origin

router = APIRouter(tags=["session"])
log = logging.getLogger(__name__)


def _from_the_app(request: Request) -> None:
    if not same_origin(request):
        raise ApiError(403, "cross_site", "This request didn't come from the app.")


@router.post(
    "/session",
    status_code=201,
    summary="Sign in: trade a Google ID token for a session cookie",
)
def create_session(request: Request, response: Response, body: SessionCreate) -> SessionInfo:
    _from_the_app(request)
    user = verified_user(request, body.credential)
    store: SessionStore = request.app.state.sessions
    try:
        session_id, session = store.create(user.email)
    except BlobUnavailable:
        raise ApiError(
            503, "sign_in_unavailable", "Sign-in can't be completed right now. Try again shortly."
        ) from None
    response.set_cookie(
        SESSION_COOKIE,
        session_id,
        max_age=int(SESSION_TTL.total_seconds()),
        path="/",
        secure=True,
        httponly=True,
        samesite="lax",
    )
    return SessionInfo(
        email=session.email,
        expires_at=session.expires_at,
        team=session.email in request.app.state.allowed_emails,
    )


@router.get("/session", summary="Who is signed in: the session the cookie names")
def read_session(request: Request) -> SessionInfo:
    user = session_user(request)
    return SessionInfo(
        email=user.email,
        expires_at=request.state.session.expires_at,
        team=user.email in request.app.state.allowed_emails,
    )


@router.delete(
    "/session", status_code=204, summary="Sign out: end the session and clear its cookie"
)
def delete_session(request: Request) -> Response:
    _from_the_app(request)
    session_id = request.cookies.get(SESSION_COOKIE)
    if session_id:
        store: SessionStore = request.app.state.sessions
        try:
            store.revoke(session_id)
        except BlobUnavailable:
            # the cookie is cleared anyway; the session runs out at its expiry
            log.warning("a session couldn't be revoked in the store; its cookie was cleared")
    answer = Response(status_code=204)
    answer.delete_cookie(SESSION_COOKIE, path="/", secure=True, httponly=True, samesite="lax")
    return answer
