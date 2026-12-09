"""The FastAPI app (docs/AGENTS_PLAN.md K1 and K2; docs/adr/0001-ui-hosting-and-auth.md).

Run locally::

    PI_API_OAUTH_CLIENT_ID=... PI_API_EMAIL_ALLOWLIST=you@example.com \\
        uv run --extra api --extra agents uvicorn backend.app.main:app --factory

Every endpoint is under ``/api/v1/``, so it can't collide with the React app's own routes. ``/api/v1/health`` and
``/api/v1/public/summary`` (the signed-out page's aggregates) are open; every other endpoint needs a signed-in user
(``auth.require_user``). Errors all have one shape
(``errors.ErrorBody``), and every response carries an ``X-Request-ID``. There is no CORS middleware: the app and the
API are served from one origin.

**Adding an endpoint:** write an ``APIRouter`` in ``routers/`` with paths relative to ``/api/v1`` and add it to one
of the two lists below. ``main`` adds the prefix, the sign-in and the documented error responses.
"""

from __future__ import annotations

import smtplib
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from datetime import datetime
from functools import cache, partial
from typing import Any

from fastapi import APIRouter, Depends, FastAPI
from fastapi.openapi.utils import get_openapi

from precursorintelligence.agents.gcs import GcsBlobs

from .approvals import ApprovedEmails
from .auth import GoogleVerifier, TokenVerifier, require_user
from .errors import ErrorBody, install_error_handlers
from .evidence import EvidenceFactory, evidence_factory, install_evidence
from .frontend import install_frontend
from .llm import RuntimeFactory, build_runtime, install_runtime
from .passwords import Accounts
from .request_id import RequestIdMiddleware
from .routers import (
    accounts,
    admin,
    brief,
    data,
    evidence,
    health,
    ops_report,
    passwords,
    public,
    session,
)
from .services.evidence import CorpusFactory, install_corpus, load_current_corpus
from .sessions import SessionStore
from .settings import ApiSettings

API_PREFIX = "/api/v1"

# Data endpoints: sign-in only, no LLM call.
DATA_ROUTERS: list[APIRouter] = [
    data.router,  # K6: GET /status, GET /facilities/{ccn} (the ADR's /overview and /facilities to follow)
]

# LLM endpoints: sign-in, plus a 429 when the daily cap is reached. Each endpoint calls llm.run_llm, which logs one
# JSON line per model call and per run (C2).
LLM_ROUTERS: list[APIRouter] = [
    ops_report.router,  # K5: GET /ops/report (Agent 3)
    brief.router,  # K3: POST /facilities/{ccn}/brief, POST /portfolio/brief (Agent 4)
    evidence.router,  # K4 (Aakash): POST /evidence/search
]


def _error(description: str) -> dict[str, Any]:
    return {"model": ErrorBody, "description": description}


SIGNED_IN_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: _error("The request failed its checks"),
    401: _error("No sign-in, or an invalid or expired Google ID token"),
    403: _error("The account isn't on the allowlist, or its email isn't verified"),
    500: _error("An unexpected error; quote the request id"),
    503: _error("Sign-in can't be checked right now"),
}
LLM_RESPONSES: dict[int | str, dict[str, Any]] = {
    **SIGNED_IN_RESPONSES,
    503: _error(
        "Sign-in or the shared daily cap can't be checked right now (see Retry-After), or the data the endpoint"
        " reads isn't available"
    ),
    429: _error("The daily cap of AI answers or the daily spend stop is reached; see Retry-After"),
}


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield
    # C1: send the spans still queued before the instance stops
    await app.state.runtime.close()


def create_app(
    settings: ApiSettings | None = None,
    *,
    verifier: TokenVerifier | None = None,
    runtime_factory: RuntimeFactory = build_runtime,
    evidence: EvidenceFactory | None = None,
    data_routers: Sequence[APIRouter] | None = None,
    llm_routers: Sequence[APIRouter] | None = None,
    now: Callable[[], datetime] | None = None,
    corpus_factory: CorpusFactory | None = None,
    account_blobs: accounts.BlobsFactory | None = None,
    password_blobs: accounts.BlobsFactory | None = None,
) -> FastAPI:
    """The app. With no ``settings``, they come from the environment (``ApiSettings``), and a missing client ID
    or allowlist stops the app here. Tests pass a fake ``verifier``, a scripted ``runtime_factory``, a local
    ``evidence`` holder and their own routers, for Agent 2 (K4) a ``corpus_factory``, and for the watchlist and access
    requests a bucket (``account_blobs``), and for password accounts another (``password_blobs``)."""
    settings = settings if settings is not None else ApiSettings()  # type: ignore[call-arg]
    app = FastAPI(
        title="Precursor Intelligence API",
        version="1",
        # Off unless PI_API_DOCS is set: FastAPI's own routes skip require_user, so open docs would be a
        # third unauthenticated path next to /health and /public/summary (ADR 0001).
        docs_url=f"{API_PREFIX}/docs" if settings.docs else None,
        redoc_url=None,
        openapi_url=f"{API_PREFIX}/openapi.json" if settings.docs else None,
        lifespan=_lifespan,
    )
    app.state.verifier = (
        verifier if verifier is not None else GoogleVerifier(settings.oauth_client_id)
    )
    app.state.allowed_emails = settings.allowed_emails
    # the "you're approved" email (welcome.py); tests swap in a fake SMTP class
    app.state.mail_account = settings.mail_account
    app.state.mail_server = (settings.mail_host, settings.mail_port)
    app.state.mail_from = settings.mail_from
    app.state.mail_reply_to = settings.mail_reply_to
    app.state.smtp = smtplib.SMTP
    install_runtime(app, runtime_factory)
    install_evidence(app, evidence if evidence is not None else evidence_factory(settings.env))
    install_corpus(
        app,
        corpus_factory
        if corpus_factory is not None
        else partial(load_current_corpus, settings.env),
    )
    install_error_handlers(app, now=now)
    accounts.install_accounts(app, account_blobs, now)
    # the browser's sessions live in the same bucket as the watchlists (sessions.py)
    app.state.sessions = SessionStore(
        lambda: accounts.blobs_of(app), lambda: app.state.account_now()
    )
    # the emails the team approved from the access requests, also in that bucket (approvals.py)
    app.state.approved = ApprovedEmails(
        lambda: accounts.blobs_of(app), lambda: app.state.account_now()
    )
    # password accounts, in their own bucket (passwords.py), built on first use
    if password_blobs is None:
        bucket = settings.accounts_bucket
        password_blobs = (lambda: GcsBlobs(bucket)) if bucket else accounts.MemoryBlobs
    app.state.passwords = Accounts(cache(password_blobs), lambda: app.state.account_now())
    app.state.password_limits = {}
    app.state.password_signin = settings.password_signin
    app.add_middleware(RequestIdMiddleware)

    app.include_router(health.router, prefix=API_PREFIX, responses={500: SIGNED_IN_RESPONSES[500]})
    app.include_router(
        public.router,
        prefix=API_PREFIX,
        responses={
            500: SIGNED_IN_RESPONSES[500],
            503: _error("This month's data can't be read right now"),
        },
    )
    # the third open path (ADR 0001): a request for access, stored for the team, never read back
    app.include_router(
        accounts.access_router,
        prefix=API_PREFIX,
        responses={
            400: _error("A malformed email or company"),
            429: _error("Too many access requests in the last hour; see Retry-After"),
            500: SIGNED_IN_RESPONSES[500],
            503: _error("Requests can't be stored right now"),
        },
    )
    # the browser's sign-in and sign-out (ADR 0001, decision 3): open, since they get or end a session
    app.include_router(
        session.router,
        prefix=API_PREFIX,
        responses={
            400: SIGNED_IN_RESPONSES[400],
            401: _error("An invalid or expired Google ID token, or no live session"),
            403: _error(
                "The account isn't on the allowlist or its email isn't verified, or the request came from"
                " another site"
            ),
            500: SIGNED_IN_RESPONSES[500],
            503: _error("Sign-in can't be checked or completed right now"),
        },
    )
    if settings.password_signin:
        app.include_router(
            passwords.router,
            prefix=API_PREFIX,
            responses={
                400: _error(
                    "The request failed its checks, a link that's expired or used, or a weak password"
                ),
                401: _error(
                    "The email and password don't match, or the account is locked for 15 minutes"
                ),
                403: _error(
                    "The account doesn't have access, or the request came from another site"
                ),
                429: _error("Too many tries from one address; see retry_after_s"),
                500: SIGNED_IN_RESPONSES[500],
                503: _error("Sign-in can't be checked or completed right now"),
            },
        )
    signed_in = [Depends(require_user)]
    app.include_router(
        accounts.watchlist_router,
        prefix=API_PREFIX,
        dependencies=signed_in,
        responses={
            **SIGNED_IN_RESPONSES,
            503: _error(
                "Sign-in can't be checked, or the watchlist can't be read or saved, right now"
            ),
        },
    )
    # the team's page for access requests: require_team on each endpoint
    app.include_router(
        admin.router,
        prefix=API_PREFIX,
        responses={
            **SIGNED_IN_RESPONSES,
            403: _error(
                "Not signed in as a member of the team, or the request came from another site"
            ),
            404: _error("No such access request, or the bucket deleted it"),
            503: _error(
                "Sign-in can't be checked, or the access requests can't be reached, right now"
            ),
        },
    )
    for router in DATA_ROUTERS if data_routers is None else data_routers:
        app.include_router(
            router, prefix=API_PREFIX, dependencies=signed_in, responses=SIGNED_IN_RESPONSES
        )
    for router in LLM_ROUTERS if llm_routers is None else llm_routers:
        app.include_router(
            router, prefix=API_PREFIX, dependencies=signed_in, responses=LLM_RESPONSES
        )

    # last: its catch-all route must come after the API's
    install_frontend(app, settings.frontend_dist)
    app.openapi = lambda: _openapi(app)  # type: ignore[method-assign]
    return app


def _openapi(app: FastAPI) -> dict[str, Any]:
    """FastAPI's document, with its 422 replaced: a request that fails its checks is a 400 in the error shape."""
    if app.openapi_schema:
        return app.openapi_schema
    doc = get_openapi(title=app.title, version=app.version, routes=app.routes)
    for path in doc.get("paths", {}).values():
        for operation in path.values():
            responses = operation.get("responses", {})
            if responses.pop("422", None) is not None and "400" not in responses:
                responses["400"] = {
                    "description": "The request failed its checks",
                    "content": {
                        "application/json": {"schema": {"$ref": "#/components/schemas/ErrorBody"}}
                    },
                }
    schemas = doc.get("components", {}).get("schemas", {})
    for unused in ("HTTPValidationError", "ValidationError"):
        schemas.pop(unused, None)
    app.openapi_schema = doc
    return doc


def app() -> FastAPI:
    """For ``uvicorn backend.app.main:app --factory``: settings from the environment."""
    return create_app()
