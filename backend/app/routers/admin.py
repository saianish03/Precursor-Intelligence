"""The team's page for access requests (``approvals.py``): only for emails on the allowlist (``require_team``).

- ``GET /api/v1/admin/access-requests``: the newest requests (``LIST_MAX``), each with whether its email may sign in.
- ``POST /api/v1/admin/access-requests/{id}/approve``: let the request's email sign in, at once, and email them that
  they're in, the first time they're approved (``welcome.py``): a Gmail address is told to sign in with Google, any
  other gets a link to set its password.

The access-request alert's email links to the app's page for these (infra/terraform/envs/prod/observability.tf).
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Path, Request

from precursorintelligence.agents.gcs import BlobUnavailable, GenerationMismatch

from ..approvals import ApprovedEmails
from ..auth import User, require_team
from ..errors import ApiError
from ..passwords import Accounts
from ..schemas.accounts import AccessRequestItem, AccessRequestList, ApprovedAccessRequest
from ..welcome import SITE, is_gmail, password_link, send_welcome
from .accounts import blobs_of

PREFIX = "access_requests/"
LIST_MAX = 100
REQUEST_ID = r"^\d{8}T\d{6}Z-[0-9a-f]{8}$"

router = APIRouter(prefix="/admin", tags=["admin"])
log = logging.getLogger(__name__)


def _unavailable() -> ApiError:
    return ApiError(
        503, "storage_unavailable", "Access requests can't be reached right now. Try again shortly."
    )


def _item(
    request: Request, request_id: str, data: bytes, approved: frozenset[str]
) -> AccessRequestItem:
    stored = json.loads(data)
    email = str(stored["email"]).lower()
    return AccessRequestItem(
        id=request_id,
        email=email,
        company=stored["company"],
        received_at=datetime.fromisoformat(stored["received_at"]),
        approved=email in approved or email in request.app.state.allowed_emails,
    )


def _list(request: Request) -> AccessRequestList:
    blobs = blobs_of(request.app)
    store: ApprovedEmails = request.app.state.approved
    approved = store.emails()
    # a name starts with the time it came in, so newest first
    names = sorted(blobs.list(PREFIX), reverse=True)[:LIST_MAX]
    items = []
    for name in names:
        blob = blobs.read(name)
        if blob is None:  # deleted by the bucket between the list and the read
            continue
        request_id = name.removeprefix(PREFIX).removesuffix(".json")
        try:
            items.append(_item(request, request_id, blob.data, approved))
        except (ValueError, KeyError, TypeError):
            log.warning("an access request couldn't be read: %s", name)
    return AccessRequestList(requests=items)


def _approve(request: Request, request_id: str, by: str) -> ApprovedAccessRequest:
    blob = blobs_of(request.app).read(f"{PREFIX}{request_id}.json")
    if blob is None:
        raise ApiError(
            404, "not_found", "That access request doesn't exist, or the bucket deleted it."
        )
    stored = json.loads(blob.data)
    email = str(stored["email"]).lower()
    store: ApprovedEmails = request.app.state.approved
    _, added = store.approve(email, by=by, request=request_id)
    log.info("access approved for request %s", request_id)
    team = email in request.app.state.allowed_emails
    sent = (
        _welcome(request, email, request_id, str(stored.get("site") or SITE))
        if added and not team
        else None
    )
    item = _item(request, request_id, blob.data, store.emails())
    return ApprovedAccessRequest(**item.model_dump(), welcome_sent=sent)


def _welcome(request: Request, email: str, request_id: str, site: str) -> bool | None:
    """A Gmail address signs in with Google; with password sign-in on (``PI_API_PASSWORD_SIGNIN``), any other gets a
    link to set its password (24 hours), and with it off, the Google email too. With no link
    (the bucket couldn't be reached), no email: they can still use "Forgot password?"."""
    if is_gmail(email) or not request.app.state.password_signin:
        return send_welcome(request.app, email, request_id, site)
    accounts: Accounts = request.app.state.passwords
    try:
        token = accounts.new_link(email, "set")
    except (BlobUnavailable, GenerationMismatch):
        log.warning(
            "no set-password link for request %s: the accounts can't be reached", request_id
        )
        return False
    if token is None:
        return None  # a link went out in the last 15 minutes, or 5 today
    return send_welcome(request.app, email, request_id, site, password_link(site, token))


async def _run(fn: Any, *args: Any) -> Any:
    try:
        return await asyncio.to_thread(fn, *args)
    except (BlobUnavailable, GenerationMismatch):
        raise _unavailable() from None


@router.get("/access-requests", summary="The access requests, newest first (the team only)")
async def list_access_requests(
    request: Request, _team: Annotated[User, Depends(require_team)]
) -> AccessRequestList:
    result: AccessRequestList = await _run(_list, request)
    return result


@router.post(
    "/access-requests/{request_id}/approve",
    summary="Let an access request's email sign in (the team only)",
)
async def approve_access_request(
    request: Request,
    request_id: Annotated[str, Path(pattern=REQUEST_ID)],
    team: Annotated[User, Depends(require_team)],
) -> ApprovedAccessRequest:
    result: ApprovedAccessRequest = await _run(_approve, request, request_id, team.email)
    return result
