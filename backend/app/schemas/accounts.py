"""The watchlist and access-request bodies (``routers/accounts.py``)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

KEEP_DAYS = 45
"""The agents bucket deletes every object this many days after it was written (``module.agents_cache_bucket`` in
infra/terraform/envs/prod/main.tf; a test keeps the two equal)."""
WATCHLIST_MAX = 100
"""The most CCNs a watchlist holds: the API's page size, so the app loads it in one request."""

Ccn = Annotated[str, StringConstraints(pattern=r"^[0-9A-Za-z]{6}$")]


class Watchlist(BaseModel):
    ccns: list[str] = Field(description="the watched CCNs, upper-case, newest first")
    saved_at: datetime | None = Field(
        description="when it was last saved; null before the first save"
    )
    expires_at: datetime | None = Field(
        description=f"when the bucket would delete it: {KEEP_DAYS} days after it was last saved; the app saves it"
        " again once a day when the user visits"
    )


class WatchlistUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ccns: list[Ccn] = Field(
        max_length=WATCHLIST_MAX,
        description=f"the whole list, newest first, at most {WATCHLIST_MAX}; repeats count once",
    )


class AccessRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    email: str = Field(
        max_length=254, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", description="a work email"
    )
    company: str = Field(min_length=1, max_length=120, description="the insurer or MGA")


class AccessRequestReceived(BaseModel):
    received: Literal[True] = True


class AccessRequestItem(BaseModel):
    id: str = Field(description="the request's id, for approving it")
    email: str = Field(description="the email it asked for, lower-case")
    company: str
    received_at: datetime
    approved: bool = Field(
        description="whether the email may sign in: approved, or on the team's allowlist"
    )


class ApprovedAccessRequest(AccessRequestItem):
    welcome_sent: bool | None = Field(
        description="whether the welcome email went out: null if none was due (approved before, a team email, or the"
        " app has no mail settings)"
    )


class AccessRequestList(BaseModel):
    requests: list[AccessRequestItem] = Field(
        description=f"the newest requests first, at most 100; the bucket deletes each {KEEP_DAYS} days after it"
        " came in"
    )
