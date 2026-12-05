"""The watchlist and access-request bodies (``routers/accounts.py``)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

KEEP_DAYS = 45
"""The agents bucket deletes every object this many days after it was written (``module.agents_cache_bucket`` in
infra/terraform/envs/prod/main.tf; a test keeps the two equal)."""
RESAVE_DAYS = 5
"""How many days before it expires a watchlist asks to be saved again."""
WATCHLIST_MAX = 100
"""The most CCNs a watchlist holds: the API's page size, so the app loads it in one request."""

Ccn = Annotated[str, StringConstraints(pattern=r"^[0-9A-Za-z]{6}$")]


class Watchlist(BaseModel):
    ccns: list[str] = Field(description="the watched CCNs, upper-case, newest first")
    saved_at: datetime | None = Field(
        description="when it was last saved; null before the first save"
    )
    expires_at: datetime | None = Field(
        description=f"when the bucket deletes it: {KEEP_DAYS} days after it was last saved"
    )
    resave_from: datetime | None = Field(
        description=f"{RESAVE_DAYS} days before expires_at; from then on the app asks for a save (the same list keeps it)"
    )
    resave_due: bool = Field(
        description="now is past resave_from: show the reminder to save it again"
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
