"""The session bodies (``routers/session.py``)."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class SessionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    credential: str = Field(
        min_length=1, max_length=4096, description="the Google ID token from Google sign-in"
    )


class SessionOptions(BaseModel):
    password: bool = Field(
        description="whether email + password sign-in is on (PI_API_PASSWORD_SIGNIN); Google sign-in always is"
    )


class SessionInfo(BaseModel):
    email: str = Field(description="the signed-in user's email, lower-case")
    expires_at: datetime = Field(description="when the session ends and the user signs in again")
    team: bool = Field(
        default=False,
        description="whether the user is on the team's allowlist, so may approve access requests",
    )
