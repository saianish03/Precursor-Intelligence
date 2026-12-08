"""The password sign-in bodies (``routers/passwords.py``)."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from ..passwords import PASSWORD_MAX

EMAIL = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
# only the email is stripped: a password is taken exactly as typed
Email = Annotated[str, StringConstraints(strip_whitespace=True, max_length=254, pattern=EMAIL)]


class PasswordSignIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: Email = Field(description="the account's email")
    password: str = Field(min_length=1, max_length=PASSWORD_MAX)


class PasswordForgot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: Email = Field(description="the account's email")


class PasswordLinkRequested(BaseModel):
    """The same answer whether or not the email has an account, so it can't tell anyone which emails do."""

    requested: Literal[True] = True


class PasswordSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: Email = Field(
        description="the email the link was sent to (so the browser saves the login with it)",
    )
    token: str = Field(
        min_length=1, max_length=200, description="the token from the emailed link (after #set=)"
    )
    password: str = Field(
        min_length=1,
        max_length=PASSWORD_MAX,
        description="the new password: 8 to 128 characters, 3 of lower case, capitals, digits and symbols",
    )
