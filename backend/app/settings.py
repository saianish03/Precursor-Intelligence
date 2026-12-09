"""The API's settings, from environment variables (docs/AGENTS_PLAN.md K1).

- ``PI_API_OAUTH_CLIENT_ID``: the OAuth client ID every Google ID token must be issued for. Not a secret; the
  React build gets the same value as ``VITE_GOOGLE_CLIENT_ID``.
- ``PI_API_EMAIL_ALLOWLIST``: the emails that may sign in, separated by commas. In prod Cloud Run sets it from
  Secret Manager (a secret exposed as an environment variable), so the app never calls Secret Manager itself.
- ``PI_API_FRONTEND_DIST``: the built React app; by default ``frontend/dist``. Served only if it exists.
- ``PI_API_DOCS``: ``true`` serves the OpenAPI document and Swagger UI at ``/api/v1/openapi.json`` and
  ``/api/v1/docs``. Off by default, so in prod the only paths open without sign-in are the ones ADR 0001 opens
  (health, the public summary, access requests and signing in).
  The frontend's contract is its own ``frontend/src/api/openapi.yaml``; turn this on locally to read the live one.
- ``PI_API_ENV``: the pipeline environment whose object store holds the data the API reads, ``configs/<env>.yaml``
  (``dev`` by default, like the pipeline's ``--env``). Agent 2's corpus (K4) is read from there on the first search.
  On Cloud Run (``K_SERVICE`` is set) ``dev`` is refused: its object store is a local ``./data`` the image doesn't
  have, so every search would fail. Cloud Run sets ``PI_API_ENV=prod`` (infra/terraform/envs/prod/main.tf).
- ``PI_API_MAIL_USER`` and ``PI_API_MAIL_PASSWORD``: the project Gmail inbox's address and app password, for the
  "you're approved" email (``welcome.py``). In prod they come from Secret Manager, the same two secrets the VM's
  alerts send with (``alert-smtp-user``, ``smtp-password``). Optional: without both the app starts and sends no email.
- ``PI_API_MAIL_HOST``, ``PI_API_MAIL_PORT``, ``PI_API_MAIL_FROM`` and ``PI_API_MAIL_REPLY_TO``: where the emails go out
  and who they say they're from. By default Gmail's SMTP, from ``PI_API_MAIL_USER``. In prod, with
  ``api_mail_provider = "resend"`` (infra/terraform/envs/prod/main.tf), Resend's SMTP (user ``resend``, an API key as the
  password) from ``no-reply@precursor.site``, the domain the emails link to, with replies to the team's inbox.
- ``PI_API_ACCOUNTS_BUCKET``: the bucket of password accounts (``passwords.py``; ``module.accounts_bucket`` in
  infra/terraform/envs/prod/main.tf). Required on Cloud Run; unset elsewhere, the accounts live in memory and go with
  the process.
- ``PI_API_PASSWORD_SIGNIN``: ``true`` serves password sign-in and emails a non-Gmail approval a link to set its
  password. Off by default, so a deploy before the app has the password screens changes nothing: every approval gets
  the sign-in-with-Google email, as before.

Both sign-in settings are required: without them the app doesn't start, rather than letting everyone in.
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from precursorintelligence.common.config import project_root


class ApiSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PI_API_", extra="ignore", frozen=True)

    oauth_client_id: str = Field(min_length=1)
    email_allowlist: str = Field(min_length=1)
    frontend_dist: Path = Field(default_factory=lambda: project_root() / "frontend" / "dist")
    docs: bool = False
    env: str = "dev"
    mail_user: str | None = None
    mail_password: SecretStr | None = None
    mail_host: str = "smtp.gmail.com"
    mail_port: int = 587  # STARTTLS
    mail_from: str | None = None
    mail_reply_to: str | None = None
    accounts_bucket: str | None = None
    password_signin: bool = False

    @field_validator("oauth_client_id")
    @classmethod
    def _strip(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("is empty")
        return v.strip()

    @field_validator("email_allowlist")
    @classmethod
    def _has_an_email(cls, v: str) -> str:
        if not _emails(v):
            raise ValueError("has no email")
        return v

    @model_validator(mode="after")
    def _not_dev_on_cloud_run(self) -> ApiSettings:
        if self.env == "dev" and os.environ.get("K_SERVICE"):
            raise ValueError(
                "PI_API_ENV is dev on Cloud Run (K_SERVICE is set): dev's object store is a local ./data the "
                "image doesn't have. Set PI_API_ENV=prod."
            )
        if not self.accounts_bucket and os.environ.get("K_SERVICE"):
            raise ValueError(
                "PI_API_ACCOUNTS_BUCKET is unset on Cloud Run (K_SERVICE is set): password accounts would live in "
                "one instance's memory and be lost."
            )
        return self

    @property
    def allowed_emails(self) -> frozenset[str]:
        """The allowlist, lower-cased: emails are matched ignoring case."""
        return _emails(self.email_allowlist)

    @property
    def mail_account(self) -> tuple[str, str] | None:
        """``(login, password)``, or None unless both are set and the emails have a From address (``mail_from``, else
        the login, as Gmail's is). Google shows an app password in groups of four; the spaces aren't part of it."""
        address = (self.mail_user or "").strip()
        password = (
            self.mail_password.get_secret_value().replace(" ", "").strip()
            if self.mail_password
            else ""
        )
        sender = (self.mail_from or address).strip()
        return (address, password) if address and password and "@" in sender else None


def _emails(raw: str) -> frozenset[str]:
    return frozenset(e.strip().lower() for e in raw.split(",") if e.strip())
