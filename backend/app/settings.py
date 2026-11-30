"""The API's settings, from environment variables (docs/AGENTS_PLAN.md K1).

- ``PRECURSOR_OAUTH_CLIENT_ID``: the OAuth client ID every Google ID token must be issued for. Not a secret; the
  React build gets the same value as ``VITE_GOOGLE_CLIENT_ID``.
- ``PRECURSOR_EMAIL_ALLOWLIST``: the emails that may sign in, separated by commas. In prod Cloud Run sets it from
  Secret Manager (a secret exposed as an environment variable), so the app never calls Secret Manager itself.
- ``PRECURSOR_FRONTEND_DIST``: the built React app; by default ``frontend/dist``. Served only if it exists.

Both sign-in settings are required: without them the app doesn't start, rather than letting everyone in.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from precursorintelligence.common.config import project_root


class ApiSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PRECURSOR_", extra="ignore", frozen=True)

    oauth_client_id: str = Field(min_length=1)
    email_allowlist: str = Field(min_length=1)
    frontend_dist: Path = Field(default_factory=lambda: project_root() / "frontend" / "dist")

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

    @property
    def allowed_emails(self) -> frozenset[str]:
        """The allowlist, lower-cased: emails are matched ignoring case."""
        return _emails(self.email_allowlist)


def _emails(raw: str) -> frozenset[str]:
    return frozenset(e.strip().lower() for e in raw.split(",") if e.strip())
