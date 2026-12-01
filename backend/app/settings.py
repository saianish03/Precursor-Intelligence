"""The API's settings, from environment variables (docs/AGENTS_PLAN.md K1).

- ``PI_API_OAUTH_CLIENT_ID``: the OAuth client ID every Google ID token must be issued for. Not a secret; the
  React build gets the same value as ``VITE_GOOGLE_CLIENT_ID``.
- ``PI_API_EMAIL_ALLOWLIST``: the emails that may sign in, separated by commas. In prod Cloud Run sets it from
  Secret Manager (a secret exposed as an environment variable), so the app never calls Secret Manager itself.
- ``PI_API_EVIDENCE_ROOT``: where the month's evidence is read (K6, and the agents' tools in K3): the data bucket
  by default, ``gs://precursor-intel-mlops-data``, or a local folder. Only its ``agents/`` objects are read (L1).
- ``PI_API_FRONTEND_DIST``: the built React app; by default ``frontend/dist``. Served only if it exists.
- ``PI_API_DOCS``: ``true`` serves the OpenAPI document and Swagger UI at ``/api/v1/openapi.json`` and
  ``/api/v1/docs``. Off by default, so in prod ``/api/v1/health`` is the only path open without sign-in (ADR 0001).
  The frontend's contract is its own ``frontend/src/api/openapi.yaml``; turn this on locally to read the live one.

Both sign-in settings are required: without them the app doesn't start, rather than letting everyone in.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from precursorintelligence.common.config import project_root


class ApiSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PI_API_", extra="ignore", frozen=True)

    oauth_client_id: str = Field(min_length=1)
    email_allowlist: str = Field(min_length=1)
    evidence_root: str = Field(default="gs://precursor-intel-mlops-data", min_length=1)
    frontend_dist: Path = Field(default_factory=lambda: project_root() / "frontend" / "dist")
    docs: bool = False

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
