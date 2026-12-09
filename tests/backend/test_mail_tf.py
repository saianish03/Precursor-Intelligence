"""How the API sends email (infra/terraform/envs/prod/main.tf, var.api_mail_provider): Gmail until Resend is set up, and
with Resend, from the domain the emails link to. These tests read the .tf files as text."""

from __future__ import annotations

import re
from pathlib import Path

from backend.app.welcome import SITE

ROOT = Path(__file__).resolve().parents[2]
PROD = ROOT / "infra/terraform/envs/prod"
MAIN = (PROD / "main.tf").read_text(encoding="utf-8")
VARS = (PROD / "variables.tf").read_text(encoding="utf-8")


def test_gmail_until_the_resend_key_has_a_version() -> None:
    # resend before api-mail-key has a version would stop every new revision from starting
    block = re.search(r'variable "api_mail_provider" \{(.*?)\n\}', VARS, re.S)
    assert block and re.search(r'default\s*=\s*"gmail"', block.group(1))


def test_resend_sends_from_the_domain_the_links_go_to() -> None:
    sender = re.search(r'PI_API_MAIL_FROM\s*=\s*"[^@"]+@([^"]+)"', MAIN)
    assert sender, "PI_API_MAIL_FROM"
    assert (
        f"https://{sender.group(1)}" == SITE
    )  # a sender unlike the links is what Microsoft 365 quarantined
    assert re.search(r'PI_API_MAIL_HOST\s*=\s*"smtp\.resend\.com"', MAIN)


def test_the_api_can_read_every_mail_secret_either_way() -> None:
    grants = re.search(
        r'resource "google_secret_manager_secret_iam_member" "api_reads_mail" \{(.*?)\n\}',
        MAIN,
        re.S,
    )
    assert grants
    # as the map's keys: renaming one would recreate a live grant (the names also appear inside the vm[...] values)
    for secret in ("alert-smtp-user", "smtp-password", "api-mail-key"):
        assert re.search(rf"^\s*{re.escape(secret)}\s*=", grants.group(1), re.M), secret
