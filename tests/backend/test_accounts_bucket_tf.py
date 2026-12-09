"""The password accounts bucket (infra/terraform/envs/prod/main.tf): it never deletes objects on its own, only sa-api
may read them (a whole-bucket policy, so GCS's default bindings don't let project Viewers read hashes), and the API is
told its name. A lifecycle rule would silently delete every user's password. These tests read the .tf files as text."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROD = ROOT / "infra/terraform/envs/prod"
TF = "\n".join(p.read_text(encoding="utf-8") for p in sorted(PROD.glob("*.tf")))
MODULE_VARS = (ROOT / "infra/terraform/modules/gcs/variables.tf").read_text(encoding="utf-8")


def _block(text: str, header: str) -> str:
    match = re.search(re.escape(header) + r"\s*\{(.*?)\n\}", text, re.S)
    assert match, header
    return match.group(1)


def test_accounts_bucket_never_expires_objects() -> None:
    block = _block(TF, 'module "accounts_bucket"')
    assert "delete_after_days" not in block and "expire_prefixes" not in block
    # nor by default: a module default that turned a rule on would reach this bucket too
    assert re.search(r"default\s*=\s*null", _block(MODULE_VARS, 'variable "delete_after_days"'))
    assert re.search(r"default\s*=\s*\[\]", _block(MODULE_VARS, 'variable "expire_prefixes"'))


def test_only_the_api_reads_the_accounts_objects() -> None:
    policy = _block(TF, 'data "google_iam_policy" "accounts_bucket"')
    bindings = {
        role: set(re.findall(r'"([^"]+)"', members))
        for role, members in re.findall(
            r'role\s*=\s*"([^"]+)"\s*\n\s*members\s*=\s*\[([^\]]*)\]', policy
        )
    }
    assert bindings == {
        "roles/storage.objectUser": {"serviceAccount:${google_service_account.api.email}"},
        "roles/storage.legacyBucketOwner": {
            "projectOwner:${var.project_id}",
            "projectEditor:${var.project_id}",
        },
        # buckets.get and buckets.list only: no object list, whose names would show who has an account
        "roles/storage.bucketViewer": {"projectViewer:${var.project_id}"},
    }
    assert re.search(r"policy_data\s*=\s*data\.google_iam_policy\.accounts_bucket\.policy_data", TF)
    # no other grant on the bucket: a member resource beside an authoritative policy would fight it
    assert len(re.findall(r"bucket\s*=\s*module\.accounts_bucket\.name", TF)) == 1


def test_api_is_told_the_accounts_bucket() -> None:
    assert re.search(
        r'name\s*=\s*"PI_API_ACCOUNTS_BUCKET"\s*\n\s*value\s*=\s*module\.accounts_bucket\.name', TF
    )
