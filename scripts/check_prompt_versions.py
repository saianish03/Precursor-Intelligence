"""J4's version rule (docs/AGENTS_PLAN.md): a PR that raises a prompt's ``version`` in ``configs/prompts/`` must link a
passing llm-eval run in its description.

Run by .github/workflows/prompt-version.yml on every pull request that touches ``configs/prompts/`` (and again when
its description is edited). It reads only git and GitHub's API: it never calls a model. For each prompt file the PR
changes, it compares the ``version`` on the base commit with the one in the PR; a new prompt file starts at its
version and needs no run. When a version went up, the description must contain a link to a run of
``llm-eval.yml`` in this repository, and that run must have finished with success. Which agent and branch the run
evaluated is in its report (the job summary): the reviewer checks it matches.

    PR_BODY="..." GH_TOKEN=... python scripts/check_prompt_versions.py --base <sha> --repo owner/name

Exit 0 when the rule holds, 1 with the reasons when it doesn't.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.request
from collections.abc import Callable, Iterable

PROMPTS = "configs/prompts/"
WORKFLOW = ".github/workflows/llm-eval.yml"
VERSION = re.compile(r"^version:\s*(\d+)\s*(?:#.*)?$", re.MULTILINE)

Fetch = Callable[[str], dict]


def version_of(text: str | None) -> int | None:
    """The top-level ``version`` of a prompt file, or None (no file, or no version: A4's loader refuses that)."""
    if text is None:
        return None
    m = VERSION.search(text)
    return int(m.group(1)) if m else None


def raised(changes: Iterable[tuple[str, str | None, str | None]]) -> list[str]:
    """The prompts whose version went up: ``changes`` is (path, base text, PR text); None is a missing file."""
    out = []
    for path, before, after in changes:
        old, new = version_of(before), version_of(after)
        if old is not None and new is not None and new > old:
            out.append(f"{path}: version {old} -> {new}")
    return out


def run_ids(body: str, repo: str) -> list[int]:
    pattern = rf"https://github\.com/{re.escape(repo)}/actions/runs/(\d+)"
    return [int(i) for i in dict.fromkeys(re.findall(pattern, body or "", flags=re.IGNORECASE))]


def passing_run(ids: Iterable[int], repo: str, fetch: Fetch) -> int | None:
    """The first linked run that is llm-eval.yml in ``repo`` and finished with success."""
    for run_id in ids:
        try:
            run = fetch(f"https://api.github.com/repos/{repo}/actions/runs/{run_id}")
        except Exception:
            continue
        if run.get("path", "").split("@")[0] == WORKFLOW and run.get("conclusion") == "success":
            return run_id
    return None


def check(
    changes: Iterable[tuple[str, str | None, str | None]], body: str, repo: str, fetch: Fetch
) -> list[str]:
    """Why the PR breaks the rule; empty when it holds."""
    bumps = raised(changes)
    if not bumps:
        return []
    ids = run_ids(body, repo)
    if not ids:
        return [
            *bumps,
            f"a prompt version went up: link the passing llm-eval run (https://github.com/{repo}/actions/runs/<id>) "
            "in the PR description (J4)",
        ]
    if passing_run(ids, repo, fetch) is None:
        return [
            *bumps,
            f"none of the linked runs {ids} is a successful run of {WORKFLOW}: link the passing one (J4)",
        ]
    return []


# ----------------------------------------------------------------------------- git and GitHub


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def _show(rev: str, path: str) -> str | None:
    try:
        return _git("show", f"{rev}:{path}")
    except subprocess.CalledProcessError:
        return None


def prompt_changes(base: str) -> list[tuple[str, str | None, str | None]]:
    paths = [
        p
        for p in _git("diff", "--name-only", base, "HEAD", "--", PROMPTS).split()
        if p.endswith(".yaml")
    ]
    return [(p, _show(base, p), _show("HEAD", p)) for p in paths]


def github_fetch(url: str) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json"})
    if token := os.environ.get("GH_TOKEN"):
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=20) as resp:  # noqa: S310 (a fixed https URL)
        return json.load(resp)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--base", required=True, help="the PR's base commit")
    p.add_argument("--repo", required=True, help="owner/name")
    args = p.parse_args(argv)
    problems = check(
        prompt_changes(args.base), os.environ.get("PR_BODY", ""), args.repo, github_fetch
    )
    for line in problems:
        print(f"::error::{line}")
    if not problems:
        print("prompt versions: OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
