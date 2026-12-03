"""J4's version rule (docs/AGENTS_PLAN.md): a PR that raises a prompt's ``version`` in ``configs/prompts/`` must link,
in its description, a passing live llm-eval run of exactly that prompt.

Run by the ``prompt-version`` job of .github/workflows/ci.yml on every pull request (ci-ok needs it, so it blocks the
merge). It reads only git and GitHub's API: it never calls a model. For each prompt file the PR changes, it compares
the ``version`` on the base commit with the one the PR merges; a new prompt file starts at its version and needs no
run. Each prompt whose version went up needs its own linked run that:

- is a run of ``llm-eval.yml`` in this repository, started by hand (``workflow_dispatch``: never the offline dry run
  a pull request starts) on ``dev`` or ``main``, that finished with success. Only those branches' workflow is
  reviewed and can log in as sa-llm-eval; a run started on another branch runs that branch's workflow, which could
  write any report;
- has an ``eval-report-*`` artifact whose JSON report says ``mode: live``, ``passed: true``, ``agent`` = the prompt
  file's name (``configs/prompts/<agent>.yaml``), and ``prompt_sha256`` = the sha256 of the prompt file this PR
  merges, and ``golden_sha256`` = the hash of the agent's golden set (``evals/<agent>/``) the PR merges
  (``golden_sha``), and no ``expectations_unmet`` (a case's ``expect`` the run missed, J1). So the run evaluated this very prompt on this very golden set, and a later edit to either needs a
  new run.

The description is read from GitHub's API, not from the event, so after adding the link a re-run of the job sees it.
A PR can still edit this script or the job; reviewers watch for that.

    GH_TOKEN=... python scripts/check_prompt_versions.py --base <sha> --repo owner/name --pr <number>

Exit 0 when the rule holds, 1 with the reasons when it doesn't.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import urllib.request
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

PROMPTS = "configs/prompts/"
WORKFLOW = ".github/workflows/llm-eval.yml"
REPORT_ARTIFACT = "eval-report-"
EVALS = "evals/"
TRUSTED_BRANCHES = ("dev", "main")
VERSION = re.compile(r"^version:\s*(\d+)\s*(?:#.*)?$", re.MULTILINE)

Fetch = Callable[[str], dict[str, Any]]
"""GET a GitHub API URL, the JSON it returns."""
Download = Callable[[str], bytes]
"""GET a URL's bytes (an artifact's zip)."""


def version_of(text: str | None) -> int | None:
    """The top-level ``version`` of a prompt file, or None (no file, or no version: A4's loader refuses that)."""
    if text is None:
        return None
    m = VERSION.search(text)
    return int(m.group(1)) if m else None


@dataclass(frozen=True)
class Bump:
    path: str
    old: int
    new: int
    sha256: str  # of the prompt file the PR merges

    @property
    def agent(self) -> str:
        return PurePosixPath(self.path).stem

    def __str__(self) -> str:
        return f"{self.path}: version {self.old} -> {self.new}"


def raised(changes: Iterable[tuple[str, str | None, str | None]]) -> list[Bump]:
    """The prompts whose version went up: ``changes`` is (path, base text, PR text); None is a missing file."""
    out = []
    for path, before, after in changes:
        old, new = version_of(before), version_of(after)
        if old is not None and new is not None and new > old:
            assert after is not None
            out.append(Bump(path, old, new, hashlib.sha256(after.encode("utf-8")).hexdigest()))
    return out


def golden_sha(files: Iterable[tuple[str, bytes]]) -> str:
    """One hash of an agent's golden set: every file under ``evals/<agent>/`` (``golden.yaml`` and any recorded data
    beside it) as (path relative to that folder, bytes). The sha256 of one line per file (its path, a NUL, its
    sha256), in path order. agents/eval/harness.py's ``golden_sha`` is the same."""
    h = hashlib.sha256()
    for rel, data in sorted(files):
        h.update(f"{rel}\0{hashlib.sha256(data).hexdigest()}\n".encode())
    return h.hexdigest()


def run_ids(body: str, repo: str) -> list[int]:
    pattern = rf"https://github\.com/{re.escape(repo)}/actions/runs/(\d+)"
    return [int(i) for i in dict.fromkeys(re.findall(pattern, body or "", flags=re.IGNORECASE))]


def run_report(
    run_id: int, repo: str, fetch: Fetch, download: Download
) -> tuple[dict[str, Any] | None, str]:
    """The linked run's eval report, or None and why it doesn't count."""
    api = f"https://api.github.com/repos/{repo}/actions/runs/{run_id}"
    try:
        run = fetch(api)
    except Exception as exc:
        return None, f"run {run_id} can't be read ({exc})"
    if run.get("path", "").split("@")[0] != WORKFLOW:
        return None, f"run {run_id} isn't a run of {WORKFLOW}"
    if run.get("event") != "workflow_dispatch":
        return (
            None,
            f"run {run_id} is the offline dry run ({run.get('event')}), not a live run started by hand",
        )
    if run.get("head_branch") not in TRUSTED_BRANCHES:
        return (
            None,
            f"run {run_id} ran on {run.get('head_branch')}, not dev or main: start it with --ref dev "
            "and pass your branch as -f ref=...",
        )
    if run.get("conclusion") != "success":
        return None, f"run {run_id} didn't succeed ({run.get('conclusion')})"
    try:
        artifacts = fetch(f"{api}/artifacts").get("artifacts", [])
        art = next(a for a in artifacts if a.get("name", "").startswith(REPORT_ARTIFACT))
        if art.get("expired"):
            return None, f"run {run_id}'s report has expired"
        with zipfile.ZipFile(io.BytesIO(download(art["archive_download_url"]))) as z:
            name = next(n for n in z.namelist() if n.endswith(".json"))
            report: dict[str, Any] = json.loads(z.read(name))
            return report, ""
    except StopIteration:
        return None, f"run {run_id} has no eval report"
    except Exception as exc:
        return None, f"run {run_id}'s report can't be read ({exc})"


def report_problem(report: dict[str, Any], bump: Bump, golden: str | None) -> str | None:
    """Why ``report`` doesn't show ``bump``'s prompt passing live on ``golden`` (the golden set's hash the PR
    merges); None when it does."""
    if report.get("mode") != "live":
        return f"its report is a {report.get('mode')} run, not live"
    if report.get("agent") != bump.agent:
        return f"its report is for {report.get('agent')}, not {bump.agent}"
    if report.get("prompt_sha256") != bump.sha256:
        return (
            "its report is for another text of the prompt (the prompt_sha256 differs): run it again"
        )
    if golden is None:
        return f"the PR has no golden set for {bump.agent} ({EVALS}{bump.agent}/)"
    if report.get("golden_sha256") != golden:
        return "its report is for another golden set (the golden_sha256 differs): run it again"
    if unmet := report.get("expectations_unmet"):
        cases = sorted({u.get("id", "?") for u in unmet})
        return f"its report has case expectations not met ({', '.join(cases)})"
    if report.get("passed") is not True:
        return "its report failed"
    return None


def check(
    changes: Iterable[tuple[str, str | None, str | None]],
    body: str,
    repo: str,
    fetch: Fetch,
    download: Download,
    golden: Callable[[str], str | None],
) -> list[str]:
    """Why the PR breaks the rule; empty when it holds. ``golden``: an agent's golden-set hash the PR merges, or
    None when it has none."""
    bumps = raised(changes)
    if not bumps:
        return []
    ids = run_ids(body, repo)
    if not ids:
        return [
            *map(str, bumps),
            f"a prompt version went up: link its passing llm-eval run (https://github.com/{repo}/actions/runs/<id>) "
            "in the PR description (J4)",
        ]
    reports: dict[int, dict[str, Any]] = {}
    why: list[str] = []
    for run_id in ids:
        report, reason = run_report(run_id, repo, fetch, download)
        if report is None:
            why.append(reason)
        else:
            reports[run_id] = report
    problems = []
    for bump in bumps:
        want = golden(bump.agent)
        misses = [
            f"run {i}: {p}" for i, r in reports.items() if (p := report_problem(r, bump, want))
        ]
        if len(misses) == len(reports):
            problems += [
                f"{bump}: no linked run is a passing live llm-eval run of this prompt (J4)",
                *(f"  {line}" for line in why + misses),
            ]
    return problems


# ----------------------------------------------------------------------------- git and GitHub


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def _show(rev: str, path: str) -> str | None:
    try:
        return _git("show", f"{rev}:{path}")
    except subprocess.CalledProcessError:
        return None


def golden_at_head(agent: str) -> str | None:
    folder = f"{EVALS}{agent}/"
    paths = [
        p for p in _git("ls-tree", "-r", "-z", "--name-only", "HEAD", "--", folder).split("\0") if p
    ]
    if not paths:
        return None
    files = [
        (
            p[len(folder) :],
            subprocess.run(["git", "show", f"HEAD:{p}"], capture_output=True, check=True).stdout,
        )
        for p in paths
    ]
    return golden_sha(files)


def prompt_changes(base: str) -> list[tuple[str, str | None, str | None]]:
    paths = [
        p
        for p in _git("diff", "--name-only", base, "HEAD", "--", PROMPTS).split()
        if p.endswith(".yaml")
    ]
    return [(p, _show(base, p), _show("HEAD", p)) for p in paths]


class _DropAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """An artifact's zip redirects to signed storage, which must not get the GitHub token."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            new.remove_header("Authorization")
        return new


_opener = urllib.request.build_opener(_DropAuthOnRedirect)


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json"})
    if token := os.environ.get("GH_TOKEN"):
        req.add_header("Authorization", f"Bearer {token}")
    with _opener.open(req, timeout=60) as resp:  # a fixed https URL
        data: bytes = resp.read()
    return data


def github_fetch(url: str) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(_get(url))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--base", required=True, help="the PR's base commit")
    p.add_argument("--repo", required=True, help="owner/name")
    p.add_argument("--pr", type=int, help="the PR's number: its description is read from the API")
    args = p.parse_args(argv)
    changes = prompt_changes(args.base)
    if not raised(changes):
        print("prompt versions: no version went up")
        return 0
    body = os.environ.get("PR_BODY", "")
    if args.pr is not None:
        body = (
            github_fetch(f"https://api.github.com/repos/{args.repo}/pulls/{args.pr}").get("body")
            or ""
        )
    problems = check(changes, body, args.repo, github_fetch, _get, golden_at_head)
    for line in problems:
        print(f"::error::{line}" if not line.startswith("  ") else line)
    if not problems:
        print("prompt versions: OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
