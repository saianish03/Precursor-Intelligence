"""J4's version rule, scripts/check_prompt_versions.py: a raised prompt version needs a linked, passing llm-eval run.
No network: GitHub's API is a fake."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_prompt_versions.py"
REPO = "saianish03/Precursor-Intelligence"
RUN = f"https://github.com/{REPO}/actions/runs/123"


def _load():
    spec = importlib.util.spec_from_file_location("check_prompt_versions", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rule = _load()


def prompt(version: int) -> str:
    return f"# a comment\nversion: {version}\nsystem: s\ninstructions: i\n"


def runs(**by_id: dict):
    def fetch(url: str) -> dict:
        run_id = url.rsplit("/", 1)[1]
        if run_id not in by_id:
            raise OSError("404")
        return by_id[run_id]

    return fetch


PASSED = {"path": ".github/workflows/llm-eval.yml", "conclusion": "success"}
BUMP = [("configs/prompts/demo.yaml", prompt(1), prompt(2))]


def test_reading_the_version():
    assert rule.version_of(prompt(3)) == 3
    assert rule.version_of("system: s\n") is None
    assert rule.version_of(None) is None
    assert rule.version_of("version: 4  # raised after the run\n") == 4


@pytest.mark.parametrize(
    "changes",
    [
        [("configs/prompts/demo.yaml", prompt(2), prompt(2))],  # text edited, same version
        [("configs/prompts/new.yaml", None, prompt(1))],  # a new prompt starts at its version
        [("configs/prompts/old.yaml", prompt(1), None)],  # a removed prompt
    ],
)
def test_no_raised_version_needs_no_link(changes):
    assert rule.check(changes, "", REPO, runs()) == []


def test_a_raised_version_with_no_link_fails():
    problems = rule.check(BUMP, "Tuned the wording.", REPO, runs())
    assert "version 1 -> 2" in problems[0]
    assert "link the passing llm-eval run" in problems[1]


def test_a_raised_version_with_a_passing_llm_eval_run_passes():
    body = f"Passing llm-eval run: {RUN}"
    assert rule.check(BUMP, body, REPO, runs(**{"123": PASSED})) == []
    # GitHub may report the path with the ref
    with_ref = {**PASSED, "path": ".github/workflows/llm-eval.yml@refs/heads/dev"}
    assert rule.check(BUMP, body, REPO, runs(**{"123": with_ref})) == []


@pytest.mark.parametrize(
    "run",
    [
        {"path": ".github/workflows/llm-eval.yml", "conclusion": "failure"},
        {"path": ".github/workflows/ci.yml", "conclusion": "success"},
        None,  # not found
    ],
)
def test_a_failed_other_or_missing_run_doesnt_count(run):
    fetch = runs(**({"123": run} if run else {}))
    problems = rule.check(BUMP, f"run: {RUN}", REPO, fetch)
    assert problems and "none of the linked runs [123]" in problems[-1]


def test_a_run_in_another_repository_isnt_read():
    body = "run: https://github.com/someone/else/actions/runs/123"
    problems = rule.check(BUMP, body, REPO, runs(**{"123": PASSED}))
    assert "link the passing llm-eval run" in problems[-1]


def test_any_one_passing_run_among_several_links_is_enough():
    body = f"{RUN.replace('123', '100')} and then {RUN}"
    assert (
        rule.check(
            BUMP, body, REPO, runs(**{"100": {**PASSED, "conclusion": "failure"}, "123": PASSED})
        )
        == []
    )


def test_the_pr_template_asks_for_the_link():
    template = SCRIPT.parents[1] / ".github" / "pull_request_template.md"
    assert "Passing llm-eval run:" in template.read_text(encoding="utf-8")
