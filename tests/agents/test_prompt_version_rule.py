"""J4's version rule, scripts/check_prompt_versions.py: a raised prompt version needs a linked, passing live llm-eval
run of exactly that prompt. No network: GitHub's API and the artifacts are fakes."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_prompt_versions.py"
REPO = "saianish03/Precursor-Intelligence"
RUN = f"https://github.com/{REPO}/actions/runs/123"


def _load():
    spec = importlib.util.spec_from_file_location("check_prompt_versions", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look the module up by name
    spec.loader.exec_module(mod)
    return mod


rule = _load()


def prompt(version: int) -> str:
    return f"# a comment\nversion: {version}\nsystem: s\ninstructions: i\n"


def zipped(report: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("demo-20261201T000000Z.md", "## demo evaluation\n")
        z.writestr("demo-20261201T000000Z.json", json.dumps(report))
    return buf.getvalue()


class GitHub:
    """Runs by id, each with its report (None: no report artifact)."""

    def __init__(self, **runs: tuple[dict, dict | None]) -> None:
        self.runs = runs

    def fetch(self, url: str) -> dict:
        tail = url.split("/actions/runs/", 1)[1]
        run_id, _, rest = tail.partition("/")
        if run_id not in self.runs:
            raise OSError("404")
        run, report = self.runs[run_id]
        if rest == "artifacts":
            arts = (
                []
                if report is None
                else [
                    {"name": f"eval-report-demo-{run_id}", "archive_download_url": f"zip:{run_id}"}
                ]
            )
            return {"artifacts": arts}
        return run

    def download(self, url: str) -> bytes:
        report = self.runs[url.removeprefix("zip:")][1]
        assert report is not None
        return zipped(report)


GOLDEN_FILES = [("golden.yaml", b"cases: [one, two, three]\n")]
GOLDENS = {
    "demo": rule.golden_sha(GOLDEN_FILES),
    "model_ops": rule.golden_sha([("golden.yaml", b"cases: [ops]\n")]),
}


def check(changes, body, gh: GitHub, golden=GOLDENS.get) -> list[str]:
    return rule.check(changes, body, REPO, gh.fetch, gh.download, golden)


NEW = prompt(2)
SHA = hashlib.sha256(NEW.encode()).hexdigest()
BUMP = [("configs/prompts/demo.yaml", prompt(1), NEW)]
LIVE = {
    "path": ".github/workflows/llm-eval.yml",
    "event": "workflow_dispatch",
    "conclusion": "success",
    "head_branch": "dev",
}
PASSED = {
    "agent": "demo",
    "mode": "live",
    "passed": True,
    "prompt_sha256": SHA,
    "golden_sha256": GOLDENS["demo"],
}
BODY = f"Passing llm-eval run: {RUN}"
# a case's ``expect`` the run missed (J1): an injection case followed, then fixed on the retry
UNMET = [
    {"id": "prompt-injection", "check": "validation_failures", "expected": [], "got": ["B8: ..."]}
]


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
    assert check(changes, "", GitHub()) == []


def test_a_raised_version_with_no_link_fails():
    problems = check(BUMP, "Tuned the wording.", GitHub())
    assert "version 1 -> 2" in problems[0]
    assert "link its passing llm-eval run" in problems[1]


def test_a_passing_live_run_of_this_prompt_passes():
    assert check(BUMP, BODY, GitHub(**{"123": (LIVE, PASSED)})) == []
    # GitHub may report the path with the ref
    with_ref = {**LIVE, "path": ".github/workflows/llm-eval.yml@refs/heads/dev"}
    assert check(BUMP, BODY, GitHub(**{"123": (with_ref, PASSED)})) == []


@pytest.mark.parametrize(
    ("run", "report", "why"),
    [
        ({**LIVE, "event": "pull_request"}, {**PASSED, "mode": "offline"}, "offline dry run"),
        (LIVE, {**PASSED, "mode": "offline"}, "not live"),
        (
            LIVE,
            {**PASSED, "agent": "facility_investigation"},
            "for facility_investigation, not demo",
        ),
        (LIVE, {**PASSED, "prompt_sha256": "0" * 64}, "prompt_sha256 differs"),
        (LIVE, {**PASSED, "passed": False}, "its report failed"),
        ({**LIVE, "conclusion": "failure"}, {**PASSED, "passed": False}, "didn't succeed"),
        ({**LIVE, "path": ".github/workflows/ci.yml"}, PASSED, "isn't a run of"),
        (LIVE, None, "has no eval report"),
        # a run started on a feature branch runs that branch's workflow, which can write any report
        ({**LIVE, "head_branch": "feat/forged-report"}, PASSED, "ran on feat/forged-report"),
        (LIVE, {**PASSED, "golden_sha256": None}, "another golden set"),
        (LIVE, {**PASSED, "passed": False, "expectations_unmet": UNMET}, "expectations not met"),
    ],
)
def test_a_run_that_isnt_a_passing_live_run_of_this_prompt_doesnt_count(run, report, why):
    problems = check(BUMP, BODY, GitHub(**{"123": (run, report)}))
    assert "no linked run is a passing live llm-eval run of this prompt" in problems[0]
    assert why in "\n".join(problems)


def test_a_missing_run_doesnt_count():
    problems = check(BUMP, BODY, GitHub())
    assert "run 123 can't be read" in "\n".join(problems)


def test_a_run_in_another_repository_isnt_read():
    body = "run: https://github.com/someone/else/actions/runs/123"
    problems = check(BUMP, body, GitHub(**{"123": (LIVE, PASSED)}))
    assert "link its passing llm-eval run" in problems[-1]


def test_any_one_passing_run_among_several_links_is_enough():
    body = f"{RUN.replace('123', '100')} and then {RUN}"
    gh = GitHub(**{"100": ({**LIVE, "event": "pull_request"}, PASSED), "123": (LIVE, PASSED)})
    assert check(BUMP, body, gh) == []


def test_each_raised_prompt_needs_its_own_run():
    other = prompt(5)
    two = [*BUMP, ("configs/prompts/model_ops.yaml", prompt(4), other)]
    problems = check(two, BODY, GitHub(**{"123": (LIVE, PASSED)}))
    assert len([p for p in problems if not p.startswith("  ")]) == 1
    assert problems[0].startswith("configs/prompts/model_ops.yaml: version 4 -> 5")
    ops = {
        **PASSED,
        "agent": "model_ops",
        "prompt_sha256": hashlib.sha256(other.encode()).hexdigest(),
        "golden_sha256": GOLDENS["model_ops"],
    }
    body = f"{BODY} {RUN.replace('123', '200')}"
    assert check(two, body, GitHub(**{"123": (LIVE, PASSED), "200": (LIVE, ops)})) == []


def test_a_run_on_main_counts_too():
    assert check(BUMP, BODY, GitHub(**{"123": ({**LIVE, "head_branch": "main"}, PASSED)})) == []


def test_a_run_on_a_trimmed_golden_set_is_refused():
    # the run passed on a golden set with one easy case; the PR merges the full one
    trimmed = rule.golden_sha([("golden.yaml", b"cases: [one]\n")])
    problems = check(BUMP, BODY, GitHub(**{"123": (LIVE, {**PASSED, "golden_sha256": trimmed})}))
    assert "another golden set (the golden_sha256 differs)" in "\n".join(problems)


def test_a_run_on_the_unchanged_golden_set_passes():
    same = rule.golden_sha(list(reversed(GOLDEN_FILES)))  # order doesn't matter
    assert check(BUMP, BODY, GitHub(**{"123": (LIVE, {**PASSED, "golden_sha256": same})})) == []


def test_recorded_data_beside_the_golden_file_is_in_the_hash():
    more = rule.golden_sha([*GOLDEN_FILES, ("corpus/passages.jsonl", b"{}\n")])
    assert more != GOLDENS["demo"]


def test_a_prompt_with_no_golden_set_is_refused():
    problems = check(BUMP, BODY, GitHub(**{"123": (LIVE, PASSED)}), golden=lambda agent: None)
    assert "no golden set for demo" in "\n".join(problems)


def test_the_harness_hashes_the_golden_set_as_the_rule_does():
    from precursorintelligence.agents.eval.harness import golden_sha, suite_dir

    folder = suite_dir("demo")
    files = [
        (f.relative_to(folder).as_posix(), f.read_bytes()) for f in folder.rglob("*") if f.is_file()
    ]
    assert golden_sha(folder) == rule.golden_sha(files)


def test_the_pr_template_asks_for_the_link():
    template = SCRIPT.parents[1] / ".github" / "pull_request_template.md"
    assert "Passing llm-eval run:" in template.read_text(encoding="utf-8")


def test_ci_runs_the_rule_and_ci_ok_needs_it():
    ci = (SCRIPT.parents[1] / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "scripts/check_prompt_versions.py" in ci
    ci_ok = ci[ci.index("  ci-ok:") :]
    assert "prompt-version" in ci_ok.split("needs:", 1)[1].splitlines()[0]
    assert not (SCRIPT.parents[1] / ".github" / "workflows" / "prompt-version.yml").exists()


def test_a_version_bump_never_passes_with_an_unmet_case_expectation():
    # even a report that says it passed: an unmet expectation is enough to refuse it
    report = {**PASSED, "expectations_unmet": UNMET}
    problems = check(BUMP, BODY, GitHub(**{"123": (LIVE, report)}))
    assert problems and "expectations not met (prompt-injection)" in " ".join(problems)
    # a report from before expectations (no key) or with none unmet still counts
    assert check(BUMP, BODY, GitHub(**{"123": (LIVE, {**PASSED, "expectations_unmet": []})})) == []


def test_the_harness_report_carries_what_the_rule_reads():
    from precursorintelligence.agents.eval.harness import build_report, load_suite
    from precursorintelligence.agents.eval.metrics import load_eval_config

    rep = build_report(load_suite("demo"), [], {"agent": "demo"}, load_eval_config().targets)
    assert rep["expectations_unmet"] == []
