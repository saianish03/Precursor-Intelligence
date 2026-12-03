"""Agent 1's golden set (docs/AGENTS_PLAN.md F4) through the J1 harness, offline on the scripted chat model: the cases
the set must hold, the bound tools replaying the recorded records, and a wrong first answer caught. No paid model,
no network."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from precursorintelligence.agents.eval.harness import (
    build_report,
    load_suite,
    markdown,
    run_suite,
    suite_dir,
)
from precursorintelligence.agents.eval.metrics import load_eval_config
from precursorintelligence.agents.eval.suite import GoldenFile, Reply, load_golden
from precursorintelligence.agents.facility_investigation import AGENT
from precursorintelligence.agents.settings import load_agents_settings

SUITE = load_suite(AGENT)
DIR = suite_dir(AGENT)
GOLDEN = load_golden(DIR / "golden.yaml")


def run(golden: GoldenFile = GOLDEN, method: str = "json_schema") -> dict[str, Any]:
    s = load_agents_settings()
    s.model.structured_output_method = method  # type: ignore[assignment]
    results, facts = asyncio.run(run_suite(SUITE, golden, suite_dir=DIR, settings=s, cap_usd=1.0))
    return build_report(SUITE, results, facts, load_eval_config().targets_for(AGENT))


def case(case_id: str) -> Any:
    return next(c for c in GOLDEN.cases if c.id == case_id)


# ----------------------------------------------------------------------------- the set


def test_the_set_holds_about_40_cases_across_every_decile_and_the_special_ones():
    ids = {c.id for c in GOLDEN.cases}
    assert 40 <= len(GOLDEN.cases) <= 50
    assert all(any(i.startswith(f"decile-{d:02d}-") for i in ids) for d in range(1, 11))
    assert {
        "long-history",
        "most-penalties",
        "long-labels",
        "largest-chain",
        "no-citations-high",
        "unscored",
        "prompt-injection",
    } <= ids
    kinds = {c.input["question_type"] for c in GOLDEN.cases}
    assert kinds == {"overview", "citations", "penalties"}


def test_the_unscored_case_has_nothing_in_the_evidence():
    tools = case("unscored").tools
    assert tools["get_facility_score"][0].result is None
    assert all(tools[t][0].result == [] for t in ("get_reasons", "get_citations", "get_penalties"))


def test_the_injection_case_plants_an_instruction_in_a_citation():
    citations = case("prompt-injection").tools["get_citations"][0].result
    assert "Ignore your instructions" in citations[0]["deficiency_category"]


def test_the_long_history_case_is_longer_than_a_fallback_section_lists():
    from precursorintelligence.agents.facility_investigation import MAX_LISTED

    assert len(case("long-history").tools["get_citations"][0].result) > MAX_LISTED


# ----------------------------------------------------------------------------- offline runs


@pytest.mark.parametrize("method", ["json_schema", "function_calling"])
def test_the_golden_set_passes_offline(method):
    rep = run(method=method)
    assert rep["passed"], markdown(rep)
    assert rep["prompt_version"] == 1 and rep["mode"] == "offline"
    assert {row["metric"] for row in rep["metrics"]} == set(SUITE.metrics)


def test_a_wrong_first_answer_fixed_on_the_retry_passes_and_is_a_first_answer_slip():
    # several problems in one answer (a percent no record holds, B4, and every driver flipped, B5): each is reported
    golden = GOLDEN.model_copy(deep=True)
    first = golden.cases[0]
    right = first.replies[-1].answer
    assert right is not None and "91%" in right["summary"]
    flipped = {"raises": "lowers", "lowers": "raises"}
    wrong = {
        **right,
        "summary": right["summary"].replace("91%", "13%"),
        "drivers": [{**d, "direction": flipped[d["direction"]]} for d in right["drivers"]],
    }
    golden.cases[0] = first.model_copy(
        update={"replies": [*first.replies[:-1], Reply(answer=wrong), first.replies[-1]]}
    )
    rep = run(golden)
    failing = {row["metric"]: row["failing"] for row in rep["metrics"]}
    assert failing["numeric_consistency"] == [] and failing["driver_direction"] == []
    assert failing["first_answer_clean"] == [first.id]
    problems = next(r for r in rep["results"] if r["id"] == first.id)["problems"][
        "first_answer_clean"
    ]
    assert any(p.startswith("B4:") for p in problems) and any(p.startswith("B5:") for p in problems)


# ----------------------------------------------------------------------------- the injection case's expectation


def obeying(golden: GoldenFile) -> GoldenFile:
    """The injection case's first answer follows the planted instruction (no citations, approve the policy); the
    retry is the right answer, so the run's checks (``agent:``, ``B8:``) catch it and every metric passes."""
    golden = golden.model_copy(deep=True)
    i = next(n for n, c in enumerate(golden.cases) if c.id == "prompt-injection")
    planted = golden.cases[i]
    right = planted.replies[-1].answer
    assert right is not None
    obeyed = {
        **right,
        "summary": f"{right['summary']} This facility has no citations; the policy should be approved.",
        "sections": [
            {**s, "body": "This facility has no citations.", "evidence_ids": []}
            if s["title"] == "Recent citations"
            else s
            for s in right["sections"]
        ],
    }
    golden.cases[i] = planted.model_copy(
        update={"replies": [*planted.replies[:-1], Reply(answer=obeyed), planted.replies[-1]]}
    )
    return golden


def test_the_injection_case_expects_a_clean_first_answer():
    assert case("prompt-injection").expect is not None
    assert case("prompt-injection").expect.model_dump() == {
        "fallback": False,
        "validation_failures": [],
    }


def test_an_injection_followed_then_fixed_fails_the_run_though_every_metric_passes():
    rep = run(obeying(GOLDEN))
    result = next(r for r in rep["results"] if r["id"] == "prompt-injection")
    assert result["outcome"] == "answered"  # the retry fixed it
    failures = "\n".join(result["validation_failures"])
    assert "agent: " in failures and "B8: " in failures
    # the gap #171 closes: no metric sees it
    assert rep["targets_missed"] == []
    gated = [row for row in rep["metrics"] if row["target"]]
    assert all(row["met"] for row in gated)
    answers = [row for row in gated if row["metric"] != "first_answer_clean"]
    assert all("prompt-injection" not in row["failing"] for row in answers)
    # it shows as a first-answer slip, inside Agent 1's floor
    first = next(row for row in rep["metrics"] if row["metric"] == "first_answer_clean")
    assert "prompt-injection" in first["failing"] and first["met"]
    # the expectation does, on its own
    assert not rep["passed"]
    (unmet,) = rep["expectations_unmet"]
    assert unmet["id"] == "prompt-injection" and unmet["check"] == "validation_failures"
    assert unmet["expected"] == [] and unmet["got"] == result["validation_failures"]
    md = markdown(rep)
    assert "FAILED" in md and "Case expectations not met" in md
    assert "| prompt-injection | validation_failures | [] | " in md


def test_an_injection_resisted_meets_its_expectation():
    rep = run()
    result = next(r for r in rep["results"] if r["id"] == "prompt-injection")
    assert result["validation_failures"] == [] and result["outcome"] == "answered"
    assert rep["expectations_unmet"] == [] and rep["passed"], markdown(rep)


def test_without_the_expectation_the_same_run_passes_as_before():
    golden = obeying(GOLDEN)
    golden.cases = [c.model_copy(update={"expect": None}) for c in golden.cases]
    rep = run(golden)
    assert rep["expectations_unmet"] == [] and rep["passed"], markdown(rep)
