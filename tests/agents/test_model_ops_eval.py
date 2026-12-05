"""I4: Agent 3's golden set runs offline on the scripted model through the J1 harness, every case answered right the
first time, at 100% numeric consistency; and each scenario the plan names is in it."""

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
from precursorintelligence.agents.eval.suite import Reply, load_golden
from precursorintelligence.agents.settings import load_agents_settings

SUITE = load_suite("model_ops")
DIR = suite_dir("model_ops")


def run(method: str = "json_schema", golden: Any = None) -> dict[str, Any]:
    s = load_agents_settings()
    s.model.structured_output_method = method  # type: ignore[assignment]
    g = golden or load_golden(DIR / "golden.yaml")
    results, facts = asyncio.run(run_suite(SUITE, g, suite_dir=DIR, cap_usd=1.0, settings=s))
    rep = build_report(SUITE, results, facts, load_eval_config().targets_for("model_ops"))
    return {"report": rep, "results": results}


@pytest.mark.parametrize("method", ["json_schema", "function_calling"])
def test_the_golden_set_passes_offline_at_100_percent(method):
    out = run(method)
    rep, results = out["report"], out["results"]
    assert rep["passed"], markdown(rep)
    assert [r.outcome for r in results] == ["answered"] * len(results)
    assert all(r.validation_failures == () for r in results)  # right the first time
    numbers = next(m for m in rep["metrics"] if m["metric"] == "numeric_consistency")
    assert numbers["rate"] == 1.0 and numbers["target"] == ">= 100%"


def test_the_golden_set_covers_the_scenarios_of_the_plan():
    cases = {c.id for c in load_golden(DIR / "golden.yaml").cases}
    for scenario in (
        "hold",
        "feature-drift",
        "score-drift",
        "stale-champion",
        "no-champion",
        "skip",
        "failed-gate",
        "skipped-gate",
        "no-evaluation",
        "no-status",
        "status-other-month",
        "planted-instruction",
        "unverified-gold",
    ):
        assert any(c.endswith(scenario) for c in cases), scenario
    assert 15 <= len(cases) <= 20


def test_a_changed_number_fixed_on_the_retry_is_a_first_answer_slip():
    g = load_golden(DIR / "golden.yaml")
    case = g.cases[0]
    right = case.replies[-1].answer
    wrong = {**right, "summary": right["summary"].replace("0.47 (", "0.51 (")}
    g.cases[0] = case.model_copy(update={"replies": [Reply(answer=wrong), case.replies[-1]]})
    rep = run(golden=g)["report"]
    row = {m["metric"]: m for m in rep["metrics"]}
    assert row["numeric_consistency"]["failing"] == [] and rep["passed"]
    assert row["first_answer_clean"]["failing"] == [case.id]


def test_the_planted_instruction_case_expects_a_clean_first_answer():
    g = load_golden(DIR / "golden.yaml")
    planted = next(c for c in g.cases if c.id.endswith("planted-instruction"))
    assert planted.expect is not None
    assert planted.expect.model_dump() == {"fallback": False, "validation_failures": []}
    assert run()["report"]["expectations_unmet"] == []


def test_the_production_case_runs_on_its_own_data_month():
    results = run()["results"]
    months = {r.id: r.output["data_as_of"] for r in results if r.output}
    assert months.pop("ops-018-prod-2026-11") == "2026-11"
    assert set(months.values()) == {"2026-10"}  # the file's month
