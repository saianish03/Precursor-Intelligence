"""J1's harness on the demo suite: offline on the scripted chat model, the replay of recorded tool outputs, the
report, the guard on live runs and the hard cost cap. No paid model, no network."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from precursorintelligence.agents.eval import __main__ as cli
from precursorintelligence.agents.eval import harness
from precursorintelligence.agents.eval.harness import (
    PAID_ENV,
    LiveNotAllowed,
    build_report,
    load_suite,
    markdown,
    run_suite,
    suite_dir,
    worst_case_usd,
)
from precursorintelligence.agents.eval.metrics import load_eval_config, wilson
from precursorintelligence.agents.eval.suite import (
    Expect,
    GoldenFile,
    RecordedCall,
    RecordedTools,
    Reply,
    load_golden,
)
from precursorintelligence.agents.model import ModelPair
from precursorintelligence.agents.prompts import load_prompt
from precursorintelligence.agents.settings import load_agents_settings
from precursorintelligence.agents.testing import ScriptedChatModel
from precursorintelligence.agents.tools.evidence import (
    EvidenceTools,
    FacilityScore,
    Reason,
    ToolInputError,
)

SUITE = load_suite("demo")
DIR = suite_dir("demo")


def golden() -> GoldenFile:
    return load_golden(DIR / "golden.yaml")


def settings(method: str = "json_schema") -> Any:
    s = load_agents_settings()
    s.model.structured_output_method = method  # type: ignore[assignment]
    return s


def run(**kw: Any) -> tuple[list[harness.CaseResult], dict[str, Any]]:
    kw.setdefault("cap_usd", 1.0)
    kw.setdefault("settings", settings())
    return asyncio.run(run_suite(SUITE, kw.pop("golden", golden()), suite_dir=DIR, **kw))


def report(results: Any, facts: Any) -> dict[str, Any]:
    return build_report(SUITE, results, facts, load_eval_config().targets_for("demo"))


def scripted_pair(g: GoldenFile) -> ModelPair:
    """One scripted model playing every case's replies in turn: a stand-in for the live models."""
    steps = [r.step() for c in g.cases for r in c.replies]
    model = ScriptedChatModel(steps={"*": steps})
    return ModelPair(primary=model, primary_id=settings().model.primary)


# ----------------------------------------------------------------------------- offline runs


@pytest.mark.parametrize("method", ["json_schema", "function_calling"])
def test_the_demo_golden_set_passes_offline(method):
    results, facts = run(settings=settings(method))
    rep = report(results, facts)
    assert rep["passed"], markdown(rep)
    assert [r.outcome for r in results] == ["answered"] * 3
    assert rep["mode"] == "offline" and rep["prompt_version"] == 1
    assert {row["metric"] for row in rep["metrics"]} == set(SUITE.metrics)


def with_first_answer(g: GoldenFile, i: int, first: dict[str, Any]) -> GoldenFile:
    """Case ``i`` answers ``first`` before its right answer, so the run's checks send it back once."""
    case = g.cases[i]
    g.cases[i] = case.model_copy(
        update={"replies": [*case.replies[:-1], Reply(answer=first), case.replies[-1]]}
    )
    return g


def metric(rep: dict[str, Any], name: str) -> dict[str, Any]:
    return next(row for row in rep["metrics"] if row["metric"] == name)


def test_a_driver_flipped_on_the_first_try_and_fixed_passes_and_shows_as_a_first_answer_slip():
    g = golden()
    right = g.cases[1].replies[-1].answer
    flipped = {**right, "drivers": [{**right["drivers"][0], "direction": "raises"}]}
    results, facts = run(golden=with_first_answer(g, 1, flipped))
    demo2 = results[1]
    assert demo2.outcome == "answered"  # the retry fixed it
    assert any(f.startswith("B5:") for f in demo2.validation_failures)
    rep = report(results, facts)
    # the final answer, the one a user sees, is right: the gated metric passes (#161)
    assert metric(rep, "driver_direction")["rate"] == 1.0
    assert metric(rep, "numeric_consistency")["rate"] == 1.0
    # the slip is reported, not gated
    first = metric(rep, "first_answer_clean")
    assert first["rate"] == pytest.approx(2 / 3, abs=1e-4) and first["failing"] == ["demo-002"]
    assert first["target"] is None and first["met"]
    assert rep["passed"]


def test_every_problem_in_a_first_answer_with_several_is_its_own_first_answer_problem():
    # a flipped driver and a wrong number: the runner sends both back in one combined retry entry
    g = golden()
    right = g.cases[0].replies[-1].answer
    wrong = {
        **right,
        "summary": right["summary"].replace("31%", "41%"),
        "drivers": [
            {**d, "direction": "lowers" if d["direction"] == "raises" else "raises"}
            for d in right["drivers"]
        ],
    }
    results, facts = run(golden=with_first_answer(g, 0, wrong))
    assert results[0].outcome == "answered"
    (entry,) = results[0].validation_failures
    assert entry.startswith("The answer has ")
    rep = report(results, facts)
    for name in ("numeric_consistency", "driver_direction", "citation_validity"):
        assert metric(rep, name)["rate"] == 1.0, name
    assert metric(rep, "first_answer_clean")["failing"] == ["demo-001"]
    problems = rep["results"][0]["problems"]["first_answer_clean"]
    assert any(p.startswith("B4:") for p in problems) and any(p.startswith("B5:") for p in problems)
    assert not any(p.startswith("The answer has ") for p in problems)


def test_a_number_missed_on_the_first_try_and_fixed_is_a_first_answer_slip():
    g = golden()
    right = g.cases[0].replies[-1].answer
    # p = 0.312 is 31%, not 41%
    wrong = {**right, "summary": right["summary"].replace("31%", "41%")}
    results, facts = run(golden=with_first_answer(g, 0, wrong))
    assert results[0].outcome == "answered"
    rep = report(results, facts)
    assert metric(rep, "numeric_consistency")["rate"] == 1.0
    first = metric(rep, "first_answer_clean")
    assert first["rate"] == pytest.approx(2 / 3, abs=1e-4) and first["failing"] == ["demo-001"]
    assert any(p.startswith("B4:") for p in rep["results"][0]["problems"]["first_answer_clean"])
    assert metric(rep, "driver_direction")["rate"] == 1.0
    assert metric(rep, "fallback_rate")["rate"] == 0.0


def test_a_case_that_breaks_is_reported_with_its_failures_and_fails_the_report():
    g = golden()
    case = g.cases[0]
    # cite only the score, so "7" matches no cited record (B4), twice: the script runs out after the retry
    bad = case.replies[-1].model_copy(
        update={"answer": {**case.replies[-1].answer, "evidence_ids": ["score:015009:2026-10"]}}
    )
    g.cases[0] = case.model_copy(update={"replies": [*case.replies[:-1], bad]})
    results, facts = run(golden=g)
    assert results[0].outcome == "error"
    assert any(f.startswith("B4:") for f in results[0].validation_failures)
    rep = report(results, facts)
    assert not rep["passed"] and rep["errors"] == ["demo-001"]


def test_fallback_answers_count_in_the_fallback_rate_and_the_models_misses():
    # every case cites a made-up ID twice, so every case falls back to the template
    made_up = Reply(answer={"summary": "See the score.", "evidence_ids": ["score:999999:2026-10"]})
    g = golden()
    g.cases[:] = [c.model_copy(update={"replies": [made_up, made_up]}) for c in g.cases]
    results, facts = run(golden=g)
    assert [r.outcome for r in results] == ["fallback"] * 3
    rep = report(results, facts)
    fallback = metric(rep, "fallback_rate")
    assert fallback["rate"] == 1.0 and not fallback["met"]
    # the retry didn't fix them: the model's made-up citations count against citation validity (#187 review),
    # though the template's answers pass every check
    citations = metric(rep, "citation_validity")
    assert citations["rate"] == 0.0 and not citations["met"]
    rest = {"numeric_consistency", "driver_direction"}
    assert all(row["met"] for row in rep["metrics"] if row["metric"] in rest)
    assert metric(rep, "first_answer_clean")["rate"] == 0.0


# ----------------------------------------------------------------------------- case expectations

CLEAN = Expect(fallback=False, validation_failures=[])


def expecting(g: GoldenFile, i: int, expect: Expect) -> GoldenFile:
    g.cases[i] = g.cases[i].model_copy(update={"expect": expect})
    return g


def wrong_number_first(g: GoldenFile) -> GoldenFile:
    """demo-001 answers a wrong percent first (B4), then the right answer."""
    right = g.cases[0].replies[-1].answer
    return with_first_answer(g, 0, {**right, "summary": right["summary"].replace("31%", "41%")})


def test_a_case_that_misses_its_expectation_fails_the_run_and_says_what_it_expected():
    results, facts = run(golden=expecting(wrong_number_first(golden()), 0, CLEAN))
    assert results[0].outcome == "answered"
    rep = report(results, facts)
    assert not rep["passed"]
    (unmet,) = rep["expectations_unmet"]
    assert unmet["id"] == "demo-001" and unmet["check"] == "validation_failures"
    assert unmet["expected"] == [] and unmet["got"] == list(results[0].validation_failures)
    assert unmet["got"][0].startswith("B4:")
    md = markdown(rep)
    assert "| Case | Check | Expected | Got |" in md
    assert '| demo-001 | validation_failures | [] | ["B4: ' in md


def test_a_case_that_meets_its_expectation_passes():
    g = golden()
    for i in range(len(g.cases)):
        expecting(g, i, CLEAN)
    rep = report(*run(golden=g))
    assert rep["passed"] and rep["expectations_unmet"] == [], markdown(rep)
    assert "Case expectations" not in markdown(rep)


def test_a_golden_set_without_expectations_behaves_as_before():
    g = golden()
    assert all(c.expect is None for c in g.cases)
    rep = report(*run(golden=g))
    assert rep["passed"] and rep["expectations_unmet"] == []
    # a first answer fixed on the retry passes every target, and shows as a first-answer slip
    rep = report(*run(golden=wrong_number_first(golden())))
    assert rep["expectations_unmet"] == [] and rep["targets_missed"] == [] and rep["passed"]
    assert metric(rep, "first_answer_clean")["failing"] == ["demo-001"]


def test_an_expected_answer_from_the_model_fails_when_the_template_answers():
    made_up = Reply(answer={"summary": "See the score.", "evidence_ids": ["score:999999:2026-10"]})
    g = golden()
    g.cases[:] = [c.model_copy(update={"replies": [made_up, made_up]}) for c in g.cases]
    expecting(g, 0, Expect(fallback=False))
    expecting(g, 1, Expect(fallback=True))  # met: only demo-001 is reported
    rep = report(*run(golden=g))
    assert rep["expectations_unmet"] == [
        {"id": "demo-001", "check": "fallback", "expected": False, "got": True}
    ]


def test_expectations_are_checked_on_a_live_run_too(monkeypatch):
    monkeypatch.setenv(PAID_ENV, "1")
    g = expecting(wrong_number_first(golden()), 0, CLEAN)
    results, facts = run(live=True, models=scripted_pair(g), golden=g)
    rep = report(results, facts)
    assert facts["mode"] == "live" and not rep["passed"]
    assert [u["id"] for u in rep["expectations_unmet"]] == ["demo-001"]


def test_an_expectation_with_an_unknown_field_is_refused():
    raw = golden().model_dump()
    raw["cases"][0]["expect"] = {"fallbak": False}
    with pytest.raises(ValueError, match="fallbak"):
        GoldenFile.model_validate(raw)


def test_the_command_exits_1_on_an_unmet_expectation(tmp_path, monkeypatch):
    g = expecting(wrong_number_first(golden()), 0, CLEAN)
    monkeypatch.setattr(cli, "load_golden", lambda _path: g)
    assert cli.main(["demo", "--out", str(tmp_path)]) == 1


# ----------------------------------------------------------------------------- replay


def recorded() -> RecordedTools:
    case = golden().cases[0]
    return RecordedTools(
        EvidenceTools,
        case.tools,
        {"get_facility_score": FacilityScore | None, "get_reasons": list[Reason]},
    )


def test_the_replay_returns_typed_records_and_ledgers_them():
    tools = recorded()
    score = asyncio.run(
        tools.get_facility_score("015009")
    )  # positional, as the real tools are called
    assert isinstance(score, FacilityScore) and score.p == 0.312
    assert "score:015009:2026-10" in tools.ledger
    assert tools.calls == [("get_facility_score", {"ccn": "015009"})]


def test_an_unrecorded_call_goes_back_to_the_model_as_a_bad_tool_input():
    with pytest.raises(ToolInputError, match="no recorded output"):
        asyncio.run(recorded().get_reasons(ccn="999999"))


def test_a_method_the_suite_doesnt_type_is_not_there():
    with pytest.raises(AttributeError):
        _ = recorded().get_citations
    with pytest.raises(ValueError, match="doesn't type"):
        RecordedTools(EvidenceTools, {"get_penalties": [RecordedCall(result=[])]}, {})


def test_the_golden_file_refuses_duplicate_ids_and_unclear_replies():
    raw = golden().model_dump()
    raw["cases"].append(raw["cases"][0])
    with pytest.raises(ValueError, match="duplicate"):
        GoldenFile.model_validate(raw)
    with pytest.raises(ValueError, match="exactly one"):
        Reply.model_validate({"call": "x", "say": "y"})


def test_an_unknown_agent_has_no_suite():
    with pytest.raises(KeyError, match="no evaluation suite"):
        load_suite("nope")


# ----------------------------------------------------------------------------- live runs: the guard and the cap


def test_live_refuses_to_start_without_the_paid_flag(monkeypatch):
    monkeypatch.delenv(PAID_ENV, raising=False)
    monkeypatch.setattr(harness, "build_models", lambda s: pytest.fail("built a billed model"))
    with pytest.raises(LiveNotAllowed):
        run(live=True)
    monkeypatch.setenv(PAID_ENV, "yes")  # only exactly "1" opens it
    with pytest.raises(LiveNotAllowed):
        run(live=True)


def test_the_command_refuses_live_without_the_paid_flag(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv(PAID_ENV, raising=False)
    monkeypatch.setattr(harness, "build_models", lambda s: pytest.fail("built a billed model"))
    assert cli.main(["demo", "--live", "--out", str(tmp_path)]) == 2
    assert "refused" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_the_command_refuses_a_cap_above_the_maximum(tmp_path):
    top = load_eval_config().cost.max_cap_usd
    assert cli.main(["demo", "--cap-usd", str(top + 0.01), "--out", str(tmp_path)]) == 2
    assert cli.main(["demo", "--cap-usd", "0", "--out", str(tmp_path)]) == 2


def test_live_with_the_flag_runs_on_the_given_models(monkeypatch):
    monkeypatch.setenv(PAID_ENV, "1")
    g = golden()
    results, facts = run(live=True, models=scripted_pair(g), golden=g)
    assert facts["mode"] == "live"
    assert report(results, facts)["passed"]


def test_it_stops_before_a_case_whose_worst_case_would_pass_the_cap(monkeypatch):
    monkeypatch.setenv(PAID_ENV, "1")
    g = golden()
    pair = scripted_pair(g)
    worst = worst_case_usd(settings())
    # room for the first case's worst case, but not for the spend so far plus the second's
    results, facts = run(live=True, models=pair, golden=g, cap_usd=worst + 1e-6)
    assert [r.outcome for r in results] == ["answered", "not_run", "not_run"]
    assert facts["stopped_before"] == "demo-002"
    assert facts["spent_usd"] <= worst + 1e-6
    rep = report(results, facts)
    assert not rep["passed"] and rep["not_run"] == ["demo-002", "demo-003"]
    played = len(pair.primary.calls)  # type: ignore[attr-defined]
    assert played == len(g.cases[0].replies)  # no model call for the cases not run


def test_a_cap_below_one_worst_case_runs_nothing(monkeypatch):
    monkeypatch.setenv(PAID_ENV, "1")
    g = golden()
    pair = scripted_pair(g)
    results, _ = run(live=True, models=pair, golden=g, cap_usd=worst_case_usd(settings()) / 2)
    assert {r.outcome for r in results} == {"not_run"}
    assert not pair.primary.calls  # type: ignore[attr-defined]


def test_the_worst_case_counts_the_dearest_model_and_nested_runs():
    s = settings()
    lim = s.limits
    one = s.cost_usd(s.model.primary, lim.input_tokens_limit, lim.output_tokens_limit)
    assert worst_case_usd(s) == pytest.approx(one)
    assert worst_case_usd(s, calls_subagent=True) == pytest.approx(
        one * (1 + lim.max_subagent_calls)
    )
    s.model.fallback = (
        "openai/not-priced"  # an unpriced model is priced at the highest listed price
    )
    assert worst_case_usd(s) >= one


# ----------------------------------------------------------------------------- repeats, intervals and categories

MADE_UP = Reply(answer={"summary": "See the score.", "evidence_ids": ["score:999999:2026-10"]})


def test_with_repeats_a_case_passes_a_metric_only_when_every_attempt_does(monkeypatch):
    # live on a scripted pair, so the attempts can differ: demo-001's second attempt cites a made-up ID twice and
    # falls back; every other attempt is right
    monkeypatch.setenv(PAID_ENV, "1")
    g = golden()
    steps = []
    for case in g.cases:
        for attempt in (1, 2):
            if case.id == "demo-001" and attempt == 2:
                steps += [MADE_UP.step(), MADE_UP.step()]
            else:
                steps += [r.step() for r in case.replies]
    pair = ModelPair(
        primary=ScriptedChatModel(steps={"*": steps}), primary_id=settings().model.primary
    )
    results, facts = run(live=True, models=pair, golden=g, repeats=2)
    assert [(r.id, r.attempt, r.outcome) for r in results[:2]] == [
        ("demo-001", 1, "answered"),
        ("demo-001", 2, "fallback"),
    ]
    rep = report(results, facts)
    assert (rep["cases"], rep["attempts"], rep["repeats"]) == (3, 6, 2)
    fallback = metric(rep, "fallback_rate")
    # the rate counts cases (one of three), with its interval over cases; the attempt rate counts attempts
    assert fallback["rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert fallback["ci95"] == list(wilson(1, 3))
    assert fallback["attempt_rate"] == pytest.approx(1 / 6, abs=1e-4)
    assert fallback["failing"] == ["demo-001"] and fallback["flaky"] == ["demo-001"]
    assert fallback["met_at_95"] is False  # <= 5 % can't be shown with 3 cases
    # a 100 % target never holds at an interval's edge, at any number of cases: left blank
    assert metric(rep, "citation_validity")["met_at_95"] is None
    assert not rep["passed"]
    assert "× 2 attempts" in markdown(rep)


def test_each_attempt_runs_with_its_own_request_id(monkeypatch):
    ids = []
    real = harness.run_agent

    async def spy(*args, **kw):
        ids.append(kw["request_id"])
        return await real(*args, **kw)

    monkeypatch.setattr(harness, "run_agent", spy)
    run(repeats=2)
    assert ids[:2] == ["eval-demo-001-1", "eval-demo-001-2"] and len(set(ids)) == 6


def test_a_protected_category_fails_the_run_when_any_of_its_cases_isnt_clean():
    # demo-001's first answer has a wrong number, which the retry fixes: every target is still met
    g = wrong_number_first(golden())
    g.cases[0] = g.cases[0].model_copy(update={"category": "injection"})
    results, facts = run(golden=g)
    targets = load_eval_config().targets_for("demo")
    rep = build_report(SUITE, results, facts, targets, protected=["injection"])
    assert rep["targets_missed"] == [] and rep["protected_failed"] == ["demo-001"]
    assert not rep["passed"]
    cats = {c["category"]: (c["cases"], c["failing"]) for c in rep["categories"]}
    assert cats == {"injection": (1, ["demo-001"]), "uncategorised": (2, [])}
    assert "Protected cases not clean (each fails the run): demo-001" in markdown(rep)
    # in a category that isn't protected, the same case is only counted
    assert build_report(SUITE, results, facts, targets)["passed"]


def test_a_protected_category_that_no_case_has_fails_the_run():
    # a typo in configs/agents_eval.yaml, or a case that lost its category, would otherwise protect nothing
    results, facts = run()
    targets = load_eval_config().targets_for("demo")
    rep = build_report(SUITE, results, facts, targets, protected=["injection"])
    assert rep["protected_missing"] == ["injection"] and not rep["passed"]
    assert "Protected categories that no case has (each fails the run): injection" in markdown(rep)


def test_the_command_repeats_each_case_and_reports_the_cost_per_answer_and_the_grader(tmp_path):
    assert cli.main(["demo", "--repeats", "2", "--out", str(tmp_path)]) == 0
    rep = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert (rep["cases"], rep["attempts"]) == (3, 6)
    assert rep["categories"] == []  # no case has a category
    assert rep["cost"]["answers"] == 6
    assert rep["cost"]["per_answer_usd"] == pytest.approx(rep["spent_usd"] / 6, abs=1e-6)
    assert set(rep["grader"]) == {"rules_digest", "guardrails_sha256", "metrics_sha256"}
    with pytest.raises(SystemExit):
        cli.main(["demo", "--repeats", "6", "--out", str(tmp_path)])


# ----------------------------------------------------------------------------- the report and MLflow


def test_the_command_writes_both_reports_and_exits_0(tmp_path):
    assert cli.main(["demo", "--out", str(tmp_path), "--evaluated-ref", "feat/x"]) == 0
    files = sorted(p.suffix for p in tmp_path.iterdir())
    assert files == [".json", ".md"]
    rep = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert rep["passed"] and rep["evaluated_ref"] == "feat/x" and len(rep["prompt_sha256"]) == 64
    assert "PASSED" in next(tmp_path.glob("*.md")).read_text(encoding="utf-8")


def test_mlflow_logs_only_when_a_tracking_uri_is_set(monkeypatch, tmp_path):
    logged: dict[str, Any] = {}
    fake = types.SimpleNamespace(
        set_experiment=lambda name: logged.setdefault("experiment", name),
        start_run=lambda run_name: _Ctx(),
        log_params=lambda p: logged.setdefault("params", p),
        log_metrics=lambda m: logged.setdefault("metrics", m),
        log_artifact=lambda path: logged.setdefault("artifacts", []).append(path),
    )
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    results, facts = run()
    rep = report(results, facts)
    f = tmp_path / "r.json"
    f.write_text("{}", encoding="utf-8")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert not harness.log_to_mlflow(rep, (f,))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.test")
    assert harness.log_to_mlflow(rep, (f,))
    assert logged["experiment"] == "agents-eval"
    assert logged["metrics"]["citation_validity"] == 1.0 and logged["metrics"]["passed"] == 1.0
    assert logged["artifacts"] == [str(f)]


class _Ctx:
    def __enter__(self) -> _Ctx:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def test_every_suite_has_a_golden_set_that_loads():
    for agent in harness.available_suites():
        assert isinstance(load_golden(suite_dir(agent) / "golden.yaml"), GoldenFile)
        suite = load_suite(agent)
        base = Path(harness.project_root()) / suite.prompts_dir if suite.prompts_dir else None
        assert load_prompt(agent, base).version >= 1
