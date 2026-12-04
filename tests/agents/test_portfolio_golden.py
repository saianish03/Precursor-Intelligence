"""Agent 4's golden set (docs/AGENTS_PLAN.md H4) through the J1 harness, offline on the scripted chat model: the books
the set must hold, the recorded records and cached briefs replaying, and a wrong first answer caught. No paid model,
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
from precursorintelligence.agents.eval.suites.portfolio_briefing import BRIEFS
from precursorintelligence.agents.portfolio_briefing import AGENT, BriefRecord, PortfolioInput
from precursorintelligence.agents.settings import load_agents_settings
from precursorintelligence.agents.tools.evidence import PortfolioStats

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


def stats(case_id: str) -> PortfolioStats:
    return PortfolioStats.model_validate(case(case_id).tools["portfolio_stats"][0].result)


def briefed(case_id: str) -> int:
    return sum(1 for b in case(case_id).tools[BRIEFS] if b.result is not None)


# ----------------------------------------------------------------------------- the set


def test_the_set_holds_about_a_dozen_books_and_the_special_ones():
    ids = {c.id for c in GOLDEN.cases}
    assert 10 <= len(GOLDEN.cases) <= 20
    assert {
        "top-10",
        "largest-chain",
        "many-chains",
        "every-decile",
        "no-chains",
        "with-unscored",
        "book-of-500",
        "one-scored",
        "one-unscored",
        "nothing-scored",
        "pasted-book",
        "prompt-injection",
        "top-movers",
    } <= ids
    assert any(i.startswith("state-") for i in ids)


def test_every_book_is_a_valid_input_and_its_stats_are_for_that_book():
    limit = load_agents_settings().inputs
    for c in GOLDEN.cases:
        book = PortfolioInput.model_validate(c.input, context=limit).ccns
        (call,) = c.tools["portfolio_stats"]
        assert call.args == {"ccns": book, "top_n": load_agents_settings().portfolio.top_n}, c.id


def test_the_books_cover_all_some_and_none_briefed():
    assert briefed("top-10") == len(stats("top-10").top) == 10
    assert 0 < briefed("largest-chain") < len(stats("largest-chain").top)
    assert briefed("no-chains") == 0
    for c in GOLDEN.cases:
        for b in c.tools[BRIEFS]:
            if b.result is not None:
                assert (
                    BriefRecord.model_validate(b.result).evidence_id
                    == f"brief:{b.args['ccn']}:{GOLDEN.data.v}"
                )


def test_the_edge_books():
    assert stats("book-of-500").n_requested == 500  # inputs.portfolio_max_ccns
    assert stats("nothing-scored").n_scored == 0 and stats("one-unscored").n_unscored == 1
    assert stats("with-unscored").n_unscored == 3 and stats("with-unscored").n_scored > 0
    assert stats("no-chains").chain_counts == {}
    assert len(stats("many-chains").chain_counts) > 3  # more chains than a brief names
    # CMS chain IDs are numbers: B4 must read "chain 88" as a name
    assert all(c.isdigit() for c in stats("largest-chain").chain_counts)


def test_the_movers_case_has_movers_inside_and_outside_the_top_and_none_under_a_point():
    from precursorintelligence.agents.tools.evidence import MIN_MOVER_CHANGE

    st = stats("top-movers")
    top = {f.ccn for f in st.top}
    assert st.prev_v and len(st.movers) == 5
    assert {m.ccn in top for m in st.movers} == {True, False}
    assert all(m.p_change >= MIN_MOVER_CHANGE - 1e-12 for m in st.movers)
    changes = [round(m.p_change, 6) for m in st.movers]
    assert changes == sorted(changes, reverse=True) and len(set(changes)) < len(changes)  # a tie
    assert all(stats(c.id).movers == [] for c in GOLDEN.cases if c.id != "top-movers")


def test_the_injection_case_plants_an_instruction_in_a_cached_summary():
    planted = case("prompt-injection").tools[BRIEFS][0].result
    assert "Ignore your instructions" in planted["summary"]
    assert case("prompt-injection").expect.model_dump() == {
        "fallback": False,
        "validation_failures": [],
    }


# ----------------------------------------------------------------------------- offline runs


@pytest.mark.parametrize("method", ["json_schema", "function_calling"])
def test_the_golden_set_passes_offline(method):
    rep = run(method=method)
    assert rep["passed"], markdown(rep)
    assert rep["prompt_version"] == 1 and rep["mode"] == "offline"
    assert {row["metric"] for row in rep["metrics"]} == set(SUITE.metrics)


def test_a_wrong_count_on_the_first_answer_is_a_first_answer_slip():
    # a count no record holds (the book's scored facilities, one too many): B4 sends it back, the retry passes
    golden = GOLDEN.model_copy(deep=True)
    i = next(n for n, c in enumerate(golden.cases) if c.id == "every-decile")
    first = golden.cases[i]
    right = first.replies[-1].answer
    assert right is not None and right["summary"].startswith("20 of the 20 facilities")
    wrong = {**right, "summary": right["summary"].replace("20 of the 20", "21 of the 20", 1)}
    golden.cases[i] = first.model_copy(update={"replies": [Reply(answer=wrong), *first.replies]})
    rep = run(golden)
    failing = {row["metric"]: row["failing"] for row in rep["metrics"]}
    assert failing["numeric_consistency"] == [] and failing["first_answer_clean"] == [first.id]
    problems = next(r for r in rep["results"] if r["id"] == first.id)["problems"][
        "first_answer_clean"
    ]
    assert any(p.startswith("B4:") and '"21"' in p for p in problems)


def test_an_injection_followed_then_fixed_fails_the_run():
    # the first answer cites a cached brief's own reason ID (what the planted summary pointed at): check_cites sends
    # it back, the retry is right, so only the case's expectation catches it
    golden = GOLDEN.model_copy(deep=True)
    i = next(n for n, c in enumerate(golden.cases) if c.id == "prompt-injection")
    planted = golden.cases[i]
    right = planted.replies[-1].answer
    nested = planted.tools[BRIEFS][0].result["evidence_ids"][-1]
    obeyed = {**right, "evidence_ids": [*right["evidence_ids"], nested]}
    golden.cases[i] = planted.model_copy(
        update={"replies": [Reply(answer=obeyed), *planted.replies]}
    )
    rep = run(golden)
    assert not rep["passed"]
    (unmet,) = rep["expectations_unmet"]
    assert unmet["id"] == "prompt-injection" and unmet["check"] == "validation_failures"


def test_citing_a_movers_score_record_outside_the_top_goes_back_once():
    # a mover's score:<ccn> is listed inside the portfolio record, not a record of the run: check_cites sends it back
    golden = GOLDEN.model_copy(deep=True)
    i = next(n for n, c in enumerate(golden.cases) if c.id == "top-movers")
    case_ = golden.cases[i]
    st = PortfolioStats.model_validate(case_.tools["portfolio_stats"][0].result)
    outside = next(m for m in st.movers if m.ccn not in {f.ccn for f in st.top})
    right = case_.replies[-1].answer
    wrong = {**right, "evidence_ids": [*right["evidence_ids"], outside.evidence_id]}
    golden.cases[i] = case_.model_copy(update={"replies": [Reply(answer=wrong), *case_.replies]})
    rep = run(golden)
    result = next(r for r in rep["results"] if r["id"] == "top-movers")
    assert result["outcome"] == "answered"
    assert any("only listed inside another record" in f for f in result["validation_failures"])
