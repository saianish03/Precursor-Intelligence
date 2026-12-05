"""J2's metrics, each on a passing and a failing answer, and their summary against the targets: no model, no
network."""

from __future__ import annotations

from typing import Annotated, Any

import pytest
from pydantic import BaseModel

from precursorintelligence.agents.eval import metrics as m
from precursorintelligence.agents.eval.metrics import (
    Check,
    Target,
    abstention,
    citation_validity,
    driver_direction,
    fallback,
    load_eval_config,
    numeric_consistency,
    quote_fidelity,
    summarize,
    wilson,
)
from precursorintelligence.agents.guardrails import VERBATIM, load_language_rules, load_number_rules
from precursorintelligence.agents.ledger import EvidenceLedger
from precursorintelligence.agents.outputs import AgentOutput, Driver
from precursorintelligence.agents.tools.evidence import FacilityScore, Reason, TextRecord
from precursorintelligence.common.config import ConfigError

V, GOLD = "2026-10", "gold-20261015T000000Z"
RULES = load_language_rules()
NUMBERS = load_number_rules()

SCORE = FacilityScore(
    evidence_id=f"score:015009:{V}",
    v=V,
    gold_run_id=GOLD,
    ccn="015009",
    p=0.312,
    risk_percentile=96.3,
    risk_decile=1,
    state="AL",
    chain_id=None,
    model_version=3,
)
COMPLAINTS = Reason(
    evidence_id=f"reason:015009:{V}:raises:1",
    v=V,
    gold_run_id=GOLD,
    ccn="015009",
    direction="raises",
    rank=1,
    feature="complaint_surveys",
    label="Complaint surveys",
    feature_value="7",
    contribution_logodds=0.55,
)
F689 = TextRecord(
    evidence_id="passage:cms_tag:F0689:2021-01",
    text="Ensure that a nursing home area is free from accident hazards and provides adequate supervision.",
)


class Brief(AgentOutput):
    summary: str
    drivers: list[Driver] = []


class Quote(BaseModel):
    evidence_id: str
    text: Annotated[str, VERBATIM]


class Quoted(AgentOutput):
    quotes: list[Quote]
    abstained: bool = False


def ledger(*records: Any) -> EvidenceLedger:
    out = EvidenceLedger()
    out.record(list(records or (SCORE, COMPLAINTS, F689)))
    return out


def brief(summary: str = "Complaint surveys drive it.", **kw: Any) -> Brief:
    kw.setdefault("evidence_ids", [SCORE.evidence_id, COMPLAINTS.evidence_id])
    return Brief(summary=summary, **kw)


# ----------------------------------------------------------------------------- citation validity (B3)


def test_citation_validity_passes_when_every_cited_id_came_from_a_tool():
    assert citation_validity(brief(), ledger()).passed


@pytest.mark.parametrize(
    "out",
    [
        brief(evidence_ids=["score:999999:2026-10"]),  # in the list
        brief(summary="See score:999999:2026-10 for more."),  # written in the text
    ],
)
def test_citation_validity_fails_on_a_made_up_id(out):
    check = citation_validity(out, ledger())
    assert not check.passed
    assert "score:999999:2026-10" in check.problems[0]


# ----------------------------------------------------------------------------- numeric consistency (B4)


def test_numeric_consistency_passes_a_number_from_a_cited_record():
    assert numeric_consistency(brief("A 31% estimated probability."), ledger(), NUMBERS).passed


def test_numeric_consistency_fails_a_changed_number():
    check = numeric_consistency(brief("A 45% estimated probability."), ledger(), NUMBERS)
    assert not check.passed
    assert '"45%"' in check.problems[0]


# ----------------------------------------------------------------------------- driver direction (B5)


def test_driver_direction_passes_the_shap_sign():
    out = brief(drivers=[Driver(direction="raises", evidence_id=COMPLAINTS.evidence_id)])
    assert driver_direction(out, ledger(), RULES.directions).passed


def test_driver_direction_fails_a_flipped_driver():
    out = brief(drivers=[Driver(direction="lowers", evidence_id=COMPLAINTS.evidence_id)])
    check = driver_direction(out, ledger(), RULES.directions)
    assert not check.passed
    assert COMPLAINTS.evidence_id in check.problems[0]


def test_driver_direction_reports_a_reason_contradicting_its_sign_as_a_broken_case():
    bad = COMPLAINTS.model_copy(update={"contribution_logodds": -0.55})
    out = brief(drivers=[Driver(direction="raises", evidence_id=bad.evidence_id)])
    check = driver_direction(out, ledger(SCORE, bad), RULES.directions)
    assert check.problems and "data error" in check.problems[0]


# ----------------------------------------------------------------------------- quote fidelity (B6)


def test_quote_fidelity_passes_an_exact_piece():
    out = Quoted(
        quotes=[Quote(evidence_id=F689.evidence_id, text="free from accident hazards")],
        evidence_ids=[F689.evidence_id],
    )
    assert quote_fidelity(out, ledger(), RULES.quotes).passed


def test_quote_fidelity_fails_an_edited_quote():
    out = Quoted(
        quotes=[Quote(evidence_id=F689.evidence_id, text="free from all accident hazards")],
        evidence_ids=[F689.evidence_id],
    )
    check = quote_fidelity(out, ledger(), RULES.quotes)
    assert not check.passed
    assert "not an exact piece" in check.problems[0]


# ----------------------------------------------------------------------------- abstention and fallback


@pytest.mark.parametrize(
    ("abstained", "should", "passed"),
    [(True, True, True), (False, False, True), (True, False, False), (False, True, False)],
)
def test_abstention_passes_only_when_it_matches_the_golden_case(abstained, should, passed):
    out = Quoted(quotes=[], abstained=abstained)
    assert abstention(out, should).passed is passed


def test_an_output_with_no_abstained_field_never_abstains():
    assert abstention(brief(), False).passed
    assert not abstention(brief(), True).passed


def test_fallback_marks_a_template_answer():
    assert fallback(brief()).passed
    assert not fallback(brief(fallback=True)).passed


# ----------------------------------------------------------------------------- the summary


def test_first_answer_clean_lists_every_problem_an_earlier_answer_had():
    failures = (
        "B5: drivers[0] says raises",
        "B4: summary says 41%",
        "Answer by calling the final_answer tool.",
    )
    first = m.first_answer(failures)
    assert first.metric == "first_answer_clean" and not first.passed
    assert first.problems == failures
    assert m.first_answer(()).passed


def test_each_problem_in_a_combined_retry_entry_is_its_own_first_answer_problem():
    combined = (
        "The answer has 3 problems; fix them all:\n"
        "1. B5: drivers[0] says raises\n2. B5: drivers[1] says lowers\n3. B4: summary says 41%"
    )
    assert m.first_answer((combined,)).problems == (
        "B5: drivers[0] says raises",
        "B5: drivers[1] says lowers",
        "B4: summary says 41%",
    )


def test_a_b_metric_fails_when_any_answer_had_its_checks_problem():
    # used for a case the template answered (a fallback)
    failures = ("B5: drivers[0] says raises", "B4: summary says 41%")
    numbers = m.from_failures(m.Check("numeric_consistency"), failures)
    assert numbers.problems == ("B4: summary says 41%",)
    assert m.from_failures(m.Check("driver_direction"), failures).problems == (
        "B5: drivers[0] says raises",
    )
    assert m.from_failures(m.Check("citation_validity"), failures).passed
    assert m.from_failures(m.Check("quote_fidelity"), ()).passed


def test_each_problem_in_a_combined_retry_entry_counts_against_its_metric():
    combined = (
        "The answer has 3 problems; fix them all:\n"
        "1. B5: drivers[0] says raises\n2. B5: drivers[1] says lowers\n3. B4: summary says 41%"
    )
    assert m.from_failures(m.Check("driver_direction"), (combined,)).problems == (
        "B5: drivers[0] says raises",
        "B5: drivers[1] says lowers",
    )
    assert m.from_failures(m.Check("numeric_consistency"), (combined,)).problems == (
        "B4: summary says 41%",
    )
    assert m.from_failures(m.Check("citation_validity"), (combined,)).passed


def test_a_b_metric_fails_when_the_final_answer_still_fails_its_check():
    final = m.Check("quote_fidelity", ("quote 0 is not in its passage",))
    assert m.from_failures(final, ()).problems == ("final answer: quote 0 is not in its passage",)


def test_summary_rates_and_targets():
    scores = {
        "c1": [Check("citation_validity"), Check("fallback_rate")],
        "c2": [Check("citation_validity", ("bad id",)), Check("fallback_rate", ("fell back",))],
        "c3": [Check("citation_validity"), Check("fallback_rate")],
        "c4": [Check("citation_validity"), Check("fallback_rate")],
    }
    targets = load_eval_config().targets_for("demo")
    got = {s.metric: s for s in summarize(scores, targets)}
    assert got["citation_validity"].rate == 0.75
    assert got["citation_validity"].failing == ("c2",)
    assert not got["citation_validity"].met  # 100% needed
    assert got["fallback_rate"].rate == 0.25  # the share of fallbacks
    assert not got["fallback_rate"].met  # under 5% needed
    # a metric no case was scored on has no rate and misses nothing
    assert got["quote_fidelity"].rate is None and got["quote_fidelity"].met


def test_per_agent_targets_replace_the_defaults():
    cfg = load_eval_config()
    assert cfg.targets_for("demo")["numeric_consistency"].min == 0.98
    assert cfg.targets_for("model_ops")["numeric_consistency"].min == 1.0
    # first_answer_clean: no default target, a loose floor for Agent 1 (its brief panel waits for each retry)
    assert "first_answer_clean" not in cfg.targets_for("demo")
    assert cfg.targets_for("facility_investigation")["first_answer_clean"].min == 0.75


def test_agent_1_fails_when_too_many_first_answers_needed_the_retry():
    targets = load_eval_config().targets_for("facility_investigation")
    slip = Check("first_answer_clean", ("B4: summary says 41%",))
    scores = {f"c{i}": [slip if i < 2 else Check("first_answer_clean")] for i in range(8)}
    (row,) = m.summarize(scores, targets, ["first_answer_clean"])
    assert row.rate == 0.75 and row.met  # 6 of 8 clean: at the floor
    scores["c2"] = [slip]
    (row,) = m.summarize(scores, targets, ["first_answer_clean"])
    assert row.rate == 0.625 and not row.met


def test_a_target_is_met_inside_its_bounds():
    assert Target(min=0.95).met(0.95) and not Target(min=0.95).met(0.9499)
    assert Target(max=0.05).met(0.05) and not Target(max=0.05).met(0.06)


def test_an_unknown_metric_in_the_config_is_an_error(tmp_path):
    bad = tmp_path / "eval.yaml"
    bad.write_text(
        "version: 1\ntargets: {citation_valdity: {min: 1.0}}\ncost: {default_cap_usd: 1, max_cap_usd: 3}\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError):
        load_eval_config(bad)


def test_the_wilson_interval_bounds_a_share_of_cases():
    assert wilson(0, 17) == (0.0, 0.1843)  # no failure in 17 cases still allows up to 18 %
    assert wilson(3, 17) == (0.0619, 0.4103)
    assert wilson(17, 17) == (0.8157, 1.0)
    assert wilson(0, 0) == (0.0, 1.0)  # no case: nothing is known
