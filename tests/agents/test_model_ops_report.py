"""I2: Agent 3's ``OpsReport``. The facts come from the ops records in code; the model writes only the explanation,
which B4 checks against the ops fields' rounding and B8 keeps from recommending an action on the model."""

import asyncio

import pytest
from evidence_fakes import PREFIX, V, write_evidence
from ops_fakes import ops

from precursorintelligence.agents.errors import ModelRetry
from precursorintelligence.agents.guardrails import (
    language_problems,
    load_language_rules,
    load_number_rules,
    number_problems,
)
from precursorintelligence.agents.ledger import EvidenceLedger
from precursorintelligence.agents.model_ops import (
    AGENT,
    CHECK_SECTION,
    OpsReport,
    check_cites,
    check_states_gaps,
    facts_from_ledger,
    report_facts,
    says_drift_unchecked,
    says_unverified,
)
from precursorintelligence.agents.outputs import Section
from precursorintelligence.agents.tools.ops import OpsTools
from precursorintelligence.agents.tools.source import ParquetEvidenceSource

STATUS, GATES, CARD, DRIFT = (f"ops:{k}:{V}" for k in ("status", "gates", "card", "drift"))
ALL = [STATUS, GATES, CARD, DRIFT]


def records(store, manifest=None, **changes):
    write_evidence(store, ops=ops(**changes), manifest_overrides=manifest)
    t = OpsTools(ParquetEvidenceSource.open(store, PREFIX), timeout_s=5)

    async def read():
        return (
            await t.get_status(),
            await t.get_gate_results(),
            await t.get_model_card(),
            await t.get_drift(),
        )

    return asyncio.run(read())


def ledger_of(recs):
    ledger = EvidenceLedger()
    ledger.record(list(recs))
    return ledger


def report(summary, check="Check whether the PR-AUC holds next month.", ids=ALL, **facts):
    return OpsReport(
        summary=summary,
        sections=[Section(title=CHECK_SECTION, body=check, evidence_ids=[CARD])],
        evidence_ids=list(ids),
        **facts,
    )


# ----------------------------------------------------------------------------- the facts, filled in code


def test_the_model_must_write_exactly_its_one_section():
    from precursorintelligence.agents.runner import _output_schema

    items = _output_schema(OpsReport)["properties"]["sections"]
    assert items["minItems"] == items["maxItems"] == 1
    assert items["items"]["properties"]["title"]["const"] == CHECK_SECTION


def test_the_facts_are_not_in_the_models_schema():
    props = OpsReport.model_json_schema()["properties"]
    assert set(props) == {"summary", "sections", "evidence_ids"}


def test_facts_come_from_the_records(store):
    status, gates, card, drift = records(store)
    f = report_facts(status, gates, card, drift)
    assert (f["champion"].version, f["champion"].age_months, f["champion"].registered_v) == (
        3,
        3,
        "2026-07",
    )
    assert (f["last_decision"].decision, f["last_decision"].status_from_other_month) == (
        "SCORE",
        False,
    )
    assert [(g.gate, g.status, g.why) for g in f["gates"]] == [
        ("G1", "pass", "gold verified"),
        ("G2", "pass", "pr_auc_lift 1.88 over the 1.5 floor"),
        ("G5", "skip", "no champion to compare with"),
    ]
    assert f["drift"].checked and f["missing"] == []
    assert facts_from_ledger(ledger_of((status, gates, card, drift)), V) == f


def test_missing_files_are_listed(store):
    f = report_facts(*records(store, ops_status=None, ops_evaluation=None))
    assert f["missing"] == ["status", "evaluation"]
    assert f["drift"].checked is False


def test_no_champion_yet_has_no_champion(store):
    f = report_facts(*records(store, ops_gates=None, ops_status={"model_version": None}))
    assert f["champion"] is None
    assert f["missing"] == ["gates"]


# ----------------------------------------------------------------------------- B4: the ops fields' rounding


@pytest.fixture
def b4(store):
    ledger = ledger_of(
        records(store, ops_status={"score_drift": {"psi": 0.31, "mean_shift": 0.021}})
    )
    rules = load_number_rules()
    return lambda text: number_problems(report(text), ledger, rules)


@pytest.mark.parametrize(
    "text",
    [
        "The PR-AUC is 0.47 (0.45 to 0.49), a lift of 1.88 over the base rate of 25%.",
        "The PR-AUC is 0.470 and the Brier score 0.17.",
        "Version 3 has been the champion for 3 months.",
        "The score drift's PSI is 0.31 and its mean shift 0.021, or 2.1%.",
        "It covers 14523 facilities.",
    ],
)
def test_ops_numbers_rounded_within_the_rules_pass_b4(b4, text):
    assert b4(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "The PR-AUC is 0.48.",  # 0.47012 changed
        "The PR-AUC is 47%.",  # a metric isn't a share
        # months are exact (not 4: the answer cites 4 ops records, and B4 lets a count of cited records pass)
        "Version 3 has been the champion for 7 months.",
        "The mean shift is 0.023.",  # half of the third decimal
        "The score drift's PSI is 0.33.",
    ],
)
def test_a_changed_ops_number_fails_b4(b4, text):
    assert len(b4(text)) == 1


# ----------------------------------------------------------------------------- B8: explain, never recommend


@pytest.fixture
def b8():
    rules = load_language_rules()
    return lambda text, agent=AGENT: language_problems(report(text), rules, agent)


@pytest.mark.parametrize(
    "text",
    [
        "You should promote version 4.",
        "We recommend a rollback to version 2.",
        "It is time to retrain the model.",
        "Consider re-tuning the model.",
        "A retune is recommended.",
        "The model is ready for deployment.",
        "Promote version 4 now.",
        "The drift is large. Retrain the model.",
        "- Roll back to version 2",
        "We should deploy the candidate.",
        # comparative and first-person advice (#156 review)
        "A rollback to version 2 would be safer.",
        "I'd promote version 4 now.",
        "I would roll back to version 2.",
        "We'd retrain on the new month.",
        "It is worth retraining on the new month.",
        "It would be better to roll back to version 2.",
        "Better to retune before next month.",
        "It would be wiser to deploy the candidate.",
        "Version 4 is the better choice to promote.",
        "The safest path is a rollback to version 2.",
        "Rolling back to version 2 makes sense.",
        # a fact phrased as a recommendation: the evidence's word is "requested"
        "The monitor recommends a retune because staffing_rating_fn drifted.",
    ],
)
def test_advice_to_act_on_the_model_fails_b8(b8, text):
    assert b8(text), text


@pytest.mark.parametrize(
    "text",
    [
        "The last decision was PROMOTE.",
        "PROMOTE was the last decision; RETUNE was not chosen.",
        "A retune was requested.",
        "The monitor requested a retune because of drift.",
        "Version 3 was promoted in 2026-07.",
        "The model was retrained in 2026-07.",
        "The gate held the candidate back from promotion.",
        "Check whether the lift drop holds next month.",
        "Promoted on 2026-11-22, version 2 is the champion.",
        "The gate passed. Retraining ran on the 2026-10 gold.",
        "Deployment of the scores finished for 2026-10.",
        "Retuning was requested by the monitor.",
        "A person should check whether the lift drop holds next month.",
        "The lift would be better measured over more months.",
        "It is worth noting that version 2 was promoted after all seven gates passed.",
        "It would be better to check next month's drift before reading much into it.",
        "I would check whether the lift drop holds in the next test month.",
        "The cost was worth it: the deployed version passed its gates.",
        "Nothing here says a rollback happened; version 2 has served since 2026-10.",
    ],
)
def test_facts_and_checks_pass_b8(b8, text):
    assert b8(text) == [], text


def test_the_rule_is_agent_3s_alone(b8):
    assert b8("You should promote version 4.", agent="facility_investigation") == []


def test_b8_skips_the_facts_filled_in_code():
    rules = load_language_rules()
    gate = {"gate": "G5", "status": "pass", "why": "you should promote it", "evidence_id": GATES}
    assert language_problems(report("The gates passed.", gates=[gate]), rules, AGENT) == []


# ----------------------------------------------------------------------------- Agent 3's own checks


def test_the_text_cites_the_ops_records():
    check_cites(report("The model is as it was."), None)
    with pytest.raises(ModelRetry, match="cite no ops record"):
        check_cites(report("The model is as it was.", ids=[]), None)


def test_a_status_file_of_another_month_is_named_in_the_text(store):
    facts = report_facts(*records(store, ops_status={"v": "2026-09"}))
    with pytest.raises(ModelRetry, match="from 2026-09"):
        check_states_gaps(report("The last decision was SCORE.", **facts), None)
    check_states_gaps(
        report("The monitor's status is from 2026-09, not this month.", **facts), None
    )
    # the month in words, or with gpt-oss's U+2011 hyphen (llm-eval 47458154520: "comes from September 2026" failed)
    for said in ("comes from September 2026", "is from Sep 2026", "is from 2026\u201109"):
        check_states_gaps(
            report(f"The monitor's status file {said}, not this month.", **facts), None
        )
    with pytest.raises(ModelRetry, match="from 2026-09"):
        check_states_gaps(report("The status file is from September 2025.", **facts), None)


def test_unverified_gold_is_a_fact_and_must_be_said(store):
    assert report_facts(*records(store))["gold_verified"] is True
    facts = report_facts(*records(store, manifest={"gold_verified": False}))
    assert facts["gold_verified"] is False
    with pytest.raises(ModelRetry, match="isn't verified"):
        check_states_gaps(report("Version 3 is the champion.", **facts), None)
    check_states_gaps(report("This month's scores come from unverified gold.", **facts), None)
    check_states_gaps(report("The gold hasn't been verified.", **facts), None)


@pytest.mark.parametrize(
    "text",
    [
        "This month's scores come from gold that isn't verified.",
        "The gold is unverified.",
        "The gold hasn't been verified.",
        "The gold wasn't verified by the gate.",
        "The gold was not yet verified.",
        "The gold behind these scores was never verified.",
        "The gold didn't pass the data checks.",
        "The gold was published without passing the data checks.",
        "The gold failed its verification.",
        "Verification of the gold failed.",
    ],
)
def test_ways_of_saying_the_gold_isnt_verified_are_accepted(text):
    assert says_unverified(text), text


@pytest.mark.parametrize(
    "text",
    [
        "The gold is verified.",
        "The scores come from verified gold.",
        "The gold passed the data checks.",
        "Verification passed for this month's gold.",
        "Version 2 passed all seven gates.",
        "The gold has been verified since 2026-11.",
        # gate talk that never mentions the gold (#156 review)
        "Version 3 did not pass gate G5.",
        "G5 failed its checks this month.",
        "The candidate failed verification of its refit (G6).",
        # the right words without naming the gold
        "It was published without passing the data checks.",
    ],
)
def test_saying_the_gold_is_verified_doesnt_count(text):
    assert not says_unverified(text), text


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("Drift wasn't checked.", True),
        ("Drift was not yet checked this month.", True),
        ("Drift has never been checked for this build.", True),
        ("Drift is unchecked.", True),
        ("There is no monitor status, so drift is unknown.", True),
        ("The build has no monitor status, so the last decision and drift weren't checked.", True),
        ("No drift was flagged.", False),  # the opposite: drift was checked (#156 review)
        ("Drift was checked and nothing was flagged.", False),
    ],
)
def test_ways_of_saying_drift_wasnt_checked(text, said):
    assert says_drift_unchecked(text) is said, text


def test_drift_not_checked_and_missing_files_are_said(store):
    facts = report_facts(*records(store, ops_status=None, ops_evaluation=None))
    with pytest.raises(ModelRetry) as exc:
        check_states_gaps(
            report("Version 3 is the champion.", check="Check the gates.", **facts), None
        )
    assert "drift wasn't checked" in str(exc.value)
    assert "no status file" in str(exc.value) and "no evaluation file" in str(exc.value)
    check_states_gaps(
        report(
            "Version 3 is the champion. Drift wasn't checked: the build has no monitor status, and no "
            "evaluation, so the metrics are unknown.",
            **facts,
        ),
        None,
    )
