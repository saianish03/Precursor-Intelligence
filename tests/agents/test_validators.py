"""Part B's answer checks B4, B5 and B6 and the fallback templates (B9), alone and through run_agent on a scripted
chat model: no paid model, no network."""

from __future__ import annotations

import asyncio
from datetime import date
from typing import Annotated, Any

import pytest
from langchain_core.tools import InjectedToolArg, tool
from pydantic import BaseModel

from precursorintelligence.agents.cache import InMemoryAnswerCache
from precursorintelligence.agents.counter import InMemoryDailyCounter
from precursorintelligence.agents.guardrails import (
    VERBATIM,
    EvidenceInconsistent,
    direction_problems,
    load_language_rules,
    load_number_rules,
    number_problems,
    quote_problems,
    sentences,
    written_numbers,
)
from precursorintelligence.agents.ledger import EvidenceLedger
from precursorintelligence.agents.model import ModelPair
from precursorintelligence.agents.outputs import AgentOutput, Driver, Section
from precursorintelligence.agents.runner import (
    AgentDefinition,
    DataVersion,
    RunDeps,
    Runtime,
    run_agent,
)
from precursorintelligence.agents.settings import AgentCfg, load_agents_settings
from precursorintelligence.agents.testing import ScriptedChatModel, Step, answer, call_tool
from precursorintelligence.agents.tools.evidence import FacilityScore, Penalty, Reason, TextRecord
from precursorintelligence.common.config import ConfigError

V, GOLD = "2026-10", "gold-20261015T000000Z"
DATA = DataVersion(v=V, evidence_manifest_sha="a" * 64)
METHODS = pytest.mark.parametrize("method", ["json_schema", "function_calling"])
RULES = load_language_rules()


def reason(direction: str, rank: int, label: str, contribution: float) -> Reason:
    return Reason(
        evidence_id=f"reason:015009:{V}:{direction}:{rank}",
        v=V,
        gold_run_id=GOLD,
        ccn="015009",
        direction=direction,  # type: ignore[arg-type]
        rank=rank,
        feature=label.lower().replace(" ", "_"),
        label=label,
        feature_value="7",
        contribution_logodds=contribution,
    )


COMPLAINTS = reason("raises", 1, "Complaints", 0.55)
CITATIONS = reason("raises", 2, "Serious citations, 36 months", 0.31)
RN_HOURS = reason("lowers", 1, "RN hours per resident day", -0.20)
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
RECORDS = [SCORE, COMPLAINTS, CITATIONS, RN_HOURS]


class Brief(AgentOutput):
    summary: str
    drivers: list[Driver] = []
    sections: list[Section] = []


def ledger(*records: Any) -> EvidenceLedger:
    out = EvidenceLedger()
    out.record(list(records or RECORDS))
    return out


def brief(summary: str = "Recent complaints drive it.", **kw: Any) -> Brief:
    kw.setdefault("evidence_ids", [r.evidence_id for r in RECORDS])
    return Brief(summary=summary, **kw)


# ----------------------------------------------------------------------------- the run-through set-up


@tool
async def get_evidence(ccn: str, deps: Annotated[RunDeps, InjectedToolArg]) -> list[Any]:
    """The facility's score and drivers."""
    return RECORDS


async def template(inp: Any, deps: Any) -> Brief:
    return Brief(summary="(the template answered)", evidence_ids=[SCORE.evidence_id])


def definition(
    *validators: Any, output_type: type = Brief, fallback: Any = template
) -> AgentDefinition:
    from pydantic import BaseModel

    class Ask(BaseModel):
        ccn: str

    return AgentDefinition(
        name="demo",
        input_type=Ask,
        output_type=output_type,
        fallback=fallback,
        tools=[get_evidence],
        validators=validators,
    )


def scripted(*answers: Step) -> ScriptedChatModel:
    steps: list[Step] = []
    for a in answers:
        steps += [call_tool("get_evidence", ccn="015009"), a]
    return ScriptedChatModel(steps={"*": steps})


def runtime(tmp_path, model: ScriptedChatModel, method: str = "json_schema") -> Runtime:
    (tmp_path / "demo.yaml").write_text(
        "version: 1\nsystem: s\ninstructions: i\n", encoding="utf-8"
    )
    s = load_agents_settings()
    s.model.structured_output_method = method  # type: ignore[assignment]
    s.agents["demo"] = AgentCfg(max_tokens=500, temperature=0.0)
    return Runtime(
        settings=s,
        model=ModelPair(primary=model, primary_id=s.model.primary, fallback=None, fallback_id=None),
        cache=InMemoryAnswerCache(),
        counter=InMemoryDailyCounter(run_cap=10, spend_stop_usd=2.0),
        prompts_dir=tmp_path,
        today=lambda: date(2026, 12, 1),
    )


def run(rt: Runtime, defn: AgentDefinition | None = None):
    return asyncio.run(
        run_agent(rt, defn or definition(), {"ccn": "015009"}, data=DATA, request_id="r")
    )


def driver(r: Reason, direction: str | None = None) -> dict[str, str]:
    return {"direction": direction or r.direction, "evidence_id": r.evidence_id}


def answer_with(summary: str = "Recent complaints drive it.", **kw: Any) -> Step:
    kw.setdefault("evidence_ids", [r.evidence_id for r in RECORDS])
    return answer(summary=summary, **kw)


# ----------------------------------------------------------------------------- B5: driver direction


def test_sentences_are_cut_at_their_ends_but_not_inside_an_evidence_id():
    text = f"It raises the risk ({COMPLAINTS.evidence_id}). Staffing offsets it; the rest is small."
    assert sentences(text) == [
        f"It raises the risk ({COMPLAINTS.evidence_id}).",
        "Staffing offsets it;",
        "the rest is small.",
    ]


def test_a_flipped_structured_driver_fails():
    out = brief(drivers=[Driver(direction="lowers", evidence_id=COMPLAINTS.evidence_id)])
    (problem,) = direction_problems(out, ledger(), RULES.directions)
    assert problem.startswith(f"drivers[0] says {COMPLAINTS.evidence_id} lowers the risk")
    assert "write 'raises'" in problem
    right = brief(drivers=[Driver(direction="raises", evidence_id=COMPLAINTS.evidence_id)])
    assert direction_problems(right, ledger(), RULES.directions) == []


@pytest.mark.parametrize(
    "text",
    [
        "Complaints lower its risk.",
        "Complaints reduce the risk this month.",
        "Complaints pushed the score down.",
        f"The driver {COMPLAINTS.evidence_id} decreases it.",  # named by its ID
        "RN hours per resident day raise its risk.",  # a lowering driver said to raise
        "RN hours per resident day push it up.",
    ],
)
def test_a_flipped_driver_in_the_text_fails(text):
    (problem,) = direction_problems(brief(text), ledger(), RULES.directions)
    assert problem.startswith("summary says") and "but it" in problem


@pytest.mark.parametrize(
    "text",
    [
        "Complaints raise its risk.",
        "Complaints increased the score this month.",
        "RN hours per resident day offset part of it.",
        "Complaints are the largest driver.",  # a driver named with no direction
        "Complaints are lower than last year.",  # "lower than" compares a value, not a direction
        "Complaints don't lower its risk.",  # a negation isn't checked
        "Complaints and RN hours per resident day lower and raise it.",  # several drivers: not checked
        "The score reduces to a probability of 31%.",  # no driver named
    ],
)
def test_a_right_or_unreadable_direction_passes(text):
    assert direction_problems(brief(text), ledger(), RULES.directions) == []


def test_only_cited_reasons_are_read():
    # the answer doesn't cite the complaints reason, so a sentence naming it is left alone (validator 1's business)
    out = brief("Complaints lower its risk.", evidence_ids=[SCORE.evidence_id])
    assert direction_problems(out, ledger(), RULES.directions) == []


def test_a_reason_whose_direction_isnt_its_sign_is_a_data_error_not_the_models():
    bad = COMPLAINTS.model_copy(update={"direction": "lowers"})
    out = brief(drivers=[Driver(direction="raises", evidence_id=bad.evidence_id)])
    with pytest.raises(EvidenceInconsistent, match="lowers, but its contribution is \\+0.5500"):
        direction_problems(out, ledger(SCORE, bad), RULES.directions)


@METHODS
def test_a_flipped_driver_goes_back_once_with_the_b5_prefix(tmp_path, method):
    flipped = answer_with(drivers=[driver(COMPLAINTS, "lowers")])
    model = scripted(flipped, answer_with(drivers=[driver(COMPLAINTS)]))
    out = run(runtime(tmp_path, model, method))
    assert not out.fallback
    (failure,) = out.validation_failures
    assert failure.startswith(f"B5: drivers[0] says {COMPLAINTS.evidence_id} lowers the risk")
    assert out.output.drivers[0].direction == "raises"


# ----------------------------------------------------------------------------- B6: quote fidelity

# shaped like CMS's tag descriptions, with what a model tends to tidy up: a line break and a double space
F689 = TextRecord(
    evidence_id="passage:cms_tag:F0689:2021-01",
    text=(
        "Ensure that a nursing home area is free from accident hazards and provides adequate supervision\n"
        "to prevent accidents.  Residents at risk of falls (see 42 CFR 483.25(d)) need a care plan."
    ),
)
F812 = TextRecord(
    evidence_id="passage:cms_tag:F0812:2017-11",
    text="Procure food from sources approved or considered satisfactory by federal, state or local authorities.",
)


class Quote(BaseModel):
    evidence_id: str
    text: Annotated[str, VERBATIM]


class Quoted(AgentOutput):
    quotes: list[Quote]
    summary: str = "F689 asks for supervision."


def quoted(*pairs: tuple[TextRecord, str]) -> Quoted:
    return Quoted(
        quotes=[Quote(evidence_id=r.evidence_id, text=q) for r, q in pairs],
        evidence_ids=[r.evidence_id for r, _ in pairs],
    )


def b6(out: Quoted) -> list[str]:
    return quote_problems(out, ledger(F689, F812), RULES.quotes)


@pytest.mark.parametrize(
    "quote",
    [
        F689.text,  # the whole passage
        "free from accident hazards and provides adequate supervision\nto prevent accidents.  Residents",
        "Residents at risk of falls (see 42 CFR 483.25(d)) need a care plan.",  # numbers and punctuation
    ],
)
def test_an_exact_piece_of_the_stored_text_passes_line_breaks_and_double_spaces_included(quote):
    assert b6(quoted((F689, quote))) == []


def test_a_cms_quote_with_a_banned_word_passes_b6_and_is_skipped_by_b8():
    out = quoted((F812, "Procure food from sources approved or considered satisfactory"))
    assert b6(out) == []
    from precursorintelligence.agents.guardrails import language_problems

    assert language_problems(out, RULES) == []  # "approved" is CMS's, in a checked quote


@pytest.mark.parametrize(
    ("quote", "hint"),
    [
        # tidied: the line break made a space, the double space one
        ("adequate supervision to prevent accidents. Residents at risk", False),
        (
            "free from accident hazards and provides adequate supervision\nto prevent accidents. Residents",
            False,
        ),
        (
            "Residents at risk of falls (see 42 CFR 483.25(e)) need a care plan.",
            False,
        ),  # one character changed
        ("free from accident hazards ... need a care plan.", True),  # an ellipsis
        ("free from accident hazards \u2026 need a care plan.", True),  # the ellipsis character
        (
            "Ensure that a nursing home area is free from accident hazards need a care plan.",
            False,
        ),  # stitched
    ],
)
def test_an_edited_tidied_or_stitched_quote_fails(quote, hint):
    (problem,) = b6(quoted((F689, quote)))
    assert problem.startswith(f"quotes[0].text is not an exact piece of {F689.evidence_id}'s text")
    assert "copy it exactly, including line breaks and spaces." in problem
    assert ("An ellipsis or a quote stitched" in problem) == hint


def test_a_too_short_quote_or_one_citing_a_record_with_no_text_fails():
    (short,) = b6(quoted((F689, "Ensure")))
    assert "shorter than 10 characters" in short
    score_quote = Quoted(
        quotes=[Quote(evidence_id=SCORE.evidence_id, text="0.312 probability")],
        evidence_ids=[SCORE.evidence_id],
    )
    (no_text,) = quote_problems(score_quote, ledger(SCORE), RULES.quotes)
    assert "has no text to quote" in no_text


def test_a_quote_of_a_passage_no_tool_returned_is_left_to_validator_1():
    other = TextRecord(
        evidence_id="passage:cms_tag:F0880:2017-11",
        text="Provide and implement an infection program.",
    )
    assert b6(quoted((other, "Provide and implement"))) == []


@tool
async def find_passages(ccn: str, deps: Annotated[RunDeps, InjectedToolArg]) -> list[TextRecord]:
    """The passages for the question."""
    return [F689, F812]


async def quoted_template(inp: Any, deps: Any) -> Quoted:
    return Quoted(
        quotes=[Quote(evidence_id=F689.evidence_id, text=F689.text)],
        evidence_ids=[F689.evidence_id],
    )


@METHODS
def test_a_tidied_quote_goes_back_once_with_the_b6_prefix_and_the_exact_copy_passes(
    tmp_path, method
):
    tidied = "adequate supervision to prevent accidents. Residents at risk"
    exact = "adequate supervision\nto prevent accidents.  Residents at risk"

    def step(quote: str) -> Step:
        return answer(
            quotes=[{"evidence_id": F689.evidence_id, "text": quote}],
            evidence_ids=[F689.evidence_id],
        )

    steps: list[Step] = []
    for q in (tidied, exact):
        steps += [call_tool("find_passages", ccn="015009"), step(q)]
    defn = AgentDefinition(
        name="demo",
        input_type=definition().input_type,
        output_type=Quoted,
        fallback=quoted_template,
        tools=[find_passages],
    )
    out = run(runtime(tmp_path, ScriptedChatModel(steps={"*": steps}), method), defn)
    assert not out.fallback
    (failure,) = out.validation_failures
    assert failure.startswith("B6: quotes[0].text is not an exact piece")
    assert out.output.quotes[0].text == exact  # stored as the model copied it


# ----------------------------------------------------------------------------- B4: numbers

NUMBERS = load_number_rules()
FINE = Penalty(
    evidence_id="penalty:015009:2025-05-01:fine:1",
    v=V,
    gold_run_id=GOLD,
    ccn="015009",
    penalty_date=date(2025, 5, 1),
    penalty_type="Fine",
    fine_amount=6500.0,
    payment_denial_start_date=None,
    payment_denial_length_days=None,
)


def b4(out: Any, *records: Any) -> list[str]:
    return number_problems(out, ledger(*(records or (*RECORDS, FINE, F689))), NUMBERS)


def scored(summary: str, *ids: str) -> Brief:
    return Brief(summary=summary, evidence_ids=list(ids or (SCORE.evidence_id,)))


@pytest.mark.parametrize(
    "summary",
    [
        "A 31% chance of a serious citation within 12 months.",  # p = 0.312, the 12-month horizon
        "A 31.2% chance, a probability of 0.31.",
        "At the 96th percentile, in decile 1 of 10.",  # risk_percentile 96.3
        "Not 96.3 but rounded: the 96th percentile.",
    ],
)
def test_a_probability_or_percentile_within_its_rounding_passes(summary):
    assert b4(scored(summary)) == []


@pytest.mark.parametrize(
    ("summary", "found"),
    [
        ("A 41% chance of a serious citation.", "41%"),  # a changed number
        ("A 32% chance of a serious citation.", "32%"),  # 0.312 rounds to 31, not 32
        ("At the 97th percentile.", "97th"),
        ("A probability of 0.32.", "0.32"),
        ("It has 5 drivers.", "5"),
    ],
)
def test_a_changed_number_fails(summary, found):
    (problem,) = b4(scored(summary))
    assert problem.startswith(
        f'summary says "{found}", which matches no number in the records it cites'
    )


def test_dollars_and_counts_match_their_records():
    fine = Brief(summary="A fine of $6,500, or $6.5k.", evidence_ids=[FINE.evidence_id])
    assert b4(fine) == []
    (problem,) = b4(Brief(summary="A fine of $7,500.", evidence_ids=[FINE.evidence_id]))
    assert '"$7,500"' in problem
    # three reasons cited: "3 drivers" is their count
    drivers = Brief(summary="It has 3 drivers.", evidence_ids=[r.evidence_id for r in RECORDS[1:]])
    assert b4(drivers) == []


@pytest.mark.parametrize(
    "summary",
    [
        f"Surveyed on 2025-03-04, in March 2025 and on March 4, 2025; scored for {V}.",  # dates and months
        "Cited in 2024 under F689 and F0880; K0012 too.",  # a year, deficiency tags
        "CCN 015009 and 01A193 are both in the chain.",  # CCNs
        f"See {SCORE.evidence_id} and {FINE.evidence_id}.",  # numbers inside evidence IDs
        "Seven health citations, two at G or higher.",  # numbers in words aren't checked
    ],
)
def test_ids_dates_years_ccns_and_tags_are_never_read_as_numbers(summary):
    assert written_numbers(summary) == []
    assert b4(scored(summary)) == []


def test_a_number_with_no_cited_record_fails():
    (problem,) = b4(Brief(summary="A 31% chance.", evidence_ids=[]))
    assert problem == 'summary says "31%" but cites no record: cite the record it comes from'


class Claim(BaseModel):
    claim: str
    evidence_ids: list[str]


class Claims(AgentOutput):
    claims: list[Claim]
    sections: list[Section] = []


def test_a_number_in_a_passage_counts_for_a_sentence_that_cites_it():
    # Agent 2's claims: one sentence each, citing its passage, so the passage's own "42 CFR 483.25" is allowed
    out = Claims(
        claims=[
            Claim(claim="42 CFR 483.25(d) asks for a care plan.", evidence_ids=[F689.evidence_id])
        ],
        evidence_ids=[F689.evidence_id],
    )
    assert b4(out) == []
    in_text = Claims(
        claims=[],
        sections=[
            Section(title="Why", body=f"Per {F689.evidence_id}, 42 CFR 483.25 applies. It is old.")
        ],
        evidence_ids=[F689.evidence_id],
    )
    assert b4(in_text) == []


def test_a_number_only_in_an_uncited_passage_fails():
    # the passage was returned (it's in the ledger) but no sentence cites it
    bare = Claims(
        claims=[], sections=[Section(title="Why", body="42 CFR 483.25 applies.")], evidence_ids=[]
    )
    problems = b4(bare)
    assert [p.split('"')[1] for p in problems] == ["42", "483.25"]
    assert all("cites no record" in p for p in problems)
    # cited by the section, not by the sentence: a long passage's numbers don't cover the whole section
    section = Section(
        title="Why",
        body="The rule applies. 42 CFR 483.25 asks for supervision.",
        evidence_ids=[F689.evidence_id],
    )
    problems = b4(Claims(claims=[], sections=[section], evidence_ids=[F689.evidence_id]))
    assert [p.split('"')[1] for p in problems] == ["42", "483.25"]
    assert all("matches no number" in p for p in problems)


def test_a_missing_or_broken_numbers_file_is_a_service_error_never_no_checks(tmp_path, monkeypatch):
    with pytest.raises(ConfigError, match="not found"):
        load_number_rules(tmp_path / "missing.yaml")
    broken = tmp_path / "numbers.yaml"
    broken.write_text(  # no default_kind or constants, and a kind that isn't defined
        "version: 1\nkinds: {exact: {abs: 0}}\nfields: {p: probability}\n", encoding="utf-8"
    )
    with pytest.raises(ConfigError):
        load_number_rules(broken)
    # the runtime loads it when it is built, so it doesn't start without it
    from precursorintelligence.agents import guardrails

    monkeypatch.setattr(guardrails, "project_root", lambda: tmp_path)
    with pytest.raises(ConfigError, match="agents_numbers.yaml"):
        Runtime(
            settings=load_agents_settings(),
            model=ModelPair(primary=ScriptedChatModel(steps={}), primary_id="m"),
            cache=InMemoryAnswerCache(),
            counter=InMemoryDailyCounter(run_cap=1, spend_stop_usd=1.0),
            language=RULES,
        )


@METHODS
def test_a_changed_number_goes_back_once_with_the_b4_prefix(tmp_path, method):
    model = scripted(
        answer_with("A 41% chance this month."), answer_with("A 31% chance this month.")
    )
    out = run(runtime(tmp_path, model, method))
    assert not out.fallback
    (failure,) = out.validation_failures
    assert failure.startswith('B4: summary says "41%"')
    assert out.output.summary == "A 31% chance this month."
