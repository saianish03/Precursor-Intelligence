"""Agent 1's input and output models and its prompt (docs/AGENTS_PLAN.md F1, F2). No paid model, no network."""

from __future__ import annotations

import json
import re
from typing import get_args

import pytest
from pydantic import ValidationError

from precursorintelligence.agents.errors import ModelRetry
from precursorintelligence.agents.facility_investigation import (
    AGENT,
    DEEPER,
    MAX_LOWERS,
    MAX_RAISES,
    SECTIONS,
    SUMMARY,
    InvestigationBrief,
    InvestigationInput,
    QuestionType,
    Risk,
    check_drivers,
    check_structure,
)
from precursorintelligence.agents.guardrails import check_language, load_language_rules
from precursorintelligence.agents.outputs import Driver, Section, evidence_ids_of
from precursorintelligence.agents.prompts import load_prompt
from precursorintelligence.agents.runner import _output_schema
from precursorintelligence.agents.tools.evidence import Citation, FacilityScore, Reason
from precursorintelligence.common.config import load_ml_config

V, GOLD = "2026-10", "20261111T000000Z-fixture"
STAMP = {"v": V, "gold_run_id": GOLD}
SCORE = FacilityScore(
    evidence_id=f"score:015009:{V}",
    **STAMP,
    ccn="015009",
    p=0.312,
    risk_percentile=96.3,
    risk_decile=1,
    state="AL",
    chain_id=None,
    model_version=3,
)
RAISES = Reason(
    evidence_id=f"reason:015009:{V}:raises:1",
    **STAMP,
    ccn="015009",
    direction="raises",
    rank=1,
    feature="n_cit_GI_24m",
    label="Recent health citations",
    feature_value="7",
    contribution_logodds=0.42,
)
LOWERS = RAISES.model_copy(
    update={
        "evidence_id": f"reason:015009:{V}:lowers:1",
        "direction": "lowers",
        "label": "Nurse staffing hours",
        "contribution_logodds": -0.2,
    }
)
CITATION = Citation(
    evidence_id="citation:015009:2026-03-14:F0689",
    **STAMP,
    ccn="015009",
    survey_date="2026-03-14",  # type: ignore[arg-type]
    ftag="F0689",
    deficiency_category="Accidents",
    scope_severity="G",
    is_standard=True,
    is_complaint=False,
    correction_date=None,
)


def sections(**bodies: str) -> list[Section]:
    text = {title: f"{title}: plain text from the records." for title in SECTIONS} | bodies
    return [Section(title=t, body=b) for t, b in text.items()]


def brief(**update: object) -> InvestigationBrief:
    """A brief built from the records alone, as the fallback template will build it (F3)."""
    fields: dict[str, object] = {
        "risk": Risk(
            p=SCORE.p,
            risk_decile=SCORE.risk_decile,
            risk_percentile=SCORE.risk_percentile,
            evidence_id=SCORE.evidence_id,
        ),
        "summary": "In the riskiest tenth of facilities this month, at the 96th percentile, with a 31% estimated probability.",
        "drivers": [Driver.from_reason(RAISES), Driver.from_reason(LOWERS)],
        "sections": sections(),
        "evidence_ids": evidence_ids_of([SCORE, RAISES, LOWERS, CITATION]),
    }
    return InvestigationBrief.model_validate(fields | update)


# ----------------------------------------------------------------------------- the input


def test_the_input_trims_and_upper_cases_the_ccn_and_defaults_to_an_overview():
    inp = InvestigationInput.model_validate({"ccn": " 01500a "})
    assert (inp.ccn, inp.question_type) == ("01500A", "overview")


@pytest.mark.parametrize(
    "raw",
    [
        {"ccn": "15009"},
        {"ccn": "015009", "question_type": "why is it risky?"},
        {"ccn": "015009", "question": "free text"},
    ],
)
def test_the_input_refuses_a_bad_ccn_free_text_and_unknown_fields(raw):
    with pytest.raises(ValidationError):
        InvestigationInput.model_validate(raw)


# ----------------------------------------------------------------------------- the output


def test_a_brief_built_from_the_records_fills_every_part():
    b = brief()
    assert b.risk is not None and b.risk.evidence_id == SCORE.evidence_id
    assert [d.direction for d in b.drivers] == ["raises", "lowers"]
    assert [s.title for s in b.sections] == list(SECTIONS)
    assert b.caveat and b.fallback is False


def test_a_facility_with_no_score_this_month_has_no_risk():
    assert brief(risk=None).risk is None


def test_the_risk_must_be_a_probability_a_decile_and_a_percentile():
    for bad in ({"p": 31.2}, {"risk_decile": 11}, {"risk_percentile": 101.0}):
        with pytest.raises(ValidationError):
            Risk.model_validate(
                {
                    "p": 0.31,
                    "risk_decile": 1,
                    "risk_percentile": 96.0,
                    "evidence_id": SCORE.evidence_id,
                }
                | bad
            )


def test_the_risk_cites_a_score_record_and_uses_its_field_names():
    with pytest.raises(ValidationError):
        Risk.model_validate(
            {
                "p": 0.31,
                "risk_decile": 1,
                "risk_percentile": 96.0,
                "evidence_id": RAISES.evidence_id,
            }
        )
    assert set(Risk.model_fields) - {"evidence_id"} <= set(
        FacilityScore.model_fields
    )  # so B4 can match by name


def test_the_driver_limits_match_what_the_scorer_explains():
    explain = load_ml_config().explain
    assert (explain.top_raise, explain.top_lower) == (MAX_RAISES, MAX_LOWERS)


def test_a_brief_lists_at_most_the_drivers_the_scorer_explains():
    with pytest.raises(ValidationError):
        brief(drivers=[Driver.from_reason(RAISES)] * (MAX_RAISES + MAX_LOWERS + 1))


def test_distinct_drivers_within_the_limits_pass():
    check_drivers(brief(), None)


def raises(rank: int) -> Driver:
    return Driver(direction="raises", evidence_id=f"reason:015009:{V}:raises:{rank}")


@pytest.mark.parametrize(
    ("drivers", "problem"),
    [
        ([Driver.from_reason(RAISES), Driver.from_reason(RAISES)], "more than once"),
        ([raises(r) for r in range(1, MAX_RAISES + 2)], f"list at most {MAX_RAISES}"),
    ],
)
def test_a_repeated_driver_or_too_many_in_one_direction_goes_back_to_the_model(drivers, problem):
    with pytest.raises(ModelRetry, match=problem):
        check_drivers(brief(drivers=drivers), None)


def test_the_brief_built_from_the_records_passes_the_language_check():
    check_language(brief(), load_language_rules(), AGENT)


def _objects(schema: object):
    if isinstance(schema, dict):
        if "properties" in schema:
            yield schema
        for key, value in schema.items():
            yield from _objects(list(value.values()) if key == "properties" else value)
    elif isinstance(schema, list):
        for value in schema:
            yield from _objects(value)


def test_the_model_must_write_every_field_and_no_id_pattern_lets_it_stop_short():
    # live on gpt-oss (llm-eval run 47013475607): with only `risk` and `summary` required, the constrained answer
    # left out `sections`; a pattern is matched against the whole string, so `^score:` allowed only "score:"
    schema = _output_schema(InvestigationBrief)
    objects = list(_objects(schema))
    assert len(objects) == 4  # the brief, its risk, a driver, a section
    for obj in objects:
        assert sorted(obj["required"]) == sorted(obj["properties"])
    assert "pattern" not in json.dumps(schema)


def test_the_model_never_sees_the_stamped_or_copied_fields():
    schema = _output_schema(InvestigationBrief)
    assert set(schema["properties"]) == {"evidence_ids", "risk", "summary", "drivers", "sections"}
    # a driver's label is copied from its reason record
    assert set(schema["properties"]["drivers"]["items"]["properties"]) == {
        "direction",
        "evidence_id",
    }


# ----------------------------------------------------------------------------- B7: structure


def test_a_complete_brief_passes_the_structure_check():
    check_structure(brief(), None)


def test_the_model_must_write_exactly_the_three_sections():
    # required isn't non-empty (#175 review): `sections: []` would be the shortest legal answer, so the schema fixes
    # the count and the titles
    items = _output_schema(InvestigationBrief)["properties"]["sections"]
    assert items["minItems"] == items["maxItems"] == 3
    assert sorted(items["items"]["properties"]["title"]["enum"]) == sorted(SECTIONS)
    for wrong in (
        sections()[:2],
        [*sections(), sections()[0]],
        [*sections()[:2], Section(title="Verdict", body="x")],
    ):
        with pytest.raises(ValidationError):
            brief(sections=wrong)


@pytest.mark.parametrize(
    ("update", "problem"),
    [
        (
            {"sections": [*sections()[:2], Section(title="Penalties", body="again")]},
            "appears 2 times",
        ),
        ({"summary": "Too short."}, "'summary' is"),
        ({"sections": sections(Penalties="x" * 801)}, "the limit is 800"),
    ],
)
def test_a_missing_repeated_extra_or_overlong_part_goes_back_to_the_model(update, problem):
    with pytest.raises(ModelRetry, match=problem):
        check_structure(brief(**update), None)


@pytest.mark.parametrize(
    ("question_type", "title", "chars"),
    [("citations", "Recent citations", 2000), ("penalties", "Penalties", 1400)],
)
def test_the_asked_about_section_may_go_into_more_depth(question_type, title, chars):
    long = sections(**{title: "x" * chars})
    check_structure(brief(question_type=question_type, sections=long), None)
    with pytest.raises(ModelRetry, match=f"the section {title!r} is {chars} characters"):
        check_structure(brief(question_type="overview", sections=long), None)
    with pytest.raises(ModelRetry, match="the limit is"):
        check_structure(
            brief(question_type=question_type, sections=sections(**{title: "x" * (chars + 1)})),
            None,
        )


def test_the_other_sections_stay_short_when_one_is_asked_about():
    with pytest.raises(ModelRetry, match="the limit is 800"):
        check_structure(
            brief(question_type="citations", sections=sections(Penalties="x" * 801)), None
        )


# ----------------------------------------------------------------------------- F2: the prompt


def test_the_prompt_loads_at_version_2():
    assert load_prompt(AGENT).version == 2


def test_the_prompt_says_the_tools_take_no_ccn_and_what_is_already_given():
    text = load_prompt(AGENT).instructions
    assert "for the CCN" not in text
    assert "already in the evidence block" in text


def test_the_prompt_states_the_section_limits_the_checks_use():
    text = load_prompt(AGENT).instructions
    for title, limits in [*SECTIONS.items(), *DEEPER.values()]:
        assert re.search(rf"\b{limits.max_chars}\b", text), title



def _schema_names(schema: object) -> set[str]:
    """Every property name in a JSON schema, at any depth."""
    if isinstance(schema, list):
        return set().union(*(_schema_names(s) for s in schema)) if schema else set()
    if not isinstance(schema, dict):
        return set()
    names = set(schema.get("properties", {}))
    return names.union(*(_schema_names(v) for v in schema.values()))


def test_the_prompt_shows_the_exact_answer_shape():
    # json_schema's tool phase is unconstrained: the model's first answer parses only if it knows the exact shape;
    # one that doesn't goes to the constrained call, where gpt-oss padded with whitespace live (#161)
    text = load_prompt(AGENT).instructions
    for name in _schema_names(_output_schema(InvestigationBrief)):
        assert f'"{name}"' in text, name
    for title in SECTIONS:
        assert f'"title": "{title}"' in text, title
    assert re.search(rf"\b{SUMMARY.max_chars}\b", text)

def test_the_prompt_says_decile_1_is_the_riskiest():
    assert "Decile 1 is the riskiest tenth" in load_prompt(AGENT).system


def test_the_prompt_names_every_question_type_section_and_tool():
    text = load_prompt(AGENT).instructions
    for name in [*get_args(QuestionType), *SECTIONS]:
        assert name in text, name
    for tool in (
        "get_facility_score",
        "get_reasons",
        "get_citations",
        "get_penalties",
        "get_chain",
    ):
        assert f"`{tool}`" in text, tool
