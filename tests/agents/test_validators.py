"""Part B's answer checks B4, B5 and B6 and the fallback templates (B9), alone and through run_agent on a scripted
chat model: no paid model, no network."""

from __future__ import annotations

import asyncio
from datetime import date
from typing import Annotated, Any

import pytest
from langchain_core.tools import InjectedToolArg, tool

from precursorintelligence.agents.cache import InMemoryAnswerCache
from precursorintelligence.agents.counter import InMemoryDailyCounter
from precursorintelligence.agents.guardrails import (
    EvidenceInconsistent,
    direction_problems,
    load_language_rules,
    sentences,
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
from precursorintelligence.agents.tools.evidence import FacilityScore, Reason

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
