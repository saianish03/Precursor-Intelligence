"""Agent 1 on run_agent (docs/AGENTS_PLAN.md F3): its tools bound to one CCN, its checks, its fallback and Agent 2
as a tool. On toy evidence and the scripted chat model, under both structured-output methods: no network, no cost."""

from __future__ import annotations

import asyncio
from datetime import date
from typing import Annotated, Any

import polars as pl
import pytest
from corpus_fakes import lookup_frame
from evidence_fakes import PREFIX, V, toy_tables, write_evidence
from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolArg, tool
from pydantic import BaseModel

from precursorintelligence.agents.cache import InMemoryAnswerCache
from precursorintelligence.agents.corpus import (
    Corpus,
    corpus_version,
    passages_from_lookup,
    serialize_passages,
)
from precursorintelligence.agents.counter import InMemoryDailyCounter
from precursorintelligence.agents.evidence_retriever import evidence_retriever
from precursorintelligence.agents.facility_investigation import (
    AGENT,
    EVIDENCE_TOOLS,
    InvestigationTools,
    facility_investigation,
    get_chain,
)
from precursorintelligence.agents.model import ModelPair
from precursorintelligence.agents.outputs import AgentOutput
from precursorintelligence.agents.runner import (
    AgentDefinition,
    DataVersion,
    RunDeps,
    Runtime,
    run_agent,
)
from precursorintelligence.agents.settings import load_agents_settings
from precursorintelligence.agents.testing import (
    ScriptedChatModel,
    Step,
    answer,
    call_tool,
    check_fallback,
)
from precursorintelligence.agents.tools.evidence import EvidenceTools, TextRecord
from precursorintelligence.agents.tools.source import ParquetEvidenceSource

DATA = DataVersion(v=V, evidence_manifest_sha="a" * 64, corpus_version="corpus-1")
DAY = date(2026, 12, 1)
CCN = "015009"
SCORE = f"score:{CCN}:{V}"
REASONS = [f"reason:{CCN}:{V}:raises:1", f"reason:{CCN}:{V}:raises:2", f"reason:{CCN}:{V}:lowers:1"]
CITATIONS = [f"citation:{CCN}:2026-01-20:F0880", f"citation:{CCN}:2025-03-04:F0689"]
PENALTIES = [
    f"penalty:{CCN}:2025-09-01:payment_denial:1",
    f"penalty:{CCN}:2025-05-01:fine:1",
    f"penalty:{CCN}:2025-05-01:fine:2",
]
METHODS = pytest.mark.parametrize("method", ["json_schema", "function_calling"])


def evidence(store, tables=None) -> EvidenceTools:
    write_evidence(store, tables)
    return EvidenceTools(ParquetEvidenceSource.open(store, PREFIX), timeout_s=5)


def runtime(model: ScriptedChatModel, method: str = "json_schema") -> Runtime:
    s = load_agents_settings()
    s.model.structured_output_method = method  # type: ignore[assignment]
    return Runtime(
        settings=s,
        model=ModelPair(primary=model, primary_id=s.model.primary),
        cache=InMemoryAnswerCache(),
        counter=InMemoryDailyCounter(run_cap=10, spend_stop_usd=2.0),
        today=lambda: DAY,
    )


def run(
    rt: Runtime,
    tools: InvestigationTools,
    ccn: str = CCN,
    definition=None,
    question_type: str = "overview",
):
    return asyncio.run(
        run_agent(
            rt,
            definition or facility_investigation(),
            {"ccn": ccn, "question_type": question_type},
            data=DATA,
            tools=tools,
            request_id="r",
        )
    )


def brief(**update: Any) -> Step:
    """A valid brief for 015009 on the toy evidence: every number, direction and ID matches its record."""
    fields: dict[str, Any] = {
        "risk": {"p": 0.42, "risk_decile": 1, "risk_percentile": 100.0, "evidence_id": SCORE},
        "summary": (
            "In the riskiest tenth of facilities this month, at the 100th percentile, with a 42% estimated "
            "probability. Complaints raise its risk most."
        ),
        "drivers": [
            {"direction": "raises", "evidence_id": REASONS[0]},
            {"direction": "raises", "evidence_id": REASONS[1]},
            {"direction": "lowers", "evidence_id": REASONS[2]},
        ],
        "sections": [
            {
                "title": "Recent citations",
                "body": "F0880 at scope and severity D on 2026-01-20, and F0689 at G on 2025-03-04.",
                "evidence_ids": CITATIONS,
            },
            {
                "title": "Penalties",
                "body": "Two fines of $6,500 on 2025-05-01, and a payment denial for 30 days from 2025-09-01.",
                "evidence_ids": PENALTIES,
            },
            {
                "title": "What to look at",
                "body": "Check how the facility corrected its G-level citation and whether complaints continue.",
                "evidence_ids": [CITATIONS[1]],
            },
        ],
        "evidence_ids": [SCORE, *REASONS, *CITATIONS, *PENALTIES],
    }
    return answer(**(fields | update))


def investigate() -> list[Step]:
    return [call_tool("get_reasons"), call_tool("get_citations"), call_tool("get_penalties")]


def scripted(*steps: Step) -> ScriptedChatModel:
    return ScriptedChatModel(steps={"get_reasons": list(steps)})


def runs_today(rt: Runtime) -> int:
    return asyncio.run(rt.counter.usage(DAY)).runs


# ----------------------------------------------------------------------------- the run


@METHODS
def test_the_agent_answers_from_its_tools(store, method):
    rt = runtime(scripted(*investigate(), brief()), method)
    out = run(rt, InvestigationTools(evidence(store), CCN))
    assert not out.fallback and out.validation_failures == ()
    b = out.output
    assert (b.ccn, b.question_type, b.data_as_of, b.fallback) == (CCN, "overview", V, False)
    assert (
        b.drivers[0].label == "Complaints"
    )  # copied from the reason record, never written by the model


def test_the_score_citations_and_penalties_are_fetched_before_the_model_is_asked(store):
    model = scripted(*investigate(), brief())
    run(runtime(model), InvestigationTools(evidence(store), CCN))
    first = " ".join(str(m.content) for m in model.calls[0][0])
    assert all(i in first for i in (SCORE, *CITATIONS, *PENALTIES))


def test_the_model_sees_tools_that_take_no_ccn(store):
    model = scripted(*investigate(), brief())
    run(runtime(model), InvestigationTools(evidence(store), CCN))
    offered = {
        t["function"]["name"]: t["function"]["parameters"] for t in model.calls[0][1]["tools"]
    }
    assert set(offered) == {t.name for t in EVIDENCE_TOOLS}
    assert all(not params.get("properties") for params in offered.values())


def test_get_chain_reads_the_facilitys_own_chain(store):
    rt = runtime(scripted())
    ev = evidence(store)

    def chain_of(ccn: str):
        deps = RunDeps(
            runtime=rt, agent=AGENT, data=DATA, request_id="r", tools=InvestigationTools(ev, ccn)
        )
        return asyncio.run(get_chain.ainvoke({"deps": deps}))

    assert chain_of(CCN).evidence_id == f"chain:C1:{V}"
    assert chain_of("450123") is None  # no chain


def test_tools_bound_to_another_facility_are_refused(store):
    with pytest.raises(ValueError, match="bound to 01A193"):
        run(runtime(scripted()), InvestigationTools(evidence(store), "01A193"))


# ----------------------------------------------------------------------------- the checks


@METHODS
def test_a_brief_that_leaves_out_the_facilitys_score_goes_back_once(store, method):
    rt = runtime(scripted(*investigate(), brief(risk=None), brief()), method)
    out = run(rt, InvestigationTools(evidence(store), CCN))
    assert not out.fallback
    assert any("fill `risk`" in f for f in out.validation_failures)


def test_a_repeated_driver_goes_back_once(store):
    twice = [{"direction": "raises", "evidence_id": REASONS[0]}] * 2
    out = run(
        runtime(scripted(*investigate(), brief(drivers=twice), brief())),
        InvestigationTools(evidence(store), CCN),
    )
    assert not out.fallback
    assert any("more than once" in f for f in out.validation_failures)


@pytest.mark.parametrize(
    ("update", "check"),
    [
        ({"evidence_ids": [SCORE, "citation:015009:2020-01-01:F0001"]}, "B3:"),
        (
            {
                "summary": "In the riskiest tenth of facilities this month, at the 100th percentile, with a 55% "
                "estimated probability."
            },
            "B4:",
        ),
        ({"drivers": [{"direction": "lowers", "evidence_id": REASONS[0]}]}, "B5:"),
        (
            {
                "summary": "A high risk facility at the 100th percentile, with a 42% estimated probability."
            },
            "B8:",
        ),
    ],
)
def test_a_made_up_id_wrong_number_flipped_driver_or_band_word_goes_back_once(store, update, check):
    out = run(
        runtime(scripted(*investigate(), brief(**update), brief())),
        InvestigationTools(evidence(store), CCN),
    )
    assert not out.fallback
    assert any(f.startswith(check) for f in out.validation_failures), out.validation_failures


RISK = {"p": 0.42, "risk_decile": 1, "risk_percentile": 100.0, "evidence_id": SCORE}


@pytest.mark.parametrize(
    "wrong",
    [
        {"p": 0.55},
        {"risk_decile": 3},
        {"risk_percentile": 12.0},
        {"evidence_id": "score:01A193:2026-10"},
    ],
)
def test_risk_must_copy_the_facilitys_score_record(store, wrong):
    out = run(
        runtime(scripted(*investigate(), brief(risk=RISK | wrong), brief())),
        InvestigationTools(evidence(store), CCN),
    )
    assert not out.fallback
    assert any("`risk` must" in f for f in out.validation_failures), out.validation_failures


def test_risk_may_round_within_the_numbers_config(store):
    rounded = RISK | {"p": 0.4201, "risk_percentile": 99.6}
    out = run(
        runtime(scripted(*investigate(), brief(risk=rounded))),
        InvestigationTools(evidence(store), CCN),
    )
    assert not out.fallback and out.validation_failures == ()


def test_an_unscored_facility_is_briefed_with_no_risk_and_a_made_up_one_goes_back(store):
    empty = [
        {"title": t, "body": f"No {t.lower()} records are in the evidence.", "evidence_ids": []}
        for t in ("Recent citations", "Penalties", "What to look at")
    ]
    none = answer(
        risk=None, summary="This facility has no score this month.", sections=empty, evidence_ids=[]
    )
    made_up = answer(
        risk={**RISK, "evidence_id": f"score:999999:{V}"},
        summary="This facility has no score this month.",
        sections=empty,
        evidence_ids=[],
    )
    out = run(
        runtime(scripted(*investigate(), made_up, none)),
        InvestigationTools(evidence(store), "999999"),
        "999999",
    )
    assert not out.fallback and out.output.risk is None
    assert any(f.startswith("B3:") for f in out.validation_failures)


def test_the_model_may_fetch_the_score_and_the_chain_and_cite_the_chain(store):
    chain = f"chain:C1:{V}"
    look = {
        "title": "What to look at",
        "body": "Its chain has 2 facilities; check whether the other one shares its complaint history.",
        "evidence_ids": [chain],
    }
    reply = brief()
    model = scripted(
        call_tool("get_facility_score"),
        call_tool("get_chain"),
        *investigate(),
        lambda m, s: _with_section(reply(m, s), look, cite=chain),
    )
    out = run(runtime(model), InvestigationTools(evidence(store), CCN))
    assert not out.fallback, out.validation_failures
    assert chain in out.output.evidence_ids


def uncited(*titles: str) -> list[dict[str, Any]]:
    """The valid brief's sections, with ``titles`` citing nothing."""
    sections = {
        "Recent citations": CITATIONS,
        "Penalties": PENALTIES,
        "What to look at": [CITATIONS[1]],
    }
    bodies = {
        "Recent citations": "F0880 at scope and severity D on 2026-01-20, and F0689 at G on 2025-03-04.",
        "Penalties": "It was fined repeatedly, and its payments were denied.",
        "What to look at": "Check how the facility corrected its G-level citation.",
    }
    return [
        {"title": t, "body": bodies[t], "evidence_ids": [] if t in titles else ids}
        for t, ids in sections.items()
    ]


def test_sections_that_make_claims_and_cite_nothing_go_back_once(store):
    bad = brief(sections=uncited("Recent citations", "Penalties", "What to look at"))
    out = run(
        runtime(scripted(*investigate(), bad, brief())), InvestigationTools(evidence(store), CCN)
    )
    assert not out.fallback
    assert any("cite no records" in f for f in out.validation_failures), out.validation_failures


def test_a_model_that_never_fetches_the_penalties_still_cites_them(store):
    # citations and penalties are gathered, so "Penalties" can't go uncited by the model skipping get_penalties
    bad = brief(sections=uncited("Penalties"))
    out = run(
        runtime(scripted(call_tool("get_reasons"), bad, brief())),
        InvestigationTools(evidence(store), CCN),
    )
    assert any("['Penalties']" in f for f in out.validation_failures), out.validation_failures


def test_the_question_type_is_echoed_from_the_input(store):
    out = asyncio.run(
        run_agent(
            runtime(scripted(*investigate(), brief())),
            facility_investigation(),
            {"ccn": CCN, "question_type": "penalties"},
            data=DATA,
            tools=InvestigationTools(evidence(store), CCN),
            request_id="r",
        )
    )
    assert out.output.question_type == "penalties"


def test_only_the_asked_about_section_may_run_long(store):
    # 1500 characters: over the overview limit for "Recent citations" (1200), within the citations one (2000)
    body = ("The facility was cited for accidents and for infection control. " * 24)[:1500]
    long = brief(
        sections=[
            {"title": "Recent citations", "body": body, "evidence_ids": CITATIONS},
            {
                "title": "Penalties",
                "body": "Two fines and a payment denial.",
                "evidence_ids": PENALTIES,
            },
            {
                "title": "What to look at",
                "body": "Check how the facility corrected its most serious citation.",
                "evidence_ids": [CITATIONS[1]],
            },
        ]
    )
    out = run(
        runtime(scripted(*investigate(), long)),
        InvestigationTools(evidence(store), CCN),
        question_type="citations",
    )
    assert not out.fallback and not out.validation_failures
    rt = runtime(scripted(*investigate(), long, brief()))
    out = run(rt, InvestigationTools(evidence(store), CCN))
    assert not out.fallback
    assert any(f.startswith("B7:") and "the limit is 1200" in f for f in out.validation_failures)


@METHODS
def test_two_bad_briefs_end_in_the_checked_fallback(store, method):
    rt = runtime(scripted(*investigate(), brief(risk=None), brief(risk=None)), method)
    out = run(rt, InvestigationTools(evidence(store), CCN))
    assert out.fallback and out.output.fallback
    assert out.output.risk is not None and out.output.risk.evidence_id == SCORE
    assert runs_today(rt) == 0  # a fallback gives its run back


# ----------------------------------------------------------------------------- B9: the fallback


@pytest.mark.parametrize("ccn", [CCN, "01A193", "450123", "450124", "999999"])
def test_the_fallback_passes_every_check_for_every_kind_of_facility(store, ccn):
    # 015009: drivers, citations, penalties and a chain; 01A193: a chain only; 450123: one citation;
    # 450124: no name; 999999: no score this month
    out = asyncio.run(
        check_fallback(
            runtime(scripted()),
            facility_investigation(),
            {"ccn": ccn},
            data=DATA,
            tools=InvestigationTools(evidence(store), ccn),
        )
    )
    assert out.fallback and out.ccn == ccn
    assert (out.risk is None) == (ccn == "999999")


def test_the_fallback_fits_a_long_history_into_its_sections(store):
    tables = toy_tables()
    tables["citations"] = pl.DataFrame(
        {
            "ccn": [CCN] * 30,
            "survey_date": [date(2025, 1, 1 + i) for i in range(30)],
            "ftag": [f"F0{600 + i}" for i in range(30)],
            "deficiency_category": ["Quality of Life and Care Deficiencies"] * 30,
            "scope_severity": ["G"] * 30,
            "is_standard": [True] * 30,
            "is_complaint": [False] * 30,
            "correction_date": [None] * 30,
        },
        schema_overrides={"correction_date": pl.Date},
    )
    tables["penalties"] = pl.DataFrame(
        {
            "ccn": [CCN] * 12,
            "penalty_date": [date(2025, 2, 1 + i) for i in range(12)],
            "penalty_type": ["Fine"] * 12,
            "fine_amount": [1000.0 + i for i in range(12)],
            "payment_denial_start_date": [None] * 12,
            "payment_denial_length_days": [None] * 12,
            "dup_seq": [1] * 12,
        },
        schema_overrides={
            "payment_denial_start_date": pl.Date,
            "payment_denial_length_days": pl.Float64,
        },
    )
    out = asyncio.run(
        check_fallback(
            runtime(scripted()),
            facility_investigation(),
            {"ccn": CCN},
            data=DATA,
            tools=InvestigationTools(evidence(store, tables), CCN),
        )
    )
    bodies = {s.title: s for s in out.sections}
    assert bodies["Recent citations"].body.startswith("30 health citations")
    assert len(bodies["Recent citations"].evidence_ids) == 30
    assert bodies["Penalties"].body.startswith("12 penalties")


def test_the_fallback_summary_fits_its_limit_with_the_longest_real_labels(store):
    labels = [
        "severity points of the worst citation at the survey before the last (0 up to 150)",
        "month is on or after the February 2026 quality-measure definition change",
        "share of the state's facilities with harm-level citations in the last 12 months",
    ]
    tables = toy_tables()
    tables["facility_reasons"] = pl.DataFrame(
        {
            "ccn": [CCN] * 3,
            "direction": ["raises"] * 3,
            "rank": [1, 2, 3],
            "feature": ["a", "b", "c"],
            "feature_value": ["x" * 60] * 3,
            "contribution_logodds": [0.5, 0.4, 0.3],
            "label": labels,
            "model_version": [3] * 3,
            "gold_run_id": [tables["facility_scores"]["gold_run_id"][0]] * 3,
        }
    )
    out = asyncio.run(
        check_fallback(
            runtime(scripted()),
            facility_investigation(),
            {"ccn": CCN},
            data=DATA,
            tools=InvestigationTools(evidence(store, tables), CCN),
        )
    )
    assert len(out.summary) <= 600
    assert labels[0] in out.summary  # the strongest driver still named


def test_the_fallback_names_a_fine_with_no_amount_as_a_fine(store):
    tables = toy_tables()
    tables["penalties"] = tables["penalties"].with_columns(
        fine_amount=pl.lit(None, dtype=pl.Float64)
    )
    out = asyncio.run(
        check_fallback(
            runtime(scripted()),
            facility_investigation(),
            {"ccn": CCN},
            data=DATA,
            tools=InvestigationTools(evidence(store, tables), CCN),
        )
    )
    penalties = next(s.body for s in out.sections if s.title == "Penalties")
    assert penalties.count("a fine (amount not reported)") == 2 and "a payment denial" in penalties


# ----------------------------------------------------------------------------- Agent 2 as a tool


PASSAGE = "passage:cms_tag:F0689:2021-01"


class Question(BaseModel):
    question: str


class Quotes(AgentOutput):
    answer: str


@tool
async def lookup_passage(question: str, deps: Annotated[RunDeps, InjectedToolArg]) -> TextRecord:
    """The stand-in retriever's own tool."""
    return TextRecord(
        evidence_id=PASSAGE, text="The facility must ensure that the resident environment ..."
    )


async def abstain(inp: Question, deps: RunDeps) -> Quotes:
    return Quotes(answer="No passage answers this.")


STAND_IN = AgentDefinition(
    name="evidence_retriever",
    input_type=Question,
    output_type=Quotes,
    fallback=abstain,
    tools=[lookup_passage],
    uses_corpus=True,
)


def test_without_agent_2_there_is_no_regulation_tool_and_no_corpus_in_the_key():
    d = facility_investigation()
    assert [t.name for t in d.tools] == [t.name for t in EVIDENCE_TOOLS]
    assert not d.uses_corpus


@METHODS
def test_agent_2_answers_as_a_tool_and_its_passage_can_be_cited(store, method):
    look = {
        "title": "What to look at",
        "body": "Compare the G-level citation with what the regulation requires.",
        "evidence_ids": [CITATIONS[1], PASSAGE],
    }
    with_passage = brief()
    model = ScriptedChatModel(
        steps={
            "get_reasons": [
                *investigate(),
                call_tool("ask_regulation", question="What does F0689 require?"),
                lambda m, s: _with_section(with_passage(m, s), look),
            ],
            "lookup_passage": [
                call_tool("lookup_passage", question="F0689"),
                answer(answer="It requires a safe environment.", evidence_ids=[PASSAGE]),
            ],
        }
    )
    rt = runtime(model, method)
    out = run(
        rt,
        InvestigationTools(evidence(store), CCN, regulation="corpus"),
        definition=facility_investigation(STAND_IN),
    )
    assert not out.fallback, out.validation_failures
    assert PASSAGE in out.output.evidence_ids
    assert runs_today(rt) == 2  # Agent 1 and the nested Agent 2 run
    assert any(PASSAGE in str(m.content) for m in model.calls[-1][0] if isinstance(m, ToolMessage))


def test_agent_2_is_asked_at_most_k_times_and_not_at_all_without_its_tools(store):
    model = ScriptedChatModel(
        steps={
            "get_reasons": [
                call_tool("ask_regulation", question="one"),
                call_tool("ask_regulation", question="two"),  # over k = 1
                *investigate(),
                brief(),
            ],
            "lookup_passage": [
                call_tool("lookup_passage", question="one"),
                answer(answer="a", evidence_ids=[PASSAGE]),
            ],
        }
    )
    rt = runtime(model)
    rt.settings.limits.max_subagent_calls = 1
    out = run(
        rt,
        InvestigationTools(evidence(store), CCN, regulation="corpus"),
        definition=facility_investigation(STAND_IN),
    )
    assert not out.fallback
    assert runs_today(rt) == 2  # the second Agent 2 run never started
    texts = [str(m.content) for m in model.calls[-1][0] if isinstance(m, ToolMessage)]
    assert any("at most 1 times" in t for t in texts)

    model = scripted(call_tool("ask_regulation", question="one"), *investigate(), brief())
    out = run(
        runtime(model),
        InvestigationTools(evidence(store), CCN),
        definition=facility_investigation(STAND_IN),
    )
    assert not out.fallback
    assert any(
        "unavailable" in str(m.content) for m in model.calls[-1][0] if isinstance(m, ToolMessage)
    )


def test_the_real_agent_2_answers_as_a_tool_and_its_passage_can_be_cited(store):
    # Agent 2 as ported (one gathered search, one structured call) inside Agent 1: its quotes cite evidence_id,
    # its answer's evidence_ids join Agent 1's ledger, and the nested run counts
    ps = passages_from_lookup(lookup_frame())
    corpus = Corpus(version=corpus_version(serialize_passages(ps)), passages=tuple(ps))
    quote = corpus.get(PASSAGE)
    assert quote is not None
    look = {
        "title": "What to look at",
        "body": "Compare the G-level citation with what the regulation requires.",
        "evidence_ids": [CITATIONS[1], PASSAGE],
    }
    agent_2 = {
        "abstained": False,
        "quotes": [{"evidence_id": PASSAGE, "text": quote.text}],
        "claims": [{"claim": "The regulation requires supervision.", "evidence_ids": [PASSAGE]}],
    }
    with_passage = brief()
    model = ScriptedChatModel(
        steps={
            "get_reasons": [
                *investigate(),
                call_tool("ask_regulation", question="What does F689 say about supervision?"),
                lambda m, s: _with_section(with_passage(m, s), look),
            ],
            "final_answer": [answer(**agent_2)],  # Agent 2's call offers only its answer tool
        }
    )
    rt = runtime(model, "function_calling")
    out = run(
        rt,
        InvestigationTools(evidence(store), CCN, regulation=corpus),
        definition=facility_investigation(evidence_retriever()),
    )
    assert not out.fallback, out.validation_failures
    assert PASSAGE in out.output.evidence_ids
    assert runs_today(rt) == 2  # Agent 1 and the nested Agent 2 run
    answered = [m for m in model.calls[-1][0] if isinstance(m, ToolMessage)]
    assert any(PASSAGE in str(m.content) and "evidence_ids" in str(m.content) for m in answered)


def _with_section(reply, section: dict[str, Any], cite: str = PASSAGE):
    """The reply with its "What to look at" section replaced, and ``cite`` cited by the answer too."""
    import json

    def patch(fields: dict[str, Any]) -> dict[str, Any]:
        fields["sections"] = [s for s in fields["sections"] if s["title"] != section["title"]] + [
            section
        ]
        fields["evidence_ids"] = [*fields["evidence_ids"], cite]
        return fields

    if reply.tool_calls:
        reply.tool_calls[0]["args"] = patch(dict(reply.tool_calls[0]["args"]))
    else:
        reply.content = json.dumps(patch(json.loads(reply.content)))
    return reply
