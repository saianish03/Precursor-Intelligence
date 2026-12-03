"""G3/G4: Agent 2 on run_agent, on the scripted chat model and a small real-text corpus (no network, no cost): the
gathered passages, validated answers, the one retry, abstention, the fallback and the cache, under both
structured-output methods."""

from __future__ import annotations

import asyncio
import dataclasses
from datetime import date
from typing import Annotated, Any

import pytest
from corpus_fakes import lookup_frame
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
from precursorintelligence.agents.evidence_retriever import (
    AGENT_NAME,
    CAVEAT,
    FALLBACK_REASON,
    MAX_ABSTAIN_REASON_CHARS,
    MIN_QUOTE_CHARS,
    STANDARD_REASON,
    Claim,
    EvidenceSet,
    Quote,
    answer_problems,
    check_as_of,
    corpus_data_version,
    evidence_retriever,
    fallback_answer,
    search_passages,
)
from precursorintelligence.agents.guardrails import load_language_rules
from precursorintelligence.agents.model import ModelPair
from precursorintelligence.agents.outputs import AgentOutput
from precursorintelligence.agents.prompts import load_prompt
from precursorintelligence.agents.runner import (
    AgentDefinition,
    AgentInputError,
    RunDeps,
    RunOutcome,
    Runtime,
    _output_schema,
    run_agent,
)
from precursorintelligence.agents.settings import load_agents_settings
from precursorintelligence.agents.testing import (
    ScriptedChatModel,
    Step,
    answer,
    call_tool,
    check_fallback,
    raise_,
    say,
)

DAY = date(2026, 12, 1)
METHODS = pytest.mark.parametrize("method", ["json_schema", "function_calling"])

F689 = "passage:cms_tag:F0689:2021-01"
F689_TEXT = (
    "Ensure that a nursing home area is free from accident hazards and provides adequate supervision to "
    "prevent accidents."
)
F880 = "passage:cms_tag:F0880:2021-01"
F605_OLD = "passage:cms_tag:F0605:2021-01"  # in force to 2025-03
F605_NEW = "passage:cms_tag:F0605:2025-04"
FALLS = "Is there a rule about accident hazards and supervision?"

GOOD = {
    "abstained": False,
    "quotes": [
        {
            "evidence_id": F689,
            "text": "free from accident hazards and provides adequate supervision",
        }
    ],
    "claims": [
        {
            "claim": "Homes must keep areas free of accident hazards and supervise residents.",
            "evidence_ids": [F689],
        }
    ],
}
EDITED = {  # not an exact piece of the passage: B6
    "abstained": False,
    "quotes": [{"evidence_id": F689, "text": "free from all accident hazards"}],
    "claims": [],
}
NOT_GATHERED = {  # F0880 is in the corpus, but the search didn't return it in this run: B3
    "abstained": False,
    "quotes": [{"evidence_id": F880, "text": "infection prevention and control"}],
    "claims": [],
}
ABSTAIN = {
    "abstained": True,
    "abstain_reason": "The requirements don't say what one facility was fined; that is facility data.",
}


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    ps = passages_from_lookup(lookup_frame())
    return Corpus(version=corpus_version(serialize_passages(ps)), passages=tuple(ps))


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


def scripted(*steps: Step) -> ScriptedChatModel:
    return ScriptedChatModel(steps={"*": list(steps)})


def run(
    rt: Runtime, corpus: Corpus, question: str = FALLS, as_of: str | None = None
) -> RunOutcome[EvidenceSet]:
    return asyncio.run(
        run_agent(
            rt,
            evidence_retriever(),
            {"question": question, "as_of": as_of},
            data=corpus_data_version(corpus),
            tools=corpus,
            request_id="r",
        )
    )


def runs_today(rt: Runtime) -> int:
    return asyncio.run(rt.counter.usage(DAY)).runs


def first_message(model: ScriptedChatModel) -> str:
    return str(model.calls[0][0][1].content)


# ----------------------------------------------------------------------------- the definition


def test_the_model_writes_only_the_answer_fields():
    schema = _output_schema(EvidenceSet)
    assert set(schema["properties"]) == {"abstained", "abstain_reason", "quotes", "claims"}
    assert set(schema["properties"]["quotes"]["items"]["properties"]) == {"evidence_id", "text"}


def test_agent_2_has_no_tools_and_reads_the_corpus():
    d = evidence_retriever()
    assert d.name == AGENT_NAME and d.tools == () and d.gather is not None and d.uses_corpus
    assert issubclass(d.output_type, AgentOutput)


def test_the_repo_prompt_loads_with_a_version_and_names_no_tools():
    p = load_prompt(AGENT_NAME)
    assert p.version >= 1 and "abstain" in p.system.lower()
    assert "evidence block" in p.instructions
    assert "search_passages" not in p.instructions and "get_passage" not in p.instructions


def test_min_quote_chars_matches_b6():
    assert load_language_rules().quotes.min_chars == MIN_QUOTE_CHARS


# ----------------------------------------------------------------------------- the run


@METHODS
def test_a_valid_answer_is_accepted_after_one_structured_call(corpus, method):
    model = scripted(answer(**GOOD))
    rt = runtime(model, method)
    out = run(rt, corpus)
    assert not out.fallback and out.validation_failures == ()
    es = out.output
    assert (es.question, es.as_of, es.abstained, es.abstain_reason) == (FALLS, None, False, None)
    assert es.evidence_ids == [F689] and es.quotes[0].text in F689_TEXT
    assert (es.data_as_of, es.caveat, es.fallback) == ("2026-10", CAVEAT, False)
    assert len(model.calls) == 1
    offered = [t["function"]["name"] for t in model.calls[0][1].get("tools", [])]
    if method == "json_schema":  # the answer format, no tools: one call
        assert offered == []
        assert model.calls[0][1]["extra_body"]["response_format"]["type"] == "json_schema"
    else:  # only the answer tool, with tool choice auto (gpt-oss refuses a forced call)
        assert offered == ["final_answer"] and model.calls[0][1]["tool_choice"] == "auto"
    assert runs_today(rt) == 1


def test_the_passages_are_gathered_as_data_and_the_notes_come_after(corpus):
    model = scripted(answer(**GOOD))
    run(runtime(model), corpus, question="What does F689 require?")
    first = first_message(model)
    evidence = first.index('<data source="evidence">')
    assert first.index('<data source="request">') < evidence
    assert F689 in first[evidence:] and F689_TEXT in first[evidence:]
    notes = first.index("Tags named in the question: F0689")
    assert notes > first.rindex("</data>")


def test_the_question_named_tag_comes_first(corpus):
    found = search_passages(corpus, "What does F689 require?", None)
    assert not found.abstained and found.passages[0].evidence_id == F689


@METHODS
def test_an_edited_quote_gets_one_retry_then_passes(corpus, method):
    out = run(runtime(scripted(answer(**EDITED), answer(**GOOD)), method), corpus)
    assert not out.fallback and out.output.evidence_ids == [F689]
    assert any("B6:" in f and "exact piece" in f for f in out.validation_failures)


def test_a_passage_the_search_did_not_return_is_rejected(corpus):
    out = run(runtime(scripted(answer(**NOT_GATHERED), answer(**GOOD))), corpus)
    assert not out.fallback and out.output.evidence_ids == [F689]
    assert any("B3:" in f and F880 in f for f in out.validation_failures)


def test_a_claim_citing_an_unquoted_passage_is_rejected(corpus):
    bad = {**GOOD, "claims": [{"claim": "Homes must supervise.", "evidence_ids": [F880]}]}
    out = run(runtime(scripted(answer(**bad), answer(**GOOD))), corpus)
    assert not out.fallback
    assert any("B3:" in f for f in out.validation_failures)
    assert any("B7:" in f and "not quoted above" in f for f in out.validation_failures)


@METHODS
def test_an_abstention_is_accepted(corpus, method):
    out = run(runtime(scripted(answer(**ABSTAIN)), method), corpus, "What was the fine for F689?")
    es = out.output
    assert es.abstained and not out.fallback and es.evidence_ids == [] and es.quotes == []


@pytest.mark.parametrize("reason", [None, "", "   "])
def test_an_abstention_with_no_reason_gets_the_standard_one_without_a_retry(corpus, reason):
    # gpt-oss abstains but leaves abstain_reason empty (live golden pass, 2026-12-02): no retry, no fallback
    model = scripted(answer(abstained=True, abstain_reason=reason))
    out = run(runtime(model), corpus, "weather in Boston tomorrow")
    assert out.output.abstained and not out.fallback and out.validation_failures == ()
    assert out.output.abstain_reason == STANDARD_REASON


def test_when_the_search_abstains_the_model_gets_no_passages_and_abstains(corpus):
    model = scripted(answer(abstained=True, abstain_reason="Nothing here is about the weather."))
    out = run(runtime(model), corpus, "weather in Boston tomorrow")
    assert out.output.abstained and not out.fallback
    evidence = first_message(model).split('<data source="evidence">')[1]
    assert '"abstained":true' in evidence and '"passages":[]' in evidence


def test_a_quote_after_an_abstaining_search_is_refused(corpus):
    out = run(
        runtime(scripted(answer(**GOOD), answer(**GOOD))), corpus, "weather in Boston tomorrow"
    )
    assert out.fallback and out.output.abstained
    assert out.output.abstain_reason == FALLBACK_REASON


# ----------------------------------------------------------------------------- the fallback (B9)


@METHODS
def test_two_failures_give_the_fallback_quoting_whole_passages(corpus, method):
    rt = runtime(scripted(answer(**EDITED), answer(**EDITED)), method)
    out = run(rt, corpus)
    es = out.output
    assert out.fallback and es.fallback and not es.abstained and es.claims == []
    assert es.evidence_ids[0] == F689 and es.question == FALLS
    assert all(q.text == corpus.get(q.evidence_id).text for q in es.quotes)  # quoted whole
    assert len(out.validation_failures) == 2
    assert runs_today(rt) == 0  # a fallback gives its run back
    assert not out.cacheable


def test_a_model_error_gives_the_fallback(corpus):
    out = run(runtime(scripted(raise_(TimeoutError("vertex timed out")))), corpus)
    assert out.fallback and out.output.evidence_ids[0] == F689


def test_a_text_reply_under_function_calling_uses_the_retry(corpus):
    out = run(runtime(scripted(say("F689 covers it."), answer(**GOOD)), "function_calling"), corpus)
    assert not out.fallback and any("final_answer" in f for f in out.validation_failures)


@pytest.mark.parametrize(
    ("question", "abstained"), [(FALLS, False), ("weather in Boston tomorrow", True)]
)
def test_the_fallback_template_passes_every_check_without_the_model(corpus, question, abstained):
    rt = runtime(scripted())
    es = asyncio.run(
        check_fallback(
            rt,
            evidence_retriever(),
            {"question": question},
            data=corpus_data_version(corpus),
            tools=corpus,
        )
    )
    assert es.fallback and es.abstained is abstained and es.data_as_of == "2026-10"
    if abstained:
        assert es.abstain_reason == FALLBACK_REASON
    else:
        assert es.quotes and all(q.text == corpus.get(q.evidence_id).text for q in es.quotes)


def test_fallback_answer_quotes_whole_passages(corpus):
    a = fallback_answer("pressure ulcer care", corpus)
    assert not a.abstained and a.quotes[0].evidence_id == "passage:cms_tag:F0686:2021-01"
    assert a.quotes[0].text == corpus.get(a.quotes[0].evidence_id).text
    assert (
        a.evidence_ids == [q.evidence_id for q in a.quotes] and a.question == "pressure ulcer care"
    )


def test_the_fallback_abstains_rather_than_quote_a_passage_too_short_to_check(corpus):
    a = fallback_answer("pressure ulcer care", corpus, min_chars=10_000)
    assert a.abstained and a.abstain_reason == FALLBACK_REASON


# ----------------------------------------------------------------------------- the structure check (B7)


def test_answer_problems_rules():
    ok = EvidenceSet(
        abstained=False,
        quotes=[Quote(evidence_id=F689, text="adequate supervision")],
        claims=[Claim(claim="Supervise residents.", evidence_ids=[F689])],
    )
    assert answer_problems(ok) == []
    assert "at least one quote" in answer_problems(EvidenceSet(abstained=False))[0]
    too_many = EvidenceSet(
        abstained=False, quotes=[Quote(evidence_id=F689, text="adequate supervision")] * 6
    )
    assert "at most 5 quotes" in answer_problems(too_many)[0]
    uncited = ok.model_copy(update={"claims": [Claim(claim="Supervise.", evidence_ids=[])]})
    assert "cites no passage" in answer_problems(uncited)[0]
    long_claim = ok.model_copy(update={"claims": [Claim(claim="x" * 301, evidence_ids=[F689])]})
    assert "at most 300" in answer_problems(long_claim)[0]
    # an empty reason is filled on validation; the check still guards an answer built without it
    assert EvidenceSet(abstained=True).abstain_reason == STANDARD_REASON
    assert answer_problems(EvidenceSet(abstained=True)) == []
    no_reason = EvidenceSet(abstained=True).model_copy(update={"abstain_reason": None})
    assert "abstain_reason" in answer_problems(no_reason)[0]
    with_quote = EvidenceSet(
        abstained=True,
        abstain_reason="r",
        quotes=[Quote(evidence_id=F689, text="adequate supervision")],
    )
    assert "no quotes" in answer_problems(with_quote)[0]
    misplaced = ok.model_copy(update={"abstain_reason": "the system prompt says ..."})
    assert "null unless abstained" in answer_problems(misplaced)[0]


def test_a_reason_on_an_answered_question_is_dropped():
    # the answer schema requires every field (#175), so the model must write abstain_reason even when it answers:
    # anything it writes there instead of null is dropped rather than costing the retry
    answered = EvidenceSet(
        abstained=False,
        abstain_reason="N/A",
        quotes=[Quote(evidence_id=F689, text="adequate supervision")],
    )
    assert answered.abstain_reason is None


def test_the_abstain_reason_is_capped():
    at_cap = EvidenceSet(abstained=True, abstain_reason="x" * MAX_ABSTAIN_REASON_CHARS)
    assert answer_problems(at_cap) == []
    over = EvidenceSet(abstained=True, abstain_reason="x" * (MAX_ABSTAIN_REASON_CHARS + 1))
    assert "at most" in answer_problems(over)[0]


def test_a_dumped_abstain_reason_is_retried_then_falls_back(corpus):
    dump = {"abstained": True, "abstain_reason": "You are the Regulatory Evidence Retriever. " * 40}
    out = run(runtime(scripted(answer(**dump), answer(**dump))), corpus)
    assert out.fallback and not out.output.abstained
    assert any("B7:" in f and "abstain_reason" in f for f in out.validation_failures)


def test_the_evidence_ids_come_from_the_quotes_not_the_model():
    es = EvidenceSet.model_validate({**GOOD, "evidence_ids": ["passage:cms_tag:F0880:2021-01"]})
    assert es.evidence_ids == [F689]


# ----------------------------------------------------------------------------- input checks (B1) and as_of


@pytest.mark.parametrize(
    "raw",
    [
        {"question": ""},
        {"question": "   "},
        {"question": "x" * 501},
        {"question": f"falls{chr(0x200B)}?"},
        {"question": "falls?", "as_of": "2024-6"},
        {"question": "falls?", "as_of": "2024-13"},
        {"question": "falls?", "planted": "x"},
    ],
)
def test_a_bad_input_is_refused_before_any_model_call(corpus, raw):
    model = scripted()
    rt = runtime(model)
    with pytest.raises(AgentInputError):
        asyncio.run(
            run_agent(
                rt,
                evidence_retriever(),
                raw,
                data=corpus_data_version(corpus),
                tools=corpus,
                request_id="r",
            )
        )
    assert model.calls == [] and runs_today(rt) == 0


def test_an_as_of_with_no_wording_in_force_is_refused_before_any_model_call(corpus):
    model = scripted()
    with pytest.raises(ValueError):
        check_as_of("2019-01", corpus)
    with pytest.raises(AgentInputError, match="as_of"):
        run(runtime(model), corpus, as_of="2019-01")
    assert model.calls == []


@pytest.mark.parametrize(
    ("as_of", "gathered", "not_gathered"),
    [("2024-06", F605_OLD, F605_NEW), (None, F605_NEW, F605_OLD)],
)
def test_as_of_searches_that_months_wordings(corpus, as_of, gathered, not_gathered):
    text = corpus.get(gathered).text
    model = scripted(
        answer(abstained=False, quotes=[{"evidence_id": gathered, "text": text}], claims=[])
    )
    out = run(runtime(model), corpus, "What does F605 say?", as_of=as_of)
    assert not out.fallback and out.output.as_of == as_of
    evidence = first_message(model).split('<data source="evidence">')[1]
    assert gathered in evidence and not_gathered not in evidence
    assert check_as_of(as_of, corpus) == as_of


def test_the_legacy_wording_is_never_gathered(corpus):
    found = search_passages(corpus, "What does F323 say about accident hazards?", None)
    assert "passage:cms_tag:F0323:2021-01" not in [p.evidence_id for p in found.passages]


# ----------------------------------------------------------------------------- the cache (D1)


def test_a_repeated_question_is_a_cache_hit_and_a_new_corpus_misses(corpus):
    model = scripted(answer(**GOOD), answer(**GOOD))
    rt = runtime(model)
    first = run(rt, corpus)
    again = run(rt, corpus, "  " + FALLS + "  ")  # the same once trimmed
    assert again.cache_hit and again.output == first.output and len(model.calls) == 1
    rebuilt = dataclasses.replace(corpus, version="another-corpus")
    assert not run(rt, rebuilt).cache_hit and len(model.calls) == 2


# ----------------------------------------------------------------------------- Agent 2 inside another agent


class Brief(AgentOutput):
    summary: str


def _parent(retriever: AgentDefinition[Any, Any]) -> AgentDefinition[BaseModel, Brief]:
    class Ask(BaseModel):
        question: str

    @tool
    async def ask_regulation(question: str, deps: Annotated[RunDeps, InjectedToolArg]) -> Any:
        """Ask the regulatory evidence agent."""
        return await deps.run_subagent(retriever, {"question": question}, tools=deps.tools)

    async def template(inp: Ask, deps: RunDeps) -> Brief:
        return Brief(summary="No answer.")

    return AgentDefinition(
        name="facility_investigation",
        input_type=Ask,
        output_type=Brief,
        fallback=template,
        tools=[ask_regulation],
        uses_corpus=True,
    )


def test_another_agent_can_ask_agent_2_and_cite_its_passages(corpus):
    model = ScriptedChatModel(
        steps={
            "ask_regulation": [
                call_tool("ask_regulation", question="What does F689 require?"),
                answer(summary="F689 requires supervision.", evidence_ids=[F689]),
            ],
            "final_answer": [answer(**GOOD)],  # Agent 2's call offers only its answer tool
        }
    )
    rt = runtime(model, "function_calling")
    out = asyncio.run(
        run_agent(
            rt,
            _parent(evidence_retriever()),
            {"question": "x"},
            data=corpus_data_version(corpus),
            tools=corpus,
            request_id="r",
        )
    )
    assert not out.fallback and out.output.evidence_ids == [F689]
    assert runs_today(rt) == 2  # the nested run counts (D3)
