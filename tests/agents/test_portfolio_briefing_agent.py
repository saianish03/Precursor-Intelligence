"""H3: Agent 4 on run_agent: the book's records gathered in code (its cached Agent 1 briefs included), one structured
call, the facts filled in code, its checks and its fallback. On toy evidence and the scripted chat model, under both
structured-output methods: no network, no cost."""

from __future__ import annotations

import asyncio
from datetime import date
from typing import Any, get_args

import polars as pl
import pytest
from evidence_fakes import GOLD, PREFIX, VERSION, V, toy_tables, write_evidence
from test_portfolio_briefing import AGENT_1, BOOK, DATA, cache_brief, cached_brief

from precursorintelligence.agents.cache import InMemoryAnswerCache
from precursorintelligence.agents.counter import InMemoryDailyCounter
from precursorintelligence.agents.facility_investigation import QuestionType
from precursorintelligence.agents.model import ModelPair
from precursorintelligence.agents.portfolio_briefing import (
    AGENT,
    SECTIONS,
    ExecutiveBrief,
    PortfolioTools,
    portfolio_briefing,
)
from precursorintelligence.agents.prompts import load_prompt
from precursorintelligence.agents.runner import Runtime, run_agent
from precursorintelligence.agents.settings import load_agents_settings
from precursorintelligence.agents.testing import ScriptedChatModel, Step, answer, check_fallback
from precursorintelligence.agents.tools.evidence import EvidenceTools
from precursorintelligence.agents.tools.source import ParquetEvidenceSource

DAY = date(2026, 12, 1)
METHODS = pytest.mark.parametrize("method", ["json_schema", "function_calling"])


def tools(store, tables=None) -> PortfolioTools:
    write_evidence(store, tables)
    return PortfolioTools(EvidenceTools(ParquetEvidenceSource.open(store, PREFIX), timeout_s=5))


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


def run(rt: Runtime, t: PortfolioTools, book: list[str] = BOOK):
    return asyncio.run(
        run_agent(rt, portfolio_briefing(), {"ccns": book}, data=DATA, tools=t, request_id="r")
    )


def portfolio_id(t: PortfolioTools, book: list[str] = BOOK) -> str:
    top_n = load_agents_settings().portfolio.top_n
    return asyncio.run(t.evidence.portfolio_stats(book, top_n=top_n)).evidence_id


def good(pid: str, **update: Any) -> Step:
    """A valid answer on the toy book: 4 of 5 scored, one in each of deciles 1, 3, 5 and 8, a mean p of 0.205."""
    top = f"score:015009:{V}"
    fields: dict[str, Any] = {
        "summary": (
            "4 of the 5 facilities in the book have a score this month, 1 of them in the riskiest tenth of "
            "facilities. Their mean estimated probability is 21%."
        ),
        "sections": [
            {
                "title": "Risk mix",
                "body": "The scored facilities spread across the deciles, and 1 has no score this month.",
                "evidence_ids": [pid],
            },
            {
                "title": "Riskiest facilities",
                "body": "015009 is the riskiest, at a 42% estimated probability.",
                "evidence_ids": [top],
            },
            {
                "title": "Chains",
                "body": "Chain C1 holds 2 of the book's facilities.",
                "evidence_ids": [pid],
            },
        ],
        "evidence_ids": [pid, top],
    }
    return answer(**(fields | update))


# ----------------------------------------------------------------------------- the run


@METHODS
def test_the_agent_answers_from_the_gathered_records_with_its_facts_filled(store, method):
    t = tools(store)
    rt = runtime(scripted(good(portfolio_id(t))), method)
    out = run(rt, t)
    assert not out.fallback and not out.validation_failures, out.validation_failures
    brief = out.output
    assert isinstance(brief, ExecutiveBrief)
    assert brief.book is not None and brief.book.n_requested == 5 and brief.book.n_scored == 4
    assert [f.ccn for f in brief.top][0] == "015009"
    assert brief.data_as_of == V and brief.caveat


def test_one_portfolio_brief_is_one_run_and_starts_no_agent_1_run(store):
    t = tools(store)
    model = scripted(good(portfolio_id(t)))
    rt = runtime(model)
    cache_brief(rt, cached_brief())
    out = run(rt, t)
    assert not out.fallback
    assert asyncio.run(rt.counter.usage(DAY)).runs == 1
    assert len(model.calls) == 1  # one structured call, no Agent 1 conversation
    top = {f.ccn: f for f in out.output.top}
    assert top["015009"].briefed and not top["450123"].briefed


def test_a_cited_brief_backs_the_facility_it_names(store):
    t = tools(store)
    pid = portfolio_id(t)
    rt = runtime(scripted(good(pid, evidence_ids=[pid, f"score:015009:{V}", f"brief:015009:{V}"])))
    cache_brief(rt, cached_brief())
    out = run(rt, t)
    assert not out.fallback and not out.validation_failures, out.validation_failures


def test_a_number_the_records_dont_hold_goes_back_once(store):
    t = tools(store)
    pid = portfolio_id(t)
    wrong = good(
        pid, summary="4 of the 5 facilities have a score, with a mean estimated probability of 37%."
    )
    out = run(runtime(scripted(wrong, good(pid))), t)
    assert not out.fallback
    assert any(f.startswith("B4:") or "B4:" in f for f in out.validation_failures)


@METHODS
def test_two_bad_answers_end_in_the_checked_fallback(store, method):
    t = tools(store)
    bad = good(portfolio_id(t), evidence_ids=[])
    rt = runtime(scripted(bad, bad), method)
    out = run(rt, t)
    assert out.fallback and out.output.fallback
    assert (
        out.output.book is not None and out.output.book.n_scored == 4
    )  # the facts are filled on the fallback too
    assert asyncio.run(rt.counter.usage(DAY)).runs == 0  # a fallback gives its run back


# ----------------------------------------------------------------------------- B9: the fallback


def _scores(n: int) -> pl.DataFrame:
    """``n`` scored facilities over every decile and 7 chains, some with no chain."""
    return pl.DataFrame(
        {
            "ccn": [f"{100000 + i:06d}" for i in range(n)],
            "state": ["TX"] * n,
            "chain_id": [None if i % 5 == 0 else f"C{i % 7}" for i in range(n)],
            "p": [round(0.9 - i * 0.8 / n, 4) for i in range(n)],
            "risk_percentile": [round(100 - i * 100 / n, 1) for i in range(n)],
            "risk_decile": [1 + i * 10 // n for i in range(n)],
        }
    ).with_columns(model_version=pl.lit(VERSION), gold_run_id=pl.lit(GOLD))


@pytest.mark.parametrize(
    "book",
    [
        "the toy book",
        "a book of 500 over every decile",
        "nothing scored",
        "many unscored",
        "no chains",
    ],
)
def test_the_fallback_passes_every_check_for_every_kind_of_book(store, book):
    tables = toy_tables()
    ccns = BOOK
    if book == "a book of 500 over every decile":
        tables["facility_scores"] = _scores(500)
        ccns = tables["facility_scores"]["ccn"].to_list()
    elif book == "nothing scored":
        ccns = ["999990", "999991"]
    elif book == "many unscored":
        ccns = [*BOOK, *(f"9999{i:02d}" for i in range(12))]
    elif book == "no chains":
        tables["facility_scores"] = tables["facility_scores"].with_columns(chain_id=pl.lit(None))
    t = tools(store, tables)
    rt = runtime(scripted())
    cache_brief(rt, cached_brief())
    out = asyncio.run(check_fallback(rt, portfolio_briefing(), {"ccns": ccns}, data=DATA, tools=t))
    assert out.fallback and [s.title for s in out.sections] == list(SECTIONS)


# ----------------------------------------------------------------------------- the prompt


def test_the_prompt_loads_at_version_1():
    assert load_prompt(AGENT).version == 1


def test_the_prompt_names_every_section_and_record():
    prompt = load_prompt(AGENT)
    for title in SECTIONS:
        assert f'"{title}"' in prompt.instructions, title
    for prefix in ("portfolio:", "score:", "brief:", "chain:"):
        assert prefix in prompt.instructions, prefix
    assert "not briefed yet" in prompt.instructions


def test_agent_1_is_read_under_its_overview_key():
    assert "overview" in get_args(QuestionType) and AGENT_1.name == "facility_investigation"


def _numeric_chains(tables: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """CMS chain IDs are numbers: "88" and "373", and "373" has no roll-up."""
    tables["facility_scores"] = tables["facility_scores"].with_columns(
        chain_id=pl.Series(["88", "88", "373", "373"]),
        risk_percentile=pl.Series([91.2, 92.4, 93.0, 11.0]),
    )
    tables["chain_scores"] = (
        tables["chain_scores"]
        .filter(pl.col("chain_id") == "C1")
        .with_columns(chain_id=pl.lit("88"))
    )
    return tables


@pytest.mark.parametrize(
    "book",
    [
        "numeric chain ids, one with no roll-up",
        "one scored facility",
        "one unscored facility",
        "top_n at its maximum",
    ],
)
def test_the_fallback_passes_every_check_for_awkward_books(store, book):
    tables, ccns, top_n = toy_tables(), BOOK, None
    if book == "numeric chain ids, one with no roll-up":
        tables = _numeric_chains(tables)
    elif book == "one scored facility":
        ccns = ["015009"]
    elif book == "one unscored facility":
        ccns = ["999999"]
    else:
        tables["facility_scores"] = _scores(500)
        ccns, top_n = tables["facility_scores"]["ccn"].to_list(), 50
    t = tools(store, tables)
    rt = runtime(scripted())
    if top_n:
        rt.settings.portfolio.top_n = top_n
    out = asyncio.run(check_fallback(rt, portfolio_briefing(), {"ccns": ccns}, data=DATA, tools=t))
    text = " ".join([out.summary, *(s.body for s in out.sections)])
    if book.startswith("numeric"):
        assert "chain 88" in text and "chain 373" in text
        assert "91st" in text and "92nd" in text and "93rd" in text
    if book.startswith("one"):
        assert "The one facility in the book" in text


def test_the_model_may_name_numeric_chains(store):
    t = tools(store, _numeric_chains(toy_tables()))
    pid = portfolio_id(t)
    step = good(
        pid,
        sections=[
            {"title": "Risk mix", "body": "1 has no score this month.", "evidence_ids": [pid]},
            {
                "title": "Riskiest facilities",
                "body": "015009 is the riskiest, at a 42% estimated probability.",
                "evidence_ids": [f"score:015009:{V}"],
            },
            {
                "title": "Chains",
                "body": "Chain 88 holds 2 of the book's scored facilities, and chain 373 holds 2.",
                "evidence_ids": [pid, f"chain:88:{V}"],
            },
        ],
    )
    out = run(runtime(scripted(step)), t)
    assert not out.fallback and not out.validation_failures, out.validation_failures


def test_an_answer_is_cached_only_when_every_top_facility_is_briefed(store):
    t = tools(store)
    pid = portfolio_id(t)
    rt = runtime(scripted(good(pid), good(pid)))
    run(rt, t)
    assert len(rt.cache) == 0  # type: ignore[arg-type]  # 3 of the 4 aren't briefed yet: answered again next time
    for ccn in ("015009", "01A193", "450123", "450124"):
        cache_brief(rt, cached_brief(ccn))
    run(rt, t)
    assert len(rt.cache) == 5  # type: ignore[arg-type]  # the 4 briefs and this answer


def test_a_nested_id_written_in_the_text_goes_back(store):
    t = tools(store)
    pid = portfolio_id(t)
    nested = f"reason:015009:{V}:raises:1"
    step = good(pid, summary=f"4 of the 5 facilities have a score this month ({nested}).")
    rt = runtime(scripted(step, good(pid)))
    cache_brief(rt, cached_brief())
    out = run(rt, t)
    assert not out.fallback
    assert any("only listed inside another record" in f for f in out.validation_failures)


def test_a_book_in_another_order_is_the_same_book():
    from precursorintelligence.agents.portfolio_briefing import PortfolioInput

    assert (
        PortfolioInput(ccns=["450123", "015009"]).ccns
        == PortfolioInput(ccns=["015009", "450123"]).ccns
    )


def test_ordinals():
    from precursorintelligence.agents.portfolio_briefing import ordinal

    assert [ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 91, 92, 93, 100, 101)] == [
        "1st",
        "2nd",
        "3rd",
        "4th",
        "11th",
        "12th",
        "13th",
        "21st",
        "91st",
        "92nd",
        "93rd",
        "100th",
        "101st",
    ]


def _with_movers(tables: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    n = tables["facility_scores"].height
    return tables | {
        "facility_scores": tables["facility_scores"].with_columns(
            p_prev=(pl.col("p") - pl.Series([0.01 * (i % 13) for i in range(n)])).clip(0.0, 1.0)
        )
    }


@pytest.mark.parametrize("book", ["the toy book", "a book of 500 over every decile"])
def test_the_fallback_names_the_top_movers_and_passes_every_check(store, book):
    tables, ccns = toy_tables(), BOOK
    if book != "the toy book":
        tables["facility_scores"] = _scores(500)
        ccns = tables["facility_scores"]["ccn"].to_list()
    write_evidence(store, _with_movers(tables), manifest_overrides={"prev_v": "2026-09"})
    t = PortfolioTools(EvidenceTools(ParquetEvidenceSource.open(store, PREFIX), timeout_s=5))
    rt = runtime(scripted())
    out = asyncio.run(check_fallback(rt, portfolio_briefing(), {"ccns": ccns}, data=DATA, tools=t))
    mix = next(s.body for s in out.sections if s.title == "Risk mix")
    assert "Since 2026-09" in mix and "percentage points" in mix
    assert (
        out.movers
        and out.movers
        == asyncio.run(t.evidence.portfolio_stats(sorted(set(ccns)), top_n=10)).movers
    )
    assert out.book is not None and out.book.prev_v == "2026-09"


def test_without_previous_scores_the_fallback_names_no_movers(store):
    t = tools(store)
    out = asyncio.run(
        check_fallback(
            runtime(scripted()), portfolio_briefing(), {"ccns": BOOK}, data=DATA, tools=t
        )
    )
    assert out.movers == [] and "Since" not in next(
        s.body for s in out.sections if s.title == "Risk mix"
    )


def test_the_fallbacks_movers_sentence_agrees_with_itself(store):
    # 0.304 -> 0.316 is a rise of 0.012: to whole percents it read "from 30% to 32%, up 1 percentage points"
    tables = toy_tables()
    tables["facility_scores"] = tables["facility_scores"].with_columns(
        p=pl.Series([0.316, 0.10, 0.25, 0.05]), p_prev=pl.Series([0.304, 0.09, 0.20, None])
    )
    write_evidence(store, tables, manifest_overrides={"prev_v": "2026-09"})
    t = PortfolioTools(EvidenceTools(ParquetEvidenceSource.open(store, PREFIX), timeout_s=5))
    out = asyncio.run(
        check_fallback(
            runtime(scripted()), portfolio_briefing(), {"ccns": BOOK}, data=DATA, tools=t
        )
    )
    mix = next(s.body for s in out.sections if s.title == "Risk mix")
    assert "450123, from 20.0% to 25.0%, up 5.0 percentage points" in mix
    assert "015009, from 30.4% to 31.6%, up 1.2 percentage points" in mix
    assert "01A193, from 9.0% to 10.0%, up 1.0 percentage point." in mix
