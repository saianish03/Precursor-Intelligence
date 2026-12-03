"""Agent 4's answer, its facts and its cached Agent 1 briefs (docs/AGENTS_PLAN.md H1, H2). On toy evidence, the
in-memory cache and the scripted chat model: no network, no cost."""

from __future__ import annotations

import asyncio
import time
from datetime import date
from typing import Any

import polars as pl
import pytest
from evidence_fakes import GOLD, PREFIX, VERSION, V, toy_tables, write_evidence

from precursorintelligence.agents.cache import InMemoryAnswerCache
from precursorintelligence.agents.counter import InMemoryDailyCounter
from precursorintelligence.agents.errors import ModelRetry
from precursorintelligence.agents.facility_investigation import (
    InvestigationBrief,
    InvestigationInput,
    Risk,
    facility_investigation,
)
from precursorintelligence.agents.model import ModelPair
from precursorintelligence.agents.outputs import Driver, Section
from precursorintelligence.agents.portfolio_briefing import (
    MAX_CHAINS,
    SECTIONS,
    BriefRecord,
    ExecutiveBrief,
    PortfolioInput,
    PortfolioTools,
    check_cites,
    check_structure,
    complete,
    gather_portfolio,
    get_facility_brief,
)
from precursorintelligence.agents.runner import DataVersion, RunDeps, Runtime, build_cache_key
from precursorintelligence.agents.settings import load_agents_settings
from precursorintelligence.agents.testing import ScriptedChatModel
from precursorintelligence.agents.tools.evidence import EvidenceTools, PortfolioStats
from precursorintelligence.agents.tools.source import ParquetEvidenceSource

DATA = DataVersion(v=V, evidence_manifest_sha="a" * 64, corpus_version=None)
BOOK = ["015009", "01A193", "450123", "450124", "999999"]  # 999999 isn't scored
AGENT_1 = facility_investigation()


def evidence(store, tables=None) -> EvidenceTools:
    write_evidence(store, tables)
    return EvidenceTools(ParquetEvidenceSource.open(store, PREFIX), timeout_s=5)


def runtime(model: ScriptedChatModel | None = None, top_n: int = 10) -> Runtime:
    s = load_agents_settings()
    s.portfolio.top_n = top_n
    return Runtime(
        settings=s,
        model=ModelPair(primary=model or ScriptedChatModel(steps={}), primary_id=s.model.primary),
        cache=InMemoryAnswerCache(),
        counter=InMemoryDailyCounter(run_cap=5, spend_stop_usd=2.0),
        today=lambda: date(2026, 12, 1),
    )


def deps(rt: Runtime, tools: EvidenceTools) -> RunDeps:
    return RunDeps(
        runtime=rt,
        agent="portfolio_briefing",
        data=DATA,
        request_id="r",
        tools=PortfolioTools(evidence=tools, investigation=AGENT_1),
    )


def cached_brief(ccn: str = "015009", **update: Any) -> InvestigationBrief:
    """An Agent 1 overview brief, as the cache stores a validated one."""
    fields: dict[str, Any] = {
        "ccn": ccn,
        "question_type": "overview",
        "risk": Risk(p=0.42, risk_decile=1, risk_percentile=100.0, evidence_id=f"score:{ccn}:{V}"),
        "summary": "In the riskiest tenth of facilities this month, with a 42% estimated probability.",
        "drivers": [
            Driver(label="Complaints", direction="raises", evidence_id=f"reason:{ccn}:{V}:raises:1")
        ],
        "sections": [],
        "evidence_ids": [f"score:{ccn}:{V}", f"reason:{ccn}:{V}:raises:1"],
        "data_as_of": V,
    }
    return InvestigationBrief.model_validate(fields | update)


def cache_brief(rt: Runtime, brief: InvestigationBrief, question_type: str = "overview") -> None:
    inp = InvestigationInput.model_validate({"ccn": brief.ccn, "question_type": question_type})
    key = build_cache_key(rt, AGENT_1, inp, DATA)
    asyncio.run(rt.cache.put(key.digest(), brief.model_dump(mode="json")))


def gather(
    rt: Runtime, tools: EvidenceTools, book: list[str] = BOOK
) -> tuple[RunDeps, dict[str, Any]]:
    d = deps(rt, tools)
    gathered = asyncio.run(gather_portfolio(PortfolioInput(ccns=book), d))
    d.ledger.record(gathered)  # as run_agent records what gather fetched
    return d, gathered


def answer(**update: Any) -> ExecutiveBrief:
    fields: dict[str, Any] = {
        "summary": "A book of four scored facilities, one of them in the riskiest tenth.",
        "sections": [
            Section(title=t, body=f"{t}: from the records.", evidence_ids=["x"]) for t in SECTIONS
        ],
        "evidence_ids": [f"portfolio:{V}:0123456789ab"],
    }
    return ExecutiveBrief.model_validate(fields | update)


# ----------------------------------------------------------------------------- H1: the facts


def test_the_facts_are_copied_from_portfolio_stats_over_anything_the_model_wrote(store):
    tools = evidence(store)
    d, gathered = gather(runtime(), tools)
    stats: PortfolioStats = gathered["portfolio"]
    made_up = answer(
        book={
            "n_requested": 99,
            "n_scored": 99,
            "unscored_ccns": [],
            "decile_counts": {},
            "mean_p": 0.9,
            "expected_facilities_with_event": 9.0,
            "evidence_id": "x",
        }
    )
    out = complete(made_up, d)
    assert out.book is not None
    assert out.book.n_requested == stats.n_requested == 5
    assert out.book.n_scored == stats.n_scored == 4
    assert out.book.unscored_ccns == ["999999"]
    assert out.book.decile_counts == stats.decile_counts
    assert out.book.mean_p == stats.mean_p
    assert out.book.expected_facilities_with_event == stats.expected_facilities_with_event
    assert out.book.evidence_id == stats.evidence_id
    assert [t.ccn for t in out.top] == [s.ccn for s in stats.top]  # the highest p first
    assert [(t.p, t.risk_decile, t.evidence_id) for t in out.top] == [
        (s.p, s.risk_decile, s.evidence_id) for s in stats.top
    ]


def test_the_chains_are_the_books_largest_with_their_roll_ups(store):
    d, gathered = gather(runtime(), evidence(store))
    chains = complete(answer(), d).chains
    assert [(c.chain_id, c.facilities_in_book) for c in chains] == list(
        gathered["portfolio"].chain_counts.items()
    )[:MAX_CHAINS]
    by_id = {c.chain_id: c for c in gathered["chains"]}
    for c in chains:
        assert c.n_facilities == by_id[c.chain_id].n_facilities
        assert c.evidence_id == by_id[c.chain_id].evidence_id


def test_the_top_n_comes_from_settings(store):
    d, gathered = gather(runtime(top_n=2), evidence(store))
    assert len(gathered["portfolio"].top) == 2 and len(complete(answer(), d).top) == 2


def test_without_a_portfolio_record_there_are_no_facts(store):
    d = deps(runtime(), evidence(store))
    out = complete(answer(), d)
    assert out.book is None and out.chains == [] and out.top == []


def test_the_model_never_sees_the_facts():
    from precursorintelligence.agents.runner import _output_schema

    assert set(_output_schema(ExecutiveBrief)["properties"]) == {
        "evidence_ids",
        "summary",
        "sections",
    }


# ----------------------------------------------------------------------------- H2: the cached Agent 1 briefs


def test_a_cached_overview_brief_is_read_as_its_brief_record(store):
    rt = runtime()
    cache_brief(rt, cached_brief())
    tools = evidence(store)
    record = asyncio.run(get_facility_brief("015009", deps(rt, tools)))
    assert isinstance(record, BriefRecord)
    assert (
        record.evidence_id == f"brief:015009:{V}" and record.v == V and record.gold_run_id == GOLD
    )
    assert record.summary == cached_brief().summary
    assert record.evidence_ids == cached_brief().evidence_ids


def test_a_briefed_top_facility_carries_its_summary_and_its_ids_join_the_ledger(store):
    rt = runtime()
    cache_brief(rt, cached_brief())
    d, _ = gather(rt, evidence(store))
    top = {t.ccn: t for t in complete(answer(), d).top}
    assert top["015009"].briefed and top["015009"].summary == cached_brief().summary
    assert top["015009"].brief_id == f"brief:015009:{V}"
    assert f"brief:015009:{V}" in d.ledger
    assert (
        f"reason:015009:{V}:raises:1" in d.ledger
    )  # the brief's own IDs, so an answer may cite them (B3)


def test_a_facility_with_no_cached_brief_is_not_briefed_yet(store):
    d, _ = gather(runtime(), evidence(store))
    top = complete(answer(), d).top
    assert top and all(not t.briefed and t.summary is None and t.brief_id is None for t in top)
    assert not any(i.startswith("brief:") for i in d.ledger.ids)


@pytest.mark.parametrize(
    "case", ["another question type", "another month's evidence", "an entry that isn't a brief"]
)
def test_only_the_overview_brief_under_this_months_key_is_read(store, case):
    rt = runtime()
    if case == "another question type":
        cache_brief(rt, cached_brief(question_type="citations"), question_type="citations")
    elif case == "another month's evidence":
        inp = InvestigationInput.model_validate({"ccn": "015009", "question_type": "overview"})
        other = DataVersion(v=V, evidence_manifest_sha="b" * 64, corpus_version=None)
        key = build_cache_key(rt, AGENT_1, inp, other)
        asyncio.run(rt.cache.put(key.digest(), cached_brief().model_dump(mode="json")))
    else:
        inp = InvestigationInput.model_validate({"ccn": "015009", "question_type": "overview"})
        key = build_cache_key(rt, AGENT_1, inp, DATA)
        asyncio.run(rt.cache.put(key.digest(), {"not": "a brief"}))
    assert asyncio.run(get_facility_brief("015009", deps(rt, evidence(store)))) is None


def test_a_book_of_500_is_gathered_quickly_with_no_model_call_and_no_agent_1_run(store):
    tables = toy_tables()
    ccns = [f"{n:06d}" for n in range(100000, 100500)]
    tables["facility_scores"] = pl.DataFrame(
        {
            "ccn": ccns,
            "state": ["TX"] * 500,
            "chain_id": [f"C{n % 7}" for n in range(500)],
            "p": [n / 1000 for n in range(500)],
            "risk_percentile": [n / 5 for n in range(500)],
            "risk_decile": [10 - n // 50 for n in range(500)],
        }
    ).with_columns(model_version=pl.lit(VERSION), gold_run_id=pl.lit(GOLD))
    model = ScriptedChatModel(steps={})
    rt = runtime(model)
    started = time.perf_counter()
    d, gathered = gather(rt, evidence(store, tables), ccns)
    assert time.perf_counter() - started < 5
    assert gathered["portfolio"].n_scored == 500 and len(gathered["portfolio"].top) == 10
    assert model.calls == []
    assert asyncio.run(rt.counter.usage(date(2026, 12, 1))).runs == 0


def test_the_input_is_a_checked_book():
    assert PortfolioInput(ccns=[" 015009", "015009", "01a193"]).ccns == ["015009", "01A193"]
    with pytest.raises(ValueError):
        PortfolioInput(ccns=[])


# ----------------------------------------------------------------------------- H1: the checks


def test_a_complete_answer_passes_the_checks(store):
    d, _ = gather(runtime(), evidence(store))
    check_structure(answer(), None)
    check_cites(answer(), d)


@pytest.mark.parametrize(
    ("update", "problem"),
    [
        ({"sections": []}, "'Risk mix' is missing"),
        ({"summary": "Short."}, "'summary' is"),
        (
            {"sections": [Section(title=t, body="x" * 1501, evidence_ids=["x"]) for t in SECTIONS]},
            "the limit is",
        ),
    ],
)
def test_a_missing_or_overlong_part_goes_back_to_the_model(update, problem):
    with pytest.raises(ModelRetry, match=problem):
        check_structure(answer(**update), None)


def test_an_answer_that_cites_no_portfolio_record_or_a_section_that_cites_nothing_goes_back(store):
    d, _ = gather(runtime(), evidence(store))
    with pytest.raises(ModelRetry, match="portfolio record"):
        check_cites(answer(evidence_ids=[]), d)
    bare = [Section(title=t, body="Plain text.") for t in SECTIONS]
    with pytest.raises(ModelRetry, match="cites no record"):
        check_cites(answer(sections=bare), d)
