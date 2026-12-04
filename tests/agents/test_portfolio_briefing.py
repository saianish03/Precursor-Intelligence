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
from test_facility_investigation_agent import brief as agent_1_answer
from test_facility_investigation_agent import investigate, scripted

from precursorintelligence.agents.cache import InMemoryAnswerCache
from precursorintelligence.agents.counter import InMemoryDailyCounter
from precursorintelligence.agents.errors import ModelRetry
from precursorintelligence.agents.facility_investigation import (
    SERVED,
    InvestigationBrief,
    InvestigationInput,
    InvestigationTools,
    Risk,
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
from precursorintelligence.agents.runner import (
    DataVersion,
    RunDeps,
    Runtime,
    build_cache_key,
    run_agent,
)
from precursorintelligence.agents.settings import load_agents_settings
from precursorintelligence.agents.testing import ScriptedChatModel
from precursorintelligence.agents.tools.evidence import EvidenceTools, PortfolioStats
from precursorintelligence.agents.tools.source import EvidenceError, ParquetEvidenceSource

DATA = DataVersion(v=V, evidence_manifest_sha="a" * 64, corpus_version=None)
BOOK = ["015009", "01A193", "450123", "450124", "999999"]  # 999999 isn't scored
AGENT_1 = SERVED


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
        tools=PortfolioTools(evidence=tools),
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
        "sections": [
            Section(title=t, body=f"{t}: from the records.", evidence_ids=[f"score:{ccn}:{V}"])
            for t in ("Recent citations", "Penalties", "What to look at")
        ],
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
            "n_unscored": 0,
            "prev_v": None,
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


def test_without_exactly_one_portfolio_record_complete_refuses(store):
    # the gather step always fetches one: none is a bug, never an answer with no facts
    d = deps(runtime(), evidence(store))
    with pytest.raises(EvidenceError, match="0 portfolio records"):
        complete(answer(), d)


def test_a_book_with_nothing_scored_and_no_chains_has_empty_facts(store):
    d, _ = gather(runtime(), evidence(store), ["999998", "999999"])
    out = complete(answer(), d)
    assert out.book is not None and out.book.n_scored == 0 and out.book.mean_p is None
    assert out.book.unscored_ccns == ["999998", "999999"]
    assert out.top == [] and out.chains == []


def test_a_chain_with_no_roll_up_is_listed_against_the_portfolio_record(store):
    tables = toy_tables()
    tables["facility_scores"] = tables["facility_scores"].with_columns(
        pl.when(pl.col("ccn") == "450124")
        .then(pl.lit("C9"))
        .otherwise(pl.col("chain_id"))
        .alias("chain_id")
    )  # C9 has no roll-up in the evidence
    d, gathered = gather(runtime(), evidence(store, tables))
    chains = {c.chain_id: c for c in complete(answer(), d).chains}
    assert all(c.chain_id != "C9" for c in gathered["chains"])
    assert chains["C9"].n_facilities is None
    assert chains["C9"].evidence_id == gathered["portfolio"].evidence_id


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


def test_a_brief_agent_1_wrote_through_run_agent_is_the_one_read(store):
    # not circular: the entry is written by a real Agent 1 run, from a CCN given with a space, as the API passes it
    rt = runtime(scripted(*investigate(), agent_1_answer()))
    tools = evidence(store)
    out = asyncio.run(
        run_agent(
            rt,
            SERVED,
            {"ccn": " 015009", "question_type": "overview"},
            data=DATA,
            tools=InvestigationTools(tools, "015009"),
            request_id="r",
        )
    )
    assert not out.fallback and len(rt.cache) == 1  # type: ignore[arg-type]
    record = asyncio.run(get_facility_brief("015009", deps(rt, tools)))
    assert record is not None and record.summary == out.output.summary


def test_a_fallback_brief_is_never_read(store):
    rt = runtime(scripted(*investigate(), agent_1_answer(risk=None), agent_1_answer(risk=None)))
    tools = evidence(store)
    out = asyncio.run(
        run_agent(
            rt,
            SERVED,
            {"ccn": "015009", "question_type": "overview"},
            data=DATA,
            tools=InvestigationTools(tools, "015009"),
            request_id="r",
        )
    )
    assert out.fallback
    assert asyncio.run(get_facility_brief("015009", deps(rt, tools))) is None


def test_reading_cached_briefs_writes_nothing_and_counts_no_run(store):
    rt = runtime()
    cache_brief(rt, cached_brief())
    gather(rt, evidence(store))
    assert len(rt.cache) == 1  # type: ignore[arg-type]
    assert asyncio.run(rt.counter.usage(date(2026, 12, 1))).runs == 0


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
        other = DataVersion(v="2026-09", evidence_manifest_sha="b" * 64, corpus_version=None)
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


def test_a_chain_named_in_the_text_must_be_one_of_the_books(store):
    # "chain 88" is never read as a number by B4, so a made-up chain is caught here (#179 review)
    d, gathered = gather(runtime(), evidence(store))
    pid = gathered["portfolio"].evidence_id
    real = [
        Section(title=t, body="Chain C1 holds 2 of them.", evidence_ids=[pid]) for t in SECTIONS
    ]
    check_cites(answer(evidence_ids=[pid], sections=real), d)
    made_up = [
        Section(title=t, body="Chain 999 holds 4 of them.", evidence_ids=[pid]) for t in SECTIONS
    ]
    with pytest.raises(ModelRetry, match="chain 999"):
        check_cites(answer(evidence_ids=[pid], sections=made_up), d)


def test_the_model_must_write_exactly_the_three_sections():
    from precursorintelligence.agents.runner import _output_schema

    items = _output_schema(ExecutiveBrief)["properties"]["sections"]
    assert items["minItems"] == items["maxItems"] == 3
    with pytest.raises(ValueError):
        answer(sections=[])


def test_a_cached_briefs_own_ids_are_cited_through_the_brief(store):
    rt = runtime()
    cache_brief(rt, cached_brief())
    d, gathered = gather(rt, evidence(store))
    portfolio = gathered["portfolio"].evidence_id
    through_brief = [
        Section(title=t, body="From the records.", evidence_ids=[f"brief:015009:{V}"])
        for t in SECTIONS
    ]
    check_cites(answer(evidence_ids=[portfolio], sections=through_brief), d)
    nested = [
        Section(title=t, body="From the records.", evidence_ids=[f"reason:015009:{V}:raises:1"])
        for t in SECTIONS
    ]
    with pytest.raises(ModelRetry, match="only listed inside another record"):
        check_cites(answer(evidence_ids=[portfolio], sections=nested), d)


def test_an_answer_that_cites_no_portfolio_record_or_a_section_that_cites_nothing_goes_back(store):
    d, _ = gather(runtime(), evidence(store))
    with pytest.raises(ModelRetry, match="portfolio record"):
        check_cites(answer(evidence_ids=[]), d)
    bare = [Section(title=t, body="Plain text.") for t in SECTIONS]
    with pytest.raises(ModelRetry, match="cites no record"):
        check_cites(answer(sections=bare), d)


# ----------------------------------------------------------------------------- B5 on a cited brief's drivers


def _staffing_brief() -> InvestigationBrief:
    return cached_brief(
        drivers=[
            Driver(
                label="Complaints in 12 months",
                direction="raises",
                evidence_id=f"reason:015009:{V}:raises:1",
            ),
            Driver(
                label="RN hours per resident day",
                direction="lowers",
                evidence_id=f"reason:015009:{V}:lowers:1",
            ),
        ],
        evidence_ids=[
            f"score:015009:{V}",
            f"reason:015009:{V}:raises:1",
            f"reason:015009:{V}:lowers:1",
        ],
    )


@pytest.mark.parametrize(
    ("body", "fails"),
    [
        (
            "015009's complaints in 12 months raise its risk, and its RN hours per resident day lower it.",
            False,
        ),
        ("At 015009, RN hours per resident day raise its risk.", True),
        ("At 015009, complaints in 12 months lower its risk.", True),
    ],
)
def test_what_a_cited_brief_says_drives_a_facility_is_checked_against_its_drivers(
    store, body, fails
):
    from precursorintelligence.agents.portfolio_briefing import check_brief_directions

    rt = runtime()
    cache_brief(rt, _staffing_brief())
    d, gathered = gather(rt, evidence(store))
    pid = gathered["portfolio"].evidence_id
    sections = [
        Section(
            title=t,
            body=body if t == "Riskiest facilities" else "From the records.",
            evidence_ids=[pid],
        )
        for t in SECTIONS
    ]
    sections[1] = Section(
        title="Riskiest facilities", body=body, evidence_ids=[f"brief:015009:{V}"]
    )
    out = answer(evidence_ids=[pid, f"brief:015009:{V}"], sections=sections)
    if fails:
        with pytest.raises(ModelRetry, match="but the brief says it"):
            check_brief_directions(out, d)
    else:
        check_brief_directions(out, d)


def test_agent_4s_cache_key_holds_agent_1s_prompt_and_rules_and_its_top_n(store):
    from precursorintelligence.agents.portfolio_briefing import portfolio_briefing

    rt = runtime()
    key = build_cache_key(rt, portfolio_briefing(), PortfolioInput(ccns=BOOK), DATA)
    assert key.extra is not None
    assert (
        key.extra["facility_investigation"]["prompt_version"]
        == rt.prompt("facility_investigation").version
    )
    assert key.extra["portfolio_top_n"] == rt.settings.portfolio.top_n
    rt.settings.portfolio.top_n = 3  # a different top N is a different answer
    assert (
        build_cache_key(rt, portfolio_briefing(), PortfolioInput(ccns=BOOK), DATA).digest()
        != key.digest()
    )


@pytest.mark.parametrize(("other", "fails"), [("raises", True), ("lowers", False)])
def test_a_label_two_cited_briefs_share_is_checked_when_they_agree(store, other, fails):
    # Agent 1's labels repeat across facilities: both briefs say complaints raise their risk (checked), or they
    # disagree (the sentence can't say which facility it means, so it isn't)
    from precursorintelligence.agents.portfolio_briefing import check_brief_directions

    label = "Complaint surveys with citations in the last 24 months"
    rt = runtime()
    for ccn, direction in (("015009", "raises"), ("450123", other)):
        rid = f"reason:{ccn}:{V}:{direction}:1"
        cache_brief(
            rt,
            cached_brief(
                ccn,
                drivers=[Driver(label=label, direction=direction, evidence_id=rid)],  # type: ignore[arg-type]
                evidence_ids=[f"score:{ccn}:{V}", rid],
            ),
        )
    d, gathered = gather(rt, evidence(store))
    pid = gathered["portfolio"].evidence_id
    both = [f"brief:015009:{V}", f"brief:450123:{V}"]
    sections = [Section(title=t, body="From the records.", evidence_ids=[pid]) for t in SECTIONS]
    sections[1] = Section(
        title="Riskiest facilities",
        body="At 015009 and 450123, complaint surveys with citations in the last 24 months lower the risk.",
        evidence_ids=both,
    )
    out = answer(evidence_ids=[pid, *both], sections=sections)
    if fails:
        with pytest.raises(
            ModelRetry, match=r"sections\[1\] says .*brief:015009:2026-10, brief:450123:2026-10"
        ):
            check_brief_directions(out, d)
    else:
        check_brief_directions(out, d)
