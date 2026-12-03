"""L11's pre-build (docs/AGENTS_PLAN.md L11, H2): Agent 1's overview briefs cached under the key a user request
builds, with the job's own run limit, never the users' daily cap. On toy evidence and the scripted chat model: no
network, no cost."""

from __future__ import annotations

import asyncio
import json
import re
from datetime import date
from typing import Any

import polars as pl
import pytest
import yaml
from evidence_fakes import GOLD, PREFIX, VERSION, V, toy_tables, write_evidence
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from typer.testing import CliRunner

from precursorintelligence.agents import model as model_module
from precursorintelligence.agents.cache import InMemoryAnswerCache
from precursorintelligence.agents.cli import agents_app
from precursorintelligence.agents.counter import DailyCapReached, InMemoryDailyCounter
from precursorintelligence.agents.evidence_holder import EvidenceHolder
from precursorintelligence.agents.facility_investigation import (
    InvestigationBrief,
    InvestigationInput,
    brief_request,
)
from precursorintelligence.agents.model import ModelPair
from precursorintelligence.agents.portfolio_briefing import PortfolioTools, get_facility_brief
from precursorintelligence.agents.prebuild import (
    JobLimit,
    PrebuildPlan,
    brief_max_cost_usd,
    load_demo_book,
    prebuild_briefs,
    run_job,
    run_limit,
    select_ccns,
)
from precursorintelligence.agents.runner import (
    AgentDefinition,
    DataVersion,
    RunDeps,
    Runtime,
    run_agent,
)
from precursorintelligence.agents.settings import AgentsSettings, PriceCfg, load_agents_settings
from precursorintelligence.agents.testing import ScriptedChatModel, answer
from precursorintelligence.common.io.object_store import LocalObjectStore

DAY = date(2026, 12, 1)
N_FACILITIES = 60


def ccn_of(i: int) -> str:
    return f"{i:06d}"


def scores_only(n: int = N_FACILITIES) -> dict[str, pl.DataFrame]:
    """``n`` scored facilities with no reasons, citations, penalties or chain: facility i has p = i / 100, so the
    riskiest is the last."""
    tables = toy_tables()
    scores = pl.DataFrame(
        {
            "ccn": [ccn_of(i) for i in range(1, n + 1)],
            "state": ["AL"] * n,
            "chain_id": [None] * n,
            "p": [i / 100 for i in range(1, n + 1)],
            "risk_percentile": [round(100 * i / n, 1) for i in range(1, n + 1)],
            "risk_decile": [max(1, 10 - (10 * i) // (n + 1)) for i in range(1, n + 1)],
        },
        schema_overrides={"chain_id": pl.String},
    ).with_columns(model_version=pl.lit(VERSION), gold_run_id=pl.lit(GOLD))
    out = {name: df.clear() for name, df in tables.items() if name != "facilities"}
    out["facility_scores"] = scores
    return out


SCORES = scores_only()
ROW = {r["ccn"]: r for r in SCORES["facility_scores"].iter_rows(named=True)}


def _ccn_in(messages: list[BaseMessage]) -> str:
    for m in messages:
        if isinstance(m, HumanMessage):
            found = re.search(r'"ccn"\s*:\s*"([0-9A-Z]{6})"', str(m.content))
            if found:
                return found.group(1)
    raise AssertionError("no CCN in the request")


def valid_brief(ccn: str) -> dict[str, Any]:
    """A brief of a scores-only facility that passes every check: its risk copied from its score record."""
    r, score = ROW[ccn], f"score:{ccn}:{V}"
    return {
        "risk": {
            "p": r["p"],
            "risk_decile": r["risk_decile"],
            "risk_percentile": r["risk_percentile"],
            "evidence_id": score,
        },
        "summary": "Its score record for this month states where the facility stands among all facilities.",
        "drivers": [],
        "sections": [
            {
                "title": "Recent citations",
                "body": "No health citations are in the evidence.",
                "evidence_ids": [],
            },
            {
                "title": "Penalties",
                "body": "No fines or payment denials are in the evidence.",
                "evidence_ids": [],
            },
            {
                "title": "What to look at",
                "body": "Review the facility's score record against its next survey.",
                "evidence_ids": [score],
            },
        ],
        "evidence_ids": [score],
    }


class BriefModel(ScriptedChatModel):
    """Answers every call with the valid brief of the request's CCN (so briefs can run in any order), or fails
    for the CCNs in ``failing``; counts the calls in flight at once."""

    failing: set[str] = set()
    delay_s: float = 0.0
    # the token counts every reply reports (default: the scripted model's)
    usage: dict[str, int] | None = None
    in_flight: int = 0
    max_in_flight: int = 0

    def _reply(self, messages: list[BaseMessage], settings: dict[str, Any]) -> AIMessage:
        ccn = _ccn_in(messages)
        if ccn in self.failing:
            raise TimeoutError("vertex is slow")
        reply = answer(**valid_brief(ccn))(messages, settings)
        if self.usage is not None:
            reply.usage_metadata = dict(self.usage)  # type: ignore[assignment]
        return reply

    def __init__(self, **kw: Any) -> None:
        super().__init__(steps={"*": []}, **kw)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[no-untyped-def]
        self.steps["*"].append(self._reply)
        return super()._generate(messages, stop, run_manager, **kwargs)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[no-untyped-def]
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            return self._generate(messages, stop, None, **kwargs)
        finally:
            self.in_flight -= 1


def open_month(store: LocalObjectStore, tables=None):
    write_evidence(store, SCORES if tables is None else tables)
    holder = EvidenceHolder(store, PREFIX, timeout_s=5, recheck_s=300)
    return asyncio.run(holder.get())


def job_runtime(
    model: ScriptedChatModel,
    cache,
    *,
    run_limit_: int = 1000,
    spend: float = 3.0,
    settings: AgentsSettings | None = None,
) -> Runtime:
    s = load_agents_settings() if settings is None else settings
    return Runtime(
        settings=s,
        model=ModelPair(primary=model, primary_id=s.model.primary),
        cache=cache,
        counter=JobLimit(run_limit=run_limit_, spend_stop_usd=spend),
        today=lambda: DAY,
    )


def user_runtime(model: ScriptedChatModel, cache) -> Runtime:
    """The API's runtime: the same settings and cache, the users' daily counter."""
    s = load_agents_settings()
    return Runtime(
        settings=s,
        model=ModelPair(primary=model, primary_id=s.model.primary),
        cache=cache,
        counter=InMemoryDailyCounter(
            run_cap=s.cost_control.daily_run_cap, spend_stop_usd=s.cost_control.daily_spend_stop_usd
        ),
        today=lambda: DAY,
    )


def prebuild(rt: Runtime, ev, ccns, concurrency: int = 5):
    return asyncio.run(prebuild_briefs(rt, ev.tools, ev.data, ccns, concurrency=concurrency))


def user_request(rt: Runtime, ev, ccn: str, raw: dict[str, Any] | None = None):
    """What K3's POST /facilities/{ccn}/brief runs: the shared brief_request, through run_agent."""
    req = brief_request(ev.tools, ev.data, ccn, "overview")
    return asyncio.run(
        run_agent(
            rt,
            req.definition,
            req.raw_input if raw is None else raw,
            data=req.data,
            tools=req.tools,
            request_id="user",
        )
    )


# ----------------------------------------------------------------------------- the key a user request builds


def test_a_prebuilt_brief_is_what_a_user_request_reads(store):
    ev = open_month(store)
    cache = InMemoryAnswerCache()
    ccns = [ccn_of(60), ccn_of(59)]
    out = prebuild(job_runtime(BriefModel(), cache), ev, ccns)
    assert (out.built, out.failed, len(cache)) == (2, 0, 2), out.failures

    guard = ScriptedChatModel(steps={"*": []})  # any model call fails the test
    users = user_runtime(guard, cache)
    for ccn in ccns:
        # the body K3 takes, with the question_type or with its default, and a lower-case path CCN
        for raw in (None, {"ccn": ccn}, {"ccn": ccn.lower(), "question_type": "overview"}):
            hit = user_request(users, ev, ccn, raw)
            assert hit.cache_hit and not hit.fallback
            assert hit.cache_key == brief_request(ev.tools, ev.data, ccn).cache_key(users)
            assert isinstance(hit.output, InvestigationBrief) and hit.output.ccn == ccn
    assert guard.calls == []
    assert asyncio.run(users.counter.usage(DAY)).runs == 0


def test_a_prebuilt_brief_is_what_agent_4_reads(store):
    # H2: Agent 4's get_facility_brief builds its key on facility_investigation.SERVED; the pre-build runs SERVED
    # through brief_request, so what L11 cached is the brief a Portfolio run reads, with no model call
    ev = open_month(store)
    cache = InMemoryAnswerCache()
    ccns = [ccn_of(60), ccn_of(59)]
    out = prebuild(job_runtime(BriefModel(), cache), ev, ccns)
    assert (out.built, out.failed, len(cache)) == (2, 0, 2), out.failures

    guard = ScriptedChatModel(steps={"*": []})  # any model call fails the test
    users = user_runtime(guard, cache)
    for ccn in ccns:
        deps = RunDeps(
            runtime=users,
            agent="portfolio_briefing",
            data=ev.data,
            request_id="portfolio",
            tools=PortfolioTools(evidence=ev.tools),
        )
        record = asyncio.run(get_facility_brief(ccn, deps))
        cached = asyncio.run(cache.get(brief_request(ev.tools, ev.data, ccn).cache_key(users)))
        assert record is not None and cached is not None
        assert record.ccn == ccn and record.summary == cached["summary"]
    assert guard.calls == []
    assert len(cache) == 2  # read only


def _retriever() -> AgentDefinition[Any, Any]:
    """A stand-in for Agent 2 (it isn't on run_agent yet): only its uses_corpus matters to Agent 1's key."""

    async def never(inp, deps):  # pragma: no cover - never run
        raise AssertionError

    return AgentDefinition(
        name="evidence_retriever",
        input_type=InvestigationInput,
        output_type=InvestigationBrief,
        fallback=never,
        uses_corpus=True,
    )


def test_the_key_moves_with_the_evidence_and_corpus_version_and_matches_for_the_same_ones(store):
    ev = open_month(store)
    rt = job_runtime(BriefModel(), InMemoryAnswerCache())
    ccn = ccn_of(60)

    def key(data: DataVersion, *, retriever=None, question_type="overview") -> str:
        return brief_request(ev.tools, data, ccn, question_type, retriever=retriever).cache_key(rt)

    with_corpus = DataVersion(ev.data.v, ev.data.evidence_manifest_sha, "corpus-1")
    assert key(with_corpus, retriever=_retriever()) == key(
        DataVersion(ev.data.v, ev.data.evidence_manifest_sha, "corpus-1"), retriever=_retriever()
    )
    assert key(with_corpus, retriever=_retriever()) != key(
        DataVersion(ev.data.v, ev.data.evidence_manifest_sha, "corpus-2"), retriever=_retriever()
    )
    assert key(with_corpus, retriever=_retriever()) != key(with_corpus)  # Agent 2 joins the key
    assert key(ev.data) != key(DataVersion(ev.data.v, "b" * 64))  # a rebuilt month misses
    assert key(ev.data) != key(ev.data, question_type="citations")


def test_a_cached_brief_is_skipped_on_a_rerun(store):
    ev = open_month(store)
    cache = InMemoryAnswerCache()
    model = BriefModel()
    ccns = [ccn_of(i) for i in (60, 59, 58)]
    first = prebuild(job_runtime(model, cache), ev, ccns)
    calls = len(model.calls)
    second_rt = job_runtime(model, cache)
    second = prebuild(second_rt, ev, ccns)
    assert (first.built, second.built, second.cached) == (3, 0, 3)
    assert len(model.calls) == calls  # no model call
    assert (second.runs, second.cost_usd) == (0, 0.0)
    assert first.cost_usd > 0


def test_a_fallback_is_never_cached_and_is_tried_again(store):
    ev = open_month(store)
    cache = InMemoryAnswerCache()
    bad = ccn_of(59)
    model = BriefModel(failing={bad})
    rt = job_runtime(model, cache)
    out = prebuild(rt, ev, [ccn_of(60), bad])
    assert (out.built, out.fallback, out.failed) == (1, 1, 0)
    assert asyncio.run(cache.get(brief_request(ev.tools, ev.data, bad).cache_key(rt))) is None
    assert len(cache) == 1
    model.failing = set()
    again = prebuild(job_runtime(model, cache), ev, [ccn_of(60), bad])
    assert (again.cached, again.built) == (1, 1)


# ----------------------------------------------------------------------------- the job's own limit


def test_the_run_limit_is_briefs_times_one_plus_k():
    s = load_agents_settings()
    k = s.limits.max_subagent_calls
    assert run_limit(60, s) == 60 * (1 + k)


def test_the_jobs_own_limit_stops_runs_and_the_users_counter_is_untouched(store):
    ev = open_month(store)
    cache = InMemoryAnswerCache()
    users = user_runtime(ScriptedChatModel(steps={"*": []}), cache)
    rt = job_runtime(BriefModel(), cache, run_limit_=2)
    out = prebuild(rt, ev, [ccn_of(i) for i in (60, 59, 58)], concurrency=1)
    assert (out.built, out.failed, out.runs) == (2, 1, 2)
    assert "DailyCapReached" in next(iter(out.failures.values()))
    assert asyncio.run(users.counter.usage(DAY)).runs == 0
    assert asyncio.run(users.counter.usage(DAY)).cost_usd == 0.0


def test_a_fallbacks_run_stays_counted_against_the_jobs_limit():
    limit = JobLimit(run_limit=1, spend_stop_usd=1.0)
    asyncio.run(limit.reserve_run(DAY))
    asyncio.run(limit.release_run(DAY))
    with pytest.raises(DailyCapReached):
        asyncio.run(limit.reserve_run(DAY))


def test_the_jobs_spend_stop_refuses_runs():
    limit = JobLimit(run_limit=10, spend_stop_usd=0.5)
    asyncio.run(limit.add_cost(DAY, 0.5))
    with pytest.raises(DailyCapReached, match="spend"):
        asyncio.run(limit.reserve_run(DAY))


# A reply as large as a real Agent 1 call (§7: about 50k input and 5k output tokens a run), and prices ten times the
# configured ones: a brief then costs about what D3's worst case says (D4's ceiling), so a few dozen reach $3
BIG_REPLY = {"input_tokens": 60_000, "output_tokens": 4_000, "total_tokens": 64_000}


def pricey(s: AgentsSettings, times: float = 10.0) -> AgentsSettings:
    prices = {
        m: PriceCfg(input=p.input * times, output=p.output * times) for m, p in s.prices.items()
    }
    return s.model_copy(update={"prices": prices})


def test_the_spend_stop_is_three_dollars_and_a_brief_at_its_most_is_one_plus_k_runs():
    s = load_agents_settings()
    assert s.prebuild.spend_stop_usd == 3.0
    lim, price = s.limits, s.price(s.model.primary)
    one_run = (lim.input_tokens_limit * price.input + lim.output_tokens_limit * price.output) / 1e6
    assert brief_max_cost_usd(s) == pytest.approx((1 + lim.max_subagent_calls) * one_run)
    # D3: about $0.12 for an Agent 1 run with k = 2 Agent 2 runs
    assert 0.04 < brief_max_cost_usd(s) < 0.15


def test_the_jobs_spend_stop_holds_and_skips_the_rest_in_order(store):
    s = pricey(load_agents_settings())
    stop = load_agents_settings().prebuild.spend_stop_usd  # the configured $3
    ev = open_month(store)
    users = user_runtime(ScriptedChatModel(steps={"*": []}), InMemoryAnswerCache())
    model = BriefModel(usage=BIG_REPLY)
    ccns = [ccn_of(i) for i in range(N_FACILITIES, 0, -1)]
    out = prebuild(job_runtime(model, InMemoryAnswerCache(), spend=stop, settings=s), ev, ccns)

    assert out.built > 0 and out.skipped > 0, out.line()
    assert (out.built + out.skipped, out.failed, out.fallback) == (len(ccns), 0, 0), out.failures
    assert out.cost_usd <= stop  # never past the stop, even with 5 briefs in flight
    # it stopped only when one more brief might not fit, and skipped the list's tail (the demo book goes first)
    assert out.cost_usd + brief_max_cost_usd(s) > stop
    assert out.skipped_ccns == ccns[out.built :]
    assert sorted(out.in_cache) == sorted(ccns[: out.built])
    assert out.as_dict()["skipped"] == out.skipped and out.as_dict()["spend_stop_usd"] == stop
    assert f"{out.skipped} skipped (the $3.00 spend stop)" in out.line()
    assert asyncio.run(users.counter.usage(DAY)).runs == 0  # never the users' counter


def test_a_stop_below_one_brief_at_its_most_skips_everything_without_a_model_call(store):
    ev = open_month(store)
    model = BriefModel()
    rt = job_runtime(model, InMemoryAnswerCache(), spend=0.01)
    out = prebuild(rt, ev, [ccn_of(60), ccn_of(59)])
    assert (out.built, out.skipped, out.failed, out.runs, out.cost_usd) == (0, 2, 0, 0, 0.0)
    assert model.calls == []


def test_the_prebuild_refuses_the_users_counter(store):
    ev = open_month(store)
    rt = user_runtime(BriefModel(), InMemoryAnswerCache())
    with pytest.raises(TypeError, match="JobLimit"):
        prebuild(rt, ev, [ccn_of(60)])


def test_briefs_run_at_most_concurrency_at_a_time(store):
    ev = open_month(store)
    model = BriefModel(delay_s=0.02)
    out = prebuild(
        job_runtime(model, InMemoryAnswerCache()), ev, [ccn_of(i) for i in range(41, 53)], 5
    )
    assert out.built == 12, out.failures
    assert model.max_in_flight == 5


# ----------------------------------------------------------------------------- which facilities


def test_the_books_riskiest_then_the_months_top_riskiest(store):
    ev = open_month(store)
    book = [ccn_of(3), ccn_of(55), "999999", ccn_of(2)]  # 55 is in the top 50; 999999 isn't scored
    ccns = asyncio.run(select_ccns(ev.tools, ev.source, top=50, book=book, book_top_n=2))
    assert ccns[:2] == [ccn_of(55), ccn_of(3)]  # the book's top 2 first, by p
    # then the month's, without 55 again
    assert ccns[2:] == [ccn_of(i) for i in range(60, 10, -1) if i != 55]
    assert len(set(ccns)) == len(ccns)
    assert asyncio.run(select_ccns(ev.tools, ev.source, top=0, book=[], book_top_n=10)) == []


def test_the_demo_book_file_loads_normalized(tmp_path):
    path = tmp_path / "book.yaml"
    path.write_text(yaml.safe_dump({"ccns": [" 01a193", "015009", "01A193"]}), encoding="utf-8")
    assert load_demo_book(path) == ["01A193", "015009"]
    demo = load_demo_book("configs/demo_book.yaml")  # the repo's file
    assert len(demo) == len(set(demo)) >= 10
    # every demo facility is pre-built
    assert load_agents_settings().prebuild.book_top_n >= len(demo)


def test_run_job_opens_the_current_month_and_caches_the_selection(store, tmp_path):
    write_evidence(store, SCORES)
    book = tmp_path / "book.yaml"
    book.write_text(yaml.safe_dump({"ccns": [ccn_of(1), ccn_of(2)]}), encoding="utf-8")
    s = load_agents_settings()
    plan = PrebuildPlan.of(s.prebuild, top=3, book=str(book), book_top_n=1)
    cache = InMemoryAnswerCache()
    out = asyncio.run(
        run_job(
            store,
            PREFIX,
            s,
            plan,
            model=ModelPair(primary=BriefModel(), primary_id=s.model.primary),
            cache=cache,
        )
    )
    assert (out.v, out.briefs, out.built, len(cache)) == (V, 4, 4, 4)
    assert out.run_limit == 4 * (1 + s.limits.max_subagent_calls)


def test_with_nothing_to_brief_no_model_is_built(store):
    # the DAG's local runs (--env dev): --top 0 --book-top-n 0, so no Vertex credentials and no call
    write_evidence(store, SCORES)
    s = load_agents_settings()
    plan = PrebuildPlan.of(s.prebuild, top=0, book_top_n=0)

    def no_model() -> ModelPair:
        raise AssertionError("a model was built with nothing to brief")

    out = asyncio.run(run_job(store, PREFIX, s, plan, model=no_model, cache=InMemoryAnswerCache()))
    assert (out.v, out.briefs, out.runs, out.cost_usd, out.failed) == (V, 0, 0, 0.0, 0)


def _env_file(root) -> str:
    path = root / "env.yaml"
    env = {
        "env": "toy",
        "object_store": {"kind": "local", "root": root.as_posix()},
        "metadata_store": {"url": f"sqlite:///{(root / 'meta.db').as_posix()}"},
        "logging": {"log_dir": (root / "logs").as_posix()},
    }
    path.write_text(yaml.safe_dump(env), encoding="utf-8")
    return str(path)


def test_the_cli_prints_one_summary_and_exits_0(tmp_path, monkeypatch):
    monkeypatch.delenv("PI_AGENTS_CACHE_BACKEND", raising=False)
    write_evidence(LocalObjectStore(tmp_path, immutable=None), SCORES)
    s = load_agents_settings()
    monkeypatch.setattr(
        model_module,
        "build_models",
        lambda settings: ModelPair(primary=BriefModel(), primary_id=s.model.primary),
    )
    res = CliRunner().invoke(
        agents_app,
        ["prebuild-briefs", "--env-file", _env_file(tmp_path), "--top", "2", "--concurrency", "2"],
    )
    assert res.exit_code == 0, res.output
    summary = json.loads(res.output.strip().splitlines()[-1])
    assert summary | {"cost_usd": 0} == {
        "v": V,
        "briefs": 2,
        "built": 2,
        "cached_hit": 0,
        "fallback": 0,
        "failed": 0,
        "skipped": 0,
        "runs": 2,
        "run_limit": 2 * (1 + s.limits.max_subagent_calls),
        "cost_usd": 0,
        "spend_stop_usd": s.prebuild.spend_stop_usd,
    }
    assert f"prebuild-briefs {V}: 2 briefs: 2 built" in res.output


def test_the_cli_exits_1_when_every_brief_is_a_fallback(tmp_path, monkeypatch):
    """A model that always fails (Vertex down, a 403 before the grant, a 429) makes every brief a fallback, which
    isn't cached: the task fails, so the DAG run goes red and emails, instead of a green run with an empty cache."""
    monkeypatch.delenv("PI_AGENTS_CACHE_BACKEND", raising=False)
    write_evidence(LocalObjectStore(tmp_path, immutable=None), SCORES)
    s = load_agents_settings()
    monkeypatch.setattr(
        model_module,
        "build_models",
        lambda settings: ModelPair(
            primary=BriefModel(failing=set(ROW)), primary_id=s.model.primary
        ),
    )
    res = CliRunner().invoke(
        agents_app,
        ["prebuild-briefs", "--env-file", _env_file(tmp_path), "--top", "2", "--concurrency", "2"],
    )
    assert res.exit_code == 1, res.output
    summary = json.loads(res.output.strip().splitlines()[-1])
    assert (summary["built"], summary["fallback"], summary["failed"]) == (0, 2, 0)
    assert "fallback, not cached:" in res.output


def test_the_cli_without_evidence_exits_2(tmp_path, monkeypatch):
    monkeypatch.setattr(model_module, "build_models", lambda settings: None)
    res = CliRunner().invoke(agents_app, ["prebuild-briefs", "--env-file", _env_file(tmp_path)])
    assert res.exit_code == 2, res.output
    assert "run build-evidence first" in res.output
