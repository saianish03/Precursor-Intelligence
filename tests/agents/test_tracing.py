"""C1: the traces (docs/AGENTS_PLAN.md C1), on the runner's demo agent with an in-memory exporter: no network.

Done when one request shows as one trace with the model and tool calls under it, and a nested run under the tool
call that started it.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from collections.abc import Sequence
from typing import Any

import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from test_runner import (
    DATA,
    PASSAGE,
    PRIMARY,
    Backend,
    Hooks,
    brief,
    call_tool,
    demo_definition,
    happy,
    parent_definition,
    run,
    runtime,
    score_id,
    scripted,
)

from precursorintelligence.agents import tracing
from precursorintelligence.agents.runner import AgentInputError, RunHooks, run_agent
from precursorintelligence.agents.settings import load_agents_settings
from precursorintelligence.agents.tracing import (
    ATTRIBUTES,
    TracingHooks,
    build_tracer_provider,
    tracing_hooks,
)
from precursorintelligence.common.config import ConfigError


def traced(tmp_path, model, *, sample_ratio: float = 1.0, exporter: SpanExporter | None = None):
    """The runner's test runtime with spans going to an in-memory exporter (sent as each span ends)."""
    rt, logs = runtime(tmp_path, model)
    rt.settings.tracing.sample_ratio = sample_ratio
    memory = InMemorySpanExporter()
    rt.hooks = tracing_hooks(rt.settings, logs, exporter=exporter or memory, batch=False)
    return rt, logs, memory


def by_name(spans: Sequence[ReadableSpan]) -> dict[str, list[ReadableSpan]]:
    out: dict[str, list[ReadableSpan]] = {}
    for s in spans:
        out.setdefault(s.name, []).append(s)
    return out


def parent_of(span: ReadableSpan) -> int | None:
    return span.parent.span_id if span.parent is not None else None


# ----------------------------------------------------------------------------- one request, one trace


def test_one_request_is_one_trace_with_the_model_and_tool_calls_under_the_run(tmp_path):
    rt, logs, memory = traced(tmp_path, happy())
    out = run(rt, {"ccn": "015009"}, Backend())
    assert not out.fallback

    spans = memory.get_finished_spans()
    names = by_name(spans)
    assert sorted(names) == ["agent.demo", "model.call", "tool.get_score"]
    assert len({s.context.trace_id for s in spans}) == 1  # one trace

    (root,) = names["agent.demo"]
    assert root.parent is None
    assert len(names["model.call"]) == 2  # the tool call, then the answer
    for child in names["model.call"] + names["tool.get_score"]:
        assert parent_of(child) == root.context.span_id

    assert dict(root.attributes or {}) == {
        "agent": "demo",
        "request_id": "req-1",
        "parent": "",
        "prompt_version": 1,
        "model": PRIMARY,
        "outcome": "answered",
    }
    first, second = sorted(names["model.call"], key=lambda s: s.start_time or 0)
    assert dict(first.attributes or {}) == {
        "agent": "demo",
        "prompt_version": 1,
        "request_id": "req-1",
        "call": 1,
        "phase": "answer",
        "model": PRIMARY,
        "tool_calls": 1,
    }
    assert second.attributes["call"] == 2  # type: ignore[index]
    (tool_span,) = names["tool.get_score"]
    assert dict(tool_span.attributes or {}) == {
        "tool": "get_score",
        "agent": "demo",
        "request_id": "req-1",
        "outcome": "ok",
    }
    # the C2 log lines are unchanged: the tracing hooks pass them through
    assert [line.outcome for line in logs.lines] == ["answered"]


# ----------------------------------------------------------------------------- nested runs


def test_a_nested_runs_span_sits_under_the_parents_tool_span_in_the_same_trace(tmp_path):
    model = scripted(
        ask_child=[
            call_tool("ask_child", claim="falls"),
            call_tool("get_score", ccn="015009"),
            brief("with a quote", score_id("015009"), PASSAGE),
        ],
        child_lookup=[call_tool("child_lookup", claim="falls"), brief("q", PASSAGE)],
    )
    rt, _, memory = traced(tmp_path, model)
    out = run(rt, {"ccn": "015009"}, Backend(), parent_definition())
    assert not out.fallback

    spans = memory.get_finished_spans()
    names = by_name(spans)
    assert len({s.context.trace_id for s in spans}) == 1
    (parent_run,) = names["agent.demo"]
    (ask,) = names["tool.ask_child"]
    (child_run,) = names["agent.child"]
    (child_tool,) = names["tool.child_lookup"]
    assert parent_of(ask) == parent_run.context.span_id
    assert (
        parent_of(child_run) == ask.context.span_id
    )  # through OpenTelemetry's context, not our own bookkeeping
    assert child_run.attributes["parent"] == "demo"  # type: ignore[index]
    assert parent_of(child_tool) == child_run.context.span_id
    child_calls = [s for s in names["model.call"] if s.attributes["agent"] == "child"]  # type: ignore[index]
    assert child_calls and all(parent_of(s) == child_run.context.span_id for s in child_calls)


def test_two_requests_at_once_are_two_traces_each_with_its_own_calls(tmp_path):
    """The runner runs one reply's tool calls one after another, so their spans can't cross. Requests do run at
    once (the API serves several per instance), and each keeps its own trace through OpenTelemetry's context."""
    rt_a, logs, memory = traced(tmp_path, happy())
    rt_b = dataclasses.replace(rt_a, model=dataclasses.replace(rt_a.model, primary=happy()))

    async def both() -> None:
        await asyncio.gather(
            run_agent(
                rt_a,
                demo_definition(),
                {"ccn": "015009"},
                data=DATA,
                request_id="req-a",
                tools=Backend(),
            ),
            run_agent(
                rt_b,
                demo_definition(),
                {"ccn": "015009"},
                data=DATA,
                request_id="req-b",
                tools=Backend(),
            ),
        )

    asyncio.run(both())
    spans = memory.get_finished_spans()
    traces: dict[int, set[str]] = {}
    for s in spans:
        traces.setdefault(s.context.trace_id, set()).add(str((s.attributes or {})["request_id"]))
    assert sorted(traces.values(), key=sorted) == [{"req-a"}, {"req-b"}]
    for s in spans:
        if s.name != "agent.demo":
            (root,) = [
                r
                for r in spans
                if r.name == "agent.demo" and r.context.trace_id == s.context.trace_id
            ]
            assert parent_of(s) == root.context.span_id


# ----------------------------------------------------------------------------- what a span carries


def test_spans_carry_only_the_allowed_keys_and_never_the_users_input(tmp_path):
    rt, _, memory = traced(tmp_path, happy())
    run(rt, {"ccn": "015009"}, Backend())
    with pytest.raises(AgentInputError):
        run(rt, {"ccn": "QUESTION-TEXT-HERE"}, Backend())

    for s in memory.get_finished_spans():
        assert set(s.attributes or {}) <= ATTRIBUTES
        assert not s.events  # no recorded exception: its message can quote the input
        text = repr(dict(s.attributes or {})) + str(s.status.description)
        assert "015009" not in text and "QUESTION-TEXT-HERE" not in text
    (failed,) = [s for s in memory.get_finished_spans() if s.status.status_code is StatusCode.ERROR]
    assert failed.name == "agent.demo"
    assert failed.attributes["error.type"] == "AgentInputError"  # type: ignore[index]
    assert failed.status.description == "AgentInputError"


def test_an_attribute_outside_the_allowlist_is_dropped(tmp_path):
    provider = build_tracer_provider(
        load_agents_settings(), exporter=(memory := InMemorySpanExporter()), batch=False
    )
    assert provider is not None
    hooks = TracingHooks(provider)
    with hooks.span("agent.demo", {"agent": "demo", "question": "my question"}) as span:
        span.set_attribute("api_key", "secret")
        span.set_attribute("model", "m")
    (s,) = memory.get_finished_spans()
    assert dict(s.attributes or {}) == {"agent": "demo", "model": "m"}


# ----------------------------------------------------------------------------- never at the user's cost


class DownExporter(SpanExporter):
    """Cloud Trace when it is down."""

    def __init__(self) -> None:
        self.tries = 0

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.tries += 1
        raise ConnectionError("trace backend unreachable")


def test_an_exporter_that_fails_never_fails_a_request_and_warns_once(tmp_path, caplog):
    down = DownExporter()
    rt, _, _ = traced(tmp_path, happy(), exporter=down)
    with caplog.at_level(logging.WARNING, logger=tracing.__name__):
        first = run(rt, {"ccn": "015009"}, Backend())
        second = run(
            rt, {"ccn": "015009"}, Backend()
        )  # a cache hit: its run span fails to send too
    assert not first.fallback and not second.fallback
    assert down.tries >= 2
    warnings = [r for r in caplog.records if r.name == tracing.__name__]
    assert len(warnings) == 1 and "dropped" in warnings[0].getMessage()


class FlakyExporter(SpanExporter):
    """Cloud Trace going down, coming back, then going down again."""

    def __init__(self) -> None:
        self.down = True

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if self.down:
            raise ConnectionError("trace backend unreachable")
        return SpanExportResult.SUCCESS


def test_a_second_outage_after_a_recovery_warns_again(tmp_path, caplog):
    flaky = FlakyExporter()
    rt, _, _ = traced(tmp_path, happy(), exporter=flaky)
    with caplog.at_level(logging.WARNING, logger=tracing.__name__):
        run(rt, {"ccn": "015009"}, Backend())  # down: one warning for the whole outage
        flaky.down = False
        run(rt, {"ccn": "015009"}, Backend())  # back up
        flaky.down = True
        run(rt, {"ccn": "015009"}, Backend())  # down again: warned again
    assert len([r for r in caplog.records if r.name == tracing.__name__]) == 2


def test_cloud_trace_with_no_credentials_runs_without_traces_and_warns_once(monkeypatch, caplog):
    import opentelemetry.exporter.cloud_trace as cloud_trace
    from google.auth.exceptions import DefaultCredentialsError

    def no_credentials(**kw: Any) -> None:
        raise DefaultCredentialsError("no credentials")

    monkeypatch.setattr(cloud_trace, "CloudTraceSpanExporter", no_credentials)
    settings = load_agents_settings()
    settings.tracing.exporter = "cloud_trace"
    inner = Hooks()
    with caplog.at_level(logging.WARNING, logger=tracing.__name__):
        hooks = tracing_hooks(settings, inner)
    assert hooks is inner  # tracing is off, the log lines go on
    assert len([r for r in caplog.records if r.name == tracing.__name__]) == 1


def test_cloud_trace_gets_the_project_and_a_batch_processor(monkeypatch):
    import opentelemetry.exporter.cloud_trace as cloud_trace

    built: dict[str, Any] = {}

    class FakeCloudTrace(InMemorySpanExporter):
        def __init__(self, project_id: str) -> None:
            super().__init__()
            built["project_id"] = project_id

    monkeypatch.setattr(cloud_trace, "CloudTraceSpanExporter", FakeCloudTrace)
    settings = load_agents_settings()
    settings.tracing.exporter = "cloud_trace"
    hooks = tracing_hooks(settings, RunHooks())
    assert isinstance(hooks, TracingHooks)
    assert built == {"project_id": settings.gcp.project}
    processors = hooks.provider._active_span_processor._span_processors  # type: ignore[attr-defined]
    assert [type(p).__name__ for p in processors] == ["BatchSpanProcessor"]
    hooks.shutdown()


def test_shutdown_sends_the_spans_still_queued(tmp_path):
    rt, logs, _ = traced(tmp_path, happy())
    memory = InMemorySpanExporter()
    hooks = tracing_hooks(rt.settings, logs, exporter=memory)  # batched, as on Cloud Run
    rt.hooks = hooks
    run(rt, {"ccn": "015009"}, Backend())
    hooks.shutdown()
    assert {s.name for s in memory.get_finished_spans()} == {
        "agent.demo",
        "model.call",
        "tool.get_score",
    }


# ----------------------------------------------------------------------------- the settings


def test_no_tracing_by_default():
    settings = load_agents_settings()
    assert (settings.tracing.exporter, settings.tracing.sample_ratio) == ("none", 1.0)
    inner = RunHooks()
    assert tracing_hooks(settings, inner) is inner


def test_the_mlflow_exporter_is_passed_by_the_evaluation_harness():
    settings = load_agents_settings()
    settings.tracing.exporter = "mlflow"
    with pytest.raises(ConfigError, match="mlflow"):
        tracing_hooks(settings, RunHooks())
    memory = InMemorySpanExporter()
    assert isinstance(tracing_hooks(settings, RunHooks(), exporter=memory), TracingHooks)


def test_a_sample_ratio_of_zero_keeps_no_trace_and_the_run_still_answers(tmp_path):
    rt, _, memory = traced(tmp_path, happy(), sample_ratio=0.0)
    out = run(rt, {"ccn": "015009"}, Backend())
    assert not out.fallback
    assert memory.get_finished_spans() == ()
