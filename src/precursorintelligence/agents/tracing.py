"""C1: the traces (docs/AGENTS_PLAN.md C1).

``TracingHooks`` turns the runner's span hook into OpenTelemetry spans: one per agent run (``agent.<name>``), one per
model call (``model.call``) and one per tool call (``tool.<name>``). They nest through OpenTelemetry's own context
(contextvars), so one request is one trace: the model and tool calls sit under the run, and a nested run (Agent 2
called as Agent 1's tool) sits under the tool call that started it. Its log hooks pass through to C2's
``JsonLogHooks`` unchanged.

**What a span carries:** only the keys in ``ATTRIBUTES`` (the agent, prompt version, model, request id and the
run's shape). Anything else the runner hands over is dropped here, so a question, a message, a tool's arguments or
result, a token count or a key can't reach a trace. An error is recorded by its type name only (its message can
quote the input).

**Where spans go** is ``tracing.exporter`` in ``configs/agents_runtime.yaml`` (``PI_AGENTS_TRACE_EXPORTER``):

- ``none`` (the default: tests and local runs): no tracing at all, the runtime keeps plain ``JsonLogHooks``;
- ``cloud_trace`` (Cloud Run): Google Cloud Trace, through a ``BatchSpanProcessor``;
- ``mlflow`` (evaluation runs): the caller passes the exporter (``exporter=``); J1's harness owns it.

``tracing.sample_ratio`` keeps that share of traces (1.0, every one, by default: traffic is low). A nested run
follows its parent's decision, so a trace is always whole.

**Never at the user's cost:** spans are queued and sent from a background thread, so a request never waits on an
export, and a full queue drops spans. Missing credentials at startup turn tracing off with one warning; exports
that fail (Cloud Trace down) log one warning per outage and their spans are dropped. The span hook itself is guarded by the
runner (``runner._safe_span``).

**On Cloud Run** the CPU is only allocated while a request runs (``cpu_idle = true``, request-based billing), so the
background thread is throttled between requests: spans can arrive in Cloud Trace late (with the next request), and
the ones still queued when an instance is shut down can be lost. The API flushes on shutdown
(``shutdown``, from its lifespan), which saves most of them.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
from opentelemetry.trace import Span, Status, StatusCode

from precursorintelligence.common.config import ConfigError

from .runner import CallLog, RunHooks, RunLog
from .settings import AgentsSettings

log = logging.getLogger(__name__)

SERVICE_NAME = "precursorintelligence-agents"
TRACER_NAME = "precursorintelligence.agents"
FLUSH_TIMEOUT_MS = 5_000  # Cloud Run gives an instance 10 s after SIGTERM

ATTRIBUTES = frozenset(
    {
        "agent",
        "prompt_version",
        "model",
        "request_id",
        "parent",
        "outcome",
        "call",
        "phase",
        "tool",
        "tool_calls",
        "error.type",
    }
)
"""The only span attributes that leave the process: ids and the run's shape, never what the user wrote."""


def _allowed(attributes: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in attributes.items() if k in ATTRIBUTES and v is not None}


class _Span:
    """What the span hook yields to the runner: ``set_attribute`` through the allowlist."""

    def __init__(self, span: Span) -> None:
        self._span = span

    def set_attribute(self, key: str, value: Any) -> None:
        if key in ATTRIBUTES and value is not None:
            self._span.set_attribute(key, value)


class TracingHooks(RunHooks):
    """The runner's span hook as OpenTelemetry spans on ``provider``; ``log`` and ``call`` go to ``inner``
    (C2's ``JsonLogHooks`` in the API)."""

    def __init__(self, provider: TracerProvider, inner: RunHooks | None = None) -> None:
        self.provider = provider
        self.inner = inner if inner is not None else RunHooks()
        self._tracer = provider.get_tracer(TRACER_NAME)

    def log(self, line: RunLog) -> None:
        self.inner.log(line)

    def call(self, line: CallLog) -> None:
        self.inner.call(line)

    @contextmanager
    def span(self, name: str, attributes: dict[str, Any]) -> Iterator[Any]:
        # record_exception off: an exception's message can quote the input; only its type is kept
        with self._tracer.start_as_current_span(
            name,
            attributes=_allowed(attributes),
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                yield _Span(span)
            except BaseException as exc:
                span.set_attribute("error.type", type(exc).__name__)
                span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
                raise

    def shutdown(self) -> None:
        """Send what is queued (at most ``FLUSH_TIMEOUT_MS``), then stop."""
        self.inner.shutdown()
        self.provider.force_flush(FLUSH_TIMEOUT_MS)
        self.provider.shutdown()


class _FailsQuietly(SpanExporter):
    """An exporter that never raises and warns once per outage when exports start failing (Cloud Trace down, a lost
    credential): the spans of a failed export are dropped."""

    def __init__(self, inner: SpanExporter, name: str) -> None:
        self._inner = inner
        self._name = name
        self._warned = False

    def _failed(self, why: str) -> SpanExportResult:
        if not self._warned:
            self._warned = True
            log.warning(
                "sending spans to %s failed (%s); they are dropped until it recovers (shown once per outage)",
                self._name,
                why,
            )
        return SpanExportResult.FAILURE

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            result = self._inner.export(spans)
        except Exception as exc:
            return self._failed(type(exc).__name__)
        if result is not SpanExportResult.SUCCESS:
            return self._failed("the export returned FAILURE")
        self._warned = False  # recovered: the next outage warns again
        return result

    def shutdown(self) -> None:
        try:
            self._inner.shutdown()
        except Exception:
            log.debug("the %s exporter failed to shut down", self._name, exc_info=True)

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        try:
            return self._inner.force_flush(timeout_millis)
        except Exception:
            return False


class _FirstOnly(logging.Filter):
    """Lets the first record through as a warning and drops the rest: the Cloud Trace exporter logs an error with a
    traceback on every failed batch, and _FailsQuietly already says it once per outage."""

    def __init__(self) -> None:
        super().__init__()
        self._seen = False

    def filter(self, record: logging.LogRecord) -> bool:
        if self._seen:
            return False
        self._seen = True
        record.levelno, record.levelname = logging.WARNING, "WARNING"
        return True


_CLOUD_TRACE_LOG_FILTER = (
    _FirstOnly()
)  # one per process: addFilter skips a filter that is already there


def _cloud_trace_exporter(settings: AgentsSettings) -> SpanExporter | None:
    """Cloud Trace's exporter, or None with one warning when it can't be built (no credentials)."""
    try:
        from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter

        exporter = CloudTraceSpanExporter(project_id=settings.gcp.project)  # type: ignore[no-untyped-call]
    except Exception as exc:
        log.warning(
            "Cloud Trace can't be reached (%s: %s); the agents run without traces",
            type(exc).__name__,
            exc,
        )
        return None
    logging.getLogger("opentelemetry.exporter.cloud_trace").addFilter(_CLOUD_TRACE_LOG_FILTER)
    return exporter


def build_tracer_provider(
    settings: AgentsSettings, *, exporter: SpanExporter | None = None, batch: bool = True
) -> TracerProvider | None:
    """The tracer provider ``tracing.exporter`` asks for, or None when tracing is off (``none``, or Cloud Trace with
    no credentials). ``exporter`` replaces the configured one (the MLflow side, and tests: an in-memory exporter
    with ``batch=False``, so spans are there as soon as they end)."""
    cfg = settings.tracing
    if exporter is None:
        if cfg.exporter == "none":
            return None
        if cfg.exporter == "mlflow":
            raise ConfigError(
                "tracing.exporter is mlflow, but no exporter was passed: the evaluation harness passes its own"
            )
        exporter = _cloud_trace_exporter(settings)
        if exporter is None:
            return None
        name = "Cloud Trace"
    else:
        name = type(exporter).__name__
    provider = TracerProvider(
        resource=Resource.create({"service.name": SERVICE_NAME}),
        sampler=ParentBased(TraceIdRatioBased(cfg.sample_ratio)),
    )
    quiet = _FailsQuietly(exporter, name)
    provider.add_span_processor(BatchSpanProcessor(quiet) if batch else SimpleSpanProcessor(quiet))
    return provider


def tracing_hooks(
    settings: AgentsSettings,
    inner: RunHooks,
    *,
    exporter: SpanExporter | None = None,
    batch: bool = True,
) -> RunHooks:
    """``inner`` with spans when tracing is on, else ``inner`` itself."""
    provider = build_tracer_provider(settings, exporter=exporter, batch=batch)
    return inner if provider is None else TracingHooks(provider, inner)
