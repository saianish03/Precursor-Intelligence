"""C2: the JSON log lines (docs/AGENTS_PLAN.md C2).

``JsonLogHooks`` writes one JSON line to stdout per model call (``llm_call``) and one per agent run (``agent_run``,
with the run's totals, cache hit, fallback and validator failures). On Cloud Run each line becomes a structured
Cloud Logging entry: ``severity`` and ``message`` are the fields Cloud Logging reads, the rest land in
``jsonPayload``. A run can make several calls (the tool loop, the format call, the retry), so one run is one
``agent_run`` line and as many ``llm_call`` lines as it made calls; a cache hit or a capped run makes none.

``CallLine`` and ``RunLine`` are the schema: every line is built through them, and they refuse unknown fields.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import asdict
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .runner import CallLog, RunHooks, RunLog


class _Line(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    severity: Literal["INFO", "WARNING"]
    message: str
    agent: str
    prompt_version: int | None
    model: str
    request_id: str
    parent: str | None
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    error: str | None


class CallLine(_Line):
    """One model call."""

    event: Literal["llm_call"]
    call: int
    phase: Literal["tools", "answer"]
    estimated: bool
    tool_calls: int


class RunLine(_Line):
    """One agent run, with its totals."""

    event: Literal["agent_run"]
    outcome: Literal["answered", "cache_hit", "fallback", "capped", "error"]
    cache_hit: bool
    fallback: bool
    requests: int
    validation_failures: list[str]


def call_line(line: CallLog) -> CallLine:
    return CallLine(
        event="llm_call",
        severity="WARNING" if line.error else "INFO",
        message=(
            f"{line.agent} call {line.call} ({line.phase}) on {line.model}: "
            f"{line.input_tokens} in, {line.output_tokens} out, ${line.cost_usd:.6f}"
            + (f"; {line.error}" if line.error else "")
        ),
        **asdict(line),
    )


def run_line(line: RunLog) -> RunLine:
    fields = asdict(line)
    fields["validation_failures"] = list(line.validation_failures)
    return RunLine(
        event="agent_run",
        severity="INFO" if line.outcome in ("answered", "cache_hit") else "WARNING",
        message=(
            f"{line.agent} {line.outcome}: {line.requests} calls, "
            f"{line.input_tokens} in, {line.output_tokens} out, ${line.cost_usd:.6f}"
        ),
        **fields,
    )


def _stdout(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


class JsonLogHooks(RunHooks):
    """The runner's log hooks as JSON lines; ``write`` gets one line of JSON at a time (stdout by default)."""

    def __init__(self, write: Callable[[str], None] = _stdout) -> None:
        self._write = write

    def call(self, line: CallLog) -> None:
        self._write(call_line(line).model_dump_json())

    def log(self, line: RunLog) -> None:
        self._write(run_line(line).model_dump_json())
