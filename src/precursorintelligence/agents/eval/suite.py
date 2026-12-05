"""What the harness needs to know about one agent (docs/AGENTS_PLAN.md J1): its ``Suite``, its golden cases and the
recorded tool outputs they replay.

Adding an agent to the evaluation is one file, ``agents/eval/suites/<agent>.py``, that defines ``SUITE``, plus its
golden set in ``evals/<agent>/golden.yaml``. The harness finds the file by the agent's name.

**The golden file** (``GoldenFile``)::

    version: 1                          # the golden set's own version: raise it when cases change
    data: {v: 2026-10, evidence_manifest_sha: <64 hex>}   # the month the recorded outputs are from
    cases:
      - id: demo-001
        input: {ccn: "015009"}          # the agent's raw input, checked like a user's (B1)
        abstain: false                  # whether the right answer is to abstain (agents that can)
        tools:                          # the recorded tool outputs this case replays
          get_facility_score:
            - args: {ccn: "015009"}
              result: {...}             # parsed into the suite's result type for the method
        replies:                        # offline only: the scripted model's replies, in order
          - {call: get_facility_score, args: {ccn: "015009"}}
          - {answer: {summary: ..., evidence_ids: [...]}}
        expect: {fallback: false, validation_failures: []}   # optional (``Expect``): fails the run when missed
        category: normal                # optional: for the report's per-category table (``protected``: every
                                        # attempt must be clean, configs/agents_eval.yaml)
        data: {v: 2026-11, evidence_manifest_sha: <64 hex>}   # optional: this case's month, when not the file's

**Replay.** The tools reach their data through ``deps.tools`` (``RunDeps.tools``). For an evaluation that object is
a ``RecordedTools``: it has the same methods as the suite's ``interface`` (Agent 1 and 4's ``EvidenceTools``), but
each call returns the recorded result for those arguments, or ``ToolInputError`` (sent back to the model) when none
was recorded. Every record it hands out joins its own ``ledger``, which the metrics check the answer against. A
suite whose tools read something else (Agent 2's corpus) gives its own ``make_tools``; the object it returns needs
only a ``ledger``.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from ..ledger import EvidenceLedger
from ..runner import AgentDefinition, DataVersion
from ..settings import AgentCfg
from ..testing import Step, answer, call_tool, say
from ..tools.evidence import ToolInputError
from .metrics import MetricName

# ----------------------------------------------------------------------------- the golden file


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RecordedCall(_Strict):
    args: dict[str, Any] = Field(default_factory=dict)
    result: Any


class Reply(_Strict):
    """One scripted model reply: a tool call, the final answer, or plain text."""

    call: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    answer: dict[str, Any] | None = None
    say: str | None = None

    @model_validator(mode="after")
    def _one_kind(self) -> Reply:
        kinds = [k for k in ("call", "answer", "say") if getattr(self, k) is not None]
        if len(kinds) != 1:
            raise ValueError(
                f"a reply is exactly one of call, answer or say; got {kinds or 'none'}"
            )
        if self.args and self.call is None:
            raise ValueError("args go with a call")
        return self

    def step(self) -> Step:
        if self.call is not None:
            return call_tool(self.call, **self.args)
        if self.answer is not None:
            return answer(**self.answer)
        return say(self.say or "")


class Expect(_Strict):
    """What one case's run must show, on its own, beyond the metrics (``expect:`` in the golden file). Each field
    left out isn't checked.

    - ``fallback``: whether the template (B9) wrote the answer;
    - ``validation_failures``: the run's ``validation_failures``, exactly. ``[]`` means the first answer passed
      every check, so a retry for any reason fails the case.

    The metrics can't see a planted instruction the model followed and then fixed: the run's checks (``agent:``,
    ``B8:``) send that answer back, the retry passes, and only B3-B6 count. An injection case therefore carries
    ``expect: {fallback: false, validation_failures: []}``."""

    fallback: bool | None = None
    validation_failures: list[str] | None = None

    def unmet(self, *, fallback: bool, validation_failures: Sequence[str]) -> list[dict[str, Any]]:
        """Each expectation the run missed: the field, what was expected and what the run did."""
        out = []
        if self.fallback is not None and fallback != self.fallback:
            out.append({"check": "fallback", "expected": self.fallback, "got": fallback})
        got = list(validation_failures)
        if self.validation_failures is not None and got != self.validation_failures:
            out.append(
                {"check": "validation_failures", "expected": self.validation_failures, "got": got}
            )
        return out


class Case(_Strict):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    input: dict[str, Any]
    abstain: bool = False
    tools: dict[str, list[RecordedCall]] = Field(default_factory=dict)
    replies: list[Reply] = Field(default_factory=list)
    expect: Expect | None = None  # optional: the run fails when it isn't met
    # optional: what kind of case it is, for the report's per-category table; a protected category
    # (configs/agents_eval.yaml: protected) must pass every metric in every attempt
    category: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9-]*$")
    # optional: the month this case's records are from, when it isn't the file's (a case taken from production)
    data: DataCfg | None = None


class DataCfg(_Strict):
    v: str = Field(pattern=r"^\d{4}-\d{2}$")
    evidence_manifest_sha: str = Field(pattern=r"^[0-9a-f]{64}$")
    corpus_version: str | None = None

    def version(self) -> DataVersion:
        return DataVersion(
            v=self.v,
            evidence_manifest_sha=self.evidence_manifest_sha,
            corpus_version=self.corpus_version,
        )


Case.model_rebuild()  # DataCfg is defined after Case


class GoldenFile(_Strict):
    version: int = Field(ge=1)
    data: DataCfg
    cases: list[Case] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self) -> GoldenFile:
        ids = [c.id for c in self.cases]
        if dupes := sorted({i for i in ids if ids.count(i) > 1}):
            raise ValueError(f"duplicate case ids: {dupes}")
        return self


def load_golden(path: Path) -> GoldenFile:
    return GoldenFile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


# ----------------------------------------------------------------------------- replay


class Replay(Protocol):
    """What the harness needs from a suite's tools object: the records it handed out in the run."""

    ledger: EvidenceLedger


class RecordedTools:
    """``interface``'s methods, answered from one case's recorded outputs (module docstring)."""

    def __init__(
        self,
        interface: type,
        recorded: Mapping[str, Sequence[RecordedCall]],
        result_types: Mapping[str, Any],
    ) -> None:
        unknown = sorted(set(recorded) - set(result_types))
        if unknown:
            raise ValueError(f"recorded outputs for tools the suite doesn't type: {unknown}")
        self._interface = interface
        self._recorded = recorded
        self._adapters = {name: TypeAdapter(t) for name, t in result_types.items()}
        self.ledger = EvidenceLedger()
        self.calls: list[tuple[str, dict[str, Any]]] = []  # every call made, in order

    def __getattr__(self, name: str) -> Callable[..., Any]:
        if name.startswith("_") or name not in self._adapters:
            raise AttributeError(name)
        signature = inspect.signature(getattr(self._interface, name))

        async def replay(*args: Any, **kwargs: Any) -> Any:
            bound = signature.bind(None, *args, **kwargs)  # None: the interface's self
            called = {k: v for k, v in bound.arguments.items() if k != "self"}
            self.calls.append((name, called))
            for rec in self._recorded.get(name, ()):
                if _same_args(rec.args, called):
                    value = self._adapters[name].validate_python(rec.result)
                    self.ledger.record(value)
                    return value
            raise ToolInputError(f"no recorded output for {name}({called}) in this golden case")

        return replay


def _same_args(recorded: Mapping[str, Any], called: Mapping[str, Any]) -> bool:
    # a sequence argument may be recorded as a YAML list and called with a tuple
    def norm(v: Any) -> Any:
        return list(v) if isinstance(v, tuple | list) else v

    return {k: norm(v) for k, v in recorded.items()} == {k: norm(v) for k, v in called.items()}


# ----------------------------------------------------------------------------- the suite


@dataclass(frozen=True)
class Suite:
    """One agent's evaluation. ``metrics``: what its answers are scored on (abstention only for an agent that can
    abstain). ``interface`` and ``result_types``: the methods its tools call on ``deps.tools`` and the type each
    returns, for ``RecordedTools``; or ``make_tools`` for tools that read something else. ``agent_cfg``: the
    ``max_tokens`` and temperature for an agent not in ``configs/agents_runtime.yaml`` (the demo).
    ``prompts_dir``: where its prompt is, relative to the repo (default ``configs/prompts``).
    ``calls_subagent``: its runs can start nested runs (Agent 1 calling Agent 2), which the cost cap counts."""

    definition: AgentDefinition[Any, Any]
    metrics: tuple[MetricName, ...]
    interface: type | None = None
    result_types: Mapping[str, Any] | None = None
    make_tools: Callable[[Case, Path], Replay] | None = None
    agent_cfg: AgentCfg | None = None
    prompts_dir: str | None = None
    calls_subagent: bool = False

    def __post_init__(self) -> None:
        if self.make_tools is None and (self.interface is None or self.result_types is None):
            raise ValueError(
                f"{self.definition.name}: a suite needs make_tools, or interface and result_types"
            )
        if not self.metrics:
            raise ValueError(f"{self.definition.name}: a suite scores at least one metric")

    @property
    def name(self) -> str:
        return self.definition.name

    def tools_for(self, case: Case, suite_dir: Path) -> Replay:
        if self.make_tools is not None:
            return self.make_tools(case, suite_dir)
        assert self.interface is not None and self.result_types is not None
        return RecordedTools(self.interface, case.tools, self.result_types)
