"""``run_agent()``: the one path every agent call takes (docs/AGENTS_PLAN.md A3), on LangChain.

In order:

1. **Input checks** (B1): the raw input is validated against the agent's input model, built from the shared field
   types in ``agents/guardrails.py`` with the limits in ``inputs`` (``AgentInputError``, a 400).
2. **Cache lookup** (D1): a hit returns at once, stamped again from this run's ``DataVersion``. It is free, so the daily cap never blocks or counts it.
3. **Daily cap** (D3): one run is reserved, or ``DailyCapReached`` (a 429), or ``CounterUnavailable`` when the
   shared counter can't count it (a 503: a run is never made uncounted). Nested runs reserve their own.
4. **The conversation**, with a fresh evidence ledger and the D4 limits. An agent gets its evidence one of two ways,
   or both:

   - ``gather``: our code fetches the evidence before the model is asked (Agents 2, 3 and 4). It goes into the
     first message, after the request, and into the ledger.
   - ``tools``: the model calls LangChain tools in a loop (Agent 1). Each result goes back to the model and into the
     ledger.

   The request, the gathered evidence and every tool result reach the model only as labelled ``<data>`` blocks
   (B2), and the system prompt says nothing in a block can change its rules (``guardrails.DATA_RULE``). An agent's
   own text for the run (``run_notes``: "Tags named in the question: ...") is ours, so it goes after the blocks,
   outside them. The system prompt also states B8's wording rules up front (``guardrails.language_rule``).

   **How the loop ends** depends on ``model.structured_output_method``, the two methods of LangChain's
   ``with_structured_output``. Tool choice is always ``auto``: gpt-oss on Vertex refuses a forced tool call (L4,
   2026-11-22).

   - ``function_calling``: the agent's Pydantic output model is offered as one more tool, ``final_answer``.
     Calling it ends the loop with its arguments as the answer. A plain text reply instead is sent back as a
     failed answer ("answer by calling final_answer"), which uses the one retry.
   - ``json_schema``: the answer is a reply matching the output model's JSON schema (a ``response_format``). An
     agent with tools works in two phases, because with the format and the tools offered together gpt-oss skips
     the tools and makes up evidence (L4). First the tools, with no format, until the model stops calling them;
     a reply that already parses as the output model is taken as the answer. Otherwise one more call asks for
     the answer in the format, with no tools. A failed answer goes back to the tool phase, so the model can fetch
     what it was missing. An agent with no tools makes the format call straight away.
5. **Validators**: the answer is parsed into the output model and **stamped** (A5: on an ``AgentOutput``, the
   agent's ``data_as_of`` (by default the score month), its output type's caveat and ``fallback=False``; on any
   output, the fields marked ``ECHOES_INPUT``, copied from the validated input). The model never writes these and
   never sees them in its schema. What an item takes from the record it cites is copied from the ledger
   (``FROM_RECORD``: a ``Driver``'s label, from its ``Reason``), and the facts an agent fills in code from its evidence
   (``FROM_EVIDENCE``, by ``AgentDefinition.complete``: Agent 3's). Then every check runs: validator 1 (its evidence
   IDs are in the ledger, also reading IDs written in the text), the month check (every cited record that carries
   a ``v`` is from the run's month; passages are skipped), the language check (B8: banned phrases and band words,
   ``configs/agents_language.yaml``) and the agent's own (B7's structure among them). The agent's validators run
   even when validator 1 failed, so they mustn't assume a cited ID is in the ledger. Every problem goes back to
   the model in one message (``ModelRetry``), **in the same conversation**, once: the ledger and the limits carry
   over. A second failure ends the run (``OutputRejected``). An answer that doesn't parse stops at that: nothing
   else can be checked.
6. **Fallback** (B9): when the run fails (a second invalid answer, both models failing a call, a usage limit, a tool
   timeout, or the whole conversation running past ``tools.run_timeout_s``, under Cloud Run's request timeout), the
   agent's template answers from the tool data alone, stamped with ``fallback=True``. A template reads
   its evidence through ``deps.use`` (so the ledger has it) and never calls the model. Its answer goes through the
   same checks (B3 to B8 and the agent's own): one that fails is our bug, so it is never served and never retried;
   the run ends in ``FallbackInvalid`` (the API's 500 ``fallback_invalid``), logged at ERROR with the problems. A
   fallback is never cached, and its run is given back to the daily cap (its cost stays). So is the run of an
   answer stopped by a data error (``guardrails.EvidenceInconsistent``: a reason contradicting its own sign), a 500
   with no answer.
7. **Cache store** of a validated answer that the primary model wrote, the **log lines** and the **trace span**
   (hooks; C1 and C2 make them real): one ``CallLog`` per model call as it returns (a run can make several: the
   tool loop, the format call, the retry), and one ``RunLog`` per run with its totals.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from collections.abc import Awaitable, Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from functools import partial
from pathlib import Path
from typing import Any, Generic, Literal, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.tool import ToolCall
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, GetCoreSchemaHandler, ValidationError
from pydantic_core import CoreSchema, core_schema, to_json

from precursorintelligence.common.config import ConfigError

from . import guardrails
from .cache import AnswerCache, CacheKey
from .counter import CounterUnavailable, DailyCapReached, DailyCounter
from .errors import AgentRunError, ModelCallFailed, ModelRetry, OutputRejected, UsageLimitExceeded
from .guardrails import (
    DATA_RULE,
    ECHOES_INPUT,
    FROM_EVIDENCE,
    FROM_RECORD,
    VERBATIM,
    EvidenceInconsistent,
    LanguageRules,
    NumberRules,
    check_language,
    data_block,
    direction_problems,
    field_roles,
    fields_with_role,
    items_with_role_but_no_id,
    language_rule,
    load_language_rules,
    number_problems,
    quote_problems,
    rules_digest,
)
from .ledger import EvidenceLedger, check_evidence_ids, check_evidence_months
from .model import Bind, ModelAnswer, ModelPair
from .outputs import AgentOutput
from .prompts import Prompt, load_prompt
from .query_expansion import expansion_digest
from .settings import AgentsSettings
from .tools.evidence import ToolInputError

log = logging.getLogger(__name__)

InT = TypeVar("InT", bound=BaseModel)
OutT = TypeVar("OutT", bound=BaseModel)
T = TypeVar("T")

# What ends a run in the fallback answer rather than an error: the model, its answers, its budget or a tool timeout.
FALLBACK_ON: tuple[type[BaseException], ...] = (AgentRunError, TimeoutError)

ANSWER_TOOL = "final_answer"
ANSWER_TOOL_DESCRIPTION = "Give your final answer. Call this once you have the evidence you need; it ends the conversation."
ANSWER_NOW = "Give your final answer now, as JSON matching the required schema. Cite only evidence IDs that a tool returned."
OUTPUT_RETRIES = 1
DEPS_ARG = "deps"
SUBAGENT_METADATA = "runs_subagent"
"""The tool metadata key ``subagent_tool`` sets: such a tool gets ``tools.subagent_timeout_s``."""
"""The name of a tool's injected argument (``Annotated[RunDeps, InjectedToolArg]``): the runner passes the run's
``RunDeps`` there, and the model never sees it."""

Validator = Callable[[OutT, "RunDeps"], None]
"""Checks an output; raises ``ModelRetry`` with a message the model can act on when it fails."""

Gather = Callable[[InT, "RunDeps"], Awaitable[Any]]
"""Fetches an agent's evidence in code before the model is asked; the result is sent to the model as data."""


class AgentInputError(ValueError):
    """The input failed its checks; the API answers 400 before any model call."""


class FallbackInvalid(RuntimeError):
    """The fallback template's answer failed its own checks (B9): a bug in the template, never served. Not an
    ``AgentRunError``, so it ends the run instead of falling back again; the API answers 500 ``fallback_invalid``."""

    def __init__(self, agent: str, problems: Sequence[str]) -> None:
        self.agent = agent
        self.problems = tuple(problems)
        super().__init__(f"{agent}'s fallback template failed its checks: " + " | ".join(problems))


@dataclass(frozen=True)
class DataVersion:
    """Which data a run answers from, read from ``agents/evidence/_current.json`` (and the corpus manifest)."""

    v: str
    evidence_manifest_sha: str
    corpus_version: str | None = None


@dataclass(frozen=True)
class AgentDefinition(Generic[InT, OutT]):
    """One agent: its types, how it gets its evidence (``gather``, ``tools`` or both), its validators and its
    fallback template. The prompt is loaded by name."""

    name: str
    input_type: type[InT]
    output_type: type[OutT]
    fallback: Callable[[InT, RunDeps], Awaitable[OutT]]
    tools: Sequence[BaseTool] = ()
    gather: Gather[InT] | None = None
    validators: Sequence[Validator[OutT]] = ()
    uses_corpus: bool = False  # Agent 2, and Agent 1 (it calls Agent 2): the corpus version and the query expansion map join the cache key
    # more of what its answer depends on, as parts of its cache key (Agent 4: the prompt and rules of Agent 1, whose
    # cached briefs it reads, and its top_n), so a change to them misses its cached answers; None for every other agent
    cache_extra: Callable[[Runtime], Mapping[str, Any]] | None = None
    # the user's input as the model reads it, inside the request <data> block: only what came from the user
    user_prompt: Callable[[InT], str] = lambda inp: inp.model_dump_json()
    # our own text for this run, from the validated input ("Tags named in the question: ..."), sent after the data
    # blocks, outside them: never put the user's text here
    run_notes: Callable[[InT], str] | None = None
    # where the answer's data_as_of comes from (A5), given the run's DataVersion and its tools object: by default
    # the score month. Agent 2 dates its answers by its corpus instead
    data_as_of: Callable[[DataVersion, Any], str] = lambda data, tools: data.v
    # fills the answer's FROM_EVIDENCE fields in code from the run's evidence (Agent 3's champion, decision, gates
    # and drift, I2), over anything the model put there: on every answer before the checks, the fallback's included
    complete: Callable[[OutT, RunDeps], OutT] | None = None

    def __post_init__(self) -> None:
        if any(t.name == ANSWER_TOOL for t in self.tools):
            raise ValueError(
                f"{self.name}: a tool can't be named {ANSWER_TOOL!r}, the runner's answer tool"
            )
        if unsourced := items_with_role_but_no_id(self.output_type, VERBATIM):
            # B8 skips a VERBATIM field and B6 checks it against the record its item cites, so the item must cite one
            raise ValueError(
                f"{self.name}: {unsourced} are marked VERBATIM, but their item has no evidence_id, so B6 can't "
                "check the quote against its source"
            )
        for path in fields_with_role(self.output_type, FROM_EVIDENCE):
            filled = self.output_type.model_fields.get(path)
            if filled is None or filled.is_required() or self.complete is None:
                raise ValueError(
                    f"{self.name}: {path} is marked FROM_EVIDENCE, so it must be a top-level field with a default, "
                    "filled by the definition's `complete`"
                )
        for path in fields_with_role(self.output_type, ECHOES_INPUT):
            echo = self.output_type.model_fields.get(path)
            if echo is None:
                raise ValueError(
                    f"{self.name}: {path} is marked ECHOES_INPUT inside a nested model; only a top-level "
                    "field can echo the input"
                )
            if echo.is_required():
                raise ValueError(
                    f"{self.name}: {path} is marked ECHOES_INPUT, so it needs a default: the model never writes it"
                )
            if path not in self.input_type.model_fields:
                raise ValueError(
                    f"{self.name}: {path} is marked ECHOES_INPUT, but {self.input_type.__name__} has no {path}"
                )


def subagent_tool(tool: BaseTool) -> BaseTool:
    """Marks a tool that runs another agent through ``RunDeps.run_subagent`` (Agent 2 as Agent 1's tool), so it
    gets ``tools.subagent_timeout_s`` instead of the plain tool timeout: the nested run makes model calls."""
    tool.metadata = {**(tool.metadata or {}), SUBAGENT_METADATA: True}
    return tool


def _tool_timeout(tool: BaseTool, settings: AgentsSettings) -> float:
    if (tool.metadata or {}).get(SUBAGENT_METADATA):
        return settings.tools.subagent_timeout_s
    return settings.tools.timeout_s


@dataclass(frozen=True)
class CallLog:
    """One line per model call in a run (C2 turns this into a JSON log line). ``call`` counts from 1 within the run;
    ``phase`` is ``tools`` for a call offered the agent's tools in ``json_schema``'s tool phase, else ``answer``. A
    call that failed on both models has its ``error`` and no tokens."""

    agent: str
    prompt_version: int | None
    model: str
    request_id: str
    parent: str | None
    call: int
    phase: Literal["tools", "answer"]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    estimated: bool  # no token counts came back: priced at an upper bound (RunUsage.add)
    tool_calls: int  # the tools the reply asked for
    error: str | None


@dataclass(frozen=True)
class RunLog:
    """One line per agent run, with its totals (C2 turns this into a JSON log line)."""

    agent: str
    prompt_version: int | None
    model: str
    request_id: str
    parent: str | None
    outcome: Literal["answered", "cache_hit", "fallback", "capped", "error"]
    cache_hit: bool
    fallback: bool
    requests: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    validation_failures: tuple[str, ...]
    error: str | None


class RunHooks:
    """The log and trace hooks; all do nothing here (C1 and C2 subclass this).

    ``span`` opens one span around a run (``agent.<name>``), a model call (``model.call``) or a tool call
    (``tool.<name>``). It may yield an object with ``set_attribute(key, value)`` (an OpenTelemetry span has one):
    the runner adds what it learns once the span is open (the prompt version, the model that answered, the
    outcome). Yielding None is fine; the runner then drops those."""

    def log(self, line: RunLog) -> None:
        return None

    def call(self, line: CallLog) -> None:
        return None

    @contextmanager
    def span(self, name: str, attributes: dict[str, Any]) -> Iterator[Any]:
        yield None

    def shutdown(self) -> None:
        """Send what is still queued and stop (the API's lifespan calls it when an instance shuts down)."""
        return None


_hook_warned: set[str] = set()


def _hook_failed(name: str) -> None:
    if name not in _hook_warned:
        _hook_warned.add(name)
        log.warning("the %s hook failed; the run goes on without it", name, exc_info=True)


def _safe_hook(name: str, hook: Callable[[Any], None], line: Any) -> None:
    """Call a log hook; if it raises, warn once per hook and carry on, so logging never costs the user an answer."""
    try:
        hook(line)
    except Exception:
        _hook_failed(name)


class _GuardedSpan:
    """What the span hook yielded, with ``set_attribute`` guarded like the hooks: a failure warns and is dropped."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def set_attribute(self, key: str, value: Any) -> None:
        if self._inner is None:
            return
        try:
            self._inner.set_attribute(key, value)
        except Exception:
            _hook_failed("span")


@contextmanager
def _safe_span(hooks: RunHooks, name: str, attributes: dict[str, Any]) -> Iterator[_GuardedSpan]:
    """``hooks.span`` guarded like ``_safe_hook``: a span hook that raises when it opens, when it closes or when an
    attribute is set warns once and the run goes on without it, so tracing never costs the user an answer. An
    error from the run itself always comes out unchanged, whatever the hook does with it."""
    manager: Any = None
    handle: Any = None
    try:
        manager = hooks.span(name, attributes)
        handle = manager.__enter__()
    except Exception:
        manager = None
        _hook_failed("span")
    try:
        yield _GuardedSpan(handle)
    except BaseException as exc:
        if manager is not None:
            try:
                manager.__exit__(
                    type(exc), exc, exc.__traceback__
                )  # its return value can't swallow exc
            except Exception as hook_exc:
                if hook_exc is not exc:
                    _hook_failed("span")
        raise
    else:
        if manager is not None:
            try:
                manager.__exit__(None, None, None)
            except Exception:
                _hook_failed("span")


def _utc_today() -> date:
    return datetime.now(UTC).date()


@dataclass
class Runtime:
    """What every run shares: settings, the models, the cache, the daily counter and the hooks."""

    settings: AgentsSettings
    model: ModelPair
    cache: AnswerCache
    counter: DailyCounter
    hooks: RunHooks = field(default_factory=RunHooks)
    prompts_dir: Path | None = None
    today: Callable[[], date] = _utc_today
    clock: Callable[[], float] = time.perf_counter
    language: LanguageRules = field(default_factory=load_language_rules)  # B5, B6, B8
    # B4: loaded by name at construction, so a missing or broken file stops the runtime (never "no checks")
    numbers: NumberRules = field(default_factory=lambda: guardrails.load_number_rules())
    _prompts: dict[str, Prompt] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        # a misspelled agent in a rule's agents: list would quietly switch the rule off for that agent
        unknown = sorted(self.language.agents_named() - set(self.settings.agents))
        if unknown:
            raise ConfigError(
                f"configs/agents_language.yaml names agents that configs/agents_runtime.yaml doesn't: {unknown}"
            )

    def prompt(self, agent: str) -> Prompt:
        if agent not in self._prompts:
            self._prompts[agent] = load_prompt(agent, self.prompts_dir)
        return self._prompts[agent]


@dataclass
class RunUsage:
    """One run's model calls, tokens, tool calls and estimated cost, priced per reply by the model that wrote it."""

    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: int = 0
    cost_usd: float = 0.0
    answered_by: list[str] = field(default_factory=list)  # the configured id of each reply's model
    estimated: int = 0  # replies that came with no token counts, priced at an upper bound

    def add(
        self,
        answer: ModelAnswer,
        settings: AgentsSettings,
        *,
        sent: Sequence[BaseMessage] = (),
        max_tokens: int | None = None,
    ) -> CallUsage:
        """Counts one reply, and returns what it alone used. A reply with no token counts (no ``usage_metadata``, or a count missing from it) is
        priced at an upper bound, never at $0, so it can't slip past the spend stop: the output at the call's
        ``max_tokens`` and the input at ``_input_upper_bound(sent)``."""
        meta: dict[str, Any] = dict(answer.message.usage_metadata or {})
        tokens_in, tokens_out = meta.get("input_tokens"), meta.get("output_tokens")
        tokens_in_missing, tokens_out_missing = tokens_in is None, tokens_out is None
        if tokens_in is None or tokens_out is None:
            self.estimated += 1
            if tokens_in is None:
                tokens_in = _input_upper_bound(sent, settings)
            if tokens_out is None:
                tokens_out = (
                    max_tokens if max_tokens is not None else settings.limits.output_tokens_limit
                )
            log.warning(
                "%s sent no token counts; priced at an upper bound of %d input and %d output tokens",
                answer.configured_id,
                tokens_in,
                tokens_out,
            )
        tokens_in, tokens_out = int(tokens_in), int(tokens_out)
        self.requests += 1
        self.input_tokens += tokens_in
        self.output_tokens += tokens_out
        cost = settings.cost_usd(answer.configured_id, tokens_in, tokens_out)
        self.cost_usd += cost
        self.answered_by.append(answer.configured_id)
        return CallUsage(
            tokens_in, tokens_out, cost, estimated=tokens_in_missing or tokens_out_missing
        )


@dataclass(frozen=True)
class CallUsage:
    """What one model reply used (``RunUsage.add``)."""

    input_tokens: int
    output_tokens: int
    cost_usd: float
    estimated: bool


CHARS_PER_TOKEN_BOUND = 2
"""For an upper bound on a request's input tokens: English is about 4 characters a token, so 2 overcounts."""
REQUEST_OVERHEAD_TOKENS = 2000
"""Added to that bound for what isn't in the messages: the tool and answer schemas and the chat format."""


def _input_upper_bound(sent: Sequence[BaseMessage], settings: AgentsSettings) -> int:
    """A generous estimate of a request's input tokens from the messages sent, at most the run's input limit."""
    chars = 0
    for m in sent:
        chars += len(str(m.content))
        if calls := getattr(m, "tool_calls", None):  # an assistant turn's tool calls are sent too
            chars += len(_data_json(calls))
    estimate = math.ceil(chars / CHARS_PER_TOKEN_BOUND) + REQUEST_OVERHEAD_TOKENS
    return min(estimate, settings.limits.input_tokens_limit)


@dataclass
class RunDeps:
    """One run's state, passed to ``gather``, the validators, the fallback template and every tool (as its
    injected ``deps`` argument): the tools reach their data through ``tools``."""

    runtime: Runtime
    agent: str
    data: DataVersion
    request_id: str
    tools: Any = None
    parent: str | None = None  # the agent whose tool started this run (a nested run)
    ledger: EvidenceLedger = field(default_factory=EvidenceLedger)
    validation_failures: list[str] = field(default_factory=list)
    subagent_calls: int = 0
    # why this run's answer can't be cached, when a nested run's answer can't be (it fell back, the fallback model
    # wrote it, or the cap refused it): the parent's answer rests on it
    not_cacheable: str | None = None

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        # a tool's injected deps argument is checked as "is a RunDeps" and passed as is: Pydantic would otherwise
        # rebuild the dataclass field by field (a copy, so the ledger would miss what the tool records)
        return core_schema.is_instance_schema(cls)

    def use(self, value: T) -> T:
        """Record ``value`` (a fallback template's tool data) in the run's ledger and return it, so the checks on the
        template's answer find every record it cites: ``reasons = deps.use(await deps.tools.get_reasons(ccn))``."""
        self.ledger.record(value)
        return value

    async def run_subagent(
        self, definition: AgentDefinition[Any, OutT], raw_input: Any, *, tools: Any = None
    ) -> OutT:
        """Run another agent from a tool (Agent 2 from Agent 1). It counts as a run of its own (the daily cap) and
        at most ``limits.max_subagent_calls`` are allowed per run (D4). Its answer's evidence IDs join this run's
        ledger when the tool returns it."""
        k = self.runtime.settings.limits.max_subagent_calls
        if self.subagent_calls >= k:
            raise ModelRetry(
                f"{definition.name} can be called at most {k} times in one run; answer with the evidence you have."
            )
        self.subagent_calls += 1
        try:
            outcome = await run_agent(
                self.runtime,
                definition,
                raw_input,
                data=self.data,
                request_id=self.request_id,
                tools=tools,
                parent=self.agent,
            )
        except AgentInputError as exc:
            # the model wrote the nested input, not the user: tell the model, don't fail this run with a 400
            raise ModelRetry(f"{definition.name} refused that input: {exc}") from exc
        except (DailyCapReached, CounterUnavailable) as exc:
            # the nested run couldn't be counted: the model answers without it, and the answer isn't cached
            self.not_cacheable = f"{definition.name} couldn't be run (the daily cap was reached, or the counter couldn't count it)"
            raise ModelRetry(
                f"{definition.name} is unavailable ({exc}); answer with the evidence you have."
            ) from exc
        if not outcome.cacheable:
            self.not_cacheable = (
                f"{definition.name}'s answer wasn't cacheable (fallback={outcome.fallback})"
            )
        return outcome.output


@dataclass(frozen=True)
class RunOutcome(Generic[OutT]):
    output: OutT
    cache_key: str
    cache_hit: bool
    fallback: bool
    cost_usd: float
    input_tokens: int
    output_tokens: int
    validation_failures: tuple[str, ...]
    cacheable: bool = True
    """False when the answer wasn't stored: a fallback, the fallback model wrote it, or a nested run's wasn't.
    A run that uses this answer (Agent 1 using Agent 2's) mustn't be cached either."""


def answer_key_parts(runtime: Runtime, agent: str) -> dict[str, Any]:
    """What another agent's cached answers rest on beyond their input and data: its prompt version and the rules its
    answers were checked against. For an agent that reads them (Agent 4 reads Agent 1's briefs, ``cache_extra``)."""
    return {
        "prompt_version": runtime.prompt(agent).version,
        "guardrails_sha": rules_digest(runtime.language, agent, runtime.numbers),
    }


def build_cache_key(
    runtime: Runtime, definition: AgentDefinition[Any, Any], inp: BaseModel, data: DataVersion
) -> CacheKey:
    if definition.uses_corpus and not data.corpus_version:
        raise ValueError(f"{definition.name} reads the corpus, so its data needs a corpus_version")
    dumped = inp.model_dump(mode="json")
    question_type = dumped.get("question_type")
    return CacheKey(
        agent=definition.name,
        prompt_version=runtime.prompt(definition.name).version,
        model=runtime.settings.model.primary,
        question_type=str(question_type) if question_type is not None else None,
        input=dumped,
        evidence_manifest_sha=data.evidence_manifest_sha,
        corpus_version=data.corpus_version if definition.uses_corpus else None,
        guardrails_sha=rules_digest(runtime.language, definition.name, runtime.numbers),
        query_expansion_sha=expansion_digest() if definition.uses_corpus else None,
        extra=dict(definition.cache_extra(runtime)) if definition.cache_extra else None,
    )


def validate_input(runtime: Runtime, definition: AgentDefinition[InT, Any], raw_input: Any) -> InT:
    """``raw_input`` checked against the agent's input model with B1's limits (``AgentInputError``, a 400): the
    first step of ``run_agent``."""
    try:
        # B1: the input limits reach the shared field types (agents/guardrails.py) as the context
        return definition.input_type.model_validate(
            raw_input.model_dump() if isinstance(raw_input, BaseModel) else raw_input,
            context=runtime.settings.inputs,
        )
    except ValidationError as exc:
        raise AgentInputError(f"invalid input for {definition.name}: {exc}") from exc


def request_cache_key(
    runtime: Runtime, definition: AgentDefinition[Any, Any], raw_input: Any, data: DataVersion
) -> str:
    """The cache object name ``run_agent`` would read and write for this request (D1), without running it: the
    same input check and the same ``build_cache_key``. L11's pre-build and H2's ``get_facility_brief`` find a
    user request's entry through it."""
    return build_cache_key(
        runtime, definition, validate_input(runtime, definition, raw_input), data
    ).digest()


# ----------------------------------------------------------------------------- the conversation


def _data_json(value: Any) -> str:
    """A tool result or gathered evidence as JSON for the model (Pydantic models, lists and dicts of them)."""
    return to_json(value, fallback=str).decode()


def _output_schema(output_type: type[BaseModel]) -> dict[str, Any]:
    """The output model's JSON schema as the model sees it (fields marked ``SkipJsonSchema`` left out), with every
    field required and no ``pattern``. Vertex constrains gpt-oss's answer to this schema, and the model takes the
    shortest path it allows: live (llm-eval run 47013475607) Agent 1 left out every optional field (its sections).
    Constrained decoding also matches a ``pattern`` against the whole string, so ``^score:`` allowed only
    "score:" itself: don't add patterns back. A field that may be empty stays nullable or an empty list; the output
    model still checks each pattern after parsing, and validator 1 every cited ID."""
    strict: dict[str, Any] = _strict(convert_to_openai_tool(output_type)["function"]["parameters"])
    return strict


DATA_KEYWORDS = ("default", "const", "enum", "examples")
"""Schema keywords whose values are data, not schemas: ``_strict`` leaves them as they are."""


def _strict(schema: Any) -> Any:
    if isinstance(schema, list):
        return [_strict(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "pattern":
            continue
        if key in ("properties", "$defs"):  # names, not keywords
            out[key] = {name: _strict(s) for name, s in value.items()}
        elif key in DATA_KEYWORDS:
            out[key] = value
        else:
            out[key] = _strict(value)
    if "properties" in out:
        out["required"] = list(out["properties"])
    return out


def _field_names(schema: Any) -> set[str]:
    if isinstance(schema, dict):
        return set(schema.get("properties", {}))
    return set(getattr(schema, "model_fields", {}))


def _takes_deps(tool: BaseTool) -> bool:
    """True when the tool has the injected ``deps`` argument (in its input, hidden from the model)."""
    return DEPS_ARG in _field_names(tool.get_input_schema()) and DEPS_ARG not in _field_names(
        tool.tool_call_schema
    )


@dataclass(frozen=True)
class Binders:
    """How each model call is set up. ``answer`` asks for the final answer; ``tools`` is json_schema's tool phase
    (tools, no answer format), None when there is no such phase."""

    answer: Bind
    tools: Bind | None = None


def _binder(definition: AgentDefinition[Any, Any], settings: AgentsSettings) -> Binders:
    """Adds the tools, the answer format and the sampling settings to a chat model."""
    cfg = settings.agent(definition.name)
    sampling = {"max_tokens": cfg.max_tokens, "temperature": cfg.temperature}
    schema = _output_schema(definition.output_type)
    tool_specs = [convert_to_openai_tool(t) for t in definition.tools]
    if settings.model.structured_output_method == "function_calling":
        answer_tool = {
            "type": "function",
            "function": {
                "name": ANSWER_TOOL,
                "description": ANSWER_TOOL_DESCRIPTION,
                "parameters": schema,
            },
        }

        def bind_function_calling(model: BaseChatModel) -> Runnable[Any, BaseMessage]:
            # "auto", not "required": Vertex refuses forced tool calls for gpt-oss, so a text reply is possible
            # and the loop sends it back
            return model.bind_tools([*tool_specs, answer_tool], tool_choice="auto").bind(**sampling)

        return Binders(answer=bind_function_calling)

    response_format = {
        "type": "json_schema",
        "json_schema": {"name": definition.output_type.__name__, "schema": schema},
    }

    def bind_answer_format(model: BaseChatModel) -> Runnable[Any, BaseMessage]:
        # no tools here, and the format sent as a plain request field (extra_body): passing response_format to
        # LangChain switches it to the OpenAI client's parse(), which refuses tools that aren't strict
        return model.bind(
            extra_body={"response_format": response_format},
            **{**sampling, "max_tokens": cfg.answer_cap},
        )

    def bind_tool_phase(model: BaseChatModel) -> Runnable[Any, BaseMessage]:
        return model.bind_tools(tool_specs, tool_choice="auto").bind(**sampling)

    return Binders(answer=bind_answer_format, tools=bind_tool_phase if tool_specs else None)


def _check_limits(usage: RunUsage, settings: AgentsSettings) -> None:
    limits = settings.limits
    if usage.input_tokens > limits.input_tokens_limit:
        raise UsageLimitExceeded(
            f"input tokens {usage.input_tokens} exceed the limit of {limits.input_tokens_limit}"
        )
    if usage.output_tokens > limits.output_tokens_limit:
        raise UsageLimitExceeded(
            f"output tokens {usage.output_tokens} exceed the limit of {limits.output_tokens_limit}"
        )


async def _run_tool(
    call: ToolCall, tools: dict[str, BaseTool], deps: RunDeps, usage: RunUsage
) -> ToolMessage:
    """Runs one tool call and records its result in the ledger. A ``ModelRetry`` or invalid arguments become the
    tool's answer to the model; a timeout ends the run in the fallback."""
    settings = deps.runtime.settings
    name, call_id = call["name"], call["id"] or ""
    tool = tools.get(name)
    if tool is None:
        content = f"There is no tool named {name!r}. The tools are: {sorted(tools)}."
        return ToolMessage(content=content, tool_call_id=call_id, name=name, status="error")
    if usage.tool_calls >= settings.limits.tool_calls_limit:
        raise UsageLimitExceeded(f"more than {settings.limits.tool_calls_limit} tool calls")
    usage.tool_calls += 1
    args = dict(call["args"])
    if _takes_deps(tool):
        args[DEPS_ARG] = deps
    # C1: one span per tool call, under the run's span (a nested run's span goes under this one). Only the tool's
    # name and the run's ids: never its arguments or its result. A name the model made up gets no span
    attrs = {"tool": name, "agent": deps.agent, "request_id": deps.request_id}
    with _safe_span(deps.runtime.hooks, f"tool.{name}", attrs) as span:
        try:
            result = await asyncio.wait_for(
                tool.ainvoke(args), timeout=_tool_timeout(tool, settings)
            )
        except (ModelRetry, ToolInputError) as exc:
            # a bad argument from the model (ToolInputError: e.g. a malformed CCN) is the model's to fix
            span.set_attribute("outcome", "retry")
            return ToolMessage(content=str(exc), tool_call_id=call_id, name=name, status="error")
        except ValidationError as exc:
            span.set_attribute("outcome", "invalid_arguments")
            content = f"Invalid arguments for {name}: {exc}"
            return ToolMessage(content=content, tool_call_id=call_id, name=name, status="error")
        span.set_attribute("outcome", "ok")
    deps.ledger.record(result)
    return ToolMessage(content=data_block(name, result), tool_call_id=call_id, name=name)


def _parses(output_type: type[BaseModel], text: str) -> bool:
    """True when ``text`` is JSON that fits the output model (its validators aside)."""
    try:
        output_type.model_validate_json(text)
    except ValidationError:
        return False
    return True


_HARMONY_CALL = re.compile(
    # either channel (the same gpt-oss leak has been seen on analysis), with or without <|constrain|> before json
    r"(?:<\|start\|>assistant)?(?:<\|channel\|>(?:commentary|analysis))?\s*to=functions\.(?P<name>[\w-]+)\s*"
    r"(?:(?:<\|constrain\|>)?\s*json\s*)?<\|message\|>(?P<args>.*)<\|call\|>",
    re.DOTALL,
)


def leaked_tool_call(text: str, offered: Collection[str]) -> tuple[str, dict[str, Any]] | None:
    """``(name, args)`` when the whole of ``text`` is gpt-oss's harmony tool call for an offered tool with JSON object
    arguments, which Vertex sometimes returns as text with no parsed call (#210); otherwise None."""
    m = _HARMONY_CALL.fullmatch(text.strip())
    if m is None or m["name"] not in offered:
        return None
    try:
        args = json.loads(m["args"])
    except json.JSONDecodeError:
        return None
    return (m["name"], args) if isinstance(args, dict) else None


def copy_from_records(value: Any, ledger: EvidenceLedger, path: str = "") -> tuple[Any, list[str]]:
    """``value`` with every field marked ``FROM_RECORD`` copied from the record its item cites by ``evidence_id``
    (a ``Driver``'s label from its ``Reason``), and a problem for each item that cites a record without that field.
    An ID no tool returned is left to validator 1."""
    problems: list[str] = []
    if isinstance(value, BaseModel):
        update: dict[str, Any] = {}
        for name, f in type(value).model_fields.items():
            here = f"{path}.{name}" if path else name
            if FROM_RECORD in field_roles(f):
                evidence_id = getattr(value, "evidence_id", None)
                record = ledger.record_of(evidence_id) if isinstance(evidence_id, str) else None
                copied = getattr(record, name, None)
                if isinstance(copied, str):
                    update[name] = copied
                elif isinstance(evidence_id, str) and evidence_id in ledger:
                    problems.append(
                        f"{path or 'the answer'} cites {evidence_id}, which has no {name} to copy: cite the "
                        "record it comes from (a driver cites a reason record)."
                    )
                continue
            new, found = copy_from_records(getattr(value, name), ledger, here)
            problems += found
            if new is not getattr(value, name):
                update[name] = new
        return (value.model_copy(update=update) if update else value), problems
    if isinstance(value, list | tuple):
        items = []
        for i, item in enumerate(value):
            new, found = copy_from_records(item, ledger, f"{path}[{i}]")
            items.append(new)
            problems += found
        if any(a is not b for a, b in zip(items, value, strict=True)):
            return type(value)(items), problems
        return value, problems
    if isinstance(value, dict):
        out = {}
        for k, item in value.items():
            new, found = copy_from_records(item, ledger, f"{path}.{k}" if path else str(k))
            out[k] = new
            problems += found
        if any(out[k] is not value[k] for k in value):
            return out, problems
    return value, problems


CHECK_ATTR = "check"
"""The attribute naming an agent validator's check in ``validation_failures`` (``structure`` sets "B7")."""


def answer_problems(
    definition: AgentDefinition[Any, OutT], output: OutT, deps: RunDeps
) -> list[str]:
    """Every check on a stamped answer, each problem prefixed with its check (``B3:``, ``B5:``, ``B8:``, an agent
    validator's ``check`` or ``agent:``), so the run line shows which check sends answers back or to the fallback.
    Run on the model's answers and on the fallback template's."""
    language = deps.runtime.language
    checks: list[tuple[str, Callable[[], list[str] | None]]] = [
        ("B3", lambda: check_evidence_ids(output, deps.ledger)),
        ("B3", lambda: check_evidence_months(output, deps.ledger, deps.data.v)),
        ("B4", lambda: number_problems(output, deps.ledger, deps.runtime.numbers)),
        ("B5", lambda: direction_problems(output, deps.ledger, language.directions)),
        ("B6", lambda: quote_problems(output, deps.ledger, language.quotes)),
        ("B8", lambda: check_language(output, language, definition.name)),
        *(
            (getattr(v, CHECK_ATTR, "agent"), partial(v, output, deps))
            for v in definition.validators
        ),
    ]
    problems: list[str] = []
    for code, run_check in checks:
        try:
            found = run_check() or []
        except ModelRetry as exc:
            found = [str(exc)]
        problems += [f"{code}: {p}" for p in found]
    return problems


async def run_fallback(definition: AgentDefinition[InT, OutT], inp: InT, deps: RunDeps) -> OutT:
    """B9: the template's answer, stamped (``fallback=True``) and copied from records like a model answer, then put
    through every check. ``FallbackInvalid`` when any fails: logged at ERROR with the problems, never retried."""
    output = stamp(
        await definition.fallback(inp, deps),
        definition.data_as_of(deps.data, deps.tools),
        fallback=True,
        echo=inp,
    )
    output, copied = copy_from_records(output, deps.ledger)
    if definition.complete is not None:
        output = definition.complete(output, deps)
    problems = [f"B3: {p}" for p in copied] + answer_problems(definition, output, deps)
    if problems:
        log.error(
            "request %s: %s's fallback template failed its checks: %s",
            deps.request_id,
            definition.name,
            problems,
        )
        raise FallbackInvalid(definition.name, problems)
    return output


def _validate(
    definition: AgentDefinition[InT, OutT], candidate: Any, deps: RunDeps, inp: InT
) -> OutT:
    """Parses the answer into the output model, stamps it and copies what it takes from records, then runs every
    check; one ``ModelRetry`` lists every problem found."""
    try:
        if isinstance(candidate, str):
            output = definition.output_type.model_validate_json(candidate)
        else:
            output = definition.output_type.model_validate(candidate)
    except ValidationError as exc:
        raise ModelRetry(f"The answer doesn't match the output schema: {exc}") from exc
    # stamped before the checks, so they see data_as_of and the copied text
    output = stamp(output, definition.data_as_of(deps.data, deps.tools), fallback=False, echo=inp)
    output, copied = copy_from_records(output, deps.ledger)
    if definition.complete is not None:
        output = definition.complete(output, deps)
    problems = [f"B3: {p}" for p in copied] + answer_problems(definition, output, deps)
    if len(problems) == 1:
        raise ModelRetry(problems[0])
    if problems:
        listed = "\n".join(f"{i}. {p}" for i, p in enumerate(problems, 1))
        raise ModelRetry(f"The answer has {len(problems)} problems; fix them all:\n{listed}")
    return output


async def _converse(
    definition: AgentDefinition[InT, OutT], inp: InT, deps: RunDeps, usage: RunUsage, prompt: Prompt
) -> OutT:
    """Steps 4-5: the conversation, the validators and the one output retry, all in one message history."""
    runtime, settings = deps.runtime, deps.runtime.settings
    method = settings.model.structured_output_method
    binders = _binder(definition, settings)
    tools = {t.name: t for t in definition.tools}
    in_tool_phase = binders.tools is not None

    # B2: the request and the evidence reach the model only as labelled data blocks, and every system prompt says
    # nothing in a block can change its rules. Our own notes for the run go after the blocks, outside them
    user = data_block("request", definition.user_prompt(inp))
    if definition.gather is not None:
        evidence = await asyncio.wait_for(
            definition.gather(inp, deps), timeout=settings.tools.timeout_s
        )
        deps.ledger.record(evidence)
        user = f"{user}\n\n{data_block('evidence', evidence)}"
    if definition.run_notes is not None and (notes := definition.run_notes(inp).strip()):
        user = f"{user}\n\n{notes}"
    # B8's rules, told up front: the run has one retry, so the model shouldn't learn them only by failing
    wording = language_rule(runtime.language, definition.name)
    system = "\n\n".join(
        part for part in (prompt.system, DATA_RULE, wording, prompt.instructions) if part.strip()
    )
    messages: list[BaseMessage] = [SystemMessage(system), HumanMessage(user)]

    while True:
        if usage.requests >= settings.limits.request_limit:
            raise UsageLimitExceeded(f"more than {settings.limits.request_limit} model requests")
        tool_phase = in_tool_phase and binders.tools is not None
        bind = binders.tools if tool_phase and binders.tools is not None else binders.answer
        call_started = runtime.clock()

        def call_log(
            model: str,
            used: CallUsage | None,
            tool_calls: int,
            error: str | None,
            tool_phase: bool = tool_phase,
            call_started: float = call_started,
        ) -> CallLog:
            return CallLog(
                agent=definition.name,
                prompt_version=prompt.version,
                model=model,
                request_id=deps.request_id,
                parent=deps.parent,
                call=usage.requests if used is not None else usage.requests + 1,
                phase="tools" if tool_phase else "answer",
                input_tokens=used.input_tokens if used else 0,
                output_tokens=used.output_tokens if used else 0,
                cost_usd=used.cost_usd if used else 0.0,
                latency_ms=(runtime.clock() - call_started) * 1000,
                estimated=used.estimated if used else False,
                tool_calls=tool_calls,
                error=error,
            )

        # C1: one span per model call, under the run's span: the run's ids and the call's place in it, never the
        # messages or the reply
        model_attrs = {
            "agent": definition.name,
            "prompt_version": prompt.version,
            "request_id": deps.request_id,
            "call": usage.requests + 1,
            "phase": "tools" if tool_phase else "answer",
        }
        with _safe_span(runtime.hooks, "model.call", model_attrs) as span:
            try:
                answer = await runtime.model.ainvoke(messages, bind)
            except ModelCallFailed as exc:
                _safe_hook(
                    "call",
                    runtime.hooks.call,
                    call_log(settings.model.primary, None, 0, f"{type(exc).__name__}: {exc}"),
                )
                raise
            span.set_attribute("model", answer.configured_id)
            span.set_attribute("tool_calls", len(answer.message.tool_calls))
        cfg = settings.agent(definition.name)
        # json_schema's answer call (the format call, with no tools) has its own cap (#203)
        cap = cfg.answer_cap if method == "json_schema" and not tool_phase else cfg.max_tokens
        used = usage.add(answer, settings, sent=messages, max_tokens=cap)
        _safe_hook(
            "call",
            runtime.hooks.call,
            call_log(answer.configured_id, used, len(answer.message.tool_calls), None),
        )
        _check_limits(usage, settings)
        reply = answer.message
        if tool_phase and not reply.tool_calls and (leak := leaked_tool_call(reply.text, tools)):
            name, args = leak
            log.warning(
                "request %s: %s's call to %s came back as harmony text; running it",
                deps.request_id,
                definition.name,
                name,
            )
            # the call goes back to the model as a parsed one, so the tool result follows a real tool call
            call_id = f"harmony_{usage.requests}"
            reply = AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])
        messages.append(reply)

        calls = reply.tool_calls
        final = next((c for c in calls if c["name"] == ANSWER_TOOL), None)
        if final is None and calls:
            for call in calls:
                messages.append(await _run_tool(call, tools, deps, usage))
            continue

        if in_tool_phase and not _parses(definition.output_type, reply.text):
            # json_schema: the tool phase is over; ask for the answer in the format, with no tools
            in_tool_phase = False
            messages.append(HumanMessage(ANSWER_NOW))
            continue

        try:
            if final is not None:
                candidate: Any = final["args"]
            elif method == "json_schema":
                candidate = reply.text
            else:
                raise ModelRetry(f"Answer by calling the {ANSWER_TOOL} tool.")
            return _validate(definition, candidate, deps, inp)
        except ModelRetry as exc:
            problem = str(exc)
        deps.validation_failures.append(problem)
        if len(deps.validation_failures) > OUTPUT_RETRIES:
            raise OutputRejected(problem)
        feedback = f"{problem}\nFix this and answer again."
        if final is None:
            messages.append(HumanMessage(feedback))
            in_tool_phase = binders.tools is not None  # it may need a tool for what it was missing
            continue
        # every tool call in the reply needs an answer before the model speaks again; the others were not run
        for call in calls:
            text = feedback if call is final else "Not run: it came with an answer."
            messages.append(
                ToolMessage(content=text, tool_call_id=call["id"] or "", name=call["name"])
            )


# ----------------------------------------------------------------------------- run_agent


async def _bounded(conversation: Awaitable[T], timeout_s: float) -> T:
    """The conversation, cut off after ``tools.run_timeout_s``: a ``TimeoutError``, so the run ends in its fallback
    (``FALLBACK_ON``) within Cloud Run's request timeout, rather than in Cloud Run's 504."""
    bound = asyncio.timeout(timeout_s)
    try:
        async with bound:
            return await conversation
    except TimeoutError:
        if bound.expired():  # not a tool's own timeout inside the conversation
            raise TimeoutError(
                f"the run took longer than tools.run_timeout_s ({timeout_s:g} s)"
            ) from None
        raise


def _parse_cached(output_type: type[OutT], cached: dict[str, Any] | None) -> OutT | None:
    """A cache entry as the output type, or None (a miss) when there is none or it no longer fits the type (the
    output model changed without a prompt version bump); the fresh answer then overwrites it."""
    if cached is None:
        return None
    try:
        return output_type.model_validate(cached)
    except ValidationError:
        return None


def stamp(output: OutT, data_as_of: str, *, fallback: bool, echo: BaseModel | None = None) -> OutT:
    """Sets what the model never writes (A5), over anything the model put there. On an ``AgentOutput``:
    ``data_as_of``, the output type's own caveat (its ``caveat`` default: ``CAVEAT`` unless the agent sets its own)
    and the fallback flag. On any other output with a ``fallback`` field: that flag. On any output, given the
    validated input ``echo``: each field marked ``ECHOES_INPUT``, copied from the input field of the same name."""
    fields = type(output).model_fields
    update: dict[str, Any] = {}
    if isinstance(output, AgentOutput):
        update = {
            "data_as_of": data_as_of,
            "caveat": fields["caveat"].default,
            "fallback": fallback,
        }
    elif "fallback" in fields:
        update = {"fallback": fallback}
    if echo is not None:
        for name, f in fields.items():
            if ECHOES_INPUT in field_roles(f):
                update[name] = getattr(echo, name)
    return output.model_copy(update=update) if update else output


async def run_agent(
    runtime: Runtime,
    definition: AgentDefinition[InT, OutT],
    raw_input: Any,
    *,
    data: DataVersion,
    request_id: str,
    tools: Any = None,
    parent: str | None = None,
) -> RunOutcome[OutT]:
    """Answer ``raw_input`` with ``definition``'s agent; see the module docstring for the steps."""
    s = runtime.settings
    started = runtime.clock()
    prompt_version: int | None = None
    usage = RunUsage()
    failures: list[str] = []

    def emit(
        outcome: Literal["answered", "cache_hit", "fallback", "capped", "error"],
        *,
        error: str | None = None,
    ) -> None:
        model = usage.answered_by[-1] if usage.answered_by else s.model.primary
        run_span.set_attribute("outcome", outcome)
        run_span.set_attribute("model", model)
        if prompt_version is not None:
            run_span.set_attribute("prompt_version", prompt_version)
        _safe_hook(
            "log",
            runtime.hooks.log,
            RunLog(
                agent=definition.name,
                prompt_version=prompt_version,
                model=model,
                request_id=request_id,
                parent=parent,
                outcome=outcome,
                cache_hit=outcome == "cache_hit",
                fallback=outcome == "fallback",
                requests=usage.requests,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cost_usd=usage.cost_usd,
                latency_ms=(runtime.clock() - started) * 1000,
                validation_failures=tuple(failures),
                error=error,
            ),
        )

    span_attrs = {"agent": definition.name, "request_id": request_id, "parent": parent or ""}
    with _safe_span(runtime.hooks, f"agent.{definition.name}", span_attrs) as run_span:
        # 1. input checks
        inp = validate_input(runtime, definition, raw_input)
        prompt = runtime.prompt(definition.name)
        prompt_version = prompt.version

        # 2. cache lookup: free, so it comes before the cap
        key = build_cache_key(runtime, definition, inp, data)
        digest = key.digest()
        hit = _parse_cached(definition.output_type, await runtime.cache.get(digest))
        if hit is not None:
            emit("cache_hit")
            return RunOutcome(
                output=stamp(hit, definition.data_as_of(data, tools), fallback=False, echo=inp),
                cache_key=digest,
                cache_hit=True,
                fallback=False,
                cost_usd=0.0,
                input_tokens=0,
                output_tokens=0,
                validation_failures=(),
            )

        # 3. daily cap
        day = runtime.today()
        try:
            await runtime.counter.reserve_run(day)
        except DailyCapReached as exc:
            emit("capped", error=str(exc))
            raise
        except CounterUnavailable as exc:
            # a run that can't be counted isn't made (the API's 503)
            emit("error", error=f"CounterUnavailable: {exc}")
            raise

        # 4-5. the conversation, with its validators and one output retry inside it
        deps = RunDeps(
            runtime=runtime,
            agent=definition.name,
            data=data,
            request_id=request_id,
            tools=tools,
            parent=parent,
            validation_failures=failures,
        )
        error: str | None = None
        outcome: Literal["answered", "fallback", "error"] = "error"
        fallback = False
        stored = False
        try:
            try:
                output = await _bounded(
                    _converse(definition, inp, deps, usage, prompt), s.tools.run_timeout_s
                )
            except EvidenceInconsistent:
                # our data's fault (B5), with no answer: the run is given back, as for FallbackInvalid
                await runtime.counter.release_run(day)
                raise
            except FALLBACK_ON as exc:
                # 6. fallback (B9): the template answers from the tool data alone, checked like a model answer
                error = f"{type(exc).__name__}: {exc}"
                fallback = True
                try:
                    output = await run_fallback(definition, inp, deps)
                except (FallbackInvalid, EvidenceInconsistent):
                    # no answer at all: give the run back, as for a fallback; the cost stays
                    await runtime.counter.release_run(day)
                    raise
            if fallback:
                await runtime.counter.release_run(day)
            elif (
                usage.answered_by
                and all(m == s.model.primary for m in usage.answered_by)
                and deps.not_cacheable is None
            ):
                # 7. only a validated answer is stored, and only one the primary model wrote: the cache key names
                # the primary, so an answer from the fallback model is served this once and never cached. Nor is
                # one built on a nested answer that wasn't cacheable (deps.not_cacheable)
                await runtime.cache.put(digest, output.model_dump(mode="json"))
                stored = True
            outcome = "fallback" if fallback else "answered"
        except BaseException as exc:
            # our bug, a data error, a failing fallback template or a cancelled request: no answer, but the cost and
            # the log line below still count (BaseException, so a cancellation is counted too)
            what = f"{type(exc).__name__}: {exc}"
            error = f"{error}; then {what}" if error else what
            raise
        finally:
            if usage.cost_usd:
                # shielded, so a cancellation can't stop the spend from being counted
                await asyncio.shield(runtime.counter.add_cost(day, usage.cost_usd))
            emit(outcome, error=error)
        return RunOutcome(
            output=output,
            cache_key=digest,
            cache_hit=False,
            fallback=fallback,
            cost_usd=usage.cost_usd,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            validation_failures=tuple(failures),
            cacheable=stored,
        )
