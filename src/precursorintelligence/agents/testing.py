"""A scripted LangChain chat model for the agents' unit tests: no network, no cost (docs/AGENTS_PLAN.md A2).

``ScriptedChatModel`` plays prepared replies in order. Each step is a function of the messages so far and the call's
settings (the tools offered, the answer format), so one step works under either ``structured_output_method``:
``answer(...)`` calls ``final_answer`` under ``function_calling`` and replies with JSON under ``json_schema``.

When several agents share one model (Agent 2 inside Agent 1), ``steps`` is keyed by a tool name each agent offers
("*" matches any), so every agent plays its own queue. A call that offers no tools (json_schema's answer call after
the tool phase) plays the queue of the call before it.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

from .gcs import Blob, BlobUnavailable, GenerationMismatch

Step = Callable[[list[BaseMessage], dict[str, Any]], AIMessage]
"""One scripted reply: given the messages and the call's settings, the AIMessage the model sends."""

ANSWER_TOOL = "final_answer"
USAGE = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}


def _offered_tools(settings: dict[str, Any]) -> list[str]:
    return [t["function"]["name"] for t in settings.get("tools", [])]


def call_tool(name: str, call_id: str | None = None, **args: Any) -> Step:
    """A reply that calls the tool ``name`` with ``args``."""

    def step(messages: list[BaseMessage], settings: dict[str, Any]) -> AIMessage:
        cid = call_id or f"call_{len(messages)}"
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": cid}])

    return step


def answer(**fields: Any) -> Step:
    """The final answer, in whichever form the call asked for: a ``final_answer`` call, or a JSON reply."""

    def step(messages: list[BaseMessage], settings: dict[str, Any]) -> AIMessage:
        if ANSWER_TOOL in _offered_tools(settings):
            call = {"name": ANSWER_TOOL, "args": fields, "id": f"answer_{len(messages)}"}
            return AIMessage(content="", tool_calls=[call])
        return AIMessage(content=json.dumps(fields))

    return step


def say(text: str) -> Step:
    """A plain text reply with no tool call."""
    return lambda messages, settings: AIMessage(content=text)


NO_USAGE = "scripted_no_usage"


def without_usage(step: Step) -> Step:
    """The same reply, sent with no token counts (no ``usage_metadata``), like an endpoint that omits them."""

    def wrapped(messages: list[BaseMessage], settings: dict[str, Any]) -> AIMessage:
        reply = step(messages, settings)
        reply.response_metadata[NO_USAGE] = True
        return reply

    return wrapped


def raise_(exc: BaseException) -> Step:
    """A model call that fails with ``exc``."""

    def step(messages: list[BaseMessage], settings: dict[str, Any]) -> AIMessage:
        raise exc

    return step


class ScriptedChatModel(BaseChatModel):
    """Plays ``steps`` in order, per agent; records every call's messages and settings in ``calls``."""

    steps: dict[str, list[Step]]
    reported_name: str = "scripted"
    calls: list[tuple[list[BaseMessage], dict[str, Any]]] = Field(default_factory=list)
    last_key: str | None = None

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(
        self, tools: Sequence[Any], *, tool_choice: Any = None, **kwargs: Any
    ) -> Runnable[LanguageModelInput, AIMessage]:
        specs = [t if isinstance(t, dict) else convert_to_openai_tool(t) for t in tools]
        return self.bind(tools=specs, tool_choice=tool_choice, **kwargs)

    def _queue(self, settings: dict[str, Any]) -> tuple[str, list[Step]]:
        offered = set(_offered_tools(settings))
        if not offered and self.last_key is not None and "*" not in self.steps:
            return self.last_key, self.steps[self.last_key]
        for key, queue in self.steps.items():
            if key == "*" or key in offered:
                self.last_key = key
                return key, queue
        raise AssertionError(f"no script for a call offering {sorted(offered)}")

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        key, queue = self._queue(kwargs)
        self.calls.append((list(messages), dict(kwargs)))
        if not queue:
            raise AssertionError(f"the script for {key} ran out")
        reply = queue.pop(0)(list(messages), kwargs)
        if reply.response_metadata.pop(NO_USAGE, False):
            reply.usage_metadata = None
        elif reply.usage_metadata is None:
            reply.usage_metadata = dict(USAGE)  # type: ignore[assignment]
        reply.response_metadata.setdefault("model_name", self.reported_name)
        return ChatResult(generations=[ChatGeneration(message=reply)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages, stop, None, **kwargs)


class FakeBlobs:
    """``gcs.Blobs`` in a dict, with GCS's generation rules: every write gives the object a new generation, and a
    write with ``if_generation_match`` succeeds only when the object's generation is that one (0: when it doesn't
    exist). Thread-safe (the real calls run in worker threads). ``down`` makes every call fail; ``before_write``
    runs once just before the next conditional write lands (another instance slipping in); ``read_delay_s``
    widens the window between a read and its write; ``lose_answers`` makes that many conditional writes land and
    then raise ``GenerationMismatch``, as the library's retry of a write whose answer was lost does."""

    def __init__(self, *, read_delay_s: float = 0.0) -> None:
        self.objects: dict[str, Blob] = {}
        self.writes: list[
            tuple[str, int | None]
        ] = []  # (name, if_generation_match) of each write tried
        self.mismatches = 0
        self.down = False
        self.read_delay_s = read_delay_s
        # called once, just before the next conditional write lands: another instance slipping in
        self.before_write: Callable[[], None] | None = None
        self.lose_answers = 0
        self._next_generation = 1
        self._lock = threading.Lock()

    def read(self, name: str) -> Blob | None:
        if self.down:
            raise BlobUnavailable("gs://fake: unreachable")
        with self._lock:
            blob = self.objects.get(name)
        if self.read_delay_s:
            time.sleep(self.read_delay_s)  # widens the window between a read and its write
        return blob

    def write(self, name: str, data: bytes, *, if_generation_match: int | None = None) -> int:
        if self.down:
            raise BlobUnavailable("gs://fake: unreachable")
        if if_generation_match is not None and self.before_write is not None:
            hook, self.before_write = self.before_write, None
            hook()
        with self._lock:
            self.writes.append((name, if_generation_match))
            current = self.objects.get(name)
            if if_generation_match is not None and if_generation_match != (
                current.generation if current else 0
            ):
                self.mismatches += 1
                raise GenerationMismatch(name)
            generation = self._next_generation
            self._next_generation += 1
            self.objects[name] = Blob(data=data, generation=generation)
            if if_generation_match is not None and self.lose_answers:
                self.lose_answers -= 1
                raise GenerationMismatch(name)  # it landed, but the retry of it was refused
            return generation

    def list(self, prefix: str) -> list[str]:
        if self.down:
            raise BlobUnavailable("gs://fake: unreachable")
        with self._lock:
            return sorted(n for n in self.objects if n.startswith(prefix))


async def check_fallback(
    runtime: Any,
    definition: Any,
    raw_input: Any,
    *,
    data: Any,
    tools: Any = None,
) -> Any:
    """B9's test for an agent's fallback template: it answers from the tool data alone, its answer passes every check
    (B3 to B8 and the agent's own; ``runner.FallbackInvalid`` otherwise) and it never calls the model. Every agent's
    tests call this. Returns the stamped answer (``fallback=True``)."""
    import dataclasses

    from .model import ModelPair
    from .runner import RunDeps, run_fallback

    guard = ScriptedChatModel(steps={"*": []})  # an empty script: any call is recorded, then fails
    rt = dataclasses.replace(
        runtime, model=ModelPair(primary=guard, primary_id=runtime.model.primary_id)
    )
    inp = definition.input_type.model_validate(raw_input, context=rt.settings.inputs)
    deps = RunDeps(
        runtime=rt, agent=definition.name, data=data, request_id="check-fallback", tools=tools
    )
    try:
        return await run_fallback(definition, inp, deps)
    finally:
        if guard.calls:
            raise AssertionError(f"{definition.name}'s fallback template called the model")
