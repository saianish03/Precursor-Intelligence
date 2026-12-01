"""Agent 1, Facility Investigation: "why is this nursing home risky?" for one CCN (docs/AGENTS_PLAN.md F1-F3).

The input is a CCN and a ``question_type`` from a fixed list, never free text, so user requests hit the pre-built
cache keys (L11). The output is an ``InvestigationBrief``: the facility's risk as its score record states it, the
drivers its reason records state, and three sections on its citations, its penalties and what to look at, each
citing the records it rests on. ``data_as_of``, the caveat and ``fallback`` are stamped by ``run_agent`` (A5).

The agent itself (its tools, prompt wiring and fallback template) comes in F3.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .errors import ModelRetry
from .guardrails import ECHOES_INPUT, Ccn, TextLimits, structure
from .outputs import AgentOutput, Driver, Section

AGENT = "facility_investigation"

QuestionType = Literal["overview", "citations", "penalties"]
"""What the user asks about the facility. ``overview`` is the brief L11 pre-builds and Agent 4 reads (H2); the others
ask for the same brief with that section in more depth."""

MAX_RAISES, MAX_LOWERS = 5, 3
"""configs/ml.yaml ``explain`` (``top_raise``, ``top_lower``): the reasons the scorer writes per direction. Kept here
so the agent doesn't load the ML config at import; a test keeps the two in step."""
MAX_DRIVERS = MAX_RAISES + MAX_LOWERS

SECTIONS: dict[str, TextLimits] = {
    "Recent citations": TextLimits(max_chars=1200),
    "Penalties": TextLimits(max_chars=800),
    "What to look at": TextLimits(max_chars=800),
}
SUMMARY = TextLimits(min_chars=20, max_chars=600)


class InvestigationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ccn: Ccn
    question_type: QuestionType = "overview"


class Risk(BaseModel):
    """The facility's risk, copied from its ``score:<ccn>:<v>`` record (B4 checks each number against it). Described
    by decile and percentile only: risk bands aren't defined yet (configs/agents_language.yaml)."""

    model_config = ConfigDict(extra="forbid")

    p: float = Field(ge=0, le=1)
    risk_decile: int = Field(ge=1, le=10)
    risk_percentile: float = Field(ge=0, le=100)
    evidence_id: str = Field(pattern=r"^score:")


class InvestigationBrief(AgentOutput):
    """Agent 1's answer. ``risk`` is None for a facility with no score this month (e.g. a closed one)."""

    ccn: Annotated[str, ECHOES_INPUT] = ""
    question_type: Annotated[QuestionType, ECHOES_INPUT] = "overview"
    risk: Risk | None
    summary: str = Field(min_length=1)
    drivers: list[Driver] = Field(default_factory=list, max_length=MAX_DRIVERS)
    sections: list[Section] = Field(default_factory=list)


check_structure = structure(sections=SECTIONS, fields={"summary": SUMMARY})
"""Validator 5 (B7) for Agent 1: the three sections, each once, and the summary within its limits."""


def check_drivers(output: InvestigationBrief, deps: object) -> None:
    """Agent 1's own check: each reason cited once, and no more drivers in a direction than the scorer explains."""
    problems = []
    ids = [d.evidence_id for d in output.drivers]
    if repeated := sorted({i for i in ids if ids.count(i) > 1}):
        problems.append(f"these drivers are listed more than once: {repeated}")
    for direction, limit in (("raises", MAX_RAISES), ("lowers", MAX_LOWERS)):
        n = sum(d.direction == direction for d in output.drivers)
        if n > limit:
            problems.append(f"{n} drivers {direction} the risk; list at most {limit}")
    if problems:
        raise ModelRetry("The drivers are wrong: " + "; ".join(problems) + ".")
