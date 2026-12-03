"""The demo agent and its suite: the shape an agent owner copies for Agents 1, 3 and 4 (docs/AGENTS_PLAN.md J1).

A tiny agent on ``run_agent``: for one CCN the model calls ``get_facility_score`` and ``get_reasons`` (the same
methods as ``EvidenceTools``, so the replay stands in for the real tools) and answers in one or two sentences with
its drivers. Its golden set is ``evals/demo/golden.yaml`` and its prompt ``evals/demo/prompts/demo.yaml``: it is not
a product agent, so it has no entry in ``configs/agents_runtime.yaml`` or ``configs/prompts/``.

It also gives the llm-eval workflow a cheap first live run: three cases, well under a cent.
"""

from __future__ import annotations

from typing import Annotated

from langchain_core.tools import InjectedToolArg, tool
from pydantic import BaseModel

from ...guardrails import Ccn
from ...outputs import AgentOutput, Driver
from ...runner import AgentDefinition, RunDeps
from ...settings import AgentCfg
from ...templates import drivers_from, drivers_sentence, risk_sentence
from ...tools.evidence import EvidenceTools, FacilityScore, Reason
from ..suite import Suite


class DemoInput(BaseModel):
    ccn: Ccn


class DemoBrief(AgentOutput):
    summary: str
    drivers: list[Driver] = []


@tool
async def get_facility_score(
    ccn: str, deps: Annotated[RunDeps, InjectedToolArg]
) -> FacilityScore | None:
    """The facility's calibrated probability, percentile and decile this month, or null when it wasn't scored."""
    score: FacilityScore | None = await deps.tools.get_facility_score(ccn)
    return score


@tool
async def get_reasons(ccn: str, deps: Annotated[RunDeps, InjectedToolArg]) -> list[Reason]:
    """The facility's top drivers: those that raise its risk, then those that lower it, by rank."""
    reasons: list[Reason] = await deps.tools.get_reasons(ccn)
    return reasons


async def template(inp: DemoInput, deps: RunDeps) -> DemoBrief:
    score = deps.use(await deps.tools.get_facility_score(inp.ccn))
    reasons = deps.use(await deps.tools.get_reasons(inp.ccn))
    if score is None:
        return DemoBrief(summary="This facility has no score this month.")
    return DemoBrief(
        summary=f"{risk_sentence(score)} {drivers_sentence(reasons)}",
        drivers=drivers_from(reasons),
        evidence_ids=[score.evidence_id, *(r.evidence_id for r in reasons)],
    )


DEMO = AgentDefinition(
    name="demo",
    input_type=DemoInput,
    output_type=DemoBrief,
    fallback=template,
    tools=[get_facility_score, get_reasons],
)

SUITE = Suite(
    definition=DEMO,
    metrics=(
        "citation_validity",
        "numeric_consistency",
        "driver_direction",
        "fallback_rate",
        "first_answer_clean",
    ),
    interface=EvidenceTools,
    result_types={"get_facility_score": FacilityScore | None, "get_reasons": list[Reason]},
    agent_cfg=AgentCfg(max_tokens=1500, temperature=0.0),
    prompts_dir="evals/demo/prompts",
)
