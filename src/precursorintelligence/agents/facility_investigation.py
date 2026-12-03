"""Agent 1, Facility Investigation: "why is this nursing home risky?" for one CCN (docs/AGENTS_PLAN.md F1-F3).

The input is a CCN and a ``question_type`` from a fixed list, never free text, so user requests hit the pre-built
cache keys (L11). The output is an ``InvestigationBrief``: the facility's risk as its score record states it, the
drivers its reason records state, and three sections on its citations, its penalties and what to look at, each
citing the records it rests on. ``data_as_of``, the caveat and ``fallback`` are stamped by ``run_agent`` (A5).

**How it runs (F3).** ``facility_investigation()`` builds the ``AgentDefinition``:

- The run fetches the facility's score, citations and penalties in code first (``gather``), so the validators know
  what the facility has, whatever the model asks for.
- The model then calls the E3 tools in a loop. They are **bound to the input's CCN** (``InvestigationTools``), so
  they take no CCN and the model can't pull another facility's records into the run; ``get_chain`` reads the
  facility's own chain.
- Built with Agent 2's definition (``facility_investigation(evidence_retriever())``), the model can also ask
  ``ask_regulation`` (at most ``limits.max_subagent_calls`` a run, D4); the caller passes the loaded ``Corpus`` as
  ``InvestigationTools.regulation``. Without it, the agent has no regulation tool and no corpus in its cache key.
- Checks beyond ``run_agent``'s own (B3 to B8): the structure (B7), the drivers, that ``risk`` cites and copies the
  run's own score record whenever the facility has one, and that a section with records behind it cites them.
- The fallback (B9) writes the brief from the tool data alone, with lists cut short to fit the section limits.

The caller builds the tools for each request: ``run_agent(runtime, facility_investigation(), {"ccn": ...},
tools=InvestigationTools(evidence.tools, ccn), ...)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, Literal, get_args

from langchain_core.tools import BaseTool, InjectedToolArg, tool
from pydantic import BaseModel, ConfigDict, Field

from .errors import ModelRetry
from .guardrails import ECHOES_INPUT, Ccn, TextLimits, structure
from .outputs import AgentOutput, Driver, Section, evidence_ids_of
from .runner import AgentDefinition, DataVersion, RunDeps, Runtime, request_cache_key, subagent_tool
from .templates import citations_sentence, drivers_sentence, risk_sentence
from .tools.evidence import (
    Chain,
    Citation,
    EvidenceTools,
    FacilityScore,
    Penalty,
    Reason,
    normalize_ccn,
)

AGENT = "facility_investigation"

QuestionType = Literal["overview", "citations", "penalties"]
"""What the user asks about the facility. ``overview`` is the brief L11 pre-builds and Agent 4 reads (H2); the others
ask for the same brief with that section in more depth."""

PREBUILT_QUESTION_TYPE: QuestionType = "overview"
"""The ``question_type`` L11 pre-builds and Agent 4's ``get_facility_brief`` reads (H2)."""

MAX_RAISES, MAX_LOWERS = 5, 3
"""configs/ml.yaml ``explain`` (``top_raise``, ``top_lower``): the reasons the scorer writes per direction. Kept here
so the agent doesn't load the ML config at import; a test keeps the two in step."""
MAX_DRIVERS = MAX_RAISES + MAX_LOWERS

SECTIONS: dict[str, TextLimits] = {
    "Recent citations": TextLimits(max_chars=1200),
    "Penalties": TextLimits(max_chars=800),
    "What to look at": TextLimits(max_chars=800),
}
SectionTitle = Literal["Recent citations", "Penalties", "What to look at"]
"""The three titles, as the answer schema states them: a test keeps them in step with ``SECTIONS``."""


class InvestigationSection(Section):
    """A section of Agent 1's brief: its title one of the three."""

    title: SectionTitle


DEEPER: dict[QuestionType, tuple[str, TextLimits]] = {
    "citations": ("Recent citations", TextLimits(max_chars=2000)),
    "penalties": ("Penalties", TextLimits(max_chars=1400)),
}
"""The section a ``question_type`` asks about, and its longer limit: room to go into more depth. The others keep
theirs."""
SUMMARY = TextLimits(min_chars=20, max_chars=600)


class InvestigationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ccn: Ccn
    question_type: QuestionType = "overview"


class Risk(BaseModel):
    """The facility's risk, copied from its ``score:<ccn>:<v>`` record (``check_risk`` compares each number with it:
    B4 reads only text). Described by decile and percentile only: risk bands aren't defined yet
    (configs/agents_language.yaml)."""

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
    # exactly the three, as the schema the model fills states (#175 review: required isn't non-empty, so `[]` would
    # be the shortest legal answer); B7 still checks each appears once and its length
    sections: list[InvestigationSection] = Field(min_length=3, max_length=3)


_STRUCTURE = {
    question_type: structure(
        sections=SECTIONS | dict([DEEPER[question_type]] if question_type in DEEPER else []),
        fields={"summary": SUMMARY},
    )
    for question_type in get_args(QuestionType)
}


def check_structure(output: InvestigationBrief, deps: object) -> None:
    """Validator 5 (B7) for Agent 1: the three sections, each once, and the summary within its limits. The section
    the ``question_type`` asks about has its ``DEEPER`` limit."""
    _STRUCTURE[output.question_type](output, deps)


check_structure.check = "B7"  # type: ignore[attr-defined]  # its prefix in validation_failures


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


# ----------------------------------------------------------------------------- F3: the tools, bound to one CCN


@dataclass(frozen=True)
class InvestigationTools:
    """The E3 tools for one facility: what ``run_agent`` passes to every tool, the gather step and the fallback.
    ``regulation`` is Agent 2's tools object, passed on to it by ``ask_regulation``."""

    evidence: EvidenceTools
    ccn: str
    regulation: Any = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "ccn", normalize_ccn(self.ccn))


def _tools(deps: RunDeps) -> InvestigationTools:
    tools = deps.tools
    if not isinstance(tools, InvestigationTools):
        raise TypeError(f"{AGENT} needs InvestigationTools, got {type(tools).__name__}")
    return tools


Deps = Annotated[RunDeps, InjectedToolArg]


@tool
async def get_facility_score(deps: Deps) -> FacilityScore | None:
    """The facility's calibrated probability of a serious health citation within 12 months, its decile (1 is the
    riskiest tenth of facilities this month) and its percentile; null when it has no score this month."""
    t = _tools(deps)
    return await t.evidence.get_facility_score(t.ccn)


@tool
async def get_reasons(deps: Deps) -> list[Reason]:
    """The facility's top drivers: those that raise its risk, then those that lower it, by rank."""
    t = _tools(deps)
    return await t.evidence.get_reasons(t.ccn)


@tool
async def get_citations(deps: Deps) -> list[Citation]:
    """The facility's health citations of the last 36 months, newest first."""
    t = _tools(deps)
    return await t.evidence.get_citations(t.ccn)


@tool
async def get_penalties(deps: Deps) -> list[Penalty]:
    """The facility's fines and payment denials of the last 36 months, newest first."""
    t = _tools(deps)
    return await t.evidence.get_penalties(t.ccn)


@tool
async def get_chain(deps: Deps) -> Chain | None:
    """The roll-up of the chain the facility belongs to; null when it belongs to none."""
    t = _tools(deps)
    score = await t.evidence.get_facility_score(t.ccn)
    if score is None or not score.chain_id:
        return None
    return await t.evidence.get_chain(score.chain_id)


EVIDENCE_TOOLS: tuple[BaseTool, ...] = (
    get_facility_score,
    get_reasons,
    get_citations,
    get_penalties,
    get_chain,
)


def _regulation_tool(retriever: AgentDefinition[Any, Any]) -> BaseTool:
    @tool
    async def ask_regulation(question: str, deps: Deps) -> Any:
        """Ask the regulatory evidence agent what the CMS nursing-home requirements say, e.g. "What does F0689
        require?". It answers with exact quotes and their passage IDs, or abstains."""
        regulation = _tools(deps).regulation
        if regulation is None:  # the caller passed no corpus tools: answer without the regulation
            raise ModelRetry(
                "The regulation tool is unavailable in this run; answer from the records you have."
            )
        return await deps.run_subagent(retriever, {"question": question}, tools=regulation)

    return subagent_tool(ask_regulation)


# ----------------------------------------------------------------------------- F3: the checks


async def gather_records(inp: InvestigationInput, deps: RunDeps) -> dict[str, Any]:
    """The facility's score, citations and penalties, fetched before the model is asked: they join the ledger, so
    ``check_risk`` knows whether it has a score and ``check_sections_cite`` whether it has citations or penalties."""
    t = _tools(deps)
    if t.ccn != inp.ccn:
        raise ValueError(f"the tools are bound to {t.ccn}, the input is {inp.ccn}")
    return {
        "score": await t.evidence.get_facility_score(t.ccn),
        "citations": await t.evidence.get_citations(t.ccn),
        "penalties": await t.evidence.get_penalties(t.ccn),
    }


RISK_FIELDS = ("p", "risk_decile", "risk_percentile")


def check_risk(output: InvestigationBrief, deps: RunDeps) -> None:
    """When the facility has a score this month, ``risk`` must cite that record and copy its numbers, within the
    rounding ``configs/agents_numbers.yaml`` allows for each (B4 checks only the text, not these fields). A facility
    with no score has no ``risk``: a made-up one fails validator 1."""
    score_id = f"score:{output.ccn}:{deps.data.v}"
    record = deps.ledger.record_of(score_id)
    if record is None:
        return
    if output.risk is None:
        raise ModelRetry(f"The facility has a score ({score_id}): fill `risk` from that record.")
    if output.risk.evidence_id != score_id:
        raise ModelRetry(f"`risk` must cite the facility's score record, {score_id}.")
    wrong = []
    for name in RISK_FIELDS:
        value = getattr(record, name)
        if abs(getattr(output.risk, name) - value) > deps.runtime.numbers.kind(name, value).abs:
            wrong.append(f"{name} is {value}")
    if wrong:
        raise ModelRetry(f"`risk` must copy {score_id}: its " + ", ".join(wrong) + ".")


SECTION_RECORDS = {"Recent citations": "citation:", "Penalties": "penalty:"}


def check_sections_cite(output: InvestigationBrief, deps: RunDeps) -> None:
    """A section that makes claims cites the records behind them (B3 checks only that cited IDs exist): "What to look
    at" whenever the run has read any record, "Recent citations" and "Penalties" whenever it has read one of theirs.
    Citations and penalties are gathered, so a section can't skip them by the model never asking."""
    ids = deps.ledger.ids
    missing = [
        s.title
        for s in output.sections
        if not s.evidence_ids
        and (
            ids
            if s.title not in SECTION_RECORDS
            else {i for i in ids if i.startswith(SECTION_RECORDS[s.title])}
        )
    ]
    if missing:
        raise ModelRetry(
            f"These sections cite no records: {missing}. Cite the records each one rests on."
        )


# ----------------------------------------------------------------------------- F3: the fallback (B9)

MAX_LISTED = 8
"""Records a fallback section lists; the rest are counted, so a long history fits the section's limit."""
SUMMARY_DRIVERS = 3
"""Drivers the fallback's summary names (the strongest that raise the risk), so it fits the summary's limit."""


def _citations_body(citations: list[Citation]) -> str:
    if len(citations) <= MAX_LISTED:
        return citations_sentence(citations)
    listed = "; ".join(
        f"{c.ftag} at scope and severity {c.scope_severity}, surveyed {c.survey_date.isoformat()}"
        for c in citations[:MAX_LISTED]
    )
    return f"{len(citations)} health citations in the evidence; the most recent: {listed}."


def _penalty_text(p: Penalty) -> str:
    kind = p.penalty_type.strip().lower()
    if kind == "fine":
        amount = (
            f" of ${p.fine_amount:,.0f}" if p.fine_amount is not None else " (amount not reported)"
        )
        return f"a fine{amount} on {p.penalty_date.isoformat()}"
    if kind == "payment denial":
        days = f" for {p.payment_denial_length_days:g} days" if p.payment_denial_length_days else ""
        start = p.payment_denial_start_date or p.penalty_date
        return f"a payment denial from {start.isoformat()}{days}"
    return f"a {kind} on {p.penalty_date.isoformat()}"


def _penalties_body(penalties: list[Penalty]) -> str:
    if not penalties:
        return "No fines or payment denials are in the evidence."
    listed = "; ".join(_penalty_text(p) for p in penalties[:MAX_LISTED])
    noun = "penalty" if len(penalties) == 1 else "penalties"
    most = "" if len(penalties) <= MAX_LISTED else " the most recent:"
    return f"{len(penalties)} {noun} in the evidence,{most} {listed}."


async def fallback_brief(inp: InvestigationInput, deps: RunDeps) -> InvestigationBrief:
    """The brief from the tool data alone (B9): the same records the model reads, in fixed plain sentences."""
    t = _tools(deps)
    score = deps.use(await t.evidence.get_facility_score(t.ccn))
    reasons = deps.use(await t.evidence.get_reasons(t.ccn))
    citations = deps.use(await t.evidence.get_citations(t.ccn))
    penalties = deps.use(await t.evidence.get_penalties(t.ccn))
    raising = [r for r in reasons if r.direction == "raises"][:SUMMARY_DRIVERS]
    if score is None:
        summary = "This facility has no score this month; its citations and penalties are below."
        look = "Check whether the facility is still open, then review its citations and penalties below."
        look_ids: list[str] = evidence_ids_of([*citations[:1], *penalties[:1]])
    else:
        summary = risk_sentence(score)
        while raising:  # the strongest drivers that fit the summary's limit (labels can be long)
            candidate = f"{summary} {drivers_sentence(raising)}"
            if SUMMARY.problem("summary", candidate) is None:
                summary = candidate
                break
            raising = raising[:-1]
        look = "Review the drivers that raise this facility's risk against its recent citations and penalties."
        look_ids = evidence_ids_of([score, *raising])
    return InvestigationBrief(
        risk=(
            Risk(
                p=score.p,
                risk_decile=score.risk_decile,
                risk_percentile=score.risk_percentile,
                evidence_id=score.evidence_id,
            )
            if score is not None
            else None
        ),
        summary=summary,
        drivers=[Driver.from_reason(r) for r in reasons[:MAX_DRIVERS]],
        sections=[
            InvestigationSection(
                title="Recent citations",
                body=_citations_body(citations),
                evidence_ids=evidence_ids_of(citations),
            ),
            InvestigationSection(
                title="Penalties",
                body=_penalties_body(penalties),
                evidence_ids=evidence_ids_of(penalties),
            ),
            InvestigationSection(title="What to look at", body=look, evidence_ids=look_ids),
        ],
        evidence_ids=evidence_ids_of(
            [*([score] if score is not None else []), *reasons, *citations, *penalties]
        ),
    )


# ----------------------------------------------------------------------------- F3: the agent


def facility_investigation(
    retriever: AgentDefinition[Any, Any] | None = None,
) -> AgentDefinition[InvestigationInput, InvestigationBrief]:
    """Agent 1. With ``retriever`` (Agent 2 on ``run_agent``), the model may also ask it about the regulation; its
    answers rest on the corpus, so the corpus version joins the cache key."""
    tools: list[BaseTool] = list(EVIDENCE_TOOLS)
    if retriever is not None:
        tools.append(_regulation_tool(retriever))
    return AgentDefinition(
        name=AGENT,
        input_type=InvestigationInput,
        output_type=InvestigationBrief,
        fallback=fallback_brief,
        tools=tools,
        gather=gather_records,
        validators=[check_structure, check_drivers, check_risk, check_sections_cite],
        uses_corpus=retriever is not None,
    )


SERVED = facility_investigation()
"""Agent 1 as the API serves it (K3), without Agent 2 until it runs on run_agent (F3). The brief endpoint runs this
definition and Agent 4 reads its cached briefs under it (H2): one definition, so their cache keys can't drift apart."""


# ----------------------------------------------------------------------------- one brief request, for every caller


@dataclass(frozen=True)
class BriefRequest:
    """Everything ``run_agent`` takes for one Agent 1 brief: ``run_agent(runtime, r.definition, r.raw_input,
    data=r.data, tools=r.tools, request_id=...)``. K3's ``POST /facilities/{ccn}/brief`` and L11's pre-build build it
    here, on ``SERVED`` (Agent 4's ``get_facility_brief`` reads under ``SERVED`` too), so a pre-built brief sits under
    the very key a user request and Agent 4 read; ``tests/backend/test_api_brief.py`` serves one through the endpoint
    as a cache hit, and ``tests/agents/test_prebuild.py`` reads one through ``get_facility_brief``."""

    definition: AgentDefinition[InvestigationInput, InvestigationBrief]
    raw_input: dict[str, str]
    tools: InvestigationTools
    data: DataVersion

    def cache_key(self, runtime: Runtime) -> str:
        """The answer cache object name ``run_agent`` reads and writes for this request (D1)."""
        return request_cache_key(runtime, self.definition, self.raw_input, self.data)


def brief_request(
    evidence: EvidenceTools,
    data: DataVersion,
    ccn: str,
    question_type: QuestionType = PREBUILT_QUESTION_TYPE,
    *,
    retriever: AgentDefinition[Any, Any] | None = None,
    regulation: Any = None,
) -> BriefRequest:
    """One brief of ``ccn`` over the open month (``evidence``, ``data``: the ``Evidence`` that ``EvidenceHolder``
    serves). With ``retriever`` (Agent 2) and its ``regulation`` tools, the corpus version in ``data`` joins the key:
    every caller must then pass them alike."""
    return BriefRequest(
        definition=SERVED if retriever is None else facility_investigation(retriever),
        raw_input={"ccn": ccn, "question_type": question_type},
        tools=InvestigationTools(evidence, ccn, regulation),
        data=data,
    )
