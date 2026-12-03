"""Agent 2, the Regulatory Evidence Retriever (docs/AGENTS_PLAN.md G3, G4): exact quotes with their passage IDs, or an
explicit abstention. It runs on ``run_agent`` (A3) like every agent.

**How it runs.** ``evidence_retriever()`` builds the ``AgentDefinition``:

- **The evidence is fetched in code** (``gather``): one BM25 search (G2) of the question over the passages in force in
  ``as_of`` (the current wordings when it is None), ``SEARCH_K`` passages, best first. The question is expanded first
  with CMS's words for its everyday ones (``query_expansion``, ``configs/agents_query_expansion.yaml``). They reach the model once, as
  data, and join the run's ledger as ``TextRecord``s, so validator 1 (B3) and quote fidelity (B6) check every
  quote against them. When the search abstains, the model gets no passages and abstains.
- **The model makes one structured call** (json_schema by default, ``configs/agents_runtime.yaml``): an
  ``EvidenceSet`` with its quotes and claims, or an abstention with the reason.
- **Checks** beyond ``run_agent``'s own (B3 to B8): the structure (B7, ``check_answer``): an abstention has a reason
  of at most ``MAX_ABSTAIN_REASON_CHARS`` and no quotes or claims; an answer has no reason, 1 to ``MAX_QUOTES``
  quotes, and every claim is one sentence citing at least one quoted passage.
- **The fallback** (B9, ``fallback_evidence``): the same search, its top passages quoted whole, no claims; or an
  abstention when the search abstains.

What the model never writes: ``question`` and ``as_of`` (copied from the input), ``evidence_ids`` (the quoted
passages, in first-quoted order), ``data_as_of`` (the newest vintage of the corpus), the caveat and ``fallback``.

The caller passes the loaded ``Corpus`` as the run's tools, and its version in the ``DataVersion`` (``uses_corpus``:
it joins the cache key): ``run_agent(runtime, evidence_retriever(), {"question": ...}, data=corpus_data_version(
corpus), tools=corpus, ...)``. Agent 1 calls it the same way, as its regulation tool (``RunDeps.run_subagent``).
"""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.json_schema import SkipJsonSchema

from .corpus import Corpus
from .errors import ModelRetry
from .guardrails import ECHOES_INPUT, VERBATIM, QuestionText
from .outputs import AgentOutput
from .query_expansion import expand_query
from .retrieval import DEFAULT_K, MAX_QUERY_CHARS, passages_in_force, tags_in
from .retrieval import search as bm25_search
from .runner import AgentDefinition, AgentInputError, DataVersion, RunDeps
from .tools.evidence import TextRecord

AGENT_NAME = "evidence_retriever"

MIN_QUOTE_CHARS = (
    10  # configs/agents_language.yaml quotes.min_chars (B6); a test keeps the two in step
)
MAX_QUOTES = 5
MAX_CLAIM_CHARS = 300
MAX_ABSTAIN_REASON_CHARS = 300  # one sentence, like a claim (B7)
SEARCH_K = DEFAULT_K  # passages gathered for the model
FALLBACK_QUOTES = 3
VINTAGE_PATTERN = r"^20\d\d-(0[1-9]|1[0-2])$"

CAVEAT = (
    "Quotes are CMS's short deficiency-tag descriptions, not the full regulation text (42 CFR Part 483 and "
    "State Operations Manual Appendix PP). Check the full text before acting on them."
)
FALLBACK_REASON = "The search found no passage in the CMS requirements that answers the question."
"""The fallback's abstention: fixed and without numbers, so B4 and B8 pass it."""
STANDARD_REASON = "The CMS requirement passages do not answer this question."
"""The reason given to a model's abstention that came without one. The model also abstains on passages it did find
(one facility's data, legal or medical advice, an off-topic question), so unlike ``FALLBACK_REASON`` it doesn't say
the search found nothing."""


# ----------------------------------------------------------------------------- input (B1)


class EvidenceInput(BaseModel):
    """One question or claim to check against the CMS nursing-home requirements."""

    model_config = ConfigDict(extra="forbid")

    question: (
        QuestionText  # trimmed, 1 to inputs.question_max_chars characters, no invisible characters
    )
    as_of: str | None = Field(default=None, pattern=VINTAGE_PATTERN)


# ----------------------------------------------------------------------------- output (G3)


class Quote(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(
        min_length=1, description="the evidence_id of a passage in the evidence block"
    )
    text: Annotated[str, VERBATIM] = Field(
        description="copied exactly from that passage's text: the whole text or one piece of it"
    )


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str = Field(
        description="one plain-English sentence, supported only by the quoted passages"
    )
    evidence_ids: list[str] = Field(description="the quoted passages that support the claim")


class EvidenceSet(AgentOutput):
    """Agent 2's answer. The model writes ``abstained``, ``abstain_reason``, ``quotes`` and ``claims``; the rest is
    stamped by ``run_agent`` or derived from the quotes."""

    caveat: SkipJsonSchema[str] = CAVEAT
    # the passages the answer quotes, in first-quoted order: derived from the quotes, never written by the model
    evidence_ids: SkipJsonSchema[list[str]] = Field(default_factory=list)
    question: Annotated[str, ECHOES_INPUT] = ""
    as_of: Annotated[str | None, ECHOES_INPUT] = None
    abstained: bool = Field(description="true when the passages do not answer the question")
    abstain_reason: str | None = Field(
        default=None, description="one sentence on why, when abstained; otherwise null"
    )
    quotes: list[Quote] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)

    @model_validator(mode="after")
    def _quoted_ids(self) -> EvidenceSet:
        self.evidence_ids = list(dict.fromkeys(q.evidence_id for q in self.quotes))
        # gpt-oss abstains correctly but often leaves the reason empty, twice in a row (live golden pass, 2026-12-02:
        # 22 of 40 B7 failures, every unanswerable case sent to the fallback). An empty one gets one fixed sentence
        # that is true whatever the model abstained on, instead of costing the retry and the fallback.
        if self.abstained and not (self.abstain_reason or "").strip():
            self.abstain_reason = STANDARD_REASON
        # the answer schema requires every field (runner._output_schema), so an answer must write abstain_reason
        # too: whatever it writes there is dropped rather than sent back
        if not self.abstained:
            self.abstain_reason = None
        return self


# ----------------------------------------------------------------------------- the evidence (G2)


class PassageRecord(TextRecord):
    """One passage as the model reads it. ``evidence_id`` is its passage ID and ``text`` its stored text, which a
    quote must be an exact piece of (B6)."""

    tag: str
    category: str
    valid_from_vintage: str
    valid_to_vintage: str


class Passages(BaseModel):
    """What the search found for the question: data, never instructions (B2)."""

    model_config = ConfigDict(extra="forbid")

    corpus_version: str
    as_of: str | None
    abstained: bool  # no passage matches the question well enough
    passages: list[PassageRecord]


def search_passages(corpus: Corpus, query: str, as_of: str | None, k: int = SEARCH_K) -> Passages:
    """The BM25 search (G2) of the expanded query over the passages in force in ``as_of``: up to ``k`` passages, best
    first, or none when the search abstains. Raises ``ValueError`` for an ``as_of`` with no wording in force."""
    q = expand_query(query[:MAX_QUERY_CHARS])
    res = bm25_search(corpus, q.text, k=k, as_of=as_of, covered=q.covered)
    return Passages(
        corpus_version=res.corpus_version,
        as_of=as_of,
        abstained=res.abstained,
        passages=[
            PassageRecord(
                evidence_id=h.passage.passage_id,
                text=h.passage.text,
                tag=h.passage.tag,
                category=h.passage.category,
                valid_from_vintage=h.passage.valid_from_vintage,
                valid_to_vintage=h.passage.valid_to_vintage,
            )
            for h in res.hits
        ],
    )


def _corpus(deps: RunDeps) -> Corpus:
    if not isinstance(deps.tools, Corpus):
        raise TypeError(
            f"{AGENT_NAME} needs the Corpus as its tools, got {type(deps.tools).__name__}"
        )
    return deps.tools


def _search(inp: EvidenceInput, deps: RunDeps, k: int) -> Passages:
    try:
        return search_passages(_corpus(deps), inp.question, inp.as_of, k=k)
    except (
        ValueError
    ) as exc:  # the API checks as_of first (check_as_of); this guards the other callers
        raise AgentInputError(f"invalid input for {AGENT_NAME}: as_of: {exc}") from exc


async def gather_passages(inp: EvidenceInput, deps: RunDeps) -> Passages:
    """The passages for the question, fetched before the model is asked."""
    return _search(inp, deps, SEARCH_K)


def data_as_of(corpus: Corpus) -> str:
    """The newest vintage of the CMS tag descriptions in the corpus."""
    return max(p.valid_to_vintage for p in corpus.passages)


def corpus_data_version(corpus: Corpus) -> DataVersion:
    """The ``DataVersion`` of a run that reads only the corpus (the API's K4): the corpus version joins the cache key,
    and no month's evidence does."""
    return DataVersion(
        v=data_as_of(corpus), evidence_manifest_sha="", corpus_version=corpus.version
    )


def check_as_of(as_of: str | None, corpus: Corpus) -> str | None:
    """Input check (B1): None, or a YYYY-MM vintage with passages in force; raises ValueError (the API's 400)."""
    passages_in_force(corpus, as_of)
    return as_of


# ----------------------------------------------------------------------------- checks (B7 for Agent 2)


def answer_problems(output: EvidenceSet) -> list[str]:
    """Every reason the answer's structure is wrong; empty when it passes. Quote fidelity (B6) and the IDs (B3) are
    ``run_agent``'s own checks."""
    problems: list[str] = []
    reason = output.abstain_reason or ""
    if output.abstained:
        if not reason.strip():
            problems.append("an abstention needs abstain_reason")
        elif len(reason) > MAX_ABSTAIN_REASON_CHARS:
            problems.append(
                f"abstain_reason is one sentence of at most {MAX_ABSTAIN_REASON_CHARS} characters"
            )
        if output.quotes or output.claims:
            problems.append("an abstention has no quotes and no claims")
        return problems
    if reason:
        problems.append("abstain_reason is null unless abstained")
    if not output.quotes:
        problems.append("give at least one quote, or abstain")
    if len(output.quotes) > MAX_QUOTES:
        problems.append(f"at most {MAX_QUOTES} quotes")
    quoted = {q.evidence_id for q in output.quotes}
    for c in output.claims:
        if not c.claim.strip() or len(c.claim) > MAX_CLAIM_CHARS:
            problems.append(f"each claim is one sentence of at most {MAX_CLAIM_CHARS} characters")
        if not c.evidence_ids:
            problems.append(f"the claim {c.claim[:60]!r} cites no passage")
        problems += [
            f"the claim {c.claim[:60]!r} cites {i}, which is not quoted above"
            for i in c.evidence_ids
            if i not in quoted
        ]
    return problems


def check_answer(output: EvidenceSet, deps: object) -> None:
    """Validator 5 (B7) for Agent 2."""
    if problems := answer_problems(output):
        raise ModelRetry("The answer's structure is wrong: " + "; ".join(problems) + ".")


check_answer.check = "B7"  # type: ignore[attr-defined]  # its prefix in validation_failures


# ----------------------------------------------------------------------------- the fallback (B9)


def _fallback_from(found: Passages, min_chars: int) -> EvidenceSet:
    quotable = [p for p in found.passages if len(p.text.strip()) >= min_chars][:FALLBACK_QUOTES]
    if not quotable:
        return EvidenceSet(abstained=True, abstain_reason=FALLBACK_REASON)
    return EvidenceSet(
        abstained=False, quotes=[Quote(evidence_id=p.evidence_id, text=p.text) for p in quotable]
    )


def fallback_answer(
    question: str, corpus: Corpus, as_of: str | None = None, *, min_chars: int = MIN_QUOTE_CHARS
) -> EvidenceSet:
    """The deterministic answer from the search alone: the top passages quoted whole, no claims; or an abstention.
    Not stamped: ``question`` and ``as_of`` are set here (``retriever_eval`` scores it as it is)."""
    out = _fallback_from(search_passages(corpus, question, as_of, k=FALLBACK_QUOTES), min_chars)
    return out.model_copy(update={"question": question, "as_of": as_of})


async def fallback_evidence(inp: EvidenceInput, deps: RunDeps) -> EvidenceSet:
    """The template (B9): ``run_agent`` stamps it and puts it through every check."""
    found = deps.use(_search(inp, deps, FALLBACK_QUOTES))
    return _fallback_from(found, deps.runtime.language.quotes.min_chars)


# ----------------------------------------------------------------------------- the agent


def _run_notes(inp: EvidenceInput) -> str:
    """Our own text for the run, after the data blocks: the tags the question names and the vintage searched."""
    lines = []
    if tags := tags_in(inp.question):
        lines.append(f"Tags named in the question: {', '.join(tags)}")
    if inp.as_of:
        lines.append(f"The passages are the wordings in force in {inp.as_of}.")
    return "\n".join(lines)


def _data_as_of(data: DataVersion, tools: Any) -> str:
    if not isinstance(tools, Corpus):
        raise TypeError(f"{AGENT_NAME} needs the Corpus as its tools, got {type(tools).__name__}")
    return data_as_of(tools)


def evidence_retriever() -> AgentDefinition[EvidenceInput, EvidenceSet]:
    """Agent 2. Its answers rest on the corpus, so the corpus version joins the cache key."""
    return AgentDefinition(
        name=AGENT_NAME,
        input_type=EvidenceInput,
        output_type=EvidenceSet,
        fallback=fallback_evidence,
        gather=gather_passages,
        validators=[check_answer],
        uses_corpus=True,
        user_prompt=lambda inp: inp.question,
        run_notes=_run_notes,
        data_as_of=_data_as_of,
    )
