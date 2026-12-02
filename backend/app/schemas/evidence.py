"""``POST /api/v1/evidence/search`` (docs/AGENTS_PLAN.md K4): the request, and Agent 2's ``EvidenceSet`` with where
it came from as the response (G3)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from precursorintelligence.agents.evidence_retriever import (
    CAVEAT,
    VINTAGE_PATTERN,
    Claim,
    EvidenceSet,
    Quote,
)
from precursorintelligence.agents.guardrails import QuestionText

__all__ = ["Claim", "EvidenceSearchRequest", "EvidenceSearchResponse", "Quote"]


class EvidenceSearchRequest(BaseModel):
    """One question or one claim to check against the CMS nursing-home requirements."""

    model_config = ConfigDict(extra="forbid")

    # B1: trimmed, 1 to inputs.question_max_chars (500) characters, no invisible or control characters
    question: QuestionText = Field(
        description="the question or claim, 1-500 characters after trimming",
        examples=["What does F689 say about supervision to prevent accidents?"],
    )
    as_of: str | None = Field(
        default=None,
        pattern=VINTAGE_PATTERN,
        description="search the wordings in force in this month (YYYY-MM); null for the current wordings",
    )


class EvidenceSearchResponse(EvidenceSet):
    """Agent 2's answer, with the fields ``run_agent`` stamps shown in the API's schema (the model never sees them),
    and the corpus and prompt it came from. Why the model's answers were rejected (``validation_failures``) stays in
    the run's ``agent_run`` log line, found by the response's ``X-Request-ID``: those messages can quote the text the
    checks refused, which is exactly what the answer doesn't show."""

    question: str = ""
    as_of: str | None = None
    evidence_ids: list[str] = Field(
        default_factory=list, description="the passage IDs the answer quotes, in first-quoted order"
    )
    data_as_of: str | None = Field(
        default=None, description="the newest vintage (YYYY-MM) of the CMS tag descriptions"
    )
    caveat: str = CAVEAT
    fallback: bool = Field(
        default=False,
        description="true when the answer was built from the search alone (the model's couldn't be used)",
    )
    corpus_version: str
    prompt_version: int
