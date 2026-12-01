"""``POST /api/v1/evidence/search`` (docs/AGENTS_PLAN.md K4): the request, and Agent 2's ``EvidenceSet`` as the
response (G3)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from precursorintelligence.agents.evidence_retriever import Claim, EvidenceSet, Quote
from precursorintelligence.agents.guardrails import QuestionText

__all__ = ["Claim", "EvidenceSearchRequest", "EvidenceSet", "Quote"]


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
        pattern=r"^20\d\d-(0[1-9]|1[0-2])$",
        description="search the wordings in force in this month (YYYY-MM); null for the current wordings",
    )
