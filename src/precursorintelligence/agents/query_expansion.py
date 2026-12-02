"""Agent 2's query expansion (docs/AGENTS_PLAN.md G2), from ``configs/agents_query_expansion.yaml``.

The corpus is CMS's wording and BM25 matches words, so a question in everyday words ("residents falling") misses the
passage that answers it ("free from accident hazards and provides adequate supervision"). ``expand_query`` appends
CMS's words for every everyday term the question uses, before the search; the question's own words stay first. It
runs in code, so the gathered passages and the fallback (B9) get the same expansion, with no model call.

The everyday words it matched are returned as ``covered``: the search's coverage check (``retrieval``) counts them
as occurring in the corpus, since the added words stand in for them. Without that, "Do nursing homes have to stop
bedsores from forming?" would still abstain on coverage, "bedsores" and "forming" being words CMS never uses.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator

from precursorintelligence.common.config import _load_model, _Strict, project_root

from .retrieval import MAX_QUERY_CHARS, tokenize


class ExpansionTerm(_Strict):
    # phrases matched case-insensitively on whole words, any white space between their words
    when: list[str] = Field(min_length=1)
    add: str = Field(min_length=1)  # CMS's words, appended to the query

    @field_validator("when")
    @classmethod
    def _phrases(cls, v: list[str]) -> list[str]:
        if any(not p.strip() for p in v):
            raise ValueError("a when phrase is empty")
        return v

    def matched(self, text: str) -> list[str]:
        """The ``when`` phrases that occur in ``text``."""
        return [p for p in self.when if _phrase(p).search(text)]


class QueryExpansion(_Strict):
    """``configs/agents_query_expansion.yaml``."""

    version: Literal[1]
    terms: list[ExpansionTerm]


@lru_cache(maxsize=256)
def _phrase(phrase: str) -> re.Pattern[str]:
    return re.compile(r"\b" + r"\s+".join(map(re.escape, phrase.split())) + r"\b", re.IGNORECASE)


def load_query_expansion(path: str | Path | None = None) -> QueryExpansion:
    """Load and validate ``configs/agents_query_expansion.yaml``; a missing or broken file is a ``ConfigError``."""
    return _load_model(
        QueryExpansion, path or project_root() / "configs" / "agents_query_expansion.yaml"
    )


@lru_cache(maxsize=1)
def _default() -> QueryExpansion:
    return load_query_expansion()


def expansion_digest(expansion: QueryExpansion | None = None) -> str:
    """sha256 of the map ``expand_query`` uses (the loaded file when ``expansion`` is None). Part of the cache key
    (D1) of every agent that reads the corpus, so editing the map stops serving answers found with the old one."""
    return hashlib.sha256((expansion or _default()).model_dump_json().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ExpandedQuery:
    text: str  # the query, then the added words
    covered: frozenset[str]  # the matched phrases' word tokens, for the search's coverage check


def expand_query(query: str, expansion: QueryExpansion | None = None) -> ExpandedQuery:
    """``query`` with the ``add`` words of every term it matches appended, each once, in the file's order. Additions
    that would take it past ``MAX_QUERY_CHARS`` are left out, and their phrases aren't covered; the query itself is
    never cut here."""
    added: list[str] = []
    covered: set[str] = set()
    text = query
    for term in (expansion or _default()).terms:
        phrases = term.matched(query)
        if not phrases:
            continue
        if term.add not in added:
            longer = f"{text} {term.add}"
            if len(longer) > MAX_QUERY_CHARS:
                continue
            text = longer
            added.append(term.add)
        covered.update(t for p in phrases for t in tokenize(p))
    return ExpandedQuery(text=text, covered=frozenset(covered))
