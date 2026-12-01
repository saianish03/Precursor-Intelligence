"""The per-run evidence ledger (docs/AGENTS_PLAN.md A3, B3).

Every evidence ID a tool returns in a run goes into that run's ledger; the model may cite only those (validator 1,
``check_evidence_ids``). The runner records every tool result and everything an agent's ``gather`` step fetched, so
no tool has to remember to: the value is walked, and every ``evidence_id`` (a tool record) and every
``evidence_ids`` list (an agent output returned as a tool result: Agent 2 inside Agent 1, a cached brief inside
Agent 4) joins the ledger.

The ledger also keeps each record's month: a record that carries a ``v`` (score, reason, citation, penalty, chain,
portfolio, brief) is from that month, and an answer may cite only records from the month it is labelled with
(``check_evidence_months``). A regulation passage carries no ``v``: it is dated by the vintage its wording starts,
and the corpus version in the cache key already covers it, so it is never month-checked.

Validator 1 also reads the answer's free text: an evidence ID written into a title or a body is checked like one in
an ``evidence_ids`` list (``prose_evidence_ids``). It reads the same text B8 does (``guardrails.model_written_text``):
not the stamped fields, the echoed input or what is copied from a record.

The ledger keeps each record too (``record_of``), so ``run_agent`` can copy what an answer takes from the record it
cites (``Driver.label``) rather than trust the model's copy.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import Any

from pydantic import BaseModel

from .errors import ModelRetry
from .guardrails import model_written_text
from .tools.evidence import Record

EVIDENCE_ID_PREFIXES = (
    "score",
    "reason",
    "citation",
    "penalty",
    "chain",
    "portfolio",
    "brief",
    "passage",
    "ops",
)
"""The evidence ID formats (docs/AGENTS_PLAN.md, the evidence ID table): each is ``<prefix>:<part>:<part>...``."""

_PROSE_ID = re.compile(rf"\b(?:{'|'.join(EVIDENCE_ID_PREFIXES)})(?::[A-Za-z0-9_.-]*[A-Za-z0-9_-])+")
"""An evidence ID written in free text: a known prefix and at least one ``:part`` with no spaces (so "score: 0.31"
isn't one). A trailing full stop is left out."""


def prose_evidence_ids(value: Any) -> Iterator[str]:
    """Every evidence ID written in the text the model wrote in ``value`` (``model_written_text``: not the ID fields,
    the stamped fields, the echoed input or the text copied from a record)."""
    for _, text in model_written_text(value):
        yield from _PROSE_ID.findall(text)


def iter_records(value: Any) -> Iterator[tuple[str, Record]]:
    """``(evidence_id, record)`` for every evidence ``Record`` in ``value``, at any depth (not an answer's
    ``Driver``, which only cites one)."""
    if isinstance(value, BaseModel):
        if isinstance(value, Record):
            yield value.evidence_id, value
        for name in type(value).model_fields:
            yield from iter_records(getattr(value, name))
    elif isinstance(value, Mapping):
        for v in value.values():
            yield from iter_records(v)
    elif isinstance(value, list | tuple | set | frozenset):
        for v in value:
            yield from iter_records(v)


def iter_dated_records(value: Any) -> Iterator[tuple[str, str]]:
    """``(evidence_id, v)`` for every record in ``value`` that carries both, at any depth."""
    if isinstance(value, BaseModel):
        fields = type(value).model_fields
        evidence_id, v = getattr(value, "evidence_id", None), getattr(value, "v", None)
        if (
            "evidence_id" in fields
            and "v" in fields
            and isinstance(evidence_id, str)
            and isinstance(v, str)
        ):
            yield evidence_id, v
        for name in fields:
            yield from iter_dated_records(getattr(value, name))
    elif isinstance(value, Mapping):
        for v in value.values():
            yield from iter_dated_records(v)
    elif isinstance(value, list | tuple | set | frozenset):
        for v in value:
            yield from iter_dated_records(v)


def iter_evidence_ids(value: Any) -> Iterator[str]:
    """Every evidence ID in ``value``: ``evidence_id`` and ``evidence_ids`` fields of models, at any depth."""
    if isinstance(value, BaseModel):
        for name in type(value).model_fields:
            field = getattr(value, name)
            if name == "evidence_id" and isinstance(field, str):
                yield field
            elif name == "evidence_ids" and isinstance(field, list | tuple):
                yield from (i for i in field if isinstance(i, str))
            else:
                yield from iter_evidence_ids(field)
    elif isinstance(value, Mapping):
        for v in value.values():
            yield from iter_evidence_ids(v)
    elif isinstance(value, list | tuple | set | frozenset):
        for v in value:
            yield from iter_evidence_ids(v)


class EvidenceLedger:
    """The evidence IDs the tools returned in one run."""

    def __init__(self) -> None:
        self._ids: set[str] = set()
        # evidence ID -> the month v of its record, for records that carry one
        self._months: dict[str, str] = {}
        self._records: dict[str, Record] = {}  # evidence ID -> the record a tool returned

    def record(self, value: Any) -> None:
        self._ids.update(iter_evidence_ids(value))
        self._months.update(iter_dated_records(value))
        self._records.update(iter_records(value))

    def record_of(self, evidence_id: str) -> Record | None:
        """The record a tool returned under ``evidence_id``, or None (an ID only listed in a nested answer)."""
        return self._records.get(evidence_id)

    def month_of(self, evidence_id: str) -> str | None:
        """The month of the record behind ``evidence_id``, or None when it carries none (a passage, a nested
        answer's ID list)."""
        return self._months.get(evidence_id)

    def __contains__(self, evidence_id: object) -> bool:
        return evidence_id in self._ids

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def ids(self) -> frozenset[str]:
        return frozenset(self._ids)


def check_evidence_ids(output: Any, ledger: EvidenceLedger) -> None:
    """Validator 1 (B3): ``ModelRetry`` when the output cites an ID no tool returned in this run, in an ID field or
    written in its text."""
    unknown = sorted({i for i in iter_evidence_ids(output) if i not in ledger})
    in_text = sorted({i for i in prose_evidence_ids(output) if i not in ledger} - set(unknown))
    if unknown or in_text:
        found = ", ".join(
            part
            for part in (
                f"{unknown} were not returned by any tool in this run" if unknown else "",
                f"{in_text} are written in the text but no tool returned them" if in_text else "",
            )
            if part
        )
        raise ModelRetry(
            f"These evidence IDs are not allowed: {found}. Cite only evidence IDs that a tool returned."
        )


def check_evidence_months(output: Any, ledger: EvidenceLedger, month: str) -> None:
    """``ModelRetry`` when the output cites a record from another month than ``month``, the one it is labelled
    with. Only records that carry a ``v`` are checked; a regulation passage is dated by its own vintage."""
    cited = set(iter_evidence_ids(output)) | set(prose_evidence_ids(output))
    other = sorted(i for i in cited if (m := ledger.month_of(i)) is not None and m != month)
    if other:
        raise ModelRetry(
            f"These evidence IDs are from another month than {month}: {other}. Cite only evidence from {month}."
        )
