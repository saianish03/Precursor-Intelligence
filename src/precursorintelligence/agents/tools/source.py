"""The evidence the agents read (docs/AGENTS_PLAN.md E1): one ``EvidenceSource`` interface, so the agents never know
where the data lives. ``ParquetEvidenceSource`` reads the files that ``build-evidence`` (E2) writes; a BigQuery
source can follow with the same methods (every query setting ``maximum_bytes_billed``).

The layout, pointer and manifest are in ``evidence.contract``. The pointer must match the manifest's sha256, and
each file its manifest entry, or the read refuses (``EvidenceError``): a half-written month is never served. ``citations`` and
``penalties`` have no ``gold_run_id`` column: they come from the silver of vintage ``v``, not from the gold run, and
the manifest's sha256 ties them to this build.
``scores_manifest_sha256`` is not checked here. The source keeps the pointer it read (``pointer``), so the answer
cache's key (D1) comes from the same read as the evidence; the runner reopens the source when ``_current.json``
changes.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Sequence
from typing import Any, Protocol

import polars as pl
from pydantic import ValidationError

from ...common.io.object_store import ObjectStore
from ...evidence.contract import (
    BUILD_PATTERN,
    COLUMN_TYPES,
    CURRENT,
    EVIDENCE_MANIFEST,
    OPS_FILES,
    TABLE_COLUMNS,
    V_PATTERN,
    CurrentPointer,
    EvidenceManifest,
    Table,
    build_dir,
)

# The columns of each table that may hold nulls: the optional fields of the tools' records. A null anywhere else
# is refused at ``open``, so a record never fails to build inside a tool.
NULLABLE: dict[Table, frozenset[str]] = {
    "facility_scores": frozenset({"state", "chain_id"}),
    "facility_reasons": frozenset({"feature_value"}),
    "citations": frozenset({"correction_date"}),
    "penalties": frozenset(
        {"fine_amount", "payment_denial_start_date", "payment_denial_length_days"}
    ),
    "chain_scores": frozenset({"bed_weighted_mean_p"}),
    # a scored facility missing from the vintage's identity or provider file has nulls
    "facilities": frozenset(
        {"provider_name", "provider_address", "city", "zip", "chain_name", "certified_beds"}
    ),
}


OPTIONAL_TABLES: frozenset[Table] = frozenset({"facilities"})
"""Tables a build from before they were added lacks; read as empty, so a new image can serve an old build until
build-evidence runs again. ``facilities`` is display only: the agents never read it."""


class EvidenceError(RuntimeError):
    """The evidence is missing, inconsistent or does not match its manifest."""


class EvidenceSource(Protocol):
    """Read-only access to one month's evidence."""

    @property
    def pointer(self) -> CurrentPointer:
        """The ``_current.json`` this source was opened from."""
        ...

    @property
    def manifest(self) -> EvidenceManifest: ...

    def rows(self, table: Table, key: str, values: Sequence[str]) -> pl.DataFrame:
        """The rows of ``table`` whose ``key`` column is in ``values`` (all of ``TABLE_COLUMNS[table]``)."""
        ...

    def table(self, table: Table) -> pl.DataFrame:
        """Every row of ``table``: for batch jobs over the whole month (L11's pre-build ranks every score), never a
        tool."""
        ...

    def ops(self, name: str) -> dict[str, Any] | None:
        """The ops file ``name`` (one of ``OPS_FILES``) as written, or None when the build has none."""
        ...

    def table(self, table: Table) -> pl.DataFrame:
        """All of ``table``: for the API's month-wide views (the list, the overview), never an agent's tool."""
        ...


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ParquetEvidenceSource:
    """The evidence of the month in ``<prefix>_current.json``, from parquet in an ``ObjectStore`` (GCS or local).

    ``open`` reads and checks the pointer, the manifest, every table and the ops files, and keeps them in memory (they
    are small, and fixed for the month): a bad file is refused at startup, and tool calls never touch the store, so a
    stuck read can only fail the instance's start.
    """

    def __init__(
        self,
        pointer: CurrentPointer,
        manifest: EvidenceManifest,
        tables: dict[Table, pl.DataFrame],
        ops: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self._pointer = pointer
        self._manifest = manifest
        self._tables = tables
        self._ops = ops or {}

    @classmethod
    def open(cls, store: ObjectStore, prefix: str) -> ParquetEvidenceSource:
        pointer = read_pointer(store, prefix)
        pointer_key = f"{prefix}{CURRENT}"
        directory = build_dir(prefix, pointer.v, pointer.build)
        manifest_key = f"{directory}{EVIDENCE_MANIFEST}"
        raw = _read(store, manifest_key)
        if _sha256(raw) != pointer.evidence_manifest_sha256:
            raise EvidenceError(f"{manifest_key} does not match the sha256 in {pointer_key}")
        try:
            manifest = EvidenceManifest.model_validate_json(raw)
        except ValidationError as exc:
            raise EvidenceError(
                f"{manifest_key} is not a valid manifest: {exc.error_count()} error(s)"
            ) from None
        if manifest.v != pointer.v:
            raise EvidenceError(f"{manifest_key} is for {manifest.v}, the pointer for {pointer.v}")
        missing = sorted(set(TABLE_COLUMNS) - set(manifest.files) - set(OPTIONAL_TABLES))
        if missing:
            raise EvidenceError(f"{manifest_key} lacks the tables {missing}")
        for name, key in manifest.files.items():
            expected = f"{directory}{name}.parquet" if name in TABLE_COLUMNS else None
            inside = key.startswith(directory) and "/" not in key[len(directory) :]
            if (
                expected and key != expected
            ) or not inside:  # never another month's or build's file
                raise EvidenceError(f"{manifest_key} points {name} at {key}, outside {directory}")
        tables = {
            t: _load(store, manifest, t) if t in manifest.files else _empty(t)
            for t in TABLE_COLUMNS
        }
        ops = {
            name: _load_ops(store, manifest, name) for name in OPS_FILES if name in manifest.files
        }
        return cls(pointer, manifest, tables, ops)

    @property
    def pointer(self) -> CurrentPointer:
        return self._pointer

    @property
    def manifest(self) -> EvidenceManifest:
        return self._manifest

    def rows(self, table: Table, key: str, values: Sequence[str]) -> pl.DataFrame:
        return self._tables[table].filter(pl.col(key).is_in(list(values)))

    def table(self, table: Table) -> pl.DataFrame:
        return self._tables[table]

    def ops(self, name: str) -> dict[str, Any] | None:
        return self._ops.get(name)

    def table(self, table: Table) -> pl.DataFrame:
        return self._tables[table]


def _load_ops(store: ObjectStore, m: EvidenceManifest, name: str) -> dict[str, Any]:
    key = m.files[name]
    data = _read(store, key)
    if _sha256(data) != m.sha256.get(name):
        raise EvidenceError(f"{key} does not match its sha256 in {EVIDENCE_MANIFEST}")
    try:
        value = json.loads(data)
    except ValueError:
        raise EvidenceError(f"{key} is not JSON") from None
    if not isinstance(value, dict):
        raise EvidenceError(f"{key} is not a JSON object")
    return value


def _empty(table: Table) -> pl.DataFrame:
    """An optional table a build predates: no rows, so a join on it gives nulls."""
    return pl.DataFrame(schema={c: COLUMN_TYPES.get(c, pl.String) for c in TABLE_COLUMNS[table]})


def _load(store: ObjectStore, m: EvidenceManifest, table: Table) -> pl.DataFrame:
    key = m.files[table]
    data = _read(store, key)
    if _sha256(data) != m.sha256.get(table):
        raise EvidenceError(f"{key} does not match its sha256 in {EVIDENCE_MANIFEST}")
    df = pl.read_parquet(io.BytesIO(data))
    if df.height != m.rows.get(table):
        raise EvidenceError(f"{key} has {df.height} rows, the manifest says {m.rows.get(table)}")
    missing = [c for c in TABLE_COLUMNS[table] if c not in df.columns]
    if missing:
        raise EvidenceError(f"{key} lacks the columns {missing}")
    wrong = {
        c: str(df.schema[c])
        for c in TABLE_COLUMNS[table]
        if c in COLUMN_TYPES and df.schema[c] not in (COLUMN_TYPES[c], pl.Null)
    }
    if wrong:
        raise EvidenceError(f"{key} has columns of the wrong type: {wrong}")
    nulls = [c for c in TABLE_COLUMNS[table] if c not in NULLABLE[table] and df[c].null_count()]
    if nulls:
        raise EvidenceError(f"{key} has nulls in {nulls}")
    if "gold_run_id" in df.columns and set(df["gold_run_id"].unique().to_list()) - {m.gold_run_id}:
        raise EvidenceError(f"{key} holds rows of another gold run than {m.gold_run_id}")
    if "model_version" in df.columns and set(df["model_version"].unique().to_list()) - {
        m.model_version
    }:
        raise EvidenceError(f"{key} holds rows of another model version than {m.model_version}")
    return df


def read_pointer(store: ObjectStore, prefix: str) -> CurrentPointer:
    """``<prefix>_current.json``, checked: the month and build the agents serve (``EvidenceError`` when bad)."""
    if prefix and not prefix.endswith("/"):
        raise ValueError(f"prefix must end with '/': {prefix!r}")
    pointer_key = f"{prefix}{CURRENT}"
    try:
        pointer = CurrentPointer.model_validate_json(_read(store, pointer_key))
    except ValidationError as exc:
        raise EvidenceError(
            f"{pointer_key} is not a valid pointer: {exc.error_count()} error(s)"
        ) from None
    if not V_PATTERN.match(pointer.v) or not BUILD_PATTERN.match(pointer.build):
        raise EvidenceError(
            f"{pointer_key} names month {pointer.v!r} build {pointer.build!r}: not YYYY-MM and 12 "
            "hex characters"
        )
    return pointer


def _read(store: ObjectStore, key: str) -> bytes:
    if not store.exists(key):
        raise EvidenceError(f"{key} is missing")
    with store.open_read(key) as f:
        return f.read()
