"""The gold node's run: silver -> gold/spine, gold/labels, the feature tables and the dataset (spec §7-§11;
SILVER_CONTRACT §8, §11).

1. Published vintages = the silver provider partitions (as silver itself counts them). V = the latest, or a
   validated ``--v``. Silver must be current first: every bronze partition has a silver partition built from
   its current content and configs (``partitions_without_current_silver``, SILVER_CONTRACT §3), else exit 2.
2. Labels are measured from the last vintage that is not a ``stale_refresh`` (``vintage_flags``, written by
   bronze); a stale V adds no events (spec §9.2). The spine still runs to V.
3. Ledger events first published after that vintage are dropped, so an earlier ``--v`` sees only what was
   published by then. (``final_scope_severity`` and ``removed_by_cms`` are still as of the latest silver.)
4. Everything is built and checked in ``gold/_staging/run=<id>/`` (with the spec §11 verification gate, verify.py)
   and copied to ``gold/`` only when every check passes; a failure before that leaves ``gold/`` untouched. The copy
   is two writes, so ``gold/_current.json``
   is marked ``promoting`` first and points at the new files (run id, V, sha256 of each) only once both are
   written: readers trust ``gold/`` only through ``read_current_gold``, so a failure in between is never read as
   a valid pair. The staged files stay as the run's record (the object store only deletes under quarantine/
   and tmp/); on the GCS data bucket a lifecycle rule deletes them after 30 days (infra/terraform/envs/prod).
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

import polars as pl

from ..common.config import (
    ConfigError,
    FeaturesConfig,
    GoldChecksConfig,
    LabelsConfig,
    SplitsConfig,
    load_feature_registry,
    load_features_config,
)
from ..common.io.object_store import ObjectStore
from ..common.io.run_lock import RunLock
from ..common.io.table_sink import ParquetTableSink
from ..common.obs.logging import log_context
from ..harmonize.columns import SilverConfig, load_silver_config
from ..harmonize.silver import latest_bronze
from ..harmonize.silver_pipeline import CHECK_NAME, partitions_without_current_silver
from ..ingestion.context import Context
from ..ingestion.pipeline import (
    EXIT_CONFIG,
    EXIT_ERROR,
    EXIT_OK,
    EXIT_VALIDATION,
    LOCK_NAME,
    task_scope,
)
from . import GoldCheckError
from .dataset import DATASET, MANIFEST_NAME, MERGED, assemble, by_t, dataset_manifest
from .features import FAMILIES, FAMILY_ORDER, build_family
from .features.common import gplus_min_ordinal
from .features.reader import FeatureReader
from .labels import build_labels
from .spine import build_spine
from .splits import (
    add_splits,
    check_required_labels,
    label_windows,
    training_gate_failures,
)
from .verify import REPORT, report_files, verify_gold

log = logging.getLogger(__name__)

SILVER_INPUTS = ("facility_universe", "facility_presence", "ledger_citations", "ledger_penalties")
STALE_REFRESH = "stale_refresh"
CURRENT_KEY = "gold/_current.json"  # which run's spine and labels gold/ holds, written last
CheckMode = Literal["enforce", "report"]
_YYYY_MM = re.compile(r"\d{4}-(0[1-9]|1[0-2])")


@dataclass
class GoldResult:
    run_id: str
    v: str = ""
    v_labels: str = ""
    rows: dict[str, int] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)  # name -> sha256 of the promoted file
    failures: list[str] = field(default_factory=list)
    promoted: bool = False
    split_windows: dict[str, Any] = field(
        default_factory=dict
    )  # label -> its split months (spec §9.5)
    manifest_key: str = ""
    # Spec §11: true only when the verification gate ran and every blocking check passed. ML refuses false.
    verified: bool = False
    verification: dict[str, Any] = field(
        default_factory=dict
    )  # the gate's summary, in the run manifest

    @property
    def exit_code(self) -> int:
        return EXIT_VALIDATION if self.failures else EXIT_OK


def published_vintages(sink: ParquetTableSink) -> list[str]:
    """Vintages with a silver provider partition, ascending; never-published months have none."""
    return sorted(p["vintage"] for p in sink.list_partitions("provider_by_vintage"))


def resolve_v(
    published: list[str],
    requested: str | None,
    spine_start: str,
    *,
    vintage_start: str,
    run_month: str,
) -> str:
    """V: the latest published vintage, or ``requested`` if it is a valid published vintage (else exit 3).
    Spec §0.5: vintages run from the ingestion scope's ``vintage_start`` to V, so every published vintage must
    lie between it and ``run_month``, the month the run happens in: no data month can be later than that."""
    if not published:
        raise GoldCheckError("no silver/provider_by_vintage partitions: run silver first")
    outside = [p for p in published if not vintage_start <= p <= run_month]
    if outside:
        raise GoldCheckError(
            f"silver has vintages outside {vintage_start} (the scope's start) to {run_month} "
            f"(this run's month): {outside}"
        )
    if requested is None:
        return published[-1]
    check_v(published, requested, spine_start)
    return requested


def check_v(published: list[str], requested: str, spine_start: str) -> None:
    """A ConfigError (exit 3) unless ``requested`` is a published vintage from spine_start on."""
    if not _YYYY_MM.fullmatch(requested):
        raise ConfigError(f"--v {requested!r} is not a YYYY-MM month")
    if requested > published[-1]:
        raise ConfigError(f"--v {requested} is after the latest published vintage {published[-1]}")
    if requested not in published:
        raise ConfigError(f"--v {requested} was never published (no silver partition)")
    if requested < spine_start:
        raise ConfigError(f"--v {requested} is before spine_start {spine_start}")


def stale_silver(ctx: Context, sink: ParquetTableSink, silver_cfg: SilverConfig) -> list[str]:
    """Silver partitions not built from the current bronze and configs (SILVER_CONTRACT §3); [] = current.

    Stops (exit 2) when the metadata store has no bronze records, since then nothing can be checked.
    """
    if not latest_bronze(ctx.metadata):
        raise GoldCheckError(
            "the metadata database has no bronze_files rows, so gold cannot check that silver is current; "
            "point --env or --env-file at the metadata database that came with this silver"
        )
    return partitions_without_current_silver(ctx, sink, silver_cfg)


def label_vintage(
    flags: list[dict[str, Any]], published: list[str], v: str
) -> tuple[str, list[str]]:
    """The last vintage up to ``v`` that is not a stale refresh, and the stale ones skipped on the way.

    Stops (exit 2) instead of guessing when ``vintage_flags`` has no stale_refresh row for a month it needs.
    """
    stale = {r["vintage_month"]: bool(r["value"]) for r in flags if r["flag"] == STALE_REFRESH}
    skipped: list[str] = []
    for month in reversed([p for p in published if p <= v]):
        if month not in stale:
            raise GoldCheckError(
                f"vintage_flags has no stale_refresh row for {month}. Bronze writes it; point --env or "
                "--env-file at the metadata database that came with this silver (e.g. data/ops/metadata.db)"
            )
        if not stale[month]:
            return month, skipped
        skipped.append(month)
    raise GoldCheckError(f"every vintage up to {v} is flagged stale_refresh")


def events_published_by(ledger: pl.DataFrame, v: str) -> pl.DataFrame:
    """Ledger rows already published at vintage ``v`` (an event posted later must not label earlier rows)."""
    return ledger.filter(pl.col("first_seen_vintage") <= v)


def run_gold(
    ctx: Context,
    *,
    labels_cfg: LabelsConfig,
    splits_cfg: SplitsConfig,
    v: str | None = None,
    own_lock: bool = True,
    now: datetime | None = None,
    checks_cfg: GoldChecksConfig | None = None,
    checks_mode: CheckMode = "enforce",
) -> GoldResult:
    """``own_lock=True``: take the run lock for this call (RunLockHeldError if another run holds it).
    ``own_lock=False`` (DAG task): the run must already hold it (RunLockNotHeldError otherwise).
    Data and gate problems are returned (exit 2). A bad ``v``, required label, G+ set, ``features.yaml`` or
    silver config raises ConfigError (exit 3) before the lock is taken, with a run manifest that records exit 3
    (no run_log row, as in silver: the step never started).

    ``checks_cfg``: run the verification gate (spec §11, verify.py) on the staged dataset; the CLI always passes
    one. Without it gold is built and promoted as ``verified: false``. ``checks_mode="enforce"``: a failed
    blocking check stops the run (exit 2, gold/ untouched); ``"report"`` promotes anyway, as ``verified: false``
    (the escape hatch for a threshold a live release outgrew). Either way the report is in reports/step10/."""
    now = now or datetime.now(UTC)
    lock = RunLock(ctx.metadata, LOCK_NAME)
    with log_context(run_id=ctx.run_id, env=ctx.settings.env.env):
        try:
            check_required_labels(labels_cfg, splits_cfg)
            # features use the run's G+ set, so features and labels never disagree on it
            features_cfg = load_features_config().model_copy(
                update={"gplus_severities": list(labels_cfg.gplus_severities)}
            )
            gplus_min_ordinal(features_cfg)  # refuses a G+ set features cannot test
            silver_cfg = load_silver_config()
            published = published_vintages(ParquetTableSink(ctx.object_store, prefix="silver"))
            if v is not None and published:  # no silver at all is a data failure, inside the run
                check_v(published, v, splits_cfg.spine_start)
        except ConfigError as exc:
            _write_manifest(
                ctx, GoldResult(run_id=ctx.run_id), [], [], None, labels_cfg, splits_cfg, now,
                error=f"{type(exc).__name__}: {exc}", exit_code=EXIT_CONFIG,
            )  # fmt: skip
            raise
        except (
            Exception
        ) as exc:  # e.g. a silver config the loader does not wrap: exit 1, still recorded
            _write_manifest(
                ctx, GoldResult(run_id=ctx.run_id), [], [], None, labels_cfg, splits_cfg, now,
                error=f"{type(exc).__name__}: {exc}", exit_code=EXIT_ERROR,
            )  # fmt: skip
            raise
        if own_lock:
            acquired = lock.acquire(ctx.run_id, stale_after=ctx.settings.env.run_lock.stale_after)
        else:
            lock.require(ctx.run_id)
            acquired = False
        try:
            with task_scope(ctx, "gold") as detail:
                result = _run(
                    ctx,
                    labels_cfg,
                    splits_cfg,
                    features_cfg,
                    silver_cfg,
                    v,
                    now,
                    checks_cfg,
                    checks_mode,
                )
                # run_log marks the step failed when n_failures is non-zero
                detail.update(rows=result.rows, n_failures=len(result.failures))
                return result
        finally:
            if acquired:
                lock.release(ctx.run_id)


def _parquet(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_parquet(buf, compression="zstd")
    return buf.getvalue()


def _read(ctx: Context, key: str) -> pl.DataFrame:
    if not ctx.object_store.exists(key):
        raise GoldCheckError(f"missing silver input: {key}")
    with ctx.object_store.open_read(key) as f:
        return pl.read_parquet(f)


def _run(
    ctx: Context,
    labels_cfg: LabelsConfig,
    splits_cfg: SplitsConfig,
    features_cfg: FeaturesConfig,
    silver_cfg: SilverConfig,
    v: str | None,
    now: datetime,
    checks_cfg: GoldChecksConfig | None,
    checks_mode: CheckMode,
) -> GoldResult:
    result = GoldResult(run_id=ctx.run_id)
    published: list[str] = []
    stale: list[str] = []
    not_current: list[str] | None = None
    try:
        sink = ParquetTableSink(ctx.object_store, prefix="silver")
        published = published_vintages(sink)
        result.v = resolve_v(
            published,
            v,
            splits_cfg.spine_start,
            vintage_start=ctx.settings.sources.scope.vintage_start,
            run_month=now.strftime("%Y-%m"),
        )
        not_current = stale_silver(ctx, sink, silver_cfg)
        if not_current:
            raise GoldCheckError(
                f"silver is not current for {len(not_current)} partitions (rerun silver): "
                + ", ".join(not_current[:10])
            )
        result.v_labels, stale = label_vintage(
            ctx.metadata.read("vintage_flags", {"flag": STALE_REFRESH}), published, result.v
        )
        silver = {n: _read(ctx, f"silver/{n}/part-0.parquet") for n in SILVER_INPUTS}
        spine = build_spine(
            silver["facility_universe"],
            published_vintages=published,
            spine_start=splits_cfg.spine_start,
            v=result.v,
        )
        labels = build_labels(
            spine,
            ledger_citations=events_published_by(silver["ledger_citations"], result.v_labels),
            ledger_penalties=events_published_by(silver["ledger_penalties"], result.v_labels),
            facility_presence=silver["facility_presence"],
            cfg=labels_cfg,
            v=result.v_labels,
        )
        # Splits are measured from the label vintage, like maturity, so score rows are the immature ones.
        labels = add_splits(labels, result.v_labels, labels_cfg, splits_cfg)
        result.split_windows = label_windows(result.v_labels, labels_cfg, splits_cfg)
        if not splits_cfg.required_labels:  # never silent: also in the run manifest (split_gate)
            log.warning("split gate disabled: no required labels")
        problems = training_gate_failures(
            labels, splits_cfg.required_labels, result.split_windows, splits_cfg.spine_start
        )
        if problems:  # spec §9.5: gold refuses to publish
            raise GoldCheckError("; ".join(problems) + " (spec §9.5, §14 #10)")
        # Features read silver only through the reader, which refuses anything after V (spec §8, §11.3).
        reader = FeatureReader.from_store(ctx.object_store, published=published, limit=result.v)
        features = {
            f: build_family(f, reader, spine, features_cfg) for f in FAMILY_ORDER if f in FAMILIES
        }
        dataset = assemble(spine, features, labels)
        tables = {"spine": spine, "labels": labels}
        for family, df in features.items():
            tables |= {f"features_{family}/t={t}": p for t, p in by_t(df).items()}
        tables |= {f"{DATASET}/t={t}": p for t, p in by_t(dataset).items()}
        tables[MERGED] = dataset.sort("t", "ccn")  # every month, rebuilt in full each run
        staged = _stage(ctx, tables)
        result.rows = {"spine": spine.height, "labels": labels.height}
        result.rows |= {f"features_{f}": df.height for f, df in features.items()}
        result.rows[DATASET] = dataset.height
        result.outputs = {n: hashlib.sha256(b).hexdigest() for n, b in staged.items()}
        if checks_cfg is not None:
            _verify(ctx, result, dataset, silver, labels_cfg, splits_cfg, checks_cfg, checks_mode)
        manifest = dataset_manifest(
            meta=ctx.metadata,
            v=result.v,
            v_labels=result.v_labels,
            partition_sha256={
                n: s for n, s in result.outputs.items() if n.startswith(f"{DATASET}/")
            },
            merged_sha256=result.outputs[MERGED],
            families=list(features),
            labels=labels,
            labels_cfg=labels_cfg,
            splits_cfg=splits_cfg,
            built_at=now,
            verified=result.verified,
        )
        _put_json(ctx, f"gold/_staging/run={ctx.run_id}/{MANIFEST_NAME}", manifest)
        _promote(ctx, staged, result, {f"gold/{MANIFEST_NAME}": manifest})
        result.promoted = True
    except GoldCheckError as exc:
        result.failures.append(str(exc))
    except Exception as exc:  # record the run with the CLI's exit code (3 or 1), then let it fail
        result.manifest_key = _write_manifest(
            ctx, result, published, stale, not_current, labels_cfg, splits_cfg, now,
            error=f"{type(exc).__name__}: {exc}",
            exit_code=EXIT_CONFIG if isinstance(exc, ConfigError) else EXIT_ERROR,
        )  # fmt: skip
        raise
    result.manifest_key = _write_manifest(
        ctx, result, published, stale, not_current, labels_cfg, splits_cfg, now
    )
    return result


def _verify(
    ctx: Context,
    result: GoldResult,
    dataset: pl.DataFrame,
    silver: dict[str, pl.DataFrame],
    labels_cfg: LabelsConfig,
    splits_cfg: SplitsConfig,
    checks_cfg: GoldChecksConfig,
    checks_mode: CheckMode,
) -> None:
    """The spec §11 gate on the staged dataset: writes reports/step10/run=<id>/ and sets ``result.verified``. In
    enforce mode a failed blocking check raises GoldCheckError, so nothing is promoted."""
    if checks_cfg.prior is not None:
        silver = silver | {"ledger_surveys": _read(ctx, "silver/ledger_surveys/part-0.parquet")}
    ver = verify_gold(
        dataset,
        v_labels=result.v_labels,
        labels_cfg=labels_cfg,
        splits_cfg=splits_cfg,
        registry=load_feature_registry(),
        silver=silver,
        cfg=checks_cfg,
    )
    folder = f"reports/step10/run={ctx.run_id}"
    files = report_files(
        ver, run_id=ctx.run_id, v=result.v, v_labels=result.v_labels, mode=checks_mode
    )
    for name, data in files.items():
        ctx.object_store.put_bytes(
            f"{folder}/{name}", data, overwrite=True
        )  # a retry rewrites its report
    result.verified = ver.passed
    result.verification = ver.summary() | {"mode": checks_mode, "report": f"{folder}/{REPORT}"}
    if not ver.passed:
        log.warning("gold verification failed (%s mode): %s", checks_mode, "; ".join(ver.failures))
        if checks_mode == "enforce":
            raise GoldCheckError(
                f"verification failed, see {folder}/{REPORT}: " + "; ".join(ver.failures)
            )


def _stage(ctx: Context, tables: dict[str, pl.DataFrame]) -> dict[str, bytes]:
    """Write to gold/_staging/run=<id>/, read back and check there; returns the checked bytes."""
    staged: dict[str, bytes] = {}
    for name, df in tables.items():
        data = staged[name] = _parquet(df)
        ctx.object_store.put_bytes(_staging_key(ctx, name), data, overwrite=True)
    back = {n: _read(ctx, _staging_key(ctx, n)) for n in tables}
    spine, labels = back["spine"], back["labels"]
    if spine.select("ccn", "t").is_duplicated().any():
        raise GoldCheckError("staged spine: (ccn, t) is not unique")
    if not labels.select("ccn", "t").equals(spine.select("ccn", "t")):
        raise GoldCheckError("staged labels: not exactly the spine's rows, in the spine's order")
    null_splits = [c for c in labels.columns if c.startswith("split_") and labels[c].null_count()]
    if null_splits:  # every row has a split (spec §9.5); rows_per_split would drop a null
        raise GoldCheckError(f"staged labels: null values in {null_splits}")
    # Partitioned outputs (<table>/t=YYYY-MM): each holds exactly the spine's rows of its month.
    spine_by_t = {t: p.select("ccn", "t") for t, p in by_t(spine).items()}
    for name, df in back.items():
        if "/t=" not in name:
            continue
        t = name.rsplit("/t=", 1)[1]
        if t not in spine_by_t or not df.select("ccn", "t").equals(spine_by_t[t]):
            raise GoldCheckError(f"staged {name}: not exactly the spine's rows of {t}")
    partitioned = {n.rsplit("/t=", 1)[0] for n in back if "/t=" in n}
    for table in partitioned:
        months = {n.rsplit("/t=", 1)[1] for n in back if n.startswith(f"{table}/t=")}
        if months != set(spine_by_t):
            raise GoldCheckError(f"staged {table}: months differ from the spine's")
    return staged


def _file(name: str) -> str:
    """Where an output's parquet lives under gold/: ``<name>/part-0.parquet``, or ``<name>`` for MERGED."""
    return name if name.endswith(".parquet") else f"{name}/part-0.parquet"


def _staging_key(ctx: Context, name: str) -> str:
    return f"gold/_staging/run={ctx.run_id}/{_file(name)}"


def _put_json(ctx: Context, key: str, doc: dict[str, Any]) -> None:
    ctx.object_store.put_bytes(
        key, json.dumps(doc, indent=2, sort_keys=True).encode("utf-8"), overwrite=True
    )


def _promote(
    ctx: Context,
    staged: dict[str, bytes],
    result: GoldResult,
    documents: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Copy the checked files (and JSON documents) to gold/ as one unit for readers: see read_current_gold.

    A partition of an earlier run that this run did not build (e.g. a month after an earlier ``--v``) stays on
    disk; readers take the partitions that ``gold/_current.json`` lists."""
    _put_json(ctx, CURRENT_KEY, {"state": "promoting", "run_id": ctx.run_id})
    for name, data in staged.items():
        ctx.object_store.put_bytes(f"gold/{_file(name)}", data, overwrite=True)
    for key, doc in (documents or {}).items():
        _put_json(ctx, key, doc)
    _put_json(
        ctx,
        CURRENT_KEY,
        {"state": "current", "run_id": ctx.run_id, "v": result.v, "v_labels": result.v_labels,
         "verified": result.verified,
         "sha256": result.outputs},
    )  # fmt: skip


def read_current_gold(store: ObjectStore) -> dict[str, Any]:
    """The run gold/ holds, after checking that its files are exactly that run's (sha256). Downstream readers
    (features, assembly, the verification gate) call this before reading gold/spine or gold/labels; it fails
    (GoldCheckError) when no run finished promoting, or a later write left the files out of step."""
    if not store.exists(CURRENT_KEY):
        raise GoldCheckError(f"{CURRENT_KEY} is missing: run precursor-pipeline gold")
    with store.open_read(CURRENT_KEY) as f:
        current: dict[str, Any] = json.loads(f.read())
    if current.get("state") != "current":
        raise GoldCheckError(
            f"gold/ is not current: run {current.get('run_id')} did not finish promoting; rerun gold"
        )
    for name, sha in current["sha256"].items():
        with store.open_read(f"gold/{_file(name)}") as f:
            if hashlib.sha256(f.read()).hexdigest() != sha:
                raise GoldCheckError(f"gold/{name} does not match {CURRENT_KEY}; rerun gold")
    return current


def _write_manifest(
    ctx: Context,
    result: GoldResult,
    published: list[str],
    stale: list[str],
    not_current: list[str] | None,
    labels_cfg: LabelsConfig,
    splits_cfg: SplitsConfig,
    now: datetime,
    error: str | None = None,
    exit_code: int | None = None,
) -> str:
    """One JSON per run under metadata/gold/. The timestamp in the name means a retry never overwrites it.
    ``exit_code``: the CLI's when the run raises (default: the result's)."""
    manifest = {
        "run_id": ctx.run_id,
        "started_at": ctx.started_at,
        "finished_at": now.isoformat(timespec="seconds"),
        "exit_code": result.exit_code if exit_code is None else exit_code,
        "v": result.v,
        "v_labels": result.v_labels,
        "stale_refresh_skipped": stale,
        "split_windows": result.split_windows,
        "split_gate": {
            "required_labels": splits_cfg.required_labels,
            "enabled": bool(splits_cfg.required_labels),
        },
        CHECK_NAME: {  # null when the run stopped before the check
            "passed": None if not_current is None else not not_current,
            "missing": not_current or [],
        },
        "published_vintages": {
            "n": len(published),
            "first": published[0] if published else None,
            "last": published[-1] if published else None,
        },
        "configs": {
            "labels": labels_cfg.model_dump(mode="json"),
            "splits": splits_cfg.model_dump(mode="json"),
        },
        "rows": result.rows,
        "outputs_sha256": result.outputs,
        "promoted": result.promoted,
        "verified": result.verified,
        "verification": result.verification or None,  # null: the gate did not run
        "error": error,
        "failures": result.failures,
    }
    stamp = datetime.now(
        UTC
    )  # the real clock, to the microsecond: a retry in the same second cannot collide
    key = f"metadata/gold/run_date={stamp:%Y-%m-%d}/gold_run_{ctx.run_id}_{stamp:%Y%m%dT%H%M%S%fZ}.json"
    ctx.object_store.put_bytes(key, json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"))
    return key
