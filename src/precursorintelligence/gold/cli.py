"""The ``gold`` sub-command of ``precursor-pipeline`` (registered in harmonize/cli.py; spec §15.3).

  precursor-pipeline gold --run-id R        # DAG task: the run must hold the data_pipeline lock
  precursor-pipeline gold                   # local run: takes and releases the lock itself
  precursor-pipeline gold --v 2025-07       # an earlier published V (events first seen after it are ignored)
  precursor-pipeline gold --splits-config data/toy/splits.yaml   # split settings from another file
  precursor-pipeline gold --checks report   # a failed verification check still promotes, as verified=false
  precursor-pipeline verify-gold --out DIR  # the verification checks on the published gold, read-only
  precursor-pipeline snapshot-gold          # copy the published gold to <repo>/snapshots/gold_real for `dvc add`

Exit codes: 0 ok, 1 error (retried, e.g. another run holds the lock), 2 data or gate failure (gold/ not promoted),
3 config or usage error (e.g. a bad --v).
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import polars as pl
import typer

from ..common.config import (
    ConfigError,
    load_feature_registry,
    load_gold_checks_config,
    load_labels_config,
    load_splits_config,
    project_root,
)
from ..common.io.registry import build_object_store
from ..common.io.run_lock import RunLockHeldError, RunLockNotHeldError
from ..ingestion.cli import ENV_FILE_OPT, ENV_OPT, RUN_ID_OPT, _init, _ship_log
from ..ingestion.context import build_context
from ..ingestion.pipeline import EXIT_CONFIG, EXIT_ERROR, EXIT_VALIDATION
from . import GoldCheckError
from .build import CheckMode, read_current_gold, run_gold
from .dataset import MANIFEST_NAME, MERGED, settings_sha256
from .snapshot import DIRTY, UNVERIFIED, snapshot_gold
from .verify import REPORT, VERIFIED_SILVER, report_files, verify_gold

SPLITS_OPT = typer.Option(
    None,
    "--splits-config",
    help="split settings file (test_months, calib_months, required_labels, spine_start); "
    "default: configs/splits.yaml",
)
CHECKS_CONFIG_OPT = typer.Option(
    None,
    "--checks-config",
    help="verification thresholds (spec §11); default: configs/gold_checks.yaml",
)
V_OPT = typer.Option(
    None,
    "--v",
    help="V, the latest vintage to build up to (YYYY-MM, a published month); default: the latest in silver. "
    "Events first seen after V are ignored, but severity, CMS removals and facility exits stay as of the latest "
    "silver",
)


def gold(
    run_id: str | None = RUN_ID_OPT,
    env: str = ENV_OPT,
    env_file: Path | None = ENV_FILE_OPT,
    log_level: str | None = typer.Option(None, help="override the configured log level"),
    v: str | None = V_OPT,
    splits_config: Path | None = SPLITS_OPT,
    checks_config: Path | None = CHECKS_CONFIG_OPT,
    checks: str = typer.Option(
        "enforce",
        "--checks",
        help="enforce: a failed verification check stops the run (exit 2, gold/ untouched); report: promote "
        "anyway, as verified=false (the report is in reports/step10/ either way)",
    ),
) -> None:
    """Build gold/spine and gold/labels from silver, checked in gold/_staging first (spec §7, §9, §11)."""
    orchestrated = run_id is not None
    settings, run_id, log_file = _init(env, env_file, log_level, run_id, label="gold")
    ctx = build_context(settings, run_id=run_id)
    try:
        if checks not in ("enforce", "report"):
            raise ConfigError(f"--checks must be enforce or report, got {checks!r}")
        mode: CheckMode = "enforce" if checks == "enforce" else "report"
        res = run_gold(
            ctx,
            labels_cfg=load_labels_config(),
            splits_cfg=load_splits_config(splits_config),
            v=v,
            own_lock=not orchestrated,
            checks_cfg=load_gold_checks_config(checks_config),
            checks_mode=mode,
        )
    except ConfigError as exc:
        typer.echo(f"config error: {exc}", err=True)
        raise typer.Exit(EXIT_CONFIG) from None
    except RunLockHeldError as exc:  # another run is busy: retry later
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(EXIT_ERROR) from None
    except RunLockNotHeldError as exc:  # DAG wiring: the lock task never ran
        typer.echo(f"config error: {exc}", err=True)
        raise typer.Exit(EXIT_CONFIG) from None
    finally:
        _ship_log(ctx, log_file, node="gold")
    typer.echo(f"run {res.run_id}: V={res.v or '-'} labels measured from {res.v_labels or '-'}")
    for name, rows in res.rows.items():
        typer.echo(f"  gold/{name}: {rows} rows")
    typer.echo(f"  manifest: {res.manifest_key}")
    if res.verification:
        typer.echo(f"  verified={res.verified}: {res.verification['report']}")
        for flag in res.verification["flags"]:
            typer.echo(f"  flag: {flag}")
    if res.failures:
        typer.echo("gold check failed, gold/ left unchanged:", err=True)
        for f in res.failures:
            typer.echo(f"  - {f}", err=True)
        raise typer.Exit(res.exit_code)


def verify_gold_command(
    out: Path = typer.Option(
        ..., "--out", help="folder for the report (created; files in it are replaced)"
    ),
    splits_config: Path | None = SPLITS_OPT,
    checks_config: Path | None = CHECKS_CONFIG_OPT,
    env: str = ENV_OPT,
    env_file: Path | None = ENV_FILE_OPT,
    log_level: str | None = typer.Option(None, help="override the configured log level"),
) -> None:
    """Run the verification checks (spec §11) on the published gold and write the report to a local folder.

    Read-only: it reads gold through gold/_current.json (sha256-checked) and the silver ledgers, opens only the
    object store, and changes nothing in it, so it never marks a gold verified (a gold run does). Exit 0 when every
    blocking check passes, 2 when one fails, 3 when the label or split settings differ from the gold's.
    """
    settings, _, _ = _init(env, env_file, log_level, None, label="verify")
    store = build_object_store(settings)
    try:
        labels_cfg, splits_cfg = load_labels_config(), load_splits_config(splits_config)
        current = read_current_gold(store)
        with store.open_read(f"gold/{MANIFEST_NAME}") as f:
            manifest = json.loads(f.read())
        for name, cfg in (("labels.yaml", labels_cfg), ("splits.yaml", splits_cfg)):
            if manifest["config_sha256"].get(name) != settings_sha256(cfg):
                raise ConfigError(
                    f"gold run {current['run_id']} was built with other {name} settings"
                )
        with store.open_read(f"gold/{MERGED}") as f:
            dataset = pl.read_parquet(io.BytesIO(f.read()))
        checks_cfg = load_gold_checks_config(checks_config)
        names = [*VERIFIED_SILVER, *(["ledger_surveys"] if checks_cfg.prior else [])]
        silver = {}
        for name in names:
            with store.open_read(f"silver/{name}/part-0.parquet") as f:
                silver[name] = pl.read_parquet(io.BytesIO(f.read()))
        ver = verify_gold(
            dataset,
            v_labels=current["v_labels"],
            labels_cfg=labels_cfg,
            splits_cfg=splits_cfg,
            registry=load_feature_registry(),
            silver=silver,
            cfg=checks_cfg,
        )
    except ConfigError as exc:
        typer.echo(f"config error: {exc}", err=True)
        raise typer.Exit(EXIT_CONFIG) from None
    except GoldCheckError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(EXIT_VALIDATION) from None
    out.mkdir(parents=True, exist_ok=True)
    files = report_files(
        ver,
        run_id=current["run_id"],
        v=current["v"],
        v_labels=current["v_labels"],
        mode="read-only",
    )
    for name, data in files.items():
        (out / name).write_bytes(data)
    typer.echo(
        f"gold run {current['run_id']} (V={current['v']}): {'PASSED' if ver.passed else 'FAILED'}"
    )
    for line in ver.failures:
        typer.echo(f"  FAIL {line}", err=True)
    for line in ver.flags:
        typer.echo(f"  flag {line}")
    typer.echo(f"  report: {out / REPORT}")
    if not ver.passed:
        raise typer.Exit(EXIT_VALIDATION)


def snapshot_gold_command(
    out: Path | None = typer.Option(
        None,
        "--out",
        help="folder to write (default: snapshots/gold_real under the repo root); replaced if it holds an earlier "
        "snapshot",
    ),
    allow_unverified: bool = typer.Option(
        False,
        "--allow-unverified",
        help="also snapshot a gold whose manifest says verified=false (the tag then ends in -unverified)",
    ),
    allow_dirty: bool = typer.Option(
        False,
        "--allow-dirty",
        help="also snapshot a gold built from a dirty working tree (the tag then ends in -dirty)",
    ),
    env: str = ENV_OPT,
    env_file: Path | None = ENV_FILE_OPT,
    log_level: str | None = typer.Option(None, help="override the configured log level"),
) -> None:
    """Copy the published gold (merged dataset file, manifest, _current.json) into a folder for `dvc add`.

    Reads gold through gold/_current.json (sha256-checked) and writes nothing when it refuses. It opens only the
    object store, never the metadata store, and does not run dvc or git: it prints the tag and the commands
    (docs/runbooks/gold-snapshot.md).
    """
    settings, _, _ = _init(env, env_file, log_level, None, label="snapshot")
    root = project_root()
    out = out or root / "snapshots" / "gold_real"
    try:
        snap = snapshot_gold(
            build_object_store(settings),
            out,
            allow_unverified=allow_unverified,
            allow_dirty=allow_dirty,
        )
    except ConfigError as exc:
        typer.echo(f"config error: {exc}", err=True)
        raise typer.Exit(EXIT_CONFIG) from None
    except GoldCheckError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(EXIT_VALIDATION) from None
    shown = (
        out.resolve().relative_to(root.resolve())
        if out.resolve().is_relative_to(root.resolve())
        else out
    )
    typer.echo(
        f"snapshot of gold run {snap.run_id}: V={snap.v}, dataset_version={snap.dataset_version}, {snap.rows} rows"
    )
    typer.echo(
        f"  verified={snap.verified} git_commit={snap.git_commit or '-'} git_dirty="
        f"{'unknown' if snap.git_dirty is None else snap.git_dirty}"
    )
    typer.echo(f"  wrote {snap.out_dir} ({len(snap.files)} files, {snap.size_bytes / 1e6:.1f} MB)")
    for suffix, what in (
        (UNVERIFIED, "an unverified gold"),
        (DIRTY, "a gold built from a dirty tree"),
    ):
        if suffix in snap.tag:
            typer.echo(f"  WARNING: {what}. Say so in the commit message and the PR.", err=True)
    typer.echo(f"  tag: {snap.tag}")
    typer.echo("next, from the repo root:")
    typer.echo(f"  uv run dvc add {shown}")
    typer.echo(f"  git add {shown}.dvc {shown.parent / '.gitignore'}")
    typer.echo(f'  git commit -m "Snapshot gold V{snap.v} ({snap.tag})"')
    typer.echo(
        "  uv run dvc push        # before the PR is merged, then check `dvc pull` on a fresh clone"
    )
    typer.echo(
        f"  after the squash merge: git tag {snap.tag} <merge commit of the PR> && git push origin {snap.tag}"
    )
