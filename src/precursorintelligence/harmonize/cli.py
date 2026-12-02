"""Command line entry point: ``precursor-pipeline`` (or ``python -m precursorintelligence.harmonize``).

One command per DAG task (docs/DATA_PIPELINE_SPEC.md §15.3), all sharing the DAG run's --run-id:
  precursor-pipeline bronze --run-id R
  precursor-pipeline silver --run-id R     (last stdout line: JSON list of new headers, for the alert)
  precursor-pipeline validate --layer silver --run-id R   (read-only data checks; validation/cli.py)
  precursor-pipeline check-release --run-id R   (the hourly release check; last stdout line: JSON decision)
  precursor-pipeline mirror-metadata --run-id R   (the metadata store's copy in BigQuery, at the end of each DAG run)
  precursor-pipeline ml prepare --run-id R   (the ML tasks: training/cli.py, docs/ML_PIPELINE_SPEC.md §15.3)
  precursor-pipeline agents build-corpus   (the agents' batch steps: agents/cli.py, docs/AGENTS_PLAN.md)
  precursor-pipeline agents build-evidence --v YYYY-MM   (the agents' evidence: agents/cli.py, AGENTS_PLAN.md E2)

Exit codes follow the pipeline contract: 0 ok, 1 error (retried), 2 data or validation failure,
3 config or usage error. The DAG fails 2 and 3 without retry.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import requests
import typer

from ..agents.cli import agents_app
from ..bias.cli import bias_report
from ..common.config import ConfigError
from ..common.io.run_lock import RunLockHeldError, RunLockNotHeldError
from ..gold.cli import gold, snapshot_gold_command, verify_gold_command
from ..ingestion.cli import ENV_FILE_OPT, ENV_OPT, RUN_ID_OPT, _init, _ship_log
from ..ingestion.context import build_context
from ..ingestion.http import DownloadValidationError, RetryableHTTPError, UnsafeUrlError
from ..ingestion.pipeline import EXIT_CONFIG, EXIT_ERROR, EXIT_OK, EXIT_VALIDATION
from ..ingestion.release_check import ReleaseCheckError, run_release_check
from ..ingestion.sources.base import CatalogContractError
from ..training.cli import ml_app
from ..validation.cli import validate
from .columns import load_silver_config
from .pipeline import run_bronze
from .silver_pipeline import CHECK_NAME, run_silver
from .verify import verify_bronze

# CMS unreachable or answering in an unexpected shape: exit 1, so the DAG retries and then alerts (spec §2.0)
RELEASE_CHECK_ERRORS = (
    requests.RequestException,
    RetryableHTTPError,
    DownloadValidationError,
    UnsafeUrlError,
    CatalogContractError,
    ReleaseCheckError,
)

app = typer.Typer(
    add_completion=False,
    help="Precursor Intelligence pipeline nodes after ingestion (bronze, then silver and gold)",
)
app.command()(gold)  # the gold node; its code lives in src/precursorintelligence/gold/
# copy the published gold out for DVC (docs/runbooks/gold-snapshot.md)
app.command("snapshot-gold")(snapshot_gold_command)
# the verification checks (data spec §11) on the published gold, read-only
app.command("verify-gold")(verify_gold_command)
# data bias slicing on gold (src/precursorintelligence/bias/)
app.command("bias-report")(bias_report)
# schema and drift checks of silver or gold; src/precursorintelligence/validation/
app.command()(validate)
# the ML pipeline's tasks (docs/ML_PIPELINE_SPEC.md §15.3); src/precursorintelligence/training/cli.py
app.add_typer(ml_app, name="ml")
# the agents' batch steps (docs/AGENTS_PLAN.md); src/precursorintelligence/agents/cli.py
app.add_typer(agents_app, name="agents")


@app.callback()
def root() -> None:
    """Keeps `bronze` a named sub-command, as silver and gold will be (a lone command would collapse)."""


@app.command()
def bronze(
    run_id: str | None = RUN_ID_OPT,
    env: str = ENV_OPT,
    env_file: Path | None = ENV_FILE_OPT,
    log_level: str | None = typer.Option(None, help="override the configured log level"),
    verify: bool = typer.Option(
        False,
        help="read-only: report what bronze holds against the inventory (no lock, nothing written)",
    ),
) -> None:
    """Load every selected CMS file into lossless all-text bronze Parquet (spec §3.1)."""
    orchestrated = run_id is not None
    settings, run_id, log_file = _init(env, env_file, log_level, run_id, label="bronze")
    ctx = build_context(settings, run_id=run_id)
    if verify:
        report = verify_bronze(ctx)
        typer.echo(report.render())
        raise typer.Exit(EXIT_OK if report.ok else EXIT_VALIDATION)
    try:
        res = run_bronze(ctx, own_lock=not orchestrated)
    except RunLockHeldError as exc:  # another run is busy: retry later
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(EXIT_ERROR) from None
    except RunLockNotHeldError as exc:  # DAG wiring: the lock task never ran
        typer.echo(f"config error: {exc}", err=True)
        raise typer.Exit(EXIT_CONFIG) from None
    finally:
        _ship_log(ctx, log_file, node="bronze")
    counts = Counter(f.status for f in res.files)
    summary = " ".join(
        f"{status}={counts[status]}" for status in ("loaded", "reloaded", "failed", "skipped")
    )
    typer.echo(f"run {res.run_id}: {summary} stale_refresh={res.stale_vintages}")
    typer.echo(f"  manifest: {res.manifest_key}")
    if res.failures:
        typer.echo(f"{len(res.failures)} failures:", err=True)
        for f in res.failures[:20]:
            typer.echo(f"  - {f}", err=True)
        raise typer.Exit(res.exit_code)


@app.command()
def silver(
    run_id: str | None = RUN_ID_OPT,
    env: str = ENV_OPT,
    env_file: Path | None = ENV_FILE_OPT,
    log_level: str | None = typer.Option(None, help="override the configured log level"),
    calibrate: bool = typer.Option(
        False,
        "--calibrate/--no-calibrate",
        help="also write the Checkpoint 3-4 proposals (posting lag, QM selection); backfill or on demand",
    ),
) -> None:
    """Harmonise bronze into typed silver tables, build the ledgers and universe tables, and write the
    Checkpoint 2 report (spec §3.2-§6); with --calibrate also the Checkpoint 3-4 proposals."""
    orchestrated = run_id is not None
    settings, run_id, log_file = _init(env, env_file, log_level, run_id, label="silver")
    ctx = build_context(settings, run_id=run_id)
    try:
        cfg = load_silver_config()
        res = run_silver(ctx, own_lock=not orchestrated, cfg=cfg, calibrate=calibrate)
    except ConfigError as exc:
        typer.echo(f"config error: {exc}", err=True)
        raise typer.Exit(EXIT_CONFIG) from None
    except RunLockHeldError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(EXIT_ERROR) from None
    except RunLockNotHeldError as exc:
        typer.echo(f"config error: {exc}", err=True)
        raise typer.Exit(EXIT_CONFIG) from None
    finally:
        _ship_log(ctx, log_file, node="silver")
    counts = Counter(p.status for p in res.partitions)
    summary = " ".join(f"{s}={counts[s]}" for s in ("built", "failed", "skipped"))
    typer.echo(
        f"run {res.run_id}: {summary} citation_lookup_versions={res.lookup_versions} "
        f"{CHECK_NAME}={'ok' if not res.missing else len(res.missing)}"
    )
    for name, rows in res.tables.items():
        typer.echo(f"  {name}: {rows} rows")
    typer.echo(
        f"  report: {', '.join(k for k in res.report_keys if '/latest/' in k and k.endswith('.md'))}"
    )
    typer.echo(f"  manifest: {res.manifest_key}")
    # partitions this run built without headers the column map doesn't know (spec §3.2); the DAG emails them
    typer.echo(json.dumps(res.new_headers))
    if res.failures:
        typer.echo(f"{len(res.failures)} failures:", err=True)
        for f in res.failures[:20]:
            typer.echo(f"  - {f}", err=True)
        raise typer.Exit(res.exit_code)


@app.command("check-release")
def check_release(
    run_id: str | None = RUN_ID_OPT,
    env: str = ENV_OPT,
    env_file: Path | None = ENV_FILE_OPT,
    log_level: str | None = typer.Option(None, help="override the configured log level"),
) -> None:
    """Decide whether the pipeline should run: READY, RESUME or CHANGED proceed; PARTIAL, BUSY, BLOCKED and
    NO_CHANGE skip (spec §2.0). Read-only apart from the decision row in vintage_registry, written only with
    --run-id (the DAG task), so a check by hand never counts as a proceed. Last stdout line: the decision as
    JSON. Exit 1 when CMS can't be read as expected (the DAG retries)."""
    record = run_id is not None
    settings, run_id, _ = _init(env, env_file, log_level, run_id, label="check_release")
    ctx = build_context(settings, run_id=run_id)
    try:
        out = run_release_check(ctx, record=record)
    except RELEASE_CHECK_ERRORS as exc:
        typer.echo(f"error: {exc.__class__.__name__}: {exc}", err=True)
        raise typer.Exit(EXIT_ERROR) from None
    # No log shipping (unlike the nodes): it runs hourly, and the Airflow task log already holds the output.
    typer.echo(f"check_release: {out['decision']}: {out['reason']}")
    typer.echo(json.dumps(out, sort_keys=True))


@app.command("mirror-metadata")
def mirror_metadata_command(
    run_id: str | None = RUN_ID_OPT,
    env: str = ENV_OPT,
    env_file: Path | None = ENV_FILE_OPT,
    log_level: str | None = typer.Option(None, help="override the configured log level"),
) -> None:
    """Copy the metadata store to BigQuery (spec §0.6, §15.3): every table but run_lock, each replaced whole and on
    its own. Only an env with a bigquery block mirrors (the VM); elsewhere it does nothing. Exit 1 when BigQuery
    failed for a table (the DAG retries: a full replace is idempotent), 2 when it holds other rows than the store or
    a row holds a value JSON can't encode. Last stdout line: the rows per table as JSON."""
    from ..common.io.metadata_mirror import MirrorError, mirror_metadata
    from ..serving.bigquery import make_client

    settings, run_id, _ = _init(env, env_file, log_level, run_id, label="mirror_metadata")
    bq = settings.env.bigquery
    if bq is None:
        typer.echo("mirror_metadata: this env has no bigquery block: nothing to mirror")
        typer.echo(json.dumps({"dataset": None, "tables": {}}, sort_keys=True))
        return
    ctx = build_context(settings, run_id=run_id)
    dataset = f"{bq.project}.{bq.meta_dataset}"
    try:
        tables = mirror_metadata(ctx.metadata, bq, make_client(bq))
    except MirrorError as exc:
        for table, why in exc.failures.items():
            typer.echo(f"failed: {table}: {why}", err=True)
        typer.echo(
            f"mirror_metadata: {len(exc.loaded)} tables mirrored, {len(exc.failures)} failed",
            err=True,
        )
        raise typer.Exit(EXIT_ERROR if exc.retryable else EXIT_VALIDATION) from None
    typer.echo(f"mirror_metadata: {len(tables)} tables, {sum(tables.values())} rows into {dataset}")
    typer.echo(json.dumps({"dataset": dataset, "tables": tables}, sort_keys=True))


def main() -> None:
    """Console entry point. Click reports bad flags with exit code 2, which here means a data problem,
    so usage errors are mapped to the config code (3) instead."""
    try:
        code = app(standalone_mode=False)
    except typer.TyperException as exc:
        show = getattr(exc, "show", None)
        if callable(show):
            show()
        code = getattr(exc, "exit_code", EXIT_ERROR)
        code = EXIT_CONFIG if code == 2 else code
    except typer.Abort:
        code = EXIT_ERROR
    sys.exit(code if isinstance(code, int) else 0)


if __name__ == "__main__":  # pragma: no cover
    main()
