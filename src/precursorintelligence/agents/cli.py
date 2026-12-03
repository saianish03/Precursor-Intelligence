"""``precursor-pipeline agents ...``: the agents' batch steps (docs/AGENTS_PLAN.md §1, L10).

  precursor-pipeline agents build-corpus                 the Retriever's corpus from silver (G1), agents/corpus/<version>/
  precursor-pipeline agents build-evidence [--v YYYY-MM]  the month's evidence (E2), agents/evidence/v=YYYY-MM/
                                                          (default: the newest month whose scores were published)
  precursor-pipeline agents prebuild-briefs               Agent 1's overview briefs of the demo book and the month's
                                                          riskiest, into the answer cache (L11)

Exit codes follow the pipeline contract: 0 ok, 1 error (retried), 2 data failure (an input is missing or malformed),
3 config or usage error.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer

from ..common.config import ConfigError, load_agents_config, load_ml_config
from ..common.io.registry import build_object_store
from ..ingestion.cli import ENV_FILE_OPT, ENV_OPT, RUN_ID_OPT, _init
from ..ingestion.pipeline import EXIT_CONFIG, EXIT_ERROR, EXIT_VALIDATION
from ..training.cli import LOG_LEVEL_OPT, ML_CONFIG_OPT, _run_task
from .corpus import DEFAULT_PREFIX, CorpusError, build_corpus

agents_app = typer.Typer(
    add_completion=False,
    help="The agents' batch steps: build the Retriever's corpus and the month's evidence, and pre-build the month's "
    "briefs (docs/AGENTS_PLAN.md)",
    no_args_is_help=True,
)


@agents_app.command("build-corpus")
def build_corpus_command(
    prefix: str = typer.Option(
        DEFAULT_PREFIX,
        help="where the corpus goes in the object store; _current.json is written last",
    ),
    env: str = ENV_OPT,
    env_file: Path | None = ENV_FILE_OPT,
    log_level: str | None = typer.Option(None, help="override the configured log level"),
) -> None:
    """Build the Regulatory Evidence Retriever's corpus from silver citation_lookup_versions.

    The same input gives the same version and the same passage IDs; re-running it writes only the pointer. It opens
    only the object store, never the metadata store.
    """
    settings, _, _ = _init(env, env_file, log_level, None, label="build-corpus")
    try:
        res = build_corpus(build_object_store(settings), prefix=prefix)
    except ConfigError as exc:
        typer.echo(f"config error: {exc}", err=True)
        raise typer.Exit(EXIT_CONFIG) from None
    except CorpusError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(EXIT_VALIDATION) from None
    state = "built" if res.written else "unchanged (already published)"
    typer.echo(
        f"corpus {res.version}: {res.passages} passages, {state}; {res.prefix}_current.json points at it"
    )


@agents_app.command("build-evidence")
def build_evidence(
    v: str | None = typer.Option(
        None,
        "--v",
        help="the score month, YYYY-MM (default: the newest month whose scores ml_runs records as published)",
    ),
    run_id: str | None = RUN_ID_OPT,
    env: str = ENV_OPT,
    env_file: Path | None = ENV_FILE_OPT,
    log_level: str | None = LOG_LEVEL_OPT,
    ml_config: Path | None = ML_CONFIG_OPT,
    agents_config: Path | None = typer.Option(
        None, "--agents-config", help="agents settings file (default: configs/agents.yaml)"
    ),
) -> None:
    """Write the month's evidence under agents/evidence/v=YYYY-MM/, then move _current.json to it (E2). Without --v,
    the newest month whose scores were published (what cms_nh_agents builds, L10). Last stdout line: a JSON
    summary."""

    def body(ctx: Any, rid: str) -> dict[str, Any]:
        from ..evidence.build import run_build_evidence

        out = run_build_evidence(
            ctx.object_store,
            ctx.metadata,
            v=v,
            ml_cfg=load_ml_config(ml_config),
            cfg=load_agents_config(agents_config).evidence,
        )
        typer.echo(f"build-evidence {out.v}: {out.rows}")
        return out.summary()

    _run_task("agents_build_evidence", env, env_file, log_level, run_id, body, needs_tracking=False)


@agents_app.command("prebuild-briefs")
def prebuild_briefs_command(
    env: str = ENV_OPT,
    env_file: Path | None = ENV_FILE_OPT,
    log_level: str | None = typer.Option(None, help="override the configured log level"),
    top: int | None = typer.Option(
        None, "--top", min=0, help="the month's riskiest facilities (default: prebuild.top)"
    ),
    book: str | None = typer.Option(
        None,
        "--book",
        help="the demo book's YAML file (default: prebuild.book, configs/demo_book.yaml)",
    ),
    book_top_n: int | None = typer.Option(
        None, "--book-top-n", min=0, help="N, the book's riskiest (default: prebuild.book_top_n)"
    ),
    concurrency: int | None = typer.Option(
        None, "--concurrency", min=1, help="briefs at a time (default: prebuild.concurrency)"
    ),
    agents_settings: Path | None = typer.Option(
        None,
        "--agents-settings",
        help="runtime settings file (default: configs/agents_runtime.yaml)",
    ),
) -> None:
    """Cache Agent 1's overview brief of the month's riskiest facilities and of the demo book's riskiest, under the
    key a user request builds (L11). Run after build-evidence. Its runs have their own limit, never the users' daily
    cap; a cached brief is skipped and a fallback is never cached, so a rerun is cheap. Last stdout line: a JSON
    summary. Exit 1 when a brief failed or was answered by the fallback (a Vertex error, a 429, a timeout: either
    way it isn't in the cache; a rerun retries only what isn't cached); briefs the spend stop skipped are listed, and
    exit 0."""
    import asyncio
    import json

    from ..evidence.contract import CURRENT
    from .logline import JsonLogHooks
    from .model import build_models
    from .prebuild import PrebuildPlan, build_cache, run_job
    from .settings import load_agents_settings
    from .tools.source import EvidenceError

    settings, _, _ = _init(env, env_file, log_level, None, label="prebuild-briefs")
    try:
        runtime_settings = load_agents_settings(agents_settings)
        plan = PrebuildPlan.of(
            runtime_settings.prebuild,
            top=top,
            book=book,
            book_top_n=book_top_n,
            concurrency=concurrency,
        )
        prefix = load_agents_config().evidence.prefix
        store = build_object_store(settings)
    except (ConfigError, ValueError) as exc:
        typer.echo(f"config error: {exc}", err=True)
        raise typer.Exit(EXIT_CONFIG) from None
    try:
        summary = asyncio.run(
            run_job(
                store,
                prefix,
                runtime_settings,
                plan,
                model=lambda: build_models(runtime_settings),  # only when there is a brief to build
                cache=build_cache(runtime_settings),
                hooks=JsonLogHooks(),
            )
        )
    except EvidenceError as exc:
        typer.echo(f"error: {exc} (run build-evidence first: {prefix}{CURRENT})", err=True)
        raise typer.Exit(EXIT_VALIDATION) from None
    typer.echo(summary.line())
    for ccn, why in sorted(summary.failures.items()):
        typer.echo(f"  failed {ccn}: {why}", err=True)
    if summary.fallback_ccns:
        typer.echo(f"  fallback, not cached: {' '.join(sorted(summary.fallback_ccns))}", err=True)
    if summary.skipped_ccns:
        typer.echo(f"  skipped by the spend stop: {' '.join(summary.skipped_ccns)}", err=True)
    typer.echo(json.dumps(summary.as_dict()))
    # a fallback leaves the brief out of the cache just as a failure does (a Vertex error or a 429 is a fallback in
    # run_agent), so both fail the task: with retries=0 the DAG run goes red and emails
    if summary.failed or summary.fallback:
        raise typer.Exit(EXIT_ERROR)
