"""``precursor-pipeline ml <command>``: one command per cms_nh_ml task (docs/ML_PIPELINE_SPEC.md §15.3).

All share the DAG run's ``--run-id`` (the run folder ``ml/runs/<run id>/``) and ``--env``. Exit codes follow the
pipeline contract: 0 ok, 1 error (retried), 2 data refusal, 3 config or usage error. No log shipping: the Airflow task log holds the output, and a store rooted at the bucket
must not get files outside ``outputs.root_prefix``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Any

import typer

from ..common.config import (
    ConfigError,
    load_feature_registry,
    load_labels_config,
    load_ml_config,
    load_splits_config,
)
from ..common.io.object_store import ObjectStoreError
from ..common.io.registry import build_package_store
from ..ingestion.cli import ENV_FILE_OPT, ENV_OPT, RUN_ID_OPT, _init
from ..ingestion.context import build_context
from ..ingestion.pipeline import EXIT_CONFIG, EXIT_ERROR, EXIT_VALIDATION
from . import GoldPinError, MlInputError

ml_app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="The ML pipeline's tasks (docs/ML_PIPELINE_SPEC.md §15.3)",
)

ML_CONFIG_OPT = typer.Option(
    None, "--ml-config", help="ML settings file (default: configs/ml.yaml)"
)
LOG_LEVEL_OPT = typer.Option(None, help="override the configured log level")


@ml_app.command()
def prepare(
    run_id: str | None = RUN_ID_OPT,
    env: str = ENV_OPT,
    env_file: Path | None = ENV_FILE_OPT,
    log_level: str | None = LOG_LEVEL_OPT,
    ml_config: Path | None = ML_CONFIG_OPT,
    gold_run_id: str | None = typer.Option(
        None, help="the gold run decide evaluated (refuses any other); default: the current one"
    ),
    allow_unverified: bool | None = typer.Option(
        None,
        "--allow-unverified/--refuse-unverified",
        help="override ml.yaml allow_unverified for this run",
    ),
) -> None:
    """Pin gold into the run folder, check it, and write the frames, windows.json and input/manifest.json
    (§1.2, §1.5, §3). Last stdout line: a JSON summary."""
    from .data import run_prepare  # numpy, pandas: imported only by the commands that need them

    settings, run_id, _ = _init(env, env_file, log_level, run_id, label="ml_prepare")
    try:
        cfg = load_ml_config(ml_config)
        labels_cfg, splits_cfg, registry = (
            load_labels_config(),
            load_splits_config(),
            load_feature_registry(),
        )
        ctx = build_context(settings, run_id=run_id)
        res = run_prepare(
            ctx.object_store,
            ctx.metadata,
            ml_run_id=run_id,
            cfg=cfg,
            labels_cfg=labels_cfg,
            splits_cfg=splits_cfg,
            registry=registry,
            gold_run_id=gold_run_id,
            allow_unverified=allow_unverified,
        )
    except ConfigError as exc:
        typer.echo(f"config error: {exc}", err=True)
        raise typer.Exit(EXIT_CONFIG) from None
    except MlInputError as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(EXIT_VALIDATION) from None
    except (GoldPinError, ObjectStoreError, OSError) as exc:
        typer.echo(f"error: {exc.__class__.__name__}: {exc}", err=True)
        raise typer.Exit(EXIT_ERROR) from None
    w = res.windows
    typer.echo(f"run {run_id}: gold {res.manifest.gold_run_id}, V {w.v}, V_L {w.v_labels}")
    typer.echo(
        f"  eval {w.eval.first}..{w.eval.last} ({len(w.eval.months)} months, gap {w.eval_gap})"
    )
    typer.echo(f"  test {w.test.first}..{w.test.last} (rows in {w.test.months})")
    typer.echo(f"  refit {w.refit.first}..{w.refit.last} ({len(w.refit.months)} months)")
    typer.echo(f"  rows {res.manifest.rows}")
    for flag in res.manifest.leakage_flags:
        state = "cleared" if flag.cleared else "holds promotion"
        typer.echo(
            f"  leakage flag ({state}): {flag.feature} on {flag.frame}: "
            f"PR-AUC {flag.pr_auc} > {flag.threshold}"
        )
    for regime in res.manifest.regime_flags:
        typer.echo(f"  regime flag: {regime.feature}: {regime.detail}")
    typer.echo(f"  folder: {res.paths.run_dir}")
    typer.echo(json.dumps(res.summary(), sort_keys=True))


def _run_task(
    label: str,
    env: str,
    env_file: Path | None,
    log_level: str | None,
    run_id: str | None,
    body: Callable[[Any, str], dict[str, Any]],
    *,
    needs_tracking: bool = True,
) -> None:
    """The shared frame of the W1 commands: init, run ``body(ctx, run_id)``, map errors to exit codes, print the
    summary JSON as the last stdout line."""
    settings, run_id, _ = _init(env, env_file, log_level, run_id, label=label)
    # #73 B16: without tracking nothing is registered, so a prod run would hold every model; refuse instead.
    if (
        needs_tracking
        and settings.env.env == "prod"
        and not os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    ):
        typer.echo(
            "config error: MLFLOW_TRACKING_URI is not set: prod ML tasks need the MLflow server",
            err=True,
        )
        raise typer.Exit(EXIT_CONFIG)
    try:
        ctx = build_context(settings, run_id=run_id)
        summary = body(ctx, run_id)
    except ConfigError as exc:
        typer.echo(f"config error: {exc}", err=True)
        raise typer.Exit(EXIT_CONFIG) from None
    except MlInputError as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(EXIT_VALIDATION) from None
    except (GoldPinError, ObjectStoreError, OSError) as exc:
        typer.echo(f"error: {exc.__class__.__name__}: {exc}", err=True)
        raise typer.Exit(EXIT_ERROR) from None
    typer.echo(json.dumps(summary, sort_keys=True))


# The spec's modes (§15.2) as a typer choice, so a typo is a usage error instead of a tag.
class ModeOpt(StrEnum):
    auto = "auto"
    retrain = "retrain"
    retune = "retune"
    score_only = "score_only"
    promote = "promote"


@ml_app.command()
def train(
    run_id: str | None = RUN_ID_OPT,
    env: str = ENV_OPT,
    env_file: Path | None = ENV_FILE_OPT,
    log_level: str | None = LOG_LEVEL_OPT,
    ml_config: Path | None = ML_CONFIG_OPT,
    mode: ModeOpt = typer.Option(ModeOpt.auto, help="the DAG run's mode, recorded as a tag"),
) -> None:
    """Fit the candidates on the eval window, calibrate, select, then refit (§4, §5). Needs a prepared run folder.
    Last stdout line: a JSON summary."""

    def body(ctx: Any, rid: str) -> dict[str, Any]:
        from .select import bias_checked
        from .train import run_train

        cfg = load_ml_config(ml_config)
        out = run_train(
            ctx.object_store,
            ml_run_id=rid,
            cfg=cfg,
            registry=load_feature_registry(),
            ml_config_path=ml_config,
            mode=mode.value,
        )
        r = out.result
        typer.echo(f"run {rid}: selected {r.selected} ({out.selection.reason})")
        for c in out.selection.candidates:
            if not bias_checked(c):
                status = "NOT RUN (W2's bias_check_oof not merged)"
            else:
                status = "passed" if c.bias_check_passed else "FAILED"
            typer.echo(
                f"  {c.candidate}: OOF PR-AUC {c.oof_pr_auc}, Brier {c.oof_brier}, bias check {status}"
            )
        for k, v in r.calibration.items():
            typer.echo(
                f"  platt {k}: a={v.a:.4f} b={v.b:.4f}{' (identity fallback)' if v.identity else ''}"
            )
        for p in r.psi:
            typer.echo(
                f"  psi {p.feature}: {p.psi:.4f}{' > ' + str(p.threshold) if p.above else ''}"
            )
        typer.echo(f"  seconds: total {r.seconds.get('total')}; flags: {r.flags or 'none'}")
        return {
            "ml_run_id": rid,
            "selected": r.selected,
            "mlflow_run_id": r.mlflow_run_id,
            "recipe_hash": r.recipe_hash,
            "refit_package": r.refit_package,
            "flags": r.flags,
            "seconds_total": r.seconds.get("total"),
        }

    _run_task("ml_train", env, env_file, log_level, run_id, body)


@ml_app.command()
def tune(
    run_id: str | None = RUN_ID_OPT,
    env: str = ENV_OPT,
    env_file: Path | None = ENV_FILE_OPT,
    log_level: str | None = LOG_LEVEL_OPT,
    ml_config: Path | None = ML_CONFIG_OPT,
    n_trials: int | None = typer.Option(None, help="override tuning.n_trials"),
) -> None:
    """Re-tune LightGBM (and LR's C) with Optuna on the eval window and write tuning_proposal.yaml (§13). A
    proposal only: parameters change through a reviewed PR to configs/ml.yaml (ML-19)."""

    def body(ctx: Any, rid: str) -> dict[str, Any]:
        from .tune import run_tune

        cfg = load_ml_config(ml_config)
        res = run_tune(
            ctx.object_store,
            ml_run_id=rid,
            cfg=cfg,
            registry=load_feature_registry(),
            n_trials=n_trials,
            ml_config_path=ml_config,
        )
        typer.echo(f"run {rid}: best CV PR-AUC {res.best_value:.4f}")
        typer.echo(res.proposal_yaml)
        return {"ml_run_id": rid, "best_cv_pr_auc": res.best_value, "n_trials": len(res.trials)}

    _run_task("ml_tune", env, env_file, log_level, run_id, body)


@ml_app.command()
def evaluate(
    run_id: str | None = RUN_ID_OPT,
    env: str = ENV_OPT,
    env_file: Path | None = ENV_FILE_OPT,
    log_level: str | None = LOG_LEVEL_OPT,
    ml_config: Path | None = ML_CONFIG_OPT,
    shuffled_label: bool | None = typer.Option(
        None,
        "--shuffled-label/--no-shuffled-label",
        help="run the shuffled-label check (default: only for a recipe no gate judged yet)",
    ),
    mitigation: bool = typer.Option(
        True,
        "--mitigation/--no-mitigation",
        help="measure the reweighting trade-off on the eval window's OOF predictions (§7)",
    ),
    mode: ModeOpt = typer.Option(ModeOpt.auto, help="the DAG run's mode, recorded as a tag"),
) -> None:
    """Evaluate the eval fit on the test frame, with baselines, the champion's eval fit, bias slices and the sanity
    checks; writes evaluation.json (§6-§8). Last stdout line: a JSON summary."""

    def body(ctx: Any, rid: str) -> dict[str, Any]:
        from ..evaluation.evaluate import run_evaluate
        from ..evaluation.registry import default_registry

        cfg = load_ml_config(ml_config)
        out = run_evaluate(
            ctx.object_store,
            ml_run_id=rid,
            cfg=cfg,
            registry=default_registry(cfg),
            meta=ctx.metadata,
            packages=build_package_store(ctx.settings),
            shuffled_label=shuffled_label,
            mitigation=mitigation,
            mode=mode.value,
        )
        r = out.report
        sel = r.candidates[r.selected]
        typer.echo(f"run {rid}: {r.selected} on {', '.join(r.test_months)} ({r.rows} rows)")
        for name, rep in {**r.candidates, **r.baselines}.items():
            iv = rep.intervals["pr_auc"]
            typer.echo(f"  {name}: PR-AUC {iv.estimate:.4f} [{iv.ci_low:.4f}, {iv.ci_high:.4f}]")
        prob = sel.probability or {}
        typer.echo(f"  ECE {prob.get('ece')}, slope {prob.get('calibration_slope')}")
        typer.echo(f"  slices miscalibrated: {len(r.calibration_failures)}")
        return {
            "ml_run_id": rid,
            "selected": r.selected,
            "test_pr_auc": sel.ranking.get("pr_auc"),
            "champion_version": r.champion.version if r.champion else None,
            "slices_miscalibrated": len(r.calibration_failures),
        }

    _run_task("ml_evaluate", env, env_file, log_level, run_id, body)


@ml_app.command()
def gate(
    run_id: str | None = RUN_ID_OPT,
    env: str = ENV_OPT,
    env_file: Path | None = ENV_FILE_OPT,
    log_level: str | None = LOG_LEVEL_OPT,
    ml_config: Path | None = ML_CONFIG_OPT,
    mode: ModeOpt = typer.Option(ModeOpt.auto, help="the DAG run's mode, recorded in ml_runs"),
) -> None:
    """Apply the gates G1-G7, register the refit, move the aliases, write the ml_runs row, champion.json and the
    model card (§9). A hold is exit 0. Last stdout line: a JSON summary."""

    def body(ctx: Any, rid: str) -> dict[str, Any]:
        from ..evaluation.gate import gate_reason, run_gate
        from ..evaluation.registry import default_registry
        from .contracts import RunPaths
        from .data import read_input_manifest
        from .train import read_decision_file

        cfg = load_ml_config(ml_config)
        out = run_gate(
            ctx.object_store,
            ctx.metadata,
            packages=build_package_store(ctx.settings),
            ml_run_id=rid,
            cfg=cfg,
            registry=default_registry(cfg),
            mode=mode.value,
        )
        for r in out.gates.results:
            typer.echo(f"  {r.gate} {r.status.upper()}: {r.reason}")
        typer.echo(f"run {rid}: {out.action}; version {out.version} -> {out.alias}")
        # the decision, the gold and the reason: the run's email on a re-tune is this line (dags/cms_nh_ml.py notify)
        paths = RunPaths.of(cfg, rid)
        decided = read_decision_file(ctx.object_store, paths)
        decision = decided.decision if decided else "RETRAIN"
        manifest = read_input_manifest(ctx.object_store, paths)
        reason = gate_reason(out.gates, out.action, tuned=decision == "RETUNE")
        if out.version is not None:
            reason += f"; version {out.version} -> @{out.alias}" + (
                " (tuned=true)" if decision == "RETUNE" else ""
            )
        return {
            "ml_run_id": rid,
            "decision": decision,
            "reason": reason,
            "v": decided.v if decided else None,
            "v_labels": manifest.v_labels,
            "gold_run_id": manifest.gold_run_id,
            "gold_verified": manifest.verified,
            "model_name": cfg.registry.model_name,
            "gate_outcome": "pass" if out.gates.passed else "hold",
            "action": out.action,
            "passed": out.gates.passed,
            "failed_gates": out.gates.failed,
            "version": out.version,
            "alias": out.alias,
            "champion_version": out.champion_after,
        }

    _run_task("ml_gate", env, env_file, log_level, run_id, body)


@ml_app.command()
def promote(
    run_id: str | None = RUN_ID_OPT,
    env: str = ENV_OPT,
    env_file: Path | None = ENV_FILE_OPT,
    log_level: str | None = LOG_LEVEL_OPT,
    ml_config: Path | None = ML_CONFIG_OPT,
) -> None:
    """Manual promotion or rollback: move champion to PI_ML_VERSION, with the reason in PI_ML_REASON (from the DAG
    params, never the command line; §9.4). Last stdout line: a JSON summary."""

    def body(ctx: Any, rid: str) -> dict[str, Any]:
        from ..evaluation.promote import PromoteUsageError, request_from_env, run_promote
        from ..evaluation.registry import default_registry

        cfg = load_ml_config(ml_config)
        try:
            version, reason = request_from_env()
            out = run_promote(
                ctx.object_store,
                ctx.metadata,
                packages=build_package_store(ctx.settings),
                ml_run_id=rid,
                cfg=cfg,
                registry=default_registry(cfg),
                version=version,
                reason=reason,
            )
        except PromoteUsageError as exc:
            raise ConfigError(str(exc)) from None
        typer.echo(f"run {rid}: champion {out.champion_before} -> {out.version} ({out.action})")
        return {
            "ml_run_id": rid,
            "action": out.action,
            "champion_version": out.version,
            "champion_version_before": out.champion_before,
        }

    _run_task("ml_promote", env, env_file, log_level, run_id, body)


@ml_app.command()
def score(
    run_id: str | None = RUN_ID_OPT,
    env: str = ENV_OPT,
    env_file: Path | None = ENV_FILE_OPT,
    log_level: str | None = LOG_LEVEL_OPT,
    ml_config: Path | None = ML_CONFIG_OPT,
    mode: ModeOpt = typer.Option(ModeOpt.auto, help="the DAG run's mode, recorded as a tag"),
) -> None:
    """Score V with the champion version in champion.json, with reasons, SHAP and the chain roll-up, into
    scores/v=YYYY-MM/ (§10). Skips without a champion; exit 2 if @champion disagrees with ml_runs or the package
    fails its sha256 check (§9.4), exit 3 if a champion is named but no registry is configured. Last stdout line:
    a JSON summary."""

    def body(ctx: Any, rid: str) -> dict[str, Any]:
        from ..evaluation.registry import default_registry
        from ..serving.score import run_score

        cfg = load_ml_config(ml_config)
        out = run_score(
            ctx.object_store,
            ctx.metadata,
            packages=build_package_store(ctx.settings),
            ml_run_id=rid,
            cfg=cfg,
            registry=default_registry(cfg),
            mode=mode.value,
        )
        if out.skipped:
            typer.echo(f"run {rid}: score skipped ({out.reason})")
        else:
            typer.echo(
                f"run {rid}: {out.n_facilities} facilities at {out.v} with version {out.model_version}, "
                f"mean p {out.mean_p:.3f} -> {out.scores_dir}"
            )
        return out.summary(rid)

    _run_task("ml_score", env, env_file, log_level, run_id, body)


@ml_app.command("backfill-packages")
def backfill_packages(
    env: str = ENV_OPT,
    env_file: Path | None = ENV_FILE_OPT,
    log_level: str | None = LOG_LEVEL_OPT,
    ml_config: Path | None = ML_CONFIG_OPT,
) -> None:
    """Copy the packages of versions registered before #75 to the package store, as gate does since (§9.4): every
    run whose gate registered a version, each file checked against its train.json, never overwritten. Safe to rerun.
    Last stdout line: a JSON summary (files copied per run)."""

    def body(ctx: Any, rid: str) -> dict[str, Any]:
        from ..evaluation.packages import backfill_packages as backfill

        cfg = load_ml_config(ml_config)
        copied = backfill(ctx.object_store, build_package_store(ctx.settings), ctx.metadata, cfg)
        for run, keys in copied.items():
            typer.echo(
                f"  {run}: {len(keys)} file(s) copied" if keys else f"  {run}: already copied"
            )
        return {"runs": {run: len(keys) for run, keys in copied.items()}}

    _run_task("ml_backfill_packages", env, env_file, log_level, None, body)


@ml_app.command()
def publish(
    run_id: str | None = RUN_ID_OPT,
    env: str = ENV_OPT,
    env_file: Path | None = ENV_FILE_OPT,
    log_level: str | None = LOG_LEVEL_OPT,
    ml_config: Path | None = ML_CONFIG_OPT,
    mode: ModeOpt = typer.Option(ModeOpt.auto, help="the DAG run's mode, recorded in ml_runs"),
) -> None:
    """Verify scores_manifest.json against the month's files, load them into BigQuery when the env has a bigquery
    block (§11 Phase 2), then record the published scores in ml_runs (the DAG emits the cms_nh_scores asset). Last
    stdout line: a JSON summary."""

    def body(ctx: Any, rid: str) -> dict[str, Any]:
        from ..serving.publish import run_publish

        cfg = load_ml_config(ml_config)
        out = run_publish(
            ctx.object_store,
            ctx.metadata,
            ml_run_id=rid,
            cfg=cfg,
            mode=mode.value,
            bigquery=ctx.settings.env.bigquery,
        )
        typer.echo(
            f"run {rid}: publish {out.reason}" + (f" ({out.v}: {out.rows})" if out.v else "")
        )
        return out.summary(rid)

    _run_task("ml_publish", env, env_file, log_level, run_id, body)


@ml_app.command()
def decide(
    run_id: str | None = RUN_ID_OPT,
    env: str = ENV_OPT,
    env_file: Path | None = ENV_FILE_OPT,
    log_level: str | None = LOG_LEVEL_OPT,
    ml_config: Path | None = ML_CONFIG_OPT,
    mode: ModeOpt = typer.Option(ModeOpt.auto, help="the DAG run's mode (§15.4)"),
    allow_unverified: bool | None = typer.Option(
        None,
        "--allow-unverified/--refuse-unverified",
        help="override ml.yaml allow_unverified for this run",
    ),
    retune_followup: bool = typer.Option(
        False,
        "--retune-followup",
        help="this run is the follow-up retune_run started: only then does auto answer monitor's re-tune request",
    ),
) -> None:
    """Decide what this run does: SKIP, RETRAIN, RETUNE, SCORE, PROMOTE or REFUSE (§15.2), into decision.json.
    Exit 1 while gold is not current, 2 on REFUSE, 3 for mode=promote without PI_ML_VERSION and PI_ML_REASON. Last stdout line: the decision as JSON (the DAG branches on
    it)."""

    def body(ctx: Any, rid: str) -> dict[str, Any]:
        from ..evaluation.promote import PromoteUsageError, request_from_env
        from ..monitoring.decide import run_decide

        if mode is ModeOpt.promote:  # fail before prepare builds every frame, not at promote
            try:
                request_from_env()
            except PromoteUsageError as exc:
                raise ConfigError(str(exc)) from None
        out = run_decide(
            ctx.object_store,
            ctx.metadata,
            ml_run_id=rid,
            cfg=load_ml_config(ml_config),
            registry=load_feature_registry(),
            mode=mode.value,
            allow_unverified=allow_unverified,
            retune_followup=retune_followup,
            ml_config_path=ml_config,
        )
        typer.echo(f"run {rid}: {out.decision} ({out.reason})")
        if out.decision == "REFUSE":
            raise MlInputError(out.reason)
        return out.model_dump(mode="json")

    _run_task("ml_decide", env, env_file, log_level, run_id, body)


@ml_app.command()
def monitor(
    run_id: str | None = RUN_ID_OPT,
    env: str = ENV_OPT,
    env_file: Path | None = ENV_FILE_OPT,
    log_level: str | None = LOG_LEVEL_OPT,
    ml_config: Path | None = ML_CONFIG_OPT,
) -> None:
    """Drift and skew signals, the stale-champion check and the re-tune request; writes status/latest.json (§12).
    Last stdout line: the run summary as JSON (notify emails it)."""

    def body(ctx: Any, rid: str) -> dict[str, Any]:
        from ..monitoring.status import run_monitor

        out = run_monitor(
            ctx.object_store,
            ctx.metadata,
            ml_run_id=rid,
            cfg=load_ml_config(ml_config),
            registry=load_feature_registry(),
        )
        flags = out.status["flags"]
        typer.echo(
            f"run {rid}: {', '.join(flags) or 'no flags'}"
            + (" (re-tune requested)" if out.status["retune_requested"] else "")
        )
        return out.summary()

    _run_task("ml_monitor", env, env_file, log_level, run_id, body)
