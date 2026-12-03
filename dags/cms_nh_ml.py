"""cms_nh_ml: the ML pipeline as one DAG (docs/ML_PIPELINE_SPEC.md §15).

Started by every `cms_nh_gold` event (a published, validated gold) or by hand. Every task except the branches,
`notify`, `start` and `mirror_metadata` is one `precursor-pipeline ml <command>` in a `precursor-pipeline` container
with the run's `--run-id`, so the run folder is `ml/runs/<run id>/`. No business logic here: `decide` (monitoring/decide.py) picks the path and
prints it; the branches only read it.

    decide ─► go? ─► prepare ─► path ─┬─ RETUNE ─► tune ─► tuned_train ─► tuned_evaluate ─► tuned_gate ─┐
       │                              ├─ RETRAIN ─► train ─► evaluate ─► gate ─┐                          │
       │                              ├─ PROMOTE ─► promote ───────────────────┤                          │
       │                              └─ SCORE ────────────────────────────────┤                          ▼
       │                                         score ─► scored? ─► publish ─► monitor ─► re-tune? ─► notify
       │                                           └─────────────────────────────►┘  │     (retune_run)   ▲
       │                                                                             └─► ready ───────────┘
       └─ (SKIP) ──────────────────────────────────────────────────────────────────────────────────────────┘

- SKIP stops after `decide` (its `ml_runs` row is written) and `notify` emails decide's summary. REFUSE is exit 2
  and fails the run (alert, no retry); gold not current is exit 1 (retried).
- `score` skips without a champion (first run, awaiting Checkpoint ML-A); then `scored?` skips `publish`, and
  `scores_ready` (`ready` above) with it, so the asset `cms_nh_scores` is emitted only when scores were published,
  and only after `monitor` has written `status/latest.json` (cms_nh_agents copies it into the month's evidence).
  `monitor` and `notify` still run: `monitor` waits for `score` and `publish`, never for `scored?`, whose False skips
  every task directly after it.
- RETUNE (§12.2, §13): `tune` writes the proposal, then the tuned challenger goes through `tuned_train`,
  `tuned_evaluate` and `tuned_gate`, the same commands as the retrain path: the run's RETUNE decision makes `train`
  and `evaluate` fit the proposal and `gate` judge it with no G5 tolerance and register it as a challenger only. A
  re-tune scores and publishes nothing, so the champion, its scores and status/latest.json stay as they are.
- A re-tune starts from `mode=retune`, or from monitor: when an `auto` run's monitor requests one (a drift, score
  drift or performance flag), `retune_run` starts one follow-up `auto` run of this DAG; max_active_runs=1 makes it
  wait for this one. Its decide (conf `retune_followup`) finds the month's work done and the request open, and re-tunes. A re-tune runs no
  monitor, so it never asks again, and decide re-tunes a gold run at most once. The Airflow Variable
  `ml_auto_retune` (default true) switches the follow-up off; monitor still requests and the email still says so.
- `train`, `tune`, `evaluate` and the tuned `train` and `evaluate` take the `heavy` pool's one slot (shared with
  gold's `build_gold`, §15.6), each with a timeout a few times its measured time and no retry, so a hung fit alerts
  instead of holding the slot.
- Alerts: a failed run emails through on_dag_failure; every finished run emails its summary (`notify`): monitor's,
  the tuned gate's on a re-tune, or decide's. It says when the gate held, a signal flagged or a re-tune was
  requested (course §7.5).
- The run ends with `mirror_metadata` (data spec §0.6, §15.3), the metadata store's copy in BigQuery, so it has
  this run's `ml_runs` rows. It is the teardown of `start`, a no-op setup before `decide`, so a failed or skipped
  run is mirrored too and the mirror never decides the run's state (a failed mirror emails on its own). Only the
  VM's stack mirrors (it has a bigquery block).

Created paused: unpause it before the pipeline run whose gold should start it (Airflow keeps no asset events for a
paused DAG).

Params:
  mode              auto | retrain | retune | score_only | promote (§15.4)
  version, reason   promote only: the version to move `champion` to (any earlier one = rollback) and why; passed
                    to the container's environment, never its command line; `decide` refuses (exit 3) when
                    either is missing, before `prepare` builds the frames
  allow_unverified  null = ml.yaml's value; true/false overrides it for this run (logged in decision.json)
  retune_followup   set by retune_run only: this auto run answers monitor's re-tune request (a manual auto never
                    re-tunes; use mode=retune)
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import Asset, Param, dag, get_current_context, task
from utils.alerts import on_dag_failure, on_mirror_failure
from utils.pipeline_operator import (
    HEAVY_POOL,
    PipelineDockerOperator,
    docker_kwargs,
    last_json_object,
    mirror_metadata_task,
    pipeline_env,
)

from precursorintelligence.alerts import ml_run_alert, send

GOLD, SCORES = Asset("cms_nh_gold"), Asset("cms_nh_scores")
ML = "precursor-pipeline ml"
DECISION_KEYS = ("decision", "proceed")  # tell the decision from a JSON log line
SUMMARY_KEYS = ("decision", "flags", "retune_requested")  # monitor's summary
# The switch for the automatic re-tune (§12.2): outside ml.yaml, so flipping it isn't a new recipe (no retrain);
# `af variables set ml_auto_retune false` on the VM stops the follow-up runs, and monitor still requests and emails
AUTO_RETUNE = "{{ var.value.get('ml_auto_retune', 'true') }}"
GATE_KEYS = ("decision", "gate_outcome")  # gate's summary (the tuned challenger's, on a re-tune)
# a hung fit must not hold the heavy pool (and, on the VM, the idle shutdown): a few times the measured times
# on the ml-dev gold, ~10 min train, ~31 min tune (Optuna stops itself at 60), and evaluate's 5 reweighting fits
TRAIN_TIMEOUT = timedelta(minutes=45)
TUNE_TIMEOUT = timedelta(minutes=90)
EVALUATE_TIMEOUT = timedelta(minutes=60)
# Every other task (decide, prepare, gate, promote, score, publish, monitor: minutes on the laptop stack).
TASK_TIMEOUT = timedelta(minutes=60)
# The run's backstop: it outlasts one task hanging on all 3 tries (3 h 10 min) plus the longest measured run (retrain
# to gate in 10 min, tune 15 min), so a hang fails as its own task. Airflow skips the unfinished tasks of a timed-out
# run; this DAG takes no run lock, so nothing stays held.
RUN_TIMEOUT = timedelta(hours=4)
MODE = "--mode {{ params.mode }}"
# set only in retune_run's conf: decide re-tunes an auto run only when it is that follow-up (§12.2)
FOLLOWUP = "{{ '--retune-followup' if params.retune_followup else '' }}"
ALLOW = (
    "{{ '' if params.allow_unverified is none else "
    "('--allow-unverified' if params.allow_unverified else '--refuse-unverified') }}"
)
# the branch targets per decision; `score` is on every scoring path so a branch never skips it (its trigger rule
# waits)
PATHS = {
    "RETUNE": ["tune"],
    "RETRAIN": ["train", "score"],
    "PROMOTE": ["promote", "score"],
    "SCORE": ["score"],
}
AFTER_ANY = "none_failed_min_one_success"
# promote's request, from the params through the environment, never the command line; decide checks it first
PROMOTE_ENV = {
    "PI_ML_VERSION": "{{ params.version if params.version is not none else '' }}",
    "PI_ML_REASON": "{{ params.reason }}",
}


def run(task_id: str, command: str, **kwargs) -> PipelineDockerOperator:
    """One `ml` command per task; the env and the DAG run's id are appended to every command."""
    tail = f"--env {pipeline_env()} --run-id {{{{ run_id }}}}"
    return PipelineDockerOperator(
        task_id=task_id, command=f"{ML} {command} {tail}", **{**docker_kwargs(), **kwargs}
    )


def with_output() -> dict:
    """The task's every output line as its XCom: stdout and stderr arrive interleaved."""
    return {"do_xcom_push": True, "xcom_all": True}


@dag(
    dag_id="cms_nh_ml",
    schedule=[GOLD],
    start_date=datetime(2026, 10, 1),
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=True,
    dagrun_timeout=RUN_TIMEOUT,
    default_args={
        "retries": 2,
        "retry_delay": timedelta(minutes=5),
        "execution_timeout": TASK_TIMEOUT,
    },  # exit 1 only (see the operator)
    on_failure_callback=on_dag_failure,
    params={
        "mode": Param("auto", enum=["auto", "retrain", "retune", "score_only", "promote"]),
        "version": Param(None, type=["null", "integer"], minimum=1),
        "reason": Param("", type="string", description="required for promote"),
        "allow_unverified": Param(None, type=["null", "boolean"]),
        "retune_followup": Param(False, type="boolean"),
    },
    tags=["ml-pipeline"],
    doc_md=__doc__,
)
def cms_nh_ml():
    with_request = {"environment": {**docker_kwargs()["environment"], **PROMOTE_ENV}}
    decide = run("decide", f"decide {MODE} {ALLOW} {FOLLOWUP}", **with_request, **with_output())
    prepare = run("prepare", f"prepare {ALLOW}")  # pins the gold run named in decision.json

    @task.branch(retries=0)
    def go(output: str | list[str] | None) -> str | None:
        return "prepare" if last_json_object(output, DECISION_KEYS)["proceed"] else None

    @task.branch(retries=0)
    def path(output: str | list[str] | None) -> list[str]:
        return PATHS[last_json_object(output, DECISION_KEYS)["decision"]]

    tune = run("tune", "tune", pool=HEAVY_POOL, retries=0, execution_timeout=TUNE_TIMEOUT)
    train = run(
        "train",
        f"train {MODE}",
        pool=HEAVY_POOL,
        retries=0,
        execution_timeout=TRAIN_TIMEOUT,
    )
    evaluate = run(
        "evaluate",
        f"evaluate {MODE}",
        pool=HEAVY_POOL,
        retries=0,
        execution_timeout=EVALUATE_TIMEOUT,
    )
    gate = run("gate", f"gate {MODE}")
    # the tuned challenger: the same commands on the RETUNE path, which the run's decision makes the tuned ones
    tuned_train = run(
        "tuned_train",
        f"train {MODE}",
        pool=HEAVY_POOL,
        retries=0,
        execution_timeout=TRAIN_TIMEOUT,
    )
    tuned_evaluate = run(
        "tuned_evaluate",
        f"evaluate {MODE}",
        pool=HEAVY_POOL,
        retries=0,
        execution_timeout=EVALUATE_TIMEOUT,
    )
    tuned_gate = run("tuned_gate", f"gate {MODE}", **with_output())
    promote = run("promote", "promote", **with_request)
    score = run("score", f"score {MODE}", trigger_rule=AFTER_ANY, **with_output())

    # retries=0: reading the summary again cannot change it
    @task.short_circuit(retries=0, ignore_downstream_trigger_rules=False)
    def scored(output: str | list[str] | None) -> bool:
        return not last_json_object(output, ("skipped",))["skipped"]

    publish = run("publish", f"publish {MODE}")
    monitor = run("monitor", "monitor", trigger_rule=AFTER_ANY, **with_output())

    # False skips only `retune_run`: notify still emails this run's summary
    @task.short_circuit(retries=0, ignore_downstream_trigger_rules=False)
    def retune_requested(output: str | list[str] | None, auto_retune: str) -> bool:
        """An automatic run whose monitor asked for a re-tune starts the follow-up run that re-tunes (§12.2), unless
        the Airflow Variable ml_auto_retune is false."""
        switch = auto_retune.strip().lower()
        if switch not in ("true", "false"):
            raise ValueError(
                f"Airflow Variable ml_auto_retune must be true or false, got {auto_retune!r}"
            )
        mode = get_current_context()["params"]["mode"]
        requested = bool(last_json_object(output, SUMMARY_KEYS)["retune_requested"])
        return mode == "auto" and switch == "true" and requested

    # retries=0: a retried trigger could start a second run. No wait: max_active_runs=1 queues it behind this one
    retune_run = TriggerDagRunOperator(
        task_id="retune_run",
        trigger_dag_id="cms_nh_ml",
        conf={"mode": "auto", "retune_followup": True},
        wait_for_completion=False,
        retries=0,
    )

    # After monitor, not on publish: cms_nh_agents' build_evidence copies status/latest.json, which monitor writes,
    # into the month's evidence. all_success skips it (no event) when publish was skipped.
    @task(outlets=[SCORES], retries=0)
    def scores_ready() -> None:
        """Emit cms_nh_scores: this run published the month's scores and monitor has written its status."""

    @task(retries=0, trigger_rule="none_failed")
    def notify() -> None:
        """Email the run's summary: monitor's, the tuned gate's on a re-tune, or decide's on a SKIP (§12.3)."""
        context = get_current_context()
        ti = context["ti"]
        output, keys = ti.xcom_pull(task_ids="monitor"), SUMMARY_KEYS
        if output is None:  # RETUNE or SKIP: monitor never ran
            output, keys = ti.xcom_pull(task_ids="tuned_gate"), GATE_KEYS
        if output is None:  # SKIP, or a re-tune that stopped before its gate
            output, keys = ti.xcom_pull(task_ids="decide"), DECISION_KEYS
        send(
            *ml_run_alert(context["dag"].dag_id, context["run_id"], last_json_object(output, keys))
        )

    branch = path(decide.output)
    is_scored = scored(score.output)
    go(decide.output) >> prepare >> branch >> [tune, train, promote, score]
    tune >> tuned_train >> tuned_evaluate >> tuned_gate
    train >> evaluate >> gate >> score
    promote >> score
    score >> is_scored >> publish
    # not after `scored`: a False short-circuit skips every task directly after it, monitor too (#73 B1)
    [publish, score] >> monitor
    retune_requested(monitor.output, AUTO_RETUNE) >> retune_run
    ready = scores_ready()
    [publish, monitor] >> ready
    summary = notify()
    [decide, monitor, tuned_gate, retune_run, ready] >> summary
    # a no-op setup and the mirror as its teardown: it runs once every task is done (failed, skipped or not) and,
    # unlike a plain all_done leaf, never decides the run's state
    start = EmptyOperator(task_id="start")
    start >> decide
    summary >> mirror_metadata_task(on_failure_callback=on_mirror_failure).as_teardown(setups=start)


cms_nh_ml()
