"""cms_nh_pipeline: the CMS nursing-home data pipeline as one DAG (docs/DATA_PIPELINE_SPEC.md §15).

Nodes are TaskGroups; every task is one CLI command in a `precursor-pipeline` container, and every task of a
run passes the same `--run-id {{ run_id }}`. The `data_pipeline` run lock is taken by the first ingestion task
and released by the last task of the DAG (a teardown, so it always runs once the lock was taken but never
hides a failed run), so all nodes run under one lock. No business logic here.

Alerts (precursorintelligence.alerts; the callbacks in utils/alerts.py; email; nothing is sent when
PI_ALERT_EMAIL_TO is unset): one per failed run (the DAG's on_failure_callback), one when release_lock or
mirror_metadata fails (that leaves the run green), one per run with new error anomalies (`check_anomalies` → `alert_anomalies`,
after resolve_report), and one per run whose silver dropped new CMS columns (`alert_new_headers`, from
build_silver's last output line; spec §3.2).

Validation (`precursor-pipeline validate`, docs/VALIDATION.md) runs as `validate_silver` before gold and
`validate_gold` after it. A schema violation exits 2, fails the run and alerts like any failed task.

Implemented nodes: ingestion → bronze → silver → gold. `check_release` is its own DAG, cms_nh_release_check, which
starts this one through the asset `cms_nh_release` (spec §2.0, decision 24); a manual run never goes through it.
The run ends with `mirror_metadata` (spec §0.6, §15.3): the metadata store's copy in BigQuery, replaced while the
lock is still held; a teardown too, so a failed run is mirrored. Only the VM's stack mirrors (it has a bigquery
block); elsewhere the task does nothing.

Params:
  mode        monthly | backfill (backfill implies the silver calibration tasks)
  calibrate   run the silver calibration tasks (Checkpoints 3-4 proposals) in a monthly run
  stop_after  ingestion | bronze | silver: skip the nodes after it (first backfill, node by node)
  entry_ids   development only: comma-separated catalog entry ids to ingest; empty = every in-scope zip
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta

from airflow.sdk import Asset, Param, dag, get_current_context, task, task_group
from utils.alerts import on_dag_failure, on_mirror_failure, on_release_failure
from utils.pipeline_operator import (
    HEAVY_POOL,
    PipelineDockerOperator,
    docker_kwargs,
    last_json_list,
    mirror_metadata_task,
    pipeline_env,
)

from precursorintelligence.alerts import anomalies_alert, new_headers_alert, send

RELEASE, LANDING, BRONZE, SILVER, GOLD = (
    Asset(name)
    for name in (
        "cms_nh_release",
        "cms_nh_landing",
        "cms_nh_bronze",
        "cms_nh_silver",
        "cms_nh_gold",
    )
)
INGEST, PIPELINE = "precursor-ingest", "precursor-pipeline"
NODES = ("ingestion", "bronze", "silver")
GOLD_TIMEOUT = timedelta(
    minutes=int(os.environ.get("PI_GOLD_TIMEOUT_MINUTES") or 120)
)  # a hang holds the lock
# Every other task's limit. T25's slowest, load_bronze, took 9.6 min on the VM and 18.6 min on the laptop. A task that
# hangs fails and retries; the release_lock teardown still runs, and the DAG callback alerts.
TASK_TIMEOUT = timedelta(minutes=60)
# The run's backstop, for a run stuck where no task limit applies (tasks left queued). It outlasts build_gold hanging on
# all 3 tries (6 h 10 min) plus the rest of a full backfill (about 1 h on the VM), so a hang fails as its own task.
# Airflow skips every unfinished task of a timed-out run, release_lock too, so its lock stays held: the next run takes
# it over after 12 h, or a person runs `precursor-ingest lock release --run-id <its run id> --force`.
RUN_TIMEOUT = timedelta(hours=8)
ENTRY_ID = re.compile(r"^[A-Za-z0-9_.:\-]+$")  # e.g. theme:2026-08-26:nursing-homes_2026-08-26.zip


def _tail() -> str:
    return f"--env {pipeline_env()} --run-id {{{{ run_id }}}}"


def run(task_id: str, command: str, **kwargs) -> PipelineDockerOperator:
    """One CLI command per task; the env and the DAG run's id are appended to every command."""
    return PipelineDockerOperator(
        task_id=task_id, command=f"{command} {_tail()}", **{**docker_kwargs(), **kwargs}
    )


@dag(
    dag_id="cms_nh_pipeline",
    # Started by cms_nh_release_check through the asset (spec §2.0), or by hand. While the release check stays paused
    # (development), nothing starts a run on its own, so unpausing this DAG never starts a full-archive run.
    schedule=[RELEASE],
    start_date=datetime(2026, 10, 1),
    catchup=False,
    max_active_runs=1,
    dagrun_timeout=RUN_TIMEOUT,
    default_args={
        "retries": 2,
        "retry_delay": timedelta(minutes=5),
        "execution_timeout": TASK_TIMEOUT,
    },  # exit 1 only (see the operator)
    on_failure_callback=on_dag_failure,  # once per failed run, after the last retry
    params={
        "mode": Param("monthly", enum=["monthly", "backfill"]),
        "calibrate": Param(False, type="boolean"),
        "stop_after": Param(None, type=["null", "string"], enum=[None, *NODES]),
        "entry_ids": Param(
            "",
            type="string",
            pattern=r"^[A-Za-z0-9_.:,\-]*$",  # catalog entry ids only: nothing that adds CLI arguments
            description="development only: comma-separated catalog entry ids; empty = every in-scope zip",
        ),
        # report: a gold that fails a verification check (data spec §11) is still published, as verified=false,
        # so an outgrown threshold can't hold back a release; the ML DAG then refuses it unless its own run sets
        # allow_unverified (docs/runbooks/vm.md)
        "gold_checks": Param("enforce", enum=["enforce", "report"]),
    },
    tags=["data-pipeline", "cms"],
    doc_md=__doc__,
)
def cms_nh_pipeline():
    # stop_after: skip the next node only; the later nodes skip through their default trigger rule, and the
    # release_lock teardown still runs.
    @task.short_circuit(ignore_downstream_trigger_rules=False)
    def continue_after(node: str) -> bool:
        return get_current_context()["params"]["stop_after"] != node

    @task
    def mapped_commands(output: str | list[str] | None) -> list[str]:
        """`entries --pending` prints the pending entry ids as a JSON list; one extract+inventory command each."""
        run_id = get_current_context()["run_id"]
        entry_ids = last_json_list(output)
        if bad := [e for e in entry_ids if not ENTRY_ID.match(e)]:
            raise ValueError(f"unexpected entry ids from `entries --pending`: {bad}")
        return [
            f"{INGEST} step1 --steps extract,inventory --entry-ids {entry_id} "
            f"--env {pipeline_env()} --run-id {run_id}"
            for entry_id in entry_ids
        ]

    @task
    def alert_anomalies(output: str | list[str] | None) -> None:
        context = get_current_context()
        if alert := anomalies_alert(
            context["dag"].dag_id, context["run_id"], last_json_list(output)
        ):
            send(*alert)

    @task
    def alert_new_headers(output: str | list[str] | None) -> None:
        context = get_current_context()
        if alert := new_headers_alert(
            context["dag"].dag_id, context["run_id"], last_json_list(output)
        ):
            send(*alert)

    @task_group(group_id="ingestion")
    def ingestion():
        acquire = run("acquire_lock", f"{INGEST} lock acquire")
        fetch = run(
            "discover_download",
            f"{INGEST} step1 --steps discover,download"
            "{% if params.entry_ids %} --entry-ids {{ params.entry_ids }}{% endif %}",
        )
        pending = run(
            "pending_entries", f"{INGEST} entries --pending", do_xcom_push=True, xcom_all=True
        )
        per_zip = PipelineDockerOperator.partial(
            task_id="extract_inventory", max_active_tis_per_dagrun=3, **docker_kwargs()
        ).expand(command=mapped_commands(pending.output))
        resolve = run(
            "resolve_report",
            f"{INGEST} step1 --steps resolve,report",
            trigger_rule="none_failed",  # also runs when no zip was pending (mapped task skipped)
            outlets=[LANDING],
        )
        # New error anomalies (e.g. no_vintage) do not fail the run: alert on them. Read-only, and not
        # behind continue_after, so a stop_after run checks them too.
        check = run(
            "check_anomalies",
            f"{INGEST} anomalies --severity error --new-only",
            do_xcom_push=True,
            xcom_all=True,
        )
        alert = alert_anomalies(check.output)
        acquire >> fetch >> pending
        per_zip >> resolve >> check
        return acquire, resolve, alert

    @task_group(group_id="bronze")
    def bronze():
        return run("load_bronze", f"{PIPELINE} bronze", outlets=[BRONZE])

    @task_group(group_id="silver")
    def silver():
        build = run(
            "build_silver",
            f"{PIPELINE} silver"
            " {{ '--calibrate' if params.calibrate or params.mode == 'backfill' else '--no-calibrate' }}",
            outlets=[SILVER],
            do_xcom_push=True,  # its last line lists the partitions built without new CMS columns
            xcom_all=True,
        )
        alert_new_headers(build.output)  # additive schema drift: a warning, the run continues
        # Schema, null and range checks plus drift against the previous month (docs/VALIDATION.md). A schema
        # violation is exit 2: the task fails without a retry, and bad silver never reaches gold.
        validate = run(
            "validate_silver",
            f"{PIPELINE} validate --layer silver"
            " {{ '--all-months' if params.mode == 'backfill' else '' }}",
        )
        build >> validate

    @task_group(group_id="gold")
    def gold():
        # exit 2 (a failed gate or check: nothing published) fails the task.
        # execution_timeout: a hung gold run would hold the lock and queue the next runs. The heavy pool's one slot
        # keeps it from running next to ML training.
        build = run(
            "build_gold",
            f"{PIPELINE} gold --checks {{{{ params.gold_checks }}}}",
            execution_timeout=GOLD_TIMEOUT,
            pool=HEAVY_POOL,
        )
        # Every gold month against its schema. It runs after the publish, so a failure fails the run and holds
        # back cms_nh_gold (which starts the ML DAGs) but cannot unpublish: cms_nh_gold means published and valid.
        validate = run("validate_gold", f"{PIPELINE} validate --layer gold", outlets=[GOLD])
        build >> validate

    # The metadata store's copy in BigQuery (spec §0.6, §15.3): a teardown of acquire_lock too, before release_lock,
    # so a failed run is mirrored and the lock is held while it reads. A failed mirror alerts on its own and
    # never stops release_lock (a teardown's trigger rule waits for it, whatever its state).
    mirror = mirror_metadata_task(on_failure_callback=on_mirror_failure)

    # A teardown of acquire_lock: it runs whenever the lock was taken (also after a failure or a stop_after
    # skip) but does not decide the DAG run's state. A plain all_done leaf would make every failed run show
    # `success`. If acquire_lock fails (another run holds the lock), nothing is released.
    # Owner-checked and idempotent, so it may retry. Not on_failure_fail_dagrun: that makes Airflow count the
    # teardown as a leaf, and then its success would hide a failed run. A release that still fails shows as a
    # failed task (and an alert: the run itself may show success); the next run's acquire_lock then fails
    # (exit 1) or takes over the lock after 12 h.
    release = run(
        "release_lock",
        f"{INGEST} lock release",
        retries=2,
        retry_delay=timedelta(seconds=30),
        execution_timeout=timedelta(minutes=10),  # seconds when Postgres answers
        on_failure_callback=on_release_failure,
    )

    acquire, landed, anomalies_alerted = ingestion()
    bronze_done, silver_done, gold_done = bronze(), silver(), gold()
    (
        landed
        >> continue_after.override(task_id="continue_after_ingestion")("ingestion")
        >> bronze_done
    )
    bronze_done >> continue_after.override(task_id="continue_after_bronze")("bronze") >> silver_done
    silver_done >> continue_after.override(task_id="continue_after_silver")("silver") >> gold_done
    (
        [gold_done, anomalies_alerted]
        >> mirror.as_teardown(setups=acquire)
        >> release.as_teardown(setups=acquire)
    )


cms_nh_pipeline()
