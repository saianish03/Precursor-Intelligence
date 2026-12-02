"""The DAG imports, has no cycles, and wires the spec §15 task contract: every task a PipelineDockerOperator,
one shared --run-id, the lock taken first and released last (a teardown, so a failed run still fails), the
metadata store mirrored to BigQuery just before (a teardown too)."""

from datetime import timedelta

import pytest
from airflow.models.dagbag import DagBag
from airflow.task.trigger_rule import TriggerRule
from utils.alerts import on_dag_failure, on_mirror_failure, on_release_failure
from utils.pipeline_operator import HEAVY_POOL, PipelineDockerOperator

DAG_ID = "cms_nh_pipeline"
CONTAINER_TASKS = {
    "ingestion.acquire_lock",
    "ingestion.discover_download",
    "ingestion.pending_entries",
    "ingestion.extract_inventory",
    "ingestion.resolve_report",
    "ingestion.check_anomalies",
    "bronze.load_bronze",
    "silver.build_silver",
    "silver.validate_silver",
    "gold.build_gold",
    "gold.validate_gold",
    "mirror_metadata",
    "release_lock",
}


@pytest.fixture(scope="module")
def dag(dags_dir, monkeypatch_module):
    monkeypatch_module.setenv("PI_PIPELINE_ENV", "dev")
    bag = DagBag(dag_folder=str(dags_dir), include_examples=False)
    assert bag.import_errors == {}
    return bag.dags[DAG_ID]


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def _operator_class(task):
    return getattr(task, "operator_class", type(task))  # a mapped task reports the class it expands


def test_every_container_task_uses_the_pipeline_operator(dag):
    tasks = {t.task_id: t for t in dag.tasks}
    assert set(tasks) >= CONTAINER_TASKS
    for task_id in CONTAINER_TASKS:
        assert issubclass(_operator_class(tasks[task_id]), PipelineDockerOperator), task_id


def test_commands_pass_the_env_and_the_run_id(dag):
    for task in dag.tasks:
        if task.task_id in CONTAINER_TASKS and task.task_id != "ingestion.extract_inventory":
            assert task.command.endswith("--env dev --run-id {{ run_id }}"), task.task_id


def test_node_order_and_lock(dag):
    tasks = {t.task_id: t for t in dag.tasks}

    def upstream(task_id):
        return set(tasks[task_id].upstream_task_ids)

    assert upstream("ingestion.acquire_lock") == set()
    assert upstream("ingestion.discover_download") == {"ingestion.acquire_lock"}
    assert upstream("bronze.load_bronze") == {"continue_after_ingestion"}
    assert upstream("silver.build_silver") == {"continue_after_bronze"}
    # bad silver never reaches gold, and bad gold fails the run
    assert upstream("silver.validate_silver") == {"silver.build_silver"}
    assert upstream("continue_after_silver") == {
        "silver.validate_silver",
        "silver.alert_new_headers",
    }
    assert upstream("gold.build_gold") == {"continue_after_silver"}
    assert upstream("gold.validate_gold") == {"gold.build_gold"}
    # spec §15.3: the mirror is a teardown of acquire_lock too, after every other task and before release_lock, so a
    # failed run is mirrored while the lock is still held
    assert upstream("mirror_metadata") == {
        "gold.validate_gold",
        "ingestion.acquire_lock",
        "ingestion.alert_anomalies",
    }
    mirror = tasks["mirror_metadata"]
    assert mirror.is_teardown and mirror.trigger_rule == TriggerRule.ALL_DONE_SETUP_SUCCESS
    assert not mirror.on_failure_fail_dagrun
    assert mirror.command.startswith("precursor-pipeline mirror-metadata ")
    # release_lock waits for the mirror whatever its state (its trigger rule): a failed mirror never keeps the lock
    assert upstream("release_lock") == {"mirror_metadata", "ingestion.acquire_lock"}
    release = tasks["release_lock"]
    assert release.is_teardown and release.trigger_rule == TriggerRule.ALL_DONE_SETUP_SUCCESS
    assert "ingestion.acquire_lock" in release.upstream_task_ids  # its setup
    assert tasks["ingestion.acquire_lock"].is_setup
    assert release.retries == 2  # owner-checked and idempotent
    # on_failure_fail_dagrun would make the teardown a leaf, and its success would hide a failed run
    assert not release.on_failure_fail_dagrun
    assert tasks["ingestion.resolve_report"].trigger_rule == TriggerRule.NONE_FAILED
    # the run's state comes from its leaves (teardowns aside): gold validation, and the anomaly alert after resolve
    # (not behind continue_after, so it also runs on a stop_after run). Every other task is upstream of one,
    # so any failure fails the run.
    leaves = {
        t.task_id
        for t in dag.tasks
        if not t.is_teardown and all(tasks[d].is_teardown for d in t.downstream_task_ids)
    }
    assert leaves == {"gold.validate_gold", "ingestion.alert_anomalies"}
    assert upstream("ingestion.check_anomalies") == {"ingestion.resolve_report"}
    assert upstream("ingestion.alert_anomalies") == {"ingestion.check_anomalies"}


def test_schedule_and_params(dag):
    assert dag.max_active_runs == 1 and dag.catchup is False
    # started by cms_nh_release_check through the asset (spec §2.0), or by hand; never on a clock
    assert [a.name for _, a in dag.timetable.asset_condition.iter_assets()] == ["cms_nh_release"]
    assert set(dag.params) == {"mode", "calibrate", "stop_after", "entry_ids", "gold_checks"}
    assert dag.params["mode"] == "monthly" and dag.params["entry_ids"] == ""
    assert (
        dag.params["gold_checks"] == "enforce"
    )  # a failed verification check stops gold unless a run says report


def test_alerts_are_wired(dag):
    tasks = {t.task_id: t for t in dag.tasks}
    assert on_dag_failure in _callbacks(dag.on_failure_callback)  # once per failed run
    # a teardown never fails the run, so a failed release alerts on its own
    assert on_release_failure in _callbacks(tasks["release_lock"].on_failure_callback)
    assert on_mirror_failure in _callbacks(tasks["mirror_metadata"].on_failure_callback)
    check = tasks["ingestion.check_anomalies"]
    assert " anomalies --severity error --new-only " in check.command and check.do_xcom_push
    # silver's last output line lists the partitions built without new CMS columns (spec §3.2)
    assert tasks["silver.build_silver"].do_xcom_push and tasks["silver.build_silver"].xcom_all
    assert tasks["silver.alert_new_headers"].upstream_task_ids == {"silver.build_silver"}
    # a hung gold run would hold the lock; the timeout fails it, and the DAG callback alerts
    assert tasks["gold.build_gold"].execution_timeout == timedelta(hours=2)


def test_every_task_and_the_run_have_a_time_limit(dag):
    # L5: a hung task fails (and retries) instead of keeping the VM up; release_lock still runs as the teardown
    limits = {t.task_id: t.execution_timeout for t in dag.tasks}
    assert all(limits.values()), [k for k, v in limits.items() if not v]
    assert limits.pop("gold.build_gold") == timedelta(hours=2)
    assert limits.pop("release_lock") == timedelta(minutes=10)
    # release_lock waits for the mirror: one retry and 5 min keep that wait short (2 x 5 min + 1 min)
    assert limits.pop("mirror_metadata") == timedelta(minutes=5)
    mirror = next(t for t in dag.tasks if t.task_id == "mirror_metadata")
    assert (mirror.retries, mirror.retry_delay) == (1, timedelta(minutes=1))
    assert set(limits.values()) == {timedelta(minutes=60)}
    # the backstop outlasts any one task hanging on every try (gold: 3 x 2 h + 2 retry delays) plus the rest of a
    # full backfill (about 1 h on the VM, T25), so a hang fails as its own task
    assert dag.dagrun_timeout == timedelta(hours=8)
    worst = max(
        (t.retries + 1) * t.execution_timeout + t.retries * t.retry_delay for t in dag.tasks
    )
    assert dag.dagrun_timeout - worst >= timedelta(hours=1)


def _callbacks(value):
    return value if isinstance(value, list) else [value]


def test_validation_runs_after_silver_and_gold_and_gold_is_published_only_once_validated(dag):
    tasks = {t.task_id: t for t in dag.tasks}
    silver = tasks["silver.validate_silver"].command
    assert " validate --layer silver " in silver
    # a monthly run checks the latest month; a backfill checks every month against the one before
    assert "{{ '--all-months' if params.mode == 'backfill' else '' }}" in silver
    assert " validate --layer gold " in tasks["gold.validate_gold"].command
    assert " gold --checks {{ params.gold_checks }} " in tasks["gold.build_gold"].command
    outlets = {t.task_id: [a.name for a in t.outlets] for t in dag.tasks if t.outlets}
    assert outlets["gold.validate_gold"] == [
        "cms_nh_gold"
    ]  # emitted only when the gold passed validation
    assert "gold.build_gold" not in outlets


def test_gold_takes_the_heavy_pool(dag):
    # cms_nh_ml's train and tune take the same pool (W6), so gold never runs next to them
    pools = {t.task_id: t.pool for t in dag.tasks if t.pool == HEAVY_POOL}
    assert pools == {"gold.build_gold": HEAVY_POOL}
