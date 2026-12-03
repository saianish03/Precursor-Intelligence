"""cms_nh_agents (AGENTS_PLAN L10, L11): scheduled on cms_nh_scores, created paused; build_evidence and build_corpus,
independent, then prebuild_briefs after build_evidence, each one `agents` command in the pipeline image. Runs in the airflow
image (conftest.py)."""

from datetime import timedelta

import pytest
from airflow.models.dagbag import DagBag
from utils.alerts import on_dag_failure
from utils.pipeline_operator import HEAVY_POOL, PipelineDockerOperator

DAG_ID = "cms_nh_agents"


@pytest.fixture(scope="module")
def dag(dags_dir):
    mp = pytest.MonkeyPatch()
    mp.setenv("PI_PIPELINE_ENV", "dev")
    bag = DagBag(dag_folder=str(dags_dir), include_examples=False)
    mp.undo()
    assert bag.import_errors == {}
    return bag.dags[DAG_ID]


def test_schedule_and_params(dag):
    # started by cms_nh_ml's publish through the asset, or by hand; never on a clock
    assert [a.name for _, a in dag.timetable.asset_condition.iter_assets()] == ["cms_nh_scores"]
    assert dag.catchup is False and dag.max_active_runs == 1
    assert dag.is_paused_upon_creation is True
    assert dag.default_args["retries"] == 2
    callbacks = dag.on_failure_callback
    assert on_dag_failure in (callbacks if isinstance(callbacks, list) else [callbacks])
    assert set(dag.params) == {"v"}
    assert dag.params["v"] is None  # the newest published month
    assert "agents" in dag.tags


def test_the_tasks_are_the_agents_commands_and_the_builds_independent(dag):
    tasks = {t.task_id: t for t in dag.tasks}
    assert set(tasks) == {"build_evidence", "build_corpus", "prebuild_briefs"}
    for task in tasks.values():
        assert isinstance(task, PipelineDockerOperator), task.task_id
        assert task.pool != HEAVY_POOL  # MBs, not GBs: it never waits for gold or a fit
    evidence = tasks["build_evidence"].command
    assert evidence.startswith("precursor-pipeline agents build-evidence ")
    assert "{{ '--v ' ~ params.v if params.v else '' }}" in evidence
    assert evidence.endswith("--env dev --run-id {{ run_id }}")
    # build-corpus publishes a new version only when its passages change; it takes no run id
    assert tasks["build_corpus"].command == "precursor-pipeline agents build-corpus --env dev"
    # the builds share nothing, so an evidence failure never holds back the corpus (or the other way round)
    for build in ("build_evidence", "build_corpus"):
        assert tasks[build].upstream_task_ids == set()
    assert tasks["build_evidence"].downstream_task_ids == {"prebuild_briefs"}
    # Agent 1 runs without Agent 2, so the briefs don't read the corpus: a corpus failure doesn't cost them
    assert tasks["build_corpus"].downstream_task_ids == set()


def test_the_prebuild_runs_after_the_evidence_once_on_the_shared_cache(dag):
    task = dag.get_task("prebuild_briefs")
    assert task.upstream_task_ids == {"build_evidence"}
    # its $3 spend stop is per process: a retry would spend another $3
    assert task.retries == 0
    assert task.execution_timeout == timedelta(minutes=45)
    # the fixture's env is dev: in memory and nothing to brief, so a local run never calls Vertex
    dev = "precursor-pipeline agents prebuild-briefs --env dev --top 0 --book-top-n 0"
    assert task.command == dev
    assert task.environment["PI_AGENTS_CACHE_BACKEND"] == "memory"


def test_in_prod_the_prebuild_fills_the_apis_cache(dags_dir):
    mp = pytest.MonkeyPatch()
    mp.setenv("PI_PIPELINE_ENV", "prod")
    try:
        bag = DagBag(dag_folder=str(dags_dir), include_examples=False)
    finally:
        mp.undo()
    task = bag.dags[DAG_ID].get_task("prebuild_briefs")
    assert task.command == "precursor-pipeline agents prebuild-briefs --env prod"
    assert task.environment["PI_AGENTS_CACHE_BACKEND"] == "gcs"


def test_every_task_and_the_run_have_a_time_limit(dag):
    # a hung task fails (and retries) instead of keeping the VM up; the run's backstop outlasts both hanging
    timeouts = {timedelta(minutes=30), timedelta(minutes=45)}  # the builds; the pre-build
    assert {t.execution_timeout for t in dag.tasks} == timeouts
    worst = sum(
        ((t.retries + 1) * t.execution_timeout + t.retries * t.retry_delay for t in dag.tasks),
        timedelta(),
    )
    assert dag.dagrun_timeout == timedelta(hours=5) and dag.dagrun_timeout > worst
