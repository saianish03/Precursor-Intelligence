"""cms_nh_ml (ML spec §15): schedule, params, the ml commands, the branches, trigger rules, the heavy pool and the
notify summary. Runs in the airflow image (conftest.py)."""

import json
from datetime import timedelta

import pytest
from airflow.models.dagbag import DagBag
from utils.alerts import on_dag_failure, on_mirror_failure
from utils.pipeline_operator import HEAVY_POOL, PipelineDockerOperator

DAG_ID = "cms_nh_ml"
COMMANDS = {
    "decide": "decide --mode {{ params.mode }}",
    "prepare": "prepare",
    "tune": "tune",
    "train": "train --mode {{ params.mode }}",
    "evaluate": "evaluate --mode {{ params.mode }}",
    "gate": "gate --mode {{ params.mode }}",
    # the tuned challenger (§12.2, §13): the same commands; the run's RETUNE decision makes them the tuned ones
    "tuned_train": "train --mode {{ params.mode }}",
    "tuned_evaluate": "evaluate --mode {{ params.mode }}",
    "tuned_gate": "gate --mode {{ params.mode }}",
    "promote": "promote",
    "score": "score --mode {{ params.mode }}",
    "publish": "publish --mode {{ params.mode }}",
    "monitor": "monitor",
}


@pytest.fixture(scope="module")
def bag(dags_dir):
    mp = pytest.MonkeyPatch()
    mp.setenv("PI_PIPELINE_ENV", "dev")
    bag = DagBag(dag_folder=str(dags_dir), include_examples=False)
    mp.undo()
    assert bag.import_errors == {}
    return bag


@pytest.fixture(scope="module")
def dag(bag):
    return bag.dags[DAG_ID]


def lines(obj):
    return [
        "2026-11-15 INFO starting",
        json.dumps(obj),
        json.dumps({"level": "INFO", "message": "done"}),
    ]


def test_schedule_and_params(dag):
    assert [a.name for _, a in dag.timetable.asset_condition.iter_assets()] == ["cms_nh_gold"]
    assert dag.catchup is False and dag.max_active_runs == 1
    assert dag.is_paused_upon_creation is True
    assert dag.default_args["retries"] == 2
    callbacks = dag.on_failure_callback
    assert on_dag_failure in (callbacks if isinstance(callbacks, list) else [callbacks])
    assert dag.params.get_param("mode").schema["enum"] == [
        "auto",
        "retrain",
        "retune",
        "score_only",
        "promote",
    ]
    assert dag.params["mode"] == "auto" and dag.params["allow_unverified"] is None
    assert dag.params["retune_followup"] is False  # only retune_run's conf sets it


@pytest.mark.parametrize("task_id", sorted(COMMANDS))
def test_every_container_task_is_one_ml_command(dag, task_id):
    t = dag.get_task(task_id)
    assert isinstance(t, PipelineDockerOperator)
    assert t.command.startswith(f"precursor-pipeline ml {COMMANDS[task_id]}")
    assert t.command.endswith("--env dev --run-id {{ run_id }}")
    assert t.image == "precursor-pipeline:latest"


def test_wiring_and_trigger_rules(dag):
    up = {t.task_id: t.upstream_task_ids for t in dag.tasks}
    assert up == {
        "start": set(),
        "decide": {"start"},
        "go": {"decide"},
        "prepare": {"go"},
        "path": {"decide", "prepare"},
        "tune": {"path"},
        "tuned_train": {"tune"},
        "tuned_evaluate": {"tuned_train"},
        "tuned_gate": {"tuned_evaluate"},
        "train": {"path"},
        "evaluate": {"train"},
        "gate": {"evaluate"},
        "promote": {"path"},
        "score": {"path", "gate", "promote"},
        "scored": {"score"},
        "publish": {"scored"},
        "monitor": {"publish", "score"},
        "retune_requested": {"monitor"},
        "retune_run": {"retune_requested"},
        "scores_ready": {"publish", "monitor"},
        "notify": {"decide", "monitor", "tuned_gate", "retune_run", "scores_ready"},
        "mirror_metadata": {"notify", "start"},
    }
    rules = {t.task_id: t.trigger_rule for t in dag.tasks}
    for task_id in ("score", "monitor"):
        assert rules[task_id] == "none_failed_min_one_success"
    assert rules["notify"] == "none_failed"
    # emitted after monitor, which writes status/latest.json for cms_nh_agents; skipped with publish (all_success)
    assert not dag.get_task("publish").outlets
    assert [a.name for a in dag.get_task("scores_ready").outlets] == ["cms_nh_scores"]
    assert rules["scores_ready"] == "all_success"


def test_the_run_ends_with_the_metadata_mirror_as_a_teardown(dag):
    # data spec §0.6, §15.3: the mirror copies this run's ml_runs rows to BigQuery. As the teardown of a no-op setup
    # it runs once every task is done (a failed or skipped run too) and never decides the run's state
    start, mirror = dag.get_task("start"), dag.get_task("mirror_metadata")
    assert start.is_setup and type(start).__name__ == "EmptyOperator"
    assert mirror.is_teardown and mirror.trigger_rule == "all_done_setup_success"
    assert not mirror.on_failure_fail_dagrun
    assert isinstance(mirror, PipelineDockerOperator)
    assert mirror.command == "precursor-pipeline mirror-metadata --env dev --run-id {{ run_id }}"
    assert (mirror.retries, mirror.retry_delay) == (1, timedelta(minutes=1))
    callbacks = mirror.on_failure_callback
    assert on_mirror_failure in (callbacks if isinstance(callbacks, list) else [callbacks])
    # the run's state still comes from notify alone: every other task is upstream of it
    leaves = {
        t.task_id
        for t in dag.tasks
        if not t.is_teardown and all(dag.get_task(d).is_teardown for d in t.downstream_task_ids)
    }
    assert leaves == {"notify"}


def test_monitor_runs_when_score_wrote_nothing(dag):
    # #73 B1: a False short-circuit skips every task directly downstream of it, whatever its trigger rule, so
    # `scored` may gate only `publish`. monitor hangs off `score` and `publish`: none failed and score succeeded, so
    # it runs on the first version (no champion yet) and refreshes status/latest.json
    assert dag.get_task("scored").downstream_task_ids == {"publish"}
    assert dag.get_task("monitor").trigger_rule == "none_failed_min_one_success"


HEAVY = {"train": 45, "tune": 90, "evaluate": 60, "tuned_train": 45, "tuned_evaluate": 60}


@pytest.mark.parametrize(("task_id", "minutes"), sorted(HEAVY.items()))
def test_the_heavy_tasks_share_gold_s_pool_with_a_timeout_and_no_retry(dag, bag, task_id, minutes):
    t = dag.get_task(task_id)
    assert t.pool == HEAVY_POOL == bag.dags["cms_nh_pipeline"].get_task("gold.build_gold").pool
    assert t.retries == 0  # a hung fit alerts instead of holding the slot twice
    assert t.execution_timeout.total_seconds() == minutes * 60


def test_every_task_and_the_run_have_a_time_limit(dag):
    # L5: every task is bounded (the heavy ones by their own limits, above); the run's backstop outlasts any one task
    # hanging on every try plus the longest measured run (10 min), and this DAG holds no run lock to leave behind
    limits = {t.task_id: t.execution_timeout for t in dag.tasks}
    assert all(limits.values()), [k for k, v in limits.items() if not v]
    assert limits.pop("mirror_metadata") == timedelta(minutes=5)
    assert {v for k, v in limits.items() if k not in HEAVY} == {timedelta(minutes=60)}
    assert dag.dagrun_timeout == timedelta(hours=4)
    worst = max(
        (t.retries + 1) * t.execution_timeout + t.retries * t.retry_delay for t in dag.tasks
    )
    assert dag.dagrun_timeout - worst >= timedelta(minutes=30)


def test_outputs_are_kept_for_the_branches_and_notify(dag):
    for task_id in ("decide", "score", "monitor", "tuned_gate"):
        t = dag.get_task(task_id)
        assert t.do_xcom_push and t.xcom_all


@pytest.mark.parametrize("task_id", ["decide", "promote"])  # decide checks the request first
def test_promote_gets_version_and_reason_from_the_params_through_the_environment(dag, task_id):
    t = dag.get_task(task_id)
    assert "environment" in t.template_fields
    assert "params.version" in t.environment["PI_ML_VERSION"]
    assert t.environment["PI_ML_REASON"] == "{{ params.reason }}"
    assert "PI_ML" not in t.command


@pytest.mark.parametrize(
    ("decision", "proceed", "expected_go", "expected_path"),
    [
        ("SKIP", False, None, None),
        ("RETRAIN", True, "prepare", ["train", "score"]),
        ("RETUNE", True, "prepare", ["tune"]),  # then the tuned challenger; nothing is scored
        ("PROMOTE", True, "prepare", ["promote", "score"]),
        ("SCORE", True, "prepare", ["score"]),
    ],
)
def test_the_branches_follow_decide(dag, decision, proceed, expected_go, expected_path):
    out = lines({"decision": decision, "proceed": proceed, "reason": "r"})
    assert dag.get_task("go").python_callable(out) == expected_go
    if expected_path:
        assert dag.get_task("path").python_callable(out) == expected_path


@pytest.mark.parametrize(("skipped", "expected"), [(True, False), (False, True)])
def test_publish_runs_only_when_score_scored(dag, skipped, expected):
    assert dag.get_task("scored").python_callable(lines({"skipped": skipped})) is expected


class FakeTi:
    def __init__(self, outputs):
        self.outputs = outputs

    def xcom_pull(self, task_ids):
        return self.outputs.get(task_ids)


@pytest.mark.parametrize(
    ("outputs", "subject"),
    [
        (
            {
                "monitor": lines(
                    {"decision": "RETRAIN", "v": "2026-10", "flags": [], "retune_requested": False}
                )
            },
            "[cms_nh_ml] RETRAIN 2026-10",
        ),
        (
            {
                "decide": lines(
                    {"decision": "SKIP", "proceed": False, "v": "2026-10", "reason": "nothing new"}
                )
            },
            "[cms_nh_ml] SKIP 2026-10",
        ),
        (
            {
                "decide": lines(
                    {
                        "decision": "RETUNE",
                        "proceed": True,
                        "v": "2026-10",
                        "reason": "re-tune requested",
                    }
                )
            },
            "[cms_nh_ml] RETUNE 2026-10",
        ),
        (  # a re-tune run: the tuned challenger's gate, not decide's line
            {
                "decide": lines({"decision": "RETUNE", "proceed": True, "v": "2026-10"}),
                "tuned_gate": lines(
                    {
                        "decision": "RETUNE",
                        "v": "2026-10",
                        "gate_outcome": "hold",
                        "failed_gates": ["G5"],
                    }
                ),
            },
            "[cms_nh_ml] RETUNE 2026-10: held (G5)",
        ),
    ],
)
def test_notify_emails_monitor_s_summary_or_decide_s_without_monitor(
    dag, monkeypatch, outputs, subject
):
    fn = dag.get_task("notify").python_callable
    sent = []
    context = {"ti": FakeTi(outputs), "dag": dag, "run_id": "manual__1"}
    monkeypatch.setitem(fn.__globals__, "send", lambda s, b: sent.append((s, b)))
    monkeypatch.setitem(fn.__globals__, "get_current_context", lambda: context)
    fn()
    assert [s for s, _ in sent] == [subject]


@pytest.mark.parametrize(
    ("mode", "requested", "expected"),
    [
        ("auto", True, True),  # §12.2: the follow-up run re-tunes once the month's work is done
        ("auto", False, False),
        ("retrain", True, False),  # only an automatic run starts another
        ("score_only", True, False),
    ],
)
def test_an_auto_run_that_requested_a_retune_starts_one_follow_up_run(
    dag, monkeypatch, mode, requested, expected
):
    fn = dag.get_task("retune_requested").python_callable
    monkeypatch.setitem(fn.__globals__, "get_current_context", lambda: {"params": {"mode": mode}})
    summary = {"decision": "RETRAIN", "v": "2026-10", "flags": [], "retune_requested": requested}
    assert fn(lines(summary), "true") is expected


def test_the_ml_auto_retune_variable_switches_off_only_the_follow_up_run(dag, monkeypatch):
    # monitor's request stays in its summary, row, status file and email; only the automatic run is switched
    check = dag.get_task("retune_requested")
    assert check.op_args[1] == "{{ var.value.get('ml_auto_retune', 'true') }}"
    fn = check.python_callable
    monkeypatch.setitem(fn.__globals__, "get_current_context", lambda: {"params": {"mode": "auto"}})
    summary = lines(
        {"decision": "SCORE", "v": "2026-11", "flags": ["drift:x"], "retune_requested": True}
    )
    assert fn(summary, "false") is False and fn(summary, " False ") is False
    assert fn(summary, "true") is True
    with pytest.raises(ValueError, match="ml_auto_retune"):
        fn(summary, "flase")  # a typo fails the run (and alerts) instead of leaving the re-tune on


def test_the_follow_up_is_this_dag_in_auto_mode_and_never_twice(dag):
    check, follow_up = dag.get_task("retune_requested"), dag.get_task("retune_run")
    assert type(follow_up).__name__ == "TriggerDagRunOperator"
    assert follow_up.trigger_dag_id == DAG_ID
    assert follow_up.conf == {"mode": "auto", "retune_followup": True}
    # decide re-tunes an auto run only when it is this follow-up (a manual auto never does)
    assert (
        "{{ '--retune-followup' if params.retune_followup else '' }}"
        in dag.get_task("decide").command
    )
    assert follow_up.retries == 0  # a retried trigger could start a second run
    assert not follow_up.wait_for_completion  # max_active_runs=1: it starts once this run ends
    # a False check skips only the trigger: notify still emails this run's summary
    assert check.ignore_downstream_trigger_rules is False
