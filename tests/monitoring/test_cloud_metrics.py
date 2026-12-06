"""monitoring/metrics: the ML runs' Cloud Monitoring gauges (what ml_observability.tf alerts on), with no network: a fake
session records the request."""

import json
import logging

import pytest
from make_ml_gold import ml_config

from precursorintelligence.common.config import load_feature_registry
from precursorintelligence.monitoring import metrics
from precursorintelligence.monitoring.decide import run_decide
from precursorintelligence.monitoring.metrics import FLAG_KINDS, Point
from precursorintelligence.monitoring.status import run_monitor

PROJECT = "precursor-intel-mlops"


class FakeSession:
    def __init__(self, status=200, fail=None):
        self.status, self.fail, self.posts = status, fail, []

    def __call__(self):  # the factory metrics.write calls
        if self.fail:
            raise self.fail
        return self

    def post(self, url, json, timeout):
        self.posts.append({"url": url, "body": json, "timeout": timeout})
        return type("Answer", (), {"status_code": self.status, "text": '{"error": "denied"}'})()


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv(metrics.PROJECT_ENV, PROJECT)


def values(points):
    return {(p.metric, tuple(sorted(p.labels.items()))): p.value for p in points}


def test_a_run_with_flags_counts_them_by_kind_and_writes_zeros_for_the_rest():
    flags = ["drift:sev_points_12m", "drift:hprd_total", "skew:hprd_total"]
    got = values(metrics.monitor_points(flags, retune_requested=True, test_pr_auc=0.41))
    assert got[("drift_flags", (("kind", "drift"),))] == 2
    assert got[("drift_flags", (("kind", "skew"),))] == 1
    for kind in set(FLAG_KINDS) - {"drift", "skew"}:
        assert got[("drift_flags", (("kind", kind),))] == 0
    assert got[("retrain_triggered", (("path", "retune_requested"),))] == 1
    assert got[("test_pr_auc", ())] == 0.41


def test_a_clean_run_writes_only_zeros():
    points = metrics.monitor_points([], retune_requested=False, test_pr_auc=None)
    assert {p.metric for p in points} == {"drift_flags"}
    assert {p.labels["kind"] for p in points} == set(FLAG_KINDS)
    assert all(p.value == 0 for p in points)


def test_a_kind_added_later_is_counted_under_its_own_name():
    got = values(metrics.monitor_points(["new_signal:x"], retune_requested=False, test_pr_auc=None))
    assert got[("drift_flags", (("kind", "new_signal"),))] == 1


@pytest.mark.parametrize(
    "decision, path",
    [
        ("RETRAIN", "RETRAIN"),
        ("RETUNE", "RETUNE"),
        ("SCORE", None),
        ("SKIP", None),
        ("REFUSE", None),
        ("PROMOTE", None),
    ],
)
def test_decide_writes_retraining_triggered_only_when_it_trains(decision, path):
    points = metrics.decide_points(decision)
    assert points == ([Point("retrain_triggered", 1, {"path": path})] if path else [])


def test_off_unless_the_project_is_set(monkeypatch):
    session = FakeSession()
    for value in (None, ""):  # unset (a laptop, the tests), or empty (a trial prefix's env file)
        if value is None:
            monkeypatch.delenv(metrics.PROJECT_ENV, raising=False)
        else:
            monkeypatch.setenv(metrics.PROJECT_ENV, value)
        metrics.write([Point("drift_flags", 1, {"kind": "drift"})], session=session)
    assert session.posts == []


def test_writes_one_request_with_a_gauge_per_point(on):
    session = FakeSession()
    metrics.write(
        [Point("drift_flags", 2, {"kind": "drift"}), Point("test_pr_auc", 0.41)], session=session
    )
    [post] = session.posts
    assert post["url"] == f"https://monitoring.googleapis.com/v3/projects/{PROJECT}/timeSeries"
    assert post["timeout"] == metrics.TIMEOUT_S
    flags, pr_auc = post["body"]["timeSeries"]
    assert flags["metric"] == {
        "type": "custom.googleapis.com/precursor/ml/drift_flags",
        "labels": {"kind": "drift"},
    }
    assert flags["resource"] == {"type": "global", "labels": {"project_id": PROJECT}}
    assert (flags["metricKind"], flags["valueType"]) == ("GAUGE", "INT64")
    assert flags["points"][0]["value"] == {"int64Value": "2"}
    assert flags["points"][0]["interval"]["endTime"].endswith("Z")
    assert (pr_auc["valueType"], pr_auc["points"][0]["value"]) == ("DOUBLE", {"doubleValue": 0.41})
    json.dumps(post["body"])  # the body is plain JSON


@pytest.mark.parametrize(
    "session",
    [FakeSession(status=403), FakeSession(fail=RuntimeError("no credentials"))],
    ids=["refused", "no credentials"],
)
def test_a_failed_write_is_one_warning_and_never_fails_the_run(on, session, caplog):
    with caplog.at_level(logging.WARNING, logger=metrics.__name__):
        metrics.write([Point("drift_flags", 1, {"kind": "drift"})], session=session)
    [record] = caplog.records
    assert record.levelno == logging.WARNING


def test_monitor_writes_its_flags_when_metrics_are_on(trained, on, monkeypatch):
    session = FakeSession()
    monkeypatch.setattr(metrics, "_session", session)
    strict = trained.cfg.model_copy(
        update={"monitor": trained.cfg.monitor.model_copy(update={"feature_psi_max": -1.0})}
    )
    out = run_monitor(
        trained.store(),
        trained.meta(),
        ml_run_id=trained.run_id,
        cfg=strict,
        registry=load_feature_registry(),
    )
    [post] = session.posts
    written = {
        (s["metric"]["type"].rsplit("/", 1)[1], s["metric"]["labels"].get("kind")): s["points"][0][
            "value"
        ]
        for s in post["body"]["timeSeries"]
    }
    skew = sum(f.startswith("skew:") for f in out.status["flags"])
    assert skew and written[("drift_flags", "skew")] == {"int64Value": str(skew)}
    assert written[("drift_flags", "drift")] == {
        "int64Value": "0"
    }  # no scores this run, so no key features


def test_a_retune_run_writes_retraining_triggered_and_a_scoring_run_nothing(
    store, meta, on, monkeypatch
):
    """mode=retune (the demo's run, which has no monitor task) fires the alert through decide alone."""
    session = FakeSession()
    monkeypatch.setattr(metrics, "_session", session)
    meta.append("ml_runs", [{"ml_run_id": "old", "action": "promote", "champion_version_after": 3}])
    for run_id, mode in (("manual__t", "retune"), ("manual__s", "score_only")):
        run_decide(
            store,
            meta,
            ml_run_id=run_id,
            cfg=ml_config(),
            registry=load_feature_registry(),
            mode=mode,
        )
    [post] = session.posts  # score_only chose SCORE: no point, no request
    [series] = post["body"]["timeSeries"]
    assert series["metric"] == {
        "type": "custom.googleapis.com/precursor/ml/retrain_triggered",
        "labels": {"path": "RETUNE"},
    }
