"""infra/terraform/envs/prod/ml_observability.tf alerts on and charts the gauges monitoring/metrics.py really writes.

A metric renamed on one side, a label key changed, or a value type that doesn't match would leave an alert that never
fires (or a write Cloud Monitoring refuses), with no error until a drift flag goes unnoticed. These tests read the .tf
file as text.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from precursorintelligence.monitoring import metrics
from precursorintelligence.monitoring.status import RETUNE_FLAGS

ROOT = Path(__file__).resolve().parents[2]
TF = (ROOT / "infra/terraform/envs/prod/ml_observability.tf").read_text(encoding="utf-8")

# every point a run can write: all flag kinds, a re-tune request, a PR-AUC, and both training paths
WRITTEN = [
    *metrics.monitor_points(
        [f"{k}:x" for k in metrics.FLAG_KINDS], retune_requested=True, test_pr_auc=0.4
    ),
    *(p for d in metrics.RETRAIN_PATHS for p in metrics.decide_points(d)),
]


def _one(pattern: str, text: str = TF) -> str:
    match = re.search(pattern, text)
    assert match, pattern
    return match.group(1)


def _descriptors() -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for block in re.findall(
        r'resource "google_monitoring_metric_descriptor" "\w+" \{(.*?)\n\}', TF, re.S
    ):
        found[_one(r'type\s*=\s*"\$\{local\.ml_metric\}/(\w+)"', block)] = {
            "value_type": _one(r'value_type\s*=\s*"(\w+)"', block),
            "labels": set(re.findall(r'key\s*=\s*"(\w+)"', block)),
        }
    return found


def test_the_metric_prefix_is_the_one_metrics_py_writes() -> None:
    prefix = _one(r'ml_metric\s*=\s*"([^"]+)"')
    assert f"{prefix}/" == metrics.METRIC_PREFIX


def test_every_written_metric_has_a_descriptor_with_its_labels_and_value_type() -> None:
    descriptors = _descriptors()
    for point in WRITTEN:
        d = descriptors[point.metric]
        assert set(point.labels) == d["labels"], point
        assert d["value_type"] == ("DOUBLE" if isinstance(point.value, float) else "INT64"), point
    assert set(descriptors) == {
        p.metric for p in WRITTEN
    }  # no descriptor for a metric nobody writes


def test_the_promql_names_are_the_descriptors_types() -> None:
    names = dict(re.findall(r'(\w+)\s*=\s*"custom_googleapis_com:precursor_ml_(\w+)"', TF))
    assert set(names.values()) == set(_descriptors())


def test_the_drift_alert_fires_on_exactly_the_flags_that_request_a_retune() -> None:
    kinds = _one(r'ml_retune_kinds\s*=\s*"([^"]+)"')
    assert set(kinds.split("|")) == {f.rstrip(":") for f in RETUNE_FLAGS}
    assert set(kinds.split("|")) <= set(metrics.FLAG_KINDS)


def test_both_alerts_notify_the_team() -> None:
    policies = re.findall(
        r'resource "google_monitoring_alert_policy" "(ml_\w+)" \{(.*?)\n\}', TF, re.S
    )
    assert {name for name, _ in policies} == {"ml_drift_flagged", "ml_retraining_triggered"}
    for name, body in policies:
        assert "notification_channels = var.alert_notification_channels" in body, name
        # its own subject line: the default one ends "on __missing__" for an aggregated PromQL query
        subject = _one(r'subject\s*=\s*"([^"]+)"', body)
        assert subject.startswith("[Precursor ML] ") and len(subject.encode()) <= 255, name


def test_every_query_names_the_resource_type_metrics_py_writes() -> None:
    """A custom metric can be written against many resource types, so Cloud Monitoring refuses a PromQL alert on it
    without a monitored_resource matcher (400 "must specify a label matcher on the 'monitored_resource' label")."""
    written = metrics._series(metrics.Point("drift_flags", 0), "p", "t")["resource"]["type"]
    assert _one(r'ml_resource\s*=\s*"monitored_resource=\\"(\w+)\\""') == written
    uses = re.findall(r"\$\{local\.ml_promql\.\w+\}(\{[^}]*\})?", TF)
    assert len(uses) == 5  # two alerts, three charts
    assert all(u.startswith("{${local.ml_resource}") for u in uses), uses
