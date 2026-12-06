"""The ML runs' Cloud Monitoring metrics: what infra/terraform/envs/prod/ml_observability.tf alerts on and charts
(docs/ML_PIPELINE.md, "Alerts and dashboard in Cloud Monitoring").

The task containers on the VM log to local Docker files, not to Cloud Logging, so a log-based metric would never see
them. A run writes its gauges to the Cloud Monitoring API itself instead, as sa-pipeline (``roles/monitoring.metricWriter``),
with the token from the VM's metadata server. One point per series per run:

- ``drift_flags{kind}`` (``monitor``): how many flags of each kind the run raised (``drift:<feature>`` is kind
  ``drift``), and 0 for each kind it didn't, so a clean run shows as zeros;
- ``retrain_triggered{path}``: 1 when ``decide`` chose RETRAIN or RETUNE, or when ``monitor`` requested a re-tune
  (``retune_requested``);
- ``test_pr_auc`` (``monitor``, on a run that trained and evaluated a model): that model's test PR-AUC.

On only when ``PI_ML_METRICS_PROJECT`` names the project: docker-compose.vm.yaml sets it for the VM's stack, and a
trial prefix's env file sets it empty (infra/vm/pi-deploy). A laptop, the tests and a trial run write nothing. A
write never fails the run: an error is one warning.

This module is outside the recipe packages (training/mlflow_log.py, ``RECIPE_PACKAGES``) and reads nothing from
``configs/ml.yaml``, so turning metrics on or off never changes the recipe hash, which would make the next run
retrain.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

log = logging.getLogger(__name__)

PROJECT_ENV = "PI_ML_METRICS_PROJECT"
METRIC_PREFIX = "custom.googleapis.com/precursor/ml/"
FLAG_KINDS = ("drift", "skew", "regime", "stale_champion", "score_drift", "performance")
RETRAIN_PATHS = ("RETRAIN", "RETUNE")
TIMEOUT_S = 10


@dataclass(frozen=True)
class Point:
    metric: str  # the name after METRIC_PREFIX
    value: int | float  # an int is an INT64 gauge, a float a DOUBLE one
    labels: dict[str, str] = field(default_factory=dict)


def monitor_points(
    flags: Sequence[str], retune_requested: bool, test_pr_auc: float | None
) -> list[Point]:
    """``monitor``'s points: the flags by kind (a kind added later is counted under its own name), the re-tune
    request, and the evaluated model's test PR-AUC."""
    counts: dict[str, int] = dict.fromkeys(FLAG_KINDS, 0)
    for flag in flags:
        kind = flag.split(":", 1)[0]
        counts[kind] = counts.get(kind, 0) + 1
    points = [Point("drift_flags", n, {"kind": kind}) for kind, n in counts.items()]
    if retune_requested:
        points.append(Point("retrain_triggered", 1, {"path": "retune_requested"}))
    if test_pr_auc is not None:
        points.append(Point("test_pr_auc", float(test_pr_auc)))
    return points


def decide_points(decision: str) -> list[Point]:
    """``decide``'s point: 1 on the path it chose when that path trains a model."""
    return [Point("retrain_triggered", 1, {"path": decision})] if decision in RETRAIN_PATHS else []


def write(points: Sequence[Point], *, session: Callable[[], Any] | None = None) -> None:
    """Writes ``points`` to the project in ``PI_ML_METRICS_PROJECT``; nothing when it is unset or empty."""
    project = os.environ.get(PROJECT_ENV, "")
    if not project or not points:
        return
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    body = {"timeSeries": [_series(p, project, now) for p in points]}
    try:
        answer = (session or _session)().post(
            f"https://monitoring.googleapis.com/v3/projects/{project}/timeSeries",
            json=body,
            timeout=TIMEOUT_S,
        )
        if answer.status_code >= 300:
            log.warning(
                "Cloud Monitoring refused %d ML metric points: %s %s",
                len(points),
                answer.status_code,
                answer.text[:300],
            )
    except (
        Exception
    ) as exc:  # observability must never fail the run: no credentials, no network, a timeout
        log.warning("ML metrics weren't written to Cloud Monitoring: %r", exc)


def _session() -> Any:
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    return AuthorizedSession(credentials)  # type: ignore[no-untyped-call]


def _series(point: Point, project: str, now: str) -> dict[str, Any]:
    double = isinstance(point.value, float)
    return {
        "metric": {"type": METRIC_PREFIX + point.metric, "labels": point.labels},
        "resource": {"type": "global", "labels": {"project_id": project}},
        "metricKind": "GAUGE",
        "valueType": "DOUBLE" if double else "INT64",
        "points": [
            {
                "interval": {"endTime": now},
                "value": {"doubleValue": point.value}
                if double
                else {"int64Value": str(point.value)},
            }
        ],
    }
