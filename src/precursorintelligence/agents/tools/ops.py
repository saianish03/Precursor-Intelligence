"""The ops tools of Agent 3, the Model Ops Analyst (docs/AGENTS_PLAN.md I1).

They read only the ops evidence ``build-evidence`` wrote into the month's folder (``evidence.contract.OPS_FILES``):

- ``ops_status``: the monitor's ``status/latest.json``, as written. Its own ``v`` can be another month than the one
  being served; it is absent when ``monitor`` had not written it;
- ``ops_gates``: the gate run that registered the scoring model, with its gate results;
- ``ops_evaluation``: that run's ``evaluation.json``.

Never Postgres (``ml_runs``) or the run folders (``ml/runs/``): the API can reach neither.

Each tool returns one typed record, with its evidence ID ``ops:<kind>:<v>`` (``kind`` is status, gates, card or
drift), the served month ``v`` and the gold run (E4). ``v`` is always the served month, so B3's month check holds; a
status file of another month says so in its own field, ``status_v``. A missing file gives a record that says so
(``available`` or ``checked`` false), never None, so the report can state what it couldn't check.

Drift comes from ``ops_status``: the monitor's flag names, the score drift's PSI and mean shift, the lift drops and
the stale-champion lag. The PSI of each feature isn't in the ops evidence (the monitor puts it only in its email), so
the drift record holds the flagged names, not their values.

Every float in a record is rounded as a report would write it (``Shown``: three significant figures below 1, three
decimals from 1 up). The ops files keep the full float, which the model otherwise copied digit for digit ("PR-AUC
0.47035390579101893"). The model and the checks see the same rounded value, so B4 compares the text with it.
"""

from __future__ import annotations

import asyncio
import math
import re
from collections.abc import Callable
from typing import Annotated, Any, Literal, TypeVar

from pydantic import AfterValidator, BaseModel, ConfigDict, field_validator

from .evidence import Record, ToolTimeout
from .source import EvidenceSource

T = TypeVar("T")

OpsKind = Literal["status", "gates", "card", "drift"]
MONTH = re.compile(r"^(20\d\d)-(0[1-9]|1[0-2])$")
STALE = re.compile(r"^stale_champion:(\d+)_months$")
# the headline metrics of the selected candidate the card carries (evidence.ops_view keeps the same names)
RANKING = ("base_rate", "pr_auc", "pr_auc_lift", "roc_auc", "precision_at_10", "lift_at_10")
PROBABILITY = ("brier", "brier_skill", "ece", "calibration_slope")


def ops_id(kind: OpsKind, v: str) -> str:
    return f"ops:{kind}:{v}"


def months_between(earlier: str | None, later: str | None) -> int | None:
    """Whole months from ``earlier`` to ``later`` (YYYY-MM), or None when either isn't a month."""
    a, b = MONTH.match(earlier or ""), MONTH.match(later or "")
    if a is None or b is None:
        return None
    return (int(b[1]) - int(a[1])) * 12 + int(b[2]) - int(a[2])


def shown(x: float) -> float:
    """``x`` as the report writes it: three significant figures below 1 (0.47035 -> 0.47, 0.000701 -> 0.000701),
    three decimals from 1 up (1.8485 -> 1.849, 14681.0 stays)."""
    if x == 0 or not math.isfinite(x):
        return x
    return round(x, max(3, 2 - math.floor(math.log10(abs(x)))))


Shown = Annotated[float, AfterValidator(shown)]
"""A float of an ops record, rounded by ``shown``."""


class _Item(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class OpsStatus(Record):
    """``ops:status:<v>``: the champion and the last decision.

    ``champion_version`` is the version that scored this month (from ``ops_gates``; from the status file when the
    gate row is missing); None means no champion yet. Its age is the months from the month its gate run registered
    it (``champion_registered_v``) to the served month. ``decision`` is the monitor's last decision (SKIP, RETRAIN,
    RETUNE, SCORE, PROMOTE or REFUSE), from a status file that may be of another month (``status_v``)."""

    available: bool  # the build has ops_status
    status_v: str | None
    status_from_other_month: bool
    champion_version: int | None
    champion_registered_v: str | None
    champion_age_months: int | None
    candidate: str | None
    decision: str | None
    gate_outcome: str | None
    failed_gates: list[str]
    scored_at: str | None
    stale_refresh: bool | None
    retune_requested: bool | None
    # whether the gold this month's scores came from passed the data checks (the evidence manifest's gold_verified,
    # from the scores manifest): false means it was published unverified and scored with allow_unverified
    gold_verified: bool
    n_facilities: int | None
    note: str | None


class GateCheck(_Item):
    gate: str
    status: Literal["pass", "fail", "skip"]
    reason: str
    values: dict[str, float | int | str | bool | None] = {}

    @field_validator("values")
    @classmethod
    def _shown(cls, values: dict[str, Any]) -> dict[str, Any]:
        """Floats rounded by ``shown``, except where rounding would make two different values equal: a failing
        0.89996 would read as its 0.9 limit, so both keep their digits (#218 review)."""
        floats = {k: v for k, v in values.items() if isinstance(v, float)}
        return {
            k: shown(v)
            if k in floats
            and not any(j != k and w != v and shown(w) == shown(v) for j, w in floats.items())
            else v
            for k, v in values.items()
        }


class GateResults(Record):
    """``ops:gates:<v>``: the gate run that registered the scoring model: each gate's status and reason, counted in
    code."""

    available: bool  # the build has ops_gates
    ml_run_id: str | None
    gates_v: str | None  # the month the gate run ran in
    action: str | None  # promote or hold
    gate_outcome: str | None  # pass or hold
    results: list[GateCheck]
    failed: list[str]
    skipped: list[str]
    n_passed: int
    n_failed: int
    n_skipped: int


class MetricInterval(_Item):
    estimate: Shown | None
    ci_low: Shown | None = None
    ci_high: Shown | None = None


class ModelCard(Record):
    """``ops:card:<v>``: the selected candidate's headline metrics from the gate run's evaluation."""

    available: bool  # the build has ops_evaluation
    ml_run_id: str | None
    selected: str | None
    test_months: list[str]
    rows: int | None
    positives: int | None
    base_rate: Shown | None
    pr_auc: Shown | None
    pr_auc_lift: Shown | None
    roc_auc: Shown | None
    precision_at_10: Shown | None
    lift_at_10: Shown | None
    brier: Shown | None
    brier_skill: Shown | None
    ece: Shown | None
    calibration_slope: Shown | None
    intervals: dict[str, MetricInterval]
    baseline_pr_auc: dict[str, Shown | None]
    evaluation_flags: list[str]


class ScoreDrift(_Item):
    psi: Shown | None
    mean_shift: Shown | None


class LiftDrop(_Item):
    """One test month's ``pr_auc_lift`` against the median of the earlier runs' months."""

    month: str
    lift: Shown | None
    median_earlier: Shown | None
    flagged: bool


class Drift(Record):
    """``ops:drift:<v>``: the monitor's drift and skew flags. ``checked`` is false when the build has no status file:
    then nothing here was checked."""

    checked: bool
    status_v: str | None
    # the features whose PSI passed the limit: score month vs the month before (drift), training vs score month (skew)
    feature_drift: list[str]
    skew: list[str]
    regime: list[str]
    score_drift: ScoreDrift | None
    score_drift_flags: list[str]  # "psi", "mean"
    lift_drops: list[LiftDrop]  # the flagged months only
    stale_champion_lag_months: int | None
    retune_requested: bool | None
    skew_scope: str | None
    note: str


NO_STATUS = "no monitor status in this build: drift, skew and the last decision weren't checked"
NO_FEATURE_PSI = "the PSI of each feature isn't in the ops evidence; only the flagged names are"


class OpsTools:
    """The four ops tools over one month's ``EvidenceSource``. Each call gives up after ``timeout_s`` seconds."""

    def __init__(self, source: EvidenceSource, *, timeout_s: float) -> None:
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be positive: {timeout_s}")
        self._source = source
        self._timeout_s = timeout_s
        m = source.manifest
        self._v, self._gold_run_id = m.v, m.gold_run_id
        self._gold_verified = m.gold_verified

    @property
    def v(self) -> str:
        return self._v

    def has_any_ops(self) -> bool:
        """Whether the build holds any of the ops files (the API answers 503 when it holds none)."""
        return any(
            self._source.ops(n) is not None for n in ("ops_status", "ops_gates", "ops_evaluation")
        )

    async def get_status(self) -> OpsStatus:
        """The champion (version and age in months) and the monitor's last decision."""
        return await self._run(self._status)

    async def get_gate_results(self) -> GateResults:
        """Each gate's pass, fail or skip and its reason, for the run that registered the scoring model."""
        return await self._run(self._gates)

    async def get_model_card(self) -> ModelCard:
        """The scoring model's headline test metrics, with their intervals."""
        return await self._run(self._card)

    async def get_drift(self) -> Drift:
        """The monitor's drift, skew and performance flags; ``checked`` false when there is no monitor status."""
        return await self._run(self._drift)

    # ------------------------------------------------------------------ the reads, run in a worker thread

    async def _run(self, fn: Callable[[], T]) -> T:
        try:
            return await asyncio.wait_for(asyncio.to_thread(fn), self._timeout_s)
        except TimeoutError:
            raise ToolTimeout(f"{fn.__name__.lstrip('_')} took over {self._timeout_s}s") from None

    def _stamp(self, kind: OpsKind) -> dict[str, Any]:
        return {
            "evidence_id": ops_id(kind, self._v),
            "v": self._v,
            "gold_run_id": self._gold_run_id,
        }

    def _status(self) -> OpsStatus:
        s = self._source.ops("ops_status")
        g = self._source.ops("ops_gates")
        status_v = s.get("v") if s else None
        version = g.get("model_version") if g else None
        if version is None and s:
            version = s.get("model_version")
        registered = g.get("v") if g and version is not None else None
        return OpsStatus(
            **self._stamp("status"),
            available=s is not None,
            status_v=status_v,
            status_from_other_month=status_v is not None and status_v != self._v,
            champion_version=version,
            champion_registered_v=registered,
            champion_age_months=months_between(registered, self._v),
            candidate=(s or {}).get("candidate"),
            decision=(s or {}).get("decision"),
            gate_outcome=(g or {}).get("gate_outcome") or (s or {}).get("gate_outcome"),
            failed_gates=list((s or {}).get("failed_gates") or []),
            scored_at=(s or {}).get("scored_at"),
            stale_refresh=(s or {}).get("stale_refresh"),
            retune_requested=(s or {}).get("retune_requested"),
            gold_verified=self._gold_verified,
            n_facilities=(s or {}).get("n_facilities"),
            note=(s or {}).get("note") if s else NO_STATUS,
        )

    def _gates(self) -> GateResults:
        g = self._source.ops("ops_gates")
        results = [
            GateCheck(
                gate=r["gate"],
                status=r["status"],
                reason=r["reason"],
                values=dict(r.get("values") or {}),
            )
            for r in ((g or {}).get("gate_results") or {}).get("results", [])
        ]
        failed = [r.gate for r in results if r.status == "fail"]
        skipped = [r.gate for r in results if r.status == "skip"]
        return GateResults(
            **self._stamp("gates"),
            available=g is not None,
            ml_run_id=(g or {}).get("ml_run_id"),
            gates_v=(g or {}).get("v"),
            action=(g or {}).get("action"),
            gate_outcome=(g or {}).get("gate_outcome"),
            results=results,
            failed=failed,
            skipped=skipped,
            n_passed=sum(r.status == "pass" for r in results),
            n_failed=len(failed),
            n_skipped=len(skipped),
        )

    def _card(self) -> ModelCard:
        e = self._source.ops("ops_evaluation")
        if e is None:
            return ModelCard.model_validate(
                {
                    **self._stamp("card"),
                    "available": False,
                    "ml_run_id": None,
                    "selected": None,
                    "test_months": [],
                    "rows": None,
                    "positives": None,
                    **{k: None for k in (*RANKING, *PROBABILITY)},
                    "intervals": {},
                    "baseline_pr_auc": {},
                    "evaluation_flags": [],
                }
            )
        c = e["candidates"][e["selected"]]
        ranking, probability = c.get("ranking") or {}, c.get("probability") or {}
        return ModelCard.model_validate(
            {
                **self._stamp("card"),
                "available": True,
                "ml_run_id": e.get("ml_run_id"),
                "selected": e["selected"],
                "test_months": list(e.get("test_months") or []),
                "rows": e.get("rows"),
                "positives": e.get("positives"),
                **{k: ranking.get(k) for k in RANKING},
                **{k: probability.get(k) for k in PROBABILITY},
                "intervals": {
                    k: {
                        "estimate": iv.get("estimate"),
                        "ci_low": iv.get("ci_low"),
                        "ci_high": iv.get("ci_high"),
                    }
                    for k, iv in (c.get("intervals") or {}).items()
                },
                "baseline_pr_auc": {
                    k: (b.get("ranking") or {}).get("pr_auc")
                    for k, b in (e.get("baselines") or {}).items()
                },
                "evaluation_flags": list(e.get("flags") or []),
            }
        )

    def _drift(self) -> Drift:
        s = self._source.ops("ops_status")
        if s is None:
            return Drift(
                **self._stamp("drift"),
                checked=False,
                status_v=None,
                feature_drift=[],
                skew=[],
                regime=[],
                score_drift=None,
                score_drift_flags=[],
                lift_drops=[],
                stale_champion_lag_months=None,
                retune_requested=None,
                skew_scope=None,
                note=NO_STATUS,
            )
        flags: list[str] = list(s.get("flags") or [])

        def named(prefix: str) -> list[str]:
            return [f.removeprefix(prefix) for f in flags if f.startswith(prefix)]

        lag = next((int(m[1]) for f in flags if (m := STALE.match(f))), None)
        sd = s.get("score_drift")
        trend: dict[str, dict[str, Any]] = s.get("performance_trend") or {}
        return Drift(
            **self._stamp("drift"),
            checked=True,
            status_v=s.get("v"),
            feature_drift=named("drift:"),
            skew=named("skew:"),
            regime=named("regime:"),
            score_drift=ScoreDrift(psi=sd.get("psi"), mean_shift=sd.get("mean_shift"))
            if sd
            else None,
            score_drift_flags=named("score_drift:"),
            lift_drops=[
                LiftDrop(
                    month=month,
                    lift=t.get("lift"),
                    median_earlier=t.get("median_earlier"),
                    flagged=True,
                )
                for month, t in sorted(trend.items())
                if t.get("flagged")
            ],
            stale_champion_lag_months=lag,
            retune_requested=s.get("retune_requested"),
            skew_scope=s.get("skew_scope"),
            note=NO_FEATURE_PSI,
        )
