"""I1: Agent 3's four ops tools, on toy ops evidence. Each returns one typed record with an ``ops:<kind>:<v>`` ID,
the served month and the gold run, and reads only the ops files of the build."""

import asyncio
import time

import pytest
from evidence_fakes import GOLD, PREFIX, VERSION, V, write_evidence
from ops_fakes import ops

from precursorintelligence.agents.tools.evidence import ToolTimeout
from precursorintelligence.agents.tools.ops import (
    NO_STATUS,
    Drift,
    GateCheck,
    GateResults,
    ModelCard,
    OpsStatus,
    OpsTools,
    months_between,
    shown,
)
from precursorintelligence.agents.tools.source import ParquetEvidenceSource


def tools_for(store, **changes):
    write_evidence(store, ops=ops(**changes))
    return OpsTools(ParquetEvidenceSource.open(store, PREFIX), timeout_s=5)


def run(coro):
    return asyncio.run(coro)


@pytest.mark.parametrize(
    ("method", "kind", "cls"),
    [
        ("get_status", "status", OpsStatus),
        ("get_gate_results", "gates", GateResults),
        ("get_model_card", "card", ModelCard),
        ("get_drift", "drift", Drift),
    ],
)
def test_each_tool_stamps_its_id_the_served_month_and_the_gold_run(store, method, kind, cls):
    record = run(getattr(tools_for(store), method)())
    assert isinstance(record, cls)
    assert (record.evidence_id, record.v, record.gold_run_id) == (f"ops:{kind}:{V}", V, GOLD)


def test_status_gives_the_champion_its_age_and_the_last_decision(store):
    s = run(tools_for(store).get_status())
    assert (s.champion_version, s.champion_registered_v, s.champion_age_months) == (
        VERSION,
        "2026-07",
        3,
    )
    assert (s.decision, s.gate_outcome, s.available, s.status_from_other_month) == (
        "SCORE",
        "pass",
        True,
        False,
    )
    assert s.n_facilities == 14523


def test_a_status_file_of_another_month_keeps_v_and_says_its_own_month(store):
    s = run(tools_for(store, ops_status={"v": "2026-09"}).get_status())
    assert (s.v, s.status_v, s.status_from_other_month) == (V, "2026-09", True)


def test_no_champion_yet(store):
    s = run(
        tools_for(
            store,
            ops_gates=None,
            ops_status={"model_version": None, "note": "no champion yet: awaiting Checkpoint ML-A"},
        ).get_status()
    )
    assert (s.champion_version, s.champion_age_months) == (None, None)
    assert s.note == "no champion yet: awaiting Checkpoint ML-A"


def test_a_missing_status_file_is_said_not_hidden(store):
    t = tools_for(store, ops_status=None)
    s, d = run(t.get_status()), run(t.get_drift())
    assert (s.available, s.decision, s.note) == (False, None, NO_STATUS)
    assert s.champion_version == VERSION  # still known from the gate row
    assert (d.checked, d.note, d.feature_drift) == (False, NO_STATUS, [])


def test_gate_results_count_pass_fail_and_skip_in_code(store):
    failed = {
        "gate_outcome": "hold",
        "action": "hold",
        "gate_results": {
            "results": [
                {"gate": "G1", "status": "pass", "reason": "ok"},
                {"gate": "G2", "status": "fail", "reason": "pr_auc_lift 1.2 under the 1.5 floor"},
                {"gate": "G5", "status": "skip", "reason": "no champion to compare with"},
            ]
        },
    }
    g = run(tools_for(store, ops_gates=failed).get_gate_results())
    assert (g.n_passed, g.n_failed, g.n_skipped) == (1, 1, 1)
    assert (g.failed, g.skipped, g.gate_outcome, g.action) == (["G2"], ["G5"], "hold", "hold")
    assert g.results[1].reason == "pr_auc_lift 1.2 under the 1.5 floor"


def test_missing_gates_and_evaluation_give_empty_records(store):
    t = tools_for(store, ops_gates=None, ops_evaluation=None)
    g, c = run(t.get_gate_results()), run(t.get_model_card())
    assert (g.available, g.results, g.n_failed) == (False, [], 0)
    assert (c.available, c.pr_auc, c.intervals) == (False, None, {})


def test_model_card_keeps_the_selected_candidates_metrics_and_intervals(store):
    c = run(tools_for(store).get_model_card())
    # rounded as the report writes them (shown): 0.47012 -> 0.47
    assert (c.selected, c.pr_auc, c.pr_auc_lift, c.brier) == ("lgbm", 0.47, 1.88, 0.171)
    assert (c.intervals["pr_auc"].ci_low, c.intervals["pr_auc"].ci_high) == (0.452, 0.489)
    assert c.baseline_pr_auc == {"prior_gplus_rule": 0.31}
    assert c.test_months == ["2025-01", "2025-02"]


def test_drift_reads_the_monitor_flags(store):
    status = {
        "flags": [
            "drift:cit_g_36m",
            "skew:state",
            "regime:staffing",
            "score_drift:psi",
            "stale_champion:14_months",
            "performance:lift_drop:2025-02",
        ],
        "retune_requested": True,
        "score_drift": {"psi": 0.31, "mean_shift": 0.021},
        "performance_trend": {
            "2025-01": {"lift": 1.9, "median_earlier": 1.85, "flagged": False},
            "2025-02": {"lift": 1.4, "median_earlier": 1.86, "flagged": True},
        },
    }
    d = run(tools_for(store, ops_status=status).get_drift())
    assert (d.checked, d.feature_drift, d.skew, d.regime) == (
        True,
        ["cit_g_36m"],
        ["state"],
        ["staffing"],
    )
    assert (d.score_drift.psi, d.score_drift.mean_shift, d.score_drift_flags) == (
        0.31,
        0.021,
        ["psi"],
    )
    assert d.stale_champion_lag_months == 14
    assert [(x.month, x.lift) for x in d.lift_drops] == [("2025-02", 1.4)]
    assert d.retune_requested is True


def test_has_any_ops(store):
    assert tools_for(store).has_any_ops()
    assert not tools_for(store, ops_status=None, ops_gates=None, ops_evaluation=None).has_any_ops()


def test_months_between():
    assert months_between("2025-11", "2026-02") == 3
    assert months_between(None, "2026-02") is None
    assert months_between("2026-2", "2026-02") is None


def test_a_slow_read_times_out(store):
    t = tools_for(store)
    t._timeout_s = 0.01

    def slow():
        time.sleep(0.2)

    with pytest.raises(ToolTimeout):
        run(t._run(slow))


def test_a_records_floats_are_rounded_as_a_report_writes_them():
    # 2026-11's real ops values: the model copied them digit for digit ("PR-AUC 0.47035390579101893")
    raw = (
        0.47035390579101893,
        0.9463696651308796,
        0.028016148342765133,
        0.0007011169864979683,
        0.0002,
    )
    assert [shown(x) for x in raw] == [0.47, 0.946, 0.028, 0.000701, 0.0002]
    assert [shown(x) for x in (1.8485, 14681.0, 0.0, -0.00123456)] == [
        1.849,
        14681.0,
        0.0,
        -0.00123,
    ]
    # a gate's values: floats rounded, counts, flags and text as they are
    g = GateCheck(
        gate="G6",
        status="pass",
        reason="r",
        values={"lift_ratio": 0.9463696651308796, "n": 5, "ok": True},
    )
    assert g.values == {"lift_ratio": 0.946, "n": 5, "ok": True} and type(g.values["n"]) is int
    # rounding never makes a failing value equal its limit (#218 review): both keep their digits
    g = GateCheck(gate="G6", status="fail", reason="r", values={"lift_ratio": 0.89996, "min": 0.9})
    assert g.values == {"lift_ratio": 0.89996, "min": 0.9}
