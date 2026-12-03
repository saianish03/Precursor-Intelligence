"""monitoring/decide (§15.2): the decision table row by row, then run_decide and `ml decide` on the synthetic gold."""

import json
import sys

import pytest
from make_ml_gold import ml_config

from precursorintelligence.common.config import load_feature_registry
from precursorintelligence.harmonize.cli import main
from precursorintelligence.monitoring.decide import decision_for, run_decide
from precursorintelligence.training import GoldPinError
from precursorintelligence.training.contracts import Decision, RunPaths

GOLD = {
    "v": "2026-10",
    "v_labels": "2026-10",
    "dataset_version": "dv1",
    "verified": True,
    "gold_run_id": "gr1",
}
RECIPE, GOLD_SHA = "r1", "g1"


def request(id_, gold_run_id="gr1", requested=True, mode="auto"):
    """monitor's row: its re-tune request for the gold run it scored (§12.2)."""
    return {
        "id": id_,
        "action": "monitor",
        "mode": mode,
        "gold_run_id": gold_run_id,
        "retune_requested": requested,
    }


def gate_row(id_, decision="RETRAIN", **kw):
    return {
        "id": id_,
        "action": "hold",
        "decision": decision,
        "v_labels": "2026-10",
        "recipe_hash": RECIPE,
        "gold_config_sha": GOLD_SHA,
        **kw,
    }


def published_row(id_, version=1, v="2026-10", dataset_version="dv1"):
    return {
        "id": id_,
        "action": "score",
        "scores_published": True,
        "v": v,
        "dataset_version": dataset_version,
        "champion_version_after": version,
    }


def decide(rows=(), mode="auto", champion=1, last_scored=None, allow=True, followup=False, **gold):
    args = {**GOLD, **gold}
    return decision_for(
        mode=mode,
        allow_unverified=allow,
        retune_followup=followup,
        recipe_hash=RECIPE,
        gold_sha=GOLD_SHA,
        champion=champion,
        last_scored=last_scored,
        rows=list(rows),
        **args,
    )[0]


TRAINED = [gate_row(1)]
DONE = [gate_row(1), published_row(2)]


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"mode": "promote", "rows": DONE}, "PROMOTE"),
        (
            {"rows": DONE, "last_scored": "2026-11"},
            "REFUSE",
        ),  # an older gold must not overwrite newer scores
        ({"rows": DONE, "verified": False, "allow": False}, "REFUSE"),
        ({"rows": DONE, "verified": False, "allow": True}, "SKIP"),
        ({"rows": DONE, "mode": "retune"}, "RETUNE"),
        (
            {"rows": [*DONE, request(3)], "followup": True},
            "RETUNE",
        ),  # retune_run's follow-up for this gold run's request (§12.2)
        (
            {"rows": [*DONE, request(3)]},
            "SKIP",
        ),  # a manual auto never re-tunes: with ml_auto_retune off, the request stays open but nothing answers it
        (
            {
                "rows": [*DONE, request(3), gate_row(4, decision="RETUNE", gold_run_id="gr1")],
                "followup": True,
            },
            "SKIP",
        ),  # already re-tuned for this gold run: never twice
        (
            {"rows": [*DONE, request(3, gold_run_id="gr0")], "followup": True},
            "SKIP",
        ),  # a request for an older gold run
        ({"rows": [*DONE, request(3, requested=False)], "followup": True}, "SKIP"),
        (
            {"rows": [*DONE, request(3, mode="retrain")], "followup": True},
            "SKIP",
        ),  # a manual run's request: the DAG follows up only auto runs, and so does decide
        (
            {"rows": [request(3)], "followup": True},
            "RETRAIN",
        ),  # the month's normal work comes first
        ({"rows": [gate_row(1), request(3)], "followup": True}, "SCORE"),
        ({"rows": [*DONE, request(3)], "mode": "score_only"}, "SCORE"),
        ({"rows": DONE, "mode": "retrain"}, "RETRAIN"),
        ({"rows": []}, "RETRAIN"),  # first run
        ({"rows": [gate_row(1, recipe_hash="old")]}, "RETRAIN"),  # new code or config
        ({"rows": [gate_row(1, gold_config_sha="old")]}, "RETRAIN"),  # gold built differently
        ({"rows": [gate_row(1, v_labels="2026-09")]}, "RETRAIN"),  # labels matured a month
        ({"rows": TRAINED}, "SCORE"),  # a failed publish: score again
        ({"rows": [gate_row(1), published_row(2, version=2)]}, "SCORE"),  # champion changed
        (
            {"rows": [gate_row(1), published_row(2, dataset_version="dv0")]},
            "SCORE",
        ),  # stale refresh
        ({"rows": DONE, "mode": "score_only"}, "SCORE"),
        (
            {"rows": [gate_row(1, recipe_hash="old")], "mode": "score_only"},
            "SCORE",
        ),  # explicit mode wins
        (
            {"rows": TRAINED, "champion": None},
            "SKIP",
        ),  # a hold and no champion: awaiting Checkpoint ML-A
        ({"rows": DONE}, "SKIP"),
    ],
)
def test_the_decision_table(kwargs, expected):
    assert decide(**kwargs) == expected


def test_a_hold_then_a_no_op_gold_publish_skips_instead_of_retraining():
    assert decide(rows=[gate_row(1, action="hold")], champion=None) == "SKIP"


# --------------------------------------------------------------------------- on the synthetic gold


def run(store, meta, run_id="manual__d", **kw):
    return run_decide(
        store, meta, ml_run_id=run_id, cfg=ml_config(), registry=load_feature_registry(), **kw
    )


def test_a_first_run_retrains_and_records_the_gold_it_decided_on(gold, store, meta):
    d = run(store, meta)
    assert (d.decision, d.proceed, d.gold_run_id, d.v) == ("RETRAIN", True, gold.run_id, gold.v)
    paths = RunPaths.of(ml_config(), "manual__d")
    assert json.loads(store.open_read(paths.decision).read())["decision"] == "RETRAIN"
    assert meta.read("ml_runs") == []  # gate writes a retraining run's row


def test_score_writes_the_recorded_champion(store, meta):
    meta.append("ml_runs", [{"ml_run_id": "old", "action": "promote", "champion_version_after": 3}])
    d = run(store, meta, run_id="manual__s", mode="score_only")
    assert d.decision == "SCORE" and d.champion_version == 3
    champion = json.loads(store.open_read(RunPaths.of(ml_config(), "manual__s").champion).read())
    assert (champion["version"], champion["source"]) == (3, "decide")


def test_retune_proceeds_and_writes_its_row_once(store, meta):
    for _ in range(2):  # a retried decide
        d = run(store, meta, run_id="manual__t", mode="retune")
        assert (d.decision, d.proceed) == ("RETUNE", True)
    rows = meta.read("ml_runs", {"ml_run_id": "manual__t"})
    assert [(r["action"], r["mode"]) for r in rows] == [("retune", "retune")]


def test_refuse_writes_its_row_once(store, meta):
    meta.append(
        "ml_runs", [{"ml_run_id": "x", "action": "score", "scores_published": True, "v": "2099-01"}]
    )
    for _ in range(2):  # a retried decide
        assert run(store, meta, run_id="manual__r").decision == "REFUSE"
    rows = meta.read("ml_runs", {"ml_run_id": "manual__r"})
    assert [(r["action"], r["decision"]) for r in rows] == [("refuse", "REFUSE")]


def test_gold_not_current_is_a_retried_error(gold, store, meta):
    current = gold.root / "gold" / "_current.json"
    current.write_text(json.dumps({**json.loads(current.read_text()), "state": "building"}))
    with pytest.raises(GoldPinError, match="not 'current'"):
        run(store, meta)


def cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["precursor-pipeline", "ml", "decide", *args])
    with pytest.raises(SystemExit) as exc:
        main()
    return exc.value.code


def test_ml_decide_prints_the_decision_and_exits_2_on_refuse(gold, meta, monkeypatch, capsys):
    # the repo's ml.yaml refuses the synthetic gold, which no gold run verified (ML-9); one run can override
    unverified = ["--env-file", str(gold.env_file), "--run-id", "manual__u"]
    assert cli(monkeypatch, *unverified) == 2
    assert "not verified" in capsys.readouterr().err
    args = ["--env-file", str(gold.env_file), "--run-id", "manual__c", "--allow-unverified"]
    assert cli(monkeypatch, *args) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert (out["decision"], out["proceed"]) == ("RETRAIN", True)

    meta.append(
        "ml_runs", [{"ml_run_id": "x", "action": "score", "scores_published": True, "v": "2099-01"}]
    )
    assert cli(monkeypatch, "--env-file", str(gold.env_file), "--run-id", "manual__c2") == 2
    assert "older than the last scored" in capsys.readouterr().err


@pytest.mark.parametrize(("flag", "expected"), [([], False), (["--retune-followup"], True)])
def test_ml_decide_passes_the_follow_up_marker(gold, monkeypatch, capsys, flag, expected):
    seen = {}

    def fake(*_, **kw):
        seen.update(kw)
        return Decision(decision="SKIP", proceed=False, reason="probe", mode="auto")

    monkeypatch.setattr("precursorintelligence.monitoring.decide.run_decide", fake)
    args = ["--env-file", str(gold.env_file), "--run-id", "manual__f", "--allow-unverified", *flag]
    assert cli(monkeypatch, *args) == 0
    assert seen["retune_followup"] is expected


def test_ml_decide_refuses_promote_without_a_version_and_reason(gold, monkeypatch, capsys):
    """Exit 3 before prepare builds every frame, not at promote; nothing is decided."""
    args = ["--env-file", str(gold.env_file), "--run-id", "manual__p", "--mode", "promote"]
    monkeypatch.delenv("PI_ML_VERSION", raising=False)
    monkeypatch.delenv("PI_ML_REASON", raising=False)
    assert cli(monkeypatch, *args) == 3
    assert "PI_ML_VERSION" in capsys.readouterr().err
    assert not (gold.root / RunPaths.of(ml_config(), "manual__p").decision).exists()

    monkeypatch.setenv("PI_ML_VERSION", "1")
    monkeypatch.setenv("PI_ML_REASON", "Checkpoint ML-A approved")
    assert cli(monkeypatch, *args) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["decision"] == "PROMOTE"
    assert (gold.root / RunPaths.of(ml_config(), "manual__p").decision).exists()
