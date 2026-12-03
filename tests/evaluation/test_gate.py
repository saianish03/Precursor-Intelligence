"""evaluation/gate.py on an evaluated synthetic run (docs/ML_PIPELINE_SPEC.md §9, §17.1 registration idempotency)."""

import json

import pytest
import yaml
from make_ml_gold import ml_config
from ml_eval_fixtures import FakeRegistry, registering_run

from precursorintelligence.evaluation import gates as gates_module
from precursorintelligence.evaluation.evaluate import run_evaluate
from precursorintelligence.evaluation.gate import refit_check, run_gate, tuned_config
from precursorintelligence.evaluation.gates import Interval
from precursorintelligence.evaluation.packages import stable_prefix
from precursorintelligence.evaluation.report import EvaluationReport
from precursorintelligence.training import MlInputError
from precursorintelligence.training.contracts import (
    Champion,
    Decision,
    RunPaths,
    Selection,
    TrainResult,
)
from precursorintelligence.training.data import gold_config_sha, read_input_manifest, read_windows

REFIT_URI = "models:/refit-fixture"
EVAL_URI = "models:/eval-fixture"


def loose(cfg, **gates):
    """The fixture's tiny models are not calibrated to production's ECE limit: loosen G4 for promotion tests."""
    cal = cfg.gates.calibration.model_copy(update={"ece_max": 0.5})
    return cfg.model_copy(
        update={"gates": cfg.gates.model_copy(update={"calibration": cal, **gates})}
    )


def paths(run):
    return RunPaths.of(run.cfg, run.run_id)


def with_logged_models(run):
    """train.json as a run with MLflow tracking would have written it (model URIs to register)."""
    store, p = run.store(), paths(run)
    with store.open_read(p.train_result) as f:
        train = TrainResult.model_validate_json(f.read())
    sel = train.selected
    train = train.model_copy(
        update={
            "refit_model_uri": REFIT_URI,
            "eval_model_uris": {**train.eval_model_uris, sel: EVAL_URI},
        }
    )
    store.put_bytes(p.train_result, train.model_dump_json().encode(), overwrite=True)
    return train


def evaluate(run, cfg=None, registry=None):
    run_evaluate(
        run.store(),
        ml_run_id=run.run_id,
        cfg=cfg or run.cfg,
        registry=registry,
        meta=run.meta(),
        packages=run.packages(),
        shuffled_label=False,
    )


def gate(run, cfg=None, registry=None, meta=None):
    return run_gate(
        run.store(),
        meta or run.meta(),
        ml_run_id=run.run_id,
        cfg=cfg or run.cfg,
        registry=registry,
        packages=run.packages(),
    )


def gate_rows(run):
    return [
        r
        for r in run.meta().read("ml_runs")
        if r["action"] in ("promote", "hold") and r["ml_run_id"] == run.run_id
    ]


def test_gate_without_tracking_records_the_outcome_and_registers_nothing(trained):
    evaluate(trained)
    out = gate(trained)
    assert [r.gate for r in out.gates.results] == ["G1", "G2", "G3", "G4", "G5", "G6", "G7"]
    assert {r.gate: r.status for r in out.gates.results}["G5"] == "skip"  # no champion
    assert out.version is None and out.alias is None and out.action == "hold"

    store, p = trained.store(), paths(trained)
    with store.open_read(p.champion) as f:
        champ = Champion.model_validate_json(f.read())
    assert champ.version is None and champ.source == "gate"
    with store.open_read(f"{p.run_dir}report/model_card.md") as f:
        card = f.read().decode("utf-8")
    assert "## Bias mitigation: reweighting" in card and "| reweight |" in card
    assert "States, O−E shrunk by empirical Bayes (6 states" in card  # #123

    (row,) = gate_rows(trained)
    assert row["ml_run_id"] == trained.run_id and row["action"] == "hold"
    assert row["gold_config_sha"] == gold_config_sha(read_input_manifest(store, p))
    assert row["recipe_hash"] == "test" and row["champion_version_after"] is None
    assert [g["gate"] for g in json.loads(row["gate_results_json"])["results"]][0] == "G1"
    assert trained.packages().list("") == []  # nothing registered, nothing copied


def test_the_first_run_is_a_challenger_even_when_every_gate_passes(trained):
    cfg = loose(trained.cfg)
    with_logged_models(trained)
    evaluate(trained, cfg)
    reg = FakeRegistry()
    out = gate(trained, cfg, reg)
    assert out.gates.passed, out.gates.failed
    assert (out.version, out.alias, out.action) == (1, "challenger", "hold")
    assert reg.by_alias("champion") is None
    tags = reg.get(1).tags
    assert tags["ml_run_id"] == trained.run_id and tags["eval_model_uri"] == EVAL_URI
    assert tags["gate_outcome"] == "pass" and tags["sanity_passed"] == "true"
    assert reg.sources[1] == REFIT_URI
    assert "first run" in gate_rows(trained)[0]["reason"]
    # §9.4: the registered version's packages outlive its run folder
    assert trained.packages().exists(f"{stable_prefix(cfg, trained.run_id)}train.json")


def test_a_package_that_fails_its_copy_registers_nothing(trained):
    cfg = loose(trained.cfg)
    train = with_logged_models(trained)
    evaluate(trained, cfg)
    key = f"{train.refit_package}meta.json"
    with trained.store().open_read(key) as f:
        data = f.read()
    trained.store().put_bytes(key, data + b" ", overwrite=True)
    reg = FakeRegistry()
    with pytest.raises(MlInputError, match="does not match the sha256"):
        gate(trained, cfg, reg)
    assert reg.versions == {} and gate_rows(trained) == []


def test_first_run_promote_is_for_the_toy_smoke_run(trained):
    cfg = loose(trained.cfg, first_run="promote")
    with_logged_models(trained)
    evaluate(trained, cfg)
    reg = FakeRegistry()
    out = gate(trained, cfg, reg)
    assert (out.action, out.alias, out.champion_after) == ("promote", "champion", 1)


def test_a_retried_gate_reuses_its_version_and_row(trained):
    cfg = loose(trained.cfg)
    with_logged_models(trained)
    evaluate(trained, cfg)
    reg = FakeRegistry()
    first, again = gate(trained, cfg, reg), gate(trained, cfg, reg)
    assert first.version == again.version == 1 and list(reg.versions) == [1]
    assert len(gate_rows(trained)) == 1


def champion_registry(run, model_uri=EVAL_URI, cls=FakeRegistry):
    """A registry whose champion (version 1) was registered by run "older"'s gate and audited in ml_runs. Its
    packages (this run's own fits) were copied to the package store, where evaluate loads the eval fit from
    (§9.4); the registry holds no model."""
    registering_run(run, "older")
    run.meta().append(
        "ml_runs",
        [
            {"ml_run_id": "older", "action": "hold", "candidate_version": 1},
            {"ml_run_id": "older", "action": "manual_promote", "champion_version_after": 1},
        ],
    )
    reg = cls()
    reg.register("models:/old-refit", {"ml_run_id": "older", "eval_model_uri": model_uri})
    reg.set_alias("champion", 1)
    return reg


def test_passing_every_gate_against_a_champion_promotes(trained):
    cfg = loose(trained.cfg)
    with_logged_models(trained)
    reg = champion_registry(trained)
    evaluate(trained, cfg, reg)
    out = gate(trained, cfg, reg)
    status = {r.gate: r.status for r in out.gates.results}
    assert status["G5"] == "pass" and "compared" in out.gates.results[-1].reason
    assert (out.action, out.version, out.alias) == ("promote", 2, "champion")
    assert (out.champion_before, out.champion_after) == (1, 2)
    row = gate_rows(trained)[0]
    assert (row["champion_version_before"], row["champion_version_after"]) == (1, 2)


def tuned_run(run):
    """decide's RETUNE and tune's proposal (the configured members as they are): a tuned challenger run (§13)."""
    store, p = run.store(), paths(run)
    decision = Decision(decision="RETUNE", proceed=True, reason="drift flag", mode="retune")
    store.put_bytes(p.decision, decision.model_dump_json().encode(), overwrite=True)
    members = {"lgbm": run.cfg.members.lgbm.as_dict(), "lr": run.cfg.members.lr.model_dump()}
    store.put_bytes(
        p.tuning_proposal, yaml.safe_dump({"members": members}).encode(), overwrite=True
    )


def test_a_tuned_challenger_that_passes_every_gate_is_never_promoted(trained, monkeypatch):
    """§12.2, §13: gated like any candidate, with no G5 tolerance, and registered as a challenger only."""
    cfg = loose(trained.cfg)
    with_logged_models(trained)
    tuned_run(trained)
    reg = champion_registry(trained)
    evaluate(trained, cfg, reg)
    margins = []
    real_g5 = gates_module.g5_vs_champion
    monkeypatch.setattr(
        gates_module,
        "g5_vs_champion",
        lambda **kw: margins.append(kw["cfg"].gates.vs_champion) or real_g5(**kw),
    )
    out = gate(trained, cfg, reg)
    assert out.gates.passed, out.gates.failed
    assert [(m.pr_auc_worse_max, m.brier_worse_max) for m in margins] == [(0.0, 0.0)]
    assert (out.action, out.version, out.alias) == ("hold", 2, "challenger")
    assert (out.champion_before, out.champion_after) == (1, 1)
    assert reg.by_alias("champion").version == 1
    assert reg.get(2).tags["tuned"] == "true"
    (row,) = gate_rows(trained)
    assert row["decision"] == "RETUNE" and "tuned challenger" in row["reason"]


def test_a_tuned_challenger_has_no_g5_tolerance():
    """A PR-AUC 0.005 lower (significantly) is within the normal tolerance (0.01) but fails a tuned challenger."""
    cfg = ml_config()
    worse = Interval(estimate=-0.005, ci_low=-0.008, ci_high=-0.002)
    same = Interval(estimate=0.0, ci_low=-0.001, ci_high=0.001)
    assert gates_module.g5_vs_champion(pr_auc_diff=worse, brier_diff=same, cfg=cfg).status == "pass"
    tuned = gates_module.g5_vs_champion(pr_auc_diff=worse, brier_diff=same, cfg=tuned_config(cfg))
    assert tuned.status == "fail"


def test_a_failed_gate_holds_and_the_champion_stays(trained):
    with_logged_models(trained)
    reg = champion_registry(trained)
    strict = trained.cfg.model_copy(
        update={
            "gates": trained.cfg.gates.model_copy(
                update={
                    "calibration": trained.cfg.gates.calibration.model_copy(update={"ece_max": 0.0})
                }
            )
        }
    )
    evaluate(trained, strict, reg)
    out = gate(trained, strict, reg)
    assert "G4" in out.gates.failed
    assert (out.action, out.alias, out.champion_after) == ("hold", "challenger", 1)
    assert reg.by_alias("champion").version == 1
    assert reg.get(2).tags["failed_gates"] == "G4"
    assert gate_rows(trained)[0]["reason"].startswith("held: failed G4")


def test_registering_needs_the_refit_logged_to_mlflow(trained):
    evaluate(trained)
    with pytest.raises(MlInputError, match="nothing to register"):
        gate(trained, registry=FakeRegistry())


def test_gate_refuses_an_evaluation_of_another_recipe(trained):
    evaluate(trained)
    store, p = trained.store(), paths(trained)
    with store.open_read(p.evaluation) as f:
        report = EvaluationReport.model_validate_json(f.read())
    other = report.model_copy(update={"recipe_hash": "other"})
    store.put_bytes(p.evaluation, other.model_dump_json().encode(), overwrite=True)
    with pytest.raises(MlInputError, match="another run or recipe"):
        gate(trained)


def test_gate_needs_an_evaluated_run(trained):
    with pytest.raises(MlInputError, match="ml evaluate"):
        gate(trained)


def test_the_refit_check_compares_the_shipped_model_with_the_evaluated_one(trained):
    store, p = trained.store(), paths(trained)
    with store.open_read(p.train_result) as f:
        train = TrainResult.model_validate_json(f.read())
    rc = refit_check(store, p, train, read_windows(store, p), trained.cfg)
    assert rc.refit_oof_lift > 1 and rc.eval_oof_lift > 1  # the fixture plants a signal
    assert 0 < rc.score_mean_p < 1 and 0 < rc.recent_observed_rate < 1
    assert 0.5 < rc.spearman <= 1


class AliasFails(FakeRegistry):
    """A registry whose next alias move fails once armed (a crash between the audit row and the alias)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.fail_next_alias = False

    def set_alias(self, alias, version):
        if self.fail_next_alias:
            self.fail_next_alias = False
            raise RuntimeError("MLflow went away")
        super().set_alias(alias, version)


def test_gate_refuses_when_the_champion_moved_since_evaluate(trained):
    # evaluate saw no champion (G5 and G7(a) skipped); a promotion happened before gate ran
    cfg = loose(trained.cfg)
    with_logged_models(trained)
    evaluate(trained, cfg)
    reg = champion_registry(trained)
    with pytest.raises(MlInputError, match="champion moved since evaluate"):
        gate(trained, cfg, reg)
    assert gate_rows(trained) == [] and reg.by_alias("champion").version == 1


def test_without_a_registry_nothing_is_promoted(trained):
    # first_run: promote but no MLflow: no version exists, so the row must not claim a promotion
    cfg = loose(trained.cfg, first_run="promote")
    evaluate(trained, cfg)
    out = gate(trained, cfg)
    assert out.action == "hold" and out.champion_after is None
    assert gate_rows(trained)[0]["action"] == "hold"


def test_a_candidate_that_failed_the_oof_bias_check_is_held(trained):
    cfg = loose(trained.cfg)
    store, p = trained.store(), paths(trained)
    with store.open_read(p.selection) as f:
        sel = Selection.model_validate_json(f.read())
    failed = sel.model_copy(
        update={
            "candidates": [
                c.model_copy(update={"bias_check_passed": False})
                if c.candidate == sel.selected
                else c
                for c in sel.candidates
            ]
        }
    )
    store.put_bytes(p.selection, failed.model_dump_json().encode(), overwrite=True)
    evaluate(trained, cfg)
    out = gate(trained, cfg)
    assert "G7" in out.gates.failed


def test_the_audit_row_is_written_before_the_alias_moves(trained):
    cfg = loose(trained.cfg)
    with_logged_models(trained)
    reg = champion_registry(trained, cls=AliasFails)
    reg.fail_next_alias = True  # the fixture set its own alias already; fail the gate's
    evaluate(trained, cfg, reg)
    with pytest.raises(RuntimeError):
        gate(trained, cfg, reg)
    (row,) = gate_rows(trained)  # the row exists, the alias did not move
    assert (row["action"], row["champion_version_before"], row["champion_version_after"]) == (
        "promote",
        1,
        2,
    )
    assert reg.by_alias("champion").version == 1
    out = gate(trained, cfg, reg)  # the retry moves the alias and writes no second row
    assert reg.by_alias("champion").version == 2 and out.version == 2
    assert len(gate_rows(trained)) == 1


def test_a_retry_after_its_own_promotion_is_not_a_moved_champion(trained):
    cfg = loose(trained.cfg)
    with_logged_models(trained)
    reg = champion_registry(trained)
    evaluate(trained, cfg, reg)
    first = gate(trained, cfg, reg)
    again = gate(trained, cfg, reg)  # @champion is now this run's own version
    assert first.version == again.version == 2 and again.action == "promote"
    assert again.champion_before == 1 and len(gate_rows(trained)) == 1
