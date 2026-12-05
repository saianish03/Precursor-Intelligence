"""Assembly (spec §10): the join keeps exactly the spine's rows; the manifest is deterministic."""

from datetime import UTC, datetime

import polars as pl
import pytest
from silver_fakes import VINTAGES, V

from precursorintelligence.common.config import load_labels_config, load_splits_config
from precursorintelligence.common.io.metadata_store import SqlAlchemyMetadataStore
from precursorintelligence.gold import GoldCheckError
from precursorintelligence.gold.build import build_spine
from precursorintelligence.gold.dataset import assemble, by_t, dataset_manifest
from precursorintelligence.gold.features import FAMILIES, build_features
from precursorintelligence.gold.labels import build_labels
from precursorintelligence.gold.splits import add_splits


@pytest.fixture(scope="module")
def parts(silver):
    spine = build_spine(
        silver["facility_universe"], published_vintages=VINTAGES, spine_start="2023-01", v=V
    )
    labels = build_labels(
        spine,
        ledger_citations=silver["ledger_citations"],
        ledger_penalties=silver["ledger_penalties"],
        facility_presence=silver["facility_presence"],
        cfg=load_labels_config(),
        v=V,
    )
    labels = add_splits(labels, V, load_labels_config(), load_splits_config())  # as run_gold does
    features = {f: build_features(f, silver, spine) for f in FAMILIES}
    return spine, features, labels


def test_assembly_joins_in_the_spec_order(parts):
    spine, features, labels = parts
    ds = assemble(spine, features, labels)
    assert ds.select("ccn", "t").equals(spine.select("ccn", "t"))
    order = ["survey_timing", "citations", "enforcement", "facility_staffing", "quality", "context"]
    expected = list(spine.columns)
    for f in order:
        expected += features[f].columns[2:]
    expected += labels.columns[2:]
    assert ds.columns == expected


def test_assembly_refuses_a_family_that_adds_rows(parts):
    spine, features, labels = parts
    bad = features | {
        "enforcement": pl.concat([features["enforcement"], features["enforcement"][:1]])
    }
    with pytest.raises(GoldCheckError, match="features_enforcement"):
        assemble(spine, bad, labels)


def test_assembly_refuses_a_column_two_tables_both_carry(parts):
    spine, features, labels = parts
    bad = features | {"context": features["context"].with_columns(n_fines_24m=pl.lit(0))}
    with pytest.raises(GoldCheckError, match="repeats columns"):
        assemble(spine, bad, labels)


def test_by_t_splits_into_month_partitions(parts):
    spine, _, _ = parts
    months = by_t(spine)
    assert list(months) == sorted(set(spine["t"]))
    assert sum(p.height for p in months.values()) == spine.height


def test_the_manifest_is_the_same_for_the_same_inputs_but_the_timestamp(parts, tmp_path):
    spine, features, labels = parts
    meta = SqlAlchemyMetadataStore(f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    meta.ensure_schema()
    kwargs = dict(
        meta=meta, v=V, v_labels=V, partition_sha256={"facility_month_dataset/t=2025-03": "ab"},
        merged_sha256="cd",
        families=list(features), labels=labels, labels_cfg=load_labels_config(),
        splits_cfg=load_splits_config(), verified=False,
    )  # fmt: skip
    a = dataset_manifest(**kwargs, built_at=datetime(2026, 1, 1, tzinfo=UTC))
    b = dataset_manifest(**kwargs, built_at=datetime(2026, 2, 1, tzinfo=UTC))
    assert {k: v for k, v in a.items() if k != "built_at"} == {
        k: v for k, v in b.items() if k != "built_at"
    }
    # Rows per split per label, every split listed (the toy g6 answers, test_expected_answers.py).
    assert a["rows_per_split"]["g6"] == {
        "train": 4,
        "calib": 13,
        "purge": 28,
        "test": 8,
        "score": 56,
    }
    assert a["rows_per_split"]["g12"] == {
        "train": 0,
        "calib": 0,
        "purge": 17,
        "test": 15,
        "score": 77,
    }
    assert all(sum(c.values()) == labels.height for c in a["rows_per_split"].values())
    assert "rows_per_label_status" not in a
    assert a["feature_families_pending"] == []
    assert "qm_measures.yaml" in a["config_sha256"]  # a different QM list is a different gold
    assert a["verified"] is False
    assert set(a) >= {"git_commit", "git_dirty"}


def _repo(tmp_path):
    import subprocess

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / ".gitignore").write_text("data/\n")
    (tmp_path / "code.py").write_text("x = 1\n")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    return tmp_path


def _no_image_env(monkeypatch):
    from precursorintelligence.common import build_info

    names = (build_info.GIT_SHA_ENV, build_info.GIT_DIRTY_ENV, build_info.LEGACY_GIT_COMMIT_ENV)
    for name in names:
        monkeypatch.delenv(name, raising=False)


def test_git_state_marks_a_dirty_working_tree(tmp_path, monkeypatch):
    from precursorintelligence.gold.dataset import git_state

    _no_image_env(monkeypatch)
    repo = _repo(tmp_path)
    commit, dirty = git_state(repo)
    assert commit and len(commit) == 40 and dirty is False
    (repo / "data").mkdir()
    (repo / "data" / "big.parquet").write_text("ignored")  # git-ignored files are not a change
    assert git_state(repo) == (commit, False)
    (repo / "code.py").write_text("x = 2\n")  # a tracked change
    assert git_state(repo) == (commit, True)
    (repo / "code.py").write_text("x = 1\n")
    (repo / "new.py").write_text("y = 1\n")  # new code git does not ignore
    assert git_state(repo) == (commit, True)


def test_git_state_without_a_checkout(tmp_path, monkeypatch):
    from precursorintelligence.gold.dataset import git_state

    _no_image_env(monkeypatch)
    assert git_state(tmp_path) == (None, None)
    monkeypatch.setenv("PI_GIT_SHA", "abc123")  # an image built without PI_GIT_DIRTY: tree unknown
    assert git_state(tmp_path) == ("abc123", None)
    monkeypatch.setenv("PI_GIT_DIRTY", "false")  # CI/CD: built from a clean checkout
    assert git_state(tmp_path) == ("abc123", False)
    monkeypatch.setenv("PI_GIT_DIRTY", "true")  # a laptop build with uncommitted changes
    assert git_state(tmp_path) == ("abc123", True)


def test_git_state_image_env_wins_over_a_checkout(tmp_path, monkeypatch):
    from precursorintelligence.gold.dataset import git_state

    _no_image_env(monkeypatch)
    repo = _repo(tmp_path)
    monkeypatch.setenv("PI_GIT_SHA", "b" * 40)
    monkeypatch.setenv("PI_GIT_DIRTY", "false")
    assert git_state(repo) == ("b" * 40, False)


def test_git_state_reads_the_legacy_commit_variable(tmp_path, monkeypatch):
    """An environment that still sets only the old name (PI_GIT_COMMIT) keeps recording the commit."""
    from precursorintelligence.gold.dataset import git_state

    _no_image_env(monkeypatch)
    monkeypatch.setenv("PI_GIT_COMMIT", "c" * 40)
    assert git_state(tmp_path) == ("c" * 40, None)
    monkeypatch.setenv("PI_GIT_SHA", "d" * 40)  # the current name wins when both are set
    assert git_state(tmp_path) == ("d" * 40, None)


@pytest.mark.parametrize(
    ("raw", "want"),
    [("true", True), ("false", False), (" TRUE ", True), ("", None), ("maybe", None), (None, None)],
)
def test_image_git_dirty(monkeypatch, raw, want):
    from precursorintelligence.common.build_info import image_git_dirty

    if raw is None:
        monkeypatch.delenv("PI_GIT_DIRTY", raising=False)
    else:
        monkeypatch.setenv("PI_GIT_DIRTY", raw)
    assert image_git_dirty() is want
