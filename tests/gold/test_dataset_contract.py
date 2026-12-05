"""The facility_month_dataset contract (configs/contracts/facility_month_dataset.yaml, docs/GOLD_DATASET_CONTRACT.md):
it names exactly the columns gold writes, agrees with the registry, labels.yaml and the spine and labels contracts, and
the toy world's verified gold satisfies it, month by month and as one file."""

import json
from pathlib import Path

import polars as pl
import pytest
from make_toy_silver import TOY_CHECKS, TOY_SPLITS, make_toy

from precursorintelligence.common.config import (
    load_feature_registry,
    load_features_config,
    load_gold_checks_config,
    load_labels_config,
    load_settings,
    load_splits_config,
    project_root,
)
from precursorintelligence.common.io.object_store import LocalObjectStore
from precursorintelligence.gold.build import CURRENT_KEY, read_current_gold, run_gold
from precursorintelligence.gold.dataset import DATASET, KEYS, MANIFEST_NAME, MERGED
from precursorintelligence.gold.splits import SPLITS
from precursorintelligence.gold.verify import KEY_COLUMNS
from precursorintelligence.ingestion.context import build_context, new_run_id
from precursorintelligence.validation.schema import load_schema
from precursorintelligence.validation.validate import check_month, check_schema, pandera_schema

CONTRACTS = project_root() / "configs" / "contracts"
CONTRACT = load_schema(CONTRACTS / f"{DATASET}.yaml")
REGISTRY_DTYPES = {"f64": "Float64", "i64": "Int64", "bool": "Boolean", "str": "String"}
LABELS = list(load_labels_config().labels)


def label_columns() -> list[str]:
    # build_labels() writes y_<n>, status_<n> per label (gold/labels.py); add_splits() then appends every
    # split_<n> after them (gold/splits.py), so the three split columns come last.
    return [f"{p}_{n}" for n in LABELS for p in ("y", "status")] + [f"split_{n}" for n in LABELS]


def test_the_contract_loads_as_a_validate_baseline_for_the_gold_dataset():
    assert (CONTRACT.table, CONTRACT.layer) == (DATASET, "gold")
    assert CONTRACT.unique == KEYS == ["ccn", "t"]
    assert set(CONTRACT.rules or []) == {
        "y_null_iff_unlabelled",
        "y_matches_status",
        "score_iff_immature",
    }
    pandera_schema(CONTRACT)  # every dtype and rule turns into a Pandera check


def test_columns_are_the_keys_every_registry_feature_and_every_label_in_order():
    """What the spec §11 gate's columns_match_registry requires (gold/verify.py), in the order assemble() writes."""
    registry = load_feature_registry()
    expected = [*KEY_COLUMNS, *(f.name for f in registry.features), *label_columns()]
    assert list(CONTRACT.columns) == expected


def test_feature_dtypes_are_the_registry_s_and_every_feature_may_be_null():
    for f in load_feature_registry().features:
        rule = CONTRACT.columns[f.name]
        assert rule.dtype == REGISTRY_DTYPES[f.dtype], f.name
        assert rule.nullable, f.name  # assemble() left-joins each family onto the spine


def test_keys_and_labels_repeat_the_spine_and_labels_contracts():
    spine = load_schema(CONTRACTS / "spine.yaml").columns
    labels = load_schema(CONTRACTS / "labels.yaml").columns
    for name in KEY_COLUMNS:
        assert CONTRACT.columns[name] == spine[name], name
    for name in label_columns():
        assert CONTRACT.columns[name] == labels[name], name
    for n in LABELS:
        assert CONTRACT.columns[f"split_{n}"].allowed == list(SPLITS)


def test_every_footnote_feature_allows_exactly_the_reasons_gold_maps_and_none():
    reasons = sorted({*load_features_config().footnote_reasons.values(), "none"})
    fn = [n for n in CONTRACT.columns if n.endswith("_fn")]
    assert fn
    for name in fn:
        assert CONTRACT.columns[name].allowed == reasons, name


def test_counts_and_days_since_are_never_negative():
    for f in load_feature_registry().features:
        rule = CONTRACT.columns[f.name]
        if f.name.startswith("days_since_") or f.dtype == "i64":
            assert rule.min == 0 and rule.max is None, f.name


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """The toy world's gold, built and verified as the dvc toy_gold stage builds it (--checks-config)."""
    root = tmp_path_factory.mktemp("contracttoy")
    env_file = make_toy(root)
    ctx = build_context(load_settings("toy", env_path=env_file), run_id=new_run_id())
    res = run_gold(
        ctx,
        labels_cfg=load_labels_config(),
        splits_cfg=load_splits_config(root / TOY_SPLITS),
        checks_cfg=load_gold_checks_config(root / TOY_CHECKS),
    )
    assert res.promoted and res.verified, res.failures
    return root


def read(root: Path, key: str) -> pl.DataFrame:
    with LocalObjectStore(root, immutable=None).open_read(key) as f:
        return pl.read_parquet(f)


def test_the_toy_gold_satisfies_the_contract_in_every_month(toy):
    ds = read(toy, f"gold/{MERGED}")
    assert ds.columns == list(CONTRACT.columns)  # names and order, as assemble() writes them
    months = sorted(ds["t"].unique())
    assert len(months) > 1
    found = []
    for t in months:
        part = read(toy, f"gold/{DATASET}/t={t}/part-0.parquet")
        assert part.equals(ds.filter(pl.col("t") == t))  # the partition is the merged file's month
        found += check_schema(part, CONTRACT, month=t) + check_month(part, table=DATASET, month=t)
    assert found == []


def test_the_toy_gold_s_manifest_and_current_pointer_match_the_contract(toy):
    store = LocalObjectStore(toy, immutable=None)
    current = read_current_gold(store)  # every sha256 checked
    with store.open_read(CURRENT_KEY) as f:
        assert json.load(f)["state"] == "current"
    with store.open_read(f"gold/{MANIFEST_NAME}") as f:
        manifest = json.load(f)
    ds = read(toy, f"gold/{MERGED}")
    assert manifest["verified"] is True and current["verified"] is True
    assert manifest["rows"] == {"total": ds.height, "months": ds["t"].n_unique()}
    assert manifest["merged_file"]["sha256"] == current["sha256"][MERGED]
    assert set(manifest["partitions_sha256"]) == {f"{DATASET}/t={t}" for t in ds["t"].unique()}
    # the merged file is sorted by (t, ccn)
    assert ds.select(KEYS).equals(ds.sort("t", "ccn").select(KEYS))
