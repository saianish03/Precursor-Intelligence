"""The gold verification gate (spec §11, gold/verify.py): the toy world's real gold passes, and each blocking check
catches the fault it exists for."""

from datetime import date

import polars as pl
import pytest
from make_toy_silver import TOY_CHECKS, TOY_SPLITS, make_toy

from precursorintelligence.common.config import (
    ConfigError,
    GoldPriorCfg,
    GoldRowsPerT,
    GoldShareBand,
    GoldSparseOk,
    load_feature_registry,
    load_gold_checks_config,
    load_labels_config,
    load_settings,
    load_splits_config,
)
from precursorintelligence.common.io.object_store import LocalObjectStore
from precursorintelligence.gold.build import run_gold
from precursorintelligence.gold.dataset import MERGED
from precursorintelligence.gold.verify import (
    ENFORCED_ELSEWHERE,
    REPORT,
    VERIFIED_SILVER,
    report_files,
    verify_gold,
)
from precursorintelligence.ingestion.context import build_context, new_run_id


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("verifytoy")
    env_file = make_toy(root)
    ctx = build_context(load_settings("toy", env_path=env_file), run_id=new_run_id())
    splits = load_splits_config(root / TOY_SPLITS)
    res = run_gold(
        ctx, labels_cfg=load_labels_config(), splits_cfg=splits
    )  # no gate: the raw dataset
    assert res.promoted
    store = LocalObjectStore(root, immutable=None)

    def read(key):
        with store.open_read(key) as f:
            return pl.read_parquet(f)

    return {
        "dataset": read(f"gold/{MERGED}"),
        "silver": {
            n: read(f"silver/{n}/part-0.parquet") for n in (*VERIFIED_SILVER, "ledger_surveys")
        },
        "v_labels": res.v_labels,
        "splits": splits,
        "cfg": load_gold_checks_config(root / TOY_CHECKS),
    }


def verify(world, dataset=None, silver=None, cfg=None):
    return verify_gold(
        world["dataset"] if dataset is None else dataset,
        v_labels=world["v_labels"],
        labels_cfg=load_labels_config(),
        splits_cfg=world["splits"],
        registry=load_feature_registry(),
        silver=world["silver"] if silver is None else silver,
        cfg=world["cfg"] if cfg is None else cfg,
    )


def by_name(ver):
    return {c.name: c for c in ver.checks}


def failed(ver):
    return {c.name for c in ver.checks if c.blocking and not c.passed}


def first_row(ds, **where):
    """The (ccn, t) of the first row matching ``where`` (column == value)."""
    hit = ds.filter(*(pl.col(c) == v for c, v in where.items()))
    assert hit.height, f"the toy gold has no row with {where}"
    return hit.row(0, named=True)


def set_row(ds, row, **values):
    at = (pl.col("ccn") == row["ccn"]) & (pl.col("t") == row["t"])
    return ds.with_columns(
        pl.when(at).then(pl.lit(v, dtype=ds.schema[c])).otherwise(pl.col(c)).alias(c)
        for c, v in values.items()
    )


def test_the_toy_gold_passes_every_blocking_check_and_flags_do_not_block(world):
    ver = verify(world)
    assert ver.passed and ver.failures == [], ver.failures
    assert (
        ver.flags
    )  # the toy world's short history leaves some features empty: flagged, not blocking
    assert set(by_name(ver)) >= {
        "keys_unique", "rows_per_t", "columns_match_registry", "model_features_present_in_training",
        "nesting_g6_implies_g12", "immaturity_boundary", "labels_match_ledgers",
    }  # fmt: skip


def test_a_repeated_row_fails(world):
    ds = world["dataset"]
    assert "keys_unique" in failed(verify(world, pl.concat([ds, ds.head(1)])))


def test_a_month_outside_the_row_range_fails(world):
    cfg = world["cfg"].model_copy(update={"rows_per_t": GoldRowsPerT(min=100, max=200)})
    assert failed(verify(world, cfg=cfg)) == {"rows_per_t"}


def test_a_column_outside_the_registry_or_a_missing_feature_fails(world):
    ds = world["dataset"]
    assert "columns_match_registry" in failed(verify(world, ds.with_columns(extra=pl.lit(1))))
    feature = load_feature_registry().features[0].name
    assert "columns_match_registry" in failed(verify(world, ds.drop(feature)))


def test_an_empty_model_feature_in_training_fails_unless_it_is_listed_with_a_reason(world):
    ds = world["dataset"].with_columns(pl.lit(None, dtype=pl.Int64).alias("n_cit_12m"))
    cfg = world["cfg"].model_copy(update={"min_non_null_rate_train": 0.05})
    ver = verify(world, ds, cfg=cfg)
    assert "model_features_present_in_training" in failed(ver)
    assert "'n_cit_12m'" in by_name(ver)["model_features_present_in_training"].detail
    listed = cfg.model_copy(
        update={"sparse_ok": [GoldSparseOk(feature="n_cit_12m", reason="test")]}
    )
    assert (
        "'n_cit_12m'"
        not in by_name(verify(world, ds, cfg=listed))["model_features_present_in_training"].detail
    )
    unknown = cfg.model_copy(
        update={"sparse_ok": [GoldSparseOk(feature="no_such_feature", reason="x")]}
    )
    with pytest.raises(ConfigError, match="no_such_feature"):
        verify(world, cfg=unknown)


def test_a_positive_turned_negative_and_a_negative_turned_positive_both_fail(world):
    ds = world["dataset"]
    pos = first_row(ds, status_g12="positive")
    ver = verify(world, set_row(ds, pos, y_g12=0, status_g12="negative"))
    assert "labels_match_ledgers" in failed(ver)
    assert "1 negative or censored rows with one" in by_name(ver)["labels_match_ledgers"].detail
    neg = first_row(ds, status_g12="negative")
    ver = verify(world, set_row(ds, neg, y_g12=1, status_g12="positive"))
    assert "1 positives without an event" in by_name(ver)["labels_match_ledgers"].detail


def test_an_event_first_published_after_the_label_vintage_does_not_count(world):
    silver = dict(world["silver"])
    silver["ledger_citations"] = silver["ledger_citations"].with_columns(
        first_seen_vintage=pl.lit("2099-01")
    )
    ver = verify(world, silver=silver)
    assert "labels_match_ledgers" in failed(ver)
    assert "g12:" in by_name(ver)["labels_match_ledgers"].detail
    assert "pen12:" not in by_name(ver)["labels_match_ledgers"].detail  # penalties still published


def test_a_citation_removed_by_cms_does_not_count(world):
    silver = dict(world["silver"])
    silver["ledger_citations"] = silver["ledger_citations"].with_columns(
        removed_by_cms=pl.lit(True)
    )
    ver = verify(world, silver=silver)
    assert "labels_match_ledgers" in failed(ver)
    assert "g12:" in by_name(ver)["labels_match_ledgers"].detail
    assert "pen12:" not in by_name(ver)["labels_match_ledgers"].detail


def test_an_event_on_the_last_day_of_the_window_counts(world):
    ds = world["dataset"]
    last = ds.filter(pl.col("status_g12") != "immature")["t"].max()
    row = first_row(
        ds, t=last, status_g12="negative"
    )  # later months are immature, so only this row is hit
    citations = world["silver"]["ledger_citations"]
    event = citations.head(1).with_columns(
        ccn=pl.lit(row["ccn"]),
        survey_date=pl.lit(row["cutoff_date"]).dt.offset_by("12mo"),
        final_scope_severity=pl.lit("G"),
        removed_by_cms=pl.lit(False),
        first_seen_vintage=pl.lit(world["v_labels"]),
    )
    silver = dict(world["silver"]) | {"ledger_citations": pl.concat([citations, event])}
    ver = verify(world, silver=silver)
    assert "g12: 0 positives without an event, 1 negative or censored rows with one" in (
        by_name(ver)["labels_match_ledgers"].detail
    )


def test_a_shorter_window_positive_with_a_longer_window_negative_fails(world):
    ds = world["dataset"]
    row = first_row(ds, status_g6="negative", status_g12="negative")
    assert "nesting_g6_implies_g12" in failed(verify(world, set_row(ds, row, y_g6=1)))


def test_a_labelled_row_marked_immature_and_a_y_without_its_status_fail(world):
    ds = world["dataset"]
    row = first_row(ds, status_g12="negative")
    ver = verify(world, set_row(ds, row, status_g12="immature"))
    assert "immaturity_boundary" in failed(ver)
    assert "1 rows off the boundary" in by_name(ver)["immaturity_boundary"].detail
    ver = verify(world, set_row(ds, first_row(ds, status_g12="censored"), y_g12=0))
    assert "1 y/status mismatches" in by_name(ver)["immaturity_boundary"].detail


def prior_world(world):
    """Ten mature standard surveys, one with a G+ (J) citation and a penalty that day, plus noise the check must
    skip: a complaint survey, a survey before `surveys_from` and one not yet mature (toy label vintage 2025-03)."""
    day = [date(2023, 9, d) for d in range(1, 11)]
    surveys = pl.DataFrame(
        {
            "ccn": [f"0000{i:02d}" for i in range(10)] + ["000098", "000099", "000097"],
            "survey_date": day + [date(2023, 9, 1), date(2023, 1, 1), date(2024, 8, 1)],
            "survey_type": ["HEALTH_STANDARD"] * 10
            + ["HEALTH_COMPLAINT", "HEALTH_STANDARD", "HEALTH_STANDARD"],
        }
    )
    citations = pl.DataFrame(
        {
            "ccn": ["000000", "000001"],
            "survey_date": [day[0], day[1]],
            "final_scope_severity": ["J", "D"],
            "final_is_standard": [True, True],
            "removed_by_cms": [False, False],
            "first_seen_vintage": ["2023-10", "2023-10"],
        }
    )
    penalties = pl.DataFrame(
        {
            "ccn": ["000000"],
            "penalty_date": [day[0]],
            "penalty_type": ["Fine"],
            "first_seen_vintage": ["2023-10"],
        }
    )
    silver = dict(world["silver"]) | {
        "ledger_surveys": surveys,
        "ledger_citations": citations,
        "ledger_penalties": penalties,
    }
    return silver


def prior_cfg(world, g_plus):
    band = GoldShareBand
    return world["cfg"].model_copy(
        update={
            "prior": GoldPriorCfg(
                surveys_from="2023-08",
                survey_type="HEALTH_STANDARD",
                ij_severities=["J", "K", "L"],
                g_plus_share=band(expected=g_plus, tolerance=0.01),
                ij_share=band(expected=0.1, tolerance=0.01),
                same_day_penalty_share=band(expected=0.99, tolerance=0.02),
            )
        }
    )


def test_the_prior_shares_count_only_mature_standard_surveys_and_fail_outside_their_band(world):
    silver = prior_world(world)
    check = by_name(verify(world, silver=silver, cfg=prior_cfg(world, 0.1)))[
        "sanity_vs_prior_analysis"
    ]
    assert check.passed, (
        check.detail
    )  # 1 of 10: the complaint, early and immature surveys are skipped
    assert check.detail.startswith("10 mature HEALTH_STANDARD surveys")
    check = by_name(verify(world, silver=silver, cfg=prior_cfg(world, 0.5)))[
        "sanity_vs_prior_analysis"
    ]
    assert not check.passed and check.blocking


def test_the_prior_check_needs_the_surveys_ledger(world):
    silver = {k: v for k, v in world["silver"].items() if k != "ledger_surveys"}
    with pytest.raises(ConfigError, match="ledger_surveys"):
        verify(world, silver=silver, cfg=prior_cfg(world, 0.1))


def test_the_report_lists_every_check_and_where_the_rest_is_enforced(world):
    ver = verify(world)
    files = report_files(ver, run_id="r1", v="2025-03", v_labels=world["v_labels"], mode="enforce")
    md = files[REPORT].decode()
    assert "**PASSED**" in md and "Mode: enforce" in md
    assert all(c.name in md for c in ver.checks)
    assert all(name in md for _, name, _ in ENFORCED_ELSEWHERE)
    trace = pl.read_csv(files["10_hand_trace.csv"], schema_overrides={"ccn": pl.String})
    assert set(trace["ccn"].str.len_chars()) == {6}
    # 2 positives and 2 negatives per label, each traced to its events (toy checks: per_class 2)
    assert (
        trace.group_by("label", "status")
        .agg(pl.struct("ccn", "t").n_unique().alias("n"))["n"]
        .to_list()
        == [2] * 6
    )
    rates = pl.read_csv(files["10_base_rates.csv"])
    assert set(rates["label"]) == {"g12", "g6", "pen12"}
