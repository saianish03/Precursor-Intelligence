"""The gold verification gate (spec §11, Checkpoint 5): checks on the dataset before the manifest may say verified.

``verify_gold`` runs the checks and builds the report's tables. A gold run (build.py) calls it on the staged
dataset and promotes only when every blocking check passes; ``verify-gold`` (cli.py) runs it on the published gold,
read-only. Flags never block: they and the hand trace are for the person who signs Checkpoint 5.

The label checks recompute what they check from the silver ledgers and the configs, never from gold/labels.py.
Four §11.3 items are not recomputed here because they are enforced elsewhere, on every run or every pull request;
the report says where (``ENFORCED_ELSEWHERE``).
"""

from __future__ import annotations

import io
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

import polars as pl

from ..common.config import (
    ConfigError,
    FeatureRegistry,
    GoldChecksConfig,
    GoldShareBand,
    LabelsConfig,
    SplitsConfig,
)
from .splits import last_labeled_t, shift

KEY_COLUMNS = ("ccn", "t", "cutoff_date")
LABEL_PREFIXES = ("y", "status", "split")
VERIFIED_SILVER = (
    "ledger_citations",
    "ledger_penalties",
    "facility_presence",
)  # plus ledger_surveys for `prior`
REPORT = "10_verification.md"

ENFORCED_ELSEWHERE = (
    (
        "11.3",
        "no label column or never-model star rating in the registry as model",
        "the registry is a committed config, checked on every pull request: tests/gold/test_feature_registry.py "
        "(overall and health-inspection ratings and their footnotes are ablation_only) and "
        "tests/leakage/test_ml_features.py (no label, key or rating column in the ML feature list).",
    ),
    (
        "11.3",
        "time travel (in-gate form)",
        "every gold build reads silver through FeatureReader.limited_to(t) for each month (build_family), which "
        "raises on any vintage after t, so a dataset that read the future never reaches this gate. "
        "tests/leakage/test_feature_time_travel.py rebuilds every family from a world holding only vintages <= t "
        "(CI). The strong form (silver rebuilt from bronze <= t) ran on the sample run "
        "(../sample_pipeline/verify_time_travel.py, spec §11.3).",
    ),
    (
        "11.3",
        "single-feature scan",
        "ML prepare flags any feature whose own PR-AUC exceeds min(0.6, 3x base rate) on its training frames, and "
        "G2 holds promotion until the flag is cleared with a reason (training/data.py: leakage_flags, ml.yaml "
        "checks.leakage_flag).",
    ),
    (
        "11.3",
        "shuffled-label check",
        "G2, on the mean ROC-AUC of 10 models fit on labels shuffled within month (evaluation/sanity.py, ml.yaml "
        "evaluation.shuffled_label, range [0.44, 0.56]). A single shuffle in [0.48, 0.52], as §11.3 words it, "
        "holds good models by chance: one shuffle has SD 0.03 on the real gold (ml.yaml, #74 B20).",
    ),
)


@dataclass(frozen=True)
class Check:
    section: str
    name: str
    passed: bool
    blocking: bool  # False: a flag for review
    detail: str


@dataclass
class Verification:
    checks: list[Check]
    tables: dict[str, pl.DataFrame]  # file name -> table, written next to the report

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks if c.blocking)

    @property
    def failures(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if c.blocking and not c.passed]

    @property
    def flags(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if not c.blocking and not c.passed]

    def summary(self) -> dict[str, Any]:
        return {"passed": self.passed, "failures": self.failures, "flags": self.flags}


def _label_columns(labels_cfg: LabelsConfig) -> list[str]:
    return [f"{p}_{name}" for name in labels_cfg.labels for p in LABEL_PREFIXES]


def _month_start(month: str) -> date:
    y, m = map(int, month.split("-"))
    return date(y, m, 1)


def _structural(
    ds: pl.DataFrame,
    labels_cfg: LabelsConfig,
    splits_cfg: SplitsConfig,
    registry: FeatureRegistry,
    cfg: GoldChecksConfig,
) -> list[Check]:
    out = []
    dup = ds.select("ccn", "t").is_duplicated().sum()
    out.append(Check("11.1", "keys_unique", dup == 0, True, f"{dup} repeated (ccn, t) rows"))
    per_t = ds.group_by("t").len().sort("t")
    lo, hi = cfg.rows_per_t.min, cfg.rows_per_t.max
    outside = per_t.filter(~pl.col("len").is_between(lo, hi))
    counts = per_t["len"].to_list()
    out.append(
        Check(
            "11.1", "rows_per_t", outside.is_empty(), True,
            f"{min(counts, default=0)}-{max(counts, default=0)} rows per month, allowed {lo}-{hi}"
            + (f"; outside: {outside.rows()[:10]}" if not outside.is_empty() else ""),
        )
    )  # fmt: skip
    change = per_t.with_columns(pct=pl.col("len").pct_change().abs() * 100).filter(
        pl.col("pct") > cfg.max_month_change_pct
    )
    out.append(
        Check(
            "11.1", "month_change", change.is_empty(), False,
            f"months changing by more than {cfg.max_month_change_pct}% from the one before: "
            f"{[(t, round(p, 2)) for t, _, p in change.rows()] or 'none'}",
        )
    )  # fmt: skip
    expected = {*KEY_COLUMNS, *(f.name for f in registry.features), *_label_columns(labels_cfg)}
    missing, extra = sorted(expected - set(ds.columns)), sorted(set(ds.columns) - expected)
    out.append(
        Check(
            "11.1", "columns_match_registry", not missing and not extra, True,
            f"missing {missing or 'none'}; outside the registry, labels and keys: {extra or 'none'}",
        )
    )  # fmt: skip
    model = [f.name for f in registry.features if f.model_use == "model" and f.name in ds.columns]
    allowed = {s.feature for s in cfg.sparse_ok}
    unknown = sorted(allowed - {f.name for f in registry.features})
    if unknown:
        raise ConfigError(
            f"gold_checks.yaml sparse_ok names features not in the registry: {unknown}"
        )
    low: list[tuple[str, str, float]] = []
    for label in splits_cfg.required_labels:
        train = ds.filter(pl.col(f"split_{label}") == "train")
        if train.is_empty():
            continue  # build.py's split gate already stops a run whose required label has no training row
        rates = train.select(pl.col(c).is_not_null().mean() for c in model).row(0, named=True)
        low += [
            (label, c, round(r, 4))
            for c, r in rates.items()
            if r < cfg.min_non_null_rate_train and c not in allowed
        ]
    out.append(
        Check(
            "11.1", "model_features_present_in_training", not low, True,
            f"model features under {cfg.min_non_null_rate_train:.0%} non-null in training months "
            f"({', '.join(splits_cfg.required_labels) or 'no required label'}): {low or 'none'}",
        )
    )  # fmt: skip
    return out


def _events(
    silver: Mapping[str, pl.DataFrame], labels_cfg: LabelsConfig, v_labels: str
) -> dict[str, pl.DataFrame]:
    """Each label source's events as (ccn, event_date), published by ``v_labels``."""
    published = pl.col("first_seen_vintage") <= v_labels
    citations = silver["ledger_citations"].filter(
        published,
        pl.col("final_scope_severity").is_in(labels_cfg.gplus_severities),
        ~pl.col("removed_by_cms"),
    )
    penalties = silver["ledger_penalties"].filter(published)
    return {
        "citations": citations.select("ccn", event_date=pl.col("survey_date")).unique(),
        "penalties": penalties.select("ccn", event_date=pl.col("penalty_date")).unique(),
    }


def _labels(
    ds: pl.DataFrame,
    v_labels: str,
    labels_cfg: LabelsConfig,
    silver: Mapping[str, pl.DataFrame],
) -> list[Check]:
    out = []
    names = list(labels_cfg.labels)
    for a in names:  # an event in the shorter window of the same source is also in the longer one
        for b in names:
            sa, sb = labels_cfg.labels[a], labels_cfg.labels[b]
            if sa.source == sb.source and sa.horizon_months < sb.horizon_months:
                bad = ds.filter((pl.col(f"y_{a}") == 1) & (pl.col(f"y_{b}") == 0)).height
                out.append(
                    Check("11.2", f"nesting_{a}_implies_{b}", bad == 0, True,
                          f"{bad} rows with y_{a} = 1 and y_{b} = 0")
                )  # fmt: skip
    boundary: list[str] = []
    for name, spec in labels_cfg.labels.items():
        last = last_labeled_t(v_labels, spec.horizon_months, labels_cfg.buffer(name))
        status = pl.col(f"status_{name}")
        wrong_maturity = ds.filter((status == "immature") != (pl.col("t") > last)).height
        wrong_y = ds.filter(
            pl.col(f"y_{name}").is_not_null() != status.is_in(["positive", "negative"])
        ).height
        if wrong_maturity or wrong_y:
            boundary.append(
                f"{name}: {wrong_maturity} rows off the boundary t > {last}, {wrong_y} y/status mismatches"
            )
    out.append(
        Check("11.2", "immaturity_boundary", not boundary, True,
              "; ".join(boundary) or "immature rows are exactly t > V - H - B for every label")
    )  # fmt: skip
    events = _events(silver, labels_cfg, v_labels)
    wrong: list[str] = []
    for name, spec in labels_cfg.labels.items():
        col = f"status_{name}"
        rows = ds.select("ccn", "t", "cutoff_date", col).filter(
            pl.col(col).is_in(["positive", "negative", "censored"])
        )
        window_end = pl.col("cutoff_date").dt.offset_by(f"{spec.horizon_months}mo")
        hits = (
            rows.select("ccn", "t", "cutoff_date")
            .join(events[spec.source], on="ccn")
            .filter(
                pl.col("event_date") > pl.col("cutoff_date"), pl.col("event_date") <= window_end
            )
            .select("ccn", "t")
            .unique()
        )
        joined = rows.join(hits.with_columns(hit=pl.lit(True)), on=["ccn", "t"], how="left")
        no_event = joined.filter(pl.col(col) == "positive", pl.col("hit").is_null()).height
        with_event = joined.filter(pl.col(col) != "positive", pl.col("hit")).height
        if no_event or with_event:
            wrong.append(
                f"{name}: {no_event} positives without an event, {with_event} negative or censored rows with one"
            )
    out.append(
        Check(
            "11.2", "labels_match_ledgers", not wrong, True,
            "; ".join(wrong)
            or "every positive has an event in (cutoff, cutoff + H] published by the label vintage, no other "
            "labelled row has one",
        )
    )  # fmt: skip
    return out


def _band(value: float, band: GoldShareBand) -> bool:
    return abs(value - band.expected) <= band.tolerance


def _prior(
    v_labels: str,
    labels_cfg: LabelsConfig,
    silver: Mapping[str, pl.DataFrame],
    cfg: GoldChecksConfig,
) -> list[Check]:
    p = cfg.prior
    if p is None:
        return []
    mature_before = _month_start(shift(v_labels, -labels_cfg.buffers_months["citations"]))
    surveys = (
        silver["ledger_surveys"]
        .filter(
            pl.col("survey_type") == p.survey_type,
            pl.col("survey_date") >= _month_start(p.surveys_from),
            pl.col("survey_date") < mature_before,
        )
        .select("ccn", "survey_date")
        .unique()
    )
    standard = silver["ledger_citations"].filter(
        ~pl.col("removed_by_cms"), pl.col("final_is_standard")
    )

    def cited(severities: list[str]) -> pl.DataFrame:
        hit = standard.filter(pl.col("final_scope_severity").is_in(severities)).select(
            "ccn", "survey_date"
        )
        return surveys.join(hit.unique(), on=["ccn", "survey_date"], how="semi")

    gplus, ij = cited(labels_cfg.gplus_severities), cited(p.ij_severities)
    penalty_days = (
        silver["ledger_penalties"].select("ccn", survey_date=pl.col("penalty_date")).unique()
    )
    n = surveys.height
    shares = {
        "g_plus_share": gplus.height / n if n else float("nan"),
        "ij_share": ij.height / n if n else float("nan"),
        "same_day_penalty_share": (
            gplus.join(penalty_days, on=["ccn", "survey_date"], how="semi").height / gplus.height
            if gplus.height
            else float("nan")
        ),
    }
    bands = {
        "g_plus_share": p.g_plus_share,
        "ij_share": p.ij_share,
        "same_day_penalty_share": p.same_day_penalty_share,
    }
    ok = n > 0 and all(_band(shares[k], b) for k, b in bands.items())
    detail = (
        f"{n} mature {p.survey_type} surveys from {p.surveys_from} to before {mature_before}: "
        + ", ".join(
            f"{k} {shares[k]:.4f} (expected {b.expected} +/- {b.tolerance})"
            for k, b in bands.items()
        )
    )
    return [Check("11.2", "sanity_vs_prior_analysis", ok, True, detail)]


def _base_rates(
    ds: pl.DataFrame, labels_cfg: LabelsConfig, cfg: GoldChecksConfig
) -> tuple[pl.DataFrame, Check]:
    parts = []
    for name in labels_cfg.labels:
        parts.append(
            ds.group_by("t")
            .agg(
                split=pl.col(f"split_{name}").first(),
                rows=pl.len(),
                labelled=pl.col(f"y_{name}").count(),
                positive=pl.col(f"y_{name}").sum(),
                rate=pl.col(f"y_{name}").mean(),
            )
            .with_columns(label=pl.lit(name))
            .select("label", "t", "split", "rows", "labelled", "positive", "rate")
        )
    table = pl.concat(parts).sort("label", "t")
    jumps = (
        table.filter(pl.col("rate").is_not_null())
        .with_columns(jump_pp=(pl.col("rate") - pl.col("rate").shift(1).over("label")).abs() * 100)
        .filter(pl.col("jump_pp") > cfg.base_rate_jump_pp)
    )
    check = Check(
        "11.2", "base_rate_jumps", jumps.is_empty(), False,
        f"jumps over {cfg.base_rate_jump_pp} percentage points between consecutive labelled months: "
        f"{[(r['label'], r['t'], round(r['jump_pp'], 1)) for r in jumps.iter_rows(named=True)] or 'none'}",
    )  # fmt: skip
    return table, check


def _hand_trace(
    ds: pl.DataFrame,
    labels_cfg: LabelsConfig,
    silver: Mapping[str, pl.DataFrame],
    cfg: GoldChecksConfig,
) -> pl.DataFrame:
    """Random positive and negative rows per label, each with every ledger event of its source within
    ``months_around`` of the cutoff (spec §11.2: a person confirms each label from the events)."""
    h = cfg.hand_trace
    sources = {
        "citations": silver["ledger_citations"].select(
            "ccn", event_date=pl.col("survey_date"), detail=pl.col("final_scope_severity"),
            removed_by_cms=pl.col("removed_by_cms"), first_seen_vintage=pl.col("first_seen_vintage"),
        ),
        "penalties": silver["ledger_penalties"].select(
            "ccn", event_date=pl.col("penalty_date"), detail=pl.col("penalty_type"),
            removed_by_cms=pl.lit(None, dtype=pl.Boolean), first_seen_vintage=pl.col("first_seen_vintage"),
        ),
    }  # fmt: skip
    parts = []
    for name, spec in labels_cfg.labels.items():
        status = f"status_{name}"
        for value in ("positive", "negative"):
            pool = ds.filter(pl.col(status) == value).select("ccn", "t", "cutoff_date")
            rows = pool.sample(min(h.per_class, pool.height), seed=h.seed).with_columns(
                label=pl.lit(name), status=pl.lit(value), horizon_months=pl.lit(spec.horizon_months)
            )
            near = rows.join(sources[spec.source], on="ccn", how="left").filter(
                pl.col("event_date").is_null()
                | pl.col("event_date").is_between(
                    pl.col("cutoff_date").dt.offset_by(f"-{h.months_around}mo"),
                    pl.col("cutoff_date").dt.offset_by(f"{h.months_around}mo"),
                )
            )
            # a row whose events all fall outside the span still appears once, with no event
            parts.append(
                pl.concat([near, rows.join(near, on=["ccn", "t"], how="anti")], how="diagonal")
            )
    if not parts:
        return pl.DataFrame()
    return (
        pl.concat(parts, how="diagonal")
        .with_columns(
            in_window=(pl.col("event_date") > pl.col("cutoff_date"))
            & (
                pl.col("event_date")
                <= pl.col("cutoff_date").dt.offset_by(pl.format("{}mo", pl.col("horizon_months")))
            )
        )
        .select("label", "status", "ccn", "t", "cutoff_date", "event_date", "in_window", "detail",
                "removed_by_cms", "first_seen_vintage")
        .sort("label", "status", "ccn", "t", "event_date")
    )  # fmt: skip


def _coverage(
    ds: pl.DataFrame,
    labels_cfg: LabelsConfig,
    registry: FeatureRegistry,
    silver: Mapping[str, pl.DataFrame],
) -> tuple[dict[str, pl.DataFrame], list[Check]]:
    features = [f for f in registry.features if f.name in ds.columns]
    null_rates = (
        ds.group_by("t").agg(pl.col(f.name).is_not_null().mean() for f in features).sort("t")
    )
    gaps = []  # a feature empty in every training month already fails model_features_present_in_training
    for f in features:
        if f.model_use != "model":
            continue
        months = null_rates.filter(pl.col("t") >= f.first_available_vintage)
        empty = months.filter(pl.col(f.name) == 0)["t"].to_list()
        if empty:
            gaps.append(f"{f.name} ({len(empty)} of {months.height}: {empty[0]}..{empty[-1]})")
    exited = silver["facility_presence"].filter(pl.col("exited")).select("ccn")
    rows = []
    for name in labels_cfg.labels:
        status = pl.col(f"status_{name}")
        mature = ds.filter(status != "immature")
        of_exited = mature.join(exited, on="ccn", how="semi")
        censored = mature.filter(status == "censored").height
        rows.append(
            {
                "label": name,
                "mature_rows": mature.height,
                "censored": censored,
                "rows_of_exited_facilities": of_exited.height,
                "censored_share_of_exited": round(censored / of_exited.height, 4)
                if of_exited.height
                else None,
            }
        )
    checks = [
        Check("11.4", "months_with_an_empty_feature", not gaps, False,
              "model features empty in a month from their first_available_vintage on (expected: a change feature "
              "d6_ or d12_ when the month 6 or 12 back was never published, and d6_qm_* across a measure-code "
              f"change): {gaps or 'none'}"),
    ]  # fmt: skip
    return {
        "10_null_rates.csv": null_rates,
        "10_censoring.csv": pl.DataFrame(rows),
    }, checks


def verify_gold(
    dataset: pl.DataFrame,
    *,
    v_labels: str,
    labels_cfg: LabelsConfig,
    splits_cfg: SplitsConfig,
    registry: FeatureRegistry,
    silver: Mapping[str, pl.DataFrame],
    cfg: GoldChecksConfig,
) -> Verification:
    """Every §11 check on ``dataset`` (the merged gold, every month), with its report tables.

    ``silver`` holds VERIFIED_SILVER, plus ``ledger_surveys`` when ``cfg.prior`` is set. ConfigError when the
    checks config names an unknown feature."""
    missing = [
        n for n in (*VERIFIED_SILVER, *(["ledger_surveys"] if cfg.prior else [])) if n not in silver
    ]
    if missing:
        raise ConfigError(f"verify_gold needs silver {missing}")
    checks = _structural(dataset, labels_cfg, splits_cfg, registry, cfg)
    checks += _labels(dataset, v_labels, labels_cfg, silver)
    checks += _prior(v_labels, labels_cfg, silver, cfg)
    base_rates, jumps = _base_rates(dataset, labels_cfg, cfg)
    checks.append(jumps)
    coverage_tables, coverage_checks = _coverage(dataset, labels_cfg, registry, silver)
    checks += coverage_checks
    tables = {"10_base_rates.csv": base_rates, **coverage_tables}
    tables["10_hand_trace.csv"] = _hand_trace(dataset, labels_cfg, silver, cfg)
    return Verification(checks=checks, tables=tables)


def report_files(
    ver: Verification, *, run_id: str, v: str, v_labels: str, mode: str
) -> dict[str, bytes]:
    """``10_verification.md`` and its CSV tables, as bytes by file name."""
    verdict = "PASSED" if ver.passed else "FAILED"
    lines = [
        f"# Checkpoint 5: gold verification, run `{run_id}`",
        "",
        f"V = {v}, labels measured from {v_labels}. Mode: {mode}. **{verdict}**"
        + ("" if ver.passed else f" ({len(ver.failures)} blocking checks failed)"),
        "",
        "| § | check | result | detail |",
        "|---|---|---|---|",
    ]
    for c in ver.checks:
        result = "PASS" if c.passed else ("FAIL" if c.blocking else "FLAG")
        lines.append(f"| {c.section} | {c.name} | {result} | {c.detail.replace('|', '/')} |")
    lines += [
        "",
        "## Enforced elsewhere on every run",
        "",
        "| § | check | where |",
        "|---|---|---|",
    ]
    lines += [f"| {s} | {n} | {w} |" for s, n, w in ENFORCED_ELSEWHERE]
    lines += [
        "",
        "## For the person signing Checkpoint 5",
        "",
        "- The CSVs hold `ccn` as 6-character text: import that column as text (a spreadsheet drops leading zeros "
        "and reads `38E173` as a number).",
        "- `10_hand_trace.csv`: random positive and negative rows per label with every event of the label's source "
        "near the cutoff. Confirm each label: a positive needs an event in (cutoff, cutoff + H] not removed by CMS "
        "(citations: a G+ severity) and first seen by the label vintage.",
        "- `10_base_rates.csv`: base rate per label, split and t. Explain any FLAG above.",
        "- `10_null_rates.csv`: the non-null share of every feature per t. `10_censoring.csv`: censored rows per label "
        "and their share among the rows of facilities that exited.",
        "- Single-feature flags: the ML run's `input/manifest.json` (`leakage_flags`).",
    ]
    files = {REPORT: "\n".join(lines).encode("utf-8") + b"\n"}
    for name, table in ver.tables.items():
        buf = io.BytesIO()
        table.write_csv(buf)
        files[name] = buf.getvalue()
    return files
