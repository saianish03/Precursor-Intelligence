# Gold dataset contract: `facility_month_dataset`

**For whoever reads gold** (ML `prepare`, bias report, snapshot, BigQuery, graders). What the gold node guarantees
about its training dataset, where each guarantee is enforced, and what is not guaranteed. It describes what the
code in `src/precursorintelligence/gold/` does (spec `DATA_PIPELINE_SPEC.md` §7–§11). Silver's equivalent is
`SILVER_CONTRACT.md`. The machine-readable part is `configs/contracts/facility_month_dataset.yaml`, in the same
format as the other validate baselines (`validation/schema.py: TableSchema`).

---

## 1. In one paragraph

One row per **facility (`ccn`) and prediction month (`t`)**, for every CCN in silver's facility universe at each
published vintage from `spine_start` to V. Each row holds the 3 key columns, the **136 features** of
`configs/feature_registry.yaml` (measured only from data published by `t`), and **3 columns per label**
(`y_`, `status_`, `split_`) for the 3 labels of `configs/labels.yaml`: **148 columns**. The whole dataset is rebuilt
on every gold run, checked by the spec §11 gate, and published as one unit behind `gold/_current.json`.

## 2. Where it lives and how to read it

```
gold/facility_month_dataset/t=<YYYY-MM>/part-0.parquet   # one partition per t, exactly the spine's rows of that t
gold/facility_month_dataset.parquet                      # every t in one file, sorted by (t, ccn)
gold/dataset_manifest.json                               # what it was built from (§6)
gold/_current.json                                       # which run gold/ holds, with the sha256 of every file
reports/step10/run=<id>/10_verification.md               # the spec §11 gate's report for that run
```

Read it **only through `read_current_gold`** (`gold/build.py`): it refuses a gold whose `_current.json` is missing,
still says `promoting`, or whose files do not match their sha256. A partition from an earlier run with a later
`--v` can stay on disk; only the partitions `_current.json` lists belong to the dataset. ML copies the published
files into its run folder (`training/data.py: pin_gold`) and reads only that copy.

## 3. Grain and key

| Rule | Guarantee | Enforced by |
|---|---|---|
| Key | `(ccn, t)` unique | `gold/dataset.py: assemble` (after every join), `_stage`, §11 `keys_unique` (blocking) |
| Rows | exactly the spine's rows: every family and the labels are left-joined, so no join adds or drops a row | `assemble`, `_stage` (each partition equals the spine's rows of its `t`) |
| Months | every published vintage from `spine_start` to V; a never-published month has no rows (not an error) | `gold/spine.py`; months of every partition = the spine's months (`_stage`) |
| `cutoff_date` | the first day of `t` | the spine; `validation/validate.py: check_month` |
| `t` | `YYYY-MM`, never before `spine_start` (`configs/splits.yaml`, 2022-01 on full data) | contract `pattern`; `check_month` (`before_first_month`) |
| `ccn` | 6-character text `^[0-9A-Z]{6}$` | contract `pattern` (as silver) |

## 4. Columns

| Group | Columns | Dtype | Nullable | Rules in the contract |
|---|---|---|---|---|
| Keys | `ccn`, `t`, `cutoff_date` | String, String, Date | no | as `configs/contracts/spine.yaml` |
| Features | the 136 registry features, in registry order: `survey_timing` 9, `citations` 26, `enforcement` 7, `facility_staffing` 47, `quality` 41, `context` 6 | the registry's `dtype` (f64 → Float64, i64 → Int64, bool → Boolean, str → String) | **yes, all** | see below |
| Labels | `y_<n>`, `status_<n>` for `n` in `g12`, `g6`, `pen12`, then `split_g12`, `split_g6`, `split_pen12` last | Int8, String, String | `y` yes; `status`, `split` no | as `configs/contracts/labels.yaml` |

Every feature may be null: `assemble` left-joins each family onto the spine, and a home with no row in a source
at `t` has no value. Counts and sums found nowhere are 0, not null (`gold/features/common.py: fill_zero`). Which
features are allowed to be sparse is a §11 question (`min_non_null_rate_train`, `sparse_ok` in
`configs/gold_checks.yaml`), not a contract one.

Value rules, only where the code closes the domain (marked `# hand` in the YAML):
- counts (every `i64` feature, `qm_missing_count` included) `>= 0`; `days_since_*` `>= 0`, because every feature
  reads events dated on or before `cutoff_date` only. `days_to_std_due` may be negative (overdue).
- every `*_fn` column: one of the reasons in `footnote_reasons` (`configs/features.yaml`) or `none`. A code that
  is not mapped stops the build (`check_footnotes`).
- star ratings 1–5; `ownership_group`, `provider_type`, `resident_family_council`, `sprinkler_status` and
  `sff_status` take the allowed values of silver `provider_by_vintage` (copied as is); `state` two capital letters;
  `era` is `pre_2025_07` or `2025_07_plus` (`rating_method_change`).
- `model_use` (in the registry, not in the contract): 131 `model`; `overall_rating`, `health_inspection_rating` and
  their footnotes `ablation_only`; `chain_id` `product_only`. ML trains only on `model` features.

## 5. Labels

For label `n` with horizon H (`labels.yaml`) and buffer B (`buffers_months`: citations 8, penalties 12), V_L the
label vintage (the last vintage that is not a `stale_refresh`):

| Rule | Guarantee | Enforced by |
|---|---|---|
| `status_<n>` | one of `immature` (t + H + B > V_L), `positive` (an event in (cutoff, cutoff + H]), `censored` (no event and the home's last vintage < t + H + B), `negative` | `gold/labels.py`; §11 `immaturity_boundary`, `labels_match_ledgers` (recomputed from the silver ledgers) |
| `y_<n>` | 1 exactly when positive, 0 exactly when negative, null when censored or immature | contract `rules`: `y_matches_status`, `y_null_iff_unlabelled` |
| `split_<n>` | one of `train`, `calib`, `purge`, `test`, `score`; `score` exactly when `immature`; windows are whole calendar months ending at V_L − (H + B) | `gold/splits.py`; contract rule `score_iff_immature`; ML checks gold's test months against its own `splits.yaml` (`training/data.py`) and the settings hashes (`check_gold_settings`) |
| Nesting | `y_g6 = 1` implies `y_g12 = 1` (same source, shorter window) | §11 `nesting_g6_implies_g12` |
| Events | G+ citations (`gplus_severities` G–L, not removed by CMS) or any penalty, first published by V_L | §11 `labels_match_ledgers` |
| Training | each `required_labels` label (g12, g6) has a positive and a negative training row | `training_gate_failures` (gold exits 2) |

## 6. Versioning and provenance

- **`gold/_current.json`**: `{state, run_id, v, v_labels, verified, sha256}`; written `promoting` first and
  `current` last, so a crash in between is never read as a valid gold.
- **`gold/dataset_manifest.json`**: `dataset_version` (first 16 hex of a sha256 over the partitions' sha256,
  so identical data gives the same version), `verified`, `v`, `v_labels`, `spine_start`, buffers and horizons,
  feature families, every bronze source zip, vintage flags, `config_sha256` (features, registry, QM measures,
  labels and splits settings), `git_commit` and `git_dirty`, `rows` (`total`, `months`), `rows_per_split`, the
  partitions' sha256 and the merged file's. Only `built_at` changes between identical builds.
- **`verified: true`** only when every blocking §11 check passed. ML refuses an unverified gold unless
  `allow_unverified`; the snapshot refuses it unless `--allow-unverified` (tagged `-unverified`).
- A release snapshot is versioned under DVC (`docs/runbooks/gold-snapshot.md`).

## 7. Row counts and volume (full data)

| Check | Value | Blocking | Source |
|---|---|---|---|
| rows per `t` | 14,000–15,600 (measured 14,686–15,238) | yes | `configs/gold_checks.yaml` `rows_per_t` |
| change between consecutive months | at most 2 % (measured at most 0.25 %) | no (flag) | `max_month_change_pct` |
| model features in training months | at least 5 % non-null, unless listed in `sparse_ok` | yes | `min_non_null_rate_train` |
| base rate jump between months | 5 points | no (flag) | `base_rate_jump_pp` |
| production gold measured | V 2026-10, 775,400 rows | | `configs/gold_checks.yaml` header |

The toy world (`tests/gold/make_toy_silver.py`) writes its own `gold_checks.yaml` fitted to 4–5 homes a month.

## 8. How the contract is checked

- `tests/gold/test_dataset_contract.py` (every pull request): the YAML loads as a validate baseline; its columns
  are exactly the keys, the registry's features in order and the labels; feature dtypes are the registry's; the key
  and label rules equal the `spine` and `labels` contracts; the footnote lists equal `footnote_reasons`; and the toy
  world's verified gold passes `check_schema` and `check_month` in every month, with a manifest and
  `_current.json` that match it.
- The §11 gate (`gold/verify.py`) on every gold run: keys, row counts, columns against the registry, label
  correctness from the ledgers.
- ML `check_inputs` (`training/data.py`): the columns it uses, their dtypes against the registry, the key, CCNs.

**Not wired into `precursor-pipeline validate`.** `configs/validation.yaml` still lists only `spine` and `labels`
for gold. `validation/tables.py` reads a gold table as `gold/<table>/part-0.parquet`, which this dataset does not
have (it is `t=` partitions plus `facility_month_dataset.parquet`). Wiring it needs a per-table path or
`partition_key`, and per-table drift thresholds first: with today's single set (`drift` in `validation.yaml`), 136
features would add month-over-month warnings to every run. Both are follow-ups (`docs/VALIDATION.md`).

## 9. Changing the dataset

Adding, renaming or retyping a feature means changing `configs/feature_registry.yaml` (and the column contract
`configs/contracts/facility_month_dataset_spec_columns.csv` it is generated from) **and** this YAML; the test fails
until they agree. A new label adds its three columns to `labels.yaml`, `configs/contracts/labels.yaml` and here.
