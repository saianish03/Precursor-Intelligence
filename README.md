# Precursor Intelligence

An end-to-end MLOps application - Nursing Homes Risk Assessment for the Insurance Industry.

**Live:** [the app, precursor.site](https://precursor.site) ([backup address](https://precursor-api-852874974077.us-central1.run.app/), for networks that block the domain) · [the project site, with interactive pipeline diagrams](https://aakash-2904.github.io/Precursor-Intelligence-site/)

Every month, Precursor Intelligence gives each U.S. nursing home (CMS-certified skilled nursing facility) a
calibrated probability of a **serious health citation (scope/severity G to L) in the next 12 months**, for
long-term-care liability insurers. An Airflow 3 pipeline turns the monthly CMS open-data releases into a
point-in-time training table; LightGBM turns that table into calibrated, explained scores; four LangChain agents
write short briefs from the scores and the CMS records behind them, and every claim is checked in code before it is
shown. Underwriters use it through a web app: this month's riskiest homes, a facility's score and its reasons, a
book of facilities, the model's health and what the CMS requirements say.

> **Status (December 2026): complete and in production.**
> - **Pipelines:** four Airflow DAGs on a GCP VM: the hourly release check, the data pipeline (landing → bronze →
>   silver → gold, validated), the ML pipeline (train, evaluate, gate, register, score, explain, monitor) and the
>   agents' evidence build. Scores go to GCS and BigQuery.
> - **Model:** the champion is **v3** (LightGBM), promoted on 2026-12-03 after all seven gates passed. It scores
>   14,681 homes for data month 2026-11, with PR-AUC 0.470 (95 % CI 0.454 to 0.486), 1.85 times the 25.4 % base rate,
>   and a calibration error of 0.028 ([section 8](#8-ml-model-development-and-results)).
> - **Product:** a FastAPI API and a React app on Cloud Run at [precursor.site](https://precursor.site), behind
>   sign-in, with the four agents on gpt-oss-120b (Vertex AI) ([sections 9](#9-the-agents) and [10](#10-the-app-and-the-api)).
> - **Operations:** Terraform applied only in CI, CI on every pull request, image builds on every merge, deploys from
>   `main` by hand, and monitoring with email alerts ([section 11](#11-deployment-and-monitoring)).
>
> **Where to start:** the architecture in [section 2](#2-architecture), the results in
> [section 8](#8-ml-model-development-and-results), deploying it in [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md), and
> running it on a laptop in [section 13](#13-getting-started).

---

## Contents

1. [What is built](#1-what-is-built)
2. [Architecture](#2-architecture)
3. [The data](#3-the-data)
4. [The pipeline, layer by layer](#4-the-pipeline-layer-by-layer)
5. [The Airflow DAG](#5-the-airflow-dag)
6. [Data validation](#6-data-validation)
7. [Data bias detection and mitigation](#7-data-bias-detection-and-mitigation)
8. [ML model development and results](#8-ml-model-development-and-results)
9. [The agents](#9-the-agents)
10. [The app and the API](#10-the-app-and-the-api)
11. [Deployment and monitoring](#11-deployment-and-monitoring)
12. [Storage, metadata and environments](#12-storage-metadata-and-environments)
13. [Getting started](#13-getting-started)
14. [Tests and CI](#14-tests-and-ci)
15. [Data versioning with DVC](#15-data-versioning-with-dvc)
16. [Repository layout](#16-repository-layout)
17. [Documentation map](#17-documentation-map)
18. [Known limitations](#18-known-limitations)
19. [Contributing](#19-contributing)

---

## 1. What is built

| Area | What it does | Status |
|---|---|---|
| Ingestion | Discovers and downloads the CMS archive and current release, extracts the 7 in-scope tables, inventories every file and picks one per table and month | Built |
| Bronze | Every selected file as lossless, all-text Parquet per table and month, with lineage and content hashes | Built |
| Silver | Harmonised column names and types across six years of CMS renames; event ledgers; facility universe; calibration of label buffers | Built |
| Gold | Point-in-time spine, 6 feature families (incl. CMS quality measures), labels, splits and the training table; a quality gate before promotion | Built |
| Validation | Pandera schema contracts and month-over-month drift checks on silver and gold, inside the DAG | Built |
| Bias slicing | Representation, label-rate disparity, home-level significance tests, inspector (state) effects, missingness, censoring and drift per slice; train-only sample weights | Built (CLI) |
| Orchestration | One Airflow 3 DAG, one Docker container per task, run lock with teardown, exit-code retries, email alerts | Built |
| Cloud | Runs against `gs://precursor-intel-mlops-data`, one folder per layer; Terraform for GCP | Built |
| Reproducibility | DVC test pipeline, deterministic outputs, manifests with sha256s, CI on Python 3.12 | Built |
| Release gate | `check_release`: run only when CMS publishes something new | Built: DAG `cms_nh_release_check`, hourly, in production |
| ML training and selection | LightGBM, logistic regression and their ensemble, Platt-calibrated out of fold; chosen on training data after a bias check | Built (W1) |
| ML evaluation, bias and gates | Held-out metrics with bootstrap CIs, baselines, Fairlearn slices, the reweighting trade-off, 7 deterministic gates, a model card | Built (W2) |
| Explanations and scoring | Exact SHAP: global importance and the top reasons of every home; scores and chain roll-up published to GCS | Built (W3) |
| ML platform | MLflow tracking and model registry on the VM (artifacts in GCS), images, the whole ML chain in CI | Built (W4) |
| ML orchestration | DAG `cms_nh_ml`: decide (retrain, score, skip, re-tune), promote and rollback, PSI drift monitoring, a run-summary email | Built (W6) |
| Score publishing | Scores, reasons, SHAP values and chain roll-ups in GCS (the source of truth) and BigQuery, partitioned by month | Built |
| Agents | Four single-purpose agents (facility, regulations, model health, book) whose output is checked in code; evidence and pre-built briefs from DAG `cms_nh_agents` | Built (section 9) |
| API and app | FastAPI and a React app on Cloud Run at precursor.site; Google or password sign-in, an allowlist and access requests | Built (section 10) |
| Deployment and monitoring | Terraform applied in CI, CD image builds, deploys by hand with a pinned commit, log metrics, 8 alert policies and 2 dashboards | Built (section 11) |

**The production data (gold V = 2026-11):** 790,081 home-months × 148 columns (136 features), 53 monthly partitions
(t = 2022-01 → 2026-11), from 64 CMS vintages (2021-01 → 2026-11). The 2026-11 production run (2026-12-03) took
19 minutes for the data pipeline, retrained and promoted champion v3 through all seven gates, built the agents'
evidence and pre-built 60 briefs. A full backfill through Airflow into the GCS bucket ran 37/37 tasks green in
26.5 min and gave gold byte-identical to the local-disk run of the same zips (PR #30).

**The model:** champion v3 (LightGBM, 119 features) scores PR-AUC 0.470 (95 % CI 0.454 to 0.486) on the held-out months
2025-02 and 2025-03, 1.85 times the 25.4 % base rate, and scores all 14,681 homes for 2026-11 (section 8).

---

## 2. Architecture

![Overall architecture](docs/img/overall_architecture.svg)

*The whole system on one page: the data pipeline (CMS releases to a validated gold table), the ML pipeline (train,
gate, register, score, monitor), the agents DAG that prepares evidence and briefs, and Serving (FastAPI with the four
agents and their validators, behind the web app), with the stores each part reads and writes.*

**[▶ Open the live interactive version](https://aakash-2904.github.io/Precursor-Intelligence-site/#architecture)**

![Data pipeline architecture](docs/img/data_pipeline_architecture.svg)

*The data pipeline. Numbered steps: 1 new CMS releases are downloaded and inventoried · 2 raw files are stored as
lossless Parquet · 3 tables are cleaned and aligned across years · 4 point-in-time features and labels are built ·
5 gold is published only if the gate passes · 6 every stage records its run in metadata. The moving dashes show the
direction of the data flow; the red dashed line is the failure path to quarantine.*

**[▶ Open the live interactive version](https://aakash-2904.github.io/Precursor-Intelligence-site/#data)**

![ML pipeline architecture](docs/img/ml_pipeline_architecture.svg)

*The ML pipeline, DAG `cms_nh_ml`, built in work packages W0 to W6. Numbered steps: 1 new gold arrives and `decide`
picks retrain, score, skip or re-tune (or, by hand, promote) and pins that gold run · 2 leakage-safe windows, facility-grouped folds and
frames are cut · 3 LightGBM, logistic regression and their ensemble are trained, Platt-calibrated and one is picked
after a bias check · 4 held-out metrics, bias slices, SHAP and a model card are logged to MLflow · 5 deterministic
gates decide `@champion` or `@challenger` · 6 the champion scores every facility with reasons and chain roll-ups ·
7 scores are published and drift monitoring writes the status and emails a summary. The highlight moving across the
stages follows one monthly run; scores flow on to BigQuery and to the agents and the app (sections 9 and 10). What is built and the results: [`docs/ML_PIPELINE.md`](docs/ML_PIPELINE.md);
the design: [`docs/ML_PIPELINE_SPEC.md`](docs/ML_PIPELINE_SPEC.md).*

**[▶ Open the live interactive version](https://aakash-2904.github.io/Precursor-Intelligence-site/#modeling)**

**More live diagrams on the site:** [agents](https://aakash-2904.github.io/Precursor-Intelligence-site/#agents) · [deployment](https://aakash-2904.github.io/Precursor-Intelligence-site/#deployment) · [monitoring](https://aakash-2904.github.io/Precursor-Intelligence-site/#monitoring)

**How the ML pipeline works.** The data pipeline ends at gold, a point-in-time training table. The ML pipeline
starts there and turns gold into a calibrated, explained risk score for every nursing home, every month. It is
one Airflow DAG, `cms_nh_ml`, triggered when the data pipeline publishes gold (asset `cms_nh_gold`) or by hand.

| Step | Stage | Built in | What it does |
|---|---|---|---|
| 1 | Decide and pin | W6, W0 | Checks what changed: new matured labels or new code → **retrain**; only new features → **score**; nothing new → **skip**. Re-tune when monitor asked for one for this gold run (the follow-up run the DAG starts) or by hand (`mode=retune`): tune, then train, evaluate and gate a tuned challenger, never promoted. Promote (`mode=promote`) is run by hand; `auto` never picks it. Pins the gold run it reads, so a later data run cannot change its input mid-run |
| 2 | Prepare | W0 | Cuts leakage-safe windows (the evaluation gap equals the production lag: 12-month horizon plus 8-month posting buffer = 20 months), facility-grouped folds (a home is never on both sides of a split) and the training frames |
| 3 | Train and select | W1 | Trains LightGBM, logistic regression and their ensemble, Platt-calibrates each on out-of-fold predictions, and picks one on training data only, after a bias check |
| 4 | Evaluate | W2 | Scores the chosen model on the newest matured months it never saw: PR-AUC against the base rate (about 25 %), precision@5 % and @10 %, Brier, ECE and the course metrics; bias slices, SHAP and a model card, all logged to MLflow |
| 5 | Gate and promote | W2 | Deterministic gates in code (`evaluation/gates.py`), not judgment. All pass and a champion exists → `@champion` in the MLflow registry; otherwise it stays `@challenger`, the current champion keeps scoring and an email goes out. The first version (`gates.first_run: challenger`) and any rollback are promoted by hand with `mode=promote` (Checkpoint ML-A) |
| 6 | Score and explain | W3 | The champion scores every facility for the newest month, with its top SHAP reasons, and rolls the scores up to chains |
| 7 | Publish and monitor | W3, W6 | Scores go to GCS, the source of truth, and are loaded into BigQuery (`precursorintelligence_scores`, partitioned by month). PSI drift monitoring writes `status/latest.json` and emails a run summary; high drift emails a **re-tune request** (the teal wire to Notify) and starts a follow-up run that tunes with Optuna and gates the tuned model as a challenger, for a person to review |

- **Batch, not online.** CMS publishes once a month, so scores are computed once a month and stored. There is no
  model server; "deploying" a model means moving the `@champion` alias.
- **Same image, thin DAG.** Every task runs `precursor-pipeline ml <command>` in the same `precursor-pipeline`
  image as the data pipeline; the memory-heavy steps (`train`, `tune`, `evaluate`) share the `heavy` pool's one
  slot with gold's build (W4, W6).
- **Behaviour lives in config.** Windows, thresholds and feature excludes are in `configs/ml.yaml`; the feature
  list comes from `configs/feature_registry.yaml`, so new features (such as W5's quality family: 41 features, 33 of them used) change the
  model by config, not code.
- **Idempotent and auditable.** Runs are keyed on gold's `dataset_version` and a `recipe_hash` and are seeded, so a
  rerun gives the same models. Every promotion, hold and rollback is a row in `ml_runs` and a tag in MLflow.
- **The test window is looked at once.** It is used to report and gate, never to choose.

In one line: gold in → decide → prepare → train → evaluate → gate → score → publish and monitor → scores out, with
MLflow tracking every step and drift starting a re-tune whose tuned challenger a person reviews.

**Shared by both pipelines:**

- **Files stay files.** Every layer is Parquet on one object store: local disk in development, Google Cloud Storage
  in test and production. All I/O goes through the `ObjectStore` / `TableSink` ports, so the same code runs on
  both. No database for intermediate layers.
- **DAGs are thin.** Every task runs exactly one CLI command (`precursor-ingest …` or `precursor-pipeline …`) in
  the `precursor-pipeline` image. The same commands run by hand, in tests and in Airflow.
- **Behaviour lives in `configs/`**, logic in `src/precursorintelligence/`, wiring in `dags/`.
- **Laptop = GCP.** The compose file, images and DAG are identical; only `docker/airflow-local/.env` differs.

The full write-up, with every component, path and table: [`docs/DATA_PIPELINE_SPEC.md`](docs/DATA_PIPELINE_SPEC.md)
and [`docs/AIRFLOW_PIPELINE.md`](docs/AIRFLOW_PIPELINE.md).

---

## 3. The data

### 3.1 Source

CMS Provider Data Catalog, nursing homes: the archive of monthly releases plus the current release and the
metastore API. **64 vintages, 2021-01 → 2026-11** (CMS skipped a few months, e.g. 2025-08); an hourly release check
picks up each new one. The month a release describes is read from the
`Processing Date` inside each file, never from the zip name. CCN (the facility id) is always 6-character text.

| CMS table | Grain | Used for |
|---|---|---|
| Provider Information | home × release | Facility universe; facility, staffing, turnover and status features |
| Health Deficiencies | one citation | Citation-history features; the G to L labels |
| Inspection Dates | one survey | When the next inspection is due |
| Penalties | one penalty | Enforcement features; penalty labels |
| MDS Quality Measures | home × measure × release | Clinical-quality features (the quality family) |
| Medicare Claims Quality Measures | home × measure × release | Hospitalisation and ED-visit features (the quality family) |
| Citation Code Look-up | one F-tag | Tag → category and description; the regulations agent's search corpus (643 F-tags) |

### 3.2 Targets

| Label | Definition | Role |
|---|---|---|
| `y_g12` | Any health citation with scope/severity **G to L** on a survey in the next **12 months** | Primary model |
| `y_g6` | The same over 6 months | Between-renewal early warning |
| `y_pen12` | Any fine or payment denial in the next 12 months | Built for comparison; role open |

### 3.3 The two leakage rules

1. **Features** for month t use only what CMS had published in the release of month t (plus t−6 and t−12 for
   change features), with `event_date <= cutoff_date`.
2. **Labels** count only events strictly after `cutoff_date` and within the horizon, from **event ledgers** that
   union every release (closed homes and old inspection cycles drop out of later files). A label is final only
   after its maturity buffer: **8 months for citations, 12 for penalties**, measured on the archive.

Both rules are enforced in gold and tested in `tests/leakage`.

### 3.4 Gold training table (`gold/facility_month_dataset`, partitioned by t)

| Column group | Columns | Notes |
|---|---|---|
| Keys and date | `ccn`, `t`, `cutoff_date` | One row per home and month |
| Survey timing | 9 | Days since / until the standard survey, overdue flag, survey counts |
| Citations | 26 | Counts by severity band and category, severity points, worst severity on recent surveys |
| Enforcement | 7 | Fines and payment denials: counts, amounts, recency |
| Facility and staffing | 47 | Beds, ownership, hours per resident day, turnover, CMS footnotes, 6- and 12-month changes |
| Context | 6 | The state's G+ rate and median staffing, the home relative to its state, rating era |
| Quality measures | 41 | MDS and claims measures: falls with injury, UTIs, rehospitalisation, antipsychotic use, pressure ulcers, their changes |
| Labels, status, splits | 9 | `y_*`, `status_*` (positive / negative / immature / censored), `split_*` |

136 registered features (`configs/feature_registry.yaml`): 131 `model`, 4 `ablation_only` (the overall and
health-inspection star ratings and their footnotes, never features), 1 `product_only` (`chain_id`). The model uses
119 of the 131: `configs/ml.yaml` excludes 12 for definition changes or drift. At V = 2026-11 gold has 790,081 rows
and 148 columns over 53 months (2022-01 → 2026-11); a purge gap separates train from test because the label windows
overlap.

Every gold run also writes the same rows, columns and dtypes as **one file**, `gold/facility_month_dataset.parquet`
(sorted by `t`, then `ccn`), for readers that want a single file. It is rebuilt in full each run, never appended to
(revised history, matured labels and moved splits change earlier months), promoted with the other outputs, and its sha256
is in `gold/_current.json` and under `merged_file` in `dataset_manifest.json`.

---

## 4. The pipeline, layer by layer

| Layer | Command | Reads | Writes | Metadata |
|---|---|---|---|---|
| **Ingestion** | `precursor-ingest step1 …` | CMS archive, current release, metastore | `landing/cms_nh/{catalog,zips,extracted}/`, `quarantine/` | catalog, source_datasets, download_log, extracted_files, inventory, anomalies |
| **Bronze** | `precursor-pipeline bronze` | selected inventory rows, landing CSVs | `bronze/<table>/vintage=YYYY-MM/` (7 tables) | bronze_files, vintage_flags |
| **Silver** | `precursor-pipeline silver [--calibrate]` | bronze; column map, keep-lists, value maps | 15 silver tables, ledgers, universe, `gold/dim_facility_latest` | silver_partitions |
| **Gold** | `precursor-pipeline gold` | silver, ledgers; labels, splits, feature registry | `gold/` spine, features, labels, dataset (per month and as one merged file), `_current.json`, manifest | run_log |

- **Ingestion:** checksums and size checks; failed downloads go to `quarantine/`, never to landing; one file per
  table and month is selected; a Checkpoint 1 report and anomaly alerts.
- **Bronze:** refuses to start while any inventory row is pending; flags releases CMS republished without changes
  (`stale_refresh`, e.g. 2025-09).
- **Silver:** maps every raw header to one canonical name by vintage range (checked against all 427 selected
  files); unions events into ledgers; in backfill, measures posting lag to set the maturity buffers.
- **Gold:** builds in `gold/_staging/run=<id>/`, then runs a gate (structure, label logic, leakage, coverage).
  Any failed check is exit 2 and nothing is published; on a pass, gold is promoted and `gold/_current.json`
  records each file's sha256.

**Gold is rebuilt, not appended.** Every run recomputes the whole table from silver, so a new month is never just added at
the bottom: old rows change when new data arrives.
- **Labels mature.** A row that is `immature` today (its 12-month window is still open) becomes positive or negative later;
  appending would leave the old "unknown" in place for ever.
- **Splits move.** Each new V shifts the train / calibration / purge / test windows, so many old rows change their split.
- **CMS revises history.** Citations are corrected or removed, which changes older features.

Rows that did not change come out byte-identical, so a full rebuild is cheap to check (the sha256s in `gold/_current.json`).

---

## 5. The Airflow DAG

One DAG, `cms_nh_pipeline` (Airflow 3, `max_active_runs=1`): manual on a laptop; on the GCP VM, started by the hourly release check `cms_nh_release_check` when CMS has new data (or by hand).

![Airflow DAG cms_nh_pipeline](docs/img/dag_cms_nh_pipeline.svg)

*Every task of the DAG, grouped by TaskGroup. Blue arrows hand an Airflow asset to the next group; the purple
dotted line is `release_lock`, the teardown of `acquire_lock`. The status dots replay a simulated run in DAG order
(they are not live Airflow state). `check_release` stands for the hourly DAG `cms_nh_release_check`, which starts this
one through the `cms_nh_release` asset; downstream, `cms_nh_gold` starts the ML DAG, whose `cms_nh_scores` starts the
agents DAG.*

![Airflow Gantt chart of a successful cms_nh_pipeline run on GCP](docs/img/airflow_gantt_chart.png)

*The Airflow Gantt chart of a successful `cms_nh_pipeline` run on GCP: every task's start and duration, with all
layers written to the GCS bucket.*

```
acquire_lock → discover_download → pending_entries → extract_inventory[one per zip] → resolve_report
  → check_anomalies → alert_anomalies                                    (asset cms_nh_landing)
  → load_bronze                                                          (asset cms_nh_bronze)
  → build_silver → validate_silver                                       (asset cms_nh_silver)
  → build_gold → validate_gold                                           (asset cms_nh_gold)
release_lock = teardown of acquire_lock (runs after a failure too)
```

| Mechanism | How it works |
|---|---|
| Run lock | `data_pipeline` lock in `run_lock`; one run at a time; stale after 12 h |
| Teardown | `release_lock` is an Airflow teardown of `acquire_lock`, so a failed run still shows as failed |
| Exit codes | 0 ok · 1 error (retried 2 × 5 min) · 2 bad data / validation · 3 bad config (2 and 3 fail at once) |
| Mapping | `extract_inventory` is mapped, one copy per pending zip, up to 3 in parallel |
| Assets | `cms_nh_landing` → `cms_nh_bronze` → `cms_nh_silver` → `cms_nh_gold` (only when gold publishes and validates) |
| Alerts | Email (`PI_ALERT_EMAIL_TO`): every failed run, a failed `release_lock`, new error anomalies, a CMS release stuck partial for 3 days or a release the pipeline never started (`cms_nh_release_check`) |
| Params | `mode` (monthly / backfill), `calibrate`, `stop_after` (node by node), `entry_ids` (development) |
| Run modes | Monthly: only new or changed inputs; gold rebuilds and recomputes every label. Backfill: everything plus calibration |

### 5.1 Pipeline flow optimisation

The Gantt chart above (a full backfill of 23 zips into the GCS bucket, 37 tasks, 26.5 min) shows where the time goes:

| Task group | Time | Note |
|---|---|---|
| Download | 95 s | mapped, up to 3 zips in parallel |
| Bronze | 396 s | **the bottleneck**: one task for every table and month; peak memory about 2.3 GB |
| Silver | 270 s | one task, plus calibration in a backfill |
| Gold | 262 s | rebuilt in full each run; peak memory about 2.2 GB on the subset |

What already speeds a run up (measured in [`docs/runbooks/airflow-local.md`](docs/runbooks/airflow-local.md) §8.2, local disk):
- **Only new or changed inputs are processed.** A monthly run skips every zip and file it already has: a rerun of 23
  already-processed zips took 56 s, against 107 s for the first load of 14, and bronze and silver outputs are byte-identical.
- **Parallel per-zip extraction** (`extract_inventory` is mapped, up to 3 at once).
- **`stop_after`** runs a node at a time, and a monthly run validates only the latest silver month.

The next step would be to split bronze by table so its tasks run in parallel; it is not built yet.

Details and the metadata schema: [`docs/AIRFLOW_PIPELINE.md`](docs/AIRFLOW_PIPELINE.md). Running it:
[`docs/runbooks/airflow-local.md`](docs/runbooks/airflow-local.md).

---

## 6. Data validation

`precursor-pipeline validate --layer silver|gold` checks a layer month by month and changes nothing.

- **Schema (Pandera, `configs/contracts/<table>.yaml`):** missing or unexpected columns, types, nulls, ranges,
  allowed values, the CCN pattern, unique keys, and label consistency (`y` null exactly when immature or
  censored, `split = score` exactly when immature).
- **Drift vs the previous month (`configs/validation.yaml`):** row-count change, null-rate jumps, mean shifts.
- **In the DAG:** `validate_silver` runs before gold, so bad silver never reaches gold; `validate_gold` runs after
  `build_gold` and emits `cms_nh_gold`. A schema violation is exit 2; drift is a warning. Every anomaly is a row
  in `dq_results`.

**Why Pandera, not Great Expectations or TFDV:** Pandera is already a dependency of the pipeline image and validates
Polars frames natively, so there is no conversion and no extra service. The schema is one reviewable YAML file per
table. Great Expectations and TFDV would each add a heavy dependency and their own store for expectations and
statistics; here the statistics are plain JSON reports and `dq_results` rows next to the other nodes' outputs.

Details: [`docs/VALIDATION.md`](docs/VALIDATION.md).

---

## 7. Data bias detection and mitigation

`precursor-pipeline bias-report` slices gold and checks whether some kinds of homes are represented, labelled or
measured differently, before any model exists. Slices are facility attributes and state inspection practice
(CMS facility data has no person-level demographics): state, CMS region, ownership, bed band, chain status,
in-hospital, CCRC, SFF status and star band, plus crossings (including star band × rating era).

| Check | Method |
|---|---|
| Representation | Rows and homes per slice; small slices (under 30 homes or 500 labelled rows) are reported, never ranked |
| Label-rate disparity | Rate per slice against the rest, Wilson intervals, four-fifths ratio |
| SliceFinder testing | Cohen's h and a z-test with **home-clustered variances** (a home's labels are correlated across months), Benjamini-Hochberg FDR; risk tiers (SFF, star band) are never "problematic" |
| Inspector (rater) effects | Per state: label rate vs inspection frequency and backlog, citing severity, past rate (persistence) |
| Missingness and censoring | Null-rate and closed-home gaps per slice |
| Drift per slice | Flagged only beyond what random same-size samples of all homes show |
| Mitigation | Sample weights fit on training rows only (`sample_weights.parquet`); gold is never changed |

**Findings on real gold (V = 2026-08):** state is the strongest slice and partly a measurement effect (Illinois
62.8% vs 25.3% elsewhere; its inspectors cite more often and more severely). Ownership, size and setting differ
but below the effect-size threshold. With states shuffled between homes, the test finds 0 significant states in
20 of 20 runs. Mitigation as built on `dev` (status in #27): D1, D3, D4 and D5 as option A, D2 as A without the
within-state percentile.

Write-up: [`docs/bias/findings.md`](docs/bias/findings.md); method and outputs: [`docs/bias/README.md`](docs/bias/README.md).

---

## 8. ML model development and results

The course's model-development deliverable in short. The full write-up, with the method, every chart and the runs
behind the numbers: [`docs/ML_PIPELINE.md`](docs/ML_PIPELINE.md). Stage numbers refer to the ML diagram in section 2.

| Guideline | How it is met | Stage |
|---|---|---|
| Load versioned pipeline data | `ml prepare` pins gold's `_current.json`, checks the merged file's sha256 and records `dataset_version` | 1, 2 |
| Train and select | LightGBM, logistic regression and their log-odds ensemble, each Platt-calibrated out of fold; the highest out-of-fold PR-AUC among the candidates that pass a bias check | 3 |
| Validate on held-out data | the test month no step trains, tunes or selects on: PR-AUC, ROC-AUC, accuracy, precision, recall, F1, precision@k, Brier, ECE, with facility-bootstrap CIs and three baselines | 4 |
| Bias detection and mitigation | Fairlearn per slice value (ownership, size, chain, hospital-based, state, ...): calibration gap O−E, PR-AUC, false-negative rate; gate G7; the reweighting trade-off on every run, applied with `bias.mitigation: reweight` | 4, 5 |
| Hyperparameter tuning | Optuna TPE on 3 facility-grouped folds, search space in `configs/ml.yaml` (`ml tune`, `mode=retune`) | side task |
| Tracking and registry | one MLflow run per task (params, metrics, models, plots); registry `precursor_y_g12` with `@champion` and `@challenger` | 3 to 6 |
| Sensitivity | exact SHAP: global importance and every home's top 5 risk-raising and top 3 risk-lowering features; Optuna hyperparameter importances | 4, 6 |
| CI/CD, alerts, rollback | the whole chain on a synthetic gold on every pull request (a held gate fails CI); an email for every run; rollback = promote an earlier version | 5, 7 |
| Docker | every step is `precursor-pipeline ml <command>` in the `precursor-pipeline` image | all |

**Results of the production champion** (v3, LightGBM, 119 features, trained on verified gold for data month 2026-11
and promoted on 2026-12-03). Test months 2025-02 and 2025-03: 29,283 home-months, 14,650 homes, 25.4 % with a G to L
citation within 12 months. The evaluation fit ends 20 months before the test months, the same lag as live scoring.

| Model or rule | PR-AUC (95 % CI) | Lift over base rate | ROC-AUC | Brier | ECE | Precision@5 % | Precision@10 % |
|---|---|---|---|---|---|---|---|
| **Champion v3: LightGBM** | **0.470 (0.454-0.486)** | **1.85× (1.79-1.91)** | 0.706 (0.697-0.715) | 0.170 | 0.028 | 0.652 | 0.564 |
| Ensemble (candidate) | 0.472 | | | | | | |
| Logistic regression (candidate) | 0.467 | | | | | | |
| Baseline: citation severity, last 24 months | 0.390 | | | | | | |
| Baseline: overall star rating | 0.329 | | | | | | |
| Baseline: any prior G to L citation | 0.308 | | | | | | |
| Chance (the base rate) | 0.254 | 1.00× | 0.500 | | | | |

- **The champion** beats every simple rule (+0.162 PR-AUC over the prior-G+ rule) and passed all seven gates. It
  scores all 14,681 homes for 2026-11, with reasons and chain roll-ups (613 chains). LightGBM was picked on training
  data only (out-of-fold PR-AUC 0.5114 against 0.5109 for the ensemble and 0.5043 for logistic regression; within 0.002
  the simpler model wins).
- **Both test months agree:** 2025-02 (a development month, never used for decisions) scores 0.471 and 2025-03, the
  first month nobody had looked at, scores 0.470. More than half of the riskiest tenth (56.4 %) and 87.4 % of the
  riskiest 1 % had a serious citation within the year.
- **Calibration:** predicted and observed rates differ by 2.8 points on average (ECE 0.028). The top three tenths
  over-predict by 5 to 7 points, so the app says "estimated probability", never "will be cited".
- **End to end on the laptop stack** (spec §17.2, all passed before production):
  - a run with nothing new skips;
  - a rescore is identical;
  - a re-tune runs alone;
  - a second version was promoted automatically through all seven gates;
  - a deliberately weak candidate was held;
  - a rollback moved the champion back.

  Every run emails its summary. In production, the 2026-11 run retrained and promoted v3 automatically.
- **Bias:** gate G7 checks the calibration gap, PR-AUC and false-negative rate per slice against the champion, with
  Benjamini-Hochberg correction; v3 passed it. On the first champion's runs, reweighting by ownership would have cost
  0.006 out-of-fold PR-AUC and widened the largest gap (0.016 to 0.022), so it stays off; the trade-off is in every
  model card.
- **Tuning:** two Optuna runs of 30 trials scored between 0.509 and 0.511; tree depth and logistic regression's `C`
  matter most, so the base parameters stay (a proposal is applied only through a reviewed PR).
- **What drives the score:** the home's state and the state's recent G+ rate, its size, and its own complaint and
  citation history; staffing and quality measures add the rest. Within one state the PR-AUC is 0.387.
- **Model history:** v1 was the first champion on the laptop stack (approved at Checkpoint ML-A on 2026-11-17), v2
  scored 2026-10, and v3 scores 2026-11.

<table>
<tr>
<td><img src="docs/img/ml/candidates.png" alt="Test PR-AUC of the candidates and baselines with CIs" width="420"></td>
<td><img src="docs/img/ml/shap_top20.png" alt="Top 20 features by mean absolute SHAP" width="420"></td>
</tr>
<tr>
<td><img src="docs/img/ml/bias_slices.png" alt="Calibration gap, PR-AUC and false-negative rate by slice" width="420"></td>
<td><img src="docs/img/ml/param_importances.png" alt="Optuna hyperparameter importances" width="420"></td>
</tr>
</table>

*From the first champion's (v1's) runs on the laptop stack, the same recipe as v3, on test month 2025-02:
candidates and baselines; the top 20 features by mean |SHAP|; bias by slice (calibration gap with its CI against
±0.05, PR-AUC, false-negative rate at the top 10 %); hyperparameter importances from the DAG's re-tune.*

Screenshots of MLflow (runs, model card, registry), Airflow (the DAG runs) and the run emails: [`docs/ML_PIPELINE.md` §14.1](docs/ML_PIPELINE.md#141-screenshots-from-the-stack). To run it: section 13.4.

---

## 9. The agents

Four single-purpose agents turn the month's evidence into short written briefs. They are not chatbots: each takes a
fixed input, reads only its own tools, and its answer is checked in code before anyone sees it.

| | Facility investigation | Regulatory evidence | Model ops analyst | Portfolio briefing |
|---|---|---|---|---|
| Answers | "Why is this home risky?" | "What do the CMS requirements say about this?" | "Is the scoring model healthy?" | "How risky is this book?" |
| Input | a CCN and one of `overview`, `citations`, `penalties` | a question (1 to 500 characters) | none | 1 to 500 CCNs |
| Reads | the home's score, SHAP reasons, 36 months of citations and penalties, its chain | BM25 search over the 643 CMS F-tag descriptions, with everyday-word expansion | the month's status, gates and evaluation files | counts computed in code, plus the cached facility briefs of the book's riskiest homes |
| Endpoint | `POST /api/v1/facilities/{ccn}/brief` | `POST /api/v1/evidence/search` | `GET /api/v1/ops/report` | `POST /api/v1/portfolio/brief` |
| Golden set | 42 cases | 50 cases, plus retrieval hit@k | 18 cases | 14 cases |

- **Model:** gpt-oss-120b on Vertex AI (`configs/agents_runtime.yaml`), with LangChain for the tool loop.
- **Checked in code:** every evidence ID must exist, every number must match its record, driver directions must match
  the model, and regulation quotes must be verbatim. A failed check gets one retry with the reason; if it fails again,
  a fixed template answers and says so. Every brief carries its caveat, e.g. "Regulatory risk, not a claims prediction."
- **Read-only, and retrieved text is data:** the agents can't change scores or records, and text inside CMS records is
  never followed as an instruction (a protected injection case is in the model-ops golden set).
- **Prepared every month:** DAG `cms_nh_agents` (started by `cms_nh_scores`) builds the evidence files the API serves
  and the regulations corpus, then pre-builds the facility brief for a demo book and the month's 50 riskiest homes
  (60 briefs for 2026-11), so the common pages answer at once instead of in 40 to 60 seconds.
- **Limits:** answers are cached, and the service stops new agent runs at a daily limit shared by every instance
  (300 runs or $10 of model spend, whichever comes first). The facility agent can call the regulations agent as a sub-agent; that wiring is built and
  tested but switched off in production.
- **Evaluated before a prompt changes:** `llm-eval.yml` runs an agent's golden set against the live model with a spend
  cap; a prompt's `version` goes up only after its golden set passes, and CI checks that rule (`evals/README.md`).

Design and decisions: [`docs/AGENTS_PLAN.md`](docs/AGENTS_PLAN.md); running and checking them:
[`docs/runbooks/agents.md`](docs/runbooks/agents.md).

---

## 10. The app and the API

**[precursor.site](https://precursor.site)** is one Cloud Run service (`precursor-api`): FastAPI serves the API and
the built React app from the same origin.

| Page | What an underwriter sees |
|---|---|
| This month | The national picture: the riskiest homes, how risk spreads across tenths, the states and chains that concentrate it |
| Facilities | Search and filters, or paste a book of up to 500 CCNs; CSV export; the book brief (portfolio agent) |
| Facility profile | The estimated probability, rank and tenth, the factors that raise and lower it, 36 months of citations and penalties, the chain, and the facility brief |
| Model | The model's health: version, gates, test results with intervals, drift, and the model report (model-ops agent) |
| Regulations | Ask what a CMS requirement says; quotes and cited claims (regulations agent), linked from every citation's F-tag |
| Watchlist, Agents, Method | A saved list of homes, the four agents in one place, and how the score is made |
| Admin: access requests | The team approves people who asked for access |

- **Every number shows its data month and model version,** and every claim in a brief links to the CMS record it
  rests on. Scores are shown as estimated probabilities, never as verdicts.
- **Sign-in:** Google, or an email and a password, for emails on an allowlist. Anyone can request access on the
  landing page; the team is emailed and approves the request in the app. A Gmail address is told to sign in with
  Google; any other address gets a link to set its password (valid 24 hours, once). The session ends when the browser closes.
- **The API** (`backend/`, typed contract in `frontend/src/api/openapi.yaml`): `/health`, `/public/summary`,
  `/status`, `/overview`, `/facilities` (search, filters, a book), `/facilities/{ccn}`, `/ops`, the four agent
  endpoints above, the session and password endpoints, `/watchlist`, `/access-requests` and the admin routes. The API's
  service account can read only the agents' evidence files, never the rest of the bucket.
- **Stack:** React 19, Vite, TypeScript, Tailwind CSS 4 and TanStack Query (`frontend/README.md`); FastAPI on
  Python 3.12 (`backend/`). Hosting and sign-in decisions: [`docs/adr/0001-ui-hosting-and-auth.md`](docs/adr/0001-ui-hosting-and-auth.md).

---

## 11. Deployment and monitoring

Everything runs in one GCP project, `precursor-intel-mlops` (`us-central1`); the full guide, with every step and
check: [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

| Part | Where it runs |
|---|---|
| The four DAGs, MLflow, Postgres | A VM, `pi-airflow` (e2-highmem-4, 32 GB, 20 GB per task), Docker Compose; started on CMS release day, shuts itself down when idle |
| Data, scores, evidence | GCS `gs://precursor-intel-mlops-data` (object versioning) |
| Scores and agent logs for SQL | BigQuery: `precursorintelligence_scores` (partitioned by month), the metadata copy, the agents' call logs |
| API and app | Cloud Run `precursor-api`, 1 to 6 instances, at precursor.site |
| Agents' model | Vertex AI, gpt-oss-120b |
| Images | Artifact Registry: `pipeline`, `airflow`, `mlflow`, `api` |

**From a pull request to production:**
1. **CI** (`ci.yml`) runs on every pull request; the `ci-ok` check is required to merge into `dev` and `main`.
2. **CD** (`cd.yml`) builds, tests and pushes the four images on every merge that changes them, tagged with the
   commit; on `main` it also tags them `main-<sha>`, and those releases are kept for rollback.
3. **Terraform** (`terraform.yml`) plans on pull requests and applies only in CI, after a merge; it refuses destroys.
   GitHub logs in to GCP with Workload Identity Federation, so there are no service-account keys.
4. **`main`** is the production branch. It only ever moves by a fast-forward to a tested commit of `dev` (pushed by the
   lead, the one account the branch rules let do it), never by a merge button.
5. **Deploys are by hand, with a pinned commit:** `deploy-api.yml` (Cloud Run) and `deploy.yml` (the VM), from `main`.
   A rollback is the same command with an older release; a model rollback promotes an earlier MLflow version.

**Monitoring:** log-based metrics feed 8 alert policies, emailed to the team, and 2 Cloud Monitoring dashboards (ML
and agents):

| Area | Alerts |
|---|---|
| ML | drift or decay flagged (feature PSI over 0.25, score PSI over 0.1, a lift drop over 15 %, a stale champion); retraining triggered |
| Agents | fallback rate over the threshold; daily spend near the budget; runs that ended with no answer; requests refused by the daily limit |
| The app | an access request received; an email the app couldn't send |

Each monthly ML run also writes `status/latest.json` (read by the Model page) and emails a run summary; agent calls
are traced in Cloud Trace and queryable in BigQuery.

---

## 12. Storage, metadata and environments

**Object store layout** (`./data` locally, `gs://precursor-intel-mlops-data` in GCP; one folder per layer):

```
landing/cms_nh/{catalog,zips,extracted}/   quarantine/cms_nh/<run_id>/
bronze/<table>/vintage=YYYY-MM/            silver/<table>/…
gold/<table>/t=YYYY-MM/  gold/facility_month_dataset.parquet  gold/_current.json  gold/dataset_manifest.json  gold/_staging/
reports/<node>/run=<run_id>/  reports/<node>/latest/   metadata/<layer>/run_date=…/
ml/runs/<run_id>/   scores/v=YYYY-MM/   status/latest.json   agents/evidence/v=YYYY-MM/build=<id>/
```

`ml/runs/` holds each ML run's pinned input and frames, `scores/` the published scores, reasons, SHAP values and chain
roll-ups, `status/latest.json` the monitor's verdict, and `agents/` the evidence builds and cached briefs the API reads.

**Metadata:** Postgres database `precursor_meta` (SQLite only for single-process CLI runs and unit tests):
catalog, source_datasets, download_log, extracted_files, inventory, anomalies, bronze_files, vintage_flags,
silver_partitions, dq_results, run_log, run_lock, vintage_registry. Airflow keeps its own state in a separate database.

| Setting | Laptop | GCP VM |
|---|---|---|
| `PI_PIPELINE_ENV` | `dev` → `configs/dev.yaml` (local disk) | `prod` → `configs/prod.yaml` (GCS, object versioning) |
| Credentials | none, or `PI_GCP_CREDENTIALS_FILE` to run against the bucket | the VM's service account `sa-pipeline` (no key files) |
| Schedule | manual | `cms_nh_release_check` (hourly) starts a run when CMS has new data |
| Task memory | no limit | 20 GB per task container (the VM has 32 GB) |

Task containers sit on their own Docker network: they reach only Postgres and the internet (they open untrusted
zips), never the Airflow API or the Docker API.

---

## 13. Getting started

**Requirements:** Python 3.12 (3.11 may still install but is no longer tested), [`uv`](https://docs.astral.sh/uv/) 0.13 or newer (never pip; `uv.lock` uses the newer lockfile format, so an older uv fails `uv sync --frozen`: `uv self update`), Docker for Airflow, and about 2 GB of
free disk for the sample runs below (25 GB for a full-archive run). People who need pip can use `requirements.txt`, the same
pinned versions as `uv.lock` (`pip install -r requirements.txt`); CI fails if the two drift apart.

```bash
uv sync --all-extras
uv run python --version
```

`uv sync --all-extras` installs the exact versions from `uv.lock`, with every extra and the dev tools. `uv run python --version` must print 3.12.x.

> **Start with a sample.** With no filter, ingestion fetches every in-scope zip: every monthly archive zip plus the current
> release, about 2.5 GB downloaded and 18 GB extracted, 20+ minutes. Select zips with `--zip-dates` or `--entry-ids`
> (`uv run precursor-ingest step1 --help`); in Airflow, always pass `entry_ids`.

> **Just want to see it?** Open [precursor.site](https://precursor.site) and request access on the landing page.
>
> **Deploying to GCP** (setup, CI/CD, verification, rollback): [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md). This section runs it locally.
>
> **The app on a laptop:** `cd frontend && npm ci && npm run dev:fixtures` shows the app on recorded real data, with no
> API and no sign-in ([`frontend/README.md`](frontend/README.md)).

### 13.1 Run the pipeline from the CLI

Local disk under `./data` (git-ignored), process logs under `./logs/`; each step is one DAG task:

```bash
uv run precursor-ingest step1 --zip-dates 2025-07-30,2025-09-24
uv run precursor-pipeline bronze
uv run precursor-pipeline silver
uv run precursor-pipeline validate --layer silver
uv run precursor-pipeline gold
uv run precursor-pipeline validate --layer gold
uv run precursor-pipeline bias-report
```

- `step1` takes two releases: discover, download, extract, inventory, resolve, report.
- `bronze`: landing → bronze.
- `silver`: bronze → silver (add `--calibrate` in a backfill).
- `validate --layer silver`: schema and drift checks.
- `gold`: silver → gold, behind the gate.
- `bias-report`: writes to `reports/bias/`.

Gold needs enough history for a training month, so with only two zips it stops at its gate (exit 2, nothing published, by
design). The Airflow sample below (14, then 19 zips) reaches a published gold.

### 13.2 Run it in Airflow (laptop, real CMS downloads, about 1 GB)

Build the three images from the repo root (the pipeline and MLflow images need the commit they were built from, and `DIRTY` records whether the working tree had uncommitted changes), then create
`docker/airflow-local/.env` with fresh secrets and start the stack:

```bash
DIRTY=$(test -z "$(git status --porcelain)" && echo false || echo true)
docker build -f docker/pipeline.Dockerfile --build-arg PI_GIT_SHA=$(git rev-parse HEAD) --build-arg PI_GIT_DIRTY=$DIRTY -t precursor-pipeline:latest .
docker build -f docker/airflow.Dockerfile -t precursor-airflow:latest .
docker build -f docker/mlflow.Dockerfile --build-arg PI_GIT_SHA=$(git rev-parse HEAD) --build-arg PI_GIT_DIRTY=$DIRTY -t precursor-mlflow:latest .
cd docker/airflow-local
cat > .env <<EOF
AIRFLOW_DB_PASSWORD=$(openssl rand -hex 16)
PI_META_DB_PASSWORD=$(openssl rand -hex 16)
AIRFLOW_JWT_SECRET=$(openssl rand -hex 32)
AIRFLOW_FERNET_KEY=$(openssl rand -base64 32 | tr '+/' '-_')
MLFLOW_DB_PASSWORD=$(openssl rand -hex 32)
AIRFLOW_UID=$(id -u)
PI_PIPELINE_ENV=dev
PI_HOST_DATA_DIR=$HOME/pi-data
PI_TASK_MEM_LIMIT=
PI_AUTO_REMOVE=success
EOF
chmod 600 .env && mkdir -p "$HOME/pi-data"
docker compose up -d --wait --pull never
docker compose exec airflow-scheduler airflow dags unpause cms_nh_pipeline
```

- `PI_PIPELINE_ENV=dev` keeps all data in the `PI_HOST_DATA_DIR` folder; no cloud credentials are needed.
- Nothing starts a run on its own: `cms_nh_pipeline` runs on the `cms_nh_release` asset, which only the hourly `cms_nh_release_check` emits, and that DAG is created paused. Keep it paused on a laptop and trigger runs by hand.
- The UI is at http://localhost:8080, user `admin`; the password:
  `docker compose exec airflow-apiserver cat /opt/airflow/config/simple_auth_manager_passwords.json`.

Trigger the two sample runs (14 and then 19 zips):

```bash
A=""; for z in 2021-07-27 2021-10-27 2021-11-27 2022-01-27 2022-06-27 2023-01-02 2023-06-27 2023-09-02 2024-06-26 2024-09-26 2024-12-20 2025-02-26 2025-07-30 2025-09-24; do A="$A${A:+,}theme:$z:nursing-homes_$z.zip"; done
B="$A"; for z in 2025-11-20 2026-01-14 2026-02-25 2026-06-24 2026-07-29; do B="$B,theme:$z:nursing-homes_$z.zip"; done

# Run 1 (about 2 minutes): ends failed on purpose, see below
docker compose exec airflow-scheduler airflow dags trigger cms_nh_pipeline --run-id sample-1 \
  --conf "{\"mode\": \"backfill\", \"entry_ids\": \"$A\"}"
# Run 2, once run 1 has finished: fully green, gold is published
docker compose exec airflow-scheduler airflow dags trigger cms_nh_pipeline --run-id sample-2 \
  --conf "{\"mode\": \"monthly\", \"entry_ids\": \"$B\"}"
```

Run 1 fails at `build_gold` with exit 2, which is the pipeline working as designed: its last month is a stale CMS refresh,
so gold has no training month yet, nothing is published, the lock is released and the run is marked failed. Run 2 adds
months and every task is green, including `validate_gold`. Stop the stack with `docker compose down -v`.
More runs, checks and the GCP setup: [`docs/runbooks/airflow-local.md`](docs/runbooks/airflow-local.md); the GCP VM:
[`docs/runbooks/gcp-bootstrap.md`](docs/runbooks/gcp-bootstrap.md).

### 13.3 Reproducing it on another machine

1. `git clone` the repo, then `uv sync --all-extras` (or `pip install -r requirements.txt` in a fresh virtual environment).
2. `uv run pytest`: the offline tests pass, with no network or credentials.
3. `uv run dvc repro`: the test pipeline rebuilds with the hashes recorded in `dvc.lock` (byte-identical on macOS and Linux).
4. Optional, with a Google account that can read the DVC bucket: `gcloud auth application-default login`, then `uv run dvc pull`.
5. Airflow: section 13.2.

Real runs download from the public CMS archive and need no credentials; cloud credentials are needed only for the two GCS
buckets. The tests and the test pipeline need nothing but the install.

**Memory:** a full gold build peaks at about 4 to 5 GB; bronze at about 2.2 GB. On an 8 GB laptop, start with at least
2.5 GB free.

**Windows:** use Git Bash with POSIX commands, run tests with `uv run pytest -p no:cacheprovider --basetemp=C:/pt`
(the default temp path exceeds the 260-character limit), and run the CLI without `--run-id` (`:` is illegal in
Windows file names).

### 13.4 Run the ML pipeline

```bash
uv run dvc repro --force --single-item toy_ml
uv run dvc repro --force --single-item toy_evidence
```

The first command runs the whole ML chain offline on a synthetic gold, with no credentials. The second then builds the agents' evidence from its published month (E2).

On the real gold step by step (`precursor-pipeline ml prepare | train | evaluate | gate ...`), and in Airflow
(DAG `cms_nh_ml`: `retrain`, `promote` after Checkpoint ML-A, rollback, `retune`):
[`docs/ML_PIPELINE.md`](docs/ML_PIPELINE.md) section 13 and [`docs/runbooks/airflow-local.md`](docs/runbooks/airflow-local.md).

---

## 14. Tests and CI

```bash
uv run ruff check src tests && uv run mypy src
uv run pytest
uv run pytest -n auto --dist loadfile
uv run pytest tests/leakage
```

- **The commands:** `uv run pytest` runs about 3,200 offline tests (3,219 on 2026-12-16), with no network or
  credentials; live CMS tests are skipped. `-n auto --dist loadfile` runs the same on all cores (CI runs 4 workers).
  `tests/leakage` is the leakage suite (124 tests).
- **CI (GitHub Actions, `ci.yml`)**, on every pull request, running only the jobs a change needs:
  - **lint + tests:** ruff, the offline suite on 4 workers and `dvc repro` of the test pipelines, on Python 3.12. The
    `toy_ml` stage trains, validates, bias-checks, gates, registers (a SQLite MLflow store), scores and publishes on a
    synthetic gold; a held gate fails it.
  - **images + DAG tests:** builds the images and runs `tests/dags` inside the official Airflow 3 image (the chain,
    the only leaf, asset outlets and the commands each task runs).
  - **frontend:** lint, typecheck, tests and the production build.
  - **VM scripts** and **prompt version** (a changed prompt must raise its version, backed by a passing golden-set run).
  - **`ci-ok`** sums them up and is required to merge.
- **Other workflows:** `cd.yml` builds and pushes the images on merges, `terraform.yml` plans on pull requests and
  applies only in CI, `deploy-api.yml` and `deploy.yml` deploy by hand with a pinned commit (section 11), and
  `llm-eval.yml` runs an agent's golden set against the live model (section 9).
---

## 15. Data versioning with DVC

[DVC](https://dvc.org) versions data the way Git versions code: Git tracks small pointer files (`dvc.yaml`, `dvc.lock`, `metrics/`), and the data itself lives in a DVC cache plus a remote, `gs://precursor-intel-mlops-dvc`, a bucket of its own so nobody needs write access to the production data bucket to share DVC data (created in `infra/terraform/envs/prod`).

What DVC tracks here is the **test pipeline**: a small silver world (`tests/gold/make_toy_silver.py`) is turned into gold by the real `precursor-pipeline gold` node, then summarised into `metrics/toy_gold.json` (`scripts/dvc_gold_summary.py`). The stage's outputs include the merged gold
file `data/toy/gold/facility_month_dataset.parquet`, and `uv.lock` is one of its inputs (parquet files record the writer's library version). It needs no network or credentials, so anyone can rebuild it. (The stage, folder and file names still say `toy`: `toy_gold`, `data/toy/`, `metrics/toy_gold.json`.) A second stage, `toy_ml`, runs the whole ML chain on a synthetic ML gold (`tests/ml/make_ml_gold.py`) into `data/toy_ml/` and summarises each step in `metrics/toy_ml.json` (`scripts/dvc_toy_ml.py`; only the facts that are the same on every machine, so it does not move between a laptop and CI).

```bash
uv sync --all-extras
uv run dvc repro
uv run dvc status
uv run dvc dag
uv run dvc metrics show
```

- `uv sync --all-extras` includes `dvc[gs]`.
- `dvc repro` runs only the stages whose code, configs or inputs changed.
- `dvc status` prints "Data and pipelines are up to date" when nothing is stale.
- `dvc dag` shows `toy_gold -> toy_summary` and `toy_ml -> toy_evidence`.
- `dvc metrics show` prints row and file counts per gold table.

Share or restore data (needs write or read access to the DVC bucket: `gcloud auth application-default login`):

```bash
uv run dvc push
uv run dvc pull
git checkout <rev> -- dvc.lock && uv run dvc checkout
uv run dvc metrics diff <rev>
```

- `dvc push` uploads the cached outputs to the remote.
- `dvc pull` downloads the outputs that `dvc.lock` points to.
- `git checkout <rev> -- dvc.lock && uv run dvc checkout` restores the data of an older commit.
- `dvc metrics diff <rev>` compares the counts with that commit.

The outputs are byte-stable, so a rebuild on any machine gives the same hashes in `dvc.lock`; CI rebuilds the test pipeline on every PR and warns if `dvc.lock` or `metrics/` changed. If you change anything listed under `deps:` in `dvc.yaml`, run `uv run dvc repro` and commit the new `dvc.lock`, `metrics/toy_gold.json` and `metrics/toy_ml.json` in the same PR, then run `uv run dvc push` (it needs write access to the DVC bucket) so teammates' `dvc pull` finds the new data. CI only runs `dvc repro`, so a missing push is not caught there. `dvc.lock` is deterministic, so if it conflicts on a merge, take either side, run `uv run dvc repro`, and commit the result. On Windows, run `dvc repro` in a checkout with LF line endings (`git -c core.autocrlf=false worktree add …`): DVC hashes raw bytes, and CRLF files give hashes CI does not reproduce.

DVC sits next to, not in place of, the production data versioning: real data is immutable in the bucket (object versioning, never-overwrite landing) and gold is promoted behind `gold/_current.json`, which records each file's sha256 (`docs/GOLD_DATASET_CONTRACT.md` §6). The `dvc.yaml` stages are the test pipeline only and declare nothing outside `data/`; the published real gold is versioned separately, as one DVC snapshot per release (section 15.1).

### 15.1 Keeping versions of gold

Because gold is rebuilt in full each run, every release produces a complete new table, and the history has to be kept on
purpose. One DVC snapshot per release does it:
- **What is snapshotted:** the published merged file `gold/facility_month_dataset.parquet` with its `dataset_manifest.json` and
  `_current.json`, copied by `precursor-pipeline snapshot-gold` (the merged file sha256-checked; it refuses an unverified gold
  unless `--allow-unverified`, and one built from a dirty tree unless `--allow-dirty`). `dvc add snapshots/gold_real` makes the
  pointer `snapshots/gold_real.dvc`, which Git tracks; the data goes to the DVC bucket. There is no `dvc.yaml` stage on the real
  data: it would go stale with every code PR.
- **The snapshots so far:** `gold-V2026-11-7118a24e`, the production gold built from the full CMS archive and verified
  (790,081 rows; the current pointer, PR #204), and the earlier `gold-V2026-09-9be058f9-unverified`, built from the
  23-zip sample archive (gold run `dp-gcp-test-4`), which is test data only.
- **Restore a version:** `git checkout <tag> -- snapshots/gold_real.dvc && uv run dvc pull snapshots/gold_real.dvc`. DVC stores files by
  content, so unchanged parts are not copied again.
- **Tags:** the PR's squash-merge commit on `dev` (not the tip of `dev`) is tagged with the month and the content hash, `gold-V<V>-<first 8 characters of
  dataset_version>`. The month alone is not a unique version: a rerun for the same V can change rows (a reload, a config
  change, CMS revising history); `dataset_version` in the manifest is the content hash.
- **No month-named copies** such as `facility_month_dataset_2026-09.csv`: they duplicate data, say nothing about the code and
  configs that produced them, and collide when the same month is rebuilt. The latest gold is already one file behind `_current.json`.
- **Parquet stays the stored format.** CSV drops column types and would be several hundred MB; a CSV export for spreadsheet users
  can be added as an extra.
- **A person does it, per release, after a green run.** Airflow never calls DVC or commits to Git. Steps, the checks and the
  restore commands: [`docs/runbooks/gold-snapshot.md`](docs/runbooks/gold-snapshot.md).

---

## 16. Repository layout

```
Precursor-Intelligence/
├── .github/                    # CI/CD workflows, PR and issue templates, CODEOWNERS
├── configs/                    # environment config, dataset registry, schema contracts, prompts
├── src/
│   └── precursorintelligence/  # shared Python package
├── backend/                    # FastAPI service
├── frontend/                   # React app (Vite, TypeScript)
├── dags/                       # Airflow DAGs
├── docker/                     # Dockerfiles and local Airflow compose
├── infra/                      # Terraform for GCP (infra/terraform) and the VM's files (infra/vm)
├── evals/                      # the agents' golden sets
├── scripts/                    # small helper scripts (e.g. the DVC metrics summary)
├── tests/                      # automated tests
├── logs/                       # process logs of local runs (git-ignored)
├── notebooks/                  # exploration only
├── data/                       # local data cache (git-ignored)
├── docs/                       # ADRs, data notes, runbooks
├── snapshots/                  # DVC pointers of the published gold (data in the DVC bucket)
├── dvc.yaml  dvc.lock  metrics/   # DVC pipeline (test), its lock file and metrics
└── pyproject.toml  uv.lock  requirements.txt
```

| Folder | What goes here |
|---|---|
| `.github/` | CI/CD workflows, pull request and issue templates, CODEOWNERS |
| `configs/` | base / dev / prod config, dataset registry, versioned schema contracts, LLM prompts |
| `src/precursorintelligence/` | Shared Python package: `common`, `ingestion`, `harmonize` (bronze, silver), `gold`, `validation`, `bias`, `alerts`, `features`, `training`, `evaluation`, `serving`, `monitoring`, `agents` |
| `backend/` | FastAPI service, using the agents in `src/precursorintelligence/agents`; deployed to Cloud Run |
| `frontend/` | The React app underwriters use (`frontend/README.md`); FastAPI serves its build on Cloud Run (`docs/adr/0001-ui-hosting-and-auth.md`) |
| `dags/` | Thin Airflow DAGs that only trigger jobs (no business logic) |
| `docker/` | One Dockerfile per image, plus the local Airflow compose file |
| `infra/` | `terraform/`: GCP infrastructure, `envs/{dev,prod}` and reusable modules; `vm/`: the VM's compose file and scripts |
| `evals/` | One golden set per agent, run by `llm-eval.yml` (`evals/README.md`) |
| `scripts/` | Small helper scripts, e.g. `dvc_gold_summary.py`; the pipeline's commands are the two CLIs in `src/` |
| `tests/` | Mirrors `src/`, plus `backend/`, `frontend/`, `contracts/` and `dags/`; tiny fixtures only |
| `logs/` | JSON process logs of local runs (`<run id>.jsonl`); the folder is kept with a `.gitkeep`, its contents are git-ignored |
| `notebooks/` | Exploration only; strip outputs before committing |
| `data/` | Git-ignored local cache that mirrors the GCS layout |
| `docs/` | Architecture decision records, data notes, runbooks |
| `snapshots/` | `gold_real.dvc`, the DVC pointer of the published gold (`docs/runbooks/gold-snapshot.md`); the data is git-ignored |

Each top-level folder has its own README describing what belongs there.

The course's example structure maps onto this repository as follows:

| Course example | Here |
|---|---|
| `dags/` | `dags/` |
| `data/` | `data/` (git-ignored local cache that mirrors the GCS layout) |
| `scripts/` | `scripts/`, and the two CLIs in `src/precursorintelligence/` |
| `tests/` | `tests/` |
| `logs/` | `logs/` |
| `dvc.yaml` | `dvc.yaml`, `dvc.lock`, `.dvc/`, `metrics/` |
| `README.md` | this file |

---

## 17. Documentation map

| Document | What it covers |
|---|---|
| [`docs/DATA_PIPELINE_SPEC.md`](docs/DATA_PIPELINE_SPEC.md) | The data pipeline specification: every step, table, rule and decision |
| [`docs/AIRFLOW_PIPELINE.md`](docs/AIRFLOW_PIPELINE.md) | The DAG, run lock, exit codes, metadata database, logs, environments |
| [`docs/STEP1_DATA_INGESTION_PIPELINE.md`](docs/STEP1_DATA_INGESTION_PIPELINE.md) | Ingestion in detail |
| [`docs/BRONZE_CONTRACT.md`](docs/BRONZE_CONTRACT.md), [`docs/SILVER_CONTRACT.md`](docs/SILVER_CONTRACT.md) | Layer contracts |
| [`docs/GOLD_DATASET_CONTRACT.md`](docs/GOLD_DATASET_CONTRACT.md) | Gold: the training dataset's grain, columns, labels, `_current.json` and the manifest |
| [`docs/VALIDATION.md`](docs/VALIDATION.md) | Schema and drift validation |
| [`docs/bias/README.md`](docs/bias/README.md), [`docs/bias/findings.md`](docs/bias/findings.md) | Bias slicing: method, outputs, real-run findings |
| [`docs/runbooks/airflow-local.md`](docs/runbooks/airflow-local.md) §3.1 | Failure and anomaly alerts |
| [`docs/ML_PIPELINE.md`](docs/ML_PIPELINE.md) | The ML pipeline as built: course requirements, results, evidence and how to run it |
| [`docs/ML_PIPELINE_SPEC.md`](docs/ML_PIPELINE_SPEC.md) | The ML pipeline specification: every step, gate and decision |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | Deploying and replicating the whole system on GCP: setup, CI/CD, checks, rollback |
| [`docs/AGENTS_PLAN.md`](docs/AGENTS_PLAN.md) | The four agents: design, tools, validators, evaluation |
| [`docs/adr/`](docs/adr/) | Architecture decision records (e.g. UI hosting and sign-in) |
| [`frontend/README.md`](frontend/README.md) | The React app: stack, commands, layout |
| [`docs/runbooks/`](docs/runbooks/) | Local Airflow, GCP bootstrap, the VM (`vm.md`: deploys, the monthly release, ML runs), the agents (`agents.md`), Vertex AI (`vertex-l4.md`), gold snapshots |

---

## 18. Known limitations

**The model and its scores**
- **Batch, one month at a time.** Scores are computed once a month; the app serves the newest month only, with no
  score history over time and no real-time scoring.
- **Labels take 20 months to mature** (a 12-month horizon plus an 8-month CMS posting buffer), so only two test
  months exist so far (2025-02 and 2025-03), and each new CMS release adds one.
- **Calibration at the top:** the top three tenths over-predict by 5 to 7 points; intervals exist for the model as a
  whole, not for each home's score.
- **It predicts regulatory risk, not losses:** serious health citations, not penalties, claims or losses.
- **Bias decisions (status in #27):** D1, D3, D4 and D5 as option A (SFF and star band are risk tiers, no sample
  weights by default), D2 as A (state is real regulatory risk) without the within-state percentile. Future work: the
  D1b slices (`provider_type`, `changed_ownership_12m`), a within-state percentile and per-state calibration shrinkage.

**The pipelines and operations**
- **Gold is validated after promotion:** `validate_gold` holds back the `cms_nh_gold` asset, but a bad gold is
  already in `gold/`; validating `gold/_staging/` first is the top follow-up (`docs/VALIDATION.md`). Unverified gold
  is refused by the ML pipeline (`allow_unverified: false`).
- **Gold memory:** a full-archive gold build needs about 12 to 14 GiB, so the VM is an e2-highmem-4 (32 GB, 20 GB
  task limit); the streaming fix in `docs/AIRFLOW_PIPELINE.md` §9.1 would bring it back to a smaller machine.
- **The VM is started by a person** on CMS release day and stops itself when idle; MLflow and Airflow are reachable
  only through an IAP tunnel.
- **Deploys are by hand,** with a pinned commit (section 11); merging doesn't deploy.

**The agents and the app**
- **Fixed questions:** only the regulations agent takes free text; the facility agent has three question types. The
  facility agent's call to the regulations agent is built but switched off in production.
- **A first brief can take 40 to 60 seconds** when it isn't pre-built or cached; briefs can't be exported yet.
- **Not yet a multi-customer product:** no organisations, roles, per-customer usage limits or billing; one shared
  daily limit on agent runs.
---

## 19. Contributing

Branching and the rules before making a pull request to `dev`: [`CONTRIBUTING.md`](CONTRIBUTING.md).
