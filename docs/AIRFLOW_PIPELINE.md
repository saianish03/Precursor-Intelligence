# The data pipeline in Airflow

- **What this covers:** how the CMS data pipeline runs as one Airflow DAG, what each task does, how the run lock and the exit codes work, what the metadata database holds (its schema), and where logs and run artifacts go.
- **How to run it** on a laptop or on GCP: [`runbooks/airflow-local.md`](runbooks/airflow-local.md).
- **Rules behind it:** `DATA_PIPELINE_SPEC.md` §15 (one DAG, five nodes) and §0.6–0.7 (storage and metadata).
- **Status (2026-10-27):** ingestion → bronze → silver → gold implemented and run end to end on real CMS data, from download to a published gold dataset (runbook §8.2). `check_release` runs in its own hourly DAG, `cms_nh_release_check` (created paused; 2026-11-07). The ML pipeline is its own DAG, `cms_nh_ml`, started by `cms_nh_gold` (created paused; 2026-11-15; ML spec §15, runbook §3). Both DAGs end with `mirror_metadata`, the metadata store's copy in BigQuery (§5; 2026-11-24).

---

## 1. The big picture

```
                ┌─ docker compose (docker/airflow-local/) ─────────────────────────────────┐
you / hourly -> │ airflow-apiserver       UI + REST API on 127.0.0.1:8080                  │
                │ airflow-scheduler       decides what runs; LocalExecutor runs the tasks  │
                │ airflow-dag-processor   parses dags/                                     │
                │ airflow-triggerer                                                        │
                │ postgres:16             airflow         Airflow's own state              │
                │                         precursor_meta  pipeline metadata (§5)           │
                │                         mlflow          MLflow's runs and registry       │
                │ mlflow                  tracking + model registry, tasks network only;   │
                │                         UI on 127.0.0.1:5001 (ML spec §16.1)             │
                │ docker-proxy            the only way to the Docker API (scheduler only)  │
                └─────────────────────────────────────┬────────────────────────────────────┘
                                                      │  the scheduler asks docker-proxy to start one container per task
                                                      v
                ┌─ precursor-pipeline container (one per task) ──────────────────────────────────────┐
                │ runs one command:  precursor-ingest ...  or  precursor-pipeline bronze|silver|gold │
                │                    or  precursor-pipeline mirror-metadata                          │
                │                    or  precursor-pipeline ml <step>  (cms_nh_ml)                   │
                │ files      laptop: a host folder mounted at /app/data                              │
                │            GCP:    gs://precursor-intel-mlops-data                                 │
                │ metadata   Postgres precursor_meta (PI_DATABASE_URL)                               │
                │ network    pi-airflow-tasks: Postgres, MLflow + internet egress only               │
                └────────────────────────────────────────────────────────────────────────────────────┘
```

**Design rules:**
- **DAGs are thin.** Every task runs exactly **one CLI command** in its own container from the `precursor-pipeline` image; no pipeline logic lives in `dags/`.
  - The same commands run by hand, in tests and in Airflow.
  - Airflow only orders them, retries them, and records their state.
- **One image for all data tasks.** `docker/pipeline.Dockerfile`: the repo package plus `configs/`.
  - The Airflow services run a second image, `docker/airflow.Dockerfile`: Airflow 3.1.8 + the Docker provider 4.6.1, plus the DAGs, the `precursorintelligence` package they import (only `alerts` is used) and the compose bundle (`/opt/precursor/compose/`). One image is one release: the VM runs exactly the DAGs CI tested.
- **Laptop = GCP.** The compose file, images and DAG are identical; only the env file differs (`docker/airflow-local/.env` on a laptop, §6), plus `docker-compose.vm.yaml` on the VM. On a laptop, `docker-compose.override.yaml` also mounts the working tree over the baked DAGs, so edits need no rebuild; the VM never loads it.
- **Networks are fenced off.** Three Docker networks, each verified:
  - `pi-airflow`: the Airflow services and Postgres;
  - `pi-airflow_docker-api` (internal): only the scheduler and `docker-proxy`;
  - `pi-airflow-tasks`: the task containers and the MLflow server. Tasks reach **only** Postgres, MLflow (no login; ML spec §16.1) and internet egress (for CMS). Task containers open untrusted zips, so they cannot reach the Airflow API, the scheduler or the Docker API. In Postgres they may use only `precursor_meta` as `pi_meta`, and `mlflow` as `mlflow` (the server's database): from this network (fixed subnet `172.16.77.0/24`), Postgres's access rules refuse every other login, the `airflow` superuser included (`init-db.sh`; CI checks both refusals). That holds on the VM. On Docker Desktop a container can also reach the laptop's `127.0.0.1` ports through `host.docker.internal`, including the published Postgres port, so on a laptop the rule can be bypassed (verified; laptop passwords are local).
- **Secrets are required.** The stack refuses to start without its passwords, JWT secret and Fernet key (from `.env`).

## 2. The DAG `cms_nh_pipeline`

`dags/cms_nh_pipeline.py`. One DAG for the whole data pipeline; each node is a TaskGroup.

```
[cms_nh_release_check] hourly, its own DAG (spec §2.0): READY / RESUME / CHANGED emit cms_nh_release
       |
       v
┌─ ingestion ──────────────────────────────────────────────────┐
│ acquire_lock                                                 │
│   -> discover_download                                       │
│   -> pending_entries -> mapped_commands                      │
│   -> extract_inventory [x N, one per pending zip]            │
│   -> resolve_report                  => asset cms_nh_landing │
└──────────────────────────────────────────────────────────────┘
       |  continue_after_ingestion   (skips the rest if stop_after=ingestion)
       v
┌─ bronze ─────────────────────────────────────────────────────┐
│ load_bronze                          => asset cms_nh_bronze  │
└──────────────────────────────────────────────────────────────┘
       |  continue_after_bronze      (skips the rest if stop_after=bronze)
       v
┌─ silver ─────────────────────────────────────────────────────┐
│ build_silver                         => asset cms_nh_silver  │
│ alert_new_headers (email: new CMS columns dropped, §3.2)     │
│ validate_silver   (schema + drift; exit 2 stops before gold) │
└──────────────────────────────────────────────────────────────┘
       |  continue_after_silver      (skips gold if stop_after=silver)
       v
┌─ gold ───────────────────────────────────────────────────────┐
│ build_gold                                                   │
│ validate_gold                        => asset cms_nh_gold    │
│   (emitted only when gold was published and validated)       │
└──────────────────────────────────────────────────────────────┘
       |
       v
mirror_metadata   teardown of acquire_lock too: the metadata store's copy in BigQuery (§5)
       |
       v
release_lock      teardown of acquire_lock: runs whenever the lock was taken (§3)
```

| Task | Command (every one gets `--env <dev\|prod> --run-id {{ run_id }}` appended) | What it does |
|---|---|---|
| `ingestion.acquire_lock` | `precursor-ingest lock acquire` | Takes the `data_pipeline` lock for this run (§3) |
| `ingestion.discover_download` | `precursor-ingest step1 --steps discover,download [--entry-ids …]` | Reads the CMS archive catalog; downloads new or changed zips (HEAD skips unchanged ones); quarantine → validate → landing |
| `ingestion.pending_entries` | `precursor-ingest entries --pending` | Prints the zips still to extract, as a JSON list (the task's XCom) |
| `ingestion.mapped_commands` | (Python, in Airflow) | Turns that list into one command per zip; validates the ids |
| `ingestion.extract_inventory` | `precursor-ingest step1 --steps extract,inventory --entry-ids <id>` | **Mapped, one task per pending zip** (≤ 3 at a time). Extracts the 7 tables and records every member. 0 tasks on a quiet day |
| `ingestion.resolve_report` | `precursor-ingest step1 --steps resolve,report` | Picks one file per (table, month), lists gaps and anomalies, writes the Checkpoint 1 report and the run manifest. `none_failed`, so it also runs when nothing was pending |
| `bronze.load_bronze` | `precursor-pipeline bronze` | Lossless all-text Parquet per selected file; reconciles against the inventory; content hash, `stale_refresh`, `revised_after_publication` |
| `silver.build_silver` | `precursor-pipeline silver --calibrate\|--no-calibrate` | Typed per-vintage tables, ledgers, universe, QM inventory; Checkpoint 2 report (with calibration also Checkpoints 3–4) |
| `silver.alert_new_headers` | (Python, no container) | Emails the partitions that `build_silver` built without new CMS columns, from its last output line (additive schema drift, spec §3.2). Sends nothing when there are none. Sending never raises, so data can't fail it |
| `gold.build_gold` | `precursor-pipeline gold --checks enforce\|report` | Spine, labels and splits, 5 feature families and `facility_month_dataset`, built in `gold/_staging/run=<id>/`, checked (the spec §11 verification gate, `configs/gold_checks.yaml`; report in `reports/step10/run=<id>/`), then promoted to `gold/` with `_current.json` and `dataset_manifest.json`. A failed check or the training gate (`configs/splits.yaml: required_labels`) exits 2: nothing is published and the run fails without a retry |
| `silver.validate_silver` | `precursor-pipeline validate --layer silver` (`--all-months` in a backfill) | Pandera schema checks, per-month statistics and drift against the previous month (`docs/VALIDATION.md`). A schema violation is exit 2: no retry, gold does not run |
| `gold.validate_gold` | `precursor-pipeline validate --layer gold` | The same checks on every gold month, plus the label rules. Emits `cms_nh_gold`; it runs after the publish, so a failure holds back the asset but cannot unpublish |
| `continue_after_*` | (Python) | `stop_after` short-circuit: skip the next node |
| `mirror_metadata` | `precursor-pipeline mirror-metadata` | Replaces each `precursor_meta` table but `run_lock` in BigQuery `precursorintelligence_meta` (§5); a teardown of `acquire_lock` before `release_lock`, so a failed run is mirrored; does nothing without a `bigquery` block (only the VM has one) |
| `release_lock` | `precursor-ingest lock release` | Releases the lock (§3) |

**Params** (set when you trigger a run):

| Param | Default | Meaning |
|---|---|---|
| `mode` | `monthly` | `backfill` also runs silver's calibration (lag and QM proposals) |
| `calibrate` | `false` | calibration in a monthly run |
| `stop_after` | `null` | `ingestion`, `bronze` or `silver`: run up to that node (the first backfill, checked node by node) |
| `entry_ids` | `""` | development only: ingest just these catalog entries (comma-separated). Empty = every in-scope zip |
| `gold_checks` | `enforce` | `report`: a gold that fails a verification check (spec §11) is still published, as `verified: false`, which the ML DAG refuses unless its run sets `allow_unverified` (`docs/runbooks/vm.md` §10) |

**Schedule:** the asset `cms_nh_release`, plus manual runs; `max_active_runs=1`, `catchup=False`. A separate DAG, `cms_nh_release_check` (hourly, created paused; spec §2.0, §14 #24), runs `precursor-pipeline check-release` and emits the asset on READY, RESUME or CHANGED, with the decision in the event's `extra`. A proceed that would only repeat the last one (same deployed commit, less than 24 h, its pipeline run started, and CMS shows nothing new) is BLOCKED, so a failure that repeats does not run every hour. It stays paused during development, so runs are manual; unpause it when production starts (runbook §5), once gold is published, and pause it during a backfill or node-by-node run (a RESUME runs the default monthly mode). Unpause it **after** `cms_nh_pipeline`: Airflow does not queue an asset event for a paused DAG (verified on the local stack), so a READY emitted while the pipeline is paused starts nothing (the next check emits it again, since no run started).

**Idempotency:** every task can be re-run with the same run id.
- Unchanged zips, files and partitions are skipped.
- A re-run with nothing new is a no-op: all bronze and silver files stay byte-identical (verified).

## 3. Run id and run lock

- **One run id for the whole DAG run:** every task gets `--run-id {{ run_id }}`. It is written on every metadata row, log file, report folder and manifest of that run, so one id finds everything.
- **One run at a time:** the `data_pipeline` lock is one row in `precursor_meta.run_lock`.
  - `acquire_lock` takes it; every other task only *checks* that its run holds it (exit 3 if not).
  - `release_lock` frees it. It is an Airflow **teardown** of `acquire_lock`.
    - It runs whenever the lock was taken: after success, a failure or a `stop_after` skip.
    - It does not run if `acquire_lock` failed (another run holds the lock).
    - A teardown does not decide the run's state, so a failed run shows **failed**.
    - It retries twice: release is owner-checked and idempotent.
  - A lock left by a killed run (for example, the VM stopped mid-run) is taken over after 12 h (`run_lock.stale_after_hours`).
  - Manual CLI runs without `--run-id` take and release the lock themselves.

**Why a teardown, not `trigger_rule="all_done"`** (measured on the local stack):
- **The rule:** Airflow sets a DAG run's state from its **leaf tasks**, the tasks with nothing downstream. The run is `failed` if a leaf failed or is `upstream_failed`, and `success` if every leaf succeeded or was skipped.
- **With `release_lock` as a plain `all_done` task** at the end, it is the only leaf. It succeeds in every case (releasing the lock works even after silver failed), so **every run shows `success`**.
  - Run E: `discover_download` failed with exit 3 and all downstream tasks were `upstream_failed`, yet the run showed `success`.
  - Run B (silver exit 2) did the same.
  - No alert would ever fire.
- **As a teardown** (`release.as_teardown(setups=acquire)`), Airflow leaves it out of the leaves. The leaf becomes the last node's task (`build_silver` then, `validate_gold` now; `tests/dags` checks it is the only leaf), so a failure anywhere upstream makes the run `failed`, while the release still runs (`ALL_DONE_SETUP_SUCCESS`). Runs E2 and E4: `failed`, lock released.
- **Not with `on_failure_fail_dagrun=True`** either. That flag (meant to fail the run when the teardown fails) makes Airflow count the teardown as a leaf again, so its success hid the failure once more (run E3).
- **What covers a release that fails:** 2 retries, and the next run's `acquire_lock` failing loudly (or taking over the lock after 12 h).

## 4. Exit codes and retries

Every CLI command uses the same codes. `dags/utils/pipeline_operator.py` (`PipelineDockerOperator`) maps them onto Airflow:

| Exit | Meaning | Airflow |
|---|---|---|
| 0 | ok, or nothing new | success |
| 1 | error (network, storage, bug) | retried, 2 × 5 min |
| 2 | data or validation failure (quarantined zip, missing or renamed header, reconciliation) | **failed at once, no retry**; the data or config must be fixed first |
| 3 | config or wiring (bad env, a stale task list, the lock not held) | **failed at once, no retry** |
| 137 | killed (SIGKILL), usually out of memory (`PI_TASK_MEM_LIMIT`) | **failed at once, no retry**: a retry rarely helps |

A task that fails makes the downstream tasks `upstream_failed`. The lock is still released, and the run shows `failed`. A failed container's exit code is kept as the XCom `pipeline_exit_code`, so the failure alert can name it (`dags/utils/alerts.py`, `src/precursorintelligence/alerts.py`; runbook `airflow-local.md` §3.1).

## 5. The metadata database `precursor_meta`

**What it is:** Postgres, one database next to Airflow's own `airflow` database on the same server.
- Created by `docker/airflow-local/init-db.sh` with its own login `pi_meta`.
- The tables are created by the pipeline itself (`MetadataStore.ensure_schema`, from `src/precursorintelligence/common/io/schemas.py`).
- Values are portable SQL types; dates and timestamps are ISO-8601 strings.
- **A read-only copy in BigQuery,** `precursor-intel-mlops.precursorintelligence_meta` (spec §0.6): every table but
  `run_lock`, replaced by `mirror_metadata` at the end of each `cms_nh_pipeline` and `cms_nh_ml` run, on the VM only.
  For SQL from a laptop without the VM; Postgres stays the only store anything writes to (`runbooks/vm.md` §12).

**How the tables connect:**

```
catalog                       one row per CMS catalog entry               (entry_id)
 ├─< download_log             one row per download decision               (entry_id, run_id)
 ├─< extracted_files          one row per extracted file                  (entry_id, member_path)
 └─< inventory                one row per zip member                      (entry_id, member_path)
      │                       status = 'selected': one file per (table_name, vintage_month)
      ├─< bronze_files        one row per bronze load or failure          (table_name, vintage_month, zip_sha256)
      │    └── vintage_flags  stale_refresh, revised_after_publication    (vintage_month, flag, table_name)
      └─< silver_partitions   one row per silver build or failure         (source_table, vintage_month, zip_sha256)

standalone:  anomalies (run_id, entry_id)    run_log (run_id, task)
             run_lock (lock_name)            source_datasets (dataset_id)
             vintage_registry (id)           ml_runs (id)

─<  one-to-many
```

**Tables.** Columns in order (generated from `schemas.py`):

| Table | Key | Written by | Holds | Columns |
|---|---|---|---|---|
| `catalog` | `entry_id` | ingestion: discover | every zip CMS advertises (`theme:<date>:<zip>`, `current:…`) | name, nid, type, theme, zip_date, zip_name, url, size_bytes, source_endpoint, first_seen_at, last_seen_at, active |
| `source_datasets` | `dataset_id` | ingestion: discover | metastore release dates of the 7 datasets | table_name, title, modified, released, next_update, current_download_url, fetched_at |
| `download_log` | `id` (append-only) | ingestion: download | every download decision: `downloaded`, `skipped`, `unchanged`, `republished`, `adopted`, `rejected`, `quarantined`, `failed` | run_id, entry_id, zip_name, zip_date, type, url, catalog_size, expected_size, actual_size, sha256, http_last_modified, http_content_type, object_key, object_uri, status, detail, logged_at |
| `extracted_files` | `entry_id, member_path` | ingestion: extract | each in-scope file taken out of a zip | zip_sha256, table_name, object_key, size_bytes, crc32, run_id, extracted_at |
| `inventory` | `entry_id, member_path` | ingestion: inventory, resolve | every zip member: table, Processing Date, vintage, row count, header hash; `status` = `pending` (not yet resolved), `selected`, `duplicate_vintage`, `out_of_scope`, `other`, `junk`, `unresolved` | zip_name, zip_date, zip_type, zip_sha256, layout, file_name, table_name, extracted_key, processing_date, vintage_month, vintage_source, row_count, n_columns, header_hash, header_json, file_size_bytes, compressed_size_bytes, crc32, in_manifest, status, status_detail, run_id, inventoried_at |
| `anomalies` | `id` | ingestion: resolve | per run: duplicates, gaps, partial zips, size outliers, … | run_id, entry_id, kind, severity, detail, created_at |
| `bronze_files` | `id` (append-only) | bronze | one row per file loaded (`loaded`, `reloaded`) or `failed`; skipped files get none | run_id, table_name, vintage_month, entry_id, member_path, zip_sha256, header_hash, status, row_count, blank_rows, encoding, content_hash, content_unchanged, object_uri, detail, loaded_at |
| `vintage_flags` | `vintage_month, flag, table_name` | bronze | current value of `stale_refresh` (release level, `table_name=''`) and `revised_after_publication` | value, detail, run_id, updated_at |
| `silver_partitions` | `id` (append-only) | silver | one row per silver table and vintage `built` or `failed`; the skip key is content_hash + zip_sha256 + config_hash | run_id, table_name, source_table, vintage_month, status, content_hash, zip_sha256, config_hash, row_count, stats, object_uri, detail, built_at |
| `run_log` | `id` (append-only) | every node (`task_scope`) | one row per step of a run: start, end, duration, status, details (JSON) | run_id, task, entry_id, status, started_at, finished_at, duration_s, detail |
| `run_lock` | `lock_name` | lock commands | the `data_pipeline` lock (0 or 1 row) | run_id, holder, acquired_at |
| `vintage_registry` | `id` (append-only) | `check-release --run-id` (the DAG task; a check by hand, without `--run-id`, records nothing) | one row per release check: the decision, why, and what it saw (spec §2.0) | run_id, checked_at, decision, target, proceed, alerted, git_sha, latest_ingested, latest_published, reason, modified_json, backlog_json |
| `ml_runs` | `id` (append-only) | the ML pipeline's `cms_nh_ml` tasks (docs/ML_PIPELINE_SPEC.md §15.2) | one row per ML run and per promotion action, plus `monitor`'s row (its flags and `retune_requested`); `decide` and `ml prepare` read it | ml_run_id, at, mode, decision, action, reason, actor, gold_run_id, v, v_labels, dataset_version, gold_config_sha, gold_verified, recipe_hash, champion_version_before, champion_version_after, candidate_version, gate_outcome, gate_results_json, scores_published, flags_json, retune_requested |

**Useful queries:**
```sql
-- the file each (table, month) uses
select table_name, vintage_month, zip_name, row_count from inventory where status = 'selected' order by 1, 2;
-- what a run did, per node
select 'download' as node, status, count(*) from download_log where run_id = :run group by 2
union all select 'bronze', status, count(*) from bronze_files where run_id = :run group by 2
union all select 'silver', status, count(*) from silver_partitions where run_id = :run group by 2;
-- release flags
select * from vintage_flags where value order by vintage_month;
-- the last day of release checks
select checked_at, decision, target, reason from vintage_registry order by id desc limit 24;
-- slowest steps of a run
select task, entry_id, duration_s from run_log where run_id = :run order by duration_s::float desc limit 10;
```

**Known gaps** (spec §0.6, not built yet):
- append-only writes with "latest" views (D5): `catalog`, `inventory`, `extracted_files` are still upserted.

Also: `run_log` marks a step failed when it raises, or when it reports `n_failures` > 0 in its details (download, bronze, silver, gold; fixed for issue #10 in PR #12). Changing a column or type needs a migration: `create_all` never alters an existing table.

**Airflow's own database `airflow`** is managed by Airflow (`airflow db migrate`). It holds DAG runs, task instances (state, tries, timings), XComs and the serialized DAGs. The pipeline never writes to it.

## 6. Logs and run artifacts

| What | Where (under the bucket root) | Written by |
|---|---|---|
| Per-task JSON log (one file per container) | `reports/<node>/run=<run_id>/logs/` (`step1` for ingestion) | every CLI process but `check-release` (hourly; its output stays in the Airflow task log) |
| Checkpoint reports | `reports/step1/` (inventory), `step2/` (harmonisation), `step4/` (posting lag), `step5/` (universe and QM), each as `run=<id>/` and `latest/` | ingestion, silver |
| Per-run manifests (D11) | `metadata/<ingestion\|bronze\|silver\|gold\|validation>/run_date=<date>/<layer>_run_<run_id>_<ts>.json` | each node |
| Airflow task logs (container output) | `airflow-logs` volume: `dag_id=…/run_id=…/task_id=…/attempt=N.log` | Airflow |
| Data layers, one folder each | `landing/`, `quarantine/` (failed downloads only), `bronze/`, `silver/`, `gold/` (the silver node writes `gold/dim_facility_latest`, gold the rest) | the nodes |

Every key is relative to one root, the local folder or `gs://precursor-intel-mlops-data`, so the folder layout is identical on both. `tests/ingestion/test_bronze_end_to_end.py` and `tests/gold/test_gold_on_object_store.py` check that each node writes only its own folders.

**Environment: local disk, a laptop against GCS, and the VM** (`docker/airflow-local/.env`; on the VM, `docker-compose.vm.yaml` sets these values and makes the images, the secrets and the alert settings required):

| Setting | Laptop, local disk | Laptop → GCS | GCP VM |
|---|---|---|---|
| `PI_PIPELINE_ENV` | `dev` (configs/dev.yaml: local disk) | `prod` (configs/prod.yaml: GCS) | `prod` |
| `PI_HOST_DATA_DIR` | a host folder, bind-mounted at `/app/data` | empty | empty |
| `PI_BUCKET_URI` | — | empty (the bucket root) or `gs://precursor-intel-mlops-data/trial-<date>` | `gs://precursor-intel-mlops-data`; a `trial-<date>` prefix only for a smoke test, through `/etc/precursor/overrides.env` (`infra/vm/README.md`, "Deploys") |
| `PI_GCP_CREDENTIALS_FILE` | — | host path of your gcloud ADC file, mounted read-only into task containers. **Short trials only:** it puts your personal login into containers that open untrusted zips (runbook §2.2) | empty |
| `PI_MLFLOW_ARTIFACTS` | empty (the `mlflow-artifacts` volume) | `gs://precursor-intel-mlops-mlflow/ml-dev` (runbook §2.1) | — (MLflow is off until Phase 2) |
| `PI_PACKAGES_URI` | — (configs/dev.yaml: `data/packages/`) | `gs://precursor-intel-mlops-mlflow/packages/ml-dev` (ML spec §9.4; no default) | `gs://precursor-intel-mlops-mlflow/packages/vm` (fixed in `docker-compose.vm.yaml`) |
| `PI_TASK_MEM_LIMIT`, `PI_AUTO_REMOVE` | empty, `success` | empty, `success` | `20g` (e2-highmem-4, 32 GB; spec §14 #26), `force` |
| credentials | none | you (`gcloud auth application-default login`) | the VM's service account `sa-pipeline` (no key files) |

With `--env prod`, gcsfs uses `token: google_default`: missing credentials fail at once instead of turning into anonymous 401s later. A `gcs` root that doesn't start with `gs://` is a config error (exit 3), so an empty or bare `PI_BUCKET_URI` can't make the tasks write to the container's disk instead.

## 7. What makes it production-grade

**A baseline version** of this DAG would:
- use `PythonOperator`s that import the pipeline code into the scheduler;
- retry every failure the same way;
- release the lock in an `all_done` task;
- read secrets from the DAG file;
- run everything on one Docker network.

It would work on a demo day. The table lists what this implementation does instead, and why it matters once the pipeline runs unattended on one shared VM.

| Area | This pipeline | Why it matters | Where |
|---|---|---|---|
| **Isolation and packaging** | Every task is one CLI command in its own `precursor-pipeline` container; the DAG holds no logic | The pipeline's dependencies (polars, gcsfs, …) never mix with Airflow's. A task crash cannot take the scheduler down. The same tested command runs by hand, in CI and in Airflow | `dags/`, `docker/pipeline.Dockerfile` |
| **Network segmentation** | Three networks: Airflow + Postgres; an internal Docker-API network (scheduler and proxy only); a task network (Postgres, MLflow + internet egress only), from which Postgres accepts only `pi_meta` on `precursor_meta` and `mlflow` on `mlflow` | Task containers open untrusted zips from the internet. If one is compromised, it cannot reach the Airflow API, the scheduler or the Docker API, which would mean root on the VM. On the VM it gets the VM's identity and could read the secrets, but it still can't log in to Postgres as the Airflow superuser. It *can* reach the MLflow server, which has no login (ML spec §16.1), so it could move or delete `@champion`: the §9.4 integrity check (`check_champion_integrity`) catches that, and every step that loads the champion runs it | `docker-compose.yaml`, `init-db.sh` (verified with connection tests) |
| **Docker API through a proxy** | `docker-socket-proxy` exposes only the containers and images API sections | Airflow never holds the raw Docker socket | `docker-compose.yaml` |
| **Least-privilege data access** | Separate login `pi_meta` that owns only `precursor_meta` (no CONNECT on `airflow` or `postgres`); containers run as non-root (uid 10001 / 50000) | A pipeline bug or compromise cannot touch Airflow's own state | `init-db.sh`, Dockerfiles |
| **Secrets handling** | The stack refuses to start without its secrets (`${VAR:?}`); none in images, DAGs or logs; the DB URL is passed as `private_environment` (hidden in the UI); Fernet key set; ports bound to 127.0.0.1 | No default passwords in production; nothing secret lands in Git, image layers or the UI | `.env.example`, `pipeline_operator.py` |
| **Input hardening** | The `entry_ids` param is pattern-checked; ids from `entries --pending` are validated before becoming commands; downloads go through an HTTPS allow-list with zip-safety limits | A trigger parameter cannot inject CLI arguments; a tampered catalog cannot make the pipeline fetch or unpack something dangerous | DAG, `ingestion/http.py`, `zipsafe.py` |
| **Failure semantics** | Exit-code contract: **1** = transient, retried (2 × 5 min); **2** = bad data and **3** = config, failed at once (`AirflowFailException`) | Retrying a quarantined zip or a renamed header only wastes ten minutes and hides the alert. Transient network or DB errors heal themselves | `PipelineDockerOperator` (tested against the pinned provider) |
| **Fail-closed data checks** | Bronze and silver write nothing for a file or partition that fails a check, record it as `failed`, and retry it next run | Bad data never reaches gold silently. Run B proved it: a header problem stopped silver for that month only. Since spec §14 #25, new CMS columns alone no longer stop it (silver drops them and emails a warning), except in penalties; a missing or renamed column still does | bronze and silver nodes |
| **Concurrency control** | One `data_pipeline` lock row for the whole DAG run (re-entrant for the same run id, owner-checked release, stale takeover after 12 h) plus `max_active_runs=1` | A manual run and a scheduled run never write the same metadata at once. A run killed by a VM stop does not block the pipeline forever | `common/io/run_lock.py`, DAG |
| **Honest run state** | `release_lock` is a **teardown** of `acquire_lock`: it always runs once the lock was taken, but does not decide the run's state | With an `all_done` cleanup leaf, every failed run shows green and no alert fires (verified, §3) | DAG |
| **Safe retries and idempotency** | One run id per DAG run; every task skips work already done (HEAD-checked zips, sha-keyed bronze, content- and config-keyed silver) | Retrying a task, clearing it in the UI or re-running a day is always safe. A rerun with nothing new is a byte-identical no-op (verified) | all nodes |
| **Incremental and parallel** | Per-zip mapped tasks (≤ 3 at a time) only for zips not yet processed; 0 tasks on a quiet day | A run with nothing new costs one catalog fetch plus HEAD requests. A new release processes only its own zips (≈ 1 min) | ingestion TaskGroup |
| **Republished data** | A changed zip is stored side by side, reloaded in bronze, and flagged `revised_after_publication`; only the affected partitions are rebuilt | CMS silently corrects old releases. The pipeline picks that up and records that history was rewritten | ingestion, bronze, silver |
| **Resource governance** | Kept small (designed for 2 vCPU / 8 GB; the VM is an e2-highmem-4, spec §14 #26): 1 API worker, parallelism 4, a per-task memory limit (20g on the VM), capped container logs, auto-removed containers | One heavy task cannot starve Postgres or the scheduler, and logs cannot fill the disk | compose, `pipeline_operator.py` |
| **Observability and audit** | One run id on every metadata row, log file, report folder and manifest; per-process JSON logs shipped to the bucket; per-node assets; Checkpoint reports | "What did run X do, and why did it fail?" is answerable from one id, after the containers are long gone | §5, §6 |
| **Reproducibility** | Pinned base images and tools; `uv.lock --frozen`; Airflow installed under its own constraints; provider pinned, with a test that fails if its error format changes; `PI_GIT_SHA` in manifests | The same commit builds the same images. An Airflow or provider upgrade cannot silently break the exit-code handling | Dockerfiles, `tests/dags` |
| **Environment parity** | The laptop and the VM use identical compose, images and DAG; only `.env` differs, plus `docker-compose.vm.yaml` on the VM. On a laptop, manual runs only, so unpausing cannot start a full-archive run | What was tested locally is what runs in production | `.env.example` |
| **Operability** | Params `mode` (backfill or monthly), `calibrate`, `stop_after` (node-by-node first backfill), `entry_ids` (development subsets); a runbook for build, run, inspect and clean up | Operators control the pipeline from the UI without code changes | DAG, runbook |
| **Tested** | DAG integrity and operator tests in the Airflow image, which CI builds and tests on every PR that touches an image or a DAG; repo unit tests; real end-to-end runs on CMS data (runbook §8) | Wiring mistakes are caught before deploy, not at 3 a.m. | `tests/dags`, runbook |

## 8. Files

| File | Purpose |
|---|---|
| `dags/cms_nh_pipeline.py` | the DAG |
| `dags/cms_nh_ml.py` | the ML DAG (`precursor-pipeline ml decide` … `monitor`, then the `notify` email; ML spec §15) |
| `dags/cms_nh_agents.py` | the agents' batch step on `cms_nh_scores` (`precursor-pipeline agents build-evidence` and `build-corpus`, independent; AGENTS_PLAN L10) |
| `dags/utils/pipeline_operator.py` | `PipelineDockerOperator`, `docker_kwargs()`, the JSON result parser |
| `docker/pipeline.Dockerfile`, `docker/airflow.Dockerfile`, `docker/mlflow.Dockerfile`, `.dockerignore` | the three images: the pipeline tasks, the Airflow services and the MLflow server (CI builds all three; CD pushes the first two, since MLflow runs only on laptop stacks until Phase 2) |
| `docker/airflow-local/docker-compose.yaml`, `init-db.sh`, `.env.example` | the stack (the first two are also baked into the Airflow image for the VM) |
| `docker/airflow-local/docker-compose.vm.yaml` | VM only, baked into the Airflow image: the production values, images by sha, Postgres data on the data disk |
| `docker/airflow-local/docker-compose.override.yaml` | laptop only: mounts `dags/`, `src/precursorintelligence/` and `tests/dags/` over the image's copies |
| `.github/workflows/cd.yml` | after a merge into `dev`/`main`: builds both images, tests them, pushes them to Artifact Registry as `<image>:<full sha>` (as `sa-deployer`) |
| `.github/workflows/deploy.yml` | by hand: sets the VM's `pi-release` to a sha with both images (as `sa-release`); the VM deploys it (`infra/vm/README.md`) |
| `tests/dags/` | DAG integrity and exit-code tests (run in the airflow image) |
| `docs/runbooks/airflow-local.md` | how to build, run, inspect and clean up; laptop and GCP; verified results |

## 9. Open follow-ups (infra review of the gold wiring, 2026-10-26)

None of these blocks the DAG. They are outside the DAG wiring (gold code, Terraform, operator policy), so they are recorded here for whoever picks them up.

### 9.1 Gold's peak memory on the full archive
- **What:** gold holds several copies of the dataset at once:
  - the silver inputs;
  - the feature frames and the assembled dataset;
  - per-month copies;
  - the staged Parquet bytes;
  - a re-read of every staged file for its checks (`gold/build.py`, `_run` and `_stage`).
- **Why it matters:** on the full archive (spine 2023-01 → 2026-09, ≈ 590k rows; ≈ 755k with a 2022-01 start, spec §14 #10) the review estimates a 4–5 GB peak. That was too tight for the originally planned 8 GB VM: the Airflow services and Postgres use about 2–2.5 GB and `PI_TASK_MEM_LIMIT` was 6g, so the VM itself could run out of memory before the container limit stopped the task.
- **Measured on the VM, 2026-11-20 (T25):** the first full-archive gold (775,400 rows × 148 columns: spine 2022-01, quality family) was **OOM-killed at 10.46 GB** anonymous memory by its 10g container limit (`build_gold` exit 137 after 324 s; kernel `Memory cgroup out of memory`). The estimates below predate the 2022-01 spine (+31% rows) and W5 (+41 columns); scaled, gold needs **≈ 12–14 GiB**. The VM is therefore an e2-highmem-4 (32 GB) with `PI_TASK_MEM_LIMIT=20g`. The fix below would bring gold back to a 16 GB machine.
- **T25 on the VM, per node** (`docker stats` sampled every few seconds, so short spikes can be missed):

  | Node | Duration | Peak memory |
  |---|---|---|
  | ingestion (69 zips) | 24.0 min (download 2.3 min, extract 21.0 min, 3 at a time) | host 3.2 GiB; each extract task ~450 MiB, the download task 814 MiB |
  | bronze (427 files) | 9.6 min | host 3.8 GiB; the task 1.9 GiB |
  | silver (incl. validation) | 8.4 min | host 2.8 GiB; the task 835 MiB |
  | gold (775,400 × 148) | 5.9 min (+ 12 s validation) | **above 10.46 GB** (killed there under the 10g limit); sampled up to 8.5 GiB under 20g, host 10.6 GiB of 31 |
- **Update 2026-10-29 (superseded):** the VM was an e2-standard-4 with 16 GB and `PI_TASK_MEM_LIMIT=10g`, for the ≈ 5.8 GB estimate below.
- **Measured locally (runbook §8.2):** gold peaked at **1.95–2.17 GB** for 207k–237k rows (sampled every 2 s, so short spikes can be missed). Scaled linearly to the full archive's ≈ 590k rows, that is **≈ 5 GB**, above the ~4 GB comfort line of an 8 GB VM.
- **Merged dataset file (PR #32):** writing `gold/facility_month_dataset.parquet` adds about 16% to the peak (2.55–2.57 → 2.95–2.99 GiB on the 237k-row subset, sampled every 0.1 s), so the full-archive estimate goes from ≈ 5 GB to **≈ 5.8 GB**: within the 16 GB VM's 10g limit, but close to an 8 GB VM's 6g. Writing that file by streaming the staged partitions, instead of holding a second sorted copy, is part of the fix below.
- **Fix, only needed to go back to a 16 GB VM (T25 measured the full-archive peak above 10 GB):**
  1. In `_stage`, check each staged file right after writing it, instead of re-reading all of them at the end.
  2. Drop `silver` after the labels are built, and the feature frames after `assemble`.
  3. Write the merged file by streaming the staged partitions.
- **Owner:** gold.

### 9.2 Every run rewrites gold, and nothing cleans up
- **What:**
  - Bronze and silver skip unchanged work; gold rebuilds and re-publishes the whole dataset on every successful run.
  - That includes manual runs with nothing new; `check_release` (spec §2.0) starts a run only when there is work.
  - Each run also leaves `gold/_staging/run=<id>/`.
  - The prod bucket has object versioning, so each overwrite of `gold/*` keeps the old version.
  - Lifecycle rules (`infra/terraform/envs/prod/main.tf`, 2026-11-29): `gold/_staging/`, `quarantine/` and `tmp/` (and the same under `ml-dev/`) are deleted 30 days after they were written, old versions included; everywhere else old versions are kept, so an overwrite or delete stays recoverable.
- **Why it matters:** about 0.3–0.4 GB of extra storage per run. At one run per CMS release that is cents; it mattered under the old daily-run plan (≈ 10 GB a month). It still grows for as long as the pipeline runs.
- **Fix:**
  1. ~~Lifecycle rules~~ **Done** (above): `gold/_staging/` after 30 days; old versions elsewhere are not expired (they cost cents and keep every overwrite recoverable).
  2. In gold, skip the publish when the staged sha256s equal those in `gold/_current.json`. A rerun with nothing new then writes nothing, as in bronze and silver.
  3. `check_release` (spec §2.0) stops most of these runs before they start.
- **Owner:** gold + Terraform.

### 9.3 Commit recorded in the gold manifest
- **Fixed in this branch:**
  - **The commit reaches gold:** the image passes it through `PI_GIT_SHA` (it used to be a second variable, `PI_GIT_COMMIT`, which gold still reads if it is the only one set). Before, every container-built manifest had `git_commit: null`.
  - **No silent default:** `PI_GIT_SHA` has no default, and the build **fails** without it (`RUN test -n "$PI_GIT_SHA"`), so no manifest can record `"unknown"`.
  - **Full SHA everywhere:** every documented build passes the **full** SHA (`--build-arg PI_GIT_SHA=$(git rev-parse HEAD)`), so container and laptop runs record the same 40-character format. MLflow logs the full commit too.
  - **Dirty flag (P2-22 of #28):** the build arg `PI_GIT_DIRTY` (`true`/`false`) is baked into the image, and `git_state` reads it, so gold's manifest records `git_dirty` (the ingestion run manifest records `code_dirty`, MLflow the `git_dirty` tag). CI and CD build clean checkouts and pass `false`; local builds compute it from `git status --porcelain`. An image built without it still records `null` (unknown).
- **Owner:** pipeline image + gold.

### 9.4 Operator and scheduling notes
- **Out of memory is retried.** **Fixed (ticket 2):** exit 137 is no-retry, and the failure alert names it.
- **No timeout on `build_gold`.** **Fixed (ticket 2):** `execution_timeout` of 2 h (`PI_GOLD_TIMEOUT_MINUTES`); the failure alert fires when it hits.
  - **Checked (T25):** the full-archive gold took 356 s on the VM, so 2 h is about 20 times that. A timeout is retried like exit 1 (2 × 5 min), so a gold hang holds the lock for about 6 h 10 min before the alert.
- **Only `build_gold` had a time limit.** **Fixed (L5, 2026-11-21):** every other task stops after 60 min (T25's slowest, `load_bronze`, took 9.6 min on the VM and 18.6 min on the laptop) and `release_lock` after 10 min. A timeout is retried like exit 1, and the failure alert names the task. The run itself stops after 8 h (`dagrun_timeout`): longer than gold hanging on all 3 tries plus the rest of a full backfill, so a hang fails as its own task first. (Raising `PI_GOLD_TIMEOUT_MINUTES` above about 140 min would let the run's limit fire first.)
  - **A timed-out run keeps the lock.** On `dagrun_timeout`, Airflow 3.1.8 marks the run failed and skips every unfinished task, the `release_lock` teardown too, then calls the failure callback: the email says `run failed: see the run` and `Reason: timed_out`. The next run takes the lock over after 12 h; to start one sooner, free it with `precursor-ingest lock release --run-id <the timed-out run's id> --force` (in a pipeline container on the task network).
  - **`cms_nh_ml`:** 60 min for every task except `train`, `tune` and `evaluate` (45, 90 and 60 min), and 4 h for the run. It takes no run lock.
  - **`cms_nh_agents`:** 30 min for each of its two tasks, and 4 h for the run. It takes no run lock.
- **`cms_nh_gold` means published, not verified.**
  - **What:** the asset is emitted on every successful gold run, even when nothing changed. Gold says `verified: true` only when every blocking check of the spec §11 gate passed (`gold/verify.py`); a run with `gold_checks=report` can publish a gold that failed one, as `verified: false`.
  - **Fix:** any DAG triggered by this asset (training) must check `gold/_current.json` (`verified`, `dataset_version`) first.
- **One variable carries the commit:** `PI_GIT_SHA`, for the ingestion report, gold and MLflow (unified in P2-22 of #28; `PI_GIT_COMMIT` is gone from the images).
