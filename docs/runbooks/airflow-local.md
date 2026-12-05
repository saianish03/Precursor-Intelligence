# Runbook: the data pipeline in Airflow (laptop and GCP VM)

How it works (DAG, tasks, lock, exit codes, metadata DB schema): [`../AIRFLOW_PIPELINE.md`](../AIRFLOW_PIPELINE.md). This page is the how-to.

One DAG, `cms_nh_pipeline` (spec §15), runs the implemented nodes **ingestion → bronze → silver → gold**. Every task is one CLI command in a `precursor-pipeline` container. The same compose file, images and DAG run on a laptop and on the VM; only the env file differs (`docker/airflow-local/.env` on a laptop), plus `docker-compose.vm.yaml` on the VM (§5).

```
docker compose (docker/airflow-local/)
  postgres:16         databases airflow + precursor_meta + mlflow (named volume; on the VM, the data disk)
  mlflow              tracking server and registry, on the task network only (on the VM too: runbooks/vm.md §11)
  airflow-*           precursor-airflow image: api-server, scheduler (LocalExecutor), dag-processor, triggerer
  docker-proxy        the only Docker API access (containers + images), on an internal network only the
                      scheduler joins
  task containers     own network: Postgres, MLflow + internet egress only (not Airflow, not the Docker API)
DAG task → PipelineDockerOperator → precursor-pipeline container on the compose network
  laptop: --env dev,  host folder bind-mounted at /app/data (the "bucket")
  VM:     --env prod, gs://precursor-intel-mlops-data via the VM's service account (no mount)
```

## 1. Build the images (from the repo root)
`DIRTY` records whether the working tree had uncommitted changes; gold's manifest records it next to the commit.
```bash
DIRTY=$(test -z "$(git status --porcelain)" && echo false || echo true)
docker build -f docker/pipeline.Dockerfile --build-arg PI_GIT_SHA=$(git rev-parse HEAD) --build-arg PI_GIT_DIRTY=$DIRTY -t precursor-pipeline:latest .
docker build -f docker/airflow.Dockerfile -t precursor-airflow:latest .
docker build -f docker/mlflow.Dockerfile --build-arg PI_GIT_SHA=$(git rev-parse HEAD) --build-arg PI_GIT_DIRTY=$DIRTY -t precursor-mlflow:latest .
```
Rebuild `precursor-pipeline` after any change to `src/` or `configs/`; a task runs whatever the image holds. `precursor-airflow` contains the DAGs too, but on a laptop `docker-compose.override.yaml` (loaded automatically by `docker compose` in `docker/airflow-local/`) mounts the working tree over them, so a DAG edit needs no rebuild. If you run compose with `-f`, name both files: `-f docker-compose.yaml -f docker-compose.override.yaml`. Rebuild `precursor-airflow` after any change to `docker/airflow.Dockerfile`, and **once after the DAGs moved into the image**: `PYTHONPATH` now comes from the image, so an older `precursor-airflow` fails to import the DAG (`airflow dags list-import-errors` shows `No module named 'precursorintelligence'`).

## 2. Configure and start
```bash
cd docker/airflow-local
cp .env.example .env && chmod 600 .env
mkdir -p "$PI_HOST_DATA_DIR"
docker compose up -d --wait --pull never
```
- **`.env`:** set the 5 secrets (required; the commands are in the file) and `PI_HOST_DATA_DIR`.
- **`--pull never`:** the three `precursor-*` images are local builds.
- **UI:** http://localhost:8080. User `admin`; the password is in the `airflow-config` volume:
  `docker compose exec airflow-apiserver cat /opt/airflow/config/simple_auth_manager_passwords.json`
- **Nothing runs on its own:** `cms_nh_pipeline` starts only from the `cms_nh_release` asset, which only `cms_nh_release_check` emits, and that DAG is created paused. Keep it paused on a laptop and trigger runs by hand.
- **The DAG starts paused.** Unpause it: `docker compose exec airflow-scheduler airflow dags unpause cms_nh_pipeline`.
- **Once after the task network got its fixed subnet** (`172.16.77.0/24`): with no DAG run in flight, run `docker compose down`, then `up` again. Compose can't change an existing network's subnet; volumes are kept. Several compose projects on one laptop (e.g. `-p dp_gcp_test`) share the network names, so take all of them down first. Check: `docker network inspect pi-airflow-tasks -f '{{(index .IPAM.Config 0).Subnet}}'` prints `172.16.77.0/24`. An existing database keeps its old access rules: only a new Postgres volume gets the task-network rule (the VM's database is created new).

### 2.1 MLflow
The stack runs an MLflow tracking server and model registry (ML spec §16.1): service `mlflow`, database `mlflow` in the same Postgres, created by the one-shot `postgres-setup` at every start.
- **UI:** http://localhost:5001 (`PI_MLFLOW_HOST_PORT`; 5000 is AirPlay on macOS). Task containers use `http://mlflow:5000` (`MLFLOW_TRACKING_URI`, set by `docker_kwargs`).
- **Network:** the server has no login, so it is on the task network only: the Airflow services can't reach it, and it can't reach them.
- **Artifacts:** in the named volume `mlflow-artifacts` by default. For the shared bucket, set `PI_MLFLOW_ARTIFACTS=gs://precursor-intel-mlops-mlflow/ml-dev` and `PI_GCP_CREDENTIALS_FILE` (§2.2); the `ml-dev/` prefix keeps laptop runs apart from the VM's, so they can be deleted on their own. A run logged against one destination keeps its artifact paths: switch before the first real run, or start with a new `mlflow` database.
- **Registered models' packages:** with the shared bucket, also set `PI_PACKAGES_URI=gs://precursor-intel-mlops-mlflow/packages/ml-dev`. `gate` copies each registered version's packages there, and `score`, `evaluate` and `promote` load them from there (ML spec §9.4). It has no default: a stack without it stops at `gate`, `score`, `evaluate` with a champion or `promote` (exit 3), never writing into the VM's `packages/vm`. Versions registered before #75 need one run of the backfill (idempotent), in a pipeline image that contains #75, with the stack's settings (`PI_DATABASE_URL` as in `docker/airflow-local/.env`):
  ```bash
  docker run --rm --network pi-airflow-tasks \
    -e PI_DATABASE_URL=… -e PI_BUCKET_URI=gs://precursor-intel-mlops-data/ml-dev \
    -e PI_PACKAGES_URI=gs://precursor-intel-mlops-mlflow/packages/ml-dev \
    -v "$PI_GCP_CREDENTIALS_FILE:/var/run/gcp/adc.json:ro" -e GOOGLE_APPLICATION_CREDENTIALS=/var/run/gcp/adc.json \
    -e GOOGLE_CLOUD_PROJECT=precursor-intel-mlops \
    precursor-pipeline:latest precursor-pipeline ml backfill-packages --env prod
  ```
- **Once, on a database that has the task-network rule but no `mlflow` line** (created after the subnet was fixed and before W4): Postgres refuses the task network everything but `pi_meta` (`init-db.sh` runs only on an empty volume), so add the `mlflow` line on top and reload. Check first with the last command below: a database with no `172.16.77.0/24` lines at all is older than the rule and needs nothing.
  ```bash
  docker compose exec postgres sh -c 'sed -i "/^host all all 172\.16\.77\.0\/24 reject\$/i host mlflow mlflow 172.16.77.0/24 scram-sha-256" "$PGDATA/pg_hba.conf"'
  docker compose exec postgres psql -U airflow -d airflow -c 'SELECT pg_reload_conf()'
  docker compose exec postgres psql -U airflow -d airflow -c 'SELECT line_number, database, user_name, address, auth_method FROM pg_hba_file_rules LIMIT 3'
  ```
  The order must be `pi_meta`, `mlflow`, then the reject line, as on a new database: that is the order `pi-deploy` checks. The GCP VM's database already has it: T23's restore started a fresh Postgres with a current `init-db.sh` (§8.4). Without the line, `mlflow` restarts with `no pg_hba.conf entry`.
- **After pulling a change to the compose file or the DAGs, run `docker compose up -d --wait`** before triggering a run: the override mounts the new DAGs at once, and a task in the pool `heavy` waits forever (holding the pipeline lock) until `airflow-init` has created that pool.
- **One compose project at a time:** projects share the network name `pi-airflow-tasks`, so `mlflow` (like `postgres`) could resolve to the other project's server.
- **Check:** from the task network, the health URL answers and a run is logged:
  ```bash
  docker run --rm --network pi-airflow-tasks -e MLFLOW_TRACKING_URI=http://mlflow:5000 precursor-pipeline:latest python -c "
  import mlflow, urllib.request
  print(urllib.request.urlopen('http://mlflow:5000/health').status)
  mlflow.set_experiment('smoke')
  with mlflow.start_run(run_name='smoke') as run:
      mlflow.log_metric('ok', 1)
      mlflow.log_text('hello', 'hello.txt')
  print(run.info.run_id)"
  ```
  It prints `200` and a run id; the run shows in the UI under `smoke` with its artifact. Delete the experiment in the UI afterwards.
- **An MLflow version bump** runs `mlflow db upgrade` on start, which can't be undone: dump the database first (`docker compose exec postgres pg_dump -U airflow -Fc mlflow > mlflow.dump`).

### 2.2 Against the GCS bucket from a laptop
Each layer gets its own folder in one bucket: `gs://precursor-intel-mlops-data/{landing,bronze,silver,gold,reports,metadata}/…`. `quarantine/` appears only if a download failed. Each folder appears on its first write.

**Don't create folders by hand in the console:** a zero-byte placeholder inside a table folder breaks the reads.

1. **Log in once** (each command opens the browser):
   ```bash
   gcloud auth login
   gcloud config set project precursor-intel-mlops
   gcloud auth application-default login
   gcloud auth application-default set-quota-project precursor-intel-mlops
   gcloud storage ls gs://precursor-intel-mlops-data/
   ```
   `application-default login` writes `~/.config/gcloud/application_default_credentials.json`. The last command checks your access.
2. **In `.env`:**
   - `PI_PIPELINE_ENV=prod`
   - `PI_HOST_DATA_DIR=` (empty)
   - `PI_BUCKET_URI=` (empty, so the bucket root), or `gs://precursor-intel-mlops-data/trial-<date>` for a trial
   - `PI_GCP_CREDENTIALS_FILE=<absolute path of that ADC file>`

   Every task container then gets the file mounted read-only (`GOOGLE_APPLICATION_CREDENTIALS`). On the VM, leave it empty: the VM's own identity is used.

   > **Warning:** this puts **your personal gcloud login** into containers that download and open untrusted zips from the internet.
   > - It carries a refresh token with all your project permissions, far more than the VM's `sa-pipeline`.
   > - Use it only for short laptop trials.
   > - Afterwards, set `PI_GCP_CREDENTIALS_FILE=` (empty) again and run `gcloud auth application-default revoke`.
   >
   > The planned replacement is impersonating `sa-pipeline`. It needs `roles/iam.serviceAccountTokenCreator` on it in Terraform; then `gcloud auth application-default login --impersonate-service-account=sa-pipeline@precursor-intel-mlops.iam.gserviceaccount.com` limits the mounted login to the bucket.
3. **Start the stack and trigger runs as in §2–§3.** The metadata database is the compose Postgres. A fresh database pointed at a bucket that already holds data adopts the zips there after validating them, then rebuilds bronze and silver.
4. **Delete a trial prefix.** Versioning keeps every old version unless you delete them all:
   `gcloud storage rm -r --all-versions gs://precursor-intel-mlops-data/trial-<date>/`

**Without Airflow**, the CLI on the host uses your login directly:
`PI_DATABASE_URL=sqlite:///<file> PI_BUCKET_URI=gs://… uv run precursor-ingest step1 --env prod …`

## 3. Run it
In the UI use "Trigger DAG w/ config", or from the CLI:
```bash
docker compose exec airflow-scheduler airflow dags trigger cms_nh_pipeline --run-id my-run-1 \
  --conf '{"mode": "backfill", "entry_ids": "theme:2025-07-30:nursing-homes_2025-07-30.zip,theme:2025-09-24:nursing-homes_2025-09-24.zip"}'
```
| Param | Default | Meaning |
|---|---|---|
| `mode` | `monthly` | `backfill` also runs silver's calibration tasks (Checkpoints 3–4) |
| `calibrate` | `false` | calibration in a monthly run |
| `stop_after` | `null` | `ingestion`, `bronze` or `silver`: skip the later nodes (first backfill, node by node) |
| `entry_ids` | `""` | **development only:** ingest just these catalog entries. Empty = every in-scope zip. List them with `precursor-ingest catalog`. Ids are `theme:<zip date>:<zip name>` or `current:<date>:theme_nursing-homes_current.zip` |

**The ML DAG `cms_nh_ml`** (ML spec §15) starts on every `cms_nh_gold` event once it is unpaused (it is created paused; unpause it *before* the pipeline run whose gold should start it), or by hand:
```bash
docker compose exec airflow-scheduler airflow dags unpause cms_nh_ml
docker compose exec airflow-scheduler airflow dags trigger cms_nh_ml --conf '{"mode": "retrain"}'
# Checkpoint ML-A, or a rollback to an earlier version: the version and the reason go to the container's environment
docker compose exec airflow-scheduler airflow dags trigger cms_nh_ml \
  --conf '{"mode": "promote", "version": 1, "reason": "ML-A approved by <name> after reading model_card.md"}'
```
| Param | Default | Meaning |
|---|---|---|
| `mode` | `auto` | `auto` (decide picks: RETRAIN, SCORE or SKIP), `retrain`, `retune` (tune alone: the proposal and plots), `score_only`, `promote` |
| `version`, `reason` | — | `promote` only: the version `champion` moves to (an earlier one is a rollback) and why; both required (`decide` fails at once, exit 3, without them) |
| `allow_unverified` | `null` | `null` = `configs/ml.yaml`; `true`/`false` overrides it for this run |

Every finished run emails its summary (`notify`: decision, gate outcome, champion, test PR-AUC and Brier with CIs, drift flags); a failed run emails the failure. `status/latest.json` under the ML prefix is the latest run's status.

- **Exit codes:** 1 is retried (2 × 5 min); 2 (data or validation), 3 (config or wiring) and 137 (killed, usually out of memory) fail at once (`PipelineDockerOperator`).
- **Lock:** `release_lock` is a **teardown** of `acquire_lock`. It runs whenever the lock was taken, also after a failure or a `stop_after` skip, and retries twice (release is owner-checked and idempotent). A failed run still shows as failed. Two things would break that, both verified:
  - the spec sketch's `trigger_rule=all_done` leaf;
  - `on_failure_fail_dagrun=True` on the teardown.

  Either one lets the release's success decide the run state.

### 3.1 Alerts
**Set up:**
Alerts are emails over SMTP (TLS always: STARTTLS on 587, TLS on 465). With Gmail:
1. Turn on 2-Step Verification for the Google account, then create an app password (Google account → Security → App passwords).
2. In `.env`: `PI_ALERT_SMTP_HOST=smtp.gmail.com`, `PI_ALERT_SMTP_PORT=587`, `PI_ALERT_SMTP_USER=<the Gmail address>`, `PI_ALERT_SMTP_PASSWORD=<the app password>`, `PI_ALERT_EMAIL_TO=<recipients, comma-separated>`. `PI_ALERT_EMAIL_FROM` defaults to the user. The password is a secret: never commit it. On the VM, render it from Secret Manager with the rest of `.env`.
3. `docker compose up -d` again, so the Airflow containers pick it up. Task containers never get these variables.

Empty `PI_ALERT_EMAIL_TO` = nothing is sent; each alert is then only logged (`alert not sent (PI_ALERT_EMAIL_TO unset)`). A failed delivery is logged too (never the password) and never fails a task.

**What alerts, once each** (`src/precursorintelligence/alerts.py`; the Airflow callbacks in `dags/utils/alerts.py`):

| When | From | Message |
|---|---|---|
| A run fails | the DAG's `on_failure_callback` (after the last retry) | failed tasks, each with its exit code and a log link |
| `release_lock` fails (the run may still be green) | `release_lock`'s `on_failure_callback` | the error and the command that frees the lock |
| Error anomalies the previous successful resolve did not have (e.g. `no_vintage`) | `ingestion.check_anomalies` (`precursor-ingest anomalies --severity error --new-only`) → `ingestion.alert_anomalies` | one line per anomaly (up to 20) |
| A CMS release partial for 3 days, or 3 proceeds in a row that started no pipeline run | `cms_nh_release_check`'s `alert` (from `check-release`'s JSON) | what the check saw; once per streak |
| A release check fails (CMS unreachable, after 2 retries) | `cms_nh_release_check`'s `on_failure_callback` | as for a failed run; one per failed hourly check |

A `stop_after` run and a clean run send nothing. An unfixed anomaly alerts once, not on every run.

**Lost anomaly alerts are not re-sent.** "New" means new since the previous successful resolve, so if that one email fails to send, or `PI_ALERT_EMAIL_TO` is unset at the time, later runs do not alert on the same anomaly again. Look for `alert not sent` in the `ingestion.alert_anomalies` log, or query the anomalies table (`precursor-ingest anomalies --severity error`, without `--new-only`).

**Examples:**
```
Subject: [cms_nh_pipeline] run failed: ingestion.discover_download

DAG cms_nh_pipeline: run manual__2026-10-27T10:00:00+00:00 failed.
Reason: task_failure

- ingestion.discover_download: exit 3 (config or usage error)
  log: http://localhost:8080/dags/cms_nh_pipeline/runs/manual__2026-10-27T10%3A00%3A00%2B00%3A00/tasks/ingestion.discover_download
```
```
Subject: [cms_nh_pipeline] 1 new error anomaly

DAG cms_nh_pipeline: run scheduled__2026-10-28T15:00:00+00:00 recorded 1 new error anomaly. They do not fail the run; it continues.

- no_vintage (theme:2026-10-28:nursing_homes_including_rehab_services_10_2026.zip): NH_X.csv: vintage unknown
```
Real alerts from the 8.3 runs (G and H):

![Failure alert of run G](img/alert-email-run-failed.png)
![Anomaly alert of run H](img/alert-email-new-anomaly.png)

Log links use Airflow's `[api] base_url` (default `http://localhost:8080`, which also works through the VM's tunnel).

## 4. Inspect
```bash
docker compose exec airflow-scheduler airflow tasks states-for-dag-run cms_nh_pipeline my-run-1
docker compose exec postgres psql -U airflow -d precursor_meta -c "select status, count(*) from inventory group by 1"
```
- **Task logs:** in the UI, or `/opt/airflow/logs/dag_id=cms_nh_pipeline/run_id=…/task_id=…/attempt=N.log` inside the scheduler container.
- **Pipeline logs:** each task also ships its own JSON log to `reports/<node>/run=<id>/logs/`.
- **Outputs** (under `PI_HOST_DATA_DIR`):
  - `landing/`, `bronze/`, `silver/`, and `gold/` (`_current.json`, `dataset_manifest.json`, `spine`, `labels`, `features_<family>/t=…`, `facility_month_dataset/t=…`, and silver's `dim_facility_latest`);
  - `reports/step1`, `step2`, `step4`, `step5` (Checkpoints 1–4);
  - `metadata/<layer>/run_date=…/` (per-run manifests).
- **Postgres from the host:** `127.0.0.1:${PI_POSTGRES_HOST_PORT}`.

## 5. On the GCP VM
**Verified end to end on the VM** by the smoke test (T23, 2026-11-20): §8.4. Operating it day to day (access, start and stop, deploys, runs, restore, alerts, troubleshooting): [`vm.md`](vm.md).

The VM `pi-airflow` and its Postgres data disk are in Terraform (T19; `infra/README.md` "The VM"). `pi-deploy` (T20) runs the stack there: the release that the instance metadata `pi-release` names, at boot and whenever it changes (`infra/vm/README.md` "Deploys"). What to set and check:

- **Two compose files, from the compose bundle in the Airflow image** (`/opt/precursor/compose/`):
  ```bash
  docker compose -f docker-compose.yaml -f docker-compose.vm.yaml --env-file /etc/precursor/.env up -d --wait
  ```
  Naming the files with `-f` keeps `docker-compose.override.yaml` out, so the DAGs come from the image.
- **`docker-compose.vm.yaml` sets the production values:**
  - `PI_PIPELINE_ENV=prod`;
  - `PI_HOST_DATA_DIR` and `PI_GCP_CREDENTIALS_FILE` empty;
  - `PI_BUCKET_URI` defaults to `gs://precursor-intel-mlops-data`. Only a smoke test changes it, to a trial prefix through `/etc/precursor/overrides.env` (`infra/vm/README.md`, "Deploys"); reset `precursor_meta` afterwards: the metadata database records keys relative to the bucket root, so a later run on the root would trust objects that are only under the prefix;
  - `PI_TASK_MEM_LIMIT=20g` (e2-highmem-4, 32 GB; full-archive gold needs ≈ 12–14 GiB), `PI_AUTO_REMOVE=force`;
  - `PI_ALERT_SMTP_HOST=smtp.gmail.com`: the alert sender is a Gmail account (port 587, the default);
  - Postgres data in `${PI_PGDATA_DIR:-/mnt/disks/pgdata}/data` on the data disk, instead of the named volume. The disk's setup creates that folder once; compose never does, so an unmounted disk stops Postgres instead of starting an empty database on the boot disk.
- **The env file must set these, or compose stops** (none has a default on the VM):
  - the laptop's five secrets plus `AIRFLOW_API_SECRET_KEY`, all from Secret Manager (`MLFLOW_DB_PASSWORD` too, although MLflow is off on the VM: compose checks every required variable);
  - `PI_RELEASE_SHA`: the full git sha of the release. Both images come from Artifact Registry with that tag, so they can't come from different commits;
  - `PI_ALERT_SMTP_USER`, `PI_ALERT_SMTP_PASSWORD` and `PI_ALERT_EMAIL_TO`, from the secrets `alert-smtp-user`, `smtp-password` and `alert-email-to`, so a failed run emails someone. The two addresses aren't secret, but email addresses stay out of this public repository.
- **MLflow is off on the VM until Phase 2:** `docker-compose.vm.yaml` puts `mlflow` and `postgres-setup` in the profile `phase2`, which nothing enables. Phase 2 publishes the image, adds the database to `pi-pg-backup` and `pi-pg-restore`, and removes the profile (ML spec §16.1).
- **Metadata DB:** Postgres stays on the VM. Every database is dumped to GCS before every VM stop: the stop scripts dump first and don't stop the VM if the dump fails (spec §14 #27). The scripts are `infra/vm/pi-pg-backup` and `pi-pg-restore`; a restore is done by a person with their own login (steps in `infra/vm/README.md`). The VM is started and stopped by hand and stops itself after 60 minutes without a `cms_nh_pipeline`, `cms_nh_ml` or `cms_nh_agents` run or an SSH session.
- **Credentials:** the VM runs as `sa-pipeline`, with no key file: gcsfs and gcloud get its tokens from the GCE metadata server. Its roles (Terraform, #41):
  - `storage.objectAdmin` on the data bucket;
  - `secretmanager.secretAccessor` on each VM secret (the only service account with access);
  - `storage.objectCreator` on the backups bucket: upload only, it can't read, list, overwrite or delete a dump;
  - `artifactregistry.reader` on the `precursor` repository;
  - `logging.logWriter` and `monitoring.metricWriter` on the project.

  **Task containers reach the metadata server too, so they get the same identity.** A compromised task could therefore read the secrets as well, including the Postgres superuser password (`airflow-db-password`) and, once MLflow runs on the VM, `mlflow-db-password`. So Postgres refuses every login from the task network except `pi_meta` on `precursor_meta` and `mlflow` on `mlflow` (`init-db.sh`, on the network's fixed subnet `172.16.77.0/24`), and the superuser password is useless from a task. **Once MLflow runs on the VM, that is a real exposure:** with `mlflow-db-password`, or simply through the server's API, which has no login, a compromised task can rewrite the registry, aliases included. The safeguard is the §9.4 integrity check (`evaluation/registry.py: check_champion_integrity`): `evaluate` runs it, and W3's `score` must run it before loading `@champion`. The other secrets stay readable from a task but are of little use there: the Airflow API is unreachable from the task network, the Fernet key is useless without the Airflow database, and the SMTP password could only send email as the alert sender.
- **Images:** CD (`.github/workflows/cd.yml`) pushes both on every merge into `dev` or `main` that changes an image input, tagged with the full commit sha: `us-central1-docker.pkg.dev/precursor-intel-mlops/precursor/{pipeline,airflow}:<sha>` (immutable tags, never `latest`; run it by hand from the Actions tab to publish the current tip of `dev` or `main`, e.g. a commit whose push changed no image input). The VM pre-pulls by sha on deploy (`gcloud auth configure-docker us-central1-docker.pkg.dev`, `docker pull`). The Docker proxy sends no registry credentials, and `force_pull` is off.
- **Release check (production):** unpause it only once gold is published, and pause it during a backfill or a node-by-node (`stop_after`) run: a RESUME starts the default monthly run, which neither calibrates nor re-validates every month. Unpause `cms_nh_pipeline` first, then `cms_nh_release_check`. Airflow does not queue an asset event for a paused DAG, so a release found while the pipeline is paused starts nothing until the pipeline is unpaused (each check emits it again, since no run started). While developing, keep the release check paused and trigger runs by hand. The checks so far: `select checked_at, decision, target, reason from vintage_registry order by id desc limit 24;` in `precursor_meta`.
- **A failure that keeps happening reruns about once a day:** e.g. new penalties headers (they fail closed, #44) or validation errors after gold give RESUME → the run fails and emails → BLOCKED for `release_check.repeat_after_hours` (24 h) → RESUME again. So while the VM is up, expect one rerun and one failure email a day until a fix is deployed (a new commit proceeds at the next check), CMS publishes something new, or you pause `cms_nh_release_check`.
- **Access:** no firewall rule for 8080. Reach the UI with `gcloud compute ssh <vm> --tunnel-through-iap -- -L 8080:127.0.0.1:8080`.
- **Alert log links:** they use Airflow's `[api] base_url`, `http://localhost:8080` when unset. That works only through the tunnel above on local port 8080; for any other address, set `AIRFLOW__API__BASE_URL` for the Airflow containers.
- **Disk:**
  - a 30 GB boot disk;
  - container logs are capped (10 MB × 3);
  - prune Airflow task logs older than 30 days, or switch on remote logging to GCS;
  - `docker image prune -f --filter until=168h` on deploy.

## 6. Tests
```bash
uv run pytest
docker compose run --rm --no-deps --entrypoint "" airflow-scheduler \
  python -m pytest -p no:cacheprovider /opt/airflow/tests/dags
```
`uv run pytest` runs the repo tests, incl. `tests/alerts`. It skips `tests/dags`, because Airflow is not a repo dependency. The second command runs those DAG tests (DAG integrity, exit codes, alert callbacks) in the Airflow image.

CI (job `images` in `.github/workflows/ci.yml`) builds both images on every PR that touches them or the DAGs, and runs the same DAG tests in the fresh Airflow image, against the DAGs baked into it (only `tests/dags` is mounted).

## 7. Stop and clean up
```bash
docker compose down
docker compose down -v
rm -rf "$PI_HOST_DATA_DIR"
```
- **`down`** keeps the databases. **`down -v`** also deletes the Postgres and Airflow volumes, so the metadata is lost.
- **`rm -rf`** deletes the local bucket. Landing files are chmod 444, so run `chmod -R u+w` first.
- **A lock left by a killed run** is taken over automatically after 12 h. To look at it sooner, use the pipeline CLI on the compose network:
  ```bash
  docker run --rm --network pi-airflow-tasks -e PI_DATABASE_URL=… precursor-pipeline:latest precursor-ingest lock status
  ```

## 8. Verified runs (laptop stacks, then the GCP VM)

### 8.1 Ingestion → silver (2026-10-21, real CMS downloads, 18 zips, 15 vintages)
| Run | Input | Result |
|---|---|---|
| A backfill | 14 zips (2021-07 → 2026-07) | 3.1 min. 14 downloaded; 91 files selected (13 × 7) and 7 `duplicate_vintage` (October). cp1252 only before 2023-05; blank rows only before 2024-07. `stale_refresh` only for 2025-09. 104 silver partitions plus ledgers, universe, QM inventory and Checkpoint 2–4 reports |
| B monthly | + 2026-08-06, 2026-08-26, 2026-10-08 current | 3 downloaded and 14 skipped. 2026-07 Provider Info **reloaded + `revised_after_publication`**. 2026-09 ingested (version-suffix fix). **Silver exit 2, not retried:** 5 new CMS columns (issue #10) |
| B2 | same, after the column-map fix | config hash changed, so all 120 silver partitions rebuilt; 64 s |
| C monthly | + 2026-10-08 archive | archive beats current, so 2026-09 bronze reloaded (7) and only 2026-09 silver rebuilt (8); 53 s |
| D rerun | same | no-op: 18 skipped; bronze and silver Parquet byte-identical |
| E negative | a bogus entry id | `discover_download` exit 3 on attempt 1 (no retry); downstream upstream_failed; lock released. The run showed `success`, which led to the teardown fix; after it, the run is **failed** |
| F | `stop_after=bronze` | silver skipped, lock released, run success |
| G (hardened stack) | + 2024-06-26 | 1 downloaded and 18 skipped; result passing reads every output line; 1 mapped task; bronze 7 loaded; silver 8 built; 54 s |
| Isolation check | — | a task container (network `pi-airflow-tasks`) reaches Postgres and data.cms.gov, but **not** the API server, the scheduler or `docker-proxy`; only the scheduler reaches the Docker API |
| H (from the repo branch) | + 2022-01-27 | committed code and branch-built images: 1 downloaded and 19 skipped; 1 mapped task; bronze 7; silver 8; 63 s; 17 vintages in total |

Disk: about 4.4 GB of data (4.2 GB extracted CSVs), plus images (pipeline about 0.9 GB, airflow about 2.2 GB).

### 8.2 Download → gold (2026-10-27, real CMS downloads, 23 zips, 20 vintages)
To reproduce these runs step by step: [`airflow-e2e-simulation.md`](airflow-e2e-simulation.md).
- **Setup:** clean slate (new `.env` from `.env.example`, empty data folder, fresh databases); images built from the branch (`bd1e68b`); production configs (`configs/splits.yaml`, `required_labels: [g12, g6]`).
- **Sample:** the 8.1 sample plus 2023-01 (`spine_start`, the first training month), 2023-09 and 2024-09 (calibration months). At V = 2026-09, every split of every label is non-empty.
- **Checks after each run:** Airflow task states and tries, `precursor_meta`, the asset events, and every gold file against silver:
  - spine = silver's facility universe for t ≥ 2023-01;
  - every feature and dataset partition holds exactly the spine's rows of its month;
  - split months match the windows computed by hand;
  - `score` rows = `immature` rows;
  - Δ features are null exactly where t−6 / t−12 is unpublished.

| Run | Input | Result |
|---|---|---|
| A backfill | 14 zips (2021-07 → 2025-09) | 107 s, run **failed** as intended. Ingestion, bronze (91 loaded) and silver (91 built, plus calibration reports) green. **Gold exit 2 on its first try, not retried:** V = 2025-09 is `stale_refresh`, so labels are measured from 2025-07, and g12's training window ends before `spine_start` (*"no training month for the required labels g12"*). Nothing published, no `cms_nh_gold` event, lock released, run manifest with exit 2 |
| B monthly | + 2025-10, 2025-12, 2026-02, 2026-06, 2026-07 | 74 s. 5 downloaded and 14 skipped; bronze and silver 35 built, 91 skipped. **Gold published** at V = 2026-07 in 9 s: 207,368 rows × 14 months, 5 feature families + the dataset (107 columns). Base rates y_g12 26.7%, y_g6 15.2% (full archive: 27.0%, 15.4%). Manifest `git_commit` = the image's full SHA |
| C monthly | + 2026-08-06, 2026-08-26, 2026-10-08 current | 54 s. 2026-07 Provider Info **reloaded + `revised_after_publication`**; 2026-08 and 2026-09 (current zip) added; silver 15 built, 125 skipped. Gold republished at V = 2026-09: 236,748 rows × 16 months, all 5 splits non-empty for g12, g6 and pen12 |
| D monthly | + 2026-10-08 archive | 54 s. Archive beats current: 2026-09 bronze reloaded (7), silver 7 rebuilt; the gold manifest's 2026-09 sources point at the archive zip. Same content, so all 98 gold files are byte-identical to C's (same `dataset_version`) |
| E rerun | same as D | 56 s. 23 zips skipped, 0 mapped tasks; bronze and silver skipped all 140 (307 Parquet files byte-identical); gold rebuilt **byte-identical** (98/98 sha256) |
| F | `stop_after=silver` | 37 s, run success: `build_gold` skipped, lock released, `gold/_current.json` unchanged |
| G negative | a bogus entry id | 19 s, run **failed**: `discover_download` exit 3, not retried; every later task `upstream_failed`, gold included; lock released; gold unchanged |

**Peak memory per task** (`docker stats` every 2 s):
- gold: 1.95–2.17 GB;
- bronze: 2.28 GB (backfill);
- silver: 1.2–1.7 GB.

Gold's peak scales with rows; on the full archive, see `../AIRFLOW_PIPELINE.md` §9.1.

**Disk:** about 7.3 GB of data, of which 287 MB is gold.

### 8.3 Alerts (2026-10-27, `feat/pipeline-alerts`, real CMS downloads, the 19 zips of 8.2's run B)
- **Setup:** clean slate; images built from `ae66fd3` plus the uncommitted alert changes; email to one Gmail recipient over `smtp.gmail.com:587`; Docker Desktop at 5.8 GB (the Mac has 8 GB).
- **Count:** `alert sent` lines in the task logs and the dag-processor logs; the emails arrived in the inbox.

| Run | Input | Result | Alerts |
|---|---|---|---|
| G negative | a bogus entry id | 21 s, run **failed**: `discover_download` exit 3, every later task `upstream_failed`, lock released. The DAG callback ran once | **1**: `[cms_nh_pipeline] run failed: ingestion.discover_download` |
| F `stop_after=silver` | 19 zips, backfill | ≈ 6 min, success: 19 downloaded, gold skipped. Only `info` anomalies; `anomalies: 0 at error or above (new)` | **0** |
| H forced anomaly | same, `stop_after=silver`; before it, one `duplicate_vintage` inventory row (`NH_CitationDescriptions_Oct2021.csv`, 2021-10-27 zip) got `vintage_month = null` | 40 s, success; resolve recorded `no_vintage` (error), the row became `unresolved`; `anomalies: 1 at error or above (new)` | **1**: `[cms_nh_pipeline] 1 new error anomaly` |
| I repeat | same as H, row still broken | success; `no_vintage` recorded again; `anomalies: 0 at error or above (new)` | **0** (not new) |
| B clean | the row restored; 19 zips, full run | 60 s, success: gold published, 207,368 rows (as in 8.2's B); the row back to `duplicate_vintage` | **0** |

Not forced in the stack: a failed `release_lock` (hard to make fail through the DAG; covered by `tests/dags/test_alerts.py`), exit 137 and the gold timeout (covered by `tests/dags`).

### 8.4 On the GCP VM: the smoke test (T23, 2026-11-20)
Release `5697619` on `pi-airflow` (e2-standard-4, 16 GB), written to the trial prefix `trial-2026-11-20` through
`/etc/precursor/overrides.env` (`infra/vm/README.md`, "Deploys"). Everything below ran on the VM.

| Step | Result |
|---|---|
| Deploy workflow (VM stopped) | `0f7ae6a` refused (older than the floor, L11); `ee3948d` refused (no images); `d467b7d` skipped (already the pointer); the default run set `pi-release` to `5697619` |
| Boot | the startup script ready 45 s after the start; `5697619` deployed ~3.5 min after the start (two image pulls, `airflow db migrate`); the idle-shutdown timer active; all three DAGs paused |
| Trial run (`mode=backfill`, zips 2023-05-30, 2024-03-28, 2026-10-08) | success in **3 min 25 s**, every task on try 1 (three `extract_inventory` ~55 s each, in parallel; `load_bronze` 31 s, `build_silver` 28 s, `build_gold` 26 s). Gold V 2026-09: 3 months, **44,614 rows**, the same as the laptop's run `t13-2` of these three zips (2026-11-06, as `sa-pipeline`; its trial prefix since deleted, so it can't be re-checked). Only the trial prefix was written; 8 anomalies, all `info` |
| Peaks (`docker stats` every 5 s) | host: at most 3.0 GiB used, at least 12.6 GiB available; the largest task container 1.4 GiB (about 2 CPUs); scheduler 549 MiB, triggerer 428, dag-processor 355, apiserver 230, Postgres 86 |
| Forced failure (a bogus entry id) | `discover_download` exit 3, not retried; every later task `upstream_failed`; `release_lock` success; **one** failure email |
| `sudo pi-down` | both databases dumped within ~4 s (MD5s match the bucket's); the VM TERMINATED ~2.5 min after the command; the shutdown backstop's pair 32 s later |
| Restore (`infra/vm/README.md`, "Restore") | **110 s**; the run history and every `precursor_meta` count back as before the dump. The fresh Postgres ran this release's `init-db.sh`, so its `pg_hba` has three lines (`pi_meta`, `mlflow`, reject) |
| Stop from outside (`gcloud compute instances stop`) | the shutdown backstop uploaded a full pair 33 s after the request; TERMINATED after 65 s |

Both emails arrived: `… runs on a trial prefix` (from `pi-deploy`) and `[cms_nh_pipeline] run failed:
ingestion.discover_download`. Afterwards: the override removed (the stack is back on the bucket root), the DAGs left
paused, the trial prefix deleted; `precursor_meta` still holds the trial's records until T24 resets it.

### 8.5 On the GCP VM: the first full backfill (T25, 2026-11-20/21)
`mode=backfill` node by node (`stop_after`), into the bucket root owned by the VM's fresh database (T24), with
`cms_nh_release_check` and `cms_nh_ml` paused. Each checkpoint was compared with the official run `p0_backfill_1`
(`ml-dev/`, the laptop stack, 2026-11-11). Releases `5697619`, then `8ed727c` (#90) for gold.

| Run | Result (laptop) | Compared with the official run |
|---|---|---|
| `t25-ingestion` | **24.0 min** (51): 69 zips downloaded in 138 s (366), extracted 3 at a time in 21.0 min (45), at most 76 s per zip | `01_inventory.csv` identical (1,504 rows, every zip's sha256: CMS changed nothing since Nov 11); the summary has the same 393 lines |
| `t25-bronze` | **10.5 min** (18.6): `load_bronze` 575 s | `bronze_files`: 441 of 441 content hashes equal |
| `t25-silver` | **9.4 min** (15.4): `build_silver` 400 s, `validate_silver` 103 s | `silver_partitions`: 504 of 504 content hashes equal; Checkpoints 2–4 identical; the validation stats differ only in 295 standard deviations, at most 1.2e-15 relative (amd64 vs arm64 float summation) |
| `t25-gold` (e2-standard-4, 10g) | **failed**: `build_gold` OOM-killed after 324 s (exit 137, the kernel's memory cgroup, 10.46 GB anonymous memory) | — |
| `t25-gold-2` (e2-highmem-4, 20g, #90) | **11.2 min**: `build_gold` 356 s (15.2 min on the laptop, from the CLI), `validate_gold` 12 s | gold V 2026-10, v_labels 2026-10, **52 months, 775,400 rows × 148 columns**: all 83 non-float columns identical, 64 of 65 float columns bit-identical, `fine_dollars_24m` within 2.2e-16 relative, which is all that changes `dataset_version` (`50b5a48bd0259da9` vs `3f9bac9367ae18ec`) |

The failure email arrived (`[cms_nh_pipeline] run failed: gold.build_gold`). The laptop driving the runs slept after
the first one; the VM's idle shutdown then stopped it 78 minutes after the last SSH session, dumping first, and the
runs went on after a restart. Memory peaks per node are in `AIRFLOW_PIPELINE.md` §9.1.
