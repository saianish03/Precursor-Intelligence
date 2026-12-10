# infra/terraform/

One project, `precursor-intel-mlops`, one environment: `envs/prod`. The reusable pieces are in `modules/`:

| Module | Contents |
|---|---|
| `gcs` | A bucket: versioning, uniform access, public access blocked, optional expiry under given prefixes or for the whole bucket, `prevent_destroy` |
| `wif` | The GitHub workload identity pool, and the `sa-tf-plan` / `sa-tf-apply` accounts with their bindings ("Which workflow can act as which account") |
| `artifact_registry` | The Docker repository: immutable tags, keep the 5 newest versions and every `main-<sha>` version (main's releases, tagged by CD), delete the rest after 7 days (untagged too), `prevent_destroy` |

`bigquery`, `cloud_run_job`, `cloud_run_service` and `composer` are still empty placeholders.

`infra/vm/` holds the scripts and systemd units that run on the VM itself (deploys, Postgres backup and restore, the
idle shutdown).

`envs/prod` creates:
- the data, DVC, state, backups and MLflow buckets (the last holds the MLflow server's artifacts, no expiry). The
  data bucket deletes every version under `quarantine/`, `tmp/` and `gold/_staging/` (and the same under `ml-dev/`)
  30 days after it was written; everywhere else old versions are kept, never expired;
- `sa-pipeline` (the VM's identity) and its access: the data bucket, upload only on the backups bucket (never read, list,
  overwrite or delete), objects in the MLflow bucket, pull from the image repository, read on each VM secret, and writing logs and metrics;
- the BigQuery dataset `precursorintelligence_scores` with its three monthly-partitioned score tables (schemas in
  `configs/bigquery/`; every query must filter on `score_month`), which `sa-pipeline` loads (`bigquery.dataEditor` on
  the dataset, `bigquery.jobUser` on the project);
- the BigQuery dataset `precursorintelligence_meta`, the read-only copy of the VM's metadata store that
  `mirror-metadata` replaces at the end of each DAG run (`sa-pipeline`: `bigquery.dataEditor` on the dataset; the
  tables are the mirror's, not Terraform's);
- the image repository `precursor` and `sa-deployer`, which only CD's runs on `dev` or `main` can act as (it pushes);
- `sa-release`, only the Deploy workflow's runs on those branches ("Which workflow can act as which account"): sets `pi-release` on the VM (the custom role `piReleasePointer`
  on that instance, actAs `sa-pipeline`; "sa-release's role on the VM"), reads the image repository and compute settings;
- `sa-llm-eval`, only the LLM eval workflow's runs on those branches: calls Vertex AI's models (`roles/aiplatform.user`
  on the project) to run an agent's golden set (docs/AGENTS_PLAN.md J3), and nothing else;
- nine empty Secret Manager secrets for the VM (values are added by hand, never by Terraform);
- the VM network: `pi-vpc`, `pi-subnet` with Private Google Access, Cloud NAT, and SSH from IAP as the only
  inbound rule;
- the VM `pi-airflow` (e2-highmem-4, 4 vCPU and 32 GB, Debian 12, Shielded VM, OS Login, no external IP, runs as `sa-pipeline`) and its
  Postgres data disk `pi-airflow-pgdata` (section "The VM");
- the API (`docs/AGENTS_PLAN.md` L1-L3, section "The API: first apply"): `sa-api`; the cache bucket
  `precursor-intel-mlops-agents-cache` (no versioning, every object deleted after 45 days); the accounts bucket
  `precursor-intel-mlops-accounts` (password sign-in; no lifecycle rule, no versioning, and a whole-bucket IAM policy:
  only `sa-api` reads objects, and project Viewers can't list them); the empty secret
  `api-email-allowlist`; and, once `api_image_tag` is set, the Cloud Run service `precursor-api`, open to `allUsers`
  because FastAPI checks sign-in (ADR 0001); `sa-api-deployer`, only the Deploy API workflow's runs on `dev` and `main`
  (`deploy-api.yml`, L9): `run.developer` on that one service, actAs `sa-api`, and read on the image repository;
- the agents' log-based metrics, four alerts and the "Agents" dashboard, plus the API's two (an access request, and
  an email the app couldn't send) (`observability.tf`; section "The agents'
  metrics and alerts");
- the agents' calls in BigQuery (`agents_logs.tf`; section "The agents' calls in BigQuery"): the dataset
  `precursorintelligence_agents`, the log sink `agents-llm-calls` that exports every `llm_call` line into it, and,
  once `agents_llm_calls_view` is set, the view `llm_calls`;
- the `wif` module.

The data and state buckets, `sa-pipeline`, the CI accounts and one `sa-tf-apply` role were created by hand
before Terraform could manage them (`docs/runbooks/gcp-bootstrap.md`); `imports.tf` adopts them so nothing is
recreated.

## The API: first apply
`precursor-api` (FastAPI, the agents and the React app, in one image: `docker/backend.Dockerfile`) runs as `sa-api`,
which may do only this:

| Grant | On | Why |
|---|---|---|
| `storage.objectViewer`, condition `resource.name` starts with `.../objects/agents/` | the data bucket | the evidence and the corpus, read by exact name from `_current.json` (the condition can't cover `objects.list`, which the API never calls) |
| `storage.legacyBucketReader` | the data bucket | gcsfs's `storage.buckets.get` first, as for `sa-pipeline`; it also lets `sa-api` list object names |
| `storage.objectUser`, `storage.legacyBucketReader` | the cache bucket | the answer cache (D1) and the daily counter (D3); no other workload writes it |
| `aiplatform.user`, `logging.logWriter`, `cloudtrace.agent` | the project | Vertex AI, the JSON log lines, the traces |
| `secretmanager.secretAccessor` | `api-email-allowlist` | `PI_API_EMAIL_ALLOWLIST` |

Cloud Run can't create a service before its image exists, and a revision whose secret has no version fails. So the
service is behind `var.api_image_tag` (null: no service), and it came up in two merges. Both are done: the service
has existed since #174 (2026-12-02); the steps stay here for a rebuild in a new project.
1. **The first merge** (#133 for L1-L3, #147 for L9; any time): `sa-api`, its grants, the cache bucket and the empty
   secret; and `sa-api-deployer` with its workload identity binding (`deploy-api.yml` on `dev` and `main` only),
   actAs on `sa-api` and read on the image repository. It needs no new API.
2. **By hand, before the second merge** (project owner or an Editor):
   - `run.googleapis.com` and `aiplatform.googleapis.com` enabled (L4, `gcp-bootstrap.md` step 1);
   - the allowlist's value added (`gcp-bootstrap.md`, "Secret values");
   - the repository variable `GOOGLE_OAUTH_CLIENT_ID` set to the OAuth client ID (Nishanth or another repo admin, once
     the client exists; `docs/runbooks/agents.md`, section 1), so CD bakes it into the React build;
   - CD has pushed an `api:<sha>` image (L8) from a merge after that variable was set, checked with
     `gcloud artifacts docker images list us-central1-docker.pkg.dev/precursor-intel-mlops/precursor/api --include-tags`.
3. **A one-line PR** sets the defaults of `api_image_tag` (that sha) and `api_oauth_client_id` (the OAuth client ID,
   not a secret) in `variables.tf` (#174). Its plan adds three resources: the service, its `allUsers` invoker binding
   (`api_public`) and `sa-api-deployer`'s `roles/run.developer` on it (`api_deployer`); the only change is the
   "Agents" dashboard's known drift, which every apply shows. The merge creates the service, all traffic on the
   latest revision. Check `curl <api_url>/api/v1/health`. `api_url` (the service's `uri`) is the hash-style URL
   (`https://precursor-api-<hash>-uc.a.run.app`); Cloud Run also serves the project-number URL
   `https://precursor-api-852874974077.us-central1.run.app`, and that one is the JavaScript origin registered on the
   OAuth client, so sign in there: from the hash URL or a `sha-<12>---` revision URL, Google refuses the origin.

After that, `deploy-api.yml` (L9) owns the image and the traffic (on `dev` CD calls it after each merge while
`API_AUTO_DEPLOY` is `true`: `docs/runbooks/agents.md` §1): Terraform ignores
`template[0].containers[0].image`, `traffic`, `client` and `client_version`, so an apply never puts an older image
back or moves traffic. `api_image_tag` stays as it is; changing it does nothing. Everything else on the service
(scaling, resources, environment variables, the probe) is still Terraform's, and changing it makes a new revision with
the image that's running. That revision gets traffic only if the service's traffic is on "latest", so L9 should end
with `gcloud run services update-traffic precursor-api --to-latest`, not pin a named revision. It does
(`docs/runbooks/agents.md`). Terraform also ignores the template's `annotations` and `labels`, where `gcloud run
deploy` stamps `client.knative.dev/*` keys (the nonce label). It does not ignore `template[0].revision`: L9 lets Cloud
Run name each revision and tags it in a separate `update-traffic` call, so the template carries no name. A name there
would show up as a plan diff whose apply makes a new revision of the running image; had Terraform ignored the field,
its next template change would fail with a 409 instead (provider issue #17218).

## The app's domain

`https://precursor.site` (and `www.precursor.site`) reach `precursor-api` through Cloud Run domain mappings
(`google_cloud_run_domain_mapping.api`, names in `var.api_domains`). The domain was bought at IONOS on 2026-12-05.
Cloud Run issues and renews the certificate, so IONOS's own SSL certificate isn't used. Domain mappings are a Cloud
Run preview feature; a global load balancer is the production-grade option if it's ever needed.

1. **Ownership (once, by hand).** `precursor.site` is a verified Domain property in Google Search Console (DNS TXT
   record at IONOS; keep it). `sa-tf-apply` is added there as an Owner: only a verified owner may create a mapping,
   so without it the apply fails.
2. **The mapping (Terraform).** The merge that adds a name creates its mapping. `terraform output api_domain_records`
   then lists the records Google asks for.
3. **DNS (by hand, at IONOS).** For `@`: delete IONOS's default A and AAAA records, then add the 4 A and 4 AAAA
   records from the output. For `www`: a CNAME to `ghs.googlehosted.com.`. No forwarding or IONOS website on the
   domain.
4. **The certificate** is issued once DNS resolves to Google: from about 15 minutes to 24 hours. Until then the
   mapping shows as pending and `https://precursor.site` fails the TLS handshake.
5. **Sign-in.** Each name is also a JavaScript origin on the OAuth client `precursor-web` (gcp-bootstrap.md), added
   by hand. Without it the page loads but Google refuses to show the sign-in button there. `precursor.site` is also an
   Authorized domain on the consent screen (Google Auth Platform → Branding), as Google expects for the origins'
   domain; the console accepts it because it's verified in Search Console.
6. **Keep the domain.** Those origins can ask Google for sign-in tokens that the API accepts, so whoever controls
   `precursor.site` could collect them. The IONOS account has two-factor sign-in and auto-renew on. If the domain is
   ever given up, first remove both origins from the OAuth client, then remove the names from `var.api_domains`.

## The VM
- **What Terraform builds:** the machine only. A 30 GB boot disk, plus a 10 GB data disk for Postgres that outlives the
  VM (`prevent_destroy`). The startup script (`infra/vm/startup.sh`) installs Docker and the files of `infra/vm/` at
  every boot. What runs on it is the release that the instance metadata `pi-release` names: `pi-deploy` deploys it at
  boot and whenever it changes (`infra/vm/README.md` "Deploys"); the Deploy workflow (T22) sets it. Terraform
  ignores that pointer and new Debian images, so neither ever replaces the VM. CI refuses any replacement anyway.
- **Created running:** the apply that creates it starts it. It costs about $0.19 an hour ($4.50 a day); a stopped VM
  costs only its disks (about $4 a month). Details: "Cost of the VM" below. The idle shutdown (T21) stops it after an hour with no run and no SSH
  connection; stop it yourself with `sudo pi-down` when you're done (`infra/vm/README.md`, "Up and down").
  ```bash
  gcloud compute instances start pi-airflow --zone us-central1-a
  gcloud compute ssh pi-airflow --zone us-central1-a --tunnel-through-iap
  ```
- **An apply never stops it:** a change to the machine type, service account, scopes or Shielded VM settings fails while
  the VM runs. Stop the VM and re-run the apply job. Metadata changes (the files in `infra/vm/`) apply while it runs and
  take effect at the next boot.
- **Re-running the startup script** (`sudo google_metadata_script_runner startup`) after a change to the Docker pins
  restarts Docker and everything in it: do it only when nothing is running.
- **Until the first deploy,** every stop logs a failed `pi-pg-backup` ("no running postgres container") and the idle
  shutdown emails that it stops without a backup. That is expected: there is no database yet.
- **Check it after a change** (on the VM):
  ```bash
  sudo journalctl -u google-startup-scripts.service -b | grep pi-startup   # contains "pi-startup: ready: ..."
  findmnt /mnt/disks/pgdata && sudo ls -ld /mnt/disks/pgdata/data
  systemctl show docker -p RequiresMountsFor
  sudo docker info --format '{{.ServerVersion}} {{.SecurityOptions}}' && docker compose version   # 28.5.2, apparmor
  systemctl is-enabled pi-pg-backup && systemctl is-active pi-pg-backup
  systemctl is-active pi-deploy && sudo pi-deploy status             # the watcher, and what it deployed
  systemctl list-timers pi-idle-shutdown.timer                       # the idle shutdown's next check
  sudo journalctl --list-boots | tail -3                             # the journal survives reboots
  apt-config dump APT::Periodic::Unattended-Upgrade                  # "1": Debian security updates in place
  systemctl is-enabled apt-daily-upgrade.timer
  sudo true && echo sudo-ok                                          # OS Login gives you sudo (roles/compute.osAdminLogin)
  ```
  The next CI plan after the apply must show no changes for the instance and the disk.
- **When SSH fails:** the startup script also logs to the serial console:
  `gcloud compute instances get-serial-port-output pi-airflow --zone us-central1-a | grep pi-startup`.

## Cost of the VM (e2-highmem-4, us-central1, list prices checked 2026-11-21)
On-demand list prices, before the $300 trial credit; E2 machines get no sustained-use discount. Check the
[pricing calculator](https://cloud.google.com/products/calculator) or the billing report for exact figures.

| Part | Price | Charged |
|---|---|---|
| Machine (4 vCPU, 32 GB) | **$0.1808/h** ([general-purpose pricing](https://cloud.google.com/products/compute/pricing/general-purpose)); e2-standard-4 was $0.1340/h | only while the VM runs |
| Cloud NAT, per VM | $0.0014/h ([Cloud NAT pricing](https://cloud.google.com/nat/pricing)) | while the VM uses it |
| Cloud NAT data | $0.045 per GiB | CMS downloads only: ≈ 38 MB a month, 2.6 GB for a full backfill (images come from Artifact Registry over Private Google Access, not NAT) |
| Disks: 30 GB boot + 10 GB Postgres, pd-balanced | ≈ $0.10 per GB-month, ≈ **$4 a month** ([disk pricing](https://cloud.google.com/compute/disks-image-pricing)) | always, also while stopped |
| NAT external IP (`AUTO_ONLY`) | ≈ $0.005/h | while the VM runs; $0–3.65 a month if Google keeps the IP while it is stopped (the billing report shows which) |

**Running: ≈ $0.187 an hour** (the machine $0.1808, the NAT $0.0014 and its IP $0.005; the e2-standard-4 was ≈ $0.140). **Stopped: ≈ $4 a month.**

| Situation | Running hours a month | Cost a month (e2-standard-4) |
|---|---|---|
| Stopped all month | 0 | **≈ $4** (up to ≈ $7.65 with a held NAT IP) |
| Production: one CMS release a month. **A person starts the VM on the release day** (e.g. 2026-12-02), since nothing starts it automatically: the hourly release check runs only while the VM is up. Then a ~1–1.5 h run (the new zip, silver, a full gold rebuild, the ML retrain and scores) and the idle shutdown's ~1–1.5 h. Keeping the VM up to wait for a release is the last row | 2–3 | **≈ $4.40–4.60** ($4.30–4.40) |
| Development or demo weeks (VM sessions of 2–4 h on about 10 days) | 20–40 | **≈ $7.75–11.50** ($6.80–9.60) |
| A heavy month (debugging, several backfills) | 100 | **≈ $22.70** ($18) |
| One extra full backfill | ≈ 1 | **+ ≈ $0.30** (with 2.6 GB through NAT) |
| **Edge: left running a day / a week** (an open SSH session, `pi-deploy pause` left on; a hung run now ends within 8 h, L5) | 24 / 168 | **+ ≈ $4.50 / + ≈ $31.50** on top of the month's other rows |
| **Edge: left running all month** | 730 | **≈ $141** ($106) |

- **The upgrade (T25, #90) adds $0.047 per running hour:** about $1–2 in a normal month, $34 only if the VM ran all
  month.
- **What stops the edge cases:** the idle shutdown (about 70–85 minutes after the last session), the time limits on
  every task and run (L5: a pipeline run stops after at most 8 h), the 6-hour reminder for a forgotten pause, the
  6-hour email for a run that keeps the VM up, and the project budget alerts. An open SSH session keeps the VM up:
  close it when done.
- **Around the VM, the same in every situation:** GCS ≈ 52 GB (root + `ml-dev/`) ≈ $1; Artifact Registry (≤ 5 releases
  of three images; the MLflow image is about the pipeline image's size) ≈ $1.5–2.5, plus ≈ $0.30–0.50 for each kept
  `main` release (the `main-` rule keeps them until it is dropped); Secret Manager (9 secrets)
  ≈ $0.55; backups cents; together ≈ $3–5 a month.
- **Not used:** Spot VMs (about half price) can be stopped mid-run; committed-use discounts need a 1- or 3-year term.

## The agents' metrics and alerts (C4)

`envs/prod/observability.tf` turns the agents' JSON log lines (C2, `agents/logline.py`) from Cloud Run service
`precursor-api` into Cloud Monitoring metrics. It matches the service by name, so the metrics exist before the service
does and count from its first line (never lines written before the metric was created).

| Metric (`logging.googleapis.com/user/…`) | From | Labels |
|---|---|---|
| `agents/llm_calls` | every `llm_call` line | agent, model |
| `agents/llm_call_errors` | `llm_call` lines with an error (severity `WARNING`) | agent, model |
| `agents/runs` | every `agent_run` line; fallbacks are `outcome="fallback"` | agent, outcome |
| `agents/cost_usd` | `cost_usd` of each `llm_call` line (a distribution; its sum is the spend) | agent, model |

The "Agents" dashboard shows calls, failed calls, runs by outcome and cost per day, and the hourly fallback rate.

These count only `precursor-api`'s request runs. L11's pre-build runs on the VM or as a Cloud Run job (decision 7),
so its cost and fallbacks aren't on the dashboard or in the spend alert, the same way D3 leaves the pre-build out of
the users' daily cap. "Cost per day" is the API's spend, not the project's total.

| Alert | Fires when | Variables |
|---|---|---|
| Fallback rate | over 5% of the last hour's runs that reached the model (answered, fallback or error) fell back, **and** there were at least 20 such runs | `fallback_alert_rate`, `fallback_alert_min_runs` |
| Daily spend | the last 24 hours' cost estimate is over 75% of the daily budget ($7.50 of $10) | `agents_daily_budget_usd`, `spend_alert_fraction` |
| Runs with no answer | any run in the last hour ended with `outcome="error"` (a failed fallback, a data error, the counter's storage down, a bug); not part of the fallback rate | none |
| Users refused | any run in the last hour was `capped` (a 429): the daily run cap or the spend stop was reached | none |

**Why a minimum of 20 runs.** With little traffic a single fallback is a big percentage: one fallback in 4 runs is
25%, five times the threshold, though nothing is wrong. Requiring 20 runs in the hour means at least two fallbacks
before the rate can pass 5%.

**Why 75% of the budget.** D3's spend stop (`cost_control.daily_spend_stop_usd` in `configs/agents_runtime.yaml`)
already refuses runs at $10, so an alert at $10 would only report that the API is answering 429. At $7.50 someone hears
first. `agents_daily_budget_usd` must equal the YAML value (`tests/agents/test_observability_tf.py` checks). The
alert's 24 hours roll, while D3's counter resets at midnight UTC, so they don't line up exactly: spend split across two
UTC days can fire the alert without either day reaching the stop.

**Where alerts go.** `alert_notification_channels` lists the team's five email channels, the ones the `pi-vertex`
budget uses, so every alert emails the team and opens an incident in the console (Monitoring > Alerting). The channels
are made by hand in the console (addresses stay out of this repository); to add or remove someone, change the list of
IDs, `projects/precursor-intel-mlops/notificationChannels/<id>` (`docs/runbooks/gcp-bootstrap.md` says how to list
them without printing an address).

**Checking that the alerts fire.** Run this right after apply, before `precursor-api` has real traffic: a
log-based metric keeps what it counted, so the fake lines stay in the dashboard's totals (cost per day, runs by
outcome, the fallback rate), not only under agent `c4-test`; with no real traffic yet, the spike is clearly the test.
The test-fire emails the whole team, so say so first. These lines look like `precursor-api`'s to the metrics; agent
`c4-test` keeps them apart on the dashboard. 19 answered runs and 2 fallbacks (21 runs, 9.5%) open the fallback alert
within a few minutes; one $1.60 call opens the spend alert. Both close on their own (after 1 hour and 24 hours).

```bash
res=(--project=precursor-intel-mlops
     --monitored-resource-type=cloud_run_revision
     --monitored-resource-labels=project_id=precursor-intel-mlops,location=us-central1,service_name=precursor-api,revision_name=c4-test,configuration_name=precursor-api)
for outcome in $(printf 'answered %.0s' {1..19}) fallback fallback; do
  gcloud logging write c4-test "{\"event\":\"agent_run\",\"agent\":\"c4-test\",\"outcome\":\"$outcome\"}" \
    --payload-type=json "${res[@]}"
done
gcloud logging write c4-test '{"event":"llm_call","agent":"c4-test","model":"c4-test","cost_usd":1.6}' \
  --payload-type=json "${res[@]}"
```

## The ML model's metrics and alerts

`envs/prod/ml_observability.tf` alerts on and charts the gauges each `cms_nh_ml` run on the VM writes to Cloud
Monitoring (`src/precursorintelligence/monitoring/metrics.py`). The task containers log to local Docker files, not to
Cloud Logging, so a run writes its points through the Monitoring API itself, as `sa-pipeline` (`pipeline_runtime`
grants `roles/monitoring.metricWriter`). The metric descriptors are Terraform's, so the alerts exist before the first
point does.

| Metric (`custom.googleapis.com/precursor/ml/…`) | Written by | Labels | Value |
|---|---|---|---|
| `drift_flags` | `monitor` | `kind`: drift, skew, regime, stale_champion, score_drift, performance | the run's flags of that kind (0 for the kinds it didn't raise) |
| `retrain_triggered` | `decide` (RETRAIN or RETUNE), `monitor` (a re-tune request) | `path`: RETRAIN, RETUNE, retune_requested | 1 |
| `test_pr_auc` | `monitor`, on a run that trained and evaluated a model | none | that model's test PR-AUC |

| Alert | Fires when |
|---|---|
| ML: drift or decay flagged | a run raised a `drift`, `score_drift` or `performance` flag: the flags that request a re-tune (skew, regime and stale-champion flags only go in the run's email, as before) |
| ML: retraining triggered | a run chose RETRAIN or RETUNE, or monitor requested a re-tune |

Both email the team (`alert_notification_channels`, as above), on top of the run's own email (`notify`). The "ML
model" dashboard shows the flags by kind, retraining by path and each evaluated model's test PR-AUC, one point per run.

**When metrics are written.** Only with `PI_ML_METRICS_PROJECT` set, which `docker-compose.vm.yaml` does for the VM's
stack. A laptop stack and the tests write nothing, and a trial prefix's env file sets it empty (`infra/vm/pi-deploy`,
like `PI_BIGQUERY_DATASET`), so a smoke test never alerts the team. A failed write is one warning in the task's log,
never a failed run. The switch is an environment variable, not a `configs/ml.yaml` setting, because that file is part
of the recipe hash: changing it would make the next run retrain.

**Checking that the alerts fire.** A `mode=retune` run fires "ML: retraining triggered" through `decide` (a re-tune
runs no `monitor`); a `mode=retrain` run also writes the flags and the PR-AUC. Both email the whole team, so say so
first.

## The agents' calls in BigQuery (L5)

`envs/prod/agents_logs.tf` exports every `llm_call` line (one per model call, C2) from `precursor-api` to BigQuery, so
the calls can be queried with SQL; the C4 metrics only count them. It uses the C4 service filter, so it exports only
`precursor-api`'s lines, and only those written after the sink exists. `agent_run` lines aren't exported.

| What | Details |
|---|---|
| Dataset `precursorintelligence_agents` | us-central1, like the score datasets. Its own dataset, because only the sink writes it and its daily partitions expire after `agents_logs_retention_days` (90; Cloud Logging keeps the lines 30) |
| Log sink `agents-llm-calls` | filter: `precursor-api`'s Cloud Run stdout lines (`log_id("run.googleapis.com/stdout")`) with `jsonPayload.event="llm_call"`; partitioned tables; its own writer identity (`service-<number>@gcp-sa-logging.iam.gserviceaccount.com`), which has `bigquery.dataEditor` on this dataset and nothing else |
| Table `run_googleapis_com_stdout` | made by the sink, not Terraform, from the first line it exports. A sink names the table after the log (Cloud Run's stdout), not `llm_calls`. Partitioned by day on `timestamp`; the fields are under `jsonPayload` |
| View `llm_calls` | one row per call with the fields of `logline.CallLine` and their types (Cloud Logging stores every JSON number as a double), plus `timestamp`, `severity` and `revision`. `tests/agents/test_agents_logs_tf.py` checks its fields against `CallLine` |

`sa-tf-apply` (`roles/editor`) can create the dataset and set its IAM (BigQuery makes the creator a dataset's OWNER),
as it does for the score datasets. **The sink needs `roles/logging.configWriter`**, which `editor` lacks (it has only
`logging.sinks.get` and `.list`). A project Owner grants it by hand once, before this apply
(`docs/runbooks/gcp-bootstrap.md` step 8); `modules/wif` then manages it with the other `sa-tf-apply` roles.

**Retention of the existing table.** `agents_logs_retention_days` sets the dataset's default partition expiration,
which BigQuery copies into a table only when it creates it. Changing the variable later changes only that default:
`run_googleapis_com_stdout` keeps its old value and the plan shows no change to it. To change the table too:
```bash
bq update --time_partitioning_expiration=$((DAYS * 86400)) precursor-intel-mlops:precursorintelligence_agents.run_googleapis_com_stdout
```

**The view comes second.** BigQuery refuses a view over a table that doesn't exist, and the table exists only once
the sink has exported a line. So:
1. The apply creates the dataset, the sink and its grant (`agents_llm_calls_view` is `false`).
2. One agent call on `precursor-api`; within a few minutes the table appears:
   ```bash
   bq ls precursor-intel-mlops:precursorintelligence_agents          # run_googleapis_com_stdout
   ```
3. A PR sets `agents_llm_calls_view`'s default to `true` in `agents_logs.tf`; its apply creates the view.

The view reads the payload as JSON, so a field that no line has had yet (`error` before the first failed call; the
sink adds a column the first time it sees a field) reads as NULL instead of breaking the view.

**Checking it (L5 is done when a call shows up within minutes).** Make one call, then:

```bash
bq query --use_legacy_sql=false --maximum_bytes_billed=10000000 '
SELECT timestamp, agent, model, phase, input_tokens, output_tokens, cost_usd, latency_ms, error
FROM `precursor-intel-mlops.precursorintelligence_agents.llm_calls`
WHERE timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 1 HOUR)
ORDER BY timestamp DESC
LIMIT 20'
```

Before the view exists, read the table: `jsonPayload.agent`, `jsonPayload.cost_usd`, ... from
`precursorintelligence_agents.run_googleapis_com_stdout`. Always filter on `timestamp`, the partition column, so
the query reads only those days. The C4 test lines written with `gcloud logging write c4-test` (above) go to the log
`c4-test`, which the sink doesn't export: its filter takes only `run.googleapis.com/stdout`, the one table the view
reads. The C4 metrics keep their own filter, so the test lines still count there. The agents runbook
(`docs/runbooks/agents.md`, coming in #147) will link here for these queries.

## When an apply fails

The apply job names a failure it recognizes in a red `::error` annotation (at the top of the run page) and in the
job summary, with the fix. Search for the name below.

**TF-APPLY-NEW-METRIC.** The apply's log ends with:

```
Error: Error creating AlertPolicy: googleapi: Error 400: The following PromQL metric(s) are invalid:  logging_googleapis_com:user_<metric>
```

- **Why:** a log-based metric (`google_logging_metric`) and an alert policy that queries it are created in the same
  apply. Terraform starts the policy as soon as the metric's create call returns (`depends_on`), but Cloud Monitoring
  can take a few seconds to see a new metric, so one policy can be refused while others on the same metric succeed.
  The code is fine, and everything else in the apply was applied.
- **Fix:** re-run the failed job. The re-run's plan holds only what's left, and by then the metric is visible:
  ```bash
  gh run list --workflow terraform.yml --branch dev --limit 3   # the failed run's ID
  gh run rerun <run-id> --failed
  gh run watch <run-id>
  ```
  The annotation prints the command with the run's ID filled in.
- **Seen:** 2026-12-01, the apply of #142 (run 46773675744): 8 of 9 resources were created, and
  `google_monitoring_alert_policy.agents_capped_runs` was refused, though `agents_failed_runs` on the same metric was
  created at the same moment. The re-run (attempt 2) created it: "1 added, 1 changed". The change was the "Agents"
  dashboard: the API rewrites its JSON (it adds `targetAxis`, drops empty `thresholds` and zero positions), so every
  plan shows `google_monitoring_dashboard.agents` as changed (#150's plan did too). That's harmless, until
  `observability.tf` writes the JSON the way the API stores it.

## How changes reach GCP

- Open a pull request that touches `infra/`. CI runs `fmt`, `validate` and `plan` as the read-only account; read
  the plan in the job summary.
- A teammate reviews the plan. Merging into `dev` or `main` runs `apply` as `sa-tf-apply`.
- Do not change these resources in the console, and never run `apply` from a laptop.

## Which workflow can act as which account
The provider maps `attribute.workflow` = the token's subject (with GitHub's permanent owner and repository ids) + `:` +
`job_workflow_ref` (the workflow file and branch that asked for the token), so each CI account is bound to one workflow
file. A compromised action in one workflow can't act as another workflow's account.

| Account | Bound to (on `dev` and `main`) |
|---|---|
| `sa-tf-apply` | `terraform.yml` (`apply_from_workflow`, `modules/wif`) |
| `sa-deployer` | `cd.yml` (`deployer_from_workflow`) |
| `sa-release` | `deploy.yml` (`release_from_workflow`) |
| `sa-llm-eval` | `llm-eval.yml` (`llm_eval_from_workflow`) |
| `sa-api-deployer` | `deploy-api.yml` (`api_deployer_from_workflow`) |
| `sa-tf-plan` | any pull request (read-only; a PR controls its own workflow files anyway) |

**How it got here (#106, 2026-11-22).** Before, each account was bound to the branch subject, so any workflow on `dev`
or `main` could act as any of them. #106 added the workflow bindings and made Terraform forget the branch bindings
(CI refuses deletes). Its apply could not update the provider (below), so an Owner set the mapping with the command
below, and the rerun of the apply found no changes. That login also proved Google accepts the ~155-character value.
Then an Owner removed the branch bindings by hand, one account at a time, waiting 10 minutes after each (IAM takes
minutes to apply a removal). After each wait, a check logged in through the new binding alone:
- `sa-release`: a Deploy run that found the pointer already set;
- `sa-deployer`: a rerun of CD, which found the images and pushed nothing;
- `sa-tf-apply`: a rerun of the apply, which found no changes.

- **CI can't change the provider or the pool:** `sa-tf-apply` has no `iam.workloadIdentityPoolProviders.update`, which
  keeps CI from rewriting its own login. An Owner makes such a change with `gcloud` first, exactly as `modules/wif`
  writes it, and CI's next plan then shows no change. The mapping was set this way:
  `gcloud iam workload-identity-pools providers update-oidc github-repo --workload-identity-pool=github --location=global --project=precursor-intel-mlops --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.workflow=assertion.sub + ':' + assertion.job_workflow_ref"`
- **Never drop `attribute.workflow` from the mapping:** every CI account now logs in through it, Terraform's included,
  so removing it locks CI out until an Owner puts it back.
- **New CI accounts start workflow-bound:** bind them with `module.wif.workflow_principal_set` (as
  `deployer_from_workflow` does), never `subject_prefix`. E.g. the agents plan's `sa-api-deployer` (`deploy-api.yml`,
  L9) and `sa-llm-eval` (`llm-eval.yml`, J3).
- **Renaming `terraform.yml`, `cd.yml`, `deploy.yml` or `deploy-api.yml`,** or moving its login into a reusable workflow (whose file
  `job_workflow_ref` then names), breaks that account's login; for `terraform.yml` CI can't repair it itself. Add the
  new binding in one PR, rename in the next. Calling the bound file itself as a reusable workflow keeps the login: CD's
  `uses: ./.github/workflows/deploy-api.yml` on `dev` still presents `deploy-api.yml@refs/heads/dev`.
- **`main` is untested:** it has never run these workflows, so its bindings are first exercised by the first run there
  (do one before relying on `main`, e.g. for the demo).

## sa-release's role on the VM
The Deploy workflow needs only `compute.instances.setMetadata` on `pi-airflow` (plus actAs `sa-pipeline`, the image
repository and `compute.viewer`). Its only grant there is the custom role `piReleasePointer` (`compute.instances.get` +
`compute.instances.setMetadata`), which Terraform grants on that one instance (`release_pointer`).
- **An Owner creates the role** (`docs/runbooks/gcp-bootstrap.md`, step 7): no CI account has `iam.roles.create`. On a
  new project it must exist before the first apply, or the apply fails on `release_pointer`.
- **Changing its permissions** is also an Owner step (`gcloud iam roles update`); Terraform only grants the role.

**How it got here (#127, 2026-12-01).** Before, `sa-release` had `roles/compute.instanceAdmin.v1` on the VM, which can
also stop or delete it and change its IAM.
1. An Owner created `piReleasePointer`.
2. #127 granted it and made Terraform forget the old grant without deleting it (CI refuses deletes): its apply added
   the binding (1 added, 0 destroyed).
3. An Owner removed the old grant by hand:
   `gcloud compute instances remove-iam-policy-binding pi-airflow --zone=us-central1-a --project=precursor-intel-mlops --member=serviceAccount:sa-release@precursor-intel-mlops.iam.gserviceaccount.com --role=roles/compute.instanceAdmin.v1`
4. 12 minutes later (IAM takes minutes to apply a removal), a Deploy that moved `pi-release` from `eda8ada` to
   `5504c6b` passed its step "Point the VM at it". The audit log shows `sa-release`'s `setMetadata` succeeding with only
   the custom role. (A Deploy that finds the pointer already set wouldn't have proved it.)

Had it failed, the same command with `add-iam-policy-binding` would have put the old grant back. The spent `removed`
block was dropped afterwards.

## Running `plan` locally (read-only)

```bash
gcloud auth application-default login
cd infra/terraform/envs/prod
terraform init
terraform plan -lock=false
```
State lives in `gs://precursor-intel-mlops-tfstate` (prefix `prod`). CI's apply locks it during a run; a local
plan passes `-lock=false` so it never writes to the state bucket.
State and `*.tfvars` are git-ignored; commit `.terraform.lock.hcl`.
