# Deploying Precursor Intelligence

One page from an empty GCP project to a verified deployment: what runs where, the one-time setup, how a change
reaches production, how to check it, and how to roll back. Each step links to the runbook that holds the details.

Project `precursor-intel-mlops`, region `us-central1`, app at **https://precursor.site**.

## 1. What runs where

| Part | Where | What it does |
|---|---|---|
| App (FastAPI + React, the four agents) | Cloud Run `precursor-api`, one image (`docker/backend.Dockerfile`) | Serves the published scores, the facility pages and the agents behind Google sign-in |
| Pipelines (Airflow 3) | VM `pi-airflow` (e2-highmem-4, no external IP) | Release check → data pipeline → gold → ML → agents' evidence, corpus and briefs |
| Model registry | MLflow on the VM, artifacts in `gs://precursor-intel-mlops-mlflow` | `precursor_y_g12`, alias `champion` serves, `challenger` waits for the gates |
| Data and scores | `gs://precursor-intel-mlops-data` (medallion layers, scores), BigQuery `precursorintelligence_scores` | Monthly scores, reasons and chain scores, one partition per `score_month` |
| Agents' model | Vertex AI, `openai/gpt-oss-120b-maas` | The agents' answers, cached in `gs://precursor-intel-mlops-agents-cache` |
| Monitoring | Cloud Monitoring: the ML runs' custom metrics, 7 alert policies, the "ML model" and "Agents" dashboards; the ML DAG's own emails | Alerts to the team's five email channels; access requests also to the shared team inbox |
| CI/CD | GitHub Actions | CI on every PR; on a merge into `dev`, CD builds the images and deploys the API (while `API_AUTO_DEPLOY` is `true`), Terraform applies; the VM deploy is one command |
| Infrastructure | Terraform, `infra/terraform/envs/prod`, applied only by CI | Everything above except the one-time bootstrap |

**Why batch scoring, not an online endpoint:** CMS publishes its nursing-home data once a month, so every score can be
computed when the data lands. The ML DAG scores all ~14,700 homes in one run and publishes them; the API reads the
published month. A per-request model endpoint would recompute the same numbers on every call.

## 2. Prerequisites

- **Tools on a laptop:** `gcloud`, `gh` (signed in to GitHub), `terraform` (only for a read-only `plan`), `uv` 0.13+,
  Docker (only for a local Airflow stack). Cloud Shell has all but `uv`.
- **Access:**
  - GitHub: write access to `saianish03/Precursor-Intelligence` (to run the deploy workflows).
  - GCP: `roles/editor` on the project for day-to-day work. For the VM, an Owner also grants
    `roles/iap.tunnelResourceAccessor` and `roles/iam.serviceAccountTokenCreator` on `sa-pipeline`
    ([gcp-bootstrap.md](runbooks/gcp-bootstrap.md), "People's access to the VM").
  - The one-time setup in section 3 needs a project Owner.
- **gcloud's default project may be another one:** pass `--project precursor-intel-mlops` on every command.

## 3. One-time setup of a fresh project

Done once, by hand, before Terraform and CI can manage the project. The exact commands, in order, are in
[gcp-bootstrap.md](runbooks/gcp-bootstrap.md); this is the checklist.

1. **APIs and budgets:** Compute, Storage, IAM, IAM Credentials, STS, Resource Manager, IAP, BigQuery, Artifact
   Registry, Secret Manager, Billing Budgets, Vertex AI, Cloud Run. Budgets alert only; they never stop spending.
2. **Buckets:** the Terraform state bucket and the data bucket, versioned, public access blocked.
3. **Service accounts:** `sa-pipeline` (the VM), `sa-tf-plan` (PR plans, read-only) and `sa-tf-apply` (applies on
   `dev`/`main` only).
4. **Keyless CI login:** the workload identity pool `github` and its provider, accepting only this repository's
   tokens. Bindings use the token subject with numeric ids (`repo:saianish03@89864897/...`); the plain name never
   matches.
5. **Extra roles `sa-tf-apply` needs before its first apply:** `iam.securityAdmin`, `logging.configWriter`, and the
   custom role `piReleasePointer` (steps 6 to 8 of the runbook).
6. **The first Terraform apply, through CI:** open a PR touching `infra/`, read the plan in the job summary (imports
   only, nothing destroyed), merge into `dev`. Never `terraform apply` from a laptop.
7. **Secret values:** Terraform creates the secrets empty; a person adds each value once (database passwords, the
   Airflow keys, the alert email account and recipients, the API's sign-in allowlist `api-email-allowlist`)
   ([gcp-bootstrap.md](runbooks/gcp-bootstrap.md), "Secret values").
8. **Google sign-in:** the OAuth client `precursor-web` (consent screen, JavaScript origins, no redirect URIs), and
   its client ID as the repo variable `GOOGLE_OAUTH_CLIENT_ID` and the Terraform variable `api_oauth_client_id`.
9. **The API's first deploy:** set `api_image_tag` in Terraform to create the Cloud Run service, then run the deploy
   workflow ([agents.md](runbooks/agents.md) §1, "Before the first deploy"; [infra/README.md](../infra/README.md),
   "The API: first apply").
10. **The domain:** verify `precursor.site` in Search Console with `sa-tf-apply` as an Owner, add the names to
    `var.api_domains`, add the DNS records from `terraform output api_domain_records` at the registrar, and add each
    name as a JavaScript origin on the OAuth client ([infra/README.md](../infra/README.md), "The app's domain").
11. **Alert emails:** one Cloud Monitoring email channel per teammate, made by hand in the console (addresses stay out
    of the repository); their IDs go in the Terraform variable `alert_notification_channels`
    ([infra/README.md](../infra/README.md), "Where alerts go"). The shared team inbox's channel goes in
    `access_request_notification_channels`: the access-request alert emails it too.
12. **Automatic API deploys:** set the repository variable `API_AUTO_DEPLOY` to `true` (section 4).

## 4. Deploying a change

### The path of every change

```
branch from dev → PR into dev → CI (ci-ok) + one approval → squash and merge
   → CD: builds and tests the pipeline, airflow, mlflow and api images, pushes them tagged with the commit sha
   → API (while API_AUTO_DEPLOY is true): CD's next job calls deploy-api.yml: a revision with no traffic → smoke test
     → 100% of the traffic
   → Terraform: applies when the merge changed infra/terraform/, infra/vm/ or configs/bigquery/
   → VM: one command (deploy.yml) points pi-airflow at the commit; pi-deploy applies it between runs
```

- **CI** (`ci.yml`) runs, for what the PR touches: ruff and the offline tests, the toy DVC pipeline, the four images
  with the DAG tests and an API start-up check, the frontend's lint, typecheck, tests and build, and the VM scripts'
  tests. `ci-ok` is the required check.
- **CD** (`cd.yml`) runs only when the merge changes an image input (`src/`, `dags/`, `configs/`, `backend/`,
  `frontend/`, `docker/`, the lockfile). Tags are immutable and nothing is tagged `latest`.
- **Terraform** (`terraform.yml`) plans on the PR as `sa-tf-plan` and applies on the merge as `sa-tf-apply`. The
  apply refuses any plan that deletes or replaces a resource.

### Deploy the API

**Automatic on `dev`.** After the images are pushed, CD's job "deploy the API (dev)" runs `deploy-api.yml` with the
merge commit. It logs in as `sa-api-deployer`, deploys `api:<sha>` as a revision with no traffic, and smoke-tests that
revision's own URL:
- `/api/v1/health` answers `{"status":"ok"}`;
- `/` serves the React app;
- `/api/v1/public/summary` names the published month (it reads the month's evidence);
- `/api/v1/session` refuses a request with no session (401).

Only then does it move 100% of the traffic to the new revision. A failed smoke test leaves the traffic where it was.
A merge that changes no image input runs no CD and deploys nothing. Check a merge's deploy in its CD run: two jobs,
both green.

**The switch.** It runs only while the repository variable `API_AUTO_DEPLOY` is `true`. Set it to `false` to freeze
deploys without a PR, for example before a demo, since a merge that changes a prompt or the model makes every cached
answer miss until the briefs are pre-built again. **On a laptop:**
```bash
gh variable set API_AUTO_DEPLOY --repo saianish03/Precursor-Intelligence --body false
```

**By hand** (a deploy during a freeze, a rollback, a redeploy of the running commit, or `main`): wait until CD is green
for the commit, then, **on a laptop:**
```bash
gh workflow run deploy-api.yml --repo saianish03/Precursor-Intelligence --ref dev -f sha=<full sha>
```
```bash
gh run watch "$(gh run list --repo saianish03/Precursor-Intelligence --workflow deploy-api.yml --limit 1 --json databaseId -q '.[0].databaseId')"
```
Details: [agents.md](runbooks/agents.md) §1.

### Deploy the VM

**On a laptop:**
```bash
gcloud compute instances start pi-airflow --zone us-central1-a --project precursor-intel-mlops
```
```bash
gh workflow run deploy.yml --repo saianish03/Precursor-Intelligence --ref dev -f sha=<full sha>
```
The workflow sets the VM's `pi-release` metadata; `pi-deploy` on the VM pulls the three images and restarts the stack
once no run is going. A stopped VM picks the release up at its next start. Check it **on the VM**
(`gcloud compute ssh pi-airflow --zone us-central1-a --tunnel-through-iap --project precursor-intel-mlops`):
```bash
sudo pi-deploy status
```
Details: [vm.md](runbooks/vm.md) §2–3.

### Run the pipelines

Production runs on its own once the four DAGs are unpaused: the hourly `cms_nh_release_check` finds a new CMS release
and starts `cms_nh_pipeline` → gold → `cms_nh_ml` (decide, retrain or score, gate, promote, publish, monitor, notify)
→ `cms_nh_agents` (evidence, corpus, pre-built briefs). Without a new release it decides NO_CHANGE and stops.
First-time unpause order and manual runs: [vm.md](runbooks/vm.md) §4, §13 and §14.

## 5. Verifying a deployment

| Check | Where | Expected |
|---|---|---|
| The app answers | laptop: `curl -s https://precursor.site/api/v1/health` | `{"status":"ok"}` |
| The published month | laptop: `curl -s https://precursor.site/api/v1/public/summary` | `data_as_of` with the score month and `model_version`, `n_facilities` about 14,700, ten deciles |
| The running image | laptop: `gcloud run services describe precursor-api --project precursor-intel-mlops --region us-central1 --format='value(spec.template.spec.containers[0].image)'` | `.../precursor/api:<the deployed sha>` |
| Sign-in | browser: https://precursor.site, "Sign in" with an allowlisted Google account | the Overview page with the month's scores |
| The champion | VM: MLflow UI through the tunnel ([vm.md](runbooks/vm.md) §1), model `precursor_y_g12` | alias `champion` on the version the summary names |
| The scores in BigQuery | laptop: the latest-partition query in [vm.md](runbooks/vm.md) §12 | the score month as `YYYYMM` |
| The DAG runs | VM: Airflow UI through the tunnel, or `af dags list-runs cms_nh_ml` (`af` after [vm.md](runbooks/vm.md) §1's two lines) | the last runs green |
| The API deploy | GitHub: the merge commit's CD run | "build, test and push images" and "deploy the API (dev)" green (skipped while the switch is off) |
| The last ML runs | laptop: the query below | one row per step of each run, newest first |
| Alerts | laptop: `gcloud monitoring policies list --project precursor-intel-mlops --format='value(displayName,enabled)'` | seven policies, all `True`: four "Agents:", one "API:", two "ML:" |
| Dashboards | console: Monitoring → Dashboards | "ML model" (drift flags, retraining, test PR-AUC) and "Agents" |

The last ML runs (`at` is a reserved word, so it's quoted):
```bash
bq query --project_id=precursor-intel-mlops --use_legacy_sql=false --maximum_bytes_billed=100000000 \
  'SELECT ml_run_id, mode, decision, action, champion_version_after, candidate_version FROM precursorintelligence_meta.ml_runs ORDER BY `at` DESC LIMIT 5'
```

On 2026-12-06 the summary showed score month 2026-11, model version 3, 14,681 homes.

## 6. Monitoring and retraining

- **What triggers a retrain:** every published gold starts a `cms_nh_ml` run in `mode=auto`. Its `decide` step
  retrains when the data or recipe changed, scores only when the champion still fits, or skips. A new model is
  promoted only if it passes every gate:
  - calibration: ECE ≤ 0.05, slope in 0.7–1.3;
  - against the champion: PR-AUC at most 0.01 worse, Brier at most 0.005 worse;
  - the refit check and the bias gate across states, ownership, bed size, chain and hospital-based homes.
  Thresholds: `configs/ml.yaml` `gates:` and `bias:`.
- **Decay and drift:** `monitor` checks after every run (`configs/ml.yaml` `monitor:`):
  - feature drift: PSI over 0.25;
  - score drift: PSI over 0.1, or the mean score moved by more than 0.03;
  - performance: a month's lift more than 15% under the earlier months' median;
  - a stale champion: more than 3 months old.
  A drift or performance flag requests a re-tune, which an automatic run starts as a follow-up run.
- **Force one by hand, on the VM:** `af dags trigger cms_nh_ml --conf '{"mode": "retune"}'` (or `retrain`,
  `score_only`, `promote` with `version` and `reason`). `af` is a shell function: first paste the `dc` and `af` lines
  from [vm.md](runbooks/vm.md) §1, else it's "command not found". [vm.md](runbooks/vm.md) §14.
- **The ML signals in Cloud Monitoring.** On the VM, `decide` and `monitor` write custom metrics
  (`custom.googleapis.com/precursor/ml/…`) as `sa-pipeline`: the drift and decay flags by kind, a retrain or re-tune,
  and the evaluated model's test PR-AUC. Two alert policies email the team:
  - **"ML: drift or decay flagged":** a `drift`, `score_drift` or `performance` flag, the ones that request a re-tune;
  - **"ML: retraining triggered":** a RETRAIN, a RETUNE, or a re-tune request.
  The "ML model" dashboard charts all three metrics. Metrics are written only where `PI_ML_METRICS_PROJECT` is set:
  the VM's stack sets it, and a laptop, the tests and a trial prefix don't
  ([infra/README.md](../infra/README.md), "The ML model's metrics and alerts").
- **Where alerts go:** every Cloud Monitoring alert (ML, agents, API) emails the team's five channels with its own
  subject, `[Precursor ML] …`, `[Precursor Agents] …` or `[Precursor API] …`; "API: access request received" also
  emails the shared team inbox, and "API: an email couldn't be sent" fires when an approval or a set or reset link
  fails to go out (gcp-bootstrap.md, "The app's email"). The ML DAG also emails every decision and every failure itself (`[cms_nh_ml] …`).
  What each email means: [vm.md](runbooks/vm.md) §8.
- **What it has done so far:**
  - **2026-12-03, automatic:** CMS's November release started the pipeline; its `cms_nh_ml` run decided RETRAIN on
    the new gold, passed the gates, promoted **v3** and scored 14,681 homes, with no one involved.
  - **2026-12-06, a demonstration:** `rubric-retune-1`, a `mode=retune` run, tuned and evaluated a challenger,
    **v4**; the gates held it, so v3 stays champion. Its `decide` fired "ML: retraining triggered", and the email
    reached the team.

## 7. Rolling back

- **The API:** deploy an older commit by hand, through the same smoke test:
  ```bash
  gh workflow run deploy-api.yml --repo saianish03/Precursor-Intelligence --ref dev -f sha=<previous good sha>
  ```
  With automatic deploys on, the next merge to `dev` deploys over it: freeze first (`API_AUTO_DEPLOY` to `false`) if
  the rollback must stay until the fix.
- **The VM:** the same with `deploy.yml`. A release that upgraded Airflow or MLflow migrated its database and can't be
  rolled back this way ([vm.md](runbooks/vm.md) §3).
- **The model:** `mode=promote` with an earlier `version` and a `reason` makes it the champion again.
- The registry keeps each image's 5 newest versions and deletes older ones after 7 days; `main-<sha>` releases are
  kept.

## 8. Known gotchas

- **A deploy by hand before CD finishes** fails with "no api image for …": wait for the commit's CD run to go green.
- **A direct push to `dev`** (a ruleset bypass) deploys the API too, while the switch is on: use pull requests.
- **A queued deploy can be cancelled** by a newer queued Terraform apply (they share one queue, so they never run at
  once). Re-run the cancelled job, or deploy the commit by hand.
- **Always pass `--project precursor-intel-mlops`;** gcloud's default may point at another project.
- **Sign-in works only on origins listed on the OAuth client:** `precursor.site`, `www.precursor.site` and the
  numbered `https://precursor-api-852874974077.us-central1.run.app` (the fallback if the domain fails), not the
  hash-style `*.run.app` URL.
- **A new user** needs a new version of `api-email-allowlist` and then a redeploy of the running sha
  ([agents.md](runbooks/agents.md) §3).
- **`Closes #n` auto-closes issues only on `main`** (the default branch); close them by hand after a merge into `dev`.
- **zsh:** no `#` comment after a command, and write `${VAR}` with braces.
- **The VM stops itself** about 70–85 minutes after the last SSH session when nothing runs; start it again before a
  manual run.
