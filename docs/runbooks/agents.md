# Runbook: the API and the agents on Cloud Run

How to operate `precursor-api` day to day: deploy and roll back, let a new user sign in, raise the daily cap, read
the logs and traces, and check what it costs. The reference details stay where they are: `docs/AGENTS_PLAN.md`
(the plan; L1-L12 for production), `infra/README.md` ("The API: first apply", "Which workflow can act as which
account"), `backend/README.md` (the app and its settings), `vertex-l4.md` (Vertex AI and the gpt-oss model) and
`gcp-bootstrap.md` ("Secret values").

The commands run on a laptop with `gcloud` signed in as yourself (teammates are project Editors) and `gh` signed in
to GitHub. They assume:
```bash
export PROJECT=precursor-intel-mlops REGION=us-central1 SERVICE=precursor-api
```

## 0. At a glance
| | |
|---|---|
| Service | Cloud Run `precursor-api`, `us-central1`; FastAPI, the agents and the React app in one image (`docker/backend.Dockerfile`) |
| Image | `us-central1-docker.pkg.dev/precursor-intel-mlops/precursor/api:<sha>` (and `main-<sha>` for `main`'s releases), pushed by CD (`cd.yml`, L8) |
| Runs as | `sa-api` (its grants: `infra/README.md`, "The API: first apply") |
| Scaling | 1 to 6 instances (one always up), 1 vCPU and 1 GiB each, 10 requests at a time per instance, 120 s request timeout (L3) |
| Sign-in | Google ID token + the email allowlist (secret `api-email-allowlist`), traded for a 12-hour session cookie (section 9); open without it: `/api/v1/health`, `/api/v1/public/summary`, `POST /api/v1/access-requests` and `POST /api/v1/session` |
| Model | Vertex AI `openai/gpt-oss-120b-maas`, `us-central1`, no fallback model (`configs/agents_runtime.yaml`) |
| Cache and counter | `gs://precursor-intel-mlops-agents-cache`: `answers/<key>.json` (D1) and `counter/<YYYY-MM-DD>/<instance>.json` (D3, UTC days; one object per instance, summed); every object deleted after 45 days |
| Limits | 300 runs and $10.00 of estimated model cost a day, shared by every instance; over either, 429 |
| Who changes what | Terraform owns the service's settings; `deploy-api.yml` owns which image runs and where the traffic goes |

What's running, from a laptop:
```bash
gcloud run services describe $SERVICE --project $PROJECT --region $REGION \
  --format='value(status.url,status.latestReadyRevisionName,spec.template.spec.containers[0].image)'
gcloud run revisions list --service $SERVICE --project $PROJECT --region $REGION --limit 5 \
  --format='table(metadata.name, spec.containers[0].image, metadata.creationTimestamp)'
curl -s "$(gcloud run services describe $SERVICE --project $PROJECT --region $REGION --format='value(status.url)')/api/v1/health"   # {"status":"ok"}
```
Cloud Run names the revisions (`precursor-api-000NN-xyz`), so the name doesn't carry the commit: the image tag does
(`api:<sha>` or `api:main-<sha>`), and so does the traffic tag `sha-<first 12 of the sha>` on the deployed revision.

## 1. Deploy
The Deploy API workflow (`.github/workflows/deploy-api.yml`, L9) logs in as `sa-api-deployer`, which only that file's
runs on `dev` and `main` can act as. It:
1. picks the commit: the `sha` input, or by default the branch's newest commit with images (its last green CD run).
   It refuses a commit that isn't on the branch, or that is older than L8 (#132), whose CD built no API image;
2. finds its image: on `main` `api:main-<sha>` if it exists, else `api:<sha>`;
3. deploys it as a new revision with **no traffic**, then tags it `sha-<first 12 of the sha>` in a separate
   `update-traffic` call (Cloud Run names the revision; "After the first deploy" below says why). gcloud waits
   until the revision is ready, so one whose startup probe (`/api/v1/health`) fails stops the run here;
4. smoke-tests the revision's own tagged URL, all without sign-in: `/api/v1/health` must answer 200
   `{"status":"ok"}`, `/` must serve the React app, `/api/v1/public/summary` must answer 200 with a score month (it
   reads the month's evidence), and `/api/v1/session` must answer 401 with no session cookie (skipped for a commit
   before #238, which has no such route);
5. checks that this revision is still the service's newest one (nothing else changed the service meanwhile), then
   moves 100% of the traffic with `gcloud run services update-traffic --to-latest`, checks the service URL's health,
   and removes older revisions' tags.

**On `dev` it runs by itself.** CD's job "deploy the API (dev)" (`cd.yml`) calls this workflow with the merge commit
once its images are pushed, so a merge that changes an image input goes live in a few minutes, through the same steps.
A merge that changes no image input runs no CD and deploys nothing (nothing new to deploy). It runs only while the
repository variable `API_AUTO_DEPLOY` is `true`; unset or anything else is a **deploy freeze** (e.g. before a demo),
set without a PR:
```bash
gh variable set API_AUTO_DEPLOY --repo saianish03/Precursor-Intelligence --body false
gh variable set API_AUTO_DEPLOY --repo saianish03/Precursor-Intelligence --body true
```
A direct push to `dev` (a ruleset bypass) deploys too. Check a merge's deploy in its CD run: two jobs, both green.
**An agents change goes live at its merge.** A merge that moves the answer cache key (a prompt version, the model, or
the guardrails' config such as `agents_language.yaml` or `agents_numbers.yaml`; the key: "The cached-brief smoke
test" below) is served at once, and every brief cached under the old key misses until the pre-build runs again
(`docs/runbooks/vm.md` §15). Freeze first if that matters (before a demo), then deploy by hand after the re-warm.

**By hand:** a rollback (section 2), a deploy during a freeze, a redeploy of the running sha (section 3), or `main`:
```bash
gh workflow run deploy-api.yml --ref dev                  # dev's newest commit with images
gh workflow run deploy-api.yml --ref dev -f sha=<sha>     # a given commit of dev
gh run watch "$(gh run list --workflow deploy-api.yml --limit 1 --json databaseId -q '.[0].databaseId')"
```
From `main` the same way (`--ref main`), once `main` has the workflow. The run's summary names the commit, the image,
the revision and its URL. A manual deploy started before the merge's CD has pushed `api:<sha>` fails with "no api
image": wait for CD.

**Which `--ref`:** the branch the running image came from. `.../api:main-<sha>` → `--ref main -f sha=<sha>` (the sha
without `main-`); `.../api:<sha>` → `--ref dev`. Once `dev` is fast-forwarded to `main` for the demo (D17), that is
`main`: with `--ref dev` the run picks `api:<sha>`, which the registry's cleanup deletes (section 2), not the
`api:main-<sha>` it keeps. The same holds for sections 2 and 3.

- **Before the first deploy**, in this order (`infra/README.md`, "The API: first apply"):
  1. the allowlist secret's first version (section 3, step 2). `api-email-allowlist` has no version until then, and
     the service reads it at `version = "latest"`, so a revision created before it exists fails to start;
  2. the repository variable `GOOGLE_OAUTH_CLIENT_ID` (Settings → Secrets and variables → Actions → Variables; a
     variable, not a secret: the client ID is public), set by Nishanth or another repo admin once the OAuth client
     exists, to the same value as `api_oauth_client_id`. CD passes it to the React build as `VITE_GOOGLE_CLIENT_ID`;
     an `api:<sha>` built without it can't start Google sign-in, and CD warns. Tags are immutable and a rerun of a
     published sha builds nothing, so the image to deploy must come from a merge after the variable is set;
  3. the one-line PR that sets `api_image_tag` (an image from after step 2) **and** `api_oauth_client_id` (required
     together), and its apply, which creates the service;
  4. the apply of this workflow's Terraform (`sa-api-deployer` and its grants). The `run.developer` grant is on the
     service itself, so it only exists once the service does: if this PR's apply ran first, the next apply after step 3
     adds it;
  5. then `deploy-api.yml`.
- **After the first deploy, look at what gcloud left on the revision template:**
  ```bash
  gcloud run services describe $SERVICE --project $PROJECT --region $REGION \
    --format='yaml(spec.template.metadata.name, spec.template.metadata.annotations, spec.template.metadata.labels)'
  ```
  `spec.template.metadata.name` should print nothing. A name there (set by the console, or by `gcloud run deploy`
  with `--revision-suffix` or `--tag`) shows up in the next plan as `revision: "<name>" -> null`, and that apply makes
  a new revision of the running image, which serves at once. (If `template[0].revision` were ignored instead,
  Terraform's next template change would fail with a 409, "Revision named ... with different configuration already
  exists": provider issue #17218.) Terraform
  ignores the template's annotations and labels (`ignore_changes` in `main.tf`), since `gcloud run deploy` stamps
  `client.knative.dev/*` keys there (the nonce label). Then check the next CI plan of any PR touching `infra/`: it
  should show no `template` change on `google_cloud_run_v2_service.api`. One would make a new revision, serving at
  once, on every apply: add that field to `ignore_changes` too.
- **Check with a signed-in call** after the first real deploy, and after any change to the service's environment
  variables: open the facility view in the app, or
  `curl -H "Authorization: Bearer <ID token>" "$URL/api/v1/status"`. The smoke test needs no sign-in: it reads the
  month's evidence (`/api/v1/public/summary`) but no corpus, Vertex or cache, so it passes with no corpus yet (every
  search then a 503 `evidence_unavailable`) or a broken model call. Until the workflow has the
  cached-brief check (next item), this call is that check. A revision without `PI_API_ENV=prod` doesn't get that far:
  the app refuses `dev` on Cloud Run (`K_SERVICE` is set), so its startup probe fails and the run stops at "Deploy with
  no traffic".
- **The cached-brief smoke test: what it needs.** The plan's L9 smoke test is `/api/v1/health` plus one cached brief;
  the workflow does the first only. The brief needs three things, none there yet:
  1. **A cache-only read.** `POST /api/v1/facilities/{ccn}/brief` runs Agent 1 on a cache miss (Vertex, up to about
     $0.04, one run of the users' daily cap), and nothing in the API reads the cache without that fallback. A hit isn't
     guaranteed either: the cache key (D1) holds the prompt version, model, guardrails digest and the evidence and
     corpus versions, so a deploy that changes any of them misses every brief L11 pre-built until the pre-build runs
     again on the new code. The endpoint would need a mode that answers a miss with an error before the daily counter
     reserves a run (for example `Cache-Control: only-if-cached`, answered with a 504 on a miss as RFC 9111 says), so
     the smoke test reports "not cached" instead of spending.
  2. **A token.** `sa-api-deployer` can get one that `backend/app/auth.py` accepts: `google-github-actions/auth`
     with `token_format: id_token`, `id_token_audience` the OAuth client ID and `id_token_include_email: true` calls
     `iamcredentials generateIdToken`, whose token has `iss` `https://accounts.google.com`, `aud` the client ID,
     `email` the account and `email_verified` true, which is what `verify_oauth2_token` and `require_user` check.
     The workload identity binding gives the workflow `iam.serviceAccounts.getOpenIdToken` on the account; check it
     with the first run.
  3. **Its email on the allowlist,** a manual step (section 3). That lets every run of `deploy-api.yml` on `dev` or
     `main` call every signed-in endpoint as `sa-api-deployer`, the live LLM ones too (bounded by the daily cap). Only
     an API change could limit it to the cache-only read, and that would be a change to sign-in.
- **After a corpus rebuild** (`precursor-pipeline agents build-corpus --env prod`, or L10's DAG after T26's publish),
  deploy the running commit again (section 3, step 3). Each instance loads the corpus `_current.json` points at once,
  on its first search, and keeps it for its life (`CorpusHolder`), so only a new revision's instances read the new one.
  Not `gcloud run services update --update-env-vars`: the environment is Terraform's, and its next apply takes it back.
- **A failed run after "Deploy with no traffic" leaves the traffic pinned** to the old revision. `--no-traffic` turns
  "latest" into a pin on the revision that was latest, and only the last step puts "latest" back. The old revision
  keeps serving, which is safe, but a later Terraform change to the service gets 0% of the traffic until a deploy
  succeeds. The run's last step, "Say where the traffic is", reports it ("Traffic is pinned"). Fix the cause and run
  the workflow again.
- **A failed smoke test leaves the traffic where it was.** The new revision stays at 0%, reachable at the tagged URL in
  the run's summary for debugging (its logs: section 5). Nothing needs undoing; deploy a fixed commit.
- **"the newest revisions are ..., not ...":** something made a newer revision during the run, most likely a
  Terraform apply that changed the service (an environment variable, scaling). The traffic wasn't moved. Run the
  workflow again once the apply has finished.
- **One at a time, with Terraform too.** A deploy, by hand or from CD, joins the group `terraform` that
  `terraform.yml`'s applies and `deploy.yml` share, so it waits for a running apply and the reverse. GitHub keeps one
  pending run per group: a queued deploy can replace a queued apply or deploy, and the reverse. Rerun whichever shows
  as cancelled; for CD's automatic deploy that is its "deploy the API (dev)" job, or deploy the sha by hand. It
  happens only when merges touching both the app and `infra/` pile up.
- **A Terraform change to the service** (scaling, resources, environment variables, the probe) makes a new revision
  with the image that's running, and since the traffic follows "latest" it gets the traffic straight away, untested by
  this workflow (the startup probe still guards it). Check the health URL after such an apply.

## 2. Roll back
A rollback is a deploy of an older commit: a new revision of the old image, through the same smoke test.
```bash
gcloud run revisions list --service $SERVICE --project $PROJECT --region $REGION --limit 10 \
  --format='table(metadata.name, spec.containers[0].image, metadata.creationTimestamp)'   # the sha is in the image tag
gh workflow run deploy-api.yml --ref dev -f sha=<the previous good sha>    # --ref main if it ran api:main-<sha> (section 1)
```
- **The registry keeps** each image's 5 newest versions, and deletes any other version once it is older than 7 days.
  `main`'s releases (`api:main-<sha>`) are kept whatever their age, which is why a deploy on `main` prefers that tag.
  The workflow stops with "no api image for ..." when the version is gone.
- **In an emergency** (the workflow itself is broken), an Editor can move the traffic back to an old revision that
  still exists, by hand:
  ```bash
  gcloud run services update-traffic $SERVICE --project $PROJECT --region $REGION --to-revisions <old revision>=100
  ```
  That pins the traffic to a named revision, so the service no longer follows "latest": a later Terraform change
  would make a revision with no traffic. The next run of the workflow puts it back on "latest" (its last step).

## 3. Let a new user sign in (the allowlist)
The emails that may sign in are one comma-separated value in the secret `api-email-allowlist` (K1). Cloud Run passes
it to the app as `PI_API_EMAIL_ALLOWLIST` when an instance starts, so a change needs a new secret version **and** a new
revision. Email addresses stay out of this public repository, so the list lives only in the secret.
1. **Read the current list.** Editors can add a version but not read one back (`gcp-bootstrap.md`, "Secret values"),
   so a project Owner reads it:
   ```bash
   gcloud secrets versions access latest --secret=api-email-allowlist --project=$PROJECT
   ```
   **The first time**, the secret has no version and this fails: skip to step 2 with the whole list.
2. **Add the whole list again** with the new email (comma-separated, no spaces, no trailing newline). Anyone with
   Editor can do this. `read` keeps the emails out of the shell history; paste the list at its prompt:
   ```bash
   read -r list && printf %s "$list" | gcloud secrets versions add api-email-allowlist --data-file=- --project=$PROJECT
   ```
3. **Deploy the running commit again**, which makes a new revision that reads the new version:
   ```bash
   gcloud run services describe $SERVICE --project $PROJECT --region $REGION --format='value(spec.template.spec.containers[0].image)'   # .../api:<sha> or .../api:main-<sha>
   gh workflow run deploy-api.yml --ref dev -f sha=<that sha>     # --ref main for api:main-<sha> (section 1, "Which --ref")
   ```
4. **Check:** the user signs in. A 403 "not on the allowlist" means the old revision still served the request
   (check the run moved the traffic) or the email differs (case doesn't matter; a Google Workspace alias does).

Removing a user is the same with the email left out. A value that fails to parse stops every new instance from
starting (the app refuses to start without an allowlist): the new revision then fails its startup probe and gets no
traffic, so fix the value and deploy again.

## 4. Raise the daily cap
The cap is shared by every instance and counts per UTC day (D3): `cost_control` in `configs/agents_runtime.yaml`,
`daily_run_cap` (runs, nested Agent 2 runs included; a cache hit or a fallback doesn't count) and
`daily_spend_stop_usd` (the day's estimated model cost, which in-flight runs can overshoot, `AGENTS_PLAN.md` D3). Both
are plain values, not `${VAR:-default}` placeholders, so there is no environment variable to set on the service: the
change goes through a pull request and an image.
1. Change the value in `configs/agents_runtime.yaml` and open a PR into `dev`. Keep the two in step: at about $0.04 a run
   (D4's limits; up to $0.12 for an Agent 1 run with k = 2), 300 runs come to about $12, so on a heavy day the $10.00 stop binds first. Raise the
   Vertex budget with it (`AGENTS_PLAN.md` §7, L6).
2. After the merge, CD pushes `api:<sha>` (`configs/**` is one of its inputs). Deploy that sha (section 1).
3. **Check:** the day's counter object (section 6) keeps counting past the old cap, and the API stops answering 429.

There is no switch that stops the model calls without a deploy: lowering the cap goes through the same steps. In an
emergency a project Owner can close the whole service (the app too) by removing the public invoker binding, then
tell the team; Terraform's next apply puts it back:
```bash
gcloud run services remove-iam-policy-binding $SERVICE --project $PROJECT --region $REGION --member=allUsers --role=roles/run.invoker
```

## 5. Read the logs and traces
Every agent run writes one JSON line (`event: agent_run`, with its outcome, tokens, cost, cache hit, fallback and
validator failures) and one per model call (`event: llm_call`) to stdout, which Cloud Logging stores as `jsonPayload`
(C2, `src/precursorintelligence/agents/logline.py`). A cache hit or a capped run makes no `llm_call` line. Every
response carries an `X-Request-ID` header (also in every error body), and the same id is the lines' `request_id`.
```bash
base='resource.type="cloud_run_revision" AND resource.labels.service_name="precursor-api"'
# the last runs: outcome and cost
gcloud logging read "$base AND jsonPayload.event=\"agent_run\"" --project $PROJECT --freshness 1d --limit 20 \
  --format='table(timestamp,jsonPayload.agent,jsonPayload.outcome,jsonPayload.requests,jsonPayload.cost_usd,jsonPayload.request_id)'
# everything for one request (the id a user quotes from an error)
gcloud logging read "$base AND jsonPayload.request_id=\"<id>\"" --project $PROJECT --freshness 7d --format=json
# fallbacks and failures only (they are WARNING)
gcloud logging read "$base AND jsonPayload.event=\"agent_run\" AND severity>=WARNING" --project $PROJECT --freshness 1d \
  --format='table(timestamp,jsonPayload.agent,jsonPayload.outcome,jsonPayload.validation_failures,jsonPayload.error)'
# errors of the app itself (a 500, a revision that didn't start)
gcloud logging read "$base AND severity>=ERROR" --project $PROJECT --freshness 1d --limit 20
# one revision's logs (e.g. one that failed its smoke test)
gcloud logging read "$base AND resource.labels.revision_name=\"<revision>\"" --project $PROJECT --freshness 1d --limit 50
```
The same queries work in the console's Logs Explorer. The fallback rate (§5 of the plan: under 5%) is the share of
`agent_run` lines with `outcome="fallback"`.

**Traces:** Cloud Run sends a sampled trace of its requests to Cloud Trace by itself:
https://console.cloud.google.com/traces/list?project=precursor-intel-mlops (filter on the service). The agents' own
spans (one per run, model call and tool call, C1) appear there only once C1's OpenTelemetry setup is in the image; until
then, the log lines above are the record of a run, matched by `request_id`. `sa-api` already has `cloudtrace.agent`
(L1). LangSmith tracing is always forced off (`agents/model.py`), so no prompt or evidence goes to a third party.

**BigQuery:** the `llm_call` lines are copied to BigQuery's `llm_calls` only once L5's log sink exists; until then they
stay in Cloud Logging (30 days by default).

## 6. Check what it costs
- **Today's counter**, the same numbers the cap uses (estimated cost from `prices` in `configs/agents_runtime.yaml`):
  ```bash
  # one object per instance that ran today, {"day", "instance", "runs", "cost_usd"}; the day is their sum
  gcloud storage cat "gs://precursor-intel-mlops-agents-cache/counter/$(date -u +%F)/*.json"
  gcloud storage ls gs://precursor-intel-mlops-agents-cache/counter/   # the last 45 days
  ```
  Each instance writes only its own object, at most once a second, and reserves a run against the sum of them all
  (`agents/gcs.py`). A day that began before this layout also has the old shared `counter/<day>.json`, which is still counted.
- **From the logs**, the model cost of the last day (each model call's estimate; `$base` as in section 5). Every model
  call writes its own `llm_call` line, a nested Agent 2 run's included, so the sum counts each call once:
  ```bash
  gcloud logging read "$base AND jsonPayload.event=\"llm_call\"" --project $PROJECT --freshness 1d \
    --format='value(jsonPayload.cost_usd)' | awk '{s += $1} END {printf "%d calls, $%.4f\n", NR, s}'
  ```
- **What Google bills:** Billing > Reports in the console, grouped by service ("Vertex AI", "Cloud Run") and filtered on
  the project. The bill lags by about a day. The project budget `pi-trial-credit` (`gcp-bootstrap.md`) and the
  Vertex-only budget (L6, once it's recorded there) only send emails; neither stops spending. The daily cap and spend
  stop (section 4) are what bound a day's model spend.
- **What to expect** (`AGENTS_PLAN.md` §7): cents a day of Vertex AI at demo traffic (about $0.0003 to $0.04 a run,
  $10 a day at most through the spend stop); Cloud Run bills CPU only while a request runs (`cpu_idle`), and the one
  instance kept up (min 1, no cold start) costs about $0.45 a day idle; the cache bucket is a few MB.
- **A day's estimate that looks wrong:** compare the counter's `cost_usd` with the summed `llm_call` lines. The counter
  adds a run's cost after the run, and a failed add is only logged ("a run's cost ... couldn't be added to the
  counter"), so the logs are the fuller record.

## 7. Troubleshooting
| Symptom | Cause | Do |
|---|---|---|
| Sign-in fails with 401 `invalid_token` (`POST /api/v1/session`), or every Bearer call is 401 | the OAuth client ID on the service isn't the one the React build uses | compare `PI_API_OAUTH_CLIENT_ID` (`variables.tf`, `api_oauth_client_id`) with the build's `VITE_GOOGLE_CLIENT_ID` (CD takes it from the repository variable `GOOGLE_OAUTH_CLIENT_ID`) |
| The sign-in screen says "no client ID is configured for this build" | the image was built without the client ID (CD's build step warned) | set `GOOGLE_OAUTH_CLIENT_ID` (section 1, "Before the first deploy"), then deploy an image from a later merge |
| A user gets 403 | not on the allowlist, or the revision predates the new value | section 3 |
| 429 for everyone | the day's run cap or spend stop is reached (UTC day) | section 6 for the counter; section 4 to raise it, or wait for 00:00 UTC |
| 503 on LLM calls | the daily counter can't be reached or kept losing the race (D3), or Google's sign-in certificates can't be fetched | the `severity>=ERROR` logs (section 5); a burst is throttled by GCS's one write a second per object |
| A deploy stops at "Deploy with no traffic" | the image is missing, or the revision didn't pass its startup probe | the run's log; the revision's logs (section 5) |
| A Terraform change to the service has no effect | the traffic is pinned since a failed deploy (section 1) | run `deploy-api.yml` again; `gcloud run services describe` shows whether `spec.traffic` has `latestRevision: true` |
| A deploy fails at "Pick and check the commit" | the sha isn't on the branch, or is older than L8 | deploy a commit of that branch that CD built |
| `PERMISSION_DENIED` in the workflow | the login isn't from `deploy-api.yml` on `dev` or `main`, or a grant is missing | `infra/README.md`, "Which workflow can act as which account"; the grants on `sa-api-deployer` in `infra/terraform/envs/prod/main.tf` |
| Vertex errors (403, 404, 429) in `llm_call` lines | see `vertex-l4.md`, "Troubleshooting" | |

## 8. Read and approve the access requests

Each "Request access" on the sign-in screen (`POST /api/v1/access-requests`) is one object in the agents bucket, kept
45 days like everything there. The alert "API: access request received" fires on each one (its `access_request_received`
log line has the object's name, never the email) and emails the team and the project's shared inbox.

**Approve from the app.** The alert's email links to `https://precursor.site/admin/access-requests`. Signed in as
anyone on the allowlist (the team), the page lists the newest requests; **Approve** lets that email sign in at once,
with no new secret version and no deploy. Approvals live in the bucket as `access/approved.json`
(`backend/app/approvals.py`); another instance sees one within a minute. An approved user may sign in but can't open
this page. The first approval of an email also sends them a welcome email (`backend/app/welcome.py`): that they're
in, how to sign in, and where to start in the app. A Gmail address is told to sign in with Google; any other address
gets a link to set its password (24 hours, once; section 10). The link goes to the address they asked from
(precursor.site or the run.app address). It goes from the Gmail account the VM's alerts use (the secrets
`alert-smtp-user` and `smtp-password`, read by the API as `PI_API_MAIL_USER` and `PI_API_MAIL_PASSWORD`). A send
that fails never undoes the approval: the page says "The welcome email didn't go out" (the log line is `the welcome
email for request <id> wasn't sent`), and the row's **Email them** link opens a short version in the approver's own
mail app to send by hand. Only the approval that adds the email sends; two approvals at once send one.

While the OAuth consent screen is in testing, Google also refuses anyone who isn't one of its test users, so add them
there too (APIs & Services, OAuth consent screen, Audience, Test users), or publish the app once: it asks Google only
for the email and profile, so no verification is needed, and our allowlist and approvals still decide who gets in.

To remove an approval, delete the email from `access/approved.json` (download it, edit, upload); instances drop it
within a minute.

The list is saved again (so the bucket's 45-day rule starts over) whenever it is read and over 7 days old: an
approved user signing in, or the team opening the page. If neither happens for 45 days the bucket deletes it and every
approval goes; approved users then get "doesn't have access" until they request access again and are approved.

**Read them from the shell** if the page can't be reached:

```bash
B=gs://precursor-intel-mlops-agents-cache/access_requests
gcloud storage ls -l "$B/" | sort -k2 | tail          # the newest requests
gcloud storage cat "$B/<name>.json"                   # email, company, received_at
```

To add someone to the team itself (who may approve others), add their email to the allowlist secret
`api-email-allowlist` (gcp-bootstrap.md, "The API's allowlist": a new version, then deploy the running sha again so an
instance reads it).

## 9. Sign-in sessions

The app trades a Google ID token for a session once (`POST /api/v1/session`, ADR 0001 decision 3 as amended
2026-12-05), so a reload keeps the user signed in. The browser holds only a random ID in the cookie
`__Host-pi_session` (`HttpOnly`, `Secure`, `SameSite=Lax`, 12 hours). The session itself is
`sessions/<sha256 of the ID>.json` in the agents bucket: the email, `created_at` and `expires_at`, never the ID.
Each instance keeps a session it has read for 30 s, so a change below reaches every instance within 30 s.

- **End one person's access:** take their email off the allowlist (section 3). The allowlist is checked on every
  request, so their sessions get 403 as soon as the new revision serves.
- **End everyone's sessions** (a suspected leak, or after changing how sessions work): delete them. Everyone signs in
  again; Google's One Tap offers their account on the landing page.
  ```bash
  gcloud storage rm "gs://precursor-intel-mlops-agents-cache/sessions/**"
  ```
- **Signing out** overwrites the session with `{"revoked": true}` (the bucket client has no delete); the bucket's
  45-day rule removes it later, like every other object there.
- **Scripts** still sign in with `Authorization: Bearer <ID token>` and need no cookie.
- **Locally,** `npm run dev` proxies `/api` to the backend, so the cookie belongs to `http://localhost:5173`; Chrome
  keeps a `Secure` cookie on `localhost`. A local backend keeps sessions in memory, so restarting it signs you out.

| Symptom | Cause | Do |
|---|---|---|
| Signed out on every reload | the browser didn't keep the cookie: a plain-http host other than `localhost`, or cookies blocked for the site | the `POST /api/v1/session` response in the browser's network panel should carry `Set-Cookie: __Host-pi_session=...` |
| 401 `session_ended` | the session passed its 12 hours, was signed out (on any device), or was deleted | sign in again |
| 403 `cross_site` | a request that changes something came without `Sec-Fetch-Site: same-origin` or a matching `Origin`: another site, or a proxy that strips both | call from the app, or use a Bearer token from a script |
| 503 `sign_in_unavailable` | the agents bucket can't be read (sessions live there); at sign-in, also Google's certificates can't be fetched | the `severity>=ERROR` logs (section 5) |

## 10. Password sign-in

**On since 2026-12-09:** the API serves password sign-in with `PI_API_PASSWORD_SIGNIN=true` on the Cloud Run service
(`infra/terraform/envs/prod/main.tf`), switched on with email from `no-reply@precursor.site` (`api_mail_provider =
"resend"`). To turn it off, set it to `false`: the password paths go, and every approval gets the Google email again.

Anyone who may sign in (the allowlist or an approval, section 8) can also have a password (ADR 0001 decision 3 as
amended 2026-12-08). The accounts are `accounts/<sha256 of the email>.json` in `gs://precursor-intel-mlops-accounts`
(`backend/app/passwords.py`): an scrypt hash, never the password, and the newest link's hash. Only `sa-api` reads that
bucket's objects; nothing there expires.

- **A user forgot their password, or never got the set link:** "Forgot password?" on the sign-in screen. The link
  works once, for 1 hour. At most one link per 15 minutes and 5 a day per account (a flood can't fill their mailbox
  or keep killing their link); a request past that sends nothing, with the same answer. The email comes from the same inbox as the
  welcome email (section 8); a failed send logs `the password reset email for an account wasn't sent`.
- **Locked:** 5 wrong passwords in a row lock the account for 15 minutes; it answers like a wrong password (so a lock
  doesn't show the account exists), and the message says so. A reset unlocks it. Anyone who knows the email can lock
  it; a reset is the way past.
- **End someone's password access:** take their email off the allowlist or the approvals, as for Google sign-in; the
  password then gets 403. Deleting their `accounts/` object removes the password (they can set one again while they
  still have access).
- **Signed out after closing the browser:** by design. The cookie ends with the browser (new tabs share it while the
  browser is open), and Google no longer signs anyone back in by itself; the browser's password manager fills the
  login in.

| Symptom | Cause | Do |
|---|---|---|
| 400 `link_expired` | the link is over its hour (a set link: 24 hours), was used, or a newer one replaced it | "Forgot password?" again |
| 401 `wrong_password` with the right password | the account is locked after 5 wrong tries | wait 15 minutes, or reset |
| 429 `too_many_requests` | 20 tries in 15 minutes from one address (5 reset requests an hour) | wait |
| 503 `sign_in_unavailable` on password sign-in | the accounts bucket can't be reached | the `severity>=ERROR` logs (section 5) |
