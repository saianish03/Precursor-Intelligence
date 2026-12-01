# .github/

Planned files (added by the owning teammate; empty workflow files are not committed because GitHub Actions would fail on them):

| File | Purpose |
|---|---|
| `CODEOWNERS` | review ownership per folder |
| `pull_request_template.md` | ✅ added: one line, the passing llm-eval run for a raised prompt version (J4) |
| `ISSUE_TEMPLATE/{feature,bug,data_issue}.yml` | issue forms |
| `workflows/ci.yml` | ✅ added: PRs into dev/main run ruff + offline tests; `ci-ok` is the required check |
| `workflows/integration.yml` | nightly / manual: real CMS + GCP sandbox |
| `workflows/deploy-ingestion.yml` | main: build → Artifact Registry → Cloud Run job |
| `workflows/deploy-backend.yml`, `deploy-frontend.yml` | main: build → Cloud Run services |
| `workflows/cd.yml` | ✅ added: after a merge into dev/main, build, test and push both images to Artifact Registry (`<image>:<sha>`) |
| `workflows/deploy-dags.yml` | not needed: the DAGs ship inside the Airflow image (`cd.yml`) |
| `workflows/deploy.yml` | ✅ added: by hand, points the VM at a release (`pi-release`); the VM deploys it |
| `workflows/llm-eval.yml` | ✅ added: by hand, an agent's golden set on the real model (J3); the only workflow that may call a paid model |
| `workflows/ci.yml` `prompt-version` job | ✅ added: a PR raising a prompt version must link a passing live llm-eval run of that prompt (J4); ci-ok needs it |
