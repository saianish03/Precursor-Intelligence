# docker/

| File | Image / stack |
|---|---|
| `pipeline.Dockerfile` | `precursor-pipeline`: every data-pipeline and ML task (`precursor-ingest`, `precursor-pipeline bronze|silver|gold|ml`); extras `pipeline`, `ml`, `bias`, `agents` |
| `airflow.Dockerfile` | `precursor-airflow`: Airflow 3.1.8 + the pinned Docker provider (4.6.1), the DAGs, the `precursorintelligence` package they import, and the compose bundle (`/opt/precursor/compose/`) the VM deploys from |
| `mlflow.Dockerfile` | `precursor-mlflow`: the MLflow tracking server and registry (extra `mlflow-server`: mlflow, the GCS client, the Postgres driver); ML spec §16.1 |
| `airflow-local/docker-compose.yaml` | Airflow (LocalExecutor) + Postgres (`airflow`, `precursor_meta`, `mlflow`) + docker-socket-proxy + MLflow (task network only; artifacts in `gs://precursor-intel-mlops-mlflow/artifacts/vm` on the VM). The same stack on a laptop and on the VM; a laptop sets its values in `.env` (`.env.example`) |
| `airflow-local/docker-compose.vm.yaml` | VM only, with `-f` (never auto-loaded): the production values, both images by sha, Postgres data on the data disk |
| `airflow-local/docker-compose.override.yaml` | Laptop only (auto-loaded in that folder): mounts the working tree's DAGs, `src/precursorintelligence` and `tests/dags` over the image's copies |
| `backend.Dockerfile` | `precursor-api` (Cloud Run): a Node 24 stage runs `npm ci` and `npm run build` on `frontend/`; the Python stage installs only the `agents` and `api` extras (no duckdb, pandas, pandera or psycopg), plus `backend/`, `configs/` and the built `frontend/dist/`, and runs `uvicorn backend.app.main:app --factory` on `$PORT` (default 8080), trusting Cloud Run's `X-Forwarded-*` headers (`FORWARDED_ALLOW_IPS=*`). It starts only with `PI_API_OAUTH_CLIENT_ID` and `PI_API_EMAIL_ALLOWLIST` set; the health check is `/api/v1/health`. `--build-arg VITE_GOOGLE_CLIENT_ID=<client id>` bakes in the public OAuth client ID; CD takes it from the repository variable `GOOGLE_OAUTH_CLIENT_ID`. CI's `images` job builds it and checks its contents, `/api/v1/health` and a clean SIGTERM; CD pushes `api:<sha>` after a merge (L8) |

Build and run: `docs/runbooks/airflow-local.md`.
