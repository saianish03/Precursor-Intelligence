# backend/: API service (FastAPI + LangChain agents) → Cloud Run `precursor-api`

Thin web layer. Business logic lives in `src/precursorintelligence/` (`serving/`, `agents/`); the backend imports it.

```
backend/
  app/
    main.py        # create_app(): routers, sign-in, error handlers, request ids, the React app (K1)
    settings.py    # PI_API_OAUTH_CLIENT_ID, PI_API_EMAIL_ALLOWLIST, PI_API_FRONTEND_DIST, PI_API_DOCS, PI_API_ENV
    auth.py        # Google ID token check and the allowlist (require_user)
    errors.py      # the one error shape (ErrorBody); 429 for the daily cap
    request_id.py  # X-Request-ID on every response
    llm.py         # run_llm(): the shared agents runtime, the daily cap and the log lines (K2)
    frontend.py    # serves frontend/dist when it exists
    routers/       # endpoints: health.py, evidence.py (K4)
    schemas/       # Pydantic request/response models (evidence.py)
    services/      # calls into precursorintelligence.agents (evidence.py: Agent 2's corpus), BigQuery reads
```

## Endpoints

| Method and path (under `/api/v1`) | Sign-in | What it does |
|---|---|---|
| `GET /health` | no | `{"status": "ok"}` for Cloud Run's health checks (K1) |
| `POST /evidence/search` | yes, LLM (429 at the cap, 503 if the shared counter is down) | Agent 2, the Regulatory Evidence Retriever (K4): body `{"question": "...", "as_of": "YYYY-MM" or null}`, the question 1-500 characters; answers an `EvidenceSearchResponse`: Agent 2's `EvidenceSet` (exact quotes, each with its passage ID as `evidence_id`, and the claims they support; or `abstained: true` with the reason, a 200 too), plus `corpus_version`, `prompt_version` and `validation_failures` |

`POST /evidence/search` reads the corpus `agents/corpus/_current.json` points at, in the object store of
`configs/<PI_API_ENV>.yaml` (`dev` by default), on its first call. It goes through `run_llm` like every LLM
endpoint (the answer cache, the daily cap, the fallback, the `llm_call` and `agent_run` log lines); an `as_of` with
no wording in force is a 400 before any model call.

Tests: `tests/backend/`. Image: `docker/backend.Dockerfile` (`docker/README.md`): it runs
`uvicorn backend.app.main:app --factory --host 0.0.0.0 --port $PORT` (8080 by default, as on Cloud Run) from `/app`,
with the built React app at `frontend/dist/` under `PI_PROJECT_ROOT` (`/app`). Only the `agents` and `api` extras are
installed: anything the API imports belongs in one of them.

## Run it locally

```bash
PI_API_OAUTH_CLIENT_ID=<the OAuth client ID> PI_API_EMAIL_ALLOWLIST=you@example.com \
  uv run --extra api --extra agents uvicorn backend.app.main:app --factory --reload
```

`/api/v1/health` answers with no sign-in. The API docs (`/api/v1/docs`, `/api/v1/openapi.json`) are off unless
you add `PI_API_DOCS=true`; keep them off in prod. LLM endpoints need Google credentials
(`gcloud auth application-default login`) the first time one is called.

`main:app` is a factory, so uvicorn needs `--factory`. The container won't start without both sign-in variables,
so a CI `/api/v1/health` check must set them too (any non-empty values).

## Before real traffic

- **Set `PI_AGENTS_CACHE_BACKEND=gcs` on Cloud Run (L3).** The default, `memory`, gives each instance its own cap
  and cache, starting from zero on every cold start: fine locally, but then the daily run cap and the spend stop
  don't bound a day's spend. With `gcs`, both are shared in `precursor-intel-mlops-agents-cache` (D1, D3), which L2
  creates and `sa-api` writes. If the shared counter can't be reached, an LLM endpoint answers 503 rather than run
  uncounted.
- **Adding a user to the allowlist needs a new revision.** The allowlist is read when the app starts, and Cloud Run
  reads a secret exposed as an environment variable when an instance starts. So: add a secret version, then deploy
  a new revision (or restart the instances).

## Adding an endpoint

1. Write an `APIRouter` in `routers/`, with paths relative to `/api/v1` (`@router.get("/status")`).
2. Add it to one list in `main.py`:
   - `DATA_ROUTERS`: no LLM call (K5, K6). Sign-in is added for you.
   - `LLM_ROUTERS`: runs an agent (K3, K4). Sign-in and the 429 are added for you. Run the agent with
     `await run_llm(request, definition, body, data=...)`: it uses the shared runtime and the request id, so the
     daily cap and the JSON log lines (one per model call, one per run) come with it.
3. Raise `errors.ApiError(status, code, message)` for an error the user should see; `message` is shown to them.
   Anything else that goes wrong is a plain 500 with the request id, and the details go to the log.
4. Test it with a fake verifier (`create_app(settings, verifier=...)`, see `tests/backend/test_api_app.py`).
