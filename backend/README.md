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
    evidence.py    # evidence_of(): the month's evidence, opened once per instance (D2); 503 when it can't be read
    frontend.py    # serves frontend/dist when it exists
    routers/       # endpoints: health.py, data.py (K6: GET /status, /facilities, /facilities/{ccn}, /overview, /ops),
                   # evidence.py (K4: POST /evidence/search)
                   # ops_report.py (K5: GET /ops/report, Agent 3)
                   # brief.py (K3: POST /facilities/{ccn}/brief, POST /portfolio/brief)
    schemas/       # Pydantic request/response models
    services/      # BigQuery reads, calls into precursorintelligence.serving / precursorintelligence.agents
                   # (evidence.py: Agent 2's corpus and its search through run_llm)
```

## Endpoints

| Method and path (under `/api/v1`) | Sign-in | What it does |
|---|---|---|
| `GET /health` | no | `{"status": "ok"}` for Cloud Run's health checks (K1) |
| `GET /status`, `/facilities`, `/facilities/{ccn}`, `/overview`, `/ops` | yes | K6: the dashboard's data from the month's evidence, no LLM (503 `evidence_unavailable` when it can't be read) |
| `POST /evidence/search` | yes, LLM (429 at the cap, 503 if the shared counter is down or the corpus can't be read) | Agent 2, the Regulatory Evidence Retriever (K4): body `{"question": "...", "as_of": "YYYY-MM" or null}`, the question 1-500 characters; answers an `EvidenceSearchResponse`: Agent 2's `EvidenceSet` (exact quotes, each with its passage ID as `evidence_id`, and the claims they support; or `abstained: true` with the reason, a 200 too), plus `corpus_version` and `prompt_version`. Why the model's answers were refused (`validation_failures`) is only in the run's `agent_run` log line, found by the `X-Request-ID` |

`POST /evidence/search` reads the corpus `agents/corpus/_current.json` points at, in the object store of
`configs/<PI_API_ENV>.yaml` (`dev` by default), on its first call. It goes through `run_llm` like every LLM
endpoint (the answer cache, the daily cap, the fallback, the `llm_call` and `agent_run` log lines); an `as_of` with
no wording in force is a 400 before any model call.
A corpus that can't be read is a 503 `evidence_unavailable` (the reason is in the log).

**Before K4 answers in prod, the corpus must be published.** The data bucket holds `agents/evidence/` but no
`agents/corpus/` yet. Run `precursor-pipeline agents build-corpus --env prod` (G1) once, by hand, from a machine
with write access to the bucket: it writes `agents/corpus/<version>/` and then `_current.json`, last. From then on
L10's `cms_nh_agents` DAG rebuilds it after each monthly publish when its version changes. A running instance keeps
the corpus it loaded; a new one is picked up by the next instance.

Tests: `tests/backend/`. Image: `docker/backend.Dockerfile` (`docker/README.md`): it runs
`uvicorn backend.app.main:app --factory --host 0.0.0.0 --port $PORT` (8080 by default, as on Cloud Run) from `/app`,
with the built React app at `frontend/dist/` under `PI_PROJECT_ROOT` (`/app`). Only the `agents` and `api` extras are
installed: anything the API imports belongs in one of them.

## Run it locally

```bash
PI_API_OAUTH_CLIENT_ID=<the OAuth client ID> PI_API_EMAIL_ALLOWLIST=you@example.com \
  uv run --extra api --extra agents uvicorn backend.app.main:app --factory --reload
```

`/api/v1/health` answers with no sign-in. The data endpoints read the evidence from the object store of
`configs/<PI_API_ENV>.yaml`: `./data` by default (`dev`, after a local `build-evidence`), or the data bucket with
`PI_API_ENV=prod` (needs `gcloud auth application-default login`). The API docs (`/api/v1/docs`, `/api/v1/openapi.json`) are off unless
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
- **The month's briefs are pre-built on the VM (L11).** Agent 4 summarises only briefs already in the cache (H2), so
  the `cms_nh_agents` DAG's `prebuild_briefs` task runs `precursor-pipeline agents prebuild-briefs --env prod` (with
  `PI_AGENTS_CACHE_BACKEND=gcs`, as `sa-pipeline`) after each month's evidence. It caches Agent 1's `overview` brief
  of the demo book (`configs/demo_book.yaml`, first) and of the month's 50 riskiest under the key a
  `POST /facilities/{ccn}/brief` reads, on its own run limit and its own $3 spend stop, never the users' daily cap.
  By hand: `docs/runbooks/vm.md` section 15. A rerun skips what is cached; `--top`, `--book`, `--book-top-n` and
  `--concurrency` override `prebuild` in `configs/agents_runtime.yaml`. Both this endpoint and the pre-build build
  their request with `facility_investigation.brief_request`; when Agent 2 joins (`retriever=`, `regulation=`), pass
  it to both, or the keys stop matching (`tests/backend/test_api_brief.py` serves a pre-built brief as a cache hit).
- **Adding a user to the allowlist needs a new revision.** The allowlist is read when the app starts, and Cloud Run
  reads a secret exposed as an environment variable when an instance starts. So: add a secret version, then deploy
  a new revision (or restart the instances).

## `/ops` and `/ops/report` answer 503 differently

Both read the month's ops files (`ops_status`, `ops_gates`, `ops_evaluation`).

- `GET /api/v1/ops` (no LLM, the model page) answers **503** `evidence_outdated` when the gates **or** the
  evaluation file is missing: its page shows both.
- `GET /api/v1/ops/report` (Agent 3, an AI answer) answers **503** `evidence_outdated` only when **none** of the
  three files is there. When some are missing it still answers, and the report says which (`missing`) and what
  that leaves unknown (with no `ops_status`, drift wasn't checked). The 503 comes before the run, so it isn't
  counted against the daily cap.

## Adding an endpoint

1. Write an `APIRouter` in `routers/`, with paths relative to `/api/v1` (`@router.get("/status")`).
2. Add it to one list in `main.py`:
   - `DATA_ROUTERS`: no LLM call (K6). Sign-in is added for you. Read the month with
     `evidence = await evidence_of(request)` (`evidence.tools`, the agents' tools; `evidence.source`, the tables,
     manifest and ops files).
   - `LLM_ROUTERS`: runs an agent (K3, K4, K5). Sign-in and the 429 are added for you. Run the agent with
     `await run_llm(request, definition, body, data=...)`: it uses the shared runtime and the request id, so the
     daily cap and the JSON log lines (one per model call, one per run) come with it.
3. Raise `errors.ApiError(status, code, message)` for an error the user should see; `message` is shown to them.
   Anything else that goes wrong is a plain 500 with the request id, and the details go to the log.
4. Test it with a fake verifier (`create_app(settings, verifier=...)`, see `tests/backend/test_api_app.py`).
