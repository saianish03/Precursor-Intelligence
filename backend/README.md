# backend/: API service (FastAPI + LangChain agents) → Cloud Run `precursor-api`

Thin web layer. Business logic lives in `src/precursorintelligence/` (`serving/`, `agents/`); the backend imports it.

```
backend/
  app/
    main.py        # create_app(): routers, sign-in, error handlers, request ids, the React app (K1)
    settings.py    # PRECURSOR_OAUTH_CLIENT_ID, PRECURSOR_EMAIL_ALLOWLIST, PRECURSOR_FRONTEND_DIST
    auth.py        # Google ID token check and the allowlist (require_user)
    errors.py      # the one error shape (ErrorBody); 429 for the daily cap
    request_id.py  # X-Request-ID on every response
    llm.py         # run_llm(): the shared agents runtime, the daily cap and the log lines (K2)
    frontend.py    # serves frontend/dist when it exists
    routers/       # endpoints (health.py so far)
    schemas/       # Pydantic request/response models
    services/      # BigQuery reads, calls into precursorintelligence.serving / precursorintelligence.agents
```
Tests: `tests/backend/`. Image: `docker/backend.Dockerfile` (planned).

## Run it locally

```bash
PRECURSOR_OAUTH_CLIENT_ID=<the OAuth client ID> PRECURSOR_EMAIL_ALLOWLIST=you@example.com \
  uv run --extra api --extra agents uvicorn backend.app.main:app --factory --reload
```

`/api/v1/health` answers with no sign-in; the API docs are at `/api/v1/docs`. LLM endpoints need Google
credentials (`gcloud auth application-default login`) the first time one is called.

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
