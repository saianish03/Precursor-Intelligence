"""Serving the built React app (docs/adr/0001-ui-hosting-and-auth.md decision 1), when ``frontend/dist`` exists.

- Hashed files under ``/assets/`` are cached for a year (``immutable``).
- Any other path outside ``/api/`` is a file at the top of ``dist`` (``favicon.svg``) or else ``index.html``, so the
  app's own routes (``/facilities/145584``) load on a refresh or a shared link. Both are ``no-cache``, so a deploy
  reaches users on their next load.
- A path under ``/api/`` that no endpoint answers stays a 404 in the error shape, never ``index.html``.

The app's files need no sign-in: the data comes only from the API, which checks it.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException
from starlette.responses import Response
from starlette.types import Scope

ASSETS_CACHE = "public, max-age=31536000, immutable"
NO_CACHE = "no-cache"


class _Assets(StaticFiles):
    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        if response.status_code == 200:
            response.headers["Cache-Control"] = ASSETS_CACHE
        return response


def install_frontend(app: FastAPI, dist: Path) -> bool:
    """Serve ``dist`` if it has an ``index.html``; returns whether it does."""
    dist = dist.resolve()
    index = dist / "index.html"
    if not index.is_file():
        return False
    if (dist / "assets").is_dir():
        app.mount("/assets", _Assets(directory=dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    async def _app(path: str) -> FileResponse:
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404)
        candidate = (dist / path).resolve()
        if path and candidate.is_file() and candidate.parent == dist:
            return FileResponse(candidate, headers={"Cache-Control": NO_CACHE})
        return FileResponse(index, headers={"Cache-Control": NO_CACHE})

    return True
