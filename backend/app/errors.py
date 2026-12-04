"""One error shape for every endpoint (docs/AGENTS_PLAN.md K1; ``ErrorBody`` in frontend/src/api/openapi.yaml):

    {"error": {"code": "...", "message": "...", "request_id": "...", "retry_after_s": null}}

``message`` is safe to show to the user. No stack trace or exception text ever reaches a caller: an unexpected
error is logged with its request id and answered with a plain 500. A request that fails its checks gets a 400 that
names each failing field and the reason, but never echoes the values sent.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from precursorintelligence.agents.counter import CounterUnavailable, DailyCapReached
from precursorintelligence.agents.runner import AgentInputError, FallbackInvalid

from .request_id import REQUEST_ID_HEADER, request_id_of

log = logging.getLogger(__name__)


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str
    retry_after_s: int | None = None


class ErrorBody(BaseModel):
    error: ErrorDetail


class ApiError(Exception):
    """Raised by an endpoint or a dependency to answer with the error shape."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        retry_after_s: int | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message
        self.retry_after_s = retry_after_s
        self.headers = headers or {}


def error_response(request: Request, error: ApiError) -> JSONResponse:
    rid = request_id_of(request)
    body = ErrorBody(
        error=ErrorDetail(
            code=error.code,
            message=error.message,
            request_id=rid,
            retry_after_s=error.retry_after_s,
        )
    )
    return JSONResponse(
        body.model_dump(mode="json"),
        status_code=error.status,
        headers={**error.headers, REQUEST_ID_HEADER: rid},
    )


def seconds_until_utc_midnight(now: datetime | None = None) -> int:
    """When the daily counter starts a new day (it counts by UTC date)."""
    now = now or datetime.now(UTC)
    midnight = datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), UTC)
    return max(1, int((midnight - now).total_seconds() + 0.999))


MAX_FIELDS = 10
"""The failing fields a 400 names; the rest are counted."""


def _fields(errors: list[Any]) -> str:
    """'body.ccn: String should match pattern ...; ...', from Pydantic's errors, without the input values."""
    parts = []
    for e in errors[:MAX_FIELDS]:
        where = ".".join(str(p) for p in e.get("loc", ())) or "request"
        parts.append(f"{where}: {e.get('msg', 'is invalid')}")
    if (
        len(errors) > MAX_FIELDS
    ):  # a long list (a book of bad CCNs) doesn't make the 400 as long as the request
        parts.append(f"and {len(errors) - MAX_FIELDS} more")
    return "; ".join(parts)


_STATUS_CODES = {404: "not_found", 405: "method_not_allowed"}


def install_error_handlers(app: FastAPI, *, now: Any = None) -> None:
    """``now``: the clock for a 429's retry time (tests pass a fixed one)."""

    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError) -> JSONResponse:
        return error_response(request, exc)

    @app.exception_handler(RequestValidationError)
    async def _invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        return error_response(
            request,
            ApiError(400, "invalid_request", f"Invalid request: {_fields(list(exc.errors()))}."),
        )

    @app.exception_handler(AgentInputError)
    async def _invalid_agent_input(request: Request, exc: AgentInputError) -> JSONResponse:
        # the runner's message includes the input; only the fields and reasons go back
        cause = exc.__cause__
        detail = (
            _fields(cause.errors())
            if isinstance(cause, ValidationError)
            else "the input was refused"
        )
        return error_response(request, ApiError(400, "invalid_input", f"Invalid input: {detail}."))

    @app.exception_handler(DailyCapReached)
    async def _capped(request: Request, exc: DailyCapReached) -> JSONResponse:
        wait = seconds_until_utc_midnight(now() if now else None)
        what = (
            "daily limit of AI answers"
            if exc.reason == "runs"
            else "daily spending limit for AI answers"
        )
        return error_response(
            request,
            ApiError(
                429,
                "daily_cap",
                f"The {what} has been reached. It resets at midnight UTC; try again then.",
                retry_after_s=wait,
                headers={"Retry-After": str(wait)},
            ),
        )

    @app.exception_handler(FallbackInvalid)
    async def _fallback_invalid(request: Request, exc: FallbackInvalid) -> JSONResponse:
        # the template's answer failed its own checks (B9): our bug, never served
        log.error(
            "request %s: %s's fallback answer failed its checks: %s",
            request_id_of(request),
            exc.agent,
            list(exc.problems),
        )
        return error_response(
            request,
            ApiError(
                500,
                "fallback_invalid",
                "An answer couldn't be produced. Please try again later, quoting the request id.",
            ),
        )

    @app.exception_handler(CounterUnavailable)
    async def _counter_unavailable(request: Request, exc: CounterUnavailable) -> JSONResponse:
        # the shared daily counter (D3) can't count the run, so it isn't made
        log.error("request %s: %s", request_id_of(request), exc)
        return error_response(
            request,
            ApiError(
                503,
                "daily_cap_unavailable",
                "AI answers can't be checked against the daily limit right now. Try again in a minute.",
                retry_after_s=60,
                headers={"Retry-After": "60"},
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = _STATUS_CODES.get(exc.status_code, "http_error")
        message = "Not found." if exc.status_code == 404 else "That request isn't allowed here."
        return error_response(
            request, ApiError(exc.status_code, code, message, headers=dict(exc.headers or {}))
        )

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error (request %s)", request_id_of(request))
        return error_response(
            request,
            ApiError(
                500,
                "internal_error",
                "Something went wrong on our side. Try again, or quote the request id.",
            ),
        )
