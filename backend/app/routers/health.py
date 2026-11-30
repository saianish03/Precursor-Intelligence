"""``GET /api/v1/health``: the one endpoint with no sign-in (Cloud Run's health check and uptime checks)."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(tags=["health"])


class Health(BaseModel):
    status: Literal["ok"]


@router.get("/health")
async def health() -> Health:
    return Health(status="ok")
