"""Shared test helpers for ASGI in-process testing across httpx versions."""

from __future__ import annotations

from typing import Any

import httpx


def asgi_transport(app: Any) -> httpx.ASGITransport:
    """Wrap a FastAPI/Starlette ASGI app in httpx.ASGITransport."""
    return httpx.ASGITransport(app=app)
