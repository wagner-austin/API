"""The id a log line carries for the unit of work it belongs to.

:mod:`platform_core.logging` attaches ``request_id`` to a JSON log record
whenever this variable holds one. It held the ASGI middleware that read an
``X-Request-ID`` header into it as well, until 2026-12-08, when the last
FastAPI service left API with the ML research archive (tag
``archive/2026-12-08-ml-research``); a tool that wants its lines grouped sets
the variable itself.
"""

from __future__ import annotations

from contextvars import ContextVar

# Context variable for request ID tracking across async boundaries.
request_id_var: ContextVar[str] = ContextVar("request_id", default="")

__all__ = [
    "request_id_var",
]
