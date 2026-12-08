from __future__ import annotations

import contextvars

from platform_core.request_context import request_id_var


def test_request_id_var_default() -> None:
    """A fresh context holds no request id, so a log line carries none."""
    ctx = contextvars.copy_context()

    def check() -> str:
        return request_id_var.get()

    assert ctx.run(check) == ""


def test_request_id_var_set_get() -> None:
    """A set id is the one read back in the same context."""
    token = request_id_var.set("test-request-123")
    try:
        assert request_id_var.get() == "test-request-123"
    finally:
        request_id_var.reset(token)


def test_request_id_var_reset() -> None:
    """Resetting the token restores the id that was there before."""
    original = request_id_var.get()
    token = request_id_var.set("temporary-id")
    assert request_id_var.get() == "temporary-id"

    request_id_var.reset(token)
    assert request_id_var.get() == original
