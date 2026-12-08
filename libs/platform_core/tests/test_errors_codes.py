"""Tests for errors: the platform's error codes and the exception that carries one."""

from __future__ import annotations

from platform_core.errors import AppError, ErrorCode, ErrorCodeBase


class ServiceErrorCode(ErrorCodeBase):
    ITEM_MISSING = "ITEM_MISSING"


def test_config_error_renders_as_its_own_value() -> None:
    """A StrEnum member is its own string, in str() and in an f-string alike."""
    assert ErrorCode.CONFIG_ERROR == "CONFIG_ERROR"
    assert str(ErrorCode.CONFIG_ERROR) == "CONFIG_ERROR"
    assert f"{ErrorCode.CONFIG_ERROR}" == "CONFIG_ERROR"


def test_app_error_carries_code_and_message() -> None:
    """AppError keeps the code it was raised with and uses the message as its text."""
    error = AppError(code=ErrorCode.CONFIG_ERROR, message="missing key")

    assert error.code is ErrorCode.CONFIG_ERROR
    assert error.message == "missing key"
    assert str(error) == "missing key"


def test_app_error_supports_custom_error_code_base() -> None:
    """AppError accepts any ErrorCodeBase family, not only the platform's own."""
    error = AppError(ServiceErrorCode.ITEM_MISSING, "missing item")

    assert error.code is ServiceErrorCode.ITEM_MISSING
    assert error.message == "missing item"
