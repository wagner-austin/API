"""Tests for correlation header helpers."""

from __future__ import annotations

from platform_core.http_utils import add_correlation_header


class TestAddCorrelationHeader:
    def test_it_sets_the_header_on_a_copy(self) -> None:
        original = {"Accept": "application/json"}

        result = add_correlation_header(original, "abc123")

        assert result == {"Accept": "application/json", "X-Request-ID": "abc123"}
        assert original == {"Accept": "application/json"}

    def test_none_headers_yield_just_the_correlation_header(self) -> None:
        assert add_correlation_header(None, "abc123") == {"X-Request-ID": "abc123"}

    def test_the_header_name_is_configurable(self) -> None:
        result = add_correlation_header({}, "abc123", header_name="X-Trace")

        assert result == {"X-Trace": "abc123"}


__all__ = ["TestAddCorrelationHeader"]
