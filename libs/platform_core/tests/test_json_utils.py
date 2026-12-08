"""Turning JSON text into values, and reporting the text that is not JSON.

Splitting this file: the narrowing helpers moved to test_json_narrowing.py
and the field readers to test_json_fields.py when the three roles together
crossed the 600-line ceiling. The FastAPI handler cases that mapped an
InvalidJsonError to a 400 response left with platform_core.fastapi on
2026-12-08, when the ML research archive took the last service that served
HTTP.
"""

from __future__ import annotations

import pytest

from platform_core.json_utils import (
    InvalidJsonError,
    JSONValue,
    dump_json_str,
    load_json_bytes,
    load_json_str,
)


def test_dump_json_str_valid() -> None:
    data: JSONValue = {"a": 1, "b": ["x", 2]}
    result = dump_json_str(data)
    assert type(result) is str
    parsed: JSONValue = load_json_str(result)
    assert parsed == data


def test_dump_json_str_non_compact() -> None:
    data: JSONValue = {"a": 1}
    result = dump_json_str(data, compact=False)
    assert type(result) is str
    parsed: JSONValue = load_json_str(result)
    assert parsed == data


def test_dump_json_str_with_indent() -> None:
    data: JSONValue = {"a": 1, "b": 2}
    result = dump_json_str(data, indent=2)
    assert type(result) is str
    assert "\n" in result  # Indented JSON has newlines
    assert "  " in result  # 2-space indentation
    parsed: JSONValue = load_json_str(result)
    assert parsed == data


def test_load_json_str_valid() -> None:
    val: JSONValue = load_json_str('{"a": 1, "b": ["x", 2]}')
    assert type(val) is dict
    assert val["a"] == 1


def test_load_json_str_invalid() -> None:
    with pytest.raises(InvalidJsonError):
        load_json_str("{")


def test_load_json_bytes_valid() -> None:
    val: JSONValue = load_json_bytes(b'["x", 1]')
    assert type(val) is list
    assert val[0] == "x"
