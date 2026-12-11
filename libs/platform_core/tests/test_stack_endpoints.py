"""Forming a service's url from its MCPs ``service.json`` manifest and this
repository's roster (MCPs board tasks c6fc4882, 50381dd9 and 6f2ba460)."""

from __future__ import annotations

import pathlib

import pytest

from platform_core.error_codes_tooling import StackEndpointErrorCode
from platform_core.errors import AppError
from platform_core.json_utils import InvalidJsonError, JSONTypeError, JSONValue, dump_json_str
from platform_core.mcp_testing import (
    DECLARED_FLEET_PORT,
    DECLARED_FLEET_URL,
    DECLARED_STACK_HOST,
    DECLARED_TASKBOARD_PORT,
    DECLARED_TASKBOARD_URL,
    stack_endpoint_files,
)
from platform_core.stack_endpoints import (
    FLEET_SERVICE,
    ROSTER_MACHINES_PATH,
    TASKBOARD_SERVICE,
    declared_url,
    service_manifest_path,
)

#: The roster file :func:`stack_endpoint_files` writes for the stack's host.
MACHINE = ROSTER_MACHINES_PATH / f"{DECLARED_STACK_HOST}.json"

#: The manifest file :func:`stack_endpoint_files` writes for the taskboard.
TASKBOARD_MANIFEST = service_manifest_path(TASKBOARD_SERVICE)

#: The manifest file :func:`stack_endpoint_files` writes for fleet-mcp.
FLEET_MANIFEST = service_manifest_path(FLEET_SERVICE)


def url(files: dict[pathlib.Path, str], service: str) -> str:
    """:func:`declared_url` over files held in memory."""
    return declared_url(lambda path: files[path], service)


def refusal(files: dict[pathlib.Path, str]) -> AppError[StackEndpointErrorCode]:
    """The error :func:`declared_url` raises for the taskboard."""
    with pytest.raises(AppError) as caught:
        url(files, TASKBOARD_SERVICE)
    return caught.value


def test_each_url_is_the_placed_hosts_address_at_the_declared_port() -> None:
    files = stack_endpoint_files()
    assert url(files, TASKBOARD_SERVICE) == DECLARED_TASKBOARD_URL
    assert url(files, FLEET_SERVICE) == DECLARED_FLEET_URL


def test_moving_a_service_moves_its_url_to_the_new_hosts_address() -> None:
    files = stack_endpoint_files()
    files[FLEET_MANIFEST] = dump_json_str(
        {
            "units": {
                FLEET_SERVICE: {
                    "hosts": ["elsewhere"],
                    "publish": {"port": DECLARED_FLEET_PORT},
                }
            }
        }
    )
    files[ROSTER_MACHINES_PATH / "elsewhere.json"] = dump_json_str({"tailnetIp": "100.64.0.8"})
    assert url(files, FLEET_SERVICE) == "http://100.64.0.8:8035/mcp"
    assert url(files, TASKBOARD_SERVICE) == DECLARED_TASKBOARD_URL


@pytest.mark.parametrize(
    "manifest",
    [
        {},
        {"units": []},
        {"units": {}},
        {"units": {TASKBOARD_SERVICE: "http://x"}},
        {"units": {TASKBOARD_SERVICE: {"hosts": [DECLARED_STACK_HOST], "publish": None}}},
        {"units": {TASKBOARD_SERVICE: {"hosts": [DECLARED_STACK_HOST], "publish": {}}}},
        {
            "units": {
                TASKBOARD_SERVICE: {
                    "hosts": [DECLARED_STACK_HOST],
                    "publish": {"port": "8033"},
                }
            }
        },
        {
            "units": {
                TASKBOARD_SERVICE: {
                    "hosts": [DECLARED_STACK_HOST],
                    "publish": {"port": True},
                }
            }
        },
        {
            "units": {
                TASKBOARD_SERVICE: {
                    "hosts": [DECLARED_STACK_HOST],
                    "publish": {"port": 0},
                }
            }
        },
        {
            "units": {
                TASKBOARD_SERVICE: {
                    "hosts": [DECLARED_STACK_HOST],
                    "publish": {"port": 65536},
                }
            }
        },
    ],
)
def test_a_manifest_without_a_valid_port_is_refused_naming_it_and_the_file(
    manifest: JSONValue,
) -> None:
    files = stack_endpoint_files()
    files[TASKBOARD_MANIFEST] = dump_json_str(manifest)
    caught = refusal(files)
    assert caught.code is StackEndpointErrorCode.UNDECLARED
    assert caught.message == f"{TASKBOARD_MANIFEST} declares no port for {TASKBOARD_SERVICE}"


@pytest.mark.parametrize(
    "hosts",
    [None, DECLARED_STACK_HOST, [], [DECLARED_STACK_HOST, "elsewhere"], [7], [""]],
)
def test_a_service_on_no_one_host_is_refused_naming_the_manifest(hosts: JSONValue) -> None:
    files = stack_endpoint_files()
    unit: dict[str, JSONValue] = {"publish": {"port": DECLARED_TASKBOARD_PORT}}
    if hosts is not None:
        unit["hosts"] = hosts
    files[TASKBOARD_MANIFEST] = dump_json_str({"units": {TASKBOARD_SERVICE: unit}})
    caught = refusal(files)
    assert caught.code is StackEndpointErrorCode.UNPLACED
    assert caught.message == f"{TASKBOARD_MANIFEST} places {TASKBOARD_SERVICE} on no one host"


@pytest.mark.parametrize("machine", [{}, {"tailnetIp": ""}, {"tailnetIp": 7}])
def test_a_host_the_roster_gives_no_address_is_refused_naming_its_file(
    machine: JSONValue,
) -> None:
    files = stack_endpoint_files()
    files[MACHINE] = dump_json_str(machine)
    caught = refusal(files)
    assert caught.code is StackEndpointErrorCode.UNADDRESSED
    assert caught.message == (
        f"{MACHINE} names no tailnetIp for {DECLARED_STACK_HOST}, where {TASKBOARD_SERVICE} runs"
    )


def test_a_manifest_that_is_not_json_raises_the_parse_error() -> None:
    files = stack_endpoint_files()
    files[TASKBOARD_MANIFEST] = "not json"
    with pytest.raises(InvalidJsonError):
        url(files, TASKBOARD_SERVICE)


def test_a_manifest_that_is_not_an_object_raises_the_type_error() -> None:
    files = stack_endpoint_files()
    files[TASKBOARD_MANIFEST] = "[]"
    with pytest.raises(JSONTypeError):
        url(files, TASKBOARD_SERVICE)
