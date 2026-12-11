"""Where the MCPs stack's services are reached from this machine.

ONE DECLARATION, READ, NOT COPIED. Each service in the MCPs repository
declares its placed hosts and published port once, in its own
``<service>/service.json`` manifest (MCPs board tasks 764e4255, 6f2ba460).
Tools in this monorepo that call the stack used to carry their own literal
instead, ``http://127.0.0.1:8033/mcp``, which was right while the hub
forwarded each moved service's port to diphtheria. The hub stopped on
2026-09-24 (MCPs board task c6fc4882), and the literal failed every
``pre-push`` enrolment and every wake-bridge cycle at once; a second copy of
an address is a second place for it to go stale, so this module reads the
manifest directly.

THE ADDRESS IS FORMED, NEVER WRITTEN (MCPs board task 50381dd9). Every
stack host publishes its services on its own roster ``tailnetIp``, so a
service's url is the manifest's published port at the address of the one host
its manifest places it on, read from this repository's fleet roster,
``tools/fleet/registry/machines/<host>.json``. The MCPs readers form it the
same way (MCPs ``packages/fleet-tools`` ``stack_endpoints``).

The caller passes its own file seam, which this module reads both files
through, the way :mod:`platform_core.session_label` already reads the
stack's ``.env``: the seams stay in the packages that own them.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import Final

from platform_core.error_codes_tooling import StackEndpointErrorCode
from platform_core.errors import AppError
from platform_core.json_utils import JSONObject, JSONValue, load_json_str, narrow_json_to_dict

#: The MCPs checkout beside this one, where each service's ``service.json`` lives.
MCPS_ROOT: Final = pathlib.Path.home() / "PROJECTS" / "MCPs"

#: This repository's fleet roster, one file per machine.
ROSTER_MACHINES_PATH: Final = (
    pathlib.Path.home() / "PROJECTS" / "API" / "tools" / "fleet" / "registry" / "machines"
)

#: The manifest's unit name for the taskboard.
TASKBOARD_SERVICE: Final = "taskboard-mcp"

#: The manifest's unit name for fleet-mcp, whose dispatch queue the fleet
#: agent's ticks claim from.
FLEET_SERVICE: Final = "fleet-mcp"


def service_manifest_path(service: str) -> pathlib.Path:
    """Where ``service`` declares its units, hosts and published port.

    Args:
        service: The service directory and unit name, e.g. :data:`TASKBOARD_SERVICE`.

    Returns:
        ``<MCPS_ROOT>/<service>/service.json``.
    """
    return MCPS_ROOT / service / "service.json"


def _field(document: JSONObject, *path: str) -> JSONValue | None:
    """One value nested in a JSON object, or None where any step is absent."""
    value: JSONValue | None = document
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def declared_url(read_text: Callable[[pathlib.Path], str], service: str) -> str:
    """The url a service is reached at: its manifest port at its placed host's address.

    Args:
        read_text: Reads a UTF-8 file whole.
        service: The service's name, e.g. :data:`TASKBOARD_SERVICE`.

    Returns:
        ``http://<tailnetIp>:<port>/mcp``.

    Raises:
        InvalidJsonError: When a file is not JSON.
        JSONTypeError: When a file is not an object.
        AppError: ``STACK_ENDPOINT_UNDECLARED`` when the service manifest gives
            the unit no valid integer port, ``STACK_ENDPOINT_UNPLACED`` when
            the manifest puts it on no one host, and
            ``STACK_ENDPOINT_UNADDRESSED`` when that host's roster file names
            no tailnetIp, each naming the service and the file.
    """
    manifest = service_manifest_path(service)
    document = narrow_json_to_dict(load_json_str(read_text(manifest)))
    port = _field(document, "units", service, "publish", "port")
    if not isinstance(port, int) or isinstance(port, bool) or port < 1 or port > 65535:
        raise AppError(
            code=StackEndpointErrorCode.UNDECLARED,
            message=f"{manifest} declares no port for {service}",
        )
    hosts = _field(document, "units", service, "hosts")
    if (
        not isinstance(hosts, list)
        or len(hosts) != 1
        or not isinstance(hosts[0], str)
        or hosts[0] == ""
    ):
        raise AppError(
            code=StackEndpointErrorCode.UNPLACED,
            message=f"{manifest} places {service} on no one host",
        )
    machine = ROSTER_MACHINES_PATH / f"{hosts[0]}.json"
    address = _field(narrow_json_to_dict(load_json_str(read_text(machine))), "tailnetIp")
    if not isinstance(address, str) or address == "":
        raise AppError(
            code=StackEndpointErrorCode.UNADDRESSED,
            message=f"{machine} names no tailnetIp for {hosts[0]}, where {service} runs",
        )
    return f"http://{address}:{port}/mcp"


__all__ = [
    "FLEET_SERVICE",
    "MCPS_ROOT",
    "ROSTER_MACHINES_PATH",
    "TASKBOARD_SERVICE",
    "declared_url",
    "service_manifest_path",
]
