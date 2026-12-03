"""Verify the distributor's inventory against the daemon used by real checks.

The inventory lives beside the staged toolchain script. Its producer is
MCPs' canonical test-image distribution; this consumer owns no service list.
The fleet provisions jq in both the NixOS and Ubuntu worker toolchains.
"""

from __future__ import annotations

import shlex

#: Strict wire validation before any value enters a Docker argument vector.
#: Names cannot contain whitespace, so the validated image rows have exactly
#: two fields. Image IDs are Docker's content-addressed sha256 identifiers.
INVENTORY_FILTER = """
if length == 1 then .[0] else error("expected one inventory document") end |
if type == "object"
  and keys == ["images", "network", "version"]
  and .version == 1
  and (.network | type == "string" and test("^[A-Za-z0-9][A-Za-z0-9_.-]*$"))
  and (.images | type == "array" and length > 0)
  and all(.images[];
    type == "object" and keys == ["gpu", "id", "name"]
    and (.gpu | type == "boolean")
    and (.name | type == "string" and test("^[A-Za-z0-9][A-Za-z0-9_./:@-]*$"))
    and (.id | type == "string" and test("^sha256:[0-9a-f]{64}$")))
  and (([.images[].name] | unique | length) == (.images | length))
then . else error("invalid distributed test-image inventory") end
""".strip()

#: Run inside the existing toolchain probe, whose unit function is the one
#: authority for the check account and daemon. Read the file once; a concurrent
#: atomic distributor replacement cannot mix two inventories in one probe.
STACK_PROBE_BODY = (
    "stack_gpu_images=\n"
    "stack_ready() {\n"
    f"  inventory=$(jq -sce {shlex.quote(INVENTORY_FILTER)}"
    ' "$(dirname "$0")/test-images.json") || return 1\n'
    "  network=$(printf '%s\\n' \"$inventory\" | jq -r .network) || return 1\n"
    '  unit docker network inspect "$network" > /dev/null || return 1\n'
    "  rows=$(printf '%s\\n' \"$inventory\""
    " | jq -r '.images[] | [.name, .id] | @tsv') || return 1\n"
    "  printf '%s\\n' \"$rows\" | while read -r image expected; do\n"
    "    actual=$(unit docker image inspect --format '{{.Id}}' \"$image\") || return 1\n"
    '    [ "$actual" = "$expected" ] || return 1\n'
    "  done || return 1\n"
    "  v=$(unit docker version --format '{{.Server.Version}}') || return 1\n"
    "  stack_gpu_images=$(printf '%s\\n' \"$inventory\""
    " | jq -r '.images[] | select(.gpu) | .id')\n"
    "}\n"
    "if stack_ready 2>/dev/null; then\n"
    "  printf 'stack=yes=%s\\n' \"$v\"\n"
    "else\n"
    "  printf 'stack=no=\\n'\n"
    "fi\n"
    "stack_gpu_ready() {\n"
    '  [ -z "$stack_gpu_images" ] && return 0\n'
    "  printf '%s\\n' \"$stack_gpu_images\" | while read -r image; do\n"
    "    card=$(unit docker run --label io.corvis.fleet.probe=stack-gpu"
    " --pull=never --rm --network none --gpus all"
    ' --entrypoint python "$image" -m mcp_shared_py.cuda 2>/dev/null) || return 1\n'
    "    case \"$card\" in ''|*[!0-9]*|0*) return 1 ;; esac\n"
    "  done\n"
    "}\n"
)


__all__ = ["INVENTORY_FILTER", "STACK_PROBE_BODY"]
