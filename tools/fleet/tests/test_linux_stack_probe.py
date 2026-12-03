"""Execute inventory admission against independently recorded Docker answers."""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

import pytest
from platform_core.json_utils import dump_json_str

from fleet.core.linux_stack_probe import STACK_PROBE_BODY

#: Invented immutable Docker IDs, distinct so checking only the first image
#: cannot satisfy the stale-second-image case.
FIRST_ID = "sha256:" + "a" * 64
SECOND_ID = "sha256:" + "b" * 64


def inventory_text() -> str:
    """Encode the two-image input independently of the production validator."""
    return dump_json_str(
        {
            "version": 1,
            "network": "worker-test-network",
            "images": [
                {"name": "registry.invalid/first:v1", "id": FIRST_ID, "gpu": False},
                {"name": "registry.invalid/second:v2", "id": SECOND_ID, "gpu": True},
            ],
        },
        compact=False,
    )


def run_probe(
    tmp_path: Path,
    inventory: str,
    *,
    second_id: str = SECOND_ID,
    second_status: int = 0,
    gpu_status: int | None = None,
    gpu_reading: str = "4096",
) -> tuple[str, str]:
    """Run the actual shell and jq, with a recording Docker executable.

    Args:
        tmp_path: Real inventory, executable, script and call log directory.
        inventory: Exact bytes received from a distributor.
        second_id: Independent daemon reading for the second image.
        second_status: Actual process exit for the second image inspection.
        gpu_status: Run GPU admission with this real process exit, or leave it unasked.
        gpu_reading: Independent stdout of the image's CUDA measurement command.

    Returns:
        Exact probe output and the complete Docker command log.
    """
    (tmp_path / "test-images.json").write_text(inventory, encoding="utf-8")
    calls = tmp_path / "calls"
    calls.write_text("", encoding="utf-8")
    docker = tmp_path / "docker"
    docker.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$*\" >> '{calls}'\n"
        'case "$*" in\n'
        "  'network inspect worker-test-network') exit 0 ;;\n"
        f"  'image inspect --format {{{{.Id}}}} registry.invalid/first:v1') echo '{FIRST_ID}' ;;\n"
        f"  'image inspect --format {{{{.Id}}}} registry.invalid/second:v2')"
        f" echo '{second_id}'; exit {second_status} ;;\n"
        "  'version --format {{.Server.Version}}') echo 29.9.1 ;;\n"
        '  run\\ *) case "${12}" in\n'
        f"    '{FIRST_ID}') printf '4096\\n' ;;\n"
        f"    '{SECOND_ID}') printf '%s\\n' {shlex.quote(gpu_reading)};"
        f" exit {gpu_status} ;;\n"
        "    *) exit 19 ;; esac ;;\n"
        "  *) exit 19 ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    script = tmp_path / "probe.sh"
    gpu_probe = (
        "if stack_gpu_ready; then printf 'gpu=yes\\n'; else printf 'gpu=no\\n'; fi\n"
        if gpu_status is not None
        else ""
    )
    script.write_text(
        f"set -eu\nPATH='{tmp_path}':$PATH\nunit() {{ \"$@\"; }}\n"
        + STACK_PROBE_BODY
        + gpu_probe
        + "printf 'continued\\n'\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        ["/bin/sh", str(script)], capture_output=True, text=True, check=False, timeout=10
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    return result.stdout, calls.read_text(encoding="utf-8")


def test_every_verified_image_is_asked_before_admission(tmp_path: Path) -> None:
    output, calls = run_probe(tmp_path, inventory_text())
    assert output == "stack=yes=29.9.1\ncontinued\n"
    assert calls.splitlines() == [
        "network inspect worker-test-network",
        "image inspect --format {{.Id}} registry.invalid/first:v1",
        "image inspect --format {{.Id}} registry.invalid/second:v2",
        "version --format {{.Server.Version}}",
    ]


def test_a_changed_second_image_refuses_without_asking_the_version(tmp_path: Path) -> None:
    output, calls = run_probe(tmp_path, inventory_text(), second_id=FIRST_ID)
    assert output == "stack=no=\ncontinued\n"
    assert calls.splitlines() == [
        "network inspect worker-test-network",
        "image inspect --format {{.Id}} registry.invalid/first:v1",
        "image inspect --format {{.Id}} registry.invalid/second:v2",
    ]


def test_a_failed_second_inspection_refuses_even_when_stdout_matches(tmp_path: Path) -> None:
    output, calls = run_probe(tmp_path, inventory_text(), second_status=19)
    assert output == "stack=no=\ncontinued\n"
    assert calls.splitlines() == [
        "network inspect worker-test-network",
        "image inspect --format {{.Id}} registry.invalid/first:v1",
        "image inspect --format {{.Id}} registry.invalid/second:v2",
    ]


@pytest.mark.parametrize(("status", "answer"), [(0, "yes"), (27, "no")])
def test_gpu_admission_checks_the_declared_gpu_image_after_a_cpu_image(
    tmp_path: Path, status: int, answer: str
) -> None:
    output, calls = run_probe(tmp_path, inventory_text(), gpu_status=status)
    assert output == f"stack=yes=29.9.1\ngpu={answer}\ncontinued\n"
    assert calls.splitlines() == [
        "network inspect worker-test-network",
        "image inspect --format {{.Id}} registry.invalid/first:v1",
        "image inspect --format {{.Id}} registry.invalid/second:v2",
        "version --format {{.Server.Version}}",
        "run --label io.corvis.fleet.probe=stack-gpu --pull=never --rm --network none"
        f" --gpus all --entrypoint python {SECOND_ID}"
        " -m mcp_shared_py.cuda",
    ]


def test_an_inventory_with_only_cpu_images_adds_no_gpu_runtime_requirement(tmp_path: Path) -> None:
    inventory = inventory_text().replace('"gpu": true', '"gpu": false')
    output, calls = run_probe(tmp_path, inventory, gpu_status=27)
    assert output == "stack=yes=29.9.1\ngpu=yes\ncontinued\n"
    assert calls.splitlines() == [
        "network inspect worker-test-network",
        "image inspect --format {{.Id}} registry.invalid/first:v1",
        "image inspect --format {{.Id}} registry.invalid/second:v2",
        "version --format {{.Server.Version}}",
    ]


def test_a_later_gpu_runtime_refusal_cannot_be_masked_by_the_first_image(tmp_path: Path) -> None:
    inventory = inventory_text().replace('"gpu": false', '"gpu": true')
    output, calls = run_probe(tmp_path, inventory, gpu_status=27)
    assert output == "stack=yes=29.9.1\ngpu=no\ncontinued\n"
    assert calls.splitlines() == [
        "network inspect worker-test-network",
        "image inspect --format {{.Id}} registry.invalid/first:v1",
        "image inspect --format {{.Id}} registry.invalid/second:v2",
        "version --format {{.Server.Version}}",
        "run --label io.corvis.fleet.probe=stack-gpu --pull=never --rm --network none"
        f" --gpus all --entrypoint python {FIRST_ID}"
        " -m mcp_shared_py.cuda",
        "run --label io.corvis.fleet.probe=stack-gpu --pull=never --rm --network none"
        f" --gpus all --entrypoint python {SECOND_ID}"
        " -m mcp_shared_py.cuda",
    ]


@pytest.mark.parametrize(
    "reading", ["", "0", "00", "04096", "-1", "1.5", "4096\n42", "banner\n4096", " 4096"]
)
def test_a_device_node_without_a_valid_cuda_measurement_is_not_gpu_ready(
    tmp_path: Path, reading: str
) -> None:
    """Device exposure alone cannot attest the image's CUDA runtime."""
    output, _calls = run_probe(tmp_path, inventory_text(), gpu_status=0, gpu_reading=reading)
    assert output == "stack=yes=29.9.1\ngpu=no\ncontinued\n"


@pytest.mark.parametrize(
    "inventory",
    [
        "null",
        "[]",
        "{}",
        "{",
        "true",
        inventory_text() + inventory_text(),
        inventory_text().replace('"version": 1', '"version": true'),
        inventory_text().replace('"version": 1', '"version": 2'),
        inventory_text().replace('"version": 1', '"extra": 1, "version": 1'),
        inventory_text().replace("worker-test-network", "network; touch forbidden"),
        inventory_text().replace("registry.invalid/second:v2", "registry.invalid/first:v1"),
        inventory_text().replace("registry.invalid/second:v2", "--privileged"),
        inventory_text().replace(SECOND_ID, "latest"),
        inventory_text().replace('"gpu": true', '"gpu": "true"'),
        inventory_text().replace(', "gpu": true', ""),
        inventory_text().replace('"network": "worker-test-network"', '"network": 1'),
    ],
)
def test_invalid_inventory_reaches_no_daemon(tmp_path: Path, inventory: str) -> None:
    output, calls = run_probe(tmp_path, inventory)
    assert output == "stack=no=\ncontinued\n"
    assert calls == ""


@pytest.mark.parametrize("both_gpu", [False, True])
def test_every_cuda_probe_declares_its_auditable_purpose(tmp_path: Path, both_gpu: bool) -> None:
    """The audit's explicit purpose row covers every ephemeral GPU reader."""
    inventory = inventory_text()
    if both_gpu:
        inventory = inventory.replace('"gpu": false', '"gpu": true')
    output, calls = run_probe(tmp_path, inventory, gpu_status=0)
    assert output == "stack=yes=29.9.1\ngpu=yes\ncontinued\n"
    runs = [shlex.split(line) for line in calls.splitlines() if line.startswith("run ")]
    assert len(runs) == (2 if both_gpu else 1)
    labels = [
        [args[index + 1] for index, value in enumerate(args) if value == "--label"]
        for args in runs
    ]
    assert labels == [["io.corvis.fleet.probe=stack-gpu"] for _run in runs]
