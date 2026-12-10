"""A project names the Dockerfile stages its suites build (MCPs board task 9c6ee77d).

MCPs/pg-backup-sidecar's container suites build its Dockerfile's
``postgres-runtime`` stage, whose apt layer a cold node built inside fleet
job 4525c66e until the check was stopped at its budget. The project now
declares the stage, and the node runner builds it before the job's lease
(:mod:`fleet.core.image_fill`). These cases hold the declaration's grammar,
its round trip, and the shipped registry.
"""

from __future__ import annotations

import pytest
from platform_core.json_utils import JSONObject, JSONTypeError, JSONValue

from fleet.contracts.docker_stage import DockerStage, decode_docker_stages
from fleet.contracts.project import decode_project_config, encode_project_config
from fleet.contracts.workspace import decode_fleet_workspace
from tests._registry import shipped_document

#: pg-backup-sidecar's stage, as the registry declares it.
RUNTIME: DockerStage = DockerStage(
    dockerfile="pg-backup-sidecar/Dockerfile", target="postgres-runtime"
)


def _project(**extra: JSONValue) -> JSONObject:
    """A project row like pg-backup-sidecar's, with the keys given added to it."""
    row: JSONObject = {
        "worker_ram_gb": 0.5,
        "minimum_workers": 2,
        "expected_minutes": 10,
        "required_tags": [],
        "source": None,
    }
    return {**row, **extra}


class TestTheDeclaration:
    def test_it_is_empty_when_absent(self) -> None:
        assert decode_project_config(_project())["docker_stages"] == ()

    def test_each_stage_is_read_as_written_in_order(self) -> None:
        stages: list[JSONValue] = [
            {"dockerfile": "pg-backup-sidecar/Dockerfile", "target": "postgres-runtime"},
            {"dockerfile": "Dockerfile", "target": "base_2.x"},
        ]

        decoded = decode_project_config(_project(docker_stages=stages))["docker_stages"]

        assert decoded == (RUNTIME, DockerStage(dockerfile="Dockerfile", target="base_2.x"))

    @pytest.mark.parametrize("stages", [[], [{"dockerfile": "a/Dockerfile", "target": "t"}]])
    def test_it_round_trips_through_the_encoder(self, stages: list[JSONValue]) -> None:
        decoded = decode_project_config(_project(docker_stages=stages))

        assert encode_project_config(decoded)["docker_stages"] == stages
        assert decode_project_config(encode_project_config(decoded)) == decoded

    @pytest.mark.parametrize(
        ("value", "says"),
        [
            ("pg-backup-sidecar/Dockerfile", "project.docker_stages must be a list of stages"),
            (["pg-backup-sidecar/Dockerfile"], r"project.docker_stages\[0\] must be an object"),
            ([{"target": "postgres-runtime"}], "Missing required field 'dockerfile'"),
            ([{"dockerfile": "pg-backup-sidecar/Dockerfile"}], "Missing required field 'target'"),
            (
                [{"dockerfile": "", "target": "postgres-runtime"}],
                r"\[0\]\.dockerfile must name a file, not the repository root",
            ),
            ([{"dockerfile": "../Dockerfile", "target": "t"}], r"\[0\]\.dockerfile must be"),
            ([{"dockerfile": "/srv/Dockerfile", "target": "t"}], r"\[0\]\.dockerfile must be"),
            (
                [{"dockerfile": "Dockerfile", "target": "runtime; rm -rf /"}],
                r"\[0\]\.target must be a stage name",
            ),
            ([{"dockerfile": "Dockerfile", "target": "-runtime"}], r"\[0\]\.target must be"),
            (
                [
                    {"dockerfile": "Dockerfile", "target": "runtime"},
                    {"dockerfile": "Dockerfile", "target": "runtime"},
                ],
                r"project.docker_stages\[1\] repeats Dockerfile --target runtime",
            ),
        ],
    )
    def test_a_declaration_the_fill_could_not_build_is_refused_by_name(
        self, value: JSONValue, says: str
    ) -> None:
        with pytest.raises(JSONTypeError, match=says):
            decode_docker_stages(value)

    def test_one_dockerfile_may_name_two_stages(self) -> None:
        stages: list[JSONValue] = [
            {"dockerfile": "Dockerfile", "target": "runtime"},
            {"dockerfile": "Dockerfile", "target": "builder"},
        ]

        assert [stage["target"] for stage in decode_docker_stages(stages)] == [
            "runtime",
            "builder",
        ]


def test_pg_backup_sidecar_alone_declares_its_runtime_stage() -> None:
    workspace = decode_fleet_workspace(shipped_document())
    declared = {
        name: project["docker_stages"]
        for name, project in workspace["projects"].items()
        if project["docker_stages"]
    }

    assert declared == {"MCPs/pg-backup-sidecar": (RUNTIME,)}
