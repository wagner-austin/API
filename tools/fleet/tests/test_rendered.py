"""The fleet projects a rendering repository's default branch renders (MCPs board task 304d16c4).

The hub reads them through its real git: :class:`tests._hub_and_node.HubAndNode`
points the declared https remote at a repository each case commits, so a
pass shows the rows come from the fetched head, keyed and in the render's
order, and every refusal is a line, which leaves the last publication
standing, rather than a publication without the repository's rows.
"""

from __future__ import annotations

import pathlib

import pytest
from platform_core.errors import AppError, FleetErrorCode
from platform_core.json_utils import JSONObject, dump_json_str

from fleet.cli import _config, hub_passes
from fleet.contracts.workspace import FleetWorkspace
from fleet.core import _test_hooks, rendered
from tests._git_fixtures import git
from tests._hub_and_node import HubAndNode
from tests._registry import shipped_workspace

#: The rendering repository's remote, whose name every key it renders begins with.
REMOTE = "https://github.com/example/games.git"

#: Two rows, in the order the render lists them.
DESK: JSONObject = {"worker_ram_gb": 1.0, "required_tags": ["linux"]}
CHAIR: JSONObject = {"worker_ram_gb": 0.5, "required_tags": []}


def _repository(tmp_path: pathlib.Path, render: str | None) -> pathlib.Path:
    """A repository whose default branch's one commit holds ``render``, and the hub routed to it.

    Args:
        tmp_path: The case's directory.
        render: The text of ``scripts/fleet/fleet-projects.json``, or None for no render.

    Returns:
        The repository.
    """
    repo = tmp_path / "remote"
    repo.mkdir()
    git(repo, "init", "--quiet", "-b", "main")
    (repo / "README.md").write_text("games\n", encoding="utf-8")
    if render is not None:
        path = repo / rendered.RENDERED_PROJECTS
        path.parent.mkdir(parents=True)
        path.write_text(render, encoding="utf-8")
    git(repo, "add", "--all")
    git(repo, "commit", "--quiet", "-m", "one")
    _test_hooks.run = HubAndNode(repo, remote=REMOTE, reachable=True)
    return repo


def _render(projects: JSONObject) -> str:
    """A render declaring ``projects``.

    Args:
        projects: Each row by key.

    Returns:
        The file's text.
    """
    return dump_json_str({"_comment": "rendered", "projects": projects})


class TestReadRendered:
    def test_reads_every_row_the_fetched_head_renders_keyed_in_its_order(
        self, tmp_path: pathlib.Path
    ) -> None:
        _repository(tmp_path, _render({"games/desk": DESK, "games/chair": CHAIR}))

        rows = rendered.read_rendered(tmp_path / "mirrors", [REMOTE])

        assert isinstance(rows, dict)
        assert list(rows.items()) == [("games/desk", DESK), ("games/chair", CHAIR)]

    def test_no_rendering_repository_reads_nothing(self, tmp_path: pathlib.Path) -> None:
        assert rendered.read_rendered(tmp_path / "mirrors", []) == {}
        assert not (tmp_path / "mirrors").exists()

    def test_a_row_of_another_repository_is_refused(self, tmp_path: pathlib.Path) -> None:
        repo = _repository(tmp_path, _render({"games/desk": DESK, "MCPs/books-mcp": CHAIR}))
        head = git(repo, "rev-parse", "HEAD")

        assert rendered.read_rendered(tmp_path / "mirrors", [REMOTE]) == (
            f"FLEET_RENDER_FOREIGN_PROJECT: scripts/fleet/fleet-projects.json at {head[:12]} "
            f"of {REMOTE} renders MCPs/books-mcp, which is not a project of games"
        )

    def test_a_head_with_no_render_is_refused_with_the_remote_and_gits_words(
        self, tmp_path: pathlib.Path
    ) -> None:
        _repository(tmp_path, None)

        refused = rendered.read_rendered(tmp_path / "mirrors", [REMOTE])

        assert isinstance(refused, str)
        assert refused.startswith(f"FLEET_RENDER_READ_FAILED: {REMOTE}: EXPORT_FAILED: git show ")
        assert "scripts/fleet/fleet-projects.json" in refused


class TestRenderedRows:
    @pytest.mark.parametrize(
        ("render", "words"),
        [
            ("not json", "Invalid JSON"),
            (dump_json_str({"projects": []}), "projects"),
            (dump_json_str({"projects": {"games/desk": ["linux"]}}), "Expected"),
        ],
    )
    def test_a_render_not_an_object_of_project_objects_is_refused(
        self, tmp_path: pathlib.Path, render: str, words: str
    ) -> None:
        repo = _repository(tmp_path, render)
        head = git(repo, "rev-parse", "HEAD")

        with pytest.raises(AppError) as refused:
            rendered.rendered_rows(repo, head)

        assert refused.value.code is FleetErrorCode.PROJECT_SPEC_INVALID
        assert refused.value.message.startswith(
            f"scripts/fleet/fleet-projects.json at {head[:12]} is not an object of projects "
            "under 'projects': "
        )
        assert words in refused.value.message


class TestReadRegistry:
    def test_a_render_that_could_not_be_read_publishes_nothing(
        self, tmp_path: pathlib.Path
    ) -> None:
        _repository(tmp_path, None)
        workspace: FleetWorkspace = {
            **shipped_workspace(),
            "mirrors": str(tmp_path / "mirrors"),
            "rendered_remotes": (REMOTE,),
        }
        loaded = _config.LoadedWorkspace(workspace, tmp_path / "registry", tmp_path)

        read = hub_passes.read_registry(tmp_path, loaded)

        assert isinstance(read, str)
        assert read.startswith(f"FLEET_RENDER_READ_FAILED: {REMOTE}: EXPORT_FAILED: ")
