"""What the rules read from outside the package under check.

THIS IS THE ANSWER TO A QUESTION SOMEBODY ELSE ASKS. A caller assembling a
partial tree -- the fleet dispatcher sending one project to another machine --
needs to know which outside paths to carry, and deriving that list a second
time would drift towards carrying too little. The tests here pin the answer
against the SAME constants the rules use, so a fourth category directory is
reflected without anybody editing two places.
"""

from __future__ import annotations

from pathlib import Path

from monorepo_guards.external_inputs import (
    CATEGORY_DIRECTORIES,
    GUARD_CONFIG_NAME,
    external_inputs,
    package_manifests,
)


def _package(root: Path, category: str, name: str) -> Path:
    """Create a package directory with a manifest.

    Args:
        root: The synthetic monorepo root.
        category: One of the category directories.
        name: The package's directory name.

    Returns:
        The package directory.
    """
    directory = root / category / name
    (directory / "src").mkdir(parents=True)
    (directory / "pyproject.toml").write_text('[tool.poetry]\nname = "x"\n', encoding="utf-8")
    return directory


class TestPackageManifests:
    def test_every_category_is_scanned(self, tmp_path: Path) -> None:
        for index, category in enumerate(CATEGORY_DIRECTORIES):
            _package(tmp_path, category, f"pkg{index}")

        found = package_manifests(tmp_path)

        assert len(found) == len(CATEGORY_DIRECTORIES)

    def test_an_absent_category_is_skipped(self, tmp_path: Path) -> None:
        _package(tmp_path, CATEGORY_DIRECTORIES[0], "only")

        assert package_manifests(tmp_path) == (
            tmp_path / CATEGORY_DIRECTORIES[0] / "only" / "pyproject.toml",
        )

    def test_a_package_without_a_manifest_is_skipped(self, tmp_path: Path) -> None:
        (tmp_path / CATEGORY_DIRECTORIES[0] / "bare").mkdir(parents=True)

        assert package_manifests(tmp_path) == ()

    def test_a_file_where_a_package_should_be_is_skipped(self, tmp_path: Path) -> None:
        (tmp_path / CATEGORY_DIRECTORIES[0]).mkdir(parents=True)
        (tmp_path / CATEGORY_DIRECTORIES[0] / "stray.txt").write_text("x", encoding="utf-8")

        assert package_manifests(tmp_path) == ()


class TestExternalInputs:
    def test_the_guard_config_is_included(self, tmp_path: Path) -> None:
        (tmp_path / GUARD_CONFIG_NAME).write_text("[guards]\n", encoding="utf-8")

        assert tmp_path / GUARD_CONFIG_NAME in external_inputs(tmp_path)

    def test_an_absent_guard_config_is_not_invented(self, tmp_path: Path) -> None:
        assert external_inputs(tmp_path) == ()

    def test_the_config_and_the_manifests_are_both_carried(self, tmp_path: Path) -> None:
        (tmp_path / GUARD_CONFIG_NAME).write_text("[guards]\n", encoding="utf-8")
        package = _package(tmp_path, CATEGORY_DIRECTORIES[0], "thing")

        assert set(external_inputs(tmp_path)) == {
            package / "pyproject.toml",
            tmp_path / GUARD_CONFIG_NAME,
        }

    def test_the_result_is_sorted_and_deduplicated(self, tmp_path: Path) -> None:
        (tmp_path / GUARD_CONFIG_NAME).write_text("[guards]\n", encoding="utf-8")
        for index, category in enumerate(CATEGORY_DIRECTORIES):
            _package(tmp_path, category, f"pkg{index}")

        found = external_inputs(tmp_path)

        assert list(found) == sorted(found)
        assert len(set(found)) == len(found)


class TestAgainstTheRealRepository:
    def repo_root(self) -> Path:
        """Locate the monorepo this package lives in.

        Returns:
            Its absolute path.
        """
        return Path(__file__).resolve().parents[3]

    def test_this_repository_has_a_guard_config(self) -> None:
        assert self.repo_root() / GUARD_CONFIG_NAME in external_inputs(self.repo_root())

    def test_it_finds_this_package_s_own_manifest(self) -> None:
        found = package_manifests(self.repo_root())

        assert self.repo_root() / "libs" / "monorepo_guards" / "pyproject.toml" in found
