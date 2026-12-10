"""NodeTag keeps every word the queue's tag CHECK still admits (MCPs board task 9f320b7e, A2).

API 0d88ebc15 dropped ``stack`` from :class:`fleet.contracts.tags.NodeTag`
while MCPs migration 1080's CHECK still admitted it, so cancelled rows
naming it stayed on the queue and every runner that read them refused the
whole listing; diphtheria took no work from 2026-12-10T06:50Z until
migration 1135 took the word off the rows (MCPs board task ed5c4531).
Nothing refused the mismatch. This reads the CHECK where it is declared, the
newest MCPs ``packages/db`` migration that sets
``fleet_dispatch_jobs_required_tags_vocabulary``, from the MCPs companion
tools/fleet's project row carries (``../MCPs`` beside this repository, as
on a workstation), and refuses NodeTag while it lacks one of the CHECK's
words. The other direction is allowed: a word may join NodeTag before a
migration admits it, since no row can name it until then.
"""

from __future__ import annotations

import pathlib
import re
from collections.abc import Sequence
from typing import Final

import pytest

from fleet.contracts.tags import NodeTag

#: The API repository's root.
REPO_ROOT: Final = pathlib.Path(__file__).resolve().parents[3]

#: Where the MCPs companion keeps the queue's migrations.
MIGRATIONS: Final = REPO_ROOT.parent / "MCPs" / "packages" / "db" / "migrations"

#: The constraint's declaration, ``ADD CONSTRAINT`` or in a ``CREATE TABLE``.
VOCABULARY: Final = re.compile(
    r"CONSTRAINT fleet_dispatch_jobs_required_tags_vocabulary CHECK\s*\(+\s*"
    r"required_tags <@ ARRAY\[([^\]]*)\]"
)

#: One quoted word of the constraint's array.
QUOTED: Final = re.compile(r"'([^']*)'")

#: A migration's file name, numbered.
MIGRATION_FILE: Final = re.compile(r"^(\d+)_[^/]*\.sql$")


def admitted_words(migrations: pathlib.Path) -> tuple[str, ...]:
    """Read the words the newest migration setting the CHECK admits.

    Args:
        migrations: The migrations directory.

    Returns:
        The words, in the migration's order.

    Raises:
        AssertionError: When no migration there sets the CHECK.
    """
    numbered = sorted(
        (int(matched.group(1)), path)
        for path in migrations.iterdir()
        if (matched := MIGRATION_FILE.match(path.name)) is not None
    )
    for _, path in reversed(numbered):
        declarations = [
            f"{declared.group(1)}"
            for declared in VOCABULARY.finditer(path.read_text(encoding="utf-8"))
        ]
        if declarations:
            return tuple(f"{word.group(1)}" for word in QUOTED.finditer(declarations[-1]))
    raise AssertionError(
        f"no migration of the {len(numbered)} in {migrations} sets "
        "fleet_dispatch_jobs_required_tags_vocabulary"
    )


def vocabulary_refusal(admitted: Sequence[str]) -> str | None:
    """Refuse NodeTag while it lacks a word the CHECK admits.

    Args:
        admitted: The CHECK's words.

    Returns:
        The refusal naming each word NodeTag lacks, or None when it lacks none.
    """
    carried = {tag.value for tag in NodeTag}
    lacking = [word for word in admitted if word not in carried]
    if not lacking:
        return None
    return (
        f"NodeTag lacks {', '.join(lacking)}, which the queue's tag CHECK still admits: a "
        "row may still name one, and a runner refuses a row naming a word NodeTag lacks. "
        "Land the MCPs migration that drops each from the CHECK and its rows first."
    )


def write_migration(directory: pathlib.Path, name: str, words: Sequence[str]) -> None:
    """Write a migration setting the CHECK to some words, as MCPs writes it.

    Args:
        directory: The migrations directory.
        name: The file name.
        words: The words it admits.
    """
    quoted = ", ".join(f"'{word}'" for word in words)
    (directory / name).write_text(
        "ALTER TABLE fleet_dispatch_jobs\n"
        "    ADD CONSTRAINT fleet_dispatch_jobs_required_tags_vocabulary CHECK\n"
        f"        (required_tags <@ ARRAY[{quoted}]::text[]);\n",
        encoding="utf-8",
    )


class TestTheQueuesCheck:
    def test_node_tag_carries_every_word_the_newest_check_admits(self) -> None:
        admitted = admitted_words(MIGRATIONS)

        assert "linux" in admitted
        assert vocabulary_refusal(admitted) is None


class TestTheRefusal:
    def test_a_word_the_check_admits_and_node_tag_lacks_is_refused_by_name(self) -> None:
        assert vocabulary_refusal(["linux", "stack", "go"]) == (
            "NodeTag lacks stack, go, which the queue's tag CHECK still admits: a row may "
            "still name one, and a runner refuses a row naming a word NodeTag lacks. Land "
            "the MCPs migration that drops each from the CHECK and its rows first."
        )

    def test_a_word_node_tag_carries_before_the_check_admits_it_is_admitted(self) -> None:
        assert vocabulary_refusal(["linux", "gpu"]) is None


class TestReadingTheCheck:
    def test_the_newest_migration_setting_it_decides_and_others_are_passed_over(
        self, tmp_path: pathlib.Path
    ) -> None:
        write_migration(tmp_path, "0100_widen.sql", ["linux", "stack"])
        write_migration(tmp_path, "0200_narrow.sql", ["linux"])
        (tmp_path / "0300_other.sql").write_text("SELECT 1;\n", encoding="utf-8")
        (tmp_path / "README.md").write_text("not a migration\n", encoding="utf-8")

        assert admitted_words(tmp_path) == ("linux",)

    def test_a_schema_dump_s_typed_words_are_read(self, tmp_path: pathlib.Path) -> None:
        (tmp_path / "000_initial_schema.sql").write_text(
            "    CONSTRAINT fleet_dispatch_jobs_required_tags_vocabulary CHECK ((required_tags "
            "<@ ARRAY['linux'::text, 'stack'::text]))\n",
            encoding="utf-8",
        )

        assert admitted_words(tmp_path) == ("linux", "stack")

    def test_no_migration_setting_it_is_refused(self, tmp_path: pathlib.Path) -> None:
        (tmp_path / "0001_other.sql").write_text("SELECT 1;\n", encoding="utf-8")

        with pytest.raises(AssertionError) as raised:
            admitted_words(tmp_path)

        assert str(raised.value) == (
            f"no migration of the 1 in {tmp_path} sets fleet_dispatch_jobs_required_tags_vocabulary"
        )
