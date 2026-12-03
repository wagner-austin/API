"""Independent lifts retain their real provenance (board task e7066006).

Updating the deadline used to pull an incompatible mutation worker redesign
because the lock had one source revision. Two real upstream files change
together here; selecting one must not advance the other in any way.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from platform_core.errors import AppError
from platform_core.json_utils import JSONTypeError

from maketools.cli import dispatch
from maketools.lift import (
    LIFT_LOCK_NAME,
    LiftEntry,
    LiftLock,
    decode_lift_lock,
    encode_lift_lock,
    pinned_digest,
    read_lift_lock,
    refresh_lifts,
)
from tests.test_lift import RULE, _git, _lock, _upstream


def test_selected_refresh_preserves_unselected_bytes_hash_and_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mcps, _ = _upstream(tmp_path, RULE)
    other_source = mcps / "independent.py"
    other_source.write_bytes(b"old independent API\n")
    _git(mcps, "add", "--", "independent.py")
    _git(mcps, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "independent")
    old_commit = _git(mcps, "rev-parse", "HEAD").strip()
    package = tmp_path / "package"
    package.mkdir()
    original = _lock("0", old_commit)
    original["entries"].append(
        LiftEntry(path="independent.py", source="independent.py", sha256="0", revision=old_commit)
    )
    lock_file = package / LIFT_LOCK_NAME
    lock_file.write_text(encode_lift_lock(original), encoding="utf-8")
    before = refresh_lifts(package, mcps, old_commit)
    source = mcps / before["entries"][0]["source"]
    source.write_bytes(b"BUDGET_SECONDS = 301\n")
    other_source.write_bytes(b"incompatible independent API\n")
    _git(mcps, "add", "--", before["entries"][0]["source"], "independent.py")
    _git(mcps, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "both changed")
    new_commit = _git(mcps, "rev-parse", "HEAD").strip()
    monkeypatch.chdir(package)
    assert dispatch(["lift-refresh", str(mcps), new_commit, before["entries"][0]["path"]]) == 0
    after = read_lift_lock(package)
    assert after["entries"][0]["revision"] == new_commit
    assert after["entries"][0]["sha256"] == pinned_digest(b"BUDGET_SECONDS = 301\n")
    assert (package / after["entries"][0]["path"]).read_bytes() == b"BUDGET_SECONDS = 301\n"
    assert after["entries"][1] == before["entries"][1]
    assert after["entries"][1]["revision"] == old_commit
    assert (package / "independent.py").read_bytes() == b"old independent API\n"


def test_unknown_selection_refuses_before_reading_upstream_or_writing(tmp_path: Path) -> None:
    before = encode_lift_lock(_lock("0"))
    lock_file = tmp_path / LIFT_LOCK_NAME
    lock_file.write_text(before, encoding="utf-8")
    with pytest.raises(AppError, match=r"undeclared lift paths: unknown\.py"):
        refresh_lifts(tmp_path, tmp_path / "absent", "HEAD", ["unknown.py"])
    assert lock_file.read_text(encoding="utf-8") == before


def test_an_absent_selected_source_does_not_partially_write_earlier_files(tmp_path: Path) -> None:
    mcps, commit = _upstream(tmp_path, RULE)
    package = tmp_path / "package"
    package.mkdir()
    lock = _lock("0")
    lock["entries"].append(
        LiftEntry(path="missing.py", source="missing.py", sha256="0", revision=commit)
    )
    before = encode_lift_lock(lock)
    (package / LIFT_LOCK_NAME).write_text(before, encoding="utf-8")
    with pytest.raises(AppError, match=r"holds no missing\.py"):
        refresh_lifts(package, mcps, commit)
    assert not (package / "src").exists()
    assert (package / LIFT_LOCK_NAME).read_text(encoding="utf-8") == before


def test_every_entry_requires_its_own_revision_without_a_global_fallback() -> None:
    with pytest.raises(JSONTypeError):
        decode_lift_lock(
            '{"remote":"r","revision":"old","entries":[{"path":"x","source":"y","sha256":"z"}]}'
        )


def test_independent_revision_sets_round_trip() -> None:
    for count in range(1, 9):
        entries = [
            LiftEntry(
                path=f"{i}.py", source=f"src/{i}.py", sha256=f"{i:064x}", revision=f"{i:040x}"
            )
            for i in range(count)
        ]
        lock = LiftLock(remote="repo", entries=entries)
        assert decode_lift_lock(encode_lift_lock(lock)) == lock
