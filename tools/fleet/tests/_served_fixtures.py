"""A served project, MCPs as its remote, and a host checkout that answers ``served-ready``.

Support module, not a test module, for the served-lane gate's cases (MCPs
board task 8cc767c5): ``test_served_gate.py`` (the questions),
``test_node_served.py`` (the runner's two doors) and
``test_node_ready_served.py`` (the claim's fits). The remote is a real
repository whose first commit declares the hosts as MCPs
``scripts/fleet/hosts.json`` does, whose main then moves one commit on, and
whose ``session`` branch holds a tip off main's first commit, as a session's
staged tip sits off main. Every commit is read from the test's own git.

The host's checkout carries a launcher at MCPs' path that records the words
it was run with and prints a scripted answer. It stands in for maketools,
whose ``served-ready`` is MCPs' own suite's subject
(``packages/maketools/tests/test_fleet_served_order.py``); what these cases
prove is the line the runner sends, run by a real ``sh``, and what it does
with the answer.
"""

from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence
from typing import Final

from platform_core.json_utils import JSONObject, dump_json_str, load_json_str, narrow_json_to_list
from typing_extensions import TypedDict

from fleet.core import served_gate
from tests._git_fixtures import git

#: The remote every served row declares.
MCPS_REMOTE: Final = "https://github.com/wagner-austin/MCPs.git"

#: The served project the cases register, pinned to lavender.
SERVED_PROJECT: Final = "MCPs/execution-served-lavender"

#: The file the checkout's launcher records each run's words in, one JSON array per line.
ASKED_FILE: Final = "asked.jsonl"

#: Where in the checkout the launcher reads the answer it prints.
ANSWER_FILE: Final = "answer.txt"

#: The launcher: it records its words, prints a line of its own before the
#: answer (as a launcher's warning would), then the answer file's line for
#: this run, the first run the first line; the answer file's absence is its
#: failure, so a checkout never given an answer fails loudly.
LAUNCHER_SOURCE: Final = (
    "import json, pathlib, sys\n"
    "root = pathlib.Path(__file__).resolve().parents[3]\n"
    f"record = root / {ASKED_FILE!r}\n"
    "turn = len(record.read_text(encoding='utf-8').splitlines()) if record.exists() else 0\n"
    "with open(record, 'a', encoding='utf-8') as asked:\n"
    "    asked.write(json.dumps(sys.argv[1:]) + '\\n')\n"
    "print('a line before the answer')\n"
    f"print((root / {ANSWER_FILE!r}).read_text(encoding='utf-8').splitlines()[turn])\n"
)


class ServedRemote(TypedDict):
    """The case's MCPs remote and the commits it holds.

    Attributes:
        repo: The repository the https remote stands for.
        checkout: The host checkout its hosts declaration names for lavender.
        base: Main's first commit, which declares the hosts.
        head: Main's head, one commit on.
        tip: The ``session`` branch's tip, off ``base``.
    """

    repo: pathlib.Path
    checkout: pathlib.Path
    base: str
    head: str
    tip: str


def served_remote(tmp_path: pathlib.Path, *, declared: str = "lavender") -> ServedRemote:
    """Build the remote, declaring one host's checkout.

    Args:
        tmp_path: The case's directory.
        declared: The remote the hosts declaration names, the checkout's host.

    Returns:
        The remote and its commits.
    """
    repo = tmp_path / "MCPs remote"
    checkout = tmp_path / "host checkout"
    (repo / "scripts" / "fleet").mkdir(parents=True)
    git(repo, "init", "--quiet", "-b", "main")
    hosts: JSONObject = {
        "hub": "lacrymal",
        "remotes": [{"name": declared, "repoPath": checkout.as_posix(), "user": "corvis"}],
    }
    (repo / "scripts" / "fleet" / "hosts.json").write_text(dump_json_str(hosts), encoding="utf-8")
    git(repo, "add", "--all")
    git(repo, "commit", "--quiet", "-m", "declare the hosts")
    base = git(repo, "rev-parse", "HEAD")
    (repo / "main.txt").write_text("main moves on\n", encoding="utf-8")
    git(repo, "add", "--all")
    git(repo, "commit", "--quiet", "-m", "main moves on")
    head = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "--quiet", "-b", "session", base)
    (repo / "tip.txt").write_text("a session's tip\n", encoding="utf-8")
    git(repo, "add", "--all")
    git(repo, "commit", "--quiet", "-m", "a session's tip")
    tip = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "--quiet", "main")
    return ServedRemote(repo=repo, checkout=checkout, base=base, head=head, tip=tip)


def answering_checkout(checkout: pathlib.Path, *answers: str) -> None:
    """Give the host's checkout MCPs' launcher, answering ``answers`` in turn.

    Args:
        checkout: The checkout.
        answers: The line the launcher prints last on each run, in order,
            each without its newline.
    """
    launcher = checkout / pathlib.PurePosixPath(served_gate.LAUNCHER)
    launcher.parent.mkdir(parents=True, exist_ok=True)
    launcher.write_text(LAUNCHER_SOURCE, encoding="utf-8")
    (checkout / ANSWER_FILE).write_text("".join(f"{line}\n" for line in answers), encoding="utf-8")


def asked(checkout: pathlib.Path) -> list[list[str]]:
    """The words each run of the checkout's launcher was given, in order.

    Args:
        checkout: The checkout.

    Returns:
        One list per run; empty when it never ran.
    """
    record = checkout / ASKED_FILE
    if not record.exists():
        return []
    return [
        [str(word) for word in narrow_json_to_list(load_json_str(line))]
        for line in record.read_text(encoding="utf-8").splitlines()
    ]


def served_document() -> JSONObject:
    """The served project's registry object, as MCPs' served rows declare one.

    Returns:
        A project pinned to lavender whose install runs the served phase.
    """
    return {
        "worker_ram_gb": 0.5,
        "minimum_workers": 1,
        "expected_minutes": 5,
        "required_tags": [],
        "node": "lavender",
        "source": {
            "remote": MCPS_REMOTE,
            "path": "execution",
            "install": [
                {
                    "phase": "install",
                    "argv": ["make", "-s", "-C", "scripts/fleet-prepare", "install"],
                },
                {
                    "phase": served_gate.SERVED_PHASE,
                    "argv": ["make", "-s", "-C", "scripts/fleet-prepare", "served-lane"],
                },
            ],
            "companions": [],
        },
    }


def nothing_withheld(*, fits: Sequence[str]) -> Mapping[str, str]:
    """A gate that leaves out nothing, for cases about the rest of the claim.

    Args:
        fits: The projects asked about, none of which it leaves out.

    Returns:
        Nothing to leave out.
    """
    left_out: dict[str, str] = {}
    assert all(fits), "a fitting project always has a name"
    return left_out


__all__ = [
    "ANSWER_FILE",
    "ASKED_FILE",
    "MCPS_REMOTE",
    "SERVED_PROJECT",
    "ServedRemote",
    "answering_checkout",
    "asked",
    "nothing_withheld",
    "served_document",
    "served_remote",
]
