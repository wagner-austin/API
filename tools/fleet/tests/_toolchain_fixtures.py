"""What real nodes answered the toolchain probe, shared by the toolchain suites.

THE FIXTURES ARE THE REAL MEASUREMENT. ``diphtheria`` answered on 2026-09-20,
the first Linux node, and again on 2026-09-23 and 2026-09-27 as the probe
learned to ask for ``node``, cargo and the C++ toolchain. Each answer that is
not a measurement says so and names the measured one it is derived from: a
test written against an invented "node with everything" would have proved the
happy path and nothing about the fleet that actually exists.

The Windows nodes' answers (loki, lavender, sedona, serendipity) went with
the Windows dialect (board task e705f08c).
"""

from __future__ import annotations

from fleet.contracts.budget import NodeBudget
from fleet.contracts.node import NodeConfig

#: What diphtheria answered on 2026-09-20, verbatim: the interpreter reported
#: under ``python`` from ``python3``, the Linux managers, and a 3.12 that the
#: contract refuses until the node carries 3.11 as ``python3``.
DIPHTHERIA = (
    "python=yes=Python 3.12.3\n"
    "poetry=yes=Poetry (version 2.5.1)\n"
    "git=yes=git version 2.43.0\n"
    "make=yes=GNU Make 4.3\n"
    "tar=yes=tar (GNU tar) 1.35\n"
    "apt-get=yes=apt 2.8.3 (amd64)\n"
    "pipx=yes=1.4.3\n"
)

#: What diphtheria answered the probe that asks for node, 2026-09-23,
#: verbatim: 3.11 as ``python3`` now, and NodeSource's Node 24. Ready.
DIPHTHERIA_2026_09_23 = (
    "python=yes=Python 3.11.15\n"
    "poetry=yes=Poetry (version 2.5.1)\n"
    "git=yes=git version 2.43.0\n"
    "make=yes=GNU Make 4.3\n"
    "node=yes=v24.21.0\n"
    "tar=yes=tar (GNU tar) 1.35\n"
    "apt-get=yes=apt 2.8.3 (amd64)\n"
    "pipx=yes=1.4.3\n"
)

#: What diphtheria answered the probe that also asks cargo, 2026-09-27
#: 00:5xZ, verbatim, minutes after rustup installed 1.98.1 at user scope
#: (MCPs board task 1e2da299). The trailing token is cargo's build date,
#: which is why :func:`fleet.contracts.capability.measured` reads the second.
DIPHTHERIA_2026_09_27 = (
    "python=yes=Python 3.11.15\n"
    "poetry=yes=Poetry (version 2.5.1)\n"
    "git=yes=git version 2.43.0\n"
    "make=yes=GNU Make 4.3\n"
    "node=yes=v24.21.0\n"
    "tar=yes=tar (GNU tar) 1.35\n"
    "cargo=yes=cargo 1.98.1 (797e8a9bc 2026-08-05)\n"
    "apt-get=yes=apt 2.8.3 (amd64)\n"
    "pipx=yes=1.4.3\n"
)

#: What diphtheria answered the probe that also asks for the C++ toolchain,
#: 2026-09-27 03:45Z, verbatim (MCPs board task 3f19c136): g++'s bare
#: -dumpfullversion on the synthetic ``cxx`` line.
DIPHTHERIA_2026_09_27_CXX = (
    "python=yes=Python 3.11.15\n"
    "poetry=yes=Poetry (version 2.5.1)\n"
    "git=yes=git version 2.43.0\n"
    "make=yes=GNU Make 4.3\n"
    "node=yes=v24.21.0\n"
    "tar=yes=tar (GNU tar) 1.35\n"
    "cargo=yes=cargo 1.98.1 (797e8a9bc 2026-08-05)\n"
    "cxx=yes=13.3.0\n"
    "apt-get=yes=apt 2.8.3 (amd64)\n"
    "pipx=yes=1.4.3\n"
)

#: What sedona answered the probe that also asks for python3.14, 2026-12-08,
#: verbatim, read with this tree's probe through lacrymal's fleet venv after
#: its NixOS switch to MCPs c38cd44 put Python 3.14.10 beside 3.11.18 (MCPs
#: board task 8a223bb7). A NixOS node: no apt-get or pipx, every pinned tool
#: from the system path. Ready.
SEDONA_2026_12_08 = (
    "python=yes=Python 3.11.18\n"
    "python3.14=yes=Python 3.14.10\n"
    "poetry=yes=Poetry (version 2.4.2)\n"
    "git=yes=git version 2.54.0\n"
    "make=yes=GNU Make 4.4.1\n"
    "node=yes=v24.22.1\n"
    "ffmpeg=yes=ffmpeg version 8.1.2 Copyright (c) 2000-2026 the FFmpeg developers\n"
    "tar=yes=tar (GNU tar) 1.35\n"
    "cargo=yes=cargo 1.98.1 (797e8a9bc 2026-08-05)\n"
    "cxx=yes=15.3.0\n"
    "docker=yes=29.9.1\n"
    "stack=no=\n"
    "gpu=yes=NVIDIA GeForce RTX 3070 Ti Laptop GPU, 8.6\n"
    "testdb=yes=pgvector/pgvector:pg16-bookworm\n"
    "hooks=yes=Python 3.11.18\n"
    "chrome=yes=[1208/071339.443016:WARNING:chrome/app/chrome_main_linux.cc:84] "
    "Read channel stable from /opt/google/chrome/CHROME_VERSION_EXTRA\n"
    "pdftotext=yes=pdftotext version 26.06.0\n"
    "nixos-test=yes=nix (Nix) 2.34.9\n"
    "netns=yes=rootlesskit version 2.3.6\n"
    "apt-get=no=\n"
    "pipx=no=\n"
)

#: The python3.14 line :data:`SEDONA_2026_12_08` answered, taken from it.
PYTHON314_LINE = next(
    line for line in SEDONA_2026_12_08.splitlines(keepends=True) if line.startswith("python3.14=")
)


def carrying_python314(answer: str) -> str:
    """DERIVE an answer as its node gives it once Python 3.11 is retired.

    Args:
        answer: A measured answer from before MCPs board task 944039e6, whose
            ``python`` line still reports 3.11 (and optionally a transition
            ``python3.14`` line).

    Returns:
        The answer with ``python=yes=Python 3.14.10`` alone and any
        transition ``python3.14`` line removed.
    """
    lines = [
        "python=yes=Python 3.14.10\n" if line.startswith("python=") else line
        for line in answer.splitlines(keepends=True)
        if not line.startswith("python3.14=")
    ]
    return "".join(lines)


#: DERIVED from :data:`SEDONA_2026_12_08`: sedona once MCPs board task 944039e6
#: retires Python 3.11 and leaves Python 3.14.10 as ``python3`` alone. Ready.
SEDONA_314_READY = carrying_python314(SEDONA_2026_12_08)

#: DERIVED from :data:`DIPHTHERIA_2026_09_23` and :data:`SEDONA_2026_12_08`:
#: the Ubuntu node with apt-get and pipx, carrying Python 3.14.10 as ``python3``
#: alone (MCPs board task 944039e6). Ready. The managers' installs are what a
#: ready NixOS reading cannot show, since it has none.
UBUNTU_READY = carrying_python314(DIPHTHERIA_2026_09_23)

#: DERIVED from :data:`UBUNTU_READY`: the same node with make absent, the
#: one tool apt-get installs that a ready node can lack.
NO_MAKE = UBUNTU_READY.replace("make=yes=GNU Make 4.3\n", "make=no=\n")

#: DERIVED from :data:`UBUNTU_READY`: the interpreter gone from the build
#: account's PATH, and poetry and pipx with it, which is what a node met
#: when the build account's PATH lost ``/usr/bin/python3``.
NO_PYTHON = (
    UBUNTU_READY.replace("python=yes=Python 3.14.10\n", "python=no=\n")
    .replace("poetry=yes=Poetry (version 2.5.1)\n", "poetry=no=\n")
    .replace("pipx=yes=1.4.3\n", "pipx=no=\n")
)

#: DERIVED from :data:`UBUNTU_READY`: every tool present and Node.js
#: v18.13.0, the version serendipity answered on 2026-09-25, which the
#: contract called ready until that day. It claimed MCPs/packages/wiki-search
#: (dispatch job de32d61e) and failed rebuilding hnswlib-node before any test
#: ran.
OLD_NODE = UBUNTU_READY.replace("node=yes=v24.21.0\n", "node=yes=v18.13.0\n")

#: DERIVED from :data:`UBUNTU_READY`: the wrong interpreter, the 3.12.3
#: diphtheria answered on 2026-09-20 (:data:`DIPHTHERIA`).
WRONG_PYTHON = UBUNTU_READY.replace("Python 3.14.10", "Python 3.12.3")

#: Why a node is told about ffmpeg, in the tagged gap's words (MCPs board
#: tasks 939ec5c7 and a717fd3d).
FFMPEG_REASON = "MCPs media-review-mcp's check measures real clips with ffmpeg and ffprobe"

#: Why a project needs the ``hooks`` tag, as a tick's gap line quotes it (MCPs
#: board task ec895824).
HOOKS_REASON = (
    "MCPs packages/claude-hooks's check runs on the system interpreter with its tools, "
    "its live cases on a disposable board the testdb tag provides"
)

#: The pip line a node with pip is offered for the hooks check's tools, at the
#: latest releases measured on 2026-10-16 (MCPs board task 09a34e03), and
#: cosmic-ray at the version MCPs mcp-shared-py's poetry.lock holds (MCPs
#: board tasks b45a8913 and b8413ae2).
HOOKS_INSTALL = (
    "python -m pip install --user ruff==0.17.1 mypy==2.4.0 pytest==9.1.1 "
    "pytest-xdist==3.8.0 pytest-cov==7.1.0 coverage==7.16.2 pytest-timeout==2.4.0 "
    "cosmic-ray==8.9.0"
)

#: Why a node is told about Chrome, in the tagged gap's words (MCPs board
#: task 2f596185): web-scraper's three real-browser cases launch Playwright's
#: channel chrome, which diphtheria lacked on 2026-10-04 and 2026-10-09.
CHROME_REASON = (
    "MCPs web-scraper's check launches Playwright's channel chrome, the system Google Chrome, "
    "in three real-browser cases"
)

#: The line a node is offered for Chrome: the .deb Google ships, the same
#: command runners.json provisions the asset with, because no apt repository
#: a node already has carries it.
CHROME_APT = (
    "curl -fsSL -o /tmp/google-chrome-stable_current_amd64.deb "
    "https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb && "
    "sudo apt-get install -y -qq /tmp/google-chrome-stable_current_amd64.deb && "
    "rm -f /tmp/google-chrome-stable_current_amd64.deb"
)

#: How the tagged gap reads Chrome's entry on a node whose managers cover
#: none of its installs.
CHROME_NO_INSTALL = (
    f"; chrome -- {CHROME_REASON}, so those jobs go to a node that has it -- no automatic "
    "install on this node"
)

#: Why a node is told about pdftotext, in the tagged gap's words (MCPs board
#: task 6dd73ada): wiki-check's audit rules read PDFs through it.
PDFTOTEXT_REASON = (
    "MCPs wiki-check's audit rules read PDF sources through poppler's pdftotext and depend on "
    "its exact page breaks"
)

#: The line a node is offered for pdftotext.
PDFTOTEXT_APT = "sudo apt-get install -y poppler-utils"

#: How the tagged gap reads pdftotext's entry on a node whose managers cover
#: none of its installs.
PDFTOTEXT_NO_INSTALL = (
    f"; pdftotext -- {PDFTOTEXT_REASON}, so those jobs go to a node that has it -- no "
    "automatic install on this node"
)

#: Why a node is told about nixos-test, in the tagged gap's words (MCPs board
#: task 3268afdf): the NixOS flake check boots test VMs.
NIXOS_TEST_REASON = (
    "MCPs fleet-mcp/nixos's check is nix flake check, which boots NixOS test VMs and needs nix "
    "with a usable /dev/kvm and the kvm and nixos-test system features"
)

#: How the tagged gap reads nixos-test's entry. No package manager installs
#: it, so this is the tail every gap line naming it ends with, on any node.
NIXOS_TEST_NO_INSTALL = (
    f"; nixos-test -- {NIXOS_TEST_REASON}, so those jobs go to a node that has it -- no "
    "automatic install on this node"
)


def node(
    host: str = "lavender",
    *,
    rust: str | None = None,
    cxx: str | None = None,
    docker: str | None = None,
    stack: str | None = None,
    netns: str | None = None,
) -> NodeConfig:
    """Build a node declaration.

    Args:
        host: SSH alias.
        rust: The cargo version it declares, or None.
        cxx: The C++ toolchain version it declares, or None.
        docker: The rootless execdocker daemon version it declares, or None.
        stack: The stack daemon version it declares, or None.
        netns: The rootlesskit version its nested-namespace probe reads, or None.

    Returns:
        The node.
    """
    return NodeConfig(
        host=host,
        stage_root="/home/corvis/fleet/stage",
        logical_cores=16,
        ram_gb=32.0,
        gpu=None,
        enabled=True,
        test_database=False,
        rust=rust,
        cxx=cxx,
        docker=docker,
        stack=stack,
        netns=netns,
        budget=NodeBudget(
            reserved_cores=2,
            reserved_ram_gb=4.0,
            worker_ram_gb=1.1,
            max_disk_gb=20.0,
            checks_at_once=None,
            pinned_checks_only=False,
        ),
        models=None,
    )


__all__ = [
    "CHROME_APT",
    "CHROME_NO_INSTALL",
    "CHROME_REASON",
    "DIPHTHERIA",
    "DIPHTHERIA_2026_09_23",
    "DIPHTHERIA_2026_09_27",
    "DIPHTHERIA_2026_09_27_CXX",
    "HOOKS_INSTALL",
    "HOOKS_REASON",
    "NIXOS_TEST_NO_INSTALL",
    "NIXOS_TEST_REASON",
    "NO_MAKE",
    "NO_PYTHON",
    "OLD_NODE",
    "PDFTOTEXT_APT",
    "PDFTOTEXT_NO_INSTALL",
    "PDFTOTEXT_REASON",
    "PYTHON314_LINE",
    "SEDONA_2026_12_08",
    "UBUNTU_READY",
    "WRONG_PYTHON",
    "carrying_python314",
    "node",
]
