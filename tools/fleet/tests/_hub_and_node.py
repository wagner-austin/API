"""The hub's git against a real repository, and each ssh carried out here as a node's login.

Lifted out of ``test_host_target_run.py`` (MCPs board task 57791f39) when
the served-lane gate's cases (MCPs board task 8cc767c5) needed the same
transport: both read a registry's https remote through the hub's real git
and send a node a real command over ssh. A case runs exactly what the hub
and the node would, with git's ``url.<path>.insteadOf`` pointing the remote
at the case's repository and ssh's remote words handed to this machine's
``sh`` (:func:`tests._on_this_machine.on_this_machine`).
"""

from __future__ import annotations

import pathlib
from collections.abc import Sequence

from fleet.core import _test_hooks
from tests._on_this_machine import on_this_machine
from tests.conftest import failed

#: The make variables a suite inherits from its own ``make check``. A node
#: runs its script in ssh's fresh login, which carries none of them; inherited,
#: ``MAKELEVEL`` makes the target's make print ``make[1]: Entering directory``
#: lines, measured with GNU make on 2026-11-27.
MAKE_VARIABLES = ("MAKELEVEL", "MAKEFLAGS", "MFLAGS")


class HubAndNode:
    """The hub's git against a real repository, and each ssh carried out here as a node's login.

    Satisfies :class:`~fleet.core._test_hooks.RunProtocol`. The hub's git
    is given ``url.<repository>.insteadOf <remote>`` through git's own
    ``GIT_CONFIG_*`` variables, so its real fetch of the registry's https
    remote reads the case's repository; every ssh and scp runs here without
    :data:`MAKE_VARIABLES`, or, for a node that does not answer, ends as
    ssh ends when it cannot connect.

    Attributes:
        repo: The repository the remote stands for.
        remote: The https remote the registry declares.
        reachable: Whether the node answers.
    """

    repo: pathlib.Path
    remote: str
    reachable: bool

    def __init__(self, repo: pathlib.Path, *, remote: str, reachable: bool) -> None:
        """Route to one repository and one node.

        Args:
            repo: The repository the remote stands for.
            remote: The https remote the registry declares.
            reachable: Whether the node answers.
        """
        self.repo = repo
        self.remote = remote
        self.reachable = reachable

    def __call__(
        self,
        argv: Sequence[str],
        *,
        timeout_seconds: int,
        stdin_bytes: bytes | None = None,
        unset_env: Sequence[str] = (),
        set_env: Sequence[tuple[str, str]] = (),
    ) -> _test_hooks.CommandResult:
        """Run one command as the hub or the node would.

        Args:
            argv: The command.
            timeout_seconds: Its deadline.
            stdin_bytes: Its standard input.
            unset_env: Variables it withholds.
            set_env: Variables it sets.

        Returns:
            What it did here.
        """
        if argv[0] == "git":
            redirect = (
                ("GIT_CONFIG_COUNT", "1"),
                ("GIT_CONFIG_KEY_0", f"url.{self.repo.as_posix()}.insteadOf"),
                ("GIT_CONFIG_VALUE_0", self.remote),
            )
            return _test_hooks._default_run(
                argv,
                timeout_seconds=timeout_seconds,
                stdin_bytes=stdin_bytes,
                unset_env=unset_env,
                set_env=(*set_env, *redirect),
            )
        if not self.reachable:
            # ssh's own status and words for a refused connection.
            return failed(255, "ssh: connect to host lavender port 22: Connection refused")
        return on_this_machine(
            argv,
            timeout_seconds=timeout_seconds,
            stdin_bytes=stdin_bytes,
            unset_env=(*unset_env, *MAKE_VARIABLES),
            set_env=set_env,
        )


__all__ = ["MAKE_VARIABLES", "HubAndNode"]
