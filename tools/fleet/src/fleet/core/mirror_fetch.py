"""Fetching what a job exports into the hub's bare mirror of its remote.

The fetch half of :mod:`fleet.core.export`: a project's commit
(:func:`fetch_commit`) and a companion's ref (:func:`fetch_ref`), each from
the remote the registry declares, into the mirror the archive or the bundle
is then read out of.

A LOST FETCH IS SENT AGAIN BEFORE THE JOB IS REFUSED (MCPs board task
dfcdfb48). Until then one non-zero fetch refused the job ``EXPORT_FAILED``
and the submitter had to notice and resubmit, though nothing was wrong with
the commit. ``dispatch_list(status=refused)`` on 2026-10-18 held six in three
days: on diphtheria ``gnutls_handshake() failed: The TLS connection was
non-properly terminated`` (job 5aadc355, which passed as b083f28b at the
same sha), on austinpc ``RPC failed; curl 56 Recv failure: Connection was
reset`` four times in one afternoon, and once ``timed out after 600 s``. So
each fetch is sent up to :data:`FETCH_ATTEMPTS` times, after the pauses of
:data:`FETCH_PAUSES_SECONDS`, each lost attempt logged in git's words as it
happens rather than only when the last one is refused, every attempt within
one shared :data:`FETCH_BUDGET_SECONDS`, which bounds the export as a single
fetch's deadline did: the claim path it runs in has a node runner's whole
serve behind it, and a wait of three full deadlines would outlast it. A
remote that answers it does not serve the object is not lost: that refusal
is the commit's or the registry's, and it is raised at once.

A REFUSED CREDENTIAL IS NOT LOST EITHER (MCPs board task 579a5ab0). On
2026-10-20 diphtheria's gh login was rejected, its credential helper answered
nothing, and every job of the proof of ae154507f was sent three times and
refused ``EXPORT_FAILED`` with git's ``could not read Username``, which read
as a network fault and was broadcast as the repository having gone private.
Each further attempt sends the same credential, so the first one git
answers with a :data:`CREDENTIAL_REFUSED_MARKERS` spelling is refused at once
as ``REMOTE_CREDENTIAL_REJECTED``, naming the control host's credential as
what must change.

A COMMIT IS FETCHED INTO A REF, ONE EXPORT AT A TIME PER MIRROR (MCPs board
task 86f70457). Until then :func:`fetch_commit` fetched a bare sha with no
destination, so a project mirror never held a ref: every fetch had nothing to
offer the remote as common history and received the whole repository again,
and nothing kept several node runners from fetching one commit into one mirror
at once. On diphtheria on 2026-10-22 six runners each received MCPs' 133470
objects for the same commit, the MCPs mirror held 3.5 GB with no ref and
1.6 GB of ``tmp_pack`` left by fetches that died, and the host ran at load 40
on 8 threads with its swap full. So the commit lands in :data:`FETCHED_REF`,
whose history every later fetch offers, and the probe and the fetch run
inside the mirror's :data:`FETCH_TURN`, so a second export of the same commit
waits for the first and then finds it held. The turn is also where a dead
fetch's ``tmp_pack`` is removed (:func:`remove_dead_packs`), and
``tests/test_mirrors_hub.py`` reads the hub's own mirrors for both facts.
"""

from __future__ import annotations

import itertools
import os
import pathlib
from collections.abc import Callable
from typing import Final

from platform_core.errors import AppError, FleetErrorCode
from platform_core.logging import get_logger

from fleet.core import _test_hooks, file_turn

_log = get_logger(__name__)

#: The local ref a companion's declared ref is fetched into, inside that
#: companion's own mirror.
#:
#: Fetched into a ref rather than read off ``FETCH_HEAD``, so the commit is
#: REFERENCED between the fetch and the bundle: an unreferenced tip is
#: exactly what ``git gc`` is entitled to remove, and the window would be
#: rare enough to be undebuggable.
COMPANION_REF: Final = "refs/fleet/companion"

#: The local ref a project's commit is fetched into, inside its mirror.
#:
#: One ref, moved by each fetch, rather than one per commit: what a fetch
#: needs is a tip whose history it can offer the remote, and the commits the
#: fleet checks are on the remote's history, so the newest one carries nearly
#: all of the next one's objects. A commit it moves off is still held, which
#: is what :func:`has_commit` asks, until ``git gc`` prunes it; fetched again
#: then, it costs only what this ref's history lacks.
FETCHED_REF: Final = "refs/fleet/fetched"

#: The fetch option that keeps what the remote sends as the one pack it was.
#:
#: ONE FILE, NOT ONE PER OBJECT (MCPs board task 5280a25d). Below git's
#: ``fetch.unpackLimit`` of 100 objects a fetch unpacks the pack into a loose
#: file per object, and a hub mirror is on emerald's NFS, where each file's
#: create waits for the server: on lacrymal on 2026-11-06 a 52-object fetch
#: into a bare repository under ``runs/`` took 5.3 and 5.8 s unpacked and
#: 0.68 and 0.75 s kept, and the push gate of MCPs e128535ae wrote 12 loose
#: objects into the MCPs mirror over 0.8 s while every other job of that
#: gate waited in the mirror's :data:`FETCH_TURN`. A kept pack leaves no
#: ``.keep`` file, so git's own repack still gathers the packs.
KEEP_PACK: Final = "--keep"

#: One fetch attempt's deadline, in seconds. A first fetch of a large
#: repository over the operator's uplink is minutes; ten holds it and ends a
#: hung remote before the tick's own bound does.
FETCH_TIMEOUT_SECONDS: Final = 600

#: The pause before each lost fetch is sent again, in seconds, doubling from
#: one; no attempt is sent when no more than its pause is left of the budget.
#:
#: A SECOND, NOT TEN (MCPs board task 5280a25d). Every job of a push gate
#: waits in the mirror's :data:`FETCH_TURN` for the first one's fetch, and a
#: lost connection is over the moment git reports it: on lacrymal at
#: 20:46:49Z on 2026-11-05 the exports of MCPs 141c8a42a for serendipity and
#: lavender took the turn after waiting 31 and 32 s, and at 18:32Z two of
#: 1b8c3a285's after 12 and 14 s, where one fetch of a commit a few past the
#: mirror's took 3.2 s by hand. A pause of ten seconds after each of two lost
#: attempts is that 31 s. The four pauses still span 15 s of a remote that
#: keeps dropping connections, where the two pauses of ten spanned 20.
FETCH_PAUSES_SECONDS: Final = (1, 2, 4, 8)

#: How many times one fetch is sent before the job is refused: once, and
#: again after each pause.
FETCH_ATTEMPTS: Final = len(FETCH_PAUSES_SECONDS) + 1

#: The time every attempt of one fetch shares, in seconds: a lost connection
#: is sent again after each pause, a fetch that timed out at its full
#: deadline once more with what is left.
FETCH_BUDGET_SECONDS: Final = 900

#: The deadline of a git command that reads only the local mirror, in seconds.
INIT_TIMEOUT_SECONDS: Final = 60

#: A mirror's fetch turn as :mod:`fleet.core.file_turn` holds it. Inside it
#: an export probes the mirror and fetches at most one commit, which ends
#: within one probe's deadline and the fetch's budget.
#:
#: A WAITER IS WOKEN AS THE FETCH ENDS (MCPs board tasks 1e0ee821 and
#: 5280a25d). Every job of one push gate exports the same commit, so all but
#: the first wait here for the first one's fetch, then each finds the commit
#: held in one probe. Looked at on a clock, a waiter missed each release by
#: up to the clock's interval: on lacrymal on 2026-11-04 the export of MCPs
#: 6f20029f0 for MCPs/execution-deploy took its turn after waiting 21 s, all
#: of it between that job's claim and its lease, where the push gate holds
#: the job to 150 s from claim to verdict. The kernel now wakes it.
FETCH_TURN: Final = file_turn.TurnBounds(
    what="mirror fetch turn",
    waited_for="another export fetching into the same mirror",
)

#: How old a ``tmp_pack`` file is when no fetch still writes it: one probe's
#: deadline and the fetch's whole budget, with a probe's deadline to spare.
DEAD_PACK_SECONDS: Final = FETCH_BUDGET_SECONDS + 2 * INIT_TIMEOUT_SECONDS

#: What git says when the remote will not serve the object asked for: the
#: three spellings across protocol versions and server settings. Any of
#: them means the sha is not fetchable from the remote, which for a project
#: on GitHub means it was never pushed.
NOT_ON_REMOTE_MARKERS: Final = (
    "couldn't find remote ref",
    "unadvertised object",
    "not our ref",
)

#: What git says when the remote refused the hub's credential or asked for
#: one the hub could not give, as git 2.43 printed each on 2026-10-20: no
#: credential answered by the helper (prompts are unavailable to the
#: runner), an https credential the remote refused, and an ssh key it does
#: not know. GitHub's ``Repository not found`` is not one: it is also what
#: a missing repository answers, so it stays git's own words under
#: ``EXPORT_FAILED``.
CREDENTIAL_REFUSED_MARKERS: Final = (
    "could not read Username for",
    "Authentication failed for",
    "Permission denied (publickey)",
)

#: What git says, through curl, when this host could not resolve a remote's
#: host name, the name captured: git 2.43 on lacrymal from 21:54 to 22:08Z
#: on 2026-11-14 printed ``Could not resolve host: github.com`` for each of
#: 75 attempts at 15 repositories. The attempts are still sent again, since a
#: resolver may answer a moment later; what the words say is that every
#: other remote on that host would be refused the same way.
HOST_UNRESOLVED_MARKER: Final = "Could not resolve host: "

#: What ends the host name git writes after :data:`HOST_UNRESOLVED_MARKER`
#: in a refusal: the ``;`` between attempts, or a quote, beside whitespace.
HOST_NAME_ENDS: Final = frozenset(";'\"")


def _words(stderr: str) -> str:
    """git's own words from one command, bounded.

    Args:
        stderr: What the command wrote to standard error.

    Returns:
        The first 600 characters, stripped, or a note that it wrote nothing.
    """
    return stderr.strip()[:600] if stderr.strip() else "(git wrote nothing to stderr)"


def unresolved_host(refusal: str) -> str | None:
    """The host name a refused fetch could not resolve, as git named it.

    Args:
        refusal: A refused fetch's message, which carries git's words.

    Returns:
        The first host git said it could not resolve, lowercased, or
        ``None`` when git named none.
    """
    _, marked, rest = refusal.partition(HOST_UNRESOLVED_MARKER)
    host = "".join(
        itertools.takewhile(lambda char: not char.isspace() and char not in HOST_NAME_ENDS, rest)
    )
    return host.lower() if marked and host else None


def git_failure(code: FleetErrorCode, verb: str, stderr: str) -> AppError[FleetErrorCode]:
    """Compose the refusal for a git command that exited non-zero.

    Args:
        code: The refusal's code.
        verb: What was being done, for the message.
        stderr: git's own words, carried verbatim and bounded.

    Returns:
        The error to raise.
    """
    return AppError(code=code, message=f"{verb}: {_words(stderr)}")


def _credential_refused(remote: str, stderr: str) -> AppError[FleetErrorCode]:
    """Compose the refusal for a remote that refused the hub's credential.

    Args:
        remote: The remote the fetch was sent to.
        stderr: git's own words, carried verbatim and bounded.

    Returns:
        ``REMOTE_CREDENTIAL_REJECTED``, naming the remote and the control
        host's credential as what must change.
    """
    return AppError(
        code=FleetErrorCode.REMOTE_CREDENTIAL_REJECTED,
        message=(
            f"{remote} refused the credential this hub's git sent it, or asked for one "
            f"its credential helper did not answer; nothing from it can be exported "
            f"until that credential is renewed on the control host, and sending the "
            f"fetch again would send the same one. git said: {stderr.strip()[:300]}"
        ),
    )


def _fetched(
    argv: tuple[str, ...],
    *,
    remote: str,
    verb: str,
    not_served: Callable[[str], AppError[FleetErrorCode]],
) -> None:
    """Send one fetch until it is done, the remote refuses it, or its attempts run out.

    Args:
        argv: The ``git fetch`` command.
        remote: The remote ``argv`` fetches from, for a refused credential.
        verb: What is fetched where, for the refusal.
        not_served: The refusal for a remote that does not serve what was
            asked for, given git's words.

    Raises:
        AppError: ``REMOTE_CREDENTIAL_REJECTED`` at the first attempt git
            answers with one of :data:`CREDENTIAL_REFUSED_MARKERS`;
            ``not_served``'s refusal at the first it answers with one of
            :data:`NOT_ON_REMOTE_MARKERS`; ``EXPORT_FAILED`` naming every
            attempt's words when none was done.
    """
    deadline = _test_hooks.now() + FETCH_BUDGET_SECONDS
    said: list[str] = []
    while True:
        timeout = min(FETCH_TIMEOUT_SECONDS, deadline - _test_hooks.now())
        fetched = _test_hooks.run(argv, timeout_seconds=timeout)
        if fetched["returncode"] == 0:
            return
        stderr = fetched["stderr"]
        if any(marker in stderr for marker in CREDENTIAL_REFUSED_MARKERS):
            raise _credential_refused(remote, stderr)
        if any(marker in stderr for marker in NOT_ON_REMOTE_MARKERS):
            raise not_served(stderr)
        said.append(f"attempt {len(said) + 1}: {_words(stderr)}")
        if len(said) == FETCH_ATTEMPTS:
            break
        pause = FETCH_PAUSES_SECONDS[len(said) - 1]
        if deadline - _test_hooks.now() <= pause:
            break
        _log.info("%s: %s; sent again in %d s", verb, said[-1], pause)
        _test_hooks.sleep(pause)
    raise AppError(
        code=FleetErrorCode.EXPORT_FAILED,
        message=(
            f"{verb}: no attempt of {len(said)} within {FETCH_BUDGET_SECONDS} s was done; "
            + "; ".join(said)
        ),
    )


def turn_lock(mirror: pathlib.Path) -> pathlib.Path:
    """Where a mirror's fetch turn is held.

    Beside the mirror rather than in it, so nothing git reads or repacks
    holds a file git did not write.

    Args:
        mirror: The mirror's path.

    Returns:
        ``<mirror>.fetch.turn`` in the mirrors directory, which stays
        (:mod:`fleet.core.file_turn`).
    """
    return mirror.with_name(f"{mirror.name}.fetch.turn")


def _age(path: pathlib.Path) -> int | None:
    """How long ago a file was last written.

    Args:
        path: The file.

    Returns:
        Its age in whole seconds, or None when it is gone since it was
        listed, which a pack git renamed into place is.
    """
    try:
        modified = os.stat(path).st_mtime
    except FileNotFoundError:
        return None
    return _test_hooks.now() - int(modified)


def remove_dead_packs(mirror: pathlib.Path) -> tuple[str, ...]:
    """Remove the ``tmp_pack`` files a fetch that died left in the mirror.

    ``git index-pack`` writes a fetch's pack as ``objects/pack/tmp_pack_*``
    and renames it once it is whole, so a fetch killed at its deadline, or a
    runner that died inside one, leaves the file for good: seven of them,
    671512 KiB, in diphtheria's MCPs mirror on 2026-10-22. Asked inside the mirror's
    :data:`FETCH_TURN`, where no other fetch writes, and only of files older
    than :data:`DEAD_PACK_SECONDS`, because ``git gc --auto`` detaches from
    the fetch that starts it and writes young ``tmp_pack`` files of its own
    outside the turn.

    Args:
        mirror: The mirror's path.

    Returns:
        The names of the files removed, in name order.
    """
    removed: list[str] = []
    for path in sorted((mirror / "objects" / "pack").glob("tmp_pack_*")):
        age = _age(path)
        if age is not None and age >= DEAD_PACK_SECONDS:
            path.unlink(missing_ok=True)
            removed.append(path.name)
    if removed:
        _log.info("removed %d dead fetch pack(s) from %s: %s", len(removed), mirror, removed)
    return tuple(removed)


def read(mirror: pathlib.Path, *arguments: str) -> str:
    """Run one git read in a mirror and return its output, stripped.

    Args:
        mirror: The bare mirror.
        arguments: git's arguments.

    Returns:
        Standard output without its surrounding whitespace.

    Raises:
        AppError: ``EXPORT_FAILED`` naming the command and git's words when
            it exits non-zero.
    """
    answered = _test_hooks.run(
        ("git", "-C", str(mirror), *arguments), timeout_seconds=INIT_TIMEOUT_SECONDS
    )
    if answered["returncode"] != 0:
        raise AppError(
            code=FleetErrorCode.EXPORT_FAILED,
            message=(
                f"git {' '.join(arguments)} in {mirror} exited {answered['returncode']}: "
                f"{answered['stderr'].strip()}"
            ),
        )
    return answered["stdout"].strip()


def has_commit(mirror: pathlib.Path, sha: str) -> bool:
    """Whether the mirror already holds the commit.

    Args:
        mirror: The mirror's path.
        sha: The commit.

    Returns:
        True iff ``git cat-file -e <sha>^{{commit}}`` exits 0.
    """
    probe = _test_hooks.run(
        ("git", "-C", str(mirror), "cat-file", "-e", f"{sha}^{{commit}}"),
        timeout_seconds=INIT_TIMEOUT_SECONDS,
    )
    return probe["returncode"] == 0


def fetched(mirror: pathlib.Path, sha: str) -> bool:
    """Whether a finished fetch brought the commit: :data:`FETCHED_REF` reaches it.

    The probe a reader outside the mirror's turn can trust: git moves a ref
    only once the fetch has written every object it names, while
    :func:`has_commit` answers for the commit alone, and a fetch unpacked
    into loose objects, as every small one was before :data:`KEEP_PACK`,
    writes a commit before its tree.

    Args:
        mirror: The mirror's path.
        sha: The commit.

    Returns:
        True iff ``git merge-base --is-ancestor <sha> refs/fleet/fetched``
        exits 0; a commit off that ref's history, or a mirror with no ref,
        answers False and is asked about inside the turn.
    """
    probe = _test_hooks.run(
        ("git", "-C", str(mirror), "merge-base", "--is-ancestor", sha, FETCHED_REF),
        timeout_seconds=INIT_TIMEOUT_SECONDS,
    )
    return probe["returncode"] == 0


def fetch_commit(mirror: pathlib.Path, remote: str, sha: str) -> None:
    """Fetch one commit from the remote into the mirror's :data:`FETCHED_REF`.

    Skipped when the mirror already holds it: a second job for the same sha
    (a re-run, or two packages of one commit) costs no round trip. The probe
    and the fetch share one :data:`FETCH_TURN`, so a job that asks while
    another fetches the same commit waits for it and is then skipped.

    AND A COMMIT A FINISHED FETCH BROUGHT TAKES NO TURN AT ALL (MCPs board task
    5280a25d). Every job of a push gate exports one commit, and once the
    first has fetched it every other found it held only after waiting its
    turn behind the others' probes: on lacrymal at 18:55:00Z on 2026-11-05
    the export of MCPs de4907292 took its turn after waiting 6 s, between its
    job's claim and its first phase. So the mirror is asked first, outside
    the turn, whether :data:`FETCHED_REF` reaches the commit
    (:func:`fetched`), which a fetch moves only once it has written every
    object; a commit it does not reach is asked about inside the turn as
    before, where a fetch under way has ended.

    Args:
        mirror: The mirror's path, already initialised.
        remote: The project's declared remote.
        sha: The commit, forty hex.

    Raises:
        AppError: ``REMOTE_CREDENTIAL_REJECTED`` when the remote refused
            the hub's credential (one of :data:`CREDENTIAL_REFUSED_MARKERS`),
            ``SHA_NOT_ON_REMOTE`` when it will not serve the object (one of
            :data:`NOT_ON_REMOTE_MARKERS` in git's words), ``EXPORT_FAILED``
            when no attempt was done, every attempt's words verbatim.
    """

    def not_served(stderr: str) -> AppError[FleetErrorCode]:
        return AppError(
            code=FleetErrorCode.SHA_NOT_ON_REMOTE,
            message=(
                f"{remote} does not serve {sha}; a commit the remote has never seen is one "
                f"git push away from checkable, and this runner exports only what the remote "
                f"serves. git said: {stderr.strip()[:300]}"
            ),
        )

    if fetched(mirror, sha):
        return
    with file_turn.held(turn_lock(mirror), holder=f"the export of {sha}", bounds=FETCH_TURN):
        remove_dead_packs(mirror)
        if has_commit(mirror, sha):
            return
        _fetched(
            (
                "git",
                "-C",
                str(mirror),
                "fetch",
                "--quiet",
                "--no-tags",
                "--force",
                KEEP_PACK,
                remote,
                f"+{sha}:{FETCHED_REF}",
            ),
            remote=remote,
            verb=f"git fetch {remote} {sha} into {mirror}",
            not_served=not_served,
        )


def fetch_ref(mirror: pathlib.Path, remote: str, ref: str, *, declared_as: str) -> str:
    """Fetch a ref's tip into the mirror and answer the commit it names.

    Never skipped the way :func:`fetch_commit` is: a sha the mirror holds is
    that sha forever, while a ref's tip is a moving answer and the question
    a companion asks, or a project's base branch (MCPs board task
    a48b5236), is what it points at NOW. The fetch and the read of the
    ref share one :data:`FETCH_TURN`, as :func:`fetch_commit`'s do, so two
    jobs never write the one ref at once.

    Args:
        mirror: The mirror, already initialised.
        remote: The declared remote.
        ref: The declared ref, ``main`` or ``refs/heads/main``.
        declared_as: What the registry declares the ref as, for the
            refusal: ``a companion ref`` or ``a project's base branch``.

    Returns:
        The forty-hex commit the ref names.

    Raises:
        AppError: ``REMOTE_CREDENTIAL_REJECTED`` when the remote refused
            the hub's credential (one of :data:`CREDENTIAL_REFUSED_MARKERS`);
            ``COMPANION_REF_NOT_ON_REMOTE`` when it does not serve the ref
            (one of :data:`NOT_ON_REMOTE_MARKERS` in git's words), which is
            a registry line to correct rather than a commit to push;
            ``EXPORT_FAILED`` when no attempt was done, or
            for a fetched ref that does not resolve to a commit, git's
            words verbatim.
    """

    def not_served(stderr: str) -> AppError[FleetErrorCode]:
        return AppError(
            code=FleetErrorCode.COMPANION_REF_NOT_ON_REMOTE,
            message=(
                f"{remote} does not serve {ref!r}, which the registry declares as "
                f"{declared_as}; every job of the project carrying it fails here until "
                f"that line names a ref the remote has. git said: {stderr.strip()[:300]}"
            ),
        )

    with file_turn.held(turn_lock(mirror), holder=f"the fetch of {ref}", bounds=FETCH_TURN):
        remove_dead_packs(mirror)
        _fetched(
            (
                "git",
                "-C",
                str(mirror),
                "fetch",
                "--quiet",
                "--no-tags",
                "--force",
                KEEP_PACK,
                remote,
                f"+{ref}:{COMPANION_REF}",
            ),
            remote=remote,
            verb=f"git fetch {remote} {ref} into {mirror}",
            not_served=not_served,
        )
        resolved = _test_hooks.run(
            ("git", "-C", str(mirror), "rev-parse", f"{COMPANION_REF}^{{commit}}"),
            timeout_seconds=INIT_TIMEOUT_SECONDS,
        )
    if resolved["returncode"] != 0:
        raise git_failure(
            FleetErrorCode.EXPORT_FAILED,
            f"git rev-parse {COMPANION_REF} in {mirror}",
            resolved["stderr"],
        )
    return resolved["stdout"].strip()


__all__ = [
    "COMPANION_REF",
    "CREDENTIAL_REFUSED_MARKERS",
    "DEAD_PACK_SECONDS",
    "FETCHED_REF",
    "FETCH_ATTEMPTS",
    "FETCH_BUDGET_SECONDS",
    "FETCH_PAUSES_SECONDS",
    "FETCH_TIMEOUT_SECONDS",
    "FETCH_TURN",
    "INIT_TIMEOUT_SECONDS",
    "KEEP_PACK",
    "NOT_ON_REMOTE_MARKERS",
    "fetch_commit",
    "fetch_ref",
    "git_failure",
    "has_commit",
    "read",
    "remove_dead_packs",
    "turn_lock",
]
