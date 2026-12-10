"""Reading and appending the three append-only files.

The ledger, the feed and the retire record (:mod:`fleet.contracts.retire_record`,
MCPs board task 8776b828) share every mechanical property -- one JSON object
per line, appended and never rewritten, each line decoded once per process
(:mod:`fleet.core.record_tail`, MCPs board task a1f9d16d) -- and differ only in what
a line means and who reads it. So the mechanics live here once and the
contracts stay separate, which is the DRY split: shared plumbing, distinct
vocabulary.

A MALFORMED LINE IS FATAL, NOT SKIPPED. It would be easy to ignore a line that
does not decode and carry on with the rest; that is the "best effort" this
codebase does not do, and here it has a specific cost. The ledger's live rows
are what a capacity check subtracts from a node's free memory, so a line
skipped is a running dispatch made invisible, and the next dispatch is admitted
onto a node that is already full -- the exact failure the package exists to
prevent. The reader raises and names the line number.

AN APPEND IS MADE IN A TURN (MCPs board task 8d96f89a). Every node runner is
its own process on the hub and they all append to one ledger, one feed and
one retire record, ticking in the same second. Appending mode on the
Windows hub of the time sought to the end and then wrote, two calls, so two
processes appending at once could both write at the same offset, the
longer row's tail surviving
after the shorter row's newline. On 2026-10-14 at 09:48:30Z the finish rows
of MCPs-packages-maketools-lavender-wsl-1791971182 and
MCPs-mcp-shared-py-lavender-wsl-1791971191 landed together: the ledger kept
the second whole and fifteen bytes of the first, every node runner then
raised ``InvalidJsonError`` on every tick, and the fleet claimed nothing for
36 minutes. So each append holds :data:`APPEND_TURN` on a lock beside its
file (:mod:`fleet.core.file_turn`, the turn the lease file has held since the
same failure on 2026-10-11), and one append's line is whole before the next
begins.
"""

from __future__ import annotations

import os
import pathlib
from collections.abc import Callable
from typing import Final

from platform_core.errors import AppError, FleetErrorCode
from platform_core.json_utils import InvalidJsonError, JSONValue, dump_json_str, load_json_str

from fleet.contracts.feed import FeedEvent, decode_feed_event, encode_feed_event
from fleet.contracts.freed_record import FreedRecord, decode_freed_record, encode_freed_record
from fleet.contracts.ledger import LedgerEntry, decode_ledger_entry, encode_ledger_entry, is_live
from fleet.contracts.node import LiveLoad
from fleet.contracts.project import ProjectConfig, run_ram_gb
from fleet.contracts.retire_record import RetireRecord, decode_retire_record, encode_retire_record
from fleet.core import _test_hooks, file_turn, record_tail

#: The turn one append to a record file is made in. Inside it a process
#: appends one line to one file and nothing else.
APPEND_TURN: Final = file_turn.TurnBounds(
    what="append turn",
    waited_for="another process appending to the same record",
)


def append_lock_path(path: pathlib.Path) -> pathlib.Path:
    """Where a record file's append turn is held.

    Args:
        path: The record file.

    Returns:
        The lock file beside it, which stays (:mod:`fleet.core.file_turn`).
    """
    return path.with_name(f"{path.name}.turn")


def _append_line(path: pathlib.Path, line: str) -> None:
    """Append one line to a record file in its append turn.

    Args:
        path: The record file.
        line: The line, without its newline.
    """
    with file_turn.held(
        append_lock_path(path), holder=f"fleet process {os.getpid()}", bounds=APPEND_TURN
    ):
        _test_hooks.append_text(path, line)


def _parse_line(path: pathlib.Path, number: int, line: str) -> JSONValue:
    """Parse one complete, non-blank line of a record file.

    Args:
        path: The file, for the refusal.
        number: The line's 1-based number in the file.
        line: The line, without its newline.

    Returns:
        Its JSON value.

    Raises:
        InvalidJsonError: If the line is not valid JSON, naming the file, the
            line number and the line's start, its cause the parser's own
            error. Until 2026-10-14 this said only "Invalid JSON payload",
            and a torn ledger line took every node runner down with nothing
            in its log saying which file or line.
    """
    try:
        return load_json_str(line)
    except InvalidJsonError as fault:
        raise InvalidJsonError(f"{path} line {number} is not JSON: {line[:120]!r}") from fault


def _ledger_row(path: pathlib.Path, number: int, line: str) -> LedgerEntry:
    """Decode one ledger line.

    Args:
        path: The ledger file.
        number: The line's 1-based number in it.
        line: The line.

    Returns:
        The row.

    Raises:
        AppError: With ``LEDGER_ROW_UNPARSABLE`` if the line is not an
            object. See the module docstring for why this is fatal.
    """
    value = _parse_line(path, number, line)
    if not isinstance(value, dict):
        raise AppError(
            FleetErrorCode.LEDGER_ROW_UNPARSABLE,
            f"{path} line {number} is a {type(value).__name__}, not an object; a "
            "line that cannot be read is a running dispatch made invisible, and the next "
            "capacity check would admit work onto a node that is already full",
        )
    return decode_ledger_entry(value)


def _feed_event(path: pathlib.Path, number: int, line: str) -> FeedEvent:
    """Decode one feed line.

    Args:
        path: The feed file.
        number: The line's 1-based number in it.
        line: The line.

    Returns:
        The event.

    Raises:
        AppError: With ``FEED_EVENT_UNPARSABLE`` if the line is not an object.
    """
    value = _parse_line(path, number, line)
    if not isinstance(value, dict):
        raise AppError(
            FleetErrorCode.FEED_EVENT_UNPARSABLE,
            f"{path} line {number} is a {type(value).__name__}, not an object",
        )
    return decode_feed_event(value)


def _retire_record(path: pathlib.Path, number: int, line: str) -> RetireRecord:
    """Decode one retire record line.

    Args:
        path: The retire record file.
        number: The line's 1-based number in it.
        line: The line.

    Returns:
        The record.
    """
    return decode_retire_record(_parse_line(path, number, line))


def _freed_record(path: pathlib.Path, number: int, line: str) -> FreedRecord:
    """Decode one freed record line.

    Args:
        path: The freed record file.
        number: The line's 1-based number in it.
        line: The line.

    Returns:
        The record.
    """
    return decode_freed_record(_parse_line(path, number, line))


#: The files' readers, each decoding a line once per process
#: (:mod:`fleet.core.record_tail`, MCPs board task a1f9d16d).
_LEDGER: Final = record_tail.RecordTail(_ledger_row)
_FEED: Final = record_tail.RecordTail(_feed_event)
_RETIRES: Final = record_tail.RecordTail(_retire_record)
_FREED: Final = record_tail.RecordTail(_freed_record)


def read_ledger(path: pathlib.Path) -> tuple[LedgerEntry, ...]:
    """Read every dispatch this workspace has recorded.

    Args:
        path: The ledger file.

    Returns:
        Every row, in the order it was appended. An absent file reads as
        empty rather than raising: no dispatch has run in this workspace
        yet, and refusing the first one for having no history would make the
        package impossible to start using. Blank lines are skipped, because
        a trailing newline is normal, and a last line with no newline yet is
        one still being appended, read once it ends.

    Raises:
        AppError: With ``LEDGER_ROW_UNPARSABLE`` if a line does not decode,
            naming the line. See the module docstring for why this is fatal.
        InvalidJsonError: If a complete line is not JSON, naming its file
            and line.
    """
    return _LEDGER.read(path)


def latest_rows(path: pathlib.Path) -> tuple[LedgerEntry, ...]:
    """Read the CURRENT row for each dispatch the ledger knows about.

    THE LEDGER IS APPEND-ONLY, SO A FINISHED RUN STILL HAS A RUNNING ROW IN
    IT. Anything asking what is happening now must therefore reduce to the
    last row per id, and the first version of the live count did not: it
    counted every row whose outcome was ``running``, including the ones
    already superseded. Measured 2026-09-04 on the second real dispatch --
    sedona then allowed one live run, and having run and CANCELLED exactly
    one dispatch it refused every future one as already full. A node's live
    count could only ever go up.

    Args:
        path: The ledger file.

    Returns:
        One row per dispatch, each the most recently appended, in the order
        the dispatches first appear.

    Raises:
        AppError: With ``LEDGER_ROW_UNPARSABLE`` if a line does not decode.
    """
    latest: dict[str, LedgerEntry] = {}
    for row in read_ledger(path):
        latest[row["run_id"]] = row
    return tuple(latest.values())


def live_load(
    path: pathlib.Path, *, node: str, plan_of: Callable[[LedgerEntry], ProjectConfig | None]
) -> LiveLoad:
    """Sum what the dispatches still holding resources on one node were granted.

    Args:
        path: The ledger file.
        node: The node's workspace name.
        plan_of: The plan each run runs under, for its ``worker_cores`` and
            the memory it was booked (:func:`~fleet.contracts.project.run_ram_gb`):
            its kept project spec's, else its registered project's
            (:meth:`fleet.cli._config.LoadedWorkspace.run_plan`, MCPs board
            task 30ca8546).

    Returns:
        How many dispatches on that node are CURRENTLY running -- see
        :func:`latest_rows` for why the distinction is load-bearing -- with
        the workers they were granted and the cores and memory those workers
        may hold.

    Raises:
        AppError: With ``WORKSPACE_PROJECT_UNKNOWN`` when a live run's project
            is neither registered nor kept as its spec, since what its
            workers cost is then unknown, and guessing low is how a node gets
            overloaded.
    """
    live = [row for row in latest_rows(path) if row["node"] == node and is_live(row)]
    cores = 0
    ram_gb = 0.0
    for row in live:
        project = plan_of(row)
        if project is None:
            raise AppError(
                FleetErrorCode.WORKSPACE_PROJECT_UNKNOWN,
                f"live run {row['run_id']} on {node} is of {row['project']}, which neither the "
                "registry registers nor a kept project spec declares, so what its workers hold "
                "is unknown; register the project again or let the run end before this node "
                "takes more work",
            )
        cores += row["workers"] * project["worker_cores"]
        ram_gb += run_ram_gb(project, row["workers"])
    return LiveLoad(
        runs=len(live), workers=sum(row["workers"] for row in live), cores=cores, ram_gb=ram_gb
    )


def append_ledger(path: pathlib.Path, entry: LedgerEntry) -> None:
    """Append one dispatch row.

    Args:
        path: The ledger file.
        entry: The row to record.
    """
    _append_line(path, dump_json_str(encode_ledger_entry(entry)))


def read_feed(path: pathlib.Path) -> tuple[FeedEvent, ...]:
    """Read every event this workspace has emitted.

    Args:
        path: The feed file.

    Returns:
        Every event, in the order it was appended.

    Raises:
        AppError: With ``FEED_EVENT_UNPARSABLE`` if a line is not an object.
        JSONTypeError: If a line is an object that does not decode.
    """
    return _FEED.read(path)


def append_feed(path: pathlib.Path, event: FeedEvent) -> None:
    """Append one event to the stream subscribers tail.

    Args:
        path: The feed file.
        event: The event to emit.
    """
    _append_line(path, dump_json_str(encode_feed_event(event)))


def read_retires(path: pathlib.Path) -> tuple[RetireRecord, ...]:
    """Read every retire a node runner recorded as owed, done or failed.

    Args:
        path: The retire record file.

    Returns:
        Every line, in the order it was appended.

    Raises:
        JSONTypeError: If a line is not JSON or does not decode, which is
            fatal for the reason the module docstring gives: a line skipped
            is a run's directory nothing retires.
    """
    return _RETIRES.read(path)


def append_retire(path: pathlib.Path, record: RetireRecord) -> None:
    """Append one change in a run's retire.

    Args:
        path: The retire record file.
        record: The line to record.
    """
    _append_line(path, dump_json_str(encode_retire_record(record)))


def read_freed(path: pathlib.Path) -> tuple[FreedRecord, ...]:
    """Read every retire's freed bytes (:mod:`fleet.contracts.freed_record`).

    Args:
        path: The freed record file.

    Returns:
        Every line, in the order it was appended; none when the file is absent.

    Raises:
        JSONTypeError: If a line is not JSON or does not decode.
    """
    return _FREED.read(path)


def append_freed(path: pathlib.Path, record: FreedRecord) -> None:
    """Append what one retire freed.

    Args:
        path: The freed record file.
        record: The line to record.
    """
    _append_line(path, dump_json_str(encode_freed_record(record)))


__all__ = [
    "append_feed",
    "append_freed",
    "append_ledger",
    "append_retire",
    "latest_rows",
    "live_load",
    "read_feed",
    "read_ledger",
    "read_retires",
]
