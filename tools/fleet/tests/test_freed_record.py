"""What retires freed, recorded per run (MCPs board task 1526ece1).

:mod:`fleet.contracts.freed_record` round-trips every line it writes and
refuses what it never writes, and :mod:`fleet.core.records` keeps the lines
in a real file under ``tmp_path``.
"""

from __future__ import annotations

import itertools
import pathlib

import pytest
from platform_core.json_utils import JSONTypeError, JSONValue, dump_json_str, load_json_str

from fleet.contracts.freed_record import FreedRecord, decode_freed_record, encode_freed_record
from fleet.core import records, retire_owed

#: 2026-11-21T22:00:00Z, a sample timestamp for record round-trip cases.
SAMPLE_UNIX = 1_795_298_400


def _line(run_id: str, node: str, at_unix: int, freed_bytes: int) -> FreedRecord:
    """One freed line."""
    return FreedRecord(run_id=run_id, node=node, at_unix=at_unix, freed_bytes=freed_bytes)


class TestTheContract:
    @pytest.mark.parametrize(
        "record",
        [
            _line(run, node, at, freed)
            for run, node, at, freed in itertools.product(
                ("MCPs-packages-db-loki-1795300810", "r"),
                ("loki", "lavender-wsl"),
                (0, SAMPLE_UNIX, 2**40),
                (0, 1, 1_234_567_890_123),
            )
        ],
    )
    def test_every_line_written_reads_back_as_it_was(self, record: FreedRecord) -> None:
        text = dump_json_str(encode_freed_record(record))
        assert decode_freed_record(load_json_str(text)) == record

    @pytest.mark.parametrize(
        ("value", "refusal"),
        [
            ([], "freed record must be a JSON object, got list"),
            (
                {"run_id": "r", "node": "loki", "at_unix": 1, "freed_bytes": -1},
                "freed record's freed_bytes must not be negative, got -1",
            ),
            ({"run_id": "r", "node": "loki", "at_unix": 1}, "freed_bytes"),
            ({"run_id": "r", "node": "loki", "freed_bytes": 1}, "at_unix"),
            ({"run_id": "r", "at_unix": 1, "freed_bytes": 1}, "node"),
            ({"node": "loki", "at_unix": 1, "freed_bytes": 1}, "run_id"),
            ({"run_id": "r", "node": "loki", "at_unix": 1, "freed_bytes": "9"}, "freed_bytes"),
        ],
    )
    def test_a_line_it_never_writes_is_refused_by_name(
        self, value: JSONValue, refusal: str
    ) -> None:
        with pytest.raises(JSONTypeError, match=refusal):
            decode_freed_record(value)

    def test_the_file_keeps_every_line_in_order_and_an_absent_one_reads_empty(
        self, tmp_path: pathlib.Path
    ) -> None:
        path = tmp_path / "runs" / retire_owed.FREED_FILE
        assert records.read_freed(path) == ()
        first = _line("a", "loki", SAMPLE_UNIX, 10)
        second = _line("b", "sedona", SAMPLE_UNIX + 1, 20)

        records.append_freed(path, first)
        records.append_freed(path, second)

        assert records.read_freed(path) == (first, second)
        assert retire_owed.freed_path(tmp_path / "runs" / retire_owed.RETIRES_FILE) == path
