"""Each platform must combine a complete, disjoint set of test shards."""

import contextlib
import hashlib
import json
from pathlib import Path
import sqlite3

import coverage
import pytest

from scripts.merge_test_shards import merge_shards


def _write_coverage_db(
    path: Path,
    lines: dict[str, list[int]] | None = None,
    *,
    arcs: dict[str, list[tuple[int, int]]] | None = None,
) -> Path:
    """Write a minimal valid SQLite coverage database with measured lines or arcs."""
    with contextlib.closing(coverage.CoverageData(basename=str(path))) as data:
        if arcs is not None:
            data.add_arcs(arcs)
        else:
            data.add_lines(lines if lines is not None else {"src/mufinder/example.py": [1]})
        data.write()
    return path


def _write_non_coverage_sqlite(path: Path) -> Path:
    """Write a valid SQLite database without a ``coverage_schema`` table."""
    with contextlib.closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE other (value INTEGER)")
        conn.execute("INSERT INTO other (value) VALUES (1)")
        conn.commit()
    return path


def _write_corrupt_numbits_db(
    path: Path, *, lines: dict[str, list[int]], corrupt_file: str
) -> Path:
    """Write a SQLite coverage database whose ``line_bits.numbits`` holds text for ``corrupt_file``."""
    _write_coverage_db(path, lines=lines)
    with contextlib.closing(sqlite3.connect(path)) as conn:
        updated = conn.execute(
            "UPDATE line_bits SET numbits = 'corrupt' "
            "WHERE file_id = (SELECT id FROM file WHERE path = ?)",
            (corrupt_file,),
        ).rowcount
        assert updated == 1
        conn.commit()
    return path


def _write_corrupt_arc_db(
    path: Path, *, arcs: dict[str, list[tuple[int, int]]], corrupt_file: str
) -> Path:
    """Write a SQLite arc coverage database whose ``arc.tono`` holds text for ``corrupt_file``."""
    _write_coverage_db(path, arcs=arcs)
    with contextlib.closing(sqlite3.connect(path)) as conn:
        updated = conn.execute(
            "UPDATE arc SET tono = 'corrupt' WHERE file_id = (SELECT id FROM file WHERE path = ?)",
            (corrupt_file,),
        ).rowcount
        assert updated == 1
        conn.commit()
    return path


def _write_broken_fk_db(path: Path) -> Path:
    """Write a SQLite coverage database whose ``context`` rows were deleted while keeping ``line_bits``."""
    _write_coverage_db(path, lines={"a.py": [1, 2]})
    with contextlib.closing(sqlite3.connect(path)) as conn:
        deleted = conn.execute("DELETE FROM context").rowcount
        assert deleted >= 1
        conn.commit()
    return path


def _write_file_only_empty_coverage_db(path: Path) -> Path:
    """Write a valid SQLite coverage database with a ``file`` row and zero measured lines/arcs."""
    _write_coverage_db(path, lines={"src/mufinder/empty.py": [1]})
    with contextlib.closing(sqlite3.connect(path)) as conn:
        conn.execute("DELETE FROM line_bits")
        conn.execute("DELETE FROM arc")
        conn.commit()
    return path


def test_merge_after_replacing_one_shard(tmp_path):
    (tmp_path / ".test_ids.shard-1").write_text(json.dumps([str(i) for i in range(1, 9)]))
    for shard in range(1, 9):
        if shard == 1:
            _write_coverage_db(
                tmp_path / f".coverage.shard-{shard}",
                arcs={"src/mufinder/example.py": [(1, 2)]},
            )
        else:
            _write_coverage_db(tmp_path / f".coverage.shard-{shard}")
        (tmp_path / f".test_durations.shard-{shard}").write_text(json.dumps({str(shard): 1}))
    (tmp_path / ".test_durations.shard-3").write_text('{"3": 2}')
    merge_shards(tmp_path, 8)
    assert json.loads((tmp_path / ".test_durations").read_text()) == {
        str(shard): 2 if shard == 3 else 1 for shard in range(1, 9)
    }


@pytest.mark.parametrize(
    ("coverage_mode", "timings", "error"),
    [
        ("missing", '{"b": 1}', r"Missing or empty coverage data.*\.coverage\.shard-2"),
        ("zero", '{"b": 1}', r"Missing or empty coverage data.*\.coverage\.shard-2"),
        ("garbage", '{"b": 1}', r"Unreadable coverage data.*\.coverage\.shard-2"),
        ("single_corrupt", '{"b": 1}', r"Unreadable coverage data.*\.coverage\.shard-2"),
        ("mixed_corrupt", '{"b": 1}', r"Unreadable coverage data.*\.coverage\.shard-2"),
        ("corrupt_arc", '{"b": 1}', r"Unreadable coverage data.*\.coverage\.shard-2"),
        ("broken_fk", '{"b": 1}', r"Unreadable coverage data.*\.coverage\.shard-2"),
        ("file_only_empty", '{"b": 1}', r"Empty coverage data.*\.coverage\.shard-2"),
        ("valid", None, "timings"),
        ("valid", "{}", "timings"),
        ("valid", "{", "Expecting"),
        ("valid", '{"b": -1}', "finite"),
        ("valid", '{"b": NaN}', "finite"),
        ("valid", '{"b": 1e400}', "finite"),
        ("valid", '{"b": true}', "number"),
        ("valid", '{"b": 1, "b": 2}', "Repeated test"),
        ("valid", '{"a": 2}', "Repeated test"),
    ],
)
def test_reject_incomplete_or_overlapping_shards(tmp_path, coverage_mode, timings, error):
    (tmp_path / ".test_ids.shard-1").write_text(json.dumps(["a", "b"]))
    _write_coverage_db(tmp_path / ".coverage.shard-1")
    (tmp_path / ".test_durations.shard-1").write_text('{"a": 1}')
    shard2 = tmp_path / ".coverage.shard-2"
    if coverage_mode == "zero":
        shard2.write_bytes(b"")
    elif coverage_mode == "garbage":
        shard2.write_bytes(b"not sqlite")
    elif coverage_mode == "single_corrupt":
        _write_corrupt_numbits_db(shard2, lines={"a.py": [1]}, corrupt_file="a.py")
    elif coverage_mode == "mixed_corrupt":
        _write_corrupt_numbits_db(shard2, lines={"a.py": [1, 2], "b.py": [3]}, corrupt_file="b.py")
    elif coverage_mode == "corrupt_arc":
        _write_corrupt_arc_db(
            shard2, arcs={"a.py": [(1, 2)], "b.py": [(3, 4)]}, corrupt_file="b.py"
        )
    elif coverage_mode == "broken_fk":
        _write_broken_fk_db(shard2)
    elif coverage_mode == "file_only_empty":
        _write_file_only_empty_coverage_db(shard2)
    elif coverage_mode == "valid":
        _write_coverage_db(shard2)
    if timings is not None:
        (tmp_path / ".test_durations.shard-2").write_text(timings)
    with pytest.raises(ValueError, match=error):
        merge_shards(tmp_path, 2)
    assert not (tmp_path / ".test_durations").exists()


def test_reject_non_coverage_sqlite_without_modifying_input(tmp_path):
    (tmp_path / ".test_ids.shard-1").write_text(json.dumps(["a", "b"]))
    _write_coverage_db(tmp_path / ".coverage.shard-1")
    (tmp_path / ".test_durations.shard-1").write_text('{"a": 1}')
    shard2 = _write_non_coverage_sqlite(tmp_path / ".coverage.shard-2")
    (tmp_path / ".test_durations.shard-2").write_text('{"b": 1}')
    before_bytes = shard2.read_bytes()
    before_digest = hashlib.sha256(before_bytes).hexdigest()

    with pytest.raises(ValueError, match=r"Unreadable coverage data.*\.coverage\.shard-2"):
        merge_shards(tmp_path, 2)

    after_bytes = shard2.read_bytes()
    assert after_bytes == before_bytes
    assert hashlib.sha256(after_bytes).hexdigest() == before_digest
    assert not (tmp_path / ".test_durations").exists()


@pytest.mark.parametrize("expected", [[], ["a"], ["a", "c"], ["a", "b", "c"], ["a", "b", "b"]])
def test_reject_mismatch_with_unsplit_collection(tmp_path, expected):
    (tmp_path / ".test_ids.shard-1").write_text(json.dumps(expected))
    _write_coverage_db(tmp_path / ".coverage.shard-1")
    (tmp_path / ".test_durations.shard-1").write_text('{"a": 1, "b": 2}')
    with pytest.raises(ValueError, match="Missing IDs|Repeated test"):
        merge_shards(tmp_path, 1)
    assert not (tmp_path / ".test_durations").exists()
