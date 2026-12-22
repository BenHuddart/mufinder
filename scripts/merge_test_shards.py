"""Check a platform's CI shard outputs against its unsplit collection."""

import contextlib
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import coverage
from coverage.exceptions import DataError

from scripts.check_test_durations import load_durations_file


def _validate_coverage_file(coverage_path: Path) -> None:
    """Require a readable, intact, non-empty SQLite coverage database."""
    if not coverage_path.is_file() or not coverage_path.stat().st_size:
        raise ValueError(f"Missing or empty coverage data in {coverage_path}")
    uri = f"{coverage_path.resolve().as_uri()}?mode=ro"
    try:
        with contextlib.closing(sqlite3.connect(uri, uri=True)) as conn:
            integrity = conn.execute("PRAGMA integrity_check").fetchall()
            if integrity != [("ok",)]:
                raise ValueError(f"SQLite integrity check failed: {integrity}")
            if conn.execute("SELECT version FROM coverage_schema").fetchone() is None:
                raise ValueError("missing coverage_schema version")
            fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
            if fk_violations:
                raise ValueError(f"SQLite foreign key check failed: {fk_violations[:5]}")
        with contextlib.closing(coverage.CoverageData(basename=str(coverage_path))) as data:
            data.read()
            has_arcs = data.has_arcs()
            has_measurements = False
            for filename in sorted(data.measured_files()):
                payload = data.arcs(filename) if has_arcs else data.lines(filename)
                if has_arcs and payload:
                    for arc in payload:
                        if (
                            not isinstance(arc, tuple)
                            or len(arc) != 2
                            or not all(
                                isinstance(endpoint, int) and not isinstance(endpoint, bool)
                                for endpoint in arc
                            )
                        ):
                            raise ValueError(f"Invalid arc entry {arc!r} for {filename}")
                has_measurements = has_measurements or bool(payload)
    except (DataError, sqlite3.Error, TypeError, ValueError, OSError) as exc:
        raise ValueError(f"Unreadable coverage data in {coverage_path}: {exc}") from exc
    if not has_measurements:
        raise ValueError(f"Empty coverage data in {coverage_path}")


def merge_shards(directory: Path, count: int) -> None:
    """Require one complete pair per shard, with no repeated test IDs."""
    merged = {}
    for shard in range(1, count + 1):
        _validate_coverage_file(directory / f".coverage.shard-{shard}")
        timings = directory / f".test_durations.shard-{shard}"
        durations = load_durations_file(timings)
        if not durations:
            raise ValueError(f"Missing or empty timings in {timings}")
        overlap = merged.keys() & durations.keys()
        if overlap:
            raise ValueError(f"Repeated test in {timings}: {min(overlap)}")
        merged.update(durations)
    expected = json.loads((directory / ".test_ids.shard-1").read_text(encoding="utf-8"))
    if not isinstance(expected, list) or not all(isinstance(key, str) for key in expected):
        raise ValueError("Expected a list of test IDs")
    if len(set(expected)) != len(expected):
        raise ValueError("Repeated test in unsplit collection")
    missing = set(expected) - merged.keys()
    extra = merged.keys() - set(expected)
    if missing or extra:
        raise ValueError(f"Missing IDs: {sorted(missing)[:5]}, unexpected IDs: {sorted(extra)[:5]}")
    (directory / ".test_durations").write_text(json.dumps(merged), encoding="utf-8")
    digest = hashlib.sha256(json.dumps(sorted(merged)).encode()).hexdigest()
    print(f"Merged {len(merged)} test timings from {count} shards, IDs SHA256 {digest}")


if __name__ == "__main__":
    merge_shards(Path.cwd(), int(sys.argv[1]))
