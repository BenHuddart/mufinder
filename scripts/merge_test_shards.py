"""Check a platform's CI shard outputs against its unsplit collection."""

import hashlib
import json
from pathlib import Path
import sys

from scripts.check_test_durations import load_durations_file


def merge_shards(directory: Path, count: int) -> None:
    """Require one complete pair per shard, with no repeated test IDs."""
    merged = {}
    for shard in range(1, count + 1):
        coverage = directory / f".coverage.shard-{shard}"
        if not coverage.is_file() or not coverage.stat().st_size:
            raise ValueError(f"Missing or empty coverage data in {coverage}")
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
