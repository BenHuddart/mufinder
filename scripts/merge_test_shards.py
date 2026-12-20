"""Check Windows CI shard outputs before combining coverage and caching timings."""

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
    (directory / ".test_durations").write_text(json.dumps(merged), encoding="utf-8")
    print(f"Merged {len(merged)} test timings from {count} shards.")


if __name__ == "__main__":
    merge_shards(Path.cwd(), int(sys.argv[1]))
