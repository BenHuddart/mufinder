"""Select whole test files before each CI runner starts pytest."""

from collections import defaultdict
import hashlib
from pathlib import Path
import sys

from scripts.check_test_durations import load_prior_durations
from scripts.docs_screenshots.shards import parse_shard, partition


def select_files(root: Path, count: int) -> list[list[str]]:
    """Balance files in checkout order, using the cache only for weights."""
    files = sorted(
        path.relative_to(root).as_posix()
        for path in (root / "tests").rglob("*.py")
        if path.is_file() and (path.name.startswith("test_") or path.name.endswith("_test.py"))
    )
    if len(files) < count:
        raise ValueError(f"Cannot fill {count} shards with {len(files)} files")
    groups = {name: name for name in files}
    weights = defaultdict(float)
    prior = load_prior_durations(root / ".test_durations")
    for nodeid in sorted(prior):
        name = nodeid.partition("::")[0]
        if name in groups:
            weights[name] += prior[nodeid]
    print(f"Found {len(files)} test files, {len(weights)} with recorded timings.")
    return partition(files, groups, weights, count)


def main(spec: str) -> None:
    shard, count = parse_shard(spec)
    files = select_files(Path.cwd(), count)[shard - 1]
    response = Path(f".pytest_cache/shard-{shard}.txt")
    response.parent.mkdir(exist_ok=True)
    payload = "".join(f"{name}\n" for name in files).encode()
    response.write_bytes(payload)
    # pytest-split reads the output file at startup even with --clean-durations.
    Path(f".test_durations.shard-{shard}").unlink(missing_ok=True)
    print(f"Shard {spec}: {len(files)} files, SHA256 {hashlib.sha256(payload).hexdigest()}")


if __name__ == "__main__":
    main(sys.argv[1])
