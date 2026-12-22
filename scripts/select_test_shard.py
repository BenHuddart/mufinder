"""Select whole test files before each CI runner starts pytest."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
import hashlib
import math
from pathlib import Path

from scripts.check_test_durations import load_prior_durations
from scripts.docs_screenshots.shards import parse_shard, partition


def _validate_overhead(value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0.0
    ):
        raise ValueError(f"shard1_overhead must be a finite non-negative number, got {value!r}")
    return float(value)


def select_files(root: Path, count: int, shard1_overhead: float = 0.0) -> list[list[str]]:
    """Balance files in checkout order, using the cache only for weights.

    When ``shard1_overhead`` is positive, ``count > 1`` and at least one
    checkout file has recorded timings, shard 1's initial load is seeded with
    ``shard1_overhead`` (in single-worker duration seconds, equal to
    ``PYTEST_WORKERS * serial_collect_seconds``). If seeding would leave any
    shard empty, the split falls back to an unseeded partition.
    """
    overhead = _validate_overhead(shard1_overhead)
    files = sorted(
        path.relative_to(root).as_posix()
        for path in (root / "tests").rglob("*.py")
        if path.is_file() and (path.name.startswith("test_") or path.name.endswith("_test.py"))
    )
    if len(files) < count:
        raise ValueError(f"Cannot fill {count} shards with {len(files)} files")
    groups = {name: name for name in files}
    weights: dict[str, float] = defaultdict(float)
    prior = load_prior_durations(root / ".test_durations")
    for nodeid in sorted(prior):
        name = nodeid.partition("::")[0]
        if name in groups:
            weights[name] += prior[nodeid]
    print(f"Found {len(files)} test files, {len(weights)} with recorded timings.")
    if overhead > 0.0 and count > 1 and weights:
        initial_loads = [overhead, *([0.0] * (count - 1))]
        shares = partition(files, groups, weights, count, initial_loads=initial_loads)
        if all(shares):
            return shares
        print(
            f"Falling back to unseeded split: --shard1-overhead {overhead:g} "
            "would leave a shard empty."
        )
    return partition(files, groups, weights, count)


def _non_negative_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from exc
    if not math.isfinite(value) or value < 0.0:
        raise argparse.ArgumentTypeError(f"expected a finite non-negative number, got {text!r}")
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "spec",
        help="Shard selector in K/N form (for example 1/8).",
    )
    parser.add_argument(
        "--shard1-overhead",
        type=_non_negative_float,
        default=0.0,
        help=(
            "Initial LPT load in single-worker duration seconds seeded onto shard 1 "
            "to offset its unsplit serial collection (default: 0.0)."
        ),
    )
    return parser


def main(argv: Sequence[str] | str | None = None) -> None:
    if isinstance(argv, str):
        argv = [argv]
    args = _build_parser().parse_args(argv)
    shard, count = parse_shard(args.spec)
    files = select_files(Path.cwd(), count, shard1_overhead=args.shard1_overhead)[shard - 1]
    response = Path(f".pytest_cache/shard-{shard}.txt")
    response.parent.mkdir(exist_ok=True)
    payload = "".join(f"{name}\n" for name in files).encode()
    response.write_bytes(payload)
    # pytest-split reads the output file at startup even with --clean-durations.
    Path(f".test_durations.shard-{shard}").unlink(missing_ok=True)
    print(f"Shard {args.spec}: {len(files)} files, SHA256 {hashlib.sha256(payload).hexdigest()}")


if __name__ == "__main__":
    main()
