"""Count nested pytest timings once in the worker balancing data."""

from collections import defaultdict
from collections.abc import Iterable
import json
from pathlib import Path

import pytest


def count_grouped_tests_once(path: Path, reports: Iterable[object]) -> None:
    """Correct pytest-split's per-node totals without changing pytest's own reports."""

    grouped = set()
    elapsed: dict[str, float] = defaultdict(float)
    for report in reports:
        if isinstance(report, pytest.SubtestReport):
            grouped.add(report.nodeid)
        elif isinstance(report, pytest.TestReport):
            elapsed[report.nodeid] += report.duration

    if grouped:
        durations = json.loads(path.read_text(encoding="utf-8"))
        for nodeid in grouped.intersection(elapsed):
            durations[nodeid] = elapsed[nodeid]
        path.write_text(json.dumps(durations, sort_keys=True, indent=4), encoding="utf-8")
