"""Checks for the duration cache that balances the CI test shards."""

import json

import pytest

from tests.support.shard_durations import count_grouped_tests_once


def test_the_shard_cache_counts_nested_subtests_only_in_their_parent(tmp_path):
    cache = tmp_path / ".test_durations"
    cache.write_text('{"grouped": 15, "unrelated": 4}', encoding="utf-8")

    def report(phase, seconds, kind=pytest.TestReport):
        return kind(
            nodeid="grouped",
            location=("suite.py", 0, "grouped"),
            keywords={},
            outcome="passed",
            longrepr=None,
            when=phase,
            duration=seconds,
        )

    reports = [
        report("setup", 2),
        report("call", 3, pytest.SubtestReport),
        report("call", 2, pytest.SubtestReport),
        report("call", 7),
        report("teardown", 1),
    ]
    count_grouped_tests_once(cache, reports)
    assert json.loads(cache.read_text(encoding="utf-8")) == {"grouped": 10, "unrelated": 4}
    assert [r.duration for r in reports] == [2, 3, 2, 7, 1]
