"""Windows CI must combine a complete, disjoint set of test shards."""

import json

import pytest

from scripts.merge_test_shards import merge_shards


def test_merge_after_replacing_one_shard(tmp_path):
    for shard in range(1, 9):
        (tmp_path / f".coverage.shard-{shard}").write_bytes(b"coverage")
        (tmp_path / f".test_durations.shard-{shard}").write_text(json.dumps({str(shard): 1}))
    (tmp_path / ".test_durations.shard-3").write_text('{"3": 2}')
    merge_shards(tmp_path, 8)
    assert json.loads((tmp_path / ".test_durations").read_text()) == {
        str(shard): 2 if shard == 3 else 1 for shard in range(1, 9)
    }


@pytest.mark.parametrize(
    ("coverage", "timings", "error"),
    [
        (None, '{"b": 1}', "coverage"),
        (b"", '{"b": 1}', "coverage"),
        (b"data", None, "timings"),
        (b"data", "{}", "timings"),
        (b"data", '{"a": 2}', "Repeated test"),
    ],
)
def test_reject_incomplete_or_overlapping_shards(tmp_path, coverage, timings, error):
    (tmp_path / ".coverage.shard-1").write_bytes(b"data")
    (tmp_path / ".test_durations.shard-1").write_text('{"a": 1}')
    if coverage is not None:
        (tmp_path / ".coverage.shard-2").write_bytes(coverage)
    if timings is not None:
        (tmp_path / ".test_durations.shard-2").write_text(timings)
    with pytest.raises(ValueError, match=error):
        merge_shards(tmp_path, 2)
    assert not (tmp_path / ".test_durations").exists()
