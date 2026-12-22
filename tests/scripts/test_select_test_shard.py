"""CI file selection must be stable across runners using one prior cache."""

import json

import pytest

from scripts.select_test_shard import main, select_files


@pytest.mark.parametrize("prior", [None, "{", "[]", '{"tests/test_b.py::x": -1}', "{}"])
def test_cold_selection_uses_only_checkout_files(tmp_path, monkeypatch, prior):
    monkeypatch.chdir(tmp_path)
    tests = tmp_path / "tests"
    tests.mkdir()
    for name in ("test_c.py", "test_b.py", "a_test.py", "helper.py"):
        (tests / name).touch()
    (tmp_path / "test_outside.py").touch()
    if prior is not None:
        (tmp_path / ".test_durations").write_text(prior)
    stale = tmp_path / ".test_durations.shard-1"
    stale.write_text("{")
    main("1/2")
    assert not stale.exists()
    assert (tmp_path / ".pytest_cache/shard-1.txt").read_text().splitlines() == [
        "tests/a_test.py",
        "tests/test_c.py",
    ]
    assert select_files(tmp_path, 2)[1] == ["tests/test_b.py"]
    with pytest.raises(ValueError, match="Cannot fill"):
        select_files(tmp_path, 4)


def test_longest_whole_file_first_with_median_for_new_files(tmp_path):
    tests = tmp_path / "tests" / "app"
    tests.mkdir(parents=True)
    a, b, c, d = files = [f"tests/app/test_{letter}.py" for letter in "abcd"]
    for name in files:
        (tmp_path / name).touch()
    prior = {
        f"{a}::test_a": 1,
        f"{b}::TestB::test_b[1]": 5,
        f"{b}::TestB::test_b[2]": 5,
        f"{c}::test_c": 6,
        "tests/test_deleted.py::test_gone": 100,
        "../test_outside.py::test_x": 200,
    }
    # 10 vs 6 + 6 (median), then the last second goes to the first shard.
    for timings in (prior, dict(reversed(prior.items()))):
        (tmp_path / ".test_durations").write_text(json.dumps(timings))
        assert select_files(tmp_path, 2) == [[a, b], [c, d]]
