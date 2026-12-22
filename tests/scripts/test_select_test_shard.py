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


def _make_test_files(tmp_path, names: list[str]) -> list[str]:
    tests = tmp_path / "tests"
    tests.mkdir(exist_ok=True)
    paths = []
    for name in names:
        path = tests / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        paths.append(f"tests/{name}")
    return sorted(paths)


def test_shard1_overhead_shifts_work_off_shard1_and_matches_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    files = _make_test_files(tmp_path, [f"test_{i}.py" for i in range(6)])
    prior = {f"{name}::test_case": 20.0 for name in files}
    (tmp_path / ".test_durations").write_text(json.dumps(prior))

    unseeded = select_files(tmp_path, 3, shard1_overhead=0.0)
    assert [len(share) for share in unseeded] == [2, 2, 2]

    # Seed shard 1 with 40 s (= 2 files): shard 1 gets 1 file (20 + 40 = 60),
    # shards 2 and 3 get 3 and 2 files (or 2 and 3) with every shard non-empty.
    seeded = select_files(tmp_path, 3, shard1_overhead=40.0)
    assert all(seeded)
    assert len(seeded[0]) < len(seeded[1])
    assert sorted(name for share in seeded for name in share) == files

    cli_shares = []
    for shard in (1, 2, 3):
        main([f"{shard}/3", "--shard1-overhead", "40"])
        cli_shares.append((tmp_path / f".pytest_cache/shard-{shard}.txt").read_text().splitlines())
    assert cli_shares == seeded


@pytest.mark.parametrize("overhead", [10.0, 128.0])
def test_shard1_overhead_falls_back_for_skewed_weights_to_keep_all_shards_non_empty(
    tmp_path, overhead
):
    files = _make_test_files(tmp_path, [f"test_{letter}.py" for letter in "abcd"])
    prior = {
        f"{files[0]}::test_heavy": 100.0,
        f"{files[1]}::test_fast": 1.0,
        f"{files[2]}::test_fast": 1.0,
        f"{files[3]}::test_fast": 1.0,
    }
    (tmp_path / ".test_durations").write_text(json.dumps(prior))

    shares = select_files(tmp_path, 4, shard1_overhead=overhead)
    assert all(shares)
    assert shares == select_files(tmp_path, 4, shard1_overhead=0.0)


def test_shard1_overhead_ignored_when_single_shard_or_cold_cache(tmp_path):
    files = _make_test_files(tmp_path, [f"test_{letter}.py" for letter in "abcd"])

    # Cold cache (no file): overhead must not starve shard 1.
    assert select_files(tmp_path, 2, shard1_overhead=128.0) == select_files(
        tmp_path, 2, shard1_overhead=0.0
    )

    # Cache containing only deleted files is also cold.
    (tmp_path / ".test_durations").write_text(json.dumps({"tests/test_deleted.py::test_x": 50.0}))
    assert select_files(tmp_path, 2, shard1_overhead=128.0) == select_files(
        tmp_path, 2, shard1_overhead=0.0
    )

    # Single shard always returns all files regardless of overhead.
    (tmp_path / ".test_durations").write_text(json.dumps({f"{f}::test_x": 10.0 for f in files}))
    assert select_files(tmp_path, 1, shard1_overhead=128.0) == [files]


def test_shard1_overhead_handles_partial_cache_and_fallback(tmp_path):
    files = _make_test_files(tmp_path, [f"test_{letter}.py" for letter in "abcd"])
    # Partial cache: two recorded files (10 s each), two unrecorded files (median = 10 s).
    # With 15 s overhead on shard 1, shard 2 takes two files (20 s) before shard 1 takes one (25 s),
    # then shard 2 takes the fourth (30 s): 1 file vs 3 files.
    (tmp_path / ".test_durations").write_text(
        json.dumps({f"{files[0]}::test_x": 10.0, f"{files[1]}::test_x": 10.0})
    )
    seeded = select_files(tmp_path, 2, shard1_overhead=15.0)
    assert all(seeded)
    assert len(seeded[0]) == 1 and len(seeded[1]) == 3

    # Huge overhead would leave shard 1 empty, so it falls back to unseeded.
    fallback = select_files(tmp_path, 2, shard1_overhead=1000.0)
    assert all(fallback)
    assert fallback == select_files(tmp_path, 2, shard1_overhead=0.0)


def test_shard1_overhead_tie_breaking_is_deterministic(tmp_path):
    files = _make_test_files(tmp_path, [f"test_{letter}.py" for letter in "abcde"])
    prior = {f"{name}::test_x": 10.0 for name in files}

    (tmp_path / ".test_durations").write_text(json.dumps(prior))
    forward = select_files(tmp_path, 2, shard1_overhead=10.0)

    (tmp_path / ".test_durations").write_text(json.dumps(dict(reversed(prior.items()))))
    reversed_order = select_files(tmp_path, 2, shard1_overhead=10.0)

    assert forward == reversed_order
    # 5 equal 10 s files with 10 s on shard 1: shard 1 gets 2 files (20 + 10 = 30),
    # shard 2 gets 3 files (30), with ties broken by lowest shard index then path order.
    assert forward == [[files[1], files[3]], [files[0], files[2], files[4]]]


@pytest.mark.parametrize("bad_value", [-0.1, float("nan"), float("inf"), True])
def test_select_files_rejects_invalid_shard1_overhead(tmp_path, bad_value):
    _make_test_files(tmp_path, ["test_a.py", "test_b.py"])
    with pytest.raises(ValueError, match="shard1_overhead"):
        select_files(tmp_path, 2, shard1_overhead=bad_value)


@pytest.mark.parametrize("bad_arg", ["-1", "nan", "inf", "auto"])
def test_cli_rejects_invalid_shard1_overhead(bad_arg):
    with pytest.raises(SystemExit) as excinfo:
        main(["1/2", "--shard1-overhead", bad_arg])
    assert excinfo.value.code == 2


def test_partition_validates_initial_loads():
    from scripts.docs_screenshots.shards import partition

    names = ["a", "b"]
    projects = {"a": "a", "b": "b"}
    with pytest.raises(ValueError, match="initial_loads length"):
        partition(names, projects, {}, 2, initial_loads=[1.0])
    with pytest.raises(ValueError, match="initial_loads entries"):
        partition(names, projects, {}, 2, initial_loads=[-1.0, 0.0])
    with pytest.raises(ValueError, match="initial_loads entries"):
        partition(names, projects, {}, 2, initial_loads=[float("inf"), 0.0])
