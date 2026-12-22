"""Unit tests for ``scripts/check_test_durations.py``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import check_test_durations as mod


def test_load_durations_handles_missing_and_empty_files(tmp_path: Path) -> None:
    assert mod.load_durations_file(tmp_path / "missing.json") == {}

    empty = tmp_path / "empty.json"
    empty.write_text("   \n", encoding="utf-8")
    assert mod.load_durations_file(empty) == {}


def test_load_durations_rejects_invalid_payloads(tmp_path: Path) -> None:
    non_dict = tmp_path / "list.json"
    non_dict.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        mod.load_durations_file(non_dict)

    bad_value = tmp_path / "bad_val.json"
    bad_value.write_text('{"tests/a.py::test_x": "fast"}', encoding="utf-8")
    with pytest.raises(ValueError, match="must be a number"):
        mod.load_durations_file(bad_value)

    bool_value = tmp_path / "bool_val.json"
    bool_value.write_text('{"tests/a.py::test_x": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="must be a number"):
        mod.load_durations_file(bool_value)


def test_xdist_loadscope_groups_module_functions_and_classes() -> None:
    assert mod.xdist_loadscope_of("tests/app/test_a.py::test_one[1]") == "tests/app/test_a.py"
    assert (
        mod.xdist_loadscope_of("tests/app/test_a.py::test_one[ns::param]") == "tests/app/test_a.py"
    )
    assert (
        mod.xdist_loadscope_of("tests/app/test_a.py::TestGroup::test_one[ns::param]")
        == "tests/app/test_a.py::TestGroup"
    )
    assert mod.xdist_loadscope_of("plain_nodeid") == "plain_nodeid"


def test_over_budget_unpinned_test_fails_while_pinned_slow_test_passes() -> None:
    assert mod.DEFAULT_MAX_TEST_SECONDS == 10.0
    pinned = {
        "tests/science/test_slow.py::test_heavy": "Expensive physical probe.",
        "tests/app/test_cls.py::TestSlowGroup": "Whole slow class.",
    }
    durations = {
        "tests/science/test_slow.py::test_heavy[case-a]": 14.5,
        "tests/app/test_cls.py::TestSlowGroup::test_part": 12.0,
        "tests/services/test_fast.py::test_regression": 10.4,
        "tests/services/test_fast.py::test_borderline_ok": 8.5,
        "tests/services/test_fast.py::test_ok": 1.2,
    }

    report = mod.evaluate_durations(durations, pinned_slow_tests=pinned)
    assert report.max_test_seconds == 10.0
    assert not report.passed
    assert report.over_budget_tests == (("tests/services/test_fast.py::test_regression", 10.4),)
    assert report.over_budget_scopes == ()

    passing = mod.evaluate_durations(
        {k: v for k, v in durations.items() if k != "tests/services/test_fast.py::test_regression"},
        pinned_slow_tests=pinned,
    )
    assert passing.passed


def test_over_budget_scope_fails_unless_split_or_pinned() -> None:
    assert mod.DEFAULT_MAX_SCOPE_SECONDS == 90.0
    under_budget = {f"tests/app/test_big.py::test_{i}": 2.5 for i in range(25)}  # 62.5 s <= 90.0 s
    assert mod.evaluate_durations(under_budget).passed

    durations = {f"tests/app/test_big.py::test_{i}": 2.5 for i in range(37)}  # 92.5 s > 90.0 s
    report = mod.evaluate_durations(durations)
    assert report.max_scope_seconds == 90.0
    assert not report.passed
    assert report.over_budget_tests == ()
    assert len(report.over_budget_scopes) == 1
    assert report.over_budget_scopes[0].scope == "tests/app/test_big.py"
    assert report.over_budget_scopes[0].seconds == pytest.approx(92.5)
    assert report.over_budget_scopes[0].test_count == 37

    pinned_report = mod.evaluate_durations(
        durations,
        pinned_slow_scopes={"tests/app/test_big.py": "Tracked scope exception."},
    )
    assert pinned_report.passed

    # Grouping into Test* classes splits the scope below the 90 s budget.
    grouped = {f"tests/app/test_big.py::TestPart{i % 3}::test_{i}": 2.5 for i in range(37)}
    grouped_report = mod.evaluate_durations(grouped)
    assert grouped_report.passed


@pytest.mark.parametrize(
    ("restored_keys", "expected_missing", "expected_save"),
    [
        (None, 10, True),
        (set(), 10, True),
        ({f"tests/t.py::test_{i}" for i in range(9)}, 1, False),  # 10% < 20%
        ({f"tests/t.py::test_{i}" for i in range(8)}, 2, True),  # 20% >= 20%
        ({f"tests/t.py::test_{i}" for i in range(10)}, 0, False),  # 0%
    ],
)
def test_cache_staleness_threshold(
    restored_keys: set[str] | None, expected_missing: int, expected_save: bool
) -> None:
    merged = {f"tests/t.py::test_{i}": 0.1 for i in range(10)}
    restored = None if restored_keys is None else {k: 0.1 for k in restored_keys}

    stats = mod.compute_cache_stats(merged, restored, refresh_threshold=0.20)
    assert stats.total_nodeids == 10
    assert stats.missing_nodeids == expected_missing
    assert stats.should_save_cache is expected_save


def test_empty_merged_durations_never_requests_cache_save() -> None:
    stats = mod.compute_cache_stats({}, None, refresh_threshold=0.20)
    assert stats.total_nodeids == 0
    assert stats.missing_nodeids == 0
    assert stats.missing_ratio == 0.0
    assert stats.should_save_cache is False


def test_cli_writes_github_step_summary_and_outputs(tmp_path: Path, monkeypatch) -> None:
    merged_path = tmp_path / ".test_durations"
    restored_path = tmp_path / ".test_durations.restored"
    summary_path = tmp_path / "summary.md"
    output_path = tmp_path / "github_output.txt"

    merged_path.write_text(
        json.dumps(
            {
                "tests/a.py::test_one": 1.25,
                "tests/a.py::test_two": 2.5,
                "tests/b.py::TestGroup::test_three": 0.75,
                "tests/c.py::test_new": 0.5,
            }
        ),
        encoding="utf-8",
    )
    restored_path.write_text(
        json.dumps(
            {
                "tests/a.py::test_one": 1.1,
                "tests/a.py::test_two": 2.4,
                "tests/b.py::TestGroup::test_three": 0.7,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_path))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output_path))

    rc = mod.main(
        [
            "--durations",
            str(merged_path),
            "--restored",
            str(restored_path),
            "--top-tests",
            "2",
            "--top-scopes",
            "2",
        ]
    )

    assert rc == 0
    summary = summary_path.read_text(encoding="utf-8")
    assert "## Test duration summary" in summary
    assert "≤ 10.0 s per unlisted test, ≤ 90.0 s per unlisted `loadscope` scope" in summary
    assert "### Top 2 slowest tests" in summary
    assert "`tests/a.py::test_two`" in summary
    assert "### Top 2 slowest xdist scopes" in summary
    assert "`tests/a.py`" in summary
    assert "1/4 nodeids missing (25.0%)" in summary

    outputs = dict(
        line.split("=", 1) for line in output_path.read_text(encoding="utf-8").splitlines()
    )
    assert outputs["total_nodeids"] == "4"
    assert outputs["missing_nodeids"] == "1"
    assert outputs["should_save_cache"] == "true"


def test_cli_returns_nonzero_on_violation_and_still_writes_summary(tmp_path: Path) -> None:
    merged_path = tmp_path / ".test_durations"
    summary_path = tmp_path / "summary.md"
    merged_path.write_text(json.dumps({"tests/a.py::test_too_slow": 11.25}), encoding="utf-8")

    rc = mod.main(
        [
            "--durations",
            str(merged_path),
            "--summary",
            str(summary_path),
        ]
    )

    assert rc == 1
    summary = summary_path.read_text(encoding="utf-8")
    assert "### Budget violations" in summary
    assert "tests/a.py::test_too_slow" in summary
    assert "(limit 10.0 s)" in summary

    assert (
        mod.main(
            [
                "--durations",
                str(merged_path),
                "--max-test-seconds",
                "12.0",
                "--summary",
                str(tmp_path / "summary_override.md"),
            ]
        )
        == 0
    )


def test_cli_handles_missing_durations_file_cleanly(tmp_path: Path) -> None:
    summary_path = tmp_path / "summary.md"
    rc = mod.main(
        [
            "--durations",
            str(tmp_path / "does_not_exist.json"),
            "--summary",
            str(summary_path),
        ]
    )
    assert rc == 0
    assert "No recorded test durations found." in summary_path.read_text(encoding="utf-8")


def test_cli_returns_two_on_malformed_json(tmp_path: Path) -> None:
    broken = tmp_path / ".test_durations"
    broken.write_text("{not-json", encoding="utf-8")
    assert mod.main(["--durations", str(broken)]) == 2


def test_malformed_prior_marks_every_timing_missing(tmp_path, monkeypatch):
    merged = tmp_path / ".test_durations"
    merged.write_text('{"tests/test_a.py::test_one": 1}')
    restored = tmp_path / ".test_durations.restored"
    restored.write_text("{")
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    assert mod.main(["--durations", str(merged), "--restored", str(restored)]) == 0
    assert "missing_nodeids=1" in output.read_text()
    assert "should_save_cache=true" in output.read_text()


def test_cli_report_only_writes_summary_and_cache_outputs_without_failing_budgets(
    tmp_path: Path, monkeypatch
) -> None:
    merged_path = tmp_path / ".test_durations"
    restored_path = tmp_path / ".test_durations.restored"
    summary_path = tmp_path / "summary.md"
    output_path = tmp_path / "github_output.txt"

    # Both an over-budget test (> 10 s) and an over-budget scope (> 90 s).
    merged_data = {
        "tests/a.py::test_too_slow": 12.5,
        **{f"tests/big.py::test_{i}": 5.0 for i in range(20)},
    }
    merged_path.write_text(json.dumps(merged_data), encoding="utf-8")
    restored_path.write_text(json.dumps({"tests/a.py::test_too_slow": 12.0}), encoding="utf-8")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_path))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output_path))

    rc = mod.main(
        [
            "--report-only",
            "--durations",
            str(merged_path),
            "--restored",
            str(restored_path),
        ]
    )

    assert rc == 0
    summary = summary_path.read_text(encoding="utf-8")
    assert "## Test duration summary" in summary
    assert "`tests/a.py::test_too_slow`" in summary
    assert "`tests/big.py`" in summary
    outputs = dict(
        line.split("=", 1) for line in output_path.read_text(encoding="utf-8").splitlines()
    )
    assert outputs["total_nodeids"] == "21"
    assert outputs["missing_nodeids"] == "20"
    assert outputs["should_save_cache"] == "true"


def test_cli_report_only_still_returns_two_on_corrupt_durations(tmp_path: Path) -> None:
    broken = tmp_path / ".test_durations"
    broken.write_text("{not-json", encoding="utf-8")
    assert mod.main(["--report-only", "--durations", str(broken)]) == 2
