"""Check merged pytest-split test durations and write a CI summary.

Parses a merged ``.test_durations`` JSON mapping (``{nodeid: seconds}``), checks
per-test and per-``pytest-xdist`` ``loadscope`` duration budgets against
:data:`PINNED_SLOW_TESTS` and :data:`PINNED_SLOW_SCOPES`, optionally computes
the fraction of collected nodeids missing from a previously restored cache, and
writes a Markdown summary to ``$GITHUB_STEP_SUMMARY`` (when configured).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys

DEFAULT_MAX_TEST_SECONDS = 10.0
DEFAULT_MAX_SCOPE_SECONDS = 90.0
DEFAULT_REFRESH_THRESHOLD = 0.20
DEFAULT_TOP_TESTS = 20
DEFAULT_TOP_SCOPES = 10

#: Tests explicitly allowed to exceed the per-test duration budget on CI
#: (``> 10.0 s``; ``> 3.0 s`` locally). Every ``@pytest.mark.slow`` or
#: ``@pytest.mark.timeout(...)`` mark in ``tests/`` must be listed here with a
#: concise reason, and every entry here must remain marked in ``tests/``
#: (enforced by ``tests/test_agent_harness.py``).
PINNED_SLOW_TESTS: dict[str, str] = {
    "tests/app/test_convergence_examiner.py::TestConvergenceExaminerHoverAndPopOut::test_convergence_examiner_hover_note_stays_whole_beside_its_point": (
        "Draws multi-panel matplotlib figures and inspects hover annotation bounds across variants."
    ),
    "tests/app/test_convergence_examiner.py::TestConvergenceExaminerHoverAndPopOut::test_convergence_examiner_hover_note_stays_whole_in_the_pop_out": (
        "Renders pop-out convergence plot dialog and verifies hover annotation bounds across panels."
    ),
    "tests/app/test_convergence_examiner.py::TestConvergenceExaminerHoverAndPopOut::test_convergence_examiner_pop_out_at_its_smallest_keeps_usable_panels": (
        "Exercises pop-out convergence plot layout across minimum sizes and modes."
    ),
    "tests/app/test_convergence_examiner.py::TestConvergenceExaminerLegendsAndLayout::test_convergence_examiner_at_its_minimum_size_keeps_usable_panels": (
        "Runs 15 constrained-layout matplotlib redraws at minimum dialog size across desktop text scales."
    ),
    "tests/app/test_convergence_examiner.py::TestConvergenceExaminerTickRules::test_convergence_examiner_tick_rule_holds_at_every_size": (
        "Renders multi-panel convergence figures across sizes/modes and verifies rendered tick geometry."
    ),
    "tests/app/test_energy_barriers_widget.py::TestEnergyBarriersWidgetReclassificationAndLayout::test_a_search_finishing_for_a_hop_no_longer_shown_leaves_the_shown_hop": (
        "Runs back-to-back async Voronoi/IDPP candidate searches on the widget to verify stale-result discard."
    ),
    "tests/app/test_job_table_baseline.py::TestJobTableRemovalClauses::test_non_mutating_clauses_on_failed_and_running_rows": (
        "Runs shared non-mutating job-table baseline subtests across every registered workflow table."
    ),
    "tests/app/test_keyboard_baseline.py::test_pages_and_job_dashboard_meet_the_keyboard_baseline": (
        "Walks Tab/Shift+Tab/Escape keyboard contracts across every workflow page and the Job Dashboard."
    ),
    "tests/app/test_magnetic_texture_dialog.py::test_magnetic_texture_dialog_normalization_and_pruning_update_diagnostics": (
        "Rebuilds 2D skyrmion Fourier synthesis, normalisation, topological-charge diagnostics and preview across widget edits."
    ),
    "tests/app/workflow_controllers/test_energy_barriers.py::TestEnergyBarriersControllerSubmissionAndResults::test_energy_barriers_controller_generates_and_removes_paths": (
        "Runs symmetry-aware hop enumeration and path generation up to 4.0 Å on a real ProjectService document."
    ),
    "tests/docs/test_docs_screenshot_watchdog.py::test_an_empty_example_name_is_refused": (
        "Spawns an isolated Python+Qt subprocess to verify screenshot renderer CLI argument validation."
    ),
    "tests/docs/test_docs_screenshot_watchdog.py::test_running_as_module_cleans_up_its_scratch_directory": (
        "Spawns an isolated Python+Qt subprocess to verify module invocation and scratch cleanup."
    ),
    "tests/docs/test_docs_screenshot_watchdog.py::test_settling_deletes_what_the_event_loop_would_have_deleted": (
        "Spawns an isolated Python+Qt subprocess exercising renderer event-loop deferred-delete settling."
    ),
    "tests/docs/test_docs_screenshots.py::test_the_pages_reference_exactly_the_screenshots_the_registry_renders": (
        "Pays module-scoped listings subprocess startup importing Qt and all screenshot example registries."
    ),
    "tests/docs/test_docs_screenshots.py::test_the_renderer_renders_every_scene_of_an_example": (
        "Renders full example screenshot suites in subprocesses; manages its own per-scene timeout."
    ),
    "tests/science/test_demagnetization.py::test_photo_plates_of_any_proportions_match_their_closed_forms": (
        "Evaluates 3D voxel-grid demagnetizing tensors against closed-form plate solutions across aspect ratios."
    ),
    "tests/science/test_energy_barriers_drift.py::TestRigidDriftInvariance::test_hops_and_their_candidates_do_not_depend_on_a_rigid_drift": (
        "Runs Voronoi + IDPP rigid-drift invariance across magnetic CoF2 and tetragonal GdRu2Si2 supercells."
    ),
    "tests/science/test_energy_barriers_drift.py::TestSelfSiteAndFrameDrift::test_a_hop_between_images_of_one_site_matches_its_own_site_at_both_ends": (
        "Runs full symmetry-image hop matching and candidate discovery on drifted magnetic supercells."
    ),
    "tests/science/test_energy_barriers_drift.py::TestTetragonalDriftVerdicts::test_the_relaxed_tetragonal_cells_give_their_hops_and_verdicts": (
        "Runs full relaxed tetragonal GdRu2Si2 hop enumeration and Voronoi/IDPP candidate verdicts."
    ),
    "tests/science/test_polarisation_simulation.py::test_adaptive_sphere_points_converges_caps_and_skips_zf_and_single_crystal": (
        "Exercises adaptive powder-average sphere-point refinement up to convergence and cap."
    ),
    "tests/science/test_polarisation_simulation.py::test_polycrystal_ignores_crystal_orientation_axes": (
        "Runs full powder-averaged polarisation simulations across field geometries and crystal orientations."
    ),
    "tests/science/test_polarisation_simulation.py::test_scalar_applied_field_matches_legacy_stored_applied_field": (
        "Runs full polarisation simulations comparing laboratory-frame scalar and legacy vector applied fields."
    ),
    "tests/services/test_energy_barrier_hops.py::test_a_catalogued_site_on_a_hop_longer_than_the_cell_is_taken_on_its_swap_plane": (
        "Runs Voronoi + IDPP candidate discovery across a 12.5 Å multi-cell hop corridor."
    ),
    "tests/services/test_energy_barrier_hops.py::test_a_hop_between_images_of_one_site_matches_it_at_both_ends": (
        "Runs end-to-end service hop discovery and catalogue matching on a periodic self-site hop."
    ),
}

#: ``pytest-xdist`` ``loadscope`` scopes explicitly allowed to exceed the
#: per-scope duration budget on CI (``> 90.0 s``). Keep empty by grouping large
#: test modules into independent ``Test*`` classes.
PINNED_SLOW_SCOPES: dict[str, str] = {}


@dataclass(frozen=True, slots=True)
class ScopeDuration:
    """Aggregated duration for one ``pytest-xdist`` ``loadscope`` work unit."""

    scope: str
    seconds: float
    test_count: int


@dataclass(frozen=True, slots=True)
class CacheStats:
    """Comparison between merged test nodeids and a restored duration cache."""

    total_nodeids: int
    missing_nodeids: int
    missing_ratio: float
    should_save_cache: bool


@dataclass(frozen=True, slots=True)
class DurationReport:
    """Evaluated duration summary and budget violations."""

    durations: Mapping[str, float]
    total_seconds: float
    top_tests: tuple[tuple[str, float], ...]
    top_scopes: tuple[ScopeDuration, ...]
    over_budget_tests: tuple[tuple[str, float], ...]
    over_budget_scopes: tuple[ScopeDuration, ...]
    cache_stats: CacheStats | None
    max_test_seconds: float
    max_scope_seconds: float

    @property
    def passed(self) -> bool:
        return not self.over_budget_tests and not self.over_budget_scopes


def xdist_loadscope_of(nodeid: str) -> str:
    """Return the ``pytest-xdist`` ``--dist loadscope`` scope key for ``nodeid``."""

    base = nodeid.split("[", 1)[0]
    if "::" not in base:
        return base
    return base.rsplit("::", 1)[0]


def is_pinned_slow_test(nodeid: str, pinned_slow_tests: Mapping[str, str]) -> bool:
    """Return whether ``nodeid`` (or its unparametrised function/class) is pinned."""

    if nodeid in pinned_slow_tests:
        return True
    base = nodeid.split("[", 1)[0]
    if base in pinned_slow_tests:
        return True
    scope = xdist_loadscope_of(base)
    return "::" in scope and scope in pinned_slow_tests


def _unique_timings(pairs):
    timings = dict(pairs)
    if len(timings) != len(pairs):
        raise ValueError("Repeated test ID in timings")
    return timings


def load_durations_file(path: Path) -> dict[str, float]:
    """Load a ``.test_durations`` JSON mapping, treating missing or empty files as ``{}``."""

    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return {}
    payload = json.loads(raw, object_pairs_hook=_unique_timings)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object mapping nodeid to seconds.")
    durations: dict[str, float] = {}
    for key, value in payload.items():
        if not key.strip():
            raise ValueError(f"{path}: expected non-empty nodeid keys.")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"{path}: duration for {key!r} must be a number, got {type(value).__name__}."
            )
        if not 0 <= value < math.inf:
            raise ValueError(f"{path}: expected finite non-negative seconds for {key!r}.")
        durations[key] = float(value)
    if not math.isfinite(sum(durations.values())):
        raise ValueError(f"{path}: non-finite total duration.")
    return durations


def load_prior_durations(path: Path) -> dict[str, float]:
    """A corrupt cache is a cold start for both scheduling and refresh decisions."""
    try:
        return load_durations_file(path)
    except (ValueError, OverflowError, RecursionError):
        print(f"Ignoring invalid duration cache {path}", file=sys.stderr)
        return {}


def compute_cache_stats(
    merged: Mapping[str, float],
    restored: Mapping[str, float] | None,
    *,
    refresh_threshold: float = DEFAULT_REFRESH_THRESHOLD,
) -> CacheStats:
    """Compute how many merged nodeids were absent from ``restored``."""

    total = len(merged)
    if total == 0:
        return CacheStats(
            total_nodeids=0,
            missing_nodeids=0,
            missing_ratio=0.0,
            should_save_cache=False,
        )
    restored_keys = set(restored) if restored else set()
    missing = len(set(merged) - restored_keys)
    ratio = missing / total
    return CacheStats(
        total_nodeids=total,
        missing_nodeids=missing,
        missing_ratio=ratio,
        should_save_cache=ratio >= refresh_threshold,
    )


def evaluate_durations(
    durations: Mapping[str, float],
    *,
    restored: Mapping[str, float] | None = None,
    check_restored: bool = False,
    pinned_slow_tests: Mapping[str, str] = PINNED_SLOW_TESTS,
    pinned_slow_scopes: Mapping[str, str] = PINNED_SLOW_SCOPES,
    max_test_seconds: float = DEFAULT_MAX_TEST_SECONDS,
    max_scope_seconds: float = DEFAULT_MAX_SCOPE_SECONDS,
    refresh_threshold: float = DEFAULT_REFRESH_THRESHOLD,
    top_tests: int = DEFAULT_TOP_TESTS,
    top_scopes: int = DEFAULT_TOP_SCOPES,
) -> DurationReport:
    """Aggregate scope timings, rank slowest tests/scopes, and check budgets."""

    sorted_tests = sorted(durations.items(), key=lambda item: (-item[1], item[0]))
    scope_totals: dict[str, float] = defaultdict(float)
    scope_counts: dict[str, int] = defaultdict(int)
    for nodeid, seconds in durations.items():
        scope = xdist_loadscope_of(nodeid)
        scope_totals[scope] += seconds
        scope_counts[scope] += 1

    sorted_scopes = sorted(
        (
            ScopeDuration(scope=scope, seconds=seconds, test_count=scope_counts[scope])
            for scope, seconds in scope_totals.items()
        ),
        key=lambda item: (-item.seconds, item.scope),
    )

    over_budget_tests = tuple(
        (nodeid, seconds)
        for nodeid, seconds in sorted_tests
        if seconds > max_test_seconds and not is_pinned_slow_test(nodeid, pinned_slow_tests)
    )
    over_budget_scopes = tuple(
        entry
        for entry in sorted_scopes
        if entry.seconds > max_scope_seconds and entry.scope not in pinned_slow_scopes
    )
    cache_stats = (
        compute_cache_stats(durations, restored, refresh_threshold=refresh_threshold)
        if check_restored
        else None
    )
    return DurationReport(
        durations=durations,
        total_seconds=sum(durations.values()),
        top_tests=tuple(sorted_tests[: max(0, top_tests)]),
        top_scopes=tuple(sorted_scopes[: max(0, top_scopes)]),
        over_budget_tests=over_budget_tests,
        over_budget_scopes=over_budget_scopes,
        cache_stats=cache_stats,
        max_test_seconds=max_test_seconds,
        max_scope_seconds=max_scope_seconds,
    )


def format_markdown_summary(
    report: DurationReport,
    *,
    pinned_slow_tests: Mapping[str, str] = PINNED_SLOW_TESTS,
    pinned_slow_scopes: Mapping[str, str] = PINNED_SLOW_SCOPES,
) -> str:
    """Format ``report`` as a GitHub-flavoured Markdown summary."""

    lines: list[str] = ["## Test duration summary", ""]
    if not report.durations:
        lines.append("No recorded test durations found.")
        lines.append("")
        return "\n".join(lines)

    slowest_test_s = report.top_tests[0][1] if report.top_tests else 0.0
    slowest_scope_s = report.top_scopes[0].seconds if report.top_scopes else 0.0
    lines.append(
        f"- **Tests recorded:** {len(report.durations)} "
        f"(total CPU time: {report.total_seconds:.1f} s; "
        f"slowest test: {slowest_test_s:.2f} s; slowest scope: {slowest_scope_s:.2f} s)"
    )
    lines.append(
        f"- **Budgets:** ≤ {report.max_test_seconds:.1f} s per unlisted test, "
        f"≤ {report.max_scope_seconds:.1f} s per unlisted `loadscope` scope"
    )
    if report.cache_stats is not None:
        stats = report.cache_stats
        lines.append(
            f"- **Duration cache staleness:** {stats.missing_nodeids}/{stats.total_nodeids} "
            f"nodeids missing ({stats.missing_ratio:.1%}); "
            f"save cache: `{'true' if stats.should_save_cache else 'false'}`"
        )
    lines.append("")

    if report.top_tests:
        lines.append(f"### Top {len(report.top_tests)} slowest tests")
        lines.append("")
        lines.append("| Rank | Duration (s) | Pinned | Test |")
        lines.append("|---:|---:|:---:|---|")
        for rank, (nodeid, seconds) in enumerate(report.top_tests, start=1):
            pinned = "yes" if is_pinned_slow_test(nodeid, pinned_slow_tests) else "no"
            lines.append(f"| {rank} | {seconds:.2f} | {pinned} | `{nodeid}` |")
        lines.append("")

    if report.top_scopes:
        lines.append(f"### Top {len(report.top_scopes)} slowest xdist scopes")
        lines.append("")
        lines.append("| Rank | Duration (s) | Tests | Pinned | Scope |")
        lines.append("|---:|---:|---:|:---:|---|")
        for rank, entry in enumerate(report.top_scopes, start=1):
            pinned = "yes" if entry.scope in pinned_slow_scopes else "no"
            lines.append(
                f"| {rank} | {entry.seconds:.2f} | {entry.test_count} | {pinned} | `{entry.scope}` |"
            )
        lines.append("")

    if not report.passed:
        lines.append("### Budget violations")
        lines.append("")
        for nodeid, seconds in report.over_budget_tests:
            lines.append(
                f"- Test `{nodeid}` took **{seconds:.2f} s** "
                f"(limit {report.max_test_seconds:.1f} s). Speed it up or mark it "
                "`@pytest.mark.slow` and document a reason in `PINNED_SLOW_TESTS`."
            )
        for entry in report.over_budget_scopes:
            lines.append(
                f"- Scope `{entry.scope}` took **{entry.seconds:.2f} s** across "
                f"{entry.test_count} tests (limit {report.max_scope_seconds:.1f} s). "
                "Group independent tests into `Test*` classes so `loadscope` spreads them."
            )
        lines.append("")

    return "\n".join(lines)


def write_github_outputs(path: Path, stats: CacheStats) -> None:
    """Append cache-staleness outputs to a ``$GITHUB_OUTPUT`` file."""

    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"total_nodeids={stats.total_nodeids}\n")
        handle.write(f"missing_nodeids={stats.missing_nodeids}\n")
        handle.write(f"missing_ratio={stats.missing_ratio:.6f}\n")
        handle.write(f"should_save_cache={'true' if stats.should_save_cache else 'false'}\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--durations",
        type=Path,
        default=Path(".test_durations"),
        help="Path to the merged .test_durations JSON file.",
    )
    parser.add_argument(
        "--restored",
        type=Path,
        default=None,
        help="Optional path to the previously restored .test_durations JSON for staleness checks.",
    )
    parser.add_argument(
        "--max-test-seconds",
        type=float,
        default=DEFAULT_MAX_TEST_SECONDS,
        help="Per-test duration budget in seconds for tests not in PINNED_SLOW_TESTS.",
    )
    parser.add_argument(
        "--max-scope-seconds",
        type=float,
        default=DEFAULT_MAX_SCOPE_SECONDS,
        help="Per-xdist-loadscope duration budget in seconds for unlisted scopes.",
    )
    parser.add_argument(
        "--refresh-threshold",
        type=float,
        default=DEFAULT_REFRESH_THRESHOLD,
        help="Missing-nodeid fraction at or above which should_save_cache is true.",
    )
    parser.add_argument(
        "--top-tests",
        type=int,
        default=DEFAULT_TOP_TESTS,
        help="Number of slowest tests to include in the summary.",
    )
    parser.add_argument(
        "--top-scopes",
        type=int,
        default=DEFAULT_TOP_SCOPES,
        help="Number of slowest xdist scopes to include in the summary.",
    )
    parser.add_argument(
        "--summary",
        type=str,
        default=None,
        help="Markdown summary output path (defaults to $GITHUB_STEP_SUMMARY when set).",
    )
    parser.add_argument(
        "--github-output",
        type=str,
        default=None,
        help="GitHub Actions output file path (defaults to $GITHUB_OUTPUT when set).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        durations = load_durations_file(args.durations)
        restored = load_prior_durations(args.restored) if args.restored is not None else None
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: failed to read test durations: {exc}", file=sys.stderr)
        return 2

    report = evaluate_durations(
        durations,
        restored=restored,
        check_restored=args.restored is not None,
        max_test_seconds=args.max_test_seconds,
        max_scope_seconds=args.max_scope_seconds,
        refresh_threshold=args.refresh_threshold,
        top_tests=args.top_tests,
        top_scopes=args.top_scopes,
    )
    markdown = format_markdown_summary(report)

    summary_target = (
        args.summary if args.summary is not None else os.environ.get("GITHUB_STEP_SUMMARY", "")
    )
    if summary_target:
        summary_path = Path(summary_target)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("a", encoding="utf-8") as handle:
            handle.write(markdown)

    github_output_target = (
        args.github_output
        if args.github_output is not None
        else os.environ.get("GITHUB_OUTPUT", "")
    )
    if github_output_target and report.cache_stats is not None:
        output_path = Path(github_output_target)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        write_github_outputs(output_path, report.cache_stats)

    print(markdown)
    if not report.passed:
        print(
            f"Duration budget check failed: {len(report.over_budget_tests)} over-budget test(s), "
            f"{len(report.over_budget_scopes)} over-budget scope(s).",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
