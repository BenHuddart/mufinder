"""Tests for queue-name and walltime checks."""

from __future__ import annotations

import pytest

from mufinder.domain.cluster import ClusterNodeGroup, ClusterQueue
from mufinder.services.cluster_queues import (
    ProcessPlacement,
    capacity_issue,
    describe_node_groups,
    equal_placements,
    is_valid_queue_name,
    max_memory_per_process_gb,
    memory_issue,
    node_group_issues,
    parse_walltime_seconds,
    placement_issue,
    processes_a_node_holds,
    queue_issues,
    walltime_issue,
)

#: 19 nodes that run 32 processes and 28 that run 64.
_REDWOOD_NODES = (
    ClusterNodeGroup(count=19, processes=32),
    ClusterNodeGroup(count=28, processes=64),
)


@pytest.mark.parametrize(
    ("walltime", "seconds"),
    [
        ("30", 30 * 60),
        ("30:15", 30 * 60 + 15),
        ("01:00:00", 3600),
        ("120:00:00", 120 * 3600),
        ("2-00", 2 * 86400),
        ("1-12:30", 86400 + 12 * 3600 + 30 * 60),
        ("1-00:00:01", 86401),
        (" 00:10:00 ", 600),
    ],
)
def test_parse_walltime_accepts_slurm_formats(walltime: str, seconds: int) -> None:
    assert parse_walltime_seconds(walltime) == seconds


@pytest.mark.parametrize("walltime", ["", "1h", "1:2:3:4", "-1", "1-", "a:00:00"])
def test_parse_walltime_rejects_other_text(walltime: str) -> None:
    assert parse_walltime_seconds(walltime) is None


def test_walltime_issue_checks_format_and_queue_limit() -> None:
    assert walltime_issue("") == ""
    assert walltime_issue("12:00:00", max_walltime="1-00:00:00") == ""
    assert "not a walltime" in walltime_issue("soon")
    issue = walltime_issue("2-00:00:00", max_walltime="1-00:00:00", queue_name="daily")
    assert "longer than the 1-00:00:00 maximum for queue 'daily'" in issue
    # An unreadable limit is not enforced; the setup dialog reports it instead.
    assert walltime_issue("2-00:00:00", max_walltime="forever") == ""


@pytest.mark.parametrize("name", ["daily", "gpu-a100", "short.q", "hourly,daily", "my_queue"])
def test_valid_queue_names(name: str) -> None:
    assert is_valid_queue_name(name)


@pytest.mark.parametrize("name", ["", "two words", "daily;rm", "a,,b", ",daily", "$(x)"])
def test_invalid_queue_names(name: str) -> None:
    assert not is_valid_queue_name(name)


def test_queue_issues_accepts_valid_queues() -> None:
    queues = [
        ClusterQueue(name="hourly", default_walltime="00:59:00", max_walltime="01:00:00"),
        ClusterQueue(
            name="daily", max_walltime="1-00:00:00", cores_per_node=88, default_mem_per_cpu_gb=8.0
        ),
    ]

    assert queue_issues(queues, profile_walltime="12:00:00") == []
    assert queue_issues([]) == []


@pytest.mark.parametrize(
    ("queue", "expected"),
    [
        (ClusterQueue(name=""), "The queue in row 1 has no name."),
        (ClusterQueue(name="two words"), "'two words' is not a queue name."),
        (ClusterQueue(name="q", max_walltime="forever"), "Queue 'q': 'forever' is not a walltime."),
        (
            ClusterQueue(name="q", default_walltime="2-00:00:00", max_walltime="1-00:00:00"),
            "Queue 'q': The walltime 2-00:00:00 is longer than the 1-00:00:00 maximum for queue 'q'.",
        ),
        (
            ClusterQueue(name="q", max_walltime="06:00:00"),
            "The queue uses the cluster's default walltime",
        ),
        (
            ClusterQueue(name="q", cores_per_node=0),
            "Queue 'q': cores per node must be a positive whole number.",
        ),
        (
            ClusterQueue(name="q", default_memory_gb=-1.0),
            "Queue 'q': memory must be a positive number of GB.",
        ),
        (
            ClusterQueue(name="q", default_mem_per_cpu_gb=0.0),
            "Queue 'q': memory must be a positive number of GB.",
        ),
    ],
)
def test_queue_issues_reports_each_problem(queue: ClusterQueue, expected: str) -> None:
    issues = queue_issues([queue], profile_walltime="12:00:00")

    assert len(issues) == 1 and expected in issues[0]


def test_queue_issues_reports_duplicate_names() -> None:
    assert queue_issues([ClusterQueue(name="q"), ClusterQueue(name="q")]) == [
        "The queue 'q' is listed twice."
    ]


def test_process_placement_splits_the_total_and_formats_the_addqueue_argument() -> None:
    placement = ProcessPlacement.split(128, 64)

    assert placement == ProcessPlacement(nodes=2, per_node=64)
    assert placement.addqueue_argument() == "2x64"


def test_process_placement_refuses_a_split_that_does_not_divide_the_total() -> None:
    with pytest.raises(ValueError, match="does not divide 96 cores"):
        ProcessPlacement.split(96, 64)


@pytest.mark.parametrize(
    ("total", "expected"),
    [
        (128, ["2x64", "4x32", "8x16", "16x8", "32x4"]),
        (96, ["2x48", "3x32", "4x24", "6x16", "8x12", "12x8", "16x6", "24x4", "32x3"]),
        (37, ["1x37", "37x1"]),
        (2000, []),
    ],
)
def test_equal_placements_lists_the_splits_the_nodes_hold(total: int, expected: list[str]) -> None:
    placements = equal_placements(total, _REDWOOD_NODES)

    assert [placement.addqueue_argument() for placement in placements] == expected


def test_equal_placements_without_node_groups_lists_every_divisor() -> None:
    placements = equal_placements(12)

    assert [placement.per_node for placement in placements] == [12, 6, 4, 3, 2, 1]


def test_equal_placements_of_no_processes_is_empty() -> None:
    assert equal_placements(0) == []


@pytest.mark.parametrize(
    ("total", "per_node", "expected"),
    [
        (128, 64, ""),
        (48, 48, ""),
        (128, 0, "Processes per node must be a positive whole number."),
        (32, 64, "64 processes per node is more than the 32 cores the job uses."),
        (128, 48, "48 processes per node does not divide 128 cores into whole nodes."),
        (192, 96, "No node in the cluster profile runs more than 64 processes."),
        (
            1920,
            40,
            "48 nodes × 40 per node needs more nodes than the 28 the cluster profile lists "
            "that run 40 processes.",
        ),
        (
            128,
            2,
            "64 nodes × 2 per node needs more nodes than the 47 the cluster profile lists "
            "that run 2 processes.",
        ),
    ],
)
def test_placement_issue_explains_each_refusal(total: int, per_node: int, expected: str) -> None:
    assert placement_issue(total, per_node, _REDWOOD_NODES) == expected


def test_placement_issue_without_node_groups_checks_only_the_arithmetic() -> None:
    assert placement_issue(4096, 512) == ""
    assert placement_issue(100, 30) != ""


# Node memory. Redwood's nodes as observed: 1 × 32 / 155 GB, 18 × 32 / 190 GB,
# 28 × 64 / 510 GB.
_REDWOOD_WITH_MEMORY = (
    ClusterNodeGroup(count=1, processes=32, memory_gb=155.0),
    ClusterNodeGroup(count=18, processes=32, memory_gb=190.0),
    ClusterNodeGroup(count=28, processes=64, memory_gb=510.0),
)
_REDWOOD_DESCRIPTION = (
    "1 node of 32 processes with 155 GB, 18 nodes of 32 processes with 190 GB "
    "and 28 nodes of 64 processes with 510 GB"
)


@pytest.mark.parametrize(
    ("group", "memory", "held"),
    [
        (ClusterNodeGroup(count=1, processes=32, memory_gb=190.0), 7.5, 25),
        (ClusterNodeGroup(count=1, processes=32, memory_gb=155.0), 7.5, 20),
        (ClusterNodeGroup(count=1, processes=64, memory_gb=510.0), 7.5, 64),
        # Exactly enough is enough: 32 × 7.5 is 240, not 239.999….
        (ClusterNodeGroup(count=1, processes=64, memory_gb=240.0), 7.5, 32),
        (ClusterNodeGroup(count=1, processes=64, memory_gb=0.3), 0.1, 3),
        (ClusterNodeGroup(count=1, processes=32), 7.5, 32),
        (ClusterNodeGroup(count=1, processes=32, memory_gb=190.0), None, 32),
    ],
)
def test_processes_a_node_holds_is_limited_by_memory_without_rounding_up(
    group: ClusterNodeGroup, memory: float | None, held: int
) -> None:
    assert processes_a_node_holds(group, memory) == held


def test_explicit_placement_of_32_at_7_5_gb_fits_only_the_64_process_nodes() -> None:
    # 32 × 7.5 GB = 240 GB: more than the 190 and 155 GB nodes have.
    assert memory_issue(32 * 28, 32, 7.5, _REDWOOD_WITH_MEMORY) == ""
    assert memory_issue(32 * 29, 32, 7.5, _REDWOOD_WITH_MEMORY) == (
        "32 processes at 7.5 GB each need 240 GB on a node. The job needs 29 such nodes; "
        f"the cluster profile lists 28 ({_REDWOOD_DESCRIPTION})."
    )


def test_explicit_placement_of_25_fits_the_190_gb_nodes_and_26_does_not() -> None:
    # 25 × 7.5 = 187.5 GB fits the 18 nodes of 190 GB and the 28 large ones.
    assert memory_issue(25 * 46, 25, 7.5, _REDWOOD_WITH_MEMORY) == ""
    assert memory_issue(25 * 47, 25, 7.5, _REDWOOD_WITH_MEMORY) != ""
    # 26 × 7.5 = 195 GB fits only the 28 large nodes.
    assert memory_issue(26 * 28, 26, 7.5, _REDWOOD_WITH_MEMORY) == ""
    assert "The job needs 29 such nodes; the cluster profile lists 28" in memory_issue(
        26 * 29, 26, 7.5, _REDWOOD_WITH_MEMORY
    )


def test_explicit_placement_that_fits_no_node_by_memory() -> None:
    groups = (ClusterNodeGroup(count=18, processes=32, memory_gb=190.0),)

    assert memory_issue(32, 32, 7.5, groups) == (
        "32 processes at 7.5 GB each need 240 GB on a node, and no node in the cluster "
        "profile runs 32 processes with that much memory (18 nodes of 32 processes with "
        "190 GB)."
    )


def test_scheduler_placed_request_whose_one_process_fits_no_node() -> None:
    groups = (ClusterNodeGroup(count=18, processes=32, memory_gb=190.0),)

    assert memory_issue(1, None, 600.0, groups) == (
        "No node in the cluster profile has 600 GB for one process "
        "(18 nodes of 32 processes with 190 GB)."
    )


def test_scheduler_placed_request_fits_the_memory_of_all_the_nodes_together() -> None:
    # At 7.5 GB: 1 × 20 + 18 × 25 + 28 × 64 = 2262 processes.
    assert memory_issue(2262, None, 7.5, _REDWOOD_WITH_MEMORY) == ""
    assert memory_issue(2263, None, 7.5, _REDWOOD_WITH_MEMORY) == (
        "At 7.5 GB per process the nodes in the cluster profile hold 2262 processes, "
        f"fewer than the job's 2263 ({_REDWOOD_DESCRIPTION})."
    )


def test_a_group_without_memory_limits_nothing_by_memory() -> None:
    groups = (
        ClusterNodeGroup(count=2, processes=32),
        ClusterNodeGroup(count=1, processes=64, memory_gb=100.0),
    )

    # The 32-process nodes hold 32 each whatever the request.
    assert memory_issue(64, 32, 500.0, groups) == ""
    assert memory_issue(64, None, 500.0, groups) == ""
    assert memory_issue(65, None, 500.0, groups) != ""
    assert max_memory_per_process_gb(64, None, groups) is None


def test_no_memory_request_or_no_node_groups_checks_no_memory() -> None:
    # An unticked SLURM request leaves memory to the scheduler's default.
    assert memory_issue(64 * 28, 64, None, _REDWOOD_WITH_MEMORY) == ""
    assert memory_issue(4096, None, 100.0, ()) == ""
    assert memory_issue(4096, 64, 100.0, ()) == ""


def test_memory_issue_leaves_placement_and_capacity_problems_to_their_own_checks() -> None:
    # 96 per node fits no node at all: placement_issue reports it.
    assert placement_issue(192, 96, _REDWOOD_WITH_MEMORY) != ""
    assert memory_issue(192, 96, 7.5, _REDWOOD_WITH_MEMORY) == ""
    # More cores than every node runs: capacity_issue reports it.
    assert capacity_issue(5000, _REDWOOD_WITH_MEMORY) != ""
    assert memory_issue(5000, None, 7.5, _REDWOOD_WITH_MEMORY) == ""


def test_capacity_issue_counts_every_core_of_every_node() -> None:
    assert capacity_issue(2400, _REDWOOD_WITH_MEMORY) == ""
    assert capacity_issue(2401, _REDWOOD_WITH_MEMORY) == (
        "2401 cores are more than the 2400 that the nodes in the cluster profile run "
        f"({_REDWOOD_DESCRIPTION})."
    )
    assert capacity_issue(10_000) == ""


@pytest.mark.parametrize(
    ("total", "per_node", "expected"),
    [
        # 510 / 32 = 15.9375, rounded down to the request's 0.01 GB.
        (32, 32, 15.93),
        (64 * 28, 64, 7.96),
        # 29 nodes of 32: the 28 large ones and one of 190 GB.
        (32 * 29, 32, 5.93),
        (32 * 48, 32, None),
        # The scheduler may put two processes on each large node.
        (32, None, 255.0),
        # 190 / 25: the 190 GB nodes still hold 25 each, as at 7.5 GB.
        (2262, None, 7.6),
        (2401, None, None),
    ],
)
def test_max_memory_per_process(total: int, per_node: int | None, expected: float | None) -> None:
    assert max_memory_per_process_gb(total, per_node, _REDWOOD_WITH_MEMORY) == expected


def test_max_memory_per_process_always_passes_the_memory_check() -> None:
    for total, per_node in ((32, 32), (32 * 29, 32), (25 * 46, 25), (2262, None), (1000, None)):
        limit = max_memory_per_process_gb(total, per_node, _REDWOOD_WITH_MEMORY)
        assert limit is not None
        assert memory_issue(total, per_node, limit, _REDWOOD_WITH_MEMORY) == ""
        assert memory_issue(total, per_node, limit + 0.01, _REDWOOD_WITH_MEMORY) != ""


def test_describe_node_groups_names_counts_and_memory() -> None:
    assert describe_node_groups(_REDWOOD_WITH_MEMORY) == _REDWOOD_DESCRIPTION
    assert describe_node_groups((ClusterNodeGroup(count=3, processes=8),)) == (
        "3 nodes of 8 processes"
    )


def test_node_group_issues_name_each_bad_cell_by_row() -> None:
    groups = (
        ClusterNodeGroup(count=2, processes=32, memory_gb=190.0),
        ClusterNodeGroup(count=0, processes=32),
        ClusterNodeGroup(count=1, processes=-4, memory_gb=0.0),
    )

    assert node_group_issues(groups) == [
        "The node group in row 2: the number of nodes must be a positive whole number.",
        "The node group in row 3: processes per node must be a positive whole number.",
        "The node group in row 3: memory per node must be a positive number of GB.",
    ]
    assert node_group_issues(groups[:1]) == []


def test_node_group_issues_refuse_memory_that_is_not_finite() -> None:
    groups = (ClusterNodeGroup(count=1, processes=32, memory_gb=float("inf")),)

    assert node_group_issues(groups) == [
        "The node group in row 1: memory per node must be a positive number of GB."
    ]


def test_max_memory_search_is_bounded_by_the_job() -> None:
    # A typo of ten million processes per node must not make the hint hang.
    groups = (ClusterNodeGroup(count=2, processes=10_000_000, memory_gb=100.0),)

    assert max_memory_per_process_gb(1, None, groups) == 100.0
    assert max_memory_per_process_gb(4, None, groups) == 50.0
