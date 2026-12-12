"""Checks on the queues and walltimes a cluster submission asks for.

A cluster profile lists named queues (``ClusterQueue``), and a submission picks
one. The setup dialog and the submission dialog both validate queue names and
walltimes the same way, through the helpers here. The equal process placement
an addqueue submission may request, and whether a request's processes and
memory fit the profile's node groups at all, are checked here too.

Layering: this lives in ``mufinder.services`` and imports only ``domain``; it
holds no widgets.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
import math
import re

from mufinder.domain.cluster import ClusterNodeGroup, ClusterQueue
from mufinder.domain.text import plural

#: A queue (SLURM partition or addqueue queue) name. SLURM accepts a
#: comma-separated list of partitions, so commas are allowed; anything that
#: would need shell quoting in a ``#SBATCH`` line or an addqueue argument is not.
_QUEUE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+(?:,[A-Za-z0-9._-]+)*$")

#: SLURM time formats: ``M``, ``M:S``, ``H:M:S``, ``D-H``, ``D-H:M`` and
#: ``D-H:M:S``.
_WALLTIME_RE = re.compile(r"^(?:(?P<days>\d+)-)?(?P<fields>\d+(?::\d+){0,2})$")


def is_valid_queue_name(name: str) -> bool:
    """Return whether ``name`` can be written into a job script unquoted."""

    return bool(_QUEUE_NAME_RE.match(name.strip()))


def parse_walltime_seconds(walltime: str) -> int | None:
    """Return a SLURM-style walltime in seconds, or ``None`` if it is not one.

    Without a day part, one field is minutes, two are minutes and seconds and
    three are hours, minutes and seconds. With a day part (``D-...``), the
    fields are hours, hours and minutes, or hours, minutes and seconds.
    """

    match = _WALLTIME_RE.match(walltime.strip())
    if match is None:
        return None
    fields = [int(part) for part in match.group("fields").split(":")]
    days = match.group("days")
    if days is not None:
        hours, minutes, seconds = (fields + [0, 0])[:3]
        return ((int(days) * 24 + hours) * 60 + minutes) * 60 + seconds
    if len(fields) == 1:
        return fields[0] * 60
    if len(fields) == 2:
        return fields[0] * 60 + fields[1]
    hours, minutes, seconds = fields
    return (hours * 60 + minutes) * 60 + seconds


def walltime_issue(walltime: str, *, max_walltime: str = "", queue_name: str = "") -> str:
    """Return why ``walltime`` cannot be submitted, or ``""`` when it can.

    An empty walltime is not checked here; whether one is required depends on
    the scheduler. A walltime beyond the queue's ``max_walltime`` is refused,
    because the scheduler would reject the job or hold it forever.
    """

    text = walltime.strip()
    if not text:
        return ""
    seconds = parse_walltime_seconds(text)
    if seconds is None:
        return f"'{text}' is not a walltime. Use HH:MM:SS, or D-HH:MM:SS for days."
    limit_text = max_walltime.strip()
    limit = parse_walltime_seconds(limit_text) if limit_text else None
    if limit is not None and seconds > limit:
        queue = f"queue '{queue_name.strip()}'" if queue_name.strip() else "this queue"
        return f"The walltime {text} is longer than the {limit_text} maximum for {queue}."
    return ""


def queue_issues(queues: Sequence[ClusterQueue], *, profile_walltime: str = "") -> list[str]:
    """Return every reason the listed queues cannot be saved, in table order.

    A queue needs a name that :func:`is_valid_queue_name` accepts and that no
    other queue uses, readable walltimes, and positive cores per node and
    memory where it sets them. Its default walltime, or ``profile_walltime``
    when it sets none, must not exceed its maximum, because every submission
    on the queue would start above the limit.
    """

    issues: list[str] = []
    seen: set[str] = set()
    for position, queue in enumerate(queues, start=1):
        name = queue.name.strip()
        label = f"Queue '{name}'" if name else f"The queue in row {position}"
        if not name:
            issues.append(f"{label} has no name.")
        else:
            if not is_valid_queue_name(name):
                issues.append(
                    f"'{name}' is not a queue name. Use letters, digits, '.', '_' and '-', "
                    "with commas between several partitions."
                )
            if name in seen:
                issues.append(f"The queue '{name}' is listed twice.")
            seen.add(name)

        walltime = queue.default_walltime.strip()
        max_walltime = queue.max_walltime.strip()
        format_problems = [
            problem for problem in map(walltime_issue, (walltime, max_walltime)) if problem
        ]
        issues.extend(f"{label}: {problem}" for problem in format_problems)
        effective_walltime = walltime or profile_walltime.strip()
        if max_walltime and not format_problems and not walltime_issue(effective_walltime):
            limit_problem = walltime_issue(
                effective_walltime, max_walltime=max_walltime, queue_name=name
            )
            if limit_problem and not walltime:
                limit_problem = (
                    f"{limit_problem} The queue uses the cluster's default walltime; "
                    "give it a default walltime of its own."
                )
            if limit_problem:
                issues.append(f"{label}: {limit_problem}")

        if queue.cores_per_node is not None and queue.cores_per_node <= 0:
            issues.append(f"{label}: cores per node must be a positive whole number.")
        if any(
            memory is not None and memory <= 0
            for memory in (queue.default_memory_gb, queue.default_mem_per_cpu_gb)
        ):
            issues.append(f"{label}: memory must be a positive number of GB.")
    return issues


@dataclass(frozen=True, slots=True)
class ProcessPlacement:
    """An equal split of a job's MPI processes: ``nodes`` × ``per_node``."""

    nodes: int
    per_node: int

    @classmethod
    def split(cls, total: int, per_node: int) -> ProcessPlacement:
        """Return ``total`` processes split ``per_node`` to a node.

        Raises ``ValueError`` with :func:`placement_issue`'s reason when
        ``per_node`` does not divide ``total`` into whole nodes.
        """

        issue = placement_issue(total, per_node)
        if issue:
            raise ValueError(f"Cannot place {total} processes equally: {issue}")
        return cls(nodes=total // per_node, per_node=per_node)

    def addqueue_argument(self) -> str:
        """Return addqueue's ``-n`` value for this split, e.g. ``"2x64"``."""

        return f"{self.nodes}x{self.per_node}"


def _nodes_holding(per_node: int, node_groups: Sequence[ClusterNodeGroup]) -> int:
    """Return how many nodes can each run ``per_node`` processes."""

    return sum(group.count for group in node_groups if group.processes >= per_node)


def placement_issue(total: int, per_node: int, node_groups: Sequence[ClusterNodeGroup] = ()) -> str:
    """Return why ``total`` processes cannot run ``per_node`` to a node, or ``""``.

    ``per_node`` must be positive, no greater than ``total`` and divide it
    exactly. With ``node_groups`` (the profile's hardware), some node must run
    ``per_node`` processes and enough such nodes must exist for the split.
    Without node groups no hardware limit is checked. Nothing is rounded.
    """

    if total < 1:
        return "The job needs at least one processor core."
    if per_node < 1:
        return "Processes per node must be a positive whole number."
    if per_node > total:
        return f"{per_node} processes per node is more than the {total} cores the job uses."
    if total % per_node:
        return f"{per_node} processes per node does not divide {total} cores into whole nodes."
    if not node_groups:
        return ""
    largest = max(group.processes for group in node_groups)
    if per_node > largest:
        return f"No node in the cluster profile runs more than {largest} processes."
    nodes = total // per_node
    available = _nodes_holding(per_node, node_groups)
    if nodes > available:
        return (
            f"{nodes} nodes × {per_node} per node needs more nodes than the {available} "
            f"the cluster profile lists that run {per_node} processes."
        )
    return ""


def equal_placements(
    total: int, node_groups: Sequence[ClusterNodeGroup] = ()
) -> list[ProcessPlacement]:
    """Return every valid equal split of ``total``, most processes per node first."""

    if total < 1:
        return []
    return [
        ProcessPlacement(nodes=total // per_node, per_node=per_node)
        for per_node in range(total, 0, -1)
        if not placement_issue(total, per_node, node_groups)
    ]


def node_group_issues(node_groups: Sequence[ClusterNodeGroup]) -> list[str]:
    """Return every reason the listed node groups cannot be saved, in table order.

    A group needs a positive whole number of nodes and of processes per node,
    and a positive memory per node where it gives one.
    """

    issues: list[str] = []
    for position, group in enumerate(node_groups, start=1):
        label = f"The node group in row {position}"
        if not _is_positive_whole(group.count):
            issues.append(f"{label}: the number of nodes must be a positive whole number.")
        if not _is_positive_whole(group.processes):
            issues.append(f"{label}: processes per node must be a positive whole number.")
        if group.memory_gb is not None and not (
            math.isfinite(group.memory_gb) and group.memory_gb > 0
        ):
            issues.append(f"{label}: memory per node must be a positive number of GB.")
    return issues


def _is_positive_whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _exact(value: float) -> Fraction:
    """``value`` as the decimal it is written as, so ``7.5 × 32`` is exactly ``240``."""

    return Fraction(repr(float(value)))


def _gb(value: Fraction | float) -> str:
    return f"{float(value):g} GB"


def processes_a_node_holds(group: ClusterNodeGroup, memory_per_process_gb: float | None) -> int:
    """Return how many processes asking ``memory_per_process_gb`` each one node of ``group`` holds.

    That is the group's processes per node, or fewer when its memory runs out
    first. A group without a memory figure, or a request without one, is
    limited by processes alone. Nothing is rounded up.
    """

    if memory_per_process_gb is None or group.memory_gb is None:
        return group.processes
    by_memory = math.floor(_exact(group.memory_gb) / _exact(memory_per_process_gb))
    return min(group.processes, by_memory)


def describe_node_groups(node_groups: Sequence[ClusterNodeGroup]) -> str:
    """Name a profile's node groups, as in ``28 nodes of 64 processes with 510 GB``."""

    parts = []
    for group in node_groups:
        text = f"{plural(group.count, 'node')} of {group.processes} processes"
        if group.memory_gb is not None:
            text += f" with {_gb(group.memory_gb)}"
        parts.append(text)
    if len(parts) <= 1:
        return "".join(parts)
    return f"{', '.join(parts[:-1])} and {parts[-1]}"


def capacity_issue(total: int, node_groups: Sequence[ClusterNodeGroup] = ()) -> str:
    """Return why ``total`` processes cannot run on the profile's nodes at all, or ``""``.

    It counts every process every node runs, so it holds wherever the
    scheduler places them. Without node groups nothing is checked.
    """

    if not node_groups or total < 1:
        return ""
    capacity = sum(group.count * group.processes for group in node_groups)
    if total <= capacity:
        return ""
    return (
        f"{plural(total, 'core is', 'cores are')} more than the {capacity} that the nodes "
        f"in the cluster profile run ({describe_node_groups(node_groups)})."
    )


def memory_issue(
    total: int,
    per_node: int | None,
    memory_per_process_gb: float | None,
    node_groups: Sequence[ClusterNodeGroup] = (),
) -> str:
    """Return why the request's memory fits no node of the profile, or ``""`` when it may.

    ``per_node`` is an explicit equal placement, or ``None`` when the scheduler
    places the processes. With a placement, enough nodes must each hold
    ``per_node`` processes at ``memory_per_process_gb`` each; without one, all
    the nodes together must hold ``total`` such processes. No request
    (``memory_per_process_gb`` is ``None``), no node groups, or a request that
    already fails :func:`placement_issue` or :func:`capacity_issue` gives
    ``""``, so each problem is reported once. Nothing is rounded in the
    request's favour: a refusal means the request cannot run.
    """

    if memory_per_process_gb is None or not node_groups or total < 1:
        return ""
    memory = memory_per_process_gb
    groups = describe_node_groups(node_groups)
    if per_node is not None:
        if placement_issue(total, per_node, node_groups):
            return ""
        nodes = total // per_node
        available = sum(
            group.count
            for group in node_groups
            if processes_a_node_holds(group, memory) >= per_node
        )
        if nodes <= available:
            return ""
        need = _gb(_exact(memory) * per_node)
        if not available:
            return (
                f"{per_node} processes at {_gb(memory)} each need {need} on a node, and no "
                f"node in the cluster profile runs {per_node} processes with that much "
                f"memory ({groups})."
            )
        return (
            f"{per_node} processes at {_gb(memory)} each need {need} on a node. The job "
            f"needs {plural(nodes, 'such node')}; the cluster profile lists {available} "
            f"({groups})."
        )
    if capacity_issue(total, node_groups):
        return ""
    held = sum(group.count * processes_a_node_holds(group, memory) for group in node_groups)
    if total <= held:
        return ""
    if not held:
        return f"No node in the cluster profile has {_gb(memory)} for one process ({groups})."
    return (
        f"At {_gb(memory)} per process the nodes in the cluster profile hold {held} "
        f"processes, fewer than the job's {total} ({groups})."
    )


def max_memory_per_process_gb(
    total: int,
    per_node: int | None,
    node_groups: Sequence[ClusterNodeGroup] = (),
) -> float | None:
    """Return the most memory per process the layout fits, rounded down to 0.01 GB.

    ``per_node`` is an explicit equal placement, or ``None`` when the scheduler
    places the processes. ``None`` is returned when the profile gives no node
    memory (no groups, or a group without a figure) or when the layout fits
    no nodes whatever the memory. Rounding down keeps the figure one that
    :func:`memory_issue` accepts.
    """

    if total < 1 or not node_groups or any(group.memory_gb is None for group in node_groups):
        return None
    if per_node is not None:
        if placement_issue(total, per_node, node_groups):
            return None
        nodes = total // per_node
        best: Fraction | None = None
        counted = 0
        # The nodes with the most memory first, until there are enough of them.
        for group in sorted(
            (group for group in node_groups if group.processes >= per_node),
            key=lambda group: _exact(group.memory_gb),
            reverse=True,
        ):
            counted += group.count
            if counted >= nodes:
                best = _exact(group.memory_gb) / per_node
                break
    else:
        if capacity_issue(total, node_groups):
            return None
        # Every memory per process at which some node's capacity steps down.
        # No node takes more of the job's processes than the job has.
        candidates = sorted(
            {
                _exact(group.memory_gb) / held
                for group in node_groups
                for held in range(1, min(group.processes, total) + 1)
            },
            reverse=True,
        )
        best = next(
            (
                candidate
                for candidate in candidates
                if sum(
                    group.count
                    * min(group.processes, math.floor(_exact(group.memory_gb) / candidate))
                    for group in node_groups
                )
                >= total
            ),
            None,
        )
    if best is None:
        return None
    return math.floor(best * 100) / 100
