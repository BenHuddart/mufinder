"""A cluster profile for tests of job script templates and their preview."""

from __future__ import annotations

from mufinder.domain.cluster import ClusterConfig, ClusterQueue


def template_profile(**fields) -> ClusterConfig:  # noqa: ANN003
    """A SLURM profile with resource defaults and two queues; ``fields`` override."""

    base = dict(
        name="Cluster",
        hostname="login.example.org",
        username="alice",
        default_working_directory="/work/{username}",
        cores_per_node=32,
        default_walltime="12:00:00",
        castep_executable="castep.mpi",
        default_mem_per_cpu_gb=4.0,
        default_queue_name="compute",
        queues=(
            ClusterQueue(name="compute"),
            ClusterQueue(
                name="big", cores_per_node=128, default_walltime="48:00:00", castep_executable="c2"
            ),
        ),
    )
    base.update(fields)
    return ClusterConfig(**base)
