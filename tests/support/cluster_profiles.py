"""Cluster profiles for tests: job script templates, and saved built-in profiles."""

from __future__ import annotations

from dataclasses import replace

from mufinder.cluster_setup import load_cluster_configs, save_cluster_configs
from mufinder.domain.cluster import ClusterConfig, ClusterQueue


class MemorySettings:
    """A ``QSettings`` stand-in that keeps the values in a dictionary."""

    def __init__(self) -> None:
        self._values: dict[str, object] = {}

    def value(self, key: str, default=None, value_type=None):  # noqa: ANN001
        value = self._values.get(key, default)
        if value_type is str:
            return str(value)
        return value

    def setValue(self, key: str, value) -> None:  # noqa: N802, ANN001
        self._values[key] = value


def builtin_preset(name: str) -> ClusterConfig:
    """The current built-in profile called ``name``, as an empty settings store loads it."""

    return next(config for config in load_cluster_configs(MemorySettings()) if config.name == name)


def old_scarf_settings() -> MemorySettings:
    """Saved SCARF and Redwood profiles; SCARF still has its old cores and no nodes."""

    settings = MemorySettings()
    defaults = {config.name: config for config in load_cluster_configs(MemorySettings())}
    save_cluster_configs(
        settings,
        [
            replace(
                defaults["SCARF"],
                cores_per_node=24,
                node_groups=(),
                username="alice",
                default_working_directory="/work4/isis/alice",
                default_walltime="2-00:00:00",
            ),
            defaults["Redwood"],
        ],
    )
    return settings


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
