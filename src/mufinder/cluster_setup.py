"""Helpers for persisted remote cluster configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from typing import Iterable

from PySide6.QtCore import QSettings

# ``ClusterConfig`` lives in ``mufinder.domain.cluster``; this module re-exports
# it as a public import alias (see docs/compatibility_policy.rst).
from mufinder.domain.cluster import (
    DEFAULT_CASTEP_EXECUTABLE as _DEFAULT_CASTEP_EXECUTABLE,
    DEFAULT_KEYWORD_EXECUTION_MODE as _DEFAULT_KEYWORD_EXECUTION_MODE,
    PLACEHOLDER_JUMP_USERNAME,
    PLACEHOLDER_USERNAME,
    USERNAME_TOKEN,
    ClusterConfig,
    ClusterNodeGroup,
    ClusterQueue,
)
from mufinder.domain.text import plural
from mufinder.services.script_template import is_builtin_template, template_display_name

__all__ = [
    "CLUSTER_PROPERTY_FIELDS",
    "USER_SETTING_FIELDS",
    "BuiltinProfileDifference",
    "ClusterConfig",
    "ClusterQueue",
    "builtin_cluster",
    "builtin_profile_differences",
    "content_lost_by_update",
    "moved_memory_request",
    "queue_system_change",
    "with_builtin_cluster_properties",
    "load_cluster_config",
    "load_cluster_configs",
    "save_cluster_configs",
]


_CLUSTER_NAMES_KEY = "clusters/names"
_SCARF_TEMPLATE_TOKEN = "builtin:scarf-slurm"
_REDWOOD_PARTITION = "redwood"
_REDWOOD_ADDQUEUE = "/usr/local/shared/bin/addqueue"
_REDWOOD_SQUEUE = "/usr/local/shared/slurm/bin//squeue"
_REDWOOD_SACCT = "/usr/local/shared/slurm/bin/sacct"
_REDWOOD_SCANCEL = "/usr/local/shared/slurm/bin//scancel"
_REDWOOD_PRESET_NAME = "Redwood"
_REDWOOD_HOSTNAME = "glamdring.physics.ox.ac.uk"
_REDWOOD_JUMP_HOSTNAME = "bastion.physics.ox.ac.uk"
#: Redwood's compute nodes and their memory, as the scheduler listed them on
#: 2026-12-12.
_REDWOOD_NODE_GROUPS = (
    ClusterNodeGroup(count=1, processes=32, memory_gb=155.0),
    ClusterNodeGroup(count=18, processes=32, memory_gb=190.0),
    ClusterNodeGroup(count=28, processes=64, memory_gb=510.0),
)
#: The compute nodes of SCARF's default ``scarf`` partition and their memory,
#: as the scheduler listed them on 2026-12-12.
_SCARF_NODE_GROUPS = (
    ClusterNodeGroup(count=388, processes=64, memory_gb=257.0),
    ClusterNodeGroup(count=66, processes=384, memory_gb=1536.0),
)
_SCARF_KEYWORD_SHELL_INIT = "module load CASTEP"


def _default_clusters() -> list[ClusterConfig]:
    return [
        ClusterConfig(
            name="SCARF",
            hostname="ui1.scarf.rl.ac.uk",
            port=22,
            username="",
            auth_method="key",
            key_path="",
            default_working_directory=f"/work4/isis/{USERNAME_TOKEN}",
            queue_system="SLURM",
            cores_per_node=64,
            default_walltime="12:00:00",
            template_script_path=_SCARF_TEMPLATE_TOKEN,
            castep_executable=_DEFAULT_CASTEP_EXECUTABLE,
            default_queue_name="",
            default_memory_gb=None,
            submit_command_path="",
            queue_check_command_path="",
            cancel_command_path="",
            keyword_execution_mode="scheduler",
            keyword_shell_init=_SCARF_KEYWORD_SHELL_INIT,
            node_groups=_SCARF_NODE_GROUPS,
        ),
        ClusterConfig(
            name=_REDWOOD_PRESET_NAME,
            hostname=_REDWOOD_HOSTNAME,
            port=22,
            username="",
            auth_method="password",
            key_path="",
            jump_host_enabled=True,
            jump_hostname=_REDWOOD_JUMP_HOSTNAME,
            jump_port=22,
            jump_username="",
            jump_auth_method="password",
            jump_key_path="",
            use_macos_keychain_passwords=False,
            default_working_directory=f"/mnt/redwoodfs/{USERNAME_TOKEN}",
            queue_system="ADDQUEUE",
            cores_per_node=32,
            default_walltime="",
            template_script_path="",
            castep_executable="/mnt/redwoodfs/muon/castep.mpi",
            default_queue_name=_REDWOOD_PARTITION,
            default_memory_gb=7.5,
            submit_command_path=_REDWOOD_ADDQUEUE,
            queue_check_command_path=_REDWOOD_SQUEUE,
            cancel_command_path=_REDWOOD_SCANCEL,
            accounting_command_path=_REDWOOD_SACCT,
            keyword_execution_mode="direct",
            keyword_shell_init="",
            node_groups=_REDWOOD_NODE_GROUPS,
        ),
    ]


def _builtin_cluster_by_name(name: str) -> ClusterConfig | None:
    target = name.strip().casefold()
    if not target:
        return None
    for config in _default_clusters():
        if config.name.casefold() == target:
            return config
    return None


def _ensure_redwood_preset(configs: list[ClusterConfig]) -> list[ClusterConfig]:
    if any(config.name.strip().casefold() == _REDWOOD_PRESET_NAME.casefold() for config in configs):
        return configs
    redwood = _builtin_cluster_by_name(_REDWOOD_PRESET_NAME)
    if redwood is None:
        return configs
    return [*configs, redwood]


def _working_directory_without_placeholder(directory: str) -> str:
    """Turn the shipped ``username`` path component back into ``{username}``."""

    return "/".join(
        USERNAME_TOKEN if part == PLACEHOLDER_USERNAME else part for part in directory.split("/")
    )


def _cluster_prefix(name: str) -> str:
    return f"clusters/{name}"


def _normalise_mem_per_cpu_gb(value, *, queue_system: str) -> float | None:  # noqa: ANN001
    """Coerce a stored per-CPU memory request to a positive float or ``None``.

    Unlike ``default_memory_gb`` (which addqueue always needs a value for), a
    per-CPU request is optional: ``None`` means "emit no ``#SBATCH`` memory
    directive" and is the default for every cluster. It is a SLURM batch-script
    directive, so it is dropped for any other queue system.
    """

    if queue_system.strip().lower() != "slurm":
        return None
    if value in {None, ""}:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _template_text(value) -> str:  # noqa: ANN001
    """Return stored template text with ``\n`` line ends, or ``""`` when blank.

    The text is otherwise kept as written: its spacing is the script's.
    """

    text = str(value or "").replace("\r\n", "\n").replace("\r", "\n")
    return text if text.strip() else ""


def _positive_float(value) -> float | None:  # noqa: ANN001
    """``value`` as a finite positive number, or ``None`` for anything else."""

    if value is None or isinstance(value, (bool, list, dict)) or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) and parsed > 0 else None


def _normalise_queue(queue: ClusterQueue, *, queue_system: str) -> ClusterQueue | None:
    """Return ``queue`` with blank overrides cleared, or ``None`` if it has no name.

    A per-CPU memory override is a SLURM directive and a per-core memory
    override an addqueue argument, so each is dropped for the other scheduler,
    as is a template file override for addqueue, which submits without a
    script. A queue's template text is kept on addqueue too, unused.
    """

    name = queue.name.strip()
    if not name:
        return None
    is_slurm = queue_system.strip().lower() == "slurm"
    is_addqueue = queue_system.strip().lower() == "addqueue"
    try:
        cores = int(queue.cores_per_node) if queue.cores_per_node is not None else None
    except (TypeError, ValueError):
        cores = None
    return ClusterQueue(
        name=name,
        default_walltime=str(queue.default_walltime or "").strip(),
        max_walltime=str(queue.max_walltime or "").strip(),
        cores_per_node=cores if cores is not None and cores > 0 else None,
        default_memory_gb=_positive_float(queue.default_memory_gb) if is_addqueue else None,
        default_mem_per_cpu_gb=_positive_float(queue.default_mem_per_cpu_gb) if is_slurm else None,
        castep_executable=str(queue.castep_executable or "").strip(),
        template_script_path=str(queue.template_script_path or "").strip() if is_slurm else "",
        # Kept, unused, on an addqueue profile: the setup dialog cannot
        # re-enter it after a switch back to SLURM.
        template_script_text=_template_text(queue.template_script_text),
    )


def _normalise_queues(
    queues: Iterable[ClusterQueue], *, queue_system: str
) -> tuple[ClusterQueue, ...]:
    cleaned: list[ClusterQueue] = []
    seen: set[str] = set()
    for queue in queues:
        normalised = _normalise_queue(queue, queue_system=queue_system)
        if normalised is None or normalised.name in seen:
            continue
        seen.add(normalised.name)
        cleaned.append(normalised)
    return tuple(cleaned)


def _resolve_default_queue_name(default_queue_name: str, queues: tuple[ClusterQueue, ...]) -> str:
    """Keep the default queue among the listed queues when there are any."""

    name = default_queue_name.strip()
    if not queues or any(queue.name == name for queue in queues):
        return name
    return queues[0].name


def _queues_from_settings(raw: object, *, queue_system: str) -> tuple[ClusterQueue, ...]:
    """Decode the persisted ``queues`` JSON list; anything unreadable is no queues."""

    if raw in {None, ""}:
        return ()
    try:
        entries = json.loads(str(raw))
    except (TypeError, ValueError):
        return ()
    if not isinstance(entries, list):
        return ()
    queues: list[ClusterQueue] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        cores_raw = entry.get("cores_per_node")
        try:
            cores = int(cores_raw) if cores_raw not in {None, ""} else None
        except (TypeError, ValueError):
            cores = None
        queues.append(
            ClusterQueue(
                name=str(entry.get("name", "") or ""),
                default_walltime=str(entry.get("default_walltime", "") or ""),
                max_walltime=str(entry.get("max_walltime", "") or ""),
                cores_per_node=cores,
                default_memory_gb=_positive_float(entry.get("default_memory_gb")),
                default_mem_per_cpu_gb=_positive_float(entry.get("default_mem_per_cpu_gb")),
                castep_executable=str(entry.get("castep_executable", "") or ""),
                template_script_path=str(entry.get("template_script_path", "") or ""),
                template_script_text=str(entry.get("template_script_text", "") or ""),
            )
        )
    return _normalise_queues(queues, queue_system=queue_system)


def _queues_to_settings(queues: tuple[ClusterQueue, ...]) -> str:
    """Encode queues as a JSON list, leaving out overrides that are not set."""

    entries: list[dict[str, object]] = []
    for queue in queues:
        entry: dict[str, object] = {"name": queue.name}
        if queue.default_walltime:
            entry["default_walltime"] = queue.default_walltime
        if queue.max_walltime:
            entry["max_walltime"] = queue.max_walltime
        if queue.cores_per_node is not None:
            entry["cores_per_node"] = int(queue.cores_per_node)
        if queue.default_memory_gb is not None:
            entry["default_memory_gb"] = float(queue.default_memory_gb)
        if queue.default_mem_per_cpu_gb is not None:
            entry["default_mem_per_cpu_gb"] = float(queue.default_mem_per_cpu_gb)
        if queue.castep_executable:
            entry["castep_executable"] = queue.castep_executable
        if queue.template_script_path:
            entry["template_script_path"] = queue.template_script_path
        if queue.template_script_text:
            entry["template_script_text"] = queue.template_script_text
        entries.append(entry)
    return json.dumps(entries) if entries else ""


def _normalise_node_groups(groups: Iterable[ClusterNodeGroup]) -> tuple[ClusterNodeGroup, ...]:
    """Drop groups without a positive node count and process count.

    A memory per node that is not a positive number reads as unknown.
    """

    cleaned: list[ClusterNodeGroup] = []
    for group in groups:
        try:
            count = int(group.count)
            processes = int(group.processes)
        except (TypeError, ValueError):
            continue
        if count > 0 and processes > 0:
            cleaned.append(
                ClusterNodeGroup(
                    count=count, processes=processes, memory_gb=_positive_float(group.memory_gb)
                )
            )
    return tuple(cleaned)


def _node_groups_from_settings(
    raw: object, *, default: tuple[ClusterNodeGroup, ...]
) -> tuple[ClusterNodeGroup, ...]:
    """Decode the persisted ``node_groups`` JSON list.

    A profile saved before the key existed (``raw`` is ``None``) takes
    ``default``, its preset's groups; a saved empty list stays empty.
    """

    if raw is None:
        return default
    if raw == "":
        return ()
    try:
        entries = json.loads(str(raw))
    except (TypeError, ValueError):
        return default
    if not isinstance(entries, list):
        return default
    groups: list[ClusterNodeGroup] = []
    for entry in entries:
        if isinstance(entry, dict):
            groups.append(
                ClusterNodeGroup(
                    count=entry.get("count", 0),
                    processes=entry.get("processes", 0),
                    memory_gb=entry.get("memory_gb"),
                )
            )
    return _normalise_node_groups(groups)


def _node_groups_to_settings(groups: tuple[ClusterNodeGroup, ...]) -> str:
    """Encode node groups as a JSON list, leaving out a memory that is not known."""

    entries: list[dict[str, object]] = []
    for group in groups:
        entry: dict[str, object] = {"count": int(group.count), "processes": int(group.processes)}
        if group.memory_gb is not None:
            entry["memory_gb"] = float(group.memory_gb)
        entries.append(entry)
    return json.dumps(entries)


def _settings_value(settings: QSettings, key: str, default=None):  # noqa: ANN001
    value = settings.value(key, None)
    return default if value is None else value


def _settings_text(settings: QSettings, key: str, default: str = "") -> str:
    return str(_settings_value(settings, key, default) or "").strip()


def _settings_bool(settings: QSettings, key: str, default: bool = False) -> bool:
    value = _settings_value(settings, key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().casefold()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off", ""}:
        return False
    return default


def _normalise_auth_method(value: str, *, default: str = "key") -> str:
    method = value.strip().lower()
    if method in {"key", "password"}:
        return method
    return default if default in {"key", "password"} else "key"


def _should_inherit_builtin_jump_defaults(builtin: ClusterConfig | None, hostname: str) -> bool:
    if builtin is None or not builtin.jump_host_enabled:
        return False
    return hostname.strip().casefold() == builtin.hostname.strip().casefold()


def _normalise_cluster_names(value: object) -> list[str]:
    if isinstance(value, str):
        names = [value]
    elif isinstance(value, (list, tuple)):
        names = [str(entry) for entry in value]
    else:
        names = []

    deduped: list[str] = []
    seen: set[str] = set()
    for raw_name in names:
        name = raw_name.strip()
        if not name or name in seen:
            continue
        seen.add(name)
        deduped.append(name)
    return deduped


def _cluster_from_settings(settings: QSettings, name: str) -> ClusterConfig | None:
    prefix = _cluster_prefix(name)
    builtin = _builtin_cluster_by_name(name)
    hostname = _settings_text(settings, f"{prefix}/hostname")
    if not hostname:
        return None

    # A profile saved with the name an earlier preset shipped never had a real
    # username, so its directory held the placeholder too.
    username = _settings_text(settings, f"{prefix}/username")
    default_working_directory = str(
        settings.value(f"{prefix}/default_working_directory", "", str) or ""
    ).strip()
    if username == PLACEHOLDER_USERNAME:
        username = ""
        default_working_directory = _working_directory_without_placeholder(
            default_working_directory
        )
    auth_default = builtin.auth_method if builtin is not None else "key"
    auth_method = _normalise_auth_method(
        str(_settings_value(settings, f"{prefix}/auth_method", auth_default) or auth_default),
        default=auth_default,
    )

    try:
        port = int(_settings_value(settings, f"{prefix}/port", 22) or 22)
    except (TypeError, ValueError):
        port = 22

    jump_defaults = builtin if _should_inherit_builtin_jump_defaults(builtin, hostname) else None
    jump_host_enabled = _settings_bool(
        settings,
        f"{prefix}/jump_host_enabled",
        jump_defaults.jump_host_enabled if jump_defaults is not None else False,
    )
    try:
        jump_port = int(
            _settings_value(
                settings,
                f"{prefix}/jump_port",
                jump_defaults.jump_port if jump_defaults is not None else 22,
            )
            or 22
        )
    except (TypeError, ValueError):
        jump_port = jump_defaults.jump_port if jump_defaults is not None else 22
    jump_auth_default = jump_defaults.jump_auth_method if jump_defaults is not None else "key"
    jump_auth_method = _normalise_auth_method(
        str(
            _settings_value(
                settings,
                f"{prefix}/jump_auth_method",
                jump_auth_default,
            )
            or jump_auth_default
        ),
        default=jump_auth_default,
    )
    jump_hostname = _settings_text(
        settings,
        f"{prefix}/jump_hostname",
        jump_defaults.jump_hostname if jump_defaults is not None else "",
    )
    jump_username = _settings_text(
        settings,
        f"{prefix}/jump_username",
        jump_defaults.jump_username if jump_defaults is not None else "",
    )
    if jump_username == PLACEHOLDER_JUMP_USERNAME:
        jump_username = ""
    jump_key_path = _settings_text(
        settings,
        f"{prefix}/jump_key_path",
        jump_defaults.jump_key_path if jump_defaults is not None else "",
    )
    use_macos_keychain_passwords = _settings_bool(
        settings, f"{prefix}/use_macos_keychain_passwords", False
    )

    queue_system = str(settings.value(f"{prefix}/queue_system", "SLURM", str) or "SLURM").strip()
    if not queue_system:
        queue_system = "SLURM"

    try:
        cores_per_node = int(settings.value(f"{prefix}/cores_per_node", 1) or 1)
    except (TypeError, ValueError):
        cores_per_node = 1

    raw_walltime = settings.value(f"{prefix}/default_walltime", None, str)
    if raw_walltime is None:
        default_walltime = "" if queue_system.strip().lower() == "addqueue" else "01:00:00"
    else:
        default_walltime = str(raw_walltime).strip()
    if queue_system.strip().lower() != "addqueue" and not default_walltime:
        default_walltime = "01:00:00"

    default_memory_raw = settings.value(f"{prefix}/default_memory_gb", None)
    if default_memory_raw in {None, ""}:
        default_memory_gb: float | None = (
            7.5 if queue_system.strip().lower() == "addqueue" else None
        )
    else:
        try:
            parsed_memory = float(default_memory_raw)
        except (TypeError, ValueError):
            parsed_memory = 7.5 if queue_system.strip().lower() == "addqueue" else 0.0
        default_memory_gb = parsed_memory if parsed_memory > 0 else None
        if queue_system.strip().lower() == "addqueue" and default_memory_gb is None:
            default_memory_gb = 7.5

    default_mem_per_cpu_gb = _normalise_mem_per_cpu_gb(
        settings.value(f"{prefix}/default_mem_per_cpu_gb", None),
        queue_system=queue_system,
    )

    queues = _queues_from_settings(
        settings.value(f"{prefix}/queues", None), queue_system=queue_system
    )
    default_queue_name = str(settings.value(f"{prefix}/default_queue_name", "", str) or "").strip()
    if queue_system.strip().lower() == "addqueue" and not default_queue_name and not queues:
        default_queue_name = _REDWOOD_PARTITION
    default_queue_name = _resolve_default_queue_name(default_queue_name, queues)

    keyword_execution_mode = (
        str(
            settings.value(
                f"{prefix}/keyword_execution_mode",
                builtin.keyword_execution_mode
                if builtin is not None
                else _DEFAULT_KEYWORD_EXECUTION_MODE,
                str,
            )
            or _DEFAULT_KEYWORD_EXECUTION_MODE
        )
        .strip()
        .lower()
    )
    if keyword_execution_mode not in {"direct", "scheduler"}:
        keyword_execution_mode = (
            builtin.keyword_execution_mode
            if builtin is not None
            else _DEFAULT_KEYWORD_EXECUTION_MODE
        )
    keyword_shell_init = str(
        settings.value(
            f"{prefix}/keyword_shell_init",
            builtin.keyword_shell_init if builtin is not None else "",
            str,
        )
        or ""
    )

    return ClusterConfig(
        name=name,
        hostname=hostname,
        port=max(1, port),
        username=username,
        auth_method=auth_method,
        key_path=_settings_text(settings, f"{prefix}/key_path"),
        jump_host_enabled=jump_host_enabled,
        jump_hostname=jump_hostname,
        jump_port=max(1, jump_port),
        jump_username=jump_username,
        jump_auth_method=jump_auth_method,
        jump_key_path=jump_key_path,
        use_macos_keychain_passwords=use_macos_keychain_passwords,
        default_working_directory=default_working_directory,
        queue_system=queue_system,
        cores_per_node=max(1, cores_per_node),
        default_walltime=default_walltime,
        template_script_path=str(
            settings.value(f"{prefix}/template_script_path", "", str) or ""
        ).strip(),
        template_script_text=_template_text(
            settings.value(f"{prefix}/template_script_text", "", str)
        ),
        castep_executable=str(
            settings.value(f"{prefix}/castep_executable", _DEFAULT_CASTEP_EXECUTABLE, str)
            or _DEFAULT_CASTEP_EXECUTABLE
        ).strip()
        or _DEFAULT_CASTEP_EXECUTABLE,
        default_queue_name=default_queue_name,
        default_memory_gb=default_memory_gb,
        default_mem_per_cpu_gb=default_mem_per_cpu_gb,
        submit_command_path=str(
            settings.value(f"{prefix}/submit_command_path", "", str) or ""
        ).strip(),
        queue_check_command_path=str(
            settings.value(f"{prefix}/queue_check_command_path", "", str) or ""
        ).strip(),
        cancel_command_path=str(
            settings.value(f"{prefix}/cancel_command_path", "", str) or ""
        ).strip(),
        accounting_command_path=str(
            settings.value(
                f"{prefix}/accounting_command_path",
                builtin.accounting_command_path if builtin is not None else "",
                str,
            )
            or ""
        ).strip(),
        keyword_execution_mode=keyword_execution_mode,
        keyword_shell_init=keyword_shell_init,
        queues=queues,
        node_groups=_node_groups_from_settings(
            settings.value(f"{prefix}/node_groups", None),
            # The preset's hardware only describes the preset's own host.
            default=builtin.node_groups
            if builtin is not None
            and hostname.strip().casefold() == builtin.hostname.strip().casefold()
            else (),
        ),
    )


def load_cluster_configs(settings: QSettings) -> list[ClusterConfig]:
    """Load all configured clusters from QSettings."""

    names = _normalise_cluster_names(settings.value(_CLUSTER_NAMES_KEY, []))
    configs: list[ClusterConfig] = []
    for name in names:
        config = _cluster_from_settings(settings, name)
        if config is not None:
            configs.append(config)
    if not configs:
        return _default_clusters()
    return _ensure_redwood_preset(configs)


def load_cluster_config(settings: QSettings, name: str) -> ClusterConfig | None:
    """Load one configured cluster by name."""

    target = name.strip()
    if not target:
        return None

    names = _normalise_cluster_names(settings.value(_CLUSTER_NAMES_KEY, []))
    if not names:
        for config in _default_clusters():
            if config.name.casefold() == target.casefold():
                return config

    name_lookup = {entry.casefold(): entry for entry in names}
    stored_name = name_lookup.get(target.casefold())
    if stored_name is not None:
        return _cluster_from_settings(settings, stored_name)

    builtin = _builtin_cluster_by_name(target)
    if builtin is not None:
        return builtin
    return None


def save_cluster_configs(settings: QSettings, configs: Iterable[ClusterConfig]) -> None:
    """Persist cluster configurations to QSettings."""

    cleaned: list[ClusterConfig] = []
    seen: set[str] = set()
    for config in configs:
        name = config.name.strip()
        hostname = config.hostname.strip()
        if not name or not hostname or name in seen:
            continue
        seen.add(name)
        queue_system = config.queue_system.strip() or "SLURM"
        default_walltime = config.default_walltime.strip()
        if queue_system.lower() != "addqueue" and not default_walltime:
            default_walltime = "01:00:00"
        if config.default_memory_gb is None:
            default_memory_gb: float | None = 7.5 if queue_system.lower() == "addqueue" else None
        else:
            try:
                parsed_memory = float(config.default_memory_gb)
            except (TypeError, ValueError):
                parsed_memory = 7.5 if queue_system.lower() == "addqueue" else 0.0
            default_memory_gb = parsed_memory if parsed_memory > 0 else None
            if queue_system.lower() == "addqueue" and default_memory_gb is None:
                default_memory_gb = 7.5
        default_mem_per_cpu_gb = _normalise_mem_per_cpu_gb(
            config.default_mem_per_cpu_gb,
            queue_system=queue_system,
        )
        queues = _normalise_queues(config.queues, queue_system=queue_system)
        cleaned.append(
            ClusterConfig(
                name=name,
                hostname=hostname,
                port=max(1, int(config.port)),
                username=config.username.strip(),
                auth_method=_normalise_auth_method(config.auth_method),
                key_path=config.key_path.strip(),
                jump_host_enabled=bool(config.jump_host_enabled),
                jump_hostname=config.jump_hostname.strip(),
                jump_port=max(1, int(config.jump_port)),
                jump_username=config.jump_username.strip(),
                jump_auth_method=_normalise_auth_method(config.jump_auth_method),
                jump_key_path=config.jump_key_path.strip(),
                use_macos_keychain_passwords=bool(config.use_macos_keychain_passwords),
                default_working_directory=config.default_working_directory.strip(),
                queue_system=queue_system,
                cores_per_node=max(1, int(config.cores_per_node)),
                default_walltime=default_walltime,
                template_script_path=config.template_script_path.strip(),
                template_script_text=_template_text(config.template_script_text),
                castep_executable=config.castep_executable.strip() or _DEFAULT_CASTEP_EXECUTABLE,
                default_queue_name=_resolve_default_queue_name(config.default_queue_name, queues),
                default_memory_gb=default_memory_gb,
                default_mem_per_cpu_gb=default_mem_per_cpu_gb,
                submit_command_path=config.submit_command_path.strip(),
                queue_check_command_path=config.queue_check_command_path.strip(),
                cancel_command_path=config.cancel_command_path.strip(),
                accounting_command_path=config.accounting_command_path.strip(),
                keyword_execution_mode=config.keyword_execution_mode.strip().lower()
                or _DEFAULT_KEYWORD_EXECUTION_MODE,
                keyword_shell_init=config.keyword_shell_init.rstrip(),
                queues=queues,
                node_groups=_normalise_node_groups(config.node_groups),
            )
        )

    settings.setValue(_CLUSTER_NAMES_KEY, [config.name for config in cleaned])

    for config in cleaned:
        prefix = _cluster_prefix(config.name)
        settings.setValue(f"{prefix}/hostname", config.hostname)
        settings.setValue(f"{prefix}/port", int(config.port))
        settings.setValue(f"{prefix}/username", config.username)
        settings.setValue(f"{prefix}/auth_method", config.auth_method)
        settings.setValue(f"{prefix}/key_path", config.key_path)
        settings.setValue(f"{prefix}/jump_host_enabled", bool(config.jump_host_enabled))
        settings.setValue(f"{prefix}/jump_hostname", config.jump_hostname)
        settings.setValue(f"{prefix}/jump_port", int(config.jump_port))
        settings.setValue(f"{prefix}/jump_username", config.jump_username)
        settings.setValue(f"{prefix}/jump_auth_method", config.jump_auth_method)
        settings.setValue(f"{prefix}/jump_key_path", config.jump_key_path)
        settings.setValue(
            f"{prefix}/use_macos_keychain_passwords", bool(config.use_macos_keychain_passwords)
        )
        settings.setValue(f"{prefix}/default_working_directory", config.default_working_directory)
        settings.setValue(f"{prefix}/queue_system", config.queue_system)
        settings.setValue(f"{prefix}/cores_per_node", int(config.cores_per_node))
        settings.setValue(f"{prefix}/default_walltime", config.default_walltime)
        settings.setValue(f"{prefix}/template_script_path", config.template_script_path)
        settings.setValue(f"{prefix}/template_script_text", config.template_script_text)
        settings.setValue(f"{prefix}/castep_executable", config.castep_executable)
        settings.setValue(f"{prefix}/default_queue_name", config.default_queue_name)
        settings.setValue(
            f"{prefix}/default_memory_gb",
            "" if config.default_memory_gb is None else float(config.default_memory_gb),
        )
        settings.setValue(
            f"{prefix}/default_mem_per_cpu_gb",
            "" if config.default_mem_per_cpu_gb is None else float(config.default_mem_per_cpu_gb),
        )
        settings.setValue(f"{prefix}/submit_command_path", config.submit_command_path)
        settings.setValue(f"{prefix}/queue_check_command_path", config.queue_check_command_path)
        settings.setValue(f"{prefix}/cancel_command_path", config.cancel_command_path)
        settings.setValue(f"{prefix}/accounting_command_path", config.accounting_command_path)
        settings.setValue(f"{prefix}/keyword_execution_mode", config.keyword_execution_mode)
        settings.setValue(f"{prefix}/keyword_shell_init", config.keyword_shell_init)
        settings.setValue(f"{prefix}/queues", _queues_to_settings(config.queues))
        settings.setValue(f"{prefix}/node_groups", _node_groups_to_settings(config.node_groups))


# ------------------------------------------------- built-in profile defaults

#: ``ClusterConfig`` fields that describe a built-in cluster itself, the same
#: for every user of it. A saved built-in profile is compared with its preset
#: on these, and "Update to defaults" replaces them.
CLUSTER_PROPERTY_FIELDS: frozenset[str] = frozenset(
    {
        "hostname",
        "port",
        "jump_host_enabled",
        "jump_hostname",
        "jump_port",
        "queue_system",
        "cores_per_node",
        "node_groups",
        "submit_command_path",
        "queue_check_command_path",
        "cancel_command_path",
        "accounting_command_path",
        "castep_executable",
        "template_script_path",
        "template_script_text",
        "keyword_shell_init",
        "default_queue_name",
        "queues",
    }
)

#: ``ClusterConfig`` fields that are the user's own: never compared with a
#: preset and never changed by updating to it. ``name`` is here because it is
#: what makes a profile a built-in one.
USER_SETTING_FIELDS: frozenset[str] = frozenset(
    {
        "name",
        "username",
        "auth_method",
        "key_path",
        "jump_username",
        "jump_auth_method",
        "jump_key_path",
        "use_macos_keychain_passwords",
        "default_working_directory",
        "default_walltime",
        "default_memory_gb",
        "default_mem_per_cpu_gb",
        "keyword_execution_mode",
    }
)


@dataclass(frozen=True, slots=True)
class BuiltinProfileDifference:
    """One cluster property where a saved built-in profile and its preset differ.

    ``label`` names the setting as the cluster setup dialog shows it; ``saved``
    and ``default`` describe the two values in a few words.
    """

    label: str
    saved: str
    default: str

    def text(self) -> str:
        """The difference as one line: ``Cores per node: 24 (default 64)``."""

        return f"{self.label}: {self.saved} (default {self.default})"


def builtin_cluster(name: str) -> ClusterConfig | None:
    """Return the current built-in preset a profile called ``name`` is, if any.

    A profile is a built-in one by its name (letter case aside), the rule
    loading uses to fill in a built-in profile's missing settings.
    """

    return _builtin_cluster_by_name(name)


#: The most characters a value shows in a difference line; a longer one ends in "…".
_DIFFERENCE_VALUE_LIMIT = 48


def _text_or(value: str, empty: str) -> str:
    text = " ".join(value.split())
    if len(text) > _DIFFERENCE_VALUE_LIMIT:
        return text[: _DIFFERENCE_VALUE_LIMIT - 1].rstrip() + "…"
    return text or empty


def _uses_template(*configs: ClusterConfig) -> bool:
    """Whether any of ``configs`` is a SLURM profile; addqueue submits without a script."""

    return any((config.queue_system.strip().upper() or "SLURM") == "SLURM" for config in configs)


def _effective_queues(config: ClusterConfig) -> tuple[ClusterQueue, ...]:
    """The profile's queues, a single-queue profile's default counting as one.

    The queues are compared as they stand, not cleaned up for saving, so a
    cell the user has made invalid still counts as a difference.
    """

    queues = tuple(config.queues)
    if not queues and config.default_queue_name.strip():
        return (ClusterQueue(name=config.default_queue_name.strip()),)
    return queues


def _queue_list_text(queues: tuple[ClusterQueue, ...]) -> str:
    return _text_or(", ".join(queue.name for queue in queues), "none")


def _without_unused_templates(
    queues: tuple[ClusterQueue, ...], *, uses_template: bool
) -> tuple[ClusterQueue, ...]:
    """``queues`` with their templates blanked where no job script is used."""

    if uses_template:
        return queues
    return tuple(
        replace(queue, template_script_path="", template_script_text="") for queue in queues
    )


def _node_groups_summary(groups: tuple[ClusterNodeGroup, ...]) -> str:
    if not groups:
        return "none"
    count = plural(len(groups), "group")
    known = sum(group.memory_gb is not None for group in groups)
    if known == len(groups):
        return f"{count} with memory per node"
    if known == 0:
        return f"{count} without memory per node"
    return f"{count}, some without memory per node"


def _template_key(config: ClusterConfig) -> tuple[str, str]:
    """What decides the job script a profile's template makes.

    No template set and a built-in token are the same when they name the same
    built-in, which ``template_display_name`` resolves for both.
    """

    text = _template_text(config.template_script_text)
    if text:
        return ("text", text)
    path = config.template_script_path.strip()
    if not path or is_builtin_template(path):
        return ("builtin", template_display_name(path, cluster_name=config.name))
    return ("file", path)


def _template_label(config: ClusterConfig) -> str:
    return _text_or(
        template_display_name(
            config.template_script_path,
            cluster_name=config.name,
            template_script_text=_template_text(config.template_script_text),
        ),
        "none",
    )


def builtin_profile_differences(config: ClusterConfig) -> tuple[BuiltinProfileDifference, ...]:
    """List the cluster properties where ``config`` differs from its built-in preset.

    A profile that is not a built-in one, or that matches its preset, has none.
    Fields in ``USER_SETTING_FIELDS`` are never compared. The order is the
    cluster setup dialog's: connection, scheduler, queues, nodes.
    """

    preset = builtin_cluster(config.name)
    if preset is None:
        return ()
    differences: list[BuiltinProfileDifference] = []

    def add(label: str, saved: str, default: str) -> None:
        differences.append(BuiltinProfileDifference(label=label, saved=saved, default=default))

    def host(value: str) -> str:
        return value.strip().casefold()

    if host(config.hostname) != host(preset.hostname):
        add("Host name", _text_or(config.hostname, "none"), _text_or(preset.hostname, "none"))
    if int(config.port) != int(preset.port):
        add("Port", str(config.port), str(preset.port))
    if bool(config.jump_host_enabled) != bool(preset.jump_host_enabled):
        add(
            "Jump host",
            "used" if config.jump_host_enabled else "not used",
            "used" if preset.jump_host_enabled else "not used",
        )
    if config.jump_host_enabled or preset.jump_host_enabled:
        if host(config.jump_hostname) != host(preset.jump_hostname):
            add(
                "Jump host name",
                _text_or(config.jump_hostname, "none"),
                _text_or(preset.jump_hostname, "none"),
            )
        if int(config.jump_port) != int(preset.jump_port):
            add("Jump host port", str(config.jump_port), str(preset.jump_port))

    saved_system = config.queue_system.strip().upper() or "SLURM"
    default_system = preset.queue_system.strip().upper() or "SLURM"
    if saved_system != default_system:
        add("Queue system", saved_system, default_system)
    # An addqueue profile submits without a job script, so its template is unused.
    if _uses_template(config, preset) and _template_key(config) != _template_key(preset):
        add("Template script", _template_label(config), _template_label(preset))
    saved_executable = config.castep_executable.strip() or _DEFAULT_CASTEP_EXECUTABLE
    if saved_executable != preset.castep_executable.strip():
        add(
            "CASTEP executable",
            _text_or(saved_executable, "none"),
            _text_or(preset.castep_executable, "none"),
        )
    if int(config.cores_per_node) != int(preset.cores_per_node):
        add("Cores per node", str(config.cores_per_node), str(preset.cores_per_node))
    if config.keyword_shell_init.strip() != preset.keyword_shell_init.strip():
        add(
            "Keyword shell init",
            _text_or(config.keyword_shell_init, "none"),
            _text_or(preset.keyword_shell_init, "none"),
        )
    for label, field_name in (
        ("Submit command path", "submit_command_path"),
        ("Queue check command path", "queue_check_command_path"),
        ("Cancel command path", "cancel_command_path"),
        ("Accounting command path", "accounting_command_path"),
    ):
        saved_path = str(getattr(config, field_name)).strip()
        default_path = str(getattr(preset, field_name)).strip()
        if saved_path != default_path:
            add(label, _text_or(saved_path, "not set"), _text_or(default_path, "not set"))

    uses_template = _uses_template(config, preset)
    saved_queues = _without_unused_templates(_effective_queues(config), uses_template=uses_template)
    default_queues = _without_unused_templates(
        _effective_queues(preset), uses_template=uses_template
    )
    saved_default_queue = _resolve_default_queue_name(config.default_queue_name, saved_queues)
    default_default_queue = _resolve_default_queue_name(preset.default_queue_name, default_queues)
    if saved_default_queue != default_default_queue:
        add(
            "Default queue",
            _text_or(saved_default_queue, "none"),
            _text_or(default_default_queue, "none"),
        )
    if saved_queues != default_queues:
        saved_text = _queue_list_text(saved_queues)
        default_text = _queue_list_text(default_queues)
        if saved_text == default_text:
            saved_text = f"{saved_text}, with other settings"
        add("Queues", saved_text, default_text)

    # As they stand, like the queues, so an invalid row still counts.
    saved_groups = tuple(config.node_groups)
    default_groups = tuple(preset.node_groups)
    if saved_groups != default_groups:
        saved_text = _node_groups_summary(saved_groups)
        default_text = _node_groups_summary(default_groups)
        if saved_text == default_text:
            default_text = f"{default_text}, other figures"
        add("Node groups", saved_text, default_text)
    return tuple(differences)


def with_builtin_cluster_properties(config: ClusterConfig) -> ClusterConfig:
    """Return ``config`` with its cluster properties taken from its built-in preset.

    Every field in ``USER_SETTING_FIELDS`` keeps the profile's value. What is
    not compared is not replaced either: the templates, the profile's and its
    queues', where neither the profile nor the preset uses SLURM, and the jump
    host's name and port where neither uses a jump host. When the queue
    system changes, the default memory request keeps its amount and moves to
    the field the new scheduler reads (per core for addqueue, per CPU for
    SLURM). A profile that is not a built-in one is returned unchanged.
    """

    preset = builtin_cluster(config.name)
    if preset is None:
        return config
    names = set(CLUSTER_PROPERTY_FIELDS)
    uses_template = _uses_template(config, preset)
    if not uses_template:
        names -= {"template_script_path", "template_script_text"}
    if not (config.jump_host_enabled or preset.jump_host_enabled):
        names -= {"jump_hostname", "jump_port"}
    updated = replace(config, **{name: getattr(preset, name) for name in sorted(names)})
    if not uses_template:
        updated = _keep_queue_template_text(config, updated)
    moved = moved_memory_request(config)
    if moved is not None:
        amount, system = moved
        field = "default_mem_per_cpu_gb" if system == "SLURM" else "default_memory_gb"
        updated = replace(updated, **{field: amount})
    elif queue_system_change(config) is not None:
        # No request to move: SLURM requests none, addqueue keeps the profile's.
        updated = replace(updated, default_mem_per_cpu_gb=None)
    return updated


def _keep_queue_template_text(old: ClusterConfig, updated: ClusterConfig) -> ClusterConfig:
    """Keep the unused template text of each queue the update keeps by name."""

    texts = {queue.name: queue.template_script_text for queue in _effective_queues(old)}
    if not any(texts.get(queue.name) for queue in _effective_queues(updated)):
        return updated
    queues = tuple(
        replace(queue, template_script_text=texts.get(queue.name, "") or queue.template_script_text)
        for queue in _effective_queues(updated)
    )
    return replace(updated, queues=queues)


def queue_system_change(config: ClusterConfig) -> tuple[str, str] | None:
    """The queue system updating ``config`` to its preset would change, as (saved, default).

    ``None`` when it would not change, or the profile is not a built-in one.
    """

    preset = builtin_cluster(config.name)
    if preset is None:
        return None
    saved = config.queue_system.strip().upper() or "SLURM"
    default = preset.queue_system.strip().upper() or "SLURM"
    return None if saved == default else (saved, default)


def _join_words(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + f" and {items[-1]}"


def content_lost_by_update(config: ClusterConfig) -> str:
    """Say in a sentence what user-made content updating ``config`` would discard.

    Names a custom template (text or file), queues the preset does not list
    and a CASTEP executable of the user's own, only those present. ``""`` when
    the update discards none, or the profile is not a built-in one.
    """

    preset = builtin_cluster(config.name)
    if preset is None:
        return ""
    removed: list[str] = []
    if _uses_template(config, preset) and _template_key(config) != _template_key(preset):
        kind = _template_key(config)[0]
        if kind == "text":
            removed.append("the custom template script")
        elif kind == "file":
            removed.append("the template file " + _text_or(config.template_script_path, ""))
    defaults = {queue.name: queue for queue in _effective_queues(preset)}
    saved = _effective_queues(config)
    extra = [queue.name for queue in saved if queue.name not in defaults]
    if extra:
        quoted = [f"'{_text_or(name, '')}'" for name in extra]
        removed.append(("the queue " if len(extra) == 1 else "the queues ") + _join_words(quoted))
    if _uses_template(config, preset):
        # A queue the update keeps loses a template of its own.
        scripted = [
            f"'{_text_or(queue.name, '')}'"
            for queue in saved
            if queue.name in defaults
            and (queue.template_script_text.strip() or queue.template_script_path.strip())
            and (queue.template_script_text, queue.template_script_path)
            != (
                defaults[queue.name].template_script_text,
                defaults[queue.name].template_script_path,
            )
        ]
        if scripted:
            removed.append(
                (
                    "the template of the queue "
                    if len(scripted) == 1
                    else "the templates of the queues "
                )
                + _join_words(scripted)
            )
    executable = config.castep_executable.strip() or _DEFAULT_CASTEP_EXECUTABLE
    replaced = executable != preset.castep_executable.strip()
    parts: list[str] = []
    if removed:
        parts.append(f"removes {_join_words(removed)}")
    if replaced:
        parts.append(f"replaces the CASTEP executable {_text_or(executable, '')}")
    if not parts:
        return ""
    return f"This {', and '.join(parts)}."


def moved_memory_request(config: ClusterConfig) -> tuple[float, str] | None:
    """The memory request updating ``config`` moves to another scheduler's field.

    Returns the amount in GB and the queue system it moves to, or ``None``
    when the queue system stays or there is no request to move.
    """

    change = queue_system_change(config)
    if change is None:
        return None
    memory = config.default_mem_per_cpu_gb if change[0] == "SLURM" else config.default_memory_gb
    return None if memory is None else (float(memory), change[1])
