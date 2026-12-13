"""Tests for persisted cluster configuration helpers."""

from __future__ import annotations

from dataclasses import fields, replace
import json

import pytest

import mufinder.cluster_setup as cluster_setup_module
from mufinder.cluster_setup import (
    CLUSTER_PROPERTY_FIELDS,
    USER_SETTING_FIELDS,
    builtin_cluster,
    builtin_profile_differences,
    content_lost_by_update,
    load_cluster_config,
    load_cluster_configs,
    moved_memory_request,
    save_cluster_configs,
    with_builtin_cluster_properties,
)
from mufinder.domain.cluster import ClusterConfig, ClusterNodeGroup, ClusterQueue
from tests.support.cluster_profiles import builtin_preset


class _FakeSettings:
    def __init__(self) -> None:
        self._values: dict[str, object] = {}

    def value(self, key: str, default=None, value_type=None):  # noqa: ANN001
        value = self._values.get(key, default)
        if value_type is str:
            return str(value)
        return value

    def setValue(self, key: str, value) -> None:  # noqa: N802, ANN001
        self._values[key] = value


def test_cluster_setup_roundtrip_multiple_configs() -> None:
    settings = _FakeSettings()
    configs = [
        ClusterConfig(
            name="alpha",
            hostname="alpha.example",
            port=2222,
            username="alice",
            auth_method="key",
            key_path="/keys/alice",
            default_working_directory="/work/alice",
            queue_system="slurm",
            cores_per_node=128,
            default_walltime="02:00:00",
            template_script_path="/templates/slurm.sh",
            accounting_command_path="/opt/slurm/sacct",
            keyword_execution_mode="direct",
            keyword_shell_init="",
        ),
        ClusterConfig(
            name="beta",
            hostname="beta.example",
            port=22,
            username="bob",
            auth_method="password",
            key_path="",
            default_working_directory="/scratch/bob",
            queue_system="slurm",
            cores_per_node=64,
            default_walltime="01:30:00",
            template_script_path="/templates/beta.sh",
            keyword_execution_mode="scheduler",
            keyword_shell_init="module load CASTEP",
        ),
    ]

    save_cluster_configs(settings, configs)
    loaded = load_cluster_configs(settings)

    assert loaded[:2] == configs
    assert loaded[2].name == "Redwood"


def test_cluster_setup_load_by_name() -> None:
    settings = _FakeSettings()
    config = ClusterConfig(
        name="cluster-a",
        hostname="a.example",
        username="user",
        auth_method="key",
        key_path="/tmp/key",
        default_working_directory="/tmp/work",
        queue_system="slurm",
        cores_per_node=32,
        default_walltime="01:00:00",
        template_script_path="/tmp/template.sh",
    )

    save_cluster_configs(settings, [config])

    loaded = load_cluster_config(settings, "cluster-a")
    missing = load_cluster_config(settings, "cluster-missing")

    assert loaded == config
    assert missing is None


def test_cluster_setup_drops_invalid_entries() -> None:
    settings = _FakeSettings()
    save_cluster_configs(
        settings,
        [
            ClusterConfig(
                name="valid",
                hostname="valid.example",
                username="user",
                auth_method="key",
                key_path="/tmp/key",
                default_working_directory="/tmp/work",
                queue_system="slurm",
                cores_per_node=16,
                default_walltime="01:00:00",
                template_script_path="/tmp/template.sh",
            ),
            ClusterConfig(
                name="",
                hostname="invalid.example",
                username="user",
                auth_method="key",
                key_path="/tmp/key",
                default_working_directory="/tmp/work",
                queue_system="slurm",
                cores_per_node=16,
                default_walltime="01:00:00",
                template_script_path="/tmp/template.sh",
            ),
        ],
    )

    loaded = load_cluster_configs(settings)
    assert [config.name for config in loaded] == ["valid", "Redwood"]


def test_cluster_setup_returns_scarf_default_when_empty() -> None:
    settings = _FakeSettings()

    loaded = load_cluster_configs(settings)

    assert len(loaded) == 2
    assert loaded[0].name == "SCARF"
    assert loaded[0].hostname == "ui1.scarf.rl.ac.uk"
    assert loaded[0].username == ""
    assert loaded[0].default_working_directory == "/work4/isis/{username}"
    assert loaded[0].working_directory_for() == ""
    assert loaded[0].working_directory_for("alice") == "/work4/isis/alice"
    assert loaded[0].queue_system == "SLURM"
    assert loaded[0].cores_per_node == 64
    assert loaded[0].default_walltime == "12:00:00"
    assert loaded[0].template_script_path == "builtin:scarf-slurm"
    assert loaded[0].default_memory_gb is None
    assert loaded[0].keyword_execution_mode == "scheduler"
    assert loaded[0].keyword_shell_init == "module load CASTEP"

    assert loaded[1].name == "Redwood"
    assert loaded[1].hostname == "glamdring.physics.ox.ac.uk"
    assert loaded[1].auth_method == "password"
    assert loaded[1].jump_host_enabled is True
    assert loaded[1].jump_hostname == "bastion.physics.ox.ac.uk"
    assert loaded[1].jump_port == 22
    assert loaded[1].username == ""
    assert loaded[1].jump_username == ""
    assert loaded[1].jump_auth_method == "password"
    assert loaded[1].use_macos_keychain_passwords is False
    assert loaded[1].default_working_directory == "/mnt/redwoodfs/{username}"
    assert loaded[1].queue_system == "ADDQUEUE"
    assert loaded[1].default_walltime == ""
    assert loaded[1].default_queue_name == "redwood"
    assert loaded[1].default_memory_gb == 7.5
    assert loaded[1].castep_executable == "/mnt/redwoodfs/muon/castep.mpi"
    assert loaded[1].accounting_command_path == "/usr/local/shared/slurm/bin/sacct"
    assert loaded[1].submit_command_path == "/usr/local/shared/bin/addqueue"
    assert loaded[1].keyword_execution_mode == "direct"
    assert loaded[1].keyword_shell_init == ""


def test_cluster_setup_load_by_name_uses_default_when_empty() -> None:
    settings = _FakeSettings()

    loaded = load_cluster_config(settings, "SCARF")

    assert loaded is not None
    assert loaded.hostname == "ui1.scarf.rl.ac.uk"


def test_cluster_setup_loads_redwood_default_when_empty() -> None:
    settings = _FakeSettings()

    loaded = load_cluster_config(settings, "Redwood")

    assert loaded is not None
    assert loaded.hostname == "glamdring.physics.ox.ac.uk"
    assert loaded.auth_method == "password"
    assert loaded.jump_host_enabled is True
    assert loaded.jump_hostname == "bastion.physics.ox.ac.uk"
    assert loaded.queue_system == "ADDQUEUE"
    assert loaded.default_walltime == ""


def test_cluster_setup_appends_redwood_for_legacy_saved_configs() -> None:
    settings = _FakeSettings()
    save_cluster_configs(
        settings,
        [
            ClusterConfig(
                name="legacy",
                hostname="legacy.example",
                username="legacy-user",
                auth_method="key",
                key_path="",
                default_working_directory="/legacy/work",
                queue_system="SLURM",
                cores_per_node=16,
                default_walltime="01:00:00",
                template_script_path="/templates/legacy.sh",
            )
        ],
    )

    loaded = load_cluster_configs(settings)

    assert [config.name for config in loaded] == ["legacy", "Redwood"]
    redwood = load_cluster_config(settings, "Redwood")
    assert redwood is not None
    assert redwood.hostname == "glamdring.physics.ox.ac.uk"
    assert redwood.jump_host_enabled is True
    assert redwood.jump_hostname == "bastion.physics.ox.ac.uk"


def test_cluster_setup_legacy_saved_configs_pick_keyword_defaults() -> None:
    settings = _FakeSettings()
    settings.setValue("clusters/names", ["SCARF", "Redwood"])
    settings.setValue("clusters/SCARF/hostname", "ui1.scarf.rl.ac.uk")
    settings.setValue("clusters/SCARF/username", "alice")
    settings.setValue("clusters/SCARF/template_script_path", "builtin:scarf-slurm")
    settings.setValue("clusters/SCARF/default_working_directory", "/work4/isis/alice")
    settings.setValue("clusters/Redwood/hostname", "glamdring.physics.ox.ac.uk")
    settings.setValue("clusters/Redwood/username", "alice")
    settings.setValue("clusters/Redwood/default_working_directory", "/mnt/redwoodfs/alice")

    loaded = load_cluster_configs(settings)

    scarf = next(config for config in loaded if config.name == "SCARF")
    redwood = next(config for config in loaded if config.name == "Redwood")
    assert scarf.keyword_execution_mode == "scheduler"
    assert scarf.keyword_shell_init == "module load CASTEP"
    assert redwood.keyword_execution_mode == "direct"
    assert redwood.auth_method == "password"
    assert redwood.jump_host_enabled is True
    assert redwood.jump_hostname == "bastion.physics.ox.ac.uk"
    assert redwood.jump_username == ""
    assert redwood.use_macos_keychain_passwords is False


def test_cluster_setup_reads_the_shipped_placeholder_usernames_as_empty() -> None:
    """A profile saved from the old presets holds the literal names, never a real one."""

    settings = _FakeSettings()
    settings.setValue("clusters/names", ["SCARF", "Redwood"])
    settings.setValue("clusters/SCARF/hostname", "ui1.scarf.rl.ac.uk")
    settings.setValue("clusters/SCARF/username", "username")
    settings.setValue("clusters/SCARF/default_working_directory", "/work4/isis/username")
    settings.setValue("clusters/Redwood/hostname", "glamdring.physics.ox.ac.uk")
    settings.setValue("clusters/Redwood/username", "username")
    settings.setValue("clusters/Redwood/jump_host_enabled", True)
    settings.setValue("clusters/Redwood/jump_hostname", "bastion.physics.ox.ac.uk")
    settings.setValue("clusters/Redwood/jump_username", "physics_username")
    settings.setValue("clusters/Redwood/default_working_directory", "/mnt/redwoodfs/username/x")

    scarf, redwood = load_cluster_configs(settings)

    assert (scarf.username, scarf.default_working_directory) == ("", "/work4/isis/{username}")
    assert (redwood.username, redwood.jump_username) == ("", "")
    assert redwood.default_working_directory == "/mnt/redwoodfs/{username}/x"
    assert redwood.working_directory_for("bob") == "/mnt/redwoodfs/bob/x"

    # Saving writes the values as read, so the placeholders do not come back.
    save_cluster_configs(settings, [scarf, redwood])
    assert settings.value("clusters/SCARF/username") == ""
    assert settings.value("clusters/Redwood/jump_username") == ""
    assert settings.value("clusters/SCARF/default_working_directory") == "/work4/isis/{username}"


def test_cluster_setup_keeps_saved_usernames_and_directories() -> None:
    settings = _FakeSettings()
    settings.setValue("clusters/names", ["SCARF", "Redwood"])
    settings.setValue("clusters/SCARF/hostname", "ui1.scarf.rl.ac.uk")
    settings.setValue("clusters/SCARF/username", "alice")
    settings.setValue("clusters/SCARF/default_working_directory", "/work4/isis/username")
    settings.setValue("clusters/SCARF/auth_method", "password")
    settings.setValue("clusters/SCARF/keyword_execution_mode", "direct")
    settings.setValue("clusters/SCARF/keyword_shell_init", "module load X")
    settings.setValue("clusters/SCARF/template_script_path", "/templates/site.sh")
    settings.setValue("clusters/Redwood/hostname", "glamdring.physics.ox.ac.uk")
    settings.setValue("clusters/Redwood/username", "bob")
    settings.setValue("clusters/Redwood/jump_username", "bob-physics")

    scarf, redwood = load_cluster_configs(settings)

    assert scarf.username == "alice"
    assert scarf.working_directory_for() == "/work4/isis/username"
    assert scarf.auth_method == "password"
    assert scarf.keyword_execution_mode == "direct"
    assert scarf.keyword_shell_init == "module load X"
    assert scarf.template_script_path == "/templates/site.sh"
    assert (redwood.username, redwood.jump_username) == ("bob", "bob-physics")


def test_cluster_config_says_which_username_is_missing() -> None:
    config = ClusterConfig(name="alpha", hostname="alpha.example")
    assert config.missing_username_issue() == "The cluster 'alpha' has no username."

    config = replace(config, username="alice")
    assert config.missing_username_issue() == ""

    config = replace(config, jump_host_enabled=True)
    assert config.missing_username_issue() == "The cluster 'alpha' has no jump host username."

    assert replace(config, jump_username="gw").missing_username_issue() == ""


def test_cluster_setup_roundtrips_jump_host_settings() -> None:
    settings = _FakeSettings()
    config = ClusterConfig(
        name="jumped",
        hostname="target.example",
        username="target-user",
        auth_method="password",
        jump_host_enabled=True,
        jump_hostname="bastion.example",
        jump_port=2222,
        jump_username="physics-user",
        jump_auth_method="key",
        jump_key_path="/keys/physics",
        use_macos_keychain_passwords=True,
        default_working_directory="/remote/work",
        queue_system="slurm",
        cores_per_node=8,
        default_walltime="01:00:00",
        template_script_path="/templates/slurm.sh",
    )

    save_cluster_configs(settings, [config])

    loaded = load_cluster_config(settings, "jumped")
    assert loaded == config


def test_cluster_setup_saved_redwood_hostname_override_disables_builtin_jump_default() -> None:
    settings = _FakeSettings()
    settings.setValue("clusters/names", ["Redwood"])
    settings.setValue("clusters/Redwood/hostname", "redwood.internal.example")
    settings.setValue("clusters/Redwood/username", "alice")
    settings.setValue("clusters/Redwood/default_working_directory", "/mnt/redwoodfs/alice")

    redwood = load_cluster_config(settings, "Redwood")

    assert redwood is not None
    assert redwood.jump_host_enabled is False
    assert redwood.jump_hostname == ""


def test_cluster_setup_roundtrips_default_mem_per_cpu_for_slurm() -> None:
    settings = _FakeSettings()

    save_cluster_configs(
        settings,
        [
            ClusterConfig(
                name="scarf",
                hostname="ui1.scarf.rl.ac.uk",
                queue_system="SLURM",
                default_mem_per_cpu_gb=6.0,
            )
        ],
    )

    loaded = load_cluster_configs(settings)
    assert loaded[0].default_mem_per_cpu_gb == 6.0


def test_cluster_setup_default_mem_per_cpu_defaults_to_unset() -> None:
    settings = _FakeSettings()

    save_cluster_configs(
        settings,
        [ClusterConfig(name="scarf", hostname="ui1.scarf.rl.ac.uk", queue_system="SLURM")],
    )

    loaded = load_cluster_configs(settings)
    assert loaded[0].default_mem_per_cpu_gb is None


@pytest.mark.parametrize("stored", ["", "bad-memory", 0, -3.0])
def test_cluster_setup_rejects_non_positive_default_mem_per_cpu(stored: object) -> None:
    settings = _FakeSettings()
    save_cluster_configs(
        settings,
        [ClusterConfig(name="scarf", hostname="ui1.scarf.rl.ac.uk", queue_system="SLURM")],
    )
    settings.setValue("clusters/scarf/default_mem_per_cpu_gb", stored)

    loaded = load_cluster_configs(settings)
    assert loaded[0].default_mem_per_cpu_gb is None


def test_cluster_setup_drops_default_mem_per_cpu_for_addqueue() -> None:
    # --mem-per-cpu is a SLURM batch-script directive; addqueue has no use for
    # it, so a stale value must never survive a save/load cycle there.
    settings = _FakeSettings()

    save_cluster_configs(
        settings,
        [
            ClusterConfig(
                name="redwood",
                hostname="glamdring.physics.ox.ac.uk",
                queue_system="ADDQUEUE",
                default_walltime="",
                default_mem_per_cpu_gb=6.0,
            )
        ],
    )

    loaded = load_cluster_configs(settings)
    redwood = next(config for config in loaded if config.name == "redwood")
    assert redwood.default_mem_per_cpu_gb is None


def test_cluster_setup_load_falls_back_to_defaults_for_unusable_stored_values() -> None:
    settings = _FakeSettings()
    # A single stored name may come back from QSettings as a bare string.
    settings.setValue("clusters/names", "example")
    settings.setValue("clusters/example/hostname", "example.org")
    settings.setValue("clusters/example/auth_method", "token")
    settings.setValue("clusters/example/port", "bad-port")
    settings.setValue("clusters/example/queue_system", "ADDQUEUE")
    settings.setValue("clusters/example/cores_per_node", "bad-cores")
    settings.setValue("clusters/example/default_walltime", "")
    settings.setValue("clusters/example/default_memory_gb", "bad-memory")
    settings.setValue("clusters/example/default_queue_name", "")
    settings.setValue("clusters/example/keyword_execution_mode", "mystery")

    config = load_cluster_config(settings, "example")

    assert config is not None
    assert config.auth_method == "key"
    assert config.port == 22
    assert config.cores_per_node == 1
    assert config.default_walltime == ""
    assert config.default_memory_gb == 7.5
    assert config.default_queue_name == "redwood"
    # An unrecognised mode falls back to the default: a scheduler job.
    assert config.keyword_execution_mode == "scheduler"
    assert load_cluster_config(settings, "") is None


def test_cluster_setup_load_skips_blank_and_duplicate_stored_names() -> None:
    settings = _FakeSettings()
    settings.setValue("clusters/names", ["alpha", " beta ", "alpha", ""])
    settings.setValue("clusters/alpha/hostname", "alpha.example")
    settings.setValue("clusters/beta/hostname", "beta.example")

    loaded = load_cluster_configs(settings)

    assert [config.name for config in loaded] == ["alpha", "beta", "Redwood"]


def test_cluster_setup_save_skips_duplicate_names_and_fills_defaults() -> None:
    settings = _FakeSettings()

    save_cluster_configs(
        settings,
        [
            ClusterConfig(
                name="alpha", hostname="alpha.example", default_walltime="", queue_system="SLURM"
            ),
            ClusterConfig(name="alpha", hostname="duplicate.example"),
            ClusterConfig(
                name="beta", hostname="beta.example", queue_system="ADDQUEUE", default_memory_gb=0
            ),
        ],
    )

    assert settings.value("clusters/names") == ["alpha", "beta"]
    assert settings.value("clusters/alpha/hostname") == "alpha.example"
    assert settings.value("clusters/alpha/default_walltime") == "01:00:00"
    assert settings.value("clusters/beta/default_memory_gb") == 7.5


def test_cluster_setup_reexports_domain_cluster_config() -> None:
    # Public import alias kept for one minor release; see docs/compatibility_policy.rst.
    assert cluster_setup_module.ClusterConfig is ClusterConfig
    assert "ClusterConfig" in cluster_setup_module.__all__


def _psi_profile(**overrides) -> ClusterConfig:  # noqa: ANN003
    from mufinder.domain.cluster import ClusterQueue

    values = dict(
        name="PSI",
        hostname="login.psi.example",
        username="user",
        queue_system="SLURM",
        cores_per_node=44,
        default_walltime="01:00:00",
        default_queue_name="daily",
        queues=(
            ClusterQueue(name="hourly", max_walltime="01:00:00"),
            ClusterQueue(
                name="daily",
                default_walltime="12:00:00",
                max_walltime="1-00:00:00",
                cores_per_node=88,
                default_mem_per_cpu_gb=8.0,
                castep_executable="/opt/castep/castep.mpi",
                template_script_path="/templates/daily.sh",
            ),
        ),
    )
    values.update(overrides)
    return ClusterConfig(**values)


def test_cluster_setup_roundtrips_queues() -> None:
    settings = _FakeSettings()
    save_cluster_configs(settings, [_psi_profile()])

    loaded = load_cluster_config(settings, "PSI")

    assert loaded is not None
    assert loaded.default_queue_name == "daily"
    assert loaded.queues == _psi_profile().queues


def test_cluster_setup_profile_saved_without_queues_loads_as_before() -> None:
    settings = _FakeSettings()
    save_cluster_configs(settings, [_psi_profile(queues=(), default_queue_name="")])
    # A profile saved before queues existed has no queues key at all.
    del settings._values["clusters/PSI/queues"]

    loaded = load_cluster_config(settings, "PSI")

    assert loaded is not None
    assert loaded.queues == ()
    assert loaded.default_queue_name == ""
    assert loaded.queue_names() == []


def test_cluster_setup_legacy_addqueue_profile_keeps_its_single_queue() -> None:
    settings = _FakeSettings()
    redwood = load_cluster_config(settings, "Redwood")
    assert redwood is not None
    save_cluster_configs(settings, [redwood])
    del settings._values["clusters/Redwood/queues"]

    loaded = load_cluster_config(settings, "Redwood")

    assert loaded is not None
    assert loaded.queues == ()
    assert loaded.queue_names() == ["redwood"]


def test_cluster_setup_moves_the_default_queue_onto_a_listed_queue() -> None:
    settings = _FakeSettings()
    save_cluster_configs(settings, [_psi_profile(default_queue_name="gone")])

    loaded = load_cluster_config(settings, "PSI")

    assert loaded is not None
    assert loaded.default_queue_name == "hourly"


@pytest.mark.parametrize("stored", ["not json", "{}", "[1, 2]", '[{"name": ""}]'])
def test_cluster_setup_ignores_unreadable_queues(stored: str) -> None:
    settings = _FakeSettings()
    save_cluster_configs(settings, [_psi_profile(queues=(), default_queue_name="")])
    settings._values["clusters/PSI/queues"] = stored

    loaded = load_cluster_config(settings, "PSI")

    assert loaded is not None
    assert loaded.queues == ()


def test_cluster_setup_roundtrips_template_text_for_profile_and_queue() -> None:
    from mufinder.domain.cluster import ClusterQueue

    profile_text = "#!/bin/bash\n#SBATCH -p {{queue}}\n  {{castep_command}}\n"
    queue_text = "#!/bin/bash\nsrun castep.mpi {{seed_name}}\n"
    settings = _FakeSettings()
    save_cluster_configs(
        settings,
        [
            _psi_profile(
                template_script_text=profile_text,
                queues=(
                    ClusterQueue(name="daily", template_script_text=queue_text),
                    ClusterQueue(name="hourly", template_script_text="\r\n  "),
                ),
            )
        ],
    )

    loaded = load_cluster_config(settings, "PSI")

    assert loaded is not None
    assert loaded.template_script_text == profile_text
    assert [queue.template_script_text for queue in loaded.queues] == [queue_text, ""]
    # Only a queue with text stores the key.
    stored = json.loads(settings._values["clusters/PSI/queues"])
    assert ["template_script_text" in entry for entry in stored] == [True, False]


def test_cluster_setup_template_text_line_ends_are_normalised() -> None:
    settings = _FakeSettings()
    save_cluster_configs(
        settings, [_psi_profile(template_script_text="#!/bin/bash\r\n{{castep_command}}\r\n")]
    )

    loaded = load_cluster_config(settings, "PSI")

    assert loaded is not None
    assert loaded.template_script_text == "#!/bin/bash\n{{castep_command}}\n"


def test_cluster_setup_profile_saved_without_template_text_loads_as_before() -> None:
    settings = _FakeSettings()
    save_cluster_configs(settings, [_psi_profile(template_script_path="/templates/psi.sh")])
    # A profile saved before template text existed has no key for it at all,
    # for the profile or for any queue.
    del settings._values["clusters/PSI/template_script_text"]
    assert "template_script_text" not in settings._values["clusters/PSI/queues"]

    loaded = load_cluster_config(settings, "PSI")

    assert loaded is not None
    assert loaded == _psi_profile(template_script_path="/templates/psi.sh")
    assert loaded.template_script_text == ""


def test_cluster_setup_drops_queue_overrides_the_scheduler_cannot_use() -> None:
    from mufinder.domain.cluster import ClusterQueue

    settings = _FakeSettings()
    save_cluster_configs(
        settings,
        [
            _psi_profile(
                queue_system="ADDQUEUE",
                default_queue_name="redwood",
                queues=(
                    ClusterQueue(
                        name=" redwood ",
                        default_memory_gb=16.0,
                        default_mem_per_cpu_gb=8.0,
                        template_script_path="/templates/x.sh",
                        template_script_text="{{castep_command}}\n",
                        cores_per_node=0,
                    ),
                    ClusterQueue(name="redwood"),
                ),
            )
        ],
    )

    loaded = load_cluster_config(settings, "PSI")

    assert loaded is not None
    (queue,) = loaded.queues
    assert queue == ClusterQueue(
        name="redwood", default_memory_gb=16.0, template_script_text="{{castep_command}}\n"
    )


@pytest.mark.parametrize("name", ["Redwood", "redwood", "custom"])
@pytest.mark.parametrize("stored_path", [None, "", "/opt/slurm/sacct"])
def test_accounting_path_defaults_only_when_absent(name, stored_path) -> None:
    settings = _FakeSettings()
    settings.setValue("clusters/names", [name])
    settings.setValue(f"clusters/{name}/hostname", "cluster.example")
    if stored_path is not None:
        settings.setValue(f"clusters/{name}/accounting_command_path", stored_path)

    config = load_cluster_config(settings, name)
    expected = stored_path
    if expected is None:
        expected = "/usr/local/shared/slurm/bin/sacct" if name.lower() == "redwood" else ""
    assert config.accounting_command_path == expected
    save_cluster_configs(settings, [config])
    assert load_cluster_config(settings, name).accounting_command_path == expected


#: The presets' node groups, as the clusters' schedulers listed them on 2026-12-12.
_REDWOOD_NODE_GROUPS = (
    ClusterNodeGroup(count=1, processes=32, memory_gb=155.0),
    ClusterNodeGroup(count=18, processes=32, memory_gb=190.0),
    ClusterNodeGroup(count=28, processes=64, memory_gb=510.0),
)
_SCARF_NODE_GROUPS = (
    ClusterNodeGroup(count=388, processes=64, memory_gb=257.0),
    ClusterNodeGroup(count=66, processes=384, memory_gb=1536.0),
)


def test_redwood_preset_lists_its_node_groups() -> None:
    redwood = next(
        config for config in load_cluster_configs(_FakeSettings()) if config.name == "Redwood"
    )

    assert redwood.node_groups == _REDWOOD_NODE_GROUPS
    # The 32-core default pre-fills the total; it is not the node capacity.
    assert redwood.cores_per_node == 32


def test_scarf_preset_lists_the_default_partitions_nodes() -> None:
    scarf = next(
        config for config in load_cluster_configs(_FakeSettings()) if config.name == "SCARF"
    )

    assert scarf.node_groups == _SCARF_NODE_GROUPS
    assert scarf.cores_per_node == 64


def test_cluster_setup_roundtrips_node_groups() -> None:
    settings = _FakeSettings()
    groups = (
        ClusterNodeGroup(count=4, processes=128),
        ClusterNodeGroup(count=2, processes=64, memory_gb=257.5),
    )
    save_cluster_configs(settings, [_psi_profile(node_groups=groups)])

    assert load_cluster_config(settings, "PSI").node_groups == groups
    # A memory that is not known is left out of the stored entry.
    assert json.loads(settings.value("clusters/PSI/node_groups")) == [
        {"count": 4, "processes": 128},
        {"count": 2, "processes": 64, "memory_gb": 257.5},
    ]


def test_slurm_profile_keeps_its_node_groups() -> None:
    settings = _FakeSettings()
    groups = (ClusterNodeGroup(count=388, processes=64, memory_gb=257.0),)
    save_cluster_configs(settings, [_psi_profile(queue_system="SLURM", node_groups=groups)])

    loaded = load_cluster_config(settings, "PSI")
    assert loaded.queue_system == "SLURM"
    assert loaded.node_groups == groups


def test_node_groups_saved_before_node_memory_load_unchanged() -> None:
    # A Redwood profile saved by a build whose node groups had no memory.
    settings = _FakeSettings()
    settings.setValue("clusters/names", ["Redwood"])
    settings.setValue("clusters/Redwood/hostname", "glamdring.physics.ox.ac.uk")
    settings.setValue("clusters/Redwood/queue_system", "ADDQUEUE")
    settings.setValue(
        "clusters/Redwood/node_groups",
        '[{"count": 19, "processes": 32}, {"count": 28, "processes": 64}]',
    )

    config = load_cluster_config(settings, "Redwood")

    # Kept as saved, not replaced by the preset's newer figures.
    assert config.node_groups == (
        ClusterNodeGroup(count=19, processes=32),
        ClusterNodeGroup(count=28, processes=64),
    )
    save_cluster_configs(settings, [config])
    assert load_cluster_config(settings, "Redwood").node_groups == config.node_groups


@pytest.mark.parametrize("memory", ["", "lots", 0, -5, None, [1], {"gb": 1}, "inf", True])
def test_unusable_node_memory_reads_as_unknown(memory: object) -> None:
    settings = _FakeSettings()
    settings.setValue("clusters/names", ["custom"])
    settings.setValue("clusters/custom/hostname", "cluster.example")
    settings.setValue(
        "clusters/custom/node_groups",
        json.dumps([{"count": 2, "processes": 32, "memory_gb": memory}]),
    )

    assert load_cluster_config(settings, "custom").node_groups == (
        ClusterNodeGroup(count=2, processes=32),
    )


@pytest.mark.parametrize(
    ("name", "hostname", "expected"),
    [
        ("Redwood", "glamdring.physics.ox.ac.uk", _REDWOOD_NODE_GROUPS),
        ("redwood", "GLAMDRING.physics.ox.ac.uk", _REDWOOD_NODE_GROUPS),
        ("SCARF", "ui1.scarf.rl.ac.uk", _SCARF_NODE_GROUPS),
        ("Redwood", "other-site.example", ()),
        ("custom", "glamdring.physics.ox.ac.uk", ()),
    ],
)
def test_node_groups_default_to_the_preset_only_when_absent(
    name: str, hostname: str, expected: tuple[ClusterNodeGroup, ...]
) -> None:
    settings = _FakeSettings()
    settings.setValue("clusters/names", [name])
    settings.setValue(f"clusters/{name}/hostname", hostname)

    config = load_cluster_config(settings, name)

    assert config.node_groups == expected
    save_cluster_configs(settings, [replace(config, node_groups=())])
    # Once saved, an empty list stays empty rather than taking the preset again.
    assert load_cluster_config(settings, name).node_groups == ()


@pytest.mark.parametrize("stored", ["not json", '{"count": 2}', '[{"count": 0, "processes": 8}]'])
def test_cluster_setup_reads_unusable_node_groups_safely(stored: str) -> None:
    settings = _FakeSettings()
    settings.setValue("clusters/names", ["custom"])
    settings.setValue("clusters/custom/hostname", "cluster.example")
    settings.setValue("clusters/custom/node_groups", stored)

    assert load_cluster_config(settings, "custom").node_groups == ()


# ------------------------------------------------- built-in profile defaults


def _preset(name: str) -> ClusterConfig:
    return builtin_preset(name)


def _saved(config: ClusterConfig) -> ClusterConfig:
    """``config`` as saving and loading it gives it back."""

    settings = _FakeSettings()
    save_cluster_configs(settings, [config])
    loaded = load_cluster_config(settings, config.name)
    assert loaded is not None
    return loaded


def _differences(config: ClusterConfig) -> list[str]:
    return [difference.text() for difference in builtin_profile_differences(config)]


def test_every_cluster_config_field_is_a_cluster_property_or_a_user_setting() -> None:
    names = {field.name for field in fields(ClusterConfig)}

    assert CLUSTER_PROPERTY_FIELDS | USER_SETTING_FIELDS == names
    assert not CLUSTER_PROPERTY_FIELDS & USER_SETTING_FIELDS


@pytest.mark.parametrize("name", ["SCARF", "Redwood"])
def test_a_saved_built_in_profile_equal_to_its_preset_has_no_differences(name: str) -> None:
    preset = _preset(name)
    # User settings never count, however far they are from the preset's.
    mine = replace(
        preset,
        username="alice",
        jump_username="alice",
        auth_method="password" if preset.auth_method == "key" else "key",
        key_path="/home/alice/.ssh/id_ed25519",
        use_macos_keychain_passwords=True,
        default_working_directory="/scratch/alice",
        default_walltime="2-00:00:00",
        default_memory_gb=12.0,
        keyword_execution_mode="direct"
        if preset.keyword_execution_mode != "direct"
        else "scheduler",
    )

    assert builtin_profile_differences(_saved(mine)) == ()


def test_a_custom_profile_has_no_differences() -> None:
    custom = replace(_preset("SCARF"), name="SCARF old", cores_per_node=24, node_groups=())

    assert builtin_profile_differences(custom) == ()
    assert with_builtin_cluster_properties(custom) == custom


def test_an_old_saved_scarf_profile_lists_its_cores_and_missing_nodes() -> None:
    old = _saved(replace(_preset("SCARF"), cores_per_node=24, node_groups=(), username="alice"))

    assert _differences(old) == [
        "Cores per node: 24 (default 64)",
        "Node groups: none (default 2 groups with memory per node)",
    ]


def test_a_built_in_profile_is_found_by_its_name_in_any_case() -> None:
    old = replace(_preset("SCARF"), name="scarf", cores_per_node=24)

    assert builtin_cluster("scarf").name == "SCARF"
    assert _differences(old) == ["Cores per node: 24 (default 64)"]


def test_redwood_node_groups_without_memory_differ_from_the_preset() -> None:
    old = _saved(
        replace(
            _preset("Redwood"),
            node_groups=(
                ClusterNodeGroup(count=19, processes=32),
                ClusterNodeGroup(count=28, processes=64),
            ),
        )
    )

    assert _differences(old) == [
        "Node groups: 2 groups without memory per node (default 3 groups with memory per node)"
    ]


def test_node_groups_with_the_same_shape_but_other_figures_say_so() -> None:
    preset = _preset("SCARF")
    old = replace(
        preset,
        node_groups=tuple(replace(group, count=group.count + 1) for group in preset.node_groups),
    )

    assert _differences(old) == [
        "Node groups: 2 groups with memory per node "
        "(default 2 groups with memory per node, other figures)"
    ]


def test_connection_and_scheduler_properties_are_described_in_dialog_order() -> None:
    old = replace(
        _preset("Redwood"),
        hostname="old.example.org",
        port=2222,
        jump_hostname="",
        castep_executable="/opt/castep/castep.mpi",
        keyword_shell_init="module load castep",
        submit_command_path="",
        accounting_command_path="/usr/bin/sacct",
    )

    assert _differences(old) == [
        "Host name: old.example.org (default glamdring.physics.ox.ac.uk)",
        "Port: 2222 (default 22)",
        "Jump host name: none (default bastion.physics.ox.ac.uk)",
        "CASTEP executable: /opt/castep/castep.mpi (default /mnt/redwoodfs/muon/castep.mpi)",
        "Keyword shell init: module load castep (default none)",
        "Submit command path: not set (default /usr/local/shared/bin/addqueue)",
        "Accounting command path: /usr/bin/sacct (default /usr/local/shared/slurm/bin/sacct)",
    ]


def test_a_jump_host_turned_off_is_one_difference_and_its_fields_another() -> None:
    old = replace(_preset("Redwood"), jump_host_enabled=False, jump_hostname="")

    assert _differences(old) == [
        "Jump host: not used (default used)",
        "Jump host name: none (default bastion.physics.ox.ac.uk)",
    ]


def test_queue_list_differences_name_the_queues() -> None:
    redwood = _preset("Redwood")
    # The preset's single queue and the same queue listed are the same thing.
    listed = replace(redwood, queues=(ClusterQueue(name="redwood"),))
    extra = replace(redwood, queues=(ClusterQueue(name="redwood"), ClusterQueue(name="short")))
    overridden = replace(redwood, queues=(ClusterQueue(name="redwood", max_walltime="2:00:00"),))
    moved = replace(
        redwood,
        default_queue_name="short",
        queues=(ClusterQueue(name="redwood"), ClusterQueue(name="short")),
    )

    assert _differences(listed) == []
    assert _differences(extra) == ["Queues: redwood, short (default redwood)"]
    assert _differences(overridden) == ["Queues: redwood, with other settings (default redwood)"]
    assert _differences(moved) == [
        "Default queue: short (default redwood)",
        "Queues: redwood, short (default redwood)",
    ]


def test_template_differences_are_described_by_name() -> None:
    scarf = _preset("SCARF")

    # No template set falls back to the same built-in the preset names.
    assert _differences(replace(scarf, template_script_path="")) == []
    assert _differences(
        replace(scarf, template_script_text="#!/bin/bash\n{{castep_command}}\n")
    ) == ["Template script: Custom template (default Built-in SCARF template)"]
    assert _differences(replace(scarf, template_script_path="/home/alice/jobs/slurm.sh")) == [
        "Template script: slurm.sh (default Built-in SCARF template)"
    ]


def test_updating_replaces_only_the_cluster_properties() -> None:
    preset = _preset("Redwood")
    old = replace(
        preset,
        hostname="old.example.org",
        port=2222,
        jump_host_enabled=False,
        jump_hostname="old-gateway.example.org",
        jump_port=2200,
        queue_system="SLURM",
        cores_per_node=24,
        node_groups=(ClusterNodeGroup(count=19, processes=32),),
        submit_command_path="",
        queue_check_command_path="",
        cancel_command_path="",
        accounting_command_path="",
        castep_executable="castep.mpi",
        template_script_path="/home/alice/jobs/slurm.sh",
        template_script_text="#!/bin/bash\n",
        keyword_shell_init="module load castep",
        default_queue_name="short",
        queues=(ClusterQueue(name="short"),),
        username="alice",
        auth_method="key",
        key_path="/home/alice/.ssh/id_ed25519",
        jump_username="alice2",
        jump_auth_method="key",
        jump_key_path="/home/alice/.ssh/gateway",
        use_macos_keychain_passwords=True,
        default_working_directory="/scratch/alice",
        default_walltime="2:00:00",
        default_memory_gb=12.0,
        default_mem_per_cpu_gb=3.0,
        keyword_execution_mode="scheduler",
    )
    assert all(getattr(old, name) != getattr(preset, name) for name in CLUSTER_PROPERTY_FIELDS)

    updated = with_builtin_cluster_properties(old)

    for name in CLUSTER_PROPERTY_FIELDS:
        assert getattr(updated, name) == getattr(preset, name), name
    # SLURM to addqueue: the per-CPU request's amount becomes the per-core default.
    for name in USER_SETTING_FIELDS - {"default_memory_gb"}:
        assert getattr(updated, name) == getattr(old, name), name
    assert updated.default_memory_gb == old.default_mem_per_cpu_gb
    assert builtin_profile_differences(updated) == ()


def test_updating_an_addqueue_profile_keeps_its_unused_template() -> None:
    # addqueue submits without a script: the template is neither compared nor replaced.
    old = replace(
        _preset("Redwood"), cores_per_node=16, template_script_text="#!/bin/bash\n{{castep}}\n"
    )

    assert _differences(old) == ["Cores per node: 16 (default 32)"]
    assert with_builtin_cluster_properties(old).template_script_text == old.template_script_text


def test_an_invalid_queue_or_node_cell_still_counts_as_a_difference() -> None:
    redwood = _preset("Redwood")
    # A cell the dialog could not read reaches the comparison as 0.
    bad_queue = replace(redwood, queues=(ClusterQueue(name="redwood", cores_per_node=0),))
    bad_nodes = replace(redwood, node_groups=(*redwood.node_groups[:2], ClusterNodeGroup(0, 64)))

    assert _differences(bad_queue) == ["Queues: redwood, with other settings (default redwood)"]
    assert [line.split(":")[0] for line in _differences(bad_nodes)] == ["Node groups"]


def test_a_long_value_is_cut_short_in_its_difference() -> None:
    init = "module purge && module load CASTEP/26.1.1-foss-2025a OpenMPI/5.0 && export OMP=1"
    [line] = _differences(replace(_preset("SCARF"), keyword_shell_init=init))

    saved = line.removeprefix("Keyword shell init: ").split(" (default ")[0]
    assert saved.endswith("…") and len(saved) == 48


def test_an_unused_queue_template_is_neither_compared_nor_dropped() -> None:
    redwood = _preset("Redwood")
    old = replace(
        redwood,
        cores_per_node=16,
        queues=(ClusterQueue(name="redwood", template_script_text="#!/bin/bash\n"),),
    )

    assert _differences(old) == ["Cores per node: 16 (default 32)"]
    updated = with_builtin_cluster_properties(old)
    assert [queue.template_script_text for queue in updated.queues] == ["#!/bin/bash\n"]
    assert updated.default_queue_name == "redwood"


def test_unused_jump_host_details_are_neither_compared_nor_dropped() -> None:
    old = replace(
        _preset("SCARF"), cores_per_node=24, jump_hostname="gateway.example.org", jump_port=2200
    )

    assert _differences(old) == ["Cores per node: 24 (default 64)"]
    updated = with_builtin_cluster_properties(old)
    assert (updated.jump_hostname, updated.jump_port) == ("gateway.example.org", 2200)


@pytest.mark.parametrize(
    ("name", "queue_system", "memory", "expected"),
    [
        # A SLURM per-CPU request becomes addqueue's per-core default.
        ("Redwood", "SLURM", {"default_mem_per_cpu_gb": 20.0}, {"default_memory_gb": 20.0}),
        # An addqueue per-core default becomes SLURM's per-CPU request.
        ("SCARF", "ADDQUEUE", {"default_memory_gb": 9.0}, {"default_mem_per_cpu_gb": 9.0}),
    ],
)
def test_a_changed_queue_system_keeps_the_memory_amount(
    name: str, queue_system: str, memory: dict, expected: dict
) -> None:
    old = replace(_preset(name), queue_system=queue_system, **memory)

    updated = with_builtin_cluster_properties(old)

    assert updated.queue_system == _preset(name).queue_system
    saved = _saved(updated)
    for field_name, value in expected.items():
        assert getattr(saved, field_name) == value


def test_a_long_queue_list_is_cut_short() -> None:
    names = [f"partition-with-a-long-name-{index}" for index in range(4)]
    old = replace(_preset("SCARF"), queues=tuple(ClusterQueue(name=name) for name in names))

    [line] = [line for line in _differences(old) if line.startswith("Queues: ")]
    assert line.startswith("Queues: partition-with-a-long-name-0")
    assert "…" in line and len(line) < 100


def test_the_content_an_update_discards_is_named_only_when_present() -> None:
    scarf = _preset("SCARF")
    redwood = _preset("Redwood")

    assert content_lost_by_update(replace(scarf, cores_per_node=24)) == ""
    assert content_lost_by_update(replace(scarf, name="Mine", template_script_text="x\n")) == ""
    assert (
        content_lost_by_update(replace(scarf, template_script_path="/home/alice/jobs/slurm.sh"))
        == "This removes the template file /home/alice/jobs/slurm.sh."
    )
    assert (
        content_lost_by_update(
            replace(redwood, queues=(ClusterQueue(name="redwood"), ClusterQueue(name="extra")))
        )
        == "This removes the queue 'extra'."
    )
    assert (
        content_lost_by_update(replace(redwood, castep_executable="castep.mpi"))
        == "This replaces the CASTEP executable castep.mpi."
    )
    # addqueue uses no template, so an unused one is neither listed nor removed.
    assert content_lost_by_update(replace(redwood, template_script_text="x\n")) == ""


def test_a_memory_request_moves_only_with_the_queue_system() -> None:
    redwood = _preset("Redwood")
    scarf = _preset("SCARF")

    assert moved_memory_request(replace(redwood, cores_per_node=16)) is None
    assert moved_memory_request(
        replace(redwood, queue_system="SLURM", default_mem_per_cpu_gb=5.25)
    ) == (5.25, "ADDQUEUE")
    assert moved_memory_request(replace(redwood, queue_system="SLURM")) is None
    assert moved_memory_request(replace(scarf, queue_system="ADDQUEUE", default_memory_gb=9.0)) == (
        9.0,
        "SLURM",
    )
    # No request: the SLURM profile the update makes requests none either.
    updated = with_builtin_cluster_properties(
        replace(scarf, queue_system="ADDQUEUE", default_memory_gb=None, default_mem_per_cpu_gb=3.0)
    )
    assert updated.default_mem_per_cpu_gb is None
    assert updated.default_walltime == scarf.default_walltime


def test_a_queue_template_the_update_drops_is_named() -> None:
    old = replace(
        _preset("SCARF"),
        default_queue_name="scarf",
        queues=(ClusterQueue(name="scarf", template_script_text="#!/bin/bash\n"),),
    )
    # The preset's single default queue is not 'scarf', so this queue is extra.
    assert "the queue 'scarf'" in content_lost_by_update(old)

    redwood = replace(
        _preset("Redwood"),
        queue_system="SLURM",
        queues=(ClusterQueue(name="redwood", template_script_text="#!/bin/bash\n"),),
    )
    assert "the template of the queue 'redwood'" in content_lost_by_update(redwood)
