"""Tests for cluster submission dialog."""

from __future__ import annotations

from dataclasses import replace
import sys

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QTextDocumentFragment
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFormLayout, QLabel

import mufinder.app.cluster_submission_dialog as dialog_module
import mufinder.services.keychain as keychain_module
from mufinder.app.cluster_submission_dialog import ClusterSubmissionDialog
from mufinder.app.text_editing import install_text_editing_shortcuts
from mufinder.app.workflow_submission import job_confirmation_label
from tests.support.jobs import make_job
from mufinder.domain.cluster import ClusterSubmissionConfig, ClusterConfig, ClusterNodeGroup
from mufinder.services.kpoint_parallelism import InitialKpoints
from mufinder.services.ssh_client import SSHCredentials
from tests.support.qt import open_and_take_focus, press_key


def _configs() -> list[ClusterConfig]:
    return [
        ClusterConfig(
            name="alpha",
            hostname="alpha.example",
            username="alice",
            auth_method="key",
            key_path="/keys/alice",
            default_working_directory="/work/alice",
            queue_system="slurm",
            cores_per_node=64,
            default_walltime="02:00:00",
            template_script_path="/templates/alpha.sh",
        ),
        ClusterConfig(
            name="beta",
            hostname="beta.example",
            username="bob",
            auth_method="password",
            key_path="",
            default_working_directory="/scratch/bob",
            queue_system="slurm",
            cores_per_node=32,
            default_walltime="01:00:00",
            template_script_path="/templates/beta.sh",
        ),
        ClusterConfig(
            name="redwood",
            hostname="glamdring.physics.ox.ac.uk",
            username="charlie",
            auth_method="key",
            key_path="",
            default_working_directory="/mnt/redwoodfs/charlie",
            queue_system="addqueue",
            cores_per_node=32,
            default_walltime="",
            template_script_path="",
            default_queue_name="redwood",
            default_memory_gb=7.5,
            castep_executable="/mnt/redwoodfs/muon/castep.mpi",
        ),
    ]


def _jump_password_config() -> ClusterConfig:
    return ClusterConfig(
        name="Redwood",
        hostname="glamdring.physics.ox.ac.uk",
        username="glam-user",
        auth_method="password",
        default_working_directory="/mnt/redwoodfs/glam-user",
        queue_system="addqueue",
        cores_per_node=24,
        default_walltime="",
        template_script_path="",
        jump_host_enabled=True,
        jump_hostname="bastion.physics.ox.ac.uk",
        jump_username="physics-user",
        jump_auth_method="password",
    )


def _keychain_password_config() -> ClusterConfig:
    return replace(_jump_password_config(), use_macos_keychain_passwords=True)


def test_cluster_submission_dialog_populates_defaults(qapp) -> None:
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=_configs())

    config = dialog.config()

    assert config.cluster_name == "alpha"
    assert config.working_directory == "/work/alice"
    assert config.username == "alice"
    assert config.num_processes == 64
    assert config.walltime == "02:00:00"
    dialog.close()


def test_cluster_submission_dialog_switches_cluster_defaults(qapp) -> None:
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=_configs())

    dialog._cluster_combo.setCurrentText("beta")
    config = dialog.config()

    assert config.cluster_name == "beta"
    assert config.working_directory == "/scratch/bob"
    assert config.username == "bob"
    assert config.num_processes == 32
    assert dialog._password_edit.isHidden() is False
    dialog.close()


def test_cluster_submission_dialog_shows_jump_host_credentials(qapp) -> None:
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"], cluster_configs=[_jump_password_config()]
    )

    assert dialog._jump_secret_edit.isHidden() is False
    assert dialog._target_secret_label.text() == "Redwood password"
    assert dialog._jump_secret_label.text() == "Physics password"
    assert "Physics password" in dialog._auth_hint.text()
    assert "above" in dialog._auth_hint.text()
    assert "below" not in dialog._auth_hint.text()

    dialog._target_secret_edit.setText("glam-secret")
    dialog._jump_secret_edit.setText("physics-secret")

    credentials = dialog.credentials()
    assert credentials.target_secret == "glam-secret"
    assert credentials.jump_secret == "physics-secret"
    dialog.close()


def test_cluster_submission_dialog_validates_jump_host_password_first(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"], cluster_configs=[_jump_password_config()]
    )

    warnings: list[str] = []
    monkeypatch.setattr(
        dialog_module.QMessageBox,
        "warning",
        lambda _parent, title, _message: warnings.append(title),
    )

    dialog._accept_if_valid()
    assert warnings[-1] == "Missing jump host password"

    dialog._jump_secret_edit.setText("physics-secret")
    dialog._accept_if_valid()
    assert warnings[-1] == "Missing cluster password"
    dialog.close()


def test_cluster_submission_dialog_keychain_mode_hides_manual_credentials(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(keychain_module.sys, "platform", "darwin")
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"], cluster_configs=[_keychain_password_config()]
    )

    monkeypatch.setattr(
        dialog_module,
        "resolve_cluster_credentials",
        lambda *_args, **_kwargs: SSHCredentials(
            target_secret="glam-secret", jump_secret="physics-secret"
        ),
    )
    accepted: list[bool] = []
    monkeypatch.setattr(dialog, "accept", lambda: accepted.append(True))

    assert dialog._target_secret_edit.isHidden() is True
    assert dialog._jump_secret_edit.isHidden() is True
    assert "macOS Keychain passwords are enabled" in dialog._auth_hint.text()

    dialog._accept_if_valid()

    assert accepted == [True]
    assert dialog.credentials() == SSHCredentials(
        target_secret="glam-secret", jump_secret="physics-secret"
    )
    dialog.close()


def test_cluster_submission_dialog_keyring_mode_names_linux_store(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(keychain_module.sys, "platform", "linux")
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"], cluster_configs=[_keychain_password_config()]
    )

    assert dialog._target_secret_edit.isHidden() is True
    assert dialog._jump_secret_edit.isHidden() is True
    assert "System keyring passwords are enabled" in dialog._auth_hint.text()
    assert "from the keyring" in dialog._auth_hint.text()
    dialog.close()


def test_cluster_resubmission_shows_the_charge_beside_the_site(qapp):
    job = make_job("Site <b>A</b> & B")
    dialog = ClusterSubmissionDialog(
        job_labels=[job.label],
        charge_summary=job_confirmation_label(job, {job.id: "muonium"}),
        cluster_configs=_configs(),
    )
    assert dialog._summary_label.textFormat() == Qt.TextFormat.RichText
    visible = QTextDocumentFragment.fromHtml(dialog._summary_label.text()).toPlainText()
    assert "Mu Site <b>A</b> & B (muonium)" in " ".join(visible.split())
    dialog.close()


def test_cluster_submission_dialog_compacts_large_job_summary(qapp) -> None:
    job_labels = [f"cutoff_convergence_ecut_{index}" for index in range(12)]

    dialog = ClusterSubmissionDialog(
        job_labels=job_labels, cluster_configs=[_jump_password_config()]
    )

    summary = dialog._summary_label.text()
    assert "12 jobs" in summary
    assert "cutoff_convergence_ecut_0" in summary
    assert "cutoff_convergence_ecut_3" in summary
    assert "cutoff_convergence_ecut_4" not in summary
    assert "and 8 more" in summary
    dialog.close()


@pytest.mark.parametrize(("count", "text"), [(1, "Submit 1 job"), (6, "Submit 6 jobs")])
def test_cluster_submission_dialog_accept_button_names_the_submission(
    qapp, count: int, text: str
) -> None:
    dialog = ClusterSubmissionDialog(
        job_labels=[f"job_{index}" for index in range(count)],
        cluster_configs=[_jump_password_config()],
    )

    submit = dialog._button_box.button(dialog_module.QDialogButtonBox.StandardButton.Ok)
    assert submit.text() == text
    assert [box.title() for box in dialog.findChildren(dialog_module.QGroupBox)] == [
        "Submission settings"
    ]
    dialog.close()


def test_cluster_submission_dialog_password_auth_hint_has_vertical_headroom(qapp) -> None:
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=_configs())

    dialog._cluster_combo.setCurrentText("beta")

    assert "Password authentication is enabled" in dialog._auth_hint.text()
    assert bool(dialog._auth_hint.alignment() & dialog_module.Qt.AlignTop)
    assert dialog._auth_hint.minimumHeight() >= dialog._auth_hint.fontMetrics().lineSpacing() + 6
    assert dialog._auth_hint.sizeHint().height() >= dialog._auth_hint.fontMetrics().lineSpacing()
    dialog.close()


def test_cluster_submission_dialog_auth_hint_reserves_wrapped_keychain_height(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(keychain_module.sys, "platform", "darwin")
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"], cluster_configs=[_keychain_password_config()]
    )

    dialog._auth_hint.setFixedWidth(320)
    dialog._set_auth_hint_text(dialog._auth_hint.text())

    assert dialog._auth_hint.minimumHeight() >= dialog._auth_hint.sizeHint().height()
    assert dialog._auth_hint.minimumHeight() > dialog._auth_hint.fontMetrics().lineSpacing() + 6
    dialog.close()


def test_cluster_submission_dialog_default_cluster_name(qapp) -> None:
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"],
        cluster_configs=_configs(),
        default_cluster_name="beta",
    )

    assert dialog.selected_cluster_name() == "beta"
    dialog.close()


def test_cluster_submission_dialog_applies_initial_config_for_matching_cluster(qapp) -> None:
    initial = ClusterSubmissionConfig(
        cluster_name="redwood",
        working_directory="/mnt/redwoodfs/custom/project_a",
        username="charlie",
        num_processes=24,
        walltime="",
        queue_name="redwood-priority",
        memory_gb=12.0,
        comment="night-run",
    )

    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"],
        cluster_configs=_configs(),
        initial_config=initial,
    )

    config = dialog.config()
    assert dialog.selected_cluster_name() == "redwood"
    assert config.working_directory == "/mnt/redwoodfs/custom/project_a"
    assert config.username == "charlie"
    assert config.num_processes == 24
    assert config.queue_name == "redwood-priority"
    assert config.memory_gb == 12.0
    assert config.comment == "night-run"
    dialog.close()


def test_cluster_submission_dialog_does_not_apply_initial_config_to_other_cluster(qapp) -> None:
    initial = ClusterSubmissionConfig(
        cluster_name="redwood",
        working_directory="/mnt/redwoodfs/custom/project_a",
        username="charlie",
        num_processes=24,
        walltime="",
        queue_name="redwood-priority",
        memory_gb=12.0,
        comment="night-run",
    )

    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"],
        cluster_configs=_configs(),
        default_cluster_name="alpha",
        initial_config=initial,
    )

    config = dialog.config()
    assert dialog.selected_cluster_name() == "alpha"
    assert config.working_directory == "/work/alice"
    assert config.username == "alice"
    assert config.num_processes == 64
    assert config.walltime == "02:00:00"
    dialog.close()


def test_cluster_submission_dialog_has_no_job_name_prefix_field(qapp) -> None:
    # The scheduler names each job after its CASTEP seed, so the dialog asks for
    # no prefix and its config carries none.
    dialog = ClusterSubmissionDialog(
        job_labels=["quantum_phonon_site_1"],
        cluster_configs=_configs(),
        workflow_type="quantum_corrections",
    )

    labels = [label.text() for label in dialog.findChildren(QLabel)]
    assert "Job name prefix" not in labels
    assert "Processor cores per job" in labels
    assert not hasattr(dialog.config(), "job_name_prefix")
    dialog.close()


def test_cluster_submission_dialog_builds_project_workflow_workdir(qapp) -> None:
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"],
        cluster_configs=_configs(),
        project_name="My Project",
        workflow_type="convergence_cutoff",
    )

    assert dialog.config().working_directory == "/work/alice/My_Project/convergence_cutoff"
    dialog.close()


def test_cluster_submission_dialog_builds_pristine_relaxation_workdir(qapp) -> None:
    dialog = ClusterSubmissionDialog(
        job_labels=["relax_1"],
        cluster_configs=_configs(),
        project_name="My Project",
        workflow_type="pristine_relaxation",
    )

    config = dialog.config()

    assert config.working_directory == "/work/alice/My_Project/pristine_relaxation"
    dialog.close()


def test_cluster_submission_dialog_builds_uep_workdir(qapp) -> None:
    dialog = ClusterSubmissionDialog(
        job_labels=["uep_1"],
        cluster_configs=_configs(),
        project_name="My Project",
        workflow_type="uep",
    )

    config = dialog.config()

    assert config.working_directory == "/work/alice/My_Project/uep"
    dialog.close()


def test_cluster_submission_dialog_preserves_nested_muon_workdir(qapp) -> None:
    dialog = ClusterSubmissionDialog(
        job_labels=["Random Site 1"],
        cluster_configs=_configs(),
        project_name="My Project",
        workflow_type="muon_relaxation/positivemuon",
    )

    config = dialog.config()

    assert config.working_directory == "/work/alice/My_Project/muon_relaxation/positivemuon"
    dialog.close()


def test_cluster_submission_dialog_key_auth_allows_blank_passphrase(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=_configs())

    accepted: list[bool] = []
    monkeypatch.setattr(dialog, "accept", lambda: accepted.append(True))

    dialog._cluster_combo.setCurrentText("alpha")
    dialog._password_edit.setText("")
    dialog._accept_if_valid()

    assert accepted == [True]
    dialog.close()


def test_cluster_submission_dialog_validation_warns_for_missing_fields(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=_configs())

    warnings: list[str] = []
    monkeypatch.setattr(
        dialog_module.QMessageBox,
        "warning",
        lambda _parent, title, _message: warnings.append(title),
    )

    dialog._working_directory_edit.setText("")
    dialog._accept_if_valid()
    assert warnings[-1] == "Missing working directory"

    dialog._working_directory_edit.setText("/work/alice")
    dialog._walltime_edit.setText("")
    dialog._accept_if_valid()
    assert warnings[-1] == "Missing walltime"

    dialog._cluster_combo.setCurrentText("beta")
    dialog._password_edit.setText("")
    dialog._accept_if_valid()
    assert warnings[-1] == "Missing cluster password"
    dialog.close()


def test_cluster_submission_dialog_active_connection_hides_password_and_accepts(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"],
        cluster_configs=_configs(),
        default_cluster_name="beta",
        connected_cluster_name="beta",
        connected_username="bob",
    )

    accepted: list[bool] = []
    monkeypatch.setattr(dialog, "accept", lambda: accepted.append(True))

    assert dialog._password_edit.isVisible() is False
    dialog._accept_if_valid()

    assert accepted == [True]
    dialog.close()


def test_cluster_submission_dialog_addqueue_defaults_and_optional_walltime(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=_configs())
    dialog._cluster_combo.setCurrentText("redwood")
    dialog._walltime_edit.setText("")
    dialog._comment_edit.setText("overnight")

    accepted: list[bool] = []
    monkeypatch.setattr(dialog, "accept", lambda: accepted.append(True))
    dialog._accept_if_valid()

    config = dialog.config()
    assert accepted == [True]
    assert config.queue_name == "redwood"
    assert config.memory_gb == 7.5
    assert config.comment == "overnight"
    assert dialog._queue_combo.isHidden() is False
    dialog.close()


def test_cluster_submission_dialog_requests_no_memory_by_default(qapp) -> None:
    # Unchecked by default so an upgrade never silently changes a generated
    # batch script that used to carry no memory directive.
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=_configs())

    assert dialog._mem_per_cpu_check.isChecked() is False
    assert dialog._mem_per_cpu_edit.isEnabled() is False
    assert dialog.config().mem_per_cpu_gb is None
    dialog.close()


def test_cluster_submission_dialog_reports_enabled_mem_per_cpu(qapp) -> None:
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=_configs())

    dialog._mem_per_cpu_check.setChecked(True)
    dialog._mem_per_cpu_edit.setValue(6.0)

    assert dialog._mem_per_cpu_edit.isEnabled() is True
    assert dialog.config().mem_per_cpu_gb == 6.0
    dialog.close()


def test_cluster_submission_dialog_mem_per_cpu_is_hidden_for_addqueue(qapp) -> None:
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=_configs())

    assert dialog._mem_per_cpu_check.isHidden() is False

    dialog._cluster_combo.setCurrentText("redwood")

    assert dialog._mem_per_cpu_check.isHidden() is True
    assert dialog._mem_per_cpu_edit.isHidden() is True
    dialog.close()


def test_cluster_submission_dialog_drops_mem_per_cpu_for_addqueue(qapp) -> None:
    # addqueue takes memory through its own -m argument, so even a stale checked
    # state must not leak a per-CPU request into an addqueue submission.
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=_configs())
    dialog._mem_per_cpu_check.setChecked(True)
    dialog._mem_per_cpu_edit.setValue(6.0)

    dialog._cluster_combo.setCurrentText("redwood")
    dialog._mem_per_cpu_check.setChecked(True)

    assert dialog.config().mem_per_cpu_gb is None
    assert dialog.config().memory_gb == 7.5
    dialog.close()


def test_cluster_submission_dialog_seeds_mem_per_cpu_from_cluster_default(qapp) -> None:
    configs = list(_configs())
    configs[0] = replace(configs[0], default_mem_per_cpu_gb=8.0)

    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=configs)

    assert dialog._mem_per_cpu_check.isChecked() is True
    assert dialog._mem_per_cpu_edit.isEnabled() is True
    assert dialog.config().mem_per_cpu_gb == 8.0
    dialog.close()


def test_cluster_submission_dialog_restores_mem_per_cpu_from_initial_config(qapp) -> None:
    initial = ClusterSubmissionConfig(
        cluster_name="alpha",
        working_directory="/work/alice/project_a",
        username="alice",
        num_processes=144,
        walltime="12:00:00",
        mem_per_cpu_gb=6.0,
    )

    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"],
        cluster_configs=_configs(),
        initial_config=initial,
    )

    assert dialog._mem_per_cpu_check.isChecked() is True
    assert dialog.config().mem_per_cpu_gb == 6.0
    dialog.close()


def test_cluster_submission_dialog_clears_mem_per_cpu_when_switching_clusters(qapp) -> None:
    configs = list(_configs())
    configs[0] = replace(configs[0], default_mem_per_cpu_gb=8.0)
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=configs)

    dialog._cluster_combo.setCurrentText("beta")

    assert dialog._mem_per_cpu_check.isChecked() is False
    assert dialog.config().mem_per_cpu_gb is None
    dialog.close()


def test_cluster_dialog_blocks_when_farms_exceed_processes(qapp) -> None:
    dialog = ClusterSubmissionDialog(
        job_labels=["barrier_siteA_to_siteB_neb"],
        cluster_configs=_configs(),
        farm_counts={"barrier_siteA_to_siteB_neb": 6},
    )
    dialog._num_processes_spin.setValue(4)

    ok_button = dialog._button_box.button(dialog_module.QDialogButtonBox.StandardButton.Ok)
    assert ok_button.isEnabled() is False
    assert "at least 6" in dialog._cores_issue.text()
    assert dialog._cores_issue.objectName() == "errorText"
    assert (
        _form_row(dialog, dialog._cores_issue) == _form_row(dialog, dialog._num_processes_spin) + 1
    )

    dialog._num_processes_spin.setValue(12)
    assert ok_button.isEnabled() is True
    assert dialog._cores_issue.text() == ""
    assert dialog._cores_issue.isHidden()
    dialog.close()


def test_cluster_dialog_warns_on_uneven_farm_division(qapp) -> None:
    dialog = ClusterSubmissionDialog(
        job_labels=["barrier_siteA_to_siteB_neb"],
        cluster_configs=_configs(),
        farm_counts={"barrier_siteA_to_siteB_neb": 5},
    )
    dialog._num_processes_spin.setValue(12)

    ok_button = dialog._button_box.button(dialog_module.QDialogButtonBox.StandardButton.Ok)
    assert ok_button.isEnabled() is True
    assert "An equal split would leave at least 2 ranks unassigned." in dialog._farm_warning.text()
    assert dialog._farm_warning.objectName() == "warningText"
    assert dialog._cores_issue.isHidden()
    dialog.close()


def _psi_config(**overrides) -> ClusterConfig:  # noqa: ANN003
    from mufinder.domain.cluster import ClusterQueue

    values = dict(
        name="PSI",
        hostname="login.psi.example",
        username="dana",
        default_working_directory="/data/dana",
        queue_system="slurm",
        cores_per_node=44,
        default_walltime="01:00:00",
        template_script_path="/templates/psi.sh",
        default_mem_per_cpu_gb=4.0,
        default_queue_name="daily",
        queues=(
            ClusterQueue(name="hourly", default_walltime="00:59:00", max_walltime="01:00:00"),
            ClusterQueue(
                name="daily",
                default_walltime="12:00:00",
                max_walltime="1-00:00:00",
                cores_per_node=88,
                default_mem_per_cpu_gb=8.0,
            ),
            ClusterQueue(name="general"),
        ),
    )
    values.update(overrides)
    return ClusterConfig(**values)


def _queue_items(dialog: ClusterSubmissionDialog) -> list[str]:
    return [dialog._queue_combo.itemText(index) for index in range(dialog._queue_combo.count())]


def test_slurm_submission_offers_the_profile_queues_and_starts_on_the_default(qapp) -> None:
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=[_psi_config()])

    assert dialog._queue_combo.isHidden() is False
    assert _queue_items(dialog) == ["daily", "hourly", "general"]
    config = dialog.config()
    assert config.queue_name == "daily"
    assert (config.walltime, config.num_processes, config.mem_per_cpu_gb) == ("12:00:00", 88, 8.0)
    assert dialog._queue_hint.text() == "Maximum walltime on this queue: 1-00:00:00."
    dialog.close()


def test_picking_a_queue_applies_its_defaults(qapp) -> None:
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=[_psi_config()])

    dialog._queue_combo.setCurrentIndex(_queue_items(dialog).index("general"))
    dialog._queue_combo.activated.emit(dialog._queue_combo.currentIndex())

    config = dialog.config()
    assert config.queue_name == "general"
    # "general" overrides nothing, so the profile values apply.
    assert (config.walltime, config.num_processes, config.mem_per_cpu_gb) == ("01:00:00", 44, 4.0)
    assert dialog._queue_hint.isHidden() is True
    dialog.close()


def test_typed_queue_name_is_submitted_as_is(qapp, monkeypatch: pytest.MonkeyPatch) -> None:
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=[_psi_config()])
    accepted: list[bool] = []
    monkeypatch.setattr(dialog, "accept", lambda: accepted.append(True))

    dialog._queue_combo.setEditText("debug")
    dialog._accept_if_valid()

    assert accepted == [True]
    assert dialog.config().queue_name == "debug"
    dialog.close()


def test_slurm_submission_restores_the_last_used_queue(qapp) -> None:
    initial = ClusterSubmissionConfig(
        cluster_name="PSI",
        working_directory="/data/dana/project",
        username="dana",
        num_processes=22,
        walltime="00:30:00",
        queue_name="hourly",
        mem_per_cpu_gb=2.0,
    )

    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"], cluster_configs=[_psi_config()], initial_config=initial
    )

    config = dialog.config()
    assert config.queue_name == "hourly"
    assert (config.walltime, config.num_processes, config.mem_per_cpu_gb) == ("00:30:00", 22, 2.0)
    assert dialog._queue_hint.text() == "Maximum walltime on this queue: 01:00:00."
    dialog.close()


def test_submission_blocks_a_walltime_beyond_the_queue_maximum_inline(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"], cluster_configs=[_psi_config()], edit_cluster=lambda *_: []
    )
    monkeypatch.setattr(
        dialog_module.QMessageBox, "warning", lambda *_args: pytest.fail("message box")
    )
    monkeypatch.setattr(dialog, "accept", lambda: pytest.fail("accepted"))

    dialog._walltime_edit.setText("2-00:00:00")

    # The maximum is a profile value, so the block names it and where to correct it.
    assert dialog._walltime_issue.text() == (
        "The walltime 2-00:00:00 is longer than the 1-00:00:00 maximum for queue 'daily'. "
        "Use Edit cluster… if the cluster profile is out of date."
    )
    assert dialog._walltime_issue.objectName() == "errorText"
    assert _form_row(dialog, dialog._walltime_issue) == _form_row(dialog, dialog._walltime_edit) + 1
    assert dialog._walltime_edit.accessibleDescription() == dialog._walltime_issue.text()
    assert not _ok_enabled(dialog)
    dialog._accept_if_valid()

    dialog._walltime_edit.setText("1-00:00:00")
    assert dialog._walltime_issue.isHidden()
    assert _ok_enabled(dialog)
    dialog.close()


def test_walltime_block_follows_the_queue(qapp) -> None:
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=[_psi_config()])
    dialog._walltime_edit.setText("12:00:00")

    dialog._queue_combo.setEditText("hourly")
    assert "01:00:00 maximum for queue 'hourly'" in dialog._walltime_issue.text()
    # Without Edit cluster the block points to the setup menu instead.
    assert dialog._walltime_issue.text().endswith(
        "Correct the cluster profile in Setup > HPC clusters if it is out of date."
    )
    assert not _ok_enabled(dialog)

    dialog._queue_combo.setEditText("general")
    assert dialog._walltime_issue.isHidden()
    assert _ok_enabled(dialog)
    dialog.close()


@pytest.mark.parametrize(
    ("walltime", "queue", "field", "text"),
    [
        (
            "soon",
            "daily",
            "_walltime_issue",
            "'soon' is not a walltime. Use HH:MM:SS, or D-HH:MM:SS for days.",
        ),
        (
            "01:00:00",
            "a b",
            "_queue_issue",
            "'a b' is not a queue name. Use letters, digits, '.', '_' and '-', "
            "with commas between several partitions.",
        ),
    ],
)
def test_submission_blocks_unreadable_walltime_or_queue_inline(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
    walltime: str,
    queue: str,
    field: str,
    text: str,
) -> None:
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=[_psi_config()])
    monkeypatch.setattr(
        dialog_module.QMessageBox, "warning", lambda *_args: pytest.fail("message box")
    )
    monkeypatch.setattr(dialog, "accept", lambda: pytest.fail("accepted"))

    dialog._queue_combo.setEditText(queue)
    dialog._walltime_edit.setText(walltime)

    # The user's own typing, not a profile value: no pointer to the profile.
    assert getattr(dialog, field).text() == text
    assert not getattr(dialog, field).isHidden()
    assert not _ok_enabled(dialog)
    dialog._accept_if_valid()
    dialog.close()


def test_queue_block_sits_under_the_queue_and_travels_with_it(qapp) -> None:
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=[_psi_config()])

    dialog._queue_combo.setEditText("a b")

    assert _form_row(dialog, dialog._queue_issue) == _form_row(dialog, dialog._queue_combo) + 1
    assert dialog._queue_issue.objectName() == "errorText"
    assert dialog._queue_combo.lineEdit().accessibleDescription() == dialog._queue_issue.text()
    dialog._queue_combo.setEditText("daily")
    assert dialog._queue_issue.isHidden()
    assert _ok_enabled(dialog)
    dialog.close()


def test_submission_hint_says_when_the_template_sets_the_partition(qapp, tmp_path) -> None:  # noqa: ANN001
    template = tmp_path / "fixed.sh"
    template.write_text(
        "#!/bin/bash\n#SBATCH --partition=fixed\n$castep_command\n", encoding="utf-8"
    )

    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"],
        cluster_configs=[_psi_config(template_script_path=str(template))],
    )

    assert "sets its own partition" in dialog._queue_warning.text()
    dialog.close()


@pytest.mark.parametrize(
    ("text", "hinted"),
    [
        ("#!/bin/bash\n#SBATCH --partition=fixed\n{{castep_command}}\n", True),
        ("#!/bin/bash\n#SBATCH -p {{queue}}\n{{castep_command}}\n", False),
    ],
)
def test_queue_hint_reads_the_template_text(qapp, text: str, hinted: bool) -> None:
    # A file naming a partition is ignored: the text wins over it.
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"],
        cluster_configs=[
            _psi_config(template_script_path="builtin:scarf-slurm", template_script_text=text)
        ],
    )

    assert ("sets its own partition" in dialog._queue_warning.text()) is hinted
    dialog.close()


def _form_row(dialog: ClusterSubmissionDialog, widget) -> int:  # noqa: ANN001
    row, _role = dialog._form.getWidgetPosition(widget)
    return row


def test_template_warnings_sit_under_their_own_fields(qapp) -> None:
    plain = "#!/bin/bash\n{{castep_command}}\n"
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"], cluster_configs=[_psi_config(template_script_text=plain)]
    )

    # The default queue requests memory, so both are unused.
    assert dialog._mem_per_cpu_check.isChecked()
    assert dialog._queue_warning.text() == "The job script template does not use the chosen queue."
    assert dialog._memory_warning.text() == (
        "The job script template does not use the memory request."
    )
    assert "does not use" not in dialog._queue_hint.text()
    # Under the queue's block row, which is hidden while there is no block.
    assert _form_row(dialog, dialog._queue_warning) == _form_row(dialog, dialog._queue_combo) + 2
    assert dialog._queue_issue.isHidden()
    assert (
        _form_row(dialog, dialog._memory_warning) == _form_row(dialog, dialog._mem_per_cpu_edit) + 1
    )
    for warning in (dialog._queue_warning, dialog._memory_warning):
        assert warning.objectName() == "warningText"
        assert warning.wordWrap()
    assert dialog._queue_combo.accessibleDescription() == dialog._queue_warning.text()
    # The editable combo's text field is what takes focus, so it carries the warning too.
    assert dialog._queue_combo.lineEdit().accessibleDescription() == dialog._queue_warning.text()
    assert dialog._mem_per_cpu_edit.accessibleDescription() == dialog._memory_warning.text()
    assert dialog._memory_warning.accessibleName() == "Memory per CPU warning"

    # Unticking memory hides only the memory warning.
    dialog._mem_per_cpu_check.setChecked(False)
    assert dialog._memory_warning.isHidden() and dialog._memory_warning.text() == ""
    assert not dialog._queue_warning.isHidden()
    assert dialog._mem_per_cpu_edit.accessibleDescription() == ""
    dialog._mem_per_cpu_check.setChecked(True)
    assert not dialog._memory_warning.isHidden()
    dialog.close()


def test_template_warnings_follow_the_cluster_and_queue(qapp) -> None:
    plain = "#!/bin/bash\n{{castep_command}}\n"
    uses = (
        "#!/bin/bash\n#SBATCH -p {{queue}}\n#SBATCH --mem-per-cpu={{mem_per_cpu}}\n"
        "{{castep_command}}\n"
    )
    ignoring = _psi_config(name="ignoring", template_script_text=plain)
    using = _psi_config(name="using", template_script_text=uses)
    redwood = replace(
        _psi_config(name="queued", template_script_text=plain), queue_system="addqueue"
    )
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"], cluster_configs=[ignoring, using, redwood]
    )
    assert not dialog._queue_warning.isHidden()

    dialog._cluster_combo.setCurrentText("using")
    assert dialog._queue_warning.isHidden() and dialog._memory_warning.isHidden()
    assert dialog._queue_combo.lineEdit().accessibleDescription() == ""

    # An addqueue cluster has no script, so neither warning shows.
    dialog._cluster_combo.setCurrentText("queued")
    assert dialog._queue_warning.isHidden() and dialog._memory_warning.isHidden()

    dialog._cluster_combo.setCurrentText("ignoring")
    assert not dialog._queue_warning.isHidden()
    # No queue chosen: the queue warning goes, the memory one stays.
    dialog._queue_combo.setEditText("")
    assert dialog._queue_warning.isHidden()
    assert not dialog._memory_warning.isHidden()
    dialog.close()


def test_both_warnings_and_a_wrapped_hint_fit_at_the_minimum_size(text_scale) -> None:  # noqa: ANN001
    plain = "#!/bin/bash\n{{castep_command}}\n"
    config = _psi_config(template_script_text=plain)
    config = replace(
        config,
        queues=tuple(
            replace(queue, max_walltime="7-00:00:00 (ask the cluster team for longer runs)")
            for queue in config.queues
        ),
    )
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=[config])

    _shown_at_minimum_size(dialog)

    for label in (dialog._queue_hint, dialog._queue_warning, dialog._memory_warning):
        assert label.isVisible(), label.accessibleName()
    assert dialog._queue_hint.height() > dialog._queue_hint.fontMetrics().lineSpacing() * 1.5
    _assert_laid_out_in_full(dialog)
    dialog.close()


@pytest.mark.parametrize(
    "text",
    [
        "#!/bin/bash\n#SBATCH -p {{queue}}\n#SBATCH --mem-per-cpu={{mem_per_cpu}}\n"
        "{{castep_command}}\n",
        "#!/bin/bash\n#SBATCH -p {{queue}}\n#SBATCH --mem=8G\n{{castep_command}}\n",
    ],
)
def test_queue_hint_is_quiet_when_the_template_text_uses_queue_and_memory(qapp, text: str) -> None:
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"], cluster_configs=[_psi_config(template_script_text=text)]
    )

    assert dialog._queue_warning.isHidden() and dialog._memory_warning.isHidden()
    dialog.close()


def test_profile_without_queues_submits_no_slurm_partition(qapp) -> None:
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"], cluster_configs=_configs(), default_cluster_name="alpha"
    )

    assert _queue_items(dialog) == []
    assert dialog.config().queue_name == ""
    dialog.close()


def test_entering_a_typed_queue_keeps_the_resources_set_by_hand(qapp) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=[_psi_config()])
    dialog._num_processes_spin.setValue(12)
    dialog._walltime_edit.setText("03:00:00")

    line_edit = dialog._queue_combo.lineEdit()
    line_edit.selectAll()
    QTest.keyClicks(line_edit, "debug")
    QTest.keyClick(line_edit, Qt.Key.Key_Return)

    config = dialog.config()
    assert config.queue_name == "debug"
    assert (config.num_processes, config.walltime, config.mem_per_cpu_gb) == (12, "03:00:00", 8.0)
    dialog.close()


def test_entering_a_listed_queue_name_applies_its_defaults(qapp) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=[_psi_config()])

    line_edit = dialog._queue_combo.lineEdit()
    line_edit.selectAll()
    QTest.keyClicks(line_edit, "hourly")
    QTest.keyClick(line_edit, Qt.Key.Key_Return)

    config = dialog.config()
    assert config.queue_name == "hourly"
    assert (config.num_processes, config.walltime) == (44, "00:59:00")
    dialog.close()


def _psi_dialog_typing_in_the_queue_box(qapp, text: str) -> ClusterSubmissionDialog:  # noqa: ANN001
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=[_psi_config()])
    dialog.show()
    dialog.activateWindow()
    QTest.qWaitForWindowActive(dialog)
    dialog._queue_combo.setFocus()
    qapp.processEvents()
    assert qapp.focusWidget() is dialog._queue_combo
    dialog._queue_combo.lineEdit().selectAll()
    QTest.keyClicks(qapp.focusWidget(), text)
    return dialog


_ENTER_KEYS = [
    pytest.param(Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier, id="return"),
    pytest.param(Qt.Key.Key_Enter, Qt.KeyboardModifier.NoModifier, id="enter"),
    pytest.param(Qt.Key.Key_Enter, Qt.KeyboardModifier.KeypadModifier, id="keypad-enter"),
]


@pytest.mark.parametrize(("key", "modifier"), _ENTER_KEYS)
def test_enter_in_the_queue_box_commits_the_name_and_keeps_the_dialog_open(
    qapp,
    key: Qt.Key,
    modifier: Qt.KeyboardModifier,
) -> None:
    dialog = _psi_dialog_typing_in_the_queue_box(qapp, "debug")
    dialog._num_processes_spin.setValue(12)
    dialog._walltime_edit.setText("03:00:00")

    press_key(key, modifier)

    assert dialog.isVisible() is True
    assert dialog.result() != dialog_module.QDialog.DialogCode.Accepted
    assert dialog.selected_queue_name() == "debug"
    # A typed name the profile does not list keeps the resources set by hand.
    config = dialog.config()
    assert (config.num_processes, config.walltime) == (12, "03:00:00")
    dialog.close()


def test_enter_on_a_listed_queue_name_applies_it_and_keeps_the_dialog_open(qapp) -> None:
    dialog = _psi_dialog_typing_in_the_queue_box(qapp, "hourly")

    press_key(Qt.Key.Key_Return)

    assert dialog.isVisible() is True
    config = dialog.config()
    assert config.queue_name == "hourly"
    assert (config.num_processes, config.walltime) == (44, "00:59:00")
    assert dialog._queue_hint.text() == "Maximum walltime on this queue: 01:00:00."
    dialog.close()


@pytest.mark.parametrize(("key", "modifier"), _ENTER_KEYS)
def test_enter_on_the_ok_button_still_accepts_the_dialog(
    qapp,
    key: Qt.Key,
    modifier: Qt.KeyboardModifier,
) -> None:
    dialog = _psi_dialog_typing_in_the_queue_box(qapp, "hourly")
    # The typed queue's maximum walltime blocks the default queue's 12 hours.
    dialog._walltime_edit.setText("00:30:00")
    ok_button = dialog._button_box.button(dialog_module.QDialogButtonBox.StandardButton.Ok)
    ok_button.setFocus()
    qapp.processEvents()

    press_key(key, modifier)

    assert dialog.result() == dialog_module.QDialog.DialogCode.Accepted
    assert dialog.isVisible() is False
    assert dialog.config().queue_name == "hourly"
    dialog.close()


def test_enter_in_another_field_still_submits(qapp) -> None:
    dialog = _psi_dialog_typing_in_the_queue_box(qapp, "daily")
    dialog._walltime_edit.setFocus()
    qapp.processEvents()

    press_key(Qt.Key.Key_Return)

    # The default button takes Enter from a plain line edit, as Qt dialogs do.
    assert dialog.result() == dialog_module.QDialog.DialogCode.Accepted
    assert dialog.isVisible() is False
    dialog.close()


def _scarf_like(username: str = "") -> ClusterConfig:
    return ClusterConfig(
        name="SCARF",
        hostname="ui1.scarf.rl.ac.uk",
        username=username,
        default_working_directory="/work4/isis/{username}",
        queue_system="SLURM",
        cores_per_node=24,
        default_walltime="12:00:00",
    )


def test_cluster_submission_dialog_refuses_an_empty_username_and_offers_the_profile(
    qapp,
    answered_choices,
) -> None:
    opened: list[str] = []
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"],
        cluster_configs=[_scarf_like()],
        edit_cluster=lambda _parent, name: opened.append(name) or [_scarf_like()],
    )
    assert dialog.config().username == ""
    assert dialog.config().working_directory == ""

    dialog._accept_if_valid()

    assert dialog.result() != dialog.DialogCode.Accepted
    (prompt,) = answered_choices
    assert prompt["title"] == "Missing username"
    assert prompt["text"] == (
        "The cluster 'SCARF' has no username. Set it in Setup > HPC clusters before submitting."
    )
    assert prompt["choices"] == [("setup", "Open Setup > HPC clusters…"), ("cancel", "Cancel")]
    assert (prompt["default"], prompt["escape"]) == ("cancel", "cancel")
    # The stub answers with the default, so the profile stays closed.
    assert opened == []
    dialog.close()


def test_cluster_submission_dialog_picks_up_the_username_set_on_the_profile(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        dialog_module.workflow_table_utils, "confirm_choice", lambda *_a, **_k: "setup"
    )
    opened: list[str] = []

    def _edit(parent, name: str) -> list[ClusterConfig]:  # noqa: ANN001
        assert parent is dialog
        opened.append(name)
        return [_scarf_like("alice")]

    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"],
        cluster_configs=[_scarf_like()],
        project_name="proj",
        edit_cluster=_edit,
    )
    dialog._walltime_edit.setText("03:00:00")
    dialog._target_secret_edit.setText("typed passphrase")

    dialog._accept_if_valid()

    assert opened == ["SCARF"]
    assert dialog.result() != dialog.DialogCode.Accepted
    config = dialog.config()
    assert config.username == "alice"
    assert config.working_directory == "/work4/isis/alice/proj"
    # What the user typed for the submission survives the visit to the profile.
    assert config.walltime == "03:00:00"
    assert dialog._target_secret_edit.text() == "typed passphrase"
    dialog.close()


def test_cluster_submission_dialog_asks_again_when_the_cluster_was_renamed(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        dialog_module.workflow_table_utils, "confirm_choice", lambda *_a, **_k: "setup"
    )
    other = replace(_scarf_like("bob"), name="Other")
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"],
        cluster_configs=[other, _scarf_like()],
        default_cluster_name="SCARF",
        edit_cluster=lambda _parent, _name: [other, replace(_scarf_like("alice"), name="Mine")],
    )

    dialog._accept_if_valid()

    # Nothing is selected, so nothing can go to 'Other' by accident.
    assert dialog.selected_cluster_name() == ""
    warnings: list[str] = []
    monkeypatch.setattr(
        dialog_module.QMessageBox, "warning", lambda _p, title, _t: warnings.append(title)
    )
    dialog._accept_if_valid()
    assert warnings == ["Missing cluster"]
    assert dialog.result() != dialog.DialogCode.Accepted

    dialog._cluster_combo.setCurrentText("Mine")
    assert dialog.config().username == "alice"
    dialog.close()


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_cluster_submission_dialog_reads_the_keyring_for_the_typed_username(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
) -> None:
    monkeypatch.setattr(keychain_module.sys, "platform", platform)
    redwood = ClusterConfig(
        name="Redwood",
        hostname="glamdring.physics.ox.ac.uk",
        auth_method="password",
        jump_host_enabled=True,
        jump_hostname="bastion.physics.ox.ac.uk",
        jump_username="phys",
        jump_auth_method="password",
        use_macos_keychain_passwords=True,
        default_working_directory="/mnt/redwoodfs/{username}",
    )
    accounts: list[str] = []

    def _resolve(_parent, config, **_kwargs):  # noqa: ANN001
        accounts.append(config.username)
        return SSHCredentials(target_secret="a", jump_secret="b")

    monkeypatch.setattr(dialog_module, "resolve_cluster_credentials", _resolve)
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=[redwood])
    dialog._username_edit.setText("alice")

    dialog._accept_if_valid()

    assert accounts == ["alice"]
    assert dialog.result() == dialog.DialogCode.Accepted
    dialog.close()


def test_cluster_submission_dialog_refuses_a_missing_jump_host_username(
    qapp,
    answered_choices,
) -> None:
    gateway = replace(_scarf_like("alice"), jump_host_enabled=True, jump_hostname="gw.example")
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"],
        cluster_configs=[gateway],
        edit_cluster=lambda _parent, _name: [gateway],
    )

    dialog._accept_if_valid()

    assert dialog.result() != dialog.DialogCode.Accepted
    (prompt,) = answered_choices
    assert "no jump host username" in prompt["text"]
    dialog.close()


def test_cluster_submission_dialog_accepts_a_username_typed_for_the_run(qapp) -> None:
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"],
        cluster_configs=[_scarf_like()],
        project_name="proj",
    )

    dialog._username_edit.setText("bob")
    assert dialog.config().working_directory == "/work4/isis/bob/proj"

    dialog._working_directory_edit.setText("/scratch/elsewhere")
    dialog._username_edit.setText("carol")
    assert dialog.config().working_directory == "/scratch/elsewhere"

    dialog._accept_if_valid()
    assert dialog.result() == dialog.DialogCode.Accepted
    dialog.close()


def test_cluster_submission_dialog_warns_without_a_way_to_open_the_profile(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        dialog_module.QMessageBox, "warning", lambda _p, _t, text: warnings.append(text)
    )
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=[_scarf_like()])

    dialog._accept_if_valid()

    assert dialog.result() != dialog.DialogCode.Accepted
    assert "has no username" in warnings[0]
    dialog.close()


def test_cluster_submission_dialog_does_not_restore_the_placeholder_username(qapp) -> None:
    """An old project recorded the preset's literal name and the directory built from it."""

    initial = ClusterSubmissionConfig(
        cluster_name="SCARF",
        working_directory="/work4/isis/username/proj/convergence",
        username="username",
        num_processes=48,
        walltime="06:00:00",
    )

    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"],
        cluster_configs=[_scarf_like()],
        initial_config=initial,
    )

    config = dialog.config()
    assert config.username == ""
    assert config.working_directory == ""
    assert config.num_processes == 48
    dialog.close()


def test_paste_shortcut_follows_tab_and_click_through_the_queue_combo(qapp, monkeypatch) -> None:
    # An exception raised in the focusChanged slot only reaches sys.excepthook,
    # so a test has to capture it there to see it.
    slot_errors: list[BaseException] = []
    monkeypatch.setattr(sys, "excepthook", lambda _type, value, _tb: slot_errors.append(value))
    install_text_editing_shortcuts(qapp)
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=_configs())
    dialog.show()
    dialog.activateWindow()
    dialog._cluster_combo.setFocus()
    qapp.processEvents()
    QApplication.clipboard().setText("pasted")

    QTest.keyClick(qapp.focusWidget(), Qt.Key.Key_Tab)
    assert qapp.focusWidget() is dialog._queue_combo
    dialog._queue_combo.lineEdit().clear()
    QTest.keyClick(dialog._queue_combo, Qt.Key.Key_V, Qt.KeyboardModifier.MetaModifier)
    assert dialog._queue_combo.currentText() == "pasted"

    QTest.keyClick(dialog._queue_combo, Qt.Key.Key_Tab)
    next_field = dialog._working_directory_edit
    assert qapp.focusWidget() is next_field
    next_field.clear()
    QTest.keyClick(next_field, Qt.Key.Key_V, Qt.KeyboardModifier.MetaModifier)
    assert next_field.text() == "pasted"

    QTest.mouseClick(dialog._queue_combo.lineEdit(), Qt.MouseButton.LeftButton)
    assert qapp.focusWidget() is dialog._queue_combo
    assert slot_errors == []
    dialog.close()


def _redwood_dialog(**kwargs) -> ClusterSubmissionDialog:  # noqa: ANN003
    configs = [
        replace(config, node_groups=_REDWOOD_NODE_GROUPS) if config.name == "redwood" else config
        for config in _configs()
    ]
    kwargs.setdefault("job_labels", ["job_a"])
    return ClusterSubmissionDialog(
        cluster_configs=configs, default_cluster_name="redwood", **kwargs
    )


_REDWOOD_NODE_GROUPS = (
    ClusterNodeGroup(count=19, processes=32),
    ClusterNodeGroup(count=28, processes=64),
)


def _placement_items(dialog: ClusterSubmissionDialog) -> list[str]:
    combo = dialog._placement_combo
    return [combo.itemText(index) for index in range(combo.count())]


def _ok_enabled(dialog: ClusterSubmissionDialog) -> bool:
    return dialog._button_box.button(dialog_module.QDialogButtonBox.StandardButton.Ok).isEnabled()


def test_addqueue_placement_lists_the_splits_the_nodes_hold(qapp) -> None:
    dialog = _redwood_dialog()
    dialog._num_processes_spin.setValue(128)

    assert _placement_items(dialog) == [
        "Scheduler decides",
        "2 nodes × 64 per node",
        "4 nodes × 32 per node",
        "8 nodes × 16 per node",
        "16 nodes × 8 per node",
        "32 nodes × 4 per node",
    ]
    assert dialog._placement_combo.currentIndex() == 0
    assert dialog._placement_hint.text() == "Requests -n 128"
    assert dialog.config().processes_per_node is None
    dialog.close()


def test_addqueue_placement_choice_sets_the_request(qapp) -> None:
    dialog = _redwood_dialog()
    dialog._num_processes_spin.setValue(128)

    dialog._placement_combo.setCurrentIndex(dialog._placement_combo.findData(32))

    assert dialog._placement_hint.text() == "Requests -n 4x32"
    assert dialog.config().processes_per_node == 32
    assert _ok_enabled(dialog)
    dialog.close()


def test_changing_the_total_marks_a_placement_that_no_longer_fits(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    dialog = _redwood_dialog()
    dialog._num_processes_spin.setValue(128)
    dialog._placement_combo.setCurrentIndex(dialog._placement_combo.findData(64))

    dialog._num_processes_spin.setValue(96)

    # The choice is kept, never rounded to a neighbour; OK waits for a fix.
    assert dialog._placement_combo.currentText() == "64 per node (not possible)"
    # The arithmetic is the user's own, so nothing points to the profile.
    assert dialog._placement_issue_label.text() == (
        "64 processes per node does not divide 96 cores into whole nodes."
    )
    assert dialog._placement_hint.isHidden()
    assert dialog.config().processes_per_node == 64
    assert not _ok_enabled(dialog)
    monkeypatch.setattr(
        dialog_module.QMessageBox, "warning", lambda *_args: pytest.fail("message box")
    )
    monkeypatch.setattr(dialog, "accept", lambda: pytest.fail("accepted"))
    dialog._accept_if_valid()
    monkeypatch.undo()

    dialog._num_processes_spin.setValue(192)
    assert dialog._placement_combo.currentText() == "3 nodes × 64 per node"
    assert _ok_enabled(dialog)
    dialog.close()


def test_placement_and_farm_checks_both_hold_ok(qapp) -> None:
    dialog = _redwood_dialog(farm_counts={"job_a": 6})
    dialog._num_processes_spin.setValue(64)
    dialog._placement_combo.setCurrentIndex(dialog._placement_combo.findData(32))
    dialog._num_processes_spin.setValue(4)

    assert not _ok_enabled(dialog)
    dialog._num_processes_spin.setValue(64)
    assert _ok_enabled(dialog)
    dialog.close()


def test_placement_is_hidden_and_unsent_for_slurm(qapp) -> None:
    dialog = _redwood_dialog()
    dialog._num_processes_spin.setValue(128)
    dialog._placement_combo.setCurrentIndex(dialog._placement_combo.findData(64))

    dialog._cluster_combo.setCurrentText("alpha")

    assert dialog._placement_combo.isHidden()
    assert dialog._placement_hint.isHidden()
    assert dialog.config().processes_per_node is None
    assert _ok_enabled(dialog)
    dialog.close()


def test_switching_back_to_addqueue_starts_with_the_scheduler_placing(qapp) -> None:
    dialog = _redwood_dialog()
    dialog._placement_combo.setCurrentIndex(1)
    dialog._cluster_combo.setCurrentText("alpha")

    dialog._cluster_combo.setCurrentText("redwood")

    assert not dialog._placement_combo.isHidden()
    assert dialog.config().processes_per_node is None
    dialog.close()


def test_addqueue_profile_without_node_groups_lists_every_divisor(qapp) -> None:
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"], cluster_configs=_configs(), default_cluster_name="redwood"
    )
    dialog._num_processes_spin.setValue(12)

    assert [
        dialog._placement_combo.itemData(i) for i in range(dialog._placement_combo.count())
    ] == [
        None,
        12,
        6,
        4,
        3,
        2,
        1,
    ]
    dialog.close()


def test_addqueue_placement_is_restored_from_the_last_submission(qapp) -> None:
    initial = ClusterSubmissionConfig(
        cluster_name="redwood",
        working_directory="/mnt/redwoodfs/charlie/run",
        username="charlie",
        num_processes=128,
        walltime="",
        queue_name="redwood",
        processes_per_node=32,
    )

    dialog = _redwood_dialog(initial_config=initial)

    assert dialog._num_processes_spin.value() == 128
    assert dialog._placement_combo.currentText() == "4 nodes × 32 per node"
    assert dialog.config().processes_per_node == 32
    dialog.close()


def test_restored_placement_that_no_longer_fits_is_shown_not_dropped(qapp) -> None:
    initial = ClusterSubmissionConfig(
        cluster_name="redwood",
        working_directory="/mnt/redwoodfs/charlie/run",
        username="charlie",
        num_processes=192,
        walltime="",
        processes_per_node=96,
    )

    dialog = _redwood_dialog(initial_config=initial)

    assert dialog._placement_combo.currentText() == "96 per node (not possible)"
    assert dialog._placement_issue_label.text() == (
        "No node in the cluster profile runs more than 64 processes. "
        "Correct the cluster profile in Setup > HPC clusters if it is out of date."
    )
    assert not _ok_enabled(dialog)
    dialog.close()


def test_placement_controls_have_accessible_names(qapp) -> None:
    dialog = _redwood_dialog()

    assert dialog._placement_combo.accessibleName() == "Node placement"
    assert dialog._placement_hint.accessibleName() == "Node placement request"
    assert dialog._placement_issue_label.accessibleName() == "Node placement problem"
    dialog.close()


# Minimum size: every wrapped hint is shown in full.


@pytest.fixture(params=[1.0, 1.3], ids=["designed text", "text at 130 percent"])
def text_scale(request, qapp, monkeypatch):  # noqa: ANN001, ANN201
    """The light theme at the designed text size and at a larger desktop text size."""

    from mufinder.app import theme as theme_module

    monkeypatch.setattr(theme_module, "text_scale", lambda: request.param)
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
    yield request.param
    monkeypatch.undo()
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)


def _partition_template(tmp_path) -> str:  # noqa: ANN001
    template = tmp_path / "fixed.sh"
    template.write_text(
        "#!/bin/bash\n#SBATCH --partition=fixed\n$castep_command\n", encoding="utf-8"
    )
    return str(template)


_UNFIT_PLACEMENT = ClusterSubmissionConfig(
    cluster_name="redwood",
    working_directory="/mnt/redwoodfs/charlie/run",
    username="charlie",
    num_processes=192,
    walltime="",
    processes_per_node=96,
)

_ONE_JOB = ["job_a"]
_SIX_JOBS = [f"conv_cutoff_{300 + 50 * index}eV" for index in range(6)]
_FORTY_JOBS = [f"relax_{'x' * 30}_{index}" for index in range(40)]

_MINIMUM_SIZE_PROFILES = {
    "short queue hint": lambda tmp_path, jobs: ClusterSubmissionDialog(
        job_labels=jobs, cluster_configs=[_psi_config()]
    ),
    "long queue hint": lambda tmp_path, jobs: ClusterSubmissionDialog(
        job_labels=jobs,
        cluster_configs=[_psi_config(template_script_path=_partition_template(tmp_path))],
    ),
    "no queue hint": lambda tmp_path, jobs: ClusterSubmissionDialog(
        job_labels=jobs, cluster_configs=[_psi_config(default_queue_name="general")]
    ),
    "password": lambda tmp_path, jobs: ClusterSubmissionDialog(
        job_labels=jobs, cluster_configs=_configs(), default_cluster_name="beta"
    ),
    "addqueue": lambda tmp_path, jobs: _redwood_dialog(job_labels=jobs),
    "placement that does not fit": lambda tmp_path, jobs: _redwood_dialog(
        job_labels=jobs, initial_config=_UNFIT_PLACEMENT
    ),
    "farm warning": lambda tmp_path, jobs: _redwood_dialog(
        job_labels=jobs, farm_counts=dict.fromkeys(jobs, 6)
    ),
    "jump host": lambda tmp_path, jobs: ClusterSubmissionDialog(
        job_labels=jobs, cluster_configs=[_jump_password_config()]
    ),
}

_JOB_COUNTS = {"1 job": _ONE_JOB, "6 jobs": _SIX_JOBS, "40 jobs": _FORTY_JOBS}


def _shown_at_minimum_size(dialog: ClusterSubmissionDialog) -> None:
    dialog.show()
    QApplication.processEvents()
    dialog.resize(1, 1)
    QApplication.processEvents()


def _assert_laid_out_in_full(dialog: ClusterSubmissionDialog) -> None:
    """No wrapped label is cut short, nothing in the form overlaps, no field is squeezed."""

    labels = [
        label
        for label in dialog.findChildren(QLabel)
        if label.isVisible() and label.wordWrap() and label.text()
    ]
    assert labels
    for label in labels:
        needed = label.heightForWidth(label.width())
        assert label.height() >= needed, (label.text(), label.height(), needed)
        assert dialog.rect().contains(label.mapTo(dialog, label.rect().topLeft())), label.text()
        assert dialog.rect().contains(label.mapTo(dialog, label.rect().bottomRight())), label.text()

    group = dialog._form.parentWidget()
    assert group.height() >= group.minimumSizeHint().height()
    roles = (
        QFormLayout.ItemRole.LabelRole,
        QFormLayout.ItemRole.FieldRole,
        QFormLayout.ItemRole.SpanningRole,
    )
    placed = []
    for row in range(dialog._form.rowCount()):
        for role in roles:
            item = dialog._form.itemAt(row, role)
            widget = item.widget() if item is not None else None
            if widget is None or not widget.isVisible() or any(w is widget for w, _ in placed):
                continue
            # A wrapped label needs its lines at the width it has; its own
            # minimum size hint is its height at its narrowest.
            needed = (
                widget.heightForWidth(widget.width())
                if isinstance(widget, QLabel) and widget.wordWrap()
                else widget.minimumSizeHint().height()
            )
            assert widget.height() >= needed, widget
            placed.append((widget, widget.rect().translated(widget.mapTo(dialog, QPoint(0, 0)))))
    for index, (widget, rect) in enumerate(placed):
        for other, other_rect in placed[index + 1 :]:
            assert not rect.intersects(other_rect), (widget, other)


@pytest.mark.parametrize("jobs", list(_JOB_COUNTS))
@pytest.mark.parametrize("profile", list(_MINIMUM_SIZE_PROFILES))
def test_wrapped_hints_are_shown_in_full_at_minimum_size(
    text_scale,  # noqa: ANN001
    tmp_path,  # noqa: ANN001
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
    jobs: str,
) -> None:
    """Where the screen has room the form is shown whole, with nothing to scroll.

    On a shorter screen the form scrolls instead and the buttons stay visible
    (``test_on_a_short_screen_the_form_scrolls_and_the_buttons_stay_on_screen``).
    """

    dialog = _MINIMUM_SIZE_PROFILES[profile](tmp_path, _JOB_COUNTS[jobs])
    monkeypatch.setattr(dialog, "screen", lambda: _ShortScreen(2000))

    _shown_at_minimum_size(dialog)

    assert dialog.size() == dialog.minimumSize()
    assert dialog._scroll.verticalScrollBar().maximum() == 0
    _assert_laid_out_in_full(dialog)
    dialog.close()


def test_a_hint_back_on_one_line_gives_its_height_back(
    qapp,
    tmp_path,  # noqa: ANN001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mufinder.domain.cluster import ClusterQueue

    plain_template = tmp_path / "plain.sh"
    plain_template.write_text("#!/bin/bash\n$castep_command\n", encoding="utf-8")
    config = _psi_config(template_script_path=_partition_template(tmp_path))
    hourly = ClusterQueue(
        name="hourly", max_walltime="01:00:00", template_script_path=str(plain_template)
    )
    config = replace(config, queues=(hourly, *config.queues[1:]))
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=[config])
    # On a screen with room, so the form is not capped and scrolled.
    monkeypatch.setattr(dialog, "screen", lambda: _ShortScreen(2000))
    dialog.show()

    def pick(queue: str) -> int:
        dialog._queue_combo.setCurrentIndex(_queue_items(dialog).index(queue))
        dialog._queue_combo.activated.emit(dialog._queue_combo.currentIndex())
        QApplication.processEvents()
        return dialog.layout().totalMinimumSize().height()

    one_line = pick("hourly")
    assert dialog._queue_hint.text() == "Maximum walltime on this queue: 01:00:00."
    assert pick("daily") > one_line
    assert "sets its own partition" in dialog._queue_warning.text()

    assert pick("hourly") == one_line
    dialog.close()


def test_a_long_cluster_name_keeps_the_width_its_labels_need(qapp) -> None:
    name = "National Materials Science and Engineering Computing Centre"
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=[_psi_config(name=name)])

    _shown_at_minimum_size(dialog)

    assert dialog.width() >= dialog.layout().totalMinimumSize().width()
    for label in dialog.findChildren(QLabel):
        if label.isVisible() and not label.wordWrap() and label.text():
            assert label.width() >= label.minimumSizeHint().width(), label.text()
    dialog.close()


def test_the_minimum_width_fits_the_screen_at_large_text(qapp, monkeypatch) -> None:  # noqa: ANN001
    from mufinder.app import theme as theme_module

    monkeypatch.setattr(theme_module, "text_scale", lambda: 2.0)
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
    try:
        dialog = ClusterSubmissionDialog(
            job_labels=["job_a"], cluster_configs=[_psi_config(default_queue_name="general")]
        )
        dialog.show()
        QApplication.processEvents()
        available = dialog.screen().availableGeometry().width()

        assert theme_module.scaled_to_text(dialog_module._MINIMUM_WIDTH) > available
        assert dialog.minimumWidth() <= max(available, dialog.layout().totalMinimumSize().width())
        dialog.close()
    finally:
        monkeypatch.undo()
        theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)


def test_a_hint_on_one_line_reserves_no_height(text_scale) -> None:  # noqa: ANN001
    with_hint = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=[_psi_config()])
    without_hint = ClusterSubmissionDialog(
        job_labels=["job_a"], cluster_configs=[_psi_config(default_queue_name="general")]
    )

    _shown_at_minimum_size(with_hint)
    _shown_at_minimum_size(without_hint)

    assert with_hint._queue_hint.isVisible()
    assert not without_hint._queue_hint.isVisible()
    hint = with_hint._queue_hint
    one_line = hint.heightForWidth(hint.fontMetrics().horizontalAdvance(hint.text()) * 2)
    assert hint.heightForWidth(hint.width()) == one_line
    assert one_line <= hint.height() <= 2 * one_line
    assert hint.minimumHeight() <= one_line
    with_hint.close()
    without_hint.close()


# Initial-SCF k-points and balanced core counts


def _kpoint_dialog(counts: dict, **kwargs) -> ClusterSubmissionDialog:  # noqa: ANN003
    return ClusterSubmissionDialog(
        job_labels=list(counts), cluster_configs=_configs(), kpoint_counts=counts, **kwargs
    )


def _choices(dialog: ClusterSubmissionDialog) -> list[int]:
    combo = dialog._balanced_combo
    return [int(combo.itemData(index)) for index in range(combo.count())]


def _row_shown(dialog: ClusterSubmissionDialog, widget) -> bool:  # noqa: ANN001
    return dialog._form.isRowVisible(widget)


def test_without_kpoint_counts_no_kpoint_rows_show(qapp) -> None:
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=_configs())

    assert not _row_shown(dialog, dialog._kpoint_hint)
    assert not _row_shown(dialog, dialog._balanced_combo)
    assert not _row_shown(dialog, dialog._balance_note)
    dialog.close()


def test_one_job_shows_its_count_and_balanced_choices(qapp) -> None:
    dialog = _kpoint_dialog({"relax_a": InitialKpoints(12)})

    assert dialog._kpoint_hint.text() == "The initial SCF uses 12 k-points."
    assert _choices(dialog) == [1, 2, 3, 4, 6, 12, 24, 36, 48]
    assert _row_shown(dialog, dialog._balanced_combo)
    dialog.close()


def test_jobs_with_one_count_say_each_job_uses_it(qapp) -> None:
    dialog = _kpoint_dialog({"a": InitialKpoints(8), "b": InitialKpoints(8)})

    assert dialog._kpoint_hint.text() == "Each job's initial SCF uses 8 k-points."
    dialog.close()


def test_a_mixed_batch_gives_the_range_and_choices_balanced_for_every_job(qapp) -> None:
    dialog = _kpoint_dialog({"a": InitialKpoints(4), "b": InitialKpoints(6)})

    assert dialog._kpoint_hint.text() == "The jobs' initial SCFs use 4 to 6 k-points."
    assert _choices(dialog) == [1, 2, 12, 24]
    dialog.close()


def test_choices_divide_evenly_into_each_jobs_farms(qapp) -> None:
    dialog = _kpoint_dialog({"neb": InitialKpoints(4)}, farm_counts={"neb": 3})

    assert _choices(dialog) == [3, 6, 12, 24, 36, 48]
    dialog.close()


_NO_COUNT = InitialKpoints(None, "x")


@pytest.mark.parametrize(
    ("counts", "farms", "hint", "choices"),
    [
        pytest.param(
            {"a": InitialKpoints(6)},
            {},
            "The initial SCF uses 6 k-points.",
            ["1: 6 k-points per core", "2: 3 k-points per core"],
            id="no farming",
        ),
        pytest.param(
            {"a": InitialKpoints(6)},
            {"a": 4},
            "4 task farms, each with 6 k-points in the initial SCF.",
            [
                "4: 4 farms × 1 core, 6 k-points per core",
                "8: 4 farms × 2 cores, 3 k-points per core",
            ],
            id="one farmed job",
        ),
        pytest.param(
            {"a": InitialKpoints(4), "b": InitialKpoints(6)},
            {"a": 2, "b": 2},
            "The jobs' initial SCFs use 4 to 6 k-points. Each job uses 2 task farms.",
            ["2: 2 farms × 1 core", "4: 2 farms × 2 cores"],
            id="k-points differ",
        ),
        pytest.param(
            {"a": InitialKpoints(4), "b": InitialKpoints(4)},
            {"a": 2, "b": 4},
            "Each job's initial SCF uses 4 k-points. The jobs use 2 to 4 task farms.",
            ["4", "8"],
            id="farms differ",
        ),
        pytest.param(
            {"a": InitialKpoints(4), "b": InitialKpoints(4)},
            {"a": 2},
            "Each job's initial SCF uses 4 k-points. 1 job uses 2 task farms.",
            ["2", "4"],
            id="one of two farmed",
        ),
        pytest.param(
            {"a": InitialKpoints(4), "b": _NO_COUNT},
            {"a": 2, "b": 2},
            "One job's initial SCF uses 4 k-points. 1 job has no k-point count: x. "
            "Each job uses 2 task farms.",
            ["2: 2 farms × 1 core", "4: 2 farms × 2 cores"],
            id="one count unknown",
        ),
        pytest.param(
            {"a": _NO_COUNT},
            {"a": 4},
            "No k-point count: x. The job uses 4 task farms. "
            "The balanced choices consider only the farms.",
            ["4: 4 farms × 1 core", "8: 4 farms × 2 cores"],
            id="farmed without a count",
        ),
        pytest.param({"a": _NO_COUNT}, {}, "No k-point count: x.", [], id="nothing to go by"),
    ],
)
def test_the_hint_and_choices_say_how_the_cores_divide(qapp, counts, farms, hint, choices) -> None:
    dialog = _kpoint_dialog(counts, farm_counts=farms)
    combo = dialog._balanced_combo

    assert dialog._kpoint_hint.text() == hint
    assert [combo.itemText(index) for index in range(combo.count())][:2] == choices
    assert _row_shown(dialog, combo) is bool(choices)
    dialog.close()


@pytest.mark.parametrize(
    ("counts", "farms", "total", "note"),
    [
        pytest.param([6], [4], 20, "Each farm gets 5 cores, which do not share 6 k-points evenly."),
        # The farm check says that the cores do not divide into the farms, or are too few.
        pytest.param([6], [4], 10, "", id="uneven farms"),
        pytest.param([6], [4], 2, "", id="fewer cores than farms"),
        pytest.param(
            [6, 4],
            [2, 2],
            8,
            "For 1 of 2 jobs, each farm gets 4 cores, which do not share 6 k-points evenly.",
        ),
        pytest.param([6, 9], [1, 1], 4, "4 cores do not share the k-points of 2 jobs evenly."),
    ],
)
def test_the_balance_note_says_what_is_uneven(qapp, counts, farms, total, note) -> None:
    dialog = _kpoint_dialog(
        {str(index): InitialKpoints(count) for index, count in enumerate(counts)},
        farm_counts={str(index): count for index, count in enumerate(farms)},
    )

    dialog._num_processes_spin.setValue(total)

    assert dialog._balance_note.text() == note
    dialog.close()


def test_each_jobs_farms_and_kpoints_are_listed_when_the_farms_differ(qapp) -> None:
    dialog = _kpoint_dialog({"a": InitialKpoints(6), "b": _NO_COUNT}, farm_counts={"a": 4})

    assert dialog._kpoint_hint.toolTip() == (
        "a: 4 task farms, 6 k-points\nb: no task farming, no k-point count (x)"
    )
    assert "a: 4 task farms, 6 k-points." in dialog._kpoint_hint.accessibleDescription()
    assert "a: 4 task farms, 6 k-points." in dialog._num_processes_spin.accessibleDescription()
    dialog.close()


def test_picking_a_balanced_choice_sets_the_core_count(qapp) -> None:
    dialog = _kpoint_dialog({"relax_a": InitialKpoints(12)})
    combo = dialog._balanced_combo

    combo.setCurrentIndex(combo.findData(24))

    assert dialog._num_processes_spin.value() == 24
    assert dialog.config().num_processes == 24
    assert dialog._balance_note.text() == ""
    assert not _row_shown(dialog, dialog._balance_note)
    dialog.close()


def test_picking_a_balanced_choice_from_the_keyboard_sets_the_core_count(qapp) -> None:
    from tests.support.qt import open_and_take_focus

    dialog = _kpoint_dialog({"relax_a": InitialKpoints(12)})
    dialog._num_processes_spin.setValue(12)
    open_and_take_focus(dialog)
    dialog._balanced_combo.setFocus()
    qapp.processEvents()

    press_key(Qt.Key.Key_Down)

    assert dialog._num_processes_spin.value() == 24
    dialog.close()


def test_an_unbalanced_core_count_is_noted_and_selects_no_choice(qapp) -> None:
    dialog = _kpoint_dialog({"relax_a": InitialKpoints(12)})

    dialog._num_processes_spin.setValue(8)

    assert dialog._balanced_combo.currentIndex() == -1
    assert dialog._balance_note.text() == "8 cores do not share 12 k-points evenly."
    assert _row_shown(dialog, dialog._balance_note)
    ok_button = dialog._button_box.button(dialog_module.QDialogButtonBox.StandardButton.Ok)
    assert ok_button.isEnabled() is True

    dialog._num_processes_spin.setValue(6)

    assert dialog._balanced_combo.currentData() == 6
    assert not _row_shown(dialog, dialog._balance_note)
    dialog.close()


def test_a_balanced_count_beyond_the_listed_choices_is_not_noted(qapp) -> None:
    dialog = _kpoint_dialog({"relax_a": InitialKpoints(12)})

    dialog._num_processes_spin.setValue(120)

    assert dialog._balanced_combo.currentIndex() == -1
    assert dialog._balance_note.text() == ""
    dialog.close()


def test_jobs_without_a_count_are_counted_with_their_shared_reason(qapp) -> None:
    dialog = _kpoint_dialog(
        {
            "a": InitialKpoints(4),
            "b": InitialKpoints(None, "spin-orbit coupling is on"),
            "c": InitialKpoints(None, "spin-orbit coupling is on"),
        }
    )

    assert dialog._kpoint_hint.text() == (
        "One job's initial SCF uses 4 k-points. "
        "2 jobs have no k-point count: spin-orbit coupling is on."
    )
    # Only the job with a count decides the choices.
    assert _choices(dialog) == [1, 2, 4, 8, 12, 16]
    assert "b: spin-orbit coupling is on" in dialog._kpoint_hint.toolTip()
    dialog.close()


def test_jobs_without_a_count_for_different_reasons_are_only_counted(qapp) -> None:
    dialog = _kpoint_dialog(
        {
            "a": InitialKpoints(4),
            "b": InitialKpoints(None, "spin-orbit coupling is on"),
            "c": InitialKpoints(None, "the cell sets KPOINT_MP_OFFSET"),
        }
    )

    assert dialog._kpoint_hint.text() == (
        "One job's initial SCF uses 4 k-points. 2 jobs have no k-point count."
    )
    dialog.close()


def test_the_jobs_with_a_count_are_numbered_when_others_have_none(qapp) -> None:
    same = _kpoint_dialog(
        {"a": InitialKpoints(4), "b": InitialKpoints(4), "c": InitialKpoints(None, "x")}
    )
    mixed = _kpoint_dialog(
        {"a": InitialKpoints(4), "b": InitialKpoints(6), "c": InitialKpoints(None, "x")}
    )

    assert same._kpoint_hint.text() == (
        "2 jobs' initial SCFs each use 4 k-points. 1 job has no k-point count: x."
    )
    assert mixed._kpoint_hint.text() == (
        "2 jobs' initial SCFs use 4 to 6 k-points. 1 job has no k-point count: x."
    )
    same.close()
    mixed.close()


@pytest.mark.parametrize(
    ("counts", "text"),
    [
        (
            {"a": InitialKpoints(None, "the cell sets KPOINT_MP_OFFSET")},
            "No k-point count: the cell sets KPOINT_MP_OFFSET.",
        ),
        (
            {
                "a": InitialKpoints(None, "the cell sets KPOINT_MP_OFFSET"),
                "b": InitialKpoints(None, "the cell sets KPOINT_MP_OFFSET"),
            },
            "No k-point count for these 2 jobs: the cell sets KPOINT_MP_OFFSET.",
        ),
        (
            {
                "a": InitialKpoints(None, "the cell sets KPOINT_MP_OFFSET"),
                "b": InitialKpoints(None, "spin-orbit coupling is on"),
            },
            "No k-point count for these 2 jobs.",
        ),
    ],
)
def test_with_no_count_there_are_no_choices_and_no_note(qapp, counts, text) -> None:
    dialog = _kpoint_dialog(counts)
    dialog._num_processes_spin.setValue(7)

    assert dialog._kpoint_hint.text() == text
    assert _row_shown(dialog, dialog._kpoint_hint)
    assert not _row_shown(dialog, dialog._balanced_combo)
    assert not _row_shown(dialog, dialog._balance_note)
    dialog.close()


def test_the_kpoint_rows_are_named_for_assistive_technology(qapp) -> None:
    from tests.support.accessible_names import buddy_addresses, is_unnamed

    dialog = _kpoint_dialog({"relax_a": InitialKpoints(12)})
    dialog.show()
    dialog._num_processes_spin.setValue(8)
    qapp.processEvents()

    assert not is_unnamed(dialog._balanced_combo, buddy_addresses(dialog))
    # The name holds the visible label, so speech input can call it by what it shows.
    assert dialog._balanced_label.text() in dialog._balanced_combo.accessibleName()
    assert dialog._kpoint_hint.accessibleName() == "Initial SCF k-points"
    assert dialog._balance_note.text() in dialog._num_processes_spin.accessibleDescription()
    dialog.close()


def test_balanced_choices_suit_the_farms_of_a_job_with_no_count(qapp) -> None:
    dialog = _kpoint_dialog(
        {"a": InitialKpoints(2), "b": InitialKpoints(None, "x")}, farm_counts={"b": 8}
    )

    assert _choices(dialog) == [8]
    dialog.close()


def test_two_jobs_sharing_a_label_each_count(qapp) -> None:
    dialog = ClusterSubmissionDialog(
        job_labels=["a", "a"],
        cluster_configs=_configs(),
        kpoint_counts=[("a", InitialKpoints(2)), ("a", InitialKpoints(3))],
    )

    assert dialog._kpoint_hint.text() == "The jobs' initial SCFs use 2 to 3 k-points."
    assert _choices(dialog) == [1, 6, 12]
    dialog.close()


def test_per_job_kpoint_reasons_reach_assistive_technology(qapp) -> None:
    dialog = _kpoint_dialog(
        {
            "a": InitialKpoints(4),
            "b": InitialKpoints(None, "spin-orbit coupling is on"),
            "c": InitialKpoints(None, "the cell sets KPOINT_MP_OFFSET"),
        }
    )

    # The tooltip cannot be reached from the keyboard; the descriptions can.
    reasons = "b: spin-orbit coupling is on. c: the cell sets KPOINT_MP_OFFSET."
    assert dialog._kpoint_hint.accessibleDescription() == reasons
    assert reasons in dialog._num_processes_spin.accessibleDescription()
    # Nothing more is drawn: the hint keeps its one line.
    assert "KPOINT_MP_OFFSET" not in dialog._kpoint_hint.text()
    dialog.close()


# Node memory: the most memory per process the layout fits, and the block when
# a request fits no node.

_REDWOOD_WITH_MEMORY = (
    ClusterNodeGroup(count=1, processes=32, memory_gb=155.0),
    ClusterNodeGroup(count=18, processes=32, memory_gb=190.0),
    ClusterNodeGroup(count=28, processes=64, memory_gb=510.0),
)
_SCARF_NODES = (
    ClusterNodeGroup(count=388, processes=64, memory_gb=257.0),
    ClusterNodeGroup(count=66, processes=384, memory_gb=1536.0),
)


def _memory_redwood_dialog(**kwargs) -> ClusterSubmissionDialog:  # noqa: ANN003
    configs = [
        replace(config, node_groups=_REDWOOD_WITH_MEMORY) if config.name == "redwood" else config
        for config in _configs()
    ]
    kwargs.setdefault("job_labels", ["job_a"])
    return ClusterSubmissionDialog(
        cluster_configs=configs, default_cluster_name="redwood", **kwargs
    )


def _scarf_dialog(**kwargs) -> ClusterSubmissionDialog:  # noqa: ANN003
    config = replace(_configs()[0], name="SCARF", node_groups=_SCARF_NODES)
    kwargs.setdefault("job_labels", ["job_a"])
    return ClusterSubmissionDialog(cluster_configs=[config], **kwargs)


def test_memory_hint_gives_the_most_memory_the_placement_fits(qapp) -> None:
    dialog = _memory_redwood_dialog()
    dialog._num_processes_spin.setValue(32)
    dialog._placement_combo.setCurrentIndex(dialog._placement_combo.findData(32))

    # 510 GB / 32, rounded down so the figure itself fits.
    assert dialog._memory_hint.text() == (
        "Up to 15.93 GB per process fits the cluster profile's nodes at 32 per node."
    )
    assert dialog._memory_hint.objectName() == "hintText"
    assert dialog._memory_hint.accessibleName() == "Memory limit"
    assert _form_row(dialog, dialog._memory_hint) > _form_row(dialog, dialog._memory_spin)

    dialog._placement_combo.setCurrentIndex(0)
    assert dialog._memory_hint.text() == (
        "Up to 255 GB per process fits the cluster profile's nodes"
        " if the scheduler spreads the processes over them."
    )
    dialog.close()


def test_no_memory_hint_without_node_memory(qapp) -> None:
    dialog = _redwood_dialog()

    assert dialog._memory_hint.isHidden()
    assert dialog._memory_hint.text() == ""
    dialog.close()


def test_memory_that_fits_no_node_blocks_inline_and_clears_when_fixed(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    dialog = _memory_redwood_dialog(edit_cluster=lambda *_: [])
    monkeypatch.setattr(
        dialog_module.QMessageBox, "warning", lambda *_args: pytest.fail("message box")
    )
    monkeypatch.setattr(dialog, "accept", lambda: pytest.fail("accepted"))
    dialog._memory_spin.setValue(4.0)
    dialog._num_processes_spin.setValue(32 * 29)
    dialog._placement_combo.setCurrentIndex(dialog._placement_combo.findData(32))
    assert _ok_enabled(dialog)

    dialog._memory_spin.setValue(7.5)

    assert dialog._memory_issue.text() == (
        "32 processes at 7.5 GB each need 240 GB on a node. The job needs 29 such nodes; "
        "the cluster profile lists 28 (1 node of 32 processes with 155 GB, 18 nodes of 32 "
        "processes with 190 GB and 28 nodes of 64 processes with 510 GB). "
        "Use Edit cluster… if the cluster profile is out of date."
    )
    assert dialog._memory_issue.objectName() == "errorText"
    assert not dialog._memory_issue.isHidden()
    assert dialog._memory_spin.accessibleDescription().startswith(dialog._memory_issue.text())
    assert not _ok_enabled(dialog)
    dialog._accept_if_valid()

    # 29 nodes of 32 fit at 5.93 GB, the hint's figure.
    assert "Up to 5.93 GB per process" in dialog._memory_hint.text()
    dialog._memory_spin.setValue(5.93)
    assert dialog._memory_issue.isHidden()
    assert _ok_enabled(dialog)
    dialog.close()


def test_scheduler_placed_request_is_checked_against_all_the_nodes(qapp) -> None:
    dialog = _memory_redwood_dialog()
    dialog._memory_spin.setValue(7.5)

    dialog._num_processes_spin.setValue(2263)
    assert "hold 2262 processes, fewer than the job's 2263" in dialog._memory_issue.text()
    assert not _ok_enabled(dialog)

    dialog._num_processes_spin.setValue(2262)
    assert dialog._memory_issue.isHidden()
    assert _ok_enabled(dialog)
    dialog.close()


def test_more_cores_than_the_profile_lists_blocks_under_the_core_count(qapp) -> None:
    config = replace(
        _configs()[0], node_groups=(ClusterNodeGroup(count=2, processes=64, memory_gb=257.0),)
    )
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=[config])

    dialog._num_processes_spin.setValue(129)

    assert dialog._cores_issue.text() == (
        "129 cores are more than the 128 that the nodes in the cluster profile run "
        "(2 nodes of 64 processes with 257 GB). "
        "Correct the cluster profile in Setup > HPC clusters if it is out of date."
    )
    assert not _ok_enabled(dialog)
    # Reported once, under the core count, not again under the memory.
    assert dialog._memory_issue.isHidden()
    dialog._num_processes_spin.setValue(128)
    assert dialog._cores_issue.isHidden()
    assert _ok_enabled(dialog)
    dialog.close()


def test_slurm_memory_is_checked_only_when_requested(qapp) -> None:
    dialog = _scarf_dialog()
    dialog._num_processes_spin.setValue(64)

    # Unticked: the scheduler's default memory applies, so nothing is checked.
    dialog._mem_per_cpu_check.setChecked(False)
    assert dialog._memory_issue.isHidden()
    assert _ok_enabled(dialog)
    assert dialog._memory_hint.text() == (
        "Up to 1536 GB per process fits the cluster profile's nodes"
        " if the scheduler spreads the processes over them."
    )

    dialog._mem_per_cpu_check.setChecked(True)
    dialog._mem_per_cpu_edit.setValue(2000.0)
    assert "No node in the cluster profile has 2000 GB" in dialog._memory_issue.text()
    assert dialog._mem_per_cpu_edit.accessibleDescription().startswith(dialog._memory_issue.text())
    assert not _ok_enabled(dialog)

    dialog._mem_per_cpu_check.setChecked(False)
    assert dialog._memory_issue.isHidden()
    assert _ok_enabled(dialog)
    dialog.close()


@pytest.mark.parametrize(("key", "modifier"), _ENTER_KEYS)
@pytest.mark.parametrize(
    "block",
    ["farms", "placement", "walltime", "queue", "memory"],
)
def test_enter_cannot_submit_past_a_block(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
    block: str,
    key: Qt.Key,
    modifier: Qt.KeyboardModifier,
) -> None:
    dialog = _memory_redwood_dialog(farm_counts={"job_a": 6})
    monkeypatch.setattr(
        dialog_module.QMessageBox, "warning", lambda *_args: pytest.fail("message box")
    )
    dialog._num_processes_spin.setValue(64)
    open_and_take_focus(dialog)
    if block == "farms":
        dialog._num_processes_spin.setValue(4)
    elif block == "placement":
        dialog._placement_combo.setCurrentIndex(dialog._placement_combo.findData(64))
        dialog._num_processes_spin.setValue(96)
    elif block == "walltime":
        dialog._walltime_edit.setText("soon")
    elif block == "queue":
        dialog._queue_combo.setEditText("a b")
    else:
        dialog._num_processes_spin.setValue(2400)
    assert not _ok_enabled(dialog)
    dialog._walltime_edit.setFocus()
    qapp.processEvents()
    assert qapp.focusWidget() is dialog._walltime_edit

    press_key(key, modifier)

    assert dialog.result() != dialog_module.QDialog.DialogCode.Accepted
    assert dialog.isVisible()
    dialog.close()


def test_edit_cluster_opens_the_profile_and_rechecks_against_the_saved_values(qapp) -> None:
    opened: list[str] = []
    fixed = [
        replace(config, node_groups=()) if config.name == "redwood" else config
        for config in _configs()
    ]

    def edit(_parent, name: str) -> list[ClusterConfig]:  # noqa: ANN001
        opened.append(name)
        return fixed

    dialog = _memory_redwood_dialog(edit_cluster=edit)
    dialog._num_processes_spin.setValue(2263)
    assert not dialog._memory_issue.isHidden()
    assert dialog._edit_cluster_button.isVisibleTo(dialog)
    assert dialog._edit_cluster_button.text() == "Edit cluster…"

    dialog._edit_cluster_button.click()

    assert opened == ["redwood"]
    # The profile now lists no nodes, so nothing is checked against them.
    assert dialog._memory_issue.isHidden()
    assert dialog._num_processes_spin.value() == 2263
    assert _ok_enabled(dialog)
    dialog.close()


def test_edit_cluster_is_hidden_without_a_way_to_open_the_profile(qapp) -> None:
    dialog = _memory_redwood_dialog()

    assert not dialog._edit_cluster_button.isVisibleTo(dialog)
    assert dialog._cluster_combo.accessibleName() == "Remote cluster"
    dialog.close()


def test_node_limits_apply_only_on_the_default_queue(qapp) -> None:
    from mufinder.domain.cluster import ClusterQueue

    groups = (ClusterNodeGroup(count=2, processes=64, memory_gb=256.0),)
    config = replace(
        _psi_config(),
        node_groups=groups,
        queues=(ClusterQueue(name="daily"), ClusterQueue(name="big")),
    )
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=[config])
    dialog._num_processes_spin.setValue(129)
    assert not dialog._cores_issue.isHidden()

    # The node list describes the default queue; another queue's nodes are unknown.
    dialog._queue_combo.setEditText("big")
    assert dialog._cores_issue.isHidden()
    assert dialog._memory_hint.isHidden()
    assert _ok_enabled(dialog)
    dialog._queue_combo.setEditText("daily")
    assert not dialog._cores_issue.isHidden()
    dialog.close()


def test_slurm_memory_the_template_does_not_send_is_not_checked(qapp) -> None:
    groups = (ClusterNodeGroup(count=1, processes=64, memory_gb=32.0),)
    config = replace(
        _psi_config(template_script_text="#!/bin/bash\n#SBATCH --mem=16G\n{{castep_command}}\n"),
        node_groups=groups,
        queues=(),
        default_queue_name="",
    )
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=[config])
    dialog._num_processes_spin.setValue(1)
    dialog._mem_per_cpu_check.setChecked(True)
    dialog._mem_per_cpu_edit.setValue(64.0)

    assert dialog._memory_issue.isHidden()
    assert _ok_enabled(dialog)
    dialog.close()


def test_core_count_carries_its_block_for_a_screen_reader(qapp) -> None:
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"], cluster_configs=_configs(), farm_counts={"job_a": 6}
    )
    dialog._num_processes_spin.setValue(4)

    assert dialog._num_processes_spin.accessibleDescription().startswith(dialog._cores_issue.text())
    dialog._num_processes_spin.setValue(12)
    assert dialog._num_processes_spin.accessibleDescription() == ""
    dialog.close()


def test_edit_cluster_keeps_typed_secrets_only_for_the_same_endpoints(qapp) -> None:
    beta = _configs()[1]
    moved = replace(beta, hostname="elsewhere.example")
    responses = iter([[beta], [moved]])
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"], cluster_configs=[beta], edit_cluster=lambda *_: next(responses)
    )
    dialog._target_secret_edit.setText("secret")

    dialog._edit_cluster_button.click()
    assert dialog._target_secret_edit.text() == "secret"

    dialog._edit_cluster_button.click()
    assert dialog._target_secret_edit.text() == ""
    dialog.close()


def test_edit_cluster_keeps_a_queue_cleared_to_the_scheduler_default(qapp) -> None:
    config = _psi_config()
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"], cluster_configs=[config], edit_cluster=lambda *_: [config]
    )
    dialog._queue_combo.setEditText("")

    dialog._edit_cluster_button.click()

    assert dialog.config().queue_name == ""
    dialog.close()


def test_edit_cluster_drops_a_passphrase_when_sign_in_changes_to_password(qapp) -> None:
    alpha = _configs()[0]
    responses = iter([[replace(alpha, auth_method="password", key_path="")]])
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"], cluster_configs=[alpha], edit_cluster=lambda *_: next(responses)
    )
    dialog._target_secret_edit.setText("passphrase")

    dialog._edit_cluster_button.click()

    assert dialog._target_secret_edit.text() == ""
    dialog.close()


@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize("enable", [False, True])
def test_changed_password_source_requires_fresh_credentials(qapp, monkeypatch, inline, enable):
    monkeypatch.setattr(keychain_module.sys, "platform", "win32")
    active = replace(_jump_password_config(), use_macos_keychain_passwords=not enable)
    updated = replace(active, use_macos_keychain_passwords=enable)
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"],
        cluster_configs=[active if inline else updated],
        connected_config=active,
        edit_cluster=lambda *_: [updated],
    )
    if inline:
        assert "Active SSH" in dialog._auth_hint.text()
        dialog._edit_cluster_button.click()
    assert "Active SSH" not in dialog._auth_hint.text()
    assert dialog._target_secret_edit.isHidden() == enable
    assert dialog._jump_secret_edit.isHidden() == enable
    if enable:
        assert "Windows Credential Manager" in dialog._auth_hint.text()
        monkeypatch.setattr(dialog_module, "resolve_cluster_credentials", lambda *_a, **_k: None)
        dialog._accept_if_valid()
        assert dialog.result() != dialog.DialogCode.Accepted
        monkeypatch.setattr(
            dialog_module,
            "resolve_cluster_credentials",
            lambda *_a, **_k: SSHCredentials("new", "jump"),
        )
    else:
        dialog._target_secret_edit.setText("new")
        dialog._jump_secret_edit.setText("jump")
    dialog._accept_if_valid()
    assert dialog.result() == dialog.DialogCode.Accepted
    assert dialog.credentials() == SSHCredentials("new", "jump")
    dialog.close()


def test_edit_cluster_asks_for_the_password_after_an_endpoint_change(qapp) -> None:
    beta = _configs()[1]
    responses = iter([[replace(beta, hostname="elsewhere.example")]])
    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"],
        cluster_configs=[beta],
        connected_cluster_name="beta",
        connected_username="bob",
        edit_cluster=lambda *_: next(responses),
    )
    dialog.show()
    assert not dialog._password_edit.isVisible()

    dialog._edit_cluster_button.click()

    assert dialog._password_edit.isVisible()
    dialog.close()


def test_a_template_with_its_own_partition_is_not_held_to_the_node_list(
    qapp,
    tmp_path,  # noqa: ANN001
) -> None:
    groups = (ClusterNodeGroup(count=1, processes=8, memory_gb=16.0),)
    config = replace(
        _psi_config(template_script_path=_partition_template(tmp_path)),
        node_groups=groups,
    )
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=[config])
    dialog._queue_combo.setEditText(config.default_queue_name)
    dialog._num_processes_spin.setValue(64)

    assert dialog._cores_issue.isHidden()
    assert _ok_enabled(dialog)
    dialog.close()


def test_slurm_memory_hint_passes_the_check_as_sent(qapp) -> None:
    groups = (ClusterNodeGroup(count=1, processes=1, memory_gb=1.03),)
    config = replace(_psi_config(), node_groups=groups, queues=(), default_queue_name="")
    dialog = ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=[config])
    dialog._num_processes_spin.setValue(1)

    # 1.03 GB is sent as 1055M, just over the node; 1.02 GB is sent as 1044M.
    assert dialog._memory_hint.text().startswith("Up to 1.02 GB per process")
    dialog._mem_per_cpu_check.setChecked(True)
    dialog._mem_per_cpu_edit.setValue(1.02)
    assert dialog._memory_issue.isHidden()
    dialog._mem_per_cpu_edit.setValue(1.03)
    assert not dialog._memory_issue.isHidden()
    dialog.close()


class _ShortScreen:
    """A screen whose available area is ``height`` logical pixels tall."""

    def __init__(self, height: int) -> None:
        from PySide6.QtCore import QRect

        self._rect = QRect(0, 0, 1366, height)

    def availableGeometry(self):  # noqa: ANN201, N802 - QScreen's name
        return self._rect


def _worst_case_dialog(monkeypatch: pytest.MonkeyPatch, height: int) -> ClusterSubmissionDialog:
    dialog = _memory_redwood_dialog(
        farm_counts={"job_a": 4096}, kpoint_counts=[("job_a", InitialKpoints(count=10))]
    )
    monkeypatch.setattr(dialog, "screen", lambda: _ShortScreen(height))
    dialog.show()
    QApplication.processEvents()
    dialog._walltime_edit.setText("abc")
    dialog._num_processes_spin.setValue(2400)
    dialog._memory_spin.setValue(600.0)
    for _ in range(3):
        QApplication.processEvents()
    return dialog


def _in_view(dialog: ClusterSubmissionDialog, label: QLabel) -> bool:
    viewport = dialog._scroll.viewport()
    top = label.mapTo(viewport, QPoint(0, 0)).y()
    return top >= 0 and top + label.height() <= viewport.height()


def test_on_a_short_screen_the_form_scrolls_and_the_buttons_stay_on_screen(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = _worst_case_dialog(monkeypatch, 600)

    blocks = (dialog._cores_issue, dialog._walltime_issue, dialog._memory_issue)
    assert all(not label.isHidden() for label in blocks)
    assert dialog.height() <= 600
    assert dialog._scroll.verticalScrollBar().maximum() > 0
    buttons = dialog._button_box
    assert buttons.isVisible()
    assert dialog.rect().contains(buttons.mapTo(dialog, buttons.rect().bottomRight()))
    # The block that just appeared is scrolled into view, so OK is never
    # disabled for a reason out of sight.
    assert _in_view(dialog, dialog._memory_issue)
    dialog.close()


def test_a_block_scrolled_out_of_sight_comes_back_into_view(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = _worst_case_dialog(monkeypatch, 600)
    dialog._walltime_edit.setText("01:00:00")
    dialog._scroll.verticalScrollBar().setValue(dialog._scroll.verticalScrollBar().maximum())
    QApplication.processEvents()

    dialog._walltime_edit.setText("abc")
    QApplication.processEvents()

    assert _in_view(dialog, dialog._walltime_issue)
    dialog.close()


def test_with_room_on_screen_the_form_is_shown_whole_without_scrolling(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = _worst_case_dialog(monkeypatch, 2000)

    assert dialog._scroll.verticalScrollBar().maximum() == 0
    form = dialog._scroll.widget()
    assert dialog._scroll.height() >= form.minimumSizeHint().height()
    dialog.close()


def test_a_dialog_grown_by_a_block_is_moved_back_onto_the_screen(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = _memory_redwood_dialog()
    monkeypatch.setattr(dialog, "screen", lambda: _ShortScreen(700))
    dialog.show()
    QApplication.processEvents()
    dialog.move(dialog.x(), 700 - dialog.frameGeometry().height())
    QApplication.processEvents()

    dialog._walltime_edit.setText("abc")
    dialog._memory_spin.setValue(600.0)
    for _ in range(3):
        QApplication.processEvents()

    assert dialog.frameGeometry().bottom() < 700
    dialog.close()


def test_the_scrolling_settings_are_named(qapp) -> None:
    dialog = _memory_redwood_dialog()

    assert dialog._scroll.accessibleName() == "Submission settings"
    dialog.close()


def test_a_frame_reported_after_opening_lowers_the_cap(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PySide6.QtCore import QRect

    dialog = _worst_case_dialog(monkeypatch, 600)
    assert dialog.maximumHeight() >= 590

    # The window manager reports a 30 px title bar only once the dialog is up.
    def framed() -> QRect:
        return QRect(dialog.x(), dialog.y() - 30, dialog.width(), dialog.height() + 30)

    monkeypatch.setattr(dialog, "frameGeometry", framed)
    dialog.move(dialog.x(), dialog.y() + 1)
    for _ in range(3):
        QApplication.processEvents()

    assert dialog.maximumHeight() == 570
    assert dialog.height() <= 570
    assert framed().bottom() < 600
    buttons = dialog._button_box
    assert buttons.mapTo(dialog, buttons.rect().bottomLeft()).y() < dialog.height()
    dialog.close()


def test_the_frame_is_estimated_until_the_window_manager_reports_it(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = _memory_redwood_dialog()
    monkeypatch.setattr(dialog_module.QGuiApplication, "platformName", lambda: "xcb")

    assert dialog._frame_height() > 0
    dialog.close()
