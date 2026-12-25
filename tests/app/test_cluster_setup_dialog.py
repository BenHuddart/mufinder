"""Tests for cluster setup dialog."""

from __future__ import annotations

from dataclasses import replace

import pytest

import mufinder.app.cluster_setup_dialog as dialog_module
from mufinder.app import workflow_table_utils
import mufinder.services.keychain as keychain_module
from mufinder.cluster_setup import (
    load_cluster_config,
    load_cluster_configs,
    save_cluster_configs,
)
from mufinder.app.cluster_setup_dialog import ClusterSetupDialog
from mufinder.app.template_editor_dialog import TemplateEditorDialog
from mufinder.services.script_template import builtin_template_text
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialogButtonBox
from mufinder.services.ssh_client import SSHCredentials, SSHUnknownHostKeyError
from tests.support.cluster_profiles import (
    MemorySettings,
    builtin_preset as _preset,
    old_scarf_settings,
)
from tests.support.qt import (
    open_and_take_focus,
    press_key,
    accessibility_active,
    assert_rows_laid_out_at_their_height,
    pump_until,
)


_FakeSettings = MemorySettings


@pytest.fixture(autouse=True)
def _fail_on_unexpected_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Turn an unexpected modal warning into a failure instead of a hang."""

    def _raise(_parent, title, message, *_args, **_kwargs):  # noqa: ANN001
        raise AssertionError(f"Unexpected warning {title!r}: {message}")

    monkeypatch.setattr(dialog_module.QMessageBox, "warning", _raise)


class _FakeConnection:
    def __init__(self, _config, *, settings=None) -> None:
        _ = settings
        self.connected = False
        self.password_used: str | None = None

    @property
    def is_connected(self) -> bool:
        return self.connected

    def connect(self, password: str | None = None) -> None:
        self.password_used = password
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False


def test_cluster_setup_dialog_adds_default_cluster(qapp) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())

    assert dialog._cluster_list.count() == 2
    assert dialog._name_edit.text() == "SCARF"
    assert dialog._hostname_edit.text() == "ui1.scarf.rl.ac.uk"
    assert dialog._queue_system_combo.currentText() == "SLURM"
    assert dialog._keyword_mode_combo.currentText() == "Scheduler job (recommended)"
    assert dialog._keyword_mode_combo.currentData() == "scheduler"
    assert [
        dialog._keyword_mode_combo.itemData(i) for i in range(dialog._keyword_mode_combo.count())
    ] == [
        "scheduler",
        "direct",
    ]
    assert dialog._keyword_shell_init_edit.text() == "module load CASTEP"
    dialog.close()


def test_cluster_setup_dialog_saves_configuration(qapp) -> None:
    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)

    dialog._name_edit.setText("alpha")
    dialog._hostname_edit.setText("alpha.example")
    dialog._username_edit.setText("alice")
    dialog._auth_combo.setCurrentText("Password")
    dialog._working_dir_edit.setText("/work/alice")
    dialog._set_template_path("/templates/slurm.sh")
    dialog._keyword_mode_combo.setCurrentText("Login node")
    dialog._keyword_shell_init_edit.setText("module load CASTEP")

    dialog._accept_and_save()

    loaded = load_cluster_configs(settings)
    assert len(loaded) == 2
    alpha = next(config for config in loaded if config.name == "alpha")
    assert alpha.hostname == "alpha.example"
    assert alpha.auth_method == "password"
    assert alpha.castep_executable == "castep.mpi"
    assert alpha.keyword_execution_mode == "direct"
    assert alpha.keyword_shell_init == "module load CASTEP"
    dialog.close()


def test_cluster_setup_dialog_defaults_new_clusters_to_scheduler_keyword_generation(qapp) -> None:
    """The login node is opt-in: running CASTEP there is forbidden on some sites."""

    dialog = ClusterSetupDialog(settings=_FakeSettings())

    dialog._set_keyword_mode("direct")
    assert dialog._keyword_mode_combo.currentData() == "direct"
    dialog._add_cluster()
    assert dialog._keyword_mode_combo.currentData() == "scheduler"
    assert dialog._updated_selected_config().keyword_execution_mode == "scheduler"

    # An unrecognised stored value falls back to the scheduler too.
    dialog._set_keyword_mode("mystery")
    assert dialog._keyword_mode_combo.currentData() == "scheduler"
    dialog.close()


def test_cluster_setup_dialog_addqueue_does_not_require_template(qapp) -> None:
    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)

    dialog._name_edit.setText("glamdring")
    dialog._hostname_edit.setText("glamdring.physics.ox.ac.uk")
    dialog._username_edit.setText("alice")
    dialog._queue_system_combo.setCurrentText("ADDQUEUE")
    dialog._walltime_edit.setText("")
    dialog._set_template_path("")
    dialog._accounting_command_edit.setText(" /opt/slurm/sacct ")
    dialog._submit_command_edit.setText("/bin/addqueue")

    dialog._accept_and_save()

    loaded = load_cluster_configs(settings)
    saved = next(config for config in loaded if config.name == "glamdring")
    assert saved.accounting_command_path == "/opt/slurm/sacct"
    assert saved.queue_system == "ADDQUEUE"
    assert saved.default_walltime == ""
    dialog.close()


def test_cluster_setup_dialog_slurm_template_is_optional(qapp) -> None:
    """A blank SLURM template means the built-in one, so it saves without one."""

    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)

    dialog._name_edit.setText("alpha")
    dialog._hostname_edit.setText("alpha.example")
    dialog._username_edit.setText("alice")
    dialog._set_template_path("")
    assert dialog._template_name_label.text() == "Built-in SLURM template"

    dialog._accept_and_save()

    saved = next(config for config in load_cluster_configs(settings) if config.name == "alpha")
    assert saved.template_script_path == ""
    dialog.close()


def test_cluster_setup_dialog_refuses_names_that_differ_only_in_case(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())
    warnings: list[str] = []
    monkeypatch.setattr(
        dialog_module.QMessageBox, "warning", lambda _p, _t, message: warnings.append(message)
    )

    dialog._name_edit.setText("redwood")
    dialog._accept_and_save()

    assert warnings and "Duplicate cluster name: Redwood" in warnings[0]
    dialog.close()


def test_cluster_setup_dialog_loads_redwood_jump_host_defaults(qapp) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())
    dialog._select_cluster("Redwood")

    assert dialog._hostname_edit.text() == "glamdring.physics.ox.ac.uk"
    assert dialog._auth_combo.currentText() == "Password"
    assert dialog._jump_enabled_check.isChecked() is True
    assert dialog._jump_hostname_edit.text() == "bastion.physics.ox.ac.uk"
    assert dialog._jump_username_edit.text() == ""
    assert dialog._jump_auth_combo.currentText() == "Password"
    assert dialog._keychain_check.isChecked() is False
    dialog.close()


def test_cluster_setup_dialog_groups_settings_into_tabs(qapp) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())

    assert [dialog._tabs.tabText(index) for index in range(dialog._tabs.count())] == [
        "Connection",
        "Scheduler",
        "Queues",
        "Nodes",
    ]
    assert dialog._ssh_form.indexOf(dialog._hostname_edit) >= 0
    assert dialog._jump_form.indexOf(dialog._jump_key_path_row) >= 0
    assert dialog._cluster_form.indexOf(dialog._working_dir_edit) >= 0
    assert dialog._cluster_form.indexOf(dialog._keyword_mode_combo) >= 0
    assert dialog._cluster_form.indexOf(dialog._keyword_shell_init_edit) >= 0
    assert dialog._tabs.widget(2).isAncestorOf(dialog._queue_table)
    assert dialog._tabs.objectName() == "mufinderTabs"
    dialog.close()


def test_cluster_setup_dialog_built_ins_ask_for_a_username(qapp) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())

    assert dialog._username_edit.text() == ""
    assert dialog._username_edit.placeholderText() == "your SCARF username"
    assert dialog._working_dir_edit.text() == "/work4/isis/{username}"

    dialog._select_cluster("Redwood")
    assert dialog._username_edit.placeholderText() == "your Redwood username"
    assert dialog._jump_username_edit.placeholderText() == "your jump host username"

    dialog._name_edit.setText("Other")
    assert dialog._username_edit.placeholderText() == "your Other username"
    dialog.close()


def test_cluster_setup_dialog_saves_a_built_in_left_without_a_username(qapp) -> None:
    """Redwood is always listed, so it must not block saving a SCARF-only user."""

    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)

    dialog._username_edit.setText("alice")
    dialog._accept_and_save()

    assert dialog.result() == dialog.DialogCode.Accepted
    scarf, redwood = load_cluster_configs(settings)
    assert (scarf.username, scarf.working_directory_for()) == ("alice", "/work4/isis/alice")
    assert (redwood.username, redwood.jump_username) == ("", "")
    dialog.close()


def test_cluster_setup_dialog_test_connection_needs_the_jump_host_username(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())
    warnings: list[str] = []
    monkeypatch.setattr(
        dialog_module.QMessageBox, "warning", lambda _p, _t, message: warnings.append(message)
    )
    dialog._select_cluster("Redwood")

    dialog._test_connection()
    dialog._username_edit.setText("alice")
    dialog._test_connection()

    assert warnings == [
        "Enter a username before testing the connection.",
        "Enter the jump host username before testing the connection.",
    ]
    dialog.close()


def test_cluster_setup_dialog_opens_on_the_missing_username(qapp) -> None:
    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings, cluster_name="Redwood")
    dialog.show()
    dialog.activateWindow()

    assert dialog._name_edit.text() == "Redwood"
    assert dialog._tabs.currentIndex() == 0
    assert pump_until(lambda: dialog.focusWidget() is dialog._username_edit, timeout=2.0)
    dialog.close()

    save_cluster_configs(
        settings, [replace(load_cluster_config(settings, "Redwood"), username="a")]
    )
    dialog = ClusterSetupDialog(settings=settings, cluster_name="Redwood")
    dialog.show()
    dialog.activateWindow()
    assert pump_until(lambda: dialog.focusWidget() is dialog._jump_username_edit, timeout=2.0)
    dialog.close()


def test_cluster_setup_dialog_ignores_an_unknown_cluster_to_open_on(qapp) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings(), cluster_name="gone")

    assert dialog._name_edit.text() == "SCARF"
    dialog.close()


def test_cluster_setup_dialog_shows_jump_host_fields_only_when_ticked(qapp) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())
    dialog.show()

    assert dialog._jump_enabled_check.isChecked() is False
    assert dialog._jump_hostname_edit.isVisible() is False
    assert dialog._jump_username_edit.isVisible() is False

    dialog._jump_enabled_check.setChecked(True)
    assert dialog._jump_hostname_edit.isVisible() is True
    assert dialog._jump_key_path_row.isVisible() is True

    dialog._jump_enabled_check.setChecked(False)
    assert dialog._jump_hostname_edit.isVisible() is False

    dialog._select_cluster("Redwood")
    assert dialog._jump_hostname_edit.isVisible() is True
    dialog.close()


def test_cluster_setup_dialog_keeps_jump_host_values_while_the_box_is_unticked(qapp) -> None:
    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)
    dialog._jump_enabled_check.setChecked(True)
    dialog._jump_hostname_edit.setText("gw.example")
    dialog._jump_username_edit.setText("gw-user")
    dialog._jump_enabled_check.setChecked(False)

    dialog._accept_and_save()

    scarf = load_cluster_configs(settings)[0]
    assert scarf.jump_host_enabled is False
    assert (scarf.jump_hostname, scarf.jump_username) == ("gw.example", "gw-user")
    dialog.close()


def test_cluster_setup_dialog_names_authentication_methods(qapp) -> None:
    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)

    for combo in (dialog._auth_combo, dialog._jump_auth_combo):
        assert [combo.itemText(i) for i in range(combo.count())] == ["SSH key", "Password"]
        assert [combo.itemData(i) for i in range(combo.count())] == ["key", "password"]

    dialog._auth_combo.setCurrentText("Password")
    assert dialog._key_path_edit.isEnabled() is False
    dialog._accept_and_save()

    assert load_cluster_configs(settings)[0].auth_method == "password"
    dialog.close()


def test_cluster_setup_dialog_template_row_names_the_template(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)

    # SCARF ships with the built-in token, which is never shown.
    assert dialog._template_name_label.text() == "Built-in SCARF template"
    assert dialog._template_custom_button.text() == "Use custom file…"
    assert dialog._template_builtin_button.isEnabled() is False

    monkeypatch.setattr(
        dialog_module.QFileDialog,
        "getOpenFileName",
        lambda *_a, **_k: ("/templates/site.sh", "Shell scripts (*.sh)"),
    )
    dialog._template_custom_button.click()
    assert dialog._template_name_label.text() == "site.sh"
    assert dialog._template_name_label.toolTip() == "/templates/site.sh"
    assert dialog._template_builtin_button.isEnabled() is True
    assert dialog._updated_selected_config().template_script_path == "/templates/site.sh"

    dialog._template_builtin_button.click()
    assert dialog._template_name_label.text() == "Built-in SCARF template"
    assert dialog._updated_selected_config().template_script_path == "builtin:scarf-slurm"
    assert dialog._template_builtin_button.isEnabled() is False
    dialog.close()


_TEXT_TEMPLATE = "#!/bin/bash\n#SBATCH -p {{queue}}\nmodule load CASTEP\n{{castep_command}}\n"


def _edit_template_with(monkeypatch: pytest.MonkeyPatch, action) -> list[TemplateEditorDialog]:  # noqa: ANN001
    """Run the template editor without its event loop: ``action`` edits, then OK."""

    opened: list[TemplateEditorDialog] = []

    def run(editor: TemplateEditorDialog) -> int:
        opened.append(editor)
        action(editor)
        editor.refresh()
        editor.accept()
        return editor.result()

    monkeypatch.setattr(TemplateEditorDialog, "exec", run)
    return opened


def _replace_text(text: str):  # noqa: ANN202
    return lambda editor: editor.editor().replace_text(text)


def test_cluster_setup_dialog_edits_template_text_in_the_editor(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened = _edit_template_with(monkeypatch, _replace_text(_TEXT_TEMPLATE))
    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)

    assert dialog._template_edit_button.text() == "Edit template…"
    dialog._template_edit_button.click()

    # The editor starts from the profile's built-in template, as text.
    editor = opened[0]
    assert editor.windowTitle() == "Job script template"
    assert editor._starting_text == builtin_template_text("", cluster_name="SCARF")
    assert dialog._template_name_label.text() == "Custom template"
    assert dialog._template_name_label.toolTip() == ""
    assert dialog._template_builtin_button.isEnabled() is True

    # 'Use built-in' clears the text, once confirmed.
    monkeypatch.setattr(
        dialog_module.workflow_table_utils, "confirm_destructive", lambda *_a, **_k: True
    )
    dialog._template_builtin_button.click()
    assert dialog._template_name_label.text() == "Built-in SCARF template"
    dialog._button_box.button(QDialogButtonBox.StandardButton.Ok).click()
    saved = load_cluster_config(settings, "SCARF")
    assert (saved.template_script_text, saved.template_script_path) == (
        "",
        "builtin:scarf-slurm",
    )
    dialog.close()


def test_cluster_setup_dialog_keeps_the_built_in_when_the_editor_changes_nothing(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    _edit_template_with(monkeypatch, lambda _editor: None)
    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)

    dialog._template_edit_button.click()

    assert dialog._template_name_label.text() == "Built-in SCARF template"
    dialog._button_box.button(QDialogButtonBox.StandardButton.Ok).click()
    assert load_cluster_config(settings, "SCARF").template_script_text == ""
    dialog.close()


def test_cluster_setup_dialog_keeps_template_text_when_the_editor_is_cancelled(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    def cancel(editor: TemplateEditorDialog) -> int:
        editor.editor().replace_text(_TEXT_TEMPLATE)
        return 0

    monkeypatch.setattr(TemplateEditorDialog, "exec", cancel)
    dialog = ClusterSetupDialog(settings=_FakeSettings())

    dialog._template_edit_button.click()

    assert dialog._template_name_label.text() == "Built-in SCARF template"
    assert dialog._template_text == ""
    dialog.close()


def test_cluster_setup_dialog_choosing_a_template_file_clears_template_text(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    _edit_template_with(monkeypatch, _replace_text(_TEXT_TEMPLATE))
    monkeypatch.setattr(
        dialog_module.QFileDialog, "getOpenFileName", lambda *_a, **_k: ("/templates/x.sh", "")
    )
    monkeypatch.setattr(
        dialog_module.workflow_table_utils, "confirm_destructive", lambda *_a, **_k: True
    )
    dialog = ClusterSetupDialog(settings=_FakeSettings())
    dialog._template_edit_button.click()

    dialog._template_custom_button.click()

    assert dialog._template_text == ""
    assert dialog._template_name_label.text() == "x.sh"
    dialog.close()


def test_cluster_setup_dialog_use_template_file_discards_text_and_keeps_the_file(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _FakeSettings()
    scarf = load_cluster_config(settings, "SCARF")
    save_cluster_configs(
        settings,
        [
            replace(
                scarf, template_script_path="/templates/x.sh", template_script_text=_TEXT_TEMPLATE
            )
        ],
    )
    asked: list[tuple[str, str]] = []

    def confirm(_parent, title, _text, informative, **_kwargs) -> bool:  # noqa: ANN001
        asked.append((title, informative))
        return True

    monkeypatch.setattr(dialog_module.workflow_table_utils, "confirm_destructive", confirm)
    dialog = ClusterSetupDialog(settings=settings)
    dialog.show()
    assert not dialog._template_file_button.isHidden()

    dialog._template_file_button.click()

    assert asked == [
        (
            "Use template file",
            "The profile uses the template file /templates/x.sh again. The profile's custom "
            "template text is discarded and cannot be restored.",
        )
    ]
    assert dialog._template_name_label.text() == "x.sh"
    assert dialog._template_file_button.isHidden()
    dialog._button_box.button(QDialogButtonBox.StandardButton.Ok).click()
    saved = load_cluster_config(settings, "SCARF")
    assert (saved.template_script_text, saved.template_script_path) == ("", "/templates/x.sh")
    dialog.close()


def test_cluster_setup_dialog_disposes_of_each_template_editor(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtCore import QCoreApplication, QEvent

    _edit_template_with(monkeypatch, lambda _editor: None)
    dialog = ClusterSetupDialog(settings=_FakeSettings())

    for _ in range(3):
        dialog._template_edit_button.click()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    assert dialog.findChildren(TemplateEditorDialog) == []
    dialog.close()


@pytest.mark.parametrize("button", ["builtin", "custom"])
def test_cluster_setup_dialog_asks_before_discarding_template_text(
    qapp, monkeypatch: pytest.MonkeyPatch, button: str
) -> None:
    _edit_template_with(monkeypatch, _replace_text(_TEXT_TEMPLATE))
    asked: list[tuple[str, str]] = []
    answer = {"value": False}

    def confirm(_parent, title, text, *_args, **kwargs):  # noqa: ANN001
        asked.append((title, kwargs.get("accept_label", "")))
        return answer["value"]

    monkeypatch.setattr(dialog_module.workflow_table_utils, "confirm_destructive", confirm)
    monkeypatch.setattr(dialog_module.QFileDialog, "getOpenFileName", lambda *_a, **_k: ("", ""))
    dialog = ClusterSetupDialog(settings=_FakeSettings())
    dialog._template_edit_button.click()
    widget = {
        "builtin": dialog._template_builtin_button,
        "custom": dialog._template_custom_button,
    }[button]

    widget.click()
    assert dialog._template_text == _TEXT_TEMPLATE
    label = {"builtin": "Use built-in", "custom": "Use custom file"}
    assert asked == [(label[button], label[button])]

    if button == "builtin":
        answer["value"] = True
        widget.click()
        assert dialog._template_text == ""
    dialog.close()


def test_cluster_setup_dialog_refuses_to_save_template_text_with_problems(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Stored text the editor would refuse, saved some other way.
    warnings: list[str] = []
    monkeypatch.setattr(
        dialog_module.QMessageBox, "warning", lambda _p, _t, message: warnings.append(message)
    )
    settings = _FakeSettings()
    scarf = load_cluster_config(settings, "SCARF")
    bad = "#!/bin/bash\n#SBATCH -J {{jobname}}\necho hello\n"
    save_cluster_configs(settings, [replace(scarf, template_script_text=bad)])
    dialog = ClusterSetupDialog(settings=settings)
    dialog._hostname_edit.setText("login.example.org")

    dialog._button_box.button(QDialogButtonBox.StandardButton.Ok).click()

    assert warnings == [
        "- Cluster 'SCARF' template text: Line 2: {{jobname}} is not a template variable.\n"
        "- Cluster 'SCARF' template text: The template does not run CASTEP. Use "
        "{{castep_command}}, or {{seed_name}} on a line that is not a comment."
    ]
    assert dialog.result() != dialog.DialogCode.Accepted
    assert load_cluster_config(settings, "SCARF").hostname != "login.example.org"
    dialog.close()


_QUEUE_TEXT = "#!/bin/bash\n#SBATCH -p {{queue}}\nsrun castep.mpi {{seed_name}}\n"


def _scarf_with_a_queue(settings: _FakeSettings, **queue_fields) -> None:  # noqa: ANN003
    from mufinder.domain.cluster import ClusterQueue

    scarf = load_cluster_config(settings, "SCARF")
    save_cluster_configs(
        settings,
        [
            replace(
                scarf,
                default_queue_name="scarf",
                queues=(ClusterQueue(name="scarf", **queue_fields),),
            )
        ],
    )


def test_cluster_setup_dialog_round_trips_profile_and_queue_template_text(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _FakeSettings()
    _scarf_with_a_queue(settings, cores_per_node=48, template_script_path="/old/queue.sh")
    _edit_template_with(monkeypatch, _replace_text(_TEXT_TEMPLATE))
    dialog = ClusterSetupDialog(settings=settings)
    dialog._template_edit_button.click()
    _edit_template_with(monkeypatch, _replace_text(_QUEUE_TEXT))
    dialog._queue_table.selectRow(0)
    assert dialog._clear_queue_template_button.isEnabled() is False
    dialog._edit_queue_template_button.click()

    dialog._button_box.button(QDialogButtonBox.StandardButton.Ok).click()

    assert dialog.result() == dialog.DialogCode.Accepted
    saved = load_cluster_config(settings, "SCARF")
    assert saved.template_script_text == _TEXT_TEMPLATE
    assert saved.queues[0].template_script_text == _QUEUE_TEXT
    # The file named under the text is kept, unused, behind it.
    assert saved.queues[0].template_script_path == "/old/queue.sh"
    cell = dialog._queue_table.item(0, dialog_module._QUEUE_TEMPLATE_COLUMN)
    assert cell.text() == "Custom template"
    assert not cell.flags() & Qt.ItemFlag.ItemIsEditable

    reopened = ClusterSetupDialog(settings=settings)
    assert reopened._template_text == _TEXT_TEMPLATE
    assert reopened._template_name_label.text() == "Custom template"
    dialog.close()
    reopened.close()


def test_cluster_setup_dialog_queue_editor_starts_from_the_profile_and_previews_the_queue(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _FakeSettings()
    _scarf_with_a_queue(settings, cores_per_node=48)
    scarf = load_cluster_config(settings, "SCARF")
    save_cluster_configs(settings, [replace(scarf, template_script_text=_TEXT_TEMPLATE)])
    opened = _edit_template_with(monkeypatch, lambda _editor: None)
    dialog = ClusterSetupDialog(settings=settings)
    dialog._queue_table.selectRow(0)

    dialog._edit_queue_template_button.click()

    editor = opened[0]
    assert editor._starting_text == _TEXT_TEMPLATE
    assert editor._reset_button.text() == "Reset to profile template"
    assert "srun -n 48 castep.mpi Si_relax" in editor.preview().toPlainText()
    assert "#SBATCH -p scarf" in editor.preview().toPlainText()
    # Nothing was changed, so the queue keeps using the profile's template.
    assert dialog._queue_template_text(0) == ""
    dialog.close()


def test_cluster_setup_dialog_double_click_edits_and_a_button_clears_queue_text(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _FakeSettings()
    _scarf_with_a_queue(
        settings, template_script_text=_QUEUE_TEXT, template_script_path="/old/queue.sh"
    )
    edited = _QUEUE_TEXT.replace("srun", "mpirun")
    opened = _edit_template_with(monkeypatch, _replace_text(edited))
    dialog = ClusterSetupDialog(settings=settings)

    dialog._queue_table.cellDoubleClicked.emit(0, dialog_module._QUEUE_TEMPLATE_COLUMN)

    assert opened[0].template_text() == edited
    assert dialog._queue_template_text(0) == edited

    asked: list[tuple[str, str]] = []

    def confirm(_parent, title, _text, informative, **_kwargs) -> bool:  # noqa: ANN001
        asked.append((title, informative))
        return True

    monkeypatch.setattr(dialog_module.workflow_table_utils, "confirm_destructive", confirm)
    dialog._queue_table.selectRow(0)
    assert dialog._clear_queue_template_button.isEnabled() is True
    dialog._clear_queue_template_button.click()

    # The question names what the queue falls back to: here, its file.
    assert asked == [
        (
            "Clear template text",
            "The queue uses its template file /old/queue.sh again. Its text cannot be restored.",
        )
    ]
    assert dialog._queue_template_text(0) == ""
    cell = dialog._queue_table.item(0, dialog_module._QUEUE_TEMPLATE_COLUMN)
    assert cell.text() == "/old/queue.sh"
    assert cell.flags() & Qt.ItemFlag.ItemIsEditable
    assert dialog._clear_queue_template_button.isEnabled() is False
    dialog._button_box.button(QDialogButtonBox.StandardButton.Ok).click()
    saved = load_cluster_config(settings, "SCARF").queues[0]
    assert (saved.template_script_text, saved.template_script_path) == ("", "/old/queue.sh")
    dialog.close()


def test_cluster_setup_dialog_hides_template_editing_for_addqueue(qapp) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())
    controls = (
        dialog._template_path_row,
        dialog._edit_queue_template_button,
        dialog._clear_queue_template_button,
    )

    assert not any(control.isHidden() for control in controls)
    dialog._queue_system_combo.setCurrentText("ADDQUEUE")
    assert all(control.isHidden() for control in controls)
    dialog.close()


def test_cluster_setup_dialog_remembers_the_built_in_template_across_clusters(qapp) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())
    dialog._duplicate_cluster()
    assert dialog._name_edit.text() == "SCARF copy"

    dialog._set_template_path("/templates/site.sh")
    dialog._select_cluster("Redwood")
    dialog._select_cluster("SCARF copy")
    assert dialog._template_name_label.text() == "site.sh"

    # Renaming the cluster keeps it too.
    dialog._name_edit.setText("Mine")
    dialog._select_cluster("Redwood")
    dialog._select_cluster("Mine")
    dialog._template_builtin_button.click()

    assert dialog._template_name_label.text() == "Built-in SCARF template"
    assert dialog._updated_selected_config().template_script_path == "builtin:scarf-slurm"
    dialog.close()


def test_cluster_setup_dialog_custom_template_goes_back_to_the_fallback_built_in(qapp) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())
    dialog._add_cluster()

    dialog._set_template_path("/templates/site.sh")
    dialog._template_builtin_button.click()

    assert dialog._template_name_label.text() == "Built-in SLURM template"
    assert dialog._updated_selected_config().template_script_path == ""
    dialog.close()


def test_cluster_setup_dialog_uses_transparent_inline_rows(qapp) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())

    assert dialog._key_path_row.objectName() == "mufinderInlineGroup"
    assert dialog._jump_key_path_row.objectName() == "mufinderInlineGroup"
    assert dialog._keychain_row.objectName() == "mufinderInlineGroup"
    assert dialog._template_path_row.objectName() == "mufinderInlineGroup"
    # The theme styles inline rows; a dialog-local sheet hid the checkbox indicators.
    assert dialog.styleSheet() == ""
    dialog.close()


@pytest.mark.parametrize(
    ("platform", "store", "marker"),
    [
        ("darwin", "macOS Keychain", "security add-generic-password"),
        ("linux", "system keyring", "secret-tool store"),
        ("win32", "Windows Credential Manager", "Add a generic credential"),
    ],
)
def test_cluster_setup_dialog_shows_store_instructions_for_redwood(
    qapp, monkeypatch, platform, store, marker
):
    monkeypatch.setattr(keychain_module.sys, "platform", platform)
    dialog = ClusterSetupDialog(settings=_FakeSettings())
    dialog._select_cluster("Redwood")
    assert not dialog._keychain_row.isHidden()
    assert not dialog._keychain_check.isChecked()
    assert dialog._keychain_check.text() == f"Use {store} passwords"
    assert dialog._keychain_help_button.toolTip() == f"Show setup instructions for {store}."
    assert dialog._keychain_help_button.accessibleName() == f"Setup instructions for {store}"
    shown = []
    titles = []
    monkeypatch.setattr(dialog_module.QMessageBox, "exec", lambda box: shown.append(box))
    # macOS drops a message box's title, so record what the dialog asks for.
    monkeypatch.setattr(
        dialog_module.QMessageBox, "setWindowTitle", lambda _box, title: titles.append(title)
    )
    dialog._keychain_help_button.click()
    assert marker in shown[0].text()
    assert "username" in shown[0].text()
    dialog._username_edit.setText("cluster-user")
    dialog._jump_username_edit.setText("physics-user")
    dialog._keychain_help_button.click()
    box = shown[-1]
    title = "System keyring" if platform == "linux" else store
    assert titles == [f"{title} setup"] * 2
    assert box.textFormat() == Qt.TextFormat.PlainText
    assert box.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByKeyboard
    assert "physics-user" in box.text() and "cluster-user" in box.text()
    if platform == "win32":
        assert "mufinder/bastion/physics-user" in box.text()
        assert "mufinder/glamdring/cluster-user" in box.text()
        for spin in (dialog._port_spin, dialog._jump_port_spin):
            dialog._keychain_check.setChecked(True)
            spin.setValue(2222)
            assert dialog._keychain_row.isHidden() and not dialog._keychain_check.isChecked()
            spin.setValue(22)
            assert not dialog._keychain_row.isHidden()
    dialog.close()


def test_cancelled_windows_lookup_stops_connection_without_another_warning(qapp, monkeypatch):
    monkeypatch.setattr(keychain_module.sys, "platform", "win32")
    dialog = ClusterSetupDialog(settings=_FakeSettings())
    dialog._select_cluster("Redwood")
    dialog._username_edit.setText("cluster-user")
    dialog._jump_username_edit.setText("physics-user")
    dialog._keychain_check.setChecked(True)
    monkeypatch.setattr(dialog_module, "prompt_for_cluster_credentials", lambda *_: None)
    monkeypatch.setattr(
        dialog_module, "ClusterConnectionCheck", lambda *_a, **_k: pytest.fail("SSH attempted")
    )
    dialog._test_connection()
    dialog.close()


def test_cluster_setup_dialog_hides_keychain_option_without_supported_keyring(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(keychain_module.sys, "platform", "other")
    dialog = ClusterSetupDialog(settings=_FakeSettings())
    dialog._select_cluster("Redwood")
    dialog._keychain_check.setChecked(True)
    dialog._refresh_keychain_controls()

    assert dialog._keychain_row.isHidden() is True
    assert dialog._keychain_check.isChecked() is False
    dialog.close()


def test_cluster_setup_dialog_saves_jump_host_configuration(qapp) -> None:
    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)

    dialog._name_edit.setText("alpha")
    dialog._hostname_edit.setText("alpha.example")
    dialog._username_edit.setText("alice")
    dialog._auth_combo.setCurrentText("Password")
    dialog._jump_enabled_check.setChecked(True)
    dialog._jump_hostname_edit.setText("bastion.example")
    dialog._jump_port_spin.setValue(2222)
    dialog._jump_username_edit.setText("physics-alice")
    dialog._jump_auth_combo.setCurrentText("SSH key")
    dialog._jump_key_path_edit.setText("/keys/physics")
    dialog._working_dir_edit.setText("/work/alice")
    dialog._set_template_path("/templates/slurm.sh")

    dialog._accept_and_save()

    saved = next(config for config in load_cluster_configs(settings) if config.name == "alpha")
    assert saved.jump_host_enabled is True
    assert saved.jump_hostname == "bastion.example"
    assert saved.jump_port == 2222
    assert saved.jump_username == "physics-alice"
    assert saved.jump_auth_method == "key"
    assert saved.jump_key_path == "/keys/physics"
    dialog.close()


@pytest.mark.parametrize("platform", ["darwin", "linux", "win32"])
def test_cluster_setup_dialog_saves_keychain_setting_for_eligible_redwood(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
) -> None:
    monkeypatch.setattr(keychain_module.sys, "platform", platform)
    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)
    dialog._select_cluster("Redwood")
    dialog._keychain_check.setChecked(True)

    dialog._accept_and_save()

    saved = next(config for config in load_cluster_configs(settings) if config.name == "Redwood")
    assert saved.use_macos_keychain_passwords is True
    dialog.close()


def test_cluster_setup_dialog_test_connection_uses_ssh_client(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())

    infos: list[str] = []
    monkeypatch.setattr(dialog_module, "SSHConnection", _FakeConnection)
    monkeypatch.setattr(
        dialog_module, "prompt_for_cluster_credentials", lambda *_args, **_kwargs: SSHCredentials()
    )
    monkeypatch.setattr(
        dialog_module.QMessageBox,
        "information",
        lambda _parent, title, _message: infos.append(title),
    )

    dialog._hostname_edit.setText("alpha.example")
    dialog._username_edit.setText("alice")
    dialog._set_template_path("/templates/slurm.sh")
    dialog._test_connection()

    assert pump_until(lambda: bool(infos), timeout=5.0)
    assert infos == ["Connection successful"]
    dialog.close()


def test_cluster_setup_dialog_test_connection_passes_key_passphrase(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())

    captured_passwords: list[str | None] = []

    class _CaptureConnection(_FakeConnection):
        def connect(self, password: str | None = None) -> None:
            captured_passwords.append(password)
            super().connect(password=password)

    monkeypatch.setattr(dialog_module, "SSHConnection", _CaptureConnection)
    monkeypatch.setattr(
        dialog_module,
        "prompt_for_cluster_credentials",
        lambda *_args, **_kwargs: SSHCredentials(target_secret="my-passphrase"),
    )
    monkeypatch.setattr(
        dialog_module.QMessageBox,
        "information",
        lambda *_args, **_kwargs: None,
    )

    dialog._hostname_edit.setText("alpha.example")
    dialog._username_edit.setText("alice")
    dialog._set_template_path("/templates/slurm.sh")
    dialog._auth_combo.setCurrentText("SSH key")
    dialog._test_connection()

    assert pump_until(lambda: bool(captured_passwords), timeout=5.0)
    assert captured_passwords == ["my-passphrase"]
    dialog.close()


def test_cluster_setup_dialog_test_connection_trusts_unknown_host_key(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())

    infos: list[str] = []
    prompted: list[str] = []

    class _UnknownHostConnection(_FakeConnection):
        attempts = 0

        def connect(self, password: str | None = None) -> None:
            self.__class__.attempts += 1
            if self.__class__.attempts == 1:
                raise SSHUnknownHostKeyError(
                    hostname="alpha.example",
                    port=22,
                    algorithm="ssh-ed25519",
                    fingerprint_sha256="SHA256:test",
                    key_base64="dGVzdA==",
                )
            super().connect(password=password)

    monkeypatch.setattr(dialog_module, "SSHConnection", _UnknownHostConnection)
    monkeypatch.setattr(
        dialog_module,
        "prompt_to_trust_host_key",
        lambda *_args, **_kwargs: prompted.append("yes") or True,
    )
    monkeypatch.setattr(
        dialog_module, "prompt_for_cluster_credentials", lambda *_args, **_kwargs: SSHCredentials()
    )
    monkeypatch.setattr(
        dialog_module.QMessageBox,
        "information",
        lambda _parent, title, _message: infos.append(title),
    )

    dialog._hostname_edit.setText("alpha.example")
    dialog._username_edit.setText("alice")
    dialog._set_template_path("/templates/slurm.sh")
    dialog._test_connection()

    assert pump_until(lambda: bool(infos), timeout=5.0)
    assert prompted == ["yes"]
    assert infos == ["Connection successful"]
    assert (
        dialog._settings.value("trusted_host_keys/SCARF/alpha.example/algorithm", "", str)
        == "ssh-ed25519"
    )
    dialog.close()


def test_cluster_setup_dialog_test_connection_trusts_jump_and_target_host_keys(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())

    infos: list[str] = []
    prompted: list[str] = []

    class _UnknownHostConnection(_FakeConnection):
        attempts = 0

        def connect(self, password: str | None = None, **_kwargs) -> None:
            _ = password
            self.__class__.attempts += 1
            if self.__class__.attempts == 1:
                raise SSHUnknownHostKeyError(
                    hostname="bastion.physics.ox.ac.uk",
                    port=22,
                    algorithm="ssh-ed25519",
                    fingerprint_sha256="SHA256:bastion",
                    key_base64="YmFzdGlvbg==",
                    endpoint="jump",
                )
            if self.__class__.attempts == 2:
                raise SSHUnknownHostKeyError(
                    hostname="glamdring.physics.ox.ac.uk",
                    port=22,
                    algorithm="ssh-ed25519",
                    fingerprint_sha256="SHA256:glamdring",
                    key_base64="Z2xhbWRyaW5n",
                    endpoint="target",
                )
            self.connected = True

    monkeypatch.setattr(dialog_module, "SSHConnection", _UnknownHostConnection)
    monkeypatch.setattr(
        dialog_module,
        "prompt_to_trust_host_key",
        lambda _parent, _config, exc: prompted.append(exc.endpoint) or True,
    )
    monkeypatch.setattr(
        dialog_module,
        "prompt_for_cluster_credentials",
        lambda *_args, **_kwargs: SSHCredentials(target_secret="glam", jump_secret="phys"),
    )
    monkeypatch.setattr(
        dialog_module.QMessageBox,
        "information",
        lambda _parent, title, _message: infos.append(title),
    )

    dialog._select_cluster("Redwood")
    dialog._username_edit.setText("glam-user")
    dialog._jump_username_edit.setText("phys-user")
    dialog._test_connection()

    assert pump_until(lambda: bool(infos), timeout=5.0)
    assert prompted == ["jump", "target"]
    assert infos == ["Connection successful"]
    assert (
        dialog._settings.value(
            "trusted_host_keys/Redwood/jump/bastion.physics.ox.ac.uk/algorithm",
            "",
            str,
        )
        == "ssh-ed25519"
    )
    assert (
        dialog._settings.value(
            "trusted_host_keys/Redwood/glamdring.physics.ox.ac.uk/algorithm",
            "",
            str,
        )
        == "ssh-ed25519"
    )
    dialog.close()


def test_cluster_setup_dialog_remove_cluster_and_auth_controls(qapp) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())

    dialog._add_cluster()
    assert dialog._cluster_list.count() >= 2

    dialog._auth_combo.setCurrentText("Password")
    dialog._refresh_auth_controls()
    assert dialog._key_path_edit.isEnabled() is False

    dialog._remove_cluster()
    assert dialog._cluster_list.count() >= 1
    dialog.close()


def test_cluster_setup_dialog_validation_blocks_invalid_save(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())

    warnings: list[str] = []
    monkeypatch.setattr(
        dialog_module.QMessageBox,
        "warning",
        lambda _parent, title, _message: warnings.append(title),
    )

    dialog._name_edit.setText("alpha")
    dialog._hostname_edit.setText("")
    dialog._username_edit.setText("")
    dialog._set_template_path("")

    dialog._accept_and_save()

    assert warnings == ["Invalid cluster configuration"]
    dialog.close()


def test_cluster_setup_dialog_username_change_can_sync_working_dir(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
    answered_choices,
) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())
    dialog._last_username = "carol"

    # The stub answers with the default, Update directory.
    dialog._username_edit.setText("alice")
    dialog._working_dir_edit.setText("/work4/isis/carol")
    dialog._maybe_sync_working_dir_for_username()

    assert dialog._working_dir_edit.text() == "/work4/isis/alice"
    (prompt,) = answered_choices
    assert prompt["choices"] == [("update", "Update directory"), ("keep", "Keep directory")]
    assert (prompt["default"], prompt["escape"]) == ("update", "keep")

    monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_k: "keep")
    dialog._username_edit.setText("bob")
    dialog._maybe_sync_working_dir_for_username()

    assert dialog._working_dir_edit.text() == "/work4/isis/alice"
    dialog.close()


def test_cluster_setup_dialog_saves_default_mem_per_cpu_for_slurm(qapp) -> None:
    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)

    dialog._name_edit.setText("alpha")
    dialog._hostname_edit.setText("alpha.example")
    dialog._username_edit.setText("alice")
    dialog._set_template_path("/templates/slurm.sh")
    dialog._default_mem_per_cpu_check.setChecked(True)
    dialog._default_mem_per_cpu_edit.setValue(6.0)

    dialog._accept_and_save()

    alpha = next(config for config in load_cluster_configs(settings) if config.name == "alpha")
    assert alpha.default_mem_per_cpu_gb == 6.0
    dialog.close()


def test_cluster_setup_dialog_default_mem_per_cpu_is_unset_by_default(qapp) -> None:
    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)

    dialog._name_edit.setText("alpha")
    dialog._hostname_edit.setText("alpha.example")
    dialog._username_edit.setText("alice")
    dialog._set_template_path("/templates/slurm.sh")

    assert dialog._default_mem_per_cpu_check.isChecked() is False
    assert dialog._default_mem_per_cpu_edit.isEnabled() is False

    dialog._accept_and_save()

    alpha = next(config for config in load_cluster_configs(settings) if config.name == "alpha")
    assert alpha.default_mem_per_cpu_gb is None
    dialog.close()


def test_cluster_setup_dialog_hides_default_mem_per_cpu_for_addqueue(qapp) -> None:
    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)

    dialog._name_edit.setText("glamdring")
    dialog._hostname_edit.setText("glamdring.physics.ox.ac.uk")
    dialog._username_edit.setText("alice")
    dialog._default_mem_per_cpu_check.setChecked(True)
    dialog._default_mem_per_cpu_edit.setValue(6.0)
    dialog._queue_system_combo.setCurrentText("ADDQUEUE")
    dialog._walltime_edit.setText("")
    dialog._submit_command_edit.setText("/bin/addqueue")

    assert dialog._default_mem_per_cpu_check.isHidden() is True
    assert dialog._default_mem_per_cpu_edit.isHidden() is True

    dialog._accept_and_save()

    saved = next(config for config in load_cluster_configs(settings) if config.name == "glamdring")
    assert saved.default_mem_per_cpu_gb is None
    dialog.close()


def test_cluster_setup_dialog_round_trips_default_mem_per_cpu(qapp) -> None:
    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)
    dialog._name_edit.setText("alpha")
    dialog._hostname_edit.setText("alpha.example")
    dialog._username_edit.setText("alice")
    dialog._set_template_path("/templates/slurm.sh")
    dialog._default_mem_per_cpu_check.setChecked(True)
    dialog._default_mem_per_cpu_edit.setValue(7.5)
    dialog._accept_and_save()
    dialog.close()

    reopened = ClusterSetupDialog(settings=settings)
    reopened._select_cluster("alpha")

    assert reopened._default_mem_per_cpu_check.isChecked() is True
    assert reopened._default_mem_per_cpu_edit.value() == 7.5
    reopened.close()


def _fill_valid_cluster(dialog: ClusterSetupDialog, name: str = "PSI") -> None:
    dialog._name_edit.setText(name)
    dialog._hostname_edit.setText("login.psi.example")
    dialog._username_edit.setText("dana")


def _set_queue_cell(dialog: ClusterSetupDialog, row: int, column: int, text: str) -> None:
    dialog._queue_table.item(row, column).setText(text)


def test_cluster_setup_dialog_saves_queues_with_overrides(qapp) -> None:
    from mufinder.domain.cluster import ClusterQueue

    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)
    _fill_valid_cluster(dialog)

    dialog._add_queue()
    _set_queue_cell(dialog, 0, dialog_module._QUEUE_NAME_COLUMN, "hourly")
    _set_queue_cell(dialog, 0, dialog_module._QUEUE_WALLTIME_COLUMN, "00:59:00")
    _set_queue_cell(dialog, 0, dialog_module._QUEUE_MAX_WALLTIME_COLUMN, "01:00:00")
    dialog._add_queue()
    _set_queue_cell(dialog, 1, dialog_module._QUEUE_NAME_COLUMN, "daily")
    _set_queue_cell(dialog, 1, dialog_module._QUEUE_WALLTIME_COLUMN, "12:00:00")
    _set_queue_cell(dialog, 1, dialog_module._QUEUE_MAX_WALLTIME_COLUMN, "1-00:00:00")
    _set_queue_cell(dialog, 1, dialog_module._QUEUE_CORES_COLUMN, "88")
    _set_queue_cell(dialog, 1, dialog_module._QUEUE_MEMORY_COLUMN, "8")
    _set_queue_cell(dialog, 1, dialog_module._QUEUE_EXECUTABLE_COLUMN, "/opt/castep/castep.mpi")
    _set_queue_cell(dialog, 1, dialog_module._QUEUE_TEMPLATE_COLUMN, "/templates/daily.sh")
    assert [
        dialog._default_queue_combo.itemText(i) for i in range(dialog._default_queue_combo.count())
    ] == [
        "hourly",
        "daily",
    ]
    dialog._default_queue_combo.setCurrentText("daily")

    dialog._accept_and_save()

    saved = next(config for config in load_cluster_configs(settings) if config.name == "PSI")
    assert saved.default_queue_name == "daily"
    assert saved.queues == (
        ClusterQueue(name="hourly", default_walltime="00:59:00", max_walltime="01:00:00"),
        ClusterQueue(
            name="daily",
            default_walltime="12:00:00",
            max_walltime="1-00:00:00",
            cores_per_node=88,
            default_mem_per_cpu_gb=8.0,
            castep_executable="/opt/castep/castep.mpi",
            template_script_path="/templates/daily.sh",
        ),
    )
    dialog.close()


def test_cluster_setup_dialog_shows_a_single_queue_profile_as_one_row(qapp) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())

    dialog._select_cluster("Redwood")

    assert dialog._queue_table.rowCount() == 1
    assert dialog._queue_table.item(0, dialog_module._QUEUE_NAME_COLUMN).text() == "redwood"
    assert dialog._default_queue_combo.currentText() == "redwood"
    assert dialog._queue_table.isColumnHidden(dialog_module._QUEUE_TEMPLATE_COLUMN) is True
    memory_header = dialog._queue_table.horizontalHeaderItem(dialog_module._QUEUE_MEMORY_COLUMN)
    assert memory_header.text() == "Memory per core (GB)"
    dialog.close()


def test_cluster_setup_dialog_addqueue_queue_memory_is_per_core(qapp) -> None:
    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)
    dialog._select_cluster("Redwood")
    dialog._username_edit.setText("charlie")
    dialog._jump_username_edit.setText("charlie")
    _set_queue_cell(dialog, 0, dialog_module._QUEUE_MEMORY_COLUMN, "15")

    dialog._accept_and_save()

    saved = next(config for config in load_cluster_configs(settings) if config.name == "Redwood")
    (queue,) = saved.queues
    assert (queue.name, queue.default_memory_gb, queue.default_mem_per_cpu_gb) == (
        "redwood",
        15.0,
        None,
    )
    dialog.close()


@pytest.mark.parametrize(
    ("column", "text", "expected"),
    [
        (dialog_module._QUEUE_NAME_COLUMN, "two words", "is not a queue name"),
        (dialog_module._QUEUE_NAME_COLUMN, "", "has no name"),
        (dialog_module._QUEUE_MAX_WALLTIME_COLUMN, "forever", "is not a walltime"),
        (dialog_module._QUEUE_WALLTIME_COLUMN, "2-00:00:00", "longer than the 1-00:00:00 maximum"),
        (
            dialog_module._QUEUE_MAX_WALLTIME_COLUMN,
            "06:00:00",
            "uses the cluster's default walltime",
        ),
        (
            dialog_module._QUEUE_CORES_COLUMN,
            "many",
            "cores per node must be a positive whole number",
        ),
        (dialog_module._QUEUE_MEMORY_COLUMN, "-1", "memory must be a positive number of GB"),
    ],
)
def test_cluster_setup_dialog_refuses_invalid_queues(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
    column: int,
    text: str,
    expected: str,
) -> None:
    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)
    warnings: list[str] = []
    monkeypatch.setattr(
        dialog_module.QMessageBox, "warning", lambda _p, _t, message: warnings.append(message)
    )
    _fill_valid_cluster(dialog)
    dialog._add_queue()
    _set_queue_cell(dialog, 0, dialog_module._QUEUE_MAX_WALLTIME_COLUMN, "1-00:00:00")
    _set_queue_cell(dialog, 0, column, text)

    dialog._accept_and_save()

    assert len(warnings) == 1 and expected in warnings[0]
    assert "PSI" not in [config.name for config in load_cluster_configs(settings)]
    dialog.close()


def test_cluster_setup_dialog_refuses_duplicate_queue_names(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())
    warnings: list[str] = []
    monkeypatch.setattr(
        dialog_module.QMessageBox, "warning", lambda _p, _t, message: warnings.append(message)
    )
    _fill_valid_cluster(dialog)
    dialog._add_queue()
    dialog._add_queue()
    _set_queue_cell(dialog, 1, dialog_module._QUEUE_NAME_COLUMN, "queue")

    dialog._accept_and_save()

    assert warnings and "The queue 'queue' is listed twice." in warnings[0]
    dialog.close()


def test_cluster_setup_dialog_keeps_edits_when_switching_clusters(qapp) -> None:
    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)
    dialog._username_edit.setText("scarf-user")
    dialog._add_queue()

    dialog._select_cluster("Redwood")
    dialog._select_cluster("SCARF")

    assert dialog._username_edit.text() == "scarf-user"
    assert dialog._queue_table.rowCount() == 1
    dialog.close()


def test_cluster_setup_dialog_stays_on_a_cluster_with_invalid_queues(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())
    warnings: list[str] = []
    monkeypatch.setattr(
        dialog_module.QMessageBox, "warning", lambda _p, title, _m: warnings.append(title)
    )
    dialog._add_queue()
    _set_queue_cell(dialog, 0, dialog_module._QUEUE_CORES_COLUMN, "lots")

    dialog._select_cluster("Redwood")

    assert warnings == ["Invalid queue settings"]
    assert dialog._name_edit.text() == "SCARF"
    assert dialog._cluster_list.currentItem().text() == "SCARF"
    assert dialog._queue_table.item(0, dialog_module._QUEUE_CORES_COLUMN).text() == "lots"
    dialog.close()


def test_cluster_setup_dialog_remove_queue_is_confirmed(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
    confirmed_destructive_actions: list[dict[str, str]],
) -> None:
    from mufinder.app import workflow_table_utils

    dialog = ClusterSetupDialog(settings=_FakeSettings())
    dialog._select_cluster("Redwood")
    dialog._queue_table.selectRow(0)

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: False)
    dialog._remove_queue()
    assert dialog._queue_table.rowCount() == 1

    monkeypatch.undo()
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: True)
    dialog._queue_table.selectRow(0)
    dialog._remove_queue()
    assert dialog._queue_table.rowCount() == 0
    assert dialog._default_queue_combo.isEnabled() is False
    dialog.close()


def test_cluster_setup_dialog_remove_cluster_is_confirmed(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
    confirmed_destructive_actions: list[dict[str, str]],
) -> None:
    from mufinder.app import workflow_table_utils

    dialog = ClusterSetupDialog(settings=_FakeSettings())

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: False)
    dialog._remove_cluster()
    assert dialog._cluster_list.count() == 2

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: True)
    dialog._remove_cluster()
    assert [dialog._cluster_list.item(i).text() for i in range(dialog._cluster_list.count())] == [
        "Redwood"
    ]
    assert dialog._name_edit.text() == "Redwood"
    dialog.close()


@pytest.mark.parametrize("key", ["delete", "backspace"])
def test_cluster_setup_dialog_delete_keys_remove_the_selected_cluster_and_queue(
    qapp,
    key: str,
    confirmed_destructive_actions: list[dict[str, str]],
) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeySequence

    dialog = ClusterSetupDialog(settings=_FakeSettings())
    sequence = (
        QKeySequence(QKeySequence.StandardKey.Delete)
        if key == "delete"
        else QKeySequence(Qt.Key.Key_Backspace)
    )

    list_shortcut = next(s for s in dialog._cluster_list_shortcuts if s.key() == sequence)
    assert list_shortcut.context() == Qt.ShortcutContext.WidgetShortcut
    list_shortcut.activated.emit()
    assert dialog._cluster_list.count() == 1

    dialog._queue_table.selectRow(0)
    queue_shortcut = next(s for s in dialog._queue_table_shortcuts if s.key() == sequence)
    assert queue_shortcut.context() == Qt.ShortcutContext.WidgetShortcut
    queue_shortcut.activated.emit()
    assert dialog._queue_table.rowCount() == 0
    assert [prompt["title"] for prompt in confirmed_destructive_actions] == [
        "Remove cluster",
        "Remove queue",
    ]
    dialog.close()


def test_cluster_setup_dialog_duplicates_a_cluster(qapp) -> None:
    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)
    dialog._select_cluster("Redwood")

    dialog._duplicate_cluster()

    assert dialog._name_edit.text() == "Redwood copy"
    assert dialog._hostname_edit.text() == "glamdring.physics.ox.ac.uk"
    assert dialog._queue_table.rowCount() == 1
    assert [dialog._cluster_list.item(i).text() for i in range(dialog._cluster_list.count())] == [
        "SCARF",
        "Redwood",
        "Redwood copy",
    ]
    dialog.close()


def test_cluster_setup_dialog_list_follows_name_edits(qapp) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())

    dialog._name_edit.setFocus()
    dialog._name_edit.selectAll()
    from PySide6.QtTest import QTest

    QTest.keyClicks(dialog._name_edit, "PSI")

    assert dialog._cluster_list.item(0).text() == "PSI"
    dialog.close()


def test_cluster_setup_dialog_renaming_the_default_queue_keeps_it_default(qapp) -> None:
    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)
    _fill_valid_cluster(dialog)
    dialog._add_queue()
    dialog._add_queue()
    _set_queue_cell(dialog, 0, dialog_module._QUEUE_NAME_COLUMN, "hourly")
    _set_queue_cell(dialog, 1, dialog_module._QUEUE_NAME_COLUMN, "daily")
    dialog._default_queue_combo.setCurrentText("daily")

    _set_queue_cell(dialog, 1, dialog_module._QUEUE_NAME_COLUMN, "day")
    assert dialog._default_queue_combo.currentText() == "day"

    # Renaming another queue leaves the default alone.
    _set_queue_cell(dialog, 0, dialog_module._QUEUE_NAME_COLUMN, "hour")
    assert dialog._default_queue_combo.currentText() == "day"

    dialog._accept_and_save()
    saved = next(config for config in load_cluster_configs(settings) if config.name == "PSI")
    assert saved.default_queue_name == "day"
    assert [queue.name for queue in saved.queues] == ["hour", "day"]
    dialog.close()


def test_cluster_setup_dialog_loads_redwood_accounting_default(qapp) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())
    dialog._select_cluster("Redwood")
    assert dialog._accounting_command_edit.text() == "/usr/local/shared/slurm/bin/sacct"
    dialog.close()


def test_saved_clusters_rows_keep_their_height_with_accessibility_on(restore_app_theme) -> None:  # noqa: ANN001
    from mufinder.app import theme as theme_module

    theme_module.apply_theme(restore_app_theme, theme_module.THEME_LIGHT)
    # A screen reader bridge (as on GNOME) lays the rows out when the current
    # row is set; set before the list is styled, the rows stayed bare-font apart.
    settings = _FakeSettings()
    scarf = load_cluster_config(settings, "SCARF")
    save_cluster_configs(
        settings, [replace(scarf, name=name) for name in ("Alpha", "Beta", "Gamma")]
    )
    with accessibility_active():
        dialog = ClusterSetupDialog(settings=settings)
        dialog.show()
        QApplication.processEvents()

        rows = dialog._cluster_list.count()
        assert rows >= 3
        assert_rows_laid_out_at_their_height(dialog._cluster_list, rows)
        assert dialog._cluster_list.sizeHintForRow(0) > dialog._cluster_list.fontMetrics().height()
        dialog.hide()
        dialog.deleteLater()
        QApplication.processEvents()


# Node groups: the compute nodes a submission is checked against.


def _node_rows(dialog: ClusterSetupDialog) -> list[tuple[str, str, str]]:
    table = dialog._node_table
    return [
        tuple(table.item(row, column).text() for column in range(3))
        for row in range(table.rowCount())
    ]


def _set_node_cell(dialog: ClusterSetupDialog, row: int, column: int, text: str) -> None:
    dialog._node_table.item(row, column).setText(text)


def test_cluster_setup_dialog_lists_node_groups_for_slurm_and_addqueue(qapp) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())

    # SCARF is a SLURM profile: its node list is shown and editable too.
    assert dialog._queue_system_combo.currentText() == "SLURM"
    assert _node_rows(dialog) == [("388", "64", "257"), ("66", "384", "1536")]
    assert [dialog._node_table.horizontalHeaderItem(column).text() for column in range(3)] == [
        "Nodes",
        "Processes per node",
        "Memory per node (GB)",
    ]
    assert dialog._node_table.accessibleName() == "Node groups"

    dialog._select_cluster("Redwood")
    assert _node_rows(dialog) == [("1", "32", "155"), ("18", "32", "190"), ("28", "64", "510")]

    dialog._queue_system_combo.setCurrentText("SLURM")
    assert not dialog._add_node_group_button.isHidden()
    assert dialog._node_table.rowCount() == 3
    dialog.close()


def test_cluster_setup_dialog_saves_node_groups_with_memory(qapp) -> None:
    from mufinder.domain.cluster import ClusterNodeGroup

    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)
    _fill_valid_cluster(dialog)
    dialog._cores_per_node_spin.setValue(48)

    dialog._add_node_group_button.click()
    # A new group starts as one node of the profile's cores per node, memory unknown.
    assert _node_rows(dialog)[-1] == ("1", "48", "")
    _set_node_cell(dialog, 2, dialog_module._NODE_COUNT_COLUMN, "12")
    _set_node_cell(dialog, 0, dialog_module._NODE_MEMORY_COLUMN, "250.5")
    _set_node_cell(dialog, 1, dialog_module._NODE_MEMORY_COLUMN, "")

    dialog._button_box.button(QDialogButtonBox.StandardButton.Ok).click()

    saved = next(config for config in load_cluster_configs(settings) if config.name == "PSI")
    assert saved.node_groups == (
        ClusterNodeGroup(count=388, processes=64, memory_gb=250.5),
        ClusterNodeGroup(count=66, processes=384),
        ClusterNodeGroup(count=12, processes=48),
    )
    dialog.close()


@pytest.mark.parametrize(
    ("column", "text", "expected"),
    [
        (0, "0", "the number of nodes must be a positive whole number"),
        (0, "", "the number of nodes must be a positive whole number"),
        (1, "1.5", "processes per node must be a positive whole number"),
        (2, "-4", "memory per node must be a positive number of GB"),
        (2, "lots", "memory per node must be a positive number of GB"),
    ],
)
def test_cluster_setup_dialog_refuses_invalid_node_groups(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
    column: int,
    text: str,
    expected: str,
) -> None:
    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)
    warnings: list[str] = []
    monkeypatch.setattr(
        dialog_module.QMessageBox, "warning", lambda _p, _t, message: warnings.append(message)
    )
    _fill_valid_cluster(dialog)
    _set_node_cell(dialog, 1, column, text)

    dialog._accept_and_save()

    assert len(warnings) == 1
    assert f"Cluster 'PSI': The node group in row 2: {expected}." in warnings[0]
    assert "PSI" not in [config.name for config in load_cluster_configs(settings)]
    dialog.close()


def test_cluster_setup_dialog_stays_on_a_cluster_with_invalid_node_groups(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())
    warnings: list[str] = []
    monkeypatch.setattr(
        dialog_module.QMessageBox, "warning", lambda _p, title, _m: warnings.append(title)
    )
    _set_node_cell(dialog, 0, dialog_module._NODE_MEMORY_COLUMN, "lots")

    dialog._select_cluster("Redwood")

    assert warnings == ["Invalid node settings"]
    assert dialog._name_edit.text() == "SCARF"
    assert dialog._tabs.currentWidget() is dialog._node_table.parentWidget()
    assert dialog._node_table.item(0, dialog_module._NODE_MEMORY_COLUMN).text() == "lots"
    dialog.close()


def test_cluster_setup_dialog_keeps_node_edits_when_switching_clusters(qapp) -> None:
    dialog = ClusterSetupDialog(settings=_FakeSettings())
    _set_node_cell(dialog, 0, dialog_module._NODE_MEMORY_COLUMN, "300")

    dialog._select_cluster("Redwood")
    dialog._select_cluster("SCARF")

    assert _node_rows(dialog)[0] == ("388", "64", "300")
    dialog.close()


def test_cluster_setup_dialog_remove_node_group_is_confirmed(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
    confirmed_destructive_actions: list[dict[str, str]],
) -> None:
    prompts: list[str] = []
    dialog = ClusterSetupDialog(settings=_FakeSettings())
    assert not dialog._remove_node_group_button.isEnabled()
    dialog._node_table.selectRow(1)
    assert dialog._remove_node_group_button.isEnabled()

    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda _parent, _title, text, *_a, **_k: prompts.append(text) or False,
    )
    dialog._remove_node_group()
    assert dialog._node_table.rowCount() == 2
    assert prompts == ["Remove the group of 66 × 384-process nodes from this cluster?"]

    monkeypatch.undo()
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: True)
    dialog._node_table.selectRow(1)
    dialog._remove_node_group()
    assert _node_rows(dialog) == [("388", "64", "257")]
    dialog.close()


@pytest.mark.parametrize("key", ["delete", "backspace"])
def test_cluster_setup_dialog_delete_keys_remove_the_selected_node_group(
    qapp,
    key: str,
    confirmed_destructive_actions: list[dict[str, str]],
) -> None:
    from PySide6.QtGui import QKeySequence

    dialog = ClusterSetupDialog(settings=_FakeSettings())
    sequence = (
        QKeySequence(QKeySequence.StandardKey.Delete)
        if key == "delete"
        else QKeySequence(Qt.Key.Key_Backspace)
    )

    shortcut = next(s for s in dialog._node_table_shortcuts if s.key() == sequence)
    assert shortcut.context() == Qt.ShortcutContext.WidgetShortcut
    open_and_take_focus(dialog)
    dialog._tabs.setCurrentWidget(dialog._node_table.parentWidget())
    dialog._node_table.selectRow(0)
    dialog._node_table.setFocus()
    QApplication.processEvents()
    assert QApplication.focusWidget() is dialog._node_table
    press_key(Qt.Key.Key_Delete if key == "delete" else Qt.Key.Key_Backspace)

    assert _node_rows(dialog) == [("66", "384", "1536")]
    assert [prompt["title"] for prompt in confirmed_destructive_actions] == ["Remove node group"]
    dialog.close()


def test_cluster_setup_dialog_keeps_node_memory_exactly(qapp) -> None:
    from mufinder.domain.cluster import ClusterNodeGroup

    settings = _FakeSettings()
    dialog = ClusterSetupDialog(settings=settings)
    _fill_valid_cluster(dialog)
    _set_node_cell(dialog, 0, dialog_module._NODE_MEMORY_COLUMN, "1234.565")
    dialog._select_cluster("Redwood")
    dialog._select_cluster("PSI")

    assert _node_rows(dialog)[0] == ("388", "64", "1234.565")
    dialog._accept_and_save()
    saved = next(config for config in load_cluster_configs(settings) if config.name == "PSI")
    assert saved.node_groups[0] == ClusterNodeGroup(count=388, processes=64, memory_gb=1234.565)
    dialog.close()


# ------------------------------------------------- built-in profile defaults


def _notice_lines(dialog: ClusterSetupDialog) -> list[str]:
    if dialog._defaults_notice.isHidden():
        return []
    return dialog._defaults_list.text().splitlines()


def test_an_old_built_in_profile_shows_how_it_differs_from_the_defaults(qapp) -> None:
    dialog = ClusterSetupDialog(settings=old_scarf_settings())
    dialog.show()
    qapp.processEvents()

    assert dialog._name_edit.text() == "SCARF"
    assert dialog._defaults_notice.isVisible()
    assert (
        dialog._defaults_heading.text()
        == "This profile differs from MuFinder's current defaults for SCARF in 2 settings:"
    )
    assert _notice_lines(dialog) == [
        "Cores per node: 24 (default 64)",
        "Node groups: none (default 2 groups with memory per node)",
    ]
    # Read out with the button, for a screen reader reaching it by Tab.
    assert "Cores per node: 24 (default 64)" in (
        dialog._update_defaults_button.accessibleDescription()
    )

    # Redwood matches its preset, and a custom profile is never compared.
    dialog._select_cluster("Redwood")
    assert _notice_lines(dialog) == []
    dialog._add_button.click()
    assert dialog._name_edit.text() == "Cluster 1"
    assert _notice_lines(dialog) == []
    dialog.close()


def test_the_defaults_notice_follows_edits_to_the_form(qapp) -> None:
    dialog = ClusterSetupDialog(settings=old_scarf_settings())

    dialog._cores_per_node_spin.setValue(64)
    assert _notice_lines(dialog) == ["Node groups: none (default 2 groups with memory per node)"]

    dialog._hostname_edit.setText("old.example.org")
    assert _notice_lines(dialog)[0] == "Host name: old.example.org (default ui1.scarf.rl.ac.uk)"
    dialog._hostname_edit.setText("ui1.scarf.rl.ac.uk")

    dialog._add_node_group_button.click()
    assert _notice_lines(dialog) == [
        "Node groups: 1 group without memory per node (default 2 groups with memory per node)"
    ]
    dialog._remove_node_group_button.click()
    assert _notice_lines(dialog) == ["Node groups: none (default 2 groups with memory per node)"]

    # User settings never count.
    dialog._username_edit.setText("bob")
    dialog._walltime_edit.setText("12:00:00")
    assert len(_notice_lines(dialog)) == 1

    # Renamed, the profile is no longer the built-in one.
    dialog._name_edit.setText("My SCARF")
    assert _notice_lines(dialog) == []
    dialog._name_edit.setText("SCARF")
    assert len(_notice_lines(dialog)) == 1
    dialog.close()


def test_update_to_defaults_asks_first_and_keeps_the_user_settings(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = old_scarf_settings()
    dialog = ClusterSetupDialog(settings=settings)
    prompts: list[tuple[str, str, str]] = []

    def decline(_parent, title, text, _detail="", accept_label="Remove", *_a, **_k):  # noqa: ANN001
        prompts.append((title, text, accept_label))
        return False

    monkeypatch.setattr(dialog_module.workflow_table_utils, "confirm_destructive", decline)
    dialog._update_defaults_button.click()

    assert prompts == [
        (
            "Update to defaults",
            "Update this profile to MuFinder's current defaults for SCARF?",
            "Update to defaults",
        )
    ]
    assert dialog._cores_per_node_spin.value() == 24
    assert dialog._node_table.rowCount() == 0

    monkeypatch.setattr(
        dialog_module.workflow_table_utils, "confirm_destructive", lambda *_a, **_k: True
    )
    dialog._update_defaults_button.click()

    assert dialog._cores_per_node_spin.value() == 64
    assert dialog._node_table.rowCount() == 2
    assert _notice_lines(dialog) == []
    assert dialog._username_edit.text() == "alice"
    assert dialog._working_dir_edit.text() == "/work4/isis/alice"
    assert dialog._walltime_edit.text() == "2-00:00:00"
    # Nothing is saved before OK.
    assert load_cluster_config(settings, "SCARF").cores_per_node == 24

    dialog._button_box.button(QDialogButtonBox.StandardButton.Ok).click()

    saved = load_cluster_config(settings, "SCARF")
    assert saved.cores_per_node == 64
    assert len(saved.node_groups) == 2
    assert saved.username == "alice"
    assert saved.default_walltime == "2-00:00:00"


def test_update_to_defaults_is_dropped_on_cancel(qapp) -> None:
    settings = old_scarf_settings()
    dialog = ClusterSetupDialog(settings=settings)

    dialog._update_defaults_button.click()
    assert dialog._cores_per_node_spin.value() == 64
    dialog._button_box.button(QDialogButtonBox.StandardButton.Cancel).click()

    assert load_cluster_config(settings, "SCARF").cores_per_node == 24
    assert load_cluster_config(settings, "SCARF").node_groups == ()


def test_update_to_defaults_is_reached_and_pressed_from_the_keyboard(qapp) -> None:
    from PySide6.QtWidgets import QPushButton

    dialog = ClusterSetupDialog(settings=old_scarf_settings())
    open_and_take_focus(dialog)
    dialog._cluster_list.setFocus(Qt.FocusReason.TabFocusReason)
    QApplication.processEvents()

    reached = []
    for _ in range(8):
        reached.append(press_key(Qt.Key.Key_Tab))
        if reached[-1] is dialog._update_defaults_button:
            break
    assert reached[-1] is dialog._update_defaults_button
    # The buttons below the cluster list come first, then the notice.
    assert [w.text() for w in reached if isinstance(w, QPushButton)][:3] == [
        "Add",
        "Duplicate",
        "Remove",
    ]
    press_key(Qt.Key.Key_Space)

    assert dialog._cores_per_node_spin.value() == 64
    assert _notice_lines(dialog) == []
    dialog.close()


def _saved_profiles(*configs) -> MemorySettings:  # noqa: ANN002
    settings = MemorySettings()
    save_cluster_configs(settings, list(configs))
    return settings


def test_a_queue_system_switched_in_the_form_creates_no_memory_request(
    qapp, confirmed_destructive_actions: list[dict[str, str]]
) -> None:
    # The SCARF profile requests no memory; ADDQUEUE's field fills with 7.5 GB.
    dialog = ClusterSetupDialog(settings=old_scarf_settings())
    dialog._queue_system_combo.setCurrentText("ADDQUEUE")
    assert "Queue system: ADDQUEUE (default SLURM)" in _notice_lines(dialog)

    dialog._update_defaults_button.click()

    assert "moves to" not in confirmed_destructive_actions[-1]["detail"]
    assert dialog._queue_system_combo.currentText() == "SLURM"
    assert not dialog._default_mem_per_cpu_check.isChecked()
    assert dialog._walltime_edit.text() == "2-00:00:00"
    dialog.close()


def test_a_saved_slurm_redwood_moves_its_memory_and_keeps_a_blank_walltime(
    qapp, confirmed_destructive_actions: list[dict[str, str]]
) -> None:
    redwood = replace(
        _preset("Redwood"), queue_system="SLURM", default_mem_per_cpu_gb=5.25, default_walltime=""
    )
    dialog = ClusterSetupDialog(settings=_saved_profiles(_preset("SCARF"), redwood))
    dialog._select_cluster("Redwood")
    dialog._walltime_edit.setText("")

    dialog._update_defaults_button.click()

    detail = confirmed_destructive_actions[-1]["detail"]
    assert "The queue system changes from SLURM to ADDQUEUE." in detail
    assert (
        "The default memory request of 5.25 GB moves to 'Default memory per core (GB)'." in detail
    )
    assert "walltime:" not in detail
    assert dialog._queue_system_combo.currentText() == "ADDQUEUE"
    assert dialog._default_memory_spin.value() == 5.25
    assert dialog._walltime_edit.text() == ""
    dialog.close()


def test_a_saved_addqueue_scarf_moves_its_memory_to_a_slurm_request(
    qapp, confirmed_destructive_actions: list[dict[str, str]]
) -> None:
    scarf = replace(
        _preset("SCARF"), queue_system="ADDQUEUE", default_memory_gb=9.0, default_walltime=""
    )
    dialog = ClusterSetupDialog(settings=_saved_profiles(scarf, _preset("Redwood")))

    dialog._update_defaults_button.click()

    detail = confirmed_destructive_actions[-1]["detail"]
    assert "The queue system changes from ADDQUEUE to SLURM." in detail
    assert (
        "The default memory request of 9 GB moves to 'Request default memory per CPU (GB)'."
        in detail
    )
    assert "A SLURM profile needs a default walltime: 01:00:00 is used." in detail
    assert dialog._default_mem_per_cpu_check.isChecked()
    assert dialog._default_mem_per_cpu_edit.value() == 9.0
    dialog.close()


def test_the_confirmation_names_the_content_an_update_discards(
    qapp, confirmed_destructive_actions: list[dict[str, str]]
) -> None:
    from mufinder.domain.cluster import ClusterQueue

    scarf = replace(
        _preset("SCARF"),
        cores_per_node=24,
        template_script_text="#!/bin/bash\n{{castep_command}}\n",
        default_queue_name="scarf",
        queues=(ClusterQueue(name="scarf"), ClusterQueue(name="extra", max_walltime="2:00:00")),
        castep_executable="/opt/castep/castep.mpi",
    )
    dialog = ClusterSetupDialog(settings=_saved_profiles(scarf, _preset("Redwood")))

    dialog._update_defaults_button.click()

    assert (
        "This removes the custom template script and the queues 'scarf' and 'extra', and "
        "replaces the CASTEP executable /opt/castep/castep.mpi."
    ) in confirmed_destructive_actions[-1]["detail"]
    dialog.close()


def test_the_difference_list_fits_its_text_after_a_shorter_list(qapp) -> None:
    many = replace(
        _preset("SCARF"),
        hostname="old.example.org",
        port=2222,
        cores_per_node=24,
        node_groups=(),
        castep_executable="/opt/castep",
        submit_command_path="/bin/sbatch",
    )
    dialog = ClusterSetupDialog(
        settings=_saved_profiles(many, replace(_preset("Redwood"), cores_per_node=16))
    )
    dialog.show()
    qapp.processEvents()
    assert dialog._defaults_heading.text().endswith("for SCARF in 6 settings:")
    assert dialog._defaults_scroll.verticalScrollBar().maximum() > 0

    dialog._select_cluster("Redwood")
    qapp.processEvents()

    assert dialog._defaults_heading.text().endswith("for Redwood in 1 setting:")
    line = dialog._defaults_list.fontMetrics().lineSpacing()
    assert dialog._defaults_list.height() <= line + 1
    assert dialog._defaults_scroll.viewport().height() >= dialog._defaults_list.height()
    assert dialog._defaults_scroll.verticalScrollBar().maximum() == 0
    dialog.close()


def test_a_long_difference_wraps_inside_the_notice(qapp) -> None:
    dialog = ClusterSetupDialog(settings=old_scarf_settings())
    dialog.show()
    dialog._cores_per_node_spin.setValue(64)
    dialog._node_table.setRowCount(0)
    dialog._update_defaults_button.click()
    dialog._keyword_shell_init_edit.setText(
        "module purge && module load CASTEP/26.1.1-foss-2025a OpenMPI/5.0 && export OMP=1"
    )
    qapp.processEvents()

    [line] = _notice_lines(dialog)
    assert line.startswith("Keyword shell init: module purge && module load")
    assert "…" in line
    viewport = dialog._defaults_scroll.viewport()
    assert viewport.height() >= dialog._defaults_list.fontMetrics().lineSpacing()
    assert dialog._defaults_list.width() <= viewport.width()
    dialog.close()


def test_the_dialog_opens_no_taller_than_the_notice_needs(qapp) -> None:
    plain = ClusterSetupDialog(settings=_FakeSettings())
    plain.show()
    qapp.processEvents()
    dialog = ClusterSetupDialog(settings=old_scarf_settings())
    dialog.show()
    qapp.processEvents()

    assert dialog._defaults_notice.isVisible()
    # No taller than the requested size or the layout's minimum, whichever is more.
    assert dialog.height() <= max(580, dialog.minimumSizeHint().height())
    # Two short lines and the button add less than a sixth to the dialog's height.
    assert dialog.height() - plain.height() < plain.height() / 6
    plain.close()
    dialog.close()


def test_update_to_defaults_undoes_a_queue_system_switched_in_the_form(qapp) -> None:
    dialog = ClusterSetupDialog(settings=_saved_profiles(_preset("SCARF"), _preset("Redwood")))
    assert _notice_lines(dialog) == []
    dialog._queue_system_combo.setCurrentText("ADDQUEUE")
    assert _notice_lines(dialog) == ["Queue system: ADDQUEUE (default SLURM)"]

    dialog._update_defaults_button.click()

    assert dialog._queue_system_combo.currentText() == "SLURM"
    assert _notice_lines(dialog) == []
    dialog.close()


def test_a_memory_request_made_before_a_switch_survives_the_update(qapp) -> None:
    dialog = ClusterSetupDialog(settings=old_scarf_settings())
    dialog._default_mem_per_cpu_check.setChecked(True)
    dialog._default_mem_per_cpu_edit.setValue(9.0)
    dialog._queue_system_combo.setCurrentText("ADDQUEUE")

    dialog._update_defaults_button.click()

    assert dialog._queue_system_combo.currentText() == "SLURM"
    assert dialog._default_mem_per_cpu_check.isChecked()
    assert dialog._default_mem_per_cpu_edit.value() == 9.0
    dialog.close()
