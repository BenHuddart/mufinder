"""Regression tests for shared workflow table/button helpers.

The button tests assert the exact rendered text/tooltip for every wording
variant in use so that adopting the helper across widgets cannot silently
drift the visible text. The table tests pin down ``create_workflow_table``'s
default chrome (the DL-4 house style) plus every keyword-only option added
for the raw-``QTableWidget`` conversion sites, so future edits cannot
silently change the shared defaults out from under existing callers. The
``SupercellColumn`` tests pin the supercell combo, its choice handling and the
k-point suggestions every supercell workflow table shares.
"""

from __future__ import annotations

import sys
from uuid import uuid4

import pytest
import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent, QObject, QRect, Qt
from PySide6.QtGui import (
    QColor,
    QContextMenuEvent,
    QHelpEvent,
    QKeyEvent,
    QKeySequence,
)
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFrame,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QStyleOptionHeader,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QToolTip,
    QTreeWidgetItem,
)

from mufinder.app.workflow_table_utils import confirm_choice as _real_confirm_choice
from mufinder.app.workflow_table_utils import confirm_destructive as _real_confirm_destructive
from mufinder.app.theme import (
    MAIN_ACTION_PROPERTY,
    apply_base_style,
    current_palette,
    table_gridline,
)
from mufinder.app import workflow_table_utils
from mufinder.app import selection_snapshot as selection_snapshot_module
from mufinder.app.selection_snapshot import SelectionScope
from mufinder.app.workflow_table_utils import (
    format_energy_mev,
    MANAGE_SUPERCELLS_TEXT,
    RowMenuAction,
    SupercellColumn,
    table_natural_width,
    bind_row_context_menu,
    blank_row_name,
    create_tree_table,
    create_workflow_table,
    fill_workflow_table,
    format_table_number,
    format_three_figures,
    format_vector_components,
    name_row_control,
    row_display_name,
    selected_table_rows,
    style_workflow_configure_button,
    workflow_row_status_text,
)
from mufinder.app.param_widgets import create_param_editor
from mufinder.castep_io.schema import get_keyword_spec
from mufinder.castep_io.types import ValueWithUnit
from mufinder.science.kpoint_grids import spacing_from_grid
from tests.support.qt import (
    focus_widget,
    open_and_take_focus,
    press_key,
    press_menu_key_as_on_x11,
    pump_until,
    select_table_rows,
    send_keyboard_context_menu,
    shown_alignment,
)
from tests.support.row_menu import install_fake_menu, open_row_menu


@pytest.fixture()
def button(qapp) -> QPushButton:
    return QPushButton()


def test_create_workflow_table_takes_the_accessible_name(qapp) -> None:
    assert create_workflow_table(("A",), accessible_name="Cutoff Jobs").accessibleName() == (
        "Cutoff Jobs"
    )
    assert create_workflow_table(("A",)).accessibleName() == ""


def test_name_row_control_names_the_row_and_skips_missing_parts(button) -> None:
    name_row_control(button, "Remove", " mu1 ")
    assert button.accessibleName() == "Remove mu1"

    name_row_control(button, "Remove", "")
    assert button.accessibleName() == "Remove"

    name_row_control(button, "Remove", "", row=1)
    assert button.accessibleName() == "Remove row 2"

    name_row_control(button, "Open analysis for", "   ", row=0)
    assert button.accessibleName() == "Open analysis for row 1"

    name_row_control(None, "Remove", "mu1", row=0)


def test_blank_row_name_and_row_display_name_format_labels_and_blank_rows() -> None:
    assert blank_row_name(0) == "row 1"
    assert blank_row_name(2) == "row 3"

    assert row_display_name(" mu1 ", 1) == "mu1"
    assert row_display_name(" mu1 ", 1, quoted=True) == "' mu1 '"
    assert row_display_name("mu1", 1, quoted=True) == "'mu1'"
    assert row_display_name("", 1) == "row 2"
    assert row_display_name("   ", 1, quoted=True) == "row 2"


def test_create_workflow_table_default_chrome(qapp) -> None:
    table = create_workflow_table(("Alpha", "Beta"))
    assert table.frameShape() == QFrame.Shape.NoFrame
    assert table.wordWrap() is False
    assert table.alternatingRowColors() is True
    assert table.selectionBehavior() == QAbstractItemView.SelectionBehavior.SelectRows
    assert table.selectionMode() == QAbstractItemView.SelectionMode.ExtendedSelection
    assert table.editTriggers() == QAbstractItemView.EditTrigger.NoEditTriggers
    assert table.verticalHeader().isHidden() is True
    assert table.horizontalHeader().stretchLastSection() is True
    assert table.horizontalHeader().sectionResizeMode(0) == QHeaderView.ResizeMode.Stretch
    assert table.property("squareTopCorners") == "true"
    assert table.property("tabbedTable") is None


def test_create_workflow_table_resize_to_contents_columns(qapp) -> None:
    table = create_workflow_table(("A", "B", "C"), resize_to_contents_columns=(1,))
    header = table.horizontalHeader()
    assert header.sectionResizeMode(0) == QHeaderView.ResizeMode.Stretch
    assert header.sectionResizeMode(1) == QHeaderView.ResizeMode.ResizeToContents
    assert header.sectionResizeMode(2) == QHeaderView.ResizeMode.Stretch


def test_create_workflow_table_selection_overrides(qapp) -> None:
    table = create_workflow_table(
        ("A",),
        selection_mode=QAbstractItemView.SelectionMode.SingleSelection,
        selection_behavior=QAbstractItemView.SelectionBehavior.SelectItems,
    )
    assert table.selectionMode() == QAbstractItemView.SelectionMode.SingleSelection
    assert table.selectionBehavior() == QAbstractItemView.SelectionBehavior.SelectItems


def test_asset_selection_reads_the_hidden_id_and_restores_or_clears_the_row(qapp) -> None:
    table = create_workflow_table(
        ("Name", "ID"), selection_mode=QAbstractItemView.SelectionMode.SingleSelection
    )
    table.setColumnHidden(1, True)
    table.setRowCount(3)
    asset_id = uuid4()
    for row, name in enumerate(("Missing ID", "Invalid ID", "Saved")):
        table.setItem(row, 0, QTableWidgetItem(name))
    table.setItem(1, 1, QTableWidgetItem("invalid"))
    table.setItem(2, 1, QTableWidgetItem(str(asset_id)))

    assert workflow_table_utils.selected_table_asset_id(table, 1) is None
    for row in (0, 1):
        table.selectRow(row)
        assert workflow_table_utils.selected_table_asset_id(table, 1) is None

    for missing in (None, uuid4()):
        workflow_table_utils.restore_asset_selection(table, 1, asset_id)
        assert selected_table_rows(table) == (2,)
        assert workflow_table_utils.selected_table_asset_id(table, 1) == asset_id

        workflow_table_utils.restore_asset_selection(table, 1, missing)
        assert selected_table_rows(table) == ()
        assert table.currentRow() == -1


def test_create_workflow_table_editable(qapp) -> None:
    table = create_workflow_table(("A",), editable=True)
    assert table.editTriggers() != QAbstractItemView.EditTrigger.NoEditTriggers


def test_create_workflow_table_show_vertical_header(qapp) -> None:
    table = create_workflow_table(("A",), show_vertical_header=True)
    assert table.verticalHeader().isHidden() is False


def test_create_workflow_table_tabbed_corners(qapp) -> None:
    table = create_workflow_table(("A",), corner_style="tabbed")
    assert table.property("squareTopCorners") == "true"
    assert table.property("tabbedTable") == "true"


def test_create_workflow_table_stretch_last_section_and_resize_mode(qapp) -> None:
    table = create_workflow_table(
        ("A", "B"),
        stretch_last_section=False,
        default_resize_mode=QHeaderView.ResizeMode.Interactive,
    )
    header = table.horizontalHeader()
    assert header.stretchLastSection() is False
    assert header.sectionResizeMode(0) == QHeaderView.ResizeMode.Interactive
    assert header.sectionResizeMode(1) == QHeaderView.ResizeMode.Interactive


def test_configure_button_energy_barriers_defaults(button: QPushButton) -> None:
    # Adopter baseline: no noun/used → "for this row." with no "used".
    style_workflow_configure_button(
        button, workflow_label="Energy Barriers", configured=False, locked=False
    )
    assert button.text() == "Configure…"
    assert button.toolTip() == "Configure Energy Barriers parameters for this row."

    style_workflow_configure_button(
        button, workflow_label="Energy Barriers", configured=True, locked=False
    )
    assert button.text() == "Configured…"
    assert button.toolTip() == "Edit custom Energy Barriers parameters for this row."

    style_workflow_configure_button(
        button, workflow_label="Energy Barriers", configured=False, locked=True
    )
    assert button.text() == "Configured…"
    assert button.toolTip() == "Inspect the Energy Barriers parameters for this row."


def test_configure_button_quantum_corrections_defaults(button: QPushButton) -> None:
    style_workflow_configure_button(
        button, workflow_label="Quantum Corrections", configured=False, locked=True
    )
    assert button.text() == "Configured…"
    assert button.toolTip() == "Inspect the Quantum Corrections parameters for this row."


def test_configure_button_relaxation_wording(button: QPushButton) -> None:
    # Relaxation / muon relaxation: label "CASTEP", noun "row", "used" phrasing.
    kwargs = {"workflow_label": "CASTEP", "noun": "row", "used": True}

    style_workflow_configure_button(button, configured=False, locked=False, **kwargs)
    assert button.text() == "Configure…"
    assert button.toolTip() == "Configure CASTEP parameters for this row."

    style_workflow_configure_button(button, configured=True, locked=False, **kwargs)
    assert button.text() == "Configured…"
    assert button.toolTip() == "Edit custom CASTEP parameters for this row."

    style_workflow_configure_button(button, configured=False, locked=True, **kwargs)
    assert button.text() == "Configured…"
    assert button.toolTip() == "Inspect the CASTEP parameters used for this row."


def test_configure_button_uep_wording(button: QPushButton) -> None:
    kwargs = {"workflow_label": "CASTEP", "noun": "UEP source job", "used": True}

    style_workflow_configure_button(button, configured=False, locked=False, **kwargs)
    assert button.text() == "Configure…"
    assert button.toolTip() == "Configure CASTEP parameters for this UEP source job."

    style_workflow_configure_button(button, configured=True, locked=False, **kwargs)
    assert button.text() == "Configured…"
    assert button.toolTip() == "Edit custom CASTEP parameters for this UEP source job."

    style_workflow_configure_button(button, configured=False, locked=True, **kwargs)
    assert button.text() == "Configured…"
    assert button.toolTip() == "Inspect the CASTEP parameters used for this UEP source job."


def test_configure_button_locked_takes_priority_over_configured(button: QPushButton) -> None:
    style_workflow_configure_button(
        button, workflow_label="CASTEP", configured=True, locked=True, noun="row", used=True
    )
    assert button.text() == "Configured…"
    # Locked wins: inspect phrasing, not the edit phrasing.
    assert button.toolTip() == "Inspect the CASTEP parameters used for this row."


@pytest.mark.parametrize(
    ("status", "locked"),
    [
        ("", False),
        ("not generated", False),
        ("Defined", False),
        ("ready", False),
        # An ended row is editable: running it again rebuilds its inputs.
        ("cancelled", False),
        (" Cancelled ", False),
        ("stopped", False),
        ("failed", False),
        ("submitting", True),
        ("queued", True),
        ("running", True),
        ("retrieving", True),
        ("completed", True),
    ],
)
def test_workflow_row_is_locked_is_the_one_locked_row_rule(status: str, locked: bool) -> None:
    assert workflow_table_utils.workflow_row_is_locked(status) is locked


@pytest.mark.parametrize(
    ("status", "submitted"),
    [
        ("", False),
        ("ready", False),
        ("Defined", False),
        ("not generated", False),
        ("failed", True),
        ("stopped", True),
        ("cancelled", True),
        ("running", True),
        ("completed", True),
    ],
)
def test_a_row_has_a_submitted_job_once_its_job_ran(status: str, submitted: bool) -> None:
    """A removal confirmation counts ended rows as submitted, though they are editable."""

    assert workflow_table_utils.workflow_row_has_submitted_job(status) is submitted


def test_workflow_row_status_text_normalizes_and_tolerates_missing_items(qapp) -> None:
    table = create_workflow_table(("Status",))
    table.insertRow(0)
    table.setItem(0, 0, QTableWidgetItem("  Failed  "))
    table.insertRow(1)
    assert workflow_row_status_text(table, 0, 0) == "failed"
    assert workflow_row_status_text(table, 1, 0) == ""


@pytest.mark.parametrize(
    ("eligible", "selected", "expected"),
    [(0, 3, ""), (3, 3, ""), (2, 5, " (2 of 5)"), (1, 2, " (1 of 2)"), (0, 0, "")],
)
def test_partial_count_suffix_appears_only_for_a_mixed_selection(
    eligible, selected, expected
) -> None:
    assert workflow_table_utils.partial_count_suffix(eligible, selected) == expected


def _menu_table_with_continue_action(
    qapp, statuses: tuple[str, ...], *, is_enabled, key_for_row=None
):
    table = create_workflow_table(("Label", "Status"))
    for row, status in enumerate(statuses):
        table.insertRow(row)
        table.setItem(row, 0, QTableWidgetItem(f"row_{row}"))
        table.setItem(row, 1, QTableWidgetItem(status))
    continue_emitted: list[list[object]] = []
    bind_row_context_menu(
        table,
        key_for_row=key_for_row
        or (lambda row: item.text() if (item := table.item(row, 0)) else None),
        actions=(
            RowMenuAction(
                text="Continue relaxation…",
                is_enabled=is_enabled,
                trigger=continue_emitted.append,
            ),
        ),
    )
    table.resize(200, 200)
    return table, continue_emitted


def test_bind_row_context_menu_shows_exactly_the_actions_it_is_given(qapp, monkeypatch) -> None:
    install_fake_menu(monkeypatch)
    table, _continue_emitted = _menu_table_with_continue_action(
        qapp, ("failed",), is_enabled=lambda _keys: True
    )

    menu = open_row_menu(table, row=0)

    assert menu is not None
    assert menu.texts() == ["Continue relaxation…"]


def test_bind_row_context_menu_sets_custom_policy_and_no_tooltip(qapp) -> None:
    table, _ = _menu_table_with_continue_action(qapp, ("failed",), is_enabled=bool)

    assert table.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu
    # Each widget sets its own table tooltip; the binding adds none.
    assert table.toolTip() == ""


def test_bind_row_context_menu_selects_the_clicked_row(qapp, monkeypatch) -> None:
    install_fake_menu(monkeypatch)
    table, continue_emitted = _menu_table_with_continue_action(
        qapp, ("failed", "failed"), is_enabled=bool
    )
    table.selectRow(0)

    menu = open_row_menu(table, row=1)
    menu.action("Continue relaxation…").triggered.emit()

    # Right-clicking outside the selection retargets it, so the action describes
    # the row under the cursor rather than the stale selection.
    assert continue_emitted == [["row_1"]]


def test_bind_row_context_menu_keeps_multi_row_selection(qapp, monkeypatch) -> None:
    install_fake_menu(monkeypatch)
    table, continue_emitted = _menu_table_with_continue_action(
        qapp, ("failed", "cancelled"), is_enabled=bool
    )
    table.selectAll()

    menu = open_row_menu(table, row=0)
    menu.action("Continue relaxation…").triggered.emit()

    assert continue_emitted == [["row_0", "row_1"]]


def test_bind_row_context_menu_ignores_clicks_below_the_last_row(qapp, monkeypatch) -> None:
    from PySide6.QtCore import QPoint

    fake_menu = install_fake_menu(monkeypatch)
    table, _continue_emitted = _menu_table_with_continue_action(qapp, ("failed",), is_enabled=bool)

    table.customContextMenuRequested.emit(QPoint(10, 5000))

    assert fake_menu.instances == []


def test_bind_row_context_menu_skips_the_key_of_an_unlabelled_row(qapp, monkeypatch) -> None:
    install_fake_menu(monkeypatch)
    holder: dict[str, object] = {}
    table, continue_emitted = _menu_table_with_continue_action(
        qapp,
        ("failed", "failed"),
        is_enabled=bool,
        # Mirrors the real widgets: an empty label yields no submission key.
        key_for_row=lambda row: holder["table"].item(row, 0).text().strip() or None,
    )
    holder["table"] = table
    table.item(1, 0).setText("")
    table.selectAll()

    menu = open_row_menu(table, row=0)
    menu.action("Continue relaxation…").triggered.emit()

    assert continue_emitted == [["row_0"]]


def test_additional_action_enabled_state_is_driven_by_its_own_predicate(qapp, monkeypatch) -> None:
    install_fake_menu(monkeypatch)
    table, _continue_emitted = _menu_table_with_continue_action(
        qapp, ("completed",), is_enabled=lambda keys: len(keys) == 1
    )

    menu = open_row_menu(table, row=0)

    assert menu is not None
    assert menu.action("Continue relaxation…").enabled is True


def test_additional_action_disabled_when_multiple_rows_selected(qapp, monkeypatch) -> None:
    install_fake_menu(monkeypatch)
    table, _continue_emitted = _menu_table_with_continue_action(
        qapp, ("completed", "completed"), is_enabled=lambda keys: len(keys) == 1
    )
    table.selectAll()

    menu = open_row_menu(table, row=0)

    assert menu is not None
    assert menu.action("Continue relaxation…").enabled is False


# ---------------------------------------------------------------------------
# Destructive-action confirmation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("click_accept", "expected"), [(True, True), (False, False)])
def test_confirm_destructive_maps_buttons_and_defaults_to_the_safe_choice(
    restore_app_theme, monkeypatch, click_accept, expected
) -> None:
    from PySide6.QtWidgets import QMessageBox, QWidget

    seen: dict[str, object] = {}

    def _fake_exec(box):
        labels = {button.text(): button for button in box.buttons()}
        seen["labels"] = sorted(labels)
        seen["default"] = box.defaultButton().text()
        seen["escape"] = box.escapeButton().text()
        # The window title is not asserted: macOS message boxes do not show one.
        seen["text"] = (box.text(), box.informativeText())
        box.ensurePolished()
        seen["auto_default"] = {text: button.autoDefault() for text, button in labels.items()}
        chosen = labels["Cancel 2 jobs" if click_accept else "Don't cancel"]
        monkeypatch.setattr(QMessageBox, "clickedButton", lambda _self: chosen)
        return 0

    monkeypatch.setattr(QMessageBox, "exec", _fake_exec)
    apply_base_style(restore_app_theme)

    parent = QWidget()
    result = _real_confirm_destructive(
        parent,
        "Cancel jobs",
        "Cancel 2 jobs?",
        "They are running.",
        "Cancel 2 jobs",
        "Don't cancel",
    )

    assert result is expected
    assert seen["labels"] == ["Cancel 2 jobs", "Don't cancel"]
    assert seen["default"] == "Don't cancel"
    assert seen["escape"] == "Don't cancel"
    assert seen["text"] == ("Cancel 2 jobs?", "They are running.")
    # The safe default keeps the fill: the destructive button never becomes the default.
    assert seen["auto_default"] == {"Cancel 2 jobs": False, "Don't cancel": True}


def test_confirm_destructive_puts_a_long_list_behind_show_details(qapp, monkeypatch) -> None:
    from PySide6.QtWidgets import QMessageBox, QWidget

    seen: dict[str, object] = {}

    def _fake_exec(box):
        seen["detailed"] = box.detailedText()
        seen["size_grip"] = box.isSizeGripEnabled()
        # Show details… is a helper: it never takes the default from the safe answer.
        details = next(b for b in box.buttons() if b.text() == "Show details…")
        seen["details_auto_default"] = details.autoDefault()
        return 0

    monkeypatch.setattr(QMessageBox, "exec", _fake_exec)

    assert (
        _real_confirm_destructive(
            QWidget(),
            "Confirm remote deletion",
            "Delete all existing remote job directories?",
            accept_label="Delete 2 directories",
            detailed_text="- /a\n- /b",
        )
        is False
    )
    assert seen == {
        "detailed": "- /a\n- /b",
        "size_grip": True,
        "details_auto_default": False,
    }


def test_prompt_text_names_accept_button_supports_echo_mode_and_keys(
    restore_app_theme, monkeypatch
) -> None:
    from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLineEdit, QPushButton

    from mufinder.app.theme import apply_theme
    from mufinder.app.workflow_table_utils import _TextPromptDialog, prompt_text
    from tests.support.qt import open_and_take_focus, press_key

    apply_theme(restore_app_theme, "light")

    # Accepted with initial text edited, password echo mode, Enter accepts, Escape cancels.
    dialog = _TextPromptDialog(
        None,
        "SCARF password",
        "Enter SCARF password:",
        accept_label="Connect",
        text="initial",
        echo_mode=QLineEdit.EchoMode.Password,
    )
    ok_button = dialog._buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert ok_button is not None
    assert ok_button.text() == "Connect"
    assert ok_button.isDefault() is True
    assert dialog._input.echoMode() == QLineEdit.EchoMode.Password
    assert dialog._input.text() == "initial"
    assert dialog._input.selectedText() == "initial"

    # A helper button added to the dialog does not steal Enter from the default accept button.
    helper = QPushButton("Help", dialog)
    dialog.layout().insertWidget(1, helper)
    open_and_take_focus(dialog)
    try:
        helper.setFocus()
        restore_app_theme.processEvents()
        assert ok_button.isDefault() is True
        press_key(Qt.Key.Key_Return)
        assert dialog.result() == QDialog.DialogCode.Accepted
    finally:
        dialog.close()

    # Escape cancels.
    escape_dialog = _TextPromptDialog(
        None, "Rename site", "Name:", accept_label="Rename", text="site 1"
    )
    open_and_take_focus(escape_dialog)
    try:
        press_key(Qt.Key.Key_Escape)
        assert escape_dialog.result() == QDialog.DialogCode.Rejected
    finally:
        escape_dialog.close()

    # Module-level prompt_text returns (text, True) on accept and ("", False) on cancel.
    def _accept_exec(dlg: _TextPromptDialog) -> int:
        assert dlg.windowTitle() == "Create analysis workspace"
        assert dlg._buttons.button(QDialogButtonBox.StandardButton.Ok).text() == "Create workspace"
        dlg._input.setText("My workspace")
        return int(QDialog.DialogCode.Accepted)

    monkeypatch.setattr(_TextPromptDialog, "exec", _accept_exec)
    assert prompt_text(
        None,
        "Create analysis workspace",
        "Workspace name",
        accept_label="Create workspace",
        text="default",
    ) == ("My workspace", True)

    monkeypatch.setattr(_TextPromptDialog, "exec", lambda _dlg: int(QDialog.DialogCode.Rejected))
    assert prompt_text(
        None,
        "Rename site",
        "Name:",
        accept_label="Rename",
        text="site 1",
    ) == ("", False)


def test_prompt_text_returns_cancelled_when_parent_destroyed_during_exec(qapp) -> None:
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QWidget

    from mufinder.app.workflow_table_utils import prompt_text

    parent = QWidget()
    QTimer.singleShot(1, parent.deleteLater)
    assert prompt_text(
        parent,
        "Rename site",
        "Name:",
        accept_label="Rename",
        text="site 1",
    ) == ("", False)


def test_reserve_button_width_keeps_button_width_stable(qapp) -> None:
    from PySide6.QtWidgets import QPushButton

    from mufinder.app.workflow_table_utils import reserve_button_width

    button = QPushButton("Generate cutoffs")
    reserve_button_width(button, "Generate cutoffs", "Generate 9999 cutoffs")
    width_initial = button.minimumWidth()
    assert width_initial >= button.sizeHint().width()

    button.setText("Generate 1 cutoff")
    assert button.minimumWidth() == width_initial
    button.setText("Generate 123 cutoffs")
    assert button.sizeHint().width() <= width_initial


def _long_details() -> str:
    sentence = "The scheduler refused the job because /scratch/user/" + "very_long_folder_" * 12
    return "\n".join(f"{index}: {sentence} and gave no further reason." for index in range(300))


#: Lines above the details, so that a short screen cannot hold the box with them open.
_LONG_LEAD = "\n".join(f"Job {index} was refused by the scheduler." for index in range(8))


def _ask_with_details():
    return _real_confirm_choice(
        None,
        "Run again",
        "Run 3 jobs again?",
        [("run", "Run again"), ("cancel", "Cancel")],
        default="run",
        escape="cancel",
        detail=_LONG_LEAD,
        detailed_text=_long_details(),
    )


def _warn_with_details():
    from mufinder.app.cluster_ui_utils import show_detailed_warning

    checks = _LONG_LEAD.splitlines()
    show_detailed_warning(
        None, "Jobs not started", "3 jobs were not started.", checks, _long_details()
    )
    return None


class _ShortScreen:
    """A screen whose work area is shorter than a box with its details open."""

    def __init__(self, height: int) -> None:
        self._area = QRect(0, 0, 1200, height)

    def availableGeometry(self) -> QRect:  # noqa: N802 - Qt's name
        return self._area

    def geometry(self) -> QRect:
        return self._area


@pytest.mark.parametrize("short_screen", [False, True], ids=["screen", "short-screen"])
@pytest.mark.parametrize(
    ("show_box", "default", "after_enter"),
    [(_ask_with_details, "Run again", "run"), (_warn_with_details, "OK", None)],
    ids=["question", "warning"],
)
def test_a_box_with_details_names_its_toggle_keeps_enter_and_stays_on_screen(
    qapp, monkeypatch, show_box, default, after_enter, short_screen
) -> None:
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QMessageBox

    from mufinder.app.screen_utils import available_screen_area

    if short_screen:
        screen = _ShortScreen(320)
        monkeypatch.setattr(QMessageBox, "screen", lambda _box: screen)
    seen: dict[str, object] = {}

    def _drive() -> None:
        box = QApplication.activeModalWidget()
        if not isinstance(box, QMessageBox) or not box.isVisible():
            return
        poll.stop()
        try:
            _inspect(box)
        except Exception as error:  # an exception would leave the modal box open
            seen["error"] = repr(error)
        if box.isVisible():
            box.reject()

    def _inspect(box: QMessageBox) -> None:
        QTest.qWait(20)
        (toggle,) = [b for b in box.buttons() if b.text().startswith(("Show", "Hide"))]
        seen["closed"] = (toggle.text(), toggle.accessibleName(), toggle.autoDefault())
        # Low on the screen, so opening the details would take it past the bottom.
        area = available_screen_area(box.screen())
        box.move(box.x(), area.bottom() - box.frameGeometry().height())
        toggle.setFocus()
        QTest.keyClick(toggle, Qt.Key.Key_Space)
        QTest.qWait(50)
        view = box.findChild(QTextEdit)
        seen["open"] = toggle.text()
        seen["inside"] = area.contains(box.frameGeometry())
        seen["wraps"] = view.horizontalScrollBar().maximum() == 0
        seen["scrolls"] = view.verticalScrollBar().maximum() > 0
        seen["default"] = box.defaultButton().text()
        # Enter on the toggle presses the box's default, not the toggle.
        QTest.keyClick(toggle, Qt.Key.Key_Return)
        QTest.qWait(20)
        seen["open after enter"] = box.isVisible()

    # A timer this test owns and stops, so it never answers a later test's box.
    poll = QTimer()
    poll.setInterval(10)
    poll.timeout.connect(_drive)
    poll.start()
    try:
        result = show_box()
    finally:
        poll.stop()

    assert seen == {
        "closed": ("Show details…", "Show details…", False),
        "open": "Hide details",
        "inside": True,
        "wraps": True,
        "scrolls": True,
        "default": default,
        "open after enter": False,
    }
    assert result == after_enter


def _button_rect_in_box(box, button) -> QRect:
    return QRect(button.mapTo(box, button.rect().topLeft()), button.size())


def _drive_modal_box(show_box, inspect_box):
    """Run ``show_box()`` and invoke ``inspect_box(box)`` once the modal box is visible."""

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QMessageBox

    seen: dict[str, object] = {}

    def _step() -> None:
        box = QApplication.activeModalWidget()
        if not isinstance(box, QMessageBox) or not box.isVisible():
            return
        poll.stop()
        try:
            inspect_box(box, seen)
        except Exception as error:  # an exception would leave the modal box open
            seen["error"] = repr(error)
        if box.isVisible():
            box.reject()

    poll = QTimer()
    poll.setInterval(10)
    poll.timeout.connect(_step)
    poll.start()
    try:
        show_box()
    finally:
        poll.stop()
    return seen


@pytest.mark.parametrize("with_details", [True, False], ids=["with-details", "no-details"])
def test_long_message_box_text_fits_a_short_screen_with_buttons_reachable(
    qapp, monkeypatch, with_details: bool
) -> None:
    from PySide6.QtWidgets import QMessageBox, QScrollArea

    from mufinder.app.cluster_ui_utils import show_detailed_warning
    from mufinder.app.screen_utils import available_screen_area

    screen = _ShortScreen(320)
    monkeypatch.setattr(QMessageBox, "screen", lambda _box: screen)
    long_main = "\n".join(
        f"Main paragraph line {index} explaining what went wrong in detail." for index in range(15)
    )
    long_checks = [f"Check item {index} with extra guidance for the user." for index in range(15)]

    def _show() -> None:
        if with_details:
            show_detailed_warning(None, "Jobs not started", long_main, long_checks, _long_details())
        else:
            _real_confirm_destructive(
                None,
                "Remove rows",
                long_main,
                "\n".join(long_checks),
                accept_label="Remove",
            )

    def _inspect(box: QMessageBox, seen: dict[str, object]) -> None:
        pump_until(
            lambda: (
                box.frameGeometry().height() <= screen.availableGeometry().height()
                and (s := box.findChild(QScrollArea)) is not None
                and s.verticalScrollBar().isVisible()
            )
        )
        area = available_screen_area(box.screen())
        scroll = box.findChild(QScrollArea)
        vbar = scroll.verticalScrollBar() if scroll is not None else None
        vbar_rect = (
            QRect(vbar.mapTo(box, vbar.rect().topLeft()), vbar.size())
            if vbar is not None
            else QRect()
        )
        seen["closed_inside"] = area.contains(box.frameGeometry())
        seen["closed_buttons_visible"] = all(
            box.rect().contains(_button_rect_in_box(box, button)) for button in box.buttons()
        )
        seen["closed_scrolls"] = scroll is not None and scroll.verticalScrollBar().maximum() > 0
        seen["closed_scroll_inside"] = scroll is not None and box.rect().contains(scroll.geometry())
        seen["closed_vbar_inside"] = (
            vbar is not None and vbar.isVisible() and box.rect().contains(vbar_rect)
        )
        if with_details:
            (toggle,) = [b for b in box.buttons() if b.text().startswith(("Show", "Hide"))]
            toggle.click()
            pump_until(
                lambda: (
                    toggle.text() == "Hide details"
                    and box.frameGeometry().height() <= area.height()
                )
            )
            seen["open_inside"] = area.contains(box.frameGeometry())
            seen["open_buttons_visible"] = all(
                box.rect().contains(_button_rect_in_box(box, button)) for button in box.buttons()
            )
            toggle.click()
            pump_until(
                lambda: (
                    toggle.text() == "Show details…"
                    and box.frameGeometry().height() <= area.height()
                )
            )
            seen["reclosed_inside"] = area.contains(box.frameGeometry())
            seen["reclosed_buttons_visible"] = all(
                box.rect().contains(_button_rect_in_box(box, button)) for button in box.buttons()
            )

    seen = _drive_modal_box(_show, _inspect)
    expected: dict[str, object] = {
        "closed_inside": True,
        "closed_buttons_visible": True,
        "closed_scrolls": True,
        "closed_scroll_inside": True,
        "closed_vbar_inside": True,
    }
    if with_details:
        expected.update(
            {
                "open_inside": True,
                "open_buttons_visible": True,
                "reclosed_inside": True,
                "reclosed_buttons_visible": True,
            }
        )
    assert seen == expected


def test_resized_message_box_keeps_user_width_through_details_toggle(qapp) -> None:
    from PySide6.QtWidgets import QMessageBox

    def _inspect(box: QMessageBox, seen: dict[str, object]) -> None:
        pump_until(lambda: box.maximumWidth() > box.width())
        wider = box.width() + 200
        box.resize(wider, box.height())
        qapp.processEvents()
        (toggle,) = [b for b in box.buttons() if b.text().startswith(("Show", "Hide"))]

        toggle.click()
        pump_until(lambda: toggle.text() == "Hide details" and box.width() == wider)
        seen["open_width"] = box.width()

        toggle.click()
        pump_until(lambda: toggle.text() == "Show details…" and box.width() == wider)
        seen["closed_width"] = box.width()

        narrower = wider - 100
        box.resize(narrower, box.height())
        qapp.processEvents()
        toggle.click()
        pump_until(lambda: toggle.text() == "Hide details" and box.width() == narrower)
        seen["resized_again_width"] = box.width()
        seen["expected"] = (wider, wider, narrower)

    seen = _drive_modal_box(_warn_with_details, _inspect)
    assert "error" not in seen
    assert (seen["open_width"], seen["closed_width"], seen["resized_again_width"]) == seen[
        "expected"
    ]


def test_resizing_message_box_back_to_initial_width_is_kept_across_toggle(qapp) -> None:
    from PySide6.QtWidgets import QMessageBox

    def _inspect(box: QMessageBox, seen: dict[str, object]) -> None:
        pump_until(lambda: box.maximumWidth() > box.width())
        initial = box.width()
        box.resize(initial + 150, box.height())
        qapp.processEvents()
        box.resize(initial, box.height())
        qapp.processEvents()
        (toggle,) = [b for b in box.buttons() if b.text().startswith(("Show", "Hide"))]
        toggle.click()
        pump_until(lambda: toggle.text() == "Hide details" and box.maximumWidth() > box.width())
        seen["initial"] = initial
        seen["after_open"] = box.width()

    seen = _drive_modal_box(_warn_with_details, _inspect)
    assert "error" not in seen
    assert seen["after_open"] == seen["initial"]


@pytest.mark.parametrize(
    "screen_width", [1200, 260], ids=["wide-short-screen", "narrow-short-screen"]
)
def test_long_unbroken_labels_stay_readable_in_scrolled_message_box(
    qapp, monkeypatch, screen_width: int
) -> None:
    from PySide6.QtWidgets import QMessageBox, QScrollArea

    screen = _ShortScreen(320)
    screen._area = QRect(0, 0, screen_width, 320)
    monkeypatch.setattr(QMessageBox, "screen", lambda _box: screen)
    labels = "\n".join(f"job_{index:02d}_{'a' * 40}" for index in range(20))

    def _show() -> None:
        _real_confirm_destructive(
            None,
            "Remove jobs",
            "Remove 20 jobs?",
            labels,
            accept_label="Remove",
        )

    def _inspect(box: QMessageBox, seen: dict[str, object]) -> None:
        pump_until(
            lambda: (
                box.frameGeometry().height() <= 320
                and (s := box.findChild(QScrollArea)) is not None
                and s.verticalScrollBar().isVisible()
            )
        )
        scroll = box.findChild(QScrollArea)
        assert scroll is not None
        content = scroll.widget()
        assert content is not None
        viewport_w = scroll.viewport().width()
        content_w = content.sizeHint().width()
        hbar = scroll.horizontalScrollBar()
        vbar = scroll.verticalScrollBar()
        vbar_rect = QRect(vbar.mapTo(box, vbar.rect().topLeft()), vbar.size())
        seen["inside_height"] = box.frameGeometry().height() <= 320
        seen["inside_width"] = box.frameGeometry().width() <= screen_width
        seen["scroll_inside"] = box.rect().contains(scroll.geometry())
        seen["vbar_inside"] = vbar.isVisible() and box.rect().contains(vbar_rect)
        seen["policy"] = scroll.horizontalScrollBarPolicy()
        # Every character is either already visible in the viewport or reachable by a visible
        # horizontal scroll bar.
        seen["reachable"] = viewport_w >= content_w or (
            hbar.isVisible() and viewport_w + hbar.maximum() >= content_w
        )

    seen = _drive_modal_box(_show, _inspect)
    assert seen == {
        "inside_height": True,
        "inside_width": True,
        "scroll_inside": True,
        "vbar_inside": True,
        "policy": Qt.ScrollBarPolicy.ScrollBarAsNeeded,
        "reachable": True,
    }


@pytest.mark.parametrize(
    "show_box",
    [
        _warn_with_details,
        _ask_with_details,
    ],
    ids=["warning-with-details", "choice-with-details"],
)
def test_resizable_message_box_size_grip_does_not_overlap_buttons(qapp, show_box) -> None:
    from PySide6.QtWidgets import QMessageBox, QSizeGrip

    def _inspect(box: QMessageBox, seen: dict[str, object]) -> None:
        pump_until(lambda: box.maximumWidth() > box.width())
        grip = box.findChild(QSizeGrip)
        assert grip is not None and grip.isVisible()
        seen["closed_overlaps"] = [
            button.text()
            for button in box.buttons()
            if grip.geometry().intersects(_button_rect_in_box(box, button))
        ]
        (toggle,) = [b for b in box.buttons() if b.text().startswith(("Show", "Hide"))]
        toggle.click()
        pump_until(lambda: toggle.text() == "Hide details" and box.maximumWidth() > box.width())
        seen["open_overlaps"] = [
            button.text()
            for button in box.buttons()
            if grip.geometry().intersects(_button_rect_in_box(box, button))
        ]

    seen = _drive_modal_box(show_box, _inspect)
    assert seen == {"closed_overlaps": [], "open_overlaps": []}


@pytest.mark.parametrize(
    "detailed_text",
    ["", "Line 1\nLine 2\nLine 3"],
    ids=["standard", "detailed"],
)
def test_message_box_filter_tears_down_without_reference_cycle_or_gc_errors(
    qapp, monkeypatch, detailed_text: str
) -> None:
    import gc
    import weakref

    from PySide6.QtWidgets import QMessageBox

    errors: list[BaseException] = []
    monkeypatch.setattr(sys, "excepthook", lambda _t, exc, _tb: errors.append(exc))
    monkeypatch.setattr(sys, "unraisablehook", lambda args: errors.append(args.exc_value))

    def _show_and_close() -> tuple[weakref.ref[QMessageBox], weakref.ref[QObject]]:
        box = workflow_table_utils._message_box(
            None,
            QMessageBox.Icon.Warning,
            "Confirm action",
            "Remove the selected item?",
            "This cannot be undone.",
            detailed_text,
        )
        event_filter = box.findChild(workflow_table_utils._ResizableMessageBoxFilter)
        assert event_filter is not None
        box.show()
        qapp.processEvents()
        box.close()
        qapp.processEvents()
        return weakref.ref(box), weakref.ref(event_filter)

    box_ref, filter_ref = _show_and_close()
    box_kept_alive = box_ref() is not None
    filter_kept_alive = filter_ref() is not None
    gc.collect()
    qapp.processEvents()
    assert errors == []
    assert not box_kept_alive
    assert not filter_kept_alive

    # DeferredDelete detaches the filter cleanly, and clearing __dict__ (as cyclic GC
    # would do for an external cycle) never raises AttributeError in eventFilter/_settle.
    for clear_dict in (False, True):
        box = workflow_table_utils._message_box(
            None,
            QMessageBox.Icon.Warning,
            "Confirm action",
            "Remove the selected item?",
            "This cannot be undone.",
            detailed_text,
        )
        event_filter = box.findChild(workflow_table_utils._ResizableMessageBoxFilter)
        assert event_filter is not None
        box.show()
        qapp.processEvents()
        if clear_dict:
            event_filter.__dict__.clear()
            assert event_filter.eventFilter(box, QEvent(QEvent.Type.ChildRemoved)) is False
            assert event_filter.eventFilter(box, QEvent(QEvent.Type.Show)) is False
            event_filter._settle()
        box.close()
        box.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        del event_filter, box
        gc.collect()
        qapp.processEvents()
        assert errors == []


def test_a_confirmations_detail_shows_a_label_as_typed_beside_a_rich_subject(
    qapp, monkeypatch
) -> None:
    """A badge makes the question rich text; the detail stays plain, markup and breaks alike."""

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QLabel, QMessageBox, QWidget

    seen: dict[str, object] = {}

    def _fake_exec(box):
        informative = box.findChild(QLabel, "qt_msgbox_informativelabel")
        seen["format"] = informative.textFormat()
        seen["text"] = informative.text()
        return 0

    monkeypatch.setattr(QMessageBox, "exec", _fake_exec)
    detail = "'Site <b>1</b> & co' cannot continue.\n\nStart again deletes the previous output."

    _real_confirm_destructive(
        QWidget(),
        "Run again",
        "Start '<span>&nbsp;Mu&nbsp;</span> x' again?",
        detail,
        "Start again",
    )

    assert seen == {"format": Qt.TextFormat.PlainText, "text": detail}


_SAVE_CHOICES = [("save", "Save"), ("discard", "Don't save"), ("cancel", "Cancel")]


@pytest.mark.parametrize(
    ("click", "expected"),
    [("Save", "save"), ("Don't save", "discard"), ("Cancel", "cancel"), (None, "cancel")],
)
def test_confirm_choice_returns_the_key_of_the_clicked_action(
    restore_app_theme, monkeypatch, click, expected
) -> None:
    from PySide6.QtWidgets import QMessageBox, QWidget

    seen: dict[str, object] = {}

    def _fake_exec(box):
        labels = {button.text(): button for button in box.buttons()}
        seen["labels"] = sorted(labels)
        seen["default"] = box.defaultButton().text()
        seen["escape"] = box.escapeButton().text()
        seen["roles"] = {text: box.buttonRole(button) for text, button in labels.items()}
        seen["text"] = (box.text(), box.informativeText())
        box.ensurePolished()
        seen["auto_default"] = {text: button.autoDefault() for text, button in labels.items()}
        # ``None`` is the box closed without a click (Escape or the title bar).
        chosen = labels[click] if click is not None else None
        monkeypatch.setattr(QMessageBox, "clickedButton", lambda _self: chosen)
        return 0

    monkeypatch.setattr(QMessageBox, "exec", _fake_exec)
    apply_base_style(restore_app_theme)

    result = _real_confirm_choice(
        QWidget(),
        "Save project?",
        "Save the current project before closing?",
        _SAVE_CHOICES,
        default="save",
        escape="cancel",
        detail="Layouts changed.",
        destructive=("discard",),
    )

    assert result == expected
    assert seen["labels"] == ["Cancel", "Don't save", "Save"]
    assert seen["default"] == "Save"
    assert seen["escape"] == "Cancel"
    assert seen["roles"] == {
        "Save": QMessageBox.ButtonRole.AcceptRole,
        "Don't save": QMessageBox.ButtonRole.DestructiveRole,
        "Cancel": QMessageBox.ButtonRole.RejectRole,
    }
    assert seen["text"] == ("Save the current project before closing?", "Layouts changed.")
    assert seen["auto_default"] == {"Save": True, "Don't save": False, "Cancel": True}


@pytest.mark.parametrize(("default", "escape"), [("missing", "cancel"), ("save", "missing")])
def test_confirm_choice_rejects_a_default_or_escape_that_is_not_a_choice(
    qapp, default, escape
) -> None:
    from PySide6.QtWidgets import QWidget

    with pytest.raises(ValueError, match="missing"):
        _real_confirm_choice(
            QWidget(), "Save project?", "Save?", _SAVE_CHOICES, default=default, escape=escape
        )


def test_confirm_row_removal_states_count_and_what_is_at_stake(
    qapp, confirmed_destructive_actions
) -> None:
    from PySide6.QtWidgets import QWidget

    parent = QWidget()
    assert workflow_table_utils.confirm_row_removal(parent, 1) is True
    assert (
        workflow_table_utils.confirm_row_removal(
            parent, 4, noun=("path", "paths"), submitted_count=3, cancelling_count=1
        )
        is True
    )

    assert confirmed_destructive_actions == [
        {
            "title": "Remove row",
            "text": "Remove 1 row?",
            "detail": "",
            "accept_label": "Remove 1 row",
            "reject_label": "Cancel",
        },
        {
            "title": "Remove paths",
            "text": "Remove 4 paths?",
            "detail": (
                "1 job is queued or running and will be cancelled. "
                "2 paths already have a submitted job."
            ),
            "accept_label": "Remove 4 paths",
            "reject_label": "Cancel",
        },
    ]


def test_confirm_row_removal_of_nothing_is_declined_without_asking(
    qapp, confirmed_destructive_actions
) -> None:
    from PySide6.QtWidgets import QWidget

    assert workflow_table_utils.confirm_row_removal(QWidget(), 0) is False
    assert confirmed_destructive_actions == []


def test_kept_jobs_text_names_by_name_and_shared_jobs() -> None:
    assert workflow_table_utils.kept_jobs_text() == ""
    assert (
        workflow_table_utils.kept_jobs_text(by_name_count=1)
        == "1 job stays in the project, on the Job Dashboard."
    )
    assert (
        workflow_table_utils.kept_jobs_text(by_name_count=3)
        == "3 jobs stay in the project, on the Job Dashboard."
    )
    assert (
        workflow_table_utils.kept_jobs_text(for_another_sweep_count=1)
        == "1 job another sweep also shows stays in the project."
    )
    assert (
        workflow_table_utils.kept_jobs_text(for_another_sweep_count=2)
        == "2 jobs another sweep also shows stay in the project."
    )
    assert workflow_table_utils.kept_jobs_text(by_name_count=1, for_another_sweep_count=2) == (
        "1 job stays in the project, on the Job Dashboard. "
        "2 jobs another sweep also shows stay in the project."
    )


# ---------------------------------------------------------------------------
# Shared row menu
# ---------------------------------------------------------------------------


def _status_table(qapp, statuses: list[str]):
    table = create_workflow_table(("Label", "Status"))
    table.setRowCount(len(statuses))
    for row, status in enumerate(statuses):
        table.setItem(row, 0, QTableWidgetItem(f"row{row}"))
        table.setItem(row, 1, QTableWidgetItem(status))
    return table


def _bind_standard_menu(table, calls, **omit):
    def record(name):
        return lambda rows: calls.append((name, list(rows)))

    callbacks = {
        name: record(name)
        for name in ("run_local", "run_cluster", "cancel", "inspect", "configure", "remove")
    }
    for name in omit:
        callbacks[name] = None
    actions = workflow_table_utils.standard_row_actions(
        status_for_row=lambda row: workflow_row_status_text(table, row, 1),
        confirm_parent=table,
        **callbacks,
    )
    bind_row_context_menu(table, key_for_row=lambda row: table.item(row, 0).text(), actions=actions)


def test_standard_row_menu_has_one_order_and_no_reset(qapp, monkeypatch) -> None:
    table = _status_table(qapp, ["ready"])
    _bind_standard_menu(table, [])
    install_fake_menu(monkeypatch)

    menu = open_row_menu(table)

    assert [action.text for action in menu.actions] == [
        "Run local",
        "Run on cluster",
        "Cancel",
        "Inspect failure",
        "Configure…",
        "Remove",
    ]


def test_standard_row_menu_omits_actions_a_table_does_not_have(qapp, monkeypatch) -> None:
    table = _status_table(qapp, ["ready"])
    _bind_standard_menu(table, [], remove=None, inspect=None)
    install_fake_menu(monkeypatch)

    menu = open_row_menu(table)

    assert [action.text for action in menu.actions] == [
        "Run local",
        "Run on cluster",
        "Cancel",
        "Configure…",
    ]


@pytest.mark.parametrize(
    ("statuses", "enabled"),
    [
        (["ready", "not generated"], {"Run local", "Run on cluster", "Configure…", "Remove"}),
        (["running", "queued"], {"Cancel", "Configure…", "Remove"}),
        # A row whose job ended runs again from the row.
        (
            ["failed", "stopped"],
            {"Run local", "Run on cluster", "Inspect failure", "Configure…", "Remove"},
        ),
        (["completed", "completed"], {"Configure…", "Remove"}),
        (["cancelled", "cancelled"], {"Run local", "Run on cluster", "Configure…", "Remove"}),
    ],
)
def test_standard_row_menu_enables_actions_from_row_status(
    qapp, monkeypatch, statuses, enabled
) -> None:
    table = _status_table(qapp, statuses)
    _bind_standard_menu(table, [])
    install_fake_menu(monkeypatch)
    table.selectAll()

    menu = open_row_menu(table)

    assert {action.text for action in menu.actions if action.enabled} == enabled


def test_a_run_blocked_reason_disables_both_run_entries_for_the_rows_run_would_act_on(
    qapp, monkeypatch
) -> None:
    # Row 1 is running, so Run would act on rows 0 and 2 only.
    table = _status_table(qapp, ["ready", "running", "ready"])
    asked: list[list[int]] = []

    def reason(rows):
        asked.append(list(rows))
        return "" if 0 in rows else "Not this one."

    actions = workflow_table_utils.standard_row_actions(
        status_for_row=lambda row: workflow_row_status_text(table, row, 1),
        run_local=lambda _rows: None,
        run_cluster=lambda _rows: None,
        run_blocked_reason=reason,
    )
    bind_row_context_menu(table, key_for_row=lambda row: row, actions=actions)
    install_fake_menu(monkeypatch)

    table.selectAll()
    menu = open_row_menu(table)
    assert [(a.text, a.enabled, a.tooltip) for a in menu.actions] == [
        ("Run local (2 of 3)", True, ""),
        ("Run on cluster (2 of 3)", True, ""),
    ]
    assert [0, 2] in asked

    table.clearSelection()
    menu = open_row_menu(table, row=2)
    assert [(a.text, a.enabled, a.tooltip) for a in menu.actions] == [
        ("Run local", False, "Not this one."),
        ("Run on cluster", False, "Not this one."),
    ]


@pytest.mark.parametrize(
    ("statuses", "reason"),
    [
        (["running"], "The selected row is running."),
        (["completed"], "The selected row is completed."),
        (["completed", "retrieving"], "Every selected row is retrieving or completed."),
        (
            ["completed", "running", "submitting", "queued"],
            "Every selected row is submitting, queued, running or completed.",
        ),
    ],
)
def test_disabled_run_entries_say_why_no_selected_row_can_run(
    qapp, monkeypatch, statuses, reason
) -> None:
    table = _status_table(qapp, statuses)
    _bind_standard_menu(table, [])
    install_fake_menu(monkeypatch)
    table.selectAll()

    menu = open_row_menu(table)

    assert [(a.text, a.enabled, a.tooltip) for a in menu.actions[:2]] == [
        ("Run local", False, reason),
        ("Run on cluster", False, reason),
    ]
    assert menu.tooltips_visible


def test_standard_row_menu_offers_actions_for_the_eligible_rows_of_a_mixed_selection(
    qapp, monkeypatch, confirmed_destructive_actions
) -> None:
    table = _status_table(qapp, ["ready", "running", "failed", "running"])
    calls: list[tuple[str, list[object]]] = []
    _bind_standard_menu(table, calls)
    install_fake_menu(monkeypatch)
    table.selectAll()

    menu = open_row_menu(table)

    assert [action.text for action in menu.actions] == [
        "Run local (2 of 4)",
        "Run on cluster (2 of 4)",
        "Cancel (2 of 4)",
        "Inspect failure (1 of 4)",
        "Configure…",
        "Remove",
    ]
    assert all(action.enabled for action in menu.actions)

    menu.action("Cancel (2 of 4)").triggered.emit()
    menu.action("Inspect failure (1 of 4)").triggered.emit()
    menu.action("Configure…").triggered.emit()

    assert calls == [
        ("cancel", [1, 3]),
        ("inspect", [2]),
        ("configure", [0, 1, 2, 3]),
    ]
    assert [prompt["text"] for prompt in confirmed_destructive_actions] == [
        "Cancel 2 calculations?"
    ]


def test_standard_row_menu_passes_selected_rows_and_confirms_cancel(
    qapp, monkeypatch, confirmed_destructive_actions
) -> None:
    table = _status_table(qapp, ["running", "running"])
    calls: list[tuple[str, list[int]]] = []
    _bind_standard_menu(table, calls)
    install_fake_menu(monkeypatch)
    table.selectAll()

    menu = open_row_menu(table)
    menu.action("Configure…").triggered.emit()
    menu.action("Cancel").triggered.emit()
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: False)
    menu.action("Cancel").triggered.emit()

    assert calls == [("configure", [0, 1]), ("cancel", [0, 1])]
    assert [prompt["text"] for prompt in confirmed_destructive_actions] == [
        "Cancel 2 calculations?"
    ]


def test_row_menu_action_separator_is_drawn_above_it(qapp, monkeypatch) -> None:
    table = _status_table(qapp, ["ready"])
    bind_row_context_menu(
        table,
        key_for_row=lambda row: table.item(row, 0).text(),
        actions=(
            RowMenuAction("First", lambda keys: True, lambda keys: None),
            RowMenuAction("Extra", lambda keys: True, lambda keys: None, separator_before=True),
        ),
    )
    install_fake_menu(monkeypatch)

    menu = open_row_menu(table)

    assert [action.text for action in menu.actions] == ["First", "Extra"]
    assert menu.separators_before == [1]


# ---------------------------------------------------------------------------
# Selection feedback
# ---------------------------------------------------------------------------


def _feedback_table(qapp, rows: int = 3):
    from PySide6.QtWidgets import QLabel

    from mufinder.app.selection_snapshot import SelectionSnapshotPushButton

    table = create_workflow_table(("Label", "Action", "Solo"))
    table.setRowCount(rows)
    for row in range(rows):
        table.setItem(row, 0, QTableWidgetItem(f"row{row}"))
        table.setCellWidget(row, 1, SelectionSnapshotPushButton("Go", table))
        solo = SelectionSnapshotPushButton("Solo", table)
        solo.propagates_to_selection = False
        table.setCellWidget(row, 2, solo)
    widgets = {
        "count": QLabel(),
        "hint": QLabel(),
        "local": QPushButton(),
        "cluster": QPushButton(),
        "remove": QPushButton(),
    }
    return table, widgets


def test_selection_feedback_tracks_count_hint_run_labels_and_buttons(qapp) -> None:
    table, widgets = _feedback_table(qapp)
    workflow_table_utils.SelectionFeedback(
        table,
        count_label=widgets["count"],
        multi_row_hint=widgets["hint"],
        multi_row_hint_text=lambda count: f"{count} rows",
        run_local_button=widgets["local"],
        run_cluster_button=widgets["cluster"],
        selection_buttons=(widgets["remove"],),
        status_for_row=lambda _row: "",
    )

    assert widgets["count"].text() == ""
    assert widgets["hint"].isHidden()
    assert widgets["local"].text() == "Run all locally"
    assert widgets["cluster"].text() == "Run all on cluster"
    assert widgets["local"].isEnabled()
    assert not widgets["remove"].isEnabled()
    # Run all on cluster is the page's main action.
    assert widgets["cluster"].property(MAIN_ACTION_PROPERTY) is True
    assert widgets["local"].property(MAIN_ACTION_PROPERTY) is None

    select_table_rows(table, [1])
    assert widgets["count"].text() == "1 selected"
    assert widgets["hint"].isHidden()
    assert widgets["local"].text() == "Run selected locally"
    assert widgets["cluster"].text() == "Run selected on cluster"
    assert widgets["remove"].isEnabled()

    select_table_rows(table, [0, 2])
    assert widgets["count"].text() == "2 selected"
    assert not widgets["hint"].isHidden()
    assert widgets["hint"].text() == "2 rows"

    table.setRowCount(0)
    # The run buttons follow a change to the rows once the event loop runs.
    QApplication.processEvents()
    assert widgets["count"].text() == ""
    assert not widgets["local"].isEnabled()
    assert not widgets["cluster"].isEnabled()
    assert widgets["local"].toolTip() == "There are no rows to run."


def _run_buttons(widgets) -> list[tuple[str, bool, str]]:
    return [
        (button.text(), button.isEnabled(), button.toolTip())
        for button in (widgets["local"], widgets["cluster"])
    ]


def _status_feedback(qapp, statuses: list[str], **options):
    table = _status_table(qapp, statuses)
    _unused, widgets = _feedback_table(qapp, 0)
    workflow_table_utils.SelectionFeedback(
        table,
        run_local_button=widgets["local"],
        run_cluster_button=widgets["cluster"],
        status_for_row=lambda row: workflow_row_status_text(table, row, 1),
        **options,
    )
    return table, widgets


def test_run_buttons_are_disabled_with_the_reason_while_no_row_they_act_on_can_run(qapp) -> None:
    table, widgets = _status_feedback(qapp, ["completed", "running", "failed"])

    # Run All: the failed row runs again.
    assert _run_buttons(widgets) == [
        ("Run all locally", True, ""),
        ("Run all on cluster", True, ""),
    ]

    select_table_rows(table, [0])
    assert _run_buttons(widgets) == [
        ("Run selected locally", False, "The selected row is completed."),
        ("Run selected on cluster", False, "The selected row is completed."),
    ]

    select_table_rows(table, [0, 1])
    reason = "Every selected row is running or completed."
    assert _run_buttons(widgets) == [
        ("Run selected locally", False, reason),
        ("Run selected on cluster", False, reason),
    ]

    select_table_rows(table, [1, 2])
    assert [enabled for _text, enabled, _tip in _run_buttons(widgets)] == [True, True]

    # A status change is judged again without a change of selection, once
    # the page has finished changing the rows.
    table.item(2, 1).setText("queued")
    assert _run_buttons(widgets)[0][1] is True
    QApplication.processEvents()
    assert _run_buttons(widgets)[0] == (
        "Run selected locally",
        False,
        "Every selected row is queued or running.",
    )
    table.clearSelection()
    assert _run_buttons(widgets)[0] == (
        "Run all locally",
        False,
        "Every row is queued, running or completed.",
    )


def test_run_buttons_ask_the_pages_own_rule_about_the_rows_that_can_run(qapp) -> None:
    asked: list[list[int]] = []

    def reason(rows):
        asked.append(list(rows))
        return "" if 2 in rows else "Not these."

    table, widgets = _status_feedback(
        qapp, ["ready", "running", "ready"], run_blocked_reason=reason
    )
    assert asked[-1] == [0, 2]
    assert _run_buttons(widgets)[0] == ("Run all locally", True, "")

    select_table_rows(table, [0, 1])
    assert asked[-1] == [0]
    assert _run_buttons(widgets)[0] == ("Run selected locally", False, "Not these.")


def test_run_buttons_need_a_status_for_each_row(qapp) -> None:
    table, widgets = _feedback_table(qapp)

    with pytest.raises(ValueError, match="status_for_row"):
        workflow_table_utils.SelectionFeedback(table, run_local_button=widgets["local"])


def test_selection_feedback_marks_only_propagating_controls_in_a_multi_row_selection(qapp) -> None:
    table, _widgets = _feedback_table(qapp)
    workflow_table_utils.SelectionFeedback(table)
    prop = workflow_table_utils.MULTI_ROW_TARGET_PROPERTY

    def marked(column: int) -> list[bool]:
        return [bool(table.cellWidget(row, column).property(prop)) for row in range(3)]

    select_table_rows(table, [1])
    assert marked(1) == [False, False, False]

    select_table_rows(table, [0, 2])
    assert marked(1) == [True, False, True]
    assert marked(2) == [False, False, False]

    select_table_rows(table, [])
    assert marked(1) == [False, False, False]


def test_selection_feedback_only_the_active_table_drives_shared_controls(qapp) -> None:
    first, widgets = _feedback_table(qapp)
    second, _unused = _feedback_table(qapp)
    active = {"table": first}
    feedbacks = [
        workflow_table_utils.SelectionFeedback(
            table,
            count_label=widgets["count"],
            is_active=lambda bound=table: active["table"] is bound,
        )
        for table in (first, second)
    ]

    select_table_rows(second, [0, 1])
    assert widgets["count"].text() == ""
    prop = workflow_table_utils.MULTI_ROW_TARGET_PROPERTY
    assert bool(second.cellWidget(0, 1).property(prop)) is True

    active["table"] = second
    for feedback in feedbacks:
        feedback.refresh()
    assert widgets["count"].text() == "2 selected"


def test_selection_feedback_survives_the_table_being_deleted(qapp, monkeypatch) -> None:
    import shiboken6

    # PySide reports an exception raised in a slot through sys.excepthook
    # rather than propagating it, so capture it there.
    slot_errors: list[BaseException] = []
    monkeypatch.setattr(sys, "excepthook", lambda _type, value, _tb: slot_errors.append(value))
    table, widgets = _feedback_table(qapp)
    feedback = workflow_table_utils.SelectionFeedback(table, count_label=widgets["count"])
    select_table_rows(table, [0, 1])

    # Destroying the table tears its model down first, which emits
    # ``modelReset`` while the table's C++ object is already gone (app quit).
    shiboken6.delete(table)
    assert not shiboken6.isValid(table)
    feedback.refresh()

    assert slot_errors == []
    assert widgets["count"].text() == "2 selected"


def test_selection_feedback_release_stops_following_the_table(qapp) -> None:
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent

    table, widgets = _feedback_table(qapp)
    feedback = workflow_table_utils.SelectionFeedback(table, count_label=widgets["count"])
    select_table_rows(table, [0])

    feedback.release()
    feedback.release()
    select_table_rows(table, [0, 1])
    feedback.refresh()
    assert widgets["count"].text() == "1 selected"

    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not shiboken6.isValid(feedback)


def test_selection_feedback_release_clears_the_multi_row_mark(qapp) -> None:
    table, _widgets = _feedback_table(qapp)
    feedback = workflow_table_utils.SelectionFeedback(table)
    prop = workflow_table_utils.MULTI_ROW_TARGET_PROPERTY
    select_table_rows(table, [0, 2])
    assert bool(table.cellWidget(0, 1).property(prop)) is True

    feedback.release()

    assert [bool(table.cellWidget(row, 1).property(prop)) for row in range(3)] == [False] * 3


# ---------------------------------------------------------------------------
# Wiring a job table into its page
# ---------------------------------------------------------------------------


class _JobTablePage:
    """A small page: tabs of job tables sharing one count label and button set."""

    def __init__(self) -> None:
        from PySide6.QtWidgets import QTabWidget, QVBoxLayout, QWidget

        self.widget = QWidget()
        layout = QVBoxLayout(self.widget)
        self.tabs = QTabWidget()
        self.count = QLabel()
        self.local = QPushButton()
        self.cluster = QPushButton()
        self.remove = QPushButton()
        for control in (self.tabs, self.count, self.local, self.cluster, self.remove):
            layout.addWidget(control)
        self.refreshes: list[QTableWidget] = []
        self.menu_keys: list[list[object]] = []

    def add_table(self, title: str, rows: int = 3) -> QTableWidget:
        table, _widgets = _feedback_table(None, rows)
        self.tabs.addTab(table, title)
        return table

    def wire(self, table: QTableWidget, **options) -> workflow_table_utils.JobTableWiring:
        options.setdefault("status_for_row", lambda _row: "")
        return workflow_table_utils.wire_job_table(
            table,
            key_for_row=lambda row: table.item(row, 0).text(),
            actions=(RowMenuAction("Run", lambda keys: True, self.menu_keys.append),),
            count_label=self.count,
            run_local_button=self.local,
            run_cluster_button=self.cluster,
            selection_buttons=(self.remove,),
            on_selection_changed=lambda: self.refreshes.append(table),
            is_active=lambda: self.tabs.currentWidget() is table,
            **options,
        )


@pytest.fixture
def page(qapp):
    from PySide6.QtCore import QCoreApplication, QEvent

    job_page = _JobTablePage()
    yield job_page
    job_page.widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_wire_job_table_gives_the_table_its_menu_and_the_shared_controls(page, monkeypatch) -> None:
    table = page.add_table("First")
    page.wire(table)
    install_fake_menu(monkeypatch)

    assert page.local.text() == "Run all locally"
    assert not page.remove.isEnabled()

    select_table_rows(table, [0, 2])
    assert page.count.text() == "2 selected"
    assert page.local.text() == "Run selected locally"
    assert page.cluster.text() == "Run selected on cluster"
    assert page.remove.isEnabled()
    assert page.refreshes and set(page.refreshes) == {table}

    assert table.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu
    menu = open_row_menu(table, row=2)
    assert menu is not None and menu.texts() == ["Run"]
    menu.action("Run").triggered.emit()
    assert page.menu_keys == [["row0", "row2"]]


def test_unwired_table_has_no_menu_and_no_longer_drives_the_controls(page, monkeypatch) -> None:
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent

    table = page.add_table("First")
    wiring = page.wire(table)
    select_table_rows(table, [1])
    page.refreshes.clear()

    wiring.unwire()
    wiring.unwire()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not shiboken6.isValid(wiring.feedback)

    select_table_rows(table, [0, 1, 2])
    table.setRowCount(0)
    assert page.count.text() == "1 selected"
    assert page.local.isEnabled()
    assert page.refreshes == []

    assert table.contextMenuPolicy() == Qt.ContextMenuPolicy.DefaultContextMenu
    fake_menu = install_fake_menu(monkeypatch)
    table.setRowCount(1)
    table.setItem(0, 0, QTableWidgetItem("row0"))
    open_row_menu(table)
    assert fake_menu.instances == []


def test_only_the_wired_table_on_show_drives_the_shared_controls(page) -> None:
    first = page.add_table("First")
    second = page.add_table("Second", rows=0)
    wirings = [page.wire(first), page.wire(second)]

    select_table_rows(first, [0, 1])
    assert page.count.text() == "2 selected"

    page.tabs.setCurrentWidget(second)
    for wiring in wirings:
        wiring.feedback.refresh()
    assert page.count.text() == ""
    assert not page.local.isEnabled()

    select_table_rows(first, [0])
    assert page.count.text() == ""


def test_a_table_can_be_wired_again_after_unwiring(page, monkeypatch) -> None:
    table = page.add_table("First")
    page.wire(table).unwire()

    page.wire(table)
    fake_menu = install_fake_menu(monkeypatch)
    select_table_rows(table, [2])
    assert page.count.text() == "1 selected"

    menu = open_row_menu(table, row=2)
    menu.action("Run").triggered.emit()
    assert len(fake_menu.instances) == 1
    assert page.menu_keys == [["row2"]]


@pytest.mark.parametrize(
    ("selection_changed_first", "label_seen"), [(False, "1 selected"), (True, "")]
)
def test_wire_job_table_orders_the_selection_callback_and_the_feedback(
    page, selection_changed_first, label_seen
) -> None:
    table = page.add_table("First")
    seen: list[str] = []
    workflow_table_utils.wire_job_table(
        table,
        key_for_row=lambda row: row,
        actions=(),
        count_label=page.count,
        run_local_button=page.local,
        run_cluster_button=page.cluster,
        selection_buttons=(page.remove,),
        on_selection_changed=lambda: seen.append(page.count.text()),
        status_for_row=lambda _row: "",
        selection_changed_first=selection_changed_first,
    )

    select_table_rows(table, [0])

    assert seen and seen[0] == label_seen


def _focus_table(page: _JobTablePage, table: QTableWidget, *, selected, current: int) -> None:
    """Show the page with ``table`` focused, ``selected`` rows selected and ``current`` current."""

    open_and_take_focus(page.widget)
    select_table_rows(table, selected, current=current)
    assert focus_widget(table)


class _PastTable(QObject):
    """Records the menu requests that get past a page's table to the page."""

    def __init__(self, page_widget) -> None:
        super().__init__()
        self.seen: list[str] = []
        page_widget.installEventFilter(self)

    def eventFilter(self, _watched, event) -> bool:  # noqa: N802 - Qt API naming.
        if event.type() == QEvent.Type.ContextMenu:
            self.seen.append("context menu")
        elif event.type() == QEvent.Type.KeyPress and event.key() in (
            Qt.Key.Key_Menu,
            Qt.Key.Key_F10,
        ):
            self.seen.append(QKeySequence(event.key()).toString())
        return False


def _menu_key_press(modifiers=Qt.KeyboardModifier.NoModifier) -> QKeyEvent:
    return QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Menu, modifiers)


@pytest.fixture
def menu_clock(monkeypatch) -> list[float]:
    """The clock the keyboard menu's echo rule reads; tests move it on by hand."""

    clock = [1000.0]
    monkeypatch.setattr(workflow_table_utils, "monotonic", lambda: clock[0])
    return clock


#: Each way a user asks for the row menu from the keyboard.
_MENU_KEYS = {
    "Menu": lambda: press_key(Qt.Key.Key_Menu),
    "Menu as on X11": press_menu_key_as_on_x11,
    "Shift+F10": lambda: press_key(Qt.Key.Key_F10, Qt.KeyboardModifier.ShiftModifier),
}


@pytest.mark.parametrize("key", list(_MENU_KEYS))
def test_the_menu_key_and_shift_f10_open_the_row_menu_for_the_current_row(
    page, monkeypatch, key
) -> None:
    table = page.add_table("First")
    page.wire(table)
    fake_menu = install_fake_menu(monkeypatch)
    _focus_table(page, table, selected=[0], current=2)
    past_table = _PastTable(page.widget)

    _MENU_KEYS[key]()

    assert [menu.shown for menu in fake_menu.instances] == [True]
    # The menu is about the current row alone; Shift does not extend the selection.
    assert selected_table_rows(table) == (2,)
    fake_menu.instances[0].action("Run").triggered.emit()
    assert page.menu_keys == [["row2"]]
    # The key was the table's, both halves: nothing further up raises a second menu.
    assert past_table.seen == []


@pytest.mark.parametrize("key", list(_MENU_KEYS))
def test_the_menu_keys_on_a_row_button_open_the_menu_for_its_row(page, monkeypatch, key) -> None:
    table = page.add_table("First")
    page.wire(table)
    fake_menu = install_fake_menu(monkeypatch)
    _focus_table(page, table, selected=[0], current=0)
    assert focus_widget(table.cellWidget(2, 1))

    _MENU_KEYS[key]()

    assert [menu.shown for menu in fake_menu.instances] == [True]
    assert selected_table_rows(table) == (2,)


def test_a_text_field_in_a_cell_keeps_the_menu_key_but_not_shift_f10(page, monkeypatch) -> None:
    from PySide6.QtWidgets import QLineEdit

    class _Field(QLineEdit):
        """A text field whose own menu is counted rather than shown."""

        own_menus = 0

        def contextMenuEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
            self.own_menus += 1
            event.accept()

    table = page.add_table("First")
    page.wire(table)
    fake_menu = install_fake_menu(monkeypatch)
    _focus_table(page, table, selected=[0], current=0)
    editor = _Field()
    table.setCellWidget(1, 2, editor)
    assert focus_widget(editor)

    press_menu_key_as_on_x11()
    press_key(Qt.Key.Key_Menu)
    assert editor.own_menus == 1
    assert fake_menu.instances == []

    # A text field has no Shift+F10 of its own: the row menu opens for its row.
    press_key(Qt.Key.Key_F10, Qt.KeyboardModifier.ShiftModifier)
    assert [menu.shown for menu in fake_menu.instances] == [True]
    assert selected_table_rows(table) == (1,)


def test_a_keyboard_context_menu_event_opens_the_row_menu_once(page, monkeypatch) -> None:
    table = page.add_table("First")
    page.wire(table)
    fake_menu = install_fake_menu(monkeypatch)
    _focus_table(page, table, selected=[1], current=1)

    # A second request raised while the menu is open is ignored.
    def exec_and_ask_again(menu, *_args) -> None:
        menu.shown = True
        send_keyboard_context_menu(table)
        QApplication.sendEvent(table, _menu_key_press())

    monkeypatch.setattr(fake_menu, "exec", exec_and_ask_again)
    send_keyboard_context_menu(table)

    assert [menu.shown for menu in fake_menu.instances] == [True]
    fake_menu.instances[0].action("Run").triggered.emit()
    assert page.menu_keys == [["row1"]]


def test_the_context_menu_event_of_a_handled_key_opens_no_second_menu(
    page, monkeypatch, menu_clock
) -> None:
    table = page.add_table("First")
    page.wire(table)
    fake_menu = install_fake_menu(monkeypatch)
    _focus_table(page, table, selected=[1], current=1)
    shift_f10 = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_F10, Qt.KeyboardModifier.ShiftModifier)

    # A platform that raises a context-menu event after the press it saw handled.
    QApplication.sendEvent(table, shift_f10)
    send_keyboard_context_menu(table)
    assert len(fake_menu.instances) == 1

    # Later, a keyboard request is a new one.
    QApplication.sendEvent(table, shift_f10)
    menu_clock[0] += 1.0
    send_keyboard_context_menu(table)
    assert len(fake_menu.instances) == 3


@pytest.mark.parametrize(
    "modifiers", [Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ControlModifier]
)
def test_a_menu_key_press_delivered_after_its_menu_closed_opens_no_second_menu(
    page, monkeypatch, modifiers
) -> None:
    """The order X11 delivers when the menu is slow to open.

    The Menu key's context-menu event opens the menu; the key's release reaches
    the menu; Escape closes it; only then does the key's press reach the table.
    """

    table = page.add_table("First")
    page.wire(table)
    fake_menu = install_fake_menu(monkeypatch)
    _focus_table(page, table, selected=[0, 1, 2], current=1)
    past_table = _PastTable(page.widget)

    send_keyboard_context_menu(table)
    assert [menu.shown for menu in fake_menu.instances] == [True]
    # The release goes to the open menu, and Escape closes it.
    QApplication.processEvents()
    QApplication.sendEvent(table, _menu_key_press(modifiers))
    QApplication.processEvents()

    assert len(fake_menu.instances) == 1
    assert past_table.seen == []
    # A new press of the Menu key opens a menu again.
    press_menu_key_as_on_x11()
    assert [menu.shown for menu in fake_menu.instances] == [True, True]
    fake_menu.instances[1].action("Run").triggered.emit()
    assert page.menu_keys == [["row0", "row1", "row2"]]


def test_a_late_menu_key_press_on_another_table_opens_no_menu(page, monkeypatch) -> None:
    """The menu's action moved focus before X11 delivered the key's press."""

    first = page.add_table("First")
    second = page.add_table("Second")
    page.wire(first)
    page.wire(second)
    fake_menu = install_fake_menu(monkeypatch)
    _focus_table(page, first, selected=[0], current=0)

    send_keyboard_context_menu(first)
    page.tabs.setCurrentWidget(second)
    select_table_rows(second, [1], current=1)
    assert focus_widget(second)
    QApplication.sendEvent(second, _menu_key_press())

    assert len(fake_menu.instances) == 1


def test_the_menu_key_press_counts_again_after_another_key_or_a_while(
    page, monkeypatch, menu_clock
) -> None:
    """The order X11 delivers when the menu opens at once: the press goes to the menu."""

    table = page.add_table("First")
    page.wire(table)
    fake_menu = install_fake_menu(monkeypatch)
    _focus_table(page, table, selected=[0], current=0)

    # The press never reaches the table. Another key does, then a press-only Menu key.
    send_keyboard_context_menu(table)
    QTest.keyClick(table, Qt.Key.Key_Down)
    QApplication.sendEvent(table, _menu_key_press())
    assert [menu.shown for menu in fake_menu.instances] == [True, True]

    # A press-only Menu key some time after a menu closed is a new request.
    menu_clock[0] += 1.0
    send_keyboard_context_menu(table)
    menu_clock[0] += 1.0
    QApplication.sendEvent(table, _menu_key_press())
    assert [menu.shown for menu in fake_menu.instances] == [True, True, True, True]


def test_the_menu_key_alone_and_shift_f10_are_requests() -> None:
    def key(key: Qt.Key, modifiers=Qt.KeyboardModifier.NoModifier) -> QKeyEvent:
        return QKeyEvent(QEvent.Type.KeyPress, key, modifiers)

    asks = workflow_table_utils.asks_for_context_menu
    assert asks(key(Qt.Key.Key_Menu))
    assert asks(key(Qt.Key.Key_F10, Qt.KeyboardModifier.ShiftModifier))
    assert not asks(key(Qt.Key.Key_F10))
    assert not asks(key(Qt.Key.Key_Menu, Qt.KeyboardModifier.ControlModifier))


def test_a_keyboard_context_menu_on_a_row_button_opens_the_menu_for_its_row(
    page, monkeypatch
) -> None:
    table = page.add_table("First")
    page.wire(table)
    fake_menu = install_fake_menu(monkeypatch)
    _focus_table(page, table, selected=[0], current=0)
    button = table.cellWidget(2, 1)
    assert focus_widget(button)
    requested: list[object] = []
    table.customContextMenuRequested.connect(requested.append)

    # The button has no menu of its own, so the event goes on to the table.
    send_keyboard_context_menu(button)

    assert [menu.shown for menu in fake_menu.instances] == [True]
    assert len(requested) == 1
    assert selected_table_rows(table) == (2,)


def test_the_keyboard_opens_the_menu_for_a_current_row_scrolled_out_of_view(
    page, monkeypatch
) -> None:
    table = page.add_table("First", rows=60)
    page.wire(table)
    fake_menu = install_fake_menu(monkeypatch)
    page.widget.resize(400, 200)
    _focus_table(page, table, selected=[0], current=50)
    table.scrollToTop()

    press_key(Qt.Key.Key_Menu)

    assert [menu.shown for menu in fake_menu.instances] == [True]
    fake_menu.instances[0].action("Run").triggered.emit()
    assert page.menu_keys == [["row50"]]


def test_with_no_current_row_the_keyboard_menu_is_about_the_selection(page, monkeypatch) -> None:
    table = page.add_table("First")
    page.wire(table)
    fake_menu = install_fake_menu(monkeypatch)
    _focus_table(page, table, selected=[], current=0)
    table.selectionModel().clearCurrentIndex()
    select_table_rows(table, [1, 2])

    press_key(Qt.Key.Key_Menu)

    assert [menu.shown for menu in fake_menu.instances] == [True]
    fake_menu.instances[0].action("Run").triggered.emit()
    assert page.menu_keys == [["row1", "row2"]]


def test_the_keyboard_menu_skips_a_hidden_current_row(page, monkeypatch) -> None:
    table = page.add_table("First")
    page.wire(table)
    fake_menu = install_fake_menu(monkeypatch)
    _focus_table(page, table, selected=[0, 2], current=1)
    table.setRowHidden(1, True)
    table.setColumnHidden(0, True)

    press_key(Qt.Key.Key_Menu)

    fake_menu.instances[0].action("Run").triggered.emit()
    assert page.menu_keys == [["row0", "row2"]]


def test_with_no_current_row_or_selection_the_keyboard_opens_nothing(page, monkeypatch) -> None:
    table = page.add_table("First")
    page.wire(table)
    fake_menu = install_fake_menu(monkeypatch)
    _focus_table(page, table, selected=[], current=0)
    table.selectionModel().clearCurrentIndex()
    # The event's own position is over a row; no menu may open there.
    over_row = table.visualRect(table.model().index(1, 0)).center()
    QApplication.sendEvent(
        table,
        QContextMenuEvent(QContextMenuEvent.Reason.Keyboard, over_row, table.mapToGlobal(over_row)),
    )

    assert fake_menu.instances == []
    assert selected_table_rows(table) == ()


def test_a_menu_action_that_takes_the_table_away_leaves_nothing_behind(page, monkeypatch) -> None:
    from PySide6.QtCore import QCoreApplication

    table = page.add_table("First")
    page.wire(table)
    fake_menu = install_fake_menu(monkeypatch)
    _focus_table(page, table, selected=[0], current=0)

    def exec_and_drop_the_table(menu, *_args) -> None:
        menu.shown = True
        page.tabs.removeTab(0)
        table.deleteLater()

    monkeypatch.setattr(fake_menu, "exec", exec_and_drop_the_table)
    press_key(Qt.Key.Key_F10, Qt.KeyboardModifier.ShiftModifier)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    assert [menu.shown for menu in fake_menu.instances] == [True]


def test_shift_f10_with_nothing_connected_goes_on_to_the_page(page) -> None:
    table = page.add_table("First")
    connection = bind_row_context_menu(table, key_for_row=lambda row: row, actions=())
    # The menu removed through its connection, as bind_row_context_menu says.
    QObject.disconnect(connection)
    _focus_table(page, table, selected=[0], current=0)
    past_table = _PastTable(page.widget)

    press_key(Qt.Key.Key_F10, Qt.KeyboardModifier.ShiftModifier)

    assert past_table.seen == ["F10"]


def test_shift_f10_on_an_empty_table_goes_on_to_the_page(page, monkeypatch) -> None:
    table = page.add_table("First", rows=0)
    page.wire(table)
    fake_menu = install_fake_menu(monkeypatch)
    open_and_take_focus(page.widget)
    assert focus_widget(table)
    past_table = _PastTable(page.widget)

    press_key(Qt.Key.Key_F10, Qt.KeyboardModifier.ShiftModifier)

    assert fake_menu.instances == []
    assert past_table.seen == ["F10"]


def test_an_unwired_table_leaves_the_menu_keys_alone(page, monkeypatch) -> None:
    table = page.add_table("First")
    page.wire(table).unwire()
    page.wire(table).unwire()
    fake_menu = install_fake_menu(monkeypatch)
    _focus_table(page, table, selected=[0], current=0)

    press_key(Qt.Key.Key_Menu)

    assert fake_menu.instances == []
    # Wired again, one press opens one menu: the keyboard binding is not doubled.
    page.wire(table)
    press_key(Qt.Key.Key_Menu)
    assert [menu.shown for menu in fake_menu.instances] == [True]


def test_unwiring_a_table_with_its_own_custom_menu_takes_the_keys_back(page) -> None:
    table = page.add_table("First")
    table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
    own_menu: list[object] = []
    table.customContextMenuRequested.connect(own_menu.append)
    page.wire(table).unwire()
    _focus_table(page, table, selected=[0], current=0)

    press_key(Qt.Key.Key_F10, Qt.KeyboardModifier.ShiftModifier)

    assert own_menu == []


def test_multi_row_outcome_text_reports_skipped_rows() -> None:
    assert workflow_table_utils.multi_row_outcome_text("Supercell set on", 3, 3) == (
        "Supercell set on 3 rows"
    )
    assert workflow_table_utils.multi_row_outcome_text("Supercell set on", 1, 3) == (
        "Supercell set on 1 row, 2 rows skipped"
    )


def test_show_status_message_uses_the_enclosing_main_window_only(qapp) -> None:
    from PySide6.QtWidgets import QMainWindow, QStatusBar, QWidget

    window = QMainWindow()
    window.setStatusBar(QStatusBar(window))
    child = QWidget()
    window.setCentralWidget(child)
    workflow_table_utils.show_status_message(child, "Done")
    assert window.statusBar().currentMessage() == "Done"

    bare_window = QMainWindow()
    bare_child = QWidget()
    bare_window.setCentralWidget(bare_child)
    workflow_table_utils.show_status_message(bare_child, "Done")
    assert bare_window.findChild(QStatusBar) is None

    # A widget outside any main window is simply ignored.
    workflow_table_utils.show_status_message(QWidget(), "Done")


_SUPERCELL_2X2X1 = ((2, 0, 0), (0, 2, 0), (0, 0, 1))
_CUBIC_4 = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]


def _supercell_table(*, eligibility=None, kpoint_message: QLabel | None = None):
    """Return a two-row table whose column 0 is a SupercellColumn, plus the hook log."""

    table = QTableWidget(2, 1)
    calls: list[object] = []
    column = SupercellColumn(
        table,
        column=0,
        manage_requested=lambda row_id: calls.append(("manage", row_id)),
        normalize_rows=lambda: calls.append("normalize"),
        refresh_rows=lambda: calls.append("refresh"),
        state_changed=lambda: calls.append("state"),
        eligibility=eligibility,
        kpoint_message=kpoint_message,
    )
    column.set_options([{"label": "2x2x1", "matrix": [list(line) for line in _SUPERCELL_2X2X1]}])
    for row, row_id in enumerate((11, 12)):
        column.matrices[row_id] = None
        table.setCellWidget(row, 0, column.create_combo(table, row_id))
    return table, column, calls


def _combo_labels(combo) -> list[str]:
    return [combo.itemText(index) for index in range(combo.count())]


def test_supercell_column_options_skip_malformed_entries(qapp) -> None:
    column = SupercellColumn(
        QTableWidget(), column=0, manage_requested=print, refresh_rows=print, state_changed=print
    )
    column.set_options(
        [
            {"label": "2x2x1", "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]]},
            {"label": "", "matrix": [[3, 0, 0], [0, 3, 0], [0, 0, 3]]},
            {"label": "broken", "matrix": [[1, 0, 0]]},
            "not an option",
        ]
    )

    assert column.options == [("2x2x1", _SUPERCELL_2X2X1)]


def test_supercell_combo_lists_options_and_shows_a_custom_row_matrix(qapp) -> None:
    table, column, _calls = _supercell_table()
    combo = table.cellWidget(0, 0)

    assert _combo_labels(combo) == ["Unit cell", "2x2x1", MANAGE_SUPERCELLS_TEXT]
    assert combo.currentText() == "Unit cell"
    assert combo.itemData(0) == ("matrix", None)
    assert combo.itemData(combo.count() - 1) == ("create", None)

    column.matrices[11] = _SUPERCELL_2X2X1
    column.populate_combo(combo, 11)
    assert combo.currentText() == "2x2x1"

    custom = ((1, 1, 0), (0, 1, 0), (0, 0, 2))
    column.matrices[11] = custom
    column.populate_combo(combo, 11)
    assert _combo_labels(combo) == ["Unit cell", "2x2x1", "Custom 3×3", MANAGE_SUPERCELLS_TEXT]
    assert combo.currentData() == ("matrix", custom)


def test_supercell_combo_choice_stores_the_matrix_and_runs_the_hooks_in_order(qapp) -> None:
    message = QLabel()
    table, column, calls = _supercell_table(kpoint_message=message)
    column.set_host_lattice(_CUBIC_4)
    column.set_kpoint_reference((4, 4, 4), _CUBIC_4)
    combo = table.cellWidget(0, 0)

    combo.setCurrentIndex(combo.findText("2x2x1"))

    assert column.matrices == {11: _SUPERCELL_2X2X1, 12: None}
    assert calls == ["normalize", "refresh", "state"]
    assert message.text() == "K-point grid adjusted from 4×4×4 to 2×2×4 for equivalent density."
    assert not message.isHidden()

    combo.setCurrentIndex(combo.findText("Unit cell"))
    assert column.matrices[11] is None
    assert message.text() == ""
    assert message.isHidden()


def test_supercell_manage_entry_requests_the_manager_and_keeps_the_row(qapp) -> None:
    table, column, calls = _supercell_table()
    combo = table.cellWidget(0, 0)

    combo.setCurrentIndex(combo.findText(MANAGE_SUPERCELLS_TEXT))

    assert calls == [("manage", 11)]
    assert column.matrices[11] is None
    assert combo.currentText() == "Unit cell"


def test_supercell_choice_cancelled_from_the_selection_prompt_changes_nothing(
    qapp, monkeypatch
) -> None:
    table, column, calls = _supercell_table()
    monkeypatch.setattr(
        selection_snapshot_module, "ask_selection_scope", lambda *a, **kw: SelectionScope.CANCEL
    )
    combo = table.cellWidget(0, 0)
    combo.selection_snapshot_rows = (0, 1)

    combo.setCurrentIndex(combo.findText("2x2x1"))

    assert column.matrices == {11: None, 12: None}
    assert combo.currentText() == "Unit cell"
    assert calls == []


def test_supercell_choice_applies_to_the_eligible_selected_rows(qapp, monkeypatch) -> None:
    table, column, calls = _supercell_table(eligibility=lambda row_id: row_id != 12)
    table.insertRow(2)
    column.matrices[13] = None
    table.setCellWidget(2, 0, column.create_combo(table, 13))
    monkeypatch.setattr(
        selection_snapshot_module,
        "ask_selection_scope",
        lambda *a, **kw: SelectionScope.ALL_SELECTED,
    )
    combo = table.cellWidget(0, 0)
    combo.selection_snapshot_rows = (0, 1, 2)

    combo.setCurrentIndex(combo.findText("2x2x1"))

    assert column.matrices == {11: _SUPERCELL_2X2X1, 12: None, 13: _SUPERCELL_2X2X1}
    assert calls == ["normalize", "refresh", "state"]


def test_supercell_column_suggests_grid_and_spacing_from_the_project_reference(qapp) -> None:
    _table, column, _calls = _supercell_table()
    column.matrices[11] = _SUPERCELL_2X2X1

    # No host lattice or project grid yet: nothing to suggest.
    assert column.suggested_grid(11) is None
    assert column.suggested_spacing() is None
    assert column.kpoint_adjustment_text(11) == ""

    column.set_host_lattice(_CUBIC_4)
    column.set_kpoint_reference((4, 4, 4), _CUBIC_4)
    assert column.suggested_grid(11) == (2, 2, 4)
    assert column.suggested_grid(12) == (4, 4, 4)
    assert column.suggested_spacing() == ValueWithUnit(
        float(spacing_from_grid(_CUBIC_4, (4, 4, 4))), "1/ang"
    )
    assert column.kpoint_adjustment_text(12) == ""

    lattice = ((5.43, 0.0, 0.0), (0.0, 5.43, 0.0), (0.0, 0.0, 5.43))
    column.set_kpoint_reference((5, 5, 5), lattice)
    editor = create_param_editor(get_keyword_spec("cell", "kpoint_mp_spacing"))
    editor.set_value(column.suggested_spacing())
    assert 1 / (5 * 5.43) < editor.value().value <= 1 / (4 * 5.43)

    column.set_kpoint_reference((5, 4, 5), lattice)
    assert column.suggested_grid(12) is not None
    assert column.suggested_spacing() is None
    column.set_kpoint_reference((1, 1, 1), _CUBIC_4)
    assert column.suggested_spacing() is None
    column.set_kpoint_reference((4, 4, 4), None)
    assert column.suggested_spacing() is None


def test_format_table_number_shows_numerical_noise_and_negative_zero_as_zero() -> None:
    assert format_table_number(-0.0) == "0"
    assert format_table_number(1.28162e-18) == "0"
    assert format_table_number(-5e-13) == "0"
    assert format_table_number(-0.297712345) == "-0.297712"
    assert format_table_number(2e-12) == "2e-12"
    assert format_table_number(2e-12, scale=0.5) == "0"
    assert format_table_number(1e-6, scale=0.5) == "1e-06"
    assert format_table_number(1e-14, absolute_tolerance=0.0, relative_tolerance=0.0) == "1e-14"


def test_format_three_figures_keeps_trailing_zeros_and_shows_noise_as_zero() -> None:
    assert format_three_figures(0.3105) == "0.310"
    assert format_three_figures(1.0) == "1.00"
    assert format_three_figures(-0.0297712) == "-0.0298"
    assert format_three_figures(2.33e-05) == "2.33e-05"
    assert format_three_figures(123.4) == "123"
    assert format_three_figures(-0.0) == "0"
    assert format_three_figures(1e-13) == "0"
    assert format_three_figures(2e-12, scale=0.5) == "0"


def test_format_vector_components_judges_each_component_against_the_row_scale() -> None:
    assert format_vector_components((1.28162e-18, -5.32134e-18, -0.153881)) == (
        "0",
        "0",
        "-0.153881",
    )
    assert format_vector_components((-0.0, -0.0, 0.0)) == ("0", "0", "0")
    assert format_vector_components((3e-11, 0.0, 0.0)) == ("3e-11", "0", "0")
    assert format_vector_components((3e-11, 0.0, 0.0), scale=0.4) == ("0", "0", "0")


def test_row_menu_action_with_a_submenu_adds_its_children_with_the_same_keys(qapp) -> None:
    from PySide6.QtWidgets import QMenu

    triggered: list[tuple[str, list[object]]] = []
    action = workflow_table_utils.RowMenuAction(
        text="Export",
        is_enabled=lambda keys: len(keys) == 1,
        trigger=lambda _keys: triggered.append(("parent", [])),
        tooltip_for=lambda keys: "" if len(keys) == 1 else "Select one row.",
        submenu=tuple(
            workflow_table_utils.RowMenuAction(
                text=name,
                is_enabled=bool,
                trigger=lambda keys, chosen=name: triggered.append((chosen, list(keys))),
            )
            for name in ("CIF", "Cell")
        ),
    )

    menu = QMenu()
    entry = workflow_table_utils.add_row_menu_action(menu, keys=["row1"], action=action)
    submenu = entry.menu()
    assert entry.text() == "Export"
    assert entry.isEnabled() is True
    assert [child.text() for child in submenu.actions()] == ["CIF", "Cell"]
    submenu.actions()[1].trigger()
    assert triggered == [("Cell", ["row1"])]

    disabled_menu = QMenu()
    disabled = workflow_table_utils.add_row_menu_action(
        disabled_menu, keys=["row1", "row2"], action=action
    )
    assert disabled.isEnabled() is False
    assert disabled.toolTip() == "Select one row."
    assert disabled_menu.toolTipsVisible() is True


def test_row_menu_submenu_children_get_keys_even_under_an_on_rows_parent(qapp) -> None:
    from PySide6.QtWidgets import QMenu

    seen: list[list[object]] = []
    action = workflow_table_utils.RowMenuAction(
        text="Export",
        is_enabled=bool,
        trigger=lambda _rows: None,
        on_rows=True,
        submenu=(
            workflow_table_utils.RowMenuAction(
                text="CIF", is_enabled=bool, trigger=lambda keys: seen.append(list(keys))
            ),
        ),
    )

    menu = QMenu()
    entry = workflow_table_utils.add_row_menu_action(
        menu, keys=["positivemuon:Site 1"], action=action, rows=[3]
    )
    entry.menu().actions()[0].trigger()

    assert seen == [["positivemuon:Site 1"]]


def test_table_natural_width_shows_every_column_before_the_table_is_shown(qapp) -> None:
    table = create_workflow_table(
        ("Name", "A long column heading", "Hidden"),
        default_resize_mode=QHeaderView.ResizeMode.ResizeToContents,
        stretch_last_section=False,
    )
    table.setRowCount(1)
    table.setItem(0, 0, QTableWidgetItem("A rather long name in this cell"))
    table.setColumnHidden(2, True)

    width = table_natural_width(table)
    table.setColumnHidden(2, False)
    assert table_natural_width(table) > width

    table.setColumnHidden(2, True)
    table.resize(width, 200)
    table.show()
    qapp.processEvents()
    assert not table.horizontalScrollBar().isVisible()
    for column in (0, 1):
        assert table.columnWidth(column) >= table.sizeHintForColumn(column)
    table.close()


def test_table_natural_width_counts_a_shortened_column_at_the_width_given(qapp) -> None:
    table = create_workflow_table(
        ("Name", "Charge"),
        default_resize_mode=QHeaderView.ResizeMode.ResizeToContents,
        stretch_last_section=False,
    )
    table.setRowCount(1)
    table.setItem(0, 0, QTableWidgetItem("A rather long name in this cell"))
    table.setItem(0, 1, QTableWidgetItem("Positive muon"))
    full = table_natural_width(table)
    name = max(table.horizontalHeader().sectionSizeHint(0), table.sizeHintForColumn(0))

    assert table_natural_width(table, shortened={0: 40}) == full - name + 40


@pytest.mark.parametrize(
    ("energy_ev", "signed", "text"),
    [
        (None, False, "–"),
        (0.495247, False, "495 meV"),
        (0.282726, True, "+283 meV"),
        (-0.282726, True, "\N{MINUS SIGN}283 meV"),
        (-0.0001, True, "0 meV"),
        (float("nan"), False, "–"),
        (float("inf"), True, "–"),
    ],
)
def test_format_energy_mev(energy_ev, signed, text) -> None:
    assert format_energy_mev(energy_ev, signed=signed) == text


def test_tabs_named_by_the_user_draw_no_base_line_like_the_fixed_ones(qapp) -> None:
    fixed = workflow_table_utils.JobTableTabs()
    named = workflow_table_utils.JobTableTabs(max_tab_chars=24)

    assert fixed.tabBar().drawBase() is False
    assert named.tabBar().drawBase() is False


def _make_flex_test_table(
    *,
    interactive_widths: dict[int, int] | None = None,
    fixed_widths: dict[int, int] | None = None,
) -> QTableWidget:
    table = workflow_table_utils.create_workflow_table(
        ("Label", "Status", "Total Energy (eV)", ""),
        default_resize_mode=QHeaderView.ResizeMode.ResizeToContents,
        stretch_last_section=False,
    )
    header = table.horizontalHeader()
    for column, width in (interactive_widths or {0: 120}).items():
        header.setSectionResizeMode(column, QHeaderView.ResizeMode.Interactive)
        table.setColumnWidth(column, width)
    for column, width in (fixed_widths or {3: 34}).items():
        header.setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)
        table.setColumnWidth(column, width)
    table.setRowCount(1)
    table.setItem(0, 0, QTableWidgetItem("job_1"))
    table.setItem(0, 1, QTableWidgetItem("completed"))
    table.setItem(0, 2, QTableWidgetItem("-1234.56"))
    return table


def test_distribute_spare_column_width_expands_proportionally_and_preserves_natural_width(
    qapp,
) -> None:
    table = _make_flex_test_table()
    workflow_table_utils.distribute_spare_column_width(table, {0: 1, 2: 3})
    header = table.horizontalHeader()
    assert header.sectionResizeMode(0) == QHeaderView.ResizeMode.Interactive
    assert header.sectionResizeMode(1) == QHeaderView.ResizeMode.ResizeToContents
    assert header.sectionResizeMode(2) == QHeaderView.ResizeMode.Fixed
    assert header.sectionResizeMode(3) == QHeaderView.ResizeMode.Fixed

    natural_before = workflow_table_utils.table_natural_width(table)
    energy_floor = max(header.sectionSizeHint(2), table.sizeHintForColumn(2))

    table.resize(900, 200)
    table.show()
    qapp.processEvents()

    viewport = table.viewport().width()
    assert header.length() == viewport
    assert table.horizontalScrollBar().maximum() == 0
    label_gain = table.columnWidth(0) - 120
    energy_gain = table.columnWidth(2) - energy_floor
    assert label_gain > 0
    assert energy_gain >= 3 * label_gain
    assert abs(energy_gain - 3 * label_gain) <= 3
    assert workflow_table_utils.table_natural_width(table) == natural_before
    table.close()


def test_distribute_spare_column_width_accepts_sequence_and_validates_inputs(qapp) -> None:
    table = _make_flex_test_table()
    header = table.horizontalHeader()

    with pytest.raises(ValueError, match="out of range"):
        workflow_table_utils.distribute_spare_column_width(table, {99: 1})
    with pytest.raises(ValueError, match="positive"):
        workflow_table_utils.distribute_spare_column_width(table, {0: 0})

    workflow_table_utils.distribute_spare_column_width(table, (0, 2))
    table.resize(800, 200)
    table.show()
    qapp.processEvents()
    assert header.length() == table.viewport().width()
    expanded_label = table.columnWidth(0)
    assert expanded_label > 120

    # Invalid replacement raises without detaching the working distributor.
    with pytest.raises(ValueError, match="positive"):
        workflow_table_utils.distribute_spare_column_width(table, {0: -1})
    table.resize(900, 200)
    qapp.processEvents()
    assert header.length() == table.viewport().width()

    # Reinstalling on an expanded table restores base width first instead of
    # freezing the expanded width as the new minimum floor.
    workflow_table_utils.distribute_spare_column_width(table, {0: 1, 2: 3})
    table.resize(220, 200)
    qapp.processEvents()
    assert table.columnWidth(0) == 120

    # Empty flex list detaches the distributor and restores original resize modes and base widths.
    table.resize(900, 200)
    qapp.processEvents()
    assert table.columnWidth(0) > 120
    workflow_table_utils.distribute_spare_column_width(table, ())
    qapp.processEvents()
    assert header.sectionResizeMode(0) == QHeaderView.ResizeMode.Interactive
    assert header.sectionResizeMode(2) == QHeaderView.ResizeMode.ResizeToContents
    assert table.columnWidth(0) == 120
    table.close()


def test_distribute_spare_column_width_caps_floors_and_measures_only_changed_columns(
    qapp, monkeypatch
) -> None:
    table = _make_flex_test_table()
    table.setItem(0, 1, QTableWidgetItem("failed · " + "SCF did not converge " * 10))
    measured: list[int] = []
    measure = table.sizeHintForColumn
    monkeypatch.setattr(
        table, "sizeHintForColumn", lambda column: measured.append(column) or measure(column)
    )
    with pytest.raises(ValueError, match="not a flex column"):
        workflow_table_utils.distribute_spare_column_width(
            table, {1: 1, 2: 1}, maximum_floors={0: 100}
        )
    workflow_table_utils.distribute_spare_column_width(
        table, {1: 1, 2: 1}, maximum_floors={1: 150}, cache_floors=True
    )
    table.resize(300, 200)
    table.show()
    qapp.processEvents()

    # Narrower than the floors: the long status asks for its cap, not its text.
    assert measure(1) > 150
    assert table.columnWidth(1) == 150
    assert table.horizontalScrollBar().maximum() > 0

    # A change measures its own column once; a resize or another column measures none.
    measured.clear()
    table.item(0, 2).setText("-1234567.89")
    table.item(0, 0).setText("job_1 renamed")
    table.resize(320, 200)
    qapp.processEvents()
    assert measured.count(2) == 1
    assert 1 not in measured
    assert table.columnWidth(2) >= measure(2)

    # Rows coming or going measure every column again.
    measured.clear()
    table.setRowCount(2)
    qapp.processEvents()
    assert {1, 2} <= set(measured)
    table.close()


def test_distribute_spare_column_width_defers_model_updates_during_header_drag(
    qapp, monkeypatch
) -> None:
    table = _make_flex_test_table()
    workflow_table_utils.distribute_spare_column_width(table, {0: 1, 2: 1})
    table.resize(900, 200)
    table.show()
    qapp.processEvents()

    # Simulate an active mouse drag on Label (col 0) followed by a mid-drag model update.
    monkeypatch.setattr(QApplication, "mouseButtons", lambda: Qt.MouseButton.LeftButton)
    table.setColumnWidth(0, 210)
    energy_before_release = table.columnWidth(2)
    table.item(0, 2).setText("-123456789012345.6789")
    qapp.processEvents()

    # Redistribution stays deferred while the drag is active.
    assert table.columnWidth(0) == 210
    assert table.columnWidth(2) == energy_before_release

    # Releasing the mouse button flushes the deferred redistribution cleanly.
    monkeypatch.setattr(QApplication, "mouseButtons", lambda: Qt.MouseButton.NoButton)
    QCoreApplication.sendEvent(
        table.horizontalHeader().viewport(),
        QEvent(QEvent.Type.UngrabMouse),
    )
    assert pump_until(lambda: table.horizontalHeader().length() == table.viewport().width())
    assert table.columnWidth(0) == 210
    assert table.columnWidth(2) >= table.sizeHintForColumn(2)
    table.close()


def test_distribute_spare_column_width_preserves_base_width_of_initially_hidden_interactive_column(
    qapp,
) -> None:
    table = _make_flex_test_table(interactive_widths={0: 150})
    table.setColumnHidden(0, True)
    workflow_table_utils.distribute_spare_column_width(table, {0: 1, 2: 1})
    table.resize(900, 200)
    table.show()
    qapp.processEvents()
    assert table.horizontalHeader().length() == table.viewport().width()

    # Showing column 0 later captures its original 150 px base width without pinning it.
    table.setColumnHidden(0, False)
    assert pump_until(lambda: table.horizontalHeader().length() == table.viewport().width())
    assert table.columnWidth(0) > 150

    table.resize(220, 200)
    qapp.processEvents()
    assert table.columnWidth(0) == 150
    table.close()


def test_distribute_spare_column_width_enforces_floor_and_scrolls_on_narrow_viewport(qapp) -> None:
    table = _make_flex_test_table()
    workflow_table_utils.distribute_spare_column_width(table, {0: 2, 2: 2})
    header = table.horizontalHeader()
    energy_floor = max(header.sectionSizeHint(2), table.sizeHintForColumn(2))

    table.resize(220, 200)
    table.show()
    qapp.processEvents()

    assert table.columnWidth(0) == 120
    assert table.columnWidth(2) == energy_floor
    assert table.horizontalScrollBar().maximum() > 0
    table.close()


def test_distribute_spare_column_width_preserves_user_dragged_interactive_column_width(
    qapp,
) -> None:
    table = _make_flex_test_table()
    workflow_table_utils.distribute_spare_column_width(table, {0: 1, 2: 1})
    table.resize(900, 200)
    table.show()
    qapp.processEvents()

    # User drags Label (col 0) to 210 px.
    table.setColumnWidth(0, 210)
    qapp.processEvents()
    assert table.columnWidth(0) == 210
    assert table.horizontalHeader().length() == table.viewport().width()

    # Subsequent wider viewport keeps Label at 210 px and expands Total Energy.
    table.resize(1100, 200)
    qapp.processEvents()
    assert table.columnWidth(0) == 210
    assert table.horizontalHeader().length() == table.viewport().width()

    # Subsequent narrow viewport still honours Label's 210 px floor and scrolls.
    table.resize(260, 200)
    qapp.processEvents()
    assert table.columnWidth(0) == 210
    assert table.horizontalScrollBar().maximum() > 0
    table.close()


def test_distribute_spare_column_width_updates_content_floor_on_dynamic_data_change(qapp) -> None:
    table = _make_flex_test_table()
    workflow_table_utils.distribute_spare_column_width(table, {0: 1, 2: 1})
    table.resize(340, 200)
    table.show()
    qapp.processEvents()

    narrow_energy_width = table.columnWidth(2)
    long_text = "-123456789012345.6789 eV (very long)"
    table.item(0, 2).setText(long_text)
    qapp.processEvents()

    expected_floor = max(
        table.horizontalHeader().sectionSizeHint(2),
        table.sizeHintForColumn(2),
    )
    assert table.columnWidth(2) >= expected_floor
    assert table.columnWidth(2) > narrow_energy_width

    table.resize(1100, 200)
    qapp.processEvents()
    assert table.horizontalHeader().length() == table.viewport().width()
    assert table.columnWidth(2) >= expected_floor
    table.close()


def test_distribute_spare_column_width_handles_hidden_columns_and_destroyed_table(qapp) -> None:
    table = _make_flex_test_table()
    workflow_table_utils.distribute_spare_column_width(table, {0: 1, 2: 1})
    table.resize(900, 200)
    table.show()
    qapp.processEvents()

    # Hiding the interactive column leaves the remaining flex column filling the viewport,
    # and showing it again restores normal floor-plus-spare sharing without pinning it.
    table.setColumnHidden(0, True)
    assert pump_until(lambda: table.horizontalHeader().length() == table.viewport().width())

    table.setColumnHidden(0, False)
    assert pump_until(lambda: table.horizontalHeader().length() == table.viewport().width())
    assert table.columnWidth(0) > 120

    # Queue a deferred redistribution via a data edit and destroy the table before it fires.
    table.item(0, 2).setText("-99999.9999")
    table.close()
    table.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not shiboken6.isValid(table)
    qapp.processEvents()


def test_apply_padded_table_rows_installs_padded_delegate_and_row_height(qapp) -> None:
    table = create_workflow_table(
        ("Name", "Value"),
        default_resize_mode=QHeaderView.ResizeMode.ResizeToContents,
        stretch_last_section=False,
    )
    table.setRowCount(1)
    table.setItem(0, 0, QTableWidgetItem("Site 1"))
    table.setItem(0, 1, QTableWidgetItem("1.234"))
    unpadded_width = table.sizeHintForColumn(0)

    workflow_table_utils.apply_padded_table_rows(table)
    table.resizeRowsToContents()

    assert isinstance(table.itemDelegate(), workflow_table_utils.PaddedCellDelegate)
    assert (
        table.verticalHeader().defaultSectionSize() == workflow_table_utils.PADDED_TABLE_ROW_HEIGHT
    )
    assert (
        table.verticalHeader().minimumSectionSize() == workflow_table_utils.PADDED_TABLE_ROW_HEIGHT
    )
    assert table.rowHeight(0) >= workflow_table_utils.PADDED_TABLE_ROW_HEIGHT
    assert (
        table.sizeHintForColumn(0)
        == unpadded_width + workflow_table_utils.PADDED_CELL_HORIZONTAL_PADDING
    )


def _balanced_table(rows: int = 1, *, note: str = "short note") -> QTableWidget:
    table = create_workflow_table(("Label", "Status", "Energy (eV)", "Note", ""))
    workflow_table_utils.apply_padded_table_rows(table)
    table.setRowCount(rows)
    for row in range(rows):
        for column, text in enumerate((f"relaxation_job_{row}", "completed", "-1234.56", note)):
            table.setItem(row, column, QTableWidgetItem(text))
        table.setCellWidget(row, 4, QPushButton("x"))
    workflow_table_utils.balance_table_columns(table, main_column=0, number_columns=(2,))
    return table


def _content(table: QTableWidget, column: int) -> int:
    return max(table.sizeHintForColumn(column), table.horizontalHeader().sectionSizeHint(column))


def test_balance_table_columns_fits_contents_and_gives_the_main_column_the_spare(
    qapp, restore_app_theme, designed_text_scale
) -> None:
    long_note = "a long free-text note " * 20
    table = _balanced_table(note=long_note)
    header = table.horizontalHeader()
    cap = workflow_table_utils.scaled_to_text(workflow_table_utils.TEXT_COLUMN_MAXIMUM_FLOOR)
    with pytest.raises(ValueError, match="out of range"):
        workflow_table_utils.balance_table_columns(table, main_column=9)
    table.resize(1000, 200)
    table.show()
    qapp.processEvents()

    floors = {column: min(_content(table, column), cap) for column in range(5)}
    spare = {column: table.columnWidth(column) - floors[column] for column in range(5)}
    assert header.length() == table.viewport().width()
    assert table.horizontalScrollBar().maximum() == 0
    # Status, the energy and the capped note grow by at most half their contents;
    # the button column keeps its width; the main column takes the rest.
    assert min(spare.values()) >= 0
    for column in (1, 2, 3):
        assert spare[column] <= floors[column] // 2
    assert spare[4] == 0
    assert spare[0] > sum(spare[column] for column in (1, 2, 3))
    # The note is shortened with … and its tooltip gives it whole.
    assert table.columnWidth(3) < _content(table, 3)
    rect = table.visualRect(table.model().index(0, 3))
    QApplication.sendEvent(
        table.viewport(),
        QHelpEvent(QEvent.Type.ToolTip, rect.center(), table.viewport().mapToGlobal(rect.center())),
    )
    assert QToolTip.text() == long_note
    QToolTip.hideText()
    # The energy is a number: its cells and header are right-aligned, its text as it was.
    assert shown_alignment(table, 0, 2) == Qt.AlignmentFlag.AlignRight
    assert table.horizontalHeaderItem(2).textAlignment() & Qt.AlignmentFlag.AlignRight
    assert shown_alignment(table, 0, 1) == Qt.AlignmentFlag.AlignLeft
    assert table.item(0, 2).text() == "-1234.56"

    # A few pixels too narrow: columns of text give up their cell padding evenly
    # rather than show a scroll bar; the text, a number's gap included, stays whole.
    pad = workflow_table_utils.PADDED_CELL_HORIZONTAL_PADDING
    table.resize(table.width() - table.viewport().width() + sum(floors.values()) - pad - 3, 200)
    qapp.processEvents()
    assert table.horizontalScrollBar().maximum() == 0
    given = [floors[column] - table.columnWidth(column) for column in range(4)]
    assert sum(given) == pad + 3
    # The energy's floor is its header label, which has no padding to give.
    shared = [amount for amount in given if amount]
    assert len(shared) == 3 and max(shared) - min(shared) <= 1
    assert table.columnWidth(2) >= header.sectionSizeHint(2)
    assert table.columnWidth(4) == floors[4]

    # A little narrower still: the padding is all given up and the energy gives
    # up its trailing gap, cell and header, so its digits and label stay whole.
    gap = workflow_table_utils.NUMBER_TRAILING_GAP
    delegate = table.itemDelegateForColumn(2)
    table.resize(table.width() - table.viewport().width() + sum(floors.values()) - 3 * pad - 2, 200)
    qapp.processEvents()
    assert table.horizontalScrollBar().maximum() == 0
    assert delegate.gap_given_up and header.gapless == {2}
    option = QStyleOptionViewItem()
    delegate.initStyleOption(option, table.model().index(0, 2))
    assert option.text == "-1234.56"
    assert table.columnWidth(2) >= option.fontMetrics.horizontalAdvance("-1234.56")
    label = QStyleOptionHeader()
    header.initStyleOptionForIndex(label, 2)
    assert not label.text.endswith(gap)
    # The column is measured as before, gap included, so the widths stay put.
    assert max(table.sizeHintForColumn(2), header.sectionSizeHint(2)) == floors[2]
    # Wide again, the gap comes back.
    table.resize(1000, 200)
    qapp.processEvents()
    assert not delegate.gap_given_up and header.gapless == frozenset()

    # Too narrow: every column keeps its floor and the table scrolls sideways by pixels.
    table.resize(300, 200)
    qapp.processEvents()
    assert all(table.columnWidth(column) == floors[column] for column in range(5))
    assert table.horizontalScrollBar().maximum() > 0
    assert table.horizontalScrollMode() == QAbstractItemView.ScrollMode.ScrollPerPixel

    # A width the user drags is kept through later resizes.
    table.resize(1000, 200)
    qapp.processEvents()
    header.resizeSection(1, 150)
    table.resize(1200, 200)
    qapp.processEvents()
    assert table.columnWidth(1) == 150
    assert header.length() == table.viewport().width()
    table.close()


def test_balance_table_columns_measures_a_300_row_table_once_per_change(qapp, monkeypatch) -> None:
    table = _balanced_table()
    measured: list[int] = []
    measure = table.sizeHintForColumn
    monkeypatch.setattr(
        table, "sizeHintForColumn", lambda column: measured.append(column) or measure(column)
    )
    table.resize(1000, 400)
    table.show()
    qapp.processEvents()

    def count(change) -> list[int]:
        measured.clear()
        change()
        for _ in range(3):
            qapp.processEvents()
        return sorted(measured)

    def fill() -> None:
        table.setRowCount(300)
        for row in range(300):
            for column, text in enumerate((f"job_{row}", "running", "-1234.56", "note")):
                table.setItem(row, column, QTableWidgetItem(text))
            table.setCellWidget(row, 4, QPushButton("x"))

    # Each column of text is measured once a change, the button column at most once
    # more, when Qt lays the buttons out again (the column holds the only widgets).
    def assert_measured(change, columns: set[int]) -> None:
        measured = count(change)
        assert [column for column in measured if column != 4] == sorted(columns - {4})
        assert measured.count(4) <= (2 if 4 in columns else 1)

    assert_measured(fill, {0, 1, 2, 3, 4})
    assert count(lambda: table.resize(1300, 400)) == []
    assert_measured(lambda: table.item(7, 1).setText("completed"), {1})
    assert count(lambda: table.cellWidget(7, 4).setText("remove")) == [4]
    assert count(lambda: None) == []
    table.close()


def test_balance_table_columns_settles_in_one_pass_when_rows_come_or_it_shows_again(
    qapp,
) -> None:
    table = _balanced_table()
    resized: list[int] = []
    table.horizontalHeader().sectionResized.connect(lambda column, *_: resized.append(column))
    table.resize(1000, 200)
    table.show()
    qapp.processEvents()

    # Enough rows for the vertical scroll bar: each column is sized once, for the
    # viewport the scroll bar leaves, not once before it shows and again after.
    resized.clear()
    table.setRowCount(40)
    for row in range(40):
        table.setItem(row, 0, QTableWidgetItem(f"job_{row}"))
    qapp.processEvents()
    assert table.verticalScrollBar().isVisible()
    assert len(resized) == len(set(resized))
    assert table.horizontalHeader().length() == table.viewport().width()

    resized.clear()
    table.hide()
    table.resize(1200, 200)
    table.show()
    qapp.processEvents()
    assert len(resized) == len(set(resized))
    assert table.horizontalHeader().length() == table.viewport().width()
    table.close()


def test_a_right_aligned_number_keeps_clear_of_the_next_column(
    qapp, restore_app_theme, designed_text_scale, monkeypatch
) -> None:
    table = _balanced_table()
    table.resize(1000, 200)
    table.show()
    qapp.processEvents()
    gap = workflow_table_utils.NUMBER_TRAILING_GAP

    def right_gap(image, left: int, width: int, top: int, bottom: int) -> int:
        scale = image.devicePixelRatio()
        x0, x1 = round(left * scale), round((left + width) * scale)
        # The middle half of the band: clear of borders at any display scale.
        quarter = (bottom - top) * scale / 4
        y0, y1 = round(top * scale + quarter), round(bottom * scale - quarter)
        background = image.pixelColor(x0 + 2, (y0 + y1) // 2)
        inked = [
            x
            for x in range(x0 + 1, x1 - 1)
            for y in range(y0, y1)
            if image.pixelColor(x, y) != background
        ]
        return round((x1 - 1 - max(inked)) / scale)

    rect = table.visualRect(table.model().index(0, 2))
    header = table.horizontalHeader()

    def gaps() -> tuple[int, int]:
        cell = right_gap(
            table.viewport().grab().toImage(),
            rect.left(),
            rect.width(),
            rect.top(),
            rect.bottom(),
        )
        label = right_gap(
            header.grab().toImage(),
            header.sectionViewportPosition(2),
            header.sectionSize(2),
            0,
            header.height(),
        )
        return cell, label

    # The energy's text and its header label each end the gap further in from
    # the right than a plain right-aligned text would, padding kept: about 6 px
    # at the designed text size.
    gapped = gaps()
    monkeypatch.setattr(workflow_table_utils, "NUMBER_TRAILING_GAP", "")
    plain = gaps()
    monkeypatch.undo()
    expected = [
        table.fontMetrics().horizontalAdvance(gap),
        header.fontMetrics().horizontalAdvance(gap),
    ]
    assert all(4 <= width <= 8 for width in expected)
    # Within a pixel: the ink moves by the rasterised, not the rounded, advance.
    shifts = [a - b for a, b in zip(gapped, plain, strict=True)]
    assert all(abs(shift - width) <= 1 for shift, width in zip(shifts, expected, strict=True))
    assert table.columnWidth(2) >= max(table.sizeHintForColumn(2), header.sectionSizeHint(2))

    # Every line of a label carries the gap, the units under a name as well.
    table.horizontalHeaderItem(2).setText("Total Energy\n(eV)")
    option = QStyleOptionHeader()
    header.initStyleOptionForIndex(option, 2)
    assert option.text == f"Total Energy{gap}\n(eV){gap}"

    # A number dragged narrower than its text and gap is shortened, and its
    # tooltip gives it whole.
    header.resizeSection(
        2, table.sizeHintForColumn(2) - workflow_table_utils.PADDED_CELL_HORIZONTAL_PADDING - 2
    )
    qapp.processEvents()
    cell = table.visualRect(table.model().index(0, 2))
    QApplication.sendEvent(
        table.viewport(),
        QHelpEvent(QEvent.Type.ToolTip, cell.center(), table.viewport().mapToGlobal(cell.center())),
    )
    assert QToolTip.text() == "-1234.56"
    QToolTip.hideText()

    # Alignment changes how the cells are drawn, not their data, so copying and
    # exporting, which read the data, are unaffected; the editor opens right-aligned.
    assert table.item(0, 2).text() == "-1234.56"
    assert table.item(0, 2).data(Qt.ItemDataRole.TextAlignmentRole) is None
    table.editItem(table.item(0, 2))
    editor = table.indexWidget(table.model().index(0, 2))
    assert isinstance(editor, QLineEdit)
    assert editor.alignment() & Qt.AlignmentFlag.AlignRight
    table.close()


def test_selection_feedback_reserves_run_button_widths_and_keeps_focus_on_table_when_disabled(
    qapp,
) -> None:
    """Run buttons keep stable widths across selection and return focus to the table when disabled."""

    from PySide6.QtWidgets import QPushButton, QVBoxLayout, QWidget

    window = QWidget()
    layout = QVBoxLayout(window)
    table = create_workflow_table(("Row", "Status"), accessible_name="Jobs", parent=window)
    table.setRowCount(2)
    statuses = ["ready", "ready"]
    for row in range(2):
        table.setItem(row, 0, QTableWidgetItem(f"r{row}"))
        table.setItem(row, 1, QTableWidgetItem(statuses[row]))
    run_local = QPushButton(window)
    run_cluster = QPushButton(window)
    after_toggle = QPushButton("Job Dashboard", window)
    for widget in (table, run_local, run_cluster, after_toggle):
        layout.addWidget(widget)
    QWidget.setTabOrder(table, run_local)
    QWidget.setTabOrder(run_local, run_cluster)
    QWidget.setTabOrder(run_cluster, after_toggle)

    feedback = workflow_table_utils.SelectionFeedback(
        table,
        run_local_button=run_local,
        run_cluster_button=run_cluster,
        status_for_row=lambda row: statuses[row],
    )
    window.show()
    window.activateWindow()
    qapp.processEvents()

    # Widths already accommodate "Run selected …" before any row is selected,
    # so the containing window's minimum width never grows when rows are selected.
    all_window_width = window.minimumSizeHint().width()
    all_local_min = run_local.minimumWidth()
    all_cluster_min = run_cluster.minimumWidth()
    select_table_rows(table, [0])
    qapp.processEvents()
    assert run_local.text() == workflow_table_utils.RUN_SELECTED_LOCAL_TEXT
    assert run_cluster.text() == workflow_table_utils.RUN_SELECTED_CLUSTER_TEXT
    assert run_local.minimumWidth() == all_local_min >= run_local.sizeHint().width()
    assert run_cluster.minimumWidth() == all_cluster_min >= run_cluster.sizeHint().width()
    assert window.minimumSizeHint().width() == all_window_width

    # Submitting disables the focused run button; focus returns to the table, not the tray toggle.
    run_local.setFocus(Qt.FocusReason.TabFocusReason)
    qapp.processEvents()
    assert QApplication.focusWidget() is run_local
    statuses[:] = ["queued", "queued"]
    table.item(0, 1).setText("queued")
    table.item(1, 1).setText("queued")
    qapp.processEvents()

    assert not run_local.isEnabled()
    assert not run_cluster.isEnabled()
    assert QApplication.focusWidget() is table
    assert QApplication.focusWidget() is not after_toggle

    feedback.release()
    window.close()


@pytest.mark.parametrize(
    "light_theme_at_text_scale", [1.0, 1.5, 2.0], ids=["x1", "x1.5", "x2"], indirect=True
)
def test_tree_table_rows_look_like_a_workflow_tables(qapp, light_theme_at_text_scale) -> None:
    headers = ("Site", "Size", "fX")
    rows = [("1", "4", "0.25"), ("2", "4", "0.75")]
    tree = create_tree_table(headers)
    group = QTreeWidgetItem(["Cluster 1", "", ""])
    group.addChildren([QTreeWidgetItem(list(row)) for row in rows])
    tree.addTopLevelItem(group)
    group.setFirstColumnSpanned(True)
    group.setExpanded(True)
    table = create_workflow_table(headers)
    fill_workflow_table(table, rows)
    for view in (tree, table):
        view.resize(500, 260)
        view.show()
    group.child(1).setSelected(True)
    qapp.processEvents()

    image = tree.viewport().grab().toImage()

    def colour_at(x: int, y: int) -> QColor:
        # The middle of the logical pixel: a HiDPI grab has several device pixels to each.
        ratio = image.devicePixelRatio()
        return image.pixelColor(int((x + 0.5) * ratio), int((y + 0.5) * ratio))

    gridline = QColor(table_gridline())
    palette = current_palette()
    group_row, plain_row, selected_row = (
        tree.visualItemRect(item) for item in (group, group.child(0), group.child(1))
    )
    assert group_row.height() == plain_row.height() == table.rowHeight(0)
    # The right edge of the Size column, where no text is drawn.
    edge = tree.columnViewportPosition(1) + tree.columnWidth(1) - 1
    assert colour_at(edge, plain_row.center().y()) == gridline
    assert colour_at(edge, selected_row.center().y()) == gridline
    assert colour_at(edge, group_row.center().y()) == QColor(palette.bg_surface)
    assert colour_at(edge - 5, plain_row.top() + 2) == QColor(palette.bg_surface_alt)
    assert colour_at(edge - 5, plain_row.bottom()) == gridline
    # A selected row keeps its own underline.
    assert colour_at(edge, selected_row.bottom()) != gridline
    for view in (tree, table):
        view.close()
