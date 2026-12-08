"""Behaviour tests for the unified 8-column Magnetic Fields page (``MagneticFieldWidget``)."""

from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QComboBox, QPushButton, QToolButton

from mufinder.app.magnetic_field_widget import (
    MANAGE_SAMPLES_TEXT,
    MANAGE_STRUCTURES_TEXT,
    MagneticFieldRowDisplay,
    MagneticFieldWidget,
)
from mufinder.app.theme import THEME_DARK, THEME_LIGHT, apply_theme
from tests.support.qt import find_control, press_key


def _row(
    label: str = "Site 1",
    *,
    row_id: UUID | None = None,
    site_text: str = "8c · site 1",
    magnetic_structure_id: UUID | None = None,
    sample_id: UUID | None = None,
    status: str = "ready",
    status_reason: str = "",
    field_text: str = "–",
    field_tooltip: str = "",
    configured: bool = False,
    has_result: bool = False,
    has_error: bool = False,
    can_calculate: bool = True,
    can_open_analysis: bool = True,
    stale: bool = False,
) -> MagneticFieldRowDisplay:
    return MagneticFieldRowDisplay(
        row_id=row_id or uuid4(),
        label=label,
        site_text=site_text,
        site_tooltip=site_text,
        magnetic_structure_id=magnetic_structure_id,
        sample_id=sample_id,
        status=status,
        status_reason=status_reason,
        field_text=field_text,
        field_tooltip=field_tooltip,
        configured=configured,
        has_result=has_result,
        has_error=has_error,
        can_calculate=can_calculate,
        can_open_analysis=can_open_analysis,
        stale=stale,
    )


def _combo_at(widget: MagneticFieldWidget, row: int, column: int) -> QComboBox:
    cell = widget.table.cellWidget(row, column)
    assert isinstance(cell, QComboBox)
    return cell


def _button_at(widget: MagneticFieldWidget, row: int, column: int) -> QPushButton | QToolButton:
    cell = widget.table.cellWidget(row, column)
    assert isinstance(cell, (QPushButton, QToolButton))
    return cell


def test_empty_state_and_header_buttons(qapp) -> None:
    widget = MagneticFieldWidget()
    widget.set_state(rows=[], magnetic_structures=[], samples=[], has_host=True)
    widget.show()
    QApplication.processEvents()

    try:
        assert widget.row_count() == 0
        assert not widget._empty_label.isHidden()
        assert "Add sites…" in widget._empty_label.text()
        assert "Add manual site…" in widget._empty_label.text()
        assert widget.table.columnCount() == 8

        manage_struct: list[tuple[list[UUID], bool]] = []
        manage_sample: list[tuple[list[UUID], bool]] = []
        widget.manage_magnetic_structures_requested.connect(
            lambda ids, select: manage_struct.append((list(ids), select))
        )
        widget.manage_samples_requested.connect(
            lambda ids, select: manage_sample.append((list(ids), select))
        )

        find_control(widget, "Magnetic structures…", QPushButton).click()
        find_control(widget, "Samples…", QPushButton).click()
        assert manage_struct == [([], False)]
        assert manage_sample == [([], False)]

        assert not find_control(widget, "Calculate all", QPushButton).isEnabled()
        assert not find_control(widget, "Polarisation →", QPushButton).isEnabled()
        assert not find_control(widget, "Open results", QPushButton).isEnabled()
    finally:
        widget.close()


def test_rows_display_inline_edit_and_combo_assignment(qapp) -> None:
    struct_a = (uuid4(), "AFM")
    struct_b = (uuid4(), "Helix")
    sample_a = (uuid4(), "Plate")
    r1 = _row(
        "Site 1",
        magnetic_structure_id=struct_a[0],
        sample_id=sample_a[0],
        status="completed",
        field_text="0.5421 (×4)",
        has_result=True,
        configured=True,
    )
    r2 = _row(
        "Site 2",
        magnetic_structure_id=None,
        sample_id=None,
        status="incomplete",
        status_reason="Choose a magnetic structure.",
        can_calculate=False,
        can_open_analysis=False,
    )

    widget = MagneticFieldWidget()
    widget.set_state(
        rows=[r1, r2],
        magnetic_structures=[struct_a, struct_b],
        samples=[sample_a],
        has_host=True,
    )
    widget.resize(1160, 776)
    widget.show()
    QApplication.processEvents()

    try:
        assert widget._empty_label.isHidden()
        assert widget.row_count() == 2
        assert widget.table.item(0, 0).text() == "Site 1"
        assert widget.table.item(0, 4).text() == "completed"
        assert widget.table.item(0, 5).text() == "0.5421 (×4)"
        assert _button_at(widget, 0, 6).text() == "Configured…"
        assert _button_at(widget, 1, 6).text() == "Configure…"
        # No horizontal scrollbar overflow at 1160px width.
        assert widget.table.horizontalScrollBar().maximum() == 0

        # Inline label edit emits row_renamed.
        renamed: list[tuple[UUID, str]] = []
        widget.row_renamed.connect(lambda rid, text: renamed.append((rid, text)))
        widget.table.item(0, 0).setText("Site 1 renamed")
        assert renamed == [(r1.row_id, "Site 1 renamed")]

        # Assigning a structure from combo emits magnetic_structure_assigned.
        assigned_struct: list[tuple[list[UUID], UUID | None]] = []
        widget.magnetic_structure_assigned.connect(
            lambda ids, sid: assigned_struct.append((list(ids), sid))
        )
        struct_combo = _combo_at(widget, 1, 2)
        struct_combo.setCurrentIndex(struct_combo.findText(struct_b[1]))
        assert assigned_struct == [([r2.row_id], struct_b[0])]

        # Choosing "Manage magnetic structures…" emits select_mode=True.
        manage_struct: list[tuple[list[UUID], bool]] = []
        widget.manage_magnetic_structures_requested.connect(
            lambda ids, select: manage_struct.append((list(ids), select))
        )
        struct_combo.setCurrentIndex(struct_combo.findText(MANAGE_STRUCTURES_TEXT))
        assert manage_struct == [([r2.row_id], True)]

        # Choosing "Manage samples…" emits select_mode=True.
        manage_sample: list[tuple[list[UUID], bool]] = []
        widget.manage_samples_requested.connect(
            lambda ids, select: manage_sample.append((list(ids), select))
        )
        sample_combo = _combo_at(widget, 0, 3)
        sample_combo.setCurrentIndex(sample_combo.findText(MANAGE_SAMPLES_TEXT))
        assert manage_sample == [([r1.row_id], True)]
    finally:
        widget.close()


def test_selection_action_bar_calculate_button_and_polarisation_handoff(qapp) -> None:
    struct_id = uuid4()
    r1 = _row(
        "Site 1",
        magnetic_structure_id=struct_id,
        status="completed",
        field_text="0.2500",
        has_result=True,
    )
    r2 = _row(
        "Site 2",
        magnetic_structure_id=struct_id,
        status="ready",
    )

    widget = MagneticFieldWidget()
    widget.set_state(
        rows=[r1, r2], magnetic_structures=[(struct_id, "FM")], samples=[], has_host=True
    )
    widget.show()
    QApplication.processEvents()

    try:
        calc_btn = widget._calculate_button
        assert calc_btn.text() == "Calculate all"
        assert calc_btn.isEnabled()

        calculated: list[list[UUID]] = []
        widget.calculate_requested.connect(lambda ids: calculated.append(list(ids)))
        calc_btn.click()
        assert calculated == [[r1.row_id, r2.row_id]]

        # Polarisation with no selection emits empty selection (controller uses all completed rows).
        pol: list[list[UUID]] = []
        widget.open_polarisation_requested.connect(lambda ids: pol.append(list(ids)))
        widget._polarisation_button.click()
        assert pol == [[]]

        # Selecting row 2 switches Calculate button to "Calculate selected" and configures selected.
        widget.select_rows_for_keys([str(r2.row_id)])
        assert calc_btn.text() == "Calculate selected"
        calc_btn.click()
        assert calculated[-1] == [r2.row_id]

        configured: list[list[UUID]] = []
        widget.configure_requested.connect(lambda ids: configured.append(list(ids)))
        find_control(widget, "Configure selected parameters…", QPushButton).click()
        assert configured == [[r2.row_id]]
    finally:
        widget.close()


@pytest.mark.parametrize("key", [Qt.Key.Key_Delete, Qt.Key.Key_Backspace])
def test_delete_and_backspace_shortcuts_request_row_removal(qapp, key: Qt.Key) -> None:
    r1 = _row("Site 1")
    r2 = _row("Site 2")
    widget = MagneticFieldWidget()
    widget.set_state(rows=[r1, r2], magnetic_structures=[], samples=[], has_host=True)
    widget.show()
    QApplication.processEvents()

    try:
        removed: list[tuple[list[UUID], bool]] = []
        widget.remove_requested.connect(lambda ids, from_kbd: removed.append((list(ids), from_kbd)))
        widget.select_rows_for_keys([str(r1.row_id)])
        widget.table.setFocus()
        press_key(key)
        assert len(removed) == 1
        assert removed[0][0] == [r1.row_id]
    finally:
        widget.close()


def test_context_menu_double_click_and_theme_recolor(qapp) -> None:
    struct_id = uuid4()
    completed = _row(
        "Completed row",
        magnetic_structure_id=struct_id,
        status="completed",
        field_text="0.4100",
        has_result=True,
    )
    failed = _row(
        "Failed row",
        magnetic_structure_id=struct_id,
        status="failed",
        status_reason="muesr error",
        has_error=True,
    )
    widget = MagneticFieldWidget()
    widget.set_state(
        rows=[completed, failed],
        magnetic_structures=[(struct_id, "FM")],
        samples=[],
        has_host=True,
    )
    widget.show()
    QApplication.processEvents()

    try:
        # Context menu entries reflect row state.
        menu_actions = widget._row_menu_actions()
        completed_actions = {
            action.text: action.is_enabled((completed.row_id,)) for action in menu_actions
        }
        assert completed_actions["Calculate"] is True
        assert completed_actions["Open results"] is True
        assert completed_actions["Inspect failure"] is False
        assert completed_actions["Dipolar tensor…"] is True
        assert completed_actions["Nuclear widths…"] is True

        failed_actions = {
            action.text: action.is_enabled((failed.row_id,)) for action in menu_actions
        }
        assert failed_actions["Open results"] is False
        assert failed_actions["Inspect failure"] is True

        # Double-clicking completed opens results; double-clicking failed inspects failure.
        opened: list[UUID] = []
        inspected: list[UUID] = []
        widget.open_results_requested.connect(opened.append)
        widget.inspect_failure_requested.connect(inspected.append)
        widget._on_cell_double_clicked(0, 1)
        widget._on_cell_double_clicked(1, 1)
        assert opened == [(completed.row_id,)]
        assert inspected == [failed.row_id]

        # Theme switch preserves selection and updates foreground brushes cleanly.
        widget.select_rows_for_keys([str(completed.row_id)])
        apply_theme(qapp, THEME_DARK)
        QApplication.processEvents()
        assert widget.selected_row_ids() == (completed.row_id,)
        apply_theme(qapp, THEME_LIGHT)
        QApplication.processEvents()
        assert widget.selected_row_ids() == (completed.row_id,)
    finally:
        widget.close()
