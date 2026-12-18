"""Behaviour tests for the 7-column ``PolarisationTabWidget``."""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QPushButton, QToolButton

from mufinder.app.icons import icon
from mufinder.app.polarisation_tab_widget import (
    EMPTY_NO_FIELDS_TEXT,
    EMPTY_NO_SIMULATIONS_TEXT,
    PolarisationRowDisplay,
    PolarisationTabWidget,
)
from mufinder.app.theme import THEME_DARK, THEME_LIGHT, apply_theme, status_color
from tests.support.qt import find_control, press_key


def _sim_row(
    sim_id: str = "sim-1",
    title: str = "ZF powder",
    *,
    sources_text: str = "Site 1",
    experiment_text: str = "ZF · polycrystal",
    relaxation_text: str = "Static · nuclear fields",
    status_text: str = "Current",
    status_key: str = "completed",
    status_tooltip: str = "Up to date.",
    can_recalculate: bool = True,
    stale: bool = False,
    has_warnings: bool = False,
) -> PolarisationRowDisplay:
    return PolarisationRowDisplay(
        simulation_id=sim_id,
        title=title,
        sources_text=sources_text,
        sources_tooltip=f"Sources: {sources_text}",
        experiment_text=experiment_text,
        experiment_tooltip=f"{experiment_text} · 10 μs",
        relaxation_text=relaxation_text,
        relaxation_tooltip=f"{relaxation_text} · 10 μs",
        status_text=status_text,
        status_key=status_key,
        status_tooltip=status_tooltip,
        row_tooltip=f"Simulation: {title}\nSources: {sources_text}",
        can_recalculate=can_recalculate,
        stale=stale,
        has_warnings=has_warnings,
    )


def _cell_button(widget: PolarisationTabWidget, row: int, col: int) -> QPushButton | QToolButton:
    cell = widget.table.cellWidget(row, col)
    assert isinstance(cell, (QPushButton, QToolButton))
    return cell


def test_two_empty_states_and_go_to_local_fields_signal(qapp) -> None:
    widget = PolarisationTabWidget()
    widget.show()
    QApplication.processEvents()
    try:
        # Empty state (a): no completed local field calculations.
        widget.set_state(rows=(), has_completed_fields=False, has_host=True)
        QApplication.processEvents()
        assert widget.row_count() == 0
        assert widget.table.isHidden()
        assert not widget._empty_container.isHidden()
        assert widget._empty_label.text() == EMPTY_NO_FIELDS_TEXT
        go_btn = find_control(widget, "Go to Local fields", QPushButton)
        assert not go_btn.isHidden()
        assert not find_control(widget, "New simulation…", QPushButton).isEnabled()

        switched: list[bool] = []
        widget.go_to_local_fields_requested.connect(lambda: switched.append(True))
        go_btn.click()
        assert switched == [True]

        # Empty state (b): completed local fields exist, 0 simulations.
        widget.set_state(rows=(), has_completed_fields=True, has_host=True)
        QApplication.processEvents()
        assert widget.table.isHidden()
        assert not widget._empty_container.isHidden()
        assert widget._empty_label.text() == EMPTY_NO_SIMULATIONS_TEXT
        assert go_btn.isHidden()
        new_btn = find_control(widget, "New simulation…", QPushButton)
        assert new_btn.isEnabled()

        created: list[bool] = []
        widget.new_simulation_requested.connect(lambda: created.append(True))
        new_btn.click()
        assert created == [True]
    finally:
        widget.close()


def test_rows_table_columns_inline_rename_double_click_and_action_bar(qapp) -> None:
    r1 = _sim_row("s1", "ZF powder", sources_text="Site 1 (67%), Site 2 (33%)")
    r2 = _sim_row(
        "s2",
        "LF 100 mT",
        status_text="Stale (missing source)",
        status_key="failed",
        can_recalculate=False,
        stale=True,
    )
    widget = PolarisationTabWidget()
    widget.set_state(rows=[r1, r2], has_completed_fields=True, has_host=True)
    widget.resize(1160, 776)
    widget.show()
    QApplication.processEvents()

    try:
        assert widget.table.columnCount() == 7
        headers = [widget.table.horizontalHeaderItem(i).text() for i in range(7)]
        assert headers == [
            "Label",
            "Sources",
            "Experiment",
            "Relaxation",
            "Status",
            "Parameters",
            "",
        ]
        assert widget.table.columnWidth(6) == 34
        assert widget.table.horizontalScrollBar().maximum() == 0
        assert widget._empty_container.isHidden()

        # Cell text and tooltips.
        assert widget.table.item(0, 0).text() == "ZF powder"
        assert "Site 1 (67%)" in widget.table.item(0, 1).text()
        assert "Site 1 (67%)" in widget.table.item(0, 1).toolTip()
        assert _cell_button(widget, 0, 5).text() == "Configure…"
        assert _cell_button(widget, 0, 6).icon().cacheKey() == icon("remove").cacheKey()
        assert "ZF powder" in _cell_button(widget, 0, 5).accessibleName()
        assert "ZF powder" in _cell_button(widget, 0, 6).accessibleName()

        # Inline label edit emits rename_requested.
        renamed: list[tuple[str, str]] = []
        widget.rename_requested.connect(lambda sid, title: renamed.append((sid, title)))
        widget.table.item(0, 0).setText("ZF updated")
        assert renamed == [("s1", "ZF updated")]

        # Revert restores original label without emitting rename_requested again.
        widget.revert_row_label("s1", "ZF powder")
        assert widget.table.item(0, 0).text() == "ZF powder"
        assert len(renamed) == 1

        # Double-clicking a non-editable cell opens plot; double-clicking label does not.
        opened: list[str] = []
        widget.open_plot_requested.connect(opened.append)
        widget._on_cell_double_clicked(0, 0)
        assert opened == []
        widget._on_cell_double_clicked(0, 2)
        assert opened == ["s1"]

        # Action bar buttons track selection accurately.
        widget.select_simulations(["s1"])
        assert widget._selection_count_label.text() == "1 selected"
        assert find_control(widget, "Duplicate", QPushButton).isEnabled()
        assert find_control(widget, "Open plot", QPushButton).isEnabled()
        assert find_control(widget, "Export data…", QPushButton).isEnabled()
        assert find_control(widget, "Delete selected", QPushButton).isEnabled()
        assert find_control(widget, "Recalculate", QPushButton).isEnabled()

        # Selecting only the removed-source simulation disables Recalculate.
        widget.select_simulations(["s2"])
        assert not find_control(widget, "Recalculate", QPushButton).isEnabled()

        # Selecting both enables Recalculate, Open plot, Delete selected; disables single-row actions.
        widget.select_simulations(["s1", "s2"])
        assert widget._selection_count_label.text() == "2 selected"
        assert not find_control(widget, "Duplicate", QPushButton).isEnabled()
        assert not find_control(widget, "Export data…", QPushButton).isEnabled()
        assert find_control(widget, "Open plot", QPushButton).isEnabled()
        assert find_control(widget, "Delete selected", QPushButton).isEnabled()
        assert find_control(widget, "Recalculate", QPushButton).isEnabled()

        recalc_calls: list[tuple[str, ...]] = []
        widget.recalculate_requested.connect(lambda ids: recalc_calls.append(tuple(ids)))
        find_control(widget, "Recalculate", QPushButton).click()
        assert recalc_calls == [("s1", "s2")]
    finally:
        widget.close()


@pytest.mark.parametrize("key", [Qt.Key.Key_Delete, Qt.Key.Key_Backspace])
def test_delete_and_backspace_shortcuts_request_simulation_deletion(qapp, key: Qt.Key) -> None:
    r1 = _sim_row("s1", "ZF powder")
    r2 = _sim_row("s2", "LF 100 mT")
    widget = PolarisationTabWidget()
    widget.set_state(rows=[r1, r2], has_completed_fields=True, has_host=True)
    widget.show()
    QApplication.processEvents()

    try:
        deleted: list[tuple[tuple[str, ...], bool]] = []
        widget.delete_requested.connect(
            lambda ids, confirmed: deleted.append((tuple(ids), confirmed))
        )
        widget.select_simulations(["s1"])
        widget.table.setFocus()
        press_key(key)
        assert deleted == [(("s1",), False)]
    finally:
        widget.close()


def test_context_menu_actions_and_theme_status_recolouring(restore_app_theme) -> None:
    qapp = restore_app_theme
    r1 = _sim_row("s1", "Current sim", status_text="Current", status_key="completed")
    r2 = _sim_row(
        "s2",
        "Removed sim",
        status_text="Stale (missing source)",
        status_key="failed",
        can_recalculate=False,
    )
    widget = PolarisationTabWidget()
    widget.set_state(rows=[r1, r2], has_completed_fields=True, has_host=True)
    widget.show()
    QApplication.processEvents()

    try:
        actions = widget._row_menu_actions()
        assert [action.text for action in actions] == [
            "Open plot",
            "Configure…",
            "Duplicate",
            "Recalculate",
            "Export data…",
            "Delete…",
        ]
        by_text = {action.text: action for action in actions}
        assert by_text["Open plot"].is_enabled(("s1",)) is True
        assert by_text["Configure…"].is_enabled(("s1",)) is True
        assert by_text["Configure…"].is_enabled(("s1", "s2")) is False
        assert by_text["Duplicate"].is_enabled(("s1",)) is True
        assert by_text["Duplicate"].is_enabled(("s1", "s2")) is False
        assert by_text["Recalculate"].is_enabled(("s1",)) is True
        assert by_text["Recalculate"].is_enabled(("s2",)) is False
        assert by_text["Recalculate"].is_enabled(("s1", "s2")) is True
        assert by_text["Export data…"].is_enabled(("s1",)) is True
        assert by_text["Export data…"].is_enabled(("s1", "s2")) is False
        assert by_text["Delete…"].is_enabled(("s1", "s2")) is True

        # Theme switch updates status cell foregrounds via status_brush().
        apply_theme(qapp, THEME_DARK)
        QApplication.processEvents()
        assert widget.table.item(0, 4).foreground().color() == status_color("completed")
        assert widget.table.item(1, 4).foreground().color() == status_color("failed")

        apply_theme(qapp, THEME_LIGHT)
        QApplication.processEvents()
        assert widget.table.item(0, 4).foreground().color() == status_color("completed")
        assert widget.table.item(1, 4).foreground().color() == status_color("failed")
    finally:
        widget.close()
