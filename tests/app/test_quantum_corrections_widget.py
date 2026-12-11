"""The Quantum Corrections page: unified Phonon Jobs table and Run Jobs bar."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QGroupBox,
    QHeaderView,
    QLabel,
    QPushButton,
)

from mufinder.app import theme, workflow_table_utils
from mufinder.app.quantum_corrections_widget import (
    ORPHAN_ROW_NOTE,
    SITE_COLUMNS,
    QuantumCorrectionsWidget,
    QuantumSourceRow,
)
from mufinder.app.theme import status_brush
from mufinder.app.workflow_row_widget import READ_ONLY_NOT_CONFIGURABLE_TEXT
from mufinder.app.workflow_table_utils import (
    PADDED_TABLE_ROW_HEIGHT,
    REMOVE_SELECTED_TEXT,
    PaddedCellDelegate,
)
from tests.support.controllers import StubRowRemover
from tests.support.qt import open_and_take_focus
from tests.support.row_configure import check_row_configure_targets
from tests.support.row_menu import (
    ENDED_ROW_STATUSES,
    assert_offers_no_reset,
    install_fake_menu,
    open_row_menu,
    trigger,
)

_MODE_COLUMN = 2
_STATUS_COLUMN = 3
_ZPE_COLUMN = 5
_CORRECTED_COLUMN = 6
_HESSIAN_COLUMN = 9
_CONFIGURE_COLUMN = 11
_REMOVE_COLUMN = 12


def _row(index: int = 0, status: str = "ready", **fields) -> QuantumSourceRow:
    values = {
        "key": f"site-{index}",
        "label": f"Site {index}",
        "charge_state": "positive muon",
        "relative_energy": "0.000",
        "displacements": "9",
        "source_job": f"relax_{index}",
        "num_farms_display": "1",
        "status": status,
    }
    return QuantumSourceRow(**{**values, **fields})


def _completed(index: int = 0, **fields) -> QuantumSourceRow:
    values = {
        "zpe": "0.558",
        "corrected_energy": "0.000",
        "widths": "0.36 0.21 0.18",
        "witness": "-0.008",
        "muon_modes": "1136.3, 3225.0, 4632.8",
        "result_id": f"result-{index}",
    }
    return _row(index, "completed", **{**values, **fields})


def _orphan_row(result_id: str = "result-old", **fields) -> QuantumSourceRow:
    values = {
        "key": f"result:{result_id}",
        "label": "8g · site 1",
        "charge_state": "positive muon",
        "relative_energy": "–",
        "displacements": "",
        "source_job": "",
        "num_farms_display": "–",
        "status": "completed",
        "zpe": "0.700",
        "widths": "0.30 0.20 0.10",
        "witness": "-0.010",
        "muon_modes": "1000.0, 2000.0, 3000.0",
        "result_id": result_id,
        "notes": (ORPHAN_ROW_NOTE,),
        "read_only": True,
        "removable": True,
        "has_job": True,
    }
    return QuantumSourceRow(**{**values, **fields})


def _text_cells(widget: QuantumCorrectionsWidget, row: int) -> list[str]:
    table = widget._sources_table
    return [table.item(row, column).text() for column in range(_CONFIGURE_COLUMN)]


# --- the table ---------------------------------------------------------------------------


def test_unified_table_lists_a_site_with_its_result_and_a_dash_without(qapp) -> None:
    widget = QuantumCorrectionsWidget()
    widget.set_sources(
        [
            _completed(0, label="8g · site 1"),
            _row(1, "ready", relative_energy="+0.257", label="16m · site 2"),
        ]
    )
    table = widget._sources_table

    assert [table.horizontalHeaderItem(column).text() for column in range(table.columnCount())] == [
        "Site",
        "Charge",
        "Mode",
        "Status",
        "ΔE (eV)",
        "ZPE (eV)",
        "Δ(E + ZPE) (eV)",
        "Widths (Å)",
        "w1",
        "Hessian",
        "Farms",
        "Parameters",
        "",
    ]
    assert table.isColumnHidden(_HESSIAN_COLUMN)
    assert _text_cells(widget, 0) == [
        "8g · site 1",
        "positive muon",
        "Full cell",
        "completed",
        "0.000",
        "0.558",
        "0.000",
        "0.36 0.21 0.18",
        "-0.008",
        "–",
        "1",
    ]
    assert _text_cells(widget, 1) == [
        "16m · site 2",
        "positive muon",
        "Full cell",
        "ready",
        "+0.257",
        "–",
        "–",
        "–",
        "–",
        "–",
        "1",
    ]
    assert table.accessibleName() == "Phonon Jobs"
    assert isinstance(table.itemDelegate(), PaddedCellDelegate)
    assert table.verticalHeader().defaultSectionSize() == PADDED_TABLE_ROW_HEIGHT


def test_every_header_has_a_one_line_tooltip(qapp) -> None:
    widget = QuantumCorrectionsWidget()
    table = widget._sources_table

    for column, (title, tooltip) in enumerate(SITE_COLUMNS):
        item = table.horizontalHeaderItem(column)
        assert item.text() == title
        assert item.toolTip() == tooltip
        assert tooltip and "\n" not in tooltip


def test_column_resize_modes_distribute_spare_width_and_fix_remove_column(qapp) -> None:
    widget = QuantumCorrectionsWidget()
    table = widget._sources_table
    header = table.horizontalHeader()

    # distribute_spare_column_width owns cols 0 (Site), 7 (Widths), and 9 (Hessian) in Fixed mode.
    assert header.sectionResizeMode(0) == QHeaderView.ResizeMode.Fixed
    assert header.sectionResizeMode(7) == QHeaderView.ResizeMode.Fixed
    assert header.sectionResizeMode(_HESSIAN_COLUMN) == QHeaderView.ResizeMode.Fixed
    for column in (1, 2, 3, 4, 5, 6, 8, 10, 11):
        assert header.sectionResizeMode(column) == QHeaderView.ResizeMode.ResizeToContents
    assert header.sectionResizeMode(_REMOVE_COLUMN) == QHeaderView.ResizeMode.Fixed
    assert table.columnWidth(_REMOVE_COLUMN) == max(34, header.minimumSectionSize())


def test_displacements_source_job_and_modes_move_to_the_row_tooltip(qapp) -> None:
    widget = QuantumCorrectionsWidget()
    widget.set_sources([_completed(0, label="8g · site 1"), _row(1)])
    table = widget._sources_table

    for column in range(_CONFIGURE_COLUMN):
        assert table.item(0, column).toolTip() == (
            "Mode: Full cell\nDisplacements: 9\nSource job: relax_0\n"
            "Muon modes (cm⁻¹): 1136.3, 3225.0, 4632.8"
        )
    assert table.item(1, 0).toolTip() == "Mode: Full cell\nDisplacements: 9\nSource job: relax_1"


def test_page_uses_standard_header_and_phonon_and_run_jobs_groupboxes(qapp) -> None:
    widget = QuantumCorrectionsWidget()
    labels = [label.text() for label in widget.findChildren(QLabel)]
    assert "Quantum Corrections" in labels
    assert (
        "Compute Gamma-point muon zero-point energies, widths, and host-mode coupling "
        "with CASTEP phonons."
    ) in labels
    assert [group.title() for group in widget.findChildren(QGroupBox)] == [
        "Phonon Jobs",
        "Run Jobs",
    ]
    assert not hasattr(widget, "_results_table")
    assert not hasattr(widget, "_next_button")
    assert not hasattr(widget, "open_energy_barriers_requested")


def test_set_sources_skips_rebuild_when_unchanged(qapp) -> None:
    widget = QuantumCorrectionsWidget()
    widget.set_sources([_row()])
    set_counts: list[int] = []
    original = widget._sources_table.setRowCount
    widget._sources_table.setRowCount = lambda count: (set_counts.append(count), original(count))[1]

    widget.set_sources([_row()])
    assert set_counts == []

    widget.set_sources([_row(status="running")])
    assert set_counts != []


def test_set_sources_empty_then_populated(qapp) -> None:
    widget = QuantumCorrectionsWidget()
    widget.set_sources([])
    assert widget._sources_table.rowCount() == 0
    widget.set_sources([_row()])
    assert widget._sources_table.rowCount() == 1
    widget.set_sources([])
    assert widget._sources_table.rowCount() == 0


def test_status_uses_the_shared_colours_and_follows_a_theme_change(qapp) -> None:
    widget = QuantumCorrectionsWidget()
    widget.set_sources([_row(status="failed")])
    status_item = widget._sources_table.item(0, _STATUS_COLUMN)
    assert status_item.foreground().color().name() == status_brush("failed").color().name()

    status_item.setForeground(QBrush(QColor("#123456")))
    widget.changeEvent(QEvent(QEvent.Type.PaletteChange))

    assert status_item.foreground().color().name() == status_brush("failed").color().name()


def test_the_site_cell_is_read_only(qapp) -> None:
    widget = QuantumCorrectionsWidget()
    widget.set_sources([_row()])
    table = widget._sources_table

    assert table.editTriggers() == QAbstractItemView.EditTrigger.NoEditTriggers
    assert not table.item(0, 0).flags() & Qt.ItemFlag.ItemIsEditable
    assert "Site catalogue" in table.horizontalHeaderItem(0).toolTip()


def test_source_table_selects_rows_by_key(qapp) -> None:
    widget = QuantumCorrectionsWidget()
    widget.set_sources([_row(0, "failed"), _row(1, "failed")])

    assert widget.select_rows_for_keys(["no-such-site"]) is False
    assert widget.select_rows_for_keys(["site-1"]) is True
    assert widget.selected_source_keys() == ["site-1"]


def test_corrected_energy_header_says_its_zero_is_among_sites_with_a_result(qapp) -> None:
    tooltip = dict(SITE_COLUMNS)["Δ(E + ZPE) (eV)"]

    assert "lowest such sum among sites with a current result" in tooltip
    assert "non-positive muon mode" in tooltip
    assert "at least two comparable sites have current results" in tooltip
    assert "flagged sites count" in tooltip
    assert "\n" not in tooltip


# --- a result flagged when it was stored ---------------------------------------------------


def test_a_row_with_phonon_warnings_marks_its_zpe_and_ranking_and_says_why(qapp) -> None:
    widget = QuantumCorrectionsWidget()
    warning = "Selected muon-dominated modes include non-positive frequencies."
    widget.set_sources(
        [
            _completed(0, zpe="0.654", corrected_energy="+0.353", warnings=(warning,)),
            _completed(1),
        ]
    )
    table = widget._sources_table

    assert table.item(0, _ZPE_COLUMN).text() == "0.654 ⚠"
    assert table.item(0, _CORRECTED_COLUMN).text() == "+0.353 ⚠"
    assert table.item(1, _ZPE_COLUMN).text() == "0.558"
    assert table.item(1, _CORRECTED_COLUMN).text() == "0.000"
    for column in range(_CONFIGURE_COLUMN):
        assert table.item(0, column).toolTip().startswith(f"⚠ {warning}\n")
    assert "⚠" not in table.item(1, 0).toolTip()


def test_a_zpe_from_an_earlier_geometry_is_marked_and_explained(qapp) -> None:
    widget = QuantumCorrectionsWidget()
    note = "From an earlier geometry."
    widget.set_sources(
        [
            _completed(0, zpe="0.654", corrected_energy="–", zpe_mark="earlier", notes=(note,)),
            _completed(1, zpe="0.700", corrected_energy="–", zpe_mark="unconfirmed", notes=(note,)),
            _completed(
                2,
                zpe="0.200",
                corrected_energy="–",
                zpe_mark="earlier",
                warnings=("A warning.",),
            ),
        ]
    )
    table = widget._sources_table

    assert table.item(0, _ZPE_COLUMN).text() == "0.654 (earlier)"
    assert table.item(1, _ZPE_COLUMN).text() == "0.700 (unconfirmed)"
    assert table.item(2, _ZPE_COLUMN).text() == "0.200 ⚠ (earlier)"
    assert table.item(0, _CORRECTED_COLUMN).text() == "–"
    assert table.item(0, 0).toolTip().startswith(f"{note}\n")


# --- read-only orphan result rows -----------------------------------------------------------


def test_read_only_orphan_row_disables_configure_and_stays_openable_and_removable(
    qapp, monkeypatch: pytest.MonkeyPatch, confirmed_destructive_actions
) -> None:
    widget = QuantumCorrectionsWidget()
    opened: list[str] = []
    removed: list[list[str]] = []
    widget.analysis_requested.connect(opened.append)
    widget.set_row_remover(
        StubRowRemover(
            lambda keys: (
                removed.append(list(keys)),
                widget.set_sources([r for r in widget._source_rows if r.key not in keys]),
            )
        )
    )
    widget.set_sources([_row(0), _orphan_row()])
    table = widget._sources_table

    assert not table.item(1, 0).flags() & Qt.ItemFlag.ItemIsEditable
    assert ORPHAN_ROW_NOTE in table.item(1, 0).toolTip()
    assert "Displacements" not in table.item(1, 0).toolTip()
    configure_btn = table.cellWidget(1, _CONFIGURE_COLUMN)
    remove_btn = table.cellWidget(1, _REMOVE_COLUMN)
    assert not configure_btn.isEnabled()
    assert configure_btn.toolTip() == READ_ONLY_NOT_CONFIGURABLE_TEXT
    assert remove_btn.isEnabled()

    table.selectRow(1)
    assert widget.selected_source_keys() == ["result:result-old"]
    assert not widget._batch_configure_button.isEnabled()
    assert widget._open_analysis_button.isEnabled()
    widget._open_analysis_button.click()
    assert opened == ["result-old"]

    install_fake_menu(monkeypatch)
    menu = open_row_menu(table, row=1)
    assert menu.action("Configure…").enabled is False
    assert menu.action("Configure…").tooltip == READ_ONLY_NOT_CONFIGURABLE_TEXT
    assert menu.action("Remove").enabled is True

    remove_btn.click()
    assert len(confirmed_destructive_actions) == 1
    assert removed == [["result:result-old"]]
    assert [row.key for row in widget._source_rows] == ["site-0"]


def test_run_all_and_mixed_selection_exclude_read_only_rows(qapp) -> None:
    widget = QuantumCorrectionsWidget()
    widget.set_sources([_row(0), _orphan_row()])
    local: list[list[str]] = []
    cluster: list[list[str]] = []
    widget.submit_local_requested.connect(local.append)
    widget.submit_cluster_requested.connect(cluster.append)

    widget._sources_table.clearSelection()
    widget._submit_local_button.click()
    widget._submit_cluster_button.click()
    assert local == [["site-0"]]
    assert cluster == [["site-0"]]

    widget._sources_table.selectAll()
    widget._submit_local_button.click()
    assert local == [["site-0"], ["site-0"]]

    widget._sources_table.selectRow(1)
    assert widget._submit_local_button.isEnabled() is False
    assert widget._submit_local_button.toolTip() == "The selected row is completed."


# --- controls, configure, run, analysis & removal -----------------------------------------


def test_run_buttons_run_all_rows_when_nothing_is_selected(qapp) -> None:
    widget = QuantumCorrectionsWidget()
    widget.set_sources([_row(0), _row(1)])
    local: list[list[str]] = []
    cluster: list[list[str]] = []
    widget.submit_local_requested.connect(local.append)
    widget.submit_cluster_requested.connect(cluster.append)

    assert widget._submit_local_button.text() == "Run all locally"
    assert widget._submit_cluster_button.text() == "Run all on cluster"
    assert widget._submit_local_button.isEnabled()
    widget._submit_local_button.click()
    widget._submit_cluster_button.click()
    assert local == [["site-0", "site-1"]]
    assert cluster == [["site-0", "site-1"]]

    widget._sources_table.selectRow(1)
    assert widget._selection_count_label.text() == "1 selected"
    assert widget._submit_local_button.text() == "Run selected locally"
    assert widget._submit_cluster_button.text() == "Run selected on cluster"
    widget._submit_local_button.click()
    assert local[-1] == ["site-1"]


def test_row_configure_opens_its_row_only(qapp, monkeypatch: pytest.MonkeyPatch) -> None:
    widget = QuantumCorrectionsWidget()
    widget.set_sources([_row(0), _row(1), _row(2)])
    opened: list[set[str]] = []
    widget.configure_requested.connect(lambda keys: opened.append(set(keys)))
    widget.show()
    try:
        check_row_configure_targets(
            monkeypatch,
            widget._sources_table,
            configure_column=_CONFIGURE_COLUMN,
            batch_button=widget._batch_configure_button,
            opened=opened,
            key_at_row=lambda row: f"site-{row}",
        )
    finally:
        widget.close()


def test_blank_source_row_controls_are_named_row_n(qapp) -> None:
    widget = QuantumCorrectionsWidget()
    widget.set_sources([_row(0, label="Site A"), _row(1, label="")])
    table = widget._sources_table

    assert table.cellWidget(0, _CONFIGURE_COLUMN).accessibleName() == "Configure Site A"
    assert table.cellWidget(1, _CONFIGURE_COLUMN).accessibleName() == "Configure row 2"
    assert table.cellWidget(0, _REMOVE_COLUMN).accessibleName() == "Remove Site A"
    assert table.cellWidget(1, _REMOVE_COLUMN).accessibleName() == "Remove row 2"


def test_the_page_has_no_reset_button(qapp) -> None:
    widget = QuantumCorrectionsWidget()
    widget.set_sources([_row(0, "failed"), _row(1, "stopped"), _row(2, "cancelled")])

    texts = [button.text() for button in widget.findChildren(QPushButton)]

    assert not [text for text in texts if "reset" in text.casefold()]
    assert widget._sources_table.toolTip().startswith("Right-click selected rows")


@pytest.mark.parametrize("status", ENDED_ROW_STATUSES)
def test_an_ended_row_menu_runs_configures_and_removes_without_reset(
    qapp, monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    widget = QuantumCorrectionsWidget()
    widget.set_sources([_row(0, status), _row(1, "completed")])
    submitted: list[object] = []
    configured: list[object] = []
    widget.submit_local_requested.connect(submitted.append)
    widget.configure_requested.connect(configured.append)
    install_fake_menu(monkeypatch)

    menu = open_row_menu(widget._sources_table, row=0)

    assert_offers_no_reset(menu)
    assert menu.action("Remove").enabled is True
    trigger(menu, "Run local")
    trigger(menu, "Configure…")
    assert submitted == [["site-0"]]
    assert configured == [["site-0"]]


def test_row_menu_offers_the_shared_core_and_enabled_remove_without_reset(
    qapp, monkeypatch: pytest.MonkeyPatch, confirmed_destructive_actions
) -> None:
    widget = QuantumCorrectionsWidget()
    widget.set_sources([_row(0, "failed"), _row(1, "running"), _row(2, "cancelled")])
    cancelled: list[object] = []
    configured: list[object] = []
    widget.cancel_requested.connect(cancelled.append)
    widget.configure_requested.connect(configured.append)
    install_fake_menu(monkeypatch)
    widget._sources_table.selectAll()

    menu = open_row_menu(widget._sources_table)

    texts = [action.text for action in menu.actions]
    assert [text.split(" (")[0] for text in texts] == [
        "Run local",
        "Run on cluster",
        "Cancel",
        "Inspect failure",
        "Configure…",
        "Remove",
        "Open containing folder",
        "Export inputs/outputs…",
    ]
    assert menu.action("Remove").enabled is True
    assert "Run local (2 of 3)" in texts
    menu.action("Cancel (1 of 3)").triggered.emit()
    assert cancelled == [["site-1"]]
    menu.action("Configure…").triggered.emit()
    assert configured == [["site-0", "site-1", "site-2"]]


@pytest.mark.parametrize("via", ["row_x", "remove_selected", "Delete", "Backspace", "menu"])
def test_every_removal_entry_point_confirms_and_delegates_to_row_remover(
    qapp, monkeypatch: pytest.MonkeyPatch, confirmed_destructive_actions, via: str
) -> None:
    widget = QuantumCorrectionsWidget()
    removed: list[list[str]] = []

    def _drop(keys) -> None:
        removed.append(list(keys))
        widget.set_sources([row for row in widget._source_rows if row.key not in keys])

    widget.set_row_remover(StubRowRemover(_drop, cancelling=lambda keys: int("site-0" in keys)))
    widget.set_sources([_row(0, "running"), _completed(1)])
    open_and_take_focus(widget)
    try:
        widget._sources_table.selectRow(0)
        QApplication.processEvents()
        if via == "row_x":
            widget._sources_table.cellWidget(0, _REMOVE_COLUMN).click()
        elif via == "remove_selected":
            assert widget._remove_selected_button.text() == REMOVE_SELECTED_TEXT
            widget._remove_selected_button.click()
        elif via in ("Delete", "Backspace"):
            widget._sources_table.setFocus()
            QApplication.processEvents()
            QTest.keyClick(
                widget._sources_table,
                Qt.Key.Key_Delete if via == "Delete" else Qt.Key.Key_Backspace,
            )
        else:
            install_fake_menu(monkeypatch)
            trigger(open_row_menu(widget._sources_table, row=0), "Remove")

        assert len(confirmed_destructive_actions) == 1
        assert (
            "queued or running and will be cancelled" in confirmed_destructive_actions[0]["detail"]
        )
        assert removed == [["site-0"]]
        assert [row.key for row in widget._source_rows] == ["site-1"]
    finally:
        widget.close()


def test_declining_removal_via_row_x_changes_nothing(qapp, monkeypatch: pytest.MonkeyPatch) -> None:
    widget = QuantumCorrectionsWidget()
    removed: list[list[str]] = []
    widget.set_row_remover(StubRowRemover(lambda keys: removed.append(list(keys))))
    widget.set_sources([_completed(0)])
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: False)

    widget._sources_table.cellWidget(0, _REMOVE_COLUMN).click()

    assert removed == []
    assert [row.key for row in widget._source_rows] == ["site-0"]


def test_open_analysis_acts_on_the_one_selected_row_with_a_result(qapp) -> None:
    widget = QuantumCorrectionsWidget()
    widget.set_sources([_completed(0, label="8g · site 1"), _row(1), _completed(2)])
    opened: list[str] = []
    widget.analysis_requested.connect(opened.append)
    button = widget._open_analysis_button
    assert button.text() == "Open analysis"
    assert button.isEnabled() is False
    assert button.toolTip() == "Select one completed result."

    widget._sources_table.selectRow(1)
    assert button.isEnabled() is False
    assert button.toolTip() == "Select one completed result."

    widget._sources_table.selectRow(0)
    assert button.isEnabled() is True
    assert button.toolTip() == "Open the phonon modes and coupling of the selected site."
    button.click()
    assert opened == ["result-0"]

    widget._sources_table.selectAll()
    assert button.isEnabled() is False
    assert button.toolTip() == "Select one completed result."


def test_table_rebuild_preserves_keyboard_focus_on_row_cell_widget(qapp) -> None:
    widget = QuantumCorrectionsWidget()
    widget.set_sources([_row(0), _row(1)])
    open_and_take_focus(widget)
    try:
        configure_btn = widget._sources_table.cellWidget(1, _CONFIGURE_COLUMN)
        configure_btn.setFocus(Qt.FocusReason.TabFocusReason)
        QApplication.processEvents()
        assert widget.focusWidget() is configure_btn

        # Rebuild with a changed row status: focus stays on site-1's new Configure button.
        widget.set_sources([_row(0, "running"), _row(1)])
        QApplication.processEvents()
        assert widget.focusWidget() is widget._sources_table.cellWidget(1, _CONFIGURE_COLUMN)
    finally:
        widget.close()


# --- layout ------------------------------------------------------------------------------


def test_page_needs_less_width_than_the_default_window(qapp) -> None:
    theme.apply_theme(qapp, theme.THEME_LIGHT)
    widget = QuantumCorrectionsWidget()
    widget.set_sources(
        [
            _completed(0, label="16m · site 12"),
            _row(1, "running", label="8g · site 2"),
        ]
    )

    # The default window is 1333 px wide, and the navigator takes its share of it.
    assert widget.minimumSizeHint().width() <= 1000
    widget.close()


def test_tab_order_follows_visual_layout(qapp) -> None:
    widget = QuantumCorrectionsWidget()
    expected = [
        widget._sources_table,
        widget._add_sites_button,
        widget._open_analysis_button,
        widget._remove_selected_button,
        widget._batch_configure_button,
        widget._submit_local_button,
        widget._submit_cluster_button,
    ]
    seen: list[object] = []
    node = widget._sources_table
    for _ in range(100):
        if node in expected and node not in seen:
            seen.append(node)
        node = node.nextInFocusChain()
        if node is None or node is widget._sources_table:
            break
    assert seen == expected
    widget.close()


def test_hessian_column_shows_for_transition_states_with_themed_verdicts_and_no_overflow(
    qapp,
) -> None:
    theme.apply_theme(qapp, theme.THEME_LIGHT)
    widget = QuantumCorrectionsWidget()
    widget.resize(1160, 776)
    widget.show()
    try:
        # Equilibrium-only rows hide the Hessian column.
        widget.set_sources([_completed(0, label="8g · site 1")])
        QApplication.processEvents()
        table = widget._sources_table
        assert table.isColumnHidden(_HESSIAN_COLUMN)
        assert table.horizontalScrollBar().maximum() == 0

        # Adding transition-state rows reveals Mode + Hessian verdicts without horizontal overflow.
        widget.set_sources(
            [
                _completed(0, label="8g · site 1", mode="Full cell"),
                _completed(
                    1,
                    label="TS 1",
                    mode="Muon only",
                    witness="–",
                    hessian="1 imag (muon)",
                    hessian_warning=False,
                    is_transition_state=True,
                ),
                _completed(
                    2,
                    label="TS 2",
                    mode="Muon only",
                    witness="–",
                    hessian="1 imag (unrelaxed estimate)",
                    hessian_warning=True,
                    is_transition_state=True,
                ),
                _completed(
                    3,
                    label="TS 3",
                    mode="Full cell",
                    hessian="2 imag ⚠",
                    hessian_warning=True,
                    is_transition_state=True,
                ),
            ]
        )
        QApplication.processEvents()
        assert not table.isColumnHidden(_HESSIAN_COLUMN)
        assert table.item(1, _MODE_COLUMN).text() == "Muon only"
        assert table.item(1, _HESSIAN_COLUMN).text() == "1 imag (muon)"
        assert table.item(2, _HESSIAN_COLUMN).text() == "1 imag (unrelaxed estimate)"
        assert table.item(3, _HESSIAN_COLUMN).text() == "2 imag ⚠"
        assert "Mode: Muon only" in table.item(1, 0).toolTip()
        assert "Hessian: 1 imag (muon)" in table.item(1, 0).toolTip()

        palette = theme.current_palette()
        assert (
            table.item(1, _HESSIAN_COLUMN).foreground().color().name()
            == QColor(palette.success).name()
        )
        assert (
            table.item(2, _HESSIAN_COLUMN).foreground().color().name()
            == QColor(palette.warning).name()
        )
        assert (
            table.item(3, _HESSIAN_COLUMN).foreground().color().name()
            == QColor(palette.warning).name()
        )
        assert table.horizontalScrollBar().maximum() == 0

        # Theme switch re-applies palette-derived Hessian foregrounds.
        table.item(1, _HESSIAN_COLUMN).setForeground(QBrush(QColor("#111111")))
        widget.changeEvent(QEvent(QEvent.Type.PaletteChange))
        assert (
            table.item(1, _HESSIAN_COLUMN).foreground().color().name()
            == QColor(palette.success).name()
        )
    finally:
        widget.close()
