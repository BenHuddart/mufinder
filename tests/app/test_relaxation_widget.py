"""Tests for pristine-relaxation widget supercell controls and layout sizing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QGroupBox,
    QLabel,
    QMessageBox,
    QPushButton,
    QToolButton,
)

from mufinder.app import workflow_row_widget as workflow_row_widget_module
from mufinder.app import workflow_table_utils
from mufinder.app import selection_snapshot as selection_snapshot_module
from mufinder.app.selection_snapshot import SelectionScope
from mufinder.app.param_dialog import ParameterDialog
from mufinder.app.export_dialogs import CASTEP_CELL_FORMAT, CIF_FORMAT
from mufinder.app.relaxation_adapter import expand_pristine_relaxation_jobs
from mufinder.app.relaxation_widget import PristineRelaxationWidget
from mufinder.app.theme import THEME_LIGHT, apply_theme
from mufinder.app.workflow_parameters import kpoint_exclusive_hint
from mufinder.app.relaxation_types import (
    PristineRelaxationConfig,
    PristineRelaxationRow,
    RelaxationRunState,
)
from mufinder.app.selection_snapshot import SelectionSnapshotToolButton
from mufinder.app.workflow_config_codecs import (
    deserialize_pristine_relaxation_config,
    serialize_pristine_relaxation_config,
)
from mufinder.app.workflow_table_utils import EXPORT_RELAXED_STRUCTURE_ACTION_TEXT
from mufinder.castep_io import write_cell
from mufinder.castep_io.types import BlockSection, ValueWithUnit
from mufinder.domain.models import Structure
from mufinder.services.structure_export import (
    NO_STRUCTURE_REASON,
    NOT_COMPLETED_REASON,
    RelaxedStructureExport,
)
from mufinder.persistence.codec import to_jsonable
from tests.support.job_tables import answer_parameter_dialogs
from tests.support.parameter_dialogs import (
    check_dialog_names_rows,
)
from tests.support.qt import (
    answer_next_message_box,
    click_button,
    open_and_take_focus,
    pump_until,
    record_warnings,
    select_table_rows,
    type_into_cell,
)
from tests.support.row_menu import (
    install_fake_menu,
    open_row_menu,
)
from tests.support.controllers import StubRowRemover
from tests.support.structures import si_pair_host


#: The table's viewport at the 1280x864 default window with a vertical scrollbar.
_DEFAULT_WINDOW_TABLE_WIDTH = 893


def _pristine_page_with_rows(qapp, count: int) -> PristineRelaxationWidget:
    apply_theme(qapp, THEME_LIGHT)
    view = PristineRelaxationWidget()
    view.resize(_DEFAULT_WINDOW_TABLE_WIDTH + 71, 600)
    for _ in range(count):
        view._add_row()
    view.show()
    return view


_ALL_CANCELS = "With 'All 2 selected rows', 1 job is queued or running and will be cancelled."


_ONE_CANCELS = "With 'This row only', 1 job is queued or running and will be cancelled."


class TestRelaxationWidgetTableLabelsAndRemoval:
    def test_relaxation_widget_supercell_dropdown_lists_project_cells(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        widget.set_supercell_options(
            [
                {
                    "label": "convergence_cutoff 2x2x1",
                    "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]],
                }
            ]
        )
        widget._add_row()

        combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
        assert isinstance(combo, QComboBox)
        labels = [combo.itemText(index) for index in range(combo.count())]
        assert labels[0] == "Unit cell"
        assert "convergence_cutoff 2x2x1" in labels
        assert labels[-1] == "Manage supercells…"

    def test_relaxation_widget_queued_row_locks_controls_and_parameters(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        label = widget._label_at_row(0)

        widget.set_runtime_states({label: RelaxationRunState(status="queued")})

        label_item = widget._table.item(0, widget._LABEL_COLUMN)
        assert label_item is not None
        assert not bool(label_item.flags() & Qt.ItemFlag.ItemIsEditable)
        combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
        assert isinstance(combo, QComboBox)
        assert not combo.isEnabled()
        configure_button = widget._table.cellWidget(0, widget._CONFIGURE_COLUMN)
        assert isinstance(configure_button, QPushButton)
        assert configure_button.text() == "Configured…"
        remove_button = widget._table.cellWidget(0, widget._REMOVE_COLUMN)
        assert isinstance(remove_button, QToolButton)
        assert remove_button.isEnabled()
        row_id = widget._row_id_at(0)
        assert row_id is not None
        assert widget._row_parameters_locked((row_id,)) is True

    def test_relaxation_widget_cancelled_row_keeps_parameters_editable(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        label = widget._label_at_row(0)

        widget.set_runtime_states({label: RelaxationRunState(status="cancelled")})

        label_item = widget._table.item(0, widget._LABEL_COLUMN)
        assert label_item is not None
        assert bool(label_item.flags() & Qt.ItemFlag.ItemIsEditable)
        combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
        assert isinstance(combo, QComboBox)
        assert combo.isEnabled()
        row_id = widget._row_id_at(0)
        assert row_id is not None
        assert widget._row_parameters_locked((row_id,)) is False

    def test_relaxation_widget_supercell_dropdown_create_emits_signal(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        widget.set_supercell_options(
            [
                {
                    "label": "convergence_cutoff 2x2x1",
                    "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]],
                }
            ]
        )
        widget._add_row()

        row_id = widget._row_id_at(0)
        assert row_id is not None

        requested: list[int] = []
        widget.row_supercell_edit_requested.connect(lambda payload: requested.append(int(payload)))

        combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
        assert isinstance(combo, QComboBox)
        combo.setCurrentIndex(combo.count() - 1)

        assert requested == [row_id]

    def test_relaxation_widget_supercell_dropdown_selection_sets_matrix(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        widget.set_supercell_options(
            [
                {
                    "label": "convergence_cutoff 2x2x1",
                    "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]],
                }
            ]
        )
        widget._add_row()

        row_id = widget._row_id_at(0)
        assert row_id is not None

        combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
        assert isinstance(combo, QComboBox)
        index = combo.findText("convergence_cutoff 2x2x1")
        assert index >= 0
        combo.setCurrentIndex(index)

        assert widget.row_supercell_matrix(row_id) == ((2, 0, 0), (0, 2, 0), (0, 0, 1))

    def test_relaxation_widget_supercell_selection_can_apply_to_selected_rows(
        self,
        qapp,
        monkeypatch,
    ) -> None:
        widget = PristineRelaxationWidget()
        widget.set_supercell_options(
            [
                {
                    "label": "convergence_cutoff 2x2x1",
                    "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]],
                }
            ]
        )
        widget._add_row()
        widget._add_row()
        first_id = widget._row_id_at(0)
        second_id = widget._row_id_at(1)
        assert first_id is not None
        assert second_id is not None

        questions: list[str] = []
        monkeypatch.setattr(
            selection_snapshot_module,
            "ask_selection_scope",
            lambda _parent, title, *_args, **_kw: (
                questions.append(title) or SelectionScope.ALL_SELECTED
            ),
        )

        selection = widget._table.selectionModel()
        assert selection is not None
        for row in (0, 1):
            selection.select(
                widget._table.model().index(row, 0),
                QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
            )
        combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
        assert isinstance(combo, QComboBox)
        # Simulate the press snapshot (real interaction captures it via mousePressEvent).
        combo.selection_snapshot_rows = (0, 1)
        combo.setCurrentIndex(combo.findText("convergence_cutoff 2x2x1"))

        expected = ((2, 0, 0), (0, 2, 0), (0, 0, 1))
        assert questions == ["Apply to selected rows?"]
        assert widget.row_supercell_matrix(first_id) == expected
        assert widget.row_supercell_matrix(second_id) == expected

    def test_relaxation_widget_supercell_selection_can_stay_on_current_row(
        self,
        qapp,
        monkeypatch,
    ) -> None:
        widget = PristineRelaxationWidget()
        widget.set_supercell_options(
            [
                {
                    "label": "convergence_cutoff 2x2x1",
                    "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]],
                }
            ]
        )
        widget._add_row()
        widget._add_row()
        first_id = widget._row_id_at(0)
        second_id = widget._row_id_at(1)
        assert first_id is not None
        assert second_id is not None

        monkeypatch.setattr(
            selection_snapshot_module,
            "ask_selection_scope",
            lambda *_args, **_kw: SelectionScope.CLICKED_ONLY,
        )

        selection = widget._table.selectionModel()
        assert selection is not None
        for row in (0, 1):
            selection.select(
                widget._table.model().index(row, 0),
                QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
            )
        combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
        assert isinstance(combo, QComboBox)
        # Simulate the press snapshot.
        combo.selection_snapshot_rows = (0, 1)
        combo.setCurrentIndex(combo.findText("convergence_cutoff 2x2x1"))

        assert widget.row_supercell_matrix(first_id) == ((2, 0, 0), (0, 2, 0), (0, 0, 1))
        assert widget.row_supercell_matrix(second_id) is None

    def test_relaxation_widget_lattice_columns_fit_a_value_and_its_change(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        label = widget._label_at_row(0)
        widget.set_runtime_states(
            {
                label: RelaxationRunState(
                    status="completed",
                    lattice_a=4.7091,
                    lattice_b=4.7091,
                    lattice_c=3.1878,
                    host_lattice_lengths=(4.695, 4.695, 3.18),
                )
            }
        )
        widget.show()
        QApplication.processEvents()
        table = widget._table
        metrics = table.fontMetrics()

        for column in (
            widget._LATTICE_A_COLUMN,
            widget._LATTICE_B_COLUMN,
            widget._LATTICE_C_COLUMN,
        ):
            text = table.item(0, column).text()
            assert table.columnWidth(column) >= metrics.horizontalAdvance(text) + 12
        widget.close()

    def test_relaxation_widget_lattice_cells_show_the_change_against_the_host(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        label = widget._label_at_row(0)

        widget.set_runtime_states(
            {
                label: RelaxationRunState(
                    status="completed",
                    lattice_a=4.7091,
                    lattice_b=4.68,
                    lattice_c=3.18,
                    host_lattice_lengths=(4.695, 4.695, 3.18),
                )
            }
        )

        table = widget._table
        assert table.item(0, widget._LATTICE_A_COLUMN).text() == "4.7091 (+0.30 %)"
        assert table.item(0, widget._LATTICE_B_COLUMN).text() == "4.68 (-0.32 %)"
        assert table.item(0, widget._LATTICE_C_COLUMN).text() == "3.18 (+0.00 %)"

    def test_relaxation_widget_lattice_cells_round_to_five_significant_figures(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()

        widget.set_runtime_states(
            {
                widget._label_at_row(0): RelaxationRunState(
                    status="completed",
                    lattice_a=4.70908,
                    lattice_b=12.34567,
                    host_lattice_lengths=(4.695, 11.0, 3.18),
                )
            }
        )

        table = widget._table
        assert table.item(0, widget._LATTICE_A_COLUMN).text() == "4.7091 (+0.30 %)"
        assert table.item(0, widget._LATTICE_B_COLUMN).text() == "12.346 (+12.23 %)"

    def test_pristine_table_fits_the_default_window_in_its_worst_realistic_row(self, qapp) -> None:
        view = _pristine_page_with_rows(qapp, 40)
        view.set_runtime_states(
            {
                view._label_at_row(row): RelaxationRunState(
                    status="not converged",
                    lattice_a=12.3456,
                    lattice_b=12.3456,
                    lattice_c=23.4567,
                    host_lattice_lengths=(11.0, 11.0, 20.9),
                )
                for row in range(view._table.rowCount())
            }
        )
        QApplication.processEvents()
        table = view._table
        view.resize(view.width() - table.viewport().width() + _DEFAULT_WINDOW_TABLE_WIDTH, 600)
        QApplication.processEvents()

        assert table.item(0, view._LATTICE_C_COLUMN).text() == "23.457 (+12.23 %)"
        assert table.horizontalHeader().length() <= _DEFAULT_WINDOW_TABLE_WIDTH
        assert table.verticalScrollBar().maximum() > 0
        assert table.horizontalScrollBar().maximum() == 0
        view.close()

    def test_pristine_table_preserves_dragged_label_and_supercell_widths_across_resizes(
        self,
        designed_text_scale,
    ) -> None:
        view = PristineRelaxationWidget()
        view._add_row()
        view.resize(1280, 600)
        view.show()
        QApplication.processEvents()
        table = view._table

        table.setColumnWidth(view._LABEL_COLUMN, 190)
        table.setColumnWidth(view._SUPERCELL_COLUMN, 240)
        QApplication.processEvents()
        assert table.columnWidth(view._LABEL_COLUMN) == 190
        assert table.columnWidth(view._SUPERCELL_COLUMN) == 240
        assert abs(table.horizontalHeader().length() - table.viewport().width()) <= 1

        view.resize(1400, 600)
        QApplication.processEvents()
        assert table.columnWidth(view._LABEL_COLUMN) == 190
        assert table.columnWidth(view._SUPERCELL_COLUMN) == 240
        assert abs(table.horizontalHeader().length() - table.viewport().width()) <= 1

        view.resize(700, 600)
        QApplication.processEvents()
        assert table.columnWidth(view._LABEL_COLUMN) == 190
        assert table.columnWidth(view._SUPERCELL_COLUMN) == 240
        assert table.horizontalScrollBar().maximum() > 0
        view.close()

    def test_supercell_combo_shows_a_long_name_in_full_at_the_default_width(self, qapp) -> None:
        view = _pristine_page_with_rows(qapp, 1)
        view.set_supercell_options(
            [{"label": "YBa2Cu3O7 2x2x1", "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]]}]
        )
        view.set_row_supercell(view._row_id_at(0), ((2, 0, 0), (0, 2, 0), (0, 0, 1)))
        QApplication.processEvents()
        combo = view._table.cellWidget(0, view._SUPERCELL_COLUMN)

        assert combo.currentText() == "YBa2Cu3O7 2x2x1"
        assert pump_until(lambda: combo.displayed_text() == "YBa2Cu3O7 2x2x1")
        assert view._table.horizontalScrollBar().maximum() == 0
        assert combo.toolTip().splitlines()[0] == "YBa2Cu3O7 2x2x1"
        view.close()

    def test_relaxation_widget_lattice_cells_show_the_value_alone_without_a_reference(
        self, qapp
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        label = widget._label_at_row(0)

        widget.set_runtime_states(
            {label: RelaxationRunState(status="completed", lattice_a=4.7091, lattice_b=None)}
        )

        table = widget._table
        assert table.item(0, widget._LATTICE_A_COLUMN).text() == "4.7091"
        assert table.item(0, widget._LATTICE_B_COLUMN).text() == ""

    def test_relaxation_widget_says_what_the_stage_is_for(self, qapp) -> None:
        widget = PristineRelaxationWidget()

        assert any(
            label.text()
            == (
                "Relax the host without a muon, to check the settings against experiment "
                "and give the later stages a reference structure."
            )
            for label in widget.findChildren(QLabel)
        )

    def test_relaxation_widget_empty_state_stands_in_for_an_empty_table(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        widget.show()
        hint = widget._empty_rows_label

        assert hint.text() == "Add a job to relax the host unit cell or a saved supercell."
        assert hint.objectName() == "overviewPlaceholder"
        assert hint.isVisible()
        assert not widget._table.isVisible()

        widget._add_row()
        assert not hint.isVisible()
        assert widget._table.isVisible()

        widget._table.selectRow(0)
        widget._remove_rows_by_id(widget._selected_row_ids())
        assert hint.isVisible()
        assert not widget._table.isVisible()
        widget.close()

    def test_relaxation_widget_restored_rows_replace_the_empty_state(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        widget.show()

        widget.set_form_state({"rows": [{"label": "restored", "fix_all_cell": True}]})
        assert widget._table.isVisible()
        assert not widget._empty_rows_label.isVisible()

        widget.set_form_state({"rows": []})
        assert not widget._table.isVisible()
        assert widget._empty_rows_label.isVisible()
        widget.close()

    def test_relaxation_widget_comparison_button_sits_with_the_table_controls(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        button = widget._generate_comparison_button

        groups = {group.title(): group for group in widget.findChildren(QGroupBox)}
        assert groups["Relaxation jobs"].isAncestorOf(button)
        assert not groups["Run jobs"].isAncestorOf(button)

        requests: list[bool] = []
        widget.generate_comparison_requested.connect(lambda: requests.append(True))
        button.click()
        assert requests == [True]

    def test_relaxation_widget_supercell_tooltip_names_the_rescaled_grid(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        host_lattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
        widget.set_host_lattice(host_lattice)
        widget.set_project_defaults(
            cutoff_energy=None, kpoint_grid=(4, 4, 4), kpoint_reference_lattice=host_lattice
        )
        widget._add_row()
        row_id = widget._row_id_at(0)
        combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)

        assert combo.toolTip() == "Unit cell"

        widget.set_row_supercell(row_id, ((2, 0, 0), (0, 1, 0), (0, 0, 1)))
        assert combo.toolTip() == (
            f"{combo.currentText()}\nK-point grid adjusted from 4×4×4 to 2×4×4 for equivalent density."
        )

        # A row that pins its own k-points does not take the rescaled grid.
        widget._row_parameter_values[row_id] = {"kpoint_mp_grid": (3, 3, 3)}
        widget._refresh_all_rows()
        assert combo.toolTip() == combo.currentText()

    def test_relaxation_widget_omits_separate_kpoint_column(self, qapp) -> None:
        widget = PristineRelaxationWidget()

        headers = [
            widget._table.horizontalHeaderItem(index).text()
            for index in range(widget._table.columnCount())
        ]

        assert "K-Point Grid" not in headers

    def test_relaxation_widget_defaults_fix_cell_to_relax(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()

        check = widget._table.cellWidget(0, widget._FIX_CELL_COLUMN)
        assert isinstance(check, QCheckBox)
        assert check.text() == ""
        assert not check.isChecked()

    def test_a_removal_that_does_not_go_ahead_leaves_the_table_as_it_was(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        widget._add_row()
        widget._table.cellWidget(1, widget._FIX_CELL_COLUMN).setChecked(True)
        # Draft text the saved form would normalise: a cleared prefix, a padded label.
        widget._name_prefix.setText("")
        widget._table.item(1, widget._LABEL_COLUMN).setText(" relax_2 ")
        before = widget.collect_state()
        shown_while_asked: list[int] = []

        def decline(_labels) -> None:
            # Cancel at a question: the remover drops no row.
            shown_while_asked.append(widget._table.rowCount())

        widget.set_row_remover(StubRowRemover(decline))
        emitted: list[dict] = []
        widget.form_state_changed.connect(emitted.append)
        open_and_take_focus(widget)
        widget._table.selectRow(0)
        widget._table.setFocus()

        QTest.keyClick(widget._table, Qt.Key.Key_Delete)

        # The rows stay listed while the question is open, and afterwards.
        assert shown_while_asked == [2]
        assert widget.collect_state() == before
        assert widget._name_prefix.text() == ""
        assert widget._table.item(1, widget._LABEL_COLUMN).text() == " relax_2 "
        assert emitted == []
        assert widget._selected_keys() == [before["rows"][0]["label"]]

    def test_a_row_remover_drops_only_the_rows_it_removes(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        for _ in range(3):
            widget._add_row()
        widget._table.item(2, widget._LABEL_COLUMN).setText("")
        labels = [widget._label_at_row(row) for row in range(2)]
        asked: list[list[str]] = []

        def remove_first_only(keys) -> None:
            # The second row's files could not be updated: it stays.
            asked.append(list(keys))
            widget.remove_rows_for_keys(keys[:1])

        remover = StubRowRemover(remove_first_only)
        widget.set_row_remover(remover)
        announced: list[object] = []
        widget.remove_requested.connect(announced.append)
        emitted: list[dict] = []
        widget.form_state_changed.connect(emitted.append)
        open_and_take_focus(widget)
        widget._table.selectAll()
        widget._table.setFocus()

        QTest.keyClick(widget._table, Qt.Key.Key_Delete)

        assert asked == [labels]
        # The unlabelled row is counted among the rows being removed.
        assert remover.alongside == [1]
        assert announced == []
        # The unlabelled row, with no job behind it, went with the first.
        assert [widget._label_at_row(row) for row in range(widget._table.rowCount())] == labels[1:]
        assert [row["label"] for row in emitted[-1]["rows"]] == labels[1:]
        assert QApplication.focusWidget() is widget._table
        assert widget._table.currentRow() == 0

    def test_a_label_another_row_has_is_refused_when_typed(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        widget._add_row()
        labels = [widget._label_at_row(row) for row in range(2)]
        emitted: list[dict] = []
        widget.form_state_changed.connect(emitted.append)
        warnings = record_warnings(monkeypatch)

        widget._table.item(1, widget._LABEL_COLUMN).setText(f" {labels[0]} ")

        assert warnings == [
            (
                "Duplicate label",
                f"Another row already has the job label '{labels[0]}'. "
                f"The row keeps its label '{labels[1]}'.",
            )
        ]
        assert [widget._label_at_row(row) for row in range(2)] == labels
        assert emitted == []
        # A label no other row has is taken, and a later repeat is checked against it.
        widget._table.item(1, widget._LABEL_COLUMN).setText("relax_b")
        widget._table.item(0, widget._LABEL_COLUMN).setText("relax_b")
        assert [widget._label_at_row(row) for row in range(2)] == [labels[0], "relax_b"]
        assert len(warnings) == 2

    def test_a_repeat_typed_in_the_cell_editor_is_refused(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        widget._add_row()
        warnings = record_warnings(monkeypatch)
        open_and_take_focus(widget)
        item = widget._table.item(1, widget._LABEL_COLUMN)
        widget._table.setCurrentItem(item)
        widget._table.editItem(item)
        editor = QApplication.focusWidget()
        assert editor is not widget._table

        QTest.keyClick(editor, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        QTest.keyClicks(editor, "relax_1")
        QTest.keyClick(editor, Qt.Key.Key_Return)
        QApplication.processEvents()

        assert [title for title, _text in warnings] == ["Duplicate label"]
        assert [row["label"] for row in widget.collect_state()["rows"]] == ["relax_1", "relax_2"]
        assert widget._table.item(1, widget._LABEL_COLUMN).text() == "relax_2"

    @pytest.mark.parametrize("commit", ["enter", "tab", "click-away"])
    @pytest.mark.parametrize("answer", [Qt.Key.Key_Escape, Qt.Key.Key_Return], ids=["escape", "ok"])
    def test_the_table_has_the_focus_on_the_refused_label_after_the_box(
        self, qapp, commit: str, answer: Qt.Key
    ) -> None:
        widget = PristineRelaxationWidget()
        for _ in range(3):
            widget._add_row_button.click()
        open_and_take_focus(widget)
        table = widget._table
        item = table.item(1, widget._LABEL_COLUMN)
        table.setCurrentItem(item)
        table.editItem(item)
        editor = QApplication.focusWidget()
        assert editor is not table
        QTest.keyClick(editor, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        QTest.keyClicks(editor, "relax_1")
        seen = answer_next_message_box(key=answer)

        if commit == "enter":
            QTest.keyClick(editor, Qt.Key.Key_Return)
        elif commit == "tab":
            QTest.keyClick(editor, Qt.Key.Key_Tab)
        else:
            QTest.mouseClick(widget._name_prefix, Qt.MouseButton.LeftButton)
        assert pump_until(lambda: "text" in seen and QApplication.activeModalWidget() is None)
        pump_until(lambda: QApplication.focusWidget() is table, timeout=0.5)

        assert seen["text"].startswith("Another row already has the job label 'relax_1'.")
        assert table.item(1, widget._LABEL_COLUMN).text() == "relax_2"
        assert QApplication.focusWidget() is table
        assert (table.currentRow(), table.currentColumn()) == (1, widget._LABEL_COLUMN)

    def test_a_running_job_the_remover_does_not_count_is_still_named(
        self, qapp, confirmed_destructive_actions
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        widget.set_runtime_states({widget._label_at_row(0): RelaxationRunState(status="running")})
        widget.set_row_remover(StubRowRemover())
        open_and_take_focus(widget)
        widget._table.selectRow(0)
        widget._table.setFocus()

        QTest.keyClick(widget._table, Qt.Key.Key_Delete)

        assert confirmed_destructive_actions[-1]["detail"] == "1 row already has a submitted job."

    def test_add_job_never_repeats_a_label(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row_button.click()
        widget._add_row_button.click()
        # The second row now has the label the next Add Job would count to.
        widget._table.item(1, widget._LABEL_COLUMN).setText("relax_3")
        widget._add_row_button.click()
        widget._add_row_button.click()

        labels = [widget._label_at_row(row) for row in range(widget._table.rowCount())]
        assert labels == ["relax_1", "relax_3", "relax_4", "relax_5"]

    def test_add_job_skips_every_label_an_existing_job_holds(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        widget.set_row_remover(StubRowRemover(bound={"relax_1", "relax_2", "relax_4"}))

        for _ in range(3):
            widget._add_row_button.click()

        labels = [widget._label_at_row(row) for row in range(widget._table.rowCount())]
        assert labels == ["relax_3", "relax_5", "relax_6"]

    def test_a_restored_row_without_a_label_gets_back_the_label_its_job_holds(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        widget.set_row_remover(StubRowRemover(bound={"relax_1"}))

        widget.set_form_state({"rows": [{"label": None}]})

        assert [row["label"] for row in widget.collect_state()["rows"]] == ["relax_1"]

    @pytest.mark.parametrize("both", [False, True], ids=["one", "both"])
    def test_a_saved_form_repeat_goes_only_with_the_row_it_repeats(
        self, qapp, monkeypatch: pytest.MonkeyPatch, confirmed_destructive_actions, both: bool
    ) -> None:
        # A form saved before repeats were refused may hold one; its rows share a job.
        widget = PristineRelaxationWidget()
        widget.set_form_state({"rows": [{"label": "relax_1"}, {"label": "relax_1"}]})
        widget.set_runtime_states({"relax_1": RelaxationRunState(status="running")})
        asked: list[list[str]] = []
        widget.set_row_remover(
            StubRowRemover(lambda keys: asked.append(list(keys)), cancelling=len)
        )
        warnings = record_warnings(monkeypatch)
        open_and_take_focus(widget)
        if both:
            widget._table.selectAll()
        else:
            widget._table.selectRow(1)
        widget._table.setFocus()

        QTest.keyClick(widget._table, Qt.Key.Key_Delete)

        if both:
            assert warnings == []
            assert confirmed_destructive_actions[-1]["detail"] == (
                "1 job is queued or running and will be cancelled."
            )
            # One key per row: the remover removes the job once and counts both rows.
            assert asked == [["relax_1", "relax_1"]]
            return
        assert warnings == [
            (
                "Duplicate label",
                "Another row also has the job label 'relax_1'. "
                "Rename one of them, or remove them together.",
            )
        ]
        assert confirmed_destructive_actions == []
        assert asked == []
        assert widget._table.rowCount() == 2

    def test_a_renamed_row_takes_its_jobs_to_the_new_label(self, qapp, monkeypatch) -> None:
        widget = PristineRelaxationWidget()
        widget.set_form_state({"rows": [{"label": "relax_1"}, {"label": "relax_2"}]})
        widget.set_runtime_states({"relax_2": RelaxationRunState(status="failed")})
        remover = StubRowRemover(bound={"relax_2"})
        widget.set_row_remover(remover)
        warnings = record_warnings(monkeypatch)

        widget._table.item(1, widget._LABEL_COLUMN).setText("renamed")
        # The old label is free again; a row taking it moves nothing.
        widget._table.item(0, widget._LABEL_COLUMN).setText("relax_2")

        assert warnings == []
        # Each rename hands over the row under its old label, with no row keeping it.
        assert [(old, new, row.label, kept) for old, new, row, kept in remover.renamed] == [
            ("relax_2", "renamed", "relax_2", []),
            ("relax_1", "relax_2", "relax_1", []),
        ]
        assert remover.bound == {"renamed"}

    def test_a_row_with_a_job_keeps_a_label(self, qapp, monkeypatch) -> None:
        widget = PristineRelaxationWidget()
        widget.set_form_state({"rows": [{"label": "relax_1"}, {"label": "relax_2"}]})
        remover = StubRowRemover(bound={"relax_1"})
        widget.set_row_remover(remover)
        warnings = record_warnings(monkeypatch)
        open_and_take_focus(widget)

        type_into_cell(widget._table, 0, widget._LABEL_COLUMN, " ")
        # A row with no job may still be left blank.
        type_into_cell(widget._table, 1, widget._LABEL_COLUMN, " ")

        assert warnings == [
            ("Invalid label", "Job labels must not be empty. The row keeps its label 'relax_1'.")
        ]
        assert [row["label"] for row in widget.collect_state()["rows"]] == ["relax_1", ""]
        assert remover.renamed == []

    def test_renaming_one_row_of_a_saved_repeat_hands_over_the_row_that_keeps_the_label(
        self, qapp, monkeypatch
    ) -> None:
        # The rows differ in their cell constraint.
        widget = PristineRelaxationWidget()
        widget.set_form_state(
            {
                "rows": [
                    {"label": "relax_1", "fix_all_cell": False},
                    {"label": "relax_1", "fix_all_cell": True},
                ]
            }
        )
        widget.set_runtime_states({"relax_1": RelaxationRunState(status="failed")})
        remover = StubRowRemover(bound={"relax_1"})
        widget.set_row_remover(remover)
        warnings = record_warnings(monkeypatch)
        open_and_take_focus(widget)

        type_into_cell(widget._table, 1, widget._LABEL_COLUMN, "renamed")

        assert warnings == []
        ((old, new, row, kept),) = remover.renamed
        assert (old, new, row.label, row.fix_all_cell) == ("relax_1", "renamed", "relax_1", True)
        assert [(other.label, other.fix_all_cell) for other in kept] == [("relax_1", False)]

    @pytest.mark.parametrize(
        ("takes_from", "editable"),
        [({False}, [False, True]), (set(), [True, True]), ({False, True}, [False, False])],
        ids=["first-row-takes", "neither-takes", "both-take"],
    )
    def test_a_locked_saved_repeat_can_be_renamed_when_it_takes_no_job(
        self, qapp, monkeypatch, takes_from: set[bool], editable: list[bool]
    ) -> None:
        widget = PristineRelaxationWidget()
        widget.set_form_state(
            {
                "rows": [
                    {"label": "relax_1", "fix_all_cell": False},
                    {"label": "relax_1", "fix_all_cell": True},
                    {"label": "relax_2"},
                ]
            }
        )
        asked: list[tuple[str, bool, list[bool]]] = []

        def takes(key, row, kept) -> bool:
            asked.append((key, row.fix_all_cell, [other.fix_all_cell for other in kept]))
            return row.fix_all_cell in takes_from

        remover = StubRowRemover(bound={"relax_1", "relax_2"}, takes=takes)
        widget.set_row_remover(remover)
        widget.set_runtime_states(
            {
                "relax_1": RelaxationRunState(status="completed"),
                "relax_2": RelaxationRunState(status="completed"),
            }
        )

        flags = [widget._table.item(row, widget._LABEL_COLUMN).flags() for row in range(3)]
        assert [bool(flag & Qt.ItemFlag.ItemIsEditable) for flag in flags] == [*editable, False]
        # Each row of the repeat is asked about, with the other as the row keeping the label.
        assert asked[-2:] == [("relax_1", False, [True]), ("relax_1", True, [False])]
        if editable[1]:
            warnings = record_warnings(monkeypatch)
            open_and_take_focus(widget)
            type_into_cell(widget._table, 1, widget._LABEL_COLUMN, "renamed")
            assert warnings == []
            assert widget._label_at_row(1) == "renamed"
            assert remover.bound == {"relax_1", "relax_2"}

    @pytest.mark.parametrize("remover", [True, False], ids=["remover", "no-remover"])
    def test_the_confirmation_says_a_running_job_is_cancelled_only_when_it_will_be(
        self, qapp, confirmed_destructive_actions, remover: bool
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        label = widget._label_at_row(0)
        widget.set_runtime_states({label: RelaxationRunState(status="running")})
        if remover:
            widget.set_row_remover(StubRowRemover(cancelling=len))
        open_and_take_focus(widget)
        widget._table.selectRow(0)
        widget._table.setFocus()

        QTest.keyClick(widget._table, Qt.Key.Key_Delete)

        detail = confirmed_destructive_actions[-1]["detail"]
        assert ("1 job is queued or running and will be cancelled." in detail) is remover

    def test_the_confirmation_names_ended_work_beside_a_cancel_no_row_shows(
        self, qapp, confirmed_destructive_actions
    ) -> None:
        # The second row shows no job, but the remover cancels one bound to it.
        widget = PristineRelaxationWidget()
        widget._add_row()
        widget._add_row()
        labels = [widget._label_at_row(row) for row in range(2)]
        widget.set_runtime_states({labels[0]: RelaxationRunState(status="completed")})
        widget.set_row_remover(StubRowRemover(cancelling=lambda keys: int(labels[1] in keys)))
        open_and_take_focus(widget)
        widget._table.selectAll()
        widget._table.setFocus()

        QTest.keyClick(widget._table, Qt.Key.Key_Delete)

        assert confirmed_destructive_actions[-1]["detail"] == (
            "1 job is queued or running and will be cancelled. 1 row already has a submitted job."
        )

    @pytest.mark.parametrize(
        ("clicked_row", "informative"),
        [(1, _ALL_CANCELS), (0, f"{_ALL_CANCELS}\n{_ONE_CANCELS}")],
        ids=["other-row", "running-row"],
    )
    def test_the_scope_question_says_which_choice_cancels_a_job(
        self, qapp, clicked_row: int, informative: str
    ) -> None:
        # Two rows selected, the first with a running job: a row's x asks which to remove.
        widget = PristineRelaxationWidget()
        widget.set_form_state({"rows": [{"label": "relax_1"}, {"label": "relax_2"}]})
        running = "relax_1"
        widget.set_runtime_states({running: RelaxationRunState(status="running")})
        removed: list[list[str]] = []
        widget.set_row_remover(
            StubRowRemover(
                lambda keys: removed.append(list(keys)),
                cancelling=lambda keys: int(running in keys),
            )
        )
        open_and_take_focus(widget)
        select_table_rows(widget._table, (0, 1))
        seen = answer_next_message_box()

        click_button(widget._table.cellWidget(clicked_row, widget._REMOVE_COLUMN))
        pump_until(lambda: "informative" in seen)

        assert seen["text"] == "Remove all 2 selected rows?"
        assert seen["informative"] == informative
        # The safe answer is still the default, and Escape removed nothing.
        assert seen["default"] == seen["escape"] == "Cancel"
        assert removed == []
        assert widget._table.rowCount() == 2

    def test_the_scope_question_names_no_cancel_for_a_choice_that_would_be_refused(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A saved form's repeat: removing one of the two rows alone is refused.
        widget = PristineRelaxationWidget()
        widget.set_form_state({"rows": [{"label": "relax_1"}, {"label": "relax_1"}]})
        widget.set_runtime_states({"relax_1": RelaxationRunState(status="running")})
        widget.set_row_remover(StubRowRemover(cancelling=len))
        warnings = record_warnings(monkeypatch)
        open_and_take_focus(widget)
        select_table_rows(widget._table, (0, 1))
        seen = answer_next_message_box()

        click_button(widget._table.cellWidget(1, widget._REMOVE_COLUMN))
        pump_until(lambda: "informative" in seen)

        assert seen["informative"] == (
            "With 'All 2 selected rows', 1 job is queued or running and will be cancelled."
        )
        # Asking warned about nothing; only choosing the refused row would.
        assert warnings == []

    def test_the_scope_question_says_nothing_of_cancelling_when_no_choice_cancels(
        self, qapp, confirmed_destructive_actions
    ) -> None:
        widget = PristineRelaxationWidget()
        widget.set_form_state({"rows": [{"label": "relax_1"}, {"label": "relax_2"}]})
        removed: list[list[str]] = []
        widget.set_row_remover(StubRowRemover(lambda keys: removed.append(list(keys))))
        open_and_take_focus(widget)
        select_table_rows(widget._table, (0, 1))
        seen = answer_next_message_box(click="All 2 selected rows")

        click_button(widget._table.cellWidget(1, widget._REMOVE_COLUMN))
        pump_until(lambda: "informative" in seen)

        assert seen["text"] == "Remove all 2 selected rows?"
        assert seen["informative"] == ""
        # The question was the confirmation: the rows went with no other asked.
        assert confirmed_destructive_actions == []
        assert removed == [["relax_1", "relax_2"]]

    def test_a_removal_that_does_not_go_ahead_keeps_the_scroll_position(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        for _ in range(40):
            widget._add_row()
        # A wide first column makes the table scroll sideways whatever the header text.
        widget._table.setColumnWidth(0, 900)
        widget.resize(500, 400)
        open_and_take_focus(widget)
        vertical = widget._table.verticalScrollBar()
        horizontal = widget._table.horizontalScrollBar()
        assert vertical.maximum() > 10
        assert horizontal.maximum() > 0
        announced: list[list[str]] = []
        # Cancel at a question: the remover drops no row.
        widget.set_row_remover(StubRowRemover(lambda labels: announced.append(list(labels))))
        widget._table.selectRow(12)
        widget._table.setFocus()
        qapp.processEvents()
        # Rows 10 onwards on show, scrolled right; the first row is out of view.
        vertical.setValue(10)
        horizontal.setValue(horizontal.maximum())
        qapp.processEvents()
        positions = (vertical.value(), horizontal.value())
        assert positions[1] > 0

        QTest.keyClick(widget._table, Qt.Key.Key_Delete)
        qapp.processEvents()

        assert announced == [[widget._label_at_row(12)]]
        assert widget._table.rowCount() == 40
        assert (vertical.value(), horizontal.value()) == positions


class TestRelaxationWidgetParametersDefaultsAndBatch:
    def test_relaxation_widget_dialog_locks_write_cell_structure(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        dialog = ParameterDialog(
            specs=widget._specs,
            workflow_stage="pristine_relaxation",
            locked_values={
                "task": "GEOMETRYOPTIMIZATION",
                "fix_all_cell": "Variable (set by row control)",
                "write_cell_structure": "TRUE (required for relaxed-cell outputs)",
            },
        )

        assert "write_cell_structure" in dialog._rows
        assert dialog._rows["write_cell_structure"].locked is True

    def test_relaxation_widget_parameter_subset_matches_convergence_plus_geometry(
        self, qapp
    ) -> None:
        widget = PristineRelaxationWidget()
        dialog = ParameterDialog(specs=widget._specs, workflow_stage="pristine_relaxation")

        names = set(dialog._visible_names())

        assert "cut_off_energy" in names
        assert "kpoint_mp_grid" in names
        assert "spin_polarized" in names
        assert "fix_all_cell" not in names
        assert "md_delta_t" not in names
        assert {"geom_energy_tol", "geom_force_tol", "geom_max_iter", "geom_stress_tol"} <= names

    def test_relaxation_widget_defaults_continuation_to_default(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        dialog = ParameterDialog(specs=widget._specs, workflow_stage="pristine_relaxation")
        dialog.set_values(widget._default_params)

        assert widget._default_params["continuation"] == "DEFAULT"
        assert dialog.collect_values()["continuation"] == "DEFAULT"

        dialog._rows["continuation"].editor.set_value("CUSTOM")
        dialog._reset_parameter("continuation")

        assert dialog.collect_values()["continuation"] == "DEFAULT"

    def test_relaxation_widget_defaults_geometry_max_iterations_to_300(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        dialog = ParameterDialog(specs=widget._specs, workflow_stage="pristine_relaxation")
        dialog.set_values(widget._default_params)

        assert widget._default_params["geom_max_iter"] == 300
        assert dialog.collect_values()["geom_max_iter"] == 300

        dialog._rows["geom_max_iter"].editor.set_value(30)
        dialog._reset_parameter("geom_max_iter")

        assert dialog.collect_values()["geom_max_iter"] == 300

    def test_relaxation_widget_positions_kpoint_below_basis_controls(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        dialog = ParameterDialog(specs=widget._specs, workflow_stage="pristine_relaxation")

        names = dialog._visible_names()

        assert "basis_precision" in names
        assert "cut_off_energy" in names
        assert "elec_energy_tol" in names
        assert "kpoint_mp_grid" in names
        assert (
            names.index("basis_precision")
            < names.index("cut_off_energy")
            < names.index("elec_energy_tol")
            < names.index("kpoint_mp_grid")
        )

    def test_relaxation_widget_uses_project_default_kpoint_in_configure_values(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        widget.set_host_lattice([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]])
        widget.set_project_defaults(
            cutoff_energy=600.0,
            kpoint_grid=(4, 4, 4),
            kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        )
        widget._add_row()

        row_id = widget._row_id_at(0)
        assert row_id is not None

        params = widget._common_params_for_rows((row_id,))

        assert params["kpoint_mp_grid"] == (4, 4, 4)

    def test_relaxation_widget_pre_fills_spacing_equivalent_of_project_default_grid(
        self, qapp
    ) -> None:
        # When the project has adopted a (4,4,4) grid on a cubic cell, the
        # configure-parameters dialog should pre-fill the kpoint_mp_spacing field
        # with the equivalent value (1/(a*(n-1)) for cubic) so the user can
        # toggle to Use spacing and see a sensible starting value, mirroring how
        # the basis_precision / cut_off_energy radio pair works.
        a = 4.026
        widget = PristineRelaxationWidget()
        widget.set_host_lattice([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]])
        widget.set_project_defaults(
            cutoff_energy=600.0,
            kpoint_grid=(4, 4, 4),
            kpoint_reference_lattice=[[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
        )
        widget._add_row()
        row_id = widget._row_id_at(0)
        assert row_id is not None

        # Dialog seeding pre-fills both fields so the radio toggle has a
        # sensible value to show when the user switches modes.
        seed = widget._common_params_for_rows((row_id,))
        assert seed["kpoint_mp_grid"] == (4, 4, 4)
        spacing = seed.get("kpoint_mp_spacing")
        assert spacing is not None
        expected_value = 1.0 / (a * 3.0)  # cubic spacing for (4,4,4)
        assert spacing.value == pytest.approx(expected_value)
        assert spacing.unit == "1/ang"

        # The row's effective values (used at validation/persistence time)
        # carry only ONE of the pair so the CASTEP mutual-exclusion check
        # doesn't fire when the row has not been explicitly configured yet.
        effective = widget._effective_params_for_row(row_id)
        assert effective["kpoint_mp_grid"] == (4, 4, 4)
        assert "kpoint_mp_spacing" not in effective

    def test_relaxation_widget_does_not_pre_fill_spacing_when_no_project_grid(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        widget.set_host_lattice([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]])
        widget.set_project_defaults(
            cutoff_energy=None,
            kpoint_grid=None,
            kpoint_reference_lattice=None,
        )
        widget._add_row()
        row_id = widget._row_id_at(0)
        assert row_id is not None

        seed = widget._common_params_for_rows((row_id,))
        assert "kpoint_mp_spacing" not in seed
        effective = widget._effective_params_for_row(row_id)
        assert "kpoint_mp_spacing" not in effective

    def test_relaxation_widget_does_not_pre_fill_spacing_for_gamma_only(self, qapp) -> None:
        # Gamma-only (1,1,1) has no meaningful equivalent spacing, so the
        # spacing field stays unpopulated and the user can fill it themselves
        # if they want to toggle modes.
        widget = PristineRelaxationWidget()
        widget.set_host_lattice([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]])
        widget.set_project_defaults(
            cutoff_energy=None,
            kpoint_grid=(1, 1, 1),
            kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        )
        widget._add_row()
        row_id = widget._row_id_at(0)
        assert row_id is not None

        seed = widget._common_params_for_rows((row_id,))
        assert "kpoint_mp_spacing" not in seed
        effective = widget._effective_params_for_row(row_id)
        assert "kpoint_mp_spacing" not in effective

    def test_relaxation_widget_set_project_defaults_keeps_cutoff_over_basis_precision(
        self, qapp, monkeypatch
    ) -> None:
        # Without a project default cutoff the Configure dialog offers BASIS_PRECISION FINE.
        # Setting a project cutoff replaces it with cut_off_energy, and clearing the
        # cutoff brings BASIS_PRECISION FINE back for unconfigured rows.
        widget = PristineRelaxationWidget()
        click_button(widget._add_row_button)

        def _dialog_values() -> dict[str, object]:
            seen: list[dict[str, object]] = []
            answer_parameter_dialogs(
                monkeypatch,
                on_open=lambda dialog: seen.append(dialog.collect_values()),
                accept=False,
            )
            click_button(widget._table.cellWidget(0, widget._CONFIGURE_COLUMN))
            assert len(seen) == 1
            return seen[0]

        initial = _dialog_values()
        assert initial["basis_precision"] == "FINE"
        assert "cut_off_energy" not in initial

        widget.set_project_defaults(
            cutoff_energy=800.0,
            kpoint_grid=None,
            kpoint_reference_lattice=None,
        )
        with_cutoff = _dialog_values()
        assert with_cutoff["cut_off_energy"] == ValueWithUnit(800.0, "eV")
        assert "basis_precision" not in with_cutoff

        widget.set_project_defaults(
            cutoff_energy=None,
            kpoint_grid=None,
            kpoint_reference_lattice=None,
        )
        cleared = _dialog_values()
        assert cleared["basis_precision"] == "FINE"
        assert "cut_off_energy" not in cleared

    def test_relaxation_widget_unconfigured_row_builds_valid_config_after_cutoff_set(
        self, qapp
    ) -> None:
        # End-to-end safety net for a reported user flow: setting
        # a project cutoff energy and then running an unconfigured row must not
        # raise a "basis_precision conflicts with cut_off_energy" validation
        # error.
        widget = PristineRelaxationWidget()
        widget.set_project_defaults(
            cutoff_energy=800.0,
            kpoint_grid=None,
            kpoint_reference_lattice=None,
        )
        widget._add_row()

        config = widget._build_config_or_warn()

        assert config is not None
        assert config.rows[0].label == widget._label_at_row(0)

    def test_relaxation_widget_inspect_dialog_shows_spacing_when_spacing_is_active(
        self, qapp
    ) -> None:
        # Regression: when a row was configured with kpoint_mp_spacing, the
        # inspect/configure dialog must show spacing as the active exclusive
        # choice.  Before the fix the pre-fill of the inactive grid half caused
        # _default_selection_for_group to prefer kpoint_mp_grid (it was in
        # _PREFERRED_EXCLUSIVE_NAMES), making the dialog misleadingly show grid
        # as the active selection even though the files used spacing.
        a = 4.026
        widget = PristineRelaxationWidget()
        widget.set_host_lattice([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]])
        widget.set_project_defaults(
            cutoff_energy=600.0,
            kpoint_grid=(4, 4, 4),
            kpoint_reference_lattice=[[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
        )
        widget._add_row()
        row_id = widget._row_id_at(0)
        assert row_id is not None

        # Simulate the user having configured the row with spacing.
        widget._row_parameter_values[row_id] = {
            "kpoint_mp_spacing": ValueWithUnit(0.07, "1/ang"),
        }

        # Reproduce what the inspect/configure dialog open path does.
        common = widget._common_params_for_rows((row_id,))
        # The pre-fill adds kpoint_mp_grid as well; both are present.
        assert "kpoint_mp_spacing" in common
        assert "kpoint_mp_grid" in common

        kpoint_hint = kpoint_exclusive_hint(widget._effective_params_for_row(r) for r in (row_id,))

        dialog = ParameterDialog(
            specs=widget._specs,
            workflow_stage="pristine_relaxation",
            locked_values={"task": "GEOMETRYOPTIMIZATION"},
        )
        dialog.set_values(common, preferred_exclusive=kpoint_hint)

        # The dialog must select spacing, not grid.
        spacing_row = dialog._rows.get("kpoint_mp_spacing")
        grid_row = dialog._rows.get("kpoint_mp_grid")
        assert spacing_row is not None and spacing_row.radio is not None
        assert grid_row is not None and grid_row.radio is not None
        assert spacing_row.radio.isChecked(), "spacing radio should be active"
        assert not grid_row.radio.isChecked(), "grid radio should not be active"

        # collect_values must return spacing but not grid.
        values = dialog.collect_values()
        assert "kpoint_mp_spacing" in values
        assert "kpoint_mp_grid" not in values

    def test_relaxation_widget_effective_params_never_emit_both_kpoint_keywords(self, qapp) -> None:
        # Regression: _effective_params_for_row is fed through validate_gui_values
        # at submit time, and the CASTEP validator flags kpoint_mp_grid and
        # kpoint_mp_spacing as mutually exclusive. Even with the project's
        # spacing-equivalent pre-fill enabled for dialog UX, the row's effective
        # values must never carry both simultaneously.
        a = 4.026
        widget = PristineRelaxationWidget()
        widget.set_host_lattice([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]])
        widget.set_project_defaults(
            cutoff_energy=600.0,
            kpoint_grid=(4, 4, 4),
            kpoint_reference_lattice=[[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
        )
        widget._add_row()
        row_id = widget._row_id_at(0)

        effective = widget._effective_params_for_row(row_id)
        assert not ("kpoint_mp_grid" in effective and "kpoint_mp_spacing" in effective)

        # When the user has explicitly chosen spacing via the dialog, only
        # spacing remains in effective_values — never grid alongside it.
        widget._row_parameter_values[row_id] = {
            "kpoint_mp_spacing": ValueWithUnit(0.07, "1/ang"),
        }
        effective = widget._effective_params_for_row(row_id)
        assert "kpoint_mp_spacing" in effective
        assert "kpoint_mp_grid" not in effective

    def test_relaxation_widget_uses_exact_project_kpoint_for_unit_cell_when_reference_lattice_differs(
        self,
        qapp,
    ) -> None:
        widget = PristineRelaxationWidget()
        widget.set_host_lattice([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]])
        widget.set_project_defaults(
            cutoff_energy=600.0,
            kpoint_grid=(3, 3, 3),
            kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]],
        )
        widget._add_row()

        row_id = widget._row_id_at(0)
        assert row_id is not None

        params = widget._common_params_for_rows((row_id,))

        assert params["kpoint_mp_grid"] == (3, 3, 3)

    def test_relaxation_widget_uses_exact_project_kpoint_for_anisotropic_unit_cell_without_reference(
        self,
        qapp,
    ) -> None:
        widget = PristineRelaxationWidget()
        widget.set_host_lattice([[3.0, 0.0, 0.0], [0.0, 3.2, 0.0], [0.0, 0.0, 5.0]])
        widget.set_project_defaults(
            cutoff_energy=600.0,
            kpoint_grid=(3, 3, 3),
            kpoint_reference_lattice=None,
        )
        widget._add_row()

        row_id = widget._row_id_at(0)
        assert row_id is not None

        params = widget._common_params_for_rows((row_id,))

        assert params["kpoint_mp_grid"] == (3, 3, 3)

    def test_relaxation_widget_applies_project_defaults_to_existing_rows(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        row_id = widget._row_id_at(0)
        assert row_id is not None

        widget.set_host_lattice([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]])
        widget.set_project_defaults(
            cutoff_energy=650.0,
            kpoint_grid=(5, 5, 5),
            kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        )

        config = widget._build_config_or_warn()

        assert config is not None
        assert config.rows[0].parameter_values == {}
        effective = widget._effective_params_for_row(row_id)
        assert effective["cut_off_energy"] == ValueWithUnit(650.0, "eV")
        assert effective["kpoint_mp_grid"] == (5, 5, 5)

    def test_relaxation_widget_updates_effective_defaults_when_project_defaults_change(
        self, qapp
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        row_id = widget._row_id_at(0)
        assert row_id is not None
        widget.set_host_lattice([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]])

        widget.set_project_defaults(
            cutoff_energy=500.0,
            kpoint_grid=(4, 4, 4),
            kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        )
        first = widget._effective_params_for_row(row_id)
        assert first["cut_off_energy"] == ValueWithUnit(500.0, "eV")
        assert first["kpoint_mp_grid"] == (4, 4, 4)

        widget.set_project_defaults(
            cutoff_energy=700.0,
            kpoint_grid=(6, 6, 6),
            kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        )
        second = widget._effective_params_for_row(row_id)
        assert second["cut_off_energy"] == ValueWithUnit(700.0, "eV")
        assert second["kpoint_mp_grid"] == (6, 6, 6)

    def test_relaxation_widget_keeps_explicit_cutoff_override_when_project_defaults_change(
        self,
        qapp,
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        widget.set_host_lattice([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]])

        row_id = widget._row_id_at(0)
        assert row_id is not None
        widget._row_parameter_values[row_id] = {"cut_off_energy": ValueWithUnit(350.0, "eV")}

        widget.set_project_defaults(
            cutoff_energy=800.0,
            kpoint_grid=(4, 4, 4),
            kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        )

        config = widget._build_config_or_warn()
        assert config is not None
        values = config.rows[0].parameter_values
        assert values["cut_off_energy"] == ValueWithUnit(350.0, "eV")

        effective = widget._effective_params_for_row(row_id)
        assert effective["cut_off_energy"] == ValueWithUnit(350.0, "eV")
        assert effective["kpoint_mp_grid"] == (4, 4, 4)

    @pytest.mark.parametrize(
        ("stored", "shown_after_reset"),
        [
            ({"cut_off_energy": ValueWithUnit(350.0, "eV")}, ("cut_off_energy", 800.0)),
            ({"kpoint_mp_grid": (3, 3, 3)}, ("kpoint_mp_grid", (4, 4, 4))),
            ({"kpoint_mp_spacing": ValueWithUnit(0.05, "1/ang")}, ("kpoint_mp_grid", (4, 4, 4))),
        ],
        ids=["cutoff", "grid", "spacing"],
    )
    @pytest.mark.parametrize("project_defaults", [False, True], ids=["no_defaults", "defaults"])
    def test_relaxation_reset_puts_back_the_row_default_and_stores_nothing(
        self, qapp, monkeypatch, stored, shown_after_reset, project_defaults: bool
    ) -> None:
        lattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
        widget = PristineRelaxationWidget()
        widget._add_row()
        widget.set_host_lattice(lattice)
        if project_defaults:
            widget.set_project_defaults(
                cutoff_energy=800.0, kpoint_grid=(4, 4, 4), kpoint_reference_lattice=lattice
            )
        row_id = widget._row_id_at(0)
        assert row_id is not None
        widget._row_parameter_values[row_id] = dict(stored)
        expected = widget._draft_params_for_row(row_id, {})
        name = next(iter(stored))
        shown: dict[str, object] = {}

        def _reset(dialog: ParameterDialog) -> int:
            group = dialog._group_key_for_name(name) or (name,)
            (button,) = [
                dialog._reset_buttons[member] for member in group if member in dialog._reset_buttons
            ]
            assert not button.isHidden()
            button.click()
            assert button.isHidden()
            shown.update(dialog.collect_values())
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(ParameterDialog, "exec", _reset)
        widget._open_parameter_dialog((row_id,))

        # The project's value where there is one, else the keyword's; nothing of the row's own.
        key, value = shown_after_reset
        if project_defaults:
            assert shown[key] in (value, ValueWithUnit(value, "eV"))
            assert shown[key] == expected[key]
        assert widget._row_parameter_values.get(row_id, {}) == {}

    @pytest.mark.parametrize("shared", [None, (5, 5, 5)], ids=["mixed", "shared_override"])
    def test_reset_over_rows_whose_grid_defaults_differ_shows_the_mixed_value_again(
        self, qapp, monkeypatch, shared
    ) -> None:
        lattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
        widget = PristineRelaxationWidget()
        widget.set_host_lattice(lattice)
        widget.set_project_defaults(
            cutoff_energy=500.0, kpoint_grid=(4, 4, 4), kpoint_reference_lattice=lattice
        )
        widget.set_supercell_options(
            [{"label": "2x2x1", "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]]}]
        )
        widget._add_row()
        widget._add_row()
        combo = widget._table.cellWidget(1, widget._SUPERCELL_COLUMN)
        combo.setCurrentIndex(combo.findText("2x2x1"))
        row_ids = (widget._row_id_at(0), widget._row_id_at(1))
        seen: dict[str, object] = {}
        if shared is not None:
            # Both rows set one grid of their own over their different defaults.
            for row in row_ids:
                widget._row_parameter_values[row] = {"kpoint_mp_grid": shared}

        def _edit_then_reset(dialog: ParameterDialog) -> int:
            grid = dialog._rows["kpoint_mp_grid"]
            seen["opened"] = grid.editor.value()
            seen["untouched"] = dialog._default_editor_value(grid.spec)
            grid.radio.click()
            grid.editor.set_value((6, 6, 6))
            dialog._reset_buttons["kpoint_mp_grid"].click()
            # No row gets the abandoned 6 x 6 x 6: the editor shows the mixed value again.
            seen["reset"] = grid.editor.value()
            seen["marked"] = not dialog._mixed_markers["kpoint_mp_grid"].isHidden()
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(ParameterDialog, "exec", _edit_then_reset)
        widget._open_parameter_dialog(row_ids)

        # What an untouched mixed grid shows, as when the rows already differed at opening.
        assert seen["reset"] == seen["untouched"] not in ((6, 6, 6), shared)
        if shared is None:
            assert seen["reset"] == seen["opened"]
        assert seen["marked"]
        # Each row is back on its own grid and stores none of its own.
        assert [widget._effective_params_for_row(row)["kpoint_mp_grid"] for row in row_ids] == [
            widget._draft_params_for_row(row, {})["kpoint_mp_grid"] for row in row_ids
        ]
        assert all(
            "kpoint_mp_grid" not in widget._row_parameter_values.get(row, {}) for row in row_ids
        )

    # ---------------------------------------------------------------------------
    # Multi-row snapshot tests (Windows selection-collapse simulation)
    # ---------------------------------------------------------------------------

    def test_relaxation_supercell_uses_snapshot_when_selection_collapsed(self, qapp, monkeypatch):
        """Windows: selection collapses to one row before the slot fires.
        The handler must apply to the snapshot rows, not the live selection."""
        widget = PristineRelaxationWidget()
        widget.set_supercell_options(
            [{"label": "2x2x1", "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]]}]
        )
        widget._add_row()
        widget._add_row()
        widget._add_row()
        first_id = widget._row_id_at(0)
        second_id = widget._row_id_at(1)
        third_id = widget._row_id_at(2)

        monkeypatch.setattr(
            selection_snapshot_module,
            "ask_selection_scope",
            lambda *a, **kw: SelectionScope.ALL_SELECTED,
        )

        select_table_rows(widget._table, [0, 1, 2])
        combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
        assert isinstance(combo, QComboBox)
        # Simulate the press snapshot (before Windows collapses the selection)
        combo.selection_snapshot_rows = (0, 1, 2)
        # Simulate Windows collapsing the selection to just row 0 BEFORE slot fires
        select_table_rows(widget._table, [0])

        combo.setCurrentIndex(combo.findText("2x2x1"))

        expected = ((2, 0, 0), (0, 2, 0), (0, 0, 1))
        assert widget.row_supercell_matrix(first_id) == expected
        assert widget.row_supercell_matrix(second_id) == expected
        assert widget.row_supercell_matrix(third_id) == expected

    def test_relaxation_supercell_single_row_no_prompt(self, qapp, monkeypatch):
        widget = PristineRelaxationWidget()
        widget.set_supercell_options(
            [{"label": "2x2x1", "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]]}]
        )
        widget._add_row()
        widget._add_row()
        first_id = widget._row_id_at(0)
        second_id = widget._row_id_at(1)

        prompts: list = []
        monkeypatch.setattr(
            selection_snapshot_module, "ask_selection_scope", lambda *a, **kw: prompts.append(1)
        )

        select_table_rows(widget._table, [0])
        combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
        assert isinstance(combo, QComboBox)
        combo.selection_snapshot_rows = (0,)
        combo.setCurrentIndex(combo.findText("2x2x1"))

        assert prompts == []
        assert widget.row_supercell_matrix(first_id) == ((2, 0, 0), (0, 2, 0), (0, 0, 1))
        assert widget.row_supercell_matrix(second_id) is None

    def test_relaxation_supercell_click_unselected_row_no_prompt(self, qapp, monkeypatch):
        """Clicking a button in a row that is NOT in the selection → single-row only."""
        widget = PristineRelaxationWidget()
        widget.set_supercell_options(
            [{"label": "2x2x1", "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]]}]
        )
        widget._add_row()
        widget._add_row()
        widget._add_row()
        first_id = widget._row_id_at(0)
        second_id = widget._row_id_at(1)
        third_id = widget._row_id_at(2)

        prompts: list = []
        monkeypatch.setattr(
            selection_snapshot_module, "ask_selection_scope", lambda *a, **kw: prompts.append(1)
        )

        select_table_rows(widget._table, [0, 1])  # rows 0, 1 selected
        combo = widget._table.cellWidget(2, widget._SUPERCELL_COLUMN)  # click row 2 (unselected)
        assert isinstance(combo, QComboBox)
        combo.selection_snapshot_rows = (0, 1)  # snapshot captured rows 0,1
        combo.setCurrentIndex(combo.findText("2x2x1"))

        assert prompts == []
        assert widget.row_supercell_matrix(third_id) == ((2, 0, 0), (0, 2, 0), (0, 0, 1))
        assert widget.row_supercell_matrix(first_id) is None
        assert widget.row_supercell_matrix(second_id) is None

    def test_relaxation_remove_button_applies_to_snapshot_rows(self, qapp, monkeypatch):
        removed: list = []
        monkeypatch.setattr(
            PristineRelaxationWidget,
            "_remove_rows_by_id",
            lambda self, row_ids: removed.extend(row_ids),
        )
        monkeypatch.setattr(
            selection_snapshot_module,
            "ask_selection_scope",
            lambda *a, **kw: SelectionScope.ALL_SELECTED,
        )

        widget = PristineRelaxationWidget()
        widget._add_row()
        widget._add_row()
        first_id = widget._row_id_at(0)
        second_id = widget._row_id_at(1)

        btn = widget._table.cellWidget(0, widget._REMOVE_COLUMN)
        assert isinstance(btn, SelectionSnapshotToolButton)
        btn.selection_snapshot_rows = (0, 1)

        btn.clicked.emit()

        assert set(removed) == {first_id, second_id}

    def test_relaxation_batch_configure_button_tracks_selection(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        widget._add_row()

        assert widget._batch_configure_button.text() == "Configure selected parameters…"
        # Nothing selected on construction → disabled.
        widget._refresh_batch_button_state()
        assert widget._batch_configure_button.isEnabled() is False

        select_table_rows(widget._table, (0, 1))
        widget._refresh_batch_button_state()
        assert widget._batch_configure_button.isEnabled() is True

        widget._table.clearSelection()
        widget._refresh_batch_button_state()
        assert widget._batch_configure_button.isEnabled() is False

    def test_relaxation_batch_configure_applies_to_all_selected_rows(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        widget._add_row()
        widget._add_row()
        first_id = widget._row_id_at(0)
        third_id = widget._row_id_at(2)
        unselected_id = widget._row_id_at(1)
        assert first_id is not None and third_id is not None and unselected_id is not None

        monkeypatch.setattr(
            ParameterDialog,
            "exec",
            lambda _self: QDialog.DialogCode.Accepted,
        )
        monkeypatch.setattr(
            ParameterDialog,
            "collect_values",
            lambda _self: {"task": "GEOMETRYOPTIMIZATION", "max_scf_cycles": 77},
        )
        monkeypatch.setattr(
            ParameterDialog,
            "advanced_names",
            lambda _self: ("basis_precision",),
        )

        select_table_rows(widget._table, (0, 2))
        widget._configure_selected_rows()

        assert widget._row_parameter_values[first_id]["max_scf_cycles"] == 77
        assert widget._row_parameter_values[third_id]["max_scf_cycles"] == 77
        # Row 1 was not selected, so it must remain untouched.
        assert widget._row_parameter_values.get(unselected_id, {}) == {}

    def test_relaxation_batch_configure_empty_selection_shows_info(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()

        infos: list[str] = []
        monkeypatch.setattr(
            QMessageBox,
            "information",
            lambda _parent, title, _message: infos.append(title),
        )
        opened: list[int] = []
        monkeypatch.setattr(
            PristineRelaxationWidget,
            "_open_parameter_dialog",
            lambda _self, _ids: opened.append(1),
        )

        widget._table.clearSelection()
        widget._configure_selected_rows()

        assert infos == ["No rows selected"]
        assert opened == []

    def test_relaxation_widget_continue_action_defaults_disabled_when_unwired(
        self, qapp, monkeypatch
    ) -> None:
        # An unwired widget (e.g. a stray fixture in another test) never offers an
        # action it cannot fulfil, whatever the row's displayed status is.
        widget = PristineRelaxationWidget()
        widget._add_row()
        label = widget._label_at_row(0)
        widget.set_runtime_states({label: RelaxationRunState(status="completed")})

        install_fake_menu(monkeypatch)
        menu = open_row_menu(widget._table, row=0)

        assert menu is not None
        action = menu.action("Continue relaxation…")
        assert action is not None
        assert action.enabled is False

    def test_relaxation_widget_continue_action_uses_injected_predicate(
        self, qapp, monkeypatch
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        label = widget._label_at_row(0)
        widget.set_runtime_states({label: RelaxationRunState(status="completed")})

        seen_keys: list[object] = []

        def predicate(key: object) -> bool:
            seen_keys.append(key)
            return key == label

        widget.set_continuable_predicate(predicate)

        install_fake_menu(monkeypatch)
        menu = open_row_menu(widget._table, row=0)

        assert menu is not None
        action = menu.action("Continue relaxation…")
        assert action is not None
        assert action.enabled is True
        assert seen_keys == [label]

    def test_relaxation_widget_continue_action_disabled_when_multiple_rows_selected(
        self, qapp, monkeypatch
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        widget._add_row()
        widget.set_continuable_predicate(lambda _key: True)
        for row in range(2):
            label = widget._label_at_row(row)
            widget.set_runtime_states({label: RelaxationRunState(status="completed")})

        install_fake_menu(monkeypatch)
        widget._table.selectAll()
        menu = open_row_menu(widget._table, row=0)

        assert menu is not None
        action = menu.action("Continue relaxation…")
        assert action is not None
        assert action.enabled is False

    def test_relaxation_widget_continue_action_emits_row_label(self, qapp, monkeypatch) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        label = widget._label_at_row(0)
        widget.set_continuable_predicate(lambda _key: True)

        payloads: list[object] = []
        widget.continue_relaxation_requested.connect(payloads.append)
        install_fake_menu(monkeypatch)

        menu = open_row_menu(widget._table, row=0)
        action = menu.action("Continue relaxation…")
        assert action is not None
        action.triggered.emit()

        assert payloads == [label]

    def test_relaxation_widget_continue_dialog_seed_mirrors_row_parameter_dialog(
        self, qapp
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        label = widget._label_at_row(0)
        row_id = widget._row_id_at(0)
        widget._row_parameter_values[row_id] = {"geom_max_iter": 250}
        widget._row_added_advanced[row_id] = {"geom_max_iter"}

        seed = widget.continue_relaxation_dialog_seed(label)

        assert seed is not None
        assert seed["workflow_stage"] == "pristine_relaxation"
        assert seed["specs"] == widget._specs
        assert seed["parameter_values"]["geom_max_iter"] == 250
        assert seed["added_advanced"] == ("geom_max_iter",)
        assert seed["locked_values"]["task"] == "GEOMETRYOPTIMIZATION"
        assert seed["species_options"] == widget._parameter_species_options

        assert widget.continue_relaxation_dialog_seed("does-not-exist") is None

    def test_relaxation_widget_previews_what_a_row_would_store_without_storing_it(
        self, qapp
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        label = widget._label_at_row(0)
        row_id = widget._row_id_at(0)
        widget._row_parameter_values[row_id] = {"geom_max_iter": 250}
        implicit_functional = widget._default_params["xc_functional"]

        stored = widget.row_values_to_store(
            label, {"geom_max_iter": 400, "xc_functional": implicit_functional}
        )

        # The implicit default is stripped, as an applied edit strips it.
        assert stored == {"geom_max_iter": 400}
        assert widget._row_parameter_values[row_id] == {"geom_max_iter": 250}
        assert widget.row_values_to_store("does-not-exist", {}) is None

    def test_relaxation_widget_uses_project_xc_functional_for_unconfigured_rows(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        schema_default = widget._default_params["xc_functional"]
        widget._add_row()
        row_id = widget._row_id_at(0)
        assert row_id is not None

        widget.set_project_defaults(
            cutoff_energy=None,
            kpoint_grid=None,
            kpoint_reference_lattice=None,
            xc_functional="PBE",
        )
        assert widget._effective_params_for_row(row_id)["xc_functional"] == "PBE"

        # A row configured with its own functional keeps it when the default changes.
        widget._row_parameter_values[row_id] = {"xc_functional": "PBESOL"}
        widget.set_project_defaults(
            cutoff_energy=None,
            kpoint_grid=None,
            kpoint_reference_lattice=None,
            xc_functional="LDA",
        )
        assert widget._effective_params_for_row(row_id)["xc_functional"] == "PBESOL"

        widget._row_parameter_values.pop(row_id)
        widget.set_project_defaults(
            cutoff_energy=None, kpoint_grid=None, kpoint_reference_lattice=None
        )
        assert widget._effective_params_for_row(row_id)["xc_functional"] == schema_default

    def test_relaxation_fix_cell_applies_to_selected_rows(self, qapp, monkeypatch) -> None:
        widget = PristineRelaxationWidget()
        for _ in range(3):
            widget._add_row()
        monkeypatch.setattr(
            selection_snapshot_module,
            "ask_selection_scope",
            lambda *a, **kw: SelectionScope.ALL_SELECTED,
        )
        states: list[dict] = []
        widget.form_state_changed.connect(states.append)

        select_table_rows(widget._table, (0, 1))
        check = widget._table.cellWidget(0, widget._FIX_CELL_COLUMN)
        assert isinstance(check, QCheckBox)
        check.selection_snapshot_rows = (0, 1)
        check.setChecked(True)

        assert widget._fix_all_cell_at_row(0) is True
        assert widget._fix_all_cell_at_row(1) is True
        assert widget._fix_all_cell_at_row(2) is False
        # One state emission for the whole batch, not one per propagated row.
        assert len(states) == 1

    def test_relaxation_fix_cell_this_row_only(self, qapp, monkeypatch) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        widget._add_row()
        monkeypatch.setattr(
            selection_snapshot_module,
            "ask_selection_scope",
            lambda *a, **kw: SelectionScope.CLICKED_ONLY,
        )

        select_table_rows(widget._table, (0, 1))
        check = widget._table.cellWidget(0, widget._FIX_CELL_COLUMN)
        check.selection_snapshot_rows = (0, 1)
        check.setChecked(True)

        assert widget._fix_all_cell_at_row(0) is True
        assert widget._fix_all_cell_at_row(1) is False

    def test_relaxation_fix_cell_cancel_restores_previous_value(self, qapp, monkeypatch) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        widget._add_row()
        monkeypatch.setattr(
            selection_snapshot_module, "ask_selection_scope", lambda *a, **kw: SelectionScope.CANCEL
        )
        states: list[dict] = []
        widget.form_state_changed.connect(states.append)

        select_table_rows(widget._table, (0, 1))
        check = widget._table.cellWidget(0, widget._FIX_CELL_COLUMN)
        # Emulate the press: the box records the state the user started from.
        check.pre_interaction_checked = check.isChecked()
        check.selection_snapshot_rows = (0, 1)
        check.setChecked(True)

        assert widget._fix_all_cell_at_row(0) is False
        assert widget._fix_all_cell_at_row(1) is False
        assert states == []

    def test_relaxation_fix_cell_skips_locked_rows(self, qapp, monkeypatch) -> None:
        widget = PristineRelaxationWidget()
        for _ in range(3):
            widget._add_row()
        locked_label = widget._label_at_row(2)
        widget.set_runtime_states({locked_label: RelaxationRunState(status="running")})
        bodies: list[str] = []
        monkeypatch.setattr(
            selection_snapshot_module,
            "ask_selection_scope",
            lambda _parent, _title, body, *a, **_kw: (
                bodies.append(body) or SelectionScope.ALL_SELECTED
            ),
        )

        select_table_rows(widget._table, (0, 1, 2))
        check = widget._table.cellWidget(0, widget._FIX_CELL_COLUMN)
        check.selection_snapshot_rows = (0, 1, 2)
        check.setChecked(True)

        assert bodies == [
            "Set this cell constraint on 2 of 3 selected rows? 1 is not eligible and will be skipped."
        ]
        assert widget._fix_all_cell_at_row(0) is True
        assert widget._fix_all_cell_at_row(1) is True
        assert widget._fix_all_cell_at_row(2) is False

    def test_relaxation_supercell_cancel_restores_combo_and_changes_nothing(
        self, qapp, monkeypatch
    ) -> None:
        widget = PristineRelaxationWidget()
        widget.set_supercell_options(
            [{"label": "2x2x1", "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]]}]
        )
        widget._add_row()
        widget._add_row()
        first_id = widget._row_id_at(0)
        second_id = widget._row_id_at(1)
        monkeypatch.setattr(
            selection_snapshot_module, "ask_selection_scope", lambda *a, **kw: SelectionScope.CANCEL
        )

        select_table_rows(widget._table, (0, 1))
        combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
        combo.selection_snapshot_rows = (0, 1)
        combo.setCurrentIndex(combo.findText("2x2x1"))

        assert widget.row_supercell_matrix(first_id) is None
        assert widget.row_supercell_matrix(second_id) is None
        assert combo.currentText() == "Unit cell"


def _available_export() -> RelaxedStructureExport:
    return RelaxedStructureExport(
        structure=Structure(
            label="row relaxed",
            lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        ),
        default_stem="row_relaxed",
    )


def _expand_pristine_row(values: dict[str, object]) -> str:
    config = PristineRelaxationConfig(
        name_prefix="relax",
        rows=(
            PristineRelaxationRow(
                label="row_a",
                fix_all_cell=False,
                supercell_matrix=None,
                parameter_values=values,
            ),
        ),
    )
    expansion = expand_pristine_relaxation_jobs(
        host_structure=si_pair_host(),
        config=config,
        project_cutoff_energy=600.0,
        project_kpoint_grid=(3, 3, 3),
        project_kpoint_reference_lattice=None,
    )
    return write_cell(expansion.jobs[0].cell_file)


class TestRelaxationWidgetMenusExportAndBuildConfig:
    def test_relaxation_remove_button_multi_row_prompt_is_the_only_confirmation(
        self, qapp, monkeypatch, confirmed_destructive_actions
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        widget._add_row()
        monkeypatch.setattr(
            selection_snapshot_module,
            "ask_selection_scope",
            lambda *a, **kw: SelectionScope.ALL_SELECTED,
        )

        btn = widget._table.cellWidget(0, widget._REMOVE_COLUMN)
        btn.selection_snapshot_rows = (0, 1)
        btn.clicked.emit()

        assert widget._table.rowCount() == 0
        assert confirmed_destructive_actions == []

    def test_relaxation_supercell_prompt_keeps_all_selected_as_default(self, qapp) -> None:
        # Choosing a supercell removes nothing, so Enter still applies it to the selection.
        widget = PristineRelaxationWidget()
        widget.set_supercell_options(
            [{"label": "2x2x1", "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]]}]
        )
        for _ in range(3):
            widget._add_row()
        ids = [widget._row_id_at(row) for row in range(3)]
        widget.show()
        select_table_rows(widget._table, (0, 1, 2))
        combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
        assert combo.itemText(combo.currentIndex() + 1) == "2x2x1"

        seen = answer_next_message_box(key=Qt.Key.Key_Return)
        # Down on the closed drop-down picks the next entry, as a user would.
        QTest.keyClick(combo, Qt.Key.Key_Down)

        assert [widget.row_supercell_matrix(row_id) for row_id in ids] == [
            ((2, 0, 0), (0, 2, 0), (0, 0, 1))
        ] * 3
        assert seen["default"] == "All 3 selected rows"
        assert seen["escape"] == "Cancel"
        widget.close()

    def test_relaxation_row_menu_has_shared_core_then_continue_and_export(
        self, qapp, monkeypatch
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        install_fake_menu(monkeypatch)

        menu = open_row_menu(widget._table)

        assert [action.text for action in menu.actions] == [
            "Run local",
            "Run on cluster",
            "Cancel",
            "Inspect failure",
            "Configure…",
            "Remove",
            "Continue relaxation…",
            "Export relaxed structure",
            "Open containing folder",
            "Export inputs/outputs…",
        ]
        assert menu.separators_before == [6, 8]

    def test_relaxation_row_menu_cancel_and_inspect_emit_row_labels(
        self, qapp, monkeypatch
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        widget._add_row()
        labels = [widget._label_at_row(0), widget._label_at_row(1)]
        cancelled: list[object] = []
        inspected: list[object] = []
        widget.cancel_requested.connect(cancelled.append)
        widget.inspect_failed_requested.connect(inspected.append)
        install_fake_menu(monkeypatch)

        widget.set_runtime_states({label: RelaxationRunState(status="running") for label in labels})
        widget._table.selectAll()
        open_row_menu(widget._table).action("Cancel").triggered.emit()

        widget.set_runtime_states({label: RelaxationRunState(status="failed") for label in labels})
        menu = open_row_menu(widget._table)
        menu.action("Inspect failure").triggered.emit()

        assert cancelled == [labels]
        assert inspected == [labels]

    def test_relaxation_run_buttons_and_remove_selected_follow_the_selection(
        self, qapp, confirmed_destructive_actions
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        widget._add_row()

        assert widget._run_local_button.text() == "Run all locally"
        assert widget._run_cluster_button.text() == "Run all on cluster"
        assert widget._selection_count_label.text() == ""
        assert not widget._remove_selected_button.isEnabled()

        select_table_rows(widget._table, (0, 1))
        assert widget._run_local_button.text() == "Run selected locally"
        assert widget._selection_count_label.text() == "2 selected"
        prop = workflow_table_utils.MULTI_ROW_TARGET_PROPERTY
        assert bool(widget._table.cellWidget(0, widget._SUPERCELL_COLUMN).property(prop)) is True
        assert bool(widget._table.cellWidget(0, widget._FIX_CELL_COLUMN).property(prop)) is True
        assert bool(widget._table.cellWidget(0, widget._REMOVE_COLUMN).property(prop)) is True
        # A row's Configure opens its own row only, so it is never marked.
        assert bool(widget._table.cellWidget(0, widget._CONFIGURE_COLUMN).property(prop)) is False

        widget._remove_selected_button.click()
        assert widget._table.rowCount() == 0
        assert [prompt["text"] for prompt in confirmed_destructive_actions] == ["Remove 2 rows?"]

    def test_relaxation_row_menu_acts_on_the_eligible_rows_of_a_mixed_selection(
        self, qapp, monkeypatch, confirmed_destructive_actions
    ) -> None:
        widget = PristineRelaxationWidget()
        for _ in range(3):
            widget._add_row()
        ready, running, failed = (widget._label_at_row(row) for row in range(3))
        widget.set_runtime_states(
            {
                running: RelaxationRunState(status="running"),
                failed: RelaxationRunState(status="failed"),
            }
        )
        cancelled: list[object] = []
        widget.cancel_requested.connect(cancelled.append)
        install_fake_menu(monkeypatch)
        widget._table.selectAll()

        menu = open_row_menu(widget._table)

        assert [action.text for action in menu.actions][:5] == [
            "Run local (2 of 3)",
            "Run on cluster (2 of 3)",
            "Cancel (1 of 3)",
            "Inspect failure (1 of 3)",
            "Configure…",
        ]
        menu.action("Cancel (1 of 3)").triggered.emit()

        assert cancelled == [[running]]

    def test_relaxation_batch_configure_keeps_each_rows_own_differing_values(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        widget._add_row()
        first_id, second_id = widget._row_id_at(0), widget._row_id_at(1)
        assert "max_scf_cycles" in widget._specs_by_name
        widget._row_parameter_values[first_id] = {"max_scf_cycles": 80}
        widget._row_parameter_values[second_id] = {"max_scf_cycles": 120}
        other_xc = "PBE" if widget._default_params.get("xc_functional") != "PBE" else "LDA"
        mixed: list[set[str]] = []

        def _fake_exec(dialog) -> int:
            mixed.append(dialog.untouched_mixed_names())
            dialog._rows["xc_functional"].editor.set_value(other_xc)
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(ParameterDialog, "exec", _fake_exec)

        widget._open_parameter_dialog((first_id, second_id))

        assert mixed == [{"max_scf_cycles"}]
        first, second = (widget._row_parameter_values[row_id] for row_id in (first_id, second_id))
        assert (first["max_scf_cycles"], second["max_scf_cycles"]) == (80, 120)
        assert first["xc_functional"] == second["xc_functional"] == other_xc

    def test_relaxation_row_explicit_value_wins_over_an_exclusive_default(self, qapp) -> None:
        # A row that chose basis_precision drops the project cut-off default it is
        # mutually exclusive with, so the row validates and runs on its own choice.
        widget = PristineRelaxationWidget()
        widget.set_project_defaults(
            cutoff_energy=800.0, kpoint_grid=None, kpoint_reference_lattice=None
        )
        widget._add_row()
        row_id = widget._row_id_at(0)
        widget._row_parameter_values[row_id] = {"basis_precision": "FINE"}

        effective = widget._effective_params_for_row(row_id)

        assert effective["basis_precision"] == "FINE"
        assert "cut_off_energy" not in effective
        assert widget._build_config_or_warn() is not None

    def test_relaxation_widget_export_action_disabled_with_reason_when_unwired(
        self, qapp, monkeypatch
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()

        install_fake_menu(monkeypatch)
        menu = open_row_menu(widget._table, row=0)

        assert menu is not None
        action = menu.action(EXPORT_RELAXED_STRUCTURE_ACTION_TEXT)
        assert action is not None
        assert action.enabled is False
        assert action.tooltip == NOT_COMPLETED_REASON

    def test_relaxation_widget_export_action_shows_why_a_completed_row_cannot_export(
        self, qapp, monkeypatch
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        widget.set_relaxed_structure_export_provider(
            lambda _key: RelaxedStructureExport(None, NO_STRUCTURE_REASON)
        )

        install_fake_menu(monkeypatch)
        action = open_row_menu(widget._table, row=0).action(EXPORT_RELAXED_STRUCTURE_ACTION_TEXT)

        assert action.enabled is False
        assert action.tooltip == NO_STRUCTURE_REASON

    @pytest.mark.parametrize(
        ("entry", "expected_format"),
        [("CIF (.cif)…", CIF_FORMAT), ("CASTEP cell (.cell)…", CASTEP_CELL_FORMAT)],
    )
    def test_relaxation_widget_export_submenu_exports_the_rows_structure_in_the_chosen_format(
        self, qapp, monkeypatch, entry, expected_format
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        label = widget._label_at_row(0)
        export = _available_export()
        seen_keys: list[object] = []

        def provider(key: object) -> RelaxedStructureExport:
            seen_keys.append(key)
            return export

        widget.set_relaxed_structure_export_provider(provider)
        exported: list[tuple[RelaxedStructureExport, object]] = []
        monkeypatch.setattr(
            workflow_row_widget_module,
            "export_relaxed_structure",
            lambda _parent, payload, fmt: exported.append((payload, fmt)),
        )

        install_fake_menu(monkeypatch)
        menu = open_row_menu(widget._table, row=0)
        entry_action = menu.action(EXPORT_RELAXED_STRUCTURE_ACTION_TEXT)
        assert entry_action.enabled is True
        assert (
            entry_action.tooltip == "Save the relaxed supercell as CIF or as a CASTEP .cell file."
        )
        submenu = menu.submenus[EXPORT_RELAXED_STRUCTURE_ACTION_TEXT]
        assert [action.text for action in submenu.actions] == [
            "CIF (.cif)…",
            "CASTEP cell (.cell)…",
        ]
        submenu.action(entry).triggered.emit()

        assert exported == [(export, expected_format)]
        assert set(seen_keys) == {label}

    def test_relaxation_widget_export_action_needs_a_single_row(self, qapp, monkeypatch) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        widget._add_row()
        widget.set_relaxed_structure_export_provider(lambda _key: _available_export())

        install_fake_menu(monkeypatch)
        widget._table.selectAll()
        action = open_row_menu(widget._table, row=0).action(EXPORT_RELAXED_STRUCTURE_ACTION_TEXT)

        assert action.enabled is False
        assert action.tooltip == "Select one completed relaxation to export its relaxed structure."

    def test_relaxation_widget_row_controls_are_named_after_their_row(self, qapp) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        label = widget._label_at_row(0)

        assert widget._table.accessibleName() == "Relaxation jobs"
        assert (
            widget._table.cellWidget(0, widget._REMOVE_COLUMN).accessibleName() == f"Remove {label}"
        )
        assert (
            widget._table.cellWidget(0, widget._SUPERCELL_COLUMN).accessibleName()
            == f"Supercell for {label}"
        )
        assert (
            widget._table.cellWidget(0, widget._FIX_CELL_COLUMN).accessibleName()
            == f"Fix cell for {label}"
        )

        widget._table.item(0, widget._LABEL_COLUMN).setText("Host Relax")

        assert (
            widget._table.cellWidget(0, widget._REMOVE_COLUMN).accessibleName()
            == "Remove Host Relax"
        )

    def test_relaxation_parameter_dialog_names_blank_row_alone_and_among_named(
        self, qapp, monkeypatch
    ) -> None:
        widget = PristineRelaxationWidget()
        for _ in range(3):
            widget._add_row()
        widget._table.item(1, widget._LABEL_COLUMN).setText("")
        widget.show()
        try:
            check_dialog_names_rows(
                monkeypatch,
                widget._table,
                configure_column=widget._CONFIGURE_COLUMN,
                batch_button=widget._batch_configure_button,
                one="Included rows: row 2",
                several="Included rows: 'relax_1', row 2, 'relax_3'",
                rows=(1, 0, 2),
            )
        finally:
            widget.close()

    def test_refusing_a_duplicate_label_on_a_blank_row_says_its_label_stays_blank(
        self, qapp, monkeypatch
    ) -> None:
        widget = PristineRelaxationWidget()
        try:
            widget._add_row()
            widget._add_row()
            widget._table.item(1, widget._LABEL_COLUMN).setText("")
            warnings = record_warnings(monkeypatch)

            widget._table.item(1, widget._LABEL_COLUMN).setText("relax_1")
            QApplication.processEvents()

            assert widget._label_at_row(1) == ""
            assert warnings == [
                (
                    "Duplicate label",
                    "Another row already has the job label 'relax_1'. Its label stays blank.",
                )
            ]
        finally:
            widget.close()

    def test_relaxation_widget_disabled_symmetry_survives_saving_and_reaches_the_cell(
        self, qapp
    ) -> None:
        widget = PristineRelaxationWidget()
        dialog = ParameterDialog(
            specs=widget._specs,
            workflow_stage="pristine_relaxation",
            values=dict(widget._default_params),
            advanced_names={"symmetry_generate"},
        )
        dialog._rows["symmetry_generate"].editor.set_value(False)
        collected = dialog.collect_values()
        assert "SYMMETRY_GENERATE" not in _expand_pristine_row(collected)

        state = {
            "name_prefix": "relax",
            "rows": [
                {
                    "label": "row_a",
                    "fix_all_cell": False,
                    "params": to_jsonable(collected),
                    "added_advanced": list(dialog.advanced_names()),
                }
            ],
        }
        reloaded = PristineRelaxationWidget()
        reloaded.set_form_state(json.loads(json.dumps(state)))
        saved_row = reloaded.collect_state()["rows"][0]
        assert saved_row["params"]["symmetry_generate"] is False
        row_id = next(reloaded._row_entries()).row_id
        assert reloaded._stored_row_values(row_id, collected)["symmetry_generate"] is False

        config = PristineRelaxationConfig(
            name_prefix="relax",
            rows=(
                PristineRelaxationRow(
                    label="row_a",
                    fix_all_cell=False,
                    supercell_matrix=None,
                    parameter_values=saved_row["params"],
                ),
            ),
        )
        stored = json.loads(json.dumps(serialize_pristine_relaxation_config(config)))
        restored = deserialize_pristine_relaxation_config(stored)
        assert restored.rows[0].parameter_values["symmetry_generate"] is False

        reopened = ParameterDialog(
            specs=reloaded._specs,
            workflow_stage="pristine_relaxation",
            values=saved_row["params"],
            advanced_names=saved_row["added_advanced"],
        )
        assert reopened._rows["symmetry_generate"].editor.value() is False
        assert "SYMMETRY_GENERATE" not in _expand_pristine_row(reopened.collect_values())

    def test_pristine_row_keeps_symmetry_on_when_it_says_nothing(self) -> None:
        assert "SYMMETRY_GENERATE" in _expand_pristine_row({"task": "GEOMETRYOPTIMIZATION"})

    def test_a_label_colliding_on_normalised_seed_name_is_refused_and_add_job_skips_it(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = PristineRelaxationWidget()
        widget._add_row()
        widget._add_row()
        warnings = record_warnings(monkeypatch)

        widget._table.item(1, widget._LABEL_COLUMN).setText("relax 1")
        assert warnings == [
            (
                "Duplicate label",
                "The label 'relax 1' uses the same CASTEP seed name as another row ('relax_1'). "
                "The row keeps its label 'relax_2'.",
            )
        ]
        assert [widget._label_at_row(row) for row in range(2)] == ["relax_1", "relax_2"]

        # Distinct normalised seed names remain allowed.
        widget._table.item(1, widget._LABEL_COLUMN).setText("relax 3")
        assert widget._label_at_row(1) == "relax 3"
        # Add job skips 'relax_3' because 'relax 3' already claims that seed name.
        widget._add_row_button.click()
        assert [widget._label_at_row(row) for row in range(3)] == ["relax_1", "relax 3", "relax_4"]

    def test_renaming_a_row_to_a_punctuation_variant_of_its_own_bound_label_is_allowed(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = PristineRelaxationWidget()
        widget.set_form_state({"rows": [{"label": "relax_1"}, {"label": "relax_2"}]})
        widget.set_runtime_states({"relax_2": RelaxationRunState(status="failed")})
        remover = StubRowRemover(bound={"relax_2"})
        widget.set_row_remover(remover)
        warnings = record_warnings(monkeypatch)

        widget._table.item(1, widget._LABEL_COLUMN).setText("relax 2")

        assert warnings == []
        assert [widget._label_at_row(row) for row in range(2)] == ["relax_1", "relax 2"]
        assert [(old, new) for old, new, _row, _kept in remover.renamed] == [("relax_2", "relax 2")]
        assert remover.bound == {"relax 2"}

    def test_restoring_an_unlabeled_row_preserves_its_exact_bound_key_beside_a_seed_variant(
        self,
        qapp,
    ) -> None:
        widget = PristineRelaxationWidget()
        widget.set_row_remover(StubRowRemover(bound={"relax_2"}))

        widget.set_form_state({"rows": [{"label": "relax 2"}, {"label": None}]})

        assert [row["label"] for row in widget.collect_state()["rows"]] == ["relax 2", "relax_2"]

    @pytest.mark.parametrize(
        ("name", "value"), [("geom_max_iter", 0), ("geom_convergence_win", -1)]
    )
    def test_saved_iteration_settings_survive_restore_and_are_checked_on_submission(
        self, qapp, monkeypatch, tmp_path, name, value
    ) -> None:
        if name == "geom_convergence_win":
            from tests.support.keyword_catalogs import catalog_entry, refresh_from_catalog

            refresh_from_catalog(
                tmp_path,
                monkeypatch,
                cell={},
                param={"geom_convergence_win": catalog_entry("Integer")},
            )
        widget = PristineRelaxationWidget()
        widget.set_form_state(
            {"rows": [{"label": "saved", "params": {name: value}}, {"label": "ready"}]}
        )
        warnings = record_warnings(monkeypatch)
        assert widget.collect_state()["rows"][0]["params"][name] == value
        assert widget.submission_config(["ready"]) is not None, warnings
        assert not warnings
        assert widget.submission_config(["saved"]) is None
        assert "saved" in warnings[0][1] and name.upper() in warnings[0][1]
        widget.set_runtime_states({"saved": RelaxationRunState(status="completed")})
        assert widget.submission_config(["ready"]) is not None
        assert widget.collect_state()["rows"][0]["params"][name] == value
        widget.close()

    def test_build_config_allows_two_locked_legacy_colliding_rows_but_refuses_unlocked_collisions(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = PristineRelaxationWidget()
        widget.set_form_state(
            {"rows": [{"label": "relax_1"}, {"label": "relax 1"}, {"label": "relax_3"}]}
        )
        widget.set_runtime_states(
            {
                "relax_1": RelaxationRunState(status="completed"),
                "relax 1": RelaxationRunState(status="completed"),
                "relax_3": RelaxationRunState(status="ready"),
            }
        )
        widget.set_row_remover(StubRowRemover(bound={"relax_1", "relax 1"}))
        warnings = record_warnings(monkeypatch)

        # Both colliding rows are completed/locked, so unrelated ready rows can still run.
        assert widget._build_config_or_warn() is not None
        assert warnings == []

        # Once either colliding row is unlocked/editable, submission refuses it.
        widget.set_runtime_states(
            {
                "relax_1": RelaxationRunState(status="completed"),
                "relax 1": RelaxationRunState(status="failed"),
                "relax_3": RelaxationRunState(status="ready"),
            }
        )
        assert widget._build_config_or_warn() is None
        assert warnings == [
            (
                "Duplicate label",
                "The job label 'relax 1' uses the same CASTEP seed name as 'relax_1'.",
            )
        ]

    def test_build_config_refuses_an_unlocked_row_colliding_with_a_hidden_bound_job(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = PristineRelaxationWidget()
        widget.set_form_state({"rows": [{"label": "relax 1"}]})
        widget.set_row_remover(StubRowRemover(bound={"relax_1"}))
        warnings = record_warnings(monkeypatch)

        assert widget._build_config_or_warn() is None
        assert warnings == [
            (
                "Duplicate label",
                "The job label 'relax 1' uses the same CASTEP seed name as an existing job ('relax_1').",
            )
        ]

        # A row whose own exact key is bound can still be submitted/retried.
        widget.set_form_state({"rows": [{"label": "relax_1"}]})
        widget.set_runtime_states({"relax_1": RelaxationRunState(status="failed")})
        assert widget._build_config_or_warn() is not None

    def test_relaxation_widget_configure_ok_untouched_without_project_kpoint_grid_changes_nothing(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = PristineRelaxationWidget()
        widget.set_project_defaults(
            cutoff_energy=None,
            kpoint_grid=None,
            kpoint_reference_lattice=None,
            xc_functional="PBE",
        )
        widget._add_row()
        row_id = widget._row_id_at(0)
        assert row_id is not None

        before_config = widget.config_for_rows(widget._row_entries())
        before_cell = write_cell(
            expand_pristine_relaxation_jobs(
                host_structure=si_pair_host(),
                config=before_config,
                project_cutoff_energy=None,
                project_kpoint_grid=None,
                project_kpoint_reference_lattice=None,
            )
            .jobs[0]
            .cell_file
        )
        assert "KPOINT_MP_GRID" not in before_cell
        assert "KPOINT_MP_SPACING" not in before_cell

        inspected: dict[str, bool] = {}

        def _accept_untouched(dialog: ParameterDialog) -> int:
            grid_row = dialog._rows["kpoint_mp_grid"]
            spacing_row = dialog._rows["kpoint_mp_spacing"]
            if (
                grid_row.radio is not None
                and spacing_row.radio is not None
                and grid_row.editor is not None
                and spacing_row.editor is not None
            ):
                inspected["grid_checked"] = grid_row.radio.isChecked()
                inspected["spacing_checked"] = spacing_row.radio.isChecked()
                inspected["grid_enabled"] = grid_row.editor.isEnabled()
                inspected["spacing_enabled"] = spacing_row.editor.isEnabled()
            return int(QDialog.DialogCode.Accepted)

        monkeypatch.setattr(ParameterDialog, "exec", _accept_untouched)
        configure_button = widget._table.cellWidget(0, widget._CONFIGURE_COLUMN)
        assert isinstance(configure_button, QPushButton)
        click_button(configure_button)

        assert inspected == {
            "grid_checked": False,
            "spacing_checked": False,
            "grid_enabled": False,
            "spacing_enabled": False,
        }
        assert widget._row_parameter_values.get(row_id, {}) == {}
        assert configure_button.text() == "Configure…"

        after_config = widget.config_for_rows(widget._row_entries())
        after_cell = write_cell(
            expand_pristine_relaxation_jobs(
                host_structure=si_pair_host(),
                config=after_config,
                project_cutoff_energy=None,
                project_kpoint_grid=None,
                project_kpoint_reference_lattice=None,
            )
            .jobs[0]
            .cell_file
        )
        assert after_cell == before_cell

    @pytest.mark.parametrize(
        ("choice", "chosen_value", "expected_keyword", "absent_keyword"),
        [
            ("kpoint_mp_grid", (2, 2, 2), "KPOINT_MP_GRID", "KPOINT_MP_SPACING"),
            (
                "kpoint_mp_spacing",
                ValueWithUnit(0.04, "1/ang"),
                "KPOINT_MP_SPACING",
                "KPOINT_MP_GRID",
            ),
        ],
    )
    def test_relaxation_widget_configure_can_select_kpoint_option_without_project_grid(
        self,
        qapp,
        monkeypatch: pytest.MonkeyPatch,
        choice: str,
        chosen_value: object,
        expected_keyword: str,
        absent_keyword: str,
    ) -> None:
        widget = PristineRelaxationWidget()
        widget.set_project_defaults(
            cutoff_energy=None,
            kpoint_grid=None,
            kpoint_reference_lattice=None,
            xc_functional="PBE",
        )
        widget._add_row()
        row_id = widget._row_id_at(0)
        assert row_id is not None
        other = "kpoint_mp_spacing" if choice == "kpoint_mp_grid" else "kpoint_mp_grid"

        inspected: dict[str, bool] = {}

        def _select(dialog: ParameterDialog) -> int:
            chosen_row = dialog._rows[choice]
            other_row = dialog._rows[other]
            if (
                chosen_row.radio is not None
                and chosen_row.editor is not None
                and other_row.radio is not None
                and other_row.editor is not None
            ):
                inspected["initially_checked"] = chosen_row.radio.isChecked()
                inspected["initially_enabled"] = chosen_row.editor.isEnabled()

                chosen_row.radio.setChecked(True)
                inspected["after_check_chosen_enabled"] = chosen_row.editor.isEnabled()
                inspected["after_check_other_enabled"] = other_row.editor.isEnabled()
                chosen_row.editor.set_value(chosen_value)
            return int(QDialog.DialogCode.Accepted)

        monkeypatch.setattr(ParameterDialog, "exec", _select)
        configure_button = widget._table.cellWidget(0, widget._CONFIGURE_COLUMN)
        assert isinstance(configure_button, QPushButton)
        click_button(configure_button)

        assert inspected == {
            "initially_checked": False,
            "initially_enabled": False,
            "after_check_chosen_enabled": True,
            "after_check_other_enabled": False,
        }

        assert widget._row_parameter_values[row_id][choice] == chosen_value
        assert other not in widget._row_parameter_values[row_id]
        assert configure_button.text() == "Configured…"

        rendered_cell = write_cell(
            expand_pristine_relaxation_jobs(
                host_structure=si_pair_host(),
                config=widget.config_for_rows(widget._row_entries()),
                project_cutoff_energy=None,
                project_kpoint_grid=None,
                project_kpoint_reference_lattice=None,
            )
            .jobs[0]
            .cell_file
        )
        assert expected_keyword in rendered_cell
        assert absent_keyword not in rendered_cell

    def test_relaxation_widget_inspect_completed_row_without_kpoints_leaves_radios_unchecked(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = PristineRelaxationWidget()
        widget.set_project_defaults(
            cutoff_energy=None,
            kpoint_grid=None,
            kpoint_reference_lattice=None,
            xc_functional="PBE",
        )
        widget._add_row()
        label = widget._label_at_row(0)
        widget.set_runtime_states({label: RelaxationRunState(status="completed")})

        inspected: dict[str, object] = {}

        def _inspect(dialog: ParameterDialog) -> None:
            grid_row = dialog._rows["kpoint_mp_grid"]
            spacing_row = dialog._rows["kpoint_mp_spacing"]
            if grid_row.radio is None or spacing_row.radio is None:
                return
            inspected["title"] = dialog.windowTitle()
            inspected["read_only"] = dialog._read_only
            inspected["grid_checked"] = grid_row.radio.isChecked()
            inspected["spacing_checked"] = spacing_row.radio.isChecked()

        answer_parameter_dialogs(monkeypatch, on_open=_inspect, accept=False)
        click_button(widget._table.cellWidget(0, widget._CONFIGURE_COLUMN))

        assert str(inspected["title"]).startswith("Inspect ")
        assert inspected["read_only"] is True
        assert inspected["grid_checked"] is False
        assert inspected["spacing_checked"] is False

    def test_locked_pristine_row_keeps_stored_parameters_when_defaults_or_lattice_change(
        self,
        qapp,
    ) -> None:
        widget = PristineRelaxationWidget()
        widget.set_host_lattice([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]])
        widget.set_project_defaults(
            cutoff_energy=400.0,
            kpoint_grid=(2, 2, 2),
            kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            xc_functional="PBE",
        )
        explicit = {
            "cut_off_energy": ValueWithUnit(500.0, "eV"),
            "kpoint_mp_grid": (4, 4, 4),
        }
        widget.set_form_state(
            {
                "name_prefix": "pristine_relax",
                "rows": [
                    {"label": "relax_1", "fix_all_cell": False, "params": dict(explicit)},
                    {"label": "relax_2", "fix_all_cell": False, "params": dict(explicit)},
                ],
            }
        )
        widget.set_runtime_states({"relax_1": RelaxationRunState(status="completed")})

        # Adopt the exact values stored on the rows as the new project defaults.
        widget.set_project_defaults(
            cutoff_energy=500.0,
            kpoint_grid=(4, 4, 4),
            kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            xc_functional="PBE",
        )
        widget.set_host_lattice([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]])

        # Locked row keeps its stored diff untouched; unlocked row strips matching defaults.
        collected = {row["label"]: row["params"] for row in widget.collect_state()["rows"]}
        assert collected["relax_1"] == explicit
        assert "cut_off_energy" not in collected["relax_2"]
        widget.close()

    def test_locked_pristine_row_inspects_recorded_ran_parameters_and_keeps_matrix_frozen(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = PristineRelaxationWidget()
        two = ((2, 0, 0), (0, 2, 0), (0, 0, 2))
        three = ((3, 0, 0), (0, 3, 0), (0, 0, 3))
        widget.set_supercell_options(
            [
                {"label": "2x2x2", "matrix": [list(r) for r in two]},
                {"label": "3x3x3", "matrix": [list(r) for r in three]},
            ]
        )
        widget.set_project_defaults(
            cutoff_energy=650.0,
            kpoint_grid=(5, 5, 5),
            kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            xc_functional="PBESOL",
        )
        widget.set_form_state(
            {
                "name_prefix": "pristine_relax",
                "rows": [
                    {
                        "label": "relax_1",
                        "fix_all_cell": False,
                        "supercell_matrix": [list(r) for r in two],
                        "params": {"geom_max_iter": 100},
                        "added_advanced": ["smearing_width"],
                    }
                ],
            }
        )
        row_id = widget._row_id_at(0)
        assert row_id is not None

        widget.set_runtime_states(
            {
                "relax_1": RelaxationRunState(
                    status="completed",
                    ran_supercell_matrix=two,
                    ran_parameters={
                        "cut_off_energy": ValueWithUnit(420.0, "eV"),
                        "xc_functional": "PBE",
                        "geom_max_iter": 150,
                        "symmetry_generate": True,
                        "nextra_bands": 12,
                    },
                    ran_added_advanced=("nextra_bands",),
                )
            }
        )

        # sync_supercell_matrices must NOT overwrite a locked relaxation row's matrix.
        widget.sync_supercell_matrices(
            {
                "pristine_relaxation_form": {
                    "rows": [{"label": "relax_1", "supercell_matrix": three}]
                }
            }
        )
        assert widget.row_supercell_matrix(row_id) == two

        # config_for_rows uses recorded advanced/supercell while ownership_config_for_rows uses draft.
        entries = tuple(widget._row_entries())
        assert widget.config_for_rows(entries).rows[0].added_advanced == ("nextra_bands",)
        assert widget.ownership_config_for_rows(entries).rows[0].added_advanced == (
            "smearing_width",
        )

        seen: list[tuple[dict[str, object], tuple[str, ...], bool, bool]] = []

        def _inspect(dialog: ParameterDialog) -> None:
            grid_row = dialog._rows["kpoint_mp_grid"]
            spacing_row = dialog._rows["kpoint_mp_spacing"]
            seen.append(
                (
                    dialog.collect_values(),
                    dialog.advanced_names(),
                    bool(grid_row.radio and grid_row.radio.isChecked()),
                    bool(spacing_row.radio and spacing_row.radio.isChecked()),
                )
            )

        answer_parameter_dialogs(monkeypatch, on_open=_inspect, accept=False)
        click_button(widget._table.cellWidget(0, widget._CONFIGURE_COLUMN))

        assert len(seen) == 1
        values, advanced, grid_checked, spacing_checked = seen[0]
        assert values["cut_off_energy"] == ValueWithUnit(420.0, "eV")
        assert values["xc_functional"] == "PBE"
        assert values["geom_max_iter"] == 150
        assert values["nextra_bands"] == 12
        assert "nextra_bands" in advanced
        assert "smearing_width" not in advanced
        # Ran without k-point keywords: both radios stay unselected despite 5x5x5 project default.
        assert grid_checked is False
        assert spacing_checked is False
        widget.close()

    def test_completed_pristine_row_stays_completed_and_inspects_disk_inputs_after_default_change(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app.workflow_controllers import PristineRelaxationController
        from mufinder.services.job_paths import job_output_directory
        from mufinder.services.project_service import ProjectService
        from tests.support.controllers import make_context, muon_host_document, stub_relaxation_deps
        from tests.support.jobs import set_job_state

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        document.project.recommended_cutoff_energy = 420.0
        document.project.recommended_kpoint_grid = (2, 2, 2)
        document.project.recommended_kpoint_lattice = [list(v) for v in host.lattice_vectors]
        document.project.recommended_xc_functional = "PBE"
        output_root = document.project_root / "files" / "pristine_relaxation"

        widget = PristineRelaxationWidget()
        widget.set_host_lattice([list(v) for v in host.lattice_vectors])
        widget.set_project_defaults(
            cutoff_energy=420.0,
            kpoint_grid=(2, 2, 2),
            kpoint_reference_lattice=[list(v) for v in host.lattice_vectors],
            xc_functional="PBE",
        )
        widget.set_form_state(
            {
                "name_prefix": "pristine_relax",
                "rows": [
                    {
                        "label": "relax_1",
                        "fix_all_cell": False,
                        "params": {"cut_off_energy": ValueWithUnit(500.0, "eV")},
                    }
                ],
            }
        )

        controller = PristineRelaxationController(
            make_context(
                document=document,
                project_service=service,
                definition_output_directory=lambda _d: output_root,
                job_output_directory=lambda job: job_output_directory(
                    document, job, quantum_seed_name=lambda _j: ""
                ),
            ),
            stub_relaxation_deps(),
            widget,
        )
        config = widget.config_for_rows(widget._row_entries())
        controller.configure(config)
        job = controller.materialize(["relax_1"])[0]
        set_job_state(job, "completed")
        controller.refresh_view()
        assert widget._row_status(0) == "completed"

        # Adopt new project defaults matching the row's stored cutoff and a different grid/XC.
        document.project.recommended_cutoff_energy = 500.0
        document.project.recommended_kpoint_grid = (5, 5, 5)
        document.project.recommended_xc_functional = "PBESOL"
        widget.set_project_defaults(
            cutoff_energy=500.0,
            kpoint_grid=(5, 5, 5),
            kpoint_reference_lattice=[list(v) for v in host.lattice_vectors],
            xc_functional="PBESOL",
        )
        controller.refresh_view()

        # Completed row must NEVER flip back to ready, and Inspect must show what ran.
        assert widget._row_status(0) == "completed"
        seen: list[dict[str, object]] = []
        answer_parameter_dialogs(
            monkeypatch, on_open=lambda dialog: seen.append(dialog.collect_values()), accept=False
        )
        click_button(widget._table.cellWidget(0, widget._CONFIGURE_COLUMN))
        assert len(seen) == 1
        assert seen[0]["cut_off_energy"] == ValueWithUnit(500.0, "eV")
        assert seen[0]["kpoint_mp_grid"] == (2, 2, 2)
        assert seen[0]["xc_functional"] == "PBE"
        widget.close()

    def test_locked_row_with_invalid_ran_parameters_does_not_block_sibling_submission(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Recorded on-disk parameters on a locked row must never block submitting a ready sibling."""

        widget = PristineRelaxationWidget()
        widget._add_row()
        widget._add_row()
        widget.set_runtime_states(
            {
                "relax_1": RelaxationRunState(
                    status="completed",
                    ran_parameters={"cut_off_energy": ValueWithUnit(-100.0, "eV")},
                ),
                "relax_2": RelaxationRunState(status="ready"),
            }
        )

        warnings = record_warnings(monkeypatch)
        submitted: list[list[str]] = []
        widget.submit_local_requested.connect(submitted.append)

        widget._table.selectRow(1)
        widget._run_local_button.click()

        assert warnings == []
        assert submitted == [["relax_2"]]
        widget.close()


def _gamma_kpoints_list() -> BlockSection:
    return BlockSection("kpoints_list", ((0.0, 0.0, 0.0, 1.0),))


def _two_point_kpoints_list() -> BlockSection:
    return BlockSection(
        "kpoints_list",
        ((0.0, 0.0, 0.0, 0.5), (0.5, 0.5, 0.5, 0.5)),
    )


def _render_pristine_cells(
    widget: PristineRelaxationWidget,
    *,
    project_kpoint_grid: tuple[int, int, int] | None,
    lattice: list[list[float]],
) -> dict[str, str]:
    host = Structure(
        label="Si",
        lattice_vectors=lattice,
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
    )
    config = widget.config_for_rows(tuple(widget._row_entries()))
    expansion = expand_pristine_relaxation_jobs(
        host_structure=host,
        config=config,
        project_cutoff_energy=600.0,
        project_kpoint_grid=project_kpoint_grid,
        project_kpoint_reference_lattice=lattice if project_kpoint_grid is not None else None,
        project_xc_functional="PBE",
    )
    return {str(job.provenance["label"]): write_cell(job.cell_file) for job in expansion.jobs}


class TestRelaxationWidgetBatchRestoreAndKpointSwitching:
    def test_pristine_relaxation_batch_restore_refreshes_rows_once(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Restoring many rows inside batch_updates refreshes each row and selection feedback once."""

        n_rows = 25
        widget = PristineRelaxationWidget()
        locked_calls: list[set[str]] = []

        class _BatchRemover:
            def locked_job_keys(self, keys: object) -> set[str]:
                key_set = set(keys)  # type: ignore[arg-type]
                locked_calls.append(key_set)
                return {"relax_1"} & key_set

        widget.set_row_remover(_BatchRemover())  # type: ignore[arg-type]

        counts = {
            "refresh_row": 0,
            "batch_button": 0,
            "prefix_warning": 0,
            "row_location_for_id": 0,
            "fix_toggled": 0,
        }
        orig_refresh_row = widget._refresh_row
        orig_batch_button = widget._refresh_batch_button_state
        orig_prefix_warning = widget._refresh_name_prefix_warning
        orig_row_location = widget._row_location_for_id
        orig_fix_toggled = widget._on_fix_cell_toggled

        def counted_refresh_row(*args, **kwargs):
            counts["refresh_row"] += 1
            return orig_refresh_row(*args, **kwargs)

        def counted_batch_button(*args, **kwargs):
            if widget._batch_depth == 0:
                counts["batch_button"] += 1
            return orig_batch_button(*args, **kwargs)

        def counted_prefix_warning(*args, **kwargs):
            counts["prefix_warning"] += 1
            return orig_prefix_warning(*args, **kwargs)

        def counted_row_location(*args, **kwargs):
            counts["row_location_for_id"] += 1
            return orig_row_location(*args, **kwargs)

        def counted_fix_toggled(*args, **kwargs):
            counts["fix_toggled"] += 1
            return orig_fix_toggled(*args, **kwargs)

        monkeypatch.setattr(widget, "_refresh_row", counted_refresh_row)
        monkeypatch.setattr(widget, "_refresh_batch_button_state", counted_batch_button)
        monkeypatch.setattr(widget, "_refresh_name_prefix_warning", counted_prefix_warning)
        monkeypatch.setattr(widget, "_row_location_for_id", counted_row_location)
        monkeypatch.setattr(widget, "_on_fix_cell_toggled", counted_fix_toggled)

        emitted: list[dict[str, object]] = []
        widget.form_state_changed.connect(emitted.append)

        lattice = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]
        rows = [
            {
                "label": f"relax_{i}",
                "fix_all_cell": (i % 2 == 0),
                "supercell_matrix": None,
                # Row 1 and row 2 carry custom values so normalisation actually exercises locked_job_keys.
                "params": {"cut_off_energy": ValueWithUnit(500.0, "eV")} if i <= 2 else {},
                "added_advanced": [],
            }
            for i in range(1, n_rows + 1)
        ]

        with widget.batch_updates():
            widget.set_host_lattice(lattice)
            widget.set_project_defaults(
                cutoff_energy=500.0,
                kpoint_grid=(2, 2, 2),
                kpoint_reference_lattice=lattice,
                xc_functional="PBE",
            )
            widget.set_supercell_options(
                [{"label": "2x2x2", "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]]}]
            )
            widget.set_form_state({"name_prefix": "pristine_relax", "rows": rows})
            widget.set_runtime_states(
                {
                    "relax_1": RelaxationRunState(status="completed"),
                    **{
                        f"relax_{i}": RelaxationRunState(status="failed")
                        for i in range(2, n_rows + 1)
                    },
                }
            )

        assert widget._table.rowCount() == n_rows
        assert counts["refresh_row"] == n_rows
        assert counts["batch_button"] == 1
        assert counts["prefix_warning"] == 1
        assert counts["row_location_for_id"] == 0
        assert counts["fix_toggled"] == 0
        assert len(locked_calls) == 1
        assert locked_calls[0] == {"relax_1", "relax_2"}
        assert len(emitted) == 1
        # Row 1 was locked, so its explicit cutoff survived; row 2 was unlocked and matched the project default.
        assert widget._row_parameter_values[widget._row_id_at(0)] == {
            "cut_off_energy": ValueWithUnit(500.0, "eV")
        }
        assert widget._row_parameter_values[widget._row_id_at(1)] == {}
        assert widget._fix_all_cell_at_row(0) is False
        assert widget._fix_all_cell_at_row(1) is True
        widget.close()

    def test_batch_updates_restores_table_signals_and_clears_pending_flags_on_refresh_error(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An error during a deferred refresh leaves table signals, updates and pending flags clean."""

        widget = PristineRelaxationWidget()
        monkeypatch.setattr(
            widget,
            "_refresh_row",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("refresh failed")),
        )

        with pytest.raises(RuntimeError, match="refresh failed"):
            widget.set_form_state(
                {
                    "name_prefix": "pristine_relax",
                    "rows": [
                        {
                            "label": "relax_1",
                            "fix_all_cell": False,
                            "supercell_matrix": None,
                            "params": {},
                            "added_advanced": [],
                        }
                    ],
                }
            )

        assert widget._table.signalsBlocked() is False
        assert widget._table.updatesEnabled() is True
        assert widget._batch_depth == 0
        assert widget._pending_normalize is False
        assert widget._pending_row_refresh is False
        assert widget._pending_batch_button_refresh is False

        # An exception raised inside the batch body also clears pending flags without masking the error.
        with pytest.raises(ValueError, match="body failed"):
            with widget.batch_updates():
                widget.set_runtime_states({"relax_1": RelaxationRunState(status="failed")})
                raise ValueError("body failed")

        assert widget._table.signalsBlocked() is False
        assert widget._table.updatesEnabled() is True
        assert widget._batch_depth == 0
        assert widget._pending_normalize is False
        assert widget._pending_row_refresh is False
        assert widget._pending_batch_button_refresh is False
        widget.close()

    @pytest.mark.parametrize(
        (
            "initial_params",
            "added_advanced",
            "expected_radio",
            "expected_cell_token",
            "absent_tokens",
        ),
        [
            (
                {"kpoints_list": _gamma_kpoints_list()},
                {"kpoints_list"},
                "kpoints_list",
                "%BLOCK KPOINTS_LIST",
                ("KPOINT_MP_GRID", "KPOINT_MP_SPACING"),
            ),
            (
                {"kpoint_mp_spacing": ValueWithUnit(0.07, "1/ang")},
                set(),
                "kpoint_mp_spacing",
                "KPOINT_MP_SPACING",
                ("KPOINT_MP_GRID", "%BLOCK KPOINTS_LIST"),
            ),
            (
                {"kpoint_mp_grid": (3, 3, 3)},
                set(),
                "kpoint_mp_grid",
                "KPOINT_MP_GRID 3 3 3",
                ("KPOINT_MP_SPACING", "%BLOCK KPOINTS_LIST"),
            ),
        ],
        ids=["kpoints_list", "kpoint_mp_spacing", "kpoint_mp_grid"],
    )
    def test_relaxation_row_keeps_explicit_kpoint_choice_through_unchanged_dialog_accept(
        self,
        qapp,
        monkeypatch: pytest.MonkeyPatch,
        initial_params: dict[str, object],
        added_advanced: set[str],
        expected_radio: str,
        expected_cell_token: str,
        absent_tokens: tuple[str, ...],
    ) -> None:
        lattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
        widget = PristineRelaxationWidget()
        try:
            widget.set_host_lattice(lattice)
            widget.set_project_defaults(
                cutoff_energy=600.0,
                kpoint_grid=(4, 4, 4),
                kpoint_reference_lattice=lattice,
                xc_functional="PBE",
            )
            widget._add_row()
            row_id = widget._row_id_at(0)
            assert row_id is not None
            widget._supercells.matrices[row_id] = ((2, 0, 0), (0, 2, 0), (0, 0, 2))
            widget._row_parameter_values[row_id] = dict(initial_params)
            widget._row_added_advanced[row_id] = set(added_advanced)
            widget._refresh_all_rows()

            # Supercell tooltip does not claim project-grid rescaling when the row pins k-points.
            combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
            assert isinstance(combo, QComboBox)
            assert "K-point grid adjusted" not in combo.toolTip()

            before_cells = _render_pristine_cells(
                widget, project_kpoint_grid=(4, 4, 4), lattice=lattice
            )
            seen: dict[str, bool] = {}

            def _inspect_and_accept(dialog: ParameterDialog) -> int:
                for key in ("kpoint_mp_grid", "kpoint_mp_spacing", "kpoints_list"):
                    row = dialog._rows.get(key)
                    seen[key] = bool(
                        row is not None and row.radio is not None and row.radio.isChecked()
                    )
                return int(QDialog.DialogCode.Accepted)

            monkeypatch.setattr(ParameterDialog, "exec", _inspect_and_accept)
            configure_button = widget._table.cellWidget(0, widget._CONFIGURE_COLUMN)
            assert isinstance(configure_button, QPushButton)
            click_button(configure_button)

            assert seen[expected_radio] is True
            for other in ("kpoint_mp_grid", "kpoint_mp_spacing", "kpoints_list"):
                if other != expected_radio:
                    assert seen[other] is False

            stored = widget._row_parameter_values[row_id]
            assert stored[expected_radio] == initial_params[expected_radio]
            for other in ("kpoint_mp_grid", "kpoint_mp_spacing", "kpoints_list"):
                if other != expected_radio:
                    assert other not in stored

            after_cells = _render_pristine_cells(
                widget, project_kpoint_grid=(4, 4, 4), lattice=lattice
            )
            cell_text = after_cells["relax_1"]
            assert expected_cell_token in cell_text
            for token in absent_tokens:
                assert token not in cell_text
            assert cell_text == before_cells["relax_1"]

            warnings = record_warnings(monkeypatch)
            assert widget._build_config_or_warn() is not None
            assert warnings == []
        finally:
            widget.close()

    @pytest.mark.parametrize(
        ("row_specs", "edit_geom_max_iter"),
        [
            (
                [
                    (
                        {"kpoints_list": _gamma_kpoints_list()},
                        {"kpoints_list"},
                        "%BLOCK KPOINTS_LIST",
                        ("KPOINT_MP_GRID", "KPOINT_MP_SPACING"),
                    ),
                    (
                        {"kpoints_list": _gamma_kpoints_list()},
                        {"kpoints_list"},
                        "%BLOCK KPOINTS_LIST",
                        ("KPOINT_MP_GRID", "KPOINT_MP_SPACING"),
                    ),
                ],
                False,
            ),
            (
                [
                    (
                        {"kpoints_list": _gamma_kpoints_list()},
                        {"kpoints_list"},
                        "0 0 0 1",
                        ("KPOINT_MP_GRID", "KPOINT_MP_SPACING"),
                    ),
                    (
                        {"kpoints_list": _two_point_kpoints_list()},
                        {"kpoints_list"},
                        "0.5 0.5 0.5 0.5",
                        ("KPOINT_MP_GRID", "KPOINT_MP_SPACING"),
                    ),
                ],
                False,
            ),
            (
                [
                    (
                        {"kpoints_list": _gamma_kpoints_list()},
                        {"kpoints_list"},
                        "%BLOCK KPOINTS_LIST",
                        ("KPOINT_MP_GRID", "KPOINT_MP_SPACING"),
                    ),
                    (
                        {},
                        set(),
                        "KPOINT_MP_GRID 4 4 4",
                        ("%BLOCK KPOINTS_LIST", "KPOINT_MP_SPACING"),
                    ),
                    (
                        {"kpoint_mp_spacing": ValueWithUnit(0.07, "1/ang")},
                        set(),
                        "KPOINT_MP_SPACING",
                        ("KPOINT_MP_GRID", "%BLOCK KPOINTS_LIST"),
                    ),
                ],
                True,
            ),
            (
                [
                    (
                        {"kpoints_list": _gamma_kpoints_list()},
                        set(),
                        "%BLOCK KPOINTS_LIST",
                        ("KPOINT_MP_GRID", "KPOINT_MP_SPACING"),
                    ),
                    (
                        {},
                        set(),
                        "KPOINT_MP_GRID 4 4 4",
                        ("%BLOCK KPOINTS_LIST", "KPOINT_MP_SPACING"),
                    ),
                ],
                False,
            ),
        ],
        ids=[
            "uniform_kpoints_list",
            "distinct_kpoints_lists",
            "mixed_list_grid_spacing_with_unrelated_edit",
            "mixed_list_without_added_advanced_and_project_grid",
        ],
    )
    def test_relaxation_multi_row_configure_preserves_each_rows_kpoint_choice(
        self,
        qapp,
        monkeypatch: pytest.MonkeyPatch,
        row_specs: list[tuple[dict[str, object], set[str], str, tuple[str, ...]]],
        edit_geom_max_iter: bool,
    ) -> None:
        lattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
        widget = PristineRelaxationWidget()
        try:
            widget.set_host_lattice(lattice)
            widget.set_project_defaults(
                cutoff_energy=600.0,
                kpoint_grid=(4, 4, 4),
                kpoint_reference_lattice=lattice,
                xc_functional="PBE",
            )
            row_ids: list[int] = []
            for index, (params, advanced, _expected, _absent) in enumerate(row_specs):
                widget._add_row()
                row_id = widget._row_id_at(index)
                assert row_id is not None
                row_ids.append(row_id)
                widget._row_parameter_values[row_id] = dict(params)
                widget._row_added_advanced[row_id] = set(advanced)

            before_cells = _render_pristine_cells(
                widget, project_kpoint_grid=(4, 4, 4), lattice=lattice
            )
            select_table_rows(widget._table, list(range(len(row_specs))))

            def _accept(dialog: ParameterDialog) -> int:
                if edit_geom_max_iter:
                    editor = dialog._rows["geom_max_iter"].editor
                    if editor is not None:
                        editor.set_value(450)
                return int(QDialog.DialogCode.Accepted)

            monkeypatch.setattr(ParameterDialog, "exec", _accept)
            widget._batch_configure_button.click()

            after_cells = _render_pristine_cells(
                widget, project_kpoint_grid=(4, 4, 4), lattice=lattice
            )
            for index, (row_id, (params, _advanced, expected_token, absent_tokens)) in enumerate(
                zip(row_ids, row_specs, strict=True)
            ):
                stored = widget._row_parameter_values[row_id]
                for key, value in params.items():
                    assert stored[key] == value
                if edit_geom_max_iter:
                    assert stored["geom_max_iter"] == 450
                label = f"relax_{index + 1}"
                cell_text = after_cells[label]
                assert expected_token in cell_text
                for token in absent_tokens:
                    assert token not in cell_text
                assert cell_text == before_cells[label]
        finally:
            widget.close()

    @pytest.mark.parametrize(
        (
            "supercell_matrix",
            "target_choice",
            "target_value",
            "expected_cell_token",
            "absent_tokens",
        ),
        [
            (
                None,
                "kpoint_mp_grid",
                None,
                "KPOINT_MP_GRID 4 4 4",
                ("%BLOCK KPOINTS_LIST", "KPOINT_MP_SPACING"),
            ),
            (
                ((2, 0, 0), (0, 2, 0), (0, 0, 2)),
                "kpoint_mp_grid",
                None,
                "KPOINT_MP_GRID 2 2 2",
                ("%BLOCK KPOINTS_LIST", "KPOINT_MP_SPACING"),
            ),
            (
                None,
                "kpoint_mp_grid",
                (6, 6, 6),
                "KPOINT_MP_GRID 6 6 6",
                ("%BLOCK KPOINTS_LIST", "KPOINT_MP_SPACING"),
            ),
            (
                None,
                "kpoint_mp_spacing",
                ValueWithUnit(0.06, "1/ang"),
                "KPOINT_MP_SPACING",
                ("%BLOCK KPOINTS_LIST", "KPOINT_MP_GRID"),
            ),
        ],
        ids=[
            "switch_to_project_grid",
            "switch_to_supercell_rescaled_project_grid",
            "switch_to_custom_grid",
            "switch_to_spacing",
        ],
    )
    def test_relaxation_row_explicitly_switching_from_kpoints_list_drops_list_cleanly(
        self,
        qapp,
        monkeypatch: pytest.MonkeyPatch,
        supercell_matrix,
        target_choice: str,
        target_value: object,
        expected_cell_token: str,
        absent_tokens: tuple[str, ...],
    ) -> None:
        lattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
        widget = PristineRelaxationWidget()
        try:
            widget.set_host_lattice(lattice)
            widget.set_project_defaults(
                cutoff_energy=600.0,
                kpoint_grid=(4, 4, 4),
                kpoint_reference_lattice=lattice,
                xc_functional="PBE",
            )
            widget._add_row()
            row_id = widget._row_id_at(0)
            assert row_id is not None
            if supercell_matrix is not None:
                widget._supercells.matrices[row_id] = supercell_matrix
            widget._row_parameter_values[row_id] = {"kpoints_list": _gamma_kpoints_list()}
            widget._row_added_advanced[row_id] = {"kpoints_list"}

            seen: dict[str, bool] = {}

            def _switch(dialog: ParameterDialog) -> int:
                list_row = dialog._rows.get("kpoints_list")
                seen["list_checked"] = bool(
                    list_row is not None
                    and list_row.radio is not None
                    and list_row.radio.isChecked()
                )
                target_row = dialog._rows.get(target_choice)
                if (
                    target_row is not None
                    and target_row.radio is not None
                    and target_row.editor is not None
                ):
                    target_row.radio.setChecked(True)
                    if target_value is not None:
                        target_row.editor.set_value(target_value)
                return int(QDialog.DialogCode.Accepted)

            monkeypatch.setattr(ParameterDialog, "exec", _switch)
            configure_button = widget._table.cellWidget(0, widget._CONFIGURE_COLUMN)
            assert isinstance(configure_button, QPushButton)
            click_button(configure_button)

            assert seen == {"list_checked": True}

            stored = widget._row_parameter_values[row_id]
            assert "kpoints_list" not in stored
            if target_value is None:
                # Switching back to the adopted project grid strips it to implicit default.
                assert "kpoint_mp_grid" not in stored
            else:
                assert stored[target_choice] == target_value

            cell_text = _render_pristine_cells(
                widget, project_kpoint_grid=(4, 4, 4), lattice=lattice
            )["relax_1"]
            assert expected_cell_token in cell_text
            for token in absent_tokens:
                assert token not in cell_text

            # Re-opening and accepting unchanged keeps the new choice.
            monkeypatch.setattr(
                ParameterDialog, "exec", lambda _dialog: int(QDialog.DialogCode.Accepted)
            )
            click_button(configure_button)
            cell_after_reopen = _render_pristine_cells(
                widget, project_kpoint_grid=(4, 4, 4), lattice=lattice
            )["relax_1"]
            assert cell_after_reopen == cell_text
        finally:
            widget.close()

    @pytest.mark.parametrize("action", ["reset", "remove"], ids=["reset_row", "remove_advanced"])
    def test_relaxation_row_reset_or_remove_kpoints_list_restores_project_grid(
        self, qapp, monkeypatch: pytest.MonkeyPatch, action: str
    ) -> None:
        from PySide6.QtWidgets import QAbstractButton
        from tests.support.qt import find_control

        lattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
        widget = PristineRelaxationWidget()
        try:
            widget.set_host_lattice(lattice)
            widget.set_project_defaults(
                cutoff_energy=600.0,
                kpoint_grid=(4, 4, 4),
                kpoint_reference_lattice=lattice,
                xc_functional="PBE",
            )
            widget._add_row()
            row_id = widget._row_id_at(0)
            assert row_id is not None
            widget._row_parameter_values[row_id] = {"kpoints_list": _gamma_kpoints_list()}
            widget._row_added_advanced[row_id] = {"kpoints_list"}

            def _act(dialog: ParameterDialog) -> int:
                if action == "reset":
                    dialog._reset_buttons["kpoint_mp_grid"].click()
                else:
                    find_control(dialog, "Remove K-points list", QAbstractButton).click()
                return int(QDialog.DialogCode.Accepted)

            monkeypatch.setattr(ParameterDialog, "exec", _act)
            configure_button = widget._table.cellWidget(0, widget._CONFIGURE_COLUMN)
            assert isinstance(configure_button, QPushButton)
            click_button(configure_button)

            stored = widget._row_parameter_values[row_id]
            assert "kpoints_list" not in stored
            assert "kpoint_mp_grid" not in stored
            if action == "remove":
                assert "kpoints_list" not in widget._row_added_advanced[row_id]

            cell_text = _render_pristine_cells(
                widget, project_kpoint_grid=(4, 4, 4), lattice=lattice
            )["relax_1"]
            assert "KPOINT_MP_GRID 4 4 4" in cell_text
            assert "%BLOCK KPOINTS_LIST" not in cell_text
            assert "KPOINT_MP_SPACING" not in cell_text
        finally:
            widget.close()

    def test_relaxation_multi_row_explicitly_switching_mixed_kpoints_replaces_kpoints_list(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        lattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
        widget = PristineRelaxationWidget()
        try:
            widget.set_host_lattice(lattice)
            widget.set_project_defaults(
                cutoff_energy=600.0,
                kpoint_grid=(4, 4, 4),
                kpoint_reference_lattice=lattice,
                xc_functional="PBE",
            )
            widget._add_row()
            widget._add_row()
            row1 = widget._row_id_at(0)
            row2 = widget._row_id_at(1)
            assert row1 is not None and row2 is not None
            widget._row_parameter_values[row1] = {"kpoints_list": _gamma_kpoints_list()}
            widget._row_added_advanced[row1] = {"kpoints_list"}
            widget._row_parameter_values[row2] = {}
            select_table_rows(widget._table, [0, 1])

            def _switch_to_spacing(dialog: ParameterDialog) -> int:
                spacing_row = dialog._rows.get("kpoint_mp_spacing")
                if (
                    spacing_row is not None
                    and spacing_row.radio is not None
                    and spacing_row.editor is not None
                ):
                    spacing_row.radio.setChecked(True)
                    spacing_row.editor.set_value(ValueWithUnit(0.05, "1/ang"))
                return int(QDialog.DialogCode.Accepted)

            monkeypatch.setattr(ParameterDialog, "exec", _switch_to_spacing)
            widget._batch_configure_button.click()

            for row_id in (row1, row2):
                stored = widget._row_parameter_values[row_id]
                assert "kpoints_list" not in stored
                assert "kpoint_mp_grid" not in stored
                assert stored["kpoint_mp_spacing"] == ValueWithUnit(0.05, "1/ang")

            cells = _render_pristine_cells(widget, project_kpoint_grid=(4, 4, 4), lattice=lattice)
            for label in ("relax_1", "relax_2"):
                assert "KPOINT_MP_SPACING" in cells[label]
                assert "%BLOCK KPOINTS_LIST" not in cells[label]
                assert "KPOINT_MP_GRID" not in cells[label]
        finally:
            widget.close()

    @pytest.mark.parametrize("same_list", [True, False], ids=["shared_list", "distinct_lists"])
    def test_relaxation_multi_row_remove_kpoints_list_restores_per_row_grids(
        self, qapp, monkeypatch: pytest.MonkeyPatch, same_list: bool
    ) -> None:
        from PySide6.QtWidgets import QAbstractButton
        from tests.support.qt import find_control

        lattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
        widget = PristineRelaxationWidget()
        try:
            widget.set_host_lattice(lattice)
            widget.set_project_defaults(
                cutoff_energy=600.0,
                kpoint_grid=(6, 6, 6),
                kpoint_reference_lattice=lattice,
                xc_functional="PBE",
            )
            widget.set_supercell_options(
                [{"label": "2x2x2", "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]]}]
            )
            widget._add_row()
            widget._add_row()
            combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
            assert combo is not None
            combo.setCurrentIndex(combo.findText("2x2x2"))
            row1 = widget._row_id_at(0)
            row2 = widget._row_id_at(1)
            assert row1 is not None and row2 is not None
            widget._row_parameter_values[row1] = {"kpoints_list": _gamma_kpoints_list()}
            widget._row_added_advanced[row1] = {"kpoints_list"}
            widget._row_parameter_values[row2] = {
                "kpoints_list": _gamma_kpoints_list() if same_list else _two_point_kpoints_list()
            }
            widget._row_added_advanced[row2] = {"kpoints_list"}
            select_table_rows(widget._table, [0, 1])

            seen: dict[str, object] = {}

            def _remove_list(dialog: ParameterDialog) -> int:
                list_row = dialog._rows.get("kpoints_list")
                seen["list_checked_on_open"] = bool(
                    list_row is not None
                    and list_row.radio is not None
                    and list_row.radio.isChecked()
                )
                find_control(dialog, "Remove K-points list", QAbstractButton).click()
                grid_row = dialog._rows.get("kpoint_mp_grid")
                spacing_row = dialog._rows.get("kpoint_mp_spacing")
                seen["grid_checked_after_remove"] = bool(
                    grid_row is not None
                    and grid_row.radio is not None
                    and grid_row.radio.isChecked()
                )
                seen["spacing_checked_after_remove"] = bool(
                    spacing_row is not None
                    and spacing_row.radio is not None
                    and spacing_row.radio.isChecked()
                )
                return int(QDialog.DialogCode.Accepted)

            monkeypatch.setattr(ParameterDialog, "exec", _remove_list)
            widget._batch_configure_button.click()

            assert seen["list_checked_on_open"] is True
            assert seen["grid_checked_after_remove"] is False
            assert seen["spacing_checked_after_remove"] is False

            for row_id in (row1, row2):
                stored = widget._row_parameter_values[row_id]
                assert "kpoints_list" not in stored
                assert "kpoint_mp_grid" not in stored
                assert "kpoint_mp_spacing" not in stored
                assert "kpoints_list" not in widget._row_added_advanced[row_id]

            cells = _render_pristine_cells(widget, project_kpoint_grid=(6, 6, 6), lattice=lattice)
            assert "KPOINT_MP_GRID 3 3 3" in cells["relax_1"]
            assert "%BLOCK KPOINTS_LIST" not in cells["relax_1"]
            assert "KPOINT_MP_SPACING" not in cells["relax_1"]
            assert "KPOINT_MP_GRID 6 6 6" in cells["relax_2"]
            assert "%BLOCK KPOINTS_LIST" not in cells["relax_2"]
            assert "KPOINT_MP_SPACING" not in cells["relax_2"]
        finally:
            widget.close()

    def test_relaxation_multi_row_distinct_kpoints_lists_switch_to_grid_uses_project_grid(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        lattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
        widget = PristineRelaxationWidget()
        try:
            widget.set_host_lattice(lattice)
            widget.set_project_defaults(
                cutoff_energy=600.0,
                kpoint_grid=(6, 6, 6),
                kpoint_reference_lattice=lattice,
                xc_functional="PBE",
            )
            widget._add_row()
            widget._add_row()
            row1 = widget._row_id_at(0)
            row2 = widget._row_id_at(1)
            assert row1 is not None and row2 is not None
            list_a = _gamma_kpoints_list()
            list_b = _two_point_kpoints_list()
            widget._row_parameter_values[row1] = {"kpoints_list": list_a}
            widget._row_added_advanced[row1] = {"kpoints_list"}
            widget._row_parameter_values[row2] = {"kpoints_list": list_b}
            widget._row_added_advanced[row2] = {"kpoints_list"}
            select_table_rows(widget._table, [0, 1])

            # Accepting unchanged keeps each row's distinct kpoints_list even when
            # the inactive grid editor is pre-filled with the adopted 6x6x6 grid.
            seen_unchanged: dict[str, object] = {}

            def _accept_unchanged(dialog: ParameterDialog) -> int:
                list_row = dialog._rows.get("kpoints_list")
                grid_row = dialog._rows.get("kpoint_mp_grid")
                seen_unchanged["list_checked"] = bool(
                    list_row is not None
                    and list_row.radio is not None
                    and list_row.radio.isChecked()
                )
                seen_unchanged["list_mixed"] = (
                    "kpoints_list" in dialog._mixed_markers
                    and not dialog._mixed_markers["kpoints_list"].isHidden()
                )
                seen_unchanged["grid_checked"] = bool(
                    grid_row is not None
                    and grid_row.radio is not None
                    and grid_row.radio.isChecked()
                )
                seen_unchanged["grid_seed"] = (
                    None if grid_row is None or grid_row.editor is None else grid_row.editor.value()
                )
                return int(QDialog.DialogCode.Accepted)

            monkeypatch.setattr(ParameterDialog, "exec", _accept_unchanged)
            widget._batch_configure_button.click()

            assert seen_unchanged == {
                "list_checked": True,
                "list_mixed": True,
                "grid_checked": False,
                "grid_seed": (6, 6, 6),
            }
            assert widget._row_parameter_values[row1]["kpoints_list"] == list_a
            assert widget._row_parameter_values[row2]["kpoints_list"] == list_b

            # Switching to K-point MP grid without editing its value applies the
            # adopted 6x6x6 project grid (not the 4x4x4 schema default).
            def _switch_to_grid(dialog: ParameterDialog) -> int:
                grid_row = dialog._rows.get("kpoint_mp_grid")
                if grid_row is not None and grid_row.radio is not None:
                    grid_row.radio.setChecked(True)
                return int(QDialog.DialogCode.Accepted)

            monkeypatch.setattr(ParameterDialog, "exec", _switch_to_grid)
            widget._batch_configure_button.click()

            for row_id in (row1, row2):
                stored = widget._row_parameter_values[row_id]
                assert "kpoints_list" not in stored
                assert "kpoint_mp_spacing" not in stored
                assert "kpoint_mp_grid" not in stored

            cells = _render_pristine_cells(widget, project_kpoint_grid=(6, 6, 6), lattice=lattice)
            for label in ("relax_1", "relax_2"):
                assert "KPOINT_MP_GRID 6 6 6" in cells[label]
                assert "%BLOCK KPOINTS_LIST" not in cells[label]
                assert "KPOINT_MP_SPACING" not in cells[label]
        finally:
            widget.close()
