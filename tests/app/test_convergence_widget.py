"""Tests for cutoff convergence configuration widget."""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import pytest
from PySide6.QtCore import QItemSelectionModel, QSize, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QGroupBox,
    QLabel,
    QPushButton,
    QTableWidget,
    QToolButton,
    QWidget,
)

import mufinder.app.convergence_widget as convergence_widget_module
import mufinder.app.sweep_convergence_widget as sweep_widget_module
from mufinder.app import selection_snapshot
from tests.support.qt import (
    answer_next_message_box,
    click_button,
    open_and_take_focus,
    pump_until,
    select_table_rows,
)
from tests.support.job_tables import table_row_control
from tests.support.parameter_dialogs import (
    DialogIntro,
    check_dialog_names_rows,
    record_parameter_dialog_intros,
)
from tests.support.row_configure import check_row_configure_targets
from tests.support.row_menu import (
    ENDED_ROW_STATUSES,
    assert_offers_no_reset,
    install_fake_menu,
    open_row_menu,
    trigger,
)
from mufinder.app import workflow_table_utils
from mufinder.app.convergence_types import (
    ConvergenceConfig,
    SweepPointRunState,
    SweepTab,
    sweep_point_params,
)
from mufinder.app.convergence_widget import CutoffConvergenceWidget, CutoffRangeDialog
from mufinder.app.kpoint_convergence_widget import KPointConvergenceWidget
from mufinder.app.param_dialog import ParameterDialog
from mufinder.app.sweep_convergence_widget import SweepConvergenceWidget
from mufinder.app.theme import THEME_DARK, THEME_LIGHT, apply_theme, status_brush


def _table_values(widget: CutoffConvergenceWidget) -> list[float]:
    values: list[float] = []
    for row in range(widget._table.rowCount()):
        item = widget._table.item(row, widget._KEY_COLUMN)
        if item is not None:
            values.append(float(item.text()))
    return values


# The size of a page inside the main window at its default size on a 1280 x 864 desktop.
_DEFAULT_PAGE_SIZE = QSize(964, 677)
_SWEEP_WIDGETS = (CutoffConvergenceWidget, KPointConvergenceWidget)


def _show_at_default_page_size(widget: SweepConvergenceWidget, qapp) -> None:
    widget.resize(_DEFAULT_PAGE_SIZE)
    widget.show()
    qapp.processEvents()


def _on_same_row(first: QWidget, second: QWidget) -> bool:
    """Whether two widgets share a row; layouts round the centring of unequal heights."""

    first_centre = first.mapToGlobal(first.rect().center()).y()
    second_centre = second.mapToGlobal(second.rect().center()).y()
    return abs(first_centre - second_centre) <= 1


@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_simulation_cell_is_one_row_without_a_group_or_unit_cell_button(
    qapp, widget_type: type[SweepConvergenceWidget]
) -> None:
    widget = widget_type()
    _show_at_default_page_size(widget, qapp)

    label = next(item for item in widget.findChildren(QLabel) if item.text() == "Simulation cell")

    assert label.buddy() is widget._simulation_cell_combo
    assert _on_same_row(label, widget._simulation_cell_combo)
    assert _on_same_row(widget._simulation_cell_create_button, widget._simulation_cell_combo)
    assert label.x() < widget._simulation_cell_combo.x() < widget._simulation_cell_create_button.x()
    assert "Simulation Cell" not in {group.title() for group in widget.findChildren(QGroupBox)}
    assert "Use Unit Cell" not in {button.text() for button in widget.findChildren(QPushButton)}
    assert "Using single unit cell." not in {item.text() for item in widget.findChildren(QLabel)}


@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_simulation_cell_combo_keeps_the_summary_as_its_tooltip(
    qapp, widget_type: type[SweepConvergenceWidget]
) -> None:
    widget = widget_type()
    unavailable = "Using single unit cell: the saved supercell was not available."

    widget.set_simulation_cell_options(
        summary=unavailable, assets=[], selected_structure_id=None, enabled=True
    )

    assert widget._simulation_cell_combo.toolTip() == unavailable
    assert widget._simulation_cell_combo.currentText() == "Single unit cell"
    assert widget._simulation_cell_combo.isEnabled()
    assert widget._simulation_cell_create_button.isEnabled()

    no_host = "Load a host structure to choose a simulation cell."
    widget.set_simulation_cell_options(
        summary=no_host, assets=[], selected_structure_id=None, enabled=False
    )

    assert widget._simulation_cell_combo.toolTip() == no_host
    assert not widget._simulation_cell_combo.isEnabled()
    assert not widget._simulation_cell_create_button.isEnabled()


_FALLBACK = "Using single unit cell: the saved supercell was not available."


def _set_fallback(widget: SweepConvergenceWidget, warning: str) -> None:
    widget.set_simulation_cell_options(
        summary="Using single unit cell.",
        assets=[],
        selected_structure_id=None,
        enabled=True,
        fallback_warning=warning,
    )


@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_fallback_warning_shows_one_line_under_the_row_and_clearing_it_hides_it(
    qapp, widget_type: type[SweepConvergenceWidget]
) -> None:
    widget = widget_type()
    _show_at_default_page_size(widget, qapp)
    normal_table_height = widget._table.height()
    normal_minimum = widget.minimumSizeHint().height()
    assert widget._simulation_cell_warning.isHidden()

    _set_fallback(widget, _FALLBACK)
    qapp.processEvents()

    warning = widget._simulation_cell_warning
    assert warning.isVisible()
    assert warning.text() == _FALLBACK
    assert warning.y() > widget._simulation_cell_combo.geometry().bottom()
    assert (
        warning.geometry().bottom()
        < widget._table.mapTo(widget, widget._table.rect().topLeft()).y()
    )
    assert widget.minimumSizeHint().height() <= _DEFAULT_PAGE_SIZE.height()

    _set_fallback(widget, "")
    qapp.processEvents()

    assert warning.isHidden()
    assert widget._table.height() == normal_table_height
    assert widget.minimumSizeHint().height() == normal_minimum


@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_choosing_single_unit_cell_again_accepts_the_fallback(
    qapp, widget_type: type[SweepConvergenceWidget]
) -> None:
    widget = widget_type()
    accepted: list[bool] = []
    widget.simulation_cell_use_unit_cell_requested.connect(lambda: accepted.append(True))

    _set_fallback(widget, "")
    widget._simulation_cell_combo.activated.emit(0)
    assert accepted == []

    _set_fallback(widget, _FALLBACK)
    widget._simulation_cell_combo.activated.emit(0)
    assert accepted == [True]


@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_long_supercell_name_does_not_widen_the_page(
    qapp, widget_type: type[SweepConvergenceWidget]
) -> None:
    widget = widget_type()
    base_width = widget.minimumSizeHint().width()

    widget.set_simulation_cell_options(
        summary="Using saved supercell",
        assets=[{"structure_id": "abc", "label": "a very long supercell name " * 8}],
        selected_structure_id="abc",
        enabled=True,
    )

    assert widget.minimumSizeHint().width() == base_width


@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_long_supercell_name_elides_visibly_with_the_full_name_in_tooltips(
    qapp, widget_type: type[SweepConvergenceWidget]
) -> None:
    widget = widget_type()
    _show_at_default_page_size(widget, qapp)
    combo = widget._simulation_cell_combo
    _set_fallback(widget, "")
    assert combo.displayed_text() == combo.currentText() == "Single unit cell"

    long_name = "a very long supercell name for checking elision " * 3
    widget.set_simulation_cell_options(
        summary=f"Using saved supercell: {long_name}",
        assets=[{"structure_id": "abc", "label": long_name}],
        selected_structure_id="abc",
        enabled=True,
    )
    qapp.processEvents()

    shown = combo.displayed_text()
    assert combo.currentText() == long_name.strip()
    assert shown.endswith("\N{HORIZONTAL ELLIPSIS}")
    assert combo.fontMetrics().horizontalAdvance(shown) < combo.width()
    assert long_name.strip() in combo.toolTip()
    assert combo.itemData(1, Qt.ItemDataRole.ToolTipRole) == long_name.strip()


@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_examine_button_shares_the_table_controls_row(
    qapp, widget_type: type[SweepConvergenceWidget]
) -> None:
    widget = widget_type()
    _show_at_default_page_size(widget, qapp)

    assert _on_same_row(widget._examine_button, widget._add_button)
    assert widget._examine_button.x() > widget._batch_configure_button.x()
    assert widget._examine_button.geometry().right() <= widget._sweep_tabs.geometry().right()


@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_sweep_page_fits_the_default_page_and_the_table_takes_the_spare_height(
    qapp, widget_type: type[SweepConvergenceWidget]
) -> None:
    widget = widget_type()
    # The longest state of the page: the cell's warning line shown and a
    # selection in the controls row.
    widget._simulation_cell_warning.setText(
        "Using single unit cell: the saved supercell was not available."
    )
    widget._simulation_cell_warning.show()
    widget._selection_count_label.setText("12 selected")

    minimum = widget.minimumSizeHint()
    assert minimum.height() <= _DEFAULT_PAGE_SIZE.height()
    assert minimum.width() <= _DEFAULT_PAGE_SIZE.width()

    _show_at_default_page_size(widget, qapp)
    default_table_height = widget._table.height()

    widget.resize(_DEFAULT_PAGE_SIZE.width(), minimum.height())
    qapp.processEvents()

    # Everything the page loses comes out of the table.
    assert widget._table.height() == default_table_height - (
        _DEFAULT_PAGE_SIZE.height() - minimum.height()
    )


def test_cutoff_range_dialog_validates_and_returns_values(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    dialog = CutoffRangeDialog({"start": 300.0, "stop": 360.0, "step": 30.0})
    warnings: list[str] = []
    monkeypatch.setattr(
        convergence_widget_module.QMessageBox,
        "warning",
        lambda _parent, title, _message: warnings.append(title),
    )

    monkeypatch.setattr(dialog._step, "value", lambda: 0.0)
    dialog._accept_if_valid()
    assert warnings[-1] == "Invalid range"

    monkeypatch.setattr(dialog._step, "value", lambda: 30.0)
    dialog._start.setValue(400.0)
    dialog._stop.setValue(300.0)
    dialog._accept_if_valid()
    assert warnings[-1] == "Invalid range"

    dialog._start.setValue(300.0)
    dialog._stop.setValue(360.0)
    dialog._accept_if_valid()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.values() == (300.0, 330.0, 360.0)


def test_cutoff_range_dialog_has_no_replace_box(qapp) -> None:
    dialog = CutoffRangeDialog({"start": 300.0, "stop": 360.0, "step": 30.0})

    assert dialog.findChildren(QCheckBox) == []


@pytest.mark.parametrize(
    ("listed", "expected"),
    [
        ((), "Adds 3 cutoffs."),
        ((200.0, 330.0), "Adds 2 cutoffs; 1 is already listed."),
        ((300.0, 330.0), "Adds 1 cutoff; 2 are already listed."),
        ((300.0, 330.0, 360.0, 400.0), "Adds nothing: 3 cutoffs are already listed."),
    ],
)
def test_cutoff_range_dialog_counts_new_and_listed_cutoffs(qapp, listed, expected) -> None:
    dialog = CutoffRangeDialog({"start": 300.0, "stop": 360.0, "step": 30.0}, listed=listed)

    assert dialog._count.text() == expected
    assert dialog._count.accessibleName() == expected


def test_cutoff_range_dialog_count_follows_the_fields(qapp) -> None:
    dialog = CutoffRangeDialog({"start": 300.0, "stop": 360.0, "step": 30.0}, listed=(300.0,))

    dialog._stop.setText("300")
    assert dialog._count.text() == "Adds nothing: 1 cutoff is already listed."

    dialog._stop.setText("420")
    assert dialog._count.text() == "Adds 4 cutoffs; 1 is already listed."

    dialog._stop.setText("200")
    assert dialog._count.text() == "Stop must be greater than or equal to start."
    assert dialog._count.accessibleName() == dialog._count.text()


def test_convergence_widget_generator_counts_the_listed_cutoffs(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(400.0)
    counts: list[str] = []

    def _exec(dialog) -> QDialog.DialogCode:
        counts.append(dialog._count.text())
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(convergence_widget_module.CutoffRangeDialog, "exec", _exec)

    widget._generate_button.click()

    # The default range is 300 to 1400 eV in steps of 100 eV.
    assert counts == ["Adds 11 cutoffs; 1 is already listed."]
    assert _table_values(widget) == [400.0]


def test_a_saved_replace_existing_flag_is_ignored_and_not_written_back(qapp) -> None:
    widget = CutoffConvergenceWidget()

    widget.set_form_state(
        {"range": {"start": 280.0, "stop": 340.0, "step": 20.0, "replace_existing": True}}
    )

    assert widget.collect_state()["range"] == {"start": 280.0, "stop": 340.0, "step": 20.0}
    assert CutoffRangeDialog(widget._range_state).defaults_state() == widget._range_state


def test_add_cutoff_proposes_the_highest_cutoff_plus_its_step(qapp) -> None:
    widget = CutoffConvergenceWidget()
    # Saved out of order, so the highest cutoff is not the last row.
    widget.set_form_state({"cutoff_energies": [500.0, 300.0]})

    widget._add_button.click()

    assert _table_values(widget) == [300.0, 500.0, 520.0]


@pytest.mark.parametrize("text", ["nan", "inf", "-inf"])
def test_a_non_finite_cutoff_is_not_a_cutoff(qapp, text: str) -> None:
    widget = CutoffConvergenceWidget()
    widget.set_form_state({"cutoff_energies": [400.0, 300.0]})
    widget._table.item(0, widget._KEY_COLUMN).setText(text)

    widget._add_button.click()

    keys = [widget._table.item(row, widget._KEY_COLUMN).text() for row in range(3)]
    assert keys == ["300", "320", text]
    assert widget._collect_keys(strict=False) == (300.0, 320.0)


def test_a_generator_counts_a_cutoff_typed_with_more_digits_as_listed(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = CutoffConvergenceWidget()
    widget.set_form_state({"cutoff_energies": [300.0]})
    widget._table.item(0, widget._KEY_COLUMN).setText("300.123456")
    counts: list[str] = []

    def _exec(dialog) -> QDialog.DialogCode:
        dialog._start.setText("300.123456")
        dialog._stop.setText("300.123456")
        counts.append(dialog._count.text())
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(convergence_widget_module.CutoffRangeDialog, "exec", _exec)
    monkeypatch.setattr(convergence_widget_module.QMessageBox, "warning", lambda *_a: None)

    widget._open_generator_dialog()

    assert counts == ["Adds nothing: 1 cutoff is already listed."]
    assert widget._table.rowCount() == 1


def test_a_generator_that_adds_nothing_leaves_the_rows_alone_and_saves_its_values(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = CutoffConvergenceWidget()
    widget.set_form_state({"cutoff_energies": [300.0, 400.0, 500.0]})
    widget._table.item(0, widget._KEY_COLUMN).setText("900")
    states: list[dict] = []
    widget.form_state_changed.connect(states.append)
    monkeypatch.setattr(widget, "generate_keys", lambda: (400.0, 500.0, 900.0))

    widget._generate_button.click()

    assert _table_values(widget) == [900.0, 400.0, 500.0]
    assert [state["cutoff_energies"] for state in states] == [[900.0, 400.0, 500.0]]


def test_convergence_widget_range_defaults_match_cutoff_policy(qapp) -> None:
    widget = CutoffConvergenceWidget()
    dialog = CutoffRangeDialog(widget._range_state)

    assert widget._range_state == {"start": 300.0, "stop": 1400.0, "step": 100.0}
    assert dialog.defaults_state() == widget._range_state


def test_convergence_widget_generates_range_from_dialog(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row()
    widget._table.item(0, widget._KEY_COLUMN).setText("280")

    monkeypatch.setattr(
        convergence_widget_module.CutoffRangeDialog,
        "exec",
        lambda _self: QDialog.DialogCode.Accepted,
    )
    monkeypatch.setattr(
        convergence_widget_module.CutoffRangeDialog,
        "values",
        lambda _self: (300.0, 330.0, 360.0),
    )

    widget._open_generator_dialog()

    assert _table_values(widget) == [280.0, 300.0, 330.0, 360.0]


def test_convergence_widget_uses_cutoff_standard_defaults(qapp) -> None:
    widget = CutoffConvergenceWidget()

    assert widget.shown_sweep_name() == "Sweep 1"
    assert widget._default_params["task"] == "SINGLEPOINT"
    assert widget._default_params["xc_functional"] == "LDA"
    assert widget._default_params["elec_energy_tol"].value == 1e-6
    assert widget._default_params["max_scf_cycles"] == 100
    assert widget._default_params["metals_method"] == "DM"
    assert "spin_polarized" not in widget._default_params
    assert widget._default_params["symmetry_generate"] is True
    assert "continuation" not in widget._default_params


def test_convergence_widget_state_roundtrip_uses_per_cutoff_rows(qapp) -> None:
    widget = CutoffConvergenceWidget()
    state = {
        "name_prefix": "conv",
        "range": {"start": 280.0, "stop": 340.0, "step": 20.0},
        "cutoff_energies": [280.0, 300.0, 320.0],
        "cutoff_parameter_rows": [
            {
                "cutoff": 320.0,
                "params": {"task": "SINGLEPOINT", "max_scf_cycles": 120},
                "added_advanced": ["basis_precision"],
            }
        ],
    }

    widget.set_form_state(state)
    collected = widget.collect_state()

    assert collected["mode"] == "manual"
    assert collected["name_prefix"] == "conv"
    assert collected["range"] == {"start": 280.0, "stop": 340.0, "step": 20.0}
    assert collected["cutoff_energies"] == [280.0, 300.0, 320.0]
    assert collected["cutoff_parameter_rows"] == [
        {
            "cutoff": 320.0,
            "params": {"task": "SINGLEPOINT", "max_scf_cycles": 120},
            "added_advanced": ["basis_precision"],
        }
    ]


def test_convergence_widget_simulation_cell_selector_emits_selection_signals(qapp) -> None:
    widget = CutoffConvergenceWidget()
    selected: list[str] = []
    reset_requested: list[bool] = []
    widget.simulation_cell_selection_requested.connect(
        lambda payload: selected.append(str(payload))
    )
    widget.simulation_cell_use_unit_cell_requested.connect(lambda: reset_requested.append(True))

    widget.set_simulation_cell_options(
        summary="Using saved supercell: convergence_cutoff 2x2x1",
        assets=[
            {
                "structure_id": "11111111-1111-1111-1111-111111111111",
                "label": "convergence_cutoff 2x2x1",
            }
        ],
        selected_structure_id=None,
        enabled=True,
    )

    widget._simulation_cell_combo.setCurrentIndex(1)
    widget._simulation_cell_combo.setCurrentIndex(0)

    assert selected == ["11111111-1111-1111-1111-111111111111"]
    assert reset_requested == [True]


def test_convergence_widget_restores_cutoffs_from_parameter_rows_when_list_missing(qapp) -> None:
    widget = CutoffConvergenceWidget()
    state = {
        "name_prefix": "conv",
        "cutoff_energies": [],
        "cutoff_parameter_rows": [
            {
                "cutoff": 300.0,
                "params": {"task": "SINGLEPOINT", "max_scf_cycles": 80},
                "added_advanced": [],
            },
            {
                "cutoff": 360.0,
                "params": {"task": "SINGLEPOINT", "max_scf_cycles": 90},
                "added_advanced": [],
            },
        ],
    }

    widget.set_form_state(state)

    assert _table_values(widget) == [300.0, 360.0]
    assert widget._parameter_values[300.0]["max_scf_cycles"] == 80
    assert widget._parameter_values[360.0]["max_scf_cycles"] == 90


def test_convergence_widget_restores_legacy_shared_and_override_state(qapp) -> None:
    widget = CutoffConvergenceWidget()
    state = {
        "name_prefix": "conv",
        "cutoff_energies": [280.0, 300.0, 320.0],
        "shared_params": {"task": "SINGLEPOINT", "max_scf_cycles": 70},
        "shared_added_advanced": ["basis_precision"],
        "overrides": [
            {
                "cutoffs": [320.0],
                "params": {"max_scf_cycles": 120},
            }
        ],
    }

    widget.set_form_state(state)

    assert widget._effective_params_for_key(280.0)["max_scf_cycles"] == 70
    assert widget._effective_params_for_key(320.0)["max_scf_cycles"] == 120
    assert widget._added_advanced[320.0] == {"basis_precision", "max_scf_cycles"}


def test_convergence_widget_configure_button_reopens_after_first_use(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test: the per-row Configure button must stay
    clickable after being used once, regardless of whether the dialog was
    accepted or dismissed."""
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)

    exec_calls: list[int] = []

    def fake_exec(_self) -> int:
        exec_calls.append(1)
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(ParameterDialog, "exec", fake_exec)

    configure_button = widget._table.cellWidget(0, widget._CONFIGURE_COLUMN)
    assert isinstance(configure_button, QPushButton)

    configure_button.click()
    assert len(exec_calls) == 1

    configure_button.click()
    assert len(exec_calls) == 2, "Configure button stopped opening the dialog after first use"


def test_convergence_widget_single_cutoff_parameter_dialog_updates_row(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)

    monkeypatch.setattr(
        ParameterDialog,
        "exec",
        lambda _self: QDialog.DialogCode.Accepted,
    )
    monkeypatch.setattr(
        ParameterDialog,
        "collect_values",
        lambda _self: {"task": "SINGLEPOINT", "max_scf_cycles": 99},
    )
    monkeypatch.setattr(
        ParameterDialog,
        "advanced_names",
        lambda _self: ("basis_precision",),
    )

    widget._open_parameter_dialog((300.0,))

    assert widget._parameter_values[300.0]["max_scf_cycles"] == 99
    assert widget._added_advanced[300.0] == {"basis_precision"}
    configure_button = widget._table.cellWidget(0, widget._CONFIGURE_COLUMN)
    assert isinstance(configure_button, QPushButton)
    assert configure_button.text() == "Configured…"


def test_convergence_widget_queued_cutoff_parameter_dialog_is_read_only(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget._parameter_values[300.0] = {"max_scf_cycles": 50}
    widget.set_runtime_states({300.0: SweepPointRunState(status="queued")})

    observed: dict[str, object] = {}

    def fake_exec(dialog) -> int:
        observed["read_only"] = dialog._read_only
        observed["title"] = dialog.windowTitle()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ParameterDialog, "exec", fake_exec)
    monkeypatch.setattr(
        ParameterDialog,
        "collect_values",
        lambda _self: {"task": "SINGLEPOINT", "max_scf_cycles": 99},
    )

    widget._open_parameter_dialog((300.0,))

    assert observed == {"read_only": True, "title": "Inspect cutoff parameters"}
    assert widget._parameter_values[300.0]["max_scf_cycles"] == 50
    configure_button = widget._table.cellWidget(0, widget._CONFIGURE_COLUMN)
    assert isinstance(configure_button, QPushButton)
    assert configure_button.text() == "Configured…"


def test_convergence_widget_cancelled_cutoff_parameters_are_editable(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget._parameter_values[300.0] = {"max_scf_cycles": 50}
    widget.set_runtime_states({300.0: SweepPointRunState(status="cancelled")})

    observed: dict[str, object] = {}

    def fake_exec(dialog) -> int:
        observed["read_only"] = dialog._read_only
        observed["title"] = dialog.windowTitle()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ParameterDialog, "exec", fake_exec)
    monkeypatch.setattr(
        ParameterDialog,
        "collect_values",
        lambda _self: {"task": "SINGLEPOINT", "max_scf_cycles": 99},
    )

    widget._open_parameter_dialog((300.0,))

    assert observed == {"read_only": False, "title": "Configure cutoff parameters"}
    assert widget._parameter_values[300.0]["max_scf_cycles"] == 99


def test_convergence_widget_batch_configure_selected_cutoffs(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget._add_row(360.0)
    widget._table.selectAll()

    intros: list[str | None] = []
    original_init = ParameterDialog.__init__

    def fake_init(self, *args, **kwargs):
        intros.append(kwargs.get("intro_text"))
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(ParameterDialog, "__init__", fake_init)
    monkeypatch.setattr(
        ParameterDialog,
        "exec",
        lambda _self: QDialog.DialogCode.Accepted,
    )
    monkeypatch.setattr(
        ParameterDialog,
        "collect_values",
        lambda _self: {"task": "SINGLEPOINT", "xc_functional": "PBE"},
    )
    monkeypatch.setattr(
        ParameterDialog,
        "advanced_names",
        lambda _self: (),
    )

    widget._configure_selected()

    assert intros[-1] == "Included cutoffs: 300 eV, 360 eV"
    assert widget._parameter_values[300.0]["xc_functional"] == "PBE"
    assert widget._parameter_values[360.0]["xc_functional"] == "PBE"


def test_convergence_widget_parameter_dialog_places_kpoint_below_basis_controls(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget._added_advanced[300.0] = {"kpoint_mp_grid"}

    observed: dict[str, object] = {}

    def fake_exec(dialog) -> int:
        names = dialog._visible_names()
        observed["names"] = names
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(ParameterDialog, "exec", fake_exec)

    widget._open_parameter_dialog((300.0,))

    names = observed.get("names")
    assert isinstance(names, list)
    assert "cut_off_energy" in names
    assert "elec_energy_tol" in names
    assert "kpoint_mp_grid" in names
    assert (
        names.index("cut_off_energy")
        < names.index("elec_energy_tol")
        < names.index("kpoint_mp_grid")
    )


def test_convergence_widget_add_cutoff_fallback_on_invalid_previous(qapp) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row()
    widget._table.item(0, widget._KEY_COLUMN).setText("not-a-number")

    widget._add_row()

    # The new row starts from the first cutoff; the unreadable row sorts last.
    assert widget._table.item(0, widget._KEY_COLUMN).text() == "300"
    assert widget._table.item(1, widget._KEY_COLUMN).text() == "not-a-number"


def test_convergence_widget_updates_runtime_columns(qapp) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget._add_row(360.0)

    widget.set_runtime_states(
        {
            300.0: SweepPointRunState(status="running"),
            360.0: SweepPointRunState(status="completed", total_energy=-1234.567, max_force=0.0123),
        }
    )

    assert widget._table.item(0, widget._STATUS_COLUMN).text() == "running"
    assert (
        widget._table.item(0, widget._STATUS_COLUMN).foreground().color().name()
        == status_brush("running").color().name()
    )
    assert widget._table.item(0, widget._TOTAL_ENERGY_COLUMN).text() == ""
    assert widget._table.item(0, widget._MAX_FORCE_COLUMN).text() == ""
    assert widget._table.item(1, widget._STATUS_COLUMN).text() == "completed"
    assert (
        widget._table.item(1, widget._STATUS_COLUMN).foreground().color().name()
        == status_brush("completed").color().name()
    )
    assert widget._table.item(1, widget._TOTAL_ENERGY_COLUMN).text() == "-1234.567"
    assert widget._table.item(1, widget._MAX_FORCE_COLUMN).text() == "0.0123"


def test_convergence_widget_ready_rows_lock_cutoff_editing(qapp) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)

    cutoff_item = widget._table.item(0, widget._KEY_COLUMN)
    assert cutoff_item is not None
    assert bool(cutoff_item.flags() & Qt.ItemFlag.ItemIsEditable)

    # 'ready' state alone should not lock direct editing; lock when queued or later
    widget.set_runtime_states({300.0: SweepPointRunState(status="ready")})
    assert bool(cutoff_item.flags() & Qt.ItemFlag.ItemIsEditable)

    widget.set_runtime_states({300.0: SweepPointRunState(status="queued")})
    assert not bool(cutoff_item.flags() & Qt.ItemFlag.ItemIsEditable)


@pytest.mark.parametrize("status", ["failed", "stopped", "cancelled", "defined"])
def test_a_cutoff_whose_row_holds_a_job_that_has_not_run_is_locked_and_says_why(
    qapp, status: str
) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget._add_row(400.0)
    item = widget._table.item(0, widget._KEY_COLUMN)

    widget.set_runtime_states(
        {
            300.0: SweepPointRunState(status=status, job_id=uuid4()),
            400.0: SweepPointRunState(status="ready"),
        }
    )

    assert not item.flags() & Qt.ItemFlag.ItemIsEditable
    assert item.toolTip() == (
        "Cutoff value is locked once this row has a job.\n"
        "To change it, remove the row and add the value again."
    )
    widget._table.editItem(item)
    assert widget._table.state() != QAbstractItemView.State.EditingState
    # Its parameters stay editable, so it can run again with others.
    button = widget._table.cellWidget(0, widget._CONFIGURE_COLUMN)
    assert not button.toolTip().startswith("Inspect")
    # A row without a job stays editable.
    assert widget._table.item(1, widget._KEY_COLUMN).flags() & Qt.ItemFlag.ItemIsEditable


@pytest.mark.parametrize(
    "status", ["defined", "queued", "running", "completed", "failed", "cancelled"]
)
def test_a_row_edited_to_the_value_of_a_lower_row_with_a_job_is_the_repeat(
    qapp, status: str
) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget._add_row(800.0)
    widget.set_runtime_states({800.0: SweepPointRunState(status=status, job_id=uuid4())})

    widget._table.item(0, widget._KEY_COLUMN).setText("800")

    editable = Qt.ItemFlag.ItemIsEditable
    assert widget._table.item(1, widget._STATUS_COLUMN).text() == status
    assert not widget._table.item(1, widget._KEY_COLUMN).flags() & editable
    assert widget._table.item(0, widget._STATUS_COLUMN).text() != status
    assert widget._table.item(0, widget._KEY_COLUMN).flags() & editable
    assert widget._repeat_rows() == frozenset({0})


def test_only_the_first_row_of_an_out_of_range_value_with_a_job_is_locked(qapp) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget._add_row(400.0)
    widget.set_runtime_states({20000.0: SweepPointRunState(status="failed", job_id=uuid4())})

    widget._table.item(0, widget._KEY_COLUMN).setText("20000")
    widget._table.item(1, widget._KEY_COLUMN).setText("20000")

    editable = Qt.ItemFlag.ItemIsEditable
    assert not widget._table.item(0, widget._KEY_COLUMN).flags() & editable
    # The second row is a repeat with no job of its own, so it can be corrected.
    assert widget._table.item(1, widget._KEY_COLUMN).flags() & editable


def test_convergence_widget_runtime_columns_use_higher_precision(qapp) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)

    total_energy = -1234.56789012345
    max_force = 0.012345678901234
    widget.set_runtime_states(
        {
            300.0: SweepPointRunState(
                status="completed", total_energy=total_energy, max_force=max_force
            ),
        }
    )

    assert widget._table.item(0, widget._TOTAL_ENERGY_COLUMN).text() == f"{total_energy:.12g}"
    assert widget._table.item(0, widget._MAX_FORCE_COLUMN).text() == f"{max_force:.12g}"


def test_convergence_widget_remove_cutoff_confirms_and_reports_submitted_jobs(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget.set_runtime_states({300.0: SweepPointRunState(status="completed")})
    requested: list[object] = []
    widget.remove_cutoff_requested.connect(lambda payload: requested.append(payload))
    answers = [False, True]
    prompts: list[tuple[str, str, str, str]] = []
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda _parent, *prompt: prompts.append(prompt) or answers.pop(0),
    )

    widget._request_removals((0,))
    assert requested == []

    widget._request_removals((0,))
    assert requested == [[300.0]]
    assert prompts[1] == (
        "Remove cutoff",
        "Remove 1 cutoff?",
        "1 cutoff already has a submitted job.",
        "Remove 1 cutoff",
    )


def test_convergence_widget_remove_cutoff_running_is_announced_but_not_cancelled_here(
    qapp, confirmed_destructive_actions
) -> None:
    # The controller cancels a removed row's job once its removal goes ahead.
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget._add_row(360.0)
    widget._add_row(420.0)
    widget.set_runtime_states(
        {
            300.0: SweepPointRunState(status="running"),
            360.0: SweepPointRunState(status="completed"),
            420.0: SweepPointRunState(status="queued"),
        }
    )

    emitted: list[tuple[str, object]] = []
    widget.cancel_requested.connect(lambda keys: emitted.append(("cancel", list(keys))))
    widget.remove_cutoff_requested.connect(lambda keys: emitted.append(("remove", list(keys))))

    widget._request_removals((0, 1, 2))

    assert emitted == [("remove", [300.0, 360.0, 420.0])]
    assert confirmed_destructive_actions[0]["text"] == "Remove 3 cutoffs?"
    assert confirmed_destructive_actions[0]["detail"] == (
        "2 jobs are queued or running and will be cancelled. 1 cutoff already has a submitted job."
    )


def test_convergence_widget_declined_removal_cancels_nothing(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget.set_runtime_states({300.0: SweepPointRunState(status="running")})
    emitted: list[object] = []
    widget.cancel_requested.connect(emitted.append)
    widget.remove_cutoff_requested.connect(lambda keys: emitted.append(keys))
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: False)

    widget._request_removals((0,))

    assert emitted == []


def test_convergence_widget_remove_button_emits_removal_request(qapp) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)

    requested: list[object] = []
    widget.remove_cutoff_requested.connect(lambda payload: requested.append(payload))

    remove_button = widget._table.cellWidget(0, widget._REMOVE_COLUMN)
    assert isinstance(remove_button, QToolButton)

    widget._remove_button_clicked(remove_button)

    assert requested == [[300.0]]
    assert widget._table.rowCount() == 1


def test_convergence_widget_run_button_emits_config_and_submit_for_current_row(qapp) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget._table.setCurrentCell(0, widget._KEY_COLUMN)

    configured: list[ConvergenceConfig] = []
    submitted: list[object] = []
    widget.configure_requested.connect(lambda payload: configured.append(payload))
    widget.submit_local_requested.connect(lambda payload: submitted.append(payload))

    widget._run_local_selected()

    assert len(configured) == 1
    assert configured[0].sweep_values == (300.0,)
    assert submitted == [[300.0]]


def test_convergence_widget_cluster_run_emits_signal_for_current_row(qapp) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget._table.setCurrentCell(0, widget._KEY_COLUMN)

    configured: list[ConvergenceConfig] = []
    submitted: list[object] = []
    widget.configure_requested.connect(lambda payload: configured.append(payload))
    widget.submit_cluster_requested.connect(lambda payload: submitted.append(payload))

    widget._run_cluster_selected()

    assert len(configured) == 1
    assert configured[0].sweep_values == (300.0,)
    assert submitted == [[300.0]]


def test_convergence_widget_run_targets_selection_else_every_row(qapp) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget._add_row(360.0)

    widget._table.selectRow(1)
    assert widget._selected_or_all_keys() == (360.0,)

    # With nothing selected the run buttons read "Run All ...": the current
    # cell is not a hidden target.
    widget._table.clearSelection()
    widget._table.setCurrentCell(0, widget._KEY_COLUMN)
    widget._table.clearSelection()
    assert widget._selected_or_all_keys() == (300.0, 360.0)


def test_convergence_widget_remove_selected_or_current_cutoffs_uses_selection(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget._add_row(360.0)
    selection_model = widget._table.selectionModel()
    assert selection_model is not None
    selection_model.select(
        widget._table.model().index(0, widget._KEY_COLUMN),
        QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
    )
    selection_model.select(
        widget._table.model().index(1, widget._KEY_COLUMN),
        QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
    )

    requested_rows: list[tuple[int, ...]] = []
    monkeypatch.setattr(
        widget, "_request_removals", lambda rows: requested_rows.append(tuple(rows))
    )

    widget._remove_selected_or_current()

    assert requested_rows == [(0, 1)]


def test_convergence_widget_delete_shortcut_requests_selected_cutoff_removal(qapp) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget._add_row(360.0)
    requested: list[list[float]] = []
    widget.remove_cutoff_requested.connect(lambda cutoffs: requested.append(list(cutoffs)))

    widget._table.selectRow(1)
    widget._delete_shortcut.activated.emit()

    assert requested == [[360.0]]


def test_convergence_widget_backspace_shortcut_requests_current_cutoff_removal(qapp) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    requested: list[list[float]] = []
    widget.remove_cutoff_requested.connect(lambda cutoffs: requested.append(list(cutoffs)))

    widget._table.setCurrentCell(0, widget._KEY_COLUMN)
    widget._backspace_shortcut.activated.emit()

    assert requested == [[300.0]]


def test_convergence_widget_delete_key_requests_selected_cutoff_from_child_focus(qapp) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget._add_row(360.0)
    requested: list[list[float]] = []
    widget.remove_cutoff_requested.connect(lambda cutoffs: requested.append(list(cutoffs)))
    configure_button = widget._table.cellWidget(0, widget._CONFIGURE_COLUMN)
    assert isinstance(configure_button, QPushButton)

    widget.show()
    widget._table.selectRow(0)
    configure_button.setFocus()
    qapp.processEvents()
    QTest.keyClick(configure_button, Qt.Key.Key_Delete)

    assert requested == [[300.0]]


def test_convergence_widget_already_confirmed_removal_does_not_ask_again(
    qapp, confirmed_destructive_actions
) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget._add_row(360.0)
    requested: list[object] = []
    widget.remove_cutoff_requested.connect(lambda payload: requested.append(payload))

    widget._request_removals((0, 1), confirmed=True)

    assert requested == [[300.0, 360.0]]
    assert confirmed_destructive_actions == []


def test_convergence_widget_build_config_groups_shared_and_override_values(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget._add_row(360.0)
    widget._set_parameter_values(
        300.0,
        {"task": "SINGLEPOINT", "xc_functional": "PBE", "max_scf_cycles": 80},
        set(),
    )
    widget._set_parameter_values(
        360.0,
        {"task": "SINGLEPOINT", "xc_functional": "PBE", "max_scf_cycles": 120},
        set(),
    )

    config = widget.build_config()

    assert config is not None
    assert config.shared_params["task"] == "SINGLEPOINT"
    assert config.shared_params["xc_functional"] == "PBE"
    assert config.shared_params.get("max_scf_cycles") is None
    assert config.overrides == {
        frozenset({300.0}): {"max_scf_cycles": 80},
        frozenset({360.0}): {"max_scf_cycles": 120},
    }


def test_convergence_widget_build_config_warning_paths(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = CutoffConvergenceWidget()
    warnings: list[str] = []
    monkeypatch.setattr(
        convergence_widget_module.QMessageBox,
        "warning",
        lambda _parent, title, _message: warnings.append(title),
    )

    widget._add_row()
    widget._table.item(0, widget._KEY_COLUMN).setText("abc")
    assert widget.build_config() is None
    assert warnings[-1] == "Invalid cutoff list"

    widget._table.setRowCount(0)
    assert widget.build_config() is None
    assert warnings[-1] == "No cutoffs"

    widget._add_row()
    widget._add_row()
    widget._table.item(0, widget._KEY_COLUMN).setText("300")
    widget._table.item(1, widget._KEY_COLUMN).setText("300")
    assert widget.build_config() is None
    assert warnings[-1] == "Duplicate cutoffs"

    widget._table.item(1, widget._KEY_COLUMN).setText("360")
    widget._set_parameter_values(
        300.0,
        {"task": "SINGLEPOINT", "metals_method": "NOTREAL"},
        set(),
    )
    assert widget.build_config() is None
    assert warnings[-1] == "Invalid parameters"


def test_convergence_widget_context_menu_emits_submit_for_ready_rows(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget.set_runtime_states({300.0: SweepPointRunState(status="ready")})
    emitted: list[object] = []
    widget.submit_local_requested.connect(lambda payload: emitted.append(payload))
    install_fake_menu(monkeypatch)

    menu = open_row_menu(widget._table)
    action = menu.action("Run local")
    assert action is not None and action.enabled
    action.triggered.emit()

    assert emitted == [[300.0]]


def test_convergence_widget_context_menu_submit_enabled_for_not_generated_rows(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget.set_runtime_states({300.0: SweepPointRunState(status="not generated")})
    emitted: list[object] = []
    widget.submit_cluster_requested.connect(lambda payload: emitted.append(payload))
    install_fake_menu(monkeypatch)

    menu = open_row_menu(widget._table)
    action = menu.action("Run on cluster")
    assert action is not None and action.enabled
    action.triggered.emit()

    assert emitted == [[300.0]]


def test_convergence_widget_context_menu_emits_inspect_for_failed_rows(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget.set_runtime_states({300.0: SweepPointRunState(status="failed")})
    emitted: list[object] = []
    widget.inspect_failed_requested.connect(lambda payload: emitted.append(payload))
    install_fake_menu(monkeypatch)

    menu = open_row_menu(widget._table)
    action = menu.action("Inspect failure")
    assert action is not None and action.enabled
    action.triggered.emit()

    assert emitted == [[300.0]]


@pytest.mark.parametrize("status", ENDED_ROW_STATUSES)
def test_convergence_widget_ended_row_menu_runs_configures_and_removes_without_reset(
    qapp, monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget.set_runtime_states({300.0: SweepPointRunState(status=status)})
    submitted: list[object] = []
    configured: list[object] = []
    removed: list[object] = []
    widget.submit_cluster_requested.connect(submitted.append)
    getattr(widget, widget._REMOVE_SIGNAL).connect(lambda keys: removed.append(keys))
    monkeypatch.setattr(widget, "_open_parameter_dialog", configured.append)
    install_fake_menu(monkeypatch)

    menu = open_row_menu(widget._table)

    assert_offers_no_reset(menu)
    trigger(menu, "Run on cluster")
    trigger(menu, "Configure…")
    trigger(menu, "Remove")
    assert submitted == [[300.0]]
    assert configured == [(300.0,)]
    assert removed == [[300.0]]


def test_convergence_widget_enables_examine_button_for_completed_results(qapp) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget._add_row(400.0)

    widget.set_runtime_states(
        {
            300.0: SweepPointRunState(status="completed", total_energy=-10.0, max_force=0.2),
            400.0: SweepPointRunState(status="completed", total_energy=-10.01, max_force=0.18),
        }
    )

    assert widget._examine_button.isEnabled() is True


def test_convergence_widget_disables_examine_button_without_complete_metrics(qapp) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget._add_row(400.0)

    widget.set_runtime_states(
        {
            300.0: SweepPointRunState(status="completed", total_energy=-10.0, max_force=0.2),
            400.0: SweepPointRunState(status="completed", total_energy=-10.01, max_force=None),
        }
    )

    assert widget._examine_button.isEnabled() is False


def test_convergence_widget_examine_button_emits_signal(qapp) -> None:
    widget = CutoffConvergenceWidget()
    emitted: list[bool] = []
    widget.examine_requested.connect(lambda: emitted.append(True))

    widget._examine_button.setEnabled(True)
    widget._examine_button.click()

    assert emitted == [True]


def test_convergence_widget_seeds_rows_with_project_xc_functional(qapp) -> None:
    widget = CutoffConvergenceWidget()
    schema_default = widget._default_params["xc_functional"]
    widget._add_row(400.0)

    widget.set_xc_functional_default("PBE")

    assert widget._effective_params_for_key(400.0)["xc_functional"] == "PBE"
    config = widget.build_config()
    assert config is not None
    assert config.shared_params["xc_functional"] == "PBE"

    # Clearing the project default restores the schema default.
    widget.set_xc_functional_default(None)
    assert widget._effective_params_for_key(400.0)["xc_functional"] == schema_default


def test_convergence_widget_project_xc_functional_keeps_configured_rows(qapp) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(400.0)
    configured = dict(widget._default_params)
    configured["xc_functional"] = "PBESOL"
    widget._set_parameter_values(400.0, configured, set())

    widget.set_xc_functional_default("PBE")

    assert widget._effective_params_for_key(400.0)["xc_functional"] == "PBESOL"


@pytest.mark.parametrize(
    ("widget_type", "keys", "signal_name"),
    [
        (CutoffConvergenceWidget, (300.0, 360.0), "remove_cutoff_requested"),
        (KPointConvergenceWidget, ((2, 2, 2), (3, 3, 2)), "remove_grid_requested"),
    ],
)
@pytest.mark.parametrize(
    ("clicked_row", "answer", "expected_detail", "expected_removed"),
    [
        (
            1,
            {"click": "This row only"},
            "With 'All 2 selected rows', 1 job is queued or running and will be cancelled.",
            [1],
        ),
        (
            1,
            {"click": "All 2 selected rows"},
            "With 'All 2 selected rows', 1 job is queued or running and will be cancelled.",
            [0, 1],
        ),
        (
            0,
            {"click": "All 2 selected rows"},
            "With 'All 2 selected rows', 1 job is queued or running and will be cancelled.\n"
            "With 'This row only', 1 job is queued or running and will be cancelled.",
            [0, 1],
        ),
        (
            0,
            {"key": Qt.Key.Key_Escape},
            "With 'All 2 selected rows', 1 job is queued or running and will be cancelled.\n"
            "With 'This row only', 1 job is queued or running and will be cancelled.",
            [],
        ),
    ],
)
def test_sweep_remove_scope_question_states_cancellations_without_reconfirming(
    qapp,
    confirmed_destructive_actions,
    widget_type,
    keys,
    signal_name,
    clicked_row,
    answer,
    expected_detail,
    expected_removed,
) -> None:
    widget = widget_type()
    for key in keys:
        widget._add_row(key)
    widget.set_runtime_states({keys[0]: SweepPointRunState(status="running")})
    requested: list[list[object]] = []
    getattr(widget, signal_name).connect(lambda removed: requested.append(list(removed)))
    cancelled: list[object] = []
    widget.cancel_requested.connect(cancelled.append)

    try:
        open_and_take_focus(widget)
        select_table_rows(widget._table, (0, 1))
        seen = answer_next_message_box(**answer)

        click_button(widget._table.cellWidget(clicked_row, widget._REMOVE_COLUMN))
        assert pump_until(lambda: "informative" in seen)
    finally:
        widget.close()

    assert seen["text"] == "Remove all 2 selected rows?"
    assert seen["informative"] == expected_detail
    # The scope question is the only confirmation, even with a running job.
    assert confirmed_destructive_actions == []
    assert requested == ([[keys[index] for index in expected_removed]] if expected_removed else [])
    assert cancelled == []


@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_sweep_remove_scope_question_counts_no_cancel_for_a_repeat_row(
    qapp, confirmed_destructive_actions, widget_type
) -> None:
    widget = widget_type()
    key = 300.0 if widget_type is CutoffConvergenceWidget else (2, 2, 2)
    other = 360.0 if widget_type is CutoffConvergenceWidget else (3, 3, 2)
    widget._add_row(key)
    widget._add_row(other)
    widget.set_runtime_states({key: SweepPointRunState(status="running")})
    # Edit the second row to repeat the running row's value: the repeat owns no job.
    widget._table.item(1, widget._KEY_COLUMN).setText(widget._CODEC.format(key))

    try:
        open_and_take_focus(widget)
        select_table_rows(widget._table, (0, 1))
        seen = answer_next_message_box(click="This row only")

        click_button(widget._table.cellWidget(1, widget._REMOVE_COLUMN))
        assert pump_until(lambda: "informative" in seen)
    finally:
        widget.close()

    assert seen["informative"] == (
        "With 'All 2 selected rows', 1 job is queued or running and will be cancelled."
    )
    assert confirmed_destructive_actions == []
    assert widget._table.rowCount() == 1


@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_sweep_single_row_remove_button_still_confirms_once(
    qapp, monkeypatch: pytest.MonkeyPatch, widget_type
) -> None:
    widget = widget_type()
    keys = (300.0, 360.0) if widget_type is CutoffConvergenceWidget else ((2, 2, 2), (3, 3, 2))
    signal_name = (
        "remove_cutoff_requested"
        if widget_type is CutoffConvergenceWidget
        else "remove_grid_requested"
    )
    for key in keys:
        widget._add_row(key)
    widget.set_runtime_states({keys[0]: SweepPointRunState(status="running")})
    requested: list[list[object]] = []
    getattr(widget, signal_name).connect(lambda removed: requested.append(list(removed)))
    answers = [False, True]
    prompts: list[tuple[object, ...]] = []

    def _confirm(_parent, title, text, detail="", *_rest, **_kwargs) -> bool:
        prompts.append((title, text, detail))
        return answers.pop(0)

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _confirm)

    try:
        open_and_take_focus(widget)
        select_table_rows(widget._table, (0,))
        click_button(widget._table.cellWidget(0, widget._REMOVE_COLUMN))
        assert requested == []

        click_button(widget._table.cellWidget(0, widget._REMOVE_COLUMN))
        assert requested == [[keys[0]]]
    finally:
        widget.close()

    assert len(prompts) == 2
    assert prompts[0][2] == "1 job is queued or running and will be cancelled."


@pytest.mark.parametrize(
    ("answer", "removed"),
    [
        ({"key": Qt.Key.Key_Return}, []),
        ({"key": Qt.Key.Key_Escape}, []),
        ({"click": "All 3 selected rows"}, [[300.0, 360.0, 420.0]]),
        ({"click": "This row only"}, [[360.0]]),
    ],
)
def test_convergence_widget_remove_button_prompt_defaults_to_cancel(
    qapp, answer, removed, confirmed_destructive_actions
) -> None:
    # The three-way prompt is the only confirmation of a multi-row removal, so
    # Enter and Escape both answer Cancel; the other two answers still act.
    widget = CutoffConvergenceWidget()
    for cutoff in (300.0, 360.0, 420.0):
        widget._add_row(cutoff)
    requested: list[list[float]] = []
    widget.remove_cutoff_requested.connect(lambda cutoffs: requested.append(list(cutoffs)))
    widget.show()
    select_table_rows(widget._table, (0, 1, 2))

    seen = answer_next_message_box(**answer)
    QTest.mouseClick(widget._table.cellWidget(1, widget._REMOVE_COLUMN), Qt.MouseButton.LeftButton)

    assert sorted(seen["buttons"]) == ["All 3 selected rows", "Cancel", "This row only"]
    assert seen["default"] == "Cancel"
    assert seen["escape"] == "Cancel"
    assert seen["informative"] == ""
    assert requested == removed
    assert confirmed_destructive_actions == []
    widget.close()


def test_convergence_widget_context_cancel_is_confirmed(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget._add_row(360.0)
    widget.set_runtime_states(
        {300.0: SweepPointRunState(status="running"), 360.0: SweepPointRunState(status="queued")}
    )
    cancelled: list[object] = []
    widget.cancel_requested.connect(cancelled.append)
    prompts: list[tuple[str, ...]] = []
    answers = [False, True]
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda _parent, *prompt: prompts.append(prompt) or answers.pop(0),
    )
    install_fake_menu(monkeypatch)
    widget._table.selectAll()

    open_row_menu(widget._table).action("Cancel").triggered.emit()
    assert cancelled == []

    open_row_menu(widget._table).action("Cancel").triggered.emit()
    assert cancelled == [[300.0, 360.0]]
    assert prompts[0] == (
        "Cancel calculations",
        "Cancel 2 calculations?",
        "",
        "Cancel 2 calculations",
        "Don't cancel",
    )


def test_convergence_widget_context_menu_has_the_shared_order(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    install_fake_menu(monkeypatch)

    menu = open_row_menu(widget._table)

    assert [action.text for action in menu.actions] == [
        "Run local",
        "Run on cluster",
        "Cancel",
        "Inspect failure",
        "Configure…",
        "Remove",
        "Open containing folder",
        "Export inputs/outputs…",
    ]
    enabled = {action.text for action in menu.actions if action.enabled}
    assert enabled == {"Run local", "Run on cluster", "Configure…", "Remove"}


def _two_cutoffs_with_different_scf_cycles() -> CutoffConvergenceWidget:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    widget._add_row(360.0)
    for cutoff, cycles in ((300.0, 80), (360.0, 120)):
        widget._set_parameter_values(
            cutoff, {**widget._default_params, "max_scf_cycles": cycles}, set()
        )
    return widget


def _accept_after(monkeypatch: pytest.MonkeyPatch, edit) -> list[set[str]]:
    """Make the parameter dialog apply ``edit`` and accept, recording its mixed names."""

    mixed: list[set[str]] = []

    def _fake_exec(dialog) -> int:
        mixed.append(dialog.untouched_mixed_names())
        edit(dialog)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ParameterDialog, "exec", _fake_exec)
    return mixed


def test_convergence_batch_configure_keeps_differing_values_when_another_field_is_edited(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = _two_cutoffs_with_different_scf_cycles()
    other_xc = "PBE" if widget._default_params["xc_functional"] != "PBE" else "LDA"
    mixed = _accept_after(
        monkeypatch,
        lambda dialog: dialog._rows["xc_functional"].editor.set_value(other_xc),
    )

    widget._open_parameter_dialog((300.0, 360.0))

    assert mixed == [{"max_scf_cycles"}]
    # The edited field went to both cutoffs; the mixed one was left on each.
    assert widget._effective_params_for_key(300.0)["xc_functional"] == other_xc
    assert widget._effective_params_for_key(360.0)["xc_functional"] == other_xc
    assert widget._effective_params_for_key(300.0)["max_scf_cycles"] == 80
    assert widget._effective_params_for_key(360.0)["max_scf_cycles"] == 120


def test_convergence_batch_configure_writes_an_edited_mixed_value_to_every_cutoff(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = _two_cutoffs_with_different_scf_cycles()
    _accept_after(
        monkeypatch,
        lambda dialog: dialog._rows["max_scf_cycles"].editor.set_value(150),
    )

    widget._open_parameter_dialog((300.0, 360.0))

    assert widget._effective_params_for_key(300.0)["max_scf_cycles"] == 150
    assert widget._effective_params_for_key(360.0)["max_scf_cycles"] == 150


def test_convergence_batch_configure_accepted_unchanged_changes_nothing(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = _two_cutoffs_with_different_scf_cycles()
    before = {c: widget._effective_params_for_key(c) for c in (300.0, 360.0)}
    _accept_after(monkeypatch, lambda dialog: None)

    widget._open_parameter_dialog((300.0, 360.0))

    assert {c: widget._effective_params_for_key(c) for c in (300.0, 360.0)} == before


def test_convergence_widget_remove_button_is_named_after_its_cutoff(qapp) -> None:
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)
    key_item = widget._table.item(0, widget._KEY_COLUMN)

    assert widget._table.accessibleName() == "Sweep 1 Cutoffs"
    assert (
        widget._table.cellWidget(0, widget._REMOVE_COLUMN).accessibleName()
        == f"Remove Cutoff {key_item.text()}"
    )
    assert (
        widget._table.cellWidget(0, widget._CONFIGURE_COLUMN).accessibleName()
        == f"Configure Cutoff {key_item.text()}"
    )


@pytest.mark.parametrize(
    ("widget_type", "initial"),
    [
        (CutoffConvergenceWidget, (300.0, 350.0, 400.0)),
        (KPointConvergenceWidget, ((2, 2, 2), (3, 3, 3), (4, 4, 4))),
    ],
)
def test_sweep_blank_row_controls_are_named_row_n_and_refresh_on_add_and_remove(
    qapp, monkeypatch: pytest.MonkeyPatch, widget_type, initial
) -> None:
    from mufinder.app.kpoint_convergence_widget import KPointGridDialog

    widget = widget_type()
    try:
        for value in initial:
            widget._add_row(value)
        widget._table.item(1, widget._KEY_COLUMN).setText("")

        assert widget._table.cellWidget(1, widget._REMOVE_COLUMN).accessibleName() == "Remove row 2"
        assert (
            widget._table.cellWidget(1, widget._CONFIGURE_COLUMN).accessibleName()
            == "Configure row 2"
        )

        # Adding a new valid value through the Add button re-sorts the blank row to the end (row 4).
        monkeypatch.setattr(KPointGridDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
        widget._add_button.click()

        assert widget._table.item(3, widget._KEY_COLUMN).text() == ""
        assert widget._table.cellWidget(3, widget._REMOVE_COLUMN).accessibleName() == "Remove row 4"
        assert (
            widget._table.cellWidget(3, widget._CONFIGURE_COLUMN).accessibleName()
            == "Configure row 4"
        )

        # Removing the first row shifts the blank row up to row 3.
        widget.remove_keys([initial[0]])

        assert widget._table.item(2, widget._KEY_COLUMN).text() == ""
        assert widget._table.cellWidget(2, widget._REMOVE_COLUMN).accessibleName() == "Remove row 3"
        assert (
            widget._table.cellWidget(2, widget._CONFIGURE_COLUMN).accessibleName()
            == "Configure row 3"
        )
    finally:
        widget.close()


def test_convergence_widget_disabled_symmetry_reopens_unchecked(qapp) -> None:
    widget = CutoffConvergenceWidget()
    dialog = ParameterDialog(
        specs=widget._specs,
        workflow_stage="convergence_cutoff",
        values=dict(widget._default_params),
    )
    dialog._rows["symmetry_generate"].editor.set_value(False)
    collected = dialog.collect_values()
    assert collected["symmetry_generate"] is False

    reopened = ParameterDialog(
        specs=widget._specs,
        workflow_stage="convergence_cutoff",
        values=collected,
    )

    assert reopened._rows["symmetry_generate"].editor.value() is False


def test_convergence_widget_untouched_dialog_still_means_the_defaults(qapp) -> None:
    # Calculate Stress is an unchecked flag by default, so a dialog accepted
    # unchanged must collect the False the defaults hold.
    widget = CutoffConvergenceWidget()
    dialog = ParameterDialog(
        specs=widget._specs,
        workflow_stage="convergence_cutoff",
        values=dict(widget._default_params),
    )

    assert widget._is_default_parameter_set(widget._sanitize(dialog.collect_values()))


def _sweep_with_repeat(widget_type: type[SweepConvergenceWidget]) -> SweepConvergenceWidget:
    """Two values, then a third row edited to repeat the first."""

    widget = widget_type()
    first, second, third = (
        (300.0, 360.0, 420.0)
        if widget_type is CutoffConvergenceWidget
        else ((2, 2, 2), (3, 3, 3), (4, 4, 4))
    )
    for key in (first, second, third):
        widget._add_row(key)
    widget._table.item(2, widget._KEY_COLUMN).setText(widget._CODEC.format(first))
    return widget


@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_removing_a_repeat_of_a_running_value_cancels_nothing(
    qapp, widget_type, confirmed_destructive_actions
) -> None:
    widget = _sweep_with_repeat(widget_type)
    first = widget._key_at_row(0, strict=False)
    widget.set_runtime_states({first: SweepPointRunState(status="running")})
    cancelled: list[object] = []
    removed: list[object] = []
    widget.cancel_requested.connect(cancelled.append)
    getattr(widget, widget._REMOVE_SIGNAL).connect(lambda keys: removed.append(keys))

    widget._table.clearSelection()
    widget._table.cellWidget(2, widget._REMOVE_COLUMN).click()

    assert [(p["text"], p["detail"]) for p in confirmed_destructive_actions] == [
        (f"Remove 1 {widget._REMOVAL_NOUN[0]}?", "")
    ]
    assert cancelled == [] and removed == []
    assert widget._table.rowCount() == 2
    assert widget._table.item(0, widget._STATUS_COLUMN).text() == "running"


@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_removing_the_original_keeps_the_values_parameters_for_the_repeat(
    qapp, widget_type
) -> None:
    widget = _sweep_with_repeat(widget_type)
    first = widget._key_at_row(0, strict=False)
    configured = {**widget._effective_params_for_key(first), "max_scf_cycles": 77}
    widget._set_parameter_values(first, configured, {"max_scf_cycles"})

    widget.remove_keys([first])

    assert widget._table.rowCount() == 2
    assert widget._key_at_row(1, strict=False) == first
    assert widget._parameter_values[first]["max_scf_cycles"] == 77
    reopened = widget_type()
    reopened.set_form_state(widget.collect_state())
    assert reopened._effective_params_for_key(first)["max_scf_cycles"] == 77


@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_configure_selected_on_a_repeat_only_says_so(
    qapp, widget_type, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = _sweep_with_repeat(widget_type)
    opened: list[object] = []
    told: list[str] = []
    monkeypatch.setattr(widget, "_open_parameter_dialog", opened.append)
    monkeypatch.setattr(
        sweep_widget_module.QMessageBox,
        "information",
        lambda _parent, title, _text: told.append(title),
    )

    widget._table.selectRow(2)
    widget._configure_selected()

    assert opened == []
    assert told == [widget._REPEATED_VALUE_MESSAGE[0]]


@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_a_selected_repeats_row_configure_says_so_without_asking(
    qapp, widget_type, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The repeat's own Configure refuses as before, even with the whole
    # sweep selected, and asks nothing about the selection.
    widget = _sweep_with_repeat(widget_type)
    opened: list[object] = []
    told: list[str] = []
    asked: list[object] = []
    monkeypatch.setattr(
        sweep_widget_module,
        "run_row_parameter_dialog",
        lambda request, parent=None: opened.append(request),
    )
    monkeypatch.setattr(
        sweep_widget_module.QMessageBox,
        "information",
        lambda _parent, title, _text: told.append(title),
    )
    monkeypatch.setattr(
        selection_snapshot, "ask_selection_scope", lambda *a, **_kw: asked.append(a)
    )
    widget.show()
    select_table_rows(widget._table, (0, 1, 2))

    QTest.mouseClick(
        widget._table.cellWidget(2, widget._CONFIGURE_COLUMN), Qt.MouseButton.LeftButton
    )

    assert told == [widget._REPEATED_VALUE_MESSAGE[0]]
    assert opened == [] and asked == []
    widget.close()


@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_sweep_row_configure_opens_its_row_only(
    qapp, widget_type, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A row's Configure opens that row alone, without asking, whatever is
    # selected; Configure Selected and the row menu open the selection, and the
    # row's remove button still asks.
    widget = widget_type()
    keys = (
        (300.0, 360.0, 420.0)
        if widget_type is CutoffConvergenceWidget
        else (
            (2, 2, 2),
            (3, 3, 3),
            (4, 4, 4),
        )
    )
    for key in keys:
        widget._add_row(key)
    opened: list[set] = []
    monkeypatch.setattr(
        sweep_widget_module,
        "run_row_parameter_dialog",
        lambda request, parent=None: opened.append(set(request.row_values)),
    )
    widget.show()

    check_row_configure_targets(
        monkeypatch,
        widget._table,
        configure_column=widget._CONFIGURE_COLUMN,
        remove_column=widget._REMOVE_COLUMN,
        batch_button=widget._batch_configure_button,
        opened=opened,
        key_at_row=lambda row: widget._key_at_row(row, strict=False),
    )
    widget.close()


@pytest.mark.parametrize(
    ("widget_type", "state", "running", "table_name", "subject"),
    [
        (
            CutoffConvergenceWidget,
            {"cutoff_energies": [300.0, 360.0, 420.0]},
            420.0,
            "Sweep 1 Cutoffs",
            "cutoff parameters",
        ),
        (
            KPointConvergenceWidget,
            {"kpoint_grids": [[2, 2, 2], [3, 3, 3], [4, 4, 4]]},
            (4, 4, 4),
            "Sweep 1 K-Point Grids",
            "K-point parameters",
        ),
    ],
)
def test_row_and_selection_dialogs_share_one_title(
    qapp, widget_type, state, running, table_name, subject, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One row or several, from its button, Configure Selected or the row menu,
    # Configure or Inspect: the title names the parameters (cutoff or K-point), never a row.
    widget = widget_type()
    widget.set_form_state(state)
    table = next(t for t in widget.findChildren(QTableWidget) if t.accessibleName() == table_name)
    # The last row's job is running, so its parameters are locked.
    widget.set_runtime_states({running: SweepPointRunState(status="running")})
    titles: list[str] = []

    def _record_title(dialog: ParameterDialog) -> int:
        titles.append(dialog.windowTitle())
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(ParameterDialog, "exec", _record_title)
    install_fake_menu(monkeypatch)
    widget.show()

    configure_selected = next(
        button
        for button in widget.findChildren(QPushButton)
        if button.text() == "Configure selected parameters…"
    )
    click_button(table_row_control(table, 0, "Configure"))
    click_button(table_row_control(table, 2, "Configure"))
    for rows in ([0, 1], [1, 2]):
        select_table_rows(table, rows)
        click_button(configure_selected)
    for rows in ([0, 1], [1, 2]):
        select_table_rows(table, rows)
        trigger(open_row_menu(table, row=rows[0]), "Configure…")
    widget.close()

    assert titles == [f"{verb} {subject}" for verb in ("Configure", "Inspect") * 3]


@pytest.mark.parametrize("key", [Qt.Key.Key_Delete, Qt.Key.Key_Backspace])
@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_the_delete_keys_remove_a_selected_repeat_only(
    qapp, widget_type, key, confirmed_destructive_actions
) -> None:
    widget = _sweep_with_repeat(widget_type)
    removed: list[object] = []
    getattr(widget, widget._REMOVE_SIGNAL).connect(lambda keys: removed.append(keys))
    open_and_take_focus(widget)
    widget._table.setFocus()
    widget._table.selectRow(2)
    qapp.processEvents()

    QTest.keyClick(widget._table, key)

    assert [p["text"] for p in confirmed_destructive_actions] == [
        f"Remove 1 {widget._REMOVAL_NOUN[0]}?"
    ]
    assert removed == []
    assert widget._table.rowCount() == 2


def _count_layout(dialog: QDialog, label: QLabel, qapp) -> tuple[QSize, bool, bool]:
    """The dialog's size, whether the label shows all its text, and whether the buttons fit."""

    qapp.processEvents()
    buttons = dialog.findChild(QDialogButtonBox)
    top_left = buttons.mapTo(dialog, buttons.rect().topLeft())
    bottom_right = buttons.mapTo(dialog, buttons.rect().bottomRight())
    inside = dialog.rect().contains(top_left) and dialog.rect().contains(bottom_right)
    return dialog.size(), label.heightForWidth(label.width()) <= label.height(), inside


_COUNT_MESSAGES = {
    "cutoff": (
        lambda label: label.show_values((300.0, 330.0, 360.0)),
        lambda label: label.show_values((200.0, 300.0)),
        lambda label: label.show_values((300.0,)),
        lambda label: label.show_problem("Step must be positive."),
        lambda label: label.show_problem("Stop must be greater than or equal to start."),
        lambda label: label.show_problem("Generated range exceeded 5000 rows."),
        lambda label: label.show_problem(
            "Start and stop must be 1 to 10000 eV and step 1 to 5000 eV."
        ),
    ),
    "kpoint": (
        lambda label: label.show_values(((1, 1, 1), (2, 2, 2), (3, 3, 3))),
        lambda label: label.show_values(((1, 1, 1), (9, 9, 9))),
        lambda label: label.show_values(((1, 1, 1),)),
        lambda label: label.show_problem("Type a minimum spacing between 0.001 and 10 Å⁻¹."),
        lambda label: label.show_problem(
            "Grids up to 10000001 x 10000001 x 10000001: too many to count here."
        ),
        lambda label: label.show_problem("spacing must be a positive finite value in 1/Ang."),
    ),
}


@pytest.mark.parametrize("kind", ["cutoff", "kpoint"])
def test_a_generator_dialog_keeps_one_size_and_shows_every_count_message_whole(
    designed_text_scale, qapp, kind: str
) -> None:
    from mufinder.app.kpoint_convergence_widget import KPointSpacingDialog

    if kind == "cutoff":
        dialog = CutoffRangeDialog({"start": 300.0, "stop": 360.0, "step": 30.0}, listed=[300.0])
    else:
        dialog = KPointSpacingDialog(
            {"spacing": 0.1},
            lattice=[[4.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 8.0]],
            listed=[(1, 1, 1)],
        )
    dialog.show()
    label = dialog._count
    sizes = set()
    for show in _COUNT_MESSAGES[kind]:
        show(label)
        size, whole, inside = _count_layout(dialog, label, qapp)
        sizes.add((size.width(), size.height()))
        assert whole, label.text()
        assert inside, label.text()
    assert len(sizes) == 1
    dialog.close()


def test_the_cutoff_dialog_opens_at_one_size_whatever_its_remembered_range(
    designed_text_scale, qapp
) -> None:
    sizes = []
    for remembered in (
        {"start": 300.0, "stop": 360.0, "step": 30.0},
        {"start": 400.0, "stop": 300.0, "step": 100.0},
    ):
        dialog = CutoffRangeDialog(remembered)
        dialog.show()
        qapp.processEvents()
        sizes.append(dialog.size())
        dialog.close()
    assert sizes[0] == sizes[1]


@pytest.mark.parametrize(("field", "text"), [("_step", ""), ("_step", "0.5"), ("_stop", "20000")])
def test_the_cutoff_range_is_read_as_typed(
    qapp, monkeypatch: pytest.MonkeyPatch, field: str, text: str
) -> None:
    dialog = CutoffRangeDialog({"start": 300.0, "stop": 1400.0, "step": 100.0})
    warnings: list[str] = []
    monkeypatch.setattr(
        convergence_widget_module.QMessageBox,
        "warning",
        lambda _parent, _title, message: warnings.append(message),
    )

    getattr(dialog, field).setText(text)
    dialog._accept_if_valid()

    message = "Start and stop must be 1 to 10000 eV and step 1 to 5000 eV."
    assert dialog._count.text() == message
    assert warnings == [message]
    assert dialog.result() != QDialog.DialogCode.Accepted


def test_the_new_sweep_dialogs_cell_choice_keeps_the_dialog_narrow(qapp) -> None:
    from mufinder.app.sweep_convergence_widget import SweepNameDialog

    long_name = "A supercell with a very long name " * 4
    dialog = SweepNameDialog(
        title="New Sweep",
        name="Sweep 2",
        taken=["Sweep 1"],
        accept_text="Add sweep",
        copy_from="Sweep 1",
        cells=[("Single unit cell", None), (long_name, "1")],
        cell="1",
    )
    short = SweepNameDialog(
        title="New Sweep",
        name="Sweep 2",
        taken=["Sweep 1"],
        accept_text="Add sweep",
        copy_from="Sweep 1",
        cells=[("Single unit cell", None)],
    )

    assert dialog.sizeHint().width() == short.sizeHint().width()
    assert dialog._cell.toolTip() == long_name


# -- Run entries of the row menu on invalid rows and repeats (both tabs) --------


def _keys_for(widget_type: type[SweepConvergenceWidget]) -> tuple[Any, Any]:
    if widget_type is CutoffConvergenceWidget:
        return 300.0, 360.0
    return (2, 2, 2), (3, 3, 3)


def _sweep_on_tab(widget_type: type[SweepConvergenceWidget], tab: int) -> SweepConvergenceWidget:
    """A page with two sweeps, the ``tab``-th on show, its table holding two valid rows."""

    widget = widget_type()
    sweeps = (
        SweepTab(sweep_id=uuid4(), name="Sweep 1"),
        SweepTab(sweep_id=uuid4(), name="Sweep 2"),
    )
    widget.set_sweeps(sweeps, sweeps[tab].sweep_id)
    assert widget.shown_sweep_name() == sweeps[tab].name
    for key in _keys_for(widget_type):
        widget._add_row(key)
    return widget


_RUN_ENTRIES = ("Run local", "Run on cluster")


@pytest.mark.parametrize("tab", (0, 1))
@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_the_row_menus_run_entries_are_disabled_on_an_invalid_row(
    qapp, widget_type, tab, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = _sweep_on_tab(widget_type, tab)
    widget._table.item(1, widget._KEY_COLUMN).setText("abc")
    install_fake_menu(monkeypatch)

    menu = open_row_menu(widget._table, row=1)

    for text in _RUN_ENTRIES:
        action = menu.action(text)
        assert action is not None and not action.enabled
        assert action.tooltip == widget._INVALID_KEYS_MESSAGE[1]


@pytest.mark.parametrize("tab", (0, 1))
@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_the_row_menus_run_entries_are_disabled_on_an_out_of_range_row(
    qapp, widget_type, tab, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = _sweep_on_tab(widget_type, tab)
    out_of_range = "100000" if widget_type is CutoffConvergenceWidget else "0 2 2"
    widget._table.item(1, widget._KEY_COLUMN).setText(out_of_range)
    install_fake_menu(monkeypatch)

    menu = open_row_menu(widget._table, row=1)

    assert not any(menu.action(text).enabled for text in _RUN_ENTRIES)


@pytest.mark.parametrize("tab", (0, 1))
@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_the_row_menus_run_entries_are_disabled_on_a_repeat(
    qapp, widget_type, tab, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = _sweep_on_tab(widget_type, tab)
    first, _second = _keys_for(widget_type)
    widget._table.item(1, widget._KEY_COLUMN).setText(widget._CODEC.format(first))
    install_fake_menu(monkeypatch)

    menu = open_row_menu(widget._table, row=1)

    for text in _RUN_ENTRIES:
        action = menu.action(text)
        assert action is not None and not action.enabled
        assert action.tooltip == widget._DUPLICATE_KEYS_MESSAGE[1]


@pytest.mark.parametrize("tab", (0, 1))
@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_the_row_menus_run_entries_give_both_reasons_for_an_invalid_row_and_a_repeat(
    qapp, widget_type, tab, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = _sweep_on_tab(widget_type, tab)
    first, _second = _keys_for(widget_type)
    widget._add_row()
    widget._table.item(1, widget._KEY_COLUMN).setText(widget._CODEC.format(first))
    widget._table.item(2, widget._KEY_COLUMN).setText("abc")
    install_fake_menu(monkeypatch)
    select_table_rows(widget._table, (1, 2))

    menu = open_row_menu(widget._table, row=1)

    action = menu.action("Run local")
    assert action is not None and not action.enabled
    assert action.tooltip == (
        f"{widget._INVALID_KEYS_MESSAGE[1]} {widget._DUPLICATE_KEYS_MESSAGE[1]}"
    )


@pytest.mark.parametrize("tab", (0, 1))
@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_the_row_menus_run_entries_are_enabled_on_a_valid_row(
    qapp, widget_type, tab, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = _sweep_on_tab(widget_type, tab)
    first, _second = _keys_for(widget_type)
    emitted: list[object] = []
    widget.submit_local_requested.connect(emitted.append)
    install_fake_menu(monkeypatch)

    menu = open_row_menu(widget._table, row=0)

    for text in _RUN_ENTRIES:
        action = menu.action(text)
        assert action is not None and action.enabled
        assert action.tooltip == ""
    trigger(menu, "Run local")
    assert emitted == [[first]]


@pytest.mark.parametrize("tab", (0, 1))
@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_the_row_menus_run_entries_on_a_mixed_selection_act_as_the_run_buttons(
    qapp, widget_type, tab, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = _sweep_on_tab(widget_type, tab)
    widget._table.item(1, widget._KEY_COLUMN).setText("abc")
    emitted: list[object] = []
    warned: list[str] = []
    widget.submit_local_requested.connect(emitted.append)
    widget.submit_cluster_requested.connect(emitted.append)
    monkeypatch.setattr(
        sweep_widget_module.QMessageBox,
        "warning",
        lambda _parent, title, _text: warned.append(title),
    )
    install_fake_menu(monkeypatch)
    select_table_rows(widget._table, (0, 1))

    menu = open_row_menu(widget._table, row=0)

    for text in _RUN_ENTRIES:
        action = menu.action(text)
        assert action is not None and action.enabled
        trigger(menu, text)
    # The run buttons on the same selection say the same.
    widget._run_local_button.click()
    widget._run_cluster_button.click()
    assert emitted == []
    assert warned == [widget._INVALID_KEYS_MESSAGE[0]] * 4


@pytest.mark.parametrize("tab", (0, 1))
@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_a_selection_of_blank_rows_runs_nothing_and_says_why(
    qapp, widget_type, tab, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = _sweep_on_tab(widget_type, tab)
    widget._table.item(1, widget._KEY_COLUMN).setText("")
    emitted: list[object] = []
    warned: list[str] = []
    widget.submit_local_requested.connect(emitted.append)
    widget.submit_cluster_requested.connect(emitted.append)
    monkeypatch.setattr(
        sweep_widget_module.QMessageBox,
        "warning",
        lambda _parent, title, _text: warned.append(title),
    )
    select_table_rows(widget._table, (1,))

    for button in (widget._run_local_button, widget._run_cluster_button):
        assert not button.isEnabled()
        assert button.toolTip() == widget._INVALID_KEYS_MESSAGE[1]
        button.click()
    assert (emitted, warned) == ([], [])
    # Behind the disabled button too, the selection runs nothing rather than every row.
    for button in (widget._run_local_button, widget._run_cluster_button):
        button.clicked.emit()
    assert emitted == []
    assert warned == [widget._INVALID_KEYS_MESSAGE[0]] * 2

    # With a valid row selected too, that row alone runs.
    first, _second = _keys_for(widget_type)
    select_table_rows(widget._table, (0, 1))
    assert widget._run_local_button.isEnabled()
    widget._run_local_button.click()
    assert emitted == [[first]]


@pytest.mark.parametrize("tab", (0, 1))
@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_disabled_run_entries_carry_no_count_beside_a_running_row(
    qapp, widget_type, tab, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Run would act on the invalid row only, so it is greyed out without "(1 of 2)".
    widget = _sweep_on_tab(widget_type, tab)
    first, _second = _keys_for(widget_type)
    widget.set_runtime_states({first: SweepPointRunState(status="running", job_id="j")})
    widget._table.item(1, widget._KEY_COLUMN).setText("abc")
    install_fake_menu(monkeypatch)
    select_table_rows(widget._table, (0, 1))

    menu = open_row_menu(widget._table, row=0)

    assert menu.texts()[:2] == list(_RUN_ENTRIES)
    assert not any(menu.action(text).enabled for text in _RUN_ENTRIES)
    assert menu.action("Cancel (1 of 2)").enabled


# -- A row's parameters stay with it when its value is edited (both tabs) ------


def _fresh_key(widget_type: type[SweepConvergenceWidget]) -> Any:
    return 420.0 if widget_type is CutoffConvergenceWidget else (4, 4, 4)


def _configured_sweep(
    widget_type: type[SweepConvergenceWidget], tab: int, *, first_cycles: int | None = None
) -> tuple[SweepConvergenceWidget, Any, Any, Any]:
    """Two sweeps, the ``tab``-th on show, each opened with two rows as a saved page would.

    The second row has MAX_SCF_CYCLES 77 of its own; with ``first_cycles`` the
    first row has that of its own too.
    """

    widget = widget_type()
    first, second = _keys_for(widget_type)
    to_state = widget._CODEC.to_state
    own = {second: 77} if first_cycles is None else {first: first_cycles, second: 77}
    rows = {
        widget._KEYS_STATE_FIELD: [to_state(first), to_state(second)],
        widget._ROWS_STATE_FIELD: [
            {
                widget._ROW_KEY_FIELD: to_state(key),
                "params": {**widget._default_params, "max_scf_cycles": cycles},
                "added_advanced": ["max_scf_cycles"],
            }
            for key, cycles in own.items()
        ],
    }
    sweeps = (
        SweepTab(sweep_id=uuid4(), name="Sweep 1"),
        SweepTab(sweep_id=uuid4(), name="Sweep 2"),
    )
    widget.set_sweeps(
        sweeps, sweeps[tab].sweep_id, states={s.sweep_id: rows for s in sweeps}, reset=True
    )
    assert widget.shown_sweep_name() == sweeps[tab].name
    return widget, first, second, _fresh_key(widget_type)


def _type_value(widget: SweepConvergenceWidget, row: int, text: str) -> None:
    """Commit ``text`` to ``row``'s value cell, as an edit in place does."""

    widget._table.item(row, widget._KEY_COLUMN).setText(text)


def _button_text(widget: SweepConvergenceWidget, row: int) -> str:
    return widget._table.cellWidget(row, widget._CONFIGURE_COLUMN).text()


def _saved_cycles(widget: SweepConvergenceWidget, key: Any) -> int | None:
    """The MAX_SCF_CYCLES the page saves as row ``key``'s own, or ``None`` when it saves none."""

    for entry in widget.collect_state()[widget._ROWS_STATE_FIELD]:
        if widget._CODEC.coerce(entry[widget._ROW_KEY_FIELD]) == key:
            return entry["params"]["max_scf_cycles"]
    return None


def _run_cycles(widget: SweepConvergenceWidget, key: Any) -> int:
    """The MAX_SCF_CYCLES row ``key`` would run with."""

    config = widget.build_config()
    assert config is not None
    return sweep_point_params(config, key)["max_scf_cycles"]


@pytest.mark.parametrize("tab", (0, 1))
@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_editing_a_rows_value_keeps_its_parameters(qapp, widget_type, tab) -> None:
    widget, _first, second, fresh = _configured_sweep(widget_type, tab)
    assert _button_text(widget, 1) == "Configured…"

    _type_value(widget, 1, widget._CODEC.format(fresh))

    assert _run_cycles(widget, fresh) == 77
    assert _saved_cycles(widget, fresh) == 77
    assert _saved_cycles(widget, second) is None
    assert _button_text(widget, 1) == "Configured…"


@pytest.mark.parametrize("tab", (0, 1))
@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_a_value_edited_to_invalid_and_back_keeps_its_parameters(qapp, widget_type, tab) -> None:
    widget, _first, second, fresh = _configured_sweep(widget_type, tab)

    _type_value(widget, 1, "abc")
    assert _button_text(widget, 1) == "Configured…"
    _type_value(widget, 1, "still wrong")
    assert _button_text(widget, 1) == "Configured…"
    _type_value(widget, 1, widget._CODEC.format(second))
    assert _run_cycles(widget, second) == 77
    assert _button_text(widget, 1) == "Configured…"

    # Out of range, then on to another value.
    out_of_range = "100000" if widget_type is CutoffConvergenceWidget else "0 2 2"
    _type_value(widget, 1, out_of_range)
    assert _button_text(widget, 1) == "Configured…"
    _type_value(widget, 1, widget._CODEC.format(fresh))
    assert _run_cycles(widget, fresh) == 77
    assert _button_text(widget, 1) == "Configured…"
    assert _saved_cycles(widget, second) is None


@pytest.mark.parametrize("tab", (0, 1))
@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_a_value_edited_to_another_rows_leaves_that_rows_parameters_untouched(
    qapp, widget_type, tab
) -> None:
    widget, first, second, _fresh = _configured_sweep(widget_type, tab, first_cycles=55)

    _type_value(widget, 1, widget._CODEC.format(first))

    # The edited row is a repeat: it shares the first row's parameters.
    assert widget._repeat_rows() == frozenset({1})
    assert _saved_cycles(widget, first) == 55
    assert _saved_cycles(widget, second) is None
    assert _button_text(widget, 0) == _button_text(widget, 1) == "Configured…"


@pytest.mark.parametrize("tab", (0, 1))
@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_a_value_edited_to_an_unconfigured_rows_gives_that_row_nothing(
    qapp, widget_type, tab
) -> None:
    widget, first, _second, _fresh = _configured_sweep(widget_type, tab)

    _type_value(widget, 1, widget._CODEC.format(first))

    assert widget.collect_state()[widget._ROWS_STATE_FIELD] == []
    assert _button_text(widget, 0) == _button_text(widget, 1) == "Configure…"


@pytest.mark.parametrize("tab", (0, 1))
@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_an_upper_row_edited_to_a_lower_rows_value_leaves_that_rows_parameters(
    qapp, widget_type, tab
) -> None:
    # The edited row is above, so it is the one that holds the value now.
    widget, first, second, _fresh = _configured_sweep(widget_type, tab, first_cycles=55)

    _type_value(widget, 0, widget._CODEC.format(second))

    assert _saved_cycles(widget, second) == 77
    assert _saved_cycles(widget, first) is None
    assert _button_text(widget, 0) == _button_text(widget, 1) == "Configured…"


@pytest.mark.parametrize("tab", (0, 1))
@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_a_repeat_corrected_to_a_new_value_has_no_parameters_of_its_own(
    qapp, widget_type, tab
) -> None:
    # An unconfigured row typed by mistake as a configured row's value, then
    # corrected: it was a repeat in between, so it comes back unconfigured, and
    # the configured row keeps its own.
    widget, _first, second, fresh = _configured_sweep(widget_type, tab)
    widget._add_row(fresh)
    _type_value(widget, 2, widget._CODEC.format(second))
    assert _button_text(widget, 2) == "Configured…"

    _type_value(widget, 2, widget._CODEC.format(fresh))

    assert _run_cycles(widget, second) == 77
    assert _saved_cycles(widget, fresh) is None
    assert _button_text(widget, 1) == "Configured…"
    assert _button_text(widget, 2) == "Configure…"


@pytest.mark.parametrize("tab", (0, 1))
@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_a_row_edited_away_from_a_value_a_repeat_shares_takes_its_parameters_with_it(
    qapp, widget_type, tab
) -> None:
    # The upper row holds the value and its parameters; the repeat below keeps
    # sharing them, as it does when the upper row is removed.
    widget, _first, second, fresh = _configured_sweep(widget_type, tab)
    widget._add_row(fresh)
    _type_value(widget, 2, widget._CODEC.format(second))

    _type_value(widget, 1, "999" if widget_type is CutoffConvergenceWidget else "9 9 9")

    edited = widget._key_at_row(1, strict=False)
    assert _saved_cycles(widget, edited) == 77
    assert _saved_cycles(widget, second) == 77
    assert _button_text(widget, 1) == _button_text(widget, 2) == "Configured…"


@pytest.mark.parametrize("tab", (0, 1))
@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_a_value_freed_by_a_row_being_corrected_is_free_for_another_row(
    qapp, widget_type, tab
) -> None:
    # The first row (55) is typed as text; the second (77) is edited to the
    # first's old value. Only the second row shows it, so it keeps its own 77,
    # and the first row keeps its 55 until it is corrected.
    widget, first, second, fresh = _configured_sweep(widget_type, tab, first_cycles=55)
    _type_value(widget, 0, "abc")

    _type_value(widget, 1, widget._CODEC.format(first))

    assert _saved_cycles(widget, first) == 77
    assert _saved_cycles(widget, second) is None
    assert _button_text(widget, 0) == _button_text(widget, 1) == "Configured…"
    _type_value(widget, 0, widget._CODEC.format(fresh))
    assert _run_cycles(widget, fresh) == 55
    assert _run_cycles(widget, first) == 77


@pytest.mark.parametrize("tab", (0, 1))
@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_a_row_added_at_the_old_value_of_a_row_being_corrected_starts_unconfigured(
    qapp, widget_type, tab, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget, _first, second, _fresh = _configured_sweep(widget_type, tab)
    _type_value(widget, 1, "abc")
    monkeypatch.setattr(widget, "prompt_new_key", lambda: second)

    widget._add_button.click()

    (row,) = widget._rows_for_keys((second,))
    assert _button_text(widget, row) == "Configure…"
    assert _saved_cycles(widget, second) is None


@pytest.mark.parametrize("tab", (0, 1))
@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_an_edited_rows_parameters_survive_save_and_reopen(qapp, widget_type, tab) -> None:
    widget, _first, second, fresh = _configured_sweep(widget_type, tab)
    _type_value(widget, 1, widget._CODEC.format(fresh))
    sweeps = [SweepTab(sweep_id=t.sweep_id, name=t.name) for t in widget._tab_states]
    state = widget.collect_state()

    reopened = widget_type()
    reopened.set_sweeps(
        sweeps,
        widget.shown_sweep_id(),
        states={UUID(raw): rows for raw, rows in state["sweep_forms"].items()},
        reset=True,
    )

    (row,) = reopened._rows_for_keys((fresh,))
    assert _run_cycles(reopened, fresh) == 77
    assert _saved_cycles(reopened, second) is None
    assert _button_text(reopened, row) == "Configured…"
    # The top-level fields (one sweep's page) say the same.
    single = widget_type()
    single.set_form_state(state)
    assert _run_cycles(single, fresh) == 77


@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_a_row_saved_while_its_value_is_text_is_not_saved_with_its_old_value(
    qapp, widget_type
) -> None:
    # A row whose value does not parse is not saved, as before; the parameters
    # it keeps while open are not saved under its old value either.
    widget, _first, second, _fresh = _configured_sweep(widget_type, 0)
    _type_value(widget, 1, "abc")

    reopened = widget_type()
    reopened.set_form_state(widget.collect_state())

    assert second not in reopened._collect_keys(strict=False)
    assert reopened.collect_state()[reopened._ROWS_STATE_FIELD] == []


@pytest.mark.parametrize(
    ("widget_type", "typed", "shown", "key"),
    [
        (CutoffConvergenceWidget, "500.123456789", "500.123456789", 500.123456789),
        # Past the twelve significant figures a CASTEP input and job name write.
        (CutoffConvergenceWidget, "500.12345678901234", "500.123456789", 500.123456789),
        (CutoffConvergenceWidget, "500.0", "500", 500.0),
        (CutoffConvergenceWidget, "0500", "500", 500.0),
        (CutoffConvergenceWidget, "5e2", "500", 500.0),
        (KPointConvergenceWidget, "  5   5  5 ", "5 x 5 x 5", (5, 5, 5)),
        (KPointConvergenceWidget, "05x05x005", "5 x 5 x 5", (5, 5, 5)),
    ],
)
def test_a_value_typed_with_extra_digits_keeps_its_parameters_after_reopening(
    qapp, widget_type, typed, shown, key
) -> None:
    # The configured row is edited to a value typed in another form than the
    # column shows once reopened; the row is saved under the form it reopens with.
    widget, _first, _second, _fresh = _configured_sweep(widget_type, 0)
    _type_value(widget, 1, typed)
    assert _run_cycles(widget, key) == 77

    state = widget.collect_state()
    assert widget._CODEC.to_state(key) in state[widget._KEYS_STATE_FIELD]
    assert [entry[widget._ROW_KEY_FIELD] for entry in state[widget._ROWS_STATE_FIELD]] == [
        widget._CODEC.to_state(key)
    ]
    reopened = widget_type()
    reopened.set_form_state(state)

    (row,) = reopened._rows_for_keys((key,))
    assert reopened._table.item(row, reopened._KEY_COLUMN).text() == shown
    assert _button_text(reopened, row) == "Configured…"
    assert _run_cycles(reopened, key) == 77
    assert reopened.collect_state()[reopened._ROWS_STATE_FIELD] == state[widget._ROWS_STATE_FIELD]


def test_cutoffs_alike_to_twelve_significant_figures_are_one_value(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first row is edited to 360 with a difference past the figures a
    # cutoff is written to: it is the second row's value, and both share its
    # parameters, so the sweep is refused as listing a value twice.
    widget, _first, second, _fresh = _configured_sweep(CutoffConvergenceWidget, 0)
    warnings: list[str] = []
    monkeypatch.setattr(
        convergence_widget_module.QMessageBox,
        "warning",
        lambda _parent, title, _message: warnings.append(title),
    )

    _type_value(widget, 0, "360.0000000000001")

    assert _button_text(widget, 0) == _button_text(widget, 1) == "Configured…"
    assert _saved_cycles(widget, second) == 77
    assert widget.build_config() is None
    assert warnings == ["Duplicate cutoffs"]


@pytest.mark.parametrize(
    ("saved", "shown", "key"),
    [
        # As a project saved before the fix stored a row typed with more
        # figures than the column showed: it reopened as 500.12346.
        (500.123456789, "500.123456789", 500.123456789),
        # Past twelve significant figures, as a sum can leave a float.
        (360.00000000000006, "360", 360.0),
    ],
)
def test_a_cutoff_saved_with_extra_digits_reopens_with_its_parameters(
    qapp, saved, shown, key
) -> None:
    # ``cutoff_energies`` / ``cutoff_parameter_rows`` as saved.
    widget = CutoffConvergenceWidget()
    widget.set_form_state(
        {
            "name_prefix": "conv",
            "cutoff_energies": [300.0, saved],
            "cutoff_parameter_rows": [
                {
                    "cutoff": saved,
                    "params": {**widget._default_params, "max_scf_cycles": 77},
                    "added_advanced": ["max_scf_cycles"],
                }
            ],
        }
    )

    texts = [widget._table.item(row, 0).text() for row in range(widget._table.rowCount())]
    assert texts == ["300", shown]
    assert _button_text(widget, 1) == "Configured…"
    assert _run_cycles(widget, key) == 77
    state = widget.collect_state()
    assert state["cutoff_energies"] == [300.0, key]
    assert [entry["cutoff"] for entry in state["cutoff_parameter_rows"]] == [key]


def test_a_legacy_override_saved_with_extra_digits_reopens_with_it(qapp) -> None:
    # Legacy ``shared_params`` / ``overrides``, keyed by the cutoff as saved.
    widget = CutoffConvergenceWidget()
    widget.set_form_state(
        {
            "name_prefix": "conv",
            "cutoff_energies": [300.0, 360.00000000000006],
            "shared_params": {"task": "SINGLEPOINT", "max_scf_cycles": 70},
            "overrides": [{"cutoffs": [360.00000000000006], "params": {"max_scf_cycles": 120}}],
        }
    )

    assert _run_cycles(widget, 300.0) == 70
    assert _run_cycles(widget, 360.0) == 120


def test_two_saved_cutoffs_alike_to_twelve_figures_reopen_as_one_row(qapp) -> None:
    # As for a cutoff saved twice, the later saved row's parameters are kept.
    widget = CutoffConvergenceWidget()
    widget.set_form_state(
        {
            "cutoff_energies": [360.0, 360.00000000000006],
            "cutoff_parameter_rows": [
                {"cutoff": cutoff, "params": {**widget._default_params, "max_scf_cycles": cycles}}
                for cutoff, cycles in ((360.0, 77), (360.00000000000006, 55))
            ],
        }
    )

    assert widget._table.rowCount() == 1
    assert _run_cycles(widget, 360.0) == 55


@pytest.mark.parametrize(
    ("widget_type", "keys", "one", "several"),
    [
        (
            CutoffConvergenceWidget,
            (300.0, 360.0, 420.0),
            "Included cutoffs: 300 eV",
            "Included cutoffs: 300 eV, 360 eV, 420 eV",
        ),
        (
            KPointConvergenceWidget,
            ((2, 2, 2), (3, 3, 3), (4, 4, 4)),
            "Included grids: 2 x 2 x 2",
            "Included grids: 2 x 2 x 2, 3 x 3 x 3, 4 x 4 x 4",
        ),
    ],
)
def test_sweep_parameter_dialog_names_the_rows_it_opens_for(
    qapp, widget_type, keys, one, several, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = widget_type()
    for key in keys:
        widget._add_row(key)
    widget.show()

    check_dialog_names_rows(
        monkeypatch,
        widget._table,
        configure_column=widget._CONFIGURE_COLUMN,
        batch_button=widget._batch_configure_button,
        one=one,
        several=several,
    )
    widget.close()


def test_sweep_parameter_dialog_counts_rows_past_the_third(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = CutoffConvergenceWidget()
    for cutoff in (300.0, 360.0, 420.0, 480.0, 540.0):
        widget._add_row(cutoff)
    widget.show()
    opened = record_parameter_dialog_intros(monkeypatch)

    select_table_rows(widget._table, range(5))
    QTest.mouseClick(widget._batch_configure_button, Qt.MouseButton.LeftButton)

    every = "Included cutoffs: 300 eV, 360 eV, 420 eV, 480 eV, 540 eV"
    assert opened == [
        DialogIntro("Included cutoffs: 300 eV, 360 eV, 420 eV and\u00a02\u00a0more", every, every)
    ]
    widget.close()


def test_kpoint_parameter_dialog_names_the_grids_in_table_order(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = KPointConvergenceWidget()
    for grid in ((3, 1, 1), (2, 2, 2), (1, 1, 12), (1, 2, 12)):
        widget._add_row(grid)
    widget.show()
    opened = record_parameter_dialog_intros(monkeypatch)
    shown = [widget._table.item(row, widget._KEY_COLUMN).text() for row in range(4)]

    select_table_rows(widget._table, range(4))
    QTest.mouseClick(widget._batch_configure_button, Qt.MouseButton.LeftButton)

    assert [intro.text for intro in opened] == [
        f"Included grids: {', '.join(shown[:3])} and\u00a01\u00a0more"
    ]
    widget.close()


def test_cutoff_unconfigured_row_omits_spin_polarized_and_explicit_false_writes_it(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.app.convergence_adapter import expand_convergence_jobs
    from mufinder.castep_io import write_param
    from mufinder.workflow import structure_to_spec
    from tests.support.structures import host_structure

    structure = structure_to_spec(host_structure())
    widget = CutoffConvergenceWidget()
    widget._add_row(300.0)

    # Accepting Configure… untouched keeps the row unconfigured and omits SPIN_POLARIZED.
    monkeypatch.setattr(ParameterDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted)
    widget._open_parameter_dialog((300.0,))
    assert not widget._is_customized(300.0)

    config = widget.build_config()
    assert config is not None
    (job,) = expand_convergence_jobs(structure=structure, config=config).jobs
    assert "SPIN_POLARIZED" not in write_param(job.param_file)

    # Explicitly selecting False marks the row configured and emits SPIN_POLARIZED : FALSE.
    def _set_false(dialog: ParameterDialog) -> int:
        dialog._rows["spin_polarized"].editor.set_value(False)  # type: ignore[union-attr]
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ParameterDialog, "exec", _set_false)
    widget._open_parameter_dialog((300.0,))
    assert widget._is_customized(300.0)
    assert widget._effective_params_for_key(300.0)["spin_polarized"] is False

    config_false = widget.build_config()
    assert config_false is not None
    (job_false,) = expand_convergence_jobs(structure=structure, config=config_false).jobs
    assert "SPIN_POLARIZED : FALSE" in write_param(job_false.param_file)

    # Resetting Spin Polarized back to Unspecified returns the row to unconfigured.
    def _reset_spin(dialog: ParameterDialog) -> int:
        dialog._reset_parameter("spin_polarized")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ParameterDialog, "exec", _reset_spin)
    widget._open_parameter_dialog((300.0,))
    assert not widget._is_customized(300.0)
    assert "spin_polarized" not in widget._effective_params_for_key(300.0)


def test_cutoff_saved_project_with_explicit_spin_polarized_roundtrips(qapp) -> None:
    widget = CutoffConvergenceWidget()
    state = {
        "name_prefix": "conv",
        "range": {"start": 300.0, "stop": 500.0, "step": 100.0},
        "cutoff_energies": [300.0, 400.0],
        "cutoff_parameter_rows": [
            {
                "cutoff": 300.0,
                "params": {"task": "SINGLEPOINT", "spin_polarized": False},
                "added_advanced": [],
            },
            {
                "cutoff": 400.0,
                "params": {"task": "SINGLEPOINT", "spin_polarized": True},
                "added_advanced": [],
            },
        ],
    }

    widget.set_form_state(state)

    assert widget._effective_params_for_key(300.0)["spin_polarized"] is False
    assert widget._effective_params_for_key(400.0)["spin_polarized"] is True
    assert widget.collect_state()["cutoff_parameter_rows"] == state["cutoff_parameter_rows"]


@pytest.mark.parametrize("widget_type", _SWEEP_WIDGETS)
def test_sweep_status_colors_follow_theme_on_inactive_tabs(
    restore_app_theme, widget_type: type[SweepConvergenceWidget]
) -> None:
    qapp = restore_app_theme
    apply_theme(qapp, THEME_DARK)
    qapp.processEvents()
    widget = widget_type()
    try:
        sweeps = (
            SweepTab(sweep_id=uuid4(), name="Sweep 1"),
            SweepTab(sweep_id=uuid4(), name="Sweep 2"),
        )
        first_key, second_key = _keys_for(widget_type)

        # Populate Sweep 2 while active, then switch to Sweep 1 so Sweep 2 is genuinely hidden.
        widget.set_sweeps(sweeps, sweeps[1].sweep_id)
        widget._add_row(first_key)
        widget._add_row(second_key)
        widget.set_runtime_states(
            {
                first_key: SweepPointRunState(status="running"),
                second_key: SweepPointRunState(status="queued"),
            }
        )

        widget.set_sweeps(sweeps, sweeps[0].sweep_id)
        widget._add_row(first_key)
        widget._add_row(second_key)
        widget.set_runtime_states(
            {
                first_key: SweepPointRunState(status="completed"),
                second_key: SweepPointRunState(status="failed"),
            }
        )

        assert widget.shown_sweep_name() == "Sweep 1"
        assert [
            widget._tab_states[0].table.item(row, widget._STATUS_COLUMN).text()
            for row in range(widget._tab_states[0].table.rowCount())
        ] == ["completed", "failed"]
        assert [
            widget._tab_states[1].table.item(row, widget._STATUS_COLUMN).text()
            for row in range(widget._tab_states[1].table.rowCount())
        ] == ["running", "queued"]

        tab_changes: list[object] = []
        widget.sweep_shown.connect(tab_changes.append)

        for mode in (THEME_LIGHT, THEME_DARK):
            apply_theme(qapp, mode)
            qapp.processEvents()
            assert widget.shown_sweep_name() == "Sweep 1"
            assert tab_changes == []
            for tab in widget._tab_states:
                for row in range(tab.table.rowCount()):
                    item = tab.table.item(row, widget._STATUS_COLUMN)
                    assert item is not None
                    assert (
                        item.foreground().color().name() == status_brush(item.text()).color().name()
                    ), (tab.name, mode, row, item.text())
    finally:
        widget.close()
