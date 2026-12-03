"""Tests for k-point convergence configuration widget."""

from __future__ import annotations

from uuid import uuid4

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtGui import QAccessible
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QPushButton,
)

import mufinder.app.kpoint_convergence_widget as kpoint_widget_module
import mufinder.app.sweep_convergence_widget as sweep_widget_module
from mufinder.app import workflow_table_utils
from mufinder.app.convergence_types import KPOINT_GRID_CODEC, SweepPointRunState
from mufinder.app.kpoint_convergence_widget import (
    KPointConvergenceWidget,
    KPointGridDialog,
    KPointSpacingDialog,
)
from mufinder.app.param_dialog import ParameterDialog
from mufinder.castep_io.types import ValueWithUnit
from mufinder.science.kpoint_grids import generate_kpoint_grids
from tests.support.qt import (
    answer_next_message_box,
    click_button,
    open_and_take_focus,
    pump_until,
    select_table_rows,
)
from tests.support.row_menu import (
    ENDED_ROW_STATUSES,
    assert_offers_no_reset,
    install_fake_menu,
    open_row_menu,
    trigger,
)


def _table_grids(widget: KPointConvergenceWidget) -> list[tuple[int, int, int]]:
    values: list[tuple[int, int, int]] = []
    for row in range(widget._table.rowCount()):
        item = widget._table.item(row, widget._KEY_COLUMN)
        if item is None:
            continue
        values.append(widget._CODEC.parse(item.text()))
    return values


def test_kpoint_widget_generates_grids_from_spacing(qapp, monkeypatch: pytest.MonkeyPatch) -> None:
    widget = KPointConvergenceWidget()
    widget.set_generation_context(
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 8.0]],
    )

    monkeypatch.setattr(
        kpoint_widget_module.KPointSpacingDialog,
        "exec",
        lambda _self: QDialog.DialogCode.Accepted,
    )
    monkeypatch.setattr(kpoint_widget_module.KPointSpacingDialog, "spacing", lambda _self: 0.1)

    widget._open_generator_dialog()

    assert _table_grids(widget) == [(1, 1, 1), (2, 1, 1), (2, 2, 1), (3, 2, 2)]


def test_kpoint_widget_build_config_returns_kpoint_sweep(qapp) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    widget._add_row((3, 3, 2))

    config = widget.build_config()

    assert config is not None
    assert config.sweep_parameter == "kpoint_mp_grid"
    assert config.sweep_values == ((2, 2, 2), (3, 3, 2))


def test_kpoint_widget_defaults_include_generate_symmetry(qapp) -> None:
    widget = KPointConvergenceWidget()

    assert widget._default_params["task"] == "SINGLEPOINT"
    assert widget._default_params["xc_functional"] == "LDA"
    assert widget._default_params["basis_precision"] == "FINE"
    assert widget._default_params["symmetry_generate"] is True


def test_kpoint_widget_updates_runtime_and_examine_enablement(qapp) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    widget._add_row((3, 3, 2))

    widget.set_runtime_states(
        {
            (2, 2, 2): SweepPointRunState(status="completed", total_energy=-10.0, max_force=0.2),
            (3, 3, 2): SweepPointRunState(status="completed", total_energy=-10.01, max_force=0.19),
        }
    )

    assert widget._examine_button.isEnabled() is True


def test_kpoint_spacing_dialog_round_trip_state(qapp) -> None:
    dialog = KPointSpacingDialog({"spacing": 0.25})

    assert dialog.spacing() == pytest.approx(0.25)
    assert dialog.defaults_state() == {"spacing": pytest.approx(0.25)}


_LATTICE = [[4.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 8.0]]
# The grids the generator lists for _LATTICE down to a spacing of 0.1 Å⁻¹.
_GRIDS_AT_0_1 = [(1, 1, 1), (2, 1, 1), (2, 2, 1), (3, 2, 2)]


def test_kpoint_spacing_dialog_writes_its_unit_as_inverse_angstrom(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    dialog = KPointSpacingDialog({"spacing": 0.1}, lattice=_LATTICE)
    form = dialog.findChild(QFormLayout)
    label = form.labelForField(dialog._spacing)
    warnings: list[str] = []
    monkeypatch.setattr(
        kpoint_widget_module.QMessageBox,
        "warning",
        lambda _parent, _title, message: warnings.append(message),
    )

    dialog._spacing.setText("20")
    dialog._buttons.button(QDialogButtonBox.StandardButton.Ok).click()

    assert label.text() == "Minimum spacing (Å⁻¹)"
    assert label.buddy() is dialog._spacing
    name = QAccessible.queryAccessibleInterface(dialog._spacing).text(QAccessible.Text.Name)
    assert name == "Minimum spacing (Å⁻¹)"
    assert "in Å⁻¹" in dialog._spacing.toolTip()
    assert dialog._count.text() == "Type a minimum spacing between 0.001 and 10 Å⁻¹."
    assert warnings == ["Type a minimum spacing between 0.001 and 10 Å⁻¹."]
    texts = [label.text(), dialog._spacing.toolTip(), dialog._count.text(), *warnings]
    assert not [text for text in texts if "Ang" in text]


def test_kpoint_spacing_dialog_has_no_replace_box(qapp) -> None:
    dialog = KPointSpacingDialog({"spacing": 0.1}, lattice=_LATTICE)

    assert dialog.findChildren(QCheckBox) == []


@pytest.mark.parametrize(
    ("listed", "expected"),
    [
        ((), "Adds 4 grids."),
        (((2, 1, 1), (5, 5, 5)), "Adds 3 grids; 1 is already listed."),
        (((1, 1, 1), (2, 1, 1), (2, 2, 1)), "Adds 1 grid; 3 are already listed."),
        (tuple(_GRIDS_AT_0_1), "Adds nothing: 4 grids are already listed."),
    ],
)
def test_kpoint_spacing_dialog_counts_new_and_listed_grids(qapp, listed, expected) -> None:
    dialog = KPointSpacingDialog({"spacing": 0.1}, lattice=_LATTICE, listed=listed)

    assert dialog._count.text() == expected
    assert dialog._count.accessibleName() == expected
    assert not dialog._count.isHidden()


def test_kpoint_spacing_dialog_count_follows_the_spacing(qapp) -> None:
    dialog = KPointSpacingDialog({"spacing": 0.1}, lattice=_LATTICE, listed=_GRIDS_AT_0_1)

    dialog._spacing.setText("0.5")
    assert dialog._count.text() == "Adds nothing: 1 grid is already listed."

    dialog._spacing.setText("0.05")
    assert dialog._count.text().startswith("Adds ")
    assert dialog._count.text().endswith("; 4 are already listed.")


def test_kpoint_spacing_dialog_without_a_cell_hides_the_count(qapp) -> None:
    dialog = KPointSpacingDialog({"spacing": 0.1})

    assert dialog._count.isHidden()


def test_kpoint_widget_generator_counts_the_listed_grids(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = KPointConvergenceWidget()
    widget.set_generation_context(lattice_vectors=_LATTICE)
    widget.set_form_state({"range": {"spacing": 0.1}, "kpoint_grids": [[2, 2, 1], [6, 6, 6]]})
    counts: list[str] = []

    def _exec(dialog) -> QDialog.DialogCode:
        counts.append(dialog._count.text())
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(kpoint_widget_module.KPointSpacingDialog, "exec", _exec)

    widget._open_generator_dialog()

    assert counts == ["Adds 3 grids; 1 is already listed."]
    assert _table_grids(widget) == [*_GRIDS_AT_0_1, (6, 6, 6)]


def test_kpoint_spacing_default_is_0_04(qapp) -> None:
    dialog = KPointSpacingDialog()
    widget = KPointConvergenceWidget()

    assert dialog.spacing() == pytest.approx(0.04)
    assert widget.collect_state()["range"]["spacing"] == pytest.approx(0.04)

    widget.set_form_state({})

    assert widget.collect_state()["range"]["spacing"] == pytest.approx(0.04)


def test_kpoint_spacing_saved_in_a_project_outlives_the_default(qapp) -> None:
    widget = KPointConvergenceWidget()

    widget.set_form_state({"range": {"spacing": 0.02}})

    assert widget.collect_state()["range"]["spacing"] == pytest.approx(0.02)


def test_kpoint_grid_dialog_enforces_integer_triplet(qapp) -> None:
    dialog = KPointGridDialog((2, 3, 4))

    assert dialog.grid() == (2, 3, 4)
    ok_button = dialog._buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert ok_button is not None
    assert ok_button.isEnabled() is True

    dialog._nx.setText("")
    assert ok_button.isEnabled() is False

    dialog._nx.setText("5")
    assert ok_button.isEnabled() is True
    assert dialog.grid() == (5, 3, 4)


def test_kpoint_widget_open_add_grid_dialog_adds_row_on_accept(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = KPointConvergenceWidget()

    monkeypatch.setattr(
        kpoint_widget_module.KPointGridDialog, "exec", lambda _self: QDialog.DialogCode.Accepted
    )
    monkeypatch.setattr(kpoint_widget_module.KPointGridDialog, "grid", lambda _self: (4, 4, 2))

    widget._on_add_clicked()

    assert _table_grids(widget) == [(4, 4, 2)]


@pytest.mark.parametrize(
    ("listed", "expected"),
    [
        ([], (1, 1, 1)),
        ([(1, 1, 1)], (2, 2, 2)),
        ([(3, 3, 4)], (4, 4, 5)),
        # Added out of order: the next grid up from the largest.
        ([(3, 3, 3), (4, 4, 4), (2, 2, 2)], (5, 5, 5)),
        # The largest by k-point count, not by its first axis.
        ([(4, 1, 1), (2, 2, 2)], (3, 3, 3)),
        ([(1, 1, 1), (1, 1, 1)], (2, 2, 2)),
    ],
)
def test_add_grid_dialog_prefills_the_next_unlisted_grid_up(
    qapp, monkeypatch: pytest.MonkeyPatch, listed, expected
) -> None:
    widget = KPointConvergenceWidget()
    for grid in listed:
        widget._add_row(grid)
    # OK without editing: the dialog's real pre-filled grid is what gets added.
    monkeypatch.setattr(
        kpoint_widget_module.KPointGridDialog, "exec", lambda _self: QDialog.DialogCode.Accepted
    )

    widget._on_add_clicked()

    assert _table_grids(widget) == sorted([*listed, expected], key=KPOINT_GRID_CODEC.order)


def test_add_grid_dialog_accepted_unedited_leaves_the_sweep_runnable(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    warnings: list[str] = []
    monkeypatch.setattr(
        kpoint_widget_module.KPointGridDialog, "exec", lambda _self: QDialog.DialogCode.Accepted
    )
    monkeypatch.setattr(
        kpoint_widget_module.QMessageBox,
        "warning",
        lambda _parent, title, _message: warnings.append(title),
    )

    widget._on_add_clicked()

    assert widget.build_config() is not None
    assert warnings == []


def test_kpoint_widget_open_add_grid_dialog_ignores_cancel(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = KPointConvergenceWidget()

    monkeypatch.setattr(
        kpoint_widget_module.KPointGridDialog, "exec", lambda _self: QDialog.DialogCode.Rejected
    )

    widget._on_add_clicked()

    assert _table_grids(widget) == []


def test_kpoint_widget_applies_project_defaults_to_row_defaults(qapp) -> None:
    widget = KPointConvergenceWidget()
    schema_default = widget._default_params["xc_functional"]

    widget.set_xc_functional_default("PBE")
    widget.set_cutoff_default(450.0)

    assert widget._default_params["xc_functional"] == "PBE"
    widget.set_xc_functional_default(None)
    assert widget._default_params["xc_functional"] == schema_default
    assert widget._default_params["cut_off_energy"] == ValueWithUnit(450.0, "eV")
    assert "basis_precision" not in widget._default_params


def test_kpoint_widget_cutoff_default_clears_conflicting_basis_precision(qapp) -> None:
    widget = KPointConvergenceWidget()
    assert widget._default_params["basis_precision"] == "FINE"

    widget.set_cutoff_default(340.0)

    assert widget._default_params["cut_off_energy"] == ValueWithUnit(340.0, "eV")
    assert "basis_precision" not in widget._default_params


def test_kpoint_widget_unconfigured_grid_builds_valid_config_after_cutoff_set(qapp) -> None:
    # Regression test:
    # an unconfigured grid row must not inherit both cut_off_energy and the
    # mutually-exclusive basis_precision schema default once a project
    # cutoff energy has been determined.
    widget = KPointConvergenceWidget()
    widget.set_cutoff_default(800.0)
    widget._add_row((2, 2, 2))

    config = widget.build_config()

    assert config is not None
    assert config.shared_params["cut_off_energy"] == ValueWithUnit(800.0, "eV")
    assert "basis_precision" not in config.shared_params


def test_kpoint_widget_set_cutoff_default_none_restores_basis_precision(qapp) -> None:
    widget = KPointConvergenceWidget()

    widget.set_form_state({"kpoint_grids": [[2, 2, 2]]})

    widget.set_cutoff_default(340.0)
    widget.set_cutoff_default(None)

    config = widget.build_config()
    assert config is not None
    assert config.shared_params["basis_precision"] == "FINE"
    assert "cut_off_energy" not in config.shared_params


def test_kpoint_widget_simulation_cell_combo_emits_expected_signals(qapp) -> None:
    widget = KPointConvergenceWidget()

    selected: list[str] = []
    used_unit_cell: list[bool] = []
    widget.simulation_cell_selection_requested.connect(lambda value: selected.append(str(value)))
    widget.simulation_cell_use_unit_cell_requested.connect(lambda: used_unit_cell.append(True))

    widget.set_simulation_cell_options(
        summary="ready",
        assets=[{"label": "2x2x2", "structure_id": "abc"}],
        selected_structure_id="abc",
        enabled=True,
    )
    widget._simulation_cell_combo.setCurrentIndex(0)
    widget._simulation_cell_combo.setCurrentIndex(1)

    assert used_unit_cell
    assert selected == ["abc"]


def test_kpoint_widget_open_spacing_dialog_requires_generation_context(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = KPointConvergenceWidget()

    warnings: list[str] = []
    monkeypatch.setattr(
        kpoint_widget_module.QMessageBox,
        "warning",
        lambda _parent, title, _message: warnings.append(title),
    )

    widget._open_generator_dialog()

    assert warnings == ["No simulation cell"]


def test_kpoint_widget_open_spacing_dialog_handles_reject_and_generation_error(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = KPointConvergenceWidget()
    widget.set_generation_context(
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
    )

    monkeypatch.setattr(
        kpoint_widget_module.KPointSpacingDialog,
        "exec",
        lambda _self: QDialog.DialogCode.Rejected,
    )
    monkeypatch.setattr(
        kpoint_widget_module.KPointSpacingDialog,
        "defaults_state",
        lambda _self: {"spacing": 0.2},
    )

    widget._open_generator_dialog()
    assert widget._range_state == {"spacing": 0.2}

    monkeypatch.setattr(
        kpoint_widget_module.KPointSpacingDialog,
        "exec",
        lambda _self: QDialog.DialogCode.Accepted,
    )
    monkeypatch.setattr(kpoint_widget_module.KPointSpacingDialog, "spacing", lambda _self: 0.2)
    monkeypatch.setattr(
        kpoint_widget_module,
        "generate_kpoint_grids",
        lambda _lattice, _spacing: (_ for _ in ()).throw(ValueError("bad spacing")),
    )

    warnings: list[str] = []
    monkeypatch.setattr(
        kpoint_widget_module.QMessageBox,
        "warning",
        lambda _parent, title, _message: warnings.append(title),
    )

    widget._open_generator_dialog()

    assert warnings == ["Grid generation failed"]


def test_kpoint_widget_open_spacing_dialog_merges_existing_grids(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((1, 1, 1))
    widget.set_generation_context(
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
    )

    monkeypatch.setattr(
        kpoint_widget_module.KPointSpacingDialog,
        "exec",
        lambda _self: QDialog.DialogCode.Accepted,
    )
    monkeypatch.setattr(kpoint_widget_module.KPointSpacingDialog, "spacing", lambda _self: 0.15)
    monkeypatch.setattr(
        kpoint_widget_module,
        "generate_kpoint_grids",
        lambda _lattice, _spacing: ((1, 1, 1), (2, 2, 2)),
    )

    widget._open_generator_dialog()

    assert _table_grids(widget) == [(1, 1, 1), (2, 2, 2)]


def test_kpoint_widget_configure_selected_grids_handles_empty_selection(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = KPointConvergenceWidget()

    infos: list[str] = []
    monkeypatch.setattr(
        kpoint_widget_module.QMessageBox,
        "information",
        lambda _parent, title, _message: infos.append(title),
    )

    widget._configure_selected()

    assert infos == ["No grids selected"]


def test_kpoint_widget_configure_button_reopens_after_first_use(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test: the per-row Configure button must stay
    clickable after being used once, regardless of whether the dialog was
    accepted or dismissed."""
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))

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


def test_kpoint_widget_open_grid_parameter_dialog_applies_to_all_selected(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    widget._add_row((3, 3, 2))

    monkeypatch.setattr(
        ParameterDialog,
        "exec",
        lambda _self: QDialog.DialogCode.Accepted,
    )
    monkeypatch.setattr(
        ParameterDialog,
        "collect_values",
        lambda _self: {"task": "SINGLEPOINT", "xc_functional": "PBE", "max_scf_cycles": 75},
    )
    monkeypatch.setattr(
        ParameterDialog,
        "advanced_names",
        lambda _self: ("basis_precision",),
    )

    widget._open_parameter_dialog(((2, 2, 2), (3, 3, 2)))

    assert widget._parameter_values[(2, 2, 2)]["xc_functional"] == "PBE"
    assert widget._parameter_values[(3, 3, 2)]["xc_functional"] == "PBE"
    assert widget._added_advanced[(2, 2, 2)] == {"basis_precision"}


def test_kpoint_widget_queued_grid_parameter_dialog_is_read_only(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    widget._parameter_values[(2, 2, 2)] = {"max_scf_cycles": 50}
    widget.set_runtime_states({(2, 2, 2): SweepPointRunState(status="queued")})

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

    widget._open_parameter_dialog(((2, 2, 2),))

    assert observed == {"read_only": True, "title": "Inspect K-point parameters"}
    assert widget._parameter_values[(2, 2, 2)]["max_scf_cycles"] == 50
    configure_button = widget._table.cellWidget(0, widget._CONFIGURE_COLUMN)
    assert isinstance(configure_button, QPushButton)
    assert configure_button.text() == "Configured…"


def test_kpoint_widget_cancelled_grid_parameters_are_editable(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    widget._parameter_values[(2, 2, 2)] = {"max_scf_cycles": 50}
    widget.set_runtime_states({(2, 2, 2): SweepPointRunState(status="cancelled")})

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

    widget._open_parameter_dialog(((2, 2, 2),))

    assert observed == {"read_only": False, "title": "Configure K-point parameters"}
    assert widget._parameter_values[(2, 2, 2)]["max_scf_cycles"] == 99


def test_kpoint_widget_parameter_dialog_prefers_cutoff_and_shows_spin_polarized(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    widget.set_cutoff_default(340.0)

    observed: dict[str, object] = {}

    def fake_exec(dialog) -> int:
        observed["rows"] = set(dialog._rows)
        observed["cutoff_checked"] = bool(dialog._rows["cut_off_energy"].radio.isChecked())
        observed["spin_default"] = (
            dialog._rows["spin_polarized"].editor.value()  # type: ignore[union-attr]
            if dialog._rows["spin_polarized"].editor is not None
            else None
        )
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(ParameterDialog, "exec", fake_exec)

    widget._open_parameter_dialog(((2, 2, 2),))

    rows = observed["rows"]
    assert isinstance(rows, set)
    assert "basis_precision" in rows
    assert "cut_off_energy" in rows
    assert "spin_polarized" in rows
    assert "symmetry_generate" in rows
    assert observed["cutoff_checked"] is True
    assert observed["spin_default"] is None


def test_kpoint_widget_parameter_dialog_places_kpoint_below_basis_controls(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    widget._added_advanced[(2, 2, 2)] = {"cut_off_energy"}

    observed: dict[str, object] = {}

    def fake_exec(dialog) -> int:
        names = dialog._visible_names()
        observed["names"] = names
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(ParameterDialog, "exec", fake_exec)

    widget._open_parameter_dialog(((2, 2, 2),))

    names = observed.get("names")
    assert isinstance(names, list)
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


def test_kpoint_widget_remove_grids_prunes_configs(qapp) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    widget._add_row((3, 3, 2))
    widget._set_parameter_values(
        (2, 2, 2),
        {"task": "SINGLEPOINT", "xc_functional": "PBE"},
        set(),
    )

    widget.remove_keys([(2, 2, 2)])

    assert (2, 2, 2) not in widget._parameter_values
    assert _table_grids(widget) == [(3, 3, 2)]


def test_kpoint_widget_delete_shortcut_requests_selected_grid_removal(qapp) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    widget._add_row((3, 3, 2))
    requested: list[list[tuple[int, int, int]]] = []
    widget.remove_grid_requested.connect(lambda grids: requested.append(list(grids)))

    widget._table.selectRow(1)
    widget._delete_shortcut.activated.emit()

    assert requested == [[(3, 3, 2)]]


def test_kpoint_widget_backspace_shortcut_requests_current_grid_removal(qapp) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    requested: list[list[tuple[int, int, int]]] = []
    widget.remove_grid_requested.connect(lambda grids: requested.append(list(grids)))

    widget._table.setCurrentCell(0, widget._KEY_COLUMN)
    widget._backspace_shortcut.activated.emit()

    assert requested == [[(2, 2, 2)]]


def test_kpoint_widget_delete_key_requests_selected_grid_from_child_focus(qapp) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    widget._add_row((3, 3, 2))
    requested: list[list[tuple[int, int, int]]] = []
    widget.remove_grid_requested.connect(lambda grids: requested.append(list(grids)))
    configure_button = widget._table.cellWidget(0, widget._CONFIGURE_COLUMN)
    assert isinstance(configure_button, QPushButton)

    widget.show()
    widget._table.selectRow(0)
    configure_button.setFocus()
    qapp.processEvents()
    QTest.keyClick(configure_button, Qt.Key.Key_Delete)

    assert requested == [[(2, 2, 2)]]


def test_kpoint_widget_build_config_warns_for_invalid_grids_and_duplicates(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = KPointConvergenceWidget()
    warnings: list[str] = []
    monkeypatch.setattr(
        kpoint_widget_module.QMessageBox,
        "warning",
        lambda _parent, title, _message: warnings.append(title),
    )

    assert widget.build_config() is None

    widget._add_row((2, 2, 2))
    widget._add_row((2, 2, 2))
    assert widget.build_config() is None

    widget._table.item(0, widget._KEY_COLUMN).setText("bad")
    assert widget.build_config() is None

    assert warnings == ["No grids", "Duplicate grids", "Invalid grid list"]


def test_kpoint_widget_build_config_warns_for_invalid_parameter_values(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))

    warnings: list[str] = []
    monkeypatch.setattr(
        kpoint_widget_module.QMessageBox,
        "warning",
        lambda _parent, title, _message: warnings.append(title),
    )
    monkeypatch.setattr(
        sweep_widget_module,
        "validate_gui_values",
        lambda *_args, **_kwargs: ["bad value"],
    )

    assert widget.build_config() is None
    assert warnings == ["Invalid parameters"]


def test_kpoint_widget_submit_actions_configure_then_submit(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))

    configured: list[object] = []
    local_submits: list[list[tuple[int, int, int]]] = []
    cluster_submits: list[list[tuple[int, int, int]]] = []
    widget.configure_requested.connect(lambda payload: configured.append(payload))
    widget.submit_local_requested.connect(lambda payload: local_submits.append(list(payload)))
    widget.submit_cluster_requested.connect(lambda payload: cluster_submits.append(list(payload)))

    # The run buttons follow the added row once the event loop runs.
    QApplication.processEvents()
    widget._run_local_button.click()
    widget._run_cluster_button.click()

    assert [config.sweep_values for config in configured] == [((2, 2, 2),), ((2, 2, 2),)]
    assert configured[0].sweep_parameter == "kpoint_mp_grid"
    assert local_submits == [[(2, 2, 2)]]
    assert cluster_submits == [[(2, 2, 2)]]


def test_kpoint_widget_run_with_nothing_selected_runs_every_row(qapp) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    widget._add_row((3, 3, 3))
    widget._table.clearSelection()
    local: list[object] = []
    cluster: list[object] = []
    widget.submit_local_requested.connect(local.append)
    widget.submit_cluster_requested.connect(cluster.append)

    assert widget._run_local_button.text() == "Run all locally"
    assert widget._run_cluster_button.text() == "Run all on cluster"
    widget._run_local_selected()
    widget._run_cluster_selected()

    assert local == [[(2, 2, 2), (3, 3, 3)]]
    assert cluster == [[(2, 2, 2), (3, 3, 3)]]

    widget._table.selectRow(1)
    assert widget._run_local_button.text() == "Run selected locally"
    assert widget._run_cluster_button.text() == "Run selected on cluster"
    widget._run_local_selected()
    assert local[-1] == [(3, 3, 3)]


def test_kpoint_widget_set_form_state_restores_structured_values(qapp) -> None:
    widget = KPointConvergenceWidget()
    state = {
        "name_prefix": "kconv",
        "range": {"spacing": 0.2},
        "kpoint_grids": [[2, 2, 2]],
        "kpoint_parameter_rows": [
            {
                "grid": [2, 2, 2],
                "params": {
                    "task": "SINGLEPOINT",
                    "cut_off_energy": {"value": 520.0, "unit": "eV"},
                    "kpoint_mp_grid": [2, 2, 2],
                    "lattice_cart": {
                        "name": "lattice_cart",
                        "rows": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                    },
                },
                "added_advanced": ["max_scf_cycles"],
            }
        ],
        "generated_for_cell_id": "host",
        "generated_for_lattice": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    }

    widget.set_form_state(state)

    params = widget._parameter_values[(2, 2, 2)]
    assert isinstance(params["cut_off_energy"], ValueWithUnit)
    assert params["kpoint_mp_grid"] == (2, 2, 2)
    assert "lattice_cart" not in params
    assert widget._added_advanced[(2, 2, 2)] == {"max_scf_cycles"}


@pytest.mark.parametrize("status", ENDED_ROW_STATUSES)
def test_kpoint_widget_ended_row_menu_runs_configures_and_removes_without_reset(
    qapp, monkeypatch, status
) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    widget.set_runtime_states({(2, 2, 2): SweepPointRunState(status=status)})
    submitted: list[object] = []
    configured: list[object] = []
    removed: list[object] = []
    widget.submit_local_requested.connect(submitted.append)
    getattr(widget, widget._REMOVE_SIGNAL).connect(lambda keys: removed.append(keys))
    monkeypatch.setattr(widget, "_open_parameter_dialog", configured.append)
    install_fake_menu(monkeypatch)

    menu = open_row_menu(widget._table, row=0)

    assert_offers_no_reset(menu)
    trigger(menu, "Run local")
    trigger(menu, "Configure…")
    trigger(menu, "Remove")
    assert submitted == [[(2, 2, 2)]]
    assert configured == [((2, 2, 2),)]
    assert removed == [[(2, 2, 2)]]


def test_kpoint_widget_delete_shortcut_declined_requests_nothing(qapp, monkeypatch) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    widget._add_row((3, 3, 2))
    requested: list[object] = []
    widget.remove_grid_requested.connect(lambda grids: requested.append(grids))
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: False)

    widget._table.selectRow(1)
    widget._backspace_shortcut.activated.emit()

    assert requested == []


def test_kpoint_widget_removal_is_confirmed_once_per_request(
    qapp, confirmed_destructive_actions
) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    widget._add_row((3, 3, 2))
    requested: list[object] = []
    widget.remove_grid_requested.connect(lambda grids: requested.append(list(grids)))

    widget._request_removals((0, 1))
    widget._request_removals((0,), confirmed=True)

    assert requested == [[(2, 2, 2), (3, 3, 2)], [(2, 2, 2)]]
    assert [prompt["text"] for prompt in confirmed_destructive_actions] == ["Remove 2 grids?"]


def test_kpoint_widget_remove_grid_running_is_announced_but_not_cancelled_here(
    qapp, confirmed_destructive_actions
) -> None:
    # The controller cancels a removed row's job once its removal goes ahead.
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    widget._add_row((3, 3, 2))
    widget._add_row((4, 4, 3))
    widget.set_runtime_states(
        {
            (2, 2, 2): SweepPointRunState(status="running"),
            (3, 3, 2): SweepPointRunState(status="completed"),
            (4, 4, 3): SweepPointRunState(status="queued"),
        }
    )
    emitted: list[tuple[str, object]] = []
    widget.cancel_requested.connect(lambda keys: emitted.append(("cancel", list(keys))))
    widget.remove_grid_requested.connect(lambda grids: emitted.append(("remove", list(grids))))

    widget._request_removals((0, 1, 2))

    assert emitted == [("remove", [(2, 2, 2), (3, 3, 2), (4, 4, 3)])]
    assert confirmed_destructive_actions[0]["text"] == "Remove 3 grids?"
    assert confirmed_destructive_actions[0]["detail"] == (
        "2 jobs are queued or running and will be cancelled. 1 grid already has a submitted job."
    )


def test_kpoint_widget_declined_removal_cancels_nothing(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    widget.set_runtime_states({(2, 2, 2): SweepPointRunState(status="running")})
    emitted: list[object] = []
    widget.cancel_requested.connect(emitted.append)
    widget.remove_grid_requested.connect(lambda grids: emitted.append(grids))
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: False)

    widget._request_removals((0,))

    assert emitted == []


def test_kpoint_widget_remove_button_scope_prompt_names_running_jobs_without_reconfirming(
    qapp, confirmed_destructive_actions
) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    widget._add_row((3, 3, 2))
    widget.set_runtime_states({(2, 2, 2): SweepPointRunState(status="running")})
    requested: list[list[tuple[int, int, int]]] = []
    widget.remove_grid_requested.connect(lambda grids: requested.append(list(grids)))
    cancelled: list[object] = []
    widget.cancel_requested.connect(cancelled.append)

    try:
        open_and_take_focus(widget)
        select_table_rows(widget._table, (0, 1))
        seen = answer_next_message_box(click="All 2 selected rows")

        click_button(widget._table.cellWidget(1, widget._REMOVE_COLUMN))
        assert pump_until(lambda: "informative" in seen)
    finally:
        widget.close()

    assert seen["text"] == "Remove all 2 selected rows?"
    assert seen["informative"] == (
        "With 'All 2 selected rows', 1 job is queued or running and will be cancelled."
    )
    assert confirmed_destructive_actions == []
    assert requested == [[(2, 2, 2), (3, 3, 2)]]
    assert cancelled == []


def test_kpoint_widget_removes_an_unparseable_row_without_requesting_a_grid(
    qapp, confirmed_destructive_actions
) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    widget._add_row((3, 3, 2))
    widget._table.item(0, widget._KEY_COLUMN).setText("2 x 2")
    requested: list[object] = []

    def _remove(grids) -> None:
        # As the controller does once the removal goes ahead.
        requested.append(list(grids))
        widget.remove_keys(grids)

    widget.remove_grid_requested.connect(_remove)

    widget._request_removals((0, 1))

    assert _table_grids(widget) == []
    assert widget._table.rowCount() == 0
    assert requested == [[(3, 3, 2)]]
    assert [prompt["text"] for prompt in confirmed_destructive_actions] == ["Remove 2 grids?"]


def test_kpoint_widget_keeps_an_unparseable_row_when_the_removal_is_cancelled(
    qapp, confirmed_destructive_actions
) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    widget._add_row((3, 3, 2))
    widget._table.item(0, widget._KEY_COLUMN).setText("2 x 2")
    requested: list[object] = []
    # Cancelled at a file question: the controller removes nothing.
    widget.remove_grid_requested.connect(lambda grids: requested.append(list(grids)))

    widget._request_removals((0, 1))

    assert requested == [[(3, 3, 2)]]
    assert widget._table.rowCount() == 2
    assert widget._table.item(0, widget._KEY_COLUMN).text() == "2 x 2"


def test_kpoint_widget_locks_a_queued_grid_and_says_why(qapp) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    item = widget._table.item(0, widget._KEY_COLUMN)

    widget.set_runtime_states({(2, 2, 2): SweepPointRunState(status="queued")})

    assert not bool(item.flags() & Qt.ItemFlag.ItemIsEditable)
    assert item.toolTip().startswith("K-point grid is locked")
    assert widget._examine_button.toolTip().startswith("Need at least two completed grids")


@pytest.mark.parametrize("status", ["failed", "stopped", "cancelled", "defined"])
def test_a_grid_whose_row_holds_a_job_that_has_not_run_is_locked_and_says_why(
    qapp, status: str
) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    widget._add_row((3, 3, 3))
    item = widget._table.item(0, widget._KEY_COLUMN)

    widget.set_runtime_states(
        {
            (2, 2, 2): SweepPointRunState(status=status, job_id=uuid4()),
            (3, 3, 3): SweepPointRunState(status="ready"),
        }
    )

    assert not item.flags() & Qt.ItemFlag.ItemIsEditable
    assert item.toolTip() == (
        "K-point grid is locked once this row has a job.\n"
        "To change it, remove the row and add the grid again."
    )
    widget._table.editItem(item)
    assert widget._table.state() != QAbstractItemView.State.EditingState
    button = widget._table.cellWidget(0, widget._CONFIGURE_COLUMN)
    assert not button.toolTip().startswith("Inspect")
    assert widget._table.item(1, widget._KEY_COLUMN).flags() & Qt.ItemFlag.ItemIsEditable


def test_kpoint_widget_restores_a_configured_grid_missing_from_the_grid_list(qapp) -> None:
    widget = KPointConvergenceWidget()

    widget.set_form_state(
        {
            "kpoint_grids": [[2, 2, 2]],
            "kpoint_parameter_rows": [
                {"grid": [3, 3, 3], "params": {"task": "SINGLEPOINT", "max_scf_cycles": 70}},
                {"grid": "not a grid", "params": {"max_scf_cycles": 10}},
            ],
        }
    )

    assert _table_grids(widget) == [(2, 2, 2), (3, 3, 3)]
    assert widget._parameter_values[(3, 3, 3)]["max_scf_cycles"] == 70
    assert widget.collect_state()["kpoint_grids"] == [[2, 2, 2], [3, 3, 3]]


def test_a_form_saved_with_the_retired_generation_record_loads_and_saves_without_it(
    qapp,
) -> None:
    widget = KPointConvergenceWidget()
    widget.set_form_state(
        {
            "kpoint_grids": [[2, 2, 2]],
            "generated_for_cell_id": "host",
            "generated_for_lattice": [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        }
    )

    state = widget.collect_state()

    assert _table_grids(widget) == [(2, 2, 2)]
    assert state["kpoint_grids"] == [[2, 2, 2]]
    assert not {"generated_for_cell_id", "generated_for_lattice"} & set(state)
    assert not any("generated_for_cell_id" in rows for rows in state["sweep_forms"].values())


def test_grids_generated_after_the_cell_changes_use_the_new_cell_and_keep_the_listed_ones(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = KPointConvergenceWidget()
    widget.set_generation_context(lattice_vectors=_LATTICE)
    _generate_at(widget, monkeypatch, 0.1)
    listed = _table_grids(widget)
    other = [[8.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 8.0]]
    widget.set_generation_context(lattice_vectors=other)

    _generate_at(widget, monkeypatch, 0.1)

    grids = _table_grids(widget)
    assert set(listed) <= set(grids)
    assert set(generate_kpoint_grids(other, 0.1)) <= set(grids)
    assert not any(
        "different simulation cell" in label.text() for label in widget.findChildren(QLabel)
    )


@pytest.mark.parametrize("text", ["0.0", "", "20"])
def test_kpoint_spacing_count_reads_the_spacing_as_typed(qapp, text: str) -> None:
    dialog = KPointSpacingDialog({"spacing": 0.1}, lattice=_LATTICE)

    dialog._spacing.setText(text)

    assert dialog._count.text() == "Type a minimum spacing between 0.001 and 10 Å⁻¹."


def test_kpoint_spacing_count_is_not_listed_for_a_very_fine_grid(qapp) -> None:
    # A very short axis: at 0.001 Å⁻¹ its grid has thousands of k-points.
    dialog = KPointSpacingDialog(
        {"spacing": 0.001}, lattice=[[0.05, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
    )

    assert dialog._count.text().endswith(": too many to count here.")


def _generate_at(widget: KPointConvergenceWidget, monkeypatch, spacing: float) -> None:
    """Press ``Generate From Spacing…`` and accept ``spacing`` in its dialog."""

    monkeypatch.setattr(
        kpoint_widget_module.KPointSpacingDialog, "exec", lambda _self: QDialog.DialogCode.Accepted
    )
    monkeypatch.setattr(kpoint_widget_module.KPointSpacingDialog, "spacing", lambda _self: spacing)
    widget._generate_button.click()


@pytest.mark.parametrize("text", ["", "0.0", "20"])
def test_kpoint_spacing_dialog_ok_refuses_a_spacing_out_of_range(
    qapp, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    dialog = KPointSpacingDialog({"spacing": 0.1}, lattice=_LATTICE)
    warnings: list[str] = []
    monkeypatch.setattr(
        kpoint_widget_module.QMessageBox,
        "warning",
        lambda _parent, _title, message: warnings.append(message),
    )
    dialog._spacing.setText(text)

    dialog._buttons.button(QDialogButtonBox.StandardButton.Ok).click()

    assert warnings == ["Type a minimum spacing between 0.001 and 10 Å⁻¹."]
    assert dialog.result() != QDialog.DialogCode.Accepted


def test_kpoint_unchanged_configure_ok_keeps_row_unconfigured_and_following_project_cutoff(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = KPointConvergenceWidget()
    widget._add_row((2, 2, 2))
    widget.set_cutoff_default(500.0)

    monkeypatch.setattr(ParameterDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted)
    widget._open_parameter_dialog(((2, 2, 2),))

    # Accepting untouched leaves the row unconfigured (Configure…), omits spin_polarized,
    # and keeps following later project-default changes.
    assert not widget._is_customized((2, 2, 2))
    assert "spin_polarized" not in widget._effective_params_for_key((2, 2, 2))
    assert widget._table.cellWidget(0, widget._CONFIGURE_COLUMN).text() == "Configure…"

    widget.set_cutoff_default(600.0)
    assert widget._effective_params_for_key((2, 2, 2))["cut_off_energy"].value == 600.0

    # Setting Spin Polarized to True marks it Configured…; resetting returns it to Configure….
    def _set_true(dialog: ParameterDialog) -> int:
        dialog._rows["spin_polarized"].editor.set_value(True)  # type: ignore[union-attr]
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ParameterDialog, "exec", _set_true)
    widget._open_parameter_dialog(((2, 2, 2),))
    assert widget._is_customized((2, 2, 2))
    assert widget._effective_params_for_key((2, 2, 2))["spin_polarized"] is True

    def _reset_spin(dialog: ParameterDialog) -> int:
        dialog._reset_parameter("spin_polarized")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ParameterDialog, "exec", _reset_spin)
    widget._open_parameter_dialog(((2, 2, 2),))
    assert not widget._is_customized((2, 2, 2))
    assert "spin_polarized" not in widget._effective_params_for_key((2, 2, 2))
