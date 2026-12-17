"""Tests for the UEP workflow widget."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QToolButton,
)

from mufinder.app import workflow_table_utils
from mufinder.app import selection_snapshot as selection_snapshot_module
from mufinder.app.selection_snapshot import SelectionScope
from mufinder.app.param_dialog import ParameterDialog
from mufinder.app.uep_adapter import expand_uep_jobs
from mufinder.app.uep_types import UepConfig, UepRunState, UepSourceRow
from mufinder.app.uep_widget import UEPWidget
from mufinder.castep_io import write_cell, write_param
from mufinder.castep_io.types import ValueWithUnit
from mufinder.app import workflow_row_widget as workflow_row_widget_module
from tests.support.controllers import StubRowRemover
from tests.support.job_tables import answer_parameter_dialogs, parameter_rows
from tests.support.parameter_dialogs import check_dialog_names_rows, overlaps_at_the_shortest
from tests.support.qt import click_button, record_warnings, select_table_rows
from tests.support.row_configure import check_row_configure_targets
from tests.support.row_menu import (
    ENDED_ROW_STATUSES,
    assert_offers_no_reset,
    install_fake_menu,
    open_row_menu,
    trigger,
)
from tests.support.structures import si_pair_host


def test_uep_widget_source_structure_selector_emits_selection_signal(qapp) -> None:
    widget = UEPWidget()
    selected: list[str] = []
    widget.source_structure_selection_requested.connect(
        lambda payload: selected.append(str(payload))
    )

    widget.set_source_structure_options(
        [
            {"id": "host", "label": "Host structure"},
            {"id": "pristine_relaxed", "label": "Best pristine relaxation"},
        ],
        selected_id="host",
    )
    widget._source_structure_combo.setCurrentIndex(1)

    assert selected[-1] == "pristine_relaxed"


def test_uep_widget_programmatic_defaults_and_source_updates_do_not_emit_form_state(qapp) -> None:
    widget = UEPWidget()
    emitted: list[dict[str, object]] = []
    widget.form_state_changed.connect(emitted.append)

    widget.set_project_defaults(
        cutoff_energy=500.0,
        kpoint_grid=(2, 2, 2),
        kpoint_reference_lattice=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        xc_functional="PBE",
    )
    widget.set_source_structure_options(
        [
            {"id": "host", "label": "Host structure"},
            {"id": "relaxed", "label": "Relaxed structure"},
        ],
        selected_id="relaxed",
        summary="Using source structure: Relaxed structure",
    )

    assert emitted == []
    assert widget.selected_source_structure_id() == "relaxed"
    assert widget._default_params["cut_off_energy"] == ValueWithUnit(500.0, "eV")
    assert widget._default_params["xc_functional"] == "PBE"

    widget.set_project_defaults(cutoff_energy=None, kpoint_grid=None)
    assert "xc_functional" not in widget._default_params


def _run_and_render_params(
    widget: UEPWidget, monkeypatch, *, project_cutoff: float | None = None
) -> dict[str, list[str]]:
    """Click Run Locally and return each row's ``.param`` basis lines, by label.

    The project cutoff goes to the adapter, as the controller passes it.
    """

    warnings = record_warnings(monkeypatch)
    configs: list[UepConfig] = []
    widget.configure_requested.connect(configs.append)
    widget._run_local_button.click()
    widget.configure_requested.disconnect(configs.append)
    assert warnings == []
    assert len(configs) == 1
    expansion = expand_uep_jobs(
        host_structure=si_pair_host(),
        config=configs[0],
        project_cutoff_energy=project_cutoff,
        project_kpoint_grid=None,
        project_kpoint_reference_lattice=None,
    )
    keywords = ("BASIS_PRECISION", "CUT_OFF_ENERGY", "ELEC_ENERGY_TOL")
    return {
        str(job.provenance["label"]): [
            line for line in write_param(job.param_file).splitlines() if line.startswith(keywords)
        ]
        for job in expansion.jobs
    }


def test_an_unconfigured_uep_row_writes_fine_and_the_scf_tolerance(qapp, monkeypatch) -> None:
    widget = UEPWidget()
    widget._add_row()

    assert _run_and_render_params(widget, monkeypatch) == {
        "source_01": ["BASIS_PRECISION : FINE", "ELEC_ENERGY_TOL : 1e-06 eV"]
    }


def test_the_project_cutoff_replaces_fine_on_unconfigured_uep_rows_until_it_is_cleared(
    qapp, monkeypatch
) -> None:
    widget = UEPWidget()
    widget._add_row()

    widget.set_project_defaults(cutoff_energy=500.0, kpoint_grid=None)
    assert _run_and_render_params(widget, monkeypatch, project_cutoff=500.0) == {
        "source_01": ["CUT_OFF_ENERGY : 500 eV", "ELEC_ENERGY_TOL : 1e-06 eV"]
    }

    widget.set_project_defaults(cutoff_energy=None, kpoint_grid=None)
    assert _run_and_render_params(widget, monkeypatch) == {
        "source_01": ["BASIS_PRECISION : FINE", "ELEC_ENERGY_TOL : 1e-06 eV"]
    }


def test_a_uep_rows_own_cutoff_or_basis_precision_wins_over_the_page_default(
    qapp, monkeypatch
) -> None:
    widget = UEPWidget()
    widget.set_form_state(
        {
            "name_prefix": "uep",
            "rows": [
                {"label": "own_cutoff", "parameter_values": {"cut_off_energy": 450.0}},
                {"label": "own_basis", "parameter_values": {"basis_precision": "PRECISE"}},
            ],
        }
    )

    # No project cutoff: the row's cutoff, not FINE as well.
    assert _run_and_render_params(widget, monkeypatch) == {
        "own_cutoff": ["CUT_OFF_ENERGY : 450 eV", "ELEC_ENERGY_TOL : 1e-06 eV"],
        "own_basis": ["BASIS_PRECISION : PRECISE", "ELEC_ENERGY_TOL : 1e-06 eV"],
    }

    # A project cutoff: the row's own basis precision, not the cutoff as well.
    widget.set_project_defaults(cutoff_energy=500.0, kpoint_grid=None)
    assert _run_and_render_params(widget, monkeypatch, project_cutoff=500.0) == {
        "own_cutoff": ["CUT_OFF_ENERGY : 450 eV", "ELEC_ENERGY_TOL : 1e-06 eV"],
        "own_basis": ["BASIS_PRECISION : PRECISE", "ELEC_ENERGY_TOL : 1e-06 eV"],
    }


def test_a_uep_row_accepted_at_fine_takes_a_project_cutoff_adopted_later(qapp, monkeypatch) -> None:
    widget = UEPWidget()
    widget._add_row()
    # OK, with nothing changed, while the project has no cutoff.
    monkeypatch.setattr(ParameterDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted)
    click_button(widget._table.cellWidget(0, widget._CONFIGURE_COLUMN))
    assert _run_and_render_params(widget, monkeypatch) == {
        "source_01": ["BASIS_PRECISION : FINE", "ELEC_ENERGY_TOL : 1e-06 eV"]
    }

    widget.set_project_defaults(cutoff_energy=600.0, kpoint_grid=None)

    assert _run_and_render_params(widget, monkeypatch, project_cutoff=600.0) == {
        "source_01": ["CUT_OFF_ENERGY : 600 eV", "ELEC_ENERGY_TOL : 1e-06 eV"]
    }


def test_a_uep_row_that_chose_fine_over_the_project_cutoff_keeps_it(qapp, monkeypatch) -> None:
    widget = UEPWidget()
    widget._add_row()
    widget.set_project_defaults(cutoff_energy=600.0, kpoint_grid=None)

    def _choose_fine(dialog: ParameterDialog) -> int:
        # The Basis Precision radio is picked over the cutoff, left at FINE.
        (radio,) = [
            radio
            for radio in dialog.findChildren(QRadioButton)
            if radio.accessibleName() == "Basis Precision"
        ]
        radio.click()
        return QDialog.DialogCode.Accepted

    def _accept_unchanged(_dialog: ParameterDialog) -> int:
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ParameterDialog, "exec", _choose_fine)
    click_button(widget._table.cellWidget(0, widget._CONFIGURE_COLUMN))
    assert _run_and_render_params(widget, monkeypatch, project_cutoff=600.0) == {
        "source_01": ["BASIS_PRECISION : FINE", "ELEC_ENERGY_TOL : 1e-06 eV"]
    }

    # The choice outlives a cleared cutoff and an OK with nothing changed.
    widget.set_project_defaults(cutoff_energy=None, kpoint_grid=None)
    monkeypatch.setattr(ParameterDialog, "exec", _accept_unchanged)
    click_button(widget._table.cellWidget(0, widget._CONFIGURE_COLUMN))
    widget.set_project_defaults(cutoff_energy=700.0, kpoint_grid=None)
    assert _run_and_render_params(widget, monkeypatch, project_cutoff=700.0) == {
        "source_01": ["BASIS_PRECISION : FINE", "ELEC_ENERGY_TOL : 1e-06 eV"]
    }


def test_the_uep_dialog_shows_the_shared_rows_first_with_fine_chosen(qapp, monkeypatch) -> None:
    widget = UEPWidget()
    widget._add_row()
    seen: dict[str, object] = {}

    def _look(dialog: ParameterDialog) -> None:
        seen["shown"] = parameter_rows(dialog)
        seen["values"] = dialog.collect_values()

    answer_parameter_dialogs(monkeypatch, on_open=_look, accept=False)
    click_button(widget._table.cellWidget(0, widget._CONFIGURE_COLUMN))

    assert seen["shown"][:4] == [
        "basis_precision",
        "cut_off_energy",
        "elec_energy_tol",
        "kpoint_mp_grid",
    ]
    assert seen["values"]["basis_precision"] == "FINE"
    assert seen["values"]["elec_energy_tol"] == ValueWithUnit(1e-6, "eV")
    assert "cut_off_energy" not in seen["values"]


def test_uep_widget_supercell_dropdown_lists_project_cells(qapp) -> None:
    widget = UEPWidget()
    widget.set_supercell_options(
        [
            {
                "label": "pristine_relaxation 2x2x1",
                "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]],
            }
        ]
    )
    widget._add_row()

    combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
    assert isinstance(combo, QComboBox)
    labels = [combo.itemText(index) for index in range(combo.count())]
    assert labels[0] == "Unit cell"
    assert "pristine_relaxation 2x2x1" in labels
    assert labels[-1] == "Manage supercells…"


def test_uep_widget_supercell_combo_shows_a_restored_custom_matrix(qapp) -> None:
    widget = UEPWidget()
    widget.set_supercell_options([{"label": "2x2x1", "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]]}])
    widget.set_form_state(
        {
            "name_prefix": "uep",
            "rows": [{"label": "source_01", "supercell_matrix": [[1, 1, 0], [0, 1, 0], [0, 0, 2]]}],
        }
    )

    combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
    row_id = widget._row_id_at(0)
    assert [combo.itemText(index) for index in range(combo.count())] == [
        "Unit cell",
        "2x2x1",
        "Custom 3x3",
        "Manage supercells…",
    ]
    assert combo.currentText() == "Custom 3x3"
    assert widget.row_supercell_matrix(row_id) == ((1, 1, 0), (0, 1, 0), (0, 0, 2))


def test_uep_widget_manage_supercells_entry_requests_the_manager(qapp) -> None:
    widget = UEPWidget()
    widget.set_supercell_options([{"label": "2x2x1", "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]]}])
    widget._add_row()
    row_id = widget._row_id_at(0)
    requested: list[int] = []
    widget.row_supercell_edit_requested.connect(lambda payload: requested.append(int(payload)))
    states: list[dict] = []
    widget.form_state_changed.connect(states.append)

    combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
    combo.setCurrentIndex(combo.findText("Manage supercells…"))

    assert requested == [row_id]
    assert widget.row_supercell_matrix(row_id) is None
    assert combo.currentText() == "Unit cell"
    assert states == []

    combo.setCurrentIndex(combo.findText("2x2x1"))
    assert widget.row_supercell_matrix(row_id) == ((2, 0, 0), (0, 2, 0), (0, 0, 1))
    assert len(states) == 1


def test_uep_widget_dialog_locks_write_formatted_density(qapp) -> None:
    widget = UEPWidget()
    dialog = ParameterDialog(
        specs=widget._specs,
        workflow_stage="uep",
        locked_values={
            "task": "SINGLEPOINT",
            "write_formatted_density": "TRUE (required for UEP source analysis)",
        },
    )

    assert "write_formatted_density" in dialog._rows
    assert dialog._rows["write_formatted_density"].locked is True


def test_uep_widget_defaults_symmetry_generate(qapp) -> None:
    widget = UEPWidget()
    dialog = ParameterDialog(specs=widget._specs, workflow_stage="uep")
    dialog.set_values(widget._default_params)

    assert widget._default_params["symmetry_generate"] is True
    assert dialog.collect_values()["symmetry_generate"] is True

    dialog._rows["symmetry_generate"].editor.set_value(False)
    dialog._reset_parameter("symmetry_generate")

    assert dialog.collect_values()["symmetry_generate"] is True


def test_uep_widget_uses_uep_name_prefix_by_default(qapp) -> None:
    widget = UEPWidget()

    assert widget._name_prefix.text() == "uep"


def _iter_layout_widgets(layout):
    for index in range(layout.count()):
        item = layout.itemAt(index)
        widget = item.widget()
        if widget is not None:
            yield widget
            nested_layout = widget.layout()
            if nested_layout is not None:
                yield from _iter_layout_widgets(nested_layout)
        nested = item.layout()
        if nested is not None:
            yield from _iter_layout_widgets(nested)


def test_uep_widget_shows_name_prefix_field(qapp) -> None:
    widget = UEPWidget()

    # DL-1: the name-prefix field was previously created and wired up but never
    # added to any layout, so users could not see or edit it.
    assert widget._name_prefix.parentWidget() is not None
    assert widget.isAncestorOf(widget._name_prefix)

    layout_widgets = list(_iter_layout_widgets(widget.layout()))
    assert widget._name_prefix in layout_widgets

    labels = [w.text() for w in layout_widgets if isinstance(w, QLabel)]
    assert "Job name prefix" in labels


def test_uep_widget_uses_source_labels_by_default(qapp) -> None:
    widget = UEPWidget()
    widget._add_row()

    label_item = widget._table.item(0, widget._LABEL_COLUMN)
    assert label_item is not None
    assert label_item.text() == "source_01"


def test_uep_widget_normalizes_legacy_uep_source_prefix_in_form_state(qapp) -> None:
    widget = UEPWidget()

    widget.set_form_state({"name_prefix": "uep_source", "rows": []})

    assert widget._name_prefix.text() == "uep"


def test_uep_widget_enables_wizard_only_for_completed_density_sources(qapp) -> None:
    widget = UEPWidget()
    widget._add_row()
    row_id = widget._row_id_at(0)
    assert row_id is not None

    wizard_button = widget._table.cellWidget(0, widget._WIZARD_COLUMN)
    assert isinstance(wizard_button, QPushButton)
    assert wizard_button.isEnabled() is False

    label_item = widget._table.item(0, widget._LABEL_COLUMN)
    assert label_item is not None
    widget.set_runtime_states(
        {
            label_item.text(): UepRunState(
                status="completed",
                total_energy=-10.5,
                density_available=True,
            )
        }
    )

    assert wizard_button.isEnabled() is True


def test_the_uep_page_has_no_3d_potential_column(qapp) -> None:
    widget = UEPWidget()
    headers = [
        widget._table.horizontalHeaderItem(column).text()
        for column in range(widget._table.columnCount())
    ]

    assert headers == [
        "Label",
        "Supercell",
        "Status",
        "Total Energy (eV)",
        "Parameters",
        "Analysis",
        "",
    ]


def test_uep_widget_configure_row_uses_current_parameter_dialog_api(qapp, monkeypatch) -> None:
    widget = UEPWidget()
    widget._add_row()
    row_id = widget._row_id_at(0)
    assert row_id is not None

    calls: list[tuple[str, Any]] = []
    collected_values = {"cut_off_energy": 450}

    class DummyDialog:
        class DialogCode:
            Accepted = 1

        def __init__(
            self,
            *,
            specs: list[Any],
            workflow_stage: str,
            locked_values: Mapping[str, object],
            intro_text: str | None = None,
            read_only: bool = False,
            species_options: tuple[str, ...] = (),
            values: Mapping[str, object],
            preferred_exclusive: str | None = None,
            advanced_names: set[str],
            mixed_names: set[str],
            defaults: Mapping[str, object] | None = None,
            mixed_defaults: tuple[str, ...] = (),
            parent: object | None = None,
        ) -> None:
            del specs, workflow_stage, locked_values, intro_text, read_only, species_options
            del preferred_exclusive, mixed_names, defaults, mixed_defaults, parent
            calls.append(("values", dict(values)))
            calls.append(("advanced_names", tuple(sorted(advanced_names))))

        def setWindowTitle(self, title: str) -> None:  # noqa: N802 - Qt API naming.
            del title

        def deleteLater(self) -> None:  # noqa: N802 - Qt API naming.
            calls.append(("deleteLater", None))

        def untouched_mixed_names(self) -> set[str]:
            return set()

        def exec(self) -> int:
            return self.DialogCode.Accepted

        def collect_values(self) -> dict[str, object]:
            return dict(collected_values)

        def advanced_names(self) -> tuple[str, ...]:
            return ("spin_polarized",)

    monkeypatch.setattr("mufinder.app.workflow_dialogs.ParameterDialog", DummyDialog)
    widget._row_added_advanced[row_id] = {"spin_polarized"}

    widget._open_parameter_dialog((row_id,))

    assert ("advanced_names", ("spin_polarized",)) in calls
    assert calls[-1] == ("deleteLater", None)
    assert widget._row_parameter_values[row_id]["task"] == "SINGLEPOINT"
    assert widget._row_parameter_values[row_id]["write_formatted_density"] is True
    assert widget._row_added_advanced[row_id] == {"spin_polarized"}


def test_uep_widget_reopens_dialog_with_saved_row_values(qapp, monkeypatch) -> None:
    widget = UEPWidget()
    widget._add_row()
    row_id = widget._row_id_at(0)
    assert row_id is not None

    seen_values: list[dict[str, object]] = []
    dialog_payloads = iter(
        (
            {"cut_off_energy": 500.0, "kpoint_mp_grid": (2, 2, 2)},
            {"cut_off_energy": 500.0, "kpoint_mp_grid": (2, 2, 2)},
        )
    )

    class DummyDialog:
        class DialogCode:
            Accepted = 1

        def __init__(
            self,
            *,
            specs: list[Any],
            workflow_stage: str,
            locked_values: Mapping[str, object],
            intro_text: str | None = None,
            read_only: bool = False,
            species_options: tuple[str, ...] = (),
            values: Mapping[str, object],
            preferred_exclusive: str | None = None,
            advanced_names: set[str],
            mixed_names: set[str],
            defaults: Mapping[str, object] | None = None,
            mixed_defaults: tuple[str, ...] = (),
            parent: object | None = None,
        ) -> None:
            del specs, workflow_stage, locked_values, intro_text, read_only, species_options
            del preferred_exclusive, advanced_names, mixed_names, defaults, mixed_defaults, parent
            seen_values.append(dict(values))
            self._payload = next(dialog_payloads)

        def setWindowTitle(self, title: str) -> None:  # noqa: N802 - Qt API naming.
            del title

        def deleteLater(self) -> None:  # noqa: N802 - Qt API naming.
            pass

        def untouched_mixed_names(self) -> set[str]:
            return set()

        def exec(self) -> int:
            return self.DialogCode.Accepted

        def collect_values(self) -> dict[str, object]:
            return dict(self._payload)

        def advanced_names(self) -> tuple[str, ...]:
            return ()

    monkeypatch.setattr("mufinder.app.workflow_dialogs.ParameterDialog", DummyDialog)

    widget._open_parameter_dialog((row_id,))
    widget._open_parameter_dialog((row_id,))

    assert seen_values[0]["task"] == "SINGLEPOINT"
    assert seen_values[0]["write_formatted_density"] is True
    assert seen_values[1]["cut_off_energy"] == ValueWithUnit(500.0, "eV")
    assert seen_values[1]["kpoint_mp_grid"] == (2, 2, 2)


def test_uep_widget_marks_row_configure_button_as_configured_when_customized(qapp) -> None:
    widget = UEPWidget()
    widget._add_row()

    configure_button = widget._table.cellWidget(0, widget._CONFIGURE_COLUMN)
    assert isinstance(configure_button, QPushButton)
    assert configure_button.text() == "Configure…"

    row_id = widget._row_id_at(0)
    assert row_id is not None
    widget._row_parameter_values[row_id] = {"cut_off_energy": ValueWithUnit(500.0, "eV")}
    widget._refresh_all_rows()

    assert configure_button.text() == "Configured…"


def test_uep_widget_queued_row_locks_controls_and_parameters(qapp) -> None:
    widget = UEPWidget()
    widget._add_row()
    row_id = widget._row_id_at(0)
    assert row_id is not None
    label = widget._table.item(0, widget._LABEL_COLUMN).text()

    widget.set_runtime_states({label: UepRunState(status="queued")})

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
    assert workflow_table_utils.workflow_row_is_locked(widget._row_status_for_id(row_id))


def test_uep_widget_delete_shortcut_removes_selected_job(qapp) -> None:
    widget = UEPWidget()
    widget._add_row()
    widget._add_row()
    removed: list[list[str]] = []
    widget.remove_requested.connect(lambda labels: removed.append(list(labels)))
    removed_label = widget._table.item(0, widget._LABEL_COLUMN).text()

    widget._table.selectRow(0)
    widget._delete_shortcut.activated.emit()

    assert removed == [[removed_label]]
    assert widget._table.rowCount() == 1


def test_uep_widget_delete_key_removes_selected_job_from_child_focus(qapp) -> None:
    widget = UEPWidget()
    widget._add_row()
    widget._add_row()
    removed: list[list[str]] = []
    widget.remove_requested.connect(lambda labels: removed.append(list(labels)))
    removed_label = widget._table.item(0, widget._LABEL_COLUMN).text()
    configure_button = widget._table.cellWidget(0, widget._CONFIGURE_COLUMN)
    assert isinstance(configure_button, QPushButton)

    widget.show()
    widget._table.selectRow(0)
    configure_button.setFocus()
    qapp.processEvents()
    QTest.keyClick(configure_button, Qt.Key.Key_Delete)

    assert removed == [[removed_label]]
    assert widget._table.rowCount() == 1


def test_uep_widget_cancelled_row_keeps_parameters_editable(qapp) -> None:
    widget = UEPWidget()
    widget._add_row()
    row_id = widget._row_id_at(0)
    assert row_id is not None
    label = widget._table.item(0, widget._LABEL_COLUMN).text()

    widget.set_runtime_states({label: UepRunState(status="cancelled")})

    assert not workflow_table_utils.workflow_row_is_locked(widget._row_status_for_id(row_id))
    label_item = widget._table.item(0, widget._LABEL_COLUMN)
    assert label_item is not None
    assert bool(label_item.flags() & Qt.ItemFlag.ItemIsEditable)
    combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
    assert isinstance(combo, QComboBox)
    assert combo.isEnabled()


def test_uep_widget_run_cluster_submits_selected_rows_only(qapp) -> None:
    widget = UEPWidget()
    widget._add_row()
    widget._add_row()

    emitted: list[list[str]] = []
    widget.submit_cluster_requested.connect(lambda labels: emitted.append(list(labels)))

    widget._table.selectRow(1)
    widget._run_cluster_selected_rows()

    assert emitted == [["source_02"]]


def test_uep_widget_restores_structured_parameter_values_from_form_state(qapp) -> None:
    widget = UEPWidget()

    widget.set_form_state(
        {
            "name_prefix": "uep_source",
            "rows": [
                {
                    "label": "source_01",
                    "supercell_matrix": None,
                    "parameter_values": {
                        "cut_off_energy": {"value": 500.0, "unit": "eV"},
                        "kpoint_mp_grid": [2, 2, 2],
                    },
                    "added_advanced": [],
                }
            ],
        }
    )

    row_id = widget._row_id_at(0)
    assert row_id is not None
    assert widget._row_parameter_values[row_id]["cut_off_energy"] == ValueWithUnit(500.0, "eV")
    assert widget._row_parameter_values[row_id]["kpoint_mp_grid"] == (2, 2, 2)


def test_uep_batch_configure_button_tracks_selection(qapp) -> None:
    widget = UEPWidget()
    widget._add_row()
    widget._add_row()

    assert widget._batch_configure_button.text() == "Configure selected parameters…"
    widget._refresh_batch_button_state()
    assert widget._batch_configure_button.isEnabled() is False

    select_table_rows(widget._table, (0, 1))
    widget._refresh_batch_button_state()
    assert widget._batch_configure_button.isEnabled() is True

    widget._table.clearSelection()
    widget._refresh_batch_button_state()
    assert widget._batch_configure_button.isEnabled() is False


def test_uep_batch_configure_applies_to_all_selected_rows(qapp, monkeypatch) -> None:
    widget = UEPWidget()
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
        lambda _self: {"cut_off_energy": 555.0},
    )
    monkeypatch.setattr(
        ParameterDialog,
        "advanced_names",
        lambda _self: (),
    )

    select_table_rows(widget._table, (0, 2))
    widget._configure_selected_rows()

    # The collected value is round-tripped through the widget's structured
    # sanitizer, which restores the eV unit on cut_off_energy.
    expected_cutoff = ValueWithUnit(555.0, "eV")
    assert widget._row_parameter_values[first_id]["cut_off_energy"] == expected_cutoff
    assert widget._row_parameter_values[third_id]["cut_off_energy"] == expected_cutoff
    # UEP always pins the source-job task/density flags on batch apply.
    assert widget._row_parameter_values[first_id]["task"] == "SINGLEPOINT"
    assert widget._row_parameter_values[first_id]["write_formatted_density"] is True
    # Row 1 was not selected → no custom parameters applied.
    assert "cut_off_energy" not in widget._row_parameter_values.get(unselected_id, {})


def test_uep_batch_configure_empty_selection_is_noop(qapp, monkeypatch) -> None:
    widget = UEPWidget()
    widget._add_row()

    opened: list[int] = []
    monkeypatch.setattr(
        ParameterDialog,
        "exec",
        lambda _self: opened.append(1) or QDialog.DialogCode.Accepted,
    )
    infos: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "information", lambda _parent, title, _message: infos.append(title)
    )

    widget._table.clearSelection()
    widget._configure_selected_rows()

    assert opened == []
    assert infos == ["No rows selected"]


def test_uep_row_configure_opens_its_row_only(qapp, monkeypatch) -> None:
    # A row's Configure opens that row alone, without asking, whatever is
    # selected; Configure Selected and the row menu open the selection, and the
    # row's remove button still asks.
    widget = UEPWidget()
    for _ in range(3):
        widget._add_row()
    opened: list[set] = []
    monkeypatch.setattr(
        workflow_row_widget_module,
        "run_row_parameter_dialog",
        lambda request, parent=None: opened.append(set(request.row_values)),
    )
    widget.show()
    table = widget._table

    check_row_configure_targets(
        monkeypatch,
        table,
        configure_column=widget._CONFIGURE_COLUMN,
        remove_column=widget._REMOVE_COLUMN,
        batch_button=widget._batch_configure_button,
        opened=opened,
        key_at_row=widget._row_id_at,
    )
    widget.close()


def test_uep_batch_configure_does_not_swallow_delete_shortcut(qapp) -> None:
    # The batch-configure button must not consume the widget-scoped
    # Delete/Backspace shortcuts (WidgetWithChildrenShortcut) that remove rows.
    widget = UEPWidget()
    widget._add_row()
    widget._add_row()
    removed: list[list[str]] = []
    widget.remove_requested.connect(lambda labels: removed.append(list(labels)))

    widget._table.selectRow(0)
    widget._delete_shortcut.activated.emit()
    assert removed and widget._table.rowCount() == 1

    widget._table.selectRow(0)
    widget._backspace_shortcut.activated.emit()
    assert widget._table.rowCount() == 0


@pytest.mark.parametrize("status", ENDED_ROW_STATUSES)
def test_uep_widget_ended_row_menu_runs_configures_and_removes_without_reset(
    qapp, monkeypatch, status
) -> None:
    widget = UEPWidget()
    widget._add_row()
    label_item = widget._table.item(0, widget._LABEL_COLUMN)
    assert label_item is not None
    label = label_item.text()
    widget.set_runtime_states({label: UepRunState(status=status)})
    submitted: list[object] = []
    configured: list[object] = []
    removed: list[object] = []
    widget.submit_local_requested.connect(submitted.append)
    widget.remove_requested.connect(removed.append)
    monkeypatch.setattr(widget, "_open_parameter_dialog", configured.append)
    install_fake_menu(monkeypatch)

    menu = open_row_menu(widget._table, row=0)

    assert_offers_no_reset(menu)
    trigger(menu, "Run local")
    trigger(menu, "Configure…")
    trigger(menu, "Remove")
    assert [list(payload) for payload in submitted] == [[label]]
    assert len(configured) == 1
    assert removed and widget._table.rowCount() == 0


def test_uep_wizard_button_opens_clicked_row_without_prompt(
    qapp, monkeypatch, answered_choices, confirmed_destructive_actions
) -> None:
    # The wizard runs on one row at a time, so a multi-row selection neither
    # prompts nor changes which row it opens for.
    widget = UEPWidget()
    widget._add_row()
    widget._add_row()
    prompts: list[object] = []
    monkeypatch.setattr(
        selection_snapshot_module, "ask_selection_scope", lambda *a, **kw: prompts.append(a)
    )
    requested: list[str] = []
    widget.wizard_requested.connect(requested.append)

    select_table_rows(widget._table, (0, 1))
    wizard_button = widget._table.cellWidget(1, widget._WIZARD_COLUMN)
    wizard_button.selection_snapshot_rows = (0, 1)
    wizard_button.clicked.emit()

    assert prompts == []
    assert answered_choices == []
    assert confirmed_destructive_actions == []
    assert requested == [widget._table.item(1, widget._LABEL_COLUMN).text()]
    assert wizard_button.selection_snapshot_rows == ()


def test_uep_supercell_cancel_restores_combo_and_changes_nothing(qapp, monkeypatch) -> None:
    widget = UEPWidget()
    widget.set_supercell_options([{"label": "2x2x1", "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]]}])
    widget._add_row()
    widget._add_row()
    first_id = widget._row_id_at(0)
    second_id = widget._row_id_at(1)
    monkeypatch.setattr(
        selection_snapshot_module, "ask_selection_scope", lambda *a, **kw: SelectionScope.CANCEL
    )
    states: list[dict] = []
    widget.form_state_changed.connect(states.append)

    select_table_rows(widget._table, (0, 1))
    combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
    combo.selection_snapshot_rows = (0, 1)
    combo.setCurrentIndex(combo.findText("2x2x1"))

    assert widget.row_supercell_matrix(first_id) is None
    assert widget.row_supercell_matrix(second_id) is None
    assert combo.currentText() == "Unit cell"
    assert states == []


def test_uep_delete_shortcut_declined_removes_nothing(qapp, monkeypatch) -> None:
    widget = UEPWidget()
    widget._add_row()
    widget._add_row()
    removed: list[object] = []
    widget.remove_requested.connect(removed.append)
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: False)

    widget._table.selectRow(0)
    widget._backspace_shortcut.activated.emit()

    assert removed == []
    assert widget._table.rowCount() == 2


def test_uep_remove_button_single_row_is_confirmed(qapp, confirmed_destructive_actions) -> None:
    widget = UEPWidget()
    widget._add_row()
    widget._add_row()

    btn = widget._table.cellWidget(1, widget._REMOVE_COLUMN)
    btn.selection_snapshot_rows = (1,)
    btn.clicked.emit()

    assert widget._table.rowCount() == 1
    assert [prompt["text"] for prompt in confirmed_destructive_actions] == ["Remove 1 row?"]


def test_uep_wizard_and_configure_buttons_are_not_marked_as_multi_row_targets(qapp) -> None:
    widget = UEPWidget()
    widget._add_row()
    widget._add_row()
    select_table_rows(widget._table, (0, 1))
    prop = workflow_table_utils.MULTI_ROW_TARGET_PROPERTY

    assert bool(widget._table.cellWidget(0, widget._REMOVE_COLUMN).property(prop)) is True
    assert bool(widget._table.cellWidget(0, widget._CONFIGURE_COLUMN).property(prop)) is False
    assert bool(widget._table.cellWidget(0, widget._WIZARD_COLUMN).property(prop)) is False
    assert widget._selection_count_label.text() == "2 selected"
    assert widget._run_cluster_button.text() == "Run selected on cluster"


def test_uep_row_menu_uses_the_shared_core(qapp, monkeypatch) -> None:
    from tests.support.row_menu import install_fake_menu, open_row_menu

    widget = UEPWidget()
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
        "Open containing folder",
        "Export inputs/outputs…",
    ]


def test_uep_batch_configure_keeps_each_rows_own_differing_values(qapp, monkeypatch) -> None:
    from PySide6.QtWidgets import QDialog

    widget = UEPWidget()
    widget._add_row()
    widget._add_row()
    first_id, second_id = widget._row_id_at(0), widget._row_id_at(1)
    assert "max_scf_cycles" in widget._specs_by_name
    for row_id, cycles in ((first_id, 80), (second_id, 120)):
        widget._row_parameter_values[row_id] = {
            **widget._effective_params_for_row(row_id),
            "max_scf_cycles": cycles,
        }
    mixed: list[set[str]] = []

    def _fake_exec(dialog) -> int:
        mixed.append(dialog.untouched_mixed_names())
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ParameterDialog, "exec", _fake_exec)

    widget._open_parameter_dialog((first_id, second_id))

    assert mixed == [{"max_scf_cycles"}]
    assert widget._row_parameter_values[first_id]["max_scf_cycles"] == 80
    assert widget._row_parameter_values[second_id]["max_scf_cycles"] == 120


def test_uep_widget_label_edit_emits_form_state(qapp) -> None:
    widget = UEPWidget()
    widget._add_row()
    states: list[dict] = []
    widget.form_state_changed.connect(states.append)

    widget._table.item(0, widget._LABEL_COLUMN).setText("renamed_source")

    assert [row["label"] for row in states[-1]["rows"]] == ["renamed_source"]


def test_uep_widget_result_cells_are_read_only(qapp) -> None:
    widget = UEPWidget()
    widget._add_row()
    widget.set_runtime_states({"source_01": UepRunState(status="completed", total_energy=-1.5)})

    for column in (widget._STATUS_COLUMN, widget._TOTAL_ENERGY_COLUMN):
        item = widget._table.item(0, column)
        assert item is not None
        assert not bool(item.flags() & Qt.ItemFlag.ItemIsEditable)
    assert widget._table.item(0, widget._TOTAL_ENERGY_COLUMN).text() == "-1.5"


def test_uep_widget_supercell_shows_the_kpoint_adjustment(qapp) -> None:
    cubic = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
    widget = UEPWidget()
    widget.set_host_lattice(cubic)
    widget.set_project_defaults(
        cutoff_energy=None, kpoint_grid=(4, 4, 4), kpoint_reference_lattice=cubic
    )
    widget._add_row()
    row_id = widget._row_id_at(0)

    widget.set_row_supercell(row_id, ((2, 0, 0), (0, 2, 0), (0, 0, 2)))

    assert not widget._kpoint_message.isHidden()
    assert (
        widget._kpoint_message.text()
        == "K-point grid adjusted from 4x4x4 to 2x2x2 for equivalent density."
    )
    assert widget._effective_params_for_row(row_id)["kpoint_mp_grid"] == (2, 2, 2)


def test_uep_supercell_choice_skips_locked_rows_in_a_multi_row_selection(qapp, monkeypatch) -> None:
    widget = UEPWidget()
    widget.set_supercell_options([{"label": "2x2x1", "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]]}])
    widget._add_row()
    widget._add_row()
    first_id, second_id = widget._row_id_at(0), widget._row_id_at(1)
    widget.set_runtime_states({"source_02": UepRunState(status="running")})
    monkeypatch.setattr(
        selection_snapshot_module,
        "ask_selection_scope",
        lambda *a, **kw: SelectionScope.ALL_SELECTED,
    )

    select_table_rows(widget._table, (0, 1))
    combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
    combo.selection_snapshot_rows = (0, 1)
    combo.setCurrentIndex(combo.findText("2x2x1"))

    assert widget.row_supercell_matrix(first_id) == ((2, 0, 0), (0, 2, 0), (0, 0, 1))
    assert widget.row_supercell_matrix(second_id) is None


def test_uep_widget_disabled_symmetry_is_stored_and_omitted_from_the_cell(qapp) -> None:
    widget = UEPWidget()
    dialog = ParameterDialog(
        specs=widget._specs,
        workflow_stage="uep",
        values=dict(widget._default_params),
    )
    dialog._rows["symmetry_generate"].editor.set_value(False)
    collected = dialog.collect_values()
    assert collected["symmetry_generate"] is False

    expansion = expand_uep_jobs(
        host_structure=si_pair_host(),
        config=UepConfig(
            name_prefix="uep",
            rows=(UepSourceRow(label="row_a", parameter_values=collected),),
        ),
        project_cutoff_energy=600.0,
        project_kpoint_grid=(3, 3, 3),
        project_kpoint_reference_lattice=None,
    )

    assert "SYMMETRY_GENERATE" not in write_cell(expansion.jobs[0].cell_file)


def test_a_label_another_row_has_is_refused_and_add_job_never_repeats_one(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = UEPWidget()
    widget._add_row()
    widget._add_row()
    labels = [widget._label_at_row(row) for row in range(2)]
    warnings = record_warnings(monkeypatch)

    widget._table.item(1, widget._LABEL_COLUMN).setText(labels[0])
    assert [title for title, _text in warnings] == ["Duplicate label"]
    assert [widget._label_at_row(row) for row in range(2)] == labels

    # The label the next Add Job would count to is taken: it counts on.
    widget._table.item(1, widget._LABEL_COLUMN).setText(widget._ROW_LABEL_TEMPLATE.format(number=3))
    widget._add_row()
    shown = [widget._label_at_row(row) for row in range(3)]
    assert len(set(shown)) == 3


def test_uep_parameter_dialog_names_the_rows_it_opens_for(qapp, monkeypatch) -> None:
    widget = UEPWidget()
    for _ in range(3):
        widget._add_row()
    widget.show()

    check_dialog_names_rows(
        monkeypatch,
        widget._table,
        configure_column=widget._CONFIGURE_COLUMN,
        batch_button=widget._batch_configure_button,
        one="Included UEP source jobs: 'source_01'",
        several="Included UEP source jobs: 'source_01', 'source_02', 'source_03'",
    )
    widget.close()


def test_the_parameter_dialog_names_a_row_with_a_blank_label_by_its_place(
    qapp, monkeypatch
) -> None:
    widget = UEPWidget()
    for _ in range(3):
        widget._add_row()
    widget._table.item(1, widget._LABEL_COLUMN).setText("")
    widget.show()

    check_dialog_names_rows(
        monkeypatch,
        widget._table,
        configure_column=widget._CONFIGURE_COLUMN,
        batch_button=widget._batch_configure_button,
        one="Included UEP source jobs: row 2",
        several="Included UEP source jobs: 'source_01', row 2, 'source_03'",
        rows=(1, 0, 2),
    )
    widget.close()


def test_uep_blank_row_controls_are_named_row_n_and_refresh_on_removal(qapp) -> None:
    widget = UEPWidget()
    for _ in range(3):
        widget._add_row()
    widget._table.item(1, widget._LABEL_COLUMN).setText("")

    assert widget._table.cellWidget(1, widget._SUPERCELL_COLUMN).accessibleName() == (
        "Supercell for row 2"
    )
    assert widget._table.cellWidget(1, widget._CONFIGURE_COLUMN).accessibleName() == (
        "Configure row 2"
    )
    assert widget._table.cellWidget(1, widget._WIZARD_COLUMN).accessibleName() == (
        "Open analysis for row 2"
    )
    assert widget._table.cellWidget(1, widget._REMOVE_COLUMN).accessibleName() == "Remove row 2"

    widget.remove_rows_for_keys(["source_01"])

    assert widget._table.cellWidget(0, widget._SUPERCELL_COLUMN).accessibleName() == (
        "Supercell for row 1"
    )
    assert widget._table.cellWidget(0, widget._CONFIGURE_COLUMN).accessibleName() == (
        "Configure row 1"
    )
    assert widget._table.cellWidget(0, widget._WIZARD_COLUMN).accessibleName() == (
        "Open analysis for row 1"
    )
    assert widget._table.cellWidget(0, widget._REMOVE_COLUMN).accessibleName() == "Remove row 1"


def test_the_row_line_overlaps_nothing_in_the_shortest_dialog(qapp, monkeypatch) -> None:
    widget = UEPWidget()
    for _ in range(3):
        widget._add_row()
    for row in (1, 2):
        widget._table.item(row, widget._LABEL_COLUMN).setText(
            f"source_0{row + 1}_variable_cell_with_a_tight_force_tolerance"
        )
    widget.show()
    found: list[list[str]] = []
    answer_parameter_dialogs(
        monkeypatch,
        on_open=lambda dialog: found.append(overlaps_at_the_shortest(dialog)),
        accept=False,
    )

    select_table_rows(widget._table, (0, 1, 2))
    click_button(widget._batch_configure_button)

    assert found == [[]]
    widget.close()


def test_uep_refuses_labels_colliding_on_normalised_seed_name_and_add_job_skips_them(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = UEPWidget()
    widget._add_row()
    widget._add_row()
    warnings = record_warnings(monkeypatch)

    widget._table.item(1, widget._LABEL_COLUMN).setText("source 01")
    assert warnings == [
        (
            "Duplicate label",
            "The label 'source 01' uses the same CASTEP seed name as another row ('source_01'). "
            "The row keeps its label 'source_02'.",
        )
    ]
    assert [widget._label_at_row(row) for row in range(2)] == ["source_01", "source_02"]

    widget._table.item(1, widget._LABEL_COLUMN).setText("source 03")
    widget._add_row()
    assert [widget._label_at_row(row) for row in range(3)] == [
        "source_01",
        "source 03",
        "source_04",
    ]


def test_uep_build_config_allows_two_completed_legacy_colliding_rows(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.app.uep_types import UepRunState

    widget = UEPWidget()
    widget.set_form_state(
        {"rows": [{"label": "source_01"}, {"label": "source 01"}, {"label": "source_03"}]}
    )
    widget.set_runtime_states(
        {
            "source_01": UepRunState(status="completed"),
            "source 01": UepRunState(status="completed"),
            "source_03": UepRunState(status="ready"),
        }
    )
    warnings = record_warnings(monkeypatch)

    assert widget._build_config_or_warn() is not None
    assert warnings == []


def test_locked_uep_row_shows_recorded_ran_settings_without_overwriting_draft(
    qapp, monkeypatch
) -> None:
    widget = UEPWidget()
    widget.set_supercell_options([{"label": "2x2x2", "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]]}])
    widget._add_row()
    row_id = widget._row_id_at(0)
    assert row_id is not None

    # Draft edited on an unconfigured structure: 2x2x2, 650 eV, max_scf_cycles.
    widget.set_row_supercell(row_id, ((2, 0, 0), (0, 2, 0), (0, 0, 2)))
    widget._row_parameter_values[row_id] = {"cut_off_energy": ValueWithUnit(650.0, "eV")}
    widget._row_added_advanced[row_id] = {"max_scf_cycles"}
    widget._refresh_all_rows()

    # Switch to a structure where source_01 completed on Unit cell with 400 eV.
    widget.set_runtime_states(
        {
            "source_01": UepRunState(
                status="completed",
                total_energy=-10.5,
                density_available=True,
                ran_supercell_matrix=None,
                ran_parameters={
                    "cut_off_energy": ValueWithUnit(400.0, "eV"),
                    "elec_energy_tol": ValueWithUnit(1e-6, "eV"),
                    "symmetry_generate": True,
                },
                ran_added_advanced=(),
            )
        }
    )

    combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
    assert isinstance(combo, QComboBox)
    assert combo.currentText() == "Unit cell"
    assert combo.isEnabled() is False

    seen: list[tuple[dict[str, object], tuple[str, ...]]] = []
    answer_parameter_dialogs(
        monkeypatch,
        on_open=lambda dialog: seen.append((dialog.collect_values(), dialog.advanced_names())),
        accept=False,
    )
    click_button(widget._table.cellWidget(0, widget._CONFIGURE_COLUMN))
    assert len(seen) == 1
    assert seen[0][0]["cut_off_energy"] == ValueWithUnit(400.0, "eV")
    assert seen[0][0]["elec_energy_tol"] == ValueWithUnit(1e-6, "eV")
    assert seen[0][0]["symmetry_generate"] is True
    assert "max_scf_cycles" not in seen[0][1]

    # Built config uses recorded settings for the locked row, while persisted draft stays intact.
    config = widget._build_config_or_warn()
    assert config is not None
    assert config.rows[0].supercell_matrix is None
    assert config.rows[0].parameter_values["cut_off_energy"] == ValueWithUnit(400.0, "eV")
    saved_draft = widget.collect_state()["rows"][0]
    assert saved_draft["supercell_matrix"] == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
    assert saved_draft["parameter_values"]["cut_off_energy"] == ValueWithUnit(650.0, "eV")
    assert saved_draft["added_advanced"] == ["max_scf_cycles"]

    # Switching back to an unconfigured structure restores the editable draft in the UI.
    widget.set_runtime_states({})
    assert combo.currentText() == "2x2x2"
    assert combo.isEnabled() is True
    seen.clear()
    click_button(widget._table.cellWidget(0, widget._CONFIGURE_COLUMN))
    assert seen[0][0]["cut_off_energy"] == ValueWithUnit(650.0, "eV")
    assert "max_scf_cycles" in seen[0][1]
    widget.close()


@pytest.mark.parametrize(
    ("clicked_row", "submitted_by_key", "cancelling_by_key", "expected_detail"),
    [
        (
            0,
            {"source_01": 1, "source_02": 0},
            {"source_01": 0, "source_02": 0},
            "With 'All 2 selected rows', 1 submitted job will be removed.\n"
            "With 'This row only', 1 submitted job will be removed.",
        ),
        (
            1,
            {"source_01": 1, "source_02": 0},
            {"source_01": 0, "source_02": 0},
            "With 'All 2 selected rows', 1 submitted job will be removed.",
        ),
        (
            0,
            {"source_01": 2, "source_02": 1},
            {"source_01": 1, "source_02": 0},
            "With 'All 2 selected rows', 1 job is queued or running and will be cancelled. "
            "2 submitted jobs will be removed.\n"
            "With 'This row only', 1 job is queued or running and will be cancelled. "
            "1 submitted job will be removed.",
        ),
    ],
    ids=["clicked-has-hidden-job", "other-has-hidden-job", "cancelling-and-hidden-settled"],
)
def test_uep_removal_scope_prompt_discloses_hidden_submitted_jobs(
    qapp,
    monkeypatch,
    clicked_row: int,
    submitted_by_key: dict[str, int],
    cancelling_by_key: dict[str, int],
    expected_detail: str,
) -> None:
    widget = UEPWidget()
    widget.set_form_state({"rows": [{"label": "source_01"}, {"label": "source_02"}]})
    widget.set_runtime_states({})
    widget.set_row_remover(
        StubRowRemover(
            cancelling=lambda keys: sum(cancelling_by_key.get(str(key), 0) for key in keys),
            submitted=lambda keys: sum(submitted_by_key.get(str(key), 0) for key in keys),
        )
    )
    details: list[str] = []

    def _ask(*_args, **kwargs):
        details.append(str(kwargs.get("detail", "")))
        return SelectionScope.CANCEL

    monkeypatch.setattr(selection_snapshot_module, "ask_selection_scope", _ask)

    select_table_rows(widget._table, (0, 1))
    remove_button = widget._table.cellWidget(clicked_row, widget._REMOVE_COLUMN)
    remove_button.selection_snapshot_rows = (0, 1)
    remove_button.clicked.emit()

    assert details == [expected_detail]
    assert widget._table.rowCount() == 2
    widget.close()


def test_uep_refresh_and_config_for_rows_do_not_scan_table_per_row(qapp, monkeypatch) -> None:
    widget = UEPWidget()
    widget.set_form_state({"rows": [{"label": f"source_{index:02d}"} for index in range(1, 21)]})
    widget.set_runtime_states(
        {
            "source_01": UepRunState(
                status="completed",
                total_energy=-10.5,
                density_available=True,
                ran_supercell_matrix=None,
                ran_parameters={"cut_off_energy": ValueWithUnit(400.0, "eV")},
                ran_added_advanced=(),
            )
        }
    )
    scans = 0
    original = widget._row_location_for_id

    def _counted(row_id: int):
        nonlocal scans
        scans += 1
        return original(row_id)

    monkeypatch.setattr(widget, "_row_location_for_id", _counted)

    widget.set_row_remover(
        StubRowRemover(
            submitted=lambda keys: sum(1 for key in keys if key in {"source_01", "source_02"})
        )
    )
    widget._refresh_all_rows()
    config = widget.config_for_rows(widget._row_entries())
    row_ids = tuple(entry.row_id for entry in widget._row_entries())
    consequence = widget._removal_consequence(row_ids)

    assert scans == 0
    assert len(config.rows) == 20
    assert config.rows[0].parameter_values["cut_off_energy"] == ValueWithUnit(400.0, "eV")
    assert consequence == "2 submitted jobs will be removed."
    widget.close()


def test_uep_widget_configure_ok_untouched_without_project_kpoint_grid_changes_nothing(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = UEPWidget()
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
    before_job = expand_uep_jobs(
        host_structure=si_pair_host(),
        config=before_config,
        project_cutoff_energy=None,
        project_kpoint_grid=None,
        project_kpoint_reference_lattice=None,
    ).jobs[0]
    before_cell = write_cell(before_job.cell_file)
    before_param = write_param(before_job.param_file)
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
    stored = widget._row_parameter_values.get(row_id, {})
    assert "kpoint_mp_grid" not in stored
    assert "kpoint_mp_spacing" not in stored

    after_config = widget.config_for_rows(widget._row_entries())
    after_job = expand_uep_jobs(
        host_structure=si_pair_host(),
        config=after_config,
        project_cutoff_energy=None,
        project_kpoint_grid=None,
        project_kpoint_reference_lattice=None,
    ).jobs[0]
    assert write_cell(after_job.cell_file) == before_cell
    assert write_param(after_job.param_file) == before_param
    widget.close()


@pytest.mark.parametrize(
    ("choice", "chosen_value"),
    [
        ("kpoint_mp_grid", (2, 2, 2)),
        ("kpoint_mp_spacing", ValueWithUnit(0.04, "1/ang")),
    ],
)
def test_uep_widget_configure_can_select_kpoint_option_without_project_grid(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
    choice: str,
    chosen_value: object,
) -> None:
    widget = UEPWidget()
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
    widget.close()


def test_uep_table_fills_wide_viewport_and_scrolls_narrow_without_clipping(
    designed_text_scale,
) -> None:
    qapp = designed_text_scale
    widget = UEPWidget()
    widget.resize(1280, 600)
    widget.show()
    qapp.processEvents()
    table = widget._table

    # Empty page shows the empty-state hint instead of the table.
    assert widget._empty_rows_label is not None
    assert widget._empty_rows_label.isVisible() is True
    assert table.isVisible() is False

    # Adding a row reveals the table and fills the wide viewport with no gutter.
    widget._add_row()
    qapp.processEvents()
    assert widget._empty_rows_label.isVisible() is False
    assert table.isVisible() is True
    assert abs(table.horizontalHeader().length() - table.viewport().width()) <= 1
    assert table.horizontalScrollBar().maximum() == 0

    # Populating a row with a long energy value keeps every column whole and flush.
    widget.set_runtime_states(
        {widget._label_at_row(0): UepRunState(status="completed", total_energy=-12345.6789)}
    )
    qapp.processEvents()
    assert table.item(0, widget._TOTAL_ENERGY_COLUMN).text() == "-12345.679"
    assert abs(table.horizontalHeader().length() - table.viewport().width()) <= 1
    assert table.horizontalScrollBar().maximum() == 0
    assert table.columnWidth(widget._TOTAL_ENERGY_COLUMN) >= table.sizeHintForColumn(
        widget._TOTAL_ENERGY_COLUMN
    )

    # Narrow viewport preserves every floor and activates the horizontal scrollbar.
    widget.resize(600, 600)
    qapp.processEvents()
    assert table.columnWidth(widget._LABEL_COLUMN) >= widget._LABEL_COLUMN_WIDTH
    assert table.columnWidth(widget._SUPERCELL_COLUMN) >= widget._SUPERCELL_COLUMN_WIDTH
    assert table.columnWidth(widget._TOTAL_ENERGY_COLUMN) >= max(
        table.horizontalHeader().sectionSizeHint(widget._TOTAL_ENERGY_COLUMN),
        table.sizeHintForColumn(widget._TOTAL_ENERGY_COLUMN),
    )
    assert table.horizontalScrollBar().maximum() > 0
    widget.close()


def test_uep_table_preserves_dragged_label_width_across_resizes(designed_text_scale) -> None:
    qapp = designed_text_scale
    widget = UEPWidget()
    widget._add_row()
    widget.resize(1280, 600)
    widget.show()
    qapp.processEvents()
    table = widget._table

    table.setColumnWidth(widget._LABEL_COLUMN, 220)
    qapp.processEvents()
    assert table.columnWidth(widget._LABEL_COLUMN) == 220
    assert abs(table.horizontalHeader().length() - table.viewport().width()) <= 1

    widget.resize(1400, 600)
    qapp.processEvents()
    assert table.columnWidth(widget._LABEL_COLUMN) == 220
    assert abs(table.horizontalHeader().length() - table.viewport().width()) <= 1

    widget.resize(600, 600)
    qapp.processEvents()
    assert table.columnWidth(widget._LABEL_COLUMN) == 220
    assert table.horizontalScrollBar().maximum() > 0
    widget.close()


def test_uep_widget_source_structure_selector_is_inline_and_shown_only_for_multiple_options(
    qapp,
) -> None:
    from PySide6.QtWidgets import QGroupBox, QLabel

    widget = UEPWidget()
    widget.show()
    qapp.processEvents()
    try:
        group_titles = [group.title() for group in widget.findChildren(QGroupBox)]
        assert "Source Structure" not in group_titles
        assert group_titles == ["UEP Source Jobs"]

        # Hidden initially with 0 options.
        assert widget._source_structure_container.isVisible() is False
        assert widget.selected_source_structure_id() is None

        # Empty source options keep the host prerequisite visible in the empty-state hint.
        widget.set_source_structure_options(
            [],
            selected_id=None,
            summary="Load a host structure before configuring the UEP workflow.",
        )
        qapp.processEvents()
        assert widget._source_structure_container.isVisible() is False
        assert widget._empty_rows_label is not None
        assert (
            widget._empty_rows_label.text()
            == "Load a host structure before configuring the UEP workflow."
        )

        widget.set_source_structure_options([], selected_id=None)
        qapp.processEvents()
        assert (
            widget._empty_rows_label.text()
            == "Load a host structure first, then add a job to calculate its charge density."
        )

        # Hidden with 1 option, while still holding the selected structure id and restoring empty hint.
        widget.set_source_structure_options(
            [{"id": "host", "label": "Host structure"}],
            selected_id="host",
        )
        qapp.processEvents()
        assert widget._source_structure_container.isVisible() is False
        assert widget.selected_source_structure_id() == "host"
        assert widget.collect_state()["selected_source_structure_id"] == "host"
        assert (
            widget._empty_rows_label.text()
            == "Add a job to calculate the host's charge density on the unit cell or a saved supercell."
        )

        # Shown with >=2 options, with buddy label, accessible name and tooltip.
        widget.set_source_structure_options(
            [
                {"id": "host", "label": "Host structure"},
                {"id": "relaxed", "label": "Relaxed — relax_1"},
            ],
            selected_id="relaxed",
        )
        qapp.processEvents()
        assert widget._source_structure_container.isVisible() is True
        assert widget.selected_source_structure_id() == "relaxed"
        assert widget._source_structure_combo.accessibleName() == "Structure"
        assert widget._source_structure_combo.toolTip() == "Relaxed — relax_1"
        labels = [
            label
            for label in widget._source_structure_container.findChildren(QLabel)
            if label.buddy() is widget._source_structure_combo
        ]
        assert len(labels) == 1
        assert labels[0].text() == "Structure"

        # Hidden again when pruned back to 1 option.
        widget.set_source_structure_options(
            [{"id": "relaxed", "label": "Relaxed — relax_1"}],
            selected_id="relaxed",
        )
        qapp.processEvents()
        assert widget._source_structure_container.isVisible() is False
        assert widget.selected_source_structure_id() == "relaxed"
    finally:
        widget.close()


def test_uep_widget_wording_empty_state_and_no_markdown_backticks(qapp, monkeypatch) -> None:
    from PySide6.QtWidgets import QLabel

    widget = UEPWidget()
    widget.show()
    qapp.processEvents()
    try:
        label_texts = [label.text() for label in widget.findChildren(QLabel)]
        assert (
            "Find candidate muon sites cheaply from the host's electrostatic potential: "
            "one CASTEP calculation, then a search of the potential's minima."
        ) in label_texts
        assert (
            "Add a job to calculate the host's charge density on the unit cell or a saved supercell."
            in label_texts
        )

        # Click the visible Add job button rather than calling private helpers.
        assert widget._add_row_button is not None
        click_button(widget._add_row_button)
        qapp.processEvents()

        button = widget._table.cellWidget(0, widget._WIZARD_COLUMN)
        assert isinstance(button, QPushButton)
        assert button.text() == "Open analysis"
        assert button.accessibleName() == "Open analysis for source_01"
        assert button.toolTip() == (
            "Complete the source job and ensure .den_fmt and .castep outputs are available first."
        )
        assert "`" not in button.toolTip()

        # Open the row's Configure… dialog and verify the rendered intro text has no backticks.
        dialog_labels: list[list[str]] = []
        answer_parameter_dialogs(
            monkeypatch,
            on_open=lambda dialog: dialog_labels.append(
                [label.text() for label in dialog.findChildren(QLabel)]
            ),
            accept=False,
        )
        configure_button = widget._table.cellWidget(0, widget._CONFIGURE_COLUMN)
        assert isinstance(configure_button, QPushButton)
        click_button(configure_button)
        qapp.processEvents()

        assert len(dialog_labels) == 1
        intro_matches = [text for text in dialog_labels[0] if ".den_fmt." in text]
        assert intro_matches == [
            "Included UEP source jobs: 'source_01'\n"
            "UEP source jobs are CASTEP single-point calculations. "
            "Formatted density output stays enabled because the UEP analysis requires .den_fmt."
        ]
        assert all("`" not in text for text in dialog_labels[0])
    finally:
        widget.close()


def test_a_reset_uep_cutoff_follows_a_project_cutoff_changed_later(qapp, monkeypatch) -> None:
    widget = UEPWidget()
    widget._add_row()
    widget.set_project_defaults(cutoff_energy=500.0, kpoint_grid=None)

    def _own_cutoff(dialog: ParameterDialog) -> int:
        dialog._rows["cut_off_energy"].editor.set_value(ValueWithUnit(700.0, "eV"))
        return QDialog.DialogCode.Accepted

    def _reset_cutoff(dialog: ParameterDialog) -> int:
        dialog._reset_buttons["basis_precision"].click()
        return QDialog.DialogCode.Accepted

    for answer in (_own_cutoff, _reset_cutoff):
        monkeypatch.setattr(ParameterDialog, "exec", answer)
        click_button(widget._table.cellWidget(0, widget._CONFIGURE_COLUMN))
    widget.set_project_defaults(cutoff_energy=800.0, kpoint_grid=None)

    # Reset leaves the row nothing of its own, so it takes the project's new cutoff.
    assert _run_and_render_params(widget, monkeypatch, project_cutoff=800.0) == {
        "source_01": ["CUT_OFF_ENERGY : 800 eV", "ELEC_ENERGY_TOL : 1e-06 eV"]
    }
