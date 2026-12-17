"""Behavior tests for the muon-relaxation widget."""

from __future__ import annotations

from uuid import uuid4

import pytest

from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QToolButton,
)

from mufinder.app import workflow_table_utils
from mufinder.app import selection_snapshot as selection_snapshot_module
from mufinder.app.selection_snapshot import SelectionScope
from mufinder.app.muon_relaxation_widget import MuonRelaxationWidget
from mufinder.app.param_dialog import ParameterDialog
from mufinder.app.relaxation_types import RelaxationRunState
from mufinder.app.theme import THEME_DARK, THEME_LIGHT, apply_theme, status_brush
from mufinder.castep_io.gui_metadata import keyword_visible_in_workflow
from mufinder.app.workflow_table_utils import EXPORT_RELAXED_STRUCTURE_ACTION_TEXT
from mufinder.castep_io.types import ValueWithUnit
from mufinder.domain.charge_states import MUONIUM_CHARGE_STATE, POSITIVE_MUON_CHARGE_STATE
from mufinder.services.structure_export import NO_STRUCTURE_REASON, RelaxedStructureExport
from mufinder.app import workflow_row_widget as workflow_row_widget_module
from tests.support.controllers import StubRowRemover
from tests.support.parameter_dialogs import check_dialog_names_rows
from tests.support.qt import (
    answer_next_message_box,
    click_button,
    open_and_take_focus,
    pump_until,
    record_warnings,
    select_table_rows,
)
from tests.support.row_configure import check_row_configure_targets
from tests.support.row_menu import (
    ENDED_ROW_STATUSES,
    assert_offers_no_reset,
    install_fake_menu,
    open_row_menu,
    trigger,
)


def test_muon_relaxation_widget_stages_sites_with_positive_muon_default(qapp) -> None:
    widget = MuonRelaxationWidget()
    site_id = uuid4()

    widget.add_staged_sites(
        [
            {
                "id": str(site_id),
                "label": "Random Site 1",
                "fractional_position": [0.1, 0.2, 0.3],
            }
        ]
    )

    assert widget._table.rowCount() == 1
    assert widget._charge_tabs.count() == 2
    assert widget._charge_tabs.tabText(0) == "Positive muon"
    assert widget._charge_tabs.tabText(1) == "Muonium"
    assert widget._table.item(0, 0).text() == "Random Site 1"
    assert widget._table.horizontalHeaderItem(widget._INITIAL_FX_COLUMN).text() == "fX"
    assert widget._table.horizontalHeaderItem(widget._FINAL_FX_COLUMN).text() == "fX"
    assert "Charge" not in [
        widget._table.horizontalHeaderItem(column).text()
        for column in range(widget._table.columnCount())
        if widget._table.horizontalHeaderItem(column) is not None
    ]
    assert widget._table.horizontalHeader()._groups == (
        (widget._INITIAL_FX_COLUMN, widget._INITIAL_FZ_COLUMN, "Initial"),
        (widget._FINAL_FX_COLUMN, widget._FINAL_FZ_COLUMN, "Final"),
    )
    assert widget._table.item(0, widget._INITIAL_FX_COLUMN).text() == "0.100"
    assert widget._tables_by_charge_state["muonium"].rowCount() == 0

    config = widget._build_config_or_warn()
    assert config is not None
    assert config.rows[0].site_id == site_id
    assert config.rows[0].charge_state == "positive_muon"


def test_muon_relaxation_widget_tabbed_tables_use_square_corner_theme(qapp) -> None:
    widget = MuonRelaxationWidget()

    for table in widget._tables_by_charge_state.values():
        assert table.property("tabbedTable") == "true"
        assert table.property("squareTopCorners") == "true"


def test_muon_relaxation_widget_label_and_supercell_can_be_dragged(qapp) -> None:
    widget = MuonRelaxationWidget()

    for table in widget._tables_by_charge_state.values():
        header = table.horizontalHeader()
        for column in (widget._LABEL_COLUMN, widget._SUPERCELL_COLUMN):
            assert header.sectionResizeMode(column) == QHeaderView.ResizeMode.Interactive
        assert (
            header.sectionResizeMode(widget._INITIAL_FX_COLUMN)
            == QHeaderView.ResizeMode.ResizeToContents
        )


def test_muon_table_fits_the_default_window_in_its_worst_realistic_row(qapp) -> None:
    # 893 px is the table's viewport at the 1280x864 default window with a vertical scrollbar.
    apply_theme(qapp, THEME_LIGHT)
    view = MuonRelaxationWidget()
    view.resize(964, 600)
    view.add_staged_sites(
        [
            {
                "id": str(uuid4()),
                "label": f"Attached-F Site {index}",
                "fractional_position": [0.123, 0.456, 0.789],
            }
            for index in range(40)
        ]
    )
    view.show()
    table = view._table
    view.set_runtime_states(
        {
            view._submission_key_at_row(row, table=table): RelaxationRunState(
                status="not converged",
                total_energy=-144985.741,
                final_fractional_position=(0.123, 0.456, 0.789),
            )
            for row in range(table.rowCount())
        }
    )
    QApplication.processEvents()
    view.resize(view.width() - table.viewport().width() + 893, 600)
    QApplication.processEvents()

    assert table.item(0, view._STATUS_COLUMN).text() == "not converged"
    assert table.horizontalHeader().length() <= 893
    assert table.horizontalScrollBar().maximum() == 0
    view.close()


def test_muon_table_fills_wide_viewport_and_scrolls_narrow_without_clipping(
    designed_text_scale,
) -> None:
    view = MuonRelaxationWidget()
    view.resize(1280, 600)
    view.show()
    QApplication.processEvents()
    table = view._table

    # Empty page shows the empty-state hint instead of the charge-state tabs.
    assert view._empty_rows_label is not None
    assert view._empty_rows_label.isVisible() is True
    assert view._charge_tabs.isVisible() is False

    # Populated row reveals the tabs, expands Total Energy and stays flush at wide viewport.
    view.add_staged_sites(
        [{"id": str(uuid4()), "label": "Site 1", "fractional_position": [0.123, 0.456, 0.789]}],
        charge_states=("positive_muon", "muonium"),
    )
    QApplication.processEvents()
    assert view._empty_rows_label.isVisible() is False
    assert view._charge_tabs.isVisible() is True
    assert abs(table.horizontalHeader().length() - table.viewport().width()) <= 1
    assert table.horizontalScrollBar().maximum() == 0
    view.set_runtime_states(
        {
            view._submission_key_at_row(0, table=t): RelaxationRunState(
                status="completed",
                total_energy=-144985.741,
                final_fractional_position=(0.234, 0.567, 0.891),
            )
            for t in view._tables_by_charge_state.values()
        }
    )
    QApplication.processEvents()
    assert abs(table.horizontalHeader().length() - table.viewport().width()) <= 1
    assert table.columnWidth(view._TOTAL_ENERGY_COLUMN) >= table.sizeHintForColumn(
        view._TOTAL_ENERGY_COLUMN
    )

    # Switching to Muonium tab also fills wide viewport cleanly.
    view._charge_tabs.setCurrentIndex(1)
    QApplication.processEvents()
    muonium_table = view._tables_by_charge_state["muonium"]
    assert abs(muonium_table.horizontalHeader().length() - muonium_table.viewport().width()) <= 1

    # Narrow viewport (simulating 1160x776 window and 700 px) preserves floors and scrolls.
    view._charge_tabs.setCurrentIndex(0)
    for page_width in (840, 700):
        view.resize(page_width, 600)
        QApplication.processEvents()
        assert table.columnWidth(view._LABEL_COLUMN) >= view._LABEL_COLUMN_WIDTH
        assert table.columnWidth(view._SUPERCELL_COLUMN) >= view._SUPERCELL_COLUMN_WIDTH
        assert table.columnWidth(view._TOTAL_ENERGY_COLUMN) >= max(
            table.horizontalHeader().sectionSizeHint(view._TOTAL_ENERGY_COLUMN),
            table.sizeHintForColumn(view._TOTAL_ENERGY_COLUMN),
        )
        assert table.horizontalScrollBar().maximum() > 0
    view.close()


def test_muon_table_preserves_dragged_supercell_width_across_resizes(designed_text_scale) -> None:
    view = MuonRelaxationWidget()
    view.add_staged_sites(
        [{"id": str(uuid4()), "label": "Site 1", "fractional_position": [0.1, 0.2, 0.3]}]
    )
    view.resize(1280, 600)
    view.show()
    QApplication.processEvents()
    table = view._table

    table.setColumnWidth(view._SUPERCELL_COLUMN, 230)
    QApplication.processEvents()
    assert table.columnWidth(view._SUPERCELL_COLUMN) == 230
    assert abs(table.horizontalHeader().length() - table.viewport().width()) <= 1

    view.resize(1400, 600)
    QApplication.processEvents()
    assert table.columnWidth(view._SUPERCELL_COLUMN) == 230
    assert abs(table.horizontalHeader().length() - table.viewport().width()) <= 1

    view.resize(700, 600)
    QApplication.processEvents()
    assert table.columnWidth(view._SUPERCELL_COLUMN) == 230
    assert table.horizontalScrollBar().maximum() > 0
    view.close()


def test_muon_relaxation_widget_exposes_geometry_optimization_parameters(qapp) -> None:
    widget = MuonRelaxationWidget()

    visible_basic = {
        spec.name
        for spec in widget._specs
        if keyword_visible_in_workflow(
            spec,
            workflow_stage="muon_relaxation",
            include_advanced=False,
        )
    }

    assert {
        "geom_max_iter",
        "geom_energy_tol",
        "geom_force_tol",
        "geom_disp_tol",
        "geom_stress_tol",
        "geom_frequency_est",
    } <= visible_basic


def test_muon_relaxation_widget_defaults_continuation_to_default(qapp) -> None:
    widget = MuonRelaxationWidget()
    dialog = ParameterDialog(specs=widget._specs, workflow_stage="muon_relaxation")
    dialog.set_values(widget._default_params)

    assert widget._default_params["continuation"] == "DEFAULT"
    assert dialog.collect_values()["continuation"] == "DEFAULT"

    dialog._rows["continuation"].editor.set_value("CUSTOM")
    dialog._reset_parameter("continuation")

    assert dialog.collect_values()["continuation"] == "DEFAULT"


def test_muon_relaxation_widget_does_not_default_symmetry_generate(qapp) -> None:
    widget = MuonRelaxationWidget()
    dialog = ParameterDialog(specs=widget._specs, workflow_stage="muon_relaxation")
    dialog.set_values(widget._default_params)

    assert "symmetry_generate" not in widget._default_params
    assert "symmetry_generate" not in dialog.collect_values()


def test_muon_relaxation_widget_defaults_geometry_max_iterations_to_300(qapp) -> None:
    widget = MuonRelaxationWidget()
    dialog = ParameterDialog(specs=widget._specs, workflow_stage="muon_relaxation")
    dialog.set_values(widget._default_params)

    assert widget._default_params["geom_max_iter"] == 300
    assert dialog.collect_values()["geom_max_iter"] == 300

    dialog._rows["geom_max_iter"].editor.set_value(30)
    dialog._reset_parameter("geom_max_iter")

    assert dialog.collect_values()["geom_max_iter"] == 300


def test_muon_relaxation_widget_can_stage_both_charge_states(qapp) -> None:
    widget = MuonRelaxationWidget()
    site_id = uuid4()

    widget.add_staged_sites(
        [
            {
                "id": str(site_id),
                "label": "Shared Site",
                "fractional_position": [0.1, 0.2, 0.3],
            }
        ],
        charge_states=("positive_muon", "muonium"),
    )

    positive = widget._tables_by_charge_state["positive_muon"]
    muonium = widget._tables_by_charge_state["muonium"]
    assert positive.rowCount() == 1
    assert muonium.rowCount() == 1
    assert positive.item(0, widget._LABEL_COLUMN).text() == "Shared Site"
    assert muonium.item(0, widget._LABEL_COLUMN).text() == "Shared Site"

    config = widget._build_config_or_warn()
    assert config is not None
    assert [row.charge_state for row in config.rows] == ["positive_muon", "muonium"]


def test_muon_relaxation_widget_emits_analysis_workspace_from_selected_rows(qapp) -> None:
    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [
            {
                "id": str(uuid4()),
                "label": "Site A",
                "fractional_position": [0.1, 0.2, 0.3],
            },
            {
                "id": str(uuid4()),
                "label": "Site B",
                "fractional_position": [0.4, 0.5, 0.6],
            },
        ]
    )
    captured: list[list[str]] = []
    widget.analysis_workspace_requested.connect(lambda labels: captured.append(labels))

    widget._table.selectRow(1)
    widget._create_analysis_workspace_from_selection()

    assert captured == [["positivemuon:Site B"]]


def test_muon_relaxation_widget_queued_row_locks_controls_and_parameters(qapp) -> None:
    widget = MuonRelaxationWidget()
    site_id = uuid4()
    widget.add_staged_sites(
        [
            {
                "id": str(site_id),
                "label": "Queued Site",
                "fractional_position": [0.1, 0.2, 0.3],
            }
        ]
    )
    widget.set_runtime_states({"positivemuon:Queued Site": RelaxationRunState(status="queued")})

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


def test_muon_relaxation_widget_cancelled_row_keeps_parameters_editable(qapp) -> None:
    widget = MuonRelaxationWidget()
    site_id = uuid4()
    widget.add_staged_sites(
        [
            {
                "id": str(site_id),
                "label": "Cancelled Site",
                "fractional_position": [0.1, 0.2, 0.3],
                "charge_state": "positive_muon",
            }
        ]
    )

    widget.set_runtime_states(
        {"positivemuon:Cancelled Site": RelaxationRunState(status="cancelled")}
    )

    label_item = widget._table.item(0, widget._LABEL_COLUMN)
    assert label_item is not None
    assert bool(label_item.flags() & Qt.ItemFlag.ItemIsEditable)
    combo = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
    assert isinstance(combo, QComboBox)
    assert combo.isEnabled()
    row_id = widget._row_id_at(0)
    assert row_id is not None
    assert widget._row_parameters_locked((row_id,)) is False


def test_muon_relaxation_widget_state_roundtrip_preserves_muonium(qapp) -> None:
    site_id = uuid4()
    widget = MuonRelaxationWidget()
    widget.set_form_state(
        {
            "rows": [
                {
                    "site_id": str(site_id),
                    "label": "Manual Site 1",
                    "fractional_position": [0.4, 0.5, 0.6],
                    "charge_state": "muonium",
                }
            ]
        }
    )

    state = widget.collect_state()

    assert state["rows"][0]["site_id"] == str(site_id)
    assert state["rows"][0]["charge_state"] == "muonium"
    assert state["rows"][0]["fractional_position"] == [0.4, 0.5, 0.6]


def test_muon_relaxation_widget_allows_same_site_to_be_staged_multiple_times(qapp) -> None:
    site_id = uuid4()
    widget = MuonRelaxationWidget()

    row = {
        "id": str(site_id),
        "label": "Random Site 1",
        "fractional_position": [0.1, 0.2, 0.3],
    }
    widget.add_staged_sites([row])
    widget.add_staged_sites([row])

    assert widget._table.rowCount() == 2
    assert widget._table.item(0, 0).text() == "Random Site 1"
    assert widget._table.item(1, 0).text() == "Random Site 1 2"

    config = widget._build_config_or_warn()
    assert config is not None
    assert [entry.site_id for entry in config.rows] == [site_id, site_id]


def test_muon_relaxation_widget_delete_shortcut_removes_selected_jobs(qapp) -> None:
    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [
            {"id": str(uuid4()), "label": "Site A", "fractional_position": [0.1, 0.2, 0.3]},
            {"id": str(uuid4()), "label": "Site B", "fractional_position": [0.4, 0.5, 0.6]},
        ]
    )
    removed: list[list[str]] = []
    widget.remove_requested.connect(lambda labels: removed.append(list(labels)))

    widget._table.selectRow(0)
    widget._delete_shortcut.activated.emit()

    assert removed == [["positivemuon:Site A"]]
    assert widget._table.rowCount() == 1
    assert widget._label_at_row(0, table=widget._table) == "Site B"


def test_muon_relaxation_widget_delete_shortcut_removes_current_job_without_selection(qapp) -> None:
    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [
            {"id": str(uuid4()), "label": "Site A", "fractional_position": [0.1, 0.2, 0.3]},
            {"id": str(uuid4()), "label": "Site B", "fractional_position": [0.4, 0.5, 0.6]},
        ]
    )
    removed: list[list[str]] = []
    widget.remove_requested.connect(lambda labels: removed.append(list(labels)))

    widget._table.setCurrentCell(1, widget._LABEL_COLUMN)
    widget._table.clearSelection()
    widget._delete_shortcut.activated.emit()

    assert removed == [["positivemuon:Site B"]]
    assert widget._table.rowCount() == 1
    assert widget._label_at_row(0, table=widget._table) == "Site A"


def test_muon_relaxation_widget_delete_shortcuts_include_cell_widgets(qapp) -> None:
    widget = MuonRelaxationWidget()

    assert widget._delete_shortcut.context() == Qt.ShortcutContext.WidgetWithChildrenShortcut
    assert widget._backspace_shortcut.context() == Qt.ShortcutContext.WidgetWithChildrenShortcut


def test_muon_relaxation_widget_delete_key_removes_selected_row_from_child_focus(qapp) -> None:
    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [
            {"id": str(uuid4()), "label": "Site A", "fractional_position": [0.1, 0.2, 0.3]},
            {"id": str(uuid4()), "label": "Site B", "fractional_position": [0.4, 0.5, 0.6]},
        ]
    )
    removed: list[list[str]] = []
    widget.remove_requested.connect(lambda labels: removed.append(list(labels)))
    configure_button = widget._table.cellWidget(0, widget._CONFIGURE_COLUMN)
    assert isinstance(configure_button, QPushButton)

    widget.show()
    widget._table.selectRow(0)
    configure_button.setFocus()
    qapp.processEvents()
    QTest.keyClick(configure_button, Qt.Key.Key_Delete)

    assert removed == [["positivemuon:Site A"]]
    assert widget._table.rowCount() == 1
    assert widget._label_at_row(0, table=widget._table) == "Site B"


def test_muon_relaxation_widget_backspace_shortcut_removes_selected_jobs_from_active_charge_tab(
    qapp,
) -> None:
    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [
            {"id": str(uuid4()), "label": "Shared Site", "fractional_position": [0.1, 0.2, 0.3]},
        ],
        charge_states=("positive_muon", "muonium"),
    )
    removed: list[list[str]] = []
    widget.remove_requested.connect(lambda labels: removed.append(list(labels)))
    muonium_table = widget._tables_by_charge_state["muonium"]

    widget._charge_tabs.setCurrentWidget(muonium_table)
    muonium_table.selectRow(0)
    widget._backspace_shortcut.activated.emit()

    assert removed == [["muonium:Shared Site"]]
    assert muonium_table.rowCount() == 0
    assert widget._tables_by_charge_state["positive_muon"].rowCount() == 1


def test_muon_relaxation_widget_project_cutoff_removes_basis_precision_default(
    qapp, monkeypatch
) -> None:
    from tests.support.job_tables import answer_parameter_dialogs
    from tests.support.qt import click_button

    site_id = uuid4()
    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [
            {
                "id": str(site_id),
                "label": "Random Site 1",
                "fractional_position": [0.1, 0.2, 0.3],
            }
        ]
    )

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

    widget.set_project_defaults(
        cutoff_energy=650.0, kpoint_grid=None, kpoint_reference_lattice=None
    )

    with_cutoff = _dialog_values()
    assert with_cutoff["cut_off_energy"] == ValueWithUnit(650.0, "eV")
    assert "basis_precision" not in with_cutoff

    widget.set_project_defaults(cutoff_energy=None, kpoint_grid=None, kpoint_reference_lattice=None)

    cleared = _dialog_values()
    assert cleared["basis_precision"] == "FINE"
    assert "cut_off_energy" not in cleared


def test_muon_relaxation_widget_explicit_basis_precision_removes_implicit_cutoff(qapp) -> None:
    site_id = uuid4()
    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [
            {
                "id": str(site_id),
                "label": "Random Site 1",
                "fractional_position": [0.1, 0.2, 0.3],
            }
        ]
    )
    widget.set_project_defaults(
        cutoff_energy=650.0, kpoint_grid=None, kpoint_reference_lattice=None
    )
    widget._row_parameter_values[1] = {"basis_precision": "FINE"}

    effective = widget._effective_params_for_row(1)
    assert effective["basis_precision"] == "FINE"
    assert "cut_off_energy" not in effective
    assert widget._build_config_or_warn() is not None


def test_muon_relaxation_configure_dialog_uses_radio_group_for_basis_control(qapp) -> None:
    widget = MuonRelaxationWidget()

    dialog = ParameterDialog(specs=widget._specs, workflow_stage="muon_relaxation")
    dialog.set_values(widget._default_params)

    assert "basis_precision" in dialog._rows
    assert "cut_off_energy" in dialog._rows
    assert dialog._rows["basis_precision"].radio is not None
    assert dialog._rows["cut_off_energy"].radio is not None
    assert "cut_off_energy" not in {spec.name for spec in dialog._available_advanced_specs()}


def test_muon_relaxation_widget_runtime_states_are_charge_aware(qapp) -> None:
    site_id = uuid4()
    widget = MuonRelaxationWidget()
    rows = [
        {
            "site_id": str(site_id),
            "label": "Shared Site",
            "fractional_position": [0.1, 0.2, 0.3],
            "charge_state": "positive_muon",
        },
        {
            "site_id": str(site_id),
            "label": "Shared Site",
            "fractional_position": [0.1, 0.2, 0.3],
            "charge_state": "muonium",
        },
    ]
    widget.set_form_state({"rows": rows})

    widget.set_runtime_states(
        {
            "positivemuon:Shared Site": RelaxationRunState(
                status="completed",
                total_energy=-12.3456789,
                final_fractional_position=(0.7, 0.8, 0.9),
            ),
            "muonium:Shared Site": RelaxationRunState(
                status="running",
                final_fractional_position=(0.4, 0.5, 0.6),
            ),
        }
    )

    assert (
        widget._table.horizontalHeaderItem(widget._TOTAL_ENERGY_COLUMN).text()
        == "Total Energy\n(eV)"
    )
    assert widget._table.item(0, widget._STATUS_COLUMN).text() == "completed"
    assert widget._table.item(0, widget._FINAL_FX_COLUMN).text() == "0.700"
    assert widget._table.item(0, widget._FINAL_FY_COLUMN).text() == "0.800"
    assert widget._table.item(0, widget._FINAL_FZ_COLUMN).text() == "0.900"
    assert widget._table.item(0, widget._TOTAL_ENERGY_COLUMN).text() == "-12.345679"
    muonium_table = widget._tables_by_charge_state["muonium"]
    assert muonium_table.item(0, widget._STATUS_COLUMN).text() == "running"
    assert muonium_table.item(0, widget._FINAL_FX_COLUMN).text() == "0.400"


def test_a_removal_that_does_not_go_ahead_keeps_a_blank_label_blank(qapp) -> None:
    widget = MuonRelaxationWidget()
    widget.set_form_state(
        {
            "rows": [
                {
                    "site_id": str(uuid4()),
                    "label": "site_2",
                    "fractional_position": [0.1, 0.2, 0.3],
                    "charge_state": "positive_muon",
                },
                {
                    "site_id": str(uuid4()),
                    "label": "Site B",
                    "fractional_position": [0.4, 0.5, 0.6],
                    "charge_state": "positive_muon",
                },
                {
                    "site_id": str(uuid4()),
                    "label": "Site C",
                    "fractional_position": [0.7, 0.8, 0.9],
                    "charge_state": "positive_muon",
                },
            ]
        }
    )
    # The user clears the third row's label while it is still a draft.
    widget._table.item(2, widget._LABEL_COLUMN).setText("")
    before = widget.collect_state()
    assert [row["label"] for row in before["rows"]] == ["site_2", "Site B", ""]
    # Cancel at a question: the remover drops no row.
    widget.set_row_remover(StubRowRemover())
    widget.show()
    widget._table.selectRow(0)
    widget._table.setFocus()
    qapp.processEvents()

    QTest.keyClick(widget._table, Qt.Key.Key_Delete)

    assert widget.collect_state() == before


def test_muon_relaxation_widget_submits_charge_qualified_selection(qapp) -> None:
    site_id = uuid4()
    widget = MuonRelaxationWidget()
    widget.set_form_state(
        {
            "rows": [
                {
                    "site_id": str(site_id),
                    "label": "Shared Site",
                    "fractional_position": [0.1, 0.2, 0.3],
                    "charge_state": "positive_muon",
                },
                {
                    "site_id": str(site_id),
                    "label": "Shared Site",
                    "fractional_position": [0.1, 0.2, 0.3],
                    "charge_state": "muonium",
                },
            ]
        }
    )
    submitted: list[list[str]] = []
    widget.submit_local_requested.connect(lambda payload: submitted.append(list(payload)))

    widget._charge_tabs.setCurrentWidget(widget._tables_by_charge_state["muonium"])
    widget._tables_by_charge_state["muonium"].selectRow(0)
    widget._run_local_selected_rows()

    assert submitted == [["muonium:Shared Site"]]


def test_muon_relaxation_widget_submits_current_charge_tab_without_selection(qapp) -> None:
    site_id = uuid4()
    widget = MuonRelaxationWidget()
    widget.set_form_state(
        {
            "rows": [
                {
                    "site_id": str(site_id),
                    "label": "Positive Only",
                    "fractional_position": [0.1, 0.2, 0.3],
                    "charge_state": "positive_muon",
                },
                {
                    "site_id": str(site_id),
                    "label": "Muonium Only",
                    "fractional_position": [0.1, 0.2, 0.3],
                    "charge_state": "muonium",
                },
            ]
        }
    )
    submitted: list[list[str]] = []
    widget.submit_local_requested.connect(lambda payload: submitted.append(list(payload)))

    widget._charge_tabs.setCurrentWidget(widget._tables_by_charge_state["muonium"])
    widget._run_local_selected_rows()

    assert submitted == [["muonium:Muonium Only"]]


def test_muon_relaxation_widget_ignores_hidden_charge_tab_selection_for_submission(qapp) -> None:
    site_id = uuid4()
    widget = MuonRelaxationWidget()
    widget.set_form_state(
        {
            "rows": [
                {
                    "site_id": str(site_id),
                    "label": "Shared Site",
                    "fractional_position": [0.1, 0.2, 0.3],
                    "charge_state": "positive_muon",
                },
                {
                    "site_id": str(site_id),
                    "label": "Shared Site",
                    "fractional_position": [0.1, 0.2, 0.3],
                    "charge_state": "muonium",
                },
            ]
        }
    )
    submitted: list[list[str]] = []
    widget.submit_local_requested.connect(lambda payload: submitted.append(list(payload)))

    widget._charge_tabs.setCurrentWidget(widget._tables_by_charge_state["positive_muon"])
    widget._tables_by_charge_state["muonium"].selectRow(0)
    widget._run_local_selected_rows()

    assert submitted == [["positivemuon:Shared Site"]]


def test_muon_relaxation_widget_locks_supercell_after_queue(qapp) -> None:
    widget = MuonRelaxationWidget()
    rows = [
        {
            "site_id": str(uuid4()),
            "label": "Queued Site",
            "fractional_position": [0.1, 0.2, 0.3],
            "charge_state": "positive_muon",
        },
        {
            "site_id": str(uuid4()),
            "label": "Ready Site",
            "fractional_position": [0.4, 0.5, 0.6],
            "charge_state": "positive_muon",
        },
    ]
    widget.set_form_state({"rows": rows})

    widget.set_runtime_states(
        {
            "positivemuon:Queued Site": RelaxationRunState(status="queued"),
            "positivemuon:Ready Site": RelaxationRunState(status="ready"),
        }
    )

    queued_supercell = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
    ready_supercell = widget._table.cellWidget(1, widget._SUPERCELL_COLUMN)
    assert isinstance(queued_supercell, QComboBox)
    assert isinstance(ready_supercell, QComboBox)
    assert not queued_supercell.isEnabled()
    assert ready_supercell.isEnabled()

    widget.set_runtime_states({"positivemuon:Queued Site": RelaxationRunState(status="ready")})

    assert queued_supercell.isEnabled()


def test_muon_relaxation_widget_supercell_selection_can_apply_to_selected_rows(
    qapp,
    monkeypatch,
) -> None:
    widget = MuonRelaxationWidget()
    widget.set_supercell_options(
        [
            {
                "label": "Shared 2x2x1",
                "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]],
            }
        ]
    )
    widget.add_staged_sites(
        [
            {"id": str(uuid4()), "label": "Site A", "fractional_position": [0.1, 0.2, 0.3]},
            {"id": str(uuid4()), "label": "Site B", "fractional_position": [0.4, 0.5, 0.6]},
        ]
    )
    first_id = widget._row_id_at(0)
    second_id = widget._row_id_at(1)
    assert first_id is not None
    assert second_id is not None

    monkeypatch.setattr(
        selection_snapshot_module,
        "ask_selection_scope",
        lambda *_args, **_kw: SelectionScope.ALL_SELECTED,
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
    # Simulate the press snapshot (real interaction captures this via mousePressEvent).
    combo.selection_snapshot_rows = (0, 1)
    combo.setCurrentIndex(combo.findText("Shared 2x2x1"))

    expected = ((2, 0, 0), (0, 2, 0), (0, 0, 1))
    assert widget.row_supercell_matrix(first_id) == expected
    assert widget.row_supercell_matrix(second_id) == expected


def _stage_muon_rows(widget: MuonRelaxationWidget, count: int) -> None:
    widget.add_staged_sites(
        [
            {
                "id": str(uuid4()),
                "label": f"Site {index}",
                "fractional_position": [0.1 * index, 0.2, 0.3],
            }
            for index in range(count)
        ]
    )


def test_muon_relaxation_batch_configure_button_tracks_selection(qapp) -> None:
    widget = MuonRelaxationWidget()
    _stage_muon_rows(widget, 2)

    assert widget._batch_configure_button.text() == "Configure selected parameters…"
    widget._refresh_batch_button_state()
    assert widget._batch_configure_button.isEnabled() is False

    select_table_rows(widget._active_table(), (0, 1))
    widget._refresh_batch_button_state()
    assert widget._batch_configure_button.isEnabled() is True

    widget._active_table().clearSelection()
    widget._refresh_batch_button_state()
    assert widget._batch_configure_button.isEnabled() is False


def test_muon_relaxation_batch_configure_applies_to_all_selected_rows(qapp, monkeypatch) -> None:
    widget = MuonRelaxationWidget()
    _stage_muon_rows(widget, 3)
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
        lambda _self: {"task": "GEOMETRYOPTIMIZATION", "max_scf_cycles": 88},
    )
    monkeypatch.setattr(
        ParameterDialog,
        "advanced_names",
        lambda _self: (),
    )

    select_table_rows(widget._active_table(), (0, 2))
    widget._configure_selected_rows()

    assert widget._row_parameter_values[first_id]["max_scf_cycles"] == 88
    assert widget._row_parameter_values[third_id]["max_scf_cycles"] == 88
    assert widget._row_parameter_values.get(unselected_id, {}) == {}


def test_muon_relaxation_batch_configure_empty_selection_shows_info(qapp, monkeypatch) -> None:
    widget = MuonRelaxationWidget()
    _stage_muon_rows(widget, 1)

    infos: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _parent, title, _message: infos.append(title),
    )
    opened: list[int] = []
    monkeypatch.setattr(
        MuonRelaxationWidget,
        "_open_parameter_dialog",
        lambda _self, _ids: opened.append(1),
    )

    widget._active_table().clearSelection()
    widget._configure_selected_rows()

    assert infos == ["No rows selected"]
    assert opened == []


def test_muon_relaxation_row_configure_opens_its_row_only(qapp, monkeypatch) -> None:
    # A row's Configure opens that row alone, without asking, whatever is
    # selected; Configure Selected and the row menu open the selection, and the
    # row's remove button still asks.
    widget = MuonRelaxationWidget()
    _stage_muon_rows(widget, 3)
    opened: list[set] = []
    monkeypatch.setattr(
        workflow_row_widget_module,
        "run_row_parameter_dialog",
        lambda request, parent=None: opened.append(set(request.row_values)),
    )
    widget.show()
    table = widget._active_table()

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


def test_muon_relaxation_batch_configure_does_not_swallow_delete_shortcut(qapp) -> None:
    # Adding the batch-configure button must not consume the widget-scoped
    # Delete/Backspace shortcuts (WidgetWithChildrenShortcut) that remove rows.
    widget = MuonRelaxationWidget()
    _stage_muon_rows(widget, 2)
    removed: list[list[str]] = []
    widget.remove_requested.connect(lambda labels: removed.append(list(labels)))

    select_table_rows(widget._active_table(), (0,))
    widget._delete_shortcut.activated.emit()
    assert removed and widget._table.rowCount() == 1

    select_table_rows(widget._active_table(), (0,))
    widget._backspace_shortcut.activated.emit()
    assert widget._table.rowCount() == 0


@pytest.mark.parametrize("status", ENDED_ROW_STATUSES)
def test_muon_relaxation_widget_ended_row_menu_runs_configures_and_removes_without_reset(
    qapp, monkeypatch, status
) -> None:
    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [
            {
                "id": str(uuid4()),
                "label": "Ended Site",
                "fractional_position": [0.1, 0.2, 0.3],
            }
        ]
    )
    widget.set_runtime_states({"positivemuon:Ended Site": RelaxationRunState(status=status)})
    widget.set_continuable_predicate(lambda _key: True)
    submitted: list[object] = []
    configured: list[object] = []
    continued: list[object] = []
    inspected: list[object] = []
    removed: list[object] = []
    widget.submit_local_requested.connect(submitted.append)
    widget.continue_relaxation_requested.connect(continued.append)
    widget.inspect_failed_requested.connect(inspected.append)
    widget.remove_requested.connect(removed.append)
    monkeypatch.setattr(widget, "_open_parameter_dialog", configured.append)
    install_fake_menu(monkeypatch)

    menu = open_row_menu(widget._table, row=0)

    assert_offers_no_reset(menu)
    trigger(menu, "Run local")
    trigger(menu, "Configure…")
    trigger(menu, "Continue relaxation…")
    if status != "cancelled":
        trigger(menu, "Inspect failure")
        # The payload is the runtime submission key, not the bare label, so
        # MuonRelaxationController.jobs_for_keys can resolve the right job.
        assert inspected == [["positivemuon:Ended Site"]]
    trigger(menu, "Remove")
    assert len(submitted) == 1
    assert len(configured) == 1
    assert continued == ["positivemuon:Ended Site"]
    assert removed and widget._table.rowCount() == 0


def test_muon_relaxation_widget_context_menu_targets_the_clicked_charge_state_table(
    qapp, monkeypatch
) -> None:
    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [
            {
                "id": str(uuid4()),
                "label": "Mu Site",
                "fractional_position": [0.1, 0.2, 0.3],
            }
        ],
        charge_states=(MUONIUM_CHARGE_STATE,),
    )
    widget.set_runtime_states({"muonium:Mu Site": RelaxationRunState(status="failed")})
    muonium_table = widget._tables_by_charge_state[MUONIUM_CHARGE_STATE]
    assert muonium_table.rowCount() == 1
    # The positive-muon tab stays current, so a menu that read _active_table()
    # instead of its own table would resolve the wrong (empty) table.
    assert widget._active_table() is not muonium_table

    payloads: list[object] = []
    widget.inspect_failed_requested.connect(payloads.append)
    install_fake_menu(monkeypatch)

    menu = open_row_menu(muonium_table, row=0)
    assert_offers_no_reset(menu)
    trigger(menu, "Inspect failure")

    assert payloads == [["muonium:Mu Site"]]


def test_muon_relaxation_widget_continue_action_defaults_disabled_when_unwired(
    qapp, monkeypatch
) -> None:
    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [{"id": str(uuid4()), "label": "Site 1", "fractional_position": [0.1, 0.2, 0.3]}]
    )
    widget.set_runtime_states({"positivemuon:Site 1": RelaxationRunState(status="completed")})

    install_fake_menu(monkeypatch)
    menu = open_row_menu(widget._table, row=0)

    assert menu is not None
    action = menu.action("Continue relaxation…")
    assert action is not None
    assert action.enabled is False


def test_muon_relaxation_widget_continue_action_uses_injected_predicate_with_charge_key(
    qapp, monkeypatch
) -> None:
    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [{"id": str(uuid4()), "label": "Site 1", "fractional_position": [0.1, 0.2, 0.3]}]
    )
    widget.set_runtime_states({"positivemuon:Site 1": RelaxationRunState(status="completed")})

    seen_keys: list[object] = []

    def predicate(key: object) -> bool:
        seen_keys.append(key)
        return key == "positivemuon:Site 1"

    widget.set_continuable_predicate(predicate)

    install_fake_menu(monkeypatch)
    menu = open_row_menu(widget._table, row=0)

    assert menu is not None
    action = menu.action("Continue relaxation…")
    assert action is not None
    assert action.enabled is True
    assert seen_keys == ["positivemuon:Site 1"]


def test_muon_relaxation_widget_continue_action_emits_charge_qualified_key(
    qapp, monkeypatch
) -> None:
    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [{"id": str(uuid4()), "label": "Mu Site", "fractional_position": [0.1, 0.2, 0.3]}],
        charge_states=(MUONIUM_CHARGE_STATE,),
    )
    widget.set_continuable_predicate(lambda _key: True)
    muonium_table = widget._tables_by_charge_state[MUONIUM_CHARGE_STATE]

    payloads: list[object] = []
    widget.continue_relaxation_requested.connect(payloads.append)
    install_fake_menu(monkeypatch)

    menu = open_row_menu(muonium_table, row=0)
    action = menu.action("Continue relaxation…")
    assert action is not None
    action.triggered.emit()

    assert payloads == ["muonium:Mu Site"]


def test_muon_relaxation_widget_continue_dialog_seed_includes_charge_locked_value(
    qapp,
) -> None:
    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [{"id": str(uuid4()), "label": "Site 1", "fractional_position": [0.1, 0.2, 0.3]}]
    )
    row_id = widget._row_id_at(0)
    widget._row_parameter_values[row_id] = {"geom_max_iter": 250}
    widget._row_added_advanced[row_id] = {"geom_max_iter"}

    seed = widget.continue_relaxation_dialog_seed("positivemuon:Site 1")

    assert seed is not None
    assert seed["workflow_stage"] == "muon_relaxation"
    assert seed["specs"] == widget._specs
    assert seed["parameter_values"]["geom_max_iter"] == 250
    assert seed["added_advanced"] == ("geom_max_iter",)
    assert seed["locked_values"]["task"] == "GEOMETRYOPTIMIZATION"
    assert seed["locked_values"]["charge"] == "+1 (positive muon)"
    assert seed["species_options"] == widget._parameter_species_options

    assert widget.continue_relaxation_dialog_seed("positivemuon:does-not-exist") is None


def test_muon_relaxation_delete_shortcut_declined_removes_nothing(qapp, monkeypatch) -> None:
    widget = MuonRelaxationWidget()
    _stage_muon_rows(widget, 2)
    removed: list[object] = []
    widget.remove_requested.connect(removed.append)
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: False)

    widget._table.selectRow(0)
    widget._delete_shortcut.activated.emit()

    assert removed == []
    assert widget._table.rowCount() == 2


def test_muon_relaxation_remove_button_single_row_is_confirmed(
    qapp, confirmed_destructive_actions
) -> None:
    widget = MuonRelaxationWidget()
    _stage_muon_rows(widget, 2)

    btn = widget._table.cellWidget(0, widget._REMOVE_COLUMN)
    btn.selection_snapshot_rows = (0,)
    btn.clicked.emit()

    assert widget._table.rowCount() == 1
    assert [prompt["text"] for prompt in confirmed_destructive_actions] == ["Remove 1 row?"]


def test_muon_relaxation_row_menu_cancel_emits_submission_keys(
    qapp, monkeypatch, confirmed_destructive_actions
) -> None:
    from tests.support.row_menu import install_fake_menu, open_row_menu

    widget = MuonRelaxationWidget()
    _stage_muon_rows(widget, 2)
    keys = [widget._submission_key_at_row(row, table=widget._table) for row in range(2)]
    widget.set_runtime_states({key: RelaxationRunState(status="running") for key in keys})
    cancelled: list[object] = []
    widget.cancel_requested.connect(cancelled.append)
    install_fake_menu(monkeypatch)
    widget._table.selectAll()

    menu = open_row_menu(widget._table)
    assert [action.text for action in menu.actions][:4] == [
        "Run local",
        "Run on cluster",
        "Cancel",
        "Inspect failure",
    ]
    menu.action("Cancel").triggered.emit()

    assert cancelled == [keys]
    assert [prompt["text"] for prompt in confirmed_destructive_actions] == [
        "Cancel 2 calculations?"
    ]


def test_muon_relaxation_shared_controls_follow_the_table_on_show(qapp) -> None:
    widget = MuonRelaxationWidget()
    _stage_muon_rows(widget, 2)
    select_table_rows(widget._active_table(), (0, 1))
    assert widget._selection_count_label.text() == "2 selected"
    assert widget._run_local_button.text() == "Run selected locally"

    other_index = next(
        index
        for index in range(widget._charge_tabs.count())
        if widget._charge_tabs.widget(index) is not widget._table
    )
    widget._charge_tabs.setCurrentIndex(other_index)

    assert widget._selection_count_label.text() == ""
    assert widget._run_local_button.text() == "Run all locally"
    assert not widget._remove_selected_button.isEnabled()


def _expanded_spin_polarized(widget: MuonRelaxationWidget) -> object:
    from mufinder.app.relaxation_adapter import expand_muon_relaxation_jobs
    from mufinder.domain.models import Structure

    config = widget._build_config_or_warn()
    assert config is not None
    expansion = expand_muon_relaxation_jobs(
        host_structure=Structure(
            label="Si",
            lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Si", "Si"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        ),
        config=config,
        project_cutoff_energy=600.0,
        project_kpoint_grid=(4, 4, 4),
        project_kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
    )
    (job,) = expansion.jobs
    return {keyword.name: keyword.value for keyword in job.param_file.keywords}.get(
        "spin_polarized"
    )


def _staged_muonium_row(widget: MuonRelaxationWidget) -> int:
    widget.add_staged_sites(
        [{"id": str(uuid4()), "label": "Mu Site", "fractional_position": [0.1, 0.2, 0.3]}],
        charge_states=(MUONIUM_CHARGE_STATE,),
    )
    row_id = widget._row_id_at(0, table=widget._tables_by_charge_state[MUONIUM_CHARGE_STATE])
    assert row_id is not None
    return row_id


def _save_dialog(
    monkeypatch, widget: MuonRelaxationWidget, row_id: int, *, spin_polarized: bool | None = None
) -> bool:
    """Accept the real dialog, optionally setting Spin Polarized; return what it first showed."""

    shown: list[bool] = []

    def _accept(dialog: ParameterDialog) -> QDialog.DialogCode:
        editor = dialog._rows["spin_polarized"].editor
        shown.append(editor.value())
        if spin_polarized is not None:
            editor.set_value(spin_polarized)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ParameterDialog, "exec", _accept)
    widget._open_parameter_dialog((row_id,))
    return shown[0]


def test_muonium_row_dialog_shows_spin_polarised_and_saving_it_unchanged_keeps_it(
    qapp, monkeypatch
) -> None:
    widget = MuonRelaxationWidget()
    row_id = _staged_muonium_row(widget)
    assert _expanded_spin_polarized(widget) is True

    assert _save_dialog(monkeypatch, widget, row_id) is True
    assert _expanded_spin_polarized(widget) is True


def test_muonium_row_spin_polarisation_can_be_turned_off_in_the_dialog(qapp, monkeypatch) -> None:
    widget = MuonRelaxationWidget()
    row_id = _staged_muonium_row(widget)

    _save_dialog(monkeypatch, widget, row_id, spin_polarized=False)

    assert widget._row_parameter_values[row_id]["spin_polarized"] is False
    assert _expanded_spin_polarized(widget) is False
    # ...and the dialog reopens showing the user's choice.
    assert _save_dialog(monkeypatch, widget, row_id) is False


def test_muonium_row_keeps_an_explicit_spin_polarized_through_normalisation(qapp) -> None:
    # A row saved before the dialog showed muonium as spin-polarised may hold an
    # explicit True; stripping it would change the row signature and drop a
    # completed run back to "ready".
    widget = MuonRelaxationWidget()
    row_id = _staged_muonium_row(widget)
    widget._row_parameter_values[row_id] = {"spin_polarized": True}

    widget._normalize_all_row_parameter_values()

    assert widget._row_parameter_values[row_id] == {"spin_polarized": True}


def test_muonium_reset_restores_true_while_positive_muon_reset_restores_unspecified(
    qapp, monkeypatch
) -> None:
    widget = MuonRelaxationWidget()
    muonium_row = _staged_muonium_row(widget)
    widget._row_parameter_values[muonium_row] = {"spin_polarized": False}

    def _reset_spin(dialog: ParameterDialog) -> QDialog.DialogCode:
        dialog._reset_parameter("spin_polarized")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ParameterDialog, "exec", _reset_spin)
    widget._open_parameter_dialog((muonium_row,))
    assert widget._effective_params_for_row(muonium_row)["spin_polarized"] is True
    assert _expanded_spin_polarized(widget) is True

    # Positive muon opens Unspecified, stays unconfigured when untouched, and resets to Unspecified.
    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [{"id": str(uuid4()), "label": "Mu Site", "fractional_position": [0.1, 0.2, 0.3]}],
        charge_states=(POSITIVE_MUON_CHARGE_STATE,),
    )
    positive_row = widget._row_id_at(
        0, table=widget._tables_by_charge_state[POSITIVE_MUON_CHARGE_STATE]
    )
    assert positive_row is not None
    assert _save_dialog(monkeypatch, widget, positive_row) is None
    assert "spin_polarized" not in widget._row_parameter_values.get(positive_row, {})
    assert _expanded_spin_polarized(widget) is None

    _save_dialog(monkeypatch, widget, positive_row, spin_polarized=False)
    assert widget._row_parameter_values[positive_row]["spin_polarized"] is False
    assert _expanded_spin_polarized(widget) is False

    monkeypatch.setattr(ParameterDialog, "exec", _reset_spin)
    widget._open_parameter_dialog((positive_row,))
    assert "spin_polarized" not in widget._row_parameter_values.get(positive_row, {})
    assert _expanded_spin_polarized(widget) is None


def test_muonium_row_explicit_unspecified_persists_omits_spin_and_resets_to_true(
    qapp, monkeypatch
) -> None:
    widget = MuonRelaxationWidget()
    row_id = _staged_muonium_row(widget)
    # Unconfigured muonium row stays key-free through project-default normalisation.
    widget._normalize_all_row_parameter_values()
    assert widget._row_parameter_values.get(row_id, {}) == {}
    assert _expanded_spin_polarized(widget) is True

    def _choose_unspecified(dialog: ParameterDialog) -> QDialog.DialogCode:
        editor = dialog._rows["spin_polarized"].editor
        assert editor.value() is True
        editor._combo.setCurrentIndex(0)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ParameterDialog, "exec", _choose_unspecified)
    widget._open_parameter_dialog((row_id,))

    assert widget._row_parameter_values[row_id]["spin_polarized"] is None
    widget._normalize_all_row_parameter_values()
    assert widget._row_parameter_values[row_id]["spin_polarized"] is None
    assert _expanded_spin_polarized(widget) is None
    # Reopening keeps Unspecified rather than reverting to True.
    assert _save_dialog(monkeypatch, widget, row_id) is None
    assert _expanded_spin_polarized(widget) is None

    def _reset_spin(dialog: ParameterDialog) -> QDialog.DialogCode:
        dialog._reset_parameter("spin_polarized")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ParameterDialog, "exec", _reset_spin)
    widget._open_parameter_dialog((row_id,))
    assert _expanded_spin_polarized(widget) is True


def test_mixed_positive_and_muonium_batch_set_to_unspecified_omits_spin_on_both(
    qapp, monkeypatch
) -> None:
    from mufinder.app.relaxation_adapter import expand_muon_relaxation_jobs
    from mufinder.domain.models import Structure

    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [{"id": str(uuid4()), "label": "Site A", "fractional_position": [0.1, 0.2, 0.3]}],
        charge_states=(POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE),
    )
    positive_row = widget._row_id_at(
        0, table=widget._tables_by_charge_state[POSITIVE_MUON_CHARGE_STATE]
    )
    muonium_row = widget._row_id_at(0, table=widget._tables_by_charge_state[MUONIUM_CHARGE_STATE])
    assert positive_row is not None and muonium_row is not None

    seen_mixed: list[bool] = []

    def _choose_unspecified(dialog: ParameterDialog) -> QDialog.DialogCode:
        seen_mixed.append("spin_polarized" in dialog.untouched_mixed_names())
        editor = dialog._rows["spin_polarized"].editor
        editor._combo.setCurrentIndex(0)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ParameterDialog, "exec", _choose_unspecified)
    widget._open_parameter_dialog((positive_row, muonium_row))

    assert seen_mixed == [True]
    assert "spin_polarized" not in widget._row_parameter_values.get(positive_row, {})
    assert widget._row_parameter_values[muonium_row]["spin_polarized"] is None

    config = widget._build_config_or_warn()
    assert config is not None
    expansion = expand_muon_relaxation_jobs(
        host_structure=Structure(
            label="Si",
            lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Si", "Si"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        ),
        config=config,
        project_cutoff_energy=600.0,
        project_kpoint_grid=(4, 4, 4),
        project_kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
    )
    assert len(expansion.jobs) == 2
    for job in expansion.jobs:
        assert all(keyword.name != "spin_polarized" for keyword in job.param_file.keywords)


def test_mixed_positive_and_muonium_batch_reset_restores_each_rows_own_spin_default(
    qapp, monkeypatch
) -> None:
    from mufinder.app.relaxation_adapter import expand_muon_relaxation_jobs
    from mufinder.domain.models import Structure

    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [{"id": str(uuid4()), "label": "Site A", "fractional_position": [0.1, 0.2, 0.3]}],
        charge_states=(POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE),
    )
    positive_row = widget._row_id_at(
        0, table=widget._tables_by_charge_state[POSITIVE_MUON_CHARGE_STATE]
    )
    muonium_row = widget._row_id_at(0, table=widget._tables_by_charge_state[MUONIUM_CHARGE_STATE])
    assert positive_row is not None and muonium_row is not None
    # Override both rows away from their defaults.
    widget._row_parameter_values[positive_row] = {"spin_polarized": False}
    widget._row_parameter_values[muonium_row] = {"spin_polarized": False}

    def _reset_spin(dialog: ParameterDialog) -> QDialog.DialogCode:
        dialog._reset_parameter("spin_polarized")
        assert dialog.reset_names() == frozenset({"spin_polarized"})
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ParameterDialog, "exec", _reset_spin)
    widget._open_parameter_dialog((positive_row, muonium_row))

    # Each row is back on its own default and stores nothing of its own.
    assert "spin_polarized" not in widget._row_parameter_values.get(positive_row, {})
    assert "spin_polarized" not in widget._row_parameter_values.get(muonium_row, {})
    assert "spin_polarized" not in widget._effective_params_for_row(positive_row)
    assert widget._effective_params_for_row(muonium_row)["spin_polarized"] is True

    config = widget._build_config_or_warn()
    assert config is not None
    expansion = expand_muon_relaxation_jobs(
        host_structure=Structure(
            label="Si",
            lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Si", "Si"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        ),
        config=config,
        project_cutoff_energy=600.0,
        project_kpoint_grid=(4, 4, 4),
        project_kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
    )
    spin_by_charge = {
        str(job.provenance["charge_state"]): {
            keyword.name: keyword.value for keyword in job.param_file.keywords
        }.get("spin_polarized")
        for job in expansion.jobs
    }
    assert spin_by_charge == {
        POSITIVE_MUON_CHARGE_STATE: None,
        MUONIUM_CHARGE_STATE: True,
    }

    # Reset returns each row to its own default, shown mixed; then choosing Unspecified
    # clears the pending per-row reset and applies Unspecified to both rows.
    def _reset_then_reselect_unspecified(dialog: ParameterDialog) -> QDialog.DialogCode:
        dialog._reset_parameter("spin_polarized")
        assert dialog.reset_names() == frozenset({"spin_polarized"})
        editor = dialog._rows["spin_polarized"].editor
        assert editor._combo.currentIndex() == -1
        editor._combo.setCurrentIndex(0)
        editor._combo.activated.emit(0)
        assert dialog.reset_names() == frozenset()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ParameterDialog, "exec", _reset_then_reselect_unspecified)
    widget._open_parameter_dialog((positive_row, muonium_row))
    assert "spin_polarized" not in widget._row_parameter_values.get(positive_row, {})
    assert widget._row_parameter_values[muonium_row]["spin_polarized"] is None


def test_muon_relaxation_export_action_asks_with_the_charge_qualified_key(
    qapp, monkeypatch
) -> None:
    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [{"id": str(uuid4()), "label": "Mu Site", "fractional_position": [0.1, 0.2, 0.3]}],
        charge_states=(MUONIUM_CHARGE_STATE,),
    )
    seen_keys: list[object] = []
    widget.set_relaxed_structure_export_provider(
        lambda key: seen_keys.append(key) or RelaxedStructureExport(None, NO_STRUCTURE_REASON)
    )
    muonium_table = widget._tables_by_charge_state[MUONIUM_CHARGE_STATE]

    install_fake_menu(monkeypatch)
    action = open_row_menu(muonium_table, row=0).action(EXPORT_RELAXED_STRUCTURE_ACTION_TEXT)

    assert action.enabled is False
    assert action.tooltip == NO_STRUCTURE_REASON
    assert seen_keys and all(str(key).endswith(":Mu Site") for key in seen_keys)
    assert not str(seen_keys[0]).startswith("positivemuon")


def test_select_rows_for_keys_selects_across_charge_state_tabs(qapp) -> None:
    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [{"id": str(uuid4()), "label": "Shared Site", "fractional_position": [0.1, 0.2, 0.3]}],
        charge_states=("positive_muon", "muonium"),
    )
    positive = widget._tables_by_charge_state["positive_muon"]
    muonium = widget._tables_by_charge_state["muonium"]
    keys = [
        widget._submission_key_at_row(0, table=positive),
        widget._submission_key_at_row(0, table=muonium),
    ]

    assert widget.select_rows_for_keys(keys) is True

    assert [index.row() for index in positive.selectionModel().selectedRows()] == [0]
    assert [index.row() for index in muonium.selectionModel().selectedRows()] == [0]
    assert widget._active_table() is positive


def test_select_rows_for_keys_clears_an_earlier_selection_on_the_other_tab(qapp) -> None:
    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [{"id": str(uuid4()), "label": "Shared Site", "fractional_position": [0.1, 0.2, 0.3]}],
        charge_states=("positive_muon", "muonium"),
    )
    positive = widget._tables_by_charge_state["positive_muon"]
    muonium = widget._tables_by_charge_state["muonium"]
    positive_key = widget._submission_key_at_row(0, table=positive)
    positive.selectRow(0)

    # A key that matches nothing leaves the selection alone.
    assert widget.select_rows_for_keys(["no such row"]) is False
    assert [index.row() for index in positive.selectionModel().selectedRows()] == [0]

    assert widget.select_rows_for_keys([widget._submission_key_at_row(0, table=muonium)]) is True

    assert positive.selectionModel().selectedRows() == []
    assert [index.row() for index in muonium.selectionModel().selectedRows()] == [0]
    assert widget._active_table() is muonium
    assert positive_key != widget._submission_key_at_row(0, table=muonium)


def test_the_page_does_not_name_the_active_host(qapp) -> None:
    """The navigator's Host Structure row names the active host instead."""

    widget = MuonRelaxationWidget()

    assert not [label for label in widget.findChildren(QLabel) if label.text().startswith("Using")]


def test_a_label_another_row_of_the_tab_has_is_refused_when_typed(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = MuonRelaxationWidget()
    widget.set_form_state(
        {
            "rows": [
                {
                    "site_id": str(uuid4()),
                    "label": label,
                    "fractional_position": [0.1 * number, 0.2, 0.3],
                    "charge_state": charge_state,
                }
                for number, (label, charge_state) in enumerate(
                    [
                        ("Site A", "positive_muon"),
                        ("Site B", "positive_muon"),
                        ("Site B", MUONIUM_CHARGE_STATE),
                    ]
                )
            ]
        }
    )
    warnings = record_warnings(monkeypatch)
    positive = widget._table_for_charge_state("positive_muon")
    muonium = widget._table_for_charge_state(MUONIUM_CHARGE_STATE)

    positive.item(1, widget._LABEL_COLUMN).setText("Site A")
    # The other charge state's tab is a table of its own: the label is free there.
    muonium.item(0, widget._LABEL_COLUMN).setText("Site A")

    assert [title for title, _text in warnings] == ["Duplicate label"]
    assert [widget._label_at_row(row, table=positive) for row in range(2)] == [
        "Site A",
        "Site B",
    ]
    assert widget._label_at_row(0, table=muonium) == "Site A"


def test_a_label_an_existing_job_holds_is_held_in_its_charge_state_only(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A positive-muon job still holds 'Site C'; no row shows it.
    widget = MuonRelaxationWidget()
    widget.set_row_remover(StubRowRemover(bound={"positivemuon:Site C"}))
    widget.add_staged_sites(
        [{"id": str(uuid4()), "label": "Site A", "fractional_position": [0.1, 0.2, 0.3]}],
        charge_states=("positive_muon", MUONIUM_CHARGE_STATE),
    )
    warnings = record_warnings(monkeypatch)
    positive = widget._table_for_charge_state("positive_muon")
    muonium = widget._table_for_charge_state(MUONIUM_CHARGE_STATE)

    positive.item(0, widget._LABEL_COLUMN).setText("Site C")
    muonium.item(0, widget._LABEL_COLUMN).setText("Site C")
    widget.add_staged_sites(
        [{"id": str(uuid4()), "label": "Site C", "fractional_position": [0.4, 0.5, 0.6]}],
        charge_states=("positive_muon", MUONIUM_CHARGE_STATE),
    )

    assert warnings == [
        (
            "Duplicate label",
            "An existing job already has the job label 'Site C'. The row keeps its label 'Site A'.",
        )
    ]
    assert [widget._label_at_row(row, table=positive) for row in range(2)] == [
        "Site A",
        "Site C 2",
    ]
    # The muonium tab's keys are its own: the label is free there.
    assert [widget._label_at_row(row, table=muonium) for row in range(2)] == [
        "Site C",
        "Site C 2",
    ]


def test_a_saved_repeat_of_an_imported_row_is_not_removed_with_it(
    qapp, monkeypatch: pytest.MonkeyPatch, confirmed_destructive_actions
) -> None:
    # The imported row never goes through Remove, so its repeat would go alone.
    widget = MuonRelaxationWidget()
    widget.set_form_state(
        {
            "rows": [
                {
                    "site_id": str(uuid4()),
                    "label": "Site 1",
                    "fractional_position": [0.1 * number, 0.2, 0.3],
                    "charge_state": "positive_muon",
                    "imported": imported,
                }
                for number, imported in enumerate([True, False])
            ]
        }
    )
    asked: list[list[str]] = []
    widget.set_row_remover(StubRowRemover(lambda keys: asked.append(list(keys))))
    warnings = record_warnings(monkeypatch)
    open_and_take_focus(widget)
    widget._table.selectAll()
    widget._table.setFocus()

    QTest.keyClick(widget._table, Qt.Key.Key_Delete)

    assert [title for title, _text in warnings] == ["Duplicate label"]
    assert warnings[0][1] == (
        "Another row also has the job label 'Site 1'. Rename one of them, or remove them together."
    )
    assert asked == []
    assert confirmed_destructive_actions == []
    assert widget._table.rowCount() == 2


def test_a_refused_label_does_not_pull_the_focus_to_a_tab_left_behind(qapp) -> None:
    # The edit is committed as the other charge state's tab comes on show.
    widget = MuonRelaxationWidget()
    widget.set_form_state(
        {
            "rows": [
                {
                    "site_id": str(uuid4()),
                    "label": label,
                    "fractional_position": [0.1 * number, 0.2, 0.3],
                    "charge_state": charge_state,
                }
                for number, (label, charge_state) in enumerate(
                    [
                        ("Site A", "positive_muon"),
                        ("Site B", "positive_muon"),
                        ("Site C", MUONIUM_CHARGE_STATE),
                    ]
                )
            ]
        }
    )
    open_and_take_focus(widget)
    positive = widget._table_for_charge_state("positive_muon")
    item = positive.item(1, widget._LABEL_COLUMN)
    positive.setCurrentItem(item)
    positive.editItem(item)
    editor = QApplication.focusWidget()
    assert editor is not None and editor is not positive
    QTest.keyClick(editor, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    QTest.keyClicks(editor, "Site A")
    seen = answer_next_message_box(key=Qt.Key.Key_Return)

    widget._charge_tabs.setCurrentIndex(1)
    assert pump_until(lambda: "text" in seen and QApplication.activeModalWidget() is None)
    pump_until(lambda: False, timeout=0.2)

    assert positive.item(1, widget._LABEL_COLUMN).text() == "Site B"
    assert not positive.isVisible()
    assert QApplication.focusWidget() is not positive


def test_muon_relaxation_parameter_dialog_names_the_rows_it_opens_for(qapp, monkeypatch) -> None:
    widget = MuonRelaxationWidget()
    _stage_muon_rows(widget, 3)
    widget.show()
    names = [f"'{widget._active_table().item(row, 0).text()}' (positive muon)" for row in range(3)]

    check_dialog_names_rows(
        monkeypatch,
        widget._active_table(),
        configure_column=widget._CONFIGURE_COLUMN,
        batch_button=widget._batch_configure_button,
        one=f"Included rows: {names[0]}",
        several=f"Included rows: {', '.join(names)}",
    )
    widget.close()


def test_the_parameter_dialog_names_a_blank_muon_row_by_its_place_and_charge(
    qapp, monkeypatch
) -> None:
    widget = MuonRelaxationWidget()
    _stage_muon_rows(widget, 3)
    table = widget._active_table()
    table.item(1, widget._LABEL_COLUMN).setText("")
    widget.show()
    names = [f"'{table.item(row, 0).text()}' (positive muon)" for row in (0, 2)]

    check_dialog_names_rows(
        monkeypatch,
        table,
        configure_column=widget._CONFIGURE_COLUMN,
        batch_button=widget._batch_configure_button,
        one="Included rows: row 2 (positive muon)",
        several=f"Included rows: {names[0]}, row 2 (positive muon), {names[1]}",
        rows=(1, 0, 2),
    )
    widget.close()


@pytest.mark.parametrize(
    ("charge_state", "charge_label"),
    [
        (POSITIVE_MUON_CHARGE_STATE, "positive muon"),
        (MUONIUM_CHARGE_STATE, "muonium"),
    ],
)
def test_muon_blank_row_controls_name_place_and_charge_and_refresh_on_removal(
    qapp, charge_state: str, charge_label: str
) -> None:
    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [
            {"id": str(uuid4()), "label": f"Site {n}", "fractional_position": [0.1 * n, 0.2, 0.3]}
            for n in (1, 2, 3)
        ],
        charge_states=(POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE),
    )
    table = widget._tables_by_charge_state[charge_state]
    table.item(1, widget._LABEL_COLUMN).setText("")

    assert table.cellWidget(1, widget._SUPERCELL_COLUMN).accessibleName() == (
        f"Supercell for row 2 ({charge_label})"
    )
    assert table.cellWidget(1, widget._CONFIGURE_COLUMN).accessibleName() == (
        f"Configure row 2 ({charge_label})"
    )
    assert table.cellWidget(1, widget._REMOVE_COLUMN).accessibleName() == (
        f"Remove row 2 ({charge_label})"
    )

    first_key = widget._submission_key_at_row(0, table=table)
    widget.remove_rows_for_keys([first_key])

    assert table.cellWidget(0, widget._SUPERCELL_COLUMN).accessibleName() == (
        f"Supercell for row 1 ({charge_label})"
    )
    assert table.cellWidget(0, widget._CONFIGURE_COLUMN).accessibleName() == (
        f"Configure row 1 ({charge_label})"
    )
    assert table.cellWidget(0, widget._REMOVE_COLUMN).accessibleName() == (
        f"Remove row 1 ({charge_label})"
    )


def test_the_scope_question_names_the_cancel_only_for_the_choice_that_makes_it(
    qapp, confirmed_destructive_actions
) -> None:
    # Two sites selected, the first queued; the second row's x asks which to remove.
    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [
            {"id": str(uuid4()), "label": label, "fractional_position": [x, 0.2, 0.3]}
            for x, label in ((0.1, "Queued Site"), (0.4, "Staged Site"))
        ]
    )
    queued = "positivemuon:Queued Site"
    widget.set_runtime_states({queued: RelaxationRunState(status="queued")})
    removed: list[list[str]] = []
    widget.set_row_remover(
        StubRowRemover(
            lambda keys: removed.append(list(keys)), cancelling=lambda keys: int(queued in keys)
        )
    )
    open_and_take_focus(widget)
    select_table_rows(widget._table, (0, 1))
    seen = answer_next_message_box(click="This row only")

    QTest.mouseClick(widget._table.cellWidget(1, widget._REMOVE_COLUMN), Qt.MouseButton.LeftButton)
    pump_until(lambda: "informative" in seen)

    assert seen["informative"] == (
        "With 'All 2 selected rows', 1 job is queued or running and will be cancelled."
    )
    # The row alone goes, with no further question; the queued row stays.
    assert confirmed_destructive_actions == []
    assert removed == [["positivemuon:Staged Site"]]


def test_the_scope_question_counts_no_cancel_for_an_imported_row_the_removal_leaves(
    qapp,
) -> None:
    widget = MuonRelaxationWidget()
    widget.set_form_state(
        {
            "rows": [
                {
                    "site_id": str(uuid4()),
                    "label": label,
                    "fractional_position": [x, 0.2, 0.3],
                    "charge_state": "positive_muon",
                    "imported": imported,
                }
                for x, label, imported in (
                    (0.1, "Imported Site", True),
                    (0.4, "Staged Site", False),
                )
            ]
        }
    )
    imported_key = "positivemuon:Imported Site"
    removed: list[list[str]] = []
    widget.set_row_remover(
        StubRowRemover(
            lambda keys: removed.append(list(keys)),
            cancelling=lambda keys: int(imported_key in keys),
        )
    )
    open_and_take_focus(widget)
    select_table_rows(widget._table, (0, 1))
    seen = answer_next_message_box()

    QTest.mouseClick(widget._table.cellWidget(1, widget._REMOVE_COLUMN), Qt.MouseButton.LeftButton)
    pump_until(lambda: "informative" in seen)

    # An imported row is removed another way, so no choice cancels its job.
    assert seen["text"] == "Remove all 2 selected rows?"
    assert seen["informative"] == ""
    assert removed == []


def test_a_label_that_normalises_to_another_rows_seed_name_is_refused(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = MuonRelaxationWidget()
    widget.set_form_state(
        {
            "rows": [
                {
                    "site_id": str(uuid4()),
                    "label": label,
                    "fractional_position": [0.1 * number, 0.2, 0.3],
                    "charge_state": charge_state,
                }
                for number, (label, charge_state) in enumerate(
                    [
                        ("Site_2", "positive_muon"),
                        ("Site 1", "positive_muon"),
                        ("Site 1", MUONIUM_CHARGE_STATE),
                    ]
                )
            ]
        }
    )
    warnings = record_warnings(monkeypatch)
    positive = widget._table_for_charge_state("positive_muon")
    muonium = widget._table_for_charge_state(MUONIUM_CHARGE_STATE)

    # Punctuation and whitespace variants on the same tab collide with 'Site_2'.
    positive.item(1, widget._LABEL_COLUMN).setText("Site 2")
    positive.item(1, widget._LABEL_COLUMN).setText("Site/2")
    # Distinct normalised seed names remain allowed on the same tab.
    positive.item(1, widget._LABEL_COLUMN).setText("Site-2")
    assert widget._label_at_row(1, table=positive) == "Site-2"
    positive.item(1, widget._LABEL_COLUMN).setText("site_2")
    assert widget._label_at_row(1, table=positive) == "site_2"
    # The other charge-state tab has its own seed prefix and directory.
    muonium.item(0, widget._LABEL_COLUMN).setText("Site 2")

    assert warnings == [
        (
            "Duplicate label",
            "The label 'Site 2' uses the same CASTEP seed name as another row ('Site_2'). "
            "The row keeps its label 'Site 1'.",
        ),
        (
            "Duplicate label",
            "The label 'Site/2' uses the same CASTEP seed name as another row ('Site_2'). "
            "The row keeps its label 'Site 1'.",
        ),
    ]
    assert [widget._label_at_row(row, table=positive) for row in range(2)] == [
        "Site_2",
        "site_2",
    ]
    assert widget._label_at_row(0, table=muonium) == "Site 2"


def test_staging_sites_avoids_normalised_seed_name_collisions_on_the_same_tab(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = MuonRelaxationWidget()
    widget.set_row_remover(StubRowRemover(bound={"positivemuon:Site_3"}))
    widget.add_staged_sites(
        [{"id": str(uuid4()), "label": "Site_2", "fractional_position": [0.1, 0.2, 0.3]}],
        charge_states=("positive_muon",),
    )

    widget.add_staged_sites(
        [
            {"id": str(uuid4()), "label": "Site 2", "fractional_position": [0.2, 0.2, 0.3]},
            {"id": str(uuid4()), "label": "Site 3", "fractional_position": [0.3, 0.2, 0.3]},
        ],
        charge_states=("positive_muon", MUONIUM_CHARGE_STATE),
    )

    positive = widget._table_for_charge_state("positive_muon")
    muonium = widget._table_for_charge_state(MUONIUM_CHARGE_STATE)
    assert [widget._label_at_row(row, table=positive) for row in range(positive.rowCount())] == [
        "Site_2",
        "Site 2 2",
        "Site 3 2",
    ]
    # Muonium has its own seed space, so neither 'Site 2' nor 'Site 3' collides there.
    assert [widget._label_at_row(row, table=muonium) for row in range(muonium.rowCount())] == [
        "Site 2",
        "Site 3",
    ]


def test_a_punctuation_variant_of_a_bound_label_is_refused_in_its_charge_state_only(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = MuonRelaxationWidget()
    widget.set_row_remover(StubRowRemover(bound={"positivemuon:Site_2"}))
    widget.add_staged_sites(
        [{"id": str(uuid4()), "label": "Site 1", "fractional_position": [0.1, 0.2, 0.3]}],
        charge_states=("positive_muon", MUONIUM_CHARGE_STATE),
    )
    warnings = record_warnings(monkeypatch)
    positive = widget._table_for_charge_state("positive_muon")
    muonium = widget._table_for_charge_state(MUONIUM_CHARGE_STATE)

    positive.item(0, widget._LABEL_COLUMN).setText("Site 2")
    muonium.item(0, widget._LABEL_COLUMN).setText("Site 2")

    assert warnings == [
        (
            "Duplicate label",
            "The label 'Site 2' uses the same CASTEP seed name as an existing job ('Site_2'). "
            "The row keeps its label 'Site 1'.",
        )
    ]
    assert widget._label_at_row(0, table=positive) == "Site 1"
    assert widget._label_at_row(0, table=muonium) == "Site 2"


def test_build_config_refuses_saved_rows_with_colliding_seed_names_on_the_same_tab(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = MuonRelaxationWidget()
    widget.set_form_state(
        {
            "rows": [
                {
                    "site_id": str(uuid4()),
                    "label": "Site_2",
                    "fractional_position": [0.1, 0.2, 0.3],
                    "charge_state": "positive_muon",
                },
                {
                    "site_id": str(uuid4()),
                    "label": "Site 2",
                    "fractional_position": [0.4, 0.5, 0.6],
                    "charge_state": "positive_muon",
                },
            ]
        }
    )
    warnings = record_warnings(monkeypatch)

    assert widget._build_config_or_warn() is None
    assert warnings == [
        (
            "Duplicate label",
            "The job label 'Site 2' (positive muon) uses the same CASTEP seed name as "
            "'Site_2' (positive muon).",
        )
    ]


def test_build_config_allows_read_only_imported_rows_with_colliding_normalised_seeds(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = MuonRelaxationWidget()
    widget.set_form_state(
        {
            "rows": [
                {
                    "site_id": str(uuid4()),
                    "label": "Imported mu (2)",
                    "fractional_position": [0.1, 0.2, 0.3],
                    "charge_state": "positive_muon",
                    "imported": True,
                },
                {
                    "site_id": str(uuid4()),
                    "label": "Imported mu_2",
                    "fractional_position": [0.2, 0.2, 0.3],
                    "charge_state": "positive_muon",
                    "imported": True,
                },
                {
                    "site_id": str(uuid4()),
                    "label": "Site 1",
                    "fractional_position": [0.4, 0.5, 0.6],
                    "charge_state": "positive_muon",
                },
            ]
        }
    )
    warnings = record_warnings(monkeypatch)

    config = widget._build_config_or_warn()

    assert config is not None
    assert warnings == []
    assert [row.label for row in config.rows] == ["Imported mu (2)", "Imported mu_2", "Site 1"]


def test_locked_muon_row_keeps_stored_parameters_and_inspects_recorded_values(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.castep_io.types import ValueWithUnit
    from tests.support.job_tables import answer_parameter_dialogs
    from tests.support.qt import click_button

    widget = MuonRelaxationWidget()
    widget.set_host_lattice([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]])
    widget.set_project_defaults(
        cutoff_energy=400.0,
        kpoint_grid=(2, 2, 2),
        kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        xc_functional="PBE",
    )
    widget.set_form_state(
        {
            "rows": [
                {
                    "site_id": str(uuid4()),
                    "label": "Site 1",
                    "fractional_position": [0.1, 0.2, 0.3],
                    "charge_state": "positive_muon",
                    "parameter_values": {
                        "cut_off_energy": ValueWithUnit(500.0, "eV"),
                        "kpoint_mp_grid": (3, 3, 3),
                    },
                }
            ]
        }
    )
    row_id = widget._row_id_at(0)
    assert row_id is not None

    widget.set_runtime_states(
        {
            "positivemuon:Site 1": RelaxationRunState(
                status="completed",
                ran_supercell_matrix=None,
                ran_parameters={
                    "cut_off_energy": ValueWithUnit(500.0, "eV"),
                    "xc_functional": "PBE",
                    "geom_max_iter": 200,
                },
                ran_added_advanced=(),
            )
        }
    )

    # Adopting matching cutoff and different k-point defaults must not mutate the locked row.
    widget.set_project_defaults(
        cutoff_energy=500.0,
        kpoint_grid=(3, 3, 3),
        kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        xc_functional="PBESOL",
    )
    assert widget._row_parameter_values[row_id]["cut_off_energy"] == ValueWithUnit(500.0, "eV")
    assert widget._row_parameter_values[row_id]["kpoint_mp_grid"] == (3, 3, 3)

    seen: list[tuple[dict[str, object], bool, bool]] = []

    def _inspect(dialog) -> None:
        grid_row = dialog._rows["kpoint_mp_grid"]
        spacing_row = dialog._rows["kpoint_mp_spacing"]
        seen.append(
            (
                dialog.collect_values(),
                bool(grid_row.radio and grid_row.radio.isChecked()),
                bool(spacing_row.radio and spacing_row.radio.isChecked()),
            )
        )

    answer_parameter_dialogs(monkeypatch, on_open=_inspect, accept=False)
    click_button(widget._table.cellWidget(0, widget._CONFIGURE_COLUMN))

    assert len(seen) == 1
    values, grid_checked, spacing_checked = seen[0]
    assert values["cut_off_energy"] == ValueWithUnit(500.0, "eV")
    assert values["xc_functional"] == "PBE"
    assert values["geom_max_iter"] == 200
    assert grid_checked is False
    assert spacing_checked is False
    widget.close()


def test_muon_relaxation_status_colors_follow_theme_on_inactive_charge_tabs(
    restore_app_theme,
) -> None:
    qapp = restore_app_theme
    apply_theme(qapp, THEME_DARK)
    qapp.processEvents()
    widget = MuonRelaxationWidget()
    try:
        widget.add_staged_sites(
            [
                {"id": str(uuid4()), "label": "Site 1", "fractional_position": [0.1, 0.2, 0.3]},
                {"id": str(uuid4()), "label": "Site 2", "fractional_position": [0.4, 0.5, 0.6]},
            ],
            charge_states=(POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE),
        )
        pos_table = widget._tables_by_charge_state[POSITIVE_MUON_CHARGE_STATE]
        mu_table = widget._tables_by_charge_state[MUONIUM_CHARGE_STATE]
        widget.set_runtime_states(
            {
                widget._submission_key_at_row(0, table=pos_table): RelaxationRunState(
                    status="completed"
                ),
                widget._submission_key_at_row(1, table=pos_table): RelaxationRunState(
                    status="failed"
                ),
                widget._submission_key_at_row(0, table=mu_table): RelaxationRunState(
                    status="running"
                ),
                widget._submission_key_at_row(1, table=mu_table): RelaxationRunState(
                    status="queued"
                ),
            }
        )
        widget._charge_tabs.setCurrentIndex(0)
        qapp.processEvents()

        for mode in (THEME_LIGHT, THEME_DARK):
            apply_theme(qapp, mode)
            qapp.processEvents()
            assert widget._charge_tabs.currentIndex() == 0
            for charge_state, table in widget._tables_by_charge_state.items():
                for row in range(table.rowCount()):
                    item = table.item(row, widget._STATUS_COLUMN)
                    assert item is not None
                    assert (
                        item.foreground().color().name() == status_brush(item.text()).color().name()
                    ), (charge_state, mode, row, item.text())
    finally:
        widget.close()


def test_muon_relaxation_empty_state_text_and_muonium_only_visibility(qapp) -> None:
    widget = MuonRelaxationWidget()
    widget.show()
    qapp.processEvents()
    try:
        assert widget._empty_rows_label is not None
        assert widget._empty_rows_label.text() == (
            "No muon relaxations are staged yet. Generate starting positions under "
            "Muon Sites > Generation and choose Create relaxation jobs…."
        )
        assert widget._empty_rows_label.isVisible() is True
        assert widget._charge_tabs.isVisible() is False

        # Staging a row on the Muonium tab alone hides the empty state and reveals the tabs.
        widget.add_staged_sites(
            [{"id": str(uuid4()), "label": "Mu Site 1", "fractional_position": [0.1, 0.2, 0.3]}],
            charge_states=(MUONIUM_CHARGE_STATE,),
        )
        qapp.processEvents()
        assert widget._empty_rows_label.isVisible() is False
        assert widget._charge_tabs.isVisible() is True

        # Removing that last row brings the empty-state hint back.
        widget.remove_rows_for_keys(["muonium:Mu Site 1"])
        qapp.processEvents()
        assert widget._empty_rows_label.isVisible() is True
        assert widget._charge_tabs.isVisible() is False
    finally:
        widget.close()


def test_muon_relaxation_analysis_workspace_button_requires_completed_selection(qapp) -> None:
    widget = MuonRelaxationWidget()
    try:
        assert not widget._create_analysis_button.isEnabled()
        assert "completed" in widget._create_analysis_button.toolTip().lower()

        widget.add_staged_sites(
            [
                {"id": str(uuid4()), "label": "Site 1", "fractional_position": [0.1, 0.2, 0.3]},
                {"id": str(uuid4()), "label": "Site 2", "fractional_position": [0.4, 0.5, 0.6]},
            ],
            charge_states=(POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE),
        )
        widget.set_runtime_states(
            {
                "positivemuon:Site 1": RelaxationRunState(status="running"),
                "positivemuon:Site 2": RelaxationRunState(status="completed"),
                "muonium:Site 1": RelaxationRunState(status="ready"),
                "muonium:Site 2": RelaxationRunState(status="failed"),
            }
        )
        pos_table = widget._tables_by_charge_state[POSITIVE_MUON_CHARGE_STATE]
        mu_table = widget._tables_by_charge_state[MUONIUM_CHARGE_STATE]

        # Selecting only a running row keeps the button disabled.
        pos_table.selectRow(0)
        qapp.processEvents()
        assert not widget._create_analysis_button.isEnabled()
        assert "completed" in widget._create_analysis_button.toolTip().lower()

        # Selecting a completed row enables the button.
        pos_table.selectRow(1)
        qapp.processEvents()
        assert widget._create_analysis_button.isEnabled()

        # Switching to the Muonium tab where no completed row is selected disables it again.
        mu_table.selectRow(0)
        widget._charge_tabs.setCurrentIndex(1)
        qapp.processEvents()
        assert not widget._create_analysis_button.isEnabled()

        # Runtime state refresh transitioning the selected Muonium row to completed enables it.
        widget.set_runtime_states(
            {
                "positivemuon:Site 1": RelaxationRunState(status="running"),
                "positivemuon:Site 2": RelaxationRunState(status="completed"),
                "muonium:Site 1": RelaxationRunState(status="completed"),
                "muonium:Site 2": RelaxationRunState(status="failed"),
            }
        )
        assert widget._create_analysis_button.isEnabled()
    finally:
        widget.close()


def test_muon_relaxation_inherits_last_supercell_per_host_and_validates_persisted_state(
    qapp,
) -> None:
    host_a = uuid4()
    host_b = uuid4()
    supercell_2x2x2 = ((2, 0, 0), (0, 2, 0), (0, 0, 2))
    supercell_2x2x1 = ((2, 0, 0), (0, 2, 0), (0, 0, 1))

    widget = MuonRelaxationWidget()
    widget.set_supercell_options(
        [
            {"label": "2x2x2", "matrix": [list(r) for r in supercell_2x2x2]},
            {"label": "2x2x1", "matrix": [list(r) for r in supercell_2x2x1]},
        ]
    )
    widget.set_active_host_id(host_a, host_site_ids=set())

    # Fresh host defaults to Unit cell (None in row matrices, identity recorded).
    site_a1 = uuid4()
    widget.add_staged_sites(
        [{"id": str(site_a1), "label": "A1", "fractional_position": [0.1, 0.2, 0.3]}]
    )
    row_id_a1 = widget._row_id_at(0)
    assert row_id_a1 is not None
    assert widget.row_supercell_matrix(row_id_a1) is None

    # Editing row supercell via set_row_supercell updates the active host's remembered matrix.
    widget.set_row_supercell(row_id_a1, supercell_2x2x2)
    site_a2 = uuid4()
    widget.add_staged_sites(
        [{"id": str(site_a2), "label": "A2", "fractional_position": [0.2, 0.3, 0.4]}]
    )
    row_id_a2 = widget._row_id_at(1)
    assert row_id_a2 is not None
    assert widget.row_supercell_matrix(row_id_a2) == supercell_2x2x2

    # Editing row supercell via inline combo also updates the remembered matrix.
    combo = widget._table.cellWidget(1, widget._SUPERCELL_COLUMN)
    assert isinstance(combo, QComboBox)
    idx_2x2x1 = combo.findText("2x2x1")
    assert idx_2x2x1 >= 0
    combo.setCurrentIndex(idx_2x2x1)
    qapp.processEvents()
    site_a3 = uuid4()
    widget.add_staged_sites(
        [{"id": str(site_a3), "label": "A3", "fractional_position": [0.3, 0.4, 0.5]}]
    )
    row_id_a3 = widget._row_id_at(2)
    assert row_id_a3 is not None
    assert widget.row_supercell_matrix(row_id_a3) == supercell_2x2x1

    # Fresh second host does NOT inherit Host A's supercell; defaults to Unit cell.
    site_b1 = uuid4()
    widget.set_active_host_id(host_b, host_site_ids={site_b1})
    widget.add_staged_sites(
        [{"id": str(site_b1), "label": "B1", "fractional_position": [0.1, 0.1, 0.1]}]
    )
    row_id_b1 = widget._row_id_at(3)
    assert row_id_b1 is not None
    assert widget.row_supercell_matrix(row_id_b1) is None

    # Persisted state round-trips last_supercell_matrix per host and ignores invalid entries.
    saved = widget.collect_state()
    assert saved["last_supercell_matrix"][str(host_a)] == [[2, 0, 0], [0, 2, 0], [0, 0, 1]]
    assert saved["last_supercell_matrix"][str(host_b)] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

    restored = MuonRelaxationWidget()
    restored.set_form_state(
        {
            "rows": [],
            "last_supercell_matrix": {
                str(host_a): [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
                "singular": [[1, 0, 0], [1, 0, 0], [0, 0, 1]],
                "negative_det": [[-1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "overflow": [[10**30, 0, 0], [0, 1, 0], [0, 0, 1]],
                "bools": [[True, 0, 0], [0, 1, 0], [0, 0, 1]],
                "floats": [[1.5, 0, 0], [0, 1, 0], [0, 0, 1]],
            },
        }
    )
    restored.set_active_host_id(host_a, host_site_ids=set())
    assert restored.default_supercell_matrix() == supercell_2x2x2
    for invalid_host in ("singular", "negative_det", "overflow", "bools", "floats"):
        restored.set_active_host_id(invalid_host, host_site_ids=set())
        assert restored.default_supercell_matrix() == ((1, 0, 0), (0, 1, 0), (0, 0, 1))

    # Legacy fallback without last_supercell_matrix uses the last existing row on the active host.
    legacy_site = uuid4()
    legacy = MuonRelaxationWidget()
    legacy.set_form_state(
        {
            "rows": [
                {
                    "site_id": str(legacy_site),
                    "label": "Old 1",
                    "fractional_position": [0.1, 0.2, 0.3],
                    "charge_state": "positive_muon",
                    "supercell_matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
                }
            ]
        }
    )
    legacy.set_active_host_id(host_a, host_site_ids={legacy_site})
    assert legacy.default_supercell_matrix() == supercell_2x2x2
    legacy.set_active_host_id(host_b, host_site_ids=set())
    assert legacy.default_supercell_matrix() == ((1, 0, 0), (0, 1, 0), (0, 0, 1))

    widget.close()
    restored.close()
    legacy.close()


def test_editing_host_a_row_while_host_b_is_active_keeps_host_b_supercell_default(qapp) -> None:
    host_a = uuid4()
    host_b = uuid4()
    site_a = uuid4()
    site_b = uuid4()
    supercell_2x2x2 = ((2, 0, 0), (0, 2, 0), (0, 0, 2))
    supercell_3x3x3 = ((3, 0, 0), (0, 3, 0), (0, 0, 3))
    site_host_ids = {str(site_a): str(host_a), str(site_b): str(host_b)}

    widget = MuonRelaxationWidget()
    widget.set_supercell_options(
        [
            {"label": "2x2x2", "matrix": [list(r) for r in supercell_2x2x2]},
            {"label": "3x3x3", "matrix": [list(r) for r in supercell_3x3x3]},
        ]
    )
    widget.set_active_host_id(host_a, host_site_ids={site_a}, site_host_ids=site_host_ids)
    widget.add_staged_sites(
        [{"id": str(site_a), "label": "Site A", "fractional_position": [0.1, 0.2, 0.3]}]
    )
    row_id_a = widget._row_id_at(0)
    assert row_id_a is not None

    # Switch active host to Host B and establish Host B's remembered supercell (Unit cell).
    widget.set_active_host_id(host_b, host_site_ids={site_b}, site_host_ids=site_host_ids)
    widget.add_staged_sites(
        [{"id": str(site_b), "label": "Site B", "fractional_position": [0.4, 0.5, 0.6]}]
    )
    assert widget.default_supercell_matrix() == ((1, 0, 0), (0, 1, 0), (0, 0, 1))

    # Edit Host A's row via set_row_supercell while Host B is active -> updates Host A only.
    widget.set_row_supercell(row_id_a, supercell_2x2x2)
    assert widget.default_supercell_matrix() == ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    assert widget.collect_state()["last_supercell_matrix"][str(host_a)] == [
        [2, 0, 0],
        [0, 2, 0],
        [0, 0, 2],
    ]

    # Edit Host A's row via inline combo while Host B is active -> still leaves Host B untouched.
    combo_a = widget._table.cellWidget(0, widget._SUPERCELL_COLUMN)
    assert isinstance(combo_a, QComboBox)
    idx_3x3x3 = combo_a.findText("3x3x3")
    assert idx_3x3x3 >= 0
    combo_a.setCurrentIndex(idx_3x3x3)
    qapp.processEvents()
    assert widget.default_supercell_matrix() == ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    assert widget.collect_state()["last_supercell_matrix"][str(host_a)] == [
        [3, 0, 0],
        [0, 3, 0],
        [0, 0, 3],
    ]
    assert widget.collect_state()["last_supercell_matrix"][str(host_b)] == [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ]
    widget.close()


def test_analysis_workspace_button_uses_strict_eligibility_once_synced(qapp) -> None:
    widget = MuonRelaxationWidget()
    try:
        widget.add_staged_sites(
            [
                {"id": str(uuid4()), "label": "Site A", "fractional_position": [0.1, 0.2, 0.3]},
                {"id": str(uuid4()), "label": "Site B", "fractional_position": [0.4, 0.5, 0.6]},
            ],
            charge_states=(POSITIVE_MUON_CHARGE_STATE,),
        )
        widget.set_runtime_states(
            {
                "positivemuon:Site A": RelaxationRunState(status="completed"),
                "positivemuon:Site B": RelaxationRunState(status="ready"),
            }
        )
        pos_table = widget._tables_by_charge_state[POSITIVE_MUON_CHARGE_STATE]

        # Standalone widget (before controller sync) falls back to displayed completed status.
        pos_table.selectRow(0)
        qapp.processEvents()
        assert widget._create_analysis_button.isEnabled()

        # Once controller syncs an empty eligibility set (e.g. switched to a host with no
        # completed results while a prior host's definition is still shown), stale COMPLETED
        # rows no longer enable the button.
        widget.set_completed_analysis_row_keys(set())
        assert not widget._create_analysis_button.isEnabled()

        # Syncing an eligible key enables it even if the row currently displays "ready".
        widget.set_completed_analysis_row_keys({"positivemuon:Site B"})
        assert not widget._create_analysis_button.isEnabled()
        pos_table.selectRow(1)
        qapp.processEvents()
        assert widget._create_analysis_button.isEnabled()
    finally:
        widget.close()


_GROUPING_NOTE = (
    "The grouping of analysis 'Fe sites' will be cleared and its sites unpinned from the "
    "Muon Sites summary."
)


def _remover_with_a_grouped_first_row(widget: MuonRelaxationWidget, removed: list) -> str:
    """Give ``widget`` a remover whose first row's job is in a grouped, pinned analysis."""

    first_key = widget._labelled_key_at_row(0, table=widget._table)
    widget.set_row_remover(
        StubRowRemover(
            lambda keys: removed.append(list(keys)),
            note=lambda keys: _GROUPING_NOTE if first_key in keys else "",
        )
    )
    return first_key


@pytest.mark.parametrize(
    "entry", ["delete", "backspace", "remove-selected", "row-menu", "row-button"]
)
def test_every_removal_entry_point_says_which_grouping_it_clears(
    qapp, monkeypatch, confirmed_destructive_actions, entry: str
) -> None:
    widget = MuonRelaxationWidget()
    _stage_muon_rows(widget, 2)
    removed: list[list[str]] = []
    first_key = _remover_with_a_grouped_first_row(widget, removed)
    install_fake_menu(monkeypatch)
    open_and_take_focus(widget)
    widget._table.selectRow(0)
    widget._table.setFocus()

    if entry == "delete":
        QTest.keyClick(widget._table, Qt.Key.Key_Delete)
    elif entry == "backspace":
        QTest.keyClick(widget._table, Qt.Key.Key_Backspace)
    elif entry == "remove-selected":
        widget._remove_selected_button.click()
    elif entry == "row-menu":
        trigger(open_row_menu(widget._table, row=0), "Remove")
    else:
        click_button(widget._table.cellWidget(0, widget._REMOVE_COLUMN))

    assert [(prompt["text"], prompt["detail"]) for prompt in confirmed_destructive_actions] == [
        ("Remove 1 row?", _GROUPING_NOTE)
    ]
    assert removed == [[first_key]]
    widget.close()


def test_a_removal_in_no_grouped_analysis_reads_as_before(
    qapp, confirmed_destructive_actions
) -> None:
    widget = MuonRelaxationWidget()
    _stage_muon_rows(widget, 2)
    removed: list[list[str]] = []
    _remover_with_a_grouped_first_row(widget, removed)
    open_and_take_focus(widget)
    widget._table.selectRow(1)
    widget._table.setFocus()

    QTest.keyClick(widget._table, Qt.Key.Key_Delete)

    assert [(prompt["text"], prompt["detail"]) for prompt in confirmed_destructive_actions] == [
        ("Remove 1 row?", "")
    ]
    widget.close()


def test_the_scope_question_says_which_choice_clears_a_grouping(qapp) -> None:
    widget = MuonRelaxationWidget()
    _stage_muon_rows(widget, 2)
    removed: list[list[str]] = []
    _remover_with_a_grouped_first_row(widget, removed)
    open_and_take_focus(widget)
    select_table_rows(widget._table, (0, 1))
    seen = answer_next_message_box()

    click_button(widget._table.cellWidget(1, widget._REMOVE_COLUMN))
    pump_until(lambda: "informative" in seen)

    assert seen["text"] == "Remove all 2 selected rows?"
    assert seen["informative"] == (
        "With 'All 2 selected rows', the grouping of analysis 'Fe sites' will be cleared and "
        "its sites unpinned from the Muon Sites summary."
    )
    assert seen["default"] == seen["escape"] == "Cancel"
    assert removed == []
    widget.close()


def test_the_confirmation_names_no_grouping_for_an_imported_row_the_removal_leaves(
    qapp, monkeypatch, confirmed_destructive_actions
) -> None:
    import mufinder.app.muon_relaxation_widget as widget_module

    widget = MuonRelaxationWidget()
    widget.set_form_state(
        {
            "rows": [
                {
                    "site_id": str(uuid4()),
                    "label": label,
                    "fractional_position": [x, 0.2, 0.3],
                    "charge_state": "positive_muon",
                    "imported": imported,
                }
                for x, label, imported in (
                    (0.1, "Imported Site", True),
                    (0.4, "Staged Site", False),
                )
            ]
        }
    )
    imported_key = "positivemuon:Imported Site"
    removed: list[list[str]] = []
    widget.set_row_remover(
        StubRowRemover(
            lambda keys: removed.append(list(keys)),
            note=lambda keys: _GROUPING_NOTE if imported_key in keys else "",
        )
    )
    monkeypatch.setattr(widget_module.QMessageBox, "information", lambda *_args: None)
    open_and_take_focus(widget)
    select_table_rows(widget._table, (0, 1))
    widget._table.setFocus()

    QTest.keyClick(widget._table, Qt.Key.Key_Delete)

    # The imported row leaves through File > Remove imported relaxations…, so its grouping stays.
    assert [prompt["detail"] for prompt in confirmed_destructive_actions] == [""]
    assert removed == [["positivemuon:Staged Site"]]
    widget.close()


def _cubic_si_host():
    from mufinder.domain.models import Structure

    return Structure(
        label="sc_si",
        origin="test",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )


def test_muon_constraint_dialog_single_row_updates_live_summary_and_persists(
    qapp, monkeypatch
) -> None:
    from PySide6.QtWidgets import QComboBox, QLabel

    from mufinder.app.muon_relaxation_widget import CONSTRAINT_INDICATOR_ROLE
    from tests.support.job_tables import answer_parameter_dialogs, block_modal_dialogs

    block_modal_dialogs(monkeypatch)
    widget = MuonRelaxationWidget()
    widget.set_host_structure(_cubic_si_host())
    widget.add_staged_sites(
        [
            {"id": str(uuid4()), "label": "Mirror Site", "fractional_position": [0.5, 0.23, 0.17]},
            {
                "id": str(uuid4()),
                "label": "General Site",
                "fractional_position": [0.13, 0.29, 0.41],
            },
        ]
    )

    try:
        # 1. Configure 2D mirror-plane site as "Constrain to symmetry element".
        seen_single: dict[str, object] = {}

        def _configure_mirror(dialog) -> None:
            combo = dialog.findChild(QComboBox, "muonConstraintCombo")
            summary = getattr(dialog, "_muon_constraint_summary_label", None)
            assert combo is not None and isinstance(summary, QLabel)
            assert combo.accessibleName() == "Muon constraint"
            assert [combo.itemText(i) for i in range(combo.count())] == [
                "Free",
                "Constrain to symmetry element",
                "Fix muon position",
            ]
            # Shared CASTEP parameter order stays intact.
            assert list(dialog._displayed_names())[:4] == [
                "basis_precision",
                "cut_off_energy",
                "elec_energy_tol",
                "kpoint_mp_grid",
            ]
            combo.setCurrentIndex(combo.findData("symmetry"))
            seen_single["summary"] = summary.text()
            seen_single["object_name"] = summary.objectName()

        answer_parameter_dialogs(monkeypatch, on_open=_configure_mirror, accept=True)
        click_button(widget._table.cellWidget(0, widget._CONFIGURE_COLUMN))

        assert "2D plane" in str(seen_single["summary"])
        assert "1 constraint" in str(seen_single["summary"])
        assert seen_single["object_name"] == "hintText"

        # Table displays compact badge & tooltip without altering row label text.
        label_item = widget._table.item(0, widget._LABEL_COLUMN)
        assert label_item is not None
        assert label_item.text() == "Mirror Site"
        assert label_item.data(CONSTRAINT_INDICATOR_ROLE) == "Sym 2D"
        assert label_item.icon().isNull()
        assert "Constrain to symmetry element" in label_item.toolTip()
        assert widget._table.cellWidget(0, widget._CONFIGURE_COLUMN).text() == "Configured…"

        # 2. Configure general 3D site: symmetry shows warning, then select fixed.
        seen_3d: dict[str, object] = {}

        def _configure_general(dialog) -> None:
            combo = dialog.findChild(QComboBox, "muonConstraintCombo")
            summary = getattr(dialog, "_muon_constraint_summary_label", None)
            assert combo is not None and isinstance(summary, QLabel)
            combo.setCurrentIndex(combo.findData("symmetry"))
            seen_3d["sym_summary"] = summary.text()
            seen_3d["sym_style"] = summary.objectName()
            combo.setCurrentIndex(combo.findData("fixed"))
            seen_3d["fix_summary"] = summary.text()
            seen_3d["fix_style"] = summary.objectName()

        answer_parameter_dialogs(monkeypatch, on_open=_configure_general, accept=True)
        click_button(widget._table.cellWidget(1, widget._CONFIGURE_COLUMN))

        assert "General 3D position" in str(seen_3d["sym_summary"])
        assert seen_3d["sym_style"] == "warningText"
        assert "Fixed muon position" in str(seen_3d["fix_summary"])
        assert seen_3d["fix_style"] == "hintText"
        assert widget._table.item(1, widget._LABEL_COLUMN).data(CONSTRAINT_INDICATOR_ROLE) == "Fix"

        # Round-trip through collect_state -> set_form_state preserves constraints.
        state = widget.collect_state()
        assert state["rows"][0]["muon_constraint"] == "symmetry"
        assert state["rows"][0]["workflow_owns_ionic_constraints"] is True
        assert state["rows"][1]["muon_constraint"] == "fixed"

        restored = MuonRelaxationWidget()
        try:
            restored.set_host_structure(_cubic_si_host())
            restored.set_form_state(state)
            config = restored.build_config_for_rows(
                list(restored._row_entries()), use_recorded=False
            )
            assert config.rows[0].muon_constraint == "symmetry"
            assert config.rows[0].workflow_owns_ionic_constraints is True
            assert len(config.rows[0].constraint_normals_cartesian) == 1
            assert config.rows[1].muon_constraint == "fixed"
            assert (
                restored._table.item(0, restored._LABEL_COLUMN).data(CONSTRAINT_INDICATOR_ROLE)
                == "Sym 2D"
            )
            assert (
                restored._table.item(1, restored._LABEL_COLUMN).data(CONSTRAINT_INDICATOR_ROLE)
                == "Fix"
            )
        finally:
            restored.close()
    finally:
        widget.close()


def test_muon_constraint_dialog_batch_mixed_and_read_only_inspect(qapp, monkeypatch) -> None:
    from PySide6.QtWidgets import QComboBox

    from mufinder.app.muon_relaxation_widget import CONSTRAINT_INDICATOR_ROLE
    from tests.support.job_tables import answer_parameter_dialogs, block_modal_dialogs

    block_modal_dialogs(monkeypatch)
    widget = MuonRelaxationWidget()
    widget.set_host_structure(_cubic_si_host())
    widget.add_staged_sites(
        [
            {"id": str(uuid4()), "label": "Site Free", "fractional_position": [0.13, 0.29, 0.41]},
            {
                "id": str(uuid4()),
                "label": "Site Fixed",
                "fractional_position": [0.23, 0.39, 0.41],
                "muon_constraint": "fixed",
                "workflow_owns_ionic_constraints": True,
            },
        ]
    )
    try:
        # Batch edit with mixed modes leaves each row intact when untouched.
        select_table_rows(widget._table, (0, 1))
        mixed_seen: list[object] = []

        def _leave_mixed(dialog) -> None:
            combo = dialog.findChild(QComboBox, "muonConstraintCombo")
            assert combo is not None
            mixed_seen.append((combo.currentText(), combo.currentData()))

        answer_parameter_dialogs(monkeypatch, on_open=_leave_mixed, accept=True)
        widget._batch_configure_button.click()

        assert mixed_seen == [("Mixed (keep each row)", None)]
        rows = widget.build_config_for_rows(list(widget._row_entries()), use_recorded=False).rows
        assert [row.muon_constraint for row in rows] == ["free", "fixed"]

        # Read-only Inspect on a completed constrained row disables the combo and locks keywords.
        widget.set_runtime_states(
            {
                "positivemuon:Site Fixed": RelaxationRunState(
                    status="completed",
                    ran_muon_constraint="fixed",
                    ran_constraint_locus_summary="Fixed muon position (3 constraints; host centroid anchored)",
                )
            }
        )
        inspect_state: dict[str, object] = {}

        def _check_inspect(dialog) -> None:
            combo = dialog.findChild(QComboBox, "muonConstraintCombo")
            assert combo is not None
            inspect_state["enabled"] = combo.isEnabled()
            inspect_state["mode"] = combo.currentData()
            inspect_state["locked_keys"] = set(dialog._locked_values.keys())

        answer_parameter_dialogs(monkeypatch, on_open=_check_inspect, accept=True)
        click_button(widget._table.cellWidget(1, widget._CONFIGURE_COLUMN))

        assert inspect_state["enabled"] is False
        assert inspect_state["mode"] == "fixed"
        assert {"fix_com", "ionic_constraints"} <= inspect_state["locked_keys"]
        assert widget._table.item(1, widget._LABEL_COLUMN).data(CONSTRAINT_INDICATOR_ROLE) == "Fix"
    finally:
        widget.close()


def test_muon_relaxation_tooltips_show_pre_constraint_force_na_and_excursion(qapp) -> None:
    widget = MuonRelaxationWidget()
    widget.add_staged_sites(
        [
            {
                "id": str(uuid4()),
                "label": "Force Site",
                "fractional_position": [0.5, 0.23, 0.17],
                "muon_constraint": "symmetry",
                "constraint_locus_summary": "2D plane (6f · m, 1 constraint)",
                "workflow_owns_ionic_constraints": True,
            },
            {
                "id": str(uuid4()),
                "label": "Consd Only",
                "fractional_position": [0.13, 0.29, 0.41],
                "muon_constraint": "fixed",
                "constraint_locus_summary": "Fixed muon position (3 constraints; host centroid anchored)",
                "workflow_owns_ionic_constraints": True,
            },
        ]
    )
    try:
        widget.set_runtime_states(
            {
                "positivemuon:Force Site": RelaxationRunState(
                    status="completed",
                    final_fractional_position=(0.5, 0.25, 0.17),
                    unconstrained_muon_force_eV_per_A=0.085,
                    geom_force_tol_eV_per_A=0.05,
                    muon_excursion_ang=0.142,
                    host_centroid_shift_ang=0.310,
                    max_host_displacement_ang=0.075,
                    ran_muon_constraint="symmetry",
                    ran_constraint_locus_summary="2D plane (6f · m, 1 constraint)",
                ),
                "positivemuon:Consd Only": RelaxationRunState(
                    status="completed",
                    final_fractional_position=(0.13, 0.29, 0.41),
                    unconstrained_muon_force_eV_per_A=None,
                    geom_force_tol_eV_per_A=0.05,
                    ran_muon_constraint="fixed",
                    ran_constraint_locus_summary="Fixed muon position (3 constraints; host centroid anchored)",
                ),
            }
        )

        tip0 = widget._table.item(0, widget._STATUS_COLUMN).toolTip()
        assert "Pre-constraint |F_μ|: 0.0850 eV/Å (exceeds tolerance 0.05 eV/Å)" in tip0
        assert "Host-frame muon excursion: 0.142 Å" in tip0
        assert "Host centroid shift: 0.310 Å" in tip0
        assert "Max host displacement: 0.075 Å" in tip0
        assert "2D plane (6f · m, 1 constraint)" in tip0

        tip1 = widget._table.item(1, widget._STATUS_COLUMN).toolTip()
        assert "Pre-constraint |F_μ|: n/a" in tip1

        # Supercell change invalidates stale anchor fingerprint on a draft row.
        widget.add_staged_sites(
            [
                {
                    "id": str(uuid4()),
                    "label": "Draft Sym",
                    "fractional_position": [0.5, 0.23, 0.17],
                    "muon_constraint": "symmetry",
                    "constraint_anchor_fingerprint": "0123456789abcdef",
                    "workflow_owns_ionic_constraints": True,
                }
            ]
        )
        draft_row_id = widget._row_id_at(2)
        assert widget._row_constraint_fingerprints[draft_row_id] == "0123456789abcdef"
        widget.set_row_supercell(draft_row_id, ((2, 0, 0), (0, 2, 0), (0, 0, 2)))
        assert draft_row_id not in widget._row_constraint_fingerprints
    finally:
        widget.close()


def test_set_row_supercell_refreshes_symmetry_locus_from_new_matrix(qapp) -> None:
    from mufinder.app.muon_relaxation_widget import CONSTRAINT_INDICATOR_ROLE

    widget = MuonRelaxationWidget()
    widget.set_host_structure(_cubic_si_host())
    widget.add_staged_sites(
        [
            {
                "id": str(uuid4()),
                "label": "Mirror",
                "fractional_position": [0.5, 0.23, 0.17],
                "muon_constraint": "symmetry",
                "constraint_normals_cartesian": [[1.0, 0.0, 0.0]],
                "constraint_locus_summary": "2D plane (6f · m, 1 constraint)",
                "constraint_anchor_fingerprint": "deadbeef01234567",
                "workflow_owns_ionic_constraints": True,
            }
        ]
    )
    try:
        row_id = widget._row_id_at(0)
        assert row_id is not None
        assert (
            widget._table.item(0, widget._LABEL_COLUMN).data(CONSTRAINT_INDICATOR_ROLE) == "Sym 2D"
        )

        # Sheared supercell ((2,1,0),(1,2,0),(0,0,1)) breaks the x=0.5 mirror plane.
        sheared = ((2, 1, 0), (1, 2, 0), (0, 0, 1))
        widget.set_row_supercell(row_id, sheared)
        assert row_id not in widget._row_constraint_fingerprints
        assert "General 3D position" in widget._row_constraint_summaries[row_id]
        assert widget._row_constraint_normals.get(row_id, ()) == ()
        assert widget._row_owns_ionic_constraints.get(row_id, False) is False

        # Switching back to unit cell immediately recomputes the 2D mirror plane from None.
        widget.set_row_supercell(row_id, None)
        assert "2D plane" in widget._row_constraint_summaries[row_id]
        assert len(widget._row_constraint_normals[row_id]) == 1
        assert widget._row_owns_ionic_constraints[row_id] is True
        assert (
            widget._table.item(0, widget._LABEL_COLUMN).data(CONSTRAINT_INDICATOR_ROLE) == "Sym 2D"
        )
    finally:
        widget.close()


def test_add_staged_sites_respects_explicit_unit_cell_over_last_supercell(qapp) -> None:
    from mufinder.app.adapter_common import IDENTITY_SUPERCELL

    widget = MuonRelaxationWidget()
    widget.set_host_structure(_cubic_si_host())
    two_by_two = ((2, 0, 0), (0, 2, 0), (0, 0, 2))
    try:
        # First row sets last_supercell_matrix to 2x2x2.
        widget.add_staged_sites(
            [
                {
                    "id": str(uuid4()),
                    "label": "Super Site",
                    "fractional_position": [0.5, 0.5, 0.5],
                    "supercell_matrix": [list(row) for row in two_by_two],
                }
            ]
        )
        assert widget.default_supercell_matrix() == two_by_two

        # Omitting "supercell_matrix" inherits 2x2x2.
        widget.add_staged_sites(
            [{"id": str(uuid4()), "label": "Inherited", "fractional_position": [0.25, 0.25, 0.25]}]
        )
        # Explicit None or identity matrix keeps unit cell (None) instead of inheriting 2x2x2.
        widget.add_staged_sites(
            [
                {
                    "id": str(uuid4()),
                    "label": "Explicit None",
                    "fractional_position": [0.1, 0.2, 0.3],
                    "supercell_matrix": None,
                },
                {
                    "id": str(uuid4()),
                    "label": "Explicit Identity",
                    "fractional_position": [0.2, 0.3, 0.4],
                    "supercell_matrix": [list(row) for row in IDENTITY_SUPERCELL],
                },
            ]
        )
        config = widget.build_config_for_rows(list(widget._row_entries()), use_recorded=False)
        matrices = {row.label: row.supercell_matrix for row in config.rows}
        assert matrices["Super Site"] == two_by_two
        assert matrices["Inherited"] == two_by_two
        assert matrices["Explicit None"] is None
        assert matrices["Explicit Identity"] is None
    finally:
        widget.close()


def test_muon_constraint_dialog_uses_shared_runner_and_fast_preview_on_batch_accept(
    qapp, monkeypatch
) -> None:
    from PySide6.QtWidgets import QComboBox

    import mufinder.app.relaxation_adapter as adapter_mod
    import mufinder.app.workflow_row_widget as row_widget_mod
    from tests.support.job_tables import answer_parameter_dialogs, block_modal_dialogs

    block_modal_dialogs(monkeypatch)
    monkeypatch.setattr(
        adapter_mod,
        "symmetrize_structure_to_operations",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("UI Configure accept must not run full-structure orbit averaging")
        ),
    )

    seen_requests: list[object] = []
    real_runner = row_widget_mod.run_row_parameter_dialog

    def _spy_runner(request, **kwargs):
        seen_requests.append(request)
        return real_runner(request, **kwargs)

    monkeypatch.setattr(row_widget_mod, "run_row_parameter_dialog", _spy_runner)

    widget = MuonRelaxationWidget()
    widget.set_host_structure(_cubic_si_host())
    widget.add_staged_sites(
        [
            {"id": str(uuid4()), "label": f"Octa {i}", "fractional_position": [0.5, 0.5, 0.5]}
            for i in range(4)
        ]
    )
    try:
        select_table_rows(widget._table, (0, 1, 2, 3))

        def _pick_symmetry(dialog) -> None:
            combo = dialog.findChild(QComboBox, "muonConstraintCombo")
            assert combo is not None
            combo.setCurrentIndex(combo.findData("symmetry"))

        answer_parameter_dialogs(monkeypatch, on_open=_pick_symmetry, accept=True)
        widget._batch_configure_button.click()

        assert len(seen_requests) == 1
        assert getattr(seen_requests[0], "attach_extras", None) is not None
        assert getattr(seen_requests[0], "snapshot_extras", None) is not None
        config = widget.build_config_for_rows(list(widget._row_entries()), use_recorded=False)
        assert all(row.muon_constraint == "symmetry" for row in config.rows)
        assert all(len(row.constraint_normals_cartesian) == 3 for row in config.rows)
        assert all(row.workflow_owns_ionic_constraints is True for row in config.rows)
    finally:
        widget.close()


def test_muon_constraint_dialog_disables_ok_on_invalid_symmetry_and_blocks_run(
    qapp, monkeypatch
) -> None:
    from PySide6.QtWidgets import QComboBox, QDialogButtonBox

    import mufinder.app.muon_relaxation_widget as widget_mod
    from tests.support.job_tables import answer_parameter_dialogs, block_modal_dialogs

    block_modal_dialogs(monkeypatch)
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        widget_mod.QMessageBox,
        "warning",
        lambda _parent, title, text, *_args: warnings.append((str(title), str(text))),
    )

    widget = MuonRelaxationWidget()
    widget.set_host_structure(_cubic_si_host())
    widget.add_staged_sites(
        [
            {"id": str(uuid4()), "label": "General", "fractional_position": [0.13, 0.29, 0.41]},
            {
                "id": str(uuid4()),
                "label": "Mirror",
                "fractional_position": [0.5, 0.23, 0.17],
                "muon_constraint": "symmetry",
                "workflow_owns_ionic_constraints": True,
            },
        ]
    )
    try:
        # 1. Selecting "Constrain to symmetry element" on a 3D site disables OK until fixed.
        ok_states: list[bool] = []

        def _check_ok_toggle(dialog) -> None:
            combo = dialog.findChild(QComboBox, "muonConstraintCombo")
            buttons = dialog.findChild(QDialogButtonBox)
            assert combo is not None and buttons is not None
            ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
            assert ok_btn is not None
            ok_states.append(ok_btn.isEnabled())
            combo.setCurrentIndex(combo.findData("symmetry"))
            ok_states.append(ok_btn.isEnabled())
            combo.setCurrentIndex(combo.findData("fixed"))
            ok_states.append(ok_btn.isEnabled())

        answer_parameter_dialogs(monkeypatch, on_open=_check_ok_toggle, accept=False)
        click_button(widget._table.cellWidget(0, widget._CONFIGURE_COLUMN))
        assert ok_states == [True, False, True]

        # 2. If a previously valid symmetry row becomes 3D via a sheared supercell, Run warns
        # and emits neither configure_requested nor submit_local_requested.
        row_id = widget._row_id_at(1)
        assert row_id is not None
        widget.set_row_supercell(row_id, ((2, 1, 0), (1, 2, 0), (0, 0, 1)))

        configured: list[object] = []
        submitted: list[object] = []
        widget.configure_requested.connect(configured.append)
        widget.submit_local_requested.connect(submitted.append)

        widget._table.selectRow(1)
        widget._run_local_button.click()

        assert len(warnings) == 1
        assert warnings[0][0] == "Muon relaxation setup invalid"
        assert "general 3D position" in warnings[0][1]
        assert configured == []
        assert submitted == []

        # 3. Even when configure_requested IS emitted and fails synchronously via
        # note_configure_failed(), submit_local_requested is NOT emitted.
        widget.set_row_supercell(row_id, None)
        warnings.clear()
        widget.configure_requested.disconnect(configured.append)
        widget.configure_requested.connect(
            lambda cfg: (configured.append(cfg), widget.note_configure_failed())
        )
        widget._run_local_button.click()
        assert len(configured) == 1
        assert submitted == []
    finally:
        widget.close()


def test_muon_constraint_dialog_refreshes_locus_preview_when_spin_polarized_changes(
    qapp, monkeypatch
) -> None:
    from PySide6.QtWidgets import QComboBox, QDialogButtonBox, QLabel

    from mufinder.domain.models import Structure
    from tests.support.job_tables import answer_parameter_dialogs, block_modal_dialogs

    block_modal_dialogs(monkeypatch)
    afm_host = Structure(
        label="afm_fe",
        origin="test",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 8.0]],
        species=["Fe", "Fe"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]],
        properties={"atomic_spins": [2.0, -2.0]},
    )

    widget = MuonRelaxationWidget()
    widget.set_host_structure(afm_host)
    widget.add_staged_sites(
        [
            {"id": str(uuid4()), "label": "AFM A", "fractional_position": [0.13, 0.29, 0.25]},
            {
                "id": str(uuid4()),
                "label": "AFM B",
                "fractional_position": [0.13, 0.29, 0.25],
                "parameter_values": {"spin_polarized": False},
            },
        ],
        charge_states=(MUONIUM_CHARGE_STATE,),
    )
    mu_table = widget._tables_by_charge_state[MUONIUM_CHARGE_STATE]
    widget._charge_tabs.setCurrentWidget(mu_table)
    try:
        # 1. Single row: muonium defaults spin_polarized=True -> spin-flipping mirror rejected,
        # then toggling spin_polarized=False live updates summary and re-enables OK!
        single_seen: dict[str, object] = {}

        def _toggle_single_spin(dialog) -> None:
            combo = dialog.findChild(QComboBox, "muonConstraintCombo")
            summary = getattr(dialog, "_muon_constraint_summary_label", None)
            buttons = dialog.findChild(QDialogButtonBox)
            assert combo is not None and isinstance(summary, QLabel) and buttons is not None
            ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
            assert ok_btn is not None
            spin_editor = dialog._rows["spin_polarized"].editor
            assert spin_editor is not None

            combo.setCurrentIndex(combo.findData("symmetry"))
            single_seen["before_text"] = summary.text()
            single_seen["before_style"] = summary.objectName()
            single_seen["before_ok"] = ok_btn.isEnabled()

            spin_editor.set_value(False)
            single_seen["after_text"] = summary.text()
            single_seen["after_style"] = summary.objectName()
            single_seen["after_ok"] = ok_btn.isEnabled()

        answer_parameter_dialogs(monkeypatch, on_open=_toggle_single_spin, accept=True)
        click_button(mu_table.cellWidget(0, widget._CONFIGURE_COLUMN))

        assert "spin-flipping" in str(single_seen["before_text"])
        assert single_seen["before_style"] == "warningText"
        assert single_seen["before_ok"] is False
        assert "2D plane" in str(single_seen["after_text"])
        assert single_seen["after_style"] == "hintText"
        assert single_seen["after_ok"] is True

        # 2. Mixed selection: row 0 (now spin_polarized=False) + row 1 -> set row 0 back to True
        # so selection is mixed on spin_polarized, verify batch summary updates live!
        row0_id = widget._row_id_at(0, table=mu_table)
        assert row0_id is not None
        widget._row_parameter_values[row0_id] = {"spin_polarized": True}
        select_table_rows(mu_table, (0, 1))
        batch_seen: dict[str, object] = {}

        def _toggle_mixed_spin(dialog) -> None:
            combo = dialog.findChild(QComboBox, "muonConstraintCombo")
            summary = getattr(dialog, "_muon_constraint_summary_label", None)
            buttons = dialog.findChild(QDialogButtonBox)
            assert combo is not None and isinstance(summary, QLabel) and buttons is not None
            ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
            assert ok_btn is not None
            spin_editor = dialog._rows["spin_polarized"].editor
            assert spin_editor is not None

            combo.setCurrentIndex(combo.findData("symmetry"))
            batch_seen["mixed_text"] = summary.text()
            batch_seen["mixed_style"] = summary.objectName()
            batch_seen["mixed_ok"] = ok_btn.isEnabled()

            spin_editor.set_value(False)
            batch_seen["resolved_text"] = summary.text()
            batch_seen["resolved_style"] = summary.objectName()
            batch_seen["resolved_ok"] = ok_btn.isEnabled()

        answer_parameter_dialogs(monkeypatch, on_open=_toggle_mixed_spin, accept=False)
        widget._batch_configure_button.click()

        assert "1 selected row lies" in str(batch_seen["mixed_text"])
        assert batch_seen["mixed_style"] == "warningText"
        assert batch_seen["mixed_ok"] is False
        assert "All 2 selected rows" in str(batch_seen["resolved_text"])
        assert batch_seen["resolved_style"] == "hintText"
        assert batch_seen["resolved_ok"] is True
    finally:
        widget.close()


def test_constraint_label_delegate_renders_native_width_pills_without_widening_free_rows(
    qapp,
) -> None:
    from PySide6.QtCore import QRect
    from PySide6.QtGui import QColor, QPainter, QPixmap
    from PySide6.QtWidgets import QStyleOptionViewItem

    from mufinder.app.muon_relaxation_widget import (
        CONSTRAINT_INDICATOR_ROLE,
        _ConstraintLabelDelegate,
        _constraint_badge_size,
    )
    from mufinder.app.theme import apply_theme, current_palette
    from mufinder.app.workflow_table_utils import PaddedCellDelegate

    previous_mode = current_palette().mode
    widget = MuonRelaxationWidget()
    widget.set_host_structure(_cubic_si_host())
    widget.add_staged_sites(
        [
            {"id": str(uuid4()), "label": "Site A", "fractional_position": [0.13, 0.29, 0.41]},
            {
                "id": str(uuid4()),
                "label": "Site A",
                "fractional_position": [0.5, 0.23, 0.17],
                "muon_constraint": "symmetry",
                "constraint_normals_cartesian": [[1.0, 0.0, 0.0]],
                "constraint_locus_summary": "2D plane (6f · m, 1 constraint)",
                "workflow_owns_ionic_constraints": True,
            },
            {
                "id": str(uuid4()),
                "label": "Site A",
                "fractional_position": [0.25, 0.25, 0.25],
                "muon_constraint": "fixed",
                "constraint_normals_cartesian": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "constraint_locus_summary": "Fixed muon position (3 constraints; host centroid anchored)",
                "workflow_owns_ionic_constraints": True,
            },
        ]
    )
    try:
        for table in widget._all_tables():
            assert isinstance(
                table.itemDelegateForColumn(widget._LABEL_COLUMN), _ConstraintLabelDelegate
            )

        table = widget._table
        delegate = table.itemDelegateForColumn(widget._LABEL_COLUMN)
        assert isinstance(delegate, _ConstraintLabelDelegate)
        baseline_delegate = PaddedCellDelegate(table)

        opt = QStyleOptionViewItem()
        opt.font = table.font()
        opt.widget = table

        idx_free = table.model().index(0, widget._LABEL_COLUMN)
        idx_sym = table.model().index(1, widget._LABEL_COLUMN)
        idx_fix = table.model().index(2, widget._LABEL_COLUMN)
        assert idx_free.data(CONSTRAINT_INDICATOR_ROLE) == ""
        assert idx_sym.data(CONSTRAINT_INDICATOR_ROLE) == "Sym 2D"
        assert idx_fix.data(CONSTRAINT_INDICATOR_ROLE) == "Fix"

        # Free rows add zero width over PaddedCellDelegate so baseline table width is unchanged.
        assert delegate.sizeHint(opt, idx_free) == baseline_delegate.sizeHint(opt, idx_free)
        sym_badge = _constraint_badge_size("Sym 2D", opt.font)
        fix_badge = _constraint_badge_size("Fix", opt.font)
        assert sym_badge.width() >= 40
        assert fix_badge.width() >= 26
        assert (
            delegate.sizeHint(opt, idx_sym).width()
            == baseline_delegate.sizeHint(opt, idx_sym).width()
            + sym_badge.width()
            + delegate._BADGE_GAP
            + delegate._BADGE_RIGHT_MARGIN
        )

        # Painting produces real accent-coloured pill pixels in both Light and Dark themes.
        for mode in ("light", "dark"):
            apply_theme(qapp, mode)
            accent = QColor(current_palette().accent)
            pixmap = QPixmap(220, 32)
            pixmap.fill(QColor(current_palette().bg_surface))
            paint_opt = QStyleOptionViewItem()
            paint_opt.font = table.font()
            paint_opt.widget = table
            paint_opt.palette = table.palette()
            paint_opt.rect = QRect(0, 0, 220, 32)
            painter = QPainter(pixmap)
            delegate.paint(painter, paint_opt, idx_sym)
            painter.end()

            image = pixmap.toImage()
            accent_pixels = 0
            for x in range(220 - sym_badge.width() - delegate._BADGE_RIGHT_MARGIN - 2, 220):
                for y in range(32):
                    px = image.pixelColor(x, y)
                    if (
                        abs(px.red() - accent.red())
                        + abs(px.green() - accent.green())
                        + abs(px.blue() - accent.blue())
                        < 45
                    ):
                        accent_pixels += 1
            assert accent_pixels >= 40
    finally:
        apply_theme(qapp, previous_mode)
        widget.close()


def test_constraint_dialog_repolishes_warning_label_color_on_live_switch(qapp, monkeypatch) -> None:
    from PySide6.QtWidgets import QComboBox, QDialogButtonBox, QLabel

    from mufinder.app.theme import apply_theme, current_palette
    from tests.support.job_tables import answer_parameter_dialogs, block_modal_dialogs

    block_modal_dialogs(monkeypatch)
    previous_mode = current_palette().mode
    apply_theme(qapp, "light")
    widget = MuonRelaxationWidget()
    widget.set_host_structure(_cubic_si_host())
    widget.add_staged_sites(
        [{"id": str(uuid4()), "label": "General 3D", "fractional_position": [0.13, 0.29, 0.41]}]
    )
    seen: dict[str, object] = {}
    try:

        def _toggle(dialog) -> None:
            combo = dialog.findChild(QComboBox, "muonConstraintCombo")
            summary = getattr(dialog, "_muon_constraint_summary_label", None)
            buttons = dialog.findChild(QDialogButtonBox)
            assert combo is not None and isinstance(summary, QLabel) and buttons is not None
            ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
            assert ok_btn is not None
            dialog.show()
            qapp.processEvents()

            seen["initial_name"] = summary.objectName()
            seen["initial_color"] = summary.palette().color(summary.foregroundRole()).name()

            combo.setCurrentIndex(combo.findData("symmetry"))
            qapp.processEvents()
            seen["warn_name"] = summary.objectName()
            seen["warn_color"] = summary.palette().color(summary.foregroundRole()).name()
            seen["warn_bold"] = summary.font().bold()
            seen["warn_ok"] = ok_btn.isEnabled()

            combo.setCurrentIndex(combo.findData("free"))
            qapp.processEvents()
            seen["back_name"] = summary.objectName()
            seen["back_color"] = summary.palette().color(summary.foregroundRole()).name()
            seen["back_ok"] = ok_btn.isEnabled()

        answer_parameter_dialogs(monkeypatch, on_open=_toggle, accept=False)
        click_button(widget._table.cellWidget(0, widget._CONFIGURE_COLUMN))

        palette = current_palette()
        assert seen["initial_name"] == "hintText"
        assert str(seen["initial_color"]).casefold() == palette.text_muted.casefold()
        assert seen["warn_name"] == "warningText"
        assert str(seen["warn_color"]).casefold() == palette.warning.casefold()
        assert seen["warn_bold"] is True
        assert seen["warn_ok"] is False
        assert seen["back_name"] == "hintText"
        assert str(seen["back_color"]).casefold() == palette.text_muted.casefold()
        assert seen["back_ok"] is True
    finally:
        apply_theme(qapp, previous_mode)
        widget.close()


def test_constraint_row_tooltips_never_duplicate_and_clear_on_revert_to_free(
    qapp, monkeypatch
) -> None:
    from types import SimpleNamespace
    from PySide6.QtWidgets import QComboBox

    from mufinder.app.muon_relaxation_widget import CONSTRAINT_INDICATOR_ROLE
    from tests.support.job_tables import answer_parameter_dialogs, block_modal_dialogs

    block_modal_dialogs(monkeypatch)
    widget = MuonRelaxationWidget()
    widget.set_host_structure(_cubic_si_host())
    widget.add_staged_sites(
        [
            {
                "id": str(uuid4()),
                "label": "Mirror 2D",
                "fractional_position": [0.5, 0.23, 0.17],
                "muon_constraint": "symmetry",
                "constraint_normals_cartesian": [[1.0, 0.0, 0.0]],
                "constraint_locus_summary": "2D plane (6f · m, 1 constraint)",
                "workflow_owns_ionic_constraints": True,
            }
        ]
    )
    try:
        table = widget._table
        label_item = table.item(0, widget._LABEL_COLUMN)
        status_item = table.item(0, widget._STATUS_COLUMN)
        assert label_item is not None and status_item is not None

        # 1. Draft constrained state: exactly one "Muon constraint:" line in both tooltips.
        assert label_item.toolTip().count("Muon constraint:") == 1
        assert status_item.toolTip().count("Muon constraint:") == 1

        # 2. Transition draft -> completed with force & excursion diagnostics: still exactly one!
        widget.set_runtime_states(
            {
                "positivemuon:Mirror 2D": SimpleNamespace(
                    status="completed",
                    total_energy=-100.25,
                    final_fractional_position=(0.5, 0.24, 0.18),
                    supercell_matrix=None,
                    parameter_values={},
                    added_advanced=(),
                    muon_constraint="symmetry",
                    constraint_locus_summary="2D plane (6f · m, 1 constraint)",
                    unconstrained_muon_force_eV_per_A=0.085,
                    geom_force_tol_eV_per_A=0.05,
                    muon_excursion_ang=0.142,
                    host_centroid_shift_ang=0.310,
                    max_host_displacement_ang=0.075,
                )
            }
        )
        assert label_item.toolTip().count("Muon constraint:") == 1
        assert status_item.toolTip().count("Muon constraint:") == 1
        assert "Pre-constraint |F_μ|: 0.0850 eV/Å" in label_item.toolTip()
        assert "Pre-constraint |F_μ|: 0.0850 eV/Å" in status_item.toolTip()
        assert "Host-frame muon excursion: 0.142 Å" in status_item.toolTip()
        assert "Job label is locked" in label_item.toolTip()

        # 3. Clear runtime state back to draft and revert constraint to "free": stale lines vanish!
        widget.set_runtime_states({})
        assert label_item.toolTip().count("Muon constraint:") == 1
        assert status_item.toolTip().count("Muon constraint:") == 1
        assert "Pre-constraint |F_μ|" not in status_item.toolTip()

        def _set_free(dialog) -> None:
            combo = dialog.findChild(QComboBox, "muonConstraintCombo")
            assert combo is not None
            combo.setCurrentIndex(combo.findData("free"))

        answer_parameter_dialogs(monkeypatch, on_open=_set_free, accept=True)
        click_button(table.cellWidget(0, widget._CONFIGURE_COLUMN))

        assert label_item.data(CONSTRAINT_INDICATOR_ROLE) == ""
        assert label_item.toolTip() == ""
        assert status_item.toolTip() == ""
    finally:
        widget.close()
