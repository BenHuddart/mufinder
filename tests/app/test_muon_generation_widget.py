"""Behavior tests for muon generation form widget."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QAbstractItemView, QDialog, QLabel, QSizePolicy, QWidget

from mufinder.app import theme as theme_module
from mufinder.app import muon_generation_widget as widget_module
from mufinder.app.muon_generation_widget import MuonGenerationWidget, _ClusterPositionsDialog
from mufinder.domain.models import Structure
from tests.support.row_menu import install_fake_menu
from tests.support.structures import host_structure


def test_generation_tables_start_in_the_page_tree(qapp, monkeypatch) -> None:
    """Moving a populated table or any ancestor restyles the entire table."""
    create_table = widget_module.create_workflow_table
    initial_windows = {}

    def record_window(*args, **kwargs):
        table = create_table(*args, **kwargs)
        initial_windows[table] = table.window()
        return table

    monkeypatch.setattr(widget_module, "create_workflow_table", record_window)
    page = MuonGenerationWidget()
    assert initial_windows[page._site_table] is page
    assert initial_windows[page._uep_cluster_table] is page


def test_widget_state_roundtrip_and_table_render(qapp) -> None:
    widget = MuonGenerationWidget()
    assert widget._generate_btn.text() == "Generate sites"

    state = {
        "method": "near_element",
        "random": {
            "selection_mode": "count",
            "count": 30,
            "min_muon_muon": 0.9,
            "min_muon_atom": 1.1,
            "max_attempts": 25000,
            "seed": "5",
        },
        "near_element": {
            "element": "O",
            "muons_per_atom": 3,
            "bond_distance": 0.8,
            "min_muon_atom": 0.8,
        },
        "manual": {
            "coord_system": "cartesian",
            "x": 1.0,
            "y": 2.0,
            "z": 3.0,
        },
    }
    widget.set_form_state(state)
    collected = widget.collect_state()

    assert collected["method"] == "near_element"
    assert collected["random"]["selection_mode"] == "count"
    assert collected["near_element"]["bond_distance"] == 0.8
    assert collected["near_element"]["muons_per_atom"] == 3
    assert collected["manual"]["coord_system"] == "cartesian"

    emitted: list[tuple[str, dict]] = []
    widget.generate_requested.connect(lambda method, payload: emitted.append((method, payload)))
    widget._emit_generate()

    assert emitted[0][0] == "near_element"
    assert emitted[0][1]["element"] == "O"

    widget.set_sites(
        [
            {
                "id": "site-a",
                "label": "Site A",
                "method": "random",
                "status": "generated",
                "fractional": [0.1, 0.2, 0.3],
            }
        ]
    )
    assert widget._site_table.rowCount() == 1
    assert widget._site_table.item(0, 0).text() == "Site A"
    assert widget._site_table.item(0, 1).text() == "Random"
    assert widget._site_table.item(0, 2).text() == "Generated"
    assert [widget._site_table.horizontalHeaderItem(column).text() for column in range(6)] == [
        "Site",
        "Method",
        "State",
        "fX",
        "fY",
        "fZ",
    ]


def test_widget_delete_selected_candidates_emits_site_ids(qapp) -> None:
    widget = MuonGenerationWidget()
    assert widget._create_jobs_btn.text() == "Create relaxation jobs…"
    assert not widget._create_jobs_btn.isEnabled()
    widget.set_sites(
        [
            {
                "id": "site-a",
                "label": "Site A",
                "method": "random",
                "status": "generated",
                "fractional": [0.1, 0.2, 0.3],
            },
            {
                "id": "site-b",
                "label": "Site B",
                "method": "manual",
                "status": "generated",
                "fractional": [0.4, 0.5, 0.6],
            },
        ]
    )

    emitted: list[list[str]] = []
    widget.delete_candidates_requested.connect(lambda site_ids: emitted.append(list(site_ids)))
    widget._site_table.selectRow(1)
    qapp.processEvents()
    widget._emit_delete_selected()

    assert widget._delete_btn.isEnabled()
    assert emitted == [["site-b"]]


def test_widget_backspace_shortcut_deletes_selected_candidate_on_macos(qapp) -> None:
    widget = MuonGenerationWidget()
    widget.set_sites(
        [
            {
                "id": "site-a",
                "label": "Site A",
                "method": "random",
                "status": "generated",
                "fractional": [0.1, 0.2, 0.3],
            }
        ]
    )

    emitted: list[list[str]] = []
    widget.delete_candidates_requested.connect(lambda site_ids: emitted.append(list(site_ids)))
    widget._site_table.selectRow(0)

    widget._backspace_shortcut.activated.emit()

    assert emitted == [["site-a"]]


def test_widget_create_jobs_from_selected_emits_site_ids(qapp) -> None:
    widget = MuonGenerationWidget()
    widget.set_sites(
        [
            {
                "id": "site-a",
                "label": "Site A",
                "method": "random",
                "status": "generated",
                "fractional": [0.1, 0.2, 0.3],
            }
        ]
    )

    emitted: list[list[str]] = []
    widget.create_jobs_requested.connect(lambda site_ids: emitted.append(list(site_ids)))
    widget._site_table.selectRow(0)
    qapp.processEvents()
    widget._emit_create_jobs_selected()

    assert widget._create_jobs_btn.isEnabled()
    assert emitted == [["site-a"]]


def test_widget_cluster_positions_dialog_emits_anchor_and_site_ids(qapp, monkeypatch) -> None:
    widget = MuonGenerationWidget()
    widget.set_sites(
        [
            {
                "id": "site-a",
                "label": "Site A",
                "method": "random",
                "status": "generated",
                "fractional": [0.1, 0.2, 0.3],
            }
        ]
    )
    widget._site_table.selectRow(0)
    qapp.processEvents()

    captured_rows: list[dict] = []

    class FakeDialog:
        def __init__(self, rows, parent=None, *, host_structure=None) -> None:
            captured_rows.extend(rows)

        def exec(self):
            return QDialog.DialogCode.Accepted

        def anchor_fractional(self):
            return [0.9, 0.8, 0.7]

    monkeypatch.setattr(widget_module, "_ClusterPositionsDialog", FakeDialog)
    emitted: list[dict] = []
    widget.cluster_positions_requested.connect(lambda payload: emitted.append(dict(payload)))
    widget._open_cluster_positions_dialog()

    assert widget._cluster_btn.isEnabled()
    assert captured_rows[0]["id"] == "site-a"
    assert emitted == [{"site_ids": ["site-a"], "anchor_fractional": [0.9, 0.8, 0.7]}]


def test_cluster_positions_dialog_can_use_selected_muon_as_anchor(qapp) -> None:
    dialog = _ClusterPositionsDialog(
        [
            {
                "label": "Site A",
                "fractional": [0.1, 0.2, 0.3],
            }
        ]
    )

    dialog._anchor_source.setCurrentIndex(1)

    assert dialog.anchor_fractional() == [0.1, 0.2, 0.3]
    assert dialog.windowTitle() == "Cluster positions"
    assert dialog.objectName() == "clusterPositionsDialog"
    assert dialog.findChild(QWidget, "clusterPositionsCard") is not None
    subtitle = dialog.findChildren(QLabel)[1]
    assert subtitle.text() == (
        "Specify an anchor in fractional coordinates. Selected muon sites will be replaced by their "
        "symmetry-equivalent site that is closest to the anchor."
    )


def test_widget_can_restore_generated_site_selection_after_refresh(qapp) -> None:
    widget = MuonGenerationWidget()
    widget.set_sites(
        [
            {
                "id": "site-a",
                "label": "Site A",
                "method": "uep_cluster_member",
                "status": "generated",
                "fractional": [0.1, 0.2, 0.3],
            },
            {
                "id": "site-b",
                "label": "Site B",
                "method": "near_element",
                "status": "staged",
                "fractional": [0.4, 0.5, 0.6],
            },
        ]
    )

    widget.select_site_ids(["site-a", "site-b"])
    qapp.processEvents()

    assert widget._selected_site_ids() == ["site-a", "site-b"]
    assert widget._cluster_btn.isEnabled()
    assert widget._site_table.item(0, 1).text() == "UEP site"
    assert widget._site_table.item(0, 2).text() == "Generated"
    assert widget._site_table.item(1, 1).text() == "Near element"
    assert widget._site_table.item(1, 2).text() == "Staged"


def test_widget_generation_progress_and_random_distance_update(qapp) -> None:
    widget = MuonGenerationWidget()
    assert not widget._generation_progress.isVisibleTo(widget)

    widget.set_generation_busy(True, "Generating random sites…")
    assert widget._generation_progress.isVisibleTo(widget)
    assert widget._generation_progress.minimum() == 0
    assert widget._generation_progress.maximum() == 0
    assert widget._generation_progress.format() == "Generating random sites…"
    assert not widget._generate_btn.isEnabled()
    assert widget._cancel_generation_btn.isVisibleTo(widget)
    cancels: list[bool] = []
    widget.cancel_generation_requested.connect(lambda: cancels.append(True))
    widget._cancel_generation_btn.click()
    assert cancels == [True]

    widget.set_random_muon_muon_distance(1.234)
    assert widget._random_min_muon_muon.value() == 1.234

    widget.set_generation_busy(False, "Ready")
    assert not widget._generation_progress.isVisibleTo(widget)
    assert widget._generation_progress.maximum() == 1
    assert widget._generation_progress.format() == "Ready"
    assert widget._generate_btn.isEnabled()
    assert not widget._cancel_generation_btn.isVisibleTo(widget)

    widget.set_generation_busy(True, "Preparing random generation…")
    assert widget._generation_progress.isVisibleTo(widget)
    widget.set_generation_progress(2, 5)
    assert widget._generation_progress.minimum() == 0
    assert widget._generation_progress.maximum() == 5
    assert widget._generation_progress.value() == 2
    assert widget._generation_progress.format() == "Generated %v/%m sites"
    widget.set_generation_controls_enabled(True)
    assert not widget._generation_progress.isVisibleTo(widget)


def test_widget_random_choice_rows_attach_radios_to_fields_and_show_active_mode(qapp) -> None:
    widget = MuonGenerationWidget()

    assert widget._random_by_separation.parent() is widget._random_separation_row
    assert widget._random_by_separation.text() == "Muon-muon separation (Å)"
    assert widget._random_min_muon_muon.parent() is widget._random_separation_row
    assert widget._random_by_count.parent() is widget._random_count_row
    assert widget._random_count.parent() is widget._random_count_row
    assert widget._random_separation_row.property("active") == "true"
    assert widget._random_count_row.property("active") == "false"

    widget._random_by_count.setChecked(True)
    qapp.processEvents()

    assert not widget._random_by_separation.isChecked()
    assert widget._random_by_count.isChecked()
    assert widget._random_separation_row.property("active") == "false"
    assert widget._random_count_row.property("active") == "true"
    assert not widget._random_min_muon_muon.isEnabled()
    assert widget._random_count.isEnabled()


def test_widget_random_choice_rows_keep_stable_width_when_mode_changes(qapp) -> None:
    widget = MuonGenerationWidget()

    initial_width = max(
        widget._random_separation_row.sizeHint().width(),
        widget._random_count_row.sizeHint().width(),
    )
    widget._random_by_count.setChecked(True)
    qapp.processEvents()
    count_width = max(
        widget._random_separation_row.sizeHint().width(),
        widget._random_count_row.sizeHint().width(),
    )
    widget._random_by_separation.setChecked(True)
    qapp.processEvents()
    separation_width = max(
        widget._random_separation_row.sizeHint().width(),
        widget._random_count_row.sizeHint().width(),
    )

    assert count_width == initial_width
    assert separation_width == initial_width
    assert widget._random_min_muon_muon.minimumWidth() == widget._random_count.minimumWidth()


def test_widget_generation_card_parameter_pages_match_card_surface(qapp) -> None:
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
    widget = MuonGenerationWidget()
    palette = theme_module.current_palette()

    assert widget._form_box.objectName() == "muonGenerationSetupCard"
    assert widget._param_stack.objectName() == "muonGenerationParamStack"
    stylesheet = qapp.styleSheet()

    assert palette.bg_surface in stylesheet
    assert "QGroupBox#muonGenerationSetupCard" in stylesheet
    assert "QStackedWidget#muonGenerationParamStack" in stylesheet
    assert "QWidget#muonGenerationRandomPage" in stylesheet
    assert "QWidget#muonGenerationNearPage" in stylesheet
    assert "QWidget#muonGenerationManualPage" in stylesheet
    assert "QWidget#muonGenerationUepPage" in stylesheet


def test_widget_parameter_stack_tracks_current_page_compact_height(qapp) -> None:
    widget = MuonGenerationWidget()
    widget.resize(1280, 960)
    widget.show()
    widget._set_current_method("random")
    qapp.processEvents()
    collapsed_stack_height = widget._param_stack.height()
    collapsed_form_height = widget._form_box.height()

    widget._random_advanced_toggle.click()
    qapp.processEvents()
    expanded_stack_height = widget._param_stack.height()
    expanded_form_height = widget._form_box.height()

    assert expanded_stack_height > collapsed_stack_height
    assert expanded_form_height > collapsed_form_height

    widget._random_advanced_toggle.click()
    qapp.processEvents()
    assert widget._param_stack.height() == collapsed_stack_height
    assert widget._form_box.height() == collapsed_form_height
    assert widget._form_box.height() <= widget._form_box.sizeHint().height() + 2

    widget._set_current_method("uep_clusters")
    qapp.processEvents()
    uep_actual_height = widget._param_stack.height()

    assert widget._param_stack.minimumHeight() == widget._param_stack.maximumHeight()
    assert widget._param_stack.minimumHeight() == uep_actual_height
    assert widget._uep_cluster_table.height() == 128
    assert widget._uep_cluster_table.sizePolicy().verticalPolicy() != QSizePolicy.Policy.Expanding
    widget.close()


def test_widget_count_mode_updates_estimated_spacing_from_host(qapp) -> None:
    widget = MuonGenerationWidget()
    widget.set_host_structure(
        Structure(
            label="Host",
            lattice_vectors=[[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
    )

    widget._random_by_count.setChecked(True)
    widget._random_count.setValue(2)
    first_spacing = widget._random_min_muon_muon.value()
    widget._random_count.setValue(8)
    second_spacing = widget._random_min_muon_muon.value()

    assert first_spacing > 0.0
    assert second_spacing > 0.0
    assert second_spacing < first_spacing
    assert not widget._random_min_muon_muon.isEnabled()


def test_widget_count_mode_restore_preserves_saved_spacing_until_user_changes(qapp) -> None:
    widget = MuonGenerationWidget()
    widget.set_host_structure(
        Structure(
            label="Host",
            lattice_vectors=[[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
    )

    widget.set_form_state(
        {
            "method": "random",
            "random": {
                "selection_mode": "count",
                "count": 2,
                "min_muon_muon": 1.234,
                "min_muon_atom": 0.8,
                "max_attempts": 5000,
            },
        }
    )

    assert widget._random_by_count.isChecked()
    assert not widget._random_min_muon_muon.isEnabled()
    assert abs(widget._random_min_muon_muon.value() - 1.234) < 1e-9

    widget._random_count.setValue(8)
    qapp.processEvents()

    assert widget._random_min_muon_muon.value() > 0.0
    assert abs(widget._random_min_muon_muon.value() - 1.234) > 1e-6


def test_widget_collect_method_parameters_for_all_modes(qapp) -> None:
    widget = MuonGenerationWidget()

    widget._set_current_method("random")
    random_params = widget._collect_method_parameters("random")
    assert random_params["selection_mode"] == "separation"
    assert "count" not in random_params
    assert "max_attempts" in random_params
    assert random_params["include_symmetry_equivalents"] is True
    assert "seed" not in random_params

    widget._random_by_count.setChecked(True)
    random_count_params = widget._collect_method_parameters("random")
    assert random_count_params["selection_mode"] == "count"
    assert random_count_params["count"] == widget._random_count.value()
    assert not widget._random_min_muon_muon.isEnabled()
    assert widget._random_count.isEnabled()

    assert (
        widget._method_combo.itemText(widget._method_combo.findData("near_element"))
        == "Attach muon to element"
    )

    widget._set_current_method("near_element")
    widget.set_host_structure(
        Structure(
            label="Host",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Si", "O"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        )
    )
    widget._near_element.setCurrentText("Si")
    near_params = widget._collect_method_parameters("near_element")
    assert near_params["element"] == "Si"
    assert near_params["strategy"] == "attached"
    assert "min_muon_muon" not in near_params
    assert "max_candidates_per_atom" not in near_params
    assert near_params["muons_per_atom"] == widget._near_muons_per_atom.value()
    assert near_params["bond_distance"] > 0.0

    assert [
        widget._near_element.itemText(index) for index in range(widget._near_element.count())
    ] == ["O", "Si"]

    widget._set_current_method("manual")
    widget._manual_coord_system.setCurrentText("fractional")
    widget._manual_x.setValue(0.2)
    manual_params = widget._collect_method_parameters("manual")
    assert manual_params["coord_system"] == "fractional"
    assert manual_params["x"] == 0.2

    widget._set_current_method("uep_clusters")
    assert widget._collect_method_parameters("uep_clusters") == {"selections": []}


def test_widget_manual_coordinate_labels_follow_coordinate_system(qapp) -> None:
    widget = MuonGenerationWidget()

    assert [
        widget._manual_x_label.text(),
        widget._manual_y_label.text(),
        widget._manual_z_label.text(),
    ] == [
        "fX",
        "fY",
        "fZ",
    ]

    widget._manual_coord_system.setCurrentText("cartesian")

    assert [
        widget._manual_x_label.text(),
        widget._manual_y_label.text(),
        widget._manual_z_label.text(),
    ] == [
        "X (Å)",
        "Y (Å)",
        "Z (Å)",
    ]

    widget._manual_coord_system.setCurrentText("fractional")

    assert [
        widget._manual_x_label.text(),
        widget._manual_y_label.text(),
        widget._manual_z_label.text(),
    ] == [
        "fX",
        "fY",
        "fZ",
    ]


def test_widget_manual_fractional_position_previews_in_viewer(qapp) -> None:
    widget = MuonGenerationWidget()
    widget.set_host_structure(
        Structure(
            label="Host",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
    )

    widget._set_current_method("manual")
    widget._manual_coord_system.setCurrentText("fractional")
    widget._manual_x.setValue(0.2)
    widget._manual_y.setValue(0.3)
    widget._manual_z.setValue(0.4)
    qapp.processEvents()

    assert widget._viewer._point_overlay_specs


def test_widget_selected_candidate_overlays_do_not_depend_on_generation_mode(qapp) -> None:
    widget = MuonGenerationWidget()
    widget.set_host_structure(
        Structure(
            label="Host",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
    )
    widget.set_sites(
        [
            {
                "id": "site-a",
                "label": "Site A",
                "method": "random",
                "status": "generated",
                "fractional": [0.1, 0.2, 0.3],
            }
        ]
    )
    widget._site_table.selectRow(0)
    qapp.processEvents()

    overlay_counts: list[int] = []
    for method in ("random", "near_element", "manual", "uep_clusters"):
        widget._set_current_method(method)
        qapp.processEvents()
        overlay_counts.append(len(widget._viewer._point_overlay_specs[0].positions))

    assert overlay_counts[0] == 1
    assert overlay_counts[1] == 1
    assert overlay_counts[2] >= 1
    assert overlay_counts[3] == 1


def test_widget_clicking_selected_candidate_row_drops_selection_and_overlay(qapp) -> None:
    widget = MuonGenerationWidget()
    widget.set_host_structure(
        Structure(
            label="Host",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
    )
    widget.set_sites(
        [
            {
                "id": "site-a",
                "label": "Site A",
                "method": "random",
                "status": "generated",
                "fractional": [0.1, 0.2, 0.3],
            }
        ]
    )
    widget._site_table.selectRow(0)
    qapp.processEvents()
    assert widget._viewer._point_overlay_specs
    (_structure, site) = widget._viewer.photo_scene().sources
    assert (site.kind, site.id) == ("muon_site", "site-a")
    assert widget._delete_btn.isEnabled()

    point = widget._site_table.visualItemRect(widget._site_table.item(0, 0)).center()
    event = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        QPointF(point),
        QPointF(point),
        QPointF(point),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )

    handled = widget.eventFilter(widget._site_table.viewport(), event)
    qapp.processEvents()

    assert handled is True
    assert not widget._site_table.selectedItems()
    assert not widget._viewer._point_overlay_specs
    assert not widget._delete_btn.isEnabled()


def test_widget_uep_cluster_rows_emit_selected_payload_and_preview(qapp) -> None:
    widget = MuonGenerationWidget()
    widget.set_host_structure(
        Structure(
            label="Host",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
    )
    row = {
        "source_key": "job:cluster:1:cluster:0",
        "source_job_label": "uep_row_1",
        "cluster_index": 1,
        "cluster_size": 2,
        "selection_kind": "cluster",
        "classification": "minimum",
        "classical_energy_ev": -0.7,
        "zero_point_energy_ev": 0.2,
        "total_energy_ev": -0.5,
        "fractional_position": [0.1, 0.2, 0.3],
        "cartesian_position": [0.5, 1.0, 1.5],
        "generation_method": "uep_cluster",
        "properties": {"cluster_index": 1},
    }

    widget.set_uep_cluster_sources([row])
    widget._set_current_method("uep_clusters")
    widget._uep_cluster_table.selectRow(0)
    qapp.processEvents()

    emitted: list[tuple[str, dict]] = []
    widget.generate_requested.connect(lambda method, payload: emitted.append((method, payload)))
    widget._emit_generate()

    assert widget._uep_cluster_table.rowCount() == 1
    assert widget._uep_cluster_table.columnCount() == 7
    assert [
        widget._uep_cluster_table.horizontalHeaderItem(column).text()
        for column in range(widget._uep_cluster_table.columnCount())
    ] == ["Source", "Site", "Size", "E (eV)", "fX", "fY", "fZ"]
    assert widget._uep_cluster_table.item(0, 3).text() == "-0.7"
    assert widget._uep_cluster_table.item(0, 6).text() == "0.3000"
    assert emitted[0][0] == "uep_clusters"
    assert emitted[0][1]["selections"][0]["source_key"] == "job:cluster:1:cluster:0"
    assert widget._viewer._point_overlay_specs


def test_widget_uep_cluster_rows_emit_all_selected_payloads(qapp) -> None:
    widget = MuonGenerationWidget()
    widget.set_host_structure(
        Structure(
            label="Host",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
    )
    rows = [
        {
            "source_key": f"job:cluster:{index}:cluster:{index - 1}",
            "source_job_label": "uep_row_1",
            "cluster_index": index,
            "cluster_size": index + 1,
            "selection_kind": "cluster",
            "classification": "minimum",
            "classical_energy_ev": -0.7 - index,
            "fractional_position": [0.1 * index, 0.2, 0.3],
            "cartesian_position": [0.5 * index, 1.0, 1.5],
            "generation_method": "uep_cluster",
            "properties": {"cluster_index": index},
        }
        for index in (1, 2)
    ]

    widget.set_uep_cluster_sources(rows)
    widget._set_current_method("uep_clusters")
    assert (
        widget._uep_cluster_table.selectionMode()
        == QAbstractItemView.SelectionMode.ExtendedSelection
    )
    for row in (0, 1):
        point = widget._uep_cluster_table.visualItemRect(
            widget._uep_cluster_table.item(row, 0)
        ).center()
        event = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(point),
            QPointF(point),
            QPointF(point),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        assert widget.eventFilter(widget._uep_cluster_table.viewport(), event) is True
    qapp.processEvents()

    emitted: list[tuple[str, dict]] = []
    widget.generate_requested.connect(lambda method, payload: emitted.append((method, payload)))
    widget._emit_generate()

    assert emitted[0][0] == "uep_clusters"
    assert [row["source_key"] for row in emitted[0][1]["selections"]] == [
        "job:cluster:1:cluster:0",
        "job:cluster:2:cluster:1",
    ]
    assert len(widget._viewer._point_overlay_specs[0].positions) == 2


def _host_a() -> Structure:
    return Structure(
        label="Host A",
        lattice_vectors=[[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]],
        species=["Si", "O"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
    )


def _host_b() -> Structure:
    return Structure(
        label="Host B",
        lattice_vectors=[[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )


def test_set_host_structure_skips_viewer_rebuild_when_unchanged(qapp, monkeypatch) -> None:
    widget = MuonGenerationWidget()
    calls: list[object] = []
    monkeypatch.setattr(widget._viewer, "set_structure", lambda structure: calls.append(structure))

    host = _host_a()
    widget.set_host_structure(host)
    assert len(calls) == 1

    # Same structure object on the next flush must not re-render the viewer.
    widget.set_host_structure(host)
    assert len(calls) == 1

    # A different structure id must re-render.
    widget.set_host_structure(_host_b())
    assert len(calls) == 2


def test_set_host_structure_none_transitions_render(qapp, monkeypatch) -> None:
    widget = MuonGenerationWidget()
    calls: list[object] = []
    monkeypatch.setattr(widget._viewer, "set_structure", lambda structure: calls.append(structure))

    host = _host_a()
    widget.set_host_structure(host)  # None -> structure
    widget.set_host_structure(None)  # structure -> None
    widget.set_host_structure(None)  # None -> None (skipped)
    widget.set_host_structure(host)  # None -> structure

    assert calls == [host, None, host]


def test_set_host_structure_rerenders_after_in_place_geometry_swap(qapp, monkeypatch) -> None:
    # Supercell asset structures keep their id but reassign the geometry lists
    # (see ProjectService). Reassigning species/positions must invalidate the guard.
    widget = MuonGenerationWidget()
    calls: list[object] = []
    monkeypatch.setattr(widget._viewer, "set_structure", lambda structure: calls.append(structure))

    host = _host_a()
    widget.set_host_structure(host)
    assert len(calls) == 1

    host.species = ["Si", "O", "H"]
    host.fractional_positions = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0.5, 0.5, 0.5]]
    widget.set_host_structure(host)
    assert len(calls) == 2


def test_set_host_structure_rerenders_after_in_place_element_mutation(qapp, monkeypatch) -> None:
    # Regression for the id()-recycling hazard: the fingerprint is content-based,
    # so mutating geometry *elements* while keeping the very same list objects
    # (identical identities) must still invalidate the guard and re-render.
    widget = MuonGenerationWidget()
    calls: list[object] = []
    monkeypatch.setattr(widget._viewer, "set_structure", lambda structure: calls.append(structure))

    host = _host_a()
    widget.set_host_structure(host)
    assert len(calls) == 1

    species_id = id(host.species)
    positions_id = id(host.fractional_positions)
    host.species[0] = "Fe"
    host.fractional_positions[1][0] = 0.9
    assert id(host.species) == species_id
    assert id(host.fractional_positions) == positions_id

    widget.set_host_structure(host)
    assert len(calls) == 2


def test_set_sites_skips_rebuild_when_rows_unchanged(qapp) -> None:
    widget = MuonGenerationWidget()
    rows = [
        {
            "id": "site-a",
            "label": "Site A",
            "method": "random",
            "status": "generated",
            "fractional": [0.1, 0.2, 0.3],
            "source_structure_id": "",
        }
    ]
    widget.set_sites(rows)
    assert widget._site_table.rowCount() == 1

    inserts: list[int] = []
    original_insert = widget._site_table.insertRow
    widget._site_table.insertRow = lambda row: (inserts.append(row), original_insert(row))[1]

    # Identical rows (fresh list, equal-by-value) must not rebuild the table.
    widget.set_sites([dict(rows[0])])
    assert inserts == []
    assert widget._site_table.rowCount() == 1

    # A changed row must rebuild.
    changed = [dict(rows[0])]
    changed[0]["status"] = "staged"
    widget.set_sites(changed)
    assert inserts != []


def test_set_sites_preserves_selection_across_unchanged_reflush(qapp) -> None:
    widget = MuonGenerationWidget()
    rows = [
        {
            "id": "site-a",
            "label": "A",
            "method": "random",
            "status": "generated",
            "fractional": [0.1, 0.2, 0.3],
        },
        {
            "id": "site-b",
            "label": "B",
            "method": "random",
            "status": "generated",
            "fractional": [0.4, 0.5, 0.6],
        },
    ]
    widget.set_sites(rows)
    widget.select_site_ids(["site-b"])
    assert widget._selected_site_ids() == ["site-b"]

    widget.set_sites([dict(row) for row in rows])
    # Unchanged reflush preserves the selection (rebuild would have cleared it).
    assert widget._selected_site_ids() == ["site-b"]


def test_set_uep_cluster_sources_skips_rebuild_when_unchanged(qapp) -> None:
    widget = MuonGenerationWidget()
    rows = [
        {
            "source_job_label": "job-1",
            "cluster_index": 0,
            "cluster_size": 3,
            "classification": "core",
            "classical_energy_ev": -1.0,
            "fractional_position": [0.1, 0.2, 0.3],
        }
    ]
    widget.set_uep_cluster_sources(rows)
    assert widget._uep_cluster_table.rowCount() == 1

    inserts: list[int] = []
    original_insert = widget._uep_cluster_table.insertRow
    widget._uep_cluster_table.insertRow = lambda row: (inserts.append(row), original_insert(row))[1]

    widget.set_uep_cluster_sources([dict(rows[0])])
    assert inserts == []

    changed = [dict(rows[0])]
    changed[0]["cluster_size"] = 5
    widget.set_uep_cluster_sources(changed)
    assert inserts != []


def test_theme_change_reapplies_stale_row_styling(qapp) -> None:
    widget = MuonGenerationWidget()
    widget.set_active_host(_host_a())
    widget.set_sites(
        [
            {
                "id": "site-a",
                "label": "Stale site",
                "method": "random",
                "status": "generated",
                "fractional": [0.1, 0.2, 0.3],
                "source_structure_id": "different-host-id",
            }
        ]
    )
    # The row is stale (source != active host), so label carries the marker.
    assert widget._site_table.item(0, 0).text().endswith(" (stale)")

    # A palette change must not crash and must keep stale styling applied even
    # though set_sites is now skipped for unchanged rows.
    widget.changeEvent(QEvent(QEvent.Type.PaletteChange))
    assert widget._site_table.item(0, 0).text().endswith(" (stale)")


_RUN_ROWS = [
    {"id": "a1", "label": "Attached-F Site 1", "method": "near_element", "status": "generated"},
    {"id": "r1", "label": "Random Site 1", "method": "random", "status": "generated"},
    {"id": "r2", "label": "Random Site 2", "method": "random", "status": "staged"},
]
_RUN_GROUPS = [
    {
        "key": "run-a",
        "title": "Attached to F, 1 start, 1 per atom, 1.0 Å from F, P4₂/mnm (16 ops)",
        "description": "MuFinder placed 1 initial muon position in CoF2.",
        "site_ids": ["a1"],
    },
    {
        "key": "run-r",
        "title": "Random, 2 starts, ≥ 1.79 Å apart, ≥ 1.0 Å from atoms, P4₂/mnm (16 ops)",
        "description": "MuFinder generated 2 initial muon positions at random in CoF2.",
        "site_ids": ["r1", "r2"],
    },
    {"key": "empty", "title": "Removed run", "description": "", "site_ids": ["gone"]},
]


def _grouped_widget() -> MuonGenerationWidget:
    widget = MuonGenerationWidget()
    widget.set_sites([dict(row) for row in _RUN_ROWS], groups=_RUN_GROUPS)
    return widget


def test_generated_sites_are_listed_under_one_header_row_per_run(qapp) -> None:
    widget = _grouped_widget()
    table = widget._site_table

    assert [table.item(row, 0).text() for row in range(table.rowCount())] == [
        _RUN_GROUPS[0]["title"],
        "Attached-F Site 1",
        _RUN_GROUPS[1]["title"],
        "Random Site 1",
        "Random Site 2",
    ]
    assert widget.run_header_titles() == [_RUN_GROUPS[0]["title"], _RUN_GROUPS[1]["title"]]
    assert table.columnSpan(0, 0) == table.columnCount()
    assert table.item(0, 0).toolTip() == _RUN_GROUPS[0]["description"]


def test_selecting_every_row_selects_the_starts_but_no_header(qapp) -> None:
    widget = _grouped_widget()

    widget._site_table.selectAll()
    qapp.processEvents()

    assert widget._selected_site_ids() == ["a1", "r1", "r2"]
    assert not widget._site_table.item(0, 0).isSelected()


def test_copy_description_puts_the_runs_methods_sentence_on_the_clipboard(
    qapp, monkeypatch
) -> None:
    menus = install_fake_menu(monkeypatch)
    monkeypatch.setattr(widget_module, "QMenu", menus)
    widget = _grouped_widget()
    widget.resize(700, 400)
    table = widget._site_table
    qapp.clipboard().clear()

    header = table.visualRect(table.model().index(2, 0)).center()
    table.customContextMenuRequested.emit(header)
    action = menus.instances[-1].action(widget_module.COPY_RUN_DESCRIPTION_TEXT)
    assert action is not None and action.enabled
    action.triggered.emit()

    assert qapp.clipboard().text() == _RUN_GROUPS[1]["description"]

    site_row = table.visualRect(table.model().index(3, 0)).center()
    table.customContextMenuRequested.emit(site_row)
    assert len(menus.instances) == 1


def test_rows_outside_every_group_follow_the_groups_without_a_header(qapp) -> None:
    widget = MuonGenerationWidget()
    widget.set_sites(
        [dict(row) for row in _RUN_ROWS], groups=[dict(_RUN_GROUPS[1], site_ids=["r1"])]
    )

    table = widget._site_table
    assert [table.item(row, 0).text() for row in range(table.rowCount())] == [
        _RUN_GROUPS[1]["title"],
        "Random Site 1",
        "Attached-F Site 1",
        "Random Site 2",
    ]


def test_method_combo_labels_uep_method_as_uep_sites(qapp) -> None:
    from mufinder.domain.models import GENERATION_METHOD_LABELS

    assert GENERATION_METHOD_LABELS["uep_clusters"] == "UEP sites"
    widget = MuonGenerationWidget()
    index = widget._method_combo.findData("uep_clusters")
    assert index >= 0
    assert widget._method_combo.itemText(index) == "UEP sites"
    widget.close()


def test_saved_uep_coordinate_warning_is_visible_and_clears(qapp) -> None:
    from mufinder.services.site_generation_service import UEP_COORDINATE_WARNING

    widget = MuonGenerationWidget()
    widget.set_sites(
        [
            {
                "id": "old-site",
                "label": "UEP Site 1",
                "method": "uep_cluster",
                "fractional": [0.2, 0.3, 0.4],
                "coordinate_warning": UEP_COORDINATE_WARNING,
            }
        ]
    )
    assert not widget._coordinate_warning.isHidden()
    assert widget._coordinate_warning.text() == UEP_COORDINATE_WARNING
    assert widget._site_table.item(0, 0).toolTip() == UEP_COORDINATE_WARNING
    widget.set_sites([])
    assert widget._coordinate_warning.isHidden()
    widget.close()


def test_the_page_names_no_host_and_marks_only_other_hosts_sites_stale(qapp) -> None:
    """The navigator names the active host; the page uses it only to mark stale rows."""

    widget = MuonGenerationWidget()
    host = _host_a()
    widget.set_active_host(host)
    widget.set_sites(
        [
            {
                "id": "own",
                "label": "Own site",
                "method": "random",
                "status": "generated",
                "fractional": [0.1, 0.2, 0.3],
                "source_structure_id": str(host.id),
            },
            {
                "id": "previous",
                "label": "Previous site",
                "method": "random",
                "status": "generated",
                "fractional": [0.3, 0.2, 0.1],
                "source_structure_id": "another-host-id",
            },
        ]
    )

    assert not [label for label in widget.findChildren(QLabel) if label.text().startswith("Using")]
    table = widget._site_table
    labels = [table.item(row, 0).text() for row in range(table.rowCount())]
    assert "Own site" in labels
    assert "Previous site (stale)" in labels


def test_widget_defaults_match_service_constants_and_advanced_disclosure(qapp) -> None:
    from mufinder.services.site_generation_service import (
        DEFAULT_MIN_MUON_ATOM_DISTANCE_ANG,
        DEFAULT_MUONS_PER_ATOM,
        DEFAULT_RANDOM_MAX_ATTEMPTS,
    )

    widget = MuonGenerationWidget()
    widget.show()
    qapp.processEvents()

    assert widget._near_muons_per_atom.value() == DEFAULT_MUONS_PER_ATOM == 1
    assert widget._near_min_muon_atom.value() == DEFAULT_MIN_MUON_ATOM_DISTANCE_ANG == 1.0
    assert widget._random_min_muon_atom.value() == DEFAULT_MIN_MUON_ATOM_DISTANCE_ANG == 1.0
    assert widget._random_max_attempts.value() == DEFAULT_RANDOM_MAX_ATTEMPTS == 20_000

    assert widget._random_advanced_toggle.objectName() == "sectionToggleButton"
    assert widget._random_advanced_toggle.text() == "Advanced"
    assert widget._random_advanced_toggle.accessibleName() == "Advanced random generation settings"
    assert not widget._random_advanced_toggle.isChecked()
    assert not widget._random_max_attempts.isVisibleTo(widget)
    collapsed_height = widget._param_stack.height()

    widget._random_advanced_toggle.click()
    qapp.processEvents()
    assert widget._random_advanced_toggle.isChecked()
    assert widget._random_max_attempts.isVisibleTo(widget)
    assert widget._param_stack.height() >= collapsed_height

    # Restoring a non-default max_attempts auto-expands Advanced; default collapses it.
    widget.set_form_state({"method": "random", "random": {"max_attempts": 5000}})
    qapp.processEvents()
    assert widget._random_advanced_toggle.isChecked()
    assert widget._random_max_attempts.isVisibleTo(widget)

    # Collapse manually, then switch to an empty project state: resets value & stays collapsed.
    widget._random_advanced_toggle.click()
    qapp.processEvents()
    assert not widget._random_advanced_toggle.isChecked()
    assert widget._random_max_attempts.value() == 5000

    widget.set_form_state({})
    qapp.processEvents()
    assert widget._random_max_attempts.value() == DEFAULT_RANDOM_MAX_ATTEMPTS == 20_000
    assert not widget._random_advanced_toggle.isChecked()
    assert not widget._random_max_attempts.isVisibleTo(widget)

    # Non-empty state that omits max_attempts also resets to the default and collapses Advanced.
    widget.set_form_state({"method": "random", "random": {"max_attempts": 7500}})
    assert widget._random_advanced_toggle.isChecked()
    widget.set_form_state({"method": "random", "random": {"count": 12}})
    qapp.processEvents()
    assert widget._random_max_attempts.value() == DEFAULT_RANDOM_MAX_ATTEMPTS == 20_000
    assert not widget._random_advanced_toggle.isChecked()
    assert not widget._random_max_attempts.isVisibleTo(widget)
    widget.close()


def test_widget_tables_expand_with_distribute_spare_column_width_and_format_labels(qapp) -> None:
    widget = MuonGenerationWidget()
    widget.resize(1160, 776)
    widget.show()
    widget.set_sites(
        [
            {
                "id": "s1",
                "label": "Random Site 1",
                "method": "random",
                "status": "generated",
                "fractional": [0.1234, 0.5678, 0.9012],
            },
            {
                "id": "s2",
                "label": "Attached-F Site 1",
                "method": "near_element",
                "status": "staged",
                "fractional": [0.2345, 0.3456, 0.4567],
            },
            {
                "id": "s3",
                "label": "Manual Site 1",
                "method": "manual",
                "status": "candidate",
                "fractional": [0.5, 0.5, 0.5],
            },
            {
                "id": "s4",
                "label": "UEP site 1",
                "method": "uep_cluster",
                "status": "generated",
                "fractional": [0.25, 0.25, 0.25],
            },
        ]
    )
    widget.set_uep_cluster_sources(
        [
            {
                "source_key": "job:cluster:1",
                "source_job_label": "uep_row_1",
                "cluster_index": 1,
                "cluster_size": 3,
                "classical_energy_ev": -0.75,
                "fractional_position": [0.1234, 0.5678, 0.9012],
            }
        ]
    )
    qapp.processEvents()

    assert [widget._site_table.item(r, 1).text() for r in range(4)] == [
        "Random",
        "Near element",
        "Manual",
        "UEP site",
    ]
    assert [widget._site_table.item(r, 2).text() for r in range(4)] == [
        "Generated",
        "Staged",
        "Generated",
        "Generated",
    ]
    site_total = sum(widget._site_table.columnWidth(c) for c in range(6))
    assert site_total >= widget._site_table.viewport().width() - 2
    for col in range(3, 6):
        assert widget._site_table.columnWidth(col) >= widget._site_table.sizeHintForColumn(col)

    widget._set_current_method("uep_clusters")
    qapp.processEvents()
    uep_total = sum(widget._uep_cluster_table.columnWidth(c) for c in range(7))
    assert uep_total >= widget._uep_cluster_table.viewport().width() - 2
    for col in range(4, 7):
        assert widget._uep_cluster_table.columnWidth(
            col
        ) >= widget._uep_cluster_table.sizeHintForColumn(col)
    widget.close()


def test_widget_delete_shortcuts_are_bound_on_site_table(qapp) -> None:
    from PySide6.QtTest import QTest

    widget = MuonGenerationWidget()
    widget.set_sites(
        [
            {
                "id": "site-a",
                "label": "Site A",
                "method": "random",
                "status": "generated",
                "fractional": [0.1, 0.2, 0.3],
            }
        ]
    )
    widget.show()
    widget.activateWindow()
    widget._site_table.selectRow(0)
    qapp.processEvents()

    assert widget._delete_shortcut.parent() is widget._site_table
    assert widget._backspace_shortcut.parent() is widget._site_table

    emitted: list[list[str]] = []
    widget.delete_candidates_requested.connect(lambda site_ids: emitted.append(list(site_ids)))

    # With focus on _site_table, both Delete and Backspace dispatch removal.
    widget._site_table.setFocus()
    qapp.processEvents()
    QTest.keyClick(widget._site_table, Qt.Key.Key_Delete)
    QTest.keyClick(widget._site_table, Qt.Key.Key_Backspace)
    qapp.processEvents()
    assert emitted == [["site-a"], ["site-a"]]

    # With focus on a coordinate field or Max attempts spinbox, neither key triggers table removal.
    emitted.clear()
    widget._random_min_muon_atom.setFocus()
    qapp.processEvents()
    QTest.keyClick(widget._random_min_muon_atom, Qt.Key.Key_Delete)
    QTest.keyClick(widget._random_min_muon_atom, Qt.Key.Key_Backspace)

    widget._random_advanced_toggle.setChecked(True)
    qapp.processEvents()
    widget._random_max_attempts.setFocus()
    qapp.processEvents()
    QTest.keyClick(widget._random_max_attempts, Qt.Key.Key_Delete)
    QTest.keyClick(widget._random_max_attempts, Qt.Key.Key_Backspace)
    qapp.processEvents()
    assert emitted == []
    widget.close()


def test_cluster_positions_guard_blocks_p1_host_before_opening_dialog(qapp, monkeypatch) -> None:
    widget = MuonGenerationWidget()
    p1_host = Structure(
        label="P1 host",
        lattice_vectors=[[6.0, 0.0, 0.0], [0.5, 6.2, 0.0], [0.2, 0.3, 6.5]],
        species=["Fe", "O", "F"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.21, 0.37, 0.53], [0.68, 0.14, 0.82]],
    )
    widget.set_host_structure(p1_host)
    widget.set_sites(
        [
            {
                "id": "site-a",
                "label": "Site A",
                "method": "random",
                "status": "generated",
                "fractional": [0.1, 0.2, 0.3],
            }
        ]
    )
    widget._site_table.selectRow(0)
    qapp.processEvents()

    infos: list[tuple[str, str]] = []
    monkeypatch.setattr(
        widget_module.QMessageBox,
        "information",
        lambda _parent, title, text: infos.append((title, text)),
    )
    opened: list[bool] = []
    monkeypatch.setattr(
        widget_module,
        "_ClusterPositionsDialog",
        lambda *_a, **_k: opened.append(True),
    )

    widget._open_cluster_positions_dialog()

    assert opened == []
    assert len(infos) == 1
    assert infos[0][0] == "Host has P1 symmetry"
    assert "P1" in infos[0][1]
    widget.close()


def test_cluster_positions_dialog_warns_live_for_tied_anchors_and_reuses_orbits(
    qapp, monkeypatch
) -> None:
    from tests.support.symmetry_hosts import cof2_host

    host = cof2_host()
    prepare_calls: list[int] = []
    tie_check_calls: list[list[float]] = []
    real_prepare = widget_module.prepare_cluster_orbits
    real_tie_check = widget_module.tied_cluster_orbits_for_anchor

    def _counting_prepare(*args, **kwargs):
        prepare_calls.append(1)
        return real_prepare(*args, **kwargs)

    def _counting_tie_check(*args, **kwargs):
        tie_check_calls.append(list(kwargs["anchor_frac"]))
        return real_tie_check(*args, **kwargs)

    monkeypatch.setattr(widget_module, "prepare_cluster_orbits", _counting_prepare)
    monkeypatch.setattr(widget_module, "tied_cluster_orbits_for_anchor", _counting_tie_check)

    dialog = _ClusterPositionsDialog(
        [
            {"label": "Random Site 1", "status": "generated", "fractional": [0.12, 0.23, 0.34]},
            {"label": "Random Site 2", "status": "generated", "fractional": [0.41, 0.08, 0.17]},
        ],
        host_structure=host,
    )
    dialog.show()
    qapp.processEvents()

    # Orbits were prepared once on open; default anchor (0, 0, 0) ties in CoF2.
    assert len(prepare_calls) == 1
    assert len(tie_check_calls) == 1
    assert dialog._tie_warning.isVisibleTo(dialog)
    assert dialog._tie_warning.objectName() == "warningText"
    assert dialog._tie_warning.accessibleName() == "Cluster anchor tie warning"
    assert dialog.height() >= dialog.sizeHint().height()
    assert dialog._anchor_source.height() >= dialog._anchor_source.sizeHint().height()
    assert dialog._anchor_x.height() >= dialog._anchor_x.sizeHint().height()
    assert dialog._anchor_y.height() >= dialog._anchor_y.sizeHint().height()
    assert dialog._anchor_z.height() >= dialog._anchor_z.sizeHint().height()
    assert "For this anchor" in dialog._tie_warning.text()
    assert "tied symmetry-equivalent copies" in dialog._tie_warning.text()
    assert "Move the anchor slightly" in dialog._tie_warning.text()

    # Choosing a site from the Anchor dropdown updates the warning ONCE (not 4 times) and never
    # recomputes symmetry orbits.
    tie_check_calls.clear()
    dialog._anchor_source.setCurrentIndex(1)
    qapp.processEvents()
    assert len(prepare_calls) == 1
    assert len(tie_check_calls) == 1
    assert not dialog._tie_warning.isVisibleTo(dialog)
    assert dialog._anchor_source.height() >= dialog._anchor_source.sizeHint().height()
    assert dialog._anchor_x.height() >= dialog._anchor_x.sizeHint().height()

    # Editing coordinates manually reuses precomputed orbits and restores the warning on a tie.
    dialog._anchor_source.setCurrentIndex(0)
    dialog._anchor_x.setValue(0.5)
    dialog._anchor_y.setValue(0.5)
    dialog._anchor_z.setValue(0.5)
    qapp.processEvents()
    assert len(prepare_calls) == 1
    assert dialog._tie_warning.isVisibleTo(dialog)
    assert dialog.height() >= dialog.sizeHint().height()
    assert dialog._anchor_source.height() >= dialog._anchor_source.sizeHint().height()
    assert dialog._anchor_x.height() >= dialog._anchor_x.sizeHint().height()
    dialog.close()


def test_cluster_positions_dialog_excludes_staged_sites_from_tie_warning(qapp) -> None:
    host = Structure(
        label="Simple cubic",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    # The staged site at [0.12, 0.23, 0.34] would tie at (0, 0, 0), whereas the movable
    # generated site at [0.5, 0.5, 0.5] has orbit size 1 and never ties.
    dialog = _ClusterPositionsDialog(
        [
            {"label": "Staged Site 1", "status": "staged", "fractional": [0.12, 0.23, 0.34]},
            {"label": "Fixed Site 1", "status": "generated", "fractional": [0.5, 0.5, 0.5]},
        ],
        host_structure=host,
    )
    dialog.show()
    qapp.processEvents()

    assert not dialog._tie_warning.isVisibleTo(dialog)
    # Staged site remains selectable as an anchor choice.
    assert [dialog._anchor_source.itemText(i) for i in range(dialog._anchor_source.count())] == [
        "Manual anchor",
        "Staged Site 1",
        "Fixed Site 1",
    ]
    dialog.close()


def test_cluster_positions_aborts_if_host_geometry_changes_while_dialog_is_open(
    qapp, monkeypatch
) -> None:
    from tests.support.symmetry_hosts import cof2_host

    widget = MuonGenerationWidget()
    host = cof2_host()
    widget.set_host_structure(host)
    widget.set_sites(
        [
            {
                "id": "site-a",
                "label": "Site A",
                "method": "random",
                "status": "generated",
                "fractional": [0.12, 0.23, 0.34],
            }
        ]
    )
    widget._site_table.selectRow(0)
    qapp.processEvents()

    class MutatingDialog:
        def __init__(self, _rows, _parent=None, *, host_structure=None) -> None:
            self._host = host_structure

        def exec(self):
            # Simulate an in-place relaxed-host refresh while the dialog is open.
            self._host.lattice_vectors = [
                [5.1, 0.0, 0.0],
                [0.0, 5.1, 0.0],
                [0.0, 0.0, 3.3],
            ]
            return QDialog.DialogCode.Accepted

        def anchor_fractional(self):
            return [0.11, 0.24, 0.33]

    infos: list[tuple[str, str]] = []
    monkeypatch.setattr(widget_module, "_ClusterPositionsDialog", MutatingDialog)
    monkeypatch.setattr(
        widget_module.QMessageBox,
        "information",
        lambda _parent, title, text: infos.append((title, text)),
    )
    emitted: list[dict] = []
    widget.cluster_positions_requested.connect(lambda payload: emitted.append(dict(payload)))

    widget._open_cluster_positions_dialog()

    assert emitted == []
    assert len(infos) == 1
    assert infos[0][0] == "Host structure changed"
    assert "Reopen Cluster positions…" in infos[0][1]
    widget.close()


def test_widget_state_column_formats_charge_qualified_staged_states(qapp) -> None:
    widget = MuonGenerationWidget()
    widget.set_sites(
        [
            {
                "id": "s-gen",
                "label": "Site 1",
                "method": "random",
                "status": "generated",
                "staged_charge_states": (),
                "fractional": [0.1, 0.2, 0.3],
            },
            {
                "id": "s-pos",
                "label": "Site 2",
                "method": "random",
                "status": "staged",
                "staged_charge_states": ("positive_muon",),
                "fractional": [0.2, 0.2, 0.3],
            },
            {
                "id": "s-mu",
                "label": "Site 3",
                "method": "random",
                "status": "staged",
                "staged_charge_states": ("muonium",),
                "fractional": [0.3, 0.2, 0.3],
            },
            {
                "id": "s-both",
                "label": "Site 4",
                "method": "random",
                "status": "staged",
                "staged_charge_states": ("muonium", "positive_muon"),
                "fractional": [0.4, 0.2, 0.3],
            },
            {
                "id": "s-fallback",
                "label": "Site 5",
                "method": "random",
                "status": "staged",
                "staged_charge_states": (),
                "fractional": [0.5, 0.2, 0.3],
            },
            {
                "id": "s-relaxed",
                "label": "Site 6",
                "method": "random",
                "status": "relaxed",
                "staged_charge_states": ("positive_muon",),
                "fractional": [0.6, 0.2, 0.3],
            },
        ]
    )

    states = [widget._site_table.item(row, 2).text() for row in range(6)]
    assert states == [
        "Generated",
        "Staged (μ⁺)",
        "Staged (Mu)",
        "Staged (μ⁺, Mu)",
        "Staged",
        "Relaxed",
    ]
    widget.close()


def test_widget_create_jobs_button_is_selection_aware_and_targets_unstaged_active_host_starts(
    qapp,
) -> None:
    host_a = Structure(
        label="Host A",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    host_b = Structure(
        label="Host B",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    widget = MuonGenerationWidget()
    widget.set_active_host(host_a)
    widget.set_host_structure(host_a)
    assert widget._create_jobs_btn.text() == "Create relaxation jobs…"
    assert widget._create_jobs_btn.accessibleName() == "Create relaxation jobs…"
    assert not widget._create_jobs_btn.isEnabled()

    widget.set_sites(
        [
            {
                "id": "unstaged-a1",
                "label": "Site A1",
                "method": "random",
                "status": "generated",
                "staged_charge_states": (),
                "fractional": [0.1, 0.2, 0.3],
                "source_structure_id": str(host_a.id),
            },
            {
                "id": "staged-a2",
                "label": "Site A2",
                "method": "random",
                "status": "staged",
                "staged_charge_states": ("positive_muon",),
                "fractional": [0.2, 0.2, 0.3],
                "source_structure_id": str(host_a.id),
            },
            {
                "id": "unstaged-b1",
                "label": "Site B1",
                "method": "random",
                "status": "generated",
                "staged_charge_states": (),
                "fractional": [0.3, 0.2, 0.3],
                "source_structure_id": str(host_b.id),
            },
            {
                "id": "unstaged-a3",
                "label": "Site A3",
                "method": "manual",
                "status": "generated",
                "staged_charge_states": (),
                "fractional": [0.4, 0.2, 0.3],
                "source_structure_id": str(host_a.id),
            },
        ]
    )

    # No rows selected -> enabled as "Create relaxation jobs…", emitting only active-host unstaged rows.
    assert widget._create_jobs_btn.text() == "Create relaxation jobs…"
    assert widget._create_jobs_btn.accessibleName() == "Create relaxation jobs…"
    assert widget._create_jobs_btn.isEnabled()
    emitted: list[list[str]] = []
    widget.create_jobs_requested.connect(lambda site_ids: emitted.append(list(site_ids)))

    widget._create_jobs_btn.click()
    assert emitted == [["unstaged-a1", "unstaged-a3"]]

    # Selecting the already-staged row switches to "Create jobs from selected…" and emits that selection.
    widget._site_table.selectRow(1)
    qapp.processEvents()
    assert widget._create_jobs_btn.text() == "Create jobs from selected…"
    assert widget._create_jobs_btn.accessibleName() == "Create jobs from selected…"
    assert widget._create_jobs_btn.isEnabled()
    widget._create_jobs_btn.click()
    assert emitted[-1] == ["staged-a2"]

    # Clearing selection returns to "Create relaxation jobs…".
    widget._clear_site_selection()
    assert widget._create_jobs_btn.text() == "Create relaxation jobs…"
    assert widget._create_jobs_btn.isEnabled()

    # Busy generation disables staging; re-enabling restores unstaged-all availability.
    widget.set_generation_controls_enabled(False)
    assert not widget._create_jobs_btn.isEnabled()
    widget.set_generation_controls_enabled(True)
    assert widget._create_jobs_btn.isEnabled()

    # When every active-host start is already staged and nothing is selected, button disables with clear tooltip.
    widget.set_sites(
        [
            {
                "id": "staged-a2",
                "label": "Site A2",
                "method": "random",
                "status": "staged",
                "staged_charge_states": ("positive_muon",),
                "fractional": [0.2, 0.2, 0.3],
                "source_structure_id": str(host_a.id),
            }
        ]
    )
    assert widget._create_jobs_btn.text() == "Create relaxation jobs…"
    assert not widget._create_jobs_btn.isEnabled()
    assert "already staged" in widget._create_jobs_btn.toolTip().lower()
    widget.close()


def test_widget_bulk_staging_excludes_starts_without_matching_host_id(qapp) -> None:
    host_a = Structure(
        label="Host A",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    widget = MuonGenerationWidget()
    widget.set_active_host(host_a)
    widget.set_host_structure(host_a)
    widget.set_sites(
        [
            {
                "id": "valid-a",
                "label": "Valid A",
                "method": "random",
                "status": "generated",
                "staged_charge_states": (),
                "fractional": [0.1, 0.2, 0.3],
                "source_structure_id": str(host_a.id),
            },
            {
                "id": "missing-host",
                "label": "Missing Host",
                "method": "manual",
                "status": "generated",
                "staged_charge_states": (),
                "fractional": [0.4, 0.5, 0.6],
                "source_structure_id": "",
            },
            {
                "id": "none-host",
                "label": "None Host",
                "method": "manual",
                "status": "generated",
                "staged_charge_states": (),
                "fractional": [0.7, 0.8, 0.9],
                "source_structure_id": None,
            },
        ]
    )

    emitted: list[list[str]] = []
    widget.create_jobs_requested.connect(lambda site_ids: emitted.append(list(site_ids)))

    assert widget._create_jobs_btn.text() == "Create relaxation jobs…"
    assert widget._create_jobs_btn.isEnabled()
    widget._create_jobs_btn.click()

    assert emitted == [["valid-a"]]

    # If only unhosted starts remain, bulk staging is disabled.
    widget.set_sites(
        [
            {
                "id": "none-host",
                "label": "None Host",
                "method": "manual",
                "status": "generated",
                "staged_charge_states": (),
                "fractional": [0.7, 0.8, 0.9],
                "source_structure_id": None,
            }
        ]
    )
    assert not widget._create_jobs_btn.isEnabled()
    widget.close()


def test_widget_bulk_staging_disabled_without_active_host(qapp) -> None:
    widget = MuonGenerationWidget()
    widget.set_sites(
        [
            {
                "id": "site-1",
                "label": "Site 1",
                "method": "random",
                "status": "generated",
                "staged_charge_states": (),
                "fractional": [0.1, 0.2, 0.3],
                "source_structure_id": "some-host-id",
            }
        ]
    )
    assert widget._host_structure is None
    assert widget._active_host is None
    assert widget._create_jobs_btn.text() == "Create relaxation jobs…"
    assert not widget._create_jobs_btn.isEnabled()
    widget.close()


def test_selecting_a_site_off_the_zoomed_view_fits_the_host_again(qapp) -> None:
    widget = MuonGenerationWidget()
    widget.show()
    widget.set_host_structure(host_structure(lattice=10.0))
    widget.set_sites(
        [
            {
                "id": "a",
                "label": "Site A",
                "method": "random",
                "status": "generated",
                "fractional": [0.5, 0.5, 0.5],
            },
            {
                "id": "b",
                "label": "Site B",
                "method": "random",
                "status": "generated",
                "fractional": [0.52, 0.5, 0.5],
            },
            {
                "id": "c",
                "label": "Site C",
                "method": "random",
                "status": "generated",
                "fractional": [0.95, 0.95, 0.95],
            },
        ]
    )
    qapp.processEvents()
    viewer = widget._viewer
    widget._site_table.selectRow(0)
    qapp.processEvents()
    camera = viewer._canvas.plotter.camera
    fitted = camera.parallel_scale
    # Zoom right in on site A, at the cell's centre.
    camera.parallel_scale = 0.2 * fitted
    viewer._poll_pyvista_camera()

    widget._site_table.selectRow(1)  # next to A: the zoom stays
    qapp.processEvents()
    assert camera.parallel_scale == pytest.approx(0.2 * fitted)

    widget._site_table.selectRow(2)  # in the far corner: the host is fitted again
    qapp.processEvents()
    assert camera.parallel_scale > 0.9 * fitted
    assert viewer._points_on_canvas([[9.5, 9.5, 9.5]])
    widget.close()


def test_retyping_a_manual_coordinate_refits_only_once_it_is_entered(qapp) -> None:
    from PySide6.QtTest import QTest

    widget = MuonGenerationWidget()
    widget.show()
    widget.set_host_structure(host_structure(lattice=10.0))
    widget._set_current_method("manual")
    widget._manual_coord_system.setCurrentText("fractional")
    for edit, value in ((widget._manual_x, 0.3), (widget._manual_y, 0.5), (widget._manual_z, 0.5)):
        edit.setValue(value)
        edit.editingFinished.emit()
    qapp.processEvents()
    viewer = widget._viewer
    camera = viewer._canvas.plotter.camera
    fitted = camera.parallel_scale
    # Zoom right in on the marker at x = 3 Å.
    offset = np.asarray(camera.position, dtype=float) - np.asarray(camera.focal_point, dtype=float)
    camera.focal_point = (3.0, 5.0, 5.0)
    camera.position = tuple(np.array([3.0, 5.0, 5.0]) + offset)
    camera.parallel_scale = 0.2 * fitted
    viewer._poll_pyvista_camera()
    zoomed = camera.parallel_scale

    # Retype x as 0.29: the marker follows each keystroke, through x = 0 Å off the
    # zoomed view, and the camera stays.
    widget._manual_x.setFocus()
    widget._manual_x.selectAll()
    QTest.keyClicks(widget._manual_x, "0")
    qapp.processEvents()
    assert viewer._point_overlay_specs[0].positions[0][0] == pytest.approx(0.0)
    assert camera.parallel_scale == pytest.approx(zoomed)
    QTest.keyClicks(widget._manual_x, ".29")
    QTest.keyClick(widget._manual_x, Qt.Key.Key_Return)
    qapp.processEvents()
    assert viewer._point_overlay_specs[0].positions[0][0] == pytest.approx(2.9)
    assert camera.parallel_scale == pytest.approx(zoomed)

    # A coordinate entered off the view refits the host.
    widget._manual_x.selectAll()
    QTest.keyClicks(widget._manual_x, "0.95")
    QTest.keyClick(widget._manual_x, Qt.Key.Key_Return)
    qapp.processEvents()
    assert camera.parallel_scale > 0.9 * fitted
    widget.close()
