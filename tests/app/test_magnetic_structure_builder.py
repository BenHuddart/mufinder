"""Tests for the Magnetic Structure Builder editor panel."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QItemSelectionModel, QPoint, Qt
from PySide6.QtGui import QColor, QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog, QMenu

import mufinder.app.magnetic_structure_builder as magnetic_structure_builder_module
from mufinder.app import theme as theme_module
from mufinder.app import workflow_table_utils
from mufinder.app.magnetic_component_dialogs import MagneticComponentDialog, QBasisDialog
from mufinder.app.magnetic_structure_builder import MagneticStructureBuilderPanel
from mufinder.app.magnetic_texture_dialog import MagneticTextureDialog
from mufinder.domain.models import Structure
from mufinder.science.magnetic_structure import (
    AtomSelector,
    ComplexVector,
    FourierTerm,
    MagneticComponent,
    MagneticStructureError,
    MagneticStructureModel,
    magnetic_model_from_host_spins,
)
from mufinder.services.project_service import ProjectService
from tests.support.magnetic_field_sites import feo_host_structure
from tests.support.magnetic_fields import select_combo_data, two_row_helix_model, z_moment_component
from tests.support.viewer_camera import camera_direction, turn_and_zoom


def _builder_with_components(
    tmp_path, *components: MagneticComponent
) -> MagneticStructureBuilderPanel:
    service = ProjectService()
    document = service.create_project(tmp_path / "magnetic-builder.mufinder", "Magnetic Builder")
    service.add_structure(document, feo_host_structure())
    panel = MagneticStructureBuilderPanel()
    panel.set_document(document)
    panel._set_model(MagneticStructureModel(components=components))
    return panel


def _builder_labels(panel: MagneticStructureBuilderPanel) -> list[str]:
    return [
        panel._component_table.item(row, 1).text()
        for row in range(panel._component_table.rowCount())
    ]


def _select_builder_rows(panel: MagneticStructureBuilderPanel, *rows: int) -> None:
    table = panel._component_table
    table.clearSelection()
    for row in rows:
        table.selectionModel().select(
            table.model().index(row, 0),
            QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
        )


def _q_component(
    component_id: str, label: str, q_coeff, kind: str = "spin_density_wave", **kwargs
) -> MagneticComponent:
    return MagneticComponent(
        component_id=component_id,
        label=label,
        kind=kind,
        selector=AtomSelector.indices([0]),
        terms=(FourierTerm(q_coeff, ComplexVector.from_vector([0.0, 0.0, 1.0])),),
        **kwargs,
    )


def _builder_with_q_basis(
    tmp_path, q_basis, *components: MagneticComponent
) -> MagneticStructureBuilderPanel:
    panel = _builder_with_components(tmp_path)
    panel._set_model(MagneticStructureModel(q_basis_rlu=q_basis, components=components))
    return panel


def _close_panel(panel: MagneticStructureBuilderPanel) -> None:
    panel.viewer().shutdown()
    panel.close()


def test_builder_panel_loads_document_host_spins_and_hides_row_numbers(qapp, tmp_path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "magnetic.mufinder", "Magnetic")
    service.add_structure(document, feo_host_structure())

    panel = MagneticStructureBuilderPanel()
    try:
        panel.set_document(document)

        assert panel._component_table.rowCount() == 2
        assert panel._component_table.columnCount() == 6
        assert not panel._component_table.verticalHeader().isVisible()
        assert panel._preview_status.text() == "Preview: full magnetic structure (1×1×1)"
        assert panel._classification.text() == "Structure type: commensurate"
        assert panel._viewer._spins is not None
        assert panel._viewer._spins.shape == (2, 3)
        assert len(panel.model().components) == 2
        # Legacy host-spin components display concise human-readable Apply to & Moment labels.
        assert [panel._component_table.item(row, 2).text() for row in range(2)] == ["Moment"] * 2
        assert panel._component_table.item(0, 3).text() == "Atom 1 (Fe)"
        assert "at (0, 0, 0)" in panel._component_table.item(0, 3).toolTip()
        assert panel._component_table.item(0, 5).text() == "1 μB along +c"
        assert "[0, 0, 1] μB" in panel._component_table.item(0, 5).toolTip()
    finally:
        _close_panel(panel)


def test_builder_panel_toolbar_uses_direct_buttons_with_no_menu_or_move_buttons(
    qapp, tmp_path
) -> None:
    panel = _builder_with_components(tmp_path)
    try:
        assert panel.findChildren(QMenu) == []
        assert panel._add_component_button.text() == "Add component…"
        assert panel._add_texture_button.text() == "Add texture…"
        assert panel._edit_button.text() == "Edit…"
        assert panel._duplicate_button.text() == "Duplicate"
        assert panel._remove_button.text() == "Remove"
        assert not hasattr(panel, "_move_up_button")
        assert not hasattr(panel, "_move_down_button")
        assert not hasattr(panel, "_build_from_host_action")
        assert not hasattr(panel, "_checklist_group")

        panel.set_context(None, None)
        assert not panel._add_component_button.isEnabled()
        assert not panel._add_texture_button.isEnabled()
        assert not panel._edit_q_basis_button.isEnabled()
    finally:
        _close_panel(panel)


def test_builder_panel_preview_reports_an_invalid_model(qapp, tmp_path, monkeypatch) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "magnetic-invalid.mufinder", "Magnetic")
    service.add_structure(document, feo_host_structure())
    panel = MagneticStructureBuilderPanel()
    try:

        def _invalid(*_args, **_kwargs):
            raise MagneticStructureError("atom selector contains an out-of-range index")

        monkeypatch.setattr(magnetic_structure_builder_module, "moments_in_supercell", _invalid)
        panel.set_document(document)

        assert panel._preview_status.text() == (
            "Preview unavailable: atom selector contains an out-of-range index"
        )
        assert panel._classification.text() == "Structure type: -"
    finally:
        _close_panel(panel)


def test_builder_panel_delete_and_backspace_remove_components(qapp, tmp_path) -> None:
    panel = _builder_with_components(
        tmp_path,
        z_moment_component("one", "One", 0),
        z_moment_component("two", "Two", 1),
    )
    try:
        panel._component_table.selectRow(0)
        event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier)
        panel._component_table.eventFilter(panel._component_table.viewport(), event)
        assert panel._component_table.rowCount() == 1

        panel._component_table.selectRow(0)
        event = QKeyEvent(
            QEvent.Type.KeyPress, Qt.Key.Key_Backspace, Qt.KeyboardModifier.NoModifier
        )
        panel._component_table.eventFilter(panel._component_table.viewport(), event)
        assert panel._component_table.rowCount() == 0
    finally:
        _close_panel(panel)


def test_builder_panel_label_column_is_editable_and_non_label_double_click_edits(
    qapp, tmp_path, monkeypatch
) -> None:
    panel = _builder_with_components(tmp_path, z_moment_component("one", "One", 0))
    try:
        label_item = panel._component_table.item(0, 1)
        type_item = panel._component_table.item(0, 2)
        assert label_item.flags() & Qt.ItemFlag.ItemIsEditable
        assert not type_item.flags() & Qt.ItemFlag.ItemIsEditable

        label_item.setText("Renamed")
        assert panel.model().components[0].label == "Renamed"
        assert panel._component_table.item(0, 1).text() == "Renamed"

        opened: list[str] = []
        monkeypatch.setattr(panel, "_edit_selected_component", lambda: opened.append("edit"))

        # Double-clicking Enabled or Component does not trigger Edit….
        panel._component_table.cellDoubleClicked.emit(0, panel._ENABLED_COLUMN)
        panel._component_table.cellDoubleClicked.emit(0, panel._LABEL_COLUMN)
        assert opened == []

        # Double-clicking Type, Apply to, q or Moment opens Edit… for that row.
        for col in (
            panel._TYPE_COLUMN,
            panel._APPLY_TO_COLUMN,
            panel._Q_COLUMN,
            panel._MOMENT_COLUMN,
        ):
            panel._component_table.clearSelection()
            panel._component_table.cellDoubleClicked.emit(0, col)
            assert panel._selected_component_ids() == ("one",)
        assert len(opened) == 4
    finally:
        _close_panel(panel)


def test_builder_panel_keeps_the_view_while_only_the_moments_change(qapp, tmp_path) -> None:
    panel = _builder_with_components(
        tmp_path, z_moment_component("one", "One", 0), z_moment_component("two", "Two", 1)
    )
    try:
        panel.show()
        viewer = panel._viewer
        table = panel._component_table
        viewer.select_atoms([1])
        direction = turn_and_zoom(viewer)
        camera = viewer._canvas.plotter.camera
        zoomed = camera.parallel_scale
        actor = viewer._pyvista_atom_actor

        for change in (
            lambda: table.selectRow(1),
            table.clearSelection,
            lambda: table.item(1, 0).setCheckState(Qt.CheckState.Unchecked),
            lambda: table.item(1, 0).setCheckState(Qt.CheckState.Checked),
            lambda: table.item(0, 1).setText("Renamed"),
        ):
            change()
            assert viewer._pyvista_atom_actor is actor  # the atoms were not rebuilt
            assert camera_direction(viewer) == pytest.approx(direction, abs=1e-6)
            assert camera.parallel_scale == pytest.approx(zoomed)
            assert viewer.selected_atom_indices() == (1,)
        assert np.count_nonzero(np.linalg.norm(viewer._spins, axis=1)) == 2

        # Another model on the same host: the view stays, the last model's atoms do not.
        panel.set_context(panel._host_structure, panel.model())
        assert viewer._pyvista_atom_actor is actor
        assert viewer.selected_atom_indices() == ()
        panel.set_context(panel._host_structure, panel.model())  # with no atom selected
        assert viewer._pyvista_atom_actor is actor

        # More cells: the angle stays and the whole block is framed.
        panel._repeat_a.setValue(2)
        assert len(viewer._atoms) == 2 * len(panel._host_structure.species)
        assert camera_direction(viewer) == pytest.approx(direction, abs=1e-6)
        assert camera.parallel_scale > zoomed
    finally:
        _close_panel(panel)


@pytest.mark.parametrize(
    ("dialog_name", "add"),
    [("MagneticComponentDialog", "_add_component"), ("MagneticTextureDialog", "_add_texture")],
)
def test_builder_panel_adding_a_component_uses_up_the_selected_atoms(
    qapp, tmp_path, monkeypatch, dialog_name, add
) -> None:
    from mufinder.app import magnetic_structure_builder

    panel = _builder_with_components(tmp_path)
    try:
        monkeypatch.setattr(
            getattr(magnetic_structure_builder, dialog_name),
            "exec",
            lambda _dialog: QDialog.DialogCode.Accepted,
        )
        panel._viewer.select_atoms([1])

        getattr(panel, add)()
        getattr(panel, add)()

        first, second = (component.selector for component in panel.model().components)
        assert first == AtomSelector.indices([1])
        assert second.kind == "species"
    finally:
        _close_panel(panel)


def test_builder_panel_enabled_column_toggles_components(qapp, tmp_path) -> None:
    panel = _builder_with_components(
        tmp_path, z_moment_component("one", "One", 0), z_moment_component("two", "Two", 1)
    )
    try:
        table = panel._component_table
        enabled_item = table.item(1, 0)

        assert table.horizontalHeaderItem(0).text() == "Enabled"
        assert enabled_item.flags() & Qt.ItemFlag.ItemIsUserCheckable
        assert not enabled_item.flags() & Qt.ItemFlag.ItemIsEditable
        assert enabled_item.checkState() == Qt.CheckState.Checked
        assert panel._viewer._spins is not None
        assert np.count_nonzero(np.linalg.norm(panel._viewer._spins, axis=1)) == 2

        enabled_item.setCheckState(Qt.CheckState.Unchecked)

        assert [component.enabled for component in panel.model().components] == [True, False]
        assert table.rowCount() == 2
        assert "Disabled" in enabled_item.toolTip()
        assert table.item(1, 1).foreground().color() == QColor(
            theme_module.current_palette().text_muted
        )
        assert panel._preview_status.text() == "Preview: full magnetic structure (1×1×1)"
        assert np.count_nonzero(np.linalg.norm(panel._viewer._spins, axis=1)) == 1

        table.selectRow(1)
        assert panel._preview_status.text() == "Preview: the selected components are disabled"
        assert panel._viewer._spins is None
        assert panel._classification.text() == "Structure type: commensurate"

        table.clearSelection()
        table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
        assert panel._preview_status.text() == "Preview: every component is disabled"
        assert panel._classification.text() == "Structure type: -"
        assert panel._viewer._spins is None

        table.item(1, 0).setCheckState(Qt.CheckState.Checked)
        assert [component.enabled for component in panel.model().components] == [False, True]
        assert not table.item(1, 1).data(Qt.ItemDataRole.ForegroundRole)
        assert panel._preview_status.text() == "Preview: full magnetic structure (1×1×1)"
    finally:
        _close_panel(panel)


def test_builder_panel_loads_disabled_components_unchecked(qapp, tmp_path) -> None:
    disabled = replace(z_moment_component("two", "Two", 1), enabled=False)
    panel = _builder_with_components(tmp_path, z_moment_component("one", "One", 0), disabled)
    try:
        assert panel._component_table.item(0, 0).checkState() == Qt.CheckState.Checked
        assert panel._component_table.item(1, 0).checkState() == Qt.CheckState.Unchecked
    finally:
        _close_panel(panel)


def test_builder_panel_preview_filter_hint_and_empty_space_click_clear(qapp, tmp_path) -> None:
    panel = _builder_with_components(
        tmp_path, z_moment_component("one", "One", 0), z_moment_component("two", "Two", 1)
    )
    panel.resize(760, 720)
    panel._splitter.setSizes([360, 360])
    panel.show()
    qapp.processEvents()
    try:
        assert not panel._preview_filter_strip.isVisibleTo(panel)
        assert not panel._show_all_preview_button.isVisibleTo(panel)
        assert panel._show_all_preview_button.accessibleName() == "Show all components in preview"

        _select_builder_rows(panel, 0)
        qapp.processEvents()
        assert panel._preview_filter_strip.isVisibleTo(panel)
        assert panel._show_all_preview_button.isVisibleTo(panel)
        assert panel._preview_filter_hint.text() == "Previewing 1 selected component"

        _select_builder_rows(panel, 0, 1)
        qapp.processEvents()
        assert panel._preview_filter_hint.text() == "Previewing 2 selected components"

        # Clicking Show all clears selection even when the table has no empty space.
        panel._show_all_preview_button.click()
        qapp.processEvents()
        assert panel._selected_component_ids() == ()
        assert not panel._preview_filter_strip.isVisibleTo(panel)
        assert panel._preview_status.text() == "Preview: full magnetic structure (1×1×1)"

        # Clicking empty viewport space below the last row also clears selection and hides the bar.
        _select_builder_rows(panel, 0)
        qapp.processEvents()
        assert panel._preview_filter_strip.isVisibleTo(panel)
        table = panel._component_table
        viewport = table.viewport()
        last_row_rect = table.visualRect(table.model().index(table.rowCount() - 1, 0))
        empty_pos = QPoint(viewport.width() // 2, last_row_rect.bottom() + 8)
        assert empty_pos.y() < viewport.height()
        assert not table.indexAt(empty_pos).isValid()
        QTest.mouseClick(
            viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, empty_pos
        )
        qapp.processEvents()
        assert panel._selected_component_ids() == ()
        assert not panel._preview_filter_strip.isVisibleTo(panel)
        assert panel._preview_status.text() == "Preview: full magnetic structure (1×1×1)"
    finally:
        _close_panel(panel)


def test_builder_panel_populates_out_of_range_indices_component_without_raising(
    qapp, tmp_path
) -> None:
    out_of_range = z_moment_component("stale", "Stale", 999)
    panel = _builder_with_components(tmp_path, out_of_range)
    try:
        assert panel._component_table.rowCount() == 1
        assert panel._component_table.item(0, 3).text() == "Atom 1000"
        assert panel._component_table.item(0, 5).text() == "1 μB along +c"
    finally:
        _close_panel(panel)


def test_builder_panel_duplicates_selected_components(qapp, tmp_path) -> None:
    panel = _builder_with_components(
        tmp_path,
        z_moment_component("one", "One", 0),
        replace(z_moment_component("two", "Two", 1), enabled=False),
    )
    try:
        assert not panel._duplicate_button.isEnabled()

        _select_builder_rows(panel, 0, 1)
        assert panel._duplicate_button.isEnabled()
        panel._duplicate_button.click()

        components = panel.model().components
        assert _builder_labels(panel) == ["One", "One (copy)", "Two", "Two (copy)"]
        assert components[1].component_id not in {"one", "two"}
        assert components[1].terms == components[0].terms
        assert [component.enabled for component in components] == [True, True, False, False]
        assert panel._component_table.item(3, 0).checkState() == Qt.CheckState.Unchecked
        assert panel._selected_component_ids() == (
            components[1].component_id,
            components[3].component_id,
        )
        assert panel._preview_status.text() == "Preview: selected components (1×1×1)"
    finally:
        _close_panel(panel)


def test_builder_panel_remove_asks_for_confirmation(
    qapp, tmp_path, monkeypatch, confirmed_destructive_actions
) -> None:
    panel = _builder_with_components(
        tmp_path, z_moment_component("one", "One", 0), z_moment_component("two", "Two", 1)
    )
    try:
        _select_builder_rows(panel, 0, 1)
        panel._remove_button.click()
        assert confirmed_destructive_actions[-1]["text"] == "Remove 2 components?"
        assert panel._component_table.rowCount() == 0

        panel._set_model(MagneticStructureModel(components=(z_moment_component("one", "One", 0),)))
        monkeypatch.setattr(
            workflow_table_utils, "confirm_destructive", lambda *_args, **_kwargs: False
        )
        panel._component_table.selectRow(0)
        for key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            event = QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier)
            panel._component_table.eventFilter(panel._component_table.viewport(), event)
        panel._remove_button.click()
        assert _builder_labels(panel) == ["One"]
    finally:
        _close_panel(panel)


def test_builder_panel_edits_selected_component(qapp, tmp_path, monkeypatch) -> None:
    original = MagneticComponent(
        component_id="one",
        label="One",
        kind="collinear",
        selector=AtomSelector.indices([0]),
        terms=(
            FourierTerm(
                q_coeff=(1.0, 0.0, 0.0),
                coefficient=ComplexVector.from_vector([0.0, 0.0, 1.0]),
            ),
        ),
    )
    replacement = MagneticComponent(
        component_id="one",
        label="Edited",
        kind="spin_density_wave",
        selector=AtomSelector.indices([0]),
        terms=(
            FourierTerm(
                q_coeff=(1.0, 0.0, 0.0),
                coefficient=ComplexVector.from_vector([0.0, 1.0, 0.0]),
            ),
        ),
    )

    class _Dialog:
        def __init__(self, *args, **kwargs):
            assert kwargs["component"] == original
            assert kwargs["q_vector"] == (0.0, 0.0, 0.5)

        def exec(self):
            return QDialog.DialogCode.Accepted

        def q_basis_coefficients(self):
            return None

        def q_vector(self):
            return (0.25, 0.0, 0.0)

        def component(self, q_coeff):
            assert q_coeff == (1.0, 0.0, 0.0)
            return replacement

    monkeypatch.setattr(magnetic_structure_builder_module, "MagneticComponentDialog", _Dialog)

    panel = _builder_with_q_basis(
        tmp_path,
        ((0.0, 0.0, 0.5), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        original,
    )
    try:
        panel._component_table.selectRow(0)
        panel._edit_selected_component()

        assert panel.model().components == (replacement,)
        assert panel.model().q_basis_rlu[0] == (0.25, 0.0, 0.0)
        assert panel._component_table.item(0, 1).text() == "Edited"
    finally:
        _close_panel(panel)


def test_builder_panel_adds_texture_as_single_grouped_row(qapp, tmp_path, monkeypatch) -> None:
    class _Dialog:
        def __init__(self, *args, **kwargs):
            pass

        def exec(self):
            return QDialog.DialogCode.Accepted

        def q_basis_vectors(self):
            return ((0.25, 0.0, 0.0), (0.0, 0.25, 0.0), (0.0, 0.0, 0.0))

        def component(self, transform, q_basis):
            assert transform == ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0))
            return MagneticComponent(
                component_id="texture",
                label="Texture",
                kind="texture",
                selector=AtomSelector.all(),
                terms=(
                    FourierTerm((1.0, 0.0, 0.0), ComplexVector.from_vector([1.0, 0.0, 0.0])),
                    FourierTerm((0.0, 1.0, 0.0), ComplexVector.from_vector([0.0, 1.0, 0.0])),
                ),
                metadata={"type": "texture", "texture_mode": "custom"},
            )

    monkeypatch.setattr(magnetic_structure_builder_module, "MagneticTextureDialog", _Dialog)

    panel = _builder_with_components(tmp_path)
    try:
        panel._add_texture_button.click()

        assert len(panel.model().components) == 1
        assert panel.model().components[0].kind == "texture"
        assert panel.model().q_basis_rlu[0] == (0.25, 0.0, 0.0)
        assert panel.model().q_basis_rlu[1] == (0.0, 0.25, 0.0)
        assert panel._component_table.rowCount() == 1
        assert panel._component_table.item(0, 5).text() == "Custom texture (2 terms)"
        assert "2 Fourier terms" in panel._component_table.item(0, 5).toolTip()
    finally:
        _close_panel(panel)


def test_builder_panel_edits_texture_component(qapp, tmp_path, monkeypatch) -> None:
    original = MagneticComponent(
        component_id="texture",
        label="Texture",
        kind="texture",
        selector=AtomSelector.all(),
        terms=(FourierTerm((1.0, 0.0, 0.0), ComplexVector.from_vector([1.0, 0.0, 0.0])),),
        metadata={"type": "texture", "texture_mode": "custom"},
    )
    replacement = replace(original, label="Edited texture")

    class _Dialog:
        def __init__(self, *args, **kwargs):
            assert kwargs["component"] == original

        def exec(self):
            return QDialog.DialogCode.Accepted

        def q_basis_vectors(self):
            return ((0.0, 0.25, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

        def component(self, transform, q_basis):
            assert transform == ((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
            return replacement

    monkeypatch.setattr(magnetic_structure_builder_module, "MagneticTextureDialog", _Dialog)

    panel = _builder_with_q_basis(
        tmp_path,
        ((0.25, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        original,
    )
    try:
        panel._component_table.selectRow(0)
        panel._edit_selected_component()

        assert panel.model().components[0].label == "Edited texture"
        assert panel.model().q_basis_rlu[0] == (0.0, 0.25, 0.0)
    finally:
        _close_panel(panel)


@pytest.mark.parametrize("texture", [False, True])
def test_builder_panel_edit_keeps_disabled_state(qapp, tmp_path, monkeypatch, texture) -> None:
    original = replace(z_moment_component("one", "One", 0), enabled=False)
    if texture:
        original = replace(
            original, kind="texture", metadata={"type": "texture", "texture_mode": "custom"}
        )

    class _Dialog:
        def __init__(self, *args, **kwargs):
            pass

        def exec(self):
            return QDialog.DialogCode.Accepted

        def q_basis_coefficients(self):
            return None

        def q_vector(self):
            return (0.0, 0.0, 0.0)

        def q_basis_vectors(self):
            return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

        def component(self, *_args):
            return replace(original, label="Edited", enabled=True)

    dialog_name = "MagneticTextureDialog" if texture else "MagneticComponentDialog"
    monkeypatch.setattr(magnetic_structure_builder_module, dialog_name, _Dialog)
    panel = _builder_with_components(tmp_path, original)
    try:
        panel._component_table.selectRow(0)
        panel._edit_selected_component()

        assert panel.model().components[0].label == "Edited"
        assert panel.model().components[0].enabled is False
        assert panel._component_table.item(0, 0).checkState() == Qt.CheckState.Unchecked
    finally:
        _close_panel(panel)


def test_builder_panel_texture_edit_keeps_atom_phases_on_atoms_still_selected(
    qapp, tmp_path, monkeypatch
) -> None:
    original = replace(
        z_moment_component("one", "One", 0),
        selector=AtomSelector.all(),
        atom_phase_turns={0: 0.1, 1: 0.5},
        kind="texture",
        metadata={"type": "texture", "texture_mode": "custom"},
    )

    class _Dialog:
        def __init__(self, *args, **kwargs):
            pass

        def exec(self):
            return QDialog.DialogCode.Accepted

        def q_basis_coefficients(self):
            return None

        def q_vector(self):
            return (0.0, 0.0, 0.0)

        def q_basis_vectors(self):
            return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

        def component(self, *_args):
            return replace(
                original, selector=AtomSelector.indices([1]), atom_phase_turns={}, label="Edited"
            )

    monkeypatch.setattr(magnetic_structure_builder_module, "MagneticTextureDialog", _Dialog)
    panel = _builder_with_components(tmp_path, original)
    try:
        panel._component_table.selectRow(0)
        panel._edit_selected_component()

        assert panel.model().components[0].label == "Edited"
        assert panel.model().components[0].atom_phase_turns == {1: 0.5}
    finally:
        _close_panel(panel)


def test_builder_panel_q_basis_strip_hidden_for_q_zero_and_shows_active_rows(
    qapp, tmp_path
) -> None:
    panel = _builder_with_components(tmp_path)
    try:
        # Empty model: strip hidden.
        assert panel._q_basis_strip.isHidden()

        # Collinear q = 0 model: strip stays hidden (zero clutter).
        panel._set_model(MagneticStructureModel(components=(z_moment_component("fe", "Fe", 0),)))
        assert panel._q_basis_strip.isHidden()

        # Model with q1 used and q2 unused: strip shows ONLY active q1.
        panel._set_model(two_row_helix_model())
        assert not panel._q_basis_strip.isHidden()
        assert panel._q_basis_label.text() == "Propagation vectors: q1 = (0, 0, 0.25)"
        assert "Fe helix" in panel._q_basis_label.toolTip()
        assert "q2" not in panel._q_basis_label.text()

        # Model using q1 and q2 lists both active rows and updates tooltip on rename/disable.
        texture = _q_component(
            "texture", "Skyrmion", (1.0, -1.0, 0.0), kind="texture", metadata={"type": "texture"}
        )
        panel._set_model(
            MagneticStructureModel(
                q_basis_rlu=((0.25, 0.0, 0.0), (0.0, 0.25, 0.0), (0.0, 0.0, 0.0)),
                components=(
                    _q_component("sdw", "SDW", (1.0, 0.0, 0.0)),
                    replace(texture, enabled=False),
                ),
            )
        )
        assert panel._q_basis_label.text() == (
            "Propagation vectors: q1 = (0.25, 0, 0); q2 = (0, 0.25, 0)"
        )
        assert "Skyrmion (disabled)" in panel._q_basis_label.toolTip()
        assert panel._component_table.item(0, 4).text() == "q1 = (0.25, 0, 0)"
        assert panel._component_table.item(1, 4).text() == "q1 − q2 = (0.25, -0.25, 0)"

        panel._component_table.item(0, 1).setText("Renamed SDW")
        assert "Renamed SDW" in panel._q_basis_label.toolTip()
    finally:
        _close_panel(panel)


def test_builder_panel_edit_q_basis_button_opens_q_basis_dialog_and_updates_model(
    qapp, tmp_path, monkeypatch
) -> None:
    panel = _builder_with_q_basis(
        tmp_path,
        ((0.0, 0.0, 0.5), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        _q_component("one", "One", (1.0, 0.0, 0.0)),
        _q_component("two", "Two", (1.0, 0.0, 0.0)),
    )
    changed_emissions: list[int] = []
    panel.model_changed.connect(lambda: changed_emissions.append(1))
    try:
        _select_builder_rows(panel, 0)

        def _accept_edit(dialog: QBasisDialog) -> int:
            dialog._table.item(0, 1).setText("(0 0 0.25)")
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(QBasisDialog, "exec", _accept_edit)
        panel._edit_q_basis_button.click()

        assert len(changed_emissions) == 1
        assert panel.model().q_basis_rlu[0] == (0.0, 0.0, 0.25)
        assert panel._q_basis_label.text() == "Propagation vectors: q1 = (0, 0, 0.25)"
        assert [panel._component_table.item(row, 4).text() for row in range(2)] == [
            "q1 = (0, 0, 0.25)"
        ] * 2
        assert panel._selected_component_ids() == ("one",)
        assert panel._viewer._spins is not None
        restored = MagneticStructureModel.from_json(panel.model().to_json())
        assert restored.q_basis_rlu[0] == (0.0, 0.0, 0.25)
    finally:
        _close_panel(panel)


def test_builder_panel_supercell_preview_propagates_moments(qapp, tmp_path) -> None:
    service = ProjectService()
    document = service.create_project(
        tmp_path / "magnetic-supercell.mufinder", "Magnetic Supercell"
    )
    host = Structure(
        label="Fe",
        lattice_vectors=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(document, host)

    panel = MagneticStructureBuilderPanel()
    try:
        panel.set_document(document)
        model = MagneticStructureModel(
            q_basis_rlu=((0.0, 0.0, 0.5), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            components=(
                MagneticComponent(
                    component_id="afm",
                    label="AFM",
                    kind="spin_density_wave",
                    selector=AtomSelector.all(),
                    terms=(
                        FourierTerm((1.0, 0.0, 0.0), ComplexVector.from_vector([0.0, 0.0, 2.0])),
                    ),
                ),
            ),
        )
        panel._repeat_c.setValue(2)
        panel._set_model(model)

        assert panel._viewer._spins is not None
        assert panel._viewer._spins.shape == (2, 3)
        assert sorted(round(value, 6) for value in panel._viewer._spins[:, 2]) == [-2.0, 2.0]
        assert len(panel._viewer._structure.species) == 2
        assert panel._preview_status.text() == "Preview: full magnetic structure (1×1×2)"
    finally:
        _close_panel(panel)


def test_builder_panel_adds_component_on_basis_combination_and_modulated(
    qapp, tmp_path, monkeypatch
) -> None:
    panel = _builder_with_components(tmp_path)
    try:
        panel._set_model(two_row_helix_model())

        def _accept_combination(component_dialog):
            select_combo_data(
                component_dialog._q_source_combo, MagneticComponentDialog._Q_SOURCE_COMBINATION
            )
            component_dialog._q_coeff_inputs[0].setText("1")
            component_dialog._q_coeff_inputs[1].setText("1")
            component_dialog._label_edit.setText("Sum")
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(MagneticComponentDialog, "exec", _accept_combination)
        panel._add_component_button.click()

        added = panel.model().components[-1]
        assert added.label == "Sum"
        assert added.terms[0].q_coeff == (1.0, 1.0, 0.0)
        assert panel.model().q_basis_rlu == two_row_helix_model().q_basis_rlu
        assert panel._q_basis_label.text() == (
            "Propagation vectors: q1 = (0, 0, 0.25); q2 = (0.5, 0, 0)"
        )

        # Adding a modulated component with a typed vector fills the first free row.
        panel._set_model(MagneticStructureModel())

        def _accept_typed_vector(component_dialog):
            select_combo_data(component_dialog._kind_combo, "helix")
            select_combo_data(
                component_dialog._q_source_combo, MagneticComponentDialog._Q_SOURCE_VECTOR
            )
            for edit, value in zip(component_dialog._typed_q, ("0.1", "0.1", "0.1"), strict=True):
                edit.setText(value)
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(MagneticComponentDialog, "exec", _accept_typed_vector)
        panel._add_component_button.click()

        assert panel.model().q_basis_rlu[0] == (0.1, 0.1, 0.1)
        assert panel.model().components[0].terms[0].q_coeff == (1.0, 0.0, 0.0)
        assert not panel._q_basis_strip.isHidden()
        assert panel._q_basis_label.text() == "Propagation vectors: q1 = (0.1, 0.1, 0.1)"
    finally:
        _close_panel(panel)


def test_builder_panel_direct_add_buttons_create_component_and_texture(
    qapp, tmp_path, monkeypatch
) -> None:
    panel = _builder_with_components(tmp_path)
    try:
        for dialog_class in (MagneticComponentDialog, MagneticTextureDialog):
            monkeypatch.setattr(dialog_class, "exec", lambda _self: QDialog.DialogCode.Accepted)

        panel._add_component_button.click()
        panel._add_texture_button.click()

        assert [component.kind for component in panel.model().components] == [
            "collinear",
            "texture",
        ]
        assert panel._component_table.rowCount() == 2
    finally:
        _close_panel(panel)


def test_builder_panel_saved_legacy_moment_loads_and_displays_moment(qapp, tmp_path) -> None:
    host_spin_model = magnetic_model_from_host_spins(feo_host_structure())
    payload = host_spin_model.to_json()
    assert {component["kind"] for component in payload["components"]} == {"legacy_moment"}

    panel = _builder_with_components(tmp_path)
    try:
        panel._set_model(MagneticStructureModel.from_json(payload))

        assert panel.model() == host_spin_model
        assert panel._component_table.item(0, 2).text() == "Moment"
    finally:
        _close_panel(panel)


def test_builder_panel_preview_cells_sit_in_the_viewer_controls(qapp, tmp_path) -> None:
    panel = _builder_with_components(tmp_path)
    try:
        for axis, spinbox in zip("abc", (panel._repeat_a, panel._repeat_b, panel._repeat_c)):
            assert panel._viewer.isAncestorOf(spinbox)
            assert spinbox.accessibleName() == f"Preview cells along {axis}"
    finally:
        _close_panel(panel)


def test_builder_panel_snaps_near_rational_wavevector_and_keeps_incommensurate(
    qapp, tmp_path, monkeypatch
) -> None:
    panel = _builder_with_components(tmp_path)
    try:
        model = two_row_helix_model()
        panel._set_model(
            replace(
                model,
                q_basis_rlu=((0.3333, 0.0, 0.0), (0.0147, 0.0147, 0.0147), (0.0, 0.0, 0.0)),
            )
        )
        redraws: list[int] = []
        monkeypatch.setattr(panel, "_refresh_preview", lambda: redraws.append(1))

        snapped, notes = panel.snap_wavevectors(refresh=False)

        assert redraws == []
        assert snapped.q_basis_rlu[0] == pytest.approx((1.0 / 3.0, 0.0, 0.0))
        assert snapped.q_basis_rlu[1] == pytest.approx((0.0147, 0.0147, 0.0147))
        assert notes == ("q1: (0.3333, 0, 0) → (1/3, 0, 0)",)

        # Incommensurate wavevectors stay untouched.
        panel._set_model(
            replace(
                model,
                q_basis_rlu=((0.0147, 0.0147, 0.0147), (0.0, 0.12345, 0.0), (0.0, 0.0, 0.0)),
            )
        )
        unchanged, notes_inc = panel.snap_wavevectors(refresh=False)
        assert unchanged.q_basis_rlu[0] == pytest.approx((0.0147, 0.0147, 0.0147))
        assert notes_inc == ()
    finally:
        _close_panel(panel)
