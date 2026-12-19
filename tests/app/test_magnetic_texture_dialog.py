"""Tests for the magnetic texture dialog and its preview canvas."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QItemSelectionModel, QPoint, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QBoxLayout,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QMessageBox,
    QScrollArea,
    QWidget,
)

import mufinder.app.magnetic_texture_dialog as magnetic_texture_dialog_module
import mufinder.app.screen_utils as screen_utils_module
from mufinder.app import theme as theme_module
from mufinder.app import workflow_table_utils
from mufinder.app.magnetic_texture_dialog import MagneticTextureDialog, MagneticTexturePreview
from mufinder.domain.models import Structure
from mufinder.science.magnetic_structure import (
    AtomSelector,
    ComplexVector,
    FourierTerm,
    MagneticComponent,
    texture_diagnostics,
)
from tests.support.magnetic_fields import (
    coo_structure,
    select_combo_data,
    set_direction_inputs_text,
)


def test_magnetic_texture_dialog_refuses_a_zero_core_direction(qapp, monkeypatch) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, _title, text: warnings.append(text),
    )
    dialog = MagneticTextureDialog(coo_structure())
    set_direction_inputs_text(dialog._q1, (0.1, 0.0, 0.0))
    set_direction_inputs_text(dialog._core_direction, (0.0, 0.0, 0.0))

    dialog._refresh_preview()
    dialog.accept()

    message = "core direction must be a non-zero direction"
    assert dialog._diagnostics.text() == f"Texture preview unavailable: {message}"
    assert warnings == [message]
    assert dialog.result() != QDialog.DialogCode.Accepted
    dialog.close()


def test_magnetic_texture_dialog_builds_hexagonal_texture_component(qapp) -> None:
    dialog = MagneticTextureDialog(coo_structure(), selected_indices=(0, 2))
    assert dialog.windowTitle() == "Add magnetic texture"
    assert dialog._dialog_title.text() == "Add magnetic texture"
    assert dialog.selector() == AtomSelector.indices((0, 2))
    dialog._label_edit.setText("Hex texture")
    dialog._amplitude.setText("3.0")
    set_direction_inputs_text(dialog._q1, (0.1, 0.0, 0.0))
    set_direction_inputs_text(dialog._core_direction, (0.0, 0.0, 1.0))

    q_basis = dialog.q_basis_vectors()
    component = dialog.component(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0)), q_basis)

    assert component.kind == "texture"
    assert component.label == "Hex texture"
    assert component.selector == AtomSelector.indices([0, 2])
    assert len(component.terms) == 3
    assert component.metadata["type"] == "texture"
    assert component.metadata["texture_mode"] == "hexagonal_skyrmion"
    assert "terms" in dialog._diagnostics.text()
    assert "–" in dialog._diagnostics.text()
    assert dialog._preview._moments.shape[:2] == (161, 161)
    assert isinstance(dialog._controls_scroll, QScrollArea)
    assert dialog._custom_group.isHidden()
    assert dialog._q2_group.isHidden()
    assert dialog._q3_group.isHidden()
    assert not dialog._generated_q_hint.isHidden()
    assert not dialog._skyrmion_group.isHidden()
    assert dialog._background.isHidden()
    assert dialog._preview._canvas_mode == "light"
    dialog._preview_dark_button.click()
    assert dialog._preview._canvas_mode == "dark"
    assert dialog._preview_dark_button.isChecked()
    dialog._preview_light_button.click()
    assert dialog._preview._canvas_mode == "light"
    assert dialog._magnitude_info_button.objectName() == "mufinderHelpButton"
    assert not dialog._magnitude_info_button.icon().isNull()
    assert dialog._magnitude_info_button.toolTip() == "Explain magnitude normalisation and pruning."
    dialog.close()


def test_magnetic_texture_dialog_round_trips_preset_builder_state(qapp) -> None:
    structure = coo_structure()
    dialog = MagneticTextureDialog(structure, selected_indices=(0, 2))
    select_combo_data(dialog._mode_combo, "square_skyrmion")
    dialog._label_edit.setText("Square texture")
    dialog._target_combo.set_selector(AtomSelector.indices((0, 2)))
    dialog._amplitude.setText("2.5")
    set_direction_inputs_text(dialog._q1, (0.12, 0.0, 0.0))
    set_direction_inputs_text(dialog._core_direction, (0.0, 0.0, 1.0))
    dialog._skyrmion_type.setCurrentText("Néel")
    dialog._helicity.setCurrentIndex(dialog._helicity.findData(-1))
    dialog._cone_angle.setText("120")
    dialog._background.setText("0.25")
    dialog._normalise_check.setChecked(True)
    dialog._grid_u.setValue(8)
    dialog._grid_v.setValue(10)
    dialog._normalise_threshold.setText("0.002")
    dialog._prune_mode.setCurrentText("Keep strongest N")
    dialog._prune_top_n.setValue(6)
    q_basis = dialog.q_basis_vectors()
    component = dialog.component(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0)), q_basis)
    assert component.metadata["builder"]["skyrmion_type"] == "neel"
    dialog.close()

    # Pass a different preview selection (1,) to verify editing preserves the component's own indices.
    edit = MagneticTextureDialog(structure, selected_indices=(1,), component=component)

    assert edit.windowTitle() == "Edit magnetic texture"
    assert edit._dialog_title.text() == "Edit magnetic texture"
    assert edit.mode() == "square_skyrmion"
    assert edit._label_edit.text() == "Square texture"
    assert edit.selector() == AtomSelector.indices((0, 2))
    assert edit._amplitude.text() == "2.5"
    assert edit._q1[0].text() == "0.12"
    assert edit._core_direction[2].text() == "1"
    assert edit._skyrmion_type.currentText() == "Néel"
    assert edit._skyrmion_type.currentData() == "neel"
    assert edit._helicity.currentData() == -1
    assert edit._cone_angle.text() == "120"
    assert edit._background.text() == "0.25"
    assert edit._normalise_check.isChecked()
    assert not edit._grid_group.isHidden()
    assert not edit._normalise_threshold.isHidden()
    assert edit._grid_u.value() == 8
    assert edit._grid_v.value() == 10
    assert edit._normalise_threshold.text() == "0.002"
    assert edit._prune_mode.currentText() == "Keep strongest N"
    assert not edit._prune_top_n.isHidden()
    assert edit._prune_threshold.isHidden()
    assert edit._prune_top_n.value() == 6
    edited = edit.component(
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0)),
        edit.q_basis_vectors(),
    )
    assert edited.to_json() == component.to_json()
    edit.close()


def test_magnetic_texture_dialog_legacy_preset_opens_as_exact_custom_terms(qapp) -> None:
    component = MagneticComponent(
        component_id="legacy-texture",
        label="Legacy texture",
        kind="texture",
        selector=AtomSelector.all(),
        terms=(
            FourierTerm((0.0, 1.0, 0.0), ComplexVector.from_vector([0.0, 1.0, 0.0])),
            FourierTerm(
                (1.0, 0.0, 0.0), ComplexVector(real=(0.0, 0.0, 1.0), imaginary=(0.5, 0.0, 0.0))
            ),
        ),
        metadata={
            "type": "texture",
            "texture_mode": "hexagonal_skyrmion",
            "q_basis_rlu": [[0.0, 0.2, 0.0], [0.2, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "normalization": {"enabled": True, "grid_resolution": [8, 8, 1], "threshold": 0.001},
            "pruning": {"mode": "Keep strongest N", "top_n": 1, "threshold": 0.001},
        },
    )

    dialog = MagneticTextureDialog(coo_structure(), component=component)

    assert dialog.mode() == "custom"
    assert not dialog._custom_group.isHidden()
    assert dialog._custom_table.rowCount() == 2
    assert not dialog._normalise_check.isChecked()
    assert dialog._prune_mode.currentText() == "No pruning"
    assert dialog._custom_table.item(0, 0).text() == "0"
    assert dialog._custom_table.item(0, 1).text() == "1"
    assert dialog._custom_table.item(1, 6).text() == "0.5"
    round_trip = dialog.component(
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0)), dialog.q_basis_vectors()
    )
    assert round_trip.terms == component.terms
    dialog.close()


def test_magnetic_texture_dialog_shows_custom_controls_only_for_custom_mode(qapp) -> None:
    dialog = MagneticTextureDialog(coo_structure())

    assert dialog._custom_group.isHidden()
    assert dialog._q2_group.isHidden()
    assert dialog._q3_group.isHidden()
    assert "120°" in dialog._mode_hint_label.text()

    select_combo_data(dialog._mode_combo, "custom")

    assert not dialog._custom_group.isHidden()
    assert not dialog._q2_group.isHidden()
    assert not dialog._q3_group.isHidden()
    assert dialog._generated_q_hint.isHidden()
    assert dialog._skyrmion_group.isHidden()
    assert "Fourier coefficients" in dialog._mode_hint_label.text()

    select_combo_data(dialog._mode_combo, "square_skyrmion")

    assert dialog._custom_group.isHidden()
    assert not dialog._skyrmion_group.isHidden()
    assert not dialog._background.isHidden()
    assert "perpendicular" in dialog._mode_hint_label.text()
    dialog.close()


def test_magnetic_texture_preview_prefers_out_of_plane_background(qapp) -> None:
    preview = MagneticTexturePreview()
    moments = np.zeros((4, 4, 3), dtype=float)
    moments[..., 0] = 1.0
    moments[..., 2] = np.linspace(-1.0, 1.0, 16).reshape(4, 4)

    preview.set_moments(moments)

    values, mode = preview._background_values()
    assert mode == "out_of_plane"
    assert values.shape == (4, 4)
    assert preview._display_moments().shape == (4, 4, 3)

    moments[..., 2] = 0.0
    preview.set_moments(moments)

    _, mode = preview._background_values()
    assert mode == "magnitude"
    preview.close()


def test_magnetic_texture_preview_supports_zoom_pan_and_box_view(qapp) -> None:
    preview = MagneticTexturePreview()
    preview.resize(320, 300)
    moments = np.zeros((100, 100, 3), dtype=float)
    moments[..., 0] = 1.0

    preview.set_moments(moments, initial_view_fraction=0.5)

    assert preview._view_fraction == pytest.approx(0.5)
    assert 48 <= preview._display_moments().shape[0] <= 52

    preview._zoom_at(preview._plot_rect().center(), 0.5)
    assert preview._view_fraction == pytest.approx(0.25)

    original_center = preview._view_center.copy()
    preview._pan_start_center = preview._view_center.copy()
    preview._pan_by_pixels(QPointF(30.0, 0.0))
    assert preview._view_center[0] < original_center[0]

    plot_rect = preview._plot_rect()
    preview._zoom_to_box(
        QPointF(
            plot_rect.left() + 0.25 * plot_rect.width(), plot_rect.top() + 0.25 * plot_rect.height()
        ),
        QPointF(
            plot_rect.left() + 0.75 * plot_rect.width(), plot_rect.top() + 0.75 * plot_rect.height()
        ),
    )
    assert preview._view_fraction == pytest.approx(0.125, rel=0.05)
    preview.close()


def test_magnetic_texture_dialog_renders_wider_grid_than_initial_view(qapp) -> None:
    dialog = MagneticTextureDialog(coo_structure())

    assert dialog._preview._moments.shape[:2] == (
        dialog._PREVIEW_RESOLUTION,
        dialog._PREVIEW_RESOLUTION,
    )
    assert dialog._preview._view_fraction == pytest.approx(
        dialog._PREVIEW_INITIAL_REPEATS / dialog._PREVIEW_RENDER_REPEATS
    )
    assert dialog._preview._display_moments().shape[0] < dialog._preview._moments.shape[0]
    dialog.close()


def test_magnetic_texture_dialog_magnitude_pruning_help_uses_current_values(qapp) -> None:
    dialog = MagneticTextureDialog(coo_structure())
    dialog._grid_u.setValue(16)
    dialog._grid_v.setValue(24)
    dialog._grid_w.setValue(2)
    dialog._normalise_threshold.setText("0.0005")
    dialog._prune_mode.setCurrentText("Keep strongest N")
    dialog._prune_top_n.setValue(12)

    html = dialog._magnitude_pruning_help_html()

    assert "inverse magnitude field" in html
    assert "16×24×2" in html
    assert "0.0005" in html
    assert "Keep strongest N" in html
    assert "12 largest" in html
    dialog.close()


def test_magnetic_texture_dialog_custom_table_remove_button_and_keys_confirm(
    qapp, monkeypatch
) -> None:
    prompts: list[tuple[str, str, str]] = []
    answer = False

    def fake_confirm(_parent, title, text, _detail="", accept_label="Remove", **_kwargs) -> bool:
        prompts.append((title, text, accept_label))
        return answer

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", fake_confirm)

    dialog = MagneticTextureDialog(coo_structure())
    select_combo_data(dialog._mode_combo, "custom")
    dialog.show()
    dialog.activateWindow()
    QTest.qWaitForWindowActive(dialog)
    qapp.processEvents()
    assert not dialog._remove_term_button.isEnabled()

    row_count = dialog._custom_table.rowCount()
    dialog._add_custom_term_row()
    assert dialog._custom_table.rowCount() == row_count + 1
    assert not dialog._remove_term_button.isEnabled()

    # Selecting a row enables Remove selected; cancelling confirmation keeps the row.
    dialog._custom_table.selectRow(0)
    assert dialog._remove_term_button.isEnabled()
    dialog._remove_term_button.click()
    assert dialog._custom_table.rowCount() == row_count + 1
    assert prompts[-1] == (
        "Remove Fourier term",
        "Remove 1 Fourier term from the custom texture?",
        "Remove term",
    )

    # Confirming Remove selected deletes the row.
    answer = True
    dialog._remove_term_button.click()
    assert dialog._custom_table.rowCount() == row_count

    # Selecting two rows asks in the plural and removes both on confirmation.
    dialog._add_custom_term_row()
    dialog._add_custom_term_row()
    before_multi = dialog._custom_table.rowCount()
    assert before_multi >= 2
    dialog._custom_table.clearSelection()
    dialog._custom_table.selectRow(0)
    dialog._custom_table.setCurrentCell(1, 0)
    model_index = dialog._custom_table.model().index(0, 0)
    dialog._custom_table.selectionModel().select(
        model_index,
        QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
    )
    dialog._remove_term_button.click()
    assert dialog._custom_table.rowCount() == before_multi - 2
    assert prompts[-1] == (
        "Remove Fourier terms",
        "Remove 2 Fourier terms from the custom texture?",
        "Remove 2 terms",
    )

    # Delete and Backspace go through the same confirmation path via real key delivery.
    dialog._add_custom_term_row()
    dialog._add_custom_term_row()
    after_add = dialog._custom_table.rowCount()
    dialog._custom_table.setFocus()
    qapp.processEvents()

    answer = False
    dialog._custom_table.selectRow(0)
    QTest.keyClick(dialog._custom_table, Qt.Key.Key_Delete)
    qapp.processEvents()
    assert dialog._custom_table.rowCount() == after_add

    answer = True
    dialog._custom_table.selectRow(0)
    QTest.keyClick(dialog._custom_table, Qt.Key.Key_Delete)
    qapp.processEvents()
    assert dialog._custom_table.rowCount() == after_add - 1

    dialog._custom_table.selectRow(0)
    QTest.keyClick(dialog._custom_table, Qt.Key.Key_Backspace)
    qapp.processEvents()
    assert dialog._custom_table.rowCount() == after_add - 2
    assert not dialog._remove_term_button.isEnabled()
    dialog.close()


@pytest.mark.slow
def test_magnetic_texture_dialog_normalization_and_pruning_update_diagnostics(qapp) -> None:
    dialog = MagneticTextureDialog(coo_structure())
    select_combo_data(dialog._mode_combo, "square_skyrmion")
    dialog._normalise_check.setChecked(True)
    dialog._grid_u.setValue(8)
    dialog._grid_v.setValue(8)
    dialog._prune_mode.setCurrentText("Keep strongest N")
    dialog._prune_top_n.setValue(2)

    texture = dialog.texture()

    assert len(texture.terms) == 2
    assert "2 terms" in dialog._diagnostics.text()
    dialog.close()


def test_magnetic_texture_dialog_reports_topological_charge_per_magnetic_cell(qapp) -> None:
    dialog = MagneticTextureDialog(coo_structure())

    assert "Topological charge per magnetic cell: -1." in dialog._diagnostics.text()
    set_direction_inputs_text(dialog._core_direction, (0.0, 0.0, 1.0))
    assert "Topological charge per magnetic cell: 1." in dialog._diagnostics.text()
    dialog._helicity.setCurrentIndex(dialog._helicity.findData(-1))
    assert "Topological charge per magnetic cell: 1." in dialog._diagnostics.text()

    set_direction_inputs_text(dialog._core_direction, (0.0, 0.0, -1.0))
    select_combo_data(dialog._mode_combo, "square_skyrmion")
    assert (
        "Topological charge per magnetic cell: undefined (the moment magnitude vanishes"
        in dialog._diagnostics.text()
    )
    dialog._background.setText("-0.3")
    assert "Topological charge per magnetic cell: -1." in dialog._diagnostics.text()
    dialog.close()


def test_magnetic_texture_dialog_magnitude_map_toggles_the_preview(qapp) -> None:
    dialog = MagneticTextureDialog(coo_structure())
    dialog._amplitude.setText("0.385")
    dialog.show()
    qapp.processEvents()

    assert dialog._preview_stack.currentWidget() is dialog._preview
    assert dialog._magnitude_mesh is None
    dialog._magnitude_map_check.setChecked(True)
    qapp.processEvents()

    assert dialog._preview_stack.currentWidget() is dialog._magnitude_frame
    assert "moment magnitude |m|" in dialog._preview_legend.text()
    assert not dialog._preview_dark_button.isVisible()
    assert dialog._magnitude_mesh is not None
    assert dialog._magnitude_mesh.get_array().size == 32 * 32
    cell_axes = dialog._magnitude_figure.axes[0]
    colorbar_axes = dialog._magnitude_figure.axes[1]
    assert colorbar_axes.get_ylabel() == "|m| (μB)"
    for size in ((860, 560), (1000, 1100), (1500, 700)):
        dialog.resize(*size)
        qapp.processEvents()
        dialog._magnitude_canvas.draw()
        renderer = dialog._magnitude_canvas.get_renderer()
        cell = cell_axes.get_window_extent(renderer)
        colorbar = colorbar_axes.get_window_extent(renderer)
        assert cell.width == pytest.approx(cell.height, abs=1.0), size
        assert colorbar.height == pytest.approx(cell.height, abs=1.0), size
        assert colorbar.y0 == pytest.approx(cell.y0, abs=1.0), size
        decorations = colorbar_axes.get_tightbbox(renderer)
        assert decorations.x1 <= dialog._magnitude_figure.bbox.x1, size

    dialog._grid_u.setValue(16)
    assert dialog._magnitude_mesh.get_array().size == 16 * 32

    dialog._magnitude_map_check.setChecked(False)
    qapp.processEvents()
    assert dialog._preview_stack.currentWidget() is dialog._preview
    assert "out-of-plane moment" in dialog._preview_legend.text()
    assert dialog._preview_dark_button.isVisible()
    dialog.close()


def test_magnetic_texture_dialog_reuses_the_charge_while_the_texture_is_unchanged(
    qapp, monkeypatch
) -> None:
    dialog = MagneticTextureDialog(coo_structure())
    calls = []
    original = magnetic_texture_dialog_module.topological_charge_magnetic_unit_cell

    def counting(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(
        magnetic_texture_dialog_module, "topological_charge_magnetic_unit_cell", counting
    )
    dialog._label_edit.setText("Renamed texture")
    dialog._magnitude_map_check.setChecked(True)
    assert calls == []
    assert "Topological charge per magnetic cell: -1." in dialog._diagnostics.text()

    set_direction_inputs_text(dialog._core_direction, (0.0, 0.0, 1.0))
    assert len(calls) == 1
    assert "Topological charge per magnetic cell: 1." in dialog._diagnostics.text()
    dialog.close()


def test_magnetic_texture_dialog_unticking_the_map_brings_a_popped_out_map_back(qapp) -> None:
    dialog = MagneticTextureDialog(coo_structure())
    dialog.show()
    dialog._magnitude_map_check.setChecked(True)
    dialog._magnitude_frame.pop_out()
    qapp.processEvents()
    assert dialog._magnitude_frame.is_popped_out()

    dialog._magnitude_map_check.setChecked(False)
    qapp.processEvents()

    assert not dialog._magnitude_frame.is_popped_out()
    assert dialog._preview_stack.currentWidget() is dialog._preview
    dialog.close()


def test_magnetic_texture_dialog_magnitude_map_of_normalized_texture_matches_reported_std(
    qapp,
) -> None:
    dialog = MagneticTextureDialog(coo_structure())
    dialog._normalise_check.setChecked(True)
    dialog._magnitude_map_check.setChecked(True)

    magnitudes = np.asarray(dialog._magnitude_mesh.get_array(), dtype=float)
    reported = texture_diagnostics(dialog.texture(), dialog._grid_resolution())

    assert float(np.std(magnitudes)) == pytest.approx(reported.magnitude_std, rel=1e-9)
    assert float(np.ptp(magnitudes)) < 0.1 * float(np.mean(magnitudes))
    assert f"std {reported.magnitude_std:.4g}" in dialog._diagnostics.text()
    dialog.close()


@pytest.mark.parametrize("canvas", ["light", "dark"])
def test_magnetic_texture_preview_paints_its_canvas_colours(qapp, canvas) -> None:
    preview = MagneticTexturePreview()
    preview.resize(300, 260)
    preview.set_canvas_mode(canvas)
    colors = theme_module.texture_preview_colors(canvas)

    image = preview.grab().toImage()
    rect = preview._plot_rect()

    assert image.pixelColor(2, 2) == QColor(colors.surround)
    assert image.pixelColor(int(rect.left()) + 20, int(rect.top()) + 20) == QColor(
        colors.plot_background
    )
    preview.close()


def test_controls_scroll_area_is_not_a_tab_stop(qapp) -> None:
    dialog = MagneticTextureDialog(coo_structure())

    assert not dialog._controls_scroll.focusPolicy() & Qt.FocusPolicy.TabFocus

    dialog.deleteLater()


def _host_with_a_long_site_label() -> Structure:
    """A 3 x 3 x 3 cubic iron cell: one site whose label names all 27 equivalent atoms."""

    steps = [index / 3 for index in range(3)]
    return Structure(
        label="Fe 3x3x3",
        lattice_vectors=[[8.6, 0.0, 0.0], [0.0, 8.6, 0.0], [0.0, 0.0, 8.6]],
        species=["Fe"] * 27,
        fractional_positions=[[x, y, z] for x in steps for y in steps for z in steps],
    )


def _revealed_rect(control: QWidget) -> QRect:
    """The part of ``control`` a scroll area brings into view when it takes focus.

    That is its text cursor or current cell when it reports one, as
    ``QScrollArea.ensureWidgetVisible`` uses it, and otherwise the whole control.
    """

    query = Qt.InputMethodQuery.ImCursorRectangle
    cursor = QRectF(control.inputMethodQuery(query)).toRect()
    if cursor != QRectF(QWidget.inputMethodQuery(control, query)).toRect():
        return cursor
    return control.rect()


@pytest.mark.parametrize("mode", ["hexagonal_skyrmion", "square_skyrmion", "custom"])
def test_every_control_shows_whole_while_it_has_focus_at_the_minimum_size(
    designed_text_scale, fresh_focus_tracker, mode: str
) -> None:
    dialog = MagneticTextureDialog(coo_structure())
    select_combo_data(dialog._mode_combo, mode)
    dialog.resize(dialog.minimumSize())
    dialog.show()
    dialog.activateWindow()
    assert QTest.qWaitForWindowActive(dialog)
    QApplication.processEvents()
    area = dialog._controls_scroll

    assert dialog.size() == dialog.minimumSize()
    assert area.horizontalScrollBar().maximum() == 0
    dialog._mode_combo.setFocus(Qt.FocusReason.TabFocusReason)
    QApplication.processEvents()
    focused = QApplication.focusWidget()
    cut: list[str] = []
    stops_in_area = 0
    for _ in range(80):
        if area.isAncestorOf(focused):
            stops_in_area += 1
            visible = focused.visibleRegion().boundingRect()
            revealed = _revealed_rect(focused)
            # Whole from side to side, and in view up and down as far as the scroll
            # area brings it: its text cursor or current cell, or else all of it.
            if (visible.left(), visible.width()) != (0, focused.width()) or not (
                visible.top() <= revealed.top() and revealed.bottom() <= visible.bottom()
            ):
                cut.append(f"{focused!r}: {visible.width()} of {focused.width()} px wide visible")
        QTest.keyClick(dialog.windowHandle(), Qt.Key.Key_Tab)
        QApplication.processEvents()
        focused = QApplication.focusWidget()
        if focused is dialog._mode_combo:
            break

    assert focused is dialog._mode_combo
    assert stops_in_area >= 12
    assert not cut
    dialog.close()
    dialog.deleteLater()


def _select_first_equivalent_site(dialog: MagneticTextureDialog) -> None:
    combo = dialog._target_combo
    for index in range(combo.count()):
        selector = combo.itemData(index)
        if isinstance(selector, AtomSelector) and selector.kind == "symmetry_equivalent":
            combo.setCurrentIndex(index)
            return
    raise AssertionError("No equivalent-site entry found in AtomTargetCombo")


def test_the_minimum_width_does_not_grow_with_a_long_site_label(designed_text_scale) -> None:
    short = MagneticTextureDialog(coo_structure())
    long = MagneticTextureDialog(_host_with_a_long_site_label())
    _select_first_equivalent_site(short)
    _select_first_equivalent_site(long)

    assert len(long._target_combo.currentText()) > 2 * len(short._target_combo.currentText())
    assert long.minimumWidth() == short.minimumWidth()
    assert long.minimumHeight() == short.minimumHeight() == 560
    short.deleteLater()
    long.deleteLater()


def test_the_splitter_cannot_squeeze_the_controls_column_below_its_controls(
    designed_text_scale,
) -> None:
    dialog = MagneticTextureDialog(coo_structure())
    dialog.show()
    dialog.activateWindow()
    assert QTest.qWaitForWindowActive(dialog)
    QApplication.processEvents()
    handle = dialog._controls_scroll.parentWidget().handle(1)
    grip = handle.rect().center()

    # Drag the handle all the way towards the controls.
    QTest.mousePress(handle, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, grip)
    for step in range(1, 11):
        QTest.mouseMove(handle, grip - QPoint(80 * step, 0))
    QTest.mouseRelease(
        handle, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, grip - QPoint(800, 0)
    )
    QApplication.processEvents()

    assert dialog._controls_scroll.width() >= dialog._controls_scroll.minimumWidth() > 0
    assert dialog._controls_scroll.horizontalScrollBar().maximum() == 0
    dialog.close()
    dialog.deleteLater()


def test_a_long_equivalent_site_elides_at_the_minimum_size_and_shows_whole_in_its_tooltip(
    designed_text_scale,
) -> None:
    dialog = MagneticTextureDialog(_host_with_a_long_site_label())
    _select_first_equivalent_site(dialog)
    dialog.resize(dialog.minimumSize())
    dialog.show()
    QApplication.processEvents()
    combo = dialog._target_combo
    full_text = combo.currentText()

    assert combo.displayed_text() != full_text
    assert combo.displayed_text().endswith("…")
    assert combo.toolTip() == full_text
    dialog.close()
    dialog.deleteLater()


@pytest.mark.parametrize("light_theme_at_text_scale", [1.0], indirect=True)
@pytest.mark.parametrize("mode", ["hexagonal_skyrmion", "square_skyrmion"])
def test_skyrmion_modes_fit_without_vertical_scrolling_at_default_size(
    light_theme_at_text_scale, monkeypatch, mode: str
) -> None:
    monkeypatch.setattr(
        screen_utils_module, "_available_geometry", lambda _w: QRect(0, 0, 1440, 900)
    )
    dialog = MagneticTextureDialog(coo_structure())
    select_combo_data(dialog._mode_combo, mode)
    dialog.resize(1020, 640)
    dialog.show()
    QApplication.processEvents()

    assert dialog._parameter_row.direction() == QBoxLayout.Direction.LeftToRight
    assert dialog._grid_group.isHidden()
    assert dialog._normalise_threshold.isHidden()
    assert dialog._controls_scroll.verticalScrollBar().maximum() == 0
    assert dialog._controls_scroll.horizontalScrollBar().maximum() == 0
    dialog.close()
    dialog.deleteLater()


@pytest.mark.parametrize("light_theme_at_text_scale", [2.0], indirect=True)
def test_dialog_fits_1440_screen_at_2x_text_scale(light_theme_at_text_scale, monkeypatch) -> None:
    # Measure the side-by-side minimum with the platform's actual fonts.
    available = QRect(0, 0, 3000, 900)
    monkeypatch.setattr(screen_utils_module, "_available_geometry", lambda _w: available)
    wide = MagneticTextureDialog(coo_structure())
    side_by_side_width = wide.minimumWidth()
    available.setWidth(1440)
    wide.deleteLater()

    dialog = MagneticTextureDialog(coo_structure())
    dialog.show()
    QApplication.processEvents()

    if side_by_side_width > available.width():
        assert dialog._parameter_row.direction() == QBoxLayout.Direction.TopToBottom
    assert dialog.minimumSize().width() <= available.width()
    assert dialog.frameGeometry().width() <= available.width()
    assert dialog._controls_scroll.horizontalScrollBar().maximum() == 0
    for mode in ("hexagonal_skyrmion", "square_skyrmion", "custom"):
        select_combo_data(dialog._mode_combo, mode)
        QApplication.processEvents()
        hint = dialog._mode_hint_label
        assert hint.height() >= hint.heightForWidth(hint.width()), mode
        for label in dialog.findChildren(QLabel):
            if label.isVisible() and label.wordWrap() and label.width() > 0:
                assert label.height() >= label.heightForWidth(label.width()), (
                    mode,
                    label.text(),
                )
    dialog.close()
    dialog.deleteLater()


def test_magnitude_and_pruning_progressive_disclosure(qapp) -> None:
    dialog = MagneticTextureDialog(coo_structure())

    # Collapsed by default in unnormalised skyrmion arrow view: only checkbox and Pruning show.
    assert dialog._grid_group.isHidden()
    assert dialog._normalise_threshold.isHidden()
    assert dialog._prune_threshold.isHidden()
    assert dialog._prune_top_n.isHidden()

    # Ticking Show |m| map reveals the sampling grid while keeping Threshold hidden.
    dialog._magnitude_map_check.setChecked(True)
    assert not dialog._grid_group.isHidden()
    assert dialog._normalise_threshold.isHidden()
    dialog._magnitude_map_check.setChecked(False)
    assert dialog._grid_group.isHidden()

    # Switching to Custom Fourier texture also reveals the sampling grid while keeping Threshold hidden.
    select_combo_data(dialog._mode_combo, "custom")
    assert not dialog._grid_group.isHidden()
    assert dialog._normalise_threshold.isHidden()
    select_combo_data(dialog._mode_combo, "hexagonal_skyrmion")
    assert dialog._grid_group.isHidden()

    dialog._normalise_check.setChecked(True)
    assert not dialog._grid_group.isHidden()
    assert not dialog._normalise_threshold.isHidden()
    assert dialog._prune_threshold.isHidden()
    assert dialog._prune_top_n.isHidden()

    dialog._prune_mode.setCurrentText("Coefficient threshold")
    assert not dialog._prune_threshold.isHidden()
    assert dialog._prune_top_n.isHidden()

    dialog._prune_mode.setCurrentText("Keep strongest N")
    assert dialog._prune_threshold.isHidden()
    assert not dialog._prune_top_n.isHidden()

    dialog._normalise_check.setChecked(False)
    dialog._prune_mode.setCurrentText("No pruning")
    assert dialog._grid_group.isHidden()
    assert dialog._normalise_threshold.isHidden()
    assert dialog._prune_threshold.isHidden()
    assert dialog._prune_top_n.isHidden()

    # Hidden invalid fields do not block accepting or building component() and fall back cleanly.
    dialog._normalise_threshold.setText("")
    dialog._prune_threshold.setText("")
    dialog._background.setText("")
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    component = dialog.component(
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0)),
        dialog.q_basis_vectors(),
    )
    assert component.metadata["normalization"]["threshold"] == 0.001
    assert component.metadata["pruning"]["threshold"] == 0.001
    assert component.metadata["builder"]["square_background"] == 0.0
    dialog.close()


def test_custom_mode_sampling_grid_resolves_high_harmonic_diagnostics(qapp) -> None:
    dialog = MagneticTextureDialog(coo_structure())
    select_combo_data(dialog._mode_combo, "custom")
    assert not dialog._grid_group.isHidden()
    assert dialog._normalise_threshold.isHidden()

    # A 32-oscillation term along u aliases to a constant on a 32-point grid (std ~ 0),
    # whereas increasing grid u resolves the modulation (std > 0).
    dialog._custom_table.setRowCount(0)
    for values in (
        (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        (32.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0),
    ):
        dialog._add_term_button.click()
        row = dialog._custom_table.rowCount() - 1
        for col, value in enumerate(values):
            dialog._custom_table.item(row, col).setText(f"{value:g}")
    dialog._grid_u.setValue(32)
    aliased_text = dialog._diagnostics.text()
    assert "range 1.5–1.5." in aliased_text

    dialog._grid_u.setValue(65)
    resolved_text = dialog._diagnostics.text()
    assert resolved_text != aliased_text
    assert "range 1.5–1.5." not in resolved_text
    dialog.close()


def test_target_resolution_is_cached_across_field_edits(qapp, monkeypatch) -> None:
    calls = 0
    original_resolve = magnetic_texture_dialog_module.resolve_atom_target

    def counting_resolve(structure, selector):
        nonlocal calls
        calls += 1
        return original_resolve(structure, selector)

    monkeypatch.setattr(magnetic_texture_dialog_module, "resolve_atom_target", counting_resolve)

    dialog = MagneticTextureDialog(coo_structure())
    dialog._target_combo.set_selector(AtomSelector.symmetry_equivalent(0))
    calls_after_pick = calls

    dialog._label_edit.setText("Edited label")
    dialog._amplitude.setText("2.0")
    dialog._cone_angle.setText("75")
    set_direction_inputs_text(dialog._q1, (0.08, 0.0, 0.0))
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert calls == calls_after_pick

    dialog._target_combo.set_selector(AtomSelector.species("Co"))
    assert calls == calls_after_pick + 1
    dialog.close()


def test_changing_target_updates_diagnostics_without_recomputing_preview(qapp, monkeypatch) -> None:
    dialog = MagneticTextureDialog(coo_structure())
    preview_calls = 0
    texture_calls = 0
    original_eval = magnetic_texture_dialog_module.evaluate_texture_preview_grid
    original_texture = dialog.texture

    def counting_eval(*args, **kwargs):
        nonlocal preview_calls
        preview_calls += 1
        return original_eval(*args, **kwargs)

    def counting_texture(*args, **kwargs):
        nonlocal texture_calls
        texture_calls += 1
        return original_texture(*args, **kwargs)

    monkeypatch.setattr(
        magnetic_texture_dialog_module, "evaluate_texture_preview_grid", counting_eval
    )
    monkeypatch.setattr(dialog, "texture", counting_texture)

    dialog._target_combo.set_selector(AtomSelector.species("Fe"))
    assert "Target unavailable:" in dialog._diagnostics.text()
    assert "matches no atoms" in dialog._diagnostics.text()
    assert preview_calls == 0
    assert texture_calls == 0

    dialog._target_combo.set_selector(AtomSelector.species("Co"))
    assert "Target unavailable" not in dialog._diagnostics.text()
    assert preview_calls == 0
    assert texture_calls == 0
    dialog.close()


def test_magnetic_texture_dialog_atom_target_selection_and_zero_atom_rejection(
    qapp, monkeypatch
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, _title, text: warnings.append(text),
    )
    structure = coo_structure()

    # Editing a texture whose species is missing preserves the selector and rejects accept until fixed.
    stale = MagneticComponent(
        component_id="stale-fe",
        label="Missing Fe",
        kind="texture",
        selector=AtomSelector.species("Fe"),
        terms=(FourierTerm((1.0, 0.0, 0.0), ComplexVector.from_vector([0.0, 0.0, 1.0])),),
        metadata={
            "type": "texture",
            "texture_mode": "hexagonal_skyrmion",
            "q_basis_rlu": [[0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.0]],
            "builder": {
                "amplitude": 1.0,
                "q_basis_vectors": [[0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.0]],
                "core_direction": [0.0, 0.0, -1.0],
                "cone_angle_degrees": 90.0,
                "skyrmion_type": "bloch",
                "helicity": 1,
                "square_background": 0.0,
            },
        },
    )
    dialog = MagneticTextureDialog(structure, component=stale)
    assert dialog.selector() == AtomSelector.species("Fe")
    assert dialog._target_combo.currentText() == "Element: Fe"
    assert "matches no atoms" in dialog._diagnostics.text()

    dialog.accept()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert len(warnings) == 1
    assert "matches no atoms" in warnings[0]

    # Repairing to All atoms, an existing element, or an equivalent site allows accepting.
    for target in (
        AtomSelector.all(),
        AtomSelector.species("Co"),
        AtomSelector.symmetry_equivalent(0),
    ):
        dialog._target_combo.set_selector(target)
        assert "Target unavailable" not in dialog._diagnostics.text()
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    dialog.close()

    # Unresolved symmetry-equivalent target is also preserved and rejected until repaired.
    broken_equiv = MagneticComponent(
        component_id="broken-equiv",
        label="Broken equiv",
        kind="texture",
        selector=AtomSelector.symmetry_equivalent(99),
        terms=stale.terms,
        metadata=stale.metadata,
    )
    equiv_dialog = MagneticTextureDialog(structure, component=broken_equiv)
    assert equiv_dialog.selector() == AtomSelector.symmetry_equivalent(99)
    assert "Target unavailable" in equiv_dialog._diagnostics.text()
    equiv_dialog.accept()
    assert equiv_dialog.result() != QDialog.DialogCode.Accepted
    equiv_dialog._target_combo.set_selector(AtomSelector.species("Co"))
    equiv_dialog.accept()
    assert equiv_dialog.result() == QDialog.DialogCode.Accepted
    equiv_dialog.close()

    # Stale out-of-range explicit indices (full or partial) are preserved and rejected until fixed.
    for bad_indices, preview_selection in (
        ((999,), ()),
        ((999,), (0, 2)),
        ((0, 999), (0,)),
    ):
        stale_idx = MagneticComponent(
            component_id="stale-indices",
            label="Stale indices",
            kind="texture",
            selector=AtomSelector.indices(bad_indices),
            terms=stale.terms,
            metadata=stale.metadata,
        )
        idx_dialog = MagneticTextureDialog(
            structure, selected_indices=preview_selection, component=stale_idx
        )
        assert idx_dialog.selector() == AtomSelector.indices(bad_indices)
        assert "(out of range)" in idx_dialog._target_combo.currentText()
        assert "Target unavailable" in idx_dialog._diagnostics.text()
        assert "out-of-range" in idx_dialog._diagnostics.text()
        idx_dialog.accept()
        assert idx_dialog.result() != QDialog.DialogCode.Accepted
        assert "out-of-range" in warnings[-1]
        idx_dialog._target_combo.set_selector(AtomSelector.species("Co"))
        idx_dialog.accept()
        assert idx_dialog.result() == QDialog.DialogCode.Accepted
        idx_dialog.close()

    # Empty host structure also rejects "All atoms" cleanly.
    empty = Structure(
        label="Empty",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=[],
        fractional_positions=[],
    )
    empty_dialog = MagneticTextureDialog(empty)
    empty_dialog.accept()
    assert empty_dialog.result() != QDialog.DialogCode.Accepted
    assert "matches no atoms" in warnings[-1]
    empty_dialog.close()


def test_magnetic_texture_dialog_uses_unit_suffix_and_sentence_case_headings(qapp) -> None:
    structure = coo_structure()
    dialog = MagneticTextureDialog(structure)

    labels = {label.text() for label in dialog.findChildren(QLabel)}
    assert "Add magnetic texture" in labels
    assert "μ<sub>B</sub>" in labels
    assert "Spin texture preview" in labels
    assert dialog._normalise_check.text() == "Normalise moment magnitude"
    assert [dialog._skyrmion_type.itemText(i) for i in range(dialog._skyrmion_type.count())] == [
        "Bloch",
        "Néel",
    ]
    add_buttons = dialog.findChild(QDialogButtonBox)
    assert add_buttons is not None
    add_ok = add_buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert add_ok is not None
    assert add_ok.text() == "Add texture"
    assert add_ok.isDefault() is True
    q_basis = dialog.q_basis_vectors()
    component = dialog.component(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0)), q_basis)
    dialog.close()

    edit_dialog = MagneticTextureDialog(structure, component=component)
    edit_buttons = edit_dialog.findChild(QDialogButtonBox)
    assert edit_buttons is not None
    edit_ok = edit_buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert edit_ok is not None
    assert edit_ok.text() == "Save texture"
    assert edit_ok.isDefault() is True
    edit_dialog.close()
