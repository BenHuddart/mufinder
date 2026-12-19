"""Tests for the Sample Editor dialog."""

from __future__ import annotations

import threading

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QLineEdit,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QWidget,
)

import mufinder.app.demagnetizing_dialogs as demagnetizing_dialogs_module
from mufinder.app import sample_editor_dialog as sample_editor_module
from mufinder.app import workflow_table_utils
from mufinder.app.blocking_call import BlockingCallCancelled
from mufinder.app.sample_editor_dialog import SampleEditorDialog
from mufinder.app.sample_photo_dialog import PREVIEW_DEBOUNCE_MS
from mufinder.science.demagnetization import (
    DemagnetizingSample,
    FourierDemagnetizingResult,
    clear_fourier_cache,
    demagnetizing_tensor,
)
from mufinder.science.magnetic_structure import MagneticStructureModel
from mufinder.services.magnetic_field_rows import (
    MagneticFieldRowStatus,
    add_manual_row,
    magnetic_field_row_status,
    store_row_field_result,
)
from mufinder.services.magnetic_samples import create_sample, demagnetizing_sample
from mufinder.services.magnetic_structures import create_magnetic_structure
from mufinder.services.project_service import ProjectService
from tests.support.field_results import field_result
from tests.support.magnetic_fields import (
    fake_sample_preview_canvas_class,
    feo_host_project,
    photo_plate_sample,
    z_moment_component,
)
from tests.support.qt import assert_tab_leaves_table

_FakeSampleCanvas = fake_sample_preview_canvas_class()


def _make_project(tmp_path):
    return feo_host_project(tmp_path, "SampleEditor")


def _make_dialog(monkeypatch, doc, host, **kwargs) -> SampleEditorDialog:
    monkeypatch.setattr(
        demagnetizing_dialogs_module, "_DemagnetizingPyVistaCanvas", _FakeSampleCanvas
    )
    return SampleEditorDialog(document=doc, source_structure=host, **kwargs)


def test_sample_editor_creates_names_and_displays_tensor_grid_for_shapes(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _make_project(tmp_path)
    dialog = _make_dialog(monkeypatch, doc, host, select_mode=True)
    dialog.show()
    qapp.processEvents()
    try:
        assert dialog._asset_table.rowCount() == 0
        # Decision B5: on a new valid draft, Save is enabled and Save as is disabled.
        assert dialog._save_button.isEnabled()
        assert not dialog._save_as_button.isEnabled()
        assert "Save this new sample first" in dialog._save_as_button.toolTip()
        # Default draft is Sphere with N = diag(1/3, 1/3, 1/3) and Tr N = 1.00000.
        assert dialog._tensor_cells[0][0].text() == "0.33333"
        assert dialog._tensor_cells[0][1].text() == "0.00000"
        assert "Tr N = 1.00000" in dialog._tensor_readout.text()
        assert dialog._sphere_hint.isVisibleTo(dialog)
        assert not dialog._orientation_mode.isVisibleTo(dialog)
        assert not dialog._directions_row.isVisibleTo(dialog)

        # Automatic name tracks shape changes while untouched.
        assert dialog._name_edit.text() == "Sphere"
        dialog._shape.setCurrentIndex(dialog._shape.findData("infinite_plate"))
        assert dialog._name_edit.text() == "Infinite plate"
        assert dialog._plate_normal_combo.isVisibleTo(dialog)
        assert not dialog._orientation_mode.isVisibleTo(dialog)
        assert not dialog._directions_row.isVisibleTo(dialog)
        dialog._plate_normal_combo.setCurrentIndex(dialog._plate_normal_combo.findData("a"))
        assert dialog._tensor_cells[0][0].text() == "1.00000"
        assert dialog._tensor_cells[2][2].text() == "0.00000"

        dialog._name_edit.setText("Thin plate x")
        plate = dialog._save_current()
        assert plate is not None
        assert dialog._status_label.text() == "Saved 'Thin plate x'"
        assert dialog._status_label.textFormat() == Qt.TextFormat.PlainText
        # Clean saved asset disables Save with tooltip and enables Save as.
        assert not dialog._save_button.isEnabled()
        assert dialog._save_button.toolTip() == "No unsaved changes."
        assert dialog._save_as_button.isEnabled()

        # Create a rectangular prism with crystal-direction orientation.
        dialog._new_asset()
        dialog._shape.setCurrentIndex(dialog._shape.findData("rectangular_prism"))
        assert dialog._prism_row.isVisibleTo(dialog)
        assert not dialog._directions_row.isVisibleTo(dialog)
        for box in (dialog._prism_a, dialog._prism_b, dialog._prism_c):
            assert box.suffix() == ""
        dialog._prism_a.setValue(2.0)
        dialog._prism_b.setValue(3.0)
        dialog._prism_c.setValue(6.0)
        dialog._orientation_mode.setCurrentIndex(dialog._orientation_mode.findData("directions"))
        assert dialog._directions_row.isVisibleTo(dialog)
        assert dialog._in_plane_group.isVisibleTo(dialog)
        for edit, val in zip(dialog._normal_inputs, ("1", "1", "1"), strict=True):
            edit.setText(val)
        for edit, val in zip(dialog._in_plane_inputs, ("1", "-1", "0"), strict=True):
            edit.setText(val)
        # Non-aligned orientation produces non-zero off-diagonal tensor entries.
        assert dialog._tensor_cells[0][1].text() != "0.00000"
        assert "Tr N = 1.00000" in dialog._tensor_readout.text()
        dialog._name_edit.setText("Rotated prism")
        prism = dialog._save_current()
        assert prism is not None

        rows = {
            dialog._asset_table.item(r, dialog._NAME_COLUMN).text(): (
                dialog._asset_table.item(r, dialog._SHAPE_COLUMN).text(),
                dialog._asset_table.item(r, dialog._USAGE_COLUMN).text(),
                dialog._asset_table.item(r, dialog._SHAPE_COLUMN).toolTip(),
            )
            for r in range(dialog._asset_table.rowCount())
        }
        assert set(rows) == {"Rotated prism", "Thin plate x"}
        assert rows["Rotated prism"][:2] == ("Rectangular prism", "Not used")
        assert "(1 1 1)" in rows["Rotated prism"][2]
        assert rows["Thin plate x"][:2] == ("Infinite plate", "Not used")
        assert "Cartesian x" in rows["Thin plate x"][2]
    finally:
        dialog._discard_confirmed = True
        dialog.close()


def test_sample_editor_infinite_plate_crystal_plane_and_legacy_preservation(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _make_project(tmp_path)
    mag = create_magnetic_structure(
        doc,
        name="Fe spins",
        model=MagneticStructureModel(components=(z_moment_component("fe1", "Fe1", 0),)),
    )
    # Legacy infinite_plate with plate_normal_axis="a", crystal directions, and no stored rotation.
    legacy = create_sample(
        doc,
        name="Legacy plate a",
        sample={
            "shape": "infinite_plate",
            "plate_normal_axis": "a",
            "normal_hkl": [1.0, 1.0, 0.0],
            "in_plane_uvw": [0.0, 0.0, 1.0],
            "rotation": None,
        },
    )
    row = add_manual_row(
        doc,
        (0.25, 0.25, 0.25),
        label="Legacy row",
        magnetic_structure_id=mag.id,
        sample_id=legacy.id,
    )
    store_row_field_result(
        doc, row.id, kind="commensurate", results=[field_result((0.0, 0.0, 0.1))]
    )
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED

    prompts: list[str] = []
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda _p, title, *_a, **_kw: prompts.append(title) or True,
    )

    dialog = _make_dialog(monkeypatch, doc, host, initial_sample_id=legacy.id, select_mode=True)
    dialog.show()
    qapp.processEvents()
    try:
        # Legacy plate displays under Saved rotation and preserves exact payload & tensor.
        assert dialog._plate_normal_combo.currentData() == "saved"
        assert not dialog._directions_row.isVisibleTo(dialog)
        assert not dialog._has_unsaved_changes()
        assert dialog._use_button.isEnabled()
        assert dialog._tensor_cells[2][2].text() == "1.00000"

        # Rename-only via clicking Save preserves ID, count, and legacy payload untouched.
        dialog._name_edit.setText("Legacy plate renamed")
        assert dialog._save_button.isEnabled()
        dialog._save_button.click()
        assert dialog.current_sample_id() == legacy.id
        assert len(doc.magnetic_samples) == 1
        saved_legacy = doc.magnetic_samples[legacy.id]
        assert saved_legacy.name == "Legacy plate renamed"
        assert saved_legacy.sample["plate_normal_axis"] == "a"
        assert saved_legacy.sample["normal_hkl"] == [1.0, 1.0, 0.0]
        assert saved_legacy.sample["rotation"] is None

        # Switching to Cartesian z and back to Saved rotation keeps the host-resolved rotation,
        # restores clean state (Use selected enabled), and keeps rename-only Save non-invalidating.
        dialog._plate_normal_combo.setCurrentIndex(dialog._plate_normal_combo.findData("c"))
        assert dialog._has_unsaved_changes()
        assert not dialog._use_button.isEnabled()
        assert dialog._tensor_cells[2][2].text() == "1.00000"
        dialog._plate_normal_combo.setCurrentIndex(dialog._plate_normal_combo.findData("saved"))
        assert dialog._sample_valid
        assert dialog._tensor_cells[2][2].text() == "1.00000"
        assert "Tensor unavailable" not in dialog._tensor_readout.text()
        assert not dialog._has_unsaved_changes()
        assert dialog._use_button.isEnabled()
        assert not dialog._save_button.isEnabled()

        dialog._name_edit.setText("Legacy plate final")
        dialog._save_button.click()
        assert prompts == []
        assert doc.magnetic_samples[legacy.id].sample["rotation"] is None
        assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED

        # Creating a new Crystal plane (h k l) plate hides In-plane [u v w] and sets N = n_hat n_hat^T.
        dialog._discard_confirmed = True
        dialog._new_asset()
        dialog._discard_confirmed = False
        dialog._shape.setCurrentIndex(dialog._shape.findData("infinite_plate"))
        dialog._plate_normal_combo.setCurrentIndex(
            dialog._plate_normal_combo.findData("directions")
        )
        assert dialog._directions_row.isVisibleTo(dialog)
        assert dialog._normal_group.isVisibleTo(dialog)
        assert not dialog._in_plane_group.isVisibleTo(dialog)
        assert not dialog._in_plane_label.isVisibleTo(dialog)
        assert (
            dialog._orientation_hint.text()
            == "Plate normal is perpendicular to (h k l); in-plane orientation does not affect N."
        )
        for edit, val in zip(dialog._normal_inputs, ("1", "1", "0"), strict=True):
            edit.setText(val)

        assert dialog._tensor_cells[0][0].text() == "0.50000"
        assert dialog._tensor_cells[0][1].text() == "0.50000"
        assert dialog._tensor_cells[2][2].text() == "0.00000"
        dialog._name_edit.setText("Plate (110)")
        dialog._save_button.click()
        created_id = dialog.current_sample_id()
        assert created_id is not None and created_id != legacy.id
        assert len(doc.magnetic_samples) == 2
        created = doc.magnetic_samples[created_id]
        assert created.sample["plate_normal_axis"] == "c"
        assert created.sample["normal_hkl"] == [1.0, 1.0, 0.0]
        assert created.sample["in_plane_uvw"] == [0.0, 0.0, 1.0]
    finally:
        dialog._discard_confirmed = True
        dialog.close()


def test_sample_editor_preserves_plate_in_plane_uvw_on_repick_and_round_trip(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _make_project(tmp_path)
    mag = create_magnetic_structure(
        doc,
        name="Fe spins",
        model=MagneticStructureModel(components=(z_moment_component("fe1", "Fe1", 0),)),
    )
    entry = create_sample(
        doc,
        name="Custom in-plane plate",
        sample=DemagnetizingSample.oriented(
            host.lattice_vectors,
            (0.0, 0.0, 1.0),
            (0.0, 1.0, 0.0),
            shape="infinite_plate",
            plate_normal_axis="c",
        ),
    )
    row = add_manual_row(
        doc,
        (0.25, 0.25, 0.25),
        label="Site 1",
        magnetic_structure_id=mag.id,
        sample_id=entry.id,
    )
    store_row_field_result(
        doc, row.id, kind="commensurate", results=[field_result((0.0, 0.0, 0.1))]
    )
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED

    dialog = _make_dialog(monkeypatch, doc, host, initial_sample_id=entry.id, select_mode=True)
    dialog.show()
    qapp.processEvents()
    try:
        assert dialog._plate_normal_combo.currentData() == "directions"
        assert not dialog._has_unsaved_changes()
        assert dialog._use_button.isEnabled()
        assert not dialog._save_button.isEnabled()

        # Re-picking the already-selected shape without a cancelled FFT keeps the asset clean.
        dialog._shape.activated.emit(dialog._shape.currentIndex())
        assert not dialog._has_unsaved_changes()
        assert dialog._use_button.isEnabled()
        assert not dialog._save_button.isEnabled()

        # Editing the normal away and back preserves the saved in_plane_uvw [0 1 0].
        dialog._normal_inputs[0].setText("1")
        assert dialog._has_unsaved_changes()
        assert not dialog._use_button.isEnabled()
        dialog._normal_inputs[0].setText("0")
        assert not dialog._has_unsaved_changes()
        assert dialog._use_button.isEnabled()
        assert not dialog._save_button.isEnabled()
        assert dialog.current_sample().in_plane_uvw == pytest.approx((0.0, 1.0, 0.0))

        # Renaming after the round-trip does not mark the completed row as edited.
        dialog._name_edit.setText("Custom in-plane plate renamed")
        dialog._save_button.click()
        assert doc.magnetic_samples[entry.id].sample["in_plane_uvw"] == [0.0, 1.0, 0.0]
        assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED
    finally:
        dialog._discard_confirmed = True
        dialog.close()


def test_sample_editor_preserves_high_precision_fractional_plate_normal_across_mode_switch(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _make_project(tmp_path)
    exact_normal = (0.123456789, 1.0, 0.0)
    custom_in_plane = (0.0, 0.0, 1.0)
    entry = create_sample(
        doc,
        name="Fractional plate",
        sample=DemagnetizingSample.oriented(
            host.lattice_vectors,
            exact_normal,
            custom_in_plane,
            shape="infinite_plate",
            plate_normal_axis="c",
        ),
    )

    dialog = _make_dialog(monkeypatch, doc, host, initial_sample_id=entry.id, select_mode=True)
    dialog.show()
    qapp.processEvents()
    try:
        assert dialog._plate_normal_combo.currentData() == "directions"
        assert not dialog._has_unsaved_changes()
        assert dialog._use_button.isEnabled()

        # Switch to Cartesian z and back to Crystal plane (h k l) without editing any index:
        # both the 9-digit normal and the saved in-plane direction stay intact and clean.
        dialog._plate_normal_combo.setCurrentIndex(dialog._plate_normal_combo.findData("c"))
        assert dialog._has_unsaved_changes()
        dialog._plate_normal_combo.setCurrentIndex(
            dialog._plate_normal_combo.findData("directions")
        )
        resolved = dialog.current_sample()
        assert resolved.normal_hkl == pytest.approx(exact_normal, rel=0.0, abs=1e-12)
        assert resolved.in_plane_uvw == pytest.approx(custom_in_plane, rel=0.0, abs=1e-12)
        assert not dialog._has_unsaved_changes()
        assert dialog._use_button.isEnabled()
        assert not dialog._save_button.isEnabled()
    finally:
        dialog._discard_confirmed = True
        dialog.close()


def test_sample_editor_displays_voxel_grid_uses_singular_voxel_and_launches_photo_dialog(
    qapp, tmp_path, monkeypatch
) -> None:
    clear_fourier_cache()
    try:
        _service, doc, host = _make_project(tmp_path)
        one_voxel = DemagnetizingSample.voxel_grid(np.ones((1, 1, 1), dtype=bool), spacing=1.0)
        saved_voxel = create_sample(doc, name="Single voxel", sample=one_voxel)

        dialog = _make_dialog(monkeypatch, doc, host, initial_sample_id=saved_voxel.id)
        try:
            assert dialog._asset_table.item(0, dialog._SHAPE_COLUMN).text() == "Voxel grid"
            assert dialog._shape.currentData() == "voxel_grid"
            assert "1 voxel in a" in dialog._tensor_readout.text()
            assert "1 voxels" not in dialog._tensor_readout.text()

            # Switch to Plate from photo without an outline: Save disabled until photo is chosen.
            dialog._new_asset()
            dialog._shape.setCurrentIndex(dialog._shape.findData("image_plate"))
            assert not dialog._save_button.isEnabled()
            assert not dialog._save_as_button.isEnabled()
            assert dialog._tensor_cells[0][0].text() == "–"

            chosen_plate = photo_plate_sample()

            class _FakePhotoDialog:
                def __init__(self, _sample, _parent=None) -> None:
                    pass

                def exec(self) -> int:
                    return int(QDialog.DialogCode.Accepted)

                def selected_sample(self) -> DemagnetizingSample:
                    return chosen_plate

                def deleteLater(self) -> None:
                    pass

            monkeypatch.setattr(sample_editor_module, "SamplePhotoDialog", _FakePhotoDialog)
            dialog._photo_button.click()
            assert dialog._save_button.isEnabled()
            assert not dialog._save_as_button.isEnabled()
            assert "FFT box" in dialog._tensor_readout.text()

            dialog._name_edit.setText("Photo crystal")
            saved_photo = dialog._save_current()
            assert saved_photo is not None
            assert saved_photo.sample["shape"] == "image_plate"
        finally:
            dialog.close()
    finally:
        clear_fourier_cache()


def test_sample_editor_preserves_sub_spinbox_precision_on_load_rename_and_orientation_edit(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _make_project(tmp_path)
    tiny_axes = (0.00003, 0.00008, 0.00014)
    entry = create_sample(
        doc,
        name="Micro crystal",
        sample=DemagnetizingSample(shape="ellipsoid", semi_axes=tiny_axes),
    )

    dialog = _make_dialog(monkeypatch, doc, host, initial_sample_id=entry.id, select_mode=True)
    try:
        # Before any user edit, Use selected is enabled and the exact geometry is preserved.
        assert dialog._use_button.isEnabled()
        assert not dialog._has_unsaved_changes()
        assert dialog.current_sample().semi_axes == pytest.approx(tiny_axes)

        # Rename-only Save leaves the exact sub-0.0001 semi-axes untouched.
        dialog._name_edit.setText("Micro crystal renamed")
        assert not dialog._use_button.isEnabled()
        saved = dialog._save_current()
        assert saved is not None
        assert saved.name == "Micro crystal renamed"
        assert demagnetizing_sample(saved).semi_axes == pytest.approx(tiny_axes)
        assert dialog._use_button.isEnabled()

        # Changing ONLY orientation preserves all three exact API-saved semi-axes.
        dialog._orientation_mode.setCurrentIndex(dialog._orientation_mode.findData("directions"))
        for edit, val in zip(dialog._normal_inputs, ("1", "1", "1"), strict=True):
            edit.setText(val)
        for edit, val in zip(dialog._in_plane_inputs, ("1", "-1", "0"), strict=True):
            edit.setText(val)
        oriented = dialog._save_current()
        assert oriented is not None
        assert demagnetizing_sample(oriented).semi_axes == pytest.approx(tiny_axes)
        assert demagnetizing_sample(oriented).normal_hkl == pytest.approx((1.0, 1.0, 1.0))

        # Editing only semi-axis a preserves the exact untouched b and c values.
        dialog._ellipsoid_a.setValue(0.0005)
        updated = dialog._save_current()
        assert updated is not None
        assert demagnetizing_sample(updated).semi_axes == pytest.approx((0.0005, 0.00008, 0.00014))
    finally:
        dialog.close()


def test_sample_editor_opens_api_saved_sphere_with_crystal_directions_without_rotation(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _make_project(tmp_path)
    entry = create_sample(
        doc,
        name="Directional sphere",
        sample={
            "shape": "sphere",
            "normal_hkl": [0.0, 0.0, 1.0],
            "in_plane_uvw": [1.0, 0.0, 0.0],
            "rotation": None,
        },
    )

    dialog = _make_dialog(monkeypatch, doc, host, initial_sample_id=entry.id, select_mode=True)
    try:
        assert dialog._tensor_cells[0][0].text() == "0.33333"
        assert dialog._tensor_cells[1][1].text() == "0.33333"
        assert dialog._tensor_cells[2][2].text() == "0.33333"
        assert "Tr N = 1.00000" in dialog._tensor_readout.text()
        assert dialog._use_button.isEnabled()

        # Renaming leaves the saved payload intact.
        dialog._name_edit.setText("Directional sphere 2")
        saved = dialog._save_current()
        assert saved is not None
        assert saved.sample["normal_hkl"] == [0.0, 0.0, 1.0]
        assert saved.sample["in_plane_uvw"] == [1.0, 0.0, 0.0]
    finally:
        dialog.close()


def test_sample_editor_select_mode_and_use_selected(qapp, tmp_path, monkeypatch) -> None:
    _service, doc, host = _make_project(tmp_path)
    first = create_sample(doc, name="Sphere A", sample=DemagnetizingSample(shape="sphere"))
    second = create_sample(
        doc,
        name="Ellipsoid B",
        sample=DemagnetizingSample(shape="ellipsoid", semi_axes=(2.0, 1.0, 1.0)),
    )

    dialog = _make_dialog(
        monkeypatch,
        doc,
        host,
        initial_sample_id=second.id,
        select_mode=True,
    )
    try:
        assert dialog.current_sample_id() == second.id
        assert dialog._use_button.isVisibleTo(dialog)
        assert dialog._use_button.isEnabled()
        assert dialog._use_button.isDefault()

        # Editing name without saving disables Use selected and makes Save the default.
        dialog._name_edit.setText("Ellipsoid B renamed")
        assert not dialog._use_button.isEnabled()
        assert dialog._save_button.isDefault()
        dialog._name_edit.setText("Ellipsoid B")
        assert dialog._use_button.isEnabled()

        # Editing semi-axis without saving disables Use selected.
        dialog._ellipsoid_a.setValue(3.0)
        assert not dialog._use_button.isEnabled()
        assert "Save" in dialog._use_button.toolTip()

        assert dialog._save_current() is not None
        assert dialog._use_button.isEnabled()
        dialog._use_button.click()
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert dialog.selected_sample_id() == second.id
        assert first.id != second.id
    finally:
        dialog.close()

    dialog_manage = _make_dialog(monkeypatch, doc, host, select_mode=False)
    try:
        assert not dialog_manage._use_button.isVisibleTo(dialog_manage)
        assert dialog_manage._close_button.isDefault()
    finally:
        dialog_manage.close()


def test_sample_editor_protects_unsaved_edits_before_leaving_draft(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _make_project(tmp_path)
    first = create_sample(
        doc, name="First", sample=DemagnetizingSample(shape="ellipsoid", semi_axes=(2.0, 1.0, 1.0))
    )
    second = create_sample(doc, name="Second", sample=DemagnetizingSample(shape="sphere"))

    prompts: list[tuple[str, str, str]] = []
    answer = [False]

    def fake_confirm(_parent, title, text, detail="", accept_label="Remove", reject_label="Cancel"):
        prompts.append((title, accept_label, reject_label))
        return answer[0]

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", fake_confirm)

    dialog = _make_dialog(monkeypatch, doc, host, initial_sample_id=first.id)
    dialog.show()
    qapp.processEvents()
    try:
        dialog._ellipsoid_a.setValue(4.0)
        assert dialog._has_unsaved_changes()

        dialog._asset_table.selectRow(1)
        assert dialog.current_sample_id() == first.id
        assert workflow_table_utils.selected_table_rows(dialog._asset_table) == (0,)

        dialog._new_button.click()
        assert dialog.current_sample_id() == first.id

        dialog._duplicate_button.click()
        assert len(doc.magnetic_samples) == 2

        QTest.keyClick(dialog, Qt.Key.Key_Escape)
        assert dialog.isVisible()
        assert not dialog.viewers_shut_down()

        assert dialog.close() is False
        assert dialog.isVisible()
        assert not dialog.viewers_shut_down()
        assert len(prompts) == 5
        assert prompts[0] == ("Discard unsaved changes", "Discard changes", "Keep editing")

        answer[0] = True
        dialog._asset_table.selectRow(1)
        assert dialog.current_sample_id() == second.id
        assert dialog._name_edit.text() == "Second"

        # Clicking New on a dirty saved asset prompts ONCE (not twice).
        prompts.clear()
        dialog._name_edit.setText("Second dirty")
        dialog._new_button.click()
        assert len(prompts) == 1
        assert dialog.current_sample_id() is None
        assert not dialog._has_unsaved_changes()

        # User deselection (Ctrl-click) on a dirty saved asset prompts once:
        # declining restores selection, confirming transitions to a fresh draft.
        dialog._asset_table.selectRow(0)
        assert dialog.current_sample_id() == first.id
        dialog._ellipsoid_a.setValue(5.0)
        prompts.clear()
        answer[0] = False
        dialog._asset_table.selectionModel().clearSelection()
        assert len(prompts) == 1
        assert dialog.current_sample_id() == first.id

        answer[0] = True
        dialog._asset_table.selectionModel().clearSelection()
        assert len(prompts) == 2
        assert dialog.current_sample_id() is None
        assert not dialog._has_unsaved_changes()
    finally:
        answer[0] = True
        dialog.close()


def test_sample_editor_does_not_redraw_preview_and_aborts_real_fft_when_closed(
    qapp, tmp_path, monkeypatch
) -> None:
    clear_fourier_cache()
    try:
        _service, doc, host = _make_project(tmp_path)
        dialog = _make_dialog(monkeypatch, doc, host)
        dialog.show()
        qapp.processEvents()

        assert isinstance(dialog._preview, _FakeSampleCanvas)
        dialog._plate_sample = photo_plate_sample()

        started = threading.Event()
        stopped_flags: list[bool] = []

        def _slow_fourier(_sample, should_cancel=None):
            started.set()
            for _ in range(200):
                if should_cancel is not None and should_cancel():
                    stopped_flags.append(True)
                    return FourierDemagnetizingResult(
                        tensor=np.eye(3, dtype=float) / 3.0,
                        trace=1.0,
                        box_shape=(8, 8, 8),
                        voxel_count=12,
                    )
                threading.Event().wait(0.01)
            stopped_flags.append(False)
            return FourierDemagnetizingResult(
                tensor=np.eye(3, dtype=float) / 3.0,
                trace=1.0,
                box_shape=(8, 8, 8),
                voxel_count=12,
            )

        monkeypatch.setattr(sample_editor_module, "fourier_demagnetizing_result", _slow_fourier)
        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_kw: True)
        real_run = sample_editor_module.run_blocking_call
        monkeypatch.setattr(
            sample_editor_module,
            "run_blocking_call",
            lambda *args, **kwargs: real_run(*args, busy_delay_seconds=0.05, **kwargs),
        )

        close_poller = QTimer()
        close_poller.setInterval(10)

        def _close_when_started() -> None:
            if started.is_set():
                close_poller.stop()
                dialog.close()

        close_poller.timeout.connect(_close_when_started)
        close_poller.start()

        samples_before = len(dialog._preview.samples)
        try:
            dialog._shape.setCurrentIndex(dialog._shape.findData("image_plate"))
            qapp.processEvents()
        finally:
            close_poller.stop()

        assert dialog.viewers_shut_down()
        assert dialog._preview.shutdown_count == 1
        assert not dialog._preview_timer.isActive()
        assert len(dialog._preview.samples) == samples_before
        assert [
            w
            for w in QApplication.topLevelWidgets()
            if isinstance(w, QProgressDialog) and w.isVisible()
        ] == []
    finally:
        clear_fourier_cache()


def test_sample_editor_confirms_cancelling_slow_tensor_calculation(
    qapp, tmp_path, monkeypatch
) -> None:
    clear_fourier_cache()
    try:
        _service, doc, host = _make_project(tmp_path)
        dialog = _make_dialog(monkeypatch, doc, host)
        dialog._plate_sample = photo_plate_sample()

        release = threading.Event()
        prompts: list[tuple[str, str, str]] = []

        def _slow_fourier(_sample, should_cancel=None):
            release.wait(5)
            return FourierDemagnetizingResult(
                tensor=np.eye(3, dtype=float) / 3.0,
                trace=1.0,
                box_shape=(8, 8, 8),
                voxel_count=16,
            )

        def _decline_then_finish(
            _parent, title, _text, detail="", accept_label="", reject_label=""
        ):
            prompts.append((title, accept_label, reject_label))
            # Release after multiple busy-dialog poll ticks so a stale wasCanceled()
            # flag would deterministically re-trigger a second prompt.
            QTimer.singleShot(80, release.set)
            return False

        poller = QTimer()
        poller.setInterval(10)
        cancelled_once = [False]

        def _cancel_own_busy_dialog() -> None:
            if cancelled_once[0]:
                poller.stop()
                return
            for w in QApplication.topLevelWidgets():
                if isinstance(w, QProgressDialog) and w.isVisible() and w.parentWidget() is dialog:
                    cancelled_once[0] = True
                    poller.stop()
                    w.cancel()
                    return

        poller.timeout.connect(_cancel_own_busy_dialog)

        monkeypatch.setattr(sample_editor_module, "fourier_demagnetizing_result", _slow_fourier)
        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _decline_then_finish)
        real_run = sample_editor_module.run_blocking_call
        monkeypatch.setattr(
            sample_editor_module,
            "run_blocking_call",
            lambda *args, **kwargs: real_run(*args, busy_delay_seconds=0.05, **kwargs),
        )

        poller.start()
        try:
            dialog._shape.setCurrentIndex(dialog._shape.findData("image_plate"))
            assert prompts == [
                (
                    "Cancel tensor calculation",
                    "Cancel calculation",
                    workflow_table_utils.DONT_CANCEL_TEXT,
                )
            ]
            assert dialog._sample_valid
            assert "16 voxels" in dialog._tensor_readout.text()
        finally:
            poller.stop()
            release.set()
            dialog._discard_confirmed = True
            dialog.close()
    finally:
        clear_fourier_cache()


def test_sample_editor_controls_do_not_clip_horizontally_at_minimum_size(
    designed_text_scale, tmp_path, monkeypatch
) -> None:
    qapp = designed_text_scale
    _service, doc, host = _make_project(tmp_path)
    sphere = create_sample(
        doc,
        name="Isotropic sphere",
        sample=DemagnetizingSample(shape="sphere"),
    )
    sample = create_sample(
        doc,
        name="cuboid_sample",
        sample=DemagnetizingSample(
            shape="rectangular_prism",
            prism_lengths=(1.0, 2.0, 3.0),
            normal_hkl=(0, 0, 1),
            in_plane_uvw=(1, 0, 0),
        ),
    )
    add_manual_row(doc, (0.25, 0.25, 0.25), label="Row 1", sample_id=sample.id)
    assert sphere.id != sample.id
    dialog = _make_dialog(monkeypatch, doc, host, select_mode=True)
    dialog.show()
    qapp.processEvents()
    try:
        name_text_px = dialog._asset_table.fontMetrics().horizontalAdvance("Isotropic sphere")
        # At default 1160x700, Name fits comfortably without elision or horizontal overflow.
        dialog.resize(1160, 700)
        qapp.processEvents()
        assert dialog._asset_table.columnWidth(dialog._NAME_COLUMN) >= name_text_px + 20
        assert dialog._asset_table.horizontalScrollBar().maximum() == 0

        # At minimum 960x620, "Isotropic sphere" still fits with zero elision and zero overflow.
        dialog.resize(960, 620)
        qapp.processEvents()
        assert dialog._asset_table.columnWidth(dialog._NAME_COLUMN) >= name_text_px + 16
        assert dialog._asset_table.horizontalScrollBar().maximum() == 0

        # Left library panel buttons fit without clipping.
        for btn in (dialog._new_button, dialog._duplicate_button, dialog._delete_button):
            assert btn.width() >= btn.minimumSizeHint().width()
            right_in_library = btn.mapTo(dialog._library_panel, QPoint(btn.width(), 0)).x()
            assert right_in_library <= dialog._library_panel.width()

        for shape_key in (
            "sphere",
            "infinite_plate",
            "ellipsoid",
            "rectangular_prism",
            "image_plate",
        ):
            dialog._shape.setCurrentIndex(dialog._shape.findData(shape_key))
            if shape_key == "infinite_plate":
                dialog._plate_normal_combo.setCurrentIndex(
                    dialog._plate_normal_combo.findData("directions")
                )
            elif shape_key != "sphere":
                dialog._orientation_mode.setCurrentIndex(
                    dialog._orientation_mode.findData("directions")
                )
            qapp.processEvents()
            for control in dialog._editor_panel.findChildren(QWidget):
                if not isinstance(control, (QComboBox, QDoubleSpinBox, QLineEdit, QPushButton)):
                    continue
                if not control.isVisible():
                    continue
                bottom_right = control.mapTo(
                    dialog._editor_panel, QPoint(control.width(), control.height())
                )
                assert bottom_right.x() <= dialog._editor_panel.width() + 1, (
                    f"{shape_key}: {control.accessibleName() or control.objectName()} "
                    f"clipped horizontally ({bottom_right.x()} > {dialog._editor_panel.width()})"
                )
                assert bottom_right.y() <= dialog._editor_panel.height() + 1, (
                    f"{shape_key}: {control.accessibleName() or control.objectName()} "
                    f"clipped vertically ({bottom_right.y()} > {dialog._editor_panel.height()})"
                )
            for label in (
                dialog._sphere_hint,
                dialog._orientation_hint,
                dialog._tensor_readout,
                dialog._plate_summary,
                dialog._relative_lengths_hint,
            ):
                if label.isVisible() and label.text():
                    assert label.height() >= label.heightForWidth(label.width()), (
                        f"{shape_key}: wrapped label clipped: {label.text()!r}"
                    )
    finally:
        dialog._discard_confirmed = True
        dialog.close()


@pytest.mark.parametrize("light_theme_at_text_scale", [1.0, 1.5], ids=["x1", "x1.5"], indirect=True)
def test_sample_editor_geometry_controls_stay_readable_at_large_text_scale(
    qapp, tmp_path, monkeypatch, light_theme_at_text_scale
) -> None:
    _service, doc, host = _make_project(tmp_path)
    dialog = _make_dialog(monkeypatch, doc, host, select_mode=True)
    dialog.show()
    dialog.resize(960, 620)
    qapp.processEvents()
    try:
        dialog._shape.setCurrentIndex(dialog._shape.findData("rectangular_prism"))
        dialog._orientation_mode.setCurrentIndex(dialog._orientation_mode.findData("directions"))
        for edit, val in zip(dialog._normal_inputs, ("1", "1", "0"), strict=True):
            edit.setText(val)
        for edit, val in zip(dialog._in_plane_inputs, ("1", "0", "0"), strict=True):
            edit.setText(val)
        qapp.processEvents()

        # Spinboxes, combo boxes, and line edits never compress below their natural height,
        # and wrapped hints always receive their full heightForWidth.
        for control in dialog._geometry_group.findChildren(QWidget):
            if not isinstance(control, (QComboBox, QDoubleSpinBox, QLineEdit, QPushButton)):
                continue
            if not control.isVisible():
                continue
            assert control.height() >= control.sizeHint().height(), (
                f"scale={light_theme_at_text_scale}: {control.accessibleName() or control.text()} "
                f"compressed ({control.height()} < {control.sizeHint().height()})"
            )
        assert dialog._orientation_hint.height() >= dialog._orientation_hint.heightForWidth(
            dialog._orientation_hint.width()
        )
        tensor_rect = QRect(
            dialog._tensor_group.mapTo(dialog, QPoint(0, 0)), dialog._tensor_group.size()
        )
        preview_rect = QRect(dialog._preview.mapTo(dialog, QPoint(0, 0)), dialog._preview.size())
        geom_rect = QRect(
            dialog._geometry_scroll.mapTo(dialog, QPoint(0, 0)), dialog._geometry_scroll.size()
        )
        assert not tensor_rect.intersects(preview_rect)
        assert not geom_rect.intersects(tensor_rect)
        assert not geom_rect.intersects(preview_rect)
        if light_theme_at_text_scale == 1.0:
            assert dialog._geometry_scroll.verticalScrollBar().maximum() == 0
            assert dialog._geometry_scroll.horizontalScrollBar().maximum() == 0
    finally:
        dialog._discard_confirmed = True
        dialog.close()


def test_sample_editor_confirms_save_when_completed_rows_will_flip_to_edited(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _make_project(tmp_path)
    mag = create_magnetic_structure(
        doc,
        name="Fe spins",
        model=MagneticStructureModel(components=(z_moment_component("fe1", "Fe1", 0),)),
    )
    entry = create_sample(
        doc,
        name="Needle",
        sample=DemagnetizingSample(shape="ellipsoid", semi_axes=(1.0, 1.0, 5.0)),
    )
    row = add_manual_row(
        doc,
        (0.25, 0.25, 0.25),
        label="Site 1",
        magnetic_structure_id=mag.id,
        sample_id=entry.id,
    )
    store_row_field_result(
        doc, row.id, kind="commensurate", results=[field_result((0.0, 0.0, 0.1))]
    )
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED

    prompts: list[tuple[str, str, str, str]] = []
    answer = [False]

    def fake_confirm(parent, title, text, detail="", accept_label="Remove", **_kwargs):
        prompts.append((title, text, detail, accept_label))
        return answer[0]

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", fake_confirm)

    dialog = _make_dialog(monkeypatch, doc, host)
    try:
        assert dialog._asset_table.item(0, dialog._USAGE_COLUMN).text() == "Used by 1 row"

        # Rename only: no confirmation needed, row stays COMPLETED.
        dialog._name_edit.setText("Long needle")
        assert dialog._save_current() is not None
        assert prompts == []
        assert doc.magnetic_samples[entry.id].name == "Long needle"
        assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED

        # Geometry change: asks confirmation; declining keeps sample and COMPLETED status.
        dialog._ellipsoid_c.setValue(8.0)
        assert dialog._save_current() is None
        assert len(prompts) == 1
        assert "1 completed row" in prompts[0][1]
        assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED

        # Accepting updates sample and flips row to EDITED.
        answer[0] = True
        assert dialog._save_current() is not None
        assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.EDITED
        assert demagnetizing_sample(doc.magnetic_samples[entry.id]).semi_axes == pytest.approx(
            (1.0, 1.0, 8.0)
        )
    finally:
        dialog.close()


def test_sample_editor_duplicates_saved_sample(qapp, tmp_path, monkeypatch) -> None:
    _service, doc, host = _make_project(tmp_path)
    entry = create_sample(
        doc,
        name="Disk",
        sample=DemagnetizingSample(shape="ellipsoid", semi_axes=(4.0, 4.0, 0.5)),
    )
    dialog = _make_dialog(monkeypatch, doc, host)
    try:
        dup = dialog._duplicate_current()
        assert dup is not None
        assert dup.id != entry.id
        assert dup.name == "Disk copy"
        assert dialog._status_label.text() == "Duplicated as 'Disk copy'"
        assert dialog._asset_table.rowCount() == 2
        assert dialog.current_sample_id() == dup.id
    finally:
        dialog.close()


@pytest.mark.parametrize(
    "trigger",
    [
        lambda d: d._delete_button.click(),
        lambda d: QTest.keyClick(d._asset_table, Qt.Key.Key_Delete),
        lambda d: QTest.keyClick(d._asset_table, Qt.Key.Key_Backspace),
    ],
    ids=["button", "delete_key", "backspace_key"],
)
def test_sample_editor_delete_confirms_and_clears_in_use_rows(
    qapp, tmp_path, monkeypatch, trigger
) -> None:
    _service, doc, host = _make_project(tmp_path)
    entry = create_sample(doc, name="Used sphere", sample=DemagnetizingSample(shape="sphere"))
    row1 = add_manual_row(doc, (0.25, 0.25, 0.25), label="Row 1", sample_id=entry.id)
    row2 = add_manual_row(doc, (0.5, 0.5, 0.5), label="Row 2", sample_id=entry.id)

    prompts: list[tuple[str, str, str, str]] = []
    answer = [False]

    def fake_confirm(parent, title, text, detail="", accept_label="Remove", **_kwargs):
        prompts.append((title, text, detail, accept_label))
        return answer[0]

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", fake_confirm)

    dialog = _make_dialog(monkeypatch, doc, host)
    dialog.show()
    qapp.processEvents()
    try:
        assert dialog._asset_table.item(0, dialog._USAGE_COLUMN).text() == "Used by 2 rows"

        # Backspace inside the Name field edits text rather than triggering deletion.
        dialog._name_edit.setFocus()
        dialog._name_edit.setCursorPosition(len(dialog._name_edit.text()))
        QTest.keyClick(dialog._name_edit, Qt.Key.Key_Backspace)
        assert prompts == []
        assert dialog._name_edit.text() == "Used spher"
        dialog._name_edit.setText("Used sphere")

        dialog._asset_table.setFocus()
        qapp.processEvents()
        trigger(dialog)
        assert len(prompts) == 1
        assert "2 calculation rows" in prompts[0][2]
        assert entry.id in doc.magnetic_samples
        assert doc.magnetic_field_rows[row1.id].sample_id == entry.id

        answer[0] = True
        trigger(dialog)
        assert entry.id not in doc.magnetic_samples
        assert doc.magnetic_field_rows[row1.id].sample_id is None
        assert doc.magnetic_field_rows[row2.id].sample_id is None
        assert dialog._asset_table.rowCount() == 0
        assert dialog._status_label.text() == "Deleted 'Used sphere'; cleared 2 rows"
    finally:
        answer[0] = True
        dialog.close()


def test_sample_editor_validates_names_orientation_and_missing_host(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _make_project(tmp_path)
    create_sample(doc, name="Existing", sample=DemagnetizingSample(shape="sphere"))
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(lambda _p, title, text: warnings.append((title, text))),
    )

    dialog = _make_dialog(monkeypatch, doc, host)
    try:
        dialog._new_asset()
        dialog._name_edit.setText("")
        assert dialog._save_current() is None
        assert "must not be empty" in warnings[-1][1]

        dialog._name_edit.setText("Existing")
        assert dialog._save_current() is None
        assert "already exists" in warnings[-1][1]

        # Invalid parallel crystal directions disable Save and clear tensor grid.
        dialog._shape.setCurrentIndex(dialog._shape.findData("ellipsoid"))
        dialog._orientation_mode.setCurrentIndex(dialog._orientation_mode.findData("directions"))
        for edit, val in zip(dialog._normal_inputs, ("0", "0", "1"), strict=True):
            edit.setText(val)
        for edit, val in zip(dialog._in_plane_inputs, ("0", "0", "1"), strict=True):
            edit.setText(val)
        assert not dialog._save_button.isEnabled()
        assert not dialog._save_as_button.isEnabled()
        assert dialog._tensor_cells[0][0].text() == "–"
        assert "Orientation unavailable:" in dialog._orientation_hint.text()
    finally:
        dialog.close()

    service2 = ProjectService()
    empty_doc = service2.create_project(tmp_path / "empty.mufinder", "Empty")
    monkeypatch.setattr(
        demagnetizing_dialogs_module, "_DemagnetizingPyVistaCanvas", _FakeSampleCanvas
    )
    dialog_no_host = SampleEditorDialog(document=empty_doc)
    try:
        assert not dialog_no_host._new_button.isEnabled()
        assert not dialog_no_host._save_button.isEnabled()
        assert not dialog_no_host._save_as_button.isEnabled()
    finally:
        dialog_no_host.close()


@pytest.mark.parametrize(
    "finish",
    [
        lambda d: d._use_button.click(),
        lambda d: d.reject(),
        lambda d: QTest.keyClick(d, Qt.Key.Key_Escape),
        lambda d: d.close(),
    ],
    ids=["accept", "reject", "escape", "close"],
)
def test_sample_editor_shuts_pyvista_canvas_once_however_closed(
    qapp, tmp_path, monkeypatch, finish
) -> None:
    _service, doc, host = _make_project(tmp_path)
    create_sample(doc, name="Sphere", sample=DemagnetizingSample(shape="sphere"))
    dialog = _make_dialog(monkeypatch, doc, host, select_mode=True)
    dialog.show()
    qapp.processEvents()

    finish(dialog)
    assert isinstance(dialog._preview, _FakeSampleCanvas)
    assert dialog._preview.shutdown_count == 1
    assert dialog.viewers_shut_down()
    assert not dialog._preview_timer.isActive()
    dialog.close()
    assert dialog._preview.shutdown_count == 1


def test_sample_editor_return_key_presses_safe_default_synchronously_and_clicks_focused_button_once(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _make_project(tmp_path)
    dialog = _make_dialog(monkeypatch, doc, host)
    dialog.show()
    qapp.processEvents()
    try:
        dialog._name_edit.setText("Crystal 1")
        assert dialog._save_button.isDefault()
        dialog._name_edit.setFocus()
        QTest.keyClick(dialog._name_edit, Qt.Key.Key_Return)
        assert dialog._asset_table.rowCount() == 1
        assert dialog._asset_table.item(0, dialog._NAME_COLUMN).text() == "Crystal 1"
        assert not dialog._save_button.isEnabled()
        assert dialog._save_as_button.isEnabled()
        assert dialog._close_button.isDefault()

        # Save as clones the saved sample under a new name, leaving the original untouched.
        dialog._name_edit.setText("Crystal 1 copy")
        assert dialog._save_button.isEnabled()
        assert dialog._save_as_button.isEnabled()
        dialog._save_as_button.click()
        assert dialog._asset_table.rowCount() == 2

        dialog._new_asset()
        dialog._name_edit.setText("Crystal 2")
        dialog._save_button.setFocus()
        for auto_repeat in (False, True, True):
            event = QKeyEvent(
                QEvent.Type.KeyPress,
                Qt.Key.Key_Return,
                Qt.KeyboardModifier.NoModifier,
                autorep=auto_repeat,
            )
            QApplication.sendEvent(dialog._save_button, event)
        assert dialog._asset_table.rowCount() == 3
        assert_tab_leaves_table(dialog._asset_table)

        # Pressing Enter on Close executes synchronously; no deferred click fires after dismissal.
        dialog._new_asset()
        dialog._name_edit.setText("Unsaved draft")
        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_kw: True)
        dialog._close_button.setFocus()
        QTest.keyClick(dialog._close_button, Qt.Key.Key_Return)
        assert len(doc.magnetic_samples) == 3
    finally:
        dialog._discard_confirmed = True
        dialog.close()


def test_sample_editor_orientation_warnings_saved_rotation_principal_reuse_and_debounce(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _make_project(tmp_path)
    rotation = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    rotated = create_sample(
        doc,
        name="API rotated",
        sample=DemagnetizingSample(shape="ellipsoid", semi_axes=(1.0, 2.0, 3.0), rotation=rotation),
    )

    dialog = _make_dialog(monkeypatch, doc, host, initial_sample_id=rotated.id)
    dialog.show()
    qapp.processEvents()
    try:
        # Saved rotation without crystal directions is preserved cleanly.
        assert dialog._orientation_mode.currentData() == "saved"
        assert "saved without crystal directions" in dialog._orientation_hint.text()
        assert not dialog._directions_row.isVisibleTo(dialog)
        expected = demagnetizing_tensor(demagnetizing_sample(rotated))
        assert dialog._tensor_cells[0][0].text() == f"{expected[0, 0]:.5f}"

        # Switching to Crystal directions reuses the principal tensor across orientation edits
        # and reports non-orthogonal angles.
        calls: list[DemagnetizingSample] = []
        original = sample_editor_module.principal_demagnetizing_tensor
        monkeypatch.setattr(
            sample_editor_module,
            "principal_demagnetizing_tensor",
            lambda s: calls.append(s) or original(s),
        )
        dialog._orientation_mode.setCurrentIndex(dialog._orientation_mode.findData("directions"))
        for edit, val in zip(dialog._normal_inputs, ("1", "1", "0"), strict=True):
            edit.setText(val)
        for edit, val in zip(dialog._in_plane_inputs, ("1", "0", "0"), strict=True):
            edit.setText(val)
        assert "45.00°" in dialog._orientation_hint.text()
        assert len(calls) == 0  # principal tensor already cached for (1, 2, 3)

        # Multiple dimension edits debounce preview redraws to a single update.
        before_previews = len(dialog._preview.samples)
        for val in (3.5, 4.0, 4.5):
            dialog._ellipsoid_c.setValue(val)
        assert len(dialog._preview.samples) == before_previews
        QTest.qWait(2 * PREVIEW_DEBOUNCE_MS)
        assert len(dialog._preview.samples) == before_previews + 1
        assert dialog._preview.samples[-1][0].semi_axes[2] == pytest.approx(4.5)
    finally:
        dialog._discard_confirmed = True
        dialog.close()


def test_sample_editor_narrow_outline_warning_and_cancelled_tensor_retry(
    qapp, tmp_path, monkeypatch
) -> None:
    clear_fourier_cache()
    try:
        _service, doc, host = _make_project(tmp_path)
        narrow = create_sample(
            doc,
            name="Narrow plate",
            sample=DemagnetizingSample.image_plate(
                np.ones((64, 64), dtype=bool), (1.0, 0.02), 0.002
            ),
        )
        dialog = _make_dialog(monkeypatch, doc, host, initial_sample_id=narrow.id)
        try:
            assert "The outline is only 5 voxels across" in dialog._tensor_readout.text()
            assert dialog._sample_valid
        finally:
            dialog.close()

        # Cancelling a Fourier tensor allows retrying by re-picking the same shape.
        plate = create_sample(doc, name="Photo plate", sample=photo_plate_sample())
        runs: list[int] = []
        answers: list[Exception] = [BlockingCallCancelled("cancelled")]

        def _run(_parent, op, **_kwargs):
            runs.append(1)
            if answers:
                raise answers.pop()
            return op()

        monkeypatch.setattr(sample_editor_module, "run_blocking_call", _run)
        dialog2 = _make_dialog(monkeypatch, doc, host, initial_sample_id=plate.id)
        try:
            assert runs == [1]
            assert "cancelled" in dialog2._tensor_readout.text()
            assert not dialog2._sample_valid
            dialog2._shape.activated.emit(dialog2._shape.currentIndex())
            assert runs == [1, 1]
            assert dialog2._sample_valid
            assert "Tr N = 1.00000" in dialog2._tensor_readout.text()
        finally:
            dialog2._discard_confirmed = True
            dialog2.close()
    finally:
        clear_fourier_cache()


def test_sample_editor_syncs_in_plane_direction_widgets_after_saving_crystal_plane_plate(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _make_project(tmp_path)
    dialog = _make_dialog(monkeypatch, doc, host, select_mode=True)
    dialog.show()
    qapp.processEvents()
    try:
        dialog._shape.setCurrentIndex(dialog._shape.findData("infinite_plate"))
        dialog._plate_normal_combo.setCurrentIndex(
            dialog._plate_normal_combo.findData("directions")
        )
        for edit, val in zip(dialog._normal_inputs, ("1", "2", "1"), strict=True):
            edit.setText(val)
        dialog._name_edit.setText("Plate 121")
        dialog._save_button.click()

        saved_id = dialog.current_sample_id()
        assert saved_id is not None
        assert doc.magnetic_samples[saved_id].sample["in_plane_uvw"] == [-2.0, 1.0, 0.0]

        # Switch to an oriented ellipsoid: visible [u v w] inputs must match current_sample()
        # and the displayed tensor grid.
        dialog._shape.setCurrentIndex(dialog._shape.findData("ellipsoid"))
        dialog._ellipsoid_a.setValue(4.0)
        dialog._ellipsoid_b.setValue(2.0)
        dialog._ellipsoid_c.setValue(0.5)
        dialog._orientation_mode.setCurrentIndex(dialog._orientation_mode.findData("directions"))

        visible_normal = tuple(float(edit.text()) for edit in dialog._normal_inputs)
        visible_in_plane = tuple(float(edit.text()) for edit in dialog._in_plane_inputs)
        assert visible_normal == pytest.approx((1.0, 2.0, 1.0))
        assert visible_in_plane == pytest.approx((-2.0, 1.0, 0.0))
        assert dialog.current_sample().normal_hkl == pytest.approx(visible_normal)
        assert dialog.current_sample().in_plane_uvw == pytest.approx(visible_in_plane)

        expected_tensor = demagnetizing_tensor(
            DemagnetizingSample.oriented(
                host.lattice_vectors,
                visible_normal,
                visible_in_plane,
                shape="ellipsoid",
                semi_axes=(4.0, 2.0, 0.5),
            )
        )
        for r in range(3):
            for c in range(3):
                val = 0.0 if abs(expected_tensor[r, c]) < 5e-6 else expected_tensor[r, c]
                assert dialog._tensor_cells[r][c].text() == f"{val:.5f}"

        # Editing only w updates from the visible baseline without splicing stale text.
        dialog._in_plane_inputs[2].setText("1")
        edited_in_plane = tuple(float(edit.text()) for edit in dialog._in_plane_inputs)
        assert edited_in_plane == pytest.approx((-2.0, 1.0, 1.0))
        assert dialog.current_sample().in_plane_uvw == pytest.approx(edited_in_plane)

        dialog._name_edit.setText("Oriented ellipsoid")
        dialog._save_as_button.click()
        copy_id = dialog.current_sample_id()
        assert copy_id is not None and copy_id != saved_id
        assert doc.magnetic_samples[copy_id].sample["in_plane_uvw"] == [-2.0, 1.0, 1.0]
    finally:
        dialog._discard_confirmed = True
        dialog.close()


def test_sample_editor_syncs_dimension_spinboxes_after_saving_other_shape(
    qapp, tmp_path, monkeypatch
) -> None:
    clear_fourier_cache()
    try:
        _service, doc, host = _make_project(tmp_path)
        dialog = _make_dialog(monkeypatch, doc, host, select_mode=True)
        dialog.show()
        qapp.processEvents()
        try:
            dialog._shape.setCurrentIndex(dialog._shape.findData("ellipsoid"))
            dialog._ellipsoid_a.setValue(5.0)
            dialog._ellipsoid_b.setValue(2.0)
            dialog._ellipsoid_c.setValue(0.5)

            dialog._shape.setCurrentIndex(dialog._shape.findData("rectangular_prism"))
            dialog._prism_a.setValue(6.0)
            dialog._prism_b.setValue(3.0)
            dialog._prism_c.setValue(1.0)

            chosen_plate = photo_plate_sample()

            class _FakePhotoDialog:
                def __init__(self, _sample, _parent=None) -> None:
                    pass

                def exec(self) -> int:
                    return int(QDialog.DialogCode.Accepted)

                def selected_sample(self) -> DemagnetizingSample:
                    return chosen_plate

                def deleteLater(self) -> None:
                    pass

            monkeypatch.setattr(sample_editor_module, "SamplePhotoDialog", _FakePhotoDialog)
            dialog._shape.setCurrentIndex(dialog._shape.findData("image_plate"))
            dialog._photo_button.click()
            dialog._name_edit.setText("Photo sample")
            dialog._save_button.click()
            assert dialog.current_sample_id() is not None

            # Switch back to Ellipsoid: spinbox values must match current_sample() and tensor grid.
            dialog._shape.setCurrentIndex(dialog._shape.findData("ellipsoid"))
            visible_semi_axes = (
                dialog._ellipsoid_a.value(),
                dialog._ellipsoid_b.value(),
                dialog._ellipsoid_c.value(),
            )
            assert visible_semi_axes == pytest.approx((1.0, 1.0, 1.0))
            assert dialog.current_sample().semi_axes == pytest.approx(visible_semi_axes)
            assert dialog._tensor_cells[0][0].text() == "0.33333"
            assert dialog._tensor_cells[2][2].text() == "0.33333"

            # Switch to Rectangular prism: spinbox values must also match current_sample().
            dialog._shape.setCurrentIndex(dialog._shape.findData("rectangular_prism"))
            visible_prism = (
                dialog._prism_a.value(),
                dialog._prism_b.value(),
                dialog._prism_c.value(),
            )
            assert visible_prism == pytest.approx((1.0, 1.0, 1.0))
            assert dialog.current_sample().prism_lengths == pytest.approx(visible_prism)
            assert dialog._tensor_cells[0][0].text() == "0.33333"

            # Also verify Save as resets hidden dimension spinboxes to the saved copy's baseline.
            dialog._prism_a.setValue(4.0)
            dialog._prism_b.setValue(2.0)
            dialog._prism_c.setValue(1.0)
            dialog._shape.setCurrentIndex(dialog._shape.findData("sphere"))
            dialog._name_edit.setText("Sphere copy")
            dialog._save_as_button.click()
            assert dialog._plate_sample.plate_mask is None
            assert dialog._photo_button.text() == "From photo…"
            dialog._shape.setCurrentIndex(dialog._shape.findData("rectangular_prism"))
            assert (
                dialog._prism_a.value(),
                dialog._prism_b.value(),
                dialog._prism_c.value(),
            ) == pytest.approx(dialog.current_sample().prism_lengths)
        finally:
            dialog._discard_confirmed = True
            dialog.close()
    finally:
        clear_fourier_cache()


def test_sample_editor_syncs_normal_inputs_after_saving_legacy_saved_rotation_plate(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _make_project(tmp_path)
    legacy = create_sample(
        doc,
        name="Legacy plate z-normal",
        sample={
            "shape": "infinite_plate",
            "plate_normal_axis": "a",
            "rotation": None,
            "normal_hkl": [0.0, 0.0, 1.0],
            "in_plane_uvw": [1.0, 0.0, 0.0],
        },
    )
    dialog = _make_dialog(monkeypatch, doc, host, initial_sample_id=legacy.id, select_mode=True)
    dialog.show()
    qapp.processEvents()
    try:
        assert dialog._plate_normal_combo.currentData() == "saved"

        dialog._plate_normal_combo.setCurrentIndex(
            dialog._plate_normal_combo.findData("directions")
        )
        for edit, val in zip(dialog._normal_inputs, ("1", "1", "1"), strict=True):
            edit.setText(val)

        dialog._plate_normal_combo.setCurrentIndex(dialog._plate_normal_combo.findData("saved"))
        dialog._name_edit.setText("Legacy plate z-normal renamed")
        dialog._save_button.click()

        saved_legacy = doc.magnetic_samples[legacy.id]
        assert saved_legacy.sample["rotation"] is None
        assert saved_legacy.sample["plate_normal_axis"] == "a"
        assert saved_legacy.sample["normal_hkl"] == [0.0, 0.0, 1.0]

        # Switching back to Crystal plane (h k l) must display the saved (0, 0, 1) normal,
        # matching current_sample() and the tensor grid.
        dialog._plate_normal_combo.setCurrentIndex(
            dialog._plate_normal_combo.findData("directions")
        )
        visible_normal = tuple(float(edit.text()) for edit in dialog._normal_inputs)
        assert visible_normal == pytest.approx((0.0, 0.0, 1.0))
        assert dialog.current_sample().normal_hkl == pytest.approx(visible_normal)
        assert dialog._tensor_cells[0][0].text() == "0.00000"
        assert dialog._tensor_cells[2][2].text() == "1.00000"

        # Editing one index updates cleanly from the visible (0, 0, 1) baseline to (1, 0, 1).
        dialog._normal_inputs[0].setText("1")
        assert dialog.current_sample().normal_hkl == pytest.approx((1.0, 0.0, 1.0))
        assert dialog._tensor_cells[0][0].text() == "0.50000"
        assert dialog._tensor_cells[2][2].text() == "0.50000"
    finally:
        dialog._discard_confirmed = True
        dialog.close()
