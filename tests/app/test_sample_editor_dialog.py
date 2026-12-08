"""Tests for the Sample Editor dialog."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox, QWidget

import mufinder.app.demagnetizing_dialogs as demagnetizing_dialogs_module
from mufinder.app import sample_editor_dialog as sample_editor_module
from mufinder.app import workflow_table_utils
from mufinder.app.sample_editor_dialog import SampleEditorDialog
from mufinder.science.demagnetization import DemagnetizingSample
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
from tests.support.magnetic_field_sites import feo_host_structure
from tests.support.magnetic_fields import photo_plate_sample, z_moment_component
from tests.support.qt import assert_tab_leaves_table


class _FakeSampleCanvas(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.samples: list[tuple[DemagnetizingSample, object]] = []
        self.shutdown_count = 0

    def set_sample(self, sample: DemagnetizingSample, lattice_vectors=None) -> None:
        self.samples.append((sample, lattice_vectors))

    def shutdown(self) -> None:
        self.shutdown_count += 1


def _make_project(tmp_path):
    service = ProjectService()
    doc = service.create_project(tmp_path / "sample_editor.mufinder", "SampleEditor")
    host = feo_host_structure()
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    return service, doc, host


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
    try:
        assert dialog._asset_table.rowCount() == 0
        assert not dialog._save_button.isEnabled()
        assert dialog._save_as_button.isEnabled()
        # Default draft is Sphere with N = diag(1/3, 1/3, 1/3) and Tr N = 1.00000.
        assert dialog._tensor_cells[0][0].text() == "0.33333"
        assert dialog._tensor_cells[0][1].text() == "0.00000"
        assert "Tr N = 1.00000" in dialog._tensor_readout.text()
        assert not dialog._orientation_mode.isEnabled()

        # Automatic name tracks shape changes while untouched.
        assert dialog._name_edit.text() == "Sphere"
        dialog._shape.setCurrentIndex(dialog._shape.findData("infinite_plate"))
        assert dialog._name_edit.text() == "Infinite plate"
        assert dialog._orientation_mode.isEnabled()
        dialog._plate_axis_combo.setCurrentIndex(dialog._plate_axis_combo.findData("a"))
        assert dialog._tensor_cells[0][0].text() == "1.00000"
        assert dialog._tensor_cells[2][2].text() == "0.00000"

        dialog._name_edit.setText("Thin plate a")
        plate = dialog._save_as_asset()
        assert plate is not None
        assert dialog._status_label.text() == "Saved 'Thin plate a'"
        assert dialog._status_label.textFormat() == Qt.TextFormat.PlainText

        # Create a rectangular prism with crystal-direction orientation.
        dialog._new_asset()
        dialog._shape.setCurrentIndex(dialog._shape.findData("rectangular_prism"))
        dialog._prism_a.setValue(2.0)
        dialog._prism_b.setValue(3.0)
        dialog._prism_c.setValue(6.0)
        dialog._orientation_mode.setCurrentIndex(dialog._orientation_mode.findData("directions"))
        for edit, val in zip(dialog._normal_inputs, ("1", "1", "1"), strict=True):
            edit.setText(val)
        for edit, val in zip(dialog._in_plane_inputs, ("1", "-1", "0"), strict=True):
            edit.setText(val)
        # Non-aligned orientation produces non-zero off-diagonal tensor entries.
        assert dialog._tensor_cells[0][1].text() != "0.00000"
        assert "Tr N = 1.00000" in dialog._tensor_readout.text()
        dialog._name_edit.setText("Rotated prism")
        prism = dialog._save_as_asset()
        assert prism is not None

        rows = {
            dialog._asset_table.item(r, dialog._NAME_COLUMN).text(): (
                dialog._asset_table.item(r, dialog._SHAPE_COLUMN).text(),
                dialog._asset_table.item(r, dialog._ORIENTATION_COLUMN).text(),
                dialog._asset_table.item(r, dialog._USAGE_COLUMN).text(),
            )
            for r in range(dialog._asset_table.rowCount())
        }
        assert rows == {
            "Rotated prism": ("Rectangular prism", "(1 1 1)", "Not used"),
            "Thin plate a": ("Infinite plate", "Aligned", "Not used"),
        }
    finally:
        dialog.close()


def test_sample_editor_displays_voxel_grid_and_launches_photo_dialog(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _make_project(tmp_path)
    voxel_sample = DemagnetizingSample.voxel_grid(np.ones((4, 4, 4), dtype=bool), spacing=1.0)
    saved_voxel = create_sample(doc, name="API voxels", sample=voxel_sample)

    dialog = _make_dialog(monkeypatch, doc, host, initial_sample_id=saved_voxel.id)
    try:
        assert dialog._asset_table.item(0, dialog._SHAPE_COLUMN).text() == "Voxel grid"
        assert dialog._shape.currentData() == "voxel_grid"
        assert "FFT box" in dialog._tensor_readout.text()

        # Switch to Plate from photo without an outline: Save as disabled until photo is chosen.
        dialog._new_asset()
        dialog._shape.setCurrentIndex(dialog._shape.findData("image_plate"))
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
        assert dialog._save_as_button.isEnabled()
        assert "FFT box" in dialog._tensor_readout.text()

        dialog._name_edit.setText("Photo crystal")
        saved_photo = dialog._save_as_asset()
        assert saved_photo is not None
        assert saved_photo.sample["shape"] == "image_plate"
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
    finally:
        dialog_manage.close()


def test_sample_editor_confirms_save_when_completed_rows_will_flip_to_edited(
    qapp, tmp_path, monkeypatch
) -> None:
    from mufinder.science.magnetic_structure import MagneticStructureModel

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
        lambda d: d._delete_shortcuts[0].activated.emit(),
        lambda d: d._delete_shortcuts[1].activated.emit(),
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
    try:
        assert dialog._asset_table.item(0, dialog._USAGE_COLUMN).text() == "Used by 2 rows"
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
        assert dialog._save_as_asset() is None
        assert "must not be empty" in warnings[-1][1]

        dialog._name_edit.setText("Existing")
        assert dialog._save_as_asset() is None
        assert "already exists" in warnings[-1][1]

        # Invalid parallel crystal directions disable Save as and clear tensor grid.
        dialog._shape.setCurrentIndex(dialog._shape.findData("ellipsoid"))
        dialog._orientation_mode.setCurrentIndex(dialog._orientation_mode.findData("directions"))
        for edit, val in zip(dialog._normal_inputs, ("0", "0", "1"), strict=True):
            edit.setText(val)
        for edit, val in zip(dialog._in_plane_inputs, ("0", "0", "1"), strict=True):
            edit.setText(val)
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


def test_sample_editor_return_key_does_not_fire_new_from_name_and_clicks_focused_button_once(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _make_project(tmp_path)
    dialog = _make_dialog(monkeypatch, doc, host)
    dialog.show()
    qapp.processEvents()
    try:
        dialog._name_edit.setText("Crystal 1")
        dialog._name_edit.setFocus()
        QTest.keyClick(dialog._name_edit, Qt.Key.Key_Return)
        assert dialog._name_edit.text() == "Crystal 1"
        assert dialog.isVisible()

        dialog._save_as_button.setFocus()
        for auto_repeat in (False, True, True):
            event = QKeyEvent(
                QEvent.Type.KeyPress,
                Qt.Key.Key_Return,
                Qt.KeyboardModifier.NoModifier,
                autorep=auto_repeat,
            )
            QApplication.sendEvent(dialog._save_as_button, event)
        assert dialog._asset_table.rowCount() == 1
        assert_tab_leaves_table(dialog._asset_table)
    finally:
        dialog.close()
