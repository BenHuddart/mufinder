"""Tests for the Sample Editor dialog."""

from __future__ import annotations

import threading

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, Qt, QTimer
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
from mufinder.app.sample_editor_dialog import SampleEditorDialog
from mufinder.science.demagnetization import (
    DemagnetizingSample,
    FourierDemagnetizingResult,
    clear_fourier_cache,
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
from tests.support.magnetic_field_sites import feo_host_structure
from tests.support.magnetic_fields import (
    fake_sample_preview_canvas_class,
    photo_plate_sample,
    z_moment_component,
)
from tests.support.qt import assert_tab_leaves_table

_FakeSampleCanvas = fake_sample_preview_canvas_class()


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
    finally:
        clear_fourier_cache()


def test_sample_editor_preserves_sub_spinbox_precision_on_load_and_rename(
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
    finally:
        answer[0] = True
        dialog.close()


def test_sample_editor_does_not_redraw_preview_when_closed_during_fft(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _make_project(tmp_path)
    dialog = _make_dialog(monkeypatch, doc, host)
    dialog.show()
    qapp.processEvents()

    assert isinstance(dialog._preview, _FakeSampleCanvas)
    dialog._plate_sample = photo_plate_sample()

    def _close_during_fft(parent, _op, **_kwargs):
        # Simulate close arriving while run_blocking_call pumps events.
        parent.close()
        return FourierDemagnetizingResult(
            tensor=np.eye(3, dtype=float) / 3.0,
            trace=1.0,
            box_shape=(8, 8, 8),
            voxel_count=12,
        )

    monkeypatch.setattr(sample_editor_module, "run_blocking_call", _close_during_fft)
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_kw: True)

    samples_before = len(dialog._preview.samples)
    dialog._shape.setCurrentIndex(dialog._shape.findData("image_plate"))
    qapp.processEvents()

    assert dialog.viewers_shut_down()
    assert dialog._preview.shutdown_count == 1
    assert not dialog._preview_timer.isActive()
    assert len(dialog._preview.samples) == samples_before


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
            QTimer.singleShot(20, release.set)
            return False

        def _cancel_busy_dialog() -> None:
            dialogs = [
                w
                for w in QApplication.topLevelWidgets()
                if isinstance(w, QProgressDialog) and w.isVisible()
            ]
            if dialogs:
                dialogs[0].cancel()
            else:
                QTimer.singleShot(10, _cancel_busy_dialog)

        monkeypatch.setattr(sample_editor_module, "fourier_demagnetizing_result", _slow_fourier)
        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _decline_then_finish)
        real_run = sample_editor_module.run_blocking_call
        monkeypatch.setattr(
            sample_editor_module,
            "run_blocking_call",
            lambda *args, **kwargs: real_run(*args, busy_delay_seconds=0.05, **kwargs),
        )

        QTimer.singleShot(0, _cancel_busy_dialog)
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
            release.set()
            dialog.close()
    finally:
        clear_fourier_cache()


def test_sample_editor_controls_do_not_clip_horizontally_at_minimum_size(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _make_project(tmp_path)
    dialog = _make_dialog(monkeypatch, doc, host, select_mode=True)
    dialog.resize(960, 620)
    dialog.show()
    qapp.processEvents()
    try:
        viewport = dialog._controls_scroll.viewport()
        for shape_key in (
            "sphere",
            "infinite_plate",
            "ellipsoid",
            "rectangular_prism",
            "image_plate",
        ):
            dialog._shape.setCurrentIndex(dialog._shape.findData(shape_key))
            if shape_key != "sphere":
                dialog._orientation_mode.setCurrentIndex(
                    dialog._orientation_mode.findData("directions")
                )
            qapp.processEvents()
            for control in dialog._controls_scroll.widget().findChildren(QWidget):
                if not isinstance(control, (QComboBox, QDoubleSpinBox, QLineEdit, QPushButton)):
                    continue
                if not control.isVisible():
                    continue
                right_in_viewport = control.mapTo(viewport, QPoint(control.width(), 0)).x()
                assert right_in_viewport <= viewport.width(), (
                    f"{shape_key}: {control.accessibleName() or control.objectName()} "
                    f"clipped ({right_in_viewport} > {viewport.width()})"
                )
    finally:
        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_kw: True)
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


def test_sample_editor_return_key_presses_safe_default_and_clicks_focused_button_once(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _make_project(tmp_path)
    dialog = _make_dialog(monkeypatch, doc, host)
    dialog.show()
    qapp.processEvents()
    try:
        dialog._name_edit.setText("Crystal 1")
        assert dialog._save_as_button.isDefault()
        dialog._name_edit.setFocus()
        QTest.keyClick(dialog._name_edit, Qt.Key.Key_Return)
        QTest.qWait(150)
        assert dialog._asset_table.rowCount() == 1
        assert dialog._asset_table.item(0, dialog._NAME_COLUMN).text() == "Crystal 1"

        dialog._new_asset()
        dialog._name_edit.setText("Crystal 2")
        dialog._save_as_button.setFocus()
        for auto_repeat in (False, True, True):
            event = QKeyEvent(
                QEvent.Type.KeyPress,
                Qt.Key.Key_Return,
                Qt.KeyboardModifier.NoModifier,
                autorep=auto_repeat,
            )
            QApplication.sendEvent(dialog._save_as_button, event)
        QTest.qWait(150)
        assert dialog._asset_table.rowCount() == 2
        assert_tab_leaves_table(dialog._asset_table)
    finally:
        dialog.close()
