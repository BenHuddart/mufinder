"""Tests for the Magnetic Structure Manager dialog."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

from mufinder.app import workflow_table_utils
from mufinder.app.magnetic_structure_manager_dialog import MagneticStructureManagerDialog
from mufinder.science.magnetic_structure import (
    AtomSelector,
    MagneticStructureModel,
    build_collinear_component,
)
from mufinder.services.magnetic_field_rows import (
    MagneticFieldRowStatus,
    add_manual_row,
    magnetic_field_row_status,
    store_row_field_result,
)
from mufinder.services.magnetic_structures import (
    create_magnetic_structure,
    magnetic_structure_model,
)
from mufinder.services.project_service import ProjectService
from tests.support.field_results import field_result
from tests.support.magnetic_fields import collinear_waves_model, feo_host_project


def _make_project(tmp_path, *, with_spins: bool = True):
    return feo_host_project(tmp_path, "MagManager", with_spins=with_spins)


def _simple_model(moment: float = 2.0) -> MagneticStructureModel:
    return MagneticStructureModel(
        components=(
            build_collinear_component(
                label="Fe1",
                selector=AtomSelector.indices([0]),
                q_coeff=(0.0, 0.0, 0.0),
                moment=(0.0, 0.0, moment),
            ),
        )
    )


def _incommensurate_model() -> MagneticStructureModel:
    return collinear_waves_model((0.1731, 0.0, 0.0))


def _near_rational_model() -> MagneticStructureModel:
    return collinear_waves_model((0.3333, 0.0, 0.0))


def test_manager_creates_names_and_lists_magnetic_structures(qapp, tmp_path) -> None:
    _service, doc, host = _make_project(tmp_path)
    dialog = MagneticStructureManagerDialog(document=doc, source_structure=host, select_mode=True)
    try:
        assert dialog._asset_table.rowCount() == 0
        # Decision B5: on a new valid draft, Save is enabled & default, Save as & Use selected are disabled.
        assert dialog._save_button.isEnabled()
        assert dialog._save_button.isDefault()
        assert not dialog._save_as_button.isEnabled()
        assert dialog._save_as_button.toolTip() == "Save this new magnetic structure first."
        assert not dialog._use_button.isEnabled()
        assert dialog._use_button.toolTip() == "Save this magnetic structure before using it."

        # Clearing Name disables Save and falls back to Close as default.
        dialog._name_edit.setText("   ")
        assert not dialog._save_button.isEnabled()
        assert "Enter a name" in dialog._save_button.toolTip()
        assert dialog._close_button.isDefault()

        dialog._name_edit.setText("Collinear Fe")
        dialog._builder._set_model(_simple_model())
        assert dialog._save_button.isEnabled()
        assert dialog._save_button.isDefault()
        saved = dialog._save_current()
        assert saved is not None
        assert saved.id in doc.magnetic_structures
        assert dialog._asset_table.rowCount() == 1
        assert [
            dialog._asset_table.horizontalHeaderItem(col).text()
            for col in (dialog._NAME_COLUMN, dialog._ORDER_COLUMN, dialog._USAGE_COLUMN)
        ] == ["Name", "Order", "Usage"]
        assert dialog._asset_table.item(0, dialog._NAME_COLUMN).text() == "Collinear Fe"
        assert dialog._asset_table.item(0, dialog._ORDER_COLUMN).text() == "commensurate"
        assert (
            dialog._asset_table.item(0, dialog._ORDER_COLUMN).toolTip()
            == "commensurate — 1 component."
        )
        assert dialog._asset_table.item(0, dialog._USAGE_COLUMN).text() == "Not used"
        assert dialog._status_label.text() == "Saved 'Collinear Fe'"
        assert dialog._status_label.textFormat() == Qt.TextFormat.PlainText
        # Clean saved asset: Save disabled ("No unsaved changes."), Save as & Use selected enabled.
        assert not dialog._save_button.isEnabled()
        assert dialog._save_button.toolTip() == "No unsaved changes."
        assert dialog._save_as_button.isEnabled()
        assert dialog._use_button.isEnabled()
        assert dialog._use_button.isDefault()

        # Save as on a clean saved asset with unchanged Name creates a unique copy cleanly.
        copy_saved = dialog._save_as_asset()
        assert copy_saved is not None
        assert copy_saved.id != saved.id
        assert copy_saved.name == "Collinear Fe copy"
        assert dialog._asset_table.rowCount() == 2

        # Incommensurate and empty structures report their order accurately.
        dialog._new_asset()
        dialog._name_edit.setText("Helix")
        dialog._builder._set_model(_incommensurate_model())
        assert dialog._save_current() is not None

        dialog._new_asset()
        dialog._name_edit.setText("Empty draft")
        assert dialog._save_current() is not None

        orders = {
            dialog._asset_table.item(r, dialog._NAME_COLUMN).text(): (
                dialog._asset_table.item(r, dialog._ORDER_COLUMN).text(),
                dialog._asset_table.item(r, dialog._ORDER_COLUMN).toolTip(),
            )
            for r in range(dialog._asset_table.rowCount())
        }
        assert orders == {
            "Collinear Fe": ("commensurate", "commensurate — 1 component."),
            "Collinear Fe copy": ("commensurate", "commensurate — 1 component."),
            "Empty draft": ("empty", "empty — 0 components."),
            "Helix": ("incommensurate", "incommensurate — 1 component."),
        }
    finally:
        dialog.close()


def test_manager_selects_initial_structure_and_returns_selection(qapp, tmp_path) -> None:
    _service, doc, host = _make_project(tmp_path)
    first = create_magnetic_structure(doc, name="Alpha", model=_simple_model(1.0))
    second = create_magnetic_structure(doc, name="Beta", model=_simple_model(3.0))

    dialog = MagneticStructureManagerDialog(
        document=doc,
        source_structure=host,
        initial_structure_id=second.id,
        select_mode=True,
    )
    try:
        assert dialog.current_structure_id() == second.id
        assert dialog._name_edit.text() == "Beta"
        assert dialog._use_button.isVisibleTo(dialog)
        assert dialog._use_button.isEnabled()
        assert dialog._use_button.isDefault()

        # Unsaved rename disables Use selected and shifts the default button to Save.
        dialog._name_edit.setText("Beta renamed")
        assert not dialog._use_button.isEnabled()
        assert dialog._save_button.isDefault()
        dialog._name_edit.setText("Beta")
        assert dialog._use_button.isEnabled()

        # Unsaved model edits disable Use selected until saved.
        dialog._builder._set_model(_simple_model(5.0))
        assert not dialog._use_button.isEnabled()
        assert "Save" in dialog._use_button.toolTip()

        # Saving re-enables Use selected; clicking accepts and returns the selected id.
        assert dialog._save_current() is not None
        assert dialog._use_button.isEnabled()
        dialog._use_button.click()
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert dialog.selected_magnetic_structure_id() == second.id
        assert first.id != second.id
    finally:
        dialog.close()


def test_manager_hides_use_selected_when_not_in_select_mode(qapp, tmp_path) -> None:
    _service, doc, host = _make_project(tmp_path)
    # On a new draft, Save is enabled and default; once saved (clean), Close becomes default.
    dialog = MagneticStructureManagerDialog(document=doc, source_structure=host, select_mode=False)
    try:
        assert not dialog._use_button.isVisibleTo(dialog)
        assert dialog._save_button.isEnabled()
        assert dialog._save_button.isDefault()

        assert dialog._save_current() is not None
        assert not dialog._save_button.isEnabled()
        assert dialog._close_button.isDefault()
    finally:
        dialog.close()


def test_manager_confirms_save_when_completed_rows_will_flip_to_edited_or_incomplete(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _make_project(tmp_path)
    entry = create_magnetic_structure(doc, name="AFM", model=_simple_model(2.0))
    row = add_manual_row(doc, (0.25, 0.25, 0.25), label="Site 1", magnetic_structure_id=entry.id)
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

    dialog = MagneticStructureManagerDialog(document=doc, source_structure=host)
    try:
        assert dialog._asset_table.item(0, dialog._USAGE_COLUMN).text() == "Used by 1 row"

        # Renaming without changing the model does not invalidate completed rows.
        dialog._name_edit.setText("AFM renamed")
        assert dialog._save_current() is not None
        assert prompts == []
        assert doc.magnetic_structures[entry.id].name == "AFM renamed"
        assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED

        # Disabling/removing the last component warns that the row will become incomplete.
        dialog._builder._set_model(MagneticStructureModel())
        assert dialog._save_current() is None
        assert len(prompts) == 1
        assert "incomplete" in prompts[-1][1]
        assert "cannot be recalculated" in prompts[-1][2]
        assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED

        # Changing the model asks for confirmation for edited; declining keeps saved model intact.
        dialog._builder._set_model(_simple_model(4.0))
        assert dialog._save_current() is None
        assert len(prompts) == 2
        assert "1 completed row" in prompts[-1][1]
        assert "edited" in prompts[-1][1]
        assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED

        # Accepting updates the model and flips the completed row to edited.
        answer[0] = True
        assert dialog._save_current() is not None
        assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.EDITED
        assert magnetic_structure_model(doc.magnetic_structures[entry.id]).components[0].terms[
            0
        ].coefficient.real[2] == pytest.approx(4.0)
    finally:
        dialog.close()


def test_manager_rename_only_save_preserves_unsnapped_propagation_vector(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _make_project(tmp_path)
    entry = create_magnetic_structure(doc, name="Unsnapped", model=_near_rational_model())
    row = add_manual_row(doc, (0.25, 0.25, 0.25), label="Site 1", magnetic_structure_id=entry.id)
    store_row_field_result(
        doc, row.id, kind="incommensurate", results=[field_result((0.0, 0.0, 0.1))]
    )
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED

    prompts: list[str] = []
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda *_args, **_kwargs: prompts.append("prompted") or False,
    )

    dialog = MagneticStructureManagerDialog(document=doc, source_structure=host)
    try:
        dialog._name_edit.setText("Unsnapped renamed")
        saved = dialog._save_current()
        assert saved is not None
        assert prompts == []
        assert saved.name == "Unsnapped renamed"
        assert magnetic_structure_model(saved).q_basis_rlu[0] == pytest.approx((0.3333, 0.0, 0.0))
        assert dialog._status_label.text() == "Saved 'Unsnapped renamed'"
        assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED
    finally:
        dialog.close()


def test_manager_protects_unsaved_edits_before_leaving_draft(qapp, tmp_path, monkeypatch) -> None:
    _service, doc, host = _make_project(tmp_path)
    first = create_magnetic_structure(doc, name="Alpha", model=_simple_model(1.0))
    second = create_magnetic_structure(doc, name="Beta", model=_simple_model(3.0))

    prompts: list[tuple[str, str, str]] = []
    answer = [False]

    def fake_confirm(_parent, title, text, detail="", accept_label="Remove", reject_label="Cancel"):
        prompts.append((title, accept_label, reject_label))
        return answer[0]

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", fake_confirm)

    dialog = MagneticStructureManagerDialog(
        document=doc, source_structure=host, initial_structure_id=first.id
    )
    dialog.show()
    qapp.processEvents()
    try:
        dialog._name_edit.setText("Alpha edited")
        assert dialog._has_unsaved_changes()

        # Declining discard blocks switching rows, New, Duplicate, From host spins, Escape, and Close.
        dialog._asset_table.selectRow(1)
        assert dialog.current_structure_id() == first.id
        assert workflow_table_utils.selected_table_rows(dialog._asset_table) == (0,)
        assert dialog._name_edit.text() == "Alpha edited"

        dialog._new_button.click()
        assert dialog.current_structure_id() == first.id

        dialog._duplicate_button.click()
        assert len(doc.magnetic_structures) == 2

        dialog._from_host_button.click()
        assert len(doc.magnetic_structures) == 2

        QTest.keyClick(dialog, Qt.Key.Key_Escape)
        assert dialog.isVisible()
        assert not dialog.viewers_shut_down()

        assert dialog.close() is False
        assert dialog.isVisible()
        assert not dialog.viewers_shut_down()
        assert len(prompts) == 6
        assert prompts[0] == ("Discard unsaved changes", "Discard changes", "Keep editing")

        # Confirming discard allows switching to the second row.
        answer[0] = True
        dialog._asset_table.selectRow(1)
        assert dialog.current_structure_id() == second.id
        assert dialog._name_edit.text() == "Beta"

        # Clicking New on a dirty saved asset prompts ONCE (not twice).
        prompts.clear()
        dialog._name_edit.setText("Beta dirty")
        dialog._new_button.click()
        assert len(prompts) == 1
        assert dialog.current_structure_id() is None
        assert not dialog._has_unsaved_changes()

        # User deselection (Ctrl-click) on a dirty saved asset prompts once:
        # declining restores selection, confirming transitions to a fresh draft.
        dialog._asset_table.selectRow(0)
        assert dialog.current_structure_id() == first.id
        dialog._name_edit.setText("Alpha dirty")
        prompts.clear()
        answer[0] = False
        dialog._asset_table.selectionModel().clearSelection()
        assert len(prompts) == 1
        assert dialog.current_structure_id() == first.id
        assert dialog._name_edit.text() == "Alpha dirty"

        answer[0] = True
        dialog._asset_table.selectionModel().clearSelection()
        assert len(prompts) == 2
        assert dialog.current_structure_id() is None
        assert not dialog._has_unsaved_changes()
    finally:
        answer[0] = True
        dialog.close()


def test_manager_snaps_wavevectors_on_save_and_save_as(qapp, tmp_path) -> None:
    _service, doc, host = _make_project(tmp_path)
    dialog = MagneticStructureManagerDialog(document=doc, source_structure=host)
    try:
        dialog._name_edit.setText("Tripled helix")
        dialog._builder._set_model(_near_rational_model())
        saved = dialog._save_current()
        assert saved is not None
        assert "snapped near-rational wavevector" in dialog._status_label.text()
        assert "1/3" in dialog._status_label.text()
        snapped_q = magnetic_structure_model(saved).q_basis_rlu[0]
        assert snapped_q == pytest.approx((1.0 / 3.0, 0.0, 0.0))

        # Editing back to a near-rational q and saving in place also snaps and reports.
        dialog._builder._set_model(_near_rational_model())
        updated = dialog._save_current()
        assert updated is not None
        assert "snapped near-rational wavevector" in dialog._status_label.text()
        assert magnetic_structure_model(updated).q_basis_rlu[0] == pytest.approx(
            (1.0 / 3.0, 0.0, 0.0)
        )

        # Save as with a new name and near-rational q also snaps and keeps original untouched.
        dialog._name_edit.setText("Tripled helix copy")
        dialog._builder._set_model(_near_rational_model())
        copied = dialog._save_as_asset()
        assert copied is not None
        assert copied.id != saved.id
        assert "snapped near-rational wavevector" in dialog._status_label.text()
        assert magnetic_structure_model(copied).q_basis_rlu[0] == pytest.approx(
            (1.0 / 3.0, 0.0, 0.0)
        )
    finally:
        dialog.close()


def test_manager_duplicates_and_builds_from_host_spins(qapp, tmp_path, monkeypatch) -> None:
    _service, doc, host = _make_project(tmp_path, with_spins=True)
    dialog = MagneticStructureManagerDialog(document=doc, source_structure=host)
    try:
        assert dialog._from_host_button.isEnabled()
        created = dialog._create_from_host_spins()
        assert created is not None
        assert len(magnetic_structure_model(created).components) == 2
        assert dialog._status_label.text() == f"Created '{created.name}' from host spins"
        assert dialog.current_structure_id() == created.id

        duplicated = dialog._duplicate_current()
        assert duplicated is not None
        assert duplicated.id != created.id
        assert duplicated.name == f"{created.name} copy"
        assert dialog._status_label.text() == f"Duplicated as '{duplicated.name}'"
        assert dialog._asset_table.rowCount() == 2
    finally:
        dialog.close()

    # Host without spins disables From host spins with an explicit tooltip and warns if invoked directly.
    _s2, doc_no_spins, host_no_spins = _make_project(tmp_path / "nospins", with_spins=False)
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(lambda _p, title, text: warnings.append((title, text))),
    )
    dialog2 = MagneticStructureManagerDialog(document=doc_no_spins, source_structure=host_no_spins)
    try:
        assert not dialog2._from_host_button.isEnabled()
        assert dialog2._from_host_button.toolTip() == "The host structure has no magnetic moments."
        assert dialog2._create_from_host_spins() is None
        assert len(warnings) == 1
        assert warnings[0][0] == "Host spins unavailable"
    finally:
        dialog2.close()


@pytest.mark.parametrize(
    "trigger",
    [
        lambda d: d._delete_button.click(),
        lambda d: QTest.keyClick(d._asset_table, Qt.Key.Key_Delete),
        lambda d: QTest.keyClick(d._asset_table, Qt.Key.Key_Backspace),
    ],
    ids=["button", "delete_key", "backspace_key"],
)
def test_manager_delete_confirms_and_clears_in_use_rows(
    qapp, tmp_path, monkeypatch, trigger
) -> None:
    _service, doc, host = _make_project(tmp_path)
    entry = create_magnetic_structure(doc, name="Used model", model=_simple_model())
    row1 = add_manual_row(doc, (0.25, 0.25, 0.25), label="Row A", magnetic_structure_id=entry.id)
    row2 = add_manual_row(doc, (0.5, 0.5, 0.5), label="Row B", magnetic_structure_id=entry.id)

    prompts: list[tuple[str, str, str, str]] = []
    answer = [False]

    def fake_confirm(parent, title, text, detail="", accept_label="Remove", **_kwargs):
        prompts.append((title, text, detail, accept_label))
        return answer[0]

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", fake_confirm)

    dialog = MagneticStructureManagerDialog(document=doc, source_structure=host)
    dialog.show()
    qapp.processEvents()
    try:
        assert dialog._asset_table.item(0, dialog._USAGE_COLUMN).text() == "Used by 2 rows"

        # Backspace inside the Name field edits text instead of triggering deletion.
        dialog._name_edit.setFocus()
        dialog._name_edit.setCursorPosition(len(dialog._name_edit.text()))
        QTest.keyClick(dialog._name_edit, Qt.Key.Key_Backspace)
        assert prompts == []
        assert dialog._name_edit.text() == "Used mode"
        dialog._name_edit.setText("Used model")

        # Focus the table and send the delete trigger.
        dialog._asset_table.setFocus()
        qapp.processEvents()
        trigger(dialog)
        assert len(prompts) == 1
        assert "2 calculation rows" in prompts[0][2]
        assert entry.id in doc.magnetic_structures
        assert doc.magnetic_field_rows[row1.id].magnetic_structure_id == entry.id

        # Confirming deletes the structure and clears both row assignments.
        answer[0] = True
        trigger(dialog)
        assert entry.id not in doc.magnetic_structures
        assert doc.magnetic_field_rows[row1.id].magnetic_structure_id is None
        assert doc.magnetic_field_rows[row2.id].magnetic_structure_id is None
        assert dialog._asset_table.rowCount() == 0
        assert dialog._status_label.text() == "Deleted 'Used model'; cleared 2 rows"
    finally:
        answer[0] = True
        dialog.close()


def test_manager_validates_empty_and_duplicate_names_and_missing_host(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _make_project(tmp_path)
    create_magnetic_structure(doc, name="Existing", model=_simple_model())
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(lambda _p, title, text: warnings.append((title, text))),
    )

    dialog = MagneticStructureManagerDialog(document=doc, source_structure=host)
    try:
        dialog._new_asset()
        dialog._name_edit.setText("   ")
        assert not dialog._save_button.isEnabled()
        assert dialog._save_current() is None
        assert "must not be empty" in warnings[-1][1]

        dialog._name_edit.setText("Existing")
        assert dialog._save_current() is None
        assert "already exists" in warnings[-1][1]
        assert len(doc.magnetic_structures) == 1
    finally:
        dialog.close()

    # Without a host structure, actions are disabled cleanly.
    service2 = ProjectService()
    empty_doc = service2.create_project(tmp_path / "empty.mufinder", "Empty")
    dialog_no_host = MagneticStructureManagerDialog(document=empty_doc)
    try:
        assert not dialog_no_host._new_button.isEnabled()
        assert not dialog_no_host._save_button.isEnabled()
        assert not dialog_no_host._save_as_button.isEnabled()
        assert not dialog_no_host._from_host_button.isEnabled()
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
def test_manager_shuts_viewer_down_once_however_closed(qapp, tmp_path, monkeypatch, finish) -> None:
    _service, doc, host = _make_project(tmp_path)
    create_magnetic_structure(doc, name="Spin model", model=_simple_model())
    dialog = MagneticStructureManagerDialog(document=doc, source_structure=host, select_mode=True)
    shutdowns: list[int] = []
    real_shutdown = dialog._viewer.shutdown

    def counted_shutdown():
        shutdowns.append(1)
        real_shutdown()

    monkeypatch.setattr(dialog._viewer, "shutdown", counted_shutdown)
    dialog.show()
    qapp.processEvents()

    finish(dialog)
    assert shutdowns == [1]
    assert dialog.viewers_shut_down()
    dialog.close()
    assert shutdowns == [1]


def test_manager_return_key_presses_safe_default_synchronously_and_clicks_focused_button_once(
    qapp, tmp_path
) -> None:
    _service, doc, host = _make_project(tmp_path)
    dialog = MagneticStructureManagerDialog(document=doc, source_structure=host)
    dialog.show()
    qapp.processEvents()
    try:
        # On a new draft, Save is the default button; Return creates the asset synchronously.
        dialog._name_edit.setText("Typed name")
        assert dialog._save_button.isDefault()
        dialog._name_edit.setFocus()
        QTest.keyClick(dialog._name_edit, Qt.Key.Key_Return)
        assert dialog._asset_table.rowCount() == 1
        assert dialog._asset_table.item(0, dialog._NAME_COLUMN).text() == "Typed name"
        assert not dialog._save_button.isEnabled()
        assert dialog._close_button.isDefault()

        # Auto-repeated Return on a focused button triggers it only once.
        dialog._new_asset()
        dialog._name_edit.setText("Second")
        dialog._save_button.setFocus()
        for auto_repeat in (False, True, True):
            event = QKeyEvent(
                QEvent.Type.KeyPress,
                Qt.Key.Key_Return,
                Qt.KeyboardModifier.NoModifier,
                autorep=auto_repeat,
            )
            QApplication.sendEvent(dialog._save_button, event)
        assert dialog._asset_table.rowCount() == 2

        # Pressing Return on a focused Close button executes synchronously; a subsequent
        # Escape after dismissal never runs a deferred queued click.
        dialog._new_asset()
        dialog._name_edit.setText("Discarded")
        dialog._close_button.setFocus()
        QTest.keyClick(dialog._close_button, Qt.Key.Key_Return)
        assert len(doc.magnetic_structures) == 2
    finally:
        dialog._discard_confirmed = True
        dialog.close()


@pytest.mark.parametrize("light_theme_at_text_scale", [1.0], indirect=True)
@pytest.mark.parametrize("size", [(1220, 780), (960, 620)], ids=["default", "minimum"])
@pytest.mark.parametrize("incommensurate", [False, True], ids=["collinear", "incommensurate"])
def test_manager_layout_gives_viewer_at_least_half_right_pane_height(
    qapp, tmp_path, light_theme_at_text_scale, size, incommensurate
) -> None:
    _ = light_theme_at_text_scale
    _service, doc, host = _make_project(tmp_path)
    model = _incommensurate_model() if incommensurate else _simple_model()
    name = "MnSi helix" if incommensurate else "CoF2 AFM"
    entry = create_magnetic_structure(doc, name=name, model=model)
    add_manual_row(doc, (0.5, 0.5, 0.5), label="Row 1", magnetic_structure_id=entry.id)
    dialog = MagneticStructureManagerDialog(
        document=doc,
        source_structure=host,
        initial_structure_id=entry.id,
        select_mode=True,
    )
    dialog.resize(*size)
    dialog.show()
    qapp.processEvents()
    try:
        assert dialog._asset_table.horizontalScrollBar().maximum() == 0
        assert not dialog._asset_table.horizontalScrollBar().isVisible()
        editor_height = dialog._editor_panel.height()
        viewer_height = dialog._builder.viewer().height()
        assert viewer_height >= 0.50 * editor_height
        assert dialog._builder._q_basis_strip.isVisibleTo(dialog) is incommensurate
        if size == (1220, 780):
            assert dialog._library_panel.width() <= 390

        # Even with a component selected (showing both the filter bar and q strip),
        # the 3D viewer still keeps at least half of the right pane's height.
        dialog._builder._component_table.selectRow(0)
        qapp.processEvents()
        assert dialog._builder._preview_filter_strip.isVisibleTo(dialog)
        assert dialog._builder._q_basis_strip.isVisibleTo(dialog) is incommensurate
        assert dialog._builder.viewer().height() >= 0.50 * dialog._editor_panel.height()
    finally:
        dialog.close()


def test_manager_save_as_and_new_draft_discard_behaviour(qapp, tmp_path, monkeypatch) -> None:
    from mufinder.app import theme as theme_module

    _service, doc, host = _make_project(tmp_path)
    first = create_magnetic_structure(doc, name="Alpha", model=_simple_model(2.0))
    second = create_magnetic_structure(doc, name="Beta", model=_simple_model(3.0))

    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(lambda _p, title, text: warnings.append((title, text))),
    )
    prompts: list[str] = []
    answer = [False]
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda _p, title, *_a, **_kw: prompts.append(title) or answer[0],
    )

    dialog = MagneticStructureManagerDialog(
        document=doc, source_structure=host, initial_structure_id=first.id, select_mode=True
    )
    try:
        assert dialog.styleSheet() == theme_module.magnetic_structure_builder_stylesheet()

        # Clean saved asset: switching rows or clicking New never prompts.
        dialog._asset_table.selectRow(1)
        assert prompts == []
        dialog._new_button.click()
        assert prompts == []
        assert not dialog._has_unsaved_changes()

        # Clean new draft: switching back to a saved row never prompts.
        dialog._asset_table.selectRow(0)
        assert prompts == []
        assert dialog.current_structure_id() == first.id

        # Dirty saved asset: Save as with another existing name warns cleanly.
        dialog._builder._set_model(_simple_model(5.0))
        dialog._name_edit.setText("Beta")
        assert dialog._save_as_button.isEnabled()
        dialog._save_as_button.click()
        assert "already exists" in warnings[-1][1]
        assert dialog.current_structure_id() == first.id

        # Save as with a fresh name saves the edited copy and leaves Alpha untouched.
        dialog._name_edit.setText("Alpha v2")
        assert dialog._save_as_button.isEnabled()
        dialog._save_as_button.click()
        copied_id = dialog.current_structure_id()
        assert copied_id is not None and copied_id not in {first.id, second.id}
        copied = doc.magnetic_structures[copied_id]
        assert copied.name == "Alpha v2"
        assert magnetic_structure_model(doc.magnetic_structures[first.id]).components[0].terms[
            0
        ].coefficient.real[2] == pytest.approx(2.0)
        assert magnetic_structure_model(copied).components[0].terms[0].coefficient.real[
            2
        ] == pytest.approx(5.0)

        # Dirty new draft prompts before leaving.
        dialog._new_button.click()
        dialog._builder._set_model(_simple_model(7.0))
        assert dialog._has_unsaved_changes()
        dialog._asset_table.selectRow(0)
        assert prompts == ["Discard unsaved changes"]
        assert dialog.current_structure_id() is None
    finally:
        dialog._discard_confirmed = True
        dialog.close()
