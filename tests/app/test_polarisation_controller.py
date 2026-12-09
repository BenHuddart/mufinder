"""Behaviour tests for :class:`PolarisationController`."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

import mufinder.app.polarisation_controller as controller_module
from mufinder.app import workflow_table_utils
from mufinder.app.blocking_call import BlockingCallCancelled
from mufinder.app.polarisation_configure_dialog import PolarisationConfigureDialog
from mufinder.app.polarisation_controller import PolarisationController, PolarisationControllerDeps
from mufinder.app.polarisation_results_dialog import PolarisationResultsDialog
from mufinder.app.polarisation_tab_widget import PolarisationTabWidget
from mufinder.science.magnetic_structure import MagneticStructureModel
from mufinder.science.polarisation_simulation import PolarisationSettings
from mufinder.services.magnetic_field_rows import (
    add_manual_row,
    magnetic_field_row_owner,
    remove_rows,
    store_row_field_result,
)
from mufinder.services.magnetic_structures import create_magnetic_structure
from mufinder.services.polarisation_simulations import (
    SimulationSource,
    polarisation_simulation,
    polarisation_simulations,
    run_polarisation_simulation,
    store_polarisation_simulation,
)
from mufinder.services.project_service import ProjectService
from tests.support.field_results import field_result
from tests.support.magnetic_fields import coo_structure, z_moment_component
from tests.support.structures import host_structure


def _setup(tmp_path: Path):
    service = ProjectService()
    doc = service.create_project(tmp_path / "pol_ctrl.mufinder", "Pol Ctrl")
    host = coo_structure()
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    struct = create_magnetic_structure(
        doc,
        name="FM",
        model=MagneticStructureModel(components=(z_moment_component("c1", "Co1", 0),)),
        host_structure_id=host.id,
    )
    row_1 = add_manual_row(
        doc,
        (0.5, 0.0, 0.0),
        label="Site A",
        host_structure_id=host.id,
        magnetic_structure_id=struct.id,
    )
    row_2 = add_manual_row(
        doc,
        (0.0, 0.5, 0.0),
        label="Site B",
        host_structure_id=host.id,
        magnetic_structure_id=struct.id,
    )
    store_row_field_result(
        doc,
        row_1.id,
        kind="commensurate",
        results=[
            field_result((0.0, 0.0, 0.08), label="site A", position=(0.5, 0.0, 0.0)).to_json()
        ],
    )
    store_row_field_result(
        doc,
        row_2.id,
        kind="commensurate",
        results=[
            field_result((0.0, 0.0, 0.12), label="site B", position=(0.0, 0.5, 0.0)).to_json()
        ],
    )

    view = PolarisationTabWidget()
    events: list[str] = []
    statuses: list[str] = []
    doc_ref = [doc]
    deps = PolarisationControllerDeps(
        document=lambda: doc_ref[0],
        dialog_parent=lambda: view,
        persist_document=lambda *_args, **_kwargs: (events.append("persist"), True)[1],
        refresh_navigator=lambda: events.append("nav"),
        refresh_journal=lambda: events.append("journal"),
        show_status=statuses.append,
        show_polarisation_tab=lambda: events.append("tab:polarisation"),
        show_local_fields_tab=lambda: events.append("tab:local_fields"),
        shutting_down=lambda: False,
    )
    ctrl = PolarisationController(deps, view)
    ctrl.refresh_view()
    return service, doc, host, row_1, row_2, view, ctrl, events, statuses, doc_ref


def _seed_simulation(doc, row, *, title: str = "Seed sim", end_time_us: float = 2.0):
    rec = run_polarisation_simulation(
        doc,
        title=title,
        settings=PolarisationSettings(end_time_us=end_time_us, include_nuclear_fields=False),
        sources=[SimulationSource(magnetic_field_row_owner(row.id), "", row.label, 1.0)],
    )
    store_polarisation_simulation(doc, rec)
    return rec


def test_open_new_simulation_creates_switches_tab_selects_and_opens_results_dialog(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _svc, doc, _host, row_1, row_2, view, ctrl, events, statuses, _ref = _setup(tmp_path)
    seen_sources: list[list[str]] = []

    def _accept_create(dlg: PolarisationConfigureDialog) -> int:
        seen_sources.append(dlg.selected_source_ids())
        dlg._include_nuclear_check.setChecked(False)
        dlg._end_time_spin.setValue(3.0)
        dlg._label_edit.setText("Created sim")
        dlg.accept()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(PolarisationConfigureDialog, "exec", _accept_create)
    try:
        ctrl.open_new_simulation([magnetic_field_row_owner(row_2.id)])
        QApplication.processEvents()

        assert seen_sources == [[magnetic_field_row_owner(row_2.id)]]
        assert "tab:polarisation" in events
        assert "nav" in events
        assert "journal" in events
        assert "persist" in events
        (sim,) = polarisation_simulations(doc)
        assert sim.title == "Created sim"
        assert sim.settings.end_time_us == 3.0
        assert view.row_count() == 1
        assert view.selected_simulation_ids() == (sim.simulation_id,)
        dialogs = ctrl.open_results_dialogs()
        assert list(dialogs) == [sim.simulation_id]
        assert isinstance(dialogs[sim.simulation_id], PolarisationResultsDialog)
        assert statuses and "Created sim" in statuses[-1]

        # Re-opening the same simulation reuses the existing non-modal dialog.
        same = ctrl.open_results_dialog(sim.simulation_id)
        assert same is dialogs[sim.simulation_id]

        # Calling open_new_simulation with None defaults to first completed source; cancel leaves state unchanged.
        monkeypatch.setattr(
            PolarisationConfigureDialog,
            "exec",
            lambda dlg: (
                seen_sources.append(dlg.selected_source_ids()),
                QDialog.DialogCode.Rejected,
            )[1],
        )
        ctrl.open_new_simulation(None)
        assert seen_sources[-1] == [magnetic_field_row_owner(row_1.id)]
        assert len(polarisation_simulations(doc)) == 1
    finally:
        ctrl.close_all_dialogs()
        view.close()


def test_open_new_simulation_cancellation_leaves_project_unchanged(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _svc, doc, _host, _row_1, _row_2, view, ctrl, _events, statuses, _ref = _setup(tmp_path)

    def _accept_create(dlg: PolarisationConfigureDialog) -> int:
        dlg._include_nuclear_check.setChecked(False)
        dlg._label_edit.setText("Will cancel")
        dlg.accept()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(PolarisationConfigureDialog, "exec", _accept_create)
    monkeypatch.setattr(
        controller_module,
        "run_blocking_call",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(BlockingCallCancelled()),
    )
    try:
        ctrl.open_new_simulation()
        assert polarisation_simulations(doc) == []
        assert view.row_count() == 0
        assert ctrl.open_results_dialogs() == {}
        assert statuses and "cancelled" in statuses[-1].lower()
    finally:
        ctrl.close_all_dialogs()
        view.close()


def test_configure_update_in_place_and_save_as_new(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _svc, doc, _host, row_1, _row_2, view, ctrl, _events, _statuses, _ref = _setup(tmp_path)
    original = _seed_simulation(doc, row_1, title="Original", end_time_us=2.0)
    ctrl.refresh_view()

    try:
        # Open results window first so Update simulation refreshes it live.
        orig_dialog = ctrl.open_results_dialog(original.simulation_id)
        assert orig_dialog is not None
        assert "Original" in orig_dialog.windowTitle()

        def _update_in_place(dlg: PolarisationConfigureDialog) -> int:
            dlg._end_time_spin.setValue(5.0)
            dlg._label_edit.setText("Original updated")
            dlg.accept()
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(PolarisationConfigureDialog, "exec", _update_in_place)
        ctrl.open_configure_simulation(original.simulation_id)
        QApplication.processEvents()

        assert len(polarisation_simulations(doc)) == 1
        updated = polarisation_simulation(doc, original.simulation_id)
        assert updated is not None
        assert updated.title == "Original updated"
        assert updated.settings.end_time_us == 5.0
        assert "Original updated" in orig_dialog.windowTitle()

        # Save as new creates a second simulation and opens its own results dialog.
        def _save_as_new(dlg: PolarisationConfigureDialog) -> int:
            dlg._end_time_spin.setValue(6.0)
            dlg._label_edit.setText("Saved branch")
            dlg._on_save_as_new()
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(PolarisationConfigureDialog, "exec", _save_as_new)
        ctrl.open_configure_simulation(original.simulation_id)
        QApplication.processEvents()

        sims = polarisation_simulations(doc)
        assert len(sims) == 2
        new_sim = next(s for s in sims if s.simulation_id != original.simulation_id)
        assert new_sim.title == "Saved branch"
        assert view.selected_simulation_ids() == (new_sim.simulation_id,)
        assert new_sim.simulation_id in ctrl.open_results_dialogs()
    finally:
        ctrl.close_all_dialogs()
        view.close()


def test_duplicate_rename_and_revert_invalid_rename(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _svc, doc, _host, row_1, _row_2, view, ctrl, _events, _statuses, _ref = _setup(tmp_path)
    original = _seed_simulation(doc, row_1, title="ZF base")
    ctrl.refresh_view()

    try:
        # Duplicate creates an instant copy with unique copy title and selects it.
        ctrl.duplicate_simulation(original.simulation_id)
        sims = polarisation_simulations(doc)
        assert len(sims) == 2
        copy_sim = next(s for s in sims if s.simulation_id != original.simulation_id)
        assert copy_sim.title == "ZF base copy"
        assert view.selected_simulation_ids() == (copy_sim.simulation_id,)

        # Valid rename updates both table and open results dialog title.
        dlg = ctrl.open_results_dialog(copy_sim.simulation_id)
        assert dlg is not None
        ctrl.rename_simulation(copy_sim.simulation_id, "ZF renamed")
        assert polarisation_simulation(doc, copy_sim.simulation_id).title == "ZF renamed"
        assert "ZF renamed" in dlg.windowTitle()

        # Empty rename warns and reverts cell label cleanly.
        warnings: list[tuple[str, str]] = []
        monkeypatch.setattr(
            QMessageBox,
            "warning",
            staticmethod(lambda _p, title, text: warnings.append((title, text))),
        )
        ctrl.rename_simulation(copy_sim.simulation_id, "   ")
        assert warnings and warnings[0][0] == "Cannot rename simulation"
        assert polarisation_simulation(doc, copy_sim.simulation_id).title == "ZF renamed"
    finally:
        ctrl.close_all_dialogs()
        view.close()


def test_recalculate_skips_removed_source_with_status_note_and_updates_stale(
    qapp, tmp_path: Path
) -> None:
    _svc, doc, _host, row_1, row_2, view, ctrl, _events, statuses, _ref = _setup(tmp_path)
    sim_ok = _seed_simulation(doc, row_1, title="Recalculable")
    sim_removed = _seed_simulation(doc, row_2, title="Missing source")

    # Recalculate row_1 fields (makes sim_ok stale) and remove row_2 (makes sim_removed un-recalculable).
    store_row_field_result(
        doc,
        row_1.id,
        kind="commensurate",
        results=[
            field_result((0.0, 0.0, 0.20), label="site A", position=(0.5, 0.0, 0.0)).to_json()
        ],
    )
    remove_rows(doc, [row_2.id])
    ctrl.refresh_view()

    try:
        assert "Stale" in view.table.item(0, 4).text()
        assert "missing source" in view.table.item(1, 4).text().lower()

        dlg = ctrl.open_results_dialog(sim_ok.simulation_id)
        assert dlg is not None
        assert not dlg._stale_banner.isHidden()

        ctrl.recalculate_simulations([sim_ok.simulation_id, sim_removed.simulation_id])
        QApplication.processEvents()

        assert view.table.item(0, 4).text() == "Current"
        assert dlg._stale_banner.isHidden()
        assert statuses
        assert "recalculated 1 simulation" in statuses[-1].lower()
        assert "skipped 1 simulation with removed field sources" in statuses[-1].lower()
    finally:
        ctrl.close_all_dialogs()
        view.close()


def test_delete_confirms_with_keep_closes_open_dialogs_and_export_writes_file(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _svc, doc, _host, row_1, row_2, view, ctrl, _events, statuses, _ref = _setup(tmp_path)
    sim_1 = _seed_simulation(doc, row_1, title="Sim one")
    sim_2 = _seed_simulation(doc, row_2, title="Sim two")
    ctrl.refresh_view()

    try:
        # Export writes DAT output via export_dialogs.
        out_path = tmp_path / "sim_one.dat"
        saved_notices: list[Path] = []
        monkeypatch.setattr(controller_module, "ask_save_path", lambda *_a, **_kw: out_path)
        monkeypatch.setattr(
            controller_module, "report_export_saved", lambda _p, path: saved_notices.append(path)
        )
        ctrl.export_simulation(sim_1.simulation_id)
        assert out_path.exists()
        assert "Sim one" in out_path.read_text(encoding="utf-8")
        assert saved_notices == [out_path]

        # Open both dialogs, then decline deletion — nothing changes.
        ctrl.open_results_dialog(sim_1.simulation_id)
        ctrl.open_results_dialog(sim_2.simulation_id)
        prompts: list[dict[str, object]] = []

        def _decline(_parent, title, text, detail="", accept_label="", reject_label="Cancel"):
            prompts.append(
                {
                    "title": title,
                    "text": text,
                    "accept": accept_label,
                    "reject": reject_label,
                }
            )
            return False

        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _decline)
        ctrl.delete_simulations([sim_1.simulation_id, sim_2.simulation_id])
        assert prompts[-1]["accept"] == "Delete 2 simulations"
        assert prompts[-1]["reject"] == "Keep"
        assert len(polarisation_simulations(doc)) == 2
        assert len(ctrl.open_results_dialogs()) == 2

        # Confirm single deletion — uses "Delete simulation" / "Keep" and closes only that dialog.
        def _accept(_parent, title, text, detail="", accept_label="", reject_label="Cancel"):
            prompts.append({"title": title, "accept": accept_label, "reject": reject_label})
            return True

        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _accept)
        ctrl.delete_simulations([sim_1.simulation_id])
        assert prompts[-1]["accept"] == "Delete simulation"
        assert prompts[-1]["reject"] == "Keep"
        assert [s.simulation_id for s in polarisation_simulations(doc)] == [sim_2.simulation_id]
        assert list(ctrl.open_results_dialogs()) == [sim_2.simulation_id]
        assert statuses and "Deleted 1 polarisation simulation" in statuses[-1]
    finally:
        ctrl.close_all_dialogs()
        view.close()


def test_host_switch_and_project_close_auto_close_open_results_dialogs(
    qapp, tmp_path: Path
) -> None:
    svc, doc, _host, row_1, _row_2, view, ctrl, _events, _statuses, doc_ref = _setup(tmp_path)
    sim = _seed_simulation(doc, row_1, title="Host A sim")
    ctrl.refresh_view()

    try:
        ctrl.open_results_dialog(sim.simulation_id)
        assert list(ctrl.open_results_dialogs()) == [sim.simulation_id]

        # Switching active host closes open results dialogs and scopes rows to new host.
        host_b = host_structure(label="Host B")
        svc.add_structure(doc, host_b)
        svc.set_active_host_structure(doc, host_b.id)
        ctrl.refresh_view()
        assert ctrl.open_results_dialogs() == {}
        assert view.row_count() == 0

        # Switching back shows sim again; closing project (document=None) closes dialogs cleanly.
        svc.set_active_host_structure(doc, _host.id)
        ctrl.refresh_view()
        assert view.row_count() == 1
        ctrl.open_results_dialog(sim.simulation_id)
        assert len(ctrl.open_results_dialogs()) == 1

        doc_ref[0] = None
        ctrl.refresh_view()
        assert ctrl.open_results_dialogs() == {}
        assert view.row_count() == 0
    finally:
        ctrl.close_all_dialogs()
        view.close()
