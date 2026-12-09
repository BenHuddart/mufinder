"""Behaviour tests for ``MagneticFieldsController``."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

import numpy as np
import pytest
from PySide6.QtWidgets import QDialog, QMessageBox

from mufinder.app import magnetic_fields_controller as controller_module
from mufinder.app import workflow_table_utils
from mufinder.app.blocking_call import BlockingCallCancelled
from mufinder.app.magnetic_field_widget import MagneticFieldWidget
from mufinder.app.magnetic_fields_controller import (
    MagneticFieldsController,
    MagneticFieldsDeps,
)
from mufinder.domain.models import STOPPING_SITE_CLUSTER_ORIGIN, StoppingSite
from mufinder.science.demagnetization import DemagnetizingSample
from mufinder.science.magnetic_structure import MagneticStructureModel
from mufinder.services.magnetic_field_calculation import MagneticFieldCalculation
from mufinder.services.magnetic_field_results import (
    MAGNETIC_DIPOLAR_TENSOR_RESULT_TYPE,
    MAGNETIC_FIELD_RESULT_TYPE,
    NUCLEAR_RELAXATION_RESULT_TYPE,
)
from mufinder.services.magnetic_field_rows import (
    MagneticFieldRowPatch,
    MagneticFieldRowStatus,
    add_manual_row,
    list_magnetic_field_rows,
    magnetic_field_row_owner,
    magnetic_field_row_result,
    magnetic_field_row_status,
    store_row_field_result,
)
from mufinder.services.magnetic_samples import create_sample
from mufinder.services.magnetic_structures import create_magnetic_structure
from mufinder.services.project_service import ProjectService
from tests.support.field_results import field_result
from tests.support.magnetic_fields import coo_structure, z_moment_component


def _setup(tmp_path: Path):
    service = ProjectService()
    doc = service.create_project(tmp_path / "mf_ctrl.mufinder", "MF Ctrl")
    host = coo_structure()
    service.add_structure(doc, host)
    view = MagneticFieldWidget()
    events: list[str] = []
    statuses: list[str] = []
    pol_owners: list[list[str]] = []
    doc_ref = [doc]

    deps = MagneticFieldsDeps(
        document=lambda: doc_ref[0],
        dialog_parent=lambda: view,
        persist_document=lambda *_args, **_kwargs: events.append("persist"),
        refresh_navigator=lambda: events.append("nav"),
        refresh_journal=lambda: events.append("journal"),
        refresh_polarisation=lambda: events.append("pol"),
        show_status=statuses.append,
        show_page=lambda route: events.append(f"page:{route}"),
        open_polarisation_for_owners=lambda owners: pol_owners.append(list(owners)),
        shutting_down=lambda: False,
    )
    controller = MagneticFieldsController(deps, view)
    controller.refresh_view()
    return service, doc, host, view, controller, events, statuses, pol_owners, doc_ref


def _fm_model() -> dict[str, object]:
    return MagneticStructureModel(components=(z_moment_component("c1", "Co1", 0),)).to_json()


def test_add_sites_allows_repeated_and_unrelaxed_and_add_manual_site(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _svc, doc, host, view, ctrl, events, _statuses, _pol, _ref = _setup(tmp_path)
    try:
        site = StoppingSite(
            name="8c · site 1",
            host_structure_id=host.id,
            origin_kind=STOPPING_SITE_CLUSTER_ORIGIN,
            source_key="site:1",
            fractional_position=[0.25, 0.25, 0.25],
        )
        doc.stopping_sites[site.id] = site

        from mufinder.app import muon_sites_dialog
        from mufinder.app.muon_sites_dialog import SiteChoice

        requests = []

        def _fake_choose(_doc, request, *, parent=None):
            requests.append(request)
            return SiteChoice(keys=(site.source_key, site.source_key))

        monkeypatch.setattr(muon_sites_dialog, "choose_sites", _fake_choose)

        ctrl.add_sites()

        assert len(requests) == 1
        assert requests[0].allow_unrelaxed is True
        assert requests[0].allow_already_selected is True
        rows = list_magnetic_field_rows(doc)
        assert len(rows) == 2
        assert rows[0].label != rows[1].label
        assert view.row_count() == 2
        assert "persist" in events

        # Add manual site via ManualMuonSiteDialog.
        class _FakeManualDialog:
            def __init__(self, *_args, **_kwargs) -> None:
                pass

            def exec(self) -> int:
                return QDialog.DialogCode.Accepted

            def site_label(self) -> str:
                return "Custom probe"

            def fractional_position(self) -> tuple[float, float, float]:
                return (0.5, 0.0, 0.5)

            def deleteLater(self) -> None:
                pass

        monkeypatch.setattr(controller_module, "ManualMuonSiteDialog", _FakeManualDialog)
        ctrl.add_manual_site()

        rows = list_magnetic_field_rows(doc)
        assert len(rows) == 3
        assert rows[-1].label == "Custom probe"
        assert rows[-1].manual_fractional_position == (0.5, 0.0, 0.5)
    finally:
        ctrl.close_results_windows()
        view.close()


def test_rename_assign_structure_sample_and_manager_select_mode(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _svc, doc, _host, view, ctrl, _events, _statuses, _pol, _ref = _setup(tmp_path)
    try:
        mag_a = create_magnetic_structure(doc, name="FM", model=_fm_model())
        mag_b = create_magnetic_structure(doc, name="AFM", model=_fm_model())
        sample_a = create_sample(doc, name="Sphere", sample=DemagnetizingSample(shape="sphere"))
        r1 = add_manual_row(doc, (0.25, 0.25, 0.25), label="Row 1")
        r2 = add_manual_row(doc, (0.5, 0.0, 0.0), label="Row 2")
        ctrl.refresh_view()

        # Rename row; duplicate/blank name reverts cleanly with warning.
        warnings: list[str] = []
        monkeypatch.setattr(QMessageBox, "warning", lambda _p, _t, text: warnings.append(text))
        ctrl.rename_row(r1.id, "Primary")
        assert r1.label == "Primary"
        ctrl.rename_row(r1.id, "")
        assert r1.label == "Primary"
        assert len(warnings) == 1

        # Multi-row magnetic structure & sample assignment.
        ctrl.assign_magnetic_structure([r1.id, r2.id], mag_a.id)
        assert r1.magnetic_structure_id == mag_a.id
        assert r2.magnetic_structure_id == mag_a.id

        ctrl.assign_sample([r1.id, r2.id], sample_a.id)
        assert r1.sample_id == sample_a.id
        assert r2.sample_id == sample_a.id

        # Manager dialog in select_mode assigns chosen structure to all targeted rows.
        class _FakeStructManager:
            def __init__(self, *_args, select_mode=False, **_kwargs) -> None:
                self.select_mode = select_mode

            def exec(self) -> int:
                return QDialog.DialogCode.Accepted

            def selected_magnetic_structure_id(self) -> UUID:
                return mag_b.id

            def deleteLater(self) -> None:
                pass

        monkeypatch.setattr(controller_module, "MagneticStructureManagerDialog", _FakeStructManager)
        ctrl.manage_magnetic_structures([r1.id, r2.id], select_mode=True)
        assert r1.magnetic_structure_id == mag_b.id
        assert r2.magnetic_structure_id == mag_b.id
    finally:
        ctrl.close_results_windows()
        view.close()


def test_configure_surfaces_skipped_measured_magnetization_and_remove_closes_results_window(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _svc, doc, _host, view, ctrl, _events, statuses, _pol, _ref = _setup(tmp_path)
    try:
        mag = create_magnetic_structure(doc, name="FM", model=_fm_model())
        sample = create_sample(doc, name="Sphere", sample=DemagnetizingSample(shape="sphere"))
        r_with = add_manual_row(
            doc,
            (0.25, 0.25, 0.25),
            label="With sample",
            magnetic_structure_id=mag.id,
            sample_id=sample.id,
        )
        r_without = add_manual_row(
            doc, (0.5, 0.0, 0.0), label="No sample", magnetic_structure_id=mag.id
        )
        store_row_field_result(
            doc,
            r_with.id,
            kind="commensurate",
            results=[field_result((0.0, 0.0, 0.2), position=(0.25, 0.25, 0.25)).to_json()],
        )
        ctrl.refresh_view()

        class _FakeConfigureDialog:
            def __init__(self, *_args, **_kwargs) -> None:
                pass

            def exec(self) -> int:
                return QDialog.DialogCode.Accepted

            def patch(self) -> MagneticFieldRowPatch:
                return MagneticFieldRowPatch(
                    use_measured_magnetization=True,
                    measured_magnetization=(0.0, 0.0, 1.5),
                    changed_fields=frozenset(
                        {"use_measured_magnetization", "measured_magnetization"}
                    ),
                )

            def deleteLater(self) -> None:
                pass

        infos: list[str] = []
        monkeypatch.setattr(controller_module, "MagneticFieldConfigureDialog", _FakeConfigureDialog)
        monkeypatch.setattr(QMessageBox, "information", lambda _p, _t, text: infos.append(text))

        ctrl.configure_rows([r_with.id, r_without.id])
        assert r_with.use_measured_magnetization is True
        assert r_without.use_measured_magnetization is False
        assert statuses and "no assigned sample" in statuses[-1].lower()

        # Open non-modal results dialog, reuse on second open, auto-close on confirmed remove.
        ctrl.open_results(r_with.id)
        assert r_with.id in ctrl._results_dialogs
        dlg = ctrl._results_dialogs[r_with.id]
        ctrl.open_results(r_with.id)
        assert ctrl._results_dialogs[r_with.id] is dlg

        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_kw: True)
        ctrl.remove_rows([r_with.id])
        assert r_with.id not in doc.magnetic_field_rows
        assert r_with.id not in ctrl._results_dialogs
    finally:
        ctrl.close_results_windows()
        view.close()


def test_batch_calculate_cancel_error_recording_and_secondary_analyses(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _svc, doc, _host, view, ctrl, events, statuses, pol_owners, _ref = _setup(tmp_path)
    try:
        mag = create_magnetic_structure(doc, name="FM", model=_fm_model())
        r1 = add_manual_row(doc, (0.5, 0.0, 0.0), label="Row 1", magnetic_structure_id=mag.id)
        r2 = add_manual_row(doc, (0.5, 0.5, 0.0), label="Row 2", magnetic_structure_id=mag.id)
        ctrl.refresh_view()

        # First row succeeds, second row raises -> r1 COMPLETED, r2 FAILED with last_error.
        call_index = [0]

        def _fake_blocking(_parent, _worker, **_kwargs):
            idx = call_index[0]
            call_index[0] += 1
            if idx == 0:
                return MagneticFieldCalculation(
                    kind="commensurate",
                    results=(field_result((0.0, 0.0, 0.4), position=(0.5, 0.0, 0.0)),),
                    status="Calculated 1 site.",
                )
            raise RuntimeError("muesr solver diverged")

        monkeypatch.setattr(controller_module, "run_blocking_call", _fake_blocking)
        ctrl.calculate_rows([r1.id, r2.id])

        assert magnetic_field_row_status(doc, r1) == MagneticFieldRowStatus.COMPLETED
        assert magnetic_field_row_status(doc, r2) == MagneticFieldRowStatus.FAILED
        assert "diverged" in r2.last_error
        assert "journal" in events
        assert "pol" in events

        # Inspect failure displays the stored error.
        infos: list[tuple[str, str]] = []
        monkeypatch.setattr(
            QMessageBox,
            "exec",
            lambda box: (
                infos.append((box.windowTitle(), box.informativeText() or box.text())),
                0,
            )[1],
        )
        ctrl.inspect_failure(r2.id)
        assert infos and "diverged" in infos[0][1]

        # Cancelled batch leaves remaining rows untouched and updates status bar.
        monkeypatch.setattr(
            controller_module,
            "run_blocking_call",
            lambda *_a, **_kw: (_ for _ in ()).throw(BlockingCallCancelled()),
        )
        ctrl.calculate_rows([r1.id])
        assert statuses and "cancelled" in statuses[-1].lower()

        # Polarisation hand-off passes row owner.
        ctrl.open_polarisation([r1.id])
        assert pol_owners == [[magnetic_field_row_owner(r1.id)]]

        # Dipolar tensor and nuclear widths dialogs persist their results on the row owner.
        class _FakeTensorDialog:
            def __init__(self, *_a, **_kw) -> None:
                pass

            def exec(self) -> int:
                return QDialog.DialogCode.Accepted

            def results_state(self) -> list[dict[str, object]]:
                return [{"site_label": "Row 1", "dipolar_tensor_T_per_muB": np.eye(3).tolist()}]

            def deleteLater(self) -> None:
                pass

        class _FakeNuclearDialog:
            def __init__(self, *_a, **_kw) -> None:
                pass

            def exec(self) -> int:
                return QDialog.DialogCode.Accepted

            def results_state(self) -> dict[str, object]:
                return {"mode": "zero_field_powder", "sigma_us_inv": 0.25}

            def deleteLater(self) -> None:
                pass

        monkeypatch.setattr(controller_module, "DipolarTensorDialog", _FakeTensorDialog)
        monkeypatch.setattr(controller_module, "NuclearRelaxationDialog", _FakeNuclearDialog)
        ctrl.open_dipolar_tensor(r1.id)
        ctrl.open_nuclear_widths(r1.id)
        assert (
            magnetic_field_row_result(doc, r1.id, MAGNETIC_DIPOLAR_TENSOR_RESULT_TYPE) is not None
        )
        assert magnetic_field_row_result(doc, r1.id, NUCLEAR_RELAXATION_RESULT_TYPE) is not None
        assert magnetic_field_row_result(doc, r1.id, MAGNETIC_FIELD_RESULT_TYPE) is not None
    finally:
        ctrl.close_results_windows()
        view.close()


def test_out_of_date_row_excluded_from_polarisation_button_handoff_and_sources(
    qapp, tmp_path: Path
) -> None:
    """Editing a calculated row disables Simulate polarisation… and excludes the stale row until recalculated."""

    from mufinder.services.magnetic_field_rows import update_row
    from mufinder.services.polarisation_simulations import field_sources

    _svc, doc, host, view, ctrl, _events, statuses, pol_owners, _ref = _setup(tmp_path)
    struct = create_magnetic_structure(
        doc, name="CoO FM", model=_fm_model(), host_structure_id=host.id
    )
    row = add_manual_row(
        doc,
        (0.5, 0.0, 0.0),
        label="Octahedral",
        host_structure_id=host.id,
        magnetic_structure_id=struct.id,
    )
    store_row_field_result(
        doc,
        row.id,
        kind="commensurate",
        results=[
            field_result((0.0, 0.0, 0.42), label="site 1", position=(0.5, 0.0, 0.0)).to_json()
        ],
    )
    try:
        ctrl.refresh_view()
        assert view._polarisation_button.isEnabled() is True
        assert len(field_sources(doc)) == 1
        ctrl.open_polarisation([row.id])
        assert pol_owners == [[magnetic_field_row_owner(row.id)]]

        # Editing contact coupling marks the row out of date (edited).
        update_row(doc, row.id, contact_coupling=-0.25)
        ctrl.refresh_view()
        assert view._polarisation_button.isEnabled() is False
        assert "out-of-date" in view._polarisation_button.toolTip().lower()
        assert field_sources(doc) == []

        pol_owners.clear()
        ctrl.open_polarisation([row.id])
        assert pol_owners == []
        assert statuses and "out-of-date" in statuses[-1].lower()
    finally:
        ctrl.close_results_windows()
        view.close()


def test_autosave_failure_status_not_overwritten_after_mutations_and_batch_calculate(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    """When persistence returns False, row mutations and batch runs keep the autosave failure warning."""

    import mufinder.app.magnetic_fields_controller as controller_module
    from mufinder.app import workflow_table_utils

    service = ProjectService()
    doc = service.create_project(tmp_path / "mf_fail_save.mufinder", "MF Fail Save")
    host = coo_structure()
    service.add_structure(doc, host)
    struct = create_magnetic_structure(
        doc, name="CoO FM", model=_fm_model(), host_structure_id=host.id
    )
    row = add_manual_row(
        doc,
        (0.5, 0.0, 0.0),
        label="Row 1",
        host_structure_id=host.id,
        magnetic_structure_id=struct.id,
    )

    view = MagneticFieldWidget()
    statuses: list[str] = []

    def failing_persist(*_a, failure_message: str = "Autosave failed.", **_kw) -> bool:
        statuses.append(failure_message)
        return False

    deps = MagneticFieldsDeps(
        document=lambda: doc,
        dialog_parent=lambda: view,
        persist_document=failing_persist,
        refresh_navigator=lambda: None,
        refresh_journal=lambda: None,
        refresh_polarisation=lambda: None,
        show_status=statuses.append,
        show_page=lambda _route: None,
        open_polarisation_for_owners=lambda _owners: None,
        shutting_down=lambda: False,
    )
    ctrl = MagneticFieldsController(deps, view)
    try:
        ctrl.refresh_view()

        # Duplicate row keeps autosave failure status.
        statuses.clear()
        ctrl.duplicate_row(row.id)
        assert statuses == ["Calculation row was duplicated, but autosave failed."]

        # Remove row keeps autosave failure status.
        copy_id = next(rid for rid in doc.magnetic_field_rows if rid != row.id)
        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_kw: True)
        statuses.clear()
        ctrl.remove_rows([copy_id])
        assert statuses == ["Field calculation rows were removed, but autosave failed."]

        # Batch calculate keeps autosave failure status.
        fake_outcome = MagneticFieldCalculation(
            kind="commensurate",
            results=(field_result((0.0, 0.0, 0.3), label="site 1", position=(0.5, 0.0, 0.0)),),
            status="Calculated 1 site.",
        )
        monkeypatch.setattr(
            controller_module,
            "run_blocking_call",
            lambda _parent, _fn, **_kw: fake_outcome,
        )
        statuses.clear()
        ctrl.calculate_rows([row.id])
        assert statuses == ["Magnetic field results were updated, but autosave failed."]
    finally:
        ctrl.close_results_windows()
        view.close()


def test_none_persist_return_still_shows_status_messages(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real ``MainWindow._persist_document_ui_state`` returns None on success; statuses still show."""

    _svc, doc, host, view, ctrl, events, statuses, _pol, _ref = _setup(tmp_path)
    struct = create_magnetic_structure(
        doc, name="CoO FM", model=_fm_model(), host_structure_id=host.id
    )
    row = add_manual_row(
        doc,
        (0.5, 0.0, 0.0),
        label="Row 1",
        host_structure_id=host.id,
        magnetic_structure_id=struct.id,
    )
    try:
        ctrl.refresh_view()

        statuses.clear()
        ctrl.duplicate_row(row.id)
        assert any("Duplicated" in s for s in statuses)

        copy_id = next(rid for rid in doc.magnetic_field_rows if rid != row.id)
        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_kw: True)
        statuses.clear()
        ctrl.remove_rows([copy_id])
        assert any("Removed" in s for s in statuses)

        fake_outcome = MagneticFieldCalculation(
            kind="commensurate",
            results=(field_result((0.0, 0.0, 0.3), label="site 1", position=(0.5, 0.0, 0.0)),),
            status="Calculated 1 site.",
        )
        monkeypatch.setattr(
            controller_module,
            "run_blocking_call",
            lambda _parent, _fn, **_kw: fake_outcome,
        )
        statuses.clear()
        ctrl.calculate_rows([row.id])
        assert any("Calculated local magnetic fields" in s for s in statuses)
        assert "persist" in events
    finally:
        ctrl.close_results_windows()
        view.close()


def test_secondary_calculator_settings_persist_per_row_and_copy_on_duplicate(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dipolar tensor selector and nuclear relaxation options persist per row and copy on duplicate."""

    from mufinder.app.magnetic_analysis_dialogs import DipolarTensorDialog, NuclearRelaxationDialog

    _svc, doc, host, view, ctrl, _events, _statuses, _pol, _ref = _setup(tmp_path)
    struct = create_magnetic_structure(
        doc, name="CoO FM", model=_fm_model(), host_structure_id=host.id
    )
    row = add_manual_row(
        doc,
        (0.5, 0.0, 0.0),
        label="Row 1",
        host_structure_id=host.id,
        magnetic_structure_id=struct.id,
    )

    # 1. DipolarTensorDialog: mutate selector + include_equivalent_sites on first exec,
    # then assert second open restores them.
    dipolar_opened_states: list[dict[str, object]] = []
    dipolar_exec_count = 0

    def fake_dipolar_exec(dialog_self: DipolarTensorDialog) -> int:
        nonlocal dipolar_exec_count
        dipolar_exec_count += 1
        dipolar_opened_states.append(dialog_self.selector_state())
        if dipolar_exec_count == 1:
            dialog_self._include_equivalent_sites.setChecked(True)
            dialog_self._all_atoms_radio.setChecked(True)
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(DipolarTensorDialog, "exec", fake_dipolar_exec)

    # 2. NuclearRelaxationDialog: mutate regime/sample/direction on first exec,
    # then assert second open restores them.
    nuclear_opened_states: list[dict[str, object]] = []
    nuclear_exec_count = 0

    def fake_nuclear_exec(dialog_self: NuclearRelaxationDialog) -> int:
        nonlocal nuclear_exec_count
        nuclear_exec_count += 1
        nuclear_opened_states.append(dialog_self.options_state())
        if nuclear_exec_count == 1:
            dialog_self._regime_combo.setCurrentIndex(dialog_self._regime_combo.findData("tf"))
            dialog_self._sample_combo.setCurrentIndex(
                dialog_self._sample_combo.findData("single_crystal")
            )
            dialog_self._direction_x.setText("1")
            dialog_self._direction_y.setText("1")
            dialog_self._direction_z.setText("0")
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(NuclearRelaxationDialog, "exec", fake_nuclear_exec)

    try:
        ctrl.refresh_view()

        ctrl.open_dipolar_tensor(row.id)
        assert row.dipolar_tensor_selector["include_equivalent_sites"] is True
        assert row.dipolar_tensor_selector["mode"] == "selector"
        ctrl.open_dipolar_tensor(row.id)
        assert dipolar_opened_states[1] == row.dipolar_tensor_selector

        ctrl.open_nuclear_widths(row.id)
        assert row.nuclear_relaxation_options["mode"] == "tf_single_crystal"
        assert row.nuclear_relaxation_options["direction"] == [1.0, 1.0, 0.0]
        ctrl.open_nuclear_widths(row.id)
        assert nuclear_opened_states[1] == row.nuclear_relaxation_options

        # Duplicating the row deep-copies both secondary calculator settings.
        ctrl.duplicate_row(row.id)
        copy_row = next(r for r in doc.magnetic_field_rows.values() if r.id != row.id)
        assert copy_row.dipolar_tensor_selector == row.dipolar_tensor_selector
        assert copy_row.nuclear_relaxation_options == row.nuclear_relaxation_options
        assert copy_row.dipolar_tensor_selector is not row.dipolar_tensor_selector
        assert copy_row.nuclear_relaxation_options is not row.nuclear_relaxation_options
    finally:
        ctrl.close_results_windows()
        view.close()


def test_removing_rows_discloses_orphaned_stale_catalogue_sites_for_toolbar_and_inline_remove(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both toolbar/Delete removal and inline ✕ removal warn when removing rows prunes a stale site."""

    from mufinder.services.magnetic_field_rows import add_row_from_stopping_site
    from mufinder.services.stopping_sites import STALE_RELAXATION_REASON

    _svc, doc, host, view, ctrl, _events, _statuses, _pol, _ref = _setup(tmp_path)
    stale_site = StoppingSite(
        name="8c · site 1",
        host_structure_id=host.id,
        origin_kind=STOPPING_SITE_CLUSTER_ORIGIN,
        source_key="site:stale:1",
        fractional_position=[0.5, 0.0, 0.0],
        stale_reason=STALE_RELAXATION_REASON,
    )
    doc.stopping_sites[stale_site.id] = stale_site
    row1 = add_row_from_stopping_site(doc, stale_site.id, label="Calc 1")
    row2 = add_row_from_stopping_site(doc, stale_site.id, label="Calc 2")

    confirm_details: list[str] = []

    def capture_confirm(_parent, _title, _question, *, detail: str = "", **_kw) -> bool:
        confirm_details.append(detail)
        return False

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", capture_confirm)

    try:
        ctrl.refresh_view()

        # Removing only one of the two rows keeps the site used -> no catalogue-removal warning.
        ctrl.remove_rows([row1.id])
        assert confirm_details[-1] == ""

        # Removing both rows together drops the last usage -> discloses catalogue removal.
        ctrl.remove_rows([row1.id, row2.id])
        assert "'8c · site 1' leaves the Site catalogue" in confirm_details[-1]

        # Remove row2 for real so only row1 remains, then test inline ✕ confirmation.
        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_kw: True)
        ctrl.remove_rows([row2.id])
        assert stale_site.id in doc.stopping_sites

        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", capture_confirm)
        remove_btn = view.table.cellWidget(0, view._REMOVE_COLUMN)
        assert remove_btn is not None
        view._on_row_remove_clicked(remove_btn, row1.id)
        assert "'8c · site 1' leaves the Site catalogue" in confirm_details[-1]
    finally:
        ctrl.close_results_windows()
        view.close()
