"""Behaviour tests for ManualMuonSiteDialog and MagneticFieldConfigureDialog."""

from __future__ import annotations

from collections.abc import Sequence
import math
from uuid import uuid4

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QGroupBox, QLabel

import mufinder.app.magnetic_field_configure_dialog as configure_dialog_module
from mufinder.app.magnetic_field_configure_dialog import (
    ContactShellDialog,
    HyperfineResultPickerDialog,
    MagneticFieldConfigureDialog,
    ManualMuonSiteDialog,
    apply_magnetic_field_configure_patch,
)
from mufinder.domain.charge_states import MUONIUM_CHARGE_STATE, POSITIVE_MUON_CHARGE_STATE
from mufinder.domain.models import (
    CalculationRun,
    Job,
    Result,
    StoppingSite,
    Structure,
    STOPPING_SITE_CLUSTER_ORIGIN,
    STOPPING_SITE_UEP_ORIGIN,
)
from mufinder.science.demagnetization import DemagnetizingSample
from mufinder.science.magnetic_structure import (
    AtomSelector,
    MagneticStructureModel,
    build_collinear_component,
)
from mufinder.services.hyperfine_results import (
    NO_MULLIKEN_SPINS_WARNING,
    hyperfine_prefill_candidates_for_row,
)
from mufinder.services.magnetic_field_rows import (
    add_manual_row,
    add_row_from_stopping_site,
)
from mufinder.services.magnetic_samples import create_sample
from mufinder.services.magnetic_structures import create_magnetic_structure
from mufinder.services.project_service import ProjectDocument, ProjectService
from mufinder.workflow.hyperfine import HYPERFINE_CALC_TYPE
from tests.support.magnetic_field_sites import feo_host_structure


def _project_with_host(
    tmp_path, name: str = "MFConfig"
) -> tuple[ProjectService, ProjectDocument, Structure]:
    service = ProjectService()
    doc = service.create_project(tmp_path / f"{name}.mufinder", name)
    host = feo_host_structure()
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    return service, doc, host


def _add_relaxed_stopping_site(
    service: ProjectService,
    doc: ProjectDocument,
    host: Structure,
    *,
    name: str = "Relaxed site 1",
    position: tuple[float, float, float] = (0.25, 0.25, 0.25),
) -> tuple[StoppingSite, Structure, Job]:
    relaxed_struct = Structure(
        id=uuid4(),
        label=f"{name} relaxed",
        lattice_vectors=host.lattice_vectors,
        species=[*host.species, "H:mu"],
        fractional_positions=[*host.fractional_positions, list(position)],
    )
    service.add_structure(doc, relaxed_struct)
    job = Job(id=uuid4(), label=f"relax_{name}")
    doc.jobs[job.id] = job
    run = CalculationRun(id=uuid4(), job_id=job.id, run_index=1)
    result = Result(
        id=uuid4(),
        calculation_run_id=run.id,
        result_type="geometry_optimization",
        derived_structure_ids=[relaxed_struct.id],
    )
    run.result_id = result.id
    doc.runs[run.id] = run
    doc.results[result.id] = result
    site = StoppingSite(
        id=uuid4(),
        name=name,
        charge_state=POSITIVE_MUON_CHARGE_STATE,
        host_structure_id=host.id,
        fractional_position=list(position),
        origin_kind=STOPPING_SITE_CLUSTER_ORIGIN,
        representative_job_id=job.id,
        source_key=f"relax:{job.id}",
        pinned=True,
    )
    doc.stopping_sites[site.id] = site
    return site, relaxed_struct, job


def _add_uep_stopping_site(
    doc: ProjectDocument,
    host: Structure,
    *,
    name: str = "UEP site 1",
    position: tuple[float, float, float] = (0.25, 0.25, 0.25),
) -> StoppingSite:
    site = StoppingSite(
        id=uuid4(),
        name=name,
        charge_state="",
        host_structure_id=host.id,
        fractional_position=list(position),
        origin_kind=STOPPING_SITE_UEP_ORIGIN,
        source_key=f"uep:{uuid4()}",
        pinned=False,
    )
    doc.stopping_sites[site.id] = site
    return site


def _add_hyperfine_result(
    doc: ProjectDocument,
    host: Structure,
    relaxed_struct: Structure,
    relax_job: Job,
    *,
    job_label: str = "hf_site_1",
    spin_density_bohr3: float = 0.015,
    with_mulliken: bool = True,
    host_moments: Sequence[float] | None = None,
    charge_state: str = POSITIVE_MUON_CHARGE_STATE,
) -> Result:
    hf_job = Job(id=uuid4(), label=job_label)
    doc.jobs[hf_job.id] = hf_job
    hf_run = CalculationRun(id=uuid4(), job_id=hf_job.id, run_index=1)
    shell = None
    if with_mulliken:
        moments = list(host_moments) if host_moments is not None else [2.0, 2.0, 0.0]
        shell = {
            "lattice_vectors_ang": [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]],
            "muon_cartesian_ang": [4.0, 4.0, 4.0],
            "host_cartesian_ang": [[2.5, 4.0, 4.0], [5.5, 4.0, 4.0], [4.0, 2.0, 4.0]],
            "host_moments_muB": moments,
        }
    hf_res = Result(
        id=uuid4(),
        calculation_run_id=hf_run.id,
        result_type=HYPERFINE_CALC_TYPE,
        data={
            "spin_density_bohr3": spin_density_bohr3,
            "contact_shell": shell,
            "source_relaxation_job_id": str(relax_job.id),
            "relaxed_structure_id": str(relaxed_struct.id),
            "charge_state": charge_state,
        },
    )
    hf_run.result_id = hf_res.id
    doc.runs[hf_run.id] = hf_run
    doc.results[hf_res.id] = hf_res
    return hf_res


# --- ManualMuonSiteDialog ---------------------------------------------------


def test_manual_muon_site_dialog_live_readout_and_clearance_refusal(qapp, tmp_path) -> None:
    _service, doc, host = _project_with_host(tmp_path, "ManualDialog")
    add_manual_row(doc, (0.25, 0.25, 0.25), label="Manual site 1")

    dialog = ManualMuonSiteDialog(host, document=doc, initial_position=(0.0, 0.0, 0.0))
    try:
        # Auto-increments past existing Manual site 1.
        assert dialog.site_label() == "Manual site 2"
        # At (0, 0, 0) it sits directly on Fe (atom 1) -> refused with < 0.5 Å clearance error.
        assert not dialog._add_button.isEnabled()
        assert dialog._warning_label.isVisibleTo(dialog)
        assert "Fe (atom 1)" in dialog._warning_label.text()
        assert "0.5 Å" in dialog._warning_label.text()
        assert "0.000 Å from Fe (atom 1)" in dialog._nearest_atom_label.text()

        # Programmatic accept cannot bypass clearance refusal.
        dialog.accept()
        assert dialog.result() == QDialog.DialogCode.Rejected

        # Move to clear fractional coordinates -> Cartesian & nearest atom update live.
        dialog._fx_edit.setText("0.25")
        dialog._fy_edit.setText("0.25")
        dialog._fz_edit.setText("0.25")
        assert dialog._add_button.isEnabled()
        assert not dialog._warning_label.isVisibleTo(dialog)
        assert "(0.7500, 0.7500, 0.7500) Å" in dialog._cartesian_label.text()
        assert "1.299 Å" in dialog._nearest_atom_label.text()

        dialog.accept()
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert dialog.fractional_position() == pytest.approx((0.25, 0.25, 0.25))
        assert dialog.cartesian_position() == pytest.approx((0.75, 0.75, 0.75))
    finally:
        dialog.close()


def test_manual_muon_site_dialog_rejects_empty_duplicate_and_blank_coords(qapp, tmp_path) -> None:
    _service, doc, host = _project_with_host(tmp_path, "ManualValidation")
    add_manual_row(doc, (0.25, 0.25, 0.25), label="Taken")

    dialog = ManualMuonSiteDialog(host, document=doc, initial_position=(0.25, 0.25, 0.25))
    try:
        assert dialog._add_button.isEnabled()
        dialog._label_edit.setText("   ")
        assert not dialog._add_button.isEnabled()
        assert "Enter a label" in dialog._warning_label.text()

        dialog._label_edit.setText("taken")
        assert not dialog._add_button.isEnabled()
        assert "already exists" in dialog._warning_label.text()

        dialog._label_edit.setText("Fresh")
        assert dialog._add_button.isEnabled()

        dialog._fy_edit.setText("")
        assert not dialog._add_button.isEnabled()
        assert dialog._cartesian_label.text() == "-"
    finally:
        dialog.close()


# --- MagneticFieldConfigureDialog -------------------------------------------


def test_configure_dialog_enforces_relaxed_structure_for_distortion_and_has_no_applied_field(
    qapp, tmp_path
) -> None:
    service, doc, host = _project_with_host(tmp_path, "RelaxedGate")
    relaxed_site, _relaxed_struct, _job = _add_relaxed_stopping_site(service, doc, host)
    uep_site = _add_uep_stopping_site(doc, host)

    relaxed_row = add_row_from_stopping_site(doc, relaxed_site.id, label="Relaxed")
    uep_row = add_row_from_stopping_site(doc, uep_site.id, label="UEP")
    manual_row = add_manual_row(doc, (0.25, 0.25, 0.25), label="Manual")

    # No applied-field control anywhere in the dialog.
    dlg_relaxed = MagneticFieldConfigureDialog(doc, [relaxed_row])
    try:
        assert dlg_relaxed.windowTitle() == "Configure magnetic field parameters"
        all_texts = [lbl.text().lower() for lbl in dlg_relaxed.findChildren(QLabel)]
        assert not any("applied field" in text for text in all_texts)
        assert dlg_relaxed.relaxed_structure_status() == "TRUE"
        assert dlg_relaxed._relaxed_structure_label.text() == "TRUE"
        assert dlg_relaxed._distortion_checkbox.isEnabled()
        assert "'Relaxed'" in dlg_relaxed._intro_label.text()

        dlg_relaxed._distortion_checkbox.setChecked(True)
        dlg_relaxed.accept()
        assert dlg_relaxed.result() == QDialog.DialogCode.Accepted
        patch = dlg_relaxed.patch()
        assert patch.changed_fields == frozenset({"include_distortion"})
        assert patch.include_distortion is True
        apply_magnetic_field_configure_patch(doc, [relaxed_row.id], patch)
        assert doc.magnetic_field_rows[relaxed_row.id].include_distortion is True
    finally:
        dlg_relaxed.close()

    # UEP row -> Relaxed structure is FALSE; distortion disabled & unchecked.
    dlg_uep = MagneticFieldConfigureDialog(doc, [uep_row])
    try:
        assert dlg_uep.relaxed_structure_status() == "FALSE"
        assert dlg_uep._relaxed_structure_label.text() == "FALSE"
        assert not dlg_uep._distortion_checkbox.isEnabled()
        assert not dlg_uep._distortion_checkbox.isChecked()
        assert "relaxed structure" in dlg_uep._distortion_checkbox.toolTip().lower()
        assert "unrelaxed" in dlg_uep._site_summary_label.text().lower()
    finally:
        dlg_uep.close()

    # Manual row -> Relaxed structure is FALSE; editable fractional coords with clearance check.
    dlg_manual = MagneticFieldConfigureDialog(doc, [manual_row])
    try:
        assert dlg_manual.relaxed_structure_status() == "FALSE"
        assert not dlg_manual._distortion_checkbox.isEnabled()
        assert dlg_manual._manual_fx is not None
        dlg_manual._manual_fx.setText("0.0")
        dlg_manual._manual_fy.setText("0.0")
        dlg_manual._manual_fz.setText("0.0")
        dlg_manual._on_manual_position_edited("0.0")
        assert not dlg_manual._ok_button.isEnabled()
        assert "Fe (atom 1)" in dlg_manual._warning_label.text()

        dlg_manual._manual_fx.setText("0.2")
        dlg_manual._manual_fy.setText("0.3")
        dlg_manual._manual_fz.setText("0.4")
        dlg_manual._on_manual_position_edited("0.4")
        assert dlg_manual._ok_button.isEnabled()
        dlg_manual.accept()
        apply_magnetic_field_configure_patch(doc, [manual_row.id], dlg_manual.patch())
        assert doc.magnetic_field_rows[manual_row.id].manual_fractional_position == pytest.approx(
            (0.2, 0.3, 0.4)
        )
    finally:
        dlg_manual.close()

    # Mixed relaxed + UEP rows -> Relaxed structure is Mixed; distortion disabled; never corrupts relaxed row.
    dlg_mixed = MagneticFieldConfigureDialog(doc, [relaxed_row, uep_row])
    try:
        assert dlg_mixed.relaxed_structure_status() == "Mixed"
        assert dlg_mixed._relaxed_structure_label.text() == "Mixed"
        assert not dlg_mixed._distortion_checkbox.isEnabled()
        assert not dlg_mixed._distortion_checkbox.isChecked()
        assert "relaxed structure" in dlg_mixed._distortion_checkbox.toolTip().lower()

        dlg_mixed._equiv_checkbox.setChecked(False)
        dlg_mixed.accept()
        patch = dlg_mixed.patch()
        assert "include_distortion" not in patch.changed_fields
        apply_magnetic_field_configure_patch(doc, [relaxed_row.id, uep_row.id], patch)
        assert doc.magnetic_field_rows[relaxed_row.id].include_distortion is True
        assert doc.magnetic_field_rows[uep_row.id].include_distortion is False
        assert doc.magnetic_field_rows[relaxed_row.id].include_equivalent_sites is False
        assert doc.magnetic_field_rows[uep_row.id].include_equivalent_sites is False
    finally:
        dlg_mixed.close()


def test_configure_dialog_multi_row_mixed_preserves_untouched_fields(qapp, tmp_path) -> None:
    service, doc, host = _project_with_host(tmp_path, "MultiMixed")
    site1, _, _ = _add_relaxed_stopping_site(service, doc, host, name="Site A")
    site2, _, _ = _add_relaxed_stopping_site(
        service, doc, host, name="Site B", position=(0.25, 0.5, 0.25)
    )
    sample = create_sample(doc, name="Sphere", sample=DemagnetizingSample(shape="sphere"))
    row1 = add_row_from_stopping_site(
        doc,
        site1.id,
        label="Row 1",
        sample_id=sample.id,
        include_equivalent_sites=True,
        include_distortion=True,
        contact_coupling=0.12,
        contact_coupling_unit="angstrom^-3",
        contact_nnn=2,
        contact_rcont=3.0,
        use_measured_magnetization=True,
        measured_magnetization=(0.0, 0.0, 1.5),
    )
    row2 = add_row_from_stopping_site(
        doc,
        site2.id,
        label="Row 2",
        sample_id=sample.id,
        include_equivalent_sites=False,
        include_distortion=False,
        contact_coupling=0.45,
        contact_coupling_unit="T_per_muB",
        contact_nnn=4,
        contact_rcont=5.0,
        use_measured_magnetization=False,
        measured_magnetization=None,
    )

    dialog = MagneticFieldConfigureDialog(doc, [row1, row2])
    try:
        assert dialog.relaxed_structure_status() == "TRUE"
        assert dialog._mixed_notice.isVisibleTo(dialog)
        assert dialog._equiv_checkbox.checkState() == Qt.CheckState.PartiallyChecked
        assert dialog._distortion_checkbox.isEnabled()
        assert dialog._distortion_checkbox.checkState() == Qt.CheckState.PartiallyChecked
        assert dialog._coupling_edit.text() == ""
        assert dialog._coupling_edit.placeholderText() == "<mixed>"
        assert dialog._unit_combo.currentText() == "<mixed>"
        assert "<mixed>" in dialog._shell_summary_label.text()
        assert dialog._use_measured_checkbox.checkState() == Qt.CheckState.PartiallyChecked
        assert all(e.placeholderText() == "<mixed>" for e in dialog._measured_mag_input.edits)

        # Edit ONLY include_equivalent_sites -> all other mixed fields stay untouched.
        dialog._equiv_checkbox.setCheckState(Qt.CheckState.Checked)
        dialog.accept()
        patch = dialog.patch()
        assert patch.changed_fields == frozenset({"include_equivalent_sites"})
        apply_magnetic_field_configure_patch(doc, [row1.id, row2.id], patch)

        assert row1.include_equivalent_sites is True
        assert row2.include_equivalent_sites is True
        assert row1.include_distortion is True
        assert row2.include_distortion is False
        assert row1.contact_coupling == pytest.approx(0.12)
        assert row2.contact_coupling == pytest.approx(0.45)
        assert row1.contact_coupling_unit == "angstrom^-3"
        assert row2.contact_coupling_unit == "T_per_muB"
        assert row1.contact_nnn == 2 and row2.contact_nnn == 4
        assert row1.use_measured_magnetization is True
        assert row2.use_measured_magnetization is False
        assert row1.measured_magnetization == pytest.approx((0.0, 0.0, 1.5))
        assert row2.measured_magnetization is None
    finally:
        dialog.close()


def test_configure_dialog_multi_row_coupling_requires_unit_when_unit_mixed(qapp, tmp_path) -> None:
    _service, doc, _host = _project_with_host(tmp_path, "UnitMixed")
    row1 = add_manual_row(
        doc,
        (0.25, 0.25, 0.25),
        label="R1",
        contact_coupling=0.1,
        contact_coupling_unit="angstrom^-3",
    )
    row2 = add_manual_row(
        doc,
        (0.25, 0.5, 0.25),
        label="R2",
        contact_coupling=0.2,
        contact_coupling_unit="MHz_per_muB",
    )

    dialog = MagneticFieldConfigureDialog(doc, [row1, row2])
    try:
        dialog._coupling_edit.setText("0.5")
        dialog._on_coupling_edited("0.5")
        assert not dialog._ok_button.isEnabled()
        assert "Choose a unit" in dialog._warning_label.text()

        idx = dialog._unit_combo.findData("T_per_muB")
        dialog._unit_combo.setCurrentIndex(idx)
        assert dialog._ok_button.isEnabled()
        dialog.accept()
        apply_magnetic_field_configure_patch(doc, [row1.id, row2.id], dialog.patch())
        assert row1.contact_coupling == pytest.approx(0.5)
        assert row2.contact_coupling == pytest.approx(0.5)
        assert row1.contact_coupling_unit == "T_per_muB"
        assert row2.contact_coupling_unit == "T_per_muB"
    finally:
        dialog.close()


def test_configure_dialog_hyperfine_prefill_single_multi_and_unavailable(
    qapp, tmp_path, monkeypatch
) -> None:
    service, doc, host = _project_with_host(tmp_path, "HFPrefill")
    site, relaxed_struct, relax_job = _add_relaxed_stopping_site(service, doc, host)
    row = add_row_from_stopping_site(doc, site.id, label="Relaxed site")

    # 1. No hyperfine results yet -> disabled with explanatory tooltip.
    dlg_none = MagneticFieldConfigureDialog(doc, [row])
    try:
        assert not dlg_none._fill_hyperfine_button.isEnabled()
        assert (
            "No completed Hyperfine Coupling results" in dlg_none._fill_hyperfine_button.toolTip()
        )
    finally:
        dlg_none.close()

    # 2. Matching result without Mulliken spins -> disabled with Mulliken warning tooltip.
    no_mulliken = _add_hyperfine_result(
        doc, host, relaxed_struct, relax_job, job_label="hf_no_spins", with_mulliken=False
    )
    dlg_no_spins = MagneticFieldConfigureDialog(doc, [row])
    try:
        assert not dlg_no_spins._fill_hyperfine_button.isEnabled()
        assert NO_MULLIKEN_SPINS_WARNING in dlg_no_spins._fill_hyperfine_button.toolTip()
    finally:
        dlg_no_spins.close()
    del doc.results[no_mulliken.id]

    # 3. Single usable matching result -> button fills coupling in Å⁻³ immediately.
    _add_hyperfine_result(
        doc, host, relaxed_struct, relax_job, job_label="hf_pos", spin_density_bohr3=0.02
    )
    candidates, reason = hyperfine_prefill_candidates_for_row(doc, row)
    assert reason == ""
    assert len(candidates) == 1

    dlg_one = MagneticFieldConfigureDialog(doc, [row])
    try:
        assert dlg_one._fill_hyperfine_button.isEnabled()
        assert dlg_one._fill_hyperfine_button.text() == "Fill from Hyperfine Coupling"
        dlg_one._fill_hyperfine_button.click()
        assert dlg_one._coupling_edit.text() == candidates[0].coupling_text
        assert dlg_one._unit_combo.currentData() == "angstrom^-3"
        dlg_one.accept()
        apply_magnetic_field_configure_patch(doc, [row.id], dlg_one.patch())
        assert row.contact_coupling == pytest.approx(float(candidates[0].coupling_text))
        assert row.contact_coupling_unit == "angstrom^-3"
    finally:
        dlg_one.close()

    # 4. Multiple matching results -> button gets ellipsis, opens HyperfineResultPickerDialog.
    _add_hyperfine_result(
        doc,
        host,
        relaxed_struct,
        relax_job,
        job_label="hf_muonium",
        spin_density_bohr3=0.04,
        charge_state=MUONIUM_CHARGE_STATE,
    )
    all_candidates, _ = hyperfine_prefill_candidates_for_row(doc, row)
    assert len(all_candidates) == 2

    def _pick_second(picker: HyperfineResultPickerDialog) -> int:
        picker._combo.setCurrentIndex(1)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(HyperfineResultPickerDialog, "exec", _pick_second)
    dlg_two = MagneticFieldConfigureDialog(doc, [row])
    try:
        assert dlg_two._fill_hyperfine_button.isEnabled()
        assert dlg_two._fill_hyperfine_button.text() == "Fill from Hyperfine Coupling…"
        dlg_two._fill_hyperfine_button.click()
        assert dlg_two._coupling_edit.text() == all_candidates[1].coupling_text
    finally:
        dlg_two.close()


def test_configure_dialog_contact_shell_and_measured_magnetization(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host = _project_with_host(tmp_path, "ShellAndDemag")
    model = MagneticStructureModel(
        components=(
            build_collinear_component(
                label="Fe FM",
                selector=AtomSelector.species("Fe"),
                q_coeff=(0.0, 0.0, 0.0),
                moment=(0.0, 0.0, 2.0),
            ),
        )
    )
    mag_struct = create_magnetic_structure(doc, name="Fe FM", model=model)
    sample = create_sample(doc, name="My Sphere", sample=DemagnetizingSample(shape="sphere"))

    row_no_sample = add_manual_row(
        doc,
        (0.25, 0.25, 0.25),
        label="No sample",
        magnetic_structure_id=mag_struct.id,
        sample_id=None,
    )
    row_with_sample = add_manual_row(
        doc,
        (0.25, 0.25, 0.25),
        label="With sample",
        magnetic_structure_id=mag_struct.id,
        sample_id=sample.id,
        contact_coupling=0.25,
    )

    # Without sample: measured bulk magnetisation disabled.
    dlg_none = MagneticFieldConfigureDialog(doc, [row_no_sample])
    try:
        assert dlg_none._sample_summary_label.text() == "None"
        assert not dlg_none._use_measured_checkbox.isEnabled()
        assert not dlg_none._measured_mag_input.isEnabled()
    finally:
        dlg_none.close()

    # With sample: Shell… updates nnn/rcont, measured bulk magnetisation enables & persists.
    def _accept_shell(shell_dlg: ContactShellDialog) -> int:
        shell_dlg._contact_nnn.setValue(4)
        shell_dlg._contact_rcont.setValue(4.5)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(configure_dialog_module.ContactShellDialog, "exec", _accept_shell)
    dlg_sample = MagneticFieldConfigureDialog(doc, [row_with_sample])
    try:
        assert "My Sphere" in dlg_sample._sample_summary_label.text()
        assert dlg_sample._use_measured_checkbox.isEnabled()
        assert not dlg_sample._measured_mag_input.isEnabled()

        dlg_sample._shell_button.click()
        assert "nnn = 4" in dlg_sample._shell_summary_label.text()
        assert "4.5" in dlg_sample._shell_summary_label.text()

        dlg_sample._use_measured_checkbox.setChecked(True)
        assert dlg_sample._measured_mag_input.isEnabled()
        # Partial entry on a row with no saved vector must not coerce blanks to 0.0.
        dlg_sample._measured_mag_input.edits[2].setText("1.25")
        dlg_sample._on_measured_component_edited(2)
        assert not dlg_sample._ok_button.isEnabled()
        assert "all three" in dlg_sample._warning_label.text().lower()

        dlg_sample._measured_mag_input.edits[0].setText("0.0")
        dlg_sample._on_measured_component_edited(0)
        dlg_sample._measured_mag_input.edits[1].setText("0.0")
        dlg_sample._on_measured_component_edited(1)
        assert dlg_sample._ok_button.isEnabled()
        dlg_sample.accept()
        apply_magnetic_field_configure_patch(doc, [row_with_sample.id], dlg_sample.patch())
        assert row_with_sample.contact_nnn == 4
        assert row_with_sample.contact_rcont == pytest.approx(4.5)
        assert row_with_sample.use_measured_magnetization is True
        assert row_with_sample.measured_magnetization == pytest.approx((0.0, 0.0, 1.25))
    finally:
        dlg_sample.close()


def test_configure_dialog_read_only_inspect_changes_nothing(qapp, tmp_path) -> None:
    _service, doc, _host = _project_with_host(tmp_path, "InspectOnly")
    row = add_manual_row(doc, (0.25, 0.25, 0.25), label="Inspect row", contact_coupling=0.3)

    dialog = MagneticFieldConfigureDialog(doc, [row], read_only=True)
    try:
        assert dialog.windowTitle() == "Inspect magnetic field parameters"
        group_titles = [box.title() for box in dialog.findChildren(QGroupBox)]
        assert "Muon site and contact field" in group_titles
        assert all("&" not in title for title in group_titles)
        assert not dialog._equiv_checkbox.isEnabled()
        assert not dialog._coupling_edit.isEnabled()
        assert not dialog._unit_combo.isEnabled()
        assert not dialog._shell_button.isEnabled()
        assert not dialog._fill_hyperfine_button.isEnabled()
        assert dialog.patch().changed_fields == frozenset()
    finally:
        dialog.close()


def test_configure_dialog_many_rows_intro_and_mixed_measured_validation(qapp, tmp_path) -> None:
    _service, doc, _host = _project_with_host(tmp_path, "ManyRows")
    sample = create_sample(doc, name="Sphere", sample=DemagnetizingSample(shape="sphere"))
    rows = [
        add_manual_row(
            doc,
            (0.2 + 0.05 * i, 0.25, 0.25),
            label=f"Row {i + 1}",
            sample_id=sample.id,
            use_measured_magnetization=(i == 0),
            measured_magnetization=(0.0, 0.0, 1.0) if i == 0 else None,
        )
        for i in range(5)
    ]

    dialog = MagneticFieldConfigureDialog(doc, rows)
    try:
        assert "2\u00a0more" in dialog._intro_label.text()
        assert "'Row 5'" in dialog._intro_label.toolTip()

        # Enabling measured magnetisation while vector is still <mixed> and some rows have None
        # blocks acceptance until all three components are explicitly entered.
        dialog._use_measured_checkbox.setCheckState(Qt.CheckState.Checked)
        assert not dialog._ok_button.isEnabled()
        assert "measured bulk magnetisation" in dialog._warning_label.text().lower()

        # Editing only Mz still leaves Mx and My missing for rows with None.
        dialog._measured_mag_input.edits[2].setText("0.75")
        dialog._on_measured_component_edited(2)
        assert not dialog._ok_button.isEnabled()
        assert dialog._measured_mag_input.edits[0].placeholderText() == "<mixed>"
        assert dialog._measured_mag_input.edits[1].placeholderText() == "<mixed>"

        dialog._measured_mag_input.edits[0].setText("0.0")
        dialog._on_measured_component_edited(0)
        dialog._measured_mag_input.edits[1].setText("0.0")
        dialog._on_measured_component_edited(1)
        assert dialog._ok_button.isEnabled()
        dialog.accept()
        apply_magnetic_field_configure_patch(doc, [r.id for r in rows], dialog.patch())
        for r in rows:
            assert r.use_measured_magnetization is True
            assert r.measured_magnetization == pytest.approx((0.0, 0.0, 0.75))
    finally:
        dialog.close()


def test_configure_dialog_hyperfine_prefill_shows_contact_tie_warning(qapp, tmp_path) -> None:
    service, doc, host = _project_with_host(tmp_path, "HFTie")
    site, relaxed_struct, relax_job = _add_relaxed_stopping_site(service, doc, host)
    # Three equidistant ions with different moments and nnn=2 triggers a contact-shell tie warning.
    hf_job = Job(id=uuid4(), label="hf_tie")
    doc.jobs[hf_job.id] = hf_job
    hf_run = CalculationRun(id=uuid4(), job_id=hf_job.id, run_index=1)
    hf_res = Result(
        id=uuid4(),
        calculation_run_id=hf_run.id,
        result_type=HYPERFINE_CALC_TYPE,
        data={
            "spin_density_bohr3": 0.02,
            "contact_shell": {
                "lattice_vectors_ang": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
                "muon_cartesian_ang": [5.0, 5.0, 5.0],
                "host_cartesian_ang": [[3.5, 5.0, 5.0], [6.5, 5.0, 5.0], [5.0, 3.5, 5.0]],
                "host_moments_muB": [2.0, 2.0, 1.0],
            },
            "source_relaxation_job_id": str(relax_job.id),
            "relaxed_structure_id": str(relaxed_struct.id),
            "charge_state": POSITIVE_MUON_CHARGE_STATE,
        },
    )
    hf_run.result_id = hf_res.id
    doc.runs[hf_run.id] = hf_run
    doc.results[hf_res.id] = hf_res

    row = add_row_from_stopping_site(
        doc, site.id, label="Tie site", contact_nnn=2, contact_rcont=4.0
    )
    dialog = MagneticFieldConfigureDialog(doc, [row])
    try:
        assert dialog._fill_hyperfine_button.isEnabled()
        dialog._fill_hyperfine_button.click()
        assert dialog._warning_label.isVisibleTo(dialog)
        assert dialog._warning_label.text().strip() != ""
    finally:
        dialog.close()


def test_contact_shell_dialog_preserves_untouched_mixed_shell_parameters(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, _host = _project_with_host(tmp_path, "MixedShell")
    row1 = add_manual_row(doc, (0.2, 0.25, 0.25), label="Shell 1", contact_nnn=2, contact_rcont=3.5)
    row2 = add_manual_row(doc, (0.3, 0.25, 0.25), label="Shell 2", contact_nnn=5, contact_rcont=6.0)

    # 1. Opening Shell… and clicking OK without changing anything leaves both fields untouched.
    monkeypatch.setattr(
        configure_dialog_module.ContactShellDialog,
        "exec",
        lambda _dlg: QDialog.DialogCode.Accepted,
    )
    dlg_noop = MagneticFieldConfigureDialog(doc, [row1, row2])
    try:
        assert "<mixed>" in dlg_noop._shell_summary_label.text()
        dlg_noop._shell_button.click()
        assert dlg_noop.patch().changed_fields == frozenset()
        apply_magnetic_field_configure_patch(doc, [row1.id, row2.id], dlg_noop.patch())
        assert (row1.contact_nnn, row1.contact_rcont) == (2, pytest.approx(3.5))
        assert (row2.contact_nnn, row2.contact_rcont) == (5, pytest.approx(6.0))
    finally:
        dlg_noop.close()

    # 2. Editing only rcont updates rcont on both rows while preserving each row's nnn.
    def _edit_only_rcont(shell_dlg: ContactShellDialog) -> int:
        assert shell_dlg._contact_nnn.specialValueText() == "<mixed>"
        assert shell_dlg._contact_nnn.value() == 0
        shell_dlg._contact_rcont.setValue(4.25)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(configure_dialog_module.ContactShellDialog, "exec", _edit_only_rcont)
    dlg_rcont = MagneticFieldConfigureDialog(doc, [row1, row2])
    try:
        dlg_rcont._shell_button.click()
        assert "nnn = <mixed>" in dlg_rcont._shell_summary_label.text()
        assert "4.25" in dlg_rcont._shell_summary_label.text()
        patch = dlg_rcont.patch()
        assert patch.changed_fields == frozenset({"contact_rcont"})
        apply_magnetic_field_configure_patch(doc, [row1.id, row2.id], patch)
        assert row1.contact_nnn == 2
        assert row2.contact_nnn == 5
        assert row1.contact_rcont == pytest.approx(4.25)
        assert row2.contact_rcont == pytest.approx(4.25)
    finally:
        dlg_rcont.close()

    # 3. Unifying mixed nnn to the default value (3) still marks contact_nnn as changed.
    def _unify_nnn_to_default(shell_dlg: ContactShellDialog) -> int:
        shell_dlg._contact_nnn.setValue(3)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(configure_dialog_module.ContactShellDialog, "exec", _unify_nnn_to_default)
    dlg_default = MagneticFieldConfigureDialog(doc, [row1, row2])
    try:
        dlg_default._shell_button.click()
        patch = dlg_default.patch()
        assert patch.changed_fields == frozenset({"contact_nnn"})
        apply_magnetic_field_configure_patch(doc, [row1.id, row2.id], patch)
        assert row1.contact_nnn == 3
        assert row2.contact_nnn == 3
        assert row1.contact_rcont == pytest.approx(4.25)
        assert row2.contact_rcont == pytest.approx(4.25)
    finally:
        dlg_default.close()


def test_hyperfine_prefill_requires_common_contact_shell_on_multi_row_selection(
    qapp, tmp_path, monkeypatch
) -> None:
    service, doc, host = _project_with_host(tmp_path, "MultiShellHF")
    site, relaxed_struct, relax_job = _add_relaxed_stopping_site(service, doc, host)
    _add_hyperfine_result(
        doc, host, relaxed_struct, relax_job, job_label="hf_pos", spin_density_bohr3=0.02
    )
    row1 = add_row_from_stopping_site(
        doc, site.id, label="Site nnn1", contact_nnn=1, contact_rcont=4.0
    )
    row2 = add_row_from_stopping_site(
        doc, site.id, label="Site nnn2", contact_nnn=2, contact_rcont=4.0
    )

    dialog = MagneticFieldConfigureDialog(doc, [row1, row2])
    try:
        assert not dialog._fill_hyperfine_button.isEnabled()
        assert "common contact shell" in dialog._fill_hyperfine_button.toolTip().lower()

        # Once the user sets a common shell via Shell…, Fill from Hyperfine Coupling enables.
        def _set_common_nnn(shell_dlg: ContactShellDialog) -> int:
            shell_dlg._contact_nnn.setValue(2)
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(configure_dialog_module.ContactShellDialog, "exec", _set_common_nnn)
        dialog._shell_button.click()
        assert dialog._fill_hyperfine_button.isEnabled()
        assert dialog._fill_hyperfine_button.text() == "Fill from Hyperfine Coupling"
    finally:
        dialog.close()


def test_measured_magnetization_per_component_mixed_editing_preserves_untouched_axes(
    qapp, tmp_path
) -> None:
    _service, doc, _host = _project_with_host(tmp_path, "PerCompMixed")
    sample = create_sample(doc, name="Sphere", sample=DemagnetizingSample(shape="sphere"))
    row1 = add_manual_row(
        doc,
        (0.2, 0.25, 0.25),
        label="Vec 1",
        sample_id=sample.id,
        use_measured_magnetization=True,
        measured_magnetization=(1.0, 2.0, 3.0),
    )
    row2 = add_manual_row(
        doc,
        (0.3, 0.25, 0.25),
        label="Vec 2",
        sample_id=sample.id,
        use_measured_magnetization=True,
        measured_magnetization=(4.0, 2.0, 6.0),
    )

    dialog = MagneticFieldConfigureDialog(doc, [row1, row2])
    try:
        # Mx and Mz are mixed; My is common (2).
        assert dialog._measured_mag_input.edits[0].placeholderText() == "<mixed>"
        assert dialog._measured_mag_input.edits[1].text() == "2"
        assert dialog._measured_mag_input.edits[1].placeholderText() == ""
        assert dialog._measured_mag_input.edits[2].placeholderText() == "<mixed>"

        # Edit ONLY Mz -> Mx stays <mixed> and each row keeps its own Mx and My.
        dialog._measured_mag_input.edits[2].setText("9.5")
        dialog._on_measured_component_edited(2)
        assert dialog._measured_mag_input.edits[0].placeholderText() == "<mixed>"
        assert dialog._ok_button.isEnabled()
        dialog.accept()
        patch = dialog.patch()
        assert patch.measured_magnetization is None
        assert patch.measured_magnetization_components == (None, None, pytest.approx(9.5))
        apply_magnetic_field_configure_patch(doc, [row1.id, row2.id], patch)
        assert row1.measured_magnetization == pytest.approx((1.0, 2.0, 9.5))
        assert row2.measured_magnetization == pytest.approx((4.0, 2.0, 9.5))
    finally:
        dialog.close()


def test_measured_magnetization_multi_row_skips_unsampled_rows_and_reports_outcome(
    qapp, tmp_path
) -> None:
    _service, doc, _host = _project_with_host(tmp_path, "SampledScope")
    sample = create_sample(doc, name="Sphere", sample=DemagnetizingSample(shape="sphere"))
    sampled_row = add_manual_row(
        doc,
        (0.2, 0.25, 0.25),
        label="With sample",
        sample_id=sample.id,
    )
    unsampled_row = add_manual_row(
        doc,
        (0.3, 0.25, 0.25),
        label="No sample",
        sample_id=None,
    )

    dialog = MagneticFieldConfigureDialog(doc, [sampled_row, unsampled_row])
    try:
        assert dialog._sample_summary_label.text() == "Mixed"
        assert dialog._sample_scope_hint.isVisibleTo(dialog)
        assert "skipped" in dialog._sample_scope_hint.text().lower()

        dialog._equiv_checkbox.setChecked(False)
        dialog._use_measured_checkbox.setChecked(True)
        for axis, val in enumerate(("0.0", "0.5", "1.5")):
            dialog._measured_mag_input.edits[axis].setText(val)
            dialog._on_measured_component_edited(axis)
        assert dialog._ok_button.isEnabled()
        dialog.accept()

        outcome = apply_magnetic_field_configure_patch(
            doc, [sampled_row.id, unsampled_row.id], dialog.patch()
        )
        assert sampled_row.include_equivalent_sites is False
        assert unsampled_row.include_equivalent_sites is False
        assert sampled_row.use_measured_magnetization is True
        assert sampled_row.measured_magnetization == pytest.approx((0.0, 0.5, 1.5))
        assert unsampled_row.use_measured_magnetization is False
        assert unsampled_row.measured_magnetization is None
        assert outcome.skipped_measured_magnetization_row_ids == (unsampled_row.id,)
        assert outcome.skipped_measured_magnetization_labels == ("No sample",)
        assert "1 row" in outcome.skipped_measured_magnetization_message
    finally:
        dialog.close()


def test_manual_coordinates_out_of_range_rejected_in_both_dialogs(qapp, tmp_path) -> None:
    _service, doc, host = _project_with_host(tmp_path, "CoordRange")

    manual_dlg = ManualMuonSiteDialog(host, document=doc, initial_position=(0.25, 0.25, 0.25))
    try:
        assert manual_dlg._add_button.isEnabled()
        manual_dlg._fx_edit.setText("10.2")
        assert not manual_dlg._add_button.isEnabled()
        assert "between -10 and 10" in manual_dlg._warning_label.text()
        manual_dlg.accept()
        assert manual_dlg.result() != QDialog.DialogCode.Accepted
    finally:
        manual_dlg.close()

    row = add_manual_row(doc, (0.25, 0.25, 0.25), label="Manual row")
    cfg_dlg = MagneticFieldConfigureDialog(doc, [row])
    try:
        assert cfg_dlg._manual_fx is not None
        cfg_dlg._manual_fx.setText("-10.5")
        cfg_dlg._on_manual_position_edited("-10.5")
        assert not cfg_dlg._ok_button.isEnabled()
        assert "between -10 and 10" in cfg_dlg._warning_label.text()
        cfg_dlg.accept()
        assert cfg_dlg.result() != QDialog.DialogCode.Accepted
    finally:
        cfg_dlg.close()


def test_hyperfine_prefill_recalculates_or_prompts_when_contact_shell_changes(
    qapp, tmp_path, monkeypatch
) -> None:
    service, doc, host = _project_with_host(tmp_path, "ShellRecalc")
    site, relaxed_struct, relax_job = _add_relaxed_stopping_site(service, doc, host)
    # Two Fe ions at different distances with different moments -> nnn=1 vs nnn=2 gives different coupling.
    hf_job = Job(id=uuid4(), label="hf_recalc")
    doc.jobs[hf_job.id] = hf_job
    hf_run = CalculationRun(id=uuid4(), job_id=hf_job.id, run_index=1)
    hf_res = Result(
        id=uuid4(),
        calculation_run_id=hf_run.id,
        result_type=HYPERFINE_CALC_TYPE,
        data={
            "spin_density_bohr3": 0.02,
            "contact_shell": {
                "lattice_vectors_ang": [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]],
                "muon_cartesian_ang": [4.0, 4.0, 4.0],
                "host_cartesian_ang": [[2.5, 4.0, 4.0], [6.0, 4.0, 4.0]],
                "host_moments_muB": [1.0, 3.0],
            },
            "source_relaxation_job_id": str(relax_job.id),
            "relaxed_structure_id": str(relaxed_struct.id),
            "charge_state": POSITIVE_MUON_CHARGE_STATE,
        },
    )
    hf_run.result_id = hf_res.id
    doc.runs[hf_run.id] = hf_run
    doc.results[hf_res.id] = hf_res

    row = add_row_from_stopping_site(
        doc, site.id, label="Recalc site", contact_nnn=1, contact_rcont=3.5
    )
    dialog = MagneticFieldConfigureDialog(doc, [row])
    try:
        dialog._fill_hyperfine_button.click()
        coupling_nnn1 = float(dialog._coupling_edit.text())
        assert dialog._ok_button.isEnabled()

        # 1. Changing to nnn=2 (valid) recalculates the filled coupling automatically.
        def _set_nnn2(shell_dlg: ContactShellDialog) -> int:
            shell_dlg._contact_nnn.setValue(2)
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(configure_dialog_module.ContactShellDialog, "exec", _set_nnn2)
        dialog._shell_button.click()
        coupling_nnn2 = float(dialog._coupling_edit.text())
        assert not math.isclose(coupling_nnn1, coupling_nnn2, rel_tol=1e-3)
        assert dialog._ok_button.isEnabled()

        # 2. Changing to nnn=4, rcont=5.0 (reaches outside the 8 Å cell) invalidates prefill.
        def _set_nnn4(shell_dlg: ContactShellDialog) -> int:
            shell_dlg._contact_nnn.setValue(4)
            shell_dlg._contact_rcont.setValue(5.0)
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(configure_dialog_module.ContactShellDialog, "exec", _set_nnn4)
        dialog._shell_button.click()
        assert not dialog._ok_button.isEnabled()
        assert "contact shell changed" in dialog._warning_label.text().lower()

        # Entering a manual coupling clears the stale-prefill prompt and re-enables OK.
        dialog._coupling_edit.setText("0.25")
        dialog._on_coupling_edited("0.25")
        assert dialog._ok_button.isEnabled()
    finally:
        dialog.close()


def test_contact_shell_dialog_rejects_radii_below_minimum_in_mixed_mode(qapp) -> None:
    dlg = ContactShellDialog(nnn_mixed=True, rcont_mixed=True)
    try:
        assert dlg._ok_button is not None
        assert dlg._ok_button.isEnabled()
        assert not dlg.rcont_edited()

        dlg._contact_rcont.setValue(0.05)
        assert not dlg._ok_button.isEnabled()
        assert "at least 0.1" in dlg._contact_tie_warning.text()
        dlg.accept()
        assert dlg.result() != QDialog.DialogCode.Accepted
        assert not dlg.rcont_edited()

        # Restoring to 0.0 (<mixed>) re-enables OK and leaves rcont unedited.
        dlg._contact_rcont.setValue(0.0)
        assert dlg._ok_button.isEnabled()
        assert not dlg.rcont_edited()
    finally:
        dlg.close()


def test_prefilled_high_precision_coords_and_small_hyperfine_coupling_stay_valid(
    qapp, tmp_path
) -> None:
    service, doc, host = _project_with_host(tmp_path, "SmallValues")
    manual_row = add_manual_row(
        doc,
        (0.000123456, 0.25, 0.5),
        label="Tiny coord",
    )
    cfg_manual = MagneticFieldConfigureDialog(doc, [manual_row])
    try:
        assert cfg_manual._manual_fx is not None
        assert cfg_manual._manual_fx.hasAcceptableInput()
        assert cfg_manual._ok_button.isEnabled()
        # Unrelated edit (toggle equivalent sites) succeeds without re-rejecting coordinates.
        cfg_manual._equiv_checkbox.setChecked(False)
        assert cfg_manual._ok_button.isEnabled()
        cfg_manual.accept()
        assert cfg_manual.result() == QDialog.DialogCode.Accepted
    finally:
        cfg_manual.close()

    # Small hyperfine prefill (~1.23456789e-6 and ~1.234567e-4) satisfies coupling validator.
    site, relaxed_struct, relax_job = _add_relaxed_stopping_site(service, doc, host)
    _add_hyperfine_result(
        doc,
        host,
        relaxed_struct,
        relax_job,
        job_label="hf_tiny",
        spin_density_bohr3=1.23456789e-6 * 2.0 * (0.529177210903**3),
    )
    site_row = add_row_from_stopping_site(
        doc, site.id, label="Tiny HF", contact_nnn=2, contact_rcont=4.0
    )
    cfg_hf = MagneticFieldConfigureDialog(doc, [site_row])
    try:
        cfg_hf._fill_hyperfine_button.click()
        assert cfg_hf._coupling_edit.hasAcceptableInput()
        assert cfg_hf._ok_button.isEnabled()
        cfg_hf.accept()
        assert cfg_hf.result() == QDialog.DialogCode.Accepted
    finally:
        cfg_hf.close()


def test_unchecking_measured_magnetization_clears_invalid_edit_and_enables_ok(
    qapp, tmp_path
) -> None:
    _service, doc, _host = _project_with_host(tmp_path, "DisableAfterInvalid")
    sample = create_sample(doc, name="Sphere", sample=DemagnetizingSample(shape="sphere"))
    row = add_manual_row(
        doc,
        (0.25, 0.25, 0.25),
        label="Sampled row",
        sample_id=sample.id,
        use_measured_magnetization=False,
        measured_magnetization=None,
    )
    dialog = MagneticFieldConfigureDialog(doc, [row])
    try:
        dialog._use_measured_checkbox.setChecked(True)
        dialog._measured_mag_input.edits[0].setText("5000.0")  # out of [-1000, 1000] range
        dialog._on_measured_component_edited(0)
        assert not dialog._ok_button.isEnabled()

        # Unchecking Measured bulk magnetisation re-enables OK without repairing disabled boxes.
        dialog._use_measured_checkbox.setChecked(False)
        assert dialog._ok_button.isEnabled()
        dialog.accept()
        assert dialog.result() == QDialog.DialogCode.Accepted
        patch = dialog.patch()
        assert patch.use_measured_magnetization is False
        assert "measured_magnetization" not in patch.changed_fields
    finally:
        dialog.close()
