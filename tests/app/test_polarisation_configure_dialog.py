"""Behaviour tests for the 3-stage PolarisationConfigureDialog."""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDoubleSpinBox, QPushButton

from mufinder.app.polarisation_configure_dialog import PolarisationConfigureDialog
from mufinder.domain.models import Structure, magnetic_field_row_owner
from mufinder.science.magnetic_fields import MagneticFieldGroupMember, MagneticFieldResult
from mufinder.science.magnetic_structure import MagneticStructureModel
from mufinder.science.nuclear_relaxation import nuclear_sigma_summary
from mufinder.science.polarisation_simulation import (
    GRAIN_ISOTROPY_WARNING,
    PolarisationSettings,
)
from mufinder.services.magnetic_field_results import (
    CALCULATION_VERSION_KEY,
    MAGNETIC_FIELD_RESULT_TYPE,
    OLDER_METHOD_RESULTS_NOTE,
    UEP_SITE_SOURCE,
    UNRELAXED_RESULTS_NOTE,
    magnetic_field_result,
)
from mufinder.services.magnetic_field_rows import add_manual_row, store_row_field_result
from mufinder.services.magnetic_structures import create_magnetic_structure
from mufinder.services.polarisation_simulations import (
    FieldSource,
    SimulationSource,
    default_simulation_title,
    field_sources,
    format_experiment_summary,
    format_relaxation_summary,
)
from mufinder.services.project_service import ProjectService
from tests.support.field_results import ZERO, field_result
from tests.support.keyboard import screen_order_faults, tab_walk
from tests.support.magnetic_field_sites import feo_host_structure
from tests.support.magnetic_fields import set_direction_inputs_text, z_moment_component
from tests.support.qt import open_and_take_focus


def _two_source_project(tmp_path):
    """Build a project with an FeO host and two completed field calculation rows."""

    service = ProjectService()
    doc = service.create_project(tmp_path / "pol_cfg.mufinder", "PolarisationCfg")
    host = feo_host_structure()
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    mag_struct = create_magnetic_structure(
        doc,
        name="FM z",
        model=MagneticStructureModel(components=(z_moment_component("c1", "FM z", 0),)),
    )
    row_a = add_manual_row(
        doc, (0.25, 0.25, 0.25), label="Site A", magnetic_structure_id=mag_struct.id
    )
    row_b = add_manual_row(
        doc, (0.25, 0.5, 0.25), label="Site B", magnetic_structure_id=mag_struct.id
    )
    store_row_field_result(
        doc,
        row_a.id,
        kind="commensurate",
        results=[field_result((0.0, 0.0, 0.12), label="site A", position=(0.25, 0.25, 0.25))],
    )
    store_row_field_result(
        doc,
        row_b.id,
        kind="commensurate",
        results=[field_result((0.0, 0.0, 0.08), label="site B", position=(0.25, 0.5, 0.25))],
    )
    return doc, host, row_a, row_b


def _make_source(
    owner: str,
    title: str,
    *,
    site_text: str = "Mu-1 (0.25, 0.25, 0.25)",
    magnetic_structure_name: str = "FM z",
    field_summary: str = "0.1200",
    site_source: str | None = None,
    applied_T: tuple[float, float, float] | None = ZERO,
    applied_magnitudes_T: tuple[float, ...] = (),
    muon_positions: tuple[tuple[float, float, float], ...] = ((0.25, 0.25, 0.25),),
) -> FieldSource:
    return FieldSource(
        owner=owner,
        record_id=f"rec-{owner}",
        title=title,
        kind="commensurate",
        site_labels=(title,),
        site_source=site_source,
        applied_T=applied_T,
        applied_magnitudes_T=applied_magnitudes_T,
        site_text=site_text,
        magnetic_structure_name=magnetic_structure_name,
        field_summary=field_summary,
        muon_positions=muon_positions,
    )


def _set_row_checked(dialog: PolarisationConfigureDialog, row: int, checked: bool) -> None:
    item = dialog._sources_table.item(row, 0)
    assert item is not None
    item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)


def _set_row_weight(dialog: PolarisationConfigureDialog, row: int, weight: float) -> None:
    widget = dialog._sources_table.cellWidget(row, 5)
    assert isinstance(widget, QDoubleSpinBox)
    widget.setValue(weight)


def _isotropic_cubic_result(
    position: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> MagneticFieldResult:
    """Six equal-magnitude ±x/±y/±z members whose first and second moments are isotropic."""

    vectors = (
        (0.1, 0.0, 0.0),
        (-0.1, 0.0, 0.0),
        (0.0, 0.1, 0.0),
        (0.0, -0.1, 0.0),
        (0.0, 0.0, 0.1),
        (0.0, 0.0, -0.1),
    )
    members = tuple(
        MagneticFieldGroupMember(
            site_label=f"m{idx + 1}",
            muon_position=position,
            dipolar=vec,
            lorentz=ZERO,
            contact=ZERO,
            demag=ZERO,
            applied=ZERO,
        )
        for idx, vec in enumerate(vectors)
    )
    return MagneticFieldResult(
        site_label="iso",
        muon_position=position,
        dipolar=vectors[0],
        lorentz=ZERO,
        contact=ZERO,
        demag=ZERO,
        applied=ZERO,
        multiplicity=len(members),
        members=members,
    )


def test_create_and_edit_modes_titles_buttons_and_submit_modes(qapp, tmp_path) -> None:
    doc, _host, _row_a, _row_b = _two_source_project(tmp_path)

    create_dlg = PolarisationConfigureDialog(doc)
    try:
        assert create_dlg.windowTitle() == "New polarisation simulation"
        assert create_dlg._primary_button.text() == "Simulate"
        assert create_dlg._primary_button.isDefault()
        assert create_dlg._save_as_new_button is None
        assert create_dlg._cancel_button.text().replace("&", "") == "Cancel"
        assert create_dlg.submit_mode() == "create"
        # First available source is ticked by default.
        assert len(create_dlg.selected_sources()) == 1
        assert create_dlg.selected_sources()[0][0].title == "Site A"
        assert create_dlg.selected_sources()[0][1] == pytest.approx(1.0)
        assert create_dlg.raw_title() == ""
        assert create_dlg.title() == default_simulation_title(
            [create_dlg.selected_sources()[0][0]], create_dlg.settings()
        )
        create_dlg._primary_button.click()
        assert create_dlg.result() == PolarisationConfigureDialog.DialogCode.Accepted
        assert create_dlg.submit_mode() == "create"
    finally:
        create_dlg.close()

    # Edit mode: Update simulation (default) vs Save as new
    sources = field_sources(doc)
    edit_dlg = PolarisationConfigureDialog(
        doc,
        selected_source_ids=[sources[0].owner, sources[1].owner],
        weights={sources[0].owner: 1.0, sources[1].owner: 3.0},
        settings=PolarisationSettings(geometry="longitudinal", applied_field_mT=25.0),
        title="Baseline run",
        edit_mode=True,
    )
    try:
        assert edit_dlg.windowTitle() == "Configure polarisation simulation — Baseline run"
        assert edit_dlg._primary_button.text() == "Update simulation"
        assert edit_dlg._primary_button.isDefault()
        assert edit_dlg._save_as_new_button is not None
        assert edit_dlg._save_as_new_button.text() == "Save as new"
        assert not edit_dlg._save_as_new_button.isDefault()
        assert edit_dlg.title() == "Baseline run"
        assert edit_dlg.selected_source_ids() == [sources[0].owner, sources[1].owner]
        assert edit_dlg.source_weights() == {
            sources[0].owner: pytest.approx(1.0),
            sources[1].owner: pytest.approx(3.0),
        }

        edit_dlg._save_as_new_button.click()
        assert edit_dlg.result() == PolarisationConfigureDialog.DialogCode.Accepted
        assert edit_dlg.submit_mode() == "save_as_new"
    finally:
        edit_dlg.close()

    edit_update_dlg = PolarisationConfigureDialog(doc, title="Run 2", edit_mode=True)
    try:
        edit_update_dlg._primary_button.click()
        assert edit_update_dlg.result() == PolarisationConfigureDialog.DialogCode.Accepted
        assert edit_update_dlg.submit_mode() == "update"
    finally:
        edit_update_dlg.close()


def test_stage_navigation_tabs_back_next_and_persistent_summary(qapp, tmp_path) -> None:
    doc, _host, _row_a, _row_b = _two_source_project(tmp_path)
    dlg = PolarisationConfigureDialog(doc)
    dlg.show()
    qapp.processEvents()
    try:
        tabs = [dlg._tabs.tabText(i) for i in range(dlg._tabs.count())]
        assert tabs == ["1. Field sources", "2. Experiment", "3. Relaxation and window"]
        assert all("&" not in label for label in tabs)

        assert dlg.current_stage() == 0
        assert not dlg._back_button.isEnabled()
        assert dlg._next_button.isEnabled()

        # Step forward with Next →
        dlg._next_button.click()
        assert dlg.current_stage() == 1
        assert dlg._back_button.isEnabled()
        assert dlg._next_button.isEnabled()

        dlg._next_button.click()
        assert dlg.current_stage() == 2
        assert dlg._back_button.isEnabled()
        assert not dlg._next_button.isEnabled()

        # Step back with ← Back
        dlg._back_button.click()
        assert dlg.current_stage() == 1

        # Direct jump to tab 0
        dlg._tabs.setCurrentIndex(0)
        assert dlg.current_stage() == 0
        assert not dlg._back_button.isEnabled()

        # Persistent live summary matches services helpers + end time
        settings = dlg.settings()
        summary = dlg._summary_label.text()
        assert "Site A" in summary
        assert format_experiment_summary(settings) in summary
        assert format_relaxation_summary(settings) in summary
        assert "10 μs" in summary
    finally:
        dlg.close()


def test_stage1_columns_live_percentage_shares_warnings_and_validation(qapp, tmp_path) -> None:
    doc, _host, row_a, row_b = _two_source_project(tmp_path)
    # Mark row_a's stored field record as an older calculation method and unrelaxed UEP site.
    rec_a = magnetic_field_result(
        doc, magnetic_field_row_owner(row_a.id), MAGNETIC_FIELD_RESULT_TYPE
    )
    assert rec_a is not None
    rec_a.data[CALCULATION_VERSION_KEY] = 0
    rec_a.data["site_source"] = UEP_SITE_SOURCE

    dlg = PolarisationConfigureDialog(doc)
    dlg.show()
    qapp.processEvents()
    try:
        table = dlg._sources_table
        headers = [table.horizontalHeaderItem(col).text() for col in range(table.columnCount())]
        assert headers == [
            "Use",
            "Field calculation",
            "Site",
            "Magnetic structure",
            "|B| (T)",
            "Weight",
        ]
        assert table.rowCount() == 2
        assert table.item(0, 1).text() == "Site A"
        assert table.item(0, 3).text() == "FM z"
        assert table.item(0, 4).text() != "–"
        assert table.cellWidget(0, 5).accessibleName() == "Weight for Site A"
        assert table.cellWidget(1, 5).accessibleName() == "Weight for Site B"

        # Site A is ticked by default -> unrelaxed & older-method notes visible.
        assert dlg._unrelaxed_note.isVisible()
        assert UNRELAXED_RESULTS_NOTE in dlg._unrelaxed_note.text()
        assert dlg._older_method_note.isVisible()
        assert OLDER_METHOD_RESULTS_NOTE in dlg._older_method_note.text()
        assert dlg._share_label.text() == "1 field calculation selected: Site A (100%)."

        # Tick Site B with weight 3.0 -> 25% / 75% share readout.
        _set_row_checked(dlg, 1, True)
        _set_row_weight(dlg, 0, 1.0)
        _set_row_weight(dlg, 1, 3.0)
        assert (
            dlg._share_label.text() == "2 field calculations selected: Site A (25%), Site B (75%)."
        )

        # Untick Site A -> unrelaxed and older-method notes hide cleanly.
        _set_row_checked(dlg, 0, False)
        assert not dlg._unrelaxed_note.isVisible()
        assert not dlg._older_method_note.isVisible()
        assert dlg._share_label.text() == "1 field calculation selected: Site B (100%)."

        # Set ticked row weight to 0 -> disables submit with explicit reason.
        _set_row_weight(dlg, 1, 0.0)
        assert not dlg._primary_button.isEnabled()
        assert "positive weight" in dlg._summary_label.text().lower()
        dlg.accept()
        assert dlg.result() == 0

        # Untick all rows -> disables submit with explicit reason.
        _set_row_weight(dlg, 1, 1.0)
        _set_row_checked(dlg, 1, False)
        assert not dlg._primary_button.isEnabled()
        assert "at least one field calculation" in dlg._summary_label.text().lower()
        assert dlg._share_label.text() == "No field calculations selected."
    finally:
        dlg.close()


def test_stage1_missing_edit_source_and_legacy_applied_field_notes(qapp) -> None:
    src_a = _make_source(
        "row:a", "Site A", applied_T=(0.0, 0.0, 0.05), applied_magnitudes_T=(0.05,)
    )
    src_b = _make_source(
        "row:b", "Site B", applied_T=(0.0, 0.0, 0.10), applied_magnitudes_T=(0.10,)
    )
    dlg = PolarisationConfigureDialog(
        sources=[src_a, src_b],
        initial_sources=[
            SimulationSource("row:a", "rec-a", "Site A", 1.0),
            SimulationSource("row:gone", "rec-gone", "Deleted site", 1.0),
        ],
        edit_mode=True,
        title="Edited run",
    )
    dlg.show()
    qapp.processEvents()
    try:
        assert dlg._missing_sources_note.isVisible()
        assert "Deleted site" in dlg._missing_sources_note.text()

        # Only Site A ticked -> uniform 50 mT legacy applied field note.
        assert dlg._legacy_applied_note.isVisible()
        assert "50 mT" in dlg._legacy_applied_note.text()

        # Tick Site B (100 mT) as well -> mixed legacy applied field warning.
        _set_row_checked(dlg, 1, True)
        assert dlg._legacy_applied_note.isVisible()
        assert "differing legacy applied fields" in dlg._legacy_applied_note.text().lower()
    finally:
        dlg.close()


def test_stage2_geometry_applied_field_precision_and_single_crystal_validation(qapp) -> None:
    src_plain = _make_source("row:1", "Site A")
    src_legacy = _make_source(
        "row:2", "Site Legacy", applied_T=(0.0, 0.0, 0.025), applied_magnitudes_T=(0.025,)
    )
    host = feo_host_structure()
    dlg = PolarisationConfigureDialog(
        sources=[src_plain, src_legacy],
        host=host,
        selected_source_ids=["row:1"],
    )
    dlg.show()
    dlg.set_current_stage(1)
    qapp.processEvents()
    try:
        # ZF defaults: applied field row and crystal orientation rows are hidden.
        assert dlg._zf_radio.isChecked()
        assert not dlg._applied_field_row.isVisible()
        assert dlg._polycrystal_radio.isChecked()
        assert not dlg._along_beam.isVisible()
        assert not dlg._along_spin.isVisible()
        assert "Zero field" in dlg._lab_frame_hint.text()

        # Switching ZF -> LF defaults applied field from 0 to 100 mT.
        dlg._lf_radio.setChecked(True)
        qapp.processEvents()
        assert dlg._applied_field_row.isVisible()
        assert dlg._applied_field_edit.text() == "100"
        assert dlg.settings().geometry == "longitudinal"
        assert dlg.settings().applied_field_mT == pytest.approx(100.0)
        assert "100 mT" in dlg._lab_frame_hint.text()

        # Sub-μT and scientific notation round-trip cleanly without truncation.
        dlg._applied_field_edit.setText("0.0004")
        assert dlg._primary_button.isEnabled()
        assert dlg.settings().applied_field_mT == pytest.approx(0.0004)

        dlg._applied_field_edit.setText("1e-9")
        assert dlg._primary_button.isEnabled()
        assert dlg.settings().applied_field_mT == pytest.approx(1e-9)

        # Incomplete scientific notation / malformed text is rejected.
        for bad in ("1e", "1e-", "1_000", "-5", "nan"):
            dlg._applied_field_edit.setText(bad)
            assert not dlg._primary_button.isEnabled(), bad
            assert dlg._experiment_warning.isVisible(), bad
            with pytest.raises(ValueError):
                dlg.settings()

        # 0 mT in LF without legacy applied field is rejected.
        dlg._applied_field_edit.setText("0")
        assert not dlg._primary_button.isEnabled()
        assert "positive applied field" in dlg._summary_label.text().lower()

        # Switching to the uniform-legacy source allows 0 mT (adopts 25 mT).
        _set_row_checked(dlg, 0, False)
        _set_row_checked(dlg, 1, True)
        assert dlg._primary_button.isEnabled()
        assert dlg.settings().applied_field_mT == pytest.approx(0.0)
        assert "25 mT" in dlg._applied_field_hint.text()

        # Returning to plain source + explicit 25 mT -> ZF -> TF preserves 25 mT.
        _set_row_checked(dlg, 0, True)
        _set_row_checked(dlg, 1, False)
        dlg._applied_field_edit.setText("25")
        dlg._zf_radio.setChecked(True)
        assert not dlg._applied_field_row.isVisible()
        assert dlg.settings().applied_field_mT == pytest.approx(0.0)
        dlg._tf_radio.setChecked(True)
        assert dlg._applied_field_row.isVisible()
        assert dlg._applied_field_edit.text() == "25"
        assert dlg.settings().applied_field_mT == pytest.approx(25.0)

        # Single crystal in LF shows [uvw] along beam ONLY; TF reveals [uvw] along spin too.
        dlg._lf_radio.setChecked(True)
        dlg._single_crystal_radio.setChecked(True)
        qapp.processEvents()
        assert dlg._along_beam.isVisible()
        assert not dlg._along_spin.isVisible()

        dlg._tf_radio.setChecked(True)
        qapp.processEvents()
        assert dlg._along_beam.isVisible()
        assert dlg._along_spin.isVisible()
        assert "projected onto +x" in dlg._lab_frame_hint.text()

        # Reject zero beam vector.
        set_direction_inputs_text(dlg._along_beam.edits, (0.0, 0.0, 0.0))
        assert not dlg._primary_button.isEnabled()
        assert "non-zero" in dlg._summary_label.text().lower()

        # Reject parallel TF beam and spin vectors.
        set_direction_inputs_text(dlg._along_beam.edits, (1.0, 1.0, 0.0))
        set_direction_inputs_text(dlg._along_spin.edits, (2.0, 2.0, 0.0))
        assert not dlg._primary_button.isEnabled()
        assert "parallel" in dlg._summary_label.text().lower()

        # Distinct non-parallel TF vectors succeed.
        set_direction_inputs_text(dlg._along_spin.edits, (0.0, 0.0, 1.0))
        assert dlg._primary_button.isEnabled()
        resolved = dlg.settings()
        assert resolved.crystal_along_beam_uvw == (1.0, 1.0, 0.0)
        assert resolved.crystal_along_spin_uvw == (0.0, 0.0, 1.0)
    finally:
        dlg.close()


def test_stage2_sub_microtesla_initial_settings_round_trip(qapp) -> None:
    src = _make_source("row:1", "Site A")
    for field_mT in (0.0004, 1e-9):
        dlg = PolarisationConfigureDialog(
            sources=[src],
            settings=PolarisationSettings(geometry="transverse", applied_field_mT=field_mT),
            edit_mode=True,
            title="Tiny field",
        )
        try:
            assert dlg.settings().applied_field_mT == pytest.approx(field_mT)
            assert dlg._primary_button.isEnabled()
        finally:
            dlg.close()


def test_stage3_nuclear_sigma_dynamics_auto_switch_and_label_placeholder(qapp) -> None:
    host = feo_host_structure()
    pos = (0.25, 0.25, 0.25)
    src = _make_source("row:1", "FeO site", muon_positions=(pos,))
    expected_sigma = nuclear_sigma_summary(host, (pos,))

    dlg = PolarisationConfigureDialog(
        sources=[src],
        host=host,
        field_results_by_source={"row:1": [field_result((0.0, 0.0, 0.12), position=pos)]},
    )
    dlg.show()
    dlg.set_current_stage(2)
    qapp.processEvents()
    try:
        # Nuclear dipolar fields checked by default with cached per-source readout.
        assert dlg._include_nuclear_check.isChecked()
        sigma_text = dlg._nuclear_sigma_label.text()
        assert "FeO site" in sigma_text
        assert f"ZF {expected_sigma.zf_sigma_per_us:.3g} μs⁻¹" in sigma_text
        assert f"TF {expected_sigma.tf_sigma_per_us:.3g} μs⁻¹" in sigma_text

        # End time default + wrapped automatic-numerics caption + dynamic label placeholder.
        assert dlg._end_time_spin.value() == pytest.approx(10.0)
        assert (
            dlg._numerics_caption.text()
            == "Time grid, powder sphere quadrature, exact dynamics, and ×4 zero-padded "
            "baseline-subtracted spectra are chosen automatically."
        )
        assert dlg._label_edit.placeholderText() == "FeO site · ZF powder"

        # None (static) hides both rate panels.
        assert dlg._dynamics_none_radio.isChecked()
        assert not dlg._phenom_panel.isVisible()
        assert not dlg._strong_panel.isVisible()

        # Phenomenological rates reveals σ and λz only.
        dlg._dynamics_phenom_radio.setChecked(True)
        qapp.processEvents()
        assert dlg._phenom_panel.isVisible()
        assert not dlg._strong_panel.isVisible()
        dlg._sigma_spin.setValue(0.35)
        dlg._lambda_z_spin.setValue(0.12)
        phenom = dlg.settings()
        assert phenom.dynamics_model == "phenomenological"
        assert phenom.sigma_per_us == pytest.approx(0.35)
        assert phenom.lambda_z_per_us == pytest.approx(0.12)
        assert phenom.collision_rate_per_us == pytest.approx(0.0)

        # Strong collision reveals ν only and warns on anisotropic grain field when ν > 0.
        dlg._dynamics_strong_radio.setChecked(True)
        qapp.processEvents()
        assert not dlg._phenom_panel.isVisible()
        assert dlg._strong_panel.isVisible()
        assert not dlg._isotropy_warning_label.isVisible()  # ν == 0

        dlg._collision_rate_spin.setValue(2.5)
        qapp.processEvents()
        assert dlg._isotropy_warning_label.isVisible()
        assert dlg._isotropy_warning_label.text() == GRAIN_ISOTROPY_WARNING
        assert "ν = 2.5 μs⁻¹" in dlg._label_edit.placeholderText()

        strong = dlg.settings()
        assert strong.dynamics_model == "strong_collision"
        assert strong.collision_rate_per_us == pytest.approx(2.5)
        assert strong.sigma_per_us == pytest.approx(0.0)
        assert strong.lambda_z_per_us == pytest.approx(0.0)

        # Switching Stage 2 to TF disables Strong collision and auto-switches to None (static).
        dlg._tf_radio.setChecked(True)
        qapp.processEvents()
        assert not dlg._dynamics_strong_radio.isEnabled()
        assert dlg._dynamics_none_radio.isChecked()
        assert not dlg._strong_panel.isVisible()
        assert dlg._strong_unavailable_note.isVisible()
        assert "None (static)" in dlg._strong_unavailable_note.text()
        assert dlg.settings().dynamics_model == "none"

        # Returning to ZF polycrystal re-enables Strong collision.
        dlg._zf_radio.setChecked(True)
        qapp.processEvents()
        assert dlg._dynamics_strong_radio.isEnabled()
        assert not dlg._strong_unavailable_note.isVisible()

        # Single crystal in ZF also disables Strong collision with explicit reason.
        dlg._single_crystal_radio.setChecked(True)
        qapp.processEvents()
        assert not dlg._dynamics_strong_radio.isEnabled()
        assert dlg._strong_unavailable_note.isVisible()

        # Custom Label overrides placeholder in title().
        dlg._label_edit.setText("Custom FeO study")
        assert dlg.title() == "Custom FeO study"
        assert dlg.raw_title() == "Custom FeO study"
    finally:
        dlg.close()


def test_stage3_isotropy_warning_respects_electronic_and_nuclear_covariance(qapp) -> None:
    # Tetragonal F host: nuclear dipolar covariance at (0, 0, 0.25) is strongly anisotropic,
    # while electronic field is zero (below the 1e-12 T floor).
    tetragonal_host = Structure(
        label="Tetragonal F",
        lattice_vectors=[[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 3.0]],
        species=["F"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    pos = (0.0, 0.0, 0.25)
    zero_src = _make_source("row:zero", "Zero electronic", muon_positions=(pos,))
    iso_src = _make_source("row:iso", "Isotropic cubic", muon_positions=((0.5, 0.5, 0.5),))

    dlg = PolarisationConfigureDialog(
        sources=[zero_src, iso_src],
        host=tetragonal_host,
        selected_source_ids=["row:zero"],
        field_results_by_source={
            "row:zero": [field_result(ZERO, position=pos)],
            "row:iso": [_isotropic_cubic_result((0.5, 0.5, 0.5))],
        },
        settings=PolarisationSettings(
            include_nuclear_fields=True,
            dynamics_model="strong_collision",
            collision_rate_per_us=1.0,
        ),
    )
    dlg.show()
    dlg.set_current_stage(2)
    qapp.processEvents()
    try:
        # With nuclear fields included, anisotropic Σ_ZF triggers the warning.
        assert dlg._isotropy_warning_label.isVisible()
        assert dlg._isotropy_warning_label.text() == GRAIN_ISOTROPY_WARNING

        # Unchecking nuclear dipolar fields leaves only zero electronic field -> no warning.
        dlg._include_nuclear_check.setChecked(False)
        qapp.processEvents()
        assert not dlg._isotropy_warning_label.isVisible()

        # Isotropic 6-member cubic electronic field (without nuclear fields) -> no warning.
        _set_row_checked(dlg, 0, False)
        _set_row_checked(dlg, 1, True)
        qapp.processEvents()
        assert not dlg._isotropy_warning_label.isVisible()
    finally:
        dlg.close()


def test_stage3_nuclear_sigma_handles_spinless_unsupported_and_missing_host(qapp) -> None:
    spinless_host = Structure(
        label="Spinless Ce",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Ce"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    src = _make_source("row:1", "Site 1", muon_positions=((0.5, 0.5, 0.5),))
    spinless_dlg = PolarisationConfigureDialog(sources=[src], host=spinless_host)
    try:
        assert "no nuclear spins" in spinless_dlg._nuclear_sigma_label.text().lower()
    finally:
        spinless_dlg.close()

    unsupported_host = Structure(
        label="Unsupported He",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["He"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    unsupported_dlg = PolarisationConfigureDialog(sources=[src], host=unsupported_host)
    try:
        assert "no isotope data" in unsupported_dlg._nuclear_sigma_label.text().lower()
    finally:
        unsupported_dlg.close()

    no_host_dlg = PolarisationConfigureDialog(sources=[src], host=None)
    try:
        assert "unavailable" in no_host_dlg._nuclear_sigma_label.text().lower()
    finally:
        no_host_dlg.close()


def test_intra_tab_screen_reading_order_across_stages(qapp, tmp_path) -> None:
    doc, _host, _row_a, _row_b = _two_source_project(tmp_path)
    dlg = PolarisationConfigureDialog(
        doc,
        settings=PolarisationSettings(
            geometry="transverse",
            applied_field_mT=50.0,
            polycrystalline=False,
            dynamics_model="phenomenological",
            sigma_per_us=0.1,
            lambda_z_per_us=0.2,
        ),
        edit_mode=True,
        title="Tab order check",
    )
    try:
        open_and_take_focus(dlg)
        for stage_index, content in (
            (1, dlg._stage2_content),
            (2, dlg._stage3_content),
        ):
            dlg.set_current_stage(stage_index)
            dlg._tabs.tabBar().setFocus(Qt.FocusReason.OtherFocusReason)
            qapp.processEvents()
            walk = tab_walk(dlg)
            assert walk.fault == ""
            inside = [stop for stop in walk.stops if content.isAncestorOf(stop)]
            assert inside
            assert screen_order_faults(inside, content, cycle=False) == []
    finally:
        dlg.close()


def test_empty_sources_disables_submit_buttons(qapp) -> None:
    dlg = PolarisationConfigureDialog(sources=[], edit_mode=True, title="Empty")
    try:
        assert not dlg._primary_button.isEnabled()
        assert dlg._save_as_new_button is not None
        assert not dlg._save_as_new_button.isEnabled()
        assert "no completed field calculations" in dlg._share_label.text().lower()
        assert all(
            not btn.isDefault()
            for btn in (dlg._back_button, dlg._next_button, dlg._cancel_button)
            if isinstance(btn, QPushButton)
        )
    finally:
        dlg.close()
