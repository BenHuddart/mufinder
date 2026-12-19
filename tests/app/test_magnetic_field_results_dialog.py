"""Behaviour tests for the non-modal MagneticFieldResultsDialog."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QSplitter

import mufinder.app.magnetic_field_results_dialog as results_dialog_module
from mufinder.app.magnetic_field_results_dialog import (
    MagneticFieldResultsDialog,
    render_field_results_csv,
    render_field_results_markdown,
)
from mufinder.app.theme import SPACING, THEME_DARK, THEME_LIGHT, apply_theme, current_palette
from mufinder.domain.models import (
    CalculationRun,
    Job,
    Result,
    StoppingSite,
    STOPPING_SITE_CLUSTER_ORIGIN,
    STOPPING_SITE_UEP_ORIGIN,
    Structure,
)
from mufinder.science.demagnetization import DemagnetizingSample
from mufinder.science.magnetic_fields import (
    DistributionConvergenceCheck,
    FieldTermStatistics,
    MagneticFieldDistributionResult,
    MagneticFieldGroupMember,
    MagneticFieldResult,
)
from mufinder.science.magnetic_structure import (
    AtomSelector,
    MagneticStructureModel,
    build_collinear_component,
)
from mufinder.services.magnetic_field_results import (
    OLDER_METHOD_RESULTS_NOTE,
    UEP_SITE_SOURCE,
    UNRELAXED_SITE_NOTE,
)
from mufinder.services.magnetic_field_rows import (
    add_manual_row,
    add_row_from_stopping_site,
    remove_rows,
    store_row_field_result,
    update_row,
)
from mufinder.services.magnetic_samples import create_sample
from mufinder.services.magnetic_structures import create_magnetic_structure
from mufinder.services.project_service import ProjectService
from tests.support.magnetic_field_sites import feo_host_structure


def _setup_project(tmp_path, name: str = "MFResults"):
    service = ProjectService()
    doc = service.create_project(tmp_path / f"{name}.mufinder", name)
    host = feo_host_structure()
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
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
    sample = create_sample(doc, name="Sphere", sample=DemagnetizingSample(shape="sphere"))
    return service, doc, host, mag_struct, sample


def _commensurate_group_result(
    *,
    site_label: str = "site 1",
    modulated: bool = False,
    with_distortion: bool = True,
    applied: tuple[float, float, float] = (0.0, 0.0, 0.0),
    contact_warnings: tuple[str, ...] = (),
) -> MagneticFieldResult:
    m1 = MagneticFieldGroupMember(
        site_label=site_label,
        muon_position=(0.25, 0.25, 0.25),
        dipolar=(0.0, 0.0, 0.10),
        lorentz=(0.0, 0.0, 0.05),
        contact=(0.0, 0.0, 0.02),
        demag=(0.0, 0.0, -0.01),
        applied=applied,
        distortion=(0.0, 0.0, 0.005) if with_distortion else None,
    )
    m2 = MagneticFieldGroupMember(
        site_label=f"{site_label} equiv 2",
        muon_position=(0.75, 0.75, 0.75),
        dipolar=(0.0, 0.0, -0.10),
        lorentz=(0.0, 0.0, -0.05),
        contact=(0.0, 0.0, -0.02),
        demag=(0.0, 0.0, 0.01),
        applied=applied,
        distortion=(0.0, 0.0, -0.005) if with_distortion else None,
    )
    params: dict[str, object] = {
        "radius_ang": 100.0,
        "cells": [35, 35, 35],
        "modulated": modulated,
    }
    if contact_warnings:
        params["contact_shell_warnings"] = list(contact_warnings)
    return MagneticFieldResult(
        site_label=site_label,
        muon_position=m1.muon_position,
        dipolar=m1.dipolar,
        lorentz=m1.lorentz,
        contact=m1.contact,
        demag=m1.demag,
        applied=m1.applied,
        distortion=m1.distortion,
        calculation_parameters=params,
        multiplicity=2,
        members=(m1, m2),
    )


def _distribution_result(*, modulated: bool = True) -> MagneticFieldDistributionResult:
    centres = np.linspace(0.05, 0.25, 40)
    counts = 100.0 * np.exp(-(((centres - 0.15) / 0.03) ** 2))
    fields = np.column_stack((np.zeros_like(centres), np.zeros_like(centres), centres))
    return MagneticFieldDistributionResult(
        site_label="site 1",
        muon_position=(0.25, 0.25, 0.25),
        fields_T=fields,
        histogram_centres_T=centres,
        histogram_counts=counts,
        calculation_parameters={
            "radius_ang": 100.0,
            "cells": [35, 35, 35],
            "modulated": modulated,
            "resolved_phase_sampling": "sobol",
            "phase_sample_count": 10000,
            "histogram_bins": 40,
            "contact_shell_warnings": ["Contact shell splits a tie at 2.10 Å."],
        },
        convergence=(
            DistributionConvergenceCheck(
                setting="phase_sample_count",
                label="Phase samples",
                converged=True,
                metric=0.003,
                message="KS distance 0.003 is below 0.01.",
            ),
        ),
        terms={
            "dipolar": FieldTermStatistics(mean_T=(0.0, 0.0, 0.12), rms_T=0.14),
            "lorentz": FieldTermStatistics(mean_T=(0.0, 0.0, 0.02), rms_T=0.02),
            "contact": FieldTermStatistics(mean_T=(0.0, 0.0, 0.01), rms_T=0.01),
            "demag": FieldTermStatistics(mean_T=(0.0, 0.0, 0.0), rms_T=0.0),
            "applied": FieldTermStatistics(mean_T=(0.0, 0.0, 0.0), rms_T=0.0),
        },
        dipolar_lorentz=FieldTermStatistics(mean_T=(0.0, 0.0, 0.14), rms_T=0.15),
        total_rms_T=0.16,
        multiplicity=3,
    )


def test_results_dialog_commensurate_grouped_per_image_and_breakdown(qapp, tmp_path) -> None:
    _service, doc, _host, mag_struct, sample = _setup_project(tmp_path, "Comm")
    row = add_manual_row(
        doc,
        (0.25, 0.25, 0.25),
        label="Interstitial A",
        magnetic_structure_id=mag_struct.id,
        sample_id=sample.id,
    )
    res = _commensurate_group_result(
        site_label="Interstitial A",
        modulated=False,
        with_distortion=True,
        applied=(0.0, 0.0, 0.0),
        contact_warnings=("Tie at 2.15 Å.",),
    )
    store_row_field_result(doc, row.id, kind="commensurate", results=[res])

    dialog = MagneticFieldResultsDialog(doc, row.id)
    try:
        assert not dialog.isModal()
        assert dialog.windowTitle() == "Field results — Interstitial A"

        # FactCard displays inputs + automatic lattice sum.
        facts = dict(item for group in dialog._fact_card.facts() for item in group)
        assert "Interstitial A" in facts["Site"]
        assert "(distortion-corrected)" in facts["Site"]
        assert facts["Magnetic structure"] == "Fe FM"
        assert facts["Sample"] == "Sphere"
        assert facts["Lattice sum"] == "Sphere 100 Å (35×35×35 cells)"

        # Grouped table: 1 group, count 2.
        assert dialog._comm_group_table.rowCount() == 1
        assert dialog._comm_group_table.item(0, 0).text() == "Interstitial A"
        assert dialog._comm_group_table.item(0, 1).text() == "2"

        # Per-image table shows both equivalent images.
        assert dialog._per_image_table.rowCount() == 2
        assert dialog._per_image_table.item(0, 0).text() == "Interstitial A"
        assert dialog._per_image_table.item(1, 0).text() == "Interstitial A equiv 2"

        # Breakdown for image 0 shows positive Bz; selecting image 1 flips Bz negative.
        terms = [
            dialog._comm_breakdown_table.item(r, 0).text()
            for r in range(dialog._comm_breakdown_table.rowCount())
        ]
        assert terms == [
            "Dipolar",
            "Lorentz",
            "Contact",
            "Demagnetising",
            "Distortion correction",
            "Total",
        ]
        assert not dialog._comm_breakdown_table.item(0, 3).text().startswith("-")

        dialog._per_image_table.selectRow(1)
        assert dialog._comm_breakdown_table.item(0, 3).text().startswith("-")

        # Group hint and contact-shell warning shown.
        assert "directions vary" in dialog._comm_hint_label.text()
        assert dialog._contact_warning_banner.isVisibleTo(dialog)
        assert "Tie at 2.15 Å." in dialog._contact_warning_banner.text()
    finally:
        dialog.close()


def test_results_dialog_commensurate_modulated_merges_dipolar_lorentz_and_legacy_applied(
    qapp, tmp_path
) -> None:
    _service, doc, _host, mag_struct, _sample = _setup_project(tmp_path, "Modulated")
    row = add_manual_row(
        doc, (0.25, 0.25, 0.25), label="Mod site", magnetic_structure_id=mag_struct.id
    )
    res = _commensurate_group_result(modulated=True, with_distortion=False, applied=(0.0, 0.0, 0.5))
    store_row_field_result(doc, row.id, kind="commensurate", results=[res])

    dialog = MagneticFieldResultsDialog(doc, row.id)
    try:
        terms = [
            dialog._comm_breakdown_table.item(r, 0).text()
            for r in range(dialog._comm_breakdown_table.rowCount())
        ]
        assert "Dipolar (incl. Lorentz)" in terms
        assert "Lorentz" not in terms
        assert "Applied" in terms
    finally:
        dialog.close()


def test_results_dialog_distribution_plot_breakdown_and_plot_export(
    restore_app_theme, tmp_path, monkeypatch
) -> None:
    qapp = restore_app_theme
    _service, doc, _host, mag_struct, sample = _setup_project(tmp_path, "Dist")
    row = add_manual_row(
        doc,
        (0.25, 0.25, 0.25),
        label="Helical site",
        magnetic_structure_id=mag_struct.id,
        sample_id=sample.id,
    )
    dist = _distribution_result(modulated=True)
    store_row_field_result(doc, row.id, kind="distribution", results=[dist])

    dialog = MagneticFieldResultsDialog(doc, row.id)
    try:
        facts = dict(item for group in dialog._fact_card.facts() for item in group)
        assert facts["Lattice sum"] == "Sphere 100 Å (35×35×35 cells)"
        assert facts["Phase sampling"] == "Sobol (10,000 samples)"
        assert facts["Histogram bins"] == "40"

        # Summary table columns.
        assert dialog._dist_summary_table.rowCount() == 1
        assert dialog._dist_summary_table.item(0, 1).text() == "3"
        assert "–" in dialog._dist_summary_table.item(0, 4).text()

        # Breakdown merges dipolar + Lorentz and hides zero applied.
        terms = [
            dialog._dist_breakdown_table.item(r, 0).text()
            for r in range(dialog._dist_breakdown_table.rowCount())
        ]
        assert terms == ["Dipolar (incl. Lorentz)", "Contact", "Demagnetising", "Total"]

        # Convergence checks & contact-shell tie warning shown.
        assert "Phase samples: OK." in dialog._dist_hint_label.text()
        assert dialog._contact_warning_banner.isVisibleTo(dialog)

        # Embedded PlotFrame renders p(|B|) density.
        axis = dialog._dist_figure.axes[0]
        assert len(axis.lines) >= 1
        assert axis.get_xlabel() == r"$B$ (T)"
        assert axis.get_ylabel() == r"$p(B)$ ($\mathrm{T}^{-1}$)"

        # Export plot data… writes DAT file.
        dat_target = tmp_path / "out_dist.dat"
        monkeypatch.setattr(
            results_dialog_module,
            "ask_save_path",
            lambda *_args, **_kwargs: dat_target,
        )
        saved: list[Path] = []
        monkeypatch.setattr(
            results_dialog_module,
            "report_export_saved",
            lambda _parent, path: saved.append(path),
        )
        dialog._export_plot_button.click()
        assert saved == [dat_target]
        text = dat_target.read_text(encoding="utf-8")
        assert "# MuFinder field distribution export" in text
        assert "# Columns: B_T" in text

        # Dark and light theme redraw cleanly.
        apply_theme(qapp, THEME_DARK)
        qapp.processEvents()
        assert dialog._dist_figure.axes[0].lines
        apply_theme(qapp, THEME_LIGHT)
        qapp.processEvents()
        assert current_palette().bg_surface
    finally:
        dialog.close()


def test_results_dialog_banners_live_refresh_and_signals(qapp, tmp_path) -> None:
    _service, doc, host, mag_struct, _sample = _setup_project(tmp_path, "Refresh")
    uep_site = StoppingSite(
        id=uuid4(),
        name="UEP 1",
        charge_state="",
        host_structure_id=host.id,
        fractional_position=[0.25, 0.25, 0.25],
        origin_kind=STOPPING_SITE_UEP_ORIGIN,
        source_key=f"uep:{uuid4()}",
    )
    doc.stopping_sites[uep_site.id] = uep_site
    row = add_row_from_stopping_site(
        doc, uep_site.id, label="UEP row", magnetic_structure_id=mag_struct.id
    )
    store_row_field_result(
        doc,
        row.id,
        kind="commensurate",
        results=[_commensurate_group_result()],
        site_source=UEP_SITE_SOURCE,
        calculation_version=0,
    )

    tensor_ids: list[UUID] = []
    nuclear_ids: list[UUID] = []
    dialog = MagneticFieldResultsDialog(
        doc,
        row.id,
        on_dipolar_tensor=tensor_ids.append,
        on_nuclear_widths=nuclear_ids.append,
    )
    try:
        # Unrelaxed & older-method banners visible; edited banner hidden.
        assert dialog._unrelaxed_banner.isVisibleTo(dialog)
        assert dialog._unrelaxed_banner.text() == UNRELAXED_SITE_NOTE
        assert dialog._older_method_banner.isVisibleTo(dialog)
        assert dialog._older_method_banner.text() == OLDER_METHOD_RESULTS_NOTE
        assert not dialog._status_banner.isVisibleTo(dialog)

        # Secondary launchers emit row.id.
        dialog._dipolar_tensor_button.click()
        dialog._nuclear_widths_button.click()
        assert tensor_ids == [row.id]
        assert nuclear_ids == [row.id]

        # Editing the row and refreshing shows edited banner & updated title.
        update_row(doc, row.id, label="UEP renamed", contact_coupling=0.4)
        dialog.refresh(doc)
        assert dialog.windowTitle() == "Field results — UEP renamed"
        assert dialog._status_banner.isVisibleTo(dialog)
        assert "Inputs changed" in dialog._status_banner.text()

        # Recalculating with current version clears older-method & edited banners.
        store_row_field_result(
            doc,
            row.id,
            kind="distribution",
            results=[_distribution_result()],
            site_source=UEP_SITE_SOURCE,
        )
        dialog.refresh(doc)
        assert not dialog._older_method_banner.isVisibleTo(dialog)
        assert not dialog._status_banner.isVisibleTo(dialog)
        assert dialog._stack.currentWidget() is dialog._distribution_page

        # Removing the row and refreshing degrades gracefully without crashing.
        remove_rows(doc, [row.id])
        dialog.refresh(doc)
        assert dialog._stack.currentWidget() is dialog._empty_page
        assert not dialog._export_table_button.isEnabled()
        assert not dialog._dipolar_tensor_button.isEnabled()
    finally:
        dialog.close()


def test_results_dialog_exports_csv_and_markdown_tables(qapp, tmp_path, monkeypatch) -> None:
    _service, doc, _host, mag_struct, _sample = _setup_project(tmp_path, "Exports")
    row = add_manual_row(
        doc, (0.25, 0.25, 0.25), label="Export site", magnetic_structure_id=mag_struct.id
    )
    res = _commensurate_group_result()
    store_row_field_result(doc, row.id, kind="commensurate", results=[res])

    dialog = MagneticFieldResultsDialog(doc, row.id)
    try:
        saved: list[Path] = []
        monkeypatch.setattr(
            results_dialog_module,
            "report_export_saved",
            lambda _parent, path: saved.append(path),
        )

        csv_path = tmp_path / "results.csv"
        monkeypatch.setattr(
            results_dialog_module,
            "ask_save_path",
            lambda *_args, **_kwargs: csv_path,
        )
        dialog._export_table_button.click()
        assert saved == [csv_path]
        csv_text = csv_path.read_text(encoding="utf-8")
        assert "Group / Site,Count,Site,fx,fy,fz,Bx (T),By (T),Bz (T),|B| (T)" in csv_text
        assert "site 1 equiv 2" in csv_text

        md_path = tmp_path / "results.md"
        monkeypatch.setattr(
            results_dialog_module,
            "ask_save_path",
            lambda *_args, **_kwargs: md_path,
        )
        dialog._export_table_button.click()
        assert saved == [csv_path, md_path]
        md_text = md_path.read_text(encoding="utf-8")
        assert "# Field results — Export site" in md_text
        assert "## Grouped fields" in md_text
        assert "## Per-image vectors" in md_text
        assert "## Field breakdown" in md_text
    finally:
        dialog.close()

    # Pure renderers also cover distribution payloads.
    dist_payload = _distribution_result().to_json()
    dist_csv = render_field_results_csv("distribution", [dist_payload])
    assert "Group / Site,Count,Mean |B| (T),RMS |B| (T),Min |B| (T),Max |B| (T)" in dist_csv
    dist_md = render_field_results_markdown("Dist", "distribution", [dist_payload])
    assert "## Field distributions" in dist_md
    assert "## Field breakdown" in dist_md


def test_results_dialog_handles_ungrouped_single_site_non_finite_and_popout(qapp, tmp_path) -> None:
    _service, doc, _host, mag_struct, _sample = _setup_project(tmp_path, "EdgeCases")
    row = add_manual_row(
        doc, (0.25, 0.25, 0.25), label="Single site", magnetic_structure_id=mag_struct.id
    )
    ungrouped = MagneticFieldResult(
        site_label="site 1",
        muon_position=(0.25, 0.25, 0.25),
        dipolar=(0.0, 0.0, 0.10),
        lorentz=(0.0, 0.0, 0.02),
        contact=(0.0, 0.0, 0.0),
        demag=(0.0, 0.0, 0.0),
    )
    store_row_field_result(doc, row.id, kind="commensurate", results=[ungrouped])

    dialog = MagneticFieldResultsDialog(doc, row.id)
    try:
        assert dialog._comm_group_table.rowCount() == 1
        assert dialog._per_image_table.rowCount() == 1
        assert dialog._comm_breakdown_table.rowCount() >= 4

        # Non-finite saved field refuses display cleanly.
        bad = {
            "site_label": "site 1",
            "muon_position": [0.25, 0.25, 0.25],
            "total_T": [0.0, 0.0, float("nan")],
            "magnitude_T": float("nan"),
        }
        store_row_field_result(doc, row.id, kind="commensurate", results=[bad])
        dialog.refresh(doc)
        assert dialog._stack.currentWidget() is dialog._empty_page
        assert "not a finite number" in dialog._empty_label.text()
        assert not dialog._export_table_button.isEnabled()

        # Distribution PlotFrame supports pop_out / show_here cleanly.
        store_row_field_result(doc, row.id, kind="distribution", results=[_distribution_result()])
        dialog.refresh(doc)
        dialog.show()
        qapp.processEvents()
        dialog._dist_plot_frame.pop_out()
        assert dialog._dist_plot_frame.is_popped_out()
        dialog._dist_plot_frame.show_here()
        assert not dialog._dist_plot_frame.is_popped_out()
    finally:
        dialog.close()


def test_results_dialog_closes_popout_when_leaving_distribution_view(qapp, tmp_path) -> None:
    _service, doc, _host, mag_struct, _sample = _setup_project(tmp_path, "PopoutClose")
    row = add_manual_row(
        doc, (0.25, 0.25, 0.25), label="Popout row", magnetic_structure_id=mag_struct.id
    )
    store_row_field_result(doc, row.id, kind="distribution", results=[_distribution_result()])

    dialog = MagneticFieldResultsDialog(doc, row.id)
    try:
        dialog.show()
        qapp.processEvents()

        # 1. Switching from distribution to commensurate closes any popped-out plot window.
        dialog._dist_plot_frame.pop_out()
        assert dialog._dist_plot_frame.is_popped_out()
        store_row_field_result(
            doc, row.id, kind="commensurate", results=[_commensurate_group_result()]
        )
        dialog.refresh(doc)
        assert not dialog._dist_plot_frame.is_popped_out()
        assert dialog._stack.currentWidget() is dialog._commensurate_page

        # 2. Removing the row while distribution plot is popped out closes it.
        store_row_field_result(doc, row.id, kind="distribution", results=[_distribution_result()])
        dialog.refresh(doc)
        dialog._dist_plot_frame.pop_out()
        assert dialog._dist_plot_frame.is_popped_out()
        remove_rows(doc, [row.id])
        dialog.refresh(doc)
        assert not dialog._dist_plot_frame.is_popped_out()
        assert dialog._stack.currentWidget() is dialog._empty_page
    finally:
        dialog.close()


def test_results_dialog_warns_when_saved_results_belong_to_incomplete_or_stale_row(
    qapp, tmp_path
) -> None:
    _service, doc, _host, mag_struct, _sample = _setup_project(tmp_path, "IncompleteStale")
    row = add_manual_row(
        doc, (0.25, 0.25, 0.25), label="Saved site", magnetic_structure_id=mag_struct.id
    )
    store_row_field_result(doc, row.id, kind="commensurate", results=[_commensurate_group_result()])

    dialog = MagneticFieldResultsDialog(doc, row.id)
    try:
        assert not dialog._status_banner.isVisibleTo(dialog)

        # Clearing magnetic_structure_id makes the row INCOMPLETE while saved results stay visible.
        update_row(doc, row.id, magnetic_structure_id=None)
        dialog.refresh(doc)
        assert dialog._stack.currentWidget() is dialog._commensurate_page
        assert dialog._status_banner.isVisibleTo(dialog)
        assert "incomplete" in dialog._status_banner.text().lower()
        assert "out of date" in dialog._status_banner.text().lower()

        # Restoring then deleting the referenced magnetic structure makes the row STALE.
        update_row(doc, row.id, magnetic_structure_id=mag_struct.id)
        del doc.magnetic_structures[mag_struct.id]
        dialog.refresh(doc)
        assert dialog._status_banner.isVisibleTo(dialog)
        assert "out of date" in dialog._status_banner.text().lower()
    finally:
        dialog.close()


def test_results_dialog_distribution_export_uses_recorded_source_job_provenance(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host, mag_struct, _sample = _setup_project(tmp_path, "Provenance")
    job_a = Job(id=uuid4(), label="relax_site_A")
    job_b = Job(id=uuid4(), label="relax_site_B")
    doc.jobs[job_a.id] = job_a
    doc.jobs[job_b.id] = job_b
    site_a = StoppingSite(
        id=uuid4(),
        name="Site A",
        host_structure_id=host.id,
        fractional_position=(0.25, 0.25, 0.25),
        representative_job_id=job_a.id,
    )
    site_b = StoppingSite(
        id=uuid4(),
        name="Site B",
        host_structure_id=host.id,
        fractional_position=(0.5, 0.5, 0.5),
        representative_job_id=job_b.id,
    )
    doc.stopping_sites[site_a.id] = site_a
    doc.stopping_sites[site_b.id] = site_b

    row = add_row_from_stopping_site(
        doc, site_a.id, label="Row A", magnetic_structure_id=mag_struct.id
    )
    store_row_field_result(
        doc,
        row.id,
        kind="distribution",
        results=[_distribution_result()],
        source_job_id=job_a.id,
    )

    # Switch the row to site B without recalculating -> provenance must still credit job A!
    update_row(doc, row.id, stopping_site_id=site_b.id)

    dialog = MagneticFieldResultsDialog(doc, row.id)
    try:
        out_path = tmp_path / "dist_prov.dat"
        monkeypatch.setattr(
            results_dialog_module, "ask_save_path", lambda *_args, **_kwargs: out_path
        )
        monkeypatch.setattr(results_dialog_module, "report_export_saved", lambda *_args: None)
        dialog._export_plot_button.click()
        text = out_path.read_text(encoding="utf-8")
        assert "relax_site_A" in text
        assert "relax_site_B" not in text
    finally:
        dialog.close()


def test_results_dialog_facts_stay_tied_to_saved_calculation_payload(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, host, mag_struct, _sample = _setup_project(tmp_path, "SavedFacts")
    relaxed_struct = Structure(
        id=uuid4(),
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Fe", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
    )
    doc.structures[relaxed_struct.id] = relaxed_struct
    relax_job = Job(id=uuid4(), label="relax_site_A")
    doc.jobs[relax_job.id] = relax_job
    relax_run = CalculationRun(id=uuid4(), job_id=relax_job.id, run_index=1)
    relax_res = Result(
        id=uuid4(),
        calculation_run_id=relax_run.id,
        result_type="geometry_optimization",
        derived_structure_ids=[relaxed_struct.id],
    )
    relax_run.result_id = relax_res.id
    doc.runs[relax_run.id] = relax_run
    doc.results[relax_res.id] = relax_res
    site = StoppingSite(
        id=uuid4(),
        name="Site A",
        host_structure_id=host.id,
        fractional_position=[0.25, 0.25, 0.25],
        origin_kind=STOPPING_SITE_CLUSTER_ORIGIN,
        representative_job_id=relax_job.id,
    )
    doc.stopping_sites[site.id] = site
    row = add_row_from_stopping_site(
        doc,
        site.id,
        label="Site A",
        magnetic_structure_id=mag_struct.id,
        include_distortion=False,
    )
    saved_res = _commensurate_group_result(site_label="Site A", with_distortion=False)
    store_row_field_result(doc, row.id, kind="commensurate", results=[saved_res])

    # Toggle live row distortion flag ON after calculation -> saved result was NOT distortion-corrected.
    update_row(doc, row.id, include_distortion=True)

    dialog = MagneticFieldResultsDialog(doc, row.id)
    try:
        facts = dict(item for group in dialog._fact_card.facts() for item in group)
        assert "(distortion-corrected)" not in facts["Site"]
        assert "(0.2500, 0.2500, 0.2500)" in facts["Site"]

        md_path = tmp_path / "saved_facts.md"
        monkeypatch.setattr(
            results_dialog_module, "ask_save_path", lambda *_args, **_kwargs: md_path
        )
        monkeypatch.setattr(results_dialog_module, "report_export_saved", lambda *_args: None)
        dialog._export_table_button.click()
        md_text = md_path.read_text(encoding="utf-8")
        assert "(distortion-corrected)" not in md_text
        assert "Inputs changed since the last calculation" in md_text
    finally:
        dialog.close()


def test_results_dialog_preserves_distribution_zoom_on_theme_change(
    restore_app_theme, tmp_path
) -> None:
    _service, doc, _host, mag_struct, _sample = _setup_project(tmp_path, "ZoomTheme")
    row = add_manual_row(
        doc, (0.25, 0.25, 0.25), label="Zoom site", magnetic_structure_id=mag_struct.id
    )
    store_row_field_result(doc, row.id, kind="distribution", results=[_distribution_result()])

    dialog = MagneticFieldResultsDialog(doc, row.id)
    try:
        dialog.show()
        restore_app_theme.processEvents()
        dialog._dist_plot_frame.pop_out()
        popped = dialog._dist_plot_frame.popped_out_window
        assert popped is not None
        toolbar = popped.toolbar
        axis = dialog._dist_figure.axes[0]
        initial_xlim = axis.get_xlim()
        toolbar.push_current()
        axis.set_xlim(0.08, 0.19)
        axis.set_ylim(0.5, 4.5)
        toolbar.push_current()

        apply_theme(restore_app_theme, THEME_DARK)
        restore_app_theme.processEvents()

        # Same Axes instance, preserved zoom limits, and working toolbar Back history.
        assert dialog._dist_figure.axes[0] is axis
        assert axis.get_xlim() == pytest.approx((0.08, 0.19))
        assert axis.get_ylim() == pytest.approx((0.5, 4.5))
        toolbar.back()
        assert axis.get_xlim() == pytest.approx(initial_xlim)
    finally:
        dialog._dist_plot_frame.show_here()
        dialog.close()


def test_results_dialog_labels_current_assignments_and_exports_status_warning(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, _host, mag_struct, sample = _setup_project(tmp_path, "OutOfDateFacts")
    other_struct = create_magnetic_structure(
        doc,
        name="Other AFM",
        model=MagneticStructureModel(
            components=(
                build_collinear_component(
                    label="Fe AFM",
                    selector=AtomSelector.species("Fe"),
                    q_coeff=(0.5, 0.0, 0.0),
                    moment=(0.0, 0.0, 1.5),
                ),
            )
        ),
    )
    row = add_manual_row(
        doc,
        (0.25, 0.25, 0.25),
        label="Reassigned site",
        magnetic_structure_id=mag_struct.id,
        sample_id=sample.id,
    )
    store_row_field_result(doc, row.id, kind="distribution", results=[_distribution_result()])

    # Reassign magnetic structure and clear sample without recalculating -> EDITED status.
    update_row(doc, row.id, magnetic_structure_id=other_struct.id, sample_id=None)

    dialog = MagneticFieldResultsDialog(doc, row.id)
    try:
        facts = dict(item for group in dialog._fact_card.facts() for item in group)
        assert "Current magnetic structure" in facts
        assert facts["Current magnetic structure"] == "Other AFM"
        assert "Current sample" in facts
        assert facts["Current sample"] == "None"
        assert "Magnetic structure" not in facts
        assert "Sample" not in facts

        md_path = tmp_path / "reassigned.md"
        monkeypatch.setattr(
            results_dialog_module, "ask_save_path", lambda *_args, **_kwargs: md_path
        )
        monkeypatch.setattr(results_dialog_module, "report_export_saved", lambda *_args: None)
        dialog._export_table_button.click()
        md_text = md_path.read_text(encoding="utf-8")
        assert "**Current magnetic structure:** Other AFM" in md_text
        assert "**Current sample:** None" in md_text

        dat_path = tmp_path / "reassigned.dat"
        monkeypatch.setattr(
            results_dialog_module, "ask_save_path", lambda *_args, **_kwargs: dat_path
        )
        dialog._export_plot_button.click()
        dat_text = dat_path.read_text(encoding="utf-8")
        assert "# Warning: Inputs changed since the last calculation." in dat_text
    finally:
        dialog.close()


def test_results_dialog_distribution_panes_stay_unclipped_at_minimum_size(qapp, tmp_path) -> None:
    """At minimumSize(), both left tables and right p(|B|) plot pane retain enough width."""

    _service, doc, _host, mag_struct, sample = _setup_project(tmp_path, "MinSizeDist")
    row = add_manual_row(
        doc,
        (0.25, 0.25, 0.25),
        label="Incommensurate site",
        magnetic_structure_id=mag_struct.id,
        sample_id=sample.id,
    )
    store_row_field_result(doc, row.id, kind="distribution", results=[_distribution_result()])

    dialog = MagneticFieldResultsDialog(doc, row.id)
    try:
        dialog.resize(dialog.minimumSize())
        dialog.show()
        qapp.processEvents()
        dialog._dist_canvas.draw()
        qapp.processEvents()

        assert dialog._dist_left_panel.width() >= 400
        assert dialog._dist_right_panel.width() >= 380
        axis = dialog._dist_figure.axes[0]
        assert len(axis.lines) >= 1
        renderer = dialog._dist_canvas.get_renderer()
        fig_bbox = dialog._dist_figure.bbox
        ylabel_bbox = axis.yaxis.label.get_window_extent(renderer=renderer)
        assert ylabel_bbox.x0 >= fig_bbox.x0 - 1.0
    finally:
        dialog.close()


def test_results_dialog_commensurate_group_note_clears_vertical_splitter_handle(
    designed_text_scale, tmp_path
) -> None:
    """The multi-site group note leaves a clear gap above the vertical splitter grip."""

    qapp = designed_text_scale
    _service, doc, _host, mag_struct, sample = _setup_project(tmp_path, "SplitterGap")
    row = add_manual_row(
        doc,
        (0.25, 0.25, 0.25),
        label="Equivalent pair",
        magnetic_structure_id=mag_struct.id,
        sample_id=sample.id,
    )
    store_row_field_result(doc, row.id, kind="commensurate", results=[_commensurate_group_result()])

    dialog = MagneticFieldResultsDialog(doc, row.id)
    try:
        dialog.show()
        qapp.processEvents()
        hint = dialog._comm_hint_label
        assert hint.isVisible()
        assert "equivalent" in hint.text()
        vertical_splitters = [
            splitter
            for splitter in dialog._commensurate_page.findChildren(QSplitter)
            if splitter.orientation() == Qt.Orientation.Vertical
        ]
        assert len(vertical_splitters) == 1
        handle = vertical_splitters[0].handle(1)
        hint_bottom = hint.mapTo(dialog, QPoint(0, hint.height())).y()
        handle_top = handle.mapTo(dialog, QPoint(0, 0)).y()
        assert handle_top - hint_bottom >= SPACING.sm
    finally:
        dialog.close()
