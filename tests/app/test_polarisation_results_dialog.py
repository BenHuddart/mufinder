"""Behaviour tests for the non-modal PolarisationResultsDialog."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from matplotlib.colors import to_hex
import pytest
from PySide6.QtWidgets import QDialogButtonBox

import mufinder.app.polarisation_results_dialog as results_dialog_module
from mufinder.app.polarisation_results_dialog import (
    PolarisationResultsDialog,
    _format_numerics_summary,
    _format_sources_summary,
)
from mufinder.app.theme import (
    THEME_DARK,
    THEME_LIGHT,
    apply_theme,
    current_palette,
    plot_series_colours,
)
from mufinder.app.workflow_table_utils import NO_VALUE_TEXT
from mufinder.domain.constants import MUON_GAMMA_OVER_2PI_MHZ_T
from mufinder.domain.models import Job, StoppingSite, STOPPING_SITE_CLUSTER_ORIGIN
from mufinder.science.magnetic_structure import (
    AtomSelector,
    MagneticStructureModel,
    build_collinear_component,
)
from mufinder.science.polarisation_simulation import (
    GRAIN_ISOTROPY_WARNING,
    PolarisationSettings,
)
from mufinder.services.magnetic_field_results import (
    CALCULATION_METHOD_VERSION,
    CALCULATION_VERSION_KEY,
    MAGNETIC_FIELD_PAGE_OWNER,
    SPHERE_METHOD_VERSION,
    SPHERE_METHOD_VERSION_KEY,
    UEP_SITE_SOURCE,
    UNRELAXED_RESULTS_NOTE,
    remove_magnetic_field_results,
    store_magnetic_field_results,
)
from mufinder.services.magnetic_field_rows import (
    add_manual_row,
    add_row_from_stopping_site,
    remove_rows,
    store_row_field_result,
)
from mufinder.services.magnetic_structures import create_magnetic_structure
from mufinder.services.polarisation_simulations import (
    SimulationSource,
    field_sources,
    recommended_initial_time_limit_us,
    remove_polarisation_simulation,
    rename_polarisation_simulation,
    run_polarisation_simulation,
    store_polarisation_simulation,
)
from mufinder.services.project_service import ProjectService
from tests.support.field_results import field_result
from tests.support.magnetic_field_sites import feo_host_structure


def _setup_project(tmp_path: Path, name: str = "PolResults"):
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
    return service, doc, host, mag_struct


def _source_by_title(doc, title: str) -> SimulationSource:
    match = next(source for source in field_sources(doc) if source.title == title)
    return SimulationSource(match.owner, match.record_id, match.title)


def test_results_dialog_facts_multi_source_weights_and_powder_numerics(qapp, tmp_path) -> None:
    _service, doc, _host, mag_struct = _setup_project(tmp_path, "Facts")
    row_a = add_manual_row(
        doc, (0.25, 0.25, 0.25), label="Site A", magnetic_structure_id=mag_struct.id
    )
    row_b = add_manual_row(
        doc, (0.25, 0.5, 0.25), label="Site B", magnetic_structure_id=mag_struct.id
    )
    store_row_field_result(
        doc, row_a.id, kind="commensurate", results=[field_result((0.0, 0.0, 0.08), label="a1")]
    )
    store_row_field_result(
        doc, row_b.id, kind="commensurate", results=[field_result((0.0, 0.0, 0.14), label="b1")]
    )
    src_a = _source_by_title(doc, "Site A")
    src_b = _source_by_title(doc, "Site B")
    settings = PolarisationSettings(
        geometry="longitudinal",
        applied_field_mT=50.0,
        polycrystalline=True,
        include_nuclear_fields=False,
        dynamics_model="none",
        end_time_us=4.0,
    )
    record = run_polarisation_simulation(
        doc,
        title="LF two-site mix",
        settings=settings,
        sources=[
            SimulationSource(src_a.owner, src_a.record_id, src_a.title, weight=1.0),
            SimulationSource(src_b.owner, src_b.record_id, src_b.title, weight=3.0),
        ],
    )
    store_polarisation_simulation(doc, record)

    dialog = PolarisationResultsDialog(doc, record.simulation_id)
    try:
        assert not dialog.isModal()
        assert dialog.simulation_id == record.simulation_id
        assert dialog.windowTitle() == "Polarisation simulation — LF two-site mix"
        assert (dialog.minimumWidth(), dialog.minimumHeight()) == (860, 540)

        facts = dict(item for group in dialog._fact_card.facts() for item in group)
        assert facts["Sources"] == "Site A (25%), Site B (75%)"
        assert facts["Experiment"] == "LF 50 mT · polycrystal"
        assert facts["Relaxation"] == "Static"
        numerics = facts["Window and numerics"]
        assert numerics.startswith("4 μs · ")
        assert f"{record.simulation.time_points:,} points" in numerics
        assert record.simulation.sphere_points is not None
        assert f"{record.simulation.sphere_points:,} sphere points" in numerics
        assert "4× padding" in numerics

        # Clean simulation shows no warning banners and enables every action.
        assert not dialog._stale_banner.isVisibleTo(dialog)
        assert not dialog._older_method_banner.isVisibleTo(dialog)
        assert not dialog._estimate_banner.isVisibleTo(dialog)
        assert not dialog._warning_banner.isVisibleTo(dialog)
        assert dialog._configure_button.isEnabled()
        assert dialog._recalculate_button.isEnabled()
        assert dialog._export_button.isEnabled()

        # Secondary B (mT) axis transform matches MUON_GAMMA_OVER_2PI_MHZ_T.
        assert dialog._field_axis is not None
        assert dialog._field_axis.get_xlabel() == r"$B$ (mT)"
        f_lo, f_hi = dialog._spectrum_axis.get_xlim()
        expected_b_hi = f_hi / MUON_GAMMA_OVER_2PI_MHZ_T * 1e3
        assert dialog._field_axis._functions[0](f_hi) == pytest.approx(expected_b_hi)
        assert dialog._field_axis._functions[1](expected_b_hi) == pytest.approx(f_hi)
    finally:
        dialog.close()


def test_smart_initial_zoom_and_full_window_toggle_without_rebuilding_figure(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, _host, mag_struct = _setup_project(tmp_path, "SmartZoom")
    row = add_manual_row(
        doc, (0.25, 0.25, 0.25), label="High-field site", magnetic_structure_id=mag_struct.id
    )
    # 0.12 T -> ~16.26 MHz -> ~20 periods is ~1.23 us << 0.8 * 10 us.
    store_row_field_result(
        doc, row.id, kind="commensurate", results=[field_result((0.0, 0.0, 0.12), label="site 1")]
    )
    src = _source_by_title(doc, "High-field site")
    record = run_polarisation_simulation(
        doc,
        title="Fast ZF",
        settings=PolarisationSettings(
            geometry="zero_field",
            polycrystalline=True,
            include_nuclear_fields=False,
            end_time_us=10.0,
        ),
        sources=[src],
    )
    store_polarisation_simulation(doc, record)
    expected_limit = recommended_initial_time_limit_us(record.simulation)
    assert expected_limit is not None
    assert 0.0 < expected_limit < 8.0

    dialog = PolarisationResultsDialog(doc, record.simulation_id)
    try:
        dialog.show()
        qapp.processEvents()

        # Opens zoomed to ~20 periods with Full window visible, enabled, and unchecked.
        assert dialog._full_window_button.accessibleName() == "Full window"
        assert dialog._full_window_button.isVisibleTo(dialog)
        assert dialog._full_window_button.isEnabled()
        assert not dialog._full_window_button.isChecked()
        ax_time = dialog._time_axis
        ax_spec = dialog._spectrum_axis
        assert ax_time is not None and ax_spec is not None
        assert ax_time.get_xlim() == pytest.approx((0.0, expected_limit))
        spec_xlim_before = ax_spec.get_xlim()
        assert "~20 periods" in dialog._window_hint_label.text()

        # Toggling Full window must NOT call figure.clear() or rebuild axes.
        clear_calls: list[object] = []
        orig_clear = dialog._figure.clear

        def _spy_clear(*args, **kwargs):
            clear_calls.append(args)
            return orig_clear(*args, **kwargs)

        monkeypatch.setattr(dialog._figure, "clear", _spy_clear)

        dialog._full_window_button.click()
        assert dialog._full_window_button.isChecked()
        assert dialog._time_axis is ax_time
        assert dialog._spectrum_axis is ax_spec
        assert ax_time.get_xlim() == pytest.approx((0.0, 10.0))
        assert ax_spec.get_xlim() == pytest.approx(spec_xlim_before)
        assert "full 10 μs" in dialog._window_hint_label.text()
        assert clear_calls == []

        # Unchecking returns smoothly to [0.0, expected_limit].
        dialog._full_window_button.click()
        assert not dialog._full_window_button.isChecked()
        assert dialog._time_axis is ax_time
        assert ax_time.get_xlim() == pytest.approx((0.0, expected_limit))
        assert clear_calls == []
    finally:
        dialog.close()


def test_non_oscillatory_kubo_toyabe_opens_on_full_window_and_hides_toggle(qapp, tmp_path) -> None:
    _service, doc, _host, mag_struct = _setup_project(tmp_path, "KuboToyabe")
    row = add_manual_row(
        doc, (0.25, 0.25, 0.25), label="Paramagnetic site", magnetic_structure_id=mag_struct.id
    )
    store_row_field_result(
        doc, row.id, kind="commensurate", results=[field_result((0.0, 0.0, 0.0), label="site 1")]
    )
    src = _source_by_title(doc, "Paramagnetic site")
    record = run_polarisation_simulation(
        doc,
        title="Static KT",
        settings=PolarisationSettings(
            geometry="zero_field",
            polycrystalline=True,
            include_nuclear_fields=True,
            end_time_us=10.0,
        ),
        sources=[src],
    )
    store_polarisation_simulation(doc, record)
    assert recommended_initial_time_limit_us(record.simulation) is None

    dialog = PolarisationResultsDialog(doc, record.simulation_id)
    try:
        dialog.show()
        qapp.processEvents()
        assert dialog._time_axis is not None
        assert dialog._time_axis.get_xlim() == pytest.approx((0.0, 10.0))
        assert not dialog._full_window_button.isVisibleTo(dialog)
        assert not dialog._full_window_button.isEnabled()
        assert "full 10 μs" in dialog._window_hint_label.text()
        # No sphere_points fact for ZF polycrystal.
        facts = dict(item for group in dialog._fact_card.facts() for item in group)
        assert "sphere" not in facts["Window and numerics"]
    finally:
        dialog.close()


def test_banners_for_stale_removed_older_unrelaxed_and_isotropy_warning(qapp, tmp_path) -> None:
    _service, doc, _host, mag_struct = _setup_project(tmp_path, "Banners")
    row = add_manual_row(
        doc, (0.25, 0.25, 0.25), label="UEP uniaxial", magnetic_structure_id=mag_struct.id
    )
    # Single z-aligned internal field triggers GRAIN_ISOTROPY_WARNING under strong collision.
    store_row_field_result(
        doc,
        row.id,
        kind="commensurate",
        results=[field_result((0.0, 0.0, 0.05), label="uep 1")],
        site_source=UEP_SITE_SOURCE,
        calculation_version=0,
    )
    src = _source_by_title(doc, "UEP uniaxial")
    record = run_polarisation_simulation(
        doc,
        title="Dynamic UEP",
        settings=PolarisationSettings(
            geometry="zero_field",
            polycrystalline=True,
            include_nuclear_fields=False,
            dynamics_model="strong_collision",
            collision_rate_per_us=0.5,
            end_time_us=4.0,
        ),
        sources=[src],
    )
    store_polarisation_simulation(doc, record)
    assert GRAIN_ISOTROPY_WARNING in record.simulation.warnings

    dialog = PolarisationResultsDialog(doc, record.simulation_id)
    try:
        # Older-method, unrelaxed estimate, and grain-isotropy banners are all shown; stale is not.
        assert not dialog._stale_banner.isVisibleTo(dialog)
        assert dialog._older_method_banner.isVisibleTo(dialog)
        assert "older method" in dialog._older_method_banner.text()
        assert dialog._estimate_banner.isVisibleTo(dialog)
        assert dialog._estimate_banner.text() == UNRELAXED_RESULTS_NOTE
        assert dialog._warning_banner.isVisibleTo(dialog)
        assert GRAIN_ISOTROPY_WARNING in dialog._warning_banner.text()
        assert dialog._recalculate_button.isEnabled()

        # Replacing the source's field record makes the simulation stale, Recalculate stays enabled.
        store_row_field_result(
            doc,
            row.id,
            kind="commensurate",
            results=[field_result((0.0, 0.0, 0.09), label="uep 1")],
            site_source=UEP_SITE_SOURCE,
        )
        dialog.refresh(doc)
        assert dialog._stale_banner.isVisibleTo(dialog)
        assert "recalculated" in dialog._stale_banner.text()
        assert dialog._recalculate_button.isEnabled()

        # Removing the source row removes its fields -> Recalculate disabled with clear tooltip.
        remove_rows(doc, [row.id])
        dialog.refresh(doc)
        assert dialog._stale_banner.isVisibleTo(dialog)
        assert "removed" in dialog._stale_banner.text()
        assert not dialog._recalculate_button.isEnabled()
        assert "UEP uniaxial" in dialog._recalculate_button.toolTip()
        assert "removed" in dialog._recalculate_button.toolTip()
    finally:
        dialog.close()


def test_live_refresh_rename_preserves_zoom_and_delete_closes_popout(qapp, tmp_path) -> None:
    _service, doc, _host, mag_struct = _setup_project(tmp_path, "LiveRefresh")
    row = add_manual_row(
        doc, (0.25, 0.25, 0.25), label="Site 1", magnetic_structure_id=mag_struct.id
    )
    store_row_field_result(
        doc, row.id, kind="commensurate", results=[field_result((0.0, 0.0, 0.12), label="site 1")]
    )
    src = _source_by_title(doc, "Site 1")
    record = run_polarisation_simulation(
        doc,
        title="Original label",
        settings=PolarisationSettings(
            geometry="zero_field",
            polycrystalline=True,
            include_nuclear_fields=False,
            end_time_us=10.0,
        ),
        sources=[src],
    )
    store_polarisation_simulation(doc, record)

    dialog = PolarisationResultsDialog(doc, record.simulation_id)
    try:
        dialog.show()
        qapp.processEvents()

        # User toggles Full window and pops out the plot.
        dialog._full_window_button.click()
        assert dialog._full_window_button.isChecked()
        ax_before = dialog._time_axis
        assert ax_before is not None
        ax_before.set_xlim(1.0, 4.0)
        dialog._plot_frame.pop_out()
        assert dialog._plot_frame.is_popped_out()

        # Renaming updates both dialog and popped-out window titles without resetting zoom or plot.
        rename_polarisation_simulation(doc, record.simulation_id, "Renamed label")
        dialog.refresh(doc)
        assert dialog.windowTitle() == "Polarisation simulation — Renamed label"
        popped = dialog._plot_frame.popped_out_window
        assert popped is not None
        assert "Renamed label" in popped.windowTitle()
        assert dialog._time_axis is ax_before
        assert ax_before.get_xlim() == pytest.approx((1.0, 4.0))
        assert dialog._full_window_button.isChecked()

        # Recalculating with different settings updates traces and resets smart initial zoom.
        updated = run_polarisation_simulation(
            doc,
            title="Renamed label",
            settings=PolarisationSettings(
                geometry="zero_field",
                polycrystalline=True,
                include_nuclear_fields=False,
                end_time_us=5.0,
            ),
            sources=[src],
            simulation_id=record.simulation_id,
        )
        store_polarisation_simulation(doc, updated)
        dialog.refresh(doc)
        assert dialog._time_axis is not None
        assert not dialog._full_window_button.isChecked()
        assert dialog._time_axis.get_xlim()[1] < 5.0

        # Deleting the simulation closes the popped-out plot cleanly and shows unavailable state.
        assert dialog._plot_frame.is_popped_out()
        remove_polarisation_simulation(doc, record.simulation_id)
        dialog.refresh(doc)
        assert not dialog._plot_frame.is_popped_out()
        assert dialog._stack.currentWidget() is dialog._empty_page
        assert "no longer in the project" in dialog._empty_label.text()
        assert dialog.windowTitle() == "Polarisation simulation"
        assert not dialog._configure_button.isEnabled()
        assert not dialog._recalculate_button.isEnabled()
        assert not dialog._export_button.isEnabled()
    finally:
        dialog.close()


def test_in_place_theme_restyle_preserves_zoom_and_toolbar_history(
    restore_app_theme, tmp_path, monkeypatch
) -> None:
    qapp = restore_app_theme
    _service, doc, _host, mag_struct = _setup_project(tmp_path, "ThemeZoom")
    row = add_manual_row(
        doc, (0.25, 0.25, 0.25), label="Multi site", magnetic_structure_id=mag_struct.id
    )
    store_row_field_result(
        doc,
        row.id,
        kind="commensurate",
        results=[
            field_result((0.0, 0.0, 0.10), label="site 1"),
            field_result((0.0, 0.0, 0.14), label="site 2"),
        ],
    )
    src = _source_by_title(doc, "Multi site")
    record = run_polarisation_simulation(
        doc,
        title="Theme test",
        settings=PolarisationSettings(
            geometry="zero_field",
            polycrystalline=True,
            include_nuclear_fields=False,
            dynamics_model="strong_collision",
            collision_rate_per_us=0.3,
            end_time_us=6.0,
        ),
        sources=[src],
    )
    store_polarisation_simulation(doc, record)

    dialog = PolarisationResultsDialog(doc, record.simulation_id)
    try:
        dialog.show()
        qapp.processEvents()
        dialog._plot_frame.pop_out()
        popped = dialog._plot_frame.popped_out_window
        assert popped is not None
        toolbar = popped.toolbar
        ax_time = dialog._time_axis
        ax_spec = dialog._spectrum_axis
        ax_field = dialog._field_axis
        assert ax_time is not None and ax_spec is not None and ax_field is not None

        initial_xlim = ax_time.get_xlim()
        toolbar.push_current()
        ax_time.set_xlim(0.2, 0.8)
        ax_time.set_ylim(-0.5, 0.9)
        ax_spec.set_xlim(5.0, 25.0)
        toolbar.push_current()

        clear_calls: list[object] = []
        orig_clear = dialog._figure.clear

        def _spy_clear(*args, **kwargs):
            clear_calls.append(args)
            return orig_clear(*args, **kwargs)

        monkeypatch.setattr(dialog._figure, "clear", _spy_clear)

        apply_theme(qapp, THEME_DARK)
        qapp.processEvents()

        # Zero figure.clear() calls, same Axes, preserved zoom/pan, working Back history.
        assert clear_calls == []
        assert dialog._plot_frame.is_popped_out()
        assert dialog._time_axis is ax_time
        assert dialog._spectrum_axis is ax_spec
        assert ax_time.get_xlim() == pytest.approx((0.2, 0.8))
        assert ax_time.get_ylim() == pytest.approx((-0.5, 0.9))
        assert ax_spec.get_xlim() == pytest.approx((5.0, 25.0))

        # Dark theme colours applied to figure, axes, secondary B axis, curves, and legend.
        dark_palette = current_palette()
        dark_series = plot_series_colours()
        assert to_hex(dialog._figure.get_facecolor()) == to_hex(dark_palette.bg_surface)
        assert to_hex(ax_time.get_facecolor()) == to_hex(dark_palette.bg_surface_alt)
        assert to_hex(ax_field.xaxis.label.get_color()) == to_hex(dark_palette.text_primary)
        assert to_hex(dialog._dynamic_line.get_color()) == to_hex(dark_series.total)
        assert to_hex(dialog._static_line.get_color()) == to_hex(dark_series.reference)
        assert to_hex(dialog._spectrum_line.get_color()) == to_hex(dark_series.total)
        legend = ax_time.get_legend()
        assert legend is not None
        assert to_hex(legend.get_frame().get_facecolor()) == to_hex(dark_palette.bg_surface)

        # Toolbar Back restores initial limits after the theme switch.
        toolbar.back()
        assert ax_time.get_xlim() == pytest.approx(initial_xlim)

        apply_theme(qapp, THEME_LIGHT)
        qapp.processEvents()
        assert clear_calls == []
        light_palette = current_palette()
        assert to_hex(dialog._figure.get_facecolor()) == to_hex(light_palette.bg_surface)
        assert to_hex(ax_field.xaxis.label.get_color()) == to_hex(light_palette.text_primary)
    finally:
        dialog._plot_frame.show_here()
        dialog.close()


def test_footer_signals_export_data_and_close_releases_popout(qapp, tmp_path, monkeypatch) -> None:
    _service, doc, host, mag_struct = _setup_project(tmp_path, "ActionsExport")
    job = Job(id=uuid4(), label="relax_site_1")
    doc.jobs[job.id] = job
    site = StoppingSite(
        id=uuid4(),
        name="Relaxed site",
        host_structure_id=host.id,
        fractional_position=[0.25, 0.25, 0.25],
        origin_kind=STOPPING_SITE_CLUSTER_ORIGIN,
        representative_job_id=job.id,
    )
    doc.stopping_sites[site.id] = site
    row = add_row_from_stopping_site(
        doc, site.id, label="Site 1", magnetic_structure_id=mag_struct.id
    )
    store_row_field_result(
        doc,
        row.id,
        kind="commensurate",
        results=[field_result((0.0, 0.0, 0.12), label="site 1")],
        source_job_id=job.id,
    )
    src = _source_by_title(doc, "Site 1")
    record = run_polarisation_simulation(
        doc,
        title="Export sim",
        settings=PolarisationSettings(
            geometry="zero_field",
            polycrystalline=True,
            include_nuclear_fields=False,
            end_time_us=4.0,
        ),
        sources=[src],
    )
    store_polarisation_simulation(doc, record)

    configured: list[str] = []
    recalculated: list[str] = []
    dialog = PolarisationResultsDialog(
        doc,
        record.simulation_id,
        on_configure=configured.append,
        on_recalculate=recalculated.append,
    )
    try:
        dialog.show()
        qapp.processEvents()

        # Configure… and Recalculate emit simulation_id.
        dialog._configure_button.click()
        dialog._recalculate_button.click()
        assert configured == [record.simulation_id]
        assert recalculated == [record.simulation_id]

        # Cancelled export dialog writes nothing.
        monkeypatch.setattr(results_dialog_module, "ask_save_path", lambda *_args, **_kwargs: None)
        saved: list[Path] = []
        monkeypatch.setattr(
            results_dialog_module,
            "report_export_saved",
            lambda _parent, path: saved.append(path),
        )
        dialog._export_button.click()
        assert saved == []

        # Confirmed export writes polarisation_export_table content with provenance.
        out_path = tmp_path / "export_sim.dat"
        monkeypatch.setattr(
            results_dialog_module, "ask_save_path", lambda *_args, **_kwargs: out_path
        )
        dialog._export_button.click()
        assert saved == [out_path]
        text = out_path.read_text(encoding="utf-8")
        assert "# MuFinder polarisation export" in text
        assert "# Simulation: Export sim" in text
        assert "# padding_factor: 4" in text
        assert "relax_site_1" in text
        assert "# Time domain" in text
        assert "# Spectrum" in text

        # Close button (and closeEvent) cleanly releases any popped-out plot window.
        dialog._plot_frame.pop_out()
        assert dialog._plot_frame.is_popped_out()
        close_btn = dialog._button_box.button(QDialogButtonBox.StandardButton.Close)
        assert close_btn is not None
        assert close_btn.isDefault()
        close_btn.click()
        qapp.processEvents()
        assert not dialog._plot_frame.is_popped_out()
    finally:
        dialog.close()


def test_many_sites_omit_individual_legend_entries_and_pure_helpers(qapp, tmp_path) -> None:
    _service, doc, _host, _mag_struct = _setup_project(tmp_path, "ManySites")
    fields = [field_result((0.0, 0.0, 0.02 * i), label=f"site {i}") for i in range(1, 11)]
    store_magnetic_field_results(
        doc,
        MAGNETIC_FIELD_PAGE_OWNER,
        {
            "magnetic_field_results": {
                "kind": "commensurate",
                "results": [f.to_json() for f in fields],
                CALCULATION_VERSION_KEY: CALCULATION_METHOD_VERSION,
                SPHERE_METHOD_VERSION_KEY: SPHERE_METHOD_VERSION,
            }
        },
    )
    src = field_sources(doc)[0]
    record = run_polarisation_simulation(
        doc,
        title="Ten sites",
        settings=PolarisationSettings(
            geometry="zero_field",
            polycrystalline=True,
            include_nuclear_fields=False,
            end_time_us=4.0,
        ),
        sources=[SimulationSource(src.owner, src.record_id, src.title)],
    )
    store_polarisation_simulation(doc, record)

    dialog = PolarisationResultsDialog(doc, record.simulation_id)
    try:
        assert len(dialog._site_lines) == 10
        legend = dialog._time_axis.get_legend()
        assert legend is not None
        labels = [text.get_text() for text in legend.get_texts()]
        assert labels == ["weighted average"]
        assert _format_sources_summary(()) == NO_VALUE_TEXT
        assert (
            _format_sources_summary((SimulationSource("o1", "r1", "Only site", 1.0),))
            == "Only site"
        )
        assert (
            _format_sources_summary(
                (
                    SimulationSource("o1", "r1", "A", 1.0),
                    SimulationSource("o2", "r2", "B", 2.0),
                )
            )
            == "A (33.3%), B (66.7%)"
        )
        assert "4× padding" in _format_numerics_summary(record)

        # Refreshing with None degrades gracefully to unavailable state.
        dialog.refresh(None)
        assert dialog._stack.currentWidget() is dialog._empty_page
        assert not dialog._export_button.isEnabled()
    finally:
        dialog.close()
        remove_magnetic_field_results(doc, MAGNETIC_FIELD_PAGE_OWNER)
