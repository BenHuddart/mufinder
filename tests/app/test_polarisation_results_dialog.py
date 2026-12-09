"""Behaviour tests for the non-modal PolarisationResultsDialog."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from matplotlib.colors import to_hex
import pytest
from PySide6.QtCore import Qt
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
from mufinder.domain.models import (
    Job,
    Result,
    StoppingSite,
    Structure,
    STOPPING_SITE_CLUSTER_ORIGIN,
)
from mufinder.science.magnetic_structure import (
    AtomSelector,
    MagneticStructureModel,
    build_collinear_component,
)
from mufinder.science.polarisation_simulation import (
    GRAIN_ISOTROPY_WARNING,
    PolarisationSettings,
)
from mufinder.services.magnetic_structures import create_magnetic_structure
from mufinder.services.magnetic_field_results import (
    CALCULATION_METHOD_VERSION,
    CALCULATION_VERSION_KEY,
    MAGNETIC_FIELD_PAGE_OWNER,
    MUON_POLARISATION_RESULT_TYPE,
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
from mufinder.services.polarisation_simulations import (
    SimulationSource,
    field_sources,
    recommended_initial_time_limit_us,
    remove_polarisation_simulation,
    rename_polarisation_simulation,
    run_polarisation_simulation,
    simulation_owner,
    store_polarisation_simulation,
)
from tests.support.field_results import field_result
from tests.support.polarisation import (
    polarisation_host_project,
    source_by_title,
    store_sample_polarisation_simulation,
)


def test_results_dialog_facts_multi_source_weights_and_powder_numerics(qapp, tmp_path) -> None:
    _service, doc, _host, mag_struct = polarisation_host_project(tmp_path, "Facts")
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
    src_a = source_by_title(doc, "Site A")
    src_b = source_by_title(doc, "Site B")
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

        # Clean simulation hides the warnings scroll area and enables every action.
        assert not dialog._banners_scroll.isVisibleTo(dialog)
        assert not dialog._stale_banner.isVisibleTo(dialog)
        assert not dialog._older_method_banner.isVisibleTo(dialog)
        assert not dialog._estimate_banner.isVisibleTo(dialog)
        assert not dialog._warning_banner.isVisibleTo(dialog)
        assert dialog._configure_button.isEnabled()
        assert dialog._recalculate_button.isEnabled()
        assert dialog._export_button.isEnabled()

        # Built-in figure-level legend uses sentence case while keeping user site labels verbatim.
        assert dialog._time_axis.get_legend() is None
        legend = dialog._figure_legend
        assert legend is not None
        labels = [text.get_text() for text in legend.get_texts()]
        assert labels == ["a1", "b1", "Weighted average"]

        # Secondary B (mT) axis transform matches MUON_GAMMA_OVER_2PI_MHZ_T.
        assert dialog._field_axis is not None
        assert dialog._field_axis.get_xlabel() == r"$B$ (mT)"
        _f_lo, f_hi = dialog._spectrum_axis.get_xlim()
        expected_b_hi = f_hi / MUON_GAMMA_OVER_2PI_MHZ_T * 1e3
        assert dialog._field_axis._functions[0](f_hi) == pytest.approx(expected_b_hi)
        assert dialog._field_axis._functions[1](expected_b_hi) == pytest.approx(f_hi)
    finally:
        dialog.close()


def test_smart_initial_zoom_and_full_window_toggle_without_rebuilding_figure(
    qapp, tmp_path, monkeypatch
) -> None:
    _service, doc, _host, mag_struct = polarisation_host_project(tmp_path, "SmartZoom")
    record = store_sample_polarisation_simulation(
        doc,
        mag_struct.id,
        oscillatory=True,
        row_label="High-field site",
        title="Fast ZF",
        end_time_us=10.0,
    )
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


def test_full_window_button_and_hint_sync_with_manual_zoom_and_toolbar_history(
    qapp, tmp_path
) -> None:
    _service, doc, _host, mag_struct = polarisation_host_project(tmp_path, "XlimSync")
    record = store_sample_polarisation_simulation(
        doc, mag_struct.id, oscillatory=True, title="Sync ZF", end_time_us=10.0
    )
    expected_limit = recommended_initial_time_limit_us(record.simulation)
    assert expected_limit is not None

    dialog = PolarisationResultsDialog(doc, record.simulation_id)
    try:
        dialog.show()
        qapp.processEvents()
        dialog._plot_frame.pop_out()
        popped = dialog._plot_frame.popped_out_window
        assert popped is not None
        toolbar = popped.toolbar
        ax_time = dialog._time_axis
        assert ax_time is not None

        # Push initial view, switch to full window, push full view.
        toolbar.push_current()
        dialog._full_window_button.click()
        assert dialog._full_window_button.isChecked()
        assert "full 10 μs" in dialog._window_hint_label.text()
        toolbar.push_current()

        # Zooming in via xlim unchecks Full window and updates the hint to the live range.
        ax_time.set_xlim(1.0, 4.0)
        toolbar.push_current()
        assert not dialog._full_window_button.isChecked()
        assert "1–4 μs" in dialog._window_hint_label.text()

        # Clicking Full window while unchecked restores [0.0, 10.0] and checks the button.
        dialog._full_window_button.click()
        assert ax_time.get_xlim() == pytest.approx((0.0, 10.0))
        assert dialog._full_window_button.isChecked()
        assert "full 10 μs" in dialog._window_hint_label.text()

        # Toolbar Back / Forward syncs the button state and hint with each history entry.
        toolbar.back()  # -> [0.0, 10.0] full view pushed before zoom
        assert ax_time.get_xlim() == pytest.approx((0.0, 10.0))
        assert dialog._full_window_button.isChecked()
        toolbar.back()  # -> [0.0, expected_limit] initial ~20-period view
        assert ax_time.get_xlim() == pytest.approx((0.0, expected_limit))
        assert not dialog._full_window_button.isChecked()
        assert "~20 periods" in dialog._window_hint_label.text()
        toolbar.forward()  # -> [0.0, 10.0] full view
        assert ax_time.get_xlim() == pytest.approx((0.0, 10.0))
        assert dialog._full_window_button.isChecked()
        toolbar.forward()  # -> [1.0, 4.0] custom zoom
        assert ax_time.get_xlim() == pytest.approx((1.0, 4.0))
        assert not dialog._full_window_button.isChecked()
        assert "1–4 μs" in dialog._window_hint_label.text()
    finally:
        dialog._plot_frame.show_here()
        dialog.close()


def test_non_oscillatory_kubo_toyabe_opens_on_full_window_and_hides_toggle(qapp, tmp_path) -> None:
    _service, doc, _host, mag_struct = polarisation_host_project(tmp_path, "KuboToyabe")
    record = store_sample_polarisation_simulation(
        doc,
        mag_struct.id,
        oscillatory=False,
        row_label="Paramagnetic site",
        title="Static KT",
        end_time_us=10.0,
    )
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


def test_banners_plain_text_and_stale_removed_older_unrelaxed_isotropy(qapp, tmp_path) -> None:
    _service, doc, _host, mag_struct = polarisation_host_project(tmp_path, "Banners")
    html_label = "Fe <b>2</b> uniaxial"
    row = add_manual_row(
        doc, (0.25, 0.25, 0.25), label=html_label, magnetic_structure_id=mag_struct.id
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
    src = source_by_title(doc, html_label)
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
        # All warning banners render as plain text so markup in source names appears verbatim.
        for banner in dialog._banners:
            assert banner.textFormat() == Qt.TextFormat.PlainText

        # Dynamic legend uses sentence case and lives outside the axes at figure bottom.
        assert dialog._time_axis.get_legend() is None
        legend = dialog._figure_legend
        assert legend is not None
        legend_labels = [text.get_text() for text in legend.get_texts()]
        assert legend_labels == ["Static average", "Dynamic, ν = 0.5 μs⁻¹"]

        # Older-method, unrelaxed estimate, and grain-isotropy banners are shown; stale is not.
        assert dialog._banners_scroll.isVisibleTo(dialog)
        assert not dialog._stale_banner.isVisibleTo(dialog)
        assert dialog._older_method_banner.isVisibleTo(dialog)
        assert html_label in dialog._older_method_banner.text()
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
        assert html_label in dialog._stale_banner.text()
        assert "recalculated" in dialog._stale_banner.text()
        assert dialog._recalculate_button.isEnabled()

        # Removing the source row removes its fields -> Recalculate disabled with clear tooltip.
        remove_rows(doc, [row.id])
        dialog.refresh(doc)
        assert dialog._stale_banner.isVisibleTo(dialog)
        assert "removed" in dialog._stale_banner.text()
        assert not dialog._recalculate_button.isEnabled()
        assert html_label in dialog._recalculate_button.toolTip()
        assert "removed" in dialog._recalculate_button.toolTip()
    finally:
        dialog.close()


def test_many_removed_older_sources_scroll_warnings_without_squeezing_plot_at_minimum_size(
    qapp, tmp_path
) -> None:
    _service, doc, _host, mag_struct = polarisation_host_project(tmp_path, "ManyWarnings")
    rows = []
    sources: list[SimulationSource] = []
    for index in range(1, 41):
        label = f"Long source calculation name {index:02d}"
        row = add_manual_row(
            doc,
            (0.02 * index, 0.25, 0.25),
            label=label,
            magnetic_structure_id=mag_struct.id,
        )
        store_row_field_result(
            doc,
            row.id,
            kind="commensurate",
            results=[field_result((0.0, 0.0, 0.12), label=f"site {index}")],
            site_source=UEP_SITE_SOURCE,
            calculation_version=0,
        )
        rows.append(row)
    for source in field_sources(doc):
        sources.append(SimulationSource(source.owner, source.record_id, source.title))
    record = run_polarisation_simulation(
        doc,
        title="Forty removed sources",
        settings=PolarisationSettings(
            geometry="zero_field",
            polycrystalline=True,
            include_nuclear_fields=False,
            dynamics_model="strong_collision",
            collision_rate_per_us=0.4,
            end_time_us=4.0,
        ),
        sources=sources,
    )
    store_polarisation_simulation(doc, record)
    remove_rows(doc, [row.id for row in rows])

    dialog = PolarisationResultsDialog(doc, record.simulation_id)
    try:
        dialog.show()
        dialog.resize(860, 540)
        for _ in range(4):
            qapp.processEvents()

        assert dialog.width() == 860
        assert dialog.height() == 540
        assert dialog._banners_scroll.isVisibleTo(dialog)
        assert dialog._banners_scroll.verticalScrollBar().maximum() > 0
        assert dialog._canvas.height() >= 280
        assert dialog._canvas.height() >= dialog._canvas.minimumHeight()
    finally:
        dialog.close()


def test_live_refresh_rename_preserves_zoom_and_delete_closes_popout(qapp, tmp_path) -> None:
    _service, doc, _host, mag_struct = polarisation_host_project(tmp_path, "LiveRefresh")
    record = store_sample_polarisation_simulation(
        doc, mag_struct.id, oscillatory=True, title="Original label", end_time_us=10.0
    )
    src = source_by_title(doc, "Site 1")

    dialog = PolarisationResultsDialog(doc, record.simulation_id)
    try:
        dialog.show()
        qapp.processEvents()

        # User toggles Full window, zooms manually, and pops out the plot.
        dialog._full_window_button.click()
        ax_before = dialog._time_axis
        assert ax_before is not None
        ax_before.set_xlim(1.0, 4.0)
        assert not dialog._full_window_button.isChecked()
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
        assert not dialog._fact_card.isVisibleTo(dialog)
        assert dialog._stack.currentWidget() is dialog._empty_page
        assert "no longer in the project" in dialog._empty_label.text()
        assert dialog.windowTitle() == "Polarisation simulation"
        assert not dialog._configure_button.isEnabled()
        assert not dialog._recalculate_button.isEnabled()
        assert not dialog._export_button.isEnabled()
    finally:
        dialog.close()


def test_refresh_updates_legacy_single_crystal_metadata_when_host_resolution_changes(
    qapp, tmp_path, monkeypatch
) -> None:
    service, doc, _cubic_host, mag_struct = polarisation_host_project(tmp_path, "LegacyHost")
    ortho_host = Structure(
        id=uuid4(),
        label="Ortho host",
        origin="imported",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 8.0]],
        species=["Fe", "O"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    service.add_structure(doc, ortho_host)
    doc.project.host_structure_id = ortho_host.id
    ortho_mag = create_magnetic_structure(
        doc,
        name="Ortho FM",
        model=MagneticStructureModel(
            components=(
                build_collinear_component(
                    label="Ortho FM",
                    selector=AtomSelector.species("Fe"),
                    q_coeff=(0.0, 0.0, 0.0),
                    moment=(0.0, 0.0, 2.0),
                ),
            )
        ),
    )

    row = add_manual_row(
        doc, (0.25, 0.25, 0.25), label="Ortho site", magnetic_structure_id=ortho_mag.id
    )
    store_row_field_result(
        doc, row.id, kind="commensurate", results=[field_result((0.0, 0.0, 0.12), label="site 1")]
    )
    src = source_by_title(doc, "Ortho site")
    base = run_polarisation_simulation(
        doc,
        title="Legacy SC",
        settings=PolarisationSettings(
            geometry="zero_field",
            polycrystalline=False,
            include_nuclear_fields=False,
            end_time_us=4.0,
        ),
        sources=[src],
    )
    traces = base.simulation.to_json()
    legacy_sim_id = "legacy-sc-unscoped"
    legacy_result = Result(
        result_type=MUON_POLARISATION_RESULT_TYPE,
        data={
            "owner": simulation_owner(legacy_sim_id),
            "simulation_id": legacy_sim_id,
            "title": "Legacy SC",
            # Legacy unscoped record without host_structure_id and with non-default ZF spin.
            "settings": {
                "geometry": "zero_field",
                "polycrystalline": False,
                "polarisation_direction": [1.0, 1.0, 0.0],
                "end_time_us": 4.0,
            },
            "sources": [src.to_json()],
            "result": traces.pop("static"),
            **traces,
        },
    )
    doc.results[legacy_result.id] = legacy_result

    dialog = PolarisationResultsDialog(doc, legacy_sim_id)
    try:
        dialog.show()
        qapp.processEvents()
        # With the ortho row present, host lattice resolves unambiguously -> non-cubic [uvw], no warning.
        facts_before = dict(item for group in dialog._fact_card.facts() for item in group)
        assert not dialog._warning_banner.isVisibleTo(dialog)
        ax_before = dialog._time_axis
        assert ax_before is not None
        ax_before.set_xlim(0.2, 0.9)

        # Removing the source row in a two-host project makes the unscoped simulation's host
        # ambiguous, so refresh() must re-decode settings/warnings without rebuilding the plot.
        remove_rows(doc, [row.id])
        dialog.refresh(doc)

        facts_after = dict(item for group in dialog._fact_card.facts() for item in group)
        assert facts_after["Experiment"] != facts_before["Experiment"]
        assert "[1 1 0]" in facts_after["Experiment"]
        assert dialog._warning_banner.isVisibleTo(dialog)
        assert "assuming a cubic cell" in dialog._warning_banner.text()
        assert dialog._time_axis is ax_before
        assert ax_before.get_xlim() == pytest.approx((0.2, 0.9))

        # Export data… reflects the refreshed settings and legacy load warning.
        export_path = tmp_path / "legacy_refreshed.dat"
        monkeypatch.setattr(
            results_dialog_module, "ask_save_path", lambda *_args, **_kwargs: export_path
        )
        monkeypatch.setattr(results_dialog_module, "report_export_saved", lambda *_args: None)
        dialog._export_button.click()
        exported = export_path.read_text(encoding="utf-8")
        assert "assuming a cubic cell" in exported
        assert "crystal_along_beam_uvw: [1.0, 1.0, 0.0]" in exported
    finally:
        dialog.close()


def test_in_place_theme_restyle_preserves_zoom_and_toolbar_history(
    restore_app_theme, tmp_path, monkeypatch
) -> None:
    qapp = restore_app_theme
    apply_theme(qapp, THEME_LIGHT)
    qapp.processEvents()

    _service, doc, _host, mag_struct = polarisation_host_project(tmp_path, "ThemeZoom")
    record = store_sample_polarisation_simulation(
        doc,
        mag_struct.id,
        oscillatory=True,
        dynamic=True,
        site_count=2,
        row_label="Multi site",
        title="Theme test",
        end_time_us=6.0,
    )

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
        legend = dialog._figure_legend
        assert legend is not None
        assert len(dialog._figure.legends) == 1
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
    _service, doc, host, mag_struct = polarisation_host_project(tmp_path, "ActionsExport")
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
    src = source_by_title(doc, "Site 1")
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
    _service, doc, _host, _mag_struct = polarisation_host_project(tmp_path, "ManySites")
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
        assert dialog._time_axis.get_legend() is None
        legend = dialog._figure_legend
        assert legend is not None
        labels = [text.get_text() for text in legend.get_texts()]
        assert labels == ["10 individual sites", "Weighted average"]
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
        assert not dialog._fact_card.isVisibleTo(dialog)
        assert dialog._stack.currentWidget() is dialog._empty_page
        assert not dialog._export_button.isEnabled()
    finally:
        dialog.close()
        remove_magnetic_field_results(doc, MAGNETIC_FIELD_PAGE_OWNER)


@pytest.mark.parametrize(
    ("site_count", "expected_labels"),
    [
        (3, ["site 1", "site 2", "site 3", "Static average", "Dynamic, ν = 0.5 μs⁻¹"]),
        (8, ["8 individual sites", "Static average", "Dynamic, ν = 0.5 μs⁻¹"]),
    ],
)
def test_outside_legend_stays_clear_of_pop_out_button_and_axes_at_minimum_size(
    qapp, tmp_path, site_count: int, expected_labels: list[str]
) -> None:
    _service, doc, _host, mag_struct = polarisation_host_project(tmp_path, f"Legend{site_count}")
    row = add_manual_row(
        doc, (0.25, 0.25, 0.25), label="Warning site", magnetic_structure_id=mag_struct.id
    )
    results = [
        field_result((0.0, 0.0, 0.06 + 0.02 * idx), label=f"site {idx + 1}")
        for idx in range(site_count)
    ]
    store_row_field_result(
        doc,
        row.id,
        kind="commensurate",
        results=results,
        site_source=UEP_SITE_SOURCE,
        calculation_version=0,
    )
    src = source_by_title(doc, "Warning site")
    record = run_polarisation_simulation(
        doc,
        title=f"{site_count}-site dynamic",
        settings=PolarisationSettings(
            geometry="zero_field",
            polycrystalline=True,
            include_nuclear_fields=False,
            dynamics_model="strong_collision",
            collision_rate_per_us=0.5,
            end_time_us=10.0,
        ),
        sources=[src],
    )
    store_polarisation_simulation(doc, record)

    dialog = PolarisationResultsDialog(doc, record.simulation_id)
    try:
        dialog.show()
        dialog.resize(860, 540)
        for _ in range(4):
            qapp.processEvents()
        dialog._canvas.draw()
        renderer = dialog._canvas.get_renderer()

        assert dialog._time_axis is not None and dialog._spectrum_axis is not None
        assert dialog._time_axis.get_legend() is None
        legend = dialog._figure_legend
        assert legend is not None
        assert [text.get_text() for text in legend.get_texts()] == expected_labels

        fig_box = dialog._figure.bbox
        legend_box = legend.get_window_extent(renderer)
        assert legend_box.x0 >= fig_box.x0 - 1.0
        assert legend_box.x1 <= fig_box.x1 + 1.0
        assert legend_box.y0 >= fig_box.y0 - 1.0
        assert legend_box.y1 <= fig_box.y1 + 1.0

        # Legend sits strictly below both axes and spectrum x-axis label.
        spec_xlabel_box = dialog._spectrum_axis.xaxis.get_tightbbox(renderer)
        assert not legend_box.overlaps(dialog._time_axis.bbox)
        assert not legend_box.overlaps(dialog._spectrum_axis.bbox)
        assert spec_xlabel_box is not None
        assert not legend_box.overlaps(spec_xlabel_box)

        # Legend sits clear of PlotFrame's top-right pop-out button in figure pixel coords.
        pop_btn = dialog._plot_frame.pop_out_button
        top_left = pop_btn.mapTo(dialog._canvas, pop_btn.rect().topLeft())
        bottom_right = pop_btn.mapTo(dialog._canvas, pop_btn.rect().bottomRight())
        dpr = dialog._canvas.devicePixelRatioF()
        btn_x0 = top_left.x() * dpr
        btn_x1 = (bottom_right.x() + 1) * dpr
        btn_y0 = fig_box.height - (bottom_right.y() + 1) * dpr
        btn_y1 = fig_box.height - top_left.y() * dpr
        horizontal_overlap = min(legend_box.x1, btn_x1) - max(legend_box.x0, btn_x0)
        vertical_overlap = min(legend_box.y1, btn_y1) - max(legend_box.y0, btn_y0)
        assert horizontal_overlap <= 0.0 or vertical_overlap <= 0.0
    finally:
        dialog.close()
