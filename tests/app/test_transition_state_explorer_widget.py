"""Behaviour and layout tests for :class:`TransitionStateExplorerWidget`."""

from __future__ import annotations

from dataclasses import replace
import threading
from typing import Any

from matplotlib.colors import to_hex
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QComboBox, QPushButton, QSlider, QWidget

from mufinder.app import workflow_table_utils
from mufinder.app.decimal_input import DecimalLineEdit
from mufinder.app.workflow_controllers.energy_barriers import (
    UEP_MUONIUM_REASON,
    UEP_UNREGISTERED_REASON,
)
from mufinder.app.table_keyboard import screen_tab_order
from mufinder.app.theme import (
    THEME_DARK,
    THEME_LIGHT,
    apply_theme,
    current_palette,
    plot_series_colours,
    structure_overlay_colours,
)
from mufinder.app.transition_state_explorer_widget import (
    CANDIDATES_JUDGED_URL,
    HOP_SYMMETRY_TEXT,
    MODEL_TEXT,
    RANKED_LAST_TEXT,
    TOO_CLOSE_TEXT,
    VERDICT_SENTENCE,
    CatalogueSiteNote,
    hop_symmetry_text,
    ExplorerCandidateState,
    ExplorerHopOption,
    SavedTransitionStateRow,
    TransitionStateExplorerWidget,
    TransitionStateSavePayload,
)
from mufinder.domain.models import Structure
from mufinder.science.energy_barriers import (
    CatalogueMatch,
    HopOperation,
    HopSymmetry,
    PositionSymmetry,
    TransitionStateCandidate,
    enumerate_transition_state_candidates,
    hop_clearance_profile,
    hop_uep_profile,
    unwrapped_hop_endpoints,
)
from mufinder.science.site_symmetry import (
    EndpointElement,
    Exclusion,
    OperationKind,
    SiteJudgement,
    SiteVerdict,
)
from mufinder.science.wyckoff_analysis import SymmetryLocus
from mufinder.services.quantum_results import HessianVerdictKind
from tests.support.accessible_names import buddy_addresses, unnamed_controls
from tests.support.qt import open_and_take_focus, pump_until
from tests.support.symmetry_hosts import bcc_host
from tests.support.energy_barriers import make_transition_state_candidate


class _AnalyticUepField:
    """Minimal UepField-compatible analytic potential for deterministic widget tests."""

    def __init__(self, lattice: np.ndarray, func: Any) -> None:
        self._lattice = np.asarray(lattice, dtype=float)
        self._func = func

    @property
    def lattice_vectors(self) -> tuple[tuple[float, float, float], ...]:
        return tuple(tuple(float(v) for v in row) for row in self._lattice)

    def potential(self, points: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        vals = np.asarray([float(self._func(row)) for row in pts], dtype=float)
        zeros = np.zeros_like(vals)
        return vals, vals, zeros


def _cubic_host(a: float = 5.0) -> Structure:
    return Structure(
        label="Cubic",
        lattice_vectors=[[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )


def _bcc_with_muon(position: tuple[float, float, float]) -> Structure:
    host = bcc_host()
    return Structure(
        label="BCC+mu",
        lattice_vectors=host.lattice_vectors,
        species=[*host.species, "H:mu"],
        fractional_positions=[*host.fractional_positions, list(position)],
    )


def _all_dimension_candidates() -> tuple[TransitionStateCandidate, ...]:
    return (
        make_transition_state_candidate(dim=0, frac=(0.5, 0.5, 0.25), wyckoff="4c", sym="2/m"),
        make_transition_state_candidate(dim=1, frac=(0.5, 0.5, 0.25), wyckoff="8g", sym="2"),
        make_transition_state_candidate(dim=2, frac=(0.5, 0.5, 0.30), wyckoff="8j", sym="m"),
        make_transition_state_candidate(
            dim=3,
            frac=(0.45, 0.50, 0.30),
            wyckoff="",
            sym=None,
            source="idpp_midpoint",
        ),
    )


def _sample_saved_rows() -> list[SavedTransitionStateRow]:
    return [
        SavedTransitionStateRow(
            site_id="ts-unrelaxed",
            label="8j · TS 1",
            locus="2D plane (m)",
            relaxation="unrelaxed",
            is_relaxed=False,
            has_completed_hessian=False,
        ),
        SavedTransitionStateRow(
            site_id="ts-saddle",
            label="4c · TS 2",
            locus="0D point (2/m)",
            relaxation="relaxed (2×2×2)",
            delta_energy_mev="+245",
            muon_force_ev_per_a="0.000",
            hessian="1 imag (muon)",
            zpe_mev="530",
            is_relaxed=True,
            has_completed_hessian=True,
            hessian_verdict_kind=HessianVerdictKind.FIRST_ORDER_SADDLE.value,
        ),
        SavedTransitionStateRow(
            site_id="ts-min",
            label="4e · TS 3",
            locus="1D line (mm2)",
            relaxation="relaxed (2×2×2)",
            delta_energy_mev="+120",
            muon_force_ev_per_a="n/a (sym)",
            hessian="0 imag ⚠",
            zpe_mev="815",
            is_relaxed=True,
            has_completed_hessian=True,
            hessian_verdict_kind=HessianVerdictKind.LOCAL_MINIMUM.value,
        ),
        SavedTransitionStateRow(
            site_id="ts-ridge",
            label="2a · TS 4",
            locus="0D point (m-3m)",
            relaxation="relaxed (2×2×2)",
            delta_energy_mev="+640",
            muon_force_ev_per_a="0.000",
            hessian="≥ 2 imag ⚠",
            zpe_mev="410",
            is_relaxed=True,
            has_completed_hessian=True,
            hessian_verdict_kind=HessianVerdictKind.HIGHER_ORDER_SADDLE.value,
        ),
    ]


@pytest.fixture
def explorer(qapp, restore_app_theme):
    apply_theme(qapp, THEME_LIGHT)
    widget = TransitionStateExplorerWidget()
    widget.resize(1160, 776)
    widget.show()
    qapp.processEvents()
    yield widget
    widget.shutdown()
    widget.close()
    apply_theme(qapp, THEME_LIGHT)


class TestTransitionStateExplorerControlsAndEditing:
    def test_empty_states_and_hop_selection_with_real_science_candidates(
        self, explorer, qapp
    ) -> None:
        assert explorer._candidates_empty_label.isVisible()
        assert not explorer._candidates_table.isVisible()
        assert not explorer._snap_clearance_button.isEnabled()
        assert not explorer._snap_uep_button.isEnabled()
        assert not explorer._save_ts_button.isEnabled()
        assert explorer._open_site_catalogue_button.isEnabled()
        assert not explorer._stage_relaxation_button.isEnabled()

        host = bcc_host()
        reactant = _bcc_with_muon((0.5, 0.25, 0.0))
        product = _bcc_with_muon((0.5, 0.0, 0.25))
        candidates = enumerate_transition_state_candidates(
            pristine_structure=host,
            reactant_structure=reactant,
            product_structure=product,
        )
        assert candidates

        hops = [
            ExplorerHopOption(
                key="hop-1",
                label="12d · site 1 → 12d · site 1 · along [0 -1 1] (1.77 Å)",
                start_fractional=(0.5, 0.25, 0.0),
                end_fractional=(0.5, 0.0, 0.25),
                structure=host,
                candidates=candidates,
            ),
            ExplorerHopOption(
                key="hop-2",
                label="12d · site 1 → 12d · site 1 · along [1 0 0] (2.50 Å)",
                start_fractional=(0.5, 0.25, 0.0),
                end_fractional=(1.0, 0.25, 0.0),
                structure=host,
                candidates=(),
            ),
        ]
        seen_hops: list[str] = []
        explorer.hop_changed.connect(seen_hops.append)

        explorer.set_hops(hops, selected_key="hop-1")
        qapp.processEvents()

        assert explorer.selected_hop_key() == "hop-1"
        assert explorer._candidates_table.isVisible()
        assert explorer._candidates_table.rowCount() == len(candidates)
        assert explorer.active_candidate_state() is not None
        assert explorer._save_ts_button.isEnabled()
        assert seen_hops == []

        # Switching to hop-2 (no candidates) emits hop_changed and shows clean empty-candidates state.
        explorer._hop_combo.setCurrentIndex(1)
        qapp.processEvents()
        assert seen_hops == ["hop-2"]
        assert explorer.selected_hop_key() == "hop-2"
        assert explorer._candidates_empty_label.isVisible()
        assert not explorer._candidates_table.isVisible()
        assert explorer.active_candidate_state() is None
        assert len(explorer.viewer._point_overlay_specs) == 1
        assert len(explorer.viewer._line_overlay_specs) == 1

    def test_dimension_switching_controls_overlays_and_tab_order(self, explorer, qapp) -> None:
        host = _cubic_host()
        candidates = _all_dimension_candidates()
        explorer.set_hops(
            [
                ExplorerHopOption(
                    key="hop-all",
                    label="site 1 → site 1 · along b (2.50 Å)",
                    start_fractional=(0.5, 0.25, 0.25),
                    end_fractional=(0.5, 0.75, 0.25),
                    structure=host,
                    candidates=candidates,
                )
            ]
        )
        qapp.processEvents()

        # Row 0: 0D fixed point
        assert explorer._fixed_readout_label.isVisible()
        assert not explorer._u_group.isVisible()
        assert not explorer._v_group.isVisible()
        assert not explorer._frac_group.isVisible()
        assert not explorer._snap_clearance_button.isEnabled()
        assert "0D" in explorer._snap_clearance_button.toolTip()
        assert explorer._save_ts_button.isEnabled()
        assert explorer.viewer._isosurface_specs == []
        assert [spec.shape for spec in explorer.viewer._point_overlay_specs] == [
            "sphere",
            "diamond",
        ]

        # Row 1: 1D line/axis
        explorer._candidates_table.selectRow(1)
        qapp.processEvents()
        assert not explorer._fixed_readout_label.isVisible()
        assert explorer._u_group.isVisible()
        assert not explorer._v_group.isVisible()
        assert explorer._frac_group.isVisible()
        assert explorer._snap_clearance_button.isEnabled()
        assert explorer.viewer._isosurface_specs == []
        # Two piecewise hop arrows + 1D symmetry axis line
        assert len(explorer.viewer._line_overlay_specs) == 3
        assert any(not spec.arrow for spec in explorer.viewer._line_overlay_specs)

        # Row 2: 2D mirror plane
        explorer._candidates_table.selectRow(2)
        qapp.processEvents()
        assert not explorer._fixed_readout_label.isVisible()
        assert explorer._u_group.isVisible()
        assert explorer._v_group.isVisible()
        for slider in (explorer._u_slider, explorer._v_slider):
            assert slider.objectName() == "mufinderSlider"
            assert slider.isEnabled()
            assert slider.minimumWidth() == 110
            assert slider.height() >= slider.minimumSizeHint().height()
        # The keyboard still moves the themed slider and the offset edit follows it.
        u_slider = explorer._u_slider
        u_slider.setValue(0)
        for key, expected in (
            (Qt.Key.Key_Right, u_slider.singleStep()),
            (Qt.Key.Key_PageUp, u_slider.singleStep() + u_slider.pageStep()),
            (Qt.Key.Key_End, u_slider.maximum()),
            (Qt.Key.Key_Home, u_slider.minimum()),
        ):
            QTest.keyClick(u_slider, key)
            assert u_slider.value() == expected
            assert explorer._u_edit.value() == pytest.approx(expected / 1000, abs=1e-4)
        assert explorer._frac_group.isVisible()
        assert len(explorer.viewer._isosurface_specs) == 1
        assert (
            explorer.viewer._isosurface_specs[0].color == structure_overlay_colours().symmetry_plane
        )
        assert len(explorer.viewer._line_overlay_specs) >= 4  # 2 hop arrows + plane border polygon

        # Row 3: 3D general position
        explorer._candidates_table.selectRow(3)
        qapp.processEvents()
        assert not explorer._fixed_readout_label.isVisible()
        assert not explorer._u_group.isVisible()
        assert not explorer._v_group.isVisible()
        assert explorer._frac_group.isVisible()
        assert explorer.viewer._isosurface_specs == []
        assert len(explorer.viewer._line_overlay_specs) == 2

        # Tab order was refreshed cleanly and every visible control is reachable.
        stops = screen_tab_order(explorer)
        assert explorer._hop_combo in stops
        assert explorer._frac_edits[0] in stops
        assert explorer._save_ts_button in stops

    def test_slider_and_decimal_edits_preserve_pyvista_point_overlay_actors(
        self, explorer, qapp
    ) -> None:
        host = _cubic_host()
        candidates = _all_dimension_candidates()
        explorer.set_hops(
            [
                ExplorerHopOption(
                    key="hop-move",
                    label="site 1 → site 1 · along b (2.50 Å)",
                    start_fractional=(0.5, 0.25, 0.25),
                    end_fractional=(0.5, 0.75, 0.25),
                    structure=host,
                    candidates=candidates,
                )
            ]
        )
        # Select 2D mirror plane candidate (y = 0.5 fixed, x and z free).
        explorer._candidates_table.selectRow(2)
        qapp.processEvents()

        initial_point_actors = list(explorer.viewer._pyvista_point_overlay_actors)
        initial_iso_actors = list(explorer.viewer._pyvista_isosurface_actors)
        assert len(initial_point_actors) == 2
        assert len(initial_iso_actors) == 1

        # Move u and v sliders: diamond translates in place without rebuilding point or plane actors!
        explorer._u_slider.setValue(400)  # +0.4 Å along x
        explorer._v_slider.setValue(-300)  # -0.3 Å along z
        qapp.processEvents()

        assert explorer.viewer._pyvista_point_overlay_actors == initial_point_actors
        assert explorer.viewer._pyvista_point_overlay_actors[0] is initial_point_actors[0]
        assert explorer.viewer._pyvista_point_overlay_actors[1] is initial_point_actors[1]
        assert explorer.viewer._pyvista_isosurface_actors == initial_iso_actors

        state = explorer.active_candidate_state()
        assert isinstance(state, ExplorerCandidateState)
        assert state.cartesian_position_ang == pytest.approx((2.9, 2.5, 1.2), abs=1e-4)
        assert state.fractional_position[1] == pytest.approx(0.5, abs=1e-6)

        # Editing DecimalLineEdit on 2D plane projects back onto y = 0.5 and preserves actor identity.
        explorer._frac_edits[0].setValue(0.35)
        explorer._frac_edits[1].setValue(0.80)  # off-plane edit must project back to y = 0.5
        explorer._frac_edits[1].editingFinished.emit()
        qapp.processEvents()

        assert explorer.viewer._pyvista_point_overlay_actors[1] is initial_point_actors[1]
        projected = explorer.active_candidate_state()
        assert projected is not None
        assert projected.fractional_position[0] == pytest.approx(0.35, abs=1e-4)
        assert projected.fractional_position[1] == pytest.approx(0.5, abs=1e-6)

        # Switch to 3D general candidate and edit all three DecimalLineEdits in place.
        explorer._candidates_table.selectRow(3)
        qapp.processEvents()
        actors_3d = list(explorer.viewer._pyvista_point_overlay_actors)
        assert len(actors_3d) == 2

        explorer._frac_edits[0].setValue(0.42)
        explorer._frac_edits[1].setValue(0.53)
        explorer._frac_edits[2].setValue(0.38)
        qapp.processEvents()

        assert explorer.viewer._pyvista_point_overlay_actors[0] is actors_3d[0]
        assert explorer.viewer._pyvista_point_overlay_actors[1] is actors_3d[1]
        state_3d = explorer.active_candidate_state()
        assert state_3d is not None
        assert state_3d.fractional_position == pytest.approx((0.42, 0.53, 0.38), abs=1e-4)

    def test_snap_clearance_snap_uep_plot_and_save_payload(self, explorer, qapp) -> None:
        host = _cubic_host(5.0)
        # Place 2D mirror plane y = 0.5 starting right near the Si atom at (0.5, 0.5, 0.5)
        # so clearance snapping clearly moves away from the atom!
        plane_cand = make_transition_state_candidate(
            dim=2,
            frac=(0.5, 0.5, 0.49),
            start=(0.5, 0.25, 0.25),
            end=(0.5, 0.75, 0.25),
            wyckoff="8j",
            sym="m",
        )
        explorer.set_hops(
            [
                ExplorerHopOption(
                    key="hop-snap",
                    label="site 1 → site 1 · along b (2.50 Å)",
                    start_fractional=(0.5, 0.25, 0.25),
                    end_fractional=(0.5, 0.75, 0.25),
                    structure=host,
                    candidates=(plane_cand,),
                )
            ]
        )
        qapp.processEvents()

        # Without UEP field: Snap to UEP is disabled with explanatory tooltip, no twin axis.
        assert explorer._snap_clearance_button.isEnabled()
        assert not explorer._snap_uep_button.isEnabled()
        assert "UEP" in explorer._snap_uep_button.toolTip()
        assert explorer.profile_plot.primary_axes is not None
        assert explorer.profile_plot.uep_axes is None

        initial_clearance = explorer.active_candidate_state().clearance_ang
        initial_actors = list(explorer.viewer._pyvista_point_overlay_actors)

        explorer._snap_clearance_button.click()
        qapp.processEvents()

        snapped = explorer.active_candidate_state()
        assert snapped is not None
        assert snapped.clearance_ang > initial_clearance + 0.5
        assert snapped.fractional_position[1] == pytest.approx(0.5, abs=1e-6)
        assert explorer.viewer._pyvista_point_overlay_actors == initial_actors

        # Attach analytic UEP with transverse minimum at (2.5, 2.5, 1.5) -> fractional (0.5, 0.5, 0.3).
        uep_field: Any = _AnalyticUepField(
            np.diag([5.0, 5.0, 5.0]),
            lambda r: -((r[1] - 2.5) ** 2) + (r[0] - 2.5) ** 2 + (r[2] - 1.5) ** 2,
        )
        explorer.set_uep_field(uep_field)
        assert pump_until(
            lambda: not explorer.is_uep_busy() and explorer.profile_plot.uep_axes is not None
        )

        assert explorer._snap_uep_button.isEnabled()
        assert explorer.profile_plot.uep_axes is not None

        explorer._snap_uep_button.click()
        assert pump_until(lambda: not explorer.is_uep_busy())

        uep_state = explorer.active_candidate_state()
        assert uep_state is not None
        assert uep_state.cartesian_position_ang == pytest.approx((2.5, 2.5, 1.5), abs=0.05)
        assert uep_state.uep_potential_ev is not None
        assert "UEP" in explorer._metrics_label.text()

        # Save transition state emits an immutable payload with exact coordinates & metadata.
        payloads: list[TransitionStateSavePayload] = []
        explorer.save_transition_state_requested.connect(payloads.append)
        explorer._save_ts_button.click()

        assert len(payloads) == 1
        payload = payloads[0]
        assert isinstance(payload, TransitionStateSavePayload)
        assert payload.hop_key == "hop-snap"
        assert payload.locus_dimension == 2
        assert payload.symmetry_constraint_count == 1
        assert payload.constraint_normals_cartesian == ((0.0, 1.0, 0.0),)
        assert payload.wyckoff_label == "8j"
        assert payload.site_symmetry_symbol == "m"
        assert payload.fractional_position == pytest.approx(uep_state.fractional_position)
        assert payload.clearance_ang == pytest.approx(uep_state.clearance_ang)
        assert payload.uep_potential_ev == pytest.approx(uep_state.uep_potential_ev)

    def test_plot_constrained_layout_and_light_dark_theme_refresh(self, explorer, qapp) -> None:
        host = _cubic_host()
        uep_field: Any = _AnalyticUepField(
            np.diag([5.0, 5.0, 5.0]),
            lambda r: (r[0] - 2.5) ** 2 + (r[2] - 1.5) ** 2,
        )
        explorer.set_hops(
            [
                ExplorerHopOption(
                    key="hop-theme",
                    label="site 1 → site 1",
                    start_fractional=(0.5, 0.25, 0.25),
                    end_fractional=(0.5, 0.75, 0.25),
                    structure=host,
                    candidates=(_all_dimension_candidates()[2],),
                    uep_field=uep_field,
                )
            ]
        )
        assert pump_until(lambda: not explorer.is_uep_busy())

        # Built via create_plot_canvas -> constrained layout engine active.
        assert explorer.profile_plot.figure.get_layout_engine() is not None
        assert to_hex(explorer.profile_plot.figure.get_facecolor()) == (
            current_palette().bg_primary.lower()
        )
        light_plane_colour = explorer.viewer._isosurface_specs[0].color
        assert light_plane_colour == structure_overlay_colours().symmetry_plane

        # Switch to Dark theme -> plot palette, series colours, and 3D overlay colours update.
        apply_theme(qapp, THEME_DARK)
        qapp.processEvents()

        assert to_hex(explorer.profile_plot.figure.get_facecolor()) == (
            current_palette().bg_primary.lower()
        )
        assert explorer.profile_plot.primary_axes is not None
        primary_line_colour = to_hex(explorer.profile_plot.primary_axes.get_lines()[0].get_color())
        assert primary_line_colour == plot_series_colours().energy.lower()
        dark_plane_colour = explorer.viewer._isosurface_specs[0].color
        assert dark_plane_colour == structure_overlay_colours().symmetry_plane
        assert dark_plane_colour != light_plane_colour

    def test_saved_transition_states_button_states_and_signals(self, explorer, qapp) -> None:
        rows = _sample_saved_rows()
        explorer.set_saved_transition_states(rows)
        qapp.processEvents()

        assert explorer._saved_group.title() == "Saved transition states (4)"
        assert not explorer._saved_empty_label.isVisible()
        assert [
            explorer._saved_table.horizontalHeaderItem(c).text()
            for c in range(explorer._saved_table.columnCount())
        ] == [
            "Transition state",
            "Locus",
            "Relaxation",
            "ΔE (meV)",
            "|F_μ| (eV/Å)",
            "Hessian",
            "ZPE (meV)",
        ]

        # Row 0: unrelaxed TS
        explorer._saved_table.selectRow(0)
        qapp.processEvents()
        assert explorer._stage_relaxation_button.isEnabled()
        assert explorer._hessian_button.isEnabled()
        assert not explorer._open_modes_button.isEnabled()
        assert not explorer._mark_stopping_site_button.isEnabled()
        assert "Relax" in explorer._mark_stopping_site_button.toolTip()
        assert not explorer._nudge_off_ridge_button.isEnabled()
        assert explorer._open_site_catalogue_button.isEnabled()
        assert explorer._remove_ts_button.isEnabled()

        staged: list[str] = []
        hessians: list[str] = []
        modes: list[str] = []
        marked: list[str] = []
        nudged: list[str] = []
        catalogues: list[bool] = []
        explorer.stage_relaxation_requested.connect(staged.append)
        explorer.run_muon_hessian_requested.connect(hessians.append)
        explorer.open_modes_requested.connect(modes.append)
        explorer.mark_as_stopping_site_requested.connect(marked.append)
        explorer.nudge_off_ridge_requested.connect(nudged.append)
        explorer.open_site_catalogue_requested.connect(lambda: catalogues.append(True))

        explorer._stage_relaxation_button.click()
        explorer._hessian_button.click()
        explorer._open_site_catalogue_button.click()
        assert staged == ["ts-unrelaxed"]
        assert hessians == ["ts-unrelaxed"]
        assert catalogues == [True]

        # Row 1: relaxed, one unstable mode — Mark as stopping site disabled
        explorer._saved_table.selectRow(1)
        qapp.processEvents()
        assert not explorer._stage_relaxation_button.isEnabled()
        assert explorer._hessian_button.isEnabled()
        assert explorer._open_modes_button.isEnabled()
        assert not explorer._mark_stopping_site_button.isEnabled()
        assert explorer._mark_stopping_site_button.toolTip() == (
            "Its Hessian finds 1 unstable mode: it cannot be marked as a stopping site."
        )
        assert not explorer._nudge_off_ridge_button.isEnabled()
        assert explorer._nudge_off_ridge_button.toolTip() == (
            "Needs a current Hessian with its mode file and 2 or more unstable muon modes."
        )
        explorer._open_modes_button.click()
        assert modes == ["ts-saddle"]

        # Row 2: relaxed, no unstable mode — Mark as stopping site enabled
        explorer._saved_table.selectRow(2)
        qapp.processEvents()
        assert explorer._mark_stopping_site_button.isEnabled()
        assert explorer._mark_stopping_site_button.toolTip() == (
            "Its Hessian finds no unstable mode; reclassify it as a stopping site."
        )
        assert not explorer._nudge_off_ridge_button.isEnabled()
        explorer._mark_stopping_site_button.click()
        assert marked == ["ts-min"]

        # Row 3: relaxed >= 2 imag higher-order saddle (ridge) — Mark disabled, Nudge enabled
        explorer._saved_table.selectRow(3)
        qapp.processEvents()
        assert explorer._nudge_off_ridge_button.isEnabled()
        assert explorer._open_modes_button.isEnabled()
        assert not explorer._mark_stopping_site_button.isEnabled()
        assert "ridge" in explorer._mark_stopping_site_button.toolTip().lower()
        explorer._nudge_off_ridge_button.click()
        assert nudged == ["ts-ridge"]

        # Relaxed TS without a Hessian verdict yet remains eligible for Mark as stopping site.
        explorer.set_saved_transition_states(
            [
                SavedTransitionStateRow(
                    site_id="ts-relaxed-no-hessian",
                    label="4c · TS 5",
                    locus="0D point (2/m)",
                    relaxation="relaxed (2×2×2)",
                    is_relaxed=True,
                    has_completed_hessian=False,
                )
            ],
            selected_site_id="ts-relaxed-no-hessian",
        )
        qapp.processEvents()
        assert explorer._mark_stopping_site_button.isEnabled()

    @pytest.mark.parametrize("key", [Qt.Key.Key_Delete, Qt.Key.Key_Backspace])
    def test_saved_table_delete_and_backspace_require_confirmation(
        self, explorer, qapp, monkeypatch: pytest.MonkeyPatch, key: Qt.Key
    ) -> None:
        explorer.set_saved_transition_states(_sample_saved_rows())
        explorer._saved_table.selectRow(1)
        open_and_take_focus(explorer)
        explorer._saved_table.setFocus()
        qapp.processEvents()

        removed: list[str] = []
        explorer.remove_transition_state_requested.connect(removed.append)

        prompts: list[tuple[Any, ...]] = []
        answer = False

        def fake_confirm(*args, **kwargs) -> bool:
            prompts.append((args, kwargs))
            return answer

        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", fake_confirm)

        # Declining confirmation emits nothing.
        QTest.keyClick(explorer._saved_table, key)
        qapp.processEvents()
        assert len(prompts) == 1
        assert removed == []

        # Accepting confirmation emits remove_transition_state_requested with site_id.
        answer = True
        QTest.keyClick(explorer._saved_table, key)
        qapp.processEvents()
        assert len(prompts) == 2
        assert removed == ["ts-saddle"]

    def test_remove_button_confirms_and_backspace_in_line_edit_does_not_remove(
        self, explorer, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        host = _cubic_host()
        explorer.set_hops(
            [
                ExplorerHopOption(
                    key="hop-1",
                    label="site 1 → site 1",
                    start_fractional=(0.5, 0.25, 0.25),
                    end_fractional=(0.5, 0.75, 0.25),
                    structure=host,
                    candidates=(_all_dimension_candidates()[3],),
                )
            ]
        )
        explorer.set_saved_transition_states(_sample_saved_rows())
        explorer._saved_table.selectRow(0)
        qapp.processEvents()

        removed: list[str] = []
        explorer.remove_transition_state_requested.connect(removed.append)
        monkeypatch.setattr(
            workflow_table_utils, "confirm_destructive", lambda *_args, **_kwargs: True
        )

        # Pressing Backspace inside a fractional DecimalLineEdit must NOT trigger saved-TS removal!
        open_and_take_focus(explorer)
        explorer._frac_edits[0].setFocus()
        qapp.processEvents()
        QTest.keyClick(explorer._frac_edits[0], Qt.Key.Key_Backspace)
        qapp.processEvents()
        assert removed == []

        # Clicking Remove button DOES confirm and emit removal.
        explorer._remove_ts_button.click()
        assert removed == ["ts-unrelaxed"]

    def test_boundary_crossing_hop_1d_edit_saved_selection_and_clear(self, explorer, qapp) -> None:
        host = _cubic_host(5.0)
        cand_1d = make_transition_state_candidate(
            dim=1,
            frac=(0.0, 0.5, 0.25),
            start=(-0.15, 0.5, 0.25),
            end=(0.15, 0.5, 0.25),
            wyckoff="4e",
            sym="mm2",
        )
        explorer.set_hops(
            [
                ExplorerHopOption(
                    key="hop-pbc",
                    label="site 1 → site 1 · across boundary",
                    start_fractional=(0.85, 0.5, 0.25),
                    end_fractional=(0.15, 0.5, 0.25),
                    structure=host,
                    candidates=(cand_1d,),
                )
            ]
        )
        qapp.processEvents()

        initial_actors = list(explorer.viewer._pyvista_point_overlay_actors)
        assert len(initial_actors) == 2

        # Edit offset u directly via DecimalLineEdit (moves along z axis in place).
        explorer._u_edit.setValue(0.5)
        explorer._u_edit.editingFinished.emit()
        qapp.processEvents()

        assert explorer.viewer._pyvista_point_overlay_actors == initial_actors
        state = explorer.active_candidate_state()
        assert state is not None
        assert state.cartesian_position_ang == pytest.approx((0.0, 2.5, 1.75), abs=1e-4)
        assert state.locus_coordinates_ang == pytest.approx((0.5,), abs=1e-4)

        # Refreshing saved transition states preserves selected site_id.
        rows = _sample_saved_rows()
        explorer.set_saved_transition_states(rows, selected_site_id="ts-min")
        assert explorer.selected_saved_site_id() == "ts-min"
        explorer.set_saved_transition_states(rows)
        assert explorer.selected_saved_site_id() == "ts-min"

        # clear() resets everything cleanly, including clearing the 3D viewer.
        explorer.clear()
        qapp.processEvents()
        assert explorer.selected_hop_key() == ""
        assert explorer.active_candidate_state() is None
        assert explorer.selected_saved_site_id() == ""
        assert not explorer.viewer.has_structure()
        assert explorer.viewer._point_overlay_specs == []
        assert explorer.viewer._line_overlay_specs == []
        assert explorer.viewer._isosurface_specs == []
        assert explorer._candidates_empty_label.isVisible()
        assert explorer._saved_empty_label.isVisible()

    def test_uep_profile_and_snap_run_off_gui_thread_and_discard_stale_results(
        self, explorer, qapp
    ) -> None:
        host = _cubic_host(5.0)
        plane_cand = make_transition_state_candidate(
            dim=2,
            frac=(0.5, 0.5, 0.45),
            start=(0.5, 0.25, 0.25),
            end=(0.5, 0.75, 0.25),
            wyckoff="8j",
            sym="m",
        )
        worker_threads: list[threading.Thread] = []
        release_snap = threading.Event()
        entered_snap = threading.Event()
        gate_snap = False

        class _GatedUepField(_AnalyticUepField):
            def potential(self, points: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                worker_threads.append(threading.current_thread())
                if gate_snap:
                    entered_snap.set()
                    release_snap.wait(timeout=2.0)
                return super().potential(points)

        uep_field: Any = _GatedUepField(
            np.diag([5.0, 5.0, 5.0]),
            lambda r: -((r[1] - 2.5) ** 2) + (r[0] - 2.5) ** 2 + (r[2] - 1.5) ** 2,
        )
        explorer.set_hops(
            [
                ExplorerHopOption(
                    key="hop-async",
                    label="site 1 → site 1",
                    start_fractional=(0.5, 0.25, 0.25),
                    end_fractional=(0.5, 0.75, 0.25),
                    structure=host,
                    candidates=(plane_cand,),
                    uep_field=uep_field,
                )
            ]
        )
        assert pump_until(
            lambda: not explorer.is_uep_busy() and explorer.profile_plot.uep_axes is not None
        )
        assert worker_threads
        assert all(thread is not threading.main_thread() for thread in worker_threads)

        # Burst slider moves coalesce via debounce and keep clearance/3D updates synchronous.
        worker_threads.clear()
        for val in (100, 200, 300, 400):
            explorer._u_slider.setValue(val)
        assert explorer.active_candidate_state().cartesian_position_ang[0] == pytest.approx(
            2.9, abs=1e-4
        )
        assert pump_until(lambda: not explorer.is_uep_busy())
        assert worker_threads
        assert all(thread is not threading.main_thread() for thread in worker_threads)

        # Start a gated Snap to UEP -> button becomes busy & disabled -> move slider to supersede it!
        gate_snap = True
        explorer._snap_uep_button.click()
        assert explorer._snap_uep_button.text() == "Snapping to UEP…"
        assert not explorer._snap_uep_button.isEnabled()
        assert entered_snap.wait(timeout=2.0)

        # Supersede the in-flight snap with a manual slider move; button resets immediately.
        explorer._u_slider.setValue(-250)
        assert explorer._snap_uep_button.text() == "Snap to UEP"
        assert explorer._snap_uep_button.isEnabled()
        expected_x = explorer.active_candidate_state().cartesian_position_ang[0]

        # Release the stale snap worker -> its obsolete result must be discarded!
        gate_snap = False
        release_snap.set()
        assert pump_until(lambda: not explorer.is_uep_busy())
        assert explorer.active_candidate_state().cartesian_position_ang[0] == pytest.approx(
            expected_x, abs=1e-4
        )

    def test_a_hop_the_uep_is_not_offered_for_shows_none_of_it(self, explorer, qapp) -> None:
        """A muonium hop or an unregistered cell: no readout, snap, profile curve or worker,
        and a late reply for the hop shown before is dropped."""

        host = _cubic_host(5.0)
        plane_cand = make_transition_state_candidate(
            dim=2,
            frac=(0.5, 0.5, 0.45),
            start=(0.5, 0.25, 0.25),
            end=(0.5, 0.75, 0.25),
            wyckoff="8j",
            sym="m",
        )
        calls: list[int] = []
        hold = threading.Event()
        hold.set()

        class _CountingUepField(_AnalyticUepField):
            def potential(self, points: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                calls.append(1)
                hold.wait(timeout=2.0)
                return super().potential(points)

        field: Any = _CountingUepField(
            np.diag([5.0, 5.0, 5.0]),
            lambda r: -((r[1] - 2.5) ** 2) + (r[0] - 2.5) ** 2 + (r[2] - 1.5) ** 2,
        )

        def _hop(key: str, reason: str = "") -> ExplorerHopOption:
            return ExplorerHopOption(
                key=key,
                label=key,
                start_fractional=(0.5, 0.25, 0.25),
                end_fractional=(0.5, 0.75, 0.25),
                structure=host,
                candidates=(plane_cand,),
                uep_unavailable=reason,
            )

        # The positive-muon hop takes the default field; the muonium hop has none of it.
        explorer.set_hops(
            [_hop("hop-plus"), _hop("hop-mu", UEP_MUONIUM_REASON)],
            selected_key="hop-mu",
            uep_field=field,
        )
        qapp.processEvents()
        assert explorer._uep_field is None
        assert not explorer.is_uep_busy()
        assert calls == []
        assert not explorer._snap_uep_button.isEnabled()
        assert explorer._snap_uep_button.toolTip() == UEP_MUONIUM_REASON
        assert explorer.profile_plot.uep_axes is None
        assert "UEP" not in explorer._metrics_label.text()
        assert unnamed_controls(explorer, buddy_addresses(explorer)) == []

        # Discovery answering for the muonium hop neither sets nor clears the default field.
        explorer.set_hop_candidates("hop-mu", (plane_cand,), uep_field=None, update_uep_field=True)
        assert explorer._uep_field is None
        assert calls == []

        explorer._hop_combo.setCurrentIndex(0)
        assert pump_until(
            lambda: not explorer.is_uep_busy() and explorer.profile_plot.uep_axes is not None
        )
        assert explorer._uep_field is field
        assert explorer._snap_uep_button.isEnabled()
        assert "UEP (frozen host)" in explorer._metrics_label.text()

        # A profile still being worked out for this hop when the muonium hop is chosen.
        hold.clear()
        calls.clear()
        try:
            explorer._u_slider.setValue(150)
            assert pump_until(lambda: bool(calls))
            explorer._hop_combo.setCurrentIndex(1)
        finally:
            hold.set()
        assert pump_until(lambda: not explorer.is_uep_busy())
        qapp.processEvents()
        assert explorer.profile_plot.uep_axes is None
        assert "UEP" not in explorer._metrics_label.text()
        assert not explorer._snap_uep_button.isEnabled()

        # A cell the UEP source is not registered to says so instead.
        explorer.set_hops(
            [_hop("hop-plus"), _hop("hop-cell", UEP_UNREGISTERED_REASON)],
            selected_key="hop-cell",
            uep_field=field,
        )
        qapp.processEvents()
        assert explorer._uep_field is None
        assert explorer._snap_uep_button.toolTip() == UEP_UNREGISTERED_REASON
        assert explorer.profile_plot.uep_axes is None

    def test_oblique_plane_fractional_edit_does_not_jump_again_on_commit(
        self, explorer, qapp
    ) -> None:
        host = _cubic_host(5.0)
        # Oblique 2D mirror plane x + y = 1.0 (normal (1, 1, 0)/sqrt(2)) through (0.5, 0.5, 0.25).
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        oblique_locus = SymmetryLocus(
            dimension=2,
            fractional_position=(0.5, 0.5, 0.25),
            cartesian_position_ang=(2.5, 2.5, 1.25),
            distance_ang=0.0,
            basis_cartesian=np.array([[inv_sqrt2, -inv_sqrt2, 0.0], [0.0, 0.0, 1.0]], dtype=float),
            constraint_normals_cartesian=np.array([[inv_sqrt2, inv_sqrt2, 0.0]], dtype=float),
            operation_count=2,
        )
        oblique_cand = TransitionStateCandidate(
            start_fractional=(0.25, 0.25, 0.25),
            end_fractional=(0.75, 0.75, 0.25),
            fractional_position=(0.5, 0.5, 0.25),
            unwrapped_fractional_position=(0.5, 0.5, 0.25),
            cartesian_position_ang=(2.5, 2.5, 1.25),
            locus=oblique_locus,
            locus_dimension=2,
            symmetry_constraint_count=1,
            stabilizer_order=2,
            exchanges_endpoints=True,
            wyckoff_label="8j",
            site_symmetry_symbol="m",
            clearance_ang=1.5,
            path_length_ang=3.5,
            reaction_coordinate=0.5,
            lateral_offset_ang=0.0,
            source="symmetry_locus",
        )
        explorer.set_hops(
            [
                ExplorerHopOption(
                    key="hop-oblique",
                    label="oblique mirror",
                    start_fractional=(0.25, 0.25, 0.25),
                    end_fractional=(0.75, 0.75, 0.25),
                    structure=host,
                    candidates=(oblique_cand,),
                )
            ]
        )
        open_and_take_focus(explorer)
        explorer._frac_edits[0].setFocus()
        qapp.processEvents()

        # Typing x=0.7 projects (0.7, 0.5, 0.25) onto x+y=1 -> (0.6, 0.4, 0.25).
        explorer._frac_edits[0].setText("0.7")
        qapp.processEvents()
        preview_pos = explorer.active_candidate_state().unwrapped_fractional_position
        assert preview_pos == pytest.approx((0.6, 0.4, 0.25), abs=1e-5)

        # Pressing Enter / committing MUST NOT project the mixed (0.7, 0.4, 0.25) a second time!
        explorer._frac_edits[0].editingFinished.emit()
        qapp.processEvents()
        committed_pos = explorer.active_candidate_state().unwrapped_fractional_position
        assert committed_pos == pytest.approx((0.6, 0.4, 0.25), abs=1e-5)
        assert explorer._frac_edits[0].value() == pytest.approx(0.6, abs=1e-5)
        assert explorer._frac_edits[1].value() == pytest.approx(0.4, abs=1e-5)

    def test_switching_candidate_dimensions_discards_stale_focused_edit(
        self, explorer, qapp
    ) -> None:
        host = _cubic_host(5.0)
        explorer.set_hops(
            [
                ExplorerHopOption(
                    key="hop-switch",
                    label="switch dim",
                    start_fractional=(0.5, 0.25, 0.25),
                    end_fractional=(0.5, 0.75, 0.25),
                    structure=host,
                    candidates=_all_dimension_candidates(),
                )
            ]
        )
        explorer._candidates_table.selectRow(1)  # 1D line
        open_and_take_focus(explorer)
        explorer._u_edit.setFocus()
        explorer._u_edit.setText("0.6")
        qapp.processEvents()
        assert explorer._u_edit.hasFocus()

        # Switching from focused 1D offset edit to 0D fixed point must discard stale focusOut edit.
        explorer._candidates_table.selectRow(0)
        qapp.processEvents()
        state = explorer.active_candidate_state()
        assert state is not None
        assert state.candidate.locus_dimension == 0
        assert state.fractional_position == pytest.approx((0.5, 0.5, 0.25), abs=1e-6)
        assert not explorer._u_edit.isVisible()
        assert not explorer._u_edit.hasFocus()


class TestTransitionStateExplorerProfileAndStatePersistence:
    def test_updating_defaults_preserves_active_hop_overrides(self, explorer, qapp) -> None:
        host_override = _cubic_host(6.5)
        host_default = _cubic_host(5.0)
        host_new_default = _cubic_host(4.2)
        uep_override: Any = _AnalyticUepField(np.diag([6.5, 6.5, 6.5]), lambda r: float(r[1]))
        uep_new_default: Any = _AnalyticUepField(np.diag([4.2, 4.2, 4.2]), lambda r: float(r[0]))

        explorer.set_hops(
            [
                ExplorerHopOption(
                    key="hop-override",
                    label="override hop",
                    start_fractional=(0.5, 0.25, 0.25),
                    end_fractional=(0.5, 0.75, 0.25),
                    structure=host_override,
                    candidates=(
                        make_transition_state_candidate(dim=2, a=6.5, wyckoff="8j", sym="m"),
                    ),
                    uep_field=uep_override,
                ),
                ExplorerHopOption(
                    key="hop-default",
                    label="default hop",
                    start_fractional=(0.5, 0.25, 0.25),
                    end_fractional=(0.5, 0.75, 0.25),
                    structure=None,
                    candidates=(),
                    uep_field=None,
                ),
            ],
            selected_key="hop-override",
            structure=host_default,
        )
        assert pump_until(lambda: not explorer.is_uep_busy())

        # Updating defaults while active hop has explicit overrides must preserve those overrides!
        explorer.set_structure(host_new_default)
        explorer.set_uep_field(uep_new_default)
        qapp.processEvents()
        assert explorer._structure is host_override
        assert explorer.viewer._structure is host_override
        assert explorer._uep_field is uep_override

        # Switching to the hop without overrides picks up the updated defaults.
        explorer._hop_combo.setCurrentIndex(1)
        assert pump_until(lambda: not explorer.is_uep_busy())
        assert explorer._structure is host_new_default
        assert explorer.viewer._structure is host_new_default
        assert explorer._uep_field is uep_new_default

    def test_direct_hop_reunwraps_endpoints_when_lattice_arrives_later(
        self, explorer, qapp
    ) -> None:
        # Hop arrives BEFORE structure is set.
        explorer.set_hops(
            [
                ExplorerHopOption(
                    key="hop-late-lattice",
                    label="late lattice hop",
                    start_fractional=(0.9, 0.5, 0.5),
                    end_fractional=(0.1, 0.5, 0.5),
                    structure=None,
                    candidates=(),
                )
            ]
        )
        qapp.processEvents()

        host = _cubic_host(5.0)
        explorer.set_structure(host)
        qapp.processEvents()

        # Unwrapped endpoint must be (1.1, 0.5, 0.5) -> Cartesian (5.5, 2.5, 2.5) in both 3D & plot!
        assert np.allclose(explorer._active_end_frac, (1.1, 0.5, 0.5))
        sphere_positions = explorer.viewer._point_overlay_specs[0].positions
        assert sphere_positions[0] == pytest.approx([4.5, 2.5, 2.5], abs=1e-6)
        assert sphere_positions[1] == pytest.approx([5.5, 2.5, 2.5], abs=1e-6)
        assert explorer.profile_plot._clearance_profile is not None
        assert explorer.profile_plot._clearance_profile.distances_ang[-1] == pytest.approx(
            1.0, abs=1e-6
        )

    def test_save_preserves_uep_value_while_profile_in_flight_and_after_commit(
        self, explorer, qapp
    ) -> None:
        host = _cubic_host(5.0)
        plane_cand = make_transition_state_candidate(
            dim=2, frac=(0.5, 0.5, 0.30), wyckoff="8j", sym="m"
        )
        release_profile = threading.Event()

        class _SlowProfileUepField(_AnalyticUepField):
            def potential(self, points: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                pts = np.asarray(points, dtype=float).reshape(-1, 3)
                # Only block the 51-point profile evaluation; 1-point save evaluation stays instant.
                if len(pts) > 1:
                    release_profile.wait(timeout=2.0)
                return super().potential(pts)

        uep_field: Any = _SlowProfileUepField(
            np.diag([5.0, 5.0, 5.0]),
            lambda r: 0.25 + 0.1 * (r[0] - 2.5) ** 2,
        )
        explorer.set_hops(
            [
                ExplorerHopOption(
                    key="hop-save-uep",
                    label="save uep",
                    start_fractional=(0.5, 0.25, 0.25),
                    end_fractional=(0.5, 0.75, 0.25),
                    structure=host,
                    candidates=(plane_cand,),
                    uep_field=uep_field,
                )
            ]
        )
        qapp.processEvents()

        # Save immediately while the 51-point UEP profile worker is still blocked!
        saved: list[TransitionStateSavePayload] = []
        explorer.save_transition_state_requested.connect(saved.append)
        explorer._save_ts_button.click()
        assert len(saved) == 1
        assert saved[0].uep_potential_ev == pytest.approx(0.25, abs=1e-6)

        release_profile.set()
        assert pump_until(lambda: not explorer.is_uep_busy())

        # No-op editingFinished preserves cached uep_potential_ev.
        explorer._frac_edits[0].editingFinished.emit()
        qapp.processEvents()
        assert explorer.active_candidate_state().uep_potential_ev == pytest.approx(0.25, abs=1e-6)

    def test_uep_worker_failure_clears_busy_state_and_bounds_concurrent_snaps(
        self, explorer, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        host = _cubic_host(5.0)
        plane_cand = make_transition_state_candidate(
            dim=2, frac=(0.5, 0.5, 0.40), wyckoff="8j", sym="m"
        )

        # 1. Unexpected worker error must still clear busy flags and re-enable Snap to UEP.
        class _FailingUepField(_AnalyticUepField):
            def potential(self, points: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                raise RuntimeError("synthetic UEP failure")

        explorer.set_hops(
            [
                ExplorerHopOption(
                    key="hop-fail",
                    label="fail uep",
                    start_fractional=(0.5, 0.25, 0.25),
                    end_fractional=(0.5, 0.75, 0.25),
                    structure=host,
                    candidates=(plane_cand,),
                    uep_field=_FailingUepField(np.diag([5.0, 5.0, 5.0]), lambda r: 0.0),
                )
            ]
        )
        assert pump_until(lambda: not explorer.is_uep_busy())

        explorer._snap_uep_button.click()
        assert pump_until(lambda: not explorer.is_uep_busy())
        assert explorer._snap_uep_button.isEnabled()
        assert explorer._snap_uep_button.text() == "Snap to UEP"

        # 2. Repeated cancel + snap bursts bound concurrent snap workers to 1 and hold zero Qt refs.
        lock = threading.Lock()
        active_snaps = 0
        max_concurrent_snaps = 0
        first_entered = threading.Event()
        release_first = threading.Event()
        thread_args_seen: list[tuple[Any, ...]] = []
        real_thread = threading.Thread

        def _recording_thread(*args, **kwargs):
            thread_args_seen.append((kwargs.get("target"), kwargs.get("args", ())))
            return real_thread(*args, **kwargs)

        monkeypatch.setattr(threading, "Thread", _recording_thread)

        class _CountingSnapUepField(_AnalyticUepField):
            def potential(self, points: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                nonlocal active_snaps, max_concurrent_snaps
                if threading.current_thread().name == "mufinder-ts-uep-snap":
                    with lock:
                        active_snaps += 1
                        max_concurrent_snaps = max(max_concurrent_snaps, active_snaps)
                    try:
                        if not first_entered.is_set():
                            first_entered.set()
                            release_first.wait(timeout=2.0)
                        return super().potential(points)
                    finally:
                        with lock:
                            active_snaps -= 1
                return super().potential(points)

        explorer.set_hops(
            [
                ExplorerHopOption(
                    key="hop-bound",
                    label="bound snaps",
                    start_fractional=(0.5, 0.25, 0.25),
                    end_fractional=(0.5, 0.75, 0.25),
                    structure=host,
                    candidates=(plane_cand,),
                    uep_field=_CountingSnapUepField(
                        np.diag([5.0, 5.0, 5.0]),
                        lambda r: -((r[1] - 2.5) ** 2) + (r[0] - 2.5) ** 2 + (r[2] - 1.5) ** 2,
                    ),
                )
            ]
        )
        assert pump_until(lambda: not explorer.is_uep_busy())

        # Snap 1 starts and blocks; slider cancels it; Snap 2 queues behind it; slider cancels Snap 2;
        # Snap 3 replaces pending Snap 2 -> still only ONE worker in flight!
        explorer._snap_uep_button.click()
        assert first_entered.wait(timeout=2.0)
        explorer._u_slider.setValue(200)
        explorer._snap_uep_button.click()
        explorer._u_slider.setValue(-200)
        explorer._snap_uep_button.click()
        qapp.processEvents()
        assert max_concurrent_snaps == 1

        release_first.set()
        assert pump_until(lambda: not explorer.is_uep_busy())
        assert max_concurrent_snaps == 1
        assert explorer.active_candidate_state().cartesian_position_ang == pytest.approx(
            (2.5, 2.5, 1.5), abs=0.05
        )

        # Confirm NO worker thread ever received a Qt widget or bound method of the widget!
        for target, t_args in thread_args_seen:
            assert getattr(target, "__self__", None) is None
            for arg in t_args:
                assert not isinstance(arg, QWidget)

    def test_reopening_explorer_keeps_3d_viewer_usable_and_plot_precedes_listener(
        self, explorer, qapp
    ) -> None:
        host = _cubic_host(5.0)
        uep_field: Any = _AnalyticUepField(
            np.diag([5.0, 5.0, 5.0]),
            lambda r: (r[0] - 2.5) ** 2 + (r[2] - 1.5) ** 2,
        )
        explorer.set_hops(
            [
                ExplorerHopOption(
                    key="hop-reopen",
                    label="reopen hop",
                    start_fractional=(0.5, 0.25, 0.25),
                    end_fractional=(0.5, 0.75, 0.25),
                    structure=host,
                    candidates=(_all_dimension_candidates()[2],),
                )
            ]
        )
        qapp.processEvents()

        # Closing and reopening the same widget keeps the 3D viewer alive and interactive.
        explorer.close()
        qapp.processEvents()
        assert not explorer.viewer._shutting_down

        explorer.show()
        qapp.processEvents()
        assert explorer.viewer.has_structure()
        actors_after_reopen = list(explorer.viewer._pyvista_point_overlay_actors)
        assert len(actors_after_reopen) == 2
        explorer._u_slider.setValue(350)
        qapp.processEvents()
        assert explorer.viewer._pyvista_point_overlay_actors == actors_after_reopen

        # Synchronous listener clearing UEP on candidate_state_changed must NOT be overwritten by the
        # completing profile plot!
        cleared = False

        def _clear_uep_on_resolved(state: ExplorerCandidateState) -> None:
            nonlocal cleared
            if not cleared and state.uep_potential_ev is not None:
                cleared = True
                explorer.set_uep_field(None)

        explorer.candidate_state_changed.connect(_clear_uep_on_resolved)
        explorer.set_uep_field(uep_field)
        assert pump_until(lambda: cleared and not explorer.is_uep_busy())
        assert explorer.profile_plot.uep_axes is None

    @pytest.mark.parametrize("size", [(1160, 776), (1280, 960)])
    def test_plot_popout_button_does_not_overlap_twin_uep_axis(
        self, qapp, size: tuple[int, int]
    ) -> None:
        apply_theme(qapp, THEME_LIGHT)
        widget = TransitionStateExplorerWidget()
        try:
            host = _cubic_host(5.0)
            uep_field: Any = _AnalyticUepField(
                np.diag([5.0, 5.0, 5.0]),
                lambda r: 0.3 * np.sin(r[1]) ** 2 + 0.1 * (r[0] - 2.5) ** 2,
            )
            widget.set_hops(
                [
                    ExplorerHopOption(
                        key="hop-popout-clear",
                        label="4c · site 1 → 4c · site 1 · along c (1.48 Å)",
                        start_fractional=(0.5, 0.25, 0.25),
                        end_fractional=(0.5, 0.75, 0.25),
                        structure=host,
                        candidates=(_all_dimension_candidates()[2],),
                        uep_field=uep_field,
                    )
                ]
            )
            widget.set_saved_transition_states(_sample_saved_rows())
            widget.resize(*size)
            widget.show()
            assert pump_until(lambda: not widget.is_uep_busy())
            widget.profile_plot.canvas.draw()
            qapp.processEvents()

            frame = widget.profile_plot.frame
            canvas = widget.profile_plot.canvas
            uep_axes = widget.profile_plot.uep_axes
            assert uep_axes is not None
            renderer = canvas.get_renderer()
            dpr = canvas.devicePixelRatioF() or 1.0
            canvas_h = canvas.height()
            overlay_rect = frame._overlay.geometry()

            # Check that the right-hand twin y-axis label and every visible right tick label sit
            # strictly clear of PlotFrame's top-right pop-out overlay rectangle. A tick beyond
            # the axis limits has a label too, which is not drawn.
            low, high = uep_axes.get_ylim()
            artists_to_check = [
                uep_axes.yaxis.label,
                *(
                    tick
                    for tick in uep_axes.get_yticklabels()
                    if tick.get_text().strip() and low <= tick.get_position()[1] <= high
                ),
            ]
            for artist in artists_to_check:
                bbox = artist.get_window_extent(renderer=renderer)
                if bbox.width <= 0 or bbox.height <= 0:
                    continue
                left_px = bbox.x0 / dpr
                right_px = bbox.x1 / dpr
                top_px = canvas_h - (bbox.y1 / dpr)
                bottom_px = canvas_h - (bbox.y0 / dpr)
                overlaps_x = right_px > overlay_rect.left() and left_px < overlay_rect.right()
                overlaps_y = bottom_px > overlay_rect.top() and top_px < overlay_rect.bottom()
                assert not (overlaps_x and overlaps_y), (
                    f"Artist {artist.get_text()!r} bbox ({left_px:.1f},{top_px:.1f})-({right_px:.1f},{bottom_px:.1f}) "
                    f"overlaps pop-out overlay {overlay_rect}"
                )
        finally:
            widget.shutdown()
            widget.close()
            apply_theme(qapp, THEME_LIGHT)

    def test_profile_preserves_displayed_via_image_without_periodic_folding(
        self, explorer, qapp
    ) -> None:
        host = _cubic_host(5.0)
        start = (0.0, 0.0, 0.0)
        end = (0.0, 0.0, 0.5)
        via_unfolded = (0.0, 0.0, 0.95)

        folded = hop_clearance_profile(host, start, end, via_fractional=via_unfolded, n_points=11)
        preserved = hop_clearance_profile(
            host, start, end, via_fractional=via_unfolded, n_points=11, preserve_via_image=True
        )
        # Without preserve_via_image, z=0.95 folds to -0.05 (shorter path: 0.25 + 2.75 = 3.0 Å).
        # With preserve_via_image=True, path goes 0 -> 0.95 -> 0.5 (4.75 + 2.25 = 7.0 Å).
        assert folded.distances_ang[-1] == pytest.approx(3.0, abs=1e-6)
        assert preserved.distances_ang[-1] == pytest.approx(7.0, abs=1e-6)

        uep_field: Any = _AnalyticUepField(np.diag([5.0, 5.0, 5.0]), lambda r: float(r[2]))
        uep_preserved = hop_uep_profile(
            uep_field,
            start,
            end,
            lattice_vectors=host.lattice_vectors,
            via_fractional=via_unfolded,
            n_points=11,
            preserve_via_image=True,
        )
        assert uep_preserved.distances_ang[-1] == pytest.approx(7.0, abs=1e-6)

        # Explorer passes preserve_via_image=True so plotted profile matches displayed 3D marker.
        cand = make_transition_state_candidate(
            dim=3, frac=via_unfolded, start=start, end=end, wyckoff="", sym=None
        )
        explorer.set_hops(
            [
                ExplorerHopOption(
                    key="hop-via",
                    label="via image",
                    start_fractional=start,
                    end_fractional=end,
                    structure=host,
                    candidates=(cand,),
                )
            ]
        )
        qapp.processEvents()
        assert explorer.profile_plot._clearance_profile is not None
        assert explorer.profile_plot._clearance_profile.distances_ang[-1] == pytest.approx(
            7.0, abs=1e-6
        )

    def test_3d_fractional_edit_preserves_explicit_periodic_image_on_other_axes(
        self, explorer, qapp
    ) -> None:
        host = _cubic_host(5.0)
        explorer.set_hops(
            [
                ExplorerHopOption(
                    key="hop-3d",
                    label="site 1 → site 1",
                    start_fractional=(0.5, 0.25, 0.25),
                    end_fractional=(0.5, 0.75, 0.25),
                    structure=host,
                    candidates=(_all_dimension_candidates()[3],),
                )
            ]
        )
        qapp.processEvents()

        explorer._frac_edits[0].setValue(1.8)
        explorer._frac_edits[0].editingFinished.emit()
        qapp.processEvents()
        assert explorer._frac_edits[0].value() == pytest.approx(1.8, abs=1e-5)

        # Editing z must preserve x = 1.8 instead of wrapping x back to 0.8!
        explorer._frac_edits[2].setValue(0.4)
        explorer._frac_edits[2].editingFinished.emit()
        qapp.processEvents()

        state = explorer.active_candidate_state()
        assert state is not None
        assert state.unwrapped_fractional_position[0] == pytest.approx(1.8, abs=1e-5)
        assert state.unwrapped_fractional_position[2] == pytest.approx(0.4, abs=1e-5)
        assert state.fractional_position[0] == pytest.approx(0.8, abs=1e-5)
        assert explorer._frac_edits[0].value() == pytest.approx(1.8, abs=1e-5)

    def test_per_hop_structure_and_uep_overrides_do_not_leak_and_direct_hop_refreshes(
        self, explorer, qapp
    ) -> None:
        host_default = _cubic_host(5.0)
        host_override = _cubic_host(6.5)
        uep_override: Any = _AnalyticUepField(np.diag([6.5, 6.5, 6.5]), lambda r: float(r[1]))
        uep_default: Any = _AnalyticUepField(np.diag([5.0, 5.0, 5.0]), lambda r: float(r[0]))

        hops = [
            ExplorerHopOption(
                key="hop-override",
                label="override hop",
                start_fractional=(0.5, 0.25, 0.25),
                end_fractional=(0.5, 0.75, 0.25),
                structure=host_override,
                candidates=(make_transition_state_candidate(dim=2, a=6.5, wyckoff="8j", sym="m"),),
                uep_field=uep_override,
            ),
            ExplorerHopOption(
                key="hop-default-empty",
                label="default empty hop",
                start_fractional=(0.5, 0.25, 0.25),
                end_fractional=(0.5, 0.75, 0.25),
                structure=None,
                candidates=(),
                uep_field=None,
            ),
        ]
        explorer.set_hops(
            hops,
            selected_key="hop-override",
            structure=host_default,
            uep_field=None,
            update_uep_field=True,
        )
        assert pump_until(lambda: not explorer.is_uep_busy())
        assert explorer.viewer._structure is host_override
        assert explorer.profile_plot.uep_axes is not None

        # Switch to hop without overrides -> restores host_default, syncs 3D viewer, and clears uep_override!
        explorer._hop_combo.setCurrentIndex(1)
        qapp.processEvents()
        assert explorer.viewer._structure is host_default
        assert explorer._uep_field is None
        assert explorer.profile_plot.uep_axes is None

        # Calling set_uep_field on an empty-candidate direct hop refreshes its plot with UEP & clears cleanly.
        explorer.set_uep_field(uep_default)
        assert pump_until(
            lambda: not explorer.is_uep_busy() and explorer.profile_plot.uep_axes is not None
        )
        assert explorer.profile_plot.uep_axes is not None

        explorer.set_uep_field(None)
        qapp.processEvents()
        assert explorer.profile_plot.uep_axes is None

    def test_inactive_candidate_metrics_restore_and_saved_tooltips_clear_on_reuse(
        self, explorer, qapp
    ) -> None:
        host = _cubic_host(5.0)
        explorer.set_hops(
            [
                ExplorerHopOption(
                    key="hop-metrics",
                    label="site 1 → site 1",
                    start_fractional=(0.5, 0.25, 0.25),
                    end_fractional=(0.5, 0.75, 0.25),
                    structure=host,
                    candidates=_all_dimension_candidates(),
                )
            ]
        )
        qapp.processEvents()

        # Record initial clearance/angle of row 2, select it, move slider to alter them, then switch away.
        initial_row2 = (
            explorer._candidates_table.item(2, 2).text(),
            explorer._candidates_table.item(2, 3).text(),
        )
        explorer._candidates_table.selectRow(2)
        qapp.processEvents()
        explorer._u_slider.setValue(900)
        qapp.processEvents()
        moved_row2 = (
            explorer._candidates_table.item(2, 2).text(),
            explorer._candidates_table.item(2, 3).text(),
        )
        assert moved_row2 != initial_row2

        explorer._candidates_table.selectRow(0)
        qapp.processEvents()
        restored_row2 = (
            explorer._candidates_table.item(2, 2).text(),
            explorer._candidates_table.item(2, 3).text(),
        )
        assert restored_row2 == initial_row2

        # Saved-row tooltips clear when cells are reused by a row without a tooltip.
        explorer.set_saved_transition_states(
            [
                SavedTransitionStateRow(
                    site_id="ts-a",
                    label="8j · TS 1",
                    locus="2D plane (m)",
                    tooltip="Stale provenance tooltip",
                )
            ]
        )
        assert explorer._saved_table.item(0, 0).toolTip() == "Stale provenance tooltip"

        explorer.set_saved_transition_states(
            [
                SavedTransitionStateRow(
                    site_id="ts-b",
                    label="4c · TS 2",
                    locus="0D point (2/m)",
                    tooltip="",
                )
            ]
        )
        for col in range(explorer._saved_table.columnCount()):
            assert explorer._saved_table.item(0, col).toolTip() == ""

    def test_unwrapped_hop_endpoints_shared_helper_handles_face_roundoff_and_pbc(self) -> None:
        lattice = np.diag([5.0, 5.0, 5.0])
        f_start, f_end = unwrapped_hop_endpoints(
            (-1e-16, 0.5, 0.5),
            (1.0 + 1e-16, 0.5, 0.5),
            lattice,
        )
        assert np.allclose(f_start, (0.0, 0.5, 0.5))
        assert np.allclose(f_end, (0.0, 0.5, 0.5))

        s_pbc, e_pbc = unwrapped_hop_endpoints((0.9, 0.5, 0.5), (0.1, 0.5, 0.5), lattice)
        assert np.allclose(s_pbc, (0.9, 0.5, 0.5))
        assert np.allclose(e_pbc, (1.1, 0.5, 0.5))

    @pytest.mark.parametrize("theme_mode", [THEME_LIGHT, THEME_DARK])
    @pytest.mark.parametrize("size", [(1160, 776), (1280, 960)])
    def test_accessible_names_and_clean_layout_fit(
        self, qapp, theme_mode: str, size: tuple[int, int]
    ) -> None:
        apply_theme(qapp, theme_mode)
        widget = TransitionStateExplorerWidget()
        try:
            host = _cubic_host()
            widget.set_hops(
                [
                    ExplorerHopOption(
                        key="hop-fit",
                        label="8g · site 1 → 8g · site 1 · along [1 1 0] (1.77 Å)",
                        start_fractional=(0.5, 0.25, 0.25),
                        end_fractional=(0.5, 0.75, 0.25),
                        structure=host,
                        candidates=_all_dimension_candidates(),
                    )
                ]
            )
            widget.set_saved_transition_states(_sample_saved_rows())
            widget.resize(*size)
            widget.show()
            qapp.processEvents()

            # Check every locus dimension (0D, 1D, 2D, 3D) for unnamed controls and clean layout.
            for row_idx in range(4):
                widget._candidates_table.selectRow(row_idx)
                qapp.processEvents()
                assert unnamed_controls(widget, buddy_addresses(widget)) == []

                assert widget._candidates_table.horizontalScrollBar().maximum() == 0
                assert widget._saved_table.horizontalScrollBar().maximum() == 0

                widget_rect = widget.rect()
                for control in widget.findChildren(QWidget):
                    if not control.isVisible():
                        continue
                    if isinstance(control, (QPushButton, QComboBox, DecimalLineEdit, QSlider)):
                        assert control.width() > 0 and control.height() > 0
                        top_left = control.mapTo(widget, control.rect().topLeft())
                        bottom_right = control.mapTo(widget, control.rect().bottomRight())
                        assert top_left.x() >= widget_rect.left()
                        assert top_left.y() >= widget_rect.top()
                        assert bottom_right.x() <= widget_rect.right() + 1
                        assert bottom_right.y() <= widget_rect.bottom() + 1
        finally:
            widget.shutdown()
            widget.close()
            apply_theme(qapp, THEME_LIGHT)

    def test_saved_transition_state_held_by_a_running_neb_cannot_be_marked_or_removed(
        self, explorer, qapp, monkeypatch
    ) -> None:
        from dataclasses import replace

        reason = (
            "Wait for the NEB job to finish before reclassifying or removing its transition state."
        )
        rows = [
            replace(row, held_reason=reason) if row.site_id == "ts-min" else row
            for row in _sample_saved_rows()
        ]
        explorer.set_saved_transition_states(rows, selected_site_id="ts-min")
        qapp.processEvents()

        assert not explorer._mark_stopping_site_button.isEnabled()
        assert explorer._mark_stopping_site_button.toolTip() == reason
        assert not explorer._remove_ts_button.isEnabled()
        assert explorer._remove_ts_button.toolTip() == reason
        # Delete or Backspace in the table neither asks nor removes it.
        removed: list[str] = []
        explorer.remove_transition_state_requested.connect(removed.append)
        prompts: list[object] = []
        monkeypatch.setattr(
            workflow_table_utils, "confirm_destructive", lambda *a, **k: prompts.append(a) or True
        )
        open_and_take_focus(explorer)
        for key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            explorer._saved_table.setFocus()
            qapp.processEvents()
            QTest.keyClick(explorer._saved_table, key)
            qapp.processEvents()
        assert prompts == []
        assert removed == []
        # Another record stays free.
        explorer.set_saved_transition_states(rows, selected_site_id="ts-unrelaxed")
        qapp.processEvents()
        assert explorer._remove_ts_button.isEnabled()

    def test_choosing_another_hop_fits_the_whole_structure_again(self, explorer, qapp) -> None:
        host = _cubic_host(8.0)
        hops = [
            ExplorerHopOption(
                key="hop-near",
                label="Near hop",
                start_fractional=(0.1, 0.1, 0.1),
                end_fractional=(0.2, 0.1, 0.1),
                structure=host,
                candidates=(),
            ),
            ExplorerHopOption(
                key="hop-far",
                label="Far hop",
                start_fractional=(0.8, 0.9, 0.9),
                end_fractional=(0.9, 0.9, 0.9),
                structure=host,
                candidates=(),
            ),
        ]
        explorer.set_hops(hops, selected_key="hop-near")
        qapp.processEvents()
        viewer = explorer.viewer
        camera = viewer._canvas.plotter.camera
        fitted_scale = camera.parallel_scale
        # Pan onto the near hop and zoom right in on it.
        near = np.array([0.15, 0.1, 0.1]) * 8.0
        offset = np.asarray(camera.position, dtype=float) - np.asarray(
            camera.focal_point, dtype=float
        )
        camera.focal_point = tuple(near)
        camera.position = tuple(near + offset)
        camera.parallel_scale = 0.15 * fitted_scale
        viewer._poll_pyvista_camera()

        assert explorer.select_hop("hop-far")
        qapp.processEvents()

        assert camera.parallel_scale == pytest.approx(fitted_scale)
        assert viewer._points_on_canvas(np.array([[6.4, 7.2, 7.2], [7.2, 7.2, 7.2]]))

        # A refresh that drops the shown hop moves to another and fits again too.
        camera.parallel_scale = 0.15 * fitted_scale
        viewer._poll_pyvista_camera()
        explorer.set_hops(hops[:1])
        qapp.processEvents()

        assert explorer.selected_hop_key() == "hop-near"
        assert camera.parallel_scale == pytest.approx(fitted_scale)
        assert viewer._points_on_canvas(np.array([[6.4, 7.2, 7.2], [7.2, 7.2, 7.2]]))


_FIXING_OPERATION = HopOperation(
    rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
    translation=(0.0, 0.0, 0.5),
    lattice_shift=(0, 0, 0),
    exchanges_endpoints=False,
)


_EXCHANGE_AXIS = SiteJudgement(
    verdict=SiteVerdict.EXCHANGE_AXIS,
    free_force_components=1,
    along_hop_force_zero=True,
    through_both_dimension=2,
    operation_count=4,
    swaps_endpoints=True,
)


_LINE = SiteJudgement(
    verdict=SiteVerdict.LINE_THROUGH_BOTH_SITES,
    free_force_components=1,
    through_both_dimension=1,
    operation_count=2,
)


_SEED = SiteJudgement(
    verdict=SiteVerdict.GEOMETRIC_SEED, free_force_components=3, operation_count=1
)


_MOVED_BY_INVERSION = SiteJudgement(
    verdict=SiteVerdict.NOT_A_DIRECT_SADDLE,
    exclusion=Exclusion.PAIR_MOVED,
    moving_operation=(OperationKind.INVERSION, 1),
    free_force_components=0,
    along_hop_force_zero=True,
    endpoint_elements=(EndpointElement(OperationKind.MIRROR, 1, "initial"),),
    operation_count=8,
    swaps_endpoints=True,
)


def _evidence_candidates() -> tuple[TransitionStateCandidate, ...]:
    """In science order: an exchange axis, a line through both sites, an IDPP seed and
    two geometric Voronoi and Wyckoff seeds."""

    exchange = replace(
        make_transition_state_candidate(dim=0, frac=(0.5, 0.5, 0.25)),
        generating_methods=("symmetry_locus", "idpp_midpoint"),
        hop_distance_ang=0.0,
        site=_EXCHANGE_AXIS,
    )
    line = replace(
        make_transition_state_candidate(dim=1, frac=(0.5, 0.4, 0.25), wyckoff="8g", sym="2"),
        exchanges_endpoints=False,
        endpoint_fixing_operations=(_FIXING_OPERATION,),
        generating_methods=("wyckoff",),
        hop_distance_ang=0.0,
        site=_LINE,
    )
    voronoi = replace(
        make_transition_state_candidate(dim=3, frac=(0.45, 0.5, 0.3), wyckoff="", sym=None),
        exchanges_endpoints=False,
        source="voronoi_aperture",
        generating_methods=("voronoi_aperture",),
        hop_distance_ang=0.35,
        site=_SEED,
    )
    idpp = replace(
        make_transition_state_candidate(dim=3, frac=(0.5, 0.52, 0.25), wyckoff="", sym=None),
        exchanges_endpoints=False,
        source="idpp_midpoint",
        generating_methods=("idpp_midpoint",),
        idpp_linear_fallback=True,
        hop_distance_ang=0.1,
        site=_SEED,
    )
    wyckoff = replace(
        make_transition_state_candidate(dim=0, frac=(0.4, 0.5, 0.3), wyckoff="2b", sym="mmm"),
        exchanges_endpoints=False,
        source="wyckoff",
        generating_methods=("wyckoff", "voronoi_aperture"),
        hop_distance_ang=0.6,
        site=_SEED,
    )
    return (exchange, line, idpp, voronoi, wyckoff)


def _show_candidates(explorer, qapp, candidates, hop_symmetry=HopSymmetry.CONSTRAINED) -> None:
    explorer.set_hops(
        [
            ExplorerHopOption(
                key="hop-evidence",
                label="site 1 → site 1 · along b (2.50 Å)",
                start_fractional=(0.5, 0.25, 0.25),
                end_fractional=(0.5, 0.75, 0.25),
                structure=_cubic_host(),
                candidates=tuple(candidates),
                hop_symmetry=hop_symmetry,
            )
        ]
    )
    qapp.processEvents()


def _show_evidence_hop(explorer, qapp, hop_symmetry=HopSymmetry.CONSTRAINED) -> None:
    _show_candidates(explorer, qapp, _evidence_candidates(), hop_symmetry)


def _column(table, column: int) -> list[str]:
    return [table.item(row, column).text() for row in range(table.rowCount())]


_SITE_DETAIL = (
    "catalogued stopping site, positive muon; relaxation 'Site B'; muon Hessian: not run."
)


def _catalogue_sites(**overrides: CatalogueSiteNote) -> dict[str, CatalogueSiteNote]:
    sites = {
        "site-b": CatalogueSiteNote(name="Site B", detail=_SITE_DETAIL),
        "site-c": CatalogueSiteNote(
            name="Site C",
            detail="catalogued stopping site, positive muon; relaxed; muon Hessian: minimum.",
            hessian_tested=True,
        ),
        "final": CatalogueSiteNote(
            name="Site 1", endpoint="final", detail=_SITE_DETAIL, hessian_tested=True
        ),
    }
    sites.update(overrides)
    return sites


def _catalogued_plane_candidate() -> TransitionStateCandidate:
    """A candidate listed because catalogued 'Site B' is on the hop's exchange plane."""

    return replace(
        make_transition_state_candidate(dim=2, frac=(0.45, 0.5, 0.35), wyckoff="48j", sym="m"),
        source="catalogue_site",
        generating_methods=("catalogue_site",),
        hop_distance_ang=0.43,
        site=_SEED,
        catalogue_matches=(CatalogueMatch("site-b", 0.0, False),),
    )


class TestTransitionStateExplorerVerdictsAndCatalogueMatches:
    def test_candidates_show_their_verdict_distance_and_every_method(self, explorer, qapp) -> None:
        _show_evidence_hop(explorer, qapp)
        table = explorer._candidates_table

        headers = [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())]
        assert headers == [
            "Candidate",
            "Symmetry",
            "Distance to\nstraight hop (Å)",
            "Clearance\n(Å)",
            "Path bend",
        ]
        bend_tip = table.horizontalHeaderItem(4).toolTip()
        assert bend_tip == "Angle at the candidate between the two sites (180° is straight)."
        assert _column(table, 1) == [
            "Exchange axis",
            "Line through both sites",
            "Geometric seed",
            "Geometric seed",
            "Geometric seed",
        ]
        assert _column(table, 2)[1:] == ["0.00", "0.10", "0.35", "0.60"]
        # The verdict cell's tooltip is the card's sentence, then every method.
        exchange_tip = table.item(0, 1).toolTip()
        assert exchange_tip == (
            f"{VERDICT_SENTENCE[SiteVerdict.EXCHANGE_AXIS]} It also lies on a plane through both "
            "sites. Found by symmetry locus and IDPP midpoint."
        )
        assert (
            table.item(1, 1)
            .toolTip()
            .startswith(VERDICT_SENTENCE[SiteVerdict.LINE_THROUGH_BOTH_SITES])
        )
        assert table.item(2, 1).toolTip() == (
            "Only the identity fixes this position. Found by linear midpoint (IDPP fell back)."
        )
        assert table.item(0, 0).toolTip() == "Locus: 0D point (2/m)."
        # The hop line counts the sampled positions with zero force along the hop.
        assert explorer._hop_symmetry_label.isVisible()
        assert explorer._hop_symmetry_label.text() == (
            "1 sampled position has zero force along the straight hop by symmetry. "
            "1 sampled position lies on a line or plane through both sites."
        )

    def test_the_model_line_and_the_guide_link_sit_above_the_hop(
        self, explorer, qapp, monkeypatch
    ) -> None:
        from PySide6.QtGui import QDesktopServices

        opened: list[str] = []
        monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
        _show_evidence_hop(explorer, qapp)

        assert explorer._model_label.text() == MODEL_TEXT
        assert explorer._model_label.isVisible()
        link = explorer._judged_link
        assert link.text() == "How candidates are judged"
        assert link.accessibleName() == "How candidates are judged"
        link.click()
        assert opened == [CANDIDATES_JUDGED_URL]
        assert CANDIDATES_JUDGED_URL.endswith("energy_barriers.html#how-candidates-are-judged")

    def test_enter_in_the_chooser_never_opens_the_guide_or_saves(self, qapp, monkeypatch) -> None:
        from PySide6.QtGui import QDesktopServices

        from mufinder.app.energy_barriers_dialogs import ChooseTransitionStateDialog

        opened: list[str] = []
        monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
        dialog = ChooseTransitionStateDialog()
        explorer = dialog.explorer
        try:
            dialog.show()
            _show_evidence_hop(explorer, qapp)
            explorer._candidates_table.selectRow(1)
            qapp.processEvents()
            link = explorer._judged_link
            payloads: list[TransitionStateSavePayload] = []
            explorer.save_transition_state_requested.connect(payloads.append)
            # The link is never the dialog's default, so it is not drawn as one.
            assert not link.autoDefault() and not link.isDefault()
            for widget in (explorer._candidates_table, explorer._u_edit, *explorer._frac_edits):
                widget.setFocus()
                QTest.keyClick(widget, Qt.Key.Key_Return)
                QTest.keyClick(widget, Qt.Key.Key_Enter)
                qapp.processEvents()
                assert not link.isDefault()
                assert not explorer._save_ts_button.isDefault()
            assert opened == []
            # Save sits beside the sliders but is not the default: Enter saves nothing.
            assert payloads == []
            assert dialog.isVisible()
        finally:
            explorer.shutdown()
            dialog.close()
            dialog.deleteLater()
            qapp.processEvents()

    @pytest.mark.parametrize(
        ("row", "title", "tone"),
        [
            (0, "Exchange axis", "constraint"),
            (1, "Line through both sites", "constraint"),
            (2, "Geometric seed", "muted"),
        ],
    )
    def test_the_verdict_card_shows_the_selected_row(
        self, explorer, qapp, row, title, tone
    ) -> None:
        _show_evidence_hop(explorer, qapp)
        table = explorer._candidates_table
        card = explorer._verdict_card

        table.selectRow(row)
        qapp.processEvents()

        assert card.isVisible()
        assert card.title_label.text() == title
        assert card.property("tone") == tone
        # The card says what the cell's tooltip says, before the methods.
        assert table.item(row, 1).toolTip().startswith(card.sentence_label.text())
        assert card.metrics_label.text().startswith("Clearance ")
        # The angle at the candidate is the Path bend, as the table's column names it.
        assert f"Path bend {table.item(row, 4).text()}" in card.metrics_label.text()
        assert "Angle" not in card.metrics_label.text()
        assert (
            card.metrics_label.accessibleName()
            == "Selected candidate's clearance, path bend and UEP"
        )

    @pytest.mark.parametrize("mode", [THEME_LIGHT, THEME_DARK])
    def test_the_verdict_card_bar_tones_are_distinct(self, restore_app_theme, mode) -> None:
        from PySide6.QtGui import QColor

        from mufinder.app.transition_state_explorer_widget import _VerdictCard

        qapp = restore_app_theme
        apply_theme(qapp, mode)
        palette = current_palette()
        card = _VerdictCard()
        card.resize(320, 90)
        bars: dict[str, QColor] = {}
        try:
            for tone in ("constraint", "muted", "warning"):
                card.set_verdict("Title", "Sentence.", tone)
                qapp.processEvents()
                image = card.grab().toImage()
                bars[tone] = QColor(image.pixelColor(image.width() // 160 + 1, image.height() // 2))
        finally:
            card.deleteLater()
            qapp.processEvents()

        # A constraint is the good case: the palette's success colour, never the accent,
        # which is red in the light theme and amber, like the warning, in the dark one.
        assert bars["constraint"].name().lower() == palette.success.lower()
        assert palette.success.lower() not in {palette.accent.lower(), palette.danger.lower()}
        for first, second in (
            ("constraint", "muted"),
            ("constraint", "warning"),
            ("muted", "warning"),
        ):
            a_colour, b_colour = bars[first], bars[second]
            distance = (
                (a_colour.red() - b_colour.red()) ** 2
                + (a_colour.green() - b_colour.green()) ** 2
                + (a_colour.blue() - b_colour.blue()) ** 2
            ) ** 0.5
            assert distance > 60, (mode, first, second, a_colour.name(), b_colour.name())

    def test_the_verdict_card_keeps_its_height_between_rows(self, explorer, qapp) -> None:
        _show_evidence_hop(explorer, qapp)
        explorer.resize(1100, 760)
        explorer.show()
        qapp.processEvents()
        card = explorer._verdict_card
        heights = set()
        for row in (0, 1, 2):
            explorer._candidates_table.selectRow(row)
            qapp.processEvents()
            heights.add(card.height())
        assert len(heights) == 1

    def test_an_excluded_row_says_why_and_keeps_its_force_and_notes(self, explorer, qapp) -> None:
        exchange, line, idpp, voronoi, wyckoff = _evidence_candidates()
        excluded = replace(wyckoff, site=_MOVED_BY_INVERSION, wyckoff_label="2b")
        _show_candidates(explorer, qapp, (exchange, line, idpp, voronoi, excluded))
        table = explorer._candidates_table
        row = explorer._candidates.index(excluded)

        # Not a direct saddle stays in the main list, after the other clear rows.
        assert row == 3 and not table.isRowHidden(row)
        table.selectRow(row)
        qapp.processEvents()
        card = explorer._verdict_card
        assert card.title_label.text() == "Not a direct saddle"
        assert card.property("tone") == "warning"
        assert card.sentence_label.text() == (
            "Inversion maps these sites to a different pair. An ordinary saddle here cannot "
            "descend directly to both selected sites. Symmetry makes the muon force zero here "
            "in all directions. This mirror contains the initial site."
        )

    @pytest.mark.parametrize(
        ("site", "sentence"),
        [
            (
                SiteJudgement(
                    verdict=SiteVerdict.NOT_A_DIRECT_SADDLE,
                    exclusion=Exclusion.ON_FINAL_SITE,
                    free_force_components=2,
                    operation_count=2,
                ),
                "This position coincides with the final site.",
            ),
            (
                SiteJudgement(
                    verdict=SiteVerdict.NOT_A_DIRECT_SADDLE,
                    exclusion=Exclusion.BEYOND_AN_ENDPOINT,
                    free_force_components=1,
                    operation_count=2,
                ),
                "Both sites lie on the same side of this point on the symmetry line.",
            ),
            (
                SiteJudgement(
                    verdict=SiteVerdict.NOT_A_DIRECT_SADDLE,
                    exclusion=Exclusion.PAIR_MOVED,
                    moving_operation=(OperationKind.ROTATION, 4),
                    free_force_components=1,
                    along_hop_force_zero=True,
                    operation_count=8,
                ),
                "A fourfold rotation maps these sites to a different pair. An ordinary saddle here "
                "cannot descend directly to both selected sites. The force along the straight hop "
                "is zero here.",
            ),
            (
                SiteJudgement(verdict=SiteVerdict.SYMMETRY_UNDETERMINED),
                "The site symmetry could not be established at the working tolerance.",
            ),
        ],
    )
    def test_each_exclusion_has_its_own_sentence(self, explorer, qapp, site, sentence) -> None:
        exchange, *_rest = _evidence_candidates()
        _show_candidates(explorer, qapp, (replace(exchange, site=site),))

        assert explorer._verdict_card.sentence_label.text() == sentence
        assert explorer._verdict_card.property("tone") == "warning"

    def test_unconstrained_voronoi_and_wyckoff_seeds_wait_under_details(
        self, explorer, qapp
    ) -> None:
        _show_evidence_hop(explorer, qapp)
        table = explorer._candidates_table
        toggle = explorer._details_toggle

        assert toggle.isVisible() and not toggle.isChecked()
        assert toggle.text() == "Details (2 geometric candidates)"
        assert toggle.accessibleName()
        shown = [row for row in range(table.rowCount()) if not table.isRowHidden(row)]
        assert shown == [0, 1, 2]
        assert explorer.active_candidate_state() is not None
        assert explorer.active_candidate_state().candidate_index == 0

        toggle.click()
        qapp.processEvents()
        assert [row for row in range(table.rowCount()) if table.isRowHidden(row)] == []
        table.selectRow(4)
        qapp.processEvents()
        assert explorer.active_candidate_state().candidate_index == 4

        # Collapsing hides the selected extra and returns to the top of the main list.
        toggle.click()
        qapp.processEvents()
        assert table.isRowHidden(4)
        assert explorer.active_candidate_state().candidate_index == 0

    def test_clear_seeds_come_out_of_details_when_every_main_row_is_excluded(
        self, explorer, qapp
    ) -> None:
        _exchange, _line, _idpp, voronoi, wyckoff = _evidence_candidates()
        excluded = replace(
            make_transition_state_candidate(dim=0, frac=(0.5, 0.5, 0.35), wyckoff="2b", sym="mmm"),
            source="wyckoff",
            generating_methods=("wyckoff",),
            hop_distance_ang=0.2,
            site=_MOVED_BY_INVERSION,
        )
        # The science order puts the excluded row after the clear seeds.
        _show_candidates(explorer, qapp, (voronoi, wyckoff, excluded), HopSymmetry.MIXED)
        table = explorer._candidates_table

        assert explorer._details_toggle.isHidden()
        assert not any(table.isRowHidden(row) for row in range(table.rowCount()))
        assert _column(table, 1) == ["Geometric seed", "Geometric seed", "Not a direct saddle"]
        assert explorer.active_candidate_state().candidate_index == 0
        # A mixed hop has no line.
        assert explorer._hop_symmetry_label.isHidden()

    def test_the_details_toggle_is_on_the_tab_walk_and_space_opens_it(self, explorer, qapp) -> None:
        _show_evidence_hop(explorer, qapp)
        stops = screen_tab_order(explorer)
        toggle = explorer._details_toggle
        # The toggle sits on the heading's row above the list, and is reached before it.
        assert stops.index(toggle) < stops.index(explorer._candidates_table)

        toggle.setFocus()
        QTest.keyClick(toggle, Qt.Key.Key_Space)
        qapp.processEvents()
        assert toggle.isChecked()
        assert not explorer._candidates_table.isRowHidden(4)

    def test_a_hop_with_only_extras_shows_them_without_details(self, explorer, qapp) -> None:
        extras = tuple(cand for cand in _evidence_candidates() if cand.is_geometric_extra)
        _show_candidates(explorer, qapp, extras, HopSymmetry.IDENTITY_ONLY)

        table = explorer._candidates_table
        # No Details toggle: collapsing it would hide every candidate, the selected one too.
        assert explorer._details_toggle.isHidden()
        assert not any(table.isRowHidden(row) for row in range(table.rowCount()))
        assert explorer.active_candidate_state().candidate_index == 0

    def test_clear_seeds_are_listed_ahead_of_an_occupied_idpp_seed(self, explorer, qapp) -> None:
        # Every main candidate is on a host atom: the clear extras are not hidden behind it,
        # and the first of them, ranked first by the science, is selected.
        _exchange, _line, idpp, voronoi, wyckoff = _evidence_candidates()
        occupied = replace(idpp, clearance_ang=0.0)
        _show_candidates(explorer, qapp, (voronoi, wyckoff, occupied), HopSymmetry.IDENTITY_ONLY)

        table = explorer._candidates_table
        assert explorer._details_toggle.isHidden()
        assert not any(table.isRowHidden(row) for row in range(table.rowCount()))
        assert _column(table, 1)[0] == "Geometric seed"
        assert table.item(0, 1).toolTip().endswith("Found by Voronoi aperture.")
        assert explorer.active_candidate_state().candidate_index == 0

    @pytest.mark.parametrize(
        ("sites", "line"),
        [
            # Only exchange verdicts count as zero force along the hop.
            (
                (_EXCHANGE_AXIS, _EXCHANGE_AXIS, _SEED),
                "2 sampled positions have zero force along the straight hop by symmetry.",
            ),
            ((_LINE, _SEED), "1 sampled position lies on a line or plane through both sites."),
            # An excluded row is not counted, even with zero force along the hop.
            (
                (_MOVED_BY_INVERSION, _LINE),
                "1 sampled position lies on a line or plane through both sites.",
            ),
            ((_MOVED_BY_INVERSION, _SEED), ""),
        ],
    )
    def test_the_hop_line_counts_only_rows_whose_verdict_constrains_the_hop(
        self, sites, line
    ) -> None:
        exchange, *_rest = _evidence_candidates()
        candidates = [replace(exchange, site=site) for site in sites]

        assert hop_symmetry_text(HopSymmetry.CONSTRAINED, candidates) == line
        assert hop_symmetry_text(HopSymmetry.MIXED, candidates) == ""

    @pytest.mark.parametrize("hop_symmetry", [HopSymmetry.IDENTITY_ONLY, HopSymmetry.UNDETERMINED])
    def test_the_hop_line_says_what_the_symmetry_search_found(
        self, explorer, qapp, hop_symmetry
    ) -> None:
        _show_evidence_hop(explorer, qapp, hop_symmetry)

        assert explorer._hop_symmetry_label.isVisible()
        assert explorer._hop_symmetry_label.text() == HOP_SYMMETRY_TEXT[hop_symmetry]
        assert explorer._hop_symmetry_label.toolTip()

    def test_the_hop_line_follows_discovery_and_gives_way_to_a_failure(
        self, explorer, qapp
    ) -> None:
        explorer.set_hops(
            [
                ExplorerHopOption(
                    key="hop-late",
                    label="site 1 → site 2 (2.50 Å)",
                    start_fractional=(0.5, 0.25, 0.25),
                    end_fractional=(0.5, 0.75, 0.25),
                    structure=_cubic_host(),
                )
            ]
        )
        explorer.set_hop_discovering("hop-late", True)
        qapp.processEvents()
        assert explorer._hop_symmetry_label.isHidden()

        # Symmetry that could not be determined is an answer: the line, not Retry.
        explorer.set_hop_candidates("hop-late", (), hop_symmetry=HopSymmetry.UNDETERMINED)
        qapp.processEvents()
        assert explorer._hop_symmetry_label.text() == HOP_SYMMETRY_TEXT[HopSymmetry.UNDETERMINED]
        assert explorer._retry_discovery_button.isHidden()

        explorer.set_hop_discovery_failed("hop-late", "The hop's endpoints coincide.")
        qapp.processEvents()
        assert explorer._hop_symmetry_label.isHidden()
        assert explorer._retry_discovery_button.isVisible()

    def test_a_hop_not_valid_under_the_symmetry_says_so_with_nothing_to_retry_or_save(
        self, explorer, qapp
    ) -> None:
        _show_evidence_hop(explorer, qapp)
        reason = (
            "This hop is not valid under spin-preserving symmetry. Its final position is not a "
            "symmetry image of the relaxed final site."
        )

        changed: list[str] = []
        explorer.hop_availability_changed.connect(changed.append)
        explorer.set_hop_unavailable("hop-evidence", reason)
        qapp.processEvents()
        assert changed == ["hop-evidence"]

        # A plain state of the hop: no failure prefix, no Retry, nothing to save.
        assert explorer._candidates_empty_label.isVisible()
        assert explorer._candidates_empty_label.text() == reason
        assert explorer._retry_discovery_button.isHidden()
        assert not explorer._save_ts_button.isEnabled()
        assert explorer._save_ts_button.toolTip() == reason
        assert explorer._candidates_table.rowCount() == 0
        assert explorer.unavailable_reason_for("hop-evidence") == reason
        assert not explorer.discovery_failed_for("hop-evidence")

        # Candidates for the hop end the state.
        explorer.set_hop_candidates(
            "hop-evidence", _evidence_candidates(), hop_symmetry=HopSymmetry.CONSTRAINED
        )
        qapp.processEvents()
        assert explorer.unavailable_reason_for("hop-evidence") == ""
        assert explorer._save_ts_button.isEnabled()
        assert changed == ["hop-evidence", "hop-evidence"]

        # A failed search ends the state too, and says so.
        explorer.set_hop_unavailable("hop-evidence", reason)
        explorer.set_hop_discovery_failed("hop-evidence", "The search stopped.")
        assert explorer.unavailable_reason_for("hop-evidence") == ""
        assert changed == ["hop-evidence"] * 4

    def test_a_catalogue_match_is_a_note_under_the_verdict(self, explorer, qapp) -> None:
        exchange, line, idpp, voronoi, wyckoff = _evidence_candidates()
        matched = replace(
            exchange,
            catalogue_matches=(
                CatalogueMatch("site-b", 0.012, False),
                CatalogueMatch("site-c", 0.08, True),
            ),
        )
        explorer.set_hops(
            [
                ExplorerHopOption(
                    key="hop-evidence",
                    label="site 1 → site 1 · along b (2.50 Å)",
                    start_fractional=(0.5, 0.25, 0.25),
                    end_fractional=(0.5, 0.75, 0.25),
                    structure=_cubic_host(),
                    candidates=(matched, line, idpp, voronoi, wyckoff),
                    hop_symmetry=HopSymmetry.CONSTRAINED,
                    catalogue_sites=_catalogue_sites(),
                )
            ]
        )
        qapp.processEvents()
        table = explorer._candidates_table
        card = explorer._verdict_card
        table.selectRow(0)
        qapp.processEvents()

        # The verdict still governs the title, the tone and the cell; the match is a note.
        assert card.title_label.text() == "Exchange axis"
        assert card.property("tone") == "constraint"
        assert table.item(0, 1).text() == "Exchange axis"
        assert table.columnCount() == 5
        # The card keeps to one short note; the distance, the further site and the Hessian
        # prompt are in the tooltips, the card's and the cell's.
        assert card.sentence_label.text().endswith("Catalogued stopping site 'Site B' is here.")
        assert card.sentence_label.text().startswith(VERDICT_SENTENCE[SiteVerdict.EXCHANGE_AXIS])
        note = (
            "Catalogued stopping site 'Site B' is within 0.02 Å of here. "
            "1 more catalogued site is within 0.1 Å of here too. "
            "It may be a saddle: run a muon Hessian."
        )
        assert note in card.sentence_label.toolTip()
        # The tooltip names every matched site with what the records say of it.
        tip = table.item(0, 1).toolTip()
        assert note in tip
        assert f"'Site B' (its own position, 0.01 Å away): {_SITE_DETAIL}" in tip
        assert "'Site C' (a symmetry copy, 0.08 Å away): catalogued stopping site" in tip
        # A row without a match says nothing of the catalogue.
        assert "catalogued" not in table.item(1, 1).toolTip()

        explorer._candidates_table.selectRow(1)
        qapp.processEvents()
        assert "catalogued" not in card.sentence_label.text()

    def test_moving_a_matched_candidate_drops_its_catalogue_note(self, explorer, qapp) -> None:
        exchange, line, idpp, voronoi, wyckoff = _evidence_candidates()
        matched = replace(line, catalogue_matches=(CatalogueMatch("site-c", 0.03, False),))
        candidates = (exchange, matched, idpp, voronoi, wyckoff)
        _show_candidates(explorer, qapp, candidates)
        explorer.set_hop_candidates(
            "hop-evidence",
            candidates,
            hop_symmetry=HopSymmetry.CONSTRAINED,
            catalogue_sites=_catalogue_sites(),
        )
        explorer._candidates_table.selectRow(1)
        qapp.processEvents()
        card = explorer._verdict_card
        assert card.sentence_label.text().endswith("Catalogued stopping site 'Site C' is here.")
        assert "Catalogued stopping site 'Site C' is within 0.03 Å of here." in (
            card.sentence_label.toolTip()
        )
        # A tested site on a line through both sites raises no Hessian prompt.
        assert "muon Hessian" not in card.sentence_label.text()

        # The match is of the position discovery found, not of where the user moved it.
        explorer._u_edit.setValue(0.5)
        explorer._u_edit.editingFinished.emit()
        qapp.processEvents()
        assert "catalogued" not in card.sentence_label.text()
        tip = explorer._candidates_table.item(1, 1).toolTip()
        assert "catalogued" not in tip and "Started from" in tip

    def test_a_symmetry_copy_of_an_endpoint_gives_its_distance_from_the_hop(
        self, explorer, qapp
    ) -> None:
        exchange, line, idpp, voronoi, wyckoff = _evidence_candidates()
        copy = replace(wyckoff, catalogue_matches=(CatalogueMatch("final", 0.004, True),))
        _show_candidates(explorer, qapp, (exchange, line, idpp, voronoi, copy))
        explorer.set_hop_candidates(
            "hop-evidence",
            (exchange, line, idpp, voronoi, copy),
            hop_symmetry=HopSymmetry.CONSTRAINED,
            catalogue_sites=_catalogue_sites(),
        )
        qapp.processEvents()
        table = explorer._candidates_table

        # The matched Wyckoff seed stays in the main list rather than under Details.
        shown = [row for row in range(table.rowCount()) if not table.isRowHidden(row)]
        assert shown == [0, 1, 2, 3]
        assert explorer._details_toggle.text() == "Details (1 geometric candidate)"
        table.selectRow(3)
        qapp.processEvents()
        assert explorer._verdict_card.title_label.text() == "Geometric seed"
        assert explorer._verdict_card.sentence_label.text().endswith(
            "A symmetry copy of the final site is here."
        )
        assert explorer._verdict_card.sentence_label.toolTip().startswith(
            explorer._verdict_card.sentence_label.text().removesuffix(
                "A symmetry copy of the final site is here."
            )
        )
        assert (
            "A symmetry copy of the final site is within 0.01 Å of here, 0.60 Å from the straight hop."
            in explorer._verdict_card.sentence_label.toolTip()
        )

    def test_new_catalogue_matches_keep_the_selection_and_the_edit(self, explorer, qapp) -> None:
        candidates = _evidence_candidates()
        _show_candidates(explorer, qapp, candidates)
        explorer._candidates_table.selectRow(1)
        qapp.processEvents()
        explorer._u_edit.setValue(0.5)
        explorer._u_edit.editingFinished.emit()
        qapp.processEvents()
        edited = explorer.active_candidate_state()

        # Only a site's note changes (its Hessian ran): the list is not rebuilt.
        explorer.set_hop_candidates(
            "hop-evidence",
            candidates,
            hop_symmetry=HopSymmetry.CONSTRAINED,
            catalogue_sites=_catalogue_sites(),
        )
        qapp.processEvents()

        assert explorer.active_candidate_state() == edited

    def test_a_new_match_that_lifts_a_seed_out_of_details_keeps_the_edit(
        self, explorer, qapp
    ) -> None:
        candidates = _evidence_candidates()
        _show_candidates(explorer, qapp, candidates)
        explorer._candidates_table.selectRow(1)
        qapp.processEvents()
        explorer._u_edit.setValue(0.5)
        explorer._u_edit.editingFinished.emit()
        qapp.processEvents()
        edited = explorer.active_candidate_state()
        assert edited is not None

        # A site relaxed meanwhile matches the Wyckoff seed: new candidate objects, the
        # seed leaves Details, and the edited line candidate stays as the user left it.
        exchange, line, idpp, voronoi, wyckoff = candidates
        matched = replace(wyckoff, catalogue_matches=(CatalogueMatch("site-b", 0.02, False),))
        explorer.set_hop_candidates(
            "hop-evidence",
            (exchange, line, idpp, voronoi, matched),
            hop_symmetry=HopSymmetry.CONSTRAINED,
            catalogue_sites=_catalogue_sites(),
        )
        qapp.processEvents()

        state = explorer.active_candidate_state()
        assert state is not None
        assert state.candidate is line
        assert state.cartesian_position_ang == pytest.approx(edited.cartesian_position_ang)
        assert explorer._details_toggle.text() == "Details (1 geometric candidate)"

    def test_a_catalogued_site_candidate_is_named_after_the_site(self, explorer, qapp) -> None:
        exchange, line, idpp, voronoi, wyckoff = _evidence_candidates()
        catalogued = _catalogued_plane_candidate()
        candidates = (exchange, line, catalogued, idpp, voronoi, wyckoff)
        _show_candidates(explorer, qapp, candidates)
        explorer.set_hop_candidates(
            "hop-evidence",
            candidates,
            hop_symmetry=HopSymmetry.CONSTRAINED,
            catalogue_sites=_catalogue_sites(),
        )
        qapp.processEvents()
        table = explorer._candidates_table

        # A main-list row, named after the site, found by the catalogued site.
        row = _column(table, 0).index("'Site B' · 48j")
        assert not table.isRowHidden(row)
        assert explorer._details_toggle.text() == "Details (2 geometric candidates)"
        assert "Found by catalogued site." in table.item(row, 1).toolTip()
        assert (
            "Catalogued stopping site 'Site B' is within 0.01 Å of here."
            in table.item(row, 1).toolTip()
        )
        # An exact match gives no distance: the site is at its own position.
        assert f"'Site B' (at its own position): {_SITE_DETAIL}" in table.item(row, 1).toolTip()

        # Renamed with the site, and named by its place once it is moved.
        explorer.set_hop_candidates(
            "hop-evidence",
            candidates,
            hop_symmetry=HopSymmetry.CONSTRAINED,
            catalogue_sites=_catalogue_sites(
                **{"site-b": CatalogueSiteNote(name="Site B2", detail=_SITE_DETAIL)}
            ),
        )
        qapp.processEvents()
        assert table.item(row, 0).text() == "'Site B2' · 48j"
        table.selectRow(row)
        qapp.processEvents()
        assert table.item(row, 0).text() == "'Site B2' · 48j"
        # A site already named by its Wyckoff position is not told it twice.
        explorer.set_hop_candidates(
            "hop-evidence",
            candidates,
            hop_symmetry=HopSymmetry.CONSTRAINED,
            catalogue_sites=_catalogue_sites(
                **{"site-b": CatalogueSiteNote(name="48j · site 2", detail=_SITE_DETAIL)}
            ),
        )
        qapp.processEvents()
        assert table.item(row, 0).text() == "'48j · site 2'"
        explorer._u_edit.setValue(0.5)
        explorer._u_edit.editingFinished.emit()
        qapp.processEvents()
        assert "site 2" not in table.item(row, 0).text()

    def test_a_catalogued_name_without_spaces_is_cut_to_the_cards_width(
        self, explorer, qapp
    ) -> None:
        from PySide6.QtCore import QRect

        from mufinder.app.transition_state_explorer_widget import CATALOGUE_CARD_NOTE

        _show_candidates(explorer, qapp, _evidence_candidates())
        card = explorer._verdict_card
        # A short sentence leaves room in the lines, so only the width can cut the name.
        card.set_verdict(
            "Geometric seed",
            "Only the identity fixes this position.",
            "muted",
            note=(CATALOGUE_CARD_NOTE.format(what="Catalogued stopping site"), "x" * 200),
            tooltip="x" * 200,
        )
        qapp.processEvents()
        label = card.sentence_label
        text = label.text()
        assert text.endswith("…' is here.")
        bounds = label.fontMetrics().boundingRect(
            QRect(0, 0, label.width(), 10_000), int(Qt.TextFlag.TextWordWrap), text
        )
        assert bounds.width() <= label.width()
        assert label.toolTip() == "x" * 200

    def test_a_catalogued_sites_copy_is_named_apart_and_a_long_name_cut_short(
        self, explorer, qapp
    ) -> None:
        from mufinder.app.transition_state_explorer_widget import _CATALOGUE_NAME_WIDTH_TEXT

        exchange, line, idpp, voronoi, wyckoff = _evidence_candidates()
        own = _catalogued_plane_candidate()
        copy = replace(
            own,
            fractional_position=(0.55, 0.5, 0.35),
            unwrapped_fractional_position=(0.55, 0.5, 0.35),
            catalogue_matches=(CatalogueMatch("site-b", 0.0, True),),
        )
        candidates = (exchange, own, copy, line, idpp, voronoi, wyckoff)
        _show_candidates(explorer, qapp, candidates)
        explorer.set_hop_candidates(
            "hop-evidence",
            candidates,
            hop_symmetry=HopSymmetry.CONSTRAINED,
            catalogue_sites=_catalogue_sites(),
        )
        qapp.processEvents()
        table = explorer._candidates_table
        names = _column(table, 0)
        assert "'Site B' · 48j" in names
        assert "Copy of 'Site B' · 48j" in names

        long_name = "Saddle on the twofold axis between the two sites by the silicon plane"
        explorer.set_hop_candidates(
            "hop-evidence",
            candidates,
            hop_symmetry=HopSymmetry.CONSTRAINED,
            catalogue_sites=_catalogue_sites(
                **{"site-b": CatalogueSiteNote(name=long_name, detail=_SITE_DETAIL)}
            ),
        )
        qapp.processEvents()
        metrics = table.fontMetrics()
        limit = metrics.horizontalAdvance(_CATALOGUE_NAME_WIDTH_TEXT)
        named = [name for name in _column(table, 0) if name.endswith("…' · 48j")]
        assert [name.startswith("Copy of 'Saddle") for name in named] == [False, True]
        assert all(metrics.horizontalAdvance(name) <= limit for name in named)

    def test_a_catalogued_site_candidate_arriving_keeps_the_selection_and_the_edit(
        self, explorer, qapp
    ) -> None:
        candidates = _evidence_candidates()
        _show_candidates(explorer, qapp, candidates)
        explorer._candidates_table.selectRow(1)
        qapp.processEvents()
        explorer._u_edit.setValue(0.5)
        explorer._u_edit.editingFinished.emit()
        qapp.processEvents()
        edited = explorer.active_candidate_state()
        assert edited is not None

        # A site relaxed meanwhile on the exchange plane is listed above the edited row.
        exchange, line, idpp, voronoi, wyckoff = candidates
        catalogued = _catalogued_plane_candidate()
        explorer.set_hop_candidates(
            "hop-evidence",
            (exchange, catalogued, line, idpp, voronoi, wyckoff),
            hop_symmetry=HopSymmetry.CONSTRAINED,
            catalogue_sites=_catalogue_sites(),
        )
        qapp.processEvents()

        state = explorer.active_candidate_state()
        assert state is not None
        assert state.candidate is line
        assert state.cartesian_position_ang == pytest.approx(edited.cartesian_position_ang)
        assert "'Site B' · 48j" in _column(explorer._candidates_table, 0)

        # And it leaves again when the site is removed, still keeping the edit.
        explorer.set_hop_candidates(
            "hop-evidence", candidates, hop_symmetry=HopSymmetry.CONSTRAINED, catalogue_sites={}
        )
        qapp.processEvents()
        state = explorer.active_candidate_state()
        assert state is not None
        assert state.candidate is line
        assert state.cartesian_position_ang == pytest.approx(edited.cartesian_position_ang)

    def test_the_hop_line_counts_sampled_positions_only(self) -> None:
        exchange, line, idpp, voronoi, wyckoff = _evidence_candidates()
        sampled = (exchange, line, idpp, voronoi, wyckoff)
        catalogued = replace(_catalogued_plane_candidate(), site=exchange.site)
        merged = replace(
            exchange, generating_methods=(*exchange.generating_methods, "catalogue_site")
        )

        # A candidate listed only for a catalogued site was not sampled; a sampled one the
        # catalogue also found still was.
        assert hop_symmetry_text(HopSymmetry.CONSTRAINED, (*sampled, catalogued)) == (
            hop_symmetry_text(HopSymmetry.CONSTRAINED, sampled)
        )
        assert hop_symmetry_text(HopSymmetry.CONSTRAINED, (merged, *sampled[1:])) == (
            hop_symmetry_text(HopSymmetry.CONSTRAINED, sampled)
        )

    def test_the_kept_selection_is_the_periodic_copy_the_user_chose(self, explorer, qapp) -> None:
        exchange, line, idpp, voronoi, wyckoff = _evidence_candidates()
        # The same wrapped point a cell further along the hop.
        further = replace(line, unwrapped_fractional_position=(0.5, 1.4, 0.25))
        candidates = (exchange, line, further, idpp, voronoi, wyckoff)
        _show_candidates(explorer, qapp, candidates)
        row = next(i for i, c in enumerate(explorer._candidates) if c is further)
        explorer._candidates_table.selectRow(row)
        qapp.processEvents()
        explorer._u_edit.setValue(0.5)
        explorer._u_edit.editingFinished.emit()
        qapp.processEvents()
        edited = explorer.active_candidate_state()
        assert edited is not None and edited.candidate is further

        explorer.set_hop_candidates(
            "hop-evidence",
            (exchange, _catalogued_plane_candidate(), *candidates[1:]),
            hop_symmetry=HopSymmetry.CONSTRAINED,
            catalogue_sites=_catalogue_sites(),
        )
        qapp.processEvents()

        state = explorer.active_candidate_state()
        assert state is not None
        assert state.candidate is further
        assert state.cartesian_position_ang == pytest.approx(edited.cartesian_position_ang)

    def test_switching_hops_shows_every_main_candidate_of_the_new_hop(self, explorer, qapp) -> None:
        # One main candidate and four collapsed extras, then a hop with three main ones:
        # the rows the first hop hid must not stay hidden.
        candidates = _evidence_candidates()
        seed = {
            "generating_methods": ("voronoi_aperture",),
            "source": "voronoi_aperture",
            "exchanges_endpoints": False,
            "endpoint_fixing_operations": (),
            "site": _SEED,
        }
        few_main = (candidates[0], *(replace(cand, **seed) for cand in candidates[1:]))
        common = {
            "start_fractional": (0.5, 0.25, 0.25),
            "end_fractional": (0.5, 0.75, 0.25),
            "structure": _cubic_host(),
            "hop_symmetry": HopSymmetry.CONSTRAINED,
        }
        explorer.set_hops(
            [
                ExplorerHopOption(key="hop-a", label="hop a", candidates=few_main, **common),
                ExplorerHopOption(key="hop-b", label="hop b", candidates=candidates, **common),
            ]
        )
        qapp.processEvents()
        table = explorer._candidates_table
        assert [row for row in range(table.rowCount()) if not table.isRowHidden(row)] == [0]

        explorer._hop_combo.setCurrentIndex(1)
        qapp.processEvents()
        assert [row for row in range(table.rowCount()) if not table.isRowHidden(row)] == [0, 1, 2]

    def test_reapplying_a_hop_s_candidates_keeps_the_edited_candidate(self, explorer, qapp) -> None:
        # The science order puts a geometric extra ahead of the IDPP seed; the chooser
        # shows it under Details. The same answer again must not rebuild the list.
        exchange, line, idpp, voronoi, wyckoff = _evidence_candidates()
        science_order = (exchange, line, voronoi, idpp, wyckoff)
        _show_candidates(explorer, qapp, science_order)
        explorer._candidates_table.selectRow(1)
        qapp.processEvents()
        # Move the line candidate along its free coordinate.
        explorer._u_edit.setValue(0.5)
        explorer._u_edit.editingFinished.emit()
        qapp.processEvents()
        edited = explorer.active_candidate_state()
        assert edited is not None and edited.candidate_index == 1
        assert edited.cartesian_position_ang != pytest.approx(
            science_order[1].cartesian_position_ang
        )

        explorer.set_hop_candidates(
            "hop-evidence", science_order, selected_index=1, hop_symmetry=HopSymmetry.CONSTRAINED
        )
        qapp.processEvents()

        assert explorer.active_candidate_state() == edited


class _StubJudge:
    """Judges every moved position as a mirror point that swaps the sites."""

    def __init__(self) -> None:
        self.positions: list[tuple[float, ...]] = []

    def judge(self, unwrapped_fractional, *, label: bool = True) -> PositionSymmetry:
        self.positions.append(tuple(unwrapped_fractional))
        return self.answer()

    def answer(self) -> PositionSymmetry:
        return PositionSymmetry(
            site=SiteJudgement(
                verdict=SiteVerdict.EXCHANGE_PLANE,
                free_force_components=2,
                along_hop_force_zero=True,
                operation_count=2,
                swaps_endpoints=True,
            ),
            wyckoff_label="8j",
            site_symmetry_symbol="m",
        )


class _LabellingStubJudge(_StubJudge):
    """A stub judge that records whether each call looked up the Wyckoff label."""

    def __init__(self) -> None:
        super().__init__()
        self.labels: list[bool] = []

    def judge(self, unwrapped_fractional, *, label: bool = True) -> PositionSymmetry:
        self.positions.append(tuple(unwrapped_fractional))
        self.labels.append(label)
        answer = self.answer()
        if label:
            return answer
        return replace(answer, wyckoff_label="", site_symmetry_symbol=None, labelled=False)


def _drag_the_line_candidate(explorer, qapp, judge) -> None:
    """Drag the line candidate three steps, with the label lookup still pending after.

    The widget looks the label up once the position has been still for its debounce
    interval, so on a slow runner a step that takes longer than that would count as a
    pause. The interval is lengthened for the drag and put back after the last step,
    which restarts the pending lookup with the widget's own interval.
    """
    exchange, line, idpp, voronoi, wyckoff = _evidence_candidates()
    _show_candidates(explorer, qapp, (exchange, replace(line, site_judge=judge), idpp))
    explorer._candidates_table.selectRow(1)
    qapp.processEvents()
    timer = explorer._label_debounce_timer
    interval = timer.interval()
    timer.setInterval(600_000)
    for _step in range(3):
        explorer._u_slider.setValue(explorer._u_slider.value() + 5)
        qapp.processEvents()
    timer.setInterval(interval)


class _UndeterminedJudge(_StubJudge):
    def answer(self) -> PositionSymmetry:
        return PositionSymmetry(
            site=SiteJudgement(verdict=SiteVerdict.SYMMETRY_UNDETERMINED),
            wyckoff_label="",
            site_symmetry_symbol=None,
        )


def _reclassify_state(candidate, *, moved: bool = False):
    from mufinder.app.transition_state_explorer_widget import ExplorerCandidateState

    cart = tuple(
        v + (0.2 if moved and i == 2 else 0.0)
        for i, v in enumerate(candidate.cartesian_position_ang)
    )
    return ExplorerCandidateState(
        hop_key="hop",
        candidate_index=0,
        candidate=candidate,
        locus_coordinates_ang=(0.2,) if moved else (0.0,),
        fractional_position=candidate.fractional_position,
        unwrapped_fractional_position=candidate.unwrapped_fractional_position,
        cartesian_position_ang=cart,
        clearance_ang=1.0,
        uep_potential_ev=None,
        hop_angle_deg=None,
        path_length_ang=None,
        reaction_coordinate=None,
        lateral_offset_ang=None,
    )


class TestTransitionStateExplorerDraggingJudgesAndReclassify:
    def test_dragging_judges_each_step_and_looks_the_label_up_once_it_settles(
        self, explorer, qapp
    ) -> None:
        judge = _LabellingStubJudge()
        _drag_the_line_candidate(explorer, qapp, judge)
        table = explorer._candidates_table

        # Each step judges the verdict; none waits on the host-symmetry search for a label.
        assert len(judge.labels) == 3 and not any(judge.labels)
        assert explorer._label_debounce_timer.isActive()
        assert table.item(1, 1).text() == "Exchange plane"
        assert table.item(1, 0).text().startswith("8g")

        assert pump_until(lambda: table.item(1, 0).text().startswith("8j"), timeout=2.0)
        assert judge.labels == [False, False, False, True]
        assert explorer.active_candidate_state().position_symmetry.labelled

    def test_saving_mid_drag_looks_the_label_up_first(self, explorer, qapp) -> None:
        judge = _LabellingStubJudge()
        _drag_the_line_candidate(explorer, qapp, judge)
        payloads: list[TransitionStateSavePayload] = []
        explorer.save_transition_state_requested.connect(payloads.append)

        explorer._save_ts_button.click()

        (payload,) = payloads
        assert payload.wyckoff_label == "8j" and payload.site_symmetry_symbol == "m"

    def test_a_moved_candidate_is_judged_where_it_is_and_saved_with_that_evidence(
        self, explorer, qapp
    ) -> None:
        exchange, line, idpp, voronoi, wyckoff = _evidence_candidates()
        judge = _StubJudge()
        movable = replace(line, site_judge=judge)
        _show_candidates(explorer, qapp, (exchange, movable, idpp, voronoi, wyckoff))
        table = explorer._candidates_table
        table.selectRow(1)
        qapp.processEvents()
        assert table.item(1, 1).text() == "Line through both sites"
        assert not judge.positions

        explorer._u_edit.setValue(0.5)
        explorer._u_edit.editingFinished.emit()
        qapp.processEvents()

        # The verdict, the element named and the Wyckoff label follow the position, and so
        # does the position the name is given for.
        state = explorer.active_candidate_state()
        assert state.displayed_candidate.fractional_position == state.fractional_position
        assert judge.positions
        assert table.item(1, 1).text() == "Exchange plane"
        assert table.item(1, 0).text().startswith("8j")
        assert explorer._verdict_card.title_label.text() == "Exchange plane"
        assert table.item(1, 1).toolTip().endswith("Started from Wyckoff position.")

        payloads: list[TransitionStateSavePayload] = []
        explorer.save_transition_state_requested.connect(payloads.append)
        explorer._save_ts_button.click()
        (payload,) = payloads
        assert payload.wyckoff_label == "8j" and payload.site_symmetry_symbol == "m"
        assert payload.exchanges_endpoints is True and payload.stabilizer_order == 2
        # The relaxation constraint and the methods stay the candidate's.
        assert payload.locus_dimension == 1 and payload.source == movable.source
        assert payload.constraint_normals_cartesian == tuple(
            tuple(row) for row in movable.locus.constraint_normals_cartesian.tolist()
        )

        # Selecting another row puts this one back as it was found.
        table.selectRow(0)
        qapp.processEvents()
        assert table.item(1, 1).text() == "Line through both sites"
        assert table.item(1, 0).text().startswith("8g")

    def test_a_moved_candidate_whose_symmetry_is_unknown_is_saved_as_unknown(
        self, explorer, qapp
    ) -> None:
        exchange, line, idpp, voronoi, wyckoff = _evidence_candidates()
        movable = replace(line, site_judge=_UndeterminedJudge())
        _show_candidates(explorer, qapp, (exchange, movable, idpp, voronoi, wyckoff))
        explorer._candidates_table.selectRow(1)
        qapp.processEvents()
        explorer._u_edit.setValue(0.5)
        explorer._u_edit.editingFinished.emit()
        qapp.processEvents()

        assert explorer._candidates_table.item(1, 1).text() == "Symmetry undetermined"
        payloads: list[TransitionStateSavePayload] = []
        explorer.save_transition_state_requested.connect(payloads.append)
        explorer._save_ts_button.click()
        (payload,) = payloads
        # Not identity-only: nothing is known of the operations there.
        assert payload.stabilizer_order is None and payload.exchanges_endpoints is None
        assert payload.wyckoff_label == "" and payload.site_symmetry_symbol is None

    def test_an_unmoved_candidate_of_unknown_symmetry_is_saved_as_unknown(
        self, explorer, qapp
    ) -> None:
        exchange, *_rest = _evidence_candidates()
        unknown = replace(exchange, site=SiteJudgement(verdict=SiteVerdict.SYMMETRY_UNDETERMINED))
        _show_candidates(explorer, qapp, (unknown,), HopSymmetry.UNDETERMINED)

        payloads: list[TransitionStateSavePayload] = []
        explorer.save_transition_state_requested.connect(payloads.append)
        explorer._save_ts_button.click()
        (payload,) = payloads
        assert payload.stabilizer_order is None and payload.exchanges_endpoints is None

    def test_a_moved_seed_is_named_by_the_position_it_is_on(self, explorer, qapp) -> None:
        exchange, line, idpp, voronoi, wyckoff = _evidence_candidates()
        movable = replace(idpp, site_judge=_StubJudge())
        _show_candidates(explorer, qapp, (exchange, line, movable, voronoi, wyckoff))
        table = explorer._candidates_table
        table.selectRow(2)
        qapp.processEvents()
        assert table.item(2, 0).text() == "IDPP midpoint"

        explorer._frac_edits[0].setValue(0.55)
        explorer._frac_edits[0].editingFinished.emit()
        qapp.processEvents()

        state = explorer.active_candidate_state()
        assert table.item(2, 0).text().startswith("8j · ")
        assert "IDPP" not in table.item(2, 0).text()
        assert state.displayed_candidate.fractional_position == state.fractional_position
        assert table.item(2, 1).toolTip().endswith("Started from linear midpoint (IDPP fell back).")

    def test_a_general_seed_is_named_general_only_when_its_symmetry_is_known(self) -> None:
        from mufinder.app.transition_state_explorer_widget import _candidate_display_name

        seed = replace(
            make_transition_state_candidate(dim=3, wyckoff="", sym=None, source="wyckoff"),
            site=_SEED,
        )
        undetermined = replace(seed, site=SiteJudgement(verdict=SiteVerdict.SYMMETRY_UNDETERMINED))

        assert _candidate_display_name(seed).startswith("General · (")
        assert _candidate_display_name(undetermined).startswith("(")
        assert "General" not in _candidate_display_name(undetermined)

    def test_the_card_names_the_initial_site_before_the_final_site(self) -> None:
        from mufinder.app.transition_state_explorer_widget import candidate_verdict_sentence

        site = SiteJudgement(
            verdict=SiteVerdict.GEOMETRIC_SEED,
            free_force_components=3,
            operation_count=2,
            endpoint_elements=(
                EndpointElement(OperationKind.ROTATION, 2, "final"),
                EndpointElement(OperationKind.MIRROR, 1, "initial"),
            ),
        )
        sentence = candidate_verdict_sentence(
            replace(make_transition_state_candidate(dim=3, wyckoff="", sym=None), site=site)
        )

        initial = sentence.index("This mirror contains the initial site.")
        final = sentence.index("This twofold axis passes through the final site.")
        assert initial < final

    def test_the_verdict_card_grows_for_a_longer_than_usual_sentence(self, explorer, qapp) -> None:
        many_notes = SiteJudgement(
            verdict=SiteVerdict.NOT_A_DIRECT_SADDLE,
            exclusion=Exclusion.PAIR_MOVED,
            moving_operation=(OperationKind.ROTATION, 4),
            free_force_components=0,
            along_hop_force_zero=True,
            endpoint_elements=tuple(
                EndpointElement(kind, order, endpoint)
                for kind, order in (
                    (OperationKind.MIRROR, 1),
                    (OperationKind.ROTATION, 4),
                    (OperationKind.ROTATION, 3),
                )
                for endpoint in ("initial", "final")
            ),
            operation_count=48,
        )
        exchange, *_rest = _evidence_candidates()
        _show_candidates(explorer, qapp, (replace(exchange, site=many_notes, clearance_ang=0.6),))
        explorer.resize(900, 700)
        explorer.show()
        qapp.processEvents()
        label = explorer._verdict_card.sentence_label
        assert label.text().count("site.") >= 6
        assert label.height() >= label.heightForWidth(label.width())

    @pytest.mark.parametrize("light_theme_at_text_scale", [1.0], indirect=True)
    @pytest.mark.parametrize("size", [(1180, 820), (1160, 776)])
    def test_the_symmetry_verdicts_fit_the_chooser_at_its_usual_sizes(
        self, qapp, light_theme_at_text_scale, size
    ) -> None:
        from PySide6.QtWidgets import QStyle

        from mufinder.app.energy_barriers_dialogs import ChooseTransitionStateDialog

        dialog = ChooseTransitionStateDialog()
        explorer = dialog.explorer
        try:
            dialog.resize(*size)
            dialog.show()
            exchange, line, idpp, voronoi, wyckoff = _evidence_candidates()
            widest = replace(
                wyckoff,
                site=SiteJudgement(verdict=SiteVerdict.PLANE_THROUGH_BOTH_SITES, operation_count=2),
            )
            undetermined = replace(
                idpp, site=SiteJudgement(verdict=SiteVerdict.SYMMETRY_UNDETERMINED)
            )
            _show_candidates(explorer, qapp, (exchange, line, widest, undetermined))
            qapp.processEvents()
            table = explorer._candidates_table
            margin = table.style().pixelMetric(QStyle.PixelMetric.PM_FocusFrameHMargin) + 1
            for row in range(table.rowCount()):
                needed = (
                    table.fontMetrics().horizontalAdvance(table.item(row, 1).text()) + 2 * margin
                )
                assert table.columnWidth(1) >= needed
            assert table.horizontalScrollBar().maximum() == 0
            # The card is tall enough for its longest text at this width.
            card = explorer._verdict_card
            assert card.isVisible()
            assert card.sentence_label.height() >= card.sentence_label.heightForWidth(
                card.sentence_label.width()
            )
        finally:
            explorer.shutdown()
            dialog.close()
            dialog.deleteLater()
            qapp.processEvents()

    @pytest.mark.parametrize("light_theme_at_text_scale", [1.0], indirect=True)
    @pytest.mark.parametrize(
        ("size", "rows", "viewer_height"),
        [((1180, 820), 9, 342), ((1160, 776), 8, 298)],
    )
    def test_the_chooser_shows_most_candidates_above_the_card(
        self, qapp, light_theme_at_text_scale, size, rows, viewer_height
    ) -> None:
        from mufinder.app.energy_barriers_dialogs import ChooseTransitionStateDialog

        exchange, line, idpp, voronoi, wyckoff = _evidence_candidates()
        planes = tuple(
            replace(
                make_transition_state_candidate(
                    dim=2, frac=(0.5, 0.5, 0.05 * index), wyckoff="16m", sym="..m"
                ),
                hop_distance_ang=0.05 * index,
                site=_EXCHANGE_AXIS,
            )
            for index in range(12)
        )
        dialog = ChooseTransitionStateDialog()
        explorer = dialog.explorer
        try:
            dialog.resize(*size)
            dialog.show()
            # Planes, the tallest controls under the card, with seeds behind the toggle.
            _show_candidates(explorer, qapp, (*planes, idpp, voronoi))
            table = explorer._candidates_table
            assert explorer._details_toggle.isVisible()
            heights = set()
            for row in range(4):
                table.selectRow(row)
                qapp.processEvents()
                heights.add((explorer._verdict_card.height(), table.height()))
            # Moving between ordinary rows moves nothing.
            assert len(heights) == 1
            table.selectRow(0)
            table.scrollToTop()
            qapp.processEvents()
            viewport = table.viewport().rect()
            full = [
                row
                for row in range(table.rowCount())
                if not table.isRowHidden(row)
                and viewport.contains(table.visualRect(table.model().index(row, 0)))
            ]
            assert len(full) >= rows
            # The candidate controls' minimum width depends on the font and style.
            # The viewer takes the rest, at least half the available width.
            splitter = explorer._main_splitter
            available = splitter.width() - splitter.handleWidth()
            assert explorer._viewer.width() == available - explorer._candidates_pane.minimumWidth()
            assert explorer._viewer.width() * 2 >= available
            assert explorer._viewer.height() == viewer_height
            assert table.horizontalScrollBar().maximum() == 0
            # The saved transition states' actions stay on one line, reclassify last.
            bar = explorer._reclassify_site_button.parentWidget()
            buttons = bar.findChildren(QPushButton)
            assert buttons[-1] is explorer._reclassify_site_button
            assert len({button.y() for button in buttons}) == 1
            assert all(button.width() >= button.sizeHint().width() for button in buttons)
        finally:
            explorer.shutdown()
            dialog.close()
            dialog.deleteLater()
            qapp.processEvents()

    @pytest.mark.parametrize("light_theme_at_text_scale", [1.0], indirect=True)
    @pytest.mark.parametrize("size", [(1180, 820), (1160, 776)])
    def test_the_viewer_runs_the_full_height_and_stays_put_between_kinds(
        self, qapp, light_theme_at_text_scale, size
    ) -> None:
        from PySide6.QtCore import QPoint

        from mufinder.app.energy_barriers_dialogs import ChooseTransitionStateDialog

        exchange, line, idpp, voronoi, wyckoff = _evidence_candidates()
        plane = replace(
            make_transition_state_candidate(dim=2, frac=(0.5, 0.5, 0.2), wyckoff="16m", sym="..m"),
            hop_distance_ang=0.2,
            site=_EXCHANGE_AXIS,
        )
        dialog = ChooseTransitionStateDialog()
        explorer = dialog.explorer
        try:
            dialog.resize(*size)
            dialog.show()
            # A point, a line, a plane and a 3D seed: every arrangement of the locus rows.
            _show_candidates(explorer, qapp, (exchange, line, plane, idpp))
            table = explorer._candidates_table
            viewer = explorer._viewer
            profile = explorer._profile_plot
            pane = explorer._candidates_pane
            geometry = set()
            for row in range(table.rowCount()):
                table.selectRow(row)
                qapp.processEvents()
                origin = viewer.mapTo(dialog, QPoint(0, 0))
                geometry.add((origin.x(), origin.y(), viewer.width(), viewer.height()))
                for button in (
                    explorer._save_ts_button,
                    explorer._snap_clearance_button,
                    explorer._snap_uep_button,
                ):
                    assert button.width() >= button.sizeHint().width(), button.text()
                for slider in (explorer._u_slider, explorer._v_slider):
                    assert slider.isHidden() or slider.width() >= 110
            # The viewer does not move between a point, a line and a plane.
            assert len(geometry) == 1
            # The locus controls live in the candidate column: the viewer column runs the
            # explorer's full height, and the profile keeps its height so the viewer takes
            # the rest.
            assert explorer._right_splitter.height() == pane.height()
            assert profile.height() == 155
            assert viewer.height() == pane.height() - profile.height() - (
                explorer._right_splitter.handleWidth()
            )
            assert pane.isAncestorOf(explorer._save_ts_button)
            assert pane.isAncestorOf(explorer._frac_edits[0])
            assert table.horizontalScrollBar().maximum() == 0
        finally:
            explorer.shutdown()
            dialog.close()
            dialog.deleteLater()
            qapp.processEvents()

    def test_a_moved_candidate_s_tooltip_says_where_it_started(self, explorer, qapp) -> None:
        _show_evidence_hop(explorer, qapp)
        table = explorer._candidates_table
        table.selectRow(1)
        qapp.processEvents()
        assert table.item(1, 1).toolTip().endswith("Found by Wyckoff position.")

        explorer._u_edit.setValue(0.5)
        explorer._u_edit.editingFinished.emit()
        qapp.processEvents()

        assert table.item(1, 1).toolTip().endswith("Started from Wyckoff position.")

    def test_a_candidate_under_the_clearance_floor_says_so_and_stays_selectable(
        self, explorer, qapp
    ) -> None:
        exchange, line, idpp, voronoi, wyckoff = _evidence_candidates()
        too_close = replace(exchange, clearance_ang=0.6)
        _show_candidates(explorer, qapp, (line, idpp, voronoi, wyckoff, too_close))
        table = explorer._candidates_table
        row = explorer._candidates.index(too_close)

        assert table.item(row, 3).toolTip() == TOO_CLOSE_TEXT
        assert TOO_CLOSE_TEXT in table.item(row, 1).toolTip()
        assert table.item(0, 3).toolTip() == ""
        assert not table.isRowHidden(row)
        table.selectRow(row)
        qapp.processEvents()
        state = explorer.active_candidate_state()
        assert state.candidate_index == row
        # Selected, the row shows the live clearance, clear of the floor here: its notes say
        # why it is ranked last without contradicting the number shown.
        assert state.clearance_ang >= 0.8
        assert table.item(row, 3).toolTip() == RANKED_LAST_TEXT
        assert RANKED_LAST_TEXT in table.item(row, 1).toolTip()
        assert explorer._verdict_card.sentence_label.text().endswith(RANKED_LAST_TEXT)

        # Back to discovery's clearance once another row is selected.
        table.selectRow(0)
        qapp.processEvents()
        assert table.item(row, 3).toolTip() == TOO_CLOSE_TEXT

    def test_the_reclassify_offer_names_the_first_stopping_site_or_says_why_not(self) -> None:
        from mufinder.app.transition_state_explorer_widget import (
            RECLASSIFY_ALREADY_TEXT,
            RECLASSIFY_ENDPOINT_KEPT_TEXT,
            RECLASSIFY_ENDPOINT_STALE_TEXT,
            RECLASSIFY_ENDPOINT_TOOLTIP,
            RECLASSIFY_HOP_NOT_VALID_TEXT,
            RECLASSIFY_MOVED_TEXT,
            RECLASSIFY_NO_SITE_TEXT,
            RECLASSIFY_SITE_TOOLTIP,
            reclassify_site_offer,
        )

        exchange, *_rest = _evidence_candidates()
        ts = CatalogueSiteNote(name="TS 1", is_transition_state=True)
        sites = _catalogue_sites(ts=ts)

        def offer(matches, *, moved=False, notes=sites, hop_not_valid=False):
            candidate = replace(exchange, catalogue_matches=tuple(matches))
            return reclassify_site_offer(
                _reclassify_state(candidate, moved=moved), notes, hop_not_valid=hop_not_valid
            )

        # A transition state listed first: the first stopping site is the one offered.
        first = offer([CatalogueMatch("ts", 0.0, False), CatalogueMatch("site-b", 0.01, False)])
        assert first.enabled and first.site_key == "site-b"
        assert first.tooltip == RECLASSIFY_SITE_TOOLTIP.format(where="at", name="Site B")
        copy = offer([CatalogueMatch("site-c", 0.05, True), CatalogueMatch("site-b", 0.06, False)])
        assert copy.site_key == "site-c"
        assert copy.tooltip.startswith(
            "Reclassify catalogued stopping site 'Site C', a symmetry copy of which is at the "
        )
        # One of the hop's own sites takes a hop with no NEB job with it, and says so.
        stale_final = replace(sites["final"], reclassify_stales_hop=True)
        endpoint = offer(
            [CatalogueMatch("final", 0.03, True)], notes={**sites, "final": stale_final}
        )
        assert endpoint.site_key == "final"
        assert endpoint.tooltip == RECLASSIFY_ENDPOINT_TOOLTIP.format(
            endpoint="final site", name="Site 1", hop=RECLASSIFY_ENDPOINT_STALE_TEXT
        )
        kept = offer([CatalogueMatch("final", 0.03, True)])
        assert kept.tooltip == RECLASSIFY_ENDPOINT_TOOLTIP.format(
            endpoint="final site", name="Site 1", hop=RECLASSIFY_ENDPOINT_KEPT_TEXT
        )

        # Each reason it cannot.
        assert offer([]).tooltip == RECLASSIFY_NO_SITE_TEXT
        assert not offer([]).enabled
        assert reclassify_site_offer(None, sites).tooltip == RECLASSIFY_NO_SITE_TEXT
        moved = offer([CatalogueMatch("site-b", 0.01, False)], moved=True)
        assert (moved.enabled, moved.tooltip) == (False, RECLASSIFY_MOVED_TEXT)
        already = offer([CatalogueMatch("ts", 0.0, False)])
        assert (already.enabled, already.tooltip) == (
            False,
            RECLASSIFY_ALREADY_TEXT.format(name="TS 1"),
        )
        refused = offer(
            [CatalogueMatch("site-b", 0.01, False)],
            notes=_catalogue_sites(
                **{"site-b": CatalogueSiteNote(name="Site B", reclassify_refusal="Not today.")}
            ),
        )
        assert (refused.enabled, refused.tooltip) == (False, "Not today.")
        not_valid = offer([CatalogueMatch("site-b", 0.01, False)], hop_not_valid=True)
        assert (not_valid.enabled, not_valid.tooltip) == (False, RECLASSIFY_HOP_NOT_VALID_TEXT)

    def test_the_reclassify_button_acts_on_the_selected_candidate_not_the_saved_table(
        self, explorer, qapp
    ) -> None:
        from mufinder.app.transition_state_explorer_widget import (
            RECLASSIFY_MOVED_TEXT,
            RECLASSIFY_NO_SITE_TEXT,
            RECLASSIFY_SITE_TEXT,
        )

        exchange, line, idpp, voronoi, wyckoff = _evidence_candidates()
        matched = replace(line, catalogue_matches=(CatalogueMatch("site-b", 0.01, False),))
        explorer.set_hops(
            [
                ExplorerHopOption(
                    key="hop-evidence",
                    label="Site 1 → Site 1",
                    start_fractional=(0.5, 0.25, 0.25),
                    end_fractional=(0.5, 0.75, 0.25),
                    structure=_cubic_host(),
                    candidates=(exchange, matched, idpp, voronoi, wyckoff),
                    hop_symmetry=HopSymmetry.CONSTRAINED,
                    catalogue_sites=_catalogue_sites(),
                )
            ]
        )
        explorer.set_saved_transition_states(_sample_saved_rows())
        qapp.processEvents()
        button = explorer._reclassify_site_button
        assert button.text() == RECLASSIFY_SITE_TEXT
        assert button.accessibleName() == "Reclassify site as transition state"
        requests: list[tuple[str, str]] = []
        explorer.reclassify_site_requested.connect(lambda *args: requests.append(args))

        table = explorer._candidates_table
        row = explorer._candidates.index(matched)
        table.selectRow(row)
        qapp.processEvents()
        assert button.isEnabled()
        # The saved transition states' selection does not change it.
        for selected in (0, -1):
            if selected < 0:
                explorer._saved_table.clearSelection()
            else:
                explorer._saved_table.selectRow(selected)
            qapp.processEvents()
            assert button.isEnabled()
        button.click()
        assert requests == [("hop-evidence", "site-b")]

        # Moved, the candidate is no longer the position matched.
        explorer._u_edit.setValue(0.5)
        explorer._u_edit.editingFinished.emit()
        qapp.processEvents()
        assert not button.isEnabled()
        assert button.toolTip() == RECLASSIFY_MOVED_TEXT

        table.selectRow(explorer._candidates.index(exchange))
        qapp.processEvents()
        assert not button.isEnabled()
        assert button.toolTip() == RECLASSIFY_NO_SITE_TEXT
        button.click()
        assert requests == [("hop-evidence", "site-b")]
