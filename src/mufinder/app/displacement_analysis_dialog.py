"""Dialog for inspecting host-ion displacements around a relaxed muon site."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from uuid import UUID

from ase.data import atomic_numbers
from ase.data.colors import jmol_colors
from matplotlib import colors as mcolors
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialogButtonBox,
    QFrame,
    QGridLayout,
    QLabel,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.atomic_structure_viewer import (
    AtomicStructureViewer,
    MUON_VIEWER_RADIUS_ANG,
    viewer_atom_style_for_species,
)
from mufinder.app.plot_canvas import PlotFrame, create_plot_canvas
from mufinder.app.screen_utils import clamped_size
from mufinder.app.theme import (
    current_palette,
    plot_series_colours,
    style_hint_text,
    style_plot_axes,
    style_plot_legend,
    style_section_title,
)
from mufinder.app.viewer_dialog import StructureViewerDialog
from mufinder.domain.models import Structure
from mufinder.domain.photos import UNDISTORTED_OPACITY, UndistortedAtoms
from mufinder.science.relaxation_analysis import (
    DisplacementAnalysisResult,
    RelaxedMuonSite,
    analyze_displacements,
    host_atom_rows,
    normalize_site_energies,
)


def _viewer_species_color(species: str) -> str:
    key = str(species).strip()
    number = atomic_numbers.get(key)
    if number is None:
        number = atomic_numbers.get(key.capitalize())
    if number is None:
        return current_palette().accent
    return mcolors.to_hex(np.asarray(jmol_colors[int(number)], dtype=float))


class DisplacementAnalysisDialog(StructureViewerDialog):
    """Inspect host-ion displacements around a relaxed muon site."""

    def __init__(
        self,
        *,
        workspace_name: str,
        sites: Sequence[RelaxedMuonSite],
        structures_by_id: Mapping[UUID, Structure],
        comparison_options: Sequence[tuple[UUID, str, bool]],
        default_comparison_id: UUID | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Analyse displacements - {workspace_name}")
        self.resize(clamped_size(self, 1180, 780))
        self.setMinimumSize(920, 620)
        self._sites = normalize_site_energies(sites)
        self._structures = dict(structures_by_id)
        self._comparison_options = list(comparison_options)
        self._default_comparison_id = default_comparison_id
        self._result: DisplacementAnalysisResult | None = None
        self._site_combo = QComboBox(self)
        self._comparison_combo = QComboBox(self)
        self._message = QLabel("", self)
        self._message.setWordWrap(True)
        style_hint_text(self._message)
        # Parentless so the native VTK render windows realize at their final
        # laid-out position on first show, not under the dialog at the origin.
        # See RelaxationClusteringDialog for the Windows reparent-desync rationale.
        self._viewer = self.hold_viewer(AtomicStructureViewer())
        self._figure, self._canvas = create_plot_canvas(figsize=(5.6, 4.0), transparent=True)
        self._build_ui()
        self._populate()
        self._connect()
        self._refresh()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        title = QLabel("Displacements", self)
        style_section_title(title)
        layout.addWidget(title)
        controls = QFrame(self)
        controls.setObjectName("analysisSliderPanel")
        form = QGridLayout(controls)
        form.setContentsMargins(14, 12, 14, 12)
        form.setHorizontalSpacing(12)
        form.addWidget(QLabel("Muon site", controls), 0, 0)
        form.addWidget(self._site_combo, 0, 1)
        form.addWidget(QLabel("Comparison host", controls), 0, 2)
        form.addWidget(self._comparison_combo, 0, 3)
        form.setColumnStretch(1, 1)
        form.setColumnStretch(3, 1)
        layout.addWidget(controls)
        layout.addWidget(self._message)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setChildrenCollapsible(False)
        self._viewer.setMinimumHeight(320)
        splitter.addWidget(self._viewer)
        right = QWidget(splitter)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self._plot_frame = PlotFrame(self._canvas, title="Displacements", parent=right)
        right_layout.addWidget(self._plot_frame, 1)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _populate(self) -> None:
        self._site_combo.clear()
        for index, site in enumerate(self._sites, start=1):
            self._site_combo.addItem(f"Site {index} - {site.job_label}", index - 1)
        self._comparison_combo.clear()
        for structure_id, label, blocked in self._comparison_options:
            self._comparison_combo.addItem(label, str(structure_id))
            item_index = self._comparison_combo.count() - 1
            if blocked:
                model_item = self._comparison_combo.model().item(item_index)
                if model_item is not None:
                    model_item.setEnabled(False)
                    model_item.setToolTip(
                        "Free-cell pristine relaxations cannot be used for displacement analysis."
                    )
        if self._default_comparison_id is not None:
            index = self._comparison_combo.findData(str(self._default_comparison_id))
            if index >= 0:
                self._comparison_combo.setCurrentIndex(index)

    def _connect(self) -> None:
        self._site_combo.currentIndexChanged.connect(lambda *_: self._refresh())
        self._comparison_combo.currentIndexChanged.connect(lambda *_: self._refresh())

    def _selected_site(self) -> RelaxedMuonSite | None:
        index = self._site_combo.currentData()
        try:
            return self._sites[int(index)]
        except (TypeError, ValueError, IndexError):
            return None

    def _selected_comparison(self) -> Structure | None:
        raw = self._comparison_combo.currentData()
        try:
            return self._structures.get(UUID(str(raw)))
        except (TypeError, ValueError):
            return None

    def _refresh(self) -> None:
        site = self._selected_site()
        comparison = self._selected_comparison()
        if site is None or comparison is None:
            self._message.setText("Choose a muon site and a comparison structure.")
            return
        relaxed = self._structures.get(site.structure_id)
        if relaxed is None:
            self._message.setText("The relaxed structure for this site is no longer available.")
            return
        try:
            result = analyze_displacements(
                relaxed_structure=relaxed,
                comparison_structure=comparison,
                muon_fractional_position=site.folded_fractional_position,
            )
        except Exception as exc:  # noqa: BLE001
            self._message.setText(str(exc))
            return
        self._result = result
        self._message.setText(" ".join(result.warnings) if result.warnings else "")
        self._render_viewer(relaxed, result, site)
        self._render_plot(result)

    @staticmethod
    def _structure_contains_muon(structure: Structure) -> bool:
        return any(str(species).strip().casefold().endswith(":mu") for species in structure.species)

    def _render_viewer(
        self, relaxed: Structure, result: DisplacementAnalysisResult, site: RelaxedMuonSite
    ) -> None:
        with self._viewer.batch_update():
            self._show_relaxed_site(relaxed, result, site)

    def _show_relaxed_site(
        self, relaxed: Structure, result: DisplacementAnalysisResult, site: RelaxedMuonSite
    ) -> None:
        self._viewer.set_structure(relaxed)
        comparison = result.comparison_structure
        # The analysis counts the relaxed atoms without the muon.
        host_rows = host_atom_rows(relaxed)
        partners = {
            point.comparison_index: host_rows[point.relaxed_index] for point in result.points
        }
        comp_lattice = np.asarray(comparison.lattice_vectors, dtype=float)
        comparison_positions = (
            np.asarray(comparison.fractional_positions, dtype=float) @ comp_lattice
        ).tolist()
        comparison_colors, comparison_radii = viewer_atom_style_for_species(comparison.species)
        overlays = [
            {
                "positions": comparison_positions,
                "colors": comparison_colors.tolist(),
                "radii": comparison_radii.tolist(),
                "alpha": UNDISTORTED_OPACITY,
                "undistorted": UndistortedAtoms(
                    species=tuple(str(species) for species in comparison.species),
                    fractional_positions=tuple(
                        (float(a), float(b), float(c))
                        for a, b, c in comparison.fractional_positions
                    ),
                    partners=tuple(partners.get(row) for row in range(len(comparison.species))),
                ),
            }
        ]
        if not self._structure_contains_muon(relaxed):
            overlays.append(
                {
                    "positions": [site.cartesian_position_ang],
                    "colors": [current_palette().accent],
                    "radii": [MUON_VIEWER_RADIUS_ANG * 1.25],
                    "alpha": 0.98,
                }
            )
        self._viewer.set_point_overlays(overlays)

    def _render_plot(self, result: DisplacementAnalysisResult) -> None:
        self._figure.clear()
        self._figure.patch.set_alpha(0.0)
        axis = self._figure.add_subplot(111)
        axis.set_facecolor(current_palette().bg_surface)
        species = sorted(set(point.species for point in result.points))
        for symbol in species:
            points = [point for point in result.points if point.species == symbol]
            axis.scatter(
                [point.distance_from_muon_ang for point in points],
                [point.radial_displacement_ang for point in points],
                label=symbol,
                color=_viewer_species_color(symbol),
                s=42,
                alpha=0.9,
            )
        axis.axhline(0.0, color=plot_series_colours().reference, linewidth=1.0)
        axis.set_xlabel("Distance from muon (Å)")
        axis.set_ylabel("Radial displacement (Å)")
        if species:
            # Beside the axes at the bottom, clear of the frame's pop-out button
            # in the top-right corner.
            legend = axis.legend(
                loc="lower left",
                bbox_to_anchor=(1.02, 0.0),
                borderaxespad=0.0,
                frameon=True,
            )
            style_plot_legend(legend, frame_alpha=0.96)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        style_plot_axes(axis, facecolor=current_palette().bg_surface, grid=False)
        self._canvas.draw_idle()
