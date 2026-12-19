"""Demagnetizing sample 3D preview canvas and shared option metadata."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget

from mufinder.app.atomic_structure_viewer import (
    _configure_transparent_pyvista_background,
    _pyvista_modules,
    _shutdown_pyvista_widget,
)
from mufinder.app.theme import current_palette
from mufinder.domain.text import dimensions_text, grid_text
from mufinder.science.demagnetization import DemagnetizationError, DemagnetizingSample

# Offered only for a sample given as voxels through the Python API.
DEMAG_VOXEL_GRID_OPTION = ("voxel_grid", "Voxel grid")

# The preview draws at most this many voxels, skipping evenly through larger grids.
_PREVIEW_MAX_VOXELS = 400_000

DEMAG_ORIENTATION_OPTIONS: tuple[tuple[str, str], ...] = (
    ("aligned", "Cartesian axes (x, y, z)"),
    ("directions", "Crystal directions"),
)

# Offered only for a sample whose rotation was saved without crystal directions.
DEMAG_SAVED_ROTATION_OPTION = ("saved", "Saved rotation")


def demag_sample_summary(sample: DemagnetizingSample) -> str:
    """Return a one-line description of a sample's shape, without its orientation."""

    shape = str(sample.shape).strip().lower()
    if shape == "ellipsoid":
        a, b, c = sample.semi_axes
        return f"Ellipsoid a={a:g}, b={b:g}, c={c:g}"
    if shape == "rectangular_prism":
        a, b, c = sample.prism_lengths
        return f"Rectangular prism {dimensions_text((a, b, c))}"
    if shape == "image_plate":
        if sample.plate_mask is None:
            return "No outline yet. Click 'From photo…' to outline the sample in a photo."
        width, height = sample.plate_size
        text = f"Plate from photo {dimensions_text((width, height, sample.plate_thickness))}"
        if sample.photo is not None and sample.photo.path:
            text += f" ({Path(sample.photo.path).name})"
        return text
    if shape == DEMAG_VOXEL_GRID_OPTION[0]:
        counts = "unset" if sample.voxels is None else grid_text(sample.voxels.shape)
        return f"Voxel grid {counts} voxels"
    return "No sample shape selected."


class _DemagnetizingPyVistaCanvas(QWidget):
    """PyVista preview canvas for demagnetizing sample shapes."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pv, qt_interactor = _pyvista_modules()
        if self._pv is None or qt_interactor is None:
            raise RuntimeError(
                "PyVista and pyvistaqt are required for demagnetizing-field visualisation."
            )
        self._sample: DemagnetizingSample | None = None
        self._lattice_vectors: np.ndarray | None = None
        # The last voxel surface and the shape it was built for: editing the
        # orientation only rotates it.
        self._voxel_mesh_cache: tuple[DemagnetizingSample, object] | None = None
        self._refreshing_theme = False
        self._closed = False
        self._style_signature = self._style_signature_for_current_palette()
        # auto_update=False disables pyvistaqt's always-on render_timer; we
        # render explicitly (draw_idle/plotter.render), so the ~5Hz timer is
        # pure CPU waste that runs even when this widget is not visible.
        self._plotter = qt_interactor(self, auto_update=False)
        _configure_transparent_pyvista_background(self._plotter)
        self._plotter.enable_parallel_projection()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._plotter)
        self.setMinimumSize(220, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    @staticmethod
    def _style_signature_for_current_palette() -> tuple[str, ...]:
        palette = current_palette()
        return (
            palette.bg_primary,
            palette.status_running,
            palette.accent,
            palette.success,
            palette.status_submitting,
        )

    def set_sample(
        self, sample: DemagnetizingSample, lattice_vectors: Sequence[Sequence[float]] | None = None
    ) -> None:
        """Draw the sample rotated into the crystal frame, with arrows along the crystal axes.

        Without ``lattice_vectors`` the axis arrows follow Cartesian x, y and z.
        """

        self._sample = sample
        self._lattice_vectors = (
            None if lattice_vectors is None else np.asarray(lattice_vectors, dtype=float)
        )
        rotation = sample.rotation_matrix() if sample.rotation is not None else None
        plotter = self._plotter
        pv = self._pv
        plotter.clear()
        _configure_transparent_pyvista_background(plotter)
        shape = str(sample.shape).strip().lower()
        voxel_mesh = self._voxel_mesh(sample) if sample.uses_fourier_method else None
        if sample.uses_fourier_method:
            mesh, extent = voxel_mesh if voxel_mesh is not None else (None, 1.0)
            if mesh is not None and rotation is not None:
                transform = np.eye(4, dtype=float)
                transform[:3, :3] = rotation
                mesh = mesh.transform(transform, inplace=False)
        elif shape == "rectangular_prism":
            lengths = np.asarray(sample.prism_lengths, dtype=float)
            mesh = pv.Cube(
                bounds=(
                    -0.5 * lengths[0],
                    0.5 * lengths[0],
                    -0.5 * lengths[1],
                    0.5 * lengths[1],
                    -0.5 * lengths[2],
                    0.5 * lengths[2],
                )
            )
            extent = float(np.max(lengths))
            if rotation is not None:
                transform = np.eye(4, dtype=float)
                transform[:3, :3] = rotation
                mesh = mesh.transform(transform, inplace=False)
        elif shape == "sphere":
            mesh = self._ellipsoid_mesh(np.ones(3, dtype=float), rotation)
            extent = 1.0
        elif shape == "infinite_plate":
            axis_index = {"a": 0, "x": 0, "b": 1, "y": 1, "c": 2, "z": 2}.get(
                str(sample.plate_normal_axis).strip().lower(), 2
            )
            lengths = np.full(3, 2.0, dtype=float)
            lengths[axis_index] = 0.14
            mesh = pv.Cube(
                bounds=(
                    -0.5 * lengths[0],
                    0.5 * lengths[0],
                    -0.5 * lengths[1],
                    0.5 * lengths[1],
                    -0.5 * lengths[2],
                    0.5 * lengths[2],
                )
            )
            extent = 1.2
            if rotation is not None:
                transform = np.eye(4, dtype=float)
                transform[:3, :3] = rotation
                mesh = mesh.transform(transform, inplace=False)
        else:
            axes = np.asarray(sample.semi_axes, dtype=float)
            mesh = self._ellipsoid_mesh(axes, rotation)
            extent = float(np.max(axes))

        palette = current_palette()
        if mesh is not None:
            plotter.add_mesh(
                mesh,
                color=palette.status_running,
                opacity=0.42,
                smooth_shading=not sample.uses_fourier_method,
            )
        axis_colors = (palette.accent, palette.success, palette.status_submitting)
        directions = np.eye(3, dtype=float)
        axis_labels = ("x", "y", "z")
        if self._lattice_vectors is not None and self._lattice_vectors.shape == (3, 3):
            lengths = np.linalg.norm(self._lattice_vectors, axis=1)
            if np.all(lengths > 0.0):
                directions = self._lattice_vectors / lengths[:, None]
                axis_labels = ("a", "b", "c")
        for direction, color, label in zip(directions, axis_colors, axis_labels, strict=True):
            self._add_arrow((0.0, 0.0, 0.0), 1.25 * extent * direction, color, label)
        plotter.reset_camera()
        plotter.render()

    def changeEvent(self, event) -> None:  # noqa: N802
        super().changeEvent(event)
        plotter = getattr(self, "_plotter", None)
        signature = self._style_signature_for_current_palette()
        if (
            getattr(self, "_closed", True)
            or self._refreshing_theme
            or plotter is None
            or signature == getattr(self, "_style_signature", None)
            or event.type()
            not in {
                QEvent.Type.StyleChange,
                QEvent.Type.PaletteChange,
                QEvent.Type.ApplicationPaletteChange,
            }
        ):
            return
        self._refreshing_theme = True
        try:
            self._style_signature = signature
            _configure_transparent_pyvista_background(plotter)
            if self._sample is not None:
                self.set_sample(self._sample, self._lattice_vectors)
            else:
                plotter.render()
        finally:
            self._refreshing_theme = False

    def shutdown(self) -> None:
        """Release the render window; a theme change after this draws nothing."""

        self._closed = True
        # A surface at 256 voxels along the edge is megabytes, and the dialog may outlive this.
        self._voxel_mesh_cache = None
        self._sample = None
        _shutdown_pyvista_widget(self._plotter)

    def _voxel_mesh(self, sample: DemagnetizingSample):
        """Return the surface of the sample's voxels, centred on the origin, and its half-extent.

        A plate is drawn one voxel thick, since its layers are identical. A
        sample without voxels yet (a plate with no photo) draws nothing.
        """

        shape_only = replace(sample, rotation=None, normal_hkl=None, in_plane_uvw=None, photo=None)
        cached = self._voxel_mesh_cache
        if cached is not None and cached[0] == shape_only:
            return cached[1]
        mesh = self._build_voxel_mesh(shape_only)
        self._voxel_mesh_cache = (shape_only, mesh)
        return mesh

    def _build_voxel_mesh(self, sample: DemagnetizingSample):
        try:
            if sample.shape == "image_plate":
                model = sample.plate_outline_model()
            else:
                model = sample.voxel_model()
        except DemagnetizationError:
            return None
        mask, spacing = model.mask, np.asarray(model.spacing, dtype=float)
        step = max(1, int(np.ceil((mask.size / _PREVIEW_MAX_VOXELS) ** (1.0 / 3.0))))
        if step > 1:
            mask = mask[::step, ::step, ::step]
            spacing = spacing * step
        grid = self._pv.ImageData(
            dimensions=tuple(int(n) + 1 for n in mask.shape),
            spacing=tuple(float(s) for s in spacing),
            origin=tuple(-0.5 * float(n) * float(s) for n, s in zip(mask.shape, spacing)),
        )
        grid.cell_data["inside"] = mask.ravel(order="F").astype(np.uint8)
        surface = grid.threshold(0.5, scalars="inside").extract_surface(algorithm="dataset_surface")
        return surface, 0.5 * float(np.max(np.asarray(mask.shape) * spacing))

    def _ellipsoid_mesh(self, axes: np.ndarray, rotation: np.ndarray | None = None):
        theta = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
        phi = np.linspace(0.0, np.pi, 36)
        tt, pp = np.meshgrid(theta, phi)
        points = np.column_stack(
            [
                (axes[0] * np.sin(pp) * np.cos(tt)).ravel(),
                (axes[1] * np.sin(pp) * np.sin(tt)).ravel(),
                (axes[2] * np.cos(pp)).ravel(),
            ]
        )
        if rotation is not None:
            points = points @ rotation.T
        faces: list[int] = []
        n_phi, n_theta = tt.shape
        for i in range(n_phi - 1):
            for j in range(n_theta):
                a = i * n_theta + j
                b = i * n_theta + ((j + 1) % n_theta)
                c = (i + 1) * n_theta + ((j + 1) % n_theta)
                d = (i + 1) * n_theta + j
                faces.extend([4, a, b, c, d])
        return self._pv.PolyData(points, np.asarray(faces, dtype=int))

    def _add_arrow(
        self, start: Sequence[float], vector: Sequence[float], color: str, label: str
    ) -> None:
        pv = self._pv
        start_arr = np.asarray(start, dtype=float)
        vector_arr = np.asarray(vector, dtype=float)
        length = float(np.linalg.norm(vector_arr))
        if length <= 1e-12:
            return
        arrow = pv.Arrow(
            start=tuple(start_arr),
            direction=tuple(vector_arr / length),
            # pv.Arrow builds a unit arrow and scales all of it by ``scale``.
            scale=length,
            shaft_radius=0.018,
            tip_radius=0.055,
            tip_length=0.18,
        )
        self._plotter.add_mesh(arrow, color=color)
        self._plotter.add_point_labels(
            np.asarray([start_arr + vector_arr], dtype=float),
            [label],
            text_color=color,
            font_size=14,
            point_size=0,
            shape_opacity=0.0,
        )


def create_sample_preview_canvas(parent: QWidget | None = None) -> QWidget:
    """Return a PyVista sample preview canvas, raising ``RuntimeError`` if unavailable."""

    return _DemagnetizingPyVistaCanvas(parent)
