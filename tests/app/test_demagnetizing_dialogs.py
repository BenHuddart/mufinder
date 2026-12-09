"""Tests for the demagnetizing sample 3D preview canvas and shared metadata."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QWidget

import mufinder.app.demagnetizing_dialogs as demagnetizing_dialogs_module
from mufinder.app import theme as theme_module
from mufinder.app.theme import current_palette
from mufinder.science.demagnetization import DemagnetizingSample, PlatePhoto
from tests.support.magnetic_fields import photo_plate_sample

_HEXAGONAL_LATTICE = [[3.0, 0.0, 0.0], [-1.5, 1.5 * np.sqrt(3.0), 0.0], [0.0, 0.0, 5.0]]


def test_demag_orientation_options_and_sample_summary() -> None:
    assert demagnetizing_dialogs_module.DEMAG_ORIENTATION_OPTIONS == (
        ("aligned", "Cartesian axes (x, y, z)"),
        ("directions", "Crystal directions"),
    )
    assert (
        demagnetizing_dialogs_module.demag_sample_summary(
            DemagnetizingSample(shape="ellipsoid", semi_axes=(2.0, 1.0, 0.5))
        )
        == "Ellipsoid a=2, b=1, c=0.5"
    )
    assert (
        demagnetizing_dialogs_module.demag_sample_summary(
            DemagnetizingSample(shape="rectangular_prism", prism_lengths=(5.0, 3.0, 0.4))
        )
        == "Rectangular prism 5 x 3 x 0.4"
    )
    assert "No outline yet" in demagnetizing_dialogs_module.demag_sample_summary(
        DemagnetizingSample(shape="image_plate")
    )
    plate = photo_plate_sample(photo=PlatePhoto(path="/photos/crystal.png"))
    assert (
        demagnetizing_dialogs_module.demag_sample_summary(plate)
        == "Plate from photo 5 x 5 x 0.2 (crystal.png)"
    )
    voxels = DemagnetizingSample.voxel_grid(np.ones((6, 4, 2), dtype=bool), 0.5)
    assert (
        demagnetizing_dialogs_module.demag_sample_summary(voxels) == "Voxel grid 6 x 4 x 2 voxels"
    )


def test_demagnetizing_canvas_releases_its_mesh_when_shut_down(qapp, monkeypatch) -> None:
    pyvista = pytest.importorskip("pyvista")

    class _FakePlotter(QWidget):
        def __init__(self, parent=None, **kwargs):
            super().__init__(parent)

        def set_background(self, *args, **kwargs):
            pass

        enable_parallel_projection = clear = add_point_labels = render = set_background
        add_mesh = reset_camera = shutdown = set_background

    monkeypatch.setattr(
        demagnetizing_dialogs_module, "_pyvista_modules", lambda: (pyvista, _FakePlotter)
    )
    canvas = demagnetizing_dialogs_module.create_sample_preview_canvas()
    canvas.set_sample(photo_plate_sample())
    assert canvas._voxel_mesh_cache is not None

    canvas.shutdown()

    assert canvas._voxel_mesh_cache is None
    assert canvas._sample is None
    canvas.close()


def test_demagnetizing_pyvista_preview_rotates_shape_follows_axes_and_omits_m_arrow(
    qapp, monkeypatch
) -> None:
    class _FakeMesh:
        def __init__(self, points=None):
            self.points = points

        def transform(self, matrix, inplace=False):
            return ("transformed", np.asarray(matrix))

    class _FakePv:
        @staticmethod
        def Cube(*, bounds):
            return _FakeMesh()

        @staticmethod
        def Arrow(**kwargs):
            return ("arrow", kwargs)

        @staticmethod
        def PolyData(points, faces):
            return _FakeMesh(points)

    class _FakePlotter(QWidget):
        def __init__(self, parent=None, **kwargs):
            super().__init__(parent)
            self.meshes = []
            self.labels = []

        def clear(self):
            self.meshes.clear()
            self.labels.clear()

        def add_mesh(self, mesh, **kwargs):
            self.meshes.append(mesh)

        def add_point_labels(self, points, labels, **kwargs):
            self.labels.extend(labels)

        def set_background(self, *args, **kwargs):
            pass

        enable_parallel_projection = reset_camera = render = set_background

    monkeypatch.setattr(
        demagnetizing_dialogs_module, "_pyvista_modules", lambda: (_FakePv, _FakePlotter)
    )
    canvas = demagnetizing_dialogs_module._DemagnetizingPyVistaCanvas()
    ellipsoid = DemagnetizingSample.oriented(
        np.eye(3), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), shape="ellipsoid", semi_axes=(1.0, 1.0, 3.0)
    )

    canvas.set_sample(ellipsoid, _HEXAGONAL_LATTICE)

    points = canvas._plotter.meshes[0].points
    # The long sample c axis now lies along Cartesian x.
    assert np.max(np.abs(points[:, 0])) == pytest.approx(3.0)
    assert np.max(np.abs(points[:, 2])) <= 1.0 + 1e-12
    # Sample mesh + 3 crystal axis arrows (a, b, c) with no hardcoded M arrow.
    assert len(canvas._plotter.meshes) == 4
    assert canvas._plotter.labels == ["a", "b", "c"]
    assert "M" not in canvas._plotter.labels
    b_arrow = canvas._plotter.meshes[2][1]
    np.testing.assert_allclose(b_arrow["direction"], (-0.5, np.sqrt(3.0) / 2.0, 0.0))

    # Without lattice vectors, the three axis arrows are Cartesian x, y and z.
    prism = replace(ellipsoid, shape="rectangular_prism")
    canvas.set_sample(prism)
    assert len(canvas._plotter.meshes) == 4
    assert canvas._plotter.labels == ["x", "y", "z"]
    assert "M" not in canvas._plotter.labels
    transformed = canvas._plotter.meshes[0]
    np.testing.assert_allclose(transformed[1][:3, :3], prism.rotation_matrix())
    canvas.close()


def test_demagnetizing_canvas_draws_nothing_on_a_theme_change_after_shutdown(
    qapp, monkeypatch
) -> None:
    class _FakePlotter(QWidget):
        def __init__(self, parent=None, **kwargs):
            super().__init__(parent)
            self.drawn = 0

        def set_background(self, *args, **kwargs):
            self.drawn += 1

        def enable_parallel_projection(self):
            pass

        render = set_background

        def shutdown(self):
            pass

    monkeypatch.setattr(
        demagnetizing_dialogs_module, "_pyvista_modules", lambda: (object(), _FakePlotter)
    )
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
    try:
        canvas = demagnetizing_dialogs_module._DemagnetizingPyVistaCanvas()
        canvas.shutdown()
        canvas._plotter.drawn = 0

        theme_module.apply_theme(qapp, theme_module.THEME_DARK)
        canvas.changeEvent(QEvent(QEvent.Type.ApplicationPaletteChange))

        assert canvas._plotter.drawn == 0
        canvas.close()
    finally:
        theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)


def test_demagnetizing_pyvista_axis_triad_uses_active_theme(qapp, monkeypatch) -> None:
    class _FakeMesh:
        pass

    class _FakePv:
        @staticmethod
        def Cube(*, bounds):
            return ("cube", bounds)

        @staticmethod
        def Arrow(**kwargs):
            return ("arrow", kwargs)

        @staticmethod
        def PolyData(points, faces):
            return ("polydata", points, faces)

    class _FakePlotter(QWidget):
        def __init__(self, parent=None, **kwargs):
            super().__init__(parent)
            self.backgrounds = []
            self.meshes = []
            self.labels = []
            self.clear_calls = 0
            self.render_calls = 0

        def set_background(self, color):
            self.backgrounds.append(color)

        def enable_parallel_projection(self):
            pass

        def clear(self):
            self.clear_calls += 1

        def add_mesh(self, mesh, **kwargs):
            self.meshes.append((mesh, kwargs))
            return _FakeMesh()

        def add_point_labels(self, points, labels, **kwargs):
            self.labels.append((tuple(labels), kwargs))

        def reset_camera(self):
            pass

        def render(self):
            self.render_calls += 1

    monkeypatch.setattr(
        demagnetizing_dialogs_module, "_pyvista_modules", lambda: (_FakePv, _FakePlotter)
    )
    theme_module.apply_theme(qapp, theme_module.THEME_DARK)
    try:
        canvas = demagnetizing_dialogs_module._DemagnetizingPyVistaCanvas()
        sample = DemagnetizingSample(
            shape="rectangular_prism",
            prism_lengths=(2.0, 3.0, 4.0),
        )

        canvas.set_sample(sample)
        palette = current_palette()

        assert canvas._plotter.backgrounds[-1] == palette.bg_primary
        assert [entry[1]["color"] for entry in canvas._plotter.meshes[1:4]] == [
            palette.accent,
            palette.success,
            palette.status_submitting,
        ]
        assert [entry[0] for entry in canvas._plotter.labels] == [("x",), ("y",), ("z",)]
        assert [entry[1]["text_color"] for entry in canvas._plotter.labels[:3]] == [
            palette.accent,
            palette.success,
            palette.status_submitting,
        ]

        theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
        canvas.changeEvent(QEvent(QEvent.Type.ApplicationPaletteChange))
        assert canvas._plotter.backgrounds[-1] == current_palette().bg_primary
        assert canvas._plotter.clear_calls >= 2
        clear_calls = canvas._plotter.clear_calls
        canvas.changeEvent(QEvent(QEvent.Type.StyleChange))
        assert canvas._plotter.clear_calls == clear_calls
        canvas.close()
    finally:
        theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)


def test_demagnetizing_preview_draws_the_voxels_of_a_plate(qapp, monkeypatch) -> None:
    pyvista = pytest.importorskip("pyvista")

    class _FakePlotter(QWidget):
        def __init__(self, parent=None, **kwargs):
            super().__init__(parent)
            self.meshes = []

        def add_mesh(self, mesh, **kwargs):
            self.meshes.append(mesh)

        def set_background(self, *args, **kwargs):
            pass

        enable_parallel_projection = clear = add_point_labels = set_background
        reset_camera = render = set_background

    monkeypatch.setattr(
        demagnetizing_dialogs_module, "_pyvista_modules", lambda: (pyvista, _FakePlotter)
    )
    canvas = demagnetizing_dialogs_module._DemagnetizingPyVistaCanvas()
    plate = photo_plate_sample()

    canvas.set_sample(plate)

    surface = canvas._plotter.meshes[0]
    xmin, xmax, ymin, ymax, zmin, zmax = surface.bounds
    assert (xmax - xmin, ymax - ymin) == pytest.approx((5.0, 5.0), rel=1e-6)
    assert zmax - zmin == pytest.approx(0.2)
    assert xmin == pytest.approx(-2.5)
    # Orienting the plate rotates the cached surface rather than rebuilding it.
    built = []
    build = canvas._build_voxel_mesh
    monkeypatch.setattr(canvas, "_build_voxel_mesh", lambda s: built.append(s) or build(s))
    canvas.set_sample(replace(plate, rotation=tuple(map(tuple, np.eye(3)[[1, 2, 0]]))))
    assert built == []
    # A different shape setting builds a new one.
    canvas.set_sample(replace(plate, plate_thickness=0.5))
    assert len(built) == 1
    # A plate without an outline draws only the three axis arrows (no M arrow).
    canvas._plotter.meshes.clear()
    canvas.set_sample(DemagnetizingSample(shape="image_plate"))
    assert len(canvas._plotter.meshes) == 3
    canvas.close()
