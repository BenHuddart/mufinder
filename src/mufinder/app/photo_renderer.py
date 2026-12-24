"""Draws a Photo mode scene to an image with a transparent background, off screen.

The image is asked for at a size in pixels, so the page on screen and an export are
the same drawing at two sizes. VTK is loaded, and its render windows made, for the
first image.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from PySide6.QtGui import QColor, QImage, QPainter

from mufinder.app.atomic_structure_viewer import pyvista_camera_light
from mufinder.app.structure_meshes import (
    AXIS_TRIAD_HALF_HEIGHT,
    PyVistaBonds,
    axis_triad_actor,
    axis_triad_parts,
    build_pyvista_atom_glyph_mesh,
    build_pyvista_bond_mesh,
    build_pyvista_diamond_glyph_mesh,
    build_pyvista_unit_cell_mesh,
    sphere_resolution,
)
from mufinder.app.theme import PAPER_COLOURS
from mufinder.domain.photos import PhotoAtom, PhotoCamera, PhotoScene
from mufinder.science.photo_scene import bonded_pairs, view_axes

_MULTISAMPLES = 8
_CELL_LINE_PT = 0.5
_MM_PER_PT = 25.4 / 72.0


class PhotoRenderer:
    """The off-screen render windows of one Photo mode window."""

    def __init__(self) -> None:
        self._scene: PhotoScene | None = None
        self._scene_plotter: Any = None
        # What is drawn over the structure has a render window of its own.
        self._top_plotter: Any = None
        self._triad_plotter: Any = None
        self._cell_actor: Any = None
        self._cell_scale = 0.0
        self._letter_positions = np.zeros((3, 3))

    def set_scene(self, scene: PhotoScene) -> None:
        """Draw ``scene`` from the next image on."""

        if self._scene is not None and scene.cell != self._scene.cell:
            self._close_triad()
        self._scene = scene
        if self._scene_plotter is not None:
            # ``clear`` would take the light away with the actors.
            self._scene_plotter.clear_actors()
            self._add_scene(self._scene_plotter)
        if self._top_plotter is not None:
            self._top_plotter.clear_actors()
            self._add_atoms(self._top_plotter, on_top=True)

    def scene_image(self, camera: PhotoCamera, width: int, height: int, px_per_mm: float) -> QImage:
        """The scene on a page of ``width`` by ``height`` pixels."""

        if self._scene_plotter is None:
            self._scene_plotter = self._new_plotter()
            self._add_scene(self._scene_plotter)
        self._draw_cell(camera.mm_per_ang)
        half_height = 0.5 * height / (camera.mm_per_ang * px_per_mm)
        view = (camera, camera.focus, self._scene_reach(camera.focus), half_height, width, height)
        image = self._image(self._scene_plotter, *view)
        assert self._scene is not None
        if any(atom.on_top for atom in self._scene.atoms):
            if self._top_plotter is None:
                self._top_plotter = self._new_plotter()
                self._add_atoms(self._top_plotter, on_top=True)
            painter = QPainter(image)
            painter.drawImage(0, 0, self._image(self._top_plotter, *view))
            painter.end()
        return image

    def triad_image(self, camera: PhotoCamera, side: int) -> QImage:
        """The axis triad without its letters, on a square of ``side`` pixels."""

        if self._triad_plotter is None:
            self._triad_plotter = self._new_plotter()
            self._add_triad(self._triad_plotter)
        return self._image(
            self._triad_plotter, camera, (0.0, 0.0, 0.0), 2.0, AXIS_TRIAD_HALF_HEIGHT, side, side
        )

    def triad_letter_places(self, camera: PhotoCamera) -> np.ndarray:
        """Where ``a``, ``b`` and ``c`` go on the triad's square, from -1 to 1 right and up."""

        if self._triad_plotter is None:
            self._triad_plotter = self._new_plotter()
            self._add_triad(self._triad_plotter)
        return self._letter_positions @ np.column_stack(view_axes(camera)) / AXIS_TRIAD_HALF_HEIGHT

    def shutdown(self) -> None:
        """Release the render windows."""

        self._close_triad()
        if self._scene_plotter is not None:
            self._scene_plotter.close()
            self._scene_plotter = None
        if self._top_plotter is not None:
            self._top_plotter.close()
            self._top_plotter = None
        self._cell_actor = None

    def _close_triad(self) -> None:
        if self._triad_plotter is not None:
            self._triad_plotter.close()
            self._triad_plotter = None

    @staticmethod
    def _new_plotter():
        import pyvista as pv

        plotter = pv.Plotter(off_screen=True, lighting="none")
        plotter.enable_anti_aliasing("msaa", multi_samples=_MULTISAMPLES)
        plotter.enable_parallel_projection()
        # Black under a transparent image is what makes its colours premultiplied by its
        # alpha, which is how ``_image`` reads them. Over white, faint atoms wash out.
        plotter.set_background("black")
        plotter.add_light(pyvista_camera_light(pv, None))
        return plotter

    @staticmethod
    def _image(
        plotter,
        camera: PhotoCamera,
        focus,
        reach: float,
        half_height: float,
        width: int,
        height: int,
    ) -> QImage:
        direction = np.asarray(camera.direction)
        view = plotter.camera
        view.focal_point = tuple(focus)
        view.position = tuple(np.asarray(focus) + 2.0 * reach * direction)
        view.up = camera.up
        view.parallel_scale = half_height
        view.clipping_range = (0.5 * reach, 3.5 * reach)
        plotter.window_size = (width, height)
        pixels = np.ascontiguousarray(
            plotter.screenshot(return_img=True, transparent_background=True)
        )
        # Rounding at a smoothed edge can leave a colour just over its alpha, which no
        # premultiplied colour may be: Qt would wrap it round to a bright fringe.
        np.minimum(pixels[..., :3], pixels[..., 3:], out=pixels[..., :3])
        image = QImage(
            pixels.data,
            pixels.shape[1],
            pixels.shape[0],
            pixels.strides[0],
            QImage.Format.Format_RGBA8888_Premultiplied,
        )
        return image.copy()

    def _scene_reach(self, focus) -> float:
        """A distance from ``focus`` that no part of the scene is beyond."""

        assert self._scene is not None
        cell = np.asarray(self._scene.cell)
        corners = [i * cell[0] + j * cell[1] + k * cell[2] for i, j, k in np.ndindex(2, 2, 2)]
        points = np.array([atom.position for atom in self._scene.atoms] + corners)
        largest = max((atom.radius for atom in self._scene.atoms), default=0.0)
        return float(np.linalg.norm(points - np.asarray(focus), axis=1).max()) + largest + 1.0

    def _add_triad(self, plotter) -> None:
        import pyvista as pv

        assert self._scene is not None
        parts = axis_triad_parts(pv, np.asarray(self._scene.cell))
        self._letter_positions = parts.letter_positions
        hub = axis_triad_actor(pv, parts.hub, PAPER_COLOURS.triad_hub, ambient=0.52, diffuse=0.34)
        plotter.renderer.AddViewProp(hub)
        for meshes, colour in zip(parts.axes, PAPER_COLOURS.triad_axes, strict=True):
            for mesh in meshes:
                plotter.renderer.AddViewProp(
                    axis_triad_actor(pv, mesh, colour, ambient=0.46, diffuse=0.36)
                )

    def _add_scene(self, plotter) -> None:
        import pyvista as pv

        scene = self._scene
        assert scene is not None
        if scene.show_bonds:
            self._add_bonds(plotter, pv, scene)
        self._add_atoms(plotter, on_top=False)
        self._cell_actor = None

    def _add_atoms(self, plotter, *, on_top: bool) -> None:
        import pyvista as pv

        assert self._scene is not None
        drawn = [atom for atom in self._scene.atoms if atom.on_top == on_top]
        # Solid atoms first: what is translucent is then blended over them.
        for opacity in sorted({atom.opacity for atom in drawn}, reverse=True):
            for shape, build in _SHAPES.items():
                atoms = [a for a in drawn if a.opacity == opacity and a.shape == shape]
                if atoms:
                    mesh = build(pv, atoms, sphere_resolution(len(self._scene.atoms)))
                    self._add_surface(plotter, mesh, "atom_rgb", opacity, smooth=shape == "sphere")

    def _draw_cell(self, mm_per_ang: float) -> None:
        """Draw the cell's edges at their width on the page.

        They are tubes joined by balls: plain lines meet in a notch at each corner.
        """

        import pyvista as pv

        assert self._scene is not None
        if self._cell_actor is not None and mm_per_ang == self._cell_scale:
            return
        if self._cell_actor is not None:
            self._scene_plotter.remove_actor(self._cell_actor, render=False)
            self._cell_actor = None
        if not self._scene.show_cell:
            return
        radius = 0.5 * _CELL_LINE_PT * _MM_PER_PT / mm_per_ang
        edges = build_pyvista_unit_cell_mesh(pv, np.asarray(self._scene.cell))
        corners = np.unique(np.asarray(edges.points), axis=0)
        balls = build_pyvista_atom_glyph_mesh(
            pv,
            positions=corners,
            radii=np.full(len(corners), radius),
            colors=np.zeros((len(corners), 3)),
            resolution=12,
        )
        tubes = edges.tube(radius=radius, n_sides=12)
        self._cell_actor = self._scene_plotter.add_mesh(
            pv.merge([tubes, balls], merge_points=False),
            color=QColor(PAPER_COLOURS.cell).getRgbF()[:3],
            lighting=False,
            render=False,
        )
        self._cell_scale = mm_per_ang

    def _add_bonds(self, plotter, pv, scene: PhotoScene) -> None:
        pairs = bonded_pairs(scene)
        if not len(pairs):
            return
        positions = np.array([atom.position for atom in scene.atoms])
        colours = np.array([atom.color for atom in scene.atoms])
        radii = np.array([atom.radius for atom in scene.atoms])
        first, second = pairs.T
        mesh = build_pyvista_bond_mesh(
            pv,
            PyVistaBonds.between(
                first, second, positions[first], positions[second], colours, radii
            ),
        )
        if mesh is not None:
            self._add_surface(plotter, mesh, "rgb", 1.0, smooth=True)

    @staticmethod
    def _add_surface(plotter, mesh, scalars: str, opacity: float, *, smooth: bool) -> None:
        plotter.add_mesh(
            mesh,
            scalars=scalars,
            rgb=True,
            opacity=opacity,
            smooth_shading=smooth,
            ambient=0.74,
            diffuse=0.22,
            specular=0.0,
            # A translucent sphere shows its near side only, not its far side through it.
            culling="back" if opacity < 1.0 else None,
            render=False,
        )


def _spheres(pv, atoms: list[PhotoAtom], resolution: int):
    return build_pyvista_atom_glyph_mesh(pv, **_arrays(atoms), resolution=resolution)


def _diamonds(pv, atoms: list[PhotoAtom], _resolution: int):
    return build_pyvista_diamond_glyph_mesh(pv, **_arrays(atoms))


def _arrays(atoms: list[PhotoAtom]) -> dict[str, np.ndarray]:
    return {
        "positions": np.array([atom.position for atom in atoms]),
        "radii": np.array([atom.radius for atom in atoms]),
        "colors": np.array([atom.color for atom in atoms]),
    }


_SHAPES: dict[str, Callable] = {"sphere": _spheres, "diamond": _diamonds}
