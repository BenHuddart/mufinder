"""Draws a Photo mode scene to an image with a transparent background, off screen.

The image is asked for at a size in pixels, so the page on screen and an export are
the same drawing at two sizes. VTK is loaded, and its render windows made, for the
first image.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import hashlib
from typing import Any

import numpy as np
from PySide6.QtGui import QColor, QImage, QPainter

from mufinder.app.atomic_structure_viewer import pyvista_camera_light
from mufinder.app.structure_meshes import (
    AXIS_TRIAD_HALF_HEIGHT,
    PyVistaBonds,
    axis_triad_actor,
    axis_triad_parts,
    bond_points,
    build_pyvista_atom_glyph_mesh,
    build_pyvista_bond_mesh,
    build_pyvista_diamond_glyph_mesh,
    build_pyvista_photo_arrow_mesh,
    build_pyvista_repeated_surface_mesh,
    build_pyvista_unit_cell_mesh,
    sphere_resolution,
)
from mufinder.app.theme import PAPER_COLOURS, STRUCTURE_OVERLAY_COLOURS
from mufinder.domain.photos import (
    MM_PER_PT,
    PhotoArrow,
    PhotoAtom,
    PhotoPolyhedron,
    PhotoCamera,
    PhotoDrawing,
)
from mufinder.science.photo_lighting import contact_shades, finish, lamps
from mufinder.science.photo_scene import view_axes
from mufinder.science.photo_surfaces import boundary_corners, surface_arrays

_MULTISAMPLES = 8
#: The longest side of a render window, and of the tiles a longer image is drawn in: with
#: smoothed edges, a tile of this size takes 270 MB of graphics memory.
_LARGEST_WINDOW_PX = 4096
_TILE_PX = 2048
#: A diamond and an arrow keep their flat faces.
_SHARP = {"split_sharp_edges": True, "feature_angle": 50.0}
_SHADED_BOND_RINGS = 5
#: How bright the edges of polyhedra are, as a share of their faces.
_EDGE_SHADE = 0.55


class PhotoRenderer:
    """The off-screen render windows of one Photo mode window."""

    def __init__(self) -> None:
        self._scene: PhotoDrawing | None = None
        self._scene_plotter: Any = None
        # What is drawn over the structure has a render window of its own.
        self._top_plotter: Any = None
        self._triad_plotter: Any = None
        self._edges_actor: Any = None
        self._edges_scale = 0.0
        #: The middle of each point of the edges, and which way it is out from there.
        self._edges: tuple[np.ndarray, np.ndarray] | None = None
        self._letter_positions = np.zeros((3, 3))
        #: The contact shades of each mesh of the scene, by what they were worked out from.
        self._shades: dict[bytes, np.ndarray] = {}
        self._fresh_shades: dict[bytes, np.ndarray] = {}

    def set_scene(self, scene: PhotoDrawing) -> None:
        """Draw ``scene`` from the next image on."""

        before, self._scene = self._scene, scene
        if before is not None and scene.cell != before.cell:
            self._close_triad()
        plotters = [p for p in (self._scene_plotter, self._top_plotter) if p is not None]
        for plotter in plotters:
            self._light(plotter)
        if before is not None and scene == replace(
            before, lighting=replace(scene.lighting, contact=before.lighting.contact)
        ):
            # Only the light has changed, and the meshes stay.
            for plotter in plotters:
                for actor in plotter.actors.values():
                    # Edges are drawn in their own colour, unlit.
                    if actor is not self._edges_actor:
                        self._set_finish(actor)
            return
        if self._scene_plotter is not None:
            # ``clear`` would take the lamps away with the actors.
            self._scene_plotter.clear_actors()
            self._edges_actor = None
            self._add_scene(self._scene_plotter)
        if self._top_plotter is not None:
            self._top_plotter.clear_actors()
            self._add_scene(self._top_plotter, on_top=True)

    def scene_image(
        self,
        camera: PhotoCamera,
        width: int,
        height: int,
        px_per_mm: float,
        progress: Callable[[int, int], None] | None = None,
    ) -> QImage:
        """The scene on a page of ``width`` by ``height`` pixels.

        One too large for a render window is drawn in tiles. ``progress`` is told how many
        are done, of how many, and may raise to give up.
        """

        if max(width, height) <= _LARGEST_WINDOW_PX:
            return self._scene_part(camera, camera.focus, width, height, px_per_mm)
        image = QImage(width, height, QImage.Format.Format_RGBA8888_Premultiplied)
        if image.isNull():
            raise ValueError("there is not enough memory for an image this large")
        right, up = view_axes(camera)
        corners = [
            (left, top) for top in range(0, height, _TILE_PX) for left in range(0, width, _TILE_PX)
        ]
        painter = QPainter(image)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        try:
            for done, (left, top) in enumerate(corners):
                if progress is not None:
                    progress(done, len(corners))
                wide, tall = min(_TILE_PX, width - left), min(_TILE_PX, height - top)
                # From the middle of the page to the middle of the tile, in Å.
                across = (left + 0.5 * wide - 0.5 * width) / (px_per_mm * camera.mm_per_ang)
                down = (top + 0.5 * tall - 0.5 * height) / (px_per_mm * camera.mm_per_ang)
                focus = np.asarray(camera.focus) + across * right - down * up
                part = self._scene_part(camera, focus, wide, tall, px_per_mm)
                painter.drawImage(left, top, part)
        finally:
            painter.end()
        if progress is not None:
            progress(len(corners), len(corners))
        return image

    def _scene_part(
        self, camera: PhotoCamera, focus, width: int, height: int, px_per_mm: float
    ) -> QImage:
        """What is ``width`` by ``height`` pixels about ``focus``, a point of the page."""

        if self._scene_plotter is None:
            self._scene_plotter = self._new_plotter()
            self._light(self._scene_plotter)
            self._add_scene(self._scene_plotter)
        self._draw_edges(camera.mm_per_ang)
        half_height = 0.5 * height / (camera.mm_per_ang * px_per_mm)
        view = (camera, focus, self._scene_reach(focus), half_height, width, height)
        image = self._image(self._scene_plotter, *view)
        assert self._scene is not None
        if any(atom.on_top for atom in self._scene.atoms):
            if self._top_plotter is None:
                self._top_plotter = self._new_plotter()
                self._light(self._top_plotter)
                self._add_scene(self._top_plotter, on_top=True)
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
        self._edges_actor = None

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

    def _light(self, plotter) -> None:
        """Put the figure's lamps in place of those of ``plotter``."""

        import pyvista as pv

        assert self._scene is not None
        plotter.remove_all_lights()
        for lamp in lamps(self._scene.lighting):
            light = pyvista_camera_light(pv, lamp.direction)
            light.intensity = lamp.intensity
            plotter.add_light(light)

    def _set_finish(self, actor) -> None:
        assert self._scene is not None
        for name, value in finish(self._scene.lighting)._asdict().items():
            setattr(actor.prop, name, value)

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
        if self._scene.surfaces:
            corners.extend(boundary_corners(self._scene.cell, self._scene.boundary))
        ends = [end for arrow in self._scene.arrows for end in (arrow.start, arrow.end)]
        ends.extend(corner for shape in self._scene.polyhedra for corner in shape.corners)
        points = np.array([atom.position for atom in self._scene.atoms] + ends + corners)
        largest = max(
            [atom.radius for atom in self._scene.atoms]
            + [arrow.head_radius for arrow in self._scene.arrows],
            default=0.0,
        )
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

    def _add_scene(self, plotter, *, on_top: bool = False) -> None:
        """Draw the atoms that are ``on_top`` or those that are not, the latter with bonds."""

        import pyvista as pv

        scene = self._scene
        assert scene is not None
        atoms = [atom for atom in scene.atoms if atom.on_top == on_top]
        faint = []
        self._fresh_shades = {}
        for opacity in sorted({atom.opacity for atom in atoms}):
            for shape, build in _SHAPES.items():
                alike = [a for a in atoms if a.opacity == opacity and a.shape == shape]
                if not alike:
                    continue
                mesh = build(pv, alike, sphere_resolution(len(scene.atoms)))
                if shape == "sphere" and not on_top:
                    points = mesh.n_points // len(alike)
                    self._shade_contacts(mesh, "atom_rgb", "Normals", points)
                if opacity < 1.0:
                    faint.append(_with_opacity(mesh, "atom_rgb", opacity))
                else:
                    self._add_surface(plotter, mesh, "atom_rgb", smooth=shape == "sphere")
        for opacity in () if on_top else sorted({bond.opacity for bond in scene.bonds}):
            mesh = _bond_mesh(pv, scene, opacity)
            if mesh is None:
                continue
            self._shade_contacts(mesh, "rgb", "TubeNormals", bond_points(_bond_rings(scene)))
            if opacity < 1.0:
                faint.append(_with_opacity(mesh, "rgb", opacity))
            else:
                self._add_surface(plotter, mesh, "rgb", smooth=True)
        for opacity in () if on_top else sorted({arrow.opacity for arrow in scene.arrows}):
            arrows = [arrow for arrow in scene.arrows if arrow.opacity == opacity]
            mesh = build_pyvista_photo_arrow_mesh(pv, arrows, _arrow_colours(arrows))
            if opacity < 1.0:
                faint.append(_with_opacity(mesh, "rgb", opacity))
            else:
                self._add_surface(plotter, mesh, "rgb", smooth=True, **_SHARP)
        for surface in () if on_top else scene.surfaces:
            mesh = build_pyvista_repeated_surface_mesh(
                pv, *surface_arrays(surface), np.asarray(scene.cell), scene.boundary
            )
            if mesh is None:
                continue
            mesh.clear_data()
            rgb = np.round(255.0 * np.asarray(surface.color)).astype(np.uint8)
            mesh.point_data["rgb"] = np.tile(rgb, (mesh.n_points, 1))
            if surface.opacity < 1.0:
                # Only the side facing the camera is drawn, so it is there once from each.
                _with_opacity(mesh, "rgb", surface.opacity)
                other_side = pv.PolyData.from_regular_faces(
                    mesh.points, mesh.regular_faces[:, ::-1]
                )
                other_side.point_data["rgba"] = mesh.point_data["rgba"]
                faint += [mesh, other_side]
            else:
                self._add_surface(plotter, mesh, "rgb", smooth=True)
        for opacity in () if on_top else sorted({shape.opacity for shape in scene.polyhedra}):
            mesh = _polyhedra_mesh(pv, [s for s in scene.polyhedra if s.opacity == opacity])
            if opacity < 1.0:
                faint.append(_with_opacity(mesh, "rgb", opacity))
            else:
                self._add_surface(plotter, mesh, "rgb", smooth=False)
        if faint:
            self._add_faint_surface(plotter, pv.merge(faint, merge_points=False))
        if not on_top:
            self._shades = self._fresh_shades

    def _draw_edges(self, mm_per_ang: float) -> None:
        """Draw the edges of the cell and of polyhedra at their width on the page."""

        import pyvista as pv

        scene = self._scene
        assert scene is not None
        if self._edges_actor is not None and mm_per_ang == self._edges_scale:
            return
        radius = 0.5 * scene.cell_line_pt * MM_PER_PT / mm_per_ang
        self._edges_scale = mm_per_ang
        if self._edges_actor is not None:
            self._edges_actor.mapper.dataset.points = self._edges[0] + radius * self._edges[1]
            return
        parts = []
        if scene.show_cell:
            colour = scene.cell_color or QColor(PAPER_COLOURS.cell).getRgbF()[:3]
            cell = build_pyvista_unit_cell_mesh(pv, np.asarray(scene.cell))
            parts.append(_edge_mesh(pv, cell, colour))
        for colour in sorted({shape.color for shape in scene.polyhedra if shape.edges}):
            shapes = [s for s in scene.polyhedra if s.edges and s.color == colour]
            starts = np.cumsum([0] + [len(shape.corners) for shape in shapes])
            lines = pv.PolyData(
                np.concatenate([shape.corners for shape in shapes]),
                lines=np.concatenate(
                    [
                        np.insert(np.array(shape.edges) + start, 0, 2, axis=1).ravel()
                        for shape, start in zip(shapes, starts)
                    ]
                ),
            )
            parts.append(_edge_mesh(pv, lines, _EDGE_SHADE * np.array(colour)))
        if not parts:
            return
        mesh = pv.merge(parts, merge_points=False)
        middles, out = np.array(mesh["middle"]), np.array(mesh.points) - mesh["middle"]
        self._edges = (middles, out)
        mesh.points = middles + radius * out
        self._edges_actor = self._scene_plotter.add_mesh(
            mesh,
            scalars="rgb",
            rgb=True,
            lighting=False,
            render=False,
        )

    def _shade_contacts(self, mesh, scalars: str, normals: str, block: int) -> None:
        """Darken the colours of ``mesh`` where it is close to atoms."""

        scene = self._scene
        assert scene is not None
        near = [atom for atom in scene.atoms if atom.shape == "sphere" and not atom.on_top]
        if not scene.lighting.contact or not near:
            return
        points = np.asarray(mesh.points)
        spheres = np.array([(*atom.position, atom.radius, atom.opacity) for atom in near])
        strength = scene.lighting.contact
        made_from = hashlib.sha256(f"{strength} {len(spheres)}".encode())
        made_from.update(spheres.tobytes())
        made_from.update(points.tobytes())
        key = made_from.digest()
        shades = self._shades.get(key)
        if shades is None:
            centres, radii, opacities = spheres[:, :3], spheres[:, 3], spheres[:, 4]
            shades = contact_shades(
                points, mesh.point_data[normals], block, centres, radii, opacities, strength
            )
        self._fresh_shades[key] = shades
        colours = np.round(np.asarray(mesh.point_data[scalars]) * shades[:, None])
        mesh.point_data[scalars] = colours.astype(np.uint8)

    def _add_surface(self, plotter, mesh, scalars: str, *, smooth: bool, **how):
        actor = plotter.add_mesh(
            mesh, scalars=scalars, rgb=True, smooth_shading=smooth, render=False, **how
        )
        self._set_finish(actor)
        return actor

    def _add_faint_surface(self, plotter, mesh) -> None:
        """Draw everything translucent as one surface, blended from the back to the front.

        VTK's own pass for translucent surfaces has no smoothed edges, which leaves a pale
        line round every solid atom in front of one, so it is turned off.
        """

        from vtkmodules.vtkFiltersHybrid import vtkDepthSortPolyData

        plotter.renderer.SetUseOIT(False)
        actor = self._add_surface(
            plotter,
            mesh,
            "rgba",
            smooth=True,
            **_SHARP,
            # A translucent sphere shows its near side only, not its far side through it.
            culling="back",
        )
        actor.ForceTranslucentOn()
        in_order = vtkDepthSortPolyData()
        in_order.SetInputData(actor.mapper.dataset)
        in_order.SetCamera(plotter.renderer.GetActiveCamera())
        in_order.SetDirectionToBackToFront()
        actor.mapper.SetInputConnection(in_order.GetOutputPort())


def _with_opacity(mesh, scalars: str, opacity: float):
    """``mesh`` with its colours and ``opacity`` as the point array ``"rgba"`` alone."""

    colours = np.asarray(mesh.point_data[scalars])
    alpha = np.full((len(colours), 1), round(255.0 * opacity), dtype=np.uint8)
    mesh.clear_data()
    mesh.point_data["rgba"] = np.hstack([colours, alpha])
    return mesh


def _arrow_colours(arrows: list[PhotoArrow]) -> np.ndarray:
    """A row of 0 to 255 for each of ``arrows``."""

    up, down = (
        QColor(colour).getRgbF()[:3]
        for colour in (STRUCTURE_OVERLAY_COLOURS.spin_up, STRUCTURE_OVERLAY_COLOURS.spin_down)
    )
    colours = [arrow.color or (down if arrow.against else up) for arrow in arrows]
    return np.round(255.0 * np.array(colours)).astype(np.uint8)


def _edge_mesh(pv, lines, colour):
    """``lines`` as tubes joined by balls: plain lines meet in a notch at each corner.

    Both have a radius of 1, and the point array ``"middle"`` is what each point is that far
    from, so another radius takes no new mesh.
    """

    points = np.asarray(lines.points, dtype=float)
    # A corner of a polyhedron inside one of its faces has no edge, and so no ball.
    ends = np.unique(np.asarray(lines.lines).reshape(-1, 3)[:, 1:])
    corners = np.unique(np.round(points[ends], 6), axis=0)
    balls = build_pyvista_atom_glyph_mesh(
        pv,
        positions=corners,
        radii=np.ones(len(corners)),
        colors=np.zeros((len(corners), 3)),
        resolution=12,
    )
    balls.clear_data()
    balls.point_data["middle"] = np.repeat(corners, balls.n_points // len(corners), axis=0)
    lines.point_data["middle"] = points
    tubes = lines.tube(radius=1.0, n_sides=12)
    # Which of the two comes first in the merged mesh depends on VTK's version.
    mesh = pv.merge([tubes, balls], merge_points=False)
    middles = np.array(mesh.point_data["middle"])
    mesh.clear_data()
    mesh.point_data["middle"] = middles
    rgb = np.round(255.0 * np.asarray(colour)).astype(np.uint8)
    mesh.point_data["rgb"] = np.tile(rgb, (mesh.n_points, 1))
    return mesh


def _polyhedra_mesh(pv, polyhedra: list[PhotoPolyhedron]):
    """The faces of ``polyhedra``. Triangles share no points, so every face stays flat."""

    corners = np.concatenate(
        [np.array(shape.corners)[np.array(shape.triangles)] for shape in polyhedra]
    )
    rows = np.arange(3 * len(corners)).reshape(-1, 3)
    mesh = pv.PolyData.from_regular_faces(corners.reshape(-1, 3), rows)
    colours = np.array([shape.color for shape in polyhedra])
    counts = [3 * len(shape.triangles) for shape in polyhedra]
    mesh.point_data["rgb"] = np.repeat(np.round(255.0 * colours).astype(np.uint8), counts, axis=0)
    return mesh


def _bond_rings(scene: PhotoDrawing) -> int:
    """How many rings of points half a bond has: more where its shade varies along it."""

    return _SHADED_BOND_RINGS if scene.lighting.contact else 2


def _bond_mesh(pv, scene: PhotoDrawing, opacity: float):
    """The bonds of one opacity, or ``None`` when all are too short to draw."""

    atoms = scene.atoms
    bonds = [bond for bond in scene.bonds if bond.opacity == opacity]
    return build_pyvista_bond_mesh(
        pv,
        PyVistaBonds(
            atoms=np.array([(bond.first, bond.second) for bond in bonds]),
            starts=np.array([atoms[bond.first].position for bond in bonds]),
            ends=np.array([atoms[bond.second].position for bond in bonds]),
            start_colors=np.array([bond.first_color for bond in bonds]),
            end_colors=np.array([bond.second_color for bond in bonds]),
            radii=np.array([bond.radius for bond in bonds]),
            start_radii=np.array([atoms[bond.first].radius for bond in bonds]),
            end_radii=np.array([atoms[bond.second].radius for bond in bonds]),
        ),
        rings=_bond_rings(scene),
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
