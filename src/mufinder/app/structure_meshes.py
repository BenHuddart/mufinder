"""Meshes the structure viewer draws: spheres, bonds, arrows and the cell outline.

One call to a builder turns arrays into one PyVista mesh, so many objects can be
drawn by a single actor. Builders take PyVista as ``pv``, since importing it is left
to the first view shown. The caller supplies any colours, to the builder or to the
actor that draws the mesh: nothing here reads the theme or a widget.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np

from mufinder.domain.photos import Boundary, PhotoArrow
from mufinder.science.photo_scene import bond_trims, default_bond_radii
from mufinder.science.photo_surfaces import cells_over


def unit_cell_geometry(cell: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    corners = np.array(
        [
            [0.0, 0.0, 0.0],
            cell[0],
            cell[1],
            cell[2],
            cell[0] + cell[1],
            cell[0] + cell[2],
            cell[1] + cell[2],
            cell[0] + cell[1] + cell[2],
        ],
        dtype=float,
    )
    edges = [
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 4),
        (1, 5),
        (2, 4),
        (2, 6),
        (3, 5),
        (3, 6),
        (4, 7),
        (5, 7),
        (6, 7),
    ]
    return corners, edges


def build_pyvista_unit_cell_mesh(pv, cell: np.ndarray):
    """Return the cell outline as one polyline mesh, so it is a single actor."""

    corners, edges = unit_cell_geometry(cell)
    lines = np.array([[2, start, end] for start, end in edges], dtype=np.int64).reshape(-1)
    return pv.PolyData(corners, lines=lines)


# Segments round each atom sphere, by the number of atoms drawn: (most atoms, segments).
# A small cell's atoms are large on screen and keep a fine sphere. In a large cell each atom
# covers few pixels, and the sphere meshes are most of the rebuild time and memory. The counts
# were chosen from rendered CoF2 supercells at the default viewer size, looking at the sphere
# silhouettes there and with the view zoomed in four times.
_SPHERE_RESOLUTION_BANDS: tuple[tuple[int, int], ...] = (
    (24, 60),
    (96, 40),
    (384, 28),
    (1536, 20),
)
_LARGEST_CELL_SPHERE_RESOLUTION = 16


def sphere_resolution(atom_count: int) -> int:
    """Segments round each sphere, in both directions, when ``atom_count`` atoms are drawn."""

    for most_atoms, resolution in _SPHERE_RESOLUTION_BANDS:
        if atom_count <= most_atoms:
            return resolution
    return _LARGEST_CELL_SPHERE_RESOLUTION


def build_pyvista_sphere_mesh(
    pv,
    *,
    radius: float,
    center: np.ndarray | tuple[float, float, float],
    resolution: int,
):
    """A sphere of ``resolution`` segments both round its axis and from pole to pole."""

    return pv.Sphere(
        radius=float(radius),
        center=tuple(float(value) for value in np.asarray(center, dtype=float)),
        theta_resolution=int(resolution),
        phi_resolution=int(resolution),
    )


def build_pyvista_sphere_glyphs(
    pv,
    *,
    positions: np.ndarray,
    radii: np.ndarray,
    resolution: int,
    point_data: Mapping[str, np.ndarray] | None = None,
):
    """One mesh of a sphere per position, each sphere's points one block in position order."""

    points = pv.PolyData(np.asarray(positions, dtype=float))
    points["glyph_radius"] = np.asarray(radii, dtype=float)
    for name, values in (point_data or {}).items():
        points[name] = values
    unit_sphere = build_pyvista_sphere_mesh(
        pv,
        radius=1.0,
        center=(0.0, 0.0, 0.0),
        resolution=resolution,
    )
    return points.glyph(scale="glyph_radius", orient=False, geom=unit_sphere, factor=1.0)


def build_pyvista_atom_glyph_mesh(
    pv,
    *,
    positions: np.ndarray,
    radii: np.ndarray,
    colors: np.ndarray,
    resolution: int,
):
    rgb = np.asarray(np.clip(np.asarray(colors, dtype=float), 0.0, 1.0) * 255.0, dtype=np.uint8)
    return build_pyvista_sphere_glyphs(
        pv,
        positions=positions,
        radii=radii,
        resolution=resolution,
        point_data={"atom_rgb": rgb},
    )


DIAMOND_UNIT_VERTICES = np.array(
    [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=float,
)
_DIAMOND_UNIT_TRIANGLES = np.array(
    [
        [0, 2, 4],
        [2, 1, 4],
        [1, 3, 4],
        [3, 0, 4],
        [2, 0, 5],
        [1, 2, 5],
        [3, 1, 5],
        [0, 3, 5],
    ],
    dtype=np.int64,
)


def build_pyvista_diamond_glyph_mesh(
    pv,
    *,
    positions: np.ndarray,
    radii: np.ndarray,
    colors: np.ndarray,
):
    """One mesh of a regular octahedron per position, each diamond's 6 vertices in position order."""

    coords = np.asarray(positions, dtype=float).reshape(-1, 3)
    scales = np.asarray(radii, dtype=float).reshape(-1)
    count = len(coords)
    block_size = len(DIAMOND_UNIT_VERTICES)
    placed = coords[:, None, :] + scales[:, None, None] * DIAMOND_UNIT_VERTICES[None, :, :]
    offsets = (np.arange(count, dtype=np.int64) * block_size)[:, None, None]
    triangles = _DIAMOND_UNIT_TRIANGLES[None, :, :] + offsets
    padded = np.empty((count, len(_DIAMOND_UNIT_TRIANGLES), 4), dtype=np.int64)
    padded[:, :, 0] = 3
    padded[:, :, 1:] = triangles
    rgb = np.asarray(np.clip(np.asarray(colors, dtype=float), 0.0, 1.0) * 255.0, dtype=np.uint8)
    mesh = pv.PolyData(placed.reshape(-1, 3), faces=padded.reshape(-1))
    mesh.point_data["atom_rgb"] = np.repeat(rgb, block_size, axis=0)
    return mesh


_SPIN_ARROW_RESOLUTION = 18
_SPIN_SHAFT_OPACITY = 0.88
_SPIN_HEAD_OPACITY = 0.9
_LINE_OVERLAY_ARROW_RESOLUTION = 20


@dataclass(frozen=True, slots=True)
class _SpinArrowLayout:
    """Where each spin arrow sits: one entry per atom whose moment is not zero.

    ``rows`` are the arrows' atoms as rows of the positions given. An arrow is
    centred on its atom and points along the moment (a scalar spin points along
    ``+z``); its shaft runs from ``tails`` to ``shaft_ends`` and its head from
    ``shaft_ends`` to ``tips``. ``points_up`` is whether the moment's ``z``
    component is not negative, which sets the arrow's colour.
    """

    rows: np.ndarray
    directions: np.ndarray
    tails: np.ndarray
    shaft_ends: np.ndarray
    tips: np.ndarray
    shaft_radii: np.ndarray
    head_radii: np.ndarray
    points_up: np.ndarray


def spin_arrow_layout(
    positions: np.ndarray, radii: np.ndarray, spins: np.ndarray
) -> _SpinArrowLayout:
    """Lay out the spin arrows of atoms at ``positions`` with ``radii`` and ``spins``.

    ``spins`` holds one scalar spin or one moment vector per atom. The arrow's
    length grows with the moment and the atom's radius; its head takes 38 % of
    it, at least 0.12 Å and at most 45 %.
    """

    positions = np.asarray(positions, dtype=float).reshape(-1, 3)
    radii = np.asarray(radii, dtype=float).reshape(-1)
    spin_values = np.asarray(spins, dtype=float)
    if spin_values.ndim == 2 and spin_values.shape[1] == 3:
        vectors = spin_values.reshape(-1, 3)
    else:
        vectors = np.zeros((spin_values.size, 3), dtype=float)
        vectors[:, 2] = spin_values.reshape(-1)
    magnitudes = np.linalg.norm(vectors, axis=1)
    rows = np.flatnonzero(magnitudes > 1e-10)
    magnitudes = magnitudes[rows]
    directions = vectors[rows] / magnitudes[:, None]
    atom_radii = radii[rows]
    centres = positions[rows]
    arrow_lengths = np.maximum(0.3, magnitudes * 0.85) + 0.4 * atom_radii
    half_lengths = 0.5 * arrow_lengths
    head_lengths = np.minimum(np.maximum(0.12, arrow_lengths * 0.38), half_lengths * 0.9)
    shaft_tip_offsets = np.maximum(half_lengths - head_lengths, 0.05)
    return _SpinArrowLayout(
        rows=rows,
        directions=directions,
        tails=centres - directions * half_lengths[:, None],
        shaft_ends=centres + directions * shaft_tip_offsets[:, None],
        tips=centres + directions * half_lengths[:, None],
        shaft_radii=np.maximum(0.055, 0.12 * atom_radii),
        head_radii=np.maximum(0.12, 0.2 * atom_radii),
        points_up=directions[:, 2] >= 0.0,
    )


def _pyvista_cylinder_frames(directions: np.ndarray) -> np.ndarray:
    """The rotation PyVista's ``Cylinder`` gives a cylinder along each of ``directions``.

    Column 0 of each matrix is the direction; columns 1 and 2 are the frame
    PyVista builds from the ``y`` axis, so the facets sit where ``Cylinder`` puts them.
    """

    count = len(directions)
    helpers = np.tile(np.array([0.0, 1.0, 0.0]), (count, 1))
    along_y = np.all(np.isclose(directions, [0.0, 1.0, 0.0], rtol=1e-5, atol=1e-8), axis=1)
    along_minus_y = np.all(np.isclose(directions, [0.0, -1.0, 0.0], rtol=1e-5, atol=1e-8), axis=1)
    helpers[along_y] = [-1.0, 0.0, 0.0]
    helpers[along_minus_y] = [1.0, 0.0, 0.0]
    normals_z = np.cross(directions, helpers)
    normals_z /= np.linalg.norm(normals_z, axis=1)[:, None]
    normals_y = np.cross(normals_z, directions)
    return np.stack([directions, normals_y, normals_z], axis=2)


def _vtk_cone_frames(directions: np.ndarray) -> np.ndarray:
    """The rotation VTK's cone source gives a cone along each of ``directions``.

    VTK turns its ``+x`` cone half a turn about the bisector of ``+x`` and the
    direction; a direction with negative ``x`` is first turned half a turn about ``y``.
    """

    count = len(directions)
    flip = directions[:, 0] < 0.0
    axes = 0.5 * directions.copy()
    axes[:, 0] += np.where(flip, -0.5, 0.5)
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    frames = 2.0 * axes[:, :, None] * axes[:, None, :] - np.eye(3)[None, :, :]
    half_turn_y = np.diag([-1.0, 1.0, -1.0])
    frames[flip] = frames[flip] @ half_turn_y
    return frames.reshape(count, 3, 3)


def _padded_cells_index_mask(cells: np.ndarray) -> np.ndarray:
    """Which entries of a padded VTK cell array (``n, i0, ..., n, ...``) are point indices."""

    mask = np.ones(len(cells), dtype=bool)
    cursor = 0
    while cursor < len(cells):
        mask[cursor] = False
        cursor += int(cells[cursor]) + 1
    return mask


@cache
def _spin_arrow_template(pv) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One unit arrow along ``+x``: its shaft points, head points, padded cells and which
    cell entries are point indices (the head's indices follow the shaft's points)."""

    shaft = pv.Cylinder(radius=1.0, height=1.0, resolution=_SPIN_ARROW_RESOLUTION)
    head = pv.Cone(radius=1.0, height=1.0, resolution=_SPIN_ARROW_RESOLUTION)
    shaft_points = np.asarray(shaft.points, dtype=float)
    head_points = np.asarray(head.points, dtype=float)
    shaft_cells = np.asarray(shaft.faces, dtype=np.int64)
    head_cells = np.asarray(head.faces, dtype=np.int64)
    head_cells = np.where(
        _padded_cells_index_mask(head_cells), head_cells + len(shaft_points), head_cells
    )
    arrow_cells = np.concatenate([shaft_cells, head_cells])
    return shaft_points, head_points, arrow_cells, _padded_cells_index_mask(arrow_cells)


def build_pyvista_spin_arrow_mesh(
    pv,
    layout: _SpinArrowLayout,
    *,
    up_rgb: tuple[int, int, int],
    down_rgb: tuple[int, int, int],
):
    """One mesh of every spin arrow in ``layout``: a cylinder shaft and a cone head each.

    Each arrow is one equal block of points, in ``layout`` order, so the mesh
    moves with its atoms like the atom glyphs. The arrows are the shapes
    PyVista's ``Cylinder`` and ``Cone`` draw between the same points, with
    ``spin_rgba`` colouring them ``up_rgb`` or ``down_rgb`` (0 to 255) by
    direction and giving shaft and head their opacities. ``None`` when there is no arrow.
    """

    count = len(layout.rows)
    if count == 0:
        return None
    shaft_points, head_points, arrow_cells, index_mask = _spin_arrow_template(pv)

    def place(unit_points, frames, lengths, radii, centres) -> np.ndarray:
        scaled = unit_points[None, :, :] * np.stack([lengths, radii, radii], axis=1)[:, None, :]
        return np.einsum("nij,npj->npi", frames, scaled) + centres[:, None, :]

    shaft_vectors = layout.shaft_ends - layout.tails
    head_vectors = layout.tips - layout.shaft_ends
    placed_shafts = place(
        shaft_points,
        _pyvista_cylinder_frames(layout.directions),
        np.linalg.norm(shaft_vectors, axis=1),
        layout.shaft_radii,
        0.5 * (layout.tails + layout.shaft_ends),
    )
    placed_heads = place(
        head_points,
        _vtk_cone_frames(layout.directions),
        np.linalg.norm(head_vectors, axis=1),
        layout.head_radii,
        0.5 * (layout.shaft_ends + layout.tips),
    )
    points = np.concatenate([placed_shafts, placed_heads], axis=1).reshape(-1, 3)

    block_size = len(shaft_points) + len(head_points)
    offsets = np.arange(count, dtype=np.int64)[:, None] * block_size
    cells = arrow_cells[None, :] + offsets * index_mask[None, :]

    rgb = np.where(layout.points_up[:, None], up_rgb, down_rgb).astype(np.uint8)
    alpha = np.concatenate(
        [
            np.full(len(shaft_points), round(255 * _SPIN_SHAFT_OPACITY)),
            np.full(len(head_points), round(255 * _SPIN_HEAD_OPACITY)),
        ]
    ).astype(np.uint8)
    rgba = np.empty((count, block_size, 4), dtype=np.uint8)
    rgba[:, :, :3] = rgb[:, None, :]
    rgba[:, :, 3] = alpha[None, :]

    mesh = pv.PolyData(points, faces=cells.reshape(-1))
    mesh.point_data["spin_rgba"] = rgba.reshape(-1, 4)
    return mesh


def build_pyvista_photo_arrow_mesh(pv, arrows: Sequence[PhotoArrow], colours: np.ndarray):
    """The spin arrows of a figure as one mesh, coloured by its point array ``"rgb"``.

    ``colours`` has a row of 0 to 255 for each.
    """

    starts, necks, ends = (
        np.array([getattr(arrow, part) for arrow in arrows]) for part in ("start", "neck", "end")
    )
    along = ends - starts
    layout = _SpinArrowLayout(
        rows=np.arange(len(arrows)),
        directions=along / np.linalg.norm(along, axis=1)[:, None],
        tails=starts,
        shaft_ends=necks,
        tips=ends,
        shaft_radii=np.array([arrow.radius for arrow in arrows]),
        head_radii=np.array([arrow.head_radius for arrow in arrows]),
        points_up=np.ones(len(arrows), dtype=bool),
    )
    mesh = build_pyvista_spin_arrow_mesh(pv, layout, up_rgb=(0, 0, 0), down_rgb=(0, 0, 0))
    mesh.clear_data()
    mesh.point_data["rgb"] = np.repeat(colours, mesh.n_points // len(arrows), axis=0)
    return mesh


def build_pyvista_repeated_surface_mesh(
    pv,
    points: np.ndarray,
    triangles: np.ndarray,
    cell: np.ndarray,
    boundary: Boundary,
):
    """A surface over the home cell repeated in each cell that ``boundary`` takes in, cut to it.

    ``None`` when nothing of it lies there.
    """

    if any(low == high for low, high in boundary):
        return None
    shifts = cells_over(boundary) @ cell
    repeated = (points[None] + shifts[:, None]).reshape(-1, 3)
    rows = (triangles[None] + (np.arange(len(shifts)) * len(points))[:, None, None]).reshape(-1, 3)
    mesh = pv.PolyData.from_regular_faces(repeated.astype(np.float32), rows)
    reciprocal = np.linalg.inv(cell).T
    for axis, limits in enumerate(boundary):
        for limit, way in zip(limits, (1.0, -1.0), strict=True):
            if limit != round(limit) and mesh.n_cells:
                normal = reciprocal[axis] / np.linalg.norm(reciprocal[axis])
                mesh = mesh.clip(normal=way * normal, origin=limit * cell[axis], invert=False)
    return mesh.triangulate() if mesh.n_cells else None


@cache
def _line_overlay_cone_template(pv) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One unit cone along ``+x`` for line-overlay arrowheads: points, padded faces, index mask."""

    head = pv.Cone(
        radius=1.0,
        height=1.0,
        resolution=_LINE_OVERLAY_ARROW_RESOLUTION,
        capping=True,
    )
    points = np.asarray(head.points, dtype=float)
    faces = np.asarray(head.faces, dtype=np.int64)
    return points, faces, _padded_cells_index_mask(faces)


def build_pyvista_line_segments_mesh(pv, starts: np.ndarray, ends: np.ndarray):
    """One polyline mesh holding every ``(start, end)`` line segment."""

    count = len(starts)
    if count == 0:
        return None
    points = np.empty((2 * count, 3), dtype=float)
    points[0::2] = starts
    points[1::2] = ends
    lines = np.empty((count, 3), dtype=np.int64)
    lines[:, 0] = 2
    lines[:, 1] = np.arange(0, 2 * count, 2, dtype=np.int64)
    lines[:, 2] = np.arange(1, 2 * count, 2, dtype=np.int64)
    return pv.PolyData(points, lines=lines.reshape(-1))


def build_pyvista_arrow_cones_mesh(
    pv,
    *,
    centers: np.ndarray,
    directions: np.ndarray,
    heights: np.ndarray,
    radius: float,
):
    """One surface mesh holding every cone arrowhead in a line-overlay style group."""

    count = len(centers)
    if count == 0:
        return None
    cone_points, cone_faces, index_mask = _line_overlay_cone_template(pv)
    frames = _vtk_cone_frames(directions)
    radii = np.full(count, float(radius), dtype=float)
    scaled = cone_points[None, :, :] * np.stack([heights, radii, radii], axis=1)[:, None, :]
    placed = np.einsum("nij,npj->npi", frames, scaled) + centers[:, None, :]
    block_size = len(cone_points)
    offsets = np.arange(count, dtype=np.int64)[:, None] * block_size
    faces = cone_faces[None, :] + offsets * index_mask[None, :]
    return pv.PolyData(placed.reshape(-1, 3), faces=faces.reshape(-1))


def translated_glyph_points(mesh, offsets: np.ndarray) -> np.ndarray | None:
    """The points of glyph ``mesh`` with the glyph of input point ``i`` moved by ``offsets[i]``.

    A glyph mesh holds one equal block of points per input point, in input order.
    ``None`` when ``mesh`` does not split into ``len(offsets)`` blocks.
    """

    count = len(offsets)
    if mesh is None or count == 0:
        return None
    points = np.asarray(mesh.points, dtype=float)
    if points.ndim != 2 or len(points) == 0 or len(points) % count:
        return None
    blocks = points.reshape(count, -1, 3) + np.asarray(offsets, dtype=float)[:, None, :]
    return blocks.reshape(-1, 3)


@dataclass(frozen=True, slots=True)
class PyVistaBonds:
    """Every bond to draw, one row each: ``atoms`` pairs joined from ``starts`` to ``ends``."""

    atoms: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    start_colors: np.ndarray
    end_colors: np.ndarray
    radii: np.ndarray
    start_radii: np.ndarray
    end_radii: np.ndarray

    @classmethod
    def between(
        cls,
        first: np.ndarray,
        second: np.ndarray,
        starts: np.ndarray,
        ends: np.ndarray,
        colors: np.ndarray,
        radii: np.ndarray,
    ) -> PyVistaBonds:
        """The bonds from atoms ``first`` at ``starts`` to atoms ``second`` at ``ends``."""

        return cls(
            atoms=np.column_stack([first, second]),
            starts=starts,
            ends=ends,
            start_colors=colors[first],
            end_colors=colors[second],
            radii=default_bond_radii(radii[first], radii[second]),
            start_radii=radii[first],
            end_radii=radii[second],
        )


_BOND_SIDES = 18
# Half the length of the step at a bond's midpoint where its colour changes, in Å.
_BOND_COLOUR_STEP = 1e-3


def bond_points(rings: int) -> int:
    """How many points in a row of a bond mesh are one bond's."""

    return 2 * rings * _BOND_SIDES


def build_pyvista_bond_tube_mesh(
    pv,
    *,
    starts: np.ndarray,
    midpoints: np.ndarray,
    ends: np.ndarray,
    start_colors: np.ndarray,
    end_colors: np.ndarray,
    radii: np.ndarray,
    rings: int = 2,
):
    """One open tube per row, a bond from ``starts`` to ``ends``.

    Each bond is one tube, so its two halves share their rings and meet without a
    seam; the half from start to midpoint is in the start colour and the
    rest in the end colour, the colour changing over a step of
    ``2 * _BOND_COLOUR_STEP`` at the midpoint. Each half has ``rings`` rings of points, and
    each tube its own radius and ``bond_points(rings)`` points in a row. The
    colour is the point array ``"rgb"``. ``None`` when there is nothing to draw.
    """

    count = len(starts)
    if count == 0:
        return None

    lengths = np.linalg.norm(ends - starts, axis=1)
    axes = (ends - starts) / np.maximum(lengths, 1e-12)[:, None]
    step = np.minimum(_BOND_COLOUR_STEP, 0.25 * lengths)[:, None] * axes
    points = np.concatenate(
        [
            np.linspace(starts, midpoints - step, rings, axis=1),
            np.linspace(midpoints + step, ends, rings, axis=1),
        ],
        axis=1,
    )
    lines = np.empty((count, 2 * rings + 1), dtype=np.int64)
    lines[:, 0] = 2 * rings
    lines[:, 1:] = np.arange(2 * rings * count).reshape(count, 2 * rings)
    colours = np.repeat(np.stack([start_colors, end_colors], axis=1), rings, axis=1)

    poly = pv.PolyData()
    poly.points = points.reshape(-1, 3)
    poly.lines = lines.ravel()
    poly.point_data["rgb"] = np.asarray(
        np.clip(colours.reshape(-1, 3), 0.0, 1.0) * 255.0, dtype=np.uint8
    )
    poly.point_data["tube_radius"] = np.repeat(np.maximum(radii, 1e-4), 2 * rings)
    # Open tubes: the outer ends lie inside the atom spheres.
    tubes = poly.tube(scalars="tube_radius", absolute=True, n_sides=_BOND_SIDES, capping=False)
    if tubes.n_cells == 0:
        # Every bond was too short for the tube filter to draw.
        return None
    tubes.point_data.remove("tube_radius")
    return tubes


def _trim_bonds_to_surfaces(bonds: PyVistaBonds) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rows of ``bonds`` with a length, and where each one's visible part starts and ends."""

    vectors = bonds.ends - bonds.starts
    lengths = np.linalg.norm(vectors, axis=1)
    rows = np.flatnonzero(lengths > 1e-12)
    lengths = lengths[rows]
    directions = vectors[rows] / lengths[:, None]
    start_trims, end_trims = bond_trims(bonds.start_radii[rows], bonds.end_radii[rows], lengths)
    return (
        rows,
        bonds.starts[rows] + directions * start_trims[:, None],
        bonds.ends[rows] - directions * end_trims[:, None],
    )


def build_pyvista_bond_mesh(pv, bonds: PyVistaBonds, rings: int = 2):
    """One tube mesh drawing every bond, or ``None`` when there is no bond to draw.

    Each bond is one tube from one atom's surface to the other's, each half up to
    its midpoint in its own atom's colour.
    """

    rows, starts, ends = _trim_bonds_to_surfaces(bonds)
    return build_pyvista_bond_tube_mesh(
        pv,
        starts=starts,
        midpoints=0.5 * (bonds.starts[rows] + bonds.ends[rows]),
        ends=ends,
        start_colors=bonds.start_colors[rows],
        end_colors=bonds.end_colors[rows],
        radii=bonds.radii[rows],
        rings=rings,
    )


#: Half the height of the view that shows an axis triad whole, letters included.
AXIS_TRIAD_HALF_HEIGHT = 1.46
_TRIAD_HUB_RADIUS = 0.11
_TRIAD_HUB_RESOLUTION = 32
_TRIAD_SHAFT_RADIUS = 0.06
_TRIAD_SHAFT_END = 0.72
_TRIAD_HEAD_RADIUS = 0.13
_TRIAD_HEAD_LENGTH = 0.24
_TRIAD_LETTER_OFFSET = 0.26


@dataclass(frozen=True, slots=True)
class AxisTriadParts:
    """An axis triad about the origin: its hub, each axis's shaft and head, and where
    the letters ``a``, ``b`` and ``c`` go."""

    hub: Any
    axes: tuple[tuple[Any, Any], ...]
    letter_positions: np.ndarray


def axis_triad_parts(pv, cell: np.ndarray) -> AxisTriadParts:
    """The axis triad of ``cell``: arrows of one length along its three vectors.

    A vector of no length is drawn along its Cartesian axis.
    """

    vectors = np.asarray(cell, dtype=float).reshape(3, 3)
    lengths = np.linalg.norm(vectors, axis=1)
    directions = np.where(
        lengths[:, None] > 1e-12, vectors / np.maximum(lengths, 1e-12)[:, None], np.eye(3)
    )
    shaft_start = 0.55 * _TRIAD_HUB_RADIUS
    axes = tuple(
        (
            pv.Cylinder(
                center=0.5 * (shaft_start + _TRIAD_SHAFT_END) * direction,
                direction=direction,
                radius=_TRIAD_SHAFT_RADIUS,
                height=_TRIAD_SHAFT_END - shaft_start,
                resolution=28,
            ),
            pv.Cone(
                center=(_TRIAD_SHAFT_END + 0.5 * _TRIAD_HEAD_LENGTH) * direction,
                direction=direction,
                height=_TRIAD_HEAD_LENGTH,
                radius=_TRIAD_HEAD_RADIUS,
                resolution=36,
            ),
        )
        for direction in directions
    )
    return AxisTriadParts(
        hub=build_pyvista_sphere_mesh(
            pv,
            radius=_TRIAD_HUB_RADIUS,
            center=(0.0, 0.0, 0.0),
            resolution=_TRIAD_HUB_RESOLUTION,
        ),
        axes=axes,
        letter_positions=(_TRIAD_SHAFT_END + _TRIAD_HEAD_LENGTH + _TRIAD_LETTER_OFFSET)
        * directions,
    )


def axis_triad_actor(pv, mesh, color: str, *, ambient: float, diffuse: float):
    """The actor that draws one part of an axis triad, matt and in one colour."""

    smooth = mesh.compute_normals(cell_normals=False, split_vertices=False)
    actor = pv.Actor(mapper=pv.DataSetMapper(smooth))
    actor.prop.color = color
    actor.prop.interpolation = "Phong"
    actor.prop.ambient = ambient
    actor.prop.diffuse = diffuse
    actor.prop.specular = 0.0
    return actor
