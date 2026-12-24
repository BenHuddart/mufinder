"""What a Photo mode figure draws, and the view of it on the page."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from itertools import combinations_with_replacement
import math

from ase.data import atomic_numbers, covalent_radii
import numpy as np
from scipy.spatial import cKDTree

from mufinder.domain.photos import (
    AtomStyle,
    BondStyle,
    Pair,
    PhotoAtom,
    PhotoBond,
    PhotoCamera,
    PhotoDrawing,
    PhotoEdits,
    PhotoScene,
    Vector,
    pair,
)

#: Two atoms bond when they are closer than their covalent radii, scaled by this, reach.
BOND_REACH = 1.15
#: The share of the page a fitted structure fills along its tighter side.
_FIT_SHARE = 0.92
#: The closest an up vector may lie to the line of sight, as the cosine between them.
_MOST_ALIGNED_UP = 0.96


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def _vector(values: np.ndarray) -> Vector:
    return (float(values[0]), float(values[1]), float(values[2]))


def default_bond_radii(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The radii of bonds between atoms of radii ``first`` and ``second``."""

    return np.clip(0.18 * np.minimum(first, second), 0.06, 0.16)


def drawing(scene: PhotoScene, edits: PhotoEdits) -> PhotoDrawing:
    """``scene`` as ``edits`` have it drawn."""

    atoms = tuple(
        styled(styled(atom, edits.groups.get(atom.group)), edits.atoms.get(atom.key))
        for atom in scene.atoms
        if atom.key not in edits.hidden_atoms
    )
    return PhotoDrawing(
        atoms=atoms,
        bonds=_bonds(atoms, edits) if edits.show_bonds else (),
        cell=scene.cell,
        show_cell=edits.show_cell,
        cell_line_pt=edits.cell_line_pt,
        cell_color=edits.cell_color,
        glossy=edits.glossy,
    )


def styled(atom: PhotoAtom, style: AtomStyle | None) -> PhotoAtom:
    """``atom`` with the parts that ``style`` sets."""

    if style is None:
        return atom
    return replace(
        atom,
        radius=atom.radius if style.radius is None else style.radius,
        color=atom.color if style.color is None else style.color,
        opacity=atom.opacity if style.opacity is None else style.opacity,
    )


def _bonds(atoms: Sequence[PhotoAtom], edits: PhotoEdits) -> tuple[PhotoBond, ...]:
    """The bonds between ``atoms`` where they are drawn, each once.

    A bond is as faint as the fainter of its atoms.
    """

    radii = np.array([atom.radius for atom in atoms])
    bonds = []
    for first, second in _bonded_rows(atoms, edits):
        one, other = atoms[first], atoms[second]
        if pair(one.key, other.key) in edits.hidden_bonds:
            continue
        style = edits.bonds.get(pair(one.group, other.group), BondStyle())
        bonds.append(
            PhotoBond(
                first=int(first),
                second=int(second),
                radius=(
                    float(default_bond_radii(radii[first], radii[second]))
                    if style.radius is None
                    else style.radius
                ),
                first_color=style.color or one.color,
                second_color=style.color or other.color,
                opacity=min(one.opacity, other.opacity),
            )
        )
    return tuple(bonds)


def _bonded_rows(atoms: Sequence[PhotoAtom], edits: PhotoEdits) -> np.ndarray:
    """The pairs of rows close enough to bond. A marker has no element, so none has any."""

    rows = np.array([row for row, atom in enumerate(atoms) if atom.symbol in atomic_numbers], int)
    if len(rows) < 2:
        return np.empty((0, 2), dtype=int)
    positions = np.array([atoms[row].position for row in rows])
    reach = BOND_REACH * covalent_radii[[atomic_numbers[atoms[row].symbol] for row in rows]]
    lengths = {
        groups: style.longest for groups, style in edits.bonds.items() if style.longest is not None
    }
    farthest = max([2.0 * float(reach.max()), *lengths.values()])
    pairs = cKDTree(positions).query_pairs(farthest, output_type="ndarray")
    distances = np.linalg.norm(positions[pairs[:, 0]] - positions[pairs[:, 1]], axis=1)
    limits = reach[pairs[:, 0]] + reach[pairs[:, 1]]
    if lengths:
        names = [atoms[row].group for row in rows]
        for index, (one, other) in enumerate(pairs):
            limits[index] = lengths.get(pair(names[one], names[other]), limits[index])
    bonded = pairs[distances <= limits]
    return rows[bonded[np.lexsort((bonded[:, 1], bonded[:, 0]))]]


def default_longest(scene: PhotoScene, groups: Pair) -> float:
    """How far apart atoms of two groups still bond when no length is set, in Å."""

    symbols = {atom.group: atom.symbol for atom in scene.atoms}
    return BOND_REACH * float(sum(covalent_radii[atomic_numbers[symbols[g]]] for g in groups))


def bonded_groups(scene: PhotoScene) -> list[Pair]:
    """Every pair of groups whose atoms may bond, those that do without edits first."""

    groups = list(
        dict.fromkeys(atom.group for atom in scene.atoms if atom.symbol in atomic_numbers)
    )
    joined = drawing(scene, PhotoEdits(show_bonds=True))
    bonding = dict.fromkeys(
        pair(joined.atoms[bond.first].group, joined.atoms[bond.second].group)
        for bond in joined.bonds
    )
    every = (pair(one, other) for one, other in combinations_with_replacement(groups, 2))
    return [*bonding, *(groups for groups in every if groups not in bonding)]


def on_page(camera: PhotoCamera, points: np.ndarray) -> np.ndarray:
    """Where ``points`` are drawn, in mm right of and above the page's centre."""

    offsets = np.asarray(points, dtype=float).reshape(-1, 3) - np.asarray(camera.focus)
    return camera.mm_per_ang * offsets @ np.column_stack(view_axes(camera))


def picked(
    drawn: PhotoDrawing, camera: PhotoCamera, right_mm: float, up_mm: float, slack_mm: float
) -> PhotoAtom | PhotoBond | None:
    """What is drawn frontmost at a point of the page, or ``None``.

    The point is in mm right of and above the page's centre. ``slack_mm`` is how far
    beside a thin bond still counts as on it.
    """

    if not drawn.atoms:
        return None
    point = np.array([right_mm, up_mm])
    positions = np.array([atom.position for atom in drawn.atoms])
    places = on_page(camera, positions)
    depths = positions @ np.asarray(camera.direction)
    radii = np.array([atom.radius for atom in drawn.atoms])
    beside = np.linalg.norm(places - point, axis=1) / camera.mm_per_ang
    found: list[tuple[bool, float, PhotoAtom | PhotoBond]] = [
        (
            drawn.atoms[row].on_top,
            float(depths[row] + math.sqrt(radii[row] ** 2 - beside[row] ** 2)),
            drawn.atoms[row],
        )
        for row in np.flatnonzero(beside <= radii)
    ]
    for bond in drawn.bonds:
        start, along = places[bond.first], places[bond.second] - places[bond.first]
        share = float(np.dot(point - start, along)) / max(float(along @ along), 1e-12)
        if not 0.0 <= share <= 1.0:
            continue
        off = float(np.linalg.norm(start + share * along - point))
        if off <= max(bond.radius * camera.mm_per_ang, slack_mm):
            depth = depths[bond.first] + share * (depths[bond.second] - depths[bond.first])
            found.append((False, float(depth) + bond.radius, bond))
    return max(found, key=lambda entry: entry[:2])[2] if found else None


def view_axes(camera: PhotoCamera) -> tuple[np.ndarray, np.ndarray]:
    """The unit vectors that point right and up on the page."""

    up = np.asarray(camera.up)
    return np.cross(up, np.asarray(camera.direction)), up


def looking_from(direction: Sequence[float], up: Sequence[float]) -> PhotoCamera:
    """A camera on the ``direction`` side with ``up`` as near upwards as it can be."""

    towards = _unit(np.asarray(direction, dtype=float))
    upwards = np.asarray(up, dtype=float)
    upwards = _unit(upwards - np.dot(upwards, towards) * towards)
    return PhotoCamera(_vector(towards), _vector(upwards), (0.0, 0.0, 0.0), 1.0)


def looking_along(scene: PhotoScene, axis: int) -> PhotoCamera:
    """A camera looking along lattice vector ``axis``, with another lattice vector upwards.

    ``c`` points up when looking along ``a`` or ``b``, and ``a`` when looking along ``c``,
    as in the structure viewer, unless the two vectors are nearly parallel.
    """

    vectors = [_unit(np.asarray(vector, dtype=float)) for vector in scene.cell]
    others = {0: (2, 1), 1: (2, 0), 2: (0, 1)}[axis]
    up = next(
        (
            vectors[other]
            for other in others
            if abs(float(np.dot(vectors[axis], vectors[other]))) < _MOST_ALIGNED_UP
        ),
        vectors[others[-1]],
    )
    return looking_from(vectors[axis], up)


def fitted(
    camera: PhotoCamera, scene: PhotoDrawing, width_mm: float, height_mm: float
) -> PhotoCamera:
    """``camera`` moved and zoomed so all of ``scene`` is centred on the page and fills it."""

    right, up = view_axes(camera)
    points = np.array([atom.position for atom in scene.atoms], dtype=float).reshape(-1, 3)
    radii = np.array([atom.radius for atom in scene.atoms], dtype=float)
    if scene.show_cell or not len(points):
        corners = np.array(
            [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float
        ) @ np.asarray(scene.cell, dtype=float)
        points = np.vstack([points, corners])
        radii = np.concatenate([radii, np.zeros(len(corners))])
    across = points @ np.column_stack([right, up])
    low = (across - radii[:, None]).min(axis=0)
    high = (across + radii[:, None]).max(axis=0)
    middle = 0.5 * (low + high)
    span = np.maximum(high - low, 1e-6)
    direction = np.asarray(camera.direction)
    # On the plane through the middle of the structure, so depth stays balanced about it.
    depth = 0.5 * float((points @ direction).min() + (points @ direction).max())
    return replace(
        camera,
        focus=_vector(middle[0] * right + middle[1] * up + depth * direction),
        mm_per_ang=_FIT_SHARE * float(min(width_mm / span[0], height_mm / span[1])),
    )


def turned(camera: PhotoCamera, right_deg: float, up_deg: float) -> PhotoCamera:
    """``camera`` after the structure is turned to the right and upwards about its focus."""

    right, up = view_axes(camera)
    direction = np.asarray(camera.direction)
    yaw, pitch = math.radians(-right_deg), math.radians(-up_deg)
    towards = direction * math.cos(yaw) + right * math.sin(yaw)
    towards_after = towards * math.cos(pitch) + up * math.sin(pitch)
    up_after = up * math.cos(pitch) - towards * math.sin(pitch)
    turned_view = looking_from(towards_after, up_after)
    return replace(camera, direction=turned_view.direction, up=turned_view.up)


def moved(camera: PhotoCamera, right_mm: float, up_mm: float) -> PhotoCamera:
    """``camera`` after the structure is moved on the page."""

    right, up = view_axes(camera)
    shift = (right_mm * right + up_mm * up) / camera.mm_per_ang
    return replace(camera, focus=_vector(np.asarray(camera.focus) - shift))


def zoomed(camera: PhotoCamera, factor: float, right_mm: float, up_mm: float) -> PhotoCamera:
    """``camera`` with the structure ``factor`` times larger about a point of the page.

    The point is given in mm to the right of and above the page's centre, and what is
    drawn there stays there.
    """

    closer = replace(camera, mm_per_ang=camera.mm_per_ang * factor)
    return moved(closer, right_mm * (1.0 - factor), up_mm * (1.0 - factor))
