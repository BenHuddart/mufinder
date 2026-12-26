"""The coordination polyhedra of a Photo mode figure."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from functools import lru_cache
from itertools import combinations
import math

from ase.data import atomic_numbers
import numpy as np

from mufinder.domain.photos import (
    PhotoAtom,
    PhotoEdits,
    PhotoPolyhedron,
    PhotoScene,
    PolyhedraStyle,
    pair_of,
)
from mufinder.science.photo_contents import is_crystal

#: Corners as far away as the longest distance set still count, whatever rounding makes of it.
_LENGTH_SLACK = 1e-6
#: Corners this near to their least-squares plane, in Å, make a flat shape: a square of relaxed atoms is
#: rarely exactly flat.
_FLAT = 0.1
#: Faces turned from each other by less than this are drawn as one, with no edge between.
_SAME_FACE = math.cos(math.radians(5.0))

#: The triangles and edges of a polyhedron, as rows of its corners.
_Faces = tuple[tuple[tuple[int, int, int], ...], tuple[tuple[int, int], ...]]
#: Its corners as well.
_Shape = tuple[np.ndarray, tuple[tuple[int, int, int], ...], tuple[tuple[int, int], ...]]


def centre_groups(scene: PhotoScene) -> list[str]:
    """The groups that polyhedra can be about or have their corners at, in the scene's order."""

    return list(
        dict.fromkeys(
            atom.group
            for atom in scene.atoms
            if atom.symbol in atomic_numbers and not atom.undistorted
        )
    )


def drawn_polyhedra(
    scene: PhotoScene, edits: PhotoEdits, atoms: Sequence[PhotoAtom]
) -> tuple[PhotoPolyhedron, ...]:
    """The polyhedra about those of ``atoms`` that ``edits`` have some about.

    One has all its corners even where the atoms there are hidden or beyond the boundary.
    """

    shapes = {
        name: shape
        for centre, style in edits.polyhedra.items()
        if style.shown
        for name, shape in _shapes(scene, centre, style).items()
    }
    drawn = []
    for atom in atoms if shapes else ():
        if atom.key.name not in shapes:
            continue
        style = edits.polyhedra[atom.group]
        corners, triangles, edges = shapes[atom.key.name]
        drawn.append(
            PhotoPolyhedron(
                group=atom.group,
                corners=tuple(map(tuple, (corners + atom.position).tolist())),
                triangles=triangles,
                edges=edges if style.edges else (),
                color=style.color or atom.color,
                opacity=style.opacity,
            )
        )
    return tuple(drawn)


def _shapes(scene: PhotoScene, centre: str, style: PolyhedraStyle) -> dict[str, _Shape]:
    """The polyhedron about each atom of the group ``centre``, by its name, if it has one."""

    from ase.neighborlist import primitive_neighbor_list

    atoms = [
        atom
        for atom in scene.atoms
        if atom.group in (centre, style.neighbour) and not atom.undistorted
    ]
    if not any(atom.group == centre for atom in atoms):
        return {}
    crystal = is_crystal(scene)
    positions = np.array([atom.position for atom in atoms])
    first, second, offsets = primitive_neighbor_list(
        "ijD",
        (crystal,) * 3,
        np.asarray(scene.cell) if crystal else np.eye(3),
        positions,
        style.longest + _LENGTH_SLACK,
    )
    corners = defaultdict(list)
    for one, other, offset in zip(first, second, offsets, strict=True):
        if atoms[one].group == centre and atoms[other].group == style.neighbour:
            corners[atoms[one].key.name].append(offset)
    shapes = {name: shape_of(_in_order(np.array(places))) for name, places in corners.items()}
    return {name: shape for name, shape in shapes.items() if shape is not None}


def _rounded(corners: np.ndarray) -> np.ndarray:
    # Adding 0 makes one zero of 0 and -0.
    return np.round(np.asarray(corners, dtype=float), 3) + 0.0


def _in_order(corners: np.ndarray) -> np.ndarray:
    """``corners`` in an order that is the same about each copy of an atom."""

    return corners[np.lexsort(_rounded(corners).T)]


def shape_of(corners: np.ndarray) -> _Shape | None:
    """The convex shape with ``corners``, flat if they are, or ``None`` if they make none.

    Its triangles go round so that their normals point outwards. A flat shape has each
    triangle both ways round, for its two sides.
    """

    # Rounded to 0.001 Å, so that the copies of an atom in a supercell have one shape.
    faces = _faces_and_edges(_rounded(corners).tobytes())
    return None if faces is None else (corners, *faces)


@lru_cache(maxsize=10_000)
def _faces_and_edges(written: bytes) -> _Faces | None:
    """The triangles and edges of the shape whose corners are ``written``.

    Each change to a figure draws all of it again, and a hull takes about 1 ms.
    """

    from scipy.spatial import ConvexHull, QhullError

    corners = np.frombuffer(written).reshape(-1, 3)
    if len(corners) < 3:
        return None
    middle = corners.mean(axis=0)
    _left, _sizes, axes = np.linalg.svd(corners - middle, full_matrices=True)
    places = (corners - middle) @ axes.T
    try:
        if np.abs(places[:, 2]).max() > _FLAT:
            return _faces(corners)
        if np.abs(places[:, 1]).max() <= _FLAT:
            return None
        ring = [int(row) for row in ConvexHull(places[:, :2]).vertices]
    except QhullError:
        return None
    halves = [(ring[0], ring[at], ring[at + 1]) for at in range(1, len(ring) - 1)]
    edges = tuple(pair_of(one, other) for one, other in zip(ring, ring[1:] + ring[:1]))
    return (*halves, *((a, c, b) for a, b, c in halves)), edges


def _faces(corners: np.ndarray) -> _Faces:
    """The triangles of the solid with ``corners``, and the edges between its faces."""

    from scipy.spatial import ConvexHull

    hull = ConvexHull(corners)
    triangles = []
    beside: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
    for (a, b, c), plane in zip(hull.simplices.tolist(), hull.equations, strict=True):
        turn = np.cross(corners[b] - corners[a], corners[c] - corners[a])
        triangles.append((a, b, c) if turn @ plane[:3] > 0.0 else (a, c, b))
        for edge in combinations((a, b, c), 2):
            beside[pair_of(*edge)].append(plane[:3])
    edges = [edge for edge, (one, other) in beside.items() if one @ other < _SAME_FACE]
    return tuple(triangles), tuple(edges)
