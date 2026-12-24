"""Which atoms a Photo mode figure shows, and which of them bond."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import math

from ase.data import atomic_numbers, covalent_radii
from ase.neighborlist import primitive_neighbor_list
import numpy as np
from scipy.spatial import cKDTree

from mufinder.domain.photos import (
    AtomKey,
    Boundary,
    Pair,
    PhotoAtom,
    PhotoEdits,
    PhotoScene,
    pair_of,
)
from mufinder.science.lattice import lattice_plane_heights

#: Two atoms bond when they are closer than their covalent radii, scaled by this, reach.
BOND_REACH = 1.15
#: Atoms as far apart as the longest length set still bond, whatever rounding makes of it.
_LENGTH_SLACK = 1e-6
#: An atom this close to a boundary, in Å, counts as on it: a relaxed atom is rarely
#: exactly on the cell face it belongs to.
FACE_SLACK = 0.1

#: An atom of the scene, by row, in one cell of the crystal.
_Image = tuple[int, tuple[int, int, int]]
#: For each atom, the atoms it bonds to and how many cells away along each axis.
_Neighbours = list[list[_Image]]


def _is_crystal(scene: PhotoScene) -> bool:
    return bool(scene.atoms) and abs(np.linalg.det(np.asarray(scene.cell))) > 1e-9


def _home(scene: PhotoScene) -> tuple[np.ndarray, np.ndarray]:
    """Each atom's position in the home cell, or just below one of its faces.

    The first is fractional and the second Cartesian, unchanged for an atom already there.
    """

    cell = np.asarray(scene.cell)
    positions = np.array([atom.position for atom in scene.atoms])
    places = positions @ np.linalg.inv(cell)
    cells = np.floor(places + _face_slack(scene))
    return places - cells, positions - cells @ cell


def _face_slack(scene: PhotoScene) -> np.ndarray:
    # Never so wide that an atom would be near both faces of a thin cell at once.
    return np.minimum(FACE_SLACK / np.asarray(lattice_plane_heights(scene.cell)), 0.25)


def _within(scene: PhotoScene, boundary: Boundary) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Along each axis, the cells to try and whether each atom is within bounds in each."""

    places, slack = _home(scene)[0], _face_slack(scene) + 1e-9
    cells, inside = [], []
    for axis, (low, high) in enumerate(boundary):
        tried = np.arange(math.floor(low) - 1, math.ceil(high) + 2)
        at = places[:, axis, None] + tried
        cells.append(tried)
        inside.append((at >= low - slack[axis]) & (at <= high + slack[axis]))
    return cells, inside


def count_within(scene: PhotoScene, boundary: Boundary) -> int:
    """How many atoms and markers lie within ``boundary``."""

    if not _is_crystal(scene):
        return len(scene.atoms)
    _cells, inside = _within(scene, boundary)
    return int(np.prod([along.sum(axis=1) for along in inside], axis=0).sum())


def shown_atoms(
    scene: PhotoScene, edits: PhotoEdits
) -> tuple[tuple[PhotoAtom, ...], tuple[str, ...]]:
    """The atoms the boundary and the bonds across it bring in, and the endless groups.

    Atoms joined by bonds that go on through the whole crystal have no molecule to
    complete: their groups are the second value, and they stop at the boundary. A scene
    whose cell has no volume is shown as it is.
    """

    if not _is_crystal(scene):
        return scene.atoms, ()
    cells, inside = _within(scene, edits.boundary)
    along_a, along_b, along_c = inside
    found = np.argwhere(
        along_a[:, :, None, None] & along_b[:, None, :, None] & along_c[:, None, None, :]
    )
    images: list[_Image] = [
        (int(row), (int(cells[0][a]), int(cells[1][b]), int(cells[2][c]))) for row, a, b, c in found
    ]
    home = _home(scene)[1]
    endless: tuple[str, ...] = ()
    if edits.across == "neighbours":
        neighbours = _neighbours(scene, home, edits)
        images += [
            (other, _moved(cell, step)) for row, cell in images for other, step in neighbours[row]
        ]
    elif edits.across == "molecules":
        molecules, endless_rows = _molecules(_neighbours(scene, home, edits))
        images += _completed(images, molecules)
        endless = tuple(dict.fromkeys(scene.atoms[row].group for row in endless_rows))
    images = list(dict.fromkeys(images))
    rows = [row for row, _cell in images]
    positions = home[rows] + np.array([cell for _row, cell in images]).reshape(-1, 3) @ (
        np.asarray(scene.cell)
    )
    return (
        tuple(
            replace(
                scene.atoms[row],
                position=(float(x), float(y), float(z)),
                key=AtomKey(scene.atoms[row].key.name, cell),
            )
            for (row, cell), (x, y, z) in zip(images, positions, strict=True)
        ),
        endless,
    )


def _moved(cell: tuple[int, int, int], step: tuple[int, int, int]) -> tuple[int, int, int]:
    return (cell[0] + step[0], cell[1] + step[1], cell[2] + step[2])


def _neighbours(scene: PhotoScene, home: np.ndarray, edits: PhotoEdits) -> _Neighbours:
    """What each atom of the scene bonds to throughout the crystal."""

    neighbours: _Neighbours = [[] for _atom in scene.atoms]
    rows = _bonding(scene.atoms)
    if not len(rows):
        return neighbours
    farthest = _farthest(scene.atoms, rows, edits)
    first, second, distances, steps = primitive_neighbor_list(
        "ijdS", (True, True, True), np.asarray(scene.cell), home[rows], farthest
    )
    pairs = np.column_stack([first, second])
    bonded = _closer(distances, _limits(scene.atoms, rows, pairs, edits))
    for (one, other), (a, b, c) in zip(rows[pairs[bonded]], steps[bonded], strict=True):
        neighbours[one].append((int(other), (int(a), int(b), int(c))))
    return neighbours


def _molecules(neighbours: _Neighbours) -> tuple[list[list[_Image]], list[int]]:
    """One copy of each molecule, and the atoms whose bonds go on without end.

    Going round a molecule's bonds always leads back to the atom started from. Where it
    leads to the same atom in another cell, the bonds go on for ever.
    """

    molecules: list[list[_Image]] = []
    endless: list[int] = []
    seen: set[int] = set()
    for start in range(len(neighbours)):
        if start in seen:
            continue
        cells = {start: (0, 0, 0)}
        finite = True
        waiting = [start]
        while waiting:
            row = waiting.pop()
            for other, step in neighbours[row]:
                cell = _moved(cells[row], step)
                if other not in cells:
                    cells[other] = cell
                    waiting.append(other)
                elif cells[other] != cell:
                    finite = False
        seen.update(cells)
        if finite:
            molecules.append(list(cells.items()))
        else:
            endless.extend(sorted(cells))
    return molecules, endless


def _completed(images: list[_Image], molecules: list[list[_Image]]) -> list[_Image]:
    """Every atom of each molecule that has one of ``images`` in it, each molecule once."""

    place = {row: (at, cell) for at, atoms in enumerate(molecules) for row, cell in atoms}
    copies = dict.fromkeys(
        (place[row][0], _moved(cell, _back(place[row][1]))) for row, cell in images if row in place
    )
    return [(row, _moved(cell, step)) for at, step in copies for row, cell in molecules[at]]


def _back(cell: tuple[int, int, int]) -> tuple[int, int, int]:
    return (-cell[0], -cell[1], -cell[2])


def _bonding(atoms: Sequence[PhotoAtom]) -> np.ndarray:
    """The rows of the atoms that can bond. A marker has no element, so it cannot."""

    return np.array([row for row, atom in enumerate(atoms) if atom.symbol in atomic_numbers], int)


def _lengths(edits: PhotoEdits) -> dict[Pair, float]:
    return {
        groups: style.longest + _LENGTH_SLACK
        for groups, style in edits.bonds.items()
        if style.longest is not None
    }


def _reach(atoms: Sequence[PhotoAtom], rows: np.ndarray) -> np.ndarray:
    return BOND_REACH * covalent_radii[[atomic_numbers[atoms[row].symbol] for row in rows]]


def _farthest(atoms: Sequence[PhotoAtom], rows: np.ndarray, edits: PhotoEdits) -> float:
    return max([2.0 * float(_reach(atoms, rows).max()), *_lengths(edits).values()])


def _limits(
    atoms: Sequence[PhotoAtom], rows: np.ndarray, pairs: np.ndarray, edits: PhotoEdits
) -> np.ndarray:
    """How close the two atoms of each of ``pairs``, places in ``rows``, must be to bond."""

    reach = _reach(atoms, rows)
    limits = reach[pairs[:, 0]] + reach[pairs[:, 1]]
    lengths = _lengths(edits)
    if lengths:
        names = [atoms[row].group for row in rows]
        for index, (one, other) in enumerate(pairs):
            limits[index] = lengths.get(pair_of(names[one], names[other]), limits[index])
    return limits


def _closer(distances: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """Which distances are below their limits, the same for a bond's copy in every cell.

    Moving a bond to another cell changes its length in the last digits.
    """

    return np.round(distances, 9) < np.round(limits, 9)


def bonded_rows(atoms: Sequence[PhotoAtom], edits: PhotoEdits) -> np.ndarray:
    """The pairs of rows of ``atoms`` close enough to bond, each once."""

    rows = _bonding(atoms)
    if len(rows) < 2:
        return np.empty((0, 2), dtype=int)
    positions = np.array([atoms[row].position for row in rows])
    pairs = cKDTree(positions).query_pairs(_farthest(atoms, rows, edits), output_type="ndarray")
    distances = np.linalg.norm(positions[pairs[:, 0]] - positions[pairs[:, 1]], axis=1)
    bonded = pairs[_closer(distances, _limits(atoms, rows, pairs, edits))]
    return rows[bonded[np.lexsort((bonded[:, 1], bonded[:, 0]))]]
