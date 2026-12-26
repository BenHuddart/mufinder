"""Which atoms a Photo mode figure shows, and which of them bond."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import replace
import math

from ase.data import atomic_numbers, covalent_radii
import numpy as np

from mufinder.domain.photos import (
    AtomKey,
    Boundary,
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
Neighbours = list[list[_Image]]


def is_crystal(scene: PhotoScene) -> bool:
    """Whether the scene repeats: it has atoms, and a cell with a volume."""

    return bool(scene.atoms) and abs(np.linalg.det(np.asarray(scene.cell))) > 1e-9


def _leads(scene: PhotoScene) -> np.ndarray:
    """The row each atom is placed by: its partner's for an undistorted atom, else its own.

    An undistorted atom so stays beside the atom it is compared with, even where the two
    lie on either side of a cell face.
    """

    rows = {atom.key.name: row for row, atom in enumerate(scene.atoms)}
    return np.array(
        [
            row if atom.partner is None else rows[atom.partner]
            for row, atom in enumerate(scene.atoms)
        ],
        dtype=int,
    )


def _home(scene: PhotoScene) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each atom's position in the home cell, or just below one of its faces.

    The first is the row each atom is placed by, the second fractional positions and the
    third Cartesian ones, unchanged for an atom already there.
    """

    cell = np.asarray(scene.cell)
    positions = np.array([atom.position for atom in scene.atoms])
    places = positions @ np.linalg.inv(cell)
    leads = _leads(scene)
    cells = np.floor(places + _face_slack(scene))[leads]
    return leads, places - cells, positions - cells @ cell


def home_cells(scene: PhotoScene) -> dict[str, tuple[int, int, int]]:
    """The cell each atom's own position is in, by its name: its copy there is drawn in cell 0."""

    if not is_crystal(scene):
        return {atom.key.name: (0, 0, 0) for atom in scene.atoms}
    _leads_of, places, _positions = _home(scene)
    own = np.array([atom.position for atom in scene.atoms]) @ np.linalg.inv(np.asarray(scene.cell))
    return {
        atom.key.name: (int(a), int(b), int(c))
        for atom, (a, b, c) in zip(scene.atoms, np.rint(own - places), strict=True)
    }


def _face_slack(scene: PhotoScene) -> np.ndarray:
    # Never so wide that an atom would be near both faces of a thin cell at once.
    return np.minimum(FACE_SLACK / np.asarray(lattice_plane_heights(scene.cell)), 0.25)


def _within(
    scene: PhotoScene, places: np.ndarray, boundary: Boundary
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Along each axis, the cells to try and whether each of ``places`` is within bounds in each."""

    slack = _face_slack(scene) + 1e-9
    cells, inside = [], []
    for axis, (low, high) in enumerate(boundary):
        tried = np.arange(math.floor(low) - 1, math.ceil(high) + 2)
        at = places[:, axis, None] + tried
        cells.append(tried)
        inside.append((at >= low - slack[axis]) & (at <= high + slack[axis]))
    return cells, inside


def count_within(scene: PhotoScene, boundary: Boundary) -> int:
    """How many atoms and markers lie within ``boundary``."""

    if not is_crystal(scene):
        return len(scene.atoms)
    leads, places, _positions = _home(scene)
    _cells, inside = _within(scene, places[leads], boundary)
    return int(np.prod([along.sum(axis=1) for along in inside], axis=0).sum())


def shown_atoms(
    scene: PhotoScene, edits: PhotoEdits, bonds: Neighbours
) -> tuple[tuple[PhotoAtom, ...], tuple[str, ...]]:
    """The atoms the boundary and the ``bonds`` across it bring in, and the endless groups.

    Atoms joined by bonds that go on through the whole crystal have no molecule to
    complete: their groups are the second value, and they stop at the boundary. A scene
    whose cell has no volume is shown as it is.
    """

    if not is_crystal(scene):
        return scene.atoms, ()
    leads, places, home = _home(scene)
    cells, inside = _within(scene, places[leads], edits.boundary)
    along_a, along_b, along_c = inside
    found = np.argwhere(
        along_a[:, :, None, None] & along_b[:, None, :, None] & along_c[:, None, None, :]
    )
    images: list[_Image] = [
        (int(row), (int(cells[0][a]), int(cells[1][b]), int(cells[2][c])))
        for row, a, b, c in found
        if leads[row] == row
    ]
    endless: tuple[str, ...] = ()
    if edits.across == "neighbours":
        images += [
            (other, _moved(cell, step)) for row, cell in images for other, step in bonds[row]
        ]
    elif edits.across == "molecules":
        molecules, endless_rows = _molecules(bonds)
        images += _completed(images, molecules)
        endless = tuple(
            dict.fromkeys(scene.atoms[row].group for row in endless_rows if leads[row] == row)
        )
    undistorted = {int(lead): row for row, lead in enumerate(leads) if lead != row}
    # A bond may have brought in an undistorted atom where the atom itself does not show.
    images = [image for image in dict.fromkeys(images) if leads[image[0]] == image[0]]
    images += [(undistorted[row], cell) for row, cell in images if row in undistorted]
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


def bonds_of(scene: PhotoScene, edits: PhotoEdits) -> Neighbours:
    """What each atom of the scene, in the home cell, bonds to throughout the crystal.

    Undistorted atoms bond among themselves only. Each bond is judged once, there, and
    holds for its copies in every cell: moving two atoms to another cell changes their
    distance in the last digits.
    """

    from ase.neighborlist import primitive_neighbor_list

    neighbours: Neighbours = [[] for _atom in scene.atoms]
    rows = np.array(
        [row for row, atom in enumerate(scene.atoms) if atom.symbol in atomic_numbers], int
    )
    if not len(rows):
        return neighbours
    crystal = is_crystal(scene)
    positions = np.array([atom.position for atom in scene.atoms])
    home = (_home(scene)[2] if crystal else positions)[rows]
    cell = np.asarray(scene.cell) if crystal else np.eye(3)
    reach = BOND_REACH * covalent_radii[[atomic_numbers[scene.atoms[row].symbol] for row in rows]]
    lengths = {
        groups: style.longest + _LENGTH_SLACK
        for groups, style in edits.bonds.items()
        if style.longest is not None
    }
    farthest = max([2.0 * float(reach.max()), *lengths.values()])
    first, second, steps = primitive_neighbor_list("ijS", (crystal,) * 3, cell, home, farthest)
    # The list has every bond from both of its ends.
    onwards = np.array([step > [0, 0, 0] for step in steps.tolist()], dtype=bool)
    once = (first < second) | ((first == second) & onwards)
    first, second, steps = first[once], second[once], steps[once]
    distances = np.linalg.norm(home[second] + steps @ cell - home[first], axis=1)
    limits = reach[first] + reach[second]
    if lengths:
        groups = [scene.atoms[row].group for row in rows]
        for index, (one, other) in enumerate(zip(first, second, strict=True)):
            limits[index] = lengths.get(pair_of(groups[one], groups[other]), limits[index])
    layers = np.array([scene.atoms[row].undistorted for row in rows])
    bonded = (distances < limits) & (layers[first] == layers[second])
    for one, other, step in zip(
        rows[first[bonded]].tolist(),
        rows[second[bonded]].tolist(),
        steps[bonded].tolist(),
        strict=True,
    ):
        a, b, c = step
        neighbours[one].append((other, (a, b, c)))
        neighbours[other].append((one, (-a, -b, -c)))
    return neighbours


def bonded_rows(
    scene: PhotoScene,
    atoms: Sequence[PhotoAtom],
    bonds: Neighbours,
    unmoved: Collection[str] = (),
) -> list[tuple[int, int]]:
    """The pairs of rows of ``atoms``, drawn from ``scene``, that ``bonds`` join, each once.

    ``unmoved`` names undistorted atoms left out because the atom hardly moved: bonds to
    one go to its partner.
    """

    rows = {atom.key.name: row for row, atom in enumerate(scene.atoms)}
    images = [(rows[atom.key.name], atom.key.cell) for atom in atoms]
    places = {image: place for place, image in enumerate(images)}
    stand_ins = {
        rows[atom.partner]: rows[atom.key.name]
        for atom in scene.atoms
        if atom.partner is not None and atom.key.name in unmoved
    }
    places.update(
        ((stand_ins[row], cell), place)
        for place, (row, cell) in enumerate(images)
        if row in stand_ins
    )
    pairs = set()
    for place, (row, cell) in enumerate(images):
        for neighbour, step in bonds[row]:
            other = places.get((neighbour, _moved(cell, step)))
            if other is not None:
                pairs.add((min(place, other), max(place, other)))
    return sorted(pairs)


def _molecules(neighbours: Neighbours) -> tuple[list[list[_Image]], list[int]]:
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
