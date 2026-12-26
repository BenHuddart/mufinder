"""Brings a photo's scene up to date with what it was copied from, and its edits along."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from mufinder.domain.photos import (
    AtomKey,
    PhotoAtom,
    PhotoEdits,
    PhotoScene,
    UndistortedAtoms,
    Vector,
    pair_of,
)
from mufinder.science.lattice import (
    cartesian_to_fractional,
    nearest_image_cartesian_delta,
    nearest_image_deltas,
)
from mufinder.science.photo_contents import bonds_of, home_cells, shown_atoms
from mufinder.science.photo_scene import undistorted_atoms
from mufinder.science.photo_surfaces import in_cell

#: How far an atom may have moved, in Å, and still be taken for the same one. It is less
#: than the shortest distance between neighbours, apart from hydrogen's.
FARTHEST_MOVE = 1.5
#: The same with room for the last digits, since the search leaves out one just that far.
_REACH = FARTHEST_MOVE + 1e-6


@dataclass(frozen=True, slots=True)
class NewAtoms:
    """What a structure's atoms are now: their looks, at their places, in its order.

    A look's name does not matter, and its colour and radius only where no atom of its
    symbol was in the scene before. With ``spins``, the atoms take the looks' spins, else
    those from before keep theirs.
    """

    looks: tuple[PhotoAtom, ...]
    cell: tuple[Vector, Vector, Vector]
    spins: bool = False


def matched_atoms(before: Sequence[PhotoAtom], now: NewAtoms) -> list[int | None]:
    """For each atom ``now``, the row of the one it was ``before``, or ``None`` for a new one."""

    from ase.neighborlist import primitive_neighbor_list
    from scipy.optimize import linear_sum_assignment
    from scipy.sparse import coo_array
    from scipy.sparse.csgraph import connected_components

    old = _fractional(before, now.cell)
    new = _fractional(now.looks, now.cell)
    symbols = [atom.symbol for atom in before]
    new_symbols = [atom.symbol for atom in now.looks]
    if symbols == new_symbols:
        moves = nearest_image_deltas(old, new, now.cell) @ np.asarray(now.cell)
        if np.all(np.linalg.norm(moves, axis=1) <= 0.5 * FARTHEST_MOVE):
            # The usual change, and the same answer as below in a fraction of the time.
            return list(range(len(before)))
    rows: list[int | None] = [None] * len(new)
    # Only those near each other are compared: every pair would take seconds in a large cell.
    count = len(new)
    near, far, apart = primitive_neighbor_list(
        "ijd", (True,) * 3, np.asarray(now.cell), np.vstack([new, old]) @ now.cell, _REACH
    )
    names = np.array([*new_symbols, *symbols])
    pairs = (near < count) & (far >= count) & (names[near] == names[far])
    near, far, apart = near[pairs], far[pairs], apart[pairs]
    size = len(names)
    _count, groups = connected_components(
        coo_array((np.ones(len(near)), (near, far)), shape=(size, size)), directed=False
    )
    order = np.argsort(groups[near], kind="stable")
    for group in np.split(order, np.flatnonzero(np.diff(groups[near][order])) + 1):
        theirs, i = np.unique(near[group], return_inverse=True)
        ours, j = np.unique(far[group], return_inverse=True)
        # One too far apart costs so much that it is paired only when nothing else is left.
        cost = np.full((len(theirs), len(ours)), 1e6)
        np.minimum.at(cost, (i, j), apart[group])
        for one, other in zip(*linear_sum_assignment(cost), strict=True):
            if cost[one, other] <= _REACH:
                rows[theirs[one]] = int(ours[other]) - count
    return rows


def with_structure(
    scene: PhotoScene, names: Sequence[str], now: NewAtoms
) -> tuple[PhotoScene, tuple[str, ...], dict[str, str | None]]:
    """``scene`` with the atoms of ``names`` replaced by what they are ``now``.

    Returns it with the names of the atoms now, in the structure's order, and what each old
    name has become: ``None`` for an atom that is gone.
    """

    by_name = {atom.key.name: atom for atom in scene.atoms}
    before = [by_name[name] for name in names]
    looks = {atom.symbol: atom for atom in reversed(before)}
    atoms = []
    renamed: dict[str, str | None] = dict.fromkeys(names)
    for number, (look, row) in enumerate(
        zip(now.looks, matched_atoms(before, now), strict=True), start=1
    ):
        like = before[row] if row is not None else looks.get(look.symbol, look)
        key = AtomKey(f"#{number} {like.group}")
        if row is not None:
            renamed[names[row]] = key.name
        # One that crossed a face goes on from where it was, for ``carried_edits`` to follow.
        place = (
            look.position
            if row is None
            else _nearest(like.position, cartesian_to_fractional(look.position, now.cell), now.cell)
        )
        spin = look.spin if now.spins or row is None else like.spin
        atoms.append(replace(like, position=place, key=key, spin=spin))
    rest = [atom for atom in scene.atoms if atom.key.name not in renamed]
    if now.cell != scene.cell:
        # The others stay at the same place of the cell.
        moved = _fractional(rest, scene.cell) @ np.asarray(now.cell)
        rest = [
            replace(atom, position=(float(x), float(y), float(z)))
            for atom, (x, y, z) in zip(rest, moved, strict=True)
        ]
        scene = replace(
            scene, surfaces=tuple(in_cell(s, scene.cell, now.cell) for s in scene.surfaces)
        )
    return (
        replace(scene, atoms=(*atoms, *rest), cell=now.cell),
        tuple(atom.key.name for atom in atoms),
        renamed,
    )


def with_undistorted(
    scene: PhotoScene,
    relaxed: Sequence[str],
    undistorted: UndistortedAtoms,
    looks: Sequence[PhotoAtom],
    renamed: Mapping[str, str | None],
) -> tuple[PhotoScene, tuple[str, ...], dict[str, str | None]]:
    """``scene`` with its undistorted atoms made afresh beside those named ``relaxed``.

    ``looks`` are for those with no counterpart, and ``renamed`` is what ``with_structure``
    says of the relaxed atoms. Returns the same as that does.
    """

    by_name = {atom.key.name: atom for atom in scene.atoms}
    layer = undistorted_atoms(undistorted, [by_name[name] for name in relaxed], looks, scene.cell)
    names = {atom.key.name for atom in layer}
    became = {}
    for atom in scene.atoms:
        if atom.undistorted:
            partner = atom.partner and renamed.get(atom.partner, atom.partner)
            name = f"{partner}, undistorted" if atom.partner else atom.key.name
            became[atom.key.name] = name if name in names else None
    rest = [atom for atom in scene.atoms if not atom.undistorted]
    return (
        replace(scene, atoms=(*rest, *layer)),
        tuple(atom.key.name for atom in layer),
        became,
    )


def with_places(scene: PhotoScene, places: Mapping[str, Vector]) -> PhotoScene:
    """``scene`` with the atoms named in ``places`` at those fractional positions.

    Each goes to the periodic image nearest to where it was.
    """

    return replace(
        scene,
        atoms=tuple(
            replace(atom, position=_nearest(atom.position, places[atom.key.name], scene.cell))
            if atom.key.name in places
            else atom
            for atom in scene.atoms
        ),
    )


def carried_edits(
    edits: PhotoEdits, renamed: Mapping[str, str | None], before: PhotoScene, after: PhotoScene
) -> tuple[PhotoEdits, tuple[str, ...]]:
    """``edits`` of ``before`` for ``after``, and what is lost with atoms that are gone.

    ``renamed`` is what the atoms' names have become. An atom that was hidden and is gone
    loses nothing. Where an atom crossed a face of the cell, the edits of each copy go with
    it to its new cell. If that is outside the figure, they go to the copy that came in.
    """

    were, are = home_cells(before), home_cells(after)
    steps = {
        old: step
        for old, cell in were.items()
        if (name := renamed.get(old, old)) in are
        and (step := tuple(b - a for a, b in zip(cell, are[name], strict=True))) != (0, 0, 0)
    }
    shown_before, shown = (
        {atom.key for atom in shown_atoms(scene, edits, bonds_of(scene, edits))[0]}
        if steps
        else set()
        for scene in (before, after)
    )

    def followed(key: AtomKey) -> AtomKey | None:
        name = renamed.get(key.name, key.name)
        if name is None:
            return None
        a, b, c = (
            n + step for n, step in zip(key.cell, steps.get(key.name, (0,) * 3), strict=True)
        )
        return AtomKey(name, (a, b, c))

    relayed = _relayed(shown_before, shown, steps, renamed)

    def now(key: AtomKey) -> AtomKey | None:
        return relayed.get(key) or followed(key)

    lost = [f"the style of {key}" for key in edits.atoms if now(key) is None]
    labels = {}
    for number, label in edits.notes.labels.items():
        key = None if label.atom is None else now(label.atom)
        if label.atom is not None and key is None:
            lost.append(f"the label of {label.atom}")
        else:
            labels[number] = replace(label, atom=key)
    # A bond goes over whole, or stays between the atoms it was hidden between.
    bonds = (
        (now(first), now(second))
        if first in relayed and second in relayed
        else (followed(first), followed(second))
        for first, second in edits.hidden_bonds
    )
    return (
        replace(
            edits,
            atoms={new: style for key, style in edits.atoms.items() if (new := now(key))},
            hidden_atoms=frozenset(new for key in edits.hidden_atoms if (new := now(key))),
            hidden_bonds=frozenset(
                pair_of(first, second) for first, second in bonds if first and second
            ),
            notes=replace(edits.notes, labels=labels),
        ),
        tuple(lost),
    )


def _relayed(
    shown_before: Collection[AtomKey],
    shown: Collection[AtomKey],
    steps: Mapping[str, tuple[int, ...]],
    renamed: Mapping[str, str | None],
) -> dict[AtomKey, AtomKey]:
    """For each copy that left the figure across a face, the one that came in for it.

    ``steps`` are how many cells each atom that crossed one went, by its name before.
    """

    def went(key: AtomKey, step: tuple[int, ...], way: int, name: str) -> AtomKey:
        a, b, c = (n + way * part for n, part in zip(key.cell, step, strict=True))
        return AtomKey(name, (a, b, c))

    before, after = defaultdict(list), defaultdict(list)
    for key in shown_before:
        before[key.name].append(key)
    for key in shown:
        after[key.name].append(key)
    relayed: dict[AtomKey, AtomKey] = {}
    for old, step in steps.items():
        new = renamed.get(old, old)
        assert new is not None
        left = [key for key in before[old] if went(key, step, 1, new) not in shown]
        came = [key for key in after[new] if went(key, step, -1, old) not in shown_before]
        # Both are the same layers of cells, at opposite ends of the range shown.
        relayed.update(zip(sorted(left), sorted(came), strict=False))
    return relayed


def _fractional(atoms: Sequence[PhotoAtom], cell: tuple[Vector, Vector, Vector]) -> np.ndarray:
    """Where ``atoms`` are in fractions of ``cell``."""

    positions = np.array([atom.position for atom in atoms], dtype=float).reshape(-1, 3)
    return np.linalg.solve(np.asarray(cell, dtype=float).T, positions.T).T


def _nearest(position: Vector, place: Vector, cell: tuple[Vector, Vector, Vector]) -> Vector:
    """The image of the fractional ``place`` nearest to ``position``."""

    step = nearest_image_cartesian_delta(place, cartesian_to_fractional(position, cell), cell)
    x, y, z = (float(a + b) for a, b in zip(position, step, strict=True))
    return (x, y, z)
