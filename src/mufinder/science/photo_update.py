"""Brings a photo's scene up to date with what it was copied from, and its edits along."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import linear_sum_assignment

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
    nearest_image_distance_matrix,
)
from mufinder.science.photo_scene import undistorted_atoms

#: How far an atom may have moved, in Å, and still be taken for the same one. It is less
#: than the shortest distance between neighbours, apart from hydrogen's.
FARTHEST_MOVE = 1.5


@dataclass(frozen=True, slots=True)
class NewAtoms:
    """What a structure's atoms are now: their looks, at their places, in its order.

    A look's name does not matter, and its colour and radius only where no atom of its
    symbol was in the scene before.
    """

    looks: tuple[PhotoAtom, ...]
    cell: tuple[Vector, Vector, Vector]


def matched_atoms(before: Sequence[PhotoAtom], now: NewAtoms) -> list[int | None]:
    """For each atom ``now``, the row of the one it was ``before``, or ``None`` for a new one."""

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
    for symbol in dict.fromkeys(new_symbols):
        theirs = [row for row, name in enumerate(new_symbols) if name == symbol]
        ours = [row for row, name in enumerate(symbols) if name == symbol]
        if not ours:
            continue
        apart = nearest_image_distance_matrix(new[theirs], old[ours], now.cell)
        # One too far apart costs so much that it is paired only when nothing else is left.
        cost = np.where(apart <= FARTHEST_MOVE, apart, 1e6)
        for i, j in zip(*linear_sum_assignment(cost), strict=True):
            if apart[i, j] <= FARTHEST_MOVE:
                rows[theirs[i]] = ours[j]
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
        # An atom that crossed a face stays the copy it was, and keeps the edits of each copy.
        place = (
            look.position
            if row is None
            else _nearest(like.position, cartesian_to_fractional(look.position, now.cell), now.cell)
        )
        atoms.append(replace(like, position=place, key=key))
    rest = [atom for atom in scene.atoms if atom.key.name not in renamed]
    if now.cell != scene.cell:
        # The others stay at the same place of the cell.
        moved = _fractional(rest, scene.cell) @ np.asarray(now.cell)
        rest = [
            replace(atom, position=(float(x), float(y), float(z)))
            for atom, (x, y, z) in zip(rest, moved, strict=True)
        ]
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
    edits: PhotoEdits, renamed: Mapping[str, str | None]
) -> tuple[PhotoEdits, tuple[str, ...]]:
    """``edits`` for atoms that have been ``renamed``, and what is lost with those gone.

    An atom that was hidden and is gone loses nothing.
    """

    def now(key: AtomKey) -> AtomKey | None:
        name = renamed.get(key.name, key.name)
        return None if name is None else AtomKey(name, key.cell)

    lost = [f"the style of {key}" for key in edits.atoms if now(key) is None]
    labels = {}
    for number, label in edits.notes.labels.items():
        key = None if label.atom is None else now(label.atom)
        if label.atom is not None and key is None:
            lost.append(f"the label of {label.atom}")
        else:
            labels[number] = replace(label, atom=key)
    bonds = ((now(first), now(second)) for first, second in edits.hidden_bonds)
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


def _fractional(atoms: Sequence[PhotoAtom], cell: tuple[Vector, Vector, Vector]) -> np.ndarray:
    """Where ``atoms`` are in fractions of ``cell``."""

    positions = np.array([atom.position for atom in atoms], dtype=float).reshape(-1, 3)
    return np.linalg.solve(np.asarray(cell, dtype=float).T, positions.T).T


def _nearest(position: Vector, place: Vector, cell: tuple[Vector, Vector, Vector]) -> Vector:
    """The image of the fractional ``place`` nearest to ``position``."""

    step = nearest_image_cartesian_delta(place, cartesian_to_fractional(position, cell), cell)
    x, y, z = (float(a + b) for a, b in zip(position, step, strict=True))
    return (x, y, z)
