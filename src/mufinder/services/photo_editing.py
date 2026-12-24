"""Editing a Photo mode figure: styles, what is hidden, and taking a change back.

Edits are made to the figure alone. The scene, and the structure it was copied from,
never change.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import replace
from typing import TypeVar

from mufinder.domain.photos import (
    ONE_CELL,
    AtomKey,
    AtomPair,
    AtomStyle,
    BondStyle,
    Pair,
    PhotoDrawing,
    PhotoEdits,
    PhotoScene,
    pair_of,
)
from mufinder.science.photo_scene import drawing
from mufinder.science.photo_contents import count_within

#: How far from the home cell a figure may reach along an axis, in cells.
FARTHEST_CELL = 10.0
#: The most atoms a boundary may take in, unless one cell has more.
MOST_ATOMS = 10_000

KeyT = TypeVar("KeyT")
StyleT = TypeVar("StyleT", AtomStyle, BondStyle)


class PhotoEditor:
    """The edits made to one scene, each a step that ``undo`` takes back."""

    def __init__(self, scene: PhotoScene) -> None:
        self.scene = scene
        self.edits = PhotoEdits(show_cell=scene.show_cell, show_bonds=scene.show_bonds)
        self._undone: list[PhotoEdits] = []
        self._done: list[PhotoEdits] = []
        self._drawn: tuple[PhotoEdits, PhotoDrawing] | None = None

    def drawing(self) -> PhotoDrawing:
        """What the figure draws now."""

        if self._drawn is None or self._drawn[0] is not self.edits:
            self._drawn = (self.edits, drawing(self.scene, self.edits))
        return self._drawn[1]

    def can_undo(self) -> bool:
        return bool(self._done)

    def can_redo(self) -> bool:
        return bool(self._undone)

    def undo(self) -> None:
        if self._done:
            self._undone.append(self.edits)
            self.edits = self._done.pop()

    def redo(self) -> None:
        if self._undone:
            self._done.append(self.edits)
            self.edits = self._undone.pop()

    def change(self, **parts: object) -> None:
        """Set parts of the edits in one step; a change to nothing is no step."""

        edits = replace(self.edits, **parts)
        if edits != self.edits:
            self._done.append(self.edits)
            self._undone.clear()
            self.edits = edits

    def amend(self, **parts: object) -> None:
        """Set parts of the edits within the last step, as while a slider is dragged."""

        self.edits = replace(self.edits, **parts)

    def set_low(self, axis: int, low: float) -> None:
        """Start the range shown along an axis at ``low``, moved whole if it would be none."""

        before, high = self.edits.boundary[axis]
        self._set_range(axis, low, high if low <= high else round(low + high - before, 6))

    def set_high(self, axis: int, high: float) -> None:
        """End the range shown along an axis at ``high``, moved whole if it would be none."""

        low, before = self.edits.boundary[axis]
        self._set_range(axis, low if low <= high else round(high - (before - low), 6), high)

    def _set_range(self, axis: int, low: float, high: float) -> None:
        limits = (max(low, -FARTHEST_CELL), min(high, FARTHEST_CELL))
        a, b, c = (limits if row == axis else kept for row, kept in enumerate(self.edits.boundary))
        atoms = count_within(self.scene, (a, b, c))
        most = max(MOST_ATOMS, count_within(self.scene, ONE_CELL))
        if atoms > most:
            raise ValueError(
                f"That range holds {atoms:,} atoms. The boundary can hold {most:,} at most."
            )
        self.change(boundary=(a, b, c))

    def style_group(self, group: str, **parts: object) -> None:
        """Set parts of the style of a group, for its atoms with none of their own."""

        self.change(groups=_restyled(self.edits.groups, (group,), AtomStyle, parts))

    def style_atoms(self, keys: Iterable[AtomKey], **parts: object) -> None:
        """Set parts of the style of single atoms, which goes before their group's."""

        self.change(atoms=_restyled(self.edits.atoms, keys, AtomStyle, parts))

    def style_bonds(self, groups: Pair, **parts: object) -> None:
        """Set parts of the style of the bonds between two groups."""

        self.change(bonds=_restyled(self.edits.bonds, (pair_of(*groups),), BondStyle, parts))

    def clear_group(self, group: str) -> None:
        """Draw a group as at first, with every atom in it."""

        names = {atom.key.name for atom in self.scene.atoms if atom.styled_as == group}
        members = {key for key in self.edits.atoms if key.name in names}
        self.change(
            groups=_without(self.edits.groups, (group,)),
            atoms=_without(self.edits.atoms, members),
        )

    def clear_atoms(self, keys: Collection[AtomKey]) -> None:
        """Draw single atoms as their group is drawn."""

        self.change(atoms=_without(self.edits.atoms, keys))

    def clear_bonds(self, groups: Pair) -> None:
        """Draw the bonds between two groups as at first."""

        self.change(bonds=_without(self.edits.bonds, (pair_of(*groups),)))

    def hide(self, atoms: Iterable[AtomKey] = (), bonds: Iterable[AtomPair] = ()) -> None:
        """Leave atoms, with their bonds, and single bonds out of the figure."""

        self.change(
            hidden_atoms=self.edits.hidden_atoms.union(atoms),
            hidden_bonds=self.edits.hidden_bonds.union(pair_of(*keys) for keys in bonds),
        )

    def show(self, atoms: Iterable[AtomKey] = (), bonds: Iterable[AtomPair] = ()) -> None:
        """Bring hidden atoms and bonds back."""

        self.change(
            hidden_atoms=self.edits.hidden_atoms.difference(atoms),
            hidden_bonds=self.edits.hidden_bonds.difference(pair_of(*keys) for keys in bonds),
        )


def _restyled(
    styles: Mapping[KeyT, StyleT],
    keys: Iterable[KeyT],
    new: Callable[[], StyleT],
    parts: dict[str, object],
) -> Mapping[KeyT, StyleT]:
    """``styles`` with ``parts`` set for ``keys``; a style that sets nothing is left out."""

    changed = {**styles, **{key: replace(styles.get(key) or new(), **parts) for key in keys}}
    return {key: style for key, style in changed.items() if style != new()}


def _without(styles: Mapping[KeyT, StyleT], keys: Collection[KeyT]) -> Mapping[KeyT, StyleT]:
    return {key: style for key, style in styles.items() if key not in keys}
