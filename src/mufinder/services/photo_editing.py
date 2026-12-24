"""Editing a Photo mode figure: styles, what is hidden, and taking a change back.

Edits are made to the figure alone. The scene, and the structure it was copied from,
never change.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import replace
from typing import TypeVar

from mufinder.domain.photos import (
    AtomStyle,
    BondStyle,
    Pair,
    PhotoDrawing,
    PhotoEdits,
    PhotoScene,
    pair_of,
)
from mufinder.science.photo_scene import drawing

KeyT = TypeVar("KeyT")
StyleT = TypeVar("StyleT", AtomStyle, BondStyle)


class PhotoEditor:
    """The edits made to one scene, each a step that ``undo`` takes back."""

    def __init__(self, scene: PhotoScene) -> None:
        self.scene = scene
        self.edits = PhotoEdits(show_cell=scene.show_cell, show_bonds=scene.show_bonds)
        self._undone: list[PhotoEdits] = []
        self._done: list[PhotoEdits] = []

    def drawing(self) -> PhotoDrawing:
        """What the figure draws now."""

        return drawing(self.scene, self.edits)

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

    def style_group(self, group: str, **parts: object) -> None:
        """Set parts of the style of a group, for its atoms with none of their own."""

        self.change(groups=_restyled(self.edits.groups, (group,), AtomStyle, parts))

    def style_atoms(self, keys: Iterable[str], **parts: object) -> None:
        """Set parts of the style of single atoms, which goes before their group's."""

        self.change(atoms=_restyled(self.edits.atoms, keys, AtomStyle, parts))

    def style_bonds(self, groups: Pair, **parts: object) -> None:
        """Set parts of the style of the bonds between two groups."""

        self.change(bonds=_restyled(self.edits.bonds, (pair_of(*groups),), BondStyle, parts))

    def clear_group(self, group: str) -> None:
        """Draw a group as at first, with every atom in it."""

        members = {atom.key for atom in self.scene.atoms if atom.group == group}
        self.change(
            groups=_without(self.edits.groups, (group,)),
            atoms=_without(self.edits.atoms, members),
        )

    def clear_atoms(self, keys: Collection[str]) -> None:
        """Draw single atoms as their group is drawn."""

        self.change(atoms=_without(self.edits.atoms, keys))

    def clear_bonds(self, groups: Pair) -> None:
        """Draw the bonds between two groups as at first."""

        self.change(bonds=_without(self.edits.bonds, (pair_of(*groups),)))

    def hide(self, atoms: Iterable[str] = (), bonds: Iterable[Pair] = ()) -> None:
        """Leave atoms, with their bonds, and single bonds out of the figure."""

        self.change(
            hidden_atoms=self.edits.hidden_atoms.union(atoms),
            hidden_bonds=self.edits.hidden_bonds.union(pair_of(*keys) for keys in bonds),
        )

    def show(self, atoms: Iterable[str] = (), bonds: Iterable[Pair] = ()) -> None:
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
