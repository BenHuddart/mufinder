"""Editing a Photo mode figure: styles, what is hidden, and taking a change back.

Edits are made to the figure alone, never to the structure it was copied from.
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
    DrawnNotes,
    Pair,
    PhotoDrawing,
    PhotoEdits,
    PhotoLabel,
    PhotoLighting,
    PhotoNotes,
    PhotoScene,
    PolyhedraStyle,
    SurfaceStyle,
    pair_of,
)
from mufinder.science.photo_scene import default_polyhedra, drawing
from mufinder.science.photo_contents import count_within
from mufinder.science.photo_labels import default_name, drawn_notes, kinds_in_order, name_of
from mufinder.science.photo_surfaces import triangles_over

#: How far from the home cell a figure may reach along an axis, in cells.
FARTHEST_CELL = 10.0
#: The most atoms a boundary may take in, unless one cell has more.
MOST_ATOMS = 10_000
#: The most triangles of isosurfaces it may repeat them to, unless one cell has more.
MOST_TRIANGLES = 2_000_000

KeyT = TypeVar("KeyT")
StyleT = TypeVar("StyleT", AtomStyle, BondStyle, SurfaceStyle)


class PhotoEditor:
    """The edits made to one scene, each a step that ``undo`` takes back."""

    def __init__(self, scene: PhotoScene, edits: PhotoEdits | None = None) -> None:
        self.scene = scene
        self.edits = edits or PhotoEdits(
            show_cell=scene.show_cell, show_bonds=scene.show_bonds, show_spins=scene.show_spins
        )
        self._undone: list[tuple[PhotoScene, PhotoEdits]] = []
        self._done: list[tuple[PhotoScene, PhotoEdits]] = []
        self._drawn: tuple[PhotoScene, PhotoEdits, PhotoDrawing] | None = None
        #: The polyhedra a scene starts with, by their centre and corner groups.
        self._starts: tuple[PhotoScene, dict[tuple[str, str], PolyhedraStyle]] | None = None
        # What the last ``follow`` was called, and the edits it left.
        self._followed: tuple[str, PhotoEdits] | None = None

    def drawing(self) -> PhotoDrawing:
        """What the figure draws now."""

        # Text is drawn by itself, and changing it or the light does not look for the bonds again.
        lighting = self.edits.lighting
        edits = replace(self.edits, notes=PhotoNotes(), lighting=PhotoLighting())
        if self._drawn is None or self._drawn[0] is not self.scene or self._drawn[1] != edits:
            self._drawn = (self.scene, edits, drawing(self.scene, edits))
        if self._drawn[2].lighting != lighting:
            self._drawn = (self.scene, edits, replace(self._drawn[2], lighting=lighting))
        return self._drawn[2]

    def drawn_notes(self) -> DrawnNotes:
        """The text the figure draws now."""

        return drawn_notes(self.scene, self.edits, self.drawing())

    def can_undo(self) -> bool:
        return bool(self._done)

    def can_redo(self) -> bool:
        return bool(self._undone)

    def undo(self) -> None:
        if self._done:
            self._undone.append((self.scene, self.edits))
            self.scene, self.edits = self._done.pop()

    def redo(self) -> None:
        if self._undone:
            self._done.append((self.scene, self.edits))
            self.scene, self.edits = self._undone.pop()

    def change(self, **parts: object) -> None:
        """Set parts of the edits in one step; a change to nothing is no step."""

        edits = replace(self.edits, **parts)
        if edits != self.edits:
            self.replace_scene(self.scene, edits)

    def replace_scene(self, scene: PhotoScene, edits: PhotoEdits) -> None:
        """Show another ``scene``, with the edits made for it, in one step."""

        self._done.append((self.scene, self.edits))
        self._undone.clear()
        self.scene, self.edits = scene, edits

    def follow(self, what: str, **parts: object) -> None:
        """As ``change``, but one step with the last ``follow`` of the same ``what``.

        It is for a slider being dragged or an arrow key held down. A step ends with
        ``stop_following``, or with any other change.
        """

        if self._followed is not None and (
            self._followed[0] == what and self._followed[1] is self.edits
        ):
            self.edits = replace(self.edits, **parts)
        else:
            before = self.edits
            self.change(**parts)
            if self.edits is before:
                # No step was made for the next change to join.
                return
        self._followed = (what, self.edits)

    def stop_following(self) -> None:
        """Let the next ``follow`` begin a step of its own."""

        self._followed = None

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
        triangles = triangles_over(self.scene, (a, b, c))
        if triangles > max(MOST_TRIANGLES, triangles_over(self.scene, ONE_CELL)):
            raise ValueError("That range repeats the isosurfaces over too many cells to draw.")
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

    def style_spins(self, **parts: object) -> None:
        """Set parts of the style of the spin arrows."""

        self.change(spins=replace(self.edits.spins, **parts))

    def style_surface(self, number: int, **parts: object) -> None:
        """Set parts of the style of one of the scene's isosurfaces."""

        self.change(surfaces=_restyled(self.edits.surfaces, (number,), SurfaceStyle, parts))

    def clear_surface(self, number: int) -> None:
        """Draw an isosurface as at first."""

        self.change(surfaces=_without(self.edits.surfaces, (number,)))

    def polyhedra(self, centre: str) -> PolyhedraStyle:
        """The polyhedra about the group ``centre``, not shown until some have been."""

        return self.edits.polyhedra.get(centre) or replace(
            self.default_polyhedra(centre), shown=False
        )

    def default_polyhedra(self, centre: str, neighbour: str = "") -> PolyhedraStyle:
        """The polyhedra about ``centre`` as they start, with corners at ``neighbour``."""

        if self._starts is None or self._starts[0] is not self.scene:
            self._starts = (self.scene, {})
        starts, wanted = self._starts[1], (centre, neighbour)
        if wanted not in starts:
            starts[wanted] = default_polyhedra(self.scene, centre, neighbour)
        return starts[wanted]

    def style_polyhedra(self, centre: str, **parts: object) -> None:
        """Set parts of the polyhedra about ``centre``; a new corner has a distance of its own."""

        if "neighbour" in parts:
            start = self.default_polyhedra(centre, str(parts["neighbour"]))
            parts = {"longest": start.longest, **parts}
        style = replace(self.polyhedra(centre), **parts)
        self.change(polyhedra={**self.edits.polyhedra, centre: style})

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

    # -- The figure's text -----------------------------------------------------------

    def change_notes(self, **parts: object) -> None:
        """Set parts of the figure's text."""

        self.change(notes=replace(self.edits.notes, **parts))

    def change_legend(self, **parts: object) -> None:
        self.change_notes(legend=replace(self.edits.notes.legend, **parts))

    def name_kind(self, kind: str, name: str) -> None:
        """Name a kind of atom in the legend and its labels; an empty name is the default."""

        names = {key: text for key, text in self.edits.notes.names.items() if key != kind}
        if name.strip() and name != default_name(kind):
            names[kind] = name
        self.change_notes(names=names)

    def move_in_legend(self, kind: str, by: int) -> None:
        """Move a kind of atom up or down the legend, past others that are drawn."""

        kinds = kinds_in_order(self.scene, self.edits)
        drawn = {atom.styled_as for atom in self.drawing().atoms}
        others = [place for place, other in enumerate(kinds) if other in drawn or other == kind]
        at = others.index(kinds.index(kind))
        if 0 <= at + by < len(others):
            kinds.insert(others[at + by], kinds.pop(others[at]))
            self.change_legend(order=tuple(kinds))

    def add_labels(self, labels: Iterable[PhotoLabel]) -> list[int]:
        """Put new labels on the figure in one step, and return their numbers."""

        kept = self.edits.notes.labels
        numbered = dict(enumerate(labels, start=max(kept, default=0) + 1))
        self.change_notes(labels={**kept, **numbered})
        return list(numbered)

    def change_labels(self, numbers: Iterable[int], **parts: object) -> None:
        """Set parts of the labels given."""

        labels = self.edits.notes.labels
        changed = {number: replace(labels[number], **parts) for number in numbers}
        self.change_notes(labels={**labels, **changed})

    def follow_legend(self, numbers: Iterable[int], follow: bool) -> None:
        """Let atoms' labels say what the legend does, or keep what each says now as its own."""

        labels = self.edits.notes.labels
        drawn = {atom.key.name: atom.styled_as for atom in self.scene.atoms}
        changed = {}
        for number in numbers:
            label = labels[number]
            if follow:
                changed[number] = replace(label, text=None)
            elif label.text is None and label.atom is not None:
                name = name_of(drawn[label.atom.name], self.edits)
                changed[number] = replace(label, text=name)
        self.change_notes(labels={**labels, **changed})

    def remove_labels(self, numbers: Collection[int]) -> None:
        self.change_notes(labels=_without(self.edits.notes.labels, numbers))

    def place_notes(
        self,
        labels: Mapping[int, tuple[float, float]],
        legend: tuple[float, float] | None = None,
        *,
        held: bool = False,
    ) -> None:
        """Move labels, and the legend if it has a place. Moves ``held`` on are one step."""

        notes = self.edits.notes
        moved = {n: replace(notes.labels[n], place=place) for n, place in labels.items()}
        notes = replace(
            notes,
            labels={**notes.labels, **moved},
            legend=notes.legend if legend is None else replace(notes.legend, place=legend),
        )
        if not held:
            self.stop_following()
        self.follow("moving text", notes=notes)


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
