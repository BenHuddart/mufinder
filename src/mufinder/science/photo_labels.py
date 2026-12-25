"""The legend and labels of a Photo mode figure, from what the figure draws."""

from __future__ import annotations

import re

from mufinder.domain.figure_text import as_markup
from mufinder.domain.photos import (
    DrawnLabel,
    DrawnNotes,
    LegendEntry,
    PhotoDrawing,
    PhotoEdits,
    PhotoScene,
)
from mufinder.science.photo_scene import as_styled

_MUON = re.compile(r"^Muon(?: (\d+))?$")


def default_name(kind: str) -> str:
    """The markup a kind of atom is named by until the user names it.

    A muon is ``μ``: the figure does not know its charge state.
    """

    muon = _MUON.match(kind)
    if muon is None:
        return as_markup(kind)
    return "μ" if muon[1] is None else f"μ({muon[1]})"


def name_of(kind: str, edits: PhotoEdits) -> str:
    """The markup a kind of atom is named by in the figure."""

    return edits.notes.names.get(kind) or default_name(kind)


def kinds_in_order(scene: PhotoScene, edits: PhotoEdits) -> list[str]:
    """Every kind of atom of the scene, in the legend's order."""

    kinds = list(dict.fromkeys(atom.styled_as for atom in scene.atoms))
    first = [kind for kind in edits.notes.legend.order if kind in kinds]
    return [*first, *(kind for kind in kinds if kind not in first)]


def legend_kinds(scene: PhotoScene, edits: PhotoEdits, drawing: PhotoDrawing) -> list[str]:
    """The kinds of atom the figure draws, in the legend's order, left out of it or not."""

    drawn = {atom.styled_as for atom in drawing.atoms}
    return [kind for kind in kinds_in_order(scene, edits) if kind in drawn]


def drawn_notes(scene: PhotoScene, edits: PhotoEdits, drawing: PhotoDrawing) -> DrawnNotes:
    """The text of the figure. A label whose atom is not drawn is not either."""

    notes = edits.notes
    first = {}
    for atom in scene.atoms:
        first.setdefault(atom.styled_as, atom)
    entries = []
    if notes.legend.shown:
        for kind in legend_kinds(scene, edits, drawing):
            if kind not in notes.legend.left_out:
                atom = as_styled(first[kind], edits)
                name = name_of(kind, edits)
                entries.append(
                    LegendEntry(kind, name, atom.color, atom.radius, atom.opacity, atom.shape)
                )
    atoms = {atom.key: atom for atom in drawing.atoms} if notes.labels else {}
    labels = {}
    for number, label in notes.labels.items():
        atom = None if label.atom is None else atoms.get(label.atom)
        if label.atom is not None and atom is None:
            continue
        text = label.text
        if text is None:
            text = "" if atom is None else name_of(atom.styled_as, edits)
        labels[number] = DrawnLabel(
            text=text,
            place=label.place,
            atom=atom,
            size_pt=label.size_pt or notes.size_pt,
            bold=label.bold,
            color=atom.color if atom is not None and label.like_atom else label.color,
            arrow=label.arrow and atom is not None,
        )
    return DrawnNotes(
        font=notes.font,
        size_pt=notes.size_pt,
        legend=tuple(entries),
        legend_across=notes.legend.across,
        legend_place=notes.legend.place,
        lighting=edits.lighting,
        labels=labels,
    )
