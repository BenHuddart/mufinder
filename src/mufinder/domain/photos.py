"""What a Photo mode figure shows: its atoms and cell, how they are drawn and looked at.

A scene is a copy, so a figure does not change with the structure it came from.
``PhotoEdits`` is everything changed about it since, and ``PhotoDrawing`` the two together.
Positions are Cartesian and in Å, colours are RGB from 0 to 1, and the page the
figure is drawn on is measured in mm.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

Vector = tuple[float, float, float]
PhotoShape = Literal["sphere", "diamond"]
#: Two atoms' keys, or two groups, in sorted order.
Pair = tuple[str, str]
#: The width of the cell's edges on the page.
CELL_LINE_PT = 0.5


def pair_of(first: str, second: str) -> Pair:
    """The pair of two atom keys or two groups, the same whichever comes first."""

    return (first, second) if first <= second else (second, first)


@dataclass(frozen=True, slots=True)
class PhotoAtom:
    """One drawn atom or marker. ``symbol`` is empty for a marker, which forms no bonds.

    ``key`` names the atom, once in a scene (``#2 Co``), and ``group`` the atoms styled
    together: a species, or the muons or markers that look alike. One ``on_top`` is drawn
    over the rest of the structure, never hidden behind it.
    """

    symbol: str
    position: Vector
    color: Vector
    radius: float
    opacity: float = 1.0
    shape: PhotoShape = "sphere"
    on_top: bool = False
    key: str = field(kw_only=True)
    group: str = field(kw_only=True)


@dataclass(frozen=True, slots=True)
class PhotoScene:
    """The atoms and markers of a figure, its cell, and whether bonds and the cell show."""

    atoms: tuple[PhotoAtom, ...]
    cell: tuple[Vector, Vector, Vector]
    show_cell: bool = True
    show_bonds: bool = False


@dataclass(frozen=True, slots=True)
class AtomStyle:
    """How atoms are drawn; ``None`` leaves a part as it is without the style."""

    radius: float | None = None
    color: Vector | None = None
    opacity: float | None = None


@dataclass(frozen=True, slots=True)
class BondStyle:
    """How the bonds between two groups are drawn, and how long they may be.

    ``None`` leaves the radius to follow the atoms', the colour split between the two
    atoms', and the length to their covalent radii.
    """

    radius: float | None = None
    color: Vector | None = None
    longest: float | None = None


@dataclass(frozen=True, slots=True)
class PhotoEdits:
    """What a figure changes about its scene.

    An atom's own style in ``atoms`` goes before its group's in ``groups``.
    """

    groups: Mapping[str, AtomStyle] = field(default_factory=dict)
    atoms: Mapping[str, AtomStyle] = field(default_factory=dict)
    bonds: Mapping[Pair, BondStyle] = field(default_factory=dict)
    hidden_atoms: frozenset[str] = frozenset()
    hidden_bonds: frozenset[Pair] = frozenset()
    show_cell: bool = True
    show_bonds: bool = False
    cell_line_pt: float = CELL_LINE_PT
    cell_color: Vector | None = None
    glossy: bool = False


@dataclass(frozen=True, slots=True)
class PhotoBond:
    """A bond between rows ``first`` and ``second`` of a drawing's atoms."""

    first: int
    second: int
    radius: float
    first_color: Vector
    second_color: Vector
    opacity: float


@dataclass(frozen=True, slots=True)
class PhotoDrawing:
    """A scene with its edits made: just what the figure draws.

    ``cell_color`` is ``None`` for the colour a cell has on paper.
    """

    atoms: tuple[PhotoAtom, ...]
    bonds: tuple[PhotoBond, ...]
    cell: tuple[Vector, Vector, Vector]
    show_cell: bool = True
    cell_line_pt: float = CELL_LINE_PT
    cell_color: Vector | None = None
    glossy: bool = False


@dataclass(frozen=True, slots=True)
class PhotoCamera:
    """An orthographic view: from ``direction``, with ``up`` upwards on the page.

    ``focus`` is the point drawn at the centre of the page, and ``mm_per_ang`` the
    length on the page of 1 Å across the view. ``direction`` and ``up`` are
    perpendicular unit vectors.
    """

    direction: Vector
    up: Vector
    focus: Vector
    mm_per_ang: float
