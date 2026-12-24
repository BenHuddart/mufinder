"""What a Photo mode figure shows: its atoms and cell, and how they are looked at.

A scene is a copy, so a figure does not change with the structure it came from.
Positions are Cartesian and in Å, colours are RGB from 0 to 1, and the page the
figure is drawn on is measured in mm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Vector = tuple[float, float, float]
PhotoShape = Literal["sphere", "diamond"]


@dataclass(frozen=True, slots=True)
class PhotoAtom:
    """One drawn atom or marker. ``symbol`` is empty for a marker, which forms no bonds.

    One ``on_top`` is drawn over the rest of the structure, never hidden behind it.
    """

    symbol: str
    position: Vector
    color: Vector
    radius: float
    opacity: float = 1.0
    shape: PhotoShape = "sphere"
    on_top: bool = False


@dataclass(frozen=True, slots=True)
class PhotoScene:
    """The atoms and markers of a figure, its cell, and whether bonds and the cell show."""

    atoms: tuple[PhotoAtom, ...]
    cell: tuple[Vector, Vector, Vector]
    show_cell: bool = True
    show_bonds: bool = False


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
