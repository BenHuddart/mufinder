"""What a Photo mode figure shows: its atoms and cell, how they are drawn and looked at.

A scene is a copy, so a figure does not change with the structure it came from.
``PhotoEdits`` is everything changed about it since, and ``PhotoDrawing`` the two together.
Positions are Cartesian and in Å, colours are RGB from 0 to 1, and the page the
figure is drawn on is measured in mm.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal, NamedTuple, TypeVar
from uuid import UUID, uuid4

Vector = tuple[float, float, float]
PhotoShape = Literal["sphere", "diamond"]
#: What happens to bonds that cross the boundary: they stop there, bring in the atom at
#: their other end, or bring in the rest of the molecule.
AcrossBoundary = Literal["stop", "neighbours", "molecules"]
LightingStyle = Literal["matt", "glossy", "soft", "studio", "dramatic"]
#: The range shown along a, b and c, in cells.
Boundary = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
ONE_CELL: Boundary = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))


class AtomKey(NamedTuple):
    """One atom of a figure: which atom of the structure, and in which cell of the crystal."""

    name: str
    cell: tuple[int, int, int] = (0, 0, 0)

    def __str__(self) -> str:
        """``#2 Co`` in the home cell, and ``#2 Co (1, 0, 0)`` in another."""

        return f"{self.name} {self.cell}" if any(self.cell) else self.name


#: Two groups in sorted order.
Pair = tuple[str, str]
#: Two atoms' keys in sorted order.
AtomPair = tuple[AtomKey, AtomKey]
_EndT = TypeVar("_EndT", str, AtomKey)
#: A point, the unit of text and line widths.
MM_PER_PT = 25.4 / 72.0
#: The width of the cell's edges on the page.
CELL_LINE_PT = 0.5
#: The size a figure's text starts at.
TEXT_PT = 8.0
#: How opaque undistorted atoms are, as in the displacement view.
UNDISTORTED_OPACITY = 0.26
#: The least an atom must have moved, in Å, for its undistorted position to show. One that
#: moved less lies within the atom's own surface.
LEAST_MOVE = 0.05
#: The radius of a spin arrow's shaft, in Å.
SPIN_RADIUS = 0.1
#: How solid the faces of coordination polyhedra are at first.
POLYHEDRA_OPACITY = 0.4


def pair_of(first: _EndT, second: _EndT) -> tuple[_EndT, _EndT]:
    """The pair of two atom keys or two groups, the same whichever comes first."""

    return (first, second) if first <= second else (second, first)


@dataclass(frozen=True, slots=True)
class PhotoAtom:
    """One drawn atom or marker. ``symbol`` is empty for a marker, which forms no bonds.

    ``key`` names the atom, once in a scene or drawing, and ``group`` the atoms styled
    together: a species, or the muons or markers that look alike. One ``on_top`` is drawn
    over the rest of the structure, never hidden behind it.

    An ``undistorted`` atom shows where one was before the structure relaxed. ``partner``
    is the name of that atom, which it lies beside, and ``moved`` how far it moved in Å.
    Both are ``None`` for one with no counterpart.

    ``spin`` is the atom's moment in μB, ``None`` for one that has none.
    """

    symbol: str
    position: Vector
    color: Vector
    radius: float
    opacity: float = 1.0
    shape: PhotoShape = "sphere"
    on_top: bool = False
    key: AtomKey = field(kw_only=True)
    group: str = field(kw_only=True)
    undistorted: bool = field(default=False, kw_only=True)
    partner: str | None = field(default=None, kw_only=True)
    moved: float | None = field(default=None, kw_only=True)
    spin: Vector | None = field(default=None, kw_only=True)

    @property
    def styled_as(self) -> str:
        """The group whose style this atom has: undistorted atoms have one of their own."""

        return f"{self.group}, undistorted" if self.undistorted else self.group


#: What a photo's atoms can be copied from: a structure, the structure its undistorted
#: atoms are of, a generated muon site, a stopping site, or a completed relaxation's muon.
SourceKind = Literal["structure", "undistorted", "muon_site", "stopping_site", "relaxation"]
#: One such record: its kind and id.
SourceRef = tuple[SourceKind, str]


@dataclass(frozen=True, slots=True)
class PhotoSource:
    """A record of the project that ``atoms`` of a scene, by name, were copied from.

    A structure's atoms are named in its own order. ``digest`` tells whether the record's
    geometry is still what was copied; it is empty until the scene is linked to a project.
    ``spins`` is whether the atoms' spins are the record's too, and the digest is of both.
    """

    kind: SourceKind
    id: str
    atoms: tuple[str, ...] = ()
    digest: str = ""
    spins: bool = False


class PhotoState(Enum):
    """How a photo stands to the records it was made from."""

    CURRENT = "current"
    OUT_OF_DATE = "out_of_date"
    SOURCE_DELETED = "source_deleted"
    NOT_LINKED = "not_linked"


@dataclass(frozen=True, slots=True)
class PhotoSurface:
    """An isosurface over the home cell, which repeats with the crystal.

    ``points`` holds each corner as three little-endian 32-bit floats, and ``triangles``
    each triangle as the rows of three points, in 32 bits.
    """

    name: str
    color: Vector
    opacity: float
    points: bytes = field(repr=False)
    triangles: bytes = field(repr=False)


@dataclass(frozen=True, slots=True)
class PhotoScene:
    """The atoms and markers of a figure, its cell, and whether bonds, cell and spins show.

    ``sources`` are the records of the project they were copied from. A scene of something
    never saved has none.
    """

    atoms: tuple[PhotoAtom, ...]
    cell: tuple[Vector, Vector, Vector]
    show_cell: bool = True
    show_bonds: bool = False
    sources: tuple[PhotoSource, ...] = ()
    show_spins: bool = True
    surfaces: tuple[PhotoSurface, ...] = ()


@dataclass(frozen=True, slots=True)
class AtomStyle:
    """How atoms are drawn; ``None`` leaves a part as it is without the style."""

    radius: float | None = None
    color: Vector | None = None
    opacity: float | None = None


@dataclass(frozen=True, slots=True)
class BondStyle:
    """Whether and how the bonds between two groups are drawn, and how long they may be.

    ``None`` leaves the radius to follow the atoms', the colour split between the two
    atoms', and the length to their covalent radii. Bonds not ``shown`` still count for
    what lies across the boundary.
    """

    radius: float | None = None
    color: Vector | None = None
    longest: float | None = None
    shown: bool = True


@dataclass(frozen=True, slots=True)
class PolyhedraStyle:
    """The polyhedra about a group: corners at ``neighbour`` atoms within ``longest`` Å.

    ``color`` is ``None`` for that of the atom at the centre. ``edges`` are as wide as the
    cell's.
    """

    neighbour: str
    longest: float
    shown: bool = True
    color: Vector | None = None
    opacity: float = POLYHEDRA_OPACITY
    edges: bool = True


@dataclass(frozen=True, slots=True)
class SpinStyle:
    """How spin arrows are drawn.

    ``length`` is in Å for each μB, or ``None`` to suit the atoms, and ``radius`` that of the
    shaft in Å. With ``split``, spins along the axis most of them lie closest to have
    ``color`` and those against it ``against_color``, else all have ``color``. ``None`` is
    the colour of a spin up or down in the structure viewer. Groups ``left_out`` have none.
    """

    length: float | None = None
    radius: float = SPIN_RADIUS
    split: bool = True
    color: Vector | None = None
    against_color: Vector | None = None
    left_out: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class SurfaceStyle:
    """How an isosurface is drawn; ``None`` leaves a part as it is without the style."""

    shown: bool = True
    color: Vector | None = None
    opacity: float | None = None


@dataclass(frozen=True, slots=True)
class PhotoLabel:
    """A line of text on the page, by itself or beside the ``atom`` it follows.

    ``place`` is, for a label by itself, how far along the page's free width and height it
    lies, from 0 to 1: 0 is against the left or top edge and 1 against the right or bottom
    one. For a label of an atom it is the mm right of and above the atom that the text's
    middle is drawn at.

    ``text`` is markup (:mod:`mufinder.domain.figure_text`); ``None`` is the name its atom's
    kind has in the legend. ``size_pt`` is ``None`` for the figure's own size. The colour is
    the atom's with ``like_atom``, else ``color``, or black where that is ``None``.
    ``arrow`` draws one from the text to the atom.
    """

    text: str | None
    place: tuple[float, float] = (0.5, 0.5)
    atom: AtomKey | None = None
    size_pt: float | None = None
    bold: bool = False
    color: Vector | None = None
    like_atom: bool = False
    arrow: bool = False


@dataclass(frozen=True, slots=True)
class PhotoLegend:
    """A sphere and a name for each kind of atom drawn, one below another or ``across``.

    ``order`` lists the kinds that come first; the rest follow in the scene's order.
    ``place`` is as for a label by itself.
    """

    shown: bool = False
    across: bool = False
    place: tuple[float, float] = (0.97, 0.03)
    order: tuple[str, ...] = ()
    left_out: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class PhotoNotes:
    """All the text of a figure. ``names`` holds the kinds of atom named by the user.

    ``font`` is a family, or empty for the default one. ``labels`` go by a number of their
    own.
    """

    font: str = ""
    size_pt: float = TEXT_PT
    names: Mapping[str, str] = field(default_factory=dict)
    legend: PhotoLegend = PhotoLegend()
    labels: Mapping[int, PhotoLabel] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PhotoLighting:
    """How a figure is lit. The light keeps its side of the page as the structure turns.

    ``light`` is where the main lamp is over a ball seen from the front: how far right and
    up of its middle, in radii. The rest go from 0 to 1: how dark the side away from the
    light is, how bright highlights are, and how much atoms darken what is close to them.
    """

    style: LightingStyle = "soft"
    light: tuple[float, float] = (-0.46, 0.585)
    shadows: float = 0.55
    highlights: float = 0.0
    contact: float = 0.6


#: Each style as it is before it is adjusted.
LIGHTING_STYLES: Mapping[LightingStyle, PhotoLighting] = {
    "matt": PhotoLighting("matt", (0.2546, 0.3273), 0.1556, 0.0, 0.0),
    "glossy": PhotoLighting("glossy", (0.2546, 0.3273), 0.3827, 0.372, 0.0),
    "soft": PhotoLighting(),
    "studio": PhotoLighting("studio", (-0.46, 0.585), 0.68, 0.38, 0.6),
    "dramatic": PhotoLighting("dramatic", (-0.664, 0.622), 0.86, 0.3, 0.6),
}


@dataclass(frozen=True, slots=True)
class PhotoEdits:
    """What a figure changes about its scene.

    An atom's own style in ``atoms`` goes before its group's in ``groups``. Undistorted
    atoms are drawn like the group they belong to, but at ``undistorted_opacity``, and only
    where the atom moved at least ``least_move`` Å. ``polyhedra`` go by the group at their
    centres, and ``surfaces`` by their place in the scene.
    """

    groups: Mapping[str, AtomStyle] = field(default_factory=dict)
    atoms: Mapping[AtomKey, AtomStyle] = field(default_factory=dict)
    bonds: Mapping[Pair, BondStyle] = field(default_factory=dict)
    hidden_atoms: frozenset[AtomKey] = frozenset()
    hidden_bonds: frozenset[AtomPair] = frozenset()
    boundary: Boundary = ONE_CELL
    across: AcrossBoundary = "stop"
    show_undistorted: bool = True
    undistorted_opacity: float = UNDISTORTED_OPACITY
    least_move: float = LEAST_MOVE
    show_cell: bool = True
    show_bonds: bool = False
    cell_line_pt: float = CELL_LINE_PT
    cell_color: Vector | None = None
    lighting: PhotoLighting = PhotoLighting()
    show_spins: bool = True
    spins: SpinStyle = SpinStyle()
    surfaces: Mapping[int, SurfaceStyle] = field(default_factory=dict)
    polyhedra: Mapping[str, PolyhedraStyle] = field(default_factory=dict)
    notes: PhotoNotes = PhotoNotes()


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
class PhotoArrow:
    """A spin arrow: a shaft from ``start`` to ``neck`` and a head from there to ``end``.

    ``color`` is ``None`` for that of a spin up, or down if it points ``against``.
    """

    start: Vector
    neck: Vector
    end: Vector
    radius: float
    head_radius: float
    against: bool
    color: Vector | None
    opacity: float


@dataclass(frozen=True, slots=True)
class PhotoPolyhedron:
    """A coordination polyhedron about an atom of ``group``.

    ``triangles`` are three rows of ``corners`` each, going round so that they face
    outwards, and ``edges`` two.
    """

    group: str
    corners: tuple[Vector, ...]
    triangles: tuple[tuple[int, int, int], ...]
    edges: tuple[tuple[int, int], ...]
    color: Vector
    opacity: float


@dataclass(frozen=True, slots=True)
class PhotoDrawing:
    """A scene with its edits made: just what the figure draws.

    ``cell_color`` is ``None`` for the colour a cell has on paper. ``endless`` names the
    groups with no molecule to complete, as their bonds go on through the whole crystal.
    """

    atoms: tuple[PhotoAtom, ...]
    bonds: tuple[PhotoBond, ...]
    cell: tuple[Vector, Vector, Vector]
    show_cell: bool = True
    cell_line_pt: float = CELL_LINE_PT
    cell_color: Vector | None = None
    lighting: PhotoLighting = PhotoLighting()
    boundary: Boundary = ONE_CELL
    across: AcrossBoundary = "stop"
    endless: tuple[str, ...] = ()
    arrows: tuple[PhotoArrow, ...] = ()
    surfaces: tuple[PhotoSurface, ...] = ()
    polyhedra: tuple[PhotoPolyhedron, ...] = ()


@dataclass(frozen=True, slots=True)
class LegendEntry:
    """A kind of atom in the legend, named in markup and drawn as its atoms are."""

    kind: str
    name: str
    color: Vector
    radius: float
    opacity: float
    shape: PhotoShape


@dataclass(frozen=True, slots=True)
class DrawnLabel:
    """A label as it is drawn: its text, size and colour settled. ``color`` ``None`` is black."""

    text: str
    place: tuple[float, float]
    atom: PhotoAtom | None
    size_pt: float
    bold: bool
    color: Vector | None
    arrow: bool


@dataclass(frozen=True, slots=True)
class DrawnNotes:
    """The text a figure draws. ``legend`` has no entries when it does not show."""

    font: str = ""
    size_pt: float = TEXT_PT
    legend: tuple[LegendEntry, ...] = ()
    legend_across: bool = False
    legend_place: tuple[float, float] = (0.97, 0.03)
    lighting: PhotoLighting = PhotoLighting()
    labels: Mapping[int, DrawnLabel] = field(default_factory=dict)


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


@dataclass(frozen=True, slots=True)
class UndistortedAtoms:
    """Where the atoms of a relaxed structure were before it relaxed.

    ``partners`` are the rows of those atoms in the relaxed structure, or ``None`` for an
    atom with no counterpart there. Positions are fractional. ``structure_id`` is the
    structure they are of, before it was repeated or moved to compare it.
    """

    species: tuple[str, ...]
    fractional_positions: tuple[Vector, ...]
    partners: tuple[int | None, ...]
    structure_id: str = ""


@dataclass(frozen=True, slots=True)
class PhotoFigure:
    """Everything Photo mode needs to show a figure again just as it was.

    ``first_camera`` is the side the figure was first opened from. The axes lie in a square
    of ``axes_side_mm`` with its top left corner at ``axes_corner_mm`` on the page.
    """

    scene: PhotoScene
    edits: PhotoEdits
    camera: PhotoCamera
    first_camera: PhotoCamera
    page_mm: tuple[float, float]
    axes_side_mm: float
    axes_corner_mm: tuple[float, float]
    show_axes: bool = True


@dataclass(slots=True)
class Photo:
    """A figure kept in a project's Photo album, in ``entities/photos/<id>.json``.

    ``figure`` is a :class:`PhotoFigure` as ``mufinder.persistence.photo_codec`` writes it:
    it is read only when the photo opens. ``source_route`` is the page the figure was made
    from and ``source_name`` that page's title then; both are empty for a photo with none.
    """

    name: str
    figure: dict[str, Any]
    source_name: str = ""
    source_route: str = ""
    id: UUID = field(default_factory=uuid4)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    modified_at: datetime = field(default_factory=lambda: datetime.now(UTC))
