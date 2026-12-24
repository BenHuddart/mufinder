"""Coordination polyhedra: their corners, faces and edges."""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from mufinder.domain.photos import AtomKey, AtomStyle, PhotoEdits, PhotoScene, PolyhedraStyle
from mufinder.science.photo_polyhedra import centre_groups, shape_of
from mufinder.science.photo_scene import default_polyhedra, drawing, extent_mm, looking_from
from tests.support.photo_fakes import photo_atom

pytestmark = pytest.mark.unit

_CUBE = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))
_SKEW = ((4.0, 0.0, 0.0), (1.0, 4.0, 0.0), (0.0, 1.0, 4.0))
_RED = (1.0, 0.0, 0.0)
_ABOUT_TI = PhotoEdits(polyhedra={"Ti": PolyhedraStyle("O", 2.1)})
_OCTAHEDRON = [sign * row for row in np.eye(3) for sign in (1.0, -1.0)]


def _perovskite(cell=_CUBE) -> PhotoScene:
    """Ti at a corner, with an O halfway along each edge from it."""

    vectors = np.array(cell)
    oxygens = [
        photo_atom("O", tuple(vector / 2.0), key=AtomKey(f"#{number} O"))
        for number, vector in enumerate(vectors, start=2)
    ]
    return PhotoScene((photo_atom("Ti", (0.0, 0.0, 0.0)), *oxygens), cell)


@pytest.mark.parametrize("cell", [_CUBE, _SKEW])
def test_every_centre_shown_has_all_its_corners_across_the_boundary(cell) -> None:
    style = PolyhedraStyle("O", 2.4)
    drawn = drawing(_perovskite(cell), PhotoEdits(polyhedra={"Ti": style}))
    # A Ti at each corner of the cell, though only three of its O atoms are in the cell.
    assert len(drawn.polyhedra) == 8
    for shape in drawn.polyhedra:
        assert (len(shape.corners), len(shape.triangles), len(shape.edges)) == (6, 8, 12)
    middles = sorted(
        tuple(np.mean(shape.corners, axis=0).round(6) + 0.0) for shape in drawn.polyhedra
    )
    corners = np.array(list(product((0, 1), repeat=3))) @ np.array(cell)
    assert middles == sorted(map(tuple, corners.round(6)))


def test_polyhedra_follow_their_centres_and_not_their_corners() -> None:
    scene = _perovskite()
    oxygens = drawing(scene, PhotoEdits()).atoms
    centre = scene.atoms[0].key
    edits = replace(
        _ABOUT_TI,
        hidden_atoms=frozenset({centre, *(atom.key for atom in oxygens if atom.group == "O")}),
        groups={"Ti": AtomStyle(color=_RED)},
    )
    drawn = drawing(scene, edits)
    assert len(drawn.polyhedra) == 7
    assert {(shape.group, shape.color, shape.opacity) for shape in drawn.polyhedra} == {
        ("Ti", _RED, 0.4)
    }
    style = PolyhedraStyle("O", 2.1, color=(0.0, 0.0, 1.0), opacity=0.8, edges=False)
    (shape, *_rest) = drawing(scene, PhotoEdits(polyhedra={"Ti": style})).polyhedra
    assert (shape.color, shape.opacity, shape.edges) == ((0.0, 0.0, 1.0), 0.8, ())
    for none in (replace(style, shown=False), replace(style, longest=1.9)):
        assert drawing(scene, PhotoEdits(polyhedra={"Ti": none})).polyhedra == ()


def test_a_distance_set_to_the_bond_s_own_length_includes_it() -> None:
    edits = PhotoEdits(polyhedra={"Ti": PolyhedraStyle("O", 2.0)})
    assert len(drawing(_perovskite(), edits).polyhedra) == 8


def test_the_first_distance_takes_in_every_automatic_bond() -> None:
    # Co and F bond out to 2.1045 Å.
    places = [(2.0, 0, 0), (-2.0, 0, 0), (0, 2.0, 0), (0, -2.0, 0), (0, 0, 2.102), (0, 0, -2.102)]
    fluorines = [
        photo_atom("F", (x + 5.0, y + 5.0, z + 5.0), key=AtomKey(f"#{number} F"))
        for number, (x, y, z) in enumerate(places, start=2)
    ]
    cell = ((10.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 10.0))
    scene = PhotoScene((photo_atom("Co", (5.0, 5.0, 5.0)), *fluorines), cell)
    style = default_polyhedra(scene, "Co")
    assert (style.neighbour, style.longest) == ("F", 2.11)
    (shape,) = drawing(scene, PhotoEdits(polyhedra={"Co": style})).polyhedra
    assert len(shape.corners) == 6


def test_a_centre_that_bonds_to_its_own_kind_alone_starts_with_that() -> None:
    faces = [(0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)]
    places = [*faces, *((x + 0.25, y + 0.25, z + 0.25) for x, y, z in faces)]
    silicon = [
        photo_atom("Si", (5.43 * x, 5.43 * y, 5.43 * z), key=AtomKey(f"#{number} Si"))
        for number, (x, y, z) in enumerate(places, start=1)
    ]
    muon = photo_atom("X", (2.715, 2.715, 2.715), group="Muon")
    cell = ((5.43, 0.0, 0.0), (0.0, 5.43, 0.0), (0.0, 0.0, 5.43))
    scene = PhotoScene((*silicon, muon), cell)
    style = default_polyhedra(scene, "Si")
    assert style.neighbour == "Si"
    shapes = drawing(scene, PhotoEdits(polyhedra={"Si": style})).polyhedra
    assert (len(shapes), {len(shape.edges) for shape in shapes}) == (18, {6})
    assert default_polyhedra(scene, "Muon").neighbour == "Si"


def test_undistorted_atoms_have_no_part_in_polyhedra() -> None:
    scene = _perovskite()
    ghosts = tuple(
        replace(atom, key=AtomKey(f"{atom.key.name}, undistorted"), undistorted=True)
        for atom in scene.atoms
    )
    both = replace(scene, atoms=(*scene.atoms, *ghosts))
    assert centre_groups(both) == ["Ti", "O"]
    drawn = drawing(both, _ABOUT_TI).polyhedra
    assert len(drawn) == 8
    assert {len(shape.corners) for shape in drawn} == {6}


@pytest.mark.parametrize(
    ("corners", "triangles", "edges"),
    [
        (_OCTAHEDRON, 8, 12),
        # The two halves of a cube's square faces have no edge between them.
        (list(product((0.0, 1.0), repeat=3)), 12, 12),
        # Nor has a square, here a little buckled; it shows from both sides.
        ([(1.9, 0, 0.06), (0, 1.9, -0.06), (-1.9, 0, 0.06), (0, -1.9, -0.06)], 4, 4),
        ([(1.9, 0, 0.12), (0, 1.9, -0.12), (-1.9, 0, 0.12), (0, -1.9, -0.12)], 4, 6),
        ([(1, 0, 0), (0, 1, 0), (-1, -1, 0)], 2, 3),
    ],
)
def test_faces_and_edges(corners, triangles, edges) -> None:
    shape = shape_of(np.array(corners, dtype=float))
    assert shape is not None
    assert (len(shape[1]), len(shape[2])) == (triangles, edges)


def test_faces_point_outwards() -> None:
    corners, triangles, _edges = shape_of(np.array(_OCTAHEDRON) + 5.0)
    for a, b, c in corners[np.array(triangles)]:
        assert np.cross(b - a, c - a) @ (a - 5.0) > 0.0


@pytest.mark.parametrize(
    "corners", [[(1, 0, 0), (-1, 0, 0)], [(1, 0, 0), (0, 0, 0.05), (-1, 0, 0)]]
)
def test_two_corners_or_a_line_make_no_shape(corners) -> None:
    assert shape_of(np.array(corners, dtype=float)) is None


def test_the_page_takes_in_corners_beyond_the_boundary() -> None:
    camera = replace(looking_from((0, 0, 1), (0, 1, 0)), focus=(2.0, 2.0, 2.0), mm_per_ang=1.0)
    (left, right), _up = extent_mm(camera, drawing(_perovskite(), _ABOUT_TI))
    assert (left, right) == pytest.approx((-4.0, 4.0), abs=0.2)
