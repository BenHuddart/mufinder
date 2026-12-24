"""Which atoms a figure shows: the boundary, and what bonds across it bring in."""

from __future__ import annotations

import numpy as np
import pytest

from mufinder.domain.photos import BondStyle, PhotoEdits, PhotoScene
from mufinder.science.photo_contents import bonded_rows, bonds_of, count_within
from mufinder.science.photo_contents import shown_atoms as atoms_within
from tests.support.photo_fakes import photo_atom

pytestmark = pytest.mark.unit

_CUBE = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))
_SKEWED = ((4.0, 0.0, 0.0), (-2.0, 3.4, 0.0), (1.0, 0.5, 6.0))
_BOX = ((10.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 10.0))
_UNIT = (0.0, 1.0)


def shown_atoms(scene, edits):
    return atoms_within(scene, edits, bonds_of(scene, edits))


def _bond_count(scene, edits) -> int:
    return len(bonded_rows(scene, shown_atoms(scene, edits)[0], bonds_of(scene, edits)))


def _at(symbol, place, cell):
    x, y, z = np.asarray(place) @ np.asarray(cell)
    return photo_atom(symbol, (float(x), float(y), float(z)))


def _places(scene, edits=PhotoEdits()) -> set[tuple[float, ...]]:  # noqa: B008
    atoms, _endless = shown_atoms(scene, edits)
    inverse = np.linalg.inv(np.asarray(scene.cell))
    places = {tuple(np.round(np.asarray(a.position) @ inverse, 6) + 0.0) for a in atoms}
    assert len(places) == len(atoms) == len({atom.key for atom in atoms})
    return places


@pytest.mark.parametrize("cell", [_CUBE, _SKEWED])
@pytest.mark.parametrize(
    ("place", "count"),
    [((0, 0, 0), 8), ((1, 0, -1), 8), ((0.5, 0, 0), 4), ((0.5, 0.5, 0), 2), ((0.5,) * 3, 1)],
)
def test_one_cell_shows_an_atom_on_every_face_it_lies_on(cell, place, count) -> None:
    scene = PhotoScene((_at("Fe", place, cell),), cell)
    places = _places(scene)
    assert len(places) == count == count_within(scene, PhotoEdits().boundary)
    assert all(0 <= part <= 1 for place in places for part in place)


def test_an_atom_relaxed_just_off_a_corner_still_shows_at_all_eight() -> None:
    near = PhotoScene((_at("Fe", (-0.02, 0.01, 0.0), _CUBE),), _CUBE)
    assert len(_places(near)) == 8
    off = PhotoScene((_at("Fe", (-0.05, 0.05, 0.05), _CUBE),), _CUBE)
    assert _places(off) == {(0.95, 0.05, 0.05)}


def test_a_range_shows_part_of_the_crystal_and_markers_with_it() -> None:
    atoms = (_at("Fe", (0.0, 0.5, 0.5), _SKEWED), _at("", (0.25, 0.5, 0.5), _SKEWED))
    edits = PhotoEdits(boundary=((-1.0, 0.5), _UNIT, _UNIT))
    assert {place[0] for place in _places(PhotoScene(atoms, _SKEWED), edits)} == {
        -1.0,
        -0.75,
        0.0,
        0.25,
    }
    names = [str(atom.key) for atom in shown_atoms(PhotoScene(atoms, _SKEWED), edits)[0]]
    assert sum("(-1, 0, 0)" in name for name in names) == 2


# Water with its O near a face, one H through it.
_WATER = PhotoScene(
    (
        photo_atom("O", (9.6, 5.0, 5.0)),
        photo_atom("H", (0.5, 5.3, 5.0)),
        photo_atom("H", (9.3, 5.9, 5.0)),
    ),
    _BOX,
)


def test_a_molecule_cut_by_a_face_comes_back_whole() -> None:
    cut, _endless = shown_atoms(_WATER, PhotoEdits())
    assert len(cut) == 3
    assert _bond_count(_WATER, PhotoEdits()) == 1

    whole, endless = shown_atoms(_WATER, PhotoEdits(across="molecules"))
    assert endless == ()
    # One molecule for the O and its H, and one for the H on the far side.
    assert sorted(atom.symbol for atom in whole) == ["H"] * 4 + ["O"] * 2
    assert _bond_count(_WATER, PhotoEdits(across="molecules")) == 4


def test_adding_neighbours_goes_one_bond_and_completing_goes_all_the_way() -> None:
    chain = PhotoScene(
        tuple(photo_atom("C", ((9.0 + 1.5 * step) % 10.0, 5.0, 5.0)) for step in range(4)), _BOX
    )
    just_one = PhotoEdits(boundary=((0.85, 0.95), _UNIT, _UNIT))

    def reach(across) -> list[float]:
        edits = PhotoEdits(boundary=just_one.boundary, across=across)
        return sorted(round(a.position[0], 6) for a in shown_atoms(chain, edits)[0])

    assert reach("stop") == [9.0]
    assert reach("neighbours") == [9.0, 10.5]
    assert reach("molecules") == [9.0, 10.5, 12.0, 13.5]


def test_an_endless_framework_stops_at_the_boundary_and_a_molecule_in_it_does_not() -> None:
    # A chain of O along b that never ends, and the water.
    chain = tuple(photo_atom("O", (3.0, 1.25 * step + 0.5, 1.0)) for step in range(8))
    scene = PhotoScene((*_WATER.atoms, *chain), _BOX)
    atoms, endless = shown_atoms(scene, PhotoEdits(across="molecules"))
    assert endless == ("O",)
    assert len(atoms) == 6 + 8


def test_the_longest_length_set_decides_what_belongs_to_a_molecule() -> None:
    short = PhotoEdits(across="molecules", bonds={("H", "O"): BondStyle(longest=0.5)})
    assert len(shown_atoms(_WATER, short)[0]) == 3


def test_a_cell_smaller_than_its_bonds_joins_an_atom_to_its_own_images() -> None:
    scene = PhotoScene(
        (photo_atom("Po", (1.5, 1.5, 1.5)),), ((3.0, 0, 0), (0, 3.0, 0), (0, 0, 3.0))
    )
    assert len(shown_atoms(scene, PhotoEdits(across="neighbours"))[0]) == 7
    assert shown_atoms(scene, PhotoEdits(across="molecules")) == (
        shown_atoms(scene, PhotoEdits())[0],
        ("Po",),
    )


def test_a_scene_with_no_cell_or_no_atoms_is_shown_as_it_is() -> None:
    flat = ((0.0, 0.0, 0.0),) * 3
    atoms = (photo_atom("Fe", (7.0, 0.0, 0.0)),)
    assert shown_atoms(PhotoScene(atoms, flat), PhotoEdits(across="molecules")) == (atoms, ())
    assert shown_atoms(PhotoScene((), _CUBE), PhotoEdits()) == ((), ())


@pytest.mark.parametrize(
    ("symbol", "side", "place", "bonds"),
    [
        # O–O exactly at 1.518 Å does not bond, and Fe–O just inside 2.277 Å does.
        ("O", 4.0, 1.518, 0),
        ("Fe", 5.4185, 2.2769999995, 3),
        ("Fe", 5.4185, 2.277 - 1e-14, 3),
        ("Fe", 5.4185, 2.277 + 1e-14, 0),
    ],
)
def test_a_bond_at_the_cutoff_is_the_same_in_every_cell(symbol, side, place, bonds) -> None:
    middle = 0.5 * side
    atoms = (photo_atom("O", (0.0, middle, middle)), photo_atom(symbol, (place, middle, middle)))
    cell = ((side, 0.0, 0.0), (0.0, side, 0.0), (0.0, 0.0, side))
    edits = PhotoEdits(boundary=((0.0, 3.0), _UNIT, _UNIT))
    assert len(shown_atoms(PhotoScene(atoms, cell), edits)[0]) == 7
    assert _bond_count(PhotoScene(atoms, cell), edits) == bonds


def test_atoms_with_no_cell_bond_where_they_are() -> None:
    atoms = (photo_atom("O", (0.0, 0.0, 0.0)), photo_atom("H", (0.96, 0.0, 0.0)))
    assert _bond_count(PhotoScene(atoms, ((0.0, 0.0, 0.0),) * 3), PhotoEdits()) == 1
