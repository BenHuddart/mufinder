"""Bringing a photo's atoms up to date, and what becomes of the edits made to them."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mufinder.domain.photos import (
    AtomKey,
    AtomStyle,
    PhotoEdits,
    PhotoLabel,
    PhotoNotes,
    PhotoScene,
    UndistortedAtoms,
    pair_of,
)
from mufinder.science.photo_update import (
    NewAtoms,
    carried_edits,
    with_places,
    with_structure,
    with_undistorted,
)
from tests.support.photo_fakes import photo_atom

pytestmark = pytest.mark.unit

_CUBE = ((10.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 10.0))
_RED, _BLUE = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)


def _scene(*atoms) -> PhotoScene:
    return PhotoScene(tuple(atoms), _CUBE)


def _named(symbol, position, number, **parts):
    return photo_atom(symbol, position, _RED, key=AtomKey(f"#{number} {symbol}"), **parts)


def _now(*atoms, cell=_CUBE) -> NewAtoms:
    return NewAtoms(tuple(photo_atom(*atom, _BLUE) for atom in atoms), cell)


_FE, _O = _named("Fe", (1.0, 1.0, 1.0), 1), _named("O", (3.0, 1.0, 1.0), 2)
_NAMES = ("#1 Fe", "#2 O")


def test_atoms_that_moved_keep_their_names_and_looks() -> None:
    marker = photo_atom("", (5.0, 5.0, 5.0), key=AtomKey("#1 Marker"))
    now = _now(("Fe", (1.2, 1.0, 1.0)), ("O", (3.0, 1.1, 1.0)))
    scene, names, renamed = with_structure(_scene(_FE, _O, marker), _NAMES, now)
    assert names == _NAMES
    assert renamed == {"#1 Fe": "#1 Fe", "#2 O": "#2 O"}
    assert [atom.position for atom in scene.atoms] == [
        pytest.approx((1.2, 1.0, 1.0)),
        pytest.approx((3.0, 1.1, 1.0)),
        (5.0, 5.0, 5.0),
    ]
    assert scene.atoms[0].color == _RED


def test_atoms_in_another_order_are_found_by_kind_and_place() -> None:
    other = _named("Fe", (6.0, 6.0, 6.0), 3)
    now = _now(("O", (3.0, 1.0, 1.0)), ("Fe", (6.1, 6.0, 6.0)), ("Fe", (1.0, 1.0, 1.1)))
    _scene_now, names, renamed = with_structure(_scene(_FE, _O, other), (*_NAMES, "#3 Fe"), now)
    assert names == ("#1 O", "#2 Fe", "#3 Fe")
    assert renamed == {"#1 Fe": "#3 Fe", "#2 O": "#1 O", "#3 Fe": "#2 Fe"}


def test_atoms_added_look_like_their_kind_and_those_gone_have_no_name() -> None:
    now = _now(("Fe", (1.0, 1.0, 1.0)), ("Fe", (6.0, 6.0, 6.0)), ("Cu", (8.0, 8.0, 8.0)))
    scene, names, renamed = with_structure(_scene(_FE, _O), _NAMES, now)
    assert names == ("#1 Fe", "#2 Fe", "#3 Cu")
    assert renamed == {"#1 Fe": "#1 Fe", "#2 O": None}
    assert [atom.color for atom in scene.atoms] == [_RED, _RED, _BLUE]


def test_an_atom_far_from_all_before_is_a_new_one() -> None:
    now = _now(("Fe", (1.0, 1.0, 5.0)), ("O", (3.0, 1.0, 1.0)))
    _scene_now, _names, renamed = with_structure(_scene(_FE, _O), _NAMES, now)
    assert renamed == {"#1 Fe": None, "#2 O": "#2 O"}


def test_an_atom_that_crosses_a_face_stays_the_copy_it_was() -> None:
    edge = _named("Fe", (0.1, 1.0, 1.0), 1)
    scene, _names, _renamed = with_structure(
        _scene(edge), ("#1 Fe",), _now(("Fe", (9.9, 1.0, 1.0)))
    )
    assert scene.atoms[0].position == pytest.approx((-0.1, 1.0, 1.0))


def test_a_new_cell_takes_everything_else_along() -> None:
    marker = photo_atom("", (5.0, 5.0, 5.0), key=AtomKey("#1 Marker"))
    cell = ((12.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 10.0))
    now = _now(("Fe", (1.2, 1.0, 1.0)), cell=cell)
    scene, _names, _renamed = with_structure(_scene(_FE, marker), ("#1 Fe",), now)
    assert scene.cell == cell
    assert scene.atoms[1].position == pytest.approx((6.0, 5.0, 5.0))


def test_a_site_goes_to_the_nearest_image_of_its_new_place() -> None:
    site = photo_atom("", (9.8, 5.0, 5.0), key=AtomKey("#1 Marker"))
    scene = with_places(_scene(_FE, site), {"#1 Marker": (0.03, 0.5, 0.5)})
    assert scene.atoms[1].position == pytest.approx((10.3, 5.0, 5.0))
    assert scene.atoms[0] is _FE


def test_undistorted_atoms_are_made_again_beside_the_relaxed_ones() -> None:
    before = UndistortedAtoms(("Fe", "O"), ((0.1, 0.1, 0.1), (0.3, 0.1, 0.1)), (0, 1))
    looks = [_FE, _O]
    scene, layer, _became = with_undistorted(_scene(_FE, _O), _NAMES, before, looks, {})
    assert layer == ("#1 Fe, undistorted", "#2 O, undistorted")
    now = _now(("O", (3.5, 1.0, 1.0)), ("Fe", (1.0, 1.0, 1.0)))
    scene, names, renamed = with_structure(scene, _NAMES, now)
    after = replace(before, partners=(1, 0))
    scene, _layer, became = with_undistorted(scene, names, after, looks, renamed)
    assert became == {
        "#1 Fe, undistorted": "#2 Fe, undistorted",
        "#2 O, undistorted": "#1 O, undistorted",
    }
    moved = {atom.key.name: atom.moved for atom in scene.atoms if atom.undistorted}
    assert moved == pytest.approx({"#2 Fe, undistorted": 0.0, "#1 O, undistorted": 0.5})


def test_edits_follow_their_atoms_and_those_of_atoms_gone_are_told_of() -> None:
    fe, o = AtomKey("#1 Fe"), AtomKey("#2 O", (1, 0, 0))
    edits = PhotoEdits(
        atoms={fe: AtomStyle(radius=1.0), o: AtomStyle(radius=2.0)},
        hidden_atoms=frozenset({fe, o}),
        hidden_bonds=frozenset({pair_of(fe, o)}),
        notes=PhotoNotes(
            labels={
                1: PhotoLabel("(a)", (0.1, 0.1)),
                2: PhotoLabel(None, (1.0, 1.0), fe),
                3: PhotoLabel(None, (1.0, 1.0), o),
            }
        ),
    )
    now, lost = carried_edits(edits, {"#1 Fe": "#3 Fe", "#2 O": None})
    moved = AtomKey("#3 Fe")
    assert now.atoms == {moved: AtomStyle(radius=1.0)}
    assert now.hidden_atoms == {moved}
    assert now.hidden_bonds == frozenset()
    assert {n: label.atom for n, label in now.notes.labels.items()} == {1: None, 2: moved}
    assert lost == (f"the style of {o}", f"the label of {o}")


def test_atoms_of_a_large_cell_are_matched_in_a_skewed_lattice() -> None:
    cell = ((12.0, 0.0, 0.0), (-6.0, 10.4, 0.0), (0.0, 0.0, 14.0))
    grid = np.stack(np.meshgrid(*[np.arange(5) / 5] * 3), -1).reshape(-1, 3) @ np.array(cell)
    before = [_named("Fe", tuple(p), n) for n, p in enumerate(grid, start=1)]
    order = np.random.default_rng(0).permutation(len(grid))
    now = _now(*(("Fe", tuple(grid[row] + 0.2)) for row in order), cell=cell)
    names = tuple(atom.key.name for atom in before)
    _scene_now, _names, renamed = with_structure(PhotoScene(tuple(before), cell), names, now)
    assert [renamed[names[row]] for row in order] == [f"#{n} Fe" for n in range(1, 126)]
