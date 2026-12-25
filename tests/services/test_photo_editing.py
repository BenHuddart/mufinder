"""Editing a Photo mode figure: styles, hiding, undo and redo."""

from __future__ import annotations

from dataclasses import replace

import pytest

from mufinder.domain.photos import (
    LIGHTING_STYLES,
    ONE_CELL,
    AtomStyle,
    BondStyle,
    PhotoLabel,
    PhotoLegend,
    PhotoScene,
)
from mufinder.services import photo_editing
from mufinder.services.photo_editing import PhotoEditor
from tests.support.photo_fakes import photo_atom, photo_surface

_FE = photo_atom("Fe", (1.0, 1.0, 1.0))
_O1, _O2 = photo_atom("O", (2.9, 1.0, 1.0)), photo_atom("O", (1.0, 2.9, 1.0))
_SCENE = PhotoScene(
    (_FE, _O1, _O2), ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0)), show_bonds=True
)


def test_each_change_is_one_step_and_a_change_to_nothing_is_none() -> None:
    editor = PhotoEditor(_SCENE)
    first = editor.edits
    editor.style_group("O", radius=0.7)
    styled = editor.edits
    editor.style_group("O", radius=0.7)
    editor.hide()
    editor.hide([_O1.key])

    editor.undo()
    assert editor.edits == styled
    editor.undo()
    assert editor.edits == first
    assert not editor.can_undo()
    editor.undo()
    editor.redo()
    editor.redo()
    editor.redo()
    assert editor.edits.hidden_atoms == {_O1.key}
    assert not editor.can_redo()

    # A new change leaves nothing to redo.
    editor.undo()
    editor.change(show_cell=False)
    assert not editor.can_redo()


def test_styles_add_up_part_by_part_and_clearing_a_group_clears_its_atoms() -> None:
    editor = PhotoEditor(_SCENE)
    editor.style_group("O", radius=0.7)
    editor.style_group("O", opacity=0.5)
    editor.style_atoms([_FE.key, _O1.key], radius=0.9)
    assert editor.edits.groups == {"O": AtomStyle(radius=0.7, opacity=0.5)}

    editor.clear_atoms([_O1.key])
    assert editor.edits.atoms == {_FE.key: AtomStyle(radius=0.9)}
    editor.clear_group("Fe")
    editor.clear_group("O")
    assert (editor.edits.groups, editor.edits.atoms) == ({}, {})


def test_a_range_moves_whole_when_one_end_passes_the_other() -> None:
    editor = PhotoEditor(_SCENE)
    editor.set_high(0, 1.5)
    editor.set_low(0, 2.0)
    assert editor.edits.boundary == ((2.0, 3.5), (0.0, 1.0), (0.0, 1.0))
    editor.set_high(0, 1.0)
    assert editor.edits.boundary[0] == (-0.5, 1.0)
    editor.set_high(2, 0.6)
    editor.set_low(2, 1.2)
    assert editor.edits.boundary[2] == (1.2, 1.8)
    editor.set_low(2, 1.8)
    assert editor.edits.boundary[2] == (1.8, 1.8)
    editor.set_low(1, 10.0)
    assert editor.edits.boundary[1] == (10.0, 10.0)
    editor.undo()
    assert editor.edits.boundary[1] == (0.0, 1.0)


def test_a_range_with_too_many_atoms_is_refused() -> None:
    editor = PhotoEditor(_SCENE)
    for axis in (0, 1):
        editor.set_low(axis, -10.0)
        editor.set_high(axis, 10.0)
    before = editor.edits
    with pytest.raises(ValueError, match=r"12,000 atoms.*10,000 at most"):
        editor.set_high(2, 10.0)
    assert editor.edits == before


def test_one_cell_is_never_refused_however_many_atoms_it_has(monkeypatch) -> None:
    monkeypatch.setattr(photo_editing, "MOST_ATOMS", 2)
    editor = PhotoEditor(_SCENE)
    editor.set_high(0, 0.9)
    editor.set_high(0, 1.0)
    assert editor.edits.boundary == ONE_CELL
    with pytest.raises(ValueError, match="holds 6 atoms.*3 at most"):
        editor.set_high(0, 2.0)


def test_a_range_that_repeats_a_surface_too_often_is_refused(monkeypatch) -> None:
    monkeypatch.setattr(photo_editing, "MOST_TRIANGLES", 4)
    editor = PhotoEditor(PhotoScene((), _SCENE.cell, surfaces=(photo_surface(),)))
    editor.set_high(0, 1.5)
    with pytest.raises(ValueError, match="isosurfaces over too many cells"):
        editor.set_high(1, 1.5)
    monkeypatch.setattr(photo_editing, "MOST_TRIANGLES", 1)
    editor.set_high(0, 0.9)
    assert editor.edits.boundary[0] == (0.0, 0.9)


def test_styles_and_hiding_are_for_one_image_and_a_group_clears_them_all() -> None:
    corner = photo_atom("Fe", (0.0, 0.0, 0.0))
    editor = PhotoEditor(PhotoScene((corner,), _SCENE.cell))
    keys = [atom.key for atom in editor.drawing().atoms]
    assert len(keys) == 8
    editor.style_atoms(keys[:2], radius=0.9)
    editor.hide([keys[7]])
    assert [atom.radius for atom in editor.drawing().atoms] == [0.9] * 2 + [0.5] * 5

    editor.clear_group("Fe")
    assert {atom.radius for atom in editor.drawing().atoms} == {0.5}


def test_a_pair_is_the_same_whichever_way_round_it_is_given() -> None:
    editor = PhotoEditor(_SCENE)
    editor.style_bonds(("O", "Fe"), radius=0.2)
    editor.style_bonds(("Fe", "O"), longest=2.5)
    assert editor.edits.bonds == {("Fe", "O"): BondStyle(radius=0.2, longest=2.5)}
    editor.style_bonds(("Fe", "O"), radius=None, longest=None)
    assert editor.edits.bonds == {}

    assert len(editor.drawing().bonds) == 2
    editor.hide(bonds=[(_O1.key, _FE.key)])
    assert len(editor.drawing().bonds) == 1
    editor.show(bonds=[(_FE.key, _O1.key)])
    assert len(editor.drawing().bonds) == 2

    editor.style_bonds(("O", "Fe"), shown=False)
    assert editor.drawing().bonds == ()
    editor.undo()
    assert len(editor.drawing().bonds) == 2
    editor.redo()
    editor.style_bonds(("Fe", "O"), shown=True)
    assert editor.edits.bonds == {}


def test_undistorted_atoms_follow_their_species_and_can_differ_from_it() -> None:
    before = photo_atom("O", (2.5, 1.0, 1.0), undistorted=True, partner=_O1.key.name, moved=0.4)
    editor = PhotoEditor(PhotoScene((_FE, _O1, _O2, before), _SCENE.cell))
    drawn = lambda: {a.key.name: a for a in editor.drawing().atoms}  # noqa: E731

    editor.style_group("O", radius=0.8, opacity=0.9)
    old = drawn()[before.key.name]
    assert (old.radius, old.opacity) == (0.8, 0.26)
    editor.change(undistorted_opacity=0.5)
    editor.style_group("O, undistorted", color=(0.0, 0.0, 1.0))
    old, new = drawn()[before.key.name], drawn()[_O1.key.name]
    assert (old.radius, old.opacity, old.color) == (0.8, 0.5, (0.0, 0.0, 1.0))
    assert (new.opacity, new.color) == (0.9, _O1.color)
    editor.clear_group("O, undistorted")
    assert drawn()[before.key.name].color == before.color
    assert drawn()[_O1.key.name].radius == 0.8


def test_following_is_one_step_until_it_stops_or_something_else_changes() -> None:
    editor = PhotoEditor(_SCENE)
    opacities = []
    for stop, value in ((False, 0.3), (False, 0.4), (True, 0.5), (False, 0.6)):
        if stop:
            editor.stop_following()
        editor.follow("opacity", undistorted_opacity=value)
    editor.change(show_cell=False)
    editor.follow("opacity", undistorted_opacity=0.7)
    editor.follow("another", undistorted_opacity=0.8)
    while editor.can_undo():
        opacities.append(editor.edits.undistorted_opacity)
        editor.undo()
    assert opacities == [0.8, 0.7, 0.6, 0.6, 0.4]
    assert editor.edits.undistorted_opacity == 0.26


def test_text_is_edited_in_steps_without_looking_for_the_bonds_again() -> None:
    editor = PhotoEditor(_SCENE)
    drawn = editor.drawing()
    first, second = editor.add_labels([PhotoLabel("a"), PhotoLabel(None, (1.0, 2.0), _O1.key)])
    editor.change_labels([first, second], bold=True)
    editor.place_notes({second: (3.0, 4.0)}, (0.5, 0.5))
    editor.place_notes({second: (5.0, 4.0)}, held=True)
    labels = editor.edits.notes.labels
    assert (labels[first].place, labels[second].place) == ((0.5, 0.5), (5.0, 4.0))
    assert editor.drawing() is drawn

    editor.undo()
    assert editor.edits.notes.labels[second].place == (1.0, 2.0)
    assert editor.edits.notes.legend.place == PhotoLegend().place
    editor.remove_labels([second])
    assert editor.add_labels([PhotoLabel("b")]) == [second]
    editor.undo()
    editor.undo()
    assert set(editor.edits.notes.labels) == {first, second}


def test_the_legend_is_named_and_ordered() -> None:
    editor = PhotoEditor(_SCENE)
    editor.name_kind("O", "O^{2-}")
    editor.name_kind("Fe", "Fe")
    assert editor.edits.notes.names == {"O": "O^{2-}"}
    editor.name_kind("O", " ")
    assert editor.edits.notes.names == {}
    editor.move_in_legend("O", -1)
    assert editor.edits.notes.legend.order == ("O", "Fe")
    before = editor.edits
    editor.move_in_legend("O", -1)
    assert editor.edits is before
    editor.move_in_legend("O", 1)
    assert editor.edits.notes.legend.order == ("Fe", "O")


def test_labels_that_leave_the_legend_each_keep_their_own_name() -> None:
    editor = PhotoEditor(_SCENE)
    numbers = editor.add_labels(
        [PhotoLabel(None, atom=_FE.key), PhotoLabel(None, atom=_O1.key), PhotoLabel("own")]
    )
    editor.name_kind("O", "O^{2-}")
    texts = lambda: [label.text for label in editor.edits.notes.labels.values()]  # noqa: E731
    editor.follow_legend(numbers, False)
    assert texts() == ["Fe", "O^{2-}", "own"]
    editor.undo()
    assert texts() == [None, None, "own"]
    editor.redo()
    editor.follow_legend(numbers[:2], True)
    assert texts() == [None, None, "own"]


def test_polyhedra_start_at_the_atoms_a_centre_bonds_to() -> None:
    iron, oxygen = photo_atom("Fe", (1.0, 1.0, 1.0)), photo_atom("O", (2.9, 1.0, 1.0))
    editor = PhotoEditor(PhotoScene((iron, oxygen), _SCENE.cell))
    start = editor.polyhedra("Fe")
    assert (start.neighbour, start.shown) == ("O", False)
    assert editor.edits.polyhedra == {}

    editor.style_polyhedra("Fe", shown=True, longest=3.0)
    assert editor.polyhedra("Fe") == replace(start, shown=True, longest=3.0)
    # Another kind of corner starts at its own distance.
    editor.style_polyhedra("Fe", neighbour="Fe")
    style = editor.polyhedra("Fe")
    assert style == replace(editor.default_polyhedra("Fe", "Fe"), neighbour="Fe")
    assert style.longest > start.longest
    editor.undo()
    assert editor.polyhedra("Fe").longest == 3.0


def test_following_from_where_a_value_is_still_makes_a_step() -> None:
    editor = PhotoEditor(_SCENE)
    editor.change(show_cell=False)
    before = editor.edits
    for width in (before.cell_line_pt, 1.0, 2.0):
        editor.follow("width", cell_line_pt=width)
    editor.undo()
    assert editor.edits == before


def test_changing_the_light_does_not_look_for_the_atoms_and_bonds_again() -> None:
    editor = PhotoEditor(_SCENE)
    before = editor.drawing()
    editor.change(lighting=LIGHTING_STYLES["studio"])
    after = editor.drawing()
    assert after.lighting == LIGHTING_STYLES["studio"]
    assert after.atoms is before.atoms
    assert editor.drawing() is after
