"""Editing a Photo mode figure: styles, hiding, undo and redo."""

from __future__ import annotations

from mufinder.domain.photos import AtomStyle, BondStyle, PhotoScene
from mufinder.services.photo_editing import PhotoEditor
from tests.support.photo_fakes import photo_atom

_FE = photo_atom("Fe", (0.0, 0.0, 0.0))
_O1, _O2 = photo_atom("O", (1.9, 0.0, 0.0)), photo_atom("O", (0.0, 1.9, 0.0))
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
    editor.change(glossy=True)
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
