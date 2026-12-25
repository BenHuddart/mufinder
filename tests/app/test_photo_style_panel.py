"""The Photo mode style panel on its own: what it shows and what it changes."""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QColorDialog

from mufinder.app.photo_style_panel import PhotoStylePanel
from mufinder.domain.photos import LIGHTING_STYLES, AtomStyle, BondStyle, PhotoScene, pair_of
from mufinder.services.photo_editing import PhotoEditor
from tests.support.photo_fakes import photo_atom

_CELL = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))
_FE = photo_atom("Fe", (1.0, 1.0, 1.0))
_O1, _O2 = photo_atom("O", (2.9, 1.0, 1.0)), photo_atom("O", (1.0, 2.9, 1.0))


@pytest.fixture
def panel(qapp):
    editor = PhotoEditor(PhotoScene((_FE, _O1, _O2), _CELL, show_bonds=True))
    panel = PhotoStylePanel(editor)
    panel.edited.connect(panel.refresh)
    panel.show()
    yield panel
    panel.close()


def _type(field, text: str) -> None:
    field.selectAll()
    QTest.keyClicks(field, text)
    QTest.keyClick(field, Qt.Key.Key_Return)


def _choose(combo, data) -> None:
    combo.setCurrentIndex(combo.findData(data))
    combo.activated.emit(combo.currentIndex())


def test_a_species_or_the_selected_atoms_take_what_is_typed(panel) -> None:
    edits = lambda: panel._editor.edits  # noqa: E731
    _choose(panel.atoms, "O")
    _type(panel.atom_radius, "0.7")
    _type(panel.atom_opacity, "40")
    assert edits().groups == {"O": AtomStyle(radius=0.7, opacity=0.4)}

    panel.set_selection(frozenset({_O1.key}), frozenset())
    assert panel.atoms.currentText() == "Selected atoms (1)"
    assert panel.atom_radius.text() == "0.7"
    _type(panel.atom_radius, "0.9")
    assert edits().atoms == {_O1.key: AtomStyle(radius=0.9)}
    panel.atom_default.click()
    assert edits().atoms == {}
    assert panel.atom_radius.text() == "0.7"

    # Leaving a field without typing in it is no change.
    before = edits()
    panel.atom_radius.editingFinished.emit()
    assert edits() is before


def test_colours_come_from_the_colour_dialog_and_cancelling_keeps_them(panel, monkeypatch) -> None:
    answers = [QColor(), QColor(0, 0, 255), QColor(0, 0, 255)]
    monkeypatch.setattr(QColorDialog, "getColor", lambda *_args: answers.pop(0))
    _choose(panel.atoms, "Fe")
    panel.atom_colour.click()
    assert panel._editor.edits.groups == {}
    panel.atom_colour.click()
    panel.cell_colour.click()
    assert panel._editor.edits.groups == {"Fe": AtomStyle(color=(0.0, 0.0, 1.0))}
    assert panel._editor.edits.cell_color == (0.0, 0.0, 1.0)


def test_bond_controls_follow_and_set_the_pairs_style(panel) -> None:
    assert panel.bonds.currentItem().text() == "Fe–O"
    assert not panel.bond_colour.isEnabled()
    assert not panel.bond_longest.isEnabled()

    panel.bond_split.click()
    panel.bond_auto.click()
    _type(panel.bond_longest, "1.5")
    _type(panel.bond_radius, "0.2")
    style = BondStyle(radius=0.2, color=_FE.color, longest=1.5)
    assert panel._editor.edits.bonds == {("Fe", "O"): style}
    assert panel._editor.drawing().bonds == ()

    panel.bond_default.click()
    assert panel._editor.edits.bonds == {}
    assert panel.bond_auto.isChecked()


def test_ticks_show_and_hide_the_bonds_of_each_pair(panel) -> None:
    editor, bonds = panel._editor, panel.bonds
    rows = {bonds.item(row).text(): bonds.item(row) for row in range(bonds.count())}
    ticked = lambda: {  # noqa: E731
        text for text, item in rows.items() if item.checkState() == Qt.CheckState.Checked
    }
    assert ticked() == set(rows) == {"Fe–O", "Fe–Fe", "O–O"}

    # A tick is of its own row, whichever pair is chosen, and leaves the choice alone.
    bonds.setCurrentItem(rows["O–O"])
    rows["Fe–O"].setCheckState(Qt.CheckState.Unchecked)
    assert editor.edits.bonds == {("Fe", "O"): BondStyle(shown=False)}
    assert editor.drawing().bonds == ()
    assert bonds.currentItem() is rows["O–O"]
    assert not panel.bond_default.isEnabled()

    editor.undo()
    panel.refresh()
    assert ticked() == set(rows)
    editor.redo()
    panel.refresh()
    assert ticked() == {"Fe–Fe", "O–O"}

    # Selecting a bond in the figure chooses its pair.
    panel.set_selection(frozenset(), frozenset({pair_of(_FE.key, _O1.key)}))
    assert bonds.currentItem() is rows["Fe–O"]
    panel.bond_default.click()
    assert ticked() == set(rows)
    assert editor.edits.bonds == {}

    assert panel.bonds_note.isHidden()
    editor.change(show_bonds=False)
    panel.refresh()
    assert not panel.bonds_note.isHidden()


def test_hidden_atoms_and_bonds_are_listed_and_shown_again(panel) -> None:
    assert not panel.hide_button.isEnabled()
    panel.set_selection(frozenset({_O2.key}), frozenset({pair_of(_FE.key, _O1.key)}))
    assert panel.selection_label.text() == "1 atom and 1 bond selected"
    panel.hide_button.click()

    texts = [panel.hidden.item(row).text() for row in range(panel.hidden.count())]
    assert texts == [str(_O2.key), f"{_FE.key} – {_O1.key}"]
    assert not panel.show_button.isEnabled()
    panel.hidden.item(1).setSelected(True)
    panel.show_button.click()
    assert panel._editor.edits.hidden_bonds == frozenset()
    assert panel._editor.edits.hidden_atoms == {_O2.key}
    panel.show_all.click()
    assert panel._editor.edits.hidden_atoms == frozenset()


def test_the_cell_and_lighting_are_set_for_the_whole_figure(panel) -> None:
    _type(panel.cell_width, "1.25")
    _choose(panel.lighting.style_choice, "studio")
    assert panel._editor.edits.cell_line_pt == 1.25
    assert panel._editor.edits.lighting == LIGHTING_STYLES["studio"]


def test_a_cell_with_no_atoms_has_nothing_to_style(qapp) -> None:
    panel = PhotoStylePanel(PhotoEditor(PhotoScene((), _CELL)))
    assert not any(c.isEnabled() for c in (panel.atoms, panel.atom_radius, panel.bonds))


def test_the_boundary_takes_the_range_typed_or_says_why_not(panel) -> None:
    low, high = panel.ranges[0]
    _type(high, "2")
    assert panel._editor.edits.boundary == ((0.0, 2.0), (0.0, 1.0), (0.0, 1.0))
    assert panel.atoms.currentText() == "Fe (2)"
    _type(low, "2.5")
    assert (low.text(), high.text()) == ("2.5", "4.5")
    assert panel.boundary_note.isHidden()

    for low, high in panel.ranges:
        _type(low, "-10")
        _type(high, "10")
    assert "The boundary can hold 10,000 at most." in panel.boundary_note.text()
    assert high.text() != "10"


def test_the_note_names_what_has_no_molecule_to_complete(qapp) -> None:
    # Po on a simple cubic lattice bonds to its own images without end.
    scene = PhotoScene(
        (photo_atom("Po", (0.0, 0.0, 0.0)),), ((3.0, 0, 0), (0, 3.0, 0), (0, 0, 3.0))
    )
    panel = PhotoStylePanel(PhotoEditor(scene))
    panel.edited.connect(panel.refresh)
    assert panel.boundary_note.isHidden()
    _choose(panel.across, "molecules")
    assert panel._editor.edits.across == "molecules"
    assert "Po" in panel.boundary_note.text()
    assert not panel.boundary_note.isHidden()


def test_undistorted_positions_have_controls_only_where_there_are_any(panel) -> None:
    assert not panel.undistorted.isVisible()

    before = photo_atom("O", (2.5, 1.0, 1.0), undistorted=True, partner=_O1.key.name, moved=0.4)
    editor = PhotoEditor(PhotoScene((_FE, _O1, before), _CELL))
    panel = PhotoStylePanel(editor)
    panel.edited.connect(panel.refresh)
    panel.show()
    try:
        assert panel.undistorted.isVisible()
        assert panel.undistorted_percent.text() == "26%"
        assert [panel.atoms.itemText(row) for row in range(panel.atoms.count())] == [
            "Fe (1)",
            "O (1)",
            "O, undistorted (1)",
        ]

        # A drag is one step, however many values it passes through.
        slider = panel.undistorted_opacity
        for drag in ((30, 40, 50), (60, 70)):
            slider.setSliderDown(True)
            for value in drag:
                slider.setValue(value)
            slider.setSliderDown(False)
        assert editor.edits.undistorted_opacity == 0.7
        assert panel.undistorted_percent.text() == "70%"
        editor.undo()
        assert editor.edits.undistorted_opacity == 0.5
        editor.undo()
        assert not editor.can_undo()
        # Undone in the middle of a drag, what is left of it is a step of its own.
        slider.setSliderDown(True)
        slider.setValue(30)
        editor.undo()
        slider.setValue(35)
        slider.setSliderDown(False)
        editor.undo()
        assert editor.edits.undistorted_opacity == 0.26
        panel.refresh()
        # So is an arrow key held down.
        for repeat in (False, True, True):
            QApplication.sendEvent(
                slider,
                QKeyEvent(
                    QKeyEvent.Type.KeyPress,
                    Qt.Key.Key_Right,
                    Qt.KeyboardModifier.NoModifier,
                    autorep=repeat,
                ),
            )
        assert editor.edits.undistorted_opacity == 0.29
        editor.undo()
        assert editor.edits.undistorted_opacity == 0.26
        assert not editor.can_undo()
        panel.refresh()

        _type(panel.least_move, "0.5")
        assert editor.edits.least_move == 0.5
        assert panel.atoms.itemText(2) == "O, undistorted (0)"
        panel.show_undistorted.click()
        assert not editor.edits.show_undistorted
        assert not slider.isEnabled() and not panel.least_move.isEnabled()
    finally:
        panel.close()
