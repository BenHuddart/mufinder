"""The polyhedra's tab on its own: what it shows and what it changes."""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QColorDialog

from mufinder.app.photo_polyhedra_panel import PhotoPolyhedraPanel
from mufinder.domain.photos import AtomKey, PhotoScene, PolyhedraStyle
from mufinder.services.photo_editing import PhotoEditor
from tests.support.photo_fakes import photo_atom

_CELL = ((3.8, 0.0, 0.0), (0.0, 3.8, 0.0), (0.0, 0.0, 3.8))


@pytest.fixture
def panel(qapp):
    oxygens = [(1.9, 0.0, 0.0), (0.0, 1.9, 0.0), (0.0, 0.0, 1.9)]
    atoms = (
        photo_atom("Ti", (0.0, 0.0, 0.0)),
        *(photo_atom("O", place, key=AtomKey(f"#{n} O")) for n, place in enumerate(oxygens, 2)),
    )
    panel = PhotoPolyhedraPanel(PhotoEditor(PhotoScene(atoms, _CELL)))
    panel.edited.connect(panel.refresh)
    panel.show()
    yield panel
    panel.close()


def _type(field, text: str) -> None:
    field.selectAll()
    QTest.keyClicks(field, text)
    QTest.keyClick(field, Qt.Key.Key_Return)


def _choose(combo, text: str) -> None:
    combo.setCurrentIndex(combo.findText(text))
    combo.activated.emit(combo.currentIndex())


def test_polyhedra_show_out_to_the_atoms_bonded_and_take_a_style(panel, monkeypatch) -> None:
    style = lambda: panel._editor.edits.polyhedra["Ti"]  # noqa: E731
    assert panel.neighbours.currentText() == "O"
    assert not panel.neighbours.isEnabled() and not panel.default.isEnabled()
    panel.shown.click()
    start = style()
    assert (start.neighbour, start.shown) == ("O", True)
    assert panel.note.text() == "8 polyhedra in the figure."

    _type(panel.opacity, "80")
    panel.edges.click()
    panel.like_atom.click()
    assert style().color == panel._editor.scene.atoms[0].color
    monkeypatch.setattr(QColorDialog, "getColor", lambda *_args: QColor("#0000ff"))
    panel.colour.click()
    _type(panel.longest, "2.5")
    assert style() == PolyhedraStyle("O", 2.5, color=(0.0, 0.0, 1.0), opacity=0.8, edges=False)
    panel.default.click()
    assert style() == start
    assert not panel.default.isEnabled()


def test_the_tab_says_when_a_choice_makes_no_polyhedra(panel) -> None:
    panel.shown.click()
    _type(panel.longest, "1.5")
    assert panel.note.text() == (
        "No Ti in the figure has three or more O atoms, not in a line, within 1.5 Å."
    )
    _choose(panel.centres, "O")
    assert not panel.shown.isChecked()
    assert panel.note.text() == ""
    _choose(panel.centres, "Ti")
    assert panel.shown.isChecked()
    _choose(panel.neighbours, "Ti")
    assert panel._editor.edits.polyhedra["Ti"].neighbour == "Ti"


def test_a_figure_of_markers_alone_has_an_empty_tab(qapp) -> None:
    marker = photo_atom("", (1.0, 1.0, 1.0), group="Marker 1")
    panel = PhotoPolyhedraPanel(PhotoEditor(PhotoScene((marker,), _CELL)))
    assert panel.centres.count() == 0
