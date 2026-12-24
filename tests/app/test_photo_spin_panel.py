"""The spin arrows' tab on its own: what it shows and what it changes."""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QColorDialog

from mufinder.app.photo_spin_panel import PhotoSpinPanel
from mufinder.domain.photos import PhotoScene, SpinStyle
from mufinder.services.photo_editing import PhotoEditor
from tests.support.photo_fakes import photo_atom

_CELL = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))


@pytest.fixture
def panel(qapp):
    atoms = (
        photo_atom("Fe", (1.0, 1.0, 1.0), radius=1.0, spin=(0.0, 0.0, 2.0)),
        photo_atom("O", (3.0, 1.0, 1.0), spin=(0.0, 0.0, 0.1)),
        photo_atom("Si", (3.0, 3.0, 1.0)),
    )
    panel = PhotoSpinPanel(PhotoEditor(PhotoScene(atoms, _CELL)))
    panel.edited.connect(panel.refresh)
    panel.show()
    yield panel
    panel.close()


def _type(field, text: str) -> None:
    field.selectAll()
    QTest.keyClicks(field, text)
    QTest.keyClick(field, Qt.Key.Key_Return)


def test_arrows_are_styled_and_the_style_cleared(panel, monkeypatch) -> None:
    style = lambda: panel._editor.edits.spins  # noqa: E731
    assert panel.length.text() == "1.7"
    assert not panel.default.isEnabled()
    _type(panel.length, "0.8")
    _type(panel.radius, "0.15")
    monkeypatch.setattr(QColorDialog, "getColor", lambda *_args: QColor("#ff0000"))
    panel.colour.click()
    panel.split.click()
    assert style() == SpinStyle(0.8, 0.15, split=False, color=(1.0, 0.0, 0.0))
    assert not panel.against_colour.isEnabled()
    panel.default.click()
    assert style() == SpinStyle()
    assert panel.length.text() == "1.7"


def test_a_kind_without_a_tick_has_no_arrows(panel) -> None:
    assert [panel.groups.item(row).text() for row in range(panel.groups.count())] == ["Fe", "O"]
    panel.groups.item(1).setCheckState(Qt.CheckState.Unchecked)
    assert len(panel._editor.drawing().arrows) == 1
    panel._editor.undo()
    panel.refresh()
    assert panel.groups.item(1).checkState() == Qt.CheckState.Checked
    panel.show_spins.click()
    assert panel._editor.drawing().arrows == ()
    assert not panel.groups.isEnabled() and not panel.length.isEnabled()
