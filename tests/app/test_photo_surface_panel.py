"""The isosurfaces' tab on its own: what it shows and what it changes."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QColorDialog

from mufinder.app.photo_surface_panel import PhotoSurfacePanel
from mufinder.domain.photos import PhotoScene, SurfaceStyle
from mufinder.services.photo_editing import PhotoEditor
from tests.support.photo_fakes import photo_surface

_CELL = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))


def test_each_surface_is_styled_by_itself(qapp, monkeypatch) -> None:
    scene = PhotoScene((), _CELL, surfaces=(photo_surface("one"), photo_surface("two")))
    panel = PhotoSurfacePanel(PhotoEditor(scene))
    panel.edited.connect(panel.refresh)
    panel.show()
    styles = lambda: panel._editor.edits.surfaces  # noqa: E731
    panel.surfaces.setCurrentIndex(1)
    panel.surfaces.activated.emit(1)
    assert panel.opacity.text() == "50"
    panel.opacity.selectAll()
    QTest.keyClicks(panel.opacity, "80")
    QTest.keyClick(panel.opacity, Qt.Key.Key_Return)
    monkeypatch.setattr(QColorDialog, "getColor", lambda *_args: QColor("#0000ff"))
    panel.colour.click()
    assert styles() == {1: SurfaceStyle(color=(0.0, 0.0, 1.0), opacity=0.8)}
    panel.shown.click()
    assert [surface.name for surface in panel._editor.drawing().surfaces] == ["one"]
    assert not panel.opacity.isEnabled()
    panel.default.click()
    assert styles() == {}
    assert panel.shown.isChecked()
    panel.close()


def test_a_figure_without_surfaces_has_an_empty_tab(qapp) -> None:
    panel = PhotoSurfacePanel(PhotoEditor(PhotoScene((), _CELL)))
    assert panel.surfaces.count() == 0
