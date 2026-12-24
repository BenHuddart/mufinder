"""The Photo mode window's controls and its PNG export."""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from mufinder.app import photo_mode_dialog
from mufinder.app.photo_mode_dialog import PhotoModeDialog
from mufinder.domain.photos import PhotoAtom, PhotoScene
from mufinder.science.photo_scene import looking_from
from tests.support.photo_fakes import FakePhotoRenderer

_SCENE = PhotoScene(
    (PhotoAtom("Fe", (2.0, 2.0, 2.0), (1.0, 0.0, 0.0), 0.5),),
    ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 6.0)),
    show_bonds=True,
)


@pytest.fixture
def dialog(qapp, monkeypatch):
    monkeypatch.setattr(photo_mode_dialog, "PhotoRenderer", FakePhotoRenderer)
    dialog = PhotoModeDialog(_SCENE, looking_from((1.0, 0.5, 0.4), (0.0, 0.0, 1.0)))
    dialog.show()
    qapp.processEvents()
    yield dialog
    dialog.close()


def _type(field, text: str) -> None:
    field.selectAll()
    QTest.keyClicks(field, text)
    QTest.keyClick(field, Qt.Key.Key_Return)


def test_the_toggles_start_as_the_viewer_had_them_and_change_the_figure(dialog) -> None:
    renderer = dialog._held_viewers[0]
    assert [toggle.isChecked() for toggle in (dialog._cell, dialog._bonds, dialog._axes)] == [
        True,
        True,
        True,
    ]

    dialog._bonds.click()
    dialog._cell.click()
    assert (renderer.scenes[-1].show_cell, renderer.scenes[-1].show_bonds) == (False, False)
    dialog._axes.click()
    assert not dialog._canvas._triad.isVisible()


def test_the_view_buttons_look_along_the_lattice_and_reset_returns(dialog) -> None:
    opened = dialog._canvas.camera
    for button, direction in zip(dialog._views, ((1, 0, 0), (0, 1, 0), (0, 0, 1)), strict=True):
        button.click()
        assert dialog._canvas.camera.direction == pytest.approx(direction)

    dialog._reset.click()
    assert dialog._canvas.camera == opened


def test_the_page_and_axes_take_the_sizes_typed(dialog) -> None:
    _type(dialog._width, "178")
    _type(dialog._height, "90.5")
    _type(dialog._axes_size, "25")
    assert dialog._canvas.page_mm() == (178.0, 90.5)
    assert dialog._canvas.triad_side_mm() == 25.0
    # Enter set the sizes and pressed nothing.
    assert dialog.isVisible()

    dialog._canvas.set_triad_side_mm(12.0)
    assert dialog._axes_size.text() == "12"
    # A blank field goes back to the size in use, however it was set.
    for field, size in ((dialog._axes_size, "12"), (dialog._height, "90.5")):
        field.clear()
        QTest.keyClick(field, Qt.Key.Key_Return)
        assert field.text() == size


def test_the_page_zoom_buttons_show_the_zoom(dialog) -> None:
    dialog._actual_size.click()
    assert dialog._zoom_label.text() == "100%"
    dialog._zoom_in.click()
    assert dialog._zoom_label.text() == "125%"
    dialog._zoom_out.click()
    assert dialog._zoom_label.text() == "100%"


def test_export_writes_a_transparent_png_at_600_dpi(dialog, monkeypatch, tmp_path) -> None:
    target = tmp_path / "sites"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: (str(target), ""))
    reports = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args: reports.append(args[2]))

    dialog._export.click()

    image = QImage(str(tmp_path / "sites.png"))
    assert (image.width(), image.height()) == (2031, 1654)
    assert image.dotsPerMeterX() == pytest.approx(600 / 0.0254, abs=1)
    assert image.pixelColor(2020, 10).alpha() == 0
    assert "sites.png" in reports[0]


def test_an_export_that_cannot_be_written_says_so(dialog, monkeypatch, tmp_path) -> None:
    target = tmp_path / "folder.png"
    target.mkdir()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: (str(target), ""))
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]))

    dialog._export.click()

    assert warnings and "folder.png" in warnings[0]


def test_closing_releases_the_renderer(dialog) -> None:
    dialog._close.click()
    assert dialog._held_viewers[0].shut_down
