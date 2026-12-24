"""Real off-screen images of Photo mode scenes, read back pixel by pixel."""

from __future__ import annotations

from dataclasses import replace
import os
import sys

import pytest
from PySide6.QtGui import QColor, QImage, QPainter

from mufinder.app.photo_renderer import PhotoRenderer
from mufinder.domain.photos import PhotoAtom, PhotoCamera, PhotoScene

# VTK crashes the process when it draws without OpenGL, as on CI's Windows runners.
pytestmark = pytest.mark.skipif(
    sys.platform == "win32" and "CI" in os.environ,
    reason="CI's Windows runners have no OpenGL",
)

_CUBE = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))
#: Looking down z at the middle of the cell, 10 mm to the Å.
_CAMERA = PhotoCamera((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (2.0, 2.0, 2.0), 10.0)
_RED = (1.0, 0.0, 0.0)
_BLUE = (0.0, 0.0, 1.0)


@pytest.fixture
def renderer(qapp):
    renderer = PhotoRenderer()
    yield renderer
    renderer.shutdown()


def _ball(x, y, z, color, **kwargs) -> PhotoAtom:
    return PhotoAtom("", (x, y, z), color, 0.5, **kwargs)


def _on_white(image: QImage) -> QImage:
    paper = QImage(image.size(), QImage.Format.Format_RGB32)
    paper.fill(QColor("white"))
    painter = QPainter(paper)
    painter.drawImage(0, 0, image)
    painter.end()
    return paper


def test_atoms_land_where_the_camera_puts_them_on_a_clear_background(renderer) -> None:
    atoms = (_ball(1.0, 3.0, 2.0, _RED), _ball(3.0, 1.0, 2.0, _BLUE, shape="diamond"))
    renderer.set_scene(PhotoScene(atoms, _CUBE, show_cell=False))

    image = renderer.scene_image(_CAMERA, 100, 100, 2.0)

    assert (image.width(), image.height()) == (100, 100)
    # 1 Å is 20 px, and the page's centre is the cell's: up is towards the first row.
    red, blue = image.pixelColor(30, 30), image.pixelColor(70, 70)
    assert (red.alpha(), blue.alpha()) == (255, 255)
    assert red.red() > 150 > 10 > red.blue()
    assert blue.blue() > 150 > 10 > blue.red()
    for x, y in ((50, 50), (2, 2), (70, 30), (30, 70)):
        assert image.pixelColor(x, y).alpha() == 0


def test_a_translucent_atom_blends_with_the_paper_and_keeps_its_hue(renderer) -> None:
    solid = _ball(1.0, 2.0, 2.0, _RED)
    faint = _ball(3.0, 2.0, 2.0, _RED, opacity=0.25)
    renderer.set_scene(PhotoScene((solid, faint), _CUBE, show_cell=False))

    image = renderer.scene_image(_CAMERA, 100, 100, 2.0)

    assert image.pixelColor(70, 50).alpha() == pytest.approx(64, abs=3)
    shade = _on_white(image).pixelColor(30, 50)
    expected = [round(0.25 * part + 0.75 * 255) for part in shade.getRgb()[:3]]
    assert _on_white(image).pixelColor(70, 50).getRgb()[:3] == pytest.approx(expected, abs=4)


def test_smoothed_edges_never_take_a_stray_colour(renderer) -> None:
    atoms = (_ball(1.5, 2.0, 2.0, _RED), _ball(2.3, 2.0, 2.5, _RED, opacity=0.26))
    renderer.set_scene(PhotoScene(atoms, _CUBE, show_cell=False))

    paper = _on_white(renderer.scene_image(_CAMERA, 200, 200, 4.0))

    # Red over white never has less red than green or blue.
    colours = [paper.pixelColor(x, y).getRgb() for x in range(200) for y in range(200)]
    assert all(red >= max(green, blue) - 1 for red, green, blue, _ in colours)
    assert len({colour for colour in colours}) > 10


def test_a_marker_on_top_shows_through_the_atom_in_front_of_it(renderer) -> None:
    front = _ball(2.0, 2.0, 3.5, _RED)
    for on_top, colour in ((True, "blue"), (False, "red")):
        behind = PhotoAtom("", (2.0, 2.0, 1.0), _BLUE, 0.3, on_top=on_top)
        renderer.set_scene(PhotoScene((front, behind), _CUBE, show_cell=False))
        image = renderer.scene_image(_CAMERA, 100, 100, 2.0)
        assert getattr(image.pixelColor(50, 50), colour)() > 150
        assert image.pixelColor(58, 50).red() > 150


def test_a_scene_set_again_is_drawn_the_same(renderer) -> None:
    scene = PhotoScene((_ball(2.0, 2.0, 2.0, _RED),), _CUBE)
    renderer.set_scene(scene)
    first = renderer.scene_image(_CAMERA, 100, 100, 2.0)

    renderer.set_scene(replace(scene, show_cell=False))
    renderer.scene_image(_CAMERA, 100, 100, 2.0)
    renderer.set_scene(scene)

    assert renderer.scene_image(_CAMERA, 100, 100, 2.0) == first


@pytest.mark.parametrize("px_per_mm", [12.0, 48.0])
def test_cell_edges_have_one_width_on_paper_at_every_resolution(renderer, px_per_mm) -> None:
    renderer.set_scene(PhotoScene((), _CUBE))
    side = round(50 * px_per_mm)

    image = renderer.scene_image(_CAMERA, side, side, px_per_mm)

    covered = sum(image.pixelColor(x, side // 2).alphaF() for x in range(side))
    # Two edges are crossed, each 0.5 pt wide.
    assert covered / px_per_mm / 2 == pytest.approx(0.5 * 25.4 / 72, rel=0.15)


def test_bonds_and_the_cell_show_only_when_asked_for(renderer) -> None:
    oxygen = PhotoAtom("O", (1.4, 2.0, 2.0), _RED, 0.2)
    scene = PhotoScene((oxygen, PhotoAtom("O", (2.6, 2.0, 2.0), _RED, 0.2)), _CUBE, show_cell=False)
    renderer.set_scene(scene)
    assert renderer.scene_image(_CAMERA, 100, 100, 2.0).pixelColor(50, 50).alpha() == 0

    renderer.set_scene(PhotoScene(scene.atoms, _CUBE, show_cell=False, show_bonds=True))
    assert renderer.scene_image(_CAMERA, 100, 100, 2.0).pixelColor(50, 50).alpha() == 255


def test_the_triad_turns_with_the_camera(renderer) -> None:
    renderer.set_scene(PhotoScene((), _CUBE))

    image = renderer.triad_image(_CAMERA, 100)
    places = renderer.triad_letter_places(_CAMERA)

    # a points right and b up, and c, towards the reader, stays in the middle.
    assert places[0] == pytest.approx([places[1][1], 0.0])
    assert places[1] == pytest.approx([0.0, 0.836], abs=0.01)
    assert places[2] == pytest.approx([0.0, 0.0])
    a, b = image.pixelColor(68, 50), image.pixelColor(50, 32)
    assert a.red() > a.green()
    assert b.green() > b.red()
    assert image.pixelColor(20, 50).alpha() == 0
