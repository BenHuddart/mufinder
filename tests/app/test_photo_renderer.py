"""Real off-screen images of Photo mode scenes, read back pixel by pixel."""

from __future__ import annotations

from dataclasses import replace
import os
import sys

import numpy as np
import pytest
from PySide6.QtGui import QColor, QImage, QPainter

from mufinder.app import photo_renderer
from mufinder.app.photo_renderer import PhotoRenderer
from mufinder.domain.photos import (
    LIGHTING_STYLES,
    PhotoArrow,
    PhotoBond,
    PhotoCamera,
    PhotoDrawing,
    PhotoPolyhedron,
)
from mufinder.science.photo_polyhedra import shape_of
from tests.support.photo_fakes import photo_atom, photo_surface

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


def _ball(x, y, z, color, **kwargs):
    return photo_atom("", (x, y, z), color, 0.5, **kwargs)


def _on_white(image: QImage) -> QImage:
    paper = QImage(image.size(), QImage.Format.Format_RGB32)
    paper.fill(QColor("white"))
    painter = QPainter(paper)
    painter.drawImage(0, 0, image)
    painter.end()
    return paper


def test_atoms_land_where_the_camera_puts_them_on_a_clear_background(renderer) -> None:
    atoms = (_ball(1.0, 3.0, 2.0, _RED), _ball(3.0, 1.0, 2.0, _BLUE, shape="diamond"))
    renderer.set_scene(PhotoDrawing(atoms, (), _CUBE, show_cell=False))

    image = renderer.scene_image(_CAMERA, 100, 100, 2.0)

    assert (image.width(), image.height()) == (100, 100)
    # 1 Å is 20 px, and the page's centre is the cell's: up is towards the first row.
    red, blue = image.pixelColor(30, 30), image.pixelColor(70, 70)
    assert (red.alpha(), blue.alpha()) == (255, 255)
    assert red.red() > 120 > 10 > red.blue()
    assert blue.blue() > 120 > 10 > blue.red()
    for x, y in ((50, 50), (2, 2), (70, 30), (30, 70)):
        assert image.pixelColor(x, y).alpha() == 0


def test_a_translucent_atom_blends_with_the_paper_and_keeps_its_hue(renderer) -> None:
    solid = _ball(1.0, 2.0, 2.0, _RED)
    faint = _ball(3.0, 2.0, 2.0, _RED, opacity=0.25)
    renderer.set_scene(PhotoDrawing((solid, faint), (), _CUBE, show_cell=False))

    image = renderer.scene_image(_CAMERA, 100, 100, 2.0)

    assert image.pixelColor(70, 50).alpha() == pytest.approx(64, abs=3)
    shade = _on_white(image).pixelColor(30, 50)
    expected = [round(0.25 * part + 0.75 * 255) for part in shade.getRgb()[:3]]
    assert _on_white(image).pixelColor(70, 50).getRgb()[:3] == pytest.approx(expected, abs=4)


def test_smoothed_edges_never_take_a_stray_colour(renderer) -> None:
    atoms = (_ball(1.5, 2.0, 2.0, _RED), _ball(2.3, 2.0, 2.5, _RED, opacity=0.26))
    renderer.set_scene(PhotoDrawing(atoms, (), _CUBE, show_cell=False))

    paper = _on_white(renderer.scene_image(_CAMERA, 200, 200, 4.0))

    # Red over white never has less red than green or blue.
    colours = [paper.pixelColor(x, y).getRgb() for x in range(200) for y in range(200)]
    assert all(red >= max(green, blue) - 1 for red, green, blue, _ in colours)
    assert len({colour for colour in colours}) > 10


def test_a_marker_on_top_shows_through_the_atom_in_front_of_it(renderer) -> None:
    front = _ball(2.0, 2.0, 3.5, _RED)
    for on_top, colour in ((True, "blue"), (False, "red")):
        behind = photo_atom("", (2.0, 2.0, 1.0), _BLUE, 0.3, on_top=on_top)
        renderer.set_scene(PhotoDrawing((front, behind), (), _CUBE, show_cell=False))
        image = renderer.scene_image(_CAMERA, 100, 100, 2.0)
        assert getattr(image.pixelColor(50, 50), colour)() > 120
        assert image.pixelColor(58, 50).red() > 120


def test_a_scene_set_again_is_drawn_the_same(renderer) -> None:
    scene = PhotoDrawing((_ball(2.0, 2.0, 2.0, _RED),), (), _CUBE)
    renderer.set_scene(scene)
    first = renderer.scene_image(_CAMERA, 100, 100, 2.0)

    renderer.set_scene(replace(scene, show_cell=False))
    renderer.scene_image(_CAMERA, 100, 100, 2.0)
    renderer.set_scene(scene)

    assert renderer.scene_image(_CAMERA, 100, 100, 2.0) == first


@pytest.mark.parametrize("px_per_mm", [12.0, 48.0])
def test_cell_edges_have_one_width_on_paper_at_every_resolution(renderer, px_per_mm) -> None:
    renderer.set_scene(PhotoDrawing((), (), _CUBE))
    side = round(50 * px_per_mm)

    image = renderer.scene_image(_CAMERA, side, side, px_per_mm)

    covered = sum(image.pixelColor(x, side // 2).alphaF() for x in range(side))
    # Two edges are crossed, each 0.5 pt wide.
    assert covered / px_per_mm / 2 == pytest.approx(0.5 * 25.4 / 72, rel=0.15)


def test_bonds_are_drawn_as_their_styles_say(renderer) -> None:
    atoms = (
        photo_atom("O", (1.0, 2.0, 2.0), _RED, 0.2),
        photo_atom("O", (3.0, 2.0, 2.0), _RED, 0.2),
    )
    scene = PhotoDrawing(atoms, (), _CUBE, show_cell=False)
    renderer.set_scene(scene)
    assert renderer.scene_image(_CAMERA, 100, 100, 2.0).pixelColor(45, 50).alpha() == 0

    bond = PhotoBond(0, 1, 0.3, _RED, _BLUE, 0.5)
    renderer.set_scene(replace(scene, bonds=(bond,)))
    image = renderer.scene_image(_CAMERA, 100, 100, 2.0)

    left, right = image.pixelColor(42, 50), image.pixelColor(58, 50)
    assert left.red() > 150 > 10 > left.blue()
    assert right.blue() > 150 > 10 > right.red()
    assert left.alpha() == pytest.approx(128, abs=4)
    # 0.3 Å is 6 px either side of the axis.
    assert image.pixelColor(42, 45).alpha() > 100
    assert image.pixelColor(42, 42).alpha() == 0


def test_the_cell_has_the_colour_and_width_it_is_given(renderer) -> None:
    renderer.set_scene(PhotoDrawing((), (), _CUBE, cell_line_pt=5.0, cell_color=_BLUE))
    image = renderer.scene_image(_CAMERA, 500, 500, 10.0)

    covered = [x for x in range(250) if image.pixelColor(x, 250).alpha() > 127]
    assert len(covered) == pytest.approx(5.0 * 10.0 * 25.4 / 72, abs=1)
    assert image.pixelColor(covered[len(covered) // 2], 250).getRgb() == (0, 0, 255, 255)


def test_a_glossy_atom_has_a_highlight(renderer) -> None:
    scene = PhotoDrawing((_ball(2.0, 2.0, 2.0, _RED),), (), _CUBE, show_cell=False)
    brightest = []
    for style in ("matt", "glossy"):
        renderer.set_scene(replace(scene, lighting=LIGHTING_STYLES[style]))
        image = renderer.scene_image(_CAMERA, 100, 100, 2.0)
        brightest.append(
            max(image.pixelColor(x, y).green() for x in range(40, 60) for y in range(40, 60))
        )
    assert brightest[0] < 10 < 60 < brightest[1]


def test_the_light_comes_from_its_side_and_moving_it_keeps_the_meshes(
    renderer, monkeypatch
) -> None:
    scene = PhotoDrawing((_ball(2.0, 2.0, 2.0, _RED),), (), _CUBE, show_cell=False)
    renderer.set_scene(scene)
    renderer.scene_image(_CAMERA, 100, 100, 2.0)
    monkeypatch.setattr(renderer, "_add_scene", lambda *_args, **_kwargs: pytest.fail("built"))
    for side in (-1, 1):
        lighting = replace(LIGHTING_STYLES["dramatic"], light=(0.8 * side, 0.0))
        renderer.set_scene(replace(scene, lighting=lighting))
        image = renderer.scene_image(_CAMERA, 100, 100, 2.0)
        assert image.pixelColor(50 + 6 * side, 50).red() > 200
        assert image.pixelColor(50 - 8 * side, 50).red() < 100


def test_the_cell_outline_keeps_its_colour_when_only_the_light_changes(renderer) -> None:
    scene = PhotoDrawing((), (), _CUBE, cell_line_pt=5.0, cell_color=(0.0, 0.0, 1.0))
    for style in ("glossy", "matt"):
        renderer.set_scene(replace(scene, lighting=LIGHTING_STYLES[style]))
        image = renderer.scene_image(_CAMERA, 500, 500, 10.0)
        assert image.pixelColor(50, 250).getRgb() == (0, 0, 255, 255)


def test_contact_shades_are_worked_out_again_only_when_what_is_near_changes(
    renderer, monkeypatch
) -> None:
    worked_out = []
    real = photo_renderer.contact_shades
    monkeypatch.setattr(
        photo_renderer, "contact_shades", lambda *args: worked_out.append(1) or real(*args)
    )
    pair = (_ball(1.4, 2.0, 2.0, _RED), _ball(2.6, 2.0, 2.0, _RED))
    scene = PhotoDrawing(pair, (PhotoBond(0, 1, 0.2, _BLUE, _BLUE, 1.0),), _CUBE)
    renderer.set_scene(scene)
    renderer.scene_image(_CAMERA, 100, 100, 2.0)
    assert len(worked_out) == 2
    recoloured = tuple(replace(atom, color=_BLUE) for atom in pair)
    renderer.set_scene(replace(scene, atoms=recoloured, cell_line_pt=2.0))
    assert len(worked_out) == 2
    renderer.set_scene(replace(scene, atoms=(pair[0], replace(pair[1], radius=0.4))))
    assert len(worked_out) > 2


def test_contact_shading_darkens_an_atom_beside_another_and_a_bond(renderer) -> None:
    pair = (_ball(1.4, 2.0, 2.0, _RED), _ball(2.6, 2.0, 2.0, _RED))
    bond = PhotoBond(0, 1, 0.2, _BLUE, _BLUE, 1.0)
    scene = PhotoDrawing(pair, (bond,), _CUBE, show_cell=False)
    reds = []
    for contact in (0.0, 1.0):
        lighting = replace(LIGHTING_STYLES["matt"], contact=contact)
        renderer.set_scene(replace(scene, lighting=lighting))
        image = renderer.scene_image(_CAMERA, 100, 100, 2.0)
        # The first atom's sides away from the other and towards it.
        reds.append([image.pixelColor(x, 47).red() for x in (30, 46)])
    (away, toward), (away_shaded, toward_shaded) = reds
    assert away_shaded == away
    assert toward_shaded < 0.9 * toward


def test_a_bond_is_darker_by_its_atoms_and_by_one_that_touches_its_side(renderer) -> None:
    ends = tuple(photo_atom("O", (x, 2.0, 2.0), _RED, 0.4) for x in (0.0, 4.0))
    beside = photo_atom("H", (1.0, 1.7, 2.0), _RED, 0.2)
    bond = PhotoBond(0, 1, 0.1, _BLUE, _BLUE, 1.0)
    lighting = replace(LIGHTING_STYLES["matt"], contact=1.0)

    def blues(*atoms):
        scene = PhotoDrawing(atoms, (bond,), _CUBE, show_cell=False, lighting=lighting)
        renderer.set_scene(scene)
        image = renderer.scene_image(_CAMERA, 500, 500, 10.0)
        # 1 Å is 100 px: just off the first atom, a quarter along the bond, and halfway.
        return [image.pixelColor(x, 252).blue() for x in (95, 150, 245)]

    by_atom, quarter, half = blues(*ends)
    assert by_atom < 0.8 * half and quarter > 0.95 * half
    assert blues(*ends, beside)[1] < 0.95 * quarter


def test_a_solid_atom_in_front_of_a_faint_one_has_no_pale_outline(renderer) -> None:
    faint = photo_atom("", (2.0, 2.0, 1.0), _BLUE, 1.5, 0.5)
    solid = photo_atom("", (2.0, 2.0, 3.0), _RED, 0.5)
    renderer.set_scene(PhotoDrawing((solid, faint), (), _CUBE, show_cell=False))
    image = renderer.scene_image(_CAMERA, 100, 100, 2.0)

    # Every pixel within the faint atom, the solid one's edge included, covers the page
    # at least as much as the faint atom does alone.
    alphas = [image.pixelColor(x, y).alpha() for x in range(35, 66) for y in range(35, 66)]
    assert min(alphas) >= 126


@pytest.mark.parametrize("reverse", [False, True])
def test_the_nearer_of_two_faint_atoms_is_blended_over_the_other(renderer, reverse) -> None:
    atoms = (
        photo_atom("", (2.0, 2.0, 1.0), _BLUE, 0.5, 0.5),
        photo_atom("", (2.0, 2.0, 3.0), _RED, 0.5, 0.6),
    )
    renderer.set_scene(PhotoDrawing(atoms[::-1] if reverse else atoms, (), _CUBE, show_cell=False))
    front = renderer.scene_image(_CAMERA, 100, 100, 2.0).pixelColor(50, 50)
    behind = replace(_CAMERA, direction=tuple(-part for part in _CAMERA.direction))
    back = renderer.scene_image(behind, 100, 100, 2.0).pixelColor(50, 50)
    assert front.red() > 1.5 * front.blue()
    assert back.blue() > 1.1 * back.red()


def test_the_triad_turns_with_the_camera(renderer) -> None:
    renderer.set_scene(PhotoDrawing((), (), _CUBE))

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


def test_an_image_too_large_for_a_window_is_the_same_drawn_in_tiles(renderer, monkeypatch) -> None:
    atoms = (
        _ball(1.0, 3.0, 2.0, _RED),
        _ball(2.0, 2.0, 1.0, _BLUE, opacity=0.4),
        _ball(2.9, 1.2, 2.0, _BLUE, on_top=True),
    )
    bond = PhotoBond(0, 1, 0.1, _RED, _BLUE, 0.4)
    renderer.set_scene(PhotoDrawing(atoms, (bond,), _CUBE))
    camera = replace(_CAMERA, direction=(0.0, 0.6, 0.8), up=(0.0, 0.8, -0.6))
    whole = renderer.scene_image(camera, 300, 260, 6.0)

    monkeypatch.setattr(photo_renderer, "_LARGEST_WINDOW_PX", 200)
    monkeypatch.setattr(photo_renderer, "_TILE_PX", 128)
    done = []
    tiled = renderer.scene_image(camera, 300, 260, 6.0, lambda *step: done.append(step))

    assert done == [(step, 9) for step in range(10)]
    assert (tiled.width(), tiled.height()) == (300, 260)
    pixels = [
        np.frombuffer(image.constBits(), np.uint8).reshape(260, 300, 4).astype(int)
        for image in (whole, tiled)
    ]
    assert pixels[0].max() == 255
    # Edges are smoothed at slightly different spots within a pixel.
    difference = np.abs(pixels[0] - pixels[1]).max(axis=2)
    assert (difference > 40).mean() < 0.002


class _Stop(Exception):
    pass


def test_a_tiled_image_can_be_given_up(renderer, monkeypatch) -> None:
    monkeypatch.setattr(photo_renderer, "_LARGEST_WINDOW_PX", 50)
    monkeypatch.setattr(photo_renderer, "_TILE_PX", 50)
    renderer.set_scene(PhotoDrawing((), (), _CUBE))

    def stop(done: int, _of: int) -> None:
        if done == 1:
            raise _Stop

    with pytest.raises(_Stop):
        renderer.scene_image(_CAMERA, 100, 100, 2.0, stop)
    assert not renderer.scene_image(_CAMERA, 40, 40, 2.0).isNull()


def test_a_spin_arrow_has_its_colour_and_a_wider_head(renderer) -> None:
    arrow = PhotoArrow((2, 0.5, 2), (2, 2.5, 2), (2, 3.5, 2), 0.1, 0.3, False, None, 1.0)
    against = replace(arrow, against=True)
    for drawn, up in ((arrow, True), (against, False), (replace(against, color=_BLUE), True)):
        renderer.set_scene(PhotoDrawing((), (), _CUBE, show_cell=False, arrows=(drawn,)))
        image = renderer.scene_image(_CAMERA, 200, 200, 4.0)
        shaft = image.pixelColor(100, 120)
        assert (shaft.blue() > shaft.red()) is up
        widths = [sum(image.pixelColor(x, y).alpha() > 128 for x in range(200)) for y in (120, 77)]
        assert widths[0] == pytest.approx(8, abs=1)
        assert widths[1] > 16


@pytest.mark.parametrize("from_below", [False, True])
def test_a_faint_surface_shows_once_from_either_side(renderer, from_below) -> None:
    camera = replace(_CAMERA, direction=(0.0, 0.0, -1.0)) if from_below else _CAMERA
    scene = PhotoDrawing((), (), _CUBE, show_cell=False, surfaces=(photo_surface(),))
    renderer.set_scene(scene)
    colour = renderer.scene_image(camera, 100, 100, 2.0).pixelColor(50, 50)
    assert colour.alpha() == pytest.approx(128, abs=2)
    assert colour.red() > 150 > 10 > colour.blue()


def test_a_surface_repeats_over_the_boundary_and_is_cut_to_it(renderer) -> None:
    surface = photo_surface(opacity=1.0)
    scene = PhotoDrawing(
        (),
        (),
        _CUBE,
        show_cell=False,
        surfaces=(surface,),
        boundary=((-0.5, 1.25), (0.0, 1.0), (0.0, 1.0)),
    )
    renderer.set_scene(scene)
    image = renderer.scene_image(_CAMERA, 200, 100, 1.0)
    shown = [x for x in range(200) if image.pixelColor(x, 50).alpha() > 128]
    # From -2 Å to 5 Å, at 10 px to the Å about the middle of the cell.
    assert (min(shown), max(shown)) == pytest.approx((60, 129), abs=1)
    # A range above the surface, and one that is a plane, have none of it.
    for along_c in ((0.6, 0.9), (0.0, 0.0)):
        renderer.set_scene(replace(scene, boundary=(*scene.boundary[:2], along_c)))
        assert renderer.scene_image(_CAMERA, 200, 100, 1.0).pixelColor(100, 50).alpha() == 0


def test_edges_keep_their_width_and_leave_corners_without_one_bare(renderer) -> None:
    # The middle corner lies in the square's face, and so on no edge.
    corners = ((1.0, 1.0, 2.0), (3.0, 1.0, 2.0), (3.0, 3.0, 2.0), (1.0, 3.0, 2.0), (2.0, 2.0, 2.0))
    _corners, triangles, edges = shape_of(np.array(corners))
    assert len(edges) == 4
    shape = PhotoPolyhedron("Fe", corners, triangles, edges, _RED, 0.5)
    renderer.set_scene(
        PhotoDrawing((), (), _CUBE, show_cell=False, cell_line_pt=2.0, polyhedra=(shape,))
    )
    for mm_per_ang in (10.0, 20.0, 5.0):
        camera = replace(_CAMERA, mm_per_ang=mm_per_ang)
        image = renderer.scene_image(camera, 200, 200, 4.0)
        middle = image.pixelColor(100, 100)
        assert middle.alpha() == pytest.approx(128, abs=2)
        beside = round(100 - 4.0 * mm_per_ang)
        solid = [x for x in range(200) if image.pixelColor(x, 90).alpha() > 200]
        # 2 pt at 4 px to the mm, on the edge to the left.
        width = sum(abs(x - beside) < 8 for x in solid)
        assert width == pytest.approx(2.8, abs=1.3)


@pytest.mark.parametrize("opacity", [1.0, 0.5])
def test_a_polyhedron_has_flat_faces_and_darker_edges(renderer, opacity) -> None:
    # A square pyramid seen from above its tip, 1 Å to the right of it and left.
    corners = ((1.0, 1.0, 1.0), (3.0, 1.0, 1.0), (3.0, 3.0, 1.0), (1.0, 3.0, 1.0), (2.0, 2.0, 2.0))
    _corners, triangles, edges = shape_of(np.array(corners))
    shape = PhotoPolyhedron("Fe", corners, triangles, edges, _RED, opacity)
    drawn = PhotoDrawing((), (), _CUBE, show_cell=False, cell_line_pt=2.0, polyhedra=(shape,))
    renderer.set_scene(drawn)
    image = renderer.scene_image(_CAMERA, 200, 200, 4.0)

    faces = [image.pixelColor(*place) for place in ((70, 100), (70, 90), (100, 125), (92, 126))]
    assert {round(face.alphaF(), 1) for face in faces} == {opacity}
    # One shade over each face, though the light falls on them differently.
    assert faces[0] == faces[1] and faces[2] == faces[3]
    edge = image.pixelColor(80, 80)
    assert edge.alpha() == 255
    assert 100 < edge.red() < faces[0].red()
    assert image.pixelColor(50, 100).alpha() == 0

    renderer.set_scene(replace(drawn, polyhedra=(replace(shape, edges=()),)))
    assert round(renderer.scene_image(_CAMERA, 200, 200, 4.0).pixelColor(80, 80).alphaF(), 1) == (
        opacity
    )
