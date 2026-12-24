"""The Photo mode page: its mouse controls, its two zooms and the image it exports."""

from __future__ import annotations

from dataclasses import replace

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QImage, QPainter, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from mufinder.app.photo_canvas import PhotoCanvas
from mufinder.domain.photos import (
    DrawnLabel,
    DrawnNotes,
    LegendEntry,
    PhotoBond,
    PhotoCamera,
    PhotoDrawing,
    pair_of,
)
from tests.support.photo_fakes import FakePhotoRenderer, photo_atom

_FE = photo_atom("Fe", (2.0, 2.0, 2.0))
_SCENE = PhotoDrawing(
    (_FE,),
    (),
    ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0)),
)
_CAMERA = PhotoCamera((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0), 1.0)


@pytest.fixture
def renderer() -> FakePhotoRenderer:
    return FakePhotoRenderer()


@pytest.fixture
def canvas(qapp, renderer):
    canvas = PhotoCanvas(renderer, _SCENE, _CAMERA, (80.0, 60.0))
    canvas.resize(700, 560)
    canvas.show()
    qapp.processEvents()
    yield canvas
    canvas.close()


def _drag(canvas: PhotoCanvas, button: Qt.MouseButton, start: QPoint, by: QPoint) -> None:
    view = canvas.viewport()
    QTest.mousePress(view, button, pos=start)
    QTest.mouseMove(view, start + by / 2)
    QTest.mouseMove(view, start + by)
    QTest.mouseRelease(view, button, pos=start + by)


def _scroll(canvas: PhotoCanvas, at: QPoint, units: int, modifiers=None) -> None:
    QApplication.sendEvent(
        canvas.viewport(),
        QWheelEvent(
            QPointF(at),
            QPointF(canvas.viewport().mapToGlobal(at)),
            QPoint(),
            QPoint(0, units),
            Qt.MouseButton.NoButton,
            modifiers or Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        ),
    )


def _middle(canvas: PhotoCanvas) -> QPoint:
    return canvas.mapFromScene(canvas.page_rect().center())


def test_the_page_opens_whole_with_the_structure_fitted(canvas) -> None:
    shown = canvas.mapToScene(canvas.viewport().rect()).boundingRect()

    assert shown.contains(canvas.page_rect())
    # The cell is 4 Å tall on a page 60 mm tall.
    assert canvas.camera.mm_per_ang == pytest.approx(0.92 * 60.0 / 4.0)


def test_the_mouse_turns_and_moves_the_structure(canvas) -> None:
    before = canvas.camera

    _drag(canvas, Qt.MouseButton.RightButton, _middle(canvas), QPoint(40, 0))
    turned = canvas.camera
    assert turned.direction[0] < 0.0
    assert turned.direction[1] == pytest.approx(0.0)
    assert (turned.focus, turned.mm_per_ang) == (before.focus, before.mm_per_ang)

    canvas.set_camera(before)
    _drag(canvas, Qt.MouseButton.MiddleButton, _middle(canvas), QPoint(40, 0))
    moved_mm = 40 / canvas.transform().m11()
    assert canvas.camera.focus[0] == pytest.approx(before.focus[0] - moved_mm / before.mm_per_ang)
    assert canvas.camera.direction == before.direction


def test_scrolling_sizes_the_structure_and_ctrl_scrolling_only_the_view(canvas) -> None:
    camera, page_zoom = canvas.camera, canvas.page_zoom()

    _scroll(canvas, _middle(canvas), 120)
    assert canvas.camera.mm_per_ang == pytest.approx(1.1 * camera.mm_per_ang)
    assert canvas.page_zoom() == pytest.approx(page_zoom)

    camera = canvas.camera
    exported = canvas.figure_image(100)
    under = canvas.mapToScene(QPoint(200, 200))
    _scroll(canvas, QPoint(200, 200), 480, Qt.KeyboardModifier.ControlModifier)
    assert canvas.camera == camera
    assert canvas.page_zoom() == pytest.approx(1.1**4 * page_zoom)
    now_under = canvas.mapToScene(QPoint(200, 200))
    assert (now_under - under).manhattanLength() < 2 / canvas.transform().m11()
    assert canvas.figure_image(100) == exported


def test_a_new_page_zoom_draws_the_structure_again_once(canvas, renderer) -> None:
    drawn = len(renderer.scene_images)

    for _ in range(4):
        canvas.zoom_page_in()
        QApplication.processEvents()
    assert len(renderer.scene_images) == drawn

    QTest.qWait(200)
    assert len(renderer.scene_images) == drawn + 1
    assert renderer.scene_images[-1][3] == pytest.approx(
        canvas.transform().m11() * canvas.devicePixelRatioF()
    )


def test_actual_size_and_fit_page(canvas) -> None:
    canvas.set_page_zoom(1.0)
    assert canvas.page_zoom() == pytest.approx(1.0)
    # A page someone has zoomed stays at its size when the window does not.
    canvas.resize(500, 400)
    assert canvas.page_zoom() == pytest.approx(1.0)

    canvas.fit_page()
    fitted = canvas.page_zoom()
    canvas.resize(700, 560)
    assert canvas.page_zoom() > fitted


def test_the_triad_is_dragged_and_resized_and_stays_on_the_page(canvas) -> None:
    triad = canvas._triad
    side = canvas.triad_side_mm()
    centre = canvas.mapFromScene(triad.pos() + QPointF(side / 2, side / 2))
    camera = canvas.camera

    start = triad.pos()
    _drag(canvas, Qt.MouseButton.LeftButton, centre, QPoint(60, -40))
    moved = triad.pos() - start
    scale = canvas.transform().m11()
    assert (moved.x() * scale, moved.y() * scale) == pytest.approx((60, -40), abs=2)

    _drag(canvas, Qt.MouseButton.LeftButton, centre + QPoint(60, -40), QPoint(5000, 5000))
    assert (triad.pos().x(), triad.pos().y()) == (80.0 - side, 60.0 - side)

    triad.setPos(10.0, 10.0)
    corner = canvas.mapFromScene(triad.pos() + QPointF(side - 0.5, side - 0.5))
    _drag(canvas, Qt.MouseButton.LeftButton, corner, QPoint(40, 40))
    assert canvas.triad_side_mm() == pytest.approx(side - 0.5 + 40 / scale, abs=0.5)
    assert (triad.pos().x(), triad.pos().y()) == (10.0, 10.0)
    assert canvas.camera == camera


def test_a_resized_page_keeps_how_much_of_it_the_structure_fills(canvas) -> None:
    before = canvas.camera
    canvas.set_page_mm(160.0, 120.0)
    assert canvas.camera.mm_per_ang == pytest.approx(2.0 * before.mm_per_ang)
    assert canvas.camera.focus == before.focus
    canvas.set_page_mm(20.0, 20.0)
    assert canvas.page_rect().contains(canvas._triad.pos())
    canvas.set_page_mm(80.0, 60.0)
    assert canvas.camera.mm_per_ang == pytest.approx(before.mm_per_ang)


def test_a_page_too_small_for_the_axes_shrinks_them(canvas) -> None:
    sizes = []
    canvas.triad_side_changed.connect(sizes.append)
    canvas.set_triad_side_mm(50.0)

    canvas.set_page_mm(80.0, 20.0)

    assert sizes == [50.0, 20.0]
    assert canvas.page_rect().contains(canvas._triad.mapRectToScene(canvas._triad._square()))


def test_the_image_on_the_screen_has_a_size_limit(canvas, renderer) -> None:
    canvas.set_page_zoom(16.0)
    canvas._sharpen()
    canvas.set_page_mm(400.0, 20.0)
    QApplication.processEvents()

    assert renderer.scene_images[-1][1] == 4096
    assert max(width for _, width, _, _ in renderer.scene_images) <= 4096
    assert canvas.figure_image(300.0).width() == 4724


def test_the_export_is_the_page_at_its_resolution_without_the_paper(canvas, renderer) -> None:
    canvas.set_page_zoom(3.0)
    image = canvas.figure_image(254.0)

    assert (image.width(), image.height()) == (800, 600)
    assert image.dotsPerMeterX() == image.dotsPerMeterY() == 10_000
    assert renderer.scene_images[-1][1:] == (800, 600, 10.0)
    assert image.pixelColor(790, 10).alpha() == 0
    # The fake triad is a red square 18 mm across, 2 mm from the lower left corner.
    assert image.pixelColor(30, 570).red() == 255
    assert image.pixelColor(10, 570).alpha() == 0

    canvas.show_triad(False)
    assert canvas.figure_image(254.0).pixelColor(30, 570).alpha() == 0


def test_the_export_keeps_every_pixel_of_the_structure(canvas, renderer, monkeypatch) -> None:
    def striped(_camera, width, height, _px_per_mm, _progress) -> QImage:
        image = QImage(width, height, QImage.Format.Format_RGBA8888_Premultiplied)
        image.fill(Qt.GlobalColor.white)
        painter = QPainter(image)
        painter.setPen(Qt.GlobalColor.black)
        for x in range(0, width, 2):
            painter.drawLine(x, 0, x, height)
        painter.end()
        return image

    monkeypatch.setattr(renderer, "scene_image", striped)
    canvas.set_page_mm(85.0, 21.0)
    canvas.show_triad(False)

    # 85 mm is 334.6 px at 100 dpi.
    image = canvas.figure_image(100.0)
    assert image.width() == 335
    assert [image.pixelColor(x, 10).red() for x in range(335)] == [0, 255] * 167 + [0]


def test_a_new_drawing_is_drawn_only_when_it_differs(canvas, renderer) -> None:
    canvas.set_drawing(replace(_SCENE))
    assert renderer.scenes == [_SCENE]

    canvas.set_drawing(replace(_SCENE, show_cell=False))
    assert [scene.show_cell for scene in renderer.scenes] == [True, False]


def test_clicks_select_atoms_and_bonds_and_only_the_screen_shows_it(canvas) -> None:
    atoms = (photo_atom("O", (0.5, 2.0, 2.0)), _FE, photo_atom("O", (3.5, 2.0, 2.0)))
    bonds = (
        PhotoBond(0, 1, 0.05, (1, 0, 0), (1, 0, 0), 1.0),
        PhotoBond(1, 2, 0.05, (1, 0, 0), (1, 0, 0), 1.0),
    )
    canvas.set_drawing(replace(_SCENE, atoms=atoms, bonds=bonds))
    exported = canvas.figure_image(100)
    changes = []
    canvas.selection_changed.connect(lambda: changes.append(canvas.selected_atoms()))
    middle = _middle(canvas)
    angstrom = canvas.camera.mm_per_ang * canvas.transform().m11()

    def click(at_ang: float, modifiers=Qt.KeyboardModifier.NoModifier) -> None:
        QTest.mouseClick(
            canvas.viewport(),
            Qt.MouseButton.LeftButton,
            modifiers,
            middle + QPoint(round(at_ang * angstrom), 0),
        )

    before = canvas.grab().toImage()
    click(0.0)
    assert canvas.selected_atoms() == {_FE.key}
    assert canvas.grab().toImage() != before
    assert canvas.figure_image(100) == exported

    click(0.75, Qt.KeyboardModifier.ShiftModifier)
    assert canvas.selected_atoms() == {_FE.key}
    assert canvas.selected_bonds() == {pair_of(_FE.key, atoms[2].key)}
    click(0.0, Qt.KeyboardModifier.ShiftModifier)
    assert canvas.selected_atoms() == frozenset()

    # What a new drawing leaves out is no longer selected.
    canvas.set_drawing(_SCENE)
    assert canvas.selected_bonds() == frozenset()
    click(0.0)
    click(1.7)
    assert canvas.selected_atoms() == frozenset()
    assert len(changes) == 6


def _label(text: str, place, atom=None, *, arrow: bool = False) -> DrawnLabel:
    return DrawnLabel(text, place, atom, 8.0, False, (0.0, 0.0, 1.0), arrow)


_LEGEND = (LegendEntry("Fe", "Fe", (1.0, 0.0, 0.0), 1.0, 1.0, "sphere"),)
_NOTES = DrawnNotes(
    legend=_LEGEND, labels={1: _label("Free", (0.0, 0.0)), 2: _label("Fe", (8.0, 6.0), _FE)}
)


@pytest.fixture
def moves(canvas) -> list:
    """What the canvas says has moved, with a page that has text."""

    canvas.set_notes(_NOTES)
    moves: list = []
    canvas.notes_moved.connect(lambda *move: moves.append(move))
    return moves


def _middle_of(canvas: PhotoCanvas, item) -> QPoint:
    return canvas.mapFromScene(item.box().center())


def test_a_label_follows_its_atom_and_free_text_the_page(canvas, moves) -> None:
    free, of_atom = canvas._note_items[1], canvas._note_items[2]
    assert (free.box().left(), free.box().top()) == pytest.approx((0.0, 0.0))
    assert canvas._legend.box().right() == pytest.approx(
        0.97 * 80.0 + 0.03 * canvas._legend.size.width()
    )

    canvas.set_camera(replace(canvas.camera, focus=(1.0, 0.0, 0.0)))
    atom = canvas.atom_place(_FE)
    middle = of_atom.box().center()
    assert (middle.x() - atom.x(), atom.y() - middle.y()) == pytest.approx((8.0, 6.0))
    canvas.set_page_mm(120.0, 60.0)
    assert canvas._legend.box().right() > 0.97 * 120.0 - 1.0
    assert moves == []


def test_text_is_dragged_nudged_and_aligned(canvas, moves) -> None:
    free, of_atom = canvas._note_items[1], canvas._note_items[2]
    scale = canvas.transform().m11()
    canvas.select([_FE.key])

    _drag(canvas, Qt.MouseButton.LeftButton, _middle_of(canvas, of_atom), QPoint(30, -20))
    assert canvas.selected_labels() == {2}
    assert canvas.selected_atoms() == frozenset()
    ((labels, legend, held),) = moves
    assert labels == {2: pytest.approx((8.0 + 30 / scale, 6.0 + 20 / scale), abs=2 / scale)}
    assert (legend, held) == (None, False)

    # Shift adds to the selection, and arrow keys move all of it.
    canvas.set_notes(replace(_NOTES, labels=dict(_NOTES.labels), size_pt=9.0))
    moves.clear()
    QTest.mouseClick(
        canvas.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.ShiftModifier,
        _middle_of(canvas, free),
    )
    assert canvas.selected_labels() == {1, 2}
    QTest.keyClick(canvas, Qt.Key.Key_Right)
    QTest.keyClick(canvas, Qt.Key.Key_Down, Qt.KeyboardModifier.ShiftModifier)
    assert len(moves) == 2
    assert (free.box().left(), free.box().top()) == pytest.approx((0.5, 0.1))
    assert moves[-1][0][2] == pytest.approx((8.5, 5.9))

    canvas.align_notes("top")
    assert free.box().top() == pytest.approx(of_atom.box().top())
    canvas.select_labels([1])
    canvas.align_notes("bottom")
    assert free.box().bottom() == pytest.approx(58.0)

    # With nothing selected an arrow key moves nothing.
    moves.clear()
    canvas.select_labels([])
    QTest.keyClick(canvas, Qt.Key.Key_Right)
    assert moves == []


def test_only_new_text_is_drawn_again_and_a_gone_label_is_not_selected(
    canvas, moves, renderer
) -> None:
    drawn = len(renderer.scene_images)
    canvas.select_labels([2])
    canvas.set_notes(replace(_NOTES, labels={1: _NOTES.labels[1]}, legend=()))
    assert canvas.selected_labels() == frozenset()
    assert canvas._legend is None
    canvas.grab()
    assert len(renderer.scene_images) == drawn


def test_the_export_has_the_text_and_arrow_but_no_selection(canvas) -> None:
    canvas.show_triad(False)
    bare = canvas.figure_image(254.0)
    label = _label("Fe", (15.0, 0.0), _FE, arrow=True)
    canvas.set_notes(DrawnNotes(labels={1: label}))
    canvas.select_labels([1])
    image = canvas.figure_image(254.0)

    atom = canvas.atom_place(_FE)
    along = image.pixelColor(round(10 * (atom.x() + 10.0)), round(10 * atom.y()))
    assert (along.alpha() > 200, along.blue() > 200) == (True, True)
    box = canvas._note_items[1].box().adjusted(-0.4, -0.4, 0.4, 0.4)
    corner = image.pixelColor(round(10 * box.left()), round(10 * box.top()))
    assert corner.alpha() == 0
    assert image != bare


@pytest.mark.parametrize("name", ["Fe", "μ(1)", "a long name of a site"])
@pytest.mark.parametrize("shape", ["sphere", "diamond"])
def test_a_new_label_leaves_room_for_an_arrow_that_meets_its_atom(canvas, name, shape) -> None:
    canvas.show_triad(False)
    atom = replace(_FE, shape=shape)
    canvas.set_drawing(replace(_SCENE, atoms=(atom,)))
    label = replace(_label(name, canvas.beside(atom, name), atom, arrow=True), color=None)
    canvas.set_notes(DrawnNotes(labels={1: label}))
    image = canvas.figure_image(508.0)
    middle, radius = canvas.atom_place(atom), atom.radius * canvas.camera.mm_per_ang
    # Along the diagonal, looking down an axis, a diamond is half as wide as a ball.
    edge = radius / (2.0 if shape == "diamond" else 2.0**0.5)

    def ink(away: float) -> int:
        x, y = middle.x() + edge + away, middle.y() - edge - away
        return image.pixelColor(round(20 * x), round(20 * y)).alpha()

    assert ink(-0.3) == 0
    assert ink(0.5) > 200
    assert ink(1.5) > 100


def test_a_page_fitted_to_the_figure_moves_nothing_on_it(canvas, moves) -> None:
    # Its edges are 2 mm wide, so they reach 1 mm beyond the cell.
    canvas.set_drawing(replace(_SCENE, cell_line_pt=2.0 * 72.0 / 25.4))
    canvas.set_camera(replace(canvas.camera, mm_per_ang=5.0, focus=(3.0, 2.0, 2.0)))
    canvas._triad.setPos(30.0, 35.0)
    canvas.set_notes(replace(_NOTES, legend=(), labels={1: _label("Free", (0.5, 0.4))}))
    atom, box = canvas.atom_place(_FE), canvas._note_items[1].box()
    triad = canvas._triad.pos()
    told = []
    canvas.page_resized.connect(lambda: told.append(canvas.page_mm()))

    canvas.fit_page_to_figure()

    # The 4 Å cell is centred 5 mm left of the page's middle at 40, 30 mm.
    left, top = min(24.0, box.left()) - 2.0, min(19.0, box.top()) - 2.0
    assert canvas.page_mm()[0] == pytest.approx(48.0 + 2.0 - left, abs=0.11)
    assert canvas.page_mm()[1] == pytest.approx(53.0 + 2.0 - top, abs=0.11)
    assert told == [canvas.page_mm()]
    shift = atom - canvas.atom_place(_FE)
    assert (shift.x(), shift.y()) == pytest.approx((left, top), abs=0.06)
    assert canvas.camera.mm_per_ang == 5.0
    for before, now in (
        (triad, canvas._triad.pos()),
        (box.topLeft(), canvas._note_items[1].box().topLeft()),
    ):
        by = before - now
        assert (by.x(), by.y()) == pytest.approx((shift.x(), shift.y()), abs=1e-6)
    ((places, legend, held),) = moves
    assert (set(places), legend, held) == ({1}, None, False)


def test_a_page_fitted_to_a_tiny_figure_keeps_a_page_s_least_size(canvas) -> None:
    canvas.show_triad(False)
    canvas.set_camera(replace(canvas.camera, mm_per_ang=1.0))
    canvas.fit_page_to_figure()
    assert canvas.page_mm() == (20.0, 20.0)
    atom = canvas.atom_place(_FE)
    assert (atom.x(), atom.y()) == pytest.approx((10.0, 10.0))


def test_hidden_axes_fit_the_page_they_come_back_on(canvas) -> None:
    canvas.set_triad_side_mm(50.0)
    canvas.show_triad(False)
    canvas.set_camera(replace(canvas.camera, mm_per_ang=1.0))
    canvas.fit_page_to_figure()
    canvas.show_triad(True)
    corner, side = canvas._triad.pos(), canvas.triad_side_mm()
    assert canvas.page_mm() == (20.0, 20.0)
    assert (corner.x(), corner.y(), side) == (0.0, 0.0, 20.0)
