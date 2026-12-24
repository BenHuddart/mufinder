"""The page of a Photo mode figure: the structure, and the axis triad laid over it.

The page is measured in mm. On screen it is drawn as white paper; an export paints
the same items at a higher resolution and leaves the paper out. There are two zooms:
``camera`` sizes the structure on the page and changes the figure, and the page zoom
only changes how close the page is looked at.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontInfo,
    QImage,
    QNativeGestureEvent,
    QPainter,
    QPainterPath,
    QPen,
    QTransform,
)
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsScene,
    QGraphicsView,
    QWidget,
)

from mufinder.app.photo_renderer import PhotoRenderer
from mufinder.app.theme import PAPER_COLOURS, current_palette
from mufinder.domain.photos import (
    AtomKey,
    AtomPair,
    PhotoAtom,
    PhotoBond,
    PhotoCamera,
    PhotoDrawing,
    pair_of,
)
from mufinder.science.photo_scene import fitted, moved, on_page, picked, turned, zoomed

MM_PER_INCH = 25.4
MM_PER_PT = MM_PER_INCH / 72.0
#: The smallest and largest axis triad, along its square's side.
TRIAD_SIDES_MM = (8.0, 60.0)

_TRIAD_LETTER_PT = 8.0
_TRIAD_LETTERS = ("a", "b", "c")
_LETTER_FONTS = ["Arial", "Helvetica", "Liberation Sans"]
#: How far the view may be zoomed, as multiples of the page's true size.
_PAGE_ZOOMS = (0.1, 16.0)
_PAGE_ZOOM_STEP = 1.25
_DESK_MM = 8.0
#: The longest side an image of the structure is drawn at for the screen.
_LONGEST_SCREEN_SIDE_PX = 4096
_SHARPEN_AFTER_MS = 120
#: How far beside a thin bond a click still selects it, and how wide a selection's ring is.
_PICK_SLACK_PX = 4.0
_RING_PX = 2
#: Turning across the shorter side of the view turns the structure this far, as in VTK.
_DEGREES_ACROSS_VIEW = 200.0
#: The zoom of one wheel notch, which reports 120.
_ZOOM_PER_WHEEL_UNIT = 1.1 ** (1.0 / 120.0)
_BELIEVABLE_DPI = (50.0, 400.0)


class PhotoCanvas(QGraphicsView):
    """A view of the page, with the mouse controls of the structure viewer."""

    page_zoom_changed = Signal(float)
    triad_side_changed = Signal(float)
    selection_changed = Signal()

    def __init__(
        self,
        renderer: PhotoRenderer,
        drawing: PhotoDrawing,
        camera: PhotoCamera,
        page_mm: tuple[float, float],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._renderer = renderer
        self._drawing = drawing
        self._selected_atoms: frozenset[AtomKey] = frozenset()
        self._selected_bonds: frozenset[AtomPair] = frozenset()
        self._page = QRectF(0.0, 0.0, *page_mm)
        self._camera = fitted(camera, drawing, *page_mm)
        self._page_fits = True
        self._drag_from: tuple[Qt.MouseButton, QPointF, bool] | None = None
        renderer.set_scene(drawing)

        self.setScene(QGraphicsScene(self))
        self._figure = _FigureItem(self)
        self._triad = _TriadItem(self)
        self.scene().addItem(self._figure)
        self.scene().addItem(self._triad)
        self._triad.setPos(2.0, self._page.height() - self._triad.side - 2.0)
        self._lay_out_desk()

        self.setAccessibleName("Figure")
        # Focus on a click but not on Tab, as in the structure viewer: it is used with
        # the mouse.
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        # A right-drag turns the structure.
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)

        # The structure is drawn again for a new page zoom once the zoom settles; until
        # then its image is stretched, so a pinch stays smooth.
        self.drawn_px_per_mm = 0.0
        self._sharpen_timer = QTimer(self)
        self._sharpen_timer.setSingleShot(True)
        self._sharpen_timer.setInterval(_SHARPEN_AFTER_MS)
        self._sharpen_timer.timeout.connect(self._sharpen)

    # -- The figure ------------------------------------------------------------------

    @property
    def camera(self) -> PhotoCamera:
        return self._camera

    def set_camera(self, camera: PhotoCamera) -> None:
        """Look at the structure through ``camera``."""

        self._camera = camera
        self._figure.update()
        self._triad.update()

    def look(self, camera: PhotoCamera) -> None:
        """Look from ``camera``'s side with the whole structure fitted to the page."""

        self.set_camera(fitted(camera, self._drawing, self._page.width(), self._page.height()))

    def set_drawing(self, drawing: PhotoDrawing) -> None:
        """Draw ``drawing``, keeping what is selected and still in it.

        When it takes in more or less of the crystal, it fills as much of the page as before.
        """

        if drawing != self._drawing:
            if (drawing.boundary, drawing.across) != (
                self._drawing.boundary,
                self._drawing.across,
            ):
                self._camera = self._refitted(drawing)
                self._triad.update()
            self._drawing = drawing
            self._renderer.set_scene(drawing)
            self._figure.forget_image()
            self.select(self._selected_atoms, self._selected_bonds)

    def _refitted(self, drawing: PhotoDrawing) -> PhotoCamera:
        """The camera that shows ``drawing`` as large and as far off centre as the one before."""

        before = fitted(self._camera, self._drawing, *self.page_mm())
        after = fitted(self._camera, drawing, *self.page_mm())
        zoom = after.mm_per_ang / before.mm_per_ang
        off_centre = np.asarray(self._camera.focus) - np.asarray(before.focus)
        x, y, z = np.asarray(after.focus) + off_centre / zoom
        return replace(
            self._camera,
            focus=(float(x), float(y), float(z)),
            mm_per_ang=self._camera.mm_per_ang * zoom,
        )

    def show_triad(self, shown: bool) -> None:
        self._triad.setVisible(shown)

    def selected_atoms(self) -> frozenset[AtomKey]:
        """The keys of the selected atoms."""

        return self._selected_atoms

    def selected_bonds(self) -> frozenset[AtomPair]:
        """The pairs of atom keys the selected bonds join."""

        return self._selected_bonds

    def select(self, atoms: Iterable[AtomKey], bonds: Iterable[AtomPair] = ()) -> None:
        """Select the atoms and bonds given, as far as the figure draws them."""

        selected = (
            frozenset(atoms).intersection(atom.key for atom in self._drawing.atoms),
            frozenset(bonds).intersection(map(self._bond_key, self._drawing.bonds)),
        )
        if selected != (self._selected_atoms, self._selected_bonds):
            self._selected_atoms, self._selected_bonds = selected
            self._figure.update()
            self.selection_changed.emit()

    def _bond_key(self, bond: PhotoBond) -> AtomPair:
        atoms = self._drawing.atoms
        return pair_of(atoms[bond.first].key, atoms[bond.second].key)

    def _pick(self, position: QPointF, *, additive: bool) -> None:
        """Select what is at ``position``, or with ``additive`` add it or take it away."""

        offset = self.mapToScene(position.toPoint()) - self._page.center()
        slack = _PICK_SLACK_PX / self.transform().m11()
        hit = picked(self._drawing, self._camera, offset.x(), -offset.y(), slack)
        atoms = frozenset({hit.key}) if isinstance(hit, PhotoAtom) else frozenset()
        bonds = frozenset({self._bond_key(hit)}) if isinstance(hit, PhotoBond) else frozenset()
        if additive:
            atoms, bonds = self._selected_atoms ^ atoms, self._selected_bonds ^ bonds
        self.select(atoms, bonds)

    def draw_selection(self, painter: QPainter) -> None:
        """Ring the selected atoms and bonds. Only the screen shows this, not an export."""

        if not self._selected_atoms and not self._selected_bonds:
            return
        atoms = self._drawing.atoms
        middle = self._page.center()
        places = [
            QPointF(middle.x() + right, middle.y() - up)
            for right, up in on_page(self._camera, np.array([atom.position for atom in atoms]))
        ]
        pen = QPen(QColor(current_palette().accent))
        pen.setCosmetic(True)
        pen.setWidth(_RING_PX)
        painter.save()
        painter.setClipRect(self._page)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for atom, place in zip(atoms, places, strict=True):
            if atom.key in self._selected_atoms:
                radius = atom.radius * self._camera.mm_per_ang
                painter.drawEllipse(place, radius, radius)
        for bond in self._drawing.bonds:
            if self._bond_key(bond) in self._selected_bonds:
                painter.drawLine(places[bond.first], places[bond.second])
        painter.restore()

    def page_mm(self) -> tuple[float, float]:
        return self._page.width(), self._page.height()

    def set_page_mm(self, width: float, height: float) -> None:
        """Resize the page, with the structure filling as much of it as before."""

        if (width, height) == self.page_mm():
            return
        before = fitted(self._camera, self._drawing, *self.page_mm()).mm_per_ang
        after = fitted(self._camera, self._drawing, width, height).mm_per_ang
        self._camera = replace(self._camera, mm_per_ang=self._camera.mm_per_ang * after / before)
        old = self._page
        self._figure.about_to_resize()
        self._page = QRectF(0.0, 0.0, width, height)
        self._lay_out_desk()
        # The triad shrinks to fit the page, and keeps its place between the page's edges.
        place = self._triad.pos()
        room = QPointF(old.width() - self._triad.side, old.height() - self._triad.side)
        self._triad.set_side(self._triad.side)
        new_room = QPointF(width - self._triad.side, height - self._triad.side)
        self._triad.setPos(
            place.x() * new_room.x() / room.x() if room.x() > 0 else 0.0,
            place.y() * new_room.y() / room.y() if room.y() > 0 else 0.0,
        )
        if self._page_fits:
            self.fit_page()
        # At once: the resolution before may be far too high for a larger page.
        self._sharpen()
        self._figure.forget_image()

    def page_rect(self) -> QRectF:
        return QRectF(self._page)

    def triad_side_mm(self) -> float:
        return self._triad.side

    def set_triad_side_mm(self, side: float) -> None:
        self._triad.set_side(side)

    def figure_image(self, dpi: float) -> QImage:
        """The whole page at ``dpi`` with a transparent background."""

        px_per_mm = dpi / MM_PER_INCH
        image = QImage(
            max(round(self._page.width() * px_per_mm), 1),
            max(round(self._page.height() * px_per_mm), 1),
            QImage.Format.Format_ARGB32_Premultiplied,
        )
        if image.isNull():
            raise ValueError("there is not enough memory for an image this large")
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        # Pixel for pixel: a page is rarely a whole number of pixels, and stretching the
        # image over the fraction would repeat a row or a column of it.
        painter.drawImage(0, 0, self.structure_image(px_per_mm))
        painter.scale(px_per_mm, px_per_mm)
        if self._triad.isVisible():
            painter.translate(self._triad.pos())
            self.draw_triad(painter, self._triad.side, px_per_mm)
        painter.end()
        image.setDotsPerMeterX(round(px_per_mm * 1000.0))
        image.setDotsPerMeterY(round(px_per_mm * 1000.0))
        return image

    def structure_image(self, px_per_mm: float) -> QImage:
        """The structure on the page at a resolution."""

        return self._renderer.scene_image(
            self._camera,
            max(round(self._page.width() * px_per_mm), 1),
            max(round(self._page.height() * px_per_mm), 1),
            px_per_mm,
        )

    def draw_triad(self, painter: QPainter, side: float, px_per_mm: float) -> None:
        """Paint the axis triad, ``side`` mm across, with its letters as outlines."""

        pixels = max(round(side * px_per_mm), 1)
        painter.drawImage(
            QRectF(0.0, 0.0, side, side), self._renderer.triad_image(self._camera, pixels)
        )
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(PAPER_COLOURS.ink))
        places = self._renderer.triad_letter_places(self._camera)
        for letter, (right, up) in zip(_TRIAD_LETTERS, places, strict=True):
            glyph = _letter_path(letter)
            centre = glyph.boundingRect().center()
            painter.save()
            painter.translate(0.5 * side * (1.0 + right), 0.5 * side * (1.0 - up))
            painter.translate(-centre)
            painter.drawPath(glyph)
            painter.restore()
        painter.restore()

    # -- The page on the screen ------------------------------------------------------

    def page_zoom(self) -> float:
        """How large the page looks, as a multiple of its true size."""

        return self.transform().m11() / self._true_px_per_mm()

    def set_page_zoom(self, zoom: float) -> None:
        """Look at the page at ``zoom`` times its true size, about the middle of the view."""

        self._page_fits = False
        centre = self.mapToScene(self.viewport().rect().center())
        self._scale_to(zoom * self._true_px_per_mm())
        self.centerOn(centre)

    def zoom_page_in(self) -> None:
        self.set_page_zoom(self.page_zoom() * _PAGE_ZOOM_STEP)

    def zoom_page_out(self) -> None:
        self.set_page_zoom(self.page_zoom() / _PAGE_ZOOM_STEP)

    def fit_page(self) -> None:
        """Show the whole page, and keep it whole as the window is resized."""

        self._page_fits = True
        room = self.maximumViewportSize()
        desk = self.sceneRect()
        # A pixel to spare, so that rounding never brings the scroll bars up.
        self._scale_to(min((room.width() - 1) / desk.width(), (room.height() - 1) / desk.height()))
        self.centerOn(self._page.center())

    def _scale_to(self, px_per_mm: float) -> None:
        true = self._true_px_per_mm()
        low, high = _PAGE_ZOOMS
        px_per_mm = min(max(px_per_mm, low * true), high * true)
        self.setTransform(QTransform.fromScale(px_per_mm, px_per_mm))
        if self.drawn_px_per_mm:
            self._sharpen_timer.start()
        else:
            self._sharpen()
        self.page_zoom_changed.emit(self.page_zoom())

    def _sharpen(self) -> None:
        longest = max(self.page_mm())
        self.drawn_px_per_mm = min(
            self.transform().m11() * self.devicePixelRatioF(), _LONGEST_SCREEN_SIDE_PX / longest
        )
        self._figure.update()
        self._triad.update()

    def _true_px_per_mm(self) -> float:
        """The view's pixels in a real mm of the screen it is on."""

        screen = self.screen()
        dpi = screen.physicalDotsPerInch() if screen is not None else 0.0
        if not _BELIEVABLE_DPI[0] <= dpi <= _BELIEVABLE_DPI[1]:
            dpi = float(self.logicalDpiX())
        return dpi / MM_PER_INCH

    def _lay_out_desk(self) -> None:
        margin = _DESK_MM
        self.setSceneRect(self._page.adjusted(-margin, -margin, margin, margin))

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:  # noqa: N802 - Qt API naming.
        palette = current_palette()
        painter.fillRect(rect, QColor(palette.bg_surface_alt))
        painter.fillRect(self._page, QColor(PAPER_COLOURS.paper))
        edge = QPen(QColor(palette.border))
        edge.setCosmetic(True)
        painter.setPen(edge)
        painter.drawRect(self._page)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().resizeEvent(event)
        if self._page_fits:
            self.fit_page()

    # -- The mouse -------------------------------------------------------------------

    def _on_page(self, position: QPointF) -> bool:
        return self._page.contains(self.mapToScene(position.toPoint()))

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            on_page = self._on_page(event.position())
            if self._drag_from is None and (
                on_page or event.button() == Qt.MouseButton.MiddleButton
            ):
                self._drag_from = (event.button(), event.position(), on_page)
            event.accept()
            return
        on_triad = self.itemAt(event.position().toPoint()) is self._triad
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._on_page(event.position())
            and not on_triad
        ):
            additive = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self._pick(event.position(), additive=additive)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        if self._drag_from is None:
            super().mouseMoveEvent(event)
            return
        button, start, on_page = self._drag_from
        moved_by = event.position() - start
        self._drag_from = (button, event.position(), on_page)
        if button == Qt.MouseButton.RightButton:
            view = self.viewport()
            rate = _DEGREES_ACROSS_VIEW / max(min(view.width(), view.height()), 1)
            self.set_camera(turned(self._camera, moved_by.x() * rate, -moved_by.y() * rate))
        elif on_page:
            scale = self.transform().m11()
            self.set_camera(moved(self._camera, moved_by.x() / scale, -moved_by.y() / scale))
        else:
            for bar, by in (
                (self.horizontalScrollBar(), moved_by.x()),
                (self.verticalScrollBar(), moved_by.y()),
            ):
                bar.setValue(bar.value() - round(by))
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        if self._drag_from is not None and event.button() == self._drag_from[0]:
            self._drag_from = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        turned_by = event.angleDelta().y()
        factor = _ZOOM_PER_WHEEL_UNIT**turned_by
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self._zoom_page_at(event.position(), factor)
        elif self._on_page(event.position()):
            offset = self.mapToScene(event.position().toPoint()) - self._page.center()
            self.set_camera(zoomed(self._camera, factor, offset.x(), -offset.y()))
        else:
            super().wheelEvent(event)
            return
        event.accept()

    def viewportEvent(self, event: QEvent) -> bool:  # noqa: N802 - Qt API naming.
        if (
            isinstance(event, QNativeGestureEvent)
            and event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture
        ):
            self._zoom_page_at(event.position(), max(1.0 + event.value(), 0.1))
            event.accept()
            return True
        return super().viewportEvent(event)

    def _zoom_page_at(self, position: QPointF, factor: float) -> None:
        self._page_fits = False
        under = self.mapToScene(position.toPoint())
        self._scale_to(self.transform().m11() * factor)
        shift = QPointF(self.mapFromScene(under)) - position
        self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() + round(shift.x()))
        self.verticalScrollBar().setValue(self.verticalScrollBar().value() + round(shift.y()))


class _FigureItem(QGraphicsItem):
    """The structure on the page, drawn again when the camera, scene or detail changes."""

    def __init__(self, canvas: PhotoCanvas) -> None:
        super().__init__()
        self._canvas = canvas
        self._image: QImage | None = None
        self._drawn: tuple[PhotoCamera, float] | None = None

    def about_to_resize(self) -> None:
        self.prepareGeometryChange()

    def forget_image(self) -> None:
        self._drawn = None
        self.update()

    def boundingRect(self) -> QRectF:  # noqa: N802 - Qt API naming.
        return self._canvas.page_rect()

    def paint(self, painter: QPainter, _option, _widget=None) -> None:
        wanted = (self._canvas.camera, self._canvas.drawn_px_per_mm)
        if self._image is None or wanted != self._drawn:
            self._image = self._canvas.structure_image(wanted[1])
            self._drawn = wanted
        painter.drawImage(self.boundingRect(), self._image)
        self._canvas.draw_selection(painter)


class _TriadItem(QGraphicsObject):
    """The axis triad: dragged by its middle, and resized by its lower right corner."""

    _HANDLE_MM = 2.5

    def __init__(self, canvas: PhotoCanvas) -> None:
        super().__init__()
        self._canvas = canvas
        self.side = 18.0
        self._resizing = False
        self._hovered = False
        self.setAcceptHoverEvents(True)
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def set_side(self, side: float) -> None:
        side = min(max(side, TRIAD_SIDES_MM[0]), TRIAD_SIDES_MM[1], *self._canvas.page_mm())
        if side == self.side:
            return
        self.prepareGeometryChange()
        self.side = side
        self.setPos(self.pos())
        self._canvas.triad_side_changed.emit(side)

    def _square(self) -> QRectF:
        return QRectF(0.0, 0.0, self.side, self.side)

    def _handle(self) -> QRectF:
        size = self._HANDLE_MM
        return QRectF(self.side - size, self.side - size, size, size)

    def boundingRect(self) -> QRectF:  # noqa: N802 - Qt API naming.
        # A letter may reach past a small triad's square.
        reach = _TRIAD_LETTER_PT * MM_PER_PT
        return self._square().adjusted(-reach, -reach, reach, reach)

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        path.addRect(self._square())
        return path

    def itemChange(self, change, value):  # noqa: N802 - Qt API naming.
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionChange:
            width, height = self._canvas.page_mm()
            return QPointF(
                min(max(value.x(), 0.0), max(width - self.side, 0.0)),
                min(max(value.y(), 0.0), max(height - self.side, 0.0)),
            )
        return super().itemChange(change, value)

    def paint(self, painter: QPainter, _option, _widget=None) -> None:
        self._canvas.draw_triad(painter, self.side, self._canvas.drawn_px_per_mm)
        if self._hovered:
            accent = QColor(current_palette().accent)
            pen = QPen(accent)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self._square())
            painter.fillRect(self._handle(), accent)

    def hoverEnterEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        self._hovered = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverMoveEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        on_handle = self._handle().contains(event.pos())
        self.setCursor(
            Qt.CursorShape.SizeFDiagCursor if on_handle else Qt.CursorShape.OpenHandCursor
        )
        super().hoverMoveEvent(event)

    def hoverLeaveEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        self._hovered = False
        self.update()
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        self._resizing = self._handle().contains(event.pos())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        if self._resizing:
            # The corner stays under the mouse, up to the page's edge.
            width, height = self._canvas.page_mm()
            room = min(width - self.pos().x(), height - self.pos().y())
            self.set_side(min(max(event.pos().x(), event.pos().y()), room))
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        self._resizing = False
        super().mouseReleaseEvent(event)


def _letter_path(letter: str) -> QPainterPath:
    """The outline of a triad letter in mm, about its baseline's start."""

    font = QFont(_LETTER_FONTS)
    font.setStyleHint(QFont.StyleHint.SansSerif)
    font.setPointSizeF(100.0)
    path = QPainterPath()
    path.addText(0.0, 0.0, font, letter)
    scale = _TRIAD_LETTER_PT * MM_PER_PT / QFontInfo(font).pixelSize()
    return QTransform.fromScale(scale, scale).map(path)
