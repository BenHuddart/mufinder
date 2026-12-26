"""Seasonal decorations: a snow bank on the Job Dashboard and a flurry on opening a project.

The season is the release's (``mufinder.release_season``), never the user's clock.
Only winter has decorations. ``SeasonalDecorations`` holds the user's choice, kept
in the application settings, and gives the ``View`` menu its entries.

Both decorations are children of the main window that lie over its other widgets,
outside every layout, and let the mouse through. The bank is drawn once per width,
screen scale and appearance and then copied, so it costs nothing while the window
is idle. Falling snow makes Qt redraw everything under each flake, so the flurry
lasts :data:`FLURRY_SECONDS` and then deletes itself and its timer.

VTK can draw a 3D view straight to the screen, where Qt cannot blend anything over it.
So the bank is masked to its own outline, and the flurry leaves such views uncovered.
"""

from __future__ import annotations

import math
import random
from time import monotonic

from PySide6.QtCore import QEvent, QObject, QPointF, QRect, QRectF, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import (
    QActionGroup,
    QColor,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPixmap,
    QRegion,
)
from PySide6.QtWidgets import QDockWidget, QMainWindow, QMenu, QWidget

from mufinder.app.atomic_structure_viewer import screen_painted_region
from mufinder.app.pyvista_import import pyvista_import_running
from mufinder.app.theme import current_palette, snow_colours
from mufinder.release_season import RELEASE_SEASON

SEASONAL_DECORATIONS_KEY = "ui/seasonal_decorations"
DECORATIONS_OFF = "off"
DECORATIONS_STILL = "still"
DECORATIONS_ANIMATED = "animated"
_MENU_ENTRIES = (
    (DECORATIONS_OFF, "&Off"),
    (DECORATIONS_STILL, "&Decorations only"),
    (DECORATIONS_ANIMATED, "Decorations and &animation"),
)

#: How long the flurry lasts after a project opens.
FLURRY_SECONDS = 5.0
_FADE_SECONDS = 0.6
_FRAME_MS = 33
#: A frame later than this shows the window has not settled.
_LATE_FRAME_SECONDS = 0.1
#: A gap this long is a stall, such as a 3D viewer loading, and not slow drawing.
_STALL_SECONDS = 1.0
#: The flurry waits for this many frames in a row to come on time.
_SETTLED_FRAMES = 8
_FLAKE_COUNT = 90
#: How far the bank stands above the dock's top edge, and hangs over it.
_BANK_RISE = 11
_BANK_DROOP = 6


def load_decorations(settings: QSettings) -> str:
    """Return the saved choice, or ``DECORATIONS_ANIMATED`` when there is none to use."""

    value = str(settings.value(SEASONAL_DECORATIONS_KEY, DECORATIONS_ANIMATED)).strip().lower()
    return value if value in {choice for choice, _text in _MENU_ENTRIES} else DECORATIONS_ANIMATED


def _let_mouse_through(widget: QWidget) -> None:
    """Pass clicks, scrolling and hovering on ``widget`` to what lies under it.

    Qt heeds the attribute when it finds the widget under the mouse itself. A 3D view can
    turn its siblings into native views, among which the system chooses, and it passes over
    only those with the window flag. Qt sets that flag by itself on top-level widgets only.
    """

    widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    widget.setWindowFlag(Qt.WindowType.WindowTransparentForInput)


class SnowBank(QWidget):
    """Snow lying along the top edge of ``dock``, wherever the dock's edge goes."""

    def __init__(self, window: QMainWindow, dock: QDockWidget) -> None:
        super().__init__(window)
        self.setObjectName("snowBank")
        _let_mouse_through(self)
        self._dock = dock
        self._drawn: tuple[tuple[int, float, str], QPixmap] | None = None
        dock.installEventFilter(self)
        self._follow_dock()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API naming.
        if watched is self._dock and event.type() in (
            QEvent.Type.Move,
            QEvent.Type.Resize,
            QEvent.Type.Show,
            QEvent.Type.Hide,
        ):
            self._follow_dock()
        return False

    def _follow_dock(self) -> None:
        edge = self._dock.geometry()
        if edge.width() != self.width() or self.mask().isEmpty():
            self.setMask(_bank_region(edge.width()))
        self.setGeometry(edge.x(), edge.y() - _BANK_RISE, edge.width(), _BANK_RISE + _BANK_DROOP)
        self.setVisible(not self._dock.isHidden())
        self.raise_()

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802 - Qt API naming.
        key = (self.width(), self.devicePixelRatioF(), current_palette().mode)
        if self._drawn is None or self._drawn[0] != key:
            self._drawn = (key, _bank_pixmap(self.width(), self.devicePixelRatioF()))
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._drawn[1])
        painter.end()


def _transparent_pixmap(width: float, height: float, scale: float) -> QPixmap:
    pixmap = QPixmap(math.ceil(width * scale), math.ceil(height * scale))
    pixmap.setDevicePixelRatio(scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    return pixmap


def _bank_outline(width: int) -> tuple[QPainterPath, QPainterPath]:
    """Return the crest and the closed outline of drifts ``width`` wide.

    They are sums of sines, thinning out at both ends.
    """

    def crest(x: float) -> float:
        height = 6.5 + 2 * math.sin(x / 97 + 1) + 1.3 * math.sin(x / 41) + 0.7 * math.sin(x / 17)
        return _BANK_RISE - height * math.sqrt(min(1.0, x / 40, (width - x) / 40))

    def underside(x: float) -> float:
        droop = 2.6 + 1.5 * math.sin(x / 29 + 2) + 1.2 * math.sin(x / 11)
        return _BANK_RISE + max(0.5, droop) * min(1.0, x / 12, (width - x) / 12)

    # Every second pixel and the far end, so the outline closes at the edge.
    steps = [*range(0, width, 2), width]
    top = QPainterPath(QPointF(0, crest(0)))
    for x in steps[1:]:
        top.lineTo(x, crest(x))
    snow = QPainterPath(top)
    for x in reversed(steps):
        snow.lineTo(x, underside(x))
    snow.closeSubpath()
    return top, snow


def _bank_region(width: int) -> QRegion:
    """Return the pixels the bank draws on, with one to spare for its smoothed edges."""

    _top, snow = _bank_outline(width)
    region = QRegion(snow.toFillPolygon().toPolygon())
    # A region leaves out a polygon's right and bottom edges.
    region = region.united(region.translated(1, 0))
    return region.united(region.translated(0, -1)).united(region.translated(0, 1))


def _bank_pixmap(width: int, scale: float) -> QPixmap:
    top, snow = _bank_outline(width)
    colours = snow_colours()
    shading = QLinearGradient(0, 0, 0, _BANK_RISE + _BANK_DROOP)
    shading.setColorAt(0, QColor(colours.snow))
    shading.setColorAt(1, QColor(colours.shade))
    pixmap = _transparent_pixmap(width, _BANK_RISE + _BANK_DROOP, scale)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.fillPath(snow, shading)
    painter.setPen(QPen(QColor(colours.outline), 1))
    painter.drawPath(top)
    painter.end()
    return pixmap


class SnowFlurry(QWidget):
    """Snow falling over ``window`` for ``FLURRY_SECONDS``, fading in and out."""

    finished = Signal()

    def __init__(self, window: QMainWindow) -> None:
        super().__init__(window)
        self.setObjectName("snowFlurry")
        _let_mouse_through(self)
        self.setGeometry(window.rect())
        # Each flake: x and y as shares of the window, diameter, and phase of its sway.
        self._flakes = [
            (random.random(), random.random(), random.choice((3, 4, 5, 6)), random.uniform(0, 6.3))
            for _ in range(_FLAKE_COUNT)
        ]
        self._sprites = {size: self._sprite(size) for size in {flake[2] for flake in self._flakes}}
        self._elapsed = 0.0
        self._last_frame = monotonic()
        self._stalled = False
        self._timer = QTimer(self)
        self._timer.setInterval(_FRAME_MS)
        self._timer.timeout.connect(self._advance)
        self._timer.start()
        self._uncover_screen_painted_views()
        self.show()
        self.raise_()

    def _sprite(self, size: int) -> QPixmap:
        colours = snow_colours()
        pixmap = _transparent_pixmap(size + 2, size + 2, self.devicePixelRatioF())
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(colours.outline), 1))
        painter.setBrush(QColor(colours.snow))
        painter.drawEllipse(QRectF(1, 1, size, size))
        painter.end()
        return pixmap

    def _positions(self) -> list[tuple[QPointF, int]]:
        width, height = self.width(), self.height()
        return [
            (
                QPointF(
                    x * width + 8 * math.sin(self._elapsed * 2 + sway),
                    (y * height + self._elapsed * (30 + 20 * size)) % (height + size + 2)
                    - (size + 2),
                ),
                size,
            )
            for x, y, size, sway in self._flakes
        ]

    def _flake_region(self) -> QRegion:
        region = QRegion()
        for position, size in self._positions():
            region += QRect(
                position.toPoint(), self._sprites[size].deviceIndependentSize().toSize()
            )
        # A pixel each way for the rounding of a position between pixels.
        return region.united(region.translated(1, 1)).united(region.translated(-1, -1))

    def _advance(self) -> None:
        now = monotonic()
        old = self._flake_region()
        frame = now - self._last_frame
        self._last_frame = now
        # One stall pauses the snow. Slow frames count in full, so that snow which is
        # slow to draw still ends on time.
        if frame >= _STALL_SECONDS and not self._stalled:
            self._stalled = True
            frame = 0.0
        self._elapsed += frame
        window = self.window()
        if self._elapsed >= FLURRY_SECONDS or window.isMinimized() or window.isHidden():
            self.stop()
            return
        self.resize(window.size())
        self._uncover_screen_painted_views()
        self.update(old.united(self._flake_region()))

    def _uncover_screen_painted_views(self) -> None:
        # Checked at every frame: a page can build or scroll its view while it snows.
        views = screen_painted_region(self.window())
        mask = QRegion(self.rect()) - views if not views.isEmpty() else QRegion()
        if mask != self.mask():
            self.setMask(mask)

    def stop(self) -> None:
        """End the flurry now."""

        self._timer.stop()
        self.hide()
        self.finished.emit()
        self.deleteLater()

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802 - Qt API naming.
        painter = QPainter(self)
        fade = min(self._elapsed, FLURRY_SECONDS - self._elapsed) / _FADE_SECONDS
        painter.setOpacity(max(0.0, min(1.0, fade)))
        for position, size in self._positions():
            painter.drawPixmap(position, self._sprites[size])
        painter.end()


class SeasonalDecorations(QObject):
    """Show the release season's decorations on ``window`` as the user has chosen."""

    def __init__(
        self,
        window: QMainWindow,
        dock: QDockWidget,
        settings: QSettings,
        *,
        season: str = RELEASE_SEASON,
    ) -> None:
        super().__init__(window)
        self._window = window
        self._dock = dock
        self._settings = settings
        self._in_season = season == "winter"
        self._choice = load_decorations(settings)
        self._bank: SnowBank | None = None
        self._flurry: SnowFlurry | None = None
        self._settling = QTimer(self)
        self._settling.setInterval(_FRAME_MS)
        self._settling.timeout.connect(self._check_settled)
        self._settled_frames = 0
        self._last_check = 0.0
        self._show_bank()

    def add_menu(self, view_menu: QMenu) -> None:
        """Add ``Seasonal decorations`` to ``view_menu``, unless this season has none."""

        if not self._in_season:
            return
        menu = view_menu.addMenu("Seasonal &decorations")
        group = QActionGroup(menu)
        for choice, text in _MENU_ENTRIES:
            action = menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(choice == self._choice)
            action.triggered.connect(lambda _checked=False, choice=choice: self.choose(choice))
            group.addAction(action)

    def choose(self, choice: str) -> None:
        """Save ``choice`` and show it at once; choosing the animation plays it."""

        self._choice = choice
        self._settings.setValue(SEASONAL_DECORATIONS_KEY, choice)
        self._show_bank()
        self.play_flurry()

    def play_flurry(self) -> None:
        """Let it snow once the window has settled, if the user chose the animation.

        The first project's page builds its 3D viewer after its first paint and once
        PyVista is imported, which stalls the window and can turn its children native.
        """

        self._stop_flurry()
        if self._in_season and self._choice == DECORATIONS_ANIMATED:
            self._settled_frames = 0
            self._last_check = monotonic()
            self._settling.start()

    def _check_settled(self) -> None:
        now = monotonic()
        # While PyVista is imported in the background the project's 3D viewer is still to
        # be built, and building it would stall the snow.
        on_time = now - self._last_check < _LATE_FRAME_SECONDS and not pyvista_import_running()
        self._last_check = now
        self._settled_frames = self._settled_frames + 1 if on_time else 0
        if self._settled_frames < _SETTLED_FRAMES:
            return
        self._settling.stop()
        window = self._window
        if not window.isVisible() or window.isMinimized():
            return
        self._flurry = SnowFlurry(window)
        self._flurry.finished.connect(self._forget_flurry)

    def _show_bank(self) -> None:
        wanted = self._in_season and self._choice != DECORATIONS_OFF
        if wanted and self._bank is None:
            self._bank = SnowBank(self._window, self._dock)
        elif not wanted and self._bank is not None:
            self._bank.hide()
            self._bank.deleteLater()
            self._bank = None

    def _stop_flurry(self) -> None:
        self._settling.stop()
        if self._flurry is not None:
            self._flurry.stop()

    def _forget_flurry(self) -> None:
        self._flurry = None
