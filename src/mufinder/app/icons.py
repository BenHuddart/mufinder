"""MuFinder's icons: one outline family, Lucide, tinted from the theme.

Pages ask for an icon by its role (``icon("remove")``), never by file:
``_ROLE_FILES`` maps each role to a Lucide SVG bundled under
``mufinder/assets/icons`` with Lucide's licence. The only glyphs drawn in code
are the navigator's stage seals, MuFinder's own marks in the seal gold.

Every icon is served through :class:`_TintedIconEngine`, a ``QIconEngine`` that
paints at the size and device pixel ratio Qt asks for and reads the theme's
colours when it paints: the ink for a normal icon, ``text_disabled`` for a
disabled one. An icon made before a theme change therefore shows the new
theme's colours the next time it is painted, with no refresh code in the
widgets that hold it. Files are read on first use and cached.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from importlib.resources import files

from shiboken6 import isValid

from PySide6.QtCore import QByteArray, QLibraryInfo, QRectF, QSize, Qt, QVersionNumber
from PySide6.QtGui import QColor, QIcon, QIconEngine, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QWidget

#: Role -> Lucide file name (without ``.svg``) in ``mufinder/assets/icons``.
_ROLE_FILES: dict[str, str] = {
    "new_project": "file-plus",
    "open_project": "folder-open",
    "save_project": "save",
    "project_home": "house",
    "journal": "notebook-pen",
    "stale": "clock",
    "cluster": "server",
    "settings": "settings",
    "appearance_light": "sun",
    "appearance_dark": "moon",
    "appearance_system": "monitor",
    "help": "circle-question-mark",
    "help_quiet": "circle-question-mark",
    "info": "info",
    "warning": "triangle-alert",
    "error": "circle-x",
    "question": "circle-question-mark",
    "dismiss": "x",
    "remove": "x",
    "add": "plus",
    "subtract": "minus",
    "pop_out": "square-arrow-out-up-right",
    "chevron_up": "chevron-up",
    "chevron_down": "chevron-down",
    "chevron_left": "chevron-left",
    "chevron_right": "chevron-right",
    "reset_view": "house",
    "rotate_anticlockwise": "rotate-ccw",
    "rotate_clockwise": "rotate-cw",
    "back": "arrow-left",
    "forward": "arrow-right",
    "pan": "move",
    "zoom": "zoom-in",
    "save_figure": "save",
    "photo_mode": "camera",
}

#: Job status word -> Lucide file; any other word gets ``dot``.
_JOB_STATE_FILES: dict[str, str] = {
    "running": "play",
    "queued": "hourglass",
    "submitting": "arrow-up-from-line",
    "retrieving": "arrow-down-to-line",
    "failed": "circle-x",
    "stopped": "square",
    "cancelled": "ban",
}

ROLE_NAMES: tuple[str, ...] = tuple(_ROLE_FILES)
"""Every role :func:`icon` accepts."""

ICON_FILES: frozenset[str] = frozenset({*_ROLE_FILES.values(), *_JOB_STATE_FILES.values(), "dot"})
"""Every Lucide file the app uses: exactly the SVG files bundled."""

#: Roles drawn in another palette colour than the ink (``text_primary``): quiet
#: help in the muted text colour, and a message box's warning and error in the
#: theme's severity colours.
_ROLE_INKS: dict[str, str] = {
    "help_quiet": "text_muted",
    "warning": "warning",
    "error": "danger",
}

# Qt 6.8 changed ``QIconEngine.scaledPixmap`` to receive the logical size;
# earlier releases pass the size already multiplied by the scale.
_SCALED_PIXMAP_TAKES_LOGICAL_SIZE = QLibraryInfo.version() >= QVersionNumber(6, 8)

# How many renderings one engine keeps (sizes x modes x states).
_PIXMAP_CACHE_LIMIT = 16

# Clones Qt asked for when it detached a shared icon. Qt owns and deletes each
# one, but PySide does not take the Python object over, so it is kept alive
# here until Qt has deleted it; otherwise Python would free it under Qt.
_LIVE_CLONES: list[QIconEngine] = []

ColourKey = tuple[int, ...]
DrawGlyph = Callable[[QPainter, tuple[QColor, ...]], None]
Colours = Callable[[QIcon.Mode], tuple[QColor, ...]]


def icon_file(file_name: str):
    """Return the bundled SVG ``file_name`` (without ``.svg``) as a resource path."""

    return files("mufinder.assets").joinpath("icons", f"{file_name}.svg")


def role_file(role: str) -> str:
    """Return the Lucide file name a role is drawn from; ``KeyError`` for an unknown role."""

    return _ROLE_FILES[role]


@cache
def _svg_text(file_name: str) -> str:
    return icon_file(file_name).read_text(encoding="utf-8")


def _svg_drawer(file_name: str) -> DrawGlyph:
    """Draw a Lucide file on its 24-unit grid with ``currentColor`` set to the ink."""

    def draw(painter: QPainter, colours: tuple[QColor, ...]) -> None:
        from PySide6.QtSvg import QSvgRenderer

        svg = _svg_text(file_name).replace("currentColor", colours[0].name())
        QSvgRenderer(QByteArray(svg.encode("utf-8"))).render(painter, QRectF(0, 0, 24, 24))

    return draw


class _TintedIconEngine(QIconEngine):
    """Paint one glyph at the requested size and scale in the current colours.

    ``colours`` is called with the icon mode at paint time, so a theme change
    reaches every existing icon. Renderings are cached per physical size,
    scale, mode, state and colour set; a change of colours makes the old
    renderings unreachable and they are dropped.
    """

    def __init__(self, draw: DrawGlyph, grid: float, colours: Colours) -> None:
        super().__init__()
        self._draw = draw
        self._grid = grid
        self._colours = colours
        self._cache: dict[tuple[int, int, float, int, int, ColourKey], QPixmap] = {}

    def clone(self) -> QIconEngine:
        _LIVE_CLONES[:] = [engine for engine in _LIVE_CLONES if isValid(engine)]
        engine = _TintedIconEngine(self._draw, self._grid, self._colours)
        _LIVE_CLONES.append(engine)
        return engine

    def pixmap(self, size: QSize, mode: QIcon.Mode, state: QIcon.State) -> QPixmap:
        return self._render(size, mode, state, 1.0)

    def scaledPixmap(
        self, size: QSize, mode: QIcon.Mode, state: QIcon.State, scale: float
    ) -> QPixmap:
        logical = size if _SCALED_PIXMAP_TAKES_LOGICAL_SIZE else size / max(scale, 1.0)
        return self._render(logical, mode, state, max(scale, 1.0))

    def paint(self, painter: QPainter, rect, mode: QIcon.Mode, state: QIcon.State) -> None:
        scale = painter.device().devicePixelRatioF() if painter.device() is not None else 1.0
        rendered = self._render(rect.size(), mode, state, max(scale, 1.0))
        painter.drawPixmap(rect, rendered)

    def _render(self, size: QSize, mode: QIcon.Mode, state: QIcon.State, scale: float) -> QPixmap:
        width = max(1, round(size.width() * scale))
        height = max(1, round(size.height() * scale))
        colours = self._colours(mode)
        key = (
            width,
            height,
            scale,
            int(mode.value),
            int(state.value),
            tuple(colour.rgba() for colour in colours),
        )
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        pixmap = QPixmap(width, height)
        pixmap.fill(Qt.GlobalColor.transparent)
        side = min(width, height)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.translate((width - side) / 2.0, (height - side) / 2.0)
        painter.scale(side / self._grid, side / self._grid)
        self._draw(painter, colours)
        painter.end()
        pixmap.setDevicePixelRatio(scale)

        if len(self._cache) >= _PIXMAP_CACHE_LIMIT:
            self._cache.clear()
        self._cache[key] = pixmap
        return pixmap


# One icon per role, shared by every widget that shows it: the engine reads the
# colours when it paints, so a shared icon follows the theme, and its rendering
# cache serves every widget.
_SHARED_ICONS: dict[str, QIcon] = {}


def _tint(ink: Callable[[], QColor]) -> Colours:
    """The ink for a normal icon, the theme's disabled text colour for a disabled one."""

    def colours(mode: QIcon.Mode) -> tuple[QColor, ...]:
        from mufinder.app.theme import current_palette

        if mode == QIcon.Mode.Disabled:
            return (QColor(current_palette().text_disabled),)
        return (ink(),)

    return colours


def _palette_colour(name: str) -> Callable[[], QColor]:
    def colour() -> QColor:
        from mufinder.app.theme import current_palette

        return QColor(getattr(current_palette(), name))

    return colour


def _shared_svg_icon(key: str, file_name: str, ink: Callable[[], QColor]) -> QIcon:
    if QApplication.instance() is None:
        return QIcon()
    cached = _SHARED_ICONS.get(key)
    if cached is None:
        cached = QIcon(_TintedIconEngine(_svg_drawer(file_name), 24.0, _tint(ink)))
        _SHARED_ICONS[key] = cached
    return QIcon(cached)


def icon(role: str) -> QIcon:
    """Return the icon for ``role``, tinted with the theme's ink.

    Raises ``KeyError`` for a role not in ``ROLE_NAMES``, so a misspelt role
    fails where it is asked for instead of showing a blank button.
    """

    file_name = _ROLE_FILES[role]
    return _shared_svg_icon(role, file_name, _palette_colour(_ROLE_INKS.get(role, "text_primary")))


def disclosure_icon(expanded: bool, *, quiet: bool = False) -> QIcon:
    """Return the chevron of a show/hide toggle: down when open, right when folded.

    ``quiet`` draws it in the muted text colour, for a chevron beside muted text.
    """

    role = "chevron_down" if expanded else "chevron_right"
    if not quiet:
        return icon(role)
    return _shared_svg_icon(f"{role}:quiet", _ROLE_FILES[role], _palette_colour("text_muted"))


class IconLabel(QWidget):
    """An icon on its own, not a button, such as a card's disclosure chevron.

    It paints its icon each time it is drawn, so it follows a theme change like
    an icon on a button. ``side`` is the icon's logical size in pixels.
    """

    def __init__(self, shown: QIcon, side: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._icon = shown
        self._side = side
        self.setFixedSize(side, side)

    def set_icon(self, shown: QIcon) -> None:
        self._icon = shown
        self.update()

    def shown_icon(self) -> QIcon:
        """Return the icon the label shows."""

        return self._icon

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API naming.
        return QSize(self._side, self._side)

    def paintEvent(self, _event: object) -> None:  # noqa: N802 - Qt API naming.
        painter = QPainter(self)
        self._icon.paint(painter, self.rect())
        painter.end()


def job_state_icon(word: str) -> QIcon:
    """Return the icon for a job status word, drawn in that state's colour.

    The Job Dashboard's summary shows it beside each count. Each state has its
    own shape (a play triangle for ``running``, a square for ``stopped``), so the
    icon tells the states apart without its colour. A word with no icon of its
    own gets a dot.
    """

    def ink() -> QColor:
        from mufinder.app.theme import status_color

        return status_color(word)

    return _shared_svg_icon(f"job_state:{word}", _JOB_STATE_FILES.get(word, "dot"), ink)


#: The seal of each stage state, by the names ``workflow_stage_icon`` accepts.
_STAGE_SEALS: dict[str, str] = {
    "completed": "stage_completed",
    "complete": "stage_completed",
    "in_progress": "stage_under_way",
}


def workflow_stage_icon(state: str) -> QIcon:
    """Return the seal of a workflow stage's state.

    ``"completed"`` (or ``"complete"``) is the gold seal with a tick,
    ``"in_progress"`` the half-filled seal of a stage under way, and anything
    else (``"incomplete"``, ``"not_started"``) the dotted ring of a stage not
    started.
    """

    key = _STAGE_SEALS.get(state.strip().lower(), "stage_pending")
    cached = _SHARED_ICONS.get(key)
    if cached is None:
        draw = {
            "stage_completed": _draw_stage_completed,
            "stage_under_way": _draw_stage_under_way,
            "stage_pending": _draw_stage_pending,
        }[key]
        cached = QIcon(_TintedIconEngine(draw, 16.0, _stage_colours))
        _SHARED_ICONS[key] = cached
    return QIcon(cached)


def _stage_colours(_mode: QIcon.Mode) -> tuple[QColor, ...]:
    """Edge, fill, complete and pending colours from the MuFinder theme palette."""

    from mufinder.app.theme import current_palette

    palette = current_palette()
    return (
        QColor(palette.border),
        QColor(palette.bg_surface),
        QColor(palette.seal_gold),
        QColor(palette.text_muted),
    )


def _draw_stage_completed(painter: QPainter, colours: tuple[QColor, ...]) -> None:
    edge, fill, complete, _pending = colours
    painter.setPen(QPen(edge, 1.1))
    painter.setBrush(complete)
    painter.drawEllipse(QRectF(2, 2, 12, 12))
    painter.setPen(QPen(fill, 1.7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    seal = QPainterPath()
    seal.moveTo(5.0, 8.0)
    seal.lineTo(7.0, 10.2)
    seal.lineTo(11.0, 5.8)
    painter.drawPath(seal)


def _draw_stage_under_way(painter: QPainter, colours: tuple[QColor, ...]) -> None:
    """A gold ring, its left half filled: the seal of a stage that has started."""

    _edge, fill, complete, _pending = colours
    disc = QRectF(2.5, 2.5, 11, 11)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(fill)
    painter.drawEllipse(disc)
    painter.setBrush(complete)
    # Qt angles are sixteenths of a degree, anticlockwise from three o'clock.
    painter.drawPie(disc, 90 * 16, 180 * 16)
    painter.setPen(QPen(complete, 1.3))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawEllipse(disc)


def _draw_stage_pending(painter: QPainter, colours: tuple[QColor, ...]) -> None:
    _edge, fill, _complete, pending = colours
    painter.setPen(QPen(pending, 1.3, Qt.PenStyle.DotLine, Qt.PenCapStyle.RoundCap))
    painter.setBrush(fill)
    painter.drawEllipse(QRectF(3, 3, 10, 10))
