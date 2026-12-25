"""Centralized theme and palette helpers for MuFinder UI."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from importlib.resources import files
import logging
from functools import lru_cache
from pathlib import Path
import sys
import tempfile
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QEvent, QMargins, QObject, QRect, QRectF, QSettings, QSize, Qt
from PySide6.QtGui import (
    QColor,
    QBrush,
    QFont,
    QFontDatabase,
    QFontMetrics,
    QGuiApplication,
    QIcon,
    QKeyEvent,
    QPainter,
    QPalette,
    QPen,
    QPixmap,
    QRegion,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QAbstractScrollArea,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QProxyStyle,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QScrollBar,
    QSlider,
    QStyle,
    QStyleOptionButton,
    QStyleOptionViewItem,
    QTabBar,
    QTableWidget,
    QTabWidget,
    QToolButton,
    QToolTip,
    QTreeWidget,
    QWidget,
)
import shiboken6

from mufinder.domain.charge_states import CHARGE_STATE_BADGES, MUONIUM_CHARGE_STATE

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.legend import Legend

THEME_LIGHT = "light"
THEME_DARK = "dark"
THEME_SYSTEM = "system"
THEME_MODE_KEY = "ui/theme_mode"

# Base Qt style shared across platforms. Fusion renders identically on macOS,
# Windows, and Linux, giving the stylesheet one predictable baseline to sit on
# instead of each OS's native style (which leaks through on unstyled controls).
_BASE_STYLE = "Fusion"

# Bundled families MuFinder ships so typography is identical on every OS rather
# than depending on whatever fonts the host happens to have installed.
_BUNDLED_BODY_FAMILY = "Inter"
_BUNDLED_HEADING_FAMILY = "Fraunces"


def _bundled_font_dir() -> Path:
    """Return the directory holding MuFinder's bundled font files."""

    return Path(str(files("mufinder.assets").joinpath("fonts")))


def ensure_fonts_loaded() -> None:
    """Register MuFinder's bundled fonts with the Qt font database.

    Idempotent and safe to call repeatedly; it is a no-op until a Qt
    application object exists (the font database requires one), and a no-op
    once the bundled fonts have been registered. Loading the fonts ourselves
    guarantees the Inter/Fraunces families are present on every platform, so
    the UI never silently falls back to host system fonts.

    The bundled files are always registered on first run rather than skipped
    when a host font happens to share the family name: that keeps the exact,
    pinned weights MuFinder ships in control of the look, and avoids enumerating
    the whole font database on every call from the hot ``*_font_family`` paths.
    """

    global _FONTS_LOADED

    if _FONTS_LOADED or QGuiApplication.instance() is None:
        return

    font_dir = _bundled_font_dir()
    font_paths = sorted(font_dir.glob("*.ttf")) if font_dir.is_dir() else []
    if not font_paths:
        # A missing fonts directory means a broken packaged build (the
        # installer dropped mufinder/assets/fonts): the UI silently falls
        # back to host fonts, so make the regression visible in the log.
        logging.getLogger(__name__).warning(
            "Bundled fonts not found at %s; falling back to system fonts. "
            "Packaged builds must ship mufinder/assets/fonts.",
            font_dir,
        )
        return
    for font_path in font_paths:
        QFontDatabase.addApplicationFont(str(font_path))
    _FONTS_LOADED = True


def _first_available_font(candidates: tuple[str, ...], fallback: str | None = None) -> str:
    available = {family.casefold(): family for family in QFontDatabase.families()}
    for candidate in candidates:
        matched = available.get(candidate.casefold())
        if matched is not None:
            return matched

    if fallback is not None:
        matched = available.get(fallback.casefold())
        if matched is not None:
            return matched

    app = QGuiApplication.instance()
    if app is not None and app.font().family().strip():
        return app.font().family().strip()

    families = QFontDatabase.families()
    if families:
        return families[0]

    return "Helvetica"


def body_font_family() -> str:
    """Return preferred body font family available on this system."""

    ensure_fonts_loaded()
    return _first_available_font(
        (_BUNDLED_BODY_FAMILY, "Helvetica Neue", "Arial"), fallback="Helvetica"
    )


def heading_font_family() -> str:
    """Return preferred heading font family available on this system."""

    ensure_fonts_loaded()
    return _first_available_font(
        (_BUNDLED_HEADING_FAMILY, "Playfair Display", "Libre Baskerville", "Georgia", "Serif"),
        fallback=body_font_family(),
    )


def adjust_font_size(font: QFont, delta: int, *, minimum: int = 1) -> None:
    """Adjust ``font``'s size by ``delta`` in whichever unit it is sized.

    The application default font is sized in pixels (see ``apply_theme``), so
    ``pointSize()`` returns -1 for fonts derived from it and naive
    ``setPointSize(pointSize() + delta)`` arithmetic silently stops applying
    (or worse, clamps to an absolute point size). This helper applies the
    delta to the pixel or point size, whichever the font actually carries.
    """

    pixel = font.pixelSize()
    if pixel > 0:
        font.setPixelSize(max(minimum, pixel + delta))
        return
    point = font.pointSize()
    if point > 0:
        font.setPointSize(max(minimum, point + delta))


@dataclass(frozen=True, slots=True)
class TypeScale:
    """Font sizes in pixels, smallest first."""

    caption: int = 11
    body: int = 13
    emphasis: int = 15
    section: int = 18
    page: int = 28


@dataclass(frozen=True, slots=True)
class SpacingScale:
    """Padding, margins and gaps in pixels, smallest first."""

    xs: int = 4
    sm: int = 8
    md: int = 12
    lg: int = 16
    xl: int = 24


@dataclass(frozen=True, slots=True)
class RadiusScale:
    """Corner radii in pixels. A square corner is ``0px``."""

    control: int = 6
    card: int = 10


@dataclass(frozen=True, slots=True)
class RoundShapeRadii:
    """Radii that draw a round shape: half its side, set by its size and not a scale step."""

    journal_stamp: int = 5
    slider_groove: int = 7
    radio_indicator: int = 9
    help_button: int = 12
    slider_handle: int = 13


TYPE_SCALE = TypeScale()
SPACING = SpacingScale()
RADIUS = RadiusScale()
ROUND_RADIUS = RoundShapeRadii()

# The room a combo box and a spin box keep for their arrow buttons (24 and 22 px wide).
_COMBO_ARROW_GUTTER = 28
_SPIN_ARROW_GUTTER = 30

# A standard push button's height in pixels, so its click target does not depend
# on the padding step. Larger text grows it past this.
_STANDARD_BUTTON_HEIGHT = 28
_FOCUS_RING_WIDTH = 2
_FOCUS_RING_NAME = "mufinderFocusRing"
_FOCUS_RING_KEYLINE = 1
# The dynamic property that marks a page's one main action, and its outline's width.
MAIN_ACTION_PROPERTY = "mainAction"
_MAIN_ACTION_OUTLINE = 2
# How far a ring reaches into a scroll area, whose rounded corners go a pixel further in.
_FOCUS_RING_BAND = _FOCUS_RING_WIDTH + _FOCUS_RING_KEYLINE + 1
_TAB_GAP = 4
_GAPPED_TAB_WIDGETS = (
    "mufinderTabs",
    "jobTableTabs",
    "analysisWorkspaceTabs",
    "quantumAnalysisTabs",
)

# The general font each platform's desktop ships with, in pixels: 13 pt at
# 72 dpi on macOS, 9 pt at 96 dpi on Windows, and 11 pt at 96 dpi on GNOME, the
# largest of the common Linux defaults, so no default Linux desktop is scaled.
_DEFAULT_SYSTEM_TEXT_PX = {"darwin": 13.0, "win32": 12.0}
_DEFAULT_SYSTEM_TEXT_PX_ELSEWHERE = 44.0 / 3.0
_MAX_TEXT_SCALE = 2.0
_CURRENT_TYPE_SCALE = TYPE_SCALE


def text_scale() -> float:
    """Return how far the desktop's text size is above the usual default, from 1 to 2.

    A smaller desktop font leaves MuFinder at its designed sizes, so the type
    scale's smallest step stays readable and a default desktop renders the same
    on every platform.
    """

    if not isinstance(QGuiApplication.instance(), QGuiApplication):
        return 1.0
    font = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont)
    pixels = float(font.pixelSize())
    if pixels <= 0:
        screen = QGuiApplication.primaryScreen()
        dpi = screen.logicalDotsPerInch() if screen is not None else 96.0
        pixels = font.pointSizeF() * dpi / 72.0
    default = _DEFAULT_SYSTEM_TEXT_PX.get(sys.platform, _DEFAULT_SYSTEM_TEXT_PX_ELSEWHERE)
    return max(1.0, min(_MAX_TEXT_SCALE, pixels / default))


def type_scale() -> TypeScale:
    """Return the type scale in use, fixed when a theme is applied (see ``text_scale``)."""

    return _CURRENT_TYPE_SCALE


def scaled_to_text(pixels: int) -> int:
    """Return a width set for the designed text size, at the type scale in use."""

    return round(pixels * type_scale().caption / TYPE_SCALE.caption)


def _scaled_type_scale(factor: float) -> TypeScale:
    return TypeScale(
        caption=round(TYPE_SCALE.caption * factor),
        body=round(TYPE_SCALE.body * factor),
        emphasis=round(TYPE_SCALE.emphasis * factor),
        section=round(TYPE_SCALE.section * factor),
        page=round(TYPE_SCALE.page * factor),
    )


def page_margins() -> QMargins:
    """Return the margins of a page or a dialog's content."""

    return QMargins(SPACING.md, SPACING.md, SPACING.md, SPACING.md)


def set_progress_bar_state(bar: QWidget, state: str) -> None:
    """Draw a themed progress bar as ``active``, ``complete`` or ``warning``."""

    bar.setProperty("generationState", state)
    refresh_widget_style(bar)


def card_margins() -> QMargins:
    """Return the margins inside a card or a group of controls."""

    return QMargins(SPACING.md, SPACING.sm, SPACING.md, SPACING.sm)


def form_spacing() -> int:
    """Return the gap between the rows and controls of a form."""

    return SPACING.sm


def _arrow_asset_path(direction: str, colour: str) -> str:
    """Return a temporary SVG asset path for a themed arrow glyph.

    The path is returned with forward slashes: it is interpolated into
    stylesheet ``url("…")`` values, where Qt's CSS parser treats a backslash
    as an escape character. Windows-native separators would not only break
    the image reference but corrupt parsing of every rule that follows it.
    """

    normalized = colour.lower().replace("#", "")
    asset_dir = Path(tempfile.gettempdir()) / "mufinder-theme-assets"
    asset_dir.mkdir(parents=True, exist_ok=True)
    filename = asset_dir / f"arrow-{direction}-{normalized}.svg"
    if not filename.exists():
        if direction == "down":
            points = "2,3 10,3 6,8"
        elif direction == "right":
            points = "3,2 3,10 8,6"
        elif direction == "left":
            points = "9,2 9,10 4,6"
        else:
            points = "2,8 10,8 6,3"
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 12 12">'
            f'<polygon points="{points}" fill="{colour}"/>'
            "</svg>"
        )
        filename.write_text(svg, encoding="utf-8")
    return filename.as_posix()


def _indicator_glyph_path(kind: str, colour: str) -> str:
    """Return a temporary SVG asset path for a checkbox/radio indicator glyph.

    ``kind`` is one of ``check`` (tick mark), ``dot`` (filled radio dot), or
    ``dash`` (indeterminate checkbox). Styling a Qt ``::indicator`` via the
    stylesheet replaces the native glyph, so we supply our own here to keep the
    indicators identical on every platform and tinted to the MuFinder palette.
    Returned with forward slashes for the same ``url("…")`` escaping reason as
    :func:`_arrow_asset_path`.
    """

    normalized = colour.lower().replace("#", "")
    asset_dir = Path(tempfile.gettempdir()) / "mufinder-theme-assets"
    asset_dir.mkdir(parents=True, exist_ok=True)
    filename = asset_dir / f"indicator-{kind}-{normalized}.svg"
    if not filename.exists():
        if kind == "check":
            body = (
                f'<path d="M4 8.5 L7 11.2 L12.4 5" fill="none" stroke="{colour}" '
                'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
            )
        elif kind == "dash":
            body = (
                f'<line x1="4.5" y1="8" x2="11.5" y2="8" stroke="{colour}" '
                'stroke-width="2" stroke-linecap="round"/>'
            )
        else:  # dot
            body = f'<circle cx="8" cy="8" r="4" fill="{colour}"/>'
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16">'
            f"{body}</svg>"
        )
        filename.write_text(svg, encoding="utf-8")
    return filename.as_posix()


@dataclass(frozen=True, slots=True)
class MuFinderPalette:
    """Named UI colors for a single MuFinder appearance mode.

    Every text colour reads at 4.5:1 or more, and ``border`` and ``seal_gold``
    at 3:1 or more, on ``bg_primary``, ``bg_surface`` and ``bg_surface_alt``;
    ``text_disabled``, the text of a disabled control, is exempt from 4.5:1
    and kept at 3:1, lighter than ``text_muted`` in light mode and darker in
    dark mode. ``tests/app/test_theme.py`` (``CONTRAST_PAIRS``) checks them.
    """

    mode: str
    bg_primary: str
    bg_surface: str
    bg_surface_alt: str
    border: str
    text_primary: str
    text_muted: str
    text_disabled: str
    accent: str
    accent_hover: str
    accent_pressed: str
    seal_gold: str
    success: str
    warning: str
    danger: str
    status_ready: str
    status_defined: str
    status_submitting: str
    status_queued: str
    status_running: str
    status_retrieving: str
    status_stopped: str
    status_completed: str
    status_failed: str
    status_cancelled: str


def light_palette() -> MuFinderPalette:
    """Return the default light-mode palette."""

    return MuFinderPalette(
        mode=THEME_LIGHT,
        bg_primary="#F5EDE0",
        bg_surface="#FDF6EC",
        bg_surface_alt="#EDE0CE",
        border="#927C60",
        text_primary="#2C2418",
        text_muted="#6F614F",
        text_disabled="#8C7D6B",
        accent="#C21B1B",
        accent_hover="#A71919",
        accent_pressed="#8A1414",
        seal_gold="#A37604",
        success="#146C43",
        warning="#8F5604",
        danger="#A8030E",
        status_ready="#0268A0",
        status_defined="#454F5D",
        status_submitting="#1B58DF",
        status_queued="#8F5604",
        status_running="#1B58DF",
        status_retrieving="#7631E6",
        status_stopped="#9F4804",
        status_completed="#027132",
        status_failed="#A8030E",
        status_cancelled="#5C6371",
    )


def dark_palette() -> MuFinderPalette:
    """Return the default dark-mode palette."""

    return MuFinderPalette(
        mode=THEME_DARK,
        bg_primary="#0D1B2A",
        bg_surface="#1B2838",
        bg_surface_alt="#243447",
        border="#6A7F99",
        text_primary="#F0E6D3",
        text_muted="#A79B8B",
        text_disabled="#867B6B",
        accent="#E8A838",
        accent_hover="#D49530",
        accent_pressed="#C08528",
        seal_gold="#D4A853",
        success="#34D399",
        warning="#F59E0B",
        danger="#F97272",
        status_ready="#7DD3FC",
        status_defined="#A5B4FC",
        status_submitting="#60A5FA",
        status_queued="#FBBF24",
        status_running="#60A5FA",
        status_retrieving="#C4B5FD",
        status_stopped="#FBBF24",
        status_completed="#4ADE80",
        status_failed="#F97272",
        status_cancelled="#9CA3AF",
    )


def _relative_luminance(colour: str) -> float:
    channels = [int(colour.lstrip("#")[index : index + 2], 16) / 255 for index in (0, 2, 4)]
    red, green, blue = (
        value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4
        for value in channels
    )
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _contrast_ratio(first: str, second: str) -> float:
    lighter, darker = sorted(
        (_relative_luminance(first), _relative_luminance(second)), reverse=True
    )
    return (lighter + 0.05) / (darker + 0.05)


def text_on_accent(p: MuFinderPalette) -> str:
    """Return the colour of text and glyphs drawn on an ``accent`` fill.

    It is the palette's lightest or darkest surface, whichever reads better on
    the accent: a highlighted menu item and a ticked box's check use it.
    """

    return max((p.bg_surface, p.bg_primary), key=lambda ink: _contrast_ratio(ink, p.accent))


@lru_cache(maxsize=256)
def _mixed_colour(colour: str, other: str, share: float) -> str:
    """Return ``share`` of ``colour`` over ``other``."""

    channels = (
        round(
            share * int(colour.lstrip("#")[index : index + 2], 16)
            + (1.0 - share) * int(other.lstrip("#")[index : index + 2], 16)
        )
        for index in (0, 2, 4)
    )
    return "#" + "".join(f"{channel:02X}" for channel in channels)


@dataclass(frozen=True, slots=True)
class NavigatorMetrics:
    """Sizes of the project navigator's rows in pixels.

    ``indent_step`` is how far each level of a row sits right of its parent's;
    ``seal`` is the side of a stage's seal and the shell rows' icons;
    ``selection_bar`` is the width of the accent bar at the selected row's left
    edge; ``rail`` is the width of the line that joins a phase's seals.
    """

    indent_step: int = 14
    seal: int = 16
    selection_bar: int = 3
    rail: int = 1


NAVIGATOR_METRICS = NavigatorMetrics()


@dataclass(frozen=True, slots=True)
class NavigatorColours:
    """The project navigator's colours in one appearance.

    ``selected_fill`` tints the selected row and ``hover_fill``, lighter, the
    row under the pointer; ``selection_bar`` marks the selected row's left
    edge. ``text`` is a row's label, ``quiet_text`` an optional stage's label
    until it starts and a row's second line (``text`` on the selected row,
    where the muted colour is too faint), and ``heading_text`` a phase heading. ``rail`` joins the
    seals of a phase.
    """

    selected_fill: str
    hover_fill: str
    selection_bar: str
    text: str
    quiet_text: str
    heading_text: str
    rail: str


def navigator_heading_font(base: QFont) -> QFont:
    """Return the font of a navigator phase heading: caption size, semibold."""

    heading = QFont(base)
    heading.setPixelSize(type_scale().caption)
    heading.setWeight(QFont.Weight.DemiBold)
    return heading


def navigator_detail_font(base: QFont) -> QFont:
    """Return the font of a navigator row's second line: caption size, regular weight."""

    detail = QFont(base)
    detail.setPixelSize(type_scale().caption)
    detail.setBold(False)
    return detail


def navigator_row_font(base: QFont, *, selected: bool) -> QFont:
    """Return the font of a navigator row's label: bold when the row is selected."""

    font = QFont(base)
    font.setBold(selected)
    return font


def navigator_colours(palette: MuFinderPalette | None = None) -> NavigatorColours:
    """Return the navigator's colours for ``palette``, by default the current one.

    The selected and hovered rows are the accent mixed into the panel's
    surface, so the label keeps its own colour and contrast in both themes.
    """

    p = palette or current_palette()
    selected_share, hover_share = (0.22, 0.06) if p.mode == THEME_DARK else (0.13, 0.04)
    return NavigatorColours(
        selected_fill=_mixed_colour(p.accent, p.bg_surface, selected_share),
        hover_fill=_mixed_colour(p.accent, p.bg_surface, hover_share),
        selection_bar=p.accent,
        text=p.text_primary,
        quiet_text=p.text_muted,
        heading_text=p.text_muted,
        rail=p.border,
    )


def selected_row_fill(palette: MuFinderPalette | None = None) -> str:
    """Return the fill of a selected table, tree or list row, by default in the current theme.

    It is the accent mixed into the table's surface, as strongly as every text
    colour drawn in a cell, the job-state colours included, stays readable on.
    """

    p = palette or current_palette()
    return _mixed_colour(p.accent, p.bg_surface, 0.09 if p.mode == THEME_DARK else 0.13)


def selected_row_underline(palette: MuFinderPalette | None = None) -> str:
    """Return the line under a selected row of a striped table: a softened accent, at 3:1."""

    p = palette or current_palette()
    return _mixed_colour(p.accent, p.bg_surface, 0.75)


@dataclass(frozen=True, slots=True)
class ProgressBarColours:
    """The filled part of a themed progress bar and the text drawn over it."""

    chunk: str
    text: str


def progress_bar_colours(p: MuFinderPalette) -> dict[str, ProgressBarColours]:
    """Return the colours of each state of a themed progress bar, with text at 4.5:1 or better.

    A running bar's one text colour lies over both its filled part and its empty track,
    so the filled part is the accent faded toward the track until the text reads on it.
    A finished bar is all filled part, so its text is whichever of the two ink colours
    reads better on it.
    """

    share = 1.0
    while share > 0.0 and (
        _contrast_ratio(p.text_primary, _mixed_colour(p.accent, p.bg_surface_alt, share)) < 4.5
    ):
        share -= 0.05

    def on(fill: str) -> str:
        return max((p.text_primary, p.bg_surface), key=lambda ink: _contrast_ratio(ink, fill))

    return {
        "active": ProgressBarColours(
            _mixed_colour(p.accent, p.bg_surface_alt, share), p.text_primary
        ),
        "complete": ProgressBarColours(p.success, on(p.success)),
        "warning": ProgressBarColours(p.warning, on(p.warning)),
    }


@dataclass(frozen=True, slots=True)
class ActiveToggleColours:
    """Colours of an active toggle button, with readable ink over its fill."""

    fill: str
    hover_fill: str
    text: str


def active_toggle_colours(p: MuFinderPalette) -> ActiveToggleColours:
    """Return the fill, hover fill and ink of an active toggle button for ``p``.

    The ink is whichever of ``p.text_primary`` and ``p.bg_surface`` gives the
    higher contrast on ``p.success`` (at least 4.5:1 in both light and dark
    themes), and ``hover_fill`` shifts slightly away from that ink so hovering
    keeps full legibility.
    """

    fill = p.success
    ink = max((p.text_primary, p.bg_surface), key=lambda colour: _contrast_ratio(colour, fill))
    away = p.text_primary if ink == p.bg_surface else p.bg_surface
    return ActiveToggleColours(
        fill=fill,
        hover_fill=_mixed_colour(fill, away, 0.88),
        text=ink,
    )


@dataclass(frozen=True, slots=True)
class DefaultButtonColours:
    """Colours of a dialog's default button, the one Enter presses."""

    fill: str
    hover_fill: str
    pressed_fill: str
    text: str


def default_button_colours(p: MuFinderPalette) -> DefaultButtonColours:
    """Return the fills and ink of a dialog's default button for ``p``.

    The dark theme fills it with the accent. The light theme's accent is red, and a red
    safe answer (``Don't cancel``, ``Save``) would read as the dangerous one, so there the
    fill is ``p.text_primary``, lightening towards the surface on hover and press.
    """

    if p.mode == THEME_DARK:
        return DefaultButtonColours(p.accent, p.accent_hover, p.accent_pressed, text_on_accent(p))
    return DefaultButtonColours(
        fill=p.text_primary,
        hover_fill=_mixed_colour(p.text_primary, p.bg_surface, 0.85),
        pressed_fill=_mixed_colour(p.text_primary, p.bg_surface, 0.72),
        text=p.bg_surface,
    )


@dataclass(frozen=True, slots=True)
class TemplateEditorColours:
    """Colours of the job script template editor and its preview.

    ``variable_fill`` tints a known ``{{name}}`` and ``value_fill`` a value the
    preview filled in; ``unknown`` underlines and colours a ``{{…}}`` that
    names no variable. ``comment`` is a shell comment, ``omitted`` a preview
    line left out of the script, and ``use_fill`` the uses of the variable
    selected in the list. ``line_number`` and ``gutter_fill`` draw the line
    numbers; ``error``, ``warning`` and ``information`` the messages.
    """

    variable_fill: str
    value_fill: str
    unknown: str
    comment: str
    omitted: str
    use_fill: str
    line_number: str
    gutter_fill: str
    error: str
    warning: str
    information: str


def template_editor_colours(palette: MuFinderPalette | None = None) -> TemplateEditorColours:
    """Return the template editor's colours for ``palette``, by default the current one.

    The fills mix a status colour into the editor's surface, so the text
    over them keeps its own colour and contrast in both themes.
    """

    p = palette or current_palette()
    share = 0.30 if p.mode == THEME_DARK else 0.16
    return TemplateEditorColours(
        variable_fill=_mixed_colour(p.status_ready, p.bg_surface, share),
        value_fill=_mixed_colour(p.success, p.bg_surface, share),
        unknown=p.danger,
        comment=p.text_muted,
        omitted=p.text_muted,
        use_fill=_mixed_colour(p.seal_gold, p.bg_surface, share * 2),
        line_number=p.text_muted,
        gutter_fill=p.bg_surface_alt,
        error=p.danger,
        warning=p.warning,
        information=p.text_muted,
    )


@dataclass(frozen=True)
class _AppliedThemeState:
    """Snapshot of the last theme state installed by :func:`apply_theme`."""

    app: QApplication
    mode: str
    type_scale: TypeScale
    stylesheet: str
    app_palette: QPalette
    tooltip_palette: QPalette
    font: QFont


_CURRENT_PALETTE: MuFinderPalette = light_palette()
_TABLE_CORNER_STYLER: "_TableCornerStyler | None" = None
_FOCUS_RING_TRACKER: "_FocusRingTracker | None" = None
_BASE_STYLE_APP: "QApplication | None" = None
_BASE_STYLE_INSTANCE: "_MuFinderStyle | None" = None
_FONTS_LOADED: bool = False
_APPLIED_THEME_STATE: _AppliedThemeState | None = None


def _repolish_widget(widget: QWidget) -> None:
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def refresh_widget_style(widget: QWidget) -> None:
    """Refresh stylesheet-dependent state after dynamic properties change."""

    _repolish_widget(widget)


def mark_main_action(button: QPushButton) -> None:
    """Mark ``button`` as its page's one main action: an accent outline, heavier text.

    Pages only: in a dialog the default button, the one Enter presses, is marked by a
    fill instead, with no call needed. Never mark a destructive button.
    """

    button.setProperty(MAIN_ACTION_PROPERTY, True)
    _repolish_widget(button)


class _TableCornerStyler(QObject):
    """Toggle item-view corner styling based on scrollbar/header visibility.

    The styler watches only the item views attached to it (and their vertical
    scroll bars), never the whole application: an application-wide Python event
    filter runs for every Qt event on every object and dominated the cost of
    building the main window. Views are attached where they are created, through
    ``track_item_view_corners`` (called by the shared table helpers), and
    ``attach_existing_tables`` sweeps up any view that predates the styler.
    """

    _TABLE_WATCH_EVENTS = {
        QEvent.Type.Show,
        QEvent.Type.Resize,
        QEvent.Type.LayoutRequest,
        QEvent.Type.StyleChange,
    }
    _BAR_WATCH_EVENTS = {
        QEvent.Type.Show,
        QEvent.Type.Hide,
        QEvent.Type.Resize,
    }
    _WATCH_EVENTS = _TABLE_WATCH_EVENTS | _BAR_WATCH_EVENTS

    def __init__(self, app: QApplication) -> None:
        super().__init__(app)

    @staticmethod
    def _is_supported_item_view(widget: object) -> bool:
        try:
            return isinstance(widget, (QTableWidget, QTreeWidget))
        except (RuntimeError, SystemError):
            return False

    @staticmethod
    def _is_scrollbar(widget: object) -> bool:
        try:
            return isinstance(widget, QScrollBar)
        except (RuntimeError, SystemError):
            return False

    def attach_existing_tables(self) -> None:
        app = QApplication.instance()
        if app is None:
            return
        for widget in app.allWidgets():
            if self._is_supported_item_view(widget):
                self.attach_table(widget)

    def attach_table(self, table: QWidget) -> None:
        if bool(table.property("_cornerStylerAttached")):
            return

        table.setProperty("_cornerStylerAttached", True)
        table.installEventFilter(self)

        bar = table.verticalScrollBar()
        if not bool(bar.property("_cornerStylerAttached")):
            bar.setProperty("_cornerStylerAttached", True)
            bar.installEventFilter(self)
            bar.rangeChanged.connect(self._on_scrollbar_range_changed)

        self._sync_table_corner_property(table)

    def _table_for_bar(self, bar: object) -> QWidget | None:
        # Walk up from the scroll bar to its owning item view rather than caching
        # the (bar -> table) pair in a dict. Caching Qt wrappers keeps them alive
        # past their C++ objects' lifetime, and releasing such a stale wrapper
        # during QWidget teardown segfaults shiboken (notably on Linux).
        try:
            widget = bar.parentWidget()
            while widget is not None:
                if self._is_supported_item_view(widget):
                    return widget
                widget = widget.parentWidget()
        except (RuntimeError, SystemError):
            return None
        return None

    def _on_scrollbar_range_changed(self, _minimum: int, _maximum: int) -> None:
        try:
            sender = self.sender()
            if not self._is_scrollbar(sender):
                return
            table = self._table_for_bar(sender)
            if table is None:
                return
            self._sync_table_corner_property(table)
        except (RuntimeError, SystemError):
            return

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        # Only attached views and their scroll bars reach this filter, but they
        # still see every paint and mouse event, so reject on type first.
        event_type = event.type()
        if event_type not in self._WATCH_EVENTS:
            return False
        try:
            if self._is_supported_item_view(watched):
                if event_type in self._TABLE_WATCH_EVENTS:
                    self._sync_table_corner_property(watched)
            elif self._is_scrollbar(watched):
                if event_type in self._BAR_WATCH_EVENTS:
                    table = self._table_for_bar(watched)
                    if table is not None:
                        self._sync_table_corner_property(table)
        except (RuntimeError, SystemError):
            return False
        return False

    def _sync_table_corner_property(self, table: QWidget) -> None:
        has_scrollbar = self._has_vertical_scrollbar(table)
        scrollbar_value = "true" if has_scrollbar else "false"
        has_visible_vertical_header = self._has_visible_vertical_header(table)
        vertical_header_value = "true" if has_visible_vertical_header else "false"
        header = self._horizontal_header(table)

        if table.property("hasVerticalScrollbar") != scrollbar_value:
            table.setProperty("hasVerticalScrollbar", scrollbar_value)
            _repolish_widget(table)
            if header is not None:
                _repolish_widget(header)
            _repolish_widget(table.verticalScrollBar())

        if table.property("hasVisibleVerticalHeader") != vertical_header_value:
            table.setProperty("hasVisibleVerticalHeader", vertical_header_value)
            _repolish_widget(table)
            if header is not None:
                _repolish_widget(header)
            _repolish_widget(table.verticalScrollBar())

    def shutdown(self) -> None:
        """Detach event filters and signal hooks before app teardown."""

        app = QApplication.instance()
        if app is None:
            return

        for widget in app.allWidgets():
            try:
                if self._is_supported_item_view(widget):
                    if bool(widget.property("_cornerStylerAttached")):
                        widget.removeEventFilter(self)
                        widget.setProperty("_cornerStylerAttached", False)
                elif self._is_scrollbar(widget):
                    if bool(widget.property("_cornerStylerAttached")):
                        widget.removeEventFilter(self)
                        widget.setProperty("_cornerStylerAttached", False)
                        try:
                            widget.rangeChanged.disconnect(self._on_scrollbar_range_changed)
                        except (RuntimeError, SystemError, TypeError):
                            pass
            except (RuntimeError, SystemError):
                pass

    @staticmethod
    def _has_vertical_scrollbar(table: QWidget) -> bool:
        policy = table.verticalScrollBarPolicy()
        if policy == Qt.ScrollBarPolicy.ScrollBarAlwaysOff:
            return False
        if policy == Qt.ScrollBarPolicy.ScrollBarAlwaysOn:
            return True

        bar = table.verticalScrollBar()
        return bar.isVisible() or bar.maximum() > bar.minimum()

    @staticmethod
    def _has_visible_vertical_header(table: QWidget) -> bool:
        if isinstance(table, QTableWidget):
            return table.verticalHeader().isVisible()
        return False

    @staticmethod
    def _horizontal_header(table: QWidget):
        if isinstance(table, QTableWidget):
            return table.horizontalHeader()
        if isinstance(table, QTreeWidget):
            return table.header()
        return None


def _ensure_table_corner_styler(app: QApplication) -> None:
    global _TABLE_CORNER_STYLER

    if _TABLE_CORNER_STYLER is None or _TABLE_CORNER_STYLER.parent() is not app:
        _TABLE_CORNER_STYLER = _TableCornerStyler(app)

    _TABLE_CORNER_STYLER.attach_existing_tables()


# The control kinds that show the keyboard focus ring.
_FOCUS_RING_CONTROLS = (
    QAbstractButton,
    QAbstractScrollArea,  # Item views, text edits and scroll areas.
    QAbstractSpinBox,
    QComboBox,
    QLineEdit,
    QListWidget,
    QSlider,
    QTabBar,
)
# Events on a ringed control that can change where its ring belongs.
_FOCUS_RING_LAYOUT_EVENTS = {
    QEvent.Type.Resize,
    QEvent.Type.StyleChange,
    QEvent.Type.FontChange,
    QEvent.Type.LayoutDirectionChange,
}


def _is_inside_item_view(control: QWidget) -> bool:
    ancestor = control.parentWidget()
    while ancestor is not None:
        if isinstance(ancestor, QAbstractItemView):
            return True
        ancestor = ancestor.parentWidget()
    return False


class _FocusRing(QWidget):
    """The accent ring painted over the control that has keyboard focus.

    A child widget that the layout does not know about, drawn inside its control's
    bounds on top of the control's own border. It therefore cannot change a size,
    move a neighbour or be clipped by a table row, and no stylesheet, including a
    feature-local one, can override it. The colour is read at paint time, so the
    ring follows a theme change.

    The accent colour disappears against an accent fill, so a surface-coloured keyline
    runs along the ring's inner edge, for a checked button inside the ring or a selected
    row's accent bar, and, for a control in an item view, along its outer edge too, for
    the selected row's bar and tint around the control. Outside an item view nothing around
    a control takes the accent, and the ring stays at the control's edge.
    """

    def __init__(self, control: QWidget, tracker: "_FocusRingTracker") -> None:
        super().__init__(control)
        self._tracker = tracker
        self.setObjectName(_FOCUS_RING_NAME)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._outer_keyline = _is_inside_item_view(control)
        # The ring would merge with a main action's accent outline, so it runs inside
        # the outline, a keyline's width in.
        self._inset = (
            _MAIN_ACTION_OUTLINE + _FOCUS_RING_KEYLINE
            if control.property(MAIN_ACTION_PROPERTY) is True
            else 0
        )
        # The ring is an event filter only while it exists, and only on its own
        # control, so this costs nothing on any other widget. A click usually lands
        # on a child: a view's viewport or a spin box's line edit.
        control.installEventFilter(self)
        # children(), not findChildren(): findChildren also ties each child's Python
        # wrapper to the control's, and the collector can then delete a child that Qt
        # owns, such as a tab bar's scroll button.
        for child in control.children():
            if isinstance(child, QWidget) and child is not self:
                child.installEventFilter(self)
                # A scroll area keeps its bars inside container widgets.
                for grandchild in child.children():
                    if isinstance(grandchild, QScrollBar):
                        grandchild.installEventFilter(self)
        if isinstance(control, QTabBar):
            control.currentChanged.connect(self._follow_control)
        self._follow_control()
        self.show()

    def _indicator_rect(self, control: QCheckBox | QRadioButton) -> QRect:
        element = (
            QStyle.SubElement.SE_RadioButtonIndicator
            if isinstance(control, QRadioButton)
            else QStyle.SubElement.SE_CheckBoxIndicator
        )
        option = QStyleOptionButton()
        option.initFrom(control)
        return control.style().subElementRect(element, option, control)

    def _follow_control(self, *_args: object) -> None:
        control = self.parentWidget()
        if isinstance(control, (QCheckBox, QRadioButton)):
            rect = self._indicator_rect(control)
        elif isinstance(control, QTabBar):
            rect = control.tabRect(control.currentIndex())
            # The tab's margin is part of its rect but not of what it draws.
            tab_widget = control.parentWidget()
            if tab_widget is not None and tab_widget.objectName() in _GAPPED_TAB_WIDGETS:
                rect = rect.adjusted(0, 0, -_TAB_GAP, 0)
        else:
            rect = control.rect()
        if rect == self.geometry():
            return
        self.setGeometry(rect)
        self.raise_()
        if isinstance(control, QAbstractScrollArea):
            # Mask to the ring's band, so the ring does not overlap the whole of a
            # scrolling viewport and cost it Qt's scrolling optimisation.
            whole = QRect(0, 0, rect.width(), rect.height())
            band = _FOCUS_RING_BAND
            self.setMask(QRegion(whole) - QRegion(whole.adjusted(band, band, -band, -band)))

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        event_type = event.type()
        if event_type == QEvent.Type.MouseButtonPress:
            # A click on the control that already has focus is not keyboard use.
            self._tracker.note_mouse_use()
            self.hide()
        elif event_type in _FOCUS_RING_LAYOUT_EVENTS:
            if watched is self.parentWidget():
                self._follow_control()
        elif event_type in (QEvent.Type.ZOrderChange, QEvent.Type.Show):
            # A scroll area raises its scroll bars when it lays them out.
            if watched is not self.parentWidget():
                self.raise_()
        elif event_type == QEvent.Type.Paint and isinstance(watched, QTabBar):
            # A tab bar has no signal for its tabs moving: a new tab, a longer
            # title, a scroll. It repaints for all of them.
            self._follow_control()
        return False

    def paintEvent(self, _event: object) -> None:
        control = self.parentWidget()
        palette = current_palette()
        keyline = _FOCUS_RING_KEYLINE
        edge = (keyline if self._outer_keyline else 0) + self._inset
        inset = edge + _FOCUS_RING_WIDTH / 2
        ring = QRectF(self.rect()).adjusted(inset, inset, -inset, -inset)
        round_shape = isinstance(control, QRadioButton)
        radius = ring.width() / 2 if round_shape else max(0.0, RADIUS.control - inset)

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(palette.bg_surface), keyline))
        gap = (_FOCUS_RING_WIDTH + keyline) / 2
        inner = ring.adjusted(gap, gap, -gap, -gap)
        inner_radius = inner.width() / 2 if round_shape else max(0.0, radius - gap)
        painter.drawRoundedRect(inner, inner_radius, inner_radius)
        if self._outer_keyline:
            outer = ring.adjusted(-gap, -gap, gap, gap)
            outer_radius = outer.width() / 2 if round_shape else radius + gap
            painter.drawRoundedRect(outer, outer_radius, outer_radius)
        painter.setPen(QPen(QColor(palette.accent), _FOCUS_RING_WIDTH))
        painter.drawRoundedRect(ring, radius, radius)
        painter.end()


def _remove_focus_ring(control: QWidget) -> None:
    for ring in control.findChildren(_FocusRing, options=Qt.FindChildOption.FindDirectChildrenOnly):
        ring.hide()
        ring.deleteLater()


def _is_scroll_area_without_a_tab_stop(control: QWidget) -> bool:
    return isinstance(control, QScrollArea) and not (
        control.focusPolicy() & Qt.FocusPolicy.TabFocus
    )


def _reveal_in_scroll_areas(widget: QWidget) -> None:
    """Scroll every scroll area around ``widget`` so that it shows, innermost first.

    ``QScrollArea`` does this itself only when Tab starts inside the area. Focus
    arriving from outside it, or by a shortcut, would otherwise land out of sight.
    """

    ancestor = widget
    while not ancestor.isWindow():
        ancestor = ancestor.parentWidget()
        if isinstance(ancestor, QScrollArea):
            ancestor.ensureWidgetVisible(widget)


def _new_scroll_area(area: QScrollArea, *, framed: bool) -> QScrollArea:
    area.setWidgetResizable(True)
    if not framed:
        area.setFrameShape(QScrollArea.Shape.NoFrame)
    return area


def controls_scroll_area(parent: QWidget | None = None, *, framed: bool = False) -> QScrollArea:
    """A scroll area whose content the keyboard reaches through the controls in it.

    It is not a Tab stop: Tab goes straight to the first control, and the focus tracker
    scrolls each control into view as it takes focus. A click still takes focus, so
    clicking its empty space commits a line edit as it does anywhere else in a window.
    """

    area = _new_scroll_area(QScrollArea(parent), framed=framed)
    area.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
    return area


class _ReadingScrollArea(QScrollArea):
    """A scroll area with a gutter around its viewport for the focus ring.

    The gutter is there whether or not the area has focus, so focus moves nothing, and
    the ring covers no content at any scroll position.
    """

    def __init__(self, parent: QWidget | None, *, always_tab_stop: bool) -> None:
        super().__init__(parent)
        band = _FOCUS_RING_BAND
        self.setViewportMargins(band, band, band, band)
        if always_tab_stop:
            return
        # The ranges change when the area resizes and when its content does.
        self.verticalScrollBar().rangeChanged.connect(self._sync_tab_stop)
        self.horizontalScrollBar().rangeChanged.connect(self._sync_tab_stop)
        self._sync_tab_stop()

    def _sync_tab_stop(self, *_args: object) -> None:
        if self.verticalScrollBar().maximum() > 0 or self.horizontalScrollBar().maximum() > 0:
            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            return
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        _remove_focus_ring(self)


def reading_scroll_area(
    parent: QWidget | None = None, *, framed: bool = False, always_tab_stop: bool = False
) -> QScrollArea:
    """A scroll area for content with no controls to carry the keyboard through it.

    It is a Tab stop while its content overflows, because only with focus on the area can
    the arrow and page keys scroll read-only content. When the content fits there is
    nothing to scroll, so it is not a stop unless ``always_tab_stop`` says it must be.
    """

    return _new_scroll_area(
        _ReadingScrollArea(parent, always_tab_stop=always_tab_stop), framed=framed
    )


class _FocusRingTracker(QObject):
    """Put a ``_FocusRing`` on a control when focus reaches it during keyboard use.

    Qt marks a window with ``WA_KeyboardFocusChange`` when focus moves by Tab or a
    shortcut and clears the mark on a mouse press and when the window is deactivated.
    The tracker remembers the last input kind across that second case, so focus that
    returns from a dialog or popup, or that a handler moves after a key press, still
    shows. Listening to ``focusChanged`` needs no application-wide Python event filter
    (see ``_TableCornerStyler``), and the tracker keeps no references to widgets: the
    ring lives on its control.
    """

    def __init__(self, app: QApplication) -> None:
        super().__init__(app)
        self._keyboard_in_use = False
        app.focusChanged.connect(self._on_focus_changed)

    def note_mouse_use(self) -> None:
        self._keyboard_in_use = False

    def _on_focus_changed(self, old: QWidget | None, now: QWidget | None) -> None:
        try:
            if old is not None:
                _remove_focus_ring(old)
            if now is None:
                return
            window = now.window()
            if window.testAttribute(Qt.WidgetAttribute.WA_KeyboardFocusChange):
                self._keyboard_in_use = True
            elif QGuiApplication.mouseButtons() != Qt.MouseButton.NoButton:
                self._keyboard_in_use = False
            if not self._keyboard_in_use:
                return
            _reveal_in_scroll_areas(now)
            if (
                isinstance(now, _FOCUS_RING_CONTROLS)
                # A combo box's open list, whose current row already shows.
                and window.windowType() != Qt.WindowType.Popup
                # A controls_scroll_area that a click focused, with focus back on it.
                and not _is_scroll_area_without_a_tab_stop(now)
            ):
                _FocusRing(now, self)
        except (RuntimeError, SystemError):
            return

    def shutdown(self, app: QApplication) -> None:
        try:
            app.focusChanged.disconnect(self._on_focus_changed)
            focused = app.focusWidget()
            if focused is not None:
                _remove_focus_ring(focused)
        except (RuntimeError, SystemError, TypeError):
            pass


def _ensure_focus_ring_tracker(app: QApplication) -> None:
    global _FOCUS_RING_TRACKER

    if _FOCUS_RING_TRACKER is None or _FOCUS_RING_TRACKER.parent() is not app:
        _FOCUS_RING_TRACKER = _FocusRingTracker(app)


def track_item_view_corners(view: QTableWidget | QTreeWidget) -> None:
    """Keep ``view``'s corner-styling properties in step with its scroll bar and header.

    Sets ``hasVerticalScrollbar`` and ``hasVisibleVerticalHeader`` on the view and
    updates them as it is shown, resized or restyled and as its scroll range
    changes. The shared table helpers call this; call it directly for a
    ``QTableWidget`` or ``QTreeWidget`` built without them. Before the theme is
    applied this does nothing, and ``apply_theme`` attaches the view instead.
    """

    styler = _TABLE_CORNER_STYLER
    if styler is not None:
        styler.attach_table(view)


def detach_theme_trackers(app: QApplication | None = None) -> None:
    """Detach long-lived theme trackers without resetting base style or loaded fonts."""

    global _TABLE_CORNER_STYLER, _FOCUS_RING_TRACKER
    del app

    tracker = _FOCUS_RING_TRACKER
    if tracker is not None:
        _FOCUS_RING_TRACKER = None
        try:
            tracker_app = tracker.parent()
            if isinstance(tracker_app, QApplication):
                tracker.shutdown(tracker_app)
            tracker.deleteLater()
        except (RuntimeError, SystemError):
            pass

    styler = _TABLE_CORNER_STYLER
    if styler is None:
        return

    try:
        styler.shutdown()
    except (RuntimeError, SystemError):
        pass

    try:
        styler.deleteLater()
    except (RuntimeError, SystemError):
        pass

    _TABLE_CORNER_STYLER = None


def cleanup_theme_runtime(app: QApplication | None = None) -> None:
    """Detach long-lived Qt hooks so test/process shutdown is deterministic."""

    global _BASE_STYLE_APP, _BASE_STYLE_INSTANCE, _FONTS_LOADED

    _BASE_STYLE_APP = None
    _BASE_STYLE_INSTANCE = None
    _FONTS_LOADED = False
    detach_theme_trackers(app)


def _system_prefers_dark() -> bool:
    app = QGuiApplication.instance()
    if app is None:
        return False

    hints = app.styleHints()
    color_scheme_attr = getattr(Qt, "ColorScheme", None)
    if color_scheme_attr is None or not hasattr(hints, "colorScheme"):
        return False

    return hints.colorScheme() == Qt.ColorScheme.Dark


def resolve_theme_mode(mode: str) -> str:
    """Normalize the requested mode to either light or dark."""

    requested = (mode or THEME_SYSTEM).strip().lower()
    if requested == THEME_DARK:
        return THEME_DARK
    if requested == THEME_LIGHT:
        return THEME_LIGHT
    return THEME_DARK if _system_prefers_dark() else THEME_LIGHT


def current_palette() -> MuFinderPalette:
    """Return the currently active palette."""

    return _CURRENT_PALETTE


def _charge_badge_colours(charge: str) -> tuple[str, str]:
    palette = current_palette()
    tint = palette.status_retrieving if charge == MUONIUM_CHARGE_STATE else palette.status_ready
    ink = _mixed_colour(tint, palette.text_primary, 0.65)
    fill = _mixed_colour(tint, palette.bg_surface, 0.16)
    return ink, fill


def charge_badge_html(charge: str) -> str:
    """Inline equivalent of the dashboard icon for Qt rich-text confirmations."""

    ink, fill = _charge_badge_colours(charge)
    return (
        f'<span style="color: {ink}; background-color: {fill}; font-weight: bold">'
        f"&nbsp;{CHARGE_STATE_BADGES[charge]}&nbsp;</span>"
    )


def charge_badge_icon(charge: str, font: QFont) -> tuple[QIcon, QSize]:
    """Draw an equal-width charge badge at the table's text scale."""

    symbol = CHARGE_STATE_BADGES[charge]
    ink, fill = _charge_badge_colours(charge)
    face = QFont(font)
    face.setWeight(QFont.Weight.DemiBold)
    metrics = QFontMetrics(face)
    height = metrics.height() + 2
    width = max(metrics.horizontalAdvance(label) for label in CHARGE_STATE_BADGES.values()) + 10
    pixmap = QPixmap(2 * width, 2 * height)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    with QPainter(pixmap) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(fill))
        painter.drawRoundedRect(QRectF(0, 0, width, height), 5, 5)
        painter.setFont(face)
        painter.setPen(QColor(ink))
        painter.drawText(QRect(0, 0, width, height), Qt.AlignmentFlag.AlignCenter, symbol)
    icon = QIcon(pixmap)
    icon.addPixmap(pixmap, QIcon.Mode.Selected)
    return icon, QSize(width, height)


def _status_map(palette: MuFinderPalette) -> dict[str, str]:
    return {
        "ready": palette.status_ready,
        # A completed row whose parameters changed is ready to run again.
        "edited": palette.status_ready,
        "defined": palette.status_defined,
        "submitting": palette.status_submitting,
        "queued": palette.status_queued,
        "running": palette.status_running,
        "retrieving": palette.status_retrieving,
        "stopped": palette.status_stopped,
        "completed": palette.status_completed,
        "failed": palette.status_failed,
        "cancelled": palette.status_cancelled,
        "not generated": palette.status_cancelled,
    }


def status_color(status_value: str) -> QColor:
    """Return QColor for a workflow status label."""

    palette = current_palette()
    normalized = status_value.strip().lower()
    color = _status_map(palette).get(normalized, palette.text_primary)
    return QColor(color)


def status_brush(status_value: str) -> QBrush:
    """Return a text brush for a workflow status label."""

    return QBrush(status_color(status_value))


def set_label_text_colour(label: QLabel, colour: QColor | None) -> None:
    """Colour ``label``'s text with ``colour``, or give it back the theme's text colour.

    The base stylesheet sets every widget's text colour, so a label's palette alone
    does not colour it. Call it again after a theme change.
    """

    label.setStyleSheet("" if colour is None else f"color: {colour.name()};")


def muted_text_brush() -> QBrush:
    """Return a text brush for an item shown but set aside, such as a dismissed job."""

    return QBrush(QColor(current_palette().text_muted))


_THEME_CHANGE_EVENT_TYPES = frozenset(
    {
        QEvent.Type.PaletteChange,
        QEvent.Type.ApplicationPaletteChange,
        QEvent.Type.StyleChange,
    }
)


def is_theme_change_event(event: QEvent | None) -> bool:
    """Return whether ``event`` signals a palette or style change requiring re-colouring."""

    return event is not None and event.type() in _THEME_CHANGE_EVENT_TYPES


def load_theme_mode(settings: QSettings) -> str:
    """Read persisted appearance mode from settings."""

    value = settings.value(THEME_MODE_KEY, THEME_SYSTEM, str)
    normalized = str(value or THEME_SYSTEM).strip().lower()
    if normalized not in {THEME_LIGHT, THEME_DARK, THEME_SYSTEM}:
        return THEME_SYSTEM
    return normalized


def save_theme_mode(settings: QSettings, mode: str) -> None:
    """Persist appearance mode to settings."""

    normalized = (mode or THEME_SYSTEM).strip().lower()
    if normalized not in {THEME_LIGHT, THEME_DARK, THEME_SYSTEM}:
        normalized = THEME_SYSTEM
    settings.setValue(THEME_MODE_KEY, normalized)


#: The resolution every embedded plot is drawn at, before the screen's own scaling.
PLOT_DPI = 100


@dataclass(frozen=True, slots=True)
class PlotTextSizes:
    """Plot text sizes in points, from the interface's type scale.

    ``body`` is a plot's default, for axis and tick labels; ``caption`` is for legends,
    notes and small panels, and ``emphasis`` for a title.
    """

    caption: float
    body: float
    emphasis: float


def _plot_text_growth() -> float:
    """Return how much larger than designed plot text is, at the type scale in use.

    A plot has to grow with its labels, and its dialog has to fit the screen. So plot text
    takes half of the interface's growth, up to a fifth.
    """

    growth = type_scale().body / TYPE_SCALE.body
    return min(1.0 + (growth - 1.0) / 2, 1.2)


def plot_text_sizes() -> PlotTextSizes:
    """Return the plot text sizes that go with the type scale in use."""

    points = _plot_text_growth() * 72.0 / PLOT_DPI
    return PlotTextSizes(
        caption=TYPE_SCALE.caption * points,
        body=TYPE_SCALE.body * points,
        emphasis=TYPE_SCALE.emphasis * points,
    )


def scaled_to_plot_text(pixels: int) -> int:
    """Return a plot length set for the designed text size, at the plot text size in use."""

    return round(pixels * _plot_text_growth())


@lru_cache(maxsize=1)
def _register_plot_fonts() -> None:
    from matplotlib import font_manager

    for font_path in sorted(_bundled_font_dir().glob(f"{_BUNDLED_BODY_FAMILY}-*.ttf")):
        font_manager.fontManager.addfont(str(font_path))


def plot_font_families() -> list[str]:
    """Return the font families of plot text: the interface's, then one with every symbol."""

    _register_plot_fonts()
    return [_BUNDLED_BODY_FAMILY, "DejaVu Sans"]


def apply_plot_text_style() -> None:
    """Make the interface's font and text size the default of plots drawn from now on.

    Matplotlib reads its defaults when a text is created, so they are set for the whole
    process and not for one figure. Mathematical variables stay italic, in the fallback
    font, because Inter is bundled without an italic.
    """

    import matplotlib

    sizes = plot_text_sizes()
    matplotlib.rcParams.update(
        {
            "font.family": plot_font_families(),
            "font.size": sizes.body,
            "axes.labelsize": sizes.body,
            "axes.titlesize": sizes.emphasis,
            "xtick.labelsize": sizes.body,
            "ytick.labelsize": sizes.body,
            "legend.fontsize": sizes.caption,
            "mathtext.fontset": "custom",
            "mathtext.rm": _BUNDLED_BODY_FAMILY,
            "mathtext.it": "DejaVu Sans:italic",
            "mathtext.bf": f"{_BUNDLED_BODY_FAMILY}:bold",
        }
    )


def style_plot_axes(
    axis: Axes,
    *,
    facecolor: str | None = None,
    tick_color: str | None = None,
    tick_labelsize: float | None = None,
    grid_alpha: float = 0.35,
    grid_linewidth: float | None = None,
    grid: bool = True,
) -> None:
    """Paint a matplotlib axis in the current palette.

    The axis background defaults to ``bg_surface_alt`` and the ticks to
    ``text_primary``; axis labels and the title use ``text_primary``, spines and
    grid lines use ``border``, and ``grid=False`` leaves the grid off. Major and
    minor ticks are both styled, because a log axis labels its minor ticks. Label
    and title colours persist, so this may run before or after the text is set.
    """

    palette = current_palette()
    axis.set_facecolor(facecolor or palette.bg_surface_alt)
    tick_kwargs: dict[str, Any] = {"which": "both", "colors": tick_color or palette.text_primary}
    if tick_labelsize is not None:
        tick_kwargs["labelsize"] = tick_labelsize
    axis.tick_params(**tick_kwargs)
    axis.xaxis.label.set_color(palette.text_primary)
    axis.yaxis.label.set_color(palette.text_primary)
    axis.title.set_color(palette.text_primary)
    for spine in axis.spines.values():
        spine.set_color(palette.border)
    if not grid:
        axis.grid(False)
        return
    grid_kwargs: dict[str, Any] = {"color": palette.border, "alpha": grid_alpha}
    if grid_linewidth is not None:
        grid_kwargs["linewidth"] = grid_linewidth
    axis.grid(True, **grid_kwargs)


def plot_badge_box(*, pad: float = 0.18) -> dict[str, object]:
    """Return the ``bbox`` style of a badge or hover annotation drawn on a plot.

    A rounded box in the surface colour with a border, nearly opaque, so the
    text stays legible over lines and grid.
    """

    palette = current_palette()
    return {
        "boxstyle": f"round,pad={pad:g}",
        "fc": palette.bg_surface,
        "ec": palette.border,
        "alpha": 0.95,
    }


def style_plot_legend(legend: Legend | None, *, frame_alpha: float | None = None) -> None:
    """Paint a matplotlib legend frame and text in the current palette.

    Does nothing when ``legend`` is ``None``, so ``axis.get_legend()`` can be
    passed straight in.
    """

    if legend is None:
        return
    palette = current_palette()
    frame = legend.get_frame()
    frame.set_facecolor(palette.bg_surface)
    frame.set_edgecolor(palette.border)
    if frame_alpha is not None:
        frame.set_alpha(frame_alpha)
    for text in legend.get_texts():
        text.set_color(palette.text_primary)


@dataclass(frozen=True, slots=True)
class PlotSeriesColours:
    """Colours of plotted data, by role, for one theme.

    ``energy``, ``force``, ``stress`` and ``displacement`` give a quantity the
    same colour on every plot. ``threshold`` is a tolerance, criterion or cut
    line and ``reference`` a neutral marker line such as a recommended value or
    zero. ``total`` is the sum or average drawn over the individual series.
    ``fit`` is a fitted curve and its limit, ``converged`` the line where an
    energy or force criterion converged and ``stress_converged`` the stress one.
    ``categorical`` colours series that have no role (sites, clusters, one
    unnamed curve), in order: take them with ``categorical_colour``.
    ``label_on_tint`` is text drawn on a pale tint of a series colour, such as a
    number inside a graph node, so it is dark in both themes.

    Every role but ``label_on_tint``, and every categorical colour, keeps at
    least 3:1 contrast against the plot backgrounds (``bg_primary``,
    ``bg_surface`` and ``bg_surface_alt``), and roles drawn on the same plot stay
    far enough apart to read as different lines. ``energy``, ``force`` and
    ``stress`` also colour their axis's label and tick labels, so as text they
    keep 4.5:1.
    """

    energy: str
    force: str
    stress: str
    displacement: str
    threshold: str
    reference: str
    total: str
    fit: str
    converged: str
    stress_converged: str
    label_on_tint: str
    categorical: tuple[str, ...]


def plot_series_colours() -> PlotSeriesColours:
    """Return the plot series palette of the current theme."""

    palette = current_palette()
    if palette.mode == THEME_DARK:
        return PlotSeriesColours(
            energy="#60A5FA",
            force="#F87171",
            stress="#FBBF24",
            displacement="#C4B5FD",
            threshold="#E879F9",
            reference=palette.text_muted,
            total=palette.text_primary,
            fit="#2DD4BF",
            converged="#A3E635",
            stress_converged="#5EEAD4",
            label_on_tint="#111111",
            categorical=(
                "#60A5FA",
                "#F87171",
                "#2DD4BF",
                "#FBBF24",
                "#C4B5FD",
                "#4ADE80",
                "#F472B6",
                "#7DD3FC",
                "#BEF264",
                "#E879F9",
                "#D6A77A",
                "#CBD5E1",
            ),
        )
    return PlotSeriesColours(
        energy="#1D4ED8",
        force="#B91C1C",
        stress="#9B4E06",
        displacement="#7C3AED",
        threshold="#A21CAF",
        reference=palette.text_muted,
        total=palette.text_primary,
        fit="#0F766E",
        converged="#15803D",
        stress_converged="#0E7490",
        label_on_tint="#111111",
        categorical=(
            "#1D4ED8",
            "#B91C1C",
            "#0F766E",
            "#B45309",
            "#7C3AED",
            "#15803D",
            "#BE185D",
            "#0369A1",
            "#4D7C0F",
            "#A21CAF",
            "#78350F",
            "#475569",
        ),
    )


@dataclass(frozen=True, slots=True)
class PlotThresholdBand:
    """How a plot shades a tolerance band about zero.

    ``edge`` is the threshold colour, drawn as a ``edge_width`` line at each
    edge so the band reads at 3:1 against the plot background; the fill is the
    same colour at ``fill_alpha``, soft enough that every series role keeps 3:1
    contrast against it as well.
    """

    edge: str
    fill_alpha: float
    edge_width: float


#: Opacity of a tolerance band's fill: the stress role over the light
#: examiner background is the closest to 3:1 against it.
PLOT_THRESHOLD_BAND_FILL_ALPHA = 0.08


def plot_threshold_band() -> PlotThresholdBand:
    """Return the tolerance band style of the current theme."""

    return PlotThresholdBand(
        edge=plot_series_colours().threshold,
        fill_alpha=PLOT_THRESHOLD_BAND_FILL_ALPHA,
        edge_width=1.0,
    )


def categorical_colour(index: int) -> str:
    """Return the ``index``-th categorical series colour, repeating past the end of the list."""

    colours = plot_series_colours().categorical
    return colours[index % len(colours)]


def cluster_color_map(cluster_labels: Iterable[int]) -> dict[int, str]:
    """Return each cluster label's categorical colour, in ascending label order."""

    colours = plot_series_colours().categorical
    return {
        label: colours[index % len(colours)]
        for index, label in enumerate(sorted({int(label) for label in cluster_labels}))
    }


@dataclass(frozen=True, slots=True)
class StructureOverlayColours:
    """Colours of what a workflow draws over a 3D structure.

    ``muon`` is a muon site or the muon's phonon displacement, ``path_start``
    and ``path_end`` the endpoints of an energy-barrier path and ``path_arrow``
    the arrow between them, ``path_copy`` the fainter arrow of each of its symmetry
    copies, ``spin_up`` and ``spin_down`` the two spin
    directions, ``line`` a line overlay given no colour of its own,
    ``highlight`` the halo around a muon site picked out from the others,
    ``symmetry_plane`` a mirror or glide symmetry plane overlay,
    ``symmetry_axis`` a symmetry rotation axis overlay, and
    ``transition_state_marker`` a transition-state saddle marker.

    :data:`STRUCTURE_OVERLAY_COLOURS` provides theme-independent defaults with
    accessible contrast in both light and dark modes; call
    :func:`structure_overlay_colours` for theme-tuned variants.
    """

    muon: str = "#E11D48"
    path_start: str = "#FF7A18"
    path_end: str = "#0F8AA8"
    path_arrow: str = "#2F6F4F"
    path_copy: str = "#7A9A86"
    spin_up: str = "#1F78B4"
    spin_down: str = "#D7301F"
    line: str = "#15A3A3"
    highlight: str = "#35C8E8"
    symmetry_plane: str = "#4391EC"
    symmetry_axis: str = "#C68000"
    transition_state_marker: str = "#A573FC"


STRUCTURE_OVERLAY_COLOURS = StructureOverlayColours()


@dataclass(frozen=True, slots=True)
class PaperColours:
    """The colours of a Photo mode figure, which are for print and ignore the theme."""

    paper: str = "#FFFFFF"
    ink: str = "#000000"
    cell: str = "#333333"
    triad_axes: tuple[str, str, str] = ("#D62728", "#2CA02C", "#1F4FD8")
    triad_hub: str = "#D9D9D9"


PAPER_COLOURS = PaperColours()


def structure_overlay_colours(
    palette: MuFinderPalette | None = None,
) -> StructureOverlayColours:
    """Return 3D structure overlay colours tuned for ``palette`` (default: current theme).

    ``path_arrow``, ``path_copy``, ``symmetry_plane``, ``symmetry_axis``, and
    ``transition_state_marker`` adapt to the active light or dark viewer background so they retain strong contrast
    in both themes while keeping the fixed chemistry/path roles unchanged.
    """

    active = palette or current_palette()
    if active.mode == THEME_DARK:
        return StructureOverlayColours(
            path_arrow="#4ADE80",
            path_copy="#6F9C80",
            symmetry_plane="#60A5FA",
            symmetry_axis="#FBBF24",
            transition_state_marker="#C084FC",
        )
    return StructureOverlayColours(
        path_arrow="#166534",
        path_copy="#86A893",
        symmetry_plane="#1D4ED8",
        symmetry_axis="#A85600",
        transition_state_marker="#7C3AED",
    )


#: The comparison table's best-agreement value, fixed because a table item keeps
#: its colour when the theme changes.
BEST_AGREEMENT_COLOUR = "#15803D"


def style_section_title(label: QLabel) -> None:
    """Tag a label as a section title for theme-based styling."""

    label.setObjectName("sectionTitle")


def style_section_subtitle(label: QLabel) -> None:
    """Tag a label as a section subtitle for theme-based styling."""

    label.setObjectName("sectionSubtitle")


def style_subsection_title(label: QLabel) -> None:
    """Tag a label as the heading of a part of a page, one step below the section title."""

    label.setObjectName("subsectionTitle")


def style_field_heading(label: QLabel) -> None:
    """Tag a label as the heading of a field or a small group of fields inside a group box."""

    label.setObjectName("fieldHeading")


def style_hint_text(label: QLabel) -> None:
    """Tag a label as helper hint text for theme-based styling."""

    label.setObjectName("hintText")


def style_warning_text(label: QLabel) -> None:
    """Tag a label as warning text for theme-based styling."""

    label.setObjectName("warningText")


def style_error_text(label: QLabel) -> None:
    """Tag a label as error text for theme-based styling."""

    label.setObjectName("errorText")


def make_empty_state_label(
    text: str = "",
    *,
    object_name: str = "overviewPlaceholder",
    alignment: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignCenter,
    parent: QWidget | None = None,
) -> QLabel:
    """Return a word-wrapped placeholder ``QLabel`` for an empty job/result view.

    Centralizes the near-identical "nothing here yet" placeholder pattern
    previously hand-copied in ``convergence_overview_widget.py``,
    ``muon_sites_summary_widget.py``, and ``journal_widget.py``. Callers keep
    their own ``object_name`` so existing stylesheet rules and tests that key
    off it continue to work unchanged.
    """

    label = QLabel(text, parent)
    label.setObjectName(object_name)
    label.setWordWrap(True)
    label.setAlignment(alignment)
    return label


def style_inline_group(widget: QWidget) -> None:
    """Tag a compact row/group widget as transparent inline UI chrome."""

    widget.setObjectName("mufinderInlineGroup")


def style_transparent_surface(widget: QWidget) -> None:
    """Let what lies behind a widget and everything inside it show through.

    For containers and canvases drawn over another surface. Labels, checkboxes
    and radio buttons need no call: the application stylesheet already makes
    them transparent wherever they sit.
    """

    widget.setStyleSheet("background: transparent;")


def style_slider(slider: QSlider) -> None:
    """Give a horizontal slider the themed accent groove and round gold handle.

    The keyboard focus ring marks the slider like any other control.
    """

    slider.setObjectName("mufinderSlider")


def style_verdict_card(card: QWidget, tone: str) -> None:
    """Draw a frame as a verdict card whose left bar has the ``tone``.

    ``tone`` is ``constraint`` (the palette's ``success`` colour, which reads as the good
    case in both themes), ``muted`` or ``warning``.
    """

    card.setObjectName("mufinderVerdictCard")
    if card.property("tone") != tone:
        card.setProperty("tone", tone)
        refresh_widget_style(card)


def style_option_card(card: QWidget) -> None:
    """Tag a frame-like widget as a selectable feature option card."""

    card.setObjectName("mufinderOptionCard")
    card.setProperty("selected", False)
    card.setProperty("unavailable", False)


def set_option_card_state(
    card: QWidget,
    *,
    selected: bool,
    unavailable: bool = False,
) -> None:
    """Update option-card state properties and refresh stylesheet polish."""

    card.setProperty("selected", bool(selected))
    card.setProperty("unavailable", bool(unavailable))
    refresh_widget_style(card)


def style_help_button(button: QToolButton) -> None:
    """Tag a small help/info tool button for shared feature-dialog styling."""

    button.setObjectName("mufinderHelpButton")


def style_inline_help_button(button: QToolButton) -> None:
    """Tag a help icon that sits beside a control: flat until hovered, muted glyph.

    The dialog help buttons keep ``style_help_button``; the keyboard focus ring
    marks this one like any other button.
    """

    button.setObjectName("mufinderInlineHelpButton")


#: The help icon beside a control is about as tall as the body text.
INLINE_HELP_ICON_SIZE = 16


def style_tab_widget(tabs: QTabWidget, *, window_background: bool = False) -> None:
    """Give a tab widget the rounded, accent-marked MuFinder tabs.

    The tabs keep their natural width (no stretching across the bar) and long
    titles are elided rather than clipped. The pages have the card colour;
    ``window_background`` gives them the window's, for pages that hold cards and
    structure viewers of their own.
    """

    tabs.setObjectName("mufinderTabs")
    tabs.setProperty("windowBackground", window_background)
    tabs.setDocumentMode(False)
    tabs.tabBar().setExpanding(False)
    tabs.setElideMode(Qt.TextElideMode.ElideRight)


def style_small_checked_tool_button(button: QToolButton) -> None:
    """Tag a small checkable tool button for shared feature-dialog styling."""

    button.setObjectName("mufinderCheckedToolButton")


def style_icon_button(button: QPushButton) -> None:
    """Tag a push button that shows its icon alone, so the padding leaves room for it.

    The caller gives the button its size.
    """

    button.setObjectName("mufinderIconButton")


def style_viewer_toggle_button(button: QPushButton) -> None:
    """Tag a structure viewer's on/off button, which is tinted while on."""

    button.setObjectName("viewerToggleButton")


def style_phonon_animation_controls(button: QAbstractButton, status_label: QLabel) -> None:
    """Tag the phonon-animation toggle button and status label for theme styling."""

    button.setObjectName("phononAnimationButton")
    status_label.setObjectName("phononAnimationStatusLabel")
    set_phonon_animation_running(button, status_label, False)


def set_phonon_animation_running(
    button: QAbstractButton, status_label: QLabel, running: bool
) -> None:
    """Switch the phonon-animation button and status label between running and paused styles."""

    state = "true" if running else "false"
    button.setProperty("animationRunning", state)
    status_label.setProperty("animationRunning", state)
    refresh_widget_style(button)
    refresh_widget_style(status_label)


def use_square_top_table_corners(table: QTableWidget | QTreeWidget) -> None:
    """Opt a table/tree item view into square top corners for titled container layouts."""

    table.setProperty("squareTopCorners", "true")
    track_item_view_corners(table)
    _repolish_widget(table)
    if isinstance(table, QTableWidget):
        _repolish_widget(table.horizontalHeader())
    elif isinstance(table, QTreeWidget):
        _repolish_widget(table.header())
    _repolish_widget(table.verticalScrollBar())


def use_tabbed_table_corners(table: QTableWidget | QTreeWidget) -> None:
    """Opt an item view into the square-corner treatment used inside tab panes."""

    table.setProperty("tabbedTable", "true")
    use_square_top_table_corners(table)


def _build_palette(palette: MuFinderPalette) -> QPalette:
    qpalette = QPalette()
    qpalette.setColor(QPalette.ColorRole.Window, QColor(palette.bg_primary))
    qpalette.setColor(QPalette.ColorRole.WindowText, QColor(palette.text_primary))
    qpalette.setColor(QPalette.ColorRole.Base, QColor(palette.bg_surface))
    qpalette.setColor(QPalette.ColorRole.AlternateBase, QColor(palette.bg_surface_alt))
    qpalette.setColor(QPalette.ColorRole.ToolTipBase, QColor(palette.bg_surface))
    qpalette.setColor(QPalette.ColorRole.ToolTipText, QColor(palette.text_primary))
    qpalette.setColor(QPalette.ColorRole.Text, QColor(palette.text_primary))
    qpalette.setColor(QPalette.ColorRole.Button, QColor(palette.bg_surface))
    qpalette.setColor(QPalette.ColorRole.ButtonText, QColor(palette.text_primary))
    qpalette.setColor(QPalette.ColorRole.BrightText, QColor("#FFFFFF"))
    qpalette.setColor(QPalette.ColorRole.Highlight, QColor(palette.accent))
    qpalette.setColor(QPalette.ColorRole.HighlightedText, QColor(text_on_accent(palette)))
    disabled = QColor(palette.text_disabled)
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
    ):
        qpalette.setColor(QPalette.ColorGroup.Disabled, role, disabled)
    return qpalette


def _base_widget_styles(p: MuFinderPalette) -> str:
    return f"""
    QWidget {{
        background: {p.bg_primary};
        color: {p.text_primary};
    }}
    QWidget:disabled {{
        color: {p.text_disabled};
    }}
    QToolTip {{
        background: {p.bg_surface};
        color: {p.text_primary};
        border: 1px solid {p.border};
    }}
    QLabel, QCheckBox, QRadioButton {{
        background: transparent;
    }}
    QMainWindow, QDialog {{
        background: {p.bg_primary};
    }}
    QGroupBox {{
        border: 1px solid {p.border};
        border-radius: {RADIUS.card}px;
        margin-top: 10px;
        padding: {SPACING.sm}px;
        font-weight: 600;
        background: {p.bg_surface};
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 10px;
        padding: 0px {SPACING.xs}px;
        color: {p.text_primary};
    }}
    """


def feature_dialog_stylesheet(*, include_scroll_area: bool = False) -> str:
    """Return the stylesheet a feature dialog sets on itself.

    ``include_scroll_area`` makes scroll areas transparent and borderless.
    """

    palette = current_palette()
    scroll_area = (
        """
        QScrollArea {
            background: transparent;
            border: none;
        }
        QScrollArea > QWidget > QWidget {
            background: transparent;
        }
        """
        if include_scroll_area
        else ""
    )
    return f"""
        QDialog {{
            background: {palette.bg_primary};
        }}
        QGroupBox {{
            background: {palette.bg_surface};
            border: 1px solid {palette.border};
            border-radius: {RADIUS.card}px;
            margin-top: 12px;
            padding-top: {SPACING.md}px;
            font-weight: 700;
            color: {palette.text_primary};
        }}
        QGroupBox::title {{
            subcontrol-origin: margin;
            left: 12px;
            padding: 0px {SPACING.sm}px;
        }}
        QFrame#mufinderOptionCard {{
            background: {palette.bg_surface_alt};
            border: 1px solid {palette.border};
            border-radius: {RADIUS.card}px;
        }}
        QFrame#mufinderOptionCard[selected="true"] {{
            background: {palette.bg_surface};
            border: 1px solid {palette.accent};
        }}
        QFrame#mufinderOptionCard[unavailable="true"] {{
            background: {palette.bg_primary};
            border: 1px solid {palette.border};
        }}
        QWidget#mufinderInlineGroup,
        QWidget#mufinderInlineGroup QLabel {{
            background: transparent;
        }}
        QRadioButton {{
            background: transparent;
        }}
        QCheckBox {{
            background: transparent;
        }}
        QToolButton#mufinderCheckedToolButton {{
            background: {palette.bg_surface_alt};
            border: 1px solid {palette.border};
            border-radius: {RADIUS.control}px;
            padding: {SPACING.xs}px;
            min-width: 24px;
            min-height: 24px;
        }}
        QToolButton#mufinderCheckedToolButton:checked {{
            background: {palette.bg_surface};
            border: 1px solid {palette.accent};
        }}
        QToolButton#mufinderCheckedToolButton:hover {{
            border: 1px solid {palette.accent_hover};
        }}
        {scroll_area}
        """


def clustering_toolbar_stylesheet() -> str:
    """Return the stylesheet of the clustering dendrogram's navigation toolbar."""

    palette = current_palette()
    t = type_scale()
    return f"""
        QToolBar#clusteringDendrogramToolbar {{
            border: none;
            background: transparent;
            spacing: 8px;
            padding: 0px;
        }}
        QPushButton#clusteringToolbarButton {{
            border: 1px solid {palette.border};
            border-radius: {RADIUS.control}px;
            padding: {SPACING.xs}px {SPACING.md}px;
            background: {palette.bg_surface};
            color: {palette.text_primary};
            font-size: {t.body}px;
            font-weight: 600;
        }}
        QPushButton#clusteringToolbarButton:hover {{
            border-color: {palette.accent};
            background: {palette.bg_surface_alt};
        }}
        QPushButton#clusteringToolbarButton:pressed {{
            border-color: {palette.accent_hover};
            background: {palette.bg_surface_alt};
        }}
        QPushButton#clusteringToolbarButton:checked,
        QPushButton#clusteringToolbarButton[active="true"] {{
            border-color: {palette.accent_pressed};
            background: {palette.accent};
            color: {text_on_accent(palette)};
        }}
        QPushButton#clusteringToolbarButton:checked:hover,
        QPushButton#clusteringToolbarButton[active="true"]:hover {{
            background: {palette.accent_hover};
        }}
        """


def transparent_spin_box_stylesheet() -> str:
    """Return the stylesheet of a spin box drawn straight on its card, arrows included."""

    return """
        QSpinBox {
            background: transparent;
        }
        QSpinBox::up-button,
        QSpinBox::down-button {
            background: transparent;
        }
        """


#: Default colour of a newly created UEP electrostatic-potential isosurface layer.
DEFAULT_UEP_ISOSURFACE_COLOR = "#dc2626"

_SWATCH_LIGHT_TEXT = "#ffffff"
_SWATCH_DARK_TEXT = "#1f1a17"


def contrasting_swatch_text_color(fill: QColor) -> QColor:
    """Return light or dark text colour with readable contrast over ``fill``."""

    luminance = (0.2126 * fill.redF()) + (0.7152 * fill.greenF()) + (0.0722 * fill.blueF())
    return QColor(_SWATCH_DARK_TEXT if luminance > 0.62 else _SWATCH_LIGHT_TEXT)


def uep_color_swatch_stylesheet(color: str) -> str:
    """Return the stylesheet for a round colour swatch in the UEP viewer legend."""

    return f"border-radius: 8px;border: 1px solid rgba(0, 0, 0, 0.14);background: {color};"


def uep_color_button_stylesheet(color: str) -> str:
    """Return the stylesheet for the UEP isosurface colour-picker button."""

    return (
        "min-width: 64px; "
        f"border: 1px solid rgba(0, 0, 0, 0.14); background: {color}; "
        f"color: {_SWATCH_LIGHT_TEXT};"
    )


@dataclass(frozen=True, slots=True)
class TexturePreviewColors:
    """Colours of the magnetic texture preview for one canvas (light or dark).

    The preview colours each moment arrow by its out-of-plane component, from
    ``negative`` (pointing down, at full length) through ``negative_zero`` and
    ``positive_zero`` to ``positive``, or, for a flat texture, by its length
    from ``magnitude_low`` to ``magnitude_high``.
    """

    surround: str
    plot_background: str
    frame: str
    placeholder_text: str
    zoom_box: str
    negative_zero: str
    negative: str
    positive_zero: str
    positive: str
    magnitude_low: str
    magnitude_high: str


def texture_preview_colors(canvas_mode: str) -> TexturePreviewColors:
    """Return the texture preview colours for ``canvas_mode`` (``"light"`` or ``"dark"``).

    The canvas follows the mode the user picked in the preview, whatever the
    theme: its frame, text and highlight colours come from the matching theme
    palette. The area around the canvas follows the current theme.
    """

    surround = current_palette().bg_surface
    if canvas_mode == THEME_DARK:
        dark = dark_palette()
        return TexturePreviewColors(
            surround=surround,
            plot_background="#111827",
            frame=dark.border,
            placeholder_text=dark.text_muted,
            zoom_box="#FFFFFF",
            negative_zero="#22D3EE",
            negative="#8B5CF6",
            positive_zero="#34D399",
            positive="#FACC15",
            magnitude_low="#22D3EE",
            magnitude_high="#FACC15",
        )
    light = light_palette()
    return TexturePreviewColors(
        surround=surround,
        plot_background="#FFFDF8",
        frame=light.border,
        placeholder_text=light.text_muted,
        zoom_box=light.accent,
        negative_zero="#1F6F78",
        negative="#3F2D5C",
        positive_zero="#5D9A57",
        positive=light.seal_gold,
        magnitude_low="#1F6F78",
        magnitude_high=light.accent,
    )


def _input_control_styles(p: MuFinderPalette, arrow_up: str, arrow_down: str) -> str:
    return f"""
    QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
        border: 1px solid {p.border};
        border-radius: {RADIUS.control}px;
        padding: {SPACING.xs}px {SPACING.sm}px;
        background: {p.bg_surface};
    }}
    /* A disabled input takes the disabled colour, so an ignored field reads as such. */
    QLineEdit:disabled, QPlainTextEdit:disabled, QTextEdit:disabled, QSpinBox:disabled,
    QDoubleSpinBox:disabled, QComboBox:disabled {{
        background: {p.bg_surface_alt};
        color: {p.text_disabled};
    }}
    QComboBox {{
        padding-right: {_COMBO_ARROW_GUTTER}px;
    }}
    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 24px;
        border: 0;
        border-left: 1px solid {p.border};
        border-top-right-radius: {RADIUS.control}px;
        border-bottom-right-radius: {RADIUS.control}px;
        background: {p.bg_surface_alt};
    }}
    QComboBox::drop-down:hover {{
        background: {p.bg_surface_alt};
        border-left-color: {p.accent};
    }}
    QComboBox::down-arrow {{
        image: url("{arrow_down}");
        width: 12px;
        height: 12px;
    }}
    QSpinBox, QDoubleSpinBox {{
        padding-right: {_SPIN_ARROW_GUTTER}px;
    }}
    QSpinBox::up-button, QDoubleSpinBox::up-button {{
        subcontrol-origin: border;
        subcontrol-position: top right;
        width: 22px;
        border: 0;
        border-left: 1px solid {p.border};
        border-bottom: 1px solid {p.border};
        border-top-right-radius: {RADIUS.control}px;
        background: {p.bg_surface_alt};
    }}
    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        subcontrol-origin: border;
        subcontrol-position: bottom right;
        width: 22px;
        border: 0;
        border-left: 1px solid {p.border};
        border-bottom-right-radius: {RADIUS.control}px;
        background: {p.bg_surface_alt};
    }}
    QSpinBox::up-button:hover,
    QDoubleSpinBox::up-button:hover,
    QSpinBox::down-button:hover,
    QDoubleSpinBox::down-button:hover {{
        background: {p.bg_surface_alt};
        border-left-color: {p.accent};
    }}
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
        image: url("{arrow_up}");
        width: 12px;
        height: 12px;
    }}
    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
        image: url("{arrow_down}");
        width: 12px;
        height: 12px;
    }}
    QSlider#mufinderSlider {{
        min-height: 34px;
        background: transparent;
        /* The focus ring (_FocusRing) marks a focused slider. */
        outline: none;
    }}
    QSlider#mufinderSlider::groove:horizontal {{
        height: 14px;
        border: 1px solid {p.border};
        border-radius: {ROUND_RADIUS.slider_groove}px;
        background: qlineargradient(
            x1: 0, y1: 0, x2: 1, y2: 0,
            stop: 0 {p.bg_surface_alt},
            stop: 1 {p.bg_primary}
        );
    }}
    QSlider#mufinderSlider::sub-page:horizontal {{
        border-radius: {ROUND_RADIUS.slider_groove}px;
        background: qlineargradient(
            x1: 0, y1: 0, x2: 1, y2: 0,
            stop: 0 {p.accent},
            stop: 1 {p.seal_gold}
        );
    }}
    QSlider#mufinderSlider::add-page:horizontal {{
        border-radius: {ROUND_RADIUS.slider_groove}px;
        background: {p.bg_surface_alt};
    }}
    QSlider#mufinderSlider::handle:horizontal {{
        width: 26px;
        margin: -9px 0;
        border: 2px solid {p.bg_surface};
        border-radius: {ROUND_RADIUS.slider_handle}px;
        background: {p.seal_gold};
    }}
    QSlider#mufinderSlider::handle:horizontal:hover {{
        background: {p.accent};
    }}
    QSlider#mufinderSlider::handle:horizontal:pressed {{
        background: {p.accent_hover};
    }}
    QSlider#mufinderSlider::groove:horizontal:disabled {{
        background: {p.bg_surface_alt};
    }}
    QSlider#mufinderSlider::sub-page:horizontal:disabled {{
        background: {p.border};
    }}
    QSlider#mufinderSlider::handle:horizontal:disabled {{
        background: {p.bg_surface};
        border-color: {p.border};
    }}
    """


def _item_view_styles(p: MuFinderPalette) -> str:
    # Grid lines divide cells rather than edge a control, so they are drawn at
    # half the border's strength; the table's frame keeps the full border.
    gridline = _mixed_colour(p.border, p.bg_surface, 0.5)
    return f"""
    QTreeWidget, QTableWidget, QListWidget {{
        border: 1px solid {p.border};
        border-radius: {RADIUS.control}px;
        gridline-color: {gridline};
        background: {p.bg_surface};
        alternate-background-color: {p.bg_surface_alt};
    }}
    QListWidget::item {{
        padding: {SPACING.xs}px;
        min-height: 18px;
    }}
    QTableWidget QTableCornerButton::section {{
        background: {p.bg_surface_alt};
        border: 0;
        border-right: 1px solid {p.border};
        border-bottom: 1px solid {p.border};
        border-top-left-radius: {RADIUS.control}px;
    }}
    QTableWidget[squareTopCorners="true"] {{
        border-top-left-radius: 0px;
        border-top-right-radius: 0px;
    }}
    QTreeWidget[squareTopCorners="true"] {{
        border-top-left-radius: 0px;
        border-top-right-radius: 0px;
    }}
    QTableWidget[hasVerticalScrollbar="true"] {{
        border-top-right-radius: 0px;
        border-bottom-right-radius: 0px;
    }}
    QTreeWidget[hasVerticalScrollbar="true"] {{
        border-top-right-radius: 0px;
        border-bottom-right-radius: 0px;
    }}
    QTableWidget[squareTopCorners="true"] QTableCornerButton::section {{
        border-top-left-radius: 0px;
    }}
    """


def _panel_container_styles(p: MuFinderPalette) -> str:
    return f"""
    QFrame#projectTreePanel {{
        border: none;
        background: transparent;
    }}
    QFrame#projectTreePanelHeader {{
        background: {p.bg_surface_alt};
        border: 1px solid {p.border};
        border-bottom: 1px solid {p.border};
        border-top-left-radius: {RADIUS.card}px;
        border-top-right-radius: {RADIUS.card}px;
    }}
    QLabel#projectTreePanelTitle {{
        font-weight: 600;
    }}
    QListView#projectNavigatorList {{
        background: transparent;
        border: none;
    }}
    QFrame#projectTreePanelBody {{
        border: 1px solid {p.border};
        border-top: 0px;
        border-bottom-left-radius: {RADIUS.card}px;
        border-bottom-right-radius: {RADIUS.card}px;
        background: {p.bg_surface};
    }}
    QFrame#projectDefaultsStrip {{
        border: 1px solid {p.border};
        border-radius: {RADIUS.card}px;
        background: {p.bg_surface};
    }}
    QFrame#factCard {{
        border: 1px solid {p.border};
        border-radius: {RADIUS.card}px;
        background: {p.bg_surface};
    }}
    QWidget#factCardFacts, QWidget#fact {{
        background: transparent;
    }}
    QFrame#factCardHairline {{
        border: none;
        background: {p.border};
    }}
    QFrame#factCard[factCardState="message"] {{
        border: none;
        background: transparent;
    }}
    QLabel#factCaption {{
        color: {p.text_muted};
        font-size: {type_scale().caption}px;
    }}
    QLabel#factValue {{
        color: {p.text_primary};
        font-weight: 600;
    }}
    QLabel#factCardMessage {{
        color: {p.text_muted};
    }}
    QFrame#mufinderHelpBubble {{
        border: 1px solid {p.border};
        background: {p.bg_surface};
    }}
    QLabel#mufinderHelpBubbleText {{
        color: {p.text_primary};
    }}
    QLabel#fieldCaption {{
        color: {p.text_muted};
        background: transparent;
    }}
    QFrame#projectDefaultsSeparator {{
        border: none;
        background: {p.border};
    }}
    QLabel#projectDefaultsCaption {{
        color: {p.text_muted};
        font-weight: 600;
    }}
    QLabel#projectDefaultsName {{
        color: {p.text_muted};
    }}
    QLabel#projectDefaultsValue {{
        font-weight: 600;
    }}
    QLabel#projectDefaultsValue[valueState="unset"] {{
        color: {p.text_muted};
        font-weight: 400;
    }}
    QLabel#projectDefaultsValue[valueState="stale"] {{
        color: {p.warning};
    }}
    QToolButton#projectDefaultsButton {{
        border: 1px solid {p.border};
        background: transparent;
        color: {p.text_primary};
        padding: {SPACING.xs}px {SPACING.sm}px;
        border-radius: {RADIUS.control}px;
    }}
    QToolButton#projectDefaultsButton:hover {{
        background: {p.bg_surface_alt};
    }}
    QDockWidget#jobDashboardDock {{
        border: 1px solid {p.border};
        border-radius: {RADIUS.card}px;
        background: {p.bg_surface};
    }}
    QMainWindow::separator {{
        height: {SPACING.xs}px;
        background: {p.border};
    }}
    QMainWindow::separator:hover {{
        background: {p.accent};
    }}
    QFrame#jobDashboardHeader {{
        background: {p.bg_surface_alt};
        border: 1px solid {p.border};
        border-top-left-radius: {RADIUS.card}px;
        border-top-right-radius: {RADIUS.card}px;
    }}
    QFrame#jobDashboardHeader[collapsed="true"] {{
        border-radius: {RADIUS.card}px;
    }}
    QFrame#jobDashboardHeader QLabel,
    QFrame#jobDashboardHeader QCheckBox,
    QWidget#jobDashboardSummary,
    QWidget#jobDashboardSummary QWidget {{
        background: transparent;
    }}
    QToolButton#jobDashboardToggle {{
        border: none;
        background: transparent;
        color: {p.text_primary};
        font-weight: 600;
        padding: {SPACING.xs}px {SPACING.sm}px;
    }}
    QToolButton#jobDashboardToggle:hover {{
        color: {p.accent};
    }}
    QToolButton#jobDashboardToggle:pressed {{
        color: {p.accent_hover};
    }}
    QLabel#jobSummaryEmpty {{
        color: {p.text_muted};
    }}
    /* A count is a toggle that filters the table by its state. Unticked it reads
       as plain text; ticked it has a border and a fill, so the ticked state does
       not rest on colour. The focus ring (_FocusRing) marks keyboard focus. */
    QToolButton#jobSummaryCount,
    QToolButton#jobSummaryShowAll {{
        border: 1px solid transparent;
        border-radius: {RADIUS.control}px;
        background: transparent;
        padding: 0px {SPACING.xs}px;
        outline: none;
    }}
    QToolButton#jobSummaryCount:hover,
    QToolButton#jobSummaryShowAll:hover {{
        border-color: {p.border};
        background: {p.bg_surface};
    }}
    QToolButton#jobSummaryCount:checked {{
        border-color: {p.text_muted};
        background: {p.bg_surface};
    }}
    QToolButton#jobSummaryCount:checked:hover {{
        border-color: {p.accent};
    }}
    QToolButton#jobSummaryShowAll {{
        color: {p.text_primary};
    }}
    QToolButton#jobSummaryShowAll:pressed {{
        border-color: {p.accent};
    }}
{_job_summary_count_styles(p)}
    QScrollArea#pageClipArea,
    QScrollArea#pageClipArea > QWidget#qt_scrollarea_viewport {{
        border: none;
        background: transparent;
    }}
    """


def _job_summary_count_styles(p: MuFinderPalette) -> str:
    """Colour each count in the Job Dashboard's summary as its state is coloured in the table."""

    return "".join(
        f"""
    QToolButton#jobSummaryCount[jobState="{word}"] {{
        color: {colour};
    }}"""
        for word, colour in _status_map(p).items()
    )


def _muon_generation_styles(p: MuFinderPalette) -> str:
    return f"""
    QGroupBox#muonGenerationSetupCard {{
        background: {p.bg_surface};
    }}
    QStackedWidget#muonGenerationParamStack {{
        background: {p.bg_surface};
        border: 0px;
    }}
    QWidget#muonGenerationRandomPage,
    QWidget#muonGenerationNearPage,
    QWidget#muonGenerationManualPage,
    QWidget#muonGenerationUepPage {{
        background: {p.bg_surface};
    }}
    QWidget#randomSeparationChoice,
    QWidget#randomCountChoice {{
        background: {p.bg_surface};
        border: 1px solid {p.border};
        border-radius: {RADIUS.control}px;
    }}
    QWidget#randomSeparationChoice QRadioButton,
    QWidget#randomCountChoice QRadioButton {{
        color: {p.text_muted};
        background: transparent;
    }}
    QWidget#randomSeparationChoice[active="true"],
    QWidget#randomCountChoice[active="true"] {{
        background: {p.bg_surface_alt};
        border: 1px solid {p.accent};
        border-radius: {RADIUS.control}px;
    }}
    QWidget#randomSeparationChoice[active="true"] QRadioButton,
    QWidget#randomCountChoice[active="true"] QRadioButton {{
        color: {p.text_primary};
        background: transparent;
    }}
    QWidget#randomSeparationChoice[active="true"] QLineEdit,
    QWidget#randomCountChoice[active="true"] QSpinBox {{
        border-color: {p.accent};
    }}
    QDialog#clusterPositionsDialog {{
        background: {p.bg_primary};
    }}
    QWidget#clusterPositionsCard {{
        background: {p.bg_surface};
        border: 1px solid {p.border};
        border-radius: {RADIUS.card}px;
    }}
    QWidget#clusterPositionsCard QLabel {{
        background: transparent;
    }}
    {_progress_bar_rules(p)}
    """


def _progress_bar_rules(p: MuFinderPalette) -> str:
    bars = ("QProgressBar#muonGenerationProgress", "QProgressBar#uepBatchProgress")
    rules = [
        f"""
    {", ".join(bars)} {{
        border: 1px solid {p.border};
        border-radius: {RADIUS.control}px;
        background: {p.bg_surface_alt};
        color: {p.text_primary};
        text-align: center;
        min-height: 22px;
    }}
    {", ".join(f"{bar}::chunk" for bar in bars)} {{
        border-radius: {RADIUS.control}px;
        margin: 1px;
    }}"""
    ]
    for state, colours in progress_bar_colours(p).items():
        selected = [f'{bar}[generationState="{state}"]' for bar in bars]
        rules.append(
            f"""
    {", ".join(selected)} {{
        color: {colours.text};
    }}
    {", ".join(f"{selector}::chunk" for selector in selected)} {{
        background: {colours.chunk};
    }}"""
        )
    return "".join(rules)


def _magnetic_field_styles(p: MuFinderPalette) -> str:
    return f"""
    QLineEdit#nuclearDirectionInput {{
        background: {p.bg_surface};
        border: 1px solid {p.border};
        color: {p.text_primary};
        border-radius: {RADIUS.control}px;
        padding: {SPACING.xs}px {SPACING.sm}px;
    }}
    QLineEdit#nuclearDirectionInput:disabled {{
        background: {p.bg_surface};
        color: {p.text_disabled};
    }}
    """


def _muon_relaxation_styles(p: MuFinderPalette) -> str:
    return f"""
    QTabWidget#mufinderTabs::pane,
    QTabWidget#jobTableTabs::pane,
    QTabWidget#analysisWorkspaceTabs::pane,
    QTabWidget#quantumAnalysisTabs::pane {{
        border: 1px solid {p.border};
        border-radius: {RADIUS.control}px;
        top: -1px;
        background: {p.bg_surface};
    }}
    QTabWidget#mufinderTabs,
    QTabWidget#jobTableTabs,
    QTabWidget#analysisWorkspaceTabs,
    QTabWidget#quantumAnalysisTabs {{
        background: transparent;
    }}
    QTabWidget#mufinderTabs > QStackedWidget > QWidget {{
        background: {p.bg_surface};
    }}
    QTabWidget#mufinderTabs QTabBar,
    QTabWidget#jobTableTabs QTabBar,
    QTabWidget#analysisWorkspaceTabs QTabBar,
    QTabWidget#quantumAnalysisTabs QTabBar {{
        background: transparent;
    }}
    QTabWidget#mufinderTabs QTabBar::tab,
    QTabWidget#jobTableTabs QTabBar::tab,
    QTabWidget#analysisWorkspaceTabs QTabBar::tab,
    QTabWidget#quantumAnalysisTabs QTabBar::tab {{
        background: {p.bg_surface_alt};
        color: {p.text_muted};
        border: 1px solid {p.border};
        border-bottom: none;
        border-top-left-radius: {RADIUS.control}px;
        border-top-right-radius: {RADIUS.control}px;
        padding: {SPACING.sm}px {SPACING.lg}px;
        margin-right: {_TAB_GAP}px;
        font-weight: 700;
    }}
    QTabWidget#mufinderTabs QTabBar::tab:selected,
    QTabWidget#jobTableTabs QTabBar::tab:selected,
    QTabWidget#analysisWorkspaceTabs QTabBar::tab:selected {{
        background: {p.bg_surface};
        color: {p.text_primary};
        border-color: {p.accent};
    }}
    QTabWidget#quantumAnalysisTabs QTabBar::tab:selected {{
        background: {p.bg_primary};
        color: {p.text_primary};
        border-color: {p.accent};
    }}
    QTabWidget#mufinderTabs[windowBackground="true"]::pane,
    QTabWidget#mufinderTabs[windowBackground="true"] > QStackedWidget > QWidget,
    QTabWidget#mufinderTabs[windowBackground="true"] QTabBar::tab:selected {{
        background: {p.bg_primary};
    }}
    QTabWidget#mufinderTabs QTabBar::tab:hover:!selected,
    QTabWidget#jobTableTabs QTabBar::tab:hover:!selected,
    QTabWidget#analysisWorkspaceTabs QTabBar::tab:hover:!selected,
    QTabWidget#quantumAnalysisTabs QTabBar::tab:hover:!selected {{
        background: {p.bg_surface};
        color: {p.text_primary};
    }}
    /* A disabled tab takes the disabled text of every control, in the regular
       weight, so it does not read as a tab that is only not selected. */
    QTabWidget#mufinderTabs QTabBar::tab:disabled,
    QTabWidget#jobTableTabs QTabBar::tab:disabled,
    QTabWidget#analysisWorkspaceTabs QTabBar::tab:disabled,
    QTabWidget#quantumAnalysisTabs QTabBar::tab:disabled {{
        color: {p.text_disabled};
        font-weight: 400;
    }}
    QDialog#quantumPhononAnalysisDialog,
    QDialog#quantumAnalysisHelpDialog,
    QTabWidget#quantumAnalysisTabs,
    QTabWidget#quantumAnalysisTabs::pane,
    QWidget#quantumAnalysisTabPage,
    QWidget#quantumAnalysisHelpContent {{
        background: {p.bg_primary};
    }}
    QToolButton#quantumAnalysisHelpButton {{
        background: {p.bg_surface_alt};
        color: {p.text_primary};
        border: 1px solid {p.border};
        border-radius: {ROUND_RADIUS.help_button}px;
        min-width: 24px;
        min-height: 24px;
        font-weight: 800;
    }}
    QToolButton#quantumAnalysisHelpButton:hover {{
        background: {p.bg_surface};
        border-color: {p.accent};
    }}
    QDialog#muonChargeStateDialog {{
        background: {p.bg_primary};
    }}
    QWidget#muonChargeStateCard {{
        background: {p.bg_surface};
        border: 1px solid {p.border};
        border-radius: {RADIUS.card}px;
    }}
    QWidget#muonChargeStateCard QLabel {{
        background: transparent;
    }}
    QRadioButton[chargeStateOption="true"] {{
        background: transparent;
        padding: {SPACING.xs}px;
        color: {p.text_primary};
    }}
    QRadioButton[chargeStateOption="true"]:checked {{
        color: {p.accent};
        font-weight: 700;
    }}
    """


def _scrollbar_styles(p: MuFinderPalette) -> str:
    return f"""
    QScrollBar:vertical {{
        background: transparent;
        width: 13px;
        margin: 4px 2px 4px 2px;
    }}
    QScrollBar::handle:vertical {{
        background: {p.seal_gold};
        border: 1px solid {p.border};
        border-radius: {RADIUS.control}px;
        min-height: 28px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {p.accent};
        border-color: {p.accent_hover};
    }}
    QScrollBar::handle:vertical:pressed {{
        background: {p.accent_hover};
        border-color: {p.accent_pressed};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
        background: transparent;
        border: none;
    }}
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: {p.bg_surface_alt};
        border-radius: {RADIUS.control}px;
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 13px;
        margin: 2px 4px 2px 4px;
    }}
    QScrollBar::handle:horizontal {{
        background: {p.seal_gold};
        border: 1px solid {p.border};
        border-radius: {RADIUS.control}px;
        min-width: 28px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background: {p.accent};
        border-color: {p.accent_hover};
    }}
    QScrollBar::handle:horizontal:pressed {{
        background: {p.accent_hover};
        border-color: {p.accent_pressed};
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0px;
        background: transparent;
        border: none;
    }}
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        background: {p.bg_surface_alt};
        border-radius: {RADIUS.control}px;
    }}
    QTreeWidget QScrollBar:horizontal, QTableWidget QScrollBar:horizontal, QListWidget QScrollBar:horizontal {{
        margin-left: 8px;
        margin-right: 8px;
    }}
    """


def _header_styles(p: MuFinderPalette) -> str:
    return f"""
    QHeaderView::section {{
        background: {p.bg_surface_alt};
        border: 0;
        border-bottom: 1px solid {p.border};
        padding: {SPACING.xs}px;
        font-weight: 600;
    }}
    /* A selected row's number, which shows the selection where controls fill the cells. */
    QTableWidget QHeaderView::section:vertical:checked {{
        background: {selected_row_fill(p)};
        color: {p.text_primary};
        border-left: {_SELECTED_ROW_BAR}px solid {p.accent};
    }}
    QHeaderView {{
        background: transparent;
    }}
    QTableWidget[hasVisibleVerticalHeader="false"] QHeaderView::section:horizontal:first {{
        border-top-left-radius: {RADIUS.control}px;
    }}
    QTreeWidget QHeaderView::section:horizontal:first {{
        border-top-left-radius: {RADIUS.control}px;
    }}
    QTableWidget[hasVisibleVerticalHeader="true"] QHeaderView::section:horizontal:first {{
        border-top-left-radius: 0px;
    }}
    QTableWidget[squareTopCorners="true"] QHeaderView::section:horizontal:first {{
        border-top-left-radius: 0px;
    }}
    QTreeWidget[squareTopCorners="true"] QHeaderView::section:horizontal:first {{
        border-top-left-radius: 0px;
    }}
    QTableWidget QHeaderView::section:horizontal:last {{
        border-top-right-radius: {RADIUS.control}px;
    }}
    QTreeWidget QHeaderView::section:horizontal:last {{
        border-top-right-radius: {RADIUS.control}px;
    }}
    QTableWidget[hasVerticalScrollbar="true"] QHeaderView::section:horizontal:last {{
        border-top-right-radius: 0px;
    }}
    QTreeWidget[hasVerticalScrollbar="true"] QHeaderView::section:horizontal:last {{
        border-top-right-radius: 0px;
    }}
    QTableWidget[squareTopCorners="true"] QHeaderView::section:horizontal:last {{
        border-top-right-radius: 0px;
    }}
    QTreeWidget[squareTopCorners="true"] QHeaderView::section:horizontal:last {{
        border-top-right-radius: 0px;
    }}
    """


def _button_styles(p: MuFinderPalette) -> str:
    # Standard dialog buttons (OK, Cancel, Yes, No, also inside QMessageBox)
    # stay plain like every other MuFinder button. Without this, a Linux
    # desktop's platform theme makes Fusion add an icon to each one.
    animation = active_toggle_colours(p)
    default = default_button_colours(p)
    return f"""
    QDialogButtonBox {{
        dialogbuttonbox-buttons-have-icons: 0;
    }}
    /* The focus ring (_FocusRing) marks these controls, so Fusion's own faint
       focus frame is not drawn as well. Item views keep theirs: it marks the
       current cell or row inside the ring. */
    QPushButton, QCheckBox, QRadioButton, QComboBox {{
        outline: none;
    }}
    QToolButton#plotPopOutButton {{
        background: {p.bg_surface};
        border: 1px solid {p.border};
        border-radius: {RADIUS.control}px;
        padding: 0px;
        min-width: 20px;
        min-height: 20px;
    }}
    QToolButton#plotPopOutButton:hover {{
        border-color: {p.accent};
    }}
    QPushButton {{
        border: 1px solid {p.border};
        border-radius: {RADIUS.control}px;
        padding: {SPACING.xs}px {SPACING.sm}px;
        min-height: {_STANDARD_BUTTON_HEIGHT - 2 * SPACING.xs - 2}px;
        background: {p.bg_surface};
    }}
    /* Hover changes the fill only, so a hovered button does not look like a
       page's main action. */
    QPushButton:hover {{
        background: {p.bg_surface_alt};
    }}
    QPushButton:pressed {{
        background: {p.bg_surface_alt};
    }}
    QPushButton:disabled {{
        color: {p.text_disabled};
    }}
    /* A page's one main action (mark_main_action): an accent outline and
       heavier text. The padding gives back the extra border pixel. */
    QPushButton[{MAIN_ACTION_PROPERTY}="true"] {{
        border: {_MAIN_ACTION_OUTLINE}px solid {p.accent};
        padding: {SPACING.xs - 1}px {SPACING.sm - 1}px;
        font-weight: 600;
    }}
    /* A dialog's default button, the one Enter presses, is filled. Only an
       answer in the button box takes the fill: other buttons in a dialog are
       not auto-default (_MuFinderStyle). */
    QDialogButtonBox QPushButton:default {{
        background: {default.fill};
        color: {default.text};
        border-color: {default.fill};
        font-weight: 600;
    }}
    QDialogButtonBox QPushButton:default:hover {{
        background: {default.hover_fill};
        border-color: {default.hover_fill};
    }}
    QDialogButtonBox QPushButton:default:pressed {{
        background: {default.pressed_fill};
        border-color: {default.pressed_fill};
    }}
    /* A disabled main action or default button looks like any disabled button. */
    QPushButton[{MAIN_ACTION_PROPERTY}="true"]:disabled,
    QDialogButtonBox QPushButton:default:disabled {{
        border: 1px solid {p.border};
        padding: {SPACING.xs}px {SPACING.sm}px;
        background: {p.bg_surface};
        color: {p.text_disabled};
        font-weight: normal;
    }}
    /* A row control that will act on the whole multi-row selection. The
       selected row behind it is tinted with the accent colour, so the marker
       uses the text colour to stand apart from it, and the padding gives back the
       extra border pixel so the control (and its column) keeps its size. */
    QPushButton[multiRowTarget="true"],
    QToolButton[multiRowTarget="true"],
    QComboBox[multiRowTarget="true"] {{
        border: 2px solid {p.text_primary};
    }}
    QPushButton[multiRowTarget="true"] {{
        padding: {SPACING.xs - 1}px {SPACING.sm - 1}px;
    }}
    /* The Job Dashboard's Dismiss button: its icon alone, in a square as tall
       as the row's text buttons. */
    QPushButton#jobRowDismissButton {{
        padding: {SPACING.xs}px;
    }}
    QPushButton#jobRowDismissButton[multiRowTarget="true"] {{
        padding: {SPACING.xs - 1}px;
    }}
    QComboBox[multiRowTarget="true"] {{
        padding: {SPACING.xs - 1}px {_COMBO_ARROW_GUTTER - 1}px {SPACING.xs - 1}px {SPACING.sm - 1}px;
    }}
    QCheckBox#rowCheckBox {{
        margin-left: 16px;
    }}
    QCheckBox#rowCheckBox[multiRowTarget="true"]::indicator {{
        border: 2px solid {p.text_primary};
    }}
    QPushButton#mufinderIconButton {{
        padding: 0px;
        min-height: 0px;
    }}
    QPushButton#overviewActionButton {{
        border-color: {p.accent};
        background: {p.bg_surface};
        font-weight: 600;
        padding: {SPACING.xs}px {SPACING.sm}px;
        min-height: 0px;
    }}
    QPushButton#overviewActionButton:hover {{
        background: {p.bg_surface_alt};
    }}
    /* A disabled link (the Site catalogue's Used in links while choosing
       sites) takes the plain disabled button look, so it does not read as clickable. */
    QPushButton#overviewActionButton:disabled {{
        border-color: {p.border};
        color: {p.text_disabled};
        font-weight: normal;
    }}
    QPushButton#phononAnimationButton[animationRunning="true"] {{
        background: {animation.fill};
        color: {animation.text};
        border: 1px solid {animation.fill};
        font-weight: 700;
    }}
    QPushButton#phononAnimationButton[animationRunning="true"]:hover,
    QPushButton#phononAnimationButton[animationRunning="true"]:pressed {{
        background: {animation.hover_fill};
        border-color: {animation.hover_fill};
    }}
    QToolButton#sectionToggleButton {{
        border: none;
        background: transparent;
        color: {p.text_primary};
        font-weight: 600;
        padding: {SPACING.xs}px {SPACING.xs}px;
    }}
    QToolButton#sectionToggleButton:hover {{
        color: {p.accent};
    }}
    QToolButton#sectionToggleButton:pressed {{
        color: {p.accent_hover};
    }}
    QToolButton#mufinderHelpButton {{
        border: 1px solid {p.border};
        border-radius: {RADIUS.control}px;
        padding: {SPACING.xs}px;
        min-width: 24px;
        min-height: 24px;
        background: {p.bg_surface};
    }}
    QToolButton#mufinderInlineHelpButton {{
        border: 1px solid transparent;
        border-radius: {RADIUS.control}px;
        padding: 0px {SPACING.xs}px;
        background: transparent;
    }}
    QToolButton#mufinderInlineHelpButton:hover {{
        border-color: {p.border};
        background: {p.bg_surface_alt};
    }}
    QToolButton#mufinderInlineHelpButton:pressed {{
        border-color: {p.accent_hover};
        background: {p.bg_surface_alt};
    }}
    QToolButton#mufinderHelpButton:hover {{
        border-color: {p.accent};
        background: {p.bg_surface_alt};
    }}
    QToolButton#mufinderHelpButton:pressed {{
        border-color: {p.accent_hover};
        background: {p.bg_surface_alt};
    }}
    QToolButton#mufinderCheckedToolButton {{
        border: 1px solid {p.border};
        border-radius: {RADIUS.control}px;
        padding: {SPACING.xs}px;
        min-width: 24px;
        min-height: 24px;
        background: {p.bg_surface_alt};
    }}
    QToolButton#mufinderCheckedToolButton:checked {{
        border-color: {p.accent};
        background: {p.bg_surface};
    }}
    QToolButton#mufinderCheckedToolButton:hover {{
        border-color: {p.accent_hover};
    }}
    QPushButton#viewerToggleButton:checked {{
        border-color: {p.accent};
        background: {navigator_colours(p).selected_fill};
    }}
    """


def _label_styles(p: MuFinderPalette, heading_font: str) -> str:
    t = type_scale()
    return f"""
    QLabel#sectionTitle {{
        font-size: {t.section}px;
        font-weight: 600;
        font-family: "{heading_font}";
        color: {p.text_primary};
    }}
    QLabel#sectionSubtitle {{
        font-size: {t.body}px;
        color: {p.text_muted};
    }}
    QLabel#subsectionTitle {{
        font-size: {t.emphasis}px;
        font-weight: 600;
        font-family: "{heading_font}";
        color: {p.text_primary};
    }}
    QLabel#fieldHeading {{
        font-weight: 600;
        color: {p.text_primary};
    }}
    QLabel#hintText {{
        font-size: {t.caption}px;
        color: {p.text_muted};
    }}
    QLabel#mixedValueMarker {{
        font-size: {t.caption}px;
        font-style: italic;
        color: {p.warning};
    }}
    QLabel#warningText {{
        color: {p.warning};
        font-weight: 600;
    }}
    QLabel#errorText {{
        color: {p.danger};
        font-weight: 600;
    }}
    QLabel#homeHeroTitle {{
        font-size: {t.page}px;
        font-weight: 700;
        font-family: "{heading_font}";
        color: {p.text_primary};
    }}
    QLabel#homeHeroSubtitle {{
        font-size: {t.emphasis}px;
        color: {p.text_muted};
    }}
    QLabel#cardTitle {{
        font-size: {t.emphasis}px;
        font-weight: 600;
        font-family: "{heading_font}";
    }}
    QLabel#cardBody {{
        font-size: {t.body}px;
        color: {p.text_muted};
    }}
    QLabel#recentProjectName {{
        font-size: {t.body}px;
        font-weight: 600;
        color: {p.text_primary};
    }}
    QLabel#recentProjectFolder {{
        font-size: {t.caption}px;
        color: {p.text_muted};
    }}
    QLabel#overviewCardTitle {{
        font-size: {t.emphasis}px;
        font-weight: 700;
        font-family: "{heading_font}";
        color: {p.text_primary};
    }}
    QLabel#overviewSummaryValue {{
        color: {p.text_primary};
        font-size: {t.body}px;
    }}
    QLabel#overviewPlaceholder {{
        color: {p.text_muted};
        font-size: {t.body}px;
    }}
    QLabel#uepIsosurfaceMinorLabel {{
        color: {p.text_muted};
        font-size: {t.caption}px;
        font-weight: 600;
    }}
    QLabel#uepIsosurfaceBound {{
        color: {p.text_muted};
        font-size: {t.caption}px;
        font-weight: 600;
    }}
    QLabel#uepIsosurfaceStatusLabel {{
        color: {p.text_muted};
        font-size: {t.body}px;
        font-weight: 500;
        line-height: 1.35em;
    }}
    QLabel#uepIsosurfaceStatusLabel[statusKind="busy"] {{
        color: {p.status_running};
    }}
    QLabel#uepIsosurfaceStatusLabel[statusKind="success"] {{
        color: {p.status_completed};
    }}
    QLabel#uepIsosurfaceStatusLabel[statusKind="exported"] {{
        color: {p.status_ready};
    }}
    QLabel#uepIsosurfaceStatusLabel[statusKind="error"] {{
        color: {p.status_failed};
    }}
    QLabel#expeditionTrailTitle {{
        font-size: {t.emphasis}px;
        font-weight: 700;
        font-family: "{heading_font}";
        color: {p.text_primary};
    }}
    QLabel#expeditionTrailHint {{
        font-size: {t.body}px;
        color: {p.text_muted};
    }}
    QLabel#expeditionLegendComplete {{
        color: {p.seal_gold};
        font-weight: 600;
    }}
    QLabel#expeditionLegendCurrent {{
        color: {p.accent};
        font-weight: 600;
    }}
    QLabel#expeditionLegendPending {{
        color: {p.text_muted};
        font-weight: 600;
    }}
    QLabel#journalDayHeader {{
        font-size: {t.section}px;
        font-weight: 700;
        font-family: "{heading_font}";
        color: {p.text_primary};
        padding-top: {SPACING.xs}px;
    }}
    QLabel#journalEntryTitle {{
        font-size: {t.body}px;
        font-weight: 700;
        font-family: "{heading_font}";
        color: {p.text_primary};
    }}
    QLabel#journalWorkflowLabel {{
        font-size: {t.caption}px;
        font-weight: 600;
        color: {p.text_muted};
    }}
    QLabel#journalEntryBody {{
        font-size: {t.body}px;
        color: {p.text_primary};
    }}
    QLabel#journalDetailTime {{
        font-size: {t.caption}px;
        color: {p.text_muted};
    }}
    QLabel#journalDetailLine {{
        font-size: {t.body}px;
        color: {p.text_primary};
    }}
    QLabel#journalEmptyState {{
        font-size: {t.body}px;
        color: {p.text_muted};
        padding: {SPACING.lg}px;
    }}
    QLabel#journalStamp {{
        min-width: 10px;
        max-width: 10px;
        min-height: 10px;
        max-height: 10px;
        border-radius: {ROUND_RADIUS.journal_stamp}px;
        background: {p.border};
    }}
    QLabel#journalStamp[stampKind="milestone"] {{
        background: {p.text_muted};
    }}
    QLabel#journalStamp[stampKind="success"] {{
        background: {p.seal_gold};
    }}
    QLabel#journalStamp[stampKind="warning"] {{
        background: {p.warning};
    }}
    QLabel#journalStamp[stampKind="danger"] {{
        background: {p.danger};
    }}
    QLabel#phononAnimationStatusLabel {{
        color: {p.text_muted};
        font-weight: 600;
        padding: 0px {SPACING.xs}px;
    }}
    QLabel#phononAnimationStatusLabel[animationRunning="true"] {{
        color: {p.success};
        font-weight: 700;
    }}
    """


def _card_and_menu_styles(p: MuFinderPalette) -> str:
    return f"""
    QFrame#homeCard {{
        border: 1px solid {p.border};
        border-radius: {RADIUS.card}px;
        background: {p.bg_surface};
    }}
    QFrame#homeCard:hover {{
        border-color: {p.accent};
    }}
    QFrame#overviewCard {{
        border: 1px solid {p.border};
        border-radius: {RADIUS.card}px;
        background: {p.bg_surface};
    }}
    QFrame#overviewPinnedZone {{
        border: 2px dashed {p.border};
        border-radius: {RADIUS.card}px;
        background: {p.bg_surface_alt};
    }}
    QFrame#muonSummaryViewerFrame,
    QFrame#cellSurveyViewerFrame {{
        border: 1px solid {p.border};
        border-radius: {RADIUS.card}px;
        background: {p.bg_primary};
    }}
    QWidget#muonSummaryPanelBody {{
        background: transparent;
    }}
    QFrame#mufinderOptionCard {{
        border: 1px solid {p.border};
        border-radius: {RADIUS.card}px;
        background: {p.bg_surface_alt};
    }}
    QFrame#mufinderVerdictCard {{
        border: 1px solid {p.border};
        border-left: 4px solid {p.success};
        border-radius: {RADIUS.card}px;
        background: {p.bg_surface_alt};
    }}
    QFrame#mufinderVerdictCard[tone="constraint"] {{
        border-left-color: {p.success};
    }}
    QFrame#mufinderVerdictCard[tone="muted"] {{
        border-left-color: {p.text_muted};
    }}
    QFrame#mufinderVerdictCard[tone="warning"] {{
        border-left-color: {p.warning};
    }}
    QFrame#mufinderVerdictCard QLabel {{
        background: transparent;
    }}
    QFrame#mufinderOptionCard[selected="true"] {{
        border-color: {p.accent};
        background: {p.bg_surface};
    }}
    QFrame#mufinderOptionCard[unavailable="true"] {{
        border-color: {p.border};
        background: {p.bg_primary};
    }}
    QFrame#mufinderOptionCard QRadioButton {{
        font-weight: 600;
        spacing: {SPACING.sm}px;
    }}
    QWidget#mufinderInlineGroup,
    QWidget#mufinderInlineGroup QLabel {{
        background: transparent;
    }}
    QFrame#analysisSliderPanel,
    QFrame#uepIsosurfaceInfoCard,
    QFrame#connectedToleranceScanPanel {{
        border: 1px solid {p.border};
        border-radius: {RADIUS.card}px;
        background: {p.bg_surface};
    }}
    QFrame#uepIsosurfaceStatusCard {{
        border: 1px solid {p.border};
        border-radius: {RADIUS.card}px;
        background: {p.bg_surface};
    }}
    QFrame#journalEntryCard {{
        border: 1px solid {p.border};
        border-left: 4px solid {p.border};
        border-radius: {RADIUS.card}px;
        background: {p.bg_surface};
    }}
    QWidget#journalCardHeader, QWidget#journalEntryDetails {{
        background: transparent;
    }}
    QFrame#journalEntryCard:focus {{
        border-top-color: {p.text_primary};
        border-right-color: {p.text_primary};
        border-bottom-color: {p.text_primary};
    }}
    QFrame#journalEntryCard[stampKind="milestone"] {{
        border-left-color: {p.border};
    }}
    QFrame#journalEntryCard[stampKind="success"] {{
        border-left-color: {p.seal_gold};
    }}
    QFrame#journalEntryCard[stampKind="warning"] {{
        border-left-color: {p.warning};
    }}
    QFrame#journalEntryCard[stampKind="danger"] {{
        border-left-color: {p.danger};
    }}
    QMenu::item:selected {{
        background: {p.accent};
        color: {text_on_accent(p)};
    }}
    /* A disabled action takes the disabled colour and no hover highlight, so it
       never looks clickable; its tooltip says why it is unavailable. */
    QMenu::item:disabled, QMenu::item:disabled:selected {{
        background: transparent;
        color: {p.text_disabled};
    }}
    """


def _indicator_styles(
    p: MuFinderPalette,
    check_glyph: str,
    check_disabled_glyph: str,
    dash_glyph: str,
    dash_disabled_glyph: str,
    dot_glyph: str,
) -> str:
    # The same treatment is applied to standalone QCheckBox/QRadioButton widgets
    # and to checkable item-view rows (QTreeView/QTableView/QListView indicators),
    # so a table's checkboxes match the form checkboxes instead of falling back
    # to the plain Fusion indicator.
    return f"""
    QCheckBox::indicator, QRadioButton::indicator,
    QTreeView::indicator, QTableView::indicator, QListView::indicator {{
        width: 16px;
        height: 16px;
        border: 1px solid {p.border};
        background: {p.bg_surface};
    }}
    QCheckBox::indicator,
    QTreeView::indicator, QTableView::indicator, QListView::indicator {{
        border-radius: {RADIUS.control}px;
    }}
    QRadioButton::indicator {{
        border-radius: {ROUND_RADIUS.radio_indicator}px;
    }}
    QCheckBox::indicator:hover, QRadioButton::indicator:hover {{
        border-color: {p.accent};
    }}
    QCheckBox::indicator:checked,
    QTreeView::indicator:checked, QTableView::indicator:checked, QListView::indicator:checked {{
        background: {p.accent};
        border-color: {p.accent};
        image: url("{check_glyph}");
    }}
    QCheckBox::indicator:checked:hover {{
        background: {p.accent_hover};
        border-color: {p.accent_hover};
    }}
    QCheckBox::indicator:indeterminate,
    QTreeView::indicator:indeterminate, QTableView::indicator:indeterminate, QListView::indicator:indeterminate {{
        background: {p.accent};
        border-color: {p.accent};
        image: url("{dash_glyph}");
    }}
    QRadioButton::indicator:checked {{
        border-color: {p.accent};
        image: url("{dot_glyph}");
    }}
    QRadioButton::indicator:checked:hover {{
        border-color: {p.accent_hover};
    }}
    QCheckBox::indicator:disabled, QRadioButton::indicator:disabled,
    QTreeView::indicator:disabled, QTableView::indicator:disabled, QListView::indicator:disabled {{
        background: {p.bg_surface_alt};
        border-color: {p.border};
    }}
    QCheckBox::indicator:checked:disabled,
    QTreeView::indicator:checked:disabled,
    QTableView::indicator:checked:disabled,
    QListView::indicator:checked:disabled {{
        image: url("{check_disabled_glyph}");
    }}
    QCheckBox::indicator:indeterminate:disabled,
    QTreeView::indicator:indeterminate:disabled,
    QTableView::indicator:indeterminate:disabled,
    QListView::indicator:indeterminate:disabled {{
        image: url("{dash_disabled_glyph}");
    }}
    QCheckBox:disabled, QRadioButton:disabled {{
        color: {p.text_disabled};
    }}
    """


def _build_stylesheet(p: MuFinderPalette) -> str:
    heading_font = heading_font_family()
    arrow_down = _arrow_asset_path("down", p.text_primary)
    arrow_up = _arrow_asset_path("up", p.text_primary)
    check_glyph = _indicator_glyph_path("check", text_on_accent(p))
    check_disabled_glyph = _indicator_glyph_path("check", p.text_disabled)
    dash_glyph = _indicator_glyph_path("dash", text_on_accent(p))
    dash_disabled_glyph = _indicator_glyph_path("dash", p.text_disabled)
    dot_glyph = _indicator_glyph_path("dot", p.accent)
    sections = (
        _base_widget_styles(p),
        _input_control_styles(p, arrow_up, arrow_down),
        _indicator_styles(
            p,
            check_glyph,
            check_disabled_glyph,
            dash_glyph,
            dash_disabled_glyph,
            dot_glyph,
        ),
        _item_view_styles(p),
        _panel_container_styles(p),
        _muon_generation_styles(p),
        _muon_relaxation_styles(p),
        _magnetic_field_styles(p),
        _scrollbar_styles(p),
        _header_styles(p),
        _button_styles(p),
        _label_styles(p, heading_font),
        _card_and_menu_styles(p),
    )
    return "\n".join(sections)


# Buttons in a button box that are not answers: they never become the default.
_HELPER_BUTTON_ROLES = (
    QDialogButtonBox.ButtonRole.ResetRole,
    QDialogButtonBox.ButtonRole.HelpRole,
    QDialogButtonBox.ButtonRole.DestructiveRole,
)
# A button box with one of these answers is where a dialog's Enter goes.
_ANSWER_BUTTON_ROLES = (
    QDialogButtonBox.ButtonRole.AcceptRole,
    QDialogButtonBox.ButtonRole.YesRole,
    QDialogButtonBox.ButtonRole.ApplyRole,
)


_ENTER_KEYS = (Qt.Key.Key_Return, Qt.Key.Key_Enter)


class _DialogEnterKeys(QObject):
    """Make Enter on a focused dialog button press the dialog's default.

    The GNOME platform theme (and so Qt on a GNOME desktop) lists Return and Enter
    among the keys that press a focused button, whatever its auto-default, so there
    Enter on ``Browse…``, ``Details`` or a destructive answer would press it while the
    filled default says otherwise. Installed on each push button and tool button in a
    dialog, this presses the dialog's enabled default instead and consumes the key, as
    Qt does on other platforms. A dialog with no default or no button box, the default
    itself, Space and Enter with a modifier are left alone; a disabled default or a
    repeated key presses nothing.
    """

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if event.type() != QEvent.Type.KeyPress or not isinstance(event, QKeyEvent):
            return False
        key = event.key()
        modifiers = event.modifiers()
        if key not in _ENTER_KEYS or not (
            modifiers == Qt.KeyboardModifier.NoModifier
            or (modifiers == Qt.KeyboardModifier.KeypadModifier and key == Qt.Key.Key_Enter)
        ):
            return False
        if not isinstance(watched, (QPushButton, QToolButton)) or (
            isinstance(watched, QPushButton) and watched.isDefault()
        ):
            return False
        window = watched.window()
        # A dialog without a button box answers Enter its own way (the asset editors
        # press the focused button), as on every platform before.
        if window.findChild(QDialogButtonBox) is None:
            return False
        default = next(
            (
                button
                for button in window.findChildren(QPushButton)
                if button.isDefault() and button.isVisible() and button.window() is window
            ),
            None,
        )
        if default is None:
            return False
        if default.isEnabled() and not event.isAutoRepeat():
            default.click()
        return True


#: QStyle's message-box and line-edit icons -> the role in ``mufinder.app.icons`` drawn instead.
_STANDARD_ICON_ROLES = {
    QStyle.StandardPixmap.SP_MessageBoxInformation: "info",
    QStyle.StandardPixmap.SP_MessageBoxWarning: "warning",
    QStyle.StandardPixmap.SP_MessageBoxCritical: "error",
    QStyle.StandardPixmap.SP_MessageBoxQuestion: "question",
    QStyle.StandardPixmap.SP_LineEditClearButton: "remove",
}


#: The width of the accent bar of a selected table, tree or list row. A cell's text
#: starts 3 px in, so the navigator's wider bar would touch it.
_SELECTED_ROW_BAR = 2

#: The backgrounds an item view draws behind a row and behind each of its cells.
_ITEM_PANELS = (
    QStyle.PrimitiveElement.PE_PanelItemViewRow,
    QStyle.PrimitiveElement.PE_PanelItemViewItem,
)


def _is_selected_item(option: Any, widget: QWidget | None) -> bool:
    """Whether ``option`` is a selected cell of a table, tree or list, not of a combo box's popup."""

    return (
        isinstance(widget, (QTableWidget, QTreeWidget, QListWidget))
        and isinstance(option, QStyleOptionViewItem)
        and bool(option.state & QStyle.StateFlag.State_Selected)
    )


def _own_text_colour_option(option: QStyleOptionViewItem) -> QStyleOptionViewItem:
    """Return a copy of ``option`` whose selected text takes the cell's own text colour."""

    own_text = QStyleOptionViewItem(option)
    palette = QPalette(option.palette)
    for group in (
        QPalette.ColorGroup.Active,
        QPalette.ColorGroup.Inactive,
        QPalette.ColorGroup.Disabled,
    ):
        palette.setBrush(
            group,
            QPalette.ColorRole.HighlightedText,
            palette.brush(group, QPalette.ColorRole.Text),
        )
    own_text.palette = palette
    return own_text


def _draw_selected_row_marks(painter: QPainter, rect: QRect, view: QAbstractItemView) -> None:
    """Draw a selected row's accent bar and, in a striped view, its underline.

    The stripe is as light as the tint, so a striped row needs the line to read as
    selected. The painter is clipped to one cell, so the bar at the row's left edge
    shows only in the leftmost shown cell; a view that selects single cells gets a bar
    in each selected one.
    """

    accent = current_palette().accent
    if view.alternatingRowColors():
        painter.fillRect(
            QRect(rect.left(), rect.bottom(), rect.width(), 1), QColor(selected_row_underline())
        )
    left = rect.left()
    whole_rows = view.selectionBehavior() == QAbstractItemView.SelectionBehavior.SelectRows
    if whole_rows and isinstance(view, (QTableWidget, QTreeWidget)):
        header = view.horizontalHeader() if isinstance(view, QTableWidget) else view.header()
        shown = (header.logicalIndex(position) for position in range(header.count()))
        first = next((column for column in shown if not header.isSectionHidden(column)), None)
        if first is None:
            return
        left = header.sectionViewportPosition(first)
    painter.fillRect(QRect(left, rect.top(), _SELECTED_ROW_BAR, rect.height()), QColor(accent))


class _MuFinderStyle(QProxyStyle):
    """The Fusion style, with only a dialog's answers auto-default and MuFinder's icons.

    Qt makes every push button in a dialog auto-default: while one has focus it is
    the default button, so Enter presses it and it takes the default button's fill.
    A click gives a button focus on Linux, so the fill would move to ``Browse…`` or
    ``Reset``. Here a reset, help or destructive button in a button box is not
    auto-default, and nor is a button outside the box when the box holds an accept
    answer, so Enter presses the dialog's default from them and the safe default of
    a destructive question stays the one filled. A dialog whose box holds only
    ``Close`` or ``Cancel``, or that has no box, keeps Qt's behaviour: an action
    button outside the box, such as ``Calculate``, is what Enter presses there.
    Every push button and tool button in a dialog also gets ``_DialogEnterKeys``, so
    that holds on every platform.

    Every message box, ``QMessageBox.warning`` and its siblings included, asks the
    style for its icon, and so does a line edit's clear button: they get the
    family's icon instead of the desktop theme's, the ink for information and
    questions, the theme's warning and danger colours for warnings and errors. A
    message box asks again when the theme changes, so an open box follows it.

    A selected row of a table, tree or list is tinted with the accent and marked by an
    accent bar at its left edge, and each cell keeps its own text colour. Its current cell
    has an accent outline while the view has the keyboard focus.
    """

    def __init__(self, key: str) -> None:
        super().__init__(key)
        self._enter_keys = _DialogEnterKeys(self)

    def polish(self, target: Any) -> Any:  # One override for QStyle's three overloads.
        result = super().polish(target)
        if not isinstance(target, (QPushButton, QToolButton)):
            return result
        window = target.window()
        if not isinstance(window, QDialog):
            return result
        target.installEventFilter(self._enter_keys)
        if not isinstance(target, QPushButton) or not target.autoDefault():
            return result
        parent = target.parentWidget()
        if isinstance(parent, QDialogButtonBox):
            helper = parent.buttonRole(target) in _HELPER_BUTTON_ROLES
        else:
            box = window.findChild(QDialogButtonBox)
            helper = box is not None and any(
                box.buttonRole(button) in _ANSWER_BUTTON_ROLES for button in box.buttons()
            )
        if helper:
            target.setAutoDefault(False)
        return result

    def drawPrimitive(self, element, option, painter, widget=None) -> None:  # noqa: N802 - Qt API.
        if element in _ITEM_PANELS and _is_selected_item(option, widget):
            painter.fillRect(option.rect, QColor(selected_row_fill()))
            if element == QStyle.PrimitiveElement.PE_PanelItemViewRow and isinstance(
                widget, QTreeWidget
            ):
                # The row's indentation, left of its first cell.
                _draw_selected_row_marks(painter, option.rect, widget)
            return
        super().drawPrimitive(element, option, painter, widget)

    def drawControl(self, element, option, painter, widget=None) -> None:  # noqa: N802 - Qt API.
        if element != QStyle.ControlElement.CE_ItemViewItem or not _is_selected_item(
            option, widget
        ):
            super().drawControl(element, option, painter, widget)
            return
        cell = _own_text_colour_option(option)
        # Fusion's focus rectangle is a translucent fill over the text, which dulls it.
        cell.state &= ~QStyle.StateFlag.State_HasFocus
        super().drawControl(element, cell, painter, widget)
        if option.state & QStyle.StateFlag.State_HasFocus:
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.setPen(QPen(QColor(current_palette().accent), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(option.rect.adjusted(0, 0, -1, -1))
            painter.restore()
        _draw_selected_row_marks(painter, option.rect, widget)

    def standardIcon(self, standard_icon, option=None, widget=None):  # noqa: N802 - Qt API.
        role = _STANDARD_ICON_ROLES.get(standard_icon)
        if role is not None:
            from mufinder.app.icons import icon

            return icon(role)
        return super().standardIcon(standard_icon, option, widget)


def apply_base_style(app: QApplication) -> None:
    """Force the shared Fusion base style for cross-platform consistency.

    Without this Qt uses each platform's native style (macOS/Windows/Linux),
    which leaks through on controls the stylesheet does not fully override and
    makes the same UI look different per OS. Fusion is the same everywhere and
    is fully styleable, so MuFinder renders identically on every platform.

    Idempotent per application instance: re-applying the style would needlessly
    rebuild and re-polish every widget on each theme toggle, so we set it once.
    """

    global _BASE_STYLE_APP, _BASE_STYLE_INSTANCE

    if (
        _BASE_STYLE_APP is app
        and _BASE_STYLE_INSTANCE is not None
        and shiboken6.isValid(_BASE_STYLE_INSTANCE)
    ):
        return
    style = _MuFinderStyle(_BASE_STYLE)
    app.setStyle(style)
    _BASE_STYLE_APP = app
    _BASE_STYLE_INSTANCE = style


def apply_theme(app: QApplication, mode: str) -> str:
    """Apply MuFinder look-and-feel and return resolved light/dark mode."""

    global _CURRENT_PALETTE, _CURRENT_TYPE_SCALE, _APPLIED_THEME_STATE

    ensure_fonts_loaded()
    apply_base_style(app)

    resolved = resolve_theme_mode(mode)
    desired_scale = _scaled_type_scale(text_scale())
    applied = _APPLIED_THEME_STATE
    if (
        applied is not None
        and applied.app is app
        and applied.mode == resolved
        and applied.type_scale == desired_scale
        and _CURRENT_PALETTE.mode == resolved
        and _CURRENT_TYPE_SCALE == desired_scale
        and applied.stylesheet
        and app.styleSheet() == applied.stylesheet
    ):
        if app.palette() != applied.app_palette:
            app.setPalette(applied.app_palette)
        if QToolTip.palette() != applied.tooltip_palette:
            QToolTip.setPalette(applied.tooltip_palette)
        if app.font() != applied.font:
            app.setFont(applied.font)
        _ensure_table_corner_styler(app)
        _ensure_focus_ring_tracker(app)
        return resolved

    _CURRENT_PALETTE = dark_palette() if resolved == THEME_DARK else light_palette()
    if _CURRENT_TYPE_SCALE != desired_scale:
        _CURRENT_TYPE_SCALE = desired_scale
        # A plot already open takes the new sizes when it is next drawn afresh. Before the
        # first plot there is nothing to refresh, and matplotlib is not loaded for it.
        if "matplotlib" in sys.modules:
            apply_plot_text_style()

    qpalette = _build_palette(_CURRENT_PALETTE)
    app.setPalette(qpalette)
    # Tooltips keep a palette of their own, taken from the desktop theme.
    QToolTip.setPalette(qpalette)
    stylesheet = _build_stylesheet(_CURRENT_PALETTE)
    app.setStyleSheet(stylesheet)
    _ensure_table_corner_styler(app)
    _ensure_focus_ring_tracker(app)

    font = QFont(body_font_family())
    # Pixel size, not point size: the stylesheet declares every label size in
    # px, and point-to-pixel conversion differs per platform (macOS logical
    # 72 dpi vs Windows 96 dpi), which made Windows body text ~33% larger
    # than every px-sized label. The desktop's text size reaches both through
    # type_scale().
    font.setPixelSize(type_scale().caption)
    app.setFont(font)
    _APPLIED_THEME_STATE = _AppliedThemeState(
        app=app,
        mode=resolved,
        type_scale=desired_scale,
        stylesheet=stylesheet,
        app_palette=QPalette(app.palette()),
        tooltip_palette=QPalette(QToolTip.palette()),
        font=QFont(app.font()),
    )
    return resolved
