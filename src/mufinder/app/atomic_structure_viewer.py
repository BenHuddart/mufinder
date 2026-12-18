"""Embedded 3D atomic structure viewer for host structures."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from copy import deepcopy
from functools import cache, wraps
import importlib.util
import logging
import math
from typing import Any, Literal

from ase import Atoms
from ase.data import atomic_numbers, covalent_radii
from ase.data.colors import jmol_colors
from ase.neighborlist import NeighborList
import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
import shiboken6
from PySide6.QtGui import (
    QColor,
    QLinearGradient,
    QPainter,
    QPen,
    QPolygonF,
    QRadialGradient,
    Qt as GuiQt,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.eliding_label import ElidingLabel
from mufinder.app.wrapping_layout import WrappingRowLayout
from mufinder.app.theme import (
    SPACING,
    STRUCTURE_OVERLAY_COLOURS,
    body_font_family,
    current_palette,
    style_hint_text,
    style_transparent_surface,
)
from mufinder.domain.models import Structure

_LOGGER = logging.getLogger(__name__)

_DEFAULT_VIEW = (20.0, 45.0)
_DEFAULT_VIEW_ROLL = 0.0
_DEFAULT_PYVISTA_LIGHT_DIRECTION = np.array([0.28, 0.36, 1.0], dtype=float) / math.sqrt(
    0.28**2 + 0.36**2 + 1.0**2
)
MUON_VIEWER_RADIUS_ANG = 0.2
#: The opacity of the atoms a focus leaves out (``set_atom_focus``): faint, so the
#: focused atoms stand out while the rest of the cell keeps the eye's bearings.
_GHOST_ATOM_ALPHA = 0.12


@dataclass(slots=True)
class _CameraState:
    elev: float
    azim: float
    roll: float = 0.0


@dataclass(frozen=True, slots=True)
class _ViewerStyle:
    background: str
    surface: str
    surface_alt: str
    border: str
    text_primary: str
    text_muted: str
    accent: str
    accent_hover: str
    accent_pressed: str
    seal_gold: str
    success: str
    info: str
    triad_axis_colors: tuple[str, str, str]
    triad_hub_inner: str
    triad_hub_mid: str
    triad_hub_outer: str
    unit_cell: str
    isosurface: str
    selection_fill: str
    selection_stroke: str
    triad_label_font_family: str


@dataclass(frozen=True, slots=True)
class _ViewerIsosurfaceSpec:
    vertices: np.ndarray
    faces: np.ndarray
    color: str
    alpha: float


@dataclass(frozen=True, slots=True)
class _ViewerSliceSpec:
    x_coordinates: np.ndarray
    y_coordinates: np.ndarray
    z_coordinates: np.ndarray
    values: np.ndarray
    anchor: np.ndarray
    normal: np.ndarray
    color_limits: tuple[float, float]
    cmap: str
    alpha: float


PointOverlayShape = Literal["sphere", "diamond"]
_POINT_OVERLAY_SHAPES: tuple[PointOverlayShape, ...] = ("sphere", "diamond")


@dataclass(frozen=True, slots=True)
class _ViewerPointOverlaySpec:
    positions: np.ndarray
    colors: np.ndarray
    radii: np.ndarray
    alpha: float
    shape: PointOverlayShape = "sphere"
    on_top: bool = False


@dataclass(frozen=True, slots=True)
class _ViewerLineOverlaySpec:
    start: np.ndarray
    end: np.ndarray
    color: tuple[float, float, float]
    width: float
    alpha: float
    arrow: bool
    on_top: bool = False


@dataclass(frozen=True, slots=True)
class _PyVistaBond:
    """A bond between atoms ``atoms`` drawn from ``start`` to ``end``."""

    atoms: tuple[int, int]
    start: np.ndarray
    end: np.ndarray
    start_color: np.ndarray
    end_color: np.ndarray
    radius: float
    start_radius: float
    end_radius: float


class _AxesProxy:
    """Renderer-neutral camera proxy used by tests and viewer state."""

    def __init__(self, state: _CameraState | None = None) -> None:
        initial = _CameraState(*_DEFAULT_VIEW, _DEFAULT_VIEW_ROLL) if state is None else state
        self.elev = float(initial.elev)
        self.azim = float(initial.azim)
        self.roll = float(initial.roll)
        self._dirty = False

    def view_init(self, *, elev: float, azim: float, roll: float | None = None) -> None:
        self.elev = float(elev)
        self.azim = float(azim)
        if roll is not None:
            self.roll = float(roll)
        self._dirty = True

    def set_from_state(self, state: _CameraState) -> None:
        self.elev = float(state.elev)
        self.azim = float(state.azim)
        self.roll = float(state.roll)
        self._dirty = False

    def state(self) -> _CameraState:
        return _CameraState(self.elev, self.azim, self.roll)

    def consume_dirty(self) -> bool:
        dirty = self._dirty
        self._dirty = False
        return dirty


class _WrappingHintLabel(QLabel):
    """Word-wrapped label that reports a stable height-for-width during initial layout."""

    def _target_wrap_width(self) -> int:
        width = self.width()
        if width > 0:
            return width
        parent = self.parentWidget()
        if parent is not None and parent.width() > 0:
            return parent.width()
        return super().sizeHint().width()

    def _sync_minimum_height(self) -> None:
        if not self.wordWrap():
            return
        target_height = self.heightForWidth(self._target_wrap_width())
        if self.minimumHeight() != target_height:
            self.setMinimumHeight(target_height)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API naming.
        return self.wordWrap()

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API naming.
        if not self.wordWrap() or width <= 0:
            return super().sizeHint().height()

        margins = self.contentsMargins()
        content_width = max(1, width - margins.left() - margins.right())
        bounds = self.fontMetrics().boundingRect(
            QRect(0, 0, content_width, 10_000),
            int(Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop),
            self.text(),
        )
        return bounds.height() + margins.top() + margins.bottom() + 4

    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        if not self.wordWrap():
            return hint

        target_width = self._target_wrap_width()
        return QSize(hint.width(), max(hint.height(), self.heightForWidth(target_width)))

    def minimumSizeHint(self) -> QSize:
        hint = super().minimumSizeHint()
        if not self.wordWrap():
            return hint
        width = max(self._target_wrap_width(), hint.width())
        return QSize(0, self.heightForWidth(width))

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().showEvent(event)
        self._sync_minimum_height()
        self.updateGeometry()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().resizeEvent(event)
        self._sync_minimum_height()
        self.updateGeometry()

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().changeEvent(event)
        if event.type() in {
            QEvent.Type.FontChange,
            QEvent.Type.StyleChange,
            QEvent.Type.PaletteChange,
            QEvent.Type.ApplicationPaletteChange,
        }:
            self._sync_minimum_height()
            self.updateGeometry()


def _plain_tooltip_text(text: str) -> str:
    """Return ``text`` safe for ``QToolTip``, escaping only when Qt would parse rich text."""

    return GuiQt.convertFromPlainText(text) if GuiQt.mightBeRichText(text) else text


def _compact_text_button_width(button: QPushButton) -> int:
    """Return a width that fits a one- or two-character push button.

    Qt styles give every text push button a minimum of about 80 px, which made
    the a/b/c view buttons alone take 240 px of the viewer's toolbar.
    """

    return button.fontMetrics().horizontalAdvance(button.text()) + 28


def _set_axis_box_aspect_from_spans(axis, spans: np.ndarray) -> None:
    span_x, span_y, span_z = np.maximum(np.asarray(spans, dtype=float), 1e-6)
    axis.set_box_aspect((span_x, span_y, span_z))


def _unit_cell_geometry(cell: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    corners = np.array(
        [
            [0.0, 0.0, 0.0],
            cell[0],
            cell[1],
            cell[2],
            cell[0] + cell[1],
            cell[0] + cell[2],
            cell[1] + cell[2],
            cell[0] + cell[1] + cell[2],
        ],
        dtype=float,
    )
    edges = [
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 4),
        (1, 5),
        (2, 4),
        (2, 6),
        (3, 5),
        (3, 6),
        (4, 7),
        (5, 7),
        (6, 7),
    ]
    return corners, edges


def _renders_once(method):
    """Run a viewer method as one batch, so its scene and triad draw at most once."""

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with self.batch_update():
            return method(self, *args, **kwargs)

    return wrapper


def _build_pyvista_unit_cell_mesh(pv, cell: np.ndarray):
    """Return the cell outline as one polyline mesh, so it is a single actor."""

    corners, edges = _unit_cell_geometry(cell)
    lines = np.array([[2, start, end] for start, end in edges], dtype=np.int64).reshape(-1)
    return pv.PolyData(corners, lines=lines)


def _get_atom_style(numbers: np.ndarray, symbols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    colors = np.array(jmol_colors[numbers], dtype=float)
    muon_mask = symbols == "X"
    if np.any(muon_mask):
        colors[muon_mask] = np.array([1.0, 0.08, 0.58])
    radii = np.clip(0.9 * covalent_radii[numbers], 0.2, 1.15)
    if np.any(muon_mask):
        radii[muon_mask] = np.maximum(radii[muon_mask], MUON_VIEWER_RADIUS_ANG)
    return colors, radii


def _viewer_species_symbols(species: Iterable[object]) -> list[str]:
    symbols: list[str] = []
    for species_label in species:
        label = str(species_label).strip()
        lowered = label.casefold()
        if lowered == "h:mu" or lowered.endswith(":mu"):
            symbols.append("X")
        elif ":" in label:
            symbols.append(label.split(":", 1)[0] or "X")
        else:
            symbols.append(label or "X")
    return symbols


def viewer_atom_style_for_species(species: Iterable[object]) -> tuple[np.ndarray, np.ndarray]:
    """Return the viewer color/radius arrays for structure species labels."""

    symbols = np.asarray(_viewer_species_symbols(species), dtype=object)
    numbers = np.zeros((len(symbols),), dtype=int)
    for index, symbol in enumerate(symbols):
        lookup_key = str(symbol)
        number = atomic_numbers.get(lookup_key)
        if number is None:
            number = atomic_numbers.get(lookup_key.capitalize())
        numbers[index] = 0 if number is None else int(number)
    return _get_atom_style(numbers, symbols)


def viewer_atomic_spins(structure: Structure | None) -> np.ndarray | None:
    """Return the spins the viewer draws for ``structure``: one per atom, zero if unreadable.

    They are read from ``properties["atomic_spins"]``, as :meth:`AtomicStructureViewer.set_structure`
    loads them, so a page can hand an edit to ``set_spins`` instead of reloading.
    """

    if structure is None:
        return None

    count = len(structure.species)
    raw_spins = structure.properties.get("atomic_spins")
    if not isinstance(raw_spins, Iterable):
        return np.zeros(count, dtype=float)

    parsed: list[float] = []
    for value in raw_spins:
        try:
            parsed.append(float(value))
        except (TypeError, ValueError):
            parsed.append(0.0)
        if len(parsed) == count:
            break

    if len(parsed) < count:
        parsed.extend([0.0] * (count - len(parsed)))
    return np.asarray(parsed, dtype=float)


def _atom_color_overrides(structure: Structure | None, atom_count: int) -> np.ndarray | None:
    if structure is None:
        return None
    raw_colors = structure.properties.get("atom_colors")
    if not isinstance(raw_colors, Iterable) or isinstance(raw_colors, (str, bytes)):
        return None
    entries = list(raw_colors)
    if len(entries) != int(atom_count):
        return None

    colors: list[tuple[float, float, float] | None] = []
    has_override = False
    for entry in entries:
        if entry is None:
            colors.append(None)
            continue
        if isinstance(entry, str) and not entry:
            colors.append(None)
            continue
        if isinstance(entry, str):
            qcolor = QColor(entry)
            if not qcolor.isValid():
                colors.append(None)
                continue
            colors.append(tuple(float(value) for value in qcolor.getRgbF()[:3]))
            has_override = True
            continue
        if isinstance(entry, Iterable):
            values = list(entry)
            if len(values) != 3:
                colors.append(None)
                continue
            try:
                rgb = tuple(float(value) for value in values)
            except (TypeError, ValueError):
                colors.append(None)
                continue
            if any(not np.isfinite(value) for value in rgb):
                colors.append(None)
                continue
            scale = 255.0 if max(rgb) > 1.0 else 1.0
            colors.append(tuple(float(np.clip(value / scale, 0.0, 1.0)) for value in rgb))
            has_override = True
            continue
        colors.append(None)
    if not has_override:
        return None

    overrides = np.full((int(atom_count), 3), np.nan, dtype=float)
    for index, color in enumerate(colors):
        if color is not None:
            overrides[index] = np.asarray(color, dtype=float)
    return overrides


def _compute_limits(
    positions: np.ndarray,
    *,
    atom_radii: np.ndarray | None = None,
    extra_points: np.ndarray | None = None,
    margin: float = 0.12,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    points = np.asarray(positions, dtype=float)
    if atom_radii is not None and len(atom_radii) == len(points):
        radii = np.asarray(atom_radii, dtype=float).reshape(-1, 1)
        mins = np.min(points - radii, axis=0)
        maxs = np.max(points + radii, axis=0)
    else:
        mins = np.min(points, axis=0)
        maxs = np.max(points, axis=0)

    if extra_points is not None and len(extra_points):
        extras = np.asarray(extra_points, dtype=float)
        mins = np.minimum(mins, np.min(extras, axis=0))
        maxs = np.maximum(maxs, np.max(extras, axis=0))

    span = np.maximum(maxs - mins, 1e-6)
    padding = span * float(margin)
    return (
        (float(mins[0] - padding[0]), float(maxs[0] + padding[0])),
        (float(mins[1] - padding[1]), float(maxs[1] + padding[1])),
        (float(mins[2] - padding[2]), float(maxs[2] + padding[2])),
    )


def _set_equal_limits(
    axis,
    positions: np.ndarray,
    *,
    atom_radii: np.ndarray | None = None,
    extra_points: np.ndarray | None = None,
    margin: float = 0.12,
) -> None:
    limits = _compute_limits(
        positions, atom_radii=atom_radii, extra_points=extra_points, margin=margin
    )
    axis.set_xlim(*limits[0])
    axis.set_ylim(*limits[1])
    axis.set_zlim(*limits[2])
    spans = np.array(
        [limits[0][1] - limits[0][0], limits[1][1] - limits[1][0], limits[2][1] - limits[2][0]]
    )
    _set_axis_box_aspect_from_spans(axis, spans)


def _draw_atom_spheres(
    axis,
    positions: np.ndarray,
    radii: np.ndarray,
    colors: np.ndarray,
    *,
    alpha: float = 0.95,
    resolution: int = 12,
) -> list[object]:
    artists: list[object] = []
    u = np.linspace(0.0, 2.0 * np.pi, resolution)
    v = np.linspace(0.0, np.pi, resolution)
    cos_u = np.cos(u)
    sin_u = np.sin(u)
    sin_v = np.sin(v)
    cos_v = np.cos(v)

    for position, radius, color in zip(positions, radii, colors):
        x = position[0] + radius * np.outer(cos_u, sin_v)
        y = position[1] + radius * np.outer(sin_u, sin_v)
        z = position[2] + radius * np.outer(np.ones_like(u), cos_v)
        surface = axis.plot_surface(
            x,
            y,
            z,
            color=color,
            linewidth=0.0,
            antialiased=True,
            shade=True,
            alpha=alpha,
        )
        artists.append(surface)
    return artists


def _normalized_vector(vector: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        return np.asarray(fallback, dtype=float)
    return np.asarray(vector, dtype=float) / norm


def _blend_hex_colors(color_a: str, color_b: str, ratio: float) -> str:
    clamped = float(np.clip(ratio, 0.0, 1.0))
    qcolor_a = QColor(color_a)
    qcolor_b = QColor(color_b)
    red = round((1.0 - clamped) * qcolor_a.red() + clamped * qcolor_b.red())
    green = round((1.0 - clamped) * qcolor_a.green() + clamped * qcolor_b.green())
    blue = round((1.0 - clamped) * qcolor_a.blue() + clamped * qcolor_b.blue())
    return QColor(red, green, blue).name()


def _viewer_style() -> _ViewerStyle:
    palette = current_palette()
    triad_axis_colors = (
        palette.accent,
        palette.success,
        palette.status_submitting,
    )
    return _ViewerStyle(
        background=palette.bg_primary,
        surface=palette.bg_surface,
        surface_alt=palette.bg_surface_alt,
        border=palette.border,
        text_primary=palette.text_primary,
        text_muted=palette.text_muted,
        accent=palette.accent,
        accent_hover=palette.accent_hover,
        accent_pressed=palette.accent_pressed,
        seal_gold=palette.seal_gold,
        success=palette.success,
        info=palette.status_submitting,
        triad_axis_colors=triad_axis_colors,
        triad_hub_inner=_blend_hex_colors(palette.bg_surface, "white", 0.24),
        triad_hub_mid=_blend_hex_colors(palette.bg_surface_alt, palette.bg_surface, 0.5),
        triad_hub_outer=_blend_hex_colors(palette.border, palette.text_muted, 0.35),
        unit_cell=_blend_hex_colors(palette.text_muted, palette.border, 0.45),
        isosurface=palette.status_submitting,
        selection_fill=_blend_hex_colors(palette.accent, palette.bg_surface, 0.58),
        selection_stroke=palette.accent_pressed,
        triad_label_font_family=body_font_family(),
    )


def _configure_transparent_pyvista_background(plotter) -> None:
    """Match the VTK scene background to the app theme for reliable blending."""

    try:
        plotter.set_background(_viewer_background_color())
    except Exception:  # noqa: BLE001
        pass


def _viewer_background_color() -> str:
    """Return the app-level viewer background color for backends that cannot alpha composite."""

    return _viewer_style().background


def _viewer_style_signature() -> tuple[str, ...]:
    """Return the style values that are baked into rendered viewer scenes."""

    style = _viewer_style()
    return (
        style.background,
        style.surface,
        style.surface_alt,
        style.border,
        style.text_primary,
        style.text_muted,
        style.accent,
        style.accent_hover,
        style.accent_pressed,
        style.seal_gold,
        style.success,
        style.info,
        *style.triad_axis_colors,
        style.triad_hub_inner,
        style.triad_hub_mid,
        style.triad_hub_outer,
        style.unit_cell,
        style.isosurface,
        style.selection_fill,
        style.selection_stroke,
        style.triad_label_font_family,
    )


def _shutdown_pyvista_widget(widget: object | None) -> None:
    """Close a PyVista Qt interactor safely, stopping its internal timers first."""

    if widget is None:
        return
    shutdown = getattr(widget, "shutdown", None)
    if callable(shutdown):
        try:
            shutdown()
            return
        except Exception:  # noqa: BLE001
            pass

    plotter = getattr(widget, "plotter", None)
    if plotter is None:
        plotter = getattr(widget, "_plotter", None)
    if plotter is not None:
        render_timer = getattr(plotter, "render_timer", None)
        if render_timer is not None:
            try:
                render_timer.stop()
            except Exception:  # noqa: BLE001
                pass
        close = getattr(plotter, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001
                pass


def _plot_cylinder_segment(
    axis,
    start: np.ndarray,
    end: np.ndarray,
    *,
    radius: float,
    color: np.ndarray,
    alpha: float,
    resolution: int,
) -> bool:
    direction = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
    length = float(np.linalg.norm(direction))
    if length <= 1e-10:
        return False

    axis_dir = direction / length
    reference = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(axis_dir, reference))) > 0.92:
        reference = np.array([0.0, 1.0, 0.0], dtype=float)

    basis_u = _normalized_vector(
        np.cross(axis_dir, reference), np.array([1.0, 0.0, 0.0], dtype=float)
    )
    basis_v = _normalized_vector(
        np.cross(axis_dir, basis_u), np.array([0.0, 1.0, 0.0], dtype=float)
    )

    theta = np.linspace(0.0, 2.0 * np.pi, resolution)
    axial = np.array([0.0, length], dtype=float)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    x = (
        start[0]
        + np.outer(cos_t, np.full_like(axial, radius * basis_u[0]))
        + np.outer(sin_t, np.full_like(axial, radius * basis_v[0]))
        + np.outer(np.ones_like(theta), axial * axis_dir[0])
    )
    y = (
        start[1]
        + np.outer(cos_t, np.full_like(axial, radius * basis_u[1]))
        + np.outer(sin_t, np.full_like(axial, radius * basis_v[1]))
        + np.outer(np.ones_like(theta), axial * axis_dir[1])
    )
    z = (
        start[2]
        + np.outer(cos_t, np.full_like(axial, radius * basis_u[2]))
        + np.outer(sin_t, np.full_like(axial, radius * basis_v[2]))
        + np.outer(np.ones_like(theta), axial * axis_dir[2])
    )

    axis.plot_surface(
        x,
        y,
        z,
        color=color,
        linewidth=0.0,
        antialiased=True,
        shade=True,
        alpha=alpha,
    )
    return True


def _draw_split_bond_cylinder(
    axis,
    start: np.ndarray,
    end: np.ndarray,
    start_color: np.ndarray,
    end_color: np.ndarray,
    *,
    radius: float,
    alpha: float,
    resolution: int = 14,
) -> int:
    midpoint = 0.5 * (np.asarray(start, dtype=float) + np.asarray(end, dtype=float))
    segments = 0
    if _plot_cylinder_segment(
        axis,
        np.asarray(start, dtype=float),
        midpoint,
        radius=radius,
        color=np.asarray(start_color, dtype=float),
        alpha=alpha,
        resolution=resolution,
    ):
        segments += 1
    if _plot_cylinder_segment(
        axis,
        midpoint,
        np.asarray(end, dtype=float),
        radius=radius,
        color=np.asarray(end_color, dtype=float),
        alpha=alpha,
        resolution=resolution,
    ):
        segments += 1
    return segments


_SPIN_ARROW_RESOLUTION = 18
_SPIN_SHAFT_OPACITY = 0.88
_SPIN_HEAD_OPACITY = 0.9
_LINE_OVERLAY_ARROW_RESOLUTION = 20


def _draw_spin_arrows(
    axis,
    positions: np.ndarray,
    radii: np.ndarray,
    spins: np.ndarray,
    *,
    length_scale: float = 0.85,
    head_fraction: float = 0.38,
) -> np.ndarray:
    """Draw high-visibility 3D spin arrows."""

    if len(positions) == 0:
        return np.empty((0, 3), dtype=float)

    theta = np.linspace(0.0, 2.0 * np.pi, 18)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    extent_points: list[np.ndarray] = []
    for position, radius, spin in zip(positions, radii, spins):
        spin_array = np.asarray(spin, dtype=float)
        is_vector = spin_array.shape == (3,)
        spin_vector = (
            spin_array if is_vector else np.array([0.0, 0.0, float(spin_array)], dtype=float)
        )
        magnitude = float(np.linalg.norm(spin_vector))
        if magnitude <= 1e-10:
            continue

        direction_vector = spin_vector / magnitude
        direction = 1.0 if direction_vector[2] >= 0.0 else -1.0
        sphere_radius = float(radius)
        arrow_length = max(0.3, magnitude * length_scale) + 0.4 * sphere_radius
        half_length = 0.5 * arrow_length
        head_length = min(max(0.12, arrow_length * head_fraction), half_length * 0.9)
        shaft_tip_offset = max(half_length - head_length, 0.05)
        shaft_radius = max(0.055, 0.12 * sphere_radius)
        head_radius = max(0.12, 0.2 * sphere_radius)

        center_z = position[2]
        tail_z = center_z - direction * half_length
        shaft_end_z = center_z + direction * shaft_tip_offset
        tip_z = center_z + direction * half_length

        color = (
            STRUCTURE_OVERLAY_COLOURS.spin_up
            if direction > 0
            else STRUCTURE_OVERLAY_COLOURS.spin_down
        )

        if is_vector:
            tail = np.asarray(position, dtype=float) - direction_vector * half_length
            tip = np.asarray(position, dtype=float) + direction_vector * half_length
            axis.quiver(
                tail[0],
                tail[1],
                tail[2],
                direction_vector[0] * arrow_length,
                direction_vector[1] * arrow_length,
                direction_vector[2] * arrow_length,
                color=color,
                linewidth=max(1.0, shaft_radius * 12.0),
                arrow_length_ratio=head_fraction,
                normalize=False,
            )
            extent_points.append(tip)
            extent_points.append(tail)
            continue

        z_line = np.linspace(tail_z, shaft_end_z, 2)
        shaft_x = position[0] + shaft_radius * np.outer(cos_t, np.ones_like(z_line))
        shaft_y = position[1] + shaft_radius * np.outer(sin_t, np.ones_like(z_line))
        shaft_z = np.outer(np.ones_like(theta), z_line)
        axis.plot_surface(
            shaft_x,
            shaft_y,
            shaft_z,
            color=color,
            linewidth=0.0,
            antialiased=True,
            shade=True,
            alpha=0.88,
            zorder=18,
        )

        cone_z = np.linspace(shaft_end_z, tip_z, 12)
        if abs(tip_z - shaft_end_z) > 1e-12:
            taper = np.abs((tip_z - cone_z) / (tip_z - shaft_end_z))
        else:
            taper = np.zeros_like(cone_z)
        cone_r = head_radius * taper
        cone_x = position[0] + np.outer(cos_t, cone_r)
        cone_y = position[1] + np.outer(sin_t, cone_r)
        cone_z_grid = np.outer(np.ones_like(theta), cone_z)
        axis.plot_surface(
            cone_x,
            cone_y,
            cone_z_grid,
            color=color,
            linewidth=0.0,
            antialiased=True,
            shade=True,
            alpha=0.9,
            zorder=19,
        )
        extent_points.append(np.array([position[0], position[1], tip_z], dtype=float))
        extent_points.append(np.array([position[0], position[1], tail_z], dtype=float))

    if not extent_points:
        return np.empty((0, 3), dtype=float)
    return np.vstack(extent_points)


def _rotation_matrix_z(angle_deg: float) -> np.ndarray:
    angle = math.radians(float(angle_deg))
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    return np.array([[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _rotation_matrix_x(angle_deg: float) -> np.ndarray:
    angle = math.radians(float(angle_deg))
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, cos_a, -sin_a], [0.0, sin_a, cos_a]], dtype=float)


def _camera_rotation_matrix(state: _CameraState) -> np.ndarray:
    return (
        _rotation_matrix_z(state.roll)
        @ _rotation_matrix_x(state.elev)
        @ _rotation_matrix_z(state.azim)
    )


def _camera_state_from_vectors(
    position: np.ndarray | tuple[float, float, float],
    focal_point: np.ndarray | tuple[float, float, float],
    view_up: np.ndarray | tuple[float, float, float],
) -> _CameraState:
    camera = np.asarray(position, dtype=float)
    focal = np.asarray(focal_point, dtype=float)
    up_vector = _normalized_vector(
        np.asarray(view_up, dtype=float), np.array([0.0, 0.0, 1.0], dtype=float)
    )
    direction = _normalized_vector(camera - focal, np.array([1.0, 0.0, 0.0], dtype=float))
    elev = math.degrees(math.asin(float(np.clip(direction[2], -1.0, 1.0))))
    azim = math.degrees(math.atan2(float(direction[1]), float(direction[0])))

    reference_up = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(direction, reference_up))) > 0.96:
        reference_up = np.array([0.0, 1.0, 0.0], dtype=float)
    right = _normalized_vector(
        np.cross(direction, reference_up), np.array([1.0, 0.0, 0.0], dtype=float)
    )
    default_up = _normalized_vector(
        np.cross(right, direction), np.array([0.0, 0.0, 1.0], dtype=float)
    )
    sin_roll = float(np.dot(np.cross(default_up, up_vector), direction))
    cos_roll = float(np.clip(np.dot(default_up, up_vector), -1.0, 1.0))
    roll = math.degrees(math.atan2(sin_roll, cos_roll))
    return _CameraState(elev=float(elev), azim=float(azim), roll=float(roll))


#: The camera stands this many times the framed box's largest span from its centre.
_FIT_DISTANCE_PER_SPAN = 2.6
#: The camera's view angle in degrees (VTK's default). Enabling the parallel projection
#: sets its scale (half the visible height) to the camera's distance × sin(angle / 2).
_VIEW_ANGLE_DEG = 30.0
#: The parallel scale per unit of the framed box's largest span, as rendered.
_PARALLEL_SCALE_PER_SPAN = _FIT_DISTANCE_PER_SPAN * math.sin(math.radians(_VIEW_ANGLE_DEG / 2.0))


def _camera_vectors_from_state(state: _CameraState) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    elev = math.radians(float(state.elev))
    azim = math.radians(float(state.azim))
    direction = np.array(
        [
            math.cos(elev) * math.cos(azim),
            math.cos(elev) * math.sin(azim),
            math.sin(elev),
        ],
        dtype=float,
    )
    position = 4.0 * direction
    focal_point = np.zeros(3, dtype=float)
    reference_up = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(direction, reference_up))) > 0.96:
        reference_up = np.array([0.0, 1.0, 0.0], dtype=float)
    right = _normalized_vector(
        np.cross(focal_point - position, reference_up), np.array([1.0, 0.0, 0.0], dtype=float)
    )
    up = _normalized_vector(
        np.cross(right, focal_point - position), np.array([0.0, 0.0, 1.0], dtype=float)
    )
    if abs(float(state.roll)) > 1e-12:
        angle = math.radians(float(state.roll))
        view_direction = _normalized_vector(
            focal_point - position, np.array([0.0, 0.0, -1.0], dtype=float)
        )
        up = (
            up * math.cos(angle)
            + np.cross(view_direction, up) * math.sin(angle)
            + view_direction * np.dot(view_direction, up) * (1.0 - math.cos(angle))
        )
    return position, focal_point, up


def _camera_screen_basis(
    camera_position: np.ndarray | tuple[float, float, float],
    focal_point: np.ndarray | tuple[float, float, float],
    view_up: np.ndarray | tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    position = np.asarray(camera_position, dtype=float)
    focal = np.asarray(focal_point, dtype=float)
    up_hint = _normalized_vector(
        np.asarray(view_up, dtype=float), np.array([0.0, 0.0, 1.0], dtype=float)
    )
    view = _normalized_vector(focal - position, np.array([0.0, 0.0, -1.0], dtype=float))
    right = _normalized_vector(np.cross(view, up_hint), np.array([1.0, 0.0, 0.0], dtype=float))
    up = _normalized_vector(np.cross(right, view), np.array([0.0, 0.0, 1.0], dtype=float))
    return view, right, up


class _CrystallographicTriadCanvas(QWidget):
    """Small renderer-neutral crystallographic axis triad."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._cell = np.eye(3, dtype=float)
        self._camera_position = np.array([0.0, 0.0, 4.0], dtype=float)
        self._camera_focal_point = np.zeros(3, dtype=float)
        self._camera_up = np.array([0.0, 0.0, 1.0], dtype=float)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        style_transparent_surface(self)
        self.setFixedWidth(132)
        self.setFixedHeight(130)

    def set_scene(
        self,
        *,
        cell: np.ndarray | None,
        camera_position: np.ndarray | tuple[float, float, float],
        focal_point: np.ndarray | tuple[float, float, float],
        view_up: np.ndarray | tuple[float, float, float],
    ) -> None:
        if cell is not None and np.asarray(cell).shape == (3, 3):
            self._cell = np.asarray(cell, dtype=float)
        self._camera_position = np.asarray(camera_position, dtype=float)
        self._camera_focal_point = np.asarray(focal_point, dtype=float)
        self._camera_up = _normalized_vector(
            np.asarray(view_up, dtype=float), np.array([0.0, 0.0, 1.0], dtype=float)
        )
        self.update()

    def draw_idle(self) -> None:
        self.update()

    def refresh_theme(self, *, draw: bool = True) -> None:
        if draw:
            self.update()

    def _project_axis(self, direction: np.ndarray) -> tuple[float, float, float]:
        view = _normalized_vector(
            self._camera_focal_point - self._camera_position,
            np.array([0.0, 0.0, -1.0], dtype=float),
        )
        right = _normalized_vector(
            np.cross(view, self._camera_up), np.array([1.0, 0.0, 0.0], dtype=float)
        )
        up = _normalized_vector(np.cross(right, view), np.array([0.0, 0.0, 1.0], dtype=float))
        return (
            float(np.dot(direction, right)),
            float(np.dot(direction, up)),
            float(np.dot(direction, -view)),
        )

    @staticmethod
    def _darken(color: QColor, factor: float) -> QColor:
        return color.darker(int(max(100.0, factor * 100.0)))

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API.
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), Qt.GlobalColor.transparent)
        style = _viewer_style()

        extent = np.linalg.norm(self._cell, axis=1)
        if float(np.max(extent)) <= 1e-12:
            painter.end()
            return

        rect = self.rect().adjusted(10, 8, -10, -10)
        origin = QPointF(rect.left() + 46.0, rect.bottom() - 28.0)
        scale = min(float(rect.width()), float(rect.height())) * 0.36
        directions = (
            _normalized_vector(self._cell[0], np.array([1.0, 0.0, 0.0], dtype=float)),
            _normalized_vector(self._cell[1], np.array([0.0, 1.0, 0.0], dtype=float)),
            _normalized_vector(self._cell[2], np.array([0.0, 0.0, 1.0], dtype=float)),
        )
        payloads: list[tuple[float, tuple[float, float, float], str, QColor]] = []
        for direction, label, color in zip(directions, ("a", "b", "c"), style.triad_axis_colors):
            projected = self._project_axis(direction)
            payloads.append((projected[2], projected, label, QColor(color)))

        shaft_radius = 4.8
        cone_length = 15.0
        cone_half_width = 7.8

        for _depth, projected, label, color in sorted(
            payloads, key=lambda item: item[0], reverse=True
        ):
            vector_2d = QPointF(float(projected[0] * scale), float(-projected[1] * scale))
            length = math.hypot(vector_2d.x(), vector_2d.y())
            if length <= 1e-6:
                continue
            direction_2d = QPointF(vector_2d.x() / length, vector_2d.y() / length)
            perpendicular = QPointF(-direction_2d.y(), direction_2d.x())
            shaft_end = QPointF(
                origin.x() + direction_2d.x() * max(length - cone_length, length * 0.68),
                origin.y() + direction_2d.y() * max(length - cone_length, length * 0.68),
            )
            tip = QPointF(origin.x() + vector_2d.x(), origin.y() + vector_2d.y())

            shaft_gradient = QLinearGradient(origin, shaft_end)
            shaft_gradient.setColorAt(0.0, self._darken(color, 170.0))
            shaft_gradient.setColorAt(0.5, color)
            shaft_gradient.setColorAt(1.0, color.lighter(125))
            pen = QPen()
            pen.setBrush(shaft_gradient)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setWidthF(shaft_radius)
            painter.setPen(pen)
            painter.drawLine(origin, shaft_end)

            base = shaft_end
            left = QPointF(
                base.x() + perpendicular.x() * cone_half_width,
                base.y() + perpendicular.y() * cone_half_width,
            )
            right = QPointF(
                base.x() - perpendicular.x() * cone_half_width,
                base.y() - perpendicular.y() * cone_half_width,
            )
            cone = QPolygonF([tip, left, right])
            cone_gradient = QLinearGradient(base, tip)
            cone_gradient.setColorAt(0.0, color)
            cone_gradient.setColorAt(1.0, color.lighter(145))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(cone_gradient)
            painter.drawPolygon(cone)

            label_pos = QPointF(
                tip.x() + direction_2d.x() * 12.0 + perpendicular.x() * 3.0,
                tip.y() + direction_2d.y() * 12.0 + perpendicular.y() * 3.0,
            )
            label_rect = QRectF(label_pos.x() - 12.0, label_pos.y() - 12.0, 24.0, 24.0)
            painter.setPen(QColor(style.text_primary))
            font = painter.font()
            font.setFamily(style.triad_label_font_family)
            font.setBold(True)
            font.setPixelSize(12)
            painter.setFont(font)
            painter.drawText(label_rect, int(Qt.AlignmentFlag.AlignCenter), label)

        sphere_radius = 7.0
        sphere_gradient = QRadialGradient(origin.x() - 3.0, origin.y() - 3.0, sphere_radius)
        sphere_gradient.setColorAt(0.0, QColor(style.triad_hub_inner))
        sphere_gradient.setColorAt(0.45, QColor(style.triad_hub_mid))
        sphere_gradient.setColorAt(1.0, QColor(style.triad_hub_outer))
        painter.setPen(QPen(QColor(style.border), 0.8))
        painter.setBrush(sphere_gradient)
        painter.drawEllipse(origin, sphere_radius, sphere_radius)

        painter.end()


def _pyvista_modules():
    try:
        import pyvista as pv
        from pyvistaqt import QtInteractor
    except ImportError:
        return None, None
    return pv, QtInteractor


# Segments round each atom sphere, by the number of atoms drawn: (most atoms, segments).
# A small cell's atoms are large on screen and keep a fine sphere. In a large cell each atom
# covers few pixels, and the sphere meshes are most of the rebuild time and memory. The counts
# were chosen from rendered CoF2 supercells at the default viewer size, looking at the sphere
# silhouettes there and with the view zoomed in four times.
_SPHERE_RESOLUTION_BANDS: tuple[tuple[int, int], ...] = (
    (24, 60),
    (96, 40),
    (384, 28),
    (1536, 20),
)
_LARGEST_CELL_SPHERE_RESOLUTION = 16
# The orientation triad's hub, a sphere a few pixels across in its own small view.
_TRIAD_HUB_SPHERE_RESOLUTION = 32


def _bond_alpha(atom_alpha: float) -> float:
    """The bonds' opacity for atoms drawn at ``atom_alpha``: a little more translucent."""

    return float(np.clip(0.84 * atom_alpha, 0.2, 0.8))


def _sphere_resolution(atom_count: int) -> int:
    """Segments round each sphere, in both directions, when ``atom_count`` atoms are drawn."""

    for most_atoms, resolution in _SPHERE_RESOLUTION_BANDS:
        if atom_count <= most_atoms:
            return resolution
    return _LARGEST_CELL_SPHERE_RESOLUTION


def _build_pyvista_sphere_mesh(
    pv,
    *,
    radius: float,
    center: np.ndarray | tuple[float, float, float],
    resolution: int,
):
    """A sphere of ``resolution`` segments both round its axis and from pole to pole."""

    return pv.Sphere(
        radius=float(radius),
        center=tuple(float(value) for value in np.asarray(center, dtype=float)),
        theta_resolution=int(resolution),
        phi_resolution=int(resolution),
    )


def _build_pyvista_sphere_glyphs(
    pv,
    *,
    positions: np.ndarray,
    radii: np.ndarray,
    resolution: int,
    point_data: Mapping[str, np.ndarray] | None = None,
):
    """One mesh of a sphere per position, each sphere's points one block in position order."""

    points = pv.PolyData(np.asarray(positions, dtype=float))
    points["glyph_radius"] = np.asarray(radii, dtype=float)
    for name, values in (point_data or {}).items():
        points[name] = values
    unit_sphere = _build_pyvista_sphere_mesh(
        pv,
        radius=1.0,
        center=(0.0, 0.0, 0.0),
        resolution=resolution,
    )
    return points.glyph(scale="glyph_radius", orient=False, geom=unit_sphere, factor=1.0)


def _build_pyvista_atom_glyph_mesh(
    pv,
    *,
    positions: np.ndarray,
    radii: np.ndarray,
    colors: np.ndarray,
    resolution: int,
):
    rgb = np.asarray(np.clip(np.asarray(colors, dtype=float), 0.0, 1.0) * 255.0, dtype=np.uint8)
    return _build_pyvista_sphere_glyphs(
        pv,
        positions=positions,
        radii=radii,
        resolution=resolution,
        point_data={"atom_rgb": rgb},
    )


_DIAMOND_UNIT_VERTICES = np.array(
    [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=float,
)
_DIAMOND_UNIT_TRIANGLES = np.array(
    [
        [0, 2, 4],
        [2, 1, 4],
        [1, 3, 4],
        [3, 0, 4],
        [2, 0, 5],
        [1, 2, 5],
        [3, 1, 5],
        [0, 3, 5],
    ],
    dtype=np.int64,
)


def _build_pyvista_diamond_glyph_mesh(
    pv,
    *,
    positions: np.ndarray,
    radii: np.ndarray,
    colors: np.ndarray,
):
    """One mesh of a regular octahedron per position, each diamond's 6 vertices in position order."""

    coords = np.asarray(positions, dtype=float).reshape(-1, 3)
    scales = np.asarray(radii, dtype=float).reshape(-1)
    count = len(coords)
    block_size = len(_DIAMOND_UNIT_VERTICES)
    placed = coords[:, None, :] + scales[:, None, None] * _DIAMOND_UNIT_VERTICES[None, :, :]
    offsets = (np.arange(count, dtype=np.int64) * block_size)[:, None, None]
    triangles = _DIAMOND_UNIT_TRIANGLES[None, :, :] + offsets
    padded = np.empty((count, len(_DIAMOND_UNIT_TRIANGLES), 4), dtype=np.int64)
    padded[:, :, 0] = 3
    padded[:, :, 1:] = triangles
    rgb = np.asarray(np.clip(np.asarray(colors, dtype=float), 0.0, 1.0) * 255.0, dtype=np.uint8)
    mesh = pv.PolyData(placed.reshape(-1, 3), faces=padded.reshape(-1))
    mesh.point_data["atom_rgb"] = np.repeat(rgb, block_size, axis=0)
    return mesh


@dataclass(frozen=True, slots=True)
class _SpinArrowLayout:
    """Where each spin arrow sits: one entry per atom whose moment is not zero.

    ``rows`` are the arrows' atoms as rows of the positions given. An arrow is
    centred on its atom and points along the moment (a scalar spin points along
    ``+z``); its shaft runs from ``tails`` to ``shaft_ends`` and its head from
    ``shaft_ends`` to ``tips``. ``points_up`` is whether the moment's ``z``
    component is not negative, which sets the arrow's colour.
    """

    rows: np.ndarray
    directions: np.ndarray
    tails: np.ndarray
    shaft_ends: np.ndarray
    tips: np.ndarray
    shaft_radii: np.ndarray
    head_radii: np.ndarray
    points_up: np.ndarray


def _spin_arrow_layout(
    positions: np.ndarray, radii: np.ndarray, spins: np.ndarray
) -> _SpinArrowLayout:
    """Lay out the spin arrows of atoms at ``positions`` with ``radii`` and ``spins``.

    ``spins`` holds one scalar spin or one moment vector per atom. The arrow's
    length grows with the moment and the atom's radius; its head takes 38 % of
    it, at least 0.12 Å and at most 45 %.
    """

    positions = np.asarray(positions, dtype=float).reshape(-1, 3)
    radii = np.asarray(radii, dtype=float).reshape(-1)
    spin_values = np.asarray(spins, dtype=float)
    if spin_values.ndim == 2 and spin_values.shape[1] == 3:
        vectors = spin_values.reshape(-1, 3)
    else:
        vectors = np.zeros((spin_values.size, 3), dtype=float)
        vectors[:, 2] = spin_values.reshape(-1)
    magnitudes = np.linalg.norm(vectors, axis=1)
    rows = np.flatnonzero(magnitudes > 1e-10)
    magnitudes = magnitudes[rows]
    directions = vectors[rows] / magnitudes[:, None]
    atom_radii = radii[rows]
    centres = positions[rows]
    arrow_lengths = np.maximum(0.3, magnitudes * 0.85) + 0.4 * atom_radii
    half_lengths = 0.5 * arrow_lengths
    head_lengths = np.minimum(np.maximum(0.12, arrow_lengths * 0.38), half_lengths * 0.9)
    shaft_tip_offsets = np.maximum(half_lengths - head_lengths, 0.05)
    return _SpinArrowLayout(
        rows=rows,
        directions=directions,
        tails=centres - directions * half_lengths[:, None],
        shaft_ends=centres + directions * shaft_tip_offsets[:, None],
        tips=centres + directions * half_lengths[:, None],
        shaft_radii=np.maximum(0.055, 0.12 * atom_radii),
        head_radii=np.maximum(0.12, 0.2 * atom_radii),
        points_up=directions[:, 2] >= 0.0,
    )


def _pyvista_cylinder_frames(directions: np.ndarray) -> np.ndarray:
    """The rotation PyVista's ``Cylinder`` gives a cylinder along each of ``directions``.

    Column 0 of each matrix is the direction; columns 1 and 2 are the frame
    PyVista builds from the ``y`` axis, so the facets sit where ``Cylinder`` puts them.
    """

    count = len(directions)
    helpers = np.tile(np.array([0.0, 1.0, 0.0]), (count, 1))
    along_y = np.all(np.isclose(directions, [0.0, 1.0, 0.0], rtol=1e-5, atol=1e-8), axis=1)
    along_minus_y = np.all(np.isclose(directions, [0.0, -1.0, 0.0], rtol=1e-5, atol=1e-8), axis=1)
    helpers[along_y] = [-1.0, 0.0, 0.0]
    helpers[along_minus_y] = [1.0, 0.0, 0.0]
    normals_z = np.cross(directions, helpers)
    normals_z /= np.linalg.norm(normals_z, axis=1)[:, None]
    normals_y = np.cross(normals_z, directions)
    return np.stack([directions, normals_y, normals_z], axis=2)


def _vtk_cone_frames(directions: np.ndarray) -> np.ndarray:
    """The rotation VTK's cone source gives a cone along each of ``directions``.

    VTK turns its ``+x`` cone half a turn about the bisector of ``+x`` and the
    direction; a direction with negative ``x`` is first turned half a turn about ``y``.
    """

    count = len(directions)
    flip = directions[:, 0] < 0.0
    axes = 0.5 * directions.copy()
    axes[:, 0] += np.where(flip, -0.5, 0.5)
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    frames = 2.0 * axes[:, :, None] * axes[:, None, :] - np.eye(3)[None, :, :]
    half_turn_y = np.diag([-1.0, 1.0, -1.0])
    frames[flip] = frames[flip] @ half_turn_y
    return frames.reshape(count, 3, 3)


def _padded_cells_index_mask(cells: np.ndarray) -> np.ndarray:
    """Which entries of a padded VTK cell array (``n, i0, ..., n, ...``) are point indices."""

    mask = np.ones(len(cells), dtype=bool)
    cursor = 0
    while cursor < len(cells):
        mask[cursor] = False
        cursor += int(cells[cursor]) + 1
    return mask


@cache
def _spin_arrow_template(pv) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One unit arrow along ``+x``: its shaft points, head points, padded cells and which
    cell entries are point indices (the head's indices follow the shaft's points)."""

    shaft = pv.Cylinder(radius=1.0, height=1.0, resolution=_SPIN_ARROW_RESOLUTION)
    head = pv.Cone(radius=1.0, height=1.0, resolution=_SPIN_ARROW_RESOLUTION)
    shaft_points = np.asarray(shaft.points, dtype=float)
    head_points = np.asarray(head.points, dtype=float)
    shaft_cells = np.asarray(shaft.faces, dtype=np.int64)
    head_cells = np.asarray(head.faces, dtype=np.int64)
    head_cells = np.where(
        _padded_cells_index_mask(head_cells), head_cells + len(shaft_points), head_cells
    )
    arrow_cells = np.concatenate([shaft_cells, head_cells])
    return shaft_points, head_points, arrow_cells, _padded_cells_index_mask(arrow_cells)


def _build_pyvista_spin_arrow_mesh(pv, layout: _SpinArrowLayout):
    """One mesh of every spin arrow in ``layout``: a cylinder shaft and a cone head each.

    Each arrow is one equal block of points, in ``layout`` order, so the mesh
    moves with its atoms like the atom glyphs. The arrows are the shapes
    PyVista's ``Cylinder`` and ``Cone`` draw between the same points, with
    ``spin_rgba`` colouring them by direction and giving shaft and head their
    opacities. ``None`` when there is no arrow.
    """

    count = len(layout.rows)
    if count == 0:
        return None
    shaft_points, head_points, arrow_cells, index_mask = _spin_arrow_template(pv)

    def place(unit_points, frames, lengths, radii, centres) -> np.ndarray:
        scaled = unit_points[None, :, :] * np.stack([lengths, radii, radii], axis=1)[:, None, :]
        return np.einsum("nij,npj->npi", frames, scaled) + centres[:, None, :]

    shaft_vectors = layout.shaft_ends - layout.tails
    head_vectors = layout.tips - layout.shaft_ends
    placed_shafts = place(
        shaft_points,
        _pyvista_cylinder_frames(layout.directions),
        np.linalg.norm(shaft_vectors, axis=1),
        layout.shaft_radii,
        0.5 * (layout.tails + layout.shaft_ends),
    )
    placed_heads = place(
        head_points,
        _vtk_cone_frames(layout.directions),
        np.linalg.norm(head_vectors, axis=1),
        layout.head_radii,
        0.5 * (layout.shaft_ends + layout.tips),
    )
    points = np.concatenate([placed_shafts, placed_heads], axis=1).reshape(-1, 3)

    block_size = len(shaft_points) + len(head_points)
    offsets = np.arange(count, dtype=np.int64)[:, None] * block_size
    cells = arrow_cells[None, :] + offsets * index_mask[None, :]

    up = QColor(STRUCTURE_OVERLAY_COLOURS.spin_up).getRgb()[:3]
    down = QColor(STRUCTURE_OVERLAY_COLOURS.spin_down).getRgb()[:3]
    rgb = np.where(layout.points_up[:, None], up, down).astype(np.uint8)
    alpha = np.concatenate(
        [
            np.full(len(shaft_points), round(255 * _SPIN_SHAFT_OPACITY)),
            np.full(len(head_points), round(255 * _SPIN_HEAD_OPACITY)),
        ]
    ).astype(np.uint8)
    rgba = np.empty((count, block_size, 4), dtype=np.uint8)
    rgba[:, :, :3] = rgb[:, None, :]
    rgba[:, :, 3] = alpha[None, :]

    mesh = pv.PolyData(points, faces=cells.reshape(-1))
    mesh.point_data["spin_rgba"] = rgba.reshape(-1, 4)
    return mesh


@cache
def _line_overlay_cone_template(pv) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One unit cone along ``+x`` for line-overlay arrowheads: points, padded faces, index mask."""

    head = pv.Cone(
        radius=1.0,
        height=1.0,
        resolution=_LINE_OVERLAY_ARROW_RESOLUTION,
        capping=True,
    )
    points = np.asarray(head.points, dtype=float)
    faces = np.asarray(head.faces, dtype=np.int64)
    return points, faces, _padded_cells_index_mask(faces)


def _build_pyvista_line_segments_mesh(pv, starts: np.ndarray, ends: np.ndarray):
    """One polyline mesh holding every ``(start, end)`` line segment."""

    count = len(starts)
    if count == 0:
        return None
    points = np.empty((2 * count, 3), dtype=float)
    points[0::2] = starts
    points[1::2] = ends
    lines = np.empty((count, 3), dtype=np.int64)
    lines[:, 0] = 2
    lines[:, 1] = np.arange(0, 2 * count, 2, dtype=np.int64)
    lines[:, 2] = np.arange(1, 2 * count, 2, dtype=np.int64)
    return pv.PolyData(points, lines=lines.reshape(-1))


def _build_pyvista_arrow_cones_mesh(
    pv,
    *,
    centers: np.ndarray,
    directions: np.ndarray,
    heights: np.ndarray,
    radius: float,
):
    """One surface mesh holding every cone arrowhead in a line-overlay style group."""

    count = len(centers)
    if count == 0:
        return None
    cone_points, cone_faces, index_mask = _line_overlay_cone_template(pv)
    frames = _vtk_cone_frames(directions)
    radii = np.full(count, float(radius), dtype=float)
    scaled = cone_points[None, :, :] * np.stack([heights, radii, radii], axis=1)[:, None, :]
    placed = np.einsum("nij,npj->npi", frames, scaled) + centers[:, None, :]
    block_size = len(cone_points)
    offsets = np.arange(count, dtype=np.int64)[:, None] * block_size
    faces = cone_faces[None, :] + offsets * index_mask[None, :]
    return pv.PolyData(placed.reshape(-1, 3), faces=faces.reshape(-1))


def _pyvista_actor_dataset(actor: object | None):
    """The mesh a PyVista actor draws, or ``None`` when it draws none."""

    mapper = getattr(actor, "mapper", None) if actor is not None else None
    return getattr(mapper, "dataset", None)


def _translated_glyph_points(mesh, offsets: np.ndarray) -> np.ndarray | None:
    """The points of glyph ``mesh`` with the glyph of input point ``i`` moved by ``offsets[i]``.

    A glyph mesh holds one equal block of points per input point, in input order.
    ``None`` when ``mesh`` does not split into ``len(offsets)`` blocks.
    """

    count = len(offsets)
    if mesh is None or count == 0:
        return None
    points = np.asarray(mesh.points, dtype=float)
    if points.ndim != 2 or len(points) == 0 or len(points) % count:
        return None
    blocks = points.reshape(count, -1, 3) + np.asarray(offsets, dtype=float)[:, None, :]
    return blocks.reshape(-1, 3)


# Half the length of the step at a bond's midpoint where its colour changes, in Å.
_BOND_COLOUR_STEP = 1e-3


def _build_pyvista_bond_tube_mesh(
    pv,
    *,
    bonds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]],
):
    """One open tube per ``(start, midpoint, end, start colour, end colour, radius)`` bond.

    Each bond is one tube, so its two halves share their rings and meet without a
    seam; the half from ``start`` to ``midpoint`` is in the start colour and the
    rest in the end colour, the colour changing over a step of
    ``2 * _BOND_COLOUR_STEP`` at the midpoint. Each tube keeps its own radius. The
    colour is the point array ``"rgb"``. ``None`` when there is nothing to draw.
    """

    if not bonds:
        return None

    count = len(bonds)
    starts = np.asarray([bond[0] for bond in bonds], dtype=float)
    midpoints = np.asarray([bond[1] for bond in bonds], dtype=float)
    ends = np.asarray([bond[2] for bond in bonds], dtype=float)
    lengths = np.linalg.norm(ends - starts, axis=1)
    axes = (ends - starts) / np.maximum(lengths, 1e-12)[:, None]
    step = np.minimum(_BOND_COLOUR_STEP, 0.25 * lengths)[:, None] * axes
    points = np.empty((count, 4, 3), dtype=float)
    points[:, 0] = starts
    points[:, 1] = midpoints - step
    points[:, 2] = midpoints + step
    points[:, 3] = ends
    lines = np.empty((count, 5), dtype=np.int64)
    lines[:, 0] = 4
    lines[:, 1:] = np.arange(4 * count).reshape(count, 4)
    colours = np.empty((count, 4, 3), dtype=float)
    colours[:, :2] = np.asarray([bond[3] for bond in bonds], dtype=float)[:, None, :]
    colours[:, 2:] = np.asarray([bond[4] for bond in bonds], dtype=float)[:, None, :]
    radii = np.maximum(np.asarray([bond[5] for bond in bonds], dtype=float), 1e-4)

    poly = pv.PolyData()
    poly.points = points.reshape(-1, 3)
    poly.lines = lines.ravel()
    poly.point_data["rgb"] = np.asarray(
        np.clip(colours.reshape(-1, 3), 0.0, 1.0) * 255.0, dtype=np.uint8
    )
    poly.point_data["tube_radius"] = np.repeat(radii, 4)
    # Open tubes: the outer ends lie inside the atom spheres.
    tubes = poly.tube(scalars="tube_radius", absolute=True, n_sides=18, capping=False)
    if tubes.n_cells == 0:
        # Every bond was too short for the tube filter to draw.
        return None
    tubes.point_data.remove("tube_radius")
    return tubes


def _trim_bond_segment_to_surfaces(
    start: np.ndarray,
    end: np.ndarray,
    *,
    start_radius: float,
    end_radius: float,
    margin: float = 0.06,
) -> tuple[np.ndarray, np.ndarray] | None:
    start_point = np.asarray(start, dtype=float)
    end_point = np.asarray(end, dtype=float)
    direction = end_point - start_point
    length = float(np.linalg.norm(direction))
    if length <= 1e-12:
        return None

    axis_dir = direction / length
    trimmed_start = start_point + axis_dir * min(
        float(start_radius) * (1.0 - margin), 0.45 * length
    )
    trimmed_end = end_point - axis_dir * min(float(end_radius) * (1.0 - margin), 0.45 * length)
    if float(np.linalg.norm(trimmed_end - trimmed_start)) <= 1e-8:
        return None
    return trimmed_start, trimmed_end


def _pyvista_installed() -> bool:
    """Whether PyVista and pyvistaqt can be imported, without importing them."""

    return all(importlib.util.find_spec(name) is not None for name in ("pyvista", "pyvistaqt"))


def _require_pyvista_backend() -> str:
    if not _pyvista_installed():
        raise RuntimeError("AtomicStructureViewer requires PyVista and pyvistaqt.")
    return "pyvista"


def _coerce_light_direction(
    direction: np.ndarray | tuple[float, float, float] | list[float] | None,
) -> np.ndarray:
    if direction is None:
        return _DEFAULT_PYVISTA_LIGHT_DIRECTION.copy()
    values = np.asarray(direction, dtype=float).reshape(-1)
    if values.size != 3:
        return _DEFAULT_PYVISTA_LIGHT_DIRECTION.copy()
    return _normalized_vector(values, _DEFAULT_PYVISTA_LIGHT_DIRECTION)


def _configure_pyvista_vesta_style(
    plotter,
    pv,
    *,
    light_direction: np.ndarray | tuple[float, float, float] | list[float] | None = None,
    focal_point: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    if pv is None:
        return

    try:
        plotter.enable_parallel_projection()
    except Exception:  # noqa: BLE001
        pass
    try:
        plotter.disable_shadows()
    except Exception:  # noqa: BLE001
        pass
    try:
        plotter.disable_eye_dome_lighting()
    except Exception:  # noqa: BLE001
        pass
    try:
        plotter.remove_environment_texture()
    except Exception:  # noqa: BLE001
        pass

    renderer = getattr(plotter, "renderer", None)
    if renderer is not None:
        for method_name in (
            "AutomaticLightCreationOff",
            "UseImageBasedLightingOff",
            "UseSphericalHarmonicsOff",
        ):
            method = getattr(renderer, method_name, None)
            if method is None:
                continue
            try:
                method()
            except Exception:  # noqa: BLE001
                pass
        try:
            renderer.SetEnvironmentTexture(None)
        except Exception:  # noqa: BLE001
            pass

    try:
        plotter.remove_all_lights()
    except Exception:  # noqa: BLE001
        pass

    direction = _coerce_light_direction(light_direction)
    light = pv.Light()
    light.set_camera_light()
    light.positional = False
    # Keep the light in camera coordinates so the atoms retain a stable,
    # simple 3D cue while rotating.
    light.position = tuple(float(value) for value in direction)
    light.focal_point = (0.0, 0.0, 0.0)
    light.intensity = 0.62
    light.ambient_color = (1.0, 1.0, 1.0)
    light.diffuse_color = (1.0, 1.0, 1.0)
    light.specular_color = (1.0, 1.0, 1.0)
    plotter.add_light(light)


#: Whether a ``QtInteractor`` is being constructed. Its ``QOpenGLWidget``
#: constructor can send show events to the widgets above it, and pyvistaqt
#: builds the widget with ``BasePlotter.__init__`` patched to a no-op for the
#: whole process, so an interactor started from one of those events is left
#: without its renderers and later crashes Qt. ``_create_qt_interactor``
#: refuses to nest; a viewer shown meanwhile, or anything else that would
#: create one, waits in ``_waiting_for_interactor`` until the construction returns.
_interactor_under_construction = False
_waiting_for_interactor: list[tuple[QWidget, Callable[[], object]]] = []


def interactor_construction_in_progress() -> bool:
    """Whether a viewer's VTK interactor is being built, so no other may start now."""

    return _interactor_under_construction


def call_after_interactor_construction(owner: QWidget, callback: Callable[[], object]) -> None:
    """Call ``callback`` once the interactor being built is complete.

    The call is bound to ``owner`` and dropped if ``owner`` is deleted first. An
    owner waits once however often it asks; the owner holding the interactor
    being built is not called, since the call that started the construction
    carries on when it returns, whether it succeeded or raised.
    """

    if not any(waiting is owner for waiting, _callback in _waiting_for_interactor):
        _waiting_for_interactor.append((owner, callback))


def _release_waiting_for_interactor(built_in: QWidget) -> None:
    waiting = list(_waiting_for_interactor)
    _waiting_for_interactor.clear()
    for owner, callback in waiting:
        if not shiboken6.isValid(owner) or owner.isAncestorOf(built_in):
            continue
        QTimer.singleShot(0, owner, callback)


class _NativeWindowFollower(QObject):
    """Keep an interactor's VTK render window on the interactor's current native window.

    Closing a window (``close()``, a dialog's ``done()``, its title-bar button)
    destroys its native windows, and showing it again makes new ones. VTK binds
    its OpenGL context to the native window it was given, and a context left on a
    destroyed window crashes the next OpenGL call of any render window in the
    process. So the render window is finalized when Qt drops the native window,
    which still exists while its ``WinIdChange`` is sent, and is pointed at the
    new one, where VTK builds a fresh context on its next render. Renders are
    suppressed in between, since a render with no native window would build a
    context on the destroyed one.
    """

    def __init__(self, plotter: QWidget) -> None:
        super().__init__(plotter)
        self._window_id = int(plotter.internalWinId())
        # The plotter's own suppression, kept while the follower suppresses renders.
        self._suppressed_before: bool | None = None
        plotter.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API naming.
        if event.type() == QEvent.Type.WinIdChange:
            self._follow(watched)
        return False

    def _follow(self, plotter: QWidget) -> None:
        window_id = int(plotter.internalWinId())
        if window_id == self._window_id:
            return
        self._window_id = window_id
        # None once the plotter is closed: nothing is left to release or move.
        render_window = getattr(plotter, "render_window", None)
        if render_window is None:
            return
        if window_id == 0:
            if self._suppressed_before is None:
                self._suppressed_before = bool(getattr(plotter, "suppress_rendering", False))
            plotter.suppress_rendering = True
            render_window.Finalize()
            return
        render_window.SetWindowInfo(str(window_id))
        if self._suppressed_before is not None:
            plotter.suppress_rendering = self._suppressed_before
            self._suppressed_before = None
        # The scene may be unchanged, so nothing else would draw the new window:
        # QtInteractor.Render() arms its next paint event to render and schedules it.
        plotter.Render()


def _create_qt_interactor(parent: QWidget):
    """Import PyVista and build a ``QtInteractor`` (its VTK render window) in ``parent``."""

    global _interactor_under_construction
    if _interactor_under_construction:
        raise RuntimeError("A QtInteractor is already being created; it cannot nest.")
    pv, qt_interactor = _pyvista_modules()
    if pv is None or qt_interactor is None:
        raise RuntimeError("PyVista backend requested but PyVista is not installed.")
    # auto_update=False disables pyvistaqt's internal render_timer, which
    # otherwise calls plotter.render() ~5x/sec forever regardless of
    # visibility. We drive rendering explicitly (_render/draw_idle), so the
    # timer is pure waste and pegged the CPU even on tabs without the view.
    _interactor_under_construction = True
    try:
        plotter = qt_interactor(parent, auto_update=False)
    finally:
        _interactor_under_construction = False
        _release_waiting_for_interactor(parent)
    _NativeWindowFollower(plotter)
    plotter.enable_parallel_projection()
    try:
        plotter.enable_anti_aliasing("ssaa")
    except Exception:  # noqa: BLE001
        pass
    return pv, plotter


def _add_interactor_to_layout(container: QWidget, plotter) -> None:
    layout = container.layout()
    layout.addWidget(plotter)
    # Sized now rather than at the next layout pass, so the first render has the
    # interactor's real size.
    layout.activate()
    if container.isVisible():
        # Created while its container is showing: Qt would show it only later.
        plotter.show()


class _PyVistaCanvas(QWidget):
    """Small Qt wrapper that gives ``QtInteractor`` a ``draw_idle`` API.

    The interactor, and with it PyVista and the VTK render window, is created by
    ``ensure_plotter`` (when the viewer is first shown); ``plotter`` is ``None``
    until then.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._closed = False
        self._refreshing_theme = False
        self._plotter = None
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        style_transparent_surface(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    @property
    def plotter(self):
        return self._plotter

    def ensure_plotter(self):
        """Create the interactor on first use and return it (``None`` once shut down)."""

        if self._plotter is None and not self._closed:
            _pv, plotter = _create_qt_interactor(self)
            plotter.setPalette(self.palette())
            _configure_transparent_pyvista_background(plotter)
            self._plotter = plotter
            _add_interactor_to_layout(self, plotter)
        return self._plotter

    def draw_idle(self) -> None:
        if self._closed or self._plotter is None:
            return
        self._plotter.render()

    def refresh_theme(self, *, draw: bool = True) -> None:
        """Apply the current palette; ``draw=False`` leaves the redraw to the caller."""

        plotter = getattr(self, "_plotter", None)
        if self._closed or self._refreshing_theme or plotter is None:
            return
        self._refreshing_theme = True
        try:
            plotter.setPalette(self.palette())
            _configure_transparent_pyvista_background(plotter)
            if draw:
                self.draw_idle()
        finally:
            self._refreshing_theme = False

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        plotter = self._plotter
        self._plotter = None
        self.blockSignals(True)
        self.setUpdatesEnabled(False)
        if plotter is None:
            return
        try:
            plotter.blockSignals(True)
        except Exception:  # noqa: BLE001
            pass
        try:
            plotter.setUpdatesEnabled(False)
            plotter.hide()
        except Exception:  # noqa: BLE001
            pass
        render_timer = getattr(plotter, "render_timer", None)
        if render_timer is not None:
            try:
                render_timer.stop()
            except Exception:  # noqa: BLE001
                pass
        render_window = getattr(plotter, "ren_win", None)
        if render_window is not None:
            try:
                render_window.SetAbortRender(1)
            except Exception:  # noqa: BLE001
                pass
            try:
                render_window.Finalize()
            except Exception:  # noqa: BLE001
                pass
        close = getattr(plotter, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001
                pass
        try:
            plotter.setParent(None)
            plotter.deleteLater()
        except Exception:  # noqa: BLE001
            pass


class _PyVistaTriadCanvas(QWidget):
    """Mini PyVista scene that mirrors the main camera orientation.

    Like ``_PyVistaCanvas`` it creates its interactor in ``ensure_plotter``; until
    then it keeps the cell, camera and light direction it is given.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._closed = False
        self._refreshing_theme = False
        self._pv = None
        self._plotter = None

        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFixedWidth(132)
        self.setFixedHeight(130)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        style_transparent_surface(self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._cell = np.eye(3, dtype=float)
        self._camera_position = np.array([0.0, 0.0, 4.0], dtype=float)
        self._camera_focal_point = np.zeros(3, dtype=float)
        self._camera_up = np.array([0.0, 0.0, 1.0], dtype=float)
        self._light_direction = _DEFAULT_PYVISTA_LIGHT_DIRECTION.copy()
        self._style_signature: tuple[str, ...] | None = None

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API naming.
        # Its full size, also when a short viewer lets it shrink (let_axes_shrink).
        return QSize(132, 130)

    @property
    def plotter(self):
        return self._plotter

    def ensure_plotter(self):
        """Create the interactor on first use and return it.

        The axes are built by the first ``set_scene``, which the viewer's first
        render sends with the cell and camera it draws.
        """

        if self._plotter is None and not self._closed:
            self._pv, plotter = _create_qt_interactor(self)
            plotter.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            self._plotter = plotter
            _add_interactor_to_layout(self, plotter)
        return self._plotter

    def _configure_background(self) -> None:
        self._plotter.setPalette(self.palette())
        _configure_transparent_pyvista_background(self._plotter)

    def _configure_lighting(self) -> None:
        _configure_pyvista_vesta_style(
            self._plotter,
            self._pv,
            light_direction=self._light_direction,
            focal_point=(0.0, 0.0, 0.0),
        )

    def _build_axes_scene(self) -> None:
        if self._plotter is None:
            # Built from the stored cell, camera and light when the interactor exists.
            return
        self._plotter.clear()
        self._configure_background()
        self._configure_lighting()
        style = _viewer_style()
        self._style_signature = _viewer_style_signature()

        if float(np.max(np.linalg.norm(self._cell, axis=1))) <= 1e-12:
            self._apply_camera()
            return

        directions = (
            _normalized_vector(self._cell[0], np.array([1.0, 0.0, 0.0], dtype=float)),
            _normalized_vector(self._cell[1], np.array([0.0, 1.0, 0.0], dtype=float)),
            _normalized_vector(self._cell[2], np.array([0.0, 0.0, 1.0], dtype=float)),
        )
        colors = style.triad_axis_colors
        labels = ("a", "b", "c")
        shaft_radius = 0.06
        shaft_length = 0.72
        cone_radius = 0.13
        cone_length = 0.24
        hub_radius = 0.11
        label_offset = 0.08
        label_points: list[np.ndarray] = []

        hub = _build_pyvista_sphere_mesh(
            self._pv,
            radius=hub_radius,
            center=(0.0, 0.0, 0.0),
            resolution=_TRIAD_HUB_SPHERE_RESOLUTION,
        )
        self._plotter.add_mesh(
            hub,
            color=style.triad_hub_mid,
            smooth_shading=True,
            ambient=0.52,
            diffuse=0.34,
            specular=0.0,
            specular_power=1.0,
            pbr=False,
            pickable=False,
            render=False,
        )

        for direction, color in zip(directions, colors):
            shaft_start = direction * (hub_radius * 0.55)
            shaft_end = direction * shaft_length
            shaft_center = 0.5 * (shaft_start + shaft_end)
            shaft_height = float(np.linalg.norm(shaft_end - shaft_start))
            shaft = self._pv.Cylinder(
                center=tuple(float(value) for value in shaft_center),
                direction=tuple(float(value) for value in direction),
                radius=shaft_radius,
                height=shaft_height,
                resolution=28,
            )
            cone_center = direction * (shaft_length + 0.5 * cone_length)
            cone = self._pv.Cone(
                center=tuple(float(value) for value in cone_center),
                direction=tuple(float(value) for value in direction),
                height=cone_length,
                radius=cone_radius,
                resolution=36,
            )
            for mesh in (shaft, cone):
                self._plotter.add_mesh(
                    mesh,
                    color=color,
                    smooth_shading=True,
                    ambient=0.46,
                    diffuse=0.36,
                    specular=0.0,
                    specular_power=1.0,
                    pbr=False,
                    pickable=False,
                    render=False,
                )
            label_points.append(direction * (shaft_length + cone_length + label_offset))

        self._plotter.add_point_labels(
            np.asarray(label_points, dtype=float),
            list(labels),
            font_size=15,
            text_color=style.text_primary,
            font_family="arial",
            shape=None,
            show_points=False,
            always_visible=True,
            pickable=False,
            render=False,
        )
        self._apply_camera()

    def _apply_camera(self) -> None:
        if self._plotter is None:
            return
        direction = _normalized_vector(
            self._camera_position - self._camera_focal_point,
            np.array([1.0, 0.0, 0.0], dtype=float),
        )
        position = 3.8 * direction
        self._plotter.camera.position = tuple(float(value) for value in position)
        self._plotter.camera.focal_point = (0.0, 0.0, 0.0)
        self._plotter.camera.up = tuple(float(value) for value in self._camera_up)
        self._plotter.camera.parallel_scale = 1.32
        self._plotter.reset_camera_clipping_range()

    def set_scene(
        self,
        *,
        cell: np.ndarray | None,
        camera_position: np.ndarray | tuple[float, float, float],
        focal_point: np.ndarray | tuple[float, float, float],
        view_up: np.ndarray | tuple[float, float, float],
    ) -> None:
        rebuild_scene = self._style_signature != _viewer_style_signature()
        if cell is not None and np.asarray(cell).shape == (3, 3):
            cell_array = np.asarray(cell, dtype=float)
            if not np.allclose(cell_array, self._cell):
                self._cell = cell_array
                rebuild_scene = True
        if rebuild_scene:
            self._build_axes_scene()
        self._camera_position = np.asarray(camera_position, dtype=float)
        self._camera_focal_point = np.asarray(focal_point, dtype=float)
        self._camera_up = _normalized_vector(
            np.asarray(view_up, dtype=float), np.array([0.0, 0.0, 1.0], dtype=float)
        )
        if self._plotter is None:
            return
        self._configure_background()
        self._apply_camera()

    def set_light_direction(
        self, direction: np.ndarray | tuple[float, float, float] | list[float]
    ) -> None:
        self._light_direction = _coerce_light_direction(direction)
        self._build_axes_scene()

    def refresh_theme(self, *, draw: bool = True) -> None:
        """Rebuild the axes in the current palette; ``draw=False`` leaves the redraw to the caller."""

        plotter = getattr(self, "_plotter", None)
        if self._closed or self._refreshing_theme or plotter is None:
            return
        self._refreshing_theme = True
        try:
            self._build_axes_scene()
            if draw:
                self.draw_idle()
        finally:
            self._refreshing_theme = False

    def draw_idle(self) -> None:
        if self._closed or self._plotter is None:
            return
        self._plotter.render()

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        plotter = self._plotter
        self._plotter = None
        self.blockSignals(True)
        self.setUpdatesEnabled(False)
        if plotter is None:
            return
        try:
            plotter.blockSignals(True)
        except Exception:  # noqa: BLE001
            pass
        try:
            plotter.setUpdatesEnabled(False)
            plotter.hide()
        except Exception:  # noqa: BLE001
            pass
        render_timer = getattr(plotter, "render_timer", None)
        if render_timer is not None:
            try:
                render_timer.stop()
            except Exception:  # noqa: BLE001
                pass
        render_window = getattr(plotter, "ren_win", None)
        if render_window is not None:
            try:
                render_window.SetAbortRender(1)
            except Exception:  # noqa: BLE001
                pass
            try:
                render_window.Finalize()
            except Exception:  # noqa: BLE001
                pass
        close = getattr(plotter, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001
                pass
        try:
            plotter.setParent(None)
            plotter.deleteLater()
        except Exception:  # noqa: BLE001
            pass


class AtomicStructureViewer(QWidget):
    """Render a contained, ASE-style 3D view of a structure."""

    atom_selected = Signal(int)
    selected_atoms_changed = Signal(object)
    view_state_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._structure: Structure | None = None
        self._atoms: Atoms | None = None
        self._empty_message = "Load a host structure to inspect it here."
        self._selected_index: int | None = None
        self._selected_indexes: list[int] = []
        self._spins: np.ndarray | None = None
        self._isosurface_vertices: np.ndarray | None = None
        self._isosurface_faces: np.ndarray | None = None
        self._isosurface_color = _viewer_style().isosurface
        self._isosurface_alpha = 0.24
        self._isosurface_specs: list[_ViewerIsosurfaceSpec] = []
        self._slice_specs: list[_ViewerSliceSpec] = []
        self._point_overlay_specs: list[_ViewerPointOverlaySpec] = []
        self._line_overlay_specs: list[_ViewerLineOverlaySpec] = []
        self._hide_atoms_in_front_of_planes = False
        # The atom images drawn at full strength, as atom indexes and lattice
        # translations; None draws every atom (set_atom_focus).
        self._atom_focus: tuple[np.ndarray, np.ndarray] | None = None
        self._camera_state = _CameraState(*_DEFAULT_VIEW, _DEFAULT_VIEW_ROLL)
        self._view = _DEFAULT_VIEW
        self._view_roll = _DEFAULT_VIEW_ROLL
        self._limits: (
            tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None
        ) = None
        self._axis = _AxesProxy(self._camera_state)
        self._triad_axis: _AxesProxy | None = None
        self._latched_selection_modifier = False
        self._native_selection_modifier = False
        self._pyvista_left_press_position: tuple[int, int] | None = None
        self._pyvista_left_press_modifier = False
        self._pyvista_left_press_camera_signature: tuple[float, ...] | None = None
        self._pyvista_atom_positions = np.empty((0, 3), dtype=float)
        self._pyvista_atom_radii = np.empty((0,), dtype=float)
        self._pyvista_atom_colors = np.empty((0, 3), dtype=float)
        self._pyvista_all_atom_positions = np.empty((0, 3), dtype=float)
        self._pyvista_all_atom_radii = np.empty((0,), dtype=float)
        self._pyvista_all_atom_colors = np.empty((0, 3), dtype=float)
        self._pyvista_atom_lookup_indices = np.empty((0,), dtype=int)
        self._pyvista_atom_actor = None
        # The faint atoms a focus leaves out, one actor, and the atoms it draws.
        self._pyvista_ghost_actor = None
        self._pyvista_ghost_indices = np.empty((0,), dtype=int)
        self._pyvista_isosurface_actor = None
        self._pyvista_isosurface_actors: list[object] = []
        self._pyvista_slice_actors: list[object] = []
        self._pyvista_point_overlay_actors: list[object] = []
        self._pyvista_drawn_point_overlay_specs: list[_ViewerPointOverlaySpec] = []
        # The sphere segments the drawn point overlays were built with.
        self._pyvista_point_overlay_resolution: int | None = None
        self._pyvista_line_overlay_actors: list[object] = []
        # Overlay actors drawn over the atoms, and the renderer that draws them.
        self._pyvista_on_top_actors: list[object] = []
        self._pyvista_on_top_renderer: Any = None
        self._pyvista_selection_actor = None
        # The atoms the selection highlight draws, one sphere each, in mesh order.
        self._pyvista_selection_atoms: tuple[int, ...] = ()
        self._pyvista_pick_actor = None
        self._pyvista_bond_actors: list[object] = []
        # Every spin arrow is one actor (the list holds it, or nothing); the rows of
        # the drawn atoms that carry an arrow, in the mesh's block order, and the
        # spins drawn let a move carry the arrows along without drawing them again.
        self._pyvista_spin_actors: list[object] = []
        self._pyvista_spin_rows = np.empty(0, dtype=int)
        self._pyvista_drawn_spins: np.ndarray | None = None
        self._pyvista_last_camera_signature: tuple[float, ...] | None = None
        # A frame_points fit by visible width, held to refit when the canvas changes shape.
        self._auto_fit: tuple[np.ndarray, np.ndarray, float, float] | None = None
        self._auto_fit_aspect = 1.0
        self._pyvista_camera_snapshot: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = (
            None
        )
        self._pyvista_light_direction = _DEFAULT_PYVISTA_LIGHT_DIRECTION.copy()
        self._shutting_down = False
        self._refreshing_theme = False
        self._theme_refresh_pending = False
        self._style_signature = _viewer_style_signature()
        # Drawing deferred while a batch_update() block is open or the viewer is not
        # visible: a full scene rebuild, a redraw of in-place actor changes, and a
        # redraw of the triad. A hidden viewer keeps them until showEvent.
        self._batch_depth = 0
        self._render_pending = False
        self._draw_pending = False
        self._triad_draw_pending = False

        self._backend_name = _require_pyvista_backend()
        # The canvases create their VTK interactors in _ensure_backend, on first show.
        self._canvas = _PyVistaCanvas(self)
        # Focus on a click, for the Shift key that Shift-click selection reads, but not
        # on Tab: the scene is used with the mouse.
        self._canvas.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._canvas.installEventFilter(self)
        self._triad_canvas = _PyVistaTriadCanvas(self)
        self._triad_canvas.set_light_direction(self._pyvista_light_direction)

        self._show_cell = QCheckBox("Cell")
        self._show_cell.setChecked(True)
        self._show_bonds = QCheckBox("Bonds")
        self._show_bonds.setChecked(False)
        self._show_spins = QCheckBox("Spins")
        self._show_spins.setChecked(False)
        self._show_bonds.setToolTip("Show or hide nearest-neighbor bonds.")
        self._show_spins.setToolTip("Show magnetic spin arrows.")
        self._view_x_button = QPushButton("a")
        self._view_y_button = QPushButton("b")
        self._view_z_button = QPushButton("c")
        self._view_x_button.setToolTip("Look along the a lattice vector.")
        self._view_y_button.setToolTip("Look along the b lattice vector.")
        self._view_z_button.setToolTip("Look along the c lattice vector.")
        for axis, button in zip(
            "abc", (self._view_x_button, self._view_y_button, self._view_z_button), strict=True
        ):
            button.setAccessibleName(f"Look Along {axis}")
        for button in (self._view_x_button, self._view_y_button, self._view_z_button):
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            button.setFixedWidth(_compact_text_button_width(button))
        self._reset_view_button = QPushButton("Reset view")
        self._reset_view_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._reset_view_button.setMinimumWidth(self._reset_view_button.sizeHint().width() + 8)
        self._reset_view_button.setToolTip("Reset orientation and zoom to defaults.")
        self._interaction_hint = _WrappingHintLabel(
            "Left click atom: select | Shift+click atom: add/remove | Left click empty: clear | Right drag: rotate | "
            "Middle drag: pan | Wheel: zoom"
        )
        self._interaction_hint.setWordWrap(True)
        self._interaction_hint.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        style_hint_text(self._interaction_hint)
        self._selection_label = ElidingLabel("Selected atom: -")
        self._selection_label.setWordWrap(False)
        self._selection_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        selection_height = self._selection_label.sizeHint().height()
        self._selection_label.setFixedHeight(selection_height)
        self._selection_label.setToolTip("")

        self._build_layout()

        self._show_cell.toggled.connect(self._redraw_preserving_view)
        self._show_bonds.toggled.connect(self._redraw_preserving_view)
        self._show_spins.toggled.connect(self._redraw_preserving_view)
        self._view_x_button.clicked.connect(lambda: self._set_named_view("a"))
        self._view_y_button.clicked.connect(lambda: self._set_named_view("b"))
        self._view_z_button.clicked.connect(lambda: self._set_named_view("c"))
        self._reset_view_button.clicked.connect(self._reset_view)

        self._pyvista_camera_timer = QTimer(self)
        self._pyvista_camera_timer.setInterval(40)
        self._pyvista_camera_timer.timeout.connect(self._poll_pyvista_camera)
        # Do not start here: the timer is started lazily in showEvent and paused
        # in hideEvent, so a viewer that is never shown (e.g. its tab is never
        # opened) never polls. It only needs to tick while actually visible.

        self._render()

    @property
    def backend_name(self) -> str:
        return self._backend_name

    def set_compact_chrome(self, compact: bool) -> None:
        """Hide the mouse-hint line and the selected-atom line, for a small embedded view.

        The control row (Cell, Bonds, Spins, Along a/b/c, Reset View) and the axes
        triad stay. Atom selection still works; only its text line is hidden.
        """

        self._controls_layout.setSpacing(SPACING.sm if compact else SPACING.md)
        self._interaction_hint.setHidden(compact)
        self._selection_label.setHidden(compact)
        self._refresh_interaction_hint_layout()

    def set_interaction_hint_as_tooltip(self, as_tooltip: bool) -> None:
        """Give the mouse-hint line as the viewer's tooltip instead of a line of its own.

        The selected-atom line stays; only the hint's height is given back to the view.
        """

        self._interaction_hint.setHidden(as_tooltip)
        self.setToolTip(self._interaction_hint.text() if as_tooltip else "")
        self._refresh_interaction_hint_layout()

    @_renders_once
    def frame_points(
        self,
        points: Sequence[Sequence[float]],
        *,
        padding_ang: float = 2.5,
        look_across: Sequence[float] | None = None,
        visible_width_ang: float | None = None,
        centre: Sequence[float] | None = None,
    ) -> None:
        """Point the camera at ``points`` (Cartesian, Å), padded by ``padding_ang`` on every side.

        It moves the camera only: every atom stays drawn. The framing holds while
        the view is rotated or turned along an axis, until the structure is
        replaced or ``Reset view`` frames the whole structure again.

        ``look_across`` (a Cartesian direction) turns the camera to look
        perpendicular to it, from the side nearest the current view, with the
        direction running left to right across the canvas. With it,
        ``visible_width_ang`` sets how wide the view is, centred on ``centre``
        (the points' middle by default); the view widens past that only to keep
        every point ``padding_ang`` inside its edges. That fit follows the
        canvas's shape as it is laid out or resized, until the camera is moved.
        """

        array = np.asarray(points, dtype=float).reshape(-1, 3)
        if not len(array) or not np.all(np.isfinite(array)):
            return
        self._auto_fit = None
        if look_across is not None:
            self._look_across(np.asarray(look_across, dtype=float).reshape(3))
        if look_across is not None and visible_width_ang is not None:
            middle = (
                0.5 * (np.min(array, axis=0) + np.max(array, axis=0))
                if centre is None
                else np.asarray(centre, dtype=float).reshape(3)
            )
            self._auto_fit = (array, middle, float(visible_width_ang), float(padding_ang))
            self._apply_auto_fit()
            return
        mins = np.min(array, axis=0) - float(padding_ang)
        maxs = np.max(array, axis=0) + float(padding_ang)
        self._set_limits(mins, maxs)

    def _set_limits(self, mins: np.ndarray, maxs: np.ndarray) -> None:
        self._limits = (
            (float(mins[0]), float(maxs[0])),
            (float(mins[1]), float(maxs[1])),
            (float(mins[2]), float(maxs[2])),
        )
        self._pyvista_camera_snapshot = None
        self._render()

    def _apply_auto_fit(self) -> None:
        """Frame the held visible-width fit at the canvas's current shape."""

        if self._auto_fit is None:
            return
        points, middle, width_ang, margin_ang = self._auto_fit
        span = self._span_for_visible_width(points, middle, width_ang, margin_ang)
        self._set_limits(middle - 0.5 * span, middle + 0.5 * span)
        self._auto_fit_aspect = self._canvas_aspect()

    def _refit_after_resize(self) -> None:
        """Fit again for the canvas's new shape, unless the camera was moved since."""

        if self._auto_fit is None or self._shutting_down:
            return
        if abs(self._canvas_aspect() - self._auto_fit_aspect) < 1e-3:
            return
        signature = self._pyvista_camera_signature()
        last = self._pyvista_last_camera_signature
        if signature is not None and last is not None and signature != last:
            # Rotated, zoomed or panned by hand since the fit: that view is the user's now.
            self._auto_fit = None
            return
        self._apply_auto_fit()

    def _canvas_aspect(self) -> float:
        width, height = self._canvas.width(), self._canvas.height()
        return width / height if width > 0 and height > 0 else 1.0

    def _screen_axes(self) -> tuple[np.ndarray, np.ndarray]:
        """The camera's screen right and up directions, from its stored state."""

        # As the PyVista camera is placed from the state (_apply_pyvista_camera).
        state = self._camera_state
        elev, azim = math.radians(float(state.elev)), math.radians(float(state.azim))
        towards_camera = np.array(
            [math.cos(elev) * math.cos(azim), math.cos(elev) * math.sin(azim), math.sin(elev)]
        )
        reference_up = np.array([0.0, 0.0, 1.0])
        if abs(float(np.dot(towards_camera, reference_up))) > 0.96:
            reference_up = np.array([0.0, 1.0, 0.0])
        right = _normalized_vector(
            np.cross(towards_camera, reference_up), np.array([1.0, 0.0, 0.0])
        )
        up = _normalized_vector(np.cross(right, towards_camera), np.array([0.0, 0.0, 1.0]))
        angle = math.radians(float(state.roll))
        up = up * math.cos(angle) + np.cross(towards_camera, up) * math.sin(angle)
        return np.cross(up, towards_camera), up

    def _span_for_visible_width(
        self, points: np.ndarray, middle: np.ndarray, width_ang: float, margin_ang: float
    ) -> float:
        """The framed box's span that shows ``width_ang`` across ``middle``, every point inside."""

        right, up = self._screen_axes()
        centred = points - middle
        across = 2.0 * float(np.max(np.abs(centred @ right))) + 2.0 * margin_ang
        tall = 2.0 * float(np.max(np.abs(centred @ up))) + 2.0 * margin_ang
        aspect = self._canvas_aspect()
        height = max(max(width_ang, across) / aspect, tall)
        # The camera never stands nearer than 1 Å (_apply_pyvista_camera).
        return max(height / (2.0 * _PARALLEL_SCALE_PER_SPAN), 1.0 / _FIT_DISTANCE_PER_SPAN)

    def frame_structure(self) -> None:
        """Fit the whole structure again, looking from the side the camera looks from now.

        A zoom or pan the user made is dropped. Call it when the viewer moves to
        another subject (another hop, another site) whose markers the kept view
        could leave off the canvas.
        """

        # The side the camera looks from now, even if turned since the last poll.
        self._poll_pyvista_camera()
        self._store_view()
        self._limits = None
        self._auto_fit = None
        self._pyvista_camera_snapshot = None
        self._render()
        self.view_state_changed.emit()

    def keep_in_view(self, points: Sequence[Sequence[float]]) -> None:
        """Keep the user's view while ``points`` (Cartesian, Å) are all on the canvas; else refit.

        The refit is :meth:`frame_structure`'s.
        """

        array = np.asarray(points, dtype=float).reshape(-1, 3)
        if not len(array) or not np.all(np.isfinite(array)):
            return
        if not self._points_on_canvas(array):
            self.frame_structure()

    def _points_on_canvas(self, points: np.ndarray) -> bool:
        """Whether the camera, as it stands, shows every one of ``points``.

        True while no camera is placed yet: the next fit frames the whole scene.
        """

        snapshot = self._current_pyvista_camera_snapshot()
        if snapshot is None or self._limits is None:
            return True
        position, focal_point, up, parallel_scale = snapshot
        forward = _normalized_vector(focal_point - position, np.array([0.0, 0.0, -1.0]))
        up = _normalized_vector(
            up - float(np.dot(up, forward)) * forward, np.array([0.0, 1.0, 0.0])
        )
        right = np.cross(forward, up)
        offsets = np.asarray(points, dtype=float) - focal_point
        half_height = float(parallel_scale)
        half_width = half_height * self._canvas_aspect()
        return bool(
            np.all(np.abs(offsets @ right) <= half_width)
            and np.all(np.abs(offsets @ up) <= half_height)
        )

    def visible_extent_ang(self) -> tuple[float, float] | None:
        """How wide and tall the view is at the framed centre, in Å; ``None`` before framing."""

        if self._limits is None:
            return None
        span = max(high - low for low, high in self._limits)
        # As _apply_pyvista_camera sets the parallel scale.
        height = 2.0 * _PARALLEL_SCALE_PER_SPAN * max(span, 1.0 / _FIT_DISTANCE_PER_SPAN)
        return height * self._canvas_aspect(), height

    def _look_across(self, direction: np.ndarray) -> None:
        """Turn the camera to look perpendicular to ``direction``, which runs left to right."""

        length = float(np.linalg.norm(direction))
        if not math.isfinite(length) or length <= 1e-9:
            return
        along = direction / length
        camera_position, focal_point, _up = _camera_vectors_from_state(self._camera_state)
        towards_camera = _normalized_vector(
            np.asarray(camera_position, dtype=float) - np.asarray(focal_point, dtype=float),
            np.array([0.0, 0.0, 1.0], dtype=float),
        )
        side = towards_camera - float(np.dot(towards_camera, along)) * along
        if float(np.linalg.norm(side)) < 0.2:
            # Looking (nearly) along the direction: step off it towards z, else x.
            reference = np.array([0.0, 0.0, 1.0], dtype=float)
            if abs(float(np.dot(reference, along))) > 0.9:
                reference = np.array([1.0, 0.0, 0.0], dtype=float)
            side = reference - float(np.dot(reference, along)) * along
        side = side / float(np.linalg.norm(side))
        # Screen right is forward × up; with up = along × forward it is ``along``.
        forward = -side
        up = np.cross(along, forward)
        self._camera_state = _camera_state_from_vectors(
            position=4.0 * side, focal_point=(0.0, 0.0, 0.0), view_up=up
        )
        self._axis.set_from_state(self._camera_state)
        if self._triad_axis is not None:
            self._triad_axis.set_from_state(self._camera_state)
        self._view = (self._camera_state.elev, self._camera_state.azim)
        self._view_roll = self._camera_state.roll

    def backend_ready(self) -> bool:
        """Whether the viewer has its VTK render windows, which its first show creates."""

        return self._backend_ready()

    def _refresh_interaction_hint_layout(self) -> None:
        if not self._interaction_hint.isHidden():
            self._interaction_hint._sync_minimum_height()
            self._interaction_hint.updateGeometry()
        layout = self.layout()
        if layout is not None:
            layout.activate()

    def _ensure_backend(self) -> None:
        """Create the VTK interactors on first show, importing PyVista then.

        Until this runs the viewer holds the structure, overlays, spins and camera
        it is given with its scene marked stale, and ``showEvent`` draws them once.
        """

        if self._backend_ready() or self._shutting_down:
            return
        # The triad first: the viewer counts as ready once the main plotter exists,
        # so a failure here leaves it unready and the next show tries again.
        triad_plotter = self._triad_canvas.ensure_plotter()
        if triad_plotter is not None:
            # An interactor takes wheel focus, Tab included; the triad never needs focus.
            triad_plotter.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        plotter = self._canvas.ensure_plotter()
        if plotter is None:
            return
        plotter.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        plotter.installEventFilter(self)
        self._configure_pyvista_interaction()
        # Give the new interactors their size now: this showEvent draws the scene
        # before Qt would lay them out.
        layout = self.layout()
        if layout is not None:
            layout.activate()

    def _backend_ready(self) -> bool:
        return self._canvas.plotter is not None

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().showEvent(event)
        if interactor_construction_in_progress():
            # Sent from inside an interactor's construction (_create_qt_interactor);
            # the viewer finishes showing once that construction returns.
            call_after_interactor_construction(self, self._finish_deferred_show)
            return
        self._finish_show()

    def _finish_deferred_show(self) -> None:
        if interactor_construction_in_progress():
            # Another construction started before this call ran: wait for it too.
            call_after_interactor_construction(self, self._finish_deferred_show)
        elif self.isVisible():
            self._finish_show()

    def _finish_show(self) -> None:
        """Create the backend if needed, draw what changed while hidden, resume the camera poll."""

        if self._shutting_down:
            return
        self._ensure_backend()
        # Draw changes made while hidden first, so the camera poll below reads the
        # camera of the scene now on screen rather than the stale one.
        self._draw_stale_scene()
        # Camera polling only matters while the view is visible (it syncs the
        # axes/triad to user-driven camera moves). Resume it on show; it is
        # paused in hideEvent so it does not tick on tabs without the view.
        if not self._shutting_down and not self._pyvista_camera_timer.isActive():
            self._pyvista_camera_timer.start()
            # Sync the axes/triad to the current camera immediately rather than
            # waiting up to one tick: if the camera/structure changed while the
            # view was hidden (the poll was paused), this avoids a brief stale
            # gizmo on the first frame after the tab is shown.
            self._poll_pyvista_camera()
        # Bound to the viewer, so the call is dropped if it is deleted first.
        QTimer.singleShot(0, self, self._refresh_interaction_hint_layout)

    def _draw_stale_scene(self) -> None:
        """Draw what changed while the viewer was hidden: once, now that it shows."""

        if self._shutting_down or self._defers_drawing():
            return
        self._flush_batched_render()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().hideEvent(event)
        self._pyvista_camera_timer.stop()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().resizeEvent(event)
        self._refresh_interaction_hint_layout()
        if self._auto_fit is not None:
            # After the layout has given the canvas its new size.
            QTimer.singleShot(0, self, self._refit_after_resize)

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().changeEvent(event)
        if event.type() in {
            QEvent.Type.StyleChange,
            QEvent.Type.PaletteChange,
            QEvent.Type.ApplicationPaletteChange,
        }:
            self._schedule_theme_refresh()

    def _schedule_theme_refresh(self) -> None:
        if (
            getattr(self, "_shutting_down", False)
            or getattr(self, "_refreshing_theme", False)
            or getattr(self, "_theme_refresh_pending", False)
            or not hasattr(self, "_interaction_hint")
            or getattr(self, "_style_signature", None) == _viewer_style_signature()
        ):
            return
        self._theme_refresh_pending = True
        QTimer.singleShot(0, self._refresh_theme_if_needed)

    def _refresh_theme_if_needed(self) -> None:
        self._theme_refresh_pending = False
        if getattr(self, "_style_signature", None) == _viewer_style_signature():
            return
        self.refresh_theme()

    def refresh_theme(self) -> None:
        """Refresh palette-dependent VTK and Qt painting state."""

        if (
            getattr(self, "_shutting_down", False)
            or getattr(self, "_refreshing_theme", False)
            or not hasattr(self, "_interaction_hint")
        ):
            return
        if not self.isVisible():
            # The style signature stays old, so showEvent refreshes the theme then.
            return
        self._refreshing_theme = True
        try:
            # One batch: the canvases leave their redraw to the scene rebuild, and a
            # rebuild already pending (from changes made while hidden) keeps the
            # camera it will fit rather than the stale live one.
            with self.batch_update():
                self._style_signature = _viewer_style_signature()
                style_hint_text(self._interaction_hint)
                self._refresh_interaction_hint_layout()
                canvas = getattr(self, "_canvas", None)
                if hasattr(canvas, "refresh_theme"):
                    canvas.refresh_theme(draw=False)
                triad_canvas = getattr(self, "_triad_canvas", None)
                if hasattr(triad_canvas, "refresh_theme"):
                    triad_canvas.refresh_theme(draw=False)
                self._store_view()
                self._render()
        finally:
            self._refreshing_theme = False

    def _defers_drawing(self) -> bool:
        """Whether drawing waits: for the end of a batch, or for the viewer to show."""

        return bool(self._batch_depth) or not self.isVisible() or not self._backend_ready()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API naming.
        canvas = getattr(self, "_canvas", None)
        plotter = getattr(canvas, "plotter", None)
        if watched is canvas or watched is plotter:
            event_type = event.type()
            if (
                event_type == QEvent.Type.MouseButtonPress
                and getattr(event, "button", lambda: Qt.MouseButton.NoButton)()
                == Qt.MouseButton.LeftButton
            ):
                modifiers = getattr(event, "modifiers", lambda: Qt.KeyboardModifier.NoModifier)()
                self._native_selection_modifier = bool(
                    modifiers & Qt.KeyboardModifier.ShiftModifier
                )
                self._latched_selection_modifier = self._native_selection_modifier
                focus_target = watched if isinstance(watched, QWidget) else self._canvas
                if isinstance(focus_target, QWidget):
                    focus_target.setFocus(Qt.FocusReason.MouseFocusReason)
            elif event_type in {QEvent.Type.KeyPress, QEvent.Type.KeyRelease}:
                modifiers = getattr(event, "modifiers", lambda: Qt.KeyboardModifier.NoModifier)()
                self._native_selection_modifier = bool(
                    modifiers & Qt.KeyboardModifier.ShiftModifier
                )
        return super().eventFilter(watched, event)

    def shutdown(self) -> None:
        """Release backend resources explicitly before parent dialogs tear down."""

        if self._shutting_down:
            return
        self._shutting_down = True
        self.blockSignals(True)
        self.setUpdatesEnabled(False)

        timer = getattr(self, "_pyvista_camera_timer", None)
        if timer is not None:
            timer.stop()
            timeout = getattr(timer, "timeout", None)
            try:
                if timeout is not None:
                    timeout.disconnect(self._poll_pyvista_camera)
            except (RuntimeError, TypeError):
                pass

        canvas = getattr(self, "_canvas", None)
        if canvas is not None:
            remove_filter = getattr(canvas, "removeEventFilter", None)
            try:
                if callable(remove_filter):
                    remove_filter(self)
            except RuntimeError:
                pass
            plotter = getattr(canvas, "plotter", None)
            if plotter is not None:
                remove_filter = getattr(plotter, "removeEventFilter", None)
                try:
                    if callable(remove_filter):
                        remove_filter(self)
                except RuntimeError:
                    pass

        _shutdown_pyvista_widget(self._triad_canvas)
        _shutdown_pyvista_widget(self._canvas)

    def _build_layout(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 4)
        layout.setSpacing(6)

        # Two groups that share a line when the viewer is wide and wrap onto two
        # lines when it is narrow, so the viewer can sit in a narrow splitter
        # pane without clipping its controls.
        display_group = QWidget(self)
        display_group.setObjectName("atomicViewerDisplayControls")
        display_layout = QHBoxLayout(display_group)
        display_layout.setContentsMargins(0, 0, 0, 0)
        display_layout.setSpacing(6)
        display_layout.addWidget(self._show_cell)
        display_layout.addSpacing(4)
        display_layout.addWidget(self._show_bonds)
        display_layout.addSpacing(4)
        display_layout.addWidget(self._show_spins)

        orientation_group = QWidget(self)
        orientation_group.setObjectName("atomicViewerOrientationControls")
        orientation_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        orientation_layout = QHBoxLayout(orientation_group)
        orientation_layout.setContentsMargins(0, 0, 0, 0)
        orientation_layout.setSpacing(6)
        orientation_layout.addWidget(QLabel("Along:", orientation_group))
        orientation_layout.addWidget(self._view_x_button)
        orientation_layout.addWidget(self._view_y_button)
        orientation_layout.addWidget(self._view_z_button)
        orientation_layout.addStretch(1)
        orientation_layout.addWidget(self._reset_view_button)

        controls = WrappingRowLayout(spacing=SPACING.md)
        controls.addWidget(display_group)
        controls.addWidget(orientation_group)
        self._controls_layout = controls

        layout.addLayout(controls)
        layout.addWidget(self._interaction_hint)

        viewer_row = QHBoxLayout()
        viewer_row.setContentsMargins(0, 0, 0, 0)
        viewer_row.setSpacing(8)

        triad_column = QVBoxLayout()
        triad_column.setContentsMargins(0, 0, 0, 0)
        triad_column.setSpacing(0)
        triad_column.addStretch(1)
        triad_column.addWidget(
            self._triad_canvas,
            alignment=(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom),
        )

        viewer_row.addLayout(triad_column)
        viewer_row.addWidget(self._canvas, stretch=1)

        layout.addLayout(viewer_row, stretch=1)
        layout.addWidget(self._selection_label)

    def let_axes_shrink(self) -> None:
        """Let the axes beside the scene shrink with it when the viewer is short.

        They keep their full height whenever there is room. The scene then has
        no minimum height of its own, so the viewer's controls, wrapped onto as
        many lines as its width needs, always keep their room above it. A page
        whose viewer must fit the smallest window calls this.
        """

        # One pixel, not zero: Qt reads a zero minimum as none and keeps the full height.
        self._triad_canvas.setMinimumHeight(1)

    def has_structure(self) -> bool:
        """Return whether the viewer holds a structure."""

        return self._structure is not None

    def has_line_overlays(self) -> bool:
        """Return whether line overlays are shown (loading a structure clears them)."""

        return bool(self._line_overlay_specs)

    def set_empty_message(self, message: str) -> None:
        """Set what the viewer says while it holds no structure; empty says nothing."""

        self._empty_message = message
        if self._atoms is None or len(self._atoms) == 0:
            self._render()

    def add_control_widget(self, widget: QWidget) -> None:
        """Add a host's own control to the end of the viewer's wrapping control row."""

        self._controls_layout.addWidget(widget)

    def _configure_pyvista_interaction(self) -> None:
        plotter = self._canvas.plotter
        plotter.enable_custom_trackball_style(right="rotate", middle="pan")
        plotter.iren.picker = "point"
        plotter.iren.add_observer("LeftButtonPressEvent", self._on_pyvista_left_button_press)
        plotter.iren.add_observer("LeftButtonReleaseEvent", self._on_pyvista_left_button_release)

    @_renders_once
    def set_structure(self, structure: Structure | None) -> None:
        """Load a new structure into the viewer."""
        # Deferred to the end of this batch; marking it first skips in-place updates
        # (such as the spin toggle below) that the rebuild would discard.
        self._render()
        self._structure = structure
        self._atoms = self._to_atoms(structure) if structure is not None else None
        self._spins = self._extract_spins(structure)
        self._isosurface_vertices = None
        self._isosurface_faces = None
        self._isosurface_specs = []
        self._slice_specs = []
        self._point_overlay_specs = []
        self._line_overlay_specs = []
        self._hide_atoms_in_front_of_planes = False
        self._atom_focus = None
        self._set_spin_visibility_default_from_data()
        self._selected_index = None
        self._selected_indexes = []
        self._latched_selection_modifier = False
        self._native_selection_modifier = False
        self._pyvista_left_press_position = None
        self._pyvista_left_press_modifier = False
        self._pyvista_left_press_camera_signature = None
        self._camera_state = _CameraState(*_DEFAULT_VIEW, _DEFAULT_VIEW_ROLL)
        self._axis.set_from_state(self._camera_state)
        self._triad_axis = None
        self._pyvista_atom_positions = np.empty((0, 3), dtype=float)
        self._pyvista_atom_radii = np.empty((0,), dtype=float)
        self._pyvista_atom_colors = np.empty((0, 3), dtype=float)
        self._pyvista_all_atom_positions = np.empty((0, 3), dtype=float)
        self._pyvista_all_atom_radii = np.empty((0,), dtype=float)
        self._pyvista_all_atom_colors = np.empty((0, 3), dtype=float)
        self._pyvista_atom_lookup_indices = np.empty((0,), dtype=int)
        self._pyvista_atom_actor = None
        self._pyvista_ghost_actor = None
        self._pyvista_ghost_indices = np.empty((0,), dtype=int)
        self._pyvista_isosurface_actor = None
        self._pyvista_isosurface_actors = []
        self._pyvista_slice_actors = []
        self._pyvista_point_overlay_actors = []
        self._pyvista_drawn_point_overlay_specs = []
        self._pyvista_point_overlay_resolution = None
        self._view = _DEFAULT_VIEW
        self._view_roll = _DEFAULT_VIEW_ROLL
        self._limits = None
        self._auto_fit = None
        self._pyvista_camera_snapshot = None
        self._pyvista_selection_actor = None
        self._pyvista_pick_actor = None
        self._pyvista_bond_actors = []
        self._pyvista_spin_actors = []
        self._pyvista_drawn_spins = None
        self._selection_label.setText("Selected atom: -")
        self._render()

    @_renders_once
    def set_structure_preserving_view(self, structure: Structure | None) -> None:
        """Load a new structure while preserving camera, zoom, and spin visibility.

        A structure with the shown one's species, order and cell, while no overlay
        is shown, moves the drawn atoms instead of rebuilding the scene.
        """

        if structure is not None and self._can_move_atoms_to(structure):
            self.update_structure_geometry_preserving_view(structure)
            return
        self._load_structure_preserving_view(structure)

    def _can_move_atoms_to(self, structure: Structure) -> bool:
        """Whether loading ``structure`` would only move the shown atoms.

        Loading a structure clears the overlays and the atom focus, so a shown
        overlay or a focus needs a reload.
        """

        return self._can_update_structure_geometry_in_place(structure) and not (
            self._isosurface_specs
            or self._slice_specs
            or self._point_overlay_specs
            or self._line_overlay_specs
            or self._hide_atoms_in_front_of_planes
            or self._atom_focus is not None
        )

    def _load_structure_preserving_view(self, structure: Structure | None) -> None:
        if structure is None:
            self.set_structure(None)
            return

        previous_camera = deepcopy(getattr(self, "_camera_state", None))
        previous_limits = deepcopy(getattr(self, "_limits", None))
        previous_show_spins = bool(self._show_spins.isChecked())
        previous_selected = list(getattr(self, "_selected_indexes", []))
        live_pyvista_snapshot = self._current_pyvista_camera_snapshot()
        previous_pyvista_snapshot = deepcopy(
            live_pyvista_snapshot
            if live_pyvista_snapshot is not None
            else getattr(self, "_pyvista_camera_snapshot", None)
        )
        had_existing_structure = (
            self._structure is not None and self._atoms is not None and len(self._atoms) > 0
        )

        self.set_structure(structure)

        if self._show_spins.isChecked() != previous_show_spins:
            blocked = self._show_spins.blockSignals(True)
            self._show_spins.setChecked(previous_show_spins)
            self._show_spins.blockSignals(blocked)

        max_atom_index = len(structure.species)
        normalized_selection = [
            int(index) for index in previous_selected if 0 <= int(index) < max_atom_index
        ]
        self._selected_indexes = normalized_selection
        self._selected_index = None if not normalized_selection else int(normalized_selection[-1])
        self._update_selection_label()

        if not had_existing_structure or previous_camera is None:
            return
        self._camera_state = previous_camera
        self._limits = previous_limits
        self._axis.set_from_state(previous_camera)
        if self._triad_axis is not None:
            self._triad_axis.set_from_state(previous_camera)
        self._view = (previous_camera.elev, previous_camera.azim)
        self._view_roll = previous_camera.roll
        self._pyvista_camera_snapshot = previous_pyvista_snapshot
        self._render()

    @_renders_once
    def update_structure_geometry_preserving_view(self, structure: Structure | None) -> None:
        """Update atom positions for a structurally equivalent model without resetting the current view.

        Shown overlays stay. The drawn atoms move in place when their colours,
        radii and visible set are unchanged; a structure with other species, order
        or cell loads as :meth:`set_structure_preserving_view` would.
        """

        if structure is None:
            self.set_structure(None)
            return
        if not self._can_update_structure_geometry_in_place(structure):
            self._load_structure_preserving_view(structure)
            return

        self._structure = structure
        self._atoms = self._to_atoms(structure)
        self._spins = self._extract_spins(structure)
        max_atom_index = len(structure.species)
        self._selected_indexes = [
            index for index in self._selected_indexes if 0 <= int(index) < max_atom_index
        ]
        self._selected_index = (
            None if not self._selected_indexes else int(self._selected_indexes[-1])
        )
        self._update_selection_label()

        if self._render_deferred():
            return
        if self._try_move_pyvista_atoms() or self._try_update_pyvista_atom_geometry():
            return
        if self._atom_focus is not None:
            # Same atoms and cell: a rebuild keeps the focus and the overlays.
            self._store_view()
            self._render()
            return
        self._load_structure_preserving_view(structure)

    @_renders_once
    def set_spins(
        self,
        spins: list[float] | tuple[float, ...] | np.ndarray | None,
        *,
        keep_spins_choice: bool = False,
    ) -> None:
        """Replace current per-atom scalar spins or vector moments and redraw.

        A drawn scene redraws only its spin arrows, with the atoms and bonds at
        the opacity the spins call for. The scene is rebuilt instead when nothing
        is drawn yet, the drawn atoms are not the ones that should show, or the
        viewer is hidden (once, when it shows, for the last spins set). A value
        array that is not one scalar or one vector per atom clears the spins. The
        first non-zero spin ticks ``Spins``; ``keep_spins_choice`` leaves
        ``Spins`` as it is, for a caller redrawing spins the user already saw.
        """
        if self._atoms is None or spins is None:
            self._spins = None
        else:
            spin_array = np.asarray(spins, dtype=float)
            valid_shape = spin_array.shape == (len(self._atoms),) or spin_array.shape == (
                len(self._atoms),
                3,
            )
            self._spins = spin_array.copy() if valid_shape else None
        self._store_view()
        if not self.isVisible():
            # Marks the scene stale, so the updates below build no arrows nobody sees.
            self._render()
        if (
            self._spins is not None
            and np.any(np.abs(self._spins) > 1e-10)
            and not self._show_spins.isChecked()
            and not keep_spins_choice
        ):
            # The tick's own handler draws the new spins, in place when it can.
            self._show_spins.setChecked(True)
            return
        self._update_scene(self._try_update_pyvista_spin_overlay)

    def set_moment_vectors(
        self,
        moments: list[list[float]] | tuple[tuple[float, float, float], ...] | np.ndarray | None,
    ) -> None:
        """Replace current per-atom magnetic moment vectors and redraw."""
        self.set_spins(moments)

    def set_isosurface(
        self,
        vertices: list[list[float]] | tuple[tuple[float, float, float], ...] | np.ndarray | None,
        faces: list[list[int]] | tuple[tuple[int, int, int], ...] | np.ndarray | None,
        *,
        color: str | None = None,
        alpha: float = 0.24,
    ) -> None:
        """Attach or clear an isosurface triangle mesh overlay."""

        if vertices is None or faces is None:
            self.set_isosurfaces([])
            return
        self.set_isosurfaces(
            [
                {
                    "vertices": vertices,
                    "faces": faces,
                    "color": _viewer_style().isosurface if color is None else str(color),
                    "alpha": float(alpha),
                }
            ]
        )

    @_renders_once
    def set_isosurfaces(self, surfaces: Iterable[Mapping[str, object]] | None) -> None:
        """Attach zero or more isosurface triangle mesh overlays."""

        specs: list[_ViewerIsosurfaceSpec] = []
        if surfaces is not None:
            for surface in surfaces:
                if not isinstance(surface, Mapping):
                    continue
                vertices = surface.get("vertices")
                faces = surface.get("faces")
                if vertices is None or faces is None:
                    continue
                vertices_array = np.asarray(vertices, dtype=float)
                faces_array = np.asarray(faces, dtype=int)
                if (
                    vertices_array.ndim != 2
                    or vertices_array.shape[1] != 3
                    or faces_array.ndim != 2
                    or faces_array.shape[1] != 3
                ):
                    continue
                color = surface.get("color")
                alpha = surface.get("alpha", 0.24)
                specs.append(
                    _ViewerIsosurfaceSpec(
                        vertices=vertices_array,
                        faces=faces_array,
                        color=_viewer_style().isosurface if color is None else str(color),
                        alpha=float(alpha),
                    )
                )

        self._isosurface_specs = specs
        if specs:
            primary = specs[0]
            self._isosurface_vertices = primary.vertices
            self._isosurface_faces = primary.faces
            self._isosurface_color = primary.color
            self._isosurface_alpha = float(primary.alpha)
        else:
            self._isosurface_vertices = None
            self._isosurface_faces = None
            self._isosurface_color = _viewer_style().isosurface
            self._isosurface_alpha = 0.24
        self._store_view()
        self._update_scene(self._try_update_pyvista_isosurface_overlay)

    @_renders_once
    def set_slice_planes(self, slices: Iterable[Mapping[str, object]] | None) -> None:
        """Attach zero or more slice overlays."""

        specs: list[_ViewerSliceSpec] = []
        if slices is not None:
            for entry in slices:
                if not isinstance(entry, Mapping):
                    continue
                x_coordinates = np.asarray(entry.get("x_coordinates"), dtype=float)
                y_coordinates = np.asarray(entry.get("y_coordinates"), dtype=float)
                z_coordinates = np.asarray(entry.get("z_coordinates"), dtype=float)
                values = np.asarray(entry.get("values"), dtype=float)
                anchor = np.asarray(entry.get("anchor"), dtype=float)
                normal = np.asarray(entry.get("normal"), dtype=float)
                if (
                    x_coordinates.ndim != 2
                    or y_coordinates.shape != x_coordinates.shape
                    or z_coordinates.shape != x_coordinates.shape
                    or values.shape != x_coordinates.shape
                    or anchor.shape != (3,)
                    or normal.shape != (3,)
                ):
                    continue
                try:
                    minimum = float(entry.get("minimum"))
                    maximum = float(entry.get("maximum"))
                except (TypeError, ValueError):
                    continue
                specs.append(
                    _ViewerSliceSpec(
                        x_coordinates=x_coordinates,
                        y_coordinates=y_coordinates,
                        z_coordinates=z_coordinates,
                        values=values,
                        anchor=anchor,
                        normal=_normalized_vector(normal, np.array([0.0, 0.0, 1.0], dtype=float)),
                        color_limits=(minimum, maximum),
                        cmap=str(entry.get("cmap", "viridis")),
                        alpha=float(entry.get("alpha", 1.0)),
                    )
                )
        self._slice_specs = specs
        self._store_view()
        self._update_scene(self._try_update_pyvista_slice_overlay)

    @_renders_once
    def set_point_overlays(self, overlays: Iterable[Mapping[str, object]] | None) -> None:
        """Attach zero or more free-position point overlays.

        Each overlay mapping accepts ``positions`` (``(N, 3)`` Cartesian Å),
        ``colors`` (hex/named colour string, per-point colour strings, or
        ``(3,)`` / ``(N, 3)`` RGB floats in ``[0, 1]``), optional ``radii`` /
        ``sizes`` (scalar or length-``N`` Å, default ``0.22``), optional
        ``alpha`` (default ``0.92``), and optional ``shape`` (``"sphere"`` or
        ``"diamond"``, default ``"sphere"``), and optional ``on_top``
        (default ``False``): an overlay on top is drawn over the atoms, never
        hidden behind them. Unknown ``shape`` values raise :class:`ValueError`.
        """

        specs: list[_ViewerPointOverlaySpec] = []
        if overlays is not None:
            for entry in overlays:
                if not isinstance(entry, Mapping):
                    continue
                shape_raw = entry.get("shape", "sphere")
                if shape_raw is None:
                    shape: PointOverlayShape = "sphere"
                elif isinstance(shape_raw, str) and shape_raw in _POINT_OVERLAY_SHAPES:
                    shape = shape_raw  # type: ignore[assignment]
                else:
                    allowed = ", ".join(repr(name) for name in _POINT_OVERLAY_SHAPES)
                    raise ValueError(
                        f"Unsupported point overlay shape {shape_raw!r}; expected one of {allowed}."
                    )

                try:
                    positions = np.asarray(entry.get("positions"), dtype=float)
                except (TypeError, ValueError):
                    continue
                if (
                    positions.ndim != 2
                    or positions.shape[1] != 3
                    or len(positions) == 0
                    or not np.isfinite(positions).all()
                ):
                    continue
                alpha_raw = entry.get("alpha", 0.92)
                try:
                    alpha = float(alpha_raw)
                except (TypeError, ValueError):
                    alpha = 0.92
                if not math.isfinite(alpha):
                    alpha = 0.92

                colors_raw = entry.get("colors")
                colors: np.ndarray
                if isinstance(colors_raw, str):
                    qcolor = QColor(colors_raw)
                    if not qcolor.isValid():
                        continue
                    colors = np.tile(
                        np.asarray(qcolor.getRgbF()[:3], dtype=float), (len(positions), 1)
                    )
                elif (
                    isinstance(colors_raw, (list, tuple))
                    and colors_raw
                    and isinstance(colors_raw[0], str)
                ):
                    color_rows: list[np.ndarray] = []
                    if len(colors_raw) != len(positions):
                        continue
                    for raw_color in colors_raw:
                        qcolor = QColor(str(raw_color))
                        if not qcolor.isValid():
                            color_rows = []
                            break
                        color_rows.append(np.asarray(qcolor.getRgbF()[:3], dtype=float))
                    if len(color_rows) != len(positions):
                        continue
                    colors = np.asarray(color_rows, dtype=float)
                else:
                    try:
                        colors = np.asarray(colors_raw, dtype=float)
                    except (TypeError, ValueError):
                        continue
                    if colors.ndim == 1 and colors.shape == (3,):
                        colors = np.tile(colors.reshape(1, 3), (len(positions), 1))
                    if (
                        colors.ndim != 2
                        or colors.shape != (len(positions), 3)
                        or not np.isfinite(colors).all()
                    ):
                        continue

                radii_raw = entry.get("radii", entry.get("sizes", 0.22))
                if isinstance(radii_raw, bool):
                    continue
                try:
                    radii_array = np.asarray(radii_raw, dtype=float)
                except (TypeError, ValueError):
                    continue
                if radii_array.ndim == 0:
                    radius_scalar = float(radii_array)
                    if not math.isfinite(radius_scalar):
                        continue
                    radii = np.full((len(positions),), radius_scalar, dtype=float)
                else:
                    radii = radii_array.reshape(-1)
                    if len(radii) != len(positions) or not np.isfinite(radii).all():
                        continue
                radii = np.clip(radii, 0.05, None)
                specs.append(
                    _ViewerPointOverlaySpec(
                        positions=np.asarray(positions, dtype=float).copy(),
                        colors=np.asarray(np.clip(colors, 0.0, 1.0), dtype=float).copy(),
                        radii=np.asarray(radii, dtype=float).copy(),
                        alpha=float(np.clip(alpha, 0.0, 1.0)),
                        shape=shape,
                        on_top=bool(entry.get("on_top", False)),
                    )
                )

        if not specs and not self._point_overlay_specs:
            # No overlay before or after: nothing to draw.
            return
        self._point_overlay_specs = specs
        self._store_view()
        self._update_scene(self._try_update_pyvista_point_overlay)

    @_renders_once
    def set_line_overlays(self, overlays: Iterable[Mapping[str, object]] | None) -> None:
        """Attach zero or more line or arrow overlays.

        Each mapping gives ``start`` and ``end`` (or ``positions``, two rows), and
        optionally ``color``, ``width``, ``alpha``, ``arrow`` and ``on_top``: an
        overlay on top is drawn over the atoms, never hidden behind them.
        """

        specs: list[_ViewerLineOverlaySpec] = []
        if overlays is not None:
            for entry in overlays:
                if not isinstance(entry, Mapping):
                    continue
                if "positions" in entry:
                    positions = np.asarray(entry.get("positions"), dtype=float)
                    if positions.shape != (2, 3):
                        continue
                    start = positions[0]
                    end = positions[1]
                else:
                    start = np.asarray(entry.get("start"), dtype=float)
                    end = np.asarray(entry.get("end"), dtype=float)
                    if start.shape != (3,) or end.shape != (3,):
                        continue
                if not np.isfinite(start).all() or not np.isfinite(end).all():
                    continue

                color_raw = entry.get("color", entry.get("colors", STRUCTURE_OVERLAY_COLOURS.line))
                if isinstance(color_raw, str):
                    qcolor = QColor(color_raw)
                    if not qcolor.isValid():
                        continue
                    color = tuple(float(value) for value in qcolor.getRgbF()[:3])
                else:
                    color_array = np.asarray(color_raw, dtype=float).reshape(-1)
                    if color_array.shape != (3,) or not np.isfinite(color_array).all():
                        continue
                    scale = 255.0 if float(np.max(color_array)) > 1.0 else 1.0
                    color = tuple(float(np.clip(value / scale, 0.0, 1.0)) for value in color_array)

                try:
                    width = float(entry.get("width", 5.0))
                except (TypeError, ValueError):
                    width = 5.0
                try:
                    alpha = float(entry.get("alpha", 0.9))
                except (TypeError, ValueError):
                    alpha = 0.9

                specs.append(
                    _ViewerLineOverlaySpec(
                        start=np.asarray(start, dtype=float),
                        end=np.asarray(end, dtype=float),
                        color=color,
                        width=max(1.0, width),
                        alpha=float(np.clip(alpha, 0.0, 1.0)),
                        arrow=bool(entry.get("arrow", False)),
                        on_top=bool(entry.get("on_top", False)),
                    )
                )

        self._line_overlay_specs = specs
        self._store_view()
        self._update_scene(self._try_update_pyvista_line_overlay)

    @_renders_once
    def set_hide_atoms_in_front_of_planes(self, hide: bool) -> None:
        """Hide atoms on the camera-facing side of all active slice planes."""

        normalized = bool(hide)
        if normalized == self._hide_atoms_in_front_of_planes:
            return
        self._hide_atoms_in_front_of_planes = normalized
        self._store_view()
        self._render()

    @_renders_once
    def set_atom_focus(self, images: Iterable[tuple[int, Sequence[int]]] | None) -> None:
        """Draw only ``images`` at full strength and ghost every other atom.

        Each image is ``(atom index, lattice translation)``: the atom drawn at its
        position moved by that whole number of cells, so a focused image may lie
        outside the cell and one atom may be focused at several images. Bonds join
        focused images only (across cells too), spin arrows and atom picking cover
        them only, and every atom whose own position is not focused is drawn faint,
        with no bond or arrow, and cannot be picked; a selected atom is highlighted
        at its focused images. No image ghosts every atom; ``None`` draws every atom
        as usual. The camera stays; loading a structure clears the focus.
        A geometry update of the same structure keeps it, moving every image with
        its atom.
        """

        focus: tuple[np.ndarray, np.ndarray] | None = None
        if images is not None:
            rows = [(int(index), tuple(int(value) for value in shift)) for index, shift in images]
            focus = (
                np.asarray([index for index, _shift in rows], dtype=int).reshape(-1),
                np.asarray([shift for _index, shift in rows], dtype=int).reshape(-1, 3),
            )
        current = self._atom_focus
        if (focus is None and current is None) or (
            focus is not None
            and current is not None
            and np.array_equal(focus[0], current[0])
            and np.array_equal(focus[1], current[1])
        ):
            return
        self._atom_focus = focus
        self._store_view()
        self._render()

    def atom_focus(self) -> list[tuple[int, tuple[int, int, int]]] | None:
        """The images ``set_atom_focus`` draws at full strength, or ``None`` with no focus."""

        if self._atom_focus is None:
            return None
        indexes, shifts = self._atom_focus
        return [
            (int(index), (int(shift[0]), int(shift[1]), int(shift[2])))
            for index, shift in zip(indexes, shifts, strict=True)
        ]

    @_renders_once
    def set_pyvista_light_direction(
        self,
        direction: np.ndarray | tuple[float, float, float] | list[float],
    ) -> None:
        self._pyvista_light_direction = _coerce_light_direction(direction)
        if hasattr(self._triad_canvas, "set_light_direction"):
            self._triad_canvas.set_light_direction(self._pyvista_light_direction)
        self._store_view()
        self._render()

    def _set_spin_visibility_default_from_data(self) -> None:
        if self._spins is not None and np.any(np.abs(self._spins) > 1e-10):
            self._show_spins.setChecked(True)
            return
        self._show_spins.setChecked(False)

    def select_atom(self, atom_index: int | None) -> None:
        """Highlight an atom without emitting a new selection signal."""
        self._set_selected_atoms([] if atom_index is None else [int(atom_index)], emit_signal=False)

    def select_atoms(self, atom_indexes: Iterable[int] | None) -> None:
        """Highlight zero or more atoms without emitting a new selection signal."""
        indexes = [] if atom_indexes is None else [int(value) for value in atom_indexes]
        self._set_selected_atoms(indexes, emit_signal=False)

    def selected_atom_indices(self) -> tuple[int, ...]:
        """Return currently selected atom indices."""
        return tuple(int(index) for index in self._selected_indexes)

    def _set_selected_atom(self, atom_index: int | None, *, emit_signal: bool) -> None:
        self._set_selected_atoms(
            [] if atom_index is None else [int(atom_index)], emit_signal=emit_signal
        )

    def _set_selected_atoms(self, atom_indexes: Iterable[int], *, emit_signal: bool) -> None:
        normalized: list[int] = []
        seen: set[int] = set()
        if self._atoms is not None:
            for raw_index in atom_indexes:
                index = int(raw_index)
                if index < 0 or index >= len(self._atoms) or index in seen:
                    continue
                seen.add(index)
                normalized.append(index)
        self._selected_indexes = normalized
        self._selected_index = None if not normalized else int(normalized[-1])
        self._update_selection_label()

        with self.batch_update():
            self._store_view()
            self._update_scene(self._try_update_pyvista_selection_overlay)

        if emit_signal:
            self.selected_atoms_changed.emit(list(self._selected_indexes))
            if self._selected_index is not None:
                self.atom_selected.emit(self._selected_index)

    def _species_label_for_atom(self, atom_index: int) -> str:
        if self._structure is not None and 0 <= atom_index < len(self._structure.species):
            label = str(self._structure.species[atom_index]).strip()
            if label:
                return label
        assert self._atoms is not None
        return str(self._atoms[atom_index].symbol)

    def _update_selection_label(self) -> None:
        if self._atoms is None or not self._selected_indexes:
            self._selection_label.setText("Selected atom: -")
            self._selection_label.setToolTip("")
            return
        if len(self._selected_indexes) == 1:
            selection_text = self._format_selection_text(self._selected_indexes[0])
            self._selection_label.setText(selection_text)
            self._selection_label.setToolTip(_plain_tooltip_text(selection_text))
            return
        entries = [
            f"#{index + 1} {self._species_label_for_atom(index)}"
            for index in self._selected_indexes[:4]
        ]
        suffix = (
            "" if len(self._selected_indexes) <= 4 else f" +{len(self._selected_indexes) - 4} more"
        )
        text = f"Selected atoms: {len(self._selected_indexes)} | " + ", ".join(entries) + suffix
        self._selection_label.setText(text)
        self._selection_label.setToolTip(_plain_tooltip_text(text))

    def _format_selection_text(self, atom_index: int) -> str:
        assert self._atoms is not None
        frac = self._atoms.get_scaled_positions(wrap=True)[atom_index]
        cart = self._atoms.get_positions()[atom_index]
        symbol = self._species_label_for_atom(atom_index)
        return (
            f"Selected atom: #{atom_index + 1} {symbol} | "
            f"f=({frac[0]:.4f}, {frac[1]:.4f}, {frac[2]:.4f}) | "
            f"r=({cart[0]:.3f}, {cart[1]:.3f}, {cart[2]:.3f}) Å"
        )

    def _to_atoms(self, structure: Structure) -> Atoms:
        lattice = np.asarray(structure.lattice_vectors, dtype=float)
        if lattice.shape != (3, 3):
            lattice = np.eye(3, dtype=float)
        pbc = structure.properties.get("pbc", [True, True, True])
        if not isinstance(pbc, Iterable):
            pbc = [True, True, True]
        symbols = _viewer_species_symbols(structure.species)
        return Atoms(
            symbols=symbols,
            scaled_positions=structure.fractional_positions,
            cell=lattice,
            pbc=[bool(value) for value in pbc],
        )

    def _extract_spins(self, structure: Structure | None) -> np.ndarray | None:
        return viewer_atomic_spins(structure)

    def _can_update_structure_geometry_in_place(self, structure: Structure) -> bool:
        if self._structure is None or self._atoms is None:
            return False
        if len(self._structure.species) != len(structure.species):
            return False
        if list(self._structure.species) != list(structure.species):
            return False
        current_lattice = np.asarray(self._structure.lattice_vectors, dtype=float)
        updated_lattice = np.asarray(structure.lattice_vectors, dtype=float)
        return (
            current_lattice.shape == (3, 3)
            and updated_lattice.shape == (3, 3)
            and np.allclose(current_lattice, updated_lattice)
        )

    def _redraw_preserving_view(self) -> None:
        with self.batch_update():
            self._store_view()
            self._update_scene(self._try_update_pyvista_visibility_overlay)
        self.view_state_changed.emit()

    def _reset_view(self) -> None:
        self._camera_state = _CameraState(*_DEFAULT_VIEW, _DEFAULT_VIEW_ROLL)
        self._axis.set_from_state(self._camera_state)
        if self._triad_axis is not None:
            self._triad_axis.set_from_state(self._camera_state)
        self._view = _DEFAULT_VIEW
        self._view_roll = _DEFAULT_VIEW_ROLL
        self._limits = None
        self._auto_fit = None
        self._pyvista_camera_snapshot = None
        self._render()
        self.view_state_changed.emit()

    def _set_named_view(self, axis_name: str) -> None:
        normalized_name = str(axis_name).strip().lower()
        if normalized_name == "x":
            normalized_name = "a"
        elif normalized_name == "y":
            normalized_name = "b"
        elif normalized_name == "z":
            normalized_name = "c"

        if self._atoms is None:
            if normalized_name == "a":
                self._camera_state = _CameraState(0.0, 0.0, 0.0)
            elif normalized_name == "b":
                self._camera_state = _CameraState(0.0, 90.0, 0.0)
            else:
                self._camera_state = _CameraState(90.0, -90.0, 0.0)
        else:
            cell = np.asarray(self._atoms.cell, dtype=float)
            if cell.shape != (3, 3):
                cell = np.eye(3, dtype=float)
            direction_map = {
                "a": cell[0],
                "b": cell[1],
                "c": cell[2],
            }
            fallback_up_map = {
                "a": (cell[2], cell[1], np.array([0.0, 0.0, 1.0], dtype=float)),
                "b": (cell[2], cell[0], np.array([0.0, 0.0, 1.0], dtype=float)),
                "c": (cell[0], cell[1], np.array([0.0, 1.0, 0.0], dtype=float)),
            }
            direction = np.asarray(direction_map.get(normalized_name, cell[2]), dtype=float)
            if float(np.linalg.norm(direction)) <= 1e-12:
                direction = np.array([0.0, 0.0, 1.0], dtype=float)
            up_hint = np.array([0.0, 0.0, 1.0], dtype=float)
            for candidate in fallback_up_map.get(normalized_name, ()):
                candidate_array = _normalized_vector(np.asarray(candidate, dtype=float), up_hint)
                if (
                    abs(float(np.dot(_normalized_vector(direction, direction), candidate_array)))
                    < 0.96
                ):
                    up_hint = candidate_array
                    break
            camera_direction = _normalized_vector(direction, np.array([0.0, 0.0, 1.0], dtype=float))
            self._camera_state = _camera_state_from_vectors(
                position=4.0 * camera_direction,
                focal_point=(0.0, 0.0, 0.0),
                view_up=up_hint,
            )
        self._axis.set_from_state(self._camera_state)
        if self._triad_axis is not None:
            self._triad_axis.set_from_state(self._camera_state)
        self._view = (self._camera_state.elev, self._camera_state.azim)
        self._view_roll = self._camera_state.roll
        self._pyvista_camera_snapshot = None
        self._render()
        self.view_state_changed.emit()

    def current_view_direction(self) -> tuple[float, float, float]:
        """Return the current camera viewing direction in Cartesian coordinates."""

        camera_position, focal_point, _view_up = _camera_vectors_from_state(self._camera_state)
        direction = np.asarray(focal_point, dtype=float) - np.asarray(camera_position, dtype=float)
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-12:
            return (0.0, 0.0, 1.0)
        normalized = direction / norm
        return (float(normalized[0]), float(normalized[1]), float(normalized[2]))

    def _apply_camera_state(self) -> None:
        self._view = (self._camera_state.elev, self._camera_state.azim)
        self._view_roll = self._camera_state.roll
        self._axis.set_from_state(self._camera_state)
        if self._triad_axis is not None:
            self._triad_axis.set_from_state(self._camera_state)
        self._draw_crystallographic_axes()

    def _store_view(self, *_args) -> None:
        previous_state = self._camera_state
        previous_limits = self._limits
        if self._axis.consume_dirty():
            self._camera_state = self._axis.state()
            self._view = (self._camera_state.elev, self._camera_state.azim)
            self._view_roll = self._camera_state.roll
            self._pyvista_camera_snapshot = None
            self._apply_pyvista_camera()
        else:
            self._capture_pyvista_camera_snapshot()
        self._apply_camera_state()
        if self._camera_state != previous_state or self._limits != previous_limits:
            self.view_state_changed.emit()

    def _scene_geometry(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self._atoms is not None
        positions = np.asarray(self._atoms.get_positions(), dtype=float)
        numbers = np.asarray(self._atoms.get_atomic_numbers(), dtype=int)
        symbols = np.asarray(self._atoms.get_chemical_symbols())
        colors, radii = _get_atom_style(numbers, symbols)
        color_overrides = _atom_color_overrides(self._structure, len(positions))
        if color_overrides is not None:
            override_mask = np.all(np.isfinite(color_overrides), axis=1)
            colors[override_mask] = color_overrides[override_mask]
        spin_tips = np.empty((0, 3), dtype=float)
        if (
            self._show_spins.isChecked()
            and self._spins is not None
            and len(self._spins) == len(positions)
        ):
            spin_tips = self._spin_extent_points(positions, radii, self._spins)
        extra_points = None
        if self._show_cell.isChecked():
            corners, _edges = _unit_cell_geometry(np.asarray(self._atoms.cell, dtype=float))
            extra_points = corners
        isosurface_vertices = [spec.vertices for spec in self._isosurface_specs if len(spec.faces)]
        if isosurface_vertices:
            isosurface_points = np.vstack(isosurface_vertices)
            extra_points = (
                isosurface_points
                if extra_points is None
                else np.vstack([extra_points, isosurface_points])
            )
        slice_points: list[np.ndarray] = []
        for spec in self._slice_specs:
            slice_points.append(
                np.column_stack(
                    [
                        spec.x_coordinates.reshape(-1),
                        spec.y_coordinates.reshape(-1),
                        spec.z_coordinates.reshape(-1),
                    ]
                )
            )
        if slice_points:
            overlay_points = np.vstack(slice_points)
            extra_points = (
                overlay_points
                if extra_points is None
                else np.vstack([extra_points, overlay_points])
            )
        if len(spin_tips):
            extra_points = (
                spin_tips if extra_points is None else np.vstack([extra_points, spin_tips])
            )
        if self._point_overlay_specs:
            overlay_points = np.vstack(
                [spec.positions for spec in self._point_overlay_specs if len(spec.positions)]
            )
            if len(overlay_points):
                extra_points = (
                    overlay_points
                    if extra_points is None
                    else np.vstack([extra_points, overlay_points])
                )
        if self._line_overlay_specs:
            overlay_points = np.vstack(
                [
                    np.vstack([spec.start.reshape(1, 3), spec.end.reshape(1, 3)])
                    for spec in self._line_overlay_specs
                ]
            )
            if len(overlay_points):
                extra_points = (
                    overlay_points
                    if extra_points is None
                    else np.vstack([extra_points, overlay_points])
                )
        if extra_points is None:
            extra_points = np.empty((0, 3), dtype=float)
        return positions, numbers, symbols, colors, radii, extra_points

    def _camera_view_direction(self) -> np.ndarray:
        elev = math.radians(float(self._camera_state.elev))
        azim = math.radians(float(self._camera_state.azim))
        direction = np.array(
            [
                math.cos(elev) * math.cos(azim),
                math.cos(elev) * math.sin(azim),
                math.sin(elev),
            ],
            dtype=float,
        )
        return _normalized_vector(direction, np.array([1.0, 1.0, 0.6], dtype=float))

    def _hidden_atom_indexes_for_slices(self, positions: np.ndarray) -> np.ndarray:
        if not self._hide_atoms_in_front_of_planes or not self._slice_specs or len(positions) == 0:
            return np.zeros((len(positions),), dtype=bool)
        view_direction = self._camera_view_direction()
        hidden_mask = np.ones((len(positions),), dtype=bool)
        for spec in self._slice_specs:
            camera_sign = float(np.dot(view_direction, spec.normal))
            if abs(camera_sign) <= 1e-12:
                hidden_mask &= False
                continue
            distances = np.asarray(
                (positions - spec.anchor.reshape(1, 3)) @ spec.normal.reshape(3, 1), dtype=float
            ).reshape(-1)
            hidden_mask &= (distances * camera_sign) > 1e-6
        return hidden_mask

    def _visible_atom_indices(self, positions: np.ndarray) -> np.ndarray:
        if len(positions) == 0:
            return np.empty((0,), dtype=int)
        return np.flatnonzero(~self._hidden_atom_indexes_for_slices(positions))

    def _visible_atom_mask(self, positions: np.ndarray) -> np.ndarray:
        if len(positions) == 0:
            return np.zeros((0,), dtype=bool)
        return ~self._hidden_atom_indexes_for_slices(positions)

    def _focus_rows(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The focused images whose atoms exist and show: atom indexes and translations."""

        assert self._atom_focus is not None and self._atoms is not None
        indexes, shifts = self._atom_focus
        in_range = (indexes >= 0) & (indexes < len(positions))
        indexes, shifts = indexes[in_range], shifts[in_range]
        if not len(indexes):
            return indexes, shifts
        # Slice planes judge each image where it is drawn.
        drawn = positions[indexes] + shifts @ np.asarray(self._atoms.cell, dtype=float)
        shown = ~self._hidden_atom_indexes_for_slices(drawn)
        return indexes[shown], shifts[shown]

    def _drawn_atom_rows(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The atom index of each atom drawn at full strength, and where it is drawn.

        Without a focus these are the atoms slice planes leave showing, where they
        are; with one, the focused images, each moved by its lattice translation.
        """

        if self._atom_focus is None:
            indices = self._visible_atom_indices(positions)
            return indices, positions[indices]
        indexes, shifts = self._focus_rows(positions)
        assert self._atoms is not None
        cell = np.asarray(self._atoms.cell, dtype=float)
        return indexes, positions[indexes] + shifts @ cell

    def _ghost_atom_indices(self, positions: np.ndarray) -> np.ndarray:
        """The atoms a focus draws faint: those showing whose own position is not focused."""

        if self._atom_focus is None or len(positions) == 0:
            return np.empty((0,), dtype=int)
        ghosts = self._visible_atom_mask(positions).copy()
        indexes, shifts = self._focus_rows(positions)
        ghosts[indexes[np.all(shifts == 0, axis=1)]] = False
        return np.flatnonzero(ghosts)

    def _drawn_spin_values(self, drawn_indices: np.ndarray) -> np.ndarray | None:
        """The spins of the atoms drawn at full strength, one row per drawn atom."""

        if self._spins is None or self._atoms is None:
            return None
        spin_values = np.asarray(self._spins, dtype=float)
        if len(spin_values) != len(self._atoms):
            return None
        return spin_values[drawn_indices]

    def _selection_modifier_active(self, event=None) -> bool:
        key = ""
        if event is not None:
            key = str(getattr(event, "key", "") or "")
            mouse_event = getattr(event, "mouseevent", None)
            if mouse_event is not None:
                key = str(getattr(mouse_event, "key", "") or key)
        modifiers = QApplication.keyboardModifiers()
        return (
            ("shift" in key.lower())
            or self._native_selection_modifier
            or bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        )

    def _pyvista_selection_modifier_active(self) -> bool:
        if self._native_selection_modifier:
            return True
        if bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier):
            return True
        plotter = getattr(getattr(self, "_canvas", None), "plotter", None)
        iren = getattr(plotter, "iren", None)
        interactor = getattr(iren, "interactor", None)
        if interactor is None:
            return False
        try:
            return bool(interactor.GetShiftKey())
        except Exception:  # noqa: BLE001
            return False

    def _apply_pick_selection(self, atom_index: int, *, event=None) -> None:
        additive = self._selection_modifier_active(event) or self._latched_selection_modifier
        if additive and atom_index in self._selected_indexes:
            self._set_selected_atoms(
                [index for index in self._selected_indexes if index != atom_index], emit_signal=True
            )
            return
        if additive:
            self._set_selected_atoms(
                list(self._selected_indexes) + [int(atom_index)], emit_signal=True
            )
            return
        self._set_selected_atoms([int(atom_index)], emit_signal=True)

    def _spin_extent_points(
        self, positions: np.ndarray, radii: np.ndarray, spins: np.ndarray
    ) -> np.ndarray:
        layout = _spin_arrow_layout(positions, radii, spins)
        return np.vstack([layout.tips, layout.tails])

    @contextmanager
    def batch_update(self) -> Iterator[None]:
        """Group several viewer changes so the scene renders once, at the end.

        Inside the block every setter records its state but defers drawing; leaving
        the outermost block rebuilds the scene once if any change needed a rebuild,
        otherwise redraws once if any change updated actors in place. Blocks nest.
        """

        self._batch_depth += 1
        try:
            yield
        except BaseException:
            self._batch_depth -= 1
            if self._batch_depth == 0:
                # Draw what was recorded, but never let a render failure on the
                # half-applied state hide the caller's exception.
                try:
                    self._flush_batched_render()
                except Exception:  # noqa: BLE001
                    _LOGGER.debug("Deferred viewer render failed", exc_info=True)
            raise
        else:
            self._batch_depth -= 1
            if self._batch_depth == 0:
                self._flush_batched_render()

    def _flush_batched_render(self) -> None:
        if (
            not self._shutting_down
            and not self._defers_drawing()
            and self._style_signature != _viewer_style_signature()
        ):
            # The theme changed while the viewer was hidden: refreshing it
            # rebuilds the scene, which draws every other pending change too.
            self.refresh_theme()
            return
        render_pending = self._render_pending
        draw_pending = self._draw_pending
        triad_draw_pending = self._triad_draw_pending
        self._render_pending = False
        self._draw_pending = False
        self._triad_draw_pending = False
        if self._shutting_down:
            return
        if render_pending:
            self._render()
            return
        if draw_pending:
            self._draw_canvas()
        if triad_draw_pending:
            # Re-reads the camera, which a hidden viewer left untouched.
            self._draw_crystallographic_axes()

    def _render(self) -> None:
        """Rebuild and draw the whole scene, or defer it to the end of a batch or to show.

        A hidden viewer only marks its scene stale; ``showEvent`` rebuilds it once.
        """

        if self._shutting_down:
            return
        if self._defers_drawing():
            self._render_pending = True
            return
        # The rebuild draws every change, including any deferred in-place one.
        self._render_pending = False
        self._draw_pending = False
        self._triad_draw_pending = False
        self._render_pyvista()
        self._draw_crystallographic_axes()

    def _update_scene(self, update_in_place: Callable[[], bool]) -> None:
        """Apply a change through ``update_in_place`` when it can, else rebuild the scene.

        A rebuild already pending in a batch draws the change too, so the in-place
        update is skipped rather than built and then thrown away.
        """

        if self._render_deferred():
            return
        if update_in_place():
            return
        self._render()

    def _render_deferred(self) -> bool:
        """Whether a scene rebuild is waiting for the current batch to end or for show."""

        return bool(self._render_pending and self._defers_drawing())

    def _draw_canvas(self) -> None:
        """Draw in-place actor changes, or defer the draw to the end of a batch or to show."""

        if self._defers_drawing():
            self._draw_pending = True
            return
        self._canvas.draw_idle()

    def _draw_triad(self) -> None:
        if self._defers_drawing():
            self._triad_draw_pending = True
            return
        self._triad_canvas.draw_idle()

    def _render_pyvista(self) -> None:
        if self._shutting_down:
            return
        plotter = getattr(self._canvas, "plotter", None)
        if plotter is None or any(
            not callable(getattr(plotter, attribute, None))
            for attribute in ("clear", "enable_parallel_projection", "add_mesh")
        ):
            return
        pv, _qt_interactor = _pyvista_modules()
        assert pv is not None
        self._pyvista_atom_actor = None
        self._pyvista_ghost_actor = None
        self._pyvista_ghost_indices = np.empty((0,), dtype=int)
        self._pyvista_isosurface_actor = None
        self._pyvista_isosurface_actors = []
        self._pyvista_slice_actors = []
        self._pyvista_point_overlay_actors = []
        self._pyvista_drawn_point_overlay_specs = []
        self._pyvista_point_overlay_resolution = None
        self._pyvista_line_overlay_actors = []
        self._pyvista_selection_actor = None
        self._pyvista_pick_actor = None
        self._pyvista_bond_actors = []
        self._pyvista_spin_actors = []
        self._pyvista_drawn_spins = None
        self._pyvista_on_top_actors = []
        if self._pyvista_on_top_renderer is not None:
            self._pyvista_on_top_renderer.RemoveAllViewProps()
        plotter.clear()
        _configure_transparent_pyvista_background(plotter)
        plotter.enable_parallel_projection()

        if self._atoms is None or len(self._atoms) == 0:
            self._configure_pyvista_lighting(plotter, pv)
            if self._empty_message:
                plotter.add_text(
                    self._empty_message,
                    position="upper_left",
                    font_size=12,
                    color=_viewer_style().text_primary,
                    render=False,
                )
            self._pyvista_last_camera_signature = None
            self._canvas.draw_idle()
            return

        positions, _numbers, _symbols, colors, radii, extra_points = self._scene_geometry()
        scene_center = np.mean(positions, axis=0) if len(positions) else np.zeros(3, dtype=float)
        self._configure_pyvista_lighting(plotter, pv, focal_point=scene_center)
        self._pyvista_all_atom_positions = positions.copy()
        self._pyvista_all_atom_radii = radii.copy()
        self._pyvista_all_atom_colors = colors.copy()
        visible_mask = self._visible_atom_mask(positions)
        visible_indices, draw_positions = self._drawn_atom_rows(positions)
        visible_spins = self._drawn_spin_values(visible_indices)
        self._pyvista_atom_lookup_indices = visible_indices.copy()
        draw_radii = radii[visible_indices]
        draw_colors = colors[visible_indices]
        self._pyvista_atom_positions = draw_positions.copy()
        self._pyvista_atom_radii = draw_radii.copy()
        self._pyvista_atom_colors = draw_colors.copy()
        self._pyvista_ghost_actor = self._draw_pyvista_ghost_atoms(
            plotter, pv, positions, colors, radii
        )
        if len(draw_positions) == 0:
            # No atom at full strength (slice planes hide them all, or a focus keeps
            # none): the cell and the overlays still show.
            if self._show_cell.isChecked():
                self._draw_pyvista_unit_cell(plotter, pv)
            if self._isosurface_specs:
                self._draw_pyvista_isosurfaces(plotter, pv)
            if self._slice_specs:
                self._draw_pyvista_slices(plotter, pv)
            if self._point_overlay_specs:
                self._draw_pyvista_point_overlays(plotter, pv)
            if self._line_overlay_specs:
                self._draw_pyvista_line_overlays(plotter, pv)
            if self._selected_indexes:
                self._draw_pyvista_selection(plotter, pv, positions, radii)
            if self._limits is None:
                self._limits = _compute_limits(
                    positions, atom_radii=radii, extra_points=extra_points, margin=0.1
                )
            self._apply_pyvista_camera()
            self._canvas.draw_idle()
            return
        atom_alpha = 0.5 if self._show_spins.isChecked() and self._spins is not None else 1.0
        atom_glyphs = _build_pyvista_atom_glyph_mesh(
            pv,
            positions=draw_positions,
            radii=draw_radii,
            colors=draw_colors,
            resolution=_sphere_resolution(len(draw_positions)),
        )
        self._pyvista_atom_actor = plotter.add_mesh(
            atom_glyphs,
            scalars="atom_rgb",
            rgb=True,
            opacity=float(atom_alpha),
            smooth_shading=True,
            ambient=0.74,
            diffuse=0.22,
            specular=0.0,
            specular_power=1.0,
            pbr=False,
            render=False,
        )

        pick_points = pv.PolyData(draw_positions)
        pick_points["pick_radius"] = np.maximum(1.8 * draw_radii, 0.45)
        self._pyvista_pick_actor = plotter.add_mesh(
            pick_points,
            color="black",
            opacity=0.01,
            point_size=float(max(16.0, np.max(np.maximum(32.0 * draw_radii, 18.0)))),
            render_points_as_spheres=True,
            pickable=True,
            name="atom-pick-points",
            render=False,
        )

        if self._show_bonds.isChecked():
            bond_alpha = _bond_alpha(atom_alpha)
            self._pyvista_bond_actors = self._draw_pyvista_bonds(
                plotter,
                pv,
                positions,
                colors,
                radii,
                visible_mask=visible_mask,
                alpha=bond_alpha,
            )

        if self._show_spins.isChecked() and visible_spins is not None:
            self._pyvista_spin_actors = self._draw_pyvista_spins(
                plotter, pv, draw_positions, draw_radii, visible_spins
            )

        if self._show_cell.isChecked():
            self._draw_pyvista_unit_cell(plotter, pv)
        if self._isosurface_specs:
            self._draw_pyvista_isosurfaces(plotter, pv)
        if self._slice_specs:
            self._draw_pyvista_slices(plotter, pv)
        if self._point_overlay_specs:
            self._draw_pyvista_point_overlays(plotter, pv)
        if self._line_overlay_specs:
            self._draw_pyvista_line_overlays(plotter, pv)
        if self._selected_indexes:
            self._draw_pyvista_selection(plotter, pv, positions, radii)

        if self._limits is None:
            self._limits = _compute_limits(
                positions, atom_radii=radii, extra_points=extra_points, margin=0.1
            )
        self._apply_pyvista_camera()
        self._canvas.draw_idle()

    def _current_pyvista_camera_snapshot(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
        if self._backend_name != "pyvista" or self._shutting_down:
            return None
        if self._render_deferred():
            # The live camera still shows the scene before this batch; the deferred
            # rebuild shows this one (None until it fits a new structure).
            return self._pyvista_camera_snapshot
        camera = getattr(getattr(self._canvas, "plotter", None), "camera", None)
        if camera is None:
            return None
        return (
            np.asarray(camera.position, dtype=float),
            np.asarray(camera.focal_point, dtype=float),
            np.asarray(camera.up, dtype=float),
            float(camera.parallel_scale),
        )

    def _capture_pyvista_camera_snapshot(self) -> None:
        if self._backend_name != "pyvista" or self._shutting_down:
            return
        snapshot = self._current_pyvista_camera_snapshot()
        if snapshot is None:
            return
        self._pyvista_camera_snapshot = snapshot

    def _apply_pyvista_camera(self) -> None:
        if self._backend_name != "pyvista" or self._limits is None or self._shutting_down:
            return
        plotter = self._canvas.plotter
        if plotter is None:
            # Not shown yet: the first render fits the camera from the stored state.
            return
        if self._pyvista_camera_snapshot is not None:
            position, focal_point, up, parallel_scale = self._pyvista_camera_snapshot
            plotter.camera.position = tuple(float(value) for value in position)
            plotter.camera.focal_point = tuple(float(value) for value in focal_point)
            plotter.camera.up = tuple(float(value) for value in up)
            self._configure_pyvista_lighting(
                plotter, _pyvista_modules()[0], focal_point=focal_point
            )
            # After the lighting, whose parallel projection resets the scale: a zoom
            # the user made survives the rebuild.
            plotter.camera.parallel_scale = float(parallel_scale)
            plotter.reset_camera_clipping_range()
            self._pyvista_last_camera_signature = self._pyvista_camera_signature()
            self._axis.set_from_state(self._camera_state)
            return
        xlim, ylim, zlim = self._limits
        center = np.array(
            [0.5 * (xlim[0] + xlim[1]), 0.5 * (ylim[0] + ylim[1]), 0.5 * (zlim[0] + zlim[1])],
            dtype=float,
        )
        spans = np.array([xlim[1] - xlim[0], ylim[1] - ylim[0], zlim[1] - zlim[0]], dtype=float)
        distance = float(max(np.max(spans) * _FIT_DISTANCE_PER_SPAN, 1.0))
        elev = math.radians(float(self._camera_state.elev))
        azim = math.radians(float(self._camera_state.azim))
        view_direction = np.array(
            [
                math.cos(elev) * math.cos(azim),
                math.cos(elev) * math.sin(azim),
                math.sin(elev),
            ],
            dtype=float,
        )
        position = center + distance * view_direction
        reference_up = np.array([0.0, 0.0, 1.0], dtype=float)
        if abs(float(np.dot(view_direction, reference_up))) > 0.96:
            reference_up = np.array([0.0, 1.0, 0.0], dtype=float)
        right = _normalized_vector(
            np.cross(view_direction, reference_up), np.array([1.0, 0.0, 0.0], dtype=float)
        )
        up = _normalized_vector(
            np.cross(right, view_direction), np.array([0.0, 0.0, 1.0], dtype=float)
        )
        if abs(float(self._camera_state.roll)) > 1e-12:
            angle = math.radians(float(self._camera_state.roll))
            up = (
                up * math.cos(angle)
                + np.cross(view_direction, up) * math.sin(angle)
                + view_direction * np.dot(view_direction, up) * (1.0 - math.cos(angle))
            )
        plotter.camera.position = tuple(float(value) for value in position)
        plotter.camera.focal_point = tuple(float(value) for value in center)
        plotter.camera.up = tuple(float(value) for value in up)
        self._configure_pyvista_lighting(plotter, _pyvista_modules()[0], focal_point=center)
        # After the lighting, whose parallel projection resets the scale from the distance.
        plotter.camera.parallel_scale = float(
            distance * math.sin(math.radians(_VIEW_ANGLE_DEG / 2.0))
        )
        plotter.reset_camera_clipping_range()
        self._capture_pyvista_camera_snapshot()
        self._pyvista_last_camera_signature = self._pyvista_camera_signature()
        self._axis.set_from_state(self._camera_state)

    def _configure_pyvista_lighting(
        self,
        plotter,
        pv,
        *,
        focal_point: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        """Light the scene, keeping the zoom of a camera already in parallel projection.

        Turning parallel projection on sets the scale from the camera distance,
        which would drop a zoom the user made.
        """

        camera = getattr(plotter, "camera", None)
        kept_scale = (
            float(camera.parallel_scale)
            if camera is not None and bool(getattr(camera, "parallel_projection", False))
            else None
        )
        _configure_pyvista_vesta_style(
            plotter,
            pv,
            light_direction=self._pyvista_light_direction,
            focal_point=focal_point,
        )
        if kept_scale is not None:
            camera.parallel_scale = kept_scale

    def _pyvista_camera_signature(self) -> tuple[float, ...] | None:
        if self._backend_name != "pyvista":
            return None
        camera = getattr(getattr(self._canvas, "plotter", None), "camera", None)
        if camera is None:
            return None
        values = (
            *[float(value) for value in camera.position],
            *[float(value) for value in camera.focal_point],
            *[float(value) for value in camera.up],
            float(camera.parallel_scale),
        )
        return tuple(round(value, 6) for value in values)

    def _poll_pyvista_camera(self) -> None:
        if self._backend_name != "pyvista" or self._atoms is None or self._shutting_down:
            return
        if self._render_deferred():
            # The live camera belongs to the scene the pending rebuild replaces.
            return
        signature = self._pyvista_camera_signature()
        if signature is None or signature == self._pyvista_last_camera_signature:
            return
        camera = self._canvas.plotter.camera
        self._camera_state = _camera_state_from_vectors(
            camera.position, camera.focal_point, camera.up
        )
        self._capture_pyvista_camera_snapshot()
        self._pyvista_last_camera_signature = signature
        # Moved by hand: a held fit no longer follows the canvas.
        self._auto_fit = None
        self._view = (self._camera_state.elev, self._camera_state.azim)
        self._view_roll = self._camera_state.roll
        self._axis.set_from_state(self._camera_state)
        self._draw_crystallographic_axes()
        self.view_state_changed.emit()

    def _pyvista_event_position(self) -> tuple[int, int] | None:
        plotter = getattr(getattr(self, "_canvas", None), "plotter", None)
        iren = getattr(plotter, "iren", None)
        if iren is None:
            return None
        get_event_position = getattr(iren, "get_event_position", None)
        if callable(get_event_position):
            try:
                position = get_event_position()
            except Exception:  # noqa: BLE001
                position = None
        else:
            interactor = getattr(iren, "interactor", None)
            if interactor is None:
                return None
            try:
                position = interactor.GetEventPosition()
            except Exception:  # noqa: BLE001
                position = None
        if not isinstance(position, tuple) or len(position) != 2:
            return None
        return (int(position[0]), int(position[1]))

    def _pyvista_pick_point_at_event_position(self) -> np.ndarray | None:
        plotter = getattr(getattr(self, "_canvas", None), "plotter", None)
        iren = getattr(plotter, "iren", None)
        position = self._pyvista_event_position()
        if plotter is None or iren is None or position is None:
            return None
        get_poked_renderer = getattr(iren, "get_poked_renderer", None)
        if not callable(get_poked_renderer):
            return None
        try:
            renderer = get_poked_renderer()
        except Exception:  # noqa: BLE001
            return None
        picker = getattr(iren, "picker", None)
        if renderer is None or picker is None:
            return None
        try:
            picked = picker.Pick(position[0], position[1], 0, renderer)
        except Exception:  # noqa: BLE001
            return None
        if int(picked) == 0:
            return None
        try:
            coordinates = np.asarray(picker.GetPickPosition(), dtype=float)
        except Exception:  # noqa: BLE001
            return None
        if coordinates.shape != (3,) or np.any(np.isnan(coordinates)):
            return None
        return coordinates

    def _on_pyvista_left_button_press(self, _obj=None, _event=None) -> None:
        if self._shutting_down:
            return
        self._pyvista_left_press_position = self._pyvista_event_position()
        self._pyvista_left_press_modifier = self._pyvista_selection_modifier_active()
        self._pyvista_left_press_camera_signature = self._pyvista_camera_signature()
        self._latched_selection_modifier = self._pyvista_left_press_modifier

    def _on_pyvista_left_button_release(self, _obj=None, _event=None) -> None:
        if self._shutting_down:
            return
        press_position = self._pyvista_left_press_position
        press_modifier = bool(self._pyvista_left_press_modifier)
        press_signature = self._pyvista_left_press_camera_signature
        release_position = self._pyvista_event_position()
        release_signature = self._pyvista_camera_signature()

        self._pyvista_left_press_position = None
        self._pyvista_left_press_modifier = False
        self._pyvista_left_press_camera_signature = None

        if press_position is None or release_position is None:
            return
        delta_x = release_position[0] - press_position[0]
        delta_y = release_position[1] - press_position[1]
        moved_too_far = (delta_x * delta_x + delta_y * delta_y) > 25
        camera_changed = (
            press_signature is not None
            and release_signature is not None
            and release_signature != press_signature
        )
        if moved_too_far or camera_changed:
            return

        self._latched_selection_modifier = press_modifier
        picked_point = self._pyvista_pick_point_at_event_position()
        if self._on_pyvista_point_picked(picked_point, additive=press_modifier):
            return
        if self._selected_indexes and not press_modifier:
            self._set_selected_atoms([], emit_signal=True)

    def _on_pyvista_point_picked(self, point, *, additive: bool | None = None) -> bool:
        if self._shutting_down:
            return False
        if point is None:
            return False
        coordinates = np.asarray(point, dtype=float)
        if (
            coordinates.shape != (3,)
            or self._pyvista_atom_positions.size == 0
            or np.any(np.isnan(coordinates))
        ):
            return False
        distances = np.linalg.norm(self._pyvista_atom_positions - coordinates.reshape(1, 3), axis=1)
        index = int(np.argmin(distances))
        tolerance = max(0.45, 1.35 * float(self._pyvista_atom_radii[index]))
        if float(distances[index]) <= tolerance:
            self._latched_selection_modifier = (
                self._pyvista_selection_modifier_active() if additive is None else bool(additive)
            )
            mapped_index = index
            if 0 <= index < len(self._pyvista_atom_lookup_indices):
                mapped_index = int(self._pyvista_atom_lookup_indices[index])
            self._apply_pick_selection(mapped_index)
            return True
        return False

    def _draw_pyvista_unit_cell(self, plotter, pv) -> None:
        assert self._atoms is not None
        outline = _build_pyvista_unit_cell_mesh(pv, np.asarray(self._atoms.cell, dtype=float))
        plotter.add_mesh(
            outline,
            color=_viewer_style().unit_cell,
            line_width=2.0,
            opacity=0.62,
            name="unit-cell-outline",
            render=False,
        )

    def _draw_pyvista_isosurfaces(self, plotter, pv) -> None:
        self._pyvista_isosurface_actors = []
        self._pyvista_isosurface_actor = None
        for index, spec in enumerate(self._isosurface_specs):
            if len(spec.faces) == 0:
                continue
            mesh = self._build_pyvista_isosurface_mesh(pv, vertices=spec.vertices, faces=spec.faces)
            actor = plotter.add_mesh(
                mesh,
                color=spec.color,
                opacity=float(spec.alpha),
                smooth_shading=False,
                name=f"isosurface-overlay-{index}",
                render=False,
            )
            self._pyvista_isosurface_actors.append(actor)
            if self._pyvista_isosurface_actor is None:
                self._pyvista_isosurface_actor = actor

    def _draw_pyvista_slices(self, plotter, pv) -> None:
        self._pyvista_slice_actors = []
        for index, spec in enumerate(self._slice_specs):
            mesh = pv.StructuredGrid(spec.x_coordinates, spec.y_coordinates, spec.z_coordinates)
            mesh["slice_value"] = np.asarray(spec.values, dtype=float).reshape(-1, order="F")
            actor = plotter.add_mesh(
                mesh,
                scalars="slice_value",
                cmap=spec.cmap,
                clim=spec.color_limits,
                opacity=float(spec.alpha),
                lighting=False,
                show_scalar_bar=False,
                name=f"slice-overlay-{index}",
                render=False,
            )
            self._pyvista_slice_actors.append(actor)

    def _point_overlay_sphere_resolution(self) -> int:
        """Segments round every sphere point overlay: as fine as the drawn atoms, or
        coarser when the sphere overlays together have more points than there are atoms."""

        overlay_points = sum(
            len(spec.positions) for spec in self._point_overlay_specs if spec.shape == "sphere"
        )
        return _sphere_resolution(max(len(self._pyvista_atom_positions), overlay_points))

    def _draw_pyvista_point_overlays(self, plotter, pv) -> None:
        self._pyvista_point_overlay_actors = []
        self._pyvista_drawn_point_overlay_specs = []
        resolution = self._point_overlay_sphere_resolution()
        self._pyvista_point_overlay_resolution = resolution
        for index, spec in enumerate(self._point_overlay_specs):
            if len(spec.positions) == 0:
                continue
            if spec.shape == "diamond":
                glyphs = _build_pyvista_diamond_glyph_mesh(
                    pv,
                    positions=spec.positions,
                    radii=spec.radii,
                    colors=spec.colors,
                )
            else:
                glyphs = _build_pyvista_atom_glyph_mesh(
                    pv,
                    positions=spec.positions,
                    radii=spec.radii,
                    colors=spec.colors,
                    resolution=resolution,
                )
            actor = plotter.add_mesh(
                glyphs,
                scalars="atom_rgb",
                rgb=True,
                opacity=float(spec.alpha),
                smooth_shading=spec.shape != "diamond",
                ambient=0.72,
                diffuse=0.2,
                specular=0.0,
                specular_power=1.0,
                pbr=False,
                render=False,
                name=f"point-overlay-{index}",
            )
            if spec.on_top:
                self._raise_pyvista_actor(plotter, actor)
            self._pyvista_point_overlay_actors.append(actor)
            self._pyvista_drawn_point_overlay_specs.append(spec)

    def _draw_pyvista_line_overlays(self, plotter, pv) -> None:
        self._pyvista_line_overlay_actors = []
        grouped: dict[
            tuple[tuple[float, float, float], float, float, bool, bool],
            list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]],
        ] = {}
        for spec in self._line_overlay_specs:
            start = np.asarray(spec.start, dtype=float)
            end = np.asarray(spec.end, dtype=float)
            direction = end - start
            length = float(np.linalg.norm(direction))
            if length <= 1e-10:
                continue
            unit = direction / length
            color = tuple(float(value) for value in spec.color)
            width = float(spec.width)
            alpha = float(spec.alpha)
            arrow = bool(spec.arrow)

            if arrow:
                head_length = min(max(length * 0.18, 0.18), length * 0.45)
                shaft_end = end - unit * (0.68 * head_length)
                cone_center = end - unit * (0.5 * head_length)
            else:
                head_length = 0.0
                shaft_end = end
                cone_center = end

            grouped.setdefault((color, width, alpha, arrow, bool(spec.on_top)), []).append(
                (start, shaft_end, cone_center, float(head_length), unit)
            )

        for group_index, ((color, width, alpha, arrow, on_top), segments) in enumerate(
            grouped.items()
        ):
            starts = np.asarray([segment[0] for segment in segments], dtype=float)
            shaft_ends = np.asarray([segment[1] for segment in segments], dtype=float)
            line_mesh = _build_pyvista_line_segments_mesh(pv, starts, shaft_ends)
            if line_mesh is None:
                continue
            line_actor = plotter.add_mesh(
                line_mesh,
                color=color,
                opacity=alpha,
                line_width=width,
                render_lines_as_tubes=True,
                smooth_shading=True,
                name=f"line-overlay-{group_index}",
                render=False,
            )
            if on_top:
                self._raise_pyvista_actor(plotter, line_actor)
            self._pyvista_line_overlay_actors.append(line_actor)

            if not arrow:
                continue

            cone_centers = np.asarray([segment[2] for segment in segments], dtype=float)
            cone_heights = np.asarray([segment[3] for segment in segments], dtype=float)
            cone_directions = np.asarray([segment[4] for segment in segments], dtype=float)
            cone_mesh = _build_pyvista_arrow_cones_mesh(
                pv,
                centers=cone_centers,
                directions=cone_directions,
                heights=cone_heights,
                radius=max(0.06, 0.02 * width),
            )
            if cone_mesh is None:
                continue
            cone_actor = plotter.add_mesh(
                cone_mesh,
                color=color,
                opacity=alpha,
                smooth_shading=True,
                ambient=0.6,
                diffuse=0.28,
                specular=0.0,
                name=f"line-overlay-arrow-{group_index}",
                render=False,
            )
            if on_top:
                self._raise_pyvista_actor(plotter, cone_actor)
            self._pyvista_line_overlay_actors.append(cone_actor)

    def _build_pyvista_isosurface_mesh(self, pv, *, vertices: np.ndarray, faces: np.ndarray):
        faces = np.hstack(
            [
                np.full((len(faces), 1), 3, dtype=np.int64),
                np.asarray(faces, dtype=np.int64),
            ]
        ).ravel()
        return pv.PolyData(np.asarray(vertices, dtype=float), faces)

    def _remove_pyvista_isosurface_overlay(self) -> bool:
        if self._backend_name != "pyvista":
            return False
        plotter = getattr(self._canvas, "plotter", None)
        if plotter is None:
            return False

        removed = False
        actors = list(self._pyvista_isosurface_actors)
        if (
            self._pyvista_isosurface_actor is not None
            and self._pyvista_isosurface_actor not in actors
        ):
            actors.append(self._pyvista_isosurface_actor)
        for actor in actors:
            try:
                plotter.remove_actor(actor, render=False)
                removed = True
            except Exception:  # noqa: BLE001
                continue
        self._pyvista_isosurface_actors = []
        self._pyvista_isosurface_actor = None
        return removed

    def _try_update_pyvista_isosurface_overlay(self) -> bool:
        if (
            self._backend_name != "pyvista"
            or self._shutting_down
            or self._atoms is None
            or len(self._atoms) == 0
        ):
            return False

        plotter = getattr(self._canvas, "plotter", None)
        if plotter is None:
            return False

        pv, _qt_interactor = _pyvista_modules()
        if pv is None:
            return False

        has_overlay = any(len(spec.faces) > 0 for spec in self._isosurface_specs)
        if not has_overlay:
            if not self._remove_pyvista_isosurface_overlay():
                return False
            self._draw_canvas()
            return True

        self._remove_pyvista_isosurface_overlay()
        self._pyvista_isosurface_actors = []
        self._pyvista_isosurface_actor = None
        for index, spec in enumerate(self._isosurface_specs):
            if len(spec.faces) == 0:
                continue
            mesh = self._build_pyvista_isosurface_mesh(pv, vertices=spec.vertices, faces=spec.faces)
            actor = plotter.add_mesh(
                mesh,
                color=spec.color,
                opacity=float(spec.alpha),
                smooth_shading=False,
                name=f"isosurface-overlay-{index}",
                render=False,
            )
            self._pyvista_isosurface_actors.append(actor)
            if self._pyvista_isosurface_actor is None:
                self._pyvista_isosurface_actor = actor
        self._draw_canvas()
        return True

    def _remove_pyvista_slice_overlay(self) -> bool:
        removed = self._remove_pyvista_actor_group(self._pyvista_slice_actors)
        self._pyvista_slice_actors = []
        return removed

    def _try_update_pyvista_slice_overlay(self) -> bool:
        if (
            self._backend_name != "pyvista"
            or self._shutting_down
            or self._hide_atoms_in_front_of_planes
        ):
            return False

        plotter = getattr(self._canvas, "plotter", None)
        if plotter is None:
            return False

        has_overlay = bool(self._slice_specs)
        if not has_overlay:
            removed = self._remove_pyvista_slice_overlay()
            if removed or not self._slice_specs:
                self._draw_canvas()
                return True
            return False

        pv, _qt_interactor = _pyvista_modules()
        if pv is None:
            return False

        self._remove_pyvista_slice_overlay()
        self._draw_pyvista_slices(plotter, pv)
        self._draw_canvas()
        return True

    def _remove_pyvista_point_overlay(self) -> bool:
        removed = self._remove_pyvista_actor_group(self._pyvista_point_overlay_actors)
        self._pyvista_point_overlay_actors = []
        self._pyvista_drawn_point_overlay_specs = []
        self._pyvista_point_overlay_resolution = None
        return removed

    def _remove_pyvista_line_overlay(self) -> bool:
        removed = self._remove_pyvista_actor_group(self._pyvista_line_overlay_actors)
        self._pyvista_line_overlay_actors = []
        return removed

    def _remove_pyvista_pick_actor(self) -> bool:
        if self._backend_name != "pyvista":
            return False
        plotter = getattr(self._canvas, "plotter", None)
        actor = getattr(self, "_pyvista_pick_actor", None)
        if plotter is None or actor is None:
            return False
        try:
            plotter.remove_actor(actor, render=False)
        except Exception:  # noqa: BLE001
            return False
        self._pyvista_pick_actor = None
        return True

    def _try_move_pyvista_point_overlays(self) -> bool:
        """Translate already-drawn point-overlay glyph meshes in place when only positions changed."""

        active_specs = [spec for spec in self._point_overlay_specs if len(spec.positions) > 0]
        if not active_specs:
            return False
        if len(self._pyvista_point_overlay_actors) != len(active_specs) or len(
            self._pyvista_drawn_point_overlay_specs
        ) != len(active_specs):
            return False
        if (
            any(spec.shape == "sphere" for spec in active_specs)
            and self._pyvista_point_overlay_resolution != self._point_overlay_sphere_resolution()
        ):
            return False

        pending_updates: list[tuple[object, np.ndarray]] = []
        for actor, drawn_spec, new_spec in zip(
            self._pyvista_point_overlay_actors,
            self._pyvista_drawn_point_overlay_specs,
            active_specs,
        ):
            if (
                new_spec.shape != drawn_spec.shape
                or new_spec.on_top != drawn_spec.on_top
                or new_spec.positions.shape != drawn_spec.positions.shape
                or new_spec.radii.shape != drawn_spec.radii.shape
                or new_spec.colors.shape != drawn_spec.colors.shape
                or new_spec.alpha != drawn_spec.alpha
                or not np.array_equal(new_spec.radii, drawn_spec.radii)
                or not np.array_equal(new_spec.colors, drawn_spec.colors)
                or not np.isfinite(new_spec.positions).all()
                or not np.isfinite(drawn_spec.positions).all()
            ):
                return False
            mesh = _pyvista_actor_dataset(actor)
            if mesh is None:
                return False
            if np.array_equal(new_spec.positions, drawn_spec.positions):
                points = np.asarray(mesh.points, dtype=float)
                count = len(new_spec.positions)
                if points.ndim != 2 or len(points) == 0 or len(points) % count:
                    return False
                if new_spec.shape == "diamond" and len(points) != count * len(
                    _DIAMOND_UNIT_VERTICES
                ):
                    return False
                continue
            offsets = new_spec.positions - drawn_spec.positions
            if not np.isfinite(offsets).all():
                return False
            translated = _translated_glyph_points(mesh, offsets)
            if translated is None or not np.isfinite(translated).all():
                return False
            if new_spec.shape == "diamond" and len(translated) != len(new_spec.positions) * len(
                _DIAMOND_UNIT_VERTICES
            ):
                return False
            pending_updates.append((mesh, translated))

        for mesh, translated in pending_updates:
            mesh.points = translated
            modified = getattr(mesh, "Modified", None)
            if callable(modified):
                modified()
        self._pyvista_drawn_point_overlay_specs = list(active_specs)
        return True

    def _try_update_pyvista_point_overlay(self) -> bool:
        if (
            self._backend_name != "pyvista"
            or self._shutting_down
            or self._atoms is None
            or len(self._atoms) == 0
        ):
            return False

        plotter = getattr(self._canvas, "plotter", None)
        if plotter is None:
            return False

        if not self._point_overlay_specs:
            if not self._remove_pyvista_point_overlay():
                return False
            self._draw_canvas()
            return True

        if self._try_move_pyvista_point_overlays():
            self._draw_canvas()
            return True

        pv, _qt_interactor = _pyvista_modules()
        if pv is None:
            return False

        self._remove_pyvista_point_overlay()
        self._draw_pyvista_point_overlays(plotter, pv)
        self._draw_canvas()
        return True

    def _try_update_pyvista_line_overlay(self) -> bool:
        if (
            self._backend_name != "pyvista"
            or self._shutting_down
            or self._atoms is None
            or len(self._atoms) == 0
        ):
            return False

        plotter = getattr(self._canvas, "plotter", None)
        if plotter is None:
            return False

        if not self._line_overlay_specs:
            if not self._remove_pyvista_line_overlay():
                return False
            self._draw_canvas()
            return True

        pv, _qt_interactor = _pyvista_modules()
        if pv is None:
            return False

        self._remove_pyvista_line_overlay()
        self._draw_pyvista_line_overlays(plotter, pv)
        self._draw_canvas()
        return True

    def _remove_pyvista_selection_overlay(self) -> bool:
        if self._backend_name != "pyvista":
            return False
        plotter = getattr(self._canvas, "plotter", None)
        if plotter is None:
            return False

        actor = self._pyvista_selection_actor
        if actor is None:
            return False
        removed = False
        try:
            plotter.remove_actor(actor, render=False)
            removed = True
        except Exception:  # noqa: BLE001
            removed = False
        self._pyvista_selection_actor = None
        self._pyvista_selection_atoms = ()
        return removed

    def _try_update_pyvista_selection_overlay(self) -> bool:
        if self._backend_name != "pyvista" or self._shutting_down:
            return False

        plotter = getattr(self._canvas, "plotter", None)
        if plotter is None or not callable(getattr(plotter, "add_mesh", None)):
            return False

        has_selection = (
            bool(self._selected_indexes)
            and self._pyvista_all_atom_positions.size != 0
            and self._pyvista_all_atom_radii.size != 0
        )
        if not has_selection:
            if not self._remove_pyvista_selection_overlay():
                return False
            self._draw_canvas()
            return True

        pv, _qt_interactor = _pyvista_modules()
        if pv is None:
            return False

        self._remove_pyvista_selection_overlay()
        self._draw_pyvista_selection(
            plotter, pv, self._pyvista_all_atom_positions, self._pyvista_all_atom_radii
        )
        self._draw_canvas()
        return True

    def _try_move_pyvista_atoms(self) -> bool:
        """Move the drawn atoms to the current structure's positions, adding no atom mesh.

        The scene must already draw these atoms with the same colours, radii and
        visible set. The atom glyphs, pick points and selection highlight move by
        each atom's displacement; the bonds are re-measured and redrawn into their
        meshes, with new bond actors only when the bonded pairs change; the spin
        arrows move with their atoms, and are drawn again only when the spins
        changed. Returns ``False``, having changed nothing, when the atoms need
        new meshes instead.
        """

        if self._backend_name != "pyvista" or self._shutting_down or self._atoms is None:
            return False
        plotter = getattr(self._canvas, "plotter", None)
        if plotter is None:
            return False
        pv, _qt_interactor = _pyvista_modules()
        if pv is None:
            return False

        positions, _numbers, _symbols, colors, radii, _extra_points = self._scene_geometry()
        previous = self._pyvista_all_atom_positions
        if (
            previous.shape != positions.shape
            or self._pyvista_all_atom_radii.shape != radii.shape
            or self._pyvista_all_atom_colors.shape != colors.shape
            or not np.allclose(self._pyvista_all_atom_radii, radii)
            or not np.allclose(self._pyvista_all_atom_colors, colors)
        ):
            return False
        visible_mask = self._visible_atom_mask(positions)
        visible_indices, draw_positions = self._drawn_atom_rows(positions)
        if len(visible_indices) == 0 or not np.array_equal(
            visible_indices, self._pyvista_atom_lookup_indices
        ):
            return False
        if not np.allclose(
            self._pyvista_atom_positions - previous[visible_indices],
            draw_positions - positions[visible_indices],
        ):
            # A slice plane now shows another image of a focused atom.
            return False
        ghost_indices = self._ghost_atom_indices(positions)
        if not np.array_equal(ghost_indices, self._pyvista_ghost_indices):
            return False
        pick_mesh = _pyvista_actor_dataset(self._pyvista_pick_actor)
        if pick_mesh is None or pick_mesh.n_points != len(visible_indices):
            return False
        offsets = positions - previous
        atom_mesh = _pyvista_actor_dataset(self._pyvista_atom_actor)
        atom_points = _translated_glyph_points(atom_mesh, offsets[visible_indices])
        if atom_points is None:
            return False
        ghost_mesh = _pyvista_actor_dataset(self._pyvista_ghost_actor)
        ghost_points = (
            _translated_glyph_points(ghost_mesh, offsets[ghost_indices])
            if len(ghost_indices)
            else None
        )
        if len(ghost_indices) and ghost_points is None:
            return False
        selection_mesh = _pyvista_actor_dataset(self._pyvista_selection_actor)
        selection_points = (
            _translated_glyph_points(selection_mesh, offsets[list(self._pyvista_selection_atoms)])
            if self._pyvista_selection_atoms
            and self._pyvista_selection_atoms == self._selection_spheres(positions)[0]
            else None
        )

        atom_mesh.points = atom_points
        if ghost_points is not None:
            ghost_mesh.points = ghost_points
        pick_mesh.points = draw_positions
        self._pyvista_all_atom_positions = positions.copy()
        self._pyvista_atom_positions = draw_positions.copy()
        self._configure_pyvista_lighting(plotter, pv, focal_point=np.mean(positions, axis=0))
        spins_shown = self._show_spins.isChecked() and self._spins is not None
        atom_alpha = 0.5 if spins_shown else 1.0
        self._set_pyvista_actor_opacity(self._pyvista_atom_actor, atom_alpha)
        if selection_points is not None:
            selection_mesh.points = selection_points
        elif self._selected_indexes or self._pyvista_selection_actor is not None:
            self._try_update_pyvista_selection_overlay()
        if self._show_bonds.isChecked():
            self._move_pyvista_bonds(
                plotter,
                pv,
                positions,
                colors,
                radii,
                visible_mask=visible_mask,
                alpha=_bond_alpha(atom_alpha),
            )
        visible_spins = self._drawn_spin_values(visible_indices)
        if not (spins_shown and self._move_pyvista_spins(offsets[visible_indices], visible_spins)):
            self._remove_pyvista_actor_group(self._pyvista_spin_actors)
            self._pyvista_spin_actors = []
            self._pyvista_drawn_spins = None
            if spins_shown and visible_spins is not None:
                self._pyvista_spin_actors = self._draw_pyvista_spins(
                    plotter, pv, draw_positions, radii[visible_indices], visible_spins
                )
        self._pyvista_last_camera_signature = self._pyvista_camera_signature()
        self._draw_canvas()
        return True

    def _try_update_pyvista_atom_geometry(self) -> bool:
        if (
            self._backend_name != "pyvista"
            or self._shutting_down
            or self._atoms is None
            or len(self._atoms) == 0
        ):
            return False
        plotter = getattr(self._canvas, "plotter", None)
        if plotter is None:
            return False
        pv, _qt_interactor = _pyvista_modules()
        if pv is None:
            return False

        positions, _numbers, _symbols, colors, radii, _extra_points = self._scene_geometry()
        scene_center = np.mean(positions, axis=0) if len(positions) else np.zeros(3, dtype=float)
        self._configure_pyvista_lighting(plotter, pv, focal_point=scene_center)
        self._pyvista_all_atom_positions = positions.copy()
        self._pyvista_all_atom_radii = radii.copy()
        self._pyvista_all_atom_colors = colors.copy()
        visible_indices, draw_positions = self._drawn_atom_rows(positions)
        visible_spins = self._drawn_spin_values(visible_indices)
        self._pyvista_atom_lookup_indices = visible_indices.copy()
        draw_radii = radii[visible_indices]
        draw_colors = colors[visible_indices]
        self._pyvista_atom_positions = draw_positions.copy()
        self._pyvista_atom_radii = draw_radii.copy()
        self._pyvista_atom_colors = draw_colors.copy()
        if len(draw_positions) == 0:
            return False

        self._remove_pyvista_actor_group(
            [] if self._pyvista_ghost_actor is None else [self._pyvista_ghost_actor]
        )
        self._pyvista_ghost_actor = self._draw_pyvista_ghost_atoms(
            plotter, pv, positions, colors, radii
        )
        self._remove_pyvista_selection_overlay()
        self._remove_pyvista_pick_actor()
        if self._pyvista_atom_actor is not None:
            try:
                plotter.remove_actor(self._pyvista_atom_actor, render=False)
            except Exception:  # noqa: BLE001
                pass
            self._pyvista_atom_actor = None

        atom_alpha = 0.5 if self._show_spins.isChecked() and self._spins is not None else 1.0
        atom_glyphs = _build_pyvista_atom_glyph_mesh(
            pv,
            positions=draw_positions,
            radii=draw_radii,
            colors=draw_colors,
            resolution=_sphere_resolution(len(draw_positions)),
        )
        self._pyvista_atom_actor = plotter.add_mesh(
            atom_glyphs,
            scalars="atom_rgb",
            rgb=True,
            opacity=float(atom_alpha),
            smooth_shading=True,
            ambient=0.74,
            diffuse=0.22,
            specular=0.0,
            specular_power=1.0,
            pbr=False,
            render=False,
        )

        pick_points = pv.PolyData(draw_positions)
        pick_points["pick_radius"] = np.maximum(1.8 * draw_radii, 0.45)
        self._pyvista_pick_actor = plotter.add_mesh(
            pick_points,
            color="black",
            opacity=0.01,
            point_size=float(max(16.0, np.max(np.maximum(32.0 * draw_radii, 18.0)))),
            render_points_as_spheres=True,
            pickable=True,
            name="atom-pick-points",
            render=False,
        )

        spins_drawn = (
            self._show_spins.isChecked()
            and visible_spins is not None
            and self._try_update_pyvista_spin_overlay()
        )
        if not spins_drawn:
            self._remove_pyvista_actor_group(self._pyvista_spin_actors)
            self._pyvista_spin_actors = []
            self._pyvista_drawn_spins = None
        self._try_update_pyvista_bond_overlay() if self._show_bonds.isChecked() else self._remove_pyvista_actor_group(
            self._pyvista_bond_actors
        )
        if not self._show_bonds.isChecked():
            self._pyvista_bond_actors = []
        if self._selected_indexes:
            self._try_update_pyvista_selection_overlay()
        if (
            self._pyvista_point_overlay_actors
            and any(spec.shape == "sphere" for spec in self._pyvista_drawn_point_overlay_specs)
            and self._point_overlay_sphere_resolution() != self._pyvista_point_overlay_resolution
        ):
            # The visible atoms crossed a detail band: the sphere overlays follow the atoms.
            self._remove_pyvista_point_overlay()
            self._draw_pyvista_point_overlays(plotter, pv)
        self._pyvista_last_camera_signature = self._pyvista_camera_signature()
        self._draw_canvas()
        return True

    def _remove_pyvista_actor_group(self, actors: list[object]) -> bool:
        if self._backend_name != "pyvista":
            return False
        plotter = getattr(self._canvas, "plotter", None)
        if plotter is None or not actors:
            return False

        removed = False
        for actor in actors:
            self._lower_pyvista_actor(actor)
            try:
                plotter.remove_actor(actor, render=False)
                removed = True
            except Exception:  # noqa: BLE001
                continue
        return removed

    def _on_top_renderer(self, plotter):
        """The renderer drawn after the scene, over it, sharing its camera; made on first use.

        It is a layer of its own in the render window, and a layer above the first
        starts from an empty depth buffer, so what it draws is never hidden behind
        the atoms. It takes no mouse events. ``None`` where the plotter has no
        render window (a test fake).
        """

        main = getattr(plotter, "renderer", None)
        window = getattr(plotter, "render_window", None)
        if main is None or window is None:
            return None
        renderer = self._pyvista_on_top_renderer
        if renderer is None:
            from vtkmodules.vtkRenderingCore import vtkRenderer

            renderer = vtkRenderer()
            layer = int(window.GetNumberOfLayers())
            window.SetNumberOfLayers(layer + 1)
            renderer.SetLayer(layer)
            renderer.InteractiveOff()
            window.AddRenderer(renderer)
            self._pyvista_on_top_renderer = renderer
        renderer.SetViewport(*main.GetViewport())
        renderer.SetActiveCamera(main.GetActiveCamera())
        return renderer

    def _raise_pyvista_actor(self, plotter, actor) -> None:
        """Draw ``actor`` over the atoms: move it from the scene to the on-top renderer."""

        self._pyvista_on_top_actors.append(actor)
        renderer = self._on_top_renderer(plotter)
        main = getattr(plotter, "renderer", None)
        if renderer is None or main is None:
            return
        main.RemoveActor(actor)
        renderer.AddActor(actor)

    def _lower_pyvista_actor(self, actor) -> None:
        """Take ``actor`` off the on-top renderer, if it is there."""

        if not any(actor is drawn for drawn in self._pyvista_on_top_actors):
            return
        self._pyvista_on_top_actors = [
            drawn for drawn in self._pyvista_on_top_actors if drawn is not actor
        ]
        if self._pyvista_on_top_renderer is not None:
            self._pyvista_on_top_renderer.RemoveActor(actor)

    @staticmethod
    def _set_pyvista_actor_opacity(actor: object | None, opacity: float) -> bool:
        if actor is None:
            return False
        property_getter = getattr(actor, "GetProperty", None)
        if not callable(property_getter):
            return False
        try:
            vtk_property = property_getter()
            vtk_property.SetOpacity(float(opacity))
        except Exception:  # noqa: BLE001
            return False
        return True

    def _try_update_pyvista_bond_overlay(self) -> bool:
        if self._backend_name != "pyvista" or self._shutting_down:
            return False
        plotter = getattr(self._canvas, "plotter", None)
        if plotter is None:
            return False

        removed = self._remove_pyvista_actor_group(self._pyvista_bond_actors)
        self._pyvista_bond_actors = []
        if not self._show_bonds.isChecked():
            if removed:
                self._draw_canvas()
            return removed

        if (
            self._atoms is None
            or (
                self._pyvista_all_atom_positions.size == 0
                and self._pyvista_atom_positions.size == 0
            )
            or (self._pyvista_all_atom_radii.size == 0 and self._pyvista_atom_radii.size == 0)
            or (self._pyvista_all_atom_colors.size == 0 and self._pyvista_atom_colors.size == 0)
        ):
            return False

        pv, _qt_interactor = _pyvista_modules()
        if pv is None:
            return False

        atom_alpha = 0.5 if self._show_spins.isChecked() and self._spins is not None else 1.0
        bond_alpha = _bond_alpha(atom_alpha)
        positions = (
            self._pyvista_all_atom_positions
            if self._pyvista_all_atom_positions.size != 0
            else self._pyvista_atom_positions
        )
        colors = (
            self._pyvista_all_atom_colors
            if self._pyvista_all_atom_colors.size != 0
            else self._pyvista_atom_colors
        )
        radii = (
            self._pyvista_all_atom_radii
            if self._pyvista_all_atom_radii.size != 0
            else self._pyvista_atom_radii
        )
        visible_mask = self._visible_atom_mask(positions)
        self._pyvista_bond_actors = self._draw_pyvista_bonds(
            plotter,
            pv,
            positions,
            colors,
            radii,
            visible_mask=visible_mask,
            alpha=bond_alpha,
        )
        self._draw_canvas()
        return True

    def _try_update_pyvista_spin_overlay(self) -> bool:
        """Draw the spin arrows again over the drawn atoms, leaving atoms and bonds in place.

        The atoms and bonds take the opacity the spins call for, and the arrows
        follow the shown spins, scalar or vector. Returns ``False``, having changed
        nothing, when no atoms are drawn or the atoms that should show (slice
        planes can hide some) are not the drawn ones; the scene needs a rebuild then.
        """

        if self._backend_name != "pyvista" or self._shutting_down:
            return False
        plotter = getattr(self._canvas, "plotter", None)
        if plotter is None or self._pyvista_atom_actor is None:
            return False
        positions = (
            self._pyvista_all_atom_positions
            if self._pyvista_all_atom_positions.size != 0
            else self._pyvista_atom_positions
        )
        radii = (
            self._pyvista_all_atom_radii
            if self._pyvista_all_atom_radii.size != 0
            else self._pyvista_atom_radii
        )
        if len(positions) == 0 or len(radii) != len(positions):
            return False
        visible_indices, draw_positions = self._drawn_atom_rows(positions)
        if not np.array_equal(visible_indices, self._pyvista_atom_lookup_indices):
            return False
        spins_shown = self._show_spins.isChecked() and self._spins is not None
        visible_spins = self._drawn_spin_values(visible_indices) if spins_shown else None
        pv = None
        if visible_spins is not None:
            pv, _qt_interactor = _pyvista_modules()
            if pv is None:
                return False

        atom_alpha = 0.5 if spins_shown else 1.0
        self._set_pyvista_actor_opacity(self._pyvista_atom_actor, atom_alpha)
        bond_alpha = _bond_alpha(atom_alpha)
        for actor in self._pyvista_bond_actors:
            self._set_pyvista_actor_opacity(actor, bond_alpha)
        self._remove_pyvista_actor_group(self._pyvista_spin_actors)
        self._pyvista_spin_actors = []
        self._pyvista_drawn_spins = None
        if visible_spins is not None:
            self._pyvista_spin_actors = self._draw_pyvista_spins(
                plotter,
                pv,
                draw_positions,
                radii[visible_indices],
                visible_spins,
            )
            if self._pyvista_spin_actors:
                self._draw_pyvista_spins_before_overlays(plotter)
        # A rebuild fits the clipping range to the scene; a longer arrow needs it too.
        reset_clipping_range = getattr(plotter, "reset_camera_clipping_range", None)
        if callable(reset_clipping_range):
            reset_clipping_range()
        self._draw_canvas()
        return True

    def _draw_pyvista_spins_before_overlays(self, plotter) -> None:
        """Put a newly added spin actor, after the bonds, before the cell outline and overlays.

        Translucent actors are drawn in the order the renderer holds them, and a
        rebuild adds the bonds, then the arrows, then the cell outline and
        overlays. The bond and spin actors move within the renderer's prop list;
        no actor is detached, so each keeps its graphics resources.
        """

        renderer = getattr(plotter, "renderer", None)
        get_view_props = getattr(renderer, "GetViewProps", None)
        if not callable(get_view_props) or len(self._pyvista_spin_actors) != 1:
            return
        props = get_view_props()
        named_actors = getattr(plotter, "actors", None)
        cell_actor = (
            named_actors.get("unit-cell-outline") if isinstance(named_actors, Mapping) else None
        )
        later_ids = {
            id(actor)
            for actor in (
                cell_actor,
                *self._pyvista_isosurface_actors,
                *self._pyvista_slice_actors,
                *self._pyvista_point_overlay_actors,
                *self._pyvista_line_overlay_actors,
                self._pyvista_selection_actor,
            )
            if actor is not None
        }
        moved = [*self._pyvista_bond_actors, self._pyvista_spin_actors[0]]
        for actor in moved:
            props.RemoveItem(actor)
        # One pass: the 0-based index of the first actor a rebuild draws after the arrows.
        first_later = next(
            (index for index, actor in enumerate(props) if id(actor) in later_ids), None
        )
        for offset, actor in enumerate(moved):
            if first_later is None:
                props.AddItem(actor)
            else:
                # InsertItem(i, ...) inserts after the item at 0-based index i, or first for i < 0.
                props.InsertItem(first_later + offset - 1, actor)

    def _try_update_pyvista_visibility_overlay(self) -> bool:
        if self._backend_name != "pyvista" or self._shutting_down:
            return False
        source = self.sender()
        if source is self._show_bonds:
            return self._try_update_pyvista_bond_overlay()
        if source is self._show_spins:
            return self._try_update_pyvista_spin_overlay()
        return False

    def _draw_pyvista_selection(
        self, plotter, pv, positions: np.ndarray, radii: np.ndarray
    ) -> None:
        atoms, centres = self._selection_spheres(positions)
        if not atoms:
            return
        style = _viewer_style()
        highlight = _build_pyvista_sphere_glyphs(
            pv,
            positions=centres,
            radii=1.18 * np.asarray(radii, dtype=float)[list(atoms)],
            # As fine as the atoms it wraps, or coarser when more atoms are selected than
            # drawn (slice planes hide atoms but not their highlight).
            resolution=_sphere_resolution(max(len(self._pyvista_atom_positions), len(atoms))),
        )
        self._pyvista_selection_atoms = atoms
        self._pyvista_selection_actor = plotter.add_mesh(
            highlight,
            color=style.selection_fill,
            opacity=0.34,
            smooth_shading=True,
            ambient=0.98,
            diffuse=0.04,
            specular=0.0,
            specular_power=1.0,
            pbr=False,
            render=False,
        )

    def _selection_spheres(self, positions: np.ndarray) -> tuple[tuple[int, ...], np.ndarray]:
        """The atom and centre of each selection highlight sphere.

        A selected atom is highlighted where it is drawn: with a focus, at each of
        its focused images, or at its own position when none is focused.
        """

        atoms = [
            int(atom_index)
            for atom_index in self._selected_indexes
            if 0 <= atom_index < len(positions)
        ]
        if self._atom_focus is None or not atoms:
            return tuple(atoms), positions[atoms]
        indexes, drawn = self._drawn_atom_rows(positions)
        sphere_atoms: list[int] = []
        centres: list[np.ndarray] = []
        for atom in atoms:
            rows = np.flatnonzero(indexes == atom)
            sphere_atoms.extend([atom] * max(len(rows), 1))
            centres.extend(drawn[rows] if len(rows) else [positions[atom]])
        return tuple(sphere_atoms), np.asarray(centres, dtype=float).reshape(-1, 3)

    def _pyvista_bonds(
        self,
        positions: np.ndarray,
        colors: np.ndarray,
        radii: np.ndarray,
        *,
        visible_mask: np.ndarray | None = None,
    ) -> list[_PyVistaBond]:
        """The bonds between visible atoms at ``positions``, by covalent radii."""

        assert self._atoms is not None
        if visible_mask is None or len(visible_mask) != len(positions):
            visible_mask = np.ones((len(positions),), dtype=bool)
            if len(positions) == len(self._atoms):
                visible_mask = self._visible_atom_mask(positions)
        cutoffs = 1.15 * covalent_radii[self._atoms.get_atomic_numbers()]
        neighbour_list = NeighborList(cutoffs, self_interaction=False, bothways=True, skin=0.0)
        neighbour_list.update(self._atoms)
        cell = np.asarray(self._atoms.cell, dtype=float)
        if self._atom_focus is not None and len(positions) == len(self._atoms):
            return self._pyvista_focus_bonds(positions, colors, radii, neighbour_list, cell)
        bonds: list[_PyVistaBond] = []
        for atom_index in range(len(self._atoms)):
            if atom_index >= len(positions) or not visible_mask[atom_index]:
                continue
            neighbours, offsets = neighbour_list.get_neighbors(atom_index)
            start = positions[atom_index]
            for neighbour_index, offset in zip(neighbours, offsets):
                if neighbour_index <= atom_index or np.any(np.asarray(offset, dtype=int) != 0):
                    continue
                if neighbour_index >= len(positions) or not visible_mask[neighbour_index]:
                    continue
                end = positions[neighbour_index] + np.dot(offset, cell)
                bond_radius = float(
                    np.clip(0.18 * min(radii[atom_index], radii[neighbour_index]), 0.06, 0.16)
                )
                bonds.append(
                    _PyVistaBond(
                        atoms=(int(atom_index), int(neighbour_index)),
                        start=start,
                        end=end,
                        start_color=colors[atom_index],
                        end_color=colors[neighbour_index],
                        radius=bond_radius,
                        start_radius=float(radii[atom_index]),
                        end_radius=float(radii[neighbour_index]),
                    )
                )
        return bonds

    def _pyvista_focus_bonds(
        self,
        positions: np.ndarray,
        colors: np.ndarray,
        radii: np.ndarray,
        neighbour_list: NeighborList,
        cell: np.ndarray,
    ) -> list[_PyVistaBond]:
        """The bonds between focused images, across cell boundaries too (``set_atom_focus``)."""

        indexes, shifts = self._focus_rows(positions)
        rows = {
            (int(index), (int(shift[0]), int(shift[1]), int(shift[2]))): row
            for row, (index, shift) in enumerate(zip(indexes, shifts, strict=True))
        }
        bonds: list[_PyVistaBond] = []
        for row, (atom_index, shift) in enumerate(zip(indexes, shifts, strict=True)):
            neighbours, offsets = neighbour_list.get_neighbors(int(atom_index))
            start = positions[atom_index] + shift @ cell
            for neighbour_index, offset in zip(neighbours, offsets):
                image = shift + np.asarray(offset, dtype=int)
                other = rows.get(
                    (int(neighbour_index), (int(image[0]), int(image[1]), int(image[2])))
                )
                if other is None or other <= row:
                    continue
                bond_radius = float(
                    np.clip(0.18 * min(radii[atom_index], radii[neighbour_index]), 0.06, 0.16)
                )
                bonds.append(
                    _PyVistaBond(
                        atoms=(int(atom_index), int(neighbour_index)),
                        start=start,
                        end=positions[neighbour_index] + image @ cell,
                        start_color=colors[atom_index],
                        end_color=colors[neighbour_index],
                        radius=bond_radius,
                        start_radius=float(radii[atom_index]),
                        end_radius=float(radii[neighbour_index]),
                    )
                )
        return bonds

    def _draw_pyvista_ghost_atoms(
        self, plotter, pv, positions: np.ndarray, colors: np.ndarray, radii: np.ndarray
    ):
        """Draw the atoms a focus leaves out, faint and unpickable; ``None`` when there are none."""

        ghosts = self._ghost_atom_indices(positions)
        self._pyvista_ghost_indices = ghosts
        if len(ghosts) == 0:
            return None
        glyphs = _build_pyvista_atom_glyph_mesh(
            pv,
            positions=positions[ghosts],
            radii=radii[ghosts],
            colors=colors[ghosts],
            resolution=_sphere_resolution(len(positions)),
        )
        return plotter.add_mesh(
            glyphs,
            scalars="atom_rgb",
            rgb=True,
            opacity=_GHOST_ATOM_ALPHA,
            smooth_shading=True,
            ambient=0.74,
            diffuse=0.22,
            specular=0.0,
            specular_power=1.0,
            pbr=False,
            pickable=False,
            render=False,
        )

    def _pyvista_bond_mesh(self, pv, bonds: list[_PyVistaBond]):
        """One tube mesh drawing every bond, or ``None`` when there is no bond to draw.

        Each bond is one tube from one atom's surface to the other's, each half up to
        its midpoint in its own atom's colour.
        """

        tubes: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
        for bond in bonds:
            visible_segment = _trim_bond_segment_to_surfaces(
                bond.start,
                bond.end,
                start_radius=bond.start_radius,
                end_radius=bond.end_radius,
            )
            if visible_segment is None:
                continue
            # The trim takes under half the bond from each end, so the midpoint
            # always lies on the visible segment.
            tubes.append(
                (
                    visible_segment[0],
                    0.5 * (bond.start + bond.end),
                    visible_segment[1],
                    bond.start_color,
                    bond.end_color,
                    bond.radius,
                )
            )
        return _build_pyvista_bond_tube_mesh(pv, bonds=tubes)

    @staticmethod
    def _add_pyvista_bond_actors(plotter, mesh, *, alpha: float) -> list[object]:
        """The actor drawing bond ``mesh`` in a list, or an empty list when ``mesh`` is ``None``."""

        if mesh is None:
            return []
        return [
            plotter.add_mesh(
                mesh,
                scalars="rgb",
                rgb=True,
                opacity=float(alpha),
                smooth_shading=True,
                ambient=0.58,
                diffuse=0.28,
                specular=0.0,
                specular_power=1.0,
                pbr=False,
                render=False,
            )
        ]

    def _draw_pyvista_bonds(
        self,
        plotter,
        pv,
        positions: np.ndarray,
        colors: np.ndarray,
        radii: np.ndarray,
        *,
        visible_mask: np.ndarray | None = None,
        alpha: float,
    ) -> list[object]:
        """Draw every bond as one actor; returns it in a list, empty when no bond shows."""

        bonds = self._pyvista_bonds(positions, colors, radii, visible_mask=visible_mask)
        return self._add_pyvista_bond_actors(
            plotter, self._pyvista_bond_mesh(pv, bonds), alpha=alpha
        )

    def _move_pyvista_bonds(
        self,
        plotter,
        pv,
        positions: np.ndarray,
        colors: np.ndarray,
        radii: np.ndarray,
        *,
        visible_mask: np.ndarray,
        alpha: float,
    ) -> None:
        """Redraw the bonds at ``positions``, reusing the bond actor when there is one.

        The drawn bond mesh takes the new geometry in place; an actor is added
        only when bonds appear where there were none.
        """

        bonds = self._pyvista_bonds(positions, colors, radii, visible_mask=visible_mask)
        mesh = self._pyvista_bond_mesh(pv, bonds)
        actors = self._pyvista_bond_actors
        if mesh is not None and len(actors) == 1:
            dataset = _pyvista_actor_dataset(actors[0])
            if callable(getattr(dataset, "copy_from", None)):
                dataset.copy_from(mesh)
                self._set_pyvista_actor_opacity(actors[0], alpha)
                return
        self._remove_pyvista_actor_group(actors)
        self._pyvista_bond_actors = self._add_pyvista_bond_actors(plotter, mesh, alpha=alpha)

    def _draw_pyvista_spins(
        self, plotter, pv, positions: np.ndarray, radii: np.ndarray, spins: np.ndarray
    ) -> list[object]:
        """Draw every spin arrow as one actor; returns it in a list, empty when no arrow shows.

        Records which drawn atoms carry an arrow and the spins drawn, so a move of
        the same atoms with the same spins carries the arrows along in place.
        """

        layout = _spin_arrow_layout(positions, radii, spins)
        self._pyvista_spin_rows = layout.rows
        self._pyvista_drawn_spins = np.array(spins, dtype=float, copy=True)
        mesh = _build_pyvista_spin_arrow_mesh(pv, layout)
        if mesh is None:
            return []
        return [
            plotter.add_mesh(
                mesh,
                scalars="spin_rgba",
                rgba=True,
                smooth_shading=True,
                ambient=0.58,
                diffuse=0.28,
                specular=0.0,
                specular_power=1.0,
                pbr=False,
                render=False,
            )
        ]

    def _move_pyvista_spins(self, offsets: np.ndarray, spins: np.ndarray | None) -> bool:
        """Move the drawn arrows by their atoms' ``offsets`` (one per drawn atom).

        Only when one arrow actor draws exactly ``spins``; returns ``False``,
        having changed nothing, when the arrows must be drawn again instead.
        """

        if spins is None or len(self._pyvista_spin_actors) != 1:
            return False
        drawn = self._pyvista_drawn_spins
        if drawn is None or drawn.shape != np.shape(spins) or not np.array_equal(drawn, spins):
            return False
        mesh = _pyvista_actor_dataset(self._pyvista_spin_actors[0])
        points = _translated_glyph_points(mesh, np.asarray(offsets)[self._pyvista_spin_rows])
        if points is None:
            return False
        mesh.points = points
        return True

    def _draw_crystallographic_axes(self) -> None:
        if self._shutting_down:
            return
        if not self.isVisible() or not self._backend_ready() or self._render_deferred():
            # Reading a fresh plotter's camera makes PyVista reset it, which
            # renders. A hidden viewer syncs the triad when it is shown, and a
            # pending rebuild syncs it when it draws.
            self._triad_draw_pending = True
            return
        cell = None if self._atoms is None else np.asarray(self._atoms.cell, dtype=float)
        plotter = getattr(self._canvas, "plotter", None)
        camera = getattr(plotter, "camera", None)
        if camera is None:
            return
        camera_position_raw = getattr(camera, "position", None)
        focal_point_raw = getattr(camera, "focal_point", None)
        view_up_raw = getattr(camera, "up", None)
        if camera_position_raw is None or focal_point_raw is None or view_up_raw is None:
            return
        camera_position = np.asarray(camera_position_raw, dtype=float)
        focal_point = np.asarray(focal_point_raw, dtype=float)
        view_up = np.asarray(view_up_raw, dtype=float)
        if cell is None:
            self._triad_axis = None
            self._triad_canvas.set_scene(
                cell=np.zeros((3, 3), dtype=float),
                camera_position=camera_position,
                focal_point=focal_point,
                view_up=view_up,
            )
            self._draw_triad()
            return
        if self._triad_axis is None:
            self._triad_axis = _AxesProxy(self._camera_state)
        else:
            self._triad_axis.set_from_state(self._camera_state)
        self._triad_canvas.set_scene(
            cell=cell,
            camera_position=camera_position,
            focal_point=focal_point,
            view_up=view_up,
        )
        self._draw_triad()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        self.shutdown()
        super().closeEvent(event)
