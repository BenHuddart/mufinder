"""The Energy Barriers page: the Hops table, one large viewer and the current hop's step card.

The page is built around the hop. The ``Hops`` table across the top lists
every generated hop and every finished band whose hop is gone, with its NEB
status, its barriers and the method they come from. Below it the structure
viewer shows the current hop before its band (the pristine supercell with the
hop's endpoints, arrow and linked saddle) or the selected image of its finished
band, with the band's reaction profile in a strip underneath. Beside the viewer
the step card (:class:`~mufinder.app.energy_barriers_hop_card.HopStepCard`)
says what the hop's two routes have done and offers their next actions.

``Add hops…`` and ``Choose…`` open the page's dialogs
(:mod:`mufinder.app.energy_barriers_dialogs`).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backend_bases import DrawEvent, KeyEvent, MouseButton, MouseEvent
from matplotlib.lines import Line2D
from matplotlib.text import Annotation
from PySide6.QtCore import QEvent, QSettings, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QCursor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.action_errors import run_guarded_action
from mufinder.app.atomic_structure_viewer import AtomicStructureViewer
from mufinder.app.eliding_label import ElidingLabel
from mufinder.app.energy_barriers_dialogs import (
    AddHopsDialog,
    AddHopsEndpoints,
    AddHopsHandler,
    ChooseTransitionStateDialog,
    CounterpartNote,
)
from mufinder.app.energy_barriers_hop_card import (
    NO_HOPS_TEXT,
    HopCardModel,
    HopStepCard,
)
from mufinder.app.export_dialogs import (
    CSV_FORMAT,
    DAT_FORMAT,
    ask_save_path,
    report_export_saved,
    write_export,
)
from mufinder.app.icons import icon
from mufinder.app.page_layout import PageHeader
from mufinder.app.plot_canvas import DEFAULT_MINIMUM_CANVAS_SIZE, PlotFrame, create_plot_canvas
from mufinder.app.selection_snapshot import (
    SelectionSnapshotToolButton,
    focus_table_after_removal,
    resolve_target_keys,
)
from mufinder.app.table_keyboard import set_screen_tab_order
from mufinder.app.theme import (
    SPACING,
    current_palette,
    form_spacing,
    is_theme_change_event,
    muted_text_brush,
    page_margins,
    plot_series_colours,
    status_brush,
    structure_overlay_colours,
    style_hint_text,
    style_plot_axes,
)
from mufinder.app.transition_state_explorer_widget import TransitionStateExplorerWidget
from mufinder.app.workflow_row_widget import (
    STALE_ROW_STATUS,
    RowRemover,
    SourceTableWidget,
    confirm_removal_with_jobs,
)
from mufinder.app.workflow_submission import ACTIVE_WORKFLOW_ROW_STATUSES
from mufinder.app.workflow_table_utils import (
    NO_VALUE_TEXT,
    REMOVE_SELECTED_TEXT,
    RowMenuAction,
    SelectionFeedback,
    apply_padded_table_rows,
    balance_table_columns,
    bind_delete_shortcuts,
    cancelled_jobs_text,
    create_workflow_table,
    fit_table_height_to_rows,
    format_energy_mev,
    name_row_control,
    set_header_tooltips,
    style_workflow_configure_button,
    submitted_jobs_text,
    workflow_row_has_submitted_job,
)
from mufinder.domain.routes import PAGE_ROUTE_PROPERTY
from mufinder.domain.constants import MEV_PER_EV
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import Structure
from mufinder.domain.text import file_stem, plural
from mufinder.domain.workflows import stage_spec
from mufinder.science.energy_barriers import (
    EnergyBarrierError,
    periodic_images_near_band,
    periodic_images_near_path,
    unwrapped_frames,
)
from mufinder.services.energy_barrier_hops import HopRowState
from mufinder.services.tabular_export import (
    ExportProvenance,
    TableColumn,
    TableExport,
    TableSection,
    write_table_export,
)
from mufinder.settings import application_settings

#: The Hops table shows this many rows; more scroll inside it.
_VISIBLE_HOP_ROWS = 3

#: Where the width the user dragged the step card to is remembered between runs.
CARD_WIDTH_SETTINGS_KEY = "ui/energy_barriers_card_width"
#: The page's title, which its pop-out windows' titles start with.
PAGE_TITLE = stage_spec(WorkflowStage.ENERGY_BARRIERS).title
#: What the popped-out viewer window holds; its title is ``<page> - <this>``, as the
#: plot pop-out windows are named.
VIEWER_WINDOW_NAME = "Structure viewer"
#: The step card's width before the user drags it, in average character widths.
_DEFAULT_CARD_WIDTH_CHARS = 49
#: The narrowest the step card goes, in average character widths.
_MINIMUM_CARD_WIDTH_CHARS = 43
#: The narrowest the viewer goes before the card gives way, in average character widths.
_MINIMUM_VIEWER_WIDTH_CHARS = 48
#: The width the viewer keeps however wide the card is dragged, where the page has room
#: (a page at least 936 px wide), in pixels.
_VIEWER_KEPT_WIDTH = 560

_SELECT_A_HOP_HINT = "Select a hop to see it, or its band once it has run."
#: While ``Clip`` is ticked, the atoms within this distance of the hop show at
#: full strength and the rest are ghosted, in Å.
CLIP_RADIUS_ANG = 4.0
_CLIP_TO_HOP_TOOLTIP = (
    f"Show only the atoms within {CLIP_RADIUS_ANG:g} Å of the hop; the rest are ghosted."
)
_POP_OUT_TOOLTIP = (
    "Open the structure viewer in its own resizable window. It stays linked to this page."
)
_RESTORE_VIEWER_TOOLTIP = "Put the structure viewer back on this page and close its window."
_CLIP_TO_HOP_UNAVAILABLE_TOOLTIP = "Available when the viewer shows a hop."
_VIEW_HOP_TOOLTIP = "Look across the hop, as when it was first shown."
_VIEW_HOP_UNAVAILABLE_TOOLTIP = "Available when the viewer shows a hop."
_SHOW_COPIES_TOOLTIP = "Draw the hop's symmetry copies in this supercell."
#: A symmetry copy's arrow: thin and faint beside the hop's.
_HOP_COPY_WIDTH = 3.0
_HOP_COPY_ALPHA = 0.7
_EXPORT_PROFILE_TEXT = "Export profile…"
_EXPORT_PROFILE_UNAVAILABLE_TOOLTIP = "Select a hop whose band has finished to export its profile."
_EXPORT_PROFILE_TOOLTIP = (
    "Save the reaction profile of the band shown, one row per image, as a .dat or .csv file."
)
_AUTO_IDPP_TEXT = "Auto (IDPP)"
#: What the Method column says for barriers from a linked transition state and from a band.
METHOD_DIRECT = "direct"
METHOD_NEB = "NEB"

_HOP_COLUMNS: tuple[tuple[str, str], ...] = (
    ("Hop", "Initial and final equilibrium stopping sites, hop direction and length"),
    (
        # Every job table names its status column Status; this one is the hop's NEB job.
        "Status",
        "The hop's NEB job status; stale when the hop's endpoints or linked saddle changed",
    ),
    ("Forward", "Forward barrier in meV; * marks caveats"),
    (
        "Fwd + ΔZPE",
        "Zero-point-corrected forward barrier (ΔE_cl + ZPE_TS − ZPE_IS) in meV; "
        "* marks provenance notes",
    ),
    ("Reverse", "Reverse barrier in meV; * marks caveats"),
    (
        "Method",
        "Where the barriers come from: the highest image of a finished NEB band, or a "
        "linked transition state (direct)",
    ),
    ("Parameters", "Configure or inspect NEB parameters for this hop"),
    ("", "Remove this hop and any NEB job it has from Energy Barriers"),
)


@dataclass(frozen=True, slots=True)
class EnergyBarrierEndpointRow:
    """One completed relaxed structure available as an energy-barrier endpoint."""

    key: str
    label: str


@dataclass(frozen=True, slots=True)
class EnergyBarrierSourceRow:
    """One hop in the Hops table, with its NEB status, barriers and where they come from.

    ``status`` is the NEB job's status word (``stale endpoint`` or ``stale
    saddle`` when the hop cannot run as it stands). ``method`` names where the
    barriers come from: :data:`METHOD_NEB`, :data:`METHOD_DIRECT`, or ``""``.
    ``path_length``, ``saddle_seed`` and ``farms`` show in the row's tooltip and
    on the step card.
    """

    key: str
    hop: str
    path_length: str
    status: str
    saddle_seed: str = _AUTO_IDPP_TEXT
    #: Configured CASTEP task-farm count, rendered as "Off" when farming is disabled.
    farms: str = "Off"
    barrier_forward: str = NO_VALUE_TEXT
    barrier_forward_zpe: str = NO_VALUE_TEXT
    barrier_reverse: str = NO_VALUE_TEXT
    delta_energy: str = NO_VALUE_TEXT
    method: str = ""
    #: Id of the finished NEB result; the viewer shows its band instead of the hop.
    band_key: str = ""
    transition_state_file: str = ""
    configured: bool = False
    stale: bool = False
    stale_reason: str = ""
    saddle_stale: bool = False
    has_linked_saddle: bool = False
    can_promote_peak: bool = False
    has_job: bool = False
    tooltip: str = ""
    inspector_revision: str = ""


@dataclass(frozen=True, slots=True)
class EnergyBarrierPreviewImageRow:
    """One image entry in the NEB preview panel."""

    label: str
    #: Cumulative distance along the band from the first image.
    distance: str
    #: Energy relative to the first image.
    energy: str
    distance_value: float  # Å
    energy_value: float  # eV, absolute


def band_profile_series(
    rows: Sequence[EnergyBarrierPreviewImageRow],
) -> tuple[np.ndarray, np.ndarray]:
    """What the reaction profile plots: distance along the band in Å, and E − E₀ in meV.

    E₀ is the first image's energy. An image without a finite energy stays NaN,
    a gap in the curve.
    """

    distances = np.array([row.distance_value for row in rows], dtype=float)
    absolute = np.array([row.energy_value for row in rows], dtype=float)
    if not absolute.size:
        return distances, absolute
    return distances, (absolute - absolute[0]) * MEV_PER_EV


def band_profile_export(
    rows: Sequence[EnergyBarrierPreviewImageRow],
    *,
    path_name: str,
    provenance: ExportProvenance = ExportProvenance(),
) -> TableExport:
    """The reaction profile of a band as a table, one row per image, with the plotted numbers.

    The columns are the image number (1 for the initial endpoint), the distance
    along the band in Å, E − E₀ in meV as plotted (:func:`band_profile_series`)
    and the image's absolute energy in eV. Written at full precision, so the
    file reads back as the plotted values.
    """

    distances, relative_mev = band_profile_series(rows)
    return TableExport(
        title="MuFinder NEB reaction profile export",
        provenance=provenance,
        notes=(
            f"Path: {path_name or 'unnamed'}",
            "E_minus_E0_meV is each image's energy minus that of image 1, the initial "
            "endpoint, as the reaction profile plots it.",
        ),
        sections=(
            TableSection(
                (
                    TableColumn("image", np.arange(1, len(rows) + 1, dtype=float)),
                    TableColumn("distance_A", distances, "Å"),
                    TableColumn("E_minus_E0_meV", relative_mev, "meV"),
                    TableColumn("E_eV", [row.energy_value for row in rows], "eV"),
                )
            ),
        ),
        full_precision=True,
    )


class _BarrierLabel(Annotation):
    """The forward-barrier label: over the highest image, slid sideways to stay in the axes.

    Each draw centres it over the peak, then moves it just far enough to keep it
    inside the axes and short of the pop-out button at their top right, so it
    stays readable however narrow the step card makes the plot.
    """

    _GAP_PT = 6.0

    def __init__(
        self, text: str, *, xy: tuple[float, float], right_clearance_pt: float, color: str
    ) -> None:
        super().__init__(
            text,
            xy=xy,
            xytext=(0.0, self._GAP_PT),
            textcoords="offset points",
            horizontalalignment="center",
            verticalalignment="bottom",
            color=color,
            clip_on=True,
            in_layout=False,
        )
        self._right_clearance_pt = right_clearance_pt

    def draw(self, renderer) -> None:
        if renderer is not None and self.axes is not None:
            self._slide_into_axes(renderer)
        super().draw(renderer)

    def _slide_into_axes(self, renderer) -> None:
        self.xyann = (0.0, self._GAP_PT)
        extent = self.get_window_extent(renderer)
        box = self.axes.bbox
        pixels_per_point = renderer.points_to_pixels(1.0)
        right = box.x1 - self._right_clearance_pt * pixels_per_point
        shift = 0.0
        if extent.x1 > right:
            shift = right - extent.x1
        if extent.x0 + shift < box.x0:
            # A pixel's inset, so rounding never leaves it a hair outside.
            shift = box.x0 + 1.0 - extent.x0
        self.xyann = (shift / pixels_per_point, self._GAP_PT)


class _BandProfilePlot(QWidget):
    """Reaction profile of one band: E − E₀ in meV against distance along the band in Å.

    The plot is the single scrub surface for a band: clicking or dragging
    selects the nearest image, and Left/Right arrow keys step through images once
    the plot has focus. It marks the transition state, the highest image, with the
    forward barrier beside it.

    Stepping happens at the pace of the keyboard, with the structure viewer
    following, so it repaints the selected-image marker alone over a saved copy of
    the rest of the plot.
    """

    point_selected = Signal(int)

    _HOVER_DISTANCE = 18.0
    # Below this a band has no barrier to mark, only rounding.
    _MIN_BARRIER_EV = 1e-9
    # Room above the highest image for its label, as a share of the energy range.
    _LABEL_HEADROOM = 0.25
    # A label ending at the plot's right side stops short of the pop-out button.
    _POP_OUT_BUTTON_CLEARANCE_PT = 24
    # The shared minimum height; wide enough for a band's widest tick labels, and narrow
    # enough for the step card at its narrowest (_MINIMUM_CARD_WIDTH_CHARS).
    _MINIMUM_CANVAS_SIZE = (240, DEFAULT_MINIMUM_CANVAS_SIZE[1])
    _SERIES_MARKER_SIZE = 4.0
    _HIGHLIGHT_MARKER_SIZE = 8.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._rows: list[EnergyBarrierPreviewImageRow] = []
        self._energies_mev = np.empty(0)
        self._selected_index = 0
        self._dragging = False
        self._drawn_palette = current_palette()
        self._axes: Axes | None = None
        self._selected_marker: Line2D | None = None
        self._background: Any = None
        # Its height hint leaves a finished band's card unscrolled at 1280 × 960; a taller
        # card gives the plot the rest.
        self._figure, self._canvas = create_plot_canvas(
            figsize=(4.6, 2.2),
            facecolor=self._drawn_palette.bg_primary,
            minimum_size=self._MINIMUM_CANVAS_SIZE,
        )
        self._canvas.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._canvas.setAccessibleName("Reaction profile")
        self._frame = PlotFrame(
            self._canvas, title="Reaction profile", parent=self, window_context=PAGE_TITLE
        )
        # Moving the canvas between windows can lose the release of a drag.
        self._frame.popped_out_changed.connect(self._end_drag)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._frame)
        self._canvas.mpl_connect("draw_event", self._on_draw)
        self._canvas.mpl_connect("button_press_event", self._on_press)
        self._canvas.mpl_connect("motion_notify_event", self._on_motion)
        self._canvas.mpl_connect("button_release_event", self._on_release)
        self._canvas.mpl_connect("figure_leave_event", self._on_leave)
        self._canvas.mpl_connect("key_press_event", self._on_key_press)

    def clear_profile(self) -> None:
        self._frame.show_here()
        if not self._rows:
            return
        self._rows = []
        self._selected_index = 0
        self._dragging = False
        self._draw_profile()

    def set_profile(
        self, rows: list[EnergyBarrierPreviewImageRow], *, selected_index: int = 0
    ) -> None:
        """Draw ``rows``; the same rows again only move the selected-image marker."""

        rows = list(rows)
        if rows == self._rows:
            self.set_selected_index(selected_index)
            return
        self._rows = rows
        self._selected_index = self._clamped(selected_index)
        self._draw_profile()

    def point_count(self) -> int:
        return len(self._rows)

    def rows(self) -> list[EnergyBarrierPreviewImageRow]:
        """The images the plot draws, in band order."""

        return list(self._rows)

    def selected_index(self) -> int:
        return self._selected_index

    def set_selected_index(self, index: int) -> None:
        index = self._clamped(index)
        if index == self._selected_index:
            return
        self._selected_index = index
        self._move_selected_marker()

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        super().changeEvent(event)
        if (
            is_theme_change_event(event)
            and hasattr(self, "_drawn_palette")
            and current_palette() != self._drawn_palette
        ):
            self._draw_profile()

    def _clamped(self, index: int) -> int:
        return max(0, min(index, len(self._rows) - 1)) if self._rows else 0

    def _draw_profile(self) -> None:
        """Lay out the whole plot for the current rows and palette."""

        palette = current_palette()
        self._drawn_palette = palette
        self._figure.set_facecolor(palette.bg_primary)
        self._background = None
        self._figure.clear()
        self._axes = None
        self._selected_marker = None
        if not self._rows:
            self._canvas.draw_idle()
            return

        axes = self._figure.add_subplot()
        self._axes = axes
        style_plot_axes(axes, facecolor=palette.bg_primary)
        distance_values, energies = band_profile_series(self._rows)
        distances = distance_values.tolist()
        self._energies_mev = energies
        axes.plot(
            distances,
            energies,
            color=plot_series_colours().energy,
            marker="o",
            markersize=self._SERIES_MARKER_SIZE,
        )
        self._mark_transition_state(axes, distances, energies)
        self._selected_marker = axes.plot(
            [distances[self._selected_index]],
            [energies[self._selected_index]],
            linestyle="none",
            marker="o",
            markersize=self._HIGHLIGHT_MARKER_SIZE,
            markerfacecolor=palette.success,
            markeredgecolor=palette.bg_primary,
            # Drawn by _on_draw and _move_selected_marker, not with the rest of the figure.
            animated=True,
        )[0]
        axes.set_xlabel("Distance along band (Å)")
        axes.set_ylabel("E − E₀ (meV)")
        self._canvas.draw_idle()

    def _mark_transition_state(
        self, axes: Axes, distances: Sequence[float], energies: np.ndarray
    ) -> None:
        """Mark the highest image and label the rise to it from the initial image."""

        if not np.any(np.isfinite(energies)):
            return
        peak = int(np.nanargmax(energies))
        barrier_mev = float(energies[peak])
        if barrier_mev / MEV_PER_EV <= self._MIN_BARRIER_EV:
            return
        palette = current_palette()
        peak_distance = distances[peak]
        axes.plot(
            [distances[0], peak_distance, peak_distance],
            [0.0, 0.0, barrier_mev],
            color=palette.seal_gold,
            linestyle="--",
            linewidth=1.2,
        )
        axes.plot(
            [peak_distance],
            [barrier_mev],
            linestyle="none",
            marker="D",
            markersize=self._HIGHLIGHT_MARKER_SIZE,
            markerfacecolor=palette.seal_gold,
            markeredgecolor=palette.bg_primary,
        )
        # Above the highest image no curve can pass, whatever the band's shape.
        low, high = axes.get_ylim()
        axes.set_ylim(low, high + self._LABEL_HEADROOM * (high - low))
        label = _BarrierLabel(
            f"Forward {format_energy_mev(barrier_mev / MEV_PER_EV, signed=True)}",
            xy=(peak_distance, barrier_mev),
            right_clearance_pt=self._POP_OUT_BUTTON_CLEARANCE_PT,
            color=palette.text_primary,
        )
        axes.add_artist(label)

    def _on_draw(self, event: DrawEvent) -> None:
        """Keep the plot without the selected-image marker, then paint the marker on it.

        A save draws too, on a canvas of its own for vector formats; it changes nothing here.
        """

        if (
            self._axes is None
            or self._selected_marker is None
            or event.canvas is not self._canvas
            or self._canvas.is_saving()
        ):
            return
        self._background = self._canvas.copy_from_bbox(self._axes.bbox)
        self._axes.draw_artist(self._selected_marker)

    def _move_selected_marker(self) -> None:
        if self._axes is None or self._selected_marker is None:
            return
        self._selected_marker.set_data(
            [self._rows[self._selected_index].distance_value],
            [self._energies_mev[self._selected_index]],
        )
        if self._background is None:
            self._canvas.draw_idle()
            return
        self._canvas.restore_region(self._background)
        self._axes.draw_artist(self._selected_marker)
        self._canvas.blit(self._axes.bbox)

    def _nearest_index(
        self,
        event: MouseEvent,
        *,
        max_distance: float | None = None,
        horizontal_only: bool = False,
    ) -> int | None:
        """Return the image nearest ``event``; matplotlib's events count device pixels."""

        if self._axes is None:
            return None
        points = self._axes.transData.transform(
            np.column_stack(([row.distance_value for row in self._rows], self._energies_mev))
        )
        distances = np.abs(points[:, 0] - event.x)
        if not horizontal_only:
            distances = np.hypot(distances, points[:, 1] - event.y)
        distances = np.nan_to_num(distances, nan=np.inf)
        nearest = int(np.argmin(distances))
        if not np.isfinite(distances[nearest]):
            return None
        if (
            max_distance is not None
            and distances[nearest] > max_distance * self._canvas.device_pixel_ratio
        ):
            return None
        return nearest

    def _select(self, index: int | None) -> None:
        if index is not None and index != self._selected_index:
            self.point_selected.emit(index)

    def _on_press(self, event: MouseEvent) -> None:
        # A popped-out plot's zoom and pan tools hold this lock and own the mouse.
        if event.button is not MouseButton.LEFT or self._canvas.widgetlock.locked():
            return
        self._dragging = True
        self._select(self._nearest_index(event))

    def _on_motion(self, event: MouseEvent) -> None:
        if self._dragging:
            self._select(self._nearest_index(event, horizontal_only=True))
            return
        # The cursor and the pointer belong to a zoom or pan tool while it holds the lock.
        if self._canvas.widgetlock.locked():
            return
        hover = self._nearest_index(event, max_distance=self._HOVER_DISTANCE)
        if hover is None:
            self._canvas.unsetCursor()
            QToolTip.hideText()
            return
        self._canvas.setCursor(Qt.CursorShape.PointingHandCursor)
        row = self._rows[hover]
        QToolTip.showText(
            QCursor.pos(),
            f"{row.label}\nDistance along band: {row.distance}\nE − E₀: {row.energy}",
            self._canvas,
        )

    def _on_release(self, _event: MouseEvent) -> None:
        self._dragging = False

    def _end_drag(self) -> None:
        self._dragging = False

    def _on_leave(self, _event: object) -> None:
        self._canvas.unsetCursor()

    def _on_key_press(self, event: KeyEvent) -> None:
        if self._rows and event.key in ("left", "right"):
            self._select(self._clamped(self._selected_index + (-1 if event.key == "left" else 1)))


def _build_image_stepper(
    parent: QWidget,
    on_step,
) -> tuple[QToolButton, QLabel, QToolButton]:
    """Create the shared previous / position / next image-stepper controls.

    Used by both the page and the pop-out window; callers arrange
    the returned widgets in their own layout. ``on_step`` receives -1 or +1.
    """

    prev_button = QToolButton(parent)
    prev_button.setIcon(icon("chevron_left"))
    prev_button.setText("")
    prev_button.setAutoRepeat(True)
    prev_button.setToolTip("Previous image along the band.")
    prev_button.setAccessibleName("Previous image")
    prev_button.clicked.connect(lambda: on_step(-1))
    position_label = QLabel("", parent)
    position_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    next_button = QToolButton(parent)
    next_button.setIcon(icon("chevron_right"))
    next_button.setText("")
    next_button.setAutoRepeat(True)
    next_button.setToolTip("Next image along the band.")
    next_button.setAccessibleName("Next image")
    next_button.clicked.connect(lambda: on_step(1))
    return prev_button, position_label, next_button


class _ViewerPopoutWindow(QWidget):
    """Floating tool window that hosts the page's structure viewer.

    The ``Qt.Tool`` flag keeps the window above the main window while the
    application is active, so scrubbing the band from the main window does not
    bury the popped-out viewer. The image stepper is in the viewer's own control
    row, so it comes with the viewer.
    """

    closing = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Tool)
        self.setWindowTitle(f"{PAGE_TITLE} - {VIEWER_WINDOW_NAME}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(form_spacing())

    def take_viewer(self, viewer: QWidget) -> None:
        layout = self.layout()
        layout.insertWidget(0, viewer, 1)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        self.closing.emit()
        super().closeEvent(event)


class EnergyBarriersWidget(SourceTableWidget):
    """The Energy Barriers page; see the module docstring.

    The current hop is the table's current row while it is selected, else the
    first selected row; the viewer and the step card follow it
    (:attr:`path_selected`). The controller fills the card with
    :meth:`set_hop_card` and carries out its actions
    (:attr:`card_action_requested`).
    """

    change_reactant_requested = Signal()
    change_product_requested = Signal()
    cancel_requested = Signal(object)
    inspect_failed_requested = Signal(object)
    configure_result_requested = Signal(object)
    submit_neb_local_requested = Signal(list)
    submit_neb_cluster_requested = Signal(list)
    choose_saddle_requested = Signal(list)
    save_peak_requested = Signal(str)
    #: The Choose transition state dialog was shown.
    choose_dialog_opened = Signal()
    #: The Choose transition state dialog was closed.
    choose_dialog_closed = Signal()
    #: Link a saved transition state to a hop: the hop's key, the site id.
    link_transition_state_requested = Signal(str, str)
    #: An action of the step card: the action id and the hop's key.
    card_action_requested = Signal(str, str)
    disposing = Signal()
    #: The hop the viewer and card should show; empty when there is none.
    path_selected = Signal(str)

    # Hop table columns:
    # 0 Hop, 1 NEB, 2 Forward, 3 Fwd + ΔZPE, 4 Reverse, 5 Method, 6 Parameters, 7 Remove (x).
    _SOURCE_STATUS_COLUMN = 1
    _METHOD_COLUMN = 5
    _SOURCE_CONFIGURE_COLUMN = 6
    _SOURCE_REMOVE_COLUMN = 7
    _SOURCE_WORKFLOW_LABEL = "Energy Barriers"
    _CONFIGURE_SIGNAL = "configure_result_requested"
    _SUBMIT_LOCAL_SIGNAL = "submit_neb_local_requested"
    _SUBMIT_CLUSTER_SIGNAL = "submit_neb_cluster_requested"

    def __init__(self, parent: QWidget | None = None, *, settings: QSettings | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("Energy Barriers workflow")
        self.setProperty(PAGE_ROUTE_PROPERTY, "energy_barriers")
        self._settings = settings if settings is not None else application_settings()
        self._endpoints = AddHopsEndpoints()
        self._add_hops_handler: AddHopsHandler | None = None
        self._add_hops_dialog: AddHopsDialog | None = None
        self._source_rows: list[EnergyBarrierSourceRow]
        # Flush-path guard: set_sources skips an unchanged rebuild.
        self._source_rows_valid = False
        # What the viewer and card were last asked to show.
        self._inspected: tuple[str, ...] = ("", "", "", "", "", "")
        self._preview_structures: list[Structure] = []
        #: The muon's position in each image of the band shown, unwrapped (Å).
        self._preview_trail: list[tuple[float, float, float]] = []
        # The hop shown before its band, kept to redraw its overlays in a new theme.
        self._hop_shown: tuple[_Point, _Point, _Point | None] | None = None
        self._preview_rows: list[EnergyBarrierPreviewImageRow] = []
        # Where the shown band's name and provenance come from, for its profile export.
        self._preview_path_name: Callable[[], str] = str
        self._preview_provenance: Callable[[], ExportProvenance] = ExportProvenance
        self._preview_index = 0
        self._preview_reset_pending = True
        # The atom images near the hop or band shown, which Clip to hop keeps.
        # What finds the atom images near the hop or band shown (None with none
        # shown), and what it found, once Clip to hop first asks.
        self._clip_source: Callable[[], list[tuple[int, tuple[int, int, int]]] | None] | None = None
        self._clip_images: list[tuple[int, tuple[int, int, int]]] | None = None
        # What finds the symmetry copies of the hop shown (None with none shown),
        # and what it found, once Show copies first asks.
        self._copies_source: Callable[[], Sequence[tuple[_Point, _Point]]] | None = None
        self._copies: list[tuple[_Point, _Point]] | None = None
        self._tab_order_dirty = True
        self._card_width_restored = False
        #: Removes hops with their jobs (:meth:`set_row_remover`).
        self._row_remover: RowRemover | None = None
        self._preview_viewer: AtomicStructureViewer | None = None
        self._viewer_popout_window: _ViewerPopoutWindow | None = None
        self._viewer_popout_placeholder: QWidget | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(SPACING.xs)

        layout.addWidget(
            PageHeader(
                PAGE_TITLE,
                "Explore symmetry-guided transition states, validate saddle modes, and compute "
                "classical and ZPE-corrected barriers.",
                parent=self,
            )
        )
        layout.addWidget(self._build_hops_group())

        self._lower_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self._lower_splitter.setChildrenCollapsible(False)
        self._lower_splitter.addWidget(self._build_viewer_column())
        self._hop_card = HopStepCard(self._lower_splitter)
        self._hop_card.action_requested.connect(self.card_action_requested)
        # The card's steps scroll under its heading.
        self._card_scroll = self._hop_card.scroll_area()
        self._hop_card.buttons_moved.connect(self._refresh_tab_order)
        self._hop_card.set_band_profile(self._build_band_profile_panel())
        self._hop_card.setMinimumWidth(
            self.fontMetrics().averageCharWidth() * _MINIMUM_CARD_WIDTH_CHARS
        )
        self._lower_splitter.addWidget(self._hop_card)
        self._lower_splitter.setStretchFactor(0, 1)
        self._lower_splitter.setStretchFactor(1, 0)
        self._lower_splitter.handle(1).setAccessibleName("Resize step card")
        self._lower_splitter.splitterMoved.connect(self._on_lower_splitter_moved)
        layout.addWidget(self._lower_splitter, 1)

        self._choose_dialog = ChooseTransitionStateDialog(self)
        self._choose_dialog.opened.connect(self.choose_dialog_opened)
        self._choose_dialog.finished.connect(lambda _result: self.choose_dialog_closed.emit())
        self._choose_dialog.link_requested.connect(self.link_transition_state_requested)

        self.clear_neb_preview()
        self._delete_shortcut, self._backspace_shortcut = bind_delete_shortcuts(
            self._sources_group, self._delete_selected_sources, action="removing hops"
        )
        self._update_actions()
        self._refresh_card_empty_state()

    # -- public ------------------------------------------------------------

    @property
    def transition_state_explorer(self) -> TransitionStateExplorerWidget:
        """The explorer in the Choose transition state dialog."""

        return self._choose_dialog.explorer

    @property
    def choose_dialog(self) -> ChooseTransitionStateDialog:
        return self._choose_dialog

    @property
    def hop_card(self) -> HopStepCard:
        return self._hop_card

    def choose_dialog_open(self) -> bool:
        """Whether the Choose transition state dialog is on screen."""

        return self._choose_dialog.isVisible()

    def open_choose_dialog(self, hop_key: str = "") -> None:
        """Show the Choose transition state dialog with ``hop_key`` selected."""

        self._choose_dialog.show_for_hop(hop_key)

    def add_hops_dialog(self) -> AddHopsDialog | None:
        """The Add hops dialog while it is open."""

        return self._add_hops_dialog

    def set_add_hops_handler(self, handler: AddHopsHandler) -> None:
        """Add hops through ``handler`` (the controller's ``generate_paths``)."""

        self._add_hops_handler = handler

    def open_add_hops_dialog(self) -> None:
        """Open the Add hops dialog, or raise it when it is already open."""

        if self._add_hops_dialog is not None:
            self._add_hops_dialog.raise_()
            self._add_hops_dialog.activateWindow()
            return
        handler = self._add_hops_handler or (lambda _reactant, _product, _length: False)
        dialog = AddHopsDialog(self._endpoints, handler, self)
        dialog.change_reactant_requested.connect(self.change_reactant_requested)
        dialog.change_product_requested.connect(self.change_product_requested)
        dialog.finished.connect(lambda _result, closed=dialog: self._on_add_hops_closed(closed))
        self._add_hops_dialog = dialog
        dialog.open()

    def close_add_hops_dialog(self) -> None:
        """Close the Add hops dialog, as Cancel does, when it is open."""

        if self._add_hops_dialog is not None:
            self._add_hops_dialog.reject()

    def _on_add_hops_closed(self, dialog: AddHopsDialog) -> None:
        if self._add_hops_dialog is dialog:
            self._add_hops_dialog = None
        dialog.deleteLater()

    def set_hop_card(self, model: HopCardModel) -> None:
        """Show ``model`` on the step card; an empty model shows the page's empty state."""

        if not model.key and not model.empty_message:
            self._refresh_card_empty_state()
            return
        self._hop_card.set_model(model)

    def current_hop_key(self) -> str:
        """The hop the viewer and card show: see :class:`EnergyBarriersWidget`."""

        return self._inspected[0]

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().resizeEvent(event)
        self._cap_card_width()

    def _cap_card_width(self) -> None:
        """Keep the viewer at least _VIEWER_KEPT_WIDTH wide while the card is dragged wider.

        Where the splitter is too narrow for that, the card keeps its own minimum and
        the viewer gives way down to its minimum instead.
        """

        splitter = self._lower_splitter
        room = splitter.width() - splitter.handleWidth() - _VIEWER_KEPT_WIDTH
        self._hop_card.setMaximumWidth(max(self._hop_card.minimumWidth(), room))

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().showEvent(event)
        self._cap_card_width()
        if not self._card_width_restored:
            self._card_width_restored = True
            self._restore_card_width()
        if self._tab_order_dirty:
            self._tab_order_dirty = False
            set_screen_tab_order(self)

    # -- layout ------------------------------------------------------------

    def _build_hops_group(self) -> QGroupBox:
        self._sources_group = QGroupBox("Hops", self)
        sources_layout = QVBoxLayout(self._sources_group)
        # The group's own padding is the margin, so the three rows leave the viewer its height.
        sources_layout.setContentsMargins(0, 0, 0, 0)
        sources_layout.setSpacing(SPACING.xs)
        self._sources_table = create_workflow_table(
            tuple(header for header, _tip in _HOP_COLUMNS),
            accessible_name="Hops",
            prefer_maximum_height=True,
            parent=self._sources_group,
        )
        apply_padded_table_rows(self._sources_table)
        set_header_tooltips(
            self._sources_table,
            {header_text: tip for header_text, tip in _HOP_COLUMNS if header_text and tip},
        )
        remove_header = self._sources_table.horizontalHeaderItem(self._SOURCE_REMOVE_COLUMN)
        if remove_header is not None:
            remove_header.setToolTip(_HOP_COLUMNS[self._SOURCE_REMOVE_COLUMN][1])
        # The barriers are numbers; the Hop column is the main one.
        balance_table_columns(self._sources_table, main_column=0, number_columns=(2, 3, 4))
        self._sources_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._sources_table.itemSelectionChanged.connect(self._on_path_selection_changed)
        self._sources_table.selectionModel().currentRowChanged.connect(
            lambda *_args: self._update_inspected_path()
        )
        self._sources_table.setToolTip(
            "Right-click selected rows to run, cancel, inspect, configure, choose a saddle, or "
            "remove them."
        )
        self._bind_source_row_menu(
            remove=lambda _rows: self._delete_selected_sources(),
            extra_actions=(
                RowMenuAction(
                    "Choose saddle / seed…",
                    lambda keys: self._keys_can_choose_saddle([str(key) for key in keys]),
                    lambda keys: self._emit_choose_saddle([str(key) for key in keys]),
                    tooltip_for=lambda keys: (
                        ""
                        if self._keys_can_choose_saddle([str(key) for key in keys])
                        else "Select a generated hop whose NEB job is not active."
                    ),
                ),
                RowMenuAction(
                    "Save peak as transition state",
                    lambda keys: len(keys) == 1 and self._key_can_promote_peak(str(keys[0])),
                    lambda keys: self.save_peak_requested.emit(str(keys[0])),
                    tooltip_for=lambda keys: (
                        ""
                        if len(keys) == 1 and self._key_can_promote_peak(str(keys[0]))
                        else "Available for a single completed NEB band with a strict interior peak."
                    ),
                ),
            ),
        )
        sources_layout.addWidget(self._sources_table)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(form_spacing())
        self._add_hops_button = QPushButton("Add hops…", self._sources_group)
        self._add_hops_button.setToolTip(
            "Choose two relaxed stopping sites and generate the hops between them."
        )
        self._add_hops_button.clicked.connect(
            lambda: run_guarded_action("adding hops", self.open_add_hops_dialog, parent=self)
        )
        self._selection_count_label = QLabel("", self._sources_group)
        style_hint_text(self._selection_count_label)
        self._remove_sources_button = QPushButton(REMOVE_SELECTED_TEXT, self._sources_group)
        self._remove_sources_button.clicked.connect(self._delete_selected_sources)
        self._batch_configure_button = QPushButton("Configure…", self._sources_group)
        self._batch_configure_button.clicked.connect(self._emit_batch_configure)
        self._submit_neb_local_button = QPushButton(self._sources_group)
        self._submit_neb_cluster_button = QPushButton(self._sources_group)
        self._submit_neb_local_button.clicked.connect(self._emit_submit_local)
        self._submit_neb_cluster_button.clicked.connect(self._emit_submit_cluster)

        actions.addWidget(self._add_hops_button)
        actions.addWidget(self._batch_configure_button)
        actions.addWidget(self._remove_sources_button)
        actions.addStretch(1)
        actions.addWidget(self._selection_count_label)
        # The one job page with no Run Jobs box: a box under the table would cost the
        # viewer its height whenever the Job Dashboard lists jobs, so the run buttons
        # end the Hops row.
        actions.addWidget(self._submit_neb_local_button)
        actions.addWidget(self._submit_neb_cluster_button)
        sources_layout.addLayout(actions)

        self._sources_feedback = SelectionFeedback(
            self._sources_table,
            count_label=self._selection_count_label,
            run_local_button=self._submit_neb_local_button,
            run_cluster_button=self._submit_neb_cluster_button,
            status_for_row=self._source_row_status,
            selection_buttons=(self._remove_sources_button,),
        )
        self._cap_path_table_height()
        return self._sources_group

    def _build_viewer_column(self) -> QWidget:
        column = QWidget(self)
        self._viewer_column = column
        column.setMinimumWidth(self.fontMetrics().averageCharWidth() * _MINIMUM_VIEWER_WIDTH_CHARS)
        column_layout = QVBoxLayout(column)
        column_layout.setContentsMargins(0, 0, 0, 0)
        column_layout.setSpacing(SPACING.xs)

        # Empty until there are hops: the card alone says how to add them.
        self._preview_viewer_placeholder = QLabel("", column)
        self._preview_viewer_placeholder.setWordWrap(True)
        self._preview_viewer_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        style_hint_text(self._preview_viewer_placeholder)
        column_layout.addWidget(self._preview_viewer_placeholder, 1)

        self._popout_viewer_button = QPushButton("Pop out")
        self._popout_viewer_button.setAccessibleName("Pop out viewer")
        self._popout_viewer_button.setToolTip(_POP_OUT_TOOLTIP)
        self._popout_viewer_button.clicked.connect(self._toggle_viewer_popout)

        # Joins the viewer's control row, so the pop-out window carries it too. A
        # session choice: it stays as the user left it while the page lives.
        # No parent until the viewer's control row takes it, so it never shows alone.
        # Short labels keep the row, with Pop out, on one line at the smallest window.
        self._clip_to_hop_check = QCheckBox("Clip")
        self._clip_to_hop_check.setAccessibleName("Clip to hop")
        self._clip_to_hop_check.setChecked(True)
        self._clip_to_hop_check.toggled.connect(self._apply_clip)
        self._set_clip_source(None)
        self._view_hop_button = QPushButton("View hop")
        self._view_hop_button.clicked.connect(self._view_hop)
        self._update_view_hop_button()
        # Off when the page opens; like Clip, a session choice.
        self._show_copies_check = QCheckBox("Show copies")
        self._show_copies_check.setAccessibleName("Show copies")
        self._show_copies_check.toggled.connect(self._apply_copies)
        self._set_copies_source(None)

        # The finished band's image stepper, which joins the viewer's control row (so it
        # goes with the viewer into the pop-out window); hidden without a band.
        self._band_controls = QWidget(column)
        stepper_row = QHBoxLayout(self._band_controls)
        stepper_row.setContentsMargins(0, 0, 0, 0)
        stepper_row.setSpacing(form_spacing())
        self._preview_prev_button, self._preview_position_label, self._preview_next_button = (
            _build_image_stepper(self._band_controls, self._step_preview)
        )
        stepper_row.addWidget(self._preview_prev_button)
        stepper_row.addWidget(self._preview_position_label)
        stepper_row.addWidget(self._preview_next_button)
        self._band_controls.setVisible(False)
        return column

    def _build_band_profile_panel(self) -> QWidget:
        """The finished band's reaction profile and its export, shown on the step card."""

        panel = QWidget(self)
        self._band_profile_panel = panel
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        panel_layout.setSpacing(SPACING.xs)
        self._profile_plot = _BandProfilePlot(panel)
        self._profile_plot.point_selected.connect(self._apply_preview_index)
        panel_layout.addWidget(self._profile_plot, 1)
        # The selected image's readout and the export share a row under the plot.
        readout_row = QHBoxLayout()
        readout_row.setContentsMargins(0, 0, 0, 0)
        readout_row.setSpacing(form_spacing())
        self._preview_summary = ElidingLabel("", panel)
        self._preview_summary.setAccessibleName("Selected image")
        style_hint_text(self._preview_summary)
        readout_row.addWidget(self._preview_summary, 1)
        self._export_profile_button = QPushButton(_EXPORT_PROFILE_TEXT, panel)
        self._export_profile_button.setAccessibleName("Export reaction profile")
        self._export_profile_button.clicked.connect(self._export_profile)
        readout_row.addWidget(self._export_profile_button)
        panel_layout.addLayout(readout_row)
        panel.setVisible(False)
        return panel

    def _restore_card_width(self) -> None:
        default = self.fontMetrics().averageCharWidth() * _DEFAULT_CARD_WIDTH_CHARS
        raw_value = self._settings.value(CARD_WIDTH_SETTINGS_KEY, default)
        try:
            width = int(raw_value)
        except (TypeError, ValueError):
            width = default
        if width <= 0:
            width = default
        total = max(self._lower_splitter.width(), self.width())
        self._lower_splitter.setSizes([max(total - width, 1), width])

    def _on_lower_splitter_moved(self, _position: int, _index: int) -> None:
        # Only a drag lands here; setSizes() does not.
        self._settings.setValue(CARD_WIDTH_SETTINGS_KEY, self._hop_card.width())

    def _viewer_hint(self) -> str:
        """What the empty viewer says with no hop current: nothing while there are no hops."""

        return _SELECT_A_HOP_HINT if self._source_rows else ""

    def _refresh_card_empty_state(self) -> None:
        """Show the card's empty state, and the empty viewer's hint, when no hop is current."""

        if self._inspected[0]:
            return
        if self._preview_viewer is None:
            self._preview_viewer_placeholder.setText(self._viewer_hint())
        elif not self.shows_band():
            self._preview_viewer.set_empty_message(self._viewer_hint())
        # With hops, the viewer's hint asks for one; the card stays blank so it is said once.
        if self._source_rows:
            self._hop_card.set_model(HopCardModel())
        else:
            self._hop_card.set_model(HopCardModel.empty(NO_HOPS_TEXT))

    # -- endpoints ---------------------------------------------------------

    def set_endpoints(
        self,
        *,
        reactant: EnergyBarrierEndpointRow | None,
        product: EnergyBarrierEndpointRow | None,
        has_project: bool = True,
        has_eligible_endpoints: bool | None = None,
        max_path_length_text: str = "",
        preserve_edits: bool = False,
    ) -> None:
        """Remember the chosen initial and final stopping sites for the Add hops dialog."""

        self._endpoints = AddHopsEndpoints(
            reactant_key=reactant.key.strip() if reactant is not None else "",
            reactant_label=reactant.label if reactant is not None else "",
            product_key=product.key.strip() if product is not None else "",
            product_label=product.label if product is not None else "",
            has_project=bool(has_project),
            has_eligible_endpoints=(
                bool(reactant is not None or product is not None)
                if has_eligible_endpoints is None
                else bool(has_eligible_endpoints)
            ),
            max_path_length_text=max_path_length_text,
            symmetry_note=self._endpoints.symmetry_note,
            counterpart_notes=self._endpoints.counterpart_notes,
        )
        self._add_hops_button.setEnabled(bool(has_project))
        if self._add_hops_dialog is not None:
            self._add_hops_dialog.set_endpoints(self._endpoints, preserve_edits=preserve_edits)

    def set_path_symmetry_note(self, text: str) -> None:
        """Say in the Add hops dialog which symmetry groups the hops; empty hides it."""

        self._endpoints = dataclasses.replace(self._endpoints, symmetry_note=text)
        if self._add_hops_dialog is not None:
            self._add_hops_dialog.set_endpoints(self._endpoints, preserve_edits=True)

    def set_magnetic_counterpart_notes(self, notes: Sequence[CounterpartNote]) -> None:
        """Say in the Add hops dialog which sites have magnetic counterparts not in the catalogue."""

        self._endpoints = dataclasses.replace(self._endpoints, counterpart_notes=tuple(notes))
        if self._add_hops_dialog is not None:
            self._add_hops_dialog.set_endpoints(self._endpoints, preserve_edits=True)

    def selected_endpoint_keys(self) -> tuple[str, str]:
        return (self._endpoints.reactant_key, self._endpoints.product_key)

    # -- rows --------------------------------------------------------------

    def set_sources(self, rows: list[EnergyBarrierSourceRow]) -> None:
        """Show ``rows``, keeping the selected hops; unchanged rows skip the rebuild."""

        rows = list(rows)
        if self._source_rows_valid and rows == self._source_rows:
            return
        self._source_rows_valid = True
        selected = set(self.selected_source_keys())
        current_key = self._current_row_key()
        self._sources_group.setTitle(f"Hops ({len(rows)})" if rows else "Hops")
        self._set_source_rows(rows)
        self._select_source_keys(selected, current_key=current_key)
        self._cap_path_table_height()
        self._update_inspected_path()
        self._refresh_card_empty_state()

    def source_row_values(self, row: EnergyBarrierSourceRow) -> tuple[str, ...]:
        hop = f"{row.hop} · {row.path_length}" if row.path_length else row.hop
        return (
            hop,
            row.status,
            row.barrier_forward,
            row.barrier_forward_zpe,
            row.barrier_reverse,
            # No method yet: the same dash as the other empty cells.
            row.method or NO_VALUE_TEXT,
        )

    def source_row_label(self, row: EnergyBarrierSourceRow) -> str:
        return row.hop

    def create_source_row_cells(self, row_index: int, row: EnergyBarrierSourceRow) -> None:
        table = self._sources_table
        tooltip = _path_row_tooltip(row)
        for column in range(table.columnCount()):
            item = table.item(row_index, column)
            if item is not None:
                item.setToolTip(tooltip)

        configure_button = table.cellWidget(row_index, self._SOURCE_CONFIGURE_COLUMN)
        if isinstance(configure_button, QPushButton):
            if row.stale:
                configure_button.setEnabled(False)
                configure_button.setToolTip(
                    row.stale_reason or "This hop's endpoints are stale and cannot be configured."
                )
            elif row.saddle_stale:
                style_workflow_configure_button(
                    configure_button,
                    workflow_label=self._SOURCE_WORKFLOW_LABEL,
                    configured=row.configured,
                    locked=False,
                )
        self._create_path_remove_button(row_index, row)

    def _create_path_remove_button(self, row_index: int, row: EnergyBarrierSourceRow) -> None:
        table = self._sources_table
        remove_button = SelectionSnapshotToolButton(table)
        remove_button.selection_snapshot_key = row.key
        remove_button.setIcon(icon("remove"))
        remove_button.setAutoRaise(True)
        name_row_control(remove_button, "Remove", self.source_row_label(row), row=row_index)
        remove_button.setToolTip("Remove this hop and any NEB job it has from Energy Barriers.")
        remove_button.clicked.connect(
            lambda _checked=False, btn=remove_button, key=row.key: run_guarded_action(
                "removing hops", self._on_path_remove_button_clicked, btn, key, parent=self
            )
        )
        table.setCellWidget(row_index, self._SOURCE_REMOVE_COLUMN, remove_button)

    def source_row_is_configurable(self, row: EnergyBarrierSourceRow) -> bool:
        return bool(row.key and not row.stale)

    def reapply_source_row_colors(self) -> None:
        table = getattr(self, "_sources_table", None)
        if table is None:
            return
        warning_brush = QBrush(QColor(current_palette().warning))
        with QSignalBlocker(table):
            for row_index, row in enumerate(getattr(self, "_source_rows", ())):
                for column in range(table.columnCount()):
                    item = table.item(row_index, column)
                    if item is None:
                        continue
                    if column == self._SOURCE_STATUS_COLUMN:
                        stale = row.stale or row.saddle_stale
                        item.setForeground(warning_brush if stale else status_brush(row.status))
                    elif row.stale:
                        item.setForeground(muted_text_brush())
                    else:
                        item.setForeground(QBrush())

    def _source_row_status(self, row: int) -> str:
        if 0 <= row < len(self._source_rows):
            entry = self._source_rows[row]
            if entry.stale or entry.saddle_stale:
                return STALE_ROW_STATUS
        return super()._source_row_status(row)

    def _configure_menu_rule(self) -> dict[str, Any]:
        return {
            "configurable_row": lambda row: (
                0 <= row < len(self._source_rows) and not self._source_rows[row].stale
            ),
            "not_configurable_reason": lambda _rows: (
                "Stale hops whose endpoints were reclassified cannot be configured."
            ),
        }

    def row_for_key(self, key: str) -> EnergyBarrierSourceRow | None:
        """The row of hop ``key``, or ``None``."""

        for row in self._source_rows:
            if row.key == key:
                return row
        return None

    def row_status_for_key(self, key: str) -> str:
        """The status the run, cancel and inspect rules read for hop ``key``."""

        for index, row in enumerate(self._source_rows):
            if row.key == key:
                return self._source_row_status(index)
        return ""

    def _keys_can_choose_saddle(self, keys: Sequence[str]) -> bool:
        matched = [row for key in keys if (row := self.row_for_key(key)) is not None]
        return any(row_can_choose_saddle(row) for row in matched)

    def _key_can_promote_peak(self, key: str) -> bool:
        row = self.row_for_key(key)
        return bool(row is not None and row.can_promote_peak)

    def _emit_choose_saddle(self, keys: Sequence[str]) -> None:
        eligible = [
            key
            for key in dict.fromkeys(keys)
            if (row := self.row_for_key(key)) is not None and row_can_choose_saddle(row)
        ]
        if eligible:
            self.choose_saddle_requested.emit(eligible)

    def refresh_source_actions(self, selected_rows: Sequence[EnergyBarrierSourceRow]) -> None:
        if selected_rows and all(row.stale for row in selected_rows):
            self._batch_configure_button.setEnabled(False)

    def _current_row_key(self) -> str:
        table = self._sources_table
        row = table.currentRow()
        if 0 <= row < len(self._source_rows):
            return self._source_rows[row].key
        return ""

    def _select_source_keys(self, keys: set[str], *, current_key: str = "") -> None:
        """Select the rows ``keys`` name without announcing it, then refresh the actions."""

        table = self._sources_table
        model = table.selectionModel()
        previous = table.blockSignals(True)
        previous_model = model.blockSignals(True)
        try:
            table.clearSelection()
            for row_index, row in enumerate(self._source_rows):
                if row.key == current_key:
                    model.setCurrentIndex(
                        table.model().index(row_index, 0), model.SelectionFlag.NoUpdate
                    )
                if row.key in keys:
                    model.select(
                        table.model().index(row_index, 0),
                        model.SelectionFlag.Select | model.SelectionFlag.Rows,
                    )
        finally:
            model.blockSignals(previous_model)
            table.blockSignals(previous)
        table.viewport().update()
        self._update_actions()
        self._sources_feedback.refresh()

    def _cap_path_table_height(self) -> None:
        fit_table_height_to_rows(
            self._sources_table,
            minimum_rows=1,
            maximum_rows=_VISIBLE_HOP_ROWS,
        )

    def _on_path_selection_changed(self) -> None:
        self._update_actions()
        self._update_inspected_path()

    def _inspected_row(self) -> EnergyBarrierSourceRow | None:
        """The current row while it is selected, else the first selected row."""

        selected = self._selected_source_rows()
        if not selected:
            return None
        current_key = self._current_row_key()
        for row in selected:
            if row.key == current_key:
                return row
        return selected[0]

    def _update_inspected_path(self) -> None:
        """Ask for the current hop when it, its band, saddle or barriers changed."""

        row = self._inspected_row()
        if row is not None:
            inspected: tuple[str, ...] = (
                row.key,
                row.band_key,
                row.hop,
                row.saddle_seed,
                row.barrier_forward_zpe,
                row.inspector_revision,
            )
        else:
            inspected = ("", "", "", "", "", "")
        if inspected != self._inspected:
            self._inspected = inspected
            self.path_selected.emit(inspected[0])
            self._refresh_card_empty_state()

    # -- viewer ------------------------------------------------------------

    def set_path_preview(
        self,
        *,
        structure: Structure,
        start_cartesian: Sequence[float],
        end_cartesian: Sequence[float],
        saddle_cartesian: Sequence[float] | None = None,
        copies: HopCopies | None = None,
    ) -> None:
        """Show a hop without a band: the pristine supercell, framed on the hop.

        The endpoints are marked, an arrow runs between them (through the linked
        saddle's diamond when there is one), and the camera frames the unwrapped
        hop. While ``Clip`` is ticked only the atoms near the hop show at
        full strength. ``Reset view`` frames the whole cell. ``copies`` finds the
        hop's symmetry copies from its start and end, which ``Show copies`` draws.
        """

        self._clear_band()
        self._popout_viewer_button.setEnabled(True)
        start = tuple(float(value) for value in start_cartesian)
        end = tuple(float(value) for value in end_cartesian)
        saddle = (
            tuple(float(value) for value in saddle_cartesian)
            if saddle_cartesian is not None
            else None
        )
        self._hop_shown = (start, end, saddle)
        self._update_view_hop_button()
        path = [start, end] if saddle is None else [start, saddle, end]
        self._set_clip_source(partial(_images_near_hop, structure, path))
        self._set_copies_source(partial(copies, start, end) if copies is not None else None)
        points, lines = _hop_overlays(start, end, saddle=saddle)
        viewer = self._ensure_preview_viewer()
        with viewer.batch_update():
            viewer.set_structure(structure)
            viewer.select_atoms([])
            viewer.set_atom_focus(self._clip_focus())
            viewer.set_point_overlays(points)
            viewer.set_line_overlays(self._copy_lines() + lines)
            self._frame_shown_hop(viewer)

    def set_neb_preview(
        self,
        *,
        image_rows: list[EnergyBarrierPreviewImageRow],
        structures: list[Structure],
        selected_index: int = 0,
        path_name: Callable[[], str] = str,
        provenance: Callable[[], ExportProvenance] = ExportProvenance,
        copies: HopCopies | None = None,
    ) -> None:
        """Show a finished band: its images in the viewer, its profile and stepper below.

        What ``path_name`` (the hop as the page names it) and ``provenance``
        return when the user exports heads the band's profile export. ``copies``
        finds the symmetry copies of the band's hop, from the muon's first and
        last positions, which ``Show copies`` draws as straight arrows.
        """

        if not image_rows or not structures:
            self.clear_neb_preview(message="The band has no images to show.")
            return
        self._preview_rows = list(image_rows)
        self._preview_path_name = path_name
        self._preview_provenance = provenance
        self._preview_structures, self._preview_trail = _band_with_muon_track(structures)
        self._set_clip_source(
            partial(_images_near_band, list(self._preview_structures), list(self._preview_trail))
            if len(self._preview_trail) >= 2
            else None
        )
        trail = self._preview_trail
        self._set_copies_source(
            partial(copies, trail[0], trail[-1]) if copies is not None and len(trail) >= 2 else None
        )
        self._update_view_hop_button()
        self._preview_reset_pending = True
        self._ensure_preview_viewer()
        self._band_controls.setVisible(True)
        self._band_profile_panel.setVisible(True)
        self._profile_plot.set_profile(self._preview_rows, selected_index=selected_index)
        self._update_export_profile_button()
        self._apply_preview_index(selected_index)

    def clear_neb_preview(self, *, message: str | None = None) -> None:
        """Empty the viewer; ``message`` says why when a hop is current."""

        self._clear_band()
        self._update_view_hop_button()
        self._set_clip_source(None)
        self._set_copies_source(None)
        self._popout_viewer_button.setEnabled(self._viewer_popout_window is not None)
        empty_message = self._viewer_hint() if message is None else message
        if self._preview_viewer is None:
            self._preview_viewer_placeholder.setText(empty_message)
        else:
            self._preview_viewer.set_empty_message(empty_message)
            with self._preview_viewer.batch_update():
                self._preview_viewer.set_point_overlays(None)
                self._preview_viewer.set_line_overlays(None)
                self._preview_viewer.set_structure(None)

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        super().changeEvent(event)
        if is_theme_change_event(event):
            self._recolour_hop_overlays()

    def _recolour_hop_overlays(self) -> None:
        """Draw the hop's overlays again in the theme's colours; the camera stays."""

        viewer = self._preview_viewer
        if viewer is None or not viewer.has_structure():
            return
        trail = self._preview_trail
        if self._preview_rows and trail:
            index = min(self._preview_index, len(trail) - 1)
            points, lines = _hop_overlays(trail[0], trail[-1], trail=trail, current=trail[index])
        elif self._hop_shown is not None:
            start, end, saddle = self._hop_shown
            points, lines = _hop_overlays(start, end, saddle=saddle)
        else:
            return
        with viewer.batch_update():
            viewer.set_point_overlays(points)
            viewer.set_line_overlays(self._copy_lines() + lines)

    def _set_clip_source(
        self, source: Callable[[], list[tuple[int, tuple[int, int, int]]] | None] | None
    ) -> None:
        """Hold what finds the atom images near what the viewer shows; ``None`` says why not.

        The images are found the first time ``Clip`` needs them, so an
        unticked box costs nothing.
        """

        self._clip_source = source
        self._clip_images = None
        available = source is not None
        self._clip_to_hop_check.setEnabled(available)
        self._clip_to_hop_check.setToolTip(
            _CLIP_TO_HOP_TOOLTIP if available else _CLIP_TO_HOP_UNAVAILABLE_TOOLTIP
        )

    def _clip_focus(self) -> list[tuple[int, tuple[int, int, int]]] | None:
        """The images the viewer draws at full strength: all of them unless clipped.

        A hop with no atom near it clips to none, which ghosts every atom.
        """

        if self._clip_source is None or not self._clip_to_hop_check.isChecked():
            return None
        if self._clip_images is None:
            self._clip_images = self._clip_source()
        return self._clip_images

    def _apply_clip(self) -> None:
        viewer = self._preview_viewer
        if viewer is not None and viewer.has_structure():
            viewer.set_atom_focus(self._clip_focus())

    def _hop_to_frame(self) -> tuple[_Point, _Point, list[_Point]] | None:
        """The ends of the hop or band shown, and what else its view keeps inside."""

        trail = self._preview_trail
        if trail:
            return trail[0], trail[-1], trail
        # A band without a track is not the hop shown before it.
        if self._preview_rows or self._hop_shown is None:
            return None
        start, end, saddle = self._hop_shown
        return start, end, [] if saddle is None else [saddle]

    def _frame_shown_hop(self, viewer: AtomicStructureViewer) -> None:
        hop = self._hop_to_frame()
        if hop is not None:
            _frame_hop(viewer, *hop)

    def _update_view_hop_button(self) -> None:
        available = self._hop_to_frame() is not None
        self._view_hop_button.setEnabled(available)
        self._view_hop_button.setToolTip(
            _VIEW_HOP_TOOLTIP if available else _VIEW_HOP_UNAVAILABLE_TOOLTIP
        )

    def _view_hop(self) -> None:
        """Look at the hop as when it was first shown, however the view was turned since."""

        viewer = self._preview_viewer
        if viewer is None or not viewer.has_structure():
            return
        with viewer.batch_update():
            # The side to look across from is the one nearest the camera, so start
            # from where a newly shown structure does.
            viewer.reset_view()
            self._frame_shown_hop(viewer)

    def _set_copies_source(
        self, source: Callable[[], Sequence[tuple[_Point, _Point]]] | None
    ) -> None:
        """Hold what finds the symmetry copies of the hop shown; ``None`` says why not.

        The copies are found the first time ``Show copies`` needs them, so an
        unticked box costs nothing.
        """

        self._copies_source = source
        self._copies = None
        self._show_copies_check.setEnabled(source is not None)
        self._update_copies_tooltip()

    def _hop_copies(self) -> list[tuple[_Point, _Point]]:
        """The copies ``Show copies`` draws: none unless it is ticked."""

        if self._copies_source is None or not self._show_copies_check.isChecked():
            return []
        if self._copies is None:
            self._copies = list(self._copies_source())
            self._update_copies_tooltip()
        return self._copies

    def _update_copies_tooltip(self) -> None:
        check = self._show_copies_check
        if self._copies_source is None:
            check.setToolTip(_CLIP_TO_HOP_UNAVAILABLE_TOOLTIP)
        elif self._copies is None or not check.isChecked():
            check.setToolTip(_SHOW_COPIES_TOOLTIP)
        else:
            check.setToolTip(hop_copies_text(len(self._copies)))

    def _copy_lines(self) -> list[dict[str, Any]]:
        """A thin, faint arrow for each copy, listed before the hop's so it draws over them."""

        colour = structure_overlay_colours().path_copy
        return [
            {
                "start": start,
                "end": end,
                "color": colour,
                "width": _HOP_COPY_WIDTH,
                "alpha": _HOP_COPY_ALPHA,
                "arrow": True,
                "on_top": True,
            }
            for start, end in self._hop_copies()
        ]

    def _apply_copies(self) -> None:
        self._hop_copies()
        self._update_copies_tooltip()
        self._recolour_hop_overlays()

    def shows_band(self) -> bool:
        """Whether a finished band shows: its stepper with the viewer, its profile on the card."""

        return not self._band_controls.isHidden()

    def _clear_band(self) -> None:
        self._hop_shown = None
        self._preview_rows = []
        self._preview_trail = []
        self._preview_structures = []
        self._preview_index = 0
        self._preview_reset_pending = True
        self._preview_position_label.setText("")
        self._preview_summary.setText("")
        self._preview_prev_button.setEnabled(False)
        self._preview_next_button.setEnabled(False)
        self._preview_path_name = str
        self._preview_provenance = ExportProvenance
        self._profile_plot.clear_profile()
        self._band_controls.setVisible(False)
        self._band_profile_panel.setVisible(False)
        self._update_export_profile_button()

    def _update_export_profile_button(self) -> None:
        available = self._profile_plot.point_count() > 0
        self._export_profile_button.setEnabled(available)
        self._export_profile_button.setToolTip(
            _EXPORT_PROFILE_TOOLTIP if available else _EXPORT_PROFILE_UNAVAILABLE_TOOLTIP
        )

    def _export_profile(self) -> None:
        """Save the shown band's profile, the plotted numbers, as ``.dat`` or ``.csv``."""

        rows = self._profile_plot.rows()
        if not rows:
            return
        path_name = self._preview_path_name()
        path = ask_save_path(
            self,
            "Export reaction profile",
            f"{file_stem(path_name) or 'neb'}_profile{DAT_FORMAT.suffix}",
            (DAT_FORMAT, CSV_FORMAT),
        )
        if path is None:
            return
        provenance = self._preview_provenance()
        if not write_export(
            self,
            path,
            lambda target: write_table_export(
                band_profile_export(rows, path_name=path_name, provenance=provenance), target
            ),
        ):
            return
        report_export_saved(self, path)

    # -- removal -----------------------------------------------------------

    def set_row_remover(self, remover: RowRemover) -> None:
        """Remove hops through ``remover`` (the controller's ``remove_keys``)."""

        self._row_remover = remover

    def _path_removal_statuses(
        self, matched: Sequence[tuple[int, EnergyBarrierSourceRow]]
    ) -> list[str]:
        return [
            "ready" if row.stale or row.saddle_stale else self._source_row_status(index)
            for index, row in matched
        ]

    def _confirm_path_removal(self, keys: Sequence[str]) -> bool:
        remover = self._row_remover
        if remover is None:
            return False
        rows_by_key = {row.key: (index, row) for index, row in enumerate(self._source_rows)}
        matched = [rows_by_key[key] for key in keys if key in rows_by_key]
        if not matched:
            return False
        return confirm_removal_with_jobs(
            self,
            len(matched),
            self._path_removal_statuses(matched),
            remover.cancelled_job_count(keys),
            noun=("hop", "hops"),
            submitted_jobs=remover.submitted_job_count(keys),
            note=remover.removal_note(keys),
        )

    def _path_removal_consequence(self, keys: Sequence[str]) -> str:
        remover = self._row_remover
        if remover is None:
            return ""
        rows_by_key = {row.key: (index, row) for index, row in enumerate(self._source_rows)}
        matched = [rows_by_key[key] for key in keys if key in rows_by_key]
        if not matched:
            return ""
        statuses = self._path_removal_statuses(matched)
        cancelling = remover.cancelled_job_count(keys)
        submitted_jobs = remover.submitted_job_count(keys)
        displayed_submitted = max(
            cancelling
            + sum(
                workflow_row_has_submitted_job(status)
                and status not in ACTIVE_WORKFLOW_ROW_STATUSES
                for status in statuses
            ),
            sum(workflow_row_has_submitted_job(status) for status in statuses),
        )
        parts = [cancelled_jobs_text(cancelling)]
        settled = max(submitted_jobs, displayed_submitted) - cancelling
        if settled > 0:
            parts.append(submitted_jobs_text(settled))
        parts.append(remover.removal_note(keys))
        said = " ".join(part for part in parts if part)
        return said[:1].lower() + said[1:] if said else ""

    def _execute_path_removal(self, keys: Sequence[str]) -> None:
        remover = self._row_remover
        if remover is None:
            return
        rows_by_key = {row.key: index for index, row in enumerate(self._source_rows)}
        targets = [(rows_by_key[key], key) for key in dict.fromkeys(keys) if key in rows_by_key]
        if not targets:
            return
        target_keys = [key for _row, key in targets]
        remover.remove_keys(target_keys)
        remaining = {row.key for row in self._source_rows}
        gone = [row for row, key in targets if key not in remaining]
        if gone:
            focus_table_after_removal(self._sources_table, gone[0])

    def _on_path_remove_button_clicked(self, button: SelectionSnapshotToolButton, key: str) -> None:
        if self._row_remover is None:
            return
        snapshot_keys = [
            row_key
            for row in button.selection_snapshot_rows
            if (row_key := self._source_key_at_row(row)) is not None
        ]
        target_keys = resolve_target_keys(
            button,
            clicked_key=key,
            snapshot_keys=snapshot_keys,
            eligibility=lambda candidate: any(row.key == candidate for row in self._source_rows),
            parent=self,
            action="Remove",
            confirm_unprompted=lambda: self._confirm_path_removal([key]),
            consequence=self._path_removal_consequence,
        )
        if target_keys:
            self._execute_path_removal(target_keys)

    def _delete_selected_sources(self) -> None:
        """Remove the selected hops after confirming, then put the focus on the table."""

        remover = self._row_remover
        table = self._sources_table
        selected_rows = sorted(
            row
            for row in {index.row() for index in table.selectedIndexes()}
            if 0 <= row < len(self._source_rows)
        )
        keys = [self._source_rows[row].key for row in selected_rows]
        if remover is None or not keys:
            return
        if not self._confirm_path_removal(keys):
            return
        self._execute_path_removal(keys)

    # -- band stepping and the pop-out viewer ------------------------------

    def _step_preview(self, delta: int) -> None:
        if self._preview_rows:
            self._apply_preview_index(self._preview_index + delta)

    def _apply_preview_index(self, index: int) -> None:
        if not self._preview_rows or not self._preview_structures:
            self.clear_neb_preview(message="")
            return
        clamped = max(0, min(index, len(self._preview_rows) - 1, len(self._preview_structures) - 1))
        self._preview_index = clamped

        row = self._preview_rows[clamped]
        structure = self._preview_structures[clamped]
        summary_text = f"{row.distance} along the band  ·  E − E₀ {row.energy}"
        self._preview_summary.setText(summary_text)
        self._preview_summary.setToolTip(summary_text)
        self._profile_plot.set_selected_index(clamped)
        self._preview_position_label.setText(f"Image {clamped + 1} / {len(self._preview_rows)}")
        self._preview_prev_button.setEnabled(clamped > 0)
        self._preview_next_button.setEnabled(clamped < len(self._preview_rows) - 1)
        self._popout_viewer_button.setEnabled(True)
        preview_viewer = self._ensure_preview_viewer()
        trail = self._preview_trail
        if self._preview_reset_pending:
            # A new NEB result: load fresh, framed on the band's hop like a hop before
            # its band, with its endpoints, trail and muon drawn over the atoms.
            with preview_viewer.batch_update():
                preview_viewer.set_structure(structure)
                preview_viewer.select_atoms(_muon_atom_indexes(structure))
                preview_viewer.set_atom_focus(self._clip_focus())
                points, lines = _hop_overlays(
                    trail[0] if trail else None,
                    trail[-1] if trail else None,
                    trail=trail,
                    current=trail[clamped] if clamped < len(trail) else None,
                )
                preview_viewer.set_point_overlays(points)
                preview_viewer.set_line_overlays(self._copy_lines() + lines)
                self._frame_shown_hop(preview_viewer)
            self._preview_reset_pending = False
        else:
            # Scrubbing along one band: move the atoms and the muon, keep camera and zoom.
            with preview_viewer.batch_update():
                preview_viewer.update_structure_geometry_preserving_view(structure)
                # The images kept are the band's, so none come or go from frame to
                # frame; an image loaded afresh gets them back here.
                preview_viewer.set_atom_focus(self._clip_focus())
                points, lines = _hop_overlays(
                    trail[0] if trail else None,
                    trail[-1] if trail else None,
                    trail=trail,
                    current=trail[clamped] if clamped < len(trail) else None,
                )
                preview_viewer.set_point_overlays(points)
                # An image the viewer cannot move into place loads afresh, which
                # clears the trail and the muon's highlight: put them back.
                if lines and not preview_viewer.has_line_overlays():
                    preview_viewer.select_atoms(_muon_atom_indexes(structure))
                    preview_viewer.set_line_overlays(self._copy_lines() + lines)

    def shutdown(self) -> None:
        """Tear down the 3D viewers, the dialogs and the explorer's background timers."""

        self.disposing.emit()
        if self._add_hops_dialog is not None:
            self._add_hops_dialog.reject()
        self._choose_dialog.close()
        self._choose_dialog.explorer.shutdown()
        self._shutdown_preview_viewer()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        self.shutdown()
        super().closeEvent(event)

    def _ensure_preview_viewer(self) -> AtomicStructureViewer:
        if self._preview_viewer is not None:
            return self._preview_viewer

        viewer = AtomicStructureViewer()
        viewer.setAccessibleName("Hop viewer")
        viewer.set_compact_chrome(True)
        viewer.add_control_widget(self._view_hop_button)
        viewer.add_control_widget(self._clip_to_hop_check)
        viewer.add_control_widget(self._popout_viewer_button)
        # After Pop out, so Clip and Pop out keep the first line at the smallest
        # window and Show copies wraps onto its own.
        viewer.add_control_widget(self._show_copies_check)
        viewer.add_control_widget(self._band_controls)
        column_layout = self._viewer_column.layout()
        column_layout.replaceWidget(self._preview_viewer_placeholder, viewer)
        column_layout.setStretchFactor(viewer, 3)
        self._preview_viewer_placeholder.deleteLater()
        self._preview_viewer = viewer
        self._refresh_tab_order()
        return viewer

    def _refresh_tab_order(self) -> None:
        """Chain Tab in screen order again now, or on the next show."""

        if self.isVisible():
            set_screen_tab_order(self)
        else:
            self._tab_order_dirty = True

    def _toggle_viewer_popout(self) -> None:
        if self._viewer_popout_window is not None:
            self._viewer_popout_window.close()
            return
        viewer = self._ensure_preview_viewer()
        window = _ViewerPopoutWindow(self)
        placeholder = QLabel(
            "The structure viewer is open in its own window.\nClose that window or click "
            "Restore viewer to dock it back here."
        )
        placeholder.setWordWrap(True)
        placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        style_hint_text(placeholder)
        self._viewer_popout_placeholder = placeholder
        column_layout = self._viewer_column.layout()
        column_layout.replaceWidget(viewer, placeholder)
        column_layout.setStretchFactor(placeholder, 3)
        window.take_viewer(viewer)
        viewer.show()
        window.closing.connect(self._restore_viewer_from_popout)
        window.resize(960, 720)
        window.show()
        self._viewer_popout_window = window
        self._popout_viewer_button.setText("Restore viewer")
        self._popout_viewer_button.setAccessibleName("Restore viewer")
        self._popout_viewer_button.setToolTip(_RESTORE_VIEWER_TOOLTIP)

    def _restore_viewer_from_popout(self) -> None:
        window = self._viewer_popout_window
        if window is None:
            return
        self._viewer_popout_window = None
        viewer = self._preview_viewer
        placeholder = self._viewer_popout_placeholder
        self._viewer_popout_placeholder = None
        if viewer is not None and placeholder is not None:
            # Taken out of the window first: PySide ties Python objects to the parent it
            # last saw, so deleting the window would kill the viewer's layout items.
            viewer.setParent(None)
            column_layout = self._viewer_column.layout()
            column_layout.replaceWidget(placeholder, viewer)
            column_layout.setStretchFactor(viewer, 3)
            placeholder.deleteLater()
            viewer.show()
        self._popout_viewer_button.setText("Pop out")
        self._popout_viewer_button.setAccessibleName("Pop out viewer")
        self._popout_viewer_button.setToolTip(_POP_OUT_TOOLTIP)
        self._popout_viewer_button.setEnabled(viewer is not None and viewer.has_structure())
        window.deleteLater()
        if self.isVisible():
            set_screen_tab_order(self)
            # The button left with the viewer and is back on the page: the keyboard
            # follows it, so Tab carries on from where the viewer was docked.
            self.window().activateWindow()
            if self._popout_viewer_button.isEnabled():
                self._popout_viewer_button.setFocus(Qt.FocusReason.OtherFocusReason)

    def _shutdown_preview_viewer(self) -> None:
        if self._viewer_popout_window is not None:
            self._viewer_popout_window.close()
        if self._preview_viewer is None:
            return
        try:
            self._preview_viewer.shutdown()
        except RuntimeError:
            pass
        self._preview_viewer = None


def row_can_choose_saddle(row: EnergyBarrierSourceRow) -> bool:
    """Whether a hop's saddle or NEB seed can change: it is not stale and its NEB is not active.

    The rule is :attr:`~mufinder.services.energy_barrier_hops.HopRowState.can_change_saddle`,
    which the step card reads from the hop's projection.
    """

    return HopRowState(row.status, stale=row.stale).can_change_saddle


def _path_row_tooltip(row: EnergyBarrierSourceRow) -> str:
    """Return the multi-line tooltip for one row of the ``Hops`` table."""

    # The Hop column elides a long name, so the tooltip leads with it in full.
    lines: list[str] = [row.hop]
    if row.path_length:
        lines.append(f"Length: {row.path_length}")
    if row.saddle_seed:
        lines.append(f"Saddle / seed: {row.saddle_seed}")
    if row.farms:
        lines.append(f"Farms: {row.farms}")
    if row.tooltip:
        lines.append(row.tooltip)
    else:
        if row.stale_reason:
            lines.append(row.stale_reason)
        if row.delta_energy and row.delta_energy != NO_VALUE_TEXT:
            lines.append(f"Endpoint ΔE: {row.delta_energy}")
        if row.transition_state_file:
            lines.append(f"Trajectory file: {row.transition_state_file}")
    return "\n".join(lines)


_Point = tuple[float, float, float]
#: Finds a hop's symmetry copies from its start and end (Å), as (start, end) pairs.
HopCopies = Callable[[_Point, _Point], Sequence[tuple[_Point, _Point]]]


def hop_copies_text(count: int) -> str:
    """What ``Show copies`` says of the copies it draws."""

    if count == 0:
        return "No other copies of this hop"
    return f"{plural(count, 'copy', 'copies')} of this hop"


#: The hop's endpoint markers, the band's muon and the linked saddle's diamond (Å).
_HOP_ENDPOINT_RADIUS = 0.3
_HOP_MUON_RADIUS = 0.34
_HOP_SADDLE_RADIUS = 0.34
#: The hop arrow's width, in pixels: wide enough to read over atoms in both themes.
_HOP_ARROW_WIDTH = 9.0
#: The least margin of host round a framed hop, in Å; a longer hop gets its length.
_HOP_FRAME_MARGIN_ANG = 1.5
#: The least room between any framed point (an endpoint, the saddle, the band's track)
#: and the edge of the view, in Å.
_HOP_FRAME_EDGE_ANG = 0.5


def _hop_overlays(
    start: _Point | None,
    end: _Point | None,
    *,
    saddle: _Point | None = None,
    trail: Sequence[_Point] = (),
    current: _Point | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The viewer's point and line overlays for a hop, all drawn over the atoms.

    The endpoints are marked and an arrow runs between them, through ``saddle``'s
    diamond when there is one; with a band, ``trail`` (the muon's position in each
    image) replaces the straight arrow and ``current`` marks the muon shown.
    """

    colours = structure_overlay_colours()
    points: list[dict[str, Any]] = []
    lines: list[dict[str, Any]] = []
    for position, colour in ((start, colours.path_start), (end, colours.path_end)):
        if position is not None:
            points.append(
                {
                    "positions": [position],
                    "colors": [colour],
                    "radii": [_HOP_ENDPOINT_RADIUS],
                    "shape": "sphere",
                    "on_top": True,
                }
            )
    if saddle is not None:
        points.append(
            {
                "positions": [saddle],
                "colors": [colours.transition_state_marker],
                "radii": [_HOP_SADDLE_RADIUS],
                "shape": "diamond",
                "on_top": True,
            }
        )
    if current is not None:
        points.append(
            {
                "positions": [current],
                "colors": [colours.muon],
                "radii": [_HOP_MUON_RADIUS],
                "shape": "sphere",
                "on_top": True,
            }
        )
    if len(trail) >= 2:
        legs = list(zip(trail[:-1], trail[1:]))
    elif start is not None and end is not None:
        legs = [(start, saddle), (saddle, end)] if saddle is not None else [(start, end)]
    else:
        legs = []
    for index, (leg_start, leg_end) in enumerate(legs):
        lines.append(
            {
                "start": leg_start,
                "end": leg_end,
                "color": colours.path_arrow,
                "width": _HOP_ARROW_WIDTH,
                "alpha": 0.95,
                # A band's trail has one arrowhead, at its end.
                "arrow": not trail or index == len(legs) - 1,
                "on_top": True,
            }
        )
    return points, lines


def _frame_hop(
    viewer: AtomicStructureViewer, start: _Point, end: _Point, extra: Sequence[_Point]
) -> None:
    """Look across the hop and frame it with a margin of host round it."""

    vector = np.subtract(end, start)
    length = float(np.linalg.norm(vector))
    if length <= 1e-6:
        viewer.frame_points([start, end, *extra], padding_ang=_HOP_FRAME_MARGIN_ANG)
        return
    # The hop spans about a third of the view: its own length of host on each side,
    # and never less than _HOP_FRAME_MARGIN_ANG, so the nearest neighbours show.
    viewer.frame_points(
        [start, end, *extra],
        padding_ang=_HOP_FRAME_EDGE_ANG,
        look_across=vector,
        visible_width_ang=length + 2.0 * max(length, _HOP_FRAME_MARGIN_ANG),
        # The hop stays in the middle; an off-line saddle or track only widens the view.
        centre=0.5 * (np.asarray(start, dtype=float) + np.asarray(end, dtype=float)),
    )


def _band_with_muon_track(
    structures: Sequence[Structure],
) -> tuple[list[Structure], list[_Point]]:
    """The band's images with every atom unwrapped along the band, and the muon's track.

    Each atom of each image is moved to its periodic image nearest where it was in
    the image before, so no atom jumps across the cell between images. The viewer
    draws each image's muon where the track puts it, so the muon, its highlight and
    its on-top marker stay together where the band crosses a cell boundary, and an
    atom ``Clip`` keeps at an image across the boundary stays there as the
    band steps. The images come back unchanged, with no track, unless each has one
    muon and the band shares one cell and one list of atoms.
    """

    muons = [_muon_atom_indexes(structure) for structure in structures]
    if not structures or any(len(indexes) != 1 for indexes in muons):
        return list(structures), []
    lattice = np.asarray(structures[0].lattice_vectors, dtype=float)
    if lattice.shape != (3, 3):
        return list(structures), []
    count = len(structures[0].fractional_positions)
    if any(
        len(structure.fractional_positions) != count
        or list(structure.species) != list(structures[0].species)
        # The tolerance band_distances_ang accepts a band's cell with.
        or not np.allclose(
            np.asarray(structure.lattice_vectors, dtype=float), lattice, rtol=0.0, atol=1e-6
        )
        for structure in structures
    ):
        return list(structures), []
    frames = unwrapped_frames([structure.fractional_positions for structure in structures], lattice)
    shown: list[Structure] = []
    points: list[_Point] = []
    for structure, indexes, frame in zip(structures, muons, frames, strict=True):
        shown.append(dataclasses.replace(structure, fractional_positions=frame))
        cartesian = np.asarray(frame[indexes[0]], dtype=float) @ lattice
        points.append((float(cartesian[0]), float(cartesian[1]), float(cartesian[2])))
    return shown, points


def _images_near_hop(
    structure: Structure, path: Sequence[_Point]
) -> list[tuple[int, tuple[int, int, int]]] | None:
    """The atom images within :data:`CLIP_RADIUS_ANG` of a hop's unwrapped path.

    ``None`` when the cell cannot be used.
    """

    try:
        return periodic_images_near_path(
            structure.fractional_positions, structure.lattice_vectors, path, CLIP_RADIUS_ANG
        )
    except EnergyBarrierError:
        return None


def _images_near_band(
    structures: Sequence[Structure], track: Sequence[_Point]
) -> list[tuple[int, tuple[int, int, int]]] | None:
    """The atom images within :data:`CLIP_RADIUS_ANG` of a band's muon track in any image.

    ``None`` without a track or when the cell cannot be used.
    """

    if not structures or len(track) < 2:
        return None
    try:
        return periodic_images_near_band(
            [structure.fractional_positions for structure in structures],
            structures[0].lattice_vectors,
            track,
            CLIP_RADIUS_ANG,
        )
    except EnergyBarrierError:
        return None


def _muon_atom_indexes(structure: Structure) -> list[int]:
    return [
        index
        for index, species in enumerate(structure.species)
        if str(species).strip().casefold() == "h:mu"
        or str(species).strip().casefold().endswith(":mu")
    ]
