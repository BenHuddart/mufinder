"""Energy Barriers workflow surface."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from matplotlib.axes import Axes
from matplotlib.backend_bases import DrawEvent, KeyEvent, MouseButton, MouseEvent
from matplotlib.lines import Line2D
import numpy as np
from PySide6.QtCore import QEvent, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QCursor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.action_errors import run_guarded_action
from mufinder.app.eliding_label import ElidingLabel
from mufinder.app.text_editing import refresh_line_edit
from mufinder.app.atomic_structure_viewer import AtomicStructureViewer
from mufinder.app.export_dialogs import (
    CSV_FORMAT,
    DAT_FORMAT,
    ask_save_path,
    write_export,
    report_export_saved,
)
from mufinder.app.plot_canvas import PlotFrame, create_plot_canvas
from mufinder.app.table_keyboard import set_screen_tab_order
from mufinder.app.theme import (
    SPACING,
    arrow_icon,
    controls_scroll_area,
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
    style_section_subtitle,
    style_section_title,
)
from mufinder.app.selection_snapshot import (
    SelectionSnapshotToolButton,
    focus_table_after_removal,
    resolve_target_keys,
)
from mufinder.app.transition_state_explorer_widget import TransitionStateExplorerWidget
from mufinder.app.workflow_row_widget import (
    RowRemover,
    STALE_ROW_STATUS,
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
    bind_delete_shortcuts,
    cancelled_jobs_text,
    create_workflow_table,
    distribute_spare_column_width,
    fit_table_height_to_rows,
    format_energy_mev,
    name_row_control,
    set_header_tooltips,
    style_workflow_configure_button,
    submitted_jobs_text,
    workflow_row_has_submitted_job,
)
from mufinder.domain.constants import MEV_PER_EV
from mufinder.domain.models import Structure
from mufinder.domain.text import file_stem
from mufinder.services.tabular_export import (
    ExportProvenance,
    TableColumn,
    TableExport,
    TableSection,
    write_table_export,
)

# The path table shows up to this many rows when the page has room, and always holds
# the smaller number, so a short path list never scrolls. The default window fits the
# smaller number with the inspector at its minimum.
_MAX_VISIBLE_PATH_ROWS = 5
_MIN_HELD_PATH_ROWS = 3

_NO_ENDPOINT_SELECTED_TEXT = "None selected"
_NO_ENDPOINTS_AVAILABLE_TEXT = "No relaxed stopping sites yet"
_NO_PATH_SELECTED_TITLE = "No path selected"
_SELECT_A_PATH_HINT = "Select a path to see its hop, or its band once it has run."
_EXPORT_PROFILE_TEXT = "Export profile…"
_EXPORT_PROFILE_TOOLTIP = (
    "Save the reaction profile of the band shown, one row per image, as a .dat or .csv file."
)
_EXPORT_PROFILE_UNAVAILABLE_TOOLTIP = "Select a path whose band has finished to export its profile."
_AUTO_IDPP_TEXT = "Auto (IDPP)"
_LINKED_SADDLE_STATUS = "linked saddle"
_SADDLE_REMOVE_COLUMN_WIDTH = 34

_PATH_COLUMNS: tuple[tuple[str, str], ...] = (
    ("Hop", "Initial and final equilibrium stopping sites and hop direction"),
    ("Length", "Straight-line distance between the unwrapped hop endpoints in Å"),
    (
        "Saddle / seed",
        "Linked transition state for direct barriers and NEB seeding, or Auto (IDPP)",
    ),
    ("Farms", "Configured CASTEP task farms (Off when farming is disabled)"),
    (
        "Status",
        "NEB job status, or linked saddle when direct barriers come from a relaxed transition state",
    ),
    ("Forward", "Classical forward barrier in meV"),
    (
        "Fwd + ΔZPE",
        "Zero-point-corrected forward barrier (ΔE_cl + ZPE_TS − ZPE_IS) in meV; * marks provenance notes",
    ),
    ("Reverse", "Classical reverse barrier in meV"),
    ("Parameters", "Configure or inspect NEB parameters for this path"),
    ("", "Remove this path and any NEB job it has from Energy Barriers"),
)


@dataclass(frozen=True, slots=True)
class EnergyBarrierEndpointRow:
    """One completed relaxed structure available as an energy-barrier endpoint."""

    key: str
    label: str


@dataclass(frozen=True, slots=True)
class EnergyBarrierSourceRow:
    """One hop in the Paths table, with its linked saddle / seed and barriers."""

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
    #: Id of the finished NEB result; the inspector shows its band instead of the hop.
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


class _BandProfilePlot(QWidget):
    """Reaction profile of one band: E − E₀ in meV against distance along the band in Å.

    The plot is the single scrub surface for the inspector: clicking or dragging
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
    # Wide enough for the barrier label over a peak anywhere along the band.
    _MINIMUM_CANVAS_SIZE = (320, 160)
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
        self._figure, self._canvas = create_plot_canvas(
            figsize=(4.6, 2.4),
            facecolor=self._drawn_palette.bg_primary,
            minimum_size=self._MINIMUM_CANVAS_SIZE,
        )
        self._canvas.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._canvas.setAccessibleName("Reaction profile")
        self._frame = PlotFrame(self._canvas, title="Reaction profile", parent=self)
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
        along_band = (peak_distance - distances[0]) / max(distances[-1] - distances[0], 1e-12)
        if along_band < 0.25:
            alignment, offset = "left", 0
        elif along_band > 0.75:
            alignment, offset = "right", -self._POP_OUT_BUTTON_CLEARANCE_PT
        else:
            alignment, offset = "center", 0
        axes.annotate(
            f"Forward {format_energy_mev(barrier_mev / MEV_PER_EV)}",
            xy=(peak_distance, barrier_mev),
            xytext=(offset, 6),
            textcoords="offset points",
            horizontalalignment=alignment,
            verticalalignment="bottom",
            color=palette.text_primary,
            clip_on=True,
            in_layout=False,
        )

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

    Used by both the inspector controls and the pop-out window; callers arrange
    the returned widgets in their own layout. ``on_step`` receives -1 or +1.
    """

    prev_button = QToolButton(parent)
    prev_button.setIcon(arrow_icon("left"))
    prev_button.setText("")
    prev_button.setAutoRepeat(True)
    prev_button.setToolTip("Previous image along the band.")
    prev_button.setAccessibleName("Previous image")
    prev_button.clicked.connect(lambda: on_step(-1))
    position_label = QLabel("", parent)
    position_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    next_button = QToolButton(parent)
    next_button.setIcon(arrow_icon("right"))
    next_button.setText("")
    next_button.setAutoRepeat(True)
    next_button.setToolTip("Next image along the band.")
    next_button.setAccessibleName("Next image")
    next_button.clicked.connect(lambda: on_step(1))
    return prev_button, position_label, next_button


class _ViewerPopoutWindow(QWidget):
    """Floating tool window that hosts the inspector's structure viewer.

    The ``Qt.Tool`` flag keeps the window above the main window while the
    application is active, so scrubbing the band from the main
    window does not bury the popped-out viewer. A mirrored image stepper lets
    the user step through images from this window directly.
    """

    closing = Signal()
    step_requested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Tool)
        self.setWindowTitle("Energy barriers structure viewer")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(form_spacing())

        stepper_row = QHBoxLayout()
        stepper_row.setSpacing(form_spacing())
        self._prev_button, self._position_label, self._next_button = _build_image_stepper(
            self, lambda delta: self.step_requested.emit(delta)
        )
        stepper_row.addStretch(1)
        stepper_row.addWidget(self._prev_button)
        stepper_row.addWidget(self._position_label)
        stepper_row.addWidget(self._next_button)
        stepper_row.addStretch(1)
        layout.addLayout(stepper_row)

    def take_viewer(self, viewer: QWidget) -> None:
        layout = self.layout()
        layout.insertWidget(0, viewer, 1)

    def update_position(self, text: str, *, has_previous: bool, has_next: bool) -> None:
        """Show the image position; without one (no band) the stepper is hidden."""

        self._position_label.setText(text)
        self._prev_button.setEnabled(has_previous)
        self._next_button.setEnabled(has_next)
        self._prev_button.setVisible(bool(text))
        self._position_label.setVisible(bool(text))
        self._next_button.setVisible(bool(text))

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        self.closing.emit()
        super().closeEvent(event)


class _InspectorSplitter(QSplitter):
    """Splitter that asks only for its minimum height, so the path table is served first.

    The structure viewer prefers about 500 px. Asked for by size hint, that would leave the
    table at its minimum however tall the window; the splitter still takes what is left.
    """

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API naming.
        return QSize(super().sizeHint().width(), self.minimumSizeHint().height())


class EnergyBarriersWidget(SourceTableWidget):
    """Two-tab Energy Barriers workspace: Transition states and Paths & barriers.

    Above the tabs sit the shared Site catalogue endpoint pickers (``Initial`` and
    ``Final``), maximum path length, ``Generate paths`` and symmetry note. Tab 1
    embeds :class:`TransitionStateExplorerWidget` for 3D symmetry-guided saddle
    discovery and hand-offs; Tab 2 holds the ``Paths`` job table (backed by
    :class:`SourceTableWidget`), ``Selected path`` inspector, and NEB submission
    bar.
    """

    change_reactant_requested = Signal()
    change_product_requested = Signal()
    generate_paths_requested = Signal(str, str, str)
    cancel_requested = Signal(object)
    inspect_failed_requested = Signal(object)
    configure_result_requested = Signal(object)
    submit_neb_local_requested = Signal(list)
    submit_neb_cluster_requested = Signal(list)
    choose_saddle_requested = Signal(list)
    save_peak_requested = Signal(str)
    active_tab_changed = Signal(int)
    disposing = Signal()
    #: The path the inspector should show; empty when no row is selected.
    path_selected = Signal(str)

    # Path table columns:
    # 0 Hop, 1 Length, 2 Saddle / seed, 3 Farms, 4 Status,
    # 5 Forward, 6 Fwd + ΔZPE, 7 Reverse, 8 Parameters, 9 Remove (x).
    _SADDLE_COLUMN = 2
    _SOURCE_STATUS_COLUMN = 4
    _SOURCE_CONFIGURE_COLUMN = 8
    _SOURCE_REMOVE_COLUMN = 9
    _SOURCE_WORKFLOW_LABEL = "Energy Barriers"
    _CONFIGURE_SIGNAL = "configure_result_requested"
    _SUBMIT_LOCAL_SIGNAL = "submit_neb_local_requested"
    _SUBMIT_CLUSTER_SIGNAL = "submit_neb_cluster_requested"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("Energy Barriers workflow")
        self._reactant_key: str = ""
        self._product_key: str = ""
        self._has_project: bool = False
        self._has_eligible_endpoints: bool = False
        self._source_rows: list[EnergyBarrierSourceRow]
        # Flush-path guard: set_sources skips an unchanged rebuild.
        self._source_rows_valid = False
        # What the inspector was last asked to show.
        self._inspected: tuple[str, ...] = ("", "", "", "", "", "")
        self._preview_structures: list[Structure] = []
        self._preview_rows: list[EnergyBarrierPreviewImageRow] = []
        # Where the shown band's name and provenance come from, for its profile export.
        self._preview_path_name: Callable[[], str] = str
        self._preview_provenance: Callable[[], ExportProvenance] = ExportProvenance
        self._preview_index = 0
        self._preview_reset_pending = True
        self._tab_order_dirty = True
        #: Removes paths with their jobs (:meth:`set_row_remover`).
        self._row_remover: RowRemover | None = None
        self._preview_viewer: AtomicStructureViewer | None = None
        self._viewer_popout_window: _ViewerPopoutWindow | None = None
        self._viewer_popout_placeholder: QWidget | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(SPACING.xs)

        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(form_spacing())
        title = QLabel("Energy Barriers")
        style_section_title(title)
        title_row.addWidget(title)
        title_row.addStretch(1)
        self._path_symmetry_note = ElidingLabel("", self)
        style_hint_text(self._path_symmetry_note)
        self._path_symmetry_note.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self._path_symmetry_note.setVisible(False)
        title_row.addWidget(self._path_symmetry_note, 1)
        layout.addLayout(title_row)

        subtitle = QLabel(
            "Explore symmetry-guided transition states, validate saddle modes, and compute "
            "classical and ZPE-corrected barriers."
        )
        subtitle.setWordWrap(True)
        style_section_subtitle(subtitle)
        layout.addWidget(subtitle)

        layout.addLayout(self._build_shared_header())

        self._tabs = QTabWidget(self)
        self._tabs.setAccessibleName("Energy Barriers tabs")
        self._tabs.currentChanged.connect(self._on_tab_changed)

        self._explorer_scroll = controls_scroll_area(self._tabs)
        self._explorer_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._transition_state_explorer = TransitionStateExplorerWidget(self._explorer_scroll)
        self._explorer_scroll.setWidget(self._transition_state_explorer)
        self._tabs.addTab(self._explorer_scroll, "Transition states")

        self._paths_scroll = controls_scroll_area(self._tabs)
        self._paths_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._paths_tab = self._build_paths_tab(self._paths_scroll)
        self._paths_scroll.setWidget(self._paths_tab)
        self._tabs.addTab(self._paths_scroll, "Paths && barriers")
        layout.addWidget(self._tabs, 1)

        self.clear_neb_preview()
        self._delete_shortcut, self._backspace_shortcut = bind_delete_shortcuts(
            self._paths_tab, self._delete_selected_sources, action="removing paths"
        )
        self._update_actions()

    @property
    def transition_state_explorer(self) -> TransitionStateExplorerWidget:
        """The embedded Transition states tab explorer widget."""

        return self._transition_state_explorer

    def show_transition_states_tab(self) -> None:
        """Switch to the ``Transition states`` tab."""

        self._tabs.setCurrentWidget(self._explorer_scroll)

    def show_paths_tab(self) -> None:
        """Switch to the ``Paths & barriers`` tab."""

        self._tabs.setCurrentWidget(self._paths_scroll)

    def active_tab_index(self) -> int:
        """Return the currently active tab index (0: Transition states, 1: Paths & barriers)."""

        return self._tabs.currentIndex()

    def select_rows_for_keys(self, keys: Sequence[object]) -> bool:
        """Select the path rows ``keys`` name on ``Paths & barriers``, switching tabs if found."""

        found = any(row.key in keys for row in self._source_rows)
        if found:
            self.show_paths_tab()
        return super().select_rows_for_keys(keys)

    def _on_tab_changed(self, index: int) -> None:
        if self.isVisible():
            set_screen_tab_order(self)
        else:
            self._tab_order_dirty = True
        self.active_tab_changed.emit(index)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().showEvent(event)
        if self._tab_order_dirty:
            self._tab_order_dirty = False
            set_screen_tab_order(self)

    def _build_shared_header(self) -> QVBoxLayout:
        header = QVBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(SPACING.xs)

        endpoints_row = QHBoxLayout()
        endpoints_row.setContentsMargins(0, 0, 0, 0)
        endpoints_row.setSpacing(form_spacing())

        endpoints_row.addWidget(QLabel("Initial:", self))
        self._reactant_label = ElidingLabel(_NO_ENDPOINTS_AVAILABLE_TEXT, self)
        self._reactant_label.setAccessibleName("Initial endpoint")
        self._reactant_label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        endpoints_row.addWidget(self._reactant_label)
        self._change_reactant_button = QPushButton("Change…", self)
        self._change_reactant_button.setAccessibleName("Change initial endpoint")
        self._change_reactant_button.setToolTip(
            "Choose the initial equilibrium stopping site from the Site catalogue."
        )
        self._change_reactant_button.clicked.connect(
            lambda: run_guarded_action(
                "choosing the initial endpoint",
                self.change_reactant_requested.emit,
                parent=self,
            )
        )
        endpoints_row.addWidget(self._change_reactant_button)

        endpoints_row.addWidget(QLabel("→", self))

        endpoints_row.addWidget(QLabel("Final:", self))
        self._product_label = ElidingLabel(_NO_ENDPOINTS_AVAILABLE_TEXT, self)
        self._product_label.setAccessibleName("Final endpoint")
        self._product_label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        endpoints_row.addWidget(self._product_label)
        self._change_product_button = QPushButton("Change…", self)
        self._change_product_button.setAccessibleName("Change final endpoint")
        self._change_product_button.setToolTip(
            "Choose the final equilibrium stopping site from the Site catalogue."
        )
        self._change_product_button.clicked.connect(
            lambda: run_guarded_action(
                "choosing the final endpoint",
                self.change_product_requested.emit,
                parent=self,
            )
        )
        endpoints_row.addWidget(self._change_product_button)
        endpoints_row.addStretch(1)

        max_length_label = QLabel("Max length", self)
        endpoints_row.addWidget(max_length_label)
        self._max_path_length_input = QLineEdit(self)
        self._max_path_length_input.setPlaceholderText("Auto")
        self._max_path_length_input.setClearButtonEnabled(True)
        for clear_button in self._max_path_length_input.findChildren(QToolButton):
            clear_button.setAccessibleName("Clear maximum path length")
        self._max_path_length_input.setMaximumWidth(self.fontMetrics().horizontalAdvance("0" * 10))
        self._max_path_length_input.setAccessibleName("Maximum path length in Å")
        self._max_path_length_input.setToolTip(
            "Optional maximum path length in Å. Leave blank to use MuFinder's automatic cutoff."
        )
        max_length_label.setBuddy(self._max_path_length_input)
        endpoints_row.addWidget(self._max_path_length_input)
        endpoints_row.addWidget(QLabel("Å", self))
        self._generate_paths_button = QPushButton("Generate paths", self)
        self._generate_paths_button.setAccessibleName("Generate paths")
        self._generate_paths_button.clicked.connect(self._emit_generate_paths)
        endpoints_row.addWidget(self._generate_paths_button)
        header.addLayout(endpoints_row)
        return header

    def _build_paths_tab(self, parent: QWidget | None = None) -> QWidget:
        tab = QWidget(parent or self._tabs)
        tab_layout = QVBoxLayout(tab)
        tab_layout.setContentsMargins(0, 0, 0, 0)
        tab_layout.setSpacing(SPACING.xs)
        tab_layout.addWidget(self._build_paths_group())
        tab_layout.addWidget(self._build_inspector_group(), 1)
        return tab

    def _build_paths_group(self) -> QGroupBox:
        self._sources_group = QGroupBox("Paths", self)
        sources_layout = QVBoxLayout(self._sources_group)
        sources_layout.setContentsMargins(0, 0, 0, 0)
        sources_layout.setSpacing(SPACING.xs)
        self._sources_table = create_workflow_table(
            tuple(header for header, _tip in _PATH_COLUMNS),
            default_resize_mode=QHeaderView.ResizeMode.ResizeToContents,
            stretch_last_section=False,
            accessible_name="Paths",
            prefer_maximum_height=True,
            parent=self._sources_group,
        )
        apply_padded_table_rows(self._sources_table)
        header = self._sources_table.horizontalHeader()
        header.setSectionResizeMode(self._SOURCE_REMOVE_COLUMN, QHeaderView.ResizeMode.Fixed)
        self._sources_table.setColumnWidth(self._SOURCE_REMOVE_COLUMN, _SADDLE_REMOVE_COLUMN_WIDTH)
        set_header_tooltips(
            self._sources_table,
            {header_text: tip for header_text, tip in _PATH_COLUMNS if header_text and tip},
        )
        remove_header = self._sources_table.horizontalHeaderItem(self._SOURCE_REMOVE_COLUMN)
        if remove_header is not None:
            remove_header.setToolTip(_PATH_COLUMNS[self._SOURCE_REMOVE_COLUMN][1])
        distribute_spare_column_width(self._sources_table, {0: 3, self._SADDLE_COLUMN: 2})
        self._sources_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._sources_table.itemSelectionChanged.connect(self._on_path_selection_changed)
        self._sources_table.setToolTip(
            "Right-click selected rows to run, cancel, inspect, configure, choose a saddle, or remove them."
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
                        else "Select a generated path whose NEB job is not active."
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
        self._choose_saddle_button = QPushButton("Choose saddle / seed…", self._sources_group)
        self._choose_saddle_button.setAccessibleName("Choose saddle or seed")
        self._choose_saddle_button.clicked.connect(
            lambda: run_guarded_action(
                "choosing a saddle or NEB seed",
                lambda: self._emit_choose_saddle(self.selected_source_keys()),
                parent=self,
            )
        )
        self._save_peak_button = QPushButton("Save peak as transition state", self._sources_group)
        self._save_peak_button.setAccessibleName("Save peak as transition state")
        self._save_peak_button.clicked.connect(self._emit_save_peak)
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

        actions.addWidget(self._choose_saddle_button)
        actions.addWidget(self._save_peak_button)
        actions.addWidget(self._batch_configure_button)
        actions.addWidget(self._submit_neb_local_button)
        actions.addWidget(self._submit_neb_cluster_button)
        actions.addWidget(self._remove_sources_button)
        actions.addStretch(1)
        actions.addWidget(self._selection_count_label)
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

    def _build_inspector_group(self) -> QGroupBox:
        group = QGroupBox("Selected path", self)
        inspector_layout = QVBoxLayout(group)
        inspector_layout.setContentsMargins(0, 0, 0, 0)
        inspector_layout.setSpacing(SPACING.xs)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(form_spacing())
        self._preview_title = ElidingLabel(_NO_PATH_SELECTED_TITLE, group)
        header.addWidget(self._preview_title, 1)
        self._preview_summary = ElidingLabel("", group)
        style_hint_text(self._preview_summary)
        header.addWidget(self._preview_summary, 1)
        self._export_profile_button = QPushButton(_EXPORT_PROFILE_TEXT, group)
        self._export_profile_button.setAccessibleName("Export reaction profile")
        self._export_profile_button.clicked.connect(self._export_profile)
        header.addWidget(self._export_profile_button)
        self._popout_viewer_button = QPushButton("Pop out viewer", group)
        self._popout_viewer_button.setToolTip(
            "Open the structure viewer in its own resizable window. It stays linked to this page."
        )
        self._popout_viewer_button.clicked.connect(self._toggle_viewer_popout)
        header.addWidget(self._popout_viewer_button)
        inspector_layout.addLayout(header)

        self._preview_notes = ElidingLabel("", group)
        style_hint_text(self._preview_notes)
        self._preview_notes.setVisible(False)
        inspector_layout.addWidget(self._preview_notes)

        self._preview_splitter = _InspectorSplitter(Qt.Orientation.Horizontal, group)
        self._preview_splitter.setChildrenCollapsible(False)
        # The band's profile and image stepper; hidden while no band is shown.
        self._band_controls = QWidget(self._preview_splitter)
        controls_layout = QVBoxLayout(self._band_controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(SPACING.xs)

        self._profile_plot = _BandProfilePlot(self._band_controls)
        self._profile_plot.point_selected.connect(self._apply_preview_index)
        controls_layout.addWidget(self._profile_plot, 1)

        stepper_row = QHBoxLayout()
        stepper_row.setSpacing(form_spacing())
        self._preview_prev_button, self._preview_position_label, self._preview_next_button = (
            _build_image_stepper(self._band_controls, self._step_preview)
        )
        stepper_row.addStretch(1)
        stepper_row.addWidget(self._preview_prev_button)
        stepper_row.addWidget(self._preview_position_label)
        stepper_row.addWidget(self._preview_next_button)
        stepper_row.addStretch(1)
        controls_layout.addLayout(stepper_row)

        self._preview_viewer_placeholder = QLabel(
            _SELECT_A_PATH_HINT,
            self._preview_splitter,
        )
        self._preview_viewer_placeholder.setWordWrap(True)
        self._preview_viewer_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        style_hint_text(self._preview_viewer_placeholder)
        self._preview_splitter.addWidget(self._band_controls)
        self._preview_splitter.addWidget(self._preview_viewer_placeholder)
        self._preview_splitter.setStretchFactor(0, 0)
        self._preview_splitter.setStretchFactor(1, 1)
        self._preview_splitter.setSizes([380, 520])
        inspector_layout.addWidget(self._preview_splitter, 1)
        return group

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
        """Show the selected initial and final equilibrium stopping sites."""

        self._has_project = bool(has_project)
        self._has_eligible_endpoints = (
            bool(reactant is not None or product is not None)
            if has_eligible_endpoints is None
            else bool(has_eligible_endpoints)
        )
        self._reactant_key = reactant.key.strip() if reactant is not None else ""
        self._product_key = product.key.strip() if product is not None else ""

        empty_text = (
            _NO_ENDPOINT_SELECTED_TEXT
            if self._has_eligible_endpoints
            else _NO_ENDPOINTS_AVAILABLE_TEXT
        )
        reactant_text = reactant.label if reactant is not None else empty_text
        product_text = product.label if product is not None else empty_text
        self._reactant_label.setText(reactant_text)
        self._reactant_label.setToolTip(reactant_text)
        self._product_label.setText(product_text)
        self._product_label.setToolTip(product_text)

        refresh_line_edit(
            self._max_path_length_input,
            max_path_length_text.strip(),
            force=not preserve_edits,
            commit_on_finish=False,
        )
        self._change_reactant_button.setEnabled(self._has_project)
        self._change_product_button.setEnabled(self._has_project)
        self._update_actions()

    def set_path_symmetry_note(self, text: str) -> None:
        """Show which symmetry groups the generated paths; hidden when ``text`` is empty."""

        self._path_symmetry_note.setText(text)
        self._path_symmetry_note.setToolTip(text)
        self._path_symmetry_note.setVisible(bool(text))

    def set_sources(self, rows: list[EnergyBarrierSourceRow]) -> None:
        """Show ``rows``, keeping the selected paths; unchanged rows skip the rebuild."""

        rows = list(rows)
        if self._source_rows_valid and rows == self._source_rows:
            return
        self._source_rows_valid = True
        selected = set(self.selected_source_keys())
        self._sources_group.setTitle(f"Paths ({len(rows)})")
        self._set_source_rows(rows)
        self._select_source_keys(selected)
        self._cap_path_table_height()
        self._update_inspected_path()

    def source_row_values(self, row: EnergyBarrierSourceRow) -> tuple[str, ...]:
        return (
            row.hop,
            row.path_length,
            row.saddle_seed,
            row.farms,
            row.status,
            row.barrier_forward,
            row.barrier_forward_zpe,
            row.barrier_reverse,
        )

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
                    row.stale_reason or "This path's endpoints are stale and cannot be configured."
                )
            elif row.status.strip().lower() == _LINKED_SADDLE_STATUS:
                style_workflow_configure_button(
                    configure_button,
                    workflow_label=self._SOURCE_WORKFLOW_LABEL,
                    configured=row.configured,
                    locked=False,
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
        remove_button.setText("x")
        remove_button.setAutoRaise(True)
        name_row_control(remove_button, "Remove", self.source_row_label(row), row=row_index)
        remove_button.setToolTip("Remove this path and any NEB job it has from Energy Barriers.")
        remove_button.clicked.connect(
            lambda _checked=False, btn=remove_button, key=row.key: run_guarded_action(
                "removing paths", self._on_path_remove_button_clicked, btn, key, parent=self
            )
        )
        table.setCellWidget(row_index, self._SOURCE_REMOVE_COLUMN, remove_button)

    def source_row_is_configurable(self, row: EnergyBarrierSourceRow) -> bool:
        return bool(row.key and not row.stale)

    def reapply_source_row_colors(self) -> None:
        table = getattr(self, "_sources_table", None)
        if table is None:
            return
        palette = current_palette()
        linked_brush = QBrush(QColor(palette.accent))
        warning_brush = QBrush(QColor(palette.warning))
        with QSignalBlocker(table):
            for row_index, row in enumerate(getattr(self, "_source_rows", ())):
                if row.stale:
                    for column in range(table.columnCount()):
                        item = table.item(row_index, column)
                        if item is not None:
                            item.setForeground(
                                warning_brush
                                if column == self._SOURCE_STATUS_COLUMN
                                else muted_text_brush()
                            )
                    continue
                for column in range(table.columnCount()):
                    item = table.item(row_index, column)
                    if item is None:
                        continue
                    if column == self._SOURCE_STATUS_COLUMN:
                        if row.status.strip().lower() == _LINKED_SADDLE_STATUS:
                            item.setForeground(linked_brush)
                        elif row.saddle_stale:
                            item.setForeground(warning_brush)
                        else:
                            item.setForeground(status_brush(row.status))
                    elif column == self._SADDLE_COLUMN and row.saddle_stale:
                        item.setForeground(warning_brush)
                    else:
                        item.setForeground(QBrush())

    def _source_row_status(self, row: int) -> str:
        if 0 <= row < len(self._source_rows):
            entry = self._source_rows[row]
            if entry.stale or entry.saddle_stale:
                return STALE_ROW_STATUS
            if entry.status.strip().lower() == _LINKED_SADDLE_STATUS:
                return "ready"
        return super()._source_row_status(row)

    def _configure_menu_rule(self) -> dict[str, Any]:
        return {
            "configurable_row": lambda row: (
                0 <= row < len(self._source_rows) and not self._source_rows[row].stale
            ),
            "not_configurable_reason": lambda _rows: (
                "Stale paths whose endpoints were reclassified cannot be configured."
            ),
        }

    def _row_by_key(self, key: str) -> EnergyBarrierSourceRow | None:
        for row in self._source_rows:
            if row.key == key:
                return row
        return None

    def _keys_can_choose_saddle(self, keys: Sequence[str]) -> bool:
        matched = [row for key in keys if (row := self._row_by_key(key)) is not None]
        if not matched:
            return False
        return any(
            not row.stale and row.status.strip().lower() not in ACTIVE_WORKFLOW_ROW_STATUSES
            for row in matched
        )

    def _key_can_promote_peak(self, key: str) -> bool:
        row = self._row_by_key(key)
        return bool(row is not None and row.can_promote_peak)

    def _emit_choose_saddle(self, keys: Sequence[str]) -> None:
        eligible = [
            key
            for key in dict.fromkeys(keys)
            if (row := self._row_by_key(key)) is not None
            and not row.stale
            and row.status.strip().lower() not in ACTIVE_WORKFLOW_ROW_STATUSES
        ]
        if eligible:
            self.choose_saddle_requested.emit(eligible)

    def _emit_save_peak(self) -> None:
        selected = self._selected_source_rows()
        if len(selected) == 1 and selected[0].can_promote_peak:
            run_guarded_action(
                "saving NEB peak as a transition state",
                lambda: self.save_peak_requested.emit(selected[0].key),
                parent=self,
            )

    def refresh_source_actions(self, selected_rows: Sequence[EnergyBarrierSourceRow]) -> None:
        reactant_key, product_key = self.selected_endpoint_keys()
        can_generate = bool(reactant_key and product_key)
        self._generate_paths_button.setEnabled(can_generate)
        if selected_rows and all(row.stale for row in selected_rows):
            self._batch_configure_button.setEnabled(False)

        can_choose = any(
            not row.stale and row.status.strip().lower() not in ACTIVE_WORKFLOW_ROW_STATUSES
            for row in selected_rows
        )
        self._choose_saddle_button.setEnabled(can_choose)
        self._choose_saddle_button.setToolTip(
            "Link a transition state for direct barriers and NEB seeding, or reset to Auto (IDPP)."
            if can_choose
            else "Select one or more non-active paths to choose a saddle or NEB seed."
        )

        can_promote = len(selected_rows) == 1 and bool(selected_rows[0].can_promote_peak)
        self._save_peak_button.setEnabled(can_promote)
        self._save_peak_button.setToolTip(
            "Save this completed NEB band's interior peak image as a transition state in the Site catalogue."
            if can_promote
            else "Select one completed NEB band with a strict interior energy maximum."
        )

    def _select_source_keys(self, keys: set[str]) -> None:
        """Select the rows ``keys`` name without announcing it, then refresh the actions."""

        table = self._sources_table
        previous = table.blockSignals(True)
        try:
            table.clearSelection()
            model = table.selectionModel()
            for row_index, row in enumerate(self._source_rows):
                if row.key in keys:
                    model.select(
                        table.model().index(row_index, 0),
                        model.SelectionFlag.Select | model.SelectionFlag.Rows,
                    )
        finally:
            table.blockSignals(previous)
        self._update_actions()
        self._sources_feedback.refresh()

    def _cap_path_table_height(self) -> None:
        fit_table_height_to_rows(
            self._sources_table,
            minimum_rows=_MIN_HELD_PATH_ROWS,
            maximum_rows=_MAX_VISIBLE_PATH_ROWS,
        )

    def _on_path_selection_changed(self) -> None:
        self._update_actions()
        self._update_inspected_path()

    def _update_inspected_path(self) -> None:
        """Ask for the first selected path when it, its band, saddle or barriers changed."""

        selected = self._selected_source_rows()
        if selected:
            row = selected[0]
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

    def set_path_preview(
        self,
        *,
        title: str,
        summary: str,
        structure: Structure,
        start_cartesian: Sequence[float],
        end_cartesian: Sequence[float],
        saddle_cartesian: Sequence[float] | None = None,
        notes: str = "",
    ) -> None:
        """Show a hop that has no band: the pristine supercell with the hop arrow (and optional saddle)."""

        self._clear_band()
        self._preview_title.setText(title)
        self._preview_title.setToolTip(f"{title}\n{notes}".strip() if notes else title)
        self._preview_summary.setText(summary)
        self._preview_summary.setToolTip(summary)
        self._preview_notes.setText(notes)
        self._preview_notes.setToolTip(notes)
        self._preview_notes.setVisible(bool(notes))
        self._popout_viewer_button.setEnabled(True)
        start = tuple(float(value) for value in start_cartesian)
        end = tuple(float(value) for value in end_cartesian)
        overlays = structure_overlay_colours()
        points: list[dict[str, Any]] = [
            {
                "positions": [start],
                "colors": [overlays.path_start],
                "radii": [0.28],
                "shape": "sphere",
            },
            {
                "positions": [end],
                "colors": [overlays.path_end],
                "radii": [0.28],
                "shape": "sphere",
            },
        ]
        lines: list[dict[str, Any]] = []
        if saddle_cartesian is not None:
            saddle = tuple(float(value) for value in saddle_cartesian)
            points.append(
                {
                    "positions": [saddle],
                    "colors": [overlays.transition_state_marker],
                    "radii": [0.32],
                    "shape": "diamond",
                }
            )
            lines.append(
                {
                    "start": start,
                    "end": saddle,
                    "color": overlays.path_arrow,
                    "width": 6.5,
                    "alpha": 0.92,
                    "arrow": True,
                }
            )
            lines.append(
                {
                    "start": saddle,
                    "end": end,
                    "color": overlays.path_arrow,
                    "width": 6.5,
                    "alpha": 0.92,
                    "arrow": True,
                }
            )
        else:
            lines.append(
                {
                    "start": start,
                    "end": end,
                    "color": overlays.path_arrow,
                    "width": 7.0,
                    "alpha": 0.92,
                    "arrow": True,
                }
            )
        viewer = self._ensure_preview_viewer()
        with viewer.batch_update():
            viewer.set_structure(structure)
            viewer.select_atoms([])
            viewer.set_point_overlays(points)
            viewer.set_line_overlays(lines)

    def set_neb_preview(
        self,
        *,
        title: str,
        image_rows: list[EnergyBarrierPreviewImageRow],
        structures: list[Structure],
        selected_index: int = 0,
        path_name: Callable[[], str] = str,
        provenance: Callable[[], ExportProvenance] = ExportProvenance,
        notes: str = "",
    ) -> None:
        """Show a finished band: its profile, image stepper and images in the viewer.

        What ``path_name`` (the hop as the page names it) and ``provenance``
        return when the user exports heads the band's profile export.
        """

        if not image_rows or not structures:
            self.clear_neb_preview(title=title)
            return
        self._preview_title.setText(title)
        self._preview_title.setToolTip(f"{title}\n{notes}".strip() if notes else title)
        self._preview_notes.setText(notes)
        self._preview_notes.setToolTip(notes)
        self._preview_notes.setVisible(bool(notes))
        self._preview_rows = list(image_rows)
        self._preview_path_name = path_name
        self._preview_provenance = provenance
        self._preview_structures = list(structures)
        self._preview_reset_pending = True
        self._band_controls.setVisible(True)
        self._profile_plot.set_profile(self._preview_rows, selected_index=selected_index)
        self._update_export_profile_button()
        self._apply_preview_index(selected_index)

    def clear_neb_preview(self, *, title: str | None = None) -> None:
        """Empty the inspector; ``title`` says why when a path is selected."""

        self._clear_band()
        text = title or _NO_PATH_SELECTED_TITLE
        self._preview_title.setText(text)
        self._preview_title.setToolTip(text)
        self._preview_summary.setText("")
        self._preview_summary.setToolTip("")
        self._preview_notes.setText("")
        self._preview_notes.setToolTip("")
        self._preview_notes.setVisible(False)
        self._popout_viewer_button.setEnabled(self._viewer_popout_window is not None)
        # A title says why a selected path shows nothing, so the empty area adds no text.
        empty_message = "" if title else _SELECT_A_PATH_HINT
        if self._preview_viewer is None:
            self._preview_viewer_placeholder.setText(empty_message)
        else:
            self._preview_viewer.set_empty_message(empty_message)
            with self._preview_viewer.batch_update():
                self._preview_viewer.set_point_overlays(None)
                self._preview_viewer.set_line_overlays(None)
                self._preview_viewer.set_structure(None)

    def _clear_band(self) -> None:
        self._preview_rows = []
        self._preview_structures = []
        self._preview_index = 0
        self._preview_reset_pending = True
        self._preview_position_label.setText("")
        self._preview_prev_button.setEnabled(False)
        self._preview_next_button.setEnabled(False)
        self._preview_path_name = str
        self._preview_provenance = ExportProvenance
        self._profile_plot.clear_profile()
        self._band_controls.setVisible(False)
        self._update_export_profile_button()
        self._sync_popout_stepper()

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

    def selected_endpoint_keys(self) -> tuple[str, str]:
        return (self._reactant_key, self._product_key)

    def _emit_generate_paths(self) -> None:
        reactant_key, product_key = self.selected_endpoint_keys()
        self.generate_paths_requested.emit(
            reactant_key, product_key, self._max_path_length_input.text().strip()
        )

    def set_row_remover(self, remover: RowRemover) -> None:
        """Remove paths through ``remover`` (the controller's ``remove_keys``)."""

        self._row_remover = remover

    def _path_removal_statuses(
        self, matched: Sequence[tuple[int, EnergyBarrierSourceRow]]
    ) -> list[str]:
        return [
            "ready"
            if row.stale or row.saddle_stale or row.status.strip().lower() == _LINKED_SADDLE_STATUS
            else self._source_row_status(index)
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
            noun=("path", "paths"),
            submitted_jobs=remover.submitted_job_count(keys),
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
        """Remove the selected paths after confirming, then put the focus on the table."""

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

    def _step_preview(self, delta: int) -> None:
        if self._preview_rows:
            self._apply_preview_index(self._preview_index + delta)

    def _sync_popout_stepper(self) -> None:
        window = self._viewer_popout_window
        if window is None:
            return
        window.update_position(
            self._preview_position_label.text(),
            has_previous=self._preview_prev_button.isEnabled(),
            has_next=self._preview_next_button.isEnabled(),
        )

    def _apply_preview_index(self, index: int) -> None:
        if not self._preview_rows or not self._preview_structures:
            self.clear_neb_preview(title=self._preview_title.text())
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
        self._sync_popout_stepper()
        preview_viewer = self._ensure_preview_viewer()
        if self._preview_reset_pending:
            # A new NEB result: load fresh so the viewer fits the new cell.
            with preview_viewer.batch_update():
                preview_viewer.set_point_overlays(None)
                preview_viewer.set_line_overlays(None)
                preview_viewer.set_structure(structure)
                preview_viewer.select_atoms(_muon_atom_indexes(structure))
            self._preview_reset_pending = False
        else:
            # Scrubbing along one band: move the atoms, keep camera and zoom.
            preview_viewer.update_structure_geometry_preserving_view(structure)

    def shutdown(self) -> None:
        """Tear down embedded 3D viewers and explorer background timers."""

        self.disposing.emit()
        self._transition_state_explorer.shutdown()
        self._shutdown_preview_viewer()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        self.shutdown()
        super().closeEvent(event)

    def _ensure_preview_viewer(self) -> AtomicStructureViewer:
        if self._preview_viewer is not None:
            return self._preview_viewer

        # Created unparented: parenting to the splitter first would register the
        # viewer as a sibling and make replaceWidget() refuse the swap.
        viewer = AtomicStructureViewer()
        self._preview_splitter.replaceWidget(1, viewer)
        self._preview_viewer_placeholder.deleteLater()
        self._preview_viewer = viewer
        self._preview_splitter.setStretchFactor(1, 1)
        return viewer

    def _toggle_viewer_popout(self) -> None:
        if self._viewer_popout_window is not None:
            self._viewer_popout_window.close()
            return
        viewer = self._ensure_preview_viewer()
        window = _ViewerPopoutWindow(self)
        placeholder = QLabel(
            "The structure viewer is open in its own window.\nClose that window or click Restore viewer to dock it back here."
        )
        placeholder.setWordWrap(True)
        placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        style_hint_text(placeholder)
        self._viewer_popout_placeholder = placeholder
        self._preview_splitter.replaceWidget(1, placeholder)
        window.take_viewer(viewer)
        viewer.show()
        window.closing.connect(self._restore_viewer_from_popout)
        window.step_requested.connect(self._step_preview)
        window.resize(960, 720)
        window.show()
        self._viewer_popout_window = window
        self._popout_viewer_button.setText("Restore viewer")
        self._sync_popout_stepper()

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
            self._preview_splitter.replaceWidget(1, viewer)
            placeholder.deleteLater()
            viewer.show()
        self._popout_viewer_button.setText("Pop out viewer")
        self._popout_viewer_button.setEnabled(viewer is not None and viewer.has_structure())
        window.deleteLater()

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


def _path_row_tooltip(row: EnergyBarrierSourceRow) -> str:
    """Return the multi-line tooltip for one row of the ``Paths`` table."""

    if row.tooltip:
        return row.tooltip
    lines: list[str] = []
    if row.stale_reason:
        lines.append(row.stale_reason)
    if row.delta_energy and row.delta_energy != NO_VALUE_TEXT:
        lines.append(f"Endpoint ΔE: {row.delta_energy}")
    if row.transition_state_file:
        lines.append(f"Trajectory file: {row.transition_state_file}")
    return "\n".join(lines)


def _muon_atom_indexes(structure: Structure) -> list[int]:
    return [
        index
        for index, species in enumerate(structure.species)
        if str(species).strip().casefold() == "h:mu"
        or str(species).strip().casefold().endswith(":mu")
    ]
