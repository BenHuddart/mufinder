"""Dialog for clustering relaxed muon sites in one analysis workspace."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from matplotlib import colors as mcolors
from matplotlib.collections import PolyCollection
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialogButtonBox,
    QFrame,
    QGridLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.atomic_structure_viewer import (
    AtomicStructureViewer,
    MUON_VIEWER_RADIUS_ANG,
)
from mufinder.app.cluster_dendrogram import ClusterDendrogramToolbar, draw_cluster_dendrogram
from mufinder.app.decimal_input import DecimalLineEdit
from mufinder.app.plot_canvas import PlotFrame, create_plot_canvas
from mufinder.app.screen_utils import clamped_size
from mufinder.app.structure_render_guard import ViewerStructureCheck
from mufinder.app.theme import (
    SPACING,
    card_margins,
    categorical_colour,
    cluster_color_map,
    current_palette,
    page_margins,
    plot_font_families,
    plot_series_colours,
    style_hint_text,
    style_plot_axes,
    style_section_subtitle,
    style_section_title,
)
from mufinder.app import workflow_table_utils
from mufinder.app.viewer_dialog import StructureViewerDialog
from mufinder.app.workflow_table_utils import create_workflow_table, table_natural_width
from mufinder.domain.models import Structure
from mufinder.science.relaxation_analysis import (
    ConnectedComponentsResult,
    RelaxationClusterSummary,
    RelaxedMuonSite,
    cluster_connected_components,
    cluster_soprano_style,
    dataclass_to_plain,
    feature_summary_to_relaxation_clusters,
    normalize_site_energies,
    parse_tolerance_scan,
    scan_connected_component_tolerances,
)
from mufinder.science.wyckoff_analysis import (
    ClusterWyckoffAssignment,
    assign_cluster_wyckoff_sites,
)
from mufinder.services.analysis_grouping import (
    METHOD_CONNECTED as _METHOD_CONNECTED,
    METHOD_HIERARCHICAL as _METHOD_HIERARCHICAL,
    METHOD_KMEANS as _METHOD_KMEANS,
    SiteGrouping,
    grouped_clustering_state,
)
from mufinder.services.analysis_workspaces import GroupingConfirmation, workspace_name

#: How long the clustering dialog waits after a control edit before regrouping,
#: so a run of edits (k-means spin-box steps) regroups once.
_CLUSTERING_EDIT_DELAY_MS = 250


def _lightened_cluster_color(color: str) -> str:
    rgb = np.asarray(mcolors.to_rgb(color), dtype=float)
    return mcolors.to_hex((0.28 * rgb) + 0.72)


# Connected-components graph nodes are drawn in data units, not points, so they
# scale with the canvas: fixed-size markers spilled past the axes and overlapped
# once the dialog was small. Connected pairs sit 1.5 units apart in the layout,
# and neighbouring nodes of a larger component are typically that far apart.
_GRAPH_NODE_SPACING = 1.5
_GRAPH_NODE_MAX_RADIUS = 0.45
# Radius as a share of the closest node-to-node distance, so neighbours never touch.
_GRAPH_NODE_GAP_FRACTION = 0.42
# Width of the coloured node border relative to the node radius. The border is
# a disc behind the fill, not a stroke, so it scales with the node too.
_GRAPH_NODE_BORDER_FRACTION = 0.18
# Matplotlib ``gid`` marking a node's outer (border) disc.
GRAPH_NODE_GID = "relaxation-graph-node"
# Label digit height, and the widest a label may be, relative to the node radius.
_GRAPH_LABEL_HEIGHT_FRACTION = 0.85
_GRAPH_LABEL_WIDTH_FRACTION = 1.5
# Space between neighbouring components (and between rows of components),
# measured between the outermost node edges. It is wider than the gap between
# connected nodes (1.5 - 2 x 0.45 = 0.6) so components still read as separate.
_GRAPH_COMPONENT_GAP = 1.0
# Edges are filled strips in data units, so they thin out with the nodes on a
# small canvas instead of keeping a fixed point width. Width relative to the
# node radius, wider for sparse components than for dense ones.
_GRAPH_EDGE_WIDTH_FRACTION = 0.26
_GRAPH_DENSE_EDGE_WIDTH_FRACTION = 0.14
# Edges of dense components are translucent so crossings stay legible.
_GRAPH_DENSE_EDGE_ALPHA = 0.55
# A component is dense when it has more than this many edges per node.
_GRAPH_DENSE_EDGES_PER_NODE = 2.5
# Largest drawn node radius, in points (about 1.4x the old fixed marker). A small
# graph on a large canvas stops growing here and is centred, rather than turning
# into a few huge discs.
GRAPH_NODE_MAX_RADIUS_PT = 22.0
# Autoscale margin around the outermost nodes, as a fraction of the graph extent.
_GRAPH_MARGIN_FRACTION = 0.03


@dataclass(frozen=True, slots=True)
class _GraphComponentLayout:
    """One connected component laid out around its own centre, in data units."""

    members: tuple[int, ...]
    points: np.ndarray
    width: float
    height: float


def _graph_component_layout(members: Sequence[int], points: np.ndarray) -> _GraphComponentLayout:
    centred = points - np.mean(points, axis=0) if len(points) else np.empty((0, 2), dtype=float)
    span = np.ptp(centred, axis=0) if len(centred) else np.zeros(2, dtype=float)
    padding = 2.0 * _GRAPH_NODE_MAX_RADIUS
    return _GraphComponentLayout(
        members=tuple(int(member) for member in members),
        points=centred,
        width=float(span[0]) + padding,
        height=float(span[1]) + padding,
    )


def _shelf_rows(
    components: Sequence[_GraphComponentLayout], row_limit: float
) -> list[list[_GraphComponentLayout]]:
    """Split ``components`` (in order) into rows no wider than ``row_limit``."""

    rows: list[list[_GraphComponentLayout]] = []
    current: list[_GraphComponentLayout] = []
    current_width = 0.0
    for component in components:
        projected = (
            component.width
            if not current
            else current_width + _GRAPH_COMPONENT_GAP + component.width
        )
        if current and projected > row_limit + 1e-9:
            rows.append(current)
            current = [component]
            current_width = component.width
        else:
            current.append(component)
            current_width = projected
    if current:
        rows.append(current)
    return rows


def _rows_extent(rows: Sequence[Sequence[_GraphComponentLayout]]) -> tuple[float, float]:
    width = max(
        sum(component.width for component in row) + _GRAPH_COMPONENT_GAP * (len(row) - 1)
        for row in rows
    )
    height = sum(max(component.height for component in row) for row in rows)
    return width, height + _GRAPH_COMPONENT_GAP * (len(rows) - 1)


def pack_graph_components(
    components: Sequence[_GraphComponentLayout],
    target_aspect: float,
) -> dict[int, tuple[float, float]]:
    """Arrange components in rows that best fill a ``target_aspect`` (width / height) area.

    Components keep their order (matching the cluster summary table) and are
    placed in rows. Every row width a run of consecutive components can make
    is tried as the row limit, and the arrangement that lets the graph be drawn
    largest in the target area wins, so a wide canvas gets few long rows and a
    tall one gets more, shorter rows. Returns node positions centred on the
    origin.
    """

    if not components:
        return {}
    aspect = target_aspect if np.isfinite(target_aspect) and target_aspect > 0.0 else 1.6
    widths = [component.width for component in components]
    candidates = {max(widths)}
    for start in range(len(components)):
        run = 0.0
        for stop in range(start, len(components)):
            run += widths[stop] + (_GRAPH_COMPONENT_GAP if stop > start else 0.0)
            candidates.add(run)
    best_rows: list[list[_GraphComponentLayout]] = []
    best_scale = -1.0
    for limit in sorted(candidate for candidate in candidates if candidate >= max(widths) - 1e-9):
        rows = _shelf_rows(components, limit)
        width, height = _rows_extent(rows)
        # Scale at which this arrangement fits an area ``aspect`` wide and 1 high.
        scale = min(aspect / width, 1.0 / height)
        if scale > best_scale + 1e-12:
            best_scale = scale
            best_rows = rows

    total_width, total_height = _rows_extent(best_rows)
    positions: dict[int, tuple[float, float]] = {}
    top = 0.5 * total_height
    for row in best_rows:
        row_width = sum(component.width for component in row) + _GRAPH_COMPONENT_GAP * (
            len(row) - 1
        )
        row_height = max(component.height for component in row)
        x = -0.5 * row_width
        centre_y = top - 0.5 * row_height
        for component in row:
            centre_x = x + 0.5 * component.width
            for member, point in zip(component.members, component.points, strict=True):
                positions[member] = (float(centre_x + point[0]), float(centre_y + point[1]))
            x += component.width + _GRAPH_COMPONENT_GAP
        top -= row_height + _GRAPH_COMPONENT_GAP
    return positions


def _graph_edge_strip(
    start: Sequence[float], end: Sequence[float], half_width: float
) -> np.ndarray:
    """Return the four corners of a straight edge ``2 * half_width`` wide, in data units."""

    start_point = np.asarray(start, dtype=float)
    end_point = np.asarray(end, dtype=float)
    direction = end_point - start_point
    length = float(np.linalg.norm(direction))
    if length <= 1e-12:
        return np.repeat(start_point[np.newaxis, :], 4, axis=0)
    normal = np.array([-direction[1], direction[0]]) / length * half_width
    return np.array(
        [start_point + normal, end_point + normal, end_point - normal, start_point - normal]
    )


def _graph_node_radius(points: np.ndarray) -> float:
    """Return a node radius (data units) that keeps every pair of nodes apart."""

    if len(points) < 2:
        return _GRAPH_NODE_MAX_RADIUS
    distances = np.linalg.norm(points[:, np.newaxis, :] - points[np.newaxis, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    closest = float(np.min(distances))
    if not np.isfinite(closest) or closest <= 0.0:
        return _GRAPH_NODE_MAX_RADIUS
    return min(_GRAPH_NODE_MAX_RADIUS, _GRAPH_NODE_GAP_FRACTION * closest)


def _graph_node_label(text: str, centre: tuple[float, float], radius: float) -> PathPatch:
    """Return ``text`` as a filled outline centred on a node, sized in data units.

    A text outline scales with the axes like the node circle does, whereas a
    ``Text`` artist keeps a fixed point size however small the canvas gets.
    """

    path = TextPath((0.0, 0.0), text, size=1.0, prop=FontProperties(family=plot_font_families()))
    extents = path.get_extents()
    scale = min(
        _GRAPH_LABEL_HEIGHT_FRACTION * radius / max(extents.height, 1e-9),
        _GRAPH_LABEL_WIDTH_FRACTION * radius / max(extents.width, 1e-9),
    )
    transform = (
        Affine2D()
        .translate(-0.5 * (extents.x0 + extents.x1), -0.5 * (extents.y0 + extents.y1))
        .scale(scale)
        .translate(*centre)
    )
    return PathPatch(
        transform.transform_path(path),
        facecolor=plot_series_colours().label_on_tint,
        edgecolor="none",
        zorder=4,
    )


def format_energy(value: float | None) -> str:
    """Format a relative energy in eV for clustering and workspace tables."""

    return "" if value is None else f"{float(value):.5f}"


def _format_fractional(position: Sequence[float] | None, *, precision: int = 4) -> str:
    if position is None or len(position) != 3:
        return ""
    return f"({float(position[0]):.{precision}f}, {float(position[1]):.{precision}f}, {float(position[2]):.{precision}f})"


def wyckoff_assignment_text(match: Mapping[str, object] | None) -> str:
    """Return the one-line Wyckoff assignment label for a cluster."""

    if match is None:
        return "Wyckoff unavailable"
    label = str(match.get("label", "")).strip()
    position = match.get("fractional_position")
    fractional = None
    if isinstance(position, (list, tuple)) and len(position) == 3:
        try:
            fractional = tuple(float(value) for value in position)
        except (TypeError, ValueError):
            fractional = None
    if label and fractional is not None:
        return f"{_format_fractional(fractional)} {label}"
    if label:
        return label
    return "Wyckoff unavailable"


def wyckoff_assignment_tooltip(match: Mapping[str, object] | None) -> str:
    """Return the multi-line tooltip describing a cluster's Wyckoff assignment."""

    if match is None:
        return ""
    rows: list[str] = []
    group = match.get("space_group_symbol")
    number = match.get("space_group_number")
    if group:
        rows.append(f"Space group: {group}" + (f" ({number})" if number else ""))
    site_symmetry = match.get("site_symmetry_symbol")
    if site_symmetry:
        rows.append(f"Site symmetry: {site_symmetry}")
    max_distance = match.get("max_distance_ang")
    mean_distance = match.get("mean_distance_ang")
    try:
        rows.append(f"Max distance: {float(max_distance):.4f} Å")
    except (TypeError, ValueError):
        pass
    try:
        rows.append(f"Mean distance: {float(mean_distance):.4f} Å")
    except (TypeError, ValueError):
        pass
    warnings = match.get("warnings")
    if isinstance(warnings, list) and warnings:
        rows.extend(str(warning) for warning in warnings)
    return "\n".join(rows)


class _ToleranceScanThread(QThread):
    """Count connected components across the tolerance grid off the GUI thread."""

    #: The scan rows, or the error text when the scan failed.
    scanned = Signal(object)

    def __init__(
        self,
        sites: Sequence[RelaxedMuonSite],
        host_structure: Structure,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._sites = tuple(sites)
        self._host_structure = host_structure

    def run(self) -> None:  # noqa: D401 - QThread API.
        try:
            rows = scan_connected_component_tolerances(
                self._sites, self._host_structure, start_ang=0.0, stop_ang=1.0, points=51
            )
        except Exception as exc:  # noqa: BLE001 - reported to the dialog, never lost
            self.scanned.emit(str(exc) or type(exc).__name__)
            return
        self.scanned.emit(rows)


class RelaxationClusteringDialog(StructureViewerDialog):
    """Dialog for clustering one structural-relaxation analysis workspace."""

    clustering_applied = Signal(dict)

    def __init__(
        self,
        *,
        workspace: Mapping[str, object],
        host_structure: Structure,
        sites: Sequence[RelaxedMuonSite],
        apply_confirmation: GroupingConfirmation | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Clustering - {workspace_name(workspace)}")
        # Asked before a grouping is applied (an analysis pinned to the summary).
        self._apply_confirmation = apply_confirmation
        self.resize(clamped_size(self, 1240, 820))
        self.setMinimumSize(900, 620)
        self._workspace = dict(workspace)
        self._host_structure = host_structure
        self._sites = normalize_site_energies(sites)
        self._current_labels: tuple[int, ...] = ()
        self._current_clusters: tuple[RelaxationClusterSummary, ...] = ()
        self._current_wyckoff_assignments: tuple[ClusterWyckoffAssignment, ...] = ()
        # The k k-means used: at most the number of distinct sites.
        self._current_kmeans_k: int | None = None
        self._scan_thread: _ToleranceScanThread | None = None
        # Set once the dialog closes, so a scan result delivered late is dropped.
        self._closed = False
        # Control edits regroup once the edits pause, not on every step.
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(_CLUSTERING_EDIT_DELAY_MS)
        self._refresh_timer.timeout.connect(self._refresh)
        # ``finished`` comes from every way the dialog ends (accept, reject, close).
        self.finished.connect(self._stop_background_work)
        self._tolerance_scan = parse_tolerance_scan(
            (self._clustering_state()).get("tolerance_scan", [])
        )

        self._graph_figure, self._graph_canvas = create_plot_canvas(
            figsize=(5.6, 3.0), transparent=True
        )
        self._graph_layouts: (
            tuple[ConnectedComponentsResult, list[_GraphComponentLayout]] | None
        ) = None
        self._graph_canvas.mpl_connect("resize_event", self._on_graph_canvas_resized)
        self._scan_figure, self._scan_canvas = create_plot_canvas(
            figsize=(5.6, 2.4),
            facecolor=current_palette().bg_surface,
        )
        self._left_figure, self._left_canvas = create_plot_canvas(
            figsize=(6.2, 5.2),
            facecolor=current_palette().bg_surface,
        )
        # Create the viewer WITHOUT a parent so its native VTK/OpenGL render
        # windows are realized lazily, on first show, at their final laid-out
        # position. Passing ``self`` here realizes the HWNDs under the dialog at
        # the origin before ``_build_ui`` reparents the widget into the right
        # splitter pane; on Windows the native windows do not follow that
        # reparent, so the scene renders in the wrong place (top-left) and leaves
        # black placeholders where Qt actually positioned the widget. macOS
        # composites correctly regardless. See host_structure_widget /
        # magnetic_structure_builder for the same parentless pattern.
        self._viewer = self.hold_viewer(AtomicStructureViewer())
        self._viewer_check = ViewerStructureCheck()
        # Columns are sized to content (with the Wyckoff column stretched), so
        # this opts out of the shared stretch-to-fill default.
        self._summary_table = create_workflow_table(
            ("Cluster", "Wyckoff", "Size", "Representative", "Min ΔE (eV)", "Std. dev."),
            default_resize_mode=QHeaderView.ResizeMode.ResizeToContents,
            stretch_last_section=False,
            accessible_name="Clusters",
        )
        header = self._summary_table.horizontalHeader()
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for column in (0, 2, 3, 4, 5):
            item = self._summary_table.horizontalHeaderItem(column)
            if item is None:
                continue
            width = self._summary_table.fontMetrics().horizontalAdvance(item.text()) + 28
            self._summary_table.setColumnWidth(
                column, max(self._summary_table.columnWidth(column), width)
            )

        self._method_combo = QComboBox(self)
        self._method_combo.addItem("Connected Components", _METHOD_CONNECTED)
        self._method_combo.addItem("Hierarchical", _METHOD_HIERARCHICAL)
        self._method_combo.addItem("K-means", _METHOD_KMEANS)
        self._tolerance_input = DecimalLineEdit(self)
        self._tolerance_input.setRange(0.0, 99.0)
        self._tolerance_input.setDecimals(4)
        self._hierarchical_input = DecimalLineEdit(self)
        self._hierarchical_input.setRange(1e-9, 99.0)
        self._hierarchical_input.setDecimals(4)
        self._kmeans_spin = QSpinBox(self)
        self._kmeans_spin.setRange(1, max(len(self._sites), 1))
        self._kmeans_note = QLabel("", self)
        self._kmeans_note.setObjectName("relaxationKmeansNote")
        self._kmeans_note.setWordWrap(True)
        style_hint_text(self._kmeans_note)
        self._wyckoff_tolerance_input = DecimalLineEdit(self)
        self._wyckoff_tolerance_input.setRange(0.0, 99.0)
        self._wyckoff_tolerance_input.setDecimals(4)
        self._scan_button = QPushButton("Scan tolerances", self)
        self._scan_button.setObjectName("relaxationToleranceScanButton")
        self._apply_button = QPushButton("Apply clustering", self)

        self._build_ui()
        self._restore_controls()
        self._connect_signals()
        self._refresh()

    def _clustering_state(self) -> dict[str, object]:
        raw = self._workspace.get("clustering", {})
        return dict(raw) if isinstance(raw, Mapping) else {}

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(SPACING.sm)
        title = QLabel("Clustering", self)
        style_section_title(title)
        subtitle = QLabel(
            "Explore relaxed muon endpoints with graph, hierarchical, or k-means clustering.", self
        )
        subtitle.setWordWrap(True)
        style_section_subtitle(subtitle)
        layout.addWidget(title)
        layout.addWidget(subtitle)

        controls = QFrame(self)
        controls.setObjectName("analysisSliderPanel")
        controls_layout = QGridLayout(controls)
        controls_layout.setContentsMargins(card_margins())
        controls_layout.setHorizontalSpacing(SPACING.md)
        controls_layout.setVerticalSpacing(SPACING.sm)
        controls_layout.addWidget(QLabel("Method", controls), 0, 0)
        controls_layout.addWidget(self._method_combo, 0, 1)
        self._tolerance_label = QLabel("Distance tolerance (Å)", controls)
        self._hierarchical_label = QLabel("Hierarchical t", controls)
        self._kmeans_label = QLabel("Clusters k", controls)
        self._wyckoff_tolerance_label = QLabel("Wyckoff tolerance (Å)", controls)
        controls_layout.addWidget(self._tolerance_label, 0, 2)
        controls_layout.addWidget(self._tolerance_input, 0, 3)
        controls_layout.addWidget(self._hierarchical_label, 0, 4)
        controls_layout.addWidget(self._hierarchical_input, 0, 5)
        controls_layout.addWidget(self._kmeans_label, 0, 6)
        controls_layout.addWidget(self._kmeans_spin, 0, 7)
        controls_layout.addWidget(self._kmeans_note, 1, 0, 1, 11)
        controls_layout.addWidget(self._wyckoff_tolerance_label, 0, 9)
        controls_layout.addWidget(self._wyckoff_tolerance_input, 0, 10)
        controls_layout.setColumnStretch(8, 1)
        layout.addWidget(controls)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setChildrenCollapsible(False)

        left = QWidget(splitter)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(SPACING.sm)
        self._connected_panel = QWidget(left)
        connected_layout = QVBoxLayout(self._connected_panel)
        connected_layout.setContentsMargins(0, 0, 0, 0)
        connected_layout.setSpacing(SPACING.sm)
        scan_panel = QFrame(self._connected_panel)
        scan_panel.setObjectName("connectedToleranceScanPanel")
        scan_layout = QGridLayout(scan_panel)
        scan_layout.setContentsMargins(card_margins())
        scan_layout.setSpacing(0)
        self._scan_frame = PlotFrame(self._scan_canvas, title="Tolerance scan", parent=scan_panel)
        self._scan_frame.add_overlay_widget(self._scan_button)
        scan_layout.addWidget(self._scan_frame, 0, 0)
        self._graph_frame = PlotFrame(
            self._graph_canvas, title="Connected components", parent=self._connected_panel
        )
        connected_layout.addWidget(self._graph_frame, 3)
        connected_layout.addWidget(scan_panel, 2)
        self._soprano_panel = QWidget(left)
        soprano_layout = QVBoxLayout(self._soprano_panel)
        soprano_layout.setContentsMargins(0, 0, 0, 0)
        self._hier_toolbar = ClusterDendrogramToolbar(self._left_canvas, self._soprano_panel)
        self._hier_toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._hier_toolbar.setMovable(False)
        self._hier_toolbar.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        soprano_layout.addWidget(self._hier_toolbar)
        self._left_frame = PlotFrame(
            self._left_canvas, title="Clustering plot", parent=self._soprano_panel
        )
        soprano_layout.addWidget(self._left_frame, 1)
        left_layout.addWidget(self._connected_panel, 1)
        left_layout.addWidget(self._soprano_panel, 1)

        right = QWidget(splitter)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(SPACING.sm)
        self._viewer.setMinimumHeight(300)
        right_layout.addWidget(self._viewer, 2)
        right_layout.addWidget(self._summary_table, 1)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)
        self._main_splitter = splitter
        self._main_splitter_user_sized = False
        # splitterMoved fires only for drags, never for setSizes().
        splitter.splitterMoved.connect(self._on_main_splitter_moved)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.addButton(self._apply_button, QDialogButtonBox.ButtonRole.ApplyRole)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _apply_default_split(self) -> None:
        """Split the plot and viewer panes until the user drags the handle.

        The right pane gets half the width, or more when its summary table
        needs it (so Wyckoff assignments are not truncated); the plot pane
        always keeps its minimum width.
        """

        splitter = self._main_splitter
        if self._main_splitter_user_sized or splitter.count() < 2:
            return
        total = splitter.width() - splitter.handleWidth()
        if total <= 0:
            return
        plot_minimum = splitter.widget(0).minimumSizeHint().width()
        right = max(total // 2, table_natural_width(self._summary_table))
        right = max(min(right, total - plot_minimum), 1)
        splitter.setSizes([total - right, right])

    def _on_main_splitter_moved(self, _position: int, _index: int) -> None:
        self._main_splitter_user_sized = True

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().showEvent(event)
        QTimer.singleShot(0, self._apply_default_split)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().resizeEvent(event)
        QTimer.singleShot(0, self._apply_default_split)

    def _restore_controls(self) -> None:
        state = self._clustering_state()
        method = str(state.get("method", _METHOD_CONNECTED))
        index = self._method_combo.findData(method)
        self._method_combo.setCurrentIndex(max(index, 0))
        try:
            self._tolerance_input.setValue(float(state.get("connected_tolerance_ang", 0.25)))
        except (TypeError, ValueError):
            self._tolerance_input.setValue(0.25)
        try:
            self._hierarchical_input.setValue(float(state.get("hierarchical_t", 0.3)))
        except (TypeError, ValueError):
            self._hierarchical_input.setValue(0.3)
        try:
            self._kmeans_spin.setValue(
                min(max(int(state.get("kmeans_k", 4)), 1), max(len(self._sites), 1))
            )
        except (TypeError, ValueError):
            self._kmeans_spin.setValue(min(4, max(len(self._sites), 1)))
        try:
            self._wyckoff_tolerance_input.setValue(
                float(state.get("wyckoff_match_tolerance_ang", 0.25))
            )
        except (TypeError, ValueError):
            self._wyckoff_tolerance_input.setValue(0.25)

    def _connect_signals(self) -> None:
        self._method_combo.currentIndexChanged.connect(self._on_method_changed)
        self._tolerance_input.editingFinished.connect(self._schedule_refresh)
        self._hierarchical_input.editingFinished.connect(self._schedule_refresh)
        self._kmeans_spin.valueChanged.connect(lambda *_: self._schedule_refresh())
        self._wyckoff_tolerance_input.editingFinished.connect(self._schedule_refresh)
        self._scan_button.clicked.connect(self._scan_tolerances)
        self._apply_button.clicked.connect(self._apply)

    def _method(self) -> str:
        data = self._method_combo.currentData()
        return str(data) if isinstance(data, str) else _METHOD_CONNECTED

    def _sync_controls(self) -> None:
        method = self._method()
        connected = method == _METHOD_CONNECTED
        hierarchical = method == _METHOD_HIERARCHICAL
        kmeans = method == _METHOD_KMEANS
        self._tolerance_label.setVisible(connected)
        self._tolerance_input.setVisible(connected)
        self._scan_button.setVisible(connected)
        self._hierarchical_label.setVisible(hierarchical)
        self._hierarchical_input.setVisible(hierarchical)
        self._kmeans_label.setVisible(kmeans)
        self._kmeans_spin.setVisible(kmeans)
        self._kmeans_note.setVisible(kmeans and bool(self._kmeans_note.text()))
        self._hier_toolbar.setVisible(hierarchical)
        self._connected_panel.setVisible(connected)
        self._soprano_panel.setVisible(not connected)

    def _on_method_changed(self, _index: int) -> None:
        self._sync_controls()
        self._refresh()

    def _schedule_refresh(self) -> None:
        """Regroup once the control edits pause."""

        self._refresh_timer.start()

    def _flush_pending_refresh(self) -> None:
        """Regroup now if an edit is still waiting, so what is applied matches the controls."""

        if self._refresh_timer.isActive():
            self._refresh()

    def _scan_tolerances(self) -> None:
        """Scan the tolerance grid on a worker thread; the plot updates when it finishes."""

        if self._scan_thread is not None:
            return
        self._scan_button.setEnabled(False)
        self._scan_button.setText("Scanning…")
        thread = _ToleranceScanThread(self._sites, self._host_structure, self)
        thread.scanned.connect(self._on_tolerance_scan_finished)
        self._scan_thread = thread
        thread.start()

    def _on_tolerance_scan_finished(self, outcome: object) -> None:
        thread, self._scan_thread = self._scan_thread, None
        if thread is not None:
            thread.wait()
            thread.deleteLater()
        if self._closed:
            return
        self._scan_button.setEnabled(True)
        self._scan_button.setText("Scan tolerances")
        if isinstance(outcome, str):
            QMessageBox.warning(self, "Tolerance scan failed", outcome)
            return
        # Points evaluated while the scan ran are kept beside the scanned grid.
        rows = dict(parse_tolerance_scan(self._tolerance_scan))
        rows.update({round(float(t), 10): int(count) for t, count in outcome})  # type: ignore[union-attr]
        self._tolerance_scan = tuple(sorted(rows.items()))
        self._refresh()

    def _stop_background_work(self, _result: int = 0) -> None:
        """Stop a pending regroup and let a running scan finish as the dialog ends.

        The scan takes well under a second; its result, delivered after this,
        is dropped.
        """

        self._closed = True
        self._refresh_timer.stop()
        if self._scan_thread is not None:
            self._scan_thread.wait()

    def _refresh(self) -> None:
        self._refresh_timer.stop()
        self._sync_controls()
        if not self._sites:
            return
        try:
            if self._method() == _METHOD_CONNECTED:
                result = cluster_connected_components(
                    self._sites,
                    self._host_structure,
                    tolerance_ang=self._tolerance_input.value(),
                )
                self._current_labels = result.cluster_labels
                self._current_clusters = result.clusters
                self._current_kmeans_k = None
                self._append_scan_point(result)
                self._render_connected(result)
            else:
                result = cluster_soprano_style(
                    self._sites,
                    self._host_structure,
                    method=self._method(),
                    hierarchical_t=self._hierarchical_input.value(),
                    kmeans_k=self._kmeans_spin.value(),
                )
                self._current_labels = result.cluster_labels
                self._current_clusters = feature_summary_to_relaxation_clusters(
                    self._sites, result.summary
                )
                self._current_kmeans_k = (
                    result.summary.clustering_kmeans_k if self._method() == _METHOD_KMEANS else None
                )
                self._render_soprano(result)
            self._current_wyckoff_assignments = assign_cluster_wyckoff_sites(
                self._sites,
                self._current_clusters,
                self._host_structure,
                match_tolerance_ang=self._wyckoff_tolerance_input.value(),
            )
        except Exception as exc:  # noqa: BLE001
            self._show_plot_error(str(exc))
            return
        self._update_kmeans_note()
        self._render_viewer()
        self._populate_summary_table()

    def _update_kmeans_note(self) -> None:
        requested = int(self._kmeans_spin.value())
        used = self._current_kmeans_k
        if used is not None and used < requested:
            self._kmeans_note.setText(
                f"K-means used {used} clusters: the sites have only {used} distinct "
                "positions and energies, so a larger k would split one site."
            )
        else:
            self._kmeans_note.setText("")
        self._kmeans_note.setVisible(
            self._method() == _METHOD_KMEANS and bool(self._kmeans_note.text())
        )

    def _append_scan_point(self, result: ConnectedComponentsResult) -> None:
        rows = dict(parse_tolerance_scan(self._tolerance_scan))
        rows[round(float(result.tolerance_ang), 10)] = len(result.clusters)
        self._tolerance_scan = tuple(
            (float(key), int(value)) for key, value in sorted(rows.items())
        )

    def _show_plot_error(self, text: str) -> None:
        figure = self._graph_figure if self._method() == _METHOD_CONNECTED else self._left_figure
        canvas = self._graph_canvas if self._method() == _METHOD_CONNECTED else self._left_canvas
        figure.clear()
        axis = figure.add_subplot(111)
        axis.axis("off")
        axis.text(0.5, 0.5, text, ha="center", va="center", color=current_palette().text_muted)
        canvas.draw_idle()

    @staticmethod
    def _spring_component_layout(members: Sequence[int], adjacency: np.ndarray) -> np.ndarray:
        count = len(members)
        if count == 0:
            return np.empty((0, 2), dtype=float)
        if count == 1:
            return np.zeros((1, 2), dtype=float)
        if count == 2:
            return np.asarray(
                [[-0.5 * _GRAPH_NODE_SPACING, 0.0], [0.5 * _GRAPH_NODE_SPACING, 0.0]], dtype=float
            )

        angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
        positions = np.column_stack((np.cos(angles), np.sin(angles))).astype(float)
        local_adjacency = np.asarray(adjacency[np.ix_(members, members)], dtype=bool)
        ideal = 1.0 / np.sqrt(float(count))
        temperature = 0.22
        for _ in range(140):
            delta = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
            distances = np.linalg.norm(delta, axis=2)
            distances = np.where(distances < 1e-6, 1e-6, distances)
            direction = delta / distances[:, :, np.newaxis]
            repulsive = (ideal * ideal / distances)[:, :, np.newaxis] * direction
            displacement = np.sum(repulsive, axis=1)
            for left in range(count):
                for right in range(left + 1, count):
                    if not local_adjacency[left, right]:
                        continue
                    vector = positions[left] - positions[right]
                    distance = max(float(np.linalg.norm(vector)), 1e-6)
                    attractive = (distance * distance / ideal) * vector / distance
                    displacement[left] -= attractive
                    displacement[right] += attractive
            lengths = np.linalg.norm(displacement, axis=1)
            scale = np.minimum(lengths, temperature) / np.where(lengths < 1e-6, 1.0, lengths)
            positions += displacement * scale[:, np.newaxis]
            positions -= np.mean(positions, axis=0)
            temperature *= 0.96

        positions -= np.mean(positions, axis=0)
        if count > 2:
            _, _, vh = np.linalg.svd(positions, full_matrices=False)
            positions = positions @ vh.T
        span = np.ptp(positions, axis=0)
        largest_span = max(float(np.max(span)), 1e-6)
        # Fit small components to a 1.95-unit box as before, but keep the typical
        # gap between neighbouring nodes at the 1.5 units a connected pair gets:
        # a long chain crammed into that box left neighbours ~0.2 units apart,
        # so its nodes had to shrink to a few pixels. The median nearest-neighbour
        # gap is used because the spring layout spaces chain ends more tightly;
        # _graph_node_radius still keeps the closest pair from touching.
        distances = np.linalg.norm(
            positions[:, np.newaxis, :] - positions[np.newaxis, :, :], axis=2
        )
        np.fill_diagonal(distances, np.inf)
        typical_gap = max(float(np.median(np.min(distances, axis=1))), 1e-6)
        return positions * max(1.95 / largest_span, _GRAPH_NODE_SPACING / typical_gap)

    @classmethod
    def _graph_component_layouts(
        cls, result: ConnectedComponentsResult
    ) -> list[_GraphComponentLayout]:
        adjacency = np.asarray(result.adjacency_matrix, dtype=int)
        return [
            _graph_component_layout(
                cluster.member_indexes,
                cls._spring_component_layout(list(cluster.member_indexes), adjacency),
            )
            for cluster in result.clusters
        ]

    def _graph_target_aspect(self) -> float:
        box = self._graph_figure.bbox
        return float(box.width) / float(box.height) if box.height > 0 else 1.6

    def _on_graph_canvas_resized(self, _event) -> None:
        """Redraw the graph for the new canvas size.

        The packing follows the canvas shape and the node-size cap follows its
        size. Only the cheap packing and patch building are redone; the spring
        layout of each component is cached with its clustering result.
        """

        if self._graph_layouts is None or self._method() != _METHOD_CONNECTED:
            return
        self._draw_connected_graph()

    def _cap_graph_node_size(
        self, axis, centres: Sequence[tuple[float, float]], radius: float
    ) -> None:
        """Widen the view so nodes are drawn no larger than ``GRAPH_NODE_MAX_RADIUS_PT``.

        Below the cap the axes autoscale, so the graph fills the canvas.
        """

        figure = self._graph_figure
        # The axes get the figure minus constrained layout's padding on each side;
        # sizing against the whole figure would leave capped nodes a pixel or two
        # short of the cap.
        engine = figure.get_layout_engine()
        pads = engine.get() if engine is not None and hasattr(engine, "get") else {}
        width = figure.bbox.width - 2.0 * float(pads.get("w_pad", 0.0)) * figure.dpi
        height = figure.bbox.height - 2.0 * float(pads.get("h_pad", 0.0)) * figure.dpi
        if not centres or width <= 0 or height <= 0:
            return
        points = np.asarray(centres, dtype=float)
        low = points.min(axis=0) - radius
        high = points.max(axis=0) + radius
        span = np.maximum(high - low, 1e-9) * (1.0 + 2.0 * _GRAPH_MARGIN_FRACTION)
        pixels_per_unit = min(width / span[0], height / span[1])
        max_radius_px = GRAPH_NODE_MAX_RADIUS_PT * figure.dpi / 72.0
        if pixels_per_unit * radius <= max_radius_px:
            return
        capped = max_radius_px / radius
        centre = 0.5 * (low + high)
        axis.set_xlim(centre[0] - 0.5 * width / capped, centre[0] + 0.5 * width / capped)
        axis.set_ylim(centre[1] - 0.5 * height / capped, centre[1] + 0.5 * height / capped)
        # Both limits are now fixed, so keep the aspect by adjusting the axes box
        # (it already matches these limits); "datalim" would have to override one
        # of them and logs a warning on every redraw.
        axis.set_aspect("equal", adjustable="box")

    def _draw_connected_graph(self) -> None:
        if self._graph_layouts is None:
            return
        result, layouts = self._graph_layouts
        colors = cluster_color_map(result.cluster_labels)
        self._graph_figure.clear()
        self._graph_figure.patch.set_alpha(0.0)
        axis = self._graph_figure.add_subplot(111)
        axis.set_facecolor("none")
        labels = np.asarray(result.cluster_labels, dtype=int)
        adjacency = np.asarray(result.adjacency_matrix, dtype=int)
        positions = pack_graph_components(layouts, self._graph_target_aspect())
        centres = [positions.get(index, (float(index), 0.0)) for index in range(len(labels))]
        radius = _graph_node_radius(np.asarray(centres, dtype=float).reshape(-1, 2))

        for layout in layouts:
            members = layout.members
            edges = [
                (left, right)
                for position, left in enumerate(members)
                for right in members[position + 1 :]
                if adjacency[left, right] > 0
            ]
            if not edges:
                continue
            dense = len(edges) > _GRAPH_DENSE_EDGES_PER_NODE * len(members)
            half_width = (
                0.5
                * radius
                * (_GRAPH_DENSE_EDGE_WIDTH_FRACTION if dense else _GRAPH_EDGE_WIDTH_FRACTION)
            )
            color = colors.get(int(labels[members[0]]), current_palette().accent)
            axis.add_collection(
                PolyCollection(
                    [
                        _graph_edge_strip(centres[left], centres[right], half_width)
                        for left, right in edges
                    ],
                    facecolors=color,
                    edgecolors="none",
                    linewidths=0.0,
                    alpha=_GRAPH_DENSE_EDGE_ALPHA if dense else 1.0,
                    zorder=1,
                )
            )

        for index, (label, centre) in enumerate(zip(labels, centres, strict=True)):
            color = colors.get(int(label), current_palette().accent)
            # add_patch grows the data limits by the whole circle, so autoscaling
            # keeps every node inside the axes at any canvas size.
            border = Circle(
                centre, radius, facecolor=color, edgecolor="none", linewidth=0.0, zorder=2
            )
            border.set_gid(GRAPH_NODE_GID)
            axis.add_patch(border)
            axis.add_patch(
                Circle(
                    centre,
                    radius * (1.0 - _GRAPH_NODE_BORDER_FRACTION),
                    facecolor=_lightened_cluster_color(color),
                    edgecolor="none",
                    linewidth=0.0,
                    zorder=3,
                )
            )
            axis.add_patch(_graph_node_label(str(index + 1), centre, radius))
        axis.set_aspect("equal", adjustable="datalim")
        axis.margins(_GRAPH_MARGIN_FRACTION)
        self._cap_graph_node_size(axis, centres, radius)
        axis.axis("off")
        self._graph_canvas.draw_idle()

    def _render_connected(self, result: ConnectedComponentsResult) -> None:
        self._graph_layouts = (result, self._graph_component_layouts(result))
        self._draw_connected_graph()

        self._scan_figure.clear()
        self._scan_figure.set_facecolor(current_palette().bg_surface)
        scan_axis = self._scan_figure.add_subplot(111)
        style_plot_axes(scan_axis)
        scan_rows = parse_tolerance_scan(self._tolerance_scan)
        if scan_rows:
            x_values, y_values = zip(*scan_rows, strict=False)
            scan_axis.plot(
                x_values,
                y_values,
                marker="o",
                linestyle="-",
                color=categorical_colour(0),
                linewidth=1.5,
            )
            scan_axis.axvline(
                result.tolerance_ang,
                color=plot_series_colours().threshold,
                linestyle="-",
                linewidth=1.0,
                alpha=0.55,
            )
        scan_axis.set_xlabel("Tolerance (Å)")
        scan_axis.set_ylabel("Clusters")
        self._scan_canvas.draw_idle()

    def _render_soprano(self, result) -> None:
        self._left_figure.clear()
        axis = self._left_figure.add_subplot(111)
        axis.set_facecolor(current_palette().bg_surface)
        if self._method() == _METHOD_HIERARCHICAL:
            if not result.linkage_matrix:
                axis.axis("off")
                axis.text(
                    0.5,
                    0.5,
                    "Only one relaxed site is available.",
                    ha="center",
                    va="center",
                    color=current_palette().text_muted,
                )
                self._left_canvas.draw_idle()
                return
            draw_cluster_dendrogram(
                axis,
                result,
                leaf_labels=[str(index + 1) for index in range(len(self._sites))],
            )
            axis.axhline(
                self._hierarchical_input.value(),
                color=plot_series_colours().threshold,
                linestyle="--",
                linewidth=1.2,
            )
            axis.set_ylabel("Distance")
            axis.set_xlabel("Relaxed site")
        else:
            colors = cluster_color_map(result.cluster_labels)
            vectors = np.asarray(result.normalized_genome_vectors, dtype=float)
            if len(vectors) == 0:
                axis.text(
                    0.5,
                    0.5,
                    "No sites available.",
                    ha="center",
                    va="center",
                    color=current_palette().text_muted,
                )
            else:
                origin = np.mean(vectors, axis=0)
                centred = vectors - origin
                if len(vectors) == 1:
                    points = np.zeros((1, 2), dtype=float)
                else:
                    _, _, vh = np.linalg.svd(centred, full_matrices=False)
                    components = vh[:2]
                    if components.shape[0] == 1:
                        components = np.vstack(
                            [components, np.zeros((1, components.shape[1]), dtype=float)]
                        )
                    points = centred @ components.T
                axis.scatter(
                    points[:, 0],
                    points[:, 1],
                    c=[
                        colors.get(int(label), current_palette().accent)
                        for label in result.cluster_labels
                    ],
                    s=96,
                    edgecolors=current_palette().bg_surface,
                )
                for index, point in enumerate(points, start=1):
                    axis.text(
                        point[0],
                        point[1],
                        f" {index}",
                        color=current_palette().text_primary,
                        va="center",
                    )
                axis.set_xlabel("PC1")
                axis.set_ylabel("PC2")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        style_plot_axes(axis, facecolor=current_palette().bg_surface, grid=False)
        self._left_canvas.draw_idle()

    def _render_viewer(self) -> None:
        colors = cluster_color_map(self._current_labels)
        sites = normalize_site_energies(self._sites)
        positions = [site.cartesian_position_ang for site in sites]
        overlays = [
            {
                "positions": positions,
                "colors": [
                    colors.get(int(label), current_palette().accent)
                    for label in self._current_labels
                ],
                "radii": [MUON_VIEWER_RADIUS_ANG] * len(positions),
                "alpha": 0.96,
                "sources": [("relaxation", str(site.job_id)) for site in sites],
            }
        ]
        change = self._viewer_check.change(self._host_structure)
        with self._viewer.batch_update():
            # A regroup recolours the sites on the same host: the view stays as it is.
            if change.geometry:
                self._viewer.set_structure(self._host_structure)
            elif change.properties:
                self._viewer.set_structure_preserving_view(self._host_structure)
            self._viewer.set_point_overlays(overlays)
        self._viewer_check.remember(self._host_structure)

    def _populate_summary_table(self) -> None:
        self._summary_table.setRowCount(0)
        assignments = {
            int(assignment.cluster_index): dataclass_to_plain(assignment.match)
            for assignment in self._current_wyckoff_assignments
        }
        for cluster in self._current_clusters:
            row = self._summary_table.rowCount()
            self._summary_table.insertRow(row)
            wyckoff_match = assignments.get(int(cluster.cluster_index))
            values = [
                str(cluster.cluster_index),
                wyckoff_assignment_text(wyckoff_match),
                str(cluster.size),
                str(cluster.representative_index + 1),
                format_energy(cluster.minimum_relative_energy_ev),
                format_energy(cluster.standard_deviation_ev),
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 1:
                    item.setToolTip(wyckoff_assignment_tooltip(wyckoff_match))
                self._summary_table.setItem(row, column, item)
        self._summary_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch
        )

    def _apply(self) -> None:
        self._flush_pending_refresh()
        if not self._current_labels:
            QMessageBox.warning(
                self, "No clustering", "Run clustering before applying it to the workspace."
            )
            return
        confirmation = self._apply_confirmation
        if confirmation is not None and (
            workflow_table_utils.confirm_choice(
                self,
                confirmation.title,
                confirmation.text,
                (("apply", confirmation.accept_label), ("cancel", "Cancel")),
                default="cancel",
                escape="cancel",
                detail=confirmation.detail,
            )
            != "apply"
        ):
            # Cancel leaves the dialog open on the grouping it shows.
            return
        settings = {
            "method": self._method(),
            "connected_tolerance_ang": float(self._tolerance_input.value()),
            "hierarchical_t": float(self._hierarchical_input.value()),
            "kmeans_k": int(self._kmeans_spin.value()),
            "wyckoff_match_tolerance_ang": float(self._wyckoff_tolerance_input.value()),
        }
        grouping = SiteGrouping(
            method=self._method(),
            cluster_labels=tuple(self._current_labels),
            clusters=tuple(self._current_clusters),
            wyckoff_assignments=tuple(self._current_wyckoff_assignments),
            kmeans_k_used=self._current_kmeans_k,
        )
        # The grouping record states the symmetry used now, against the host it ran on.
        clustering = grouped_clustering_state(
            settings,
            grouping,
            self._host_structure,
            tolerance_scan=parse_tolerance_scan(self._tolerance_scan),
        )
        self.clustering_applied.emit(clustering)
        self.accept()
