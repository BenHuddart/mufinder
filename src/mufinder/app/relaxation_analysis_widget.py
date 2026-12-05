"""Workspace UI for analysing completed structural relaxations."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
from dataclasses import dataclass
from uuid import UUID, uuid4

from ase.data import atomic_numbers
from ase.data.colors import jmol_colors
from matplotlib import colors as mcolors
from matplotlib.collections import PolyCollection
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
import numpy as np
from PySide6.QtCore import QEvent, QSignalBlocker, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QGridLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.text_editing import refresh_line_edit
from mufinder.app.atomic_structure_viewer import (
    AtomicStructureViewer,
    MUON_VIEWER_RADIUS_ANG,
    viewer_atom_style_for_species,
)
from mufinder.app.cluster_dendrogram import ClusterDendrogramToolbar, draw_cluster_dendrogram
from mufinder.app.decimal_input import DecimalLineEdit
from mufinder.app.plot_canvas import PlotFrame, create_plot_canvas
from mufinder.app.screen_utils import clamped_size
from mufinder.app.export_dialogs import (
    ExportFormat,
    add_format_actions,
    export_muon_sites_cif,
    export_relaxed_structure,
    export_relaxed_structures_to_folder,
)
from mufinder.app.theme import (
    categorical_colour,
    cluster_color_map,
    current_palette,
    is_theme_change_event,
    plot_series_colours,
    style_warning_text,
    status_brush,
    style_hint_text,
    style_plot_axes,
    style_plot_legend,
    style_section_subtitle,
    style_section_title,
    use_tabbed_table_corners,
)
from mufinder.app.viewer_dialog import StructureViewerDialog
from mufinder.app.workflow_table_utils import create_workflow_table, table_natural_width
from mufinder.domain.models import Structure
from mufinder.domain.text import plural
from mufinder.science.relaxation_analysis import (
    AnchoredRelaxedSite,
    ConnectedComponentsResult,
    DisplacementAnalysisResult,
    RelaxationAnalysisError,
    RelaxationClusterSummary,
    RelaxedMuonSite,
    analyze_displacements,
    anchored_sites,
    cluster_connected_components,
    cluster_soprano_style,
    dataclass_to_plain,
    normalize_site_energies,
    parse_tolerance_scan,
    scan_connected_component_tolerances,
    feature_summary_to_relaxation_clusters,
)
from mufinder.services.analysis_grouping import (
    DEFAULT_GROUPING_SETTINGS,
    METHOD_CONNECTED as _METHOD_CONNECTED,
    METHOD_HIERARCHICAL as _METHOD_HIERARCHICAL,
    METHOD_KMEANS as _METHOD_KMEANS,
    SiteGrouping,
    extend_grouping_with_new_sites,
    grouped_clustering_state,
    ungrouped_site_count,
)
from mufinder.services.source_candidates import CompletedRelaxationAnalysisSource
from mufinder.services.structure_export import NO_STRUCTURE_REASON, RelaxedStructureExport
from mufinder.science.structure_io import CifMuonSite
from mufinder.science.wyckoff_analysis import (
    ClusterWyckoffAssignment,
    assign_cluster_wyckoff_sites,
)


_WORKSPACE_SCHEMA_VERSION = 1
#: Item data role holding a site row's relaxation job id (as a string).
_JOB_ID_ROLE = Qt.ItemDataRole.UserRole + 1
#: Item data role holding the status-brush key applied to a tree cell's foreground.
_STATUS_COLOR_ROLE = Qt.ItemDataRole.UserRole + 2
#: How long the clustering dialog waits after a control edit before regrouping,
#: so a run of edits (k-means spin-box steps) regroups once.
_CLUSTERING_EDIT_DELAY_MS = 250
#: Marks a workspace tab's "grouping is out of date" note.
_OUT_OF_DATE_NOTE_PROPERTY = "analysisGroupingOutOfDateNote"


def grouping_out_of_date_note(page: QWidget) -> QLabel | None:
    """Return a workspace tab's note saying its grouping is out of date."""

    for label in page.findChildren(QLabel):
        if label.property(_OUT_OF_DATE_NOTE_PROPERTY):
            return label
    return None


class _EqualInitialHorizontalSplitter(QSplitter):
    """Horizontal splitter that applies an equal first split after layout."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._equal_initial_sizes_pending = True
        self._equal_initial_sizes_scheduled = False
        self._last_equal_width = 0
        self._stable_equal_width_passes = 0

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().showEvent(event)
        self._schedule_equal_initial_sizes()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().resizeEvent(event)
        self._schedule_equal_initial_sizes()

    def _schedule_equal_initial_sizes(self) -> None:
        if (
            self._equal_initial_sizes_pending
            and self.isVisible()
            and not self._equal_initial_sizes_scheduled
        ):
            self._equal_initial_sizes_scheduled = True
            QTimer.singleShot(0, self._apply_equal_initial_sizes)

    def _apply_equal_initial_sizes(self) -> None:
        self._equal_initial_sizes_scheduled = False
        if not self._equal_initial_sizes_pending or self.count() < 2:
            return
        width = self.width()
        if width <= 2:
            self._schedule_equal_initial_sizes()
            return
        self.setSizes([width // 2, width - width // 2])
        if width == self._last_equal_width:
            self._stable_equal_width_passes += 1
        else:
            self._last_equal_width = width
            self._stable_equal_width_passes = 0
        self._equal_initial_sizes_pending = self._stable_equal_width_passes < 2
        self._schedule_equal_initial_sizes()


class RelaxationAnalysisJobDialog(QDialog):
    """Select completed relaxations to add to one analysis workspace."""

    _CHECK_COLUMN = 0
    _LABEL_COLUMN = 1
    _ENERGY_COLUMN = 2
    _FX_COLUMN = 3
    _FY_COLUMN = 4
    _FZ_COLUMN = 5

    def __init__(
        self,
        *,
        title: str,
        sources: Sequence[CompletedRelaxationAnalysisSource],
        excluded_job_ids: set[UUID] | None = None,
        reference_job_ids: set[UUID] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(860, 420)
        self._sources = list(sources)
        self._excluded_job_ids = set(excluded_job_ids or set())
        self._reference_job_ids = set(reference_job_ids or set())
        self._reference_minimum_ev = self._minimum_reference_energy()
        # Columns are sized by resizeColumnsToContents() in _populate, so this
        # opts out of the shared stretch-to-fill default.
        self._table = create_workflow_table(
            ("Add", "Relaxation", "dE vs workspace min (eV)", "fX", "fY", "fZ"),
            default_resize_mode=QHeaderView.ResizeMode.Interactive,
            stretch_last_section=False,
            accessible_name=title,
        )
        self._build_layout()
        self._populate()

    def _minimum_reference_energy(self) -> float | None:
        referenced = [
            float(source.total_energy_ev)
            for source in self._sources
            if source.total_energy_ev is not None
            and (not self._reference_job_ids or source.job_id in self._reference_job_ids)
        ]
        if not referenced:
            referenced = [
                float(source.total_energy_ev)
                for source in self._sources
                if source.total_energy_ev is not None
            ]
        return min(referenced) if referenced else None

    def _relative_energy_text(self, source: CompletedRelaxationAnalysisSource) -> str:
        if source.total_energy_ev is None or self._reference_minimum_ev is None:
            return ""
        return f"{float(source.total_energy_ev) - float(self._reference_minimum_ev):.5f}"

    def _build_layout(self) -> None:
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Select completed structural relaxations to include in this analysis workspace.", self
        )
        intro.setWordWrap(True)
        style_hint_text(intro)
        layout.addWidget(intro)
        layout.addWidget(self._table, 1)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _populate(self) -> None:
        self._table.setRowCount(0)
        for source in self._sources:
            row = self._table.rowCount()
            self._table.insertRow(row)
            check = QTableWidgetItem("")
            check.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsUserCheckable
                | Qt.ItemFlag.ItemIsSelectable
            )
            already_present = source.job_id in self._excluded_job_ids
            check.setCheckState(Qt.CheckState.Unchecked)
            check.setData(Qt.ItemDataRole.UserRole, str(source.job_id))
            if already_present:
                check.setFlags(Qt.ItemFlag.ItemIsSelectable)
                check.setToolTip("Already included in this workspace.")
            self._table.setItem(row, self._CHECK_COLUMN, check)
            label = QTableWidgetItem(source.job_label)
            if already_present:
                label.setToolTip("Already included in this workspace.")
            self._table.setItem(row, self._LABEL_COLUMN, label)
            self._table.setItem(
                row,
                self._ENERGY_COLUMN,
                QTableWidgetItem(self._relative_energy_text(source)),
            )
            for column, value in zip(
                (self._FX_COLUMN, self._FY_COLUMN, self._FZ_COLUMN),
                source.folded_fractional_position,
                strict=True,
            ):
                self._table.setItem(row, column, QTableWidgetItem(f"{float(value):.4f}"))
        self._table.horizontalHeader().setSectionResizeMode(
            self._LABEL_COLUMN, QHeaderView.ResizeMode.Stretch
        )
        self._table.resizeColumnsToContents()

    def _accept_if_valid(self) -> None:
        if not self.selected_job_ids():
            QMessageBox.warning(
                self, "No relaxations selected", "Select at least one completed relaxation."
            )
            return
        self.accept()

    def selected_job_ids(self) -> list[UUID]:
        selected: list[UUID] = []
        for row in range(self._table.rowCount()):
            item = self._table.item(row, self._CHECK_COLUMN)
            if item is None or item.checkState() != Qt.CheckState.Checked:
                continue
            try:
                selected.append(UUID(str(item.data(Qt.ItemDataRole.UserRole))))
            except (TypeError, ValueError):
                continue
        return selected


def default_workspace_state(
    *,
    name: str,
    charge_state: str,
    host_structure_id: UUID,
    job_ids: Sequence[UUID],
) -> dict[str, object]:
    """Return a persisted workspace state dict."""

    return {
        "schema_version": _WORKSPACE_SCHEMA_VERSION,
        "id": str(uuid4()),
        "name": str(name).strip() or "Relaxation analysis",
        "charge_state": str(charge_state),
        "host_structure_id": str(host_structure_id),
        "job_ids": [str(job_id) for job_id in job_ids],
        "show_shifted_positions": False,
        "clustering": {**DEFAULT_GROUPING_SETTINGS, "tolerance_scan": [], "result": None},
        "viewer_state": {},
        "displacement_state": {},
    }


def _structure_geometry(structure: Structure | None) -> tuple[object, ...] | None:
    """A copy of ``structure``'s id, cell and atoms, to notice an in-place edit to it."""

    if structure is None:
        return None
    return (
        structure.id,
        [list(row) for row in structure.lattice_vectors or []],
        list(structure.species),
        [list(position) for position in structure.fractional_positions],
    )


def _release_page(page: QWidget) -> None:
    """Shut down a removed workspace page's viewers and delete the page.

    Removing a tab does not delete its page, so the page, and the render
    window of its viewer, are released explicitly.
    """

    for viewer in page.findChildren(AtomicStructureViewer):
        viewer.shutdown()
    page.deleteLater()


def _workspace_id(workspace: Mapping[str, object]) -> str:
    return str(workspace.get("id", "")).strip()


def _workspace_name(workspace: Mapping[str, object]) -> str:
    return str(workspace.get("name", "Relaxation analysis")).strip() or "Relaxation analysis"


def _workspace_charge_state(workspace: Mapping[str, object]) -> str:
    return str(workspace.get("charge_state", "positive_muon")).strip() or "positive_muon"


def _workspace_job_ids(workspace: Mapping[str, object]) -> list[UUID]:
    ids: list[UUID] = []
    raw = workspace.get("job_ids", [])
    if not isinstance(raw, list):
        return ids
    for value in raw:
        try:
            ids.append(UUID(str(value)))
        except (TypeError, ValueError):
            continue
    return ids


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

    path = TextPath((0.0, 0.0), text, size=1.0, prop=FontProperties(family="serif"))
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


def _viewer_species_color(species: str) -> str:
    key = str(species).strip()
    number = atomic_numbers.get(key)
    if number is None:
        number = atomic_numbers.get(key.capitalize())
    if number is None:
        return current_palette().accent
    return mcolors.to_hex(np.asarray(jmol_colors[int(number)], dtype=float))


def _charge_state_label(charge_state: str) -> str:
    return "Muonium" if charge_state == "muonium" else "Positive muon"


def _format_energy(value: float | None) -> str:
    return "" if value is None else f"{float(value):.5f}"


def _format_fractional(position: Sequence[float] | None, *, precision: int = 4) -> str:
    if position is None or len(position) != 3:
        return ""
    return f"({float(position[0]):.{precision}f}, {float(position[1]):.{precision}f}, {float(position[2]):.{precision}f})"


def _wyckoff_assignments_from_payload(payload: object) -> dict[int, Mapping[str, object]]:
    assignments: dict[int, Mapping[str, object]] = {}
    if not isinstance(payload, list):
        return assignments
    for entry in payload:
        if not isinstance(entry, Mapping):
            continue
        try:
            cluster_index = int(entry.get("cluster_index", 0))
        except (TypeError, ValueError):
            continue
        match = entry.get("match")
        if cluster_index > 0 and isinstance(match, Mapping):
            assignments[cluster_index] = match
    return assignments


def _wyckoff_assignment_text(match: Mapping[str, object] | None) -> str:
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


def _wyckoff_assignment_tooltip(match: Mapping[str, object] | None) -> str:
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
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Clustering - {_workspace_name(workspace)}")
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
        # Columns are sized to content (with the Wyckoff column stretched), so
        # this opts out of the shared stretch-to-fill default.
        self._summary_table = create_workflow_table(
            ("Cluster", "Wyckoff", "Size", "Representative", "Min dE (eV)", "Std. dev."),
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
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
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
        controls_layout.setContentsMargins(14, 12, 14, 12)
        controls_layout.setHorizontalSpacing(12)
        controls_layout.setVerticalSpacing(8)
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
        left_layout.setSpacing(8)
        self._connected_panel = QWidget(left)
        connected_layout = QVBoxLayout(self._connected_panel)
        connected_layout.setContentsMargins(0, 0, 0, 0)
        connected_layout.setSpacing(8)
        scan_panel = QFrame(self._connected_panel)
        scan_panel.setObjectName("connectedToleranceScanPanel")
        scan_layout = QGridLayout(scan_panel)
        scan_layout.setContentsMargins(12, 12, 12, 12)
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
        self._hier_toolbar.setObjectName("clusteringDendrogramToolbar")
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
        right_layout.setSpacing(8)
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

    @classmethod
    def _connected_graph_positions(
        cls,
        result: ConnectedComponentsResult,
        target_aspect: float = 1.6,
    ) -> dict[int, tuple[float, float]]:
        return pack_graph_components(cls._graph_component_layouts(result), target_aspect)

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
        positions = [site.cartesian_position_ang for site in normalize_site_energies(self._sites)]
        overlays = [
            {
                "positions": positions,
                "colors": [
                    colors.get(int(label), current_palette().accent)
                    for label in self._current_labels
                ],
                "radii": [MUON_VIEWER_RADIUS_ANG] * len(positions),
                "alpha": 0.96,
            }
        ]
        with self._viewer.batch_update():
            self._viewer.set_structure(self._host_structure)
            self._viewer.set_point_overlays(overlays)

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
                _wyckoff_assignment_text(wyckoff_match),
                str(cluster.size),
                str(cluster.representative_index + 1),
                _format_energy(cluster.minimum_relative_energy_ev),
                _format_energy(cluster.standard_deviation_ev),
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 1:
                    item.setToolTip(_wyckoff_assignment_tooltip(wyckoff_match))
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


class DisplacementAnalysisDialog(StructureViewerDialog):
    """Inspect host-ion displacements around a relaxed muon site."""

    def __init__(
        self,
        *,
        workspace_name: str,
        sites: Sequence[RelaxedMuonSite],
        structures_by_id: Mapping[UUID, Structure],
        comparison_options: Sequence[tuple[UUID, str, bool]],
        default_comparison_id: UUID | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Analyse displacements - {workspace_name}")
        self.resize(clamped_size(self, 1180, 780))
        self.setMinimumSize(920, 620)
        self._sites = normalize_site_energies(sites)
        self._structures = dict(structures_by_id)
        self._comparison_options = list(comparison_options)
        self._default_comparison_id = default_comparison_id
        self._result: DisplacementAnalysisResult | None = None
        self._site_combo = QComboBox(self)
        self._comparison_combo = QComboBox(self)
        self._message = QLabel("", self)
        self._message.setWordWrap(True)
        style_hint_text(self._message)
        # Parentless so the native VTK render windows realize at their final
        # laid-out position on first show, not under the dialog at the origin.
        # See RelaxationClusteringDialog for the Windows reparent-desync rationale.
        self._viewer = self.hold_viewer(AtomicStructureViewer())
        self._figure, self._canvas = create_plot_canvas(figsize=(5.6, 4.0), transparent=True)
        self._build_ui()
        self._populate()
        self._connect()
        self._refresh()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        title = QLabel("Displacements", self)
        style_section_title(title)
        layout.addWidget(title)
        controls = QFrame(self)
        controls.setObjectName("analysisSliderPanel")
        form = QGridLayout(controls)
        form.setContentsMargins(14, 12, 14, 12)
        form.setHorizontalSpacing(12)
        form.addWidget(QLabel("Muon site", controls), 0, 0)
        form.addWidget(self._site_combo, 0, 1)
        form.addWidget(QLabel("Comparison host", controls), 0, 2)
        form.addWidget(self._comparison_combo, 0, 3)
        form.setColumnStretch(1, 1)
        form.setColumnStretch(3, 1)
        layout.addWidget(controls)
        layout.addWidget(self._message)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setChildrenCollapsible(False)
        self._viewer.setMinimumHeight(320)
        splitter.addWidget(self._viewer)
        right = QWidget(splitter)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self._plot_frame = PlotFrame(self._canvas, title="Displacements", parent=right)
        right_layout.addWidget(self._plot_frame, 1)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _populate(self) -> None:
        self._site_combo.clear()
        for index, site in enumerate(self._sites, start=1):
            self._site_combo.addItem(f"Site {index} - {site.job_label}", index - 1)
        self._comparison_combo.clear()
        for structure_id, label, blocked in self._comparison_options:
            self._comparison_combo.addItem(label, str(structure_id))
            item_index = self._comparison_combo.count() - 1
            if blocked:
                model_item = self._comparison_combo.model().item(item_index)
                if model_item is not None:
                    model_item.setEnabled(False)
                    model_item.setToolTip(
                        "Free-cell pristine relaxations cannot be used for displacement analysis."
                    )
        if self._default_comparison_id is not None:
            index = self._comparison_combo.findData(str(self._default_comparison_id))
            if index >= 0:
                self._comparison_combo.setCurrentIndex(index)

    def _connect(self) -> None:
        self._site_combo.currentIndexChanged.connect(lambda *_: self._refresh())
        self._comparison_combo.currentIndexChanged.connect(lambda *_: self._refresh())

    def _selected_site(self) -> RelaxedMuonSite | None:
        index = self._site_combo.currentData()
        try:
            return self._sites[int(index)]
        except (TypeError, ValueError, IndexError):
            return None

    def _selected_comparison(self) -> Structure | None:
        raw = self._comparison_combo.currentData()
        try:
            return self._structures.get(UUID(str(raw)))
        except (TypeError, ValueError):
            return None

    def _refresh(self) -> None:
        site = self._selected_site()
        comparison = self._selected_comparison()
        if site is None or comparison is None:
            self._message.setText("Choose a muon site and a comparison structure.")
            return
        relaxed = self._structures.get(site.structure_id)
        if relaxed is None:
            self._message.setText("The relaxed structure for this site is no longer available.")
            return
        try:
            result = analyze_displacements(
                relaxed_structure=relaxed,
                comparison_structure=comparison,
                muon_fractional_position=site.folded_fractional_position,
            )
        except Exception as exc:  # noqa: BLE001
            self._message.setText(str(exc))
            return
        self._result = result
        self._message.setText(" ".join(result.warnings) if result.warnings else "")
        self._render_viewer(relaxed, result.comparison_structure, site)
        self._render_plot(result)

    @staticmethod
    def _structure_contains_muon(structure: Structure) -> bool:
        return any(str(species).strip().casefold().endswith(":mu") for species in structure.species)

    def _render_viewer(
        self, relaxed: Structure, comparison: Structure, site: RelaxedMuonSite
    ) -> None:
        with self._viewer.batch_update():
            self._show_relaxed_site(relaxed, comparison, site)

    def _show_relaxed_site(
        self, relaxed: Structure, comparison: Structure, site: RelaxedMuonSite
    ) -> None:
        self._viewer.set_structure(relaxed)
        comp_lattice = np.asarray(comparison.lattice_vectors, dtype=float)
        comparison_positions = (
            np.asarray(comparison.fractional_positions, dtype=float) @ comp_lattice
        ).tolist()
        comparison_colors, comparison_radii = viewer_atom_style_for_species(comparison.species)
        overlays = [
            {
                "positions": comparison_positions,
                "colors": comparison_colors.tolist(),
                "radii": comparison_radii.tolist(),
                "alpha": 0.26,
            }
        ]
        if not self._structure_contains_muon(relaxed):
            overlays.append(
                {
                    "positions": [site.cartesian_position_ang],
                    "colors": [current_palette().accent],
                    "radii": [MUON_VIEWER_RADIUS_ANG * 1.25],
                    "alpha": 0.98,
                }
            )
        self._viewer.set_point_overlays(overlays)

    def _render_plot(self, result: DisplacementAnalysisResult) -> None:
        self._figure.clear()
        self._figure.patch.set_alpha(0.0)
        axis = self._figure.add_subplot(111)
        axis.set_facecolor(current_palette().bg_surface)
        species = sorted(set(point.species for point in result.points))
        for symbol in species:
            points = [point for point in result.points if point.species == symbol]
            axis.scatter(
                [point.distance_from_muon_ang for point in points],
                [point.radial_displacement_ang for point in points],
                label=symbol,
                color=_viewer_species_color(symbol),
                s=42,
                alpha=0.9,
            )
        axis.axhline(0.0, color=plot_series_colours().reference, linewidth=1.0)
        axis.set_xlabel("Distance from muon (Å)")
        axis.set_ylabel("Radial displacement (Å)")
        if species:
            # Beside the axes at the bottom, clear of the frame's pop-out button
            # in the top-right corner.
            legend = axis.legend(
                loc="lower left",
                bbox_to_anchor=(1.02, 0.0),
                borderaxespad=0.0,
                frameon=True,
            )
            style_plot_legend(legend, frame_alpha=0.96)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        style_plot_axes(axis, facecolor=current_palette().bg_surface, grid=False)
        self._canvas.draw_idle()


class RelaxationAnalysisWidget(QWidget):
    """Container for persistent structural-relaxation analysis workspaces."""

    state_changed = Signal(list)
    #: A workspace's id, once a grouping (clustering) has been applied to it.
    grouping_applied = Signal(str)
    add_sites_requested = Signal(str)
    pin_summary_requested = Signal(str)
    delete_requested = Signal(str)
    current_workspace_changed = Signal(str)

    _SITE_COLUMN = 0
    _CLUSTER_COLUMN = 1
    _LABEL_COLUMN = 2
    _ENERGY_COLUMN = 3
    _FX_COLUMN = 4
    _FY_COLUMN = 5
    _FZ_COLUMN = 6

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._restoring = False
        self._rebuilding_tabs = False
        self._workspaces: list[dict[str, object]] = []
        self._sources_by_job_id: dict[UUID, CompletedRelaxationAnalysisSource] = {}
        self._structures_by_id: dict[UUID, Structure] = {}
        self._host_structure: Structure | None = None
        # A copy of the shown host's cell and atoms: an in-place edit to the
        # host object is a host change too.
        self._host_geometry: tuple[object, ...] | None = None
        self._comparison_options: list[tuple[UUID, str, bool]] = []
        self._default_comparison_id: UUID | None = None
        # Each tab's 3D viewer is built the first time the tab is current: a
        # viewer is costly to build, and a project can hold many workspaces.
        # Maps a workspace id to the empty viewer slot and its point overlays.
        self._pending_viewers: dict[str, tuple[QWidget, list[dict[str, object]]]] = {}
        # What each tab shows, keyed by workspace id: an unchanged context
        # leaves the tab alone, a changed one refills it in place.
        self._tab_fingerprints: dict[str, tuple[object, ...]] = {}
        # Injected by MainWindow: resolves a relaxation job to its relaxed
        # structure and export header. Unwired, nothing is exportable.
        self._relaxed_structure_export: Callable[[UUID], RelaxedStructureExport] = lambda _job_id: (
            RelaxedStructureExport(None, NO_STRUCTURE_REASON)
        )
        self._workspace_tabs = QTabWidget(self)
        self._workspace_tabs.setObjectName("analysisWorkspaceTabs")
        self._workspace_tabs.setTabsClosable(False)
        self._workspace_tabs.currentChanged.connect(self._on_current_tab_changed)
        self._empty_label = QLabel(
            "Create an analysis workspace from selected completed structural relaxations.", self
        )
        self._empty_label.setWordWrap(True)
        style_hint_text(self._empty_label)
        self._build_layout()

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        """Re-apply palette-derived tree foreground brushes across all workspace tabs."""

        super().changeEvent(event)
        if is_theme_change_event(event):
            self._reapply_analysis_tree_colors()

    def _reapply_analysis_tree_colors(self) -> None:
        """Refresh explicit status-brush foregrounds in every workspace tree without rebuilding."""

        tabs = getattr(self, "_workspace_tabs", None)
        if tabs is None:
            return
        for index in range(tabs.count()):
            page = tabs.widget(index)
            if page is None:
                continue
            tree = page.findChild(QTreeWidget)
            if tree is None:
                continue
            with QSignalBlocker(tree):
                stack = [tree.topLevelItem(i) for i in range(tree.topLevelItemCount())]
                while stack:
                    item = stack.pop()
                    if item is None:
                        continue
                    for column in range(item.columnCount()):
                        status_key = item.data(column, _STATUS_COLOR_ROLE)
                        if isinstance(status_key, str) and status_key:
                            item.setForeground(column, status_brush(status_key))
                    for child_index in range(item.childCount()):
                        stack.append(item.child(child_index))

    def _build_layout(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)
        title = QLabel("Structural Relaxation Analysis", self)
        style_section_title(title)
        subtitle = QLabel(
            "Cluster completed relaxation endpoints and inspect muon-induced distortions.", self
        )
        subtitle.setWordWrap(True)
        style_section_subtitle(subtitle)
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addWidget(self._empty_label)
        layout.addWidget(self._workspace_tabs, 1)

    def set_context(
        self,
        *,
        workspaces: Sequence[Mapping[str, object]],
        sources: Sequence[CompletedRelaxationAnalysisSource],
        structures: Mapping[UUID, Structure],
        host_structure: Structure | None,
        comparison_options: Sequence[tuple[UUID, str, bool]],
        current_workspace_id: str | None = None,
        default_comparison_id: UUID | None = None,
    ) -> None:
        """Bring the tabs up to date with ``workspaces``.

        A tab whose workspace and completed relaxations are unchanged is left
        alone, so an unchanged context costs no rebuild and no render. A
        changed workspace refills its tab in place, keeping its 3D viewer and
        camera; a new workspace gets a new tab and a deleted one loses its
        tab. A different host structure, or a change to the host's cell or
        atoms, rebuilds every tab. The current tab
        stays current unless ``current_workspace_id`` names another workspace
        to open; only the opened tab builds its 3D viewer.
        """

        self._restoring = True
        try:
            host_geometry = _structure_geometry(host_structure)
            host_changed = (
                host_structure is not self._host_structure or host_geometry != self._host_geometry
            )
            self._host_geometry = host_geometry
            self._workspaces = [dict(workspace) for workspace in workspaces]
            self._sources_by_job_id = {source.job_id: source for source in sources}
            self._structures_by_id = dict(structures)
            self._host_structure = host_structure
            self._comparison_options = list(comparison_options)
            self._default_comparison_id = default_comparison_id
            if host_changed:
                self._rebuild_tabs(current_workspace_id)
            else:
                self._sync_tabs(current_workspace_id)
        finally:
            self._restoring = False

    def set_relaxed_structure_export_provider(
        self, provider: Callable[[UUID], RelaxedStructureExport]
    ) -> None:
        """Set how a site's relaxation job resolves to its exportable relaxed structure."""

        self._relaxed_structure_export = provider

    def focus_workspace(self, workspace_id: str, *, cluster_index: int | None = None) -> bool:
        """Switch to ``workspace_id``'s tab, optionally revealing one cluster.

        Returns ``True`` when the workspace (and, when requested, the cluster)
        was found. A ``False`` result lets callers surface a "the pinned
        analysis has changed" hint when a decoupled snapshot points at a
        workspace or cluster that no longer exists.
        """

        page = self._workspace_page(workspace_id)
        if page is None:
            return False
        self._workspace_tabs.setCurrentWidget(page)
        # cluster_index <= 0 means "no specific cluster" (unclustered sites carry
        # label 0 and get no header); treat it as a plain workspace focus rather
        # than a failed reveal, so callers don't report a false "analysis changed".
        if cluster_index is None or int(cluster_index) <= 0:
            return True
        return self._reveal_cluster(page, int(cluster_index))

    @staticmethod
    def _reveal_cluster(page: QWidget, cluster_index: int) -> bool:
        table = page.findChild(QTreeWidget)
        if table is None:
            return False
        for row in range(table.topLevelItemCount()):
            item = table.topLevelItem(row)
            if item is None:
                continue
            if item.data(0, Qt.ItemDataRole.UserRole) != cluster_index:
                continue
            item.setExpanded(True)
            # Cluster headers are non-selectable; select the first member site
            # so the reveal has a visible highlight, falling back to the header.
            target = item.child(0) if item.childCount() else item
            table.setCurrentItem(target)
            table.scrollToItem(target, QAbstractItemView.ScrollHint.PositionAtCenter)
            return True
        return False

    def _rebuild_tabs(self, current_workspace_id: str | None = None) -> None:
        current_id = current_workspace_id or self.current_workspace_id()
        # Clearing and re-adding tabs fires currentChanged for tabs that are
        # only transiently current; silence it so listeners see real switches.
        self._rebuilding_tabs = True
        # Paint the rebuilt tabs once, not every intermediate state.
        self.setUpdatesEnabled(False)
        try:
            # QTabWidget.clear() only removes the pages, so the old pages, and
            # the render windows of their viewers, are released explicitly.
            old_pages = [
                self._workspace_tabs.widget(index) for index in range(self._workspace_tabs.count())
            ]
            self._workspace_tabs.clear()
            self._pending_viewers.clear()
            self._tab_fingerprints.clear()
            for page in old_pages:
                _release_page(page)
            for workspace in self._workspaces:
                self._workspace_tabs.addTab(
                    self._build_workspace_tab(workspace), _workspace_name(workspace)
                )
            self._empty_label.setVisible(not self._workspaces)
            self._workspace_tabs.setVisible(bool(self._workspaces))
            if current_id:
                self.focus_workspace(str(current_id))
        finally:
            self._rebuilding_tabs = False
            self.setUpdatesEnabled(True)
        self._build_current_viewer()

    def _sync_tabs(self, current_workspace_id: str | None = None) -> None:
        """Add, remove, reorder and refill tabs so they match ``self._workspaces``.

        Only what changed is touched: an unchanged tab keeps its table, its
        viewer and its camera, and an unchanged context returns at once.
        """

        current_id = current_workspace_id or self.current_workspace_id()
        wanted_ids = [_workspace_id(workspace) for workspace in self._workspaces]
        shown_ids = [
            str(self._workspace_tabs.widget(index).property("workspace_id"))
            for index in range(self._workspace_tabs.count())
        ]
        changed_ids = {
            _workspace_id(workspace)
            for workspace in self._workspaces
            if self._tab_fingerprints.get(_workspace_id(workspace))
            != self._tab_fingerprint(workspace)
        }
        if wanted_ids == shown_ids and not changed_ids:
            if current_workspace_id and current_workspace_id != self.current_workspace_id():
                self.focus_workspace(current_workspace_id)
            return
        # As in _rebuild_tabs: listeners see only real tab switches, and the
        # tabs paint once.
        self._rebuilding_tabs = True
        self.setUpdatesEnabled(False)
        try:
            wanted = set(wanted_ids)
            for index in reversed(range(self._workspace_tabs.count())):
                page = self._workspace_tabs.widget(index)
                workspace_id = str(page.property("workspace_id"))
                if workspace_id in wanted:
                    continue
                self._workspace_tabs.removeTab(index)
                self._pending_viewers.pop(workspace_id, None)
                self._tab_fingerprints.pop(workspace_id, None)
                _release_page(page)
            for index, workspace in enumerate(self._workspaces):
                workspace_id = _workspace_id(workspace)
                page = self._workspace_page(workspace_id)
                if page is None:
                    self._workspace_tabs.insertTab(
                        index, self._build_workspace_tab(workspace), _workspace_name(workspace)
                    )
                    continue
                position = self._workspace_tabs.indexOf(page)
                if position != index:
                    self._workspace_tabs.tabBar().moveTab(position, index)
                if workspace_id in changed_ids:
                    self._update_workspace_tab(page, workspace)
            self._empty_label.setVisible(not self._workspaces)
            self._workspace_tabs.setVisible(bool(self._workspaces))
            if current_id:
                self.focus_workspace(str(current_id))
        finally:
            self._rebuilding_tabs = False
            self.setUpdatesEnabled(True)
        self._build_current_viewer()

    def _tab_fingerprint(
        self, workspace: Mapping[str, object], *, snapshot: bool = False
    ) -> tuple[object, ...]:
        """What a workspace's tab shows: its stored state and its relaxations' results.

        ``snapshot`` copies the state, for a fingerprint kept while the widget
        edits the workspace in place; a fingerprint built only to compare is
        not copied.
        """

        return (
            copy.deepcopy(dict(workspace)) if snapshot else dict(workspace),
            tuple(self._sources_by_job_id.get(job_id) for job_id in _workspace_job_ids(workspace)),
        )

    def _update_workspace_tab(self, page: QWidget, workspace: Mapping[str, object]) -> None:
        """Refill an existing tab from a changed ``workspace``, keeping its viewer."""

        name = _workspace_name(workspace)
        self._workspace_tabs.setTabText(self._workspace_tabs.indexOf(page), name)
        name_edit = page.findChild(QLineEdit)
        if name_edit is not None:
            refresh_line_edit(name_edit, name)
        show_shifted = page.findChild(QCheckBox, "analysisShowShiftedCheckBox")
        if show_shifted is not None:
            with QSignalBlocker(show_shifted):
                show_shifted.setChecked(bool(workspace.get("show_shifted_positions", False)))
        self._refresh_workspace_tab(_workspace_id(workspace))

    def _workspace_page(self, workspace_id: str) -> QWidget | None:
        for index in range(self._workspace_tabs.count()):
            page = self._workspace_tabs.widget(index)
            if page.property("workspace_id") == workspace_id:
                return page
        return None

    def _refresh_workspace_tab(self, workspace_id: str) -> None:
        """Refill one workspace's table and viewer markers in place after an edit to it.

        Rebuilding every tab would recreate each viewer's render window and
        make the tabs flicker; the edited tab keeps its viewer and camera.
        """

        page = self._workspace_page(workspace_id)
        workspace = self._workspace_by_id(workspace_id)
        if page is None or workspace is None:
            return
        table = page.findChild(QTreeWidget)
        if table is None:
            return
        overlays = self._populate_workspace_table(table, workspace)
        viewer = page.findChild(AtomicStructureViewer)
        if viewer is not None:
            viewer.set_point_overlays(overlays)
            return
        pending = self._pending_viewers.get(workspace_id)
        if pending is not None:
            self._pending_viewers[workspace_id] = (pending[0], overlays)

    def _build_current_viewer(self) -> None:
        workspace_id = self.current_workspace_id()
        pending = self._pending_viewers.pop(workspace_id, None) if workspace_id else None
        if pending is None:
            return
        slot, overlays = pending
        viewer = AtomicStructureViewer(slot)
        viewer.setMinimumWidth(0)
        viewer.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        slot.layout().addWidget(viewer)
        if self._host_structure is not None:
            with viewer.batch_update():
                viewer.set_structure(self._host_structure)
                viewer.set_point_overlays(overlays)

    def _workspace_sites(self, workspace: Mapping[str, object]) -> tuple[RelaxedMuonSite, ...]:
        host = self._host_structure
        if host is None:
            return ()
        sites: list[RelaxedMuonSite] = []
        for job_id in _workspace_job_ids(workspace):
            source = self._sources_by_job_id.get(job_id)
            if source is not None:
                sites.append(source.to_relaxed_site(host))
        return normalize_site_energies(sites)

    def _export_workspace_cif(self, workspace_id: str) -> None:
        workspace = self._workspace_by_id(workspace_id)
        host = self._host_structure
        if workspace is None or host is None:
            return
        sites = self._workspace_sites(workspace)
        if not sites:
            QMessageBox.information(
                self,
                "Nothing to export",
                "Add completed relaxations to this workspace before exporting.",
            )
            return

        muon_sites = [
            CifMuonSite(
                label=f"Mu{index + 1}",
                fractional_position=tuple(
                    float(value) for value in site.folded_fractional_position
                ),
                relative_energy_ev=site.relative_energy_ev,
            )
            for index, site in enumerate(sites)
        ]

        default_stem = _workspace_name(workspace).strip().lower().replace(" ", "_") or "analysis"
        export_muon_sites_cif(
            self, "Export muon sites CIF", f"{default_stem}_muon_sites.cif", host, muon_sites
        )

    def _export_relaxed_structures(self, workspace_id: str, fmt: ExportFormat) -> None:
        """Export the selected site's relaxed structure in ``fmt``, or several sites to a folder.

        One selected site is saved to a file; several selected sites, or every
        site in the workspace when none is selected, go to a chosen folder.
        """

        workspace = self._workspace_by_id(workspace_id)
        if workspace is None:
            return
        selected = self._selected_site_job_ids(workspace_id)
        if len(selected) == 1:
            export_relaxed_structure(self, self._relaxed_structure_export(selected[0]), fmt)
            return
        job_ids = selected or [site.job_id for site in self._workspace_sites(workspace)]
        if not job_ids:
            QMessageBox.information(
                self,
                "Nothing to export",
                "Add completed relaxations to this workspace before exporting.",
            )
            return
        export_relaxed_structures_to_folder(
            self, [self._relaxed_structure_export(job_id) for job_id in job_ids], fmt
        )

    def _selected_site_job_ids(self, workspace_id: str) -> list[UUID]:
        page = next(
            (
                self._workspace_tabs.widget(index)
                for index in range(self._workspace_tabs.count())
                if self._workspace_tabs.widget(index).property("workspace_id") == workspace_id
            ),
            None,
        )
        table = page.findChild(QTreeWidget) if page is not None else None
        if table is None:
            return []
        job_ids: list[UUID] = []
        for item in table.selectedItems():
            raw = item.data(0, _JOB_ID_ROLE)
            if raw:
                job_ids.append(UUID(str(raw)))
        return job_ids

    def _build_workspace_tab(self, workspace: Mapping[str, object]) -> QWidget:
        page = QWidget(self._workspace_tabs)
        page.setProperty("workspace_id", _workspace_id(workspace))
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        header = QFrame(page)
        header.setObjectName("analysisSliderPanel")
        header_layout = QGridLayout(header)
        header_layout.setContentsMargins(14, 12, 14, 12)
        header_layout.setHorizontalSpacing(10)
        name_edit = QLineEdit(_workspace_name(workspace), header)
        refresh_line_edit(name_edit, _workspace_name(workspace), force=True)
        name_edit.setAccessibleName("Workspace Name")
        name_edit.editingFinished.connect(
            lambda wid=_workspace_id(workspace), edit=name_edit: self._rename_workspace(
                wid, edit.text()
            )
        )
        charge = QLabel(_charge_state_label(_workspace_charge_state(workspace)), header)
        add_button = QPushButton("Add structure to analysis", header)
        add_button.clicked.connect(
            lambda _checked=False, wid=_workspace_id(workspace): self.add_sites_requested.emit(wid)
        )
        cluster_button = QPushButton("Clustering…", header)
        cluster_button.setToolTip(
            "Group the relaxed sites into distinct sites: compare the methods and apply "
            "one to this workspace."
        )
        cluster_button.clicked.connect(
            lambda _checked=False, wid=_workspace_id(workspace): self._open_clustering(wid)
        )
        displacement_button = QPushButton("Analyse displacements", header)
        displacement_button.clicked.connect(
            lambda _checked=False, wid=_workspace_id(workspace): self._open_displacements(wid)
        )
        pin_button = QPushButton("Pin to summary", header)
        pin_button.setToolTip(
            "Pin this workspace's distinct muon sites to the Muon Sites summary page."
        )
        pin_button.clicked.connect(
            lambda _checked=False, wid=_workspace_id(workspace): self.pin_summary_requested.emit(
                wid
            )
        )
        export_cif_button = QPushButton("Export CIF…", header)
        export_cif_button.setToolTip(
            "Export the host structure and every relaxed muon position in this "
            "workspace (not just cluster representatives) as a CIF file."
        )
        export_cif_button.clicked.connect(
            lambda _checked=False, wid=_workspace_id(workspace): self._export_workspace_cif(wid)
        )
        export_relaxed_button = QPushButton("Export relaxed structures", header)
        export_relaxed_button.setObjectName("analysisExportRelaxedButton")
        export_relaxed_button.setToolTip(
            "Export relaxed supercells (host and muon) as CIF or CASTEP .cell: the "
            "selected site to a file, or several selected sites (all sites when none "
            "is selected) to a folder, one file per site."
        )
        export_relaxed_menu = QMenu(export_relaxed_button)
        add_format_actions(
            export_relaxed_menu,
            lambda fmt, wid=_workspace_id(workspace): self._export_relaxed_structures(wid, fmt),
        )
        export_relaxed_button.setMenu(export_relaxed_menu)
        delete_button = QPushButton("Delete analysis…", header)
        delete_button.setObjectName("analysisWorkspaceDeleteButton")
        delete_button.setToolTip(
            "Delete this analysis workspace and its clustering. The structural "
            "relaxations it uses are kept."
        )
        delete_button.clicked.connect(
            lambda _checked=False, wid=_workspace_id(workspace): self.delete_requested.emit(wid)
        )
        show_shifted = QCheckBox("Show shifted positions", header)
        show_shifted.setObjectName("analysisShowShiftedCheckBox")
        show_shifted.setChecked(bool(workspace.get("show_shifted_positions", False)))
        show_shifted.toggled.connect(
            lambda checked, wid=_workspace_id(workspace): self._set_show_shifted(wid, checked)
        )
        header_layout.addWidget(QLabel("Workspace", header), 0, 0)
        header_layout.addWidget(name_edit, 0, 1)
        header_layout.addWidget(QLabel("Charge state", header), 0, 2)
        header_layout.addWidget(charge, 0, 3)
        header_layout.addWidget(show_shifted, 0, 4)
        header_layout.addWidget(delete_button, 0, 5)
        header_layout.addWidget(add_button, 1, 1)
        header_layout.addWidget(cluster_button, 1, 2)
        header_layout.addWidget(displacement_button, 1, 3)
        header_layout.addWidget(pin_button, 1, 4)
        header_layout.addWidget(export_cif_button, 1, 5)
        header_layout.addWidget(export_relaxed_button, 2, 5)
        header_layout.setColumnStretch(1, 1)
        layout.addWidget(header)
        out_of_date = QLabel("", page)
        out_of_date.setWordWrap(True)
        # The warning style names the label, so the note is found by a property.
        style_warning_text(out_of_date)
        out_of_date.setProperty(_OUT_OF_DATE_NOTE_PROPERTY, True)
        out_of_date.hide()
        layout.addWidget(out_of_date)

        splitter = _EqualInitialHorizontalSplitter(page)
        splitter.setObjectName("analysisWorkspaceContentSplitter")
        splitter.setChildrenCollapsible(False)
        table = QTreeWidget(splitter)
        table.setAccessibleName("Workspace Structures")
        table.setHeaderLabels(["Site", "Cluster", "Relaxation", "dE (eV)", "fX", "fY", "fZ"])
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        table.header().setSectionResizeMode(self._LABEL_COLUMN, QHeaderView.ResizeMode.Stretch)
        use_tabbed_table_corners(table)
        viewer_slot = QWidget(splitter)
        viewer_slot.setObjectName("analysisWorkspaceViewerSlot")
        viewer_slot.setMinimumWidth(0)
        viewer_slot.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        slot_layout = QVBoxLayout(viewer_slot)
        slot_layout.setContentsMargins(0, 0, 0, 0)
        splitter.addWidget(table)
        splitter.addWidget(viewer_slot)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([600, 600])
        layout.addWidget(splitter, 1)
        overlays = self._populate_workspace_table(table, workspace)
        self._pending_viewers[_workspace_id(workspace)] = (viewer_slot, overlays)
        return page

    def _workspace_by_id(self, workspace_id: str) -> dict[str, object] | None:
        for workspace in self._workspaces:
            if _workspace_id(workspace) == workspace_id:
                return workspace
        return None

    def _clustering_result_state(self, workspace: Mapping[str, object]) -> Mapping[str, object]:
        raw = workspace.get("clustering", {})
        if not isinstance(raw, Mapping):
            return {}
        result = raw.get("result")
        return result if isinstance(result, Mapping) else {}

    def _cluster_labels(
        self, workspace: Mapping[str, object], sites: Sequence[RelaxedMuonSite]
    ) -> tuple[int, ...]:
        result = self._clustering_result_state(workspace)
        raw = result.get("cluster_labels")
        if isinstance(raw, list) and len(raw) == len(sites):
            try:
                return tuple(int(value) for value in raw)
            except (TypeError, ValueError):
                pass
        return tuple(0 for _ in sites)

    def _anchored(
        self, workspace: Mapping[str, object], sites: Sequence[RelaxedMuonSite]
    ) -> tuple[AnchoredRelaxedSite, ...]:
        host = self._host_structure
        labels = self._cluster_labels(workspace, sites)
        if host is None or not sites or not any(labels):
            return tuple(
                AnchoredRelaxedSite(
                    site_index=index,
                    cluster_index=int(labels[index]) if index < len(labels) else 0,
                    original_fractional_position=site.folded_fractional_position,
                    shifted_fractional_position=site.folded_fractional_position,
                    shifted=False,
                )
                for index, site in enumerate(sites)
            )
        try:
            return anchored_sites(sites, host, labels)
        except RelaxationAnalysisError:
            return ()

    def _populate_workspace_table(
        self, table: QTreeWidget, workspace: Mapping[str, object]
    ) -> list[dict[str, object]]:
        """Fill ``table`` with the workspace's sites; return the viewer's point overlays."""

        self._tab_fingerprints[_workspace_id(workspace)] = self._tab_fingerprint(
            workspace, snapshot=True
        )
        sites = self._workspace_sites(workspace)
        anchored = self._anchored(workspace, sites)
        labels = self._cluster_labels(workspace, sites)
        self._show_grouping_out_of_date(table, workspace, labels)
        show_shifted = bool(workspace.get("show_shifted_positions", False))
        colors = cluster_color_map(labels)
        table.clear()
        lattice = (
            np.asarray(self._host_structure.lattice_vectors, dtype=float)
            if self._host_structure is not None
            else np.eye(3)
        )
        viewer_positions: list[list[float]] = []
        viewer_colors: list[str] = []
        result = self._clustering_result_state(workspace)
        assignments = _wyckoff_assignments_from_payload(result.get("wyckoff_assignments"))
        cluster_items: dict[int, QTreeWidgetItem] = {}

        def cluster_item_for(label: int) -> QTreeWidgetItem | None:
            if not label:
                return None
            existing = cluster_items.get(int(label))
            if existing is not None:
                return existing
            match = assignments.get(int(label))
            title = f"Cluster {int(label)}: {_wyckoff_assignment_text(match)}"
            item = QTreeWidgetItem([title, "", "", "", "", "", ""])
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            item.setData(0, Qt.ItemDataRole.UserRole, int(label))
            item.setToolTip(0, _wyckoff_assignment_tooltip(match))
            table.addTopLevelItem(item)
            item.setFirstColumnSpanned(True)
            item.setExpanded(True)
            cluster_items[int(label)] = item
            return item

        for index, site in enumerate(sites):
            shifted = anchored[index] if index < len(anchored) else None
            fractional = (
                shifted.shifted_fractional_position
                if show_shifted and shifted is not None
                else site.folded_fractional_position
            )
            if shifted is not None and show_shifted:
                viewer_positions.append((np.asarray(fractional, dtype=float) @ lattice).tolist())
            else:
                viewer_positions.append(list(site.cartesian_position_ang))
            label = labels[index] if index < len(labels) else 0
            viewer_colors.append(colors.get(int(label), current_palette().accent))
            values = [
                str(index + 1),
                "" if not label else str(label),
                site.job_label,
                _format_energy(site.relative_energy_ev),
                f"{fractional[0]:.4f}",
                f"{fractional[1]:.4f}",
                f"{fractional[2]:.4f}",
            ]
            row_item = QTreeWidgetItem(values)
            row_item.setData(0, _JOB_ID_ROLE, str(site.job_id))
            for column, value in enumerate(values):
                if (
                    shifted is not None
                    and shifted.shifted
                    and show_shifted
                    and column in (self._FX_COLUMN, self._FY_COLUMN, self._FZ_COLUMN)
                ):
                    row_item.setData(column, _STATUS_COLOR_ROLE, "submitting")
                    row_item.setForeground(column, status_brush("submitting"))
                if column == self._CLUSTER_COLUMN and label:
                    row_item.setData(column, _STATUS_COLOR_ROLE, "running")
                    row_item.setForeground(column, status_brush("running"))
            parent_item = cluster_item_for(int(label))
            if parent_item is None:
                table.addTopLevelItem(row_item)
            else:
                parent_item.addChild(row_item)
        for column in range(table.columnCount()):
            if column != self._LABEL_COLUMN:
                table.resizeColumnToContents(column)
        table.header().setSectionResizeMode(self._LABEL_COLUMN, QHeaderView.ResizeMode.Stretch)
        if not viewer_positions:
            return []
        return [
            {
                "positions": viewer_positions,
                "colors": viewer_colors,
                "radii": [MUON_VIEWER_RADIUS_ANG] * len(viewer_positions),
                "alpha": 0.96,
            }
        ]

    @staticmethod
    def _show_grouping_out_of_date(
        table: QTreeWidget, workspace: Mapping[str, object], labels: Sequence[int]
    ) -> None:
        """Say, above ``table``, when relaxations joined after the grouping was applied."""

        page = table.parentWidget()
        while page is not None and page.property("workspace_id") is None:
            page = page.parentWidget()
        note = grouping_out_of_date_note(page) if page is not None else None
        if note is None:
            return
        count = ungrouped_site_count(workspace.get("clustering"), labels)
        note.setText(
            f"The grouping is out of date: it leaves out {plural(count, 'relaxation')} added "
            "after it was applied. Choose 'Clustering…' and 'Apply clustering' to group "
            "every relaxation."
            if count
            else ""
        )
        note.setVisible(bool(count))

    def _rename_workspace(self, workspace_id: str, name: str) -> None:
        workspace = self._workspace_by_id(workspace_id)
        if workspace is None:
            return
        cleaned = str(name).strip() or "Relaxation analysis"
        if workspace.get("name") == cleaned:
            return
        workspace["name"] = cleaned
        self._tab_fingerprints[workspace_id] = self._tab_fingerprint(workspace, snapshot=True)
        self._emit_state()
        page = self._workspace_page(workspace_id)
        if page is None:
            return
        self._workspace_tabs.setTabText(self._workspace_tabs.indexOf(page), cleaned)
        name_edit = page.findChild(QLineEdit)
        if name_edit is not None and name_edit.text() != cleaned:
            name_edit.setText(cleaned)

    def _set_show_shifted(self, workspace_id: str, checked: bool) -> None:
        workspace = self._workspace_by_id(workspace_id)
        if workspace is None:
            return
        workspace["show_shifted_positions"] = bool(checked)
        self._emit_state()
        self._refresh_workspace_tab(workspace_id)

    def add_job_ids_to_workspace(self, workspace_id: str, job_ids: Sequence[UUID]) -> None:
        workspace = self._workspace_by_id(workspace_id)
        if workspace is None:
            return
        current = _workspace_job_ids(workspace)
        seen = set(current)
        for job_id in job_ids:
            if job_id not in seen:
                current.append(job_id)
                seen.add(job_id)
        previous_sites = self._workspace_sites(workspace)
        workspace["job_ids"] = [str(job_id) for job_id in current]
        # Nothing regroups: earlier sites keep their groups, the new ones stay
        # ungrouped until a grouping is applied again.
        workspace["clustering"] = extend_grouping_with_new_sites(
            workspace.get("clustering"), previous_sites, self._workspace_sites(workspace)
        )
        self._emit_state()
        self._refresh_workspace_tab(workspace_id)

    def _open_clustering(self, workspace_id: str) -> None:
        workspace = self._workspace_by_id(workspace_id)
        if workspace is None or self._host_structure is None:
            return
        sites = self._workspace_sites(workspace)
        if not sites:
            QMessageBox.warning(
                self, "No sites", "This workspace does not contain any completed relaxations."
            )
            return
        dialog = RelaxationClusteringDialog(
            workspace=workspace,
            host_structure=self._host_structure,
            sites=sites,
            parent=self,
        )
        dialog.clustering_applied.connect(
            lambda clustering, wid=workspace_id: self._apply_clustering(wid, clustering)
        )
        dialog.exec()

    def _apply_clustering(self, workspace_id: str, clustering: dict) -> None:
        workspace = self._workspace_by_id(workspace_id)
        if workspace is None:
            return
        workspace["clustering"] = dict(clustering)
        self._emit_state()
        self._refresh_workspace_tab(workspace_id)
        self.grouping_applied.emit(str(workspace_id))

    def _open_displacements(self, workspace_id: str) -> None:
        workspace = self._workspace_by_id(workspace_id)
        if workspace is None:
            return
        sites = self._workspace_sites(workspace)
        if not sites:
            QMessageBox.information(
                self,
                "No sites",
                "This workspace does not contain any completed relaxations.",
            )
            return
        dialog = DisplacementAnalysisDialog(
            workspace_name=_workspace_name(workspace),
            sites=sites,
            structures_by_id=self._structures_by_id,
            comparison_options=self._comparison_options,
            default_comparison_id=self._default_comparison_id,
            parent=self,
        )
        dialog.exec()

    def current_workspace_id(self) -> str | None:
        current = self._workspace_tabs.currentWidget()
        if current is None:
            return None
        workspace_id = current.property("workspace_id")
        return str(workspace_id) if workspace_id else None

    def _on_current_tab_changed(self, _index: int) -> None:
        if self._rebuilding_tabs:
            return
        self._build_current_viewer()
        workspace_id = self.current_workspace_id()
        if workspace_id is not None:
            self.current_workspace_changed.emit(workspace_id)

    def _emit_state(self) -> None:
        if self._restoring:
            return
        self.state_changed.emit([dict(workspace) for workspace in self._workspaces])

    def shutdown(self) -> None:
        for index in range(self._workspace_tabs.count()):
            tab = self._workspace_tabs.widget(index)
            if tab is None:
                continue
            for viewer in tab.findChildren(AtomicStructureViewer):
                viewer.shutdown()
