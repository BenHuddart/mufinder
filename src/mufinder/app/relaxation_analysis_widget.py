"""Workspace UI for analysing completed structural relaxations."""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from uuid import UUID

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QRectF, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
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
    QSplitter,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.atomic_structure_viewer import (
    MUON_VIEWER_RADIUS_ANG,
    AtomicStructureViewer,
)
from mufinder.app.displacement_analysis_dialog import DisplacementAnalysisDialog
from mufinder.app.export_dialogs import (
    ExportFormat,
    add_format_actions,
    export_muon_sites_cif,
    export_relaxed_structure,
    export_relaxed_structures_to_folder,
)
from mufinder.app.page_layout import PageHeader
from mufinder.app.relaxation_clustering_dialog import (
    RelaxationClusteringDialog,
    format_energy,
    wyckoff_assignment_text,
    wyckoff_assignment_tooltip,
)
from mufinder.app.text_editing import refresh_line_edit
from mufinder.app.theme import (
    RADIUS,
    cluster_color_map,
    current_palette,
    form_spacing,
    is_theme_change_event,
    page_margins,
    status_brush,
    style_hint_text,
    style_warning_text,
    text_on_accent,
    use_tabbed_table_corners,
)
from mufinder.app.workflow_table_utils import bind_delete_shortcuts, create_workflow_table
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import Structure
from mufinder.domain.text import plural
from mufinder.domain.workflows import stage_spec
from mufinder.science.relaxation_analysis import (
    AnchoredRelaxedSite,
    RelaxationAnalysisError,
    RelaxedMuonSite,
    anchored_sites,
    normalize_site_energies,
)
from mufinder.science.structure_io import CifMuonSite
from mufinder.services.analysis_grouping import (
    extend_grouping_with_new_sites,
    ungrouped_site_count,
)
from mufinder.services.analysis_workspaces import GroupingConfirmation, workspace_name
from mufinder.services.source_candidates import CompletedRelaxationAnalysisSource
from mufinder.services.structure_export import NO_STRUCTURE_REASON, RelaxedStructureExport

#: Item data role holding a site row's relaxation job id (as a string).
_JOB_ID_ROLE = Qt.ItemDataRole.UserRole + 1
#: Item data role holding the status-brush key applied to a tree cell's foreground.
_STATUS_COLOR_ROLE = Qt.ItemDataRole.UserRole + 2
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


class _CheckboxColumnDelegate(QStyledItemDelegate):
    """Draw the focus cue around the checkbox indicator instead of Fusion's empty-text sliver."""

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        had_focus = bool(opt.state & QStyle.StateFlag.State_HasFocus)
        opt.state &= ~QStyle.StateFlag.State_HasFocus
        widget = opt.widget
        style = widget.style() if widget is not None else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, widget)
        if not had_focus:
            return
        indicator = style.subElementRect(
            QStyle.SubElement.SE_ItemViewItemCheckIndicator, opt, widget
        )
        if not indicator.isValid() or indicator.isEmpty():
            return
        palette = current_palette()
        selected = bool(opt.state & QStyle.StateFlag.State_Selected)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if selected:
            ring = QRectF(indicator).adjusted(-1.5, -1.5, 1.5, 1.5)
            painter.setPen(QPen(QColor(text_on_accent(palette)), 1.5))
            painter.drawRoundedRect(ring, RADIUS.control + 1.5, RADIUS.control + 1.5)
        else:
            if opt.checkState != Qt.CheckState.Unchecked:
                keyline = QRectF(indicator).adjusted(0.5, 0.5, -0.5, -0.5)
                painter.setPen(QPen(QColor(palette.bg_surface), 1.0))
                inner_radius = max(0.0, RADIUS.control - 0.5)
                painter.drawRoundedRect(keyline, inner_radius, inner_radius)
            ring = QRectF(indicator).adjusted(-1.0, -1.0, 1.0, 1.0)
            painter.setPen(QPen(QColor(palette.accent), 2.0))
            painter.drawRoundedRect(ring, RADIUS.control + 1.0, RADIUS.control + 1.0)
        painter.restore()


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
            ("Add", "Relaxation", "ΔE vs workspace min (eV)", "fX", "fY", "fZ"),
            default_resize_mode=QHeaderView.ResizeMode.Interactive,
            stretch_last_section=False,
            accessible_name=title,
        )
        self._table.setItemDelegateForColumn(
            self._CHECK_COLUMN, _CheckboxColumnDelegate(self._table)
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
        ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_button is not None:
            ok_button.setText("Add structure")
            ok_button.setDefault(True)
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


def _charge_state_label(charge_state: str) -> str:
    return "Muonium" if charge_state == "muonium" else "Positive muon"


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


class RelaxationAnalysisWidget(QWidget):
    """Container for persistent structural-relaxation analysis workspaces."""

    state_changed = Signal(list)
    #: A workspace's id, once a grouping (clustering) has been applied to it.
    grouping_applied = Signal(str)
    add_sites_requested = Signal(str)
    remove_sites_requested = Signal(str, list)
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
        # What to ask before a grouping is applied to a workspace; unwired, nothing.
        self._apply_grouping_confirmation: Callable[[str], GroupingConfirmation | None] = (
            lambda _workspace_id: None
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
        layout.setContentsMargins(page_margins())
        layout.setSpacing(form_spacing())
        layout.addWidget(
            PageHeader(
                stage_spec(WorkflowStage.SITE_ANALYSIS).title,
                "Cluster completed relaxation endpoints and inspect muon-induced distortions.",
                parent=self,
            )
        )
        layout.addWidget(self._empty_label)
        layout.addWidget(self._workspace_tabs, 1)
        # With no workspace tabs, the spare height goes below the empty page's text.
        layout.addStretch(0)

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

    def set_apply_grouping_confirmation_provider(
        self, provider: Callable[[str], GroupingConfirmation | None]
    ) -> None:
        """Set what the Clustering dialog asks before applying a grouping to a workspace."""

        self._apply_grouping_confirmation = provider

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
                    self._build_workspace_tab(workspace), workspace_name(workspace)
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
                        index, self._build_workspace_tab(workspace), workspace_name(workspace)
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

        name = workspace_name(workspace)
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

        default_stem = workspace_name(workspace).strip().lower().replace(" ", "_") or "analysis"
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

    @staticmethod
    def _is_item_visible_in_tree(item: QTreeWidgetItem) -> bool:
        parent = item.parent()
        while parent is not None:
            if not parent.isExpanded():
                return False
            parent = parent.parent()
        return True

    @staticmethod
    def _selected_site_job_ids_in_table(
        table: QTreeWidget, *, visible_only: bool = False
    ) -> list[UUID]:
        job_ids: list[UUID] = []
        seen: set[UUID] = set()
        for item in table.selectedItems():
            if visible_only and not RelaxationAnalysisWidget._is_item_visible_in_tree(item):
                continue
            raw = item.data(0, _JOB_ID_ROLE)
            if not raw:
                continue
            try:
                job_id = UUID(str(raw))
            except (TypeError, ValueError):
                continue
            if job_id not in seen:
                job_ids.append(job_id)
                seen.add(job_id)
        return job_ids

    def _selected_site_job_ids(
        self, workspace_id: str, *, visible_only: bool = False
    ) -> list[UUID]:
        page = self._workspace_page(workspace_id)
        table = page.findChild(QTreeWidget) if page is not None else None
        if table is None:
            return []
        return self._selected_site_job_ids_in_table(table, visible_only=visible_only)

    def _request_remove_selected(self, workspace_id: str) -> None:
        job_ids = self._selected_site_job_ids(workspace_id, visible_only=True)
        if not job_ids:
            return
        self.remove_sites_requested.emit(workspace_id, job_ids)

    @staticmethod
    def _sync_remove_button_for_table(table: QTreeWidget) -> None:
        page = table.parentWidget()
        while page is not None and page.property("workspace_id") is None:
            page = page.parentWidget()
        if page is None:
            return
        remove_button = page.findChild(QPushButton, "analysisRemoveSelectedButton")
        if remove_button is not None:
            remove_button.setEnabled(
                bool(
                    RelaxationAnalysisWidget._selected_site_job_ids_in_table(
                        table, visible_only=True
                    )
                )
            )

    def _build_site_tree_menu(
        self, workspace_id: str, table: QTreeWidget, position: QPoint
    ) -> QMenu | None:
        item = table.itemAt(position)
        if item is None or not item.data(0, _JOB_ID_ROLE):
            return None
        if not item.isSelected():
            table.clearSelection()
            item.setSelected(True)
            table.setCurrentItem(item)
        job_ids = self._selected_site_job_ids_in_table(table, visible_only=True)
        if not job_ids:
            return None
        menu = QMenu(table)
        remove_action = menu.addAction("Remove from analysis")
        remove_action.triggered.connect(
            lambda _checked=False, wid=workspace_id, ids=list(job_ids): (
                self.remove_sites_requested.emit(wid, ids)
            )
        )
        return menu

    def _open_site_tree_menu(self, workspace_id: str, table: QTreeWidget, position: QPoint) -> None:
        menu = self._build_site_tree_menu(workspace_id, table, position)
        if menu is None:
            return
        menu.exec(table.viewport().mapToGlobal(position))
        menu.deleteLater()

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
        name_edit = QLineEdit(workspace_name(workspace), header)
        refresh_line_edit(name_edit, workspace_name(workspace), force=True)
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
        remove_button = QPushButton("Remove selected", header)
        remove_button.setObjectName("analysisRemoveSelectedButton")
        remove_button.setEnabled(False)
        remove_button.setToolTip(
            "Remove the selected relaxations from this workspace. The underlying "
            "relaxation jobs remain in the project."
        )
        remove_button.clicked.connect(
            lambda _checked=False, wid=_workspace_id(workspace): self._request_remove_selected(wid)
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
        header_layout.addWidget(remove_button, 2, 1)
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
        table.setHeaderLabels(["Site", "Cluster", "Relaxation", "ΔE (eV)", "fX", "fY", "fZ"])
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        table.customContextMenuRequested.connect(
            lambda position, wid=_workspace_id(workspace), tree=table: self._open_site_tree_menu(
                wid, tree, position
            )
        )
        table.itemSelectionChanged.connect(
            lambda tree=table: self._sync_remove_button_for_table(tree)
        )
        table.itemCollapsed.connect(
            lambda _item, tree=table: self._sync_remove_button_for_table(tree)
        )
        table.itemExpanded.connect(
            lambda _item, tree=table: self._sync_remove_button_for_table(tree)
        )
        table.setProperty(
            "_delete_shortcuts",
            bind_delete_shortcuts(
                table,
                lambda wid=_workspace_id(workspace): self._request_remove_selected(wid),
                context=Qt.ShortcutContext.WidgetWithChildrenShortcut,
                action="removing selected relaxations from the analysis workspace",
            ),
        )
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
            title = f"Cluster {int(label)}: {wyckoff_assignment_text(match)}"
            item = QTreeWidgetItem([title, "", "", "", "", "", ""])
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            item.setData(0, Qt.ItemDataRole.UserRole, int(label))
            item.setToolTip(0, wyckoff_assignment_tooltip(match))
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
                format_energy(site.relative_energy_ev),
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
        self._sync_remove_button_for_table(table)
        if not viewer_positions:
            return []
        return [
            {
                "positions": viewer_positions,
                "colors": viewer_colors,
                "radii": [MUON_VIEWER_RADIUS_ANG] * len(viewer_positions),
                "alpha": 0.96,
                "sources": [("relaxation", str(site.job_id)) for site in sites],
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
            apply_confirmation=self._apply_grouping_confirmation(workspace_id),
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
            workspace_name=workspace_name(workspace),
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
