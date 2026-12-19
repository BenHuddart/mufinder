"""Polarisation tab widget embedded inside the unified Magnetic Fields page."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mufinder.app import workflow_table_utils
from mufinder.app.action_errors import guard_action, run_guarded_action
from mufinder.app.icons import icon
from mufinder.app.selection_snapshot import (
    SelectionSnapshotPushButton,
    SelectionSnapshotToolButton,
    focus_table_after_removal,
    focus_table_cell,
    resolve_target_keys,
    select_and_reveal_table_rows,
)
from mufinder.app.theme import (
    SPACING,
    card_margins,
    form_spacing,
    is_theme_change_event,
    make_empty_state_label,
    status_brush,
    style_hint_text,
    style_inline_group,
)
from mufinder.app.workflow_table_utils import (
    RowMenuAction,
    apply_padded_table_rows,
    bind_delete_shortcuts,
    bind_row_context_menu,
    create_workflow_table,
    distribute_spare_column_width,
    name_row_control,
    selected_table_rows,
    set_header_tooltips,
)
from mufinder.app.wrapping_layout import WrappingRowLayout
from mufinder.domain.text import plural

_SIM_ID_ROLE = int(Qt.ItemDataRole.UserRole) + 51
_ACCEPTED_LABEL_ROLE = int(Qt.ItemDataRole.UserRole) + 52
_STATUS_KEY_ROLE = int(Qt.ItemDataRole.UserRole) + 53

EMPTY_NO_FIELDS_TEXT = (
    "No completed field calculations yet. Calculate local magnetic fields first "
    "to simulate μSR polarisation."
)
EMPTY_NO_SIMULATIONS_TEXT = (
    "No polarisation simulations yet. Click 'New simulation…' to simulate μSR "
    "polarisation from your calculated fields."
)

#: Unified Polarisation Simulations table headers and tooltips, in column order.
POLARISATION_SIMULATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("Label", "Editable label for this polarisation simulation."),
    ("Sources", "Completed field calculations and relative weights combined in this simulation."),
    (
        "Experiment",
        "Laboratory-frame geometry, applied field, sample type, and crystal orientation.",
    ),
    ("Relaxation", "Static nuclear dipolar fields and dynamics or relaxation model."),
    (
        "Status",
        "Whether the simulation matches the current field calculations or needs recalculating.",
    ),
    ("Parameters", "Open the 3-stage configuration dialog to edit this simulation."),
    ("", "Delete this polarisation simulation."),
)


@dataclass(frozen=True, slots=True)
class PolarisationRowDisplay:
    """Presentation model for one row in the ``Polarisation Simulations`` table."""

    simulation_id: str
    title: str
    sources_text: str
    sources_tooltip: str
    experiment_text: str
    experiment_tooltip: str
    relaxation_text: str
    relaxation_tooltip: str
    status_text: str
    status_key: str
    status_tooltip: str
    row_tooltip: str
    can_recalculate: bool = True
    stale: bool = False
    has_warnings: bool = False
    recalculate_blocked_tooltip: str = ""


class PolarisationTabWidget(QWidget):
    """Polarisation tab presenting the 7-column ``Polarisation Simulations`` table."""

    new_simulation_requested = Signal()
    configure_requested = Signal(str)
    duplicate_requested = Signal(str)
    rename_requested = Signal(str, str)
    open_plot_requested = Signal(str)
    recalculate_requested = Signal(object)
    export_requested = Signal(str)
    delete_requested = Signal(object, bool)
    go_to_local_fields_requested = Signal()

    _LABEL_COLUMN = 0
    _SOURCES_COLUMN = 1
    _EXPERIMENT_COLUMN = 2
    _RELAXATION_COLUMN = 3
    _STATUS_COLUMN = 4
    _PARAMETERS_COLUMN = 5
    _DELETE_COLUMN = 6

    _FLEX_COLUMN_WEIGHTS = {
        _LABEL_COLUMN: 2,
        _SOURCES_COLUMN: 3,
        _EXPERIMENT_COLUMN: 2,
        _RELAXATION_COLUMN: 3,
        _STATUS_COLUMN: 1,
    }
    _STARTING_COLUMN_WIDTHS = {
        _LABEL_COLUMN: 120,
        _SOURCES_COLUMN: 135,
        _EXPERIMENT_COLUMN: 135,
        _RELAXATION_COLUMN: 145,
        _STATUS_COLUMN: 95,
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("Polarisation simulations")

        self._rows: list[PolarisationRowDisplay] = []
        self._rows_by_id: dict[str, PolarisationRowDisplay] = {}
        self._has_completed_fields = False
        self._has_host = False
        self._rebuilding = False

        # Polarisation Simulations table.
        self._table = create_workflow_table(
            tuple(header for header, _tip in POLARISATION_SIMULATION_COLUMNS),
            editable=True,
            default_resize_mode=QHeaderView.ResizeMode.ResizeToContents,
            stretch_last_section=False,
            accessible_name="Polarisation Simulations",
            parent=self,
        )
        apply_padded_table_rows(self._table)
        header = self._table.horizontalHeader()
        header.setMinimumSectionSize(34)
        for col, width in self._STARTING_COLUMN_WIDTHS.items():
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self._table.setColumnWidth(col, width)
        header.setSectionResizeMode(self._DELETE_COLUMN, QHeaderView.ResizeMode.Fixed)
        self._table.setColumnWidth(self._DELETE_COLUMN, 34)
        set_header_tooltips(
            self._table,
            {header_text: tip for header_text, tip in POLARISATION_SIMULATION_COLUMNS if tip},
        )
        distribute_spare_column_width(self._table, self._FLEX_COLUMN_WEIGHTS)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._table.setToolTip(
            "Double-click a simulation to open its plot, or right-click to configure, "
            "duplicate, recalculate, export, or delete."
        )
        self._table.itemSelectionChanged.connect(self._refresh_action_states)
        self._table.itemChanged.connect(self._on_label_item_changed)
        self._table.cellDoubleClicked.connect(self._on_cell_double_clicked)

        # Empty-state panel (switches message and Go to Local fields button visibility).
        self._empty_container = QWidget(self)
        style_inline_group(self._empty_container)
        empty_layout = QVBoxLayout(self._empty_container)
        empty_layout.setContentsMargins(0, 0, 0, 0)
        empty_layout.setSpacing(form_spacing())
        empty_layout.addStretch(1)
        self._empty_label = make_empty_state_label(
            EMPTY_NO_FIELDS_TEXT, parent=self._empty_container
        )
        empty_layout.addWidget(self._empty_label)
        empty_button_row = QHBoxLayout()
        empty_button_row.setContentsMargins(0, 0, 0, 0)
        empty_button_row.setSpacing(SPACING.sm)
        empty_button_row.addStretch(1)
        self._go_to_local_fields_button = QPushButton("Go to Local fields", self._empty_container)
        self._go_to_local_fields_button.setAccessibleName("Go to Local fields")
        self._go_to_local_fields_button.setToolTip(
            "Switch to the Local fields tab to calculate local magnetic fields."
        )
        self._go_to_local_fields_button.clicked.connect(
            guard_action(
                "switching to Local fields",
                self.go_to_local_fields_requested.emit,
                parent=self,
            )
        )
        empty_button_row.addWidget(self._go_to_local_fields_button)
        empty_button_row.addStretch(1)
        empty_layout.addLayout(empty_button_row)
        empty_layout.addStretch(1)

        # Action bar controls.
        self._new_simulation_button = QPushButton("New simulation…", self)
        self._new_simulation_button.setAccessibleName("New simulation")
        self._new_simulation_button.clicked.connect(
            guard_action(
                "creating a polarisation simulation",
                self.new_simulation_requested.emit,
                parent=self,
            )
        )

        self._duplicate_button = QPushButton("Duplicate", self)
        self._duplicate_button.setAccessibleName("Duplicate simulation")
        self._duplicate_button.clicked.connect(
            guard_action("duplicating simulation", self._emit_duplicate, parent=self)
        )

        self._open_plot_button = QPushButton("Open plot", self)
        self._open_plot_button.setAccessibleName("Open plot")
        self._open_plot_button.clicked.connect(
            guard_action("opening polarisation plot", self._emit_open_plot, parent=self)
        )

        self._export_button = QPushButton("Export data…", self)
        self._export_button.setAccessibleName("Export data")
        self._export_button.clicked.connect(
            guard_action("exporting polarisation data", self._emit_export, parent=self)
        )

        self._selection_count_label = QLabel("", self)
        self._selection_count_label.setAccessibleName("Selected simulations count")
        style_hint_text(self._selection_count_label)

        self._delete_selected_button = QPushButton("Delete selected", self)
        self._delete_selected_button.setAccessibleName("Delete selected simulations")
        self._delete_selected_button.clicked.connect(
            guard_action(
                "deleting polarisation simulations", self._emit_delete_selected, parent=self
            )
        )

        self._recalculate_button = QPushButton("Recalculate", self)
        self._recalculate_button.setAccessibleName("Recalculate selected simulations")
        self._recalculate_button.clicked.connect(
            guard_action(
                "recalculating polarisation simulations", self._emit_recalculate, parent=self
            )
        )

        self._init_tab_layout()
        self._menu_connection = bind_row_context_menu(
            self._table,
            key_for_row=self.simulation_id_at,
            actions=self._row_menu_actions(),
        )
        self._delete_shortcuts = bind_delete_shortcuts(
            self._table,
            self._on_delete_shortcut,
            action="deleting selected polarisation simulations",
        )
        self.set_state(rows=(), has_completed_fields=False, has_host=False)

    def _init_tab_layout(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(card_margins())
        root.setSpacing(form_spacing())

        sim_group = QGroupBox("Polarisation simulations", self)
        sim_layout = QVBoxLayout(sim_group)
        sim_layout.setContentsMargins(card_margins())
        sim_layout.setSpacing(form_spacing())
        sim_layout.addWidget(self._table, 1)
        sim_layout.addWidget(self._empty_container, 1)

        action_bar = QWidget(sim_group)
        style_inline_group(action_bar)
        action_layout = WrappingRowLayout(action_bar, spacing=form_spacing())
        action_layout.setContentsMargins(0, 0, 0, 0)
        action_layout.addWidget(self._new_simulation_button)
        action_layout.addWidget(self._duplicate_button)
        action_layout.addWidget(self._open_plot_button)
        action_layout.addWidget(self._export_button)

        selection_group = QWidget(action_bar)
        style_inline_group(selection_group)
        selection_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        selection_layout = QHBoxLayout(selection_group)
        selection_layout.setContentsMargins(0, 0, 0, 0)
        selection_layout.setSpacing(form_spacing())
        selection_layout.addStretch(1)
        selection_layout.addWidget(self._selection_count_label)
        selection_layout.addWidget(self._delete_selected_button)
        selection_layout.addWidget(self._recalculate_button)
        action_layout.addWidget(selection_group)
        sim_layout.addWidget(action_bar)
        root.addWidget(sim_group, 1)

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        super().changeEvent(event)
        if is_theme_change_event(event):
            self._reapply_status_colors()

    # --- Public API ----------------------------------------------------------

    @property
    def table(self):
        """Return the ``Polarisation Simulations`` table widget."""

        return self._table

    def row_count(self) -> int:
        """Return the number of simulation rows currently shown."""

        return self._table.rowCount()

    def set_state(
        self,
        *,
        rows: Sequence[PolarisationRowDisplay],
        has_completed_fields: bool,
        has_host: bool,
    ) -> None:
        """Render the active host's polarisation simulations while preserving selection."""

        previously_selected = set(self.selected_simulation_ids())
        self._rows = list(rows)
        self._rows_by_id = {row.simulation_id: row for row in self._rows}
        self._has_completed_fields = bool(has_completed_fields)
        self._has_host = bool(has_host)

        self._rebuilding = True
        try:
            with QSignalBlocker(self._table):
                self._table.setRowCount(0)
                for row_index, row in enumerate(self._rows):
                    self._insert_display_row(row_index, row)
        finally:
            self._rebuilding = False

        has_rows = bool(self._rows)
        self._table.setVisible(has_rows)
        self._empty_container.setVisible(not has_rows)
        if not has_rows:
            if self._has_completed_fields:
                self._empty_label.setText(EMPTY_NO_SIMULATIONS_TEXT)
                self._go_to_local_fields_button.setVisible(False)
            else:
                self._empty_label.setText(EMPTY_NO_FIELDS_TEXT)
                self._go_to_local_fields_button.setVisible(True)

        if previously_selected:
            matching = [
                index
                for index, row in enumerate(self._rows)
                if row.simulation_id in previously_selected
            ]
            if matching:
                select_and_reveal_table_rows(self._table, matching, reveal_tab=False)

        self._refresh_action_states()

    def simulation_id_at(self, row_index: int) -> str | None:
        """Return the ``simulation_id`` at ``row_index``, or ``None``."""

        if not (0 <= row_index < self._table.rowCount()):
            return None
        item = self._table.item(row_index, self._LABEL_COLUMN)
        value = item.data(_SIM_ID_ROLE) if item is not None else None
        return str(value) if isinstance(value, str) and value else None

    def selected_simulation_ids(self) -> tuple[str, ...]:
        """Return the ``simulation_id`` of every selected row, in table order."""

        ids: list[str] = []
        for row_index in selected_table_rows(self._table):
            sim_id = self.simulation_id_at(row_index)
            if sim_id is not None:
                ids.append(sim_id)
        return tuple(ids)

    def select_simulations(self, simulation_ids: Sequence[str], *, reveal_tab: bool = True) -> bool:
        """Select every row whose ``simulation_id`` is in ``simulation_ids``."""

        wanted = {str(sim_id) for sim_id in simulation_ids if sim_id}
        if not wanted:
            return False
        matching = [index for index, row in enumerate(self._rows) if row.simulation_id in wanted]
        if not matching:
            return False
        return select_and_reveal_table_rows(self._table, matching, reveal_tab=reveal_tab)

    def revert_row_label(self, simulation_id: str, original_title: str) -> None:
        """Put ``original_title`` back into ``simulation_id``'s label cell and restore focus."""

        row_index = self._row_index_for_id(simulation_id)
        if row_index is None:
            return
        item = self._table.item(row_index, self._LABEL_COLUMN)
        if item is None:
            return
        self._rebuilding = True
        try:
            with QSignalBlocker(self._table):
                item.setText(original_title)
                item.setData(_ACCEPTED_LABEL_ROLE, original_title)
        finally:
            self._rebuilding = False
        focus_table_cell(self._table, row_index, self._LABEL_COLUMN, activate=True)

    def focus_after_removal(self, first_removed_row: int) -> None:
        """Keep keyboard focus on the table after simulations were deleted."""

        focus_table_after_removal(self._table, first_removed_row)

    def first_row_index_for_ids(self, simulation_ids: Sequence[str]) -> int:
        """Return the lowest table index among ``simulation_ids``, or ``0`` if none match."""

        wanted = set(simulation_ids)
        indices = [index for index, row in enumerate(self._rows) if row.simulation_id in wanted]
        return min(indices) if indices else 0

    # --- Table row construction ---------------------------------------------

    def _insert_display_row(self, row_index: int, row: PolarisationRowDisplay) -> None:
        self._table.insertRow(row_index)

        label_item = QTableWidgetItem(row.title)
        label_item.setFlags(label_item.flags() | Qt.ItemFlag.ItemIsEditable)
        label_item.setData(_SIM_ID_ROLE, row.simulation_id)
        label_item.setData(_ACCEPTED_LABEL_ROLE, row.title)
        label_item.setToolTip(row.row_tooltip or row.title)
        self._table.setItem(row_index, self._LABEL_COLUMN, label_item)

        sources_item = QTableWidgetItem(row.sources_text)
        sources_item.setFlags(sources_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        sources_item.setToolTip(row.sources_tooltip or row.row_tooltip)
        self._table.setItem(row_index, self._SOURCES_COLUMN, sources_item)

        experiment_item = QTableWidgetItem(row.experiment_text)
        experiment_item.setFlags(experiment_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        experiment_item.setToolTip(row.experiment_tooltip or row.row_tooltip)
        self._table.setItem(row_index, self._EXPERIMENT_COLUMN, experiment_item)

        relaxation_item = QTableWidgetItem(row.relaxation_text)
        relaxation_item.setFlags(relaxation_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        relaxation_item.setToolTip(row.relaxation_tooltip or row.row_tooltip)
        self._table.setItem(row_index, self._RELAXATION_COLUMN, relaxation_item)

        status_item = QTableWidgetItem(row.status_text)
        status_item.setFlags(status_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        status_item.setData(_STATUS_KEY_ROLE, row.status_key)
        status_item.setForeground(status_brush(row.status_key))
        status_item.setToolTip(row.status_tooltip or row.row_tooltip)
        self._table.setItem(row_index, self._STATUS_COLUMN, status_item)

        configure_button = SelectionSnapshotPushButton("Configure…", self._table)
        configure_button.propagates_to_selection = False
        configure_button.selection_snapshot_key = row.simulation_id
        configure_button.setToolTip(
            "Edit sources, experiment geometry, relaxation, or time window for this simulation."
        )
        name_row_control(configure_button, "Configure parameters", row.title, row=row_index)
        configure_button.clicked.connect(
            guard_action(
                "configuring polarisation simulation",
                lambda _checked=False, sid=row.simulation_id: self.configure_requested.emit(sid),
                parent=self,
            )
        )
        self._table.setCellWidget(row_index, self._PARAMETERS_COLUMN, configure_button)

        delete_button = SelectionSnapshotToolButton(self._table)
        delete_button.selection_snapshot_key = row.simulation_id
        delete_button.setObjectName("tableRowRemoveButton")
        delete_button.setIcon(icon("remove"))
        delete_button.setAutoRaise(True)
        delete_button.setToolTip("Delete this polarisation simulation.")
        name_row_control(delete_button, "Delete", row.title, row=row_index)
        delete_button.clicked.connect(
            guard_action(
                "deleting polarisation simulations",
                lambda _checked=False, btn=delete_button, sid=row.simulation_id: (
                    self._on_row_delete_clicked(btn, sid)
                ),
                parent=self,
            )
        )
        self._table.setCellWidget(row_index, self._DELETE_COLUMN, delete_button)

    def _reapply_status_colors(self) -> None:
        with QSignalBlocker(self._table):
            for row_index in range(self._table.rowCount()):
                item = self._table.item(row_index, self._STATUS_COLUMN)
                if item is None:
                    continue
                status_key = item.data(_STATUS_KEY_ROLE)
                item.setForeground(status_brush(str(status_key or item.text())))

    # --- In-row interaction handlers ----------------------------------------

    def _snapshot_simulation_ids(self, snapshot_rows: Sequence[int]) -> list[str]:
        ids: list[str] = []
        for idx in snapshot_rows:
            sid = self.simulation_id_at(idx)
            if sid is not None:
                ids.append(sid)
        return ids

    def _on_label_item_changed(self, item: QTableWidgetItem) -> None:
        if self._rebuilding or item.column() != self._LABEL_COLUMN:
            return
        sim_id = item.data(_SIM_ID_ROLE)
        if not isinstance(sim_id, str) or not sim_id:
            return
        previous = str(item.data(_ACCEPTED_LABEL_ROLE) or "")
        new_text = item.text().strip()
        if new_text == previous:
            return
        run_guarded_action(
            "renaming polarisation simulation",
            self.rename_requested.emit,
            sim_id,
            new_text,
            parent=self,
        )

    def _on_cell_double_clicked(self, row_index: int, column: int) -> None:
        if column in (self._LABEL_COLUMN, self._PARAMETERS_COLUMN, self._DELETE_COLUMN):
            return
        sim_id = self.simulation_id_at(row_index)
        if sim_id is None:
            return
        run_guarded_action(
            "opening polarisation plot",
            self.open_plot_requested.emit,
            sim_id,
            parent=self,
        )

    def _confirm_single_delete(self, simulation_id: str) -> bool:
        row = self._rows_by_id.get(simulation_id)
        name = f"'{row.title}'" if row is not None and row.title else "this simulation"
        return workflow_table_utils.confirm_destructive(
            self,
            "Delete simulation",
            f"Delete {name}?",
            detail="Its traces and settings will be deleted from the project.",
            accept_label="Delete simulation",
            reject_label="Keep",
        )

    def _on_row_delete_clicked(
        self, button: SelectionSnapshotToolButton, simulation_id: str
    ) -> None:
        snapshot_keys = self._snapshot_simulation_ids(button.selection_snapshot_rows)
        target_ids = resolve_target_keys(
            button,
            clicked_key=simulation_id,
            snapshot_keys=snapshot_keys,
            eligibility=lambda _key: True,
            parent=self,
            action="Delete",
            title="Delete polarisation simulations",
            noun=("simulation", "simulations"),
            confirm_unprompted=lambda: self._confirm_single_delete(simulation_id),
            cancel_label="Keep",
        )
        if target_ids:
            self.delete_requested.emit(target_ids, True)

    def _on_delete_shortcut(self) -> None:
        selected = self.selected_simulation_ids()
        if selected:
            self.delete_requested.emit(selected, False)

    # --- Context menu -------------------------------------------------------

    def _row_menu_actions(self) -> tuple[RowMenuAction, ...]:
        def _as_ids(keys: Sequence[object]) -> tuple[str, ...]:
            return tuple(key for key in keys if isinstance(key, str) and key)

        def _recalculable(keys: Sequence[object]) -> list[str]:
            return [
                sid
                for sid in _as_ids(keys)
                if (row := self._rows_by_id.get(sid)) is not None and row.can_recalculate
            ]

        def _recalculate_tooltip(keys: Sequence[object]) -> str:
            ids = _as_ids(keys)
            if not ids or _recalculable(ids):
                return ""
            rows = [self._rows_by_id[sid] for sid in ids if sid in self._rows_by_id]
            return self._recalculate_blocked_tooltip(rows)

        def _open_selected_plots(keys: Sequence[object]) -> None:
            for sid in _as_ids(keys):
                self.open_plot_requested.emit(sid)

        return (
            RowMenuAction(
                "Open plot",
                lambda keys: bool(_as_ids(keys)),
                _open_selected_plots,
            ),
            RowMenuAction(
                "Configure…",
                lambda keys: len(_as_ids(keys)) == 1,
                lambda keys: self.configure_requested.emit(_as_ids(keys)[0]),
                tooltip_for=lambda keys: (
                    "" if len(_as_ids(keys)) == 1 else "Select a single simulation to configure."
                ),
            ),
            RowMenuAction(
                "Duplicate",
                lambda keys: len(_as_ids(keys)) == 1,
                lambda keys: self.duplicate_requested.emit(_as_ids(keys)[0]),
                tooltip_for=lambda keys: (
                    "" if len(_as_ids(keys)) == 1 else "Select a single simulation to duplicate."
                ),
            ),
            RowMenuAction(
                "Recalculate",
                lambda keys: bool(_recalculable(keys)),
                lambda keys: self.recalculate_requested.emit(_as_ids(keys)),
                tooltip_for=_recalculate_tooltip,
            ),
            RowMenuAction(
                "Export data…",
                lambda keys: len(_as_ids(keys)) == 1,
                lambda keys: self.export_requested.emit(_as_ids(keys)[0]),
                tooltip_for=lambda keys: (
                    "" if len(_as_ids(keys)) == 1 else "Select a single simulation to export."
                ),
            ),
            RowMenuAction(
                "Delete…",
                lambda keys: bool(_as_ids(keys)),
                lambda keys: self.delete_requested.emit(_as_ids(keys), False),
                separator_before=True,
            ),
        )

    # --- Action bar state ---------------------------------------------------

    @staticmethod
    def _recalculate_blocked_tooltip(rows: Sequence[PolarisationRowDisplay]) -> str:
        reasons: list[str] = []
        for row in rows:
            reason = row.recalculate_blocked_tooltip.strip()
            if reason and reason not in reasons:
                reasons.append(reason)
        if reasons:
            return "\n".join(reasons)
        return (
            "Cannot recalculate because the field results used by the selected simulations "
            "are unavailable."
        )

    def _row_index_for_id(self, simulation_id: str) -> int | None:
        for index, row in enumerate(self._rows):
            if row.simulation_id == simulation_id:
                return index
        return None

    def _refresh_action_states(self) -> None:
        selected_ids = self.selected_simulation_ids()
        selected_rows = [self._rows_by_id[sid] for sid in selected_ids if sid in self._rows_by_id]
        selected_count = len(selected_rows)

        can_create = self._has_host and self._has_completed_fields
        self._new_simulation_button.setEnabled(can_create)
        self._new_simulation_button.setToolTip(
            "Configure and run a new muon-spin polarisation simulation."
            if can_create
            else "Complete at least one field calculation on Local fields before creating a simulation."
        )

        self._duplicate_button.setEnabled(selected_count == 1)
        self._duplicate_button.setToolTip(
            "Create a copy of the selected simulation."
            if selected_count == 1
            else "Select a single simulation to duplicate."
        )

        self._open_plot_button.setEnabled(selected_count > 0)
        self._open_plot_button.setToolTip(
            f"Open the non-modal plot window for {plural(selected_count, 'selected simulation')}."
            if selected_count > 0
            else "Select a simulation to open its plot."
        )

        self._export_button.setEnabled(selected_count == 1)
        self._export_button.setToolTip(
            "Export the selected simulation's traces and Fourier spectrum as DAT or text."
            if selected_count == 1
            else "Select a single simulation to export."
        )

        self._selection_count_label.setText(f"{selected_count} selected" if selected_count else "")
        self._delete_selected_button.setEnabled(selected_count > 0)
        self._delete_selected_button.setToolTip(
            f"Delete {plural(selected_count, 'selected simulation')}."
            if selected_count > 0
            else "Select one or more simulations to delete."
        )

        recalculable = [row for row in selected_rows if row.can_recalculate]
        self._recalculate_button.setEnabled(bool(recalculable))
        if recalculable:
            self._recalculate_button.setToolTip(
                f"Recalculate {plural(len(recalculable), 'selected simulation')} with the current field results."
            )
        elif selected_rows:
            self._recalculate_button.setToolTip(self._recalculate_blocked_tooltip(selected_rows))
        else:
            self._recalculate_button.setToolTip("Select one or more simulations to recalculate.")

    def _emit_duplicate(self) -> None:
        ids = self.selected_simulation_ids()
        if len(ids) == 1:
            self.duplicate_requested.emit(ids[0])

    def _emit_open_plot(self) -> None:
        for sid in self.selected_simulation_ids():
            self.open_plot_requested.emit(sid)

    def _emit_export(self) -> None:
        ids = self.selected_simulation_ids()
        if len(ids) == 1:
            self.export_requested.emit(ids[0])

    def _emit_delete_selected(self) -> None:
        ids = self.selected_simulation_ids()
        if ids:
            self.delete_requested.emit(ids, False)

    def _emit_recalculate(self) -> None:
        ids = self.selected_simulation_ids()
        if ids:
            self.recalculate_requested.emit(ids)


__all__ = [
    "EMPTY_NO_FIELDS_TEXT",
    "EMPTY_NO_SIMULATIONS_TEXT",
    "POLARISATION_SIMULATION_COLUMNS",
    "PolarisationRowDisplay",
    "PolarisationTabWidget",
]
