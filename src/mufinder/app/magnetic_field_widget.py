"""Unified Magnetic Fields workflow page with ``Local fields`` and ``Polarisation`` tabs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from uuid import UUID

import shiboken6
from PySide6.QtCore import QEvent, QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mufinder.app import workflow_table_utils
from mufinder.app.action_errors import guard_action, run_guarded_action
from mufinder.app.polarisation_tab_widget import PolarisationTabWidget
from mufinder.app.selection_snapshot import (
    SelectionSnapshotComboBox,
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
    mark_main_action,
    make_empty_state_label,
    muted_text_brush,
    page_margins,
    status_brush,
    style_hint_text,
    style_inline_group,
    style_section_subtitle,
    style_section_title,
    style_tab_widget,
)
from mufinder.app.workflow_table_utils import (
    REMOVE_ACTION_TEXT,
    REMOVE_SELECTED_TEXT,
    RowMenuAction,
    apply_padded_table_rows,
    bind_delete_shortcuts,
    bind_row_context_menu,
    create_workflow_table,
    distribute_spare_column_width,
    name_row_control,
    reapply_status_column_colors,
    selected_table_rows,
    set_header_tooltips,
    style_workflow_configure_button,
)
from mufinder.app.wrapping_layout import WrappingRowLayout
from mufinder.domain.text import plural
from mufinder.services.magnetic_field_rows import MagneticFieldRowStatus

_ROW_ID_ROLE = int(Qt.ItemDataRole.UserRole) + 41
_ACCEPTED_LABEL_ROLE = int(Qt.ItemDataRole.UserRole) + 42

CHOOSE_STRUCTURE_TEXT = "Choose structure…"
MANAGE_STRUCTURES_TEXT = "Manage magnetic structures…"
NO_SAMPLE_TEXT = "None"
MANAGE_SAMPLES_TEXT = "Manage samples…"
CALCULATE_ALL_TEXT = "Calculate all"
CALCULATE_SELECTED_TEXT = "Calculate selected"
EMPTY_ROWS_TEXT = (
    "No field calculations yet. Use 'Add sites…' or 'Add manual site…' to add a muon site."
)
LOCAL_FIELDS_TAB_KEY = "local_fields"
POLARISATION_TAB_KEY = "polarisation"

#: Unified Field Calculations table headers and tooltips, in column order.
FIELD_CALCULATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("Label", "Editable label for this calculation row; must be unique for the active host."),
    ("Site", "Muon stopping site from the Site catalogue or manual fractional coordinates."),
    (
        "Magnetic structure",
        "Saved magnetic structure for this calculation; choose Manage magnetic structures… to create or edit one.",
    ),
    (
        "Sample",
        "Optional demagnetizing sample geometry; choose None to omit demagnetizing fields.",
    ),
    (
        "Status",
        "Calculation status: incomplete, ready, completed, edited, stale, or failed.",
    ),
    (
        "|B| (T)",
        "Calculated local magnetic field magnitude (commensurate unique-|B| groups or incommensurate mean and range).",
    ),
    (
        "Parameters",
        "Configure equivalent sites, distortion correction, hyperfine contact coupling, and measured magnetisation.",
    ),
    ("", "Remove this calculation row and its stored field results."),
)


@dataclass(frozen=True, slots=True)
class MagneticFieldRowDisplay:
    """Presentation model for one row in the ``Field Calculations`` table."""

    row_id: UUID
    label: str
    site_text: str
    site_tooltip: str
    magnetic_structure_id: UUID | None
    sample_id: UUID | None
    status: str
    status_reason: str
    field_text: str
    field_tooltip: str
    configured: bool
    has_result: bool
    has_error: bool
    can_calculate: bool
    can_open_analysis: bool
    stale: bool = False


class MagneticFieldWidget(QWidget):
    """Unified Magnetic Fields workflow page hosting ``Local fields`` and ``Polarisation`` tabs."""

    manage_magnetic_structures_requested = Signal(object, bool)
    manage_samples_requested = Signal(object, bool)
    add_sites_requested = Signal()
    add_manual_site_requested = Signal()
    row_renamed = Signal(object, str)
    magnetic_structure_assigned = Signal(object, object)
    sample_assigned = Signal(object, object)
    configure_requested = Signal(object)
    duplicate_requested = Signal(object)
    remove_requested = Signal(object, bool)
    calculate_requested = Signal(object)
    open_results_requested = Signal(object)
    dipolar_tensor_requested = Signal(object)
    nuclear_widths_requested = Signal(object)
    inspect_failure_requested = Signal(object)
    open_polarisation_requested = Signal(object)

    _LABEL_COLUMN = 0
    _SITE_COLUMN = 1
    _STRUCTURE_COLUMN = 2
    _SAMPLE_COLUMN = 3
    _STATUS_COLUMN = 4
    _FIELD_COLUMN = 5
    _PARAMETERS_COLUMN = 6
    _REMOVE_COLUMN = 7

    _FLEX_COLUMN_WEIGHTS = {
        _LABEL_COLUMN: 2,
        _SITE_COLUMN: 3,
        _STRUCTURE_COLUMN: 2,
        _SAMPLE_COLUMN: 2,
        _FIELD_COLUMN: 3,
    }
    _STARTING_COLUMN_WIDTHS = {
        _LABEL_COLUMN: 95,
        _SITE_COLUMN: 140,
        _STRUCTURE_COLUMN: 145,
        _SAMPLE_COLUMN: 100,
        _FIELD_COLUMN: 125,
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("Magnetic Fields workflow")

        self._rows: list[MagneticFieldRowDisplay] = []
        self._rows_by_id: dict[UUID, MagneticFieldRowDisplay] = {}
        self._magnetic_structures: list[tuple[UUID, str]] = []
        self._samples: list[tuple[UUID, str]] = []
        self._has_host = False
        self._rebuilding = False
        self._removal_detail_provider: Callable[[Sequence[UUID]], str] | None = None

        # Header controls.
        self._title = QLabel("Magnetic Fields", self)
        style_section_title(self._title)
        self._subtitle = QLabel(
            "Calculate local magnetic fields at candidate muon sites and simulate μSR polarisation spectra.",
            self,
        )
        self._subtitle.setWordWrap(True)
        style_section_subtitle(self._subtitle)

        self._magnetic_structures_button = QPushButton("Magnetic structures…", self)
        self._magnetic_structures_button.setToolTip(
            "Create, edit, and manage saved magnetic structures for the active host."
        )
        self._magnetic_structures_button.clicked.connect(
            guard_action(
                "opening Magnetic structure manager",
                lambda: self.manage_magnetic_structures_requested.emit((), False),
                parent=self,
            )
        )

        self._samples_button = QPushButton("Samples…", self)
        self._samples_button.setToolTip(
            "Create, edit, and manage saved demagnetizing sample shapes for the active host."
        )
        self._samples_button.clicked.connect(
            guard_action(
                "opening Sample editor",
                lambda: self.manage_samples_requested.emit((), False),
                parent=self,
            )
        )

        # Field Calculations table.
        self._table = create_workflow_table(
            tuple(header for header, _tip in FIELD_CALCULATION_COLUMNS),
            editable=True,
            default_resize_mode=QHeaderView.ResizeMode.ResizeToContents,
            stretch_last_section=False,
            accessible_name="Field Calculations",
            parent=self,
        )
        apply_padded_table_rows(self._table)
        header = self._table.horizontalHeader()
        header.setMinimumSectionSize(34)
        for col, width in self._STARTING_COLUMN_WIDTHS.items():
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self._table.setColumnWidth(col, width)
        header.setSectionResizeMode(self._REMOVE_COLUMN, QHeaderView.ResizeMode.Fixed)
        self._table.setColumnWidth(self._REMOVE_COLUMN, 34)
        set_header_tooltips(
            self._table,
            {header_text: tip for header_text, tip in FIELD_CALCULATION_COLUMNS if tip},
        )
        distribute_spare_column_width(self._table, self._FLEX_COLUMN_WEIGHTS)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._table.setToolTip(
            "Right-click selected rows to calculate, open results, configure, duplicate, "
            "run dipolar tensor or nuclear width analysis, or remove them."
        )
        self._table.itemSelectionChanged.connect(self._refresh_action_states)
        self._table.itemChanged.connect(self._on_label_item_changed)
        self._table.cellDoubleClicked.connect(self._on_cell_double_clicked)

        self._empty_label = make_empty_state_label(EMPTY_ROWS_TEXT, parent=self)

        # Action bar controls.
        self._add_sites_button = QPushButton("Add sites…", self)
        self._add_sites_button.setToolTip(
            "Choose relaxed or UEP sites from the Site catalogue to add to Field Calculations."
        )
        self._add_sites_button.clicked.connect(
            guard_action("adding sites", self.add_sites_requested.emit, parent=self)
        )

        self._add_manual_site_button = QPushButton("Add manual site…", self)
        self._add_manual_site_button.setToolTip(
            "Add a calculation row at custom host-cell fractional coordinates."
        )
        self._add_manual_site_button.clicked.connect(
            guard_action(
                "adding a manual muon site", self.add_manual_site_requested.emit, parent=self
            )
        )

        self._open_results_button = QPushButton("Open results", self)
        self._open_results_button.clicked.connect(
            guard_action("opening field results", self._emit_open_results, parent=self)
        )

        self._polarisation_button = QPushButton("Simulate polarisation…", self)
        self._polarisation_button.clicked.connect(
            guard_action("simulating polarisation", self._emit_open_polarisation, parent=self)
        )

        self._selection_count_label = QLabel("", self)
        style_hint_text(self._selection_count_label)

        self._remove_selected_button = QPushButton(REMOVE_SELECTED_TEXT, self)
        self._remove_selected_button.clicked.connect(
            guard_action("removing calculation rows", self._emit_remove_selected, parent=self)
        )

        self._batch_configure_button = QPushButton("Configure selected parameters…", self)
        self._batch_configure_button.clicked.connect(
            guard_action(
                "configuring calculation parameters", self._emit_batch_configure, parent=self
            )
        )

        # Bottom Run Calculations controls.
        self._calculate_button = QPushButton(CALCULATE_ALL_TEXT, self)
        mark_main_action(self._calculate_button)
        self._calculate_button.clicked.connect(
            guard_action("calculating magnetic fields", self._emit_calculate, parent=self)
        )

        # Tabbed page sections: Local fields (Tab 0) and Polarisation (Tab 1).
        self._tabs = QTabWidget(self)
        style_tab_widget(self._tabs)
        self._tabs.setAccessibleName("Magnetic Fields sections")
        self._local_fields_tab = QWidget(self._tabs)
        self._local_fields_tab.setAccessibleName("Local fields")
        self._polarisation_tab = PolarisationTabWidget(self._tabs)
        self._polarisation_tab.go_to_local_fields_requested.connect(self.show_local_fields_tab)

        self._init_page_layout()
        self._menu_connection = bind_row_context_menu(
            self._table,
            key_for_row=self.row_id_at,
            actions=self._row_menu_actions(),
        )
        self._delete_shortcuts = bind_delete_shortcuts(
            self._table,
            self._on_delete_shortcut,
            action="removing selected field calculation rows",
        )
        self.set_state(rows=(), magnetic_structures=(), samples=(), has_host=False)

    def _init_page_layout(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(page_margins())
        root.setSpacing(form_spacing())

        header_row = QHBoxLayout()
        header_row.setSpacing(form_spacing())
        title_column = QVBoxLayout()
        title_column.setContentsMargins(0, 0, 0, 0)
        title_column.setSpacing(SPACING.xs)
        title_column.addWidget(self._title)
        title_column.addWidget(self._subtitle)
        header_row.addLayout(title_column, 1)
        header_buttons = QHBoxLayout()
        header_buttons.setContentsMargins(0, 0, 0, 0)
        header_buttons.setSpacing(form_spacing())
        header_buttons.addWidget(self._magnetic_structures_button)
        header_buttons.addWidget(self._samples_button)
        header_row.addLayout(header_buttons)
        root.addLayout(header_row)

        local_layout = QVBoxLayout(self._local_fields_tab)
        local_layout.setContentsMargins(card_margins())
        local_layout.setSpacing(form_spacing())

        calc_group = QGroupBox("Field Calculations", self._local_fields_tab)
        calc_layout = QVBoxLayout(calc_group)
        calc_layout.setContentsMargins(card_margins())
        calc_layout.setSpacing(form_spacing())
        calc_layout.addWidget(self._table, 1)
        calc_layout.addWidget(self._empty_label, 1)

        action_bar = QWidget(calc_group)
        style_inline_group(action_bar)
        action_layout = WrappingRowLayout(action_bar, spacing=form_spacing())
        action_layout.setContentsMargins(0, 0, 0, 0)
        action_layout.addWidget(self._add_sites_button)
        action_layout.addWidget(self._add_manual_site_button)
        action_layout.addWidget(self._open_results_button)
        action_layout.addWidget(self._polarisation_button)

        selection_group = QWidget(action_bar)
        style_inline_group(selection_group)
        selection_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        selection_layout = QHBoxLayout(selection_group)
        selection_layout.setContentsMargins(0, 0, 0, 0)
        selection_layout.setSpacing(form_spacing())
        selection_layout.addStretch(1)
        selection_layout.addWidget(self._selection_count_label)
        selection_layout.addWidget(self._remove_selected_button)
        selection_layout.addWidget(self._batch_configure_button)
        action_layout.addWidget(selection_group)
        calc_layout.addWidget(action_bar)
        local_layout.addWidget(calc_group, 1)

        run_group = QGroupBox("Run Calculations", self._local_fields_tab)
        run_layout = QVBoxLayout(run_group)
        run_layout.setContentsMargins(card_margins())
        run_row = QHBoxLayout()
        run_row.setContentsMargins(0, 0, 0, 0)
        run_row.setSpacing(form_spacing())
        run_row.addStretch(1)
        run_row.addWidget(self._calculate_button)
        run_layout.addLayout(run_row)
        local_layout.addWidget(run_group)

        self._tabs.addTab(self._local_fields_tab, "Local fields")
        self._tabs.addTab(self._polarisation_tab, "Polarisation")
        root.addWidget(self._tabs, 1)

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        super().changeEvent(event)
        if is_theme_change_event(event):
            reapply_status_column_colors(self._table, self._STATUS_COLUMN)

    # --- Public API ----------------------------------------------------------

    @property
    def table(self):
        """Return the ``Field Calculations`` table widget."""

        return self._table

    @property
    def polarisation_tab(self) -> PolarisationTabWidget:
        """Return the embedded ``Polarisation`` tab widget."""

        return self._polarisation_tab

    def show_local_fields_tab(self) -> None:
        """Switch to the ``Local fields`` tab."""

        self._tabs.setCurrentWidget(self._local_fields_tab)

    def show_polarisation_tab(self) -> None:
        """Switch to the ``Polarisation`` tab."""

        self._tabs.setCurrentWidget(self._polarisation_tab)

    def active_tab_key(self) -> str:
        """Return ``"local_fields"`` or ``"polarisation"`` for the currently active tab."""

        return (
            POLARISATION_TAB_KEY
            if self._tabs.currentWidget() is self._polarisation_tab
            else LOCAL_FIELDS_TAB_KEY
        )

    def row_count(self) -> int:
        """Return the number of calculation rows currently shown."""

        return self._table.rowCount()

    def set_state(
        self,
        *,
        rows: Sequence[MagneticFieldRowDisplay],
        magnetic_structures: Sequence[tuple[UUID, str]],
        samples: Sequence[tuple[UUID, str]],
        has_host: bool,
    ) -> None:
        """Render the active host's field calculation rows while preserving selection."""

        previously_selected = set(self.selected_row_ids())
        self._rows = list(rows)
        self._rows_by_id = {row.row_id: row for row in self._rows}
        self._magnetic_structures = list(magnetic_structures)
        self._samples = list(samples)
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
        self._empty_label.setVisible(not has_rows)

        if previously_selected:
            matching = [
                index for index, row in enumerate(self._rows) if row.row_id in previously_selected
            ]
            if matching:
                select_and_reveal_table_rows(self._table, matching, reveal_tab=False)

        self._refresh_action_states()

    def row_id_at(self, row_index: int) -> UUID | None:
        """Return the ``MagneticFieldRow.id`` at ``row_index``, or ``None``."""

        if not (0 <= row_index < self._table.rowCount()):
            return None
        item = self._table.item(row_index, self._LABEL_COLUMN)
        value = item.data(_ROW_ID_ROLE) if item is not None else None
        return value if isinstance(value, UUID) else None

    def selected_row_ids(self) -> tuple[UUID, ...]:
        """Return the ``MagneticFieldRow.id`` of every selected row, in table order."""

        ids: list[UUID] = []
        for row_index in selected_table_rows(self._table):
            row_id = self.row_id_at(row_index)
            if row_id is not None:
                ids.append(row_id)
        return tuple(ids)

    def select_rows_for_keys(self, keys: Sequence[object]) -> bool:
        """Activate ``Local fields`` and select every row whose ``str(row_id)`` or ``UUID`` is in ``keys``."""

        wanted = {str(key) for key in keys if key is not None}
        if not wanted:
            return False
        matching = [index for index, row in enumerate(self._rows) if str(row.row_id) in wanted]
        if not matching:
            return False
        self.show_local_fields_tab()
        return select_and_reveal_table_rows(self._table, matching)

    def revert_row_label(self, row_id: UUID, original_label: str) -> None:
        """Put ``original_label`` back into ``row_id``'s label cell and restore focus."""

        row_index = self._row_index_for_id(row_id)
        if row_index is None:
            return
        item = self._table.item(row_index, self._LABEL_COLUMN)
        if item is None:
            return
        self._rebuilding = True
        try:
            with QSignalBlocker(self._table):
                item.setText(original_label)
                item.setData(_ACCEPTED_LABEL_ROLE, original_label)
        finally:
            self._rebuilding = False
        focus_table_cell(self._table, row_index, self._LABEL_COLUMN, activate=True)

    def focus_after_removal(self, first_removed_row: int) -> None:
        """Keep keyboard focus on the table after rows were removed."""

        focus_table_after_removal(self._table, first_removed_row)

    def first_row_index_for_ids(self, row_ids: Sequence[UUID]) -> int:
        """Return the lowest table index among ``row_ids``, or ``0`` if none match."""

        wanted = set(row_ids)
        indices = [index for index, row in enumerate(self._rows) if row.row_id in wanted]
        return min(indices) if indices else 0

    # --- Table row construction ---------------------------------------------

    def _insert_display_row(self, row_index: int, row: MagneticFieldRowDisplay) -> None:
        self._table.insertRow(row_index)

        label_item = QTableWidgetItem(row.label)
        label_item.setFlags(label_item.flags() | Qt.ItemFlag.ItemIsEditable)
        label_item.setData(_ROW_ID_ROLE, row.row_id)
        label_item.setData(_ACCEPTED_LABEL_ROLE, row.label)
        label_item.setToolTip(row.label)
        self._table.setItem(row_index, self._LABEL_COLUMN, label_item)

        site_item = QTableWidgetItem(row.site_text)
        site_item.setFlags(site_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        site_item.setToolTip(row.site_tooltip)
        if row.stale:
            site_item.setForeground(muted_text_brush())
        self._table.setItem(row_index, self._SITE_COLUMN, site_item)

        structure_combo = self._make_asset_combo(
            row=row,
            row_index=row_index,
            control_name="Magnetic structure",
            options=self._magnetic_structures,
            current_id=row.magnetic_structure_id,
            none_label=CHOOSE_STRUCTURE_TEXT,
            manage_label=MANAGE_STRUCTURES_TEXT,
            is_sample=False,
        )
        self._table.setCellWidget(row_index, self._STRUCTURE_COLUMN, structure_combo)

        sample_combo = self._make_asset_combo(
            row=row,
            row_index=row_index,
            control_name="Sample",
            options=self._samples,
            current_id=row.sample_id,
            none_label=NO_SAMPLE_TEXT,
            manage_label=MANAGE_SAMPLES_TEXT,
            is_sample=True,
        )
        self._table.setCellWidget(row_index, self._SAMPLE_COLUMN, sample_combo)

        status_item = QTableWidgetItem(row.status)
        status_item.setFlags(status_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        status_item.setForeground(status_brush(row.status))
        status_item.setToolTip(row.status_reason or row.status.capitalize())
        self._table.setItem(row_index, self._STATUS_COLUMN, status_item)

        field_item = QTableWidgetItem(row.field_text)
        field_item.setFlags(field_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        field_item.setToolTip(
            row.field_tooltip
            or ("Double-click or click Open results to inspect." if row.has_result else "")
        )
        self._table.setItem(row_index, self._FIELD_COLUMN, field_item)

        configure_button = SelectionSnapshotPushButton(self._table)
        configure_button.propagates_to_selection = False
        configure_button.selection_snapshot_key = row.row_id
        style_workflow_configure_button(
            configure_button,
            configured=row.configured,
            locked=False,
            workflow_label="magnetic-field",
            noun="calculation row",
        )
        name_row_control(configure_button, "Configure parameters", row.label, row=row_index)
        configure_button.clicked.connect(
            guard_action(
                "configuring calculation parameters",
                lambda _checked=False, rid=row.row_id: self.configure_requested.emit((rid,)),
                parent=self,
            )
        )
        self._table.setCellWidget(row_index, self._PARAMETERS_COLUMN, configure_button)

        remove_button = SelectionSnapshotToolButton(self._table)
        remove_button.selection_snapshot_key = row.row_id
        remove_button.setObjectName("tableRowRemoveButton")
        remove_button.setText("✕")
        remove_button.setAutoRaise(True)
        remove_button.setToolTip("Remove this calculation row.")
        name_row_control(remove_button, "Remove", row.label, row=row_index)
        remove_button.clicked.connect(
            guard_action(
                "removing calculation rows",
                lambda _checked=False, btn=remove_button, rid=row.row_id: (
                    self._on_row_remove_clicked(btn, rid)
                ),
                parent=self,
            )
        )
        self._table.setCellWidget(row_index, self._REMOVE_COLUMN, remove_button)

    def _make_asset_combo(
        self,
        *,
        row: MagneticFieldRowDisplay,
        row_index: int,
        control_name: str,
        options: Sequence[tuple[UUID, str]],
        current_id: UUID | None,
        none_label: str,
        manage_label: str,
        is_sample: bool,
    ) -> SelectionSnapshotComboBox:
        combo = SelectionSnapshotComboBox(self._table)
        combo.selection_snapshot_key = row.row_id
        name_row_control(combo, control_name, row.label, row=row_index)
        self._populate_asset_combo(
            combo,
            options=options,
            current_id=current_id,
            none_label=none_label,
            manage_label=manage_label,
        )
        combo.activated.connect(
            lambda index, cb=combo, rid=row.row_id, sample=is_sample: self._on_asset_combo_changed(
                cb, rid, is_sample=sample, index=index
            )
        )
        return combo

    @staticmethod
    def _populate_asset_combo(
        combo: QComboBox,
        *,
        options: Sequence[tuple[UUID, str]],
        current_id: UUID | None,
        none_label: str,
        manage_label: str,
    ) -> None:
        with QSignalBlocker(combo):
            combo.clear()
            combo.addItem(none_label, ("none", None))
            selected_index = 0
            for asset_id, name in options:
                combo.addItem(name, ("asset", asset_id))
                if current_id is not None and asset_id == current_id:
                    selected_index = combo.count() - 1
            if current_id is not None and selected_index == 0:
                combo.addItem("Missing", ("asset", current_id))
                selected_index = combo.count() - 1
            combo.addItem(manage_label, ("manage", None))
            combo.setCurrentIndex(selected_index)
            combo.setToolTip(combo.currentText())

    # --- In-row interaction handlers ----------------------------------------

    def _snapshot_row_ids(self, snapshot_rows: Sequence[int]) -> list[UUID]:
        ids: list[UUID] = []
        for idx in snapshot_rows:
            rid = self.row_id_at(idx)
            if rid is not None:
                ids.append(rid)
        return ids

    def _on_asset_combo_changed(
        self,
        combo: SelectionSnapshotComboBox,
        row_id: UUID,
        *,
        is_sample: bool,
        index: int | None = None,
    ) -> None:
        if self._rebuilding:
            return
        data = combo.currentData() if index is None else combo.itemData(index)
        if not isinstance(data, tuple) or len(data) != 2:
            return
        mode, payload = data
        snapshot_keys = self._snapshot_row_ids(combo.selection_snapshot_rows)

        if mode == "manage":
            target_ids = resolve_target_keys(
                combo,
                clicked_key=row_id,
                snapshot_keys=snapshot_keys,
                eligibility=lambda _key: True,
                parent=self,
                action="Assign the chosen sample to"
                if is_sample
                else "Assign the chosen magnetic structure to",
            )
            if shiboken6.isValid(combo):
                combo.restore_pre_interaction_index()
            if not target_ids:
                return
            if is_sample:
                self.manage_samples_requested.emit(target_ids, True)
            else:
                self.manage_magnetic_structures_requested.emit(target_ids, True)
            return

        chosen_id = payload if mode == "asset" and isinstance(payload, UUID) else None
        candidate_ids = snapshot_keys if row_id in snapshot_keys else [row_id]
        if candidate_ids and all(
            (
                self._rows_by_id[rid].sample_id
                if is_sample
                else self._rows_by_id[rid].magnetic_structure_id
            )
            == chosen_id
            for rid in candidate_ids
            if rid in self._rows_by_id
        ):
            return
        action_verb = (
            ("Clear the sample on" if chosen_id is None else "Set this sample on")
            if is_sample
            else (
                "Clear the magnetic structure on"
                if chosen_id is None
                else "Set this magnetic structure on"
            )
        )
        target_ids = resolve_target_keys(
            combo,
            clicked_key=row_id,
            snapshot_keys=snapshot_keys,
            eligibility=lambda _key: True,
            parent=self,
            action=action_verb,
        )
        if not target_ids:
            if shiboken6.isValid(combo):
                combo.restore_pre_interaction_index()
            return
        if is_sample:
            self.sample_assigned.emit(target_ids, chosen_id)
        else:
            self.magnetic_structure_assigned.emit(target_ids, chosen_id)

    def _on_label_item_changed(self, item: QTableWidgetItem) -> None:
        if self._rebuilding or item.column() != self._LABEL_COLUMN:
            return
        row_id = item.data(_ROW_ID_ROLE)
        if not isinstance(row_id, UUID):
            return
        previous = str(item.data(_ACCEPTED_LABEL_ROLE) or "")
        new_text = item.text().strip()
        if new_text == previous:
            return
        run_guarded_action(
            "renaming calculation row",
            self.row_renamed.emit,
            row_id,
            new_text,
            parent=self,
        )

    def _on_cell_double_clicked(self, row_index: int, column: int) -> None:
        if column in (
            self._LABEL_COLUMN,
            self._STRUCTURE_COLUMN,
            self._SAMPLE_COLUMN,
            self._PARAMETERS_COLUMN,
            self._REMOVE_COLUMN,
        ):
            return
        row_id = self.row_id_at(row_index)
        if row_id is None:
            return
        row = self._rows_by_id.get(row_id)
        if row is not None and row.has_result:
            run_guarded_action(
                "opening field results",
                self.open_results_requested.emit,
                (row_id,),
                parent=self,
            )
        elif row is not None and row.has_error:
            run_guarded_action(
                "inspecting calculation failure",
                self.inspect_failure_requested.emit,
                row_id,
                parent=self,
            )

    def set_removal_detail_provider(self, provider: Callable[[Sequence[UUID]], str] | None) -> None:
        """Register a callback returning removal consequence details for ``row_ids``."""

        self._removal_detail_provider = provider

    def _confirm_single_remove(self, row_id: UUID) -> bool:
        row = self._rows_by_id.get(row_id)
        name = f"'{row.label}'" if row is not None and row.label else "this calculation row"
        if self._removal_detail_provider is not None:
            detail = self._removal_detail_provider((row_id,))
        else:
            detail = (
                "Stored magnetic-field results for this row will also be removed."
                if row is not None and row.has_result
                else ""
            )
        return workflow_table_utils.confirm_destructive(
            self,
            "Remove field calculation",
            f"Remove {name}?",
            detail=detail,
            accept_label="Remove",
        )

    def _removal_consequence(self, keys: tuple[UUID, ...]) -> str:
        if self._removal_detail_provider is not None:
            return self._removal_detail_provider(keys)
        with_results = sum(
            1 for key in keys if (row := self._rows_by_id.get(key)) is not None and row.has_result
        )
        if with_results <= 0:
            return ""
        return f"{plural(with_results, 'stored field result')} will also be removed."

    def _on_row_remove_clicked(self, button: SelectionSnapshotToolButton, row_id: UUID) -> None:
        snapshot_keys = self._snapshot_row_ids(button.selection_snapshot_rows)
        target_ids = resolve_target_keys(
            button,
            clicked_key=row_id,
            snapshot_keys=snapshot_keys,
            eligibility=lambda _key: True,
            parent=self,
            action="Remove",
            title="Remove field calculations",
            confirm_unprompted=lambda: self._confirm_single_remove(row_id),
            consequence=self._removal_consequence,
        )
        if target_ids:
            self.remove_requested.emit(target_ids, True)

    def _on_delete_shortcut(self) -> None:
        selected = self.selected_row_ids()
        if selected:
            self.remove_requested.emit(selected, False)

    # --- Context menu -------------------------------------------------------

    def _row_menu_actions(self) -> tuple[RowMenuAction, ...]:
        def _as_ids(keys: Sequence[object]) -> tuple[UUID, ...]:
            return tuple(key for key in keys if isinstance(key, UUID))

        def _calculable(keys: Sequence[object]) -> list[UUID]:
            return [
                rid
                for rid in _as_ids(keys)
                if (row := self._rows_by_id.get(rid)) is not None and row.can_calculate
            ]

        def _calculate_tooltip(keys: Sequence[object]) -> str:
            ids = _as_ids(keys)
            if not ids or _calculable(ids):
                return ""
            reasons = [
                row.status_reason
                for rid in ids
                if (row := self._rows_by_id.get(rid)) is not None and row.status_reason
            ]
            return reasons[0] if reasons else "Selected calculation rows are not ready to run."

        def _with_results(keys: Sequence[object]) -> list[UUID]:
            return [
                rid
                for rid in _as_ids(keys)
                if (row := self._rows_by_id.get(rid)) is not None and row.has_result
            ]

        def _single_row(keys: Sequence[object]) -> MagneticFieldRowDisplay | None:
            ids = _as_ids(keys)
            return self._rows_by_id.get(ids[0]) if len(ids) == 1 else None

        return (
            RowMenuAction(
                "Calculate",
                lambda keys: bool(_calculable(keys)),
                lambda keys: self.calculate_requested.emit(tuple(_calculable(keys))),
                tooltip_for=_calculate_tooltip,
            ),
            RowMenuAction(
                "Open results",
                lambda keys: bool(_with_results(keys)),
                lambda keys: self.open_results_requested.emit(tuple(_with_results(keys))),
                tooltip_for=lambda keys: (
                    "" if _with_results(keys) else "Calculate this row first to view results."
                ),
            ),
            RowMenuAction(
                "Configure…",
                lambda keys: bool(_as_ids(keys)),
                lambda keys: self.configure_requested.emit(_as_ids(keys)),
            ),
            RowMenuAction(
                "Duplicate",
                lambda keys: len(_as_ids(keys)) == 1,
                lambda keys: self.duplicate_requested.emit(_as_ids(keys)[0]),
                tooltip_for=lambda keys: (
                    "" if len(_as_ids(keys)) == 1 else "Select a single row to duplicate."
                ),
            ),
            RowMenuAction(
                "Dipolar tensor…",
                lambda keys: (row := _single_row(keys)) is not None and row.can_open_analysis,
                lambda keys: self.dipolar_tensor_requested.emit(_as_ids(keys)[0]),
                separator_before=True,
                tooltip_for=lambda keys: (
                    ""
                    if (row := _single_row(keys)) is not None and row.can_open_analysis
                    else "Select a single row with a valid muon site."
                ),
            ),
            RowMenuAction(
                "Nuclear widths…",
                lambda keys: (row := _single_row(keys)) is not None and row.can_open_analysis,
                lambda keys: self.nuclear_widths_requested.emit(_as_ids(keys)[0]),
                tooltip_for=lambda keys: (
                    ""
                    if (row := _single_row(keys)) is not None and row.can_open_analysis
                    else "Select a single row with a valid muon site."
                ),
            ),
            RowMenuAction(
                "Inspect failure",
                lambda keys: (row := _single_row(keys)) is not None and row.has_error,
                lambda keys: self.inspect_failure_requested.emit(_as_ids(keys)[0]),
                tooltip_for=lambda keys: (
                    ""
                    if (row := _single_row(keys)) is not None and row.has_error
                    else "Select a failed row to inspect its error."
                ),
            ),
            RowMenuAction(
                REMOVE_ACTION_TEXT,
                lambda keys: bool(_as_ids(keys)),
                lambda keys: self.remove_requested.emit(_as_ids(keys), False),
                separator_before=True,
            ),
        )

    # --- Action bar & run bar state -----------------------------------------

    def _row_index_for_id(self, row_id: UUID) -> int | None:
        for index, row in enumerate(self._rows):
            if row.row_id == row_id:
                return index
        return None

    def _refresh_action_states(self) -> None:
        selected_ids = self.selected_row_ids()
        selected_rows = [self._rows_by_id[rid] for rid in selected_ids if rid in self._rows_by_id]
        selected_count = len(selected_rows)

        self._magnetic_structures_button.setEnabled(self._has_host)
        self._samples_button.setEnabled(self._has_host)
        self._add_sites_button.setEnabled(self._has_host)
        self._add_manual_site_button.setEnabled(self._has_host)

        if selected_count:
            self._selection_count_label.setText(f"{selected_count} selected")
        else:
            self._selection_count_label.setText("")

        self._remove_selected_button.setEnabled(selected_count > 0)
        self._batch_configure_button.setEnabled(selected_count > 0)

        selected_with_results = [row for row in selected_rows if row.has_result]
        self._open_results_button.setEnabled(bool(selected_with_results))
        self._open_results_button.setToolTip(
            "Open the non-modal field results window for the selected calculation."
            if selected_with_results
            else "Select a calculation row with calculated field results."
        )

        polarisation_pool = selected_rows if selected_rows else self._rows
        polarisation_ready = [
            row
            for row in polarisation_pool
            if row.has_result and row.status == MagneticFieldRowStatus.COMPLETED.value
        ]
        has_stale_results = any(row.has_result for row in polarisation_pool)
        self._polarisation_button.setEnabled(bool(polarisation_ready))
        self._polarisation_button.setToolTip(
            "Simulate muon-spin polarisation from the selected completed field calculations."
            if selected_rows and polarisation_ready
            else (
                "Simulate muon-spin polarisation from all completed field calculations."
                if polarisation_ready
                else (
                    "Recalculate out-of-date field calculations before simulating polarisation."
                    if has_stale_results
                    else "Complete at least one field calculation before simulating polarisation."
                )
            )
        )

        if selected_rows:
            self._calculate_button.setText(CALCULATE_SELECTED_TEXT)
            calculable = [row for row in selected_rows if row.can_calculate]
            self._calculate_button.setEnabled(bool(calculable))
            if calculable:
                self._calculate_button.setToolTip(
                    f"Calculate local magnetic fields for {plural(len(calculable), 'selected row')}."
                )
            else:
                reason = next((row.status_reason for row in selected_rows if row.status_reason), "")
                self._calculate_button.setToolTip(
                    reason or "Selected calculation rows are not ready to run."
                )
        else:
            self._calculate_button.setText(CALCULATE_ALL_TEXT)
            calculable = [row for row in self._rows if row.can_calculate]
            self._calculate_button.setEnabled(bool(calculable))
            if calculable:
                self._calculate_button.setToolTip(
                    f"Calculate local magnetic fields for all {plural(len(calculable), 'ready row')}."
                )
            elif not self._rows:
                self._calculate_button.setToolTip(
                    "Add a muon site and assign a magnetic structure to calculate."
                )
            else:
                reason = next((row.status_reason for row in self._rows if row.status_reason), "")
                self._calculate_button.setToolTip(reason or "No calculation rows are ready to run.")

    def _emit_open_results(self) -> None:
        ids = tuple(
            rid
            for rid in self.selected_row_ids()
            if (row := self._rows_by_id.get(rid)) is not None and row.has_result
        )
        if ids:
            self.open_results_requested.emit(ids)

    def _emit_open_polarisation(self) -> None:
        self.open_polarisation_requested.emit(self.selected_row_ids())

    def _emit_remove_selected(self) -> None:
        ids = self.selected_row_ids()
        if ids:
            self.remove_requested.emit(ids, False)

    def _emit_batch_configure(self) -> None:
        ids = self.selected_row_ids()
        if ids:
            self.configure_requested.emit(ids)

    def _emit_calculate(self) -> None:
        selected = self.selected_row_ids()
        if selected:
            calculable = tuple(
                rid
                for rid in selected
                if (row := self._rows_by_id.get(rid)) is not None and row.can_calculate
            )
            if calculable:
                self.calculate_requested.emit(calculable)
        else:
            calculable = tuple(row.row_id for row in self._rows if row.can_calculate)
            if calculable:
                self.calculate_requested.emit(calculable)


__all__ = [
    "CALCULATE_ALL_TEXT",
    "CALCULATE_SELECTED_TEXT",
    "CHOOSE_STRUCTURE_TEXT",
    "EMPTY_ROWS_TEXT",
    "FIELD_CALCULATION_COLUMNS",
    "LOCAL_FIELDS_TAB_KEY",
    "MANAGE_SAMPLES_TEXT",
    "MANAGE_STRUCTURES_TEXT",
    "MagneticFieldRowDisplay",
    "MagneticFieldWidget",
    "NO_SAMPLE_TEXT",
    "POLARISATION_TAB_KEY",
]
