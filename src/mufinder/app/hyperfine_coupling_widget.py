"""Hyperfine Coupling workflow surface."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.action_errors import guard_action
from mufinder.app.theme import (
    card_margins,
    form_spacing,
    page_margins,
    style_hint_text,
    style_section_subtitle,
    style_section_title,
)
from mufinder.app.workflow_row_widget import RelaxedSiteSourceTableWidget, _PaddedCellDelegate
from mufinder.app.workflow_table_utils import (
    NO_VALUE_TEXT,
    REMOVE_SELECTED_TEXT,
    SelectionFeedback,
    create_workflow_table,
    distribute_spare_column_width,
)
from mufinder.services.quantum_results import WARNING_MARK

USE_IN_MAGNETIC_FIELDS_TEXT = "Use in Magnetic Fields"

#: Unified Hyperfine Jobs table column headers and tooltips, in column order.
HYPERFINE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("Site", "The site's name, as the Site catalogue gives it; rename it there"),
    ("Charge", "Charge state of the source relaxation: positive muon or muonium"),
    (
        "Status",
        "Status of the row's magres job; edited when its parameters changed since its result.",
    ),
    (
        "A_iso (MHz)",
        "Isotropic (Fermi-contact) muon hyperfine coupling from CASTEP's PAW-reconstructed "
        "spin density, in the physical sign convention",
    ),
    ("B_c (T)", "Contact field at the muon, A_iso / (g_e γ_μ/2π)"),
    (
        "Dipolar (MHz)",
        "Principal values of the anisotropic (dipolar) part of the tensor, ascending",
    ),
    (
        "Parameters",
        "Configure the row; locked while its job is queued or running. Changing a completed "
        "row's parameters replaces its result when it runs again.",
    ),
    ("", "Remove this site and any magres job it has from Hyperfine Coupling"),
)


@dataclass(frozen=True, slots=True)
class HyperfineSourceRow:
    """One site in the Hyperfine Coupling table: its job and, once complete, its result.

    Every display field is formatted text built by the controller. Pre-completion
    result cells hold ``NO_VALUE_TEXT`` (``–``). ``result_id`` names the completed
    result handed to Magnetic Fields; ``handoff_reason`` is empty when the result
    can be handed over and otherwise says why not. ``warnings`` mark the row with
    ``⚠`` and appear in the row tooltip alongside ``notes`` and ``source_job``.
    ``read_only`` marks a completed result whose source relaxation is no longer
    eligible: it stays visible, usable in Magnetic Fields (when it has contact-shell
    moments) and removable, while its Parameters control is disabled.
    """

    key: str
    label: str
    charge_state: str
    source_job: str
    status: str
    isotropic: str = NO_VALUE_TEXT
    contact_field: str = NO_VALUE_TEXT
    dipolar: str = NO_VALUE_TEXT
    result_id: str = ""
    handoff_reason: str = ""
    warnings: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    configured: bool = False
    #: A chosen site that went stale before it ran: greyed, ``status`` says why.
    stale: bool = False
    #: A completed result whose source relaxation is no longer eligible.
    read_only: bool = False
    #: Every row on Hyperfine Coupling can be removed (unsubmitted or with a job).
    removable: bool = True
    #: Whether removing the row takes its site out of the Site catalogue.
    leaves_catalogue: bool = False


class HyperfineCouplingWidget(RelaxedSiteSourceTableWidget):
    """Unified Convergence/Relaxation-style table for Hyperfine Coupling jobs and results."""

    configure_requested = Signal(object)
    submit_local_requested = Signal(list)
    submit_cluster_requested = Signal(list)
    cancel_requested = Signal(object)
    inspect_failed_requested = Signal(object)
    use_in_magnetic_fields_requested = Signal(str)

    _SOURCE_STATUS_COLUMN = 2
    _SOURCE_CONFIGURE_COLUMN = 6
    _SOURCE_REMOVE_COLUMN = 7
    _ALLOWS_JOB_REMOVAL = True
    _SOURCE_WORKFLOW_LABEL = "Hyperfine Coupling"
    _CONFIGURE_SIGNAL = "configure_requested"
    _SUBMIT_LOCAL_SIGNAL = "submit_local_requested"
    _SUBMIT_CLUSTER_SIGNAL = "submit_cluster_requested"
    _PAGE_TITLE = "Hyperfine Coupling"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("Hyperfine Coupling workflow")
        self._source_rows: list[HyperfineSourceRow]

        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(form_spacing())

        title = QLabel("Hyperfine Coupling")
        style_section_title(title)
        layout.addWidget(title)
        subtitle = QLabel(
            "Compute the Fermi-contact field and hyperfine tensor of relaxed muon sites "
            "with CASTEP magres."
        )
        subtitle.setWordWrap(True)
        style_section_subtitle(subtitle)
        layout.addWidget(subtitle)

        sources_group = QGroupBox("Hyperfine Jobs")
        sources_layout = QVBoxLayout(sources_group)
        sources_layout.setContentsMargins(card_margins())
        sources_layout.setSpacing(form_spacing())

        self._sources_table = create_workflow_table(
            tuple(header for header, _tip in HYPERFINE_COLUMNS),
            default_resize_mode=QHeaderView.ResizeMode.ResizeToContents,
            stretch_last_section=False,
            accessible_name="Hyperfine Jobs",
        )
        self._sources_table.setItemDelegate(_PaddedCellDelegate(self._sources_table))
        self._sources_table.verticalHeader().setDefaultSectionSize(32)
        header = self._sources_table.horizontalHeader()
        header.setSectionResizeMode(self._SOURCE_REMOVE_COLUMN, QHeaderView.ResizeMode.Fixed)
        self._sources_table.setColumnWidth(self._SOURCE_REMOVE_COLUMN, 34)
        for column, (_title, tooltip) in enumerate(HYPERFINE_COLUMNS):
            header_item = self._sources_table.horizontalHeaderItem(column)
            if header_item is not None and tooltip:
                header_item.setToolTip(tooltip)
        distribute_spare_column_width(self._sources_table, {0: 2, 5: 2})
        self._sources_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._sources_table.itemSelectionChanged.connect(self._update_actions)
        self._sources_table.setToolTip(
            "Right-click selected rows to run, cancel, inspect, configure, or remove them."
        )
        sources_layout.addWidget(self._sources_table, 1)
        sources_layout.addWidget(self._make_empty_sites_label(sources_group), 1)

        actions = QHBoxLayout()
        actions.setSpacing(form_spacing())
        actions.addWidget(self._make_add_sites_button(sources_group))
        self._use_in_magnetic_fields_button = QPushButton(
            USE_IN_MAGNETIC_FIELDS_TEXT, sources_group
        )
        self._use_in_magnetic_fields_button.clicked.connect(self._emit_use_in_magnetic_fields)
        actions.addWidget(self._use_in_magnetic_fields_button)
        actions.addStretch(1)
        self._selection_count_label = QLabel("", sources_group)
        style_hint_text(self._selection_count_label)
        actions.addWidget(self._selection_count_label)
        self._remove_selected_button = QPushButton(REMOVE_SELECTED_TEXT, sources_group)
        self._remove_selected_button.clicked.connect(
            guard_action("removing sites", self._remove_selected_sources, parent=self)
        )
        actions.addWidget(self._remove_selected_button)
        self._batch_configure_button = QPushButton("Configure selected parameters…", sources_group)
        self._batch_configure_button.clicked.connect(self._emit_batch_configure)
        actions.addWidget(self._batch_configure_button)
        sources_layout.addLayout(actions)
        layout.addWidget(sources_group, 1)

        run_group = QGroupBox("Run Jobs")
        run_layout = QVBoxLayout(run_group)
        run_layout.setContentsMargins(card_margins())
        run_row = QHBoxLayout()
        run_row.setSpacing(form_spacing())
        run_row.addStretch(1)
        self._submit_local_button = QPushButton(run_group)
        self._submit_cluster_button = QPushButton(run_group)
        self._submit_local_button.clicked.connect(self._emit_submit_local)
        self._submit_cluster_button.clicked.connect(self._emit_submit_cluster)
        run_row.addWidget(self._submit_local_button)
        run_row.addWidget(self._submit_cluster_button)
        run_layout.addLayout(run_row)
        layout.addWidget(run_group)

        self._bind_source_row_menu(extra_actions=(self._remove_action(),))
        self._bind_remove_keys()
        self._sources_feedback = SelectionFeedback(
            self._sources_table,
            count_label=self._selection_count_label,
            run_local_button=self._submit_local_button,
            run_cluster_button=self._submit_cluster_button,
            status_for_row=self._source_row_status,
            selection_buttons=(self._remove_selected_button,),
        )
        self.set_sources([])

    def source_row_values(self, row: HyperfineSourceRow) -> tuple[str, ...]:
        return (
            row.label,
            row.charge_state,
            row.status,
            _marked_value(row.isotropic, row),
            row.contact_field,
            row.dipolar,
        )

    def create_source_row_cells(self, row_index: int, row: HyperfineSourceRow) -> None:
        super().create_source_row_cells(row_index, row)
        tooltip = _hyperfine_row_tooltip(row)
        for column in range(self._sources_table.columnCount()):
            item = self._sources_table.item(row_index, column)
            if item is not None:
                item.setToolTip(tooltip)

    def refresh_source_actions(self, selected_rows: Sequence[HyperfineSourceRow]) -> None:
        super().refresh_source_actions(selected_rows)
        row = selected_rows[0] if len(selected_rows) == 1 else None
        if row is None or not row.result_id:
            reason = "Select one completed result."
        else:
            reason = row.handoff_reason
        self._use_in_magnetic_fields_button.setEnabled(not reason)
        self._use_in_magnetic_fields_button.setToolTip(
            reason
            or "Fill the Hyperfine coupling of every Magnetic Fields form showing this site, "
            "using that form's contact shell."
        )

    def _emit_use_in_magnetic_fields(self) -> None:
        selected = self._selected_source_rows()
        if len(selected) == 1 and selected[0].result_id and not selected[0].handoff_reason:
            self.use_in_magnetic_fields_requested.emit(selected[0].result_id)


def _marked_value(text: str, row: HyperfineSourceRow) -> str:
    """Return a result cell's text, marked with ``⚠`` when the row carries a warning."""

    return f"{text} {WARNING_MARK}" if row.warnings and text != NO_VALUE_TEXT else text


def _hyperfine_row_tooltip(row: HyperfineSourceRow) -> str:
    """Return what a row's cells show on hover: stale reason, warnings, notes and source job."""

    lines = [row.status] if row.stale else []
    lines.extend(f"{WARNING_MARK} {warning}" for warning in row.warnings)
    lines.extend(row.notes)
    if row.source_job:
        lines.append(f"Source job: {row.source_job}")
    return "\n".join(lines)
