"""Quantum Corrections workflow surface."""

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
from mufinder.app.workflow_row_widget import RelaxedSiteSourceTableWidget
from mufinder.app.workflow_table_utils import (
    NO_VALUE_TEXT,
    REMOVE_SELECTED_TEXT,
    SelectionFeedback,
    apply_padded_table_rows,
    create_workflow_table,
    distribute_spare_column_width,
    marked_result_value,
)
from mufinder.services.quantum_results import WARNING_MARK

#: What a read-only orphan row's tooltip adds below its warnings and notes.
ORPHAN_ROW_NOTE = (
    "No eligible site stands behind this result, so it is kept but not ranked (read-only)."
)

#: Unified Phonon Jobs table column headers and one-line tooltips, in column order.
SITE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("Site", "The site's name, as the Site catalogue gives it; rename it there"),
    ("Charge", "Charge state of the source relaxation: positive muon or muonium"),
    (
        "Status",
        "Status of the row's current job; edited when its parameters changed since its result",
    ),
    (
        "ΔE (eV)",
        "Relaxed total energy relative to the lowest eligible site with the same charge state "
        "and cell",
    ),
    ("ZPE (eV)", "Muon zero-point energy, ½ħω summed over the three muon-dominated Γ modes"),
    (
        "Δ(E + ZPE) (eV)",
        "Relaxed energy plus muon ZPE, relative to the lowest such sum among sites with a "
        "current result and no non-positive muon mode in the same charge state and cell "
        "(shown once at least two comparable sites have current results; flagged sites count "
        "and set the zero only if every ranked site is flagged)",
    ),
    ("Widths (Å)", "Zero-point width of the muon along each of its three modes"),
    ("w1", "Mode-mixing witness: 0 when the muon's motion stays in its three modes, down to −3"),
    ("Farms", "Task farms the phonon job runs with"),
    (
        "Parameters",
        "Configure the row; locked while its job is queued or running. Changing a completed "
        "row's parameters replaces its result when it runs again.",
    ),
    ("", "Remove this site and any phonon job it has from Quantum Corrections"),
)


@dataclass(frozen=True, slots=True)
class QuantumSourceRow:
    """One site in the Quantum Corrections table: its job and, once complete, its result.

    Every field is display text built by the controller. ``zpe``,
    ``corrected_energy``, ``widths`` and ``witness`` are the result's columns;
    ``muon_modes`` lists the three selected Γ-mode frequencies for the row tooltip;
    ``result_id`` names the result ``Open analysis`` opens, empty without one;
    ``warnings`` are those stored with that result. ``zpe_mark`` says when the ZPE may
    not belong to the site's current geometry (``earlier`` or ``unconfirmed``), and
    ``notes`` are further lines for the row tooltip. ``stale`` marks a chosen site that
    went stale before it ran (greyed, ``status`` says why); ``read_only`` marks a
    completed result whose source relaxation is no longer eligible (kept visible,
    openable and removable, while its Parameters control is disabled); ``removable``
    marks rows that can be removed; ``leaves_catalogue`` whether removing the row takes
    its site out of the Site catalogue; ``has_job`` whether a backing CASTEP job exists
    (``False`` for standalone results).
    """

    key: str
    label: str
    charge_state: str
    relative_energy: str
    displacements: str
    source_job: str
    num_farms_display: str
    status: str
    zpe: str = NO_VALUE_TEXT
    corrected_energy: str = NO_VALUE_TEXT
    widths: str = NO_VALUE_TEXT
    witness: str = NO_VALUE_TEXT
    muon_modes: str = ""
    result_id: str = ""
    warnings: tuple[str, ...] = ()
    zpe_mark: str = ""
    notes: tuple[str, ...] = ()
    configured: bool = False
    stale: bool = False
    read_only: bool = False
    removable: bool = True
    leaves_catalogue: bool = False
    has_job: bool | None = None


class QuantumCorrectionsWidget(RelaxedSiteSourceTableWidget):
    """Unified Convergence/Relaxation-style table for Quantum Corrections jobs and results."""

    configure_requested = Signal(object)
    submit_local_requested = Signal(list)
    submit_cluster_requested = Signal(list)
    cancel_requested = Signal(object)
    inspect_failed_requested = Signal(object)
    analysis_requested = Signal(str)

    _SOURCE_STATUS_COLUMN = 2
    _SOURCE_CONFIGURE_COLUMN = 9
    _SOURCE_REMOVE_COLUMN = 10
    _ALLOWS_JOB_REMOVAL = True
    _SOURCE_WORKFLOW_LABEL = "Quantum Corrections"
    _CONFIGURE_SIGNAL = "configure_requested"
    _SUBMIT_LOCAL_SIGNAL = "submit_local_requested"
    _SUBMIT_CLUSTER_SIGNAL = "submit_cluster_requested"
    _PAGE_TITLE = "Quantum Corrections"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("Quantum Corrections workflow")
        self._source_rows: list[QuantumSourceRow]

        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(form_spacing())

        title = QLabel("Quantum Corrections")
        style_section_title(title)
        layout.addWidget(title)
        subtitle = QLabel(
            "Compute Gamma-point muon zero-point energies, widths, and host-mode coupling "
            "with CASTEP phonons."
        )
        subtitle.setWordWrap(True)
        style_section_subtitle(subtitle)
        layout.addWidget(subtitle)

        sources_group = QGroupBox("Phonon Jobs")
        sources_layout = QVBoxLayout(sources_group)
        sources_layout.setContentsMargins(card_margins())
        sources_layout.setSpacing(form_spacing())

        self._sources_table = create_workflow_table(
            tuple(header for header, _tip in SITE_COLUMNS),
            default_resize_mode=QHeaderView.ResizeMode.ResizeToContents,
            stretch_last_section=False,
            accessible_name="Phonon Jobs",
        )
        apply_padded_table_rows(self._sources_table)
        header = self._sources_table.horizontalHeader()
        header.setSectionResizeMode(self._SOURCE_REMOVE_COLUMN, QHeaderView.ResizeMode.Fixed)
        self._sources_table.setColumnWidth(self._SOURCE_REMOVE_COLUMN, 34)
        for column, (_title, tooltip) in enumerate(SITE_COLUMNS):
            header_item = self._sources_table.horizontalHeaderItem(column)
            if header_item is not None and tooltip:
                header_item.setToolTip(tooltip)
        distribute_spare_column_width(self._sources_table, {0: 2, 6: 2})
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
        self._open_analysis_button = QPushButton("Open analysis", sources_group)
        self._open_analysis_button.clicked.connect(self._emit_open_analysis)
        actions.addWidget(self._open_analysis_button)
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

    def source_row_values(self, row: QuantumSourceRow) -> tuple[str, ...]:
        zpe = marked_result_value(row.zpe, row.warnings)
        return (
            row.label,
            row.charge_state,
            row.status,
            row.relative_energy,
            f"{zpe} ({row.zpe_mark})" if row.zpe_mark else zpe,
            marked_result_value(row.corrected_energy, row.warnings),
            row.widths,
            row.witness,
            row.num_farms_display,
        )

    def create_source_row_cells(self, row_index: int, row: QuantumSourceRow) -> None:
        super().create_source_row_cells(row_index, row)
        tooltip = _row_tooltip(row)
        for column in range(self._sources_table.columnCount()):
            item = self._sources_table.item(row_index, column)
            if item is not None:
                item.setToolTip(tooltip)

    def refresh_source_actions(self, selected_rows: Sequence[QuantumSourceRow]) -> None:
        super().refresh_source_actions(selected_rows)
        chosen = selected_rows[0] if len(selected_rows) == 1 else None
        enabled = bool(chosen and chosen.result_id)
        self._open_analysis_button.setEnabled(enabled)
        self._open_analysis_button.setToolTip(
            "Open the phonon modes and coupling of the selected site."
            if enabled
            else "Select one completed result."
        )

    def _emit_open_analysis(self) -> None:
        selected = self._selected_source_rows()
        if len(selected) == 1 and selected[0].result_id:
            self.analysis_requested.emit(selected[0].result_id)


def _row_tooltip(row: QuantumSourceRow) -> str:
    """Return what a row's cells show on hover: what the table has no column for."""

    lines = [row.status] if row.stale else []
    lines.extend(f"{WARNING_MARK} {warning}" for warning in row.warnings)
    lines.extend(row.notes)
    if (row.read_only or not row.key) and not any(
        "No eligible site stands behind this result" in note for note in row.notes
    ):
        lines.append(ORPHAN_ROW_NOTE)
    if row.displacements:
        lines.append(f"Displacements: {row.displacements}")
    if row.source_job:
        lines.append(f"Source job: {row.source_job}")
    if row.muon_modes:
        lines.append(f"Muon modes (cm⁻¹): {row.muon_modes}")
    return "\n".join(lines)
