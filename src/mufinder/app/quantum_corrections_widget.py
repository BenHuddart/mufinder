"""Quantum Corrections workflow surface."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import QPushButton, QWidget

from mufinder.app.theme import current_palette
from mufinder.app.workflow_row_widget import RelaxedSiteSourceTableWidget
from mufinder.app.workflow_table_utils import NO_VALUE_TEXT, marked_result_value
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.workflows import stage_spec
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
        "Mode",
        "Phonon scope: Full cell displaces every ion; Muon only holds host ions fixed "
        "(3 displacements)",
    ),
    (
        "Status",
        "Status of the row's current job; edited when its parameters or source geometry "
        "changed since its result",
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
    (
        "w1",
        "Mode-mixing witness: 0 when the muon's motion stays in its three modes, down to −3 "
        "(– for Muon only runs)",
    ),
    (
        "Hessian",
        "Transition-state saddle-point curvature verdict at Γ (Morse index, scope and "
        "stationarity check)",
    ),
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
    mode: str = "Full cell"
    hessian: str = ""
    hessian_warning: bool = False
    is_transition_state: bool = False


class QuantumCorrectionsWidget(RelaxedSiteSourceTableWidget):
    """Unified Convergence/Relaxation-style table for Quantum Corrections jobs and results."""

    configure_requested = Signal(object)
    submit_local_requested = Signal(list)
    submit_cluster_requested = Signal(list)
    cancel_requested = Signal(object)
    inspect_failed_requested = Signal(object)
    analysis_requested = Signal(str)

    _SOURCE_STATUS_COLUMN = 3
    _HESSIAN_COLUMN = 9
    _SOURCE_CONFIGURE_COLUMN = 11
    _SOURCE_REMOVE_COLUMN = 12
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

        self._build_unified_jobs_layout(
            title=stage_spec(WorkflowStage.QUANTUM_CORRECTIONS).title,
            subtitle=(
                "Compute Gamma-point muon zero-point energies, widths, and host-mode coupling "
                "with CASTEP phonons."
            ),
            jobs_group_title="Phonon Jobs",
            columns=SITE_COLUMNS,
            number_columns=(4, 5, 6, 8, 10),
            primary_action_factory=self._make_open_analysis_button,
        )

    def _make_open_analysis_button(self, parent: QWidget) -> QPushButton:
        button = QPushButton("Open analysis", parent)
        button.clicked.connect(self._emit_open_analysis)
        self._open_analysis_button = button
        return button

    def _set_source_rows(self, rows: Sequence[QuantumSourceRow]) -> None:
        show_hessian = any(row.is_transition_state or bool(row.hessian) for row in rows)
        self._sources_table.setColumnHidden(self._HESSIAN_COLUMN, not show_hessian)
        super()._set_source_rows(rows)

    def source_row_values(self, row: QuantumSourceRow) -> tuple[str, ...]:
        zpe = marked_result_value(row.zpe, row.warnings)
        return (
            row.label,
            row.charge_state,
            row.mode,
            row.status,
            row.relative_energy,
            f"{zpe} ({row.zpe_mark})" if row.zpe_mark else zpe,
            marked_result_value(row.corrected_energy, row.warnings),
            row.widths,
            row.witness,
            row.hessian or NO_VALUE_TEXT,
            row.num_farms_display,
        )

    def create_source_row_cells(self, row_index: int, row: QuantumSourceRow) -> None:
        super().create_source_row_cells(row_index, row)
        tooltip = _row_tooltip(row)
        for column in range(self._sources_table.columnCount()):
            item = self._sources_table.item(row_index, column)
            if item is not None:
                item.setToolTip(tooltip)

    def _reapply_source_status_colors(self) -> None:
        super()._reapply_source_status_colors()
        table = getattr(self, "_sources_table", None)
        if table is None:
            return
        palette = current_palette()
        warning_brush = QBrush(QColor(palette.warning))
        success_brush = QBrush(QColor(palette.success))
        with QSignalBlocker(table):
            for row_index, row in enumerate(getattr(self, "_source_rows", ())):
                if row.stale or not row.hessian or row.hessian == NO_VALUE_TEXT:
                    continue
                item = table.item(row_index, self._HESSIAN_COLUMN)
                if item is not None:
                    item.setForeground(warning_brush if row.hessian_warning else success_brush)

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
    if row.mode:
        lines.append(f"Mode: {row.mode}")
    if row.hessian and row.hessian != NO_VALUE_TEXT:
        lines.append(f"Hessian: {row.hessian}")
    if row.displacements:
        lines.append(f"Displacements: {row.displacements}")
    if row.source_job:
        lines.append(f"Source job: {row.source_job}")
    if row.muon_modes:
        lines.append(f"Muon modes (cm⁻¹): {row.muon_modes}")
    return "\n".join(lines)
