"""Hyperfine Coupling workflow surface."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QPushButton, QWidget

from mufinder.app.workflow_row_widget import RelaxedSiteSourceTableWidget
from mufinder.app.workflow_table_utils import NO_VALUE_TEXT, marked_result_value
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.workflows import stage_spec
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
    #: Whether the row has a backing CASTEP job (``False`` for standalone results).
    has_job: bool | None = None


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

        self._build_unified_jobs_layout(
            title=stage_spec(WorkflowStage.HYPERFINE_COUPLING).title,
            subtitle=(
                "Compute the Fermi-contact field and hyperfine tensor of relaxed muon sites "
                "with CASTEP magres."
            ),
            jobs_group_title="Hyperfine jobs",
            columns=HYPERFINE_COLUMNS,
            number_columns=(3, 4),
            primary_action_factory=self._make_use_in_magnetic_fields_button,
        )

    def _make_use_in_magnetic_fields_button(self, parent: QWidget) -> QPushButton:
        button = QPushButton(USE_IN_MAGNETIC_FIELDS_TEXT, parent)
        button.clicked.connect(self._emit_use_in_magnetic_fields)
        self._use_in_magnetic_fields_button = button
        return button

    def source_row_values(self, row: HyperfineSourceRow) -> tuple[str, ...]:
        return (
            row.label,
            row.charge_state,
            row.status,
            marked_result_value(row.isotropic, row.warnings),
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


def _hyperfine_row_tooltip(row: HyperfineSourceRow) -> str:
    """Return what a row's cells show on hover: stale reason, warnings, notes and source job."""

    lines = [row.status] if row.stale else []
    lines.extend(f"{WARNING_MARK} {warning}" for warning in row.warnings)
    lines.extend(row.notes)
    if row.source_job:
        lines.append(f"Source job: {row.source_job}")
    return "\n".join(lines)
