"""Quantum Corrections workflow surface: three numbered steps above one table of sites."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.theme import form_spacing, page_margins, style_section_title
from mufinder.app.workflow_row_widget import RelaxedSiteSourceTableWidget
from mufinder.app.workflow_steps import WorkflowSteps
from mufinder.app.workflow_submission import (
    CONFIGURABLE_WORKFLOW_ROW_STATUSES,
    EDITED_ROW_STATUS,
)
from mufinder.app.workflow_table_utils import (
    SelectionFeedback,
    create_workflow_table,
    marked_result_value,
    set_header_tooltips,
)
from mufinder.services.quantum_results import WARNING_MARK

#: What a cell shows for a site without the number.
NO_VALUE_TEXT = "–"

#: The table's column headers and one-line tooltips, in column order.
SITE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("Site", "The site's name, as the Site catalogue gives it; rename it there"),
    ("Charge", "Charge state of the source relaxation: positive muon or muonium"),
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
        "Status",
        "Status of the row's current job; edited when its parameters changed since its result",
    ),
)


@dataclass(frozen=True, slots=True)
class QuantumSourceRow:
    """One site in the Quantum Corrections table: its job and, once complete, its result.

    Every field is display text built by the controller. ``zpe``,
    ``corrected_energy``, ``widths`` and ``witness`` are the result's columns;
    ``muon_modes`` lists the three selected Γ-mode frequencies for the row tooltip;
    ``result_id`` names the result ``Open Analysis`` opens, empty without one;
    ``warnings`` are those stored with that result. ``zpe_mark`` says when the ZPE may
    not belong to the site's current geometry (``earlier`` or ``unconfirmed``), and
    ``notes`` are further lines for the row tooltip. ``stale`` marks a chosen site that
    went stale before it ran (greyed, ``status`` says why); ``removable`` a chosen site
    that has not run, which ``Remove`` takes off the page; ``leaves_catalogue`` whether
    removing it takes its site out of the Site catalogue.

    An empty ``key`` marks a result with no eligible site: a read-only row
    that no job action reaches and only ``Open Analysis`` acts on.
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
    stale: bool = False
    removable: bool = False
    leaves_catalogue: bool = False


class QuantumCorrectionsWidget(RelaxedSiteSourceTableWidget):
    """The flow as three steps (Sites, Run, Results) above one table of sites.

    The table, its targeting, ``Add sites…``, the removal of a chosen site and
    the row menu come from :class:`RelaxedSiteSourceTableWidget`; this widget
    adds the steps and the result columns.
    """

    configure_requested = Signal(object)
    submit_local_requested = Signal(list)
    submit_cluster_requested = Signal(list)
    cancel_requested = Signal(object)
    inspect_failed_requested = Signal(object)
    analysis_requested = Signal(str)
    open_energy_barriers_requested = Signal()

    _SOURCE_STATUS_COLUMN = 8
    _SOURCE_CONFIGURE_COLUMN = None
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

        steps = WorkflowSteps(self)

        sites_step = steps.add_step("Sites")
        self._source_label = sites_step.status
        sites_step.actions.addWidget(self._make_add_sites_button(self))
        sites_step.actions.addStretch(1)

        run_step = steps.add_step("Run")
        self._run_status_label = run_step.status
        self._batch_configure_button = QPushButton("Configure…")
        self._batch_configure_button.setToolTip(
            "Configure the selected sites, or with nothing selected every site not yet run."
        )
        # SelectionFeedback sets the run buttons' text ("Run All ..." / "Run
        # Selected ...") from the selection.
        self._submit_local_button = QPushButton()
        self._submit_cluster_button = QPushButton()
        self._batch_configure_button.clicked.connect(self._emit_configure_targets)
        self._submit_local_button.clicked.connect(self._emit_submit_local)
        self._submit_cluster_button.clicked.connect(self._emit_submit_cluster)
        run_step.actions.addWidget(self._batch_configure_button)
        run_step.actions.addWidget(self._submit_local_button)
        run_step.actions.addWidget(self._submit_cluster_button)
        run_step.actions.addStretch(1)

        results_step = steps.add_step("Results")
        self._results_status_label = results_step.status
        self._open_analysis_button = QPushButton("Open analysis")
        self._open_analysis_button.setToolTip("Open the modes and coupling of the selected site.")
        self._open_analysis_button.clicked.connect(self._emit_open_analysis)
        self._next_button = QPushButton("Next: Energy Barriers →")
        self._next_button.setObjectName("overviewActionButton")
        self._next_button.clicked.connect(self.open_energy_barriers_requested)
        results_step.actions.addWidget(self._open_analysis_button)
        results_step.actions.addStretch(1)
        results_step.actions.addWidget(self._next_button)
        layout.addWidget(steps)

        self._sources_table = create_workflow_table(
            tuple(title for title, _tip in SITE_COLUMNS),
            default_resize_mode=QHeaderView.ResizeMode.ResizeToContents,
            stretch_last_section=False,
            accessible_name="Quantum Corrections Sites",
        )
        self._sources_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        set_header_tooltips(self._sources_table, dict(SITE_COLUMNS))
        self._sources_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._sources_table.itemSelectionChanged.connect(self._update_actions)
        # Only a chosen site that has not run is removed; a failed row is run again.
        self._sources_table.setToolTip(
            "Right-click selected rows to run, cancel, inspect, configure, or remove them."
        )
        self._bind_source_row_menu(extra_actions=(self._remove_action(),))
        self._bind_remove_keys()
        self._sources_feedback = SelectionFeedback(
            self._sources_table,
            run_local_button=self._submit_local_button,
            run_cluster_button=self._submit_cluster_button,
            status_for_row=self._source_row_status,
        )
        layout.addWidget(self._sources_table, 1)
        layout.addWidget(self._make_empty_sites_label(self), 1)

        self.set_sources([])

    def source_row_values(self, row: QuantumSourceRow) -> tuple[str, ...]:
        zpe = marked_result_value(row.zpe, row.warnings)
        return (
            row.label,
            row.charge_state,
            row.relative_energy,
            f"{zpe} ({row.zpe_mark})" if row.zpe_mark else zpe,
            marked_result_value(row.corrected_energy, row.warnings),
            row.widths,
            row.witness,
            row.num_farms_display,
            row.status,
        )

    def create_source_row_cells(self, row_index: int, row: QuantumSourceRow) -> None:
        if row.key:
            super().create_source_row_cells(row_index, row)
        tooltip = _row_tooltip(row)
        for column in range(self._sources_table.columnCount()):
            item = self._sources_table.item(row_index, column)
            if item is not None:
                item.setToolTip(tooltip)

    def refresh_source_actions(self, selected_rows: Sequence[QuantumSourceRow]) -> None:
        super().refresh_source_actions(selected_rows)
        sites = self._site_rows()
        # A stale site cannot be configured: it has no relaxation to start from.
        self._batch_configure_button.setEnabled(
            bool(_configurable(sites)) and (not selected_rows or bool(_configurable(selected_rows)))
        )
        # An edited row still holds its completed result until it runs again. A
        # stale site can never complete, so it is not counted.
        runnable = [row for row in sites if not row.stale]
        completed = sum(row.status in {"completed", EDITED_ROW_STATUS} for row in runnable)
        self._run_status_label.setText(
            f"{completed} of {len(runnable)} completed" if runnable else "No sites to run"
        )

        has_results = any(row.result_id for row in self._source_rows)
        chosen = selected_rows[0] if len(selected_rows) == 1 else None
        self._open_analysis_button.setEnabled(bool(chosen and chosen.result_id))
        self._next_button.setVisible(has_results)
        if not has_results:
            text = "No results yet"
        elif chosen is None:
            text = "Select a site"
        elif chosen.result_id:
            text = "Site selected"
        else:
            text = "No result for this site yet"
        self._results_status_label.setText(text)

    def selected_source_keys(self) -> list[str]:
        return [row.key for row in self._selected_source_rows() if row.key]

    def _selected_or_all_source_keys(self) -> list[str]:
        """Return the sites the run buttons act on: those selected, else every site."""

        return [row.key for row in self._selected_source_rows() or self._source_rows if row.key]

    def _site_rows(self) -> list[QuantumSourceRow]:
        return [row for row in self._source_rows if row.key]

    def _update_source_label(self, _count: int) -> None:
        count = len(self._site_rows())
        self._source_label.setText(
            f"{count} site{'' if count == 1 else 's'}" if count else "No sites yet"
        )

    def _emit_configure_targets(self) -> None:
        """Emit the selected sites, else those that can be configured, else every site.

        A stale site is never a target.
        """

        selected = self._selected_source_rows()
        if selected:
            keys = [row.key for row in _configurable(selected)]
        else:
            sites = _configurable(self._site_rows())
            keys = [
                row.key for row in sites if row.status in CONFIGURABLE_WORKFLOW_ROW_STATUSES
            ] or [row.key for row in sites]
        if keys:
            self.configure_requested.emit(keys)

    def _emit_open_analysis(self) -> None:
        selected = self._selected_source_rows()
        if len(selected) == 1 and selected[0].result_id:
            self.analysis_requested.emit(selected[0].result_id)


def _configurable(rows: Sequence[QuantumSourceRow]) -> list[QuantumSourceRow]:
    """The rows of ``rows`` that name a site Configure can open: not stale."""

    return [row for row in rows if row.key and not row.stale]


def _row_tooltip(row: QuantumSourceRow) -> str:
    """Return what a row's cells show on hover: what the table has no column for."""

    lines = [row.status] if row.stale else []
    lines.extend(f"{WARNING_MARK} {warning}" for warning in row.warnings)
    lines.extend(row.notes)
    if not row.key:
        lines.append("No eligible site stands behind this result, so it is kept but not ranked.")
    if row.displacements:
        lines.append(f"Displacements: {row.displacements}")
    if row.source_job:
        lines.append(f"Source job: {row.source_job}")
    if row.muon_modes:
        lines.append(f"Muon modes (cm⁻¹): {row.muon_modes}")
    return "\n".join(lines)
