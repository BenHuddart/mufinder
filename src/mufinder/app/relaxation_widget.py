"""Pristine-relaxation configuration panel.

A row whose job is active or completed keeps its inline parameter lock
(``workflow_row_is_locked``): its inputs must not drift away from the directory
that was rendered from them. A failed, stopped or cancelled row stays editable,
since running it again rebuilds its inputs. Continuing a completed or ended row
with new parameters goes through the "Continue relaxation…" path, which mutates
the active definition's row in place via
:meth:`~mufinder.app.workflow_controllers.pristine_relaxation.PristineRelaxationController.update_row_parameters`
and mirrors the edit back into this form, preserving the row→job binding.

The row scaffold is :class:`~mufinder.app.workflow_row_widget.RelaxationRowTableWidget`;
this module adds the per-row cell constraint and the lattice-parameter columns.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import QCheckBox, QPushButton, QTableWidget, QWidget

from mufinder.app.relaxation_types import PristineRelaxationConfig, PristineRelaxationRow
from mufinder.app.selection_snapshot import SelectionSnapshotCheckBox, resolve_target_keys
from mufinder.app.workflow_row_widget import RelaxationRowTableWidget, RowEntry
from mufinder.app.workflow_table_utils import (
    multi_row_outcome_text,
    name_row_control,
    set_workflow_table_item,
    show_status_message,
)
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.workflows import stage_spec
from mufinder.science.structure_metrics import format_with_change

#: Significant figures of a lattice cell, which leaves the three of them room
#: for the row's other columns at the default window size.
_LATTICE_DIGITS = 5


class PristineRelaxationWidget(RelaxationRowTableWidget):
    """UI for configuring pristine-relaxation jobs with per-row supercells."""

    _LABEL_COLUMN = 0
    _SUPERCELL_COLUMN = 1
    _FIX_CELL_COLUMN = 2
    _STATUS_COLUMN = 3
    _LATTICE_A_COLUMN = 4
    _LATTICE_B_COLUMN = 5
    _LATTICE_C_COLUMN = 6
    _CONFIGURE_COLUMN = 7
    _REMOVE_COLUMN = 8
    _COLUMN_HEADERS = (
        "Label",
        "Supercell",
        "Fix cell",
        "Status",
        "a (Å)",
        "b (Å)",
        "c (Å)",
        "Parameters",
        "",
    )
    _NUMBER_COLUMNS = (_LATTICE_A_COLUMN, _LATTICE_B_COLUMN, _LATTICE_C_COLUMN)

    _WORKFLOW_STAGE = "pristine_relaxation"
    _DIALOG_SUBJECT = "relaxation parameters"
    _LOCKED_DIALOG_VALUES = {
        "task": "GEOMETRYOPTIMIZATION",
        "fix_all_cell": "Variable (set by row control)",
        "write_cell_structure": "TRUE (required for relaxed-cell outputs)",
    }
    _ROW_LABEL_TEMPLATE = "relax_{number}"
    _NAME_PREFIX_DEFAULT = "pristine_relax"
    _NO_ROWS_MESSAGE = "Add one or more relaxation rows first."
    _EMPTY_ROWS_TEXT = "Add a job to relax the host unit cell or a saved supercell."

    generate_comparison_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._generate_comparison_button = QPushButton("Generate comparison table…")
        self._build_layout(
            title=stage_spec(WorkflowStage.PRISTINE_RELAXATION).title,
            subtitle=(
                "Relax the host without a muon, to check the settings against experiment "
                "and give the later stages a reference structure."
            ),
            table_group_title="Relaxation jobs",
            control_extras=(self._generate_comparison_button,),
        )
        self._connect_signals()
        self._generate_comparison_button.clicked.connect(self.generate_comparison_requested.emit)

    def create_row_cells(self, table: QTableWidget, row: int, row_id: int) -> None:
        fix_check = SelectionSnapshotCheckBox(table)
        fix_check.setObjectName("rowCheckBox")
        fix_check.selection_snapshot_key = row_id
        fix_check.toggled.connect(
            lambda _checked, check=fix_check: self._on_fix_cell_toggled(row_id, check)
        )
        table.setCellWidget(row, self._FIX_CELL_COLUMN, fix_check)
        for column in (self._LATTICE_A_COLUMN, self._LATTICE_B_COLUMN, self._LATTICE_C_COLUMN):
            set_workflow_table_item(table, row, column, "")

    def refresh_row_cells(
        self,
        table: QTableWidget,
        row: int,
        row_id: int,
        runtime: Any,
        *,
        status: str,
        locked: bool,
    ) -> None:
        del row_id, status
        fix_check = table.cellWidget(row, self._FIX_CELL_COLUMN)
        if isinstance(fix_check, QCheckBox):
            fix_check.setEnabled(not locked)
            name_row_control(fix_check, "Fix cell for", self._row_display_label(row, table=table))
        lattice = (
            (None, None, None)
            if runtime is None
            else (runtime.lattice_a, runtime.lattice_b, runtime.lattice_c)
        )
        references = (
            runtime.host_lattice_lengths
            if runtime is not None and runtime.host_lattice_lengths is not None
            else (None, None, None)
        )
        for column, value, reference in zip(
            (self._LATTICE_A_COLUMN, self._LATTICE_B_COLUMN, self._LATTICE_C_COLUMN),
            lattice,
            references,
            strict=True,
        ):
            text = (
                ""
                if value is None
                else format_with_change(value, reference, digits=_LATTICE_DIGITS)
            )
            set_workflow_table_item(table, row, column, text)

    def _fix_all_cell_at_row(self, row: int, *, table: QTableWidget | None = None) -> bool:
        check = (table or self._table).cellWidget(row, self._FIX_CELL_COLUMN)
        return isinstance(check, QCheckBox) and check.isChecked()

    def _on_fix_cell_toggled(self, row_id: int, check: SelectionSnapshotCheckBox) -> None:
        snapshot_keys = [
            key
            for row in check.selection_snapshot_rows
            if (key := self._row_id_at(row)) is not None
        ]
        target_row_ids = resolve_target_keys(
            check,
            clicked_key=row_id,
            snapshot_keys=snapshot_keys,
            eligibility=self._row_is_editable,
            parent=self,
            action="Set this cell constraint on",
        )
        if not target_row_ids:
            check.restore_pre_interaction_state()
            return
        if len(target_row_ids) > 1:
            show_status_message(
                self,
                multi_row_outcome_text(
                    "Cell constraint set on", len(target_row_ids), len(snapshot_keys)
                ),
            )
        for target_row_id in target_row_ids:
            location = self._row_location_for_id(target_row_id)
            if target_row_id == row_id or location is None:
                continue
            table, target_row = location
            target_check = table.cellWidget(target_row, self._FIX_CELL_COLUMN)
            if isinstance(target_check, QCheckBox):
                previous = target_check.blockSignals(True)
                target_check.setChecked(check.isChecked())
                target_check.blockSignals(previous)
        self._emit_state()

    def build_config_for_rows(
        self, rows: Sequence[RowEntry], *, use_recorded: bool
    ) -> PristineRelaxationConfig:
        config_rows: list[PristineRelaxationRow] = []
        for entry in rows:
            matrix, added_advanced, _runtime = self._row_config_fields(
                entry, use_recorded=use_recorded
            )
            config_rows.append(
                PristineRelaxationRow(
                    label=entry.label,
                    fix_all_cell=self._fix_all_cell_at_row(entry.row, table=entry.table),
                    supercell_matrix=matrix,
                    parameter_values=dict(self._row_parameter_values.get(entry.row_id, {})),
                    added_advanced=tuple(sorted(added_advanced)),
                )
            )
        return PristineRelaxationConfig(
            name_prefix=self._name_prefix_text(),
            rows=tuple(config_rows),
        )

    def collect_state(self) -> dict[str, Any]:
        return {
            "name_prefix": self._name_prefix_text(),
            "rows": [
                {
                    "label": entry.label,
                    "fix_all_cell": self._fix_all_cell_at_row(entry.row, table=entry.table),
                    "supercell_matrix": self._supercell_matrix_state(entry.row_id),
                    "params": dict(self._row_parameter_values.get(entry.row_id, {})),
                    "added_advanced": sorted(self._row_added_advanced.get(entry.row_id, set())),
                }
                for entry in self._row_entries()
            ],
        }

    def set_form_state(self, state: dict[str, Any]) -> None:
        with self._restoring_form():
            self._set_name_prefix(str(state.get("name_prefix", self._NAME_PREFIX_DEFAULT)))
            raw_rows = state.get("rows", [])
            entries = (
                [entry for entry in raw_rows if isinstance(entry, dict)]
                if isinstance(raw_rows, list)
                else []
            )
            # Resolve missing labels before sizing the table once, keeping the
            # same numbering and exact-repeat avoidance as _new_row_label.
            resolved_labels: list[str] = []
            taken: set[str] = set()
            for index, entry in enumerate(entries):
                raw_label = entry.get("label")
                if raw_label is not None:
                    label = str(raw_label).strip()
                else:
                    number = index + 1
                    while (label := self._ROW_LABEL_TEMPLATE.format(number=number)) in taken:
                        number += 1
                taken.add(label)
                resolved_labels.append(label)
            if entries:
                self._table.setRowCount(len(entries))
            for row_index, (entry, label) in enumerate(zip(entries, resolved_labels, strict=True)):
                row_id = self._allocate_row_id()
                self._restore_row_fields(row_id, entry, params_key="params")
                row = self._insert_row(row_id, label, row=row_index)
                fix_check = self._table.cellWidget(row, self._FIX_CELL_COLUMN)
                if isinstance(fix_check, QCheckBox):
                    with QSignalBlocker(fix_check):
                        fix_check.setChecked(bool(entry.get("fix_all_cell", False)))
