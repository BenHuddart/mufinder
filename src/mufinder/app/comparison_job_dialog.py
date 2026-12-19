"""Dialog for selecting completed pristine-relaxation jobs for comparison."""

from __future__ import annotations

from uuid import UUID

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QTableWidgetItem,
    QVBoxLayout,
)

from mufinder.app.workflow_table_utils import create_workflow_table, distribute_spare_column_width
from mufinder.science.structure_metrics import format_with_change
from mufinder.services.source_candidates import CompletedPristineJob

#: Significant figures of a lattice cell, matching ``PristineRelaxationWidget``.
_LATTICE_DIGITS = 5


class ComparisonJobDialog(QDialog):
    """Allow users to select one or more completed pristine jobs for comparison.

    Every job starts ticked.
    """

    _CHECK_COLUMN = 0
    _LABEL_COLUMN = 1
    _SUPERCELL_COLUMN = 2
    _CELL_COLUMN = 3
    _ENERGY_COLUMN = 4
    _A_COLUMN = 5
    _B_COLUMN = 6
    _C_COLUMN = 7
    _FLEX_COLUMNS = (
        _LABEL_COLUMN,
        _SUPERCELL_COLUMN,
        _ENERGY_COLUMN,
        _A_COLUMN,
        _B_COLUMN,
        _C_COLUMN,
    )

    def __init__(
        self,
        *,
        jobs: list[CompletedPristineJob],
        default_label: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Generate comparison table")
        self.resize(980, 460)

        self._jobs = list(jobs)
        self._label_input = QLineEdit(default_label)
        self._table = create_workflow_table(
            (
                "Include",
                "Label",
                "Supercell",
                "Cell",
                "Total energy (eV)",
                "a (Å)",
                "b (Å)",
                "c (Å)",
            ),
            selection_behavior=QAbstractItemView.SelectionBehavior.SelectRows,
            editable=False,
            default_resize_mode=QHeaderView.ResizeMode.ResizeToContents,
            stretch_last_section=False,
            accessible_name="Comparison Jobs",
        )
        self._table.installEventFilter(self)

        self._build_layout()
        self._populate_rows()
        distribute_spare_column_width(self._table, self._FLEX_COLUMNS)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API.
        if (
            watched is self._table
            and event.type() == QEvent.Type.KeyPress
            and isinstance(event, QKeyEvent)
            and event.key() == Qt.Key.Key_Space
            and self._table.currentColumn() != self._CHECK_COLUMN
        ):
            row = self._table.currentRow()
            item = self._table.item(row, self._CHECK_COLUMN) if row >= 0 else None
            if (
                item is not None
                and item.flags() & Qt.ItemFlag.ItemIsEnabled
                and item.flags() & Qt.ItemFlag.ItemIsUserCheckable
            ):
                next_state = (
                    Qt.CheckState.Unchecked
                    if item.checkState() == Qt.CheckState.Checked
                    else Qt.CheckState.Checked
                )
                item.setCheckState(next_state)
                return True
        return super().eventFilter(watched, event)

    def _build_layout(self) -> None:
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Select completed pristine-relaxation jobs to compare against the experimental host structure."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        label_row = QHBoxLayout()
        label_caption = QLabel("Comparison table label")
        label_caption.setBuddy(self._label_input)
        label_row.addWidget(label_caption)
        label_row.addWidget(self._label_input, 1)
        layout.addLayout(label_row)

        layout.addWidget(self._table, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_button is not None:
            ok_button.setText("Generate table")
            ok_button.setDefault(True)
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _populate_rows(self) -> None:
        self._table.setRowCount(0)
        for job in self._jobs:
            row = self._table.rowCount()
            self._table.insertRow(row)

            include = QTableWidgetItem("")
            include.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsUserCheckable
                | Qt.ItemFlag.ItemIsSelectable
            )
            include.setCheckState(Qt.CheckState.Checked)
            include.setData(Qt.ItemDataRole.UserRole, str(job.job_id))
            self._table.setItem(row, self._CHECK_COLUMN, include)

            self._table.setItem(row, self._LABEL_COLUMN, QTableWidgetItem(job.job_label))
            self._table.setItem(row, self._SUPERCELL_COLUMN, QTableWidgetItem(job.supercell_label))
            self._table.setItem(
                row,
                self._CELL_COLUMN,
                QTableWidgetItem("Fixed" if job.fix_all_cell is True else "Free"),
            )
            self._table.setItem(
                row,
                self._ENERGY_COLUMN,
                QTableWidgetItem(
                    "" if job.total_energy is None else f"{float(job.total_energy):.8g}"
                ),
            )
            references = (
                job.host_lattice_lengths
                if job.host_lattice_lengths is not None
                else (None, None, None)
            )
            for column, value, reference in zip(
                (self._A_COLUMN, self._B_COLUMN, self._C_COLUMN),
                (job.lattice_a, job.lattice_b, job.lattice_c),
                references,
                strict=True,
            ):
                text = (
                    ""
                    if value is None
                    else format_with_change(float(value), reference, digits=_LATTICE_DIGITS)
                )
                self._table.setItem(row, column, QTableWidgetItem(text))

    def _accept_if_valid(self) -> None:
        if not self.selected_job_ids():
            QMessageBox.warning(self, "No jobs selected", "Select at least one completed job.")
            return
        if not self.table_label():
            QMessageBox.warning(
                self, "Missing label", "Provide a non-empty comparison table label."
            )
            return
        self.accept()

    def table_label(self) -> str:
        return self._label_input.text().strip()

    def selected_job_ids(self) -> list[UUID]:
        selected: list[UUID] = []
        for row in range(self._table.rowCount()):
            item = self._table.item(row, self._CHECK_COLUMN)
            if item is None or item.checkState() != Qt.CheckState.Checked:
                continue
            raw_job_id = item.data(Qt.ItemDataRole.UserRole)
            if not isinstance(raw_job_id, str):
                continue
            try:
                selected.append(UUID(raw_job_id))
            except ValueError:
                continue
        return selected


def run_comparison_job_dialog(
    jobs: list[CompletedPristineJob], default_label: str, *, parent=None
) -> tuple[list[UUID], str] | None:
    """Open the dialog; the chosen job ids and table label, or ``None`` when cancelled."""

    dialog = ComparisonJobDialog(jobs=jobs, default_label=default_label, parent=parent)
    try:
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return dialog.selected_job_ids(), dialog.table_label()
    finally:
        dialog.deleteLater()
