"""Tests for pristine-relaxation comparison job selection dialog."""

from __future__ import annotations

from uuid import uuid4

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractItemView, QDialog, QDialogButtonBox, QLabel, QMessageBox

from mufinder.app.comparison_job_dialog import (
    ComparisonJobDialog,
    CompletedPristineJob,
    run_comparison_job_dialog,
)
from mufinder.app.workflow_table_utils import table_natural_width
from tests.support.qt import assert_tab_leaves_table


def _job(
    label: str,
    *,
    fix_all_cell: bool | None = False,
    lattice_a: float | None = 5.0,
    lattice_b: float | None = 5.0,
    lattice_c: float | None = 5.0,
    host_lattice_lengths: tuple[float, float, float] | None = None,
) -> CompletedPristineJob:
    kwargs: dict[str, object] = {}
    if host_lattice_lengths is not None:
        kwargs["host_lattice_lengths"] = host_lattice_lengths
    return CompletedPristineJob(
        job_id=uuid4(),
        job_label=label,
        structure_id=uuid4(),
        supercell_label="Unit cell",
        status="completed",
        total_energy=-10.0,
        lattice_a=lattice_a,
        lattice_b=lattice_b,
        lattice_c=lattice_c,
        parameter_values={"cut_off_energy": 600},
        fix_all_cell=fix_all_cell,
        **kwargs,  # type: ignore[arg-type]
    )


def test_comparison_job_dialog_starts_with_every_job_ticked(qapp) -> None:
    jobs = [_job("job-a"), _job("job-b")]
    dialog = ComparisonJobDialog(jobs=jobs, default_label="Comparison 1")
    buttons = dialog.findChild(QDialogButtonBox)
    assert buttons is not None
    ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert ok_button is not None
    assert ok_button.text() == "Generate table"
    assert ok_button.isDefault() is True

    assert dialog.selected_job_ids() == [jobs[0].job_id, jobs[1].job_id]
    assert dialog.table_label() == "Comparison 1"


def test_comparison_job_dialog_collects_only_the_jobs_left_ticked(qapp) -> None:
    jobs = [_job("job-a"), _job("job-b")]
    dialog = ComparisonJobDialog(jobs=jobs, default_label="Comparison 1")

    dialog._table.item(1, dialog._CHECK_COLUMN).setCheckState(Qt.CheckState.Unchecked)

    assert dialog.selected_job_ids() == [jobs[0].job_id]


def test_comparison_job_dialog_refuses_when_every_job_is_unticked(qapp, monkeypatch) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda _parent, title, _text: warnings.append(title)
    )
    dialog = ComparisonJobDialog(jobs=[_job("job-a")], default_label="Comparison 1")
    dialog._table.item(0, dialog._CHECK_COLUMN).setCheckState(Qt.CheckState.Unchecked)

    dialog._accept_if_valid()

    assert warnings == ["No jobs selected"]
    assert dialog.result() != QDialog.DialogCode.Accepted


def test_comparison_job_dialog_trims_table_label(qapp) -> None:
    jobs = [_job("job-a")]
    dialog = ComparisonJobDialog(jobs=jobs, default_label="  Demo  ")

    assert dialog.table_label() == "Demo"


def test_comparison_job_dialog_label_field_has_its_visible_label_as_buddy(qapp) -> None:
    dialog = ComparisonJobDialog(jobs=[_job("job-a")], default_label="Comparison 1")

    buddies = {
        label.buddy(): label.text() for label in dialog.findChildren(QLabel) if label.buddy()
    }

    assert buddies[dialog._label_input] == "Comparison table label"
    assert dialog._table.accessibleName() == "Comparison Jobs"


def test_run_comparison_job_dialog_returns_the_choice_or_none_when_cancelled(
    qapp, monkeypatch
) -> None:
    jobs = [_job("job-a"), _job("job-b")]

    def accept(dialog) -> int:
        dialog._table.item(1, dialog._CHECK_COLUMN).setCheckState(Qt.CheckState.Checked)
        dialog._table.item(0, dialog._CHECK_COLUMN).setCheckState(Qt.CheckState.Unchecked)
        dialog._label_input.setText("  Chosen  ")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ComparisonJobDialog, "exec", accept)
    assert run_comparison_job_dialog(jobs, "Comparison 1") == ([jobs[1].job_id], "Chosen")

    monkeypatch.setattr(ComparisonJobDialog, "exec", lambda _dialog: QDialog.DialogCode.Rejected)
    assert run_comparison_job_dialog(jobs, "Comparison 1") is None


def test_tab_leaves_the_jobs_table(qapp) -> None:
    dialog = ComparisonJobDialog(jobs=[_job("job-a"), _job("job-b")], default_label="Comparison 1")
    try:
        assert_tab_leaves_table(dialog._table)
    finally:
        dialog.close()


def test_comparison_job_dialog_shows_cell_constraint_percent_changes_and_readonly_rows(
    qapp,
) -> None:
    jobs = [
        _job(
            "free_relax",
            fix_all_cell=False,
            lattice_a=5.1,
            lattice_b=5.0,
            lattice_c=4.9,
            host_lattice_lengths=(5.0, 5.0, 5.0),
        ),
        _job(
            "fixed_relax",
            fix_all_cell=True,
            lattice_a=5.0,
            lattice_b=5.0,
            lattice_c=5.0,
            host_lattice_lengths=(5.0, 5.0, 5.0),
        ),
    ]
    dialog = ComparisonJobDialog(jobs=jobs, default_label="Comparison 1")
    try:
        table = dialog._table
        headers = [table.horizontalHeaderItem(col).text() for col in range(table.columnCount())]
        assert headers == [
            "Include",
            "Label",
            "Supercell",
            "Cell",
            "Total energy (eV)",
            "a (Å)",
            "b (Å)",
            "c (Å)",
        ]
        assert table.editTriggers() == QAbstractItemView.EditTrigger.NoEditTriggers
        assert table.selectionBehavior() == QAbstractItemView.SelectionBehavior.SelectRows
        assert table.item(0, 3).text() == "Free"
        assert table.item(1, 3).text() == "Fixed"
        assert table.item(0, 5).text() == "5.1 (+2.00 %)"
        assert table.item(0, 6).text() == "5 (+0.00 %)"
        assert table.item(0, 7).text() == "4.9 (-2.00 %)"
        assert table.item(1, 5).text() == "5 (+0.00 %)"
    finally:
        dialog.close()


def test_comparison_job_dialog_toggles_include_via_spacebar_and_fills_spare_width(qapp) -> None:
    jobs = [_job("job-a", fix_all_cell=False), _job("job-b", fix_all_cell=True)]
    dialog = ComparisonJobDialog(jobs=jobs, default_label="Comparison 1")
    dialog.show()
    qapp.processEvents()
    try:
        table = dialog._table
        # Pressing Spacebar while the current cell is a non-checkable text column
        # still toggles the row's Include checkbox.
        table.setCurrentCell(0, 1)
        table.setFocus()
        qapp.processEvents()
        QTest.keyClick(table, Qt.Key.Key_Space)
        assert table.item(0, 0).checkState() == Qt.CheckState.Unchecked
        assert dialog.selected_job_ids() == [jobs[1].job_id]

        # Pressing Spacebar on column 0 toggles it back on without double-toggling.
        table.setCurrentCell(0, 0)
        QTest.keyClick(table, Qt.Key.Key_Space)
        assert table.item(0, 0).checkState() == Qt.CheckState.Checked
        assert dialog.selected_job_ids() == [jobs[0].job_id, jobs[1].job_id]

        # Columns fill the dialog's viewport width with no blank right-hand gutter.
        dialog.resize(max(dialog.width(), table_natural_width(table) + 180), dialog.height())
        qapp.processEvents()
        total_width = sum(table.columnWidth(col) for col in range(table.columnCount()))
        assert total_width == table.viewport().width()
    finally:
        dialog.close()
