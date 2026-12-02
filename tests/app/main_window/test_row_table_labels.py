"""A row table's new or renamed row never takes a label an existing job still holds.

Pristine Relaxation, a Muon Relaxations tab and UEP share the row table
(``RowTableWidget``) and the row controller (``LabelledRowController``). A row
whose job ended can be renamed, and the definition it ran from still binds its
old label to that job; no row shows the label. A new row given that label would
take the job's state, and removing the row would take the job.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
import pytest

from tests.support.job_tables import (
    JOB_TABLES,
    answer_questions,
    open_job_table,
    put_table_on_show,
    remove,
)
from tests.support.qt import (
    answer_next_message_box,
    pump_until,
    record_warnings,
    type_into_cell,
)

#: The row tables, by their ``JOB_TABLES`` name, with each one's controller.
ROW_TABLES = {
    "pristine_relaxation": "_pristine_relaxation_controller",
    "muon_relaxations:positive_muon": "_muon_relaxation_controller",
    "uep": "_uep_controller",
}


@pytest.mark.parametrize("reopened", [False, True], ids=["open", "reopened"])
@pytest.mark.parametrize("name", list(ROW_TABLES))
def test_a_new_or_renamed_row_cannot_take_a_label_an_existing_job_holds(
    shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, reopened: bool
) -> None:
    scene = open_job_table(
        shown_main_window, tmp_path, monkeypatch, JOB_TABLES[name], ("ready", "failed")
    )
    view, table = scene.view, scene.table
    column = view._LABEL_COLUMN
    job = scene.jobs[1]
    assert job is not None
    window = scene.window
    controller = getattr(window, ROW_TABLES[name])

    def labels() -> list[str]:
        return [table.item(row, column).text() for row in range(table.rowCount())]

    def bindings() -> list[str]:
        return [
            key
            for definition in controller.definitions()
            for key, job_id in definition.parameters.get("job_ids_by_label", {}).items()
            if job_id == str(job.id)
        ]

    held = labels()[1]
    held_keys = bindings()
    assert len(held_keys) == 1

    # The ended row is renamed: its definition still binds its old label to its
    # job, and no row shows that label. Then a ready row goes, so the next new
    # row counts to the held label.
    with monkeypatch.context() as patch:
        warnings = record_warnings(patch)
        type_into_cell(table, 1, column, "renamed")
    assert warnings == []
    answer_questions(scene, monkeypatch)
    remove(scene, [0], "Remove Selected", monkeypatch)
    assert labels() == ["renamed"]
    assert bindings() == held_keys
    if reopened:
        # The binding is in the saved definitions, so it holds the label on reopening.
        window._project_service.save_project(window._document)
        # Opening records the project in Open Recent and the remembered folder.
        monkeypatch.setattr(window._recent_projects, "record", lambda _path: None)
        monkeypatch.setattr(window._file_dialogs, "remember", lambda *_args: None)
        assert window.open_project(scene.document.project_root)
        put_table_on_show(window, scene.entry)
        assert labels() == ["renamed"]
        assert bindings() == held_keys

    scene.entry.add_rows(window, 1)

    new_label = labels()[1]
    assert new_label != held
    assert table.item(1, view._STATUS_COLUMN).text().strip().lower() != "failed"

    seen = answer_next_message_box(key=Qt.Key.Key_Return)
    type_into_cell(table, 1, column, held)
    assert pump_until(lambda: "text" in seen and QApplication.activeModalWidget() is None)
    pump_until(lambda: QApplication.focusWidget() is table, timeout=0.5)

    assert seen["text"] == (
        f"An existing job already has the job label '{held}'. "
        f"The row keeps its label '{new_label}'."
    )
    assert labels() == ["renamed", new_label]
    assert QApplication.focusWidget() is table
    assert (table.currentRow(), table.currentColumn()) == (1, column)
    assert job.id in window._document.jobs
    assert bindings() == held_keys
