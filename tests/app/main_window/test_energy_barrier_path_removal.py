"""Removing Energy Barriers paths from the main window."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import Qt

from mufinder.app import workflow_table_utils
from mufinder.app.workflow_table_utils import confirm_choice as _real_confirm_choice
from mufinder.services.project_service import ProjectService

from tests.support.energy_barriers import add_band, seed_energy_barriers_document
from tests.support.main_window import select_route
from tests.support.qt import answer_next_message_box


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param({"click": "Cancel"}, id="cancel"),
        pytest.param({"key": Qt.Key.Key_Escape}, id="escape"),
        pytest.param({"key": Qt.Key.Key_Return}, id="enter"),
    ],
)
def test_cancelling_the_file_question_keeps_a_path_not_yet_configured(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer
) -> None:
    window = main_window
    service = ProjectService()
    doc, definition, _source, _output_root = seed_energy_barriers_document(
        service, tmp_path, paths=2
    )
    # Only the first path was configured; the second was generated and left alone.
    configuration = definition.parameters["configuration"]
    configuration["sources"] = configuration["sources"][:1]
    job, _result = add_band(service, doc)
    definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)
    service.save_project(doc)
    assert window.open_project(doc.project_root)
    doc = window._document
    definition = doc.calculations[definition.id]
    job = doc.jobs[job.id]
    select_route(window, "energy_barriers")
    job_dir = window._job_output_directory(job)
    assert job_dir is not None
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / f"{job.label}.cell").write_text("cell", encoding="utf-8")
    view = window._energy_barriers_view
    assert [row.key for row in view._source_rows] == ["source-key", "source-key-2"]
    before = list(view._source_rows)
    monkeypatch.setattr(workflow_table_utils, "confirm_choice", _real_confirm_choice)

    view._sources_table.selectRow(0)
    seen = answer_next_message_box(**answer)
    view._remove_sources_button.click()

    assert seen["text"].startswith(f"Path siteA → siteB has associated files in {job_dir.name}.")
    assert [row.key for row in view._source_rows] == ["source-key", "source-key-2"]
    assert view._source_rows == before
    assert view.selected_source_keys() == ["source-key"]
    assert (job_dir / f"{job.label}.cell").read_text(encoding="utf-8") == "cell"
    assert job.id in doc.jobs
    assert definition.parameters["job_ids_by_label"] == {"source-key": str(job.id)}
    assert [
        entry["key"] for entry in doc.ui_state["energy_barriers_form"]["generated_sources"]
    ] == [
        "source-key",
        "source-key-2",
    ]
