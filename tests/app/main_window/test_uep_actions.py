"""UEP screening actions in the main window."""

from __future__ import annotations

from pathlib import Path

import pytest

from mufinder.app.uep_types import UepConfig, UepSourceRow
from mufinder.domain.enums import JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import Structure
from mufinder.services.project_service import ProjectService
from mufinder.app.workflow_config_codecs import serialize_uep_config

from tests.support.jobs import set_job_state
from tests.support.job_tables import (
    JOB_TABLES,
    answer_questions,
    open_job_table,
    remove,
    status_message,
)


def _completed_and_running_uep_rows(window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The UEP page with a completed and a running row, each job's folder holding files."""

    scene = open_job_table(
        window, tmp_path, monkeypatch, JOB_TABLES["uep"], ("completed", "running")
    )
    labels = [row["label"] for row in scene.view.collect_state()["rows"]]
    assert all(scene.folder(job).is_dir() for job in scene.jobs)  # type: ignore[union-attr]
    return scene, labels


def test_removing_uep_rows_asks_and_cancel_at_the_file_question_keeps_everything(
    shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene, labels = _completed_and_running_uep_rows(shown_main_window, tmp_path, monkeypatch)
    completed, running = scene.jobs
    asked = answer_questions(scene, monkeypatch, files=("cancel",))
    folders = [scene.folder(job) for job in scene.jobs]

    remove(scene, [0, 1], "Remove Selected", monkeypatch)

    assert "1 job is queued or running and will be cancelled." in str(
        asked.confirmations[0]["detail"]
    )
    assert [question["text"] for question in asked.questions] == [
        f"Row {labels[0]} (1 of 2 being removed) has associated files in {folders[0].name}."  # type: ignore[union-attr]
    ]
    assert scene.cancelled == []
    assert all(job.id in scene.document.jobs for job in scene.jobs)  # type: ignore[union-attr]
    assert all(folder.is_dir() for folder in folders)  # type: ignore[union-attr]
    assert [row["label"] for row in scene.view.collect_state()["rows"]] == labels
    assert running.status == JobStatus.ACTIVE  # type: ignore[union-attr]
    assert completed.status == JobStatus.COMPLETED  # type: ignore[union-attr]


def test_removing_uep_rows_cancels_the_running_job_and_removes_both_jobs(
    shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene, _labels = _completed_and_running_uep_rows(shown_main_window, tmp_path, monkeypatch)
    _completed, running = scene.jobs
    asked = answer_questions(scene, monkeypatch, files=("archive",))
    folders = [scene.folder(job) for job in scene.jobs]

    remove(scene, [0, 1], "Remove Selected", monkeypatch)

    assert [question["title"] for question in asked.questions] == [
        "Remove row with files",
        "Remove row with files",
    ]
    # Cancelled while its record and folder were still there.
    assert scene.cancelled == [(running.id, True, True)]  # type: ignore[union-attr]
    assert all(job.id not in scene.document.jobs for job in scene.jobs)  # type: ignore[union-attr]
    assert not any(folder.exists() for folder in folders)  # type: ignore[union-attr]
    archived = [folder.parent / "removed_from_workflow" / folder.name for folder in folders]  # type: ignore[union-attr]
    assert all(folder.is_dir() for folder in archived)
    assert scene.view.collect_state()["rows"] == []
    assert scene.document.ui_state["uep_form"]["rows"] == []
    assert status_message(scene) == "Removed 2 UEP rows; moved 2 folders"


def test_materialize_uep_rewrites_defined_job_inputs_when_project_defaults_change(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "uep_rewrite.mufinder", "UepRewrite")

    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    doc.project.recommended_kpoint_grid = (4, 4, 4)
    doc.project.recommended_kpoint_lattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
    doc.ui_state["uep_form"] = {"selected_source_structure_id": str(host.id)}
    window._document = doc

    window._uep_controller.configure(
        UepConfig(
            name_prefix="uep",
            rows=(UepSourceRow(label="row_1", parameter_values={}),),
        )
    )

    jobs = window._uep_controller.materialize(["row_1"])
    assert len(jobs) == 1
    job = jobs[0]
    assert job.status == JobStatus.DEFINED

    cell_path = doc.project_root / "files" / "uep" / job.label / f"{job.label}.cell"
    initial_cell = cell_path.read_text(encoding="utf-8")
    assert "KPOINT_MP_GRID 4 4 4" in initial_cell

    doc.project.recommended_kpoint_grid = (5, 5, 5)

    jobs = window._uep_controller.materialize(["row_1"])
    assert len(jobs) == 1
    assert jobs[0].id == job.id

    refreshed_cell = cell_path.read_text(encoding="utf-8")
    assert "KPOINT_MP_GRID 5 5 5" in refreshed_cell
    window.close()


def test_uep_preserves_running_row_across_reconfiguration(main_window, tmp_path: Path) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "uep_running.mufinder", "UepRunning")
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    window._document = doc

    row = UepSourceRow(label="row_1", parameter_values={})
    old_definition = service.register_uep_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_uep_config(UepConfig(name_prefix="uep", rows=(row,))),
        output_directory=doc.project_root / "files" / "uep",
    )
    running_job = service.add_job(
        doc,
        label="uep_row_1",
        workflow_stage=WorkflowStage.UEP,
        calc_type="castep_uep_source",
    )
    running_job.status = JobStatus.ACTIVE
    running_job.activity = JobActivity.RUNNING
    old_definition.parameters["job_ids_by_label"] = {"row_1": str(running_job.id)}

    new_definition = service.register_uep_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_uep_config(UepConfig(name_prefix="uep", rows=(row,))),
        output_directory=doc.project_root / "files" / "uep",
    )
    doc.ui_state[window._ACTIVE_UEP_DEFINITION_KEY] = str(new_definition.id)

    states = window._uep_controller.build_states()

    assert states["row_1"].status == "running"
    assert states["row_1"].job_id == running_job.id
    assert new_definition.parameters["job_ids_by_label"]["row_1"] == str(running_job.id)
    window.close()


def test_uep_deleted_row_does_not_reinherit_stale_status(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    cancelled: list[list[object]] = []
    # The cancel is confirmed at once, so the record goes with its row.
    monkeypatch.setattr(
        window._jobs,
        "cancel_jobs",
        lambda jobs: cancelled.append([set_job_state(job, "cancelled").id for job in jobs]),
    )
    service = ProjectService()
    doc = service.create_project(tmp_path / "uep_deleted_stale.mufinder", "UepDeletedStale")
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    window._document = doc

    row = UepSourceRow(label="row_1", parameter_values={})
    old_definition = service.register_uep_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_uep_config(UepConfig(name_prefix="uep", rows=(row,))),
        output_directory=doc.project_root / "files" / "uep",
    )
    running_job = service.add_job(
        doc,
        label="uep_row_1",
        workflow_stage=WorkflowStage.UEP,
        calc_type="castep_uep_source",
    )
    running_job.status = JobStatus.ACTIVE
    running_job.activity = JobActivity.RUNNING
    old_definition.parameters["job_ids_by_label"] = {"row_1": str(running_job.id)}

    window._uep_controller.remove_keys(["row_1"])

    # The row's job went with it, cancelled first.
    assert cancelled == [[running_job.id]]
    assert running_job.id not in doc.jobs
    new_definition = service.register_uep_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_uep_config(UepConfig(name_prefix="uep", rows=(row,))),
        output_directory=doc.project_root / "files" / "uep",
    )
    doc.ui_state[window._ACTIVE_UEP_DEFINITION_KEY] = str(new_definition.id)

    states = window._uep_controller.build_states()

    assert states["row_1"].status == "ready"
    assert new_definition.parameters.get("job_ids_by_label", {}) == {}
    assert old_definition.id not in doc.calculations
    window.close()
