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
from tests.support.main_window import open_project_with_host


def _completed_and_running_uep_rows(window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """UEP rows ``row_1`` (completed) and ``row_2`` (running), each job's folder holding files.

    Returns ``(doc, definition, jobs, job_dirs, questions, cancelled)``: the file
    questions asked are recorded and answered from ``questions["answer"]``
    (``"delete"`` at first), and the ids of each cancel request are recorded.
    """

    service, doc, host = open_project_with_host(window, tmp_path)
    # No process owns the running job, so the periodic check must not stop it meanwhile.
    window._jobs.check_timer.stop()
    root = doc.project_root / "files" / "uep"
    rows = tuple(UepSourceRow(label=label, parameter_values={}) for label in ("row_1", "row_2"))
    definition = service.register_uep_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_uep_config(UepConfig(name_prefix="uep", rows=rows)),
        output_directory=root,
    )
    doc.ui_state[window._ACTIVE_UEP_DEFINITION_KEY] = str(definition.id)
    jobs = {
        label: service.add_job(
            doc,
            label=f"uep_{label}",
            workflow_stage=WorkflowStage.UEP,
            calc_type="castep_uep_source",
        )
        for label in ("row_1", "row_2")
    }
    set_job_state(jobs["row_1"], JobStatus.COMPLETED)
    set_job_state(jobs["row_2"], "running")
    definition.parameters["job_ids_by_label"] = {label: str(job.id) for label, job in jobs.items()}
    job_dirs = {}
    for label, job in jobs.items():
        job_dirs[label] = root / job.label
        job_dirs[label].mkdir(parents=True)
        (job_dirs[label] / f"{job.label}.cell").write_text("cell", encoding="utf-8")
    window._uep_view.set_form_state(
        {"name_prefix": "uep", "rows": [{"label": "row_1"}, {"label": "row_2"}]}
    )
    window._uep_controller.refresh_view()
    questions: dict[str, object] = {"answer": "delete", "asked": []}

    def _ask(**question):
        questions["asked"].append(question)  # type: ignore[union-attr]
        return questions["answer"]

    cancelled: list[list[object]] = []
    monkeypatch.setattr(window._jobs, "prompt_job_file_disposition", _ask)
    monkeypatch.setattr(
        window._jobs, "cancel_jobs", lambda jobs: cancelled.append([job.id for job in jobs])
    )
    return doc, definition, jobs, job_dirs, questions, cancelled


def _shown_labels(window) -> list[str]:
    return [row["label"] for row in window._uep_view.collect_state()["rows"]]


def test_removing_uep_rows_asks_and_cancel_at_the_file_question_keeps_everything(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, confirmed_destructive_actions
) -> None:
    window = main_window
    view = window._uep_view
    doc, definition, jobs, job_dirs, questions, cancelled = _completed_and_running_uep_rows(
        window, tmp_path, monkeypatch
    )
    questions["answer"] = None

    view._table.selectAll()
    view._remove_selected_button.click()

    assert (
        "1 job is queued or running and will be cancelled."
        in (confirmed_destructive_actions[-1]["detail"])
    )
    assert [question["text"] for question in questions["asked"]] == [
        "Source job row_1 (1 of 2 being removed) has associated files in uep_row_1."
    ]
    assert cancelled == []
    assert all(job.id in doc.jobs for job in jobs.values())
    assert all(job_dir.is_dir() for job_dir in job_dirs.values())
    assert definition.parameters["job_ids_by_label"] == {
        label: str(job.id) for label, job in jobs.items()
    }
    assert _shown_labels(window) == ["row_1", "row_2"]
    assert window._uep_controller.build_states()["row_2"].status == "running"


def test_removing_uep_rows_cancels_the_running_job_and_removes_both_jobs(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    view = window._uep_view
    doc, definition, jobs, job_dirs, questions, cancelled = _completed_and_running_uep_rows(
        window, tmp_path, monkeypatch
    )
    questions["answer"] = "archive"

    view._table.selectAll()
    view._remove_selected_button.click()

    assert [question["title"] for question in questions["asked"]] == [
        "Remove source job with files",
        "Remove source job with files",
    ]
    assert cancelled == [[jobs["row_2"].id]]
    assert all(job.id not in doc.jobs for job in jobs.values())
    assert not any(job_dir.exists() for job_dir in job_dirs.values())
    archive = doc.project_root / "files" / "uep" / "removed_from_workflow"
    assert sorted(path.name for path in archive.iterdir()) == ["uep_row_1", "uep_row_2"]
    assert definition.id not in doc.calculations
    assert _shown_labels(window) == []
    assert doc.ui_state["uep_form"]["rows"] == []
    assert window.statusBar().currentMessage() == "Removed 2 UEP source jobs; moved 2 folders"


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
    monkeypatch.setattr(
        window._jobs, "cancel_jobs", lambda jobs: cancelled.append([job.id for job in jobs])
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
