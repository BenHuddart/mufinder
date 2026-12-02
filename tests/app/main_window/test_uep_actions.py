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

    remove(scene, [0, 1], "Remove selected", monkeypatch)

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

    remove(scene, [0, 1], "Remove selected", monkeypatch)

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


def _relaxed_uep_project(tmp_path: Path):
    """A saved project with a strained relaxed CoF2 UEP search and one removable UEP row."""

    from dataclasses import replace
    from uuid import uuid4

    from mufinder.services.magnetic_field_sites import uep_cluster_muon_site_options
    from tests.support.magnetic_field_sites import cof2_host, uep_search_document

    host = cof2_host()
    relaxed = replace(
        host, id=uuid4(), lattice_vectors=[[4.8, 0.0, 0.0], [0.0, 4.8, 0.0], [0.0, 0.0, 3.2]]
    )
    doc = uep_search_document(
        tmp_path, host, (0.75, 1.0, 0.75), supercell=(2, 1, 1), source=relaxed
    )
    (definition,) = doc.calculations.values()
    job_ids_by_label = dict(definition.parameters["job_ids_by_label"])
    definition.parameters = {
        **serialize_uep_config(
            UepConfig(name_prefix="uep", rows=(UepSourceRow(label="row_1", parameter_values={}),))
        ),
        "job_ids_by_label": job_ids_by_label,
    }
    doc.ui_state["active_uep_definition_id"] = str(definition.id)
    doc.ui_state["uep_form"] = {
        "selected_source_structure_id": str(relaxed.id),
        "rows": [{"label": "row_1", "parameter_values": {}, "added_advanced": []}],
    }
    (site,) = uep_cluster_muon_site_options(doc, host)
    return doc, host, site


def _confirm_and_remove_first_uep_row(window, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Select row 0 on the UEP page and confirm removal through the Remove Selected button."""

    from PySide6.QtWidgets import QPushButton

    from mufinder.app import workflow_table_utils
    from tests.support.main_window import flush_dashboard
    from tests.support.qt import click_button, select_table_rows

    confirmed: list[str] = []
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda _parent, title, *_args, **_kwargs: confirmed.append(str(title)) or True,
    )
    assert window.show_page("uep")
    select_table_rows(window._uep_view._table, [0])
    (remove_button,) = [
        button
        for button in window._uep_view.findChildren(QPushButton)
        if button.text() == "Remove Selected"
    ]
    click_button(remove_button)
    flush_dashboard(window)
    return confirmed


def test_removing_uep_row_keeps_saved_magnetic_fields_site_position_on_reopen(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #139: save a UEP site from a relaxed source, remove the UEP row, reopen."""

    from PySide6.QtWidgets import QDialog, QInputDialog

    from mufinder.app.main_window import MainWindow
    from mufinder.app.magnetic_site_dialog import MuonSiteSelectionDialog
    from mufinder.services.magnetic_field_sites import site_cartesian_position
    from tests.support.qt import click_button

    doc, host, site = _relaxed_uep_project(tmp_path)
    assert site.fractional_position == pytest.approx((0.5, 0.0, 0.75))
    expected_cartesian = site_cartesian_position((0.5, 0.0, 0.75), host)
    service = ProjectService()
    service.save_project(doc)

    monkeypatch.setattr(QInputDialog, "getText", lambda *_args, **_kwargs: ("Pinned UEP", True))
    monkeypatch.setattr(
        MuonSiteSelectionDialog,
        "exec",
        lambda dialog: (dialog.accept(), QDialog.DialogCode.Accepted)[1],
    )
    window = main_window
    reopened = MainWindow()
    try:
        assert window.open_project(doc.project_root)
        assert window.show_page("magnetic_fields")
        # Select the UEP site and pin a workspace through the Magnetic Fields UI controls.
        click_button(window._magnetic_field_view._select_site_button)
        assert window._magnetic_field_view.selected_muon_site() == site
        click_button(window._magnetic_field_view._pin_button)
        window._save_project_action.trigger()

        # Drive the confirmed Remove action through the UI; removal autosaves the project.
        confirmed = _confirm_and_remove_first_uep_row(window, monkeypatch)
        assert confirmed
        assert window._document.jobs == {}

        # Reopen the on-disk project in a fresh window via the public open_project entry point.
        assert reopened.open_project(doc.project_root)
        assert reopened._document.jobs == {}

        page_site = reopened._magnetic_field_view.selected_muon_site()
        assert page_site is not None
        assert page_site.fractional_position == pytest.approx((0.5, 0.0, 0.75))
        assert page_site.cartesian_position == pytest.approx(expected_cartesian)

        assert len(reopened._magnetic_field_workspace_widgets) == 1
        (workspace_widget,) = reopened._magnetic_field_workspace_widgets.values()
        workspace_site = workspace_widget.selected_muon_site()
        assert workspace_site is not None
        assert workspace_site.fractional_position == pytest.approx((0.5, 0.0, 0.75))
        assert workspace_site.cartesian_position == pytest.approx(expected_cartesian)
    finally:
        reopened.close()
        window.close()


def test_removing_uep_row_after_opening_legacy_supercell_selection_keeps_repaired_position(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Opening a project with a legacy job-cell UEP site repairs it before row removal autosaves."""

    from mufinder.app.main_window import MainWindow
    from mufinder.persistence.codec import to_jsonable
    from mufinder.services.magnetic_field_sites import site_cartesian_position

    doc, host, site = _relaxed_uep_project(tmp_path)
    expected_cartesian = site_cartesian_position((0.5, 0.0, 0.75), host)
    doc.ui_state["magnetic_field_form"] = {
        "selected_muon_site": to_jsonable(
            {
                "source": site.source,
                "label": site.label,
                "fractional_position": [0.75, 1.0, 0.75],
                "cartesian_position": site.properties["representative"]["optimized_position_ang"],
                "cluster_label": site.cluster_label,
                "source_label": site.source_label,
                "properties": site.properties,
            }
        )
    }
    service = ProjectService()
    service.save_project(doc)

    window = main_window
    reopened = MainWindow()
    try:
        assert window.open_project(doc.project_root)
        # Remove the UEP row without editing Magnetic Fields; autosave keeps the repaired site.
        confirmed = _confirm_and_remove_first_uep_row(window, monkeypatch)
        assert confirmed
        assert window._document.jobs == {}

        assert reopened.open_project(doc.project_root)
        assert reopened._document.jobs == {}
        page_site = reopened._magnetic_field_view.selected_muon_site()
        assert page_site is not None
        assert page_site.fractional_position == pytest.approx((0.5, 0.0, 0.75))
        assert page_site.cartesian_position == pytest.approx(expected_cartesian)
    finally:
        reopened.close()
        window.close()
