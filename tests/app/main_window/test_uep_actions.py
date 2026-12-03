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
    """Select row 0 on the UEP page and confirm removal through the Remove selected button."""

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
        if button.text() == "Remove selected"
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


def _multi_source_uep_project(tmp_path: Path):
    """Saved project with host, relaxed_a (own UEP def) and relaxed_b (no UEP def yet).

    On host: ``source_02`` is completed (with energy and density) and ``source_03``
    is running. On relaxed_a: ``source_02`` is failed and ``source_03`` has no job.
    Saved with ``relaxed_a`` selected as the active source structure.
    """

    from mufinder.domain.models import CalculationRun, Result

    service = ProjectService()
    doc = service.create_project(tmp_path / "uep_multi_source.mufinder", "UepMultiSource")
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
    )
    relaxed_a = Structure(
        label="Relaxed A",
        lattice_vectors=[[4.1, 0.0, 0.0], [0.0, 4.1, 0.0], [0.0, 0.0, 4.1]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        origin="pristine_relaxation",
        parent_structure_id=host.id,
    )
    relaxed_b = Structure(
        label="Relaxed B",
        lattice_vectors=[[4.2, 0.0, 0.0], [0.0, 4.2, 0.0], [0.0, 0.0, 4.2]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        origin="pristine_relaxation",
        parent_structure_id=host.id,
    )
    for structure in (host, relaxed_a, relaxed_b):
        service.add_structure(doc, structure)
    doc.project.host_structure_id = host.id

    root = doc.project_root / "files" / "uep"
    rows = (UepSourceRow(label="source_02"), UepSourceRow(label="source_03"))
    config_payload = serialize_uep_config(UepConfig(name_prefix="uep", rows=rows))

    host_completed = service.add_job(
        doc, label="uep_source_02", workflow_stage=WorkflowStage.UEP, calc_type="castep_uep_source"
    )
    set_job_state(host_completed, JobStatus.COMPLETED)
    host_run = CalculationRun(job_id=host_completed.id, status=JobStatus.COMPLETED)
    host_result = Result(
        calculation_run_id=host_run.id,
        data={"total_energy": -21.25, "density_available": True},
    )
    host_run.result_id = host_result.id
    doc.runs[host_run.id] = host_run
    doc.results[host_result.id] = host_result

    host_running = service.add_job(
        doc, label="uep_source_03", workflow_stage=WorkflowStage.UEP, calc_type="castep_uep_source"
    )
    host_running.execution_target = "cluster"
    host_running.remote_job_id = "12345"
    set_job_state(host_running, "running")

    for job in (host_completed, host_running):
        folder = root / job.label
        folder.mkdir(parents=True)
        (folder / f"{job.label}.cell").write_text("cell", encoding="utf-8")
    (root / host_completed.label / f"{host_completed.label}.den_fmt").write_text(
        "host density", encoding="utf-8"
    )

    service.register_uep_definition(
        doc,
        input_structure_id=host.id,
        parameters=config_payload,
        output_directory=root,
        job_ids_by_label={
            "source_02": str(host_completed.id),
            "source_03": str(host_running.id),
        },
    )

    relaxed_failed = service.add_job(
        doc,
        label="uep_source_02_2",
        workflow_stage=WorkflowStage.UEP,
        calc_type="castep_uep_source",
    )
    set_job_state(relaxed_failed, "failed")
    (root / relaxed_failed.label).mkdir(parents=True)
    (root / relaxed_failed.label / f"{relaxed_failed.label}.cell").write_text(
        "cell", encoding="utf-8"
    )

    relaxed_def = service.register_uep_definition(
        doc,
        input_structure_id=relaxed_a.id,
        parameters=config_payload,
        output_directory=root,
        job_ids_by_label={"source_02": str(relaxed_failed.id)},
    )
    doc.ui_state["active_uep_definition_id"] = str(relaxed_def.id)
    doc.ui_state["uep_form"] = {
        "name_prefix": "uep",
        "selected_source_structure_id": str(relaxed_a.id),
        "rows": [
            {"label": "source_02", "parameter_values": {}, "added_advanced": []},
            {"label": "source_03", "parameter_values": {}, "added_advanced": []},
        ],
    }
    service.save_project(doc)
    return doc, host, relaxed_a, relaxed_b, host_completed, host_running, relaxed_failed


def _uep_row_statuses(view) -> list[str]:
    table = view._table
    return [table.item(row, view._STATUS_COLUMN).text() for row in range(table.rowCount())]


def _choose_source_structure(window, structure: Structure, qapp) -> None:
    combo = window._uep_view._source_structure_combo
    index = combo.findData(str(structure.id))
    assert index >= 0
    combo.setCurrentIndex(index)
    qapp.processEvents()


def test_switching_uep_source_structure_updates_row_states_and_survives_reopen(
    qapp, main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.app.main_window import MainWindow

    doc, host, relaxed_a, relaxed_b, host_completed, host_running, relaxed_failed = (
        _multi_source_uep_project(tmp_path)
    )
    window = main_window
    reopened_host = MainWindow()
    reopened_empty = MainWindow()
    try:
        assert window.open_project(doc.project_root)
        assert window.show_page("uep")
        qapp.processEvents()
        view = window._uep_view

        # Reopened on relaxed_a: shows relaxed_a's states (failed, ready).
        assert view.selected_source_structure_id() == str(relaxed_a.id)
        assert _uep_row_statuses(view) == ["failed", "ready"]
        assert view._table.cellWidget(0, view._WIZARD_COLUMN).isEnabled() is False
        assert view._run_local_button.isEnabled() is True

        # Switch back to host: shows host's completed and running rows, and disables Run.
        _choose_source_structure(window, host, qapp)
        assert _uep_row_statuses(view) == ["completed", "running"]
        assert view._table.item(0, view._TOTAL_ENERGY_COLUMN).text() == "-21.250000"
        assert view._table.cellWidget(0, view._WIZARD_COLUMN).isEnabled() is True
        assert view._run_local_button.isEnabled() is False

        # Cancel on relaxed_a must not touch host's running source_03 job; on host it cancels it.
        cancelled: list[list[object]] = []
        monkeypatch.setattr(
            window._jobs,
            "cancel_jobs",
            lambda jobs: cancelled.append([job.id for job in jobs]),
        )
        _choose_source_structure(window, relaxed_a, qapp)
        assert window._uep_controller.jobs_for_keys(["source_03"]) == []
        assert window._uep_controller.jobs_for_keys(["source_02"]) == [
            window._document.jobs[relaxed_failed.id]
        ]

        _choose_source_structure(window, host, qapp)
        view.cancel_requested.emit(["source_03"])
        assert cancelled == [[host_running.id]]

        # Save while on host and reopen in a fresh window: host's states show at once.
        window._save_project()
        assert reopened_host.open_project(doc.project_root)
        assert reopened_host.show_page("uep")
        qapp.processEvents()
        assert reopened_host._uep_view.selected_source_structure_id() == str(host.id)
        assert _uep_row_statuses(reopened_host._uep_view) == ["completed", "running"]
        assert (
            reopened_host._uep_view._table.cellWidget(
                0, reopened_host._uep_view._WIZARD_COLUMN
            ).isEnabled()
            is True
        )
        assert reopened_host._uep_controller.active_job_ids() == {
            host_completed.id,
            host_running.id,
            relaxed_failed.id,
        }

        # Switch to relaxed_b (no UEP definition yet): all rows show ready, wizard disabled, Run enabled.
        _choose_source_structure(window, relaxed_b, qapp)
        assert _uep_row_statuses(view) == ["ready", "ready"]
        assert view._table.item(0, view._TOTAL_ENERGY_COLUMN).text() == ""
        assert view._table.cellWidget(0, view._WIZARD_COLUMN).isEnabled() is False
        assert view._run_local_button.isEnabled() is True

        # Save while on relaxed_b and reopen: still ready, never showing host's or relaxed_a's jobs.
        window._save_project()
        assert reopened_empty.open_project(doc.project_root)
        assert reopened_empty.show_page("uep")
        qapp.processEvents()
        assert reopened_empty._uep_view.selected_source_structure_id() == str(relaxed_b.id)
        assert _uep_row_statuses(reopened_empty._uep_view) == ["ready", "ready"]
    finally:
        reopened_empty.close()
        reopened_host.close()
        window.close()


def test_running_and_removing_same_uep_row_across_source_structures_in_main_window(
    qapp, main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.support.main_window import fake_local_submission
    from tests.support.qt import click_button, select_table_rows

    doc, host, _relaxed_a, relaxed_b, host_completed, _host_running, relaxed_failed = (
        _multi_source_uep_project(tmp_path)
    )
    window = main_window
    try:
        assert window.open_project(doc.project_root)
        assert window.show_page("uep")
        qapp.processEvents()
        view = window._uep_view

        # Switch to relaxed_b (no UEP definition yet) and run source_02 locally.
        _choose_source_structure(window, relaxed_b, qapp)
        assert _uep_row_statuses(view) == ["ready", "ready"]

        submitted = fake_local_submission(window, monkeypatch)
        select_table_rows(view._table, [0])
        click_button(view._run_local_button)
        qapp.processEvents()

        assert len(submitted) == 1
        (relaxed_b_job,) = submitted[0]
        assert relaxed_b_job.id not in {host_completed.id, relaxed_failed.id}
        assert relaxed_b_job.label not in {host_completed.label, relaxed_failed.label}
        # Host's completed density file is untouched.
        host_den = (
            doc.project_root
            / "files"
            / "uep"
            / host_completed.label
            / f"{host_completed.label}.den_fmt"
        )
        assert host_den.read_text(encoding="utf-8") == "host density"

        # Switching back to host still shows host's completed source_02.
        _choose_source_structure(window, host, qapp)
        assert _uep_row_statuses(view) == ["completed", "running"]

        # Removing source_02 while on relaxed_b still removes its jobs across EVERY source structure.
        from mufinder.app import workflow_table_utils

        _choose_source_structure(window, relaxed_b, qapp)
        file_questions: list[str] = []
        monkeypatch.setattr(
            workflow_table_utils,
            "confirm_choice",
            lambda _parent, _title, text, *_args, **_kwargs: (
                file_questions.append(str(text)) or "delete"
            ),
        )
        confirmed = _confirm_and_remove_first_uep_row(window, monkeypatch)
        assert confirmed
        assert len(file_questions) == 3
        for job_id in (host_completed.id, relaxed_failed.id, relaxed_b_job.id):
            assert job_id not in window._document.jobs
        assert [row["label"] for row in view.collect_state()["rows"]] == ["source_03"]
    finally:
        window.close()


def test_editing_row_on_unconfigured_source_keeps_hosts_recorded_settings_on_switch_back(
    qapp, main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QComboBox

    from mufinder.castep_io.types import ValueWithUnit
    from tests.support.job_tables import answer_parameter_dialogs
    from tests.support.qt import click_button

    doc, host, _relaxed_a, relaxed_b, _host_completed, _host_running, _relaxed_failed = (
        _multi_source_uep_project(tmp_path)
    )
    # Record explicit 400 eV unit-cell settings on the host definition.
    host_def = next(
        definition
        for definition in doc.calculations.values()
        if definition.input_structure_ids == [host.id]
    )
    host_def.parameters["configuration"] = serialize_uep_config(
        UepConfig(
            name_prefix="uep",
            rows=(
                UepSourceRow(
                    label="source_02",
                    supercell_matrix=None,
                    parameter_values={
                        "cut_off_energy": ValueWithUnit(400.0, "eV"),
                        "elec_energy_tol": ValueWithUnit(1e-6, "eV"),
                        "symmetry_generate": True,
                    },
                ),
                UepSourceRow(label="source_03"),
            ),
        )
    )
    ProjectService().save_project(doc)

    window = main_window
    try:
        assert window.open_project(doc.project_root)
        assert window.show_page("uep")
        qapp.processEvents()
        view = window._uep_view

        # Switch to unconfigured relaxed_b and edit source_02's supercell and cutoff.
        _choose_source_structure(window, relaxed_b, qapp)
        row_id = view._row_id_at(0)
        assert row_id is not None
        view.set_row_supercell(row_id, ((2, 0, 0), (0, 2, 0), (0, 0, 1)))
        view._row_parameter_values[row_id] = {"cut_off_energy": ValueWithUnit(650.0, "eV")}
        view._refresh_all_rows()

        # Switch back to host: completed source_02 shows Unit cell and inspects 400 eV.
        _choose_source_structure(window, host, qapp)
        combo = view._table.cellWidget(0, view._SUPERCELL_COLUMN)
        assert isinstance(combo, QComboBox)
        assert combo.currentText() == "Unit cell"
        assert combo.isEnabled() is False

        inspected: list[dict[str, object]] = []
        answer_parameter_dialogs(
            monkeypatch,
            on_open=lambda dialog: inspected.append(dialog.collect_values()),
            accept=False,
        )
        click_button(view._table.cellWidget(0, view._CONFIGURE_COLUMN))
        assert inspected[0]["cut_off_energy"] == ValueWithUnit(400.0, "eV")

        # Switching back to relaxed_b keeps the edited 2x2x1 / 650 eV draft.
        _choose_source_structure(window, relaxed_b, qapp)
        assert combo.currentText() == "2x2x1"
        assert combo.isEnabled() is True
    finally:
        window.close()


def test_removing_ready_uep_row_discloses_hidden_jobs_on_other_structures(
    qapp, main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    from PySide6.QtWidgets import QPushButton

    from mufinder.app import workflow_table_utils
    from tests.support.qt import click_button, select_table_rows

    doc, _host, _relaxed_a, relaxed_b, _host_completed, _host_running, _relaxed_failed = (
        _multi_source_uep_project(tmp_path)
    )
    # Remove local folders so the confirmation prompt is the only warning before deletion.
    shutil.rmtree(doc.project_root / "files" / "uep")

    window = main_window
    try:
        assert window.open_project(doc.project_root)
        assert window.show_page("uep")
        qapp.processEvents()
        view = window._uep_view

        _choose_source_structure(window, relaxed_b, qapp)
        assert _uep_row_statuses(view) == ["ready", "ready"]

        confirmations: list[dict[str, object]] = []
        monkeypatch.setattr(
            workflow_table_utils,
            "confirm_destructive",
            lambda _parent, title, text, detail="", *_args, **_kwargs: (
                confirmations.append({"title": title, "text": text, "detail": detail}) or False
            ),
        )
        (remove_button,) = [
            button
            for button in view.findChildren(QPushButton)
            if button.text() == "Remove selected"
        ]

        # source_02 displays ready on relaxed_b, but owns 2 submitted jobs (host + relaxed_a).
        select_table_rows(view._table, [0])
        click_button(remove_button)
        assert confirmations[-1]["detail"] == "2 submitted jobs will be removed."

        # source_03 displays ready on relaxed_b, but owns 1 running job on host.
        select_table_rows(view._table, [1])
        click_button(remove_button)
        assert confirmations[-1]["detail"] == "1 job is queued or running and will be cancelled."
    finally:
        window.close()


def test_switching_uep_source_structure_updates_dashboard_resubmit_button(
    qapp, main_window, tmp_path: Path
) -> None:
    from PySide6.QtWidgets import QPushButton

    doc, host, relaxed_a, _relaxed_b, _host_completed, _host_running, relaxed_failed = (
        _multi_source_uep_project(tmp_path)
    )
    window = main_window
    try:
        assert window.open_project(doc.project_root)
        assert window.show_page("uep")
        qapp.processEvents()

        def _resubmit_button_enabled(job_id) -> bool:
            dashboard = window._job_dashboard
            table = dashboard.table
            for row in range(table.rowCount()):
                if dashboard.row_job_id(table.item(row, 0)) != job_id:
                    continue
                cell = table.cellWidget(row, dashboard.ACTION_COLUMN)
                assert cell is not None
                (button,) = [
                    btn for btn in cell.findChildren(QPushButton) if btn.text() == "Resubmit…"
                ]
                return button.isEnabled()
            raise AssertionError(f"Job {job_id} not found in dashboard")

        # Started on relaxed_a: relaxed_failed is resubmittable.
        assert _resubmit_button_enabled(relaxed_failed.id) is True

        # Switch to host: Dashboard redraws and disables Resubmit… for relaxed_failed.
        _choose_source_structure(window, host, qapp)
        assert _resubmit_button_enabled(relaxed_failed.id) is False

        # Switch back to relaxed_a: Resubmit… becomes enabled again.
        _choose_source_structure(window, relaxed_a, qapp)
        assert _resubmit_button_enabled(relaxed_failed.id) is True
    finally:
        window.close()


def test_reopening_stale_active_uep_definition_or_removed_source_resolves_cleanly(
    qapp, main_window, tmp_path: Path
) -> None:
    from uuid import uuid4

    from mufinder.app.main_window import MainWindow

    doc, host, _relaxed_a, relaxed_b, _host_completed, _host_running, _relaxed_failed = (
        _multi_source_uep_project(tmp_path)
    )
    host_def = next(
        definition
        for definition in doc.calculations.values()
        if definition.input_structure_ids == [host.id]
    )
    service = ProjectService()
    # Case A: stale active_uep_definition_id points at host while selected source is relaxed_b.
    doc.ui_state["active_uep_definition_id"] = str(host_def.id)
    doc.ui_state["uep_form"]["selected_source_structure_id"] = str(relaxed_b.id)
    service.save_project(doc)

    reopened = MainWindow()
    try:
        assert main_window.open_project(doc.project_root)
        assert main_window.show_page("uep")
        qapp.processEvents()
        assert main_window._uep_view.selected_source_structure_id() == str(relaxed_b.id)
        assert _uep_row_statuses(main_window._uep_view) == ["ready", "ready"]

        # Case B: selected source structure was removed while active key names relaxed_a.
        relaxed_def = next(
            definition
            for definition in doc.calculations.values()
            if definition.input_structure_ids != [host.id]
        )
        doc.ui_state["active_uep_definition_id"] = str(relaxed_def.id)
        doc.ui_state["uep_form"]["selected_source_structure_id"] = str(uuid4())
        service.save_project(doc)

        assert reopened.open_project(doc.project_root)
        assert reopened.show_page("uep")
        qapp.processEvents()
        assert reopened._uep_view.selected_source_structure_id() == str(host.id)
        assert _uep_row_statuses(reopened._uep_view) == ["completed", "running"]
    finally:
        reopened.close()
        main_window.close()


def test_renaming_uep_row_from_unconfigured_structure_rekeys_all_source_definitions(
    qapp, main_window, tmp_path: Path
) -> None:
    doc, host, relaxed_a, relaxed_b, host_completed, _host_running, relaxed_failed = (
        _multi_source_uep_project(tmp_path)
    )
    window = main_window
    try:
        assert window.open_project(doc.project_root)
        assert window.show_page("uep")
        qapp.processEvents()
        view = window._uep_view

        # Switch to relaxed_b where source_02 is ready/editable, and rename it.
        _choose_source_structure(window, relaxed_b, qapp)
        item = view._table.item(0, view._LABEL_COLUMN)
        assert item is not None
        item.setText("source_renamed")
        qapp.processEvents()

        # Both host and relaxed_a definitions moved their bindings to source_renamed.
        _choose_source_structure(window, host, qapp)
        assert _uep_row_statuses(view) == ["completed", "running"]
        assert window._uep_controller.jobs_for_keys(["source_renamed"]) == [
            window._document.jobs[host_completed.id]
        ]

        _choose_source_structure(window, relaxed_a, qapp)
        assert _uep_row_statuses(view) == ["failed", "ready"]
        assert window._uep_controller.jobs_for_keys(["source_renamed"]) == [
            window._document.jobs[relaxed_failed.id]
        ]
    finally:
        window.close()


def test_duplicate_label_uep_ownership_uses_draft_settings_not_recorded_override(
    qapp, main_window, tmp_path: Path
) -> None:
    from PySide6.QtCore import Qt

    from mufinder.castep_io.types import ValueWithUnit
    from tests.support.controllers import muon_host_document

    service = ProjectService()
    doc, host = muon_host_document(service, tmp_path)
    root = doc.project_root / "files" / "uep"

    # Saved definition ran source_01 at 400 eV; saved form repeats source_01
    # with row 0 matching 400 eV (the owner) and row 1 holding 650 eV (the repeat).
    host_completed = service.add_job(
        doc,
        label="uep_source_01",
        workflow_stage=WorkflowStage.UEP,
        calc_type="castep_uep_source",
    )
    set_job_state(host_completed, JobStatus.COMPLETED)
    ran_params = {
        "cut_off_energy": ValueWithUnit(400.0, "eV"),
        "elec_energy_tol": ValueWithUnit(1e-6, "eV"),
        "symmetry_generate": True,
        "task": "SINGLEPOINT",
        "write_formatted_density": True,
    }
    service.register_uep_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_uep_config(
            UepConfig(
                name_prefix="uep",
                rows=(UepSourceRow(label="source_01", parameter_values=ran_params),),
            )
        ),
        output_directory=root,
        job_ids_by_label={"source_01": str(host_completed.id)},
    )
    doc.ui_state["uep_form"] = {
        "name_prefix": "uep",
        "rows": [
            {
                "label": "source_01",
                "supercell_matrix": None,
                "parameter_values": {"cut_off_energy": {"value": 400.0, "unit": "eV"}},
                "added_advanced": [],
            },
            {
                "label": "source_01",
                "supercell_matrix": None,
                "parameter_values": {"cut_off_energy": {"value": 650.0, "unit": "eV"}},
                "added_advanced": [],
            },
        ],
        "selected_source_structure_id": str(host.id),
    }
    service.save_project(doc)

    window = main_window
    try:
        assert window.open_project(doc.project_root)
        assert window.show_page("uep")
        qapp.processEvents()
        view = window._uep_view

        owner_item = view._table.item(0, view._LABEL_COLUMN)
        repeat_item = view._table.item(1, view._LABEL_COLUMN)
        assert owner_item is not None and repeat_item is not None
        assert not (owner_item.flags() & Qt.ItemFlag.ItemIsEditable)
        assert bool(repeat_item.flags() & Qt.ItemFlag.ItemIsEditable)

        # Renaming the non-owner repeat keeps the completed job attached to row 0.
        repeat_item.setText("source_02")
        qapp.processEvents()

        assert _uep_row_statuses(view) == ["completed", "ready"]
        assert window._uep_controller.jobs_for_keys(["source_01"]) == [
            window._document.jobs[host_completed.id]
        ]
        assert window._uep_controller.jobs_for_keys(["source_02"]) == []
        assert view._table.item(0, view._LABEL_COLUMN).text() == "source_01"
        assert view._table.item(1, view._LABEL_COLUMN).text() == "source_02"
    finally:
        window.close()


def test_legacy_duplicate_uep_definition_leaves_repeat_editable_and_repairable(
    qapp, main_window, tmp_path: Path
) -> None:
    from PySide6.QtCore import Qt

    from mufinder.castep_io.types import ValueWithUnit
    from tests.support.controllers import muon_host_document

    service = ProjectService()
    doc, host = muon_host_document(service, tmp_path)
    root = doc.project_root / "files" / "uep"

    # Legacy definition itself lists source_01 twice with different settings and one completed job.
    host_completed = service.add_job(
        doc,
        label="uep_source_01",
        workflow_stage=WorkflowStage.UEP,
        calc_type="castep_uep_source",
    )
    set_job_state(host_completed, JobStatus.COMPLETED)
    common = {
        "elec_energy_tol": ValueWithUnit(1e-6, "eV"),
        "symmetry_generate": True,
        "task": "SINGLEPOINT",
        "write_formatted_density": True,
    }
    service.register_uep_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_uep_config(
            UepConfig(
                name_prefix="uep",
                rows=(
                    UepSourceRow(
                        label="source_01",
                        parameter_values={**common, "cut_off_energy": ValueWithUnit(400.0, "eV")},
                    ),
                    UepSourceRow(
                        label="source_01",
                        parameter_values={**common, "cut_off_energy": ValueWithUnit(650.0, "eV")},
                    ),
                ),
            )
        ),
        output_directory=root,
        job_ids_by_label={"source_01": str(host_completed.id)},
    )
    doc.ui_state["uep_form"] = {
        "name_prefix": "uep",
        "rows": [
            {
                "label": "source_01",
                "supercell_matrix": None,
                "parameter_values": {"cut_off_energy": {"value": 400.0, "unit": "eV"}},
                "added_advanced": [],
            },
            {
                "label": "source_01",
                "supercell_matrix": None,
                "parameter_values": {"cut_off_energy": {"value": 650.0, "unit": "eV"}},
                "added_advanced": [],
            },
        ],
        "selected_source_structure_id": str(host.id),
    }
    service.save_project(doc)

    window = main_window
    try:
        assert window.open_project(doc.project_root)
        assert window.show_page("uep")
        qapp.processEvents()
        view = window._uep_view

        first_item = view._table.item(0, view._LABEL_COLUMN)
        second_item = view._table.item(1, view._LABEL_COLUMN)
        assert first_item is not None and second_item is not None
        assert bool(second_item.flags() & Qt.ItemFlag.ItemIsEditable)

        # Repairing the duplicate by renaming the second row keeps the job on source_01
        # and locks the surviving owner once the label is unique.
        second_item.setText("source_02")
        qapp.processEvents()

        assert _uep_row_statuses(view) == ["completed", "ready"]
        assert not (view._table.item(0, view._LABEL_COLUMN).flags() & Qt.ItemFlag.ItemIsEditable)
        assert bool(view._table.item(1, view._LABEL_COLUMN).flags() & Qt.ItemFlag.ItemIsEditable)
        assert window._uep_controller.jobs_for_keys(["source_01"]) == [
            window._document.jobs[host_completed.id]
        ]
        assert window._uep_controller.jobs_for_keys(["source_02"]) == []
    finally:
        window.close()


def test_uep_scope_remove_prompt_discloses_hidden_jobs_across_source_structures(
    qapp, main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.app import selection_snapshot as selection_snapshot_module
    from mufinder.app.selection_snapshot import SelectionScope
    from tests.support.qt import select_table_rows

    doc, _host, _relaxed_a, relaxed_b, host_completed, host_running, relaxed_failed = (
        _multi_source_uep_project(tmp_path)
    )
    window = main_window
    try:
        assert window.open_project(doc.project_root)
        assert window.show_page("uep")
        qapp.processEvents()
        view = window._uep_view

        _choose_source_structure(window, relaxed_b, qapp)
        assert _uep_row_statuses(view) == ["ready", "ready"]

        seen: list[str] = []

        def _ask(*_args, **kwargs):
            seen.append(str(kwargs.get("detail", "")))
            return SelectionScope.CANCEL

        monkeypatch.setattr(selection_snapshot_module, "ask_selection_scope", _ask)

        select_table_rows(view._table, (0, 1))
        remove_button = view._table.cellWidget(0, view._REMOVE_COLUMN)
        remove_button.selection_snapshot_rows = (0, 1)
        remove_button.clicked.emit()

        # source_02 has 2 hidden settled jobs (host completed + relaxed_a failed);
        # source_03 has 1 hidden running job (host running).
        assert seen == [
            "With 'All 2 selected rows', 1 job is queued or running and will be cancelled. "
            "2 submitted jobs will be removed.\n"
            "With 'This row only', 2 submitted jobs will be removed."
        ]
        assert host_completed.id in window._document.jobs
        assert host_running.id in window._document.jobs
        assert relaxed_failed.id in window._document.jobs
    finally:
        window.close()
