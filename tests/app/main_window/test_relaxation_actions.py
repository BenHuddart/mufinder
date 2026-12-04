"""Pristine relaxation actions in the main window."""

from __future__ import annotations

from mufinder.app.relaxation_types import MuonRelaxationRow
from mufinder.services.job_monitoring import job_status_word
from datetime import UTC, datetime, timedelta
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import numpy as np
from PySide6.QtCore import QCoreApplication, Qt, QTimer
import pytest

import mufinder.app.main_window as main_window_module
from mufinder.app import workflow_table_utils
from mufinder.app.workflow_table_utils import confirm_choice as _real_confirm_choice
import mufinder.services.job_artifacts as job_artifacts_module
import mufinder.services.local_runner as local_runner_module
from mufinder.app.workflow_controllers.base import output_predates_run
from mufinder.castep_io.output_parser import CastepResult
from mufinder.app.main_window import MainWindow
from mufinder.app.relaxation_types import PristineRelaxationRow
from mufinder.app.workflow_config_codecs import (
    deserialize_pristine_relaxation_config,
    pristine_relaxation_row_signature,
    serialize_pristine_relaxation_config,
)
from mufinder.domain.enums import JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import CalculationRun, ComparisonTable, Job, Result, Structure
from mufinder.science.supercell_matching import normalize_for_comparison
from mufinder.services.job_file_cleanup import JobFileCleanup
from mufinder.services.local_runner import LocalJobRunner
from mufinder.services.project_service import ProjectService
from mufinder.services.project_summary import pristine_relaxation_complete

from tests.support.controllers import pristine_sync_definition
from tests.support.jobs import set_job_state
from tests.support.main_window import open_project_with_host
from tests.support.qt import answer_next_message_box, record_warnings


def test_main_window_local_finish_pristine_relaxation_uses_first_three_lattice_parameters(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "local_finish_pristine_relax.mufinder", "LocalFinishPristineRelax"
    )

    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id

    job = service.add_job(
        doc,
        label="pristine_relax_row1",
        workflow_stage=main_window_module.WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.RUNNING
    run = CalculationRun(job_id=job.id, run_index=1, status=JobStatus.ACTIVE)
    doc.runs[run.id] = run
    window._document = doc
    window._active_run_by_job[job.id] = run.id

    output_dir = doc.project_root / "files" / "pristine_relaxation" / job.label
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{job.label}-out.cell").write_text("dummy", encoding="utf-8")

    # The relaxed -out.cell is parsed once by the off-thread collector
    # (mufinder.services.job_artifacts), so patch the collector's parse helpers
    # rather than main_window's (which no longer parses secondary outputs).
    monkeypatch.setattr(
        job_artifacts_module,
        "parse_cell_file",
        lambda _path, **_kwargs: SimpleNamespace(
            lattice_vectors=((5.1, 0.0, 0.0), (0.0, 5.2, 0.0), (0.0, 0.0, 5.3)),
            species=("Si",),
            fractional_positions=((0.0, 0.0, 0.0),),
            atomic_spins=None,
        ),
    )
    monkeypatch.setattr(
        job_artifacts_module,
        "lattice_parameters",
        lambda _vectors: (5.1, 5.2, 5.3, 90.0, 90.0, 90.0),
    )

    parsed = CastepResult(
        completed=True,
        total_energy=-11.0,
        warnings=(),
        geom_converged=True,
    )
    window._jobs._on_local_job_finished(job.id, parsed)

    assert job.status == JobStatus.COMPLETED
    assert run.status == JobStatus.COMPLETED
    assert run.result_id is not None
    result = doc.results[run.result_id]
    assert result.data["lattice_a"] == pytest.approx(5.1)
    assert result.data["lattice_b"] == pytest.approx(5.2)
    assert result.data["lattice_c"] == pytest.approx(5.3)
    assert len(result.derived_structure_ids) == 1
    window.close()


def test_main_window_local_finish_pristine_relaxation_missing_out_cell_fails_job(
    main_window, tmp_path: Path
) -> None:
    """PristineRelaxationController.validate_artifacts, dispatched from
    _on_local_job_finished, must fail a pristine job whose relaxed structure
    output is absent BEFORE build_result is ever reached."""

    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "pristine_missing_out.mufinder", "PristineMissingOut")

    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id

    job = service.add_job(
        doc,
        label="pristine_relax_row1",
        workflow_stage=main_window_module.WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.RUNNING
    run = CalculationRun(job_id=job.id, run_index=1, status=JobStatus.ACTIVE)
    doc.runs[run.id] = run
    window._document = doc
    window._active_run_by_job[job.id] = run.id

    # Output directory exists but the relaxed -out.cell was NOT written.
    output_dir = doc.project_root / "files" / "pristine_relaxation" / job.label
    output_dir.mkdir(parents=True, exist_ok=True)

    parsed = CastepResult(
        completed=True,
        total_energy=-11.0,
        warnings=(),
        geom_converged=True,  # clears the geom prologue so we reach the out.cell guard
    )
    window._jobs._on_local_job_finished(job.id, parsed)

    assert job_status_word(job) == "failed"
    assert run.result_id is None
    assert not any(
        structure.origin == "pristine_relaxation" for structure in doc.structures.values()
    )
    window.close()


_PRISTINE_OUT_CELL_FIRST = """
%BLOCK LATTICE_CART
ang
5.1 0.0 0.0
0.0 5.2 0.0
0.0 0.0 5.3
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Si 0.0 0.0 0.0
%ENDBLOCK POSITIONS_FRAC
"""


_PRISTINE_OUT_CELL_CONTINUED = """
%BLOCK LATTICE_CART
ang
5.4 0.0 0.0
0.0 5.5 0.0
0.0 0.0 5.6
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Si 0.01 0.02 0.03
%ENDBLOCK POSITIONS_FRAC
"""


def _pristine_relaxation_job_fixture(
    window: MainWindow, service: ProjectService, tmp_path: Path, name: str
):
    """Build a document with one running pristine-relaxation job and its output dir."""

    doc = service.create_project(tmp_path / f"{name}.mufinder", name)
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id

    job = service.add_job(
        doc,
        label="pristine_relax_row1",
        workflow_stage=main_window_module.WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    window._document = doc
    output_dir = doc.project_root / "files" / "pristine_relaxation" / job.label
    output_dir.mkdir(parents=True, exist_ok=True)
    return doc, host, job, output_dir


def _start_pristine_run(window: MainWindow, service: ProjectService, doc, job, run_index: int):
    """Take ``job`` through submit → start and register a fresh active run."""

    service.submit_job(job)
    service.mark_job_active(job, JobActivity.RUNNING)
    run = CalculationRun(job_id=job.id, run_index=run_index, status=JobStatus.ACTIVE)
    run.started_at = job.started_at
    doc.runs[run.id] = run
    window._active_run_by_job[job.id] = run.id
    return run


def test_main_window_local_finish_relaxation_stale_out_cell_fails_job(
    main_window, tmp_path: Path
) -> None:
    """A continued run that dies before writing a new ``-out.cell`` leaves the
    PREVIOUS run's file in the re-used job directory, where the completion path
    would happily validate it as this run's geometry. The relaxation
    controller's stale-output check fails the job instead, so no result is built from a superseded file."""

    window = main_window
    service = ProjectService()
    doc, _host, job, output_dir = _pristine_relaxation_job_fixture(
        window, service, tmp_path, "StaleOutCell"
    )

    # The previous run's relaxed structure, left behind in the re-used directory.
    (output_dir / f"{job.label}-out.cell").write_text(_PRISTINE_OUT_CELL_FIRST, encoding="utf-8")
    run = _start_pristine_run(window, service, doc, job, run_index=2)
    # This run started well after that file was written.
    run.started_at = datetime.now(UTC) + timedelta(minutes=5)

    parsed = CastepResult(
        completed=True,
        total_energy=-11.0,
        warnings=(),
        geom_converged=True,  # clears the geom prologue so we reach the stale guard
    )
    window._jobs._on_local_job_finished(job.id, parsed)

    assert job_status_word(job) == "failed"
    assert "predates this run" in (job.error_message or "")
    assert run.result_id is None
    assert not any(
        structure.origin == "pristine_relaxation" for structure in doc.structures.values()
    )
    window.close()


def test_main_window_stale_output_guard_skips_jobs_with_no_start_time(tmp_path: Path) -> None:
    """The guard fails open. A job the poller never observed running has no
    ``started_at`` to compare against, so its output is accepted rather than a
    job being failed on no evidence. Sub-slack differences are also accepted, so
    filesystem mtime granularity cannot false-fail a fresh output."""

    path = tmp_path / "seed-out.cell"
    path.write_text("cell", encoding="utf-8")
    written = datetime.fromtimestamp(path.stat().st_mtime, UTC)

    assert output_predates_run(path, None) is False
    assert output_predates_run(None, written) is False
    # Written after the run started, and written a hair before it: both fresh.
    assert output_predates_run(path, written - timedelta(minutes=5)) is False
    assert output_predates_run(path, written + timedelta(seconds=1)) is False
    # A whole run older: stale.
    assert output_predates_run(path, written + timedelta(minutes=5)) is True
    # An unreadable path is not evidence of staleness either.
    assert output_predates_run(tmp_path / "absent", written) is False


def test_main_window_pristine_relaxation_recompletion_keeps_trail_and_references(
    main_window, tmp_path: Path
) -> None:
    """Drive a full continue → running → re-complete cycle through the real
    completion path.

    The pristine-relaxation workflow-trail milestone is table-driven
    (``pristine_relaxation_complete`` reads ``document.comparison_tables``),
    **not** job-driven, so it stays complete across the whole cycle — continuing a
    job neither un-completes nor re-completes it. What the cycle really has to
    protect is the reference that milestone stands for: the comparison table's
    ``dft_structure_ids`` must still resolve, which holds only because the second
    completion updates the derived structure in place instead of minting a new one.
    """

    window = main_window
    service = ProjectService()
    doc, host, job, output_dir = _pristine_relaxation_job_fixture(
        window, service, tmp_path, "PristineRecompletion"
    )
    parsed = CastepResult(completed=True, total_energy=-11.0, warnings=(), geom_converged=True)

    run_one = _start_pristine_run(window, service, doc, job, run_index=1)
    (output_dir / f"{job.label}-out.cell").write_text(_PRISTINE_OUT_CELL_FIRST, encoding="utf-8")
    window._jobs._on_local_job_finished(job.id, parsed)

    assert job.status == JobStatus.COMPLETED
    first_result = doc.results[run_one.result_id]
    derived_id = first_result.derived_structure_ids[0]
    structure_count = len(doc.structures)

    # A comparison table built from that first completion.
    table = ComparisonTable(
        label="Comparison 1",
        experimental_structure_id=host.id,
        dft_structure_ids=[derived_id],
        dft_labels=[job.label],
    )
    service.add_comparison_table(doc, table)
    assert pristine_relaxation_complete(doc) is True

    # Continue the completed job and start its second run.
    service.prepare_job_continuation(job)
    assert job.status == JobStatus.DEFINED
    run_two = _start_pristine_run(window, service, doc, job, run_index=2)
    assert job_status_word(job) == "running"
    # Table-driven, so the milestone does not dip while the continued job runs.
    assert pristine_relaxation_complete(doc) is True

    (output_dir / f"{job.label}-out.cell").write_text(
        _PRISTINE_OUT_CELL_CONTINUED, encoding="utf-8"
    )
    window._jobs._on_local_job_finished(job.id, parsed)

    assert job.status == JobStatus.COMPLETED
    assert pristine_relaxation_complete(doc) is True

    # One derived structure, same id, refreshed geometry; both Results agree.
    second_result = doc.results[run_two.result_id]
    assert second_result.id != first_result.id
    assert second_result.derived_structure_ids == [derived_id]
    assert len(doc.structures) == structure_count
    assert second_result.data["lattice_a"] == pytest.approx(5.4)
    derived = doc.structures[derived_id]
    assert derived.lattice_vectors == [[5.4, 0.0, 0.0], [0.0, 5.5, 0.0], [0.0, 0.0, 5.6]]

    # The comparison table's reference survived the cycle intact.
    assert table.dft_structure_ids == [derived_id]
    assert service.validate_document(doc) == []
    window.close()


def _pristine_kpoint_document(tmp_path: Path, name: str):
    service = ProjectService()
    doc = service.create_project(tmp_path / f"{name}.mufinder", name)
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
    return doc


def _supercell_row(label: str):
    return PristineRelaxationRow(
        label=label,
        fix_all_cell=False,
        supercell_matrix=((2, 0, 0), (0, 1, 0), (0, 0, 1)),
        parameter_values={},
    )


def _refuse_message_boxes(monkeypatch: pytest.MonkeyPatch) -> None:
    def _exec(box) -> int:
        raise AssertionError(f"Unexpected message box: {box.text()}")

    monkeypatch.setattr(main_window_module.QMessageBox, "exec", _exec)


def _fake_local_submission(window, monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Stand in for the local backend, reporting through the window's status wording."""

    submitted: list[list[str]] = []

    def _submit(jobs, **_extras) -> None:
        submitted.append([job.label for job in jobs])
        window.statusBar().showMessage(
            window._with_kpoint_status_note(f"Submitted {len(jobs)} local jobs")
        )

    monkeypatch.setattr(window._jobs, "submit_jobs_locally", _submit)
    return submitted


def _rows_in_a_supercell(window, count: int):
    view = window._pristine_relaxation_view
    host = window._document.structures[window._document.project.host_structure_id]
    view.set_host_lattice(host.lattice_vectors)
    for row in range(count):
        view._add_row()
        view.set_row_supercell(view._row_id_at(row), ((2, 0, 0), (0, 1, 0), (0, 0, 1)))
    return view


def test_running_supercell_rows_reports_rescaled_grids_in_the_status_bar(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    window._document = _pristine_kpoint_document(tmp_path, "PristineMsg")
    _refuse_message_boxes(monkeypatch)
    submitted = _fake_local_submission(window, monkeypatch)
    view = _rows_in_a_supercell(window, 4)

    view._run_local_selected_rows()

    assert len(submitted) == 1
    assert (
        window.statusBar().currentMessage()
        == "Submitted 4 local jobs; K-point grid rescaled for 4 rows"
    )
    window.close()


def test_rescaled_grid_note_counts_only_the_rows_being_run(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    window._document = _pristine_kpoint_document(tmp_path, "PristineOne")
    _refuse_message_boxes(monkeypatch)
    _fake_local_submission(window, monkeypatch)
    view = _rows_in_a_supercell(window, 4)

    view._table.selectRow(1)
    view._run_local_selected_rows()

    assert (
        window.statusBar().currentMessage()
        == "Submitted 1 local jobs; K-point grid rescaled for 1 row"
    )
    window.close()


def test_rescaled_grid_note_does_not_reach_a_later_submission(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    window._document = _pristine_kpoint_document(tmp_path, "PristineOnce")
    _refuse_message_boxes(monkeypatch)
    _fake_local_submission(window, monkeypatch)
    view = _rows_in_a_supercell(window, 1)

    view._run_local_selected_rows()
    assert window._with_kpoint_status_note("Submitted 1 local job") == "Submitted 1 local job"
    window.close()


def test_rescaled_grid_note_is_not_shown_when_nothing_is_submitted(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    window._document = _pristine_kpoint_document(tmp_path, "PristineNone")
    _refuse_message_boxes(monkeypatch)
    monkeypatch.setattr(window._jobs, "submit_jobs_locally", lambda *_args, **_kwargs: None)
    view = _rows_in_a_supercell(window, 2)

    view._run_local_selected_rows()

    assert "K-point" not in window.statusBar().currentMessage()
    window.close()


def test_rescaled_grid_note_keys_a_muon_row_by_its_charge_state(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    window._document = _pristine_kpoint_document(tmp_path, "MuonMsg")
    _refuse_message_boxes(monkeypatch)
    host = window._document.structures[window._document.project.host_structure_id]
    rows = tuple(
        MuonRelaxationRow(
            site_id=host.id,
            label="site_1",
            initial_fractional_position=(0.1, 0.2, 0.3),
            charge_state=charge_state,
            supercell_matrix=((2, 0, 0), (0, 1, 0), (0, 0, 1)),
        )
        for charge_state in ("positive_muon", "muonium")
    )

    window._on_muon_relaxation_configured(main_window_module.MuonRelaxationConfig(rows=rows))
    window._set_submitted_rows(["positivemuon:site_1"])

    assert (
        window._with_kpoint_status_note("Submitted 1 local job")
        == "Submitted 1 local job; K-point grid rescaled for 1 row"
    )
    window._set_submitted_rows(())
    window.close()


def test_pristine_row_state_compares_a_supercell_row_with_the_tiled_host(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = _pristine_kpoint_document(tmp_path, "PristineLattice")
    window._document = doc
    host = doc.structures[doc.project.host_structure_id]
    window._on_pristine_relaxation_configured(
        main_window_module.PristineRelaxationConfig(
            name_prefix="pristine_relax",
            rows=(
                _supercell_row("super"),
                PristineRelaxationRow(label="unit", fix_all_cell=False, parameter_values={}),
                PristineRelaxationRow(label="pending", fix_all_cell=False, parameter_values={}),
            ),
        )
    )
    controller = window._pristine_relaxation_controller
    definition = controller.active_definition()

    def _complete(label: str, lattice: list[list[float]]) -> None:
        job = service.add_job(
            doc,
            label=label,
            workflow_stage=main_window_module.WorkflowStage.PRISTINE_RELAXATION,
            calc_type="castep_pristine_relaxation",
        )
        job.status = JobStatus.COMPLETED
        relaxed = Structure(
            label=f"{label} relaxed",
            lattice_vectors=lattice,
            species=["Si"] * 2,
            fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
            parent_structure_id=host.id,
        )
        service.add_structure(doc, relaxed)
        run = CalculationRun(job_id=job.id, run_index=1, status=JobStatus.COMPLETED)
        doc.runs[run.id] = run
        result = Result(
            calculation_run_id=run.id,
            result_type="pristine_relaxation",
            data={
                "lattice_a": lattice[0][0],
                "lattice_b": lattice[1][1],
                "lattice_c": lattice[2][2],
            },
            derived_structure_ids=[relaxed.id],
        )
        doc.results[result.id] = result
        run.result_id = result.id
        definition.parameters.setdefault("job_ids_by_label", {})[label] = str(job.id)

    _complete("super", [[8.08, 0.0, 0.0], [0.0, 4.04, 0.0], [0.0, 0.0, 4.04]])
    _complete("unit", [[4.04, 0.0, 0.0], [0.0, 4.04, 0.0], [0.0, 0.0, 4.04]])

    states = controller.build_states()

    assert states["super"].host_lattice_lengths == pytest.approx((8.0, 4.0, 4.0))
    assert states["unit"].host_lattice_lengths == pytest.approx((4.0, 4.0, 4.0))
    assert states["pending"].host_lattice_lengths is None

    # The same numbers the comparison table compares against.
    tiled = normalize_for_comparison(host, doc.structures[_relaxed_id(doc, "super")]).experimental
    assert states["super"].host_lattice_lengths == pytest.approx(
        np.linalg.norm(np.asarray(tiled.lattice_vectors), axis=1)
    )

    # A later host does not change what a finished row relaxed from.
    new_host = Structure(
        label="Other",
        lattice_vectors=[[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, new_host)
    definition.input_structure_ids[0] = new_host.id
    assert controller.build_states()["unit"].host_lattice_lengths == pytest.approx((4.0, 4.0, 4.0))

    # With its source gone a row shows the length alone.
    del doc.structures[host.id]
    assert controller.build_states()["unit"].host_lattice_lengths is None
    window.close()


def _relaxed_id(doc, label: str):
    return next(
        structure.id
        for structure in doc.structures.values()
        if structure.label == f"{label} relaxed"
    )


def test_main_window_form_pristine_relaxation_shows_ready_before_submission(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "pristine_form_ready.mufinder", "PristineFormReady")

    doc.ui_state["pristine_relaxation_form"] = {
        "name_prefix": "pristine_relax",
        "rows": [
            {"label": "row_1", "fix_all_cell": False, "params": {}, "added_advanced": []},
            {"label": "row_2", "fix_all_cell": True, "params": {}, "added_advanced": []},
        ],
    }

    window._document = doc
    window._refresh_ui_after_project_change()

    assert window._job_dashboard.table.rowCount() == 0
    assert (
        window._pristine_relaxation_view._table.item(
            0, window._pristine_relaxation_view._STATUS_COLUMN
        ).text()
        == "ready"
    )
    assert (
        window._pristine_relaxation_view._table.item(
            1, window._pristine_relaxation_view._STATUS_COLUMN
        ).text()
        == "ready"
    )
    window.close()


def test_main_window_pristine_form_edit_hides_stale_definition_status(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "pristine_form_stale.mufinder", "PristineFormStale")
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    window._document = doc

    row = PristineRelaxationRow(label="row_1", parameter_values={})
    definition = service.register_pristine_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_pristine_relaxation_config(
            main_window_module.PristineRelaxationConfig(name_prefix="pristine_relax", rows=(row,))
        ),
        output_directory=doc.project_root / "files" / "pristine_relaxation",
    )
    running_job = service.add_job(
        doc,
        label="pristine_relax_row_1",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    running_job.status = JobStatus.ACTIVE
    running_job.activity = JobActivity.RUNNING
    definition.parameters["job_ids_by_label"] = {"row_1": str(running_job.id)}
    doc.ui_state[window._ACTIVE_PRISTINE_RELAXATION_DEFINITION_KEY] = str(definition.id)
    doc.ui_state["pristine_relaxation_form"] = {
        "name_prefix": "pristine_relax",
        "rows": [
            {"label": "row_1", "fix_all_cell": True, "params": {}, "added_advanced": []},
        ],
    }

    window._refresh_ui_after_project_change()

    assert (
        window._pristine_relaxation_view._table.item(
            0, window._pristine_relaxation_view._STATUS_COLUMN
        ).text()
        == "ready"
    )
    window.close()


def test_main_window_pristine_form_edit_preserves_matching_row_statuses(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "pristine_form_partial_status.mufinder", "PristineFormPartialStatus"
    )
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    window._document = doc

    spinpol_row = PristineRelaxationRow(
        label="spinpol",
        parameter_values={"spin_polarized": True},
    )
    nospin_row = PristineRelaxationRow(label="nospin", parameter_values={})
    definition = service.register_pristine_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_pristine_relaxation_config(
            main_window_module.PristineRelaxationConfig(
                name_prefix="pristine_relax",
                rows=(spinpol_row, nospin_row),
            )
        ),
        output_directory=doc.project_root / "files" / "pristine_relaxation",
    )
    completed_job = service.add_job(
        doc,
        label="pristine_relax_spinpol",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    completed_job.status = JobStatus.COMPLETED
    reset_job = service.add_job(
        doc,
        label="pristine_relax_nospin",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    reset_job.status = JobStatus.DEFINED
    definition.parameters["job_ids_by_label"] = {
        "spinpol": str(completed_job.id),
        "nospin": str(reset_job.id),
    }
    doc.ui_state[window._ACTIVE_PRISTINE_RELAXATION_DEFINITION_KEY] = str(definition.id)
    doc.ui_state["pristine_relaxation_form"] = {
        "name_prefix": "pristine_relax",
        "rows": [
            {
                "label": "spinpol",
                "fix_all_cell": False,
                "params": {"spin_polarized": True},
                "added_advanced": [],
            },
            {
                "label": "nospin",
                "fix_all_cell": False,
                "params": {"nextra_bands": 17},
                "added_advanced": ["nextra_bands"],
            },
        ],
    }

    window._refresh_ui_after_project_change()

    assert (
        window._pristine_relaxation_view._table.item(
            0, window._pristine_relaxation_view._STATUS_COLUMN
        ).text()
        == "completed"
    )
    assert (
        window._pristine_relaxation_view._table.item(
            1, window._pristine_relaxation_view._STATUS_COLUMN
        ).text()
        == "ready"
    )
    window.close()


def test_pristine_relaxation_preserves_running_row_when_adding_job(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "pristine_running.mufinder", "PristineRunning")
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    window._document = doc

    row_1 = PristineRelaxationRow(label="row_1", parameter_values={})
    row_2 = PristineRelaxationRow(label="row_2", parameter_values={})
    old_config = main_window_module.PristineRelaxationConfig(
        name_prefix="pristine_relax", rows=(row_1,)
    )
    old_definition = service.register_pristine_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_pristine_relaxation_config(old_config),
        output_directory=doc.project_root / "files" / "pristine_relaxation",
    )
    running_job = service.add_job(
        doc,
        label="pristine_relax_row_1",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    running_job.status = JobStatus.ACTIVE
    running_job.activity = JobActivity.RUNNING
    old_definition.parameters["job_ids_by_label"] = {"row_1": str(running_job.id)}

    new_config = main_window_module.PristineRelaxationConfig(
        name_prefix="pristine_relax", rows=(row_1, row_2)
    )
    new_definition = service.register_pristine_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_pristine_relaxation_config(new_config),
        output_directory=doc.project_root / "files" / "pristine_relaxation",
    )
    doc.ui_state[window._ACTIVE_PRISTINE_RELAXATION_DEFINITION_KEY] = str(new_definition.id)

    submitted: list[Job] = []
    monkeypatch.setattr(
        window._jobs, "submit_jobs_on_cluster", lambda jobs, **_extras: submitted.extend(jobs)
    )

    window._pristine_relaxation_controller.submit(["row_2"], target="cluster")

    states = window._pristine_relaxation_controller.build_states()
    assert states["row_1"].status == "running"
    assert states["row_1"].job_id == running_job.id
    assert len(submitted) == 1
    assert submitted[0].label == "pristine_relax_row_2"
    assert new_definition.parameters["job_ids_by_label"]["row_1"] == str(running_job.id)
    window.close()


def test_pristine_relaxation_row_parameter_edit_keeps_row_bound_to_its_job(
    main_window, tmp_path: Path
) -> None:
    """In-place parameter edits must not sever the row→job binding.

    Registering a new definition would give the row an empty
    ``job_ids_by_label``; and for a completed job in ``build_states``, a
    form/definition signature mismatch would drop the row to a jobless "ready".
    This drives the real widget, so the table's own parameter normalization
    (implicit project defaults are stripped) is exercised end to end.
    """

    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "pristine_param_edit.mufinder", "PristineParamEdit")
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    window._document = doc

    row = PristineRelaxationRow(label="row_1", parameter_values={"geom_max_iter": 120})
    definition = service.register_pristine_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_pristine_relaxation_config(
            main_window_module.PristineRelaxationConfig(name_prefix="pristine_relax", rows=(row,))
        ),
        output_directory=doc.project_root / "files" / "pristine_relaxation",
    )
    doc.ui_state[window._ACTIVE_PRISTINE_RELAXATION_DEFINITION_KEY] = str(definition.id)
    job = service.add_job(
        doc,
        label="pristine_relax_row_1",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    job.status = JobStatus.COMPLETED
    definition.parameters["job_ids_by_label"] = {"row_1": str(job.id)}
    window._pristine_relaxation_view.set_form_state(
        {
            "name_prefix": "pristine_relax",
            "rows": [{"label": "row_1", "params": {"geom_max_iter": 120}}],
        }
    )
    assert window._pristine_relaxation_controller.build_states()["row_1"].job_id == job.id

    updated = window._pristine_relaxation_controller.update_row_parameters(
        "row_1", {"geom_max_iter": 500, "task": "GEOMETRYOPTIMIZATION"}
    )

    assert updated is True
    # No new definition; the binding is intact and the row still resolves its job.
    assert [
        candidate.id
        for candidate in doc.calculations.values()
        if candidate.workflow_stage == WorkflowStage.PRISTINE_RELAXATION
    ] == [definition.id]
    assert definition.parameters["job_ids_by_label"] == {"row_1": str(job.id)}
    states = window._pristine_relaxation_controller.build_states()
    assert states["row_1"].job_id == job.id
    assert states["row_1"].status == JobStatus.COMPLETED.value

    config = deserialize_pristine_relaxation_config(definition.parameters["configuration"])
    assert config.rows[0].parameter_values["geom_max_iter"] == 500
    # The widget is the normalizer of record: it strips the implicit ``task``
    # default, so the definition must not keep it either.
    assert "task" not in config.rows[0].parameter_values
    form_config = window._pristine_relaxation_controller.form_config()
    assert pristine_relaxation_row_signature(
        form_config.rows[0]
    ) == pristine_relaxation_row_signature(config.rows[0])
    assert doc.ui_state["pristine_relaxation_form"]["rows"][0]["params"]["geom_max_iter"] == 500
    window.close()


def test_pristine_relaxation_deleted_row_does_not_reinherit_stale_status(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "pristine_deleted_stale.mufinder", "PristineDeletedStale"
    )
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    window._document = doc

    row = PristineRelaxationRow(label="row_1", parameter_values={})
    old_definition = service.register_pristine_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_pristine_relaxation_config(
            main_window_module.PristineRelaxationConfig(name_prefix="pristine_relax", rows=(row,))
        ),
        output_directory=doc.project_root / "files" / "pristine_relaxation",
    )
    running_job = service.add_job(
        doc,
        label="pristine_relax_row_1",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    running_job.status = JobStatus.ACTIVE
    running_job.activity = JobActivity.RUNNING
    old_definition.parameters["job_ids_by_label"] = {"row_1": str(running_job.id)}

    window._pristine_relaxation_controller.remove_keys(["row_1"])

    new_definition = service.register_pristine_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_pristine_relaxation_config(
            main_window_module.PristineRelaxationConfig(name_prefix="pristine_relax", rows=(row,))
        ),
        output_directory=doc.project_root / "files" / "pristine_relaxation",
    )
    doc.ui_state[window._ACTIVE_PRISTINE_RELAXATION_DEFINITION_KEY] = str(new_definition.id)

    states = window._pristine_relaxation_controller.build_states()

    assert states["row_1"].status == "ready"
    assert new_definition.parameters.get("job_ids_by_label", {}) == {}
    assert old_definition.id not in doc.calculations
    window.close()


def test_pristine_relaxation_remove_row_deletes_associated_files_and_job(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "pristine_remove_files.mufinder", "PristineRemoveFiles")
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    window._document = doc

    row = PristineRelaxationRow(label="row_1", parameter_values={})
    definition = service.register_pristine_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_pristine_relaxation_config(
            main_window_module.PristineRelaxationConfig(name_prefix="pristine_relax", rows=(row,))
        ),
        output_directory=doc.project_root / "files" / "pristine_relaxation",
    )
    job = service.add_job(
        doc,
        label="pristine_relax_row_1",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    definition.parameters["job_ids_by_label"] = {"row_1": str(job.id)}
    job_dir = doc.project_root / "files" / "pristine_relaxation" / job.label
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / f"{job.label}.cell").write_text("cell", encoding="utf-8")
    monkeypatch.setattr(window._jobs, "prompt_job_file_disposition", lambda **_kwargs: "delete")

    window._pristine_relaxation_controller.remove_keys(["row_1"])

    assert not job_dir.exists()
    assert job.id not in doc.jobs
    assert definition.id not in doc.calculations
    window.close()


@pytest.mark.parametrize(
    ("answer", "removed"),
    [
        pytest.param({"key": Qt.Key.Key_Return}, False, id="enter"),
        pytest.param({"key": Qt.Key.Key_Escape}, False, id="escape"),
        pytest.param({"click": "Delete files"}, True, id="delete-files"),
    ],
)
def test_pristine_relaxation_file_question_defaults_to_cancel(
    project_with_host, monkeypatch: pytest.MonkeyPatch, answer, removed
) -> None:
    # The relaxation pages ask the same file question as the sweep pages.
    window, service, doc = project_with_host
    view = window._pristine_relaxation_view
    row = PristineRelaxationRow(label="row_1", parameter_values={})
    definition = service.register_pristine_relaxation_definition(
        doc,
        input_structure_id=doc.project.host_structure_id,
        parameters=serialize_pristine_relaxation_config(
            main_window_module.PristineRelaxationConfig(name_prefix="pristine_relax", rows=(row,))
        ),
        output_directory=doc.project_root / "files" / "pristine_relaxation",
    )
    doc.ui_state[window._ACTIVE_PRISTINE_RELAXATION_DEFINITION_KEY] = str(definition.id)
    job = service.add_job(
        doc,
        label="pristine_relax_row_1",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    definition.parameters["job_ids_by_label"] = {"row_1": str(job.id)}
    job_dir = doc.project_root / "files" / "pristine_relaxation" / job.label
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / f"{job.label}.cell").write_text("cell", encoding="utf-8")
    view.set_form_state({"name_prefix": "pristine_relax", "rows": [{"label": "row_1"}]})
    monkeypatch.setattr(workflow_table_utils, "confirm_choice", _real_confirm_choice)

    seen = answer_next_message_box(**answer)
    view._table.cellWidget(0, view._REMOVE_COLUMN).click()

    assert seen["text"].startswith("Relaxation row_1 has associated files in pristine_relax_row_1.")
    assert seen["default"] == "Cancel"
    assert seen["escape"] == "Cancel"
    assert job_dir.exists() is not removed
    assert (job.id in doc.jobs) is not removed
    assert (definition.id in doc.calculations) is not removed
    shown = [state["label"] for state in view.collect_state()["rows"]]
    assert shown == ([] if removed else ["row_1"])


def test_a_removed_pristine_row_stays_gone_after_reopening_without_saving(
    project_with_host, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The save after the removal writes the form without the removed row.
    window, service, doc = project_with_host
    view = window._pristine_relaxation_view
    rows = tuple(
        PristineRelaxationRow(label=label, parameter_values={}) for label in ("row_1", "row_2")
    )
    definition = service.register_pristine_relaxation_definition(
        doc,
        input_structure_id=doc.project.host_structure_id,
        parameters=serialize_pristine_relaxation_config(
            main_window_module.PristineRelaxationConfig(name_prefix="pristine_relax", rows=rows)
        ),
        output_directory=doc.project_root / "files" / "pristine_relaxation",
    )
    doc.ui_state[window._ACTIVE_PRISTINE_RELAXATION_DEFINITION_KEY] = str(definition.id)
    job = service.add_job(
        doc,
        label="pristine_relax_row_1",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    definition.parameters["job_ids_by_label"] = {"row_1": str(job.id)}
    job_dir = doc.project_root / "files" / "pristine_relaxation" / job.label
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / f"{job.label}.cell").write_text("cell", encoding="utf-8")
    form = {"name_prefix": "pristine_relax", "rows": [{"label": "row_1"}, {"label": "row_2"}]}
    view.set_form_state(form)
    doc.ui_state["pristine_relaxation_form"] = view.collect_state()
    service.save_project(doc)
    monkeypatch.setattr(window._jobs, "prompt_job_file_disposition", lambda **_kwargs: "delete")

    view._table.cellWidget(0, view._REMOVE_COLUMN).click()

    assert not job_dir.exists()
    reopened = service.load_project(doc.project_root)
    saved_rows = reopened.ui_state["pristine_relaxation_form"]["rows"]
    assert [row["label"] for row in saved_rows] == ["row_2"]
    assert job.id not in reopened.jobs


def test_a_pristine_removal_whose_save_fails_says_so_in_its_status(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    doc, definition, _jobs, job_dir = _two_pristine_rows_one_with_files(window, tmp_path)
    window._pristine_relaxation_view.set_form_state(
        {"name_prefix": "pristine_relax", "rows": [{"label": "row_1"}, {"label": "row_2"}]}
    )
    window._project_service.save_project(doc)
    monkeypatch.setattr(window._jobs, "prompt_job_file_disposition", lambda **_kwargs: "delete")

    def fail_to_save(_document) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(window._project_service, "save_project", fail_to_save)

    window._pristine_relaxation_controller.remove_keys(["row_2"])

    # The row went, but the project on disk still holds it: the status bar says so.
    assert not job_dir.exists()
    assert "row_2" not in definition.parameters["job_ids_by_label"]
    assert (
        window.statusBar().currentMessage()
        == "Removed 1 relaxation; autosave failed; deleted 1 folder"
    )


def _two_pristine_rows_one_with_files(window, tmp_path: Path):
    """Two pristine rows with jobs; only the second job's folder holds files."""

    service, doc, host = open_project_with_host(window, tmp_path)
    definition = pristine_sync_definition(service, doc, host, rows=("row_1", "row_2"))
    doc.ui_state[window._ACTIVE_PRISTINE_RELAXATION_DEFINITION_KEY] = str(definition.id)
    jobs = {
        label: service.add_job(
            doc,
            label=f"pristine_relax_{label}",
            workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
            calc_type="castep_pristine_relaxation",
        )
        for label in ("row_1", "row_2")
    }
    definition.parameters["job_ids_by_label"] = {label: str(job.id) for label, job in jobs.items()}
    job_dir = doc.project_root / "files" / "pristine_relaxation" / jobs["row_2"].label
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / f"{jobs['row_2'].label}.cell").write_text("cell", encoding="utf-8")
    return doc, definition, jobs, job_dir


def test_pristine_relaxation_cancel_at_a_later_file_question_keeps_every_row(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    doc, definition, jobs, job_dir = _two_pristine_rows_one_with_files(window, tmp_path)
    asked: list[str] = []
    monkeypatch.setattr(
        window._jobs,
        "prompt_job_file_disposition",
        lambda **kwargs: asked.append(kwargs["text"]) or None,
    )

    window._pristine_relaxation_controller.remove_keys(["row_1", "row_2"])

    # The first row, with no files, is not removed before the second row's question.
    assert len(asked) == 1
    assert all(job.id in doc.jobs for job in jobs.values())
    assert definition.parameters["job_ids_by_label"] == {
        label: str(job.id) for label, job in jobs.items()
    }
    assert job_dir.exists()
    window.close()


def test_pristine_relaxation_rows_go_together_once_every_question_is_answered(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    doc, _definition, jobs, job_dir = _two_pristine_rows_one_with_files(window, tmp_path)
    gone_at_question: list[int] = []
    monkeypatch.setattr(
        window._jobs,
        "prompt_job_file_disposition",
        lambda **_kwargs: (
            gone_at_question.append(sum(job.id not in doc.jobs for job in jobs.values()))
            or "delete"
        ),
    )

    window._pristine_relaxation_controller.remove_keys(["row_1", "row_2"])

    assert gone_at_question == [0]
    assert not job_dir.exists()
    assert all(job.id not in doc.jobs for job in jobs.values())
    window.close()


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param({"click": "Cancel"}, id="cancel"),
        pytest.param({"key": Qt.Key.Key_Escape}, id="escape"),
        pytest.param({"key": Qt.Key.Key_Return}, id="enter"),
    ],
)
def test_cancelling_the_file_question_keeps_a_row_not_yet_configured(
    project_with_host, monkeypatch: pytest.MonkeyPatch, answer
) -> None:
    window, service, doc = project_with_host
    view = window._pristine_relaxation_view
    row = PristineRelaxationRow(label="row_1", parameter_values={"geom_max_iter": 120})
    definition = service.register_pristine_relaxation_definition(
        doc,
        input_structure_id=doc.project.host_structure_id,
        parameters=serialize_pristine_relaxation_config(
            main_window_module.PristineRelaxationConfig(name_prefix="pristine_relax", rows=(row,))
        ),
        output_directory=doc.project_root / "files" / "pristine_relaxation",
    )
    doc.ui_state[window._ACTIVE_PRISTINE_RELAXATION_DEFINITION_KEY] = str(definition.id)
    job = service.add_job(
        doc,
        label="pristine_relax_row_1",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    definition.parameters["job_ids_by_label"] = {"row_1": str(job.id)}
    job_dir = doc.project_root / "files" / "pristine_relaxation" / job.label
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / f"{job.label}.cell").write_text("cell", encoding="utf-8")
    view.set_form_state(
        {
            "name_prefix": "pristine_relax",
            "rows": [{"label": "row_1", "params": {"geom_max_iter": 120}}],
        }
    )
    # A second row, added and given a value but never configured.
    view._add_row_button.click()
    view._table.cellWidget(1, view._FIX_CELL_COLUMN).setChecked(True)
    before = view.collect_state()
    assert [state["label"] for state in before["rows"]] == ["row_1", "relax_2"]
    monkeypatch.setattr(workflow_table_utils, "confirm_choice", _real_confirm_choice)

    seen = answer_next_message_box(**answer)
    view._table.cellWidget(0, view._REMOVE_COLUMN).click()

    assert seen["text"].startswith("Relaxation row_1 has associated files in pristine_relax_row_1.")
    assert view.collect_state() == before
    assert doc.ui_state["pristine_relaxation_form"] == before
    assert job_dir.exists()
    assert (job_dir / f"{job.label}.cell").read_text(encoding="utf-8") == "cell"
    assert job.id in doc.jobs
    assert definition.id in doc.calculations
    assert definition.parameters["job_ids_by_label"] == {"row_1": str(job.id)}
    assert window._pristine_relaxation_controller.build_states()["row_1"].job_id == job.id


def _a_running_pristine_row(window, tmp_path: Path, monkeypatch, rows=None):
    """A row with a running job and a folder holding files; ``rows`` is the form's rows.

    Returns ``(doc, definition, job, job_dir, asked, cancelled)``: the file
    questions asked and the jobs each cancel request named are recorded.
    """

    service, doc, host = open_project_with_host(window, tmp_path)
    # No process owns the job, so the periodic check must not stop it meanwhile.
    window._jobs.check_timer.stop()
    definition = pristine_sync_definition(service, doc, host, rows=("row_1",))
    doc.ui_state[window._ACTIVE_PRISTINE_RELAXATION_DEFINITION_KEY] = str(definition.id)
    job = service.add_job(
        doc,
        label="pristine_relax_row_1",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.RUNNING
    definition.parameters["job_ids_by_label"] = {"row_1": str(job.id)}
    job_dir = doc.project_root / "files" / "pristine_relaxation" / job.label
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / f"{job.label}.cell").write_text("cell", encoding="utf-8")
    view = window._pristine_relaxation_view
    view.set_form_state({"name_prefix": "pristine_relax", "rows": rows or [{"label": "row_1"}]})
    window._pristine_relaxation_controller.refresh_view()
    asked: list[str] = []
    cancelled: list[list[object]] = []
    monkeypatch.setattr(
        window._jobs,
        "prompt_job_file_disposition",
        lambda **kwargs: asked.append(kwargs["text"]) or "delete",
    )
    # Each cancel is confirmed at once, as the local runner does for a queued job.
    monkeypatch.setattr(
        window._jobs,
        "cancel_jobs",
        lambda jobs: cancelled.append([set_job_state(job, "cancelled").id for job in jobs]),
    )
    return doc, definition, job, job_dir, asked, cancelled


def test_a_new_row_cannot_take_the_label_of_a_row_with_a_job(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Issue 104's steps: a running row, Add Job, then its label typed into the new row.
    window = main_window
    view = window._pristine_relaxation_view
    doc, definition, job, job_dir, asked, cancelled = _a_running_pristine_row(
        window, tmp_path, monkeypatch
    )
    warnings = record_warnings(monkeypatch)

    view._add_row_button.click()
    new_label = view._label_at_row(1)
    view._table.item(1, view._LABEL_COLUMN).setText("row_1")

    assert new_label != "row_1"
    assert [title for title, _text in warnings] == ["Duplicate label"]
    assert [state["label"] for state in view.collect_state()["rows"]] == ["row_1", new_label]
    view._table.cellWidget(1, view._REMOVE_COLUMN).click()
    assert asked == []
    assert cancelled == []
    assert job.id in doc.jobs
    assert (job_dir / f"{job.label}.cell").read_text(encoding="utf-8") == "cell"
    assert definition.parameters["job_ids_by_label"] == {"row_1": str(job.id)}
    assert window._pristine_relaxation_controller.build_states()["row_1"].job_id == job.id
    window.close()


@pytest.mark.parametrize("row", [1, 0], ids=["the-repeat", "the-first"])
def test_a_saved_repeat_is_not_removed_without_the_row_it_repeats(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: int
) -> None:
    # A form saved before repeats were refused: its two rows share the job.
    window = main_window
    view = window._pristine_relaxation_view
    doc, definition, job, job_dir, asked, cancelled = _a_running_pristine_row(
        window, tmp_path, monkeypatch, rows=[{"label": "row_1"}, {"label": "row_1"}]
    )
    doc.ui_state["pristine_relaxation_form"] = view.collect_state()
    service = ProjectService()
    service.save_project(doc)
    warnings = record_warnings(monkeypatch)

    view._table.cellWidget(row, view._REMOVE_COLUMN).click()

    assert [title for title, _text in warnings] == ["Duplicate label"]
    assert asked == []
    assert cancelled == []
    assert job.id in doc.jobs
    assert job_dir.exists()
    assert definition.parameters["job_ids_by_label"] == {"row_1": str(job.id)}
    assert [state["label"] for state in view.collect_state()["rows"]] == ["row_1", "row_1"]
    reopened = service.load_project(doc.project_root)
    assert [r["label"] for r in reopened.ui_state["pristine_relaxation_form"]["rows"]] == [
        "row_1",
        "row_1",
    ]
    assert job.id in reopened.jobs
    window.close()


def test_a_running_job_its_row_does_not_show_is_named_in_the_confirmation(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, confirmed_destructive_actions
) -> None:
    # The row's settings differ from those the job ran with, so it shows no job;
    # its removal still cancels that job, and the confirmation says so.
    window = main_window
    view = window._pristine_relaxation_view
    doc, _definition, job, _job_dir, _asked, cancelled = _a_running_pristine_row(
        window, tmp_path, monkeypatch, rows=[{"label": "row_1", "params": {"geom_max_iter": 120}}]
    )

    view._table.cellWidget(0, view._REMOVE_COLUMN).click()

    assert (
        "1 job is queued or running and will be cancelled."
        in (confirmed_destructive_actions[-1]["detail"])
    )
    assert cancelled == [[job.id]]
    assert job.id not in doc.jobs
    window.close()


def test_removing_both_rows_of_a_saved_repeat_removes_its_job_once(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    view = window._pristine_relaxation_view
    doc, definition, job, job_dir, asked, cancelled = _a_running_pristine_row(
        window, tmp_path, monkeypatch, rows=[{"label": "row_1"}, {"label": "row_1"}]
    )

    view._table.selectAll()
    view._remove_selected_button.click()

    assert len(asked) == 1
    assert cancelled == [[job.id]]
    assert job.id not in doc.jobs
    assert not job_dir.exists()
    assert definition.id not in doc.calculations
    assert view.collect_state()["rows"] == []
    window.close()


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="folder modes do not stop deletion here"
)
def test_a_running_pristine_row_whose_folder_cannot_be_updated_keeps_its_job_running(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    view = window._pristine_relaxation_view
    doc, definition, job, job_dir, asked, cancelled = _a_running_pristine_row(
        window, tmp_path, monkeypatch
    )
    warnings = record_warnings(monkeypatch)
    monkeypatch.setattr(JobFileCleanup, "FILESYSTEM_RETRY_DELAYS", (0.0,))
    job_dir.chmod(0o555)
    try:
        view._table.cellWidget(0, view._REMOVE_COLUMN).click()
    finally:
        job_dir.chmod(0o755)

    assert len(asked) == 1
    # The files were checked before the job was cancelled: it was not.
    assert cancelled == []
    assert warnings == [
        ("File cleanup failed", "Could not update files for relaxation row_1:\npermission denied")
    ]
    assert job.status == JobStatus.ACTIVE
    assert job.id in doc.jobs
    assert definition.parameters["job_ids_by_label"] == {"row_1": str(job.id)}
    assert [state["label"] for state in view.collect_state()["rows"]] == ["row_1"]
    assert window._pristine_relaxation_controller.build_states()["row_1"].status == "running"
    window.close()


def test_a_pristine_row_whose_files_fail_after_its_job_was_cancelled_shows_the_job_cancelled(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A failure no check can foresee (a file another program holds): the job was
    # cancelled first, and the row that stays says so.
    window = main_window
    view = window._pristine_relaxation_view
    doc, _definition, job, job_dir, _asked, _cancelled = _a_running_pristine_row(
        window, tmp_path, monkeypatch
    )
    cancelled: list[Job] = []

    def _cancel(jobs: list[Job]) -> None:
        for each in jobs:
            cancelled.append(each)
            set_job_state(each, "cancelled")

    monkeypatch.setattr(window._jobs, "cancel_jobs", _cancel)
    warnings = record_warnings(monkeypatch)

    def _held(_path: Path) -> None:
        raise OSError("busy")

    monkeypatch.setattr(window._job_file_cleanup, "delete_path", _held)

    view._table.cellWidget(0, view._REMOVE_COLUMN).click()

    assert cancelled == [job]
    assert [title for title, _text in warnings] == ["File cleanup failed"]
    assert job.id in doc.jobs
    assert job_dir.exists()
    assert [state["label"] for state in view.collect_state()["rows"]] == ["row_1"]
    assert window._pristine_relaxation_controller.build_states()["row_1"].status == "cancelled"
    window.close()


class _ExitsWhenKilled:
    """A local CASTEP process: ``kill`` ends it at the event loop's next turn, as a real one."""

    def __init__(self, runner: LocalJobRunner, job_id: UUID, kills: list[UUID]) -> None:
        self._runner = runner
        self._job_id = job_id
        self._kills = kills

    def kill(self) -> None:
        self._kills.append(self._job_id)
        # QProcess reports the exit through its finished signal, from the event loop.
        QTimer.singleShot(0, lambda: self._runner._on_process_finished(self._job_id, 9))

    def deleteLater(self) -> None:
        return


def test_removing_running_and_queued_rows_together_starts_none_of_their_jobs(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Issue 111: one local slot, row_1's job running, row_2's and row_3's queued.
    # Removing row_1 and row_2 frees the slot while their folders are deleted.
    window = main_window
    service, doc, host = open_project_with_host(window, tmp_path)
    window._jobs.check_timer.stop()
    labels = ("row_1", "row_2", "row_3")
    definition = pristine_sync_definition(service, doc, host, rows=labels)
    doc.ui_state[window._ACTIVE_PRISTINE_RELAXATION_DEFINITION_KEY] = str(definition.id)
    runner = window._local_runner
    runner.max_concurrent = 1
    launched: list[UUID] = []
    kills: list[UUID] = []

    def _launch(request) -> None:
        launched.append(request.job_id)
        runner._active[request.job_id] = local_runner_module._ActiveJob(
            request=request, process=_ExitsWhenKilled(runner, request.job_id, kills)
        )

    monkeypatch.setattr(runner, "_launch_process", _launch)
    jobs: dict[str, Job] = {}
    for label in labels:
        job = service.add_job(
            doc,
            label=f"pristine_relax_{label}",
            workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
            calc_type="castep_pristine_relaxation",
        )
        job.status = JobStatus.ACTIVE
        job.activity = JobActivity.RUNNING if label == "row_1" else JobActivity.QUEUED
        job_dir = doc.project_root / "files" / "pristine_relaxation" / job.label
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / f"{job.label}.cell").write_text("cell", encoding="utf-8")
        runner.submit(
            job_id=job.id,
            job_dir=job_dir,
            seed_name=job.label,
            castep_executable="castep",
            mpirun_path="",
            num_cores=1,
        )
        jobs[label] = job
    definition.parameters["job_ids_by_label"] = {label: str(jobs[label].id) for label in labels}
    window._pristine_relaxation_view.set_form_state(
        {"name_prefix": "pristine_relax", "rows": [{"label": label} for label in labels]}
    )
    window._pristine_relaxation_controller.refresh_view()
    assert launched == [jobs["row_1"].id]
    assert runner.pending_job_ids() == {jobs["row_2"].id, jobs["row_3"].id}
    monkeypatch.setattr(
        window._jobs, "prompt_job_file_disposition", lambda **_question: "delete_all"
    )
    cancelled: list[UUID] = []
    runner.job_cancelled.connect(cancelled.append)

    def _slow_file_op(_parent, op, **_kwargs):
        # A file operation slow enough to keep the event loop turning while it works.
        QCoreApplication.processEvents()
        return op()

    monkeypatch.setattr(main_window_module, "run_blocking_call", _slow_file_op)

    window._pristine_relaxation_controller.remove_keys(["row_1", "row_2"])
    QCoreApplication.processEvents()

    row_of = {job.id: label for label, job in jobs.items()}
    # Neither removed job started; the unrelated row_3 took the freed slot.
    assert [row_of[job_id] for job_id in launched] == ["row_1", "row_3"]
    assert sorted(row_of[job_id] for job_id in cancelled) == ["row_1", "row_2"]
    assert [row_of[job_id] for job_id in kills] == ["row_1"]
    assert jobs["row_1"].id not in doc.jobs
    assert jobs["row_2"].id not in doc.jobs
    assert jobs["row_3"].id in doc.jobs
    assert runner.pending_job_ids() == frozenset()
    window.close()


def test_a_pristine_removal_with_an_unlabelled_row_counts_every_row(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    view = window._pristine_relaxation_view
    doc, _definition, job, job_dir, _asked, _cancelled = _a_running_pristine_row(
        window, tmp_path, monkeypatch, rows=[{"label": "row_1"}, {"label": ""}]
    )
    questions: list[dict[str, object]] = []
    monkeypatch.setattr(
        window._jobs,
        "prompt_job_file_disposition",
        lambda **question: questions.append(question) or "delete",
    )

    view._table.selectAll()
    view._remove_selected_button.click()

    assert [question["text"] for question in questions] == [
        "Relaxation row_1 (1 of 2 being removed) has associated files in pristine_relax_row_1."
    ]
    assert questions[0]["include_apply_all"] is False
    assert questions[0]["keep_text"] == (
        "or 'Cancel' to keep every relaxation being removed, with its job and files."
    )
    assert job.id not in doc.jobs
    assert not job_dir.exists()
    assert view.collect_state()["rows"] == []
    assert window.statusBar().currentMessage() == "Removed 2 relaxations; deleted 1 folder"
    window.close()


def _saved_pristine_project(
    tmp_path: Path,
    name: str,
    *,
    cutoff: float | None = None,
    rows: tuple[dict[str, object], ...] = ({"label": "relax_1"},),
) -> Path:
    """Save a project whose Pristine Relaxation page holds ``rows``."""

    from tests.support.main_window import project_with_host

    service, doc, host = project_with_host(tmp_path, name)
    if cutoff is not None:
        service.set_recommended_cutoff(doc, cutoff, method="manual", cell_id=str(host.id))
    doc.ui_state["pristine_relaxation_form"] = {
        "name_prefix": "pristine_relax",
        "rows": [dict(row) for row in rows],
    }
    service.save_project(doc)
    return doc.project_root


def _run_pristine_row(window: MainWindow, label: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """Run the Pristine Relaxation row ``label`` locally and return its ``.param`` text."""

    from tests.support.main_window import run_workflow_row_param

    return run_workflow_row_param(
        window,
        page_key="pristine_relaxation",
        view=window._pristine_relaxation_view,
        row_key=label,
        monkeypatch=monkeypatch,
    )


def test_clearing_the_project_cutoff_gives_unconfigured_pristine_rows_basis_precision_again(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    assert window.open_project(
        _saved_pristine_project(
            tmp_path,
            "PristineBasis",
            rows=(
                {"label": "with_cutoff"},
                {"label": "after_clear"},
                {"label": "own_cutoff", "params": {"cut_off_energy": 450.0}},
                {"label": "own_basis", "params": {"basis_precision": "PRECISE"}},
            ),
        )
    )
    strip = window._pristine_relaxation_view.project_defaults_strip

    strip.cutoff_energy_change_requested.emit(500.0)
    with_cutoff = _run_pristine_row(window, "with_cutoff", monkeypatch)
    own_basis_with_cutoff = _run_pristine_row(window, "own_basis", monkeypatch)

    strip.cutoff_energy_change_requested.emit(None)
    assert window._document.project.recommended_cutoff_energy is None
    cleared = _run_pristine_row(window, "after_clear", monkeypatch)
    own_cutoff_after_clear = _run_pristine_row(window, "own_cutoff", monkeypatch)
    own_basis_after_clear = _run_pristine_row(window, "own_basis", monkeypatch)

    assert "CUT_OFF_ENERGY : 500 eV" in with_cutoff
    assert "BASIS_PRECISION" not in with_cutoff
    assert "BASIS_PRECISION : PRECISE" in own_basis_with_cutoff
    assert "CUT_OFF_ENERGY" not in own_basis_with_cutoff
    assert "BASIS_PRECISION : FINE" in cleared
    assert "CUT_OFF_ENERGY" not in cleared
    assert "CUT_OFF_ENERGY : 450 eV" in own_cutoff_after_clear
    assert "BASIS_PRECISION" not in own_cutoff_after_clear
    assert "BASIS_PRECISION : PRECISE" in own_basis_after_clear
    assert "CUT_OFF_ENERGY" not in own_basis_after_clear


def test_opening_a_project_without_a_cutoff_gives_pristine_rows_basis_precision_again(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    assert window.open_project(_saved_pristine_project(tmp_path, "WithCutoff", cutoff=500.0))
    with_cutoff = _run_pristine_row(window, "relax_1", monkeypatch)

    assert window.open_project(
        _saved_pristine_project(
            tmp_path,
            "WithoutCutoff",
            rows=(
                {"label": "relax_1"},
                {"label": "own_cutoff", "params": {"cut_off_energy": 450.0}},
                {"label": "own_basis", "params": {"basis_precision": "PRECISE"}},
            ),
        )
    )
    without_cutoff = _run_pristine_row(window, "relax_1", monkeypatch)
    own_cutoff = _run_pristine_row(window, "own_cutoff", monkeypatch)
    own_basis = _run_pristine_row(window, "own_basis", monkeypatch)

    assert "CUT_OFF_ENERGY : 500 eV" in with_cutoff
    assert "BASIS_PRECISION" not in with_cutoff
    assert "BASIS_PRECISION : FINE" in without_cutoff
    assert "CUT_OFF_ENERGY" not in without_cutoff
    assert "CUT_OFF_ENERGY : 450 eV" in own_cutoff
    assert "BASIS_PRECISION" not in own_cutoff
    assert "BASIS_PRECISION : PRECISE" in own_basis
    assert "CUT_OFF_ENERGY" not in own_basis


def test_a_pristine_row_that_chose_fine_over_the_project_cutoff_keeps_it(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QDialog, QRadioButton

    from mufinder.app.param_dialog import ParameterDialog
    from tests.support.qt import click_button

    window = main_window
    assert window.open_project(_saved_pristine_project(tmp_path, "PristineFine", cutoff=600.0))
    view = window._pristine_relaxation_view
    strip = view.project_defaults_strip

    def _choose_fine(dialog: ParameterDialog) -> int:
        (radio,) = [
            radio
            for radio in dialog.findChildren(QRadioButton)
            if radio.accessibleName() == "Basis Precision"
        ]
        radio.click()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ParameterDialog, "exec", _choose_fine)
    click_button(view._table.cellWidget(0, view._CONFIGURE_COLUMN))

    # Clearing the cutoff and accepting Configure unchanged keeps the explicit FINE choice.
    strip.cutoff_energy_change_requested.emit(None)
    monkeypatch.setattr(ParameterDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted)
    click_button(view._table.cellWidget(0, view._CONFIGURE_COLUMN))

    # Adopting a new project cutoff does not displace the row's own Basis Precision.
    strip.cutoff_energy_change_requested.emit(700.0)
    rendered = _run_pristine_row(window, "relax_1", monkeypatch)

    assert "BASIS_PRECISION : FINE" in rendered
    assert "CUT_OFF_ENERGY" not in rendered


def test_a_pristine_row_accepted_at_fine_takes_a_project_cutoff_adopted_later(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QDialog

    from mufinder.app.param_dialog import ParameterDialog
    from tests.support.qt import click_button

    window = main_window
    assert window.open_project(_saved_pristine_project(tmp_path, "PristineDefaultFine"))
    view = window._pristine_relaxation_view
    strip = view.project_defaults_strip

    monkeypatch.setattr(ParameterDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted)
    click_button(view._table.cellWidget(0, view._CONFIGURE_COLUMN))

    strip.cutoff_energy_change_requested.emit(600.0)
    rendered = _run_pristine_row(window, "relax_1", monkeypatch)

    assert "CUT_OFF_ENERGY : 600 eV" in rendered
    assert "BASIS_PRECISION" not in rendered


@pytest.mark.parametrize(
    "initial_params",
    [{"cut_off_energy": 450.0}, {"basis_precision": "PRECISE"}],
    ids=["from-cutoff", "from-precise"],
)
def test_a_pristine_row_explicitly_switched_to_fine_keeps_it_when_a_cutoff_is_adopted(
    main_window,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    initial_params: dict[str, object],
) -> None:
    from PySide6.QtWidgets import QDialog, QRadioButton

    from mufinder.app.param_dialog import ParameterDialog
    from tests.support.qt import click_button

    window = main_window
    assert window.open_project(
        _saved_pristine_project(
            tmp_path,
            "PristineSwitchFine",
            rows=({"label": "relax_1", "params": initial_params},),
        )
    )
    view = window._pristine_relaxation_view
    strip = view.project_defaults_strip

    def _switch_to_fine(dialog: ParameterDialog) -> int:
        (radio,) = [
            radio
            for radio in dialog.findChildren(QRadioButton)
            if radio.accessibleName() == "Basis Precision"
        ]
        radio.click()
        dialog._rows["basis_precision"].editor.set_value("FINE")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ParameterDialog, "exec", _switch_to_fine)
    click_button(view._table.cellWidget(0, view._CONFIGURE_COLUMN))

    # Adopting a project cutoff later must not overwrite the explicit switch to FINE.
    strip.cutoff_energy_change_requested.emit(700.0)
    rendered = _run_pristine_row(window, "relax_1", monkeypatch)

    assert "BASIS_PRECISION : FINE" in rendered
    assert "CUT_OFF_ENERGY" not in rendered


@pytest.mark.parametrize(
    ("row_count", "expected"),
    [
        (1, "Configured 1 pristine relaxation job; input files will be generated on submission"),
        (2, "Configured 2 pristine relaxation jobs; input files will be generated on submission"),
    ],
    ids=["singular", "plural"],
)
def test_pristine_relaxation_configure_status_message_uses_singular_and_plural(
    main_window,
    tmp_path: Path,
    row_count: int,
    expected: str,
) -> None:
    window = main_window
    assert window.open_project(_saved_pristine_project(tmp_path, f"PristineStatus_{row_count}"))
    rows = tuple(
        PristineRelaxationRow(label=f"row_{index}", parameter_values={})
        for index in range(1, row_count + 1)
    )

    window._pristine_relaxation_view.configure_requested.emit(
        main_window_module.PristineRelaxationConfig(name_prefix="pristine_relax", rows=rows)
    )

    assert window.statusBar().currentMessage() == expected
