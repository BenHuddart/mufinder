"""The cluster submission dialog is told each job's initial-SCF k-points from the inputs it sends.

A row's new job is described by the inputs it will be written with, an ended
job run again by the inputs it will be rewritten with (not its previous run's
files) or, when it continues, by the inputs it keeps from its run, and a job
submitted as it stands (as ``Continue relaxation…`` submits the job it has
just rewritten) by the inputs in its folder. The row's k-point grid is the k-point convergence row's key, and the
host is a cubic two-atom cell written with ``SYMMETRY_GENERATE``, so its 48
rotations reduce 2 x 2 x 2 to 1 k-point, 3 x 3 x 3 to 4 and 5 x 5 x 5 to 10.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from uuid import uuid4

import pytest

import mufinder.app.jobs_controller as jobs_controller_module
from mufinder.services.kpoint_parallelism import InitialKpoints, initial_scf_kpoints
from tests.app.main_window.test_remaining_planned_jobs import _jobs, _project, _run, _staged
from tests.support.submission_snapshot import cancel_submission, reopen_saved


def _record_cluster_dialog(window, monkeypatch: pytest.MonkeyPatch) -> list[dict]:  # noqa: ANN001
    """Cancel the cluster dialog of cluster ``alpha``, recording what it was given."""

    cancel_submission(window, monkeypatch, "alpha")
    dialog = jobs_controller_module.ClusterSubmissionDialog
    shown: list[dict] = []
    monkeypatch.setattr(
        jobs_controller_module,
        "ClusterSubmissionDialog",
        lambda **kwargs: shown.append(kwargs) or dialog(**kwargs),
    )
    return shown


def test_new_row_jobs_are_described_by_the_inputs_they_will_be_written_with(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    keys = _staged(window, tmp_path, "kpoint")
    reopen_saved(window, window._document)
    shown = _record_cluster_dialog(window, monkeypatch)

    _run(window, "kpoint", keys, "alpha")

    ((kwargs,),) = [shown]
    counts = sorted(kpoints.count for _label, kpoints in kwargs["kpoint_counts"])
    assert counts == [1, 4]
    assert [label for label, _ in kwargs["kpoint_counts"]] == kwargs["job_labels"]
    # Nothing was written to read them from.
    assert _jobs(window, "kpoint") == []


def test_an_ended_job_run_again_is_described_by_its_new_inputs_not_its_old_files(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    _project(window, tmp_path, "kpoint", ended_target="alpha")
    (job,) = _jobs(window, "kpoint")
    folder = window._job_output_directory(job)
    cell = folder / f"{folder.name}.cell"
    # The previous attempt ran on another grid; the row rewrites it.
    cell.write_text(cell.read_text(encoding="utf-8").replace("3 3 3", "5 5 5"), encoding="utf-8")
    assert "KPOINT_MP_GRID 5 5 5" in cell.read_text(encoding="utf-8")
    shown = _record_cluster_dialog(window, monkeypatch)

    window._jobs._on_resubmit_from_dashboard([job.id])

    ((kwargs,),) = [shown]
    assert kwargs["kpoint_counts"] == [(job.label, InitialKpoints(4))]
    # The submission is over, so nothing it planned is left behind.
    assert window._kpoint_convergence_controller.planned_spec(job.id) is None


def test_a_job_submitted_as_it_stands_is_described_by_the_inputs_in_its_folder(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    _project(window, tmp_path, "kpoint", ended_target="alpha")
    (job,) = _jobs(window, "kpoint")
    job.status = jobs_controller_module.JobStatus.DEFINED
    folder = window._job_output_directory(job)
    cell = folder / f"{folder.name}.cell"
    cell.write_text(cell.read_text(encoding="utf-8").replace("3 3 3", "2 2 2"), encoding="utf-8")
    assert "KPOINT_MP_GRID 2 2 2" in cell.read_text(encoding="utf-8")
    shown = _record_cluster_dialog(window, monkeypatch)

    # The call ``Continue relaxation…`` makes once it has rewritten the job's inputs.
    window._jobs.submit_jobs_on_cluster([job], default_cluster_name="alpha")

    ((kwargs,),) = [shown]
    assert kwargs["kpoint_counts"] == [(job.label, InitialKpoints(1))]


def test_a_job_whose_inputs_cannot_be_read_has_no_count(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    _project(window, tmp_path, "kpoint", ended_target="alpha")
    (job,) = _jobs(window, "kpoint")
    job.status = jobs_controller_module.JobStatus.DEFINED
    folder = window._job_output_directory(job)
    (folder / f"{folder.name}.param").unlink()
    shown = _record_cluster_dialog(window, monkeypatch)

    window._jobs.submit_jobs_on_cluster([job], default_cluster_name="alpha")

    ((kwargs,),) = [shown]
    assert kwargs["kpoint_counts"] == [
        (job.label, InitialKpoints(None, "the inputs could not be read"))
    ]


@pytest.mark.parametrize("workflow", ["muon", "quantum"])
def test_muon_and_quantum_jobs_run_again_are_described_by_their_new_inputs(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workflow: str
) -> None:
    from tests.app.main_window import test_muon_quantum_planned_jobs as planned

    window = main_window
    planned._project(window, tmp_path, workflow, ended_target="alpha")
    (job,) = planned._jobs(window, workflow)
    folder = window._job_output_directory(job)
    cell = folder / f"{folder.name}.cell"
    written = initial_scf_kpoints(
        cell.read_text(encoding="utf-8"),
        (folder / f"{folder.name}.param").read_text(encoding="utf-8"),
    )
    # The previous attempt's cell holds an entry the count does not model.
    cell.write_text(
        cell.read_text(encoding="utf-8") + "\nKPOINT_MP_OFFSET 0.25 0.25 0.25\n", encoding="utf-8"
    )
    assert initial_scf_kpoints(
        cell.read_text(encoding="utf-8"),
        (folder / f"{folder.name}.param").read_text(encoding="utf-8"),
    ) == InitialKpoints(None, "the cell sets KPOINT_MP_OFFSET")
    shown = _record_cluster_dialog(window, monkeypatch)

    window._jobs._on_resubmit_from_dashboard([job.id])

    ((kwargs,),) = [shown]
    assert kwargs["kpoint_counts"] == [(job.label, written)]


def test_a_continued_relaxation_is_described_by_the_inputs_it_keeps(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mufinder.app.workflow_table_utils as workflow_table_utils
    from tests.app.jobs_controller.test_continue_keeps_run_inputs import _adopt_defaults, _run_rows

    # The run used 4 x 4 x 6; the project has adopted 7 x 7 x 9 since, which
    # the row inherits but a continuation does not take.
    ran = _run_rows(tmp_path, "pristine", defaults=(600.0, (4, 4, 6)))["row_1"]
    before = ran.inputs()
    kept = initial_scf_kpoints(before.cell, before.param)
    adopted = initial_scf_kpoints(before.cell.replace("4 4 6", "7 7 9"), before.param)
    assert kept.known and adopted.known and kept != adopted
    _adopt_defaults(ran.window, ran.service, ran.doc, 900.0, (7, 7, 9))
    shown = _record_cluster_dialog(ran.window, monkeypatch)
    monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_k: "continue")

    # Run on a cluster from the row, answering Continue.
    ran.controller().submit([ran.key], target="cluster", default_cluster_name="alpha")

    ((kwargs,),) = [shown]
    assert kwargs["kpoint_counts"] == [(ran.job.label, kept)]
    ran.window.close()


def test_two_jobs_sharing_a_label_keep_a_count_each(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    _project(window, tmp_path, "kpoint", ended_target="alpha")
    (job,) = _jobs(window, "kpoint")
    job.status = jobs_controller_module.JobStatus.DEFINED
    twin = dataclasses.replace(job, id=uuid4())
    monkeypatch.setattr(
        window._jobs, "_submitted_inputs", lambda _c, j, _k: _inputs_of(window, job)
    )

    counts = window._jobs._initial_kpoints_for_jobs([job, twin])

    assert counts == [(job.label, InitialKpoints(4)), (job.label, InitialKpoints(4))]


def _inputs_of(window, job):  # noqa: ANN001, ANN202
    from mufinder.castep_io.input_diff import read_job_inputs

    folder = window._job_output_directory(job)
    return lambda: read_job_inputs(folder, folder.name)
