"""The dashboard and Inspect dialog name why a job failed or stopped."""

from __future__ import annotations

from pathlib import Path

import pytest

from mufinder.app.main_window import MainWindow
from mufinder.cluster_setup import save_cluster_configs
from mufinder.domain.models import Job
from mufinder.domain.enums import EndReason, JobStatus, WorkflowStage
from mufinder.domain.cluster import SLURM_MEMORY_FIELD
from mufinder.domain.text import quote_control
from mufinder.services.failure_diagnosis import out_of_memory_steps
from mufinder.services.project_service import ProjectService
from tests.support.castep_output import memory_run_text
from tests.support.cluster_profiles import builtin_preset
from tests.support.jobs import set_job_state
from tests.support.main_window import capture_failed_job_dialogs

_SLURM_TIMEOUT = (
    "slurmstepd: error: *** JOB 4242 ON node1 CANCELLED AT 2026-10-04T10:00:00 "
    "DUE TO TIME LIMIT ***"
)


def _window_with_job(tmp_path: Path, *, label: str, status: JobStatus):
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / f"{label}.mufinder", label)
    job = service.add_job(
        doc,
        label=label,
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    set_job_state(job, status)
    window._document = doc
    return window, doc, job


def _status_item(window: MainWindow):
    window._refresh_jobs_table()
    item = window._job_dashboard.table.item(0, window._job_dashboard.STATUS_COLUMN)
    assert item is not None
    return item


def test_dashboard_status_names_the_failure_reason(qapp, tmp_path: Path) -> None:
    window, _doc, job = _window_with_job(tmp_path, label="timed_out", status="stopped")
    job.end_reason = EndReason.WALLTIME
    job.error_message = "The scheduler stopped the job when it reached its walltime limit."

    item = _status_item(window)

    assert item.text() == "stopped · walltime"
    # A local job has no runtime to raise, so the cause stands alone.
    assert item.toolTip() == "Ran out of time"
    window.close()


@pytest.mark.parametrize("can_resubmit", [True, False])
def test_dashboard_tooltip_names_resubmit_only_where_the_row_offers_it(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, can_resubmit: bool
) -> None:
    window, _doc, job = _window_with_job(tmp_path, label="oom", status="failed")
    job.end_reason = EndReason.NODE_FAILURE
    job.execution_target = "SCARF"
    job.remote_directory = "/work/oom"
    asked: list[object] = []
    monkeypatch.setattr(
        window._jobs, "can_resubmit", lambda job: asked.append(job.id) or can_resubmit
    )

    item = _status_item(window)

    assert item.text() == "failed · node fail"
    assert ("'Resubmit…' to run it again" in item.toolTip()) is can_resubmit
    # The tooltip and the row's Resubmit slot share one answer per refresh: the
    # rule can be costly.
    asked.clear()
    window._job_dashboard.refresh()
    assert asked == [job.id]
    # A progress change does not ask again: only an active row redraws for it.
    asked.clear()
    window._job_dashboard.refresh_job_status(job.id)
    assert asked == []
    window.close()


@pytest.mark.parametrize(
    ("cluster", "memory"),
    [
        ("SCARF", f"more {quote_control('Memory per CPU (GB)')}"),
        ("Redwood", f"more {quote_control('Memory per core (GB)')}"),
        # A profile removed in cluster setup names no field, built-in name or not.
        ("SCARF-removed", "more memory for each process"),
    ],
)
def test_dashboard_memory_advice_names_the_field_of_the_jobs_profile(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cluster: str, memory: str
) -> None:
    window, _doc, job = _window_with_job(tmp_path, label="oom", status="failed")
    if cluster.endswith("-removed"):
        cluster = cluster.removesuffix("-removed")
        save_cluster_configs(window._settings, [builtin_preset("Redwood")])
    job.end_reason = EndReason.OUT_OF_MEMORY
    job.execution_target = cluster
    job.remote_directory = "/work/oom"
    monkeypatch.setattr(window._jobs, "can_resubmit", lambda _job: True)

    item = _status_item(window)

    assert item.toolTip() == (
        f"Ran out of memory\n\nTo run it again, request either {memory}\n"
        "or more cores per job, so each process holds less"
    )
    window.close()


def test_dashboard_undiagnosed_failure_shows_its_message(qapp, tmp_path: Path) -> None:
    window, _doc, job = _window_with_job(tmp_path, label="odd", status="failed")
    job.error_message = "process exited with code 1"

    item = _status_item(window)

    assert item.text() == "failed · process exited with code 1"
    assert item.toolTip() == "process exited with code 1\n\nUse 'Inspect…' to see the job's logs."
    window.close()


def test_dashboard_active_job_has_no_failure_tooltip(qapp, tmp_path: Path) -> None:
    window, _doc, job = _window_with_job(tmp_path, label="busy", status="running")
    # A stale reason from an earlier run must not leak onto an active row.
    job.end_reason = EndReason.WALLTIME

    item = _status_item(window)

    assert item.text() == "running"
    assert item.toolTip() == ""
    window.close()


def test_dashboard_status_updates_in_place_when_the_reason_arrives(qapp, tmp_path: Path) -> None:
    window, _doc, job = _window_with_job(tmp_path, label="later", status="running")
    first = _status_item(window)

    job.status = JobStatus.ENDED
    job.end_reason = EndReason.WALLTIME
    second = _status_item(window)

    assert second is first
    assert second.text() == "stopped · walltime"
    window.close()


def test_inspect_leads_with_the_cause_and_its_evidence(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, doc, job = _window_with_job(tmp_path, label="timed_out", status="stopped")
    job.remote_job_id = "4242"
    output_dir = doc.project_root / "files" / "convergence_cutoff" / job.label
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "slurm-4242.out").write_text(f"noise\n{_SLURM_TIMEOUT}\n", encoding="utf-8")
    dialogs = capture_failed_job_dialogs(monkeypatch)

    window._jobs.inspect_failed_jobs([job])

    (report,) = dialogs[0]._reports
    assert report.headline == "Ran out of time"
    assert report.details[0] == ("From slurm-4242.out", _SLURM_TIMEOUT)
    assert report.details[1][0] == "Log excerpt"
    assert "[slurm-4242.out]" in report.details[1][1]
    assert report.output_directory == output_dir
    # A local job has no runtime to raise, so no advice names one.
    assert report.next_steps == ()
    window.close()


def test_inspect_headlines_the_recorded_message_when_no_cause_is_found(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, _doc, job = _window_with_job(tmp_path, label="scf", status="failed")
    job.error_message = "CASTEP exited with status 1: SCF cycles did not converge"
    dialogs = capture_failed_job_dialogs(monkeypatch)

    window._jobs.inspect_failed_jobs([job])

    (report,) = dialogs[0]._reports
    assert report.headline == "CASTEP exited with status 1: SCF cycles did not converge"
    assert report.output_directory is None
    assert report.details == (("Recorded message", job.error_message),)
    window.close()


def test_inspect_keeps_a_recorded_cause_the_logs_cannot_show(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, _doc, job = _window_with_job(tmp_path, label="orphan", status="stopped")
    job.end_reason = EndReason.INTERRUPTED
    dialogs = capture_failed_job_dialogs(monkeypatch)

    window._jobs.inspect_failed_jobs([job])

    (report,) = dialogs[0]._reports
    assert report.headline == "MuFinder lost track of the job"
    assert not any(label.startswith("From ") for label, _text in report.details)
    window.close()


def test_inspect_quotes_castep_memory_estimate_for_an_out_of_memory_job(
    main_window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = ProjectService().create_project(tmp_path / "oom.mufinder", "oom")
    job = ProjectService().add_job(
        doc,
        label="oom",
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    set_job_state(job, "failed")
    job.end_reason = EndReason.OUT_OF_MEMORY
    job.remote_job_id = "4242"
    main_window._document = doc
    output_dir = doc.project_root / "files" / "convergence_cutoff" / job.label
    output_dir.mkdir(parents=True, exist_ok=True)
    oom_line = "slurmstepd: error: Detected 1 oom-kill event(s) in StepId=4242.0."
    (output_dir / "slurm-4242.out").write_text(f"{oom_line}\n", encoding="utf-8")
    (output_dir / "oom.castep").write_text(memory_run_text(), encoding="utf-8")
    dialogs = capture_failed_job_dialogs(monkeypatch)

    main_window._jobs.inspect_failed_jobs([job])

    (report,) = dialogs[0]._reports
    assert report.headline == "Ran out of memory"
    assert report.facts == (
        ("CASTEP's estimate", "780.6 MB per process (real use is often higher)"),
        ("Run", "4 k-points on 8 MPI processes"),
    )
    assert report.details[0] == ("From slurm-4242.out", oom_line)
    # The job has no workflow row to run again, so nothing says how to run it again.
    assert report.next_steps == ()
    dialogs.clear()

    # A cluster job the dialog can resubmit is told what to request.
    job.execution_target = "SCARF"
    asked: list[Job] = []
    monkeypatch.setattr(
        main_window._jobs, "can_resubmit", lambda candidate: asked.append(candidate) or True
    )
    other = ProjectService().add_job(
        doc,
        label="oom_2",
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    set_job_state(other, "failed")
    main_window._jobs.inspect_failed_jobs([job, other])

    first, _second = dialogs[0]._reports
    # SCARF is a SLURM profile, so the advice names its memory field.
    assert (first.next_steps_lead, first.next_steps) == out_of_memory_steps(SLURM_MEMORY_FIELD)
    # The dialog's Resubmit… is settled by the first job that has a row, as before.
    assert asked == [job]
