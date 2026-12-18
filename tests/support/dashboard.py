"""Reach the Job Dashboard's action slots from a test."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtWidgets import QWidget

from mufinder.app import job_dashboard as job_dashboard_module
from mufinder.app.job_dashboard import JobDashboard, JobDashboardDeps
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import Job
from mufinder.services.job_progress import JobProgressMonitor
from mufinder.services.project_service import ProjectDocument, ProjectService
from tests.support.jobs import leave_output_on_cluster, set_job_state
from tests.support.row_menu import FakeMenu

#: The row's slots, by what they hold: run (Cancel or Resubmit…), look (Inspect…
#: or Check now) and dismiss (the ✕ button).
RUN_SLOT, LOOK_SLOT, DISMISS_SLOT = 0, 1, 2


def _dashboard(target: Any) -> JobDashboard:
    """Return the :class:`JobDashboard` held by ``target`` (a dashboard, harness or window)."""

    if isinstance(target, JobDashboard):
        return target
    if hasattr(target, "dashboard"):
        return target.dashboard
    return target._job_dashboard


class StubJobRows:
    """Minimal :class:`~mufinder.app.job_dashboard.JobRows` stand-in for standalone dashboards."""

    def __init__(
        self,
        *,
        can_resubmit: Callable[[Job], bool] | None = None,
        memory_field: Callable[[Job], str] | None = None,
    ) -> None:
        self._can_resubmit = can_resubmit or (lambda _job: False)
        self._memory_field = memory_field or (lambda _job: "")

    def can_resubmit(self, job: Job) -> bool:
        return self._can_resubmit(job)

    def answering_rows_once(self):
        return nullcontext()

    def memory_field(self, job: Job) -> str:
        return self._memory_field(job)


@dataclass
class StandaloneDashboard:
    """A standalone :class:`JobDashboard` wired to a scratch project without ``MainWindow``."""

    dashboard: JobDashboard
    service: ProjectService
    document: ProjectDocument | None
    job_rows: StubJobRows
    job_progress: JobProgressMonitor
    parent: QWidget
    actions: list[tuple[str, list[Any]]]
    cancel_and_dismisses: list[list[Any]]
    staleness_fn: Callable[[Job, datetime], str | None]

    @property
    def _job_dashboard(self) -> JobDashboard:
        return self.dashboard

    @property
    def _document(self) -> ProjectDocument | None:
        return self.document

    @_document.setter
    def _document(self, value: ProjectDocument | None) -> None:
        self.document = value

    def refresh(self) -> None:
        self.dashboard.refresh()

    def close(self) -> None:
        self.dashboard.runtime_timer.stop()
        self.parent.close()


def standalone_job_dashboard(
    tmp_path: Path,
    name: str = "Dashboard",
    *,
    staleness: Callable[[Job, datetime], str | None] | None = None,
    can_resubmit: Callable[[Job], bool] | None = None,
    memory_field: Callable[[Job], str] | None = None,
    with_document: bool = True,
) -> StandaloneDashboard:
    """Build a standalone :class:`JobDashboard` backed by a scratch project."""

    service = ProjectService()
    document = (
        service.create_project(tmp_path / f"{name}.mufinder", name) if with_document else None
    )
    parent = QWidget()
    job_rows = StubJobRows(can_resubmit=can_resubmit, memory_field=memory_field)
    job_progress = JobProgressMonitor(
        local_output_paths=lambda _job_id: (),
        request_remote_progress=lambda _job_ids: None,
        parent=parent,
    )
    holder: dict[str, Any] = {
        "harness": None,
        "staleness": staleness or (lambda _job, _now: None),
    }
    dashboard = JobDashboard(
        JobDashboardDeps(
            document=lambda: holder["harness"].document,
            staleness=lambda job, now: holder["harness"].staleness_fn(job, now),
            job_rows=lambda: holder["harness"].job_rows,
            dialog_parent=lambda: parent,
        ),
        job_progress,
        parent=parent,
    )
    actions: list[tuple[str, list[Any]]] = []
    cancel_and_dismisses: list[list[Any]] = []
    dashboard.action_requested.connect(lambda kind, ids: actions.append((kind, list(ids))))
    dashboard.cancel_and_dismiss_requested.connect(
        lambda ids: cancel_and_dismisses.append(list(ids))
    )
    harness = StandaloneDashboard(
        dashboard=dashboard,
        service=service,
        document=document,
        job_rows=job_rows,
        job_progress=job_progress,
        parent=parent,
        actions=actions,
        cancel_and_dismisses=cancel_and_dismisses,
        staleness_fn=holder["staleness"],
    )
    holder["harness"] = harness
    return harness


def slot_button(target, row: int = 0, slot: int = RUN_SLOT):
    """Return the button in ``slot`` of the row's action cell, shown or not."""

    dash = _dashboard(target)
    return dash.table.cellWidget(row, dash.ACTION_COLUMN).row_controls[slot]


def run_button(target, row: int = 0):
    """Return the row's first slot: ``Cancel`` or ``Resubmit…``."""

    return slot_button(target, row, RUN_SLOT)


def look_button(target, row: int = 0):
    """Return the row's second slot: ``Inspect…`` or ``Check now``."""

    return slot_button(target, row, LOOK_SLOT)


def dismiss_button(target, row: int = 0):
    """Return the row's ``✕`` (Dismiss) button."""

    return slot_button(target, row, DISMISS_SLOT)


def row_actions(target, row: int = 0) -> tuple[str, str, str]:
    """Return what each of the row's three slots shows: its label, ``✕``, or ``""``."""

    dash = _dashboard(target)
    cell = dash.table.cellWidget(row, dash.ACTION_COLUMN)
    shown = []
    for slot, button in enumerate(cell.row_controls):
        if button.isHidden():
            shown.append("")
        else:
            shown.append("✕" if slot == DISMISS_SLOT else button.text())
    return tuple(shown)


def job_row(target, job_id) -> int:
    """Return the dashboard row showing ``job_id``."""

    dash = _dashboard(target)
    for row in range(dash.table.rowCount()):
        if dash.row_job_id(dash.table.item(row, 0)) == job_id:
            return row
    raise AssertionError("job row missing")


def open_context_menu(target, monkeypatch, row: int = 0) -> FakeMenu:
    """Right-click the row and return the menu it opened."""

    dash = _dashboard(target)
    monkeypatch.setattr(FakeMenu, "instances", [])
    monkeypatch.setattr(job_dashboard_module, "QMenu", FakeMenu)
    rect = dash.table.visualRect(dash.table.model().index(row, 0))
    dash.table.customContextMenuRequested.emit(rect.center())
    return FakeMenu.instances[-1]


def add_dashboard_job(service, doc, label, status):
    """Add a cutoff-convergence job in ``status`` to ``doc``."""

    job = service.add_job(
        doc,
        label=label,
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    set_job_state(job, status)
    return job


def orphaned_cluster_job(service, doc, label="o0"):
    """Add a stopped cluster job whose output may still be in its remote folder."""

    return leave_output_on_cluster(add_dashboard_job(service, doc, label, "stopped"))


def give_jobs_rows(target, monkeypatch) -> None:
    """Treat every ended job as one whose workflow row still holds it.

    ``Resubmit…`` runs a job's row, so the dashboard offers it only to such a
    job. Dashboard tests that add bare jobs, with no workflow definition, use
    this to stand for a project whose rows hold them.
    """

    from mufinder.app.workflow_submission import RESUBMITTABLE_JOB_STATES

    owner = target.job_rows if hasattr(target, "job_rows") else target._jobs
    monkeypatch.setattr(owner, "can_resubmit", lambda job: job.status in RESUBMITTABLE_JOB_STATES)
