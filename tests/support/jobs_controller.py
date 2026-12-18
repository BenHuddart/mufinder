"""Standalone ``JobsController`` harness without constructing ``MainWindow``.

Tests of :class:`~mufinder.app.jobs_controller.JobsController` and its dashboard
or file-cleanup interactions can drive the real controller, real
:class:`~mufinder.app.job_dashboard.JobDashboard`, real
:class:`~mufinder.services.job_execution_controller.JobExecutionController`,
real :class:`~mufinder.services.job_file_cleanup.JobFileCleanup`, and real
runners without instantiating ``MainWindow`` or its workflow pages.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import UUID

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QMessageBox, QStatusBar, QWidget

from mufinder.app.cluster_controller import ClusterController
from mufinder.app.job_dashboard import ClusterQueueStatus, JobDashboard, JobDashboardDeps
from mufinder.app.jobs_controller import JobsController, JobsControllerDeps
from mufinder.app.keyword_catalog_guard import KeywordCatalogGuard
from mufinder.app.workflow_controllers import (
    WorkflowControllerContext,
    WorkflowJobController,
    all_planned_jobs,
    dedupe_jobs,
    job_folder,
    job_seed,
)
from mufinder.app.workflow_submission import WorkflowSubmissionCoordinator
from mufinder.domain.models import CalculationRun, Job
from mufinder.services.job_execution_controller import JobExecutionController
from mufinder.services.job_file_cleanup import JobFileCleanup
from mufinder.services.job_paths import definition_output_directory
from mufinder.services.source_candidates import quantum_seed_name_for_key
from mufinder.services.job_progress import JobProgressMonitor
from mufinder.services.job_results import max_force_for_job, total_energy_for_job
from mufinder.services.local_runner import LocalJobRunner
from mufinder.services.project_service import ProjectDocument, ProjectService
from mufinder.settings import application_settings


class StandaloneJobsHarness(QWidget):
    """Real ``JobsController`` + ``JobDashboard`` + services wired without ``MainWindow``.

    Subclasses ``QWidget`` so it serves directly as a dialog parent and
    top-level window for keyboard/focus tests, and automatically shuts down its
    runners and timers on close. Exposes ``_jobs``, ``_job_dashboard``,
    ``_document``, ``_project_service``, ``_job_execution``, ``_local_runner``,
    ``_cluster_runner``, ``_job_file_cleanup``, ``_job_progress``,
    ``_active_run_by_job``, ``_workflow_controllers``,
    ``_keyword_catalog_guard``, ``statusBar()``, ``_refresh_jobs_table()``,
    ``_job_output_directory()`` and ``_job_seed_name()``.
    """

    def __init__(
        self,
        tmp_path: Path,
        *,
        name: str = "JobsHarness",
        document: ProjectDocument | None = None,
        project_service: ProjectService | None = None,
        create_document: bool = True,
        connect_runners: bool = True,
        stop_check_timer: bool = True,
    ) -> None:
        super().__init__()
        self._closed = False
        self._project_service = project_service or ProjectService()
        if document is not None:
            self._document: ProjectDocument | None = document
        elif create_document:
            self._document = self._project_service.create_project(
                tmp_path / f"{name}.mufinder", name
            )
        else:
            self._document = None

        self._parent = self
        self._status_bar = QStatusBar(self)
        self._settings: QSettings = application_settings()
        self._workflow_controllers: list[WorkflowJobController] = []
        self._active_run_by_job: dict[UUID, UUID] = {}
        self._dashboard_flush_pending = False

        self.flushes: list[dict[str, Any]] = []
        self.journal_refreshes = 0
        self.persisted_ui_state: list[dict[str, Any]] = []
        self.castep_setup_opens = 0
        self.cluster_setup_opens = 0
        self.submitted_rows: list[list[object]] = []
        self.cleanup_reports: list[tuple[str, Any]] = []

        self._local_runner = LocalJobRunner(self._parent)
        self._cluster_runner = ClusterController(self._parent, settings=self._settings)
        self._job_progress = JobProgressMonitor(
            local_output_paths=self._local_runner.output_candidates,
            request_remote_progress=lambda job_ids: self._job_execution.read_cluster_progress(
                job_ids
            ),
            parent=self._parent,
        )
        self._cluster_runner.geometry_progress_read.connect(
            self._job_progress.accept_remote_progress
        )
        self._job_execution = JobExecutionController(
            document_getter=lambda: self._document,
            project_service=self._project_service,
            local_runner=self._local_runner,
            cluster_runner=self._cluster_runner,
            job_output_directory=lambda job: self._job_output_directory(job),
            job_seed_name=lambda job: self._job_seed_name(job),
            active_run_by_job=self._active_run_by_job,
            retrieval_for_job=lambda job: self._jobs.retrieval_flags_for_job(job),
            remote_directory_for_job=lambda job: self._jobs.infer_remote_job_directory(job),
        )
        self._job_file_cleanup = JobFileCleanup(
            document_getter=lambda: self._document,
            job_output_directory=lambda job: self._job_output_directory(job),
            job_seed_name=lambda job: self._job_seed_name(job),
            active_run_by_job=self._active_run_by_job,
            planned_jobs=lambda: all_planned_jobs(self._workflow_controllers),
        )
        self._workflow_submission = WorkflowSubmissionCoordinator(dedupe_jobs=dedupe_jobs)
        self._cluster_queue_status = ClusterQueueStatus(self._parent)
        self._keyword_catalog_guard = KeywordCatalogGuard(
            parent=self._parent,
            settings=self._settings,
            open_setup=self._open_castep_setup_dialog,
        )

        self._jobs = JobsController(
            JobsControllerDeps(
                document=lambda: self._document,
                dialog_parent=lambda: self._parent,
                status_bar=lambda: self._status_bar,
                job_output_directory=lambda job: self._job_output_directory(job),
                job_seed_name=lambda job: self._job_seed_name(job),
                workflow_controllers=lambda: self._workflow_controllers,
                refresh_jobs_table=lambda: self._refresh_jobs_table(),
                refresh_journal_view=lambda: self._refresh_journal_view(),
                request_dashboard_flush=lambda **kwargs: self._request_dashboard_flush(**kwargs),
                persist_document_ui_state=lambda **kwargs: self._persist_document_ui_state(
                    **kwargs
                ),
                with_kpoint_status_note=lambda message: message,
                open_castep_setup_dialog=lambda: self._open_castep_setup_dialog(),
                open_cluster_setup_dialog=lambda: self._open_cluster_setup_dialog(),
                edit_cluster_during_submission=lambda *args, **kwargs: (
                    self._edit_cluster_during_submission(*args, **kwargs)
                ),
                keyword_catalog_guard=lambda: self._keyword_catalog_guard,
                job_dashboard=lambda: self._job_dashboard,
                dashboard_flush_pending=lambda: self._dashboard_flush_pending,
            ),
            project_service=self._project_service,
            settings=self._settings,
            job_execution=self._job_execution,
            local_runner=self._local_runner,
            cluster_runner=self._cluster_runner,
            job_file_cleanup=self._job_file_cleanup,
            job_progress=self._job_progress,
            active_run_by_job=self._active_run_by_job,
            cluster_status=self._cluster_queue_status,
            parent=self._parent,
        )
        if stop_check_timer:
            self._jobs.check_timer.stop()

        self._job_dashboard = JobDashboard(
            JobDashboardDeps(
                document=lambda: self._document,
                staleness=lambda job, now: self._job_execution.staleness(job, now=now),
                job_rows=lambda: self._jobs,
                dialog_parent=lambda: self._parent,
            ),
            self._job_progress,
            parent=self._parent,
        )
        self._job_dashboard.action_requested.connect(self._on_dashboard_action_requested)
        self._job_dashboard.cancel_and_dismiss_requested.connect(self._jobs.cancel_and_dismiss)
        self._job_dashboard.show_dismissed_toggled.connect(
            lambda _shown: self._refresh_jobs_table()
        )
        for widget in self._cluster_queue_status.widgets():
            self._status_bar.addPermanentWidget(widget)
        self._jobs.sync_cluster_status_widgets()
        if connect_runners:
            self._jobs.connect_runners()

    # -- Convenience properties & MainWindow-compatible helpers -----------------

    @property
    def jobs(self) -> JobsController:
        return self._jobs

    @property
    def dashboard(self) -> JobDashboard:
        return self._job_dashboard

    @property
    def document(self) -> ProjectDocument | None:
        return self._document

    @document.setter
    def document(self, value: ProjectDocument | None) -> None:
        self._document = value

    @property
    def service(self) -> ProjectService:
        return self._project_service

    def statusBar(self) -> QStatusBar:  # noqa: N802 - Qt API parity
        return self._status_bar

    def _run_for_job(self, job_id: UUID) -> CalculationRun | None:
        return self._job_execution.run_for_job(job_id)

    def _job_output_directory(self, job: Job) -> Path | None:
        return job_folder(
            self._workflow_controllers,
            self._document,
            job,
            quantum_seed_name=lambda definition, key: quantum_seed_name_for_key(
                self._document, definition, key
            ),
        )

    def _job_seed_name(self, job: Job) -> str:
        return job_seed(self._workflow_controllers, job, self._job_output_directory)

    def _refresh_jobs_table(self) -> None:
        self._job_dashboard.refresh()
        self._jobs.sync_cluster_status_widgets()
        for controller in self._workflow_controllers:
            if controller.refreshes_on_dashboard_sync:
                controller.refresh_view()

    def _refresh_journal_view(self) -> None:
        self.journal_refreshes += 1

    def _request_dashboard_flush(self, **kwargs: Any) -> None:
        self._dashboard_flush_pending = True
        self.flushes.append(dict(kwargs))

    def _flush_dashboard(self) -> None:
        if not self._dashboard_flush_pending:
            return
        self._dashboard_flush_pending = False
        self._refresh_jobs_table()
        if self._document is not None:
            self._project_service.save_project(self._document)

    def _persist_document_ui_state(self, **kwargs: Any) -> bool | None:
        self.persisted_ui_state.append(dict(kwargs))
        if self._document is None:
            return None
        try:
            self._project_service.save_project(self._document)
        except (OSError, ValueError):
            failure_message = str(kwargs.get("failure_message", ""))
            if failure_message:
                self._status_bar.showMessage(failure_message)
            return False
        return None

    def _open_castep_setup_dialog(self) -> None:
        self.castep_setup_opens += 1

    def _open_cluster_setup_dialog(self) -> None:
        self.cluster_setup_opens += 1

    def _edit_cluster_during_submission(self, *_args: Any, **_kwargs: Any) -> None:
        self.cluster_setup_opens += 1
        return None

    def _on_open_in_stage_from_dashboard(self, job_ids: list[UUID]) -> None:
        del job_ids

    def _on_dashboard_action_requested(self, kind: str, job_ids: list[UUID]) -> None:
        if kind == "open":
            self._on_open_in_stage_from_dashboard(job_ids)
        else:
            self._jobs.handle_dashboard_action(kind, job_ids)

    def _report_cleanup_outcome(self, done: str, outcome: Any) -> None:
        from mufinder.domain.text import folder_outcome_status

        self.cleanup_reports.append((done, outcome))
        self._status_bar.showMessage(
            folder_outcome_status(
                done,
                deleted=len(outcome.deleted),
                archived=len(outcome.archived),
                kept=len(outcome.kept_folders),
            )
        )
        self._show_kept_folders(outcome.kept_folders)

    def _show_kept_folders(self, kept: Any, *, title: str = "Folders kept") -> None:
        from mufinder.app.cluster_ui_utils import show_detailed_warning
        from mufinder.domain.text import kept_folders_message

        if kept:
            message = kept_folders_message(kept)
            show_detailed_warning(self._parent, title, message.summary, details=message.details)

    def workflow_context(self) -> WorkflowControllerContext:
        """Build a :class:`WorkflowControllerContext` wired to this harness's real ``JobsController``."""

        return WorkflowControllerContext(
            document=lambda: self._document,
            project_service=self._project_service,
            job_execution=self._job_execution,
            submission_coordinator=self._workflow_submission,
            submit_jobs_locally=lambda *args, **kwargs: self._jobs.submit_jobs_locally(
                *args, **kwargs
            ),
            submit_jobs_on_cluster=lambda *args, **kwargs: self._jobs.submit_jobs_on_cluster(
                *args, **kwargs
            ),
            prepare_jobs_for_resubmission=lambda jobs, **kwargs: (
                self._jobs.prepare_jobs_for_resubmission(jobs, **kwargs)
            ),
            show_info=lambda title, text: QMessageBox.information(self._parent, title, text),
            request_dashboard_flush=lambda **kwargs: self._request_dashboard_flush(**kwargs),
            persist_ui_state=lambda **kwargs: self._persist_document_ui_state(**kwargs),
            status_message=lambda message: self._status_bar.showMessage(message),
            jobs_free_to_start=lambda jobs: self._jobs.without_jobs_in_another_jobs_folder(jobs),
            set_submitted_rows=lambda keys: self.submitted_rows.append(list(keys)),
            definition_output_directory=lambda definition: definition_output_directory(
                self._document, definition
            ),
            job_output_directory=lambda job: self._job_output_directory(job),
            job_seed_name=lambda job: self._job_seed_name(job),
            job_file_cleanup=self._job_file_cleanup,
            run_for_job=lambda job_id: self._run_for_job(job_id),
            total_energy_for_job=lambda job_id: total_energy_for_job(self._document, job_id),
            max_force_for_job=lambda job_id: max_force_for_job(self._document, job_id),
            show_warning=lambda title, text: QMessageBox.warning(self._parent, title, text),
            refresh_jobs_table=lambda: self._refresh_jobs_table(),
            cancel_jobs=lambda jobs, **options: self._jobs.cancel_jobs(jobs, **options),
            prompt_job_file_disposition=lambda **q: self._jobs.prompt_job_file_disposition(**q),
            report_cleanup_outcome=lambda done, outcome: self._report_cleanup_outcome(
                done, outcome
            ),
        )

    def _shutdown(self) -> None:
        self._jobs.check_timer.stop()
        self._job_dashboard.runtime_timer.stop()
        self._jobs.close_progress_dialogs()
        self._local_runner.shutdown()
        self._cluster_runner.shutdown()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API naming
        if not self._closed:
            self._closed = True
            self._shutdown()
        super().closeEvent(event)


def standalone_jobs_controller(
    tmp_path: Path,
    *,
    name: str = "JobsHarness",
    document: ProjectDocument | None = None,
    project_service: ProjectService | None = None,
    create_document: bool = True,
    connect_runners: bool = True,
    stop_check_timer: bool = True,
) -> StandaloneJobsHarness:
    """Build a standalone :class:`StandaloneJobsHarness` without ``MainWindow``."""

    return StandaloneJobsHarness(
        tmp_path,
        name=name,
        document=document,
        project_service=project_service,
        create_document=create_document,
        connect_runners=connect_runners,
        stop_check_timer=stop_check_timer,
    )
