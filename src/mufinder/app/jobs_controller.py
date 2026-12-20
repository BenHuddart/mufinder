"""The jobs controller: what happens to jobs when the user acts on them.

``JobsController`` carries out every job action the Job Dashboard, the workflow
rows and the workflow controllers ask for: local and cluster submission (with
their dialogs, the cluster connection and the waits on the cluster worker),
resubmission, Continue relaxation, cancel, inspect, ``Check now`` and
dismiss. It asks and reports through dialogs and the status bar and leaves
every change of job state to :class:`~mufinder.services.JobExecutionController`
and :class:`~mufinder.services.project_service.ProjectService`
(see :doc:`/job_lifecycle`, Jobs controller).

It holds no reference to the main window. What it needs from the window (the
open document, page refreshes, the workflow controllers and the setup dialogs)
comes through :class:`JobsControllerDeps`, late-bound, as the workflow
controllers take theirs through ``WorkflowControllerContext``.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
import contextlib
from dataclasses import replace
from functools import partial
from html import escape
from pathlib import Path
import posixpath
from uuid import UUID
from dataclasses import dataclass, field

from mufinder.app.action_errors import run_guarded_action
from mufinder.app.blocking_call import BlockingCallCancelled, run_blocking_call
from mufinder.app.job_dashboard import ClusterQueueStatus, JobDashboard
import logging
from mufinder.domain.models import Result
from mufinder.app.cluster_ui_utils import prompt_for_cluster_credentials, prompt_to_trust_host_key
from mufinder.app.theme import charge_badge_html, current_palette
from mufinder.app.workflow_controllers import merge_controller_result, validate_controller_artifacts
from mufinder.castep_io.input_diff import (
    JobInputTexts,
    overlay_job_inputs,
    read_job_inputs,
    write_job_inputs,
)
from mufinder.castep_io.continuation import inputs_differ, settings_kept_from_checkpoint
from mufinder.castep_io.output_parser import CastepMemoryReport, CastepResult
from mufinder.castep_io.validators import CastepValidationError, validate_geometry_iterations
from mufinder.services.cluster_status import (
    ClusterConnectionTone,
    cluster_status,
    refreshable_cluster_names,
)
from mufinder.services.source_candidates import job_charge_states
from mufinder.services.job_artifacts import ParsedJobArtifacts, collect_job_artifacts
from mufinder.services.job_paths import job_output_files
from mufinder.services.job_reconcile import JobEvidence, OutputState, about_this_submission
from mufinder.services.analysis_workspaces import relaxation_removal_note
from mufinder.services.ssh_client import (
    SSHAuthenticationError,
    SSHUnknownHostKeyError,
    save_trusted_host_key,
)

from PySide6.QtCore import (
    QEvent,
    QObject,
    QEventLoop,
    QSettings,
    QTimer,
    Qt,
    Signal,
)
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QDialog,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QStatusBar,
    QWidget,
)
from mufinder.castep_setup import load_castep_setup
from mufinder.cluster_setup import load_cluster_config, load_cluster_configs
from mufinder.domain.cluster import ClusterConfig, ClusterSubmissionConfig
from mufinder.domain.enums import EndReason, JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import (
    Job,
)
from mufinder.app.cluster_submission_dialog import ClusterSubmissionDialog
from mufinder.app.cluster_ui_utils import (
    WarningText,
    cancel_failures_warning,
    cluster_not_set_up_warning,
    connection_failures_warning,
    format_cluster_connection_error,
    reconnect_to_cancel_question,
    removal_goes_ahead_note,
    show_detailed_warning,
)
from mufinder.app.keyword_catalog_guard import KeywordCatalogGuard
from mufinder.app.export_dialogs import open_containing_folder
from mufinder.app.failed_job_dialog import FailedJobAction, FailedJobDialog
from mufinder.domain.text import (
    listed,
    plural,
    quote_control,
    submission_failures_summary,
)
from mufinder.app.adapter_common import inherited_project_default_names
from mufinder.app.continue_relaxation_dialog import ContinueRelaxationDialog
from mufinder.app.geometry_progress_dialog import (
    GeometryProgressDialog,
)
from mufinder.app.submission_dialog import LocalSubmissionDialog
from mufinder.app.workflow_submission import (
    RESUBMITTABLE_JOB_STATES,
    RUN_AGAIN_STATES,
    OnAccepted,
    RunAgainPlan,
    changed_job_refusal,
    changed_jobs_refusal_message,
    job_charge_summary,
    job_confirmation_label,
    job_display_label,
)
from mufinder.app.workflow_controllers import (
    ContinuationInputWriteError,
    RelaxationController,
    WorkflowJobController,
    controller_for_stage,
    dedupe_jobs,
    owning_controller,
    planned_job_entry,
    planned_job_spec,
)
from mufinder.castep_io.geometry_progress import GeometryProgress
from mufinder.app.cluster_controller import (
    CANCEL_CONNECTION_LOST,
    CANCEL_NOT_CONNECTED,
    CANCEL_REFUSED,
    CLOSED_BEFORE_SUBMITTING,
    ClusterController,
)
from mufinder.services.cluster_runner import CheckpointProbeResult, CheckpointProbeStatus
from mufinder.services.cluster_security import same_credential_target
from mufinder.services.keychain import credential_store_for_display, uses_stored_passwords
from mufinder.services.cluster_submission_planner import (
    ClusterSubmissionPlan,
    can_reuse_cluster_connection,
    plan_cluster_submission,
    unsafe_job_labels_message,
)
from mufinder.services.job_execution_controller import (
    CancelPlan,
    JobExecutionController,
    PreparedClusterSubmission,
    remember_cluster_submission,
    remember_local_cores,
    remembered_cluster_submission,
    remembered_local_cores,
)
from mufinder.services.failure_diagnosis import (
    FailureDiagnosis,
    castep_memory_report,
    failed_job_report,
)
from mufinder.services.job_artifacts import (
    RetrievalFlags,
)
from mufinder.services.job_file_cleanup import (
    JobFileCleanup,
)
from mufinder.services.job_paths import (
    job_directory_label,
)
from mufinder.services.job_monitoring import (
    awaits_cluster_answer,
    has_unretrieved_cluster_output,
    is_cluster_job,
    job_is_imported,
    job_resumes_from_checkpoint,
    result_not_recorded,
    unretrieved_output_note,
)
from mufinder.services.job_progress import JobProgressMonitor
from mufinder.services.local_runner import LocalJobRunner
from mufinder.app import workflow_table_utils
from mufinder.app.workflow_table_utils import DONT_CANCEL_TEXT
from mufinder.services.project_service import (
    CONTINUABLE_JOB_STATUSES,
    ProjectDocument,
    ProjectService,
)
from mufinder.services.project_summary import (
    job_stage_title,
)
from mufinder.services.ssh_client import (
    SSHCredentials,
)
from mufinder.workflow.naming import cluster_workflow_directory_fragment
from mufinder.workflow.renderer import render_job
from mufinder.services.kpoint_parallelism import InitialKpoints, initial_scf_kpoints


_LOG = logging.getLogger(__name__)

_DASHBOARD_ACTION_LABELS: dict[str, str] = {
    "resubmit": "resubmitting jobs",
    "check_now": "checking jobs",
    "cancel": "cancelling jobs",
    "inspect": "inspecting jobs",
    "dismiss": "dismissing jobs",
}


#: What ``Start again`` does, as a line of the ``Run again`` question.
START_AGAIN_LINE = (
    f"{quote_control('Start again')} deletes the previous output, including the checkpoint, "
    "and rebuilds the inputs from the row."
)


def checkpoint_line(probes: Sequence[CheckpointProbeResult]) -> str:
    """Return the run-again question's line on the jobs' checkpoints.

    ``probes`` are those of the jobs that may continue: each either has
    a checkpoint or could not be checked (an absent one is never asked about).
    The reasons a check failed are named once each.
    """

    total = len(probes)
    unknown = [probe for probe in probes if probe.status == CheckpointProbeStatus.UNAVAILABLE]
    found = total - len(unknown)
    if not unknown:
        if total == 1:
            return "It has a checkpoint to continue from."
        return "Each has a checkpoint to continue from."
    reasons = "; ".join(dict.fromkeys(probe.reason for probe in unknown if probe.reason))
    because = f" ({reasons})" if reasons else ""
    without = "A job without one starts again from the beginning."
    if not found:
        if total == 1:
            return (
                f"Its checkpoint could not be checked{because}. Without one, Continue "
                "starts it again from the beginning."
            )
        return f"Their checkpoints could not be checked{because}. {without}"
    return (
        f"{found} {'has' if found == 1 else 'have'} a checkpoint; {len(unknown)} could not be "
        f"checked{because}. {without}"
    )


#: Why a job about to run locally cannot continue: the checkpoint in its folder
#: is from a local run, and a cluster run has rewritten the inputs beside it since.
CHECKPOINT_OLDER_THAN_INPUTS: tuple[str, ...] = ("checkpoint older than its inputs",)


def cannot_continue_lines(
    blocked: Sequence[tuple[Job, tuple[str, ...]]],
    labels: Mapping[UUID, str] | None = None,
) -> tuple[str, str]:
    """Return the run-again question's line on jobs that cannot continue, and its details.

    ``blocked`` pairs each such job with the settings changed since its run
    that require a fresh run, in the user's words, with nothing
    when its run's inputs could not be read or its new ones built, or with
    :data:`CHECKPOINT_OLDER_THAN_INPUTS`. ``labels``
    names the jobs (:func:`~mufinder.app.workflow_submission.job_display_label`). The details name each job's
    reason on a line of its own when there is more than one job.
    """

    names_by_id = dict(labels or {})

    def label(job: Job) -> str:
        return names_by_id.get(job.id, job.label)

    older = [job for job, names in blocked if names == CHECKPOINT_OLDER_THAN_INPUTS]
    changed = [
        (job, names) for job, names in blocked if names and names != CHECKPOINT_OLDER_THAN_INPUTS
    ]
    unread = [job for job, names in blocked if not names]
    lines: list[str] = []
    if len(changed) == 1:
        job, names = changed[0]
        lines.append(
            f"'{label(job)}' cannot continue. MuFinder requires a fresh run for changes to "
            f"the {listed(list(names))}."
        )
    elif changed:
        union = list(dict.fromkeys(name for _job, names in changed for name in names))
        lines.append(
            f"{plural(len(changed), 'job')} cannot continue. MuFinder requires a fresh run "
            f"for changes to the {listed(union)}."
        )
    if len(unread) == 1:
        lines.append(
            f"'{label(unread[0])}' cannot continue: the input files of its run could not be read "
            "or its new ones built, so they cannot be compared."
        )
    elif unread:
        lines.append(
            f"{plural(len(unread), 'job')} cannot continue: the input files of their runs could "
            "not be read or their new ones built, so they cannot be compared."
        )
    if len(older) == 1:
        lines.append(
            f"'{label(older[0])}' cannot continue: the checkpoint in its folder is from a local "
            "run before its last cluster run, so it does not match the folder's input files."
        )
    elif older:
        lines.append(
            f"{plural(len(older), 'job')} cannot continue: the checkpoints in their folders are "
            "from local runs before their last cluster runs, so they do not match the folders' "
            "input files."
        )
    details = (
        "\n".join(
            f"{label(job)}: {listed(list(names)) if names else 'inputs not compared'}"
            for job, names in blocked
        )
        if len(blocked) > 1
        else ""
    )
    return " ".join(lines), details


class _HeldOpen(QObject):
    """Keep a submission's progress dialog up until the wait it shows ends.

    The submission records and saves its jobs in the open project, so the
    window stays blocked until then (#401). A Cancel key and closing the dialog only
    call ``on_cancel``, when the wait has one. Remove the filter before the
    program closes the dialog.
    """

    def __init__(self, dialog: QProgressDialog, on_cancel: Callable[[], None] | None = None):
        super().__init__(dialog)
        self._on_cancel = on_cancel
        dialog.installEventFilter(self)

    def eventFilter(self, _watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API naming
        # Escape, the Cancel key and the platform's Cancel shortcut (Cmd+. on macOS).
        cancel_key = event.type() == QEvent.Type.KeyPress and (
            event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Cancel)
            or event.matches(QKeySequence.StandardKey.Cancel)
        )
        if not cancel_key and event.type() != QEvent.Type.Close:
            return False
        event.ignore() if event.type() == QEvent.Type.Close else event.accept()
        if self._on_cancel is not None:
            self._on_cancel()
        return True


@dataclass
class _CancelTally:
    """What one cancel request came to, for its status bar message."""

    #: Jobs whose cancel went to a runner: local, or to a cluster's scheduler.
    requested: int = 0
    #: Jobs cancelled in the project only, and their clusters by casefolded name.
    project_only: int = 0
    uncontacted: dict[str, str] = field(default_factory=dict)
    #: Jobs left active because the user chose not to reconnect, and their clusters.
    kept: int = 0
    kept_on: dict[str, str] = field(default_factory=dict)

    def add_project_only(self, jobs: Sequence[Job]) -> None:
        for job in jobs:
            target = job.execution_target.strip()
            self.uncontacted.setdefault(target.casefold(), target)
        self.project_only += len(jobs)

    def add_kept(self, groups: Mapping[str, Sequence[Job]]) -> None:
        for name, group in groups.items():
            self.kept_on.setdefault(name.casefold(), name)
            self.kept += len(group)

    def message(self, reports: Sequence[str] = ()) -> str:
        """Return the status bar message, followed by ``reports`` that came meanwhile."""

        parts: list[str] = []
        requested = f"Cancellation requested for {plural(self.requested, 'job')}"
        if self.project_only:
            where = " or ".join(self.uncontacted.values())
            in_project = f"ancelled {plural(self.project_only, 'job')} in the project"
            not_contacted = f"{where} was not contacted for jobs it could not be asked about"
            parts.append(
                f"{requested}; c{in_project} ({not_contacted})"
                if self.requested
                else f"C{in_project}; {not_contacted}"
            )
        elif self.requested:
            parts.append(requested)
        if self.kept:
            parts.append(
                f"Did not cancel {plural(self.kept, 'job')} on {listed(list(self.kept_on.values()))}"
            )
        parts.extend(reports)
        return "; ".join(
            part if index == 0 else f"{part[0].lower()}{part[1:]}"
            for index, part in enumerate(parts)
        )


@dataclass(frozen=True)
class JobsControllerDeps:
    """The window's state and helpers the jobs controller uses, late-bound."""

    document: Callable[[], ProjectDocument | None]
    #: The widget dialogs and prompts are parented to.
    dialog_parent: Callable[[], QWidget]
    status_bar: Callable[[], QStatusBar]
    job_output_directory: Callable[[Job], Path | None]
    job_seed_name: Callable[[Job], str]
    workflow_controllers: Callable[[], Sequence[WorkflowJobController]]
    refresh_jobs_table: Callable[[], None]
    refresh_journal_view: Callable[[], None]
    request_dashboard_flush: Callable[..., None]
    persist_document_ui_state: Callable[..., None]
    with_kpoint_status_note: Callable[[str], str]
    open_castep_setup_dialog: Callable[[], None]
    open_cluster_setup_dialog: Callable[[], None]
    edit_cluster_during_submission: Callable[..., object]
    keyword_catalog_guard: Callable[[], KeywordCatalogGuard]
    job_dashboard: Callable[[], JobDashboard]
    #: Whether a coalesced dashboard refresh is waiting to run.
    dashboard_flush_pending: Callable[[], bool]


def _may_still_write(job: Job) -> bool:
    """Return whether ended cluster ``job`` may still put output into its folder.

    Not once dismissed: its Dismiss confirmation says its output will not be
    retrieved, and a later run owns the folder, so a check reads none
    (:meth:`~mufinder.services.job_execution_controller.JobExecutionController.check_target`).
    """

    return job.dismissed_at is None and (
        awaits_cluster_answer(job) or has_unretrieved_cluster_output(job)
    )


class JobsController(QObject):
    """Carries out the user's job actions; state changes go through the services."""

    def __init__(
        self,
        deps: JobsControllerDeps,
        *,
        project_service: ProjectService,
        settings: QSettings,
        job_execution: JobExecutionController,
        local_runner: LocalJobRunner,
        cluster_runner: ClusterController,
        job_file_cleanup: JobFileCleanup,
        job_progress: JobProgressMonitor,
        active_run_by_job: dict[UUID, UUID],
        cluster_status: ClusterQueueStatus,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._deps = deps
        self._project_service = project_service
        self._settings = settings
        self._job_execution = job_execution
        self._local_runner = local_runner
        self._cluster_runner = cluster_runner
        self._job_file_cleanup = job_file_cleanup
        # Checks treat a removed row's job waiting for its cancel as the clean-up holds it.
        job_execution.track_waiting_removals(job_file_cleanup.awaits_removal)
        # The removed rows' jobs whose records went once their cancel was confirmed,
        # in the project they went from.
        self._settled_removals: set[UUID] = set()
        self._settled_in: ProjectDocument | None = None
        self._job_progress = job_progress
        self._active_run_by_job = active_run_by_job
        self._geometry_progress_dialogs: dict[UUID, GeometryProgressDialog] = {}
        self._job_progress.progress_changed.connect(self._on_job_progress_changed)
        self._cluster_connection_label = cluster_status.connection_label
        self._cluster_queue_checked_label = cluster_status.queue_checked_label
        self._cluster_refresh_button = cluster_status.refresh_button
        self._cluster_refresh_button.clicked.connect(self._on_refresh_cluster_queue)
        self._cluster_last_connected_name: str | None = None
        self._cluster_lost_names: set[str] = set()
        # While Cancel offers to reconnect, a failed cancel's status waits for
        # the cancel's own, which then says both, and no check of cluster jobs
        # is queued: on the worker it would run ahead of the cancels still to
        # come (see _cancel_after_reconnecting).
        self._cancel_offers_open = 0
        self._held_cancel_reports: list[str] = []
        # Jobs whose cancel was asked for while they were being submitted: each
        # is cancelled on its scheduler once its submission brings a job ID.
        self._cancel_when_submitted: set[UUID] = set()
        # Active submission batches' accepted jobs, and job IDs whose
        # ``submit_jobs`` milestone was already written before a closing cancel
        # ended them.
        self._active_batch_submissions: list[list[Job]] = []
        self._recorded_batch_submission_ids: set[UUID] = set()
        self._cluster_status_tone = ClusterConnectionTone.NEUTRAL
        self._queue_refreshes_pending = 0
        # Every minute, check each active job: a local one against the local
        # runner and its output folder, a cluster one against the scheduler
        # and its remote folder. The handler is cheap when no job is active.
        self.check_timer = QTimer(self)
        self.check_timer.setInterval(60_000)
        self.check_timer.timeout.connect(self.check_jobs)
        self.check_timer.start()

    def connect_runners(self) -> None:
        """Apply what the local and cluster runners report to the jobs they name."""

        self._local_runner.job_started.connect(self._on_local_job_started)
        self._local_runner.job_finished.connect(self._on_local_job_finished)
        self._local_runner.job_failed.connect(self._on_local_job_failed)
        self._local_runner.job_cancelled.connect(self._on_local_job_cancelled)
        self._local_runner.status_changed.connect(self._on_local_job_status_changed)

        self._cluster_runner.job_cancelled.connect(self._on_cluster_job_cancelled)
        self._cluster_runner.job_checked.connect(self._on_cluster_job_checked)
        self._cluster_runner.connection_status_changed.connect(
            self._on_cluster_connection_status_changed
        )
        self._cluster_runner.queue_checked.connect(self._on_cluster_queue_checked)
        self._cluster_runner.poll_failed.connect(self._on_cluster_poll_failed)
        self._cluster_runner.abandoned_job_cancel_failed.connect(
            self._on_abandoned_cluster_job_cancel_failed
        )
        self._cluster_runner.cancels_failed.connect(self._on_cluster_cancels_failed)
        # Emitted while the window closes; the close saves what they record.
        self._cluster_runner.submission_cut_off.connect(
            lambda job_id: self._job_execution.note_submission_cut_off(job_id)
        )
        self._cluster_runner.closing_cancel_not_sent.connect(self._on_closing_cancel_not_sent)

    @property
    def _document(self) -> ProjectDocument | None:
        return self._deps.document()

    def _parent(self) -> QWidget:
        return self._deps.dialog_parent()

    def _refresh_all_workflow_views(self) -> None:
        """Refresh the Job Dashboard and every registered workflow controller."""

        self._deps.refresh_jobs_table()
        if self._document is None:
            return
        for controller in self._deps.workflow_controllers():
            if not controller.refreshes_on_dashboard_sync:
                controller.refresh_view()

    def handle_dashboard_action(self, kind: str, job_ids: list[UUID]) -> None:
        """Carry out an action the Job Dashboard confirmed (all but ``open``)."""

        action = _DASHBOARD_ACTION_LABELS.get(kind, "running the dashboard action")
        run_guarded_action(
            action,
            lambda: self._dashboard_action_handler(kind)(list(job_ids)),
            parent=self._parent,
        )

    def close_progress_dialogs(self) -> None:
        """Close every geometry progress dialog, as when the project closes."""

        for dialog in list(self._geometry_progress_dialogs.values()):
            dialog.close()

    def _is_cluster_connected_for_job(self, job: Job) -> bool:
        """Return True when the cluster runner is connected to this job's cluster.

        Mirrors the casefold comparison used by cluster resubmission
        (``submit_jobs_on_cluster``). Local jobs are never "cluster connected".
        """

        target = (job.execution_target or "").strip()
        if not target or target.casefold() == "local":
            return False
        if not self._cluster_runner.is_connected:
            return False
        connected = (self._cluster_runner.connected_cluster_name or "").strip()
        return bool(connected) and connected.casefold() == target.casefold()

    def _on_submit_local_from_dashboard(self, job_ids: list[UUID]) -> None:
        if self._document is None:
            return
        jobs = [self._document.jobs.get(job_id) for job_id in job_ids]
        self.submit_jobs_locally([job for job in jobs if job is not None])

    def _on_submit_from_dashboard(self, job_ids: list[UUID]) -> None:
        if self._document is None:
            return

        jobs = [self._document.jobs.get(job_id) for job_id in job_ids]
        selected = [job for job in jobs if job is not None]
        if not selected:
            return

        local_jobs = [job for job in selected if job.execution_target == "local"]
        cluster_jobs = [job for job in selected if job.execution_target != "local"]

        if local_jobs:
            self.submit_jobs_locally(local_jobs)

        if cluster_jobs:
            preferred = None
            targets = {job.execution_target for job in cluster_jobs}
            if len(targets) == 1:
                preferred = next(iter(targets))
            self.submit_jobs_on_cluster(cluster_jobs, default_cluster_name=preferred)

    def _on_resubmit_from_dashboard(self, job_ids: list[UUID]) -> None:
        """Run each ended job's workflow row again, as the row's Run does.

        Each job goes to its owning controller's
        :meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.run_rows`
        for its row, on its own target: locally, or on its own cluster, which the
        cluster submission dialog preselects. That stores the page's
        configuration first, as the row's Run does, so inputs are rebuilt from
        the row as shown, an edit not yet run included, and the row's
        continue-or-start-again question is asked there. A
        selection is submitted once per workflow and target, and no further
        workflow runs once the window begins closing. A job with no row
        (:meth:`can_resubmit`) is not offered Resubmit; one that lost its row
        since is reported and left as it is.
        """

        if self._document is None:
            return

        jobs = [self._document.jobs.get(job_id) for job_id in job_ids]
        selected = [
            job for job in jobs if job is not None and job.status in RESUBMITTABLE_JOB_STATES
        ]
        if not selected:
            QMessageBox.information(
                self._parent(),
                "No resubmittable jobs",
                "Only failed, stopped, or cancelled jobs can be resubmitted from the job dashboard.",
            )
            return

        groups: dict[
            tuple[int, str], tuple[WorkflowJobController, str, list[tuple[Job, object]]]
        ] = {}
        rowless: list[Job] = []
        with self.answering_rows_once():
            for job in dedupe_jobs(selected):
                located = None if job_is_imported(job) else self._row_for_job(job)
                if located is None:
                    rowless.append(job)
                    continue
                controller, key = located
                target = (job.execution_target or "").strip() or "local"
                if target.casefold() == "local":
                    target = "local"
                _controller, _target, entries = groups.setdefault(
                    (id(controller), target.casefold()), (controller, target, [])
                )
                if not any(existing_key == key for _existing_job, existing_key in entries):
                    entries.append((job, key))
        if rowless:
            charges = job_charge_states(self._document, rowless)
            QMessageBox.information(
                self._parent(),
                "Jobs not resubmitted",
                (
                    f"'{job_display_label(rowless[0], charges)}' has no row on its workflow page now, so it was "
                    "not resubmitted."
                    if len(rowless) == 1
                    else f"{plural(len(rowless), 'job has', 'jobs have')} no row on their "
                    "workflow pages now, so they were not resubmitted:\n\n"
                    + "\n".join(f"- {job_display_label(job, charges)}" for job in rowless)
                ),
            )

        # Check what the submission needs before the row asks how to run the
        # jobs again, so a missing executable or cluster is never reported after
        # the question.
        if any(target == "local" for _c, target, _e in groups.values()) and (
            not self._castep_executable_ready()
        ):
            groups = {key: group for key, group in groups.items() if group[1] != "local"}
        if any(target != "local" for _c, target, _e in groups.values()) and (
            not self._clusters_configured()
        ):
            groups = {key: group for key, group in groups.items() if group[1] == "local"}
        if not groups or not self._deps.keyword_catalog_guard().confirm_submission():
            return

        started_document = self._document
        for group_index, (controller, target, entries) in enumerate(groups.values()):
            if self._cluster_runner.closing or self._document is not started_document:
                return  # The window began closing or the project changed during an earlier group.
            if group_index > 0 or any(
                (current := self._document.jobs.get(job.id)) is None
                or current.status not in RESUBMITTABLE_JOB_STATES
                for job, _key in entries
            ):
                keys = self._remaining_resubmit_keys(
                    controller, entries, started_document=started_document
                )
                if keys is None:
                    return
                if not keys:
                    continue
            else:
                keys = [key for _job, key in entries]
            if target == "local":
                controller.run_rows(keys, target="local")
            else:
                controller.run_rows(keys, target="cluster", default_cluster_name=target)

    def _remaining_resubmit_keys(
        self,
        controller: WorkflowJobController,
        entries: Sequence[tuple[Job, object]],
        *,
        started_document: ProjectDocument | None,
    ) -> list[object] | None:
        """Re-check ``entries`` before a later ``Resubmit…`` group and report any that changed.

        Re-validates any surviving entries after showing a refusal notice,
        because the notice opens a nested Qt event loop during which another
        job can complete or the project can change. Returns ``None`` when the
        window is closing or the project changed.
        """

        pending = list(entries)
        while True:
            if (
                self._cluster_runner.closing
                or self._document is None
                or self._document is not started_document
            ):
                return None
            states: Mapping[object, object] | None = None

            def row_states() -> Mapping[object, object]:
                nonlocal states
                if states is None:
                    states = controller.build_states()
                return states

            kept_entries: list[tuple[Job, object]] = []
            skipped: list[tuple[Job, Job | None, bool, object | None, bool]] = []
            with controller.answering_rows_once():
                for job, key in pending:
                    current = self._document.jobs.get(job.id)
                    if current is None:
                        current_states = row_states()
                        skipped.append(
                            (job, None, key in current_states, current_states.get(key), False)
                        )
                        continue
                    if current.status in (JobStatus.ACTIVE, JobStatus.COMPLETED):
                        skipped.append((current, current, False, None, False))
                        continue
                    current_key = controller.key_for_job(current.id)
                    if current_key is None:
                        current_key = controller.earlier_row_for_job(current)
                    orphan_row = current_key is not None and controller.is_orphan_row_key(
                        current_key
                    )
                    if current_key is None or orphan_row:
                        current_states = row_states()
                        skipped.append(
                            (
                                current,
                                current,
                                key in current_states,
                                current_states.get(key),
                                orphan_row,
                            )
                        )
                        continue
                    kept_entries.append((current, current_key))
            if not skipped:
                remaining: list[object] = []
                for _job, kept_key in kept_entries:
                    if kept_key not in remaining:
                        remaining.append(kept_key)
                return remaining
            charges = job_charge_states(self._document, [item[0] for item in skipped])
            refusals = [
                changed_job_refusal(
                    job_display_label(item_job, charges),
                    job=current,
                    row_state=row_state,
                    row_present=row_present,
                    site_ineligible=orphan_row,
                )
                for item_job, current, row_present, row_state, orphan_row in skipped
            ]
            QMessageBox.information(
                self._parent(),
                "Jobs not resubmitted",
                changed_jobs_refusal_message(refusals, action_verb="resubmitted"),
            )
            if self._cluster_runner.closing or self._document is not started_document:
                return None
            if not kept_entries:
                return []
            pending = kept_entries

    def _row_for_job(self, job: Job) -> tuple[WorkflowJobController, object] | None:
        """Return ``job``'s owning controller and its row key, or ``None`` without a row.

        The row bound to ``job``, or else the row an earlier configuration
        bound it to while that row has not run since
        (:meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.earlier_row_for_job`):
        an edited row whose ``Run`` or ``Resubmit…`` was cancelled has stored
        its edit and not yet run it.
        """

        controller = owning_controller(self._deps.workflow_controllers(), job)
        if controller is None:
            return None
        key = controller.key_for_job(job.id)
        if key is None:
            key = controller.earlier_row_for_job(job)
        return None if key is None else (controller, key)

    def can_resubmit(self, job: Job) -> bool:
        """Return whether the Job Dashboard offers ``Resubmit…`` for ``job``.

        An ended job MuFinder ran, whose workflow row still holds it: Resubmit
        runs that row. An imported job, or one with no row, is not offered it.
        """

        return (
            job.status in RESUBMITTABLE_JOB_STATES
            and not job_is_imported(job)
            and self._row_for_job(job) is not None
        )

    @contextlib.contextmanager
    def answering_rows_once(self) -> Iterator[None]:
        """Find the rows of every job asked about in the block from one read of each page.

        Each controller's
        :meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.answering_rows_once`
        is open for the block, so a Job Dashboard redraw, its context menu or a
        row button's multi-row prompt asking :meth:`can_resubmit` about every
        job, or ``Resubmit…`` finding every selected job's row, reads each page's
        rows once rather than once per job.
        """

        with contextlib.ExitStack() as stack:
            for controller in self._deps.workflow_controllers():
                stack.enter_context(controller.answering_rows_once())
            yield

    def _fresh_start_refusals(self, jobs: Sequence[Job]) -> dict[UUID, str]:
        """Return, per job id, why starting that job again would be unsafe.

        Start again deletes a job's local output directory and its remote
        directory, so both must belong to that job alone (see
        :meth:`JobFileCleanup.directory_ownership_refusals`). The jobs of
        earlier configurations of the job's own row do not count: a
        reconfigured row runs in the same folder, and starting it again there
        is what discards the earlier run's checkpoint; unless the earlier job
        is running (it is no sharer), or, not dismissed, awaits its cluster's
        answer or may still have output there to retrieve into the folder. Nor do a job's directory
        companions (the singlepoint an older project ran in a Quantum
        Corrections phonon job's folder): they are not run, and the clean-up
        may clear the folder they share.
        """

        controllers = self._deps.workflow_controllers()
        recorded = self._document.jobs if self._document is not None else {}
        companions = {
            sharer
            for job in jobs
            if (controller := owning_controller(controllers, job)) is not None
            for sharer in controller.folder_sharers(job)
            if sharer == job.id
            or (other := recorded.get(sharer)) is None
            or not _may_still_write(other)
        }
        moved = [job for job in jobs if self._job_has_planned_move(job.id)]
        unmoved = [job for job in jobs if not self._job_has_planned_move(job.id)]
        refusals: dict[UUID, str] = {}
        if unmoved:
            refusals.update(
                self._job_file_cleanup.directory_ownership_refusals(unmoved, shared_with=companions)
            )
        if moved:
            # A moved job submits into a fresh remote folder and never deletes its old one.
            refusals.update(
                self._job_file_cleanup.directory_ownership_refusals(
                    moved, shared_with=companions, check_remote=False
                )
            )
        return refusals

    def _clear_outputs_for_fresh_start(self, jobs: Sequence[Job]) -> tuple[list[Job], list[str]]:
        """Empty each job's local output directory, keeping its ``.cell``/``.param``.

        A job refused by :meth:`_fresh_start_refusals`, or whose directory
        cannot be fully cleaned, is left out of the returned list: submitting it would either
        delete another job's files (its remote directory is deleted next) or
        resume from a checkpoint the user asked to discard.
        """

        refusals = self._fresh_start_refusals(jobs)
        cleaned: list[Job] = []
        errors: list[str] = list(refusals.values())
        for job in jobs:
            if job.id in refusals:
                continue
            if job_is_imported(job):
                # Defensive: the folder holds the only copy of the imported run.
                errors.append(f"- {job.label}: it records a run imported into MuFinder")
                continue
            output_dir = self._deps.job_output_directory(job)
            if output_dir is not None and output_dir.is_dir():
                try:
                    self._job_file_cleanup.clear_directory_contents(output_dir)
                except OSError as exc:
                    errors.append(f"- {job.label}: could not clear its previous output ({exc})")
                    continue
            cleaned.append(job)
        return cleaned, errors

    def _on_check_now_from_dashboard(self, job_ids: list[UUID]) -> None:
        """Check the jobs now, connecting first to each of their clusters that is not connected.

        A cluster is connected to as ``Refresh Queue`` connects (see
        :meth:`_reconnect_to_cluster`), so the button never does nothing because
        the connection is closed. The jobs on connected clusters are checked
        first, since connecting to another cluster closes the connection they use.
        """

        if self._document is None:
            return

        waiting = self._job_execution.check_now_waits_for_connection(job_ids)
        waiting_ids = {job_id for ids in waiting.values() for job_id in ids}
        updates, requested = self._job_execution.check_now(
            [job_id for job_id in job_ids if job_id not in waiting_ids]
        )
        failures: list[tuple[str, WarningText]] = []
        for target, ids in waiting.items():
            name, failure = self._reconnect_to_cluster(target)
            if failure is not None:
                failures.append((name, failure))
                continue
            more_updates, more_requested = self._job_execution.check_now(ids)
            updates += more_updates
            requested += more_requested
        if failures:
            self._deps.status_bar().showMessage(
                "Failed to connect to " + ", ".join(name for name, _failure in failures)
            )
            show_detailed_warning(
                self._parent(), "Check now failed", *connection_failures_warning(failures)
            )
        if not updates and not requested:
            if not failures:
                QMessageBox.information(
                    self._parent(),
                    "No jobs to check",
                    f"{quote_control('Check now')} is for cluster jobs whose status or output "
                    "may still be on the cluster.",
                )
            return
        completed = 0
        for update in updates:
            if update.job is not None and update.finished is not None:
                self._on_local_job_finished(
                    update.job.id, update.finished.parsed, update.finished.artifacts
                )
                completed += update.job.status == JobStatus.COMPLETED
        self._deps.request_dashboard_flush(
            failure_message="Jobs were checked, but autosave failed."
        )
        if requested:
            self._deps.status_bar().showMessage(f"Checking {plural(requested, 'cluster job')}")
        elif not completed:
            self._deps.status_bar().showMessage(
                f"Checked {plural(len(updates), 'local job')}: no complete output found"
            )

    def _on_dismiss_from_dashboard(self, job_ids: list[UUID]) -> None:
        if self._document is None:
            return

        jobs = [self._document.jobs.get(job_id) for job_id in job_ids]
        dismissable = [
            job
            for job in jobs
            if job is not None and job.status == JobStatus.ENDED and job.dismissed_at is None
        ]
        if not dismissable:
            QMessageBox.information(
                self._parent(),
                "No jobs to dismiss",
                "Only failed, stopped, or cancelled jobs can be dismissed from the dashboard.",
            )
            return

        dismissed = 0
        for job in dedupe_jobs(dismissable):
            try:
                self._project_service.dismiss_job(job)
            except ValueError:
                continue
            self._project_service.record_job_dismissed(self._document, job=job)
            dismissed += 1

        if dismissed:
            # Redraw the dashboard right away so a rapid second Dismiss click
            # cannot land on a row already dismissed before the coalesced flush.
            self._deps.job_dashboard().refresh()
            self._deps.refresh_journal_view()
            self._deps.request_dashboard_flush(
                failure_message="Jobs were dismissed, but autosave failed.",
            )
            self._deps.status_bar().showMessage(
                f"Dismissed {plural(dismissed, 'job')} from the dashboard"
            )

    def _dashboard_action_handler(self, kind: str) -> Callable[[list[UUID]], None]:
        # Looked up by name at call time so a replaced handler is honoured.
        names = {
            "resubmit": "_on_resubmit_from_dashboard",
            "check_now": "_on_check_now_from_dashboard",
            "cancel": "_on_cancel_from_dashboard",
            "inspect": "_on_inspect_from_dashboard",
            "dismiss": "_on_dismiss_from_dashboard",
        }
        return getattr(self, names[kind])

    def _on_cancel_from_dashboard(self, job_ids: list[UUID]) -> None:
        if self._document is None:
            return
        jobs = [self._document.jobs.get(job_id) for job_id in job_ids]
        self.cancel_jobs([job for job in jobs if job is not None])

    def _on_inspect_from_dashboard(self, job_ids: list[UUID]) -> None:
        """Open each running job's progress and the failure diagnostics of the rest."""

        if self._document is None:
            return
        jobs = [
            job
            for job in (self._document.jobs.get(job_id) for job_id in job_ids)
            if job is not None
        ]
        for job in jobs:
            if job.activity == JobActivity.RUNNING:
                self.show_geometry_progress(job)
        others = [job.id for job in jobs if job.activity != JobActivity.RUNNING]
        if others or not jobs:
            self._on_inspect_failed_from_dashboard(others)

    def _on_inspect_failed_from_dashboard(self, job_ids: list[UUID]) -> None:
        if self._document is None:
            return
        jobs = [self._document.jobs.get(job_id) for job_id in job_ids]
        self.inspect_failed_jobs([job for job in jobs if job is not None])

    def show_geometry_progress(self, job: Job) -> GeometryProgressDialog:
        """Open (or raise) the progress dialog of a running geometry optimisation."""

        dialog = self._geometry_progress_dialogs.get(job.id)
        if dialog is None:
            dialog = GeometryProgressDialog(
                job.label, self._job_progress.progress_for(job.id), self._parent()
            )
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
            dialog.refresh_requested.connect(lambda jid=job.id: self._job_progress.refresh([jid]))
            dialog.destroyed.connect(
                lambda _obj=None, jid=job.id: self._geometry_progress_dialogs.pop(jid, None)
            )
            self._geometry_progress_dialogs[job.id] = dialog
        self._job_progress.refresh([job.id])
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def _on_job_progress_changed(self, job_id: UUID, progress: GeometryProgress | None) -> None:
        dialog = self._geometry_progress_dialogs.get(job_id)
        if dialog is not None and progress is not None:
            dialog.set_progress(progress)

    def cancel_and_dismiss(self, cancel_ids: list[UUID], dismiss_ids: list[UUID]) -> None:
        """Cancel and dismiss the jobs Delete or Backspace chose, and report both."""

        run_guarded_action(
            "cancelling and dismissing jobs",
            self._cancel_and_dismiss,
            cancel_ids,
            dismiss_ids,
            parent=self._parent,
        )

    def _cancel_and_dismiss(self, cancel_ids: list[UUID], dismiss_ids: list[UUID]) -> None:
        if self._document is None:
            return
        active_jobs = [
            job for job_id in cancel_ids if (job := self._document.jobs.get(job_id)) is not None
        ]
        # Each action reports in the status bar; together, report both.
        status_bar = self._deps.status_bar()
        status_bar.clearMessage()
        reports: list[str] = []
        if active_jobs:
            self.cancel_jobs(active_jobs)
            reports.append(status_bar.currentMessage())
            status_bar.clearMessage()
        if dismiss_ids:
            self._on_dismiss_from_dashboard(list(dismiss_ids))
            reports.append(status_bar.currentMessage())
        reports = [report for report in reports if report]
        if len(reports) == 2:
            status_bar.showMessage(f"{reports[0]}; {reports[1][0].lower()}{reports[1][1:]}")
        elif reports:
            status_bar.showMessage(reports[0])

    def prompt_job_file_disposition(
        self,
        *,
        title: str,
        text: str,
        keep_text: str,
        include_apply_all: bool = False,
    ) -> str | None:
        """Ask what to do with a removed row's job files; ``None`` keeps the row.

        Every row removal that finds files in a job's folder asks this, with
        ``Delete files``, ``Move files`` and, with ``include_apply_all``,
        ``Delete all`` and ``Move all``; the detail says what each of them
        does, then ``keep_text`` what ``Cancel`` keeps. Cancel is the default
        button and the Escape choice, so Enter and Escape keep the row, its job
        and its files.
        """

        choices = [("delete", "Delete files"), ("archive", "Move files")]
        explained = [
            f"{quote_control('Delete files')} to delete those files",
            f"{quote_control('Move files')} to move them into a separate 'removed_from_workflow' subfolder",
        ]
        if include_apply_all:
            choices += [("delete_all", "Delete all"), ("archive_all", "Move all")]
            explained.append(
                f"{quote_control('Delete all')} or {quote_control('Move all')} to do the same "
                "with these files and with all the files still to be asked about"
            )
        choices.append(("cancel", "Cancel"))
        answer = workflow_table_utils.confirm_choice(
            self._parent(),
            title,
            text,
            choices,
            default="cancel",
            escape="cancel",
            detail=f"Choose {', '.join(explained)}, {keep_text}",
            destructive=("delete", "delete_all"),
            icon=QMessageBox.Icon.Warning,
        )
        return None if answer == "cancel" else answer

    def _resubmission_summary(self, jobs: Sequence[Job]) -> str:
        """Keep the charge visible even when no checkpoint question is needed."""

        if not any(job.status == JobStatus.ENDED for job in jobs):
            return ""
        charges = job_charge_states(self._document, jobs)
        if len(jobs) == 1 and jobs[0].id in charges:
            return job_confirmation_label(jobs[0], charges)
        return job_charge_summary(jobs, charges)

    def _farm_counts_for_jobs(self, jobs: Sequence[Job]) -> dict[str, int]:
        """Map job label to configured farm count, for submission-time validation.

        Only farmed jobs are included: an empty mapping means nothing to check.
        Labels (not ids) are the key because the submission dialogs name the
        offending job back to the user.
        """

        counts: dict[str, int] = {}
        for job in jobs:
            enabled, num_farms = self._task_farming_for_job(job)
            if enabled and num_farms:
                counts[job.label] = int(num_farms)
        return counts

    def _initial_kpoints_for_jobs(
        self, jobs: Sequence[Job], *, run_again: RunAgainPlan | None = None
    ) -> list[tuple[str, InitialKpoints]]:
        """Return each job's label and initial-SCF k-points, for the cluster submission dialog.

        Each count comes from the inputs the submission sends: the inputs a
        continued relaxation keeps from its run (``run_again``), those a planned
        or rewritten row job will be written with once the dialog is accepted,
        so a job run again from an edited row is described by its new inputs,
        and otherwise the inputs already in the job's folder. Where each job's
        inputs come from is decided here; reading, rendering and counting run
        off the GUI thread. One entry per job, so two jobs sharing a label keep
        a count each.
        """

        controllers = self._deps.workflow_controllers()
        kept = run_again.continued_inputs if run_again is not None else {}
        sources = [(job.label, self._submitted_inputs(controllers, job, kept)) for job in jobs]

        def count() -> list[tuple[str, InitialKpoints]]:
            counts: list[tuple[str, InitialKpoints]] = []
            for label, source in sources:
                try:
                    texts = source()
                except Exception:  # noqa: BLE001 - a preview never blocks the submission
                    texts = None
                counts.append(
                    (
                        label,
                        initial_scf_kpoints(texts.cell, texts.param)
                        if texts is not None
                        else InitialKpoints(count=None, reason="the inputs could not be read"),
                    )
                )
            return counts

        return run_blocking_call(
            self._parent(),
            count,
            title="Counting k-points",
            description="Counting the k-points of the jobs' initial SCF…",
        )

    def _submitted_inputs(
        self,
        controllers: Sequence[WorkflowJobController],
        job: Job,
        kept: Mapping[UUID, JobInputTexts],
    ) -> Callable[[], JobInputTexts | None]:
        """Return how to get the ``.cell`` and ``.param`` text a submission sends for ``job``.

        The call it returns reads or renders, so it can run off the GUI thread;
        it gives ``None`` when the inputs cannot be had.
        """

        if job.id in kept:
            texts = kept[job.id]
            return lambda: texts
        spec = planned_job_spec(controllers, job)
        if spec is not None:

            def rendered() -> JobInputTexts:
                cell, param = render_job(spec)
                return JobInputTexts(cell=cell, param=param)

            return rendered
        directory = self._deps.job_output_directory(job)
        if directory is None:
            return lambda: None
        seed = self._deps.job_seed_name(job)
        return lambda: read_job_inputs(directory, seed)

    def without_jobs_in_another_jobs_folder(self, jobs: list[Job]) -> list[Job]:
        """Return ``jobs`` less those that would write into a folder another job uses.

        Only a project that already holds two jobs in one folder has any: a new job gets a
        folder of its own when its inputs are written. Nothing saved changes, so the user
        decides what happens to the job.
        """

        sharer_cache: dict[UUID, set[UUID]] = {}

        def sharers(job: Job) -> set[UUID]:
            cached = sharer_cache.get(job.id)
            if cached is None:
                controller = owning_controller(self._deps.workflow_controllers(), job)
                cached = controller.folder_sharers(job) if controller is not None else set()
                sharer_cache[job.id] = cached
            return cached

        refused = self._job_file_cleanup.jobs_in_another_jobs_folder(jobs, together=sharers)
        jobs = self._without_jobs_an_earlier_job_may_write(
            [job for job in jobs if job not in refused], sharers
        )
        if not refused:
            return jobs
        project_root = self._document.project_root
        text = (
            f"'{refused[0].label}' was not started because another job uses its folder."
            if len(refused) == 1
            else f"{plural(len(refused), 'job')} were not started because other jobs "
            "use their folders."
        )
        show_detailed_warning(
            self._parent(),
            "Jobs not started",
            f"{text} No files were changed.",
            ("Remove the row and add it again to give the job a folder of its own.",),
            details="\n".join(
                f"{job.label}: {job_directory_label(project_root, directory)}"
                for job in refused
                if (directory := self._deps.job_output_directory(job)) is not None
            ),
        )
        refused_ids = {job.id for job in refused}
        return [job for job in jobs if job.id not in refused_ids]

    def _without_jobs_an_earlier_job_may_write(
        self, jobs: list[Job], sharers: Callable[[Job], set[UUID]]
    ) -> list[Job]:
        """Return ``jobs`` less those whose row's earlier job may still write into their folder.

        Such a job, not dismissed, awaits its cluster's answer or has output
        there not yet retrieved; the folder must wait for it. One message names the jobs left out.
        """

        recorded = self._document.jobs if self._document is not None else {}
        may_write_ids = {job_id for job_id, other in recorded.items() if _may_still_write(other)}
        if not may_write_ids:
            return jobs
        waiting: dict[UUID, Job] = {}
        for job in jobs:
            folder = self._deps.job_output_directory(job)
            matches = [
                recorded[other_id]
                for other_id in (sharers(job) - {job.id}) & may_write_ids
                if self._deps.job_output_directory(recorded[other_id]) == folder
            ]
            if matches:
                # Prefer the newest earlier job deterministically when several share a folder.
                matches.sort(
                    key=lambda other: (
                        other.submitted_at or other.created_at,
                        str(other.id),
                    )
                )
                waiting[job.id] = matches[-1]
        if not waiting:
            return jobs
        left = [job for job in jobs if job.id in waiting]
        charges = job_charge_states(self._document, left)
        clusters = listed(
            list(dict.fromkeys(waiting[job.id].execution_target.strip() for job in left))
        )
        unrecorded_flags = [result_not_recorded(waiting[job.id]) for job in left]
        all_unrecorded = all(unrecorded_flags)
        any_unrecorded = any(unrecorded_flags)
        check_now = quote_control("Check now")
        dismiss = quote_control("Dismiss")
        if all_unrecorded:
            text = (
                f"'{job_display_label(left[0], charges)}' was not started: an earlier job of its "
                f"row finished on {clusters}, and its result has not been recorded yet."
                if len(left) == 1
                else f"{plural(len(left), 'job')} were not started: earlier jobs of their rows "
                f"finished on {clusters}, and their results have not been recorded yet."
            )
            checks = (
                f"On the Job Dashboard, select the earlier job and choose {check_now} to record "
                "its result, then run the row again.",
                f"If you do not want to keep that result, or its cluster can no longer be "
                f"checked, select the earlier job and choose {dismiss}, then run the row again.",
            )
        elif any_unrecorded:
            text = (
                f"{plural(len(left), 'job')} were not started: earlier jobs of their rows on "
                f"{clusters} still have unretrieved output or unrecorded results."
            )
            checks = (
                f"On the Job Dashboard, select each earlier job and choose {check_now}, then run "
                "the rows again.",
                f"If a cluster can no longer be checked, or you do not want to keep an earlier "
                f"result, select the earlier job and choose {dismiss}, then run the rows again.",
            )
        else:
            text = (
                f"'{job_display_label(left[0], charges)}' was not started: an earlier job of its "
                f"row may still have output on {clusters} that has not been retrieved into its "
                "folder."
                if len(left) == 1
                else f"{plural(len(left), 'job')} were not started: earlier jobs of their rows may "
                f"still have output on {clusters} that has not been retrieved into their folders."
            )
            checks = (
                f"On the Job Dashboard, select the earlier job and choose {check_now}, then run "
                "the row again.",
                f"If its cluster can no longer be checked, select the earlier job and choose "
                f"{dismiss}, then run the row again.",
            )
        detail_lines: list[str] = []
        for job in left:
            earlier = waiting[job.id]
            cluster = earlier.execution_target.strip()
            suffix = " (result not recorded)" if result_not_recorded(earlier) else ""
            detail_lines.append(
                f"{job_display_label(job, charges)}: earlier job on {cluster}{suffix}"
            )
        show_detailed_warning(
            self._parent(),
            "Jobs not started",
            f"{text} No files were changed.",
            checks,
            details="\n".join(detail_lines),
        )
        return [job for job in jobs if job.id not in waiting]

    def submit_jobs_locally(
        self,
        jobs: list[Job],
        *,
        eligible_statuses: Collection[JobStatus] | None = None,
        no_eligible_message: str = "Selected jobs must be ready for local submission.",
        success_message: Callable[[int], str] | None = None,
        fresh_start_job_ids: Collection[UUID] = (),
        run_again: RunAgainPlan | None = None,
        on_accepted: OnAccepted | None = None,
    ) -> int:
        """Submit ``jobs`` to the local runner after the local submission dialog.

        Returns the number of jobs actually submitted (``0`` when the dialog is
        cancelled, setup checks fail, or no job starts).

        A workflow row's submission passes ``on_accepted`` (and ``run_again``
        when it runs ended jobs again). Once the dialog is accepted that call
        creates the planned jobs and writes the inputs, then clears the
        start-again jobs' previous output, so a failed write loses none, and
        applies the run-again plan; ``None`` from it starts nothing. The number
        of cores is remembered only then. Without ``on_accepted`` (the Job
        Dashboard's Submit, continuing a relaxation) the jobs exist already;
        those in ``fresh_start_job_ids`` have their previous output cleared
        once the dialog is accepted, so cancelling never deletes anything.
        """

        if run_again is not None and on_accepted is None:
            raise ValueError("a run-again plan is applied by the submission's on_accepted step")
        if self._document is None or not jobs:
            return 0

        allowed_statuses = set(eligible_statuses or {JobStatus.DEFINED})
        running_again = run_again.job_ids if run_again is not None else frozenset()
        eligible_jobs = [
            job
            for job in dedupe_jobs(jobs)
            if job.status in allowed_statuses
            or (job.status in RUN_AGAIN_STATES and job.id in running_again)
        ]
        if not eligible_jobs:
            QMessageBox.information(
                self._parent(),
                "No eligible jobs",
                no_eligible_message,
            )
            return 0
        eligible_jobs = self.without_jobs_in_another_jobs_folder(eligible_jobs)
        if not eligible_jobs:
            return 0

        if not self._castep_executable_ready():
            return 0
        if not self._deps.keyword_catalog_guard().confirm_submission():
            return 0

        setup = load_castep_setup(self._settings)
        dialog = LocalSubmissionDialog(
            charge_summary=self._resubmission_summary(eligible_jobs),
            job_labels=[job.label for job in eligible_jobs],
            mpirun_configured=bool(setup.mpirun_path),
            farm_counts=self._farm_counts_for_jobs(eligible_jobs),
            stage_title=job_stage_title(job.workflow_stage for job in eligible_jobs),
            initial_cores=remembered_local_cores(self._document.ui_state),
            parent=self._parent(),
        )
        if dialog.exec() != dialog.DialogCode.Accepted:
            return 0

        config = dialog.config()
        if setup.mpirun_path and on_accepted is None:
            # Without mpirun the dialog pins one core, which is not a choice to keep.
            remember_local_cores(self._document.ui_state, config.num_cores)

        start_again = set(fresh_start_job_ids)
        if run_again is not None:
            start_again |= run_again.start_again_job_ids
        fresh_jobs = [job for job in eligible_jobs if job.id in start_again and on_accepted is None]
        cleaned: list[Job] = []
        if fresh_jobs:
            cleaned, cleanup_errors = self._clear_outputs_for_fresh_start(fresh_jobs)
            if cleanup_errors:
                not_cleaned = {job.id for job in fresh_jobs} - {job.id for job in cleaned}
                eligible_jobs = [job for job in eligible_jobs if job.id not in not_cleaned]
                self._warn_previous_output_not_cleared(cleanup_errors)
                if not eligible_jobs:
                    return 0
        if on_accepted is not None:
            accepted = on_accepted(
                eligible_jobs,
                {job.id for job in eligible_jobs if job.id in start_again},
                self._clear_outputs_for_fresh_start,
            )
            if accepted is None:
                return 0
            if accepted.errors:
                self._warn_previous_output_not_cleared(accepted.errors)
            eligible_jobs = accepted.jobs
            if not eligible_jobs:
                return 0
            if setup.mpirun_path:
                remember_local_cores(self._document.ui_state, config.num_cores)
            self._refresh_all_workflow_views()
            allowed_statuses.add(JobStatus.DEFINED)

        outcome = self._job_execution.submit_local_jobs(
            eligible_jobs,
            num_cores=config.num_cores,
            max_concurrent=config.max_concurrent if config.parallel else 1,
            castep_executable=setup.executable_path,
            mpirun_path=setup.mpirun_path,
            eligible_statuses=allowed_statuses,
            retrieval_for_job=self.retrieval_flags_for_job,
        )

        self._refresh_all_workflow_views()
        if outcome.journal_changed:
            self._deps.refresh_journal_view()

        if outcome.missing_paths:
            QMessageBox.warning(
                self._parent(),
                "Missing job directories",
                "Could not locate generated input directories for:\n"
                + "\n".join(f"- {label}" for label in outcome.missing_paths),
            )

        if outcome.failed_messages:
            show_detailed_warning(
                self._parent(),
                "Local submission failed",
                submission_failures_summary(outcome.failed_messages, [job.label for job in jobs]),
                details="\n".join(outcome.failed_messages),
            )

        if outcome.submitted_count:
            self._deps.persist_document_ui_state(
                failure_message="Submitted local jobs, but autosave failed.",
            )
            message = (
                success_message(outcome.submitted_count)
                if success_message is not None
                else f"Submitted {plural(outcome.submitted_count, 'job')}"
            )
            self._deps.status_bar().showMessage(self._deps.with_kpoint_status_note(message))
        return outcome.submitted_count

    def _warn_previous_output_not_cleared(self, errors: Sequence[str]) -> None:
        show_detailed_warning(
            self._parent(),
            "Previous output not cleared",
            f"{plural(len(errors), 'job was', 'jobs were')} not resubmitted because the "
            "previous output, including any checkpoint, could not be cleared.",
            ("Close any program using these files, then resubmit.",),
            details="\n".join(errors),
        )

    def submit_jobs_on_cluster(
        self,
        jobs: list[Job],
        *,
        default_cluster_name: str | None = None,
        eligible_statuses: Collection[JobStatus] | None = None,
        no_eligible_message: str = "Selected jobs must be ready for cluster submission.",
        success_message: Callable[[int, str], str] | None = None,
        fresh_start_job_ids: Collection[UUID] = (),
        run_again: RunAgainPlan | None = None,
        on_accepted: OnAccepted | None = None,
    ) -> int:
        """Submit ``jobs`` to a cluster chosen in the cluster submission dialog.

        Returns the number of jobs actually submitted (``0`` when the dialog is
        cancelled, connection fails, or no job starts).

        The decisions live in ``services.cluster_submission_planner``; this
        method shows the dialog, connects, asks the overwrite prompts the plan
        lists and reports the outcome. Jobs in ``fresh_start_job_ids``, and the
        start-again jobs of ``run_again``, start again: on their own cluster,
        their remote directory is deleted (only once their previous scheduler
        job has finished) and their inputs uploaded afresh, without the
        overwrite prompt, and their local output is cleared (see
        :meth:`_clear_outputs_for_fresh_start`). The continuing jobs of
        ``run_again`` are submitted into their own remote directory.

        A workflow row's submission passes ``on_accepted`` (and ``run_again``
        when it runs ended jobs again). That call runs after the planner's last
        refusal and before the jobs are prepared, with the planned items' jobs
        only, so a job skipped at a prompt is never created. It writes the
        inputs first and then clears the start-again jobs' previous output (the
        planner leaves that to it), so a failed write loses none, then returns
        the run-again jobs to ``defined``; ``None`` from it starts nothing. A
        cancelled dialog, a failed connection or a declined prompt leaves every
        job as it was. The dialog's settings are remembered only then; without
        ``on_accepted`` (the Job Dashboard's Submit, continuing a relaxation)
        they are remembered once the dialog is accepted.
        """

        if run_again is not None and on_accepted is None:
            raise ValueError("a run-again plan is applied by the submission's on_accepted step")
        # Once the window is closing nothing more is submitted or asked: the next
        # group of a workflow's submission included.
        if self._document is None or not jobs or self._cluster_runner.closing:
            return 0

        allowed_statuses = set(eligible_statuses or {JobStatus.DEFINED})
        running_again = run_again.job_ids if run_again is not None else frozenset()
        eligible_jobs = [
            job
            for job in dedupe_jobs(jobs)
            if job.status in allowed_statuses
            or (job.status in RUN_AGAIN_STATES and job.id in running_again)
        ]
        if not eligible_jobs:
            QMessageBox.information(self._parent(), "No eligible jobs", no_eligible_message)
            return 0
        eligible_jobs = self.without_jobs_in_another_jobs_folder(eligible_jobs)
        if not eligible_jobs:
            return 0

        chosen = self._choose_cluster_submission(
            eligible_jobs, default_cluster_name, remember=on_accepted is None, run_again=run_again
        )
        if chosen is None:
            return 0
        submission, selected_cluster, dialog_credentials = chosen

        screened = self._screen_cluster_submission_jobs(eligible_jobs, selected_cluster)
        if screened is None:
            return 0
        eligible_jobs, seed_name_by_job = screened

        if not self._connect_for_cluster_submission(selected_cluster, dialog_credentials):
            return 0

        start_again = set(fresh_start_job_ids)
        if run_again is not None:
            start_again |= run_again.start_again_job_ids
        moved_job_ids = {job.id for job in eligible_jobs if self._job_has_planned_move(job.id)}
        eligible_jobs, refused_restarts = self._without_previous_runs_alive(
            eligible_jobs, start_again - moved_job_ids, selected_cluster.name
        )

        # The existence check runs on the worker thread; every prompt is answered
        # here, before the batch starts, so none interrupts it.
        plan = plan_cluster_submission(
            eligible_jobs,
            cluster=selected_cluster,
            submission=submission,
            seed_name_by_job=seed_name_by_job,
            remote_job_directory=self._cluster_runner.remote_job_directory,
            output_directory=self._deps.job_output_directory,
            retrieval_flags=self.retrieval_flags_for_job,
            check_remote_directories=self._await_remote_dir_check,
            ask_overwrite=self._prompt_remote_directory_overwrite,
            confirm_bulk_delete=self._confirm_bulk_remote_delete,
            # On the deferred path the accept step clears them, after the new inputs.
            clear_fresh_outputs=(
                self._clear_outputs_for_fresh_start
                if on_accepted is None
                else lambda fresh: (list(fresh), [])
            ),
            fresh_start_job_ids=start_again,
            continue_job_ids=run_again.continue_job_ids if run_again is not None else (),
            moved_job_ids=moved_job_ids,
        )
        if self._cluster_runner.closing:
            # The window closed during a check: nothing was written or sent.
            return 0
        failed_submit = refused_restarts + list(plan.failed)
        if on_accepted is not None:
            going = [item.submission.job for item in plan.items]
            if going:
                accepted = on_accepted(
                    going,
                    {job.id for job in going if job.id in start_again},
                    self._clear_outputs_for_fresh_start,
                )
                if accepted is None:
                    # Nothing is submitted, but what the plan refused is still reported.
                    self._report_cluster_submission(
                        replace(plan, items=[]),
                        submitted_jobs=[],
                        failed_submit=failed_submit,
                        labels=[job.label for job in jobs],
                        cluster_name=selected_cluster.name,
                        success_message=success_message,
                        jobs_changed=False,
                    )
                    return 0
                failed_submit.extend(accepted.errors)
                kept = {job.id for job in accepted.jobs}
                plan = replace(
                    plan, items=[item for item in plan.items if item.submission.job.id in kept]
                )
                if plan.items:
                    self._remember_cluster_submission(eligible_jobs, submission)
                self._refresh_all_workflow_views()
        submit_items, prepared_by_job = plan.prepare_batch(
            self._job_execution.prepare_cluster_submission
        )

        submitted_jobs: list[Job] = []
        cancels: list[tuple[UUID, str, str]] = []
        if submit_items:
            submitted_jobs, batch_failed, cancels = self._run_cluster_submit_batch(
                submit_items, prepared_by_job
            )
            failed_submit.extend(batch_failed)
        # The cancels asked for during the submission go at once, ahead of any
        # warning the report opens. Once the window is closing, shutdown has
        # already attempted them on the worker before disconnecting.
        if cancels and not self._cluster_runner.closing:
            self._cluster_runner.cancel(cancels)

        self._refresh_all_workflow_views()
        self._report_cluster_submission(
            plan,
            submitted_jobs=submitted_jobs,
            failed_submit=failed_submit,
            labels=[job.label for job in jobs],
            cluster_name=selected_cluster.name,
            success_message=success_message,
            cancelling=len(cancels),
            jobs_changed=bool(prepared_by_job),
        )
        return len(submitted_jobs)

    def _castep_executable_ready(self) -> bool:
        """Return whether a local CASTEP executable is configured, offering Setup > CASTEP."""

        return self._ready_or_offer_setup(
            lambda: bool(load_castep_setup(self._settings).executable_path),
            title="CASTEP executable missing",
            text="Configure a CASTEP executable in Setup > CASTEP before submitting jobs.",
            setup_label="Open Setup > CASTEP…",
            open_setup=self._deps.open_castep_setup_dialog,
        )

    def _clusters_configured(self) -> bool:
        """Return whether at least one cluster is configured, offering Setup > HPC Clusters."""

        return self._ready_or_offer_setup(
            lambda: bool(load_cluster_configs(self._settings)),
            title="No configured clusters",
            text="Configure at least one cluster in Setup > HPC clusters before submitting.",
            setup_label="Open Setup > HPC clusters…",
            open_setup=self._deps.open_cluster_setup_dialog,
        )

    def _ready_or_offer_setup(
        self,
        is_ready: Callable[[], bool],
        *,
        title: str,
        text: str,
        setup_label: str,
        open_setup: Callable[[], None],
    ) -> bool:
        """Return ``is_ready()``; when false, say why and offer the setup dialog.

        The answer is true when the user opens the setup dialog and fixes it
        there. Cancel is the default.
        """

        if is_ready():
            return True
        choice = workflow_table_utils.confirm_choice(
            self._parent(),
            title,
            text,
            [("setup", setup_label), ("cancel", "Cancel")],
            default="cancel",
            escape="cancel",
            icon=QMessageBox.Icon.Warning,
        )
        if choice != "setup":
            return False
        open_setup()
        return is_ready()

    def _remember_cluster_submission(
        self, jobs: list[Job], submission: ClusterSubmissionConfig
    ) -> None:
        """Remember ``submission`` as the last one of ``jobs``' workflow, for the next dialog."""

        if self._document is not None:
            remember_cluster_submission(
                self._document.ui_state,
                submission,
                workflow_type=cluster_workflow_directory_fragment(jobs),
            )

    def _choose_cluster_submission(
        self,
        eligible_jobs: list[Job],
        default_cluster_name: str | None,
        *,
        remember: bool = True,
        run_again: RunAgainPlan | None = None,
    ) -> tuple[ClusterSubmissionConfig, ClusterConfig, SSHCredentials | None] | None:
        """Show the cluster submission dialog and resolve the chosen cluster.

        Returns the accepted submission settings, the selected cluster (with the
        dialog's username applied) and the dialog's credentials, or ``None``
        after telling the user why when no cluster is configured, the keyword
        catalog guard declines, the dialog is cancelled or the chosen cluster
        has since been removed. With ``remember`` the accepted settings are
        kept for the next dialog of this workflow at once; otherwise the caller
        does that once the submission is accepted.
        """

        if not self._clusters_configured():
            return None
        if not self._deps.keyword_catalog_guard().confirm_submission():
            return None
        cluster_configs = load_cluster_configs(self._settings)

        workflow_type = cluster_workflow_directory_fragment(eligible_jobs)
        last_submission = (
            remembered_cluster_submission(self._document.ui_state, workflow_type=workflow_type)
            if self._document is not None
            else None
        )
        dialog = ClusterSubmissionDialog(
            charge_summary=self._resubmission_summary(eligible_jobs),
            job_labels=[job.label for job in eligible_jobs],
            cluster_configs=cluster_configs,
            default_cluster_name=default_cluster_name
            or (last_submission.cluster_name if last_submission is not None else None),
            initial_config=last_submission,
            project_name=self._document.project.name,
            workflow_type=workflow_type,
            connected_config=self._cluster_runner.connected_config,
            farm_counts=self._farm_counts_for_jobs(eligible_jobs),
            kpoint_counts=self._initial_kpoints_for_jobs(eligible_jobs, run_again=run_again),
            edit_cluster=self._deps.edit_cluster_during_submission,
            parent=self._parent(),
        )
        if dialog.exec() != dialog.DialogCode.Accepted:
            return None

        submission = dialog.config()
        if remember:
            self._remember_cluster_submission(eligible_jobs, submission)
        if hasattr(dialog, "credentials"):
            dialog_credentials = dialog.credentials()
        else:
            dialog_credentials = SSHCredentials(target_secret=dialog.password().strip() or None)
        selected_cluster = load_cluster_config(self._settings, submission.cluster_name)
        if selected_cluster is None:
            QMessageBox.warning(
                self._parent(), "Cluster not found", "Selected cluster is no longer configured."
            )
            return None
        runtime_username = submission.username.strip()
        if runtime_username and runtime_username != selected_cluster.username:
            selected_cluster = replace(selected_cluster, username=runtime_username)
        # The dialog may have reloaded profiles through Edit cluster. Never
        # forward its passwords to a different destination read from settings.
        shown = (
            dialog.selected_cluster_config()
            if hasattr(dialog, "selected_cluster_config")
            else next((cfg for cfg in cluster_configs if cfg.name == submission.cluster_name), None)
        )
        if shown is None or not same_credential_target(
            replace(shown, username=runtime_username or shown.username), selected_cluster
        ):
            QMessageBox.warning(
                self._parent(),
                "Cluster settings changed",
                "The sign-in details changed. Open the submission dialog again to review them.",
            )
            return None
        return submission, selected_cluster, dialog_credentials

    def _screen_cluster_submission_jobs(
        self, eligible_jobs: list[Job], cluster: ClusterConfig
    ) -> tuple[list[Job], dict[UUID, str]] | None:
        """Map the jobs going to ``cluster`` to their seed names.

        Returns the jobs with their seed names, or ``None`` when a seed name is
        unsafe for remote paths (which is reported and aborts the whole
        submission).
        """

        seed_name_by_job = {job.id: self._deps.job_seed_name(job) for job in eligible_jobs}
        invalid_labels = self._cluster_runner.invalid_remote_job_labels(
            list(seed_name_by_job.values())
        )
        if invalid_labels:
            show_detailed_warning(
                self._parent(),
                "Unsafe job labels",
                f"{plural(len(invalid_labels), 'job label')} cannot be used on a cluster, "
                "because remote paths and scheduler commands use the labels directly.",
                (
                    "Rename the jobs using only letters, numbers, dot, underscore and hyphen, "
                    "then submit again.",
                ),
                details=unsafe_job_labels_message(invalid_labels),
            )
            return None
        return eligible_jobs, seed_name_by_job

    def _report_cluster_submission(
        self,
        plan: ClusterSubmissionPlan,
        *,
        submitted_jobs: list[Job],
        failed_submit: list[str],
        labels: Sequence[str],
        cluster_name: str,
        success_message: Callable[[int, str], str] | None,
        jobs_changed: bool,
        cancelling: int = 0,
    ) -> None:
        """Report a dispatched cluster submission and record what was submitted.

        Records the submitted jobs in the journal, autosaves when
        ``jobs_changed`` (a job of the batch was submitted, failed, was
        cancelled or timed out) and shows the status-bar summary (``success_message`` when given), then warns about
        the plan's missing input directories and every failed submission
        (``labels`` are the submitted jobs' labels) and lists the jobs skipped
        because their remote directory already exists. ``cancelling`` counts
        the submitted jobs whose cancel was sent after they were submitted; the
        summary says it was requested. It is written before any warning runs an
        event loop, so a cancel the scheduler answers meanwhile (confirmed or
        failed) is recorded and shown after it.
        """

        if submitted_jobs:
            unrecorded = [
                job for job in submitted_jobs if job.id not in self._recorded_batch_submission_ids
            ]
            self._recorded_batch_submission_ids.difference_update(job.id for job in submitted_jobs)
            if unrecorded and self._job_execution.record_submission(unrecorded, cluster_name):
                self._deps.refresh_journal_view()
            if self._cluster_runner.closing and self._document is not None:
                # Kept even when the user closed with "Don't save", when the save below writes nothing.
                try:
                    sent = [job.id for job in submitted_jobs]
                    self._project_service.save_job_records(self._document, sent)
                except (OSError, ValueError):
                    _LOG.warning("Could not record the jobs sent to a cluster", exc_info=True)
        if jobs_changed:
            self._deps.persist_document_ui_state(
                failure_message="Cluster submission finished, but autosave failed."
            )
        if submitted_jobs:
            submitted = len(submitted_jobs)
            message = (
                success_message(submitted, cluster_name)
                if success_message is not None
                else f"Submitted {plural(submitted, 'job')}"
            )
            if cancelling:
                message += f"; cancelling {cancelling}"
            self._deps.status_bar().showMessage(self._deps.with_kpoint_status_note(message))
        if self._cluster_runner.closing:
            # The window has closed: a window shown now would keep the application
            # running. Each failure is on its job's record (ended, ``submission``).
            return
        if plan.missing:
            QMessageBox.warning(
                self._parent(),
                "Missing job directories",
                "Could not locate generated input directories for:\n"
                + "\n".join(f"- {label}" for label in plan.missing),
            )
        if failed_submit:
            show_detailed_warning(
                self._parent(),
                "Cluster submission failed",
                submission_failures_summary(failed_submit, labels),
                details="\n".join(failed_submit),
            )
        if plan.skipped:
            QMessageBox.information(
                self._parent(),
                "Cluster submission skipped",
                "Some jobs were not submitted because their remote directories already exist:\n"
                + "\n".join(plan.skipped),
            )

    def _connect_for_cluster_submission(
        self, cluster: ClusterConfig, dialog_credentials: SSHCredentials | None
    ) -> bool:
        """Connect to ``cluster`` for a submission, reusing a matching open connection.

        A new connection is reported in the status bar, and the submission
        carries on. Returns ``False`` after telling the user why when there are
        no credentials or the connection fails.
        """

        reusing_connection = can_reuse_cluster_connection(
            cluster,
            is_connected=self._cluster_runner.is_connected,
            connected_config=self._cluster_runner.connected_config,
        )
        credentials = SSHCredentials() if reusing_connection else dialog_credentials
        if credentials is None:
            QMessageBox.warning(
                self._parent(),
                "Missing credentials",
                "Credentials are required for cluster submission.",
            )
            return False
        try:
            self._connect_to_cluster_with_trust(cluster, credentials=credentials)
        except Exception as exc:  # noqa: BLE001
            if self._cluster_runner.closing:
                return False
            show_detailed_warning(
                self._parent(),
                "Cluster connection failed",
                *format_cluster_connection_error(cluster, exc),
            )
            return False
        if not reusing_connection:
            # The submission carries on, so success is reported without a box.
            self._deps.status_bar().showMessage(
                f"Connected to {cluster.name} as {cluster.username}"
            )
        return True

    def _await_cluster_signal(
        self,
        *,
        start: Callable[[], None],
        signal: Signal,
        title: str,
        label: str,
    ) -> object:
        """Run a worker-thread cluster op behind a modal busy dialog.

        Calls ``start()`` (which kicks off async work on the worker thread), then
        runs a nested event loop until ``signal`` fires, returning its payload. The
        window keeps repainting while the worker performs the blocking SSH work.

        A watchdog aborts the wait after three minutes and returns a
        ``TimeoutError``: the dialog has no cancel button, so without it a
        worker that never emits (or a request stuck behind a long queue-poll
        batch) would trap the user in the modal dialog forever. Once the window
        is closing the worker has stopped, so nothing is started and a
        ``ConnectionError`` is returned at once.
        """

        if self._cluster_runner.closing:
            # The worker has stopped and would never answer.
            return ConnectionError(f"{title} did not run: MuFinder was closing.")
        captured: dict[str, object] = {}
        loop = QEventLoop()

        def on_signal(payload: object = None) -> None:
            captured["payload"] = payload
            loop.quit()

        watchdog = QTimer(self)
        watchdog.setSingleShot(True)
        watchdog.setInterval(180_000)
        watchdog.timeout.connect(loop.quit)

        progress = QProgressDialog(label, None, 0, 0, self._parent())
        progress.setWindowTitle(title)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        held_open = _HeldOpen(progress)
        signal.connect(on_signal)
        progress.show()
        try:
            start()
            watchdog.start()
            loop.exec()
        finally:
            watchdog.stop()
            watchdog.deleteLater()
            signal.disconnect(on_signal)
            progress.removeEventFilter(held_open)
            progress.close()
        if "payload" not in captured:
            return TimeoutError(
                f"{title} did not complete within 3 minutes; the cluster worker may be busy or stuck."
            )
        return captured.get("payload")

    def _await_remote_dir_check(self, targets: list[tuple[UUID, str]]) -> dict[str, object]:
        payload = self._await_cluster_signal(
            start=lambda: self._cluster_runner.check_remote_dirs(targets),
            signal=self._cluster_runner.remote_dirs_checked,
            title="Checking remote directories",
            label="Checking existing remote job directories…",
        )
        if isinstance(payload, Exception):  # Timed out, or not run while closing.
            # Fail every checked job rather than silently submitting over
            # directories whose state is unknown.
            return {
                "existing": [],
                "errors": {job_id: str(payload) for job_id, _target in targets},
            }
        return payload if isinstance(payload, dict) else {"existing": [], "errors": {}}

    def _await_previous_runs_check(self, targets: list[tuple[UUID, str]]) -> dict[str, object]:
        """Ask the scheduler whether each ``(job_id, remote_job_id)`` previous run has finished.

        The nested-event-loop wait of :meth:`_await_remote_dir_check`, over
        :meth:`ClusterController.check_previous_runs`. A timeout makes every
        job an error, so nothing is deleted on an unknown answer.
        """

        payload = self._await_cluster_signal(
            start=lambda: self._cluster_runner.check_previous_runs(targets),
            signal=self._cluster_runner.previous_runs_checked,
            title="Checking previous runs",
            label="Checking the previous runs are no longer queued or running…",
        )
        if isinstance(payload, Exception):  # Timed out, or not run while closing.
            return {"active": [], "errors": {job_id: str(payload) for job_id, _id in targets}}
        return payload if isinstance(payload, dict) else {"active": [], "errors": {}}

    def _without_previous_runs_alive(
        self, jobs: list[Job], start_again: Collection[UUID], cluster_name: str
    ) -> tuple[list[Job], list[str]]:
        """Return ``jobs`` less the start-again jobs whose previous run may still be alive.

        Starting a job again on its own cluster deletes its remote folder, so
        before anything is cleared the scheduler is asked about its previous
        scheduler job. A job it still lists as queued or running, or that it
        cannot be asked about, is left out, with a line saying why: its folders
        and its record stay as they were. (An ended job can still run on the
        cluster: one cancelled in the project while disconnected, or one
        MuFinder lost track of.)
        """

        targets = [
            (job.id, (job.remote_job_id or "").strip())
            for job in jobs
            if job.id in start_again
            and (job.remote_directory or "").strip()
            and (job.remote_job_id or "").strip()
            and (job.execution_target or "").strip().casefold() == cluster_name.casefold()
        ]
        if not targets:
            return jobs, []
        result = self._await_previous_runs_check(targets)
        active = set(result.get("active", []))
        errors: Mapping[UUID, str] = result.get("errors", {})
        remote_ids = dict(targets)
        failed: list[str] = []
        kept: list[Job] = []
        for job in jobs:
            if job.id in active:
                failed.append(
                    f"- {job.label}: not started again, because its previous run (scheduler job "
                    f"{remote_ids[job.id]}) is still queued or running; its folders were kept"
                )
            elif job.id in errors:
                failed.append(
                    f"- {job.label}: not started again, because the scheduler could not say "
                    f"whether its previous run (scheduler job {remote_ids[job.id]}) has "
                    f"finished ({errors[job.id]}); its folders were kept"
                )
            else:
                kept.append(job)
        return kept, failed

    def _await_remote_file_check(self, targets: list[tuple[UUID, str]]) -> dict[str, object]:
        """Twin of :meth:`_await_remote_dir_check` for a single-file existence probe.

        Feeds the Continue-relaxation checkpoint probe
        (:meth:`_continue_relaxation_checkpoint_probe`): the same nested-event-
        loop wait ``submit_jobs_on_cluster`` already uses mid-flow before
        showing a dialog, so the probe can complete synchronously before the
        Continue dialog is constructed (WP5 requires the probe run before
        dialog construction, never inside the dialog's own ``__init__``).
        """

        payload = self._await_cluster_signal(
            start=lambda: self._cluster_runner.check_remote_files(targets),
            signal=self._cluster_runner.remote_files_checked,
            title="Checking remote checkpoint",
            label="Checking for an existing CASTEP checkpoint…",
        )
        if isinstance(payload, Exception):  # Timed out, or not run while closing.
            return {
                "existing": [],
                "errors": {job_id: str(payload) for job_id, _target in targets},
            }
        return payload if isinstance(payload, dict) else {"existing": [], "errors": {}}

    def await_cluster_connect(
        self, config: ClusterConfig, *, credentials: SSHCredentials
    ) -> BaseException | None:
        """Connect to a cluster off the GUI thread, returning the error (or None)."""

        payload = self._await_cluster_signal(
            start=lambda: self._cluster_runner.connect_async(config, credentials=credentials),
            signal=self._cluster_runner.connect_finished,
            title="Connecting to cluster",
            label=f"Connecting to {config.name}…",
        )
        return payload if isinstance(payload, BaseException) else None

    def _run_cluster_submit_batch(
        self,
        submit_items: list[dict[str, object]],
        prepared_by_job: dict[UUID, PreparedClusterSubmission],
    ) -> tuple[list[Job], list[str], list[tuple[UUID, str, str]]]:
        """Submit a batch on the worker thread with a cancellable progress dialog.

        Returns the successfully submitted jobs, per-job failure messages and
        the ``(job_id, scheduler job ID, cluster)`` cancel requests for the
        submitted jobs whose cancel was asked for while they were being
        submitted (the dialog's Cancel, or :meth:`cancel_jobs`): each is
        recorded as submitted when its scheduler job ID arrives, and the caller
        sends the requests through ``ClusterController.cancel``, as for any
        job. A job whose submission fails has nothing to cancel. The dialog's
        Cancel asks that for the job the worker has in hand and stops the
        jobs not started, which are cancelled in the project. The GUI stays
        responsive via a nested event loop; document bookkeeping for each
        result runs here on the GUI thread.
        """

        submitted_jobs: list[Job] = []
        failed: list[str] = []
        cancels: list[tuple[UUID, str, str]] = []
        batch_job_ids = [item["job_id"] for item in submit_items]
        self._recorded_batch_submission_ids.difference_update(
            job_id for job_id in batch_job_ids if isinstance(job_id, UUID)
        )
        results_seen: set[UUID] = set()
        total = len(submit_items)
        loop = QEventLoop()
        timed_out = False
        # Set once the batch is handed to the worker; signals of any other batch
        # (one given up on earlier, still draining on the worker) are ignored.
        batch_id: int | None = None
        cancelling = False

        progress = QProgressDialog("Submitting cluster jobs…", "Cancel", 0, total, self._parent())
        progress.setWindowTitle("Submitting to cluster")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        # The dialog stays until the batch ends, Cancel included.
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setValue(0)
        cancel_button = progress.findChild(QPushButton)

        # Inactivity watchdog: any per-job progress restarts it, so long
        # batches are fine, but a worker that stops responding entirely cannot
        # trap the user in the nested event loop forever.
        watchdog = QTimer(self)
        watchdog.setSingleShot(True)
        watchdog.setInterval(180_000)

        def on_watchdog_timeout() -> None:
            nonlocal timed_out
            timed_out = True
            # The unseen jobs are cancelled below, so the worker must not go on
            # submitting them, and one it submits after all is cancelled on
            # the scheduler.
            if batch_id is not None:
                self._cluster_runner.abandon_batch(batch_id)
            loop.quit()

        watchdog.timeout.connect(on_watchdog_timeout)

        def on_progress(batch: int, index: int, count: int, label: str) -> None:
            if batch != batch_id:
                return
            if not cancelling:
                progress.setLabelText(f"Submitting {label} ({index}/{count})")
            progress.setValue(index - 1)
            watchdog.start()

        def on_one(batch: int, job_id: object, remote_job_id: object, error: str) -> None:
            if batch != batch_id or not isinstance(job_id, UUID):
                return
            results_seen.add(job_id)
            watchdog.start()
            prepared = prepared_by_job.get(job_id)
            if prepared is None:
                return
            if remote_job_id:
                outcome = self._job_execution.finalize_cluster_submission(
                    prepared, str(remote_job_id)
                )
            elif error == CLOSED_BEFORE_SUBMITTING and job_id in self._cancel_when_submitted:
                # The user cancelled before closing stopped the batch ahead of this job.
                self._cancel_when_submitted.discard(job_id)
                update = self._job_execution.cancel_job(prepared.job.id)
                if self._settle_removal(job_id):
                    self._persist_settled_removal_on_close(job_id)
                    self._deps.request_dashboard_flush(
                        failure_message="Removed job record was deleted, but autosave failed."
                    )
                if update.journal_changed:
                    self._deps.refresh_journal_view()
                progress.setValue(progress.value() + 1)
                return
            else:
                outcome = self._job_execution.fail_cluster_submission(prepared, error)
            if outcome.submitted_job is not None:
                submitted_jobs.append(outcome.submitted_job)
            if outcome.failed_message is not None:
                failed.append(outcome.failed_message)
            if job_id in self._cancel_when_submitted:
                self._cancel_when_submitted.discard(job_id)
                job = prepared.job
                if outcome.submitted_job is not None:
                    # Sent once the batch ends, unless the window is closing.
                    cancels.append((job.id, str(remote_job_id), job.execution_target))
                elif self._settle_removal(job_id):
                    # Nothing to cancel: a removed row's job goes now.
                    self._persist_settled_removal_on_close(job_id)
                    self._deps.request_dashboard_flush(
                        failure_message="Removed job record was deleted, but autosave failed."
                    )
            if outcome.journal_changed:
                self._deps.refresh_journal_view()
            progress.setValue(progress.value() + 1)
            # The jobs table is refreshed once by the caller after the batch;
            # refreshing per job here made an N-job batch do N full rebuilds.

        def on_finished(batch: int) -> None:
            if batch == batch_id:
                loop.quit()

        def on_cancel() -> None:
            nonlocal cancelling
            if batch_id is not None and not cancelling:
                cancelling = True
                progress.setLabelText("Cancelling…")
                cancel_button.setEnabled(False)
                # The job in hand is cancelled once submitted; those not started never are.
                pending = [job_id for job_id in batch_job_ids if job_id not in results_seen]
                self._cancel_when_submitted.update(pending)
                self._cluster_runner.cancel_when_submitted(
                    (job_id, prepared_by_job[job_id].job.execution_target)
                    for job_id in pending
                    if job_id in prepared_by_job
                )
                self._cluster_runner.cancel_batch(batch_id)

        self._cluster_runner.submit_batch_progress.connect(on_progress)
        self._cluster_runner.job_submit_finished.connect(on_one)
        self._cluster_runner.submit_batch_finished.connect(on_finished)
        # Cancel and Escape emit ``canceled``, which would also hide the dialog.
        progress.canceled.disconnect(progress.cancel)
        progress.canceled.connect(on_cancel)
        held_open = _HeldOpen(progress, on_cancel)
        self._active_batch_submissions.append(submitted_jobs)
        progress.show()
        try:
            batch_id = self._cluster_runner.submit_batch(submit_items)
            watchdog.start()
            loop.exec()
        finally:
            self._active_batch_submissions.remove(submitted_jobs)
            watchdog.stop()
            watchdog.deleteLater()
            self._cluster_runner.submit_batch_progress.disconnect(on_progress)
            self._cluster_runner.job_submit_finished.disconnect(on_one)
            self._cluster_runner.submit_batch_finished.disconnect(on_finished)
            progress.canceled.disconnect(on_cancel)
            progress.removeEventFilter(held_open)
            progress.close()
            # A job with no result now has none to wait for: it is cancelled below,
            # or the batch was given up on, which cancels it on the scheduler.
            self._cancel_when_submitted.difference_update(batch_job_ids)
            self._cluster_runner.clear_cancel_when_submitted(batch_job_ids)

        if timed_out:
            pending = total - len(results_seen)
            failed.append(
                f"- Cluster submission stopped responding after 3 minutes; "
                f"{plural(pending, 'pending job was', 'pending jobs were')} cancelled."
            )

        # Jobs prepared but never submitted (cancelled mid-batch or timed out)
        # are cancelled so they do not linger in the ``submitting`` state. A job
        # whose submit the close cut off keeps that state and its note, since the
        # scheduler may have it.
        cut_off = set(self._cluster_runner.jobs_sent_when_closing)
        for job_id, prepared in prepared_by_job.items():
            if job_id not in results_seen and job_id not in cut_off:
                self._job_execution.cancel_job(prepared.job.id)
        return submitted_jobs, failed, cancels

    def _prompt_remote_directory_overwrite(self, job_label: str, remote_dir: str) -> str:
        if self._cluster_runner.closing:
            return "no_to_all"
        return workflow_table_utils.confirm_choice(
            self._parent(),
            "Remote directory exists",
            f"Remote directory already exists for {job_label}.",
            [
                ("yes", "Delete directory"),
                ("yes_to_all", "Delete all"),
                ("no", "Keep directory"),
                ("no_to_all", "Keep all"),
            ],
            default="no",
            escape="no",
            detail=f"Directory: {remote_dir}\n\nDelete it before submission?",
            destructive=("yes", "yes_to_all"),
            icon=QMessageBox.Icon.Warning,
        )

    def _confirm_bulk_remote_delete(self, remote_dirs: list[str]) -> bool:
        if not remote_dirs:
            return True
        if self._cluster_runner.closing:
            return False

        unique_dirs = sorted(set(remote_dirs))
        return workflow_table_utils.confirm_destructive(
            self._parent(),
            "Confirm remote deletion",
            "Delete all existing remote job directories?",
            "The following remote directories will be deleted before submission.",
            accept_label=f"Delete {plural(len(unique_dirs), 'directory', 'directories')}",
            detailed_text="\n".join(f"- {path}" for path in unique_dirs),
        )

    def _cluster_workflow_directory_fragment(self, jobs: list[Job]) -> str:
        return cluster_workflow_directory_fragment(jobs)

    def cancel_jobs(self, jobs: list[Job], *, removing_rows: int = 0) -> int:
        """Cancel the active ``jobs``, every route's one cancel; return how many were left active.

        Local jobs are cancelled first, then a cluster job the project can only
        cancel in the project (no scheduler job ID, or a cluster that is not
        set up), then one request to the connected cluster, all before
        anything runs an event loop: a killed local job's freed slot must not
        start a queued job still to be cancelled, and the connected cluster's
        cancels must reach it before a reconnect closes its connection. The
        jobs on clusters that are set up but not connected are then offered a
        reconnect (:meth:`_cancel_after_reconnecting`). The status bar says
        what each job came to. ``removing_rows`` counts the rows a confirmed
        removal is taking away with these jobs (none for a plain cancel): the
        question then says the rows go whatever the answer. The return value
        counts the jobs the user chose not to cancel, so a removal can say they
        stay active. When the window closes while a removal's question or
        reconnect is open, :class:`BlockingCallCancelled` is raised instead, so
        the removal stops before anything changes.
        """

        document = self._document
        if document is None:
            return 0
        plan = self._job_execution.plan_cancel(jobs, self._cluster_names_set_up())
        for job in plan.local:
            self._local_runner.cancel(job.id)
        # The scheduler can only be asked to cancel a job with a scheduler job ID
        # on a cluster it can connect to. Any other job is cancelled in the
        # project, or the row could never leave its active state. The job
        # records that its scheduler was not told, so a check can find it if it
        # still runs there.
        for job in plan.project_only:
            self._record_cancel(job.id, scheduler_told=False)
        tally = _CancelTally(requested=len(plan.local) + self._cancel_on_cluster(plan))
        tally.add_project_only(plan.project_only)
        if plan.needs_connection:
            self._cancel_offers_open += 1
            try:
                self._cancel_after_reconnecting(
                    document, plan.needs_connection, tally, removing_rows=removing_rows
                )
            finally:
                self._cancel_offers_open -= 1
            if removing_rows and self._cluster_runner.closing:
                # The window closed meanwhile: the removal stops before it changes anything,
                # so it neither saves the project nor touches files after the window went.
                raise BlockingCallCancelled("the window closed while Cancel was reconnecting")
        held: list[str] = []
        if not self._cancel_offers_open:
            held, self._held_cancel_reports = self._held_cancel_reports, []
        message = tally.message(held)
        if message:
            self._deps.status_bar().showMessage(message)
        return tally.kept

    def _cancel_on_cluster(self, plan: CancelPlan) -> int:
        """Send ``plan``'s cancels to the connected cluster; return how many were asked for.

        A job still being submitted has no scheduler job ID yet, so its cancel
        is sent once its submission brings one (:meth:`_run_cluster_submit_batch`).
        """

        if plan.on_cluster:
            self._cluster_runner.cancel(
                [(job.id, remote, job.execution_target) for job, remote in plan.on_cluster]
            )
        self._cancel_when_submitted.update(job.id for job in plan.when_submitted)
        if plan.when_submitted:
            self._cluster_runner.cancel_when_submitted(
                (job.id, job.execution_target) for job in plan.when_submitted
            )
        return len(plan.on_cluster) + len(plan.when_submitted)

    def _cluster_names_set_up(self) -> list[str]:
        return [config.name for config in load_cluster_configs(self._settings)]

    def _cancel_after_reconnecting(
        self,
        document: ProjectDocument,
        groups: Mapping[str, Sequence[Job]],
        tally: _CancelTally,
        *,
        removing_rows: int = 0,
    ) -> None:
        """Offer to reconnect to the clusters of ``groups`` and cancel their jobs there.

        One question covers every cluster. ``Reconnect and cancel`` connects
        to each in turn as ``Refresh queue`` does (:meth:`_reconnect_to_cluster`)
        and sends its jobs' cancels before connecting to the next, so each
        request reaches its cluster first on the worker. ``Cancel in project
        only`` cancels them as for a cluster that is not set up. ``Don't
        cancel``, also the default and Escape, leaves them active and
        unchanged: it is the one answer that neither opens a connection nor
        records a cancel the cluster never got. A cluster that cannot be
        connected to is asked about again, with why, so the user can try
        again or cancel in the project only without starting over. Each job is
        looked at again after every question and connection: one that ended or
        left the project is skipped, and after ``Reconnect and cancel`` one
        whose cluster is connected again is cancelled there. A project closed
        or replaced meanwhile ends it. Until it returns, no check of cluster
        jobs is queued, neither the one a new connection starts (also one that
        completes after its wait timed out) nor the minute's: on the worker
        it would run ahead of the cancels still to come, and could read into a
        removed row's folder before its removal ends. The next minute's check
        follows. With ``removing_rows``, each question ends by saying the
        rows go whatever the answer. Once the window is closing
        (``ClusterController.closing``) nothing more is asked, connected to or
        cancelled, and the jobs stay as they are.
        """

        set_up = self._cluster_names_set_up()
        failure: WarningText | None = None
        while groups:
            if self._cluster_runner.closing:
                return
            jobs_asked = sum(len(group) for group in groups.values())
            cancelling = [job for group in groups.values() for job in group]
            charges = job_charge_states(document, cancelling)
            question = reconnect_to_cancel_question(
                [
                    (name, [f"'{job_display_label(job, charges)}'" for job in group])
                    for name, group in groups.items()
                ],
                failure,
            )
            summary = question.summary
            if jobs_asked == 1 and (charge := charges.get(cancelling[0].id)):
                # A retry may include a connection error and the cluster name.
                literal = escape(summary, quote=False).replace("\n", "<br>")
                summary = f"{charge_badge_html(charge)} {literal}"
            choice = workflow_table_utils.confirm_choice(
                self._parent(),
                "Cluster not connected",
                summary,
                [
                    ("reconnect", "Reconnect and cancel"),
                    ("project", "Cancel in project only"),
                    ("keep", DONT_CANCEL_TEXT),
                ],
                default="keep",
                escape="keep",
                # The checks of a failed connection as bullets, then what project only
                # means, then, for a removal, that the rows go whatever the answer.
                detail="\n\n".join(
                    part
                    for part in (
                        "\n".join(f"• {check}" for check in question.checks[:-1]),
                        job_charge_summary(cancelling, charges) if jobs_asked > 1 else "",
                        question.checks[-1],
                        removal_goes_ahead_note(removing_rows, jobs_asked) if removing_rows else "",
                    )
                    if part
                ),
                detailed_text=question.details,
                destructive=("project",),
                icon=QMessageBox.Icon.Warning if failure else QMessageBox.Icon.Question,
            )
            if choice != "reconnect":
                # As answered, even for a job whose cluster came back meanwhile: the
                # cluster is not contacted. Only a job that ended or went is skipped.
                if self._document is not document:
                    return
                still = {
                    name: kept
                    for name, group in groups.items()
                    if (kept := [job for job in group if self._still_active(job)])
                }
                if choice != "project":
                    tally.add_kept(still)
                    return
                for group in still.values():
                    for job in group:
                        self._record_cancel(job.id, scheduler_told=False)
                    tally.add_project_only(group)
                return
            groups = self._still_to_cancel(document, groups, set_up, tally)
            failures: list[tuple[str, WarningText]] = []
            unreached: dict[str, Sequence[Job]] = {}
            for target, group in groups.items():
                name, warning = self._reconnect_to_cluster(target)
                if self._document is not document or self._cluster_runner.closing:
                    return
                if warning is not None:
                    failures.append((name, warning))
                    unreached[target] = group
                    continue
                left = self._still_to_cancel(document, {target: group}, set_up, tally)
                # Their cluster dropped again at once: the worker reports the cancels it
                # cannot make.
                requests = [
                    (job.id, (job.remote_job_id or "").strip(), job.execution_target)
                    for jobs_left in left.values()
                    for job in jobs_left
                ]
                if requests:
                    self._cluster_runner.cancel(requests)
                    tally.requested += len(requests)
            groups = unreached
            failure = connection_failures_warning(failures) if failures else None

    def _still_active(self, job: Job) -> bool:
        """Return whether ``job`` is still an active job of the open project."""

        document = self._document
        return (
            document is not None
            and document.jobs.get(job.id) is job
            and job.status == JobStatus.ACTIVE
        )

    def _still_to_cancel(
        self,
        document: ProjectDocument,
        groups: Mapping[str, Sequence[Job]],
        set_up: Sequence[str],
        tally: _CancelTally,
    ) -> dict[str, tuple[Job, ...]]:
        """Look at the jobs of ``groups`` again and return those still waiting for a connection.

        After a question or a connection: a job that left the project or ended
        is dropped; one its cluster can be asked about now is cancelled there,
        and one no cluster can be asked about any more is cancelled in the
        project, as :meth:`cancel_jobs` would.
        """

        if self._document is not document:
            return {}
        jobs = [job for group in groups.values() for job in group if self._still_active(job)]
        plan = self._job_execution.plan_cancel(jobs, set_up)
        for job in plan.project_only:
            self._record_cancel(job.id, scheduler_told=False)
        tally.add_project_only(plan.project_only)
        tally.requested += self._cancel_on_cluster(plan)
        return dict(plan.needs_connection)

    def inspect_failed_jobs(self, jobs: list[Job]) -> None:
        if self._document is None:
            return

        def ended(candidates: Sequence[Job]) -> list[Job]:
            return [
                job
                for job in candidates
                if job.status == JobStatus.ENDED and job.end_reason != EndReason.CANCELLED
            ]

        failed_jobs = ended(jobs)
        if not failed_jobs:
            QMessageBox.information(
                self._parent(),
                "No failed jobs",
                "Select one or more failed or stopped jobs to inspect details.",
            )
            return

        diagnoses = {job.id: self._job_failure_diagnosis(job) for job in failed_jobs}
        memory_reports = self._out_of_memory_reports(
            [job for job in failed_jobs if diagnoses[job.id].reason == EndReason.OUT_OF_MEMORY]
        )
        # A check answered while the outputs were read may have changed a job.
        failed_jobs = ended(failed_jobs)
        if not failed_jobs:
            return
        continue_relaxation = (
            self.continue_relaxation_for_job(failed_jobs[0]) if len(failed_jobs) == 1 else None
        )
        # Resubmit runs the jobs' rows, so jobs without one are not offered it.
        # The advice names the dialog's buttons, so it follows the same answer.
        can_resubmit = any(self.can_resubmit(job) for job in failed_jobs)
        reports = [
            failed_job_report(
                job,
                diagnoses[job.id],
                self._deps.job_output_directory(job),
                self._deps.job_seed_name(job),
                memory_report=memory_reports.get(job.id),
                can_resubmit=can_resubmit,
                can_continue=continue_relaxation is not None,
                memory_field=self.memory_field(job),
            )
            for job in failed_jobs
        ]
        charges = job_charge_states(self._document, failed_jobs)
        dialog = FailedJobDialog(
            [
                replace(report, label=job_display_label(job, charges))
                if job.id in charges
                else report
                for job, report in zip(failed_jobs, reports, strict=True)
            ],
            can_resubmit=can_resubmit,
            can_continue=continue_relaxation is not None,
            open_folder=open_containing_folder,
            parent=self._parent(),
        )
        dialog.exec()
        action = dialog.action()
        if action == FailedJobAction.RESUBMIT:
            self._on_resubmit_from_dashboard([job.id for job in failed_jobs])
        elif action == FailedJobAction.CONTINUE_RELAXATION and continue_relaxation is not None:
            continue_relaxation()

    def memory_field(self, job: Job) -> str:
        """Return the submission dialog's memory field on ``job``'s cluster profile, or ``""``.

        Only a profile the submission dialog offers counts: one the user removed
        has no field to name, even when a built-in preset has its name.
        """

        target = job.execution_target.strip().casefold()
        for config in load_cluster_configs(self._settings):
            if config.name.strip().casefold() == target:
                return config.memory_field
        return ""

    def continue_relaxation_for_job(self, job: Job) -> Callable[[], None] | None:
        """Return the row menu's ``Continue relaxation…`` for ``job``'s row.

        ``None`` when ``job`` is not a relaxation, no row of its page's active
        run holds it, or that row cannot be continued (the row menu's check).
        The row is found through the active run's job bindings, as the row
        menu resolves its row's job.
        """

        controller = self._relaxation_controller(job.workflow_stage)
        if controller is None:
            return None
        key = self._relaxation_row_key_for_job(job)
        if key is None or not controller.row_is_continuable(key):
            return None
        if controller.continue_relaxation_dialog_seed(key) is None:
            return None
        return partial(self.on_continue_relaxation_requested, job.workflow_stage, key)

    def _relaxation_row_key_for_job(self, job: Job) -> str | None:
        """Return the key of the active relaxation run's row bound to ``job``."""

        controller = self._relaxation_controller(job.workflow_stage)
        if controller is None:
            return None
        return controller.active_row_key_for_job(job)

    def prepare_jobs_for_resubmission(
        self, jobs: Sequence[Job], *, target: str | None = None
    ) -> RunAgainPlan | None:
        """Decide how ended jobs run again from their workflow row; change nothing yet.

        Bound into every controller's
        :class:`~mufinder.app.workflow_controllers.base.WorkflowControllerContext`
        and called from the shared submit cycle before dispatch, from a row's
        Run or Run All and from the Job Dashboard's ``Resubmit…``, which runs
        the job's row.

        When a job whose inputs resume from a checkpoint (a relaxation or a
        phonon job,
        :func:`~mufinder.services.job_monitoring.job_resumes_from_checkpoint`)
        has a checkpoint, or its checkpoint could not be checked, one question
        asks whether to continue from the previous run's files or start again.
        A job continues only when MuFinder permits every difference between
        the inputs it would write and those its run used
        (:func:`~mufinder.castep_io.continuation.settings_kept_from_checkpoint`);
        one that cannot is named in the question with the settings responsible,
        starts again whatever the answer, and makes ``Cancel`` the default. When
        no job can continue the question is a start-again-or-cancel
        confirmation. Every other job starts again. When a job about to start again may still
        have output on its cluster that was never retrieved, the question warns
        so and defaults to ``Cancel``; with nothing to continue from it is a
        start-again-or-cancel confirmation. With neither, nothing is asked.

        A completed job among ``jobs`` is one whose row was edited (a Quantum
        Corrections row the user already confirmed replacing): it starts again
        without a question, and its result goes once the plan is applied.

        A ready (``defined``) job among ``jobs`` would resume from a checkpoint
        in its folder: an edited row's new job where its earlier job ran, or a
        job ``Continue relaxation…`` made ready whose submission was cancelled.
        It is compared with the inputs in its folder and asked about as an
        ended job is, except that one the submission did not plan whose inputs
        have not changed continues without a question.

        ``target`` (``"local"`` or ``"cluster"``) is where the jobs will run;
        by default, where each last ran. A job run locally is asked about by the
        checkpoint in its local folder, and cannot continue when the job that
        last ran in that folder ran on a cluster
        (:data:`CHECKPOINT_OLDER_THAN_INPUTS`): only the inputs go to a
        cluster, so the checkpoint is from an earlier local run.

        Returns the :class:`RunAgainPlan` the accept step applies once the
        submission is accepted
        (:meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.accept_submission`), or ``None``
        when the user cancels. Other jobs, and imported jobs, are never in the
        plan.
        """

        if self._document is None:
            return None

        replaced_jobs = [
            job for job in jobs if job.status == JobStatus.COMPLETED and not job_is_imported(job)
        ]
        replaced = frozenset(job.id for job in replaced_jobs)
        ended_jobs = [
            job for job in jobs if job.status == JobStatus.ENDED and not job_is_imported(job)
        ]
        # Ready jobs given are run locally in a folder holding a checkpoint.
        ready_jobs = [
            job for job in jobs if job.status == JobStatus.DEFINED and not job_is_imported(job)
        ]
        affected_jobs = [*ended_jobs, *replaced_jobs]
        analysis_note = self._analysis_note_for_jobs(affected_jobs)
        if not ended_jobs and not ready_jobs:
            if replaced:
                if analysis_note and not self._confirm_start_again(
                    replaced_jobs, analysis_note=analysis_note
                ):
                    return None
                return RunAgainPlan(start_again_job_ids=replaced, apply=self._apply_run_again)
            return RunAgainPlan()

        local = {
            job.id
            for job in [*ended_jobs, *ready_jobs]
            if target == "local" or (target is None and not is_cluster_job(job))
        }
        resumable = [job for job in ended_jobs if job_resumes_from_checkpoint(job)]
        probes = self._checkpoint_probes(resumable, local=local) if resumable else {}
        probes.update({job.id: CheckpointProbeResult.found() for job in ready_jobs})
        continuable = [
            job for job in resumable if probes[job.id].status != CheckpointProbeStatus.ABSENT
        ]
        continue_ids: frozenset[UUID] = frozenset()
        kept_inputs, blocked, unchanged = self._continuation_check([*continuable, *ready_jobs])
        for job in (job for job in [*continuable, *ready_jobs] if job.id in local):
            last = self._last_run_in_folder(job)
            if last is not None and is_cluster_job(last):
                blocked[job.id] = CHECKPOINT_OLDER_THAN_INPUTS
                unchanged -= {job.id}
        # A ready job of a row that already ran, unedited since it was made
        # ready to continue, continues without a second question.
        settled = frozenset(
            job.id for job in ready_jobs if job.id in unchanged and not self._is_planned(job)
        )
        asked = [*continuable, *(job for job in ready_jobs if job.id not in settled)]
        running = [*ended_jobs, *(job for job in ready_jobs if job.id not in settled)]
        affected_jobs = [*running, *replaced_jobs]
        if asked:
            can_continue = [job for job in asked if job.id not in blocked]
            blocked_jobs = [(job, blocked[job.id]) for job in asked if job.id in blocked]
            if can_continue:
                answer = self._ask_continue_or_start_again(
                    can_continue,
                    probes,
                    running,
                    blocked=blocked_jobs,
                    analysis_note=analysis_note,
                )
                if answer is None:
                    return None
                if answer == "continue":
                    continue_ids = frozenset(job.id for job in can_continue)
            elif not self._confirm_start_again(
                affected_jobs, analysis_note=analysis_note, blocked=blocked_jobs
            ):
                return None
        elif (
            any(has_unretrieved_cluster_output(job) for job in ended_jobs)
            or analysis_note
            # Run locally, output retrieved from a cluster run here would go unasked.
            or any(
                job.id in local
                and is_cluster_job(self._last_run_in_folder(job) or job)
                and self._holds_output(job)
                for job in ended_jobs
            )
        ):
            if not self._confirm_start_again(affected_jobs, analysis_note=analysis_note):
                return None
        continue_ids |= settled
        kept: dict[UUID, JobInputTexts] = {
            job_id: inputs for job_id, inputs in kept_inputs.items() if job_id in continue_ids
        }
        return RunAgainPlan(
            continue_job_ids=continue_ids,
            start_again_job_ids=(frozenset(job.id for job in running) - continue_ids) | replaced,
            apply=self._apply_run_again,
            keep_continued_inputs=partial(self._write_kept_inputs, kept),
            continued_inputs=dict(kept),
        )

    def _analysis_note_for_jobs(self, jobs: Sequence[Job]) -> str:
        """Return the grouped-analysis warning sentence for muon relaxations in ``jobs``, or ``""``."""

        muon_ids = [job.id for job in jobs if job.workflow_stage == WorkflowStage.MUON_RELAXATION]
        if not muon_ids:
            return ""
        return relaxation_removal_note(self._document, muon_ids)

    def _workflow_controller_for_stage(self, stage: WorkflowStage) -> WorkflowJobController | None:
        return controller_for_stage(self._deps.workflow_controllers(), stage)

    def _relaxation_controller(self, stage: WorkflowStage) -> RelaxationController | None:
        controller = self._workflow_controller_for_stage(stage)
        if isinstance(controller, RelaxationController):
            return controller
        return None

    @staticmethod
    def _kept_row_inputs(
        controller: RelaxationController,
        key: object,
        old: JobInputTexts,
        *,
        rendered: JobInputTexts | None = None,
        job: Job | None = None,
        settings: tuple[Mapping[str, object], Sequence[str]] | None = None,
    ) -> tuple[JobInputTexts, frozenset[str]] | None:
        """Return what continuing row ``key`` writes with no edit, and the names it keeps.

        The row's inputs (``rendered`` when the submission has already built
        them, else rebuilt from the row, which expands the whole
        configuration), with the project defaults it
        inherits rather than sets (cut-off, k-point grid, functional and their
        either-or partners) kept as ``old``, the run's inputs, hold them: a
        default adopted or changed since the run does not reach a continuation.
        When the job that last ran in ``job``'s folder
        (:meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.last_run_in_folder`)
        is another job (an edited row's new job, or a row bound to an earlier
        job again), the folder's inputs are that run's: only the defaults the
        row inherited for it too
        (:meth:`~mufinder.app.workflow_controllers.relaxation.RelaxationController.row_settings_for_job`)
        are kept, and none when it or its row is not found. Returning a setting
        to the project default, or setting it on the row, is then an edit.
        ``settings`` are the row's ``(parameter_values, added_advanced)``
        (default: :meth:`~mufinder.app.workflow_controllers.relaxation.RelaxationController.row_settings`,
        the row as stored); when they are the row as the page shows it, a
        setting the stored row set and they leave to the project default is
        not kept either, as the job's own run used the stored row.
        ``None`` when the row cannot be rendered.
        """

        settings = settings if settings is not None else controller.row_settings(key)
        if settings is None:
            return None
        values, advanced = settings
        if rendered is None:
            rendered = controller.render_row_inputs(key, values, advanced, already_stored=True)
        if rendered is None:
            return None
        names = set(values) | set(advanced)
        last = controller.last_run_in_folder(job) if job is not None else None
        if last is None and job is not None and controller.planned_job(job.id) is None:
            last = job  # A job of the project with no recorded run: its own files.
        earlier: tuple[Mapping[str, object], Sequence[str]] | None
        if job is None:
            earlier = ({}, ())
        elif last is not None and last.id == job.id:
            # The job's own run, made from the row as stored: a setting the row
            # stored and ``settings`` (the page) no longer hold is an edit too.
            earlier = controller.row_settings(key) or ({}, ())
        else:
            earlier = controller.row_settings_for_job(last) if last is not None else None
        kept_names = (
            inherited_project_default_names(names | set(earlier[0]) | set(earlier[1]))
            if earlier is not None
            else frozenset()
        )
        return overlay_job_inputs(rendered, old, kept_names), kept_names

    def _last_run_in_folder(self, job: Job) -> Job | None:
        controller = owning_controller(self._deps.workflow_controllers(), job)
        return controller.last_run_in_folder(job) if controller is not None else None

    def _holds_output(self, job: Job) -> bool:
        """Return whether ``job``'s local folder holds files besides its inputs."""

        folder = self._deps.job_output_directory(job)
        if folder is None or not folder.is_dir():
            return False
        inputs = {f"{self._deps.job_seed_name(job)}{suffix}" for suffix in (".cell", ".param")}
        return any(path.name not in inputs for path in folder.iterdir())

    def _is_planned(self, job: Job) -> bool:
        """Return whether ``job`` is a new row's job the submission in progress planned."""

        return planned_job_entry(self._deps.workflow_controllers(), job) is not None

    def _continuation_check(
        self, jobs: Sequence[Job]
    ) -> tuple[dict[UUID, JobInputTexts], dict[UUID, tuple[str, ...]], frozenset[UUID]]:
        """Compare what continuing each of ``jobs`` writes with the inputs its run used.

        Returns the inputs each continuing relaxation keeps
        (:meth:`_kept_row_inputs`; other jobs' inputs are rebuilt from their
        rows, as the submission plans them), and the jobs that cannot continue:
        each with the changes that require a fresh run
        (:func:`~mufinder.castep_io.continuation.settings_kept_from_checkpoint`),
        or with none when its run's inputs cannot be read or its new ones
        cannot be built, so nothing can be compared; and the jobs whose inputs
        do not differ at all. A ready job's "run inputs" are the ones in its
        folder, beside the checkpoint.
        """

        kept: dict[UUID, JobInputTexts] = {}
        blocked: dict[UUID, tuple[str, ...]] = {}
        unchanged: set[UUID] = set()
        for job in jobs:
            output_dir = self._deps.job_output_directory(job)
            old = (
                read_job_inputs(output_dir, self._deps.job_seed_name(job))
                if output_dir is not None
                else None
            )
            new = self._continuation_inputs(job, old) if old is not None else None
            if old is None or new is None:
                blocked[job.id] = ()
                continue
            if self._relaxation_controller(job.workflow_stage) is not None:
                kept[job.id] = new
            names = settings_kept_from_checkpoint(old, new)
            if names:
                blocked[job.id] = names
            elif not inputs_differ(old, new):
                unchanged.add(job.id)
        return kept, blocked, frozenset(unchanged)

    def _continuation_inputs(self, job: Job, old: JobInputTexts) -> JobInputTexts | None:
        """Return the inputs continuing ``job`` writes, or ``None`` when they cannot be built.

        Starts from the inputs the submission in progress plans for it; a
        relaxation's keep the project defaults it inherits as ``old`` holds
        them (:meth:`_kept_row_inputs`), and are rebuilt from its row when
        nothing was planned.
        """

        spec = planned_job_spec(self._deps.workflow_controllers(), job)
        planned: JobInputTexts | None = None
        if spec is not None:
            try:
                cell, param = render_job(spec)
            except ValueError:
                return None
            planned = JobInputTexts(cell=cell, param=param)
        controller = self._relaxation_controller(job.workflow_stage)
        if controller is None:
            return planned
        entry = planned_job_entry(self._deps.workflow_controllers(), job)
        key = entry.key if entry is not None else self._relaxation_row_key_for_job(job)
        result = (
            self._kept_row_inputs(
                controller,
                key,
                old,
                rendered=planned,
                job=job,
            )
            if key is not None
            else None
        )
        return result[0] if result is not None else None

    def _report_unreadable_relaxation_inputs(self, jobs: Sequence[Job]) -> None:
        text = (
            f"'{jobs[0].label}' was not continued because its input files could not be read."
            if len(jobs) == 1
            else f"{plural(len(jobs), 'job was', 'jobs were')} not continued because their "
            "input files could not be read."
        )
        project_root = self._document.project_root if self._document is not None else None
        details = "\n".join(
            f"{job.label}: {job_directory_label(project_root, directory)}"
            for job in jobs
            if project_root is not None
            and (directory := self._deps.job_output_directory(job)) is not None
        )
        show_detailed_warning(
            self._parent(),
            "Relaxation not continued",
            f"{text} A continued relaxation keeps the inputs its run used, so it needs the "
            "job's .cell and .param. Nothing was submitted or changed.",
            (
                f"Run the row and choose {quote_control('Start again')} to rebuild the inputs "
                "from the row.",
            ),
            details=details or None,
        )

    def _write_kept_inputs(self, kept: Mapping[UUID, JobInputTexts], jobs: Sequence[Job]) -> None:
        """Write the inputs continuing ``jobs`` keep over the ones just rebuilt from their rows.

        A folder another job uses is left as it is, as the accept step's
        rewrite leaves it. A write that fails is reported.
        """

        failed: list[str] = []
        for job in jobs:
            inputs = kept.get(job.id)
            output_dir = self._deps.job_output_directory(job)
            controller = self._relaxation_controller(job.workflow_stage)
            if inputs is None or output_dir is None or controller is None:
                continue
            if not controller.job_may_write_folder(job, output_dir):
                continue
            try:
                write_job_inputs(output_dir, self._deps.job_seed_name(job), inputs)
            except OSError as error:
                failed.append(f"{job.label}: {error}")
        if failed:
            show_detailed_warning(
                self._parent(),
                "Relaxation inputs not kept",
                "The inputs of the previous run could not be written back, so the job runs "
                "with inputs rebuilt from the row.",
                details="\n".join(failed),
            )

    def _apply_run_again(
        self, continued: Sequence[Job], restarted: Sequence[Job], cleaned: Collection[UUID]
    ) -> None:
        """Return jobs to ``defined``: ``continued`` keep their files, ``restarted`` reset.

        A completed job among ``restarted`` (an edited Quantum Corrections or
        Hyperfine Coupling row)
        loses its result as it is reset
        (:meth:`~mufinder.services.job_execution_controller.JobExecutionController.reset_completed_jobs`).

        The :attr:`RunAgainPlan.apply` of the plans
        :meth:`prepare_jobs_for_resubmission` returns, called by the submit
        backends once the submission is accepted. The restarted jobs' folders
        were already cleared by then (``cleaned`` names those), so the reset
        changes no file and records whether each was cleaned; a continued job
        keeps its ``remote_directory``.
        """

        changed = False
        if continued and self._job_execution.continue_ended_jobs(continued):
            changed = True
        ended = [job for job in restarted if job.status == JobStatus.ENDED]
        completed = [job for job in restarted if job.status == JobStatus.COMPLETED]
        if ended and self._job_execution.reset_ended_jobs(ended, cleaned_job_ids=cleaned):
            changed = True
        if completed and self._job_execution.reset_completed_jobs(
            completed, cleaned_job_ids=cleaned
        ):
            changed = True
        if changed:
            self._deps.refresh_journal_view()
            self._deps.persist_document_ui_state(
                failure_message="Jobs were prepared to run again, but autosave failed.",
            )

    def _ask_continue_or_start_again(
        self,
        continuable: Sequence[Job],
        probes: Mapping[UUID, CheckpointProbeResult],
        ended_jobs: Sequence[Job],
        *,
        blocked: Sequence[tuple[Job, tuple[str, ...]]] = (),
        analysis_note: str = "",
    ) -> str | None:
        """Ask whether ``continuable`` continue from their previous run's files.

        ``continuable`` are the jobs with a checkpoint, or whose checkpoint
        could not be checked, whose inputs pass the continuation checks.
        ``blocked`` are the jobs with a checkpoint that cannot continue,
        with their reasons (:func:`cannot_continue_lines`). The
        rest of ``ended_jobs`` start again whatever the answer. Returns
        ``"continue"``, ``"start_again"``, or ``None`` when the user cancels.
        ``Continue``, which deletes nothing, is the default, unless a blocked
        job's checkpoint would be deleted, a job's output may still be on its
        cluster unretrieved or an affected grouped analysis will be cleared:
        then the question says so and ``Cancel`` is the default.
        """

        count = len(continuable)
        charges = job_charge_states(self._document, ended_jobs)
        labels = {job.id: job_display_label(job, charges) for job in ended_jobs}
        subject = (
            f"'{job_confirmation_label(continuable[0], charges)}'"
            if count == 1
            else plural(count, "job")
        )
        relaxations = [
            job
            for job in continuable
            if self._relaxation_controller(job.workflow_stage) is not None
        ]
        if relaxations:
            choices = [
                f"• {quote_control('Continue')} keeps the previous run's files and inputs and "
                "resumes from the checkpoint. The inputs include permitted row edits and keep "
                "the original project defaults.",
                f"• {START_AGAIN_LINE}",
            ]
            if len(relaxations) < count:
                choices.append("Other jobs rebuild their inputs from the row either way.")
        else:
            choices = [
                f"• {quote_control('Continue')} keeps the previous run's files, rebuilds the "
                "inputs from the row and resumes from the checkpoint.",
                f"• {START_AGAIN_LINE}",
            ]
        lines = [checkpoint_line([probes[job.id] for job in continuable]), "\n".join(choices)]
        if count > 1 and (summary := job_charge_summary(continuable, charges)):
            lines.insert(0, summary)
        blocked_line, blocked_details = cannot_continue_lines(blocked, labels)
        if blocked:
            restarted = "it" if len(blocked) == 1 else "them"
            checkpoints = "its checkpoint" if len(blocked) == 1 else "their checkpoints"
            counted = job_charge_summary([job for job, _names in blocked], charges)
            lines.append(
                f"{blocked_line} {quote_control('Continue')} and {quote_control('Start again')} "
                f"both start {restarted} again, "
                f"deleting {checkpoints}." + (f" {counted}" if counted and len(blocked) > 1 else "")
            )
        others = len(ended_jobs) - count - len(blocked)
        if others:
            ids = {job.id for job in continuable} | {job.id for job, _names in blocked}
            remaining = job_charge_summary(
                [job for job in ended_jobs if job.id not in ids], charges
            )
            lines.append(
                f"{plural(others, 'other job has', 'other jobs have')} no checkpoint and "
                f"{'starts' if others == 1 else 'start'} again."
                + (f" {remaining}" if remaining else "")
            )
        note = unretrieved_output_note(list(ended_jobs), action="Starting again")
        if note:
            lines.append(note)
        if analysis_note:
            lines.append(analysis_note)
        answer = workflow_table_utils.confirm_choice(
            self._parent(),
            "Run again",
            f"{subject} did not finish. Continue from the previous run's files, or start again?",
            [("continue", "Continue"), ("start_again", "Start again"), ("cancel", "Cancel")],
            default="cancel" if (note or analysis_note or blocked) else "continue",
            escape="cancel",
            detail="\n\n".join(lines),
            detailed_text=blocked_details,
            destructive=("start_again",),
        )
        return None if answer == "cancel" else answer

    def _confirm_start_again(
        self,
        jobs: Sequence[Job],
        *,
        analysis_note: str = "",
        blocked: Sequence[tuple[Job, tuple[str, ...]]] = (),
    ) -> bool:
        """Confirm starting ``jobs`` again over a checkpoint, unretrieved output or an analysis.

        Asked when no job can continue: ``blocked`` are those with a checkpoint
        that cannot (:func:`cannot_continue_lines`), and the question says why.
        Starting again gives a cluster job a fresh remote folder (so output that
        finished there but was never retrieved could no longer be fetched) and
        clears any grouped relaxation analysis holding a restarted muon
        relaxation. ``Cancel`` is the default.
        """

        charges = job_charge_states(self._document, jobs)
        labels = {job.id: job_display_label(job, charges) for job in jobs}
        subject = (
            f"'{job_confirmation_label(jobs[0], charges)}'"
            if len(jobs) == 1
            else plural(len(jobs), "job")
        )
        blocked_line, blocked_details = cannot_continue_lines(blocked, labels)
        if blocked:
            counted = job_charge_summary([job for job, _names in blocked], charges)
            if counted and 1 < len(blocked) < len(jobs):
                blocked_line = f"{blocked_line} {counted}"
            lines = [blocked_line, START_AGAIN_LINE]
        else:
            # No job has a checkpoint, so the line names none.
            lines = [
                f"{quote_control('Start again')} deletes the previous output and rebuilds the "
                "inputs from the row."
            ]
        if len(jobs) > 1 and (summary := job_charge_summary(jobs, charges)):
            lines.insert(0, summary)
        output_note = unretrieved_output_note(list(jobs), action="Starting again")
        if output_note:
            lines.append(output_note)
        if analysis_note:
            lines.append(analysis_note)
        return workflow_table_utils.confirm_destructive(
            self._parent(),
            "Run again",
            f"Start {subject} again?",
            "\n\n".join(lines),
            "Start again",
            detailed_text=blocked_details,
        )

    def _continue_relaxation_checkpoint_probe(self, job: Job) -> CheckpointProbeResult:
        """Probe for ``{seed}.check`` in the directory a Continue would reuse.

        Local jobs get a plain :class:`~pathlib.Path` check. Cluster jobs are
        probed only when the cluster runner is currently connected to that
        job's cluster (:meth:`_is_cluster_connected_for_job`, the same check
        cluster resubmission uses) via the WP5 bridge
        (``ClusterController.check_remote_files``/``remote_files_checked``),
        awaited synchronously through :meth:`_await_remote_file_check` — the
        same nested-event-loop pattern ``submit_jobs_on_cluster`` already uses
        mid-flow before showing a dialog, run here before the Continue dialog
        is constructed (never inside the dialog's own ``__init__``). Not
        connected, a missing remote directory, or an SSH error all map to
        :meth:`CheckpointProbeResult.unavailable` rather than blocking the
        dialog from opening.
        """

        return self._checkpoint_probes([job])[job.id]

    def _job_has_planned_move(self, job_id: UUID) -> bool:
        """Return whether a workflow controller planned a fresh seed directory for ``job_id``."""

        return any(
            controller.planned_folder(job_id) is not None
            for controller in self._deps.workflow_controllers()
        )

    def _checkpoint_probes(
        self, jobs: Sequence[Job], *, local: Collection[UUID] = ()
    ) -> dict[UUID, CheckpointProbeResult]:
        """Probe several jobs' ``{seed}.check`` files, with one remote round trip.

        Per job this is exactly :meth:`_continue_relaxation_checkpoint_probe`,
        except that a job in ``local``, about to run locally, is probed in its
        local folder wherever it last ran; every probed cluster path goes into
        a single remote check, so a batch resubmission waits once rather than
        once per job.
        """

        probes: dict[UUID, CheckpointProbeResult] = {}
        remote_paths: dict[UUID, str] = {}
        for job in jobs:
            if self._job_has_planned_move(job.id):
                # A planned move targets an empty fresh seed directory with no checkpoint.
                probes[job.id] = CheckpointProbeResult.absent()
                continue
            seed_name = self._deps.job_seed_name(job)
            if job.id in local or (job.execution_target or "").strip().casefold() == "local":
                output_dir = self._deps.job_output_directory(job)
                if output_dir is None:
                    probes[job.id] = CheckpointProbeResult.unavailable(
                        "The job's output directory is unknown"
                    )
                elif (output_dir / f"{seed_name}.check").exists():
                    probes[job.id] = CheckpointProbeResult.found()
                else:
                    probes[job.id] = CheckpointProbeResult.absent()
                continue
            if not self._is_cluster_connected_for_job(job):
                probes[job.id] = CheckpointProbeResult.unavailable(
                    f"Not connected to {job.execution_target}"
                )
                continue
            remote_directory = (job.remote_directory or "").strip()
            if not remote_directory:
                probes[job.id] = CheckpointProbeResult.unavailable(
                    "No remote directory recorded for this job"
                )
                continue
            remote_paths[job.id] = posixpath.join(remote_directory, f"{seed_name}.check")

        if remote_paths:
            result = self._await_remote_file_check(list(remote_paths.items()))
            errors = result.get("errors", {})
            existing = result.get("existing", [])
            for job_id, remote_path in remote_paths.items():
                if job_id in errors:
                    probes[job_id] = CheckpointProbeResult.unavailable(str(errors[job_id]))
                elif remote_path in existing:
                    probes[job_id] = CheckpointProbeResult.found()
                else:
                    probes[job_id] = CheckpointProbeResult.absent()
        return probes

    def _continue_relaxation_row(
        self,
        *,
        controller: RelaxationController,
        key: object,
        autosave_failure_message: str,
    ) -> None:
        """Open "Continue relaxation…" for one row and drive it to submission.

        Owns every side effect the workflow controller and the
        ``ContinueRelaxationDialog`` (WP4) deliberately do not: resolving the
        row's job, probing for a checkpoint, reading the job's ``.cell`` and
        ``.param`` from disk for the dialog to compare with what continuing
        would write, opening the dialog, and — on accept — running the
        controller's ``continue_job`` (row mutation -> ``prepare_job_continuation``
        -> provenance -> re-materialize) followed by submission to the job's
        ORIGINAL execution target (finding 9 of the warm-start plan: local jobs
        through the local submit path, cluster jobs through
        ``submit_jobs_on_cluster`` with that cluster preselected, mirroring
        how ``_on_resubmit_from_dashboard`` picks ``default_cluster_name``).

        Deliberately bypasses ``controller.submit()``: that template method has
        no hook for preselecting a specific cluster (``submission_groups``
        supplies no per-group ``default_cluster_name``), and — for muon
        relaxation — its ``pre_submit_check`` host-mismatch validation would be
        redundant here: the row's site already matched the active host when
        this job was first submitted, and offers no sensible resolution for
        resubmitting that same site. Because ``continue_job`` already leaves
        the job ``DEFINED`` before either submit path runs,
        the submit cycle has no ended job to run again, so the run-again
        question (``prepare_jobs_for_resubmission``) is never asked — Continue
        never asks about deleting the very directory it just preserved and
        rewrote.
        """

        if self._document is None:
            return
        jobs = controller.jobs_for_keys([key])
        if not jobs:
            return
        job = jobs[0]
        if job.status not in CONTINUABLE_JOB_STATUSES:
            return
        if not self.without_jobs_in_another_jobs_folder([job]):
            return

        seed = controller.continue_relaxation_dialog_seed(key)
        if seed is None:
            return

        checkpoint_probe = self._continue_relaxation_checkpoint_probe(job)

        def render_inputs(
            values: Mapping[str, object], advanced: tuple[str, ...]
        ) -> JobInputTexts | None:
            return controller.render_row_inputs(key, values, advanced, as_shown=True)

        # The inputs are written locally for every job before it is submitted
        # (a cluster job's files are uploaded from there), and Continue
        # rewrites them in the same folder.
        output_dir = self._deps.job_output_directory(job)
        old_inputs = (
            read_job_inputs(output_dir, self._deps.job_seed_name(job))
            if output_dir is not None
            else None
        )

        # The row as the page shows it: an edit not run since, made with
        # Configure… or to the row's supercell, Fix cell or muon constraint, is
        # compared with the run, and continued or refused, as one stored is.
        shown = controller.shown_row_settings(key)
        rendered = None
        if shown is not None and old_inputs is not None:
            rendered = controller.render_row_inputs(key, *shown, already_stored=True, as_shown=True)
            if rendered is None:
                # An older row can have a short limit or a negative window.
                # Keep the run's defaults until the row can be rendered after an edit.
                values, _ = shown
                try:
                    validate_geometry_iterations(
                        values.get("geom_max_iter"), values.get("geom_convergence_win")
                    )
                except CastepValidationError:
                    rendered = old_inputs
        kept = (
            self._kept_row_inputs(
                controller,
                key,
                old_inputs,
                rendered=rendered,
                job=job,
                settings=shown,
            )
            if old_inputs is not None
            else None
        )
        if output_dir is None or old_inputs is None or kept is None:
            self._report_unreadable_relaxation_inputs([job])
            return
        kept_inputs, kept_names = kept

        if (job.execution_target or "").strip().casefold() == "local":
            reused_directory = str(output_dir)
        else:
            reused_directory = job.remote_directory or "(directory will be computed at submission)"

        dialog = ContinueRelaxationDialog(
            **seed,
            old_inputs=old_inputs,
            render_inputs=render_inputs,
            kept_inputs=kept_inputs,
            kept_names=kept_names,
            checkpoint_probe=checkpoint_probe,
            execution_target=job.execution_target,
            reused_directory=reused_directory,
            analysis_note=self._analysis_note_for_jobs([job]),
            # Only an ended row can run again, so only it can start again.
            can_start_again=job.status == JobStatus.ENDED,
            parent=self._parent(),
        )
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            parameter_values, added_advanced = dialog.edited_parameters()
            continuation_inputs = dialog.continuation_inputs()
        finally:
            # The dialog is a child of the window; without this every open
            # would stay alive under it, editors and all.
            dialog.deleteLater()

        def _write_inputs(continued: Job) -> None:
            assert continuation_inputs is not None
            write_job_inputs(output_dir, self._deps.job_seed_name(continued), continuation_inputs)

        # The job's inputs are rewritten from the row, then overlaid with what
        # the dialog's table showed: the run's values for inherited project
        # defaults plus the dialog's edits. Doing both inside continue_job keeps
        # the job's prior status, analysis membership, grouping, and pin intact
        # if either materialization or writing fails.
        try:
            continued_job = (
                controller.continue_job(
                    key,
                    parameter_values,
                    added_advanced,
                    write_continuation_inputs=_write_inputs,
                    as_shown=True,
                )
                if continuation_inputs is not None
                else None
            )
        except ContinuationInputWriteError as error:
            with contextlib.suppress(OSError):
                write_job_inputs(output_dir, self._deps.job_seed_name(job), old_inputs)
            self._refresh_all_workflow_views()
            show_detailed_warning(
                self._parent(),
                "Relaxation not continued",
                f"'{job.label}' was not submitted because its inputs could not be written.",
                details=str(error),
            )
            return
        if continued_job is None or continuation_inputs is None:
            # The row's parameters may already have been updated (before
            # materialize failed), so keep views in step even on error.
            if continuation_inputs is not None:
                self._refresh_all_workflow_views()
            QMessageBox.warning(
                self._parent(),
                "Continue relaxation failed",
                "Could not regenerate this job's input files, so it was not "
                "resubmitted. The row's job was left in a recoverable state; "
                "try Continue relaxation again.",
            )
            return

        if (continued_job.execution_target or "").strip().casefold() == "local":
            self.submit_jobs_locally([continued_job])
        else:
            self.submit_jobs_on_cluster(
                [continued_job], default_cluster_name=continued_job.execution_target
            )

        self._refresh_all_workflow_views()
        self._deps.persist_document_ui_state(failure_message=autosave_failure_message)

    def on_continue_relaxation_requested(self, stage: WorkflowStage, key: object) -> None:
        controller = self._relaxation_controller(stage)
        if controller is None:
            return
        run_guarded_action(
            "continuing relaxation",
            self._continue_relaxation_row,
            controller=controller,
            key=key,
            autosave_failure_message="Relaxation was continued, but autosave failed.",
            parent=self._parent,
        )

    def _job_failure_diagnosis(self, job: Job) -> FailureDiagnosis:
        """Diagnose ``job`` from its logs, keeping the cause recorded at failure time.

        The fresh diagnosis supplies the evidence line, and covers jobs that
        failed before causes were recorded. A recorded cause the logs cannot
        show (an interrupted run, a rejected submission) is kept as is.
        """

        fresh = self._job_execution.diagnose_failure(job, job.error_message)
        if job.end_reason in (None, EndReason.UNKNOWN) or fresh.reason == job.end_reason:
            return fresh
        return FailureDiagnosis(reason=job.end_reason)

    def reset_tracking_for_project_change(self) -> None:
        assert self._document is not None
        self._cluster_runner.forget_progress()
        self._cluster_lost_names.clear()
        self._queue_refreshes_pending = 0
        self._cluster_queue_checked_label.setText("Queue last checked: never")

        # Local jobs that were in progress when MuFinder closed have no process
        # now. This runs before the jobs table is rebuilt, so no such job is
        # ever shown as running. Cluster jobs are asked about on the worker.
        self.check_jobs(project_opened=True)

    def _out_of_memory_reports(self, jobs: Sequence[Job]) -> dict[UUID, CastepMemoryReport]:
        """Read what each of ``jobs``' CASTEP output says about memory, off the GUI thread.

        An output is read whole, so the worker gets only paths and times, never
        a live job. Jobs with no output folder or no readable output are left out.
        """

        targets = [
            (job.id, folder, self._deps.job_seed_name(job), job.submitted_at)
            for job in jobs
            if (folder := self._deps.job_output_directory(job)) is not None and folder.is_dir()
        ]
        if not targets:
            return {}

        def read() -> dict[UUID, CastepMemoryReport]:
            reports: dict[UUID, CastepMemoryReport] = {}
            for job_id, folder, seed, submitted_at in targets:
                report = castep_memory_report(folder, seed, not_before=submitted_at)
                if report is not None:
                    reports[job_id] = report
            return reports

        return run_blocking_call(
            self._parent(),
            read,
            title="Failed job",
            description="Reading the CASTEP output…",
        )

    def _task_farming_for_job(self, job: Job) -> tuple[bool, int | None]:
        """Return ``(farming_enabled, num_farms)`` for ``job`` via its owning controller.

        Both runners use the farm count to select the primary log and NEB
        band. The phonon result keeps its shared filename. Each
        farm-aware :class:`WorkflowJobController` overrides
        :meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.task_farming_for_job`;
        controllers that do not support task farming return ``None``.
        """

        controller = owning_controller(self._deps.workflow_controllers(), job)
        if controller is None:
            return False, None
        farming = controller.task_farming_for_job(job)
        return (False, None) if farming is None else farming

    def _on_local_job_status_changed(self, job_id: UUID, status_value: str) -> None:
        if self._document is None:
            return
        update = self._job_execution.mark_local_status_changed(job_id, status_value)
        if update.changed:
            self._refresh_all_workflow_views()
            self._deps.persist_document_ui_state(
                failure_message="Local job status changed, but autosave failed.",
            )

    def _on_local_job_started(self, job_id: UUID) -> None:
        if self._document is None:
            return
        update = self._job_execution.mark_started(job_id)
        if update.changed:
            self._deps.refresh_jobs_table()
            self._deps.persist_document_ui_state(
                failure_message="Local job start was recorded, but autosave failed.",
            )

    def _on_local_job_finished(
        self,
        job_id: UUID,
        parsed: CastepResult,
        artifacts: ParsedJobArtifacts | None = None,
    ) -> None:
        if self._document is None:
            return
        job = self._document.jobs.get(job_id)
        if job is None:
            return
        if self._job_file_cleanup.awaits_removal(job_id):
            # Its row and folder are gone, so its output has nowhere to go: it
            # ends as cancelled and its record with it.
            self._job_execution.cancel_job(job_id)
            self._settle_removal(job_id, output_complete=True)
            self._deps.request_dashboard_flush(
                failure_message="Cancelled job state was recorded, but autosave failed.",
            )
            return
        results_before = frozenset(self._document.results)
        try:
            self._record_finished_job(job, parsed, artifacts)
        except Exception as error:  # noqa: BLE001 - a job must not stay active on any error
            _LOG.exception("Could not record the result of finished job %s", job.label)
            update = self._job_execution.fail_unrecorded_finish(
                job_id, error, results_before=results_before
            )
            if update.changed:
                self._deps.request_dashboard_flush(
                    failure_message="Failed job state was recorded, but autosave failed.",
                )
                self._deps.status_bar().showMessage(f"Could not record the result of {job.label}")

    def _record_finished_job(
        self,
        job: Job,
        parsed: CastepResult,
        artifacts: ParsedJobArtifacts | None,
    ) -> None:
        """Build and store ``job``'s result from its parsed output, and complete it."""

        assert self._document is not None
        job_id = job.id

        # The runner worker thread parses the secondary outputs (relaxed cell /
        # phonon / transition state) exactly once and delivers them here as
        # ``artifacts``. Non-runner callers (reconciliation/retry paths, tests
        # that invoke this directly) pass no carrier: fall back to synchronous
        # collection through the *same* collector so parse-once still holds — the
        # file is read once, just on the GUI thread for those paths.
        if artifacts is None:
            flags = self._cluster_retrieve_flags(job)
            # Match the runners' choice of band file for farmed NEB jobs.
            _farming_enabled, farm_count = self._task_farming_for_job(job)
            artifacts = collect_job_artifacts(
                self._deps.job_output_directory(job),
                self._deps.job_seed_name(job),
                want_out_cell=bool(flags.get("retrieve_out_cell", False)),
                want_phonon=bool(flags.get("retrieve_phonon", False)),
                want_ts=bool(flags.get("retrieve_ts", False)),
                want_magres=bool(flags.get("retrieve_magres", False)),
                num_farms=farm_count or 1,
            )

        run = self._job_execution.ensure_run_for_job(job, started=True)
        if run is None:
            return

        # The owning controller rejects a completion whose outputs cannot carry
        # a result (unconverged geometry, a missing, unparseable or stale
        # secondary output). It reads the carrier, never disk, and runs before
        # any result is built.
        failure = validate_controller_artifacts(
            self._deps.workflow_controllers(), job, parsed, run, artifacts
        )
        if failure is not None:
            self._on_local_job_failed(job_id, failure)
            return

        result_payload = {
            "completed": parsed.completed,
            "total_energy": parsed.total_energy,
            "enthalpy": parsed.enthalpy,
            "forces": [list(force) for force in parsed.forces],
            "stress": [list(row) for row in parsed.stress],
            "max_force": parsed.max_force,
            "max_stress": parsed.max_stress,
            "num_scf_cycles": parsed.num_scf_cycles,
            "wall_time": parsed.wall_time,
            "warnings": list(parsed.warnings),
            "geom_converged": parsed.geom_converged,
        }
        if parsed.unconstrained_muon_force_eV_per_A is not None:
            result_payload["unconstrained_muon_force_eV_per_A"] = float(
                parsed.unconstrained_muon_force_eV_per_A
            )
        if parsed.unconstrained_muon_force_vector_eV_per_A is not None:
            result_payload["unconstrained_muon_force_vector_eV_per_A"] = [
                float(component) for component in parsed.unconstrained_muon_force_vector_eV_per_A
            ]

        # The owning workflow controller (if any) contributes payload, file and
        # structure additions before the Result is built: a strict no-op for a
        # calc type no controller owns and for an empty ControllerResult (cutoff
        # convergence). It consumes the pre-parsed ``artifacts``.
        result_payload, output_files, derived_structure_ids, merged_warnings = (
            merge_controller_result(
                self._deps.workflow_controllers(),
                job,
                parsed,
                run,
                artifacts,
                payload=result_payload,
                output_files=job_output_files(
                    self._document.project_root,
                    self._deps.job_output_directory(job),
                    self._deps.job_seed_name(job),
                ),
                derived_structure_ids=[],
                warnings=list(parsed.warnings),
            )
        )

        result = Result(
            calculation_run_id=run.id,
            result_type=job.calc_type,
            data=result_payload,
            output_files=output_files,
            derived_structure_ids=derived_structure_ids,
        )
        self._document.results[result.id] = result

        self._job_execution.complete_job_with_result(
            job,
            result=result,
            warnings=merged_warnings,
            convergence_achieved=parsed.geom_converged,
        )
        self._deps.request_dashboard_flush(
            failure_message="Completed job result was recorded, but autosave failed.",
        )
        self._deps.status_bar().showMessage(f"Completed local job {job.label}")

    def _on_local_job_failed(self, job_id: UUID, message: str) -> None:
        if self._document is None:
            return
        if self._job_file_cleanup.awaits_removal(job_id):
            # A removed row's job ends as the cancel the user asked for, then goes.
            self._record_cancel(job_id)
            return
        update = self._job_execution.fail_job(job_id, message)
        if update.job is None:
            return
        self._settle_removal(job_id)
        self._deps.request_dashboard_flush(
            failure_message="Failed job state was recorded, but autosave failed.",
        )
        self._deps.status_bar().showMessage(f"Local job failed: {update.job.label}")

    def _on_local_job_cancelled(self, job_id: UUID) -> None:
        job = self._record_cancel(job_id)
        if job is not None:
            self._deps.status_bar().showMessage(f"Cancelled local job {job.label}")

    def _record_cancel(
        self, job_id: UUID, *, scheduler_told: bool = True, remote_job_id: str | None = None
    ) -> Job | None:
        """End ``job_id`` as cancelled and save it; return the job, or ``None``.

        ``scheduler_told`` is False when the cancel never reached the job's
        scheduler, which the job then records so it is offered ``Check now``.
        """

        if self._document is None:
            return None
        update = self._job_execution.cancel_job(job_id, stamp=scheduler_told)
        if update.job is None:
            return None
        if not scheduler_told:
            self._job_execution.mark_cancel_not_sent(job_id, remote_job_id)
        # A removed row's job goes once its cancel is confirmed.
        self._settle_removal(job_id)
        self._deps.request_dashboard_flush(
            failure_message="Cancelled job state was recorded, but autosave failed.",
        )
        return update.job

    def _settle_removal(self, job_id: UUID, *, output_complete: bool = False) -> bool:
        """Delete a removed row's job once its cancel is confirmed; say whether it went."""

        settled = self._job_file_cleanup.settle_removal(job_id, output_complete=output_complete)
        if settled:
            self._settled_removals_here().add(job_id)
        return settled

    def _settled_removals_here(self) -> set[UUID]:
        """Return the settled removals of the open project, forgetting another project's."""

        if self._settled_in is not self._document:
            self._settled_in = self._document
            self._settled_removals = set()
        return self._settled_removals

    def _on_cluster_job_checked(self, job_id: UUID, evidence: JobEvidence) -> None:
        """Apply what a check saw of one cluster job."""

        if self._document is None:
            return
        update = self._job_execution.apply_evidence(job_id, evidence)
        job = update.job
        if job is None:
            return
        # A removed row's job goes once a check settles it as not running, or
        # finds its run's output complete (a read begun before its row went).
        settled = self._settle_removal(
            job_id,
            output_complete=evidence.output == OutputState.COMPLETE
            and about_this_submission(job, evidence),
        )
        if update.finished is not None:
            self._on_local_job_finished(job_id, update.finished.parsed, update.finished.artifacts)
            # Recording the result can fail the job instead; that path reports itself.
            if job.status == JobStatus.COMPLETED:
                self._deps.status_bar().showMessage(f"Completed cluster job {job.label}")
        if update.changed or update.stamped or settled:
            self._deps.request_dashboard_flush(
                failure_message="Cluster job state was recorded, but autosave failed.",
            )

    def _persist_settled_removal_on_close(self, job_id: UUID) -> None:
        """Delete a settled waiting removal's saved record when closing without saving."""

        if not self._cluster_runner.closing or self._document is None:
            return
        try:
            self._project_service.save_job_records(self._document, [job_id])
        except (OSError, ValueError):
            _LOG.warning("Could not remove settled job record while closing", exc_info=True)

    def _record_submission_before_closing_cancel(self, job_id: UUID) -> None:
        """Record an accepted batch's submission milestone before a closing cancel ends the job."""

        for batch_submitted in self._active_batch_submissions:
            if not any(job.id == job_id for job in batch_submitted):
                continue
            unrecorded = [
                job for job in batch_submitted if job.id not in self._recorded_batch_submission_ids
            ]
            if not unrecorded:
                return
            cluster_name = (
                unrecorded[0].execution_target
                or self._cluster_runner.connected_cluster_name
                or "cluster"
            )
            if self._job_execution.record_submission(unrecorded, cluster_name):
                self._deps.refresh_journal_view()
            self._recorded_batch_submission_ids.update(job.id for job in unrecorded)
            return

    def _on_cluster_job_cancelled(self, job_id: UUID) -> None:
        if self._cluster_runner.closing:
            self._record_submission_before_closing_cancel(job_id)
        job = self._record_cancel(job_id)
        if job is not None:
            self._deps.status_bar().showMessage(f"Cancelled cluster job {job.label}")

    def _on_closing_cancel_not_sent(self, job_id: object, remote_job_id: str) -> None:
        if isinstance(job_id, UUID):
            self._record_submission_before_closing_cancel(job_id)
            self._record_cancel(job_id, scheduler_told=False, remote_job_id=remote_job_id)

    def _on_cluster_connection_status_changed(self, connected: bool) -> None:
        if connected:
            name = self._cluster_runner.connected_cluster_name
            self._cluster_last_connected_name = name
            self._cluster_lost_names.discard((name or "").strip().casefold())
        else:
            # Polls are serial, so any poll requested before this has already reported.
            self._queue_refreshes_pending = 0
            self._deps.job_dashboard().clear_cluster_elapsed()
        self.sync_cluster_status_widgets()
        # Each row's action and stale marker depend on the connection, so the
        # table follows it at once instead of waiting for the next queue poll.
        if self._document is not None:
            self._deps.refresh_jobs_table()
            if connected and not self._cancel_offers_open:
                self._job_execution.check_cluster_jobs(skip_if_busy=True)

    def sync_cluster_status_widgets(self) -> None:
        """Show the cluster widgets only while the project has cluster jobs to follow."""

        status = cluster_status(
            self._document.jobs.values() if self._document is not None else (),
            connected_cluster=self._cluster_runner.connected_cluster_name,
            lost_clusters=self._cluster_lost_names,
        )
        self._cluster_connection_label.setText(status.connection_text)
        self._cluster_status_tone = status.tone
        self.refresh_cluster_connection_label_colour()
        self._cluster_refresh_button.setEnabled(status.can_poll)
        self._cluster_refresh_button.setToolTip(status.refresh_tooltip)
        for widget in (
            self._cluster_connection_label,
            self._cluster_queue_checked_label,
            self._cluster_refresh_button,
        ):
            widget.setVisible(status.visible)

    def refresh_cluster_connection_label_colour(self) -> None:
        palette = current_palette()
        colour = {
            ClusterConnectionTone.NEUTRAL: palette.text_muted,
            ClusterConnectionTone.CONNECTED: palette.success,
            ClusterConnectionTone.LOST: palette.danger,
        }[self._cluster_status_tone]
        # This runs on every dashboard flush; only an actual change re-styles.
        style = f"color: {colour};"
        if self._cluster_connection_label.styleSheet() != style:
            self._cluster_connection_label.setStyleSheet(style)

    def _on_cluster_queue_checked(self, checked_at) -> None:
        # A check in flight when another project opened reports the jobs of the
        # project it started in; it says nothing about the one now open.
        observed = getattr(checked_at, "job_ids", None)
        if (
            self._document is not None
            and observed
            and self._document.jobs.keys().isdisjoint(observed)
            # A pass whose jobs were all removed rows' jobs its answers settled is this one's.
            and self._settled_removals_here().isdisjoint(observed)
        ):
            return
        # Each job's evidence was applied before this arrives, and asked for
        # its own flush; this drains whatever is still pending.
        if self._deps.dashboard_flush_pending():
            self._deps.request_dashboard_flush(
                failure_message="Queue check was recorded, but autosave failed.",
            )
        stamp_source = getattr(checked_at, "checked_at", checked_at)
        # A pass over some jobs (Check now on one) changes their times alone.
        self._deps.job_dashboard().set_cluster_elapsed(
            getattr(checked_at, "elapsed_by_job_id", None),
            stamp_source,
            checked_job_ids=getattr(checked_at, "job_ids", None),
        )
        if hasattr(stamp_source, "strftime"):
            localized = stamp_source
            if getattr(stamp_source, "tzinfo", None) is not None and hasattr(
                stamp_source, "astimezone"
            ):
                try:
                    localized = stamp_source.astimezone()
                except Exception:
                    localized = stamp_source
            stamp = localized.strftime("%H:%M:%S")
        elif isinstance(stamp_source, str):
            stamp = stamp_source.strip() or "unknown"
        else:
            stamp = "unknown"
        self._cluster_queue_checked_label.setText(f"Queue last checked: {stamp}")
        # Only the refresh's own pass answers the button, not a check queued before it.
        if self._queue_refreshes_pending and getattr(checked_at, "refresh", False):
            self._queue_refreshes_pending -= 1
            checked = len(getattr(checked_at, "job_ids", ()))
            self._deps.status_bar().showMessage(
                f"Refreshed queue: checked {plural(checked, 'job')} at {stamp}"
            )
        # One line for everything this pass changed; it outranks the plain
        # "refreshed" line, which says less.
        summary = self._job_execution.take_check_summary(len(getattr(checked_at, "job_ids", ())))
        if summary:
            self._deps.status_bar().showMessage(summary)
        self._deps.job_dashboard().sync_runtime_timer()
        self._deps.job_dashboard().refresh_runtime_cells()

    def _on_cluster_poll_failed(self, message: str) -> None:
        # A failed poll is what closes a connection without being asked to, so
        # this is the drop the connection label reports (the runner signals the
        # disconnect first, which also happens on every deliberate reconnect).
        name = self._cluster_last_connected_name
        if name:
            self._cluster_lost_names.add(name.strip().casefold())
        self._queue_refreshes_pending = 0
        # The pass did not finish, so what it changed goes unsummarised.
        self._job_execution.take_check_summary(0)
        self.sync_cluster_status_widgets()
        self._deps.status_bar().showMessage(f"Failed to check queue on {name or 'the cluster'}")
        show_detailed_warning(
            self._parent(),
            "Queue polling failed",
            f"Could not check the queue on {name or 'the cluster'}.",
            (
                "Check VPN or network access.",
                "Check that the SSH host key is trusted and the sign-in details are right.",
                "Check the command paths in Setup > HPC clusters.",
            ),
            details=message,
        )

    def _on_cluster_cancels_failed(self, failures: list[tuple[UUID, str, str, str, str]]) -> None:
        """Say which cancels of one request the cluster did not make; the jobs stay active.

        When the connection was lost, the status bar shows it as lost before
        the warning opens, and the warning says that ``Cancel`` offers to
        reconnect. A cancel that found MuFinder connected to another cluster
        sent nothing; the warning says MuFinder is not connected to the job's
        cluster, and no cluster is shown as lost. While a cancel is offering
        a reconnect, its status message says this one too, once it is done.
        """

        jobs = self._document.jobs if self._document is not None else {}
        named: list[tuple[str, str, str]] = []
        cluster = ""
        reasons: set[str] = set()
        for job_id, remote_job_id, error, why, meant_for in failures:
            job = jobs.get(job_id)
            named.append((f"'{job.label}'" if job is not None else "a job", remote_job_id, error))
            # The cluster the cancel was meant for, even once its job left the project.
            cluster = cluster or meant_for.strip()
            reasons.add(why)
        # A lost connection says the most about what to do next, then another cluster.
        why = next(
            (
                reason
                for reason in (CANCEL_CONNECTION_LOST, CANCEL_NOT_CONNECTED)
                if reason in reasons
            ),
            CANCEL_REFUSED,
        )
        cluster = cluster or self._cluster_runner.connected_cluster_name or "the cluster"
        connected = (self._cluster_runner.connected_cluster_name or "").strip().casefold()
        if why == CANCEL_CONNECTION_LOST and cluster.casefold() != connected:
            self._cluster_lost_names.add(cluster.casefold())
            self.sync_cluster_status_widgets()
        message = f"Could not cancel {plural(len(failures), 'job')} on {cluster}"
        if why == CANCEL_CONNECTION_LOST:
            message += ": the connection was lost"
        elif why == CANCEL_NOT_CONNECTED:
            message += f": MuFinder is not connected to {cluster}"
        if self._cancel_offers_open:
            self._held_cancel_reports.append(message)
        else:
            self._deps.status_bar().showMessage(message)
        show_detailed_warning(
            self._parent(),
            "Cluster cancellation failed",
            *cancel_failures_warning(cluster, named, why=why),
        )

    def _on_abandoned_cluster_job_cancel_failed(
        self, job_id: object, remote_job_id: str, error: str
    ) -> None:
        job = self._document.jobs.get(job_id) if self._document is not None else None
        label = job.label if job is not None else "A cancelled job"
        if job is not None and self._job_execution.mark_cancel_not_sent(job.id, remote_job_id):
            self._deps.request_dashboard_flush(
                failure_message="Cancelled job state was recorded, but autosave failed.",
            )
        show_detailed_warning(
            self._parent(),
            "Cluster cancellation failed",
            f"{label} was submitted after the cluster stopped responding, and "
            f"cancelling scheduler job {remote_job_id} failed. Cancel it on the cluster.",
            details=error,
        )

    def _connect_to_cluster_with_trust(
        self, config: ClusterConfig, *, credentials: SSHCredentials
    ) -> None:
        trusted_endpoints: set[str] = set()
        while True:
            if self._cluster_runner.closing:
                # Nothing more is connected once the window is closing, also after a
                # credentials prompt or host-key question that the close outlasted.
                raise ConnectionError("The window closed before MuFinder could connect.")
            error = self.await_cluster_connect(config, credentials=credentials)
            if error is None:
                return
            if self._cluster_runner.closing:
                # Nothing more is asked once the window is closing.
                raise error
            if isinstance(error, SSHUnknownHostKeyError):
                if error.endpoint in trusted_endpoints:
                    raise error
                if not prompt_to_trust_host_key(self._parent(), config, error):
                    raise ConnectionError(
                        "Connection cancelled because the SSH host key was not trusted."
                    ) from error
                save_trusted_host_key(
                    self._settings,
                    config,
                    algorithm=error.algorithm,
                    key_base64=error.key_base64,
                    endpoint=error.endpoint,
                )
                trusted_endpoints.add(error.endpoint)
                continue
            raise error

    def _on_refresh_cluster_queue(self) -> None:
        try:
            if not self._connected_to_a_monitored_cluster():
                self._refresh_queue_for_active_dashboard_clusters()
                return
            self._request_queue_poll()
        except Exception as exc:  # noqa: BLE001
            self._queue_refreshes_pending = 0
            self._deps.status_bar().showMessage("Failed to refresh queue")
            show_detailed_warning(
                self._parent(),
                "Queue refresh failed",
                "Could not refresh the queue.",
                details=str(exc),
            )

    def _connected_to_a_monitored_cluster(self) -> bool:
        # A connection left over from another project would poll none of this
        # project's jobs, so it counts as not connected.
        if not self._cluster_runner.is_connected:
            return False
        connected = (self._cluster_runner.connected_cluster_name or "").strip().casefold()
        return connected in {name.casefold() for name in self._refreshable_cluster_targets()}

    def _request_queue_poll(self) -> None:
        # The refresh runs on the cluster worker, after any check already there;
        # its result reaches the status bar through queue_checked or poll_failed.
        self._queue_refreshes_pending += 1
        self._job_execution.refresh_cluster_jobs()

    def _refresh_queue_for_active_dashboard_clusters(self) -> None:
        target_clusters = self._refreshable_cluster_targets()
        if not target_clusters:
            return

        refreshed: list[str] = []
        failures: list[tuple[str, WarningText]] = []
        for target in target_clusters:
            name, failure = self._reconnect_to_cluster(target)
            if failure is not None:
                failures.append((name, failure))
                continue
            self._request_queue_poll()
            refreshed.append(name)

        if refreshed:
            self._deps.status_bar().showMessage(
                "Reconnected to " + ", ".join(sorted(set(refreshed)))
            )

        if failures:
            self._deps.status_bar().showMessage(
                "Failed to check queue on " + ", ".join(name for name, _failure in failures)
            )
            show_detailed_warning(
                self._parent(), "Queue refresh failed", *connection_failures_warning(failures)
            )

    def _reconnect_to_cluster(self, target: str) -> tuple[str, WarningText | None]:
        """Connect to cluster ``target`` as ``Refresh Queue`` does, asking for credentials if needed.

        Returns the cluster's configured name and ``None`` once connected, or
        the warning saying why it could not be. Once the window is closing it
        asks for no credentials or host key.
        """

        config = next(
            (
                config
                for config in load_cluster_configs(self._settings)
                if config.name.strip().casefold() == target.strip().casefold()
            ),
            None,
        )
        if config is None:
            return target, cluster_not_set_up_warning(target)
        try:
            self._connect_to_cluster_with_trust(config, credentials=SSHCredentials())
            return config.name, None
        except Exception as exc:  # noqa: BLE001
            auth_method = config.auth_method.strip().lower()
            # Ask only when a password or passphrase could change the outcome.
            needs_credentials = auth_method == "password" or (
                isinstance(exc, SSHAuthenticationError) and exc.secret_may_help
            )
            # Nothing more is asked once the window is closing.
            if not needs_credentials or self._cluster_runner.closing:
                return config.name, format_cluster_connection_error(config, exc)
        credentials = prompt_for_cluster_credentials(self._parent(), config)
        if credentials is None:
            if uses_stored_passwords(config):
                return config.name, WarningText(
                    f"Could not reconnect to {config.name}.",
                    (
                        f"Check the entries in {credential_store_for_display().name} before retrying.",
                    ),
                )
            return config.name, WarningText(
                f"No credentials were entered for {config.name}.",
                ("Enter them when prompted to reconnect.",),
            )
        try:
            self._connect_to_cluster_with_trust(config, credentials=credentials)
            return config.name, None
        except Exception as retry_exc:  # noqa: BLE001
            return config.name, format_cluster_connection_error(config, retry_exc)

    def _refreshable_cluster_targets(self) -> list[str]:
        # The clusters of active jobs and of ended jobs whose output may still be there.
        if self._document is None:
            return []
        return refreshable_cluster_names(self._document.jobs.values())

    def check_jobs(self, *, project_opened: bool = False) -> None:
        """Check every active job against what can be seen of it.

        Runs on project open (``project_opened``) and off a 60 s timer. A local
        job the runner holds no process for is completed from complete output,
        and stopped otherwise. On project open a local job stopped as
        ``interrupted`` is also completed when its folder now holds complete
        output from its run. Cluster jobs are asked about on the worker, unless
        an earlier check is still running there, or ``Cancel`` is offering to
        reconnect (the check would be queued ahead of its cancels); their
        evidence arrives later.
        """

        if self._document is None:
            return
        if not self._cancel_offers_open:
            self._job_execution.check_cluster_jobs(skip_if_busy=True)
        stopped = settled = 0
        local_updates = self._job_execution.check_local_jobs(include_interrupted=project_opened)
        for update in local_updates:
            if update.job is None:
                continue
            if update.finished is not None:
                self._on_local_job_finished(
                    update.job.id, update.finished.parsed, update.finished.artifacts
                )
            elif update.job.status == JobStatus.ENDED:
                # A removed row's job the runner no longer holds is not running: it goes.
                if self._settle_removal(update.job.id):
                    settled += 1
                else:
                    stopped += 1
        if stopped == 0 and settled == 0:
            return
        self._deps.request_dashboard_flush(
            failure_message="Local jobs with no process were stopped, but autosave failed."
        )
        if stopped == 0:
            return
        self._deps.status_bar().showMessage(
            f"{plural(stopped, 'local job was', 'local jobs were')} stopped: MuFinder has no "
            f"process for {'it' if stopped == 1 else 'them'}"
        )

    def retrieval_flags_for_job(self, job: Job) -> RetrievalFlags:
        """Return the retrieval flags and farm count both runners need for ``job``.

        Shared by local and cluster submission and by every cluster check,
        so every path collects the same
        optional outputs (``.den_fmt`` / ``-out.cell`` / ``.phonon`` / ``.ts``)
        under the same farmed names.
        """

        task_farming_enabled, num_farms = self._task_farming_for_job(job)
        return RetrievalFlags.for_calc_type(
            job.calc_type, task_farming_enabled=task_farming_enabled, num_farms=num_farms
        )

    @staticmethod
    def _cluster_retrieve_flags(job: Job) -> dict[str, bool]:
        """Return the per-calc-type ``retrieve_*`` flags for ``job`` as a mapping."""

        flags = RetrievalFlags.for_calc_type(job.calc_type)
        return {
            "retrieve_den_fmt": flags.retrieve_den_fmt,
            "retrieve_out_cell": flags.retrieve_out_cell,
            "retrieve_phonon": flags.retrieve_phonon,
            "retrieve_ts": flags.retrieve_ts,
            "retrieve_magres": flags.retrieve_magres,
        }

    def infer_remote_job_directory(self, job: Job) -> str:
        config = load_cluster_config(self._settings, job.execution_target.strip())
        if config is None:
            return ""

        working_directory = config.working_directory_for()
        if not working_directory:
            return ""

        try:
            return self._cluster_runner.remote_job_directory(
                working_directory=working_directory,
                seed_name=self._deps.job_seed_name(job),
            )
        except Exception:
            return ""
