"""Shared job execution lifecycle orchestration."""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from mufinder.domain.cluster import ClusterSubmissionConfig
from mufinder.domain.enums import EndReason, JobActivity, JobStatus
from mufinder.domain.models import CalculationRun, Job, Result, utc_now
from mufinder.services.cluster_runner import CheckTarget
from mufinder.services.failure_diagnosis import (
    FailureDiagnosis,
    diagnose_failure,
    failure_reason_label,
    find_failure_log_files,
)
from mufinder.castep_io.output_parser import CastepResult
from mufinder.services.job_artifacts import ParsedJobArtifacts, RetrievalFlags
from mufinder.services.job_evidence import local_job_evidence
from mufinder.services.job_file_cleanup import job_runs_and_results
from mufinder.services.job_findings import record_job_finding
from mufinder.services.job_monitoring import (
    NO_JOB_ID_MARKER,
    STOPPED_END_REASONS,
    SUBMISSION_CUT_OFF_NOTE,
    cluster_output_judged,
    is_cluster_job,
    job_is_imported,
    job_staleness,
    job_status_word,
    submission_cut_off_message,
)
from mufinder.services.job_paths import folder_seed_owners, job_path_bindings
from mufinder.services.job_reconcile import (
    Decision,
    JobEvidence,
    OutputState,
    SchedulerState,
    reconcile,
)
from mufinder.services.job_monitoring import (
    CANCEL_NOT_SENT_MESSAGE,
    CANCEL_NOT_SENT_SOURCE,
    RESULT_NOT_RECORDED_PREFIX,
    SUBMISSION_CUT_OFF_SOURCE,
    awaits_cluster_answer,
)
from mufinder.services.project_service import ProjectDocument, ProjectService
from mufinder.services.quantum_results import format_phonon_residual_force_failure
from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE

LOGGER = logging.getLogger(__name__)


def _reconcile_stopping_sites(document: ProjectDocument, jobs: Sequence[Job]) -> None:
    """Keep the stopping sites in step when a muon relaxation completes."""

    # Deferred: ``stopping_sites`` reaches this module through the project service.
    from mufinder.services.stopping_sites import reconcile_after_relaxation_change

    reconcile_after_relaxation_change(document, jobs)


def _release_and_reconcile_stopping_sites(document: ProjectDocument, jobs: Sequence[Job]) -> None:
    """Release restarted or continued muon relaxations from analyses and reconcile stopping sites."""

    # Deferred: ``analysis_workspaces`` reaches this module through the project service.
    from mufinder.services.analysis_workspaces import release_and_reconcile_relaxations

    release_and_reconcile_relaxations(document, jobs)


@dataclass(frozen=True, slots=True)
class SubmissionOutcome:
    """Summary of a batch submission request."""

    submitted_jobs: tuple[Job, ...] = ()
    missing_paths: tuple[str, ...] = ()
    failed_messages: tuple[str, ...] = ()
    journal_changed: bool = False

    @property
    def submitted_count(self) -> int:
        """Return the number of jobs accepted by a runner."""

        return len(self.submitted_jobs)


#: The monitor-metadata stamp of a local job that becomes queued or running.
_LOCAL_ACTIVITY_STAMPS: dict[JobActivity, tuple[str, str]] = {
    JobActivity.QUEUED: ("local_runner", "queued locally"),
    JobActivity.RUNNING: ("local_runner", "process started"),
}


#: Project ``ui_state`` key holding the cores per job of the last local run.
LOCAL_SUBMISSION_CORES_KEY = "local_submission_cores"


def remembered_local_cores(ui_state: Mapping[str, Any]) -> int | None:
    """Return the cores per job last used for a local run in this project.

    ``None`` when the project has not run anything locally yet, or the saved
    value is not a positive whole number.
    """

    value = ui_state.get(LOCAL_SUBMISSION_CORES_KEY)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value


def remember_local_cores(ui_state: dict[str, Any], num_cores: int) -> None:
    """Record ``num_cores`` as the cores per job the next local run offers."""

    ui_state[LOCAL_SUBMISSION_CORES_KEY] = max(1, int(num_cores))


#: Project ``ui_state`` key holding the settings of the last cluster submission.
LAST_CLUSTER_SUBMISSION_KEY = "last_cluster_submission_config"


def remembered_cluster_submission(
    ui_state: Mapping[str, Any], *, workflow_type: str | None = None
) -> ClusterSubmissionConfig | None:
    """Return the settings of the last cluster submission in this project.

    ``None`` when nothing was remembered or the entry names no cluster. A value
    that cannot be read falls back to its default. The remote working
    directory is kept only for the same ``workflow_type`` (or when either side
    names none); every other setting carries over between workflows.
    """

    payload = ui_state.get(LAST_CLUSTER_SUBMISSION_KEY, {})
    if not isinstance(payload, dict):
        return None

    cluster_name = str(payload.get("cluster_name", "")).strip()
    if not cluster_name:
        return None

    try:
        num_processes = max(1, int(payload.get("num_processes", 1)))
    except (TypeError, ValueError):
        num_processes = 1

    memory_raw = payload.get("memory_gb")
    memory_gb: float | None
    try:
        memory_gb = None if memory_raw in (None, "") else float(memory_raw)
    except (TypeError, ValueError):
        memory_gb = None

    mem_per_cpu_raw = payload.get("mem_per_cpu_gb")
    mem_per_cpu_gb: float | None
    try:
        mem_per_cpu_gb = None if mem_per_cpu_raw in (None, "") else float(mem_per_cpu_raw)
    except (TypeError, ValueError):
        mem_per_cpu_gb = None
    if mem_per_cpu_gb is not None and mem_per_cpu_gb <= 0:
        mem_per_cpu_gb = None

    # Saved before equal placement existed, or unreadable: the scheduler places.
    per_node_raw = payload.get("processes_per_node")
    try:
        processes_per_node = None if per_node_raw in (None, "") else int(per_node_raw)
    except (TypeError, ValueError):
        processes_per_node = None
    if processes_per_node is not None and processes_per_node < 1:
        processes_per_node = None

    persisted_workflow_type = str(payload.get("workflow_type", "")).strip()
    same_workflow = (
        not workflow_type or not persisted_workflow_type or workflow_type == persisted_workflow_type
    )

    return ClusterSubmissionConfig(
        cluster_name=cluster_name,
        working_directory=str(payload.get("working_directory", "")).strip()
        if same_workflow
        else "",
        username=str(payload.get("username", "")).strip(),
        num_processes=num_processes,
        walltime=str(payload.get("walltime", "")).strip(),
        queue_name=str(payload.get("queue_name", "")).strip(),
        memory_gb=memory_gb,
        mem_per_cpu_gb=mem_per_cpu_gb,
        comment=str(payload.get("comment", "")).strip(),
        processes_per_node=processes_per_node,
    )


def remember_cluster_submission(
    ui_state: dict[str, Any], config: ClusterSubmissionConfig, *, workflow_type: str
) -> None:
    """Record ``config`` as the settings the next cluster submission offers."""

    ui_state[LAST_CLUSTER_SUBMISSION_KEY] = {
        "cluster_name": config.cluster_name,
        "working_directory": config.working_directory,
        "username": config.username,
        "num_processes": int(config.num_processes),
        "walltime": config.walltime,
        "queue_name": str(getattr(config, "queue_name", "")),
        "memory_gb": getattr(config, "memory_gb", None),
        "mem_per_cpu_gb": getattr(config, "mem_per_cpu_gb", None),
        "comment": str(getattr(config, "comment", "")),
        "processes_per_node": getattr(config, "processes_per_node", None),
        "workflow_type": workflow_type,
    }


@dataclass(frozen=True, slots=True)
class ClusterJobSubmission:
    """Controller-owned inputs for submitting one remote job."""

    job: Job
    output_dir: Path
    seed_name: str
    remote_target: str | None
    execution_target: str
    num_processes: int
    walltime: str
    working_directory: str
    template_script_path: str
    cores_per_node: int
    memory_gb: float | None = None
    mem_per_cpu_gb: float | None = None
    queue_name: str = ""
    comment: str = ""
    #: Equal processes per node for addqueue; ``None`` leaves placement to the
    #: scheduler.
    processes_per_node: int | None = None
    castep_executable: str = ""
    #: The queue's job script template text; not blank, it wins over
    #: ``template_script_path``.
    template_script_text: str = ""
    allow_existing_remote_directory: bool = False
    retrieval: RetrievalFlags = RetrievalFlags()


#: ``ClusterJobSubmission`` fields that are document-side only and never reach
#: ``ClusterJobRunner.submit``.
_SUBMISSION_ONLY_FIELDS = frozenset({"job", "execution_target", "retrieval"})
#: ``ClusterJobSubmission`` fields whose ``ClusterJobRunner.submit`` keyword differs.
_SUBMIT_KEYWORD_BY_FIELD = {"output_dir": "local_job_dir", "remote_target": "remote_directory"}


def _cluster_submit_kwargs(request: ClusterJobSubmission) -> dict[str, Any]:
    """Return the ``ClusterJobRunner.submit`` keywords for ``request``.

    Every runner-facing field is copied under its submit keyword, and the
    retrieval flags are expanded into the keywords they travel as.
    """

    kwargs: dict[str, Any] = {"job_id": request.job.id}
    for field in fields(request):
        if field.name in _SUBMISSION_ONLY_FIELDS:
            continue
        kwargs[_SUBMIT_KEYWORD_BY_FIELD.get(field.name, field.name)] = getattr(request, field.name)
    kwargs.update(request.retrieval.as_kwargs())
    return kwargs


@dataclass(frozen=True, slots=True)
class ClusterJobSubmissionOutcome:
    """Result of submitting one remote job."""

    submitted_job: Job | None = None
    failed_message: str | None = None
    journal_changed: bool = False


@dataclass(frozen=True, slots=True)
class PreparedClusterSubmission:
    """Document-side state created before the remote SSH submit runs.

    Splitting submission into *prepare* (mutates the project document on the GUI
    thread), the SSH *submit* (runs on the cluster worker thread), and *finalize*
    (mutates the document again on the GUI thread) lets the blocking network work
    move off the GUI thread without touching project state from two threads.
    """

    job: Job
    run: CalculationRun
    submit_kwargs: dict[str, Any]


@dataclass(frozen=True, slots=True)
class FinishedOutput:
    """Complete CASTEP output found for a job whose result is still to be recorded.

    ``artifacts`` is ``None`` when the secondary outputs have not been parsed yet.
    """

    parsed: CastepResult
    artifacts: ParsedJobArtifacts | None = None


@dataclass(frozen=True, slots=True)
class LifecycleUpdate:
    """Result of a runner lifecycle notification or of applying evidence.

    ``finished`` is set when the evidence shows complete output: the job has
    not changed yet, and the caller records the result and completes it.
    """

    job: Job | None = None
    changed: bool = False
    journal_changed: bool = False
    finished: FinishedOutput | None = None
    #: Only the job's last-checked note changed.
    stamped: bool = False


@dataclass(frozen=True, slots=True)
class CancelPlan:
    """Where the cancel of each active job goes; see :meth:`JobExecutionController.plan_cancel`.

    ``local`` are local jobs, killed or dequeued by the local runner.
    ``on_cluster`` are the ``(job, scheduler job ID)`` pairs the connected
    cluster's scheduler is asked to cancel. ``needs_connection`` maps the name
    of each cluster that is set up but not connected (as the first of its jobs
    records it) to its jobs that have a scheduler job ID: connecting would
    let their scheduler be asked. ``project_only`` are the cluster jobs no
    scheduler can be asked about: no scheduler job ID, or a cluster that is
    not set up. ``when_submitted`` are the cluster jobs still being
    submitted: they have no scheduler job ID yet, so their cancel waits for
    it. Each job is in one of them; jobs not active are in none.
    """

    local: tuple[Job, ...]
    on_cluster: tuple[tuple[Job, str], ...]
    needs_connection: Mapping[str, tuple[Job, ...]]
    project_only: tuple[Job, ...]
    when_submitted: tuple[Job, ...]


class JobExecutionController:
    """Coordinate job/run state transitions around execution runners."""

    def __init__(
        self,
        *,
        document_getter: Callable[[], ProjectDocument | None],
        project_service: ProjectService,
        local_runner: Any,
        cluster_runner: Any,
        job_output_directory: Callable[[Job], Path | None],
        job_seed_name: Callable[[Job], str],
        active_run_by_job: dict[UUID, UUID] | None = None,
        retrieval_for_job: Callable[[Job], RetrievalFlags] | None = None,
        remote_directory_for_job: Callable[[Job], str] | None = None,
    ) -> None:
        self._document_getter = document_getter
        self._project_service = project_service
        self._local_runner = local_runner
        self._cluster_runner = cluster_runner
        self._job_output_directory = job_output_directory
        self._job_seed_name = job_seed_name
        self._active_run_by_job = active_run_by_job if active_run_by_job is not None else {}
        self._retrieval_for_job = retrieval_for_job
        self._remote_directory_for_job = remote_directory_for_job
        # Whether a job is a waiting removal: its row went while its cancel was
        # unconfirmed (``JobFileCleanup.awaits_removal``); see track_waiting_removals.
        self._awaits_removal: Callable[[UUID], bool] = lambda _job_id: False
        # The marker each active job's last check left, when it could not
        # confirm the job. Derived, never saved: the next check rebuilds it.
        self._markers: dict[UUID, str] = {}
        # Cluster jobs that evidence changed since the last check summary, in
        # the order they changed.
        self._changed_by_checks: dict[UUID, None] = {}
        self._seed_index_key: tuple[int, datetime, int, tuple[tuple[object, ...], ...]] | None = (
            None
        )
        self._jobs_by_seed: dict[str, list[UUID]] = {}

    def track_waiting_removals(self, awaits_removal: Callable[[UUID], bool]) -> None:
        """Read which jobs are waiting removals from ``awaits_removal``.

        A waiting removal is a removed row's job whose cancel is not confirmed
        yet (``JobFileCleanup.awaits_removal``): its checks ask the scheduler
        only and it is never completed (see :meth:`check_target` and
        :meth:`apply_evidence`).
        """

        self._awaits_removal = awaits_removal

    @property
    def active_run_by_job(self) -> dict[UUID, UUID]:
        """Mapping from active job IDs to the run currently receiving events."""

        return self._active_run_by_job

    def next_run_index(self, job_id: UUID) -> int:
        """Return the next persisted run index for a job."""

        document = self._document_getter()
        if document is None:
            return 1
        indices = [run.run_index for run in document.runs.values() if run.job_id == job_id]
        return max(indices, default=0) + 1

    def run_for_job(self, job_id: UUID) -> CalculationRun | None:
        """Return the active run for a job, falling back to the latest persisted run."""

        document = self._document_getter()
        if document is None:
            return None

        run_id = self._active_run_by_job.get(job_id)
        if run_id is not None:
            return document.runs.get(run_id)

        runs = [run for run in document.runs.values() if run.job_id == job_id]
        if not runs:
            return None
        return max(runs, key=lambda run: run.run_index)

    def ensure_run_for_job(
        self,
        job: Job,
        *,
        status: JobStatus = JobStatus.ACTIVE,
        started: bool = False,
    ) -> CalculationRun | None:
        """Return the active run for a job, creating a fallback run when needed."""

        document = self._document_getter()
        if document is None:
            return None

        run = self.run_for_job(job.id)
        if run is not None:
            return run

        run = CalculationRun(
            job_id=job.id,
            run_index=self.next_run_index(job.id),
            status=status,
            started_at=utc_now() if started else None,
        )
        document.runs[run.id] = run
        self._active_run_by_job[job.id] = run.id
        return run

    def submit_local_jobs(
        self,
        jobs: Sequence[Job],
        *,
        num_cores: int,
        max_concurrent: int,
        castep_executable: str,
        mpirun_path: str,
        eligible_statuses: set[JobStatus] | None = None,
        retrieval_for_job: Callable[[Job], RetrievalFlags] | None = None,
        task_farming_for_job: Callable[[Job], tuple[bool, int | None]] | None = None,
        retrieve_flags_for_job: Callable[[Job], Mapping[str, bool]] | None = None,
    ) -> SubmissionOutcome:
        """Submit eligible jobs to the local runner and create tracked runs.

        ``retrieval_for_job`` maps a job to its
        :class:`~mufinder.services.job_artifacts.RetrievalFlags`, mirroring the
        cluster path. The local runner uses them to find farmed outputs and to
        parse the secondary outputs once, on completion. Without it every job
        is submitted with default (all-off) flags.

        ``task_farming_for_job`` (``(enabled, num_farms)``) and
        ``retrieve_flags_for_job`` (a mapping of ``retrieve_*`` flags) are the
        compatibility form of ``retrieval_for_job``, used only when it is
        ``None``; see :doc:`/compatibility_policy`.
        """

        document = self._document_getter()
        if document is None:
            return SubmissionOutcome()

        allowed_statuses = eligible_statuses or {JobStatus.DEFINED}
        self._local_runner.max_concurrent = max(1, int(max_concurrent))
        submitted_jobs: list[Job] = []
        missing_paths: list[str] = []
        failed_messages: list[str] = []
        journal_changed = False

        for job in jobs:
            if job.status not in allowed_statuses:
                continue
            output_dir = self._job_output_directory(job)
            if output_dir is None:
                missing_paths.append(job.label)
                continue
            seed_name = self._job_seed_name(job)
            if retrieval_for_job is not None:
                retrieval = retrieval_for_job(job)
            else:
                retrieval = _legacy_retrieval_flags(
                    job, task_farming_for_job, retrieve_flags_for_job
                )

            try:
                job.execution_target = "local"
                self._project_service.submit_job(job)
            except ValueError:
                continue
            job.remote_job_id = None
            job.remote_directory = None
            self._seed_index_key = None
            job.num_processes = max(1, int(num_cores))
            self._create_active_run(document, job)

            try:
                self._local_runner.submit(
                    job_id=job.id,
                    job_dir=output_dir,
                    seed_name=seed_name,
                    castep_executable=castep_executable,
                    mpirun_path=mpirun_path,
                    num_cores=num_cores,
                    **retrieval.as_kwargs(),
                )
            except Exception as exc:  # noqa: BLE001
                failed_messages.append(f"- {job.label}: {exc}")
                self.fail_job(job.id, str(exc), reason=EndReason.SUBMISSION)
                journal_changed = True
                continue
            if job.status == JobStatus.ACTIVE:
                submitted_jobs.append(job)

        if submitted_jobs:
            self._project_service.record_job_submission(
                document,
                jobs=submitted_jobs,
                execution_target="local",
            )
            journal_changed = True

        return SubmissionOutcome(
            submitted_jobs=tuple(submitted_jobs),
            missing_paths=tuple(missing_paths),
            failed_messages=tuple(failed_messages),
            journal_changed=journal_changed,
        )

    def prepare_cluster_submission(
        self, request: ClusterJobSubmission
    ) -> PreparedClusterSubmission | None:
        """Mutate document state for one job and return its SSH submit arguments.

        Runs on the GUI thread. The returned ``submit_kwargs`` are passed to the
        cluster runner's ``submit`` on the worker thread; the document is not
        touched again until :meth:`finalize_cluster_submission` or
        :meth:`fail_cluster_submission`.

        A defined job is accepted, and an ended one, which the resubmit paths
        submit again.
        """

        document = self._document_getter()
        if document is None or request.job.status not in {JobStatus.DEFINED, JobStatus.ENDED}:
            return None

        job = request.job
        try:
            self._project_service.submit_job(job)
        except ValueError:
            return None
        job.num_processes = max(1, int(request.num_processes))
        job.execution_target = request.execution_target
        job.remote_directory = request.remote_target
        self._seed_index_key = None
        run = self._create_active_run(document, job)
        return PreparedClusterSubmission(
            job=job, run=run, submit_kwargs=_cluster_submit_kwargs(request)
        )

    def finalize_cluster_submission(
        self, prepared: PreparedClusterSubmission, remote_job_id: str
    ) -> ClusterJobSubmissionOutcome:
        """Record a successful remote submit. Runs on the GUI thread."""

        job = prepared.job
        run = prepared.run
        job.remote_job_id = remote_job_id
        if job.status == JobStatus.ACTIVE and job.activity == JobActivity.SUBMITTING:
            self._project_service.mark_job_active(
                job, JobActivity.QUEUED, remote_job_id=remote_job_id
            )
        run.status = job.status
        return ClusterJobSubmissionOutcome(submitted_job=job)

    def fail_cluster_submission(
        self, prepared: PreparedClusterSubmission, message: str
    ) -> ClusterJobSubmissionOutcome:
        """Record a failed remote submit. Runs on the GUI thread."""

        job = prepared.job
        try:
            self._project_service.end_job(job, EndReason.SUBMISSION, message)
        except ValueError:
            pass
        self._close_active_run(
            job, prepared.run, JobStatus.ENDED, "job_failed", error_message=message
        )
        return ClusterJobSubmissionOutcome(
            failed_message=f"- {job.label}: {message}",
            journal_changed=True,
        )

    def submit_cluster_job(self, request: ClusterJobSubmission) -> ClusterJobSubmissionOutcome:
        """Submit or resubmit one cluster job synchronously and update state.

        Convenience wrapper retained for non-GUI callers and tests; the GUI path
        drives :meth:`prepare_cluster_submission`/:meth:`finalize_cluster_submission`
        directly so the SSH submit can run on the cluster worker thread.
        """

        prepared = self.prepare_cluster_submission(request)
        if prepared is None:
            return ClusterJobSubmissionOutcome()

        try:
            remote_job_id = self._cluster_runner.submit(**prepared.submit_kwargs)
        except Exception as exc:  # noqa: BLE001
            return self.fail_cluster_submission(prepared, str(exc))
        return self.finalize_cluster_submission(prepared, remote_job_id)

    def record_submission(self, jobs: Sequence[Job], execution_target: str) -> bool:
        """Record one provenance event for a batch of submitted jobs."""

        document = self._document_getter()
        if document is None or not jobs:
            return False
        self._project_service.record_job_submission(
            document,
            jobs=jobs,
            execution_target=execution_target,
        )
        return True

    def mark_local_status_changed(self, job_id: UUID, status_value: str) -> LifecycleUpdate:
        """Apply local-runner queue notifications."""

        job = self._job_for_id(job_id)
        if job is None:
            return LifecycleUpdate()
        if status_value != JobActivity.QUEUED.value:
            return LifecycleUpdate(job=job)
        return self._set_activity(
            job,
            JobActivity.QUEUED,
            stamp=_LOCAL_ACTIVITY_STAMPS[JobActivity.QUEUED],
            only_from=JobActivity.SUBMITTING,
        )

    def mark_started(
        self,
        job_id: UUID,
        *,
        source: str | None = None,
        status_message: str | None = None,
    ) -> LifecycleUpdate:
        """Mark an active job as running, and stamp its active run's start.

        ``source``/``status_message`` override the monitor-metadata stamp.
        When both are ``None`` (the runner signal path), local jobs are stamped
        ``local_runner`` / ``"process started"``; cluster jobs are left
        unchanged because their monitor metadata is stamped from each check
        by :meth:`apply_evidence`.
        """

        job = self._job_for_id(job_id)
        if job is None:
            return LifecycleUpdate()
        stamp: tuple[str, str] | None = None
        if source is not None:
            stamp = (source, status_message or "process started")
        elif not is_cluster_job(job):
            stamp = ("local_runner", status_message or "process started")
        return self._set_activity(job, JobActivity.RUNNING, stamp=stamp, start_run=True)

    def complete_job_with_result(
        self,
        job: Job,
        *,
        result: Result,
        warnings: Sequence[str],
        convergence_achieved: bool | None,
        source: str | None = None,
        status_message: str | None = None,
    ) -> bool:
        """Complete a job after workflow-specific result materialization.

        ``source``/``status_message`` override the monitor-metadata stamp.
        When ``None`` (the shared local/cluster ``job_finished`` path), the
        stamp is inferred from the job's execution target: cluster jobs reach
        this method through output retrieval (``"retrieval"`` /
        ``"output retrieved and parsed"``), local jobs through the local
        runner (``"local_runner"`` / ``"process completed"``).
        """

        run = self.run_for_job(job.id)
        if run is None:
            run = self.ensure_run_for_job(job, started=True)
        if run is None:
            return False

        run.result_id = result.id
        run.status = JobStatus.COMPLETED
        if run.started_at is None:
            run.started_at = utc_now()
        run.completed_at = utc_now()
        run.warnings = list(warnings)
        run.convergence_achieved = convergence_achieved

        if job.status == JobStatus.ACTIVE:
            if job.activity in {JobActivity.SUBMITTING, JobActivity.QUEUED}:
                # A job that completes without being seen running still records a start.
                self._project_service.mark_job_active(job, JobActivity.RUNNING)
            self._project_service.complete_job(job)

        if is_cluster_job(job):
            resolved_source = source or "retrieval"
            resolved_message = status_message or "output retrieved and parsed"
        else:
            resolved_source = source or "local_runner"
            resolved_message = status_message or "process completed"
        self._stamp_monitor_metadata(job, source=resolved_source, message=resolved_message)

        self._active_run_by_job.pop(job.id, None)
        self._record_terminal_event("job_completed", job, result=result)
        document = self._document_getter()
        if document is not None:
            try:
                record_job_finding(document, job, result)
            except Exception:  # noqa: BLE001 - the job has completed; the Journal must not undo that
                LOGGER.exception("Could not record the finding of job %s", job.id)
            _reconcile_stopping_sites(document, (job,))
        return True

    def fail_job(
        self,
        job_id: UUID,
        message: str,
        *,
        source: str | None = None,
        status_message: str | None = None,
        reason: EndReason | None = None,
    ) -> LifecycleUpdate:
        """End an active job as failed and record a terminal provenance event.

        ``reason`` records a cause the caller already knows (a rejected
        submission). Otherwise the cause is diagnosed from ``message`` and the
        job's scheduler/CASTEP logs (see :meth:`diagnose_failure`), and is
        ``UNKNOWN`` when the logs do not show one.

        ``source``/``status_message`` override the monitor-metadata stamp.
        When ``None`` (the shared local/cluster ``job_failed`` path), the
        stamp is inferred from the job's execution target: cluster failures
        reach this method through output retrieval (``"retrieval"`` /
        ``"output retrieval failed"``), local failures through the local
        runner (``"local_runner"`` / ``"process failed"``). The short
        observation deliberately does not duplicate the full ``message``,
        which is persisted on ``job.error_message``.
        """

        job = self._job_for_id(job_id)
        if job is None:
            return LifecycleUpdate()

        diagnosis = (
            self.diagnose_failure(job, message)
            if (reason is None or job.calc_type == QUANTUM_PHONON_CALC_TYPE)
            else None
        )
        if job.calc_type == QUANTUM_PHONON_CALC_TYPE:
            diagnosed = format_phonon_residual_force_failure(message)
            if diagnosed is None and diagnosis is not None and diagnosis.evidence:
                diagnosed = format_phonon_residual_force_failure(diagnosis.evidence)
            if diagnosed is not None:
                message = diagnosed

        if job.status == JobStatus.ACTIVE:
            if reason is None:
                reason = (diagnosis.reason if diagnosis is not None else None) or EndReason.UNKNOWN
            self._project_service.end_job(job, reason, message)

        if is_cluster_job(job):
            resolved_source = source or "retrieval"
            resolved_message = status_message or "output retrieval failed"
        else:
            resolved_source = source or "local_runner"
            resolved_message = status_message or "process failed"
        self._stamp_monitor_metadata(job, source=resolved_source, message=resolved_message)

        run = self.run_for_job(job_id)
        if run is not None:
            run.warnings = [message]
        # A cause the logs show as a walltime kill reads "stopped", and is journalled so.
        event = "job_stopped" if job.end_reason in STOPPED_END_REASONS else "job_failed"
        self._close_active_run(
            job, run, JobStatus.ENDED, event, error_message=message, mark_started=True
        )
        return LifecycleUpdate(job=job, changed=True, journal_changed=True)

    def diagnose_failure(self, job: Job, message: str | None) -> FailureDiagnosis:
        """Classify why ``job`` failed from ``message`` and its output-directory logs.

        Logs older than the job's submission are ignored, so a continuation in
        a reused directory is not blamed on the previous run's errors.
        """

        output_dir = self._job_output_directory(job)
        log_files = (
            []
            if output_dir is None
            else find_failure_log_files(
                output_dir, [job.label, self._job_seed_name(job)], job.remote_job_id
            )
        )
        return diagnose_failure(message, log_files, not_before=job.submitted_at)

    def fail_unrecorded_finish(
        self, job_id: UUID, error: Exception, *, results_before: frozenset[UUID]
    ) -> LifecycleUpdate:
        """Fail a finished job whose result could not be recorded.

        A runner reports a finished job once and then lets go of it, so a job
        still active after ``error`` would have nothing left to end it. Such a
        job fails with the reason, the results added since ``results_before``
        are removed, and no run keeps pointing at one of them. A job that had
        already completed keeps its result and is left as it is.
        """

        document = self._document_getter()
        job = self._job_for_id(job_id)
        if document is None or job is None or job.status != JobStatus.ACTIVE:
            return LifecycleUpdate(job=job)
        removed = set(document.results) - results_before
        for result_id in removed:
            del document.results[result_id]
        for run in document.runs.values():
            if run.result_id in removed:
                run.result_id = None
        return self.fail_job(job_id, f"{RESULT_NOT_RECORDED_PREFIX}: {error}")

    def reset_ended_jobs(
        self, jobs: Sequence[Job], *, cleaned_job_ids: Collection[UUID] = ()
    ) -> tuple[UUID, ...]:
        """Return already-vetted ended ``jobs`` to ``defined`` and record each reset.

        The "start again" answer to running a job again: a workflow row's Run
        or the dashboard's ``Resubmit…`` calls it once the submission is
        accepted (see :meth:`continue_ended_jobs` for the other answer).
        Callers own the questions, the folder clean-up, the view refreshes, the
        autosave and the status-bar message; this only changes job state and
        records provenance. Imported jobs are never touched.

        ``cleaned_job_ids`` names jobs whose folders the caller already cleared
        (a submission that starts jobs again clears them once it is accepted);
        their reset milestones record the folder as cleaned. Returns the ids
        of the jobs reset.
        """

        document = self._document_getter()
        reset_jobs: list[Job] = []
        try:
            for job in jobs:
                if job_is_imported(job):
                    # Defensive: running an imported job again would relaunch a
                    # calculation MuFinder never ran.
                    continue
                try:
                    self._project_service.reset_failed_job(job)
                    self._seed_index_key = None
                except ValueError:
                    continue
                self._active_run_by_job.pop(job.id, None)
                reset_jobs.append(job)
                if document is not None:
                    self._project_service.record_job_reset(
                        document, job=job, cleaned_output_directory=job.id in cleaned_job_ids
                    )
        finally:
            if document is not None and reset_jobs:
                _release_and_reconcile_stopping_sites(document, reset_jobs)
        return tuple(job.id for job in reset_jobs)

    def reset_completed_jobs(
        self, jobs: Sequence[Job], *, cleaned_job_ids: Collection[UUID] = ()
    ) -> tuple[UUID, ...]:
        """Return completed ``jobs`` to ``defined``, removing their results, and record each reset.

        The start-again of a completed job whose row's parameters changed (an
        edited Quantum Corrections or Hyperfine Coupling row), called once its submission is
        accepted, like :meth:`reset_ended_jobs`. The results of the job's runs
        are removed from the project and the runs keep no link to them, so
        nothing shows the old result beside the new run; the runs stay as
        history. Callers own the question, the folder clean-up, the refreshes
        and the autosave. Imported jobs and jobs that have not completed are
        left alone. Returns the ids of the jobs reset.
        """

        document = self._document_getter()
        reset_jobs: list[Job] = []
        try:
            for job in jobs:
                if job.status != JobStatus.COMPLETED or job_is_imported(job):
                    continue
                if document is not None:
                    run_ids, removed = job_runs_and_results(document, job.id)
                    for result_id in removed:
                        document.results.pop(result_id, None)
                    for run_id in run_ids:
                        document.runs[run_id].result_id = None
                self._project_service.reset_completed_job(job)
                self._seed_index_key = None
                self._active_run_by_job.pop(job.id, None)
                reset_jobs.append(job)
                if document is not None:
                    self._project_service.record_job_reset(
                        document,
                        job=job,
                        cleaned_output_directory=job.id in cleaned_job_ids,
                        removed_result=True,
                    )
        finally:
            if document is not None and reset_jobs:
                _release_and_reconcile_stopping_sites(document, reset_jobs)
        return tuple(job.id for job in reset_jobs)

    def continue_ended_jobs(self, jobs: Sequence[Job]) -> tuple[UUID, ...]:
        """Return ended ``jobs`` to ``defined`` to continue from their previous run's files.

        The other answer to "run it again" beside :meth:`reset_ended_jobs`: each
        job keeps its folders, and its ``remote_directory``, so its next
        submission writes its rebuilt inputs into the same folder and CASTEP
        resumes from the checkpoint there
        (:meth:`~mufinder.services.project_service.ProjectService.prepare_job_continuation`).
        A continuation milestone is recorded for each. Imported jobs and jobs
        that have not ended are left alone. Returns the ids of the jobs
        continued.
        """

        document = self._document_getter()
        continued_jobs: list[Job] = []
        try:
            for job in jobs:
                if job.status != JobStatus.ENDED or job_is_imported(job):
                    continue
                self._project_service.prepare_job_continuation(job)
                self._seed_index_key = None
                self._active_run_by_job.pop(job.id, None)
                continued_jobs.append(job)
                if document is not None:
                    self._project_service.record_job_continuation(
                        document, job=job, remote_directory=job.remote_directory
                    )
        finally:
            if document is not None and continued_jobs:
                _release_and_reconcile_stopping_sites(document, continued_jobs)
        return tuple(job.id for job in continued_jobs)

    def note_submission_cut_off(self, job_id: UUID) -> LifecycleUpdate:
        """Record that closing MuFinder cut off ``job_id``'s submission.

        Whether the scheduler took the job is unknown, so its state, its
        remote folder and its missing scheduler job ID are left as they are,
        and the note says it may be running on its cluster. It goes in the
        monitor message, which the status tooltip shows, and for an ended job
        (one an abandoned batch already cancelled) in its message too, which
        a check of the job leaves alone.
        """

        job = self._job_for_id(job_id)
        if job is None:
            return LifecycleUpdate()
        message = submission_cut_off_message(job)
        job.last_status_source = SUBMISSION_CUT_OFF_SOURCE
        job.last_status_message = message
        if job.status == JobStatus.ENDED:
            job.error_message = message
        return LifecycleUpdate(job=job, changed=True)

    def cancel_job(
        self,
        job_id: UUID,
        *,
        source: str | None = None,
        status_message: str | None = None,
        stamp: bool = True,
    ) -> LifecycleUpdate:
        """End a defined or active job as cancelled and record a terminal provenance event.

        When ``stamp`` is true (the default), replaces any earlier monitor
        metadata with this cancellation's own stamp so a cancelled job does not
        keep a stale scheduler poll or runner message in its tooltip. Callers
        that already recorded a check's observation or that are about to stamp
        :meth:`mark_cancel_not_sent` pass ``stamp=False``.
        """

        job = self._job_for_id(job_id)
        if job is None:
            return LifecycleUpdate()

        was_defined = job.status == JobStatus.DEFINED
        had_remote_id = bool((job.remote_job_id or "").strip())
        if job.status in {JobStatus.DEFINED, JobStatus.ACTIVE}:
            self._project_service.end_job(job, EndReason.CANCELLED)

        if stamp:
            if is_cluster_job(job):
                resolved_source = source or "cancel"
                if was_defined:
                    default_message = "cancelled before submission"
                elif had_remote_id:
                    default_message = "cancelled on the cluster"
                else:
                    # An active job without a scheduler ID (such as an in-flight
                    # SUBMITTING job whose batch watchdog expired) may already
                    # have been accepted by the scheduler, so keep the stamp
                    # neutral rather than claiming it was never submitted.
                    default_message = "cancelled"
                resolved_message = status_message or default_message
            else:
                resolved_source = source or "local_runner"
                resolved_message = status_message or "process cancelled"
            self._stamp_monitor_metadata(job, source=resolved_source, message=resolved_message)

        self._markers.pop(job.id, None)
        self._close_active_run(job, self.run_for_job(job_id), JobStatus.ENDED, "job_cancelled")
        return LifecycleUpdate(job=job, changed=True, journal_changed=True)

    def mark_cancel_not_sent(self, job_id: UUID, remote_job_id: str | None = None) -> bool:
        """Record that cancelled cluster job ``job_id`` was never cancelled on its scheduler.

        Called when a cancel ended the job in the project only: its cluster was
        not connected, it had no scheduler job ID, or the scheduler cancel of a
        submission that answered too late failed. The job may still be queued
        or running there, so it is stamped with
        :data:`~mufinder.services.job_monitoring.CANCEL_NOT_SENT_SOURCE` and
        offered ``Check now`` until a check answers
        (:func:`~mufinder.services.job_monitoring.cancel_not_sent_to_cluster`).
        ``remote_job_id`` is the scheduler job ID of that late submission,
        recorded when the job holds none so a check can ask about it. The time
        of the last check is left as it is, since nothing was checked. Returns
        whether the job was stamped.
        """

        job = self._job_for_id(job_id)
        if (
            job is None
            or not is_cluster_job(job)
            or job.status != JobStatus.ENDED
            or job.end_reason != EndReason.CANCELLED
        ):
            return False
        if remote_job_id and not (job.remote_job_id or "").strip():
            job.remote_job_id = remote_job_id.strip()
        job.last_status_source = CANCEL_NOT_SENT_SOURCE
        job.last_status_message = CANCEL_NOT_SENT_MESSAGE
        return True

    @staticmethod
    def _stamp_monitor_metadata(job: Job, *, source: str, message: str) -> None:
        """Record when, from where, and with what observation a job was last seen.

        These are bookkeeping fields (not status transitions), so the
        controller mutates them directly per the state-authority contract.
        """

        job.last_checked_at = utc_now()
        job.last_status_source = source
        job.last_status_message = message

    def check_local_jobs(self, *, include_interrupted: bool = False) -> list[LifecycleUpdate]:
        """Reconcile every active local job with the local runner and its output folder.

        A local job the runner holds no process for has nothing left to report
        on it: complete output finishes it, and anything else stops it.
        ``include_interrupted`` (the check that opens a project) also reads the
        folder of every ended local job stopped as ``interrupted``, as
        ``Check now`` would: a CASTEP process that outlived MuFinder may have
        finished it since. Returns the updates that changed a job or found
        finished output.
        """

        document = self._document_getter()
        if document is None:
            return []
        checked = [
            job
            for job in document.jobs.values()
            if not is_cluster_job(job)
            and (
                job.status == JobStatus.ACTIVE
                or (
                    include_interrupted
                    and job.status == JobStatus.ENDED
                    and job.end_reason == EndReason.INTERRUPTED
                )
            )
        ]
        if not checked:
            return []
        pending_ids = self._local_runner.pending_job_ids()
        active_ids = self._local_runner.active_job_ids()
        now = utc_now()
        updates: list[LifecycleUpdate] = []
        owners = None
        for job in checked:
            directory = None
            if job.id not in pending_ids and job.id not in active_ids:
                if owners is None:
                    owners = self._output_owners(document)
                if job.id in owners:
                    directory = self._job_output_directory(job)
            evidence = local_job_evidence(
                job,
                pending_ids=pending_ids,
                active_ids=active_ids,
                output_dir=directory,
                seed_name=self._job_seed_name(job),
                now=now,
                on_request=job.status == JobStatus.ENDED,
            )
            update = self._apply_evidence(job, evidence)
            if update.changed or update.finished is not None:
                updates.append(update)
        return updates

    def apply_evidence(self, job_id: UUID, evidence: JobEvidence) -> LifecycleUpdate:
        """Apply the state :func:`~mufinder.services.job_reconcile.reconcile` gives ``evidence``.

        Every transition goes through the ``ProjectService`` primitives, with
        the job's run, journal and monitor stamps kept in step. Complete output
        is returned as ``finished`` instead of completing the job, because the
        caller builds the result first. Evidence about a cluster job is told
        here whether the job is still being submitted, which only this side
        knows.
        """

        job = self._job_for_id(job_id)
        if job is None:
            return LifecycleUpdate()
        if evidence.output != OutputState.NOT_LOOKED and not self._awaits_removal(job_id):
            if not self._owns_returned_output(job, evidence.checked_at):
                if is_cluster_job(job):
                    return LifecycleUpdate(job=job)
                evidence = replace(evidence, output=OutputState.ABSENT, parsed=None, artifacts=None)
        return self._apply_evidence(job, evidence)

    def _apply_evidence(self, job: Job, evidence: JobEvidence) -> LifecycleUpdate:
        """Apply evidence whose output has already passed the ownership check."""

        job_id = job.id
        cluster = is_cluster_job(job)
        if cluster:
            evidence = replace(evidence, submitting=self._is_submitting(job_id))
        decision = reconcile(job, evidence)
        if decision is None:
            return LifecycleUpdate(job=job)
        if self._awaits_removal(job_id):
            decision = _waiting_removal_decision(job, evidence, decision)
        stamped = cluster and self._note_check(job, evidence, decision)
        if (decision.status, decision.activity) == (job.status, job.activity):
            return LifecycleUpdate(job=job, stamped=stamped)
        update = self._apply_decision(job, evidence, decision)
        if cluster and (update.changed or update.finished is not None):
            self._changed_by_checks[job.id] = None
        if update.changed or update.finished is not None:
            return update
        return replace(update, stamped=stamped)

    def take_check_summary(self, checked: int) -> str:
        """Return one status-bar line for what cluster checks changed, and start afresh.

        ``checked`` is how many jobs the pass that just ended looked at. The
        line covers every cluster job that evidence has changed since the last
        call, described by the state it is in now: one job is named, several
        are counted by outcome. Empty when nothing changed.
        """

        document = self._document_getter()
        changed, self._changed_by_checks = list(self._changed_by_checks), {}
        if document is None:
            return ""
        outcomes = [
            (job, outcome)
            for job in (document.jobs.get(job_id) for job_id in changed)
            if job is not None and (outcome := _check_outcome(job))
        ]
        if not outcomes:
            return ""
        if len(outcomes) == 1:
            job, outcome = outcomes[0]
            if job.status == JobStatus.COMPLETED:
                return f"Completed cluster job {job.label}"
            return f"Cluster job {outcome}: {job.label}"
        counts: dict[str, int] = {}
        for _job, outcome in outcomes:
            counts[outcome] = counts.get(outcome, 0) + 1
        looked_at = max(checked, len(outcomes))
        parts = ", ".join(f"{count} {outcome}" for outcome, count in counts.items())
        return f"Checked {looked_at} cluster jobs: {parts}"

    def _apply_decision(
        self, job: Job, evidence: JobEvidence, decision: Decision
    ) -> LifecycleUpdate:
        """Move ``job`` to ``decision.status`` and activity, which differ from its own."""

        target = decision.status
        ended = job.status == JobStatus.ENDED
        cluster = is_cluster_job(job)
        source = _evidence_source(evidence) if cluster else "reconciliation"
        if target == JobStatus.COMPLETED:
            if evidence.parsed is None:
                return LifecycleUpdate(job=job)
            if ended and not self._reactivate(job, JobActivity.RETRIEVING):
                return LifecycleUpdate(job=job)
            return LifecycleUpdate(
                job=job,
                changed=ended,
                finished=FinishedOutput(evidence.parsed, evidence.artifacts),
            )
        if target == JobStatus.ACTIVE and decision.activity is not None:
            if ended:
                return LifecycleUpdate(job=job, changed=self._reactivate(job, decision.activity))
            activity = decision.activity
            local_queue = activity == JobActivity.QUEUED and not cluster
            return self._set_activity(
                job,
                activity,
                stamp=None if cluster else _LOCAL_ACTIVITY_STAMPS.get(activity),
                only_from=JobActivity.SUBMITTING if local_queue else None,
                start_run=activity == JobActivity.RUNNING,
            )
        if target == JobStatus.ENDED:
            if decision.end_reason == EndReason.CANCELLED:
                return self.cancel_job(job.id, stamp=False)
            if decision.end_reason in STOPPED_END_REASONS:
                return self._stop_job(job, decision, source=source, mark_started=not cluster)
            return self.fail_job(
                job.id,
                decision.message or "",
                source=source,
                status_message=decision.observation or None,
                reason=decision.end_reason,
            )
        return LifecycleUpdate(job=job)

    def _note_check(self, job: Job, evidence: JobEvidence, decision: Decision) -> bool:
        """Record what a check of cluster ``job`` saw; return whether its note changed."""

        if decision.marker:
            self._markers[job.id] = decision.marker
        else:
            self._markers.pop(job.id, None)
        if evidence.scheduler in {None, SchedulerState.UNAVAILABLE}:
            return False
        message = decision.observation or decision.marker
        awaiting = awaits_cluster_answer(job)
        answered = _answers_awaited_check(evidence) and not (
            # A removed row's job is deleted once answered: listed nowhere is no
            # answer for it, since a failed accounting lookup reads the same.
            evidence.scheduler == SchedulerState.NOT_LISTED and self._awaits_removal(job.id)
        )
        if not message and awaiting and answered:
            # The scheduler's answer settles the question even when the
            # decision has nothing more to say.
            message = f"scheduler reports {evidence.scheduler_detail or evidence.scheduler}"
        if not message:
            return False
        job.last_checked_at = evidence.checked_at
        if awaiting and not answered:
            # The job may still be on the cluster and this check could not
            # say: the stamp, and with it Check now, stays.
            return True
        if decision.marker == NO_JOB_ID_MARKER and (job.last_status_message or "").startswith(
            SUBMISSION_CUT_OFF_NOTE
        ):
            # A check with no scheduler job ID learns nothing new; the note
            # saying why the ID is missing stays.
            return True
        job.last_status_source = _evidence_source(evidence)
        job.last_status_message = message
        return True

    def _is_submitting(self, job_id: UUID) -> bool:
        return bool(self._cluster_runner.is_submitting(job_id))

    def _set_activity(
        self,
        job: Job,
        activity: JobActivity,
        *,
        stamp: tuple[str, str] | None = None,
        only_from: JobActivity | None = None,
        start_run: bool = False,
    ) -> LifecycleUpdate:
        """Set ``job``'s activity, the one route every activity change takes.

        ``stamp`` is the ``(source, message)`` written to the job's monitor
        metadata. With ``only_from``, only a job doing that moves. A job that
        is not active keeps its state and nothing changes, except with
        ``start_run``: then (a process reported it started) the stamp is still
        written and the run's start is stamped if it has none.
        """

        active = job.status == JobStatus.ACTIVE
        if not start_run and (not active or (only_from is not None and job.activity != only_from)):
            return LifecycleUpdate(job=job)
        if active:
            self._project_service.mark_job_active(job, activity)
        if stamp is not None:
            self._stamp_monitor_metadata(job, source=stamp[0], message=stamp[1])
        if start_run:
            run = self.run_for_job(job.id)
            if run is not None and run.started_at is None:
                run.started_at = utc_now()
        return LifecycleUpdate(job=job, changed=True)

    def _reactivate(self, job: Job, activity: JobActivity) -> bool:
        """Make an ended job active as ``activity`` under a fresh run; say whether it happened.

        The ended run keeps its outcome: whatever follows is recorded on the
        new run, never over the old one.
        """

        document = self._document_getter()
        if document is None:
            return False
        try:
            self._project_service.mark_job_active(job, activity)
        except ValueError:
            return False
        run = self._create_active_run(document, job)
        if activity == JobActivity.RUNNING:
            run.started_at = utc_now()
        return True

    def _stop_job(
        self, job: Job, decision: Decision, *, source: str, mark_started: bool
    ) -> LifecycleUpdate:
        """Stop ``job`` as ``decision`` says, closing its run and recording the stop."""

        message = decision.message or ""
        try:
            self._project_service.end_job(job, decision.end_reason or EndReason.UNKNOWN, message)
        except ValueError:
            return LifecycleUpdate(job=job)

        self._stamp_monitor_metadata(job, source=source, message=decision.observation or message)
        run = self.run_for_job(job.id)
        if run is not None and run.status != JobStatus.ACTIVE:
            # The job's latest run already ended; it is not this run to close.
            run = None
        self._close_active_run(
            job,
            run,
            JobStatus.ENDED,
            "job_stopped",
            error_message=message,
            mark_started=mark_started,
        )
        return LifecycleUpdate(job=job, changed=True, journal_changed=True)

    # ------------------------------------------------------------------
    # Cluster checks
    # ------------------------------------------------------------------
    def _owns_returned_output(self, job: Job, checked_at: datetime) -> bool:
        """Recheck the current folders and submission times of jobs sharing this seed.

        All replies to one queue command share a timestamp. Index their possible
        competitors once, rebuilding on project or batch changes, additions,
        removals and seed changes. Never cache the ownership decision itself.
        """

        document = self._document_getter()
        if document is None:
            return False
        key = (id(document), checked_at, len(document.jobs), job_path_bindings(document))
        if key != self._seed_index_key:
            by_seed: dict[str, list[UUID]] = {}
            for candidate in document.jobs.values():
                by_seed.setdefault(self._job_seed_name(candidate), []).append(candidate.id)
            self._jobs_by_seed = by_seed
            # A definition can remap its seeds in place between replies.
            self._seed_index_key = deepcopy(key)
        ids = self._jobs_by_seed.get(self._job_seed_name(job), ())
        candidates = (document.jobs[peer] for peer in ids if peer in document.jobs)
        owners = folder_seed_owners(candidates, self._job_output_directory, self._job_seed_name)
        return job.id in owners.values()

    def _output_owners(self, document: ProjectDocument) -> set[UUID]:
        """Resolve folder ownership once for a synchronous batch."""

        owners = folder_seed_owners(
            document.jobs.values(), self._job_output_directory, self._job_seed_name
        )
        return {owner for owner in owners.values() if owner is not None}

    def check_target(
        self,
        job: Job,
        *,
        on_request: bool = False,
        read_output: bool = True,
        output_owners: set[UUID] | None = None,
    ) -> CheckTarget | None:
        """Return where to look for cluster ``job``, or ``None`` when there is nowhere.

        A job needs a remote folder, which a job with a scheduler job ID but no
        recorded folder gets from its cluster profile. An active job needs a
        local output folder too. ``read_output`` is ``False`` for a job whose
        folder the check must not read, and always for a job with no local
        output folder and for a waiting removal, whose row and folder are gone:
        only the scheduler is asked about them. A job awaiting a check's answer
        with no local folder (a removed row's job kept since, bound to no row)
        can still be asked about, so a check can settle a cancel its scheduler
        was not told about.
        """

        if not is_cluster_job(job):
            return None
        remote_job_id = (job.remote_job_id or "").strip()
        remote_dir = (job.remote_directory or "").strip()
        if remote_job_id and not remote_dir and self._remote_directory_for_job is not None:
            remote_dir = self._remote_directory_for_job(job).strip()
            if remote_dir:
                job.remote_directory = remote_dir
                self._seed_index_key = None
        if not remote_dir:
            return None
        output_dir = self._job_output_directory(job)
        waiting = self._awaits_removal(job.id)
        if output_dir is None and not waiting and not awaits_cluster_answer(job):
            return None
        if output_owners is None:
            document = self._document_getter()
            output_owners = self._output_owners(document) if document is not None else set()
        return CheckTarget(
            job_id=job.id,
            remote_job_id=remote_job_id,
            remote_dir=remote_dir,
            seed_name=self._job_seed_name(job),
            local_output_dir=output_dir,
            cluster_name=job.execution_target.strip(),
            retrieval=(
                self._retrieval_for_job(job)
                if self._retrieval_for_job is not None
                else RetrievalFlags()
            ),
            on_request=on_request,
            read_output=read_output
            and output_dir is not None
            and not waiting
            and job.id in output_owners,
        )

    def check_targets_for(self, job_ids: Sequence[UUID]) -> list[CheckTarget]:
        """Return the check targets of the jobs in ``job_ids`` that have one."""

        document = self._document_getter()
        if document is None:
            return []
        jobs = (document.jobs.get(job_id) for job_id in job_ids)
        owners = self._output_owners(document)
        targets = (self.check_target(job, output_owners=owners) for job in jobs if job is not None)
        return [target for target in targets if target is not None]

    def read_cluster_progress(self, job_ids: Sequence[UUID]) -> list[UUID]:
        """Ask the cluster worker for jobs' geometry progress; return the jobs it cannot ask about.

        A job with nowhere to look (no remote folder, no local output folder
        and no :meth:`check_target` without one, or no longer in the project)
        gets no answer from the worker, so the caller must not wait for one.
        """

        targets = self.check_targets_for(job_ids)
        if targets:
            self._cluster_runner.read_geometry_progress(targets)
        asked = {target.job_id for target in targets}
        return [job_id for job_id in job_ids if job_id not in asked]

    def check_cluster_jobs(
        self,
        job_ids: Sequence[UUID] | None = None,
        *,
        on_request: bool = False,
        skip_if_busy: bool = False,
    ) -> int:
        """Ask the connected cluster about this project's jobs; return how many.

        Without ``job_ids`` every active job on the connected cluster is
        looked at. With them, only those jobs, and ``on_request`` also allows
        ended ones. A job still being submitted is left out: the scheduler has
        not answered for it yet. A job with no scheduler job ID is left out
        unless the user asked: there is no one to ask about it, and its folder
        is looked at only on request. Nothing is asked while no cluster is
        connected. ``skip_if_busy`` drops the request while an earlier check is
        still running, which is what the once-a-minute check wants. The answers
        arrive as evidence for :meth:`apply_evidence`.
        """

        document = self._document_getter()
        if document is None or not self._cluster_runner.is_connected:
            return 0
        wanted = None if job_ids is None else set(job_ids)
        statuses = (
            {JobStatus.ACTIVE, JobStatus.ENDED}
            if on_request and wanted is not None
            else {JobStatus.ACTIVE}
        )
        targets: list[CheckTarget] = []
        owners = None
        for job in document.jobs.values():
            if wanted is not None and job.id not in wanted:
                continue
            if job.status not in statuses or not self._connected_to_cluster_of(job):
                continue
            if self._is_submitting(job.id):
                continue
            if owners is None:
                owners = self._output_owners(document)
            target = self.check_target(job, on_request=on_request, output_owners=owners)
            if target is not None and (on_request or target.remote_job_id):
                targets.append(target)
        if targets or wanted is None:
            self._cluster_runner.check_jobs(targets, skip_if_busy=skip_if_busy)
        return len(targets)

    def refresh_cluster_jobs(self) -> int:
        """Check every job on the connected cluster as the user asked; return how many.

        This is the status bar's ``Refresh Queue``: ``Check now`` for every
        active job (one with no scheduler job ID included) and every ended job
        ``Check now`` can look at, dismissed or not. The pass is never dropped
        while an earlier check runs; it runs after it. An ended job whose output
        was already read to a verdict (:func:`cluster_output_judged`) is asked
        about in the pass's queue call without its folder being read again, and
        is left out when it has no scheduler job ID. An ended job whose last
        submission was rejected is left out: it never reached the scheduler, so
        anything under its ID or in its folder belongs to an earlier run.
        """

        document = self._document_getter()
        if document is None or not self._cluster_runner.is_connected:
            return 0
        targets: list[CheckTarget] = []
        owners = None
        for job in document.jobs.values():
            if not self._connected_to_cluster_of(job) or self._is_submitting(job.id):
                continue
            read_output = True
            if job.status == JobStatus.ENDED:
                if not self.can_check_now(job) or job.end_reason == EndReason.SUBMISSION:
                    continue
                read_output = not cluster_output_judged(job)
                if not read_output and not (job.remote_job_id or "").strip():
                    continue
            elif job.status != JobStatus.ACTIVE:
                continue
            if owners is None:
                owners = self._output_owners(document)
            target = self.check_target(
                job, on_request=True, read_output=read_output, output_owners=owners
            )
            if target is not None:
                targets.append(target)
        self._cluster_runner.check_jobs(targets, refresh=True)
        return len(targets)

    def can_cancel_on_cluster(self, job: Job) -> bool:
        """Return whether cancelling ``job`` can be put to its cluster.

        The scheduler is asked only about a job with a scheduler job ID on the
        connected cluster.
        """

        return bool((job.remote_job_id or "").strip()) and self._connected_to_cluster_of(job)

    def plan_cancel(self, jobs: Sequence[Job], clusters_set_up: Collection[str]) -> CancelPlan:
        """Say where the cancel of each of ``jobs`` that is active goes.

        A local job goes to the local runner, a cluster job still being
        submitted waits for its scheduler job ID, and a cluster job the
        connected cluster can be asked about (:meth:`can_cancel_on_cluster`)
        goes to its scheduler. A cluster job with a scheduler job ID whose
        cluster is not connected but is one of ``clusters_set_up`` (names, compared without
        case) needs a connection first; any other cluster job can be cancelled
        in the project only. Jobs keep their order, and a job given twice is
        planned once.
        """

        set_up = {name.strip().casefold() for name in clusters_set_up}
        local: list[Job] = []
        on_cluster: list[tuple[Job, str]] = []
        needs_connection: dict[str, list[Job]] = {}
        names: dict[str, str] = {}
        project_only: list[Job] = []
        when_submitted: list[Job] = []
        for job in {job.id: job for job in jobs}.values():
            if job.status != JobStatus.ACTIVE:
                continue
            if job.execution_target == "local":
                local.append(job)
            elif self._is_submitting(job.id):
                when_submitted.append(job)
            elif self.can_cancel_on_cluster(job):
                on_cluster.append((job, (job.remote_job_id or "").strip()))
            elif (job.remote_job_id or "").strip() and (
                target := job.execution_target.strip()
            ).casefold() in set_up:
                name = names.setdefault(target.casefold(), target)
                needs_connection.setdefault(name, []).append(job)
            else:
                project_only.append(job)
        return CancelPlan(
            tuple(local),
            tuple(on_cluster),
            {name: tuple(group) for name, group in needs_connection.items()},
            tuple(project_only),
            tuple(when_submitted),
        )

    def can_check_now(self, job: Job) -> bool:
        """Return whether ``Check now`` has somewhere to look for ``job``.

        A cluster job that is active or ended needs a remote folder and a
        connection to its cluster. A local job qualifies once it has ended:
        while it is active the local runner reports on it.
        """

        if is_cluster_job(job):
            return (
                job.status in {JobStatus.ACTIVE, JobStatus.ENDED}
                and bool((job.remote_directory or "").strip())
                and self._connected_to_cluster_of(job)
                and not self._is_submitting(job.id)
            )
        return job.status == JobStatus.ENDED and self._job_output_directory(job) is not None

    def check_now_waits_for_connection(self, job_ids: Sequence[UUID]) -> dict[str, list[UUID]]:
        """Return the cluster jobs ``Check now`` can look at once their cluster is connected.

        They are the active (not currently submitting) or ended cluster jobs in
        ``job_ids`` with a remote folder whose cluster is not the connected
        one, grouped by cluster name (as the job records it, first seen first).
        """

        document = self._document_getter()
        if document is None:
            return {}
        waiting: dict[str, list[UUID]] = {}
        names: dict[str, str] = {}
        for job_id in dict.fromkeys(job_ids):
            job = document.jobs.get(job_id)
            if (
                job is None
                or not is_cluster_job(job)
                or job.status not in {JobStatus.ACTIVE, JobStatus.ENDED}
                or self._is_submitting(job.id)
                or not (job.remote_directory or "").strip()
                or self._connected_to_cluster_of(job)
            ):
                continue
            target = job.execution_target.strip()
            name = names.setdefault(target.casefold(), target)
            waiting.setdefault(name, []).append(job_id)
        return waiting

    def check_now(self, job_ids: Sequence[UUID]) -> tuple[list[LifecycleUpdate], int]:
        """Check the jobs in ``job_ids`` because the user asked.

        Local jobs are decided at once from their output folder and returned as
        updates. Cluster jobs are asked about on the worker; the count of those
        is returned and their evidence follows.
        """

        document = self._document_getter()
        if document is None:
            return [], 0
        updates: list[LifecycleUpdate] = []
        cluster_ids: list[UUID] = []
        owners = None
        now = utc_now()
        for job_id in dict.fromkeys(job_ids):
            job = document.jobs.get(job_id)
            if job is None or not self.can_check_now(job):
                continue
            if is_cluster_job(job):
                cluster_ids.append(job_id)
                continue
            if owners is None:
                owners = self._output_owners(document)
            evidence = local_job_evidence(
                job,
                pending_ids=(),
                active_ids=(),
                output_dir=self._job_output_directory(job) if job_id in owners else None,
                seed_name=self._job_seed_name(job),
                now=now,
                on_request=True,
            )
            updates.append(self._apply_evidence(job, evidence))
        requested = self.check_cluster_jobs(cluster_ids, on_request=True) if cluster_ids else 0
        return updates, requested

    def staleness(self, job: Job, *, now: Any) -> str | None:
        """Return why ``job``'s displayed status may be out of date, or ``None``."""

        return job_staleness(
            job,
            now=now,
            cluster_connected=self._connected_to_cluster_of(job),
            marker=self._markers.get(job.id),
            submitting=self._is_submitting(job.id),
        )

    def _connected_to_cluster_of(self, job: Job) -> bool:
        if not is_cluster_job(job) or not self._cluster_runner.is_connected:
            return False
        connected = (self._cluster_runner.connected_cluster_name or "").strip().casefold()
        return connected == job.execution_target.strip().casefold()

    def _close_active_run(
        self,
        job: Job,
        run: CalculationRun | None,
        status: JobStatus,
        event: str,
        *,
        error_message: str | None = None,
        mark_started: bool = False,
    ) -> None:
        """Finish ``run`` as ``status``, release the job's active run, and journal ``event``.

        ``mark_started`` also stamps a run that never started with the same
        completion time, so a run that failed or was stopped before its process
        began still records a start.
        """

        if run is not None:
            completed_at = utc_now()
            if mark_started and run.started_at is None:
                run.started_at = completed_at
            run.completed_at = completed_at
            run.status = status
        self._active_run_by_job.pop(job.id, None)
        self._record_terminal_event(event, job, error_message=error_message)

    def _create_active_run(self, document: ProjectDocument, job: Job) -> CalculationRun:
        run = CalculationRun(
            job_id=job.id,
            run_index=self.next_run_index(job.id),
            status=JobStatus.ACTIVE,
        )
        document.runs[run.id] = run
        self._active_run_by_job[job.id] = run.id
        return run

    def _job_for_id(self, job_id: UUID) -> Job | None:
        document = self._document_getter()
        if document is None:
            return None
        return document.jobs.get(job_id)

    def _record_terminal_event(
        self,
        action: str,
        job: Job,
        *,
        result: Result | None = None,
        error_message: str | None = None,
    ) -> None:
        document = self._document_getter()
        if document is None:
            return
        self._project_service.record_job_terminal_event(
            document,
            action=action,
            job=job,
            result=result,
            error_message=error_message,
        )


def _evidence_source(evidence: JobEvidence) -> str:
    """Return the monitor source of cluster ``evidence``: the queue, or the output folder."""

    return "scheduler_poll" if evidence.output == OutputState.NOT_LOOKED else "retrieval"


#: Scheduler states that show a waiting removal is no longer queued or running.
#: ``not_listed`` is not one: a failed accounting lookup reads the same (rule 1).
_NOT_RUNNING_SCHEDULER_STATES = frozenset(
    {
        SchedulerState.CANCELLED,
        SchedulerState.COMPLETED,
        SchedulerState.TIMED_OUT,
        SchedulerState.FAILED,
    }
)


def _waiting_removal_decision(job: Job, evidence: JobEvidence, decision: Decision) -> Decision:
    """Return ``decision`` for a waiting removal, whose row went while its cancel was unconfirmed.

    Such a job is never completed, since its row and folder are gone: complete
    output ends it as cancelled. An active job the scheduler reports
    cancelled, completed, timed out or failed is no longer running and ends as
    cancelled too, without its folder being read. Any other decision stands: a
    job listed nowhere stays active, since a failed accounting lookup reads the
    same.
    """

    cancelled = Decision(
        status=JobStatus.ENDED, end_reason=EndReason.CANCELLED, observation=decision.observation
    )
    if job.status != JobStatus.ACTIVE:
        if decision.status == JobStatus.COMPLETED:
            return replace(decision, status=job.status, activity=job.activity)
        return decision
    if decision.status == JobStatus.COMPLETED:
        return cancelled
    if evidence.scheduler in _NOT_RUNNING_SCHEDULER_STATES and decision.status == JobStatus.ACTIVE:
        return cancelled
    return decision


def _answers_awaited_check(evidence: JobEvidence) -> bool:
    """Return whether ``evidence`` settles a job :func:`awaits_cluster_answer` names.

    Only the scheduler answers it, by reporting the job in any state or as
    listed nowhere. A job with no scheduler job ID cannot be asked about, and
    a folder without complete output does not show that the job is not queued
    or running, so such a job stays open until complete output completes it.
    """

    return evidence.scheduler not in {
        None,
        SchedulerState.UNAVAILABLE,
        SchedulerState.NO_JOB_ID,
    }


def _check_outcome(job: Job) -> str:
    """Return how a check summary describes ``job``'s state, or ``""`` to leave it out."""

    word = job_status_word(job)
    if job.status == JobStatus.COMPLETED or word in {"queued", "cancelled"}:
        return word
    if word == "running":
        return "started running"
    if job.status != JobStatus.ENDED:
        # Submitting and retrieving are steps on the way; the pass ends with what came of them.
        return ""
    if job.end_reason == EndReason.WALLTIME:
        return "stopped at its walltime limit"
    if word == "stopped":
        return "stopped"
    label = failure_reason_label(job.end_reason)
    return f"failed ({label})" if label else "failed"


def _legacy_retrieval_flags(
    job: Job,
    task_farming_for_job: Callable[[Job], tuple[bool, int | None]] | None,
    retrieve_flags_for_job: Callable[[Job], Mapping[str, bool]] | None,
) -> RetrievalFlags:
    """Build ``RetrievalFlags`` from the compatibility form of ``submit_local_jobs``."""

    task_farming_enabled, num_farms = (
        task_farming_for_job(job) if task_farming_for_job is not None else (False, None)
    )
    flags = retrieve_flags_for_job(job) if retrieve_flags_for_job is not None else {}
    return RetrievalFlags(
        retrieve_den_fmt=bool(flags.get("retrieve_den_fmt", False)),
        retrieve_out_cell=bool(flags.get("retrieve_out_cell", False)),
        retrieve_phonon=bool(flags.get("retrieve_phonon", False)),
        retrieve_ts=bool(flags.get("retrieve_ts", False)),
        retrieve_magres=bool(flags.get("retrieve_magres", False)),
        task_farming_enabled=task_farming_enabled,
        num_farms=num_farms,
    )
