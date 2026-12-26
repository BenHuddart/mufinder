"""Per-workflow job controller base class and shared context.

Each :class:`WorkflowJobController` owns one workflow's
``submit → materialize → result → refresh`` cycle. Controllers are plain
Python objects (not :class:`~PySide6.QtCore.QObject`): they own no signals and,
critically, hold **no reference to** :class:`~mufinder.app.main_window.MainWindow`
and never import that module.

A controller's constructor inputs follow a three-part pattern:

- **shared context** — :class:`WorkflowControllerContext`, the narrow,
  late-bound callables that *every* workflow controller needs plus the
  cross-workflow job/definition readers used by three or more controllers. This
  dataclass never grows workflow-specific fields.
- **per-controller deps** — each concrete controller that needs additional
  handles (e.g. shared MainWindow helpers its moved logic still calls) defines
  its own frozen deps dataclass of required, precisely-typed callables in its
  own module, and takes it as a constructor argument. The base class knows
  nothing about deps.
- **view** — the controller's own widget reference, also a subclass-constructor
  concern.

This split keeps controllers testable in isolation and prevents the shared
context from re-accreting into a god object as workflows migrate.

See ``docs/architecture.rst`` (Workflow controllers) for the layer contract.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from datetime import UTC, datetime
import os
from pathlib import Path
from typing import Generic, Literal, TypeVar
from uuid import UUID

from mufinder.castep_io.cell_parser import ParsedCell
from mufinder.castep_io.output_parser import CastepResult
from mufinder.domain.constants import IMPORTED_JOB_TAG
from mufinder.persistence.codec import uuid_or_none
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import (
    CalculationDefinition,
    CalculationRun,
    Job,
    as_aware_utc,
    ProvenanceRecord,
    Structure,
)
from mufinder.domain.text import path_too_long, plural
from mufinder.domain.workflows import stage_spec
from mufinder.services.analysis_workspaces import (
    has_analysis_workspaces,
    relaxation_removal_note,
)
from mufinder.services.definition_mappings import (
    definition_stores_configuration,
    ensure_job_mapping,
)
from mufinder.services.job_artifacts import ParsedJobArtifacts
from mufinder.services.job_execution_controller import JobExecutionController
from mufinder.services.job_file_cleanup import (
    FolderOwnershipSnapshot,
    JobCleanupItem,
    JobCleanupOutcome,
    JobFileCleanup,
)
from mufinder.services.job_file_export import JobFilesExport, job_files_export
from mufinder.services.job_monitoring import (
    awaits_cluster_answer,
    job_resumes_from_checkpoint,
    removal_unretrieved_note,
)
from mufinder.services.job_paths import (
    OutputDirectories,
    free_job_seed,
    job_output_directory,
    job_seed_name,
)
from mufinder.services.job_results import find_job_derived_structure
from mufinder.services.source_candidates import job_charge_states
from mufinder.services.relaxed_structure_spins import apply_relaxed_cell_spins
from mufinder.services.structure_export import (
    RelaxedStructureExport,
    relaxed_structure_export_for_job,
)
from mufinder.services.perf_trace import PerfTrace
from mufinder.services.project_service import (
    ProjectDocument,
    ProjectService,
    UnsavedChanges,
    active_definition,
    definitions_for_stage,
    job_for_mapping_key,
)
from mufinder.workflow import (
    StructureBridgeError,
    restore_job_inputs,
    undo_job_writes,
    write_job_directories,
)
from mufinder.workflow.naming import JobNameTooLongError, validate_job_folder_name
from mufinder.workflow.types import JobSpec

from mufinder.app.blocking_call import BlockingCallCancelled
from mufinder.app.workflow_config_codecs import num_farms_from_extras, workflow_row_configuration
from mufinder.app.workflow_submission import (
    WorkflowSubmissionCoordinator,
    CONFIGURABLE_WORKFLOW_ROW_STATUSES,
    AcceptedJobs,
    ClearOutputs,
    RUN_AGAIN_STATES,
    RunAgainPlan,
    WorkflowSubmissionPlan,
    changed_job_refusal,
    changed_jobs_refusal_message,
    job_display_label,
    workflow_row_state_is_ready,
)

_ENAMETOOLONG_WARNING = (
    "A job folder or CASTEP file name is too long for the file system. "
    "Shorten the row label or job name prefix and try again."
)

ViewT = TypeVar("ViewT")


@dataclass(frozen=True, slots=True)
class LazyView(Generic[ViewT]):
    """Deferred view handle for a workflow controller whose widget builds on demand.

    ``peek`` returns the widget if already built, or ``None`` without building
    it (used by passive refreshes, project switches, and teardown). ``ensure``
    builds and returns the widget on first interactive use.
    """

    peek: Callable[[], ViewT | None]
    ensure: Callable[[], ViewT]


def current_view(handle: ViewT | LazyView[ViewT]) -> ViewT | None:
    """Return the widget if already built, or ``None`` when ``handle`` is unbuilt."""

    return handle.peek() if isinstance(handle, LazyView) else handle


def require_view(handle: ViewT | LazyView[ViewT]) -> ViewT:
    """Return the widget, building it on demand when ``handle`` is a :class:`LazyView`."""

    return handle.ensure() if isinstance(handle, LazyView) else handle


def _default_report_action_error(action: str, exc: BaseException) -> None:
    """Report an unexpected controller-action error through the shared app helper."""

    from mufinder.app.action_errors import report_unexpected_action_error

    report_unexpected_action_error(action, exc)


@dataclass(frozen=True)
class WorkflowControllerContext:
    """Narrow, late-bound handles a controller needs from :class:`MainWindow`.

    Every callable is invoked lazily so that a controller sees the *current*
    document and any test-time monkeypatching of the window's methods. The
    controller never stores the window itself — only these callables — which is
    what keeps ``app.workflow_controllers`` decoupled from ``app.main_window``.
    """

    document: Callable[[], ProjectDocument | None]
    project_service: ProjectService
    job_execution: JobExecutionController
    submission_coordinator: WorkflowSubmissionCoordinator
    submit_jobs_locally: Callable[..., None]
    submit_jobs_on_cluster: Callable[..., None]
    #: Decide how the plan's ended jobs run again (continue from their previous
    #: run's files, or start again), asking when there is something to lose,
    #: and change nothing yet. Called by :meth:`WorkflowJobController.submit`
    #: before dispatch, with the plan's ended jobs and the ready jobs that would
    #: resume from a checkpoint, and ``target=`` where they run; the backends apply the
    #: returned :class:`~mufinder.app.workflow_submission.RunAgainPlan` once the
    #: submission dialog is accepted. ``None`` when the user cancels, which
    #: aborts the whole submission silently.
    prepare_jobs_for_resubmission: Callable[..., RunAgainPlan | None]
    show_info: Callable[[str, str], None]
    request_dashboard_flush: Callable[..., None]
    #: Saves the project, putting ``failure_message`` in the status bar when the
    #: save fails; returns ``False`` then, and ``None`` otherwise.
    persist_ui_state: Callable[..., Literal[False] | None]
    status_message: Callable[[str], None]
    #: Names the rows the submission in progress covers, ``()`` once it is over,
    #: so the backends' status message can report what applies to those rows.
    set_submitted_rows: Callable[[Sequence[object]], None]
    #: Returns the jobs given less those in a folder another job uses, telling the user why.
    jobs_free_to_start: Callable[[list[Job]], list[Job]]

    # Cross-workflow job/definition readers. These belong here (not in any Deps
    # class) because they read durable job/definition state the same way for
    # every workflow, and three or more controllers each need them. See the RULE
    # below for the promotion boundary.
    definition_output_directory: Callable[[CalculationDefinition], Path | None]
    job_output_directory: Callable[[Job], Path | None]
    job_seed_name: Callable[[Job], str]
    #: Plans and runs the clean-up of jobs' files and records (ownership
    #: checks, delete or archive, record deletion). Prompts stay with the caller.
    job_file_cleanup: JobFileCleanup
    run_for_job: Callable[[UUID], CalculationRun | None]
    total_energy_for_job: Callable[[UUID], float | None]
    max_force_for_job: Callable[[UUID], float | None]

    # The window handles the row-removal procedure
    # (:meth:`WorkflowJobController.remove_keys`) asks, cancels and reports
    # through; every page that removes rows uses them. ``show_warning`` warns
    # (a row whose files could not be updated, among others),
    # ``refresh_jobs_table`` refreshes the Job Dashboard, ``cancel_jobs``
    # cancels queued or running jobs (``removing_rows`` counts the rows a
    # removal takes with them; it returns how many jobs the user chose to
    # leave active), ``prompt_job_file_disposition`` asks
    # what to do with a removed row's files and ``report_cleanup_outcome``
    # reports a clean-up in the status bar.
    show_warning: Callable[[str, str], None]
    refresh_jobs_table: Callable[[], None]
    cancel_jobs: Callable[..., int | None]
    prompt_job_file_disposition: Callable[..., str | None]
    report_cleanup_outcome: Callable[[str, JobCleanupOutcome], None]
    #: Reports an unexpected exception raised during a workflow controller action.
    report_action_error: Callable[[str, BaseException], None] = _default_report_action_error

    # RULE: workflow-specific dependencies NEVER enter this shared context, but
    # genuinely cross-workflow job/definition readers do, and so do the window
    # handles of a shared procedure (the row-removal handles above). A handle
    # belongs here only when it reads durable job/definition state uniformly, or
    # serves a procedure of the base class, and three or more workflow
    # controllers need it (for example the readers above). Anything a
    # single workflow — or only one or two — needs (a workflow-family-specific
    # helper, or shared MainWindow helpers its moved logic still calls) belongs
    # in a per-controller deps dataclass of REQUIRED, precisely-typed fields,
    # defined in that controller's own module and passed to its constructor — see
    # ``ConvergenceCutoffDeps`` in ``convergence_cutoff.py`` for the pattern.


@dataclass(frozen=True)
class PlannedJob:
    """A new row's job a submission has planned but not created yet.

    ``job`` is a ``defined`` :class:`~mufinder.domain.models.Job` that is in no
    project and has no files; ``folder`` is the directory its inputs will be
    written to (its name is the job's seed), ``spec`` the inputs, ``key`` its
    row and ``definition`` the definition whose mapping will bind it (``None``
    when the submission will register one). Once the submission is accepted the
    controller writes ``spec`` into ``folder`` and adopts ``job`` under its id.
    """

    job: Job
    key: str
    folder: Path
    spec: JobSpec
    definition: CalculationDefinition | None


@dataclass
class RowWrites:
    """What :meth:`WorkflowJobController.collect_row_writes` found to write for the rows going ahead.

    ``writes`` are the inputs to write, ``jobs`` the rows' jobs in row order,
    ``adopted`` the planned jobs to adopt once the inputs are written,
    ``rewritten`` each existing job rewritten as ``(key, spec, job, folder
    name)`` and ``keys`` the keys of every row going ahead.
    """

    writes: list[tuple[JobSpec, Path]] = field(default_factory=list)
    jobs: list[Job] = field(default_factory=list)
    adopted: list[PlannedJob] = field(default_factory=list)
    rewritten: list[tuple[str, JobSpec, Job, str]] = field(default_factory=list)
    keys: list[str] = field(default_factory=list)


@dataclass
class ControllerResult:
    """Additions a controller contributes to a completed job's :class:`Result`.

    The base result-dispatch merge is strictly additive: ``payload`` updates the
    standard payload, and the sequence fields are appended to the standard ones.
    An empty ``ControllerResult`` (the default) is therefore a no-op, so a
    workflow that does not customize its result keeps byte-identical behavior.
    """

    payload: dict[str, object] = field(default_factory=dict)
    output_files: list[str] = field(default_factory=list)
    derived_structure_ids: list[UUID] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _success_message(skipped: int) -> Callable[..., str]:
    """Build the backend status message, which also counts the ``skipped`` rows not ready.

    Counts, not names, so that it fits the status bar; the Journal and the Job
    Dashboard say where the jobs went. The cluster backend also passes its
    cluster's name, which it leaves out.
    """

    note = f"; skipped {plural(skipped, 'row')}"
    return lambda count, _cluster=None: f"Submitted {plural(count, 'job')}{note}"


@dataclass
class _RowIndex:
    """One read of a page's rows, shared by the lookups of one :meth:`~WorkflowJobController.answering_rows_once` block."""

    #: The row keys, in the order of the row states.
    keys: tuple[object, ...]
    #: The first row whose state holds each job.
    bound: dict[UUID, object]
    #: Every job any row holds (``jobs_for_keys`` of all rows); read on the first job not in ``bound``.
    held: set[UUID] | None = None
    #: The jobs of each row read so far, for jobs in ``held`` but not in ``bound``.
    jobs_by_key: dict[object, set[UUID]] = field(default_factory=dict)


class WorkflowJobController:
    """Owns one workflow's submit → materialize → result → refresh cycle."""

    #: calc_type strings this controller's jobs use, for result dispatch.
    calc_types: frozenset[str] = frozenset()
    #: Message shown when a submit request produced no ready jobs.
    no_ready_message: str = "No ready jobs to submit."
    #: Workflow stage of this controller's calculation definitions. ``None``
    #: (the default) means the controller reads no definitions.
    stage: WorkflowStage | None = None
    #: calc_type of this controller's *definitions* (not its jobs, which
    #: :attr:`calc_types` lists). ``None`` accepts any calc type at :attr:`stage`.
    definition_calc_type: str | None = None
    #: ``ui_state`` key holding the id of the definition the user last
    #: configured. ``None`` means the newest matching definition is active.
    active_key: str | None = None
    #: The definition mapping that binds this workflow's rows to their jobs.
    mapping_name: str = "job_ids_by_label"
    #: The calc type of the jobs the shared :meth:`plan_jobs` plans.
    planned_calc_type: str = ""
    #: The folder under the project's ``files`` its definitions write to.
    output_folder: str = ""
    #: How a row removal's file question and failure warning name a row.
    row_noun: str = "row"
    #: The singular and plural a row removal's status message counts rows in.
    removed_entry_noun: tuple[str, str] = ("row", "rows")
    #: The status shown when the save after a row removal fails.
    removal_autosave_failure: str = "Rows were removed, but autosave failed."
    #: Whether lightweight Job Dashboard syncs (toggling ``Show dismissed``,
    #: cluster connection changes) refresh this controller's view. Source-table
    #: workflows that inspect disk inputs or rebuild downstream site tables set
    #: this to ``False`` and refresh on full workflow updates instead.
    refreshes_on_dashboard_sync: bool = True
    #: Whether :meth:`folder_sharing_definitions` scopes folder sharing to
    #: definitions with matching ``input_structure_ids`` (preventing jobs run
    #: on different host or source structures from overwriting each other's
    #: directories while row removal still spans every definition).
    scope_folder_sharing_to_input_structures: bool = False

    def __init__(self, context: WorkflowControllerContext) -> None:
        self._context = context
        #: The planned jobs of the submission in progress, by job id.
        self._planned: dict[UUID, PlannedJob] = {}
        #: "Configured …" records of configurations no accepted submission has run yet.
        self._held_records: list[ProvenanceRecord] = []
        #: What the last :meth:`write_inputs` replaced, so one job's inputs can be put back.
        self._previous_inputs: dict[Path, bytes | None] = {}
        #: The folders the last :meth:`write_inputs` made.
        self._made_folders: list[Path] = []
        #: Row bookkeeping for jobs ``write_jobs`` rewrote, applied once each goes ahead.
        self._row_updates: dict[UUID, list[Callable[[], object]]] = {}
        #: The folder ``write_jobs`` rewrote each existing job's inputs in.
        self._rewritten_folders: dict[UUID, Path] = {}
        #: Existing jobs the submission in progress will rewrite in another folder.
        self._planned_moves: dict[UUID, Path] = {}
        #: The spec each existing row job of the submission in progress is rewritten from.
        self._planned_rewrites: dict[UUID, JobSpec] = {}
        #: Folder-ownership snapshot taken once per submission while planning new jobs.
        self._planned_folder_snapshot: FolderOwnershipSnapshot | None = None
        #: Unbound job folder names cached per workflow stage during a submission.
        self._planned_unbound_names: dict[WorkflowStage, set[str]] = {}
        #: Whether the last save through :meth:`autosave_after_removal` failed: read by
        #: :meth:`remove_keys`, which clears it first, and by a page's own removal after it saved.
        self._removal_save_failed = False
        #: Jobs the last removal left active because the user chose not to cancel them:
        #: set by :meth:`clean_up_removed_rows`, read by :meth:`with_jobs_left_active`.
        self._removal_jobs_left_active = 0
        #: Whether the last :meth:`submit` call actually submitted at least one job.
        self._last_submit_dispatched = False
        #: Whether the page's configuration was just refused (it warned): the
        #: next :meth:`submit`, the same ``Run``'s, submits nothing and clears it.
        self._configure_refused = False
        #: Whether the most recent :meth:`accept_submission` call kept at least one job.
        self._last_accept_kept_jobs = False
        #: Whether the submission in progress was initiated via :meth:`run_rows` (Resubmit…).
        self._resubmitting = False
        #: How many :meth:`answering_rows_once` blocks are open, and the row index they share.
        self._row_lookup_depth = 0
        self._row_index: _RowIndex | None = None

    # --- lifecycle and routing hooks ---

    @property
    def route(self) -> str | None:
        """Return this workflow's navigator route key, or ``None`` when unstaged."""

        return stage_spec(self.stage).route_key if self.stage is not None else None

    def task_farming_for_job(self, job: Job) -> tuple[bool, int | None] | None:
        """Return ``(farming_enabled, num_farms)`` for ``job``, or ``None`` when unfarmed.

        Default: ``None`` (this workflow does not configure CASTEP task farming).
        Farm-aware workflows (Quantum Corrections, Energy Barriers) override this
        for their farmed calc types.
        """

        del job
        return None

    def row_task_farming(
        self,
        job: Job,
        definition_and_key: Callable[[Job], tuple[CalculationDefinition | None, str | None]],
    ) -> tuple[bool, int | None]:
        """Return ``(farming_enabled, num_farms)`` from the row configuration of ``job``.

        Reads a planned job's row from the active submission plan first, then
        falls back to ``definition_and_key(job)``.
        """

        planned = self.planned_job(job.id)
        if planned is not None:
            definition, key = planned.definition, planned.key
        else:
            definition, key = definition_and_key(job)
        if definition is None or key is None:
            return False, None
        _params, _advanced, extras = workflow_row_configuration(definition, key)
        num_farms = num_farms_from_extras(extras)
        return num_farms > 1, (num_farms if num_farms > 1 else None)

    def row_is_continuable(self, key: object) -> bool:
        """Return whether row ``key`` has a job that can be continued.

        Default: ``False``. Relaxation controllers override this to check
        whether the row's job is in ``CONTINUABLE_JOB_STATUSES``.
        """

        del key
        return False

    def continue_job(
        self,
        key: object,
        parameter_values: Mapping[str, object],
        added_advanced: Sequence[str] | None = None,
    ) -> Job | None:
        """Prepare row ``key``'s job for continuation with updated parameters.

        Default: ``None``. Relaxation controllers override this to update the
        row, prepare the job for continuation, rewrite its inputs and record
        the provenance milestone.
        """

        del key, parameter_values, added_advanced
        return None

    # --- definition and job lookups ---

    def definitions(self) -> list[CalculationDefinition]:
        """Return this workflow's definitions in the current document, newest first."""

        document = self._context.document()
        if document is None or self.stage is None:
            return []
        return definitions_for_stage(document, self.stage, calc_type=self.definition_calc_type)

    def active_definition(self) -> CalculationDefinition | None:
        """Return the definition this workflow currently works on, if any.

        See :func:`~mufinder.services.project_document.active_definition` for the
        ``active_key`` lookup and the newest-definition fallback.
        """

        document = self._context.document()
        if document is None or self.stage is None:
            return None
        return active_definition(
            document,
            self.stage,
            calc_type=self.definition_calc_type,
            active_key=self.active_key,
        )

    def store_configuration(
        self,
        configuration: Mapping[str, object],
        *,
        input_structure_id: UUID,
        output_directory: Path,
        register: Callable[..., CalculationDefinition],
    ) -> CalculationDefinition:
        """Make the definition holding ``configuration`` active, registering it only if it changed.

        A page stores its configuration when Run is pressed. When the active
        definition already holds ``configuration``, in its persisted form and
        for the same input structure, input sites (:meth:`configured_site_ids`)
        and output directory
        (:func:`~mufinder.services.definition_mappings.definition_stores_configuration`),
        it stays active and nothing is registered, so the Run adds no
        definition and no Journal record. Otherwise ``register``, a project
        service ``register_*_definition`` method, registers a new definition
        (and its "Configured …" record) from the same arguments, and it
        becomes the active one. That record is held and written once a
        submission is accepted (:meth:`write_held_records`). Either way the definition is named under
        ``active_key`` (already so after a Run that registered nothing, unless
        the key was missing) and its mappings are synced (:meth:`sync_mappings`,
        which every read of the active definition runs too); it is returned.
        """

        document = self._context.document()
        if document is None:
            raise RuntimeError("store_configuration needs an open project")
        definition = self.active_definition()
        if definition is None or not definition_stores_configuration(
            document,
            definition,
            configuration=configuration,
            input_structure_ids=[input_structure_id],
            output_directory=output_directory,
            input_site_ids=self.configured_site_ids(configuration),
        ):
            definition = register(
                document,
                input_structure_id=input_structure_id,
                parameters=configuration,
                output_directory=output_directory,
                hold_record=self._held_records.append,
            )
        # Pinned either way; writing the key it already holds changes nothing.
        document.ui_state[self.active_key] = str(definition.id)
        self.sync_mappings(definition)
        return definition

    # --- planned jobs (workflows that defer job creation) ---

    def planned_job(self, job_id: UUID) -> PlannedJob | None:
        """Return the planned job ``job_id`` names in the submission in progress, if any."""

        return self._planned.get(job_id)

    def planned_jobs(self) -> tuple[Job, ...]:
        """Return the jobs the submission in progress has planned and not created."""

        return tuple(planned.job for planned in self._planned.values())

    def plan_rewrite(self, job: Job, spec: JobSpec | None) -> None:
        """Note that the submission in progress rewrites existing row job ``job`` from ``spec``.

        :meth:`planned_spec` answers with it until the submission ends, so the
        cluster submission dialog describes the inputs the accept step writes,
        not the previous run's. A job that is not rewritten (it is neither
        ``defined`` nor running again) is never in the dialog.
        """

        if spec is not None:
            self._planned_rewrites[job.id] = spec

    def planned_spec(self, job_id: UUID) -> JobSpec | None:
        """Return the spec the submission in progress writes for ``job_id``, if it planned one."""

        planned = self._planned.get(job_id)
        if planned is not None:
            return planned.spec
        return self._planned_rewrites.get(job_id)

    def planned_for_key(self, key: object) -> PlannedJob | None:
        """Return the planned job of row ``key``, if the submission in progress planned one."""

        return next((p for p in self._planned.values() if p.key == str(key)), None)

    def clear_planned(self) -> None:
        """Forget the planned jobs and moves: the submission is over, accepted or not."""

        self._planned.clear()
        self._planned_moves.clear()
        self._planned_rewrites.clear()
        self._planned_folder_snapshot = None
        self._planned_unbound_names.clear()

    def _folder_ownership_snapshot(self) -> FolderOwnershipSnapshot:
        """Return the submission's folder-ownership snapshot, building it once."""

        if self._planned_folder_snapshot is None:
            self._planned_folder_snapshot = (
                self._context.job_file_cleanup.snapshot_folder_ownership()
            )
        return self._planned_folder_snapshot

    def _unbound_names_for_stage(
        self, stage: WorkflowStage, *, bound: Collection[UUID]
    ) -> set[str]:
        """Return ``stage``'s unbound job folder names, cached for the submission."""

        cached = self._planned_unbound_names.get(stage)
        if cached is None:
            cached = self._context.job_file_cleanup.unbound_job_names(stage, bound=bound)
            self._planned_unbound_names[stage] = cached
        return cached

    def plan_move(self, job: Job, folder: Path) -> None:
        """Note that the submission in progress rewrites existing ``job`` in ``folder``, not its own.

        The window's folder read answers with ``folder`` until the submission
        ends, so the dialogs and the cluster plan use the folder the job will
        run in once accepted (a job that follows its source's label).
        """

        validate_job_folder_name(folder.name, allow_suffix_headroom=True)
        self._planned_moves[job.id] = folder
        if self._planned_folder_snapshot is not None:
            self._planned_folder_snapshot.record_claim(job, folder)

    def planned_folder(self, job_id: UUID) -> Path | None:
        """Return the folder an existing job moves to in the submission in progress, if any."""

        return self._planned_moves.get(job_id)

    def plan_existing(self, job: Job, spec: JobSpec | None, output_root: Path) -> None:
        """Plan what the submission does with row job ``job``, which exists already.

        Called by the shared :meth:`plan_jobs` for each such row. Default:
        nothing (it is rewritten in its own folder, if at all).
        """

    def reserved_names(self, output_root: Path) -> set[str]:
        """Return the folder names under ``output_root`` the planned jobs and moves have taken."""

        return {
            *(p.folder.name for p in self._planned.values() if p.folder.parent == output_root),
            *(
                folder.name
                for folder in self._planned_moves.values()
                if folder.parent == output_root
            ),
        }

    def plan_new_job(
        self,
        spec: JobSpec,
        output_root: Path,
        key: object,
        *,
        calc_type: str,
        definition: CalculationDefinition | None,
        label: str | None = None,
        seed: str | None = None,
    ) -> Job:
        """Plan row ``key``'s new job from ``spec`` and return it, changing nothing.

        The job is named for the folder it will be written to: the spec's own
        name, or a free one when another job, or another planned job, uses that
        name, or an active or ended job no definition binds carries it (a
        removed row's job whose record was kept, which would find the folder by
        its name). A folder no job's records use is taken as it stands, as it is
        for a row removed and added again, and the row ``key`` names keeps a
        folder its earlier jobs used. ``label`` overrides the job
        label for a workflow that does not name its jobs after their folder;
        ``seed`` is the folder name a workflow chose itself (see
        :meth:`reserved_names`).
        """

        if seed is None:
            validate_job_folder_name(spec.name)
            reserved = self.reserved_names(output_root)
            snapshot = self._folder_ownership_snapshot()
            # A job no row binds (a removed row's job kept since) finds its folder by name.
            kept = self._unbound_names_for_stage(spec.workflow_stage, bound=snapshot.bound)
            together = self._row_job_ids(
                {str(key)}, definitions=self.folder_sharing_definitions(definition)
            )
            claimed = snapshot.claimed_names(output_root, together=together)
            blocked = reserved | kept | claimed
            name = spec.name
            if name in blocked or (
                os.path.lexists(output_root / name)
                and snapshot.folder_used_by_another_job(output_root / name, together=together)
            ):
                name = free_job_seed(spec.name, output_root, blocked)
            validate_job_folder_name(name, allow_suffix_headroom=name != spec.name)
        else:
            name = seed
            validate_job_folder_name(name, allow_suffix_headroom=True)
        job = self._context.project_service.new_job(
            label=name if label is None else label,
            workflow_stage=spec.workflow_stage,
            calc_type=calc_type,
        )
        folder = output_root / name
        self._planned[job.id] = PlannedJob(
            job=job,
            key=str(key),
            folder=folder,
            spec=replace(spec, name=name),
            definition=definition,
        )
        if self._planned_folder_snapshot is not None:
            self._planned_folder_snapshot.record_claim(job, folder)
        return job

    def adopt_planned(self, planned: PlannedJob) -> Job:
        """Add ``planned``'s job to the project, under its id, and forget it as planned."""

        document = self._context.document()
        if document is None:
            raise RuntimeError("adopt_planned needs an open project")
        self._planned.pop(planned.job.id, None)
        return self._context.project_service.adopt_job(document, planned.job)

    def describe_rows(self, keys: list[object], *, also: Collection[UUID] = ()) -> object:
        """Return what :meth:`plan_jobs` and :meth:`write_jobs` read for rows ``keys``, changing nothing.

        Each workflow gives its own shape: the
        definition, the output folder and each row's spec and job. ``also``
        names jobs whose rows count although they are not ready (rows running
        again). The relaxation workflows build it on :meth:`active_expansion`.
        """

        raise NotImplementedError

    def active_expansion(
        self,
        deserialize: Callable[[object], object | None],
        expand: Callable[[CalculationDefinition, object], object | None],
    ) -> tuple[CalculationDefinition, Path, object, object] | None:
        """Return the active definition, its output folder, its configuration and their expansion.

        The definition's mappings are synced first, as every read does.
        ``None`` when there is no project, no active definition, no readable
        configuration, no input structure or no output folder. ``expand``
        returning ``None`` (its structure is no longer in the project) raises
        ``ValueError``, as does any ``ValueError`` or ``StructureBridgeError``
        it raises.
        """

        document = self._context.document()
        definition = self.active_definition() if document is not None else None
        if definition is None:
            return None
        self.sync_mappings(definition)
        config = deserialize(definition.parameters.get("configuration", {}))
        if config is None or not definition.input_structure_ids:
            return None
        output_root = self._context.definition_output_directory(definition)
        if output_root is None:
            return None
        expansion = expand(definition, config)
        if expansion is None:
            raise ValueError("the structure the rows start from is no longer in the project")
        return definition, output_root, config, expansion

    def planned_output_root(self, definition: CalculationDefinition | None) -> Path | None:
        """Return the folder the rows' jobs are written to, with or without a definition yet.

        Before its first submission a source workflow has no definition: its
        jobs are planned under ``files/`` :attr:`output_folder`, where the one
        the submission registers writes.
        """

        document = self._context.document()
        if document is None:
            return None
        if definition is None:
            return document.project_root / "files" / self.output_folder
        return self._context.definition_output_directory(definition)

    def plan_jobs(self, keys: list[object]) -> list[Job]:
        """Return each ready row's existing job, or a planned one (:meth:`plan_new_job`).

        Changes nothing in the project or on disk. The shared version reads
        :meth:`describe_rows` as ``(definition, output folder, [(key, spec,
        job)])`` and plans a :attr:`planned_calc_type` job named for its folder
        for each row with a spec and no job; a configuration that does not
        expand plans nothing. Workflows whose jobs are named otherwise override it.
        """

        try:
            described = self.describe_rows(keys)
        except JobNameTooLongError:
            raise
        except (ValueError, StructureBridgeError):
            return []
        if described is None:
            return []
        definition, output_root, rows = described
        jobs: list[Job] = []
        for key, spec, existing in rows:
            if existing is not None:
                jobs.append(existing)
                self.plan_rewrite(existing, spec)
                self.plan_existing(existing, spec, output_root)
            elif spec is not None:
                jobs.append(
                    self.plan_new_job(
                        spec,
                        output_root,
                        key,
                        calc_type=self.planned_calc_type,
                        definition=definition,
                    )
                )
        return dedupe_jobs(jobs)

    def collect_row_writes(
        self,
        rows: Iterable[tuple[str, JobSpec | None, Job | None]],
        output_root: Path,
        *,
        going: Collection[UUID],
        run_again_ids: Collection[UUID] = (),
        rewrite_names: Callable[[Job, JobSpec], Sequence[str]] = lambda job, _spec: (job.label,),
    ) -> RowWrites:
        """Return what to write for the rows ``(key, spec, job)`` whose jobs ``going`` names.

        A planned job is written as planned. An existing job that is
        ``defined``, or that ``run_again_ids`` names, is rewritten from its
        spec in the first of ``rewrite_names(job, spec)`` (default: its label)
        that no other job uses; none free, it stays as it is and the backends
        refuse to start it. Nothing is written yet.
        """

        collected = RowWrites()
        for key, spec, existing in rows:
            if existing is not None:
                if existing.id not in going:
                    continue
                collected.jobs.append(existing)
                collected.keys.append(key)
                rewrite = existing.status == JobStatus.DEFINED or existing.id in run_again_ids
                if not rewrite or spec is None:
                    continue
                for name in rewrite_names(existing, spec):
                    if self.job_may_write_folder(existing, output_root / name):
                        collected.writes.append((replace(spec, name=name), output_root))
                        collected.rewritten.append((key, spec, existing, name))
                        self._rewritten_folders[existing.id] = output_root / name
                        break
                continue
            planned = self.planned_for_key(key)
            if planned is None or planned.job.id not in going:
                continue
            collected.writes.append((planned.spec, planned.folder.parent))
            collected.adopted.append(planned)
            collected.jobs.append(planned.job)
            collected.keys.append(key)
        return collected

    def bind_planned(self, mapping: dict[str, object], adopted: Iterable[PlannedJob]) -> None:
        """Adopt each planned job and bind it to its row in ``mapping``."""

        for planned in adopted:
            mapping[planned.key] = str(self.adopt_planned(planned).id)

    def rows_written(self, definition: CalculationDefinition, written: RowWrites) -> None:
        """Make the workflow's other changes once the shared :meth:`write_jobs` wrote its rows.

        Changes for the jobs going ahead go through :meth:`when_going`. Default:
        none.
        """

    def write_inputs(self, writes: Sequence[tuple[JobSpec, Path]]) -> None:
        """Write ``writes``' inputs all or none, remembering what they replaced.

        :meth:`write_jobs` writes through this, so :meth:`accept_submission`
        can put back the inputs of a job that then does not go ahead.
        """

        document = self._context.document()
        if document is not None:
            outputs = OutputDirectories(document)
            if any(outputs.overlaps(base / spec.name) for spec, base in writes):
                raise OSError("Cannot write inputs because a saved output folder is ambiguous.")
        write_job_directories(
            writes, previous_inputs=self._previous_inputs, made_folders=self._made_folders
        )

    def when_going(self, job: Job, update: Callable[[], object]) -> None:
        """Apply ``update`` to ``job``'s row once ``job`` goes ahead, not before.

        :meth:`write_jobs` records here what it changes for a job it rewrote
        (its label, its seed or source-run map), since a start-again job whose
        previous output cannot be cleared then does not go ahead and must keep
        its row as it was. :meth:`accept_submission` applies the updates of the
        jobs that go ahead; :meth:`materialize` applies them all.
        """

        self._row_updates.setdefault(job.id, []).append(update)

    def _apply_row_updates(self, job_ids: Collection[UUID]) -> None:
        updates, self._row_updates = self._row_updates, {}
        for job_id in job_ids:
            for update in updates.get(job_id, ()):
                update()

    def _forget_writes(self) -> None:
        self._previous_inputs = {}
        self._made_folders = []
        self._row_updates = {}
        self._rewritten_folders = {}

    def write_jobs(
        self,
        keys: list[object],
        *,
        going: Collection[UUID],
        run_again_ids: Collection[UUID] = (),
    ) -> list[Job]:
        """Write the jobs of rows ``keys`` that ``going`` names, once their submission is accepted.

        Creates each planned job (writing its inputs, then adopting it) and
        rewrites the inputs of each existing ``defined`` job, and of each job
        ``run_again_ids`` names, from its row. All the inputs are written or
        none (:func:`~mufinder.workflow.write_job_directories`), and nothing is
        adopted or bound until they are: an ``OSError``, ``ValueError`` or
        ``StructureBridgeError`` leaves the project and its folder as they were.

        The shared version reads :meth:`describe_rows` as for :meth:`plan_jobs`,
        writes through :meth:`collect_row_writes`, binds each new job in the
        definition's :attr:`mapping_name` mapping, then calls
        :meth:`rows_written`. Workflows with other bookkeeping override it.
        """

        described = self.describe_rows(keys)
        if described is None:
            if any(job_id in going for job_id in self._planned):
                raise ValueError("the rows' configuration can no longer be read")
            return []
        definition, output_root, rows = described
        collected = self.collect_row_writes(
            rows, output_root, going=going, run_again_ids=run_again_ids
        )
        self.write_inputs(collected.writes)
        self.bind_planned(ensure_job_mapping(definition, self.mapping_name), collected.adopted)
        self.rows_written(definition, collected)
        return dedupe_jobs(collected.jobs)

    def ensure_definition(
        self, source_keys: Sequence[str], *, hold_record: bool = False
    ) -> CalculationDefinition | None:
        """Return the active definition with the sources ``source_keys`` added, creating one if needed.

        Only a source workflow (Quantum Corrections, Hyperfine Coupling, Energy
        Barriers) implements it.
        """

        raise NotImplementedError

    def write_source_rows(
        self,
        keys: list[object],
        *,
        going: Collection[UUID],
        run_again_ids: Collection[UUID] = (),
        rewrite_names: Callable[[Job, JobSpec], Sequence[str]] = lambda job, _spec: (job.label,),
    ) -> tuple[CalculationDefinition, RowWrites] | None:
        """Write the rows ``going`` names for a source workflow; return its definition and the writes.

        :meth:`describe_rows` and :meth:`collect_row_writes` as for the shared
        :meth:`write_jobs`; once every input is written the definition gains
        the sources of the rows going ahead (:meth:`ensure_definition`, which
        registers one when there is none, its "Configured …" record held until
        the submission is accepted) and each new job is bound in its
        :attr:`mapping_name` mapping. ``None`` when no row goes ahead.
        """

        described = self.describe_rows(keys, also=run_again_ids)
        if described is None:
            if any(job_id in going for job_id in self._planned):
                raise ValueError("the rows' sources can no longer be read")
            return None
        _active, output_root, rows = described
        collected = self.collect_row_writes(
            rows, output_root, going=going, run_again_ids=run_again_ids, rewrite_names=rewrite_names
        )
        if not collected.jobs:
            return None
        self.write_inputs(collected.writes)
        definition = self.ensure_definition(collected.keys, hold_record=True)
        if definition is None:
            raise ValueError("the rows' sources are no longer eligible")
        self.bind_planned(ensure_job_mapping(definition, self.mapping_name), collected.adopted)
        return definition, collected

    def write_held_records(self) -> None:
        """Write the held "Configured …" record of the active definition, and drop the others.

        Called once a submission is accepted: the active definition is the one
        it runs. A configuration stored by a Run that was cancelled, and
        changed again since, never ran, so its record is dropped unwritten. The
        record written is rebuilt from the definition as it is now
        (:meth:`configuration_record`, when the workflow has one), and an
        active definition with no record at all, held or in the Journal, gets
        one too.
        """

        document = self._context.document()
        definition = self.active_definition()
        held, self._held_records = self._held_records, []
        if document is None or definition is None:
            return
        records = [record for record in held if definition.id in record.output_entity_ids]
        unrecorded = not records and not any(
            definition.id in record.output_entity_ids and record.action.startswith("configure")
            for record in document.provenance
        )
        if records or unrecorded:
            # Rebuilt from the definition as it is now: rows removed since the Run that
            # held the record edit the definition in place. A record held in a session
            # that has ended (the project closed unaccepted) is rebuilt the same way.
            rebuilt = self.configuration_record(definition)
            records = [rebuilt] if rebuilt is not None else records[-1:]
        for record in records:
            self._context.project_service.append_provenance(
                document, replace(record, timestamp=datetime.now(UTC))
            )

    def configuration_record(self, definition: CalculationDefinition) -> ProvenanceRecord | None:
        """Return ``definition``'s "Configured …" record, rebuilt, or ``None`` when there is none.

        A submission writes this rebuilt record
        once a submission is accepted, so it describes the definition as it is
        then, and a definition run after a reopen is still recorded. Default:
        the relaxation definitions' record
        (:meth:`~mufinder.services.project_service.ProjectService.row_configure_record`).
        """

        return self._context.project_service.row_configure_record(
            definition, self._context.document()
        )

    def accept_submission(
        self,
        keys: Sequence[object],
        run_again: RunAgainPlan | None,
        jobs: Sequence[Job],
        start_again_ids: Collection[UUID],
        clear_outputs: ClearOutputs,
    ) -> AcceptedJobs | None:
        """Create what an accepted submission of ``jobs`` needs, and return what goes ahead.

        The backends call it once the submission dialog is accepted and every
        refusal is past, with the jobs going ahead (``on_accepted``). In order:

        1. :meth:`write_jobs` for those jobs. A failure is reported and leaves
           everything as it was, previous output included; the submission then
           starts nothing (``None``).
        2. ``clear_outputs`` empties the previous output of the start-again
           jobs (``start_again_ids``), keeping their ``.cell`` and ``.param``.
           A job whose output cannot be cleared does not go ahead: its inputs
           are put back as they were and an error line says why.
        3. The held "Configured …" record, the run-again plan
           (``run_again.prepare``, whose inputs :meth:`write_jobs` has already
           rebuilt) and a save when anything is unsaved, once any job goes ahead.

        A submission of several groups calls it once per group, each with its
        own jobs, so a group that is cancelled or refused creates nothing.
        """

        going = {job.id for job in jobs}
        self._forget_writes()
        try:
            self.write_jobs(
                list(keys),
                going=going,
                run_again_ids=(run_again.job_ids & going) if run_again is not None else (),
            )
        except (OSError, ValueError, StructureBridgeError) as exc:
            # A step after the inputs were written failed: they go too.
            undo_job_writes(self._previous_inputs, self._made_folders)
            self._forget_writes()
            if isinstance(exc, JobNameTooLongError):
                self._context.show_warning("Job name too long", str(exc))
            elif isinstance(exc, OSError) and path_too_long(exc):
                self._context.show_warning("Job name too long", _ENAMETOOLONG_WARNING)
            else:
                self._context.show_info(
                    "Jobs not started",
                    f"The jobs' input files could not be written, so nothing was submitted: {exc}",
                )
            return None
        restarting = [job for job in jobs if job.id in start_again_ids]
        cleaned, errors = clear_outputs(restarting) if restarting else ([], [])
        not_cleaned = {job.id for job in restarting} - {job.id for job in cleaned}
        for job in jobs:
            if job.id not in not_cleaned:
                continue
            # The folder its inputs were rewritten in, which may not be its own yet.
            folder = self._rewritten_folders.get(job.id) or self._context.job_output_directory(job)
            if folder is None:
                continue
            errors.extend(
                f"- {job.label}: {problem}"
                for problem in restore_job_inputs(self._previous_inputs, folder)
            )
            if folder in self._made_folders:
                try:
                    folder.rmdir()
                except OSError:
                    pass
        kept = [job for job in jobs if job.id not in not_cleaned]
        self._apply_row_updates({job.id for job in kept})
        self._forget_writes()
        if not kept:
            return AcceptedJobs(jobs=[], errors=errors)
        self._last_accept_kept_jobs = True
        self.write_held_records()
        if run_again is not None:
            run_again.prepare(kept, cleaned=[job.id for job in cleaned])
        self.save_materialized(kept, failure_message="Jobs were generated, but autosave failed.")
        return AcceptedJobs(jobs=kept, errors=errors)

    def materialize(self, keys: list[object], *, save: bool = True) -> list[Job]:
        """Create (and write) the rows' jobs now, and rewrite their defined jobs' inputs.

        A submission does this only once it is accepted (:meth:`plan_jobs`,
        then :meth:`write_jobs`); outside one, continuing a relaxation does it
        at once, here. A configuration that does not expand creates nothing.
        Subclasses that autosave after materializing honour ``save=False`` when
        a caller (such as continuation) defers saving until later steps succeed.
        """

        del save
        held = len(self._held_records)
        try:
            jobs = self.plan_jobs(keys)
            written = self.write_jobs(keys, going={job.id for job in jobs}) if jobs else []
            self._apply_row_updates({job.id for job in written})
            # A definition this registered is recorded at once, as the jobs are.
            document = self._context.document()
            registered, self._held_records = self._held_records[held:], self._held_records[:held]
            for record in registered if document is not None else ():
                self._context.project_service.append_provenance(document, record)
            return written
        except (ValueError, StructureBridgeError):
            # A step after the inputs were written failed: they go too.
            undo_job_writes(self._previous_inputs, self._made_folders)
            self._held_records = self._held_records[:held]
            return []
        finally:
            self.clear_planned()
            self._forget_writes()

    def configured_site_ids(self, configuration: Mapping[str, object]) -> list[UUID]:
        """Return the input sites a definition registered from ``configuration`` records.

        Default: none, as for the pristine relaxation and UEP definitions.
        """

        return []

    def job_for_key(
        self,
        definition: CalculationDefinition | None,
        key: str,
        *,
        mapping_name: str = "job_ids_by_label",
        calc_type: str | None = None,
    ) -> Job | None:
        """Return the job ``definition``'s ``mapping_name`` mapping binds to ``key``.

        See :func:`~mufinder.services.project_document.job_for_mapping_key`.
        """

        document = self._context.document()
        if document is None:
            return None
        return job_for_mapping_key(
            document, definition, key, mapping_name=mapping_name, calc_type=calc_type
        )

    def folder_sharing_definitions(
        self, definition: CalculationDefinition | None
    ) -> list[CalculationDefinition] | None:
        """Return the definitions whose row jobs may share a folder with ``definition``.

        ``None`` (the default) falls back to :meth:`jobs_for_removed_rows`.
        When :attr:`scope_folder_sharing_to_input_structures` is ``True``, this
        narrows folder sharing to definitions with the same
        ``input_structure_ids`` so runs on different host or source structures
        stay isolated while row removal still spans every definition.
        """

        if not self.scope_folder_sharing_to_input_structures:
            return None
        if definition is None or not definition.input_structure_ids:
            return []
        target = definition.input_structure_ids
        return [
            candidate for candidate in self.definitions() if candidate.input_structure_ids == target
        ]

    def folder_sharers(self, job: Job) -> set[UUID]:
        """Return the jobs that may use ``job``'s folder without it being another job's.

        ``job`` itself, the jobs earlier definitions bind to its row (a reconfigured row runs
        in the same folder), and its :meth:`directory_companions`.
        """

        keys: set[str] = set()
        owning: list[CalculationDefinition] = []
        for definition in self.definitions():
            mapping = definition.parameters.get(self.mapping_name, {})
            if not isinstance(mapping, dict):
                continue
            matched = [str(key) for key, value in mapping.items() if str(value) == str(job.id)]
            if matched:
                keys.update(matched)
                owning.append(definition)
        if (planned := self._planned.get(job.id)) is not None:
            # A planned job is in no mapping yet: its row is known from the plan.
            keys.add(planned.key)
            if planned.definition is not None:
                owning.append(planned.definition)
        scoped: list[CalculationDefinition] | None = None
        if owning:
            by_id: dict[UUID, CalculationDefinition] = {}
            narrowed = False
            for definition in owning:
                candidates = self.folder_sharing_definitions(definition)
                if candidates is None:
                    continue
                narrowed = True
                for candidate in candidates:
                    by_id[candidate.id] = candidate
            if narrowed:
                scoped = list(by_id.values())
        return {
            job.id,
            *self._row_job_ids(keys, definitions=scoped),
            *(companion.id for companion in self.directory_companions(job)),
        }

    def last_run_in_folder(self, job: Job) -> Job | None:
        """Return the job that last ran in ``job``'s output folder, if any.

        Of :meth:`folder_sharers` with that folder, the one that has run
        (submitted, or with a run record: one made ready to continue has no
        submission time) most recently: by its submission or its runs' start or
        end, read as UTC, and by when it was added only when it has neither. A row
        bound to an earlier job again can run it after a later one.
        """

        document = self._context.document()
        folder = self._context.job_output_directory(job)
        if document is None or folder is None:
            return None
        started: dict[UUID, list[datetime]] = {}
        for run in document.runs.values():
            if run.job_id is not None:
                # A run whose start was never seen may still have ended.
                stamps = started.setdefault(run.job_id, [])
                stamps.extend(filter(None, [run.started_at, run.completed_at]))

        def ran_at(other: Job) -> datetime:
            stamps = [*started.get(other.id, ()), *filter(None, [other.submitted_at])]
            return max(map(as_aware_utc, stamps), default=as_aware_utc(other.created_at))

        candidates = [
            other
            for job_id in self.folder_sharers(job)
            if (other := document.jobs.get(job_id)) is not None
            and (other.submitted_at is not None or other.id in started)
            and self._context.job_output_directory(other) == folder
        ]
        return max(candidates, key=ran_at, default=None)

    def earlier_row_for_job(self, job: Job) -> object | None:
        """Return the row an earlier configuration bound ``job`` to, if it ran last.

        Only a row that holds no job in the active definition, bound to ``job``
        in a definition sharing the active one's folders
        (:meth:`folder_sharing_definitions`), with ``job`` the last to run in
        its folder (:meth:`last_run_in_folder`): the run the row's next run
        continues or starts again. ``None`` otherwise. The bindings are read
        first, so a job whose row holds a later job costs no row states.
        """

        active = self.active_definition()
        if active is None:
            return None
        scoped = self.folder_sharing_definitions(active)
        bound = {
            str(key)
            for definition in (self.row_definitions() if scoped is None else scoped)
            if isinstance(mapping := definition.parameters.get(self.mapping_name), dict)
            for key, value in mapping.items()
            if str(value) == str(job.id)
        }
        held = active.parameters.get(self.mapping_name)
        held = held if isinstance(held, dict) else {}
        jobs = document.jobs if (document := self._context.document()) is not None else {}
        if not bound or any(uuid_or_none(held.get(key)) in jobs for key in bound):
            return None
        last = self.last_run_in_folder(job)
        if last is not None and last.id != job.id:
            return None
        index = self._open_row_index()
        for key in index.keys if index is not None else self.build_states():
            matches = self.row_key_matcher({str(key)})
            if any(
                matches(name) and self.binding_fits(str(key), job.id) for name in bound
            ) and not self.jobs_for_keys([key]):
                return key
        return None

    def _row_job_ids(
        self,
        keys: Collection[str],
        *,
        definitions: Iterable[CalculationDefinition] | None = None,
    ) -> set[UUID]:
        """Return the native jobs bound to the rows ``keys`` name.

        When ``definitions`` is ``None`` reads :meth:`jobs_for_removed_rows`;
        otherwise reads only those definitions through
        :meth:`_jobs_in_definitions`. A job still running counts as another
        job, since a second run in its folder would overwrite it, and so does
        an import.
        """

        jobs = (
            self.jobs_for_removed_rows(keys)
            if definitions is None
            else self._jobs_in_definitions(keys, definitions)
        )
        return {
            job.id
            for job in jobs
            if IMPORTED_JOB_TAG not in (job.tags or ()) and job.status != JobStatus.ACTIVE
        }

    def _folder_taken(self, directory: Path, together: Collection[UUID]) -> bool:
        """Return whether writing into ``directory`` would touch another job's files.

        A folder not on disk holds nothing to overwrite, and most rows have none yet.
        """

        return os.path.lexists(
            directory
        ) and self._context.job_file_cleanup.folder_used_by_another_job(
            directory, together=together
        )

    def job_may_write_folder(self, job: Job, directory: Path) -> bool:
        """Return whether ``job``'s inputs may be rewritten in ``directory``."""

        return not self._folder_taken(directory, self.folder_sharers(job))

    def directory_companions(self, job: Job) -> list[Job]:
        """Return the jobs that share ``job``'s output directory by design.

        Starting ``job`` again may clean its directory although these jobs
        also use it, instead of refusing to. Default: none.
        """

        return []

    # --- definition maintenance ---

    def sync_mappings(self, definition: CalculationDefinition) -> None:
        """Copy job bindings from definitions equivalent to ``definition`` into it.

        Workflows that keep a job mapping override this with a call to
        :func:`~mufinder.services.definition_mappings.sync_equivalent_mappings`.
        Default: nothing to sync.
        """

    def row_key_matcher(self, labels: Collection[str]) -> Callable[[object], bool]:
        """Return a predicate picking the job-mapping keys of the rows ``labels`` name.

        Default: a key matches when its string form is one of ``labels``.
        """

        return lambda key: str(key) in labels

    def binding_fits(self, key: str, raw_job_id: object) -> bool:
        """Return whether a binding of row key ``key`` to ``raw_job_id`` belongs to that row.

        Default: ``True`` (every key picked by :meth:`row_key_matcher` fits).
        Workflows whose legacy bare keys match more than one scope (Muon
        Relaxations) override this to check the bound job's charge state.
        """

        del key, raw_job_id
        return True

    def row_definitions(self) -> list[CalculationDefinition]:
        """Return the definitions whose jobs for a row are that row's own jobs.

        Default: every one of :meth:`definitions` (a reconfigured row's earlier
        definitions are the same rows).
        """

        return self.definitions()

    def _jobs_in_definitions(
        self, labels: Collection[str], definitions: Iterable[CalculationDefinition]
    ) -> list[Job]:
        """Return the jobs ``labels`` bind in ``definitions``, in order, once per job.

        Walks each definition's :attr:`mapping_name` mapping for the keys
        :meth:`row_key_matcher` picks whose binding fits (:meth:`binding_fits`).
        """

        document = self._context.document()
        if document is None or not labels:
            return []
        matchers = [(label, self.row_key_matcher({label})) for label in labels]
        jobs: list[Job] = []
        seen: set[UUID] = set()
        for definition in definitions:
            mapping = definition.parameters.get(self.mapping_name, {})
            if not isinstance(mapping, dict):
                continue
            for key, raw_job_id in mapping.items():
                if not any(
                    matches(key) and self.binding_fits(label, raw_job_id)
                    for label, matches in matchers
                ):
                    continue
                try:
                    job_id = UUID(str(raw_job_id))
                except (TypeError, ValueError):
                    continue
                job = document.jobs.get(job_id)
                if job is None or job.id in seen:
                    continue
                jobs.append(job)
                seen.add(job.id)
        return jobs

    def jobs_for_removed_rows(self, labels: Collection[str]) -> list[Job]:
        """Return the jobs the rows ``labels`` name are bound to, in every row definition.

        Walks each of :meth:`row_definitions`' :attr:`mapping_name` mappings for
        the keys :meth:`row_key_matcher` picks whose binding fits
        (:meth:`binding_fits`), in definition and mapping order, once per job.
        These are the jobs whose files and records a row removal cleans up, and
        the jobs that may share a row's folder.
        """

        return self._jobs_in_definitions(labels, self.row_definitions())

    def remove_labels_from_definition(
        self, definition: CalculationDefinition, labels: Collection[str]
    ) -> bool:
        """Drop the rows ``labels`` name from ``definition``; return whether it was deleted.

        Workflows that support row removal override this with a call to
        :func:`~mufinder.services.definition_mappings.remove_labels_from_definition`.
        """

        raise NotImplementedError

    def remove_rows(self, labels: Iterable[str]) -> tuple[UUID, ...]:
        """Template method: drop the rows ``labels`` name from every definition.

        Calls :meth:`remove_labels_from_definition` on each of
        :meth:`definitions` and returns the ids of the definitions it deleted
        because no row was left. Confirmation and job-file cleanup happen
        before this, in the window; refreshing and persisting happen after.
        """

        if self._context.document() is None:
            return ()
        removed = set(labels)
        return tuple(
            definition.id
            for definition in self.definitions()
            if self.remove_labels_from_definition(definition, removed)
        )

    # --- row removal ---

    def removal_items(self, keys: Sequence[object]) -> list[JobCleanupItem]:
        """Return the clean-up item of each row of ``keys``, in the order given.

        An item's ``jobs`` are the jobs that leave the project with the row (a
        queued or running one is cancelled first); an item with no jobs is a
        row whose job, if any, stays. Its ``key`` is the page's handle on the
        row, for :meth:`removed_row_name`, :meth:`removal_status` and
        :meth:`drop_removed_rows`. A row may have several items (one per job
        folder), all with its key: it goes only when every one of them does.
        Called without a project too, when the rows just leave the page.
        """

        raise NotImplementedError

    def cancelled_job_count(self, keys: Sequence[object]) -> int:
        """Return how many queued or running jobs removing the rows of ``keys`` cancels.

        For the page's confirmation: the jobs of the rows' :meth:`removal_items`
        that are queued or running, each once, whether or not a row shows it.
        These are the jobs :meth:`remove_keys` cancels.
        """

        return sum(
            job.status == JobStatus.ACTIVE for item in self.removal_items(keys) for job in item.jobs
        )

    def submitted_job_count(self, keys: Sequence[object]) -> int:
        """Return how many submitted jobs removing the rows of ``keys`` removes.

        Counts every non-``DEFINED`` job in :meth:`removal_items`, each once,
        whether or not the table currently displays it (for example UEP jobs on
        other source structures).
        """

        return sum(
            job.status != JobStatus.DEFINED
            for item in self.removal_items(keys)
            for job in item.jobs
        )

    def removal_note(self, keys: Sequence[object]) -> str:
        """Return what removing the rows of ``keys`` does beyond them and their jobs, or ``""``.

        For the page's confirmation and its scope question. A relaxation job
        that leaves the project leaves every analysis holding it, which clears
        that analysis's grouping and its Muon Sites summary pin
        (:func:`~mufinder.services.analysis_workspaces.relaxation_removal_note`).
        A job that may still have output on its cluster gets a warning like
        the one ``Dismiss`` gives
        (:func:`~mufinder.services.job_monitoring.removal_unretrieved_note`).
        """

        jobs = [job for item in self.removal_items(keys) for job in item.jobs]
        document = self._context.document()
        analyses = (
            relaxation_removal_note(document, [job.id for job in jobs])
            if has_analysis_workspaces(document)
            else ""
        )
        return " ".join(part for part in (analyses, removal_unretrieved_note(jobs)) if part)

    def row_removal_items(
        self,
        keys: Sequence[object],
        row_jobs: Callable[[str], Iterable[tuple[Job, Path | None]]],
        *,
        row_name: Callable[[str], str] = str,
    ) -> list[JobCleanupItem]:
        """Return one clean-up item per job of each row of ``keys``, in the order given.

        For a :meth:`removal_items` whose rows are string keys: ``row_jobs(key)``
        gives each job of the row with the folder its moved files go under, and
        ``row_name(key)`` names the row. A job two rows share goes with the
        first. A row with no job has one item with no jobs. Every item has the
        row's key.
        """

        cleanup = self._context.job_file_cleanup
        items: list[JobCleanupItem] = []
        seen: set[UUID] = set()
        for raw_key in keys:
            key = str(raw_key)
            label = row_name(key)
            jobs = [(job, root) for job, root in row_jobs(key) if job.id not in seen]
            seen.update(job.id for job, _root in jobs)
            if not jobs:
                items.append(JobCleanupItem(label=label, key=key))
            items.extend(
                cleanup.plan_item([job], label=label, key=key, archive_root=root)
                for job, root in jobs
            )
        return items

    def removed_row_name(self, item: JobCleanupItem) -> str:
        """Return how the file question and the failure warning name ``item``'s row.

        Default: the item's label.
        """

        return item.label

    def removal_status(self, removed: Sequence[JobCleanupItem], count: int) -> str:
        """Return the status message of a removal whose rows ``removed`` went.

        ``count`` is how many rows went: one per row of ``removed`` (distinct
        keys), and the rows the page drops alongside them (:meth:`remove_keys`).
        Called once the rows' job records are deleted and before the rows
        leave the page and their definitions, so a job a row left stays
        bound to it. Default: ``count`` in :attr:`removed_entry_noun`.
        """

        return f"Removed {plural(count, *self.removed_entry_noun)}"

    def drop_removed_rows(self, removed: Sequence[JobCleanupItem]) -> None:
        """Drop the rows ``removed`` from the page and its definitions.

        Without a project, from the page only. A page whose rows are labels may
        drop them from its definitions through :meth:`remove_rows`. A page that
        saves here does so through :meth:`autosave_after_removal`.
        """

        raise NotImplementedError

    def remove_keys(self, keys: Sequence[object], rows_alongside: int = 0) -> None:
        """Remove the rows of ``keys`` with their jobs: the one row-removal procedure.

        The page has already confirmed the removal. Each row is one of
        :meth:`removal_items`, in the order given, and its jobs and files are
        dealt with through :meth:`clean_up_removed_rows`: every file question
        is asked before anything changes, and ``Cancel`` at any of them keeps
        every row, its jobs (still queued or running) and its files. Each row
        whose clean-up went leaves the page (:meth:`drop_removed_rows`); a row
        whose files could not be updated stays. Then the Job Dashboard and the
        page refresh, whether or not a row went, and the status bar reports
        the removal (:meth:`removal_status`, followed by ``; autosave failed``
        when the last save during the removal, :meth:`autosave_after_removal`,
        failed). Without a project the rows just leave the page.

        ``keys`` holds one key per table row: a key two rows share (a saved
        repeated label) is given once for each and goes once, counted as both.
        ``rows_alongside`` counts the rows with no key that the page drops
        itself once any row of ``keys`` goes (a repeated or unreadable sweep
        value, a row without a label): the questions and the status count them
        among the rows being removed.
        """

        if not keys:
            return
        try:
            items = self.removal_items(_distinct(keys))
            if self._context.document() is None:
                self.drop_removed_rows(items)
                return
            counts = _key_counts(keys)
            self._removal_save_failed = False

            def table_rows(row: JobCleanupItem) -> int:
                # On the row pages an item's key is its key as given; elsewhere one row each.
                try:
                    return counts.get(row.key, 1)
                except TypeError:
                    return 1

            outcome = self.clean_up_removed_rows(
                items, rows_alongside=rows_alongside, table_rows=table_rows
            )
            if outcome.cancelled:
                return
            # A row with an item that failed stays, with what is left of its jobs.
            groups = _row_groups(items)
            row_of = {id(item): index for index, group in enumerate(groups) for item in group}
            failed = {row_of[id(failure.item)] for failure in outcome.failures}
            removed = [item for item in outcome.cleaned if row_of[id(item)] not in failed]
            went = {row_of[id(item)] for item in removed}
            # Some of a row's jobs may have gone though the row stays: still reported.
            status = (
                self.removal_status(
                    removed, sum(table_rows(groups[row][0]) for row in went) + rows_alongside
                )
                if removed
                else f"Removed no {self.removed_entry_noun[1]}"
            )
            if removed:
                self.drop_removed_rows(removed)
            # Even when every row stayed: a job may have been cancelled.
            self._context.refresh_jobs_table()
            self.refresh_view()
            if outcome.cleaned:
                self._context.report_cleanup_outcome(
                    self.with_removal_save_failure(self.with_jobs_left_active(status)), outcome
                )
        except BlockingCallCancelled:
            return
        except Exception as exc:
            self._context.report_action_error("removing rows", exc)

    def clean_up_removed_rows(
        self,
        items: Sequence[JobCleanupItem],
        *,
        rows_alongside: int = 0,
        table_rows: Callable[[JobCleanupItem], int] | None = None,
    ) -> JobCleanupOutcome:
        """Deal with the jobs and files of the rows ``items`` remove; return the outcome.

        A row's items come together in ``items``, all with its key. Each row
        whose folder holds files asks what to do with them, all before
        anything changes; ``Cancel`` at any of them changes nothing. When
        several rows go (each row counted as ``table_rows(its first item)``
        table rows, one by default, and ``rows_alongside``, see
        :meth:`remove_keys`) each question says which of them it is about and
        ``Cancel`` keeps them all; when more than one folder may be asked about
        it offers ``Delete all`` / ``Move all``. Then the folders of every row
        with a queued or running job are checked
        (``JobFileCleanup.file_update_error``); a row whose folder fails it
        keeps its jobs running, its files and its records. Then the queued or
        running jobs of the other rows are cancelled together, in one request,
        so a slot a running job frees cannot start a queued job being removed
        (a row whose folder was not on disk when it was asked about, or holds
        the archive folder another row's files move into, has its jobs
        cancelled at its turn). Then, row by row, an item's files are deleted or moved and
        its jobs' records deleted. A cancelled job whose cancellation is not yet
        confirmed keeps its record, bound to no row, until it is
        (``JobFileCleanup.awaits_removal``). A row whose files cannot be updated is
        warned about and keeps its jobs; the others still go.
        """

        context = self._context
        weight = table_rows or (lambda _row: 1)
        # Read before any question: what the rows showed when the user chose to remove them.
        active = {
            id(item): [job for job in item.jobs if job.status == JobStatus.ACTIVE] for item in items
        }
        # Each item's row's place among the rows being removed, and the items to check.
        positions: dict[int, int] = {}
        checked: set[int] = set()
        counted = 0
        for group in _row_groups(items):
            positions.update((id(item), counted + 1) for item in group)
            counted += weight(group[0])
            if any(active[id(item)] for item in group):
                checked.update(id(item) for item in group)
        total = counted + rows_alongside
        folders = sum(item.directory is not None for item in items)

        self._removal_jobs_left_active = 0

        def cancel_if_active(going: list[JobCleanupItem]) -> None:
            # In one request: a running job it stops cannot free a slot for a queued one.
            if jobs := dedupe_jobs([job for item in going for job in active.get(id(item), ())]):
                rows = sum(
                    any(active.get(id(item)) for item in group) for group in _row_groups(going)
                )
                left = context.cancel_jobs(jobs, removing_rows=rows)
                self._removal_jobs_left_active += left or 0

        outcome = self._context.job_file_cleanup.execute(
            list(items),
            choose_disposition=lambda item: self._ask_removal_file_disposition(
                item, position=positions[id(item)], total=total, apply_all=folders > 1
            ),
            stop_on_error=False,
            before_going=cancel_if_active,
            check_first=lambda item: id(item) in checked,
            # A cancelled job's record waits until the cancellation is confirmed, and so
            # does one an earlier cancel left awaiting its cluster's answer.
            wait_for={
                *(job.id for jobs in active.values() for job in jobs),
                *(job.id for item in items for job in item.jobs if awaits_cluster_answer(job)),
            },
        )
        for failure in outcome.failures:
            context.show_warning(
                "File cleanup failed",
                f"Could not update files for {self.row_noun} "
                f"{self.removed_row_name(failure.item)}:\n{failure.reason}",
            )
        # A row with an item that failed stays: the jobs of its other items went.
        failed = [failure.item.key for failure in outcome.failures]
        if kept_partly := [item for item in outcome.cleaned if item.key in failed]:
            self.rows_kept_partly(kept_partly)
        return outcome

    def rows_kept_partly(self, cleaned: Sequence[JobCleanupItem]) -> None:
        """Deal with rows that stay although the jobs of ``cleaned`` went.

        Called by :meth:`clean_up_removed_rows` when a row's other item could
        not be cleaned up: the jobs of ``cleaned`` are gone from the project
        and from disk while the row stays. Default: nothing. A page that saves
        here does so through :meth:`autosave_after_removal`.
        """

    def autosave_after_removal(self) -> None:
        """Save the project after a row removal, saying so when the save fails.

        During :meth:`remove_keys` the removal's status replaces that message,
        so when this was the removal's last save, that status says it failed.
        A page saves during a removal through this method only.
        """

        saved = self._context.persist_ui_state(failure_message=self.removal_autosave_failure)
        self._removal_save_failed = saved is False

    def with_jobs_left_active(self, status: str) -> str:
        """Return a removal's ``status``, saying how many jobs the user chose to leave active.

        Those are the jobs whose cancel the user declined at ``Cancel``'s
        reconnect question (:meth:`clean_up_removed_rows`); their rows went,
        and they stay active in the Job Dashboard.
        """

        left = self._removal_jobs_left_active
        if not left:
            return status
        return f"{status}; left {plural(left, 'job')} active in the Job Dashboard"

    def with_removal_save_failure(self, status: str) -> str:
        """Return a removal's ``status``, followed by ``; autosave failed`` when its last save failed.

        The save is :meth:`autosave_after_removal`'s. The status replaces that
        save's failure message, so it says so itself, before the folder counts.
        :meth:`remove_keys` starts with no failed save; a removal procedure of a
        page's own calls this only once it has saved through that method.
        """

        return f"{status}; autosave failed" if self._removal_save_failed else status

    def _ask_removal_file_disposition(
        self, item: JobCleanupItem, *, position: int, total: int, apply_all: bool
    ) -> str | None:
        """Ask about the files of ``item``, the row ``position`` of the ``total`` being removed.

        ``apply_all`` offers ``Delete all`` / ``Move all``, for when more than
        one folder may be asked about.
        """

        # Asked only about an item whose files are on disk.
        directory: Path = item.directory  # type: ignore[assignment]
        noun = self.row_noun
        several = total > 1
        where = f" ({position} of {total} being removed)" if several else ""
        return self._context.prompt_job_file_disposition(
            title=f"Remove {noun} with files",
            text=(
                f"{noun.capitalize()} {self.removed_row_name(item)}{where} "
                f"has associated files in {directory.name}."
            ),
            keep_text=(
                f"or 'Cancel' to keep every {noun} being removed, with its job and files."
                if several
                else f"or 'Cancel' to keep the {noun} entry."
            ),
            include_apply_all=apply_all,
        )

    # --- submission contract ---

    def normalize(self, value: object) -> object:
        """Return a canonical key for a raw selection value."""

        raise NotImplementedError

    def build_states(self) -> Mapping[object, object]:
        """Return the current per-key runtime states for this workflow."""

        raise NotImplementedError

    def is_ready(self, states: Mapping[object, object], key: object) -> bool:
        """Return whether ``key`` can be materialized and submitted."""

        return workflow_row_state_is_ready(states, key)

    def jobs_for_keys(self, keys: list[object]) -> list[Job]:
        """Return already-existing jobs for the selected keys."""

        raise NotImplementedError

    def reveal_job(self, job_id: UUID) -> None:
        """Bring the part of the page that holds ``job_id``'s row on show.

        Called before :meth:`key_for_job` when the Job Dashboard opens a job on
        its page. A page with one table has nothing to bring on show; a
        convergence page shows the tab of the sweep holding the job.
        """

        del job_id

    def is_orphan_row_key(self, key: object) -> bool:
        """Return whether ``key`` names a read-only orphaned result or job row.

        Default: ``False`` so literal user row labels such as ``job:1`` or
        ``result:1`` are never misclassified as orphaned rows. Workflows that
        render orphaned rows override this.
        """

        del key
        return False

    def key_for_job(self, job_id: UUID) -> object | None:
        """Return the key of the row bound to ``job_id``, or ``None`` when no row is.

        Inside :meth:`answering_rows_once` the answer comes from the block's row index.
        """

        if (index := self._open_row_index()) is not None:
            if job_id in index.bound:
                return index.bound[job_id]
            # Rows whose states leave a job out: only a job some row holds needs a row-by-row read.
            if index.held is None:
                index.held = {job.id for job in self.jobs_for_keys(list(index.keys))}
            if job_id not in index.held:
                return None
            # Rows in order up to the first that holds it, each row read once per block.
            for key in index.keys:
                if key not in index.jobs_by_key:
                    index.jobs_by_key[key] = {job.id for job in self.jobs_for_keys([key])}
                if job_id in index.jobs_by_key[key]:
                    return key
            return None
        states = self.build_states()
        for key, state in states.items():
            if getattr(state, "job_id", None) == job_id:
                return key
        # A workflow's states may leave out a bound job; ``jobs_for_keys`` still finds it.
        for key in states:
            if any(job.id == job_id for job in self.jobs_for_keys([key])):
                return key
        return None

    @contextmanager
    def answering_rows_once(self) -> Iterator[None]:
        """Answer every row lookup in the block from one read of the rows.

        :meth:`key_for_job` and :meth:`earlier_row_for_job` otherwise build the
        row states, and read each row's jobs, on every call, so a Job Dashboard
        redraw asking about every job would cost jobs x rows. In the block the
        states are built on the first lookup and each row's jobs read at most
        once; the index is dropped when the outermost block ends, so no lookup
        outside a block reads it. The binding copies a read makes
        (:meth:`sync_mappings`) are the same however often it runs; otherwise
        only for code that adds, removes or rebinds no row or job in the block.
        """

        self._row_lookup_depth += 1
        try:
            yield
        finally:
            self._row_lookup_depth -= 1
            if self._row_lookup_depth == 0:
                self._clear_row_index()

    def _clear_row_index(self) -> None:
        """Drop any row index built for the just-closed :meth:`answering_rows_once` block."""

        self._row_index = None

    def _open_row_index(self) -> _RowIndex | None:
        """Return the open :meth:`answering_rows_once` block's row index, or ``None`` outside one."""

        if self._row_lookup_depth == 0:
            return None
        if self._row_index is None:
            states = self.build_states()
            bound: dict[UUID, object] = {}
            for key, state in states.items():
                if (job_id := getattr(state, "job_id", None)) is not None:
                    bound.setdefault(job_id, key)
            self._row_index = _RowIndex(keys=tuple(states), bound=bound)
        return self._row_index

    def relaxed_structure_export(self, key: object) -> RelaxedStructureExport:
        """Return ``key``'s relaxed structure for export, or why it has none.

        Resolves the row's job through :meth:`jobs_for_keys`, so only a
        relaxation workflow's completed jobs ever have one (see
        :func:`~mufinder.services.structure_export.relaxed_structure_export_for_job`).
        Called live each time a row menu opens.
        """

        jobs = self.jobs_for_keys([key])
        return relaxed_structure_export_for_job(self._context.document(), jobs[0] if jobs else None)

    def job_files_exports(self, keys: Sequence[object]) -> list[JobFilesExport]:
        """Return the CASTEP files of the jobs behind ``keys``, one entry per job.

        Rows without a job yet contribute nothing. Called live each time a row
        menu opens, for Open Containing Folder and Export Inputs/Outputs….
        """

        return [
            job_files_export(
                job, self._context.job_output_directory(job), self._context.job_seed_name(job)
            )
            for job in self.jobs_for_keys(list(keys))
        ]

    def save_materialized(self, jobs: Sequence[Job], *, failure_message: str) -> None:
        """Save the project after an accepted submission or a ``materialize`` wrote ``jobs``.

        Only when anything is unsaved, whether the write made it (a new job or
        mapping, a job returned to ``defined``) or it was there before; with no
        ``jobs`` nothing is saved. Rewritten input files are on disk already
        and need no save.
        """

        document = self._context.document()
        if not jobs or document is None:
            return
        if self._context.project_service.unsaved_changes(document) is UnsavedChanges.NONE:
            return
        self._context.persist_ui_state(failure_message=failure_message)

    def pre_submit_check(self, keys: list[object]) -> bool:
        """Return whether submission may proceed. Default: always."""

        return True

    def store_shown_configuration(self, keys: Sequence[object]) -> bool:
        """Store the configuration the page shows, as its ``Run`` does before submitting ``keys``.

        A page that keeps a ``Configure…`` edit until its rows run (the row,
        relaxation and sweep pages) stores it here, after the checks its
        ``Run`` makes (each warns). Returns whether to go on and submit.
        Default: nothing to store, as on a page whose ``Configure…`` stores
        each edit when it is made.
        """

        del keys
        return True

    def run_rows(
        self,
        keys: Sequence[object],
        *,
        target: Literal["local", "cluster"],
        default_cluster_name: str | None = None,
    ) -> bool:
        """Run rows ``keys`` on ``target`` as the page's ``Run`` does; return whether any was submitted.

        :meth:`store_shown_configuration`, then :meth:`submit`, so a row edited
        and not run since runs with its edit, and whether its job can continue
        is decided on the row as shown. The Job Dashboard's ``Resubmit…`` runs
        a job's row through this. A refused configuration stops here, with no
        :meth:`submit` to clear ``_configure_refused``, so it is cleared here.
        """

        self._last_submit_dispatched = False
        if not self.store_shown_configuration(keys):
            self._configure_refused = False
            return False
        self._resubmitting = True
        try:
            self.submit(list(keys), target=target, default_cluster_name=default_cluster_name)
        finally:
            self._resubmitting = False
        return self._last_submit_dispatched

    def completed_jobs_to_run_again(self, plan: WorkflowSubmissionPlan) -> list[Job]:
        """Return the plan's completed jobs that start again, replacing their results.

        A completed job never runs again unless its controller names it here:
        Quantum Corrections and Hyperfine Coupling name the jobs of their
        ``edited`` rows. They go to
        :meth:`submit`'s run-again plan as start-again jobs, so nothing changes
        until the submission dialog is accepted. Default: none.
        """

        return []

    def submission_groups(self, jobs: list[Job]) -> list[tuple[list[Job], dict[str, object]]]:
        """Split jobs into ``(group, extra-submit-kwargs)`` tuples.

        Default: one group, no extras. Workflows that submit heterogeneous
        job sets (e.g. muon relaxation charge-state groups, or quantum jobs
        that pass ``task_farming_for_job``) override this later.
        """

        return [(jobs, {})]

    def submit(
        self,
        values: list[object],
        *,
        target: Literal["local", "cluster"],
        default_cluster_name: str | None = None,
    ) -> None:
        """Template method: plan the submission and dispatch each group.

        A ``Run`` whose configuration the page just refused (``_configure_refused``)
        submits nothing. Then ``pre_submit_check`` → coordinator plan → if no jobs,
        ``show_info(no_ready_message)`` → else submit each
        :meth:`submission_groups` group via the local/cluster backend.

        A row whose job ended (failed, stopped or cancelled) is submittable, and
        so is a completed job :meth:`completed_jobs_to_run_again` names.
        ``prepare_jobs_for_resubmission`` decides how those jobs run again
        (continued from their previous run's files or started again) without
        changing anything, and the plan goes to the backend as ``run_again``.

        No job is created before the submission is accepted: the plan holds
        each row's existing job, or a planned one (:meth:`plan_jobs`), and
        nothing is written. The backends call :meth:`accept_submission`
        (``on_accepted``) once the dialog is accepted and every refusal is
        past; that writes the jobs going ahead, adopts the planned ones, clears
        the start-again jobs' previous output, writes the held "Configured …"
        records, applies the run-again plan and saves, all on the very job
        objects the plan holds, so no duplicate job is created for a row. A
        cancelled or refused submission changes nothing. The planned jobs are
        forgotten when the submission ends, accepted or not.

        ``default_cluster_name`` preselects a cluster in the cluster submission
        dialog, as the Job Dashboard's ``Resubmit…`` does with a job's own
        cluster; ``None`` leaves the last-used one.
        """

        action = "submitting local jobs" if target == "local" else "submitting cluster jobs"
        keys = list(values)
        self._last_submit_dispatched = False
        if self._configure_refused:
            self._configure_refused = False
            return
        try:
            if not self.pre_submit_check(keys):
                return
            self._submit(keys, target=target, default_cluster_name=default_cluster_name)
        except BlockingCallCancelled:
            return
        except JobNameTooLongError as exc:
            self._context.show_warning("Job name too long", str(exc))
        except OSError as exc:
            if path_too_long(exc):
                self._context.show_warning("Job name too long", _ENAMETOOLONG_WARNING)
            else:
                self._context.report_action_error(action, exc)
        except Exception as exc:
            self._context.report_action_error(action, exc)
        finally:
            self.clear_planned()

    def _submit(
        self,
        keys: list[object],
        *,
        target: Literal["local", "cluster"],
        default_cluster_name: str | None,
    ) -> None:
        plan = self._context.submission_coordinator.submission_plan(
            keys,
            normalize=self.normalize,
            build_states=self.build_states,
            jobs_for_values=self.jobs_for_keys,
            plan_values=self.plan_jobs,
            is_ready=self.is_ready,
        )
        if not plan.has_jobs:
            self._context.show_info("No ready jobs", self.no_ready_message)
            return

        replacing = {job.id for job in self.completed_jobs_to_run_again(plan)}
        # Before anything runs again: a job left in another job's folder keeps its record as it is.
        startable = [
            job
            for job in plan.jobs
            if job.status in {JobStatus.DEFINED, JobStatus.ENDED} or job.id in replacing
        ]
        free = {job.id for job in self._context.jobs_free_to_start(startable)}
        refused = {job.id for job in startable} - free
        if refused:
            plan = replace(plan, jobs=tuple(job for job in plan.jobs if job.id not in refused))
            if not plan.has_jobs:
                return

        startable_before = {
            job.id: (job.status, job.id in replacing) for job in startable if job.id in free
        }
        started_document = self._context.document()
        known_in_document = (
            {job.id for job in plan.jobs if job.id in started_document.jobs}
            if started_document is not None
            else set()
        )

        ended_jobs = [
            job
            for job in plan.jobs
            if job.status == JobStatus.ENDED
            or (job.status == JobStatus.COMPLETED and job.id in replacing)
        ]
        # A ready job that would resume from a checkpoint (an earlier job of its row
        # ran in its folder) is decided on as an ended job is.
        resuming = [
            job
            for job in plan.jobs
            if job.status == JobStatus.DEFINED and self._resumes_from_checkpoint(job, target)
        ]
        run_again: RunAgainPlan | None = None
        if ended_jobs or resuming:
            run_again = self._context.prepare_jobs_for_resubmission(
                [*ended_jobs, *resuming], target=target
            )
            if run_again is None:
                return

        backend = (
            self._context.submit_jobs_locally
            if target == "local"
            else self._context.submit_jobs_on_cluster
        )
        groups = self.submission_groups(list(plan.jobs))
        initial_keys: dict[UUID, object] | None = None
        if len(groups) > 1:
            initial_keys = self._snapshot_group_keys(
                [job for later_group, _extras in groups[1:] for job in later_group]
            )
        if target == "cluster" and default_cluster_name:
            groups = [
                (group, {"default_cluster_name": default_cluster_name, **extras})
                for group, extras in groups
            ]
        if run_again is not None:
            groups = [
                (group, {**extras, "run_again": run_again})
                if any(job.id in run_again.job_ids for job in group)
                else (group, extras)
                for group, extras in groups
            ]
        on_accepted = partial(self.accept_submission, list(plan.ready_values), run_again)
        groups = [(group, {**extras, "on_accepted": on_accepted}) for group, extras in groups]
        skipped = self.skipped_row_count(
            plan, run_again.job_ids if run_again is not None else frozenset()
        )
        self._context.set_submitted_rows(plan.ready_values)
        try:
            for index, (group, extras) in enumerate(groups):
                if index > 0 or run_again is not None:
                    checked = self._remaining_group_jobs(
                        group,
                        started_document=started_document,
                        startable_before=startable_before,
                        known_in_document=known_in_document,
                        initial_keys=initial_keys if index > 0 else None,
                    )
                    if checked is None:
                        return
                    if not checked:
                        continue
                    group = checked
                    if (
                        "run_again" in extras
                        and run_again is not None
                        and not any(job.id in run_again.job_ids for job in group)
                    ):
                        extras = {k: v for k, v in extras.items() if k != "run_again"}
                # The backends report what they submitted in the status bar. When
                # the selection also held rows that were not ready, the last
                # group's message says how many were left out, so a "Run All" or a
                # mixed selection never looks as if it covered every row.
                if skipped and index == len(groups) - 1 and "success_message" not in extras:
                    extras = {**extras, "success_message": _success_message(skipped)}
                self._last_accept_kept_jobs = False
                result = backend(group, **extras)
                if isinstance(result, bool):
                    group_submitted = result
                elif isinstance(result, int):
                    group_submitted = result > 0
                else:
                    group_submitted = self._last_accept_kept_jobs
                if group_submitted:
                    self._last_submit_dispatched = True
        finally:
            self._context.set_submitted_rows(())

    def _snapshot_group_keys(self, jobs: Sequence[Job]) -> dict[UUID, object]:
        """Record each later-group job's row key before group 0 opens a dialog."""

        keys: dict[UUID, object] = {}
        existing: list[Job] = []
        for job in jobs:
            if (planned := self._planned.get(job.id)) is not None:
                keys[job.id] = planned.key
            else:
                existing.append(job)
        if existing:
            with self.answering_rows_once():
                for job in existing:
                    key = self.key_for_job(job.id)
                    if key is None:
                        key = self.earlier_row_for_job(job)
                    if key is not None:
                        keys[job.id] = key
        return keys

    def _remaining_group_jobs(
        self,
        group: Sequence[Job],
        *,
        started_document: ProjectDocument | None,
        startable_before: Mapping[UUID, tuple[JobStatus, bool]],
        known_in_document: Collection[UUID],
        initial_keys: Mapping[UUID, object] | None,
    ) -> list[Job] | None:
        """Filter out jobs whose row or state changed since ``_submit`` began; report any skipped.

        Re-validates surviving jobs in a loop after showing a refusal notice,
        because the notice opens a nested Qt event loop during which another
        job can change state or the project can switch. Returns ``None`` when
        the project closed or changed.
        """

        pending = list(group)
        while True:
            current_doc = self._context.document()
            if started_document is not None and current_doc is not started_document:
                return None
            states: Mapping[object, object] | None = None
            bound_planned_keys: set[object] | None = None

            def row_states() -> Mapping[object, object]:
                nonlocal states
                if states is None:
                    states = self.build_states()
                return states

            def planned_row_has_bound_job(key: object, state: object | None) -> bool:
                nonlocal bound_planned_keys
                if getattr(state, "job_id", None) is not None:
                    return True
                if bound_planned_keys is None:
                    current_states = row_states()
                    unchecked: list[object] = []
                    seen_unchecked: set[object] = set()
                    for item in pending:
                        if item.id not in startable_before or item.id not in self._planned:
                            continue
                        item_key = initial_keys.get(item.id) if initial_keys is not None else None
                        if (
                            item_key is None
                            or item_key in seen_unchecked
                            or item_key not in current_states
                            or getattr(current_states.get(item_key), "job_id", None) is not None
                        ):
                            continue
                        seen_unchecked.add(item_key)
                        unchecked.append(item_key)
                    bound_planned_keys = set()
                    if unchecked:
                        bound_jobs = self.jobs_for_keys(unchecked)
                        if bound_jobs:
                            if len(unchecked) == 1:
                                bound_planned_keys.add(unchecked[0])
                            else:
                                unmatched = False
                                for bound_job in bound_jobs:
                                    bound_key = self.key_for_job(bound_job.id)
                                    if bound_key is not None:
                                        bound_planned_keys.add(bound_key)
                                    else:
                                        unmatched = True
                                if unmatched:
                                    for candidate_key in unchecked:
                                        if (
                                            candidate_key not in bound_planned_keys
                                            and self.jobs_for_keys([candidate_key])
                                        ):
                                            bound_planned_keys.add(candidate_key)
                return key in bound_planned_keys

            remaining: list[Job] = []
            skipped: list[tuple[Job, Job | None, bool, object | None, bool, bool, bool]] = []
            with self.answering_rows_once():
                for job in pending:
                    before = startable_before.get(job.id)
                    if before is None:
                        remaining.append(job)
                        continue
                    _initial_status, was_replacing = before
                    initial_key = initial_keys.get(job.id) if initial_keys is not None else None
                    if (
                        job.id in known_in_document
                        and current_doc is not None
                        and job.id not in current_doc.jobs
                    ):
                        if initial_key is not None:
                            current_states = row_states()
                            skipped.append(
                                (
                                    job,
                                    None,
                                    initial_key in current_states,
                                    current_states.get(initial_key),
                                    False,
                                    False,
                                    False,
                                )
                            )
                        else:
                            skipped.append((job, None, True, None, False, False, False))
                        continue
                    if job.status == JobStatus.ACTIVE or (
                        job.status == JobStatus.COMPLETED and not was_replacing
                    ):
                        skipped.append((job, job, False, None, False, False, False))
                        continue
                    if initial_key is not None:
                        if job.id in self._planned:
                            current_states = row_states()
                            row_present = initial_key in current_states
                            state = current_states.get(initial_key)
                            ready = row_present and self.is_ready(current_states, initial_key)
                            has_bound_job = row_present and planned_row_has_bound_job(
                                initial_key, state
                            )
                            if not row_present or not ready or has_bound_job:
                                skipped.append(
                                    (
                                        job,
                                        job,
                                        row_present,
                                        state,
                                        False,
                                        has_bound_job,
                                        not ready,
                                    )
                                )
                                continue
                        else:
                            current_key = self.key_for_job(job.id)
                            if current_key is None:
                                current_key = self.earlier_row_for_job(job)
                            orphan_row = current_key is not None and self.is_orphan_row_key(
                                current_key
                            )
                            if current_key is None or orphan_row:
                                current_states = row_states()
                                skipped.append(
                                    (
                                        job,
                                        job,
                                        initial_key in current_states,
                                        current_states.get(initial_key),
                                        orphan_row,
                                        False,
                                        False,
                                    )
                                )
                                continue
                    remaining.append(job)
            if not skipped:
                return remaining
            charges = job_charge_states(current_doc, [item[0] for item in skipped])
            refusals = [
                changed_job_refusal(
                    job_display_label(item_job, charges),
                    job=current,
                    row_state=row_state,
                    row_present=row_present,
                    site_ineligible=orphan_row,
                    row_has_another_job=row_has_another_job,
                    row_not_ready=row_not_ready,
                )
                for (
                    item_job,
                    current,
                    row_present,
                    row_state,
                    orphan_row,
                    row_has_another_job,
                    row_not_ready,
                ) in skipped
            ]
            title = "Jobs not resubmitted" if self._resubmitting else "Jobs not started"
            verb = "resubmitted" if self._resubmitting else "started"
            self._context.show_info(
                title,
                changed_jobs_refusal_message(refusals, action_verb=verb),
            )
            if started_document is not None and self._context.document() is not started_document:
                return None
            if not remaining:
                return []
            pending = remaining

    def _resumes_from_checkpoint(self, job: Job, target: Literal["local", "cluster"]) -> bool:
        """Return whether ready ``job``, run on ``target``, would resume from a checkpoint.

        Run locally, from a ``.check`` file in its folder. On a cluster only the
        ``.cell`` and ``.param`` are uploaded and a new job gets a new remote
        folder, so only a job made ready to continue in its own remote folder
        resumes there.
        """

        if not job_resumes_from_checkpoint(job):
            return False
        if target == "cluster":
            return bool((job.remote_directory or "").strip())
        folder = self._context.job_output_directory(job)
        if folder is None:
            return False
        return (folder / f"{self._context.job_seed_name(job)}.check").exists()

    @staticmethod
    def skipped_row_count(
        plan: WorkflowSubmissionPlan, running_again: Collection[UUID] = frozenset()
    ) -> int:
        """Return how many requested rows the submission will leave out.

        Each requested row contributes at most one job to the plan, and the
        backends submit ``DEFINED`` jobs and the ended jobs ``running_again``
        names, so the rows left out are those with no job in the plan (not
        ready, nothing to materialize) or whose job is in another state (active
        or completed).
        """

        submittable = sum(
            1
            for job in plan.jobs
            if job.status == JobStatus.DEFINED
            or (job.status in RUN_AGAIN_STATES and job.id in running_again)
        )
        return max(0, len(plan.ordered_values) - submittable)

    # --- result contract ---

    def handles_job(self, job: Job) -> bool:
        """Return whether this controller owns ``job`` for result dispatch."""

        return job.calc_type in self.calc_types

    def validate_artifacts(
        self,
        job: Job,
        parsed: CastepResult,
        run: CalculationRun,
        artifacts: ParsedJobArtifacts,
    ) -> str | None:
        """Return why a completed ``job`` must fail before any result is built.

        Called once per completion, through :func:`validate_controller_artifacts`,
        after the job-finished handler has resolved the run and before
        :meth:`build_result`. A non-``None`` return is the failure message the
        handler passes to the job-failure path; ``None`` lets the result be
        built. Overrides read the pre-parsed ``artifacts`` carrier (missing-file
        flags and error strings) and never re-read a file the carrier holds.

        Default: ``None`` (every completion is accepted).
        """

        return None

    def build_result(
        self,
        job: Job,
        parsed: CastepResult,
        run: CalculationRun,
        artifacts: ParsedJobArtifacts,
    ) -> ControllerResult:
        """Return payload/file/structure additions for a completed job.

        ``artifacts`` carries the job's secondary outputs (relaxed cell, phonon,
        transition state) parsed **once** on the runner worker thread. Overriding
        controllers consume them instead of re-reading disk. This controller's
        :meth:`validate_artifacts` has already accepted the completion, so
        whatever it checks is present when dispatch reaches here.

        Default: empty :class:`ControllerResult` (base payload only). Cutoff
        convergence uses the default; workflows that derive structures or mutate
        the document (relaxation, muon sites) override this.
        """

        return ControllerResult()

    # --- view contract ---

    def refresh_view(self) -> None:
        """Re-render this workflow's runtime view from current state.

        Default: no-op. Concrete controllers override this to push current
        document and job state into their widget.
        """

    def sync_dashboard_jobs(self, full_flush: PerfTrace | None) -> None:
        """Skip the lightweight pass when a full view refresh will supply its states."""
        if full_flush is not None and not self.refreshes_on_dashboard_sync:
            return
        with PerfTrace.detail(full_flush, f"sync_{self.route}"):
            self.refresh_job_states()

    def refresh_after_dashboard(self, current_page: object, trace: PerfTrace) -> None:
        """Update a downstream workflow after the dashboard has synced its jobs."""
        self.refresh_view()

    def refresh_job_states(self) -> None:
        """Show the job states a Job Dashboard sync reports, as a job starts or a check lands.

        Default: :meth:`refresh_view` where ``refreshes_on_dashboard_sync`` is set,
        nothing otherwise. A workflow whose full refresh is too heavy for every
        sync, but whose view shows other workflows' jobs, refreshes just that part.
        """

        if self.refreshes_on_dashboard_sync:
            self.refresh_view()

    def clear_runtime_state(self) -> None:
        """Clear runtime state shown by this workflow's view when no project is open.

        Default: delegates to :meth:`refresh_view`, which clears source-table
        views when the document is ``None``. Row-table and sweep controllers
        override this to reset their table's runtime states directly.
        """

        self.refresh_view()

    def close_dialogs(self) -> None:
        """Close any non-modal dialogs owned by this workflow controller.

        Default: no-op. Controllers with floating analysis windows (UEP,
        Quantum Corrections) override this to close them on project change or
        window shutdown.
        """


def _row_groups(items: Sequence[JobCleanupItem]) -> list[list[JobCleanupItem]]:
    """Return ``items`` in rows: each run of items with one ``key``, in order.

    A page's :meth:`~WorkflowJobController.removal_items` gives a row's items together.
    """

    groups: list[list[JobCleanupItem]] = []
    for item in items:
        if groups and groups[-1][0].key == item.key:
            groups[-1].append(item)
        else:
            groups.append([item])
    return groups


def _distinct(keys: Sequence[object]) -> list[object]:
    """Return ``keys`` without repeats, in order; a key that cannot be hashed is compared."""

    seen: set[object] = set()
    unhashable: list[object] = []
    distinct: list[object] = []
    for key in keys:
        try:
            if key in seen:
                continue
            seen.add(key)
        except TypeError:
            if key in unhashable:
                continue
            unhashable.append(key)
        distinct.append(key)
    return distinct


def _key_counts(keys: Sequence[object]) -> dict[object, int]:
    """Return how many times each hashable key of ``keys`` comes."""

    counts: dict[object, int] = {}
    for key in keys:
        try:
            counts[key] = counts.get(key, 0) + 1
        except TypeError:
            continue
    return counts


def locked_configuration_reason(
    jobs: Sequence[Job | None], statuses: Sequence[str], *, job_noun: str
) -> str:
    """Return why a source Configure dialog opens read-only for rows in ``statuses``.

    ``jobs`` are the rows' jobs and ``statuses`` their projected row statuses,
    in the same order; ``job_noun`` names the job ("phonon job"). The reason is
    one line naming what keeps the first locked row locked; it is empty when
    every row is configurable (:data:`CONFIGURABLE_WORKFLOW_ROW_STATUSES`: no
    job yet, or one that ended, since running it again rebuilds its inputs).
    A caller passes ``None`` for a row it can configure although its status is
    not among those: a completed row whose job's inputs are there to compare it
    with (see :class:`~mufinder.app.workflow_controllers.completed_row_edits.CompletedRowEditsController`).
    So a completed row that reaches this reason is one whose inputs are missing.
    """

    for job, status in zip(jobs, statuses, strict=True):
        if job is None or status in CONFIGURABLE_WORKFLOW_ROW_STATUSES:
            continue
        if job.status == JobStatus.ACTIVE:
            return (
                f"Parameters are read-only while a selected row's {job_noun} is {status}; "
                "cancel it to edit them."
            )
        return (
            f"The input files of a selected row's completed {job_noun} are missing, so "
            "its parameters cannot be compared with its result and stay as they are."
        )
    return ""


def dedupe_jobs(jobs: Sequence[Job]) -> list[Job]:
    """Return ``jobs`` without repeats (by job id), in first-seen order.

    ``materialize`` collects a selection's existing jobs and the jobs it
    creates, and ``jobs_for_keys`` resolves several keys that may share a job;
    both return each job once.
    """

    seen: set[UUID] = set()
    unique: list[Job] = []
    for job in jobs:
        if job.id in seen:
            continue
        seen.add(job.id)
        unique.append(job)
    return unique


def apply_row_parameters_to_form_state(
    form_state: object,
    *,
    row_matches: Callable[[Mapping[str, object]], bool],
    parameter_values: Mapping[str, object],
    added_advanced: Sequence[str] | None,
    parameter_key: str,
) -> dict[str, object] | None:
    """Return a copy of ``form_state`` with one row's parameters replaced.

    ``parameter_key`` is the widget's own spelling for the row's parameter
    mapping (``"params"`` for the pristine-relaxation table, ``"parameter_values"``
    for the muon-relaxation tables), because callers pass the state the widget
    itself produced. ``added_advanced`` of ``None`` leaves the row's advanced-name
    list alone.

    Returns ``None`` when no row matches, so the caller can tell "mirrored" from
    "the form does not hold this row" instead of silently writing nothing. The
    input is never mutated.
    """

    if not isinstance(form_state, dict):
        return None
    rows = form_state.get("rows")
    if not isinstance(rows, list):
        return None

    updated_rows: list[object] = []
    matched = False
    for row in rows:
        if matched or not isinstance(row, dict) or not row_matches(row):
            updated_rows.append(row)
            continue
        matched = True
        updated_row = dict(row)
        updated_row[parameter_key] = dict(parameter_values)
        # Keep the serialized alias consistent when the source state carries
        # both spellings (``_restore_*_form_from_definition`` writes
        # ``parameter_values`` alongside the widget's ``params``): the
        # deserializer prefers ``parameter_values``, so a stale alias would win.
        if parameter_key != "parameter_values" and "parameter_values" in row:
            updated_row["parameter_values"] = dict(parameter_values)
        if added_advanced is not None:
            updated_row["added_advanced"] = [str(name) for name in added_advanced]
        updated_rows.append(updated_row)

    if not matched:
        return None
    updated_state = dict(form_state)
    updated_state["rows"] = updated_rows
    return updated_state


def upsert_job_derived_structure(
    project_service: ProjectService,
    document: ProjectDocument,
    job: Job,
    *,
    origin: str,
    workflow_stage: WorkflowStage,
    relaxed: ParsedCell,
    parent_structure_id: UUID | None,
) -> Structure:
    """Create — or refresh in place — ``job``'s derived relaxed structure.

    A job can complete more than once: "Continue relaxation…" returns a finished
    job to ``defined`` and re-runs it from its CASTEP checkpoint. Minting a
    second ``"{label} relaxed"`` structure on that second completion would
    duplicate the entry, orphan the first :class:`~mufinder.domain.models.Result`,
    and strand every reference to the old structure id — comparison tables hold
    ``dft_structure_ids``, and downstream workflows (quantum corrections, energy
    barriers) consume derived structures by id.

    So when :func:`~mufinder.services.job_results.find_job_derived_structure` finds one, its geometry is
    refreshed from the new ``-out.cell`` and the **same id** is returned: both
    Results then name the same structure, and every existing reference keeps
    resolving to the current geometry. Only ``id`` and ``label`` survive the
    refresh — the label because a user may have renamed the structure, and
    ``job.label`` (its only input) cannot change across a continuation anyway.
    ``parent_structure_id`` is left alone when the caller cannot resolve one, so
    a missing active definition never wipes a good parent.

    Both paths store the ``-out.cell``'s ``SPIN=`` values as
    ``properties["atomic_spins"]`` and drop spins the new cell does not carry
    (:func:`~mufinder.services.relaxed_structure_spins.apply_relaxed_cell_spins`),
    so jobs started from the relaxed structure inherit the run's spins.

    On first completion this is exactly the former behaviour: a new
    :class:`~mufinder.domain.models.Structure` registered through
    ``ProjectService.add_structure``.
    """

    properties = {
        "source_job_id": str(job.id),
        "source_workflow_stage": workflow_stage.value,
    }
    lattice_vectors = [list(vector) for vector in relaxed.lattice_vectors]
    species = list(relaxed.species)
    fractional_positions = [list(position) for position in relaxed.fractional_positions]

    existing = find_job_derived_structure(document, job, origin=origin)
    if existing is None:
        structure = Structure(
            label=f"{job.label} relaxed",
            origin=origin,
            lattice_vectors=lattice_vectors,
            species=species,
            fractional_positions=fractional_positions,
            parent_structure_id=parent_structure_id,
            properties=properties,
        )
        apply_relaxed_cell_spins(structure, relaxed)
        project_service.add_structure(document, structure)
        return structure

    existing.lattice_vectors = lattice_vectors
    existing.species = species
    existing.fractional_positions = fractional_positions
    if parent_structure_id is not None:
        existing.parent_structure_id = parent_structure_id
    existing.properties.update(properties)
    apply_relaxed_cell_spins(existing, relaxed)
    return existing


#: Slack allowed between a run's start and an output file's mtime before the
#: file counts as predating the run. It absorbs filesystem mtime granularity
#: (1 s on ext3/HFS+, 2 s on FAT) and the small clock offset a network-mounted
#: job directory can introduce. A genuinely stale output is a whole run old, so
#: a few seconds of slack costs nothing.
STALE_OUTPUT_SLACK_SECONDS = 5.0


def output_predates_run(path: Path | None, started_at: datetime | None) -> bool:
    """Return whether ``path`` was last written before the current run started.

    Guards a continued relaxation against the *previous* run's ``-out.cell``. A
    continuation re-uses its job directory, so a run that dies before writing a
    new relaxed structure leaves the old file exactly where the completion path
    looks for it — ``cell_missing`` is ``False`` and the last run's geometry is
    silently accepted as this run's result.

    This compares *local* mtimes, which is decisive for a locally-run job (the
    file carries its write time) and for a cluster job only because retrieval
    refuses to download a remote ``-out.cell`` that predates its submission:
    ``sftp.get`` restamps the local copy with the download time, so an
    unconditional download would make every retrieved file look fresh. Skipping
    that download leaves the local copy carrying the *previous* retrieval's
    mtime, which is what this comparison then rejects. The remote-side half of
    the guard lives in ``cluster_retrieval.retrieve_job_outputs``, which also refuses
    to parse a ``.castep`` that predates the submission — the case this function
    cannot see, because a run that never started has no ``started_at``.

    ``started_at`` of ``None`` (a job the poller never observed running) returns
    ``False``: the guard fails open rather than failing a job on no evidence.
    """

    if path is None or started_at is None:
        return False
    try:
        modified = datetime.fromtimestamp(path.stat().st_mtime, UTC)
    except OSError:
        return False
    return (started_at - modified).total_seconds() > STALE_OUTPUT_SLACK_SECONDS


def relaxation_artifact_failure(
    job: Job,
    parsed: CastepResult,
    run: CalculationRun,
    artifacts: ParsedJobArtifacts,
    *,
    seed_name: str,
) -> str | None:
    """Return why a completed relaxation job must fail, shared by both relaxations.

    The pristine and muon relaxation controllers' ``validate_artifacts`` both
    apply these checks, in order:

    1. the geometry optimisation did not converge (``geom_converged is False``);
    2. the ``-out.cell`` is missing (``cell_missing``) or unparseable
       (``cell_error``);
    3. the ``-out.cell`` predates the current run (:func:`output_predates_run`
       against the run's ``started_at``, falling back to the job's).

    Returns ``None`` when the relaxed cell on the carrier belongs to this run.
    """

    if parsed.geom_converged is False:
        return (
            parsed.error_message
            or "Geometry optimisation did not satisfy CASTEP convergence criteria."
        )
    if artifacts.cell_missing:
        return f"Expected relaxed structure output was not found: {seed_name}-out.cell"
    if artifacts.cell_error is not None:
        return f"Failed to parse relaxed CELL output: {artifacts.cell_error}"
    if output_predates_run(artifacts.out_cell_path, run.started_at or job.started_at):
        return (
            f"{seed_name}-out.cell predates this run: no relaxed structure "
            "was written, so the previous run's geometry is still in place."
        )
    return None


def confirm_active_host(
    project_service: ProjectService,
    document: ProjectDocument,
    *,
    structure_ids: Sequence[UUID],
    site_ids: Sequence[UUID],
    handle_structure_mismatch: Callable[[object], bool],
    handle_site_mismatch: Callable[[object], bool],
) -> bool:
    """Return whether jobs built on these structures and sites may be submitted.

    The structures are checked against the active host first, through their
    ``parent_structure_id`` chain, then the sites. The first mismatch goes to
    its handler, which asks the user whether to switch hosts and returns
    whether the submission may proceed. With no mismatch, the answer is yes.
    """

    if structure_ids:
        mismatch = project_service.validate_structures_match_active_host(document, structure_ids)
        if mismatch is not None:
            return handle_structure_mismatch(mismatch)
    if site_ids:
        mismatch = project_service.validate_sites_match_active_host(document, site_ids)
        if mismatch is not None:
            return handle_site_mismatch(mismatch)
    return True


def owning_controller(
    controllers: Sequence[WorkflowJobController], job: Job
) -> WorkflowJobController | None:
    """Return the first registered controller that handles ``job``, if any."""

    return next((c for c in controllers if c.handles_job(job)), None)


def controller_for_stage(
    controllers: Sequence[WorkflowJobController], stage: WorkflowStage
) -> WorkflowJobController | None:
    """Return the first registered controller whose :attr:`stage` matches ``stage``."""

    return next((c for c in controllers if c.stage == stage), None)


def planned_job_entry(controllers: Iterable[WorkflowJobController], job: Job) -> PlannedJob | None:
    """Return the planned job ``job`` is in a submission in progress, if any controller planned it.

    The window's folder, seed, farm-count and shared-folder reads ask this first,
    since a planned job is in no definition's mapping yet.
    """

    return next(
        (planned for c in controllers if (planned := c.planned_job(job.id)) is not None), None
    )


def planned_job_spec(controllers: Iterable[WorkflowJobController], job: Job) -> JobSpec | None:
    """Return the spec a submission in progress writes for ``job``: planned, or rewritten from its row.

    ``None`` when no controller planned ``job``: its inputs on disk are what is submitted.
    """

    return next((spec for c in controllers if (spec := c.planned_spec(job.id)) is not None), None)


def planned_job_folder(
    controllers: Iterable[WorkflowJobController],
    job: Job,
) -> Path | None:
    """Return the destination folder of a newly planned or planned-move ``job``, if any."""

    planned = planned_job_entry(controllers, job)
    if planned is not None:
        return planned.folder
    return next(
        (folder for c in controllers if (folder := c.planned_folder(job.id)) is not None),
        None,
    )


def job_folder(
    controllers: Iterable[WorkflowJobController],
    document: ProjectDocument | None,
    job: Job,
    *,
    quantum_seed_name: Callable[[CalculationDefinition, str], str],
) -> Path | None:
    """Return the folder of ``job``: a planned job's from its plan, any other's from its mapping.

    A job a submission has planned is in no definition's mapping yet, so
    :func:`~mufinder.services.job_paths.job_output_directory` cannot find it;
    an existing job the submission moves (:meth:`WorkflowJobController.plan_move`)
    answers with the folder it moves to.
    """

    planned = planned_job_folder(controllers, job)
    if planned is not None:
        return planned
    return job_output_directory(document, job, quantum_seed_name=quantum_seed_name)


def job_seed(
    controllers: Iterable[WorkflowJobController],
    job: Job,
    output_directory: Callable[[Job], Path | None],
) -> str:
    """Return ``job``'s seed name, preferring its planned destination folder when moving."""

    planned = planned_job_folder(controllers, job)
    if planned is not None:
        return planned.name
    return job_seed_name(job, output_directory)


def all_planned_jobs(controllers: Iterable[WorkflowJobController]) -> list[Job]:
    """Return every job a submission in progress has planned and not created."""

    return [job for controller in controllers for job in controller.planned_jobs()]


def validate_controller_artifacts(
    controllers: Sequence[WorkflowJobController],
    job: Job,
    parsed: CastepResult,
    run: CalculationRun,
    artifacts: ParsedJobArtifacts,
) -> str | None:
    """Return the owning controller's failure message for a completed ``job``.

    Uses the same lookup as :func:`merge_controller_result`. ``None`` when no
    controller owns the job or the owner accepts the completion.
    """

    controller = owning_controller(controllers, job)
    if controller is None:
        return None
    return controller.validate_artifacts(job, parsed, run, artifacts)


def merge_controller_result(
    controllers: Sequence[WorkflowJobController],
    job: Job,
    parsed: CastepResult,
    run: CalculationRun,
    artifacts: ParsedJobArtifacts,
    *,
    payload: dict[str, object],
    output_files: list[str],
    derived_structure_ids: list[UUID],
    warnings: list[str],
) -> tuple[dict[str, object], list[str], list[UUID], list[str]]:
    """Merge the owning controller's :class:`ControllerResult` into the result.

    Finds the first registered controller that
    :meth:`~WorkflowJobController.handles_job`, asks it for a
    :class:`ControllerResult`, and merges it *additively* onto the standard
    result inputs. When no controller matches (every unmigrated workflow) or the
    controller returns an empty result (cutoff convergence), this is a strict
    no-op — the caller's result is unchanged.

    Returns the merged ``(payload, output_files, derived_structure_ids,
    warnings)``. New lists are returned; the caller's inputs are not mutated.
    """

    merged_payload = dict(payload)
    merged_files = list(output_files)
    merged_structures = list(derived_structure_ids)
    merged_warnings = list(warnings)

    controller = owning_controller(controllers, job)
    if controller is None:
        return merged_payload, merged_files, merged_structures, merged_warnings

    contribution = controller.build_result(job, parsed, run, artifacts)
    merged_payload.update(contribution.payload)
    merged_files.extend(contribution.output_files)
    merged_structures.extend(contribution.derived_structure_ids)
    merged_warnings.extend(contribution.warnings)
    return merged_payload, merged_files, merged_structures, merged_warnings


def close_tracked_dialogs(
    tracked: dict[object, object],
    parent: object | None,
    dialog_type: object,
    *,
    delete_later: bool = False,
) -> None:
    """Close every open non-modal dialog tracked in ``tracked`` or parented to ``parent``.

    Deduplicates by object identity so a dialog that is both tracked and a Qt
    child of ``parent`` is closed once, ignores ``RuntimeError`` from Qt objects
    already destroyed, and clears ``tracked`` afterwards. ``delete_later``
    schedules deferred deletion on dialogs that do not set ``WA_DeleteOnClose``.
    """

    from PySide6.QtWidgets import QDialog

    dialogs: list[object] = []
    seen: set[int] = set()
    for dialog in tuple(tracked.values()):
        dialog_id = id(dialog)
        if dialog_id in seen:
            continue
        seen.add(dialog_id)
        dialogs.append(dialog)
    if (
        parent is not None
        and hasattr(parent, "findChildren")
        and isinstance(dialog_type, type)
        and issubclass(dialog_type, QDialog)
    ):
        try:
            children = parent.findChildren(dialog_type)
        except RuntimeError:
            children = ()
        for dialog in children:
            dialog_id = id(dialog)
            if dialog_id in seen:
                continue
            seen.add(dialog_id)
            dialogs.append(dialog)

    for dialog in dialogs:
        try:
            close = getattr(dialog, "close", None)
            if callable(close):
                close()
            if delete_later:
                schedule_delete = getattr(dialog, "deleteLater", None)
                if callable(schedule_delete):
                    schedule_delete()
        except RuntimeError:
            continue
    tracked.clear()


__all__ = [
    "STALE_OUTPUT_SLACK_SECONDS",
    "ControllerResult",
    "LazyView",
    "WorkflowControllerContext",
    "WorkflowJobController",
    "apply_row_parameters_to_form_state",
    "close_tracked_dialogs",
    "confirm_active_host",
    "controller_for_stage",
    "current_view",
    "dedupe_jobs",
    "merge_controller_result",
    "output_predates_run",
    "owning_controller",
    "relaxation_artifact_failure",
    "require_view",
    "upsert_job_derived_structure",
    "validate_controller_artifacts",
]
