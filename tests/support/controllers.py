"""Fakes shared by the workflow-controller tests.

The tests in ``tests/app/workflow_controllers`` drive each controller with
narrow fakes for the :class:`WorkflowControllerContext` callables, so no
``MainWindow`` is constructed. The fakes more than one of those modules needs
live here:

- ``RecordingBackend`` stands in for the local and cluster submit backends and
  records ``(jobs, kwargs)`` for each call.
- ``make_context`` builds a :class:`WorkflowControllerContext` from a document,
  a ``ProjectService`` and recording backends, with a real ``JobFileCleanup``
  over the given job readers; ``infos``, ``statuses`` and ``persisted`` record
  the information boxes, status messages and ``persist_ui_state`` failure
  messages, and ``window`` takes the warnings, the Job Dashboard refresh and
  the row-removal handles (``window_handles``); every other callable is a
  no-op.
- ``RecordingSweepWindow`` stands in for the window side of a convergence
  sweep's deps (the examiner dialog, warnings, confirmations, refreshes and
  the Supercell Editor).
- ``FakeRowState`` stands in for a workflow's per-row run state (a ``status``
  and an optional ``job_id``).
- ``no_artifacts`` and ``completed_castep_result`` are the parsed-output
  carriers a completion hands ``build_result`` and ``validate_artifacts``.
- ``muon_host_document`` creates a project with a one-atom Si host structure (cubic, or
  ``ORTHORHOMBIC_LATTICE`` where the host's symmetry does not matter).
- ``job_with_status`` registers a job with a given status and returns its id.
- ``FakeRelaxationView`` and ``pristine_sync_definition`` stand in for the
  Pristine Relaxation widget and a registered definition; the UEP tests compare
  their sync ranking with it.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from pathlib import Path
from uuid import UUID

from mufinder.castep_io.output_parser import CastepResult
from mufinder.domain.charge_states import MUON_RELAXATION_JOB_PREFIXES
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import Job
from mufinder.services.job_artifacts import ParsedJobArtifacts
from mufinder.services.job_file_cleanup import JobFileCleanup
from mufinder.services.project_service import ProjectDocument, ProjectService
from mufinder.workflow.naming import labels_share_seed_name

from mufinder.app.workflow_controllers.base import WorkflowControllerContext
from mufinder.app.workflow_controllers.muon_relaxation import MuonRelaxationDeps
from mufinder.app.workflow_controllers.relaxation import RelaxationDeps
from mufinder.app.workflow_config_codecs import serialize_pristine_relaxation_config
from mufinder.app.workflow_dialogs import SourceConfigureResult
from mufinder.app.workflow_submission import RunAgainPlan, WorkflowSubmissionCoordinator
from tests.support.jobs import set_job_state


def no_artifacts() -> ParsedJobArtifacts:
    """An empty artifacts carrier for controllers that consume no secondary output."""

    return ParsedJobArtifacts()


class RecordingBackend:
    """Records ``(jobs, kwargs)`` for each submit call.

    Like the real backends once their submission dialog is accepted, it
    calls ``on_accepted`` (a workflow that creates its jobs then), clearing no
    output, or else applies a ``run_again`` plan to the jobs it is given;
    ``accept=False`` stands for a cancelled dialog, which applies nothing.
    With ``start`` it also puts the jobs ``on_accepted`` lets go ahead in
    ``submitting``, as a runner taking them does.
    """

    def __init__(self, *, accept: bool = True, start: bool = False) -> None:
        self.calls: list[tuple[list[Job], dict[str, object]]] = []
        self.accept = accept
        self.start = start

    def __call__(self, jobs: list[Job], **kwargs: object) -> None:
        self.calls.append((list(jobs), dict(kwargs)))
        if self.accept:
            accepted = accept_submission(jobs, kwargs)
            if self.start:
                for job in accepted:
                    set_job_state(job, JobStatus.ACTIVE)


def accept_submission(jobs: list[Job], kwargs: Mapping[str, object]) -> list[Job]:
    """Do what a submit backend does with ``jobs`` once its dialog is accepted, clearing no output.

    Calls ``on_accepted`` (a workflow that creates its jobs then), else applies
    a ``run_again`` plan. Returns the jobs that go ahead. For a test that
    stands in for a backend.
    """

    run_again = kwargs.get("run_again")
    on_accepted = kwargs.get("on_accepted")
    if callable(on_accepted):
        start_again = run_again.start_again_job_ids if isinstance(run_again, RunAgainPlan) else ()
        accepted = on_accepted(
            jobs,
            {job.id for job in jobs if job.id in start_again},
            lambda restarting: (list(restarting), []),
        )
        return list(getattr(accepted, "jobs", jobs))
    if isinstance(run_again, RunAgainPlan):
        run_again.prepare(jobs)
    return list(jobs)


def start_again_by_reset(service: ProjectService) -> Callable[..., RunAgainPlan]:
    """A ``prepare_jobs_for_resubmission`` that starts every ended job again with a reset."""

    def decide(jobs, **_where) -> RunAgainPlan:
        return RunAgainPlan(
            start_again_job_ids=frozenset(job.id for job in jobs),
            apply=lambda _continued, restarted, _cleaned: [
                service.reset_failed_job(job) for job in restarted
            ],
        )

    return decide


#: The context fields ``window_handles`` binds to a recording window.
WINDOW_HANDLES = (
    "show_warning",
    "refresh_jobs_table",
    "cancel_jobs",
    "prompt_job_file_disposition",
    "report_cleanup_outcome",
)


def window_handles(window: object | None) -> dict[str, Callable[..., object]]:
    """Return the context's window handles, each calling ``window``'s method of that name.

    Late-bound, so a test may replace a method on ``window`` afterwards. Without
    a window every handle is a no-op.
    """

    def handle(name: str) -> Callable[..., object]:
        if window is None:
            return lambda *_args, **_kwargs: None
        return lambda *args, **kwargs: getattr(window, name)(*args, **kwargs)

    return {name: handle(name) for name in WINDOW_HANDLES}


def make_context(
    *,
    window: object | None = None,
    document: ProjectDocument | None = None,
    project_service: ProjectService | None = None,
    local_backend: RecordingBackend | None = None,
    cluster_backend: RecordingBackend | None = None,
    infos: list[tuple[str, str]] | None = None,
    statuses: list[str] | None = None,
    persisted: list[str] | None = None,
    prepare_jobs_for_resubmission: Callable[..., RunAgainPlan | None] | None = None,
    definition_output_directory: Callable[[object], object] = lambda _d: None,
    job_output_directory: Callable[[object], object] = lambda _j: None,
    job_seed_name: Callable[[object], str] = lambda j: j.label,
    run_for_job: Callable[[object], object] = lambda _r: None,
    total_energy_for_job: Callable[[object], object] = lambda _j: None,
    max_force_for_job: Callable[[object], object] = lambda _j: None,
) -> WorkflowControllerContext:
    service = project_service or ProjectService()
    return WorkflowControllerContext(
        document=lambda: document,
        project_service=service,
        job_execution=None,  # type: ignore[arg-type]  # unused by these tests
        submission_coordinator=WorkflowSubmissionCoordinator(),
        submit_jobs_locally=local_backend or RecordingBackend(),
        submit_jobs_on_cluster=cluster_backend or RecordingBackend(),
        prepare_jobs_for_resubmission=prepare_jobs_for_resubmission
        or start_again_by_reset(service),
        show_info=(lambda title, text: infos.append((title, text)))
        if infos is not None
        else (lambda *_: None),
        request_dashboard_flush=lambda **_: None,
        persist_ui_state=(lambda *, failure_message: persisted.append(failure_message))
        if persisted is not None
        else (lambda **_: None),
        status_message=statuses.append if statuses is not None else (lambda _message: None),
        set_submitted_rows=lambda _keys: None,
        jobs_free_to_start=lambda jobs: jobs,
        definition_output_directory=definition_output_directory,
        job_output_directory=job_output_directory,
        job_seed_name=job_seed_name,
        job_file_cleanup=JobFileCleanup(
            document_getter=lambda: document,
            job_output_directory=job_output_directory,  # type: ignore[arg-type]
            job_seed_name=job_seed_name,  # type: ignore[arg-type]
        ),
        run_for_job=run_for_job,
        total_energy_for_job=total_energy_for_job,
        max_force_for_job=max_force_for_job,
        **window_handles(window),
    )


class RecordingSweepWindow:
    """The window side of a convergence sweep's deps, recording every call.

    ``run_examiner`` records the points and dialog options, keeps the adopt and
    state callbacks for the test to fire, and returns ``examiner_state`` as the
    dialog's final state. ``confirm_choice`` answers ``confirm_answer``.
    ``select_simulation_cell_in_editor`` records the stage and the editor's
    initial matrix, then picks ``editor_selection`` when it is set.
    ``refresh_jobs_table``, ``refresh_journal_view`` and ``refresh_job_dashboard``
    append their names to ``window_refreshes``. ``prompt_job_file_disposition``
    records the file question and answers ``file_answer``; ``cancel_jobs``
    records the ids of the jobs it is asked to cancel and ends them as
    cancelled, a cancel confirmed at once; ``report_cleanup_outcome``
    records the status it would show.
    """

    def __init__(
        self,
        *,
        examiner_state: dict[str, object] | None = None,
        confirm_answer: str = "change",
        editor_selection: UUID | None = None,
        file_answer: str | None = "archive",
    ) -> None:
        self.file_answer = file_answer
        self.file_questions: list[dict[str, object]] = []
        self.cleanup_reports: list[str] = []
        self.cancelled: list[list[UUID]] = []
        self.examiner_state = examiner_state if examiner_state is not None else {}
        self.confirm_answer = confirm_answer
        self.examiner_calls: list[tuple[dict[float, object], dict[str, object]]] = []
        self.on_adopted: Callable[..., None] | None = None
        self.on_state_changed: Callable[[dict], None] | None = None
        self.warnings: list[tuple[str, str]] = []
        self.confirmations: list[tuple[str, str, list[tuple[str, str]], dict[str, object]]] = []
        self.refreshes = 0
        self.editor_selection = editor_selection
        self.editor_calls: list[tuple[WorkflowStage, list[list[int]]]] = []
        self.window_refreshes: list[str] = []

    def run_examiner(
        self,
        points: dict[float, object],
        *,
        on_adopted: Callable[..., None],
        on_state_changed: Callable[[dict], None],
        **options: object,
    ) -> dict[str, object]:
        self.examiner_calls.append((dict(points), dict(options)))
        self.on_adopted = on_adopted
        self.on_state_changed = on_state_changed
        return dict(self.examiner_state)

    def show_warning(self, title: str, text: str) -> None:
        self.warnings.append((title, text))

    def confirm_choice(
        self, title: str, text: str, choices: list[tuple[str, str]], **kwargs: object
    ) -> str:
        self.confirmations.append((title, text, list(choices), dict(kwargs)))
        return self.confirm_answer

    def refresh_after_default_adopted(self) -> None:
        self.refreshes += 1

    def select_simulation_cell_in_editor(
        self,
        workflow_stage: WorkflowStage,
        *,
        initial_matrix: Callable[[], list[list[int]]],
        on_selected: Callable[[UUID], None],
    ) -> None:
        self.editor_calls.append((workflow_stage, initial_matrix()))
        if self.editor_selection is not None:
            on_selected(self.editor_selection)

    def refresh_jobs_table(self) -> None:
        self.window_refreshes.append("jobs_table")

    def refresh_journal_view(self) -> None:
        self.window_refreshes.append("journal_view")

    def refresh_job_dashboard(self) -> None:
        self.window_refreshes.append("job_dashboard")

    def prompt_job_file_disposition(self, **question: object) -> str | None:
        self.file_questions.append(question)
        return self.file_answer

    def cancel_jobs(self, jobs: list[Job], *, removing_rows: int = 0) -> None:
        self.cancelled.append([job.id for job in jobs])
        # Confirmed at once, as the local runner does for a queued job.
        for job in jobs:
            set_job_state(job, "cancelled")

    def report_cleanup_outcome(self, done: str, _outcome: object) -> None:
        self.cleanup_reports.append(done)

    def deps(self) -> dict[str, Callable[..., object]]:
        """Return the deps fields both sweeps' deps dataclasses take.

        The warnings, the Job Dashboard refresh and the row-removal handles are
        the context's: pass this window to ``make_context``.
        """

        return {
            "run_examiner": self.run_examiner,
            "confirm_choice": self.confirm_choice,
            "refresh_after_default_adopted": self.refresh_after_default_adopted,
            "select_simulation_cell_in_editor": self.select_simulation_cell_in_editor,
            "refresh_journal_view": self.refresh_journal_view,
            "refresh_job_dashboard": self.refresh_job_dashboard,
        }


class FakeRowState:
    """Minimal state object with a ``status`` and optional ``job_id``."""

    def __init__(self, status: str, job_id: object | None = None) -> None:
        self.status = status
        self.job_id = job_id


def completed_castep_result() -> CastepResult:
    return CastepResult(completed=True, total_energy=-1.0, warnings=("parse warning",))


class StubRowRemover:
    """A row table's row remover (a controller's) for widget tests.

    ``remove`` gets each removal's keys, as ``remove_keys`` would, and
    ``alongside`` records each removal's ``rows_alongside``; the
    confirmation's cancellation count is ``cancelling(keys)`` of the keys whose
    every row goes (none by default). ``bound`` holds the row keys an existing
    job holds (none by default). ``takes(key, row, kept)`` says whether
    renaming a row away from ``key`` takes its jobs (by default, when ``key``
    is bound); ``renamed`` records each ``rename_row`` as ``(old key, new key,
    row, kept rows)``, and one that takes jobs moves the key in ``bound``.
    ``note(keys)`` is the confirmation's closing sentence (none by default).
    """

    def __init__(
        self,
        remove=lambda _keys: None,
        cancelling=lambda _keys: 0,
        submitted=None,
        bound=frozenset(),
        takes=None,
        note=lambda _keys: "",
    ) -> None:
        self.remove = remove
        self.cancelling = cancelling
        self.submitted = submitted
        self.bound = set(bound)
        self.takes = takes
        self.note = note
        self.alongside: list[int] = []
        self.renamed: list[tuple] = []

    def binds_job(self, key: str) -> bool:
        return key in self.bound

    def colliding_bound_label(
        self,
        key: str,
        *,
        ignore_key: str | None = None,
        moving_from: tuple[str, object, object] | None = None,
    ) -> str | None:
        if moving_from is not None:
            old_key, row, kept = moving_from
            ignore_key = old_key if self.row_takes_jobs(old_key, row, kept) else None
        prefixes = set(MUON_RELAXATION_JOB_PREFIXES.values())

        def split_key(raw: str) -> tuple[str | None, str]:
            prefix, sep, rest = raw.partition(":")
            if sep and prefix in prefixes:
                return prefix, rest
            return None, raw

        key_prefix, target = split_key(key)
        if not target.strip():
            return None
        normalized_match: str | None = None
        for bound_key in self.bound:
            if ignore_key is not None and bound_key == ignore_key:
                continue
            bound_prefix, bound_label = split_key(bound_key)
            if bound_key == key or (bound_prefix is None and bound_label == target):
                return bound_label
            if key_prefix is not None and bound_prefix is not None and key_prefix != bound_prefix:
                continue
            if normalized_match is None and labels_share_seed_name(target, bound_label):
                normalized_match = bound_label
        return normalized_match

    def row_takes_jobs(self, key: str, row, kept=()) -> bool:
        return self.takes(key, row, list(kept)) if self.takes else key in self.bound

    def rename_row(self, old_key: str, new_key: str, row, kept=()) -> None:
        self.renamed.append((old_key, new_key, row, list(kept)))
        if self.row_takes_jobs(old_key, row, kept):
            self.bound.discard(old_key)
            self.bound.add(new_key)

    def remove_keys(self, keys, rows_alongside: int = 0) -> None:
        self.alongside.append(rows_alongside)
        self.remove(keys)

    def cancelled_job_count(self, keys) -> int:
        return self.cancelling(keys)

    def submitted_job_count(self, keys) -> int:
        if self.submitted is not None:
            return self.submitted(keys)
        return self.cancelling(keys)

    def removal_note(self, keys) -> str:
        return self.note(keys)


class FakeRelaxationView:
    """Minimal PristineRelaxationWidget stand-in for controller tests.

    ``collect_state``/``set_form_state`` store the form state verbatim: the real
    widget also normalizes it (stripping implicit project defaults), and that
    round trip is pinned against the real widget in
    ``tests/app/main_window/test_relaxation_actions.py``.
    """

    def __init__(self, form_state: dict | None = None) -> None:
        self.runtime_states: list[dict] = []
        self.form_state: dict = form_state if form_state is not None else {"rows": []}
        #: The keys of each ``remove_rows_for_keys`` call.
        self.dropped: list[list[str]] = []

    def set_runtime_states(self, states) -> None:
        self.runtime_states.append(dict(states))

    def collect_state(self) -> dict:
        return copy.deepcopy(self.form_state)

    def set_form_state(self, state: dict) -> None:
        self.form_state = copy.deepcopy(state)

    def row_values_to_store(self, key: object, values) -> dict:
        del key
        return dict(values)

    def continue_relaxation_dialog_seed(self, key: object) -> dict[str, object] | None:
        return getattr(self, "dialog_seeds", {}).get(str(key))

    def shown_config_row(self, key: object):
        """The row as the page would run it: ``shown_rows[key]``, else not listed."""

        return getattr(self, "shown_rows", {}).get(str(key))

    def remove_rows_for_keys(self, keys) -> None:
        self.dropped.append(sorted(keys))
        rows = self.form_state.get("rows", [])
        self.form_state["rows"] = [row for row in rows if row.get("label") not in set(keys)]


def stub_relaxation_deps(**overrides) -> RelaxationDeps:
    """Build a :class:`RelaxationDeps` with no-op callbacks for controller tests."""

    base = dict(
        note_kpoint_adjustments=lambda _expansion: None,
        refresh_journal_view=lambda: None,
        shutting_down=lambda: False,
    )
    base.update(overrides)
    return RelaxationDeps(**base)


def stub_muon_deps(**overrides) -> MuonRelaxationDeps:
    """Build a :class:`MuonRelaxationDeps` with no-op callbacks for controller tests."""

    base = dict(
        note_kpoint_adjustments=lambda _expansion: None,
        refresh_journal_view=lambda: None,
        shutting_down=lambda: False,
        handle_site_host_mismatch=lambda _mismatch: False,
        dialog_parent=lambda: None,
        show_staged_sites=lambda: None,
        refresh_relaxation_analysis=lambda: None,
        refresh_generation_table=lambda: None,
    )
    base.update(overrides)
    return MuonRelaxationDeps(**base)


#: An orthorhombic one-atom host (eight operations) for a test that stages a muon
#: row but does not depend on the host's symmetry. On the cubic host, staging
#: closes a group of 48 operations per supercell translation, which takes seconds.
ORTHORHOMBIC_LATTICE = ((4.0, 0.0, 0.0), (0.0, 4.4, 0.0), (0.0, 0.0, 4.8))


def muon_host_document(service: ProjectService, tmp_path: Path, *, lattice_vectors=None):
    from mufinder.domain.models import Structure

    document = service.create_project(tmp_path / "p.mufinder", "P")
    cubic = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
    host = Structure(
        label="Host",
        lattice_vectors=[list(row) for row in lattice_vectors] if lattice_vectors else cubic,
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(document, host)
    document.project.host_structure_id = host.id
    return document, host


def job_with_status(
    service: ProjectService,
    document: ProjectDocument,
    status: JobStatus,
    *,
    stage: WorkflowStage,
    calc_type: str,
) -> str:
    job = service.add_job(document, label="job", workflow_stage=stage, calc_type=calc_type)
    set_job_state(job, status)
    return str(job.id)


def pristine_sync_definition(service, document, host, rows=("row_1",), job_ids_by_label=None):
    from mufinder.app.relaxation_types import PristineRelaxationConfig, PristineRelaxationRow

    return service.register_pristine_relaxation_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_pristine_relaxation_config(
            PristineRelaxationConfig(
                rows=tuple(PristineRelaxationRow(label=label) for label in rows)
            )
        ),
        output_directory=document.project_root / "files" / "pristine_relaxation",
        job_ids_by_label=job_ids_by_label,
    )


def configure_result(values=None, advanced=(), untouched=()) -> SourceConfigureResult:
    """A source-configure dialog result with the given values and flags."""

    return SourceConfigureResult(
        values=dict(values or {}),
        advanced_names=frozenset(advanced),
        untouched_mixed=frozenset(untouched),
    )
