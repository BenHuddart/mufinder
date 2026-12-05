"""Shared base controller for the pristine and muon structural-relaxation workflows.

Pristine Relaxation and Muon Relaxations share the same row-table lifecycle:
configuring a definition against the active host structure, persisting form
state into ``document.ui_state``, projecting row runtime states (preserving
active jobs when the form diverges from the stored definition), mutating one
row's CASTEP parameters in place with widget form mirroring, previewing and
executing checkpoint continuations, and failing unconverged or stale
``-out.cell`` completions.

:class:`RelaxationController` owns that shared machinery on top of
:class:`~mufinder.app.workflow_controllers.labelled_rows.LabelledRowController`.
Concrete subclasses (:class:`~mufinder.app.workflow_controllers.pristine_relaxation.PristineRelaxationController`
and :class:`~mufinder.app.workflow_controllers.muon_relaxation.MuonRelaxationController`)
declare their workflow stage, calc types, codecs and small template hooks for
host expansion, definition registration, row-to-job lookup and result-specific
state fields.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

from mufinder.castep_io.input_diff import JobInputTexts
from mufinder.castep_io.output_parser import CastepResult
from mufinder.domain.constants import IMPORTED_JOB_TAG
from mufinder.domain.enums import JobStatus
from mufinder.domain.models import (
    CalculationDefinition,
    CalculationRun,
    Job,
    Result,
    Structure,
)
from mufinder.domain.text import plural
from mufinder.services.job_artifacts import ParsedJobArtifacts
from mufinder.services.project_document import ProjectDocument
from mufinder.services.project_service import CONTINUABLE_JOB_STATUSES
from mufinder.workflow import StructureBridgeError, render_job
from mufinder.workflow.types import JobSpec

from mufinder.app.adapter_common import AdapterExpansion
from mufinder.app.relaxation_types import RelaxationRunState
from mufinder.app.workflow_controllers.base import (
    WorkflowControllerContext,
    apply_row_parameters_to_form_state,
    relaxation_artifact_failure,
)
from mufinder.app.workflow_controllers.labelled_rows import (
    LabelledRowController,
    LabelledRowView,
)
from mufinder.app.workflow_submission import effective_row_status


@dataclass(frozen=True)
class RelaxationDeps:
    """Window callbacks shared by pristine and muon relaxation controllers.

    ``note_kpoint_adjustments`` records rows whose project k-point grid was
    rescaled so the next submission's status note can report them.
    ``refresh_journal_view`` rebuilds the Journal after a configuration is
    stored. ``shutting_down`` reports whether the window is closing, when
    form-state changes are ignored.
    """

    note_kpoint_adjustments: Callable[[AdapterExpansion], None]
    refresh_journal_view: Callable[[], None]
    shutting_down: Callable[[], bool]


class RelaxationView(LabelledRowView, Protocol):
    """Widget contract :class:`RelaxationController` expects from a relaxation page."""

    def collect_state(self) -> dict[str, Any]: ...

    def set_form_state(self, state: dict[str, Any]) -> None: ...

    def row_values_to_store(
        self, key: object, values: Mapping[str, object]
    ) -> dict[str, object] | None: ...

    def continue_relaxation_dialog_seed(self, key: object) -> dict[str, object] | None: ...


class RelaxationController(LabelledRowController):
    """Shared controller machinery for pristine and muon structural relaxations.

    Concrete subclasses declare their workflow stage, calc types, codecs,
    ``output_folder``, and messaging class attributes, and implement
    :meth:`_expand_for_host` and :meth:`_register_definition_callable`.
    """

    #: Warning text shown when configuring without an active host structure.
    no_host_message: str = ""
    #: Warning dialog title shown when configuration expansion fails.
    setup_invalid_title: str = ""
    #: Singular job noun formatted with :func:`~mufinder.domain.text.plural` in
    #: the post-configure status message.
    configured_job_noun: str = ""
    #: Status message shown when autosave fails after :meth:`update_row_parameters`.
    parameters_autosave_failure: str = ""
    #: Key holding row CASTEP parameter dicts inside the widget's form state.
    form_parameter_key: str = "params"
    #: Whether :meth:`row_is_continuable` refuses jobs tagged with :data:`IMPORTED_JOB_TAG`.
    refuse_imported_continuation: bool = False

    _deps: RelaxationDeps
    _view: RelaxationView

    def __init__(
        self,
        context: WorkflowControllerContext,
        deps: RelaxationDeps,
        view: RelaxationView,
    ) -> None:
        super().__init__(context)
        self._deps = deps
        self._view = view
        self._handling_form_state = False

    # --- subclass template hooks ---

    def _expand_for_host(
        self,
        document: ProjectDocument,
        host: Structure,
        config: Any,
    ) -> AdapterExpansion:
        """Expand ``config`` against ``host`` using ``document``'s project defaults."""

        raise NotImplementedError

    def _register_definition_callable(self) -> Callable[..., CalculationDefinition]:
        """Return the ``ProjectService`` registration method for this relaxation workflow."""

        raise NotImplementedError

    def _sync_definition_for_read(self, definition: CalculationDefinition) -> None:
        """Sync ``definition``'s mappings before reading its row states."""

        self.sync_mappings(definition)

    def _job_for_row(self, definition: CalculationDefinition, row: Any) -> Job | None:
        """Return the job ``definition`` binds to configuration ``row``."""

        return self.job_for_key(definition, self.config_row_key(row))

    def _enrich_row_state(
        self,
        state: RelaxationRunState,
        document: ProjectDocument,
        row: Any,
        result: Result | None,
    ) -> RelaxationRunState:
        """Attach workflow-specific fields from ``result`` onto ``state``."""

        del document, row, result
        return state

    def _form_row_matches_key(self, row: Mapping[str, object], row_key: str) -> bool:
        """Return whether a form-state ``row`` dict corresponds to ``row_key``."""

        return str(row.get("label", "")).strip() == row_key

    def _config_for_expansion(self, definition: CalculationDefinition) -> Any | None:
        """Return the deserialized configuration of ``definition`` ready for expansion."""

        return self.deserialize_config(definition.parameters.get("configuration", {}))

    def _spec_key(self, spec: JobSpec) -> str:
        """Return the row key corresponding to an expanded ``JobSpec``."""

        return str(spec.provenance.get("label", ""))

    def _after_rows_changed(self) -> None:
        """Hook called after :meth:`configure` or :meth:`store_form_state` refreshes rows.

        Default is a no-op; Muon Relaxations overrides it to invalidate the
        Relaxation Analysis context whenever its configured or edited rows
        change.
        """

    # --- configuration and form state ---

    def _expand_jobs(
        self, definition: CalculationDefinition, config: Any
    ) -> AdapterExpansion | None:
        """Expand ``config`` on ``definition``'s host; ``None`` when the host is gone.

        A ``ValueError`` or ``StructureBridgeError`` from expansion reaches the
        caller.
        """

        document = self._context.document()
        if document is None or not definition.input_structure_ids:
            return None
        host = document.structures.get(definition.input_structure_ids[0])
        if host is None:
            return None
        return self._expand_for_host(document, host, config)

    def configure(self, config: Any) -> None:
        """Validate ``config`` against the active host and store it as the active definition.

        A ``config`` the active definition already stores for the same host
        registers nothing (:meth:`store_configuration`).
        """

        document = self._context.document()
        if document is None:
            self._context.show_info("No project", "Create or open a project first.")
            return
        host = self._context.project_service.active_host_structure(document)
        if host is None:
            self._context.show_warning("No host structure", self.no_host_message)
            return
        try:
            expansion = self._expand_for_host(document, host, config)
        except (ValueError, StructureBridgeError) as exc:
            self._context.show_warning(self.setup_invalid_title, str(exc))
            return
        self._deps.note_kpoint_adjustments(expansion)

        output_root = document.project_root / "files" / self.output_folder
        self.store_configuration(
            self.serialize_config(config),
            input_structure_id=host.id,
            output_directory=output_root,
            register=self._register_definition_callable(),
        )
        self.refresh_view()
        self._after_rows_changed()
        self._deps.refresh_journal_view()
        self._context.status_message(
            f"Configured {plural(len(config.rows), self.configured_job_noun)}; "
            "input files will be generated on submission"
        )

    def store_form_state(self, state: dict) -> None:
        """Persist ``state`` in ``document.ui_state`` and refresh the page's row states."""

        document = self._context.document()
        if document is None or self._deps.shutting_down():
            return
        document.ui_state[self.form_state_key] = state
        if self._handling_form_state:
            return
        self._handling_form_state = True
        try:
            self.refresh_view()
            self._after_rows_changed()
        finally:
            self._handling_form_state = False

    def form_config(self) -> Any | None:
        """Return the configuration the page's form holds.

        The live form is read first, then the form saved in ``ui_state``; the
        first that holds a row wins. ``None`` with no project or no row.
        """

        document = self._context.document()
        if document is None:
            return None
        for form_state in (
            self._view.collect_state(),
            document.ui_state.get(self.form_state_key, {}),
        ):
            if isinstance(form_state, dict):
                config = self.deserialize_config(form_state)
                if config is not None and config.rows:
                    return config
        return None

    # --- row state projection ---

    def normalize(self, value: object) -> str:
        return str(value)

    def build_states(self) -> dict[str, RelaxationRunState]:
        """Project runtime states for every row in the form and active definition.

        Rows whose live form signature matches the stored definition take the
        stored job's status. When a form edit causes signatures to diverge while
        the stored row's job is still ``ACTIVE``, the active job's state is
        preserved so an in-flight run is never masked as ``ready``.
        """

        states: dict[str, RelaxationRunState] = {}
        document = self._context.document()
        if document is None:
            return states

        form_config = self.form_config()
        if form_config is not None:
            for row in form_config.rows:
                states[self.config_row_key(row)] = RelaxationRunState(status="ready")

        definition = self.active_definition()
        if definition is None:
            return states
        self._sync_definition_for_read(definition)
        config = self.deserialize_config(definition.parameters.get("configuration", {}))
        if config is None:
            return states

        if form_config is not None:
            definition_rows_by_key = {self.config_row_key(row): row for row in config.rows}
            rows_for_status = []
            for row in form_config.rows:
                key = self.config_row_key(row)
                definition_row = definition_rows_by_key.get(key)
                if definition_row is None:
                    continue
                if self.row_signature(row) == self.row_signature(definition_row):
                    rows_for_status.append(definition_row)
                    continue
                job = self._job_for_row(definition, definition_row)
                if job is not None and job.status == JobStatus.ACTIVE:
                    rows_for_status.append(definition_row)
        else:
            rows_for_status = list(config.rows)

        for row in rows_for_status:
            state_key = self.config_row_key(row)
            job = self._job_for_row(definition, row)
            if job is None:
                states[state_key] = RelaxationRunState(status="ready")
                continue

            status_value = effective_row_status(job)
            run = self._context.run_for_job(job.id)
            if (
                status_value == JobStatus.COMPLETED.value
                and run is not None
                and run.convergence_achieved is False
            ):
                status_value = "not converged"

            lattice_a = lattice_b = lattice_c = None
            result = (
                document.results.get(run.result_id)
                if run is not None and run.result_id is not None
                else None
            )
            if result is not None and isinstance(result.data, dict):
                lattice_a = result.data.get("lattice_a")
                lattice_b = result.data.get("lattice_b")
                lattice_c = result.data.get("lattice_c")

            base_state = RelaxationRunState(
                status=status_value,
                total_energy=self._context.total_energy_for_job(job.id),
                max_force=self._context.max_force_for_job(job.id),
                lattice_a=float(lattice_a) if isinstance(lattice_a, (int, float)) else None,
                lattice_b=float(lattice_b) if isinstance(lattice_b, (int, float)) else None,
                lattice_c=float(lattice_c) if isinstance(lattice_c, (int, float)) else None,
                job_id=job.id,
                job_label=job.label,
                geom_converged=(run.convergence_achieved if run is not None else None),
                error_message=job.error_message,
            )
            states[state_key] = self._enrich_row_state(base_state, document, row, result)

        return states

    def active_row_key_for_job(self, job: Job) -> str | None:
        """Return the key of the active relaxation definition's row bound to ``job``."""

        definition = self.active_definition()
        if definition is None:
            return None
        self.sync_mappings(definition)
        config = self.deserialize_config(definition.parameters.get("configuration", {}))
        rows = config.rows if config is not None else ()
        return next(
            (
                self.config_row_key(row)
                for row in rows
                if (bound := self._job_for_row(definition, row)) is not None and bound.id == job.id
            ),
            None,
        )

    # --- in-place row parameter mutation ---

    def update_row_parameters(
        self,
        key: object,
        parameter_values: Mapping[str, object],
        added_advanced: Sequence[str] | None = None,
    ) -> bool:
        """Rewrite one row's CASTEP parameters inside the ACTIVE definition.

        Returns ``False`` when there is no active definition or it holds no row
        matching ``key``.

        The edit mutates the active definition in place rather than registering
        a new definition, leaving job bindings and every other row untouched,
        and rewrites the row through the serialize/deserialize pair so the
        stored shape stays canonical.

        The parameters actually stored are the ones the *widget* reports after
        mirroring, not the caller's raw mapping: the table strips implicit
        project defaults, and :meth:`build_states` matches a row's form
        signature against its definition signature.
        """

        definition = self.active_definition()
        if definition is None:
            return False
        config = self.deserialize_config(definition.parameters.get("configuration", {}))
        if config is None:
            return False
        row_key = str(key)
        if not any(self.config_row_key(row) == row_key for row in config.rows):
            return False

        values = dict(parameter_values)
        advanced = (
            tuple(str(name) for name in added_advanced) if added_advanced is not None else None
        )
        mirrored = self._mirror_row_parameters_into_form(row_key, values, advanced)
        if mirrored is not None:
            values, advanced = mirrored

        rows = tuple(
            replace(
                row,
                parameter_values=dict(values),
                added_advanced=(advanced if advanced is not None else row.added_advanced),
            )
            if self.config_row_key(row) == row_key
            else row
            for row in config.rows
        )
        definition.parameters["configuration"] = self.serialize_config(replace(config, rows=rows))

        self._context.persist_ui_state(failure_message=self.parameters_autosave_failure)
        self.refresh_view()
        return True

    def _mirror_row_parameters_into_form(
        self,
        row_key: str,
        parameter_values: Mapping[str, object],
        added_advanced: tuple[str, ...] | None,
    ) -> tuple[dict[str, object], tuple[str, ...] | None] | None:
        """Apply the edit to the widget form state and read the result back.

        Returns the widget's normalized ``(parameter_values, added_advanced)``
        for the row, or ``None`` when the form does not hold it (in which case
        the caller stores its own values — the row is not projected from the
        form anyway).
        """

        def matches(row: Mapping[str, object]) -> bool:
            return self._form_row_matches_key(row, row_key)

        stored = self._view.row_values_to_store(row_key, parameter_values)
        updated = apply_row_parameters_to_form_state(
            self._view.collect_state(),
            row_matches=matches,
            parameter_values=parameter_values if stored is None else stored,
            added_advanced=added_advanced,
            parameter_key=self.form_parameter_key,
        )
        if updated is None:
            return None

        self._view.set_form_state(updated)
        normalized = self._view.collect_state()
        document = self._context.document()
        if document is not None and isinstance(normalized, dict):
            document.ui_state[self.form_state_key] = normalized
        rows = normalized.get("rows", []) if isinstance(normalized, dict) else []
        for row in rows:
            if not isinstance(row, dict) or not matches(row):
                continue
            raw_params = row.get(self.form_parameter_key, {})
            raw_advanced = row.get("added_advanced", [])
            return (
                dict(raw_params) if isinstance(raw_params, dict) else {},
                tuple(str(name) for name in raw_advanced) if isinstance(raw_advanced, list) else (),
            )
        return None

    # --- continuation ("Continue relaxation…") ---

    def row_is_continuable(self, key: object) -> bool:
        """Return whether ``key``'s row has a job in :data:`CONTINUABLE_JOB_STATUSES`.

        Resolves the row's job through :meth:`jobs_for_keys` — never from a
        table's displayed status text, which reads "not converged" for a
        completed-but-unconverged job. Workflows with
        :attr:`refuse_imported_continuation` set also refuse jobs tagged with
        :data:`IMPORTED_JOB_TAG`. Called live at context-menu-open time so
        status changes between refreshes are always reflected.
        """

        jobs = self.jobs_for_keys([key])
        if not jobs:
            return False
        if self.refuse_imported_continuation and IMPORTED_JOB_TAG in (jobs[0].tags or ()):
            return False
        return jobs[0].status in CONTINUABLE_JOB_STATUSES

    def continue_relaxation_dialog_seed(self, key: object) -> dict[str, object] | None:
        """Return the Continue-relaxation dialog seed for row ``key``, if available."""

        return self._view.continue_relaxation_dialog_seed(key)

    def row_settings(self, key: object) -> tuple[dict[str, object], tuple[str, ...]] | None:
        """Return the ``(parameter_values, added_advanced)`` the row ``key`` stores.

        The row's own settings, without the project defaults it inherits.
        ``None`` when there is no active definition or no such row.
        """

        definition = self.active_definition()
        if definition is None:
            return None
        config = self.deserialize_config(definition.parameters.get("configuration", {}))
        if config is None:
            return None
        row_key = str(key)
        row = next((row for row in config.rows if self.config_row_key(row) == row_key), None)
        if row is None:
            return None
        return dict(row.parameter_values), tuple(row.added_advanced)

    def render_row_inputs(
        self,
        key: object,
        parameter_values: Mapping[str, object],
        added_advanced: Sequence[str],
        *,
        already_stored: bool = False,
    ) -> JobInputTexts | None:
        """Render the ``.cell`` and ``.param`` one row would write with ``parameter_values``.

        A pure preview of :meth:`continue_job`: the values go through the same
        normalisation the row applies when it stores an edit, then the row's
        ``JobSpec`` is expanded with them and rendered, without persisting
        anything or touching the filesystem. Powers the Continue-relaxation
        dialog's ``Parameter changes`` table. ``None`` when there is no active
        definition, no host structure, no matching row, or expansion fails.
        """

        document = self._context.document()
        if document is None:
            return None
        definition = self.active_definition()
        if definition is None or not definition.input_structure_ids:
            return None
        config = self._config_for_expansion(definition)
        if config is None:
            return None
        host = document.structures.get(definition.input_structure_ids[0])
        if host is None:
            return None
        row_key = str(key)
        if not any(self.config_row_key(row) == row_key for row in config.rows):
            return None

        if already_stored:
            values = dict(parameter_values)
        else:
            stored = self._view.row_values_to_store(row_key, parameter_values)
            values = dict(parameter_values) if stored is None else stored
        rows = tuple(
            replace(
                row,
                parameter_values=values,
                added_advanced=tuple(str(name) for name in added_advanced),
            )
            if self.config_row_key(row) == row_key
            else row
            for row in config.rows
        )
        try:
            expansion = self._expand_for_host(document, host, replace(config, rows=rows))
        except (ValueError, StructureBridgeError):
            return None
        for spec in expansion.jobs:
            if self._spec_key(spec) == row_key:
                cell_text, param_text = render_job(spec)
                return JobInputTexts(cell=cell_text, param=param_text)
        return None

    def continue_job(
        self,
        key: object,
        parameter_values: Mapping[str, object],
        added_advanced: Sequence[str] | None = None,
    ) -> Job | None:
        """Mutate the row in place, prepare its job for continuation, and re-render.

        Checks :meth:`row_is_continuable` and resolves the open document before
        calling :meth:`update_row_parameters` so a non-continuable row or
        closed project never mutates stored parameters. Calls
        ``ProjectService.prepare_job_continuation``, then :meth:`materialize`
        to rewrite the job directory in place, and appends the provenance
        milestone only after materialization succeeds.
        """

        if not self.row_is_continuable(key):
            return None
        jobs = self.jobs_for_keys([key])
        if not jobs:
            return None
        job = jobs[0]
        document = self._context.document()
        if document is None:
            return None
        if not self.update_row_parameters(key, parameter_values, added_advanced):
            return None
        self._context.project_service.prepare_job_continuation(job)
        if not self.materialize([key]):
            return None
        self._context.project_service.record_job_continuation(
            document, job=job, remote_directory=job.remote_directory
        )
        return job

    # --- result contract ---

    def validate_artifacts(
        self,
        job: Job,
        parsed: CastepResult,
        run: CalculationRun,
        artifacts: ParsedJobArtifacts,
    ) -> str | None:
        """Fail a relaxation that did not converge or left no fresh ``-out.cell``.

        See :func:`~mufinder.app.workflow_controllers.base.relaxation_artifact_failure`
        for the checks and their messages; the carrier is read, not disk.
        """

        return relaxation_artifact_failure(
            job, parsed, run, artifacts, seed_name=self._context.job_seed_name(job)
        )

    # --- view contract ---

    def refresh_view(self) -> None:
        self._view.set_runtime_states(self.build_states())


__all__ = ["RelaxationController", "RelaxationDeps", "RelaxationView"]
