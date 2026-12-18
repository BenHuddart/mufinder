"""Shared controller for the two convergence sweeps (cutoff energy and k-point grid).

A sweep stages one CASTEP singlepoint per sweep value. Its definition's
configuration is a serialised :class:`~mufinder.app.convergence_types.ConvergenceConfig`,
its jobs are bound in a ``job_ids_by_<key>`` mapping, and its rows are keyed by
the sweep value itself. :class:`SweepConvergenceController` implements the
submit, materialize and refresh cycle once; the concrete controllers declare
the sweep parameter, the job calc type, the mapping name and the form-state key
as class attributes and supply three hooks: :meth:`mapping_key` (the key's
spelling in the job mapping), :meth:`parse_mapping_key` (its inverse) and
:meth:`legacy_job_for_key` (the lookup for a definition written before the
mapping existed).

The controller also examines a sweep and adopts its result as the project
default (:meth:`~SweepConvergenceController.examine`,
:meth:`~SweepConvergenceController.adopt`). Two more hooks carry what
differs between the sweeps: ``examiner_input`` (the examiner's points and its
sweep-specific options, among them the k-point grid of each point) and
``record_adopted_default`` (the project-default setter and the pinned overview
snapshot, which names the sweep). The examiner emits the adopted sweep key
itself, and is told which parameters its completed rows ran with differently
(:func:`~mufinder.services.convergence_sweeps.differing_sweep_parameters`). The
examiner dialog, the confirmation and the window refreshes come in through the
deps.

It stores the configuration a Run sends
(:meth:`~SweepConvergenceController.configure`): the configuration is checked
by expanding it on the sweep's cell, then written into the sweep on show, in
place, its job bindings kept; a running or completed row keeps the parameters
its job ran with. A new sweep is registered only when the stage has none or
when the one on show was written before job mappings (the
``register_configured_definition`` hook calls the sweep's project-service
registration, and the new sweep joins the stage's list). A sweep that holds a
job keeps its cell: after a change of host, or when its saved supercell stops
resolving, it cannot run (:meth:`~SweepConvergenceController.pre_submit_check`
says why) and the selector's warning line says so.

The simulation cell belongs to the sweep: the page's ``Simulation cell``
selector shows the cell of the sweep on show
(:meth:`~SweepConvergenceController.refresh_simulation_cell`, which writes that
cell into the stage's selection before resolving it), and is locked once a row
of that sweep has a job. Before that, its three requests move the sweep on show
to another cell in place: pick a saved supercell
(:meth:`~SweepConvergenceController.select_simulation_cell`), go back to the
unit cell (:meth:`~SweepConvergenceController.use_unit_cell`), and pick or
create one in the Supercell Editor
(:meth:`~SweepConvergenceController.create_simulation_cell`), which the window
opens through the ``select_simulation_cell_in_editor`` dep; on a locked sweep
the editor only manages saved supercells. While the project stores no sweep the
selection is the page's own. The ``show_simulation_cell_structure`` hook passes
the resolved cell to a widget that needs more of it than the selector does.

The page's removal signal calls the controller base's row-removal procedure
(:meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.remove_keys`):
each row's job leaves the project and, when its folder holds files, the user
is asked what to do with them. Every question is asked before anything
changes, and a queued or running job is cancelled, through the ``cancel_jobs``
dep, only once the removal is going ahead. This controller supplies the facts:
each row's clean-up item (:meth:`~SweepConvergenceController.removal_items`,
which leaves a job found by name or another listed sweep shows), the jobs a
removal left for its status, and the ``remove_key_from_definition`` hook,
which drops one sweep point from a definition.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

from mufinder.domain.enums import JobStatus
from mufinder.domain.models import CalculationDefinition, Job, Structure
from mufinder.domain.text import plural
from mufinder.persistence.codec import to_jsonable
from mufinder.services.job_file_cleanup import JobCleanupItem
from mufinder.services.job_monitoring import removal_unretrieved_note
from mufinder.services.project_document import ProjectDocument
from mufinder.services.supercell_assets import WorkflowStructureResolution
from mufinder.services.convergence_sweeps import (
    FIRST_SWEEP_NAME,
    add_convergence_sweep,
    pending_sweep_cell,
    convergence_sweep_cell,
    convergence_sweep_ids,
    delete_convergence_sweep,
    differing_sweep_parameters,
    drop_convergence_sweep,
    rename_convergence_sweep,
    sweep_name_problem,
    sweep_names,
    unique_sweep_name,
    update_convergence_sweep,
)
from mufinder.services.definition_mappings import sweep_definition_has_context
from mufinder.workflow import StructureBridgeError, structure_to_spec
from mufinder.workflow.types import JobSpec

from mufinder.app.blocking_call import BlockingCallCancelled
from mufinder.app.convergence_adapter import convergence_job_name, expand_convergence_jobs
from mufinder.app.convergence_types import (
    ROWS_FROM_DEFINITION_FIELD,
    SWEEP_FORMS_FIELD,
    ConvergenceConfig,
    KPointGrid,
    SweepKeyCodec,
    SweepPointRunState,
    SweepTab,
    convergence_config_xc_functional,
    group_sweep_overrides,
    shared_sweep_params,
    sweep_point_params,
)
from mufinder.app.adapter_common import IDENTITY_SUPERCELL
from mufinder.app.workflow_config_codecs import serialize_convergence_config
from mufinder.app.workflow_parameters import structure_species_options
from mufinder.app.workflow_controllers.base import (
    LazyView,
    RowWrites,
    WorkflowControllerContext,
    WorkflowJobController,
    current_view,
    dedupe_jobs,
    require_view,
)
from mufinder.app.workflow_submission import effective_row_status


#: The field of a page's saved examiner state naming the sweep it was made on.
EXAMINER_SWEEP_FIELD = "sweep_id"

#: The job states whose row keeps the parameters its job ran with.
_RAN_STATES = frozenset({JobStatus.ACTIVE, JobStatus.COMPLETED})


def _records_sweep(record: object, definition: CalculationDefinition) -> bool:
    """Return whether a ``configure_*`` ``record`` holds ``definition``'s configuration and cell."""

    parameters = record.parameters  # type: ignore[attr-defined]
    return (
        to_jsonable(parameters.get("configuration"))
        == to_jsonable(definition.parameters.get("configuration"))
        and list(record.input_entity_ids)  # type: ignore[attr-defined]
        == [*definition.input_structure_ids, *definition.input_site_ids]
        and parameters.get("simulation_cell_mode", "unit_cell")
        == definition.parameters.get("simulation_cell_mode", "unit_cell")
        and parameters.get("supercell_source_workflow")
        == definition.parameters.get("supercell_source_workflow")
    )


#: ``add_sweep``'s cell when the caller names none: the cell on show.
SHOWN_CELL: Any = object()

#: The title of the box a run of a sweep whose cell is no longer available shows.
CELL_UNAVAILABLE_TITLE = "Simulation cell not available"
#: Why such a sweep cannot run, after "its" or "This sweep's".
CELL_UNAVAILABLE_REASON = "simulation cell is not available on this host structure."
#: The box's and the page's warning line's text, after "its" or "This sweep's".
CELL_UNAVAILABLE_TEXT = (
    f"{CELL_UNAVAILABLE_REASON} 'New sweep…' starts a sweep on the current cell."
)


def _with_jobs_left(status: str, left: Sequence[Job], shared: Sequence[Job] = ()) -> str:
    """Return a removal's ``status`` with a note of the jobs it left.

    ``left`` are the jobs found by name, ``shared`` the jobs another listed
    sweep also shows.
    """

    if left:
        status = f"{status}; kept {plural(len(left), 'job')} on the Job Dashboard"
    if shared:
        status = f"{status}; kept {plural(len(shared), 'job')} another sweep also shows"
    return status


def _structure_id(payload: object) -> UUID | None:
    """Return the saved supercell id a cell request names, ``None`` for the unit cell."""

    if payload is None:
        return None
    try:
        return UUID(str(payload))
    except ValueError:
        return None


class SweepConvergenceView(Protocol):
    """What a sweep controller needs from its widget."""

    def collect_state(self) -> dict[str, Any]: ...

    def set_runtime_states(self, states: dict[Any, SweepPointRunState]) -> None: ...

    def set_simulation_cell_options(
        self,
        *,
        summary: str,
        assets: list[dict[str, str]],
        selected_structure_id: str | None,
        enabled: bool,
        fallback_warning: str = "",
        locked: bool = False,
    ) -> None: ...

    def set_parameter_species_options(self, species_options: Sequence[str]) -> None: ...

    def remove_keys(self, keys: Sequence[Any], *, sweep_id: UUID | None = None) -> None: ...

    def build_config(self, *, ran_with: bool = True) -> ConvergenceConfig | None: ...

    def set_sweeps(
        self,
        sweeps: Sequence[SweepTab],
        shown: UUID | None,
        *,
        states: Mapping[UUID, Mapping[str, Any]] | None = None,
        reset: bool = False,
    ) -> None: ...

    def set_form_state(self, state: dict[str, Any]) -> None: ...

    def shown_sweep_name(self) -> str: ...

    def shown_rows_state(self) -> dict[str, Any]: ...


class SweepConvergenceDeps(Protocol):
    """The deps fields the shared sweep cycle reads; each sweep's deps add their own."""

    @property
    def deserialize_convergence_config(self) -> Callable[[object], ConvergenceConfig | None]: ...

    @property
    def max_stress_for_job(self) -> Callable[[UUID], float | None]: ...

    @property
    def run_examiner(self) -> Callable[..., dict[str, object]]: ...

    @property
    def confirm_choice(self) -> Callable[..., str]: ...

    @property
    def refresh_after_default_adopted(self) -> Callable[[], None]: ...

    @property
    def select_simulation_cell_in_editor(self) -> Callable[..., None]: ...

    @property
    def refresh_journal_view(self) -> Callable[[], None]: ...

    @property
    def refresh_job_dashboard(self) -> Callable[[], None]: ...


class SweepConvergenceController(WorkflowJobController):
    """Submit, materialize and refresh cycle for one convergence sweep.

    Class attributes a subclass sets, besides the base controller's
    ``calc_types``, ``stage``, ``active_key``, ``no_ready_message`` and, for
    a row removal, ``row_noun`` and ``removed_entry_noun``:

    - ``key_codec``: the sweep's :class:`~mufinder.app.convergence_types.SweepKeyCodec`;
    - ``sweep_parameter``: ``"cut_off_energy"`` or ``"kpoint_mp_grid"``;
    - ``job_calc_type``: the calc type its jobs are created with;
    - ``mapping_name``: the definition's ``job_ids_by_<key>`` mapping;
    - ``form_state_key`` / ``keys_state_field`` / ``rows_state_field`` /
      ``row_key_field`` / ``default_name_prefix``: where the widget's form
      state lives in ``ui_state``, its key list, its configured rows and the
      key inside one of them, and the job-name prefix a sweep saved without
      one is read with;
    - ``examiner_state_key``: where the examiner's state lives in ``ui_state``;
    - ``snapshot_persist_failure_message``: the status shown when saving an
      adopted default's overview snapshot fails;
    - ``simulation_cell_name``: the sweep's name in the status shown when a
      simulation cell is selected;
    - ``output_folder``: the folder under the project's ``files`` its
      definitions write to;
    - ``job_noun`` / ``generated_jobs_name``: the sweep's name in the status
      shown when a configuration is stored, and in the warning shown when
      there is no host structure to generate its jobs on.
    """

    key_codec: SweepKeyCodec[Any]
    sweep_parameter = ""
    job_calc_type = ""
    mapping_name = ""
    form_state_key = ""
    keys_state_field = ""
    rows_state_field = ""
    row_key_field = ""
    default_name_prefix = ""
    examiner_state_key = ""
    snapshot_persist_failure_message = ""
    simulation_cell_name = ""
    output_folder = ""
    job_noun = ""
    generated_jobs_name = ""

    def __init__(
        self,
        context: WorkflowControllerContext,
        deps: SweepConvergenceDeps,
        view: SweepConvergenceView | LazyView[Any],
    ) -> None:
        super().__init__(context)
        self._deps = deps
        self._view_handle = view
        # The document and message of a saved cell that stopped resolving. Resolving
        # rewrites the selection to the unit cell, so only the first resolution can
        # see the fallback; this keeps it until the user chooses a cell.
        self._simulation_cell_fallback: tuple[ProjectDocument, str] | None = None
        # The project whose sweeps the page shows (:meth:`restore_view`).
        self._restored_document: ProjectDocument | None = None
        # The jobs the rows on show held when the Job Dashboard was last redrawn
        # for this page (:meth:`refresh_view`); ``None`` before the first.
        self._dashboard_job_ids: frozenset[UUID] | None = None
        # While that redraw runs, each of those jobs' row key, which
        # :meth:`key_for_job` answers from instead of building the states again.
        self._row_keys_in_redraw: dict[UUID, Any] | None = None

    # --- hooks ---

    def _current_view(self) -> Any:
        return current_view(self._view_handle)

    @property
    def _view(self) -> Any:
        return require_view(self._view_handle)

    @_view.setter
    def _view(self, value: Any) -> None:
        self._view_handle = value

    def mapping_key(self, key: Any) -> str:
        """Return ``key``'s spelling in the definition's job mapping."""

        raise NotImplementedError

    def parse_mapping_key(self, raw: object) -> Any | None:
        """Return the sweep key a job-mapping key spells, or ``None``."""

        raise NotImplementedError

    def legacy_job_for_key(self, definition: CalculationDefinition, key: Any) -> Job | None:
        """Return the job for ``key`` of a definition with no job mapping."""

        raise NotImplementedError

    # --- definition and job lookups ---

    def active_config(self) -> tuple[CalculationDefinition | None, ConvergenceConfig | None]:
        """Return the active definition and its sweep configuration.

        The configuration is ``None`` when it does not deserialise or sweeps
        another parameter.
        """

        definition = self.active_definition()
        if definition is None:
            return None, None
        config = self._deps.deserialize_convergence_config(
            definition.parameters.get("configuration", {})
        )
        if config is None or config.sweep_parameter != self.sweep_parameter:
            return definition, None
        return definition, config

    def config_keys(self, config: ConvergenceConfig) -> tuple[Any, ...]:
        """Return ``config``'s sweep values as keys, in order and without repeats."""

        return tuple(
            dict.fromkeys(
                key
                for raw in config.sweep_values
                if (key := self.key_codec.coerce(raw)) is not None
            )
        )

    def definition_for_sweep_key(
        self, key: Any
    ) -> tuple[CalculationDefinition | None, ConvergenceConfig | None]:
        """Return the active definition and configuration when they sweep ``key``."""

        definition, config = self.active_config()
        if (
            definition is None
            or config is None
            or self.normalize(key) not in self.config_keys(config)
        ):
            return None, None
        return definition, config

    def job_for_sweep_key(self, definition: CalculationDefinition, key: Any) -> Job | None:
        """Return the job ``definition`` binds to its ``key`` sweep point.

        A definition carrying the ``mapping_name`` mapping answers from it
        alone; one written before the mapping existed falls back to
        :meth:`legacy_job_for_key`.
        """

        if isinstance(definition.parameters.get(self.mapping_name), dict):
            return self.job_for_key(
                definition, self.mapping_key(key), mapping_name=self.mapping_name
            )
        return self.legacy_job_for_key(definition, key)

    def finds_jobs_by_name(self, definition: CalculationDefinition | None) -> bool:
        """Return whether ``definition`` was written before job mappings, so finds jobs by name.

        A job found by name alone may belong to another sweep whose job has the same
        name, so removing a row or the sweep leaves it, and its files, in the project.
        """

        return definition is not None and not isinstance(
            definition.parameters.get(self.mapping_name), dict
        )

    def job_name(self, name_prefix: str, key: Any) -> str:
        return convergence_job_name(name_prefix, key, sweep_parameter=self.sweep_parameter)

    # --- submission contract ---

    def normalize(self, value: object) -> Any:
        return self.key_codec.normalize(value)

    # ``is_ready`` uses the shared base default
    # (:func:`~mufinder.app.workflow_submission.workflow_row_state_is_ready`),
    # so convergence rows use the same submit-eligibility predicate as every
    # other workflow.

    def build_states(self) -> dict[Any, SweepPointRunState]:
        """Return each row's state, keyed by sweep value, in the form's order.

        A row whose value the active definition sweeps shows that value's job,
        whatever else the form adds or leaves out and whatever its job-name
        prefix; any other row reads ``ready``, labelled with the form's
        prefix, which names only the jobs created from then on. With no rows
        in the form, the definition's values are the rows. A running or
        completed row carries the parameters its job ran with, from the
        definition's configuration.
        """

        document = self._context.document()
        if document is None:
            return {}

        form_prefix, form_keys = self.form_snapshot()
        states: dict[Any, SweepPointRunState] = {
            key: SweepPointRunState(status="ready", job_label=self.job_name(form_prefix, key))
            for key in form_keys
        }

        definition, config = self.active_config()
        if definition is None or config is None:
            return states

        config_keys = self.config_keys(config)
        shown = [key for key in config_keys if key in states] if form_keys else config_keys
        by_name = self.finds_jobs_by_name(definition)
        others = set() if by_name else self.jobs_other_sweeps_show(definition)
        for key in shown:
            job = self.job_for_sweep_key(definition, key)
            if job is None:
                if not form_keys:
                    states[key] = SweepPointRunState(
                        status="ready", job_label=self.job_name(config.name_prefix, key)
                    )
                continue
            states[key] = SweepPointRunState(
                status=effective_row_status(job),
                total_energy=self._context.total_energy_for_job(job.id),
                max_force=self._context.max_force_for_job(job.id),
                max_stress=self._deps.max_stress_for_job(job.id),
                job_id=job.id,
                job_label=job.label,
                parameters=(sweep_point_params(config, key) if job.status in _RAN_STATES else None),
                found_by_name=by_name,
                shown_by_another_sweep=job.id in others,
            )
        return states

    def jobs_for_keys(self, keys: list[object]) -> list[Job]:
        document = self._context.document()
        if document is None:
            return []

        states = self.build_states()
        jobs: list[Job] = []
        for raw in keys:
            key = self.key_codec.coerce(raw)
            state = states.get(key) if key is not None else None
            job = (
                document.jobs.get(state.job_id)
                if state is not None and state.job_id is not None
                else None
            )
            if job is not None:
                jobs.append(job)
        return dedupe_jobs(jobs)

    @property
    def planned_calc_type(self) -> str:  # type: ignore[override]
        return self.job_calc_type

    def describe_rows(
        self, keys: list[object], *, also: Collection[UUID] = ()
    ) -> tuple[CalculationDefinition, Path, list[tuple[str, JobSpec | None, Job | None]]] | None:
        """Return the active sweep definition, its output folder and each selected point.

        Each row is ``(mapping key, spec, job)`` for a key the active
        configuration sweeps; every selected key counts (``also`` adds
        nothing). The points expand on the sweep's cell as
        ``repair_supercell_asset_if_needed`` would leave it, without changing
        it: the repair itself waits until the submission is accepted
        (:meth:`rows_written`). A new job is named after the sweep
        (:meth:`job_prefix`). Changes nothing.
        """

        document = self._context.document()
        if document is None:
            return None
        definition, config = self.active_config()
        if definition is None or config is None or not definition.input_structure_ids:
            return None
        structure = self._context.project_service.repaired_supercell_structure(
            document, structure_id=definition.input_structure_ids[0]
        )
        output_root = self._context.definition_output_directory(definition)
        if structure is None or output_root is None:
            return None
        swept = set(self.config_keys(config))
        wanted = [key for raw in keys if (key := self.normalize(raw)) in swept]
        config = replace(config, name_prefix=self.job_prefix(config))
        specs = expand_convergence_jobs(structure=structure_to_spec(structure), config=config).jobs
        desired = {self.job_name(config.name_prefix, key): key for key in wanted}
        rows = [
            (self.mapping_key(key), spec, self.job_for_sweep_key(definition, key))
            for spec in specs
            if (key := desired.get(spec.name)) is not None
        ]
        return definition, output_root, rows

    def rows_written(self, definition: CalculationDefinition, written: RowWrites) -> None:
        """Rebuild the sweep cell's supercell asset if it lacks its host's spins, once a job goes.

        Through :meth:`when_going`, so a submission none of whose jobs goes
        ahead leaves the cell as it was; the repair is done once.
        """

        document = self._context.document()
        if document is None or not definition.input_structure_ids:
            return
        repair = partial(
            self._context.project_service.repair_supercell_asset_if_needed,
            document,
            structure_id=definition.input_structure_ids[0],
        )
        for job in written.jobs:
            self.when_going(job, repair)

    # --- row removal ---

    def remove_key_from_definition(self, definition: CalculationDefinition, key: Any) -> bool:
        """Drop the sweep point ``key`` from ``definition``; return whether it was deleted."""

        raise NotImplementedError

    def removal_items(self, keys: Sequence[Any]) -> list[JobCleanupItem]:
        """Return the clean-up item of each row of ``keys`` (:meth:`removal_cleanup_item`).

        For the base's row removal
        (:meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.remove_keys`),
        which the page's removal signal calls. A row whose job was found by
        name, or another listed sweep also shows, goes without it
        (:meth:`leaves_job`).
        """

        active = self.active_definition()
        # Once for the whole removal: which jobs another listed sweep holds.
        others = self.jobs_other_sweeps_show(active) if active is not None else set()
        return [self.removal_cleanup_item(self.normalize(key), others=others) for key in keys]

    def removed_row_name(self, item: JobCleanupItem) -> str:
        return self.key_codec.describe(item.key[0])  # type: ignore[index]

    def removal_status(self, removed: Sequence[JobCleanupItem], count: int) -> str:
        """Return the removal's status, with the jobs it left (:func:`_with_jobs_left`)."""

        return _with_jobs_left(super().removal_status(removed, count), *self._jobs_left(removed))

    def drop_removed_rows(self, removed: Sequence[JobCleanupItem]) -> None:
        """Drop the rows ``removed`` from the page and the sweep on show, then save.

        A sweep stays listed when its last row goes: an empty sweep is an
        empty tab. The project is then saved through
        :meth:`autosave_after_removal`, so reopening without saving does not
        bring the rows back. The page's own repeated and unreadable rows have
        left the table by then, with these (the widget's ``remove_keys``).
        """

        document = self._context.document()
        keys: list[Any] = []
        for item in removed:
            key, definition = item.key  # type: ignore[misc]
            if (
                document is not None
                and definition is not None
                and self.remove_key_from_definition(definition, key)
            ):
                drop_convergence_sweep(document, self.stage, definition.id)
            keys.append(key)
        if (view := self._current_view()) is not None:
            view.remove_keys(keys)
        if document is not None:
            self.autosave_after_removal()

    def _jobs_left(self, items: Sequence[JobCleanupItem]) -> tuple[list[Job], list[Job]]:
        """Return the jobs the removal of the rows of ``items`` leaves in the project.

        First the jobs found by name, then the jobs another listed sweep also
        shows (:meth:`jobs_other_sweeps_show`). Found before the rows leave
        their sweep, which stops it finding them.
        """

        active = self.active_definition()
        others = self.jobs_other_sweeps_show(active) if active is not None else set()
        by_name: list[Job] = []
        shared: list[Job] = []
        for item in items:
            key, definition = item.key  # type: ignore[misc]
            if definition is None or (job := self.job_for_sweep_key(definition, key)) is None:
                continue
            if self.finds_jobs_by_name(definition):
                by_name.append(job)
            elif job.id in others:
                shared.append(job)
        return dedupe_jobs(by_name), dedupe_jobs(shared)

    def jobs_other_sweeps_show(self, definition: CalculationDefinition) -> set[UUID]:
        """Return the ids of the jobs a listed sweep other than ``definition`` binds.

        Only a sweep with a job mapping claims a job: a name is no claim. A job
        bound only by a sweep the page does not list is not counted.
        """

        return {
            job.id
            for other in self.listed_sweeps()
            if other.id != definition.id and not self.finds_jobs_by_name(other)
            for job in self.sweep_jobs(other)
        }

    def leaves_job(
        self,
        definition: CalculationDefinition,
        job: Job,
        others: Collection[UUID] | None = None,
    ) -> bool:
        """Return whether removing a row of ``definition`` that shows ``job`` leaves the job.

        It does when the sweep finds its jobs by name (:meth:`finds_jobs_by_name`)
        or another listed sweep also shows the job (``others``, else
        :meth:`jobs_other_sweeps_show`): the job, its records and its files stay,
        and nothing is cancelled.
        """

        if self.finds_jobs_by_name(definition):
            return True
        return job.id in (self.jobs_other_sweeps_show(definition) if others is None else others)

    def jobs_for_removed_rows(self, labels: Collection[str]) -> list[Job]:
        """Return the jobs the rows ``labels`` name, leaving out those another listed sweep holds.

        A job another listed sweep binds is that sweep's, whatever an older
        definition the page does not list says, so a row's new job never takes
        its folder.
        """

        jobs = super().jobs_for_removed_rows(labels)
        active = self.active_definition()
        if active is None:
            return jobs
        others = self.jobs_other_sweeps_show(active)
        return [job for job in jobs if job.id not in others]

    def removal_cleanup_item(
        self,
        key: Any,
        sweep: tuple[CalculationDefinition, ConvergenceConfig | None] | None = None,
        *,
        others: Collection[UUID] | None = None,
    ) -> JobCleanupItem:
        """Return the clean-up item for removing the row of ``key``.

        Of the sweep ``sweep`` (its definition and configuration), or of the
        sweep on show when it sweeps ``key``. Its directory is
        ``<definition output>/<job label>``, named after the key's job or,
        without one, after the label the sweep would give it; archived files
        stay under the definition's output directory. ``key`` is ``(key,
        definition)``, so the key can be dropped from the definition once its
        files are dealt with. A sweep that finds its jobs by name
        (:meth:`finds_jobs_by_name`) owns neither the job a name finds nor the
        folder of that name, which may be another sweep's: its item only drops
        the key, and the job and folder stay. So does the item of a row whose
        job another listed sweep also shows (:meth:`leaves_job`, with ``others``
        when the caller has them): the job stays with that sweep, with its
        records and its files.
        """

        cleanup = self._context.job_file_cleanup
        definition, config = self.definition_for_sweep_key(key) if sweep is None else sweep
        job = self.job_for_sweep_key(definition, key) if definition is not None else None
        if self.finds_jobs_by_name(definition) or (
            definition is not None and job is not None and self.leaves_job(definition, job, others)
        ):
            label = job.label if job is not None else self.key_codec.describe(key)
            return JobCleanupItem(label=label, key=(key, definition))

        job_label = None
        if job is not None:
            job_label = job.label
        elif config is not None:
            job_label = self.job_name(config.name_prefix, key)

        output_root = (
            self._context.definition_output_directory(definition)
            if definition is not None
            else None
        )
        job_dir = output_root / job_label if output_root is not None and job_label else None
        return JobCleanupItem(
            label=job_label or self.key_codec.describe(key),
            jobs=(job,) if job is not None else (),
            directory=job_dir if cleanup.directory_on_disk(job_dir) else None,
            archive_root=output_root,
            key=(key, definition),
        )

    # --- view contract ---

    def clear_runtime_state(self) -> None:
        if (view := self._current_view()) is not None:
            view.set_runtime_states({})
        self._dashboard_job_ids = None

    def refresh_view(self) -> None:
        document = self._context.document()
        view = self._current_view()
        if document is None:
            if view is not None:
                view.set_runtime_states({})
            self._dashboard_job_ids = None
            return
        if view is not None and self._restored_document is document:
            # Until the page has been given this project's sweeps, its tabs are
            # the last project's, which must not be saved into this one.
            self.refresh_sweeps()
            # The selector shows the cell of the sweep on show, and locks with it.
            self.refresh_simulation_cell()
        states = self.build_states()
        if view is not None:
            view.set_runtime_states(states)
        self._redraw_dashboard_for_rows_on_show(states)

    def _redraw_dashboard_for_rows_on_show(self, states: dict[Any, SweepPointRunState]) -> None:
        """Redraw the Job Dashboard when the jobs the rows on show hold have changed.

        The dashboard's ``Resubmit…`` runs a job's row on the sweep on show, and
        :meth:`key_for_job` answers from these states alone, so a job that
        leaves or joins them loses or gains it. Every way they change (a tab,
        ``New Sweep…``, ``Remove Sweep``, an edit of the rows, opening a
        project) ends here.
        """

        row_keys = {state.job_id: key for key, state in states.items() if state.job_id is not None}
        job_ids = frozenset(row_keys)
        if job_ids == self._dashboard_job_ids:
            return
        self._dashboard_job_ids = job_ids
        # The redraw asks key_for_job about every ended job; nothing it does
        # changes these states, so they answer.
        self._row_keys_in_redraw = row_keys
        try:
            self._deps.refresh_job_dashboard()
        finally:
            self._row_keys_in_redraw = None

    def key_for_job(self, job_id: UUID) -> object | None:
        """Return the key of the row on the sweep on show bound to ``job_id``, or ``None``.

        :meth:`jobs_for_keys` reads the same states, so the base class's second
        pass, which rebuilds them for every key, could find nothing more. The Job
        Dashboard asks this of every ended job each time it is redrawn; during a
        redraw :meth:`refresh_view` starts, the states it built answer, and during
        any other, those of :meth:`answering_rows_once`.
        """

        if self._row_keys_in_redraw is not None:
            return self._row_keys_in_redraw.get(job_id)
        if (index := self._open_row_index()) is not None:
            return index.bound.get(job_id)
        states = self.build_states()
        return next((key for key, state in states.items() if state.job_id == job_id), None)

    # --- sweep tabs ---

    def connect_page(self, *, shutting_down: Callable[[], bool]) -> None:
        """Bind one sweep widget. The window handles the shared job menu actions."""

        def store_form(state: dict) -> None:
            document = self._context.document()
            if document is None or shutting_down():
                return
            document.ui_state[self.form_state_key] = state
            self.refresh_view()

        view: Any = self._view
        view.configure_requested.connect(lambda config: self.configure(config))
        view.examine_requested.connect(lambda: self.examine())
        view.form_state_changed.connect(store_form)
        view.simulation_cell_create_requested.connect(lambda: self.create_simulation_cell())
        view.simulation_cell_selection_requested.connect(
            lambda payload: self.select_simulation_cell(payload)
        )
        view.simulation_cell_use_unit_cell_requested.connect(lambda: self.use_unit_cell())
        view.submit_local_requested.connect(lambda values: self.submit(values, target="local"))
        view.submit_cluster_requested.connect(lambda values: self.submit(values, target="cluster"))
        getattr(view, view._REMOVE_SIGNAL).connect(self.remove_keys)
        self.connect_sweep_tabs()

    def connect_sweep_tabs(self) -> None:
        """Answer the page's tab requests: show, add, rename and remove a sweep.

        The page's row removals also end their confirmation with
        :meth:`removal_note`, and Remove sweep with :meth:`sweep_removal_note`.
        """

        view: Any = self._view
        view.set_removal_note_providers(self.removal_note, self.sweep_removal_note)
        view.sweep_shown.connect(self.show_sweep)
        view.new_sweep_requested.connect(self.add_sweep)
        view.rename_sweep_requested.connect(self.rename_sweep)
        view.remove_sweep_requested.connect(self.remove_sweep)

    def sweep_removal_note(self, sweep_id: object) -> str:
        """Return the warning removing the listed sweep ``sweep_id`` gives, or ``""``.

        For Remove sweep's confirmation: the jobs the sweep takes (not those it
        found by name, nor those another listed sweep shows, which stay) that
        may still have output on a cluster
        (:func:`~mufinder.services.job_monitoring.removal_unretrieved_note`).
        """

        definition = next((sweep for sweep in self.listed_sweeps() if sweep.id == sweep_id), None)
        if definition is None or self.finds_jobs_by_name(definition):
            return ""
        others = self.jobs_other_sweeps_show(definition)
        return removal_unretrieved_note(
            [job for job in self.sweep_jobs(definition) if job.id not in others]
        )

    def listed_sweeps(self) -> list[CalculationDefinition]:
        """Return the sweeps the page shows, in tab order.

        The stage's sweep list; a sweep on show that the list lacks (a stage
        stored before the list existed) is added to it.
        """

        document = self._context.document()
        if document is None:
            return []
        ids = convergence_sweep_ids(document, self.stage)
        if not ids:
            active = self.active_definition()
            if active is None:
                return []
            add_convergence_sweep(document, self.stage, active.id)
            ids = [active.id]
        return [document.calculations[definition_id] for definition_id in ids]

    def sweep_keys(self, definition: CalculationDefinition) -> tuple[Any, ...]:
        """Return the keys of the sweep ``definition``: its values, then any other bound key.

        A value edited away after its job ran stays bound in the job mapping;
        it counts, so the sweep's jobs are all found.
        """

        config = self._deps.deserialize_convergence_config(
            definition.parameters.get("configuration", {})
        )
        keys = (
            list(self.config_keys(config))
            if config is not None and config.sweep_parameter == self.sweep_parameter
            else []
        )
        mapping = definition.parameters.get(self.mapping_name)
        for raw in mapping if isinstance(mapping, dict) else ():
            key = self.parse_mapping_key(raw)
            if key is not None and (key := self.normalize(key)) not in keys:
                keys.append(key)
        return tuple(keys)

    def sweep_jobs(self, definition: CalculationDefinition) -> list[Job]:
        """Return the jobs the rows of the sweep ``definition`` hold, whatever their state."""

        return dedupe_jobs(
            [
                job
                for key in self.sweep_keys(definition)
                if (job := self.job_for_sweep_key(definition, key)) is not None
            ]
        )

    def sweep_tabs(self) -> tuple[list[SweepTab], UUID | None]:
        """Return the page's tabs and the id of the one on show.

        One tab per listed sweep, named after it; a sweep is renamable while
        none of its rows has a job. While the project stores no sweep the page
        has one, named as the form state saved it, else ``Sweep 1``.
        """

        document = self._context.document()
        sweeps = self.listed_sweeps()
        if document is None or not sweeps:
            return [SweepTab(sweep_id=None, name=self._unstored_sweep_name())], None
        names = sweep_names(document, self.stage)
        jobs_by_sweep = {definition.id: self.sweep_jobs(definition) for definition in sweeps}
        tabs: list[SweepTab] = []
        for definition in sweeps:
            jobs = jobs_by_sweep[definition.id]
            # A job another sweep binds stays with it when this one goes; a name is no claim.
            shared = {
                job.id
                for other in sweeps
                if other.id != definition.id and not self.finds_jobs_by_name(other)
                for job in jobs_by_sweep[other.id]
            }
            tabs.append(
                SweepTab(
                    sweep_id=definition.id,
                    name=names.get(definition.id, self.default_name_prefix),
                    renamable=not jobs,
                    job_count=len(jobs),
                    active_job_count=(
                        0
                        if self.finds_jobs_by_name(definition)
                        else sum(
                            job.status == JobStatus.ACTIVE and job.id not in shared for job in jobs
                        )
                    ),
                    jobs_found_by_name=self.finds_jobs_by_name(definition),
                    shared_job_count=(
                        0
                        if self.finds_jobs_by_name(definition)
                        else sum(job.id in shared for job in jobs)
                    ),
                )
            )
        shown = self.shown_sweep()
        return tabs, shown.id if shown is not None else None

    def shown_sweep(self) -> CalculationDefinition | None:
        """Return the listed sweep on show: the active one, else the first; ``None`` when none is."""

        sweeps = self.listed_sweeps()
        active = self.active_definition()
        if active is not None and any(definition.id == active.id for definition in sweeps):
            return active
        return sweeps[0] if sweeps else None

    def cell_locked(self) -> bool:
        """Return whether the sweep on show keeps its cell: one of its rows has a job.

        A ``defined`` job counts, as for a rename.
        """

        shown = self.shown_sweep()
        return shown is not None and bool(self.sweep_jobs(shown))

    def cell_unavailable(self) -> bool:
        """Return whether the sweep on show holds a job on a cell that is no longer available.

        After a change of host, or when its saved supercell no longer resolves, a
        sweep's cell resolves to another cell. A sweep with a job (:meth:`cell_locked`)
        keeps its cell, so it cannot run here; a jobless one moves.
        """

        document = self._context.document()
        if document is None or self.shown_sweep() is None:
            return False
        return self._cell_gone(document, self._resolve_simulation_cell(document))

    def _cell_gone(
        self, document: ProjectDocument, resolution: WorkflowStructureResolution
    ) -> bool:
        """Return whether the sweep on show holds a job and ``resolution`` is not its cell.

        Its cell is its input structure and simulation-cell mode; the supercell's
        source workflow is provenance, which may change while the cell does not.
        Without a resolved structure the question does not arise. A sweep saved
        before job mappings holds a job when its rows find one by name
        (:meth:`sweep_jobs`), and is treated as any other.
        """

        shown = self.shown_sweep()
        if shown is None or resolution.structure is None or not self.sweep_jobs(shown):
            return False
        structure_id, _output, mode, _source_workflow = self._cell_context(document, resolution)
        return not (
            shown.input_structure_ids == [structure_id]
            and str(shown.parameters.get("simulation_cell_mode", "unit_cell")) == mode
        )

    def pre_submit_check(self, keys: list[object]) -> bool:
        """Refuse to run a sweep whose cell is no longer available (:meth:`cell_unavailable`).

        Every run of the page's rows comes here: the run buttons, the row menu
        and the Job Dashboard's ``Resubmit…``. Nothing is registered or submitted.
        """

        if not self.cell_unavailable():
            return True
        document = self._context.document()
        shown = self.shown_sweep()
        name = (
            sweep_names(document, self.stage).get(shown.id, "")
            if document is not None and shown is not None
            else ""
        )
        self._context.show_warning(
            CELL_UNAVAILABLE_TITLE,
            f"Sweep '{name}' cannot run: its {CELL_UNAVAILABLE_TEXT}",
        )
        return False

    def _unstored_sweep_name(self) -> str:
        document = self._context.document()
        persisted = document.ui_state.get(self.form_state_key) if document is not None else None
        name = str(persisted.get("name_prefix", "")).strip() if isinstance(persisted, dict) else ""
        return name if name and sweep_name_problem(name, ()) is None else FIRST_SWEEP_NAME

    def refresh_sweeps(
        self, *, states: Mapping[UUID, Mapping[str, Any]] | None = None, reset: bool = False
    ) -> None:
        """Show the page's tabs as the project lists its sweeps (see :meth:`sweep_tabs`).

        ``states`` gives the rows of a tab the page has no tab for yet;
        ``reset`` drops every tab first.
        """

        if (view := self._current_view()) is None:
            return
        tabs, shown = self.sweep_tabs()
        view.set_sweeps(tabs, shown, states=states, reset=reset)

    def restore_view(self) -> None:
        """Show the sweeps of the project just opened, each with its saved rows.

        A sweep's rows are its entry in the form state's ``sweep_forms``; the
        sweep on show without one takes the form state's own rows, as one
        sweep's page saved them, and any other sweep, or one whose saved form
        lists no row, takes its configuration's values and parameters.
        """

        document = self._context.document()
        if document is None:
            return
        saved = document.ui_state.get(self.form_state_key, {})
        form = dict(saved) if isinstance(saved, dict) else {}
        raw_forms = form.get(SWEEP_FORMS_FIELD)
        forms = raw_forms if isinstance(raw_forms, dict) else {}
        shown_sweep = self.shown_sweep()
        if (
            shown_sweep is not None
            and not self.sweep_jobs(shown_sweep)
            and pending_sweep_cell(document, self.stage, shown_sweep) is not None
        ):
            self._move_shown_sweep_to_selection(document)
        tabs, shown = self.sweep_tabs()
        examiner_state = document.ui_state.get(self.examiner_state_key)
        if (
            shown is not None
            and isinstance(examiner_state, dict)
            and EXAMINER_SWEEP_FIELD not in examiner_state
        ):
            # A state saved before sweeps had tabs was made on the sweep on show.
            examiner_state[EXAMINER_SWEEP_FIELD] = str(shown)
        restored: dict[str, Any] = {}
        for tab in tabs:
            if tab.sweep_id is None:
                continue
            rows = forms.get(str(tab.sweep_id))
            if isinstance(rows, dict) and self._form_lists_rows(rows):
                restored[str(tab.sweep_id)] = rows
            elif tab.sweep_id == shown and self._form_lists_rows(form):
                restored[str(tab.sweep_id)] = form
            else:
                definition = document.calculations[tab.sweep_id]
                restored[str(tab.sweep_id)] = self._rows_from_definition(
                    definition, form if tab.sweep_id == shown else {}
                )
        view = self._current_view()
        if view is None:
            if (
                shown is not None
                and not self._form_lists_rows(form)
                and isinstance((shown_rows := restored.get(str(shown))), dict)
                and self._form_lists_rows(shown_rows)
            ):
                document.ui_state[self.form_state_key] = {
                    **form,
                    **shown_rows,
                    SWEEP_FORMS_FIELD: restored,
                }
            return
        self._restored_document = document
        view.set_sweeps(tabs, shown, reset=True)
        view.set_form_state({**form, SWEEP_FORMS_FIELD: restored})

    def _form_lists_rows(self, state: Mapping[str, Any]) -> bool:
        """Return whether a saved form state lists a value or a configured row."""

        raw_keys = state.get(self.keys_state_field, [])
        if isinstance(raw_keys, list) and any(
            self.key_codec.coerce(raw) is not None for raw in raw_keys
        ):
            return True
        raw_rows = state.get(self.rows_state_field, [])
        return isinstance(raw_rows, list) and any(
            isinstance(entry, dict)
            and self.key_codec.coerce(entry.get(self.row_key_field)) is not None
            for entry in raw_rows
        )

    def _rows_from_definition(
        self, definition: CalculationDefinition, saved: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Return the rows of a sweep saved with none: its configuration's values and groups.

        The saved form state's configured rows, when ``saved`` has them, are kept.
        """

        configuration = definition.parameters.get("configuration", {})
        if not isinstance(configuration, dict):
            return {}
        # The definition stores its sweep as ``sweep_values``; the form keeps
        # its key list under its own field name.
        recovered = dict(configuration)
        sweep_values = recovered.pop("sweep_values", [])
        recovered[self.keys_state_field] = (
            list(sweep_values) if isinstance(sweep_values, list) else []
        )
        rows = saved.get(self.rows_state_field)
        if isinstance(rows, list):
            recovered[self.rows_state_field] = rows
            return recovered
        config = self._deps.deserialize_convergence_config(configuration)
        if config is not None and config.sweep_parameter == self.sweep_parameter:
            # Each value with the parameters the sweep stores for it; a row whose
            # parameters are the page's defaults reads as using them.
            # A row's own values beyond the shared ones stay shown in its dialog.
            recovered[ROWS_FROM_DEFINITION_FIELD] = True
            recovered[self.rows_state_field] = [
                {
                    self.row_key_field: self.key_codec.to_state(key),
                    "params": sweep_point_params(config, key),
                    "added_advanced": sorted(
                        name
                        for members, override in config.overrides.items()
                        if key in members
                        for name in override
                    ),
                }
                for key in self.config_keys(config)
            ]
        return recovered

    def show_sweep(self, sweep_id: object) -> None:
        """Show the listed sweep ``sweep_id``, the user's choice of tab; it is remembered."""

        document = self._context.document()
        if document is None or not isinstance(sweep_id, UUID):
            return
        if sweep_id not in {definition.id for definition in self.listed_sweeps()}:
            return
        document.ui_state[self.active_key] = str(sweep_id)
        self.refresh_view()

    def reveal_job(self, job_id: UUID) -> None:
        """Show the listed sweep whose row holds ``job_id``, unless the sweep on show has one."""

        if self.key_for_job(job_id) is not None:
            return
        active = self.active_definition()
        for definition in self.listed_sweeps():
            if definition is active:
                continue
            config = self._deps.deserialize_convergence_config(
                definition.parameters.get("configuration", {})
            )
            if config is None or config.sweep_parameter != self.sweep_parameter:
                continue
            if any(
                (job := self.job_for_sweep_key(definition, key)) is not None and job.id == job_id
                for key in self.config_keys(config)
            ):
                self.show_sweep(definition.id)
                return

    def add_sweep(self, name: str, rows: Mapping[str, Any], cell: object = SHOWN_CELL) -> None:
        """Add the sweep ``New Sweep…`` asked for, named ``name``, with ``rows``, and show it.

        The sweep is stored at once, with no values, on ``cell``: the saved
        supercell it names, ``None`` for the unit cell, or the cell on show when
        it is left out. Its rows are form state until it runs. A page whose sweep was not stored yet stores it first, on the
        page's cell, so both are listed.
        """

        document = self._context.document()
        if document is None:
            self._context.show_info("No project", "Create or open a project first.")
            return
        name = name.strip()
        tabs, _shown = self.sweep_tabs()
        problem = sweep_name_problem(name, [tab.name for tab in tabs])
        if problem is not None:
            self._context.show_warning("Sweep name refused", problem)
            return
        resolution = self._resolve_simulation_cell(document)
        if resolution.structure is None:
            self._context.show_warning(
                "No host structure", "Load a host structure before adding a sweep."
            )
            return
        chosen = resolution if cell is SHOWN_CELL else self._resolve_chosen_cell(document, cell)
        if chosen is None:
            self.refresh_simulation_cell()
            return
        if not self.listed_sweeps():
            self._register_empty_sweep(document, resolution, self._view.shown_sweep_name())
        definition = self._register_empty_sweep(document, chosen, name)
        document.ui_state[self.active_key] = str(definition.id)
        self.refresh_sweeps(states={definition.id: dict(rows)})
        self.refresh_view()
        self._context.status_message(f"Added sweep '{name}'")

    def _resolve_chosen_cell(
        self, document: ProjectDocument, cell: object
    ) -> WorkflowStructureResolution | None:
        """Select and resolve the cell ``cell`` names; ``None``, with a warning, when it cannot be."""

        structure_id = _structure_id(cell)
        try:
            if structure_id is None:
                self._context.project_service.clear_workflow_supercell_selection(
                    document, self.stage
                )
            else:
                self._context.project_service.use_workflow_supercell_asset(
                    document, workflow_stage=self.stage, asset_structure_id=structure_id
                )
        except ValueError as exc:
            self._context.show_warning("Simulation cell unavailable", str(exc))
            return None
        return self._resolve_simulation_cell(document, follow_sweep=False)

    def _register_empty_sweep(
        self, document: ProjectDocument, resolution: WorkflowStructureResolution, name: str
    ) -> CalculationDefinition:
        """Store and list a sweep named ``name`` with no values, on the resolved cell."""

        structure_id, output_directory, mode, source_workflow = self._cell_context(
            document, resolution
        )
        definition = self.register_configured_definition(
            document,
            input_structure_id=structure_id,
            parameters=serialize_convergence_config(
                ConvergenceConfig(sweep_parameter=self.sweep_parameter, name_prefix=name)
            ),
            output_directory=output_directory,
            simulation_cell_mode=mode,
            supercell_source_workflow=source_workflow,
        )
        add_convergence_sweep(document, self.stage, definition.id)
        return definition

    def rename_sweep(self, sweep_id: object, name: str) -> None:
        """Rename the listed sweep ``sweep_id`` to ``name``, while none of its rows has a job."""

        document = self._context.document()
        definition = next((sweep for sweep in self.listed_sweeps() if sweep.id == sweep_id), None)
        if document is None or definition is None:
            return
        name = name.strip()
        names = sweep_names(document, self.stage)
        if self.sweep_jobs(definition):
            self._context.show_warning(
                "Sweep not renamed",
                f"Sweep '{names.get(definition.id, '')}' has a job, and its jobs are named "
                "after it, so it keeps its name.",
            )
            return
        problem = sweep_name_problem(
            name, [other for other_id, other in names.items() if other_id != definition.id]
        )
        if problem is not None:
            self._context.show_warning("Sweep name refused", problem)
            return
        rename_convergence_sweep(definition, name)
        self.refresh_view()
        self._context.status_message(f"Renamed sweep to '{name}'")

    def remove_sweep(self, sweep_id: object) -> None:
        """Remove the listed sweep ``sweep_id``, its jobs and, as the user chooses, their files.

        The page has confirmed the removal. Its rows go as a row removal goes
        (:meth:`clean_up_removed_rows`): each row whose folder holds files asks what to
        do with them, all before anything changes, and queued or running jobs
        are cancelled once every question is answered. ``Cancel`` at a file
        question keeps the whole sweep as it was. When every row has gone the
        sweep is deleted and the sweep listed before it (else after it) is
        shown; a row whose files could not be updated keeps the sweep, with
        that row. Once the sweep or a row has gone the project is saved
        (:meth:`autosave_after_removal`), and the status says when that save
        failed. The last sweep on the page is never removed.
        """

        document = self._context.document()
        sweeps = self.listed_sweeps()
        definition = next((sweep for sweep in sweeps if sweep.id == sweep_id), None)
        if document is None or definition is None:
            return
        name = sweep_names(document, self.stage).get(definition.id, "")
        if len(sweeps) <= 1:
            self._context.show_warning(
                "Sweep not removed",
                "The last sweep on a page cannot be removed. Remove its rows to empty it.",
            )
            return
        config = self._deps.deserialize_convergence_config(
            definition.parameters.get("configuration", {})
        )
        if config is not None and config.sweep_parameter != self.sweep_parameter:
            config = None
        # A job another listed sweep binds stays with it; only this sweep lets go. A sweep
        # that finds its jobs by name claims none of them.
        others = self.jobs_other_sweeps_show(definition)
        # Every job a sweep found by name stays, the ones another sweep binds included.
        left = self.sweep_jobs(definition) if self.finds_jobs_by_name(definition) else []
        shared = [] if left else [job for job in self.sweep_jobs(definition) if job.id in others]
        keys = [
            key
            for key in self.sweep_keys(definition)
            if (job := self.job_for_sweep_key(definition, key)) is None or job.id not in others
        ]
        shown = self.active_definition() is definition
        plan = [self.removal_cleanup_item(key, (definition, config), others=others) for key in keys]
        # The rows whose job stays with another sweep go too, with the sweep.
        try:
            outcome = self.clean_up_removed_rows(
                plan, rows_alongside=len(self.sweep_keys(definition)) - len(keys)
            )
        except BlockingCallCancelled:
            # The window closed while a cancel reconnected: nothing has changed.
            return
        if outcome.cancelled:
            return
        removed: list[Any] = []
        for item in outcome.cleaned:
            key, _definition = item.key
            self.remove_key_from_definition(definition, key)
            removed.append(key)
        gone = len(removed) == len(plan)
        if gone:
            neighbour = delete_convergence_sweep(document, self.stage, definition.id)
            if shown or document.ui_state.get(self.active_key) == str(definition.id):
                if neighbour is not None:
                    document.ui_state[self.active_key] = str(neighbour)
                else:
                    document.ui_state.pop(self.active_key, None)
            status = f"Removed sweep '{name}'"
        else:
            if (view := self._current_view()) is not None:
                view.remove_keys(removed, sweep_id=definition.id)
            status = f"Removed {plural(len(removed), *self.removed_entry_noun)}"
        self._context.refresh_jobs_table()
        self.refresh_view()
        status = self.with_jobs_left_active(_with_jobs_left(status, left, shared))
        # Saved once the page shows the sweeps that are left; not when every row stayed.
        if gone or removed:
            self.autosave_after_removal()
            status = self.with_removal_save_failure(status)
        self._context.report_cleanup_outcome(status, outcome)

    def form_snapshot(self) -> tuple[str, tuple[Any, ...]]:
        """Return the name of the sweep on show and its keys, as the form holds them.

        The form saves the name as ``name_prefix``. The live widget state is read first and the persisted
        ``ui_state[form_state_key]`` second; the first holding any key wins.
        """

        document = self._context.document()
        if document is None:
            return self.default_name_prefix, ()

        sources: list[dict[str, Any]] = []
        if (view := self._current_view()) is not None:
            widget_state = view.collect_state()
            if isinstance(widget_state, dict):
                sources.append(widget_state)
        persisted = document.ui_state.get(self.form_state_key, {})
        if isinstance(persisted, dict):
            sources.append(persisted)

        for form_state in sources:
            raw_keys = form_state.get(self.keys_state_field, [])
            keys = tuple(
                dict.fromkeys(
                    key
                    for raw in (raw_keys if isinstance(raw_keys, list) else [])
                    if (key := self.key_codec.coerce(raw)) is not None
                )
            )
            if keys:
                name_prefix = (
                    str(form_state.get("name_prefix", self.default_name_prefix)).strip()
                    or self.default_name_prefix
                )
                return name_prefix, keys

        return self.default_name_prefix, ()

    def job_prefix(self, config: ConvergenceConfig) -> str:
        """Return the prefix new jobs of the sweep ``config`` stores are named with.

        The name the form holds for the sweep on show while the form lists
        rows, else the sweep's stored name; the page shows the stored name, so
        the two agree once the page has shown the sweep.
        """

        form_prefix, form_keys = self.form_snapshot()
        return form_prefix if form_keys else config.name_prefix

    # --- examine and adopt ---

    def examiner_input(
        self, states: Mapping[Any, SweepPointRunState], cell: Structure
    ) -> tuple[dict[float, SweepPointRunState], dict[str, object]]:
        """Return the examiner's points by axis value and its options.

        The options are the sweep-specific keyword arguments of the examiner
        dialog; a k-point sweep's ``point_grids`` (the grid of each point) are
        also pinned with an adopted default. ``cell`` is the structure the sweep
        ran on.
        """

        raise NotImplementedError

    def record_adopted_default(
        self,
        document: ProjectDocument,
        key: Any,
        definition: CalculationDefinition | None,
        *,
        method: str,
        energy_threshold: float,
        force_threshold: float,
        stress_threshold: float | None,
        cell_id: str | None,
        definition_cell_id: str | None,
        xc_functional: str | None,
        point_grids: Mapping[float, KPointGrid],
        sweep_name: str | None,
    ) -> str:
        """Set ``key`` as the project default and pin its overview snapshot.

        ``cell_id`` is the cell recorded with the default (the sweep's cell,
        else the active host); ``definition_cell_id`` is the sweep's own cell
        only; ``sweep_name`` names the sweep, for the snapshot. Returns the
        status-bar message.
        """

        raise NotImplementedError

    def sweep_cell(self, definition: CalculationDefinition | None) -> Structure | None:
        """Return the cell a convergence sweep ran on: its definition's input structure.

        That is the unit cell or the saved supercell chosen under ``Simulation
        Cell``. Per-atom energies and k-point spacings must use this cell, not the
        host unit cell, or a supercell sweep is normalized by the wrong atom count
        and its grids are related to the wrong lattice.
        """

        document = self._context.document()
        if document is None or definition is None or not definition.input_structure_ids:
            return None
        return document.structures.get(definition.input_structure_ids[0])

    def examine(self) -> None:
        """Open the examiner on the active sweep and keep its state when it closes.

        The page keeps one examiner state, of the sweep it was made on
        (``sweep_id``); the examiner opens on another sweep without it. The
        examiner lists the parameters its completed rows ran with differently
        (:meth:`differing_parameters`).
        """

        document = self._context.document()
        if document is None:
            self._context.show_info("No project", "Create or open a project first.")
            return

        host_id = document.project.host_structure_id
        host = document.structures.get(host_id) if host_id is not None else None
        if host is None:
            self._context.show_warning(
                "No host structure",
                "Load a host structure before examining convergence.",
            )
            return

        cell = self.sweep_cell(self.active_definition()) or host
        points, options = self.examiner_input(self.build_states(), cell)
        grids = options.get("point_grids", {})

        persisted_state = document.ui_state.get(self.examiner_state_key, {})
        if not isinstance(persisted_state, dict):
            persisted_state = {}
        active = self.active_definition()
        made_on = persisted_state.get(EXAMINER_SWEEP_FIELD)
        if made_on is not None and (active is None or made_on != str(active.id)):
            persisted_state = {}
        persisted_state = {
            name: value for name, value in persisted_state.items() if name != EXAMINER_SWEEP_FIELD
        }

        final_state = self._deps.run_examiner(
            points,
            num_atoms=len(cell.species),
            initial_state=persisted_state,
            on_adopted=lambda key, method, et, ft, st: self.adopt(
                key, method, et, ft, st, point_grids=grids
            ),
            on_state_changed=self.store_examiner_state,
            differing_parameters=self.differing_parameters(points),
            **options,
        )
        self.store_examiner_state(final_state)

    def differing_parameters(self, points: Mapping[Any, SweepPointRunState]) -> tuple[str, ...]:
        """Return the parameters the completed ``points`` ran with differently, by keyword.

        Each completed row's parameters are those its job ran with: the sweep's
        shared parameters with that row's own. The swept parameter is never
        listed.
        """

        return differing_sweep_parameters(
            (
                state.parameters
                for state in points.values()
                if state.status.strip().lower() == "completed" and state.parameters is not None
            ),
            swept=self.sweep_parameter,
        )

    def store_examiner_state(self, state: dict) -> None:
        """Keep the examiner's state in ``ui_state``, with the sweep it was made on.

        The project is not saved.
        """

        document = self._context.document()
        if document is None:
            return

        serialized_state = to_jsonable(state)
        if not isinstance(serialized_state, dict):
            return
        active = self.active_definition()
        if active is not None:
            serialized_state[EXAMINER_SWEEP_FIELD] = str(active.id)

        document.ui_state[self.examiner_state_key] = serialized_state

    def adopt(
        self,
        key: Any,
        method: str,
        energy_threshold: float,
        force_threshold: float,
        stress_threshold: float | None = None,
        *,
        point_grids: Mapping[float, KPointGrid],
    ) -> None:
        """Make the examiner's adopted sweep ``key`` the project default.

        ``key`` is the cutoff in eV or the k-point grid the examiner emitted;
        ``point_grids`` are the grids it was opened with, pinned with a k-point
        default. A result converged with a functional other than the project's
        is confirmed first, since adopting it also changes the project
        functional.
        """

        document = self._context.document()
        if document is None:
            return

        definition, config = self.active_config()
        definition_cell_id = None
        if definition is not None and definition.input_structure_ids:
            definition_cell_id = str(definition.input_structure_ids[0])
        completed = [
            point for point, state in self.build_states().items() if state.status == "completed"
        ]
        # The functional of the rows the examiner showed; every row when none has finished.
        xc_functional = self.definition_xc_functional(definition, keys=completed or None)
        if not self.confirm_adopted_xc_functional(xc_functional):
            return
        host_id = document.project.host_structure_id
        status = self.record_adopted_default(
            document,
            key,
            definition,
            method=method,
            energy_threshold=energy_threshold,
            force_threshold=force_threshold,
            stress_threshold=stress_threshold,
            cell_id=(
                definition_cell_id
                if definition_cell_id is not None
                else (str(host_id) if host_id else None)
            ),
            definition_cell_id=definition_cell_id,
            xc_functional=xc_functional,
            point_grids=point_grids,
            sweep_name=config.name_prefix if config is not None else None,
        )
        self._deps.refresh_after_default_adopted()
        self._context.persist_ui_state(failure_message=self.snapshot_persist_failure_message)
        self._context.status_message(status)

    def definition_xc_functional(
        self, definition: CalculationDefinition | None, *, keys: Sequence[Any] | None = None
    ) -> str | None:
        """Return the one functional a convergence definition's sweep ran with.

        Over the points ``keys`` names (the completed rows the examiner showed),
        or every point when ``keys`` is ``None``: rows run before a change of
        project functional keep the one they ran with, so a sweep may hold two.
        """

        if definition is None:
            return None
        config = self._deps.deserialize_convergence_config(
            definition.parameters.get("configuration", {})
        )
        if config is None:
            return None
        if keys is not None:
            wanted = {self.normalize(key) for key in keys}
            config = replace(
                config,
                sweep_values=tuple(key for key in self.config_keys(config) if key in wanted),
            )
        return convergence_config_xc_functional(config)

    def confirm_adopted_xc_functional(self, xc_functional: str | None) -> bool:
        """Confirm adopting a result converged with a non-default functional.

        Adopting a convergence result also makes the functional it was
        converged with the project default, so switching functional is
        confirmed rather than done silently.
        """

        document = self._context.document()
        if document is None or xc_functional is None:
            return True
        current = document.project.recommended_xc_functional
        if current is None or current == xc_functional:
            return True
        answer = self._deps.confirm_choice(
            "Change project functional?",
            f"These convergence calculations used the {xc_functional} functional, "
            f"but the project default functional is {current}.\n\n"
            f"Adopting this result will also change the project default "
            f"functional to {xc_functional}. Continue?",
            [("change", "Change functional"), ("cancel", "Cancel")],
            default="cancel",
            escape="cancel",
        )
        return answer == "change"

    # --- configure ---

    def register_configured_definition(
        self,
        document: ProjectDocument,
        *,
        input_structure_id: UUID,
        parameters: dict[str, object],
        output_directory: Path,
        simulation_cell_mode: str,
        supercell_source_workflow: str | None,
    ) -> CalculationDefinition:
        """Register a new sweep definition for a configuration :meth:`configure` stores.

        Returns the new definition, which :meth:`configure` makes active.
        """

        raise NotImplementedError

    def store_shown_configuration(self, keys: Sequence[object]) -> bool:
        """Store the sweep on show as the page's ``Run`` does (:meth:`configure`).

        ``False`` when the page's checks failed (each warns). ``keys`` are rows
        of the sweep on show, the only sweep whose jobs the Job Dashboard runs.
        """

        del keys
        config = self._view.build_config()
        if config is None:
            return False
        self.configure(config)
        return True

    def configure(self, config: ConvergenceConfig) -> None:
        """Store ``config``, sent by the page's Run, in the sweep on show.

        It is checked by expanding it on the sweep's resolved cell; no job is
        created and no input is written until the sweep is submitted. The sweep
        on show is updated in place and keeps its job bindings
        (:meth:`updated_config`). A new sweep is registered, named after the
        sweep on show made unique on the page, and shown in a tab of its own
        with the rows the Run sent, when the stage has none or when the one on
        show was written before job mappings; the earlier one stays listed.
        Nothing is stored for a sweep that holds a job on a cell that is no
        longer available (:meth:`cell_unavailable`): the Run's submission
        refuses it and says why (:meth:`pre_submit_check`). A jobless sweep
        whose cell resolves elsewhere moves to the cell it resolves to; one
        that holds a job keeps its cell and output folder. Any other refusal
        warns, and the Run that sent ``config`` submits nothing.
        """

        document = self._context.document()
        self._configure_refused = True
        if document is None:
            self._context.show_info("No project", "Create or open a project first.")
            return

        resolution = self._resolve_simulation_cell(document)
        structure = resolution.structure
        if structure is None:
            self._context.show_warning(
                "No host structure",
                f"Load a host structure before generating {self.generated_jobs_name} jobs.",
            )
            return
        if self._cell_gone(document, resolution):
            self._configure_refused = False  # The Run's submission refuses it and says why.
            return

        try:
            structure_spec = structure_to_spec(structure)
            expand_convergence_jobs(structure=structure_spec, config=config)
        except (ValueError, StructureBridgeError) as exc:
            self._context.show_warning("Convergence setup invalid", str(exc))
            return
        self._configure_refused = False

        (
            input_structure_id,
            output_directory,
            simulation_cell_mode,
            supercell_source_workflow,
        ) = self._cell_context(document, resolution)

        shown, stored = self.active_config()
        same_cell = shown is not None and sweep_definition_has_context(
            document,
            shown,
            input_structure_id=input_structure_id,
            output_directory=output_directory,
            simulation_cell_mode=simulation_cell_mode,
            supercell_source_workflow=supercell_source_workflow,
        )
        mapped = shown is not None and isinstance(shown.parameters.get(self.mapping_name), dict)
        # The test the selector locks on: any job of the sweep, whatever its value.
        held = shown is not None and bool(self.sweep_jobs(shown))
        new_tab_rows: dict[str, Any] | None = None
        if shown is None or stored is None or not mapped:
            if held and not same_cell:
                # A new sweep on another cell starts from the page's defaults and the
                # rows' own values, not from what the old sweep's rows ran with.
                config = self._view.build_config(ran_with=False) or config
            if shown is not None:
                # The new sweep gets a tab of its own, with the rows the Run sent;
                # the earlier sweep's tab keeps its rows.
                new_tab_rows = self._view.shown_rows_state()
            definition = self.register_sweep(
                document,
                config,
                input_structure_id=input_structure_id,
                output_directory=output_directory,
                simulation_cell_mode=simulation_cell_mode,
                supercell_source_workflow=supercell_source_workflow,
            )
            status = None
        else:
            definition = shown
            parameters = serialize_convergence_config(self.updated_config(shown, stored, config))
            if same_cell and to_jsonable(parameters) == to_jsonable(
                shown.parameters.get("configuration")
            ):
                count = len(parameters.get("sweep_values", []))
                status = (
                    f"Using existing {self.job_noun} setup with "
                    f"{plural(count, f'{self.job_noun} job')}"
                )
            else:
                # A jobless sweep whose cell resolves elsewhere (the host changed,
                # or a supercell fell back) moves; one that holds a job is on its
                # own cell here (``_cell_gone``), and keeps its output folder.
                update_convergence_sweep(
                    document,
                    shown,
                    configuration=parameters,
                    cell=None if same_cell or held else self._cell_context(document, resolution),
                )
                status = None
            add_convergence_sweep(document, self.stage, shown.id)
        document.ui_state[self.active_key] = str(definition.id)
        stored = self._deps.deserialize_convergence_config(
            definition.parameters.get("configuration", {})
        )
        count = len(stored.sweep_values) if stored is not None else len(config.sweep_values)
        if status is None:
            status = (
                f"Configured {count} {self.job_noun} jobs; "
                "input files will be generated on submission"
            )

        if new_tab_rows is not None:
            self.refresh_sweeps(states={definition.id: new_tab_rows})
        self._context.refresh_jobs_table()
        self.refresh_view()
        self._deps.refresh_journal_view()
        self._context.status_message(status)

    def row_definitions(self) -> list[CalculationDefinition]:
        """Return the definitions whose jobs for a row are that row's own.

        Every definition of the stage but the other sweeps the stage lists: their
        jobs are another sweep's, so a new job never takes their folder.
        """

        document = self._context.document()
        active = self.active_definition()
        if document is None:
            return []
        others = set(convergence_sweep_ids(document, self.stage)) - (
            {active.id} if active is not None else set()
        )
        return [definition for definition in self.definitions() if definition.id not in others]

    def holds_job(self, definition: CalculationDefinition, config: ConvergenceConfig) -> bool:
        """Return whether any of ``definition``'s rows has a job, whatever its state."""

        return any(
            self.job_for_sweep_key(definition, key) is not None for key in self.config_keys(config)
        )

    def other_sweep_names(self, definition_id: UUID | None) -> list[str]:
        """Return the names of the stage's listed sweeps other than ``definition_id``."""

        document = self._context.document()
        if document is None:
            return []
        return [
            name
            for other, name in sweep_names(document, self.stage).items()
            if other != definition_id
        ]

    def register_sweep(
        self,
        document: ProjectDocument,
        config: ConvergenceConfig,
        *,
        input_structure_id: UUID,
        output_directory: Path,
        simulation_cell_mode: str,
        supercell_source_workflow: str | None,
    ) -> CalculationDefinition:
        """Register ``config`` as a new sweep of the stage and list it.

        Its name is the name of the sweep on show made unique on the page
        (:func:`~mufinder.services.convergence_sweeps.unique_sweep_name`); its
        tab shows the name once the page is refreshed.
        """

        name = unique_sweep_name(config.name_prefix, self.other_sweep_names(None))
        definition = self.register_configured_definition(
            document,
            input_structure_id=input_structure_id,
            parameters=serialize_convergence_config(replace(config, name_prefix=name)),
            output_directory=output_directory,
            simulation_cell_mode=simulation_cell_mode,
            supercell_source_workflow=supercell_source_workflow,
        )
        add_convergence_sweep(document, self.stage, definition.id)
        return definition

    def updated_config(
        self,
        definition: CalculationDefinition,
        stored: ConvergenceConfig,
        config: ConvergenceConfig,
    ) -> ConvergenceConfig:
        """Return the configuration ``definition`` stores after a Run sent ``config``.

        Its rows are the page's, with each running or completed row's own values
        kept as its job ran with them, whatever the page's defaults or shared
        parameters say now; the other rows take the page's. Every value is
        written as the shared parameters and override groups say. A running or
        completed row the page no longer lists is kept. While no row has a job
        the sweep takes the name the page shows for it, made unique on the page;
        after that the sweep keeps its name.
        """

        ran_with = {
            key: sweep_point_params(stored, key)
            for key in self.config_keys(stored)
            if (job := self.job_for_sweep_key(definition, key)) is not None
            and job.status in _RAN_STATES
        }
        keys = list(self.config_keys(config))
        keys += [key for key in ran_with if key not in keys]
        effective = {key: ran_with.get(key) or sweep_point_params(config, key) for key in keys}
        shared = shared_sweep_params(
            list(effective.values()), defaults=config.shared_params, workflow_stage=self.stage
        )
        if self.holds_job(definition, stored):
            name = stored.name_prefix
        else:
            name = unique_sweep_name(config.name_prefix, self.other_sweep_names(definition.id))
        return replace(
            config,
            sweep_values=tuple(keys),
            shared_params=shared,
            overrides=group_sweep_overrides(keys, effective, shared),
            name_prefix=name,
        )

    def write_held_records(self) -> None:
        """Record the sweep on show as configured when it is not recorded as it is.

        Called once a submission is accepted. A "Configured …" record, rebuilt
        from the definition as it is now, is written when this definition's last
        ``configure_*`` record holds another configuration or another cell: a Run
        that changed the sweep reads as configured, one that changed nothing adds
        no record.
        """

        self._held_records = []
        document = self._context.document()
        definition = self.active_definition()
        if document is None or definition is None:
            return
        last = next(
            (
                record
                for record in reversed(document.provenance)
                if record.action.startswith("configure")
                and definition.id in record.output_entity_ids
            ),
            None,
        )
        if last is not None and _records_sweep(last, definition):
            return
        record = self.configuration_record(definition)
        if record is not None:
            self._context.project_service.append_provenance(
                document, replace(record, timestamp=datetime.now(UTC))
            )

    # --- simulation cell ---

    def show_simulation_cell_structure(self, structure: Structure | None) -> None:
        """Pass the sweep's resolved cell to the widget; ``None`` when there is none.

        The selector itself needs only the options
        :meth:`refresh_simulation_cell` sets, so this does nothing unless a
        sweep's widget needs the cell too.
        """

    def _resolve_simulation_cell(
        self, document: ProjectDocument, *, follow_sweep: bool = True
    ) -> WorkflowStructureResolution:
        """Resolve the sweep's cell, remembering a saved cell that fell back.

        With ``follow_sweep`` the stage's selection is first set to the cell of
        the sweep on show, when the project stores one; without it the
        selection is resolved as it stands, as just chosen.
        """

        shown = self.shown_sweep() if follow_sweep else None
        if shown is not None:
            self._context.project_service.set_workflow_supercell_selection(
                document, self.stage, convergence_sweep_cell(shown)
            )
        resolution = self._context.project_service.resolve_workflow_structure(
            document,
            self.stage,
            normalize_state=True,
        )
        if resolution.fell_back_to_unit_cell:
            self._simulation_cell_fallback = (document, resolution.status_message)
        elif shown is not None:
            # The selection was just written from the sweep on show, so this
            # resolution sees its fallback, if any: another sweep's is not kept.
            self._simulation_cell_fallback = None
        return resolution

    def _simulation_cell_fallback_warning(
        self, document: ProjectDocument, resolution: WorkflowStructureResolution
    ) -> str:
        """Return the fallback message while the sweep still runs on the unit cell."""

        if resolution.selected_asset is not None:
            self._simulation_cell_fallback = None
        fallback = self._simulation_cell_fallback
        if fallback is None or fallback[0] is not document or resolution.structure is None:
            return ""
        return fallback[1]

    def refresh_simulation_cell(self) -> None:
        """Show the sweep's simulation-cell choices and the species its cell holds.

        For a sweep that holds a job on a cell no longer available
        (:meth:`cell_unavailable`) the warning line under the selector, and its
        tooltip, say so in place of the cell it resolves to.
        """

        document = self._context.document()
        view = self._current_view()
        if document is None:
            self._simulation_cell_fallback = None
            if view is not None:
                view.set_simulation_cell_options(
                    summary="Load a host structure to choose a simulation cell.",
                    assets=[],
                    selected_structure_id=None,
                    enabled=False,
                    fallback_warning="",
                )
                view.set_parameter_species_options(())
                self.show_simulation_cell_structure(None)
            return

        resolution = self._resolve_simulation_cell(document)
        warning = self._simulation_cell_fallback_warning(document, resolution)
        if view is None:
            return
        assets = [
            {
                "structure_id": str(asset.structure_id),
                "label": asset.label,
            }
            for asset in resolution.available_assets
        ]
        selected_structure_id = (
            str(resolution.normalized_selection.structure_id)
            if resolution.normalized_selection.structure_id is not None
            else None
        )
        summary = resolution.status_message
        if self._cell_gone(document, resolution):
            # The tooltip adds the lock's own lines, which name 'New Sweep…'.
            summary = f"This sweep's {CELL_UNAVAILABLE_REASON}"
            warning = f"This sweep's {CELL_UNAVAILABLE_TEXT}"
        view.set_simulation_cell_options(
            summary=summary,
            assets=assets,
            selected_structure_id=selected_structure_id,
            enabled=resolution.structure is not None,
            fallback_warning=warning,
            locked=self.cell_locked(),
        )
        view.set_parameter_species_options(structure_species_options(resolution.structure))
        self.show_simulation_cell_structure(resolution.structure)

    def supercell_initial_matrix(self) -> list[list[int]]:
        """Return the matrix the Supercell Editor opens on for this sweep.

        That is the selected saved supercell's matrix, else the identity: a sweep
        on the unit cell, or no open project.
        """

        document = self._context.document()
        if document is None:
            return [list(row) for row in IDENTITY_SUPERCELL]

        resolution = self._resolve_simulation_cell(document)
        if resolution.selected_asset is not None:
            return [list(row) for row in resolution.selected_asset.matrix]
        return [list(row) for row in IDENTITY_SUPERCELL]

    def create_simulation_cell(self) -> None:
        """Pick or create the sweep's simulation cell in the Supercell Editor.

        While the sweep on show keeps its cell (:meth:`cell_locked`) the editor
        opens to manage saved supercells only: ``on_selected`` is ``None``.
        """

        self._deps.select_simulation_cell_in_editor(
            self.stage,
            initial_matrix=self.supercell_initial_matrix,
            on_selected=None if self.cell_locked() else self._use_simulation_cell_from_editor,
        )

    def _use_simulation_cell_from_editor(self, structure_id: UUID) -> None:
        document = self._context.document()
        if document is None or self.cell_locked():
            return
        selected = self._context.project_service.use_workflow_supercell_asset(
            document,
            workflow_stage=self.stage,
            asset_structure_id=structure_id,
        )
        self._show_selected_simulation_cell(selected)

    def _cell_context(
        self, document: ProjectDocument, resolution: WorkflowStructureResolution
    ) -> tuple[UUID, Path, str, str | None]:
        """Return a resolved cell as a sweep stores it.

        Its input structure, output directory, simulation-cell mode and
        supercell source workflow. The resolution must have a structure.
        """

        structure = resolution.structure
        assert structure is not None
        return (
            structure.id,
            document.project_root / "files" / self.output_folder,
            resolution.normalized_selection.mode,
            resolution.source_workflow_stage.value
            if resolution.source_workflow_stage is not None
            else None,
        )

    def _move_shown_sweep_to_selection(self, document: ProjectDocument) -> bool:
        """Move the sweep on show, which has no job, to the cell just selected.

        Returns whether a stored sweep was moved.
        """

        shown = self.shown_sweep()
        if shown is None:
            return False
        resolution = self._resolve_simulation_cell(document, follow_sweep=False)
        if resolution.structure is None:
            return False
        update_convergence_sweep(
            document,
            shown,
            configuration=None,
            cell=self._cell_context(document, resolution),
        )
        return True

    def _move_shown_sweep_and_save(self, document: ProjectDocument) -> None:
        """Move the sweep on show to the cell just selected, and save the project."""

        if self._move_shown_sweep_to_selection(document):
            self._context.persist_ui_state(
                failure_message="The sweep's simulation cell was changed, but autosave failed."
            )

    def _show_selected_simulation_cell(self, selected: Structure) -> None:
        # Said first, so a failed save's message replaces it.
        self._context.status_message(
            f"Selected {self.simulation_cell_name} simulation cell '{selected.label}'"
        )
        document = self._context.document()
        if document is not None:
            self._move_shown_sweep_and_save(document)
        self.refresh_simulation_cell()

    def select_simulation_cell(self, payload: object) -> None:
        """Use the saved supercell ``payload`` names, or the unit cell when it names none.

        The sweep on show moves to that cell. A sweep that keeps its cell
        (:meth:`cell_locked`) stays where it is; the selector is disabled for it.
        """

        document = self._context.document()
        if document is None:
            return
        if self.cell_locked():
            self.refresh_simulation_cell()
            return

        structure_id = _structure_id(payload)
        if structure_id is None:
            self._context.project_service.clear_workflow_supercell_selection(document, self.stage)
            self._simulation_cell_fallback = None
            self._context.status_message(
                f"Selected {self.simulation_cell_name} simulation cell 'Single unit cell'"
            )
            self._move_shown_sweep_and_save(document)
            self.refresh_simulation_cell()
            return

        try:
            selected = self._context.project_service.use_workflow_supercell_asset(
                document,
                workflow_stage=self.stage,
                asset_structure_id=structure_id,
            )
        except ValueError as exc:
            self._context.show_warning("Simulation cell unavailable", str(exc))
            self.refresh_simulation_cell()
            return

        self._show_selected_simulation_cell(selected)

    def use_unit_cell(self) -> None:
        """Run the sweep on the unit cell again."""

        self.select_simulation_cell(None)


__all__ = ["SweepConvergenceController"]
