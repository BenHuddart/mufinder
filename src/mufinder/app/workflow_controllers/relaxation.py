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

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
import logging
import os
from pathlib import Path
import stat
from typing import Any, Protocol
from uuid import UUID

from mufinder.castep_io.cell_parser import CellParseError, parse_cell_file
from mufinder.castep_io.input_diff import JobInputTexts
from mufinder.castep_io.output_parser import CastepResult
from mufinder.castep_io.param_parser import ParamParseError, parse_param_file
from mufinder.castep_io.schema import (
    FileKind,
    canonical_keyword_name,
    get_keyword_spec,
    keyword_catalog_revision,
    keyword_specs,
)
from mufinder.castep_io.types import BlockSection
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
from mufinder.services.analysis_workspaces import release_and_reconcile_relaxations
from mufinder.services.job_artifacts import ParsedJobArtifacts
from mufinder.services.job_paths import folder_seed_owners, normalized_dir_key
from mufinder.services.project_document import ProjectDocument
from mufinder.services.project_service import CONTINUABLE_JOB_STATUSES
from mufinder.workflow import StructureBridgeError, render_job
from mufinder.workflow.types import JobSpec

from mufinder.app.adapter_common import AdapterExpansion
from mufinder.app.relaxation_types import RelaxationRunState
from mufinder.app.workflow_controllers.base import (
    LazyView,
    WorkflowControllerContext,
    apply_row_parameters_to_form_state,
    relaxation_artifact_failure,
)
from mufinder.app.workflow_controllers.labelled_rows import (
    LabelledRowController,
    LabelledRowView,
)
from mufinder.app.workflow_submission import effective_row_status
from mufinder.app.workflow_table_utils import workflow_row_is_locked

LOGGER = logging.getLogger(__name__)


class ContinuationInputWriteError(OSError):
    """Raised when writing overlaid continuation input files fails with an ``OSError``."""


def _stat_regular_file(path: Path) -> os.stat_result | None:
    """Return ``stat`` metadata for ``path`` when it is a readable regular file, else ``None``."""

    try:
        st = path.stat()
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return st


def _catalog_fingerprint(file: FileKind) -> tuple[int, int]:
    """Return a lightweight identity for the active CASTEP keyword catalog."""

    return keyword_catalog_revision(), id(keyword_specs(file))


def _parse_param_input_file(param_path: Path) -> tuple[dict[str, object], frozenset[str]] | None:
    """Parse ``param_path`` into ``(values, errored_names)``, or ``None`` on file error."""

    try:
        parsed_param = parse_param_file(param_path, strict=False)
    except (ParamParseError, OSError, ValueError):
        return None
    values: dict[str, object] = {}
    errored: set[str] = set()
    for item in parsed_param.observations:
        if not item.canonical_name:
            continue
        if item.error is not None:
            values.pop(item.canonical_name, None)
            errored.add(item.canonical_name)
        else:
            errored.discard(item.canonical_name)
            values[item.canonical_name] = item.value
    for block in parsed_param.param_file.blocks:
        canonical = canonical_keyword_name("param", block.name)
        errored.discard(canonical)
        values[canonical] = block
    return values, frozenset(errored)


def _parse_cell_input_file(
    cell_path: Path,
    *,
    drop_cell_blocks: Collection[str] = (),
    drop_cell_scalars: Collection[str] = (),
) -> dict[str, object] | None:
    """Parse ``cell_path`` into canonical cell parameter values, or ``None`` on error."""

    try:
        parsed_cell = parse_cell_file(cell_path)
    except (CellParseError, OSError, ValueError):
        return None
    values: dict[str, object] = {}
    cell = parsed_cell.cell_file
    if cell.kpoint_mp_grid is not None:
        values["kpoint_mp_grid"] = tuple(int(c) for c in cell.kpoint_mp_grid)
    if cell.kpoint_mp_spacing is not None:
        values["kpoint_mp_spacing"] = cell.kpoint_mp_spacing
    if cell.kpoints_list:
        values["kpoints_list"] = BlockSection(
            "kpoints_list",
            tuple((*kp.coordinates, kp.weight) for kp in cell.kpoints_list),
        )
    values["symmetry_generate"] = bool(cell.symmetry_generate)
    for scalar in cell.scalars:
        canonical = canonical_keyword_name("cell", scalar.name)
        if canonical not in drop_cell_scalars:
            values[canonical] = scalar.value
    for block in cell.blocks:
        canonical = canonical_keyword_name("cell", block.name)
        if canonical not in drop_cell_blocks:
            values[canonical] = block
    if cell.species_pot:
        values["species_pot"] = BlockSection(
            "species_pot",
            tuple((item.species, item.potential) for item in cell.species_pot),
        )
    return values


def _is_cell_keyword(name: str) -> bool:
    """Return whether ``name`` belongs to CASTEP ``.cell`` rather than ``.param``."""

    return get_keyword_spec("cell", name) is not None and get_keyword_spec("param", name) is None


def _noop() -> None:
    return None


@dataclass(frozen=True)
class RelaxationDeps:
    """Window callbacks shared by pristine and muon relaxation controllers.

    ``note_kpoint_adjustments`` records rows whose project k-point grid was
    rescaled so the next submission's status note can report them.
    ``refresh_journal_view`` rebuilds the Journal after a configuration is
    stored. ``shutting_down`` reports whether the window is closing, when
    form-state changes are ignored. ``refresh_after_removal`` notifies
    downstream pages (such as Host Structure and UEP) after a row removal drops
    jobs and their derived results, before the removal autosaves.
    """

    note_kpoint_adjustments: Callable[[AdapterExpansion], None]
    refresh_journal_view: Callable[[], None]
    shutting_down: Callable[[], bool]
    refresh_after_removal: Callable[[], None] = field(default=_noop, kw_only=True)


class RelaxationView(LabelledRowView, Protocol):
    """Widget contract :class:`RelaxationController` expects from a relaxation page."""

    def collect_state(self) -> dict[str, Any]: ...

    def set_form_state(self, state: dict[str, Any]) -> None: ...

    def row_values_to_store(
        self, key: object, values: Mapping[str, object]
    ) -> dict[str, object] | None: ...

    def continue_relaxation_dialog_seed(self, key: object) -> dict[str, object] | None: ...

    def shown_config_row(self, key: object) -> object | None: ...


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
    #: Status message shown when autosave fails after :meth:`continue_job` completes.
    continuation_autosave_failure: str = ""
    #: Key holding row CASTEP parameter dicts inside the widget's form state.
    form_parameter_key: str = "params"
    #: Whether :meth:`row_is_continuable` refuses jobs tagged with :data:`IMPORTED_JOB_TAG`.
    refuse_imported_continuation: bool = False
    scope_folder_sharing_to_input_structures: bool = True

    _deps: RelaxationDeps

    def __init__(
        self,
        context: WorkflowControllerContext,
        deps: RelaxationDeps,
        view: RelaxationView | LazyView[Any],
    ) -> None:
        super().__init__(context)
        self._deps = deps
        self._view_handle = view
        self._handling_form_state = False
        self._last_configure_ok = True
        # Stat- and catalog-keyed caches for rendered .param/.cell inputs so
        # repeated build_states() calls during dashboard syncs avoid re-parsing
        # disk files while invalidating immediately on rewrite or catalog reload.
        self._param_input_cache: dict[
            tuple[Path, int, int, int, int, tuple[int, int]],
            tuple[dict[str, object], frozenset[str]] | None,
        ] = {}
        self._cell_input_cache: dict[
            tuple[Path, int, int, int, int, tuple[str, ...], tuple[str, ...], tuple[int, int]],
            dict[str, object] | None,
        ] = {}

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

    def source_structure(self) -> Structure | None:
        """Return the host structure this relaxation workflow runs against."""

        document = self._context.document()
        if document is None:
            return None
        return self._context.project_service.active_host_structure(document)

    def _drop_recorded_cell_blocks(self, row: Any) -> tuple[str, ...]:
        """Return workflow-injected ``.cell`` blocks to omit from recorded parameters."""

        del row
        return ()

    def _drop_recorded_cell_scalars(self, row: Any) -> tuple[str, ...]:
        """Return workflow-injected ``.cell`` scalars to omit from recorded parameters."""

        del row
        return ()

    def _finalize_configured_config(
        self,
        document: ProjectDocument,
        host: Structure,
        config: Any,
        expansion: AdapterExpansion,
    ) -> Any:
        """Hook allowing subclasses to attach resolved expansion metadata onto ``config``."""

        del document, host, expansion
        return config

    def _fallback_recorded_row_parameters(self, row: Any) -> dict[str, object]:
        """Return only the parameters explicitly stored on ``row`` when disk inputs are absent.

        Never merges current project defaults, so later-adopted defaults cannot
        be fabricated onto an older run whose rendered files are missing,
        unreadable, or overwritten by a newer job.
        """

        return {name: value for name, value in row.parameter_values.items() if value is not None}

    def _build_folder_seed_owners(
        self, document: ProjectDocument
    ) -> dict[tuple[str, str], UUID | None]:
        """Map ``(normalized_dir, seed)`` to its uniquely newest job id, or ``None`` on a tie."""

        return folder_seed_owners(
            document.jobs.values(),
            self._context.job_output_directory,
            self._context.job_seed_name,
        )

    def _disk_inputs_belong_to_job(
        self,
        document: ProjectDocument,
        job: Job,
        output_dir: Path,
        seed: str,
        *,
        folder_seed_owners: Mapping[tuple[str, str], UUID | None] | None = None,
    ) -> bool:
        """Return whether ``output_dir``'s ``seed`` inputs were not overwritten by a newer job."""

        owners = (
            folder_seed_owners
            if folder_seed_owners is not None
            else self._build_folder_seed_owners(document)
        )
        return owners.get((normalized_dir_key(output_dir), seed)) == job.id

    def _read_cached_param_inputs(
        self, param_path: Path
    ) -> tuple[dict[str, object], frozenset[str]] | None:
        st = _stat_regular_file(param_path)
        if st is None:
            return None
        cache_key = (
            param_path,
            st.st_mtime_ns,
            st.st_ctime_ns,
            st.st_size,
            st.st_ino,
            _catalog_fingerprint("param"),
        )
        if cache_key not in self._param_input_cache:
            self._param_input_cache[cache_key] = _parse_param_input_file(param_path)
        cached = self._param_input_cache[cache_key]
        if cached is None:
            return None
        values, errored = cached
        return dict(values), errored

    def _read_cached_cell_inputs(
        self,
        cell_path: Path,
        *,
        drop_cell_blocks: tuple[str, ...] = (),
        drop_cell_scalars: tuple[str, ...] = (),
    ) -> dict[str, object] | None:
        st = _stat_regular_file(cell_path)
        if st is None:
            return None
        cache_key = (
            cell_path,
            st.st_mtime_ns,
            st.st_ctime_ns,
            st.st_size,
            st.st_ino,
            drop_cell_blocks,
            drop_cell_scalars,
            _catalog_fingerprint("cell"),
        )
        if cache_key not in self._cell_input_cache:
            self._cell_input_cache[cache_key] = _parse_cell_input_file(
                cell_path,
                drop_cell_blocks=drop_cell_blocks,
                drop_cell_scalars=drop_cell_scalars,
            )
        cached = self._cell_input_cache[cache_key]
        return dict(cached) if cached is not None else None

    def _recorded_row_parameters(
        self,
        document: ProjectDocument,
        row: Any,
        job: Job,
        *,
        folder_seed_owners: Mapping[tuple[str, str], UUID | None] | None = None,
    ) -> dict[str, object]:
        """Return the recorded parameters a locked relaxation row actually ran with.

        Reads ``.param`` and ``.cell`` independently from disk (when no newer
        job shares that folder and seed), falling back per side (and per
        malformed ``.param`` observation) to the definition row's explicitly
        stored parameters while preserving genuine omissions on whichever side
        parsed cleanly from disk.
        """

        if getattr(row, "imported", False):
            return dict(row.parameter_values)

        param_values: dict[str, object] | None = None
        param_errors: frozenset[str] = frozenset()
        cell_values: dict[str, object] | None = None
        output_dir = self._context.job_output_directory(job)
        if output_dir is not None:
            seed = self._context.job_seed_name(job)
            if self._disk_inputs_belong_to_job(
                document, job, output_dir, seed, folder_seed_owners=folder_seed_owners
            ):
                parsed_param = self._read_cached_param_inputs(output_dir / f"{seed}.param")
                if parsed_param is not None:
                    param_values, param_errors = parsed_param
                cell_values = self._read_cached_cell_inputs(
                    output_dir / f"{seed}.cell",
                    drop_cell_blocks=self._drop_recorded_cell_blocks(row),
                    drop_cell_scalars=self._drop_recorded_cell_scalars(row),
                )

        if param_values is not None and cell_values is not None and not param_errors:
            return {**param_values, **cell_values}

        fallback = self._fallback_recorded_row_parameters(row)
        if param_values is not None and param_errors:
            for name in param_errors:
                if name in fallback:
                    param_values[name] = fallback[name]
        if param_values is not None and cell_values is not None:
            return {**param_values, **cell_values}
        if param_values is not None:
            cell_fallback = {k: v for k, v in fallback.items() if _is_cell_keyword(k)}
            return {**param_values, **cell_fallback}
        if cell_values is not None:
            param_fallback = {k: v for k, v in fallback.items() if not _is_cell_keyword(k)}
            return {**param_fallback, **cell_values}
        return fallback

    def _preserve_active_rows_for_configure(self, host: Structure, config: Any) -> Any:
        """Keep the stored definition row for any row with an ``ACTIVE`` job on ``host``.

        Rebuilding a definition to submit a sibling row must not overwrite an
        in-flight row's stored configuration with a diverged draft from the
        form, or ``sync_equivalent_mappings`` would see a signature mismatch
        and drop the active job binding.
        """

        previous = self.active_definition()
        if previous is None or previous.input_structure_ids != [host.id]:
            return config
        self._sync_definition_for_read(previous)
        previous_config = self.deserialize_config(previous.parameters.get("configuration", {}))
        if previous_config is None:
            return config
        active_rows_by_key = {
            self.config_row_key(row): row
            for row in previous_config.rows
            if (job := self._job_for_row(previous, row)) is not None
            and job.status == JobStatus.ACTIVE
        }
        if not active_rows_by_key:
            return config
        preserved_rows = tuple(
            active_rows_by_key.get(self.config_row_key(row), row) for row in config.rows
        )
        if preserved_rows == config.rows:
            return config
        return replace(config, rows=preserved_rows)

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

    def _mark_configure_failed(self) -> bool:
        self._last_configure_ok = False
        if (view := self._current_view()) is not None:
            note_failed = getattr(view, "note_configure_failed", None)
            if callable(note_failed):
                note_failed()
        return False

    def pre_submit_check(self, keys: list[object]) -> bool:
        """Refuse submission immediately after a failed :meth:`configure` call."""

        del keys
        if not self._last_configure_ok:
            self._last_configure_ok = True
            return False
        return True

    def configure(self, config: Any) -> bool:
        """Validate ``config`` against the workflow's source structure and store it as active.

        A ``config`` the active definition already stores for the same host
        registers nothing (:meth:`store_configuration`). Any row whose stored
        job on ``host`` is ``ACTIVE`` keeps its stored definition row so
        diverged draft edits never drop its binding across a rebuild. Returns
        ``True`` when configuration succeeded and ``False`` if validation or
        prerequisites failed.
        """

        self._last_configure_ok = False
        document = self._context.document()
        if document is None:
            self._context.show_info("No project", "Create or open a project first.")
            return self._mark_configure_failed()
        host = self.source_structure()
        if host is None:
            self._context.show_warning("No host structure", self.no_host_message)
            return self._mark_configure_failed()
        config = self._preserve_active_rows_for_configure(host, config)
        try:
            expansion = self._expand_for_host(document, host, config)
        except (ValueError, StructureBridgeError) as exc:
            self._context.show_warning(self.setup_invalid_title, str(exc))
            return self._mark_configure_failed()
        config = self._finalize_configured_config(document, host, config, expansion)
        self._deps.note_kpoint_adjustments(expansion)

        output_root = document.project_root / "files" / self.output_folder
        self.store_configuration(
            self.serialize_config(config),
            input_structure_id=host.id,
            output_directory=output_root,
            register=self._register_definition_callable(),
        )
        self._last_configure_ok = True
        self.refresh_view()
        self._after_rows_changed()
        self._deps.refresh_journal_view()
        self._context.status_message(
            f"Configured {plural(len(config.rows), self.configured_job_noun)}; "
            "input files will be generated on submission"
        )
        return True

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
        sources: list[object] = [document.ui_state.get(self.form_state_key, {})]
        if (view := self._current_view()) is not None:
            sources.insert(0, view.collect_state())
        for form_state in sources:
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

        folder_seed_owners: dict[tuple[str, str], UUID | None] | None = None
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

            locked = workflow_row_is_locked(status_value)
            ran_parameters: dict[str, object] | None = None
            if locked:
                if not getattr(row, "imported", False) and folder_seed_owners is None:
                    folder_seed_owners = self._build_folder_seed_owners(document)
                ran_parameters = self._recorded_row_parameters(
                    document,
                    row,
                    job,
                    folder_seed_owners=folder_seed_owners,
                )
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
                ran_supercell_matrix=row.supercell_matrix if locked else None,
                ran_parameters=ran_parameters,
                ran_added_advanced=tuple(row.added_advanced) if locked else (),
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
        *,
        as_shown: bool = False,
    ) -> bool:
        """Rewrite one row's CASTEP parameters inside the ACTIVE definition.

        Returns ``False`` when there is no active definition or it holds no row
        matching ``key``. With ``as_shown``, the row's other fields are stored
        as the page shows them (:meth:`shown_row`), an edit not run since
        included.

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
        shown = self.shown_row(row_key) if as_shown else None
        mirrored = self._mirror_row_parameters_into_form(row_key, values, advanced)
        if mirrored is not None:
            values, advanced = mirrored

        rows = tuple(
            replace(
                row if shown is None else shown,
                parameter_values=dict(values),
                added_advanced=(advanced if advanced is not None else row.added_advanced),
            )
            if self.config_row_key(row) == row_key
            else row
            for row in config.rows
        )
        updated = replace(config, rows=rows)
        if shown is not None:
            # The page's row, resolved as Run's configure resolves it (a muon
            # constraint's anchor fingerprint, which the page does not hold).
            updated = self._resolved_config(definition, updated)
            if updated is None:
                return False
        definition.parameters["configuration"] = self.serialize_config(updated)

        self._context.persist_ui_state(failure_message=self.parameters_autosave_failure)
        self.refresh_view()
        return True

    def _resolved_config(self, definition: CalculationDefinition, config: Any) -> Any | None:
        """Return ``config`` with what expanding it resolves attached, as :meth:`configure` does.

        ``None`` when there is no project or host, or expansion fails.
        """

        document = self._context.document()
        if document is None or not definition.input_structure_ids:
            return None
        host = document.structures.get(definition.input_structure_ids[0])
        if host is None:
            return None
        try:
            expansion = self._expand_for_host(document, host, config)
        except (ValueError, StructureBridgeError):
            return None
        return self._finalize_configured_config(document, host, config, expansion)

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
        return self._form_row_settings(normalized, row_key)

    def _form_row_settings(
        self, state: object, row_key: str
    ) -> tuple[dict[str, object], tuple[str, ...]] | None:
        """Return row ``row_key``'s ``(parameter_values, added_advanced)`` in form ``state``."""

        rows = state.get("rows", []) if isinstance(state, dict) else []
        for row in rows:
            if not isinstance(row, dict) or not self._form_row_matches_key(row, row_key):
                continue
            raw_params = row.get(self.form_parameter_key, {})
            raw_advanced = row.get("added_advanced", [])
            return (
                dict(raw_params) if isinstance(raw_params, dict) else {},
                tuple(str(name) for name in raw_advanced) if isinstance(raw_advanced, list) else (),
            )
        return None

    def shown_row_settings(self, key: object) -> tuple[dict[str, object], tuple[str, ...]] | None:
        """Return :meth:`row_settings` as the page shows row ``key``, an edit not yet run included.

        A ``Configure…`` edit is stored in the definition only when the row
        runs; until then the page holds it. ``None`` when the page does not
        list the row.
        """

        if (view := self._current_view()) is not None:
            state: object = view.collect_state()
        else:
            document = self._context.document()
            state = document.ui_state.get(self.form_state_key, {}) if document is not None else {}
        return self._form_row_settings(state, str(key))

    def shown_row(self, key: object) -> Any | None:
        """Return row ``key`` as the page would run it, an edit not yet run included.

        The configuration row ``Run`` would store, whatever the field: a
        changed supercell, ``Fix cell`` or muon constraint as well as the
        row's parameters. ``None`` when the page does not list the row.
        """

        return self._view.shown_config_row(key)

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

    def row_settings(
        self, key: object, definition: CalculationDefinition | None = None
    ) -> tuple[dict[str, object], tuple[str, ...]] | None:
        """Return the ``(parameter_values, added_advanced)`` the row ``key`` stores.

        The row's own settings in ``definition`` (default: the active one),
        without the project defaults it inherits. ``None`` when there is no
        such definition or row.
        """

        definition = definition or self.active_definition()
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

    def row_settings_for_job(self, job: Job) -> tuple[dict[str, object], tuple[str, ...]] | None:
        """Return :meth:`row_settings` as the row was when ``job`` was its job.

        Read in a definition binding ``job``; ``None`` when none does.
        """

        for definition in self.definitions():
            mapping = definition.parameters.get(self.mapping_name, {})
            for key, job_id in mapping.items() if isinstance(mapping, dict) else ():
                if str(job_id) == str(job.id):
                    return self.row_settings(key, definition)
        return None

    def render_row_inputs(
        self,
        key: object,
        parameter_values: Mapping[str, object],
        added_advanced: Sequence[str],
        *,
        already_stored: bool = False,
        as_shown: bool = False,
    ) -> JobInputTexts | None:
        """Render the ``.cell`` and ``.param`` one row would write with ``parameter_values``.

        A pure preview of :meth:`continue_job`: the values go through the same
        normalisation the row applies when it stores an edit, then the row's
        ``JobSpec`` is expanded with them and rendered, without persisting
        anything or touching the filesystem. Powers the Continue-relaxation
        dialog's ``Parameter changes`` table. With ``as_shown``, the row's
        other fields are the page's (:meth:`shown_row`), not the stored row's.
        ``None`` when there is no active definition, no host structure, no
        matching row, or expansion or rendering fails validation.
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
        shown = self.shown_row(row_key) if as_shown else None

        if already_stored:
            values = dict(parameter_values)
        else:
            stored = self._view.row_values_to_store(row_key, parameter_values)
            values = dict(parameter_values) if stored is None else stored
        rows = tuple(
            replace(
                row if shown is None else shown,
                parameter_values=values,
                added_advanced=tuple(str(name) for name in added_advanced),
            )
            if self.config_row_key(row) == row_key
            else row
            for row in config.rows
        )
        try:
            expansion = self._expand_for_host(document, host, replace(config, rows=rows))
            for spec in expansion.jobs:
                if self._spec_key(spec) == row_key:
                    cell_text, param_text = render_job(spec)
                    return JobInputTexts(cell=cell_text, param=param_text)
        except (ValueError, StructureBridgeError):
            return None
        return None

    def continue_job(
        self,
        key: object,
        parameter_values: Mapping[str, object],
        added_advanced: Sequence[str] | None = None,
        *,
        write_continuation_inputs: Callable[[Job], None] | None = None,
        as_shown: bool = False,
    ) -> Job | None:
        """Mutate the row in place, prepare its job for continuation, and re-render.

        With ``as_shown`` the row is stored as the page shows it
        (:meth:`update_row_parameters`), an edit not run since included.

        Checks :meth:`row_is_continuable` and resolves the open document before
        calling :meth:`update_row_parameters` so a non-continuable row or
        closed project never mutates stored parameters. Calls
        ``ProjectService.prepare_job_continuation``, then :meth:`materialize`
        to rewrite the job directory in place and optional
        ``write_continuation_inputs`` to overlay kept run inputs. If
        materialization returns empty or ``write_continuation_inputs`` raises
        ``OSError``, the job's prior terminal fields are restored and no
        analysis workspace grouping, summary pin, or provenance record is
        touched. Otherwise releases the job from any analysis workspace holding
        it and reconciles stopping sites even if appending provenance fails.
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
        if not self.update_row_parameters(key, parameter_values, added_advanced, as_shown=as_shown):
            return None
        project_service = self._context.project_service
        prior_job_state = project_service.snapshot_job_state(job)
        project_service.prepare_job_continuation(job)
        try:
            materialized = self.materialize([key], save=False)
        except Exception:
            project_service.restore_job_state(job, prior_job_state)
            raise
        if not materialized:
            project_service.restore_job_state(job, prior_job_state)
            return None
        if write_continuation_inputs is not None:
            try:
                write_continuation_inputs(job)
            except OSError as exc:
                project_service.restore_job_state(job, prior_job_state)
                raise ContinuationInputWriteError(str(exc)) from exc
        try:
            project_service.record_job_continuation(
                document, job=job, remote_directory=job.remote_directory
            )
        except OSError:
            LOGGER.exception("Could not record continuation of job %s", job.id)
        finally:
            # A continued muon relaxation leaves any analysis holding it
            # (clearing applied groupings and summary pins) and reconciles
            # stopping sites, even if appending provenance fails.
            release_and_reconcile_relaxations(document, [job])
            if self.continuation_autosave_failure:
                self.save_materialized([job], failure_message=self.continuation_autosave_failure)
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
        view = self._current_view()
        if view is None:
            if (active := self.active_definition()) is not None:
                self.sync_mappings(active)
            return
        view.set_runtime_states(self.build_states())


__all__ = [
    "ContinuationInputWriteError",
    "RelaxationController",
    "RelaxationDeps",
    "RelaxationView",
]
