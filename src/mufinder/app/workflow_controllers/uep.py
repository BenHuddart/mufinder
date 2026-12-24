"""UEP-source workflow controller: the UEP page and its analysis windows.

Owns the submit → materialize → result → refresh cycle for the CASTEP UEP
(unperturbed electrostatic potential) source jobs on
:class:`~mufinder.app.workflow_controllers.base.WorkflowJobController`. There is
no ``pre_submit_check`` and no ``submission_groups`` override (a single group,
``normalize=str`` and the base-default ``is_ready``), and
:meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.build_result`
contributes a single boolean payload flag (``density_available``): no derived
structures and no document mutation.

Note on the den_fmt check: :meth:`UepController.validate_artifacts` fails a job
whose ``{seed}.den_fmt`` output is missing. The density file is not parsed on
completion, so this is a plain existence check rather than a carrier read.
:meth:`UepController.build_result` re-checks the file on the validated success
path, where it is guaranteed to exist, so the flag is ``True``. The den_fmt file
itself is **not** added to ``output_files`` here — the call site already passes
``_output_files_for_job(job)``, which includes it.

The controller also owns the UEP page's configuration: the source-structure
choice (:mod:`mufinder.services.uep_sources`), the page's form state and
Configure. Its rows leave with their jobs through the base's row-removal
procedure (:meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.remove_keys`)
with :class:`~mufinder.app.workflow_controllers.labelled_rows.LabelledRowController`'s
hooks. And it owns the analysis window of each completed source job:
opening one or raising the one already open, keeping its layout and view
(:func:`~mufinder.services.uep_results.store_uep_analysis_state`) and its
search (:func:`~mufinder.services.uep_results.store_uep_batch_search`),
flushing and closing the open windows when the project is saved or swapped or
the window closes, and closing the window of a job that a row removal took. What
it needs from the window arrives through :class:`UepDeps`.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox, QWidget

from mufinder.castep_io.output_parser import CastepResult
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationDefinition, CalculationRun, Job, Structure
from mufinder.domain.routes import PAGE_ROUTE_PROPERTY
from mufinder.domain.text import plural
from mufinder.science.uep import UepError
from mufinder.services.definition_mappings import (
    convergence_mapping_job_priority,
    remove_labels_from_definition,
    sync_equivalent_mappings,
)
from mufinder.services.job_artifacts import ParsedJobArtifacts
from mufinder.services.job_file_cleanup import JobCleanupItem
from mufinder.services.project_document import ProjectDocument
from mufinder.services.uep_results import (
    forget_uep_source_jobs,
    store_uep_analysis_state,
    store_uep_batch_search,
    uep_analysis_state,
    uep_batch_search,
)
from mufinder.services.uep_sources import (
    normalize_uep_source_selection,
    select_uep_source_structure,
    selected_uep_source_structure,
    store_uep_form_state,
    uep_definition_for_structure,
    uep_source_structures,
)
from mufinder.workflow import StructureBridgeError
from mufinder.workflow.types import JobSpec

from mufinder.app.adapter_common import AdapterExpansion
from mufinder.app.uep_adapter import expand_uep_jobs
from mufinder.app.uep_types import UepConfig, UepRunState
from mufinder.app.uep_widget import UEPWidget
from mufinder.app.uep_wizard import UepAnalysisDialog
from mufinder.app.workflow_config_codecs import (
    deserialize_uep_config,
    serialize_uep_config,
    uep_row_signature,
)
from mufinder.app.workflow_controllers.base import (
    ControllerResult,
    LazyView,
    WorkflowControllerContext,
    close_tracked_dialogs,
)
from mufinder.app.workflow_controllers.labelled_rows import LabelledRowController
from mufinder.app.workflow_parameters import structure_species_options
from mufinder.app.workflow_submission import effective_row_status
from mufinder.app.workflow_table_utils import workflow_row_is_locked


_UNSYNCED = object()


def _source_signature(
    document: ProjectDocument | None,
    structures: Sequence[Structure],
    selected: Structure | None,
    active: CalculationDefinition | None,
) -> object:
    if document is None:
        return None
    return (
        id(document),
        tuple(
            (
                structure.id,
                structure.label,
                tuple(tuple(row) for row in structure.lattice_vectors),
                tuple(structure.species),
            )
            for structure in structures
        ),
        None if selected is None else selected.id,
        None if active is None else active.id,
    )


@dataclass(frozen=True)
class UepDeps:
    """What the UEP controller needs from the window.

    ``dialog_parent`` parents the message boxes and the analysis windows, and is
    searched for analysis windows when they close.
    ``refresh_workflow_defaults`` pushes the project defaults and the selected
    source structure to the UEP page. ``note_kpoint_adjustments`` keeps the rows
    whose project k-point grid was rescaled for the coming submission.
    ``refresh_journal_view`` rebuilds the Journal and
    ``refresh_generation_table`` the Generation page, whose UEP rows read the
    stored searches. ``shutting_down`` says whether the window is closing, when
    nothing is stored.
    """

    dialog_parent: Callable[[], QWidget]
    refresh_workflow_defaults: Callable[[], None]
    note_kpoint_adjustments: Callable[[AdapterExpansion], None]
    refresh_journal_view: Callable[[], None]
    refresh_generation_table: Callable[[], None]
    shutting_down: Callable[[], bool]


class UepController(LabelledRowController):
    """Controller for the UEP source-job workflow."""

    calc_types = frozenset({"castep_uep_source"})
    stage = WorkflowStage.UEP
    active_key = "active_uep_definition_id"
    planned_calc_type = "castep_uep_source"
    form_state_key = "uep_form"
    row_noun = "row"
    removed_entry_noun = ("UEP row", "UEP rows")
    removal_autosave_failure = "UEP rows were removed, but autosave failed."
    no_ready_message = "Only configured UEP source rows that are ready, failed, stopped or cancelled can be submitted."
    deserialize_config = staticmethod(deserialize_uep_config)
    serialize_config = staticmethod(serialize_uep_config)
    row_signature = staticmethod(uep_row_signature)
    scope_folder_sharing_to_input_structures = True

    def __init__(
        self,
        context: WorkflowControllerContext,
        deps: UepDeps,
        view: UEPWidget | LazyView[UEPWidget],
    ) -> None:
        super().__init__(context)
        self._deps = deps
        self._view_handle = view
        self._analysis_dialogs: dict[UUID, UepAnalysisDialog] = {}
        self._handling_form_state = False
        self._last_source_signature: object = _UNSYNCED

    def clear_runtime_state(self) -> None:
        self._last_source_signature = _UNSYNCED
        super().clear_runtime_state()

    # --- definition maintenance ---

    def active_definition(self) -> CalculationDefinition | None:
        """Return the active UEP definition for the selected source structure, if any.

        Returns ``None`` when no project or source structure is selected, or
        when no UEP definition has been registered for that source structure
        yet, so another structure's job statuses never show on it.
        """

        document = self._context.document()
        if document is None:
            return None
        source = selected_uep_source_structure(document)
        if source is None:
            return None
        return uep_definition_for_structure(document, source.id, active_key=self.active_key)

    def sync_mappings(self, definition: CalculationDefinition) -> None:
        """Copy job bindings into ``definition`` from equivalent UEP definitions.

        A row carries over when its signature is unchanged; candidates rank by
        :func:`~mufinder.services.definition_mappings.convergence_mapping_job_priority`.
        """

        document = self._context.document()
        if document is None:
            return
        sync_equivalent_mappings(
            document,
            self.definitions(),
            definition,
            deserialize=deserialize_uep_config,
            signatures=lambda config: {row.label: uep_row_signature(row) for row in config.rows},
            priority=convergence_mapping_job_priority,
        )

    def remove_labels_from_definition(
        self, definition: CalculationDefinition, labels: Collection[str]
    ) -> bool:
        document = self._context.document()
        if document is None:
            return False
        return remove_labels_from_definition(
            document,
            definition,
            labels,
            deserialize=deserialize_uep_config,
            serialize=serialize_uep_config,
            active_key=self.active_key,
        )

    def _active_definitions_by_structure(self) -> list[CalculationDefinition]:
        """Return the active UEP definition for each source structure that has one."""

        document = self._context.document()
        if document is None:
            return []
        seen_structures: set[UUID] = set()
        active_defs: list[CalculationDefinition] = []
        for candidate in self.definitions():
            structure_id = (
                candidate.input_structure_ids[0] if candidate.input_structure_ids else None
            )
            if structure_id is None or structure_id in seen_structures:
                continue
            seen_structures.add(structure_id)
            resolved = uep_definition_for_structure(
                document, structure_id, active_key=self.active_key
            )
            if resolved is not None:
                active_defs.append(resolved)
        return active_defs

    def active_job_ids(self) -> set[UUID]:
        """Return the ids of the jobs bound in every source structure's active UEP definition.

        Syncs each active definition's mappings first so Generation sees
        completed UEP searches across all source structures regardless of which
        structure the UEP page currently selects, while still excluding jobs
        from superseded definitions or removed rows.
        """

        job_ids: set[UUID] = set()
        for definition in self._active_definitions_by_structure():
            self.sync_mappings(definition)
            mapping = definition.parameters.get("job_ids_by_label", {})
            if not isinstance(mapping, dict):
                continue
            for raw_job_id in mapping.values():
                try:
                    job_ids.add(UUID(str(raw_job_id)))
                except ValueError:
                    continue
        return job_ids

    # --- submission contract ---
    #
    # normalize=str and the base-default ``is_ready`` (workflow_row_state_is_ready).
    # There is no pre_submit_check and submission is a single group.

    def normalize(self, value: object) -> str:
        return str(value)

    def build_states(self) -> dict[str, UepRunState]:
        states: dict[str, UepRunState] = {}
        document = self._context.document()
        if document is None:
            return states
        definition = self.active_definition()
        if definition is None:
            return states
        self.sync_mappings(definition)
        config = deserialize_uep_config(definition.parameters.get("configuration", {}))
        if config is None:
            return states

        for row in config.rows:
            job = self.job_for_key(definition, row.label)
            if job is None:
                states[row.label] = UepRunState(status="ready")
                continue
            run = self._context.run_for_job(job.id)
            result = (
                document.results.get(run.result_id)
                if run is not None and run.result_id is not None
                else None
            )
            data = result.data if result is not None and isinstance(result.data, dict) else {}
            status = effective_row_status(job)
            locked = workflow_row_is_locked(status)
            states[row.label] = UepRunState(
                status=status,
                total_energy=float(data["total_energy"])
                if isinstance(data.get("total_energy"), (int, float))
                else None,
                job_id=job.id,
                job_label=job.label,
                error_message=job.error_message,
                density_available=bool(data.get("density_available"))
                if data.get("density_available") is not None
                else None,
                ran_supercell_matrix=row.supercell_matrix if locked else None,
                ran_parameters=dict(row.parameter_values) if locked else None,
                ran_added_advanced=tuple(row.added_advanced) if locked else (),
            )
        return states

    def jobs_for_keys(self, keys: list[object]) -> list[Job]:
        document = self._context.document()
        if document is None:
            return []
        definition = self.active_definition()
        if definition is None:
            return []
        self.sync_mappings(definition)
        selected: list[Job] = []
        seen: set[UUID] = set()
        for label in keys:
            job = self.job_for_key(definition, str(label))
            if job is None or job.id in seen:
                continue
            selected.append(job)
            seen.add(job.id)
        return selected

    def describe_rows(
        self, keys: list[object], *, also: Collection[UUID] = ()
    ) -> tuple[CalculationDefinition, Path, list[tuple[str, JobSpec | None, Job | None]]] | None:
        """Return the active definition, its output folder and each row's spec and job.

        Every selected row counts (``also`` adds nothing). The rows expand on
        the definition's source structure. See
        :meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.active_expansion`.
        """

        document = self._context.document()
        if document is None:
            return None

        def expand(definition: CalculationDefinition, config: object):
            source_structure = document.structures.get(definition.input_structure_ids[0])
            if source_structure is None:
                return None
            return expand_uep_jobs(
                host_structure=source_structure,
                config=config,
                project_cutoff_energy=document.project.recommended_cutoff_energy,
                project_kpoint_grid=document.project.recommended_kpoint_grid,
                project_kpoint_reference_lattice=document.project.recommended_kpoint_lattice,
                project_xc_functional=document.project.recommended_xc_functional,
            )

        # The configure path already reported ``expansion.kpoint_adjustments``;
        # planning does not report them again.
        prepared = self.active_expansion(deserialize_uep_config, expand)
        if prepared is None:
            return None
        definition, output_root, _config, expansion = prepared
        spec_by_label = {str(spec.provenance.get("label", "")): spec for spec in expansion.jobs}
        rows = [
            (str(key), spec_by_label.get(str(key)), self.job_for_key(definition, str(key)))
            for key in keys
        ]
        return definition, output_root, rows

    # --- result contract ---

    def validate_artifacts(
        self,
        job: Job,
        parsed: CastepResult,
        run: CalculationRun,
        artifacts: ParsedJobArtifacts,
    ) -> str | None:
        """Fail a UEP source job whose ``{seed}.den_fmt`` was not written.

        The formatted density is not parsed on completion, so it has no carrier
        field; this is a plain existence check in the job's output directory.
        """

        output_dir = self._context.job_output_directory(job)
        seed_name = self._context.job_seed_name(job)
        density_path = None if output_dir is None else output_dir / f"{seed_name}.den_fmt"
        if density_path is None or not density_path.exists():
            return f"Expected formatted density output was not found: {seed_name}.den_fmt"
        return None

    def build_result(
        self,
        job: Job,
        parsed: CastepResult,
        run: CalculationRun,
        artifacts: ParsedJobArtifacts,
    ) -> ControllerResult:
        """Contribute the ``density_available`` flag for a completed UEP job.

        :meth:`validate_artifacts` has already failed the job when
        ``{seed}.den_fmt`` is missing, so on the validated success path this
        re-check finds the file present and the flag is ``True``. The den_fmt
        file is **not** contributed to ``output_files`` here: the call site
        already passes ``_output_files_for_job(job)``, which includes it.
        """

        output_dir = self._context.job_output_directory(job)
        seed_name = self._context.job_seed_name(job)
        density_available = (
            output_dir is not None and (output_dir / f"{seed_name}.den_fmt").exists()
        )
        return ControllerResult(payload={"density_available": density_available})

    # --- view contract ---

    def refresh_view(self) -> None:
        view = self._current_view()
        if view is None:
            if (active := self.active_definition()) is not None:
                self.sync_mappings(active)
            return
        view.set_runtime_states(self.build_states())

    # --- the UEP page ---

    def selected_source_structure(self) -> Structure | None:
        """Return the structure the UEP page's rows are built on, or ``None``."""

        document = self._context.document()
        if document is None:
            return None
        return selected_uep_source_structure(document)

    def refresh_source_structures(self) -> None:
        """Offer the page the structures a UEP job can run on, with the one selected."""

        self._last_source_signature = _UNSYNCED
        view = self._current_view()
        if view is None:
            return
        document = self._context.document()
        if document is None:
            view.set_source_structure_options(
                [], selected_id=None, summary="Create or open a project first."
            )
            view.set_parameter_species_options(())
            return

        structures = uep_source_structures(document)
        selected = selected_uep_source_structure(document)
        selected_id = str(selected.id) if selected is not None else None
        if not structures:
            view.set_source_structure_options(
                [],
                selected_id=None,
                summary="Load a host structure before configuring the UEP workflow.",
            )
            view.set_parameter_species_options(())
            return

        summary = (
            f"Using source structure: {selected.label}"
            if selected is not None
            else "Choose the host structure or a completed pristine-relaxed structure as the UEP source."
        )
        view.set_source_structure_options(
            [{"id": str(structure.id), "label": structure.label} for structure in structures],
            selected_id=selected_id,
            summary=summary,
        )
        view.set_parameter_species_options(structure_species_options(selected))

    def sync_to_source_structures(
        self, *, refresh_rows: bool = True, only_if_changed: bool = False
    ) -> None:
        """Align the UEP selection, active definition, options and rows to the offered sources.

        With ``only_if_changed``, skips rebuilding the source picker and workflow
        defaults when the offered structures, resolved selection and active
        definition match the last synced state. With ``refresh_rows=False``,
        leaves row-state rendering to a caller that refreshes views right after.
        """

        document = self._context.document()
        view = self._current_view()
        if document is None:
            if view is None:
                self._last_source_signature = _UNSYNCED
                return
            signature: object = None
            if not only_if_changed or signature != self._last_source_signature:
                self.refresh_source_structures()
                self._deps.refresh_workflow_defaults()
                self._last_source_signature = signature
            if refresh_rows:
                self.refresh_view()
            return
        selected = normalize_uep_source_selection(document)
        active = self.active_definition()
        if active is not None:
            document.ui_state[self.active_key] = str(active.id)
        else:
            document.ui_state.pop(self.active_key, None)
        if view is None:
            self._last_source_signature = _UNSYNCED
            return
        structures = uep_source_structures(document)
        signature = _source_signature(document, structures, selected, active)
        if not only_if_changed or signature != self._last_source_signature:
            self.refresh_source_structures()
            self._deps.refresh_workflow_defaults()
            self._last_source_signature = signature
        if refresh_rows:
            self.refresh_view()

    def select_source_structure(self, payload: object) -> None:
        """Select the source structure the page asked for; an empty id clears the choice."""

        document = self._context.document()
        if document is None:
            return
        select_uep_source_structure(document, str(payload).strip())
        self.sync_to_source_structures()
        self._context.refresh_jobs_table()

    def reveal_job(self, job_id: UUID) -> None:
        """Select the offered source structure whose active definition holds ``job_id``."""

        document = self._context.document()
        if document is None or self.key_for_job(job_id) is not None:
            return
        for structure in uep_source_structures(document):
            definition = uep_definition_for_structure(
                document, structure.id, active_key=self.active_key
            )
            if definition is None:
                continue
            self.sync_mappings(definition)
            config = deserialize_uep_config(definition.parameters.get("configuration", {}))
            if config is None:
                continue
            if any(
                (job := self.job_for_key(definition, row.label)) is not None and job.id == job_id
                for row in config.rows
            ):
                self.select_source_structure(str(structure.id))
                return

    def store_form_state(self, state: dict) -> None:
        """Keep the page's form state and push the project defaults back to the page.

        A source choice the page's picker cannot show yet leaves the stored one
        in place (:func:`~mufinder.services.uep_sources.store_uep_form_state`).
        """

        document = self._context.document()
        if document is None or self._deps.shutting_down():
            return
        store_uep_form_state(document, state)
        if self._handling_form_state:
            return
        self._handling_form_state = True
        try:
            self._deps.refresh_workflow_defaults()
        finally:
            self._handling_form_state = False

    def configure(self, config: UepConfig) -> bool:
        """Register ``config`` as the active UEP definition on the selected source structure.

        A ``config`` the active definition already stores for that structure
        registers nothing (:meth:`store_configuration`). Returns whether
        ``config`` is stored; a refusal warns and returns ``False``, and the
        page's ``Run`` that sent ``config`` submits nothing.
        """

        parent = self._deps.dialog_parent()
        document = self._context.document()
        self._configure_refused = True
        if document is None:
            QMessageBox.information(parent, "No project", "Create or open a project first.")
            return False
        source_structure = selected_uep_source_structure(document)
        if source_structure is None:
            QMessageBox.warning(
                parent,
                "No source structure",
                "Load a host structure or select a pristine-relaxed structure first.",
            )
            return False
        try:
            expansion = expand_uep_jobs(
                host_structure=source_structure,
                config=config,
                project_cutoff_energy=document.project.recommended_cutoff_energy,
                project_kpoint_grid=document.project.recommended_kpoint_grid,
                project_kpoint_reference_lattice=document.project.recommended_kpoint_lattice,
                project_xc_functional=document.project.recommended_xc_functional,
            )
        except (ValueError, StructureBridgeError) as exc:
            QMessageBox.warning(parent, "UEP setup invalid", str(exc))
            return False
        self._configure_refused = False
        self._deps.note_kpoint_adjustments(expansion)

        output_root = document.project_root / "files" / "uep"
        self.store_configuration(
            serialize_uep_config(config),
            input_structure_id=source_structure.id,
            output_directory=output_root,
            register=self._context.project_service.register_uep_definition,
        )
        self.refresh_view()
        self._deps.refresh_journal_view()
        self._context.status_message(
            f"Configured {plural(len(config.rows), 'UEP source job')}; input files will be generated on submission"
        )
        return True

    # --- row removal (the base's remove_keys; LabelledRowController's hooks) ---
    #
    # A UEP row is one row on every source structure (the page's form is shared),
    # so its jobs are those its label binds in every UEP definition: the base's
    # row_definitions.

    def drop_removed_rows(self, removed: Sequence[JobCleanupItem]) -> None:
        """Let go of what the rows' jobs leave behind, drop the rows, then rebuild Generation.

        See :meth:`forget_removed_jobs`. The Generation page lists the stored
        searches of the active definition, which may change as the rows go.
        """

        self.forget_removed_jobs(removed)
        super().drop_removed_rows(removed)
        self._deps.refresh_generation_table()

    def rows_kept_partly(self, cleaned: Sequence[JobCleanupItem]) -> None:
        """Let go of what the jobs of ``cleaned`` leave behind before the save, then rebuild Generation."""

        self.forget_removed_jobs(cleaned)
        super().rows_kept_partly(cleaned)
        self._deps.refresh_generation_table()

    def forget_removed_jobs(self, items: Sequence[JobCleanupItem]) -> None:
        """Close the analysis window of each job of ``items``, then drop its search and layout.

        The jobs' records are gone. A window hands on its layout (and a search
        not yet stored) as it closes, so it closes first; then
        :func:`~mufinder.services.uep_results.forget_uep_source_jobs` drops
        what the project still keeps for the jobs. The Journal's cards come from
        the provenance records, which stay.
        """

        gone = {job.id for item in items for job in item.jobs}
        document = self._context.document()
        if not gone or document is None:
            return
        self.close_analysis_dialogs_for(gone)
        forget_uep_source_jobs(document, gone)

    # --- the analysis windows ---

    @property
    def analysis_dialogs(self) -> dict[UUID, UepAnalysisDialog]:
        """The open analysis windows by source job id (the live mapping)."""

        return self._analysis_dialogs

    def open_analysis(self, label: object) -> None:
        """Open the analysis window of row ``label``'s completed source job.

        Raises the window already open for that job instead of opening another.
        """

        document = self._context.document()
        if document is None:
            return
        row_label = str(label).strip()
        if not row_label:
            return

        parent = self._deps.dialog_parent()
        definition = self.active_definition()
        if definition is None:
            QMessageBox.information(
                parent, "No UEP workflow", "Configure and complete a UEP source job first."
            )
            return

        self.sync_mappings(definition)
        job = self.job_for_key(definition, row_label)
        if job is None or job.status != JobStatus.COMPLETED:
            QMessageBox.information(
                parent,
                "UEP source incomplete",
                "Only completed UEP source jobs can be analysed.",
            )
            return

        output_dir = self._context.job_output_directory(job)
        if output_dir is None:
            QMessageBox.warning(
                parent, "UEP files unavailable", "Could not locate the UEP job output directory."
            )
            return

        if self._context.job_file_cleanup.folder_used_by_another_job(
            output_dir, together=self.folder_sharers(job)
        ):
            QMessageBox.warning(
                parent,
                "UEP files unavailable",
                (
                    "Another job shares this output folder, so its density files cannot be "
                    "matched to this source structure. Run a fresh UEP source job for this "
                    "structure to analyse it."
                ),
            )
            return

        seed_name = self._context.job_seed_name(job)
        den_fmt_path = output_dir / f"{seed_name}.den_fmt"
        castep_path = output_dir / f"{seed_name}.castep"
        cell_path = output_dir / f"{seed_name}.cell"
        if not den_fmt_path.exists() or not castep_path.exists():
            QMessageBox.warning(
                parent,
                "UEP files unavailable",
                "UEP analysis requires both `.den_fmt` and `.castep` files from the completed source job.",
            )
            return

        source_structure_id = (
            definition.input_structure_ids[0] if definition.input_structure_ids else None
        )
        if source_structure_id is None:
            QMessageBox.warning(
                parent, "UEP source unavailable", "The source structure reference is missing."
            )
            return

        existing_dialog = self._analysis_dialogs.get(job.id)
        if existing_dialog is not None:
            try:
                is_visible = getattr(existing_dialog, "isVisible", None)
                if callable(is_visible) and not is_visible():
                    self._drop_analysis_dialog(job.id)
                else:
                    existing_dialog.show()
                    existing_dialog.raise_()
                    existing_dialog.activateWindow()
                    return
            except RuntimeError:
                self._drop_analysis_dialog(job.id)

        try:
            initial_state = uep_analysis_state(document, job.id)
            search = uep_batch_search(document, job.id)
            dialog = UepAnalysisDialog(
                source_job_label=job.label,
                source_structure_id=source_structure_id,
                source_structure=document.structures.get(source_structure_id),
                den_fmt_path=den_fmt_path,
                castep_path=castep_path,
                cell_path=cell_path if cell_path.exists() else None,
                initial_state=initial_state,
                initial_search=None if search is None else search.payload(),
                parent=parent,
            )
        except (UepError, OSError, ValueError) as exc:
            QMessageBox.warning(parent, "UEP analysis unavailable", str(exc))
            return

        dialog.state_changed.connect(
            lambda state, job_id=job.id: self.analysis_state_changed(job_id, state)
        )
        dialog.search_changed.connect(
            lambda search, job_id=job.id: self.search_changed(job_id, search)
        )
        dialog.setModal(False)
        dialog.setProperty(PAGE_ROUTE_PROPERTY, "uep")
        dialog.destroyed.connect(lambda *_args, job_id=job.id: self._drop_analysis_dialog(job_id))
        self._analysis_dialogs[job.id] = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def analysis_state_changed(self, job_id: UUID, state: dict) -> None:
        """Keep an analysis window's layout and view, then raise the window again."""

        document = self._context.document()
        if document is None or self._deps.shutting_down():
            return
        if not store_uep_analysis_state(document, job_id, state):
            return
        self._queue_raise_visible_analysis_dialog(job_id)

    def search_changed(self, job_id: UUID, search: object) -> None:
        """Store a finished, regrouped or discarded search and save it with the next autosave."""

        document = self._context.document()
        if document is None or self._deps.shutting_down():
            return
        job = document.jobs.get(job_id)
        if job is None:
            return
        if not store_uep_batch_search(document, job, search if isinstance(search, dict) else None):
            return
        # Refreshed here too: a Save Project in progress takes the pending autosave.
        self._deps.refresh_journal_view()
        QTimer.singleShot(0, self._deps.refresh_generation_table)
        self._context.request_dashboard_flush(
            failure_message="The UEP search was kept, but autosave failed."
        )
        self._queue_raise_visible_analysis_dialog(job_id)

    def flush_analysis_dialogs(self) -> None:
        """Bring the document up to date with a regroup or a view change that has not settled."""

        for dialog in tuple(self._analysis_dialogs.values()):
            try:
                dialog.flush_pending_state()
            except RuntimeError:
                continue

    def close_dialogs(self) -> None:
        """Close every open UEP analysis window."""

        self.close_analysis_dialogs()

    def close_analysis_dialogs(self) -> None:
        """Close every analysis window, those tracked and those parented to the window."""

        close_tracked_dialogs(
            self._analysis_dialogs,
            self._deps.dialog_parent(),
            UepAnalysisDialog,
            delete_later=False,
        )

    def close_analysis_dialogs_for(self, job_ids: Collection[UUID]) -> None:
        """Close the analysis windows of ``job_ids``, those this controller opened."""

        for job_id in job_ids:
            dialog = self._analysis_dialogs.pop(job_id, None)
            if dialog is None:
                continue
            try:
                dialog.close()
            except RuntimeError:
                continue

    def _drop_analysis_dialog(self, job_id: UUID) -> None:
        self._analysis_dialogs.pop(job_id, None)

    @staticmethod
    def _raise_existing_analysis_dialog(dialog: object) -> None:
        try:
            is_visible = getattr(dialog, "isVisible", None)
            if callable(is_visible) and not is_visible():
                return
            show = getattr(dialog, "show", None)
            if callable(show):
                show()
            raise_window = getattr(dialog, "raise_", None)
            if callable(raise_window):
                raise_window()
            activate = getattr(dialog, "activateWindow", None)
            if callable(activate):
                activate()
        except RuntimeError:
            return

    def _queue_raise_visible_analysis_dialog(self, job_id: UUID) -> None:
        dialog = self._analysis_dialogs.get(job_id)
        if dialog is None:
            return
        QTimer.singleShot(0, lambda dialog=dialog: self._raise_existing_analysis_dialog(dialog))


__all__ = ["UepController", "UepDeps"]
