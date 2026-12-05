"""Pristine-relaxation workflow controller.

Owns the submit, materialize, result and refresh cycle of the CASTEP pristine
structural relaxation on top of
:class:`~mufinder.app.workflow_controllers.relaxation.RelaxationController`. A
completed ``castep_pristine_relaxation`` job contributes the relaxed lattice
parameters to the result payload and creates or refreshes the derived relaxed
:class:`~mufinder.domain.models.Structure` on the document.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import replace
from pathlib import Path
from uuid import UUID

from mufinder.castep_io.output_parser import CastepResult
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import (
    CalculationDefinition,
    CalculationRun,
    Job,
    Result,
    Structure,
)
from mufinder.science.kpoint_grids import lattice_parameters, supercell_lattice_vectors
from mufinder.services.definition_mappings import (
    relaxation_mapping_job_priority,
    remove_labels_from_definition,
    sync_equivalent_mappings,
)
from mufinder.services.job_artifacts import ParsedJobArtifacts
from mufinder.services.project_document import (
    ProjectDocument,
    active_definition as resolve_active_definition,
    pristine_host_structure,
)
from mufinder.services.source_candidates import (
    CompletedPristineJob,
    completed_pristine_relaxation_jobs,
)
from mufinder.workflow.types import JobSpec

from mufinder.app.adapter_common import AdapterExpansion
from mufinder.app.relaxation_adapter import expand_pristine_relaxation_jobs
from mufinder.app.relaxation_types import (
    PristineRelaxationConfig,
    PristineRelaxationRow,
    RelaxationRunState,
)
from mufinder.app.relaxation_widget import PristineRelaxationWidget
from mufinder.app.workflow_config_codecs import (
    deserialize_pristine_relaxation_config,
    pristine_relaxation_row_signature,
    serialize_pristine_relaxation_config,
)
from mufinder.app.workflow_controllers.base import (
    ControllerResult,
    WorkflowControllerContext,
    upsert_job_derived_structure,
)
from mufinder.app.workflow_controllers.relaxation import (
    RelaxationController,
    RelaxationDeps,
)


def _source_lattice_lengths(
    document: ProjectDocument, result: Result, row: PristineRelaxationRow
) -> tuple[float, float, float] | None:
    """The ``(a, b, c)`` of the structure ``row`` relaxed from, tiled to the row's cell.

    The relaxed structure records its source, which stays right when another
    structure later becomes the host. ``None`` when either structure is gone.
    """

    if not result.derived_structure_ids:
        return None
    relaxed = document.structures.get(result.derived_structure_ids[0])
    if relaxed is None or relaxed.parent_structure_id is None:
        return None
    source = document.structures.get(relaxed.parent_structure_id)
    if source is None:
        return None
    a, b, c, *_angles = lattice_parameters(
        supercell_lattice_vectors(
            source.lattice_vectors, row.supercell_matrix or ((1, 0, 0), (0, 1, 0), (0, 0, 1))
        )
    )
    return a, b, c


class PristineRelaxationController(RelaxationController):
    """Controller for the pristine structural-relaxation workflow."""

    calc_types = frozenset({"castep_pristine_relaxation"})
    stage = WorkflowStage.PRISTINE_RELAXATION
    active_key = "active_pristine_relaxation_definition_id"
    form_state_key = "pristine_relaxation_form"
    output_folder = "pristine_relaxation"
    no_host_message = "Load a host structure before generating pristine-relaxation jobs."
    setup_invalid_title = "Pristine relaxation setup invalid"
    configured_job_noun = "pristine relaxation job"
    parameters_autosave_failure = (
        "Pristine relaxation parameters were updated, but autosave failed."
    )
    form_parameter_key = "params"
    removal_autosave_failure = "Pristine relaxation rows were removed, but autosave failed."
    no_ready_message = "Only configured pristine-relaxation rows that are ready, failed, stopped or cancelled can be submitted."
    planned_calc_type = "castep_pristine_relaxation"
    deserialize_config = staticmethod(deserialize_pristine_relaxation_config)
    serialize_config = staticmethod(serialize_pristine_relaxation_config)
    row_signature = staticmethod(pristine_relaxation_row_signature)

    def __init__(
        self,
        context: WorkflowControllerContext,
        deps: RelaxationDeps,
        view: PristineRelaxationWidget,
    ) -> None:
        super().__init__(context, deps, view)

    # --- configuration and completed jobs ---

    def source_structure(self) -> Structure | None:
        """Return the unrelaxed host structure pristine-relaxation rows are built on.

        When a pristine-relaxed structure has been promoted to the active host,
        resolves back to its unrelaxed parent via :func:`pristine_host_structure`
        so Pristine Relaxation stays anchored to the host its jobs relax.
        """

        return pristine_host_structure(self._context.document())

    def active_definition(self) -> CalculationDefinition | None:
        """Return the active pristine-relaxation definition scoped to :meth:`source_structure`."""

        document = self._context.document()
        if document is None:
            return None
        source = self.source_structure()
        return resolve_active_definition(
            document,
            self.stage,
            calc_type=self.definition_calc_type,
            active_key=self.active_key,
            input_structure_id=source.id if source is not None else None,
        )

    def _fallback_base_defaults(self, row: PristineRelaxationRow) -> dict[str, object]:
        return {**super()._fallback_base_defaults(row), "symmetry_generate": True}

    def _expand_for_host(
        self,
        document: ProjectDocument,
        host: Structure,
        config: PristineRelaxationConfig,
    ) -> AdapterExpansion:
        return expand_pristine_relaxation_jobs(
            host_structure=host,
            config=config,
            project_cutoff_energy=document.project.recommended_cutoff_energy,
            project_kpoint_grid=document.project.recommended_kpoint_grid,
            project_kpoint_reference_lattice=document.project.recommended_kpoint_lattice,
            project_xc_functional=document.project.recommended_xc_functional,
        )

    def _register_definition_callable(self) -> Callable[..., CalculationDefinition]:
        return self._context.project_service.register_pristine_relaxation_definition

    def _enrich_row_state(
        self,
        state: RelaxationRunState,
        document: ProjectDocument,
        row: PristineRelaxationRow,
        result: Result | None,
    ) -> RelaxationRunState:
        if result is None:
            return state
        return replace(
            state,
            host_lattice_lengths=_source_lattice_lengths(document, result, row),
        )

    def completed_jobs(self) -> list[CompletedPristineJob]:
        """The completed relaxations of the active definition that produced a structure."""

        document = self._context.document()
        definition = self.active_definition()
        if document is None or definition is None:
            return []
        config = deserialize_pristine_relaxation_config(
            definition.parameters.get("configuration", {})
        )
        if config is None:
            return []
        host_structure_id = (
            definition.input_structure_ids[0] if definition.input_structure_ids else None
        )
        return completed_pristine_relaxation_jobs(
            document,
            config.rows,
            self.build_states(),
            run_for_job=self._context.run_for_job,
            host_structure_id=host_structure_id,
        )

    # --- definition maintenance ---

    def sync_mappings(self, definition: CalculationDefinition) -> None:
        """Copy job bindings into ``definition`` from equivalent relaxation definitions.

        A row carries over when its signature is unchanged; candidates rank by
        :func:`~mufinder.services.definition_mappings.relaxation_mapping_job_priority`.
        """

        document = self._context.document()
        if document is None:
            return
        sync_equivalent_mappings(
            document,
            self.definitions(),
            definition,
            deserialize=deserialize_pristine_relaxation_config,
            signatures=lambda config: {
                row.label: pristine_relaxation_row_signature(row) for row in config.rows
            },
            priority=relaxation_mapping_job_priority,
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
            deserialize=deserialize_pristine_relaxation_config,
            serialize=serialize_pristine_relaxation_config,
            active_key=self.active_key,
        )

    # --- submission contract ---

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

        Every selected row counts (``also`` adds nothing). See
        :meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.active_expansion`.
        """

        prepared = self.active_expansion(deserialize_pristine_relaxation_config, self._expand_jobs)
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

    def build_result(
        self,
        job: Job,
        parsed: CastepResult,
        run: CalculationRun,
        artifacts: ParsedJobArtifacts,
    ) -> ControllerResult:
        """Contribute the relaxed lattice parameters and derived structure.

        :meth:`validate_artifacts` has already accepted the completion (the
        ``-out.cell`` exists, parses and belongs to this run), so the carried
        ``artifacts.relaxed_cell`` is present on this success path. The file is
        parsed **once** on the runner worker thread; this controller consumes the
        carried cell rather than re-reading disk.

        Output files are **not** contributed here: the shared completion path
        records every job's output files, ``{seed_name}-out.cell`` included.
        Adding them again would duplicate entries.

        The derived structure is created on first completion and **refreshed in
        place** on every later one, so a continued job keeps a single, stable
        structure id — see
        :func:`~mufinder.app.workflow_controllers.base.upsert_job_derived_structure`.
        """

        document = self._context.document()
        if document is None:
            return ControllerResult()

        relaxed = artifacts.relaxed_cell
        if relaxed is None or artifacts.lattice_abc is None:
            return ControllerResult()
        lattice_a, lattice_b, lattice_c = artifacts.lattice_abc

        payload: dict[str, object] = {
            "lattice_a": lattice_a,
            "lattice_b": lattice_b,
            "lattice_c": lattice_c,
        }

        job_id_text = str(job.id)
        definition = next(
            (
                candidate
                for candidate in self.definitions()
                if isinstance(mapping := candidate.parameters.get(self.mapping_name), dict)
                and job_id_text in {str(value) for value in mapping.values()}
            ),
            None,
        )
        if definition is None:
            definition = self.active_definition()
        parent_structure_id = (
            definition.input_structure_ids[0]
            if definition is not None and definition.input_structure_ids
            else None
        )
        relaxed_structure = upsert_job_derived_structure(
            self._context.project_service,
            document,
            job,
            origin="pristine_relaxation",
            workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
            relaxed=relaxed,
            parent_structure_id=parent_structure_id,
        )

        return ControllerResult(
            payload=payload,
            derived_structure_ids=[relaxed_structure.id],
        )


__all__ = ["PristineRelaxationController"]
