"""The in-memory project aggregate and the read-only queries over it.

Every project service module works on a :class:`ProjectDocument`;
:mod:`mufinder.services.project_service` re-exports the names here.
:func:`append_provenance` is the one write here: the stream is append-only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from mufinder.domain.charge_states import MUON_RELAXATION_JOB_PREFIXES
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import (
    CalculationDefinition,
    CalculationRun,
    ComparisonTable,
    GenerationRun,
    Job,
    MagneticFieldRow,
    MuonSite,
    Project,
    ProvenanceRecord,
    RelaxationAnalysisWorkspace,
    Result,
    SavedMagneticStructure,
    SavedSample,
    StoppingSite,
    Structure,
)
from mufinder.domain.photos import Photo
from mufinder.domain.workflows import (
    DEFINITION_JOB_MAPPINGS as DEFINITION_JOB_MAPPINGS,
    ENCODED_ROW_KEY_STAGES,
    LABELLED_ROW_STAGES,
    ROW_JOB_MAPPING_KEYS,
)
from mufinder.persistence.codec import to_jsonable
from mufinder.persistence.json_store import ProjectStore


@dataclass(slots=True)
class ProjectDocument:
    """In-memory aggregate for all project content currently loaded."""

    project_root: Path
    project: Project
    structures: dict[UUID, Structure] = field(default_factory=dict)
    sites: dict[UUID, MuonSite] = field(default_factory=dict)
    calculations: dict[UUID, CalculationDefinition] = field(default_factory=dict)
    runs: dict[UUID, CalculationRun] = field(default_factory=dict)
    results: dict[UUID, Result] = field(default_factory=dict)
    comparison_tables: dict[UUID, ComparisonTable] = field(default_factory=dict)
    generation_runs: dict[UUID, GenerationRun] = field(default_factory=dict)
    analysis_workspaces: dict[UUID, RelaxationAnalysisWorkspace] = field(default_factory=dict)
    stopping_sites: dict[UUID, StoppingSite] = field(default_factory=dict)
    magnetic_structures: dict[UUID, SavedMagneticStructure] = field(default_factory=dict)
    magnetic_samples: dict[UUID, SavedSample] = field(default_factory=dict)
    magnetic_field_rows: dict[UUID, MagneticFieldRow] = field(default_factory=dict)
    photos: dict[UUID, Photo] = field(default_factory=dict)
    jobs: dict[UUID, Job] = field(default_factory=dict)
    provenance: list[ProvenanceRecord] = field(default_factory=list)
    ui_state: dict[str, Any] = field(default_factory=dict)
    #: What the integrity check found when the project was loaded, for the window
    #: to show once. Never saved: the next load checks the project afresh.
    integrity_warnings: list[str] = field(default_factory=list)
    #: Whether loading upgraded the schema or moved legacy data across files so
    #: the next save must commit through ``.migration-save.json``, even if a
    #: different ``ProjectService`` instance performs the save. Never saved.
    pending_migration_save: bool = field(default=False, compare=False)


def active_host_structure(document: ProjectDocument) -> Structure | None:
    """Return the currently selected host structure if available."""
    host_id = document.project.host_structure_id
    if host_id is None:
        return None
    return document.structures.get(host_id)


def _is_completed_converged_run(document: ProjectDocument, run_id: UUID | None) -> bool:
    """Return whether ``run_id`` names a completed run whose convergence did not fail."""

    if run_id is None:
        return False
    run = document.runs.get(run_id)
    return (
        run is not None
        and run.status == JobStatus.COMPLETED
        and run.convergence_achieved is not False
    )


def completed_relaxation_results(document: ProjectDocument) -> dict[UUID, datetime | None]:
    """Return each structure a completed, converged calculation derived, with its result's time."""

    created_at: dict[UUID, datetime | None] = {}
    for result in document.results.values():
        if not _is_completed_converged_run(document, result.calculation_run_id):
            continue
        for structure_id in result.derived_structure_ids:
            created_at[structure_id] = result.created_at
    return created_at


def has_completed_relaxation_result(document: ProjectDocument, structure_id: UUID) -> bool:
    """Return whether ``structure_id`` was derived by a completed, converged calculation run."""

    for result in document.results.values():
        if structure_id in result.derived_structure_ids and _is_completed_converged_run(
            document, result.calculation_run_id
        ):
            return True
    return False


def pristine_host_structure(document: ProjectDocument | None) -> Structure | None:
    """Return the host structure that pristine relaxations run on.

    When the active host is a promoted pristine-relaxation result
    (``origin == "pristine_relaxation"``) and no ``PRISTINE_RELAXATION``
    definition already targets it directly, walks ``parent_structure_id`` back
    to its unrelaxed parent structure (with a cycle guard and graceful fallback
    to the last valid structure if a parent is missing). If an existing project
    already has a pristine-relaxation definition targeting a promoted structure
    directly, stops there so those runs remain accessible. Otherwise returns
    :func:`active_host_structure`.
    """

    if document is None:
        return None
    current = active_host_structure(document)
    if current is None:
        return None
    seen: set[UUID] = {current.id}
    while current.origin == "pristine_relaxation" and current.parent_structure_id is not None:
        if any(
            definition.workflow_stage == WorkflowStage.PRISTINE_RELAXATION
            and current.id in definition.input_structure_ids
            for definition in document.calculations.values()
        ):
            break
        parent = document.structures.get(current.parent_structure_id)
        if parent is None or parent.id in seen:
            break
        seen.add(parent.id)
        current = parent
    return current


def append_provenance(document: ProjectDocument, record: ProvenanceRecord) -> None:
    """Append a provenance record to the project's stream on disk, then in memory.

    In that order, so a record that could not be written is not shown as if it had been.
    """

    ProjectStore(document.project_root).append_provenance(to_jsonable(record))
    document.provenance.append(record)


def definitions_for_stage(
    document: ProjectDocument,
    stage: WorkflowStage,
    *,
    calc_type: str | None = None,
) -> list[CalculationDefinition]:
    """Return ``document``'s definitions for ``stage``, newest first.

    ``calc_type`` narrows the match to definitions of that calc type; ``None``
    accepts any calc type at ``stage``. Registration gives every definition a
    strictly later ``created_at`` than the last, so this is creation order;
    definitions that share a timestamp are ordered by id, so the order never
    depends on the order the document loaded them in.
    """

    definitions = [
        definition
        for definition in document.calculations.values()
        if definition.workflow_stage == stage
        and (calc_type is None or definition.calc_type == calc_type)
    ]
    definitions.sort(
        key=lambda definition: (definition.created_at, str(definition.id)), reverse=True
    )
    return definitions


def active_definition(
    document: ProjectDocument,
    stage: WorkflowStage,
    *,
    calc_type: str | None = None,
    active_key: str | None = None,
    input_structure_id: UUID | None = None,
) -> CalculationDefinition | None:
    """Return the definition a workflow currently works on.

    When ``active_key`` names a ``ui_state`` entry holding the id of a
    definition that matches ``stage`` (and ``calc_type`` and
    ``input_structure_id``, when given), that definition wins. Otherwise,
    including when ``active_key`` is ``None``, the newest matching definition
    is returned, or ``None`` when there is none.
    """

    def _matches(definition: CalculationDefinition) -> bool:
        return (
            definition.workflow_stage == stage
            and (calc_type is None or definition.calc_type == calc_type)
            and (
                input_structure_id is None or definition.input_structure_ids == [input_structure_id]
            )
        )

    if active_key is not None:
        raw_definition_id = document.ui_state.get(active_key)
        if isinstance(raw_definition_id, str):
            try:
                definition_id = UUID(raw_definition_id)
            except ValueError:
                definition_id = None
            definition = document.calculations.get(definition_id) if definition_id else None
            if definition is not None and _matches(definition):
                return definition

    for definition in definitions_for_stage(document, stage, calc_type=calc_type):
        if _matches(definition):
            return definition
    return None


def row_settings_entry(definition: CalculationDefinition | None, key: str) -> Mapping[str, object]:
    """Return the ``configuration["row_settings"]`` entry of a source-keyed row, as saved.

    A missing definition, configuration, mapping or entry, or one that is not a
    mapping, reads as ``{}``.
    """

    configuration = definition.parameters.get("configuration") if definition is not None else None
    rows = configuration.get("row_settings") if isinstance(configuration, Mapping) else None
    entry = rows.get(key) if isinstance(rows, Mapping) else None
    return entry if isinstance(entry, Mapping) else {}


#: The most CASTEP task farms (``NUM_FARMS``) a row can ask for. CASTEP 26.11
#: rejects a value above 999 (observed in dry runs; see the ``NUM_FARMS`` entry
#: of ``docs/castep/keyword_catalog.yaml``). Both Farms spin boxes stop here.
MAX_FARM_COUNT = 999


def num_farms_from_extras(extras: Mapping[str, object]) -> int:
    """Return a row's CASTEP task-farm count from its extras, from 1 to ``MAX_FARM_COUNT``.

    A saved count outside that range is brought to the nearest end of it, so a
    row saved with more farms than CASTEP accepts shows, seeds its dialog and
    writes ``NUM_FARMS`` as ``MAX_FARM_COUNT``. The saved value itself is left as
    it is until the row's farm count is next stored.
    """

    raw = extras.get("num_farms", 1)
    try:
        return min(MAX_FARM_COUNT, max(1, int(raw)))
    except (TypeError, ValueError):
        return 1


def job_for_mapping_key(
    document: ProjectDocument,
    definition: CalculationDefinition | None,
    key: str,
    *,
    mapping_name: str = "job_ids_by_label",
    calc_type: str | None = None,
) -> Job | None:
    """Return the job ``definition.parameters[mapping_name][key]`` points at.

    Returns ``None`` when the definition is missing, the mapping is absent or
    not a mapping, the key is unmapped, the stored id is not a UUID string, the
    job no longer exists, or ``calc_type`` is given and the job's differs.
    """

    if definition is None:
        return None
    mapping = definition.parameters.get(mapping_name)
    if not isinstance(mapping, dict):
        return None
    raw_job_id = mapping.get(key)
    if not isinstance(raw_job_id, str):
        return None
    try:
        job_id = UUID(raw_job_id)
    except ValueError:
        return None
    job = document.jobs.get(job_id)
    if job is None or (calc_type is not None and job.calc_type != calc_type):
        return None
    return job


_LABELLED_ROW_STAGES = LABELLED_ROW_STAGES


def job_row_label(document: ProjectDocument, job: Job) -> str | None:
    """Return the label of the workflow row that owns ``job``, as the workflow's table shows it.

    Read from the ``job_ids_by_label`` mapping (``phonon_job_ids_by_label``
    for Quantum Corrections) of the job's workflow definitions: a muon-relaxation key's charge-state prefix is dropped, and a
    Quantum Corrections or Hyperfine Coupling key names the relaxed site, whose label is returned
    (with ``_<prefix>`` for a source in the site's second charge state).
    ``None`` when no definition binds the job, or for a workflow whose rows are
    not named (the convergence sweeps, Energy Barriers).
    """

    key = job_row_key(document, job)
    return _row_label_from_key(document, key) if key is not None else None


def stage_row_labels(document: ProjectDocument, stage: WorkflowStage) -> dict[str, str]:
    """Return the label of the row binding each job of ``stage``, by job id text.

    Read from one pass over the stage's definitions, for a caller that names
    many jobs at once. The keys of the stages that encode a charge state or a
    site in them (muon relaxations, Hyperfine Coupling, Quantum Corrections) are read as
    :func:`job_row_label` reads them; any other stage's row key is the label
    the user typed, taken as it is (a Pristine Relaxation row named
    ``muonium:trial`` stays ``muonium:trial``). A job no row binds has no entry.
    """

    labels: dict[str, str] = {}
    if stage not in _LABELLED_ROW_STAGES:
        return labels
    seen: set[str] = set()
    for definition in definitions_for_stage(document, stage):
        for key, raw_job_id in definition_row_jobs(definition):
            # The first binding names the job, as in job_row_key.
            if raw_job_id in seen:
                continue
            seen.add(raw_job_id)
            label = (
                _row_label_from_key(document, key)
                if stage in _ENCODED_ROW_KEY_STAGES
                else key.strip() or None
            )
            if label:
                labels[raw_job_id] = label
    return labels


_ENCODED_ROW_KEY_STAGES = ENCODED_ROW_KEY_STAGES


def job_row_key(document: ProjectDocument, job: Job) -> str | None:
    """Return the key of the workflow row that owns ``job``, as :func:`job_row_label` finds it."""

    binding = job_row_binding(document, job)
    return binding[1] if binding is not None else None


def job_row_binding(
    document: ProjectDocument, job: Job
) -> tuple[CalculationDefinition, str] | None:
    """Return the definition and row key that own ``job``: the newest definition binding it."""

    if job.workflow_stage not in _LABELLED_ROW_STAGES:
        return None
    job_key = str(job.id)
    for definition in definitions_for_stage(document, job.workflow_stage):
        for key, raw_job_id in definition_row_jobs(definition):
            if raw_job_id == job_key:
                return definition, key
    return None


def definition_row_jobs(definition: CalculationDefinition) -> list[tuple[str, str]]:
    """Return the ``(row key, job id text)`` pairs ``definition`` binds."""

    return [
        (str(key), str(raw_job_id))
        for mapping_name in _ROW_JOB_MAPPINGS
        if isinstance(mapping := definition.parameters.get(mapping_name), dict)
        for key, raw_job_id in mapping.items()
    ]


def definition_job_ids(definition: CalculationDefinition) -> set[str]:
    """Return the text of every job id ``definition``'s job mappings bind."""

    return {
        str(raw_job_id)
        for mapping_name in DEFINITION_JOB_MAPPINGS
        if isinstance(mapping := definition.parameters.get(mapping_name), dict)
        for raw_job_id in mapping.values()
    }


_ROW_JOB_MAPPINGS = ROW_JOB_MAPPING_KEYS


_CHARGE_STATE_PREFIXES = frozenset(MUON_RELAXATION_JOB_PREFIXES.values())


def _row_label_from_key(document: ProjectDocument, key: str) -> str | None:
    head, separator, tail = key.partition(":")
    suffix = ""
    if separator and head in _CHARGE_STATE_PREFIXES:
        key = tail
    elif separator and tail in _CHARGE_STATE_PREFIXES:
        # A Quantum Corrections or Hyperfine Coupling source relaxed in the site's
        # second charge state; its table names it ``"{site label}_{prefix}"``.
        key, suffix = head, f"_{tail}"
    try:
        site_id = UUID(key)
    except ValueError:
        return key.strip() or None
    site = document.sites.get(site_id)
    return f"{site.label}{suffix}" if site is not None and site.label else None
