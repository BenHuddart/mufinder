"""The sweeps each convergence stage lists, kept in ``ui_state``.

A convergence sweep is one calculation definition of the cutoff or k-point
convergence stage: its name is its configuration's ``name_prefix``, its cell its
input structure and simulation-cell mode, its rows its sweep values and its jobs
its ``job_ids_by_cutoff`` / ``job_ids_by_grid`` mapping or, for a definition
written before job mappings, the jobs its labels find
(:func:`cutoff_job_by_label`, :func:`kpoint_job_by_label`). Each stage lists its
sweeps, by definition id, in ``ui_state["convergence_sweeps"]``; the sweep on show
is the one the stage's ``active_convergence_*_definition_id`` key names, as it
always was. The sweep pages show one tab per listed sweep and keep the list
current as they register, rename and remove sweeps (:func:`add_convergence_sweep`,
:func:`rename_convergence_sweep`, :func:`delete_convergence_sweep`). A name the
user types is checked with :func:`sweep_name_problem`; a new sweep starts as
:func:`next_sweep_name` (``Sweep 2``, ...), and one the page registers on its own
is made unique with :func:`unique_sweep_name`. A sweep's cell is its input
structure and simulation-cell mode (:func:`convergence_sweep_cell` reads it as a
selection); :func:`update_convergence_sweep` moves a sweep to another cell.
:func:`differing_sweep_parameters` names the parameters a sweep's rows ran
with differently, which the examiner lists under its results.

:func:`settle_convergence_sweeps` runs when a project loads. It settles the list
and carries into the sweep on show the job bindings its page used to copy in
from equivalent definitions on every read, so a project an older build saved
shows the same rows; it only ever adds bindings.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import copy
from dataclasses import dataclass
from functools import partial
import math
from pathlib import Path
from uuid import UUID

from mufinder.castep_io.gui_metadata import (
    differing_parameter_names,
    keyword_default_gui_value,
)
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.persistence.codec import to_jsonable
from mufinder.domain.models import CalculationDefinition, Job
from mufinder.services.definition_mappings import (
    REMOVED_SWEEP_KEYS,
    convergence_mapping_job_priority,
    sweep_definition_context_matches,
    sync_equivalent_mappings,
)
from mufinder.services.job_paths import OutputDirectories, stored_output_directory
from mufinder.services.project_document import (
    ProjectDocument,
    active_definition,
    definitions_for_stage,
    job_for_mapping_key,
)
from mufinder.services.supercell_assets import (
    WORKFLOW_SUPERCELL_SAVED,
    WorkflowSupercellSelection,
    get_workflow_supercell_selection,
    resolve_workflow_structure,
    set_workflow_supercell_selection,
)
from mufinder.workflow.naming import job_name

#: ``ui_state`` key of the sweep lists: ``{stage value: [definition id text, ...]}``.
CONVERGENCE_SWEEPS_KEY = "convergence_sweeps"

#: The start of a new sweep's name: ``Sweep 1``, ``Sweep 2``, ...
SWEEP_NAME_STEM = "Sweep"

#: The longest name a sweep may have, in characters: its jobs' folders and seed
#: files are named after it.
SWEEP_NAME_MAX_LENGTH = 64

#: The name of a page's sweep before the project stores any: ``Sweep 1``.
FIRST_SWEEP_NAME = f"{SWEEP_NAME_STEM} 1"

#: The job states that make a job a sweep's own result: completed, or in flight
#: (queued or running).
_RESULT_STATES = frozenset({JobStatus.COMPLETED, JobStatus.ACTIVE})

_SweepKey = float | tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class _SweepStage:
    stage: WorkflowStage
    active_key: str
    mapping_name: str
    sweep_parameter: str
    default_prefix: str

    def mapping_key(self, key: _SweepKey) -> str:
        if isinstance(key, tuple):
            return f"{key[0]}x{key[1]}x{key[2]}"
        return f"{float(key):.12g}"

    def parse_mapping_key(self, raw: object) -> _SweepKey | None:
        try:
            if self.sweep_parameter == "cut_off_energy":
                return float(raw)  # type: ignore[arg-type]
            parts = raw.strip().split("x") if isinstance(raw, str) else []
            grid = tuple(int(part) for part in parts)
        except (TypeError, ValueError, OverflowError):
            return None
        if len(grid) != 3 or any(axis <= 0 for axis in grid):
            return None
        return (grid[0], grid[1], grid[2])


_STAGES = (
    _SweepStage(
        stage=WorkflowStage.CONVERGENCE_CUTOFF,
        active_key="active_convergence_cutoff_definition_id",
        mapping_name="job_ids_by_cutoff",
        sweep_parameter="cut_off_energy",
        default_prefix="cutoff_convergence",
    ),
    _SweepStage(
        stage=WorkflowStage.CONVERGENCE_KPOINT,
        active_key="active_convergence_kpoint_definition_id",
        mapping_name="job_ids_by_grid",
        sweep_parameter="kpoint_mp_grid",
        default_prefix="kpoint_convergence",
    ),
)


def newest_job_labelled(document: ProjectDocument, label: str) -> Job | None:
    """Return the newest of ``document``'s jobs labelled ``label``, or ``None``."""

    for job in reversed(tuple(document.jobs.values())):
        if job.label == label:
            return job
    return None


def cutoff_job_by_label(
    document: ProjectDocument,
    definition: CalculationDefinition,
    cutoff: float,
    *,
    sweep_values: Sequence[float] | None = None,
) -> Job | None:
    """Return the job a cutoff definition without a job mapping holds for ``cutoff``.

    That is the newest job labelled as the cutoff's entry in ``job_labels``, the
    list parallel to the sweep values (the first value equal to ``cutoff``
    counts): ``sweep_values`` when given, else the configuration's stored
    ``sweep_values``. ``None`` when either list is missing or too short.
    """

    parameters = _parameters(definition)
    labels = parameters.get("job_labels", [])
    if sweep_values is None:
        configuration = parameters.get("configuration")
        stored = configuration.get("sweep_values") if isinstance(configuration, dict) else None
        sweep_values = stored if isinstance(stored, list) else None
    if not isinstance(labels, list) or sweep_values is None:
        return None
    try:
        index = [float(value) for value in sweep_values].index(float(cutoff))
    except (TypeError, ValueError, OverflowError):
        return None
    if index >= len(labels):
        return None
    return newest_job_labelled(document, str(labels[index]))


def kpoint_job_by_label(
    document: ProjectDocument,
    definition: CalculationDefinition,
    grid: tuple[int, int, int],
    *,
    default_prefix: str,
) -> Job | None:
    """Return the job a k-point definition without a job mapping holds for ``grid``.

    That is the newest job named as the grid's job under the configuration's
    ``name_prefix`` (``default_prefix`` when it has none). Raises ``ValueError``
    when the prefix leaves no character for a job name.
    """

    configuration = _parameters(definition).get("configuration", {})
    name_prefix = (
        configuration.get("name_prefix", default_prefix)
        if isinstance(configuration, dict)
        else default_prefix
    )
    triplet = tuple(int(axis) for axis in grid)
    if len(triplet) != 3:
        raise ValueError("kpoint_mp_grid sweep values must be integer triplets.")
    label = job_name(str(name_prefix), f"kgrid_{triplet[0]}x{triplet[1]}x{triplet[2]}")
    return newest_job_labelled(document, label)


def convergence_sweep_ids(document: ProjectDocument, stage: WorkflowStage) -> list[UUID]:
    """Return the sweeps ``stage`` lists, in order, leaving out any that is not its definition."""

    stored = document.ui_state.get(CONVERGENCE_SWEEPS_KEY)
    raw = stored.get(stage.value) if isinstance(stored, dict) else None
    by_id = {
        definition.id
        for definition in document.calculations.values()
        if definition.workflow_stage == stage
    }
    return [definition_id for definition_id in _ids(raw) if definition_id in by_id]


def sweep_stage_for(stage: WorkflowStage) -> _SweepStage:
    return next(sweep_stage for sweep_stage in _STAGES if sweep_stage.stage == stage)


def add_convergence_sweep(
    document: ProjectDocument, stage: WorkflowStage, definition_id: UUID
) -> None:
    """List ``definition_id`` as a sweep of ``stage``, last, unless it is listed already."""

    lists = _stored_lists(document)
    ids = [str(item) for item in convergence_sweep_ids(document, stage)]
    if str(definition_id) not in ids:
        ids.append(str(definition_id))
    lists[stage.value] = ids
    document.ui_state[CONVERGENCE_SWEEPS_KEY] = lists


def drop_convergence_sweep(
    document: ProjectDocument, stage: WorkflowStage, definition_id: UUID
) -> None:
    """Take ``definition_id`` out of ``stage``'s sweep list, if it is listed."""

    lists = _stored_lists(document)
    raw = lists.get(stage.value)
    if not isinstance(raw, list) or str(definition_id) not in raw:
        return
    lists[stage.value] = [item for item in raw if item != str(definition_id)]
    document.ui_state[CONVERGENCE_SWEEPS_KEY] = lists


def delete_convergence_sweep(
    document: ProjectDocument, stage: WorkflowStage, definition_id: UUID
) -> UUID | None:
    """Delete the sweep ``definition_id`` and take it out of ``stage``'s list.

    Returns the sweep to show in its place: the one listed before it, else the
    one after it, else ``None``. The caller deals with the sweep's jobs and
    files first.
    """

    ids = convergence_sweep_ids(document, stage)
    neighbour: UUID | None = None
    if definition_id in ids:
        index = ids.index(definition_id)
        others = ids[:index] + ids[index + 1 :]
        neighbour = others[index - 1] if index > 0 else (others[0] if others else None)
    drop_convergence_sweep(document, stage, definition_id)
    document.calculations.pop(definition_id, None)
    return neighbour


def rename_convergence_sweep(definition: CalculationDefinition, name: str) -> None:
    """Give the sweep ``definition`` the name ``name``, which names the jobs it creates."""

    configuration = definition.parameters.get("configuration")
    if isinstance(configuration, dict):
        definition.parameters["configuration"] = {**configuration, "name_prefix": name}


def sweep_names(document: ProjectDocument, stage: WorkflowStage) -> dict[UUID, str]:
    """Return the name of each sweep ``stage`` lists: its configuration's job-name prefix."""

    sweep_stage = sweep_stage_for(stage)
    names: dict[UUID, str] = {}
    for definition_id in convergence_sweep_ids(document, stage):
        configuration = _parameters(document.calculations[definition_id]).get("configuration")
        if isinstance(configuration, dict):
            names[definition_id] = _name_prefix(sweep_stage, configuration)
    return names


def unique_sweep_name(name: str, taken: Iterable[str]) -> str:
    """Return ``name``, or ``name`` with `` 2`` (`` 3``, ...) when another sweep has it.

    Two names are the same when they match ignoring case, or when the job names
    they give do (``Sweep 2`` and ``Sweep_2`` both name ``Sweep_2_...`` jobs).
    """

    spellings = set()
    for other in taken:
        spellings |= _spellings(other)
    if not _spellings(name) & spellings:
        return name
    number = 2
    while _spellings(f"{name} {number}") & spellings:
        number += 1
    return f"{name} {number}"


def sweep_name_problem(name: str, taken: Iterable[str]) -> str | None:
    """Return why ``name`` cannot name a sweep beside the ``taken`` names, or ``None``.

    A name needs a letter from A to Z or a digit, since it names the sweep's jobs
    and their folders (other characters are written as ``_`` there), is at most
    :data:`SWEEP_NAME_MAX_LENGTH` characters once trimmed, so a job's folder and
    file names stay within what a file system allows, and must differ from every
    taken name as :func:`unique_sweep_name` compares them: ignoring case, and by
    the job names it gives.
    """

    text = name.strip()
    if not text:
        return "Type a name for the sweep."
    if len(text) > SWEEP_NAME_MAX_LENGTH:
        return (
            f"A sweep's name can be at most {SWEEP_NAME_MAX_LENGTH} characters long; "
            f"this one has {len(text)}."
        )
    if not any(character.isascii() and character.isalnum() for character in text):
        return (
            "A sweep's name needs a letter from A to Z or a digit from 0 to 9, "
            "since its jobs are named after it."
        )
    spellings = _spellings(text)
    for other in taken:
        if other.strip().casefold() == text.casefold():
            return f"Another sweep on this page is called '{other}'."
        if _spellings(other) & spellings:
            return f"Sweep '{other}' on this page would give its jobs the same names."
    return None


def next_sweep_name(taken: Sequence[str]) -> str:
    """Return the name a new sweep beside the ``taken`` ones starts with: ``Sweep N``.

    ``N`` is one more than the number of sweeps, stepped past any name taken.
    """

    number = len(taken) + 1
    while sweep_name_problem(f"{SWEEP_NAME_STEM} {number}", taken) is not None:
        number += 1
    return f"{SWEEP_NAME_STEM} {number}"


def differing_sweep_parameters(
    rows: Iterable[Mapping[str, object]], *, swept: str
) -> tuple[str, ...]:
    """Return the parameters whose values differ between sweep ``rows``, by keyword name.

    Each of ``rows`` holds the parameters one row ran with. A row that leaves a
    parameter out runs with the keyword's default
    (:func:`~mufinder.castep_io.gui_metadata.keyword_default_gui_value`), so it
    does not differ from a row that sets that default; when no default is known,
    a parameter one row sets and another leaves out differs. The swept parameter
    ``swept`` is never listed. Names are upper case and in alphabetical order;
    there are none when the rows agree or there are fewer than two.
    """

    maps = [{str(name).lower(): to_jsonable(value) for name, value in row.items()} for row in rows]
    for name in set().union(*maps) if maps else ():
        if all(name in row for row in maps):
            continue
        default = keyword_default_gui_value(name)
        if default is None:
            continue
        for row in maps:
            row.setdefault(name, to_jsonable(default))
    names = differing_parameter_names(maps, exclude={swept.lower()})
    return tuple(sorted(name.upper() for name in names))


def convergence_sweep_cell(definition: CalculationDefinition) -> WorkflowSupercellSelection:
    """Return the simulation-cell selection the sweep ``definition`` runs on.

    Its saved supercell when it runs on one, else the unit cell.
    """

    parameters = _parameters(definition)
    if (
        str(parameters.get("simulation_cell_mode", "")) == WORKFLOW_SUPERCELL_SAVED
        and definition.input_structure_ids
    ):
        return WorkflowSupercellSelection(
            mode=WORKFLOW_SUPERCELL_SAVED, structure_id=definition.input_structure_ids[0]
        )
    return WorkflowSupercellSelection()


def pending_sweep_cell(
    document: ProjectDocument, stage: WorkflowStage, definition: CalculationDefinition
) -> WorkflowSupercellSelection | None:
    """Return the cell an older build's page chose for the sweep ``definition``, or ``None``.

    Older builds kept the stage's selection apart from the sweep on show until
    a Run. It is that sweep's pending cell when it differs from the sweep's own
    cell and both resolve on the active host: a selection this build wrote
    after the sweep's supercell fell back is not a choice, so the sweep keeps
    its cell. Nothing in ``document`` changes.
    """

    stored = get_workflow_supercell_selection(document, stage)
    own = convergence_sweep_cell(definition)
    if stored == own:
        return None
    try:
        for selection in (own, stored):
            set_workflow_supercell_selection(document, stage, selection)
            if resolve_workflow_structure(document, stage).fell_back_to_unit_cell:
                return None
    finally:
        set_workflow_supercell_selection(document, stage, stored)
    return stored


def update_convergence_sweep(
    document: ProjectDocument,
    definition: CalculationDefinition,
    *,
    configuration: Mapping[str, object] | None,
    cell: tuple[UUID, Path, str, str | None] | None = None,
) -> None:
    """Write a sweep's ``configuration`` in place, keeping its job bindings.

    ``configuration`` ``None`` keeps the stored one. ``cell`` (input structure,
    output directory, simulation-cell mode, supercell source workflow) moves the
    sweep to another cell; the output directory is stored relative to the
    project root, as registration stores it.
    """

    if configuration is not None:
        definition.parameters["configuration"] = dict(configuration)
    if cell is None:
        return
    structure_id, output_directory, mode, source_workflow = cell
    definition.input_structure_ids = [structure_id]
    definition.parameters["output_directory"] = stored_output_directory(
        output_directory, document.project_root
    )
    definition.parameters["simulation_cell_mode"] = mode
    definition.parameters["supercell_source_workflow"] = source_workflow


def settle_convergence_sweeps(document: ProjectDocument) -> set[UUID]:
    """Settle each convergence stage's sweeps when a project loads; return the definitions changed.

    For each stage with definitions:

    - The sweep on show
      (:func:`~mufinder.services.project_document.active_definition`, so the
      newest definition when the active key names none) gains the bindings its
      page used to copy in from equivalent definitions on every read: the same
      cell, output folder and row parameters, the same job-name prefix first,
      then any prefix into a row with no job. Only a row the definition does not
      bind at all — and whose key is not recorded in ``removed_sweep_keys`` as
      removed by the user — gains one, and only a binding to a job the project
      holds; no binding is removed or replaced, and a definition written before
      job mappings gains none. When the stored list names the sweep on show, its
      other sweeps are not copied from.
    - A stored list keeps its order. Ids that name no definition of the stage, and
      repeats, are dropped. When what is left names the sweep on show it is kept.
    - Otherwise the list is derived. The sweep on show is first and keeps every
      job it binds. Every other definition, newest first, whose configuration
      reads and which shows a completed or in-flight job that no sweep placed
      before it shows becomes a further sweep; the further sweeps follow the
      first, oldest first.
    - A listed sweep whose name the sweep on show, or one listed before it, has
      (:func:`unique_sweep_name`) gains `` 2`` (`` 3``, ...); its jobs keep
      their names. A definition written before job mappings keeps its name, as
      its jobs are found by it.

    Everything is worked out before anything is written, so a failure changes
    nothing. A stage with no definition lists no sweep: when the other stage has
    definitions, its entry, if any, is dropped. A project with no convergence
    definition at all keeps its ``ui_state`` exactly as it was. Jobs, results,
    files and every other definition are never changed, and a second run changes
    nothing.
    """

    by_stage = {
        sweep_stage: definitions_for_stage(document, sweep_stage.stage) for sweep_stage in _STAGES
    }
    if not any(by_stage.values()):
        return set()
    stored = document.ui_state.get(CONVERGENCE_SWEEPS_KEY)
    lists = dict(stored) if isinstance(stored, dict) else {}
    carried: list[tuple[CalculationDefinition, str, dict[str, str]]] = []
    renames: list[tuple[CalculationDefinition, str]] = []
    for sweep_stage, definitions in by_stage.items():
        if not definitions:
            lists.pop(sweep_stage.stage.value, None)
            continue
        shown = active_definition(document, sweep_stage.stage, active_key=sweep_stage.active_key)
        assert shown is not None  # definitions is not empty
        stored_ids = _ids(lists.get(sweep_stage.stage.value))
        # A list that names the sweep on show was kept by a build that binds its own
        # jobs: its other sweeps are sweeps of their own, never a source to copy from.
        others = set(stored_ids) - {shown.id} if shown.id in stored_ids else set()
        bindings = _carried_bindings(
            document,
            sweep_stage,
            shown,
            [definition for definition in definitions if definition.id not in others],
        )
        if bindings:
            carried.append((shown, sweep_stage.mapping_name, bindings))
        sweeps, _derived = _settled_list(
            document,
            sweep_stage,
            definitions,
            lists.get(sweep_stage.stage.value),
            shown,
            bindings,
        )
        renames.extend(
            _unique_names(
                sweep_stage, [shown, *(sweep for sweep in sweeps if sweep.id != shown.id)]
            )
        )
        lists[sweep_stage.stage.value] = [str(definition.id) for definition in sweeps]

    changed: set[UUID] = set()
    for definition, mapping_name, bindings in carried:
        definition.parameters[mapping_name].update(bindings)
        changed.add(definition.id)
    for definition, name in renames:
        definition.parameters["configuration"]["name_prefix"] = name
        changed.add(definition.id)
    if lists != stored:
        document.ui_state[CONVERGENCE_SWEEPS_KEY] = lists
    return changed


def _stored_lists(document: ProjectDocument) -> dict[str, object]:
    stored = document.ui_state.get(CONVERGENCE_SWEEPS_KEY)
    return dict(stored) if isinstance(stored, dict) else {}


def _spellings(name: str) -> set[str]:
    spellings = {name.strip().casefold()}
    try:
        spellings.add(job_name(name).casefold())
    except ValueError:
        pass
    return spellings


def _ids(raw: object) -> list[UUID]:
    if not isinstance(raw, list):
        return []
    ids: list[UUID] = []
    for item in raw:
        try:
            definition_id = UUID(item) if isinstance(item, str) else None
        except ValueError:
            definition_id = None
        if definition_id is not None and definition_id not in ids:
            ids.append(definition_id)
    return ids


def _settled_list(
    document: ProjectDocument,
    sweep_stage: _SweepStage,
    definitions: Sequence[CalculationDefinition],
    stored: object,
    shown: CalculationDefinition,
    carried: Mapping[str, str],
) -> tuple[list[CalculationDefinition], bool]:
    """Return the stage's sweeps and whether they were derived rather than kept."""

    by_id = {definition.id: definition for definition in definitions}
    kept = [by_id[definition_id] for definition_id in _ids(stored) if definition_id in by_id]
    if any(definition.id == shown.id for definition in kept):
        return kept, False

    held = {
        *(_shown_jobs(document, sweep_stage, shown) or {}),
        *(UUID(job_id) for job_id in carried.values()),
    }
    further: list[CalculationDefinition] = []
    for definition in definitions:
        if definition.id == shown.id:
            continue
        jobs = _shown_jobs(document, sweep_stage, definition)
        if jobs is None:
            continue
        if any(job_id not in held and job.status in _RESULT_STATES for job_id, job in jobs.items()):
            further.append(definition)
            held |= set(jobs)
    return [shown, *reversed(further)], True


def _unique_names(
    sweep_stage: _SweepStage, sweeps: Sequence[CalculationDefinition]
) -> list[tuple[CalculationDefinition, str]]:
    """Return the further sweeps to rename so that no two names on the page match."""

    names = [
        _name_prefix(sweep_stage, configuration)
        if isinstance(configuration := _parameters(sweep).get("configuration"), dict)
        else None
        for sweep in sweeps
    ]
    taken = [name for name in names if name is not None]
    placed: list[str] = []
    renames: list[tuple[CalculationDefinition, str]] = []
    for sweep, name in zip(sweeps, names, strict=True):
        if name is None:
            continue
        renamable = isinstance(_parameters(sweep).get(sweep_stage.mapping_name), dict)
        unique = unique_sweep_name(name, placed)
        if unique != name and renamable:
            # Not one another sweep keeps: every listed name and every new one is taken.
            unique = unique_sweep_name(name, [*taken, *placed])
            renames.append((sweep, unique))
            placed.append(unique)
        else:
            placed.append(name)
    return renames


def _parameters(definition: CalculationDefinition) -> Mapping[str, object]:
    parameters = definition.parameters
    return parameters if isinstance(parameters, dict) else {}


def _removed_keys(sweep_stage: _SweepStage, definition: CalculationDefinition) -> set[str]:
    """Return the canonical mapping keys recorded as removed from ``definition``."""

    raw = _parameters(definition).get(REMOVED_SWEEP_KEYS)
    if not isinstance(raw, list):
        return set()
    keys: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            continue
        parsed = sweep_stage.parse_mapping_key(item)
        if parsed is None or (isinstance(parsed, float) and not math.isfinite(parsed)):
            continue
        keys.add(sweep_stage.mapping_key(parsed))
    return keys


def _carried_bindings(
    document: ProjectDocument,
    sweep_stage: _SweepStage,
    shown: CalculationDefinition,
    definitions: Sequence[CalculationDefinition],
) -> dict[str, str]:
    """Return the bindings ``shown``'s page used to copy in, for rows it does not bind.

    The sweep pages copied bindings into the definition on show from equivalent
    ones on every read, in two passes: the same job-name prefix first, then any
    prefix into rows with no job. The same copy is made on a copy of ``shown``,
    with the shared mapping copy, and of what it binds only the rows ``shown`` has
    no binding for at all — and has not recorded as removed in
    :data:`~mufinder.services.definition_mappings.REMOVED_SWEEP_KEYS` — are
    returned: nothing it binds is replaced and no removed value is re-bound.
    """

    own = _parameters(shown).get(sweep_stage.mapping_name)
    if not isinstance(own, dict) or not isinstance(_parameters(shown).get("configuration"), dict):
        return {}
    removed = _removed_keys(sweep_stage, shown)
    target = copy.deepcopy(shown)
    sources = [
        target if definition.id == shown.id else definition
        for definition in definitions
        if isinstance(definition.parameters, dict)
    ]

    def deserialize(payload: object) -> dict[str, object] | None:
        return payload if _sweep_keys(sweep_stage, payload) is not None else None  # type: ignore[return-value]

    def signatures(configuration: dict[str, object]) -> dict[_SweepKey, object]:
        return _point_signatures(sweep_stage, configuration)

    def same_prefix(configuration: dict[str, object]) -> dict[_SweepKey, object]:
        prefix = _name_prefix(sweep_stage, configuration)
        return {key: (prefix, signature) for key, signature in signatures(configuration).items()}

    context_matches = partial(sweep_definition_context_matches, outputs=OutputDirectories(document))

    def sync(
        signature: Callable[[dict[str, object]], Mapping[_SweepKey, object]], **extra: object
    ) -> None:
        sync_equivalent_mappings(
            document,
            sources,
            target,
            deserialize=deserialize,
            signatures=signature,
            priority=convergence_mapping_job_priority,
            mapping_name=sweep_stage.mapping_name,
            context_matches=context_matches,
            parse_key=sweep_stage.parse_mapping_key,
            format_key=sweep_stage.mapping_key,
            unlisted_keys_match=False,
            **extra,  # type: ignore[arg-type]
        )

    sync(same_prefix, accept_job=lambda key, _job: key not in removed)
    bound = {
        key
        for key in target.parameters.get(sweep_stage.mapping_name, {})
        if job_for_mapping_key(document, target, key, mapping_name=sweep_stage.mapping_name)
        is not None
    }
    sync(signatures, accept_job=lambda key, _job: key not in bound and key not in removed)
    copied = target.parameters.get(sweep_stage.mapping_name, {})
    return {
        key: job_id
        for key, job_id in copied.items()
        if key not in own
        and key not in removed
        and job_for_mapping_key(document, target, key, mapping_name=sweep_stage.mapping_name)
        is not None
    }


def _name_prefix(sweep_stage: _SweepStage, configuration: Mapping[str, object]) -> str:
    return (
        str(configuration.get("name_prefix", sweep_stage.default_prefix)).strip()
        or sweep_stage.default_prefix
    )


def _point_signatures(
    sweep_stage: _SweepStage, configuration: Mapping[str, object]
) -> dict[_SweepKey, object]:
    """Map each row key to its effective parameters: the shared ones, updated by its groups."""

    keys = _sweep_keys(sweep_stage, configuration) or []
    shared = configuration.get("shared_params", {})
    groups: list[tuple[set[_SweepKey], Mapping[str, object]]] = []
    raw_groups = configuration.get("overrides", [])
    for entry in raw_groups if isinstance(raw_groups, list) else []:
        if not isinstance(entry, dict) or not isinstance(entry.get("params", {}), dict):
            continue
        members = _sweep_keys(
            sweep_stage,
            {
                "sweep_parameter": sweep_stage.sweep_parameter,
                "sweep_values": entry.get("cutoffs", entry.get("sweep_values", [])),
            },
        )
        if members:
            groups.append((set(members), entry.get("params", {})))
    signatures: dict[_SweepKey, object] = {}
    for key in keys:
        params = dict(shared) if isinstance(shared, dict) else {}
        for members, override in groups:
            if key in members:
                params.update(override)
        signatures[key] = params
    return signatures


def _sweep_keys(sweep_stage: _SweepStage, configuration: object) -> list[_SweepKey] | None:
    """Return the sweep values a stored configuration lists, as row keys, or ``None``.

    ``None`` when the configuration does not read as one of this stage's sweeps,
    which includes a value too large for a number. Values that are not keys (a
    cutoff that is not finite, a grid with an axis below one) are left out, as are
    repeats.
    """

    if not isinstance(configuration, dict):
        return None
    sweep_parameter = (
        str(configuration.get("sweep_parameter", "cut_off_energy")).strip() or "cut_off_energy"
    )
    if sweep_parameter != sweep_stage.sweep_parameter:
        return None
    if not isinstance(configuration.get("shared_params", {}), dict):
        return None
    raw_values = configuration.get("sweep_values")
    values: list[_SweepKey] = []
    try:
        for raw in raw_values if isinstance(raw_values, list) else []:
            if sweep_parameter == "cut_off_energy":
                values.append(float(raw))
            elif isinstance(raw, (list, tuple)) and len(raw) == 3:
                values.append((int(raw[0]), int(raw[1]), int(raw[2])))
            else:
                return None
    except (TypeError, ValueError, OverflowError):
        return None
    keys: list[_SweepKey] = []
    for value in values:
        valid = (
            all(axis > 0 for axis in value) if isinstance(value, tuple) else math.isfinite(value)
        )
        if valid and value not in keys:
            keys.append(value)
    return keys


def _shown_jobs(
    document: ProjectDocument,
    sweep_stage: _SweepStage,
    definition: CalculationDefinition,
) -> dict[UUID, Job] | None:
    """Return the jobs ``definition``'s rows show, by id; ``None`` when its configuration does not read.

    From the job mapping when the definition has one, and otherwise by label, as
    the sweep pages read a definition written before job mappings.
    """

    parameters = _parameters(definition)
    keys = _sweep_keys(sweep_stage, parameters.get("configuration"))
    if keys is None:
        return None
    mapped = isinstance(parameters.get(sweep_stage.mapping_name), dict)
    jobs: dict[UUID, Job] = {}
    for key in keys:
        if mapped:
            job = job_for_mapping_key(
                document,
                definition,
                sweep_stage.mapping_key(key),
                mapping_name=sweep_stage.mapping_name,
            )
        elif isinstance(key, tuple):
            try:
                job = kpoint_job_by_label(
                    document, definition, key, default_prefix=sweep_stage.default_prefix
                )
            except ValueError:
                job = None
        else:
            job = cutoff_job_by_label(document, definition, key)
        if job is not None:
            jobs[job.id] = job
    return jobs


__all__ = [
    "CONVERGENCE_SWEEPS_KEY",
    "FIRST_SWEEP_NAME",
    "SWEEP_NAME_MAX_LENGTH",
    "SWEEP_NAME_STEM",
    "add_convergence_sweep",
    "convergence_sweep_ids",
    "delete_convergence_sweep",
    "drop_convergence_sweep",
    "next_sweep_name",
    "rename_convergence_sweep",
    "sweep_name_problem",
    "sweep_names",
    "unique_sweep_name",
    "update_convergence_sweep",
    "cutoff_job_by_label",
    "kpoint_job_by_label",
    "newest_job_labelled",
    "settle_convergence_sweeps",
]
