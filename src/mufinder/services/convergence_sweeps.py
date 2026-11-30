"""The sweeps each convergence stage lists, kept in ``ui_state``.

A convergence sweep is one calculation definition of the cutoff or k-point
convergence stage: its name is its configuration's ``name_prefix``, its cell its
input structure and simulation-cell mode, its rows its sweep values and its jobs
its ``job_ids_by_cutoff`` / ``job_ids_by_grid`` mapping or, for a definition
written before job mappings, the jobs its labels find
(:func:`cutoff_job_by_label`, :func:`kpoint_job_by_label`). Each stage lists its
sweeps, by definition id, in ``ui_state["convergence_sweeps"]``; the sweep on show
is the one the stage's ``active_convergence_*_definition_id`` key names, as it
always was.

:func:`settle_convergence_sweeps` runs when a project loads. It reads the
definitions and jobs and writes that one ``ui_state`` key, nothing else.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
from dataclasses import dataclass
import math
from uuid import UUID

from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationDefinition, Job
from mufinder.services.definition_mappings import (
    convergence_mapping_job_priority,
    sweep_definition_context_matches,
    sync_equivalent_mappings,
)
from mufinder.services.project_document import (
    ProjectDocument,
    active_definition,
    definitions_for_stage,
    job_for_mapping_key,
)
from mufinder.workflow.naming import job_name

#: ``ui_state`` key of the sweep lists: ``{stage value: [definition id text, ...]}``.
CONVERGENCE_SWEEPS_KEY = "convergence_sweeps"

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
    form_state_key: str
    keys_state_field: str
    rows_state_field: str
    row_key_field: str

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
        form_state_key="convergence_form",
        keys_state_field="cutoff_energies",
        rows_state_field="cutoff_parameter_rows",
        row_key_field="cutoff",
    ),
    _SweepStage(
        stage=WorkflowStage.CONVERGENCE_KPOINT,
        active_key="active_convergence_kpoint_definition_id",
        mapping_name="job_ids_by_grid",
        sweep_parameter="kpoint_mp_grid",
        default_prefix="kpoint_convergence",
        form_state_key="kpoint_convergence_form",
        keys_state_field="kpoint_grids",
        rows_state_field="kpoint_parameter_rows",
        row_key_field="grid",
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


def settle_convergence_sweeps(document: ProjectDocument) -> bool:
    """Settle each convergence stage's sweep list in ``ui_state``; return whether it changed.

    For each stage with definitions:

    - A stored list keeps its order. Ids that name no definition of the stage, and
      repeats, are dropped. When what is left names the sweep on show
      (:func:`~mufinder.services.project_document.active_definition`, so the
      newest definition when the active key names none) it is kept.
    - Otherwise the list is derived. The sweep on show is first and keeps every
      job it shows. Every other definition, newest first, whose configuration
      reads and which shows a completed or in-flight job that no sweep placed
      before it shows becomes a further sweep; the further sweeps follow the
      first, oldest first.

    The jobs the sweep on show shows are the ones its page shows, after the page
    copies bindings in from equivalent definitions; that copy is made on a copy
    of the definition here. A stage with no definition lists no sweep: when the
    other stage has definitions, its entry, if any, is dropped. A project with no
    convergence definition at all keeps its ``ui_state`` exactly as it was. Only ``ui_state["convergence_sweeps"]`` is ever written: definitions,
    jobs, results and files are read, never changed, and a second run changes
    nothing.
    """

    by_stage = {
        sweep_stage: definitions_for_stage(document, sweep_stage.stage) for sweep_stage in _STAGES
    }
    if not any(by_stage.values()):
        return False
    stored = document.ui_state.get(CONVERGENCE_SWEEPS_KEY)
    lists = dict(stored) if isinstance(stored, dict) else {}
    for sweep_stage, definitions in by_stage.items():
        if not definitions:
            lists.pop(sweep_stage.stage.value, None)
            continue
        sweeps = _settled_list(
            document, sweep_stage, definitions, lists.get(sweep_stage.stage.value)
        )
        lists[sweep_stage.stage.value] = [str(definition.id) for definition in sweeps]
    if lists == stored:
        return False
    # Assigned last, as a new mapping holding new lists, so a failure above
    # leaves the key as it was.
    document.ui_state[CONVERGENCE_SWEEPS_KEY] = lists
    return True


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
) -> list[CalculationDefinition]:
    shown = active_definition(document, sweep_stage.stage, active_key=sweep_stage.active_key)
    assert shown is not None  # definitions is not empty
    by_id = {definition.id: definition for definition in definitions}
    kept = [by_id[definition_id] for definition_id in _ids(stored) if definition_id in by_id]
    if any(definition.id == shown.id for definition in kept):
        return kept

    held = set(_page_jobs(document, sweep_stage, shown, definitions))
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
    return [shown, *reversed(further)]


def _parameters(definition: CalculationDefinition) -> Mapping[str, object]:
    parameters = definition.parameters
    return parameters if isinstance(parameters, dict) else {}


def _page_jobs(
    document: ProjectDocument,
    sweep_stage: _SweepStage,
    shown: CalculationDefinition,
    definitions: Sequence[CalculationDefinition],
) -> dict[UUID, Job]:
    """Return the jobs the page of the sweep on show shows, by id.

    The page first copies bindings into the definition from equivalent ones (the
    sweep controller's ``sync_mappings``, in its two passes: the same job-name
    prefix first, then any prefix into rows with no job). The same copy is made
    here, on a copy of ``shown``, so nothing in the project changes. A job copied in
    counts when the page shows its row: with a saved form listing keys, only for
    those keys. The jobs ``shown`` itself binds always count.
    """

    if not isinstance(shown.parameters, dict):
        return {}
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
            context_matches=sweep_definition_context_matches,
            parse_key=sweep_stage.parse_mapping_key,
            format_key=sweep_stage.mapping_key,
            unlisted_keys_match=False,
            **extra,  # type: ignore[arg-type]
        )

    if isinstance(target.parameters.get("configuration"), dict):
        sync(same_prefix)
        own = target.parameters.get(sweep_stage.mapping_name)
        if isinstance(own, dict):
            bound = {
                key
                for key in own
                if job_for_mapping_key(document, target, key, mapping_name=sweep_stage.mapping_name)
                is not None
            }
            sync(signatures, accept_job=lambda key, _job: key not in bound)
    own_jobs = _shown_jobs(document, sweep_stage, shown) or {}
    form_keys = _form_keys(document, sweep_stage)
    page = _shown_jobs(document, sweep_stage, target, only=form_keys or None) or {}
    return {**page, **own_jobs}


def _form_keys(document: ProjectDocument, sweep_stage: _SweepStage) -> set[_SweepKey]:
    """Return the keys the stage's saved form lists, in its key list or its configured rows.

    The page shows a definition's rows only for these keys, when there are any.
    """

    form = document.ui_state.get(sweep_stage.form_state_key)
    if not isinstance(form, dict):
        return set()
    raw_keys = form.get(sweep_stage.keys_state_field)
    raw_rows = form.get(sweep_stage.rows_state_field)
    values = list(raw_keys) if isinstance(raw_keys, list) else []
    for row in raw_rows if isinstance(raw_rows, list) else []:
        if isinstance(row, dict) and sweep_stage.row_key_field in row:
            values.append(row[sweep_stage.row_key_field])
    keys: set[_SweepKey] = set()
    if sweep_stage.sweep_parameter == "cut_off_energy":
        # The page reads its cutoff column back from text written to eight figures.
        values = [_eight_figures(value) for value in values]
    for value in values:
        parsed = _sweep_keys(
            sweep_stage, {"sweep_parameter": sweep_stage.sweep_parameter, "sweep_values": [value]}
        )
        keys.update(parsed or ())
    return keys


def _eight_figures(value: object) -> object:
    try:
        return float(f"{float(value):.8g}")  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return value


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
    *,
    only: set[_SweepKey] | None = None,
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
        if only is not None and key not in only:
            continue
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
    "convergence_sweep_ids",
    "cutoff_job_by_label",
    "kpoint_job_by_label",
    "newest_job_labelled",
    "settle_convergence_sweeps",
]
