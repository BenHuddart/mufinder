"""Keep calculation definitions' job mappings and rows consistent.

A workflow can hold several calculation definitions for the same context: a
user who reconfigures a table creates a new definition rather than editing the
old one in place. Each definition binds its rows to jobs through a
``job_ids_by_<key>`` mapping in its parameters. These operations keep those
definitions consistent, and every workflow runs them through this module:

- :func:`sync_equivalent_mappings` copies job bindings from every equivalent
  definition into the one a workflow is working on, so a row whose
  configuration is unchanged keeps the job an older definition ran for it.
- :func:`remove_labels_from_definition` drops rows and their job bindings from
  a definition, and :func:`remove_definition_if_no_rows` deletes a definition
  left with no rows. The convergence sweeps, whose configurations list sweep
  values rather than rows, and the energy-barrier definitions, which list
  sources, have their own removals: :func:`remove_grid_keys_from_definition`,
  :func:`remove_cutoff_from_definition` and
  :func:`remove_source_keys_from_definition`; the generated paths those sources
  come from are dropped from the Energy Barriers form state by
  :func:`remove_generated_sources`.
- :func:`rename_row_in_definition` moves a renamed row, its configuration row
  and its job bindings, to the row's new label.

A Run stores the page's configuration first. :func:`definition_stores_configuration`
says whether a definition already holds that configuration, in its persisted
form, for the same input structures and output directory; a workflow then keeps
its active definition instead of registering a new one, so an unchanged Run
writes no "Configured …" Journal record and leaves nothing unsaved.

A convergence sweep's context (input structure, output directory, simulation
cell mode and supercell source) is checked through
:func:`sweep_definition_has_context`, which tells a Run whether the sweep's cell
changed, and :func:`sweep_definition_context_matches`, which the load step uses
to carry over the bindings older builds copied between equivalent sweeps.

The functions take a workflow's configuration codec and row helpers as
callables, because the configuration types belong to the application layer.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Protocol, TypeVar
from uuid import UUID

from mufinder.domain.enums import JobStatus
from mufinder.domain.models import CalculationDefinition
from mufinder.persistence.codec import to_jsonable
from mufinder.services.job_paths import (
    OutputDirectories,
    definition_output_directory,
    has_output_directory,
)
from mufinder.services.project_document import ProjectDocument
from mufinder.services.source_candidates import ENERGY_BARRIERS_FORM_STATE_KEY

ConfigT = TypeVar("ConfigT")
KeyT = TypeVar("KeyT", bound=Hashable)

#: The mapping that binds a row-keyed workflow's rows to their jobs.
LABEL_MAPPING = "job_ids_by_label"

#: The parameter key on a convergence sweep definition holding canonical mapping keys
#: of values removed from that sweep, so loading never carries an older definition's
#: job binding onto a value that was removed and added back.
REMOVED_SWEEP_KEYS = "removed_sweep_keys"


class _RowConfig(Protocol):
    rows: tuple[Any, ...]


def _mapped_job_status(document: ProjectDocument, raw_job_id: str) -> JobStatus | None:
    try:
        job_id = UUID(str(raw_job_id))
    except ValueError:
        return None
    job = document.jobs.get(job_id)
    return None if job is None else job.status


def convergence_mapping_job_priority(document: ProjectDocument, raw_job_id: str) -> int:
    """Rank the job ``raw_job_id`` names when two definitions bind the same row.

    In flight (50) beats completed (40), which beats failed, stopped or
    cancelled (30), which beats defined (10). A malformed id or a missing job
    ranks 0. The convergence sweeps and the UEP workflow use this order.
    """

    status = _mapped_job_status(document, raw_job_id)
    if status == JobStatus.ACTIVE:
        return 50
    if status == JobStatus.COMPLETED:
        return 40
    if status == JobStatus.ENDED:
        return 30
    if status == JobStatus.DEFINED:
        return 10
    return 0


def relaxation_mapping_job_priority(document: ProjectDocument, raw_job_id: str) -> int:
    """Rank the job ``raw_job_id`` names, as the two relaxation workflows do.

    The same order as :func:`convergence_mapping_job_priority` except that a
    defined job (35) beats a failed, stopped or cancelled one (30): a
    relaxation row the user has re-staged keeps its fresh job.
    """

    status = _mapped_job_status(document, raw_job_id)
    if status == JobStatus.ACTIVE:
        return 50
    if status == JobStatus.COMPLETED:
        return 40
    if status == JobStatus.DEFINED:
        return 35
    if status == JobStatus.ENDED:
        return 30
    return 0


def definition_workflow_context_matches(
    document: ProjectDocument,
    source: CalculationDefinition,
    target: CalculationDefinition,
    *,
    outputs: OutputDirectories | None = None,
) -> bool:
    """Return whether ``source`` shares ``target``'s workflow context.

    Both must have the same workflow stage, calc type, input structures and
    output directory. The relaxation and UEP workflows sync mappings between
    definitions that match this way.
    """

    outputs = outputs or OutputDirectories(document)
    directory = outputs.directory(target)
    return (
        source.workflow_stage == target.workflow_stage
        and source.calc_type == target.calc_type
        and source.input_structure_ids == target.input_structure_ids
        and (
            directory is not None
            or not (has_output_directory(source) or has_output_directory(target))
        )
        and outputs.directory(source) == directory
    )


def sweep_definition_has_context(
    document: ProjectDocument,
    definition: CalculationDefinition,
    *,
    input_structure_id: UUID,
    output_directory: Path,
    simulation_cell_mode: str,
    supercell_source_workflow: str | None,
    outputs: OutputDirectories | None = None,
) -> bool:
    """Return whether convergence sweep ``definition`` runs in the given context.

    ``definition`` must have exactly the input structure ``input_structure_id``,
    the output directory ``output_directory``, the simulation cell mode
    ``simulation_cell_mode`` (``"unit_cell"`` when unset) and the supercell
    source workflow ``supercell_source_workflow``.
    """

    return (
        definition.input_structure_ids == [input_structure_id]
        and output_directory is not None
        and (outputs or OutputDirectories(document)).directory(definition) == output_directory
        and str(definition.parameters.get("simulation_cell_mode", "unit_cell"))
        == simulation_cell_mode
        and definition.parameters.get("supercell_source_workflow") == supercell_source_workflow
    )


def sweep_definition_context_matches(
    document: ProjectDocument,
    source: CalculationDefinition,
    target: CalculationDefinition,
    *,
    outputs: OutputDirectories | None = None,
) -> bool:
    """Return whether ``source`` shares a convergence sweep ``target``'s context.

    ``target`` needs an input structure and an output directory. ``source``
    must then have ``target``'s context, as
    :func:`sweep_definition_has_context` checks it: exactly that input
    structure, the same output directory, the same ``simulation_cell_mode``
    (``"unit_cell"`` when unset) and the same ``supercell_source_workflow``.
    """

    if not target.input_structure_ids:
        return False
    outputs = outputs or OutputDirectories(document)
    output_directory = outputs.directory(target)
    if output_directory is None:
        return False
    return sweep_definition_has_context(
        document,
        source,
        input_structure_id=target.input_structure_ids[0],
        output_directory=output_directory,
        simulation_cell_mode=str(target.parameters.get("simulation_cell_mode", "unit_cell")),
        supercell_source_workflow=target.parameters.get("supercell_source_workflow"),
        outputs=outputs,
    )


def _stores_configuration(definition: CalculationDefinition, configuration: object) -> bool:
    """Return whether ``definition`` stores ``configuration``, both in their persisted (JSON) form.

    Both sides are normalised: a workflow that edits a stored configuration in
    place can leave a tuple in it that a saved project reads back as a list.
    """

    return to_jsonable(definition.parameters.get("configuration")) == to_jsonable(configuration)


def definition_stores_configuration(
    document: ProjectDocument,
    definition: CalculationDefinition,
    *,
    configuration: Mapping[str, object],
    input_structure_ids: Sequence[UUID],
    output_directory: Path,
    input_site_ids: Sequence[UUID] = (),
) -> bool:
    """Return whether ``definition`` already holds ``configuration`` in the given context.

    Four things are compared: the definition's stored ``configuration`` with
    ``configuration``, both as they would be stored (``to_jsonable``, so a
    tuple equals the list a saved project reads back); its input structures with
    ``input_structure_ids`` and its input sites with ``input_site_ids``, in
    order; and its output directory, resolved against the project root, with
    ``output_directory``.
    """

    return (
        _stores_configuration(definition, configuration)
        and definition.input_structure_ids == list(input_structure_ids)
        and definition.input_site_ids == list(input_site_ids)
        and output_directory is not None
        and definition_output_directory(document, definition) == output_directory
    )


def ensure_job_mapping(
    definition: CalculationDefinition, mapping_name: str = LABEL_MAPPING
) -> dict[str, object]:
    """Return ``definition``'s ``mapping_name`` mapping, creating it when absent.

    A value that is not a mapping is replaced by an empty one.
    """

    mapping = definition.parameters.setdefault(mapping_name, {})
    if not isinstance(mapping, dict):
        mapping = {}
        definition.parameters[mapping_name] = mapping
    return mapping


def _string_key(raw_key: object) -> str | None:
    return raw_key if isinstance(raw_key, str) else None


def sync_equivalent_mappings(
    document: ProjectDocument,
    definitions: Iterable[CalculationDefinition],
    target: CalculationDefinition,
    *,
    deserialize: Callable[[object], ConfigT | None],
    signatures: Callable[[ConfigT], Mapping[KeyT, object]],
    priority: Callable[[ProjectDocument, str], int],
    mapping_name: str = LABEL_MAPPING,
    context_matches: Callable[[ProjectDocument, CalculationDefinition, CalculationDefinition], bool]
    | None = None,
    parse_key: Callable[[object], KeyT | None] = _string_key,  # type: ignore[assignment]
    format_key: Callable[[KeyT], str] = str,
    unlisted_keys_match: bool = True,
    accept_job: Callable[[str, str], bool] | None = None,
    legacy_keys: Callable[[ConfigT], Mapping[str, str]] | None = None,
    seed_mapping_name: str | None = None,
) -> None:
    """Copy job bindings from definitions equivalent to ``target`` into it.

    Every definition in ``definitions`` (``target`` included) whose context
    matches ``target``'s and whose configuration deserialises is a source. A
    source's ``mapping_name`` entry is a candidate for ``target`` when its key
    parses and the row it names has the same signature in both
    configurations. Among candidates for one key the job with the highest
    ``priority`` wins (the first one seen on a tie), and it replaces
    ``target``'s own binding only when that binding is missing or ranks
    strictly lower. ``target`` is not touched when there is no candidate.

    Parameters:

    - ``signatures`` maps each row key a configuration lists to the row's
      signature; two rows are equivalent when their signatures are equal.
      With ``unlisted_keys_match`` a key neither configuration lists still
      counts as equivalent (the row workflows); without it, both must list it
      (the convergence sweeps).
    - ``parse_key`` turns a raw mapping key into a row key, or ``None`` to
      skip it; ``format_key`` spells the row key in ``target``'s mapping. The
      defaults accept string keys unchanged.
    - ``accept_job(key, raw_job_id)`` rejects a candidate before it is
      ranked.
    - ``legacy_keys(config)`` maps a source's older key spellings to the row
      keys its configuration now uses; a string mapping key found there is
      translated before it is parsed.
    - ``seed_mapping_name`` names a mapping of per-row seed names that travels
      with the job binding. A winning candidate brings the seed name its
      source stored under the raw key or the translated one, stripped; a blank
      one is ignored. ``target``'s seed mapping is created whenever a binding
      is copied.
    """

    target_config = deserialize(target.parameters.get("configuration", {}))
    if target_config is None:
        return
    target_signatures = signatures(target_config)

    def equivalent(key: KeyT, source_signatures: Mapping[KeyT, object]) -> bool:
        if unlisted_keys_match:
            return target_signatures.get(key) == source_signatures.get(key)
        return (
            key in target_signatures
            and key in source_signatures
            and target_signatures[key] == source_signatures[key]
        )

    candidates: dict[str, str] = {}
    seed_candidates: dict[str, str] = {}
    if context_matches is None:
        context_matches = partial(
            definition_workflow_context_matches, outputs=OutputDirectories(document)
        )
    for definition in definitions:
        if not context_matches(document, definition, target):
            continue
        source_config = deserialize(definition.parameters.get("configuration", {}))
        if source_config is None:
            continue
        source_signatures = signatures(source_config)
        translations = legacy_keys(source_config) if legacy_keys is not None else {}
        mapping = definition.parameters.get(mapping_name, {})
        if not isinstance(mapping, dict):
            continue
        seed_mapping = (
            definition.parameters.get(seed_mapping_name, {})
            if seed_mapping_name is not None
            else None
        )
        for raw_key, raw_job_id in mapping.items():
            if not isinstance(raw_job_id, str):
                continue
            translated = translations.get(raw_key, raw_key) if isinstance(raw_key, str) else raw_key
            key = parse_key(translated)
            if key is None or not equivalent(key, source_signatures):
                continue
            mapping_key = format_key(key)
            if accept_job is not None and not accept_job(mapping_key, raw_job_id):
                continue
            existing = candidates.get(mapping_key)
            if existing is None or priority(document, raw_job_id) > priority(document, existing):
                candidates[mapping_key] = raw_job_id
                if isinstance(seed_mapping, dict):
                    raw_seed = seed_mapping.get(raw_key, seed_mapping.get(mapping_key))
                    if isinstance(raw_seed, str) and raw_seed.strip():
                        seed_candidates[mapping_key] = raw_seed.strip()

    if not candidates:
        return
    target_mapping = ensure_job_mapping(target, mapping_name)
    target_seed_mapping = (
        ensure_job_mapping(target, seed_mapping_name) if seed_mapping_name is not None else None
    )
    for mapping_key, raw_job_id in candidates.items():
        existing = target_mapping.get(mapping_key)
        if not isinstance(existing, str) or priority(document, raw_job_id) > priority(
            document, existing
        ):
            target_mapping[mapping_key] = raw_job_id
            raw_seed = seed_candidates.get(mapping_key)
            if raw_seed and target_seed_mapping is not None:
                target_seed_mapping[mapping_key] = raw_seed


def remove_definition_if_no_rows(
    document: ProjectDocument,
    definition: CalculationDefinition,
    active_key: str | None,
) -> bool:
    """Delete ``definition`` when its configuration's ``rows`` list is empty.

    A configuration that is not a mapping, or whose ``rows`` is not a list,
    keeps the definition. When ``ui_state[active_key]`` names the deleted
    definition it is cleared too. Returns whether the definition was deleted.
    """

    configuration = definition.parameters.get("configuration")
    if not isinstance(configuration, dict):
        return False
    rows = configuration.get("rows")
    if not isinstance(rows, list) or rows:
        return False
    document.calculations.pop(definition.id, None)
    if active_key is not None and document.ui_state.get(active_key) == str(definition.id):
        document.ui_state.pop(active_key, None)
    return True


def remove_labels_from_definition(
    document: ProjectDocument,
    definition: CalculationDefinition,
    labels: Collection[str],
    *,
    deserialize: Callable[[object], ConfigT | None],
    serialize: Callable[[ConfigT], dict[str, object]],
    active_key: str | None,
    row_matches: Callable[[Any], bool] | None = None,
    key_matches: Callable[[str], bool] | None = None,
    mapping_names: Iterable[str] = (LABEL_MAPPING,),
) -> bool:
    """Drop the rows ``labels`` name from ``definition`` and unbind their jobs.

    ``row_matches(row)`` picks the configuration rows to drop (default: the
    row's ``label`` is in ``labels``); the configuration is rewritten only
    when a row is dropped. ``key_matches(key)`` picks the string keys to drop
    from each of ``mapping_names`` (default: the key is in ``labels``). A
    definition left with no rows is then deleted through
    :func:`remove_definition_if_no_rows`. Returns whether it was deleted.
    """

    if row_matches is None:
        row_matches = lambda row: row.label in labels  # noqa: E731
    if key_matches is None:
        key_matches = lambda key: key in labels  # noqa: E731

    config: _RowConfig | None = deserialize(definition.parameters.get("configuration", {}))  # type: ignore[assignment]
    if config is not None:
        rows = tuple(row for row in config.rows if not row_matches(row))
        if len(rows) != len(config.rows):
            definition.parameters["configuration"] = serialize(replace(config, rows=rows))  # type: ignore[type-var]

    for mapping_name in mapping_names:
        mapping = definition.parameters.get(mapping_name, {})
        if not isinstance(mapping, dict):
            continue
        for key in [key for key in mapping if isinstance(key, str) and key_matches(key)]:
            mapping.pop(key, None)

    return remove_definition_if_no_rows(document, definition, active_key)


def moving_mapping_keys(
    mapping: Mapping[object, object], old_key: str, mapping_keys: Collection[str]
) -> set[str]:
    """Return the keys in ``mapping`` that move when ``old_key`` is renamed.

    ``old_key`` (else the first of ``mapping_keys`` present in ``mapping``)
    moves, along with every other key in ``mapping_keys`` that names the same
    job; an alias naming a different job stays where it is.
    """

    held = [key for key in mapping_keys if key in mapping]
    if not held:
        return set()
    own = old_key if old_key in held else held[0]
    return {own, *(key for key in held if mapping[key] == mapping[own])}


def rename_row_in_definition(
    definition: CalculationDefinition,
    old_key: str,
    new_key: str,
    new_label: str,
    *,
    mapping_keys: Collection[str],
    deserialize: Callable[[object], ConfigT | None],
    serialize: Callable[[ConfigT], dict[str, object]],
    row_key: Callable[[Any], str],
    relabels: Callable[[Any], bool] | None = None,
    collides_with_new: Callable[[Any], bool] | None = None,
    mapping_names: Sequence[str] = (LABEL_MAPPING,),
) -> bool:
    """Move the row keyed ``old_key`` in ``definition`` to ``new_key``, with its jobs.

    ``mapping_keys`` are the row's bindings in the job mapping, the first of
    ``mapping_names``: ``old_key``, and on Muon Relaxations a bare legacy key
    for the row. The row's own binding (``old_key``'s, else the first of
    ``mapping_keys`` the mapping holds) moves to ``new_key``, and so does every
    other of ``mapping_keys`` that names the same job, which is an alias of it;
    one that names another job stays where it is, so no binding is lost. The
    other mappings (the seed names) follow the same keys, the first of them in
    mapping order winning, as it does when a job's folder is looked up.

    The first configuration row keyed ``old_key`` that ``relabels`` accepts
    (default: the first keyed ``old_key``) takes the label ``new_label``; a
    definition an older build saved can list a key twice. Any other row that
    ``collides_with_new`` accepts (default: keyed ``new_key``) and any binding
    already under ``new_key`` are dropped first, from every mapping once a
    binding moves, so the definition never lists a colliding label or seed name
    twice; the caller renames only to a key no other job holds, so neither has
    a job. The configuration is rewritten only when a row changes. Returns
    whether a row left under ``new_key`` (or colliding with it) was dropped,
    which may change the definition's input sites.
    """

    accepts = relabels or (lambda _row: True)
    drops = collides_with_new or (lambda candidate: row_key(candidate) == new_key)
    dropped = False
    config: _RowConfig | None = deserialize(definition.parameters.get("configuration", {}))  # type: ignore[assignment]
    target = next(
        (
            index
            for index, row in enumerate(config.rows if config is not None else ())
            if row_key(row) == old_key and accepts(row)
        ),
        None,
    )
    if config is not None and target is not None:
        rows = tuple(
            replace(row, label=new_label) if index == target else row
            for index, row in enumerate(config.rows)
            if index == target or not drops(row)
        )
        dropped = len(rows) != len(config.rows)
        definition.parameters["configuration"] = serialize(replace(config, rows=rows))  # type: ignore[type-var]

    jobs = definition.parameters.get(mapping_names[0], {})
    moving = moving_mapping_keys(jobs, old_key, mapping_keys) if isinstance(jobs, dict) else set()
    if not moving:
        return dropped
    for mapping_name in mapping_names:
        mapping = definition.parameters.get(mapping_name, {})
        if not isinstance(mapping, dict):
            continue
        mapping.pop(new_key, None)
        values = [mapping[key] for key in mapping if key in moving]
        for key in moving:
            mapping.pop(key, None)
        if values:
            mapping[new_key] = values[0]
    return dropped


def _record_removed_sweep_keys(definition: CalculationDefinition, keys: Iterable[str]) -> None:
    """Record ``keys`` under :data:`REMOVED_SWEEP_KEYS` on ``definition``, without repeats."""

    existing = definition.parameters.get(REMOVED_SWEEP_KEYS)
    recorded = (
        list(dict.fromkeys(item for item in existing if isinstance(item, str) and item))
        if isinstance(existing, list)
        else []
    )
    seen = set(recorded)
    for key in sorted(keys):
        if key and key not in seen:
            recorded.append(key)
            seen.add(key)
    if recorded:
        definition.parameters[REMOVED_SWEEP_KEYS] = recorded


def remove_grid_keys_from_definition(
    definition: CalculationDefinition,
    keys: Collection[str],
    *,
    mapping_name: str,
    mapping_key: Callable[[tuple[int, int, int]], str],
) -> None:
    """Drop the k-point grids whose mapping keys are ``keys`` from a sweep definition.

    A ``sweep_values`` entry is dropped when it is a three-item list of
    integers whose ``mapping_key`` is in ``keys``; any other entry is kept.
    When the definition has a ``mapping_name`` mapping, the grids' entries are
    dropped from it and ``keys`` are recorded under :data:`REMOVED_SWEEP_KEYS`
    so loading never carries an older definition's binding onto them if they are
    added back. The definition is kept even when no grid remains.
    """

    if not keys:
        return
    configuration = definition.parameters.get("configuration")
    if isinstance(configuration, dict):
        raw_values = configuration.get("sweep_values", [])
        updated_values: list[object] = []
        if isinstance(raw_values, list):
            for raw_value in raw_values:
                if not isinstance(raw_value, list) or len(raw_value) != 3:
                    updated_values.append(raw_value)
                    continue
                try:
                    key = mapping_key((int(raw_value[0]), int(raw_value[1]), int(raw_value[2])))
                except (TypeError, ValueError):
                    updated_values.append(raw_value)
                    continue
                if key in keys:
                    continue
                updated_values.append(raw_value)
            configuration["sweep_values"] = updated_values

    mapping = definition.parameters.get(mapping_name)
    if isinstance(mapping, dict):
        for key in keys:
            mapping.pop(key, None)
        _record_removed_sweep_keys(definition, keys)


def remove_cutoff_from_definition(
    document: ProjectDocument,
    definition: CalculationDefinition,
    cutoff: float,
    *,
    mapping_name: str,
    mapping_key: Callable[[float], str],
    active_key: str | None,
    delete_when_empty: bool = True,
) -> bool:
    """Drop one cutoff energy from a cutoff-sweep definition.

    Every ``sweep_values`` entry equal to ``cutoff`` is dropped; the position
    of the first dropped entry also drops the matching ``job_labels`` entry.
    Override groups lose the cutoff and an emptied group is dropped; a
    malformed group or value in one is dropped as well. When the definition has
    a ``mapping_name`` mapping, the cutoff's entry is removed and its key is
    recorded under :data:`REMOVED_SWEEP_KEYS` so loading never carries an older
    definition's binding onto it if it is added back. A definition left with no
    cutoff is deleted, clearing ``ui_state[active_key]`` when it names the
    definition, unless ``delete_when_empty`` is false. Returns whether the
    definition was deleted.
    """

    configuration = definition.parameters.get("configuration")
    if not isinstance(configuration, dict):
        return False

    cutoff_to_remove = float(cutoff)
    remove_index: int | None = None
    raw_sweep_values = configuration.get("sweep_values")
    if isinstance(raw_sweep_values, list):
        updated_sweep_values: list[object] = []
        for index, raw_value in enumerate(raw_sweep_values):
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                updated_sweep_values.append(raw_value)
                continue
            if value == cutoff_to_remove:
                if remove_index is None:
                    remove_index = index
                continue
            updated_sweep_values.append(value)
        configuration["sweep_values"] = updated_sweep_values

    raw_overrides = configuration.get("overrides", [])
    if isinstance(raw_overrides, list):
        updated_overrides: list[dict[str, object]] = []
        for entry in raw_overrides:
            if not isinstance(entry, dict):
                continue
            group_key = "cutoffs" if "cutoffs" in entry else "sweep_values"
            raw_group = entry.get(group_key, [])
            if not isinstance(raw_group, list):
                continue
            remaining: list[float] = []
            for raw_value in raw_group:
                try:
                    value = float(raw_value)
                except (TypeError, ValueError):
                    continue
                if value == cutoff_to_remove:
                    continue
                remaining.append(value)
            if not remaining:
                continue
            updated_entry = dict(entry)
            updated_entry[group_key] = remaining
            updated_overrides.append(updated_entry)
        configuration["overrides"] = updated_overrides

    mapping = definition.parameters.get(mapping_name)
    if isinstance(mapping, dict):
        key = mapping_key(cutoff)
        mapping.pop(key, None)
        _record_removed_sweep_keys(definition, (key,))

    labels = definition.parameters.get("job_labels", [])
    if isinstance(labels, list) and remove_index is not None and remove_index < len(labels):
        labels.pop(remove_index)

    if configuration.get("sweep_values") or not delete_when_empty:
        return False
    document.calculations.pop(definition.id, None)
    if active_key is not None and document.ui_state.get(active_key) == str(definition.id):
        document.ui_state.pop(active_key, None)
    return True


def remove_source_keys_from_definition(
    document: ProjectDocument,
    definition: CalculationDefinition,
    keys: Collection[str],
) -> bool:
    """Drop the source rows ``keys`` name from a source-keyed definition.

    The energy-barrier definitions list their rows as ``configuration
    ["sources"]`` entries with a ``key``, and may hold per-row
    ``row_settings``. Matching sources, their row settings (the whole
    ``row_settings`` entry once it is empty) and their ``job_ids_by_label``
    bindings are dropped. A definition with no source left is deleted.
    Returns whether it was deleted.
    """

    config = definition.parameters.get("configuration", {})
    if isinstance(config, dict):
        raw_sources = config.get("sources", [])
        if isinstance(raw_sources, list):
            config["sources"] = [
                source
                for source in raw_sources
                if not isinstance(source, dict) or str(source.get("key", "")).strip() not in keys
            ]
        row_settings = config.get("row_settings", {})
        if isinstance(row_settings, dict):
            for key in keys:
                row_settings.pop(key, None)
            if not row_settings:
                config.pop("row_settings", None)
    mapping = definition.parameters.get(LABEL_MAPPING, {})
    if isinstance(mapping, dict):
        for key in keys:
            mapping.pop(key, None)

    config = definition.parameters.get("configuration", {})
    if not isinstance(config, dict):
        return False
    raw_sources = config.get("sources", [])
    if isinstance(raw_sources, list) and raw_sources:
        return False
    document.calculations.pop(definition.id, None)
    return True


def remove_generated_sources(document: ProjectDocument, keys: Collection[str]) -> None:
    """Drop the generated paths ``keys`` name from the Energy Barriers form state."""

    state = document.ui_state.get(ENERGY_BARRIERS_FORM_STATE_KEY, {})
    if not isinstance(state, dict):
        return
    raw_sources = state.get("generated_sources", [])
    if isinstance(raw_sources, list):
        state["generated_sources"] = [
            source
            for source in raw_sources
            if not isinstance(source, dict) or str(source.get("key", "")).strip() not in keys
        ]


__all__ = [
    "LABEL_MAPPING",
    "REMOVED_SWEEP_KEYS",
    "convergence_mapping_job_priority",
    "definition_workflow_context_matches",
    "ensure_job_mapping",
    "moving_mapping_keys",
    "relaxation_mapping_job_priority",
    "remove_cutoff_from_definition",
    "remove_definition_if_no_rows",
    "remove_generated_sources",
    "remove_grid_keys_from_definition",
    "remove_labels_from_definition",
    "remove_source_keys_from_definition",
    "rename_row_in_definition",
    "sweep_definition_context_matches",
    "sweep_definition_has_context",
    "sync_equivalent_mappings",
]
