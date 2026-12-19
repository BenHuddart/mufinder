"""Shared helpers for workflow-specific parameter dialog surfaces."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import replace
from typing import Any

from mufinder.castep_io.gui_metadata import (
    differing_parameter_names,
    get_gui_keyword_specs_for_files,
    infer_task,
    is_optional_bool_spec,
    keyword_visible_in_workflow,
    normalize_gui_value,
)
from mufinder.castep_io.schema import KeywordSpec, canonical_keyword_name, get_keyword_spec
from mufinder.castep_io.types import BlockSection, ValueWithUnit
from mufinder.domain.models import Structure

# Cell keywords the workflow derives from the row's structure; a stored value
# for one of them is never offered for editing or carried into a row.
STRUCTURE_CONTROLLED_CELL_KEYWORDS = frozenset(
    {"lattice_cart", "lattice_abc", "positions_frac", "positions_abs"}
)

# Mutually exclusive CASTEP .cell k-point sampling choices.
KPOINT_SAMPLING_PARAMETER_NAMES = (
    "kpoint_mp_grid",
    "kpoint_mp_spacing",
    "kpoints_list",
)

# Inside a mutually exclusive group, the default that survives is the first of
# these names present; otherwise the alphabetically first name.
_PREFERRED_DEFAULT_PARAMETER_NAMES = (
    "cut_off_energy",
    *KPOINT_SAMPLING_PARAMETER_NAMES,
)


def has_kpoint_sampling(values: Mapping[str, object]) -> bool:
    """Return whether ``values`` sets a k-point grid, spacing, or explicit list."""

    return any(values.get(name) is not None for name in KPOINT_SAMPLING_PARAMETER_NAMES)


def kpoint_exclusive_hint(
    effective_params_sequence: Iterable[Mapping[str, object]],
) -> str | None:
    """Return the preferred_exclusive hint for the k-point sampling group.

    Returns ``"kpoints_list"`` when every dict in the sequence holds an active
    ``kpoints_list``, or ``"kpoint_mp_spacing"`` when every dict holds an
    active ``kpoint_mp_spacing``, indicating the user's active k-point choice
    across all rows/cutoffs. Returns ``None`` for grid mode, mixed rows, or an
    empty sequence.

    Pass the effective (pre-prefill) params for each row so the hint reflects
    the user's stored choice rather than any pre-filled inactive members added
    for UX toggle convenience.
    """
    params = list(effective_params_sequence)
    if not params:
        return None
    if all(p.get("kpoints_list") is not None for p in params):
        return "kpoints_list"
    if all(p.get("kpoint_mp_spacing") is not None for p in params):
        return "kpoint_mp_spacing"
    return None


def structure_species_options(structure: Structure | None) -> tuple[str, ...]:
    """Return a structure's species labels, once each, for species-keyword editors."""

    if structure is None:
        return ()
    return tuple(
        dict.fromkeys(species for item in structure.species if (species := str(item).strip()))
    )


def merge_species_options(structures: Iterable[Structure | None]) -> tuple[str, ...]:
    """Return the species labels of several structures, once each, in first-seen order."""

    return tuple(
        dict.fromkeys(
            species for structure in structures for species in structure_species_options(structure)
        )
    )


def shared_parameter_values(
    effective_params_sequence: Iterable[Mapping[str, object]],
) -> dict[str, object]:
    """Return the parameters every row edited together holds with the same value.

    An empty sequence shares nothing.
    """

    params = [dict(p) for p in effective_params_sequence]
    if not params:
        return {}
    shared = params[0]
    for row_values in params[1:]:
        shared = {
            name: value
            for name, value in shared.items()
            if name in row_values and row_values[name] == value
        }
    return shared


def mixed_parameter_names(
    effective_params_sequence: Iterable[Mapping[str, object]],
) -> set[str]:
    """Return the parameters whose value differs between rows edited together.

    A parameter is mixed when the rows do not all hold the same value for it,
    which includes rows where it is absent. ``task`` is never reported: the
    parameter dialog handles it separately.
    """

    return differing_parameter_names(effective_params_sequence, exclude={"task"})


def merge_batch_values(
    collected: Mapping[str, object],
    row_values: Mapping[str, object],
    untouched_mixed: Iterable[str],
) -> dict[str, object]:
    """Return one row's parameters after a batch edit.

    ``collected`` is what the dialog returned, which leaves out the mixed
    parameters the user did not touch; for those the row keeps the value it had
    (or stays without one). Everything else comes from the dialog, so a
    parameter the user edited or removed applies to every row.
    """

    merged = dict(collected)
    for name in untouched_mixed:
        if name in row_values:
            merged[name] = row_values[name]
        else:
            merged.pop(name, None)
    return merged


def merge_batch_advanced(
    dialog_advanced: Iterable[str],
    row_advanced: Iterable[str],
    untouched_mixed: Iterable[str],
) -> set[str]:
    """Return one row's visible advanced parameters after a batch edit.

    An advanced parameter that is mixed and untouched stays shown only on the
    rows that already showed it; the rest follow the dialog.
    """

    untouched = set(untouched_mixed)
    return (set(dialog_advanced) - untouched) | (set(row_advanced) & untouched)


COMMON_WORKFLOW_PARAMETER_NAMES = (
    "basis_precision",
    "cut_off_energy",
    "elec_energy_tol",
    "kpoint_mp_grid",
    "kpoint_mp_spacing",
)

#: The shared rows a workflow's parameter dialog leaves out by design, keyed by
#: the dialog's workflow stage (``convergence_cutoff``, ``convergence_kpoint``,
#: ...), each with its reason. Every other workflow dialog shows
#: ``basis_precision``, ``cut_off_energy``, ``elec_energy_tol`` and
#: ``kpoint_mp_grid``. The record says why the dialog of a row that uses the
#: page's defaults, in a project with no default cutoff, does not show the row;
#: it changes nothing a job writes.
SHARED_ROW_EXCEPTIONS: dict[str, dict[str, str]] = {
    "convergence_cutoff": {
        "basis_precision": (
            "The page sweeps CUT_OFF_ENERGY, and BASIS_PRECISION is the other half of that "
            "either-or choice, so each job writes its swept cutoff and no basis precision."
        ),
        "kpoint_mp_grid": (
            "A cutoff job writes no k-point keyword unless one is added with + Add Parameter, "
            "so CASTEP chooses the sampling."
        ),
    },
    "convergence_kpoint": {
        "cut_off_energy": (
            "The page's basis is the project default cutoff, the cutoff its grids sit "
            "alongside, and the dialog shows it once the project has one. Without one, the "
            "dialog offers Basis precision, the other half of that either-or choice, and "
            "+ Add Parameter adds a cutoff."
        ),
    },
}


def seed_xc_functional_default(
    default_params: dict[str, Any],
    xc_functional: str | None,
    *,
    schema_default: object | None,
) -> None:
    """Make the project default XC functional a workflow widget's row default.

    ``default_params`` is the widget's shared row-default mapping, updated in
    place. With no project functional the row default falls back to
    ``schema_default`` (the value the widget started with), so clearing the
    project default restores the pre-project behaviour.
    """

    if xc_functional:
        default_params["xc_functional"] = xc_functional
    elif schema_default is not None:
        default_params["xc_functional"] = schema_default
    else:
        default_params.pop("xc_functional", None)


def seed_cutoff_energy_default(
    default_params: dict[str, Any],
    cutoff_energy: float | None,
    *,
    page_defaults: Mapping[str, object],
    specs_by_name: Mapping[str, KeywordSpec],
) -> None:
    """Make the project default cutoff a workflow widget's row default.

    ``default_params`` is the widget's shared row-default mapping, updated in
    place. A cutoff becomes the ``cut_off_energy`` default, in eV, and the
    defaults mutually exclusive with it (``basis_precision``) go. With no
    cutoff, the ``cut_off_energy`` default goes and each of those comes back
    from ``page_defaults`` (the defaults the widget started with), so rows
    without their own values still write a basis.
    """

    spec = specs_by_name.get("cut_off_energy")
    partners = spec.mutually_exclusive_with if spec is not None else ()
    if cutoff_energy is None:
        default_params.pop("cut_off_energy", None)
        for name in partners:
            if name in page_defaults:
                default_params[name] = page_defaults[name]
        return
    default_params["cut_off_energy"] = ValueWithUnit(float(cutoff_energy), "eV")
    for name in partners:
        default_params.pop(name, None)


def _append_workflow_stage(values: tuple[str, ...], workflow_stage: str) -> tuple[str, ...]:
    if workflow_stage in values:
        return values
    return (*values, workflow_stage)


def clone_spec_for_workflow(
    spec: KeywordSpec,
    *,
    workflow_stage: str,
    basic: bool,
    advanced: bool,
    default_overrides: Mapping[str, object] | None = None,
) -> KeywordSpec:
    """Return ``spec`` made visible in ``workflow_stage``'s parameter dialog.

    ``basic`` and ``advanced`` add the stage to the spec's basic and advanced
    workflows. ``default_overrides`` replaces the schema default for the spec
    named in it (a workflow-specific starting value).
    """

    basic_workflows = spec.basic_workflows
    advanced_workflows = spec.advanced_workflows

    if basic:
        basic_workflows = _append_workflow_stage(basic_workflows, workflow_stage)
    if advanced:
        advanced_workflows = _append_workflow_stage(advanced_workflows, workflow_stage)

    default_value = spec.default_value
    if default_overrides is not None and spec.name in default_overrides:
        default_value = default_overrides[spec.name]

    return replace(
        spec,
        basic_workflows=basic_workflows,
        advanced_workflows=advanced_workflows,
        default_value=default_value,
    )


def with_parameter_defaults(
    specs: Iterable[KeywordSpec],
    defaults: Mapping[str, object],
) -> list[KeywordSpec]:
    """Return ``specs`` with each keyword named in ``defaults`` given that default value."""

    if not defaults:
        return list(specs)
    return [
        replace(spec, default_value=defaults[spec.name]) if spec.name in defaults else spec
        for spec in specs
    ]


def without_unset_optional_bools(
    values: Mapping[str, object],
    specs_by_name: Mapping[str, KeywordSpec] | None = None,
) -> dict[str, object]:
    """Return ``values`` without ``None`` entries for tri-state optional booleans.

    Stored overrides may record ``None`` for an optional boolean (such as
    ``spin_polarized``) to suppress an inherited or workflow default. Dialog
    seeding and mixed-value comparison treat such an entry the same as an
    absent key (``Unspecified``).
    """

    result: dict[str, object] = {}
    for name, value in values.items():
        if value is None:
            spec = (
                specs_by_name.get(name)
                if specs_by_name is not None
                else (get_keyword_spec("param", name) or get_keyword_spec("cell", name))
            )
            if spec is not None and is_optional_bool_spec(spec):
                continue
        result[name] = value
    return result


def spec_is_blocked_by_locked(spec: KeywordSpec, locked_names: Collection[str]) -> bool:
    """Return whether ``spec`` is mutually exclusive with a locked parameter."""

    if spec.name in locked_names:
        return False
    return any(conflict in locked_names for conflict in spec.mutually_exclusive_with)


def workflow_default_params(
    specs: Iterable[KeywordSpec],
    *,
    workflow_stage: str,
    locked_names: Collection[str] = (),
    skip_names: Collection[str] = (),
) -> dict[str, Any]:
    """Return the schema defaults a workflow's rows start from.

    The mapping holds the stage's ``task`` and the normalised schema default of
    every spec with one that is basic in ``workflow_stage``, except the locked
    names, the specs mutually exclusive with a locked name, and ``skip_names``
    (parameters the widget seeds from the project defaults instead).
    """

    defaults: dict[str, Any] = {"task": infer_task(workflow_stage)}
    for spec in specs:
        if spec.default_value is None or spec.name in skip_names:
            continue
        if not keyword_visible_in_workflow(
            spec, workflow_stage=workflow_stage, include_advanced=False
        ):
            continue
        if spec.name in locked_names or spec_is_blocked_by_locked(spec, locked_names):
            continue
        defaults[spec.name] = normalize_gui_value(spec, spec.default_value)
    return defaults


def _preferred_default_name(left: str, right: str) -> str:
    pair = {left, right}
    for preferred in _PREFERRED_DEFAULT_PARAMETER_NAMES:
        if preferred in pair:
            return preferred
    return min(left, right)


def drop_default_conflicts(
    values: dict[str, Any],
    specs_by_name: Mapping[str, KeywordSpec],
    *,
    locked_names: Collection[str] | None = None,
) -> dict[str, Any]:
    """Remove conflicting defaults from ``values`` in place and return it.

    A value mutually exclusive with a locked name is dropped. Within each
    remaining mutually exclusive pair one value survives, chosen
    deterministically (see ``_PREFERRED_DEFAULT_PARAMETER_NAMES``); a locked name
    always survives.
    """

    locked = set(locked_names or ())
    for name in tuple(values):
        spec = specs_by_name.get(name)
        if spec is not None and spec_is_blocked_by_locked(spec, locked):
            values.pop(name, None)

    changed = True
    while changed:
        changed = False
        for name in tuple(values):
            if name in locked:
                continue
            spec = specs_by_name.get(name)
            if spec is None or name not in values:
                continue
            for conflict in spec.mutually_exclusive_with:
                if conflict not in values:
                    continue
                keep = _preferred_default_name(name, conflict)
                drop = conflict if keep == name else name
                if drop in locked:
                    drop = name
                if drop in values:
                    values.pop(drop, None)
                    changed = True
                    break
            if changed:
                break
    return values


def restore_structured_value(
    specs_by_name: Mapping[str, KeywordSpec] | None,
    name: str,
    value: object,
) -> object:
    """Return a persisted parameter value in the structured form its spec takes.

    JSON storage flattens block values, values with units and vectors into
    dicts and lists; this rebuilds ``BlockSection``, ``ValueWithUnit`` and
    tuples and normalises the result. The spec comes from ``specs_by_name``, or
    from the CASTEP keyword catalog (``param`` before ``cell``) when that is
    ``None``. A name with no spec is returned unchanged, and a value its spec
    rejects is returned without normalising.
    """

    if specs_by_name is None:
        spec = get_keyword_spec("param", name) or get_keyword_spec("cell", name)
    else:
        spec = specs_by_name.get(name)
    if spec is None:
        return value

    if isinstance(value, dict):
        if spec.kind == "block" and "rows" in value:
            return BlockSection(
                name=str(value.get("name", spec.name)),
                rows=tuple(tuple(row) for row in value.get("rows", ())),
                unit=str(value["unit"]) if value.get("unit") is not None else None,
            )
        if (
            spec.value_type in {"physical", "positive_float_with_optional_unit"}
            and {"value", "unit"} <= value.keys()
        ):
            return ValueWithUnit(value=value["value"], unit=str(value["unit"]))

    if isinstance(value, list) and spec.value_type in {"int_triplet", "real_vector"}:
        value = tuple(value)

    try:
        return normalize_gui_value(spec, value)
    except (TypeError, ValueError):
        return value


def sanitize_parameter_mapping(
    mapping: Mapping[str, object],
    specs_by_name: Mapping[str, KeywordSpec],
    *,
    keep_unknown: bool = False,
    keep: Collection[str] = (),
    drop: Collection[str] = (),
) -> dict[str, object]:
    """Return a stored parameter mapping restored to its structured values.

    Names with no spec in ``specs_by_name`` are dropped, because a row the user
    can still edit must not carry a value no editor can show. ``keep`` names
    survive without a spec (a widget's ``task``), and ``drop`` names are removed
    even when they have a spec.

    ``keep_unknown`` passes every unknown name through unchanged, for imported
    rows. The keyword catalog is discovered from the environment, so the same
    project can see a thinner one on another machine, and a name dropped from
    the widget's state while the definition row keeps it desynchronises the two,
    which drops a completed import to a "ready" row with no energy. The
    passed-through values are inert: imported rows are never edited, expanded
    or submitted.
    """

    cleaned: dict[str, object] = {}
    for name, value in mapping.items():
        if name in drop:
            continue
        if keep_unknown or name in specs_by_name or name in keep:
            cleaned[name] = restore_structured_value(specs_by_name, name, value)
    return cleaned


def workflow_basic_parameter_names(*workflow_specific_names: str) -> tuple[str, ...]:
    """Return the shared common workflow rows followed by workflow-specific rows.

    Project policy: workflow dialogs present common parameters first, in a
    stable order, so users can find them in the same place across workflows.
    Workflow-specific rows follow after the common prefix.
    """

    ordered: list[str] = []
    seen: set[str] = set()
    for name in (*COMMON_WORKFLOW_PARAMETER_NAMES, *workflow_specific_names):
        if name in seen:
            continue
        seen.add(name)
        ordered.append(name)
    return tuple(ordered)


def reorder_workflow_parameter_specs(
    specs: list[KeywordSpec],
    *,
    ordered_names: tuple[str, ...] = COMMON_WORKFLOW_PARAMETER_NAMES,
) -> list[KeywordSpec]:
    """Return specs ordered by a shared workflow prefix and then original order."""

    ordered_specs: list[KeywordSpec] = []
    seen: set[str] = set()

    for name in ordered_names:
        for spec in specs:
            if spec.name != name or spec.name in seen:
                continue
            ordered_specs.append(spec)
            seen.add(spec.name)
            break

    for spec in specs:
        if spec.name in seen:
            continue
        ordered_specs.append(spec)
        seen.add(spec.name)

    return ordered_specs


def build_workflow_parameter_surface(
    *,
    workflow_stage: str,
    basic_names: tuple[str, ...],
    files: tuple[str, ...] = ("param", "cell"),
    excluded_names: tuple[str, ...] = ("task",),
) -> list[KeywordSpec]:
    """Return dialog specs with common-first basic rows and searchable advanced rows."""

    visible_specs = get_gui_keyword_specs_for_files(
        files=files,
        workflow_stage=workflow_stage,
        include_advanced=True,
    )

    specs_by_name: dict[str, KeywordSpec] = {}
    for spec in visible_specs:
        if spec.name in excluded_names or spec.name in specs_by_name:
            continue
        specs_by_name[spec.name] = spec

    for name in basic_names:
        if name in excluded_names or name in specs_by_name:
            continue
        spec = get_keyword_spec("param", name) or get_keyword_spec("cell", name)
        if spec is None:
            continue
        specs_by_name[name] = spec

    specs: list[KeywordSpec] = []
    seen: set[str] = set()
    for name in (*basic_names, *specs_by_name):
        if name in excluded_names or name in seen:
            continue
        spec = specs_by_name.get(name)
        if spec is None:
            continue
        specs.append(
            clone_spec_for_workflow(
                spec,
                workflow_stage=workflow_stage,
                basic=name in basic_names,
                advanced=True,
            )
        )
        seen.add(name)
    return reorder_workflow_parameter_specs(specs, ordered_names=basic_names)


#: Geometry-optimisation keywords a relaxation workflow shows in its basic view
#: on top of the convergence surface.
GEOMETRY_PARAMETER_NAMES = (
    "geom_disp_tol",
    "geom_energy_tol",
    "geom_force_tol",
    "geom_frequency_est",
    "geom_max_iter",
    "geom_stress_tol",
)


def geometry_relaxation_parameter_specs(
    *,
    workflow_stage: str,
    excluded_names: Collection[str],
    default_overrides: Mapping[str, object],
) -> list[KeywordSpec]:
    """Return the parameter specs of a geometry-relaxation workflow.

    The surface is the cut-off convergence surface (its basic rows stay basic,
    its advanced rows stay advanced) plus the k-point pair and
    :data:`GEOMETRY_PARAMETER_NAMES` in the basic view, every spec cloned for
    ``workflow_stage`` with ``default_overrides``. ``excluded_names`` are the
    keywords the workflow controls itself (``task`` and the row-controlled
    ones). The shared rows come first.
    """

    specs: list[KeywordSpec] = []
    seen_names: set[str] = set()
    for spec in get_gui_keyword_specs_for_files(
        files=("param", "cell"),
        workflow_stage="convergence_cutoff",
        include_advanced=True,
    ):
        if spec.name in excluded_names or spec.name in seen_names:
            continue
        basic_in_convergence = keyword_visible_in_workflow(
            spec,
            workflow_stage="convergence_cutoff",
            include_advanced=False,
        )
        specs.append(
            clone_spec_for_workflow(
                spec,
                workflow_stage=workflow_stage,
                basic=(
                    basic_in_convergence
                    or spec.name in ("kpoint_mp_grid", "kpoint_mp_spacing")
                    or spec.name in GEOMETRY_PARAMETER_NAMES
                ),
                advanced=keyword_visible_in_workflow(
                    spec,
                    workflow_stage="convergence_cutoff",
                    include_advanced=True,
                )
                and not basic_in_convergence,
                default_overrides=default_overrides,
            )
        )
        seen_names.add(spec.name)

    for name in GEOMETRY_PARAMETER_NAMES:
        spec = get_keyword_spec("param", name) or get_keyword_spec("cell", name)
        if spec is None or spec.name in excluded_names or spec.name in seen_names:
            continue
        specs.append(
            clone_spec_for_workflow(
                spec,
                workflow_stage=workflow_stage,
                basic=True,
                advanced=True,
                default_overrides=default_overrides,
            )
        )
        seen_names.add(spec.name)

    return reorder_workflow_parameter_specs(specs)


def _resolve_keyword_spec(
    name: str, specs_by_name: Mapping[str, KeywordSpec] | None
) -> tuple[str, KeywordSpec | None]:
    if specs_by_name is not None:
        spec = specs_by_name.get(name)
        return (spec.name if spec is not None else name, spec)
    spec = get_keyword_spec("param", name) or get_keyword_spec("cell", name)
    if spec is None:
        return name.strip().lower(), None
    return canonical_keyword_name(spec.file, spec.name), spec


def _specs_are_mutually_exclusive(
    left_canonical: str,
    left_spec: KeywordSpec | None,
    right_canonical: str,
    right_spec: KeywordSpec | None,
) -> bool:
    if left_canonical == right_canonical:
        return False
    if (
        left_spec is not None
        and right_spec is not None
        and left_spec.file == right_spec.file
        and left_spec.exclusive_group
        and left_spec.exclusive_group == right_spec.exclusive_group
    ):
        return True
    if (
        left_spec is not None
        and (right_spec is None or left_spec.file == right_spec.file)
        and any(
            canonical_keyword_name(left_spec.file, partner) == right_canonical
            for partner in left_spec.mutually_exclusive_with
        )
    ):
        return True
    return (
        right_spec is not None
        and (left_spec is None or right_spec.file == left_spec.file)
        and any(
            canonical_keyword_name(right_spec.file, partner) == left_canonical
            for partner in right_spec.mutually_exclusive_with
        )
    )


def drop_explicit_conflicts(
    values: dict[str, Any],
    specs_by_name: Mapping[str, KeywordSpec] | None = None,
    *,
    explicit_names: Collection[str],
) -> dict[str, Any]:
    """Remove from ``values``, in place, what conflicts with an explicit choice.

    A row's explicit value (one of ``explicit_names``) wins over an inherited
    default that is mutually exclusive with it, so a row that chose
    ``basis_precision`` or ``kpoint_mp_spacing`` does not also carry an
    inherited ``cut_off_energy`` or ``kpoint_mp_grid`` (and vice versa).
    When ``specs_by_name`` is ``None``, specs are looked up from the active
    CASTEP keyword schema. Returns ``values``.
    """

    explicit = {name for name in explicit_names if name in values and values[name] is not None}
    if not explicit:
        return values
    explicit_entries = [_resolve_keyword_spec(name, specs_by_name) for name in explicit]
    explicit_canonical = {canonical for canonical, _spec in explicit_entries}
    for key in tuple(values):
        if key in explicit:
            continue
        key_canonical, key_spec = _resolve_keyword_spec(key, specs_by_name)
        if key_canonical in explicit_canonical or any(
            _specs_are_mutually_exclusive(key_canonical, key_spec, exp_canonical, exp_spec)
            for exp_canonical, exp_spec in explicit_entries
        ):
            values.pop(key, None)
    return values
