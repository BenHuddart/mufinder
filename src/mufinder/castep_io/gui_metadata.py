"""GUI-focused helpers for workflow-aware CASTEP keyword presentation."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping

from .schema import (
    CASTEP_EXACT_UNIT_DISPLAY_TEXT,
    CASTEP_UNIT_DISPLAY_TEXT,
    FileKind,
    KeywordSpec,
    canonical_keyword_name,
    get_keyword_spec,
    keyword_sort_key,
    keyword_specs,
)
from .types import BlockSection, KeywordAssignment, ValueWithUnit
from .validators import CastepValidationError, validate_geometry_iterations, validate_keyword_value


WORKFLOW_TASK_MAP: dict[str, str] = {
    "convergence_cutoff": "SINGLEPOINT",
    "convergence_kpoint": "SINGLEPOINT",
    "pristine_relaxation": "GEOMETRYOPTIMIZATION",
    "uep": "SINGLEPOINT",
    "muon_generation": "SINGLEPOINT",
    "muon_relaxation": "GEOMETRYOPTIMIZATION",
    "site_analysis": "SINGLEPOINT",
    "magnetic_field": "SINGLEPOINT",
    "hyperfine_coupling": "MAGRES",
    "quantum_corrections": "SINGLEPOINT",
    "energy_barriers": "TRANSITIONSTATESEARCH",
}


def _workflow_matches(workflow_stage: str, configured: tuple[str, ...]) -> bool:
    stage = workflow_stage.strip().lower()
    normalized = {item.strip().lower() for item in configured}
    return "all" in normalized or stage in normalized


def keyword_visible_in_workflow(
    spec: KeywordSpec,
    *,
    workflow_stage: str,
    include_advanced: bool,
) -> bool:
    """Return whether a keyword should be shown in the requested workflow context."""

    if _workflow_matches(workflow_stage, spec.basic_workflows):
        return True
    if include_advanced and _workflow_matches(workflow_stage, spec.advanced_workflows):
        return True
    return False


#: Group headings for keyword categories, in sentence case. A category that is
#: not listed is shown with its underscores as spaces and a capital first letter.
KEYWORD_CATEGORY_LABELS: dict[str, str] = {
    "constraints": "Constraints",
    "electronic": "Electronic",
    "elnes": "ELNES",
    "general": "General",
    "geometry": "Geometry optimisation",
    "io": "Input and output",
    "kpoints": "K-points",
    "magres": "Magnetic resonance",
    "molecular_dynamics": "Molecular dynamics",
    "optics": "Optics",
    "phonon": "Phonons",
    "pseudopotentials": "Species and pseudopotentials",
    "scf": "SCF",
    "spectral": "Spectral",
    "structure": "Structure",
    "symmetry": "Symmetry",
    "tddft": "TDDFT",
    "tssearch": "Transition-state search",
    "wannier": "Wannier functions",
    "workflow": "Workflow",
}


def keyword_category_label(category: str | None) -> str:
    """Return the heading a keyword category is grouped under in the parameter picker."""

    key = (category or "general").strip().lower() or "general"
    if key in KEYWORD_CATEGORY_LABELS:
        return KEYWORD_CATEGORY_LABELS[key]
    text = key.replace("_", " ")
    return text[:1].upper() + text[1:]


def exclusive_partner_names(spec: KeywordSpec) -> tuple[str, ...]:
    """Return the canonical names of the keywords that cannot be set together with ``spec``.

    The partners are the keyword's ``mutually_exclusive_with`` entries, then the
    keywords whose own list names it, then the other members of its
    ``exclusive_group`` in the active schema.
    """

    schema = keyword_specs(spec.file)
    names: list[str] = [
        canonical_keyword_name(spec.file, str(item)) for item in spec.mutually_exclusive_with
    ]
    names.extend(
        name
        for name, other in schema.items()
        if spec.name
        in {canonical_keyword_name(spec.file, str(item)) for item in other.mutually_exclusive_with}
    )
    if spec.exclusive_group:
        names.extend(
            name for name, other in schema.items() if other.exclusive_group == spec.exclusive_group
        )
    return tuple(name for name in dict.fromkeys(names) if name and name != spec.name)


def exclusive_partner_labels(spec: KeywordSpec) -> tuple[str, ...]:
    """Return the labels of the keywords that cannot be set together with ``spec``.

    The partners are those of :func:`exclusive_partner_names`, looked up in the
    active schema for the label; a partner the schema does not list is shown by
    its name.
    """

    schema = keyword_specs(spec.file)
    labels: list[str] = []
    for name in exclusive_partner_names(spec):
        other = schema.get(name)
        labels.append((other.label if other is not None else None) or name.upper())
    return tuple(labels)


#: How the app shows a CASTEP unit, following ``docs/ui_text.rst``. Case-sensitive
#: symbols (such as ``G`` vs ``g``, ``S`` vs ``s``, ``A`` and ``eV/A`` in the
#: geometry table) are matched before case-insensitive aliases. Display only:
#: inputs, parsed values and saved projects keep the unit as CASTEP writes it.
_EXACT_UNIT_DISPLAY_TEXT: dict[str, str] = CASTEP_EXACT_UNIT_DISPLAY_TEXT
_UNIT_DISPLAY_TEXT: dict[str, str] = CASTEP_UNIT_DISPLAY_TEXT


def unit_display_text(unit: str) -> str:
    """Return how the app shows the CASTEP unit token ``unit`` (``1/ang`` as ``Å⁻¹``).

    A token the table does not list is shown as written, trimmed.
    """

    cleaned = unit.strip()
    if cleaned in _EXACT_UNIT_DISPLAY_TEXT:
        return _EXACT_UNIT_DISPLAY_TEXT[cleaned]
    return _UNIT_DISPLAY_TEXT.get(cleaned.lower(), cleaned)


def keyword_unit_in_label(spec: KeywordSpec) -> bool:
    """Return whether the keyword's label names its unit, so its editor need not."""

    if not (spec.unit or "").strip():
        return False
    return (spec.label or "").endswith(f"({unit_display_text(spec.unit or '')})")


def keyword_visible_for_task(spec: KeywordSpec, *, task: str) -> bool:
    """Return whether a keyword should be shown for the effective CASTEP task."""

    if not spec.allowed_tasks:
        return True
    return task.strip().upper() in {item.strip().upper() for item in spec.allowed_tasks}


def keyword_locked_in_workflow(spec: KeywordSpec, *, workflow_stage: str) -> bool:
    """Return whether the workflow controls this keyword outside user editing."""

    return _workflow_matches(workflow_stage, spec.locked_in_workflows)


def infer_task(workflow_stage: str) -> str:
    """Infer CASTEP TASK from the workflow stage."""

    normalized = workflow_stage.strip().lower()
    return WORKFLOW_TASK_MAP.get(normalized, "SINGLEPOINT")


def get_gui_keyword_specs(
    *,
    file: FileKind,
    workflow_stage: str,
    include_advanced: bool = False,
) -> list[KeywordSpec]:
    """Return keyword specs visible for a given workflow and mode."""

    schema = keyword_specs(file)
    visible_names = [
        name
        for name, spec in schema.items()
        if keyword_visible_in_workflow(
            spec,
            workflow_stage=workflow_stage,
            include_advanced=include_advanced,
        )
    ]

    visible_names.sort(key=lambda name: keyword_sort_key(file, name))
    return [schema[name] for name in visible_names]


def get_gui_keyword_specs_for_files(
    *,
    files: Iterable[FileKind],
    workflow_stage: str,
    include_advanced: bool = False,
) -> list[KeywordSpec]:
    """Return visible specs across multiple CASTEP file targets."""

    specs: list[KeywordSpec] = []
    for file in files:
        specs.extend(
            get_gui_keyword_specs(
                file=file,
                workflow_stage=workflow_stage,
                include_advanced=include_advanced,
            )
        )
    return specs


def is_optional_bool_spec(spec: KeywordSpec) -> bool:
    """Return whether ``spec`` is a tri-state optional boolean (Unspecified / True / False)."""

    return spec.widget_hint == "optional_bool"


def normalize_gui_value(spec: KeywordSpec, value: object) -> object:
    """Normalize a GUI value to the structured CASTEP runtime value shape."""

    if value is None and is_optional_bool_spec(spec):
        return None

    if spec.kind == "block":
        if isinstance(value, BlockSection):
            canonical_name = canonical_keyword_name(spec.file, spec.name)
            if value.name == canonical_name:
                return value
            return BlockSection(name=canonical_name, rows=value.rows, unit=value.unit)
        raise ValueError(f"{spec.name} requires a BlockSection value.")

    if spec.value_type in {"physical", "positive_float_with_optional_unit"}:
        if isinstance(value, ValueWithUnit):
            return value
        if spec.unit is not None:
            return ValueWithUnit(float(value), spec.unit)
        return float(value)

    if spec.value_type == "int_triplet":
        parts = tuple(int(component) for component in value)  # type: ignore[arg-type]
        expected = spec.vector_length or 3
        if len(parts) != expected:
            raise ValueError(f"{spec.name} requires exactly {expected} integer components.")
        return parts

    if spec.value_type in {"int", "positive_int", "non_negative_int"}:
        return int(value)

    if spec.value_type in {"float", "number"}:
        return float(value)

    if spec.value_type == "real_vector":
        parts = tuple(float(component) for component in value)  # type: ignore[arg-type]
        expected = spec.vector_length or 3
        if len(parts) != expected:
            raise ValueError(f"{spec.name} requires exactly {expected} numeric components.")
        return parts

    if spec.value_type == "bool":
        return bool(value)

    if spec.value_type == "enum":
        if spec.option_type == "Integer":
            return int(value)
        if spec.option_type in {"Real", "Physical"}:
            return float(value)
        return str(value).strip().upper()

    return value


def make_keyword_assignment(spec: KeywordSpec, value: object) -> KeywordAssignment | None:
    """Build a normalized keyword assignment from a GUI-sourced value."""

    canonical_name = canonical_keyword_name(spec.file, spec.name)

    if spec.kind == "block":
        raise ValueError(f"{spec.name} is a block keyword and cannot become a scalar assignment.")

    if spec.kind == "flag":
        return KeywordAssignment(name=canonical_name, value=None) if bool(value) else None

    if value is None and is_optional_bool_spec(spec):
        return None

    normalized_value = normalize_gui_value(spec, value)
    return KeywordAssignment(name=canonical_name, value=normalized_value)


def make_block_section(spec: KeywordSpec, value: object) -> BlockSection | None:
    """Build a normalized block payload from a GUI-sourced value."""

    if spec.kind != "block":
        raise ValueError(f"{spec.name} is not a block keyword.")
    normalized = normalize_gui_value(spec, value)
    if not isinstance(normalized, BlockSection):
        raise ValueError(f"{spec.name} block normalisation did not return a BlockSection.")
    return normalized


def gui_value_is_active(spec: KeywordSpec, value: object) -> bool:
    """Return whether a GUI value should participate in constraints and output."""

    if value in (None, ""):
        return False
    if spec.kind == "flag":
        return bool(value)
    if spec.value_type == "bool":
        return bool(value)
    return True


def gui_flag_is_explicitly_off(spec: KeywordSpec, value: object) -> bool:
    """Return whether ``value`` turns off a flag that is on by default.

    Only then does an unchecked flag say something absence does not: left out,
    the workflow's enabled default would apply. A flag that is off by default
    has nothing to override, so its unchecked state stays unset.
    """

    return spec.kind == "flag" and value is False and bool(spec.default_value)


def gui_flag_is_unset(spec: KeywordSpec, value: object) -> bool:
    """Return whether an unchecked flag says nothing, so an editor leaves it out."""

    return spec.kind == "flag" and not bool(value) and not gui_flag_is_explicitly_off(spec, value)


def keyword_default_gui_value(name: str) -> object | None:
    """Return the GUI value a keyword left out of a row's parameters runs with.

    That is the keyword's default as its metadata gives it, normalised as the
    parameter dialog shows it: an unchecked flag unless the flag is on by
    default. ``None`` when the keyword is unknown or has no default.
    """

    spec = get_keyword_spec("param", name) or get_keyword_spec("cell", name)
    if spec is None:
        return None
    if spec.kind == "flag":
        return bool(spec.default_value)
    if spec.default_value is None:
        return None
    try:
        return normalize_gui_value(spec, spec.default_value)
    except (TypeError, ValueError):
        return None


def differing_parameter_names(
    rows: Iterable[Mapping[str, object]], *, exclude: Iterable[str] = ()
) -> set[str]:
    """Return the parameters whose value differs between ``rows`` of GUI values.

    A parameter differs when the rows do not all hold the same value for it,
    which includes rows where it is absent. Names in ``exclude`` are never
    reported. Fewer than two rows differ in nothing.
    """

    params = [dict(row) for row in rows]
    if len(params) < 2:
        return set()
    first, *others = params
    names = set().union(*params) - set(exclude)
    missing = object()
    return {
        name
        for name in names
        if any(row.get(name, missing) != first.get(name, missing) for row in others)
    }


def validate_gui_values(
    values: Mapping[str, object],
    specs_by_name: Mapping[str, KeywordSpec],
    *,
    task: str,
    mixed_names: Collection[str] = (),
    check_geometry_iterations: bool = True,
) -> list[str]:
    """Validate a dictionary of GUI-collected keyword values."""

    errors: list[str] = []
    normalized_task = task.strip().upper()
    active_names: set[str] = set()
    normalized: dict[str, object] = {}

    for name, raw_value in values.items():
        if name == "task":
            continue
        spec = specs_by_name.get(name)
        if spec is None:
            continue
        if gui_value_is_active(spec, raw_value):
            active_names.add(name)

        if spec.kind == "flag" and not bool(raw_value):
            continue
        if raw_value is None and is_optional_bool_spec(spec):
            continue

        try:
            normalized_value = normalize_gui_value(spec, raw_value)
            # A saved window on an unselected row need not be valid yet.
            if check_geometry_iterations or spec.name != "geom_convergence_win":
                validate_keyword_value(spec.file, spec.name, normalized_value)
            normalized[spec.name] = normalized_value
        except (TypeError, ValueError, CastepValidationError) as exc:
            errors.append(str(exc))
            continue

        if spec.allowed_tasks and normalized_task not in {
            item.upper() for item in spec.allowed_tasks
        }:
            joined = ", ".join(spec.allowed_tasks)
            tasks = "task" if len(spec.allowed_tasks) == 1 else "tasks"
            errors.append(f"{spec.name} is only available for {tasks}: {joined}.")

    for name in sorted(active_names):
        spec = specs_by_name[name]
        for conflicting_name in spec.mutually_exclusive_with:
            if conflicting_name in active_names and name < conflicting_name:
                errors.append(f"{spec.name} conflicts with {conflicting_name}.")
        for required in spec.requires:
            if required not in active_names:
                errors.append(f"{spec.name} requires {required}.")
        if spec.requires_any_of and not any(
            required in active_names for required in spec.requires_any_of
        ):
            joined = " or ".join(spec.requires_any_of)
            errors.append(f"{spec.name} requires {joined}.")

    # A mixed window is absent from the shared edit. Only the per-row
    # submission check knows which window each row will use.
    if (
        check_geometry_iterations
        and normalized_task == "GEOMETRYOPTIMIZATION"
        and "geom_max_iter" in normalized
        and ("geom_convergence_win" not in values or "geom_convergence_win" in normalized)
        and "geom_convergence_win" not in mixed_names
    ):
        try:
            validate_geometry_iterations(
                normalized.get("geom_max_iter"), normalized.get("geom_convergence_win")
            )
        except CastepValidationError as exc:
            errors.append(str(exc))
    return errors


def default_assignments(specs: Iterable[KeywordSpec]) -> tuple[KeywordAssignment, ...]:
    """Return normalized default assignments for specs that declare defaults."""

    assignments: list[KeywordAssignment] = []
    for spec in specs:
        if spec.default_value is None:
            continue
        assignment = make_keyword_assignment(spec, spec.default_value)
        if assignment is not None:
            assignments.append(assignment)
    return tuple(assignments)
