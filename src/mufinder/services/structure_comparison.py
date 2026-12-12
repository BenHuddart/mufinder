"""Build a saved comparison table from completed pristine relaxations.

The science layer computes the comparison; this module turns the result into
the values a :class:`~mufinder.domain.models.ComparisonTable` stores. A table
stores values only: each metric's key, raw value, display text and warning,
the column labels and structure ids, the warnings and the parameter
differences. A metric's label, unit, group and tooltip are looked up from
:mod:`mufinder.science.structure_metrics` by key when the table is shown.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from mufinder.castep_io.cell_parser import GEOMETRY_BLOCKS
from mufinder.castep_io.gui_metadata import keyword_unit_in_label
from mufinder.castep_io.input_diff import (
    InputFileKind,
    comparable_block_lines,
    comparable_scalar_value,
    split_input_sections,
)
from mufinder.castep_io.param_parser import parse_param_value
from mufinder.castep_io.schema import KeywordSpec, canonical_keyword_name, get_keyword_spec
from mufinder.castep_io.types import BlockSection, ValueWithUnit
from mufinder.domain.models import ComparisonTable, Job, Structure
from mufinder.domain.text import plural
from mufinder.science.structure_comparison import (
    ComparisonResult,
    DftComparisonInput,
    compare_structures,
)
from mufinder.science.structure_metrics import MetricValue
from mufinder.services.job_paths import (
    job_output_directory as default_job_output_directory,
    job_seed_name as default_job_seed_name,
)
from mufinder.services.project_document import ProjectDocument
from mufinder.services.source_candidates import CompletedPristineJob, quantum_seed_name_for_key

#: What a parameter-difference cell shows when a job leaves the parameter unset.
UNSET_PARAMETER_TEXT = "–"

#: What a parameter-difference cell shows when a job's disk input files are absent
#: and its stored row carries no value for the parameter.
UNAVAILABLE_PARAMETER_TEXT = "Unavailable"

#: Display forms for CASTEP unit tokens, matching ``docs/ui_text.rst``.
_DISPLAY_UNITS: dict[str, str] = {
    "ang": "Å",
    "1/ang": "Å⁻¹",
    "ev": "eV",
    "ev/ang": "eV/Å",
    "ev/ang**2": "eV/Å²",
    "cm-1": "cm⁻¹",
}

#: Maximum number of block lines shown inline before condensing to differing rows.
_MAX_INLINE_BLOCK_LINES = 4

_UNSET = object()
_UNAVAILABLE = object()


@dataclass(frozen=True, slots=True)
class _ExtractedParameter:
    comparable: object
    display: str
    block_lines: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class _JobParameters:
    entries: dict[tuple[InputFileKind, str], _ExtractedParameter]
    disk_files: frozenset[InputFileKind]


def _display_unit(unit: str) -> str:
    cleaned = unit.strip()
    return _DISPLAY_UNITS.get(cleaned.lower(), cleaned)


def _parameter_label(canonical_name: str, spec: KeywordSpec | None) -> tuple[str, bool]:
    """Return ``(display_label, label_includes_default_unit)`` for one keyword."""

    if spec is None:
        return canonical_name.upper(), False
    base = (spec.label or "").strip() or canonical_name.upper()
    if not spec.unit:
        return base, False
    unit_text = _display_unit(spec.unit)
    if keyword_unit_in_label(spec) or f"({unit_text})" in base or f"({spec.unit.strip()})" in base:
        return base, True
    return f"{base} ({unit_text})", True


def _format_number(value: float) -> str:
    return f"{float(value):.12g}"


def _format_scalar_value(
    value: object,
    *,
    spec: KeywordSpec | None,
    label_includes_unit: bool,
) -> str:
    if value is None:
        return UNSET_PARAMETER_TEXT
    if isinstance(value, ValueWithUnit):
        number = _format_number(value.value)
        unit = value.unit.strip()
        if not unit:
            return number
        if (
            label_includes_unit
            and spec is not None
            and spec.unit
            and unit.casefold() == spec.unit.strip().casefold()
        ):
            return number
        return f"{number} {_display_unit(unit)}"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _format_number(value)
    if isinstance(value, (list, tuple)):
        if spec is not None and spec.value_type == "int_triplet":
            try:
                return "×".join(str(int(entry)) for entry in value)
            except (TypeError, ValueError):
                pass
        return ", ".join(str(entry) for entry in value)
    if isinstance(value, dict):
        return ", ".join(f"{key}={entry}" for key, entry in value.items())
    return str(value)


def _format_inline_block(lines: tuple[str, ...]) -> str:
    return "; ".join(lines) if lines else UNSET_PARAMETER_TEXT


def _block_section_lines(block: BlockSection) -> tuple[str, ...]:
    lines: list[str] = []
    if block.unit:
        lines.append(" ".join(str(block.unit).split()))
    for row in block.rows:
        if isinstance(row, (list, tuple)):
            lines.append(" ".join(str(item) for item in row))
        else:
            lines.append(" ".join(str(row).split()))
    return tuple(lines)


def _format_block_displays(
    canonical_name: str,
    per_job_entries: Sequence[_ExtractedParameter | None],
    fallback_texts: Sequence[str],
) -> list[str]:
    """Format a differing block across jobs so every column visibly shows what changed."""

    present_blocks = [
        entry.block_lines
        for entry in per_job_entries
        if entry is not None and entry.block_lines is not None
    ]
    if not present_blocks or max(len(lines) for lines in present_blocks) <= _MAX_INLINE_BLOCK_LINES:
        return [
            _format_inline_block(entry.block_lines)
            if entry is not None and entry.block_lines is not None
            else (entry.display if entry is not None else fallback_text)
            for entry, fallback_text in zip(per_job_entries, fallback_texts, strict=True)
        ]

    # Longer blocks: pick out the row indices that actually differ across present blocks.
    max_rows = max(len(lines) for lines in present_blocks)
    comparable_by_slot: list[tuple[tuple[object, ...], ...] | None] = [
        comparable_block_lines(canonical_name, entry.block_lines)
        if entry is not None and entry.block_lines is not None
        else None
        for entry in per_job_entries
    ]
    present_comparables = [comp for comp in comparable_by_slot if comp is not None]
    differing_indices: list[int] = []
    for index in range(max_rows):
        row_keys = {comp[index] if index < len(comp) else None for comp in present_comparables}
        if len(row_keys) > 1:
            differing_indices.append(index)
    if not differing_indices:
        differing_indices = list(range(min(max_rows, _MAX_INLINE_BLOCK_LINES)))

    shown_indices = list(differing_indices[:_MAX_INLINE_BLOCK_LINES])

    def _render(lines: tuple[str, ...], indices: Sequence[int]) -> str:
        parts = [
            f"row {index + 1}: {lines[index]}"
            if index < len(lines)
            else f"row {index + 1}: {UNSET_PARAMETER_TEXT}"
            for index in indices
        ]
        summary = "; ".join(parts)
        if len(lines) > len(indices) or any(index >= len(lines) for index in indices):
            summary = f"{summary}; … ({plural(len(lines), 'row')})"
        return summary

    # Ensure every pair of jobs with distinct block values produces distinct summaries.
    while True:
        rendered_by_slot = [
            _render(entry.block_lines, shown_indices)
            if entry is not None and entry.block_lines is not None
            else None
            for entry in per_job_entries
        ]
        added_index: int | None = None
        for i in range(len(per_job_entries)):
            comp_i = comparable_by_slot[i]
            if comp_i is None:
                continue
            for j in range(i + 1, len(per_job_entries)):
                comp_j = comparable_by_slot[j]
                if comp_j is None or comp_i == comp_j:
                    continue
                if rendered_by_slot[i] != rendered_by_slot[j]:
                    continue
                for candidate in range(max(len(comp_i), len(comp_j))):
                    if candidate in shown_indices:
                        continue
                    row_i = comp_i[candidate] if candidate < len(comp_i) else None
                    row_j = comp_j[candidate] if candidate < len(comp_j) else None
                    if row_i != row_j:
                        added_index = candidate
                        break
                if added_index is not None:
                    break
            if added_index is not None:
                break
        if added_index is None:
            break
        shown_indices.append(added_index)
        shown_indices.sort()

    displays: list[str] = []
    for entry, fallback_text in zip(per_job_entries, fallback_texts, strict=True):
        if entry is None:
            displays.append(fallback_text)
            continue
        if entry.block_lines is None:
            displays.append(entry.display)
            continue
        displays.append(_render(entry.block_lines, shown_indices))
    return displays


def _read_optional_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _extract_file_parameters_from_text(
    file_kind: InputFileKind,
    text: str,
) -> dict[tuple[InputFileKind, str], _ExtractedParameter]:
    ignored_blocks = GEOMETRY_BLOCKS if file_kind == "cell" else frozenset()
    extracted: dict[tuple[InputFileKind, str], _ExtractedParameter] = {}
    sections = split_input_sections(text, file_kind)
    for name, raw_value in sections.scalars.items():
        spec = get_keyword_spec(file_kind, name)
        _label, label_includes_unit = _parameter_label(name, spec)
        if raw_value == "" and (spec is None or spec.kind == "flag"):
            parsed: object = True
        else:
            try:
                parsed = parse_param_value(raw_value, spec)
            except ValueError:
                parsed = raw_value
            if parsed is None:
                parsed = True if (spec is not None and spec.kind == "flag") else raw_value
        extracted[(file_kind, name)] = _ExtractedParameter(
            comparable=comparable_scalar_value(file_kind, name, parsed),
            display=_format_scalar_value(
                parsed, spec=spec, label_includes_unit=label_includes_unit
            ),
        )
    for name, lines in sections.blocks.items():
        if name in ignored_blocks:
            continue
        extracted[(file_kind, name)] = _ExtractedParameter(
            comparable=("block", comparable_block_lines(name, lines)),
            display=_format_inline_block(lines),
            block_lines=lines,
        )
    return extracted


def _extract_job_parameters(
    job: CompletedPristineJob,
    *,
    document: ProjectDocument | None,
    output_directory: Callable[[Job], Path | None] | None,
    seed_name: Callable[[Job], str] | None,
) -> _JobParameters:
    entries: dict[tuple[InputFileKind, str], _ExtractedParameter] = {}
    disk_files: set[InputFileKind] = set()
    if document is not None and output_directory is not None and seed_name is not None:
        job_record = document.jobs.get(job.job_id)
        directory = output_directory(job_record) if job_record is not None else None
        if job_record is not None and directory is not None:
            seed = seed_name(job_record)
            for file_kind in ("cell", "param"):
                text = _read_optional_text(directory / f"{seed}.{file_kind}")
                if text is not None:
                    entries.update(_extract_file_parameters_from_text(file_kind, text))
                    disk_files.add(file_kind)

    missing_files = frozenset({"cell", "param"}) - disk_files
    if missing_files:
        for key, value in _extract_parameters_from_fallback(job).items():
            if key[0] in missing_files:
                entries[key] = value
    return _JobParameters(entries=entries, disk_files=frozenset(disk_files))


def _resolve_fallback_keyword(raw_name: str) -> tuple[InputFileKind, str, KeywordSpec | None]:
    cell_name = canonical_keyword_name("cell", raw_name)
    cell_spec = get_keyword_spec("cell", cell_name)
    if cell_spec is not None:
        return "cell", cell_name, cell_spec
    param_name = canonical_keyword_name("param", raw_name)
    param_spec = get_keyword_spec("param", param_name)
    if param_spec is not None:
        return "param", param_name, param_spec
    return "param", raw_name.strip().lower(), None


def _extract_parameters_from_fallback(
    job: CompletedPristineJob,
) -> dict[tuple[InputFileKind, str], _ExtractedParameter]:
    values = dict(job.parameter_values)
    if job.fix_all_cell is not None and not any(
        canonical_keyword_name("cell", str(name)) == "fix_all_cell" for name in values
    ):
        values["fix_all_cell"] = bool(job.fix_all_cell)

    extracted: dict[tuple[InputFileKind, str], _ExtractedParameter] = {}
    for raw_name, value in values.items():
        if value is None:
            continue
        file_kind, canonical_name, spec = _resolve_fallback_keyword(str(raw_name))
        if isinstance(value, BlockSection):
            if file_kind == "cell" and canonical_name in GEOMETRY_BLOCKS:
                continue
            lines = _block_section_lines(value)
            extracted[(file_kind, canonical_name)] = _ExtractedParameter(
                comparable=("block", comparable_block_lines(canonical_name, lines)),
                display=_format_inline_block(lines),
                block_lines=lines,
            )
            continue

        normalized: object = value
        if isinstance(value, str) and spec is not None:
            try:
                parsed = parse_param_value(value, spec)
                if parsed is not None:
                    normalized = parsed
            except ValueError:
                pass
        _label, label_includes_unit = _parameter_label(canonical_name, spec)
        extracted[(file_kind, canonical_name)] = _ExtractedParameter(
            comparable=comparable_scalar_value(file_kind, canonical_name, normalized),
            display=_format_scalar_value(
                normalized, spec=spec, label_includes_unit=label_includes_unit
            ),
        )
    return extracted


def parameter_difference_rows(
    jobs: Sequence[CompletedPristineJob],
    *,
    document: ProjectDocument | None = None,
    job_output_directory: Callable[[Job], Path | None] | None = None,
    job_seed_name: Callable[[Job], str] | None = None,
) -> list[dict[str, object]]:
    """One row per CASTEP parameter that differs between ``jobs``, with each job's value.

    Reads each job's rendered ``.cell`` (excluding geometry blocks) and
    ``.param`` files when available on disk, falling back to the row's stored
    ``parameter_values`` and ``fix_all_cell`` when disk files are absent. When
    disk-backed and fallback jobs are mixed, parameters absent from a fallback
    job's stored row are treated as unavailable rather than unset, so workflow
    boilerplate such as ``TASK`` never produces a false difference; genuine
    differences show :data:`UNAVAILABLE_PARAMETER_TEXT` (``"Unavailable"``) for
    any fallback job missing that value and :data:`UNSET_PARAMETER_TEXT`
    (``"–"``) for a disk-backed job that left it unset. Differing parameters
    are labelled with their human-readable
    :attr:`~mufinder.castep_io.schema.KeywordSpec.label` and display unit.
    """

    if len(jobs) < 2:
        return []

    output_dir_fn: Callable[[Job], Path | None] | None = job_output_directory
    seed_name_fn: Callable[[Job], str] | None = job_seed_name
    if document is not None:
        if output_dir_fn is None:

            def _default_dir(job_record: Job) -> Path | None:
                return default_job_output_directory(
                    document,
                    job_record,
                    quantum_seed_name=lambda definition, key: quantum_seed_name_for_key(
                        document, definition, key
                    ),
                )

            output_dir_fn = _default_dir
        if seed_name_fn is None:
            resolved_dir_fn = output_dir_fn

            def _default_seed(job_record: Job) -> str:
                return default_job_seed_name(job_record, resolved_dir_fn)

            seed_name_fn = _default_seed

    per_job = [
        _extract_job_parameters(
            job,
            document=document,
            output_directory=output_dir_fn,
            seed_name=seed_name_fn,
        )
        for job in jobs
    ]

    all_keys = {key for job_params in per_job for key in job_params.entries}
    sort_rows: list[tuple[tuple[str, InputFileKind, str], dict[str, object]]] = []
    for file_kind, canonical_name in all_keys:
        key = (file_kind, canonical_name)
        has_disk_for_file = any(file_kind in job_params.disk_files for job_params in per_job)
        comparables: list[object] = []
        fallback_texts: list[str] = []
        entries_for_key: list[_ExtractedParameter | None] = []
        for job_params in per_job:
            entry = job_params.entries.get(key)
            entries_for_key.append(entry)
            if entry is not None:
                comparables.append(entry.comparable)
                fallback_texts.append(entry.display)
            elif has_disk_for_file and file_kind not in job_params.disk_files:
                comparables.append(_UNAVAILABLE)
                fallback_texts.append(UNAVAILABLE_PARAMETER_TEXT)
            else:
                comparables.append(_UNSET)
                fallback_texts.append(UNSET_PARAMETER_TEXT)

        known_comparables = {value for value in comparables if value is not _UNAVAILABLE}
        if len(known_comparables) <= 1:
            continue

        spec = get_keyword_spec(file_kind, canonical_name)
        label, _includes_unit = _parameter_label(canonical_name, spec)
        if any(entry is not None and entry.block_lines is not None for entry in entries_for_key):
            displays = _format_block_displays(canonical_name, entries_for_key, fallback_texts)
        else:
            displays = [
                entry.display if entry is not None else fallback_text
                for entry, fallback_text in zip(entries_for_key, fallback_texts, strict=True)
            ]
        sort_rows.append(
            ((label.casefold(), file_kind, canonical_name), {"name": label, "values": displays})
        )

    sort_rows.sort(key=lambda item: item[0])
    return [row for _sort_key, row in sort_rows]


def _serialize_metric_values(values: dict[str, MetricValue]) -> dict[str, dict[str, object]]:
    return {
        key: {"value": value.value, "display": value.display, "warning": value.warning}
        for key, value in values.items()
    }


def comparison_result_data(
    result: ComparisonResult,
    *,
    parameter_differences: list[dict[str, object]],
) -> dict[str, object]:
    """The values of ``result`` as ``ComparisonTable.result_data`` stores them."""

    return {
        "experimental_values": _serialize_metric_values(result.experimental_values),
        "dft_columns": [
            {
                "label": column.label,
                "structure_id": str(column.structure_id),
                "warnings": list(column.warnings),
                "supercell_matrix": [
                    [int(entry) for entry in row] for row in column.normalization.supercell_matrix
                ],
                "values": _serialize_metric_values(column.values),
            }
            for column in result.dft_columns
        ],
        "parameter_differences": parameter_differences,
        "warnings": list(result.warnings),
    }


def comparison_inputs(
    document: ProjectDocument, jobs: Sequence[CompletedPristineJob]
) -> list[DftComparisonInput]:
    """The relaxed structures of ``jobs``, skipping a job whose structure is gone."""

    inputs: list[DftComparisonInput] = []
    for job in jobs:
        structure = document.structures.get(job.structure_id)
        if structure is not None:
            inputs.append(
                DftComparisonInput(
                    label=f"DFT ({job.job_label})",
                    structure=structure,
                    structure_id=structure.id,
                )
            )
    return inputs


def build_comparison_table(
    *,
    label: str,
    host: Structure,
    inputs: list[DftComparisonInput],
    jobs: Sequence[CompletedPristineJob],
    document: ProjectDocument | None = None,
    job_output_directory: Callable[[Job], Path | None] | None = None,
    job_seed_name: Callable[[Job], str] | None = None,
) -> ComparisonTable:
    """Compare ``inputs`` against ``host`` and return the unsaved table.

    ``inputs`` are the table's columns, in the order of ``jobs``, as
    :func:`comparison_inputs` returns them. A job whose structure is not among
    them has no column and no part in the parameter differences. Raises
    :class:`ValueError` when the structures cannot be compared.
    """

    result = compare_structures(host, inputs)
    column_structure_ids = {item.structure_id for item in inputs}
    column_jobs = [job for job in jobs if job.structure_id in column_structure_ids]
    return ComparisonTable(
        label=label,
        experimental_structure_id=host.id,
        dft_structure_ids=[item.structure_id for item in inputs],
        dft_labels=[item.label for item in inputs],
        result_data=comparison_result_data(
            result,
            parameter_differences=parameter_difference_rows(
                column_jobs,
                document=document,
                job_output_directory=job_output_directory,
                job_seed_name=job_seed_name,
            ),
        ),
    )


#: The lattice rows of the comparison table, in its order.
LATTICE_METRIC_KEYS = ("a", "b", "c", "alpha", "beta", "gamma", "cell_volume")


@dataclass(frozen=True, slots=True)
class RelaxedCellChange:
    """What a comparison table of a relaxed structure against its start holds.

    ``lattice_before`` and ``lattice_after`` are the table's lattice rows
    (:data:`LATTICE_METRIC_KEYS`) for the two columns, a supercell's read per
    host cell; ``rmsd_A`` and ``max_displacement_A`` its displacement rows; the
    space groups are the texts the table shows (``P4₂/mnm (136)``) and
    ``same_space_group`` its ``Same space group`` row, ``None`` when spglib
    found no group. ``notes`` are the table's warnings about the column.
    """

    lattice_before: dict[str, float]
    lattice_after: dict[str, float]
    rmsd_A: float | None
    max_displacement_A: float | None
    space_group_before: str
    space_group_after: str
    same_space_group: bool | None
    notes: tuple[str, ...] = ()


def relaxed_cell_change(start: Structure, relaxed: Structure, *, label: str) -> RelaxedCellChange:
    """Compare ``relaxed`` with ``start`` as a comparison table of the two would.

    ``label`` is the column's label, ``DFT (<row>)`` in a table. The values are
    the ones :func:`build_comparison_table` stores for that column. Raises
    :class:`ValueError` when the structures cannot be compared.
    """

    data = comparison_result_data(
        compare_structures(
            start,
            [DftComparisonInput(label=label, structure=relaxed, structure_id=relaxed.id)],
        ),
        parameter_differences=[],
    )
    before = data["experimental_values"]
    (column,) = data["dft_columns"]
    after = column["values"]
    prefix = f"{label}: "
    return RelaxedCellChange(
        lattice_before={key: float(before[key]["value"]) for key in LATTICE_METRIC_KEYS},
        lattice_after={key: float(after[key]["value"]) for key in LATTICE_METRIC_KEYS},
        rmsd_A=after["rmsd"]["value"],
        max_displacement_A=after["max_displacement"]["value"],
        space_group_before=str(before["space_group"]["display"]),
        space_group_after=str(after["space_group"]["display"]),
        same_space_group=after["space_group_match"]["value"],
        notes=tuple(warning.removeprefix(prefix) for warning in data["warnings"]),
    )


__all__ = [
    "LATTICE_METRIC_KEYS",
    "RelaxedCellChange",
    "UNAVAILABLE_PARAMETER_TEXT",
    "UNSET_PARAMETER_TEXT",
    "build_comparison_table",
    "comparison_inputs",
    "comparison_result_data",
    "parameter_difference_rows",
    "relaxed_cell_change",
]
