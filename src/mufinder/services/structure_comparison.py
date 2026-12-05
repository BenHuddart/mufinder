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
    read_job_inputs,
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
from mufinder.services.source_candidates import CompletedPristineJob

#: What a parameter-difference cell shows when a job leaves the parameter unset.
UNSET_PARAMETER_TEXT = "–"

#: Display forms for CASTEP unit tokens, matching ``docs/ui_text.rst``.
_DISPLAY_UNITS: dict[str, str] = {
    "ang": "Å",
    "1/ang": "Å⁻¹",
    "ev": "eV",
    "ev/ang": "eV/Å",
    "ev/ang**2": "eV/Å²",
    "cm-1": "cm⁻¹",
}

_ABSENT = object()


@dataclass(frozen=True, slots=True)
class _ExtractedParameter:
    comparable: object
    display: str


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


def _comparable_token(token: str) -> object:
    try:
        return float(token)
    except ValueError:
        return token.casefold()


def _comparable_block_lines(lines: tuple[str, ...]) -> object:
    return (
        "block",
        tuple(tuple(_comparable_token(token) for token in line.split()) for line in lines),
    )


def _comparable_scalar_value(value: object, spec: KeywordSpec | None) -> object:
    if value is None:
        return _ABSENT
    if isinstance(value, ValueWithUnit):
        return ("physical", float(value.value), value.unit.strip().casefold())
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        if spec is not None and spec.unit:
            return ("physical", float(value), spec.unit.strip().casefold())
        return ("number", float(value))
    if isinstance(value, str):
        return ("str", value.strip().casefold())
    if isinstance(value, (list, tuple)):
        if spec is not None and spec.value_type == "int_triplet":
            try:
                return ("triplet", tuple(int(entry) for entry in value))
            except (TypeError, ValueError):
                pass
        return ("seq", tuple(_comparable_scalar_value(entry, None) for entry in value))
    if isinstance(value, dict):
        return (
            "dict",
            tuple(sorted((str(k), _comparable_scalar_value(v, None)) for k, v in value.items())),
        )
    return ("raw", str(value))


def _format_block_summary(name: str, row_count: int) -> str:
    return f"%BLOCK {name.upper()} ({plural(row_count, 'row')})"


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


def _extract_parameters_from_disk(
    job_record: Job,
    *,
    output_directory: Callable[[Job], Path | None],
    seed_name: Callable[[Job], str],
) -> dict[tuple[InputFileKind, str], _ExtractedParameter] | None:
    directory = output_directory(job_record)
    if directory is None:
        return None
    texts = read_job_inputs(directory, seed_name(job_record))
    if texts is None:
        return None

    extracted: dict[tuple[InputFileKind, str], _ExtractedParameter] = {}
    file_inputs: tuple[tuple[InputFileKind, str, frozenset[str]], ...] = (
        ("cell", texts.cell, GEOMETRY_BLOCKS),
        ("param", texts.param, frozenset()),
    )
    for file_kind, text, ignored_blocks in file_inputs:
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
                comparable=_comparable_scalar_value(parsed, spec),
                display=_format_scalar_value(
                    parsed, spec=spec, label_includes_unit=label_includes_unit
                ),
            )
        for name, lines in sections.blocks.items():
            if name in ignored_blocks:
                continue
            extracted[(file_kind, name)] = _ExtractedParameter(
                comparable=_comparable_block_lines(lines),
                display=_format_block_summary(name, len(lines)),
            )
    return extracted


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
                comparable=_comparable_block_lines(lines),
                display=_format_block_summary(value.name, len(value.rows)),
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
            comparable=_comparable_scalar_value(normalized, spec),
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
    ``parameter_values`` and ``fix_all_cell`` when disk files are absent.
    Differing parameters are labelled with their human-readable
    :attr:`~mufinder.castep_io.schema.KeywordSpec.label` and display unit, with
    :data:`UNSET_PARAMETER_TEXT` (``"–"``) for any job that leaves the parameter
    unset.
    """

    if len(jobs) < 2:
        return []

    output_dir_fn: Callable[[Job], Path | None] | None = job_output_directory
    seed_name_fn: Callable[[Job], str] | None = job_seed_name
    if document is not None:
        if output_dir_fn is None:

            def _default_dir(job_record: Job) -> Path | None:
                return default_job_output_directory(document, job_record)

            output_dir_fn = _default_dir
        if seed_name_fn is None:
            resolved_dir_fn = output_dir_fn

            def _default_seed(job_record: Job) -> str:
                return default_job_seed_name(job_record, resolved_dir_fn)

            seed_name_fn = _default_seed

    per_job: list[dict[tuple[InputFileKind, str], _ExtractedParameter]] = []
    for job in jobs:
        disk_entries: dict[tuple[InputFileKind, str], _ExtractedParameter] | None = None
        if document is not None and output_dir_fn is not None and seed_name_fn is not None:
            job_record = document.jobs.get(job.job_id)
            if job_record is not None:
                disk_entries = _extract_parameters_from_disk(
                    job_record,
                    output_directory=output_dir_fn,
                    seed_name=seed_name_fn,
                )
        per_job.append(
            disk_entries if disk_entries is not None else _extract_parameters_from_fallback(job)
        )

    all_keys = {key for entry_map in per_job for key in entry_map}
    sort_rows: list[tuple[tuple[str, InputFileKind, str], dict[str, object]]] = []
    for file_kind, canonical_name in all_keys:
        key = (file_kind, canonical_name)
        comparables = [
            entry_map[key].comparable if key in entry_map else _ABSENT for entry_map in per_job
        ]
        if len(set(comparables)) <= 1:
            continue
        spec = get_keyword_spec(file_kind, canonical_name)
        label, _includes_unit = _parameter_label(canonical_name, spec)
        displays = [
            entry_map[key].display if key in entry_map else UNSET_PARAMETER_TEXT
            for entry_map in per_job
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


__all__ = [
    "UNSET_PARAMETER_TEXT",
    "build_comparison_table",
    "comparison_inputs",
    "comparison_result_data",
    "parameter_difference_rows",
]
