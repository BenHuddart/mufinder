"""Entries for imports, workflow configurations, adopted defaults and comparison tables."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from mufinder.domain.charge_states import muon_charge_state_label
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import MANUAL_DEFAULT_METHOD, ProvenanceRecord
from mufinder.domain.routes import comparison_route
from mufinder.domain.workflows import CONVERGENCE_SECTION
from mufinder.domain.text import folder_phrase, plural
from mufinder.services.journal.model import JournalEntry
from mufinder.services.journal.formatting import (
    _entry,
    _float_param,
    _grid_text,
    _int_param,
    _label_summary,
    _on_section_page,
    _text_param,
    workflow_label,
)


def _import_structure_entry(record: ProvenanceRecord) -> JournalEntry:
    source_file = _text_param(record, "source_file")
    file_name = Path(source_file).name if source_file else "structure file"
    entry = _entry(
        record,
        stamp_kind="milestone",
        title="Host structure imported",
        body=f"Imported {file_name} into the project and recorded a portable project copy.",
    )
    # The record is stamped with the generation workflow; the structure has its own page.
    return replace(entry, route="host_structure", open_label="Open in Host Structure")


def _import_castep_relaxations_entry(record: ProvenanceRecord) -> JournalEntry:
    """Describe one batch of imported CASTEP relaxations.

    The journal is where a reader learns that some relaxations in this project
    were not run here, so the entry leads with that and surfaces the two things
    most likely to matter later: runs that were skipped, and parameter sources
    that disagreed.
    """

    sites = record.parameters.get("imported_sites")
    imported = len(sites) if isinstance(sites, list) else 0
    skipped_raw = record.parameters.get("skipped")
    skipped = len(skipped_raw) if isinstance(skipped_raw, list) else 0
    source = _text_param(record, "source_folder")
    folder = Path(source).name if source else "a folder"

    conflicts = 0
    if isinstance(sites, list):
        for entry in sites:
            if isinstance(entry, dict) and isinstance(entry.get("conflicts"), list):
                conflicts += len(entry["conflicts"])

    body = (
        f"Imported {plural(imported, 'muon relaxation')} from {folder}. These were run "
        "outside MuFinder; their rows are read-only."
    )
    if skipped:
        body += f" {plural(skipped, 'run was', 'runs were')} skipped."
    if conflicts:
        body += (
            f" {plural(conflicts, 'parameter disagreement was', 'parameter disagreements were')} "
            "resolved in favour of the "
            "value the calculation actually used."
        )

    return _entry(
        record,
        stamp_kind="warning" if (skipped or conflicts) else "milestone",
        title="CASTEP relaxations imported",
        body=body,
    )


def _folder_names(paths: object) -> list[str]:
    """Return the folder names in a record's list of paths."""

    if not isinstance(paths, list):
        return []
    return [Path(str(path)).name for path in paths]


def _remove_imported_relaxations_entry(record: ProvenanceRecord) -> JournalEntry:
    """Describe one removal of imported relaxations.

    Stamped as a warning rather than a milestone: an imported relaxation holds
    the only copy of its results, so its removal is not recoverable from within
    the project the way re-running a native relaxation is.
    """

    labels = record.parameters.get("labels")
    count = len(labels) if isinstance(labels, list) else 0
    body = f"Removed {plural(count, 'imported muon relaxation')} from the project."
    deleted_files = record.parameters.get("deleted_files")
    deleted = _folder_names(record.parameters.get("directories")) if deleted_files else []
    kept = _folder_names(record.parameters.get("kept_directories"))
    undeleted = _folder_names(record.parameters.get("undeleted_directories"))
    # Already relative to the project: a name alone reads the same for every ``..``.
    misplaced = [str(path) for path in record.parameters.get("misplaced_directories") or []]
    if misplaced and not deleted and not kept and not undeleted:
        whose = "Its saved location is" if count == 1 else "Their saved locations are"
        body += (
            f" {whose} not {'its' if count == 1 else 'their'} own, so nothing there was touched."
        )
    elif kept and not deleted and not undeleted and not misplaced:
        whose = "Its" if count == 1 else "Their"
        body += f" {whose} files stay, because another import uses the same folder."
    elif kept or undeleted or misplaced:
        if deleted:
            phrase = folder_phrase("Deleted", deleted)
            body += f" {phrase}, including the archived original input files."
        if undeleted:
            body += f" {folder_phrase('Could not delete', undeleted)}."
        if kept:
            reason = "another import uses it" if len(kept) == 1 else "other imports use them"
            body += f" {folder_phrase('Kept', kept)}, because {reason}."
        if misplaced:
            reason = (
                "its saved location is not its own"
                if len(misplaced) == 1
                else "their saved locations are not their own"
            )
            body += f" {folder_phrase('Left', misplaced)} untouched, because {reason}."
    elif deleted or (deleted_files and "directories" not in record.parameters):
        # A record from before folders were listed says only that they went.
        went = "Its job directory was" if count == 1 else "Their job directories were"
        body += f" {went} deleted, including the archived original input files."
    return _entry(
        record,
        stamp_kind="warning",
        title="Imported relaxations removed",
        body=body,
    )


def _configure_cutoff_entry(record: ProvenanceRecord) -> JournalEntry:
    # Records written before the schema 2 migration may hold the sweep only
    # under the legacy ``cutoff_energies`` key; provenance is never rewritten.
    count = (
        _int_param(record, "configuration_count")
        or _count_sequence(record, "configuration", "sweep_values")
        or _count_sequence(record, "configuration", "cutoff_energies")
    )
    return _entry(
        record,
        stamp_kind="milestone",
        title="Cutoff convergence configured",
        body=f"Prepared a cutoff convergence sweep with {plural(count, 'cutoff value')}.",
    )


def _configure_kpoint_entry(record: ProvenanceRecord) -> JournalEntry:
    count = _int_param(record, "configuration_count") or _count_sequence(
        record, "configuration", "sweep_values"
    )
    return _entry(
        record,
        stamp_kind="milestone",
        title="K-point convergence configured",
        body=f"Prepared a k-point convergence sweep with {plural(count, 'grid value')}.",
    )


def _configured_row_count(record: ProvenanceRecord) -> int:
    """How many rows a row workflow's configuration record prepared."""

    return _int_param(record, "configuration_count") or _count_sequence(
        record, "configuration", "rows"
    )


def _configured_row_labels(record: ProvenanceRecord) -> tuple[str, ...]:
    """The labels of the rows a row workflow's configuration record prepared."""

    configuration = record.parameters.get("configuration")
    rows = configuration.get("rows") if isinstance(configuration, dict) else None
    rows = rows if isinstance(rows, list) else []
    return tuple(str(row.get("label", "")).strip() for row in rows if isinstance(row, dict))


def _configure_pristine_relaxation_entry(record: ProvenanceRecord) -> JournalEntry:
    count = _configured_row_count(record)
    return _entry(
        record,
        stamp_kind="milestone",
        title="Pristine relaxation configured",
        body=f"Prepared {plural(count, 'pristine relaxation')}.",
    )


def _configure_uep_entry(record: ProvenanceRecord) -> JournalEntry:
    count = _configured_row_count(record)
    return _entry(
        record,
        stamp_kind="milestone",
        title="UEP configured",
        body=f"Prepared {plural(count, 'UEP calculation')}.",
    )


def _configure_muon_relaxation_entry(record: ProvenanceRecord) -> JournalEntry | None:
    configuration = record.parameters.get("configuration")
    rows = configuration.get("rows") if isinstance(configuration, dict) else None
    rows = [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []
    if not rows:  # An empty definition prepared nothing, whatever an older project recorded.
        return None
    charge_counts: dict[str, int] = {}
    for row in rows:
        label = muon_charge_state_label(str(row.get("charge_state") or ""))
        charge_counts[label] = charge_counts.get(label, 0) + 1
    body = f"Prepared {plural(len(rows), 'muon relaxation')}"
    if charge_counts:
        body += " (" + ", ".join(f"{count} {label}" for label, count in charge_counts.items()) + ")"
    return _entry(
        record, stamp_kind="milestone", title="Muon relaxations configured", body=f"{body}."
    )


def _configure_hyperfine_coupling_entry(record: ProvenanceRecord) -> JournalEntry:
    count = _count_sequence(record, "configuration", "sources")
    return _entry(
        record,
        stamp_kind="milestone",
        title="Hyperfine Coupling configured",
        body=f"Prepared hyperfine calculations for {plural(count, 'relaxed muon site')}.",
    )


def _configure_quantum_corrections_entry(record: ProvenanceRecord) -> JournalEntry:
    count = _count_sequence(record, "configuration", "sources")
    return _entry(
        record,
        stamp_kind="milestone",
        title="Quantum Corrections configured",
        body=f"Prepared phonon calculations for {plural(count, 'relaxed muon site')}.",
    )


def _configure_energy_barriers_entry(record: ProvenanceRecord) -> JournalEntry:
    count = _count_sequence(record, "configuration", "sources")
    return _entry(
        record,
        stamp_kind="milestone",
        title="Energy Barriers configured",
        body=f"Prepared NEB calculations for {plural(count, 'path')}.",
    )


def _set_active_host_entry(record: ProvenanceRecord) -> JournalEntry:
    label = _text_param(record, "new_host_structure_label")
    if label is None:
        # Records written before the labels were recorded keep them in the description.
        body = record.description.rstrip(".") + "."
    else:
        previous = _text_param(record, "previous_host_structure_label")
        body = f"Made '{label}' the active host structure"
        body += f" in place of '{previous}'." if previous else "."
    return _entry(record, stamp_kind="milestone", title="Active host changed", body=body)


def _recommended_cutoff_entry(record: ProvenanceRecord) -> JournalEntry:
    value = record.parameters.get("recommended_cutoff_energy")
    method = _text_param(record, "recommended_cutoff_method")
    if method == MANUAL_DEFAULT_METHOD:
        return _entry(
            record,
            stamp_kind="milestone",
            title="Default cutoff set manually",
            body=f"Set the project default cutoff to {float(value):.8g} eV by hand.",
        )
    return _entry(
        record,
        stamp_kind="success",
        title="Recommended cutoff adopted",
        body=(
            f"Set the project default cutoff to {float(value):.8g} eV"
            f"{_converged_with_text(record, 'recommended_cutoff_xc_functional')}"
            f"{_criterion_text(record, 'recommended_cutoff', 'the finest cutoff')}."
        ),
    )


def _recommended_kpoint_entry(record: ProvenanceRecord) -> JournalEntry:
    grid = record.parameters.get("recommended_kpoint_grid")
    grid_text = (
        _grid_text([int(component) for component in grid])
        if isinstance(grid, list) and len(grid) == 3
        else None
    ) or "unknown"
    method = _text_param(record, "recommended_kpoint_method")
    if method == MANUAL_DEFAULT_METHOD:
        return _entry(
            record,
            stamp_kind="milestone",
            title="Default k-point grid set manually",
            body=f"Set the project default k-point grid to {grid_text} by hand.",
        )
    return _entry(
        record,
        stamp_kind="success",
        title="Recommended k-point grid adopted",
        body=(
            f"Set the project default k-point grid to {grid_text}"
            f"{_converged_with_text(record, 'recommended_kpoint_xc_functional')}"
            f"{_criterion_text(record, 'recommended_kpoint', 'the densest grid')}."
        ),
    )


def _criterion_text(record: ProvenanceRecord, prefix: str, reference: str) -> str:
    """Name the convergence criterion a default was adopted under, from its tolerances.

    Each quantity in use is converged within its tolerance of the sweep's
    reference point (the finest cutoff, or the densest k-point grid). Empty when
    the record holds no tolerance.
    """

    parts = _threshold_parts(record, prefix)
    if not parts:
        return ""
    joined = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return f": {joined} of {reference}"


def _threshold_parts(record: ProvenanceRecord, prefix: str) -> list[str]:
    """Each tolerance a default was adopted under: ``energy within 0.001 eV/atom``."""

    parts: list[str] = []
    for key, quantity, unit in (
        ("energy_threshold", "energy", "eV/atom"),
        ("force_threshold", "max force", "eV/Å"),
        ("stress_threshold", "max stress", "GPa"),
    ):
        value = _float_param(record, f"{prefix}_{key}")
        if value is not None:
            parts.append(f"{quantity} within {value:g} {unit}")
    return parts


def _cleared_cutoff_entry(record: ProvenanceRecord) -> JournalEntry:
    return _entry(
        record,
        stamp_kind="milestone",
        title="Default cutoff cleared",
        body="Cleared the project default cutoff energy.",
    )


def _cleared_kpoint_entry(record: ProvenanceRecord) -> JournalEntry:
    return _entry(
        record,
        stamp_kind="milestone",
        title="Default k-point grid cleared",
        body="Cleared the project default k-point grid.",
    )


def _converged_with_text(record: ProvenanceRecord, key: str) -> str:
    functional = _text_param(record, key)
    return f" (converged with the {functional} functional)" if functional else ""


def _recommended_xc_functional_entry(record: ProvenanceRecord) -> JournalEntry:
    functional = _text_param(record, "recommended_xc_functional")
    if functional is None:
        entry = _entry(
            record,
            stamp_kind="milestone",
            title="Default XC functional cleared",
            body="Cleared the project default exchange-correlation functional.",
        )
    else:
        entry = _entry(
            record,
            stamp_kind="milestone",
            title="Default XC functional set",
            body=f"Set the project default exchange-correlation functional to {functional}.",
        )
    # The project defaults belong to the convergence tests that establish them.
    return _on_section_page(entry, CONVERGENCE_SECTION)


def _create_comparison_table_entry(record: ProvenanceRecord) -> JournalEntry:
    table_label = _text_param(record, "table_label") or "comparison table"
    count = _int_param(record, "dft_structure_count") or 0
    entry = _entry(
        record,
        stamp_kind="success",
        title="Comparison table created",
        body=f"Created '{table_label}' using {plural(count, 'relaxed DFT structure')}.",
    )
    # A comparison table lives under the Pristine Relaxation page.
    entry = replace(entry, workflow_label=workflow_label(WorkflowStage.PRISTINE_RELAXATION))
    if not record.output_entity_ids:
        return entry
    # The record lists the table itself first, then the structures it compares.
    return replace(
        entry,
        route=comparison_route(record.output_entity_ids[0]),
        open_label=f"Open in '{table_label}'",
    )


def _quantity_text(value: object, default_unit: str) -> str | None:
    """A recorded quantity, either a number or ``{"value": ..., "unit": ...}``, as text."""

    unit = default_unit
    if isinstance(value, dict):
        unit = str(value.get("unit") or default_unit)
        value = value.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return f"{value:g} {unit}"


def _supercell_text(matrix: object) -> str | None:
    """A supercell matrix as ``Supercell 2×2×2``, or by its rows when it is not diagonal."""

    if not isinstance(matrix, list) or len(matrix) != 3:
        return None
    if not all(isinstance(row, list) and len(row) == 3 for row in matrix):
        return None
    if all(matrix[i][j] == 0 for i in range(3) for j in range(3) if i != j):
        return f"Supercell {matrix[0][0]}×{matrix[1][1]}×{matrix[2][2]}"
    rows = "; ".join(" ".join(str(item) for item in row) for row in matrix)
    return f"Supercell [{rows}]"


def _shared_value(
    rows: Sequence[Mapping[str, object]], read: Callable[[Mapping[str, object]], object]
) -> object:
    """What ``read`` gives for every row, or ``None`` when the rows differ or there are none."""

    values = [read(row) for row in rows]
    return values[0] if values and all(value == values[0] for value in values) else None


def _row_parameter(row: Mapping[str, object], key: str) -> object:
    # Older records keep a row's settings under ``params``; provenance is never rewritten.
    values = row.get("parameter_values", row.get("params"))
    return values.get(key) if isinstance(values, dict) else None


def _configuration_parameters_line(
    record: ProvenanceRecord, row_keys: set[tuple[str, object]] | None = None
) -> str:
    """The supercell and the shared parameters a configuration recorded, on one line.

    A row's parameter counts when every row (of the ``(label, charge state)`` pairs
    in ``row_keys``, when given) has the same value. Parameters left at the project
    default are not in the record.
    """

    configuration = record.parameters.get("configuration")
    if not isinstance(configuration, dict):
        return ""
    raw_rows = configuration.get("rows")
    rows = [row for row in raw_rows if isinstance(row, dict)] if isinstance(raw_rows, list) else []
    if row_keys is not None and rows:
        rows = [row for row in rows if (str(row.get("label")), row.get("charge_state")) in row_keys]
        if not rows:
            # These rows are not what the batch ran, so they say nothing about it.
            return ""
    shared = configuration.get("shared_params")
    parameters = dict(shared) if isinstance(shared, dict) else {}
    for key in ("spin_polarized", "xc_functional", "cut_off_energy", "kpoint_mp_grid"):
        value = _shared_value(rows, lambda row, key=key: _row_parameter(row, key))
        if value is not None:
            parameters[key] = value

    parts: list[str | None] = []
    if rows:
        parts.append(_supercell_text(_shared_value(rows, lambda row: row.get("supercell_matrix"))))
    elif record.parameters.get("simulation_cell_mode") == "unit_cell":
        parts.append("Unit cell")
    spin = parameters.get("spin_polarized")
    if isinstance(spin, bool):
        parts.append("spin polarized" if spin else "not spin polarized")
    functional = parameters.get("xc_functional")
    parts.append(str(functional) if functional else None)
    parts.append(_quantity_text(parameters.get("cut_off_energy"), "eV"))
    parts.append(_grid_text(parameters.get("kpoint_mp_grid")))
    return " · ".join(part for part in parts if part)


def _sweep_line(record: ProvenanceRecord) -> str:
    """A convergence sweep's range: ``6 cutoff values: 300 eV to 800 eV``."""

    configuration = record.parameters.get("configuration")
    if not isinstance(configuration, dict):
        return ""
    # Records written before the schema 2 migration keep the cutoffs under their legacy key.
    values = configuration.get("sweep_values") or configuration.get("cutoff_energies")
    if not isinstance(values, list) or not values:
        return ""
    if record.action == "configure_convergence_kpoint":
        noun, first, last = "grid value", _grid_text(values[0]), _grid_text(values[-1])
    else:
        noun = "cutoff value"
        first, last = _quantity_text(values[0], "eV"), _quantity_text(values[-1], "eV")
    if first is None or last is None:
        return ""
    span = first if len(values) == 1 else f"{first} to {last}"
    return f"{plural(len(values), noun)}: {span}"


#: Key, in a ``configure_*`` record, of the name each configured source showed on its
#: page when the record was written, by source key
#: (``ProjectService`` writes it). The Journal names the sources by it; a record
#: without it names them by their stored labels.
SHOWN_SOURCE_NAMES_KEY = "shown_source_names"


def _configuration_detail_lines(record: ProvenanceRecord) -> tuple[str, ...]:
    """Shared parameters and the supercell; a long row list collapses to a count and three names."""

    lines = [_configuration_parameters_line(record), _sweep_line(record)]
    configuration = record.parameters.get("configuration")
    shown = record.parameters.get(SHOWN_SOURCE_NAMES_KEY)
    shown = shown if isinstance(shown, dict) else {}
    if isinstance(configuration, dict):
        for key, noun in (("rows", "row"), ("sources", "source")):
            items = configuration.get(key)
            if isinstance(items, list) and items:
                # A source is named as its page showed it when the record was written;
                # a record from before those names were kept gives its stored label.
                labels = _label_summary(
                    [
                        shown.get(str(item.get("key"))) or item.get("label")
                        for item in items
                        if isinstance(item, dict)
                    ]
                )
                lines.append(
                    f"{plural(len(items), noun)}: {labels}" if labels else plural(len(items), noun)
                )
    return tuple(line for line in lines if line)


def _default_detail_lines(prefix: str) -> Callable[[ProvenanceRecord], tuple[str, ...]]:
    """Details of an adopted default: the tolerances it met and its functional."""

    def build(record: ProvenanceRecord) -> tuple[str, ...]:
        parts = [part[:1].upper() + part[1:] for part in _threshold_parts(record, prefix)]
        functional = _text_param(record, f"{prefix}_xc_functional")
        if functional:
            parts.append(f"Functional {functional}")
        return (" · ".join(parts),) if parts else ()

    return build


def _relaxation_import_detail_lines(record: ProvenanceRecord) -> tuple[str, ...]:
    """The source folder, every skipped run with its reason, and every conflict."""

    lines: list[str] = []
    source = _text_param(record, "source_folder")
    if source:
        lines.append(f"Source folder {source}")
    skipped = record.parameters.get("skipped")
    for item in skipped if isinstance(skipped, list) else []:
        if isinstance(item, dict):
            # Batches imported before runs were named by path recorded an index.
            name = item.get("run", item.get("site_index"))
            lines.append(f"Skipped run {name}: {item.get('reason')}")
    sites = record.parameters.get("imported_sites")
    for site in sites if isinstance(sites, list) else []:
        if isinstance(site, dict) and isinstance(site.get("conflicts"), list):
            lines.extend(f"{site.get('label')}: {conflict}" for conflict in site["conflicts"])
    return tuple(lines)


def _count_sequence(record: ProvenanceRecord, parent_key: str, child_key: str) -> int:
    parent = record.parameters.get(parent_key)
    if not isinstance(parent, dict):
        return 0
    values = parent.get(child_key)
    return len(values) if isinstance(values, list) else 0
