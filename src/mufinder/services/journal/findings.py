"""Entries for findings, the records of results that conclude a study, and their tables."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from mufinder.domain.constants import MEV_PER_EV
from mufinder.domain.models import ProvenanceRecord
from mufinder.domain.routes import MAGNETIC_FIELDS_POLARISATION_ROUTE
from mufinder.domain.text import format_whole_mev, plural
from mufinder.science.structure_metrics import (
    format_metric_number,
    format_percent_change,
    format_with_change,
    metric_definitions,
    shown_percent_change,
)
from mufinder.services.hyperfine_results import hyperfine_value_texts
from mufinder.services.magnetic_field_settings import phase_sampling_label
from mufinder.services.quantum_results import WARNING_MARK
from mufinder.services.journal.model import JournalEntry, JournalJobTable
from mufinder.services.journal.formatting import (
    _entry,
    _field_vector_text,
    _fractional_position_text,
    _grid_text,
    _int_param,
    _number,
    _significant_text,
    _tesla_text,
    _text_param,
)


def _finding(record: ProvenanceRecord, *, stamp_kind: str, title: str, body: str) -> JournalEntry:
    """An entry marked as a finding (:attr:`JournalEntry.is_finding`); every builder here uses it."""

    return replace(_entry(record, stamp_kind=stamp_kind, title=title, body=body), is_finding=True)


def _group_relaxed_sites_entry(record: ProvenanceRecord) -> JournalEntry:
    name = _text_param(record, "workspace_name") or "analysis workspace"
    site_count = _int_param(record, "site_count") or 0
    distinct = _int_param(record, "distinct_site_count") or 0
    summary = _text_param(record, "grouping_summary")
    body = (
        f"Grouped {plural(site_count, 'relaxed site')} in '{name}' into "
        f"{plural(distinct, 'distinct site')}"
    )
    body += f": {summary}." if summary else "."
    return _finding(record, stamp_kind="success", title="Relaxed sites grouped", body=body)


def _mapping_rows(record: ProvenanceRecord, key: str) -> list[Mapping[str, Any]]:
    raw = record.parameters.get(key)
    return [row for row in raw if isinstance(row, Mapping)] if isinstance(raw, list) else []


def _meV_text(value: float | None) -> str:
    return f"{value * MEV_PER_EV:.1f}" if value is not None else "—"


def _barrier_meV_text(value: object, *, signed: bool = False) -> str | None:
    formatted = format_whole_mev(_number(value), signed=signed, missing="")
    return formatted or None


def _eV_text(value: object) -> str:
    number = _number(value)
    return f"{number:.3f}" if number is not None else "—"


#: How a UEP grouping's method and its parameter read on a card.
_UEP_GROUPING_TEXT: dict[str, tuple[str, str]] = {
    "symmetry_distance": ("Grouped by symmetry within {value:g} Å", "threshold_ang"),
    "legacy_cartesian_hier": ("Grouped within {value:g} Å", "threshold_ang"),
    "hier": ("Hierarchical grouping, t = {value:g}", "clustering_hier_t"),
    "kmeans": ("K-means grouping, k = {value:g}", "clustering_kmeans_k"),
}


def _uep_grouping_text(grouping: object) -> str:
    if not isinstance(grouping, Mapping):
        return ""
    known = _UEP_GROUPING_TEXT.get(str(grouping.get("clustering_method")))
    value = _number(grouping.get(known[1])) if known else None
    return known[0].format(value=value) if known and value is not None else ""


def _uep_minima_entry(record: ProvenanceRecord) -> JournalEntry:
    """``UEP: 3 distinct sites; lowest at (0.000, 0.500, 0.000)``."""

    minima = _mapping_rows(record, "minima")
    count = plural(len(minima), "distinct site")
    position = _fractional_position_text(minima[0].get("fractional_position")) if minima else ""
    body = f"UEP: {count}; lowest at {position}" if position else f"UEP: {count}"
    energies = [
        energy for row in minima if (energy := _number(row.get("minimum_energy_eV"))) is not None
    ]
    lowest = min(energies, default=None)
    rows = tuple(
        (
            str(index),
            _fractional_position_text(row.get("fractional_position")),
            str(row.get("size", "")),
            _meV_text(
                energy - lowest
                if (energy := _number(row.get("minimum_energy_eV"))) is not None
                and lowest is not None
                else None
            ),
        )
        for index, row in enumerate(minima, start=1)
    )
    # A record from before the row was recorded names the search by its job.
    source = _text_param(record, "row_label") or record.parameters.get("job_label")
    lines = [f"Batch search of {source}"]
    starts = _int_param(record, "start_count")
    if starts:
        lines.append(f"{plural(starts, 'optimised start')} grouped")
    if text := _uep_grouping_text(record.parameters.get("grouping")):
        lines.append(text)
    if excluded := _int_param(record, "excluded_count"):
        lines.append(f"{plural(excluded, 'result')} left out as failed or not a minimum")
    if record.parameters.get("includes_zpe"):
        lines.append("Energies include the zero-point energy")
    entry = _finding(record, stamp_kind="success", title="UEP minima found", body=body)
    return replace(
        entry,
        detail_lines=tuple(lines),
        table=JournalJobTable(
            ("Site", "Position", "Starts", "ΔE (meV)"), rows, name="Sites of this batch search"
        ),
    )


def _grouped_site_name(site: Mapping[str, Any]) -> str:
    """A distinct site by its Wyckoff label, else by its site index."""

    label = str(site.get("wyckoff_label") or "").strip()
    return label or f"site {site.get('cluster_index')}"


def _sites_grouped_entry(record: ProvenanceRecord) -> JournalEntry:
    """``Positive muon: 4 distinct sites; lowest 4c, next T_A +112 meV``."""

    sites = _mapping_rows(record, "sites")
    distinct = _int_param(record, "distinct_site_count") or len(sites)
    count = plural(distinct, "distinct site")
    charge = _text_param(record, "charge_state_label")
    body = f"{charge.capitalize()}: {count}" if charge else count[:1].upper() + count[1:]
    if sites:
        body += f"; lowest {_grouped_site_name(sites[0])}"
    if len(sites) > 1:
        body += f", next {_grouped_site_name(sites[1])}"
        step = _number(sites[1].get("relative_energy_ev"))
        if step is not None:
            body += f" +{step * MEV_PER_EV:.0f} meV"
    name = _text_param(record, "workspace_name") or "analysis workspace"
    site_count = _int_param(record, "site_count") or 0
    lines = [f"Grouped {plural(site_count, 'relaxed site')} in '{name}'"]
    if summary := _text_param(record, "grouping_summary"):
        lines.append(summary)
    rows = tuple(
        (
            _grouped_site_name(site),
            _fractional_position_text(site.get("fractional_position")),
            _meV_text(_number(site.get("relative_energy_ev"))),
        )
        for site in sites
    )
    entry = _finding(record, stamp_kind="success", title="Relaxed sites grouped", body=body)
    return replace(
        entry,
        detail_lines=tuple(lines),
        table=(
            JournalJobTable(
                ("Site", "Position", "ΔE (meV)"), rows, name="Distinct sites of this grouping"
            )
            if rows
            else None
        ),
    )


def _field_size_text(values: Sequence[float]) -> str:
    """One value in tesla, or the range when equivalent sites differ, as the table gives each."""

    if not values:
        return "no value"
    low, high = _tesla_text(min(values)), _tesla_text(max(values))
    return f"{high} T" if low == high else f"{low} to {high} T"


def _field_settings_lines(settings: Mapping[str, Any]) -> list[str]:
    """What a field calculation used: its contact term, then its numerical settings."""

    lines = []
    coupling = _number(settings.get("contact_coupling_per_A3"))
    if coupling:
        line = f"Contact coupling {coupling:g} Å⁻³"
        neighbours = _number(settings.get("contact_neighbours"))
        radius = _number(settings.get("contact_radius_A"))
        if neighbours is not None and radius is not None:
            ions = plural(int(neighbours), "nearest magnetic ion", "nearest magnetic ions")
            line += f", shell of {ions} within {radius:g} Å"
        lines.append(line)
    parts = []
    radius_ang = _number(settings.get("radius_ang"))
    cells = _grid_text(settings.get("cells"))
    if radius_ang is not None:
        sphere_text = f"Sphere {radius_ang:g} Å"
        if cells:
            sphere_text += f" ({cells} cells)"
        parts.append(sphere_text)
    elif supercell := _grid_text(settings.get("supercell")):
        parts.append(f"Supercell {supercell}")
    if settings.get("equivalent_sites"):
        parts.append("equivalent sites included")
    if settings.get("distortion_corrected"):
        parts.append("distortion corrected")
    samples = _number(settings.get("phase_samples"))
    if samples:
        text = plural(int(samples), "phase sample")
        if settings.get("phase_sampling"):
            text += f" ({phase_sampling_label(settings['phase_sampling'])})"
        parts.append(text)
    seed = _number(settings.get("phase_sampling_seed"))
    if seed is not None:
        parts.append(f"seed {seed:.0f}")
    if parts:
        lines.append(" · ".join(parts))
    return lines


def _field_calculated_entry(record: ProvenanceRecord) -> JournalEntry:
    """``Field at 4c: 0.4200 T (dipolar + contact)``, or a distribution's RMS."""

    rows = _mapping_rows(record, "results")
    distribution = record.parameters.get("kind") != "commensurate"
    size_key = "total_rms_T" if distribution else "magnitude_T"
    sizes = [value for row in rows if (value := _number(row.get(size_key))) is not None]
    site = _text_param(record, "site_label") or "the muon site"
    terms = record.parameters.get("terms")
    term_text = " + ".join(str(term) for term in terms) if isinstance(terms, list) else ""
    noun = "RMS field" if distribution else "Field"
    body = f"{noun} at {site}: {_field_size_text(sizes)}"
    if term_text:
        body += f" ({term_text})"
    lines = [f"On '{_text_param(record, 'owner_title')}'"]
    if record.parameters.get("estimate"):
        body += "; estimate at an unrelaxed UEP site"
    applied = record.parameters.get("applied_field_T")
    if isinstance(applied, list) and any(_number(value) for value in applied):
        lines.append(f"Applied field {_field_vector_text(applied, entered=True)} T")
    raw_settings = record.parameters.get("settings")
    lines.extend(_field_settings_lines(raw_settings if isinstance(raw_settings, Mapping) else {}))
    for row in rows:
        for message in row.get("not_converged") or ():
            lines.append(str(message))
        if not distribution:
            group_mean = _number(row.get("group_mean_magnitude_T"))
            rep_mag = _number(row.get("magnitude_T"))
            if group_mean is not None and (rep_mag is None or abs(group_mean - rep_mag) > 1e-9):
                label = str(row.get("site_label") or "Group")
                lines.append(
                    f"{label}: representative |B| = {_tesla_text(rep_mag)} T, "
                    f"group mean |B| = {_tesla_text(group_mean)} T"
                    if rep_mag is not None
                    else f"{label}: group mean |B| = {_tesla_text(group_mean)} T"
                )
    vector_key = "mean_T" if distribution else "total_T"
    size_head = "RMS (T)" if distribution else "|B| (T)"
    vector_head = "Mean field (T)" if distribution else "Field (T)"
    table_rows = tuple(
        (
            (
                f"{row.get('site_label') or ''} (×{mult})"
                if isinstance((mult := row.get("multiplicity")), int)
                and not isinstance(mult, bool)
                and mult > 1
                else str(row.get("site_label") or "")
            ),
            _fractional_position_text(row.get("muon_position")),
            _tesla_text(size) if (size := _number(row.get(size_key))) is not None else "—",
            _field_vector_text(row.get(vector_key), size),
        )
        for row in rows
    )
    entry = _finding(record, stamp_kind="success", title="Magnetic field calculated", body=body)
    return replace(
        entry,
        detail_lines=tuple(lines),
        table=JournalJobTable(
            ("Site", "Position", size_head, vector_head), table_rows, name="Field at each site"
        ),
    )


#: How a polarisation geometry is abbreviated in a card's line.
_POLARISATION_GEOMETRIES = {"zero_field": "ZF", "longitudinal": "LF", "transverse": "TF"}


def _polarisation_simulated_entry(record: ProvenanceRecord) -> JournalEntry:
    """``ZF polycrystal simulation from 2 sites``."""

    raw_settings = record.parameters.get("settings")
    settings = raw_settings if isinstance(raw_settings, Mapping) else {}
    geometry = _POLARISATION_GEOMETRIES.get(str(settings.get("geometry")), "Polarisation")
    sample = "polycrystal" if settings.get("polycrystalline") else "single-crystal"
    count = _int_param(record, "site_count") or 0
    body = f"{geometry} {sample} simulation from {plural(count, 'site')}"
    if record.parameters.get("estimate"):
        body += "; estimate at an unrelaxed UEP site"
    lines = [f"Simulation '{_text_param(record, 'title')}'"]
    sources = _mapping_rows(record, "sources")
    if sources:
        lines.append(
            "Fields from "
            + ", ".join(
                f"'{source.get('title')}' (weight {_number(source.get('weight')) or 0.0:g})"
                for source in sources
            )
        )
    parts = []
    end = _number(settings.get("end_time_us"))
    if end is not None:
        parts.append(f"End time {end:g} µs")
    applied_mT = _number(settings.get("applied_field_mT"))
    if applied_mT:
        parts.append(f"applied field {applied_mT:g} mT")
    else:
        added = settings.get("added_applied_field_T")
        if isinstance(added, list) and any(_number(value) for value in added):
            parts.append(f"added field {_field_vector_text(added, entered=True)} T")
    include_nuclear = bool(settings.get("include_nuclear_fields"))
    legacy_from_nuclei = bool(settings.get("sigma_from_nuclear_widths"))
    dynamics_model = settings.get("dynamics_model")
    if include_nuclear:
        parts.append("nuclear dipolar fields")
    if dynamics_model is not None:
        if dynamics_model == "phenomenological":
            for key, name in (("lambda_z_per_us", "λ"), ("sigma_per_us", "σ")):
                value = _number(settings.get(key))
                if value:
                    parts.append(f"{name} {value:g} µs⁻¹")
        elif dynamics_model == "strong_collision":
            value = _number(settings.get("collision_rate_per_us"))
            if value:
                parts.append(f"collision rate {value:g} µs⁻¹")
    else:
        for key, name in (
            ("lambda_z_per_us", "λ"),
            ("sigma_per_us", "σ"),
            ("collision_rate_per_us", "collision rate"),
        ):
            value = _number(settings.get(key))
            if value and not (key == "sigma_per_us" and legacy_from_nuclei):
                parts.append(f"{name} {value:g} µs⁻¹")
        if legacy_from_nuclei:
            parts.append("σ from nuclear widths")
    if parts:
        lines.append(" · ".join(parts))
    warnings = record.parameters.get("warnings")
    lines.extend(str(item) for item in warnings if item) if isinstance(warnings, list) else None
    entry = _finding(record, stamp_kind="success", title="Polarisation simulated", body=body)
    return replace(
        entry,
        workflow_label="Magnetic Fields",
        route=MAGNETIC_FIELDS_POLARISATION_ROUTE,
        open_label="Open in Magnetic Fields",
        detail_lines=tuple(lines),
    )


def _marked_eV_text(row: Mapping[str, Any], key: str) -> str:
    """A comparison row's number, with the mark when its phonon result carries a warning."""

    text = _eV_text(row.get(key))
    return f"{text} {WARNING_MARK}" if row.get("warned") else text


def _quantum_corrected_entry(record: ProvenanceRecord) -> JournalEntry:
    """``ZPE at 4c: 0.680 eV; ordering unchanged``."""

    site = _text_param(record, "site_label") or "the muon site"
    zpe = _eV_text(record.parameters.get("muon_zpe_total_eV"))
    body = f"ZPE at {site}: {zpe} eV"
    if mark := _text_param(record, "zpe_mark"):
        body += f" ({mark})"
    changed = record.parameters.get("ordering_changed")
    if isinstance(changed, bool):
        body += "; ordering changed" if changed else "; ordering unchanged"
    lines = []
    if charge := _text_param(record, "charge_state_label"):
        lines.append(charge.capitalize())
    frequencies = [
        value
        for item in record.parameters.get("mode_frequencies_cm") or ()
        if (value := _number(item)) is not None
    ]
    if frequencies:
        lines.append("Muon modes " + ", ".join(f"{value:.0f}" for value in frequencies) + " cm⁻¹")
    widths = [
        value
        for item in record.parameters.get("mode_widths_A") or ()
        if (value := _number(item)) is not None
    ]
    if widths:
        lines.append("Zero-point widths " + ", ".join(f"{value:.2f}" for value in widths) + " Å")
    w1 = _number(record.parameters.get("w1"))
    phonon_scope = _text_param(record, "phonon_scope")
    is_muon_only = phonon_scope is not None and phonon_scope.lower() == "muon_only"
    is_unrelaxed = bool(
        record.parameters.get("unrelaxed_estimate")
        or record.parameters.get("source_unrelaxed_transition_state")
    )
    if is_muon_only:
        lines.append("Scope: muon only (host atoms frozen)")
    if is_unrelaxed:
        lines.append("Unrelaxed transition-state pre-screen estimate")
    if verdict_label := _text_param(record, "hessian_verdict_label"):
        lines.append(f"Hessian verdict: {verdict_label}")
    if w1 is not None and not is_muon_only:
        # Named and rounded as the Quantum Corrections table's ``w1`` column and its tooltip.
        lines.append(f"Mode-mixing witness w1 {0.0 if round(w1, 3) == 0 else w1:.3f}")
    warnings = [str(item) for item in record.parameters.get("warnings") or () if item]
    lines.extend(warnings)
    lines.extend(str(item) for item in record.parameters.get("ranking_notes") or () if item)
    not_ranked = [str(item) for item in record.parameters.get("not_ranked") or () if item]
    if not_ranked:
        lines.append("Not ranked: " + ", ".join(not_ranked))
    rows = tuple(
        (
            str(row.get("site_label") or ""),
            _eV_text(row.get("relative_energy_eV")),
            _marked_eV_text(row, "zpe_eV"),
            _marked_eV_text(row, "corrected_energy_eV"),
        )
        for row in _mapping_rows(record, "comparison")
    )
    entry = _finding(
        record,
        stamp_kind="warning" if (warnings or is_unrelaxed) else "success",
        title="Zero-point energy calculated",
        body=body,
    )
    return replace(
        entry,
        detail_lines=tuple(lines),
        table=(
            JournalJobTable(
                ("Site", "ΔE (eV)", "ZPE (eV)", "Δ(E + ZPE) (eV)"),
                rows,
                name="Sites compared with their zero-point energies",
                first_number_column=1,
            )
            if len(rows) > 1
            else None
        ),
    )


def _barrier_calculated_entry(record: ProvenanceRecord) -> JournalEntry:
    """``Barrier 4c → T_A: 310 meV``, by the job's name when its sites are not known."""

    start, end = _text_param(record, "start_label"), _text_param(record, "end_label")
    path = f"{start} → {end}" if start and end else _text_param(record, "job_label")
    forward = _barrier_meV_text(record.parameters.get("forward_barrier_eV")) or "—"
    body = f"Barrier {path}: {forward}"
    quantum_forward = _barrier_meV_text(record.parameters.get("forward_quantum_barrier_eV"))
    if quantum_forward is not None:
        body += f" (ZPE-corrected {quantum_forward})"
    parts = []
    if charge := _text_param(record, "charge_state_label"):
        parts.append(charge.capitalize())
    if saddle_label := _text_param(record, "saddle_label"):
        parts.append(f"saddle {saddle_label}")
    reverse = _barrier_meV_text(record.parameters.get("reverse_barrier_eV"))
    if reverse is not None:
        parts.append(f"reverse barrier {reverse}")
    quantum_reverse = _barrier_meV_text(record.parameters.get("reverse_quantum_barrier_eV"))
    if quantum_reverse is not None:
        parts.append(f"reverse ZPE-corrected {quantum_reverse}")
    delta = _barrier_meV_text(record.parameters.get("endpoint_delta_eV"), signed=True)
    if delta is not None:
        parts.append(f"endpoint ΔE {delta}")
    images = _int_param(record, "num_images")
    if images:
        parts.append(plural(images, "image"))
    length = _number(record.parameters.get("path_length_ang"))
    if length is not None:
        parts.append(f"path length {length:.3g} Å")
    detail_lines: list[str] = []
    if parts:
        detail_lines.append(" · ".join(parts))
    raw_notes = record.parameters.get("provenance_notes")
    if isinstance(raw_notes, list):
        detail_lines.extend(str(note).strip() for note in raw_notes if str(note).strip())
    entry = _finding(record, stamp_kind="success", title="Energy barrier calculated", body=body)
    return replace(entry, detail_lines=tuple(detail_lines))


def _hyperfine_calculated_entry(record: ProvenanceRecord) -> JournalEntry:
    """``Hyperfine coupling at 24d · site 1: A_iso 512.34 MHz, contact field 0.4712 T``.

    The numbers read as the ``Hyperfine Jobs`` table shows them.
    """

    texts = hyperfine_value_texts(record.parameters)
    site = _text_param(record, "site_label") or "the muon site"
    body = f"Hyperfine coupling at {site}: A_iso {texts.isotropic_mhz or '—'} MHz"
    if texts.contact_field_T:
        body += f", contact field {texts.contact_field_T} T"
    lines = []
    if charge := _text_param(record, "charge_state_label"):
        lines.append(charge.capitalize())
    if texts.dipolar_mhz:
        lines.append(f"Dipolar principal values {texts.dipolar_mhz} MHz")
    entry = _finding(record, stamp_kind="success", title="Hyperfine coupling calculated", body=body)
    return replace(entry, detail_lines=tuple(lines))


#: The lattice parameters a pristine relaxation's summary names when they changed.
_CELL_PARAMETER_KEYS = ("a", "b", "c", "alpha", "beta", "gamma")


def _pristine_relaxed_entry(record: ProvenanceRecord, *, name_row: bool = False) -> JournalEntry:
    """``Relaxed cell: a +0.30 %, c -0.20 %; space group unchanged``.

    The lattice numbers read as a comparison table of the relaxed structure
    against its start shows them: a lattice parameter whose change rounds to
    ``+0.00 %`` is left out of the summary, and a fixed-cell relaxation says
    ``cell fixed``. The details leave out a lattice line whose value reads the
    same before and after (``Cell unchanged`` when none is left), and give the
    RMSD and largest displacement to three significant figures. ``name_row``
    names the row in the summary (``Relaxed cell of relax_2: …``), for a project
    with more than one pristine relaxation row.
    """

    definitions = {definition.key: definition for definition in metric_definitions()}
    raw_before = record.parameters.get("lattice_before")
    raw_after = record.parameters.get("lattice_after")
    before = raw_before if isinstance(raw_before, Mapping) else {}
    after = raw_after if isinstance(raw_after, Mapping) else {}

    def pair(key: str) -> tuple[float, float] | None:
        old, new = _number(before.get(key)), _number(after.get(key))
        return None if old is None or new is None else (old, new)

    parts = []
    pairs = {key: values for key in _CELL_PARAMETER_KEYS if (values := pair(key)) is not None}
    if record.parameters.get("fixed_cell") is True:
        parts.append("cell fixed")
    elif pairs:
        changes = [
            f"{definitions[key].label} {format_percent_change(new, old)}"
            for key, (old, new) in pairs.items()
            if shown_percent_change(new, old) not in (None, 0.0)
        ]
        parts.append(", ".join(changes) or "lattice unchanged")
    same = record.parameters.get("same_space_group")
    if same is True:
        parts.append("space group unchanged")
    elif same is False:
        old_group = _text_param(record, "space_group_before") or "N/A"
        new_group = _text_param(record, "space_group_after") or "N/A"
        parts.append(f"space group {old_group} → {new_group}")
    row = _text_param(record, "row_label") or _text_param(record, "job_label")
    subject = f"Relaxed cell of {row}" if name_row and row else "Relaxed cell"
    body = f"{subject}: " + "; ".join(parts) if parts else subject

    lines = [f"Pristine relaxation {row}"] if row else []
    lattice_lines = []
    lattice_pairs = [
        (key, values)
        for key in (*_CELL_PARAMETER_KEYS, "cell_volume")
        if (values := pair(key)) is not None
    ]
    for key, (old, new) in lattice_pairs:
        if format_metric_number(old) == format_metric_number(new):
            continue
        definition = definitions[key]
        lattice_lines.append(
            f"{definition.label} ({definition.unit}): {format_metric_number(old)} → "
            f"{format_with_change(new, old)}"
        )
    if lattice_pairs:
        lines.extend(lattice_lines or ["Cell unchanged"])
    for key, parameter in (("rmsd", "rmsd_A"), ("max_displacement", "max_displacement_A")):
        if (value := _number(record.parameters.get(parameter))) is not None:
            definition = definitions[key]
            lines.append(f"{definition.label} ({definition.unit}): {_significant_text(value, 3)}")
    raw_notes = record.parameters.get("notes")
    if isinstance(raw_notes, list):
        lines.extend(str(note).strip() for note in raw_notes if str(note).strip())
    entry = _finding(record, stamp_kind="success", title="Pristine relaxation finished", body=body)
    return replace(entry, detail_lines=tuple(lines))
