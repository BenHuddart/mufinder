"""Entries for muon-site generation, staging, classification and transition states."""

from __future__ import annotations

from mufinder.domain.models import GENERATION_METHOD_LABELS, ProvenanceRecord
from mufinder.domain.text import plural
from mufinder.services.generation_runs import (
    generation_run_from_provenance,
    run_journal_line,
    run_methods_sentence,
)
from mufinder.services.journal.model import JournalEntry
from mufinder.services.journal.formatting import (
    _charge_state_text,
    _entry,
    _int_param,
    _label_summary,
    _text_param,
)


def _generate_candidates_entry(record: ProvenanceRecord) -> JournalEntry:
    run = generation_run_from_provenance(record.parameters)
    if run is not None:
        body = run_journal_line(run)
    else:
        # Records written before generation runs were recorded keep only the request.
        count = len(record.output_entity_ids)
        method = GENERATION_METHOD_LABELS.get(_text_param(record, "method") or "")
        method_text = f" with '{method}'" if method else ""
        body = f"Generated {plural(count, 'muon site')}{method_text}."
    return _entry(record, stamp_kind="milestone", title="Muon sites generated", body=body)


def _site_labels_text(record: ProvenanceRecord) -> str:
    labels = _label_summary(record.parameters.get("site_labels"))
    return f": {labels}" if labels else ""


def _cluster_positions_entry(record: ProvenanceRecord) -> JournalEntry:
    count = len(record.output_entity_ids)
    anchor = record.parameters.get("anchor_fractional")
    anchor_text = (
        " (" + ", ".join(f"{float(value):.4f}" for value in anchor) + ")"
        if isinstance(anchor, list) and len(anchor) == 3
        else ""
    )
    return _entry(
        record,
        stamp_kind="milestone",
        title="Muon starts clustered",
        body=(
            f"Moved {plural(count, 'generated muon site')} to the symmetry-equivalent "
            f"positions nearest the anchor{anchor_text}{_site_labels_text(record)}."
            f"{_original_positions_text(record)}"
        ),
    )


def _original_positions_text(record: ProvenanceRecord) -> str:
    """Say where the moved starts' original positions are kept.

    The record keeps every one; starts made before generation runs were
    recorded have no run to keep them as well.
    """

    runs = record.parameters.get("generation_run_ids")
    run_count = len(runs) if isinstance(runs, list) else 0
    text = " The original positions are kept in the project's provenance"
    if run_count == 1:
        text += " and with the generation run"
    elif run_count > 1:
        text += f" and with their {run_count} generation runs"
    return f"{text}."


def _stage_sites_entry(record: ProvenanceRecord) -> JournalEntry:
    count = len(record.output_entity_ids)
    return _entry(
        record,
        stamp_kind="milestone",
        title="Muon sites staged for relaxation",
        body=f"Staged {plural(count, 'generated muon site')} for relaxation{_site_labels_text(record)}.",
    )


def _unstage_sites_entry(record: ProvenanceRecord) -> JournalEntry:
    count = len(record.output_entity_ids)
    return _entry(
        record,
        stamp_kind="milestone",
        title="Muon sites unstaged",
        body=(
            f"Returned {plural(count, 'staged muon site')} to generated{_site_labels_text(record)}."
        ),
    )


def _delete_candidates_entry(record: ProvenanceRecord) -> JournalEntry:
    count = len(record.input_entity_ids)
    return _entry(
        record,
        stamp_kind="milestone",
        title="Generated muon sites removed",
        body=f"Removed {plural(count, 'generated muon site')}{_site_labels_text(record)}.",
    )


def _create_analysis_workspace_entry(record: ProvenanceRecord) -> JournalEntry:
    name = _text_param(record, "workspace_name") or "analysis workspace"
    count = _int_param(record, "relaxation_count") or 0
    charge = _text_param(record, "charge_state_label")
    relaxations = f"{charge} relaxation" if charge else "relaxation"
    return _entry(
        record,
        stamp_kind="milestone",
        title="Analysis workspace created",
        body=f"Created '{name}' with {plural(count, relaxations)}.",
    )


def _site_kind_label(raw: str | None) -> str:
    if raw == "transition_state":
        return "transition state"
    if raw == "stopping_site":
        return "stopping site"
    return raw or "site"


def _reclassify_stopping_site_entry(record: ProvenanceRecord) -> JournalEntry:
    name = _text_param(record, "site_name") or "site"
    charge = _charge_state_text(record.parameters.get("charge_state"))
    charge_text = f" ({charge})" if charge else ""
    previous_kind = _site_kind_label(_text_param(record, "previous_kind"))
    target_kind = _site_kind_label(_text_param(record, "target_kind"))
    return _entry(
        record,
        stamp_kind="milestone",
        title="Site reclassified",
        body=f"Reclassified '{name}'{charge_text} from {previous_kind} to {target_kind}.",
    )


def _create_transition_state_entry(record: ProvenanceRecord) -> JournalEntry:
    name = _text_param(record, "site_name") or "transition state"
    charge = _charge_state_text(record.parameters.get("charge_state"))
    charge_text = f" ({charge})" if charge else ""
    return _entry(
        record,
        stamp_kind="milestone",
        title="Transition state created",
        body=f"Created transition state '{name}'{charge_text}.",
    )


def _promote_neb_peak_entry(record: ProvenanceRecord) -> JournalEntry:
    name = _text_param(record, "site_name") or "transition state"
    charge = _charge_state_text(record.parameters.get("charge_state"))
    charge_text = f" ({charge})" if charge else ""
    peak_index = _int_param(record, "peak_image_index")
    image_count = _int_param(record, "image_count")
    if peak_index is not None and image_count:
        source_text = f"NEB image {peak_index + 1} of {image_count}"
    else:
        source_text = "an NEB peak"
    return _entry(
        record,
        stamp_kind="success",
        title="NEB peak promoted to transition state",
        body=f"Promoted {source_text} to transition state '{name}'{charge_text}.",
    )


def _nudge_transition_state_entry(record: ProvenanceRecord) -> JournalEntry:
    name = _text_param(record, "site_name") or "transition state"
    charge = _charge_state_text(record.parameters.get("charge_state"))
    charge_text = f" ({charge})" if charge else ""
    return _entry(
        record,
        stamp_kind="milestone",
        title="Transition state nudged off ridge",
        body=f"Nudged transition state '{name}'{charge_text} along a transverse imaginary mode.",
    )


def _generation_partial_entry(record: ProvenanceRecord) -> JournalEntry:
    requested = _int_param(record, "requested") or 0
    generated = _int_param(record, "generated") or len(record.output_entity_ids)
    return _entry(
        record,
        stamp_kind="warning",
        title="Site generation stopped short",
        body=f"Requested {plural(requested, 'site')} but only generated {generated}.",
    )


def _symmetry_unavailable_entry(record: ProvenanceRecord) -> JournalEntry:
    return _entry(
        record,
        stamp_kind="warning",
        title="Host symmetry not detected",
        body=record.description,
    )


def _promote_uep_candidate_entry(record: ProvenanceRecord) -> JournalEntry:
    source_job_label = _text_param(record, "source_job_label")
    source_text = f" from {source_job_label}" if source_job_label else ""
    return _entry(
        record,
        stamp_kind="success",
        title="UEP point promoted to candidate site",
        body=f"Promoted a UEP analysis point{source_text} into the candidate muon-site list.",
    )


def _generation_detail_lines(record: ProvenanceRecord) -> tuple[str, ...]:
    """The run's inputs and seed, in the words of its methods sentence."""

    run = generation_run_from_provenance(record.parameters)
    return (run_methods_sentence(run),) if run is not None else ()
