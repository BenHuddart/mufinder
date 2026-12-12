"""Building the Journal from provenance records, and the details of an expanded card."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Iterable

from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import ProvenanceRecord
from mufinder.domain.workflows import CONFIGURE_ACTIONS
from mufinder.services.journal.model import (
    JournalDay,
    JournalDetails,
    JournalDocument,
    JournalEntry,
)
from mufinder.services.journal.formatting import _record_day, _text_param, day_label
from mufinder.services.journal.jobs import (
    _batch_entry,
    _dismissals_entry,
    _finished_entry,
    _job_cancelled_entry,
    _job_completed_entry,
    _job_continuation_entry,
    _job_dismissed_entry,
    _job_failed_entry,
    _job_reset_entry,
    _job_stopped_entry,
    _job_table,
    _submit_jobs_entry,
    _submitted_batches,
)
from mufinder.services.journal.findings import (
    _barrier_calculated_entry,
    _field_calculated_entry,
    _group_relaxed_sites_entry,
    _hyperfine_calculated_entry,
    _polarisation_simulated_entry,
    _pristine_relaxed_entry,
    _quantum_corrected_entry,
    _sites_grouped_entry,
    _uep_minima_entry,
)
from mufinder.services.journal.configuration import (
    _cleared_cutoff_entry,
    _cleared_kpoint_entry,
    _configuration_detail_lines,
    _configure_cutoff_entry,
    _configure_energy_barriers_entry,
    _configure_hyperfine_coupling_entry,
    _configure_kpoint_entry,
    _configure_muon_relaxation_entry,
    _configure_pristine_relaxation_entry,
    _configure_quantum_corrections_entry,
    _configure_uep_entry,
    _configured_row_count,
    _configured_row_labels,
    _create_comparison_table_entry,
    _default_detail_lines,
    _import_castep_relaxations_entry,
    _import_structure_entry,
    _recommended_cutoff_entry,
    _recommended_kpoint_entry,
    _recommended_xc_functional_entry,
    _relaxation_import_detail_lines,
    _remove_imported_relaxations_entry,
    _set_active_host_entry,
)
from mufinder.services.journal.sites import (
    _cluster_positions_entry,
    _create_analysis_workspace_entry,
    _create_transition_state_entry,
    _delete_candidates_entry,
    _generate_candidates_entry,
    _generation_detail_lines,
    _generation_partial_entry,
    _nudge_transition_state_entry,
    _promote_neb_peak_entry,
    _promote_uep_candidate_entry,
    _reclassify_stopping_site_entry,
    _stage_sites_entry,
    _symmetry_unavailable_entry,
    _unstage_sites_entry,
)

if TYPE_CHECKING:
    from mufinder.services.project_document import ProjectDocument


def entry_meta_text(entry: JournalEntry) -> str:
    """The right of a card's header: the workflow, if any, and the local time."""

    time_text = entry.timestamp.astimezone().strftime("%H:%M")
    return f"{entry.workflow_label} · {time_text}" if entry.workflow_label else time_text


def entry_details(entry: JournalEntry) -> JournalDetails:
    """The details block of an expanded card, built when the card is first expanded."""

    local = entry.timestamp.astimezone()
    failures = tuple(
        f"{row.label}: {row.failure_reason}" for row in entry.job_rows if row.failure_reason
    )
    return JournalDetails(
        exact_time=f"{day_label(local)} at {local.strftime('%H:%M:%S %Z').strip()}",
        lines=(*entry.detail_lines, *failures),
        job_table=_job_table(entry) if entry.job_rows else entry.table,
    )


def build_journal(project_name: str, records: Iterable[ProvenanceRecord]) -> JournalDocument:
    """Convert structured provenance into a curated journal view model."""

    return JournalDocument(project_name=project_name, days=_group_days(_entries(records)))


def findings_only(journal: JournalDocument) -> JournalDocument:
    """``journal`` with only its findings, in the same order; a day without one is left out."""

    days = (
        replace(day, entries=tuple(entry for entry in day.entries if entry.is_finding))
        for day in journal.days
    )
    return replace(journal, days=tuple(day for day in days if day.entries))


def recent_entries(document: ProjectDocument, limit: int = 5) -> tuple[JournalEntry, ...]:
    """The ``limit`` newest entries of ``document``'s Journal, newest first."""

    if limit <= 0:
        return ()
    journal = build_journal(document.project.name, document.provenance)
    entries = [entry for day in journal.days for entry in day.entries]
    return tuple(reversed(entries[-limit:]))


def _entries(records: Iterable[ProvenanceRecord]) -> list[JournalEntry]:
    """Journal entries for ``records`` in time order; records without one are skipped.

    Completions fold into the card of the submission that launched them, and a
    run of dismissals on one day folds into one card.
    """

    ordered = sorted(records, key=lambda item: item.timestamp)
    batches = _submitted_batches(ordered)
    by_submission = {id(batch.record): batch for batch in batches}
    by_last_outcome = {id(batch.last_outcome): batch for batch in batches if batch.last_outcome}
    folded = {id(record) for batch in batches for record in batch.completions}

    entries: list[JournalEntry] = []
    dismissals: list[ProvenanceRecord] = []
    configurations: dict[WorkflowStage | None, ProvenanceRecord] = {}
    pristine: list[ProvenanceRecord] = []

    def flush_dismissals() -> None:
        if dismissals:
            entries.append(_dismissals_entry(dismissals))
            dismissals.clear()

    for record in ordered:
        if record.action == "job_dismissed":
            if dismissals and _record_day(dismissals[-1]) != _record_day(record):
                flush_dismissals()
            dismissals.append(record)
            continue
        if record.action in _CONFIGURE_ACTIONS:
            configurations[record.workflow_stage] = record
            if record.workflow_stage == WorkflowStage.PRISTINE_RELAXATION:
                pristine.append(record)
        new: list[JournalEntry] = []
        batch = by_submission.get(id(record))
        if batch is not None:
            new.append(_batch_entry(batch, configurations.get(record.workflow_stage)))
        elif record.action == "pristine_relaxed":
            new.append(
                _pristine_relaxed_entry(record, name_row=_pristine_rows(record, pristine) > 1)
            )
        elif id(record) not in folded and (entry := _entry_from_record(record)):
            new.append(entry)
        finished = by_last_outcome.get(id(record))
        if finished is not None and (line := _finished_entry(finished)):
            new.append(line)
        if new:
            flush_dismissals()
            entries.extend(new)
    flush_dismissals()
    return entries


def _pristine_rows(finding: ProvenanceRecord, configurations: Sequence[ProvenanceRecord]) -> int:
    """How many rows the page had when ``finding``'s row was last configured; 0 if unknown.

    The latest Pristine Relaxation configuration that holds the finding's row
    is the one it ran from, so a configuration of another host's rows does not
    count.
    """

    row = _text_param(finding, "row_label")
    if row is None:
        return 0
    configuration = next(
        (record for record in reversed(configurations) if row in _configured_row_labels(record)),
        None,
    )
    return _configured_row_count(configuration) if configuration is not None else 0


def _group_days(entries: Iterable[JournalEntry]) -> tuple[JournalDay, ...]:
    """Group time-ordered ``entries`` under day headings."""

    grouped: dict[str, list[JournalEntry]] = {}
    for entry in entries:
        grouped.setdefault(day_label(entry.timestamp), []).append(entry)
    return tuple(
        JournalDay(date_label=day_key, entries=tuple(day_entries))
        for day_key, day_entries in grouped.items()
    )


def _entry_from_record(record: ProvenanceRecord) -> JournalEntry | None:
    mapping = {
        "import_structure": _import_structure_entry,
        "import_castep_relaxations": _import_castep_relaxations_entry,
        "import_legacy_relaxations": _import_castep_relaxations_entry,
        "remove_imported_relaxations": _remove_imported_relaxations_entry,
        "configure_convergence_cutoff": _configure_cutoff_entry,
        "configure_convergence_kpoint": _configure_kpoint_entry,
        "configure_pristine_relaxation": _configure_pristine_relaxation_entry,
        "configure_uep": _configure_uep_entry,
        "configure_muon_relaxation": _configure_muon_relaxation_entry,
        "configure_hyperfine_coupling": _configure_hyperfine_coupling_entry,
        "configure_quantum_corrections": _configure_quantum_corrections_entry,
        "configure_energy_barriers": _configure_energy_barriers_entry,
        "set_active_host_structure": _set_active_host_entry,
        "set_recommended_cutoff": _recommended_cutoff_entry,
        "set_recommended_kpoint_grid": _recommended_kpoint_entry,
        "set_recommended_xc_functional": _recommended_xc_functional_entry,
        "clear_recommended_cutoff": _cleared_cutoff_entry,
        "clear_recommended_kpoint_grid": _cleared_kpoint_entry,
        "generate_candidates": _generate_candidates_entry,
        "generation_partial": _generation_partial_entry,
        "symmetry_unavailable": _symmetry_unavailable_entry,
        "cluster_candidate_positions": _cluster_positions_entry,
        "stage_muon_relaxation_sites": _stage_sites_entry,
        "unstage_muon_relaxation_sites": _unstage_sites_entry,
        "delete_candidates": _delete_candidates_entry,
        "create_analysis_workspace": _create_analysis_workspace_entry,
        "group_relaxed_sites": _group_relaxed_sites_entry,
        "uep_minima_found": _uep_minima_entry,
        "sites_grouped": _sites_grouped_entry,
        "field_calculated": _field_calculated_entry,
        "polarisation_simulated": _polarisation_simulated_entry,
        "quantum_corrected": _quantum_corrected_entry,
        "barrier_calculated": _barrier_calculated_entry,
        "hyperfine_calculated": _hyperfine_calculated_entry,
        "promote_uep_candidate": _promote_uep_candidate_entry,
        "reclassify_stopping_site": _reclassify_stopping_site_entry,
        "create_transition_state": _create_transition_state_entry,
        "promote_neb_peak": _promote_neb_peak_entry,
        "nudge_transition_state": _nudge_transition_state_entry,
        "submit_jobs": _submit_jobs_entry,
        "job_completed": _job_completed_entry,
        "job_failed": _job_failed_entry,
        "job_stopped": _job_stopped_entry,
        "job_cancelled": _job_cancelled_entry,
        "job_reset": _job_reset_entry,
        "job_continuation": _job_continuation_entry,
        "job_dismissed": _job_dismissed_entry,
        "create_comparison_table": _create_comparison_table_entry,
    }
    builder = mapping.get(record.action)
    if builder is None:
        return None
    entry = builder(record)
    if entry is None:
        return None
    details = _DETAIL_BUILDERS.get(record.action)
    return replace(entry, detail_lines=details(record)) if details else entry


_CONFIGURE_ACTIONS = CONFIGURE_ACTIONS


#: What each kind of record adds to its expanded card, beyond the exact time.
_DETAIL_BUILDERS: dict[str, Callable[[ProvenanceRecord], tuple[str, ...]]] = {
    **dict.fromkeys(_CONFIGURE_ACTIONS, _configuration_detail_lines),
    "set_recommended_cutoff": _default_detail_lines("recommended_cutoff"),
    "set_recommended_kpoint_grid": _default_detail_lines("recommended_kpoint"),
    "generate_candidates": _generation_detail_lines,
    "import_castep_relaxations": _relaxation_import_detail_lines,
    "import_legacy_relaxations": _relaxation_import_detail_lines,
}
