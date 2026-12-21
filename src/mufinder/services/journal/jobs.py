"""Job cards: folding job outcomes into the batch card of their submission, and single-job entries."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Iterable

from mufinder.domain.constants import MEV_PER_EV
from mufinder.domain.enums import EndReason, WorkflowStage
from mufinder.domain.models import ProvenanceRecord
from mufinder.domain.text import execution_target_text, plural
from mufinder.domain.workflows import (
    NUDGED_ELASTIC_BAND_CALC_TYPE,
    QUANTUM_PHONON_CALC_TYPE,
    STAGE_SPECS,
)
from mufinder.services.failure_diagnosis import (
    FAILURE_REASON_SUMMARIES,
    NO_STATED_CAUSE,
    failure_message_line,
)
from mufinder.services.journal.model import JournalEntry, JournalJobRow, JournalJobTable
from mufinder.services.journal.formatting import (
    _WORKFLOW_ROUTES,
    _charge_state_text,
    _entry,
    _float_param,
    _int_param,
    _label_summary,
    _open_label,
    _record_day,
    _text_param,
    _workflow_label,
)
from mufinder.services.journal.configuration import _configuration_parameters_line


#: How a job of each workflow is named before its row label (``pristine
#: relaxation relax_1``). A muon relaxation is named by its charge state when
#: the record has one (``muonium relaxation Random Site 1``).
_JOB_NOUNS: dict[WorkflowStage, str] = {
    stage: spec.job_noun for stage, spec in STAGE_SPECS.items() if spec.job_noun is not None
}


#: The terminal job records and the outcome each one reports, in the order a
#: batch's outcome lists them.
_TERMINAL_OUTCOMES: dict[str, str] = {
    "job_completed": "completed",
    "job_failed": "failed",
    "job_stopped": "stopped",
    "job_cancelled": "cancelled",
}


#: How a card about one job says how it ended.
_OUTCOME_VERBS: dict[str, str] = {
    "completed": "finished",
    "failed": "failed",
    "stopped": "stopped",
    "cancelled": "was cancelled",
}


#: Records after which a job's next outcome no longer belongs to its submission.
_FOLD_BREAKING_ACTIONS = frozenset({"job_reset", "job_continuation"})


#: Workflows whose batch table gives each job's energy and largest force.
_RELAXATION_STAGES = frozenset({WorkflowStage.PRISTINE_RELAXATION, WorkflowStage.MUON_RELAXATION})


def _job_table(entry: JournalEntry) -> JournalJobTable:
    """Per-job rows: each job's status and warnings.

    A relaxation batch also gives each job's largest force and, when two or
    more of its jobs have a total energy, each energy relative to the batch's
    lowest in meV. No other batch's energies or forces compare anything.
    """

    energies = [row.total_energy for row in entry.job_rows if row.total_energy is not None]
    show_energy = entry.relaxation_batch and len(energies) > 1
    lowest = min(energies, default=0.0)
    headers = [entry.job_column, "Status"]
    if show_energy:
        headers.append("ΔE (meV)")
    if entry.relaxation_batch:
        headers.append("Max force (eV/Å)")
    headers.append("Warnings")
    rows = []
    for row in entry.job_rows:
        cells = [row.label, row.status.capitalize()]
        if show_energy:
            cells.append(
                f"{(row.total_energy - lowest) * MEV_PER_EV:.1f}"
                if row.total_energy is not None
                else "—"
            )
        if entry.relaxation_batch:
            cells.append(f"{row.max_force:.3g}" if row.max_force is not None else "—")
        cells.append(str(row.warnings_count) if row.warnings_count else "—")
        rows.append(tuple(cells))
    return JournalJobTable(headers=tuple(headers), rows=tuple(rows))


def _job_description(record: ProvenanceRecord, *, sentence_start: bool = False) -> str:
    """Name a job by its workflow and row label (``pristine relaxation relax_1``).

    A muon relaxation is named by its charge state. Records without a row label
    (older records, and workflows whose rows are not named) give the job's
    label, which keeps its own spelling at the start of a sentence.
    """

    row_label = _text_param(record, "row_label")
    if row_label is None:
        job_label = _text_param(record, "job_label")
        if job_label is not None:
            return job_label
        description = "a calculation"
    else:
        charge = _charge_state_text(record.parameters.get("charge_state"))
        if charge is not None:
            noun = f"{charge} relaxation"
        elif record.workflow_stage is not None:
            noun = _JOB_NOUNS.get(record.workflow_stage, "calculation")
        else:
            noun = "calculation"
        description = f"{noun} {row_label}"
    return description[:1].upper() + description[1:] if sentence_start else description


def _target_text(record: ProvenanceRecord) -> str:
    return execution_target_text(_text_param(record, "execution_target"))


def _submitted_jobs(record: ProvenanceRecord) -> list[Mapping[str, object]]:
    raw_jobs = record.parameters.get("jobs")
    return [job for job in raw_jobs if isinstance(job, dict)] if isinstance(raw_jobs, list) else []


def _job_list_labels(jobs: Sequence[Mapping[str, object]], charges: Sequence[str]) -> list[str]:
    """Name each job by its row. When ``charges`` holds both, each label says its own."""

    labels = [
        str(job.get("row_label") or job.get("label") or job.get("job_label") or "") for job in jobs
    ]
    if len(charges) <= 1:
        return labels
    # One site can be relaxed in both charge states in one batch.
    return [
        f"{label} ({charge})" if (charge := _charge_state_text(job.get("charge_state"))) else label
        for label, job in zip(labels, jobs, strict=True)
    ]


def _charge_states(values: Iterable[object]) -> list[str]:
    """The distinct muon charge states named by ``values``, in first-seen order."""

    charges: list[str] = []
    for value in values:
        charge = _charge_state_text(value)
        if charge is not None and charge not in charges:
            charges.append(charge)
    return charges


def _submission_charges(record: ProvenanceRecord) -> list[str]:
    return _charge_states(
        [
            record.parameters.get("charge_state"),
            *(job.get("charge_state") for job in _submitted_jobs(record)),
        ]
    )


def _submit_jobs_entry(record: ProvenanceRecord) -> JournalEntry:
    jobs = _submitted_jobs(record)
    labels = record.parameters.get("job_labels")
    count = len(labels) if isinstance(labels, list) else _int_param(record, "job_count") or 0
    charges = _submission_charges(record)
    if jobs:
        labels = _job_list_labels(jobs, charges)
    label_text = _label_summary(labels)
    body = f"Submitted {plural(count, 'job')} to run on {_target_text(record)}"
    body += f": {label_text}." if label_text else "."

    return _entry(record, stamp_kind="milestone", title=_launch_title(record, count), body=body)


#: What a batch of each workflow's jobs is called in its card's title, one job and several.
_LAUNCH_NOUNS: dict[WorkflowStage, tuple[str, str]] = {
    WorkflowStage.CONVERGENCE_CUTOFF: ("Cutoff convergence", "Cutoff convergence"),
    WorkflowStage.CONVERGENCE_KPOINT: ("K-point convergence", "K-point convergence"),
    WorkflowStage.PRISTINE_RELAXATION: ("Pristine relaxation", "Pristine relaxations"),
    WorkflowStage.UEP: ("UEP calculation", "UEP calculations"),
    WorkflowStage.MUON_RELAXATION: ("Muon relaxation", "Muon relaxations"),
    WorkflowStage.HYPERFINE_COUPLING: ("Hyperfine calculation", "Hyperfine calculations"),
    WorkflowStage.QUANTUM_CORRECTIONS: ("Phonon calculation", "Phonon calculations"),
    WorkflowStage.ENERGY_BARRIERS: ("NEB calculation", "NEB calculations"),
}


#: Workflows that ran other kinds of job in older projects (a single-point before
#: the phonon job, an LST/QST search before NEB), with the one kind their title names.
_LAUNCH_CALC_TYPES: dict[WorkflowStage, str] = {
    WorkflowStage.QUANTUM_CORRECTIONS: QUANTUM_PHONON_CALC_TYPE,
    WorkflowStage.ENERGY_BARRIERS: NUDGED_ELASTIC_BAND_CALC_TYPE,
}


def _launch_title(record: ProvenanceRecord, count: int) -> str:
    """A batch card's title: ``Pristine relaxation launched``, ``NEB calculations launched``.

    A muon-relaxation batch names its charge states
    (``Muon relaxations launched: positive muon``); a batch from several
    workflows, or from one with no name of its own, is ``Calculations launched``.
    So is a Quantum Corrections or Energy Barriers batch whose record does not
    show every job is a phonon or NEB job, as a record written before job types
    were recorded does not.
    """

    nouns = _LAUNCH_NOUNS.get(record.workflow_stage) if record.workflow_stage else None
    calc_type = _LAUNCH_CALC_TYPES.get(record.workflow_stage) if record.workflow_stage else None
    jobs = _submitted_jobs(record)
    if calc_type is not None and (
        not jobs or any(job.get("calc_type") != calc_type for job in jobs)
    ):
        nouns = None
    if nouns is None:
        return "Calculations launched"
    title = f"{nouns[0] if count == 1 else nouns[1]} launched"
    charges = _submission_charges(record)
    if charges and record.workflow_stage == WorkflowStage.MUON_RELAXATION:
        title += f": {' and '.join(charges)}"
    return title


@dataclass(slots=True)
class _SubmittedBatch:
    """One ``submit_jobs`` record and the latest outcome recorded for each of its jobs."""

    record: ProvenanceRecord
    jobs: dict[str, Mapping[str, object]]
    outcomes: dict[str, ProvenanceRecord] = field(default_factory=dict)
    completions: list[ProvenanceRecord] = field(default_factory=list)
    last_outcome: ProvenanceRecord | None = None


def _submitted_batches(ordered: Iterable[ProvenanceRecord]) -> list[_SubmittedBatch]:
    """Assign time-ordered terminal records to the submission that launched each job.

    A job belongs to its latest submission. A reset or continuation ends that
    until the job is submitted again, so an outcome with no submission behind it
    stands alone. A later outcome replaces an earlier one, as when a stopped
    cluster job reappears and completes, except that a completed job stays
    completed: a late failure keeps its own card and does not reopen the job.
    Records without job ids (older projects, imports) form no batch.
    """

    batches: list[_SubmittedBatch] = []
    current: dict[str, _SubmittedBatch] = {}
    for record in ordered:
        if record.action == "submit_jobs":
            listed = _submitted_jobs(record)
            if listed and all(job.get("job_id") for job in listed):
                jobs = {str(job["job_id"]): job for job in listed}
                batch = _SubmittedBatch(record=record, jobs=jobs)
                batches.append(batch)
                current.update(dict.fromkeys(jobs, batch))
        elif record.job_id is None:
            continue
        elif record.action in _FOLD_BREAKING_ACTIONS:
            current.pop(str(record.job_id), None)
        elif record.action in _TERMINAL_OUTCOMES:
            batch = current.get(str(record.job_id))
            if batch is None:
                continue
            if record.action == "job_completed":
                batch.completions.append(record)
            else:
                earlier = batch.outcomes.get(str(record.job_id))
                if earlier is not None and earlier.action == "job_completed":
                    continue
            batch.outcomes[str(record.job_id)] = record
            batch.last_outcome = record
    return batches


def _batch_outcome_text(batch: _SubmittedBatch) -> str:
    """Say how a batch stands: ``10 of 10 completed``, ``8 completed, 2 failed``."""

    counts = Counter(_TERMINAL_OUTCOMES[record.action] for record in batch.outcomes.values())
    if not counts:
        return ""
    total = len(batch.jobs)
    finished = sum(counts.values())
    if len(counts) == 1:
        outcome, count = counts.popitem()
        return f"{count} of {total} {outcome}"
    text = ", ".join(
        f"{counts[outcome]} {outcome}" for outcome in _TERMINAL_OUTCOMES.values() if counts[outcome]
    )
    return text if finished == total else f"{finished} of {total} finished: {text}"


def _batch_summary(batch: _SubmittedBatch, outcome: str) -> str:
    """The card's line: ``10 sites on this computer, 8 processes each · 10 of 10 completed``."""

    jobs = list(batch.jobs.values())
    if batch.record.workflow_stage == WorkflowStage.MUON_RELAXATION:
        # One site can be relaxed in both charge states in one batch.
        noun = "site" if len(_submission_charges(batch.record)) == 1 else "relaxation"
    else:
        noun = "job"
    text = f"{plural(len(jobs), noun)} on {_target_text(batch.record)}"
    processes = sorted(
        {job["num_processes"] for job in jobs if isinstance(job.get("num_processes"), int)}
    )
    if len(processes) == 1:
        each = " each" if len(jobs) > 1 else ""
        text += f", {plural(processes[0], 'process', 'processes')}{each}"
    elif processes:
        text += f", {processes[0]} to {processes[-1]} processes"
    return f"{text} · {outcome}" if outcome else text


def _batch_entry(batch: _SubmittedBatch, configuration: ProvenanceRecord | None) -> JournalEntry:
    """The submission's card, with the batch's outcome and one row per job.

    ``configuration`` is the workflow's latest configuration at the submission;
    the card's details give the parameters its rows for these jobs share.
    """

    entry = _submit_jobs_entry(batch.record)
    outcome = _batch_outcome_text(batch)
    labels = _job_list_labels(list(batch.jobs.values()), _submission_charges(batch.record))
    rows = tuple(
        _job_row(label, batch.outcomes.get(job_id))
        for label, job_id in zip(labels, batch.jobs, strict=True)
    )
    body = f"{entry.body} {outcome}." if outcome else entry.body
    row_keys = {(str(job.get("row_label")), job.get("charge_state")) for job in batch.jobs.values()}
    line = _configuration_parameters_line(configuration, row_keys) if configuration else ""
    details = [line] if line else []
    for label, job_id in zip(labels, batch.jobs, strict=True):
        completed = batch.outcomes.get(job_id)
        if completed and (note := _text_param(completed, "job_note")):
            details.append(f"{label}: {note}")
    stage = batch.record.workflow_stage
    return replace(
        entry,
        body=body,
        job_rows=rows,
        summary=_batch_summary(batch, outcome),
        detail_lines=tuple(details),
        job_column="Site" if stage == WorkflowStage.MUON_RELAXATION else "Calculation",
        relaxation_batch=stage in _RELAXATION_STAGES,
    )


def _job_row(label: str, outcome: ProvenanceRecord | None) -> JournalJobRow:
    if outcome is None:
        return JournalJobRow(label=label, status="submitted")
    return JournalJobRow(
        label=label,
        status=_TERMINAL_OUTCOMES[outcome.action],
        total_energy=_float_param(outcome, "result_total_energy"),
        max_force=_float_param(outcome, "result_max_force"),
        warnings_count=_int_param(outcome, "warnings_count"),
        failure_reason=_failure_text(outcome) or None,
    )


def _finished_entry(batch: _SubmittedBatch) -> JournalEntry | None:
    """The line under a later day saying a batch finished; ``None`` if it has not."""

    last = batch.last_outcome
    if (
        last is None
        or len(batch.outcomes) < len(batch.jobs)
        or _record_day(last) == _record_day(batch.record)
    ):
        return None
    launch = _submit_jobs_entry(batch.record)
    all_completed = all(record.action == "job_completed" for record in batch.outcomes.values())
    return replace(
        launch,
        timestamp=last.timestamp,
        stamp_kind="success" if all_completed else "warning",
        title=f"Finished: {_batch_outcome_text(batch)}",
        body=f"{launch.title} on {_record_day(batch.record)}.",
    )


def _job_completed_entry(record: ProvenanceRecord) -> JournalEntry:
    return _terminal_job_entry(record, stamp_kind="success", outcome="completed")


def _job_failed_entry(record: ProvenanceRecord) -> JournalEntry:
    return _terminal_job_entry(record, stamp_kind="danger", outcome="failed")


def _job_stopped_entry(record: ProvenanceRecord) -> JournalEntry:
    return _terminal_job_entry(record, stamp_kind="warning", outcome="stopped")


def _job_cancelled_entry(record: ProvenanceRecord) -> JournalEntry:
    return _terminal_job_entry(record, stamp_kind="warning", outcome="cancelled")


def _job_reset_entry(record: ProvenanceRecord) -> JournalEntry:
    clean_text = (
        " and cleaned its directory"
        if bool(record.parameters.get("cleaned_output_directory"))
        else ""
    )
    return _entry(
        record,
        stamp_kind="milestone",
        title="Calculation reset",
        body=f"Reset {_job_description(record)} back to the ready-to-submit state{clean_text}."
        + (
            " Its previous result was removed, to be replaced by the new run."
            if bool(record.parameters.get("removed_result"))
            else ""
        ),
    )


def _job_continuation_entry(record: ProvenanceRecord) -> JournalEntry:
    directory = _text_param(record, "remote_directory")
    preserved = bool(record.parameters.get("preserved_remote_directory")) and bool(directory)
    reuse_text = f" reusing {directory}" if preserved else ""
    return _entry(
        record,
        stamp_kind="milestone",
        title="Calculation continued",
        body=f"Queued {_job_description(record)} for a continuation run{reuse_text}.",
    )


def _job_dismissed_entry(record: ProvenanceRecord) -> JournalEntry:
    return _entry(
        record,
        stamp_kind="milestone",
        title="Calculation dismissed",
        body=f"Dismissed {_job_description(record)} from the Job Dashboard.",
    )


def _dismissals_entry(records: Sequence[ProvenanceRecord]) -> JournalEntry:
    """One card for a run of dismissals; a single dismissal keeps its own wording."""

    if len(records) == 1:
        return _job_dismissed_entry(records[0])
    parameters = [record.parameters for record in records]
    charges = _charge_states(job.get("charge_state") for job in parameters)
    labels = _label_summary(_job_list_labels(parameters, charges))
    stages = {record.workflow_stage for record in records}
    entry = _entry(
        records[0],
        stamp_kind="milestone",
        title="Calculations dismissed",
        body=(
            f"Dismissed {plural(len(records), 'calculation')} from the Job Dashboard"
            f"{f': {labels}' if labels else ''}."
        ),
    )
    stage = records[0].workflow_stage if len(stages) == 1 else None
    return replace(
        entry,
        workflow_label=_workflow_label(stage),
        route=_WORKFLOW_ROUTES.get(stage),
        open_label=_open_label(stage),
        linked_entity_ids=tuple(
            entity
            for record in records
            for entity in (*record.input_entity_ids, *record.output_entity_ids)
        ),
        linked_job_id=None,
    )


def _terminal_job_entry(record: ProvenanceRecord, *, stamp_kind: str, outcome: str) -> JournalEntry:
    charge = _charge_state_text(record.parameters.get("charge_state"))
    title = f"{charge.capitalize()} relaxation {outcome}" if charge else f"Calculation {outcome}"
    summary = _job_summary_text(record)
    verb = _OUTCOME_VERBS[outcome]
    body = f"{_job_description(record, sentence_start=True)} {verb} on {_target_text(record)}."
    if summary:
        body += f" {summary}"
    entry = _entry(record, stamp_kind=stamp_kind, title=title, body=body)
    note = _text_param(record, "job_note")
    return replace(entry, detail_lines=(note,)) if note else entry


def _job_summary_text(record: ProvenanceRecord) -> str:
    """The job's results: its total energy to 0.1 meV and its max force to 3 significant figures."""

    parts: list[str] = []
    total_energy = _float_param(record, "result_total_energy")
    if total_energy is not None:
        parts.append(f"Total energy {total_energy:.4f} eV.")
    max_force = _float_param(record, "result_max_force")
    if max_force is not None:
        parts.append(f"Max force {max_force:.3g} eV/Å.")
    derived_count = _int_param(record, "derived_structure_count")
    if derived_count:
        parts.append(f"Produced {plural(derived_count, 'derived structure')}.")
    warnings_count = _int_param(record, "warnings_count")
    if warnings_count:
        parts.append(f"Recorded {plural(warnings_count, 'warning')}.")
    failure = _failure_text(record)
    if failure:
        parts.append(failure)
    return " ".join(parts)


def _failure_text(record: ProvenanceRecord) -> str:
    """Why a job did not complete: its diagnosed reason and the recorded message.

    Only the line of the message that says what happened is quoted (see
    :func:`~mufinder.services.failure_diagnosis.failure_message_line`).
    """

    parts: list[str] = []
    try:
        parts.append(FAILURE_REASON_SUMMARIES[EndReason(_text_param(record, "failure_reason"))])
    except (KeyError, ValueError):
        pass
    error_message = failure_message_line(
        _text_param(record, "error_message"), fallback="" if parts else NO_STATED_CAUSE
    )
    if error_message:
        sentence = error_message.rstrip(".") + "."
        # A walltime stop records the reason's own summary as its message.
        if sentence not in parts:
            parts.append(sentence)
    return " ".join(parts)
