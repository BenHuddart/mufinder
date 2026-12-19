"""How a job reads on the dashboard: its status word, its staleness and its runtime.

:func:`job_status_word` is the one word every job table shows for a job.
:func:`job_status_counts` counts a list of jobs by that word for the Job
Dashboard's summary, and :func:`jobs_in_states` keeps the jobs in the states the
summary is filtered by. An active cluster job's persisted status is only as fresh as the last queue
poll that confirmed it. This module derives a human-readable staleness marker
from the job's monitor metadata (``last_checked_at``) and the current cluster
connection state, so the dashboard can distinguish "still queued" from "not
checked recently" without inventing a new ``JobStatus``.
:func:`parse_scheduler_elapsed_seconds` reads the scheduler's elapsed time a
running cluster job's runtime cell counts on from. :func:`job_is_imported` and
:func:`job_resumes_from_checkpoint` say how a job may be run again.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from enum import StrEnum

from mufinder.domain.constants import IMPORTED_JOB_TAG
from mufinder.domain.enums import EndReason, JobActivity, JobStatus
from mufinder.domain.models import Job
from mufinder.domain.text import plural, quote_control
from mufinder.domain.workflows import calc_type_spec, stage_spec

STALENESS_THRESHOLD_SECONDS = 180
"""Age beyond which a last check counts as stale (three 60 s poll cycles)."""

#: Marker of an active cluster job whose cluster is not connected.
DISCONNECTED_MARKER = "cluster disconnected"
#: Marker of an active cluster job that has no scheduler job ID.
NO_JOB_ID_MARKER = "no scheduler job ID was recorded"
#: Start of the note on a job whose submission closing MuFinder cut off.
SUBMISSION_CUT_OFF_NOTE = "Its submission was cut off while MuFinder was closing"


def submission_cut_off_message(job: Job) -> str:
    """Return the note for a job whose submission closing MuFinder cut off.

    Whether the scheduler took the job is unknown, so the note says where it
    may be running.
    """

    cluster = (job.execution_target or "").strip() or "the cluster"
    return f"{SUBMISSION_CUT_OFF_NOTE}; it may be running on {cluster}."


def submission_was_cut_off(job: Job) -> bool:
    """Return whether an ended ``job`` carries the note that closing cut its submission off.

    The scheduler may have taken such a job, so its output may be on its cluster.
    """

    return (job.error_message or "").startswith(SUBMISSION_CUT_OFF_NOTE)


#: End reasons under which an ended job reads ``stopped`` rather than ``failed``:
#: something outside the calculation stopped it.
STOPPED_END_REASONS = frozenset({EndReason.WALLTIME, EndReason.INTERRUPTED})


def job_status_word(job: Job) -> str:
    """Return the status word the dashboard and workflow tables show for ``job``.

    An active job reads as its activity (``submitting``, ``queued``,
    ``running``, ``retrieving``). An ended job reads ``cancelled``, ``stopped``
    when :data:`STOPPED_END_REASONS` holds its reason, and ``failed``
    otherwise. Every other job reads as its state.
    """

    if job.status == JobStatus.ACTIVE:
        return str(job.activity or job.status)
    if job.status == JobStatus.ENDED:
        if job.end_reason == EndReason.CANCELLED:
            return "cancelled"
        return "stopped" if job.end_reason in STOPPED_END_REASONS else "failed"
    return str(job.status)


#: The status words of a job that is queued or running (:func:`job_status_word`).
ACTIVE_JOB_STATUS_WORDS = frozenset({str(JobStatus.ACTIVE), *(str(item) for item in JobActivity)})


def row_status_word(job: Job | None, *, ready_status: str = "ready") -> str:
    """Return the status a workflow table row shows for its job.

    A row with no job, or whose job is ``defined`` (staged or reset, never
    run), reads ``ready_status``; every other row reads :func:`job_status_word`.
    """

    if job is None or job.status == JobStatus.DEFINED:
        return ready_status
    return job_status_word(job)


class OwnerDisposition(StrEnum):
    """Where one calculation stands with the page that owns it, for a page that only reads it.

    The owner queries (a transition state's relaxation, a site's muon Hessian, a
    hop's NEB band) each give one of these, with the owner's job.
    """

    #: The owner has no row and no job for it.
    MISSING = "missing"
    #: The owner has a row for it, or a job written but not submitted.
    STAGED = "staged"
    #: Its job is queued, running or being retrieved.
    ACTIVE = "active"
    #: Its job finished and its result applies as it stands.
    USABLE = "usable"
    #: Its result was computed on an earlier geometry, or the records cannot confirm which.
    STALE = "stale"
    #: Its job failed, stopped or was cancelled.
    ENDED = "ended"
    #: A result exists in another scope than the one asked for.
    DIFFERENT_SCOPE = "different_scope"
    #: It cannot be run as things stand; the query says why.
    INELIGIBLE = "ineligible"


def owner_disposition_for_job(job: Job) -> OwnerDisposition:
    """Return what ``job``'s state alone says: staged, active, ended or (completed) usable."""

    if job.status == JobStatus.ACTIVE:
        return OwnerDisposition.ACTIVE
    if job.status == JobStatus.ENDED:
        return OwnerDisposition.ENDED
    if job.status == JobStatus.COMPLETED:
        return OwnerDisposition.USABLE
    return OwnerDisposition.STAGED


#: The order the Job Dashboard's summary gives its counts in: active states, then ended ones.
JOB_SUMMARY_STATE_ORDER = (
    "running",
    "queued",
    "submitting",
    "retrieving",
    "failed",
    "stopped",
    "cancelled",
)


def job_status_counts(
    jobs: Iterable[Job], *, always: Iterable[str] = ()
) -> tuple[tuple[str, int], ...]:
    """Return how many of ``jobs`` read as each status word, as ``(word, count)`` pairs.

    The words are those of :func:`job_status_word`, in
    :data:`JOB_SUMMARY_STATE_ORDER`; a word outside that order follows it,
    alphabetically. A word no job reads as is left out, so no jobs give ``()``,
    unless it is one of ``always`` (the states the dashboard is filtered by),
    which get a pair even at count 0, in the same order.
    """

    counts = Counter(job_status_word(job) for job in jobs)
    shown = {word for word, count in counts.items() if count} | {str(word) for word in always}
    ordered = [word for word in JOB_SUMMARY_STATE_ORDER if word in shown]
    ordered += sorted(word for word in shown if word not in JOB_SUMMARY_STATE_ORDER)
    return tuple((word, counts[word]) for word in ordered)


def jobs_in_states(jobs: Iterable[Job], words: Iterable[str]) -> list[Job]:
    """Return the jobs of ``jobs`` whose :func:`job_status_word` is one of ``words``, in order.

    No ``words`` keep every job: an unfiltered dashboard lists them all.
    """

    wanted = {str(word) for word in words}
    if not wanted:
        return list(jobs)
    return [job for job in jobs if job_status_word(job) in wanted]


def is_cluster_job(job: Job) -> bool:
    """Return True when the job targets a cluster rather than local execution.

    A blank/empty ``execution_target`` or the literal ``"local"``
    (case-insensitively) means local execution; anything else names a cluster.
    """

    target = (job.execution_target or "").strip()
    return bool(target) and target.casefold() != "local"


def job_where_text(job: Job) -> str:
    """Return where the job runs: ``local`` or the cluster's name, such as ``SCARF``."""

    return job.execution_target.strip() if is_cluster_job(job) else "local"


def job_scheduler_id_text(job: Job) -> str:
    """Return a cluster job's scheduler job ID, such as ``4127731``, or ``""`` when it has none."""

    return (job.remote_job_id or "").strip() if is_cluster_job(job) else ""


def _age_seconds(now: datetime, then: datetime) -> float:
    # Stamps written by older builds may be naive; treat them as UTC, the
    # convention used by mufinder.domain.models.utc_now.
    if then.tzinfo is None:
        then = then.replace(tzinfo=UTC)
    return (now - then).total_seconds()


def job_staleness(
    job: Job,
    *,
    now: datetime,
    cluster_connected: bool,
    marker: str | None = None,
    submitting: bool = False,
    threshold_seconds: int = STALENESS_THRESHOLD_SECONDS,
) -> str | None:
    """Return a short reason the job's displayed status may be out of date.

    Only active cluster jobs can be stale; everything else returns ``None``.
    ``cluster_connected`` must describe the cluster *this job* targets: pass
    ``connected_cluster_name == job.execution_target``, not merely "some
    cluster is connected". ``marker`` is the note the job's last check left
    when it could not confirm the job (see
    :class:`~mufinder.services.job_reconcile.Decision`); it outranks the age
    of the last check, because that check did happen. ``submitting`` says a
    submit request for the job has not answered yet: such a job has no
    scheduler job ID by design and is not stale.
    """

    if job.status != JobStatus.ACTIVE or not is_cluster_job(job):
        return None
    if not cluster_connected:
        return DISCONNECTED_MARKER
    if submitting:
        return None
    if marker:
        return marker
    if not (job.remote_job_id or "").strip():
        return NO_JOB_ID_MARKER
    if job.last_checked_at is not None:
        age = _age_seconds(now, job.last_checked_at)
        if age > threshold_seconds:
            return f"not checked for {int(age // 60)} min"
        return None
    if job.submitted_at is not None and _age_seconds(now, job.submitted_at) > threshold_seconds:
        return "not checked since submission"
    return None


#: Failure reasons under which a cluster job's output was never brought back.
_UNRETRIEVED_OUTPUT_REASONS = frozenset({EndReason.OUTPUT_UNAVAILABLE, EndReason.INTERRUPTED})


def has_unretrieved_cluster_output(job: Job) -> bool:
    """Return whether ended cluster ``job`` may still have state to fetch from its cluster.

    True for an ended cluster job that kept its remote folder and whose
    recorded cause is a failed retrieval or MuFinder losing track of it, whose
    submission closing MuFinder cut off and no check has answered for since
    (:func:`cut_off_submission_unanswered`), whose result could not be
    recorded (:func:`result_not_recorded`), or that was cancelled without its
    scheduler being told (:func:`cancel_not_sent_to_cluster`). The calculation
    may have finished, or may still be running, out of MuFinder's sight, so a
    check is worth trying before the job is resubmitted or dismissed.
    """

    return (
        job.status == JobStatus.ENDED
        and is_cluster_job(job)
        and (
            job.end_reason in _UNRETRIEVED_OUTPUT_REASONS
            or cut_off_submission_unanswered(job)
            or result_not_recorded(job)
            or cancel_not_sent_to_cluster(job)
        )
        and bool((job.remote_directory or "").strip())
    )


#: Start of the failure message for a finished job whose result could not be stored.
RESULT_NOT_RECORDED_PREFIX = (
    "The job's output was retrieved, but MuFinder could not record the result"
)

#: Monitor source of a job whose submission closing MuFinder cut off.
SUBMISSION_CUT_OFF_SOURCE = "submission"
#: Monitor source of a cluster job cancelled in the project without the scheduler being told.
CANCEL_NOT_SENT_SOURCE = "cancelled_in_project"
#: Monitor message stamped beside :data:`CANCEL_NOT_SENT_SOURCE`.
CANCEL_NOT_SENT_MESSAGE = "cancelled in the project only; the scheduler was not told"


def result_not_recorded(job: Job) -> bool:
    """Return whether ended ``job`` finished but MuFinder could not record its result.

    Its output was retrieved and building or storing the result raised, so
    checking it again can record the result without running it again.
    """

    return job.status == JobStatus.ENDED and (job.error_message or "").startswith(
        RESULT_NOT_RECORDED_PREFIX
    )


def cancel_not_sent_to_cluster(job: Job) -> bool:
    """Return whether cluster ``job`` was cancelled in the project without the scheduler being told.

    Such a job may still be queued or running on its cluster. The stamp is its
    monitor source (:data:`CANCEL_NOT_SENT_SOURCE`); a check that gets an
    answer about the job replaces it, which settles the question.
    """

    return (
        job.status == JobStatus.ENDED
        and job.end_reason == EndReason.CANCELLED
        and is_cluster_job(job)
        and job.last_status_source == CANCEL_NOT_SENT_SOURCE
    )


def cut_off_submission_unanswered(job: Job) -> bool:
    """Return whether ended cluster ``job``'s cut-off submission still awaits a check's answer.

    The scheduler may have taken the job (:func:`submission_was_cut_off`). The
    monitor source :data:`SUBMISSION_CUT_OFF_SOURCE` stays until a check gets
    an answer about the job, which replaces it and settles the question; the
    note stays in the job's message.
    """

    return (
        job.status == JobStatus.ENDED
        and is_cluster_job(job)
        and submission_was_cut_off(job)
        and job.last_status_source == SUBMISSION_CUT_OFF_SOURCE
    )


def awaits_cluster_answer(job: Job) -> bool:
    """Return whether ended cluster ``job`` may still be on its cluster until a check answers.

    A job cancelled without its scheduler being told, or whose submission
    closing MuFinder cut off. Its monitor stamp says so, and a check keeps it
    until the check has an answer about the job.
    """

    return cancel_not_sent_to_cluster(job) or cut_off_submission_unanswered(job)


def cancellation_confirmed(job: Job) -> bool:
    """Return whether ``job``, whose cancel was asked for, is known to be neither queued nor running.

    It is no longer active, and it does not await a check's answer
    (:func:`awaits_cluster_answer`): a cluster job cancelled in the project
    only may still be on its cluster.
    """

    return job.status != JobStatus.ACTIVE and not awaits_cluster_answer(job)


def active_submission_cut_off(job: Job) -> bool:
    """Return whether active cluster ``job``'s submission was cut off while closing."""

    return (
        job.status == JobStatus.ACTIVE
        and is_cluster_job(job)
        and job.last_status_source == SUBMISSION_CUT_OFF_SOURCE
        and (job.last_status_message or "").startswith(SUBMISSION_CUT_OFF_NOTE)
        and bool((job.remote_directory or "").strip())
    )


def offers_check_now(job: Job) -> bool:
    """Return whether ``job``'s dashboard row offers ``Check now``.

    True for ended cluster jobs with state left to fetch
    (:func:`has_unretrieved_cluster_output`), for an active cluster job stuck
    retrieving its output, and for an active cluster job whose submission
    closing MuFinder cut off (:func:`active_submission_cut_off`), whenever the
    job has a remote folder.
    """

    if has_unretrieved_cluster_output(job):
        return True
    if job.status != JobStatus.ACTIVE or not is_cluster_job(job):
        return False
    if not (job.remote_directory or "").strip():
        return False
    return job.activity == JobActivity.RETRIEVING or active_submission_cut_off(job)


def check_now_reason(job: Job) -> str:
    """Return why ``job``'s row offers ``Check now``, in the words the status tooltip uses.

    Empty unless :func:`offers_check_now` holds through one of the cases a
    failure reason does not explain: an active job retrieving output, a cut-off
    submission (active or cancelled), a cancel the scheduler was not told
    about, or a result that could not be recorded.
    """

    if not offers_check_now(job):
        return ""
    cluster = job.execution_target.strip()
    check_now = quote_control("Check now")
    if job.status == JobStatus.ACTIVE and job.activity == JobActivity.RETRIEVING:
        return f"Retrieving output from {cluster}. Use {check_now} to check again."
    if active_submission_cut_off(job):
        return f"{submission_cut_off_message(job)} Use {check_now} to find out."
    if cancel_not_sent_to_cluster(job):
        return (
            f"Cancelled in the project only: {cluster} was not told, so the job may still be "
            f"running there. Use {check_now} to find out."
        )
    if cut_off_submission_unanswered(job):
        return f"{submission_cut_off_message(job)} Use {check_now} to find out."
    if result_not_recorded(job):
        return (
            f"The job finished, but MuFinder could not record its result. Use {check_now} to "
            f"record it from the output on {cluster}."
        )
    return ""


#: End reasons a cluster job is given only from what its output folder held.
_JUDGED_OUTPUT_REASONS = frozenset(
    {
        EndReason.WALLTIME,
        EndReason.OUT_OF_MEMORY,
        EndReason.NODE_FAILURE,
        EndReason.CASTEP_ERROR,
        EndReason.UNKNOWN,
    }
)


def cluster_output_judged(job: Job) -> bool:
    """Return whether ended cluster ``job``'s output was already read to a verdict.

    True when the check that ended the job read its folder
    (``last_status_source`` is ``"retrieval"``) and judged the output: the
    job stopped at its walltime or failed for a cause its output or logs gave.
    Nothing new can appear in such a folder unless the job runs again, which
    the scheduler would show, so a queue refresh does not read it again. A job
    whose output could not be read, whose result could not be recorded, that
    MuFinder lost track of, that was cancelled or whose folder was never read
    is not judged.
    """

    return (
        job.status == JobStatus.ENDED
        and is_cluster_job(job)
        and job.end_reason in _JUDGED_OUTPUT_REASONS
        and job.last_status_source == "retrieval"
        and not result_not_recorded(job)
    )


def _unretrieved_output(jobs: Sequence[Job]) -> tuple[list[Job], str]:
    """Return the jobs in ``jobs`` with unretrieved output and their clusters, first seen first."""

    unretrieved = [job for job in jobs if has_unretrieved_cluster_output(job)]
    clusters: dict[str, str] = {}
    for job in unretrieved:
        target = job.execution_target.strip()
        clusters.setdefault(target.casefold(), target)
    return unretrieved, " or ".join(clusters.values())


def _results_not_in_project(whose: str, count: int, action: str, where: str) -> str:
    """Return the warning that ``count`` results ``whose`` are not in the project and ``action`` leaves them."""

    one = count == 1
    them = "it" if one else "them"
    check_now = quote_control("Check now")
    refresh_queue = quote_control("Refresh queue")
    return (
        f"The {'result' if one else 'results'} of {whose} {'is' if one else 'are'} not in the "
        f"project yet. {action} does not fetch {them} from {where}; use {check_now} or "
        f"{refresh_queue} first to keep {them}."
    )


def unretrieved_output_note(
    jobs: Sequence[Job], *, prompt_job_count: int | None = None, action: str = "Dismissing"
) -> str:
    """Return the warning for the jobs in ``jobs`` with unretrieved output.

    ``action`` names what the prompt is about to do (``Dismissing`` or
    ``Starting again``); neither fetches anything from the cluster.

    Empty when none has any. It says only what holds for every such job
    (:func:`has_unretrieved_cluster_output`): its result is not in the project
    yet. It names the clusters involved, first seen first.
    ``prompt_job_count`` is how many jobs the confirmation is about when it
    covers more than ``jobs`` (the jobs it also cancels); the note says "Its
    result" only when the prompt is about a single job.
    """

    unretrieved, where = _unretrieved_output(jobs)
    if not unretrieved:
        return ""
    if (len(jobs) if prompt_job_count is None else prompt_job_count) == 1:
        check_now = quote_control("Check now")
        refresh_queue = quote_control("Refresh queue")
        return (
            f"Its result is not in the project yet. {action} does not fetch it from {where}; "
            f"use {check_now} or {refresh_queue} first to keep it."
        )
    count = len(unretrieved)
    return _results_not_in_project(f"{count} of these jobs", count, action, where)


def removal_unretrieved_note(jobs: Sequence[Job]) -> str:
    """Return the warning a removal of ``jobs`` gives for their unretrieved output, or ``""``.

    For the confirmation that removes rows or a sweep with their jobs. It
    counts the jobs being removed whose result is not in the project yet and
    names them as such, so it reads the same whatever sentence comes before it.
    """

    unretrieved, where = _unretrieved_output(jobs)
    if not unretrieved:
        return ""
    count = len(unretrieved)
    return _results_not_in_project(
        f"{plural(count, 'job')} being removed", count, "Removing", where
    )


#: Which check wrote a job's monitor stamp, read after its ``Last checked``
#: time. It names what was looked at, not what was found there: a check of the
#: output folder may have found nothing. A stamp the tooltip explains in its
#: own words, and one this build does not know, have none.
_LAST_CHECK_SOURCE_TEXT = {
    "scheduler_poll": "from the cluster's queue",
    "retrieval": "by looking in the job's output folder",
    "reconciliation": "by looking in the job's output folder",
    "local_runner": "by MuFinder's local runner",
}

#: A scheduler's answer as a monitor message records it (``scheduler reports QUEUED``).
_SCHEDULER_REPORT = re.compile(r"\bscheduler( accounting)? reports (.+)$")

#: A recorded scheduler-state error message (``Scheduler reported the job as NODE_FAIL.``).
_RECORDED_SCHEDULER_REPORT = re.compile(
    r"^Scheduler reported the job as ([A-Za-z0-9_]+)\.?$", re.IGNORECASE
)

#: Natural-English predicate after ``the scheduler`` / ``the scheduler's accounting``
#: for every scheduler state token MuFinder records.
_SCHEDULER_STATE_PHRASES: dict[str, str] = {
    "PENDING": "reported the job as pending",
    "PD": "reported the job as pending",
    "QUEUED": "reported the job as queued",
    "RUNNING": "reported the job as running",
    "R": "reported the job as running",
    "COMPLETING": "reported the job as completing",
    "CG": "reported the job as completing",
    "COMPLETED": "reported the job as completed",
    "CD": "reported the job as completed",
    "CANCELLED": "reported the job as cancelled",
    "CANCELED": "reported the job as cancelled",
    "CA": "reported the job as cancelled",
    "FAILED": "reported the job as failed",
    "F": "reported the job as failed",
    "TIMEOUT": "reported that the job timed out",
    "TIMED_OUT": "reported that the job timed out",
    "TO": "reported that the job timed out",
    "NODE_FAIL": "reported a node failure",
    "NF": "reported a node failure",
    "BOOT_FAIL": "reported a node boot failure",
    "BF": "reported a node boot failure",
    "OUT_OF_MEMORY": "reported the job as out of memory",
    "OOM": "reported the job as out of memory",
    "DEADLINE": "reported that the job missed its deadline",
    "DL": "reported that the job missed its deadline",
    "PREEMPTED": "reported the job as preempted",
    "PR": "reported the job as preempted",
    "CONFIGURING": "reported the job as configuring",
    "CF": "reported the job as configuring",
    "RESIZING": "reported the job as resizing",
    "RS": "reported the job as resizing",
    "REVOKED": "reported the job as revoked",
    "RV": "reported the job as revoked",
    "SIGNALING": "reported the job as signalling",
    "SI": "reported the job as signalling",
    "STAGE_OUT": "reported the job as staging out",
    "SO": "reported the job as staging out",
    "STOPPED": "reported the job as stopped",
    "ST": "reported the job as stopped",
    "SUSPENDED": "reported the job as suspended",
    "S": "reported the job as suspended",
    "REQUEUED": "reported the job as requeued",
    "RQ": "reported the job as requeued",
    "REQUEUE_FED": "reported the job as requeued",
    "RF": "reported the job as requeued",
    "REQUEUE_HOLD": "reported the job as requeued and held",
    "RH": "reported the job as requeued and held",
    "RESV_DEL_HOLD": "reported the job as held after its reservation was deleted",
    "RD": "reported the job as held after its reservation was deleted",
    "SPECIAL_EXIT": "reported a special exit",
    "SE": "reported a special exit",
    "NOT_LISTED": "did not list the job",
}


def format_scheduler_report(who: str, raw_state: str) -> str:
    """Return ``who`` followed by a natural-English clause for scheduler ``raw_state``."""

    cleaned = raw_state.strip().rstrip(".")
    suffix = ""
    if cleaned.casefold().endswith(" again"):
        cleaned = cleaned[:-6].rstrip()
        suffix = " again"
    key = cleaned.upper().replace(" ", "_")
    phrase = _SCHEDULER_STATE_PHRASES.get(key)
    if phrase is not None:
        return f"{who} {phrase}{suffix}"
    words = cleaned.replace("_", " ").lower()
    return f"{who} reported the job as {words}{suffix}"


def scheduler_report_sentence(text: str) -> str:
    """Turn a raw ``Scheduler reported the job as <STATE>.`` line into natural English.

    Returns ``text`` unchanged when it is not in that form.
    """

    stripped = text.strip()
    match = _RECORDED_SCHEDULER_REPORT.match(stripped)
    if match is None:
        return text
    sentence = format_scheduler_report("The scheduler", match[1])
    return f"{sentence}."


def last_check_source_text(job: Job) -> str:
    """Return which check wrote ``job``'s monitor stamp, in words, or ``""``."""

    return _LAST_CHECK_SOURCE_TEXT.get(job.last_status_source or "", "")


def last_check_message_text(message: str) -> str:
    """Return a job's monitor ``message`` as a sentence for its status tooltip.

    A scheduler's state is phrased in natural English, not as the scheduler's
    identifier (``The scheduler reported that the job timed out.``).
    """

    def reported(match: re.Match[str]) -> str:
        who = "the scheduler's accounting" if match[1] else "the scheduler"
        return format_scheduler_report(who, match[2])

    text = _SCHEDULER_REPORT.sub(reported, message.strip())
    if not text:
        return ""
    return f"{text[0].upper()}{text[1:]}{'' if text.endswith('.') else '.'}"


def job_is_imported(job: Job) -> bool:
    """Return whether ``job`` records a calculation performed outside MuFinder.

    Imported jobs must never be reset, resubmitted, or continued: MuFinder did
    not run them, and their directories hold the only copy of the imported
    results together with the archived originals.
    """

    return IMPORTED_JOB_TAG in (job.tags or ())


def job_resumes_from_checkpoint(job: Job) -> bool:
    """Return whether running ``job`` again in its own folder resumes from its checkpoint.

    Relaxation inputs, and those of a Quantum Corrections phonon job, always
    carry ``CONTINUATION : DEFAULT``, so CASTEP picks up a ``{seed}.check``
    left in the run directory. Imported jobs are excluded: their directories
    hold the only copy of the imported results.
    """

    spec = calc_type_spec(job.calc_type)
    resumes = stage_spec(job.workflow_stage).resumes_from_checkpoint or (
        spec is not None
        and spec.resumes_from_checkpoint
        and not stage_spec(spec.workflow_stage).resumes_from_checkpoint
    )
    return resumes and not job_is_imported(job)


def parse_scheduler_elapsed_seconds(value: str) -> int | None:
    """Return the seconds in a scheduler's ``[D-]H:M:S`` (or ``M:S``) elapsed time.

    ``None`` when ``value`` is empty or not in that form.
    """

    text = str(value).strip()
    if not text:
        return None
    day_count = 0
    if "-" in text:
        day_text, remainder = text.split("-", 1)
        try:
            day_count = int(day_text)
        except ValueError:
            return None
        text = remainder
    parts = text.split(":")
    try:
        numbers = [int(part) for part in parts]
    except ValueError:
        return None
    if len(numbers) == 2:
        hours = 0
        minutes, seconds = numbers
    elif len(numbers) == 3:
        hours, minutes, seconds = numbers
    else:
        return None
    return day_count * 86400 + hours * 3600 + minutes * 60 + seconds
