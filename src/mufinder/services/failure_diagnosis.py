"""Classify why a failed or stopped job did not complete.

A job that fails on a cluster rarely says why in its own failure message: the
scheduler kills CASTEP at the walltime limit or on an out-of-memory event and
records the cause only in its own log (``slurm-<id>.out``), while CASTEP writes
its own errors to ``<seed>.err`` / ``<seed>.NNNN.err``. This module reads the
logs a job left in its local output directory (the cluster runner downloads
them before reporting a failure) and turns them into a
:class:`~mufinder.domain.enums.EndReason` plus the log line that shows it.

Evidence is ranked: a scheduler kill (walltime, memory, node failure) explains
everything after it, so it wins over a CASTEP error file, which in turn wins
over a retrieval failure. Log files older than the job's submission are
ignored: a continuation reuses its output directory, and the previous run's
logs would otherwise be reported as this run's cause.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

from mufinder.castep_io.output_parser import CastepMemoryReport, parse_castep_memory_report
from mufinder.domain.enums import EndReason
from mufinder.domain.models import Job
from mufinder.domain.text import plain_error, plural, quote_control
from mufinder.services.job_progress import castep_output_names
from mufinder.services.job_monitoring import (
    # Compatibility alias, see the ledger in docs/compatibility_policy.rst.
    RESULT_NOT_RECORDED_PREFIX,  # noqa: F401
    check_now_reason,
    has_unretrieved_cluster_output,
    is_cluster_job,
    job_status_word,
    scheduler_report_sentence,
)

#: Prefix of the cluster runner's message when output download or parsing fails.
RETRIEVAL_FAILURE_PREFIX = "Failed to retrieve or parse remote output"

#: Message for a scheduler-missing job that exhausts its retrieval attempts.
MISSING_SCHEDULER_ENTRY_FAILURE_MESSAGE = (
    "Job disappeared from the scheduler queue and its output could not be "
    "retrieved after 3 checks. The scheduler history may have expired, the "
    "queue status command may be filtered, or a different cluster may be "
    "connected. Retry retrieval or resubmit."
)

#: Message for a retry-retrieval request made while the job's cluster is offline.
RETRY_RETRIEVAL_NOT_CONNECTED_MESSAGE = (
    "Cannot retry retrieval: not connected to the job's cluster."
)

#: Short label shown next to the job status in the dashboard. Kept to a word
#: or two so ``failed · <label>`` fits the Status column on a laptop screen;
#: the cell tooltip carries the full explanation.
FAILURE_REASON_LABELS: dict[EndReason, str] = {
    EndReason.WALLTIME: "walltime",
    EndReason.OUT_OF_MEMORY: "memory",
    EndReason.NODE_FAILURE: "node fail",
    EndReason.CASTEP_ERROR: "CASTEP",
    EndReason.OUTPUT_UNAVAILABLE: "no output",
    EndReason.INTERRUPTED: "lost track",
    EndReason.SUBMISSION: "submit",
}

#: One-sentence explanation of each cause, for the Journal and recorded messages.
FAILURE_REASON_SUMMARIES: dict[EndReason, str] = {
    EndReason.WALLTIME: "The scheduler stopped the job when it reached its walltime limit.",
    EndReason.OUT_OF_MEMORY: "The job ran out of memory and the scheduler killed it.",
    EndReason.NODE_FAILURE: "A compute node failed while the job was running.",
    EndReason.CASTEP_ERROR: "CASTEP stopped with an error.",
    EndReason.OUTPUT_UNAVAILABLE: "The job's output could not be retrieved.",
    EndReason.INTERRUPTED: "MuFinder lost track of the job before it finished.",
    EndReason.SUBMISSION: "The job could not be submitted.",
    EndReason.CANCELLED: "The job was cancelled.",
}

UNDIAGNOSED_SUMMARY = "No cause found in the logs."

#: What a recorded message says when it holds only an MPI launcher's
#: boilerplate (see :func:`failure_message_line`).
NO_STATED_CAUSE = "CASTEP stopped without saying why."

#: The failed-job dialog's headline for each cause: a few words, no period,
#: read after its title (``mu_site_4 failed``). A CASTEP error with an error
#: file has that file's line instead (see :func:`failure_headline`).
FAILURE_HEADLINES: dict[EndReason, str] = {
    EndReason.WALLTIME: "Ran out of time",
    EndReason.OUT_OF_MEMORY: "Ran out of memory",
    EndReason.NODE_FAILURE: "A compute node failed",
    EndReason.CASTEP_ERROR: "CASTEP stopped with an error",
    EndReason.OUTPUT_UNAVAILABLE: "Output could not be retrieved",
    EndReason.INTERRUPTED: "MuFinder lost track of the job",
    EndReason.SUBMISSION: "Could not be submitted",
    EndReason.CANCELLED: "Cancelled",
}

#: The dialog's headline when the job's logs were read and nothing says why it failed.
UNDIAGNOSED_HEADLINE = "No cause found in the logs"

#: The dialog's headline when this run's log files exist on disk but could not be read.
UNREADABLE_LOGS_HEADLINE = "Could not read the job's logs"

#: The dialog's headline when some logs could not be read and the readable ones show no cause.
PARTIAL_UNREADABLE_LOGS_HEADLINE = "Could not read all of the job's logs"

#: The headline when nothing says why the job failed and no log was read:
#: the Status tooltip's always, and the dialog's when the job's logs are not there.
NO_RECORDED_CAUSE_HEADLINE = "No cause recorded"

#: The dialog's headline when the recorded message holds only an MPI
#: launcher's boilerplate.
NO_STATED_CAUSE_HEADLINE = "CASTEP stopped without saying why"


def out_of_memory_steps(memory_field: str) -> tuple[str, tuple[str, str]]:
    """Return what to change before running an out-of-memory job again.

    The lead line and its two choices, in the cluster submission dialog's
    terms: ``memory_field`` is that dialog's memory field on the job's
    scheduler profile (:attr:`~mufinder.domain.cluster.ClusterConfig.memory_field`),
    quoted; empty when the profile is gone, and then no field is named.
    """

    memory = (
        f"more {quote_control(memory_field)}" if memory_field else "more memory for each process"
    )
    return "To run it again, request either:", (
        memory,
        "more cores per job, so each process holds less",
    )


#: Where a cluster job's output may still be, as a next step.
CHECK_NOW_STEP = f"{quote_control('Check now')} on its row in the Job Dashboard fetches its output"

#: The Status tooltip's next step for a failure with no recognised cause.
INSPECT_LOGS_STEP = f"Use {quote_control('Inspect…')} to see the job's logs."

#: Bytes read from the end of each log. Scheduler kill messages are the last
#: thing a log receives, and a CASTEP error file is a few lines long.
LOG_TAIL_BYTES = 64 * 1024

#: Bytes read from the end of each log for the failed-job dialog's excerpt. A
#: runaway multi-hundred-MB output is never read whole.
EXCERPT_TAIL_BYTES = 256 * 1024

_ERROR_MARKER = re.compile(r"error|failed|exception|traceback|warning", re.IGNORECASE)

# A file written within this window before submission still counts as fresh,
# allowing for coarse filesystem timestamps.
_FRESHNESS_SLACK = timedelta(seconds=2)

# Scheduler evidence in priority order. SLURM writes "*** JOB n ON node
# CANCELLED AT time DUE TO TIME LIMIT ***" and "Detected n oom-kill event(s)";
# its state names (TIMEOUT, OUT_OF_MEMORY, NODE_FAIL) appear in the runner's
# own messages and in sacct output. The PBS forms cover templates that wrap
# another scheduler.
_SCHEDULER_PATTERNS: tuple[tuple[EndReason, re.Pattern[str]], ...] = (
    (EndReason.WALLTIME, re.compile(r"DUE TO TIME LIMIT", re.IGNORECASE)),
    (EndReason.WALLTIME, re.compile(r"\bTIMEOUT\b")),
    (EndReason.WALLTIME, re.compile(r"walltime\s+\d+\s+exceeded\s+limit", re.IGNORECASE)),
    (EndReason.WALLTIME, re.compile(r"time\s+limit\s+(?:exceeded|reached)", re.IGNORECASE)),
    (EndReason.OUT_OF_MEMORY, re.compile(r"\boom[-_ ]kill", re.IGNORECASE)),
    (EndReason.OUT_OF_MEMORY, re.compile(r"out-of-memory handler", re.IGNORECASE)),
    (
        EndReason.OUT_OF_MEMORY,
        re.compile(r"exceeded\s+(?:job|step)\s+memory\s+limit", re.IGNORECASE),
    ),
    (EndReason.OUT_OF_MEMORY, re.compile(r"\bOUT_OF_MEMORY\b")),
    (EndReason.OUT_OF_MEMORY, re.compile(r"job killed:\s+mem\b", re.IGNORECASE)),
    (EndReason.NODE_FAILURE, re.compile(r"DUE TO NODE FAIL", re.IGNORECASE)),
    (EndReason.NODE_FAILURE, re.compile(r"\bNODE_FAIL\b")),
)

_CASTEP_ERR_NOISE = re.compile(r"^current trace stack", re.IGNORECASE)
_NUMBERED_CASTEP_ERR = re.compile(r"\.\d+\.err$")
# Incidental stderr chatter that must never be promoted to a failure headline,
# even when a warning or note mentions "error" or "exception".
_INCIDENTAL_ERR_LINE = re.compile(
    r"^(?:(?:warning|note|info)\b\s*[:\-]|lmod\b|loading\b|"
    r"the following (?:modules )?have been\b|srun:\s+job step aborted\b)",
    re.IGNORECASE,
)
# An actual error/cause marker required before promoting a plain `.err` line to
# the failure headline.
_CASTEP_ERR_CAUSE = re.compile(
    r"\b(?:error|fatal|severe|failed|failure|exception|traceback|panic|"
    r"did not converge|not converg(?:e|ed)|insufficient|unrecognised|unrecognized|invalid|"
    r"cannot|unable to|no such file|not found|permission denied|"
    r"segmentation fault|segfault|sigsegv|sigbus|sigfpe|sigill|sigkill|sigabrt|"
    r"bus error|floating[- ]point exception|out of memory|allocat(?:e|ion)\s+fail)\b",
    re.IGNORECASE,
)

# An MPI launcher frames each of its notices with ruled lines.
_RULED_LINE = re.compile(r"^[-=*_~#]{5,}$")
# Open MPI's notice that a process called MPI_ABORT, and its launcher's own
# report of the abort: in full, or as the topic name when its help file is missing.
_MPI_ABORT_NOTICE = re.compile(r"^MPI_ABORT was invoked\b", re.IGNORECASE)
_MPI_ABORT_REPORT = re.compile(r'calling\s+"abort"', re.IGNORECASE)
_MISSING_HELP_FILE = re.compile(r"^Sorry!\s+You were supposed to get help about:$")
# The topics of those two notices; other topics (a process killed by a signal) are causes.
_ABORT_HELP_TOPIC = re.compile(r"(?:^|[:/ ])(?:proc-ordered-abort|mpi-abort)$")
# Lines outside a ruled notice that say nothing about the cause: Open MPI's
# help-aggregation lines after a notice, and MPICH's one-line abort notice.
_LAUNCHER_HELP_LINE = re.compile(
    r"more process(?:es)? (?:has|have) sent help message|Set MCA parameter\b.*to see all help",
    re.IGNORECASE,
)
_MPICH_ABORT_LINE = re.compile(r"application called MPI_Abort\(", re.IGNORECASE)
# Open MPI's per-component diagnostics: "[host][[job,rank],rank][file.c:266:function] text".
_MPI_COMPONENT_LINE = re.compile(r"^\[[^\]]*\]\[\[\d+,\d+\],\d+\]\[[^\]]*\]")
_SENTENCE_BREAK = re.compile(r"(?<=\.)\s+(?=[A-Z])")
# The local runner's own line for a process that exited non-zero with nothing on stderr.
_EXIT_CODE_LINE = re.compile(r"^process exited with code -?\d+\.?$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class FailureDiagnosis:
    """The classified cause of a failure and the log line that shows it."""

    reason: EndReason | None = None
    evidence: str = ""
    evidence_source: str = ""

    @property
    def summary(self) -> str:
        return failure_reason_summary(self.reason)


def failure_reason_label(reason: EndReason | None) -> str:
    """Return the short dashboard label for ``reason`` (empty when unknown)."""

    return FAILURE_REASON_LABELS.get(reason, "") if reason is not None else ""


def failure_status_reason(reason: EndReason | None, message: str | None) -> str:
    """Return the reason shown beside a failed or stopped job's status.

    A CASTEP error, or a failure with no classified cause, says what happened
    in its recorded message (``SCF did not converge``), so the line of that
    which says what happened is the reason (see :func:`failure_message_line`).
    A CASTEP error whose message adds nothing to the cause
    (:func:`castep_error_message_line`) and every other cause have their short
    label. Empty when nothing is known.
    """

    if reason in (None, EndReason.UNKNOWN):
        return failure_message_line(message)
    if reason == EndReason.CASTEP_ERROR:
        return castep_error_message_line(message) or failure_reason_label(reason)
    return failure_reason_label(reason)


def castep_error_message_line(message: str | None) -> str:
    """Return the line of a CASTEP error's recorded message that adds to the cause, or empty.

    CASTEP's own line is in its ``.err`` file. A recorded message that holds
    only a launcher's notice, or only the local runner's exit-code line
    (``Process exited with code 1.``), says nothing more than the cause, so
    it gives nothing here. A failure with no recognised cause still shows the
    exit-code line (:func:`failure_message_line`): there it is all that is known.
    """

    line = failure_message_line(message, fallback="")
    return "" if _EXIT_CODE_LINE.match(line) else line


def failure_message_line(message: str | None, *, fallback: str = NO_STATED_CAUSE) -> str:
    """Return the one line of a recorded failure message that says what happened.

    The local runner records a failed process's whole stderr, which for an MPI
    run is mostly the launcher's notice. Blank and ruled lines, Open MPI's
    ``MPI_ABORT`` notice with the launcher's report of the abort and its
    help-aggregation lines, and MPICH's abort line are skipped; so are Open
    MPI's per-component diagnostics when an abort explains the stop. A cause
    the launcher prints in a ruled notice of its own (an executable it cannot
    find, too few slots) is the first sentence of that notice. ``fallback``
    when only boilerplate is left; empty when ``message`` is blank. The
    recorded message itself is never changed.
    """

    text = (message or "").strip()
    if not text:
        return ""
    parts = _message_parts(text)
    aborted = any(kind == "abort" for kind, _line in parts)
    for kind, line in parts:
        if line and not (kind == "component" and aborted):
            return scheduler_report_sentence(line)
    return fallback


def _message_parts(text: str) -> list[tuple[str, str]]:
    """Split ``text`` into ``(kind, line)`` parts, in order.

    ``kind`` is ``"abort"`` for an abort notice, ``"component"`` for an Open
    MPI component diagnostic and ``"line"`` otherwise; ``line`` is empty for
    text that says nothing. A ruled notice gives one part.
    """

    parts: list[tuple[str, str]] = []
    notice: list[str] | None = None
    for raw in text.splitlines():
        # Open MPI 5's launcher starts each of its notices with a NUL character.
        line = raw.replace("\0", "").strip()
        if _RULED_LINE.match(line):
            if notice is None:
                notice = []
            else:
                parts.append(_notice_part(notice))
                notice = None
        elif notice is not None:
            notice.append(line)
        elif _MPICH_ABORT_LINE.search(line):
            parts.append(("abort", ""))
        elif _MPI_COMPONENT_LINE.match(line):
            parts.append(("component", line))
        elif line and not _LAUNCHER_HELP_LINE.search(line):
            parts.append(("line", line))
    if notice:
        parts.append(_notice_part(notice))
    return parts


def _notice_part(lines: Sequence[str]) -> tuple[str, str]:
    """Return the ``(kind, line)`` part for the lines of one ruled launcher notice."""

    paragraphs = "\n".join(lines).strip().split("\n\n")
    first = " ".join(paragraphs[0].split())
    whole = " ".join(" ".join(lines).split())
    if _MPI_ABORT_NOTICE.match(first) or _MPI_ABORT_REPORT.search(whole):
        return ("abort", "")
    content = [line for line in lines if line]
    if len(content) > 1 and _MISSING_HELP_FILE.match(" ".join(content[0].split())):
        # The topic is the next line, and may hold spaces (``binding not supported``).
        topic = content[1]
        if _ABORT_HELP_TOPIC.search(topic):
            return ("abort", "")
        return ("notice", f"MPI launcher error: {topic}")
    return ("notice", _SENTENCE_BREAK.split(first, maxsplit=1)[0].rstrip(":"))


def failure_reason_summary(reason: EndReason | None) -> str:
    """Return the one-sentence explanation of ``reason``."""

    if reason in (None, EndReason.UNKNOWN):
        return UNDIAGNOSED_SUMMARY
    return FAILURE_REASON_SUMMARIES[reason]


def diagnose_failure(
    message: str | None,
    log_files: Iterable[Path],
    *,
    not_before: datetime | None = None,
) -> FailureDiagnosis:
    """Classify a failure from its message and the job's log files.

    ``not_before`` is the job's submission time: log files last modified
    before it belong to an earlier run in the same directory and are skipped.
    Unreadable files are skipped too, so a diagnosis never raises.
    """

    logs = [
        (path, text)
        for path in log_files
        if (text := _fresh_log_text(path, not_before)) is not None
    ]

    sources = [("failure message", message or ""), *((path.name, text) for path, text in logs)]
    scheduler = _scheduler_evidence(sources)
    if scheduler is not None:
        return scheduler

    # Check CASTEP's per-rank ``.NNNN.err`` files before generic ``<seed>.err``
    # stderr files so CASTEP's own error beats generic scheduler/launcher noise.
    err_logs = [(path, text) for path, text in logs if path.suffix == ".err"]
    err_logs.sort(key=lambda item: 0 if _NUMBERED_CASTEP_ERR.search(item[0].name) else 1)
    for path, text in err_logs:
        is_numbered = bool(_NUMBERED_CASTEP_ERR.search(path.name))
        line = _first_castep_error_line(text, require_cause=not is_numbered)
        if line:
            return FailureDiagnosis(
                reason=EndReason.CASTEP_ERROR, evidence=line, evidence_source=path.name
            )

    stripped = (message or "").strip()
    if stripped.startswith(RETRIEVAL_FAILURE_PREFIX) or stripped in {
        MISSING_SCHEDULER_ENTRY_FAILURE_MESSAGE,
        RETRY_RETRIEVAL_NOT_CONNECTED_MESSAGE,
    }:
        return FailureDiagnosis(
            reason=EndReason.OUTPUT_UNAVAILABLE,
            evidence=stripped,
            evidence_source="failure message",
        )

    return FailureDiagnosis()


def find_failure_log_files(
    output_dir: Path,
    seed_names: Sequence[str],
    remote_job_id: str | None,
) -> list[Path]:
    """Return a job's scheduler and CASTEP error logs in ``output_dir``.

    Preferred files are ``<seed>.err``, the scheduler's ``*-<remote id>.out``
    and CASTEP's per-rank ``<seed>[_farmNNN].NNNN.err``. When none exist, any
    ``*.err`` or ``slurm-*.out`` file in the directory is returned instead.
    """

    seeds = list(dict.fromkeys(name for name in seed_names if name))
    discovered: list[Path] = []
    for seed_name in seeds:
        preferred = output_dir / f"{seed_name}.err"
        if preferred.is_file():
            discovered.append(preferred)

    remote_id = (remote_job_id or "").strip()
    safe_remote_id = bool(remote_id) and re.fullmatch(r"[A-Za-z0-9_.-]+", remote_id) is not None
    if safe_remote_id:
        discovered.extend(
            path for path in sorted(output_dir.glob(f"*-{remote_id}.out")) if path.is_file()
        )

    if not output_dir.is_dir():
        return list(dict.fromkeys(discovered))

    numbered_patterns = [re.compile(rf"{re.escape(seed)}(_farm\d+)?\.\d+\.err") for seed in seeds]
    for candidate in sorted(output_dir.iterdir()):
        if candidate.is_file() and any(
            pattern.fullmatch(candidate.name) for pattern in numbered_patterns
        ):
            discovered.append(candidate)

    if discovered:
        return list(dict.fromkeys(discovered))

    fallback_patterns = ["*.err", "slurm-*.out"]
    if safe_remote_id:
        fallback_patterns.append(f"*-{remote_id}.out")
    fallback: list[Path] = []
    for pattern in fallback_patterns:
        fallback.extend(sorted(path for path in output_dir.glob(pattern) if path.is_file()))
    return list(dict.fromkeys(fallback))


def read_log_tail(path: Path, max_bytes: int = LOG_TAIL_BYTES) -> str:
    """Read at most the trailing ``max_bytes`` of ``path`` as text.

    Files at or under the limit are read in full, byte-for-byte identical to
    ``Path.read_text()``. Larger files are read from a tail offset only; the
    partial leading line is dropped and a truncation marker prefixed.
    """

    with path.open("rb") as handle:
        size = handle.seek(0, 2)
        truncated = size > max_bytes
        handle.seek(size - max_bytes if truncated else 0)
        raw = handle.read()

    # ``read_text()`` applies universal-newline translation; replicate it.
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    if not truncated:
        return text

    _, _, remainder = text.partition("\n")
    return "[… truncated] …\n" + remainder


def failure_headline(
    diagnosis: FailureDiagnosis,
    error_message: str | None,
    *,
    logs_read: bool = False,
    logs_unreadable: bool = False,
) -> str:
    """Return the failed-job dialog's headline: a few words saying why a job failed.

    A CASTEP error is headed by the line of its ``.err`` file that the
    diagnosis quotes; without one, by the line of the recorded message that
    adds to the cause (see :func:`castep_error_message_line`), then by
    ``CASTEP stopped with an error``. Every other recognised cause has its
    entry in :data:`FAILURE_HEADLINES`. Without a cause, the line of the
    recorded message says more than "no cause found": with no output folder
    (retrieval failed, the local folder was removed) it is all there is.
    With neither, it reports when this run's logs could not be read
    (``logs_unreadable``), says no cause was found in the logs only when
    ``logs_read`` (this run's logs were read), and otherwise says none was
    recorded. Always one line.
    """

    reason = diagnosis.reason
    if reason == EndReason.CASTEP_ERROR:
        return (
            _one_line(diagnosis.evidence)
            or castep_error_message_line(error_message)
            or FAILURE_HEADLINES[reason]
        )
    if reason is not None and reason != EndReason.UNKNOWN:
        return FAILURE_HEADLINES[reason]
    message_line = failure_message_line(error_message, fallback=NO_STATED_CAUSE_HEADLINE)
    if message_line:
        return message_line
    if logs_unreadable:
        return PARTIAL_UNREADABLE_LOGS_HEADLINE if logs_read else UNREADABLE_LOGS_HEADLINE
    return UNDIAGNOSED_HEADLINE if logs_read else NO_RECORDED_CAUSE_HEADLINE


@dataclass(frozen=True, slots=True)
class FailedJobReport:
    """What the failed-job dialog shows for one failed or stopped job.

    In the order the dialog shows them: ``headline`` says why in a few words
    (:func:`failure_headline`); ``facts`` are short ``(label, value)`` rows;
    ``next_steps`` are at most two short bullets under ``next_steps_lead``,
    each naming a button or field that applies to this job; ``details`` are
    ``(label, text)`` sections for the collapsed ``Details``: the recorded
    message in full, the log line that shows the cause and the log excerpt.
    ``output_directory`` is set only when the folder exists.
    """

    job_id: UUID
    label: str
    #: The job's status word: ``failed`` or ``stopped``.
    status: str
    headline: str
    facts: tuple[tuple[str, str], ...]
    next_steps_lead: str
    next_steps: tuple[str, ...]
    details: tuple[tuple[str, str], ...]
    output_directory: Path | None


def failed_job_report(
    job: Job,
    diagnosis: FailureDiagnosis,
    output_directory: Path | None,
    seed_name: str,
    *,
    memory_report: CastepMemoryReport | None = None,
    can_resubmit: bool = False,
    can_continue: bool = False,
    memory_field: str = "",
) -> FailedJobReport:
    """Build the failed-job dialog's report for ``job``.

    ``diagnosis`` is the job's cause (see :func:`diagnose_failure`),
    ``output_directory`` its local output folder (``None`` or a missing path
    when it has none) and ``seed_name`` its CASTEP seed, used to find its logs.
    ``memory_report`` is what its CASTEP output says about memory (see
    :func:`castep_memory_report`), quoted when the job ran out of memory.
    ``can_resubmit`` and ``can_continue`` say whether the dialog offers
    ``Resubmit…`` and ``Continue relaxation…`` for it, so that the next steps
    name only buttons it has, and ``memory_field`` is the memory field the
    advice after an out-of-memory failure names (:func:`out_of_memory_steps`).
    """

    message = _printable(job.error_message or "").strip()
    folder = (
        output_directory if output_directory is not None and output_directory.is_dir() else None
    )
    excerpt_text = ""
    readable_logs = 0
    unreadable_logs: list[tuple[Path, OSError]] = []
    if folder is not None:
        excerpt_text, readable_logs, unreadable_logs = _read_failure_logs(job, folder, seed_name)
    has_logs = readable_logs > 0 or bool(unreadable_logs)

    facts: list[tuple[str, str]] = []
    if diagnosis.reason == EndReason.OUT_OF_MEMORY:
        facts.extend(out_of_memory_facts(memory_report))
    if diagnosis.reason == EndReason.SUBMISSION:
        reason = failure_message_line(message, fallback="")
        if reason:
            facts.append(("Reason", reason))
    # A job that was never submitted has no output to look for.
    if diagnosis.reason != EndReason.SUBMISSION:
        facts.extend(_output_folder_facts(job, folder is not None, has_logs))
        facts.extend(_unreadable_log_facts(unreadable_logs))

    lead, steps = _next_steps(job, diagnosis.reason, can_resubmit, can_continue, memory_field)

    details: list[tuple[str, str]] = []
    if message:
        details.append(("Recorded message", message))
    # Evidence taken from the recorded message is already there in full.
    if diagnosis.evidence and diagnosis.evidence not in message:
        details.append((f"From {diagnosis.evidence_source}", _printable(diagnosis.evidence)))
    if folder is not None:
        details.append(("Log excerpt", _printable(excerpt_text)))

    return FailedJobReport(
        job_id=job.id,
        label=job.label,
        status=job_status_word(job),
        headline=failure_headline(
            diagnosis,
            message,
            logs_read=readable_logs > 0,
            logs_unreadable=bool(unreadable_logs),
        ),
        facts=tuple(facts),
        next_steps_lead=lead,
        next_steps=steps,
        details=tuple(details),
        output_directory=folder,
    )


def _output_folder_facts(job: Job, has_folder: bool, has_logs: bool) -> list[tuple[str, str]]:
    """Return the facts saying where ``job``'s logs are not, and where they may be."""

    facts: list[tuple[str, str]] = []
    if not has_folder:
        facts.append(("Output folder", "Not found"))
    remote_directory = (job.remote_directory or "").strip()
    if is_cluster_job(job) and remote_directory and not has_logs:
        facts.append(("Cluster folder", f"{remote_directory} on {job.execution_target.strip()}"))
    return facts


def _unreadable_log_facts(unreadable: Sequence[tuple[Path, OSError]]) -> list[tuple[str, str]]:
    """Return a concise fact row when one or more of this run's logs could not be read."""

    if not unreadable:
        return []
    if len(unreadable) == 1:
        path, exc = unreadable[0]
        return [("Log", f"Could not read {path.name}: {plain_error(exc)}")]
    reasons = {plain_error(exc) for _path, exc in unreadable}
    summary = f"Could not read {plural(len(unreadable), 'log file')}"
    if len(reasons) == 1:
        summary = f"{summary}: {next(iter(reasons))}"
    return [("Logs", summary)]


def _next_steps(
    job: Job, reason: EndReason | None, can_resubmit: bool, can_continue: bool, memory_field: str
) -> tuple[str, tuple[str, ...]]:
    """Return the lead line and bullets saying what to do about ``job``, or empty.

    Advice names only what applies: a cluster job whose output may still be
    on the cluster is pointed at ``Check now``; the scheduler's limits apply
    only to a cluster job the dialog can run again.
    """

    if has_unretrieved_cluster_output(job):
        return "", (CHECK_NOW_STEP,)
    if not is_cluster_job(job):
        return "", ()
    if reason == EndReason.OUT_OF_MEMORY and can_resubmit:
        return out_of_memory_steps(memory_field)
    resubmit = quote_control("Resubmit…")
    continue_relax = quote_control("Continue relaxation…")
    max_runtime = quote_control("Maximum runtime")
    if reason == EndReason.WALLTIME and can_resubmit and can_continue:
        return "To run it again, either:", (
            f"{resubmit} with a longer {max_runtime}",
            f"{continue_relax} to change its parameters as well",
        )
    if reason == EndReason.WALLTIME and (can_resubmit or can_continue):
        button = resubmit if can_resubmit else continue_relax
        return "To run it again:", (f"{button} with a longer {max_runtime}",)
    if reason == EndReason.NODE_FAILURE and can_resubmit:
        return "", (f"{resubmit} to run it again",)
    return "", ()


def failure_next_step(job: Job, *, can_resubmit: bool, memory_field: str = "") -> str:
    """Return the failed-job dialog's next steps for ``job`` as one line, or empty.

    The steps :func:`failed_job_report` gives for ``job``'s recorded cause,
    with no ``Continue relaxation…`` (the Job Dashboard's rows do not offer
    it): a lead and one step read as one sentence (``To run it again:
    'Resubmit…' with a longer 'Maximum runtime'``), and two choices are
    joined with ``or``. ``can_resubmit`` says whether ``Resubmit…`` applies
    to ``job``, so that no step names an action its row does not offer;
    ``memory_field`` is as for :func:`failed_job_report`.
    """

    lead, steps = _next_steps(job, job.end_reason, can_resubmit, False, memory_field)
    if not steps:
        return ""
    if len(steps) == 1:
        return f"{lead} {steps[0]}" if lead else steps[0]
    choices = " or ".join(steps)
    return f"{lead.removesuffix(':')} {choices}" if lead else choices


def failure_tooltip(job: Job, *, can_resubmit: bool, memory_field: str = "") -> str:
    """Return the Job Dashboard Status tooltip's account of why ended ``job`` did not finish.

    The cause, then at most one next step. The cause is the failed-job
    dialog's headline for the recorded cause and message
    (:func:`failure_headline`; no log is read), with the refusal after a
    submission that could not be made. The next step is
    :func:`failure_next_step`; a failure with no recognised cause but a
    recorded message, and a CASTEP error with no line of its own (CASTEP's
    line is in its ``.err`` file), point at Inspect instead. A job whose row offers
    ``Check now`` for a reason the cause does not give
    (:func:`~mufinder.services.job_monitoring.check_now_reason`) has no next
    step here: the tooltip's line on ``Check now`` follows and names it.
    Longer advice, the recorded message and the logs are in the failed-job
    dialog.
    """

    reason = job.end_reason
    cause = failure_headline(FailureDiagnosis(reason=reason), job.error_message)
    if reason == EndReason.SUBMISSION:
        refusal = failure_message_line(job.error_message, fallback="")
        if refusal:
            cause = f"{cause}: {refusal}"
    step = ""
    if not check_now_reason(job):
        step = failure_next_step(job, can_resubmit=can_resubmit, memory_field=memory_field)
        undiagnosed = reason in (None, EndReason.UNKNOWN) and bool(
            (job.error_message or "").strip()
        )
        generic_castep_error = (
            reason == EndReason.CASTEP_ERROR and cause == FAILURE_HEADLINES[EndReason.CASTEP_ERROR]
        )
        if not step and (undiagnosed or generic_castep_error):
            step = INSPECT_LOGS_STEP
    return "\n\n".join(part for part in (cause, step) if part)


def castep_memory_report(
    output_dir: Path,
    seed_name: str,
    *,
    not_before: datetime | None = None,
) -> CastepMemoryReport | None:
    """Read what ``seed_name``'s CASTEP output in ``output_dir`` says about memory.

    The candidates are the job progress reader's names for a farmed job
    (:func:`~mufinder.services.job_progress.castep_output_names`):
    ``<seed>_farm001.castep`` first (the farms run the same input, so the
    first stands for all of them), then ``<seed>.castep``. Only a file written
    since ``not_before`` (the job's submission) counts, so a fresh farm output
    shows the failed run was farmed whatever its row says now, and an older
    file, the previous run's in a reused folder, is skipped. ``None`` when no
    candidate is fresh and readable.
    """

    for name in castep_output_names(seed_name, farm_count=2):
        path = output_dir / name
        try:
            if not path.is_file() or not _modified_since(path, not_before):
                continue
            return parse_castep_memory_report(path)
        except OSError:
            continue
    return None


def out_of_memory_facts(report: CastepMemoryReport | None) -> tuple[tuple[str, str], ...]:
    """Return the failed-job dialog's facts for a job that ran out of memory.

    CASTEP's estimate of the memory per process and the run's k-point and
    process counts, each when the output printed it.
    """

    facts: list[tuple[str, str]] = []
    if report is not None and report.memory_per_process:
        facts.append(
            (
                "CASTEP's estimate",
                f"{report.memory_per_process} per process (real use is often higher)",
            )
        )
    layout = _parallel_layout(report)
    if layout:
        facts.append(("Run", layout))
    return tuple(facts)


def _parallel_layout(report: CastepMemoryReport | None) -> str:
    """Return ``4 k-points on 8 MPI processes in 2 farms``, or the parts printed."""

    if report is None:
        return ""
    parts: list[str] = []
    if report.kpoint_count is not None:
        parts.append(plural(report.kpoint_count, "k-point"))
    if report.process_count is not None:
        processes = plural(report.process_count, "MPI process", "MPI processes")
        parts.append(f"on {processes}" if parts else processes)
        if report.farm_count is not None and report.farm_count > 1:
            parts.append(f"in {report.farm_count} farms")
    return " ".join(parts)


def group_reports_by_headline(
    reports: Sequence[FailedJobReport],
) -> list[tuple[str, list[FailedJobReport]]]:
    """Group ``reports`` by headline, in the order each headline first appears."""

    groups: dict[str, list[FailedJobReport]] = {}
    for report in reports:
        groups.setdefault(report.headline, []).append(report)
    return list(groups.items())


def _remote_logs_hint(job: Job) -> str:
    """Return where a cluster job's logs may still be, as a sentence with a leading space.

    Empty for a local job or one with no remote directory recorded.
    """

    remote_directory = (job.remote_directory or "").strip()
    if not is_cluster_job(job) or not remote_directory:
        return ""
    return f" They may still be on {job.execution_target.strip()} in {remote_directory}."


def failure_log_files(job: Job, output_dir: Path, seed_name: str) -> list[Path]:
    """Return ``job``'s scheduler and CASTEP error logs in ``output_dir``."""

    return find_failure_log_files(output_dir, [job.label, seed_name], job.remote_job_id)


def _this_runs_logs(job: Job, logs: Iterable[Path]) -> list[Path]:
    """Return the ``logs`` written since ``job`` was submitted, all of them with no time.

    A log older than the submission is an earlier run's in the same folder.
    """

    return [path for path in logs if _is_fresh(path, job.submitted_at)]


def _read_failure_logs(
    job: Job, output_dir: Path, seed_name: str
) -> tuple[str, int, list[tuple[Path, OSError]]]:
    """Read this run's failure logs once, returning ``(excerpt, readable_count, unreadable)``."""

    found = failure_log_files(job, output_dir, seed_name)
    candidates = _this_runs_logs(job, found)
    if not candidates:
        hint = _remote_logs_hint(job)
        if found:
            return (
                "This run's error and scheduler log files are not in the output folder, "
                f"only an earlier run's.{hint}",
                0,
                [],
            )
        if hint:
            return (
                f"No error or scheduler log files have been retrieved to the output folder.{hint}",
                0,
                [],
            )
        return "No .err or SLURM output files were found in the output folder.", 0, []

    blocks: list[str] = []
    readable = 0
    unreadable: list[tuple[Path, OSError]] = []
    for path in candidates:
        text, error = _read_error_contexts_with_status(path)
        blocks.append(f"[{path.name}]\n{text}")
        if error is None:
            readable += 1
        else:
            unreadable.append((path, error))
    return "\n\n".join(blocks), readable, unreadable


def failure_log_excerpt(job: Job, output_dir: Path, seed_name: str) -> str:
    """Return the context around the failure lines of each of ``job``'s logs.

    Logs last modified before ``job`` was submitted are an earlier run's in
    the same folder and are left out; with no submission time recorded,
    every log counts.
    """

    excerpt, _readable, _unreadable = _read_failure_logs(job, output_dir, seed_name)
    return excerpt


def _read_error_contexts_with_status(
    path: Path, *, context_lines: int = 2, max_matches: int = 8
) -> tuple[str, OSError | None]:
    try:
        lines = read_log_tail(path, EXCERPT_TAIL_BYTES).splitlines()
    except OSError as exc:
        return f"Could not read file: {exc}", exc

    if not lines:
        return "[File is empty]", None

    matched_indexes = [index for index, line in enumerate(lines) if _ERROR_MARKER.search(line)]
    if not matched_indexes:
        tail = lines[-min(len(lines), 20) :]
        start_line = len(lines) - len(tail) + 1
        return (
            "\n".join(f"{index}: {line}" for index, line in enumerate(tail, start=start_line)),
            None,
        )

    excerpts: list[str] = []
    covered: set[int] = set()
    for match_index in matched_indexes[:max_matches]:
        start = max(0, match_index - context_lines)
        stop = min(len(lines), match_index + context_lines + 1)
        if any(index in covered for index in range(start, stop)):
            continue
        covered.update(range(start, stop))
        excerpts.append("\n".join(f"{index + 1}: {lines[index]}" for index in range(start, stop)))

    return "\n\n…\n\n".join(excerpts), None


def read_error_contexts(path: Path, *, context_lines: int = 2, max_matches: int = 8) -> str:
    """Return numbered lines around each error marker in the tail of ``path``.

    A file with no marker gives its last 20 lines. Never raises: an unreadable
    file gives a ``Could not read file`` line instead.
    """

    text, _error = _read_error_contexts_with_status(
        path, context_lines=context_lines, max_matches=max_matches
    )
    return text


def _modified_since(path: Path, not_before: datetime | None) -> bool:
    """Return whether ``path`` was last modified at or after ``not_before``.

    Raises :class:`OSError` when ``path`` cannot be read.
    """

    if not_before is None:
        return True
    modified = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
    threshold = not_before if not_before.tzinfo is not None else not_before.replace(tzinfo=UTC)
    return modified >= threshold - _FRESHNESS_SLACK


def _is_fresh(path: Path, not_before: datetime | None) -> bool:
    """Return whether ``path`` is readable and was written since ``not_before``."""

    try:
        return _modified_since(path, not_before)
    except OSError:
        return False


def _fresh_log_text(path: Path, not_before: datetime | None) -> str | None:
    try:
        if not _modified_since(path, not_before):
            return None
        return read_log_tail(path)
    except OSError:
        return None


def _scheduler_evidence(sources: Sequence[tuple[str, str]]) -> FailureDiagnosis | None:
    """Return the highest-priority scheduler cause across ``(source, text)`` pairs."""

    split = [
        (source, [line.strip() for line in text.splitlines() if line.strip()])
        for source, text in sources
    ]
    for reason, pattern in _SCHEDULER_PATTERNS:
        for source, lines in split:
            for line in lines:
                if pattern.search(line):
                    return FailureDiagnosis(reason=reason, evidence=line, evidence_source=source)
    return None


def _first_castep_error_line(text: str, *, require_cause: bool = True) -> str:
    """Return the first line of a ``.err`` file that names an actual error or cause.

    MPI launcher abort boilerplate, stack-trace headings, module chatter and
    harmless warnings/notes are always skipped so they are never promoted to
    the failed-job headline (they stay visible in Details). When
    ``require_cause`` is true (generic ``<seed>.err`` stderr files), a plain
    line must also match :data:`_CASTEP_ERR_CAUSE` or be a non-abort ruled
    launcher notice. CASTEP's own per-rank ``.NNNN.err`` files pass
    ``require_cause=False`` so genuine CASTEP errors without a listed marker
    are still preserved.
    """

    parts = _message_parts(text)
    aborted = any(kind == "abort" for kind, _line in parts)
    for kind, line in parts:
        if not line or (kind == "component" and aborted):
            continue
        if _CASTEP_ERR_NOISE.match(line) or _INCIDENTAL_ERR_LINE.match(line):
            continue
        if not require_cause or kind == "notice" or _CASTEP_ERR_CAUSE.search(line):
            return line
    return ""


def _printable(text: str) -> str:
    """Return ``text`` without NUL characters, which Open MPI 5 starts its notices with."""

    return text.replace("\0", "")


def _one_line(text: str) -> str:
    """Return ``text`` on one line, its whitespace runs collapsed."""

    return " ".join(_printable(text).split())
