from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mufinder.castep_io.output_parser import CastepMemoryReport
from mufinder.domain.cluster import ADDQUEUE_MEMORY_FIELD, SLURM_MEMORY_FIELD
from mufinder.domain.enums import EndReason, JobStatus, WorkflowStage
from mufinder.domain.models import Job
from mufinder.domain.text import quote_control
from mufinder.services.failure_diagnosis import (
    failure_log_excerpt,
    EXCERPT_TAIL_BYTES,
    FAILURE_REASON_LABELS,
    FAILURE_REASON_SUMMARIES,
    CHECK_NOW_STEP,
    FAILURE_HEADLINES,
    INSPECT_LOGS_STEP,
    MISSING_SCHEDULER_ENTRY_FAILURE_MESSAGE,
    NO_STATED_CAUSE,
    NO_RECORDED_CAUSE_HEADLINE,
    NO_STATED_CAUSE_HEADLINE,
    PARTIAL_UNREADABLE_LOGS_HEADLINE,
    RETRIEVAL_FAILURE_PREFIX,
    UNDIAGNOSED_HEADLINE,
    UNDIAGNOSED_SUMMARY,
    UNREADABLE_LOGS_HEADLINE,
    failure_status_reason,
    FailureDiagnosis,
    diagnose_failure,
    failed_job_report,
    failure_headline,
    failure_log_files,
    failure_reason_label,
    failure_reason_summary,
    failure_tooltip,
    find_failure_log_files,
    castep_memory_report,
    group_reports_by_headline,
    out_of_memory_facts,
    read_error_contexts,
    read_log_tail,
)
from mufinder.services.job_monitoring import RESULT_NOT_RECORDED_PREFIX
from tests.support.castep_output import RUN_BANNER, memory_run_text
from tests.support.launcher_messages import (
    EXECUTABLE_NOT_FOUND,
    NOT_ENOUGH_SLOTS,
    NOT_ENOUGH_SLOTS_WITHOUT_HELP_FILES,
    OPEN_MPI_5_ABORT_NOTICE,
    OPEN_MPI_5_ABORT_WITHOUT_HELP_FILES,
    OPEN_MPI_ABORT_NOTICE,
    missing_help_notice,
)


_SLURM_TIMEOUT = (
    "slurmstepd: error: *** JOB 4242 ON node017 CANCELLED AT 2026-10-04T10:00:00 "
    "DUE TO TIME LIMIT ***"
)


_TCP_COMPONENT_LINE = (
    "[node01][[37140,1],1][btl_tcp_endpoint.c:626:mca_btl_tcp_endpoint_recv_connect_ack] "
    "received unexpected process identifier [[37140,1],0]"
)


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("log_text", "reason"),
    [
        (f"mpirun noise\n{_SLURM_TIMEOUT}\n", EndReason.WALLTIME),
        ("=>> PBS: job killed: walltime 7210 exceeded limit 7200\n", EndReason.WALLTIME),
        (
            "slurmstepd: error: Detected 1 oom-kill event(s) in StepId=4242.0. "
            "Some of your processes may have been killed by the cgroup out-of-memory handler.\n",
            EndReason.OUT_OF_MEMORY,
        ),
        ("slurmstepd: error: Exceeded job memory limit\n", EndReason.OUT_OF_MEMORY),
        (
            "slurmstepd: error: *** JOB 4242 ON node017 CANCELLED AT 2026-10-04T10:00:00 "
            "DUE TO NODE FAILURE ***\n",
            EndReason.NODE_FAILURE,
        ),
    ],
)
def test_scheduler_log_evidence_is_classified(
    tmp_path: Path, log_text: str, reason: EndReason
) -> None:
    log = _write(tmp_path / "slurm-4242.out", log_text)

    diagnosis = diagnose_failure("CASTEP did not report successful completion.", [log])

    assert diagnosis.reason == reason
    assert diagnosis.evidence_source == "slurm-4242.out"
    assert diagnosis.evidence in log_text


def test_scheduler_state_in_message_is_classified() -> None:
    diagnosis = diagnose_failure("Scheduler reported the job as OUT_OF_MEMORY.", [])

    assert diagnosis.reason == EndReason.OUT_OF_MEMORY
    assert diagnosis.evidence_source == "failure message"


def test_scheduler_kill_outranks_castep_error_file(tmp_path: Path) -> None:
    err = _write(tmp_path / "seed.0001.err", "Error in allocate: out of memory\n")
    log = _write(tmp_path / "slurm-1.out", _SLURM_TIMEOUT)

    diagnosis = diagnose_failure(None, [err, log])

    assert diagnosis.reason == EndReason.WALLTIME


def test_castep_error_file_gives_first_meaningful_line(tmp_path: Path) -> None:
    err = _write(
        tmp_path / "seed.0001.err",
        "\n Current trace stack:\n Error in parameters: unrecognised keyword FOO\n",
    )

    diagnosis = diagnose_failure("CASTEP did not report successful completion.", [err])

    assert diagnosis == FailureDiagnosis(
        reason=EndReason.CASTEP_ERROR,
        evidence="Error in parameters: unrecognised keyword FOO",
        evidence_source="seed.0001.err",
    )


def test_empty_castep_error_file_is_not_evidence(tmp_path: Path) -> None:
    err = _write(tmp_path / "seed.err", "\n\n")

    assert diagnose_failure("process exited with code 1", [err]).reason is None


@pytest.mark.parametrize(
    "message",
    [
        f"{RETRIEVAL_FAILURE_PREFIX}: no such file",
        MISSING_SCHEDULER_ENTRY_FAILURE_MESSAGE,
    ],
)
def test_retrieval_failures_are_output_unavailable(message: str) -> None:
    assert diagnose_failure(message, []).reason == EndReason.OUTPUT_UNAVAILABLE


def test_retrieval_failure_after_walltime_kill_reports_walltime(tmp_path: Path) -> None:
    log = _write(tmp_path / "slurm-9.out", _SLURM_TIMEOUT)

    diagnosis = diagnose_failure(f"{RETRIEVAL_FAILURE_PREFIX}: seed.castep missing", [log])

    assert diagnosis.reason == EndReason.WALLTIME


def test_unrecognised_failure_has_no_reason() -> None:
    diagnosis = diagnose_failure("Something odd happened.", [])

    assert diagnosis.reason is None
    assert diagnosis.summary == UNDIAGNOSED_SUMMARY


def test_logs_older_than_submission_are_ignored(tmp_path: Path) -> None:
    log = _write(tmp_path / "slurm-1.out", _SLURM_TIMEOUT)
    an_hour_ago = (datetime.now(tz=UTC) - timedelta(hours=1)).timestamp()
    os.utime(log, (an_hour_ago, an_hour_ago))

    stale = diagnose_failure(None, [log], not_before=datetime.now(tz=UTC))
    fresh = diagnose_failure(None, [log], not_before=datetime.now(tz=UTC) - timedelta(days=1))

    assert stale.reason is None
    assert fresh.reason == EndReason.WALLTIME


def test_missing_log_file_is_skipped(tmp_path: Path) -> None:
    assert diagnose_failure(None, [tmp_path / "gone.err"]).reason is None


def test_every_reason_has_a_label_and_summary() -> None:
    # A cancellation reads "cancelled" and an unknown cause shows the job's message.
    for reason in set(EndReason) - {EndReason.CANCELLED, EndReason.UNKNOWN}:
        assert FAILURE_REASON_LABELS[reason]
        assert FAILURE_REASON_SUMMARIES[reason]
        assert failure_reason_label(reason) == FAILURE_REASON_LABELS[reason]
        assert failure_reason_summary(reason) == FAILURE_REASON_SUMMARIES[reason]
    assert failure_reason_label(None) == ""
    assert failure_reason_summary(None) == UNDIAGNOSED_SUMMARY
    assert failure_reason_label(EndReason.UNKNOWN) == ""
    assert failure_reason_summary(EndReason.UNKNOWN) == UNDIAGNOSED_SUMMARY


def test_find_failure_log_files_prefers_job_specific_logs(tmp_path: Path) -> None:
    for name in ("seed.err", "slurm-77.out", "seed_farm002.0003.err", "seed.0001.err", "other.err"):
        _write(tmp_path / name, "x")

    found = find_failure_log_files(tmp_path, ["seed"], "77")

    assert [path.name for path in found] == [
        "seed.err",
        "slurm-77.out",
        "seed.0001.err",
        "seed_farm002.0003.err",
    ]


def test_find_failure_log_files_falls_back_to_any_log(tmp_path: Path) -> None:
    _write(tmp_path / "other.err", "x")
    _write(tmp_path / "slurm-5.out", "x")

    found = find_failure_log_files(tmp_path, ["seed"], None)

    assert [path.name for path in found] == ["other.err", "slurm-5.out"]
    assert find_failure_log_files(tmp_path / "missing", ["seed"], "5") == []


def test_read_log_tail_truncates_large_files(tmp_path: Path) -> None:
    path = _write(tmp_path / "big.out", "first line\n" + "x" * 50 + "\nlast line\n")

    assert read_log_tail(path) == path.read_text(encoding="utf-8")
    tail = read_log_tail(path, max_bytes=20)
    assert tail.startswith("[… truncated] …\n")
    assert tail.endswith("last line\n")
    assert "first line" not in tail


def _job(label: str = "job_failed", *, message: str | None = None) -> Job:
    return Job(
        label=label,
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
        status=JobStatus.ENDED,
        end_reason=EndReason.UNKNOWN,
        error_message=message,
    )


_SCF = "CASTEP exited with status 1: SCF cycles did not converge"
#: The local runner's message for a process that exited non-zero with nothing on stderr.
_EXIT_CODE_MESSAGE = "Process exited with code 1."
_CASTEP_ERROR = FailureDiagnosis(
    reason=EndReason.CASTEP_ERROR,
    evidence="Error in keyword block: KEYWORD not recognised",
    evidence_source="job.0001.err",
)


@pytest.mark.parametrize(
    ("diagnosis", "message", "headline"),
    [
        (FailureDiagnosis(reason=EndReason.WALLTIME), _SCF, "Ran out of time"),
        (FailureDiagnosis(reason=EndReason.OUT_OF_MEMORY), None, "Ran out of memory"),
        # A CASTEP error is headed by its .err line, then the message's line, then its cause.
        (_CASTEP_ERROR, OPEN_MPI_ABORT_NOTICE, "Error in keyword block: KEYWORD not recognised"),
        (FailureDiagnosis(reason=EndReason.CASTEP_ERROR), f"{_SCF}\nmore", _SCF),
        (
            FailureDiagnosis(reason=EndReason.CASTEP_ERROR),
            OPEN_MPI_ABORT_NOTICE,
            "CASTEP stopped with an error",
        ),
        # The local runner's exit-code line says nothing more than the cause.
        (
            FailureDiagnosis(reason=EndReason.CASTEP_ERROR),
            _EXIT_CODE_MESSAGE,
            "CASTEP stopped with an error",
        ),
        # An .err line still heads it.
        (_CASTEP_ERROR, _EXIT_CODE_MESSAGE, "Error in keyword block: KEYWORD not recognised"),
        (FailureDiagnosis(), _EXIT_CODE_MESSAGE, _EXIT_CODE_MESSAGE),
        (FailureDiagnosis(), f"  {_SCF}\n", _SCF),
        (FailureDiagnosis(), "  ", NO_RECORDED_CAUSE_HEADLINE),
        # No log was read, so none is said to have been.
        (FailureDiagnosis(reason=EndReason.UNKNOWN), None, "No cause recorded"),
        # A launcher notice that says nothing about the cause is never the headline.
        (FailureDiagnosis(), OPEN_MPI_ABORT_NOTICE, NO_STATED_CAUSE_HEADLINE),
    ],
    ids=[
        "cause",
        "cause-without-message",
        "castep-error-line",
        "castep-error-message-line",
        "castep-error-only",
        "castep-error-exit-code",
        "castep-error-line-exit-code",
        "unknown-exit-code",
        "message-line",
        "blank-message",
        "nothing",
        "abort-notice",
    ],
)
def test_headline_is_the_most_specific_line_known(diagnosis, message, headline) -> None:
    assert failure_headline(diagnosis, message) == headline


@pytest.mark.parametrize(
    ("logs", "headline"),
    [(True, UNDIAGNOSED_HEADLINE), (False, NO_RECORDED_CAUSE_HEADLINE)],
    ids=["logs-read", "no-logs"],
)
def test_a_report_with_no_cause_says_whether_logs_were_read(
    tmp_path: Path, logs: bool, headline: str
) -> None:
    job = _job()
    if logs:
        _write(tmp_path / f"{job.label}.err", "nothing useful\n")

    report = failed_job_report(job, FailureDiagnosis(), tmp_path, job.label)

    assert report.headline == headline


def test_every_cause_has_a_short_headline() -> None:
    for reason in set(EndReason) - {EndReason.UNKNOWN}:
        headline = FAILURE_HEADLINES[reason]
        assert len(headline.split()) <= 6
        assert not headline.endswith(".")
    assert NO_STATED_CAUSE_HEADLINE == NO_STATED_CAUSE.rstrip(".")


def test_report_headed_by_a_line_of_the_message_keeps_the_whole_message(tmp_path: Path) -> None:
    message = f"Error in parameters file\n{OPEN_MPI_ABORT_NOTICE}"
    job = _job(message=message)

    report = failed_job_report(job, FailureDiagnosis(), tmp_path, job.label)

    assert report.headline == "Error in parameters file"
    assert report.details[0] == ("Recorded message", message.strip())


def test_report_without_an_output_folder_says_so(tmp_path: Path) -> None:
    job = _job(message="CASTEP exited with status 1: SCF cycles did not converge")

    report = failed_job_report(job, FailureDiagnosis(), tmp_path / "gone", job.label)

    assert report.headline == "CASTEP exited with status 1: SCF cycles did not converge"
    assert report.facts == (("Output folder", "Not found"),)
    # With no folder there is no log excerpt: the recorded message is all there is.
    assert report.details == (("Recorded message", job.error_message),)
    assert report.output_directory is None
    assert (report.job_id, report.label, report.status) == (job.id, job.label, "failed")


def test_report_lists_the_message_the_evidence_and_the_log_excerpt(tmp_path: Path) -> None:
    job = _job(message="process failed")
    _write(tmp_path / "job_failed.err", "line 1\nfatal error\nline 3\n")
    diagnosis = FailureDiagnosis(
        reason=EndReason.CASTEP_ERROR, evidence="line 1", evidence_source="job_failed.err"
    )

    report = failed_job_report(job, diagnosis, tmp_path, job.label)

    # The CASTEP error's own line heads the report, and Details names its file.
    assert report.headline == "line 1"
    assert report.facts == ()
    assert [label for label, _text in report.details] == [
        "Recorded message",
        "From job_failed.err",
        "Log excerpt",
    ]
    assert report.details[:2] == (
        ("Recorded message", "process failed"),
        ("From job_failed.err", "line 1"),
    )
    excerpt = report.details[2][1]
    assert excerpt.startswith("[job_failed.err]\n")
    assert "2: fatal error" in excerpt
    assert report.output_directory == tmp_path


def test_report_does_not_repeat_the_headline_or_the_message(tmp_path: Path) -> None:
    message = f"{RETRIEVAL_FAILURE_PREFIX}: timeout"
    job = _job(message=message)
    diagnosis = FailureDiagnosis(
        reason=EndReason.OUTPUT_UNAVAILABLE, evidence=message, evidence_source="failure message"
    )

    report = failed_job_report(job, diagnosis, tmp_path, job.label)

    assert report.details == (
        ("Recorded message", message),
        ("Log excerpt", "No .err or SLURM output files were found in the output folder."),
    )


def test_reports_group_by_headline_in_first_seen_order(tmp_path: Path) -> None:
    walltime = FailureDiagnosis(reason=EndReason.WALLTIME)
    reports = [
        failed_job_report(_job("a"), walltime, None, "a"),
        failed_job_report(_job("b", message="exit 137"), FailureDiagnosis(), None, "b"),
        failed_job_report(_job("c"), walltime, None, "c"),
    ]

    groups = group_reports_by_headline(reports)

    assert [(headline, [r.label for r in members]) for headline, members in groups] == [
        ("Ran out of time", ["a", "c"]),
        ("exit 137", ["b"]),
    ]


def test_failure_log_files_prefers_numbered_error_files(tmp_path: Path) -> None:
    job = _job()
    _write(tmp_path / "job_failed.0001.err", "rank 1 error\n")
    _write(tmp_path / "job_failed.0002.err", "rank 2 error\n")
    _write(tmp_path / "unrelated.err", "other error\n")

    assert [path.name for path in failure_log_files(job, tmp_path, job.label)] == [
        "job_failed.0001.err",
        "job_failed.0002.err",
    ]
    assert failure_log_files(job, tmp_path / "does_not_exist", job.label) == []


def test_failure_log_files_finds_the_scheduler_output(tmp_path: Path) -> None:
    job = _job()
    job.remote_job_id = "771300"
    _write(tmp_path / "slurm-771300.out", "running job\nslurm error: out of memory\n")

    (path,) = failure_log_files(job, tmp_path, job.label)

    assert path.name == "slurm-771300.out"
    assert "2: slurm error: out of memory" in read_error_contexts(path)


def test_read_error_contexts_handles_empty_missing_and_unmarked_files(tmp_path: Path) -> None:
    small = _write(tmp_path / "small.err", "first line\nerror here\nthird line\n")
    empty = _write(tmp_path / "empty.err", "")
    quiet = _write(tmp_path / "quiet.out", "".join(f"line {n}\n" for n in range(1, 31)))

    assert read_error_contexts(empty) == "[File is empty]"
    assert read_error_contexts(tmp_path / "missing.err").startswith("Could not read file")
    assert read_error_contexts(small) == "1: first line\n2: error here\n3: third line"
    assert read_error_contexts(quiet).splitlines()[0] == "11: line 11"


def test_the_excerpt_of_a_large_file_reads_only_its_tail(tmp_path: Path) -> None:
    path = tmp_path / "huge.out"
    first_line = "FIRST-LINE-SENTINEL " + ("x" * 200) + "\n"
    filler_line = "y" * 500 + "\n"
    with path.open("w", encoding="utf-8") as handle:
        handle.write(first_line)
        for _ in range(EXCERPT_TAIL_BYTES // len(filler_line) + 10):
            handle.write(filler_line)
        handle.write("LAST-LINE-SENTINEL\n")
    assert path.stat().st_size > EXCERPT_TAIL_BYTES

    excerpt = read_error_contexts(path)
    assert "FIRST-LINE-SENTINEL" not in excerpt
    assert "LAST-LINE-SENTINEL" in excerpt


def test_evidence_taken_from_the_recorded_message_is_not_repeated(tmp_path: Path) -> None:
    message = f"slurmstepd: noise\n{_SLURM_TIMEOUT}"
    job = _job(message=message)
    diagnosis = diagnose_failure(message, [])

    report = failed_job_report(job, diagnosis, tmp_path, job.label)

    assert diagnosis.evidence_source == "failure message"
    assert report.details == (
        ("Recorded message", message),
        ("Log excerpt", "No .err or SLURM output files were found in the output folder."),
    )


@pytest.mark.parametrize(
    ("reason", "message", "expected"),
    [
        (EndReason.WALLTIME, "scheduler said TIMEOUT", "walltime"),
        (EndReason.CASTEP_ERROR, "SCF did not converge\nmore", "SCF did not converge"),
        (EndReason.CASTEP_ERROR, None, "CASTEP"),
        (None, "  process exited with code 1\n", "process exited with code 1"),
        (None, None, ""),
        # An MPI launcher's notice: rules, boilerplate and blank lines say nothing.
        (None, OPEN_MPI_ABORT_NOTICE, NO_STATED_CAUSE),
        (EndReason.UNKNOWN, OPEN_MPI_5_ABORT_NOTICE, NO_STATED_CAUSE),
        (None, OPEN_MPI_5_ABORT_WITHOUT_HELP_FILES, NO_STATED_CAUSE),
        # A CASTEP error's own line is in its .err file, so the label stands in.
        (EndReason.CASTEP_ERROR, OPEN_MPI_ABORT_NOTICE, "CASTEP"),
        (EndReason.CASTEP_ERROR, OPEN_MPI_5_ABORT_WITHOUT_HELP_FILES, "CASTEP"),
        (EndReason.CASTEP_ERROR, _EXIT_CODE_MESSAGE, "CASTEP"),
        (EndReason.CASTEP_ERROR, "process exited with code 137", "CASTEP"),
        (None, f"\n{OPEN_MPI_ABORT_NOTICE}Error in parameters file\n", "Error in parameters file"),
        # The launcher's own causes come in the same ruled blocks and are shown.
        (
            None,
            EXECUTABLE_NOT_FOUND,
            "mpirun was unable to find the specified executable file, and therefore "
            "did not launch the job.",
        ),
        (
            None,
            NOT_ENOUGH_SLOTS,
            "There are not enough slots available in the system to satisfy the 64 "
            "slots that were requested by the application",
        ),
        (
            None,
            NOT_ENOUGH_SLOTS_WITHOUT_HELP_FILES,
            "MPI launcher error: prte-rmaps-base:alloc-error",
        ),
        # A process killed by a signal is a cause, and a topic may hold spaces.
        (
            None,
            missing_help_notice("prun:proc-aborted-strsignal"),
            "MPI launcher error: prun:proc-aborted-strsignal",
        ),
        (
            None,
            missing_help_notice("prte-rmaps-base:binding not supported"),
            "MPI launcher error: prte-rmaps-base:binding not supported",
        ),
        (None, "application called MPI_Abort(MPI_COMM_WORLD, 1) - process 0\n", NO_STATED_CAUSE),
        # Without an abort to explain the stop, a component's own line is all there is.
        (None, _TCP_COMPONENT_LINE, _TCP_COMPONENT_LINE),
    ],
    ids=[
        "walltime",
        "castep-error-line",
        "castep-error-blank",
        "one-line",
        "nothing",
        "abort-notice",
        "abort-notice-open-mpi-5",
        "abort-without-help-files",
        "castep-error-abort-notice",
        "castep-error-abort-without-help-files",
        "castep-error-exit-code",
        "castep-error-exit-code-lower-case",
        "line-after-abort-notice",
        "executable-not-found",
        "not-enough-slots",
        "not-enough-slots-without-help-files",
        "killed-by-signal-without-help-files",
        "topic-with-spaces-without-help-files",
        "mpich-abort",
        "component-line-without-abort",
    ],
)
def test_failure_status_reason_is_the_message_or_the_short_label(reason, message, expected) -> None:
    assert failure_status_reason(reason, message) == expected


def test_excerpt_for_a_cluster_job_points_at_the_remote_folder(tmp_path: Path) -> None:
    # Nothing was retrieved, so the logs can only be on the cluster.
    job = _job()
    job.execution_target = "SCARF"
    job.remote_directory = "/work/user/job_failed"

    excerpt = failure_log_excerpt(job, tmp_path, job.label)

    assert excerpt == (
        "No error or scheduler log files have been retrieved to the output folder. "
        "They may still be on SCARF in /work/user/job_failed."
    )


def test_report_for_a_cluster_job_without_an_output_folder_points_at_the_remote_folder(
    tmp_path: Path,
) -> None:
    job = _job()
    job.execution_target = "SCARF"
    job.remote_directory = "/work/user/job_failed"

    report = failed_job_report(job, FailureDiagnosis(), tmp_path / "missing", job.label)

    assert report.facts == (
        ("Output folder", "Not found"),
        ("Cluster folder", "/work/user/job_failed on SCARF"),
    )


def test_a_cluster_job_whose_only_logs_are_an_earlier_runs_names_its_cluster_folder(
    tmp_path: Path,
) -> None:
    # A continuation reuses its folder; the previous run's scheduler log is not this run's.
    job = _job()
    job.execution_target = "SCARF"
    job.remote_directory = "/work/user/job_failed"
    job.submitted_at = datetime.now(tz=UTC)
    stale = _write(tmp_path / "slurm-1111.out", "old run\n")
    an_hour_ago = (datetime.now(tz=UTC) - timedelta(hours=1)).timestamp()
    os.utime(stale, (an_hour_ago, an_hour_ago))

    report = failed_job_report(job, FailureDiagnosis(), tmp_path, job.label)

    assert report.facts == (("Cluster folder", "/work/user/job_failed on SCARF"),)
    # The excerpt agrees: none of the earlier run's text, and where this run's may be.
    assert report.details == (
        (
            "Log excerpt",
            "This run's error and scheduler log files are not in the output folder, "
            "only an earlier run's. They may still be on SCARF in /work/user/job_failed.",
        ),
    )

    os.utime(stale)  # Written by this run: the logs are here.
    assert failed_job_report(job, FailureDiagnosis(), tmp_path, job.label).facts == ()


_SUBMITTED = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("submitted_at", "logs", "expected"),
    [
        pytest.param(
            _SUBMITTED,
            {"slurm-1111.out": -1},
            "This run's error and scheduler log files are not in the output folder, "
            "only an earlier run's.",
            id="only-an-earlier-runs-log",
        ),
        pytest.param(
            _SUBMITTED,
            {"slurm-1111.out": -1, "slurm-2222.out": 1},
            "[slurm-2222.out]\n1: slurm-2222.out text",
            id="an-earlier-and-a-fresh-log",
        ),
        pytest.param(
            None,
            {"slurm-1111.out": -1},
            "[slurm-1111.out]\n1: slurm-1111.out text",
            id="no-submission-time",
        ),
    ],
)
def test_the_excerpt_shows_only_logs_written_since_the_submission(
    tmp_path: Path, submitted_at: datetime | None, logs: dict[str, int], expected: str
) -> None:
    # A continuation or a rerun reuses its folder; the previous run's logs are not this run's.
    job = _job()
    job.submitted_at = submitted_at
    for name, hours_after_submission in logs.items():
        log = _write(tmp_path / name, f"{name} text\n")
        modified = (_SUBMITTED + timedelta(hours=hours_after_submission)).timestamp()
        os.utime(log, (modified, modified))

    assert failure_log_excerpt(job, tmp_path, job.label) == expected


def test_an_unreadable_fresh_log_still_says_it_could_not_be_read(tmp_path: Path) -> None:
    job = _job()
    job.submitted_at = _SUBMITTED
    log = _write(tmp_path / "slurm-2222.out", "text\n")
    modified = (_SUBMITTED + timedelta(hours=1)).timestamp()
    os.utime(log, (modified, modified))
    log.chmod(0)
    try:
        if os.access(log, os.R_OK):
            pytest.skip("this user can read a file with no read permission")
        excerpt = failure_log_excerpt(job, tmp_path, job.label)
    finally:
        log.chmod(0o644)

    assert excerpt.startswith("[slurm-2222.out]\nCould not read file")


def test_a_job_mufinder_lost_track_of_says_so_in_plain_words() -> None:
    assert failure_reason_label(EndReason.INTERRUPTED) == "lost track"
    assert failure_status_reason(EndReason.INTERRUPTED, "any message") == "lost track"


def test_the_result_not_recorded_prefix_still_imports_from_its_former_module() -> None:
    from mufinder.services import failure_diagnosis, job_monitoring

    assert failure_diagnosis.RESULT_NOT_RECORDED_PREFIX is job_monitoring.RESULT_NOT_RECORDED_PREFIX


# --- Out-of-memory advice -----------------------------------------------------------

_OOM = FailureDiagnosis(reason=EndReason.OUT_OF_MEMORY)


def _oom_report(job: Job, folder: Path):
    memory = castep_memory_report(folder, job.label, not_before=job.submitted_at)
    return failed_job_report(job, _OOM, folder, job.label, memory_report=memory)


_ESTIMATE = ("CASTEP's estimate", "780.6 MB per process (real use is often higher)")


def test_out_of_memory_report_quotes_the_estimate_and_the_layout(tmp_path: Path) -> None:
    job = _job()
    _write(tmp_path / f"{job.label}.castep", memory_run_text(processes=8, kpoints=4))

    report = _oom_report(job, tmp_path)

    assert report.headline == "Ran out of memory"
    assert report.facts == (_ESTIMATE, ("Run", "4 k-points on 8 MPI processes"))


@pytest.mark.parametrize(
    ("output", "facts"),
    [
        (memory_run_text(processes=None, kpoints=None), (_ESTIMATE,)),
        # Killed before CASTEP printed its estimate: the layout alone.
        (memory_run_text(kpoints=None, total=None), (("Run", "8 MPI processes"),)),
        (None, ()),
    ],
    ids=["estimate-only", "layout-only", "no-output"],
)
def test_out_of_memory_report_gives_what_the_output_printed(
    tmp_path: Path, output: str | None, facts
) -> None:
    job = _job()
    if output is not None:
        _write(tmp_path / f"{job.label}.castep", output)

    assert _oom_report(job, tmp_path).facts == facts


def test_out_of_memory_report_without_an_output_folder_says_so(tmp_path: Path) -> None:
    job = _job()

    report = failed_job_report(job, _OOM, tmp_path / "gone", job.label)

    assert report.facts == (("Output folder", "Not found"),)


def test_out_of_memory_report_reads_the_first_farm_of_a_farmed_job(tmp_path: Path) -> None:
    job = _job()
    _write(tmp_path / f"{job.label}.castep", RUN_BANNER)
    _write(tmp_path / f"{job.label}_farm001.castep", memory_run_text(processes=4, farms=2))

    assert _oom_report(job, tmp_path).facts == (
        _ESTIMATE,
        ("Run", "4 k-points on 4 MPI processes in 2 farms"),
    )


def test_out_of_memory_report_skips_a_farm_output_older_than_the_submission(
    tmp_path: Path,
) -> None:
    job = _job()
    job.submitted_at = datetime.now(tz=UTC)
    farm = _write(tmp_path / f"{job.label}_farm001.castep", memory_run_text(processes=64))
    an_hour_ago = (datetime.now(tz=UTC) - timedelta(hours=1)).timestamp()
    os.utime(farm, (an_hour_ago, an_hour_ago))
    _write(tmp_path / f"{job.label}.castep", memory_run_text(processes=8))

    assert _oom_report(job, tmp_path).facts[1] == ("Run", "4 k-points on 8 MPI processes")


def test_out_of_memory_report_ignores_an_output_older_than_the_submission(
    tmp_path: Path,
) -> None:
    job = _job()
    job.submitted_at = datetime.now(tz=UTC)
    output = _write(tmp_path / f"{job.label}.castep", memory_run_text())
    an_hour_ago = (datetime.now(tz=UTC) - timedelta(hours=1)).timestamp()
    os.utime(output, (an_hour_ago, an_hour_ago))

    assert _oom_report(job, tmp_path).facts == ()


def test_out_of_memory_facts_count_in_words() -> None:
    one = CastepMemoryReport(kpoint_count=1, process_count=1)

    assert out_of_memory_facts(one) == (("Run", "1 k-point on 1 MPI process"),)
    assert out_of_memory_facts(None) == ()


@pytest.mark.parametrize(
    "reason", [reason for reason in EndReason if reason is not EndReason.OUT_OF_MEMORY]
)
def test_other_causes_get_no_memory_facts(tmp_path: Path, reason: EndReason) -> None:
    job = _job()
    memory = CastepMemoryReport("780.6 MB", kpoint_count=4, process_count=8)

    report = failed_job_report(
        job, FailureDiagnosis(reason=reason), tmp_path, job.label, memory_report=memory
    )

    assert not any("MB" in value or "k-point" in value for _name, value in report.facts)


# --- What to do next ------------------------------------------------------------------


def _cluster_job(reason: EndReason) -> Job:
    job = _job()
    job.end_reason = reason
    job.execution_target = "SCARF"
    job.remote_directory = "/work/user/job_failed"
    return job


_RESUBMIT_ONLY = {"can_resubmit": True, "can_continue": False}
_OUT_OF_MEMORY_LEAD = "To run it again, request either:"
_MORE_CORES = "more cores per job, so each process holds less"
_BOTH = {"can_resubmit": True, "can_continue": True}
_NEITHER = {"can_resubmit": False, "can_continue": False}


@pytest.mark.parametrize(
    ("reason", "cluster", "buttons", "lead", "steps"),
    [
        # The memory step names the field of the job's own scheduler profile.
        (
            EndReason.OUT_OF_MEMORY,
            True,
            {**_RESUBMIT_ONLY, "memory_field": SLURM_MEMORY_FIELD},
            _OUT_OF_MEMORY_LEAD,
            (f"more {quote_control(SLURM_MEMORY_FIELD)}", _MORE_CORES),
        ),
        (
            EndReason.OUT_OF_MEMORY,
            True,
            {**_RESUBMIT_ONLY, "memory_field": ADDQUEUE_MEMORY_FIELD},
            _OUT_OF_MEMORY_LEAD,
            (f"more {quote_control(ADDQUEUE_MEMORY_FIELD)}", _MORE_CORES),
        ),
        # A profile that is gone names no field.
        (
            EndReason.OUT_OF_MEMORY,
            True,
            _RESUBMIT_ONLY,
            _OUT_OF_MEMORY_LEAD,
            ("more memory for each process", _MORE_CORES),
        ),
        # A local job has no memory or runtime request to change.
        (EndReason.OUT_OF_MEMORY, False, _RESUBMIT_ONLY, "", ()),
        (EndReason.OUT_OF_MEMORY, True, _NEITHER, "", ()),
        (
            EndReason.WALLTIME,
            True,
            _RESUBMIT_ONLY,
            "To run it again:",
            (f"{quote_control('Resubmit…')} with a longer {quote_control('Maximum runtime')}",),
        ),
        (
            EndReason.WALLTIME,
            True,
            _BOTH,
            "To run it again, either:",
            (
                f"{quote_control('Resubmit…')} with a longer {quote_control('Maximum runtime')}",
                f"{quote_control('Continue relaxation…')} to change its parameters as well",
            ),
        ),
        (EndReason.WALLTIME, True, _NEITHER, "", ()),
        (EndReason.NODE_FAILURE, True, _RESUBMIT_ONLY, "", ("'Resubmit…' to run it again",)),
        # Output that may still be on the cluster is fetched, not run again.
        (EndReason.OUTPUT_UNAVAILABLE, True, _BOTH, "", (CHECK_NOW_STEP,)),
        (EndReason.INTERRUPTED, True, _NEITHER, "", (CHECK_NOW_STEP,)),
        (EndReason.INTERRUPTED, False, _BOTH, "", ()),
        # Nothing useful to add: the cause says what to fix.
        (EndReason.CASTEP_ERROR, True, _BOTH, "", ()),
        (EndReason.SUBMISSION, True, _BOTH, "", ()),
        (EndReason.UNKNOWN, True, _BOTH, "", ()),
    ],
    ids=[
        "memory",
        "memory-addqueue",
        "memory-no-profile",
        "memory-local",
        "memory-no-resubmit",
        "walltime",
        "walltime-continue",
        "walltime-no-buttons",
        "node-failure",
        "output-unavailable",
        "lost-track-cluster",
        "lost-track-local",
        "castep-error",
        "submission",
        "unknown",
    ],
)
def test_next_steps_name_only_what_applies_to_the_job(
    tmp_path: Path, reason, cluster, buttons, lead, steps
) -> None:
    job = _cluster_job(reason) if cluster else _job()
    job.end_reason = reason

    report = failed_job_report(job, FailureDiagnosis(reason=reason), tmp_path, job.label, **buttons)

    assert (report.next_steps_lead, report.next_steps) == (lead, steps)
    assert len(report.next_steps) <= 2


#: The most words the cause and next step of a Status tooltip may take.
_TOOLTIP_WORD_LIMIT = 25

_RESUBMIT_FOR_LONGER = (
    f"To run it again: {quote_control('Resubmit…')} with a longer "
    f"{quote_control('Maximum runtime')}"
)
_RESULT_NOT_RECORDED = f"{RESULT_NOT_RECORDED_PREFIX}: disk full"


_TOOLTIP_CASES = [
    (EndReason.WALLTIME, True, True, _SLURM_TIMEOUT, "Ran out of time", _RESUBMIT_FOR_LONGER),
    # A row that does not offer Resubmit is not pointed at it.
    (EndReason.WALLTIME, True, False, _SLURM_TIMEOUT, "Ran out of time", ""),
    (
        EndReason.OUT_OF_MEMORY,
        True,
        True,
        "Scheduler reported the job as OUT_OF_MEMORY.",
        "Ran out of memory",
        f"To run it again, request either more {quote_control(SLURM_MEMORY_FIELD)} or more "
        "cores per job, so each process holds less",
    ),
    (EndReason.OUT_OF_MEMORY, False, True, None, "Ran out of memory", ""),
    (
        EndReason.NODE_FAILURE,
        True,
        True,
        "Scheduler reported the job as NODE_FAIL.",
        "A compute node failed",
        "'Resubmit…' to run it again",
    ),
    (EndReason.CASTEP_ERROR, True, True, "SCF did not converge", "SCF did not converge", ""),
    # Under a known cause the launcher's notice adds nothing to it.
    (
        EndReason.CASTEP_ERROR,
        False,
        True,
        OPEN_MPI_ABORT_NOTICE,
        "CASTEP stopped with an error",
        INSPECT_LOGS_STEP,
    ),
    # CASTEP's own line is in the dialog, so the generic cause points there.
    (
        EndReason.CASTEP_ERROR,
        False,
        True,
        _EXIT_CODE_MESSAGE,
        "CASTEP stopped with an error",
        INSPECT_LOGS_STEP,
    ),
    (
        EndReason.OUTPUT_UNAVAILABLE,
        True,
        True,
        MISSING_SCHEDULER_ENTRY_FAILURE_MESSAGE,
        "Output could not be retrieved",
        CHECK_NOW_STEP,
    ),
    (EndReason.INTERRUPTED, True, True, None, "MuFinder lost track of the job", CHECK_NOW_STEP),
    (EndReason.INTERRUPTED, False, True, None, "MuFinder lost track of the job", ""),
    (
        EndReason.SUBMISSION,
        True,
        True,
        f"sbatch: error: Invalid account\n{OPEN_MPI_ABORT_NOTICE}",
        "Could not be submitted: sbatch: error: Invalid account",
        "",
    ),
    (EndReason.SUBMISSION, True, True, None, "Could not be submitted", ""),
    (
        EndReason.UNKNOWN,
        False,
        True,
        "process exited with code 1",
        "process exited with code 1",
        INSPECT_LOGS_STEP,
    ),
    (
        EndReason.UNKNOWN,
        False,
        True,
        OPEN_MPI_ABORT_NOTICE,
        NO_STATED_CAUSE_HEADLINE,
        INSPECT_LOGS_STEP,
    ),
    (
        EndReason.UNKNOWN,
        False,
        True,
        f"SCF did not converge\n{OPEN_MPI_ABORT_NOTICE}",
        "SCF did not converge",
        INSPECT_LOGS_STEP,
    ),
    (
        EndReason.UNKNOWN,
        False,
        True,
        _EXIT_CODE_MESSAGE,
        _EXIT_CODE_MESSAGE,
        INSPECT_LOGS_STEP,
    ),
    # The tooltip reads no log, so it says only that no cause was recorded.
    (EndReason.UNKNOWN, False, True, None, "No cause recorded", ""),
    # The tooltip's line on Check now, which follows, names the next step.
    (
        EndReason.UNKNOWN,
        True,
        True,
        _RESULT_NOT_RECORDED,
        _RESULT_NOT_RECORDED,
        "",
    ),
]


@pytest.mark.parametrize(
    ("reason", "cluster", "can_resubmit", "message", "cause", "step"),
    _TOOLTIP_CASES,
    ids=[
        "walltime",
        "walltime-no-resubmit",
        "memory",
        "memory-local",
        "node-failure",
        "castep-error",
        "castep-error-abort-notice",
        "castep-error-exit-code",
        "output-unavailable",
        "lost-track-cluster",
        "lost-track-local",
        "submission",
        "submission-no-reason",
        "unknown",
        "unknown-abort-notice",
        "unknown-line-after-abort-notice",
        "unknown-exit-code",
        "unknown-no-message",
        "result-not-recorded",
    ],
)
def test_status_tooltip_gives_the_cause_and_at_most_one_short_next_step(
    reason, cluster, can_resubmit, message, cause, step
) -> None:
    """The cause is the failed-job dialog's headline and the step its next steps, on one line."""

    job = _cluster_job(reason) if cluster else _job()
    job.end_reason = reason
    job.error_message = message

    tooltip = failure_tooltip(job, can_resubmit=can_resubmit, memory_field=SLURM_MEMORY_FIELD)

    assert tooltip == "\n\n".join(part for part in (cause, step) if part)
    assert len(tooltip.split()) <= _TOOLTIP_WORD_LIMIT
    if not can_resubmit:
        assert "Resubmit" not in tooltip


def test_every_failure_cause_has_a_status_tooltip_case() -> None:
    covered = {case[0] for case in _TOOLTIP_CASES}

    # A cancelled job's tooltip has no cause to give.
    assert covered == set(EndReason) - {EndReason.CANCELLED}


def test_a_submission_failure_gives_its_reason_and_no_folders(tmp_path: Path) -> None:
    job = _cluster_job(EndReason.SUBMISSION)
    job.error_message = f"sbatch: error: Invalid account\n{OPEN_MPI_ABORT_NOTICE}"

    report = failed_job_report(
        job, FailureDiagnosis(reason=EndReason.SUBMISSION), tmp_path / "gone", job.label
    )

    assert report.headline == "Could not be submitted"
    assert report.facts == (("Reason", "sbatch: error: Invalid account"),)


def test_details_never_show_nul_characters(tmp_path: Path) -> None:
    # Open MPI 5's launcher starts each of its notices with a NUL character.
    message = f"\0{OPEN_MPI_ABORT_NOTICE}"
    job = _job(message=message)
    _write(tmp_path / f"{job.label}.err", "\0Error in parameters file\n")
    diagnosis = diagnose_failure(message, failure_log_files(job, tmp_path, job.label))

    report = failed_job_report(job, diagnosis, tmp_path, job.label)

    assert report.headline == "Error in parameters file"
    assert all("\0" not in text for _label, text in report.details)
    assert report.details[0] == ("Recorded message", OPEN_MPI_ABORT_NOTICE.strip())


@pytest.mark.parametrize(
    "incidental",
    [
        "Loading castep/24.1\n",
        "Lmod is automatically replacing 'gcc/11' with 'gcc/12'.\n",
        "Warning: permanently added 'node01' to the list of known hosts.\n",
        "Note: The following floating-point exceptions are signalling: IEEE_UNDERFLOW_FLAG\n",
        "srun: Job step aborted: Waiting up to 32 seconds for job step to finish.\n",
        f"{OPEN_MPI_ABORT_NOTICE}\n",
        "Running on host node01\n",
    ],
    ids=[
        "module-load",
        "lmod-replace",
        "warning",
        "fortran-note",
        "srun-aborted",
        "openmpi-abort-boilerplate",
        "plain-info",
    ],
)
def test_incidental_err_lines_are_not_promoted_to_headline(tmp_path: Path, incidental: str) -> None:
    job = _job()
    err = _write(tmp_path / f"{job.label}.err", incidental)

    diagnosis = diagnose_failure(None, [err])
    report = failed_job_report(job, diagnosis, tmp_path, job.label)

    assert diagnosis.reason is None
    assert report.headline == UNDIAGNOSED_HEADLINE
    assert any(label == "Log excerpt" and f"[{err.name}]" in text for label, text in report.details)


def test_real_error_line_after_incidental_chatter_and_numbered_err_priority(tmp_path: Path) -> None:
    stderr = _write(
        tmp_path / "seed.err",
        "Loading castep/24.1\nWarning: old module\nfatal error in setup\n",
    )
    diagnosis = diagnose_failure(None, [stderr])
    assert diagnosis == FailureDiagnosis(
        reason=EndReason.CASTEP_ERROR,
        evidence="fatal error in setup",
        evidence_source="seed.err",
    )

    # Numbered CASTEP rank error files outrank generic job stderr.
    rank_err = _write(tmp_path / "seed.0001.err", "Error in parameters: bad keyword\n")
    ranked = diagnose_failure(None, [stderr, rank_err])
    assert ranked == FailureDiagnosis(
        reason=EndReason.CASTEP_ERROR,
        evidence="Error in parameters: bad keyword",
        evidence_source="seed.0001.err",
    )


@pytest.mark.parametrize(
    "rank_line",
    [
        "SCF not converged",
        "Insufficient memory for calculation",
        "Cell symmetry broken during run",
    ],
    ids=["scf-not-converged", "insufficient-memory", "unlisted-castep-message"],
)
def test_numbered_castep_rank_err_preserves_genuine_errors_over_launcher_stderr(
    tmp_path: Path, rank_line: str
) -> None:
    launcher_stderr = _write(
        tmp_path / "seed.err",
        "Loading castep/24.1\nmpirun: error: rank 0 exited non-zero\n",
    )
    rank_err = _write(
        tmp_path / "seed.0001.err",
        f"{rank_line}\nCurrent trace stack\n main_subroutine\n",
    )

    diagnosis = diagnose_failure(None, [launcher_stderr, rank_err])

    assert diagnosis == FailureDiagnosis(
        reason=EndReason.CASTEP_ERROR,
        evidence=rank_line,
        evidence_source="seed.0001.err",
    )


@pytest.mark.parametrize(
    "line",
    ["SCF not converged", "Insufficient memory for calculation"],
    ids=["scf-not-converged", "insufficient-memory"],
)
def test_generic_err_recognises_convergence_and_insufficient_messages(
    tmp_path: Path, line: str
) -> None:
    stderr = _write(tmp_path / "seed.err", f"Loading castep/24.1\n{line}\n")

    diagnosis = diagnose_failure(None, [stderr])

    assert diagnosis == FailureDiagnosis(
        reason=EndReason.CASTEP_ERROR,
        evidence=line,
        evidence_source="seed.err",
    )


def test_unreadable_log_surfaces_in_headline_and_facts_instead_of_no_cause_found(
    tmp_path: Path,
) -> None:
    job = _job()
    job.submitted_at = _SUBMITTED
    log = _write(tmp_path / "slurm-2222.out", "text\n")
    modified = (_SUBMITTED + timedelta(hours=1)).timestamp()
    os.utime(log, (modified, modified))
    log.chmod(0)
    try:
        if os.access(log, os.R_OK):
            pytest.skip("this user can read a file with no read permission")
        report = failed_job_report(job, FailureDiagnosis(), tmp_path, job.label)
    finally:
        log.chmod(0o644)

    assert report.headline == UNREADABLE_LOGS_HEADLINE
    assert report.headline != UNDIAGNOSED_HEADLINE
    assert ("Log", "Could not read slurm-2222.out: permission denied") in report.facts
    assert any(
        label == "Log excerpt" and text.startswith("[slurm-2222.out]\nCould not read file")
        for label, text in report.details
    )


def test_partially_unreadable_logs_report_partial_headline_and_fact(tmp_path: Path) -> None:
    job = _job()
    job.submitted_at = _SUBMITTED
    readable = _write(tmp_path / f"{job.label}.err", "Loading castep/24.1\n")
    blocked = _write(tmp_path / "slurm-2222.out", "oom\n")
    job.remote_job_id = "2222"
    modified = (_SUBMITTED + timedelta(hours=1)).timestamp()
    os.utime(readable, (modified, modified))
    os.utime(blocked, (modified, modified))
    blocked.chmod(0)
    try:
        if os.access(blocked, os.R_OK):
            pytest.skip("this user can read a file with no read permission")
        report = failed_job_report(job, FailureDiagnosis(), tmp_path, job.label)
    finally:
        blocked.chmod(0o644)

    assert report.headline == PARTIAL_UNREADABLE_LOGS_HEADLINE
    assert ("Log", "Could not read slurm-2222.out: permission denied") in report.facts


def test_inspect_logs_step_quotes_control_name_and_scheduler_headline_is_english() -> None:
    assert INSPECT_LOGS_STEP == "Use 'Inspect…' to see the job's logs."
    assert failure_headline(FailureDiagnosis(), "Scheduler reported the job as BOOT_FAIL.") == (
        "The scheduler reported a node boot failure."
    )
    assert failure_headline(FailureDiagnosis(), "Scheduler reported the job as DEADLINE.") == (
        "The scheduler reported that the job missed its deadline."
    )
