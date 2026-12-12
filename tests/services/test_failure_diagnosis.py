from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mufinder.castep_io.output_parser import CastepMemoryReport
from mufinder.domain.enums import EndReason, JobStatus, WorkflowStage
from mufinder.domain.models import Job
from mufinder.services.failure_diagnosis import (
    failure_log_excerpt,
    EXCERPT_TAIL_BYTES,
    FAILURE_REASON_LABELS,
    FAILURE_REASON_SUMMARIES,
    MISSING_SCHEDULER_ENTRY_FAILURE_MESSAGE,
    FARMED_OUT_OF_MEMORY_NEXT_STEP,
    OUT_OF_MEMORY_NEXT_STEP,
    RETRIEVAL_FAILURE_PREFIX,
    UNDIAGNOSED_SUMMARY,
    failure_status_reason,
    FailureDiagnosis,
    diagnose_failure,
    failed_job_report,
    failure_headline,
    failure_log_files,
    failure_reason_label,
    failure_reason_summary,
    find_failure_log_files,
    group_reports_by_headline,
    out_of_memory_advice,
    read_error_contexts,
    read_log_tail,
)

_SLURM_TIMEOUT = (
    "slurmstepd: error: *** JOB 4242 ON node017 CANCELLED AT 2026-10-04T10:00:00 "
    "DUE TO TIME LIMIT ***"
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


def test_headline_prefers_the_cause_then_the_recorded_message() -> None:
    walltime = FailureDiagnosis(reason=EndReason.WALLTIME)
    message = "CASTEP exited with status 1: SCF cycles did not converge"

    assert failure_headline(walltime, message) == FAILURE_REASON_SUMMARIES[EndReason.WALLTIME]
    assert failure_headline(FailureDiagnosis(), f"  {message}\n") == message
    assert failure_headline(FailureDiagnosis(), "  ") == UNDIAGNOSED_SUMMARY
    assert failure_headline(FailureDiagnosis(), None) == "No cause found in the logs."


def test_report_without_an_output_folder_says_so(tmp_path: Path) -> None:
    job = _job(message="CASTEP exited with status 1: SCF cycles did not converge")

    report = failed_job_report(job, FailureDiagnosis(), tmp_path / "gone", job.label)

    assert report.headline == "CASTEP exited with status 1: SCF cycles did not converge"
    assert report.notes == ("The job's output folder was not found, so there are no logs to show.",)
    assert report.log_excerpt == ""
    assert report.output_directory is None
    assert (report.job_id, report.label, report.status) == (job.id, job.label, "failed")


def test_report_lists_the_message_the_evidence_and_the_log_excerpt(tmp_path: Path) -> None:
    job = _job(message="process failed")
    _write(tmp_path / "job_failed.err", "line 1\nfatal error\nline 3\n")
    diagnosis = FailureDiagnosis(
        reason=EndReason.CASTEP_ERROR, evidence="line 1", evidence_source="job_failed.err"
    )

    report = failed_job_report(job, diagnosis, tmp_path, job.label)

    assert report.headline == "CASTEP stopped with an error."
    assert report.notes == ("Recorded message: process failed", "From job_failed.err: line 1")
    assert report.log_excerpt.startswith("[job_failed.err]\n")
    assert "2: fatal error" in report.log_excerpt
    assert report.output_directory == tmp_path


def test_report_does_not_repeat_the_headline_or_the_message(tmp_path: Path) -> None:
    message = f"{RETRIEVAL_FAILURE_PREFIX}: timeout"
    job = _job(message=message)
    diagnosis = FailureDiagnosis(
        reason=EndReason.OUTPUT_UNAVAILABLE, evidence=message, evidence_source="failure message"
    )

    report = failed_job_report(job, diagnosis, tmp_path, job.label)

    assert report.notes == (f"Recorded message: {message}",)
    assert report.log_excerpt == "No .err or SLURM output files were found in the output folder."


def test_reports_group_by_headline_in_first_seen_order(tmp_path: Path) -> None:
    walltime = FailureDiagnosis(reason=EndReason.WALLTIME)
    reports = [
        failed_job_report(_job("a"), walltime, None, "a"),
        failed_job_report(_job("b", message="exit 137"), FailureDiagnosis(), None, "b"),
        failed_job_report(_job("c"), walltime, None, "c"),
    ]

    groups = group_reports_by_headline(reports)

    assert [(headline, [r.label for r in members]) for headline, members in groups] == [
        (FAILURE_REASON_SUMMARIES[EndReason.WALLTIME], ["a", "c"]),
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
    assert report.notes == (f"Recorded message: {message}",)


@pytest.mark.parametrize(
    ("reason", "message", "expected"),
    [
        (EndReason.WALLTIME, "scheduler said TIMEOUT", "walltime"),
        (EndReason.CASTEP_ERROR, "SCF did not converge\nmore", "SCF did not converge"),
        (EndReason.CASTEP_ERROR, None, "CASTEP"),
        (None, "  process exited with code 1\n", "process exited with code 1"),
        (None, None, ""),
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

    assert report.notes == (
        "The job's output folder was not found, so there are no logs to show. "
        "They may still be on SCARF in /work/user/job_failed.",
    )


def test_a_job_mufinder_lost_track_of_says_so_in_plain_words() -> None:
    assert failure_reason_label(EndReason.INTERRUPTED) == "lost track"
    assert failure_status_reason(EndReason.INTERRUPTED, "any message") == "lost track"


def test_the_result_not_recorded_prefix_still_imports_from_its_former_module() -> None:
    from mufinder.services import failure_diagnosis, job_monitoring

    assert failure_diagnosis.RESULT_NOT_RECORDED_PREFIX is job_monitoring.RESULT_NOT_RECORDED_PREFIX


# --- Out-of-memory advice -----------------------------------------------------------

_OOM = FailureDiagnosis(reason=EndReason.OUT_OF_MEMORY)

_MEMORY_TABLE = (
    "+---------------- MEMORY AND SCRATCH DISK ESTIMATES PER PROCESS --------------+\n"
    "| Baseline code, static data and system overhead      690.0 MB         0.0 MB |\n"
    "| Approx. total storage required per process          780.6 MB         0.0 MB |\n"
    "+-----------------------------------------------------------------------------+\n"
)


def _castep(path: Path, *, processes: int | None = 8, kpoints: int | None = 4, table=True):
    text = " Run started: Sat, 12 Dec 2026 22:31:12 +0000\n"
    if processes is not None:
        text += f"   MPI processes:                          {processes}\n"
    if kpoints is not None:
        text += f"                       Number of kpoints used =             {kpoints}\n"
    if table:
        text += _MEMORY_TABLE
    return _write(path, text)


def test_out_of_memory_report_quotes_the_estimate_and_the_layout(tmp_path: Path) -> None:
    job = _job()
    _castep(tmp_path / f"{job.label}.castep")

    report = failed_job_report(job, _OOM, tmp_path, job.label)

    assert report.headline == "The job ran out of memory and the scheduler killed it."
    assert report.notes == (
        "CASTEP estimated 780.6 MB of memory per process for this run. This is CASTEP's "
        "own estimate; real use is often higher. The run used 4 k-points on 8 MPI "
        "processes. To run it again, request more memory per core, or run on more "
        "processor cores per job, choosing a larger multiple of the k-point count.",
    )


def test_out_of_memory_report_with_the_estimate_only(tmp_path: Path) -> None:
    job = _job()
    _castep(tmp_path / f"{job.label}.castep", processes=None, kpoints=None)

    (note,) = failed_job_report(job, _OOM, tmp_path, job.label).notes

    assert note == (
        "CASTEP estimated 780.6 MB of memory per process for this run. This is CASTEP's "
        f"own estimate; real use is often higher. {OUT_OF_MEMORY_NEXT_STEP}"
    )


def test_out_of_memory_report_without_any_output_names_the_two_routes(tmp_path: Path) -> None:
    job = _job()

    (note,) = failed_job_report(job, _OOM, tmp_path, job.label).notes

    assert note == OUT_OF_MEMORY_NEXT_STEP


def test_out_of_memory_report_killed_before_the_estimate_gives_the_layout(
    tmp_path: Path,
) -> None:
    job = _job()
    _castep(tmp_path / f"{job.label}.castep", kpoints=None, table=False)

    (note,) = failed_job_report(job, _OOM, tmp_path, job.label).notes

    assert note == f"The run used 8 MPI processes. {OUT_OF_MEMORY_NEXT_STEP}"


def test_out_of_memory_report_without_an_output_folder_still_names_the_routes(
    tmp_path: Path,
) -> None:
    job = _job()

    report = failed_job_report(job, _OOM, tmp_path / "gone", job.label)

    assert report.notes == (
        OUT_OF_MEMORY_NEXT_STEP,
        "The job's output folder was not found, so there are no logs to show.",
    )


def test_out_of_memory_report_reads_the_first_farm_of_a_farmed_job(tmp_path: Path) -> None:
    job = _job()
    _write(tmp_path / f"{job.label}.castep", " Run started: Sat, 12 Dec 2026\n")
    farm = _castep(tmp_path / f"{job.label}_farm001.castep", processes=4)
    farm.write_text(
        farm.read_text(encoding="utf-8") + "Calculation is split into 2 farms.\n",
        encoding="utf-8",
    )

    (note,) = failed_job_report(job, _OOM, tmp_path, job.label, farm_count=2).notes

    assert "780.6 MB" in note
    assert "The run used 4 k-points on 4 MPI processes in 2 farms." in note
    assert note.endswith(FARMED_OUT_OF_MEMORY_NEXT_STEP)
    assert "for each farm a larger multiple of the k-point count" in note


def test_out_of_memory_report_reads_an_unfarmed_job_from_its_seed_output(
    tmp_path: Path,
) -> None:
    job = _job()
    _castep(tmp_path / f"{job.label}_farm001.castep", processes=64)
    _castep(tmp_path / f"{job.label}.castep", processes=8)

    (note,) = failed_job_report(job, _OOM, tmp_path, job.label).notes

    assert "on 8 MPI processes" in note


def test_out_of_memory_report_ignores_an_output_older_than_the_submission(
    tmp_path: Path,
) -> None:
    job = _job()
    job.submitted_at = datetime.now(tz=UTC)
    output = _castep(tmp_path / f"{job.label}.castep")
    an_hour_ago = (datetime.now(tz=UTC) - timedelta(hours=1)).timestamp()
    os.utime(output, (an_hour_ago, an_hour_ago))

    (note,) = failed_job_report(job, _OOM, tmp_path, job.label).notes

    assert note == OUT_OF_MEMORY_NEXT_STEP


def test_out_of_memory_advice_counts_in_words() -> None:
    one = CastepMemoryReport(kpoint_count=1, process_count=1)

    assert out_of_memory_advice(one).startswith("The run used 1 k-point on 1 MPI process.")
    assert out_of_memory_advice(None) == OUT_OF_MEMORY_NEXT_STEP


@pytest.mark.parametrize(
    "reason", [reason for reason in EndReason if reason is not EndReason.OUT_OF_MEMORY]
)
def test_other_causes_get_no_memory_advice(tmp_path: Path, reason: EndReason) -> None:
    job = _job()
    _castep(tmp_path / f"{job.label}.castep")

    report = failed_job_report(job, FailureDiagnosis(reason=reason), tmp_path, job.label)

    assert not any("memory" in note for note in report.notes)
