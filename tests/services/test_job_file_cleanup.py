"""Behaviour of the shared job-file clean-up service."""

from __future__ import annotations

import os
from pathlib import Path
import stat
import sys
from uuid import UUID

import pytest

import mufinder.services.job_file_cleanup as cleanup_module
from mufinder.domain.enums import EndReason, JobStatus, WorkflowStage
from mufinder.domain.models import CalculationDefinition, CalculationRun, Job, Result
from mufinder.domain.text import KeptFolder
from mufinder.services.job_file_cleanup import (
    ARCHIVE_FOLDER_NAME,
    KEPT_AS_NOT_ITS_OWN,
    KEPT_FOR_ANOTHER_JOB,
    JobCleanupItem,
    JobFileCleanup,
)
from mufinder.services.job_monitoring import CANCEL_NOT_SENT_SOURCE
from mufinder.services.project_service import ProjectDocument, ProjectService
from tests.support.jobs import set_job_state
from tests.support.muon_sites import add_relaxed_muon_site, relaxation_job_id


def _project(tmp_path: Path) -> tuple[ProjectService, ProjectDocument]:
    service = ProjectService()
    return service, service.create_project(tmp_path / "cleanup.mufinder", "Cleanup")


def _job(service: ProjectService, document: ProjectDocument, label: str) -> Job:
    return service.add_job(
        document,
        label=label,
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_geometry_optimization",
    )


def _cleanup(
    document: ProjectDocument,
    directories: dict[str, Path],
    *,
    active_run_by_job: dict | None = None,
    file_ops: list[str] | None = None,
) -> JobFileCleanup:
    def run_file_op(op, description):
        if file_ops is not None:
            file_ops.append(description)
        return op()

    return JobFileCleanup(
        document_getter=lambda: document,
        job_output_directory=lambda job: directories.get(job.label),
        job_seed_name=lambda job: job.label,
        active_run_by_job=active_run_by_job,
        run_file_op=run_file_op,
    )


def _job_directory(document: ProjectDocument, label: str) -> Path:
    directory = document.project_root / "files" / "pristine_relaxation" / label
    directory.mkdir(parents=True)
    (directory / f"{label}.castep").write_text("output", encoding="utf-8")
    return directory


def test_execute_deletes_files_and_records_through_the_file_op_runner(tmp_path: Path) -> None:
    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    directory = _job_directory(document, job.label)
    file_ops: list[str] = []
    cleanup = _cleanup(document, {job.label: directory}, file_ops=file_ops)
    asked: list[JobCleanupItem] = []

    outcome = cleanup.execute(
        [cleanup.plan_item([job])],
        choose_disposition=lambda item: asked.append(item) or "delete",
        stop_on_error=True,
    )

    assert outcome.completed
    assert [item.label for item in outcome.cleaned] == ["relax_a"]
    assert asked[0].directory == directory
    assert not directory.exists()
    assert job.id not in document.jobs
    # Nothing to stop first, so no check.
    assert file_ops == ["Deleting relax_a…"]


def test_execute_archives_into_the_item_archive_root_with_a_unique_name(tmp_path: Path) -> None:
    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    directory = _job_directory(document, job.label)
    archive_root = directory.parent
    (archive_root / "removed_from_workflow" / "relax_a").mkdir(parents=True)
    cleanup = _cleanup(document, {job.label: directory})

    outcome = cleanup.execute(
        [cleanup.plan_item([job], archive_root=archive_root)],
        choose_disposition=lambda _item: "archive",
        stop_on_error=True,
    )

    assert outcome.completed
    assert not directory.exists()
    assert (archive_root / "removed_from_workflow" / "relax_a_1" / "relax_a.castep").exists()
    assert job.id not in document.jobs


def test_execute_applies_an_apply_to_all_answer_to_later_items(tmp_path: Path) -> None:
    service, document = _project(tmp_path)
    jobs = [_job(service, document, label) for label in ("relax_a", "relax_b", "relax_c")]
    directories = {job.label: _job_directory(document, job.label) for job in jobs}
    cleanup = _cleanup(document, directories)
    answers = iter(["delete", "delete_all"])
    asked: list[str] = []

    def choose(item):
        asked.append(item.label)
        return next(answers)

    outcome = cleanup.execute(
        [cleanup.plan_item([job]) for job in jobs], choose_disposition=choose, stop_on_error=True
    )

    assert outcome.completed
    assert asked == ["relax_a", "relax_b"]
    assert not any(directory.exists() for directory in directories.values())
    assert document.jobs == {}


def test_a_failed_file_update_after_before_going_keeps_the_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The hook has run (a job may already be cancelled), but the item and its records stay.
    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    directory = _job_directory(document, job.label)
    cleanup = _cleanup(document, {job.label: directory})
    gone: list[str] = []

    def _refuse(_path):
        raise OSError("busy")

    monkeypatch.setattr(cleanup, "delete_path", _refuse)

    outcome = cleanup.execute(
        [cleanup.plan_item([job])],
        choose_disposition=lambda _item: "delete",
        stop_on_error=False,
        before_going=lambda going: gone.extend(item.label for item in going),
    )

    assert gone == ["relax_a"]
    assert outcome.cleaned == ()
    assert [failure.item.label for failure in outcome.failures] == ["relax_a"]
    assert directory.exists()
    assert job.id in document.jobs


@pytest.mark.parametrize("last_answer", ["delete", None])
def test_execute_asks_every_question_before_any_item_goes(
    tmp_path: Path, last_answer: str | None
) -> None:
    # Every question is answered before anything changes; the hook runs after the last
    # answer for each item going ahead, and never when one answer is Cancel.
    service, document = _project(tmp_path)
    jobs = [_job(service, document, label) for label in ("relax_a", "relax_b", "relax_c")]
    directories = {
        job.label: _job_directory(document, job.label) for job in jobs if job.label != "relax_b"
    }
    cleanup = _cleanup(document, directories)
    answers = iter(["archive", last_answer])
    events: list[tuple[str, str, bool, bool]] = []

    def choose(item):
        events.append(
            ("asked", item.label, item.directory.exists(), item.jobs[0].id in document.jobs)
        )
        return next(answers)

    def before_going(going):
        for item in going:
            on_disk = item.directory is not None and item.directory.exists()
            events.append(("going", item.label, on_disk, item.jobs[0].id in document.jobs))

    outcome = cleanup.execute(
        [cleanup.plan_item([job]) for job in jobs],
        choose_disposition=choose,
        stop_on_error=True,
        before_going=before_going,
    )

    asked = [("asked", "relax_a", True, True), ("asked", "relax_c", True, True)]
    if last_answer is None:
        assert outcome.cancelled
        assert events == asked
        assert outcome.cleaned == ()
        assert all(directory.exists() for directory in directories.values())
        assert all(job.id in document.jobs for job in jobs)
        return
    assert events == [
        *asked,
        ("going", "relax_a", True, True),
        # No files, so no question: the hook still runs before its records go.
        ("going", "relax_b", False, True),
        ("going", "relax_c", True, True),
    ]
    assert [item.label for item in outcome.cleaned] == ["relax_a", "relax_b", "relax_c"]
    assert not any(job.id in document.jobs for job in jobs)


def test_before_going_is_given_every_item_going_ahead_in_one_call_before_anything_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Issue 111: a caller stopping jobs stops them all before any slot one frees is used.
    # relax_b fails its check and stays; relax_c has no folder; relax_d's folder stays
    # for another job but its records go; relax_e's folder was not on disk when asked,
    # so it is given alone at its turn (files that appear by then would keep it).
    service, document = _project(tmp_path)
    jobs = {
        label: _job(service, document, label)
        for label in ("relax_a", "relax_b", "relax_c", "relax_d", "relax_e", "other")
    }
    jobs["other"].status = JobStatus.COMPLETED
    directories = {
        label: _job_directory(document, label) for label in ("relax_a", "relax_b", "relax_d")
    }
    directories["other"] = directories["relax_d"]
    cleanup = _cleanup(document, directories)
    monkeypatch.setattr(
        cleanup,
        "file_update_error",
        lambda item, _disposition: OSError("busy") if item.label == "relax_b" else None,
    )
    calls: list[list[tuple[str, bool]]] = []

    def before_going(going: list[JobCleanupItem]) -> None:
        calls.append([(item.label, item.jobs[0].id in document.jobs) for item in going])
        if len(calls) == 1:
            assert all(directory.exists() for directory in directories.values())

    missing = document.project_root / "files" / "pristine_relaxation" / "relax_e"
    outcome = cleanup.execute(
        [
            *(
                cleanup.plan_item([jobs[label]])
                for label in ("relax_a", "relax_b", "relax_c", "relax_d")
            ),
            JobCleanupItem(label="relax_e", jobs=(jobs["relax_e"],), directory=missing),
        ],
        choose_disposition=lambda _item: "delete",
        stop_on_error=False,
        before_going=before_going,
        check_first=lambda _item: True,
    )

    assert calls == [
        [("relax_a", True), ("relax_c", True), ("relax_d", True)],
        [("relax_e", True)],
    ]
    assert [item.label for item in outcome.cleaned] == [
        "relax_a",
        "relax_c",
        "relax_d",
        "relax_e",
    ]
    assert [failure.item.label for failure in outcome.failures] == ["relax_b"]
    assert directories["relax_b"].exists() and directories["relax_d"].exists()


def test_an_item_kept_only_for_an_archive_that_never_came_is_not_given_to_before_going(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # relax_a's files move into relax_b's folder, so relax_b is not asked about; relax_a
    # fails its check, so no archive comes and relax_b stays, its job not stopped.
    service, document = _project(tmp_path)
    jobs = [_job(service, document, label) for label in ("relax_a", "relax_b")]
    directories = {job.label: _job_directory(document, job.label) for job in jobs}
    cleanup = _cleanup(document, directories)
    monkeypatch.setattr(
        cleanup,
        "file_update_error",
        lambda item, _disposition: OSError("busy") if item.label == "relax_a" else None,
    )
    asked: list[str] = []
    calls: list[list[str]] = []

    outcome = cleanup.execute(
        [
            cleanup.plan_item([jobs[0]], archive_root=directories["relax_b"]),
            cleanup.plan_item([jobs[1]]),
        ],
        choose_disposition=lambda item: asked.append(item.label) or "archive",
        stop_on_error=False,
        before_going=lambda going: calls.append([item.label for item in going]),
        check_first=lambda _item: True,
    )

    assert asked == ["relax_a"]
    assert calls == []
    assert outcome.cleaned == ()
    assert [failure.item.label for failure in outcome.failures] == ["relax_a", "relax_b"]
    assert all(job.id in document.jobs for job in jobs)


def test_with_stop_on_error_before_going_is_given_each_item_at_its_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The plan stops at a failure, so an item after it must not have gone ahead.
    service, document = _project(tmp_path)
    jobs = [_job(service, document, label) for label in ("relax_a", "relax_b")]
    directories = {job.label: _job_directory(document, job.label) for job in jobs}
    cleanup = _cleanup(document, directories)
    monkeypatch.setattr(JobFileCleanup, "FILESYSTEM_RETRY_DELAYS", (0.0,))

    def _held(_path: Path) -> None:
        raise OSError("busy")

    monkeypatch.setattr(cleanup, "delete_path", _held)
    calls: list[list[str]] = []

    outcome = cleanup.execute(
        [cleanup.plan_item([job]) for job in jobs],
        choose_disposition=lambda _item: "delete",
        stop_on_error=True,
        before_going=lambda going: calls.append([item.label for item in going]),
        check_first=lambda _item: True,
    )

    assert calls == [["relax_a"]]
    assert [failure.item.label for failure in outcome.failures] == ["relax_a"]
    assert outcome.cleaned == ()
    assert all(job.id in document.jobs for job in jobs)


def test_removing_muon_relaxations_updates_the_stopping_sites_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.services import stopping_sites

    _service, document = _project(tmp_path)
    sites = [add_relaxed_muon_site(document, label=label) for label in ("mu1", "mu2", "mu3")]
    stopping_sites.reconcile_stopping_sites(document)
    assert len(document.stopping_sites) == 3
    jobs = [document.jobs[relaxation_job_id(document, site)] for site in sites[:2]]
    cleanup = _cleanup(document, {})
    calls: list[int] = []
    original = stopping_sites.reconcile_stopping_sites
    monkeypatch.setattr(
        stopping_sites,
        "reconcile_stopping_sites",
        lambda doc: calls.append(1) or original(doc),
    )

    outcome = cleanup.execute(
        [cleanup.plan_item([job]) for job in jobs],
        choose_disposition=pytest.fail,
        stop_on_error=True,
    )

    assert outcome.completed
    assert calls == [1]
    (left,) = document.stopping_sites.values()
    assert left.representative_site_id == sites[2].id

    cleanup.delete_job_records(relaxation_job_id(document, sites[2]))
    assert calls == [1, 1]
    assert document.stopping_sites == {}


def test_execute_skips_the_prompt_for_an_item_without_files(tmp_path: Path) -> None:
    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    cleanup = _cleanup(document, {job.label: tmp_path / "missing"})

    item = cleanup.plan_item([job])
    outcome = cleanup.execute([item], choose_disposition=pytest.fail, stop_on_error=True)

    assert item.directory is None
    assert outcome.completed
    assert job.id not in document.jobs


def test_execute_does_not_ask_again_for_a_directory_an_earlier_item_removed(tmp_path: Path) -> None:
    service, document = _project(tmp_path)
    old, replacement = _job(service, document, "relax_a"), _job(service, document, "relax_b")
    directory = _job_directory(document, "relax_a")
    cleanup = _cleanup(document, {"relax_a": directory, "relax_b": directory})
    plan = [cleanup.plan_item([old]), cleanup.plan_item([replacement])]
    asked: list[str] = []

    # Cancel would be the answer for a second prompt; there must not be one.
    answers = iter(["delete", None])
    outcome = cleanup.execute(
        plan,
        choose_disposition=lambda item: asked.append(item.label) or next(answers),
        stop_on_error=True,
    )

    assert asked == ["relax_a"]
    assert outcome.completed
    assert not directory.exists()
    assert document.jobs == {}


def test_cancel_at_a_later_question_changes_nothing(tmp_path: Path) -> None:
    service, document = _project(tmp_path)
    first, second = _job(service, document, "relax_a"), _job(service, document, "relax_b")
    directories = {job.label: _job_directory(document, job.label) for job in (first, second)}
    cleanup = _cleanup(document, directories)
    answers = iter(["delete", None])

    outcome = cleanup.execute(
        [cleanup.plan_item([first]), cleanup.plan_item([second])],
        choose_disposition=lambda _item: next(answers),
        stop_on_error=True,
    )

    assert outcome.cancelled
    assert not outcome.completed
    assert outcome.cleaned == ()
    assert all(directory.exists() for directory in directories.values())
    assert first.id in document.jobs
    assert second.id in document.jobs


@pytest.mark.parametrize("stop_on_error", [True, False])
def test_execute_reports_a_file_error_and_keeps_that_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop_on_error: bool
) -> None:
    service, document = _project(tmp_path)
    first, second = _job(service, document, "relax_a"), _job(service, document, "relax_b")
    directories = {job.label: _job_directory(document, job.label) for job in (first, second)}
    cleanup = _cleanup(document, directories)
    real_delete = cleanup.delete_path

    def delete_path(path: Path) -> None:
        if path.name == "relax_a":
            raise OSError("busy")
        real_delete(path)

    monkeypatch.setattr(cleanup, "delete_path", delete_path)

    outcome = cleanup.execute(
        [cleanup.plan_item([first]), cleanup.plan_item([second])],
        choose_disposition=lambda _item: "delete",
        stop_on_error=stop_on_error,
    )

    assert [(failure.item.label, str(failure.error)) for failure in outcome.failures] == [
        ("relax_a", "busy")
    ]
    assert first.id in document.jobs
    assert (second.id in document.jobs) is stop_on_error
    assert directories["relax_b"].exists() is stop_on_error


def test_plan_item_refuses_a_directory_another_job_uses(tmp_path: Path) -> None:
    service, document = _project(tmp_path)
    owner, other = _job(service, document, "relax_a"), _job(service, document, "relax_b")
    directory = _job_directory(document, owner.label)
    cleanup = _cleanup(document, {"relax_a": directory, "relax_b": directory / "nested"})

    refused = cleanup.plan_item([owner], label="Row A", check_ownership=True)
    together = cleanup.plan_item([owner, other], check_ownership=True)
    outcome = cleanup.execute([refused], choose_disposition=pytest.fail, stop_on_error=False)

    assert refused.label == "Row A"
    assert (
        refused.refusal
        == f"- relax_a: another job uses the same output folder ({directory.resolve()})"
    )
    assert together.refusal is None
    assert outcome.failures[0].refusal == refused.refusal
    assert directory.exists()
    assert owner.id in document.jobs


def test_directory_ownership_refusals_checks_the_folder_and_cluster_directory(
    tmp_path: Path,
) -> None:
    service, document = _project(tmp_path)
    outside, misnamed, remote = (
        _job(service, document, label) for label in ("job_out", "job_name", "job_remote")
    )
    remote.execution_target = "alpha"
    remote.remote_directory = "/work/other_name"
    directories = {
        "job_out": tmp_path / "elsewhere" / "job_out",
        "job_name": document.project_root / "files" / "pristine_relaxation" / "something_else",
    }
    cleanup = _cleanup(document, directories)

    refusals = cleanup.directory_ownership_refusals([outside, misnamed, remote])

    assert "outside the project's job folders" in refusals[outside.id]
    assert "not named after the job" in refusals[misnamed.id]
    assert (
        refusals[remote.id]
        == "- job_remote: its cluster directory is not named after the job (/work/other_name)"
    )
    assert cleanup.directory_ownership_refusals([remote], check_remote=False) == {}


def test_delete_job_records_removes_runs_results_mappings_and_relaxations(tmp_path: Path) -> None:
    service, document = _project(tmp_path)
    job, kept = _job(service, document, "relax_a"), _job(service, document, "relax_b")
    run = CalculationRun(job_id=job.id)
    result = Result(calculation_run_id=run.id)
    document.runs[run.id] = run
    document.results[result.id] = result
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        parameters={"job_ids_by_label": {"row_a": str(job.id), "row_b": str(kept.id)}},
    )
    document.calculations[definition.id] = definition
    active_run_by_job = {job.id: run.id}
    cleanup = _cleanup(document, {}, active_run_by_job=active_run_by_job)

    cleanup.delete_job_records(job.id)

    assert job.id not in document.jobs
    assert run.id not in document.runs
    assert result.id not in document.results
    assert definition.parameters["job_ids_by_label"] == {"row_b": str(kept.id)}
    assert active_run_by_job == {}


def test_delete_path_retries_a_transient_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "transient_dir"
    target.mkdir()
    (target / "inner.txt").write_text("x", encoding="utf-8")
    real_rmtree = cleanup_module.shutil.rmtree
    calls = {"n": 0}

    def flaky_rmtree(path, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError(13, "Access is denied", str(path))
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(cleanup_module.shutil, "rmtree", flaky_rmtree)
    monkeypatch.setattr(cleanup_module.time, "sleep", lambda _delay: None)

    JobFileCleanup(
        document_getter=lambda: None,
        job_output_directory=lambda _job: None,
        job_seed_name=lambda job: job.label,
    ).delete_path(target)

    assert calls["n"] >= 2
    assert not target.exists()


@pytest.mark.usefixtures("folder_write_denied")
def test_delete_path_on_a_read_only_folder_raises_its_permission_error_and_keeps_its_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "read_only_dir"
    target.mkdir()
    (target / "inner.txt").write_text("x", encoding="utf-8")
    monkeypatch.setattr(cleanup_module.time, "sleep", lambda _delay: None)
    target.chmod(0o555)
    try:
        with pytest.raises(PermissionError):
            JobFileCleanup(
                document_getter=lambda: None,
                job_output_directory=lambda _job: None,
                job_seed_name=lambda job: job.label,
            ).delete_path(target)
        mode = stat.S_IMODE(target.stat().st_mode)
    finally:
        target.chmod(0o755)

    assert mode == 0o555
    assert (target / "inner.txt").exists()


#: Moving a folder to another folder needs write access to the folder itself on Linux.
on_linux = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="a read-only folder may still be moved here"
)


@pytest.mark.usefixtures("folder_write_denied")
@pytest.mark.parametrize("answer", ["delete", pytest.param("archive", marks=on_linux)])
def test_a_folder_that_cannot_be_updated_is_found_before_before_going(
    tmp_path: Path, answer: str
) -> None:
    # Checked before the hook runs: a job is not cancelled for a clean-up that cannot finish.
    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    directory = _job_directory(document, job.label)
    file_ops: list[str] = []
    cleanup = _cleanup(document, {job.label: directory}, file_ops=file_ops)
    gone: list[str] = []
    directory.chmod(0o555)
    try:
        outcome = cleanup.execute(
            [cleanup.plan_item([job])],
            choose_disposition=lambda _item: answer,
            stop_on_error=False,
            before_going=lambda going: gone.extend(item.label for item in going),
            check_first=lambda _item: True,
        )
    finally:
        directory.chmod(0o755)

    assert gone == []
    assert outcome.cleaned == ()
    assert [failure.reason for failure in outcome.failures] == ["permission denied"]
    assert (directory / "relax_a.castep").exists()
    assert not (directory.parent / ARCHIVE_FOLDER_NAME).exists()
    assert job.id in document.jobs
    assert file_ops == ["Checking relax_a…"]


@pytest.mark.usefixtures("folder_write_denied")
def test_a_read_only_folder_inside_a_job_folder_stops_its_delete_before_anything_goes(
    tmp_path: Path,
) -> None:
    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    directory = _job_directory(document, job.label)
    inner = directory / "phonons"
    inner.mkdir()
    (inner / "relax_a.phonon").write_text("x", encoding="utf-8")
    cleanup = _cleanup(document, {job.label: directory})
    gone: list[str] = []
    inner.chmod(0o555)
    try:
        outcome = cleanup.execute(
            [cleanup.plan_item([job])],
            choose_disposition=lambda _item: "delete",
            stop_on_error=False,
            before_going=lambda going: gone.extend(item.label for item in going),
            check_first=lambda _item: True,
        )
    finally:
        inner.chmod(0o755)

    assert gone == []
    assert [failure.reason for failure in outcome.failures] == ["permission denied"]
    # Nothing was deleted: not even the files the delete could have reached.
    assert (directory / "relax_a.castep").exists()
    assert (inner / "relax_a.phonon").exists()


@pytest.mark.usefixtures("folder_write_denied")
def test_an_archive_folder_that_cannot_be_written_stops_the_move_before_anything_goes(
    tmp_path: Path,
) -> None:
    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    directory = _job_directory(document, job.label)
    archive_root = document.project_root / "files" / "archive"
    archive_root.mkdir()
    cleanup = _cleanup(document, {job.label: directory})
    gone: list[str] = []
    archive_root.chmod(0o555)
    try:
        outcome = cleanup.execute(
            [cleanup.plan_item([job], archive_root=archive_root)],
            choose_disposition=lambda _item: "archive",
            stop_on_error=False,
            before_going=lambda going: gone.extend(item.label for item in going),
            check_first=lambda _item: True,
        )
    finally:
        archive_root.chmod(0o755)

    assert gone == []
    assert [failure.reason for failure in outcome.failures] == ["permission denied"]
    assert (directory / "relax_a.castep").exists()
    assert job.id in document.jobs


@pytest.mark.usefixtures("folder_write_denied")
def test_a_folder_that_fails_the_check_holds_its_rows_other_folders_untouched(
    tmp_path: Path,
) -> None:
    # One row, two job folders: every check comes before any change, so the row's
    # first folder is not deleted, nor its job stopped, when the second cannot go.
    service, document = _project(tmp_path)
    jobs = [_job(service, document, label) for label in ("relax_a", "relax_b", "relax_c")]
    directories = {job.label: _job_directory(document, job.label) for job in jobs}
    cleanup = _cleanup(document, directories)
    plan = [
        cleanup.plan_item([jobs[0]], key="row_1"),
        cleanup.plan_item([jobs[1]], key="row_1"),
        cleanup.plan_item([jobs[2]], key="row_2"),
    ]
    gone: list[str] = []
    directories["relax_b"].chmod(0o555)
    try:
        outcome = cleanup.execute(
            plan,
            choose_disposition=lambda _item: "delete",
            stop_on_error=False,
            before_going=lambda going: gone.extend(item.label for item in going),
            check_first=lambda _item: True,
        )
    finally:
        directories["relax_b"].chmod(0o755)

    assert gone == ["relax_c"]
    assert [failure.item.label for failure in outcome.failures] == ["relax_b"]
    assert [item.label for item in outcome.cleaned] == ["relax_c"]
    assert directories["relax_a"].exists() and directories["relax_b"].exists()
    assert not directories["relax_c"].exists()
    assert jobs[0].id in document.jobs and jobs[1].id in document.jobs


@pytest.mark.usefixtures("folder_write_denied")
@pytest.mark.parametrize("mode", [0o555, 0o444])
def test_an_empty_read_only_folder_inside_a_job_folder_does_not_stop_its_delete(
    tmp_path: Path, mode: int
) -> None:
    # Deleting an empty folder changes only the folder holding it.
    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    directory = _job_directory(document, job.label)
    inner = directory / "empty"
    inner.mkdir()
    inner.chmod(mode)
    cleanup = _cleanup(document, {job.label: directory})
    gone: list[str] = []
    try:
        outcome = cleanup.execute(
            [cleanup.plan_item([job])],
            choose_disposition=lambda _item: "delete",
            stop_on_error=False,
            before_going=lambda going: gone.extend(item.label for item in going),
            check_first=lambda _item: True,
        )
    finally:
        if inner.exists():
            inner.chmod(0o755)

    assert gone == ["relax_a"]
    assert outcome.completed
    assert not directory.exists()


@pytest.mark.usefixtures("folder_write_denied")
def test_an_item_not_checked_first_is_tried_and_reported_after_before_going(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    directory = _job_directory(document, job.label)
    cleanup = _cleanup(document, {job.label: directory})
    monkeypatch.setattr(JobFileCleanup, "FILESYSTEM_RETRY_DELAYS", (0.0,))
    gone: list[str] = []
    directory.chmod(0o555)
    try:
        outcome = cleanup.execute(
            [cleanup.plan_item([job])],
            choose_disposition=lambda _item: "delete",
            stop_on_error=False,
            before_going=lambda going: gone.extend(item.label for item in going),
            check_first=lambda _item: False,
        )
    finally:
        directory.chmod(0o755)

    assert gone == ["relax_a"]
    assert [failure.reason for failure in outcome.failures] == ["permission denied"]
    assert job.id in document.jobs


def test_a_file_where_the_archive_folder_would_be_stops_the_move_before_anything_goes(
    tmp_path: Path,
) -> None:
    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    directory = _job_directory(document, job.label)
    (directory.parent / ARCHIVE_FOLDER_NAME).write_text("not a folder", encoding="utf-8")
    cleanup = _cleanup(document, {job.label: directory})
    gone: list[str] = []

    outcome = cleanup.execute(
        [cleanup.plan_item([job])],
        choose_disposition=lambda _item: "archive",
        stop_on_error=False,
        before_going=lambda going: gone.extend(item.label for item in going),
        check_first=lambda _item: True,
    )

    assert gone == []
    assert [failure.reason for failure in outcome.failures] == ["not a directory"]
    assert (directory / "relax_a.castep").exists()
    assert job.id in document.jobs


def test_a_check_that_raises_is_reported_and_the_plan_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, document = _project(tmp_path)
    jobs = [_job(service, document, label) for label in ("relax_a", "relax_b")]
    directories = {job.label: _job_directory(document, job.label) for job in jobs}
    cleanup = _cleanup(document, directories)

    def _check(item, _disposition):
        if item.label == "relax_a":
            raise PermissionError(13, "Permission denied", "removed_from_workflow")
        return None

    monkeypatch.setattr(cleanup, "file_update_error", _check)
    gone: list[str] = []

    outcome = cleanup.execute(
        [cleanup.plan_item([job]) for job in jobs],
        choose_disposition=lambda _item: "delete",
        stop_on_error=False,
        before_going=lambda going: gone.extend(item.label for item in going),
        check_first=lambda _item: True,
    )

    assert gone == ["relax_b"]
    assert [failure.item.label for failure in outcome.failures] == ["relax_a"]
    assert [item.label for item in outcome.cleaned] == ["relax_b"]
    assert directories["relax_a"].exists() and not directories["relax_b"].exists()


def test_delete_path_deletes_a_read_only_file_after_making_it_writable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "with_read_only_file"
    target.mkdir()
    inner = target / "inner.txt"
    inner.write_text("x", encoding="utf-8")
    inner.chmod(0o444)
    real_unlink = cleanup_module.os.unlink
    refused: list[str] = []

    def unlink_refusing_read_only(path, *args, **kwargs):
        # As Windows does: a read-only file cannot be deleted.
        full = Path(path) if kwargs.get("dir_fd") is None else target / path
        if full.exists() and not stat.S_IMODE(full.stat().st_mode) & stat.S_IWRITE:
            refused.append(str(path))
            raise PermissionError(13, "Access is denied", str(path))
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(cleanup_module.os, "unlink", unlink_refusing_read_only)
    monkeypatch.setattr(
        cleanup_module, "_RETRYABLE_REMOVALS", frozenset({unlink_refusing_read_only})
    )
    monkeypatch.setattr(cleanup_module.shutil.os, "unlink", unlink_refusing_read_only)

    JobFileCleanup(
        document_getter=lambda: None,
        job_output_directory=lambda _job: None,
        job_seed_name=lambda job: job.label,
    ).delete_path(target)

    assert refused
    assert not target.exists()


@pytest.mark.parametrize("root", ["tmp_path", "long_tmp_path"] if os.name == "nt" else ["tmp_path"])
@pytest.mark.parametrize(
    ("remove", "keep"),
    [("seed ", None), ("seed ", "seed"), ("seed", "seed ")],
    ids=["spaced-alone", "spaced", "trimmed"],
)
def test_cleanup_of_a_saved_seed_with_an_end_space_keeps_the_other_jobs_files(
    request: pytest.FixtureRequest, root: str, remove: str, keep: str | None
) -> None:
    service, document = _project(request.getfixturevalue(root))
    trimmed = _job_directory(document, "seed")
    spaced = trimmed.with_name("seed ")
    distinct = not spaced.exists()
    if distinct:
        spaced.mkdir()
        (spaced / "seed.castep").write_text("output", encoding="utf-8")
    directories = {"seed": trimmed, "seed ": spaced}
    jobs = {name: _job(service, document, name) for name in (remove, keep) if name is not None}
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_geometry_optimization",
        parameters={
            "job_ids_by_label": {f"row{i}": str(j.id) for i, j in enumerate(jobs.values())}
        },
    )
    document.calculations[definition.id] = definition
    cleanup = _cleanup(document, directories)
    job = jobs[remove]
    snapshot = cleanup.snapshot_folder_ownership()
    overlaps = cleanup.jobs_in_another_jobs_folder(list(jobs.values()), together=lambda _: ())
    asked = []
    item = cleanup.plan_item([job])
    assert item.directory == directories[remove]
    outcome = cleanup.execute(
        [item],
        choose_disposition=lambda item: asked.append(item) or "delete",
        stop_on_error=True,
    )

    sentinel = spaced if distinct and keep == "seed " else trimmed
    assert (sentinel / "seed.castep").read_text(encoding="utf-8") == "output"
    assert outcome.completed, outcome.failures
    assert outcome.cleaned == (item,)
    assert job.id not in document.jobs
    if keep is not None:
        assert jobs[keep].id in document.jobs
    if distinct:
        assert asked == [item]
        assert outcome.deleted == (item.directory,)
        assert not item.directory.exists()
    else:
        assert asked == []
        assert outcome.deleted == ()
        reason = KEPT_AS_NOT_ITS_OWN if remove == "seed " else KEPT_FOR_ANOTHER_JOB
        assert [entry.because for entry in outcome.kept] == [reason]
    shared = keep is not None and not distinct
    assert overlaps == (list(jobs.values()) if shared else [])
    claimed = snapshot.claimed_names(trimmed.parent, together={job.id})
    assert claimed == ({sentinel.name} if keep is not None else set())
    assert snapshot.folder_used_by_another_job(item.directory, together={job.id}) == shared


def test_a_folder_another_job_uses_is_not_offered_and_only_the_records_go(tmp_path: Path) -> None:
    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    other = _job(service, document, "relax_b")
    other.status = JobStatus.COMPLETED
    directory = _job_directory(document, job.label)
    cleanup = _cleanup(document, {job.label: directory, other.label: directory})
    asked: list[JobCleanupItem] = []

    outcome = cleanup.execute(
        [cleanup.plan_item([job])],
        choose_disposition=lambda item: asked.append(item) or "archive",
        stop_on_error=True,
    )

    assert outcome.completed
    assert asked == []
    assert directory.is_dir()
    assert not (directory.parent / ARCHIVE_FOLDER_NAME).exists()
    assert job.id not in document.jobs
    assert other.id in document.jobs
    assert [entry.directory for entry in outcome.kept] == [directory]
    assert outcome.kept_folders == (
        KeptFolder("files/pristine_relaxation/relax_a", KEPT_FOR_ANOTHER_JOB),
    )


def test_a_folder_holding_or_inside_another_jobs_folder_is_kept(tmp_path: Path) -> None:
    service, document = _project(tmp_path)
    outer = _job(service, document, "outer")
    inner = _job(service, document, "inner")
    inner.status = JobStatus.COMPLETED
    outer.status = JobStatus.COMPLETED
    outer_directory = _job_directory(document, outer.label)
    inner_directory = outer_directory / inner.label
    inner_directory.mkdir()
    directories = {outer.label: outer_directory, inner.label: inner_directory}

    for job in (outer, inner):
        cleanup = _cleanup(document, directories)
        document.jobs[job.id] = job
        outcome = cleanup.execute(
            [cleanup.plan_item([job])],
            choose_disposition=lambda _item: "delete",
            stop_on_error=True,
        )
        assert len(outcome.kept) == 1
        document.jobs[job.id] = job

    assert inner_directory.is_dir()


def test_jobs_cleaned_together_may_share_a_folder(tmp_path: Path) -> None:
    service, document = _project(tmp_path)
    old = _job(service, document, "relax_a")
    replacement = _job(service, document, "relax_b")
    replacement.status = JobStatus.COMPLETED
    directory = _job_directory(document, old.label)
    cleanup = _cleanup(document, {old.label: directory, replacement.label: directory})

    outcome = cleanup.execute(
        [cleanup.plan_item([old]), cleanup.plan_item([replacement])],
        choose_disposition=lambda _item: "delete",
        stop_on_error=True,
    )

    assert outcome.completed
    assert outcome.kept == ()
    assert outcome.deleted == (directory,)
    assert not directory.exists()


def test_an_outcome_lists_the_folders_of_each_fate(tmp_path: Path) -> None:
    service, document = _project(tmp_path)
    mine = _job(service, document, "relax_a")
    moved = _job(service, document, "relax_b")
    shared = _job(service, document, "relax_c")
    other = _job(service, document, "relax_d")
    other.status = JobStatus.COMPLETED
    mine_directory = _job_directory(document, mine.label)
    moved_directory = _job_directory(document, moved.label)
    shared_directory = _job_directory(document, shared.label)
    cleanup = _cleanup(
        document,
        {
            mine.label: mine_directory,
            moved.label: moved_directory,
            shared.label: shared_directory,
            other.label: shared_directory,
        },
    )
    answers = {mine.label: "delete", moved.label: "archive"}

    outcome = cleanup.execute(
        [cleanup.plan_item([mine]), cleanup.plan_item([moved]), cleanup.plan_item([shared])],
        choose_disposition=lambda item: answers[item.label],
        stop_on_error=True,
    )

    assert outcome.deleted == (mine_directory,)
    assert outcome.archived == (moved_directory,)
    assert [folder.name for folder in outcome.kept_folders] == ["files/pristine_relaxation/relax_c"]


def test_an_outcome_with_nothing_kept_lists_no_kept_folder(tmp_path: Path) -> None:
    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    directory = _job_directory(document, job.label)
    cleanup = _cleanup(document, {job.label: directory})

    outcome = cleanup.execute(
        [cleanup.plan_item([job])], choose_disposition=lambda _item: "delete", stop_on_error=True
    )

    assert outcome.kept_folders == ()


def _cutoff_job(service: ProjectService, document: ProjectDocument, label: str) -> Job:
    return service.add_job(
        document,
        label=label,
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )


def test_a_detached_cutoff_job_in_the_same_folder_does_not_hold_it(tmp_path: Path) -> None:
    """A reset cutoff job stays in the project with nothing of its own in the folder."""

    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    detached = _cutoff_job(service, document, "relax_b")
    directory = _job_directory(document, job.label)
    cleanup = _cleanup(document, {job.label: directory, detached.label: directory})

    outcome = cleanup.execute(
        [cleanup.plan_item([job])], choose_disposition=lambda _item: "delete", stop_on_error=True
    )

    assert outcome.kept == ()
    assert not directory.exists()


def test_an_unbound_defined_job_of_another_workflow_holds_its_folder(tmp_path: Path) -> None:
    """An older definition can bind a job by label, so only a detached cutoff is let off."""

    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    legacy = _job(service, document, "relax_b")
    directory = _job_directory(document, job.label)
    cleanup = _cleanup(document, {job.label: directory, legacy.label: directory})

    outcome = cleanup.execute(
        [cleanup.plan_item([job])], choose_disposition=lambda _item: "delete", stop_on_error=True
    )

    assert len(outcome.kept) == 1
    assert directory.is_dir()


def test_an_unbound_defined_cutoff_job_inside_the_folder_holds_it(tmp_path: Path) -> None:
    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    legacy = _cutoff_job(service, document, "relax_b")
    directory = _job_directory(document, job.label)
    inner = directory / legacy.label
    inner.mkdir()
    cleanup = _cleanup(document, {job.label: directory, legacy.label: inner})

    outcome = cleanup.execute(
        [cleanup.plan_item([job])], choose_disposition=lambda _item: "delete", stop_on_error=True
    )

    assert len(outcome.kept) == 1
    assert inner.is_dir()


@pytest.mark.skipif(os.name == "nt", reason="Legacy backslashes on POSIX")
def test_an_ambiguous_folder_is_protected_even_when_removing_its_owner(tmp_path: Path) -> None:
    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    directory = _job_directory(document, job.label)
    raw = r"files\pristine_relaxation"
    (document.project_root / raw).mkdir()
    definition = CalculationDefinition(
        parameters={"output_directory": raw, "job_ids_by_label": {"a": str(job.id)}}
    )
    document.calculations[definition.id] = definition
    cleanup = _cleanup(document, {job.label: directory})
    assert cleanup.folder_used_by_another_job(directory, together={job.id})
    cleanup.execute(
        [cleanup.plan_item([job])], choose_disposition=lambda _item: "delete", stop_on_error=True
    )
    assert (directory / "relax_a.castep").read_text() == "output"


def test_a_defined_job_bound_to_a_definition_does_hold_its_folder(tmp_path: Path) -> None:
    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    bound = _job(service, document, "relax_b")
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_geometry_optimization",
        parameters={"job_ids_by_label": {"row": str(bound.id)}},
    )
    document.calculations[definition.id] = definition
    directory = _job_directory(document, job.label)
    cleanup = _cleanup(document, {job.label: directory, bound.label: directory})

    outcome = cleanup.execute(
        [cleanup.plan_item([job])], choose_disposition=lambda _item: "delete", stop_on_error=True
    )

    assert len(outcome.kept) == 1
    assert directory.is_dir()


@pytest.mark.parametrize("between_answer", ["archive", None])
def test_items_sharing_a_folder_are_asked_once_and_go_together(
    tmp_path: Path, between_answer: str | None
) -> None:
    """The second item in a shared folder takes the first one's answer; Cancel keeps all."""

    service, document = _project(tmp_path)
    first = _job(service, document, "relax_a")
    between = _job(service, document, "relax_b")
    last = _job(service, document, "relax_c")
    shared = _job_directory(document, first.label)
    own = _job_directory(document, between.label)
    cleanup = _cleanup(document, {first.label: shared, between.label: own, last.label: shared})
    answers = {first.label: "delete", between.label: between_answer}
    asked: list[str] = []

    outcome = cleanup.execute(
        [cleanup.plan_item([first]), cleanup.plan_item([between]), cleanup.plan_item([last])],
        choose_disposition=lambda item: asked.append(item.label) or answers[item.label],
        stop_on_error=True,
    )

    assert asked == [first.label, between.label]
    if between_answer is None:
        assert outcome.cancelled
        assert shared.is_dir() and own.is_dir()
        assert all(job.id in document.jobs for job in (first, between, last))
        return
    assert outcome.completed
    assert not shared.exists()
    assert not own.exists()
    assert not any(job.id in document.jobs for job in (first, between, last))


def test_a_refused_item_keeps_a_folder_it_lives_inside(tmp_path: Path) -> None:
    service, document = _project(tmp_path)
    outer = _job(service, document, "relax_a")
    inner = _job(service, document, "relax_b")
    outer_directory = _job_directory(document, outer.label)
    inner_directory = outer_directory / inner.label
    inner_directory.mkdir()
    cleanup = _cleanup(document, {outer.label: outer_directory, inner.label: inner_directory})
    refused = JobCleanupItem(
        label=inner.label, jobs=(inner,), directory=inner_directory, refusal="- no"
    )
    inner.status = JobStatus.COMPLETED

    outcome = cleanup.execute(
        [cleanup.plan_item([outer]), refused],
        choose_disposition=lambda _item: "delete",
        stop_on_error=False,
    )

    assert inner_directory.is_dir()
    assert inner.id in document.jobs
    assert [entry.directory for entry in outcome.kept] == [outer_directory]


def test_a_job_an_item_releases_does_not_keep_its_folder_and_keeps_its_record(
    tmp_path: Path,
) -> None:
    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    released = _job(service, document, "relax_b")
    released.status = JobStatus.COMPLETED
    directory = _job_directory(document, job.label)
    cleanup = _cleanup(document, {job.label: directory, released.label: directory})
    item = JobCleanupItem(
        label=job.label, jobs=(job,), directory=directory, releases=frozenset({released.id})
    )

    outcome = cleanup.execute([item], choose_disposition=lambda _item: "delete", stop_on_error=True)

    assert outcome.kept == ()
    assert not directory.exists()
    assert released.id in document.jobs


def test_a_folder_holding_one_that_failed_to_clean_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, document = _project(tmp_path)
    inner_job = _job(service, document, "relax_a")
    outer_job = _job(service, document, "relax_b")
    outer = _job_directory(document, outer_job.label)
    inner = outer / inner_job.label
    inner.mkdir()
    (inner / "kept.castep").write_text("kept", encoding="utf-8")
    cleanup = _cleanup(document, {inner_job.label: inner, outer_job.label: outer})

    def _refuse_inner(path: Path) -> None:
        raise PermissionError(13, "denied")

    monkeypatch.setattr(cleanup, "delete_path", _refuse_inner)

    outcome = cleanup.execute(
        [cleanup.plan_item([inner_job]), cleanup.plan_item([outer_job])],
        choose_disposition=lambda _item: "delete",
        stop_on_error=False,
    )

    assert (inner / "kept.castep").is_file()
    assert inner_job.id in document.jobs
    assert [failure.item.label for failure in outcome.failures] == [inner_job.label]
    assert [entry.directory for entry in outcome.kept] == [outer]


def test_a_prompt_cannot_come_between_folders_linked_through_a_third(tmp_path: Path) -> None:
    """``outer/a`` brings ``outer``, which brings ``outer/b``, before anything unrelated."""

    service, document = _project(tmp_path)
    a_job = _job(service, document, "a")
    unrelated_job = _job(service, document, "unrelated")
    outer_job = _job(service, document, "outer")
    b_job = _job(service, document, "b")
    outer = _job_directory(document, outer_job.label)
    (outer / "a").mkdir()
    (outer / "b").mkdir()
    unrelated = _job_directory(document, unrelated_job.label)
    cleanup = _cleanup(
        document,
        {
            a_job.label: outer / "a",
            unrelated_job.label: unrelated,
            outer_job.label: outer,
            b_job.label: outer / "b",
        },
    )
    asked: list[str] = []

    def _answer(item: JobCleanupItem):
        asked.append(item.label)
        return None if item.label == unrelated_job.label else "delete"

    outcome = cleanup.execute(
        [cleanup.plan_item([job]) for job in (a_job, unrelated_job, outer_job, b_job)],
        choose_disposition=_answer,
        stop_on_error=True,
    )

    # ``outer/b`` goes with ``outer``, so it is not asked about; Cancel at the unrelated
    # folder, asked last, keeps every folder and job.
    assert outcome.cancelled
    assert asked == [a_job.label, outer_job.label, unrelated_job.label]
    assert (outer / "a").is_dir() and (outer / "b").is_dir()
    assert unrelated.is_dir()
    assert all(job.id in document.jobs for job in (a_job, unrelated_job, outer_job, b_job))


@pytest.mark.usefixtures("folder_symlinks")
def test_a_folder_holding_one_refused_at_its_turn_is_kept(tmp_path: Path) -> None:
    """A folder can turn into a link while an earlier prompt is open."""

    service, document = _project(tmp_path)
    first_job = _job(service, document, "relax_a")
    inner_job = _job(service, document, "relax_b")
    outer_job = _job(service, document, "relax_c")
    first = _job_directory(document, first_job.label)
    outer = _job_directory(document, outer_job.label)
    inner = outer / inner_job.label
    inner.mkdir()
    (outer / "real").mkdir()
    (outer / "real" / "kept.castep").write_text("kept", encoding="utf-8")
    cleanup = _cleanup(
        document, {first_job.label: first, inner_job.label: inner, outer_job.label: outer}
    )

    def _answer(item: JobCleanupItem):
        if item.label == first_job.label:
            inner.rmdir()
            inner.symlink_to(outer / "real", target_is_directory=True)
        return "delete"

    outcome = cleanup.execute(
        [cleanup.plan_item([job]) for job in (first_job, inner_job, outer_job)],
        choose_disposition=_answer,
        stop_on_error=False,
    )

    assert (outer / "real" / "kept.castep").is_file()
    assert inner_job.id in document.jobs
    assert [entry.directory for entry in outcome.kept] == [outer]


def test_a_job_whose_saved_name_leaves_its_place_does_not_hold_a_folder(tmp_path: Path) -> None:
    """``..`` reads as a whole workflow's folder, which would otherwise hold every job's."""

    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    stray = _job(service, document, "relax_b")
    stray.status = JobStatus.COMPLETED
    directory = _job_directory(document, job.label)
    cleanup = _cleanup(
        document, {job.label: directory, stray.label: directory.parent.parent / ".." / "files"}
    )

    outcome = cleanup.execute(
        [cleanup.plan_item([job])], choose_disposition=lambda _item: "delete", stop_on_error=True
    )

    assert outcome.kept == ()
    assert not directory.exists()


def test_a_folder_a_later_item_takes_is_not_reported_as_kept(tmp_path: Path) -> None:
    """A saved name leads the first item into the folder that is the second's own."""

    service, document = _project(tmp_path)
    stray = service.add_job(
        document,
        label="stray",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
    )
    owner = _job(service, document, "relax_a")
    directory = _job_directory(document, owner.label)
    cleanup = _cleanup(document, {stray.label: directory, owner.label: directory})

    outcome = cleanup.execute(
        [cleanup.plan_item([stray]), cleanup.plan_item([owner])],
        choose_disposition=lambda _item: "delete",
        stop_on_error=True,
    )

    assert not directory.exists()
    assert outcome.deleted == (directory,)
    assert outcome.kept == ()


def test_a_folder_holding_a_folder_just_moved_is_not_offered(tmp_path: Path) -> None:
    """The default archive place of a nested folder is inside the folder around it."""

    service, document = _project(tmp_path)
    inner_job = _job(service, document, "relax_a")
    outer_job = _job(service, document, "relax_b")
    outer = _job_directory(document, outer_job.label)
    inner = outer / inner_job.label
    inner.mkdir()
    (inner / "moved.castep").write_text("kept", encoding="utf-8")
    cleanup = _cleanup(document, {inner_job.label: inner, outer_job.label: outer})
    asked: list[str] = []

    def _answer(item: JobCleanupItem):
        asked.append(item.label)
        return "archive"

    outcome = cleanup.execute(
        [cleanup.plan_item([inner_job]), cleanup.plan_item([outer_job])],
        choose_disposition=_answer,
        stop_on_error=True,
    )

    assert asked == [inner_job.label]
    assert (outer / ARCHIVE_FOLDER_NAME / inner_job.label / "moved.castep").is_file()
    assert [entry.directory for entry in outcome.kept] == [outer]
    assert outcome.archived == (inner,)


def test_a_planned_jobs_folder_counts_as_in_use_though_it_is_not_on_disk(
    tmp_path: Path,
) -> None:
    service, document = _project(tmp_path)
    folder = document.project_root / "files" / "pristine_relaxation" / "planned"
    planned = service.new_job(
        label="planned",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    cleanup = JobFileCleanup(
        document_getter=lambda: document,
        job_output_directory=lambda job: folder if job is planned else None,
        job_seed_name=lambda job: job.label,
        planned_jobs=lambda: (planned,),
    )

    assert cleanup.folder_used_by_another_job(folder)
    assert not cleanup.folder_used_by_another_job(folder, together={planned.id})


@pytest.mark.usefixtures("folder_write_denied")
def test_a_failed_retry_puts_the_files_mode_back(tmp_path: Path) -> None:
    folder = tmp_path / "read_only_dir"
    folder.mkdir()
    inner = folder / "inner.txt"
    inner.write_text("x", encoding="utf-8")
    inner.chmod(0o444)
    folder.chmod(0o555)
    try:
        with pytest.raises(PermissionError):
            cleanup_module._force_writable_and_retry(
                os.unlink, str(inner), PermissionError(13, "denied", str(inner))
            )
        mode = stat.S_IMODE(inner.stat().st_mode)
    finally:
        folder.chmod(0o755)

    assert mode == 0o444


@pytest.mark.usefixtures("file_symlinks")
def test_a_link_that_cannot_be_deleted_leaves_its_target_alone(tmp_path: Path) -> None:
    target = tmp_path / "shared.usp"
    target.write_text("x", encoding="utf-8")
    target.chmod(0o600)
    original_mode = stat.S_IMODE(target.stat().st_mode)
    link = tmp_path / "job" / "shared.usp"
    link.parent.mkdir()
    link.symlink_to(target)
    error = PermissionError(13, "denied", str(link))

    with pytest.raises(PermissionError) as raised:
        cleanup_module._force_writable_and_retry(os.unlink, str(link), error)

    assert raised.value is error
    assert stat.S_IMODE(target.stat().st_mode) == original_mode
    assert link.is_symlink()


def test_files_that_appear_after_the_questions_keep_their_item(tmp_path: Path) -> None:
    service, document = _project(tmp_path)
    first, second = _job(service, document, "relax_a"), _job(service, document, "relax_b")
    first_directory = _job_directory(document, first.label)
    second_directory = document.project_root / "files" / "muon_relaxation" / second.label
    cleanup = _cleanup(document, {first.label: first_directory, second.label: second_directory})
    asked: list[str] = []

    def before_going(going: list[JobCleanupItem]) -> None:
        if any(item.label == first.label for item in going):
            # Files land in the second job's folder after every question was asked.
            second_directory.mkdir(parents=True, exist_ok=True)
            (second_directory / "late.castep").write_text("x", encoding="utf-8")

    outcome = cleanup.execute(
        # Planned with a folder that was gone by the time the questions were asked.
        [
            cleanup.plan_item([first]),
            JobCleanupItem(label=second.label, jobs=(second,), directory=second_directory),
        ],
        choose_disposition=lambda item: asked.append(item.label) or "delete",
        stop_on_error=False,
        before_going=before_going,
    )

    assert asked == [first.label]
    assert [item.label for item in outcome.cleaned] == [first.label]
    assert [failure.item.label for failure in outcome.failures] == [second.label]
    assert outcome.failures[0].reason == cleanup_module.FILES_APPEARED
    assert (second_directory / "late.castep").exists()
    assert second.id in document.jobs


def test_with_stop_on_error_nothing_after_a_refused_item_is_asked_about(tmp_path: Path) -> None:
    service, document = _project(tmp_path)
    first, second = _job(service, document, "relax_a"), _job(service, document, "relax_b")
    directories = {job.label: _job_directory(document, job.label) for job in (first, second)}
    cleanup = _cleanup(document, directories)
    refused = JobCleanupItem(
        label=first.label, jobs=(first,), directory=directories[first.label], refusal="- no"
    )
    asked: list[str] = []

    outcome = cleanup.execute(
        [refused, cleanup.plan_item([second])],
        choose_disposition=lambda item: asked.append(item.label) or "delete",
        stop_on_error=True,
    )

    assert asked == []
    assert [failure.item.label for failure in outcome.failures] == [first.label]
    assert outcome.cleaned == ()
    assert all(directory.exists() for directory in directories.values())


# -- A removed row's job waiting for its cancellation (a waiting removal) --------------


def _removed_running_job(tmp_path: Path, *, cancel: str | None):
    """Remove a row whose job is running, its cancel answered as ``cancel`` says.

    ``cancel`` is ``None`` for a cancel not confirmed yet, ``"confirmed"`` for one
    the runner confirms at once, and ``"in-project"`` for a cluster job cancelled
    in the project only. Returns the cleanup, the documents it reads (one, which
    a test may replace), the job, its run and the definition that bound it.
    """

    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    set_job_state(job, "running")
    run = CalculationRun(job_id=job.id, status=JobStatus.ACTIVE)
    document.runs[run.id] = run
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_geometry_optimization",
        parameters={"job_ids_by_label": {"relax_a": str(job.id)}},
    )
    document.calculations[definition.id] = definition
    directory = _job_directory(document, job.label)
    documents = [document]
    cleanup = JobFileCleanup(
        document_getter=lambda: documents[-1],
        job_output_directory=lambda job: directory if job.label == "relax_a" else None,
        job_seed_name=lambda job: job.label,
    )

    def before_going(_items) -> None:
        if cancel == "confirmed":
            service.end_job(job, EndReason.CANCELLED)
        elif cancel == "in-project":
            job.execution_target = "scarf"
            service.end_job(job, EndReason.CANCELLED)
            job.last_status_source = CANCEL_NOT_SENT_SOURCE

    outcome = cleanup.execute(
        [cleanup.plan_item([job])],
        choose_disposition=lambda _item: "delete",
        stop_on_error=False,
        before_going=before_going,
        wait_for={job.id},
    )
    assert outcome.completed and not directory.exists()
    return cleanup, documents, job, run, definition


@pytest.mark.parametrize("cancel", [None, "in-project"])
def test_an_unconfirmed_cancel_keeps_the_record_bound_to_no_row(tmp_path: Path, cancel) -> None:
    cleanup, (document,), job, run, definition = _removed_running_job(tmp_path, cancel=cancel)

    assert document.jobs.get(job.id) is job and run.id in document.runs
    assert definition.parameters["job_ids_by_label"] == {}
    assert cleanup.awaits_removal(job.id)
    # Not confirmed yet: settling leaves it.
    assert cleanup.settle_removal(job.id) is False
    assert job.id in document.jobs


def test_a_waiting_removal_loses_its_results_and_its_name_stays_taken(tmp_path: Path) -> None:
    # A continued job: an earlier run's result, and a new run still going.
    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    set_job_state(job, "running")
    done = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
    result = Result(calculation_run_id=done.id)
    done.result_id = result.id
    document.runs[done.id] = done
    document.results[result.id] = result
    cleanup = _cleanup(document, {})

    cleanup.execute(
        [cleanup.plan_item([job])],
        choose_disposition=lambda _item: "delete",
        stop_on_error=False,
        wait_for={job.id},
    )

    assert cleanup.awaits_removal(job.id)
    assert result.id not in document.results
    assert done.id in document.runs and done.result_id is None
    assert cleanup.unbound_job_names(WorkflowStage.PRISTINE_RELAXATION) == {"relax_a"}
    assert cleanup.unbound_job_names(WorkflowStage.CONVERGENCE_CUTOFF) == set()


def test_a_waiting_removal_keeps_the_folder_name_and_remote_seed_it_ran_under(
    tmp_path: Path,
) -> None:
    # A job whose label is not its folder's name (Muon Relaxations) reserves both.
    service, document = _project(tmp_path)
    job = _job(service, document, "Site 1")
    set_job_state(job, "running")
    job.execution_target, job.remote_directory = "scarf", "/remote/positivemuon/mu_site_1"
    folder = document.project_root / "files" / "pristine_relaxation" / "mu_site_1_local"
    documents = [document]
    cleanup = JobFileCleanup(
        document_getter=lambda: documents[-1],
        job_output_directory=lambda _job: folder,
        job_seed_name=lambda _job: "mu_site_1",
    )

    cleanup.execute(
        [cleanup.plan_item([job])],
        choose_disposition=lambda _item: "delete",
        stop_on_error=False,
        wait_for={job.id},
    )

    assert cleanup.unbound_job_names(WorkflowStage.PRISTINE_RELAXATION) == {
        "Site 1",
        "mu_site_1",
        "mu_site_1_local",
    }
    # A defined job no definition binds (one a reset detached) leaves its name free.
    _job(service, document, "detached")
    assert "detached" not in cleanup.unbound_job_names(WorkflowStage.PRISTINE_RELAXATION)


def test_a_confirmed_cancel_deletes_the_record_with_its_row(tmp_path: Path) -> None:
    cleanup, (document,), job, run, _definition = _removed_running_job(tmp_path, cancel="confirmed")

    assert job.id not in document.jobs and run.id not in document.runs
    assert not cleanup.awaits_removal(job.id)


def test_settling_a_waiting_removal_deletes_it_once_its_cancel_is_confirmed(
    tmp_path: Path,
) -> None:
    cleanup, (document,), job, run, _definition = _removed_running_job(tmp_path, cancel=None)
    ProjectService().end_job(job, EndReason.CANCELLED)

    assert cleanup.settle_removal(job.id) is True
    assert job.id not in document.jobs and run.id not in document.runs
    assert not cleanup.awaits_removal(job.id)


def test_complete_output_settles_a_waiting_removal_whatever_its_state(tmp_path: Path) -> None:
    cleanup, (document,), job, _run, _definition = _removed_running_job(tmp_path, cancel=None)

    assert cleanup.settle_removal(job.id, output_complete=True) is True
    assert job.id not in document.jobs


def test_a_job_its_removal_did_not_cancel_is_deleted_whatever_its_state(tmp_path: Path) -> None:
    service, document = _project(tmp_path)
    job = _job(service, document, "relax_a")
    set_job_state(job, "running")
    cleanup = _cleanup(document, {})

    cleanup.execute(
        [cleanup.plan_item([job])], choose_disposition=lambda _item: "delete", stop_on_error=False
    )

    assert job.id not in document.jobs
    assert not cleanup.awaits_removal(job.id)


def test_a_project_opened_again_has_no_waiting_removals(tmp_path: Path) -> None:
    cleanup, documents, job, _run, _definition = _removed_running_job(tmp_path, cancel=None)
    service = ProjectService()
    service.save_project(documents[0])
    documents.append(service.load_project(documents[0].project_root))
    reopened = documents[-1]

    assert job.id in reopened.jobs
    assert not cleanup.awaits_removal(job.id)
    service.end_job(reopened.jobs[job.id], EndReason.CANCELLED)
    assert cleanup.settle_removal(job.id) is False
    assert job.id in reopened.jobs


@pytest.mark.parametrize("use_link", [False, True])
def test_jobs_in_another_jobs_folder_indexes_paths_linearly_and_preserves_overlap_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_link: bool, request: pytest.FixtureRequest
) -> None:
    """Folder-overlap checks avoid O(N x M) Path.is_relative_to scans and keep exact path rules."""

    if use_link:
        request.getfixturevalue("folder_symlinks")
    service, document = _project(tmp_path)
    root = document.project_root / "files" / "pristine_relaxation"
    root.mkdir(parents=True)
    directories: dict[str, Path] = {}

    # 30 disjoint sibling jobs, including prefix-sharing names (relax_1 vs relax_10).
    disjoint: list[Job] = []
    for index in range(1, 31):
        job = _job(service, document, f"relax_{index}")
        folder = root / f"relax_{index}"
        folder.mkdir()
        directories[job.label] = folder
        disjoint.append(job)

    # Exact collision (two jobs sharing one folder).
    shared_a = _job(service, document, "shared_a")
    shared_b = _job(service, document, "shared_b")
    shared_dir = root / "shared"
    shared_dir.mkdir()
    directories[shared_a.label] = shared_dir
    directories[shared_b.label] = shared_dir

    # Parent/child nested folders.
    parent_job = _job(service, document, "parent")
    child_job = _job(service, document, "child")
    parent_dir = root / "nested"
    child_dir = parent_dir / "child"
    child_dir.mkdir(parents=True)
    directories[parent_job.label] = parent_dir
    directories[child_job.label] = child_dir

    # A separate job owns the same folder, directly or through a symlink.
    alias_job = _job(service, document, "alias_of_2")
    alias_dir = directories[disjoint[1].label]
    if use_link:
        alias_dir = root / "alias_of_2"
        alias_dir.symlink_to(directories[disjoint[1].label], target_is_directory=True)
    directories[alias_job.label] = alias_dir

    # Unbound DEFINED cutoff job in cutoff_300: must not block exact match on cutoff_300,
    # but still blocks a strict child inside cutoff_300.
    cutoff_root = document.project_root / "files" / "convergence_cutoff"
    cutoff_dir = cutoff_root / "cutoff_300"
    cutoff_child_dir = cutoff_dir / "inner"
    cutoff_child_dir.mkdir(parents=True)
    detached_cutoff = service.add_job(
        document,
        label="detached_cutoff",
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    bound_cutoff = service.add_job(
        document,
        label="bound_cutoff",
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    cutoff_child = service.add_job(
        document,
        label="cutoff_child",
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    directories[detached_cutoff.label] = cutoff_dir
    directories[bound_cutoff.label] = cutoff_dir
    directories[cutoff_child.label] = cutoff_child_dir
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff_set",
        parameters={"job_ids_by_cutoff": {"300.0": str(bound_cutoff.id)}},
    )
    document.calculations[definition.id] = definition

    cleanup = _cleanup(document, directories)

    # Guard against O(N x M) Path.is_relative_to regressions.
    is_relative_calls = 0
    real_is_relative_to = Path.is_relative_to

    def counted_is_relative_to(self: Path, *other: object) -> bool:
        nonlocal is_relative_calls
        is_relative_calls += 1
        return real_is_relative_to(self, *other)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "is_relative_to", counted_is_relative_to)

    calls_after_folders_in_use: int | None = None
    real_folders_in_use = cleanup._folders_in_use

    def tracked_folders_in_use() -> list[tuple[Job, Path]]:
        nonlocal calls_after_folders_in_use
        result = real_folders_in_use()
        calls_after_folders_in_use = is_relative_calls
        return result

    monkeypatch.setattr(cleanup, "_folders_in_use", tracked_folders_in_use)

    together_calls: list[UUID] = []

    def together(job: Job) -> set[UUID]:
        together_calls.append(job.id)
        if job.id in {shared_a.id, shared_b.id}:
            return {shared_a.id, shared_b.id}
        return {job.id}

    all_jobs = [*disjoint, shared_a, shared_b, parent_job, child_job, alias_job]
    refused = cleanup.jobs_in_another_jobs_folder(all_jobs, together=together)

    # _folders_in_use validates each job's folder once (O(N); ~2-4 is_relative_to calls per job
    # across Python 3.12/3.13); _FolderOverlapIndex construction and overlap lookups perform 0.
    assert calls_after_folders_in_use is not None
    assert is_relative_calls == calls_after_folders_in_use
    assert is_relative_calls <= 5 * len(document.jobs)
    # Shared_a/shared_b are allowed via together(); relax_2 collides with alias_job;
    # parent_job and child_job collide with each other; all other disjoint jobs pass cleanly.
    assert {job.id for job in refused} == {
        disjoint[1].id,
        alias_job.id,
        parent_job.id,
        child_job.id,
    }
    # together() is evaluated lazily — only for jobs that actually overlap another job's folder.
    assert set(together_calls) == {
        disjoint[1].id,
        alias_job.id,
        shared_a.id,
        shared_b.id,
        parent_job.id,
        child_job.id,
    }

    # Detached cutoff job does not block bound_cutoff in the exact same folder when no child exists.
    del document.jobs[cutoff_child.id]
    assert cleanup.jobs_in_another_jobs_folder([bound_cutoff], together=lambda j: {j.id}) == []
    # Re-add cutoff_child: detached_cutoff is a strict ancestor of cutoff_child, so it DOES block.
    document.jobs[cutoff_child.id] = cutoff_child
    assert cleanup.jobs_in_another_jobs_folder([cutoff_child], together=lambda j: {j.id}) == [
        cutoff_child
    ]

    # FolderOwnershipSnapshot uses the same index (0 Path.is_relative_to calls on queries)
    # and updates incrementally on record_claim.
    snapshot = cleanup.snapshot_folder_ownership()
    calls_before_snapshot_queries = is_relative_calls
    assert (
        snapshot.folder_used_by_another_job(
            directories[disjoint[0].label], together={disjoint[0].id}
        )
        is False
    )
    assert (
        snapshot.folder_used_by_another_job(
            directories[disjoint[1].label], together={disjoint[1].id}
        )
        is True
    )
    claimed = _job(service, document, "claimed_new")
    claimed_dir = root / "claimed_new"
    claimed_dir.mkdir()
    assert snapshot.folder_used_by_another_job(claimed_dir) is False
    snapshot.record_claim(claimed, claimed_dir)
    assert snapshot.folder_used_by_another_job(claimed_dir) is True
    assert snapshot.folder_used_by_another_job(claimed_dir, together={claimed.id}) is False
    assert is_relative_calls == calls_before_snapshot_queries
