"""Removing a sweep row removes its job, the same way on both convergence pages.

Each test runs a sweep through :func:`tests.support.convergence_sweeps.finish_sweep`
in a ``MainWindow`` and removes a row with its ``x``, so the removal goes
through the page and the window's wiring. A finished row's job leaves the
project; when the job's folder holds files the user is asked what to do with
them. A queued or running job is cancelled only once every question has been
answered and the removal is going ahead.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import copy
import os
import stat
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
import pytest

from mufinder.app import workflow_table_utils
import mufinder.app.main_window as main_window_module
from mufinder.app.main_window import MainWindow
from mufinder.app.workflow_table_utils import confirm_choice as _real_confirm_choice
from mufinder.domain.enums import JobStatus
from mufinder.domain.models import Job
from mufinder.persistence.codec import to_jsonable
from mufinder.services.convergence_sweeps import drop_convergence_sweep
from mufinder.services.job_file_cleanup import JobFileCleanup

from tests.support.controllers import accept_submission
from tests.support.convergence_sweeps import SweepPage, click_remove, finish_sweep, sweep_page
from tests.support.jobs import leave_output_on_cluster, set_job_state
from tests.support.main_window import fake_local_submission, open_project_with_host
from tests.support.qt import (
    answer_next_message_box,
    open_and_take_focus,
    pump_until,
    record_warnings,
    select_table_rows,
)

SWEEPS = ("cutoff", "kpoint")

#: What the file question and the status bar say on each page.
WORDING = {
    "cutoff": {
        "title": "Remove cutoff with files",
        "text": "Cutoff 300 eV has associated files in {folder}.",
        "keep": "or 'Cancel' to keep the cutoff entry.",
        "removed": "Removed 1 convergence cutoff entry",
        "noun": "cutoff",
        "entries": "convergence cutoff entries",
    },
    "kpoint": {
        "title": "Remove grid with files",
        "text": "Grid 2 x 2 x 2 has associated files in {folder}.",
        "keep": "or 'Cancel' to keep the grid entry.",
        "removed": "Removed 1 k-point grid entry",
        "noun": "grid",
        "entries": "k-point grid entries",
    },
}


def _several_rows_keep(kind: str) -> str:
    """The end of the file question when several rows go: Cancel keeps all of them."""

    noun = WORDING[kind]["noun"]
    return f"or 'Cancel' to keep every {noun} being removed, with its job and files."


def _finished_page(window: MainWindow, tmp_path: Path, kind: str) -> tuple[SweepPage, dict]:
    open_project_with_host(window, tmp_path)
    page = sweep_page(window, kind)
    return page, finish_sweep(window, page)


def _job_folder(window: MainWindow, page: SweepPage, job: Job) -> Path:
    """Write a file into ``job``'s folder, under the sweep's output folder, and return it."""

    folder = window._document.project_root / "files" / page.controller.output_folder / job.label
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{job.label}.castep").write_text("done", encoding="utf-8")
    return folder


def _listed(page: SweepPage) -> list[Any]:
    view = page.view
    return [view._key_at_row(row, strict=False) for row in range(view._table.rowCount())]


def _answer(monkeypatch: pytest.MonkeyPatch, answer: str) -> list[dict[str, object]]:
    """Answer every ``confirm_choice`` question with ``answer``, and record it."""

    asked: list[dict[str, object]] = []

    def _choose(_parent, title, text, choices, *, default, escape, **kwargs) -> str:
        asked.append({"title": title, "text": text, "choices": list(choices), **kwargs})
        return answer

    monkeypatch.setattr(workflow_table_utils, "confirm_choice", _choose)
    return asked


@pytest.mark.parametrize("kind", SWEEPS)
def test_removing_a_finished_row_removes_its_job_from_the_project(
    main_window, tmp_path, kind: str, answered_choices
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    document = main_window._document
    first, *rest = page.finished
    definition = page.controller.active_definition()
    job_count = len(document.jobs)

    click_remove(page, first)

    assert jobs[first].id not in document.jobs
    assert len(document.jobs) == job_count - 1
    assert all(jobs[key].id in document.jobs for key in rest)
    assert _listed(page) == rest
    assert (
        page.controller.mapping_key(first)
        not in definition.parameters[page.controller.mapping_name]
    )
    # No folder on disk, so nothing to ask.
    assert answered_choices == []
    assert main_window.statusBar().currentMessage() == WORDING[kind]["removed"]

    main_window._project_service.save_project(document)
    reopened = main_window._project_service.load_project(document.project_root)
    assert jobs[first].id not in reopened.jobs
    assert all(jobs[key].id in reopened.jobs for key in rest)
    saved = reopened.calculations[definition.id]
    assert page.controller.mapping_key(first) not in saved.parameters[page.controller.mapping_name]
    assert [
        page.controller.key_codec.coerce(raw)
        for raw in saved.parameters["configuration"]["sweep_values"]
    ] == rest


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_row_removal_saves_the_project_so_reopening_shows_it_gone(
    main_window, tmp_path, kind: str, answered_choices
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    document = main_window._document
    service = main_window._project_service
    first, *rest = page.finished
    definition = page.controller.active_definition()
    service.save_project(document)

    click_remove(page, first)

    # Reopened from disk with no save of its own: the removal saved the project.
    reopened = service.load_project(document.project_root)
    assert jobs[first].id not in reopened.jobs
    assert all(jobs[key].id in reopened.jobs for key in rest)
    saved = reopened.calculations[definition.id]
    assert page.controller.mapping_key(first) not in saved.parameters[page.controller.mapping_name]
    assert [
        page.controller.key_codec.coerce(raw)
        for raw in saved.parameters["configuration"]["sweep_values"]
    ] == rest
    form = reopened.ui_state[page.controller.form_state_key]
    codec = page.controller.key_codec
    assert [codec.coerce(raw) for raw in form[page.controller.keys_state_field]] == rest
    assert main_window.statusBar().currentMessage() == WORDING[kind]["removed"]


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_row_removal_whose_save_fails_says_so_in_its_status(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    document = main_window._document
    main_window._project_service.save_project(document)
    first, *rest = page.finished
    folder = _job_folder(main_window, page, jobs[first])
    _answer(monkeypatch, "delete")

    def fail_to_save(_document) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(main_window._project_service, "save_project", fail_to_save)

    click_remove(page, first)

    # The row went, but the project on disk still holds it: the status bar says so.
    assert not folder.exists()
    assert jobs[first].id not in document.jobs
    assert _listed(page) == rest
    assert main_window.statusBar().currentMessage() == (
        f"{WORDING[kind]['removed']}; autosave failed; deleted 1 folder"
    )


@pytest.mark.parametrize("kind", SWEEPS)
@pytest.mark.parametrize("answer", ["archive", "delete"])
def test_a_finished_rows_files_are_asked_about_and_the_answer_is_done(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str, answer: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    document = main_window._document
    first, *rest = page.finished
    job = jobs[first]
    folder = _job_folder(main_window, page, job)
    asked = _answer(monkeypatch, answer)

    click_remove(page, first)

    wording = WORDING[kind]
    assert [(prompt["title"], prompt["text"]) for prompt in asked] == [
        (wording["title"], wording["text"].format(folder=folder.name))
    ]
    assert str(asked[0]["detail"]).endswith(wording["keep"])
    assert [key for key, _label in asked[0]["choices"]] == ["delete", "archive", "cancel"]
    assert not folder.exists()
    archived = folder.parent / "removed_from_workflow" / folder.name
    assert archived.exists() is (answer == "archive")
    assert job.id not in document.jobs
    assert _listed(page) == rest
    # "Move files" moved the folder.
    verb = "moved" if answer == "archive" else "deleted"
    assert main_window.statusBar().currentMessage() == f"{wording['removed']}; {verb} 1 folder"


@pytest.mark.parametrize("kind", SWEEPS)
def test_cancelling_the_file_question_keeps_the_row_its_job_and_its_files(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    document = main_window._document
    first = page.finished[0]
    job = jobs[first]
    folder = _job_folder(main_window, page, job)
    definition = page.controller.active_definition()
    asked = _answer(monkeypatch, "cancel")

    click_remove(page, first)

    assert len(asked) == 1
    assert (folder / f"{job.label}.castep").exists()
    assert job.id in document.jobs
    assert _listed(page) == list(page.finished)
    assert definition.parameters[page.controller.mapping_name][
        page.controller.mapping_key(first)
    ] == str(job.id)
    assert page.controller.build_states()[first].status == "completed"


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_row_without_a_job_removes_with_no_question(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str, answered_choices
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    document = main_window._document
    monkeypatch.setattr(page.view, "prompt_new_key", lambda: page.extra)
    page.view._add_button.click()
    job_ids = set(document.jobs)

    click_remove(page, page.extra)

    assert answered_choices == []
    assert set(document.jobs) == job_ids
    assert _listed(page) == list(page.finished)
    assert all(page.controller.build_states()[key].status == "completed" for key in jobs)


def _run(
    window: MainWindow, page: SweepPage, jobs: dict, keys, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[Any, bool, bool]]:
    """Put the jobs of ``keys`` in the running state; record each cancellation asked for.

    Each record is ``(job id, still in the project, job folder on disk)``.
    """

    # No process owns these jobs, so the periodic check must not stop them meanwhile.
    window._jobs.check_timer.stop()
    for key in keys:
        set_job_state(jobs[key], "running")
    page.controller.refresh_view()
    cancelled: list[tuple[Any, bool, bool]] = []

    def _cancel(to_cancel, **_kw) -> None:
        for each in to_cancel:
            folder = (
                window._document.project_root / "files" / page.controller.output_folder / each.label
            )
            cancelled.append((each.id, each.id in window._document.jobs, folder.exists()))
            set_job_state(each, "cancelled")

    monkeypatch.setattr(window._jobs, "cancel_jobs", _cancel)
    return cancelled


def _press_delete_on(
    window: MainWindow, page: SweepPage, keys, *, answer: dict | None = None
) -> dict[str, object]:
    """Select the rows of ``keys`` on the shown page and press Delete.

    ``answer`` answers the first message box the press opens, as
    :func:`answer_next_message_box` does, and its record is returned.
    """

    table = page.view._table
    assert window.show_page(f"convergence_{page.kind}")
    seen: dict[str, object] = {}
    try:
        open_and_take_focus(window)
        table.setFocus()
        select_table_rows(table, page.view._rows_for_keys(tuple(keys)))
        if answer is not None:
            seen = answer_next_message_box(**answer)
        QTest.keyClick(table, Qt.Key.Key_Delete)
    finally:
        window.hide()
    return seen


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_running_job_without_files_is_cancelled_and_removed_after_one_question(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str, confirmed_destructive_actions
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    document = main_window._document
    first = page.finished[0]
    job = jobs[first]
    cancelled = _run(main_window, page, jobs, [first], monkeypatch)
    asked = _answer(monkeypatch, "cancel")

    click_remove(page, first)

    assert len(confirmed_destructive_actions) == 1
    assert "will be cancelled" in confirmed_destructive_actions[0]["detail"]
    assert asked == []
    # Cancelled while the job was still in the project, then removed with its row.
    assert cancelled == [(job.id, True, False)]
    assert job.id not in document.jobs
    assert _listed(page) == list(page.finished[1:])


@pytest.mark.parametrize("kind", SWEEPS)
def test_declining_the_row_confirmation_leaves_a_running_job_running(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    first = page.finished[0]
    folder = _job_folder(main_window, page, jobs[first])
    cancelled = _run(main_window, page, jobs, [first], monkeypatch)
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: False)
    asked = _answer(monkeypatch, "archive")

    click_remove(page, first)

    assert cancelled == []
    assert asked == []
    assert jobs[first].status == JobStatus.ACTIVE
    assert folder.exists()
    assert _listed(page) == list(page.finished)


@pytest.mark.parametrize("kind", SWEEPS)
def test_cancel_at_the_file_question_leaves_a_running_job_running(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str, confirmed_destructive_actions
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    document = main_window._document
    first = page.finished[0]
    job = jobs[first]
    folder = _job_folder(main_window, page, job)
    cancelled = _run(main_window, page, jobs, [first], monkeypatch)
    asked = _answer(monkeypatch, "cancel")

    click_remove(page, first)

    assert "will be cancelled" in confirmed_destructive_actions[-1]["detail"]
    assert [prompt["title"] for prompt in asked] == [WORDING[kind]["title"]]
    assert cancelled == []
    assert job.status == JobStatus.ACTIVE
    assert job.id in document.jobs
    assert (folder / f"{job.label}.castep").exists()
    assert _listed(page) == list(page.finished)
    assert page.controller.build_states()[first].status == "running"


@pytest.mark.parametrize("kind", SWEEPS)
@pytest.mark.parametrize("answer", ["archive", "delete"])
def test_going_ahead_at_the_file_question_cancels_the_job_before_its_files_go(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str, answer: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    document = main_window._document
    first = page.finished[0]
    job = jobs[first]
    folder = _job_folder(main_window, page, job)
    cancelled = _run(main_window, page, jobs, [first], monkeypatch)
    _answer(monkeypatch, answer)

    click_remove(page, first)

    # Cancelled after the answer, with the job and its folder still in place.
    assert cancelled == [(job.id, True, True)]
    assert not folder.exists()
    archived = folder.parent / "removed_from_workflow" / folder.name
    assert archived.exists() is (answer == "archive")
    assert job.id not in document.jobs
    assert _listed(page) == list(page.finished[1:])


@pytest.mark.parametrize("kind", SWEEPS)
@pytest.mark.parametrize(
    ("answer", "goes"),
    [("cancel", False), ("archive_all", True), ("delete_all", True)],
)
def test_several_running_rows_are_cancelled_only_when_their_removal_goes_ahead(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str, answer: str, goes: bool
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    document = main_window._document
    first, second, third = page.finished
    folders = {key: _job_folder(main_window, page, jobs[key]) for key in (first, second)}
    # The third row's job has no folder: it goes with the others, or stays with them.
    cancelled = _run(main_window, page, jobs, [first, second, third], monkeypatch)
    asked = _answer(monkeypatch, answer)

    _press_delete_on(main_window, page, (first, second, third))

    assert len(asked) == 1
    if not goes:
        assert cancelled == []
        assert all(jobs[key].status == JobStatus.ACTIVE for key in page.finished)
        assert all(folder.exists() for folder in folders.values())
        assert _listed(page) == list(page.finished)
        return
    assert cancelled == [
        (jobs[first].id, True, True),
        (jobs[second].id, True, True),
        (jobs[third].id, True, False),
    ]
    assert not any(folder.exists() for folder in folders.values())
    assert all(jobs[key].id not in document.jobs for key in page.finished)
    assert _listed(page) == []


@pytest.mark.parametrize("kind", SWEEPS)
def test_removing_a_row_leaves_older_definitions_as_they_were(
    main_window, tmp_path, kind: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    document = main_window._document
    controller = page.controller
    first, *rest = page.finished
    active = controller.active_definition()
    earlier_job = main_window._project_service.add_job(
        document,
        label=jobs[first].label,
        workflow_stage=controller.stage,
        calc_type=controller.job_calc_type,
    )
    earlier_job.status = JobStatus.COMPLETED
    older = replace(
        active,
        id=uuid4(),
        created_at=active.created_at - timedelta(days=1),
        parameters=copy.deepcopy(active.parameters),
    )
    older.parameters[controller.mapping_name][controller.mapping_key(first)] = str(earlier_job.id)
    document.calculations[older.id] = older

    saved = copy.deepcopy(older.parameters)

    click_remove(page, first)

    assert controller.mapping_key(first) not in active.parameters[controller.mapping_name]
    values = [
        controller.key_codec.coerce(raw)
        for raw in active.parameters["configuration"]["sweep_values"]
    ]
    assert values == rest
    assert jobs[first].id not in document.jobs
    # Only the sweep on show loses the row: an older definition keeps its configuration
    # and its binding, and the earlier run stays in the project.
    assert older.parameters == saved
    assert earlier_job.id in document.jobs


#: How the file question is answered in the real box, and what each answer does:
#: ``None`` keeps the row, its job and its files; otherwise the folder is deleted
#: or moved and the row and its job go.
ONE_ROW_ANSWERS = [
    pytest.param({"key": Qt.Key.Key_Return}, None, id="enter"),
    pytest.param({"key": Qt.Key.Key_Escape}, None, id="escape"),
    pytest.param({"click": "Cancel"}, None, id="cancel"),
    pytest.param({"click": "Delete files"}, "delete", id="delete-files"),
    pytest.param({"click": "Move files"}, "archive", id="move-files"),
]
SEVERAL_ROW_ANSWERS = [
    pytest.param({"key": Qt.Key.Key_Return}, None, id="enter"),
    pytest.param({"key": Qt.Key.Key_Escape}, None, id="escape"),
    pytest.param({"click": "Cancel"}, None, id="cancel"),
    pytest.param({"click": "Delete all"}, "delete", id="delete-all"),
    pytest.param({"click": "Move all"}, "archive", id="move-all"),
]


def _assert_kept(window: MainWindow, page: SweepPage, jobs: dict, folders: dict) -> None:
    """Every finished row, and the jobs and files of ``folders``, are as they were."""

    assert _listed(page) == list(page.finished)
    for key, folder in folders.items():
        assert (folder / f"{jobs[key].label}.castep").exists()
        assert jobs[key].id in window._document.jobs
        assert page.controller.build_states()[key].status == "completed"


def _assert_done(window: MainWindow, jobs: dict, folders: dict, done: str) -> None:
    """The folders of ``folders`` were deleted or moved, and their jobs left the project."""

    for key, folder in folders.items():
        assert not folder.exists()
        archived = folder.parent / "removed_from_workflow" / folder.name
        assert archived.exists() is (done == "archive")
        assert jobs[key].id not in window._document.jobs


@pytest.mark.parametrize("kind", SWEEPS)
@pytest.mark.parametrize(("answer", "done"), ONE_ROW_ANSWERS)
def test_the_file_question_for_one_row_defaults_to_cancel(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str, answer, done
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    first, *rest = page.finished
    folders = {first: _job_folder(main_window, page, jobs[first])}
    monkeypatch.setattr(workflow_table_utils, "confirm_choice", _real_confirm_choice)

    seen = answer_next_message_box(**answer)
    click_remove(page, first)

    assert seen["text"] == WORDING[kind]["text"].format(folder=folders[first].name)
    assert sorted(seen["buttons"]) == ["Cancel", "Delete files", "Move files"]
    assert seen["default"] == "Cancel"
    assert seen["escape"] == "Cancel"
    if done is None:
        _assert_kept(main_window, page, jobs, folders)
    else:
        _assert_done(main_window, jobs, folders, done)
        assert _listed(page) == rest


@pytest.mark.parametrize("kind", SWEEPS)
@pytest.mark.parametrize(("answer", "done"), SEVERAL_ROW_ANSWERS)
def test_the_file_question_for_several_rows_defaults_to_cancel(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str, answer, done
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    first, second, *rest = page.finished
    folders = {key: _job_folder(main_window, page, jobs[key]) for key in (first, second)}
    questions: list[str] = []

    def _first_question_only(*args, **kwargs) -> str:
        # Only the first question is shown; a second one means the first answer did
        # not cover both rows, and it is recorded and answered Cancel unseen.
        questions.append(args[1])
        if len(questions) > 1:
            return "cancel"
        return _real_confirm_choice(*args, **kwargs)

    monkeypatch.setattr(workflow_table_utils, "confirm_choice", _first_question_only)
    # One answer covers both rows: Delete all and Move all answer for the second
    # too, and Cancel at the first keeps it and every row after it.
    seen = _press_delete_on(main_window, page, (first, second), answer=answer)

    assert questions == [WORDING[kind]["title"]]
    assert sorted(seen["buttons"]) == [
        "Cancel",
        "Delete all",
        "Delete files",
        "Move all",
        "Move files",
    ]
    assert seen["default"] == "Cancel"
    assert seen["escape"] == "Cancel"
    if done is None:
        _assert_kept(main_window, page, jobs, folders)
    else:
        _assert_done(main_window, jobs, folders, done)
        assert _listed(page) == rest


# -- A sweep written before job mappings ----------------------------------------------


def _legacy_sweep_with_a_twin(
    window: MainWindow, tmp_path: Path, kind: str
) -> tuple[SweepPage, dict, Any, Any, Job]:
    """A sweep written before job mappings, on show, beside a sweep binding a namesake job.

    The legacy sweep finds its rows' jobs by name. The other sweep binds a newer job
    named as the legacy sweep's first row's job, so that row's name finds the other
    sweep's job. Returns the page, the legacy sweep's own jobs by value, the legacy
    and the other definition, and the namesake job.
    """

    page, jobs = _finished_page(window, tmp_path, kind)
    document = window._document
    controller = page.controller
    first = page.finished[0]
    legacy = controller.active_definition()
    controller.add_sweep("other", page.view.shown_rows_state())
    page.view.configure_requested.emit(page.view.build_config())
    other = controller.active_definition()
    twin = window._project_service.add_job(
        document,
        label=jobs[first].label,
        workflow_stage=controller.stage,
        calc_type=controller.job_calc_type,
    )
    twin.status = JobStatus.COMPLETED
    other.parameters[controller.mapping_name] = {controller.mapping_key(first): str(twin.id)}
    controller.show_sweep(legacy.id)
    del legacy.parameters[controller.mapping_name]
    legacy.parameters["job_labels"] = [jobs[key].label for key in page.finished]
    window._refresh_jobs_table()
    controller.refresh_view()
    assert controller.active_definition() is legacy
    assert controller.build_states()[first].job_id == twin.id
    return page, jobs, legacy, other, twin


#: The status bar's note on jobs a removal leaves because they were found by name.
KEPT_BY_NAME = "kept {count} on the Job Dashboard"


@pytest.mark.parametrize("kind", SWEEPS)
def test_removing_a_row_known_by_name_leaves_its_job_and_files(
    main_window, tmp_path, kind: str, answered_choices, confirmed_destructive_actions
) -> None:
    window = main_window
    page, jobs, legacy, other, twin = _legacy_sweep_with_a_twin(window, tmp_path, kind)
    document = window._document
    controller = page.controller
    first, second, third = page.finished
    folder = _job_folder(window, page, twin)

    click_remove(page, first)

    # The other sweep's job, which the row found by its name, stays with its folder.
    assert twin.id in document.jobs
    assert jobs[first].id in document.jobs
    assert other.parameters[controller.mapping_name] == {
        controller.mapping_key(first): str(twin.id)
    }
    assert (folder / f"{twin.label}.castep").exists()
    assert answered_choices == []
    assert "will be cancelled" not in confirmed_destructive_actions[-1]["detail"]
    assert confirmed_destructive_actions[-1]["detail"] == (
        "1 job stays in the project, on the Job Dashboard."
    )
    # The row is removed and unbound.
    assert _listed(page) == [second, third]
    configuration = legacy.parameters["configuration"]
    assert [controller.key_codec.coerce(raw) for raw in configuration["sweep_values"]] == [
        second,
        third,
    ]
    if kind == "cutoff":
        # A cutoff finds its job through the label list parallel to its values.
        assert legacy.parameters["job_labels"] == [jobs[second].label, jobs[third].label]
    assert controller.mapping_name not in legacy.parameters
    assert window.statusBar().currentMessage() == (
        f"{WORDING[kind]['removed']}; " + KEPT_BY_NAME.format(count="1 job")
    )

    # A row whose name finds its own job leaves that job too.
    click_remove(page, second)

    assert jobs[second].id in document.jobs
    assert _listed(page) == [third]

    window._project_service.save_project(document)
    reopened = window._project_service.load_project(document.project_root)
    assert {twin.id, jobs[first].id, jobs[second].id} <= set(reopened.jobs)
    saved = reopened.calculations[legacy.id]
    assert [
        controller.key_codec.coerce(raw)
        for raw in saved.parameters["configuration"]["sweep_values"]
    ] == [third]
    if kind == "cutoff":
        assert saved.parameters["job_labels"] == [jobs[third].label]
    assert controller.mapping_name not in saved.parameters


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_running_job_known_by_name_is_not_cancelled_when_its_row_goes(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str, confirmed_destructive_actions
) -> None:
    window = main_window
    page, jobs, _legacy, _other, twin = _legacy_sweep_with_a_twin(window, tmp_path, kind)
    first = page.finished[0]
    window._jobs.check_timer.stop()
    set_job_state(twin, "running")
    page.controller.refresh_view()
    cancelled: list[Job] = []
    monkeypatch.setattr(window._jobs, "cancel_jobs", lambda batch, **_kw: cancelled.extend(batch))

    click_remove(page, first)

    assert confirmed_destructive_actions[-1]["detail"] == (
        "1 job stays in the project, on the Job Dashboard."
    )
    assert cancelled == []
    assert twin.status == JobStatus.ACTIVE
    assert twin.id in window._document.jobs
    assert _listed(page) == list(page.finished[1:])


@pytest.mark.parametrize("kind", SWEEPS)
def test_remove_sweep_leaves_the_jobs_a_sweep_knows_by_name(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str, confirmed_destructive_actions
) -> None:
    window = main_window
    page, jobs, legacy, other, twin = _legacy_sweep_with_a_twin(window, tmp_path, kind)
    document = window._document
    folders = {key: _job_folder(window, page, job) for key, job in jobs.items()}
    asked = _answer(monkeypatch, "delete_all")
    cancelled: list[Job] = []
    monkeypatch.setattr(window._jobs, "cancel_jobs", lambda batch, **_kw: cancelled.extend(batch))
    index = page.controller.listed_sweeps().index(legacy)
    menu = page.view.sweep_tab_menu(index)
    (remove,) = [action for action in menu.actions() if action.text() == "Remove sweep"]

    remove.trigger()

    assert confirmed_destructive_actions[-1]["detail"] == (
        "Its 3 jobs stay in the project, on the Job Dashboard."
    )
    assert legacy.id not in document.calculations
    assert asked == []
    assert cancelled == []
    assert {twin.id, *(job.id for job in jobs.values())} <= set(document.jobs)
    assert all(folder.exists() for folder in folders.values())
    assert page.controller.active_definition() is other
    assert window.statusBar().currentMessage() == (
        "Removed sweep 'sweep'; " + KEPT_BY_NAME.format(count="3 jobs")
    )


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_sweep_with_a_job_mapping_still_removes_its_rows_job(
    main_window, tmp_path, kind: str
) -> None:
    window = main_window
    page, jobs, _legacy, other, twin = _legacy_sweep_with_a_twin(window, tmp_path, kind)
    page.controller.show_sweep(other.id)

    click_remove(page, page.finished[0])

    assert twin.id not in window._document.jobs
    assert jobs[page.finished[0]].id in window._document.jobs
    assert window.statusBar().currentMessage() == WORDING[kind]["removed"]


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_row_known_by_name_with_no_job_leaves_a_folder_of_its_name(
    main_window, tmp_path, kind: str, answered_choices
) -> None:
    window = main_window
    page, jobs, legacy, _other, _twin = _legacy_sweep_with_a_twin(window, tmp_path, kind)
    third = page.finished[2]
    # The row's name finds no job any more, but a folder of that name is on disk.
    folder = _job_folder(window, page, jobs[third])
    # With its runs and results, so the project still saves.
    window._job_file_cleanup.delete_job_records(jobs[third].id)
    page.controller.refresh_view()
    assert page.controller.build_states()[third].job_id is None

    click_remove(page, third)

    assert answered_choices == []
    assert (folder / f"{jobs[third].label}.castep").exists()
    assert _listed(page) == list(page.finished[:2])
    assert window.statusBar().currentMessage() == WORDING[kind]["removed"]


@pytest.mark.parametrize("kind", SWEEPS)
def test_several_rows_known_by_name_are_named_in_the_scope_question_without_reconfirming(
    main_window, tmp_path, kind: str, confirmed_destructive_actions
) -> None:
    window = main_window
    page, jobs, _legacy, _other, twin = _legacy_sweep_with_a_twin(window, tmp_path, kind)
    view = page.view
    table = view._table
    rows = view._rows_for_keys(tuple(page.finished))
    assert window.show_page(f"convergence_{kind}")
    try:
        open_and_take_focus(window)
        select_table_rows(table, rows)
        seen = answer_next_message_box(click="All 3 selected rows")
        QTest.mouseClick(table.cellWidget(rows[0], view._REMOVE_COLUMN), Qt.MouseButton.LeftButton)
        assert pump_until(lambda: "informative" in seen)
        QApplication.processEvents()
    finally:
        window.hide()

    assert seen["informative"] == (
        "With 'All 3 selected rows', 3 jobs stay in the project, on the Job Dashboard.\n"
        "With 'This row only', 1 job stays in the project, on the Job Dashboard."
    )
    assert confirmed_destructive_actions == []
    assert {twin.id, *(job.id for job in jobs.values())} <= set(window._document.jobs)
    assert _listed(page) == []


def test_two_cutoffs_whose_names_find_one_job_count_it_once(
    main_window, tmp_path, confirmed_destructive_actions
) -> None:
    window = main_window
    page, jobs, legacy, _other, twin = _legacy_sweep_with_a_twin(window, tmp_path, "cutoff")
    first, second, third = page.finished
    legacy.parameters["job_labels"] = [twin.label, twin.label, jobs[third].label]
    page.controller.refresh_view()

    _press_delete_on(window, page, (first, second))

    assert confirmed_destructive_actions[-1]["detail"] == (
        "1 job stays in the project, on the Job Dashboard."
    )
    assert window.statusBar().currentMessage() == (
        "Removed 2 convergence cutoff entries; " + KEPT_BY_NAME.format(count="1 job")
    )


@pytest.mark.parametrize("kind", SWEEPS)
def test_remove_sweep_with_a_job_mapping_removes_a_job_a_legacy_sweep_finds_by_name(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str, confirmed_destructive_actions
) -> None:
    window = main_window
    page, jobs, legacy, other, twin = _legacy_sweep_with_a_twin(window, tmp_path, kind)
    index = page.controller.listed_sweeps().index(other)
    menu = page.view.sweep_tab_menu(index)
    (remove,) = [action for action in menu.actions() if action.text() == "Remove sweep"]

    remove.trigger()

    # A name is no claim: the sweep that binds the job removes it.
    assert confirmed_destructive_actions[-1]["detail"].startswith("It holds 1 job.")
    assert other.id not in window._document.calculations
    assert twin.id not in window._document.jobs
    assert all(job.id in window._document.jobs for job in jobs.values())
    assert page.controller.active_definition() is legacy


# -- A job another listed sweep also shows --------------------------------------------


def _sweep_sharing_a_job(
    window: MainWindow, tmp_path: Path, kind: str
) -> tuple[SweepPage, dict, Any, Any]:
    """A finished sweep on show whose first row's job a second listed sweep also binds.

    As a project an older build left can hold. Returns the page, the jobs of the
    sweep on show by value, its definition and the other sweep's.
    """

    page, jobs = _finished_page(window, tmp_path, kind)
    controller = page.controller
    first = page.finished[0]
    shown = controller.active_definition()
    controller.add_sweep("other", page.view.shown_rows_state())
    page.view.configure_requested.emit(page.view.build_config())
    other = controller.active_definition()
    other.parameters[controller.mapping_name] = {controller.mapping_key(first): str(jobs[first].id)}
    controller.show_sweep(shown.id)
    window._refresh_jobs_table()
    controller.refresh_view()
    assert controller.active_definition() is shown
    return page, jobs, shown, other


#: The status bar's note on jobs a removal leaves to another listed sweep.
KEPT_FOR_ANOTHER_SWEEP = "kept {count} another sweep also shows"


@pytest.mark.parametrize("kind", SWEEPS)
def test_removing_a_row_whose_job_another_sweep_shows_leaves_the_job_to_it(
    main_window, tmp_path, kind: str, answered_choices, confirmed_destructive_actions
) -> None:
    window = main_window
    page, jobs, shown, other = _sweep_sharing_a_job(window, tmp_path, kind)
    document = window._document
    controller = page.controller
    first, second, third = page.finished
    folder = _job_folder(window, page, jobs[first])

    click_remove(page, first)

    # The job, its records and its files stay with the other sweep; nothing is asked.
    assert jobs[first].id in document.jobs
    assert other.parameters[controller.mapping_name] == {
        controller.mapping_key(first): str(jobs[first].id)
    }
    assert (folder / f"{jobs[first].label}.castep").exists()
    assert answered_choices == []
    assert confirmed_destructive_actions[-1]["detail"] == (
        "1 job another sweep also shows stays in the project."
    )
    assert window.statusBar().currentMessage() == (
        f"{WORDING[kind]['removed']}; " + KEPT_FOR_ANOTHER_SWEEP.format(count="1 job")
    )
    # The row leaves the sweep on show, value and binding both.
    assert _listed(page) == [second, third]
    assert controller.mapping_key(first) not in shown.parameters[controller.mapping_name]
    assert [
        controller.key_codec.coerce(raw)
        for raw in shown.parameters["configuration"]["sweep_values"]
    ] == [second, third]
    # The other sweep still shows it.
    controller.show_sweep(other.id)
    assert controller.build_states()[first].job_id == jobs[first].id

    window._project_service.save_project(document)
    reopened = window._project_service.load_project(document.project_root)
    assert jobs[first].id in reopened.jobs
    assert reopened.calculations[other.id].parameters[controller.mapping_name] == {
        controller.mapping_key(first): str(jobs[first].id)
    }


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_running_job_another_sweep_shows_is_not_cancelled_when_its_row_goes(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str, confirmed_destructive_actions
) -> None:
    window = main_window
    page, jobs, _shown, _other = _sweep_sharing_a_job(window, tmp_path, kind)
    first = page.finished[0]
    cancelled = _run(window, page, jobs, (first,), monkeypatch)

    click_remove(page, first)

    assert confirmed_destructive_actions[-1]["detail"] == (
        "1 job another sweep also shows stays in the project."
    )
    assert cancelled == []
    assert jobs[first].status == JobStatus.ACTIVE
    assert jobs[first].id in window._document.jobs
    assert _listed(page) == list(page.finished[1:])


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_selection_removes_its_own_jobs_and_leaves_the_one_another_sweep_shows(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str, confirmed_destructive_actions
) -> None:
    window = main_window
    page, jobs, _shown, other = _sweep_sharing_a_job(window, tmp_path, kind)
    first, second, third = page.finished
    folders = {key: _job_folder(window, page, jobs[key]) for key in (first, second)}
    asked = _answer(monkeypatch, "delete")

    _press_delete_on(window, page, (first, second))

    assert confirmed_destructive_actions[-1]["detail"] == (
        f"1 {'cutoff' if kind == 'cutoff' else 'grid'} already has a submitted job. "
        "1 job another sweep also shows stays in the project."
    )
    # Only the row's own job's files are asked about.
    assert len(asked) == 1 and folders[second].name in str(asked[0]["text"])
    assert jobs[first].id in window._document.jobs
    assert (folders[first] / f"{jobs[first].label}.castep").exists()
    assert jobs[second].id not in window._document.jobs
    assert not folders[second].exists()
    assert _listed(page) == [third]
    assert jobs[first] in page.controller.sweep_jobs(other)
    assert window.statusBar().currentMessage() == (
        f"Removed 2 {WORDING[kind]['removed'].split(' ', 2)[2].replace('entry', 'entries')}; "
        + KEPT_FOR_ANOTHER_SWEEP.format(count="1 job")
        + "; deleted 1 folder"
    )


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_unretrieved_warning_names_the_job_being_removed_not_the_one_that_stays(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    window = main_window
    page, jobs, _shown, _other = _sweep_sharing_a_job(window, tmp_path, kind)
    first, second, _third = page.finished
    leave_output_on_cluster(jobs[second])
    page.controller.refresh_view()
    prompts: list[str] = []
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda _parent, _title, _text, detail="", *_a, **_k: prompts.append(detail) or False,
    )

    _press_delete_on(window, page, (first, second))

    assert prompts == [
        f"1 {WORDING[kind]['noun']} already has a submitted job. "
        "1 job another sweep also shows stays in the project. " + UNRETRIEVED
    ]
    assert _listed(page) == list(page.finished)


@pytest.mark.parametrize("kind", SWEEPS)
def test_rows_whose_job_another_sweep_shows_are_named_in_the_scope_question_without_reconfirming(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str, confirmed_destructive_actions
) -> None:
    window = main_window
    page, jobs, _shown, _other = _sweep_sharing_a_job(window, tmp_path, kind)
    view = page.view
    table = view._table
    rows = view._rows_for_keys(tuple(page.finished[:2]))
    _answer(monkeypatch, "delete")
    assert window.show_page(f"convergence_{kind}")
    try:
        open_and_take_focus(window)
        select_table_rows(table, rows)
        seen = answer_next_message_box(click="All 2 selected rows")
        QTest.mouseClick(table.cellWidget(rows[0], view._REMOVE_COLUMN), Qt.MouseButton.LeftButton)
        assert pump_until(lambda: "informative" in seen)
        QApplication.processEvents()
    finally:
        window.hide()

    assert seen["informative"] == (
        "With 'All 2 selected rows', 1 job another sweep also shows stays in the project.\n"
        "With 'This row only', 1 job another sweep also shows stays in the project."
    )
    assert confirmed_destructive_actions == []
    assert jobs[page.finished[0]].id in window._document.jobs
    assert _listed(page) == [page.finished[2]]


@pytest.mark.parametrize("kind", SWEEPS)
def test_scope_question_combines_cancelled_and_kept_jobs_without_reconfirming(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str, confirmed_destructive_actions
) -> None:
    window = main_window
    page, jobs, _shown, _other = _sweep_sharing_a_job(window, tmp_path, kind)
    first, second, third = page.finished
    cancelled = _run(window, page, jobs, (first, second), monkeypatch)
    view = page.view
    table = view._table
    rows = view._rows_for_keys((first, second))
    _answer(monkeypatch, "delete")
    assert window.show_page(f"convergence_{kind}")
    try:
        open_and_take_focus(window)
        select_table_rows(table, rows)
        seen = answer_next_message_box(click="All 2 selected rows")
        QTest.mouseClick(table.cellWidget(rows[0], view._REMOVE_COLUMN), Qt.MouseButton.LeftButton)
        assert pump_until(lambda: "informative" in seen)
        QApplication.processEvents()
    finally:
        window.hide()

    # The shared running row stays (not cancelled); the other running row is cancelled.
    assert seen["informative"] == (
        "With 'All 2 selected rows', 1 job is queued or running and will be cancelled. "
        "1 job another sweep also shows stays in the project.\n"
        "With 'This row only', 1 job another sweep also shows stays in the project."
    )
    assert confirmed_destructive_actions == []
    assert [job_id for job_id, _in_project, _folder in cancelled] == [jobs[second].id]
    assert jobs[first].id in window._document.jobs
    assert _listed(page) == [third]


#: The warning a removal gives for a job whose output may still be on its cluster.
UNRETRIEVED = (
    "The output of 1 job being removed may still be on SCARF and has not been retrieved. "
    "Removing does not retrieve it; use Check now or Refresh queue first to keep the result."
)


@pytest.mark.parametrize("kind", SWEEPS)
def test_removing_a_row_whose_output_was_not_retrieved_warns_in_its_confirmation(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    window = main_window
    page, jobs = _finished_page(window, tmp_path, kind)
    first, second, _third = page.finished
    leave_output_on_cluster(jobs[first])
    page.controller.refresh_view()
    prompts: list[str] = []
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda _parent, _title, _text, detail="", *_a, **_k: prompts.append(detail) or False,
    )

    click_remove(page, first)

    assert prompts == [f"1 {WORDING[kind]['noun']} already has a submitted job. " + UNRETRIEVED]

    # Over a selection, the scope question is the confirmation and says it for each choice.
    view = page.view
    table = view._table
    rows = view._rows_for_keys((first, second))
    assert window.show_page(f"convergence_{kind}")
    try:
        open_and_take_focus(window)
        select_table_rows(table, rows)
        seen = answer_next_message_box(click="Cancel")
        QTest.mouseClick(table.cellWidget(rows[0], view._REMOVE_COLUMN), Qt.MouseButton.LeftButton)
        assert pump_until(lambda: "informative" in seen)
        QApplication.processEvents()
    finally:
        window.hide()

    lowered = UNRETRIEVED[:1].lower() + UNRETRIEVED[1:]
    assert seen["informative"] == (
        f"With 'All 2 selected rows', {lowered}\nWith 'This row only', {lowered}"
    )
    assert jobs[first].id in window._document.jobs
    assert _listed(page) == list(page.finished)


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_job_only_an_unlisted_older_sweep_binds_still_goes_with_its_row(
    main_window, tmp_path, kind: str, confirmed_destructive_actions
) -> None:
    window = main_window
    page, jobs, _shown, other = _sweep_sharing_a_job(window, tmp_path, kind)
    first = page.finished[0]
    # The other sweep is an older configuration the page no longer lists.
    drop_convergence_sweep(window._document, page.controller.stage, other.id)
    page.controller.refresh_view()

    click_remove(page, first)

    assert "another sweep" not in confirmed_destructive_actions[-1]["detail"]
    assert jobs[first].id not in window._document.jobs
    assert window.statusBar().currentMessage() == WORDING[kind]["removed"]


@pytest.mark.parametrize("kind", SWEEPS)
def test_remove_sweep_says_a_job_another_sweep_shows_stays(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str, confirmed_destructive_actions
) -> None:
    window = main_window
    page, jobs, shown, other = _sweep_sharing_a_job(window, tmp_path, kind)
    _answer(monkeypatch, "delete_all")
    index = page.controller.listed_sweeps().index(shown)
    menu = page.view.sweep_tab_menu(index)
    (remove,) = [action for action in menu.actions() if action.text() == "Remove sweep"]

    remove.trigger()

    assert confirmed_destructive_actions[-1]["detail"] == (
        "It holds 3 jobs. 1 job another sweep also shows stays in the project."
    )
    assert shown.id not in window._document.calculations
    assert jobs[page.finished[0]].id in window._document.jobs
    assert window.statusBar().currentMessage() == (
        "Removed sweep 'sweep'; " + KEPT_FOR_ANOTHER_SWEEP.format(count="1 job")
    )


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_value_added_again_never_writes_into_the_folder_of_the_job_it_left(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """The job stays with the other listed sweep, whatever an unlisted older one binds."""

    window = main_window
    page, jobs, shown, other = _sweep_sharing_a_job(window, tmp_path, kind)
    controller = page.controller
    first = page.finished[0]
    # An older configuration the page no longer lists binds the job too.
    controller.add_sweep("older", page.view.shown_rows_state())
    page.view.configure_requested.emit(page.view.build_config())
    older = controller.active_definition()
    older.parameters[controller.mapping_name] = {controller.mapping_key(first): str(jobs[first].id)}
    drop_convergence_sweep(window._document, controller.stage, older.id)
    controller.show_sweep(shown.id)
    folder = _job_folder(window, page, jobs[first])
    click_remove(page, first)
    assert jobs[first].id in window._document.jobs

    monkeypatch.setattr(page.view, "prompt_new_key", lambda: first)
    page.view._add_button.click()
    (row,) = page.view._rows_for_keys((first,))
    page.view._table.clearSelection()
    page.view._table.selectRow(row)
    given: list[Job] = []
    monkeypatch.setattr(
        window._jobs,
        "submit_jobs_locally",
        lambda run, **kwargs: given.extend(run) or accept_submission(run, kwargs),
    )
    page.view._run_local_button.click()

    (new_job,) = given
    assert new_job.id != jobs[first].id
    assert new_job.label != jobs[first].label
    assert (folder / f"{jobs[first].label}.castep").read_text(encoding="utf-8") == "done"


@contextmanager
def _reopened_window(
    project_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[MainWindow]:
    """Open ``project_root`` in a fresh ``MainWindow`` backed by an isolated INI store."""

    settings_file = str(tmp_path / "reopened-settings.ini")
    monkeypatch.setattr(
        main_window_module,
        "application_settings",
        lambda: QSettings(settings_file, QSettings.Format.IniFormat),
    )
    reopened = MainWindow()
    try:
        assert reopened.open_project(project_root)
        yield reopened
    finally:
        reopened.close()


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_removed_value_added_back_stays_ready_after_cancelled_run_and_reopen(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Reopening a project never carries an older unlisted definition's job onto a removed value."""

    window = main_window
    page, jobs, shown, other = _sweep_sharing_a_job(window, tmp_path, kind)
    controller = page.controller
    first, second, third = page.finished
    document = window._document
    # An older definition no tab lists binds the same shared job in the same context.
    older = replace(
        shown,
        id=uuid4(),
        created_at=shown.created_at - timedelta(days=1),
        parameters=copy.deepcopy(shown.parameters),
    )
    document.calculations[older.id] = older
    _job_folder(window, page, jobs[first])

    # 1. Remove the row from the sweep on show: the shared job stays (the other tab shows it).
    click_remove(page, first)
    assert jobs[first].id in document.jobs

    # 2. Add the same value to the sweep again: the row reads ready.
    monkeypatch.setattr(page.view, "prompt_new_key", lambda: first)
    page.view._add_button.click()
    assert controller.build_states()[first].status == "ready"
    assert controller.build_states()[first].job_id is None

    # 3. Press Run and cancel the submission dialog (stores the sweep config with the re-added row).
    submitted = fake_local_submission(window, monkeypatch, accept=False)
    assert page.view.select_rows_for_keys((first,))
    page.view._run_local_button.click()
    assert submitted == []
    assert first in [
        controller.key_codec.coerce(raw)
        for raw in shown.parameters["configuration"]["sweep_values"]
    ]
    assert controller.mapping_key(first) not in shown.parameters[controller.mapping_name]

    # 4. Save, close and reopen the project: the re-added row stays ready, with no old job.
    window._save_project()
    with _reopened_window(document.project_root, tmp_path, monkeypatch) as reopened:
        reopened_page = sweep_page(reopened, kind)
        reopened_states = reopened_page.controller.build_states()
        assert reopened_states[first].status == "ready"
        assert reopened_states[first].job_id is None
        assert reopened_states[second].job_id == jobs[second].id
        assert reopened_states[third].job_id == jobs[third].id
        saved_shown = reopened._document.calculations[shown.id]
        assert (
            reopened_page.controller.mapping_key(first)
            not in saved_shown.parameters[reopened_page.controller.mapping_name]
        )
        # The other listed sweep still shows the shared job.
        reopened_page.controller.show_sweep(other.id)
        assert reopened_page.controller.build_states()[first].job_id == jobs[first].id


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_removed_value_added_back_never_picks_up_an_earlier_unlisted_job_on_reopen(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Even without a second tab, an unlisted older definition's own job is never carried over."""

    window = main_window
    page, jobs = _finished_page(window, tmp_path, kind)
    controller = page.controller
    first, second, third = page.finished
    document = window._document
    shown = controller.active_definition()
    earlier_job = window._project_service.add_job(
        document,
        label=f"{jobs[first].label}_earlier",
        workflow_stage=controller.stage,
        calc_type=controller.job_calc_type,
    )
    earlier_job.status = JobStatus.COMPLETED
    older = replace(
        shown,
        id=uuid4(),
        created_at=shown.created_at - timedelta(days=1),
        parameters=copy.deepcopy(shown.parameters),
    )
    older.parameters[controller.mapping_name][controller.mapping_key(first)] = str(earlier_job.id)
    document.calculations[older.id] = older

    click_remove(page, first)
    assert jobs[first].id not in document.jobs
    assert earlier_job.id in document.jobs

    monkeypatch.setattr(page.view, "prompt_new_key", lambda: first)
    page.view._add_button.click()
    submitted = fake_local_submission(window, monkeypatch, accept=False)
    assert page.view.select_rows_for_keys((first,))
    page.view._run_local_button.click()
    assert submitted == []

    window._save_project()
    with _reopened_window(document.project_root, tmp_path, monkeypatch) as reopened:
        reopened_page = sweep_page(reopened, kind)
        reopened_states = reopened_page.controller.build_states()
        assert reopened_states[first].status == "ready"
        assert reopened_states[first].job_id is None
        assert reopened_states[second].job_id == jobs[second].id
        assert reopened_states[third].job_id == jobs[third].id


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_removed_value_submitted_again_reopens_with_its_new_job(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Submitting a newly re-added value binds its own job and keeps it on reopen."""

    window = main_window
    page, jobs, shown, other = _sweep_sharing_a_job(window, tmp_path, kind)
    first = page.finished[0]
    document = window._document
    older = replace(
        shown,
        id=uuid4(),
        created_at=shown.created_at - timedelta(days=1),
        parameters=copy.deepcopy(shown.parameters),
    )
    document.calculations[older.id] = older
    _job_folder(window, page, jobs[first])

    click_remove(page, first)
    monkeypatch.setattr(page.view, "prompt_new_key", lambda: first)
    page.view._add_button.click()
    assert page.view.select_rows_for_keys((first,))
    given: list[Job] = []
    monkeypatch.setattr(
        window._jobs,
        "submit_jobs_locally",
        lambda run, **kwargs: given.extend(run) or accept_submission(run, kwargs),
    )
    page.view._run_local_button.click()
    (new_job,) = given
    assert new_job.id != jobs[first].id

    window._save_project()
    with _reopened_window(document.project_root, tmp_path, monkeypatch) as reopened:
        reopened_page = sweep_page(reopened, kind)
        assert reopened_page.controller.build_states()[first].job_id == new_job.id
        reopened_page.controller.show_sweep(other.id)
        assert reopened_page.controller.build_states()[first].job_id == jobs[first].id


# -- Several rows: every question first ---------------------------------------------


def _three_running_rows(window: MainWindow, tmp_path: Path, kind: str, monkeypatch):
    """Three running rows; the first has no job folder, the other two hold files."""

    page, jobs = _finished_page(window, tmp_path, kind)
    first, second, third = page.finished
    folders = {key: _job_folder(window, page, jobs[key]) for key in (second, third)}
    cancelled = _run(window, page, jobs, page.finished, monkeypatch)
    return page, jobs, folders, cancelled


@pytest.mark.parametrize("kind", SWEEPS)
def test_cancel_at_a_file_question_of_several_rows_changes_nothing(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    window = main_window
    page, jobs, folders, cancelled = _three_running_rows(window, tmp_path, kind, monkeypatch)
    asked = _answer(monkeypatch, "cancel")

    _press_delete_on(window, page, page.finished)

    assert len(asked) == 1
    assert str(asked[0]["detail"]).endswith(_several_rows_keep(kind))
    assert cancelled == []
    assert all(jobs[key].status == JobStatus.ACTIVE for key in page.finished)
    assert all(jobs[key].id in window._document.jobs for key in page.finished)
    assert all(folder.exists() for folder in folders.values())
    assert _listed(page) == list(page.finished)
    assert all(page.controller.build_states()[key].status == "running" for key in page.finished)


@pytest.mark.parametrize("kind", SWEEPS)
@pytest.mark.parametrize(("answer", "done"), [("archive_all", "archive"), ("delete_all", "delete")])
def test_an_all_answer_cancels_and_removes_every_row(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str, answer: str, done: str
) -> None:
    window = main_window
    page, jobs, folders, cancelled = _three_running_rows(window, tmp_path, kind, monkeypatch)
    asked = _answer(monkeypatch, answer)

    _press_delete_on(window, page, page.finished)

    assert len(asked) == 1
    assert sorted(job_id for job_id, _in_project, _folder in cancelled) == sorted(
        jobs[key].id for key in page.finished
    )
    _assert_done(window, {key: jobs[key] for key in folders}, folders, done)
    assert all(jobs[key].id not in window._document.jobs for key in page.finished)
    assert _listed(page) == []


@pytest.mark.parametrize("kind", SWEEPS)
def test_per_row_answers_are_applied_only_after_the_last_question(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    window = main_window
    page, jobs, folders, cancelled = _three_running_rows(window, tmp_path, kind, monkeypatch)
    _first, second, third = page.finished
    answers = iter(["delete", "archive"])
    # At each question: what had been cancelled, which jobs were gone, which folders.
    seen: list[tuple[int, int, int]] = []

    def _choose(_parent, title, text, choices, *, default, escape, **kwargs) -> str:
        seen.append(
            (
                len(cancelled),
                sum(jobs[key].id not in window._document.jobs for key in page.finished),
                sum(not folder.exists() for folder in folders.values()),
            )
        )
        return next(answers)

    monkeypatch.setattr(workflow_table_utils, "confirm_choice", _choose)

    _press_delete_on(window, page, page.finished)

    assert seen == [(0, 0, 0), (0, 0, 0)]
    assert len(cancelled) == 3
    assert not folders[second].exists()
    assert not (folders[second].parent / "removed_from_workflow" / folders[second].name).exists()
    assert (folders[third].parent / "removed_from_workflow" / folders[third].name).exists()
    assert all(jobs[key].id not in window._document.jobs for key in page.finished)
    assert _listed(page) == []


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="folder modes do not stop deletion here"
)
@pytest.mark.parametrize("kind", SWEEPS)
def test_a_folder_that_cannot_be_deleted_keeps_its_row_job_and_files(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    window = main_window
    page, jobs = _finished_page(window, tmp_path, kind)
    first, *rest = page.finished
    folder = _job_folder(window, page, jobs[first])
    definition = page.controller.active_definition()
    _answer(monkeypatch, "delete")
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "warning",
        lambda _parent, title, text, *args, **kwargs: warnings.append((title, text)),
    )
    monkeypatch.setattr(JobFileCleanup, "FILESYSTEM_RETRY_DELAYS", (0.0,))
    folder.chmod(0o555)
    try:
        click_remove(page, first)
        mode = stat.S_IMODE(folder.stat().st_mode)
    finally:
        folder.chmod(0o755)

    assert [title for title, _text in warnings] == ["File cleanup failed"]
    assert mode == 0o555
    assert (folder / f"{jobs[first].label}.castep").exists()
    assert jobs[first].id in window._document.jobs
    assert definition.parameters[page.controller.mapping_name][
        page.controller.mapping_key(first)
    ] == str(jobs[first].id)
    assert _listed(page) == list(page.finished)


@pytest.mark.parametrize("kind", SWEEPS)
@pytest.mark.parametrize("answer", ["cancel", "delete"])
def test_a_repeated_row_in_the_batch_goes_only_when_the_removal_does(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str, answer: str
) -> None:
    window = main_window
    page, jobs = _finished_page(window, tmp_path, kind)
    view = page.view
    first, second, _third = page.finished
    folder = _job_folder(window, page, jobs[second])
    # A row typed to the first finished value: a repeat, with no job of its own.
    monkeypatch.setattr(view, "prompt_new_key", lambda: page.extra)
    view._add_button.click()
    repeat_row = view._table.rowCount() - 1
    view._table.item(repeat_row, view._KEY_COLUMN).setText(view._CODEC.format(first))
    (second_row,) = view._rows_for_keys((second,))
    rows_before = view._table.rowCount()
    _answer(monkeypatch, answer)

    table = view._table
    assert window.show_page(f"convergence_{kind}")
    try:
        open_and_take_focus(window)
        table.setFocus()
        select_table_rows(table, (second_row, repeat_row))
        QTest.keyClick(table, Qt.Key.Key_Delete)
    finally:
        window.hide()

    if answer == "cancel":
        assert table.rowCount() == rows_before
        assert folder.exists()
        assert jobs[second].id in window._document.jobs
        return
    assert table.rowCount() == rows_before - 2
    assert _listed(page) == [first, page.finished[2]]
    assert jobs[second].id not in window._document.jobs


def _press_delete_on_rows(window: MainWindow, page: SweepPage, rows) -> None:
    """Select the table rows ``rows`` on the shown page and press Delete."""

    table = page.view._table
    assert window.show_page(f"convergence_{page.kind}")
    try:
        open_and_take_focus(window)
        table.setFocus()
        select_table_rows(table, tuple(rows))
        QTest.keyClick(table, Qt.Key.Key_Delete)
    finally:
        window.hide()


def _repeat_and_unreadable_rows(page: SweepPage, repeated: Any) -> tuple[int, int]:
    """Add a row repeating ``repeated`` and a row whose value cannot be read; return both rows."""

    view = page.view
    for text in (view._CODEC.format(repeated), "abc"):
        view._add_row()
        view._table.item(view._table.rowCount() - 1, view._KEY_COLUMN).setText(text)
    # Found once both are typed: a typed value moves its row into order.
    rows = range(view._table.rowCount())
    *_first, repeat_row = (row for row in rows if view._key_at_row(row, strict=False) == repeated)
    (unreadable_row,) = (row for row in rows if view._stored_key_at_row(row) is None)
    return repeat_row, unreadable_row


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_removal_with_a_repeated_and_an_unreadable_row_counts_every_row(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    window = main_window
    page, jobs = _finished_page(window, tmp_path, kind)
    first, second, third = page.finished
    folder = _job_folder(window, page, jobs[second])
    repeat_row, unreadable_row = _repeat_and_unreadable_rows(page, first)
    (second_row,) = page.view._rows_for_keys((second,))
    rows_before = page.view._table.rowCount()
    asked = _answer(monkeypatch, "delete")

    _press_delete_on_rows(window, page, (second_row, repeat_row, unreadable_row))

    wording = WORDING[kind]
    name = page.controller.key_codec.describe(second)
    # One question, about the one row with files, worded for the three rows going.
    assert [prompt["text"] for prompt in asked] == [
        f"{wording['noun'].capitalize()} {name} (1 of 3 being removed) "
        f"has associated files in {folder.name}."
    ]
    # One folder to ask about: no 'Delete all' or 'Move all'.
    assert [key for key, _label in asked[0]["choices"]] == ["delete", "archive", "cancel"]
    assert asked[0]["detail"] == (
        "Choose 'Delete files' to delete those files, 'Move files' to move them into a "
        f"separate 'removed_from_workflow' subfolder, {_several_rows_keep(kind)}"
    )
    assert page.view._table.rowCount() == rows_before - 3
    assert _listed(page) == [first, third]
    assert window.statusBar().currentMessage() == (
        f"Removed 3 {wording['entries']}; deleted 1 folder"
    )


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_repeated_and_an_unreadable_row_stay_removed_when_the_project_is_reopened(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    window = main_window
    page, jobs = _finished_page(window, tmp_path, kind)
    first, second, third = page.finished
    _job_folder(window, page, jobs[second])
    repeat_row, unreadable_row = _repeat_and_unreadable_rows(page, first)
    (second_row,) = page.view._rows_for_keys((second,))
    window._project_service.save_project(window._document)
    _answer(monkeypatch, "delete")

    _press_delete_on_rows(window, page, (second_row, repeat_row, unreadable_row))

    # Saved once all three rows had left the page: none comes back on reopening.
    reopened = window._project_service.load_project(window._document.project_root)
    form = reopened.ui_state[page.controller.form_state_key]
    codec = page.controller.key_codec
    assert [codec.coerce(raw) for raw in form[page.controller.keys_state_field]] == [first, third]
    assert form == to_jsonable(page.view.collect_state())


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_file_questions_name_every_button_and_say_which_row_of_how_many(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    window = main_window
    page, jobs = _finished_page(window, tmp_path, kind)
    first, _second, third = page.finished
    folders = {key: _job_folder(window, page, jobs[key]) for key in (first, third)}
    asked = _answer(monkeypatch, "delete")

    _press_delete_on(window, page, page.finished)

    wording = WORDING[kind]
    noun = wording["noun"]
    describe = page.controller.key_codec.describe
    # The second row has no files: no question, but it counts among the rows going.
    assert [prompt["text"] for prompt in asked] == [
        f"{noun.capitalize()} {describe(first)} (1 of 3 being removed) "
        f"has associated files in {folders[first].name}.",
        f"{noun.capitalize()} {describe(third)} (3 of 3 being removed) "
        f"has associated files in {folders[third].name}.",
    ]
    assert all(
        prompt["detail"]
        == (
            "Choose 'Delete files' to delete those files, 'Move files' to move them into a "
            "separate 'removed_from_workflow' subfolder, 'Delete all' or 'Move all' to do the "
            "same with these files and with all the files still to be asked about, "
            f"{_several_rows_keep(kind)}"
        )
        for prompt in asked
    )
    assert _listed(page) == []


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_file_question_for_one_row_names_its_buttons_and_no_position(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, jobs = _finished_page(main_window, tmp_path, kind)
    first = page.finished[0]
    folder = _job_folder(main_window, page, jobs[first])
    asked = _answer(monkeypatch, "cancel")

    click_remove(page, first)

    wording = WORDING[kind]
    assert [prompt["text"] for prompt in asked] == [wording["text"].format(folder=folder.name)]
    assert asked[0]["detail"] == (
        "Choose 'Delete files' to delete those files, 'Move files' to move them into a "
        f"separate 'removed_from_workflow' subfolder, {wording['keep']}"
    )


# -- A row whose files cannot be updated ----------------------------------------------


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="folder modes do not stop deletion here"
)
@pytest.mark.parametrize("kind", SWEEPS)
@pytest.mark.parametrize(
    "answer",
    [
        "delete",
        pytest.param(
            "archive",
            marks=pytest.mark.skipif(
                not sys.platform.startswith("linux"),
                reason="a read-only folder may still be moved here",
            ),
        ),
    ],
)
def test_a_running_row_whose_folder_cannot_be_updated_keeps_its_job_running(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str, answer: str
) -> None:
    window = main_window
    page, jobs = _finished_page(window, tmp_path, kind)
    first = page.finished[0]
    job = jobs[first]
    folder = _job_folder(window, page, job)
    cancelled = _run(window, page, jobs, [first], monkeypatch)
    _answer(monkeypatch, answer)
    warnings = record_warnings(monkeypatch)
    monkeypatch.setattr(JobFileCleanup, "FILESYSTEM_RETRY_DELAYS", (0.0,))
    folder.chmod(0o555)
    try:
        click_remove(page, first)
    finally:
        folder.chmod(0o755)

    # The files were checked before the job was cancelled: it was not.
    assert cancelled == []
    assert warnings == [
        (
            "File cleanup failed",
            f"Could not update files for {WORDING[kind]['noun']} "
            f"{page.controller.key_codec.describe(first)}:\npermission denied",
        )
    ]
    assert job.status == JobStatus.ACTIVE
    assert job.id in window._document.jobs
    assert (folder / f"{job.label}.castep").exists()
    assert _listed(page) == list(page.finished)
    assert page.controller.build_states()[first].status == "running"


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_row_whose_files_fail_after_its_job_was_cancelled_shows_the_job_cancelled(
    main_window, tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    # A failure no check can foresee (a file another program holds): the job was
    # cancelled first, and the row that stays says so.
    window = main_window
    page, jobs = _finished_page(window, tmp_path, kind)
    first = page.finished[0]
    job = jobs[first]
    folder = _job_folder(window, page, job)
    cancelled = _run(window, page, jobs, [first], monkeypatch)
    _answer(monkeypatch, "delete")
    warnings = record_warnings(monkeypatch)

    def _held(_path: Path) -> None:
        raise OSError("busy")

    monkeypatch.setattr(window._job_file_cleanup, "delete_path", _held)

    click_remove(page, first)

    assert [job_id for job_id, _in_project, _folder in cancelled] == [job.id]
    assert [title for title, _text in warnings] == ["File cleanup failed"]
    assert job.id in window._document.jobs
    assert folder.exists()
    assert _listed(page) == list(page.finished)
    assert page.controller.build_states()[first].status == "cancelled"
