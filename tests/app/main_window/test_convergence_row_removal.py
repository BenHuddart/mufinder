"""Removing a sweep row removes its job, the same way on both convergence pages.

Each test runs a sweep through :func:`tests.support.convergence_sweeps.finish_sweep`
in a ``MainWindow`` and removes a row with its ``x``, so the removal goes
through the page and the window's wiring. A finished row's job leaves the
project; when the job's folder holds files the user is asked what to do with
them. A queued or running job is cancelled only once every question has been
answered and the removal is going ahead.
"""

from __future__ import annotations

import copy
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
import pytest

from mufinder.app import workflow_table_utils
from mufinder.app.main_window import MainWindow
from mufinder.app.workflow_table_utils import confirm_choice as _real_confirm_choice
from mufinder.domain.enums import JobStatus
from mufinder.domain.models import Job

from tests.support.convergence_sweeps import SweepPage, click_remove, finish_sweep, sweep_page
from tests.support.jobs import set_job_state
from tests.support.main_window import open_project_with_host
from tests.support.qt import answer_next_message_box, open_and_take_focus, select_table_rows

SWEEPS = ("cutoff", "kpoint")

#: What the file question and the status bar say on each page.
WORDING = {
    "cutoff": {
        "title": "Remove cutoff with files",
        "text": "Cutoff 300 eV has associated files in {folder}.",
        "keep": "or Cancel to keep the cutoff entry.",
        "removed": "Removed 1 convergence cutoff entry",
    },
    "kpoint": {
        "title": "Remove grid with files",
        "text": "Grid 2 x 2 x 2 has associated files in {folder}.",
        "keep": "or Cancel to keep the grid entry.",
        "removed": "Removed 1 k-point grid entry",
    },
}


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
    verb = "archived" if answer == "archive" else "deleted"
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

    def _cancel(to_cancel) -> None:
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
