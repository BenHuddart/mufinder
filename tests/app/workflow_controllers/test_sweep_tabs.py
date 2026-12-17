"""Sweeps as tabs the user adds, on both convergence pages.

Each test opens a project in a ``MainWindow`` and works the page as the user
would: ``New Sweep…`` at the right of the tab bar, a tab's right-click menu
(``Rename…``, ``Remove Sweep``), the tab bar itself, and the page's controls,
which act on the sweep on show. Dialogs are answered by replacing
``SweepNameDialog.exec``; the confirmation is the autouse
``confirm_destructive`` stub, or one that declines.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractItemView, QApplication, QDialog, QLabel, QMessageBox

from mufinder.app import workflow_table_utils
from mufinder.app.convergence_examiner import ConvergenceExaminerDialog
from mufinder.app.convergence_types import sweep_point_params
import mufinder.app.main_window as main_window_module
from mufinder.app.main_window import MainWindow
import mufinder.app.sweep_convergence_widget as sweep_widget_module
from mufinder.app.sweep_convergence_widget import SweepNameDialog
from mufinder.app.workflow_config_codecs import deserialize_convergence_config
from mufinder.app.workflow_dialogs import RowParameterResult
from mufinder.domain.enums import JobStatus
from mufinder.domain.models import Job
from mufinder.persistence.codec import to_jsonable
from mufinder.services.convergence_defaults import convergence_overview_snapshots
from mufinder.services.convergence_sweeps import convergence_sweep_ids

from tests.support.controllers import (
    RecordingBackend,
    accept_submission,
    start_again_by_reset,
)
from tests.support.convergence_sweeps import (
    SweepPage,
    change_host,
    finish_sweep,
    save_supercell,
    sweep_page,
)
from tests.support.dashboard import job_row, open_context_menu, run_button
from tests.support.jobs import leave_output_on_cluster, set_job_state
from tests.support.main_window import open_project_with_host
from tests.support.row_menu import install_fake_menu, open_row_menu, trigger

_REAL_CONFIRM = workflow_table_utils.confirm_destructive

SWEEPS = ("cutoff", "kpoint")


def _answer_dialog(
    monkeypatch: pytest.MonkeyPatch,
    *names: str,
    copies: bool = True,
    cell: object = ...,
    seen: list[SweepNameDialog] | None = None,
) -> None:
    """Answer the next sweep-name dialogs by typing ``names`` in turn and pressing accept.

    ``cell``, a saved supercell id or ``None`` for the unit cell, is chosen as
    the new sweep's cell; left out, the dialog's own choice stays. A refused
    name leaves the dialog open, so the next name is typed into the same
    dialog; the dialog is cancelled when the names run out.
    """

    def _exec(dialog: SweepNameDialog) -> int:
        if seen is not None:
            seen.append(dialog)
        if dialog._copy is not None and not copies:
            dialog.findChildren(type(dialog._copy))[1].setChecked(True)
        if cell is not ...:
            assert dialog._cell is not None
            dialog._cell.setCurrentIndex(
                next(
                    index
                    for index in range(dialog._cell.count())
                    if (dialog._cell.itemData(index) or None) == cell
                )
            )
        for name in names:
            dialog._name.setText(name)
            dialog._accept_button.click()
            if dialog.result() == QDialog.DialogCode.Accepted:
                return int(QDialog.DialogCode.Accepted)
        return int(QDialog.DialogCode.Rejected)

    monkeypatch.setattr(SweepNameDialog, "exec", _exec)


def _new_sweep(
    page: SweepPage, monkeypatch, name: str, *, copies: bool = True, cell: object = ...
) -> None:
    _answer_dialog(monkeypatch, name, copies=copies, cell=cell)
    page.view._new_sweep_button.click()


def _menu_action(page: SweepPage, index: int, text: str):
    menu = page.view.sweep_tab_menu(index)
    (action,) = [action for action in menu.actions() if action.text() == text]
    return action


def _tab_names(page: SweepPage) -> list[str]:
    tabs = page.view._sweep_tabs
    return [tabs.tabText(index) for index in range(tabs.count())]


def _keys(page: SweepPage) -> list[Any]:
    view = page.view
    return [view._stored_key_at_row(row) for row in range(view._table.rowCount())]


def _show_tab(page: SweepPage, index: int) -> None:
    page.view._sweep_tabs.setCurrentIndex(index)


def _two_sweeps(
    window: MainWindow, tmp_path, kind: str, monkeypatch
) -> tuple[SweepPage, dict[Any, Job]]:
    """A finished sweep ``sweep`` and a copy of it, ``Sweep 2``, with no job, on show."""

    open_project_with_host(window, tmp_path)
    page = sweep_page(window, kind)
    jobs = finish_sweep(window, page)
    _new_sweep(page, monkeypatch, "Sweep 2")
    return page, jobs


# -- A page with one sweep ----------------------------------------------------------


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_new_project_shows_one_tab_sweep_1(main_window, tmp_path, kind: str) -> None:
    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, kind)

    assert _tab_names(page) == ["Sweep 1"]
    assert not _menu_action(page, 0, "Remove sweep").isEnabled()
    assert "last sweep" in _menu_action(page, 0, "Remove sweep").toolTip()
    assert _menu_action(page, 0, "Rename…").isEnabled()


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_sweep_that_ran_shows_one_tab_named_after_it(main_window, tmp_path, kind: str) -> None:
    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, kind)
    finish_sweep(main_window, page)

    assert _tab_names(page) == ["sweep"]
    assert convergence_sweep_ids(main_window._document, page.controller.stage) == [
        page.controller.active_definition().id
    ]


# -- New Sweep… ------------------------------------------------------------------------


@pytest.mark.parametrize("kind", SWEEPS)
def test_new_sweep_copies_the_shown_sweeps_values_and_row_parameters_but_no_results(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, kind)
    jobs = finish_sweep(main_window, page)
    view = page.view
    configured = page.finished[1]
    view._set_parameter_values(
        configured, {**view._effective_params_for_key(configured), "max_scf_cycles": 77}, set()
    )
    first = page.controller.active_definition()
    seen: list[SweepNameDialog] = []
    _answer_dialog(monkeypatch, "Sweep 2", seen=seen)

    view._new_sweep_button.click()

    (dialog,) = seen
    assert dialog._name.text() == "Sweep 2"
    assert dialog.copies()
    assert _tab_names(page) == ["sweep", "Sweep 2"]
    assert view._sweep_tabs.currentIndex() == 1
    second = page.controller.active_definition()
    assert second is not first
    assert second.parameters["configuration"]["name_prefix"] == "Sweep 2"
    assert _keys(page) == list(page.finished)
    states = page.controller.build_states()
    assert all(states[key].status == "ready" and states[key].job_id is None for key in _keys(page))
    assert view._parameter_values[configured]["max_scf_cycles"] == 77
    assert [view._table.item(row, view._STATUS_COLUMN).text() for row in range(3)] == ["ready"] * 3
    assert not view._examine_button.isEnabled()
    # The first sweep keeps its rows and results.
    _show_tab(page, 0)
    assert page.controller.active_definition() is first
    assert page.controller.build_states()[page.finished[0]].job_id == jobs[page.finished[0]].id
    assert view._examine_button.isEnabled()


@pytest.mark.parametrize("kind", SWEEPS)
def test_new_sweep_can_start_empty(main_window, tmp_path, monkeypatch, kind: str) -> None:
    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, kind)
    finish_sweep(main_window, page)

    _new_sweep(page, monkeypatch, "Empty", copies=False)

    assert _tab_names(page) == ["sweep", "Empty"]
    assert page.view._table.rowCount() == 0
    assert not page.view._run_local_button.isEnabled()


@pytest.mark.parametrize("kind", SWEEPS)
def test_new_sweep_on_a_page_with_no_stored_sweep_stores_both(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, kind)
    page.view._add_row(page.finished[0])

    _new_sweep(page, monkeypatch, "Second")

    assert _tab_names(page) == ["Sweep 1", "Second"]
    assert len(convergence_sweep_ids(main_window._document, page.controller.stage)) == 2
    _show_tab(page, 0)
    assert _keys(page) == [page.finished[0]]


@pytest.mark.parametrize("kind", SWEEPS)
def test_new_sweep_refuses_a_taken_name_and_stays_open(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, kind)
    finish_sweep(main_window, page)
    seen: list[SweepNameDialog] = []
    problems: list[str] = []

    def _exec(dialog: SweepNameDialog) -> int:
        seen.append(dialog)
        for name in ("SWEEP", "  ", "!!", "Other"):
            dialog._name.setText(name)
            dialog._accept_button.click()
            problems.append(dialog.problem_text())
        return dialog.result()

    monkeypatch.setattr(SweepNameDialog, "exec", _exec)

    page.view._new_sweep_button.click()

    assert problems == [
        "Another sweep on this page is called 'sweep'.",
        "Type a name for the sweep.",
        "A sweep's name needs a letter from A to Z or a digit from 0 to 9, since its jobs are named after it.",
        "",
    ]
    assert _tab_names(page) == ["sweep", "Other"]


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_name_giving_the_same_job_names_is_refused(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    seen: list[SweepNameDialog] = []
    _answer_dialog(monkeypatch, "sweep_2", seen=seen)

    page.view._new_sweep_button.click()

    assert "'Sweep 2'" in seen[0].problem_text()
    assert _tab_names(page) == ["sweep", "Sweep 2"]


# -- Rename… ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", SWEEPS)
def test_rename_names_an_unrun_sweep_and_its_new_jobs(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    _answer_dialog(monkeypatch, "Renamed")

    _menu_action(page, 1, "Rename…").trigger()

    assert _tab_names(page) == ["sweep", "Renamed"]
    second = page.controller.active_definition()
    assert second.parameters["configuration"]["name_prefix"] == "Renamed"
    state = page.controller.build_states()[page.finished[0]]
    assert state.job_label == page.controller.job_name("Renamed", page.finished[0])
    assert page.view._table.accessibleName().startswith("Renamed ")


@pytest.mark.parametrize("kind", SWEEPS)
def test_rename_is_offered_until_a_row_has_a_job(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)

    rename = _menu_action(page, 0, "Rename…")
    assert not rename.isEnabled()
    assert "keeps its name" in rename.toolTip()
    assert _menu_action(page, 1, "Rename…").isEnabled()

    # A job just defined counts.
    monkeypatch.setattr(
        main_window._jobs,
        "submit_jobs_locally",
        lambda run, **kwargs: accept_submission(run, kwargs),
    )
    monkeypatch.setattr(QMessageBox, "information", lambda *_args: None)
    page.view._table.selectRow(0)
    page.view._run_local_button.click()
    assert page.controller.sweep_jobs(page.controller.active_definition())
    assert not _menu_action(page, 1, "Rename…").isEnabled()

    # The controller refuses as well, whatever asks it.
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, title, text: warnings.append(title))
    first = page.controller.listed_sweeps()[0]
    page.controller.rename_sweep(first.id, "Other")
    assert first.parameters["configuration"]["name_prefix"] == "sweep"
    assert warnings == ["Sweep not renamed"]


@pytest.mark.parametrize("kind", SWEEPS)
def test_renaming_the_unstored_sweep_names_its_first_run(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, kind)
    page.view._add_row(page.finished[0])
    _answer_dialog(monkeypatch, "Mine")

    _menu_action(page, 0, "Rename…").trigger()
    page.view.configure_requested.emit(page.view.build_config())

    assert _tab_names(page) == ["Mine"]
    definition = page.controller.active_definition()
    assert definition.parameters["configuration"]["name_prefix"] == "Mine"


# -- Remove Sweep ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "stranded", "detail"),
    [
        *((kind, 0, "It holds 3 jobs.") for kind in SWEEPS),
        (
            "cutoff",
            1,
            "It holds 3 jobs. The output of 1 job being removed may still be on SCARF and has not "
            "been retrieved. Removing does not retrieve it; use Check now or Refresh queue "
            "first to keep the result.",
        ),
        (
            "kpoint",
            2,
            "It holds 3 jobs. The output of 2 jobs being removed may still be on SCARF and has not "
            "been retrieved. Removing does not retrieve it; use Check now or Refresh queue "
            "first to keep the results.",
        ),
    ],
)
def test_remove_sweep_declined_keeps_everything(
    main_window, tmp_path, monkeypatch, kind: str, stranded: int, detail: str
) -> None:
    page, jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    # A check changes the jobs just before the question; the page has not redrawn yet.
    for job in list(jobs.values())[:stranded]:
        leave_output_on_cluster(job)
    prompts: list[tuple[str, str, str, str]] = []

    def _decline(_parent, title, text, detail="", accept_label="Remove", *args, **kwargs):
        prompts.append((title, text, detail, accept_label))
        return False

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _decline)

    _menu_action(page, 0, "Remove sweep").trigger()

    assert prompts == [("Remove sweep", "Remove sweep 'sweep'?", detail, "Remove sweep")]
    assert _tab_names(page) == ["sweep", "Sweep 2"]
    assert all(job.id in main_window._document.jobs for job in jobs.values())


@pytest.mark.parametrize("kind", SWEEPS)
def test_remove_sweep_asks_with_cancel_as_the_default(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    """The real confirmation, from the tab menu: its default and Escape button is Cancel."""

    page, jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _REAL_CONFIRM)
    boxes: list[tuple[str, str]] = []

    def _exec(box: QMessageBox) -> int:
        boxes.append((box.defaultButton().text(), box.escapeButton().text()))
        box.defaultButton().click()
        return 0

    monkeypatch.setattr(QMessageBox, "exec", _exec)

    _menu_action(page, 0, "Remove sweep").trigger()

    assert boxes == [("Cancel", "Cancel")]
    assert _tab_names(page) == ["sweep", "Sweep 2"]
    assert all(job.id in main_window._document.jobs for job in jobs.values())


@pytest.mark.parametrize("kind", SWEEPS)
def test_remove_sweep_removes_its_jobs_and_files_and_cancels_running_ones(
    main_window, tmp_path, monkeypatch, kind: str, confirmed_destructive_actions
) -> None:
    window = main_window
    page, jobs = _two_sweeps(window, tmp_path, kind, monkeypatch)
    running = jobs[page.finished[0]]
    running.status = JobStatus.ACTIVE
    window._refresh_jobs_table()
    output = window._document.project_root / "files" / page.controller.output_folder
    for job in jobs.values():
        (output / job.label).mkdir(parents=True, exist_ok=True)
        (output / job.label / f"{job.label}.castep").write_text("x", encoding="utf-8")
    cancelled: list[list[Job]] = []
    # The cancel is confirmed at once, so the job's record goes with its sweep.
    monkeypatch.setattr(
        window._jobs,
        "cancel_jobs",
        lambda batch, **_kw: cancelled.append([set_job_state(job, "cancelled") for job in batch]),
    )
    asked: list[dict] = []
    monkeypatch.setattr(
        window._jobs,
        "prompt_job_file_disposition",
        lambda **kwargs: asked.append(kwargs) or "delete_all",
    )
    first = page.controller.listed_sweeps()[0]

    _menu_action(page, 0, "Remove sweep").trigger()

    (prompt,) = confirmed_destructive_actions
    assert prompt["detail"] == (
        "It holds 3 jobs. 1 job is queued or running and will be cancelled."
    )
    assert asked and asked[0]["include_apply_all"]
    assert [job.id for batch in cancelled for job in batch] == [running.id]
    assert first.id not in window._document.calculations
    assert not any(job.id in window._document.jobs for job in jobs.values())
    assert not any((output / job.label).exists() for job in jobs.values())
    assert _tab_names(page) == ["Sweep 2"]
    assert page.controller.active_definition().parameters["configuration"]["name_prefix"] == (
        "Sweep 2"
    )


@pytest.mark.parametrize("kind", SWEEPS)
def test_cancel_at_a_later_file_question_keeps_the_whole_sweep(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    window = main_window
    page, jobs = _two_sweeps(window, tmp_path, kind, monkeypatch)
    output = window._document.project_root / "files" / page.controller.output_folder
    for job in jobs.values():
        (output / job.label).mkdir(parents=True, exist_ok=True)
        (output / job.label / f"{job.label}.castep").write_text("x", encoding="utf-8")
    answers = iter(["delete", None])
    monkeypatch.setattr(window._jobs, "prompt_job_file_disposition", lambda **kwargs: next(answers))
    first = page.controller.listed_sweeps()[0]
    status = window.statusBar().currentMessage()

    _menu_action(page, 0, "Remove sweep").trigger()

    # Every question is asked before anything changes: Cancel at the second keeps all.
    assert first.id in window._document.calculations
    assert _tab_names(page) == ["sweep", "Sweep 2"]
    assert all(jobs[key].id in window._document.jobs for key in page.finished)
    assert all((output / job.label / f"{job.label}.castep").exists() for job in jobs.values())
    assert window.statusBar().currentMessage() == status
    _show_tab(page, 0)
    assert _keys(page) == list(page.finished)


@pytest.mark.parametrize("kind", SWEEPS)
def test_remove_sweep_saves_the_project_so_reopening_shows_it_gone(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    window = main_window
    page, jobs = _two_sweeps(window, tmp_path, kind, monkeypatch)
    document = window._document
    service = window._project_service
    first, second = page.controller.listed_sweeps()
    service.save_project(document)

    _menu_action(page, 0, "Remove sweep").trigger()

    # Reopened from disk with no save of its own: the removal saved the project.
    reopened = service.load_project(document.project_root)
    assert first.id not in reopened.calculations
    assert convergence_sweep_ids(reopened, page.controller.stage) == [second.id]
    assert not any(job.id in reopened.jobs for job in jobs.values())
    form = reopened.ui_state[page.controller.form_state_key]
    assert list(form["sweep_forms"]) == [str(second.id)]
    assert window.statusBar().currentMessage() == "Removed sweep 'sweep'"


@pytest.mark.parametrize("kind", SWEEPS)
def test_removing_an_empty_sweep_saves_the_project(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    window = main_window
    page, _jobs = _two_sweeps(window, tmp_path, kind, monkeypatch)
    _new_sweep(page, monkeypatch, "Empty", copies=False)
    document = window._document
    service = window._project_service
    empty = page.controller.listed_sweeps()[2]
    service.save_project(document)
    assert empty.id in service.load_project(document.project_root).calculations

    _menu_action(page, 2, "Remove sweep").trigger()

    reopened = service.load_project(document.project_root)
    assert empty.id not in reopened.calculations
    assert window.statusBar().currentMessage() == "Removed sweep 'Empty'"


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_remove_sweep_whose_save_fails_says_so_in_its_status(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    window = main_window
    page, jobs = _two_sweeps(window, tmp_path, kind, monkeypatch)
    window._project_service.save_project(window._document)
    output = window._document.project_root / "files" / page.controller.output_folder
    job = jobs[page.finished[0]]
    (output / job.label).mkdir(parents=True, exist_ok=True)
    (output / job.label / f"{job.label}.castep").write_text("x", encoding="utf-8")
    monkeypatch.setattr(window._jobs, "prompt_job_file_disposition", lambda **_kwargs: "delete")
    first = page.controller.listed_sweeps()[0]

    def fail_to_save(_document) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(window._project_service, "save_project", fail_to_save)

    _menu_action(page, 0, "Remove sweep").trigger()

    # The sweep went, but the project on disk still holds it: the status bar says so.
    assert first.id not in window._document.calculations
    assert not (output / job.label).exists()
    assert _tab_names(page) == ["Sweep 2"]
    assert window.statusBar().currentMessage() == (
        "Removed sweep 'sweep'; autosave failed; deleted 1 folder"
    )


@pytest.mark.parametrize("kind", SWEEPS)
def test_removing_a_sweep_whose_job_cancel_is_declined_says_the_job_stays_active(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    # Issue 382: Remove sweep goes whatever Cancel's reconnect question is answered;
    # the question says so, and the status says the job was left active.
    window = main_window
    page, jobs = _two_sweeps(window, tmp_path, kind, monkeypatch)
    window._jobs.check_timer.stop()
    job = jobs[page.finished[0]]
    set_job_state(job, "running")
    job.execution_target = "SCARF"
    job.remote_job_id = "4242"
    window._refresh_jobs_table()
    offered: list[str] = []

    def choose(_parent, title, *_args, default, detail="", **_kwargs):
        if title == "Cluster not connected":
            offered.append(detail)
            return "keep"
        return default

    monkeypatch.setattr(workflow_table_utils, "confirm_choice", choose)

    _menu_action(page, 0, "Remove sweep").trigger()

    assert len(offered) == 1
    assert offered[0].endswith(
        "\n\nThe row is removed whichever you choose. If you don't cancel, the job stays "
        "active in the Job Dashboard."
    )
    assert _tab_names(page) == ["Sweep 2"]
    assert job.status == JobStatus.ACTIVE and job.id in window._document.jobs
    assert (
        window.statusBar()
        .currentMessage()
        .startswith("Removed sweep 'sweep'; left 1 job active in the Job Dashboard")
    )


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_sweep_removal_the_closing_window_stops_at_its_cancel_changes_nothing(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    # The window closes while Remove sweep's cancel reconnects: the sweep, its job
    # record and its folder stay, and nothing is saved.
    window = main_window
    page, jobs = _two_sweeps(window, tmp_path, kind, monkeypatch)
    window._jobs.check_timer.stop()
    job = jobs[page.finished[0]]
    set_job_state(job, "running")
    job.execution_target = "SCARF"
    job.remote_job_id = "4242"
    window._refresh_jobs_table()
    window._project_service.save_project(window._document)
    folder = window._document.project_root / "files" / page.controller.output_folder / job.label
    folder.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(window._jobs, "prompt_job_file_disposition", lambda **_kwargs: "delete")
    monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_k: "reconnect")

    def reconnect(target):
        # As closing the window does: the connection is closed under the connect.
        monkeypatch.setattr(window._cluster_runner, "_closing", True)
        return target, None

    monkeypatch.setattr(window._jobs, "_reconnect_to_cluster", reconnect)
    saved: list[object] = []
    monkeypatch.setattr(window._project_service, "save_project", saved.append)
    first = page.controller.listed_sweeps()[0]

    _menu_action(page, 0, "Remove sweep").trigger()

    assert first.id in window._document.calculations
    assert _tab_names(page) == ["sweep", "Sweep 2"]
    assert window._document.jobs.get(job.id) is job and job.status == JobStatus.ACTIVE
    assert folder.is_dir()
    assert saved == []


@pytest.mark.parametrize("kind", SWEEPS)
def test_delete_and_backspace_do_not_remove_a_sweep(
    main_window, tmp_path, monkeypatch, kind: str, confirmed_destructive_actions
) -> None:
    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    page.view._table.clearSelection()
    page.view._sweep_tabs.tabBar().setFocus()

    page.view._delete_shortcut.activated.emit()
    page.view._backspace_shortcut.activated.emit()

    assert _tab_names(page) == ["sweep", "Sweep 2"]
    assert confirmed_destructive_actions == []


# -- The controls act on the sweep on show ----------------------------------------------


@pytest.mark.parametrize("kind", SWEEPS)
def test_run_configure_remove_and_examine_act_on_the_shown_sweep_only(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    window = main_window
    page, jobs = _two_sweeps(window, tmp_path, kind, monkeypatch)
    controller, view = page.controller, page.view
    first, second = controller.listed_sweeps()
    key = page.finished[2]

    # Configuring a row of the second sweep changes only its rows.
    _show_tab(page, 0)
    before = {name: dict(values) for name, values in view._parameter_values.items()}
    _show_tab(page, 1)
    view._set_parameter_values(
        key, {**view._effective_params_for_key(key), "max_scf_cycles": 55}, set()
    )
    _show_tab(page, 0)
    assert view._parameter_values == before
    _show_tab(page, 1)
    assert view._parameter_values[key]["max_scf_cycles"] == 55

    # Run All on the second sweep runs its rows, named after it.
    started: list[Job] = []
    monkeypatch.setattr(
        window._jobs,
        "submit_jobs_locally",
        lambda run, **kwargs: (started.extend(run), accept_submission(run, kwargs)),
    )
    monkeypatch.setattr(QMessageBox, "information", lambda *_args: None)
    view._table.clearSelection()
    view._run_local_button.click()
    assert sorted(job.label for job in started) == sorted(
        controller.job_name("Sweep 2", key) for key in page.finished
    )
    assert len(controller.sweep_jobs(second)) == 3
    assert [job.id for job in controller.sweep_jobs(first)] == [
        jobs[key].id for key in page.finished
    ]

    # Removing a row on the first sweep leaves the second's.
    _show_tab(page, 0)
    getattr(view, page.remove_signal).emit([key], 0)
    assert key not in _keys(page)
    assert jobs[key].id not in window._document.jobs
    _show_tab(page, 1)
    assert key in _keys(page)
    assert controller.build_states()[key].job_id is not None


@pytest.mark.parametrize("kind", SWEEPS)
def test_examine_opens_on_the_shown_sweep(main_window, tmp_path, monkeypatch, kind: str) -> None:
    page, jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    examined: list[dict] = []

    def _examiner(points, **kwargs):
        examined.append(points)
        return {}

    # Sweep 2 has no result: Examine waits.
    assert not page.view._examine_button.isEnabled()
    _show_tab(page, 0)
    assert page.view._examine_button.isEnabled()
    monkeypatch.setattr(
        page.controller, "_deps", replace(page.controller._deps, run_examiner=_examiner)
    )

    page.view._examine_button.click()

    (points,) = examined
    assert {state.job_id for state in points.values()} == {job.id for job in jobs.values()}


# -- Remembered with the project ------------------------------------------------------


def _reopen(window: MainWindow) -> None:
    document = window._document
    window._project_service.save_project(document)
    window._document = window._project_service.load_project(document.project_root)
    window._refresh_ui_after_project_change()


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_shown_tab_and_each_sweeps_rows_survive_save_and_reload(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    page.view._add_row(page.extra)
    _new_sweep(page, monkeypatch, "Third", copies=False)
    page.view._add_row(page.another)
    _show_tab(page, 1)

    _reopen(main_window)
    page = sweep_page(main_window, kind)

    assert _tab_names(page) == ["sweep", "Sweep 2", "Third"]
    assert page.view._sweep_tabs.currentIndex() == 1
    assert page.controller.active_definition().parameters["configuration"]["name_prefix"] == (
        "Sweep 2"
    )
    assert _keys(page) == [*page.finished, page.extra]
    _show_tab(page, 2)
    assert _keys(page) == [page.another]
    _show_tab(page, 0)
    assert _keys(page) == list(page.finished)
    states = page.controller.build_states()
    assert [states[key].job_id for key in page.finished] == [jobs[key].id for key in page.finished]


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_project_saved_with_one_sweeps_form_state_opens_each_sweep_with_its_rows(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    """A form state with no ``sweep_forms``: the shown sweep takes its rows, another its values."""

    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    page.view.configure_requested.emit(page.view.build_config())
    document = main_window._document
    form = document.ui_state[page.controller.form_state_key]
    form.pop("sweep_forms")
    form[page.controller.keys_state_field] = [
        page.view._CODEC.to_state(key) for key in page.finished[:1]
    ]
    form["name_prefix"] = "ignored"

    _reopen(main_window)
    page = sweep_page(main_window, kind)

    assert _tab_names(page) == ["sweep", "Sweep 2"]
    assert _keys(page) == [page.finished[0]]
    _show_tab(page, 0)
    assert _keys(page) == list(page.finished)


# -- Names for screen readers and the dashboard -----------------------------------------


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_tab_bar_the_new_sweep_button_and_each_table_are_named(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    view = page.view
    noun = view._TABLE_NOUN

    assert view._sweep_tabs.tabBar().accessibleName() == view._SWEEP_GROUP_TITLE
    assert view._new_sweep_button.accessibleName() or view._new_sweep_button.text() == (
        "New sweep…"
    )
    tables = [view._sweep_tabs.widget(index) for index in range(view._sweep_tabs.count())]
    assert [table.accessibleName() for table in tables] == [f"sweep {noun}", f"Sweep 2 {noun}"]


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_dashboard_opens_a_job_on_its_sweeps_tab(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    job = jobs[page.finished[1]]

    main_window._on_open_in_stage_from_dashboard([job.id])

    assert page.view._sweep_tabs.currentIndex() == 0
    assert page.view._selected_keys() == (page.finished[1],)


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_dashboards_resubmit_button_follows_the_sweep_on_show(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    """Issue 80: the row button follows the menu's rule and reason as the tab changes.

    Resubmit runs the job's row on the sweep on show, so a failed job of a
    sweep not on show has none: its button is greyed with the menu's reason.
    """

    window = main_window
    page, jobs = _two_sweeps(window, tmp_path, kind, monkeypatch)
    failed = jobs[page.finished[0]]
    set_job_state(failed, "failed")
    _show_tab(page, 0)
    window._refresh_jobs_table()
    button = run_button(window, job_row(window, failed.id))
    reason = NO_ROW_REASON
    assert (button.text(), button.isEnabled(), button.toolTip()) == ("Resubmit…", True, "")

    _show_tab(page, 1)

    assert (button.text(), button.isEnabled(), button.toolTip()) == ("Resubmit…", False, reason)
    action = open_context_menu(window, monkeypatch, job_row(window, failed.id)).action("Resubmit…")
    assert (action.enabled, action.tooltip) == (False, reason)

    _show_tab(page, 0)

    assert (button.isEnabled(), button.toolTip()) == (True, "")


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_dashboards_resubmit_button_follows_a_new_and_a_removed_sweep(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    """New Sweep… and Remove Sweep change the sweep on show without a tab click."""

    window = main_window
    page, jobs = _two_sweeps(window, tmp_path, kind, monkeypatch)
    failed = jobs[page.finished[0]]
    set_job_state(failed, "failed")
    _show_tab(page, 0)
    window._refresh_jobs_table()
    button = run_button(window, job_row(window, failed.id))
    assert button.isEnabled()

    _new_sweep(page, monkeypatch, "Sweep 3")

    assert _tab_names(page)[page.view._sweep_tabs.currentIndex()] == "Sweep 3"
    assert (button.isEnabled(), button.toolTip()) == (False, NO_ROW_REASON)

    # Sweep 2 goes first, so removing Sweep 3, on show, brings the job's sweep on show.
    _menu_action(page, 1, "Remove sweep").trigger()
    assert (button.isEnabled(), button.toolTip()) == (False, NO_ROW_REASON)
    _menu_action(page, 1, "Remove sweep").trigger()

    assert len(_tab_names(page)) == 1
    assert (button.isEnabled(), button.toolTip()) == (True, "")


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_dashboards_resubmit_button_follows_a_project_opened_over_another(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    """The page shows the last project's rows until the new one's are restored."""

    window = main_window
    open_project_with_host(window, tmp_path / "second")
    page = sweep_page(window, kind)
    failed = finish_sweep(window, page, keys=(page.extra,))[page.extra]
    set_job_state(failed, "failed")
    second = window._document
    window._project_service.save_project(second)
    open_project_with_host(window, tmp_path / "first")
    finish_sweep(window, page)
    window._project_service.save_project(window._document)

    assert window.open_project(second.project_root)

    button = run_button(window, job_row(window, failed.id))
    assert (button.text(), button.isEnabled(), button.toolTip()) == ("Resubmit…", True, "")
    action = open_context_menu(window, monkeypatch, job_row(window, failed.id)).action("Resubmit…")
    assert (action.enabled, action.tooltip) == (True, "")


#: Why the dashboard's Resubmit… does not apply to a job of a sweep not on show.
NO_ROW_REASON = "The selected job is imported or has no workflow row on show."


#: What Run says, and the page's warning line shows, for a sweep whose cell has gone.
CELL_GONE = "simulation cell is not available on this host structure"
CELL_GONE_TITLE = "Simulation cell not available"


def _refusals(window: MainWindow, monkeypatch) -> tuple[RecordingBackend, list[tuple[str, str]]]:
    """Record what reaches the local backend and every warning box, answering each at once."""

    backend = RecordingBackend()
    monkeypatch.setattr(window._jobs, "submit_jobs_locally", backend)
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, text, *_a, **_k: warnings.append((title, text)),
    )
    return backend, warnings


def _sweep_whose_host_changed(
    window: MainWindow, tmp_path, kind: str
) -> tuple[SweepPage, dict[Any, Job], dict[str, Any]]:
    """A finished sweep whose first row failed, after a change of host; and how it was saved."""

    open_project_with_host(window, tmp_path)
    page = sweep_page(window, kind)
    jobs = finish_sweep(window, page)
    set_job_state(jobs[page.finished[0]], "failed")
    page.controller.refresh_view()
    saved = to_jsonable(page.controller.active_definition())
    change_host(window)
    page.controller.refresh_view()
    return page, jobs, saved


def _assert_refused(
    window: MainWindow,
    page: SweepPage,
    backend: RecordingBackend,
    warnings: list[tuple[str, str]],
    saved: dict[str, Any],
    calculations: int,
) -> None:
    assert backend.calls == []
    ((title, text),) = warnings
    assert title == CELL_GONE_TITLE
    assert CELL_GONE in text and "'New sweep…'" in text and "current cell" in text
    assert _tab_names(page) == ["sweep"]
    assert len(window._document.calculations) == calculations
    assert to_jsonable(page.controller.active_definition()) == saved


@pytest.mark.parametrize("kind", SWEEPS)
def test_run_refuses_a_sweep_whose_cell_is_gone_after_a_host_change(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    window = main_window
    page, _jobs, saved = _sweep_whose_host_changed(window, tmp_path, kind)
    calculations = len(window._document.calculations)
    backend, warnings = _refusals(window, monkeypatch)

    page.view._table.selectAll()
    page.view._run_local_button.click()

    _assert_refused(window, page, backend, warnings, saved, calculations)
    assert [state.job_id for state in page.controller.build_states().values()] == [
        job.id for job in _jobs.values()
    ]


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_row_menus_run_refuses_a_sweep_whose_cell_is_gone(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    window = main_window
    page, _jobs, saved = _sweep_whose_host_changed(window, tmp_path, kind)
    calculations = len(window._document.calculations)
    backend, warnings = _refusals(window, monkeypatch)
    install_fake_menu(monkeypatch)

    menu = open_row_menu(page.view._table, row=0)
    action = menu.action("Run local")
    assert action is not None and action.enabled
    action.triggered.emit()

    _assert_refused(window, page, backend, warnings, saved, calculations)


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_dashboards_resubmit_refuses_a_sweep_whose_cell_is_gone(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    window = main_window
    page, jobs, saved = _sweep_whose_host_changed(window, tmp_path, kind)
    failed = jobs[page.finished[0]]
    failed.execution_target = "local"
    calculations = len(window._document.calculations)
    backend, warnings = _refusals(window, monkeypatch)
    monkeypatch.setattr(window._jobs, "_castep_executable_ready", lambda: True)
    assert window._jobs.can_resubmit(failed)
    window._refresh_jobs_table()

    # The dashboard's row menu Resubmit…
    window._job_dashboard.run_menu_action("resubmit", [failed.id])

    _assert_refused(window, page, backend, warnings, saved, calculations)
    assert failed.status == JobStatus.ENDED


@pytest.mark.parametrize("kind", SWEEPS)
def test_run_refuses_a_sweep_whose_saved_supercell_no_longer_resolves(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    window = main_window
    open_project_with_host(window, tmp_path)
    page = sweep_page(window, kind)
    asset = save_supercell(window, page)
    window._refresh_all_supercell_options()
    page.controller.select_simulation_cell(str(asset.id))
    jobs = finish_sweep(window, page)
    set_job_state(jobs[page.finished[0]], "failed")
    saved = to_jsonable(page.controller.active_definition())
    # The supercell belongs to the old host from now on.
    change_host(window)
    page.controller.refresh_view()
    calculations = len(window._document.calculations)
    backend, warnings = _refusals(window, monkeypatch)

    page.view._table.selectAll()
    page.view._run_local_button.click()

    _assert_refused(window, page, backend, warnings, saved, calculations)
    assert _cell_of(page.controller.active_definition()) == ([asset.id], "saved_supercell")


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_saved_supercell_whose_recorded_source_differs_still_runs(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    """The cell is the input structure and the mode; the source workflow is provenance."""

    window = main_window
    open_project_with_host(window, tmp_path)
    page = sweep_page(window, kind)
    asset = save_supercell(window, page)
    window._refresh_all_supercell_options()
    page.controller.select_simulation_cell(str(asset.id))
    jobs = finish_sweep(window, page)
    set_job_state(jobs[page.finished[0]], "failed")
    # As when the supercell's source was deleted, or a project saved without the field.
    page.controller.active_definition().parameters["supercell_source_workflow"] = None
    page.controller.refresh_view()
    assert page.view._simulation_cell_warning.isHidden()
    backend, warnings = _refusals(window, monkeypatch)
    monkeypatch.setattr(
        window._jobs, "prepare_jobs_for_resubmission", start_again_by_reset(window._project_service)
    )

    (row,) = page.view._rows_for_keys((page.finished[0],))
    page.view._table.selectRow(row)
    page.view._run_local_button.click()

    assert warnings == []
    assert backend.calls


def _legacy_sweep_after_a_host_change(window: MainWindow, tmp_path, kind: str):
    """A finished sweep saved in the old form: no job mapping, its jobs found by name."""

    open_project_with_host(window, tmp_path)
    page = sweep_page(window, kind)
    jobs = finish_sweep(window, page)
    legacy = page.controller.active_definition()
    del legacy.parameters[page.controller.mapping_name]
    legacy.parameters["job_labels"] = [jobs[key].label for key in page.finished]
    page.controller.refresh_view()
    return page, jobs, legacy


@pytest.mark.parametrize("kind", SWEEPS)
def test_an_old_form_sweep_whose_cell_is_gone_is_refused_like_any_sweep(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    """Ben, 2026-11-30: the same warning line, tooltip and refusal as a mapped sweep."""

    window = main_window
    page, jobs, legacy = _legacy_sweep_after_a_host_change(window, tmp_path, kind)
    assert page.controller.cell_locked()
    saved = to_jsonable(legacy)
    change_host(window)
    page.controller.refresh_view()
    view = page.view
    calculations = len(window._document.calculations)

    assert CELL_GONE in view._simulation_cell_warning.text()
    assert not view._simulation_cell_warning.isHidden()
    assert CELL_GONE in view._simulation_cell_combo.toolTip()

    backend, warnings = _refusals(window, monkeypatch)
    # Every listed value has completed, so a new one gives Run a row to refuse.
    monkeypatch.setattr(view, "prompt_new_key", lambda: page.extra)
    view._add_button.click()
    view._table.selectAll()
    assert view._run_local_button.isEnabled()
    view._run_local_button.click()
    install_fake_menu(monkeypatch)
    view._table.clearSelection()
    menu = open_row_menu(view._table, row=view._table.rowCount() - 1)
    trigger(menu, "Run local")

    assert backend.calls == []
    assert [title for title, _text in warnings] == [CELL_GONE_TITLE, CELL_GONE_TITLE]
    assert _tab_names(page) == ["sweep"]
    assert len(window._document.calculations) == calculations
    assert page.controller.active_definition() is legacy
    assert to_jsonable(legacy) == saved
    assert all(job.id in window._document.jobs for job in jobs.values())


@pytest.mark.parametrize("kind", SWEEPS)
def test_an_old_form_sweep_on_its_own_cell_still_starts_a_new_sweep(
    main_window, tmp_path, kind: str
) -> None:
    """The issue 29 decision: a Run never updates such a sweep in place."""

    page, _jobs, legacy = _legacy_sweep_after_a_host_change(main_window, tmp_path, kind)
    assert page.view._simulation_cell_warning.isHidden()

    page.view.configure_requested.emit(page.view.build_config())

    second = page.controller.active_definition()
    assert second is not legacy
    assert second.input_structure_ids == legacy.input_structure_ids


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_jobless_old_form_sweep_is_not_refused_after_a_host_change(
    main_window, tmp_path, kind: str
) -> None:
    page, jobs, legacy = _legacy_sweep_after_a_host_change(main_window, tmp_path, kind)
    for job in jobs.values():
        del main_window._document.jobs[job.id]
    page.controller.refresh_view()
    assert not page.controller.cell_locked()
    host = change_host(main_window)
    page.controller.refresh_view()

    assert page.view._simulation_cell_warning.isHidden()
    page.view.configure_requested.emit(page.view.build_config())

    assert page.controller.active_definition().input_structure_ids == [host.id]
    assert page.controller.pre_submit_check(list(page.finished))


def test_a_new_sweep_started_from_an_old_form_sweep_elsewhere_takes_the_current_defaults(
    main_window, tmp_path
) -> None:
    """Its finished rows keep what they ran with; the new sweep starts from today's defaults.

    On the same cell but another output folder, so the old sweep's context differs.
    """

    window = main_window
    page, _jobs, legacy = _legacy_sweep_after_a_host_change(window, tmp_path, "kpoint")
    legacy.parameters["output_directory"] = "files/older_kpoint_sweeps"
    window._document.project.recommended_cutoff_energy = 777.0
    window._refresh_convergence_project_defaults()
    page.controller.refresh_view()

    page.view.configure_requested.emit(page.view.build_config())

    second = page.controller.active_definition()
    assert second is not legacy
    config = deserialize_convergence_config(second.parameters["configuration"])
    for key in page.finished:
        assert float(sweep_point_params(config, key)["cut_off_energy"].value) == 777.0


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_dashboards_resubmit_refuses_a_job_found_by_name_whose_cell_is_gone(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    """Resubmit runs the existing sweep's row, with no new sweep in between."""

    window = main_window
    page, jobs, legacy = _legacy_sweep_after_a_host_change(window, tmp_path, kind)
    failed = jobs[page.finished[0]]
    set_job_state(failed, "failed")
    failed.execution_target = "local"
    change_host(window)
    page.controller.refresh_view()
    backend, warnings = _refusals(window, monkeypatch)
    monkeypatch.setattr(window._jobs, "_castep_executable_ready", lambda: True)
    window._refresh_jobs_table()
    assert window._jobs.can_resubmit(failed)

    window._job_dashboard.run_menu_action("resubmit", [failed.id])

    assert backend.calls == []
    assert [title for title, _text in warnings] == [CELL_GONE_TITLE]
    assert page.controller.active_definition() is legacy


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_locked_sweep_whose_cell_is_gone_says_so_under_the_selector(
    main_window, tmp_path, kind: str
) -> None:
    window = main_window
    page, _jobs, _saved = _sweep_whose_host_changed(window, tmp_path, kind)
    view = page.view
    warning = view._simulation_cell_warning

    assert not warning.isHidden()
    assert CELL_GONE in warning.text() and "'New sweep…'" in warning.text()
    combo = view._simulation_cell_combo
    assert not combo.isEnabled()
    assert CELL_GONE in combo.toolTip()
    assert "Using single unit cell" not in combo.toolTip()

    # A sweep on the current cell shows no warning: a new sweep, then the first again.
    page.controller.add_sweep("Sweep 2", {})
    assert warning.isHidden()
    _show_tab(page, 0)
    assert not warning.isHidden()


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_locked_sweep_whose_supercell_is_gone_says_its_cell_is_gone(
    main_window, tmp_path, kind: str
) -> None:
    window = main_window
    open_project_with_host(window, tmp_path)
    page = sweep_page(window, kind)
    asset = save_supercell(window, page)
    window._refresh_all_supercell_options()
    page.controller.select_simulation_cell(str(asset.id))
    finish_sweep(window, page)
    change_host(window)
    page.controller.refresh_view()

    text = page.view._simulation_cell_warning.text()
    assert CELL_GONE in text
    assert "Using single unit cell" not in text


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_jobless_sweep_runs_on_the_new_hosts_cell_after_a_host_change(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    window = main_window
    page, _jobs = _two_sweeps(window, tmp_path, kind, monkeypatch)
    second = page.controller.active_definition()
    host = change_host(window)
    page.controller.refresh_view()
    assert page.view._simulation_cell_warning.isHidden()
    backend, warnings = _refusals(window, monkeypatch)

    page.view._table.selectAll()
    page.view._run_local_button.click()

    assert warnings == []
    assert backend.calls
    assert page.controller.active_definition() is second
    assert second.input_structure_ids == [host.id]
    assert _tab_names(page) == ["sweep", "Sweep 2"]


# -- The simulation cell belongs to the sweep --------------------------------------


def _cell_shown(page: SweepPage) -> str | None:
    """The id of the saved supercell the page's selector shows, ``None`` for the unit cell."""

    data = page.view._simulation_cell_combo.currentData()
    return str(data) if data else None


def _cell_of(definition) -> tuple[list[Any], str]:
    return list(definition.input_structure_ids), definition.parameters["simulation_cell_mode"]


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_selector_shows_the_cell_of_the_sweep_on_show(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    asset = save_supercell(main_window, page)
    main_window._refresh_all_supercell_options()

    page.controller.select_simulation_cell(str(asset.id))

    second = page.controller.active_definition()
    assert _cell_of(second) == ([asset.id], "saved_supercell")
    assert _cell_shown(page) == str(asset.id)
    _show_tab(page, 0)
    assert _cell_shown(page) is None
    _show_tab(page, 1)
    assert _cell_shown(page) == str(asset.id)
    _reopen(main_window)
    page = sweep_page(main_window, kind)
    assert _cell_shown(page) == str(asset.id)
    _show_tab(page, 0)
    assert _cell_shown(page) is None


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_selector_is_enabled_until_a_row_of_the_sweep_has_a_job(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    combo = page.view._simulation_cell_combo
    manage = page.view._simulation_cell_create_button

    assert combo.isEnabled()
    assert "keeps its simulation cell" not in combo.toolTip()
    _show_tab(page, 0)
    assert not combo.isEnabled()
    assert "A sweep keeps its simulation cell once one of its rows has a job." in combo.toolTip()
    assert "New sweep…" in combo.toolTip()
    assert manage.isEnabled()
    _show_tab(page, 1)
    assert combo.isEnabled()


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_defined_job_locks_the_cell(main_window, tmp_path, kind: str, monkeypatch) -> None:
    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, kind)
    page.view.set_form_state(
        {
            "name_prefix": "sweep",
            page.controller.keys_state_field: [page.view._CODEC.to_state(page.finished[0])],
        }
    )
    monkeypatch.setattr(
        main_window._jobs,
        "submit_jobs_locally",
        lambda run, **kwargs: accept_submission(run, kwargs),
    )
    monkeypatch.setattr(QMessageBox, "information", lambda *_args: None)
    assert page.view._simulation_cell_combo.isEnabled()

    page.view._run_local_button.click()

    assert page.controller.sweep_jobs(page.controller.active_definition())
    assert not page.view._simulation_cell_combo.isEnabled()


@pytest.mark.parametrize("kind", SWEEPS)
def test_choosing_a_cell_for_a_sweep_with_a_job_changes_nothing(
    main_window, tmp_path, kind: str
) -> None:
    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, kind)
    jobs = finish_sweep(main_window, page)
    asset = save_supercell(main_window, page)
    sweep = page.controller.active_definition()
    host_id = main_window._document.project.host_structure_id

    page.controller.select_simulation_cell(str(asset.id))
    page.view.configure_requested.emit(page.view.build_config())

    assert page.controller.active_definition() is sweep
    assert _cell_of(sweep) == ([host_id], "unit_cell")
    assert _cell_shown(page) is None
    assert [page.controller.build_states()[key].job_id for key in page.finished] == [
        jobs[key].id for key in page.finished
    ]


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_sweep_with_a_job_opens_the_supercell_editor_to_manage_only(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, kind)
    asked: list[bool] = []
    monkeypatch.setattr(
        main_window,
        "_edit_supercell",
        lambda stage, *, select_mode=True, **kwargs: asked.append(select_mode),
    )

    page.view._simulation_cell_create_button.click()
    finish_sweep(main_window, page)
    page.view._simulation_cell_create_button.click()

    assert asked == [True, False]


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_new_sweep_on_another_cell_keeps_the_first_sweeps_results(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    asset = save_supercell(main_window, page)
    first, second = (
        main_window._document.calculations[sweep_id]
        for sweep_id in convergence_sweep_ids(main_window._document, page.controller.stage)
    )

    page.controller.select_simulation_cell(str(asset.id))

    assert _cell_of(second) == ([asset.id], "saved_supercell")
    assert _cell_of(first)[1] == "unit_cell"
    # The copied rows stay listed on the sweep's new cell.
    assert _keys(page) == list(page.finished)
    _show_tab(page, 0)
    assert [page.controller.build_states()[key].job_id for key in page.finished] == [
        jobs[key].id for key in page.finished
    ]
    assert {state.status for state in page.controller.build_states().values()} == {"completed"}


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_refused_cell_choice_puts_the_selector_back(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, kind)
    asset = save_supercell(main_window, page)
    main_window._refresh_all_supercell_options()
    combo = page.view._simulation_cell_combo
    index = combo.findData(str(asset.id))
    # The cell goes before it is chosen, as when another window removed it.
    main_window._document.structures.pop(asset.id)
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda _parent, title, _text: warnings.append(title)
    )

    combo.setCurrentIndex(index)

    assert warnings == ["Simulation cell unavailable"]
    assert _cell_shown(page) is None


@pytest.mark.parametrize("kind", SWEEPS)
def test_new_sweep_offers_the_pages_cells_on_the_shown_sweeps_cell(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, kind)
    asset = save_supercell(main_window, page)
    main_window._refresh_all_supercell_options()
    page.controller.select_simulation_cell(str(asset.id))
    seen: list[SweepNameDialog] = []
    _answer_dialog(monkeypatch, "Sweep 2", seen=seen)

    page.view._new_sweep_button.click()

    (dialog,) = seen
    assert dialog._cell is not None
    assert dialog._cell.accessibleName() == "Simulation cell"
    assert [dialog._cell.itemText(index) for index in range(dialog._cell.count())] == [
        "Single unit cell",
        asset.label,
    ]
    assert dialog.cell() == str(asset.id)
    first, second = page.controller.listed_sweeps()
    assert _cell_of(first) == _cell_of(second) == ([asset.id], "saved_supercell")


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_new_sweep_on_another_cell_copies_the_rows_and_keeps_the_first_sweeps_results(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, kind)
    jobs = finish_sweep(main_window, page)
    view = page.view
    configured = page.finished[1]
    view._set_parameter_values(
        configured, {**view._effective_params_for_key(configured), "max_scf_cycles": 77}, set()
    )
    asset = save_supercell(main_window, page)
    main_window._refresh_all_supercell_options()
    first = page.controller.active_definition()
    before = _cell_of(first)

    _new_sweep(page, monkeypatch, "On the supercell", cell=str(asset.id))

    second = page.controller.active_definition()
    assert second is not first
    assert _cell_of(second) == ([asset.id], "saved_supercell")
    assert _cell_of(first) == before
    assert _cell_shown(page) == str(asset.id)
    assert view._simulation_cell_combo.isEnabled()
    assert _keys(page) == list(page.finished)
    assert view._parameter_values[configured]["max_scf_cycles"] == 77
    assert {state.status for state in page.controller.build_states().values()} == {"ready"}
    _show_tab(page, 0)
    assert _cell_shown(page) is None
    assert [page.controller.build_states()[key].job_id for key in page.finished] == [
        jobs[key].id for key in page.finished
    ]


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_new_sweep_on_another_cell_from_an_unstored_page_stores_both_on_their_cells(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    _service, _document, host = open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, kind)
    asset = save_supercell(main_window, page)
    main_window._refresh_all_supercell_options()

    _new_sweep(page, monkeypatch, "Sweep 2", cell=str(asset.id))

    first, second = page.controller.listed_sweeps()
    assert _cell_of(first) == ([host.id], "unit_cell")
    assert _cell_of(second) == ([asset.id], "saved_supercell")
    assert _tab_names(page) == ["Sweep 1", "Sweep 2"]


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_new_sweep_on_a_cell_that_is_gone_is_refused(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, kind)
    finish_sweep(main_window, page)
    asset = save_supercell(main_window, page)
    main_window._refresh_all_supercell_options()
    # The cell goes while the dialog is open, as when another window removed it.
    main_window._document.structures.pop(asset.id)
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda _parent, title, _text: warnings.append(title)
    )

    page.controller.add_sweep("Sweep 2", {}, str(asset.id))

    assert warnings == ["Simulation cell unavailable"]
    assert len(page.controller.listed_sweeps()) == 1
    assert _cell_shown(page) is None


# -- Review regressions -------------------------------------------------------------


@pytest.mark.parametrize("kind", SWEEPS)
def test_choosing_the_unit_cell_says_so_on_the_status_bar(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    asset = save_supercell(main_window, page)
    main_window._refresh_all_supercell_options()
    combo = page.view._simulation_cell_combo
    combo.setCurrentIndex(combo.findData(str(asset.id)))
    assert asset.label in main_window.statusBar().currentMessage()

    combo.setCurrentIndex(0)

    name = page.controller.simulation_cell_name
    assert main_window.statusBar().currentMessage() == (
        f"Selected {name} simulation cell 'Single unit cell'"
    )


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_lock_tooltip_names_new_sweep_in_quotes_one_sentence_a_line(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    asset = save_supercell(main_window, page)
    main_window._refresh_all_supercell_options()
    _new_sweep(page, monkeypatch, "On supercell", cell=str(asset.id))
    finish_sweep(main_window, page, keys=page.finished[:1], name_prefix="On supercell")

    lines = page.view._simulation_cell_combo.toolTip().split("\n")

    assert lines == [
        f"Using saved supercell: {asset.label}.",
        "A sweep keeps its simulation cell once one of its rows has a job.",
        "Use 'New sweep…' for another cell.",
    ]


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_jobless_sweeps_supercell_survives_a_reopen_after_it_fell_back(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    asset = save_supercell(main_window, page)
    main_window._refresh_all_supercell_options()
    page.controller.select_simulation_cell(str(asset.id))
    # The supercell belongs to the old host now; the page falls back to the unit cell.
    change_host(main_window)
    page.controller.refresh_view()

    _reopen(main_window)
    page = sweep_page(main_window, kind)

    assert _cell_of(page.controller.active_definition()) == ([asset.id], "saved_supercell")
    assert not page.view._simulation_cell_warning.isHidden()


@pytest.mark.parametrize("kind", SWEEPS)
def test_add_sweep_without_a_cell_uses_the_cell_on_show(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    asset = save_supercell(main_window, page)
    main_window._refresh_all_supercell_options()
    page.controller.select_simulation_cell(str(asset.id))

    page.controller.add_sweep("Third", {})

    assert _cell_of(page.controller.active_definition()) == ([asset.id], "saved_supercell")


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_failed_save_after_a_cell_change_stays_on_the_status_bar(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    asset = save_supercell(main_window, page)
    main_window._refresh_all_supercell_options()

    def _fail(_document):
        raise OSError("disk full")

    monkeypatch.setattr(main_window._project_service, "save_project", _fail)
    monkeypatch.setattr(QMessageBox, "warning", lambda *_args: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda *_args: None)

    page.controller.select_simulation_cell(str(asset.id))

    assert "autosave failed" in main_window.statusBar().currentMessage()


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_fallback_warning_stays_with_the_sweep_whose_supercell_fell_back(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    asset = save_supercell(main_window, page)
    main_window._refresh_all_supercell_options()
    page.controller.select_simulation_cell(str(asset.id))
    warning = page.view._simulation_cell_warning
    # The supercell belongs to the old host from now on.
    change_host(main_window)
    page.controller.refresh_view()
    assert not warning.isHidden()
    fallback = warning.text()
    assert CELL_GONE not in fallback

    _show_tab(page, 0)

    # The first sweep holds jobs on the old host's cell: its line says that cell is gone.
    assert CELL_GONE in warning.text()
    _show_tab(page, 1)
    assert warning.text() == fallback
    assert not warning.isHidden()


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_cell_chosen_but_not_run_in_an_older_build_moves_the_jobless_sweep_on_open(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    """An older build kept the page's cell apart from the sweep's until Run."""

    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    asset = save_supercell(main_window, page)
    document = main_window._document
    first, second = page.controller.listed_sweeps()
    document.ui_state["workflow_supercells"][page.controller.stage.value] = {
        "mode": "saved_supercell",
        "structure_id": str(asset.id),
    }

    _reopen(main_window)
    page = sweep_page(main_window, kind)

    first, second = page.controller.listed_sweeps()
    assert _cell_of(second) == ([asset.id], "saved_supercell")
    assert _cell_shown(page) == str(asset.id)
    _show_tab(page, 0)
    assert _cell_of(first)[1] == "unit_cell"


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_sweep_on_show_with_jobs_keeps_its_cell_on_open_whatever_the_page_saved(
    main_window, tmp_path, kind: str
) -> None:
    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, kind)
    finish_sweep(main_window, page)
    asset = save_supercell(main_window, page)
    document = main_window._document
    document.ui_state["workflow_supercells"][page.controller.stage.value] = {
        "mode": "saved_supercell",
        "structure_id": str(asset.id),
    }

    _reopen(main_window)
    page = sweep_page(main_window, kind)

    assert _cell_of(page.controller.active_definition())[1] == "unit_cell"
    assert _cell_shown(page) is None


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_cell_change_is_saved_with_the_project_at_once(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    asset = save_supercell(main_window, page)
    main_window._refresh_all_supercell_options()
    second = page.controller.active_definition()

    page.controller.select_simulation_cell(str(asset.id))

    on_disk = main_window._project_service.load_project(main_window._document.project_root)
    assert on_disk.calculations[second.id].input_structure_ids == [asset.id]


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_job_on_a_value_edited_away_still_refuses_run_after_a_host_change(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, kind)
    finish_sweep(main_window, page, keys=page.finished[:1])
    first = page.controller.active_definition()
    # An earlier build let the value be edited away after its job ran; the job stays bound.
    first.parameters["configuration"]["sweep_values"] = []
    first.parameters["configuration"]["overrides"] = []
    assert page.controller.cell_locked()
    page.view.set_form_state(
        {
            "name_prefix": "sweep",
            page.controller.keys_state_field: [page.view._CODEC.to_state(page.extra)],
        }
    )
    host = change_host(main_window)
    page.controller.refresh_view()
    backend, warnings = _refusals(main_window, monkeypatch)

    page.view._table.selectAll()
    page.view._run_local_button.click()

    assert backend.calls == []
    assert [title for title, _text in warnings] == [CELL_GONE_TITLE]
    assert page.controller.active_definition() is first
    assert first.input_structure_ids != [host.id]
    assert page.controller.listed_sweeps() == [first]


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_partial_removal_of_a_hidden_sweep_keeps_its_rows_and_the_shown_ones_states(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    window = main_window
    page, jobs = _two_sweeps(window, tmp_path, kind, monkeypatch)
    output = window._document.project_root / "files" / page.controller.output_folder
    for job in jobs.values():
        (output / job.label).mkdir(parents=True, exist_ok=True)
        (output / job.label / f"{job.label}.castep").write_text("x", encoding="utf-8")
    monkeypatch.setattr(window._jobs, "prompt_job_file_disposition", lambda **kw: "delete_all")
    # The first row's folder cannot be deleted, so that row stays and the sweep with it.
    failing = output / jobs[page.finished[0]].label
    real_delete = window._job_file_cleanup.delete_path

    def _delete(path):
        if path == failing:
            raise OSError("busy")
        real_delete(path)

    monkeypatch.setattr(window._job_file_cleanup, "delete_path", _delete)
    warnings: list[str] = []
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "warning",
        lambda _parent, title, *_args, **_kwargs: warnings.append(title),
    )
    hidden = page.view._sweep_tabs.widget(0)

    _menu_action(page, 0, "Remove sweep").trigger()

    assert warnings == ["File cleanup failed"]
    status = page.view._STATUS_COLUMN
    assert [hidden.item(row, status).text() for row in range(hidden.rowCount())] == [
        "completed",
    ]
    shown = page.view._table
    assert [shown.item(row, status).text() for row in range(shown.rowCount())] == ["ready"] * 3


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_keyboard_opens_the_menu_of_the_current_tab(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QContextMenuEvent

    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    _new_sweep(page, monkeypatch, "Third")
    _show_tab(page, 0)
    bar = page.view._sweep_tabs.tabBar()
    opened: list[str] = []
    monkeypatch.setattr(
        type(page.view),
        "_exec_tab_menu",
        lambda self, menu, _position: opened.append(menu.title()),
    )
    middle = bar.tabRect(1).center()

    QApplication.sendEvent(
        bar, QContextMenuEvent(QContextMenuEvent.Reason.Keyboard, middle, bar.mapToGlobal(middle))
    )
    QApplication.sendEvent(
        bar,
        QContextMenuEvent(QContextMenuEvent.Reason.Mouse, bar.tabRect(2).center(), QPoint(0, 0)),
    )

    assert opened == ["sweep", "Third"]


@pytest.mark.parametrize("kind", SWEEPS)
def test_delete_with_the_tab_bar_focused_removes_no_row(
    main_window, tmp_path, monkeypatch, kind: str, confirmed_destructive_actions, request
) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    view = page.view
    # The window is shown for real key presses; it closes without a save question.
    assert main_window.show_page(f"convergence_{kind}")
    request.addfinalizer(lambda: setattr(main_window, "_document", None))
    main_window.show()
    main_window.activateWindow()
    view._table.setCurrentCell(0, 0)
    view._table.clearSelection()
    bar = view._sweep_tabs.tabBar()
    bar.setFocus()
    QApplication.processEvents()
    assert bar.hasFocus()

    for key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
        QTest.keyClick(bar, key)

    assert confirmed_destructive_actions == []
    assert view._table.rowCount() == 3


@pytest.mark.parametrize("kind", SWEEPS)
def test_remove_sweep_removes_a_job_bound_to_a_value_no_longer_listed(
    main_window, tmp_path, monkeypatch, kind: str, confirmed_destructive_actions
) -> None:
    """A failed row's value edited and run again leaves the old job bound; it goes too."""

    window = main_window
    page, jobs = _two_sweeps(window, tmp_path, kind, monkeypatch)
    first = page.controller.listed_sweeps()[0]
    config = first.parameters["configuration"]
    dropped = page.finished[0]
    config["sweep_values"] = [
        value for value in config["sweep_values"] if value != page.view._CODEC.to_state(dropped)
    ]
    window._refresh_jobs_table()

    _menu_action(page, 0, "Remove sweep").trigger()

    (prompt,) = confirmed_destructive_actions
    assert prompt["detail"].startswith("It holds 3 jobs.")
    assert jobs[dropped].id not in window._document.jobs
    assert first.id not in window._document.calculations


@pytest.mark.parametrize("kind", SWEEPS)
def test_remove_sweep_keeps_a_job_another_listed_sweep_shows(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    window = main_window
    page, jobs = _two_sweeps(window, tmp_path, kind, monkeypatch)
    page.view.configure_requested.emit(page.view.build_config())
    first, second = page.controller.listed_sweeps()
    shared = page.finished[0]
    mapping = second.parameters[page.controller.mapping_name]
    mapping[page.controller.mapping_key(shared)] = str(jobs[shared].id)
    window._refresh_jobs_table()

    _menu_action(page, 0, "Remove sweep").trigger()

    assert first.id not in window._document.calculations
    assert jobs[shared].id in window._document.jobs
    assert page.controller.build_states()[shared].job_id == jobs[shared].id
    assert all(jobs[key].id not in window._document.jobs for key in page.finished[1:])


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_examiner_does_not_reopen_another_sweeps_analysis(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    _show_tab(page, 0)
    page.controller.store_examiner_state({"analysed": True})
    opened: list[dict] = []

    def _examiner(points, *, initial_state, **kwargs):
        opened.append(dict(initial_state))
        return dict(initial_state)

    monkeypatch.setattr(
        page.controller, "_deps", replace(page.controller._deps, run_examiner=_examiner)
    )
    page.controller.examine()
    _show_tab(page, 1)
    page.controller.examine()
    _show_tab(page, 0)
    page.controller.examine()

    # One saved analysis per page: examining another sweep starts afresh and replaces it.
    assert [state.get("analysed") for state in opened] == [True, None, None]


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_sweep_saved_without_rows_opens_with_its_rows_own_parameters(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    key = page.finished[1]
    view = page.view
    view._set_parameter_values(
        key, {**view._effective_params_for_key(key), "max_scf_cycles": 66}, {"max_scf_cycles"}
    )
    view.configure_requested.emit(view.build_config())
    document = main_window._document
    form = document.ui_state[page.controller.form_state_key]
    form.pop("sweep_forms")
    _show_tab(page, 0)
    form = document.ui_state[page.controller.form_state_key]
    form.pop("sweep_forms")

    _reopen(main_window)
    page = sweep_page(main_window, kind)
    _show_tab(page, 1)

    assert page.view._parameter_values[key]["max_scf_cycles"] == 66


def test_a_project_saved_with_the_retired_kpoint_generation_record_opens(
    main_window, tmp_path, monkeypatch
) -> None:
    """The record of the cell a sweep's grids were generated for is no longer read or saved."""

    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, "kpoint")
    finish_sweep(main_window, page)
    _new_sweep(page, monkeypatch, "Sweep 2")
    document = main_window._document
    first, second = convergence_sweep_ids(document, page.controller.stage)
    other = [[10.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]
    record = {"generated_for_cell_id": "another cell", "generated_for_lattice": other}
    form = document.ui_state[page.controller.form_state_key]
    form.update(record)
    for rows in form["sweep_forms"].values():
        rows.update(record)

    _reopen(main_window)
    page = sweep_page(main_window, "kpoint")

    for index in (0, 1):
        _show_tab(page, index)
        assert _keys(page) == list(page.finished)
        assert not any(
            "different simulation cell" in label.text()
            for label in page.view.findChildren(QLabel)
            if not label.isHidden()
        )
    page.view._add_row(page.extra)
    saved = main_window._document.ui_state[page.controller.form_state_key]
    assert not set(record) & set(saved)
    assert not any(set(record) & set(rows) for rows in saved["sweep_forms"].values())
    assert set(saved["sweep_forms"]) == {str(first), str(second)}


@pytest.mark.parametrize("kind", SWEEPS)
def test_an_examiner_state_saved_before_sweeps_belongs_to_the_sweep_on_show_when_opened(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    _show_tab(page, 0)
    document = main_window._document
    document.ui_state[page.controller.examiner_state_key] = {"analysed": True}
    _reopen(main_window)
    page = sweep_page(main_window, kind)
    opened: list[dict] = []

    def _examiner(points, *, initial_state, **kwargs):
        opened.append(dict(initial_state))
        return dict(initial_state)

    monkeypatch.setattr(
        page.controller, "_deps", replace(page.controller._deps, run_examiner=_examiner)
    )
    _show_tab(page, 1)
    page.controller.examine()

    assert opened == [{}]


@pytest.mark.parametrize("kind", SWEEPS)
def test_open_in_stage_keeps_the_shown_tab_when_it_holds_the_job(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    _show_tab(page, 0)
    first, second = page.controller.listed_sweeps()
    shared = page.finished[0]
    second.parameters[page.controller.mapping_name][page.controller.mapping_key(shared)] = str(
        jobs[shared].id
    )

    main_window._on_open_in_stage_from_dashboard([jobs[shared].id])

    assert page.view._sweep_tabs.currentIndex() == 0
    assert page.view._selected_keys() == (shared,)


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_removal_question_counts_only_running_jobs_it_cancels(
    main_window, tmp_path, monkeypatch, kind: str, confirmed_destructive_actions
) -> None:
    page, jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    page.view.configure_requested.emit(page.view.build_config())
    first, second = page.controller.listed_sweeps()
    shared = page.finished[0]
    jobs[shared].status = JobStatus.ACTIVE
    second.parameters[page.controller.mapping_name][page.controller.mapping_key(shared)] = str(
        jobs[shared].id
    )
    main_window._refresh_jobs_table()

    _menu_action(page, 0, "Remove sweep").trigger()

    (prompt,) = confirmed_destructive_actions
    assert "cancelled" not in prompt["detail"]


def test_a_sweep_name_with_an_ampersand_shows_as_typed(main_window, tmp_path, monkeypatch) -> None:
    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, "cutoff")
    finish_sweep(main_window, page)

    _new_sweep(page, monkeypatch, "A&B")

    assert page.view._sweep_tabs.tabText(1) == "A&&B"
    assert page.view.sweep_tab_names() == ["sweep", "A&B"]


def test_a_cutoff_sweep_saved_without_rows_keeps_its_rows_added_parameters_shown(
    main_window, tmp_path, monkeypatch
) -> None:
    page, _jobs = _two_sweeps(main_window, tmp_path, "cutoff", monkeypatch)
    key = page.finished[1]
    view = page.view
    view._set_parameter_values(
        key, {**view._effective_params_for_key(key), "max_scf_cycles": 66}, set()
    )
    view.configure_requested.emit(view.build_config())
    document = main_window._document
    for _ in range(2):
        document.ui_state[page.controller.form_state_key].pop("sweep_forms")
        _show_tab(page, 0)

    _reopen(main_window)
    page = sweep_page(main_window, "cutoff")
    _show_tab(page, 1)

    assert "max_scf_cycles" in page.view._added_advanced[key]


@pytest.mark.parametrize("kind", SWEEPS)
def test_new_sweep_and_rename_refuse_a_name_over_64_characters(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    seen: list[SweepNameDialog] = []
    _answer_dialog(monkeypatch, "y" * 300, seen=seen)

    page.view._new_sweep_button.click()
    _menu_action(page, 1, "Rename…").trigger()

    assert [dialog.problem_text() for dialog in seen] == [
        "A sweep's name can be at most 64 characters long; this one has 300."
    ] * 2
    assert _tab_names(page) == ["sweep", "Sweep 2"]


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_long_sweep_name_is_cut_short_on_its_tab_and_whole_in_its_tooltip(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    from PySide6.QtCore import Qt

    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    name = "Long " + "n" * 59
    _new_sweep(page, monkeypatch, name)
    bar = page.view._sweep_tabs.tabBar()

    assert bar.elideMode() == Qt.TextElideMode.ElideRight
    assert bar.tabSizeHint(2).width() < bar.fontMetrics().horizontalAdvance(name)
    assert bar.tabSizeHint(0).width() >= bar.fontMetrics().horizontalAdvance("sweep")
    assert bar.tabToolTip(2).splitlines()[0] == name
    assert bar.accessibleTabName(2) == name


def test_muon_relaxation_tabs_keep_their_size(qapp) -> None:
    from mufinder.app.muon_relaxation_widget import MuonRelaxationWidget

    widget = MuonRelaxationWidget()
    bar = widget._charge_tabs.tabBar()

    for index in range(bar.count()):
        assert bar.tabSizeHint(index).width() >= bar.fontMetrics().horizontalAdvance(
            bar.tabText(index)
        )


# -- Examine and adopt: the rows compared and the sweep adopted from -------------------


def _examine(page: SweepPage, monkeypatch, act=None) -> ConvergenceExaminerDialog:
    """Click ``Examine`` and return the examiner it opens, after ``act`` has worked it."""

    opened: list[ConvergenceExaminerDialog] = []

    def _exec(dialog: ConvergenceExaminerDialog) -> int:
        opened.append(dialog)
        if act is not None:
            act(dialog)
        return int(QDialog.DialogCode.Rejected)

    monkeypatch.setattr(ConvergenceExaminerDialog, "exec", _exec)
    page.view._examine_button.click()
    (dialog,) = opened
    return dialog


def _adopt(dialog: ConvergenceExaminerDialog) -> None:
    """Analyse at thresholds every finished sweep meets and adopt the recommendation."""

    dialog._energy_threshold.setValue(1.0)
    dialog._force_threshold.setValue(1.0)
    dialog._run_button.click()
    assert dialog._adopt_button.isEnabled()
    dialog._adopt_button.click()


def _card(window: MainWindow, kind: str):
    overview = window._convergence_overview_view
    return overview._cutoff_card if kind == "cutoff" else overview._kpoint_card


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_examiner_lists_the_parameters_the_finished_rows_ran_with_differently(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, kind)
    first, second, _third = page.finished
    finish_sweep(
        main_window,
        page,
        row_parameters={first: {"max_scf_cycles": 66}, second: {"nextra_bands": 12}},
    )

    dialog = _examine(page, monkeypatch)

    assert not dialog._differences.isHidden()
    # The swept parameter differs on every row, and is never listed.
    assert dialog._differences.text() == "Rows differ in MAX_SCF_CYCLES, NEXTRA_BANDS"
    assert dialog._differences.accessibleName() == dialog._differences.text()
    dialog.close()


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_row_that_sets_a_keyword_to_its_default_does_not_differ_from_rows_that_leave_it_out(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    # CALCULATE_STRESS is a flag off by default: setting it to False agrees with
    # rows that leave it out.
    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, kind)
    first, second, _third = page.finished
    finish_sweep(main_window, page, row_parameters={first: {"calculate_stress": False}})

    dialog = _examine(page, monkeypatch)

    assert dialog._differences.isHidden(), dialog._differences.text()
    dialog.close()

    # Set to the other value, it differs; so does a keyword with no known default.
    open_project_with_host(main_window, tmp_path / "again")
    page = sweep_page(main_window, kind)
    finish_sweep(
        main_window,
        page,
        row_parameters={first: {"spin_polarized": True}, second: {"nextra_bands": 12}},
    )

    dialog = _examine(page, monkeypatch)

    assert dialog._differences.text() == "Rows differ in NEXTRA_BANDS, SPIN_POLARIZED"
    dialog.close()


@pytest.mark.parametrize("kind", SWEEPS)
def test_the_examiner_shows_nothing_when_the_finished_rows_agree(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, kind)
    # A row that has not run is not compared, whatever its own values.
    finish_sweep(
        main_window,
        page,
        keys=page.finished[:2],
        row_parameters={page.extra: {"max_scf_cycles": 66}},
    )
    assert page.controller.build_states()[page.extra].status == "ready"

    dialog = _examine(page, monkeypatch)

    assert dialog._differences.isHidden()
    assert dialog._differences.text() == ""
    dialog.close()


@pytest.mark.parametrize("kind", SWEEPS)
def test_an_adopted_default_names_its_sweep_on_the_overview_card(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    open_project_with_host(main_window, tmp_path)
    page = sweep_page(main_window, kind)
    finish_sweep(main_window, page, name_prefix="Fine sweep")

    _examine(page, monkeypatch, _adopt).close()

    snapshot = convergence_overview_snapshots(main_window._document)[kind]
    assert snapshot["sweep_name"] == "Fine sweep"
    card = _card(main_window, kind)
    assert card._summary_labels["Sweep"].accessibleName() == "Sweep: Fine sweep"
    # The name is saved with the project.
    _reopen(main_window)
    assert _card(main_window, kind)._summary_labels["Sweep"].accessibleName() == "Sweep: Fine sweep"

    # A snapshot pinned before snapshots named their sweep shows none.
    del convergence_overview_snapshots(main_window._document)[kind]["sweep_name"]
    _reopen(main_window)
    assert "Sweep" not in _card(main_window, kind)._summary_labels
    assert _card(main_window, kind)._plot._canvas.isVisibleTo(_card(main_window, kind))


@pytest.mark.parametrize("kind", SWEEPS)
def test_adopting_from_another_sweep_replaces_the_pinned_plot_and_its_name(
    main_window, tmp_path, monkeypatch, kind: str
) -> None:
    page, _jobs = _two_sweeps(main_window, tmp_path, kind, monkeypatch)
    _show_tab(page, 0)
    _examine(page, monkeypatch, _adopt).close()
    first = convergence_overview_snapshots(main_window._document)[kind]
    assert first["sweep_name"] == "sweep"

    _show_tab(page, 1)
    finish_sweep(main_window, page, name_prefix="Sweep 2", keys=page.finished[1:])
    _examine(page, monkeypatch, _adopt).close()

    second = convergence_overview_snapshots(main_window._document)[kind]
    assert second["sweep_name"] == "Sweep 2"
    assert second["plot_data"] != first["plot_data"]
    assert len(second["plot_data"]["cutoffs"]) == 2
    assert _card(main_window, kind)._summary_labels["Sweep"].accessibleName() == "Sweep: Sweep 2"


#: The lock tooltip of a row whose job has not run (failed, stopped, cancelled, defined).
HELD_VALUE_TOOLTIP = {
    "cutoff": (
        "Cutoff value is locked once this row has a job.\n"
        "To change it, remove the row and add the value again."
    ),
    "kpoint": (
        "K-point grid is locked once this row has a job.\n"
        "To change it, remove the row and add the grid again."
    ),
}


@pytest.mark.parametrize("kind", SWEEPS)
@pytest.mark.parametrize("status", ["failed", "cancelled"])
def test_a_failed_rows_value_is_locked_and_its_parameters_are_not(
    main_window, tmp_path, monkeypatch, kind: str, status: str
) -> None:
    """Issue 55: no job can become bound to a value no row shows."""

    window = main_window
    open_project_with_host(window, tmp_path)
    page = sweep_page(window, kind)
    failed_key = page.finished[0]
    jobs = finish_sweep(window, page, row_parameters={failed_key: {"max_scf_cycles": 77}})
    view, controller = page.view, page.controller
    set_job_state(jobs[failed_key], status)
    controller.refresh_view()
    (row,) = view._rows_for_keys((failed_key,))
    item = view._table.item(row, view._KEY_COLUMN)

    assert not item.flags() & Qt.ItemFlag.ItemIsEditable
    assert item.toolTip() == HELD_VALUE_TOOLTIP[kind]
    view._table.editItem(item)
    assert view._table.state() != QAbstractItemView.State.EditingState
    # Its parameters can still change before it runs again, through its Configure….
    opened: list[bool] = []

    def _dialog(request, *, parent=None):
        opened.append(request.read_only)
        values = {**request.row_values[failed_key], "max_scf_cycles": 88}
        return RowParameterResult(
            values=values,
            advanced_names=frozenset({"max_scf_cycles"}),
            row_values={failed_key: values},
            row_advanced={failed_key: {"max_scf_cycles"}},
        )

    monkeypatch.setattr(sweep_widget_module, "run_row_parameter_dialog", _dialog)
    view._table.cellWidget(row, view._CONFIGURE_COLUMN).click()
    assert opened == [False]

    # It runs again under its own value and job, with its parameters.
    monkeypatch.setattr(
        window._jobs, "prepare_jobs_for_resubmission", start_again_by_reset(window._project_service)
    )
    backend = RecordingBackend()
    monkeypatch.setattr(window._jobs, "submit_jobs_locally", backend)
    view._table.clearSelection()
    view._table.selectRow(row)
    view._run_local_button.click()

    ((started, _kwargs),) = backend.calls
    assert [job.id for job in started] == [jobs[failed_key].id]
    definition = controller.active_definition()
    mapping = definition.parameters[controller.mapping_name]
    assert set(mapping) == {controller.mapping_key(key) for key in page.finished}
    assert set(controller.sweep_keys(definition)) == set(page.finished)
    stored = controller.active_config()[1]
    assert int(sweep_point_params(stored, failed_key)["max_scf_cycles"]) == 88

    # Reopened, the row is still locked.
    _reopen(window)
    page = sweep_page(window, kind)
    (row,) = page.view._rows_for_keys((failed_key,))
    assert (
        not page.view._table.item(row, page.view._KEY_COLUMN).flags() & Qt.ItemFlag.ItemIsEditable
    )


@pytest.mark.parametrize("kind", SWEEPS)
def _rows_of(view, key) -> list[int]:
    return [row for row in range(view._table.rowCount()) if view._stored_key_at_row(row) == key]


def _shows(view, row: int) -> tuple[str, bool, str]:
    """A row's status, whether its value can be edited, and its Parameters button text."""

    item = view._table.item(row, view._KEY_COLUMN)
    return (
        view._table.item(row, view._STATUS_COLUMN).text(),
        bool(item.flags() & Qt.ItemFlag.ItemIsEditable),
        view._table.cellWidget(row, view._CONFIGURE_COLUMN).text(),
    )


@pytest.mark.parametrize("kind", SWEEPS)
@pytest.mark.parametrize("status", ["failed", "completed"])
def test_a_value_typed_into_a_row_above_the_row_with_its_job_is_a_repeat(
    main_window, tmp_path, monkeypatch, kind: str, status: str, answered_choices
) -> None:
    """A job stays with the row that held it, whichever row is higher in the table."""

    window = main_window
    open_project_with_host(window, tmp_path)
    page = sweep_page(window, kind)
    held = page.finished[-1]
    jobs = finish_sweep(window, page, row_parameters={held: {"max_scf_cycles": 77}})
    set_job_state(jobs[held], status)
    page.controller.refresh_view()
    view = page.view
    folder = window._document.project_root / "files" / page.controller.output_folder
    (folder / jobs[held].label).mkdir(parents=True, exist_ok=True)
    (folder / jobs[held].label / "out.castep").write_text("ran", encoding="utf-8")
    monkeypatch.setattr(view, "prompt_new_key", lambda: page.below)
    view._add_button.click()
    assert view._stored_key_at_row(0) == page.below

    # The typo: the job's value typed into the row above.
    view._table.item(0, view._KEY_COLUMN).setText(view._CODEC.format(held))

    typo, holder = _rows_of(view, held)
    assert typo == 0
    assert _shows(view, holder) == (status, False, "Configured…")
    typo_status, typo_editable, _button = _shows(view, typo)
    assert typo_status != status and typo_editable
    assert view._table.item(typo, view._KEY_COLUMN).toolTip() == ""

    # Still so after Add puts the rows in order again.
    monkeypatch.setattr(view, "prompt_new_key", lambda: page.extra)
    view._add_button.click()
    typo, holder = _rows_of(view, held)
    assert _shows(view, holder)[:2] == (status, False)
    assert _shows(view, typo)[1]

    # Removing the typo row leaves the job, its records and its files.
    view._table.clearSelection()
    view._table.cellWidget(typo, view._REMOVE_COLUMN).click()
    assert jobs[held].id in window._document.jobs
    assert (folder / jobs[held].label / "out.castep").exists()
    assert answered_choices == []
    (holder,) = _rows_of(view, held)
    assert _shows(view, holder)[:2] == (status, False)
    assert page.controller.build_states()[held].job_id == jobs[held].id

    # A typo corrected to a new value starts from the defaults, as any repeat does.
    monkeypatch.setattr(view, "prompt_new_key", lambda: page.another)
    view._add_button.click()
    (added,) = _rows_of(view, page.another)
    view._table.item(added, view._KEY_COLUMN).setText(view._CODEC.format(held))
    if added < holder:
        assert _shows(view, holder)[:2] == (status, False)
    view._table.item(_rows_of(view, held)[0 if added < holder else 1], view._KEY_COLUMN).setText(
        view._CODEC.format(page.between)
    )
    (corrected,) = _rows_of(view, page.between)
    assert _shows(view, corrected) == ("ready", True, "Configure…")

    # Saved and reopened, the job's row still shows it and keeps its value.
    _reopen(window)
    page = sweep_page(window, kind)
    (holder,) = _rows_of(page.view, held)
    assert _shows(page.view, holder)[:2] == (status, False)


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_failed_row_saved_out_of_range_is_locked_too(main_window, tmp_path, kind: str) -> None:
    window = main_window
    open_project_with_host(window, tmp_path)
    page = sweep_page(window, kind)
    out_of_range = 20000.0 if kind == "cutoff" else (10000, 1, 1)
    finish_sweep(window, page, keys=page.finished[:1])
    controller = page.controller
    definition = controller.active_definition()
    # As a project saved with a value outside the range, whose job then failed.
    failed = window._project_service.add_job(
        window._document,
        label=controller.job_name("sweep", out_of_range),
        workflow_stage=controller.stage,
        calc_type=controller.job_calc_type,
    )
    set_job_state(failed, "failed")
    state = page.view._CODEC.to_state(out_of_range)
    definition.parameters["configuration"]["sweep_values"].append(state)
    definition.parameters[controller.mapping_name][controller.mapping_key(out_of_range)] = str(
        failed.id
    )
    form = window._document.ui_state[controller.form_state_key]
    form.pop("sweep_forms", None)
    form[controller.keys_state_field] = [page.view._CODEC.to_state(page.finished[0]), state]
    _reopen(window)
    page = sweep_page(window, kind)
    view = page.view
    (row,) = [
        row for row in range(view._table.rowCount()) if view._stored_key_at_row(row) == out_of_range
    ]

    item = view._table.item(row, view._KEY_COLUMN)
    assert not item.flags() & Qt.ItemFlag.ItemIsEditable
    assert item.toolTip() == HELD_VALUE_TOOLTIP[kind]


@pytest.mark.parametrize("kind", SWEEPS)
def test_a_project_holding_a_failed_job_bound_off_the_page_still_opens(
    main_window, tmp_path, monkeypatch, kind: str, confirmed_destructive_actions
) -> None:
    """A build before the lock let a failed row's value be edited and run.

    The failed job stays bound to the old value in the sweep's job mapping, with
    no row showing it. Such a project opens: the page shows the sweep's listed
    values only; the hidden job stays in the project and on the Job Dashboard,
    keeps the sweep's cell and name locked, and Remove Sweep counts and removes it.
    """

    window = main_window
    open_project_with_host(window, tmp_path)
    page = sweep_page(window, kind)
    failed_key = page.finished[0]
    jobs = finish_sweep(window, page)
    set_job_state(jobs[failed_key], "failed")
    definition = page.controller.active_definition()
    # As the earlier build saved it: the value replaced, its job still bound under it.
    configuration = definition.parameters["configuration"]
    configuration["sweep_values"] = [
        page.view._CODEC.to_state(key) for key in (page.extra, *page.finished[1:])
    ]
    configuration["overrides"] = []
    form = window._document.ui_state.get(page.controller.form_state_key, {})
    form.pop("sweep_forms", None)
    form[page.controller.keys_state_field] = configuration["sweep_values"]

    _reopen(window)
    page = sweep_page(window, kind)
    controller, view = page.controller, page.view
    definition = controller.active_definition()

    assert [view._stored_key_at_row(row) for row in range(view._table.rowCount())] == [
        page.extra,
        *page.finished[1:],
    ]
    assert controller.build_states()[page.extra].job_id is None
    assert jobs[failed_key].id in window._document.jobs
    assert jobs[failed_key] in controller.sweep_jobs(definition)
    window._refresh_jobs_table()
    dashboard = window._job_dashboard
    assert jobs[failed_key].id in {
        dashboard.job_id_at_row(row) for row in range(dashboard.table.rowCount())
    }
    assert controller.cell_locked()
    (tab,) = controller.sweep_tabs()[0]
    assert tab.job_count == len(page.finished) and not tab.renamable

    # Remove Sweep counts and removes it; a second sweep keeps the page.
    _new_sweep(page, monkeypatch, "Sweep 2")
    _menu_action(page, 0, "Remove sweep").trigger()

    assert f"It holds {len(page.finished)} jobs." in confirmed_destructive_actions[-1]["detail"]
    assert definition.id not in window._document.calculations
    assert jobs[failed_key].id not in window._document.jobs
