"""Every job table in the main window, and a project with rows on one in chosen states.

``JOB_TABLES`` is the registry the job-table and parameter-dialog baselines run
against (``tests/app/test_job_table_baseline.py`` and
``tests/app/test_parameter_dialog_baseline.py``). Each :class:`JobTable` is a
small adapter: how to put rows on its table, where the table and its controls
are, and which baseline clauses do not apply to it and why. Everything else is
reached the way a user reaches it: controls by their text or accessible name,
keys pressed on the table, the row menu raised over a row.

:func:`open_job_table` opens one project for every table: a host, two relaxed
muon sites and three generated diffusion paths
(:func:`tests.support.energy_barriers.seed_energy_barriers_document`). It puts
rows on the chosen table, runs the rows that are to have a job through
``Run Selected Locally`` (the local runner is a recorder, so each job gets its
real input folder on disk and nothing runs), puts each job in its state and
saves the project, so a test starts from a page with nothing unsaved.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import pytest
import hashlib

from PySide6.QtCore import Qt
from PySide6.QtGui import QContextMenuEvent
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QCheckBox,
    QDialog,
    QFileDialog,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QTabBar,
    QTableWidget,
    QWidget,
)

from mufinder.app import job_dashboard as job_dashboard_module
from mufinder.app import workflow_table_utils
from mufinder.app.param_dialog import ParameterDialog
from mufinder.app.workflow_table_utils import REMOVE_SELECTED_TEXT, selected_table_rows
from mufinder.castep_io.types import ValueWithUnit
from mufinder.domain.charge_states import MUONIUM_CHARGE_STATE, POSITIVE_MUON_CHARGE_STATE
from mufinder.domain.models import Job
from mufinder.persistence.codec import to_jsonable
from mufinder.services.project_service import ProjectDocument, ProjectService, UnsavedChanges
from mufinder.services.source_candidates import (
    ENERGY_BARRIERS_FORM_STATE_KEY,
    charge_state_for_job,
    eligible_energy_barrier_endpoint_candidates,
    energy_barrier_generated_sources,
)
from tests.support.energy_barriers import seed_energy_barriers_document
from tests.support.jobs import set_job_state
from tests.support.main_window import fake_local_submission, flush_dashboard
from tests.support.muon_sites import add_relaxed_muon_site, choose_page_sites
from tests.support.qt import (
    click_button,
    focus_widget,
    open_and_take_focus,
    press_key,
    select_table_rows,
)
from tests.support.row_menu import FakeAction, FakeMenu, install_fake_menu

if TYPE_CHECKING:
    from mufinder.app.main_window import MainWindow

#: The size the window opens at, as the dashboard tray tests use.
WINDOW_SIZE = (1280, 1000)

#: The row state words a scene can give a row: ``ready`` has no job yet; the
#: others have one, in that state, with its input folder on disk.
READY = "ready"


# ------------------------------------------------------------------- the registry


@dataclass(frozen=True)
class JobTable:
    """One job table: where it is, how to give it rows, and what does not apply to it.

    ``route`` is the page the rows are put on; the dashboard's jobs come from
    that page's rows. ``fixed_rows`` is how many rows a table of project sources
    lists (the scene's project gives it that many; ``add_rows`` adds them where
    the page lists only the sites chosen for it); ``None`` when rows are added
    one by one. ``remove_text`` names the removal action on the row control and
    in the menu. ``not_applicable`` maps a baseline clause to the reason it does
    not apply to this table.
    """

    name: str
    family: str
    route: str
    view: Callable[[MainWindow], QWidget]
    table: Callable[[MainWindow], QTableWidget]
    add_rows: Callable[[MainWindow, int], None] = lambda _window, _count: None
    count_label: Callable[[MainWindow], QLabel | None] = lambda _window: None
    tab: str | None = None
    fixed_rows: int | None = None
    remove_text: str = "Remove"
    not_applicable: Mapping[str, str] = field(default_factory=dict)

    @property
    def is_dashboard(self) -> bool:
        return self.family == "dashboard"


def _add_sweep_rows(view_name: str, values: Sequence[Any]) -> Callable[[MainWindow, int], None]:
    def add(window: MainWindow, count: int) -> None:
        view = getattr(window, view_name)
        listed = view._table.rowCount()
        for value in values[listed : listed + count]:
            view._add_row(value)

    return add


def _click_add(text: str) -> Callable[[MainWindow, int], None]:
    def add(window: MainWindow, count: int) -> None:
        page = window._main_stack.currentWidget()
        (button,) = [b for b in page.findChildren(QPushButton) if b.text() == text]
        for _ in range(count):
            button.click()

    return add


def _choose_sites(controller_name: str) -> Callable[[MainWindow, int], None]:
    """Add ``count`` relaxed sites to a page that lists the sites chosen with ``Add sites…``."""

    def add(window: MainWindow, count: int) -> None:
        controller = getattr(window, controller_name)
        listed = {row.key for row in controller.listed_rows()}
        keys = [c.key for c in controller.candidates() if c.key not in listed][:count]
        choose_page_sites(controller, keys)

    return add


def _add_muon_rows(window: MainWindow, count: int) -> None:
    view = window._muon_relaxation_view
    listed = view._tables_by_charge_state[POSITIVE_MUON_CHARGE_STATE].rowCount()
    view.add_staged_sites(
        [
            {
                "id": str(uuid4()),
                "label": f"Site {index + 1}",
                "fractional_position": [0.1 + 0.1 * index, 0.2, 0.3],
            }
            for index in range(listed, listed + count)
        ],
        charge_states=(POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE),
    )


def _add_uep_rows(window: MainWindow, count: int) -> None:
    for _ in range(count):
        window._uep_view._add_row()


def _add_energy_barrier_rows(window: MainWindow, count: int) -> None:
    document = window._document
    if document is None or count <= 0:
        return
    endpoints = sorted(
        eligible_energy_barrier_endpoint_candidates(document),
        key=lambda item: item.site.label,
    )
    require(len(endpoints) >= 2, "energy_barriers scene needs two relaxed endpoints")
    reactant, product = endpoints[0], endpoints[1]
    form = dict(document.ui_state.get(ENERGY_BARRIERS_FORM_STATE_KEY, {}))
    existing = list(form.get("generated_sources", []))
    used_keys = {
        str(entry.get("key", ""))
        for entry in (*existing, *energy_barrier_generated_sources(document))
        if isinstance(entry, Mapping)
    }
    index = 1
    added = 0
    while added < count:
        key = "source-key" if index == 1 else f"source-key-{index}"
        if key not in used_keys:
            used_keys.add(key)
            existing.append(
                {
                    "key": key,
                    "label": f"{reactant.site.label}_to_{product.site.label}_path{index}",
                    "path_index": index,
                    "reactant_site_id": str(reactant.site.id),
                    "reactant_run_id": str(reactant.run.id),
                    "reactant_job_id": str(reactant.job.id),
                    "reactant_structure_id": str(reactant.structure.id),
                    "product_site_id": str(product.site.id),
                    "product_run_id": str(product.run.id),
                    "product_job_id": str(product.job.id),
                    "product_structure_id": str(product.structure.id),
                    "path_start_fractional": [0.25, 0.25, 0.25],
                    "path_end_fractional": [0.75, 0.25, 0.25],
                    "path_length_ang": 2.5,
                    "charge_state": charge_state_for_job(reactant.job),
                }
            )
            added += 1
        index += 1
    form["generated_sources"] = existing
    document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY] = form
    window._energy_barriers_controller.refresh_view()


def _private(view_name: str, attribute: str) -> Callable[[MainWindow], Any]:
    return lambda window: getattr(getattr(window, view_name), attribute)


def _page(view_name: str) -> Callable[[MainWindow], QWidget]:
    return lambda window: getattr(window, view_name)


#: Why a clause does not apply, shared by the tables it holds for.
NO_FILE_QUESTION = "Dismiss leaves the job and its folder in the project; there is nothing to ask."
NO_RUN_BUTTONS = "It has no run buttons; its run entry is the row's Resubmit…."
NO_FREE_TEXT_ROW = "Its rows cannot be blank or invalid."
CENSUS = "tests/app/test_accessible_names.py counts this page's controls with a row in it."
DASHBOARD_REMOVE = "The dashboard has no Remove Selected; ✕, the menu and Delete dismiss."
NO_CONFIGURE = "The dashboard configures nothing."
COMPLETED_ROW_EDITS = (
    "A completed row whose job inputs are on disk stays configurable: an edit marks it "
    "for running again (completed_row_edits)."
)
DASHBOARD_RUNNING = "Delete on a running job cancels it and keeps its record."
DASHBOARD_WEIGHTS = (
    "Its columns share the spare width by the weights of the layout approved from a mock-up."
)

_SWEEP_NOT_APPLICABLE: dict[str, str] = {"accessible_names": CENSUS}
_ROW_NOT_APPLICABLE: dict[str, str] = {"accessible_names": CENSUS}

JOB_TABLES: dict[str, JobTable] = {
    table.name: table
    for table in (
        JobTable(
            name="convergence_cutoff",
            family="sweep",
            route="convergence_cutoff",
            view=_page("_convergence_view"),
            table=_private("_convergence_view", "_table"),
            add_rows=_add_sweep_rows("_convergence_view", (300.0, 350.0, 400.0, 450.0)),
            count_label=_private("_convergence_view", "_selection_count_label"),
            not_applicable=_SWEEP_NOT_APPLICABLE,
        ),
        JobTable(
            name="convergence_kpoint",
            family="sweep",
            route="convergence_kpoint",
            view=_page("_kpoint_convergence_view"),
            table=_private("_kpoint_convergence_view", "_table"),
            add_rows=_add_sweep_rows(
                "_kpoint_convergence_view", ((2, 2, 2), (3, 3, 3), (4, 4, 4), (5, 5, 5))
            ),
            count_label=_private("_kpoint_convergence_view", "_selection_count_label"),
            not_applicable=_SWEEP_NOT_APPLICABLE,
        ),
        JobTable(
            name="pristine_relaxation",
            family="row",
            route="pristine_relaxation",
            view=_page("_pristine_relaxation_view"),
            table=_private("_pristine_relaxation_view", "_table"),
            add_rows=_click_add("Add job"),
            count_label=_private("_pristine_relaxation_view", "_selection_count_label"),
            not_applicable=_ROW_NOT_APPLICABLE,
        ),
        JobTable(
            name="uep",
            family="row",
            route="uep",
            view=_page("_uep_view"),
            table=_private("_uep_view", "_table"),
            add_rows=_add_uep_rows,
            count_label=_private("_uep_view", "_selection_count_label"),
            not_applicable=_ROW_NOT_APPLICABLE,
        ),
        JobTable(
            name="muon_relaxations:positive_muon",
            family="row",
            route="muon_relaxations",
            view=_page("_muon_relaxation_view"),
            table=lambda window: window._muon_relaxation_view._tables_by_charge_state[
                POSITIVE_MUON_CHARGE_STATE
            ],
            add_rows=_add_muon_rows,
            count_label=_private("_muon_relaxation_view", "_selection_count_label"),
            tab="Positive muon",
            not_applicable=_ROW_NOT_APPLICABLE,
        ),
        JobTable(
            name="muon_relaxations:muonium",
            family="row",
            route="muon_relaxations",
            view=_page("_muon_relaxation_view"),
            table=lambda window: window._muon_relaxation_view._tables_by_charge_state[
                MUONIUM_CHARGE_STATE
            ],
            add_rows=_add_muon_rows,
            count_label=_private("_muon_relaxation_view", "_selection_count_label"),
            tab="Muonium",
        ),
        JobTable(
            name="hyperfine_coupling",
            family="source",
            route="hyperfine_coupling",
            view=_page("_hyperfine_coupling_view"),
            table=_private("_hyperfine_coupling_view", "_sources_table"),
            add_rows=_choose_sites("_hyperfine_coupling_controller"),
            count_label=_private("_hyperfine_coupling_view", "_selection_count_label"),
            not_applicable={
                "completed_row_dialog_read_only": COMPLETED_ROW_EDITS,
                "blank_rows_run_nothing": NO_FREE_TEXT_ROW,
                "blank_row_controls_named": NO_FREE_TEXT_ROW,
                "accessible_names": CENSUS,
            },
        ),
        JobTable(
            name="quantum_corrections",
            family="source",
            route="quantum_corrections",
            view=_page("_quantum_corrections_view"),
            table=_private("_quantum_corrections_view", "_sources_table"),
            add_rows=_choose_sites("_quantum_corrections_controller"),
            count_label=_private("_quantum_corrections_view", "_selection_count_label"),
            not_applicable={
                "completed_row_dialog_read_only": COMPLETED_ROW_EDITS,
                "blank_rows_run_nothing": NO_FREE_TEXT_ROW,
                "blank_row_controls_named": NO_FREE_TEXT_ROW,
                "accessible_names": CENSUS,
            },
        ),
        JobTable(
            name="energy_barriers",
            family="source",
            route="energy_barriers",
            view=lambda window: window._energy_barriers_view,
            table=lambda window: window._energy_barriers_view._sources_table,
            add_rows=_add_energy_barrier_rows,
            count_label=lambda window: window._energy_barriers_view._selection_count_label,
            not_applicable={
                "blank_rows_run_nothing": NO_FREE_TEXT_ROW,
                "blank_row_controls_named": NO_FREE_TEXT_ROW,
                "accessible_names": CENSUS,
            },
        ),
        JobTable(
            name="job_dashboard",
            family="dashboard",
            route="convergence_cutoff",
            view=lambda window: window._job_dashboard,
            table=lambda window: window._job_dashboard.table,
            add_rows=_add_sweep_rows("_convergence_view", (300.0, 350.0, 400.0, 450.0)),
            remove_text="Dismiss",
            not_applicable={
                "removal_asks_first:Remove selected": DASHBOARD_REMOVE,
                "file_question_cancel_changes_nothing": NO_FILE_QUESTION,
                "every_question_before_any_change": NO_FILE_QUESTION,
                "running_job_cancelled_before_record_goes": DASHBOARD_RUNNING,
                "run_buttons_disabled_with_reason": NO_RUN_BUTTONS,
                "blank_rows_run_nothing": NO_FREE_TEXT_ROW,
                "blank_row_controls_named": NO_FREE_TEXT_ROW,
                "row_configure_opens_that_row": NO_CONFIGURE,
                "configure_selected_opens_selection": NO_CONFIGURE,
                "completed_row_dialog_read_only": NO_CONFIGURE,
                "columns_follow_the_rule:short_columns_stay_near_contents": DASHBOARD_WEIGHTS,
                "resubmit_writes_what_run_writes": NO_CONFIGURE,
            },
        ),
    )
}


def block_modal_dialogs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Stop every message box, file dialog and nested dialog from blocking; record each box.

    Returns the ``(title, text)`` of every message box opened, so a test can
    check that the user was told why. A dialog's ``exec`` returns Rejected
    unless a test answers it (:func:`answer_parameter_dialogs`).
    """

    shown: list[tuple[str, str]] = []

    def _record(answer):
        def _show(_parent, title, text, *args, **kwargs):
            shown.append((str(title), str(text)))
            return answer

        return staticmethod(_show)

    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, name, _record(QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(QMessageBox, "question", _record(QMessageBox.StandardButton.No))
    monkeypatch.setattr(
        QMessageBox, "exec", lambda box, *a: shown.append((box.windowTitle(), box.text())) or 0
    )
    monkeypatch.setattr(QDialog, "exec", lambda dialog, *a: 0)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: ""))
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("", False)))
    return shown


# ------------------------------------------------------------------- the scene


@dataclass(repr=False)
class Scene:
    """A main window showing one job table with rows in chosen states.

    ``jobs`` holds each row's job (``None`` for a ready row) in table order;
    ``cancelled`` records each job whose cancellation was asked for, as
    ``(job id, still in the project, its folder still on disk)``,
    ``cancel_rows`` each cancel request's ``removing_rows`` (the rows a removal
    takes with its jobs; 0 for a plain cancel), and ``submitted`` each batch of
    jobs handed to the local runner.
    """

    window: MainWindow
    service: ProjectService
    document: ProjectDocument
    entry: JobTable
    states: tuple[str, ...]
    jobs: list[Job | None]
    cancelled: list[tuple[Any, bool, bool]]
    submitted: list[list[Job]]
    cancel_rows: list[int] = field(default_factory=list)

    def __repr__(self) -> str:
        return f"Scene({self.entry.name}, {self.states})"

    @property
    def table(self) -> QTableWidget:
        return self.entry.table(self.window)

    @property
    def view(self) -> QWidget:
        return self.entry.view(self.window)

    def folder(self, job: Job | None) -> Path | None:
        return None if job is None else self.window._job_output_directory(job)

    def rows_with(self, state: str) -> list[int]:
        return [row for row, word in enumerate(self.states) if word == state]


def scene_states(entry: JobTable, *states: str) -> tuple[str, ...]:
    """``states``, padded with ready rows to the rows a source table always lists."""

    if entry.fixed_rows is None:
        return tuple(states)
    require(len(states) <= entry.fixed_rows, (entry.name, states))
    return (*states, *([READY] * (entry.fixed_rows - len(states))))


class SceneError(Exception):
    """The scene could not be built: an error in the test, never a table's divergence."""


def require(condition: object, detail: object) -> None:
    """Raise :class:`SceneError` unless ``condition``: a step the clause needs, not the clause.

    A strict expected failure accepts only an ``AssertionError``, so a step that
    fails through here is never taken for the table's recorded divergence.
    """

    if not condition:
        raise SceneError(detail)


def put_table_on_show(window: MainWindow, entry: JobTable) -> None:
    """Show ``entry``'s page, and its tab when it has one, as a user would reach it."""

    require(window.show_page(entry.route), entry.route)
    QApplication.processEvents()
    page = window._main_stack.currentWidget()
    if entry.tab is not None:
        found = [
            (bar, index)
            for bar in page.findChildren(QTabBar)
            for index in range(bar.count())
            if bar.tabText(index).replace("&&", "&") == entry.tab
        ]
        require(found, f"{entry.name}: no tab reads {entry.tab!r}")
        for bar, index in found:
            bar.setCurrentIndex(index)
            require(bar.currentIndex() == index, f"{entry.name}: tab {entry.tab!r} not shown")
    QApplication.processEvents()


def open_job_table(
    window: MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry: JobTable,
    states: Sequence[str],
) -> Scene:
    """Open the scene project in ``window`` with ``entry``'s rows in ``states``, in table order."""

    states = tuple(states)
    service = ProjectService()
    document, definition, _source, _root = seed_energy_barriers_document(service, tmp_path, paths=3)
    if entry.name == "energy_barriers":
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = []
        definition.parameters["configuration"]["sources"] = []
    if entry.name in {"hyperfine_coupling", "quantum_corrections"}:
        # Three-row removal clauses (e.g. every_question_before_any_change) need a third relaxed site.
        host = document.structures[document.project.host_structure_id]
        site_c = add_relaxed_muon_site(document, label="siteC", species=("Si", "Si", "H:mu"))
        site_c.source_structure_id = host.id
        run_c = document.runs[site_c.relaxation_run_id]
        result_c = document.results[run_c.result_id]
        document.structures[result_c.derived_structure_ids[0]].parent_structure_id = host.id
    window._document = document
    window._refresh_ui_after_project_change()
    # No process owns these jobs, so the periodic check must not end them meanwhile.
    window._jobs.check_timer.stop()
    submitted = fake_local_submission(window, monkeypatch)
    cancelled: list[tuple[Any, bool, bool]] = []
    cancel_rows: list[int] = []

    def _cancel(jobs: list[Job], *, removing_rows: int = 0) -> int:
        cancel_rows.append(removing_rows)
        for job in jobs:
            folder = window._job_output_directory(job)
            cancelled.append(
                (job.id, job.id in document.jobs, bool(folder is not None and folder.exists()))
            )
            set_job_state(job, "cancelled")
        return 0

    monkeypatch.setattr(window._jobs, "cancel_jobs", _cancel)
    window.resize(*WINDOW_SIZE)
    try:
        open_and_take_focus(window)
    except AssertionError as error:
        raise SceneError("the window did not become active") from error
    put_table_on_show(window, entry)
    page_table = window._convergence_view._table if entry.is_dashboard else entry.table(window)
    entry.add_rows(window, len(states))
    QApplication.processEvents()
    require(page_table.rowCount() == len(states), (entry.name, page_table.rowCount(), states))

    to_run = [row for row, state in enumerate(states) if state != READY]
    jobs: list[Job | None] = [None] * len(states)
    if to_run:
        select_table_rows(page_table, to_run)
        page = window._main_stack.currentWidget()
        (run,) = [
            button
            for button in page.findChildren(QPushButton)
            if button.text() == workflow_table_utils.RUN_SELECTED_LOCAL_TEXT and button.isVisible()
        ]
        before = len(submitted)
        run.click()
        QApplication.processEvents()
        require(len(submitted) == before + 1, f"{entry.name}: Run Selected Locally ran nothing")
        ran = submitted[-1]
        require(len(ran) == len(to_run), (entry.name, [job.label for job in ran]))
        for row, job in zip(to_run, ran, strict=True):
            jobs[row] = job
            set_job_state(job, states[row])
    page_table.clearSelection()
    flush_dashboard(window)
    # A removal's message must be its own, not the submission's.
    window.statusBar().clearMessage()
    QApplication.processEvents()

    if entry.is_dashboard:
        require(READY not in states, "the dashboard lists jobs only")
        dashboard = window._job_dashboard
        window._job_tray.dock.show()
        if not dashboard.table.isVisible():
            window._job_tray.toggle()
        QApplication.processEvents()
        require(dashboard.table.isVisible(), "scene")
        by_id = {job.id: job for job in jobs if job is not None}
        listed = [dashboard.job_id_at_row(row) for row in range(dashboard.table.rowCount())]
        require(
            set(listed) <= set(by_id),
            f"the dashboard lists jobs the scene did not make: {set(listed) - set(by_id)}",
        )
        jobs = [by_id[job_id] for job_id in listed]
        states = tuple(str(job_state_word(job)) for job in jobs if job is not None)
    scene = Scene(window, service, document, entry, states, jobs, cancelled, submitted, cancel_rows)
    _assert_rows_show_their_states(scene)
    if window._project_service.unsaved_changes(document) is not UnsavedChanges.NONE:
        window._project_service.save_project(document)
    return scene


def job_state_word(job: Job) -> str:
    from mufinder.services.job_monitoring import job_status_word

    return job_status_word(job)


def _assert_rows_show_their_states(scene: Scene) -> None:
    table = scene.table
    require(table.rowCount() == len(scene.states), (scene.entry.name, table.rowCount()))
    for row, state in enumerate(scene.states):
        texts = [
            table.item(row, column).text()
            for column in range(table.columnCount())
            if table.item(row, column)
        ]
        require(state in texts, (scene.entry.name, row, state, texts))


# ------------------------------------------------------------------- reading the page


def _cell_text(widget: QWidget) -> str:
    for name in ("currentText", "text"):
        reader = getattr(widget, name, None)
        if callable(reader):
            checked = getattr(widget, "isChecked", None)
            suffix = f"[{checked()}]" if isinstance(widget, QCheckBox) else ""
            return f"{reader()}{suffix}"
    return type(widget).__name__


def row_texts(table: QTableWidget) -> list[tuple[str, ...]]:
    """Each row's cell text and cell control text, in table order."""

    rows = []
    for row in range(table.rowCount()):
        cells = []
        for column in range(table.columnCount()):
            item = table.item(row, column)
            widget = table.cellWidget(row, column)
            if widget is not None:
                controls = getattr(widget, "row_controls", None) or (widget,)
                cells.append("|".join(_cell_text(control) for control in controls))
            else:
                cells.append(item.text() if item is not None else "")
        rows.append(tuple(cells))
    return rows


def _project_files(document: ProjectDocument) -> dict[str, str]:
    """Every path under the project's ``files`` folder, with a digest of each file's content."""

    root = document.project_root / "files"
    if not root.exists():
        return {}
    return {
        str(path.relative_to(root)): (
            hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "folder"
        )
        for path in sorted(root.rglob("*"))
    }


def snapshot(scene: Scene) -> dict[str, object]:
    """Everything a declined or cancelled removal must leave as it was."""

    document = scene.document
    label = scene.entry.count_label(scene.window)
    return {
        "rows": row_texts(scene.table),
        "selection": selected_table_rows(scene.table),
        "count label": label.text() if label is not None else None,
        "jobs": {
            str(job.id): (job.label, job.status, job.activity, job.end_reason, job.dismissed_at)
            for job in document.jobs.values()
        },
        "cancel requests": list(scene.cancelled),
        "files": _project_files(document),
        "form state": json.dumps(to_jsonable(document.ui_state), sort_keys=True, default=str),
        "definitions": json.dumps(
            {
                str(key): to_jsonable(value.parameters)
                for key, value in document.calculations.items()
            },
            sort_keys=True,
            default=str,
        ),
        "unsaved": scene.window._project_service.unsaved_changes(document),
    }


def differences(before: Mapping[str, object], after: Mapping[str, object]) -> dict[str, object]:
    """The parts of two snapshots that differ, each as ``(before, after)``."""

    return {key: (before[key], after[key]) for key in before if before[key] != after[key]}


def changes(before: Mapping[str, object], after: Mapping[str, object]) -> str:
    """Say in a line what differs between two snapshots ("" when nothing does).

    The rows are named by their first cell and status-like cells; every other
    part only by name, since a test failing here needs to know what moved.
    """

    parts = []
    for key, (old, new) in differences(before, after).items():
        if key == "rows":
            parts.append(f"rows {[row[0] for row in old]} -> {[row[0] for row in new]}")
        elif key in ("selection", "count label", "unsaved"):
            parts.append(f"{key} {old!r} -> {new!r}")
        elif key == "jobs":
            gone = sorted(old[job][0] for job in set(old) - set(new))
            changed = sorted(old[job][0] for job in set(old) & set(new) if old[job] != new[job])
            parts.append(f"jobs gone {gone} changed {changed}")
        elif key == "cancel requests":
            parts.append(f"{len(new) - len(old)} cancellation(s) requested")
        elif key == "files":
            gone = sorted(set(old) - set(new))[:3]
            rewritten = sorted(path for path in set(old) & set(new) if old[path] != new[path])[:3]
            parts.append(f"files gone {gone} rewritten {rewritten}")
        else:
            parts.append(key)
    return "; ".join(parts)


# ------------------------------------------------------------------- acting on the table


def click(button: QAbstractButton | None) -> None:
    """Click ``button`` as a user does; it must be shown and enabled."""

    require(button is not None, "no button to click")
    require(button.isVisible() and button.isEnabled(), f"{button.text()!r} cannot be clicked")
    click_button(button)


def select_rows(scene: Scene, rows: Sequence[int], *, current: int | None = None) -> None:
    """Make ``rows`` the selection, with ``current`` (default: the first) the current row."""

    select_table_rows(scene.table, rows, current=rows[0] if current is None and rows else current)
    QApplication.processEvents()


def row_control(scene: Scene, row: int, action: str) -> QAbstractButton | None:
    """The shown control of ``row`` whose accessible name starts with ``action``."""

    return table_row_control(scene.table, row, action)


def table_row_control(table: QTableWidget, row: int, action: str) -> QAbstractButton | None:
    """:func:`row_control` for a table outside a scene, such as a page built on its own."""

    for column in range(table.columnCount()):
        widget = table.cellWidget(row, column)
        if widget is None:
            continue
        for control in getattr(widget, "row_controls", None) or (widget,):
            if (
                isinstance(control, QAbstractButton)
                and control.isVisible()
                and control.accessibleName().startswith(f"{action} ")
            ):
                return control
    return None


def page_button(scene: Scene, *texts: str) -> QPushButton | None:
    """The shown button of the table's page whose text is one of ``texts``, outside the table."""

    table = scene.table
    for button in scene.view.findChildren(QPushButton):
        if button.text() in texts and button.isVisible() and not table.isAncestorOf(button):
            return button
    return None


def press_on_table(scene: Scene, key: Qt.Key, modifiers=Qt.KeyboardModifier.NoModifier) -> None:
    """Press ``key`` with the table focused, as a user does."""

    require(focus_widget(scene.table), f"{scene.entry.name}: the table took no focus")
    press_key(key, modifiers)


def install_fake_menus(monkeypatch: pytest.MonkeyPatch) -> type[FakeMenu]:
    """Record the row menus every job table, the dashboard's included, opens."""

    return install_fake_menu(monkeypatch, also=(job_dashboard_module,))


def right_click(scene: Scene, row: int) -> FakeMenu | None:
    """Right-click ``row``; return the menu shown, or ``None`` when none was.

    The context-menu event goes to the table's viewport, as a mouse's does.
    """

    table = scene.table
    before = len(FakeMenu.instances)
    point = table.visualRect(table.model().index(row, 0)).center()
    event = QContextMenuEvent(
        QContextMenuEvent.Reason.Mouse, point, table.viewport().mapToGlobal(point)
    )
    QApplication.sendEvent(table.viewport(), event)
    QApplication.processEvents()
    shown = [menu for menu in FakeMenu.instances[before:] if menu.shown]
    return shown[-1] if shown else None


def menu_action(menu: FakeMenu, text: str) -> FakeAction | None:
    """The entry of ``menu`` whose text is ``text``, with or without a "(2 of 3)" count."""

    for action in menu.actions:
        if action.text == text or action.text.startswith(f"{text} ("):
            return action
    return None


# ------------------------------------------------------------------- answering questions


@dataclass
class Asked:
    """The confirmations and the file questions a removal asked, with the page as each was asked."""

    confirmations: list[dict[str, object]] = field(default_factory=list)
    questions: list[dict[str, object]] = field(default_factory=list)


def answer_questions(
    scene: Scene,
    monkeypatch: pytest.MonkeyPatch,
    *,
    confirm: bool = True,
    files: Sequence[str] = ("delete",),
) -> Asked:
    """Answer every confirmation with ``confirm`` and the file questions with ``files`` in turn.

    A file answer is a choice key (``delete``, ``archive``, ``delete_all``,
    ``archive_all``, ``cancel``) or ``enter`` / ``escape``, which answer with
    the question's default or its Escape choice as the real box would. The last
    answer repeats. Each question is recorded with a snapshot of the page taken
    as it was asked.
    """

    asked = Asked()

    def _confirm(
        _parent,
        title,
        text,
        detail="",
        accept_label="Remove",
        reject_label="Cancel",
        *,
        detailed_text="",
    ):
        asked.confirmations.append(
            {
                "title": title,
                "text": text,
                "detail": detail,
                "detailed_text": detailed_text,
                "accept_label": accept_label,
                "reject_label": reject_label,
                "page": snapshot(scene),
            }
        )
        return confirm

    def _choose(_parent, title, text, choices, *, default, escape, **kwargs) -> str:
        answers = list(files)
        answer = answers[min(len(asked.questions), len(answers) - 1)]
        asked.questions.append(
            {
                "title": title,
                "text": text,
                "choices": [key for key, _label in choices],
                "default": default,
                "escape": escape,
                "page": snapshot(scene),
                **kwargs,
            }
        )
        return {"enter": default, "escape": escape}.get(answer, answer)

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _confirm)
    monkeypatch.setattr(workflow_table_utils, "confirm_choice", _choose)
    return asked


#: The ways a user removes rows from a job table.
REMOVAL_ENTRY_POINTS = ("row control", "Remove selected", "Delete", "Backspace", "menu")


def start_removal(
    scene: Scene, rows: Sequence[int], via: str, monkeypatch: pytest.MonkeyPatch
) -> Callable[[], None]:
    """Select ``rows`` as a user removing them ``via`` would, and return what removes them.

    The selection is made first so a test can take the page as it stood just
    before the removal; the returned callable clicks, presses or picks the menu
    entry. The questions are answered as already set up.
    """

    entry = scene.entry
    if via == "row control":
        require(len(rows) == 1, "a row's own control removes that row")
        # Clicking into a row selects it, as in any table, so the row starts selected.
        select_rows(scene, rows)
        control = row_control(scene, rows[0], entry.remove_text)
        require(
            control is not None, f"{entry.name}: row {rows[0]} has no {entry.remove_text} control"
        )
        return lambda: click(control)
    select_rows(scene, rows)
    if via == "Remove selected":
        button = page_button(scene, REMOVE_SELECTED_TEXT)
        require(button is not None, f"{entry.name} has no {REMOVE_SELECTED_TEXT}")
        return lambda: click(button)
    if via in ("Delete", "Backspace"):
        key = Qt.Key.Key_Delete if via == "Delete" else Qt.Key.Key_Backspace
        return lambda: press_on_table(scene, key)
    if via == "menu":
        install_fake_menus(monkeypatch)

        def _pick() -> None:
            menu = right_click(scene, rows[0])
            require(menu is not None, f"{entry.name}: no row menu")
            action = menu_action(menu, entry.remove_text)
            require(action is not None, f"{entry.name}: no {entry.remove_text} in {menu.texts()}")
            require(action.enabled, f"{entry.name}: {entry.remove_text} is disabled")
            action.triggered.emit()
            QApplication.processEvents()

        return _pick
    raise ValueError(via)


def remove(scene: Scene, rows: Sequence[int], via: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove ``rows`` the way ``via`` names; the questions are answered as already set up."""

    start_removal(scene, rows, via, monkeypatch)()
    # The dashboard redraws on its coalesced refresh, which a removal schedules.
    flush_dashboard(scene.window)
    QApplication.processEvents()


def status_message(scene: Scene) -> str:
    return scene.window.statusBar().currentMessage()


# ------------------------------------------------------------------- parameter dialogs

#: The texts of the button that configures the selected rows.
CONFIGURE_SELECTED_TEXTS = ("Configure selected parameters…", "Configure…")


def answer_parameter_dialogs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    on_open: Callable[[ParameterDialog], None] | None = None,
    accept: bool = True,
) -> list[ParameterDialog]:
    """Answer every parameter dialog with OK after changing a value; return each one opened.

    The farm count goes to 3 where the dialog has one, and the SCF energy
    tolerance (or, without one, the k-point grid) changes, so the rows the
    dialog applied to show it (:func:`configured_rows`). ``on_open`` sees each
    dialog first. With ``accept`` false the dialog answers Cancel after the change.
    """

    opened: list[ParameterDialog] = []

    def _exec(dialog: ParameterDialog) -> int:
        opened.append(dialog)
        if on_open is not None:
            on_open(dialog)
        farms = getattr(dialog, "_num_farms_spin", None)
        if farms is not None and farms.isEnabled():
            farms.setValue(3)
        values = dialog.collect_values

        def _changed() -> dict[str, object]:
            changed = dict(values())
            tolerance = changed.get("elec_energy_tol")
            if isinstance(tolerance, ValueWithUnit):
                changed["elec_energy_tol"] = ValueWithUnit(tolerance.value * 10, tolerance.unit)
            elif "kpoint_mp_grid" in changed:
                changed["kpoint_mp_grid"] = (5, 5, 5)
            return changed

        dialog.collect_values = _changed
        return QDialog.DialogCode.Accepted if accept else QDialog.DialogCode.Rejected

    monkeypatch.setattr(ParameterDialog, "exec", _exec)
    return opened


def configure_rows(scene: Scene, rows: Sequence[int]) -> None:
    """Open the parameter dialog for ``rows``: one row's own Configure, else Configure Selected."""

    control = row_control(scene, rows[0], "Configure") if len(rows) == 1 else None
    if control is not None:
        click(control)
        return
    select_rows(scene, rows)
    button = page_button(scene, *CONFIGURE_SELECTED_TEXTS)
    require(button is not None, f"{scene.entry.name} has no {CONFIGURE_SELECTED_TEXTS[0]}")
    click(button)


def configured_rows(scene: Scene) -> set[int]:
    """The rows a dialog from :func:`answer_parameter_dialogs` changed.

    Their Configure button reads ``Configured…`` (a locked row's reads so too,
    with an ``Inspect`` tooltip, and is left out), or their Farms cell reads 3.
    """

    table = scene.table
    farms = [
        column
        for column in range(table.columnCount())
        if "farm" in table.horizontalHeaderItem(column).text().casefold()
    ]
    rows = set()
    for row in range(table.rowCount()):
        control = row_control(scene, row, "Configure")
        if (
            control is not None
            and control.text() == "Configured…"
            and not control.toolTip().startswith("Inspect ")
        ):
            rows.add(row)
        if any((item := table.item(row, column)) and item.text() == "3" for column in farms):
            rows.add(row)
    return rows


def dialog_text(dialog: QWidget) -> str:
    """Every label's text in ``dialog``, as a screen reader would read it out."""

    return "\n".join(label.text() for label in dialog.findChildren(QLabel) if label.text())


def parameter_rows(dialog: ParameterDialog) -> list[str]:
    """The keyword of each parameter row the dialog shows, top to bottom."""

    return list(dialog._displayed_names())
