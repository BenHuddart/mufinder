"""Main window close, save, cluster-shutdown and shell lifecycle tests."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QFrame,
    QHeaderView,
    QLabel,
    QProgressDialog,
    QPushButton,
    QToolButton,
)

import mufinder.app.cluster_controller as cluster_controller_module
import mufinder.app.jobs_controller as jobs_controller_module
import mufinder.app.main_window as main_window_module
import mufinder.castep_io.schema as schema_module
from mufinder.app.main_window import MainWindow
from mufinder.app.page_layout import PageStack
from mufinder.app.project_navigator import PROJECT_HOME_ROUTE
from mufinder.domain.charge_states import MUON_RELAXATION_CALC_TYPES
from mufinder.domain.cluster import ClusterConfig
from mufinder.domain.enums import EndReason, JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import (
    CalculationDefinition,
    ComparisonTable,
    Job,
    MuonSite,
    Structure,
)
from mufinder.persistence import json_store
from mufinder.persistence.json_store import ProjectStore
from mufinder.services.cluster_runner import CheckTarget, ClusterJobRunner
from mufinder.services.cluster_submission_planner import ClusterSubmissionPlan
from mufinder.services.job_execution_controller import ClusterJobSubmission
from mufinder.services.job_file_cleanup import JobCleanupItem
from mufinder.services.job_monitoring import (
    CANCEL_NOT_SENT_MESSAGE,
    CANCEL_NOT_SENT_SOURCE,
    cancel_not_sent_to_cluster,
    check_now_reason,
)
from mufinder.services.magnetic_field_results import magnetic_field_results
from mufinder.services.magnetic_field_rows import add_manual_row, store_row_field_result
from mufinder.services.project_service import ProjectService
from mufinder.services.project_summary import StageStatus, summarize_project
from tests.support.cluster_ssh import FakeSSH
from tests.support.dashboard import row_actions
from tests.support.main_window import answer_new_project, select_route
from tests.support.qt import pump_until


# ---------------------------------------------------------------------------
# Shell construction, page stack, navigator, project home and geometry
# ---------------------------------------------------------------------------


def test_pages_are_built_in_the_attached_stack(qapp, monkeypatch) -> None:
    """Attaching a filled stack or a finished page restyles all its children."""

    initial_parents = {}
    add_widget = PageStack.addWidget

    def record_parents(stack, page):
        initial_parents[page] = (page.parentWidget(), stack.window())
        return add_widget(stack, page)

    monkeypatch.setattr(PageStack, "addWidget", record_parents)
    window = MainWindow()
    stack = window._main_stack
    for index in range(stack.count()):
        page = stack.widget(index)
        assert initial_parents[page] == (stack, window), type(page).__name__


def test_main_window_constructs_with_bundled_castep_catalog_fallback(qapp, tmp_path: Path) -> None:
    original_candidate_sources = schema_module._candidate_catalog_sources

    try:
        schema_module._candidate_catalog_sources = lambda: (
            schema_module.CatalogSourceInfo(
                path=tmp_path / "missing.json",
                origin="test_missing",
            ),
        )
        source = schema_module.refresh_keyword_catalog(allow_fallback=True)

        assert source is not None
        assert source.origin == "bundled_starter_catalog"

        window = MainWindow()
        assert window._convergence_view is not None
        assert window._kpoint_convergence_view is not None
        window.close()
    finally:
        schema_module._candidate_catalog_sources = original_candidate_sources
        schema_module.refresh_keyword_catalog(allow_fallback=True)


def test_main_window_shell_navigator_project_home_and_completion_wiring(
    main_window: MainWindow, tmp_path: Path
) -> None:
    """Dashboard dock, navigator panel, Project Home wiring, completion seals and project switch."""

    window = main_window

    # Job Dashboard dock and fixed-width columns.
    headers = [
        window._job_dashboard.table.horizontalHeaderItem(index).text()
        for index in range(window._job_dashboard.table.columnCount())
    ]
    assert headers == ["Job", "Stage", "Status", "Where", "Job ID", "Runtime", "Cores", "Action"]
    assert window._job_dashboard.table.property("squareTopCorners") == "true"
    header = window._job_dashboard.table.horizontalHeader()
    for column in range(window._job_dashboard.table.columnCount()):
        assert header.sectionResizeMode(column) == QHeaderView.ResizeMode.Fixed
    assert window.findChild(QDockWidget, "jobDashboardDock") is not None

    # Navigator custom panel header starts empty before a project opens.
    panel = window.findChild(QFrame, "projectTreePanel")
    title = window.findChild(QLabel, "projectTreePanelTitle")
    assert panel is not None and panel.minimumWidth() == 180
    assert window.findChild(QFrame, "projectTreePanelHeader") is not None
    assert window.findChild(QFrame, "projectTreePanelBody") is not None
    assert title is not None and title.text() == ""
    assert window.findChild(QToolButton, "projectHomeButton") is None

    # Loading a project updates the navigator header, Project Home and routes.
    service = ProjectService()
    doc = service.create_project(tmp_path / "shell.mufinder", "CoF2")
    window._document = doc
    window._refresh_ui_after_project_change()

    assert title.text() == "CoF2"
    assert title.toolTip() == "CoF2"
    assert [r.label for r in window._project_navigator.rows()[:4]] == [
        "Project Home",
        "Journal",
        "Photo album",
        "Prepare",
    ]
    assert window._main_stack.currentWidget() is window._home_page
    assert window._home_page.content_stack.currentWidget() is window._home_page.project_page
    assert window._project_navigator.current_route() == PROJECT_HOME_ROUTE

    # Project Home renders and wires its open-stage and journal actions without storing a stage key.
    home = window._home_page.project_home
    home.refresh()
    assert home.name_label.text() == "CoF2"
    assert home.stage_title.text() == "Host Structure"
    pixmap = QPixmap(960, 620)
    home.resize(960, 620)
    home.render(pixmap)
    assert not pixmap.isNull()

    home.journal_button.click()
    assert window._main_stack.currentWidget() is window._journal_view

    select_route(window, PROJECT_HOME_ROUTE)
    assert window._main_stack.currentWidget() is window._home_page
    assert window._project_navigator.active_route() is None

    home.open_stage_button.click()
    assert window._main_stack.currentWidget() is window._host_structure_view
    assert "project_home_stage" not in doc.ui_state

    # Workflow completion seals track project defaults, UEP, muon sites and muon relaxations.
    for route in (
        "host_structure",
        "convergence_cutoff",
        "convergence_kpoint",
        "pristine_relaxation",
    ):
        assert window._project_navigator.row(route).status is not StageStatus.COMPLETE

    host = Structure(
        label="Fe",
        lattice_vectors=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    row = add_manual_row(doc, (0.25, 0.25, 0.25), label="First row")
    store_row_field_result(
        doc,
        row.id,
        kind="commensurate",
        results=[{"site_label": "s1", "muon_position": [0.25, 0.25, 0.25], "magnitude_T": 0.4}],
    )
    doc.project.host_structure_id = host.id
    doc.project.recommended_cutoff_energy = 500.0
    doc.project.recommended_kpoint_grid = (2, 2, 2)
    doc.comparison_tables[uuid4()] = ComparisonTable(label="Comparison 1")
    doc.jobs[uuid4()] = Job(
        label="uep_PBE",
        workflow_stage=WorkflowStage.UEP,
        calc_type="castep_uep_source",
        status=JobStatus.COMPLETED,
    )
    doc.sites[uuid4()] = MuonSite(
        label="UEP Cluster 1",
        generation_method="uep_cluster",
        status="staged",
    )
    first_job = service.add_job(
        doc,
        label="Relax A",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=MUON_RELAXATION_CALC_TYPES["positive_muon"],
    )
    first_job.status = JobStatus.COMPLETED
    second_job = service.add_job(
        doc,
        label="Relax B",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=MUON_RELAXATION_CALC_TYPES["positive_muon"],
    )
    second_job.status = JobStatus.ACTIVE
    second_job.activity = JobActivity.QUEUED
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_muon_relaxation",
        parameters={
            "configuration": {
                "rows": [
                    {
                        "site_id": str(uuid4()),
                        "label": "Relax A",
                        "initial_fractional_position": [0.1, 0.2, 0.3],
                        "charge_state": "positive_muon",
                    },
                    {
                        "site_id": str(uuid4()),
                        "label": "Relax B",
                        "initial_fractional_position": [0.4, 0.5, 0.6],
                        "charge_state": "positive_muon",
                    },
                ]
            },
            "job_ids_by_label": {
                "positivemuon:Relax A": str(first_job.id),
                "positivemuon:Relax B": str(second_job.id),
            },
        },
    )
    doc.calculations[definition.id] = definition
    doc.ui_state[window._ACTIVE_MUON_RELAXATION_DEFINITION_KEY] = str(definition.id)
    window._refresh_jobs_table()
    window._refresh_muon_generation_table()
    window._refresh_navigator()

    for route in (
        "host_structure",
        "convergence_cutoff",
        "convergence_kpoint",
        "pristine_relaxation",
        "convergence",
        "uep",
        "muon_candidates",
    ):
        assert window._project_navigator.row(route).status is StageStatus.COMPLETE
    assert window._project_navigator.row("muon_relaxations").status is not StageStatus.COMPLETE

    second_job.status = JobStatus.COMPLETED
    window._refresh_navigator()
    assert window._project_navigator.row("muon_relaxations").status is StageStatus.COMPLETE
    summary = summarize_project(doc)
    assert summary.stage("uep").status == StageStatus.COMPLETE
    assert summary.stage("muon_candidates").status == StageStatus.COMPLETE

    # Switching to a fresh project clears magnetic field rows and leaks no results.
    assert window._magnetic_field_view.row_count() == 1
    second_doc = service.create_project(tmp_path / "second.mufinder", "Second")
    window._document = second_doc
    window._refresh_ui_after_project_change()
    assert window._magnetic_field_view.row_count() == 0
    assert magnetic_field_results(second_doc) == []


def test_main_window_persists_and_restores_geometry_via_qsettings(qapp) -> None:
    window = MainWindow()
    window.show()
    window.move(37, 41)
    qapp.processEvents()

    window.close()

    settings = window._settings
    saved = settings.value(window._MAIN_WINDOW_GEOMETRY_KEY)
    assert saved is not None

    reloaded_window = MainWindow()
    try:
        avail = reloaded_window.screen().availableGeometry()
        if (
            window.frameGeometry().width() <= avail.width()
            and window.frameGeometry().height() <= avail.height()
        ):
            assert reloaded_window.pos().x() == window.pos().x()
            assert reloaded_window.pos().y() == window.pos().y()
        else:
            frame = reloaded_window.frameGeometry()
            assert avail.left() <= frame.left()
            assert avail.top() <= frame.top()
    finally:
        reloaded_window.close()


# ---------------------------------------------------------------------------
# Close, unsaved-save prompts and cluster shutdown lifecycle
# ---------------------------------------------------------------------------


def test_main_window_close_tolerates_missing_relaxation_analysis_view(qapp) -> None:
    window = MainWindow()

    delattr(window, "_relaxation_analysis_view")

    window.close()

    assert window._shutting_down is True


@pytest.fixture
def visible_project_window(main_window: MainWindow, tmp_path: Path) -> Iterator[MainWindow]:
    """A shown window with a changed viewer choice, so closing it asks whether to save."""

    main_window._document = ProjectService().create_project(tmp_path / "close.mufinder", "Close")
    main_window._project_service.settle_ui_state(main_window._document)
    main_window._document.ui_state["changed_viewer_choice"] = True
    main_window.show()
    yield main_window
    main_window.hide()


def _fail_project_writes(monkeypatch: pytest.MonkeyPatch, exc: Exception) -> None:
    def _raise(*_args, **_kwargs) -> None:
        raise exc

    monkeypatch.setattr(ProjectStore, "write_json", _raise)


def _record_critical_messages(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    messages: list[tuple[str, str]] = []
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "critical",
        lambda _parent, title, text: messages.append((title, text)),
    )
    return messages


@pytest.mark.parametrize(
    "error",
    [
        OSError(28, "No space left on device"),
        PermissionError(13, "Permission denied"),
        ValueError("Project integrity check failed"),
    ],
    ids=["full-disk", "read-only-folder", "integrity-check"],
)
def test_failed_save_on_close_keeps_the_window_open_and_asks_again(
    visible_project_window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    answered_choices: list[dict[str, object]],
    error: Exception,
) -> None:
    window = visible_project_window
    messages = _record_critical_messages(monkeypatch)
    _fail_project_writes(monkeypatch, error)
    window._request_dashboard_flush(failure_message="Job finished, but autosave failed")

    assert window.close() is False

    assert window.isVisible()
    assert messages == [("Save blocked", str(error))]
    assert len(answered_choices) == 1
    assert window._shutting_down is False
    assert window._jobs.check_timer.isActive()
    assert window._dashboard_flush_pending is False
    assert window.statusBar().currentMessage() == "Job finished, but autosave failed"

    saved: list[object] = []
    monkeypatch.setattr(
        window._project_service, "save_project", lambda document: saved.append(document)
    )

    assert window.close() is True

    assert len(answered_choices) == 2
    assert saved == [window._document]
    assert window._shutting_down is True


def test_failed_save_on_close_shows_the_reason_and_keeps_the_saved_project(
    visible_project_window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    answered_choices: list[dict[str, object]],
) -> None:
    window = visible_project_window
    manifest = window._document.project_root / "project.json"
    earlier = manifest.read_bytes()
    messages = _record_critical_messages(monkeypatch)

    def _no_space(_descriptor: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(json_store.os, "fsync", _no_space)

    assert window.close() is False

    assert window.isVisible()
    assert [title for title, _text in messages[:1]] == ["Save blocked"]
    assert "No space left on device" in messages[0][1]
    assert manifest.read_bytes() == earlier
    assert len(answered_choices) == 1


def test_failed_save_on_close_leaves_uep_analysis_dialogs_open(
    visible_project_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = visible_project_window
    _record_critical_messages(monkeypatch)
    _fail_project_writes(monkeypatch, OSError(28, "No space left on device"))
    closed: list[bool] = []
    monkeypatch.setattr(
        window._uep_controller, "close_analysis_dialogs", lambda: closed.append(True)
    )

    assert window.close() is False
    assert closed == []

    monkeypatch.setattr(
        main_window_module.workflow_table_utils, "confirm_choice", lambda *_a, **_k: "discard"
    )
    assert window.close() is True
    assert closed == [True]


def test_dont_save_closes_without_writing_the_project(
    visible_project_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = visible_project_window
    messages = _record_critical_messages(monkeypatch)
    _fail_project_writes(monkeypatch, OSError(28, "No space left on device"))
    monkeypatch.setattr(
        main_window_module.workflow_table_utils, "confirm_choice", lambda *_a, **_k: "discard"
    )

    assert window.close() is True

    assert messages == []
    assert window._shutting_down is True


def test_cancelled_close_survives_a_failed_autosave(
    visible_project_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = visible_project_window
    _fail_project_writes(monkeypatch, OSError(28, "No space left on device"))
    window._request_dashboard_flush(failure_message="Job finished, but autosave failed")
    answers: list[str] = []

    def _cancel(*_args, **_kwargs) -> str:
        answers.append("cancel")
        return "cancel"

    monkeypatch.setattr(main_window_module.workflow_table_utils, "confirm_choice", _cancel)

    assert window.close() is False

    assert window.isVisible()
    assert window._shutting_down is False
    assert window.statusBar().currentMessage() == "Job finished, but autosave failed"

    assert window.close() is False
    assert len(answers) == 2

    monkeypatch.setattr(
        main_window_module.workflow_table_utils, "confirm_choice", lambda *_a, **_k: "discard"
    )
    assert window.close() is True


def test_cancelled_close_restarts_the_job_check(
    visible_project_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = visible_project_window
    monkeypatch.setattr(
        main_window_module.workflow_table_utils, "confirm_choice", lambda *_a, **_k: "cancel"
    )
    assert window._jobs.check_timer.isActive()

    assert window.close() is False

    assert window._jobs.check_timer.isActive()
    monkeypatch.setattr(
        main_window_module.workflow_table_utils, "confirm_choice", lambda *_a, **_k: "discard"
    )
    assert window.close() is True
    assert not window._jobs.check_timer.isActive()


@pytest.mark.parametrize(
    "error",
    [
        OSError(28, "No space left on device"),
        PermissionError(13, "Permission denied"),
        ValueError("Project integrity check failed"),
    ],
    ids=["full-disk", "read-only-folder", "integrity-check"],
)
def test_new_project_failure_shows_the_reason_and_keeps_the_open_project(
    main_window: MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    window = main_window
    current = ProjectService().create_project(tmp_path / "current.mufinder", "Current")
    window._document = current
    messages = _record_critical_messages(monkeypatch)
    answer_new_project(monkeypatch, "Fresh", location=tmp_path)
    _fail_project_writes(monkeypatch, error)

    window._new_project()

    assert messages == [("Project error", str(error))]
    assert window._document is current


class _StuckCluster:
    """A cluster whose next SSH call sticks until released or its connection is closed."""

    def __init__(self, window: MainWindow, *, frees_on_abort: bool) -> None:
        self.stalled = threading.Event()
        self.release = threading.Event()
        self.aborted = threading.Event()
        self.frees_on_abort = frees_on_abort
        self.runner = window._cluster_runner._runner
        cluster = self

        class _SSH(FakeSSH):
            def abort(self) -> None:
                cluster.aborted.set()
                if cluster.frees_on_abort:
                    cluster.release.set()

        self.runner._ssh = _SSH()

    def stick(self, result: object = None) -> object:
        self.stalled.set()
        self.release.wait(20.0)
        if self.aborted.is_set():
            raise ConnectionError("the SSH connection was closed")
        return result

    def finish(self, window: MainWindow) -> None:
        """Release the stuck call and let the worker thread end."""

        self.release.set()
        assert window._cluster_runner._thread.wait(5000)


def _quick_cluster_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cluster_controller_module, "SHUTDOWN_GRACE_SECONDS", 0.2)
    monkeypatch.setattr(cluster_controller_module, "SHUTDOWN_ABORT_SECONDS", 0.3)


def _record_busy_dialogs(seen: list[tuple[str, str]]) -> QTimer:
    def look() -> None:
        for widget in QApplication.topLevelWidgets():
            if isinstance(widget, QProgressDialog) and widget.isVisible():
                seen.append((widget.windowTitle(), widget.labelText()))

    timer = QTimer()
    timer.setInterval(20)
    timer.timeout.connect(look)
    timer.start()
    return timer


@pytest.mark.parametrize("frees_on_abort", [True, False], ids=["freed", "still-stuck"])
def test_closing_while_a_cluster_check_is_stuck_closes_within_the_time_limit(
    visible_project_window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    frees_on_abort: bool,
) -> None:
    window = visible_project_window
    _quick_cluster_shutdown(monkeypatch)
    monkeypatch.setattr(
        main_window_module.workflow_table_utils, "confirm_choice", lambda *_a, **_k: "discard"
    )
    cluster = _StuckCluster(window, frees_on_abort=frees_on_abort)
    cluster.runner._scheduler = SimpleNamespace(
        status=lambda _ssh, _ids: cluster.stick({}), history=lambda _ssh, _ids: {}
    )
    target = CheckTarget(
        job_id=uuid4(),
        remote_job_id="4242",
        remote_dir="/remote/job",
        seed_name="job",
        local_output_dir=window._document.project_root,
    )
    window._cluster_runner.check_jobs([target])
    assert cluster.stalled.wait(2.0)
    dialogs: list[tuple[str, str]] = []
    probe = _record_busy_dialogs(dialogs)

    started = time.monotonic()
    try:
        assert window.close() is True
        elapsed = time.monotonic() - started
    finally:
        probe.stop()

    assert elapsed < 3.0
    assert cluster.aborted.is_set()
    if not frees_on_abort:
        assert ("Closing", "Closing the cluster connection…") in dialogs
    assert cluster_controller_module.worker_threads_abandoned() is not frees_on_abort
    cluster.finish(window)
    assert not cluster_controller_module.worker_threads_abandoned()


def _prepared_cluster_jobs(window: MainWindow, labels: list[str]) -> tuple[list, dict]:
    """Jobs prepared for a cluster submission, and the batch items the worker submits."""

    service = window._project_service
    items: list[dict[str, object]] = []
    prepared_by_job: dict = {}
    jobs = [
        service.add_job(
            window._document,
            label=label,
            workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
            calc_type="castep_convergence_cutoff",
            execution_target="alpha",
        )
        for label in labels
    ]
    service.save_project(window._document)
    for label, job in zip(labels, jobs, strict=True):
        prepared = window._job_execution.prepare_cluster_submission(
            ClusterJobSubmission(
                job=job,
                output_dir=window._document.project_root / label,
                seed_name=label,
                remote_target=f"/remote/{label}",
                execution_target="alpha",
                num_processes=1,
                walltime="01:00:00",
                working_directory="/remote",
                template_script_path="",
                cores_per_node=1,
            )
        )
        assert prepared is not None
        prepared_by_job[job.id] = prepared
        items.append({"job_id": job.id, "label": label, "submit_kwargs": prepared.submit_kwargs})
    return items, prepared_by_job


_CUT_OFF_NOTE = "Its submission was cut off while MuFinder was closing; it may be running on alpha."


def _saved_job(window: MainWindow, label: str) -> Job:
    saved = ProjectService().load_project(window._document.project_root)
    return next(job for job in saved.jobs.values() if job.label == label)


@pytest.mark.parametrize(
    ("ending", "answer", "sent_first"),
    [
        ("answered", "nothing", False),
        ("answered", "save", False),
        ("answered", "discard", False),
        ("cancelling", "nothing", False),
        ("cancelling", "save", False),
        ("cancelling", "discard", False),
        ("cancelling-cancel-failed", "save", False),
        ("cancelling-cancel-timed-out", "save", False),
        ("cancelling-cut-off", "save", False),
        ("removed-in-flight-cancelling", "discard", False),
        ("at-question", "discard", False),
        ("cancelled-at-question", "save", False),
        ("cancelled-at-question", "discard", False),
        ("cancelled-at-question-cancel-failed", "save", False),
        ("removed-in-flight-at-question", "discard", False),
        ("freed", "nothing", False),
        ("freed", "nothing", True),
        ("freed", "save", True),
        ("freed", "discard", False),
        ("freed", "discard", True),
        ("still-stuck", "nothing", False),
        ("still-stuck", "save", True),
        ("still-stuck", "discard", False),
    ],
)
def test_closing_during_a_cluster_submission_saves_what_each_job_became(
    visible_project_window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
    answer: str,
    sent_first: bool,
) -> None:
    window = visible_project_window
    window._document.ui_state.pop("changed_viewer_choice")
    _quick_cluster_shutdown(monkeypatch)
    frees_on_abort = ending in ("freed", "cancelling-cancel-timed-out", "cancelling-cut-off")
    cluster = _StuckCluster(window, frees_on_abort=frees_on_abort)
    cancelled_remote_ids: list[str] = []
    cancel_stalled = threading.Event()
    cancel_release = threading.Event()
    if ending == "cancelling-cancel-timed-out":
        orig_abort = cluster.runner._ssh.abort

        def abort_cancel() -> None:
            cancel_release.set()
            orig_abort()

        cluster.runner._ssh.abort = abort_cancel

    def scheduler_cancel(_ssh, remote_job_id: str) -> None:
        cancelled_remote_ids.append(remote_job_id)
        if ending in ("cancelling-cancel-failed", "cancelled-at-question-cancel-failed"):
            raise RuntimeError(f"scancel refused {remote_job_id}")
        if ending == "cancelling-cancel-timed-out":
            cancel_stalled.set()
            cancel_release.wait(20.0)
            raise ConnectionError("the SSH connection was closed")

    cluster.runner._config = ClusterConfig(name="alpha", hostname="alpha.invalid")
    cluster.runner._scheduler = SimpleNamespace(cancel=scheduler_cancel)

    if ending in (
        "answered",
        "cancelling",
        "cancelling-cancel-failed",
        "removed-in-flight-cancelling",
    ):
        monkeypatch.setattr(cluster_controller_module, "SHUTDOWN_GRACE_SECONDS", 5.0)
    if ending in (
        "answered",
        "cancelling",
        "cancelling-cancel-failed",
        "cancelling-cancel-timed-out",
        "removed-in-flight-cancelling",
    ):
        closing_wait = window._closing_wait

        def answering_wait() -> Callable[[threading.Event, float], bool]:
            wait = closing_wait()

            def answer_then_wait(stopped: threading.Event, seconds: float) -> bool:
                cluster.release.set()
                return wait(stopped, seconds)

            return answer_then_wait

        monkeypatch.setattr(window, "_closing_wait", answering_wait)
    submits: list[str] = []

    def submit(**_kwargs) -> object:
        submits.append("submit")
        if sent_first and len(submits) == 1:
            return "4241"
        return cluster.stick("4242")

    monkeypatch.setattr(cluster.runner, "submit", submit)
    removed_endings = ("removed-in-flight-cancelling", "removed-in-flight-at-question")
    if ending in removed_endings:
        labels = ["in_hand"]
    else:
        labels = ["sent", "in_hand", "not_reached"] if sent_first else ["in_hand", "not_reached"]
    items, prepared_by_job = _prepared_cluster_jobs(window, labels)
    asked: list[str] = []
    at_question_endings = (
        "at-question",
        "cancelled-at-question",
        "cancelled-at-question-cancel-failed",
        "removed-in-flight-at-question",
    )
    cancel_endings = (
        "cancelling",
        "cancelling-cancel-failed",
        "cancelling-cancel-timed-out",
        "cancelling-cut-off",
        "cancelled-at-question",
        "cancelled-at-question-cancel-failed",
    )

    def answer_question(*_args, **_kwargs) -> str:
        asked.append(answer)
        if ending in at_question_endings:
            cluster.release.set()
            assert pump_until(lambda: not window._cluster_runner._batches, timeout=5.0)
        return answer

    if answer != "nothing":
        window._document.ui_state["unrelated_edit"] = True
        monkeypatch.setattr(
            main_window_module.workflow_table_utils, "confirm_choice", answer_question
        )
    after_close: list = []

    def close_while_stuck() -> None:
        if not cluster.stalled.is_set():
            QTimer.singleShot(10, close_while_stuck)
            return
        if ending in cancel_endings:
            _dismiss(_visible_progress_dialog(), "cancel")
            assert _visible_progress_dialog().labelText() == "Cancelling…"
        elif ending in removed_endings:
            in_hand_job = next(
                job for job in window._document.jobs.values() if job.label == "in_hand"
            )
            window._jobs.cancel_jobs([in_hand_job], removing_rows=1)
            window._job_file_cleanup.execute(
                [JobCleanupItem(label=in_hand_job.label, jobs=(in_hand_job,))],
                choose_disposition=lambda _item: "delete",
                stop_on_error=True,
                wait_for={in_hand_job.id},
            )
            # Row removal persists the waiting removal (active/submitting) to disk
            # before the user makes an unrelated edit and closes with Don't save.
            window._document.ui_state.pop("unrelated_edit", None)
            window._project_service.save_project(window._document)
            window._document.ui_state["unrelated_edit"] = True
        assert window.close() is True
        after_close.append(ProjectService().load_project(window._document.project_root))
        if ending == "still-stuck":
            window._cluster_runner.blockSignals(False)
            window._cluster_runner._tasks.blockSignals(False)
            cluster.release.set()

    QTimer.singleShot(0, close_while_stuck)
    submitted, failed, _cancels = window._jobs._run_cluster_submit_batch(items, prepared_by_job)
    monkeypatch.setattr(jobs_controller_module, "show_detailed_warning", lambda *_a, **_k: None)
    window._jobs._report_cluster_submission(
        ClusterSubmissionPlan(),
        submitted_jobs=submitted,
        failed_submit=failed,
        labels=labels,
        cluster_name="alpha",
        success_message=None,
        jobs_changed=True,
    )
    reopened = ProjectService().load_project(window._document.project_root)
    on_disk = {job.label: job for job in reopened.jobs.values()}

    assert asked == ([] if answer == "nothing" else [answer])
    assert ("unrelated_edit" in after_close[0].ui_state) is (answer == "save")
    assert ("unrelated_edit" in reopened.ui_state) is (answer == "save")
    if ending in removed_endings:
        assert cancelled_remote_ids == ["4242"]
        assert "in_hand" not in {job.label for job in after_close[0].jobs.values()}
        assert "in_hand" not in on_disk
        assert not after_close[0].runs and not reopened.runs
        assert reopened.integrity_warnings == []
        cluster.finish(window)
        return
    not_reached = on_disk["not_reached"]
    if ending == "at-question":
        assert not_reached.remote_job_id == "4242"
    elif answer == "discard":
        assert not_reached.status == JobStatus.DEFINED
    elif ending in cancel_endings:
        assert (not_reached.status, not_reached.end_reason, not_reached.error_message) == (
            JobStatus.ENDED,
            EndReason.CANCELLED,
            None,
        )
    else:
        assert not_reached.status == JobStatus.ENDED
        assert not_reached.end_reason == EndReason.SUBMISSION
        assert not_reached.error_message == cluster_controller_module.CLOSED_BEFORE_SUBMITTING
    if sent_first:
        sent = on_disk["sent"]
        assert (sent.status, sent.activity, sent.remote_job_id) == (
            JobStatus.ACTIVE,
            JobActivity.QUEUED,
            "4241",
        )
    in_hand = on_disk["in_hand"]
    if ending != "at-question":
        assert {job.label: job for job in after_close[0].jobs.values()}["in_hand"] == in_hand
    if ending in ("answered", "at-question"):
        assert (in_hand.status, in_hand.activity) == (JobStatus.ACTIVE, JobActivity.QUEUED)
        assert in_hand.remote_job_id == "4242"
        assert cancelled_remote_ids == []
    elif ending in ("cancelling", "cancelled-at-question"):
        assert cancelled_remote_ids == ["4242"]
        assert (in_hand.status, in_hand.end_reason, in_hand.remote_job_id) == (
            JobStatus.ENDED,
            EndReason.CANCELLED,
            "4242",
        )
        assert not cancel_not_sent_to_cluster(in_hand)
    elif ending in (
        "cancelling-cancel-failed",
        "cancelling-cancel-timed-out",
        "cancelled-at-question-cancel-failed",
    ):
        assert cancelled_remote_ids == ["4242"]
        assert (in_hand.status, in_hand.end_reason, in_hand.remote_job_id) == (
            JobStatus.ENDED,
            EndReason.CANCELLED,
            "4242",
        )
        assert cancel_not_sent_to_cluster(in_hand)
        assert (in_hand.last_status_source, in_hand.last_status_message) == (
            CANCEL_NOT_SENT_SOURCE,
            CANCEL_NOT_SENT_MESSAGE,
        )
        assert "alpha was not told" in check_now_reason(in_hand)
        if ending == "cancelling-cancel-timed-out":
            assert cancel_stalled.is_set()
    else:
        assert (in_hand.status, in_hand.activity) == (JobStatus.ACTIVE, JobActivity.SUBMITTING)
        assert not in_hand.remote_job_id
        assert in_hand.last_status_message == _CUT_OFF_NOTE
    if (
        ending
        in (
            "cancelling",
            "cancelling-cancel-failed",
            "cancelling-cancel-timed-out",
            "cancelled-at-question",
            "cancelled-at-question-cancel-failed",
        )
        and answer != "discard"
    ):
        in_hand_events = [
            record.action
            for record in reopened.provenance
            if record.job_id == in_hand.id or str(in_hand.id) in str(record.parameters)
        ]
        assert in_hand_events == ["submit_jobs", "job_cancelled"]
        submit_records = [
            record for record in reopened.provenance if record.action == "submit_jobs"
        ]
        assert len(submit_records) == 1
        assert submit_records[0].parameters["jobs"][0]["remote_job_id"] == "4242"
    cluster.finish(window)


def _visible_progress_dialog() -> QProgressDialog:
    return next(
        widget
        for widget in QApplication.topLevelWidgets()
        if isinstance(widget, QProgressDialog) and widget.isVisible()
    )


def _project_routes_taken(window: MainWindow, opened: list[str], created: list[str]) -> set[str]:
    """Press Ctrl+O and Ctrl+N and click the File menu as the window system delivers them."""

    taken: set[str] = set()
    window.activateWindow()
    QApplication.processEvents()
    handle = window.windowHandle()
    for name, key, asked in (("open", Qt.Key.Key_O, opened), ("new", Qt.Key.Key_N, created)):
        before = len(asked)
        QTest.keyClick(handle, key, Qt.KeyboardModifier.ControlModifier)
        QApplication.processEvents()
        if len(asked) > before:
            taken.add(name)
    bar = window.menuBar()
    file_menu = bar.mapTo(window, bar.actionGeometry(bar.actions()[0]).center())
    QTest.mouseClick(handle, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, file_menu)
    QApplication.processEvents()
    if (popup := QApplication.activePopupWidget()) is not None:
        taken.add("file menu")
        popup.close()
    return taken


def _dismiss(dialog: QProgressDialog, how: str) -> None:
    """Press Escape or the Cancel key on ``dialog``, or click its Cancel button."""

    if how in ("escape", "cancel key"):
        key = Qt.Key.Key_Escape if how == "escape" else Qt.Key.Key_Cancel
        QTest.keyClick(dialog.windowHandle(), key)
    else:
        button = dialog.findChild(QPushButton)
        point = button.mapTo(dialog, button.rect().center())
        QTest.mouseClick(
            dialog.windowHandle(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point
        )
    QApplication.processEvents()


@pytest.mark.parametrize(
    ("wait", "how"),
    [
        ("submission", "escape"),
        ("submission", "cancel"),
        ("submission", "cancel key"),
        ("folder check", "escape"),
        ("folder check", "cancel key"),
    ],
)
def test_a_cluster_submission_holds_its_project_until_its_wait_ends(
    visible_project_window: MainWindow, monkeypatch: pytest.MonkeyPatch, wait: str, how: str
) -> None:
    window = visible_project_window
    document = window._document
    opened: list[str] = []
    monkeypatch.setattr(
        window._file_dialogs, "get_existing_directory", lambda **_k: opened.append("open") or ""
    )
    created = answer_new_project(monkeypatch, "Other", accept=False)
    assert _project_routes_taken(window, opened, created) == {"open", "new", "file menu"}

    cluster = _StuckCluster(window, frees_on_abort=True)
    monkeypatch.setattr(cluster.runner, "submit", lambda **_kwargs: cluster.stick("4242"))
    monkeypatch.setattr(cluster.runner, "remote_directory_exists", lambda _d: cluster.stick(False))
    items, prepared_by_job = _prepared_cluster_jobs(window, ["in_hand", "not_reached"])
    seen: dict[str, object] = {}

    def dismiss_when_stuck() -> None:
        if not cluster.stalled.is_set():
            return
        poll.stop()
        dialog = _visible_progress_dialog()
        _dismiss(dialog, how)
        seen["label"] = dialog.labelText()
        seen["shown"] = dialog.isVisible()
        button = dialog.findChild(QPushButton)
        seen["cancel enabled"] = button is not None and button.isVisible() and button.isEnabled()
        _dismiss(dialog, "escape")
        seen["taken"] = _project_routes_taken(window, opened, created)
        cluster.release.set()

    poll = QTimer()
    poll.setInterval(10)
    poll.timeout.connect(dismiss_when_stuck)
    poll.start()
    try:
        if wait == "folder check":
            result = window._jobs._await_remote_dir_check([(uuid4(), "/remote/in_hand")])
            assert result == {"existing": [], "errors": {}}
        else:
            submitted, failed, cancels = window._jobs._run_cluster_submit_batch(
                items, prepared_by_job
            )
    finally:
        poll.stop()
        cluster.release.set()

    assert seen["taken"] == set(), seen
    assert seen["shown"] is True
    assert window._document is document
    if wait == "folder check":
        assert seen["label"] == "Checking existing remote job directories…"
        return
    assert (seen["label"], seen["cancel enabled"]) == ("Cancelling…", False)
    in_hand = next(job for job in document.jobs.values() if job.label == "in_hand")
    assert [job.label for job in submitted] == ["in_hand"]
    assert cancels == [(in_hand.id, "4242", "alpha")]
    monkeypatch.setattr(jobs_controller_module, "show_detailed_warning", lambda *_a, **_k: None)
    window._jobs._report_cluster_submission(
        ClusterSubmissionPlan(),
        submitted_jobs=submitted,
        failed_submit=failed,
        labels=["in_hand", "not_reached"],
        cluster_name="alpha",
        success_message=None,
        jobs_changed=True,
    )
    on_disk = _saved_job(window, "in_hand")
    assert (on_disk.status, on_disk.activity, on_disk.remote_job_id) == (
        JobStatus.ACTIVE,
        JobActivity.QUEUED,
        "4242",
    )
    assert _saved_job(window, "not_reached").end_reason == EndReason.CANCELLED


_COMPLETE_OUTPUT = Path(__file__).parents[2] / "fixtures" / "uep" / "Si2.castep"


def _fast_submission_watchdog(monkeypatch: pytest.MonkeyPatch, stalled: threading.Event) -> None:
    deadline = time.monotonic() + 2.0

    class _FastTimer(jobs_controller_module.QTimer):
        def setInterval(self, _msec: int) -> None:  # noqa: N802 - Qt API naming
            super().setInterval(10)

        def timerEvent(self, event) -> None:  # noqa: N802 - Qt API naming
            # Give the worker time to enter the stuck call, even if progress restarts the timer.
            if stalled.is_set() or time.monotonic() >= deadline:
                super().timerEvent(event)

    monkeypatch.setattr(jobs_controller_module, "QTimer", _FastTimer)


def _status_tooltip(window: MainWindow, label: str) -> str:
    window._refresh_jobs_table()
    table = window._job_dashboard.table
    for row in range(table.rowCount()):
        job_id = window._job_dashboard.job_id_at_row(row)
        if window._document.jobs[job_id].label == label:
            return table.item(row, window._job_dashboard.STATUS_COLUMN).toolTip()
    raise AssertionError(f"no dashboard row for {label}")


def _connect_simulated_cluster(window: MainWindow, monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Connect ``window`` to a simulated 'alpha' whose checks run on the GUI thread."""

    runner = ClusterJobRunner()
    runner._ssh = FakeSSH()
    runner._scheduler = SimpleNamespace(status=lambda _ssh, _ids: {}, history=lambda _ssh, _ids: {})
    runner._config = ClusterConfig(name="alpha", hostname="alpha.invalid")
    runner.job_checked.connect(window._jobs._on_cluster_job_checked)
    runner.queue_checked.connect(window._jobs._on_cluster_queue_checked)
    monkeypatch.setattr(
        window._cluster_runner,
        "check_jobs",
        lambda targets, **kwargs: (
            runner.check_jobs(list(targets), refresh=kwargs.get("refresh", False)) or True
        ),
    )
    execution = window._job_execution
    monkeypatch.setattr(
        execution, "_job_output_directory", lambda job: tmp_path / "out" / job.label
    )
    monkeypatch.setattr(execution, "_job_seed_name", lambda job: job.label)
    window._cluster_runner._connected = True
    window._cluster_runner._connected_cluster_name = "alpha"
    return runner._ssh


@pytest.mark.parametrize("frees_on_abort", [True, False], ids=["freed", "still-stuck"])
def test_closing_cuts_off_a_submission_the_dialog_gave_up_on_and_notes_it_on_the_job(
    visible_project_window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    frees_on_abort: bool,
) -> None:
    window = visible_project_window
    window._document.ui_state.pop("changed_viewer_choice")
    project_root = window._document.project_root
    _quick_cluster_shutdown(monkeypatch)
    cluster = _StuckCluster(window, frees_on_abort=frees_on_abort)
    monkeypatch.setattr(cluster.runner, "submit", lambda **_kwargs: cluster.stick("4242"))
    items, prepared_by_job = _prepared_cluster_jobs(window, ["in_hand"])

    try:
        with monkeypatch.context() as watchdog_patch:
            _fast_submission_watchdog(watchdog_patch, cluster.stalled)
            _submitted, failed, _cancels = window._jobs._run_cluster_submit_batch(
                items, prepared_by_job
            )
        assert failed[-1].startswith("- Cluster submission stopped responding")
        assert cluster.stalled.is_set()
        assert window.close() is True
        cluster.finish(window)
    finally:
        cluster.release.set()

    saved = _saved_job(window, "in_hand")
    assert (saved.status, saved.end_reason) == (JobStatus.ENDED, EndReason.CANCELLED)
    assert saved.error_message == _CUT_OFF_NOTE
    assert saved.last_status_message == _CUT_OFF_NOTE
    assert saved.remote_directory == "/remote/in_hand"
    assert not saved.remote_job_id

    reopened = MainWindow()
    try:
        assert reopened.open_project(project_root)
        assert _CUT_OFF_NOTE in " ".join(_status_tooltip(reopened, "in_hand").split())
        assert row_actions(reopened, 0)[1] == "Check now"
        ssh = _connect_simulated_cluster(reopened, monkeypatch, tmp_path)
        ssh.remote_files["/remote/in_hand/in_hand.castep"] = _COMPLETE_OUTPUT.read_bytes()
        (tmp_path / "out" / "in_hand").mkdir(parents=True)
        reopened._refresh_jobs_table()
        reopened._jobs.sync_cluster_status_widgets()
        reopened._jobs._on_refresh_cluster_queue()
        job = next(job for job in reopened._document.jobs.values() if job.label == "in_hand")
        assert job.status == JobStatus.COMPLETED
    finally:
        reopened._document = None
        reopened.close()


def test_every_project_write_is_finished_before_a_close_that_gave_up_returns(
    visible_project_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = visible_project_window
    window._document.ui_state.pop("changed_viewer_choice")
    _quick_cluster_shutdown(monkeypatch)
    cluster = _StuckCluster(window, frees_on_abort=False)
    monkeypatch.setattr(cluster.runner, "submit", lambda **_kwargs: cluster.stick("4242"))
    items, prepared_by_job = _prepared_cluster_jobs(window, ["in_hand", "not_reached"])
    writes: list[tuple[str, threading.Thread]] = []
    write_json = ProjectStore.write_json

    def recording_write(store, path, payload) -> None:
        write_json(store, path, payload)
        writes.append(("written", threading.current_thread()))

    monkeypatch.setattr(ProjectStore, "write_json", recording_write)
    closed_at: list[int] = []

    def close_while_stuck() -> None:
        if not cluster.stalled.is_set():
            QTimer.singleShot(10, close_while_stuck)
            return
        assert window.close() is True
        closed_at.append(len(writes))
        assert cluster_controller_module.worker_threads_abandoned()
        window._cluster_runner.blockSignals(False)
        window._cluster_runner._tasks.blockSignals(False)
        cluster.release.set()

    QTimer.singleShot(0, close_while_stuck)
    window._jobs._run_cluster_submit_batch(items, prepared_by_job)
    cluster.finish(window)
    QApplication.processEvents()

    assert closed_at and closed_at[0] > 0
    assert len(writes) == closed_at[0]
    assert all(thread is threading.main_thread() for _note, thread in writes)
    root = window._document.project_root
    assert not list(root.rglob("*.tmp"))
    assert _saved_job(window, "not_reached").end_reason == EndReason.SUBMISSION


def test_a_cut_off_submission_keeps_its_note_through_the_next_open(
    visible_project_window: MainWindow, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    window = visible_project_window
    window._document.ui_state.pop("changed_viewer_choice")
    project_root = window._document.project_root
    _quick_cluster_shutdown(monkeypatch)
    cluster = _StuckCluster(window, frees_on_abort=True)
    monkeypatch.setattr(cluster.runner, "submit", lambda **_kwargs: cluster.stick("4242"))
    items, prepared_by_job = _prepared_cluster_jobs(window, ["in_hand"])

    def close_while_stuck() -> None:
        if not cluster.stalled.is_set():
            QTimer.singleShot(10, close_while_stuck)
            return
        assert window.close() is True

    QTimer.singleShot(0, close_while_stuck)
    window._jobs._run_cluster_submit_batch(items, prepared_by_job)
    cluster.finish(window)

    saved = _saved_job(window, "in_hand")
    assert (saved.status, saved.activity) == (JobStatus.ACTIVE, JobActivity.SUBMITTING)
    assert saved.last_status_message == _CUT_OFF_NOTE

    reopened = MainWindow()
    try:
        assert reopened.open_project(project_root)
        _connect_simulated_cluster(reopened, monkeypatch, tmp_path)
        reopened._jobs.check_jobs()
        tooltip = _status_tooltip(reopened, "in_hand")
        assert _CUT_OFF_NOTE in " ".join(tooltip.split())
        assert "no scheduler job ID was recorded" in tooltip
        assert row_actions(reopened, 0)[1] == "Check now"
    finally:
        reopened._document = None
        reopened.close()


def test_close_without_a_prompt_survives_a_failed_autosave(
    main_window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    window._document = ProjectService().create_project(tmp_path / "hidden.mufinder", "Hidden")
    _fail_project_writes(monkeypatch, OSError(28, "No space left on device"))
    window._request_dashboard_flush(failure_message="Job finished, but autosave failed")

    window.close()

    assert window._dashboard_flush_pending is False
    assert window._shutting_down is True


@pytest.mark.parametrize(
    "error",
    [OSError(28, "No space left on device"), ValueError("Project integrity check failed")],
    ids=["os-error", "integrity-check"],
)
def test_failed_save_action_shows_the_failed_save_message(
    main_window: MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    window = main_window
    window._document = ProjectService().create_project(tmp_path / "save.mufinder", "Save")
    messages = _record_critical_messages(monkeypatch)
    _fail_project_writes(monkeypatch, error)
    window._request_dashboard_flush(failure_message="Job finished, but autosave failed")

    window._save_project()

    assert messages == [("Save blocked", str(error))]
    assert window.statusBar().currentMessage() != "Project saved"
    assert window._dashboard_flush_pending is True
    assert window._dashboard_flush_timer.isActive()


def test_save_action_subsumes_a_pending_dashboard_flush(
    main_window: MainWindow, tmp_path: Path
) -> None:
    window = main_window
    window._document = ProjectService().create_project(tmp_path / "save.mufinder", "Save")
    window._request_dashboard_flush(failure_message="Job finished, but autosave failed")

    window._save_project()

    assert window.statusBar().currentMessage() == "Project saved"
    assert window._dashboard_flush_pending is False
    assert not window._dashboard_flush_timer.isActive()
