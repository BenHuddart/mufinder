"""Tests for unexpected user-action error reporting and the unhandled-exception hook."""

from __future__ import annotations

import logging
from pathlib import Path
import sys
import threading

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication, QPushButton, QWidget
import pytest

from mufinder.app import action_errors, workflow_table_utils
from mufinder.app.blocking_call import BlockingCallCancelled
from mufinder.app.workflow_table_utils import (
    RowMenuAction,
    bind_delete_shortcuts,
    open_row_context_menu,
)
from tests.support.job_tables import JOB_TABLES, open_job_table
from tests.support.qt import answer_next_message_box, pump_until, select_table_rows
from tests.support.row_menu import install_fake_menu

GUIDANCE = action_errors.UNEXPECTED_ERROR_GUIDANCE


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Run local", "running 'Run local'"),
        ("&Open project…", "running 'Open project'"),
        ("Cancel (2 of 5)", "running 'Cancel'"),
        ("Save && close…", "running 'Save & close'"),
        ("   …  ", "running the action"),
    ],
)
def test_action_label_from_text_normalises_qt_labels(raw: str, expected: str) -> None:
    assert action_errors.action_label_from_text(raw) == expected


def test_run_guarded_action_reports_error_logs_traceback_and_recovers(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    shown: list[tuple[object, str, str, tuple[str, ...], str]] = []

    def fake_warning(parent, title, summary, checks=(), details=None):
        shown.append((parent, title, summary, tuple(checks), details or ""))

    monkeypatch.setattr("mufinder.app.cluster_ui_utils.show_detailed_warning", fake_warning)

    parent = QWidget()

    def boom() -> int:
        raise RuntimeError("kaboom")

    with caplog.at_level(logging.ERROR):
        result = action_errors.run_guarded_action("testing an action", boom, parent=parent)

    assert result is None
    assert len(shown) == 1
    recorded_parent, title, summary, checks, details = shown[0]
    assert recorded_parent is parent
    assert title == "Unexpected error"
    assert summary == (
        "An unexpected error occurred while testing an action. The action did not complete, "
        "and MuFinder remains usable."
    )
    assert checks == ()
    assert "RuntimeError: kaboom" in details
    assert "Traceback (most recent call last):" in details
    assert any(
        "testing an action" in record.getMessage() and record.exc_info is not None
        for record in caplog.records
    )

    # Subsequent calls continue working normally.
    assert action_errors.run_guarded_action("testing an action", lambda: 42, parent=parent) == 42


def test_report_unexpected_action_error_ignores_blocking_call_cancelled(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    shown: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        "mufinder.app.cluster_ui_utils.show_detailed_warning",
        lambda *args, **kwargs: shown.append((args, kwargs)),
    )

    with caplog.at_level(logging.ERROR):
        result = action_errors.run_guarded_action(
            "running a cancellable call",
            lambda: (_ for _ in ()).throw(BlockingCallCancelled()),
        )

    assert result is None
    assert shown == []
    assert caplog.records == []


def test_report_unexpected_action_error_reentrancy_guard_blocks_stacked_dialogs(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    shown: list[str] = []

    def reentrant_warning(_parent, _title, message, **_kwargs):
        shown.append(message)
        # Simulate a second unexpected error while the first dialog is open.
        action_errors.report_unexpected_action_error(
            "handling a nested error", ValueError("second")
        )

    monkeypatch.setattr("mufinder.app.cluster_ui_utils.show_detailed_warning", reentrant_warning)

    with caplog.at_level(logging.ERROR):
        action_errors.report_unexpected_action_error(
            "handling the first error", RuntimeError("first")
        )

    assert shown == [f"An unexpected error occurred while handling the first error. {GUIDANCE}"]
    assert len(caplog.records) == 2


def test_report_unexpected_action_error_on_worker_thread_logs_without_touching_widgets(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    shown: list[str] = []
    monkeypatch.setattr(
        "mufinder.app.cluster_ui_utils.show_detailed_warning",
        lambda _parent, _title, message, *_args, **_kwargs: shown.append(message),
    )

    def worker() -> None:
        action_errors.report_unexpected_action_error(
            "running background work", RuntimeError("off-thread")
        )

    with caplog.at_level(logging.ERROR):
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join(timeout=5.0)

    assert not thread.is_alive()
    assert shown == []
    assert any("running background work" in record.getMessage() for record in caplog.records)


def test_install_unexpected_error_hook_catches_qt_slot_exception_and_restores_hook(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    original_hook = sys.excepthook
    shown: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "mufinder.app.cluster_ui_utils.show_detailed_warning",
        lambda _parent, title, message, *_args, **_kwargs: shown.append((title, message)),
    )

    hook = action_errors.install_unexpected_error_hook(qapp)
    try:
        button = QPushButton("Trigger")
        calls = {"count": 0}

        def on_click() -> None:
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("unguarded slot failed")

        button.clicked.connect(on_click)
        with caplog.at_level(logging.ERROR):
            button.click()
            QApplication.processEvents()

        assert shown == [("Unexpected error", f"An unexpected error occurred. {GUIDANCE}")]
        assert any(record.exc_info is not None for record in caplog.records)

        # A later click still runs cleanly.
        button.click()
        QApplication.processEvents()
        assert calls["count"] == 2
    finally:
        hook.uninstall()

    assert sys.excepthook is original_hook


def test_unexpected_error_hook_passes_keyboard_interrupt_to_previous_hook(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forwarded: list[type[BaseException]] = []
    monkeypatch.setattr(sys, "excepthook", lambda exc_type, _val, _tb: forwarded.append(exc_type))
    hook = action_errors.install_unexpected_error_hook(qapp)
    try:
        sys.excepthook(KeyboardInterrupt, KeyboardInterrupt(), None)
    finally:
        hook.uninstall()
    assert forwarded == [KeyboardInterrupt]


def test_row_context_menu_action_and_delete_shortcut_report_unexpected_errors(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    shown: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "mufinder.app.cluster_ui_utils.show_detailed_warning",
        lambda _parent, title, message, *_args, **_kwargs: shown.append((title, message)),
    )

    table = workflow_table_utils.create_workflow_table(("Label",))
    table.setRowCount(1)
    workflow_table_utils.set_workflow_table_item(table, 0, 0, "row_1")
    table.resize(200, 100)

    def failing_trigger(_keys) -> None:
        raise RuntimeError("menu boom")

    install_fake_menu(monkeypatch)

    with caplog.at_level(logging.ERROR):
        menu = open_row_context_menu(
            table,
            QPoint(5, 5),
            key_for_row=lambda _r: "row_1",
            actions=(RowMenuAction("Inspect failure", lambda _k: True, failing_trigger),),
        )
        assert menu is not None
        inspect_action = menu.action("Inspect failure")
        assert inspect_action is not None
        inspect_action.triggered.emit()

    assert shown == [
        (
            "Unexpected error",
            f"An unexpected error occurred while running 'Inspect failure'. {GUIDANCE}",
        )
    ]

    shown.clear()
    delete_shortcut, _backspace_shortcut = bind_delete_shortcuts(
        table, lambda: (_ for _ in ()).throw(RuntimeError("delete boom")), action="removing rows"
    )
    with caplog.at_level(logging.ERROR):
        delete_shortcut.activated.emit()
    assert shown == [
        ("Unexpected error", f"An unexpected error occurred while removing rows. {GUIDANCE}")
    ]


def test_unexpected_error_in_page_action_shows_message_logs_and_keeps_app_usable(
    shown_main_window,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When a page action handler raises unexpectedly, the user sees a box and can keep working."""

    scene = open_job_table(
        shown_main_window,
        tmp_path,
        monkeypatch,
        JOB_TABLES["pristine_relaxation"],
        ("ready", "ready"),
    )
    window, table = scene.window, scene.table
    controller = window._pristine_relaxation_controller

    # Make the first submission raise an unexpected RuntimeError inside planning.
    original_plan = controller.plan_jobs
    calls = {"count": 0}

    def flaky_plan(keys):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("boom during planning")
        return original_plan(keys)

    monkeypatch.setattr(controller, "plan_jobs", flaky_plan)

    select_table_rows(table, [0])
    (run_button,) = [
        button
        for button in window._main_stack.currentWidget().findChildren(QPushButton)
        if button.text() == workflow_table_utils.RUN_SELECTED_LOCAL_TEXT and button.isVisible()
    ]

    seen = answer_next_message_box(key=Qt.Key.Key_Return)
    with caplog.at_level(logging.ERROR):
        run_button.click()
        assert pump_until(lambda: "text" in seen and QApplication.activeModalWidget() is None)

    assert seen["title"] == "Unexpected error"
    assert "submitting local jobs" in str(seen["text"])
    assert "RuntimeError: boom during planning" in str(seen["detailed_text"])
    assert any(
        "submitting local jobs" in record.getMessage() and record.exc_info is not None
        for record in caplog.records
    )

    # The application remains usable: clicking Run again now succeeds cleanly.
    before_count = len(scene.submitted)
    run_button.click()
    QApplication.processEvents()
    assert len(scene.submitted) == before_count + 1


def test_dashboard_action_unexpected_error_shows_message_and_keeps_dashboard_usable(
    shown_main_window,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    scene = open_job_table(
        shown_main_window,
        tmp_path,
        monkeypatch,
        JOB_TABLES["pristine_relaxation"],
        ("failed",),
    )
    window = scene.window
    job = scene.jobs[0]
    assert job is not None

    shown: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "mufinder.app.cluster_ui_utils.show_detailed_warning",
        lambda _parent, title, message, *_args, **_kwargs: shown.append((title, message)),
    )
    monkeypatch.setattr(
        window._jobs,
        "_on_check_now_from_dashboard",
        lambda _ids: (_ for _ in ()).throw(RuntimeError("dashboard check boom")),
    )

    with caplog.at_level(logging.ERROR):
        window._jobs.handle_dashboard_action("check_now", [job.id])

    assert shown == [
        ("Unexpected error", f"An unexpected error occurred while checking jobs. {GUIDANCE}")
    ]
    assert any("checking jobs" in record.getMessage() for record in caplog.records)


def test_unexpected_error_hook_worker_thread_does_not_attribute_gui_action_and_preserves_tb(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    shown: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "mufinder.app.cluster_ui_utils.show_detailed_warning",
        lambda _parent, title, message, *_args, **_kwargs: shown.append((title, message)),
    )

    try:
        raise RuntimeError("captured traceback")
    except RuntimeError as captured:
        synthetic_tb = captured.__traceback__

    exc_without_tb = RuntimeError("detached exception")
    assert exc_without_tb.__traceback__ is None

    hook = action_errors.install_unexpected_error_hook(qapp)
    try:
        with caplog.at_level(logging.ERROR):

            def run_off_thread_hook() -> None:
                thread = threading.Thread(
                    target=lambda: hook._handle(RuntimeError, exc_without_tb, synthetic_tb)
                )
                thread.start()
                thread.join(timeout=5.0)
                assert not thread.is_alive()

            action_errors.run_guarded_action("editing a row", run_off_thread_hook)
    finally:
        hook.uninstall()

    assert shown == []
    assert len(caplog.records) == 1
    record = caplog.records[0]
    assert "editing a row" not in record.getMessage()
    assert record.exc_info is not None
    assert record.exc_info[2] is synthetic_tb


def test_guard_action_trims_signal_args_for_zero_arg_callback_and_uninstall_is_idempotent(
    qapp: QApplication,
) -> None:
    from PySide6.QtCore import QObject, Signal

    button = QPushButton("Run")
    calls: list[str] = []

    def zero_arg_handler() -> None:
        calls.append("ran")

    wrapped = action_errors.guard_action("clicking Run", zero_arg_handler)
    # Directly cover trimming an excess positional argument (e.g. QPushButton.clicked(bool)).
    wrapped(True)
    assert calls == ["ran"]

    button.clicked.connect(wrapped)
    button.click()
    QApplication.processEvents()
    assert calls == ["ran", "ran"]

    class _FakeApp(QObject):
        aboutToQuit = Signal()

    original_hook = sys.excepthook
    fake_app = _FakeApp()
    hook = action_errors.install_unexpected_error_hook(fake_app)
    try:
        assert sys.excepthook is not original_hook
        hook.uninstall()
        assert sys.excepthook is original_hook
        # Calling uninstall a second time after disconnecting aboutToQuit is a safe no-op.
        hook.uninstall()

        # Re-installing reconnects aboutToQuit so quitting restores sys.excepthook.
        hook.install()
        assert sys.excepthook is not original_hook
        fake_app.aboutToQuit.emit()
        assert sys.excepthook is original_hook
    finally:
        hook.uninstall()


def test_detailed_warning_dialog_remains_resizable_after_opening_details(
    qapp: QApplication,
) -> None:
    from PySide6.QtWidgets import QMessageBox

    box = QMessageBox()
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle("Unexpected error")
    box.setText("An unexpected error occurred.")
    box.setInformativeText(action_errors.UNEXPECTED_ERROR_GUIDANCE)
    box.setDetailedText("Traceback (most recent call last):\n" + "line\n" * 20)
    box.setStandardButtons(QMessageBox.StandardButton.Ok)
    workflow_table_utils.make_message_box_resizable(box)

    try:
        box.show()
        assert pump_until(lambda: box.maximumWidth() > box.minimumWidth())

        details_button = next(
            button for button in box.findChildren(QPushButton) if "detail" in button.text().lower()
        )
        details_button.click()
        assert pump_until(
            lambda: (
                box.maximumWidth() > box.minimumWidth()
                and box.maximumHeight() > box.minimumHeight()
            )
        )

        before_width, before_height = box.width(), box.height()
        box.resize(before_width + 120, before_height + 100)
        QApplication.processEvents()
        assert box.width() >= before_width + 100
        assert box.height() >= before_height + 80
    finally:
        box.close()
