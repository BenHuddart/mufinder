"""Guard that Qt state left by one test does not reach the next.

``tests/conftest.py`` cleans the shared ``QApplication`` after every GUI test. A
mouse button a test pressed and never released stays recorded as held in
``QGuiApplication.mouseButtons()``; later code then sees a drag that is not
there (the focus-ring tracker, for one, shows no ring). The clean-up must
also leave alone the widgets Qt itself owns for the application's lifetime,
put the pointer back where it was when the session began, and bound incremental
GC freezing so long-lived cycles are periodically reclaimed.
"""

from __future__ import annotations

import gc
from typing import TYPE_CHECKING

import pytest

from tests import conftest as tests_conftest

if TYPE_CHECKING:
    from PySide6.QtWidgets import QWidget


def test_the_per_test_clean_up_releases_a_mouse_button_left_held(qapp) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QWidget

    widget = QWidget()
    widget.resize(40, 40)
    widget.show()
    QTest.mousePress(widget, Qt.MouseButton.LeftButton)
    assert QGuiApplication.mouseButtons() & Qt.MouseButton.LeftButton

    tests_conftest._cleanup_qt_application(qapp)

    assert QGuiApplication.mouseButtons() == Qt.MouseButton.NoButton


def _desktop_widgets() -> list[QWidget]:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    return [
        widget
        for widget in QApplication.allWidgets()
        if widget.windowType() == Qt.WindowType.Desktop
    ]


def test_the_per_test_clean_up_puts_the_pointer_back(qapp) -> None:
    """A test that moves the mouse moves the pointer itself, and it stays where it stopped.

    ``QTest.mouseMove`` moves the platform's pointer. A window a test shows and
    at once moves the mouse onto is not yet exposed, so the offscreen platform
    tells it the pointer has entered only when the pointer is over it already;
    left elsewhere by an earlier test, the widget never learns it is under the
    mouse.
    """

    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QCursor

    if qapp.platformName() != "offscreen":
        pytest.skip("the clean-up moves only the offscreen platform's pointer")
    start = qapp.property(tests_conftest._POINTER_START_PROPERTY)
    assert isinstance(start, QPoint)
    QCursor.setPos(start + QPoint(500, 500))
    qapp.processEvents()
    assert QCursor.pos() != start

    try:
        tests_conftest._cleanup_qt_application(qapp)

        assert QCursor.pos() == start
    finally:
        # Should the clean-up fail, the next test in this worker still starts there.
        QCursor.setPos(start)


def test_the_per_test_clean_up_keeps_the_desktop_widget_qt_made(qapp) -> None:
    """Qt keeps its own desktop widget for the application's lifetime.

    It makes the widget the first time the pointer leaves a child widget with
    a cursor of its own (a plot canvas, say, hidden while under the pointer),
    and keeps a plain pointer to it. Deleting it, as the clean-up deletes
    every other parentless widget, leaves that pointer dangling: the next
    such leave reads freed memory and the process crashes, in whichever later
    test it happens.
    """

    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QWidget
    import shiboken6

    def leave_a_child_with_a_cursor() -> None:
        window = QWidget()
        window.resize(200, 200)
        child = QWidget(window)
        child.setGeometry(0, 0, 200, 200)
        child.setCursor(Qt.CursorShape.CrossCursor)
        window.show()
        QTest.mouseMove(child, QPoint(100, 100))
        qapp.processEvents()
        assert child.underMouse()
        child.hide()

    leave_a_child_with_a_cursor()
    # An earlier test in the same process may have made it already; either way
    # there is exactly one, and it is Qt's.
    desktop = _desktop_widgets()
    assert len(desktop) == 1

    tests_conftest._cleanup_qt_application(qapp)

    assert shiboken6.isValid(desktop[0])
    # Qt goes on using the same widget, rather than reading a deleted one.
    leave_a_child_with_a_cursor()
    assert _desktop_widgets() == desktop


def test_theme_restoration_waits_for_the_last_window_to_be_deleted(
    qapp, request, _after_qt_cleanup
) -> None:
    from PySide6.QtGui import QFont, QPalette
    from PySide6.QtWidgets import QToolTip, QWidget
    import shiboken6

    from mufinder.app import theme

    sheet = qapp.styleSheet()
    font = QFont(qapp.font())
    palette = QPalette(qapp.palette())
    tooltip = QPalette(QToolTip.palette())
    original = theme.current_palette()
    mode = theme.THEME_DARK if original.mode == theme.THEME_LIGHT else theme.THEME_LIGHT
    at_deletion = []

    # Register first so this runs after the restore_app_theme callback.
    @_after_qt_cleanup.callback
    def check_restored():
        assert not shiboken6.isValid(window)
        assert at_deletion == [mode]
        assert theme.current_palette() == original
        assert qapp.styleSheet() == sheet
        assert qapp.font() == font
        assert qapp.palette() == palette
        assert QToolTip.palette() == tooltip
        assert theme._FOCUS_RING_TRACKER is None
        assert theme._TABLE_CORNER_STYLER is None

    request.getfixturevalue("restore_app_theme")
    theme.apply_theme(qapp, mode)
    window = QWidget()
    window.destroyed.connect(lambda: at_deletion.append(theme.current_palette().mode))
    window.show()


def test_collect_garbage_unfreezes_on_count_bounded_interval(monkeypatch) -> None:
    events: list[str] = []
    monkeypatch.setattr(tests_conftest, "_GC_FULL_COLLECT_INTERVAL", 3)
    monkeypatch.setattr(tests_conftest, "_gc_incremental_count", 0)
    monkeypatch.setattr(gc, "unfreeze", lambda: events.append("unfreeze"))
    monkeypatch.setattr(gc, "collect", lambda: events.append("collect") or 0)
    monkeypatch.setattr(gc, "freeze", lambda: events.append("freeze"))

    tests_conftest._collect_garbage(incremental=True)
    tests_conftest._collect_garbage(incremental=True)
    assert events == ["collect", "freeze", "collect", "freeze"]

    # The 3rd incremental teardown unfreezes and runs a full collection.
    tests_conftest._collect_garbage(incremental=True)
    assert events == [
        "collect",
        "freeze",
        "collect",
        "freeze",
        "unfreeze",
        "collect",
        "freeze",
    ]

    # A non-incremental call (such as session finish) always unfreezes without refreezing.
    events.clear()
    tests_conftest._collect_garbage(incremental=False)
    assert events == ["unfreeze", "collect"]
    assert tests_conftest._gc_incremental_count == 0


def test_the_per_test_clean_up_detaches_hooks_and_closes_children_before_parent(
    restore_app_theme,
) -> None:
    """Cleanup detaches theme/mouse/threads and closes child dialogs before hiding/closing a main window."""

    from PySide6.QtCore import Qt, QThread
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QDialog, QMainWindow, QTableWidget
    import shiboken6

    from mufinder.app import theme

    qapp = restore_app_theme
    theme.apply_theme(qapp, theme.THEME_LIGHT)
    events: list[str] = []
    states_at_close_or_hide: dict[str, tuple[object, object, object, bool]] = {}
    visible_at_close: dict[str, bool] = {}
    dialog_finished: list[int] = []

    class _TrackedMainWindow(QMainWindow):
        def hideEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
            events.append("parent:hide")
            states_at_close_or_hide["parent:hide"] = (
                theme._FOCUS_RING_TRACKER,
                theme._TABLE_CORNER_STYLER,
                QGuiApplication.mouseButtons(),
                worker.isRunning(),
            )
            super().hideEvent(event)

        def closeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
            events.append("parent:close")
            visible_at_close["parent"] = self.isVisible()
            super().closeEvent(event)

    class _TrackedChildDialog(QDialog):
        def closeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
            events.append("child:close")
            visible_at_close["child"] = self.isVisible()
            states_at_close_or_hide["child:close"] = (
                theme._FOCUS_RING_TRACKER,
                theme._TABLE_CORNER_STYLER,
                QGuiApplication.mouseButtons(),
                worker.isRunning(),
            )
            super().closeEvent(event)

    parent = _TrackedMainWindow()
    parent.resize(160, 120)
    table = QTableWidget(2, 2, parent)
    parent.setCentralWidget(table)
    theme.track_item_view_corners(table)
    child = _TrackedChildDialog(parent)
    child.resize(80, 60)
    child.finished.connect(dialog_finished.append)
    worker = QThread(parent)
    worker.start()

    parent.show()
    child.show()
    qapp.processEvents()
    QTest.mousePress(parent, Qt.MouseButton.LeftButton)
    assert QGuiApplication.mouseButtons() & Qt.MouseButton.LeftButton
    assert worker.isRunning()

    tests_conftest._cleanup_qt_application(qapp)

    assert states_at_close_or_hide["child:close"] == (None, None, Qt.MouseButton.NoButton, False)
    assert states_at_close_or_hide["parent:hide"] == (None, None, Qt.MouseButton.NoButton, False)
    assert events.index("child:close") < events.index("parent:hide")
    assert events.index("parent:hide") < events.index("parent:close")
    assert visible_at_close == {"child": True, "parent": False}
    assert dialog_finished == [QDialog.DialogCode.Rejected]
    assert not shiboken6.isValid(child)
    assert not shiboken6.isValid(parent)


def test_the_per_test_clean_up_closes_dialogs_before_delivering_queued_worker_errors(
    qapp, monkeypatch
) -> None:
    """A shown dialog closes (setting its closed guard) before queued worker errors are delivered."""

    from uuid import uuid4

    from PySide6.QtWidgets import QDialog, QMessageBox
    import shiboken6

    from mufinder.app import relaxation_clustering_dialog as clustering_module
    from mufinder.app.relaxation_clustering_dialog import RelaxationClusteringDialog
    from mufinder.science.relaxation_analysis import RelaxedMuonSite
    from mufinder.services.analysis_workspaces import default_workspace_state
    from tests.support.structures import host_structure

    warnings_shown: list[tuple[str, str]] = []
    finished_results: list[int] = []

    def broken_scan(*_args, **_kwargs):
        raise ArithmeticError("singular cell")

    monkeypatch.setattr(clustering_module, "scan_connected_component_tolerances", broken_scan)
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, text, *_args, **_kwargs: warnings_shown.append((title, text)),
    )

    host = host_structure()
    sites = [
        RelaxedMuonSite(
            job_id=uuid4(),
            job_label=label,
            charge_state="positive_muon",
            structure_id=uuid4(),
            site_id=None,
            folded_fractional_position=pos,
            cartesian_position_ang=(
                pos[0] * host.lattice_vectors[0][0],
                pos[1] * host.lattice_vectors[1][1],
                pos[2] * host.lattice_vectors[2][2],
            ),
            total_energy_ev=energy,
        )
        for label, pos, energy in (
            ("Site A", (0.10, 0.10, 0.10), -10.0),
            ("Site B", (0.25, 0.25, 0.25), -9.8),
        )
    ]
    dialog = RelaxationClusteringDialog(
        workspace=default_workspace_state(
            name="Relaxation analysis",
            charge_state="positive_muon",
            host_structure_id=host.id,
            job_ids=[],
        ),
        host_structure=host,
        sites=sites,
    )
    dialog.finished.connect(finished_results.append)
    dialog.show()
    qapp.processEvents()

    dialog._scan_tolerances()
    assert dialog._scan_thread is not None
    assert dialog._scan_thread.wait(5000)

    tests_conftest._cleanup_qt_application(qapp)

    assert finished_results == [QDialog.DialogCode.Rejected]
    assert warnings_shown == []
    assert not shiboken6.isValid(dialog)
