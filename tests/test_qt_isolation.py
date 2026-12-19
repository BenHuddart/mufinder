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


def test_the_per_test_clean_up_detaches_hooks_and_hides_children_before_closing_parent(
    restore_app_theme,
) -> None:
    """Cleanup detaches theme/mouse/threads and hides children before hiding or closing a parent."""

    from PySide6.QtCore import Qt, QThread
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QDialog, QTableWidget, QWidget
    import shiboken6

    from mufinder.app import theme

    qapp = restore_app_theme
    theme.apply_theme(qapp, theme.THEME_LIGHT)
    events: list[str] = []
    states_at_hide: dict[str, tuple[object, object, object, bool]] = {}
    visible_at_close: dict[str, bool] = {}

    class _TrackedWindow(QWidget):
        def hideEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
            events.append("parent:hide")
            states_at_hide["parent"] = (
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
        def hideEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
            events.append("child:hide")
            states_at_hide["child"] = (
                theme._FOCUS_RING_TRACKER,
                theme._TABLE_CORNER_STYLER,
                QGuiApplication.mouseButtons(),
                worker.isRunning(),
            )
            super().hideEvent(event)

        def closeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
            events.append("child:close")
            visible_at_close["child"] = self.isVisible()
            super().closeEvent(event)

    parent = _TrackedWindow()
    parent.resize(160, 120)
    table = QTableWidget(2, 2, parent)
    theme.track_item_view_corners(table)
    child = _TrackedChildDialog(parent)
    child.resize(80, 60)
    worker = QThread(parent)
    worker.start()

    parent.show()
    child.show()
    qapp.processEvents()
    QTest.mousePress(parent, Qt.MouseButton.LeftButton)
    assert QGuiApplication.mouseButtons() & Qt.MouseButton.LeftButton
    assert worker.isRunning()

    tests_conftest._cleanup_qt_application(qapp)

    assert states_at_hide["child"] == (None, None, Qt.MouseButton.NoButton, False)
    assert states_at_hide["parent"] == (None, None, Qt.MouseButton.NoButton, False)
    assert events.index("child:hide") < events.index("parent:hide")
    assert events.index("parent:hide") < events.index("child:close")
    assert events.index("child:close") < events.index("parent:close")
    assert visible_at_close == {"child": False, "parent": False}
    assert not shiboken6.isValid(child)
    assert not shiboken6.isValid(parent)
