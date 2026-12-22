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


def test_qapp_starts_in_canonical_light_theme_at_designed_scale(qapp) -> None:
    """Fresh ``qapp`` starts in canonical light theme at designed scale with no trackers."""

    from PySide6.QtGui import QFontDatabase
    import shiboken6

    from mufinder.app import theme

    assert theme.current_palette().mode == theme.THEME_LIGHT
    assert theme.text_scale() == 1.0
    assert theme.type_scale() == theme.TYPE_SCALE
    assert QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont).pixelSize() == 12
    assert qapp.styleSheet()
    assert theme._BASE_STYLE_APP is qapp
    assert theme._BASE_STYLE_INSTANCE is not None
    assert shiboken6.isValid(theme._BASE_STYLE_INSTANCE)
    assert isinstance(theme._BASE_STYLE_INSTANCE, theme._MuFinderStyle)
    assert theme._FONTS_LOADED is True
    assert theme._FOCUS_RING_TRACKER is None
    assert theme._TABLE_CORNER_STYLER is None
    assert tests_conftest._is_canonical_theme_state(qapp)


def test_untouched_canonical_qapp_cleanup_does_zero_theme_reapplications(qapp, monkeypatch) -> None:
    """Repeated cleanups on an untouched canonical ``qapp`` skip theme, style, and font work."""

    from PySide6.QtGui import QFontDatabase
    import shiboken6

    from mufinder.app import theme

    counts = {
        "apply_theme": 0,
        "apply_base_style": 0,
        "ensure_fonts_loaded": 0,
        "add_application_font": 0,
    }
    real_apply_theme = theme.apply_theme
    real_apply_base_style = theme.apply_base_style
    real_ensure_fonts_loaded = theme.ensure_fonts_loaded
    real_add_font = QFontDatabase.addApplicationFont

    def _spy_apply_theme(*args, **kwargs):
        counts["apply_theme"] += 1
        return real_apply_theme(*args, **kwargs)

    def _spy_apply_base_style(*args, **kwargs):
        counts["apply_base_style"] += 1
        return real_apply_base_style(*args, **kwargs)

    def _spy_ensure_fonts_loaded(*args, **kwargs):
        counts["ensure_fonts_loaded"] += 1
        return real_ensure_fonts_loaded(*args, **kwargs)

    def _spy_add_font(*args, **kwargs):
        counts["add_application_font"] += 1
        return real_add_font(*args, **kwargs)

    monkeypatch.setattr(theme, "apply_theme", _spy_apply_theme)
    monkeypatch.setattr(theme, "apply_base_style", _spy_apply_base_style)
    monkeypatch.setattr(theme, "ensure_fonts_loaded", _spy_ensure_fonts_loaded)
    monkeypatch.setattr(QFontDatabase, "addApplicationFont", staticmethod(_spy_add_font))

    for _ in range(3):
        tests_conftest._cleanup_qt_application(qapp, incremental_gc=True)
        assert tests_conftest._restore_canonical_theme_if_drifted(qapp) is False

    assert counts == {
        "apply_theme": 0,
        "apply_base_style": 0,
        "ensure_fonts_loaded": 0,
        "add_application_font": 0,
    }
    assert theme._BASE_STYLE_APP is qapp
    assert theme._BASE_STYLE_INSTANCE is not None
    assert shiboken6.isValid(theme._BASE_STYLE_INSTANCE)
    assert theme._FONTS_LOADED is True
    assert theme._FOCUS_RING_TRACKER is None
    assert theme._TABLE_CORNER_STYLER is None


def test_replaced_base_style_with_stylesheet_intact_restores_and_stabilizes(
    qapp, monkeypatch
) -> None:
    """Replacing the base style while keeping the stylesheet restores ``_MuFinderStyle`` once."""

    from PySide6.QtWidgets import QStyleFactory
    import shiboken6

    from mufinder.app import theme

    original_sheet = qapp.styleSheet()
    original_style = theme._BASE_STYLE_INSTANCE
    assert original_sheet
    assert original_style is not None

    qapp.setStyle(QStyleFactory.create("Fusion"))
    assert qapp.styleSheet() == original_sheet
    assert not shiboken6.isValid(original_style)
    assert not tests_conftest._is_canonical_theme_state(qapp)

    tests_conftest._cleanup_qt_application(qapp, incremental_gc=True)
    assert tests_conftest._restore_canonical_theme_if_drifted(qapp) is True

    assert theme._BASE_STYLE_APP is qapp
    assert theme._BASE_STYLE_INSTANCE is not None
    assert shiboken6.isValid(theme._BASE_STYLE_INSTANCE)
    assert isinstance(theme._BASE_STYLE_INSTANCE, theme._MuFinderStyle)
    assert theme.current_palette().mode == theme.THEME_LIGHT
    assert theme.type_scale() == theme.TYPE_SCALE
    assert theme._FOCUS_RING_TRACKER is None
    assert theme._TABLE_CORNER_STYLER is None
    assert tests_conftest._is_canonical_theme_state(qapp)

    apply_calls = 0
    base_style_calls = 0
    real_apply_theme = theme.apply_theme
    real_apply_base_style = theme.apply_base_style

    def _spy_apply_theme(*args, **kwargs):
        nonlocal apply_calls
        apply_calls += 1
        return real_apply_theme(*args, **kwargs)

    def _spy_apply_base_style(*args, **kwargs):
        nonlocal base_style_calls
        base_style_calls += 1
        return real_apply_base_style(*args, **kwargs)

    monkeypatch.setattr(theme, "apply_theme", _spy_apply_theme)
    monkeypatch.setattr(theme, "apply_base_style", _spy_apply_base_style)

    tests_conftest._cleanup_qt_application(qapp, incremental_gc=True)
    assert tests_conftest._restore_canonical_theme_if_drifted(qapp) is False
    assert apply_calls == 0
    assert base_style_calls == 0


@pytest.mark.parametrize(
    "drift_kind",
    [
        "dark_mode",
        "dark_mode_and_link_palette",
        "system_font_scale",
        "app_palette",
        "tooltip_palette",
        "app_font",
        "cleared_stylesheet",
        "edited_stylesheet",
        "replaced_base_style",
    ],
)
def test_canonical_theme_drift_restores_every_mutated_field(
    qapp, monkeypatch, drift_kind: str
) -> None:
    """Every form of theme/style/font/palette drift is detected and restored to canonical state."""

    from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
    from PySide6.QtWidgets import QStyleFactory, QToolTip
    import shiboken6

    from mufinder.app import theme

    assert tests_conftest._is_canonical_theme_state(qapp)

    if drift_kind == "dark_mode":
        theme.apply_theme(qapp, theme.THEME_DARK)
    elif drift_kind == "dark_mode_and_link_palette":
        theme.apply_theme(qapp, theme.THEME_DARK)
        palette = QPalette(qapp.palette())
        palette.setColor(QPalette.ColorRole.Link, QColor("#123456"))
        qapp.setPalette(palette)
        tooltip_palette = QPalette(QToolTip.palette())
        tooltip_palette.setColor(QPalette.ColorRole.Link, QColor("#654321"))
        QToolTip.setPalette(tooltip_palette)
    elif drift_kind == "system_font_scale":
        large_font = QFont(qapp.font())
        large_font.setPixelSize(24)
        monkeypatch.setattr(
            QFontDatabase,
            "systemFont",
            staticmethod(lambda _kind: QFont(large_font)),
        )
        theme.apply_theme(qapp, theme.THEME_LIGHT)
        assert theme.type_scale() != theme.TYPE_SCALE
        # Unwind monkeypatch first, matching real pytest teardown order.
        monkeypatch.undo()
    elif drift_kind == "app_palette":
        palette = QPalette(qapp.palette())
        palette.setColor(QPalette.ColorRole.Window, QColor("#123456"))
        qapp.setPalette(palette)
    elif drift_kind == "tooltip_palette":
        tooltip_palette = QPalette(QToolTip.palette())
        tooltip_palette.setColor(QPalette.ColorRole.ToolTipBase, QColor("#654321"))
        QToolTip.setPalette(tooltip_palette)
    elif drift_kind == "app_font":
        font = QFont(qapp.font())
        font.setPixelSize(font.pixelSize() + 9)
        qapp.setFont(font)
    elif drift_kind == "cleared_stylesheet":
        qapp.setStyleSheet("")
    elif drift_kind == "edited_stylesheet":
        qapp.setStyleSheet(qapp.styleSheet() + "\n/* drift */")
    elif drift_kind == "replaced_base_style":
        qapp.setStyle(QStyleFactory.create("Fusion"))
    else:
        raise AssertionError(f"Unhandled drift kind: {drift_kind}")

    assert not tests_conftest._is_canonical_theme_state(qapp)

    tests_conftest._cleanup_qt_application(qapp, incremental_gc=True)
    assert tests_conftest._restore_canonical_theme_if_drifted(qapp) is True

    assert tests_conftest._is_canonical_theme_state(qapp)
    assert theme.current_palette().mode == theme.THEME_LIGHT
    assert theme.type_scale() == theme.TYPE_SCALE
    assert theme._BASE_STYLE_APP is qapp
    assert theme._BASE_STYLE_INSTANCE is not None
    assert shiboken6.isValid(theme._BASE_STYLE_INSTANCE)
    assert theme._FOCUS_RING_TRACKER is None
    assert theme._TABLE_CORNER_STYLER is None
    assert tests_conftest._restore_canonical_theme_if_drifted(qapp) is False


@pytest.mark.xdist_group("canonical-theme-teardown")
def test_teardown_auto_restores_theme_and_scale_after_monkeypatch_unwinds_step1(
    qapp, monkeypatch, _after_qt_cleanup
) -> None:
    """Mutate theme and system font scale without ``restore_app_theme``; teardown restores it."""

    from PySide6.QtGui import QFont, QFontDatabase
    from PySide6.QtWidgets import QWidget
    import shiboken6

    from mufinder.app import theme

    window = QWidget()
    window.show()

    large_font = QFont(qapp.font())
    large_font.setPixelSize(24)
    monkeypatch.setattr(
        QFontDatabase,
        "systemFont",
        staticmethod(lambda _kind: QFont(large_font)),
    )
    theme.apply_theme(qapp, theme.THEME_DARK)
    assert theme.current_palette().mode == theme.THEME_DARK
    assert theme.type_scale() != theme.TYPE_SCALE

    @_after_qt_cleanup.callback
    def verify_order_before_canonical_restore() -> None:
        # Widgets are deleted and monkeypatch has unwound before canonical restore runs.
        assert not shiboken6.isValid(window)
        assert QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont).pixelSize() == 12
        assert theme.text_scale() == 1.0


@pytest.mark.xdist_group("canonical-theme-teardown")
def test_teardown_auto_restores_theme_and_scale_after_monkeypatch_unwinds_step2(qapp) -> None:
    """The test following unguarded theme/scale drift starts back in canonical state."""

    from mufinder.app import theme

    assert tests_conftest._is_canonical_theme_state(qapp)
    assert theme.current_palette().mode == theme.THEME_LIGHT
    assert theme.type_scale() == theme.TYPE_SCALE
    assert theme._FOCUS_RING_TRACKER is None
    assert theme._TABLE_CORNER_STYLER is None


def test_per_test_cleanup_stops_live_scans_and_connection_attempts(
    qapp, monkeypatch, _after_qt_cleanup
) -> None:
    """Per-test teardown calls worker.stop() on live scans before quit() and stops tracked threads."""

    import threading
    from pathlib import Path

    from PySide6.QtCore import QObject, QThread
    import shiboken6

    from mufinder.app import cluster_connection_check, relaxation_import_dialog
    from mufinder.services.relaxation_import import RelaxationScanStopped

    scan_started = threading.Event()
    force_release = threading.Event()
    events: list[str] = []

    def blocking_scan(_root, *, should_stop=None, **_kwargs):
        scan_started.set()
        assert should_stop is not None
        # Only exits once worker.stop() flips should_stop (or outer failsafe releases);
        # QThread.quit() alone cannot stop this.
        while not should_stop() and not force_release.is_set():
            force_release.wait(0.01)
        raise RelaxationScanStopped()

    monkeypatch.setattr(relaxation_import_dialog, "scan_relaxation_folder", blocking_scan)

    class _TrackedScanThread(QThread):
        def quit(self) -> None:  # noqa: A003 - Qt API naming
            events.append("scan:quit")
            super().quit()

    scan_worker = relaxation_import_dialog.RelaxationScanWorker(Path("."), None)
    real_stop = scan_worker.stop

    def recording_stop() -> None:
        events.append("scan:stop")
        real_stop()

    scan_worker.stop = recording_stop  # type: ignore[method-assign]
    scan_thread = _TrackedScanThread()
    scan_worker.moveToThread(scan_thread)
    scan_thread.started.connect(scan_worker.run)
    scan_thread.finished.connect(scan_worker.deleteLater)
    scan_entry = (scan_thread, scan_worker)

    attempt_thread = QThread()
    attempt_worker = QObject()
    attempt_worker.moveToThread(attempt_thread)
    attempt_entry = (attempt_thread, attempt_worker)

    def _release_attempt() -> None:
        cluster_connection_check._LIVE_ATTEMPTS.discard(attempt_entry)
        attempt_worker.deleteLater()
        attempt_thread.deleteLater()

    attempt_thread.finished.connect(_release_attempt)

    # Registered first on _after_qt_cleanup (LIFO) so it ALWAYS runs last — after
    # _cleanup_qt_state_per_test and verify_tracked_threads_stopped — even if an
    # assertion fails, preventing a live QThread from aborting the pytest worker.
    @_after_qt_cleanup.callback
    def ensure_threads_released() -> None:
        force_release.set()
        real_stop()
        for thread in (scan_thread, attempt_thread):
            try:
                if shiboken6.isValid(thread) and thread.isRunning():
                    thread.quit()
                    thread.wait(5000)
            except (RuntimeError, SystemError):
                continue
        relaxation_import_dialog._LIVE_SCANS.discard(scan_entry)
        cluster_connection_check._LIVE_ATTEMPTS.discard(attempt_entry)
        tests_conftest._drain_qt_deferred_deletes(qapp)

    relaxation_import_dialog._LIVE_SCANS.add(scan_entry)
    scan_thread.finished.connect(lambda: relaxation_import_dialog._release_scan(scan_entry))
    scan_thread.start()
    assert scan_started.wait(2.0)

    cluster_connection_check._LIVE_ATTEMPTS.add(attempt_entry)
    attempt_thread.start()
    assert attempt_thread.isRunning()

    # Leave both parentless tracked threads alive when the test returns so the real
    # _cleanup_qt_state_per_test fixture stops them before _after_qt_cleanup runs.
    @_after_qt_cleanup.callback
    def verify_tracked_threads_stopped() -> None:
        assert "scan:stop" in events
        assert "scan:quit" in events
        assert events.index("scan:stop") < events.index("scan:quit")
        assert scan_worker.ended.is_set()
        assert not shiboken6.isValid(scan_thread) or not scan_thread.isRunning()
        assert not shiboken6.isValid(attempt_thread) or not attempt_thread.isRunning()
        assert scan_entry not in relaxation_import_dialog._LIVE_SCANS
        assert attempt_entry not in cluster_connection_check._LIVE_ATTEMPTS


def test_tracked_thread_cleanup_fails_deterministically_on_unstopped_uep_thread(qapp) -> None:
    """An unstopped thread in _ABANDONED_UEP_THREADS fails cleanup rather than leaking."""

    import threading

    from PySide6.QtCore import QThread

    from mufinder.app import uep_wizard

    started = threading.Event()
    release = threading.Event()

    class _BlockedUepThread(QThread):
        def run(self) -> None:  # noqa: D102 - Qt QThread hook
            started.set()
            release.wait(5.0)

    thread = _BlockedUepThread()
    uep_wizard._ABANDONED_UEP_THREADS.add(thread)
    thread.start()
    assert started.wait(2.0)

    try:
        with pytest.raises(AssertionError, match="UEP worker thread"):
            tests_conftest._cleanup_tracked_qt_threads(qapp, timeout_ms=100)
    finally:
        release.set()
        assert thread.wait(5000)

    tests_conftest._cleanup_tracked_qt_threads(qapp, timeout_ms=500)
    assert thread not in uep_wizard._ABANDONED_UEP_THREADS


def test_tracked_thread_cleanup_does_not_import_unloaded_app_modules(qapp, monkeypatch) -> None:
    """Tracked registry checks inspect sys.modules without importing unloaded mufinder.app modules."""

    import sys

    module_names = (
        "mufinder.app.relaxation_import_dialog",
        "mufinder.app.cluster_connection_check",
        "mufinder.app.uep_wizard",
        "mufinder.app.cluster_controller",
    )
    for name in module_names:
        monkeypatch.delitem(sys.modules, name, raising=False)

    tests_conftest._cleanup_tracked_qt_threads(qapp, timeout_ms=100)

    for name in module_names:
        assert name not in sys.modules
