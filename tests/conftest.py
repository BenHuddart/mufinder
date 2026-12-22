"""Shared pytest fixtures for MuFinder tests."""

from __future__ import annotations

import atexit
from collections.abc import Callable, Generator, Iterator
from contextlib import ExitStack
import errno
import gc
import itertools
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory, mkdtemp
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication, QWidget

    from mufinder.app.gui_garbage_collector import GuiGarbageCollector


_HARNESS_TEST_PATH = Path(__file__).resolve().with_name("test_agent_harness.py")


def _symlink_error(tmp_path: Path, *, directory: bool) -> str | None:
    """Probe a known-good link, leaving errors from the actual test uncaught."""

    kind = "folder" if directory else "file"
    with TemporaryDirectory(dir=tmp_path) as scratch:
        target = Path(scratch) / "target"
        if directory:
            target.mkdir()
        else:
            target.touch()
        try:
            (Path(scratch) / "link").symlink_to(target, target_is_directory=directory)
        except NotImplementedError:
            return f"{kind} symlinks are unavailable"
        except OSError as exc:
            unavailable = {errno.EACCES, errno.EPERM, errno.ENOSYS, errno.ENOTSUP}
            if exc.errno not in unavailable and getattr(exc, "winerror", None) not in {1, 50, 1314}:
                raise
            return f"cannot create {kind} symlinks: {exc.strerror}"
    return None


@pytest.fixture
def folder_symlink_error(tmp_path: Path) -> str | None:
    return _symlink_error(tmp_path, directory=True)


@pytest.fixture
def folder_symlinks(folder_symlink_error: str | None) -> None:
    if folder_symlink_error:
        pytest.skip(folder_symlink_error)


@pytest.fixture
def file_symlinks(tmp_path: Path) -> None:
    if reason := _symlink_error(tmp_path, directory=False):
        pytest.skip(reason)


@pytest.fixture
def folder_write_denied(tmp_path: Path) -> None:
    """Require a folder mode that stops this process modifying the folder."""

    with TemporaryDirectory(dir=tmp_path) as scratch:
        folder = Path(scratch)
        mode = folder.stat().st_mode
        folder.chmod(0o555)
        try:
            (folder / "probe").touch()
        except PermissionError:
            return
        finally:
            folder.chmod(mode)
        pytest.skip("a read-only folder mode allows file creation here")


@pytest.fixture
def distinct_trailing_space_folders(tmp_path: Path) -> None:
    """Require the normal path API to distinguish a folder with an end space."""

    with TemporaryDirectory(dir=tmp_path) as scratch:
        folder = Path(scratch) / "seed"
        folder.mkdir()
        spaced = folder.with_name("seed ")
        if spaced.exists() and spaced.samefile(folder):
            pytest.skip("this filesystem treats trailing spaces as part of the same folder")
        spaced.mkdir()


def _is_harness_item(item: pytest.Item) -> bool:
    """Return whether ``item`` belongs to the read-only AST/filesystem agent harness."""

    path = getattr(item, "path", None)
    return path is not None and path.resolve() == _HARNESS_TEST_PATH


def _is_harness_only_session(session: pytest.Session) -> bool:
    """Return whether every collected item in ``session`` is an agent-harness check."""

    return bool(session.items) and all(_is_harness_item(item) for item in session.items)


def _qt_core_available() -> bool:
    """Return whether ``PySide6.QtCore`` can be imported in this environment."""

    try:
        import PySide6.QtCore  # noqa: F401
    except ImportError:
        return False
    return True


def _is_pure_unit_item(request: pytest.FixtureRequest) -> bool:
    """Return whether ``request`` is a pure-unit test that does not request ``qapp``."""

    return (
        request.node.get_closest_marker("unit") is not None and "qapp" not in request.fixturenames
    )


# Process-wide CASTEP keyword-schema state. Several tests rebuild it (refresh_keyword_catalog,
# swapping _candidate_catalog_sources, or pointing the keyword-catalog env vars at a stub) and
# restore it manually after their assertions. A mid-test assertion failure, or an env var leaked
# by another test, would skip that restore and strand the reduced starter catalog globally,
# cascading failures into every later test that reads the schema. The autouse fixture below makes
# the isolation guaranteed: teardown always runs, so the canonical schema is always reinstated.
_SCHEMA_GLOBAL_NAMES = (
    "CELL_KEYWORDS",
    "PARAM_KEYWORDS",
    "SOURCE_KEYWORDS",
    "SCHEMA",
    "CELL_SERIALIZATION_ORDER",
    "PARAM_SERIALIZATION_ORDER",
    "SERIALIZATION_INDEX",
    "CATALOG_SOURCE_INFO",
    "CATALOG_ISSUE",
    "CATALOG_CASTEP_VERSION",
    "_candidate_catalog_sources",
)
_SCHEMA_ENV_VARS = (
    "MUFINDER_CASTEP_KEYWORDS_JSON",
    "MUFINDER_CASTEP_KEYWORDS_JSON_SETUP",
)


@pytest.fixture(autouse=True)
def _isolate_castep_keyword_catalog(request: pytest.FixtureRequest) -> Iterator[None]:
    """Snapshot and restore the global CASTEP keyword schema around every test."""

    if _is_harness_item(request.node):
        yield
        return

    import mufinder.castep_io.schema as schema_module

    saved_globals = {
        name: getattr(schema_module, name)
        for name in _SCHEMA_GLOBAL_NAMES
        if hasattr(schema_module, name)
    }
    saved_env = {name: os.environ.get(name) for name in _SCHEMA_ENV_VARS}
    try:
        yield
    finally:
        for name, value in saved_globals.items():
            setattr(schema_module, name, value)
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


class _LazyCatalogDirectory:
    """Per-test lazy directory allocator under ``_catalog_root``, installed once per session."""

    def __init__(self, root: Path, real_lookup: Callable[[], Path]) -> None:
        self._root = root
        self.real_lookup = real_lookup
        self._current: Path | None = None

    def reset(self) -> None:
        self._current = None

    def __call__(self) -> Path:
        if self._current is None:
            self._current = Path(mkdtemp(dir=self._root))
        return self._current


@pytest.fixture(scope="session")
def _catalog_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("mufinder-app-data")


@pytest.fixture(scope="session")
def _catalog_directory_isolator(
    request: pytest.FixtureRequest, _catalog_root: Path
) -> Iterator[_LazyCatalogDirectory | None]:
    """Install the session-scoped lazy ``_app_data_directory`` wrapper once per worker."""

    if _is_harness_only_session(request.session) or not _qt_core_available():
        yield None
        return

    import mufinder.castep_setup as castep_setup_module

    real_lookup = castep_setup_module._app_data_directory
    allocator = _LazyCatalogDirectory(_catalog_root, real_lookup=real_lookup)
    with pytest.MonkeyPatch.context() as session_patch:
        session_patch.setattr(castep_setup_module, "_app_data_directory", allocator)
        yield allocator


@pytest.fixture(autouse=True)
def _isolate_keyword_catalog_side_effects(
    request: pytest.FixtureRequest,
    _catalog_directory_isolator: _LazyCatalogDirectory | None,
) -> Iterator[None]:
    """Keep catalog installs and catalog prompts away from the real machine.

    The suite normally runs on the bundled starter catalog, the state in which
    the application warns before submitting and offers to install a catalog.
    Unpatched, that would open modal prompts in every submission test and let
    an install write into the developer's real application-data directory.
    Tests of the prompts themselves re-patch ``_show_choice`` or call
    ``monkeypatch.undo()``.
    """

    if _is_harness_item(request.node):
        yield
        return

    if _catalog_directory_isolator is not None:
        _catalog_directory_isolator.reset()

    if _is_pure_unit_item(request):
        if _catalog_directory_isolator is not None:
            import mufinder.castep_setup as castep_setup_module

            if castep_setup_module._app_data_directory is not _catalog_directory_isolator:
                castep_setup_module._app_data_directory = _catalog_directory_isolator
        try:
            yield
        finally:
            if _catalog_directory_isolator is not None:
                _catalog_directory_isolator.reset()
        return

    test_uses_monkeypatch = "monkeypatch" in request.fixturenames
    monkeypatch = request.getfixturevalue("monkeypatch")
    if _catalog_directory_isolator is not None and test_uses_monkeypatch:
        import mufinder.castep_setup as castep_setup_module

        # Expose the real lookup under monkeypatch so GUI tests calling
        # monkeypatch.undo() exercise the real QStandardPaths lookup; reinstate
        # the session wrapper after monkeypatch unwinds so later tests stay isolated.
        castep_setup_module._app_data_directory = _catalog_directory_isolator.real_lookup
        monkeypatch.setattr(castep_setup_module, "_app_data_directory", _catalog_directory_isolator)
        after_qt_cleanup = request.getfixturevalue("_after_qt_cleanup")

        def _reinstate_catalog_wrapper() -> None:
            castep_setup_module._app_data_directory = _catalog_directory_isolator
            _catalog_directory_isolator.reset()

        after_qt_cleanup.callback(_reinstate_catalog_wrapper)

    from mufinder.app.keyword_catalog_guard import CHOICE_CONTINUE, KeywordCatalogGuard

    monkeypatch.setattr(
        KeywordCatalogGuard,
        "_show_choice",
        lambda self, **_kwargs: (CHOICE_CONTINUE, False),
    )
    try:
        yield
    finally:
        if _catalog_directory_isolator is not None:
            _catalog_directory_isolator.reset()


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
os.environ.setdefault("VTK_DEFAULT_RENDER_WINDOW_OFFSCREEN", "1")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

_PYTEST_EXITSTATUS = 0


def _drain_qt_deferred_deletes(app: QApplication) -> None:
    """Force-dispatch Qt DeferredDelete events outside a running event loop."""

    from PySide6.QtCore import QCoreApplication, QEvent

    QCoreApplication.sendPostedEvents(None, 0)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _release_mouse_buttons(app: QApplication) -> None:
    """Release any mouse button Qt still records as held.

    A test that presses without releasing (``QTest.mousePress`` alone) leaves
    ``QGuiApplication.mouseButtons()`` reporting the button as held for every
    later test in the process. Code that reads it then sees a drag that is not
    there: the focus-ring tracker takes a focus change for mouse use and shows
    no ring. A release sent to a window of its own clears the state.
    """

    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtGui import QGuiApplication, QWindow
    from PySide6.QtTest import QTest

    held = QGuiApplication.mouseButtons()
    if held == Qt.MouseButton.NoButton:
        return
    probe = QWindow()
    probe.resize(10, 10)
    for button in (
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.RightButton,
        Qt.MouseButton.MiddleButton,
        Qt.MouseButton.BackButton,
        Qt.MouseButton.ForwardButton,
    ):
        if held & button:
            QTest.mouseRelease(probe, button, Qt.KeyboardModifier.NoModifier, QPoint(5, 5))
    app.processEvents()
    probe.destroy()


# The application property that keeps where the pointer was when ``qapp`` made
# the session's application. A property rather than a module global: a test
# that imports this module as ``tests.conftest`` gets a second copy of it.
_POINTER_START_PROPERTY = "mufinderTestPointerStart"


def _return_the_pointer(app: QApplication) -> bool:
    """Put the offscreen pointer back where it was when the session began.

    ``QTest.mouseMove`` moves the platform's pointer, and it stays where a test
    left it. A window the next test shows and at once moves the mouse onto is
    not yet exposed, so the offscreen platform tells it the pointer has entered
    only when the pointer is over it already: whether its widget is under the
    mouse would depend on which test ran before. Called once the test's windows
    are deleted, so the move reaches none of them. On a real display it does
    nothing rather than move the developer's pointer. Returns whether it moved
    the pointer.
    """

    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QCursor, QGuiApplication

    if QGuiApplication.platformName() != "offscreen":
        return False
    start = app.property(_POINTER_START_PROPERTY)
    if not isinstance(start, QPoint) or QCursor.pos() == start:
        return False
    QCursor.setPos(start)
    return True


def _stop_qt_threads(app: QApplication) -> None:
    """Ask any QThreads parented into the widget tree to stop before teardown."""

    from PySide6.QtCore import QThread
    import shiboken6

    seen: set[int] = set()
    threads: list[QThread] = []
    for owner in [app, *list(app.topLevelWidgets()), *list(app.allWidgets())]:
        try:
            if not shiboken6.isValid(owner):
                continue
            children = owner.findChildren(QThread)
        except (RuntimeError, SystemError):
            continue
        for thread in children:
            marker = id(thread)
            if marker in seen:
                continue
            seen.add(marker)
            threads.append(thread)

    for thread in threads:
        try:
            if shiboken6.isValid(thread) and thread.isRunning():
                thread.quit()
                thread.wait(5000)
        except (RuntimeError, SystemError):
            continue


def _widget_parent_depth(widget: QWidget) -> int:
    """Return how many parent widgets sit above ``widget``."""

    depth = 0
    seen: set[int] = set()
    current: QWidget | None = widget
    while current is not None:
        try:
            parent = current.parentWidget()
        except (RuntimeError, SystemError):
            break
        if parent is None:
            break
        marker = id(parent)
        if marker in seen:
            break
        seen.add(marker)
        depth += 1
        current = parent
    return depth


def _ordered_top_level_widgets(app: QApplication) -> list[QWidget]:
    """Return live non-Desktop top-level widgets, deepest-parented children first."""

    from PySide6.QtCore import Qt
    import shiboken6

    widgets: list[QWidget] = []
    for widget in list(app.topLevelWidgets()):
        try:
            if not shiboken6.isValid(widget):
                continue
            if widget.windowType() == Qt.WindowType.Desktop:
                continue
            widgets.append(widget)
        except (RuntimeError, SystemError):
            continue
    widgets.sort(key=_widget_parent_depth, reverse=True)
    return widgets


#: Number of incremental GUI-test teardowns between full GC unfreeze+collect passes.
_GC_FULL_COLLECT_INTERVAL = 250
#: Incremental collections run since the last full unfreeze+collect pass on this worker.
_gc_incremental_count = 0


def _collect_garbage(*, incremental: bool = False) -> None:
    """Collect reference cycles left by a test, unfreezing on a count-bounded cadence.

    A full ``gc.collect()`` walks every tracked object: around 200k once Qt, VTK, SciPy and
    matplotlib are imported, and more as the session grows. Paid after each of ~4000 tests,
    that dominates suite teardown time. Instead, when ``incremental`` is true, the survivors
    of each collection are frozen into the permanent generation, so the next collection only
    examines objects allocated since, which is what the test that just ran created.

    A frozen object is never collected, so a cycle that outlives one test and becomes garbage
    in a later one would be missed. Every :data:`_GC_FULL_COLLECT_INTERVAL` incremental
    teardowns per worker — and any non-incremental call (including ``pytest_sessionfinish``)
    — unfreezes everything and runs a full collection.
    """

    global _gc_incremental_count
    if not incremental:
        gc.unfreeze()
        _gc_incremental_count = 0
        gc.collect()
        return

    _gc_incremental_count += 1
    if _gc_incremental_count >= _GC_FULL_COLLECT_INTERVAL:
        gc.unfreeze()
        _gc_incremental_count = 0
    gc.collect()
    gc.freeze()


def _cleanup_qt_application(
    app: QApplication,
    *,
    quit_app: bool = False,
    incremental_gc: bool = False,
) -> None:
    """Close, delete, and flush leaked widgets from the shared QApplication."""

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QMainWindow
    import shiboken6

    from mufinder.app.theme import cleanup_theme_runtime, detach_theme_trackers

    if quit_app:
        cleanup_theme_runtime(app)
    else:
        detach_theme_trackers(app)
    _release_mouse_buttons(app)
    _stop_qt_threads(app)
    # Close non-Desktop top-level windows deepest-parent-first without spinning
    # the event loop in between: QDialog.closeEvent runs reject()/finished only
    # while the dialog is still visible, so dialogs must close before any queued
    # worker signal is delivered (and before hiding or closing their parent).
    # Hiding QMainWindow immediately before close (and marking dirty dialogs as
    # discard-confirmed) skips modal save/discard prompts during teardown.
    for widget in _ordered_top_level_widgets(app):
        try:
            if not shiboken6.isValid(widget):
                continue
            if isinstance(widget, QMainWindow):
                if widget.isVisible():
                    widget.hide()
            elif hasattr(widget, "_discard_confirmed"):
                widget._discard_confirmed = True
            widget.close()
        except (RuntimeError, SystemError):
            continue
    # Deliver Enter/Leave and queued worker events after windows have closed
    # (so late worker results are dropped) and before deleteLater destroys them.
    app.processEvents()
    for widget in list(app.allWidgets()):
        try:
            if not shiboken6.isValid(widget) or widget.parent() is not None:
                continue
            # Qt makes a desktop widget of its own once the pointer leaves a child
            # with a cursor, and keeps a plain pointer to it for the life of the
            # application: deleting it leaves that pointer dangling, and a later
            # test that hides a plot canvas under the pointer crashes on it.
            if widget.windowType() == Qt.WindowType.Desktop:
                continue
            widget.deleteLater()
        except (RuntimeError, SystemError):
            continue
    _drain_qt_deferred_deletes(app)
    if _return_the_pointer(app):
        # Handle the move's events, and delete anything they leave for deletion.
        _drain_qt_deferred_deletes(app)
    _collect_garbage(incremental=incremental_gc)
    if quit_app:
        app.quit()
        app.processEvents()


_session_garbage_collector: GuiGarbageCollector | None = None
_CANONICAL_THEME_STATE_ATTR = "_mufinder_canonical_theme_state"


def _is_canonical_theme_state(app: QApplication) -> bool:
    """Return whether ``app`` and ``theme`` match the canonical session snapshot."""

    from PySide6.QtWidgets import QToolTip
    import shiboken6

    from mufinder.app import theme as theme_module

    canonical = getattr(app, _CANONICAL_THEME_STATE_ATTR, None)
    if canonical is None:
        return True
    return (
        theme_module._APPLIED_THEME_STATE == canonical
        and theme_module._CURRENT_PALETTE.mode == theme_module.THEME_LIGHT
        and theme_module._CURRENT_TYPE_SCALE == theme_module.TYPE_SCALE
        and theme_module.type_scale() == theme_module.TYPE_SCALE
        and theme_module._FONTS_LOADED
        and theme_module._BASE_STYLE_APP is app
        and theme_module._BASE_STYLE_INSTANCE is not None
        and shiboken6.isValid(theme_module._BASE_STYLE_INSTANCE)
        and app.styleSheet() == canonical.stylesheet
        and app.palette() == canonical.app_palette
        and QToolTip.palette() == canonical.tooltip_palette
        and app.font() == canonical.font
    )


def _restore_canonical_theme_if_drifted(app: QApplication) -> bool:
    """Restore ``app`` to the canonical light theme at designed scale when drifted.

    Returns ``True`` when restoration ran and ``False`` when ``app`` was already
    in its canonical state (taking the ``O(1)`` no-op fast path).
    """

    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QToolTip

    from mufinder.app import theme as theme_module

    canonical = getattr(app, _CANONICAL_THEME_STATE_ATTR, None)
    if canonical is None or _is_canonical_theme_state(app):
        return False

    # Restore the canonical palettes before apply_theme so _build_palette()'s
    # QPalette() baseline never inherits mutated non-overridden roles (such as Link).
    app.setPalette(QPalette(canonical.app_palette))
    QToolTip.setPalette(QPalette(canonical.tooltip_palette))
    if theme_module._APPLIED_THEME_STATE != canonical:
        theme_module._APPLIED_THEME_STATE = None

    theme_module.apply_theme(app, theme_module.THEME_LIGHT)
    theme_module.detach_theme_trackers(app)
    _drain_qt_deferred_deletes(app)
    return True


@pytest.fixture(scope="session")
def qapp() -> Generator[QApplication, None, None]:
    """Provide one QApplication instance for all UI tests.

    Like the application, the session frees reference cycles on the GUI thread
    only (``mufinder.app.gui_garbage_collector``), so a worker thread a test
    starts never frees a Qt object. The session starts in MuFinder's light
    theme at the designed text scale (12 px general system font, ``text_scale()
    == 1.0``) with theme trackers detached.
    """

    from PySide6.QtGui import QCursor, QFont, QFontDatabase
    from PySide6.QtWidgets import QApplication

    from mufinder.app import theme as theme_module
    from mufinder.app.gui_garbage_collector import install_gui_garbage_collector
    from mufinder.app.table_keyboard import install_screen_tab_order

    global _session_garbage_collector
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    if app.property(_POINTER_START_PROPERTY) is None:
        app.setProperty(_POINTER_START_PROPERTY, QCursor.pos())
    app.setQuitOnLastWindowClosed(False)
    _session_garbage_collector = install_gui_garbage_collector(app)
    install_screen_tab_order(app)

    session_patch = pytest.MonkeyPatch()
    real_system_font = QFontDatabase.systemFont

    def _canonical_system_font(kind: QFontDatabase.SystemFont) -> QFont:
        font = real_system_font(kind)
        if kind == QFontDatabase.SystemFont.GeneralFont:
            font = QFont(font)
            font.setPixelSize(12)
        return font

    session_patch.setattr(QFontDatabase, "systemFont", staticmethod(_canonical_system_font))
    theme_module.apply_theme(app, theme_module.THEME_LIGHT)
    theme_module.detach_theme_trackers(app)
    _drain_qt_deferred_deletes(app)
    setattr(app, _CANONICAL_THEME_STATE_ATTR, theme_module._APPLIED_THEME_STATE)

    try:
        yield app
    finally:
        session_patch.undo()
        if hasattr(app, _CANONICAL_THEME_STATE_ATTR):
            delattr(app, _CANONICAL_THEME_STATE_ATTR)
        _session_garbage_collector.stop()
        _session_garbage_collector = None
        _cleanup_qt_application(app, quit_app=True)


@pytest.fixture
def fresh_focus_tracker(qapp: QApplication) -> None:
    """The application's theme with a new focus tracker, as ``main`` starts one.

    The tracker is what scrolls a control into view and rings it, and a new one has not
    seen an earlier test's keyboard use.
    """

    from mufinder.app.theme import THEME_LIGHT, apply_theme, detach_theme_trackers

    detach_theme_trackers(qapp)
    apply_theme(qapp, THEME_LIGHT)


@pytest.fixture
def _after_qt_cleanup(
    request: pytest.FixtureRequest, _isolate_qsettings: None
) -> Iterator[ExitStack]:
    """Restore application state after widgets are deleted and monkeypatches unwind.

    Depends on ``_isolate_qsettings`` so Qt windows close, flush close-time
    settings, delete widgets, and run teardown GC before ``QSettings`` switches
    back to the session root.
    """

    del _isolate_qsettings
    try:
        with ExitStack() as callbacks:
            yield callbacks
    finally:
        if (
            not _is_harness_item(request.node)
            and not _is_pure_unit_item(request)
            and sys.modules.get("PySide6.QtWidgets") is not None
        ):
            from PySide6.QtWidgets import QApplication

            app = QApplication.instance()
            if app is not None:
                _restore_canonical_theme_if_drifted(app)


@pytest.fixture
def restore_app_theme(qapp: QApplication, _after_qt_cleanup: ExitStack) -> QApplication:
    """Snapshot and restore the QApplication's exact theme and style state around a test.

    The session ``qapp`` starts in MuFinder's canonical light theme at the designed
    text scale, and per-test teardown automatically restores canonical drift after
    monkeypatches unwind. Tests that explicitly switch themes, text scale, palettes,
    fonts, or stylesheets can still request this fixture to snapshot and restore
    their exact entry state immediately after widget deletion.
    """

    from PySide6.QtGui import QFont, QPalette
    from PySide6.QtWidgets import QToolTip

    from mufinder.app import theme as theme_module

    previous_sheet = qapp.styleSheet()
    previous_palette = QPalette(qapp.palette())
    # apply_theme sets the tooltips' own palette as well as the application's.
    previous_tooltip_palette = QPalette(QToolTip.palette())
    previous_font = QFont(qapp.font())
    previous_style = qapp.style().objectName() if qapp.style() is not None else ""
    previous_theme_palette = theme_module._CURRENT_PALETTE
    previous_type_scale = theme_module._CURRENT_TYPE_SCALE
    previous_applied_state = theme_module._APPLIED_THEME_STATE

    # Changing the application style repolishes every live widget. Wait until
    # the windows are gone, even if the test or its cleanup raised.
    @_after_qt_cleanup.callback
    def restore() -> None:
        if previous_sheet:
            theme_module.apply_theme(qapp, previous_theme_palette.mode)
            # apply_theme installs event filters. Teardown has already run.
            theme_module.detach_theme_trackers(qapp)
        elif previous_style:
            qapp.setStyle(previous_style)
        if qapp.styleSheet() != previous_sheet:
            qapp.setStyleSheet(previous_sheet)
        qapp.setPalette(previous_palette)
        qapp.setFont(previous_font)
        theme_module._CURRENT_PALETTE = previous_theme_palette
        theme_module._CURRENT_TYPE_SCALE = previous_type_scale
        theme_module._APPLIED_THEME_STATE = previous_applied_state
        QToolTip.setPalette(previous_tooltip_palette)
        _drain_qt_deferred_deletes(qapp)

    return qapp


@pytest.fixture
def designed_text_scale(restore_app_theme: QApplication) -> Iterator[QApplication]:
    """The light theme at the designed text size, for tests of exact page widths.

    The session's ``qapp`` already starts in the light theme at the designed text
    scale; this fixture ensures that state explicitly and restores any changes the
    test makes via ``restore_app_theme``.
    """
    from mufinder.app import theme as theme_module

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(theme_module, "text_scale", lambda: 1.0)
        theme_module.apply_theme(restore_app_theme, theme_module.THEME_LIGHT)
        yield restore_app_theme


@pytest.fixture
def light_theme_at_text_scale(restore_app_theme: QApplication, request) -> Iterator[float]:
    """The light theme at the desktop text scale given as the test's (indirect) parameter.

    The application's theme, font and type scale from before the test are restored after it.
    """
    from mufinder.app import theme as theme_module

    scale = request.param
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(theme_module, "text_scale", lambda: scale)
        theme_module.apply_theme(restore_app_theme, theme_module.THEME_LIGHT)
        yield scale


@pytest.fixture
def without_session_garbage_collector(qapp: QApplication) -> Iterator[None]:
    """Stop the session's garbage collector for one test, which turns automatic collection back on."""

    assert _session_garbage_collector is not None
    _session_garbage_collector.stop()
    try:
        yield
    finally:
        _session_garbage_collector.start()


#: Bounded wait for tracked unparented worker threads during per-test Qt teardown.
_TRACKED_THREAD_WAIT_MS = 5000


def _is_running_qthread(thread: object) -> bool:
    """Return whether ``thread`` is a live, still-running ``QThread``."""

    import shiboken6

    try:
        return shiboken6.isValid(thread) and bool(thread.isRunning())
    except (RuntimeError, SystemError):
        return False


def _wait_for_qthread(thread: object, *, quit_first: bool, timeout_ms: int) -> None:
    """Optionally ask ``thread`` to quit and wait up to ``timeout_ms`` for it to stop."""

    import shiboken6

    try:
        if not shiboken6.isValid(thread) or not thread.isRunning():
            return
        if quit_first:
            thread.quit()
            # A first quit can race with QThread.exec() startup; retry once after a short wait.
            first_wait = min(timeout_ms, 500)
            if not thread.wait(first_wait):
                remaining = timeout_ms - first_wait
                if remaining > 0 and shiboken6.isValid(thread) and thread.isRunning():
                    thread.quit()
                    thread.wait(remaining)
        else:
            thread.wait(timeout_ms)
    except (RuntimeError, SystemError):
        return


def _cleanup_tracked_qt_threads(
    app: QApplication, *, timeout_ms: int = _TRACKED_THREAD_WAIT_MS
) -> None:
    """Stop and verify tracked unparented ``QThread`` registries without importing ``mufinder.app``."""

    stopped_any = False

    scan_module = sys.modules.get("mufinder.app.relaxation_import_dialog")
    live_scans = getattr(scan_module, "_LIVE_SCANS", None) if scan_module is not None else None
    if live_scans:
        scan_entries = list(live_scans)
        # Call worker.stop() on every active scan before quitting its QThread:
        # RelaxationScanWorker polls a cooperative stop event, so quit() alone
        # cannot interrupt an active scan.
        for _thread, worker in scan_entries:
            stop = getattr(worker, "stop", None)
            if callable(stop):
                stop()
        for thread, _worker in scan_entries:
            _wait_for_qthread(thread, quit_first=True, timeout_ms=timeout_ms)
        stopped_any = True

    attempt_module = sys.modules.get("mufinder.app.cluster_connection_check")
    live_attempts = (
        getattr(attempt_module, "_LIVE_ATTEMPTS", None) if attempt_module is not None else None
    )
    if live_attempts:
        for thread, _worker in list(live_attempts):
            _wait_for_qthread(thread, quit_first=True, timeout_ms=timeout_ms)
        stopped_any = True

    uep_module = sys.modules.get("mufinder.app.uep_wizard")
    abandoned_uep = (
        getattr(uep_module, "_ABANDONED_UEP_THREADS", None) if uep_module is not None else None
    )
    if abandoned_uep:
        for thread in list(abandoned_uep):
            _wait_for_qthread(thread, quit_first=False, timeout_ms=timeout_ms)
        stopped_any = True

    if stopped_any:
        _drain_qt_deferred_deletes(app)

    if live_scans is not None:
        running_scans = [
            thread for thread, _worker in list(live_scans) if _is_running_qthread(thread)
        ]
        assert not running_scans, "a test left a relaxation scan thread running"

    if live_attempts is not None:
        running_attempts = [
            thread for thread, _worker in list(live_attempts) if _is_running_qthread(thread)
        ]
        assert not running_attempts, "a test left a cluster connection check thread running"

    if uep_module is not None and abandoned_uep is not None:
        uep_abandoned = getattr(uep_module, "uep_worker_threads_abandoned", None)
        if callable(uep_abandoned):
            still_running = bool(uep_abandoned())
            if not still_running and stopped_any:
                _drain_qt_deferred_deletes(app)
        else:
            still_running = any(_is_running_qthread(thread) for thread in list(abandoned_uep))
        assert not still_running, "a test left a UEP worker thread running"

    # A test that makes closing give up on the cluster worker must release it
    # and let its thread end: a QThread still running at exit aborts the run.
    cluster_module = sys.modules.get("mufinder.app.cluster_controller")
    if cluster_module is not None:
        assert not cluster_module.worker_threads_abandoned(), (
            "a test left a cluster worker thread running"
        )


@pytest.fixture(autouse=True)
def _cleanup_qt_state_per_test(
    request: pytest.FixtureRequest, _fake_pyvista_qt_backend: None, _after_qt_cleanup: ExitStack
) -> Iterator[None]:
    """Ensure Qt widgets and filters from one test do not leak into the next.

    It runs before the fake PyVista backend is removed, so a structure viewer a
    pending timer creates while the cleanup processes events still gets the fakes.
    """

    yield

    if _is_pure_unit_item(request) or sys.modules.get("PySide6.QtWidgets") is None:
        return

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return

    from mufinder.app.workflow_table_utils import KEYBOARD_MENU_ECHO
    from tests.support.qt import release_keyboard_modifiers

    # A modifier a test's key click left recorded as held would act on the next test.
    release_keyboard_modifiers()
    # Nor may a menu a test opened from the keyboard swallow the next test's key.
    KEYBOARD_MENU_ECHO.forget()
    _cleanup_qt_application(app, incremental_gc=True)
    _cleanup_tracked_qt_threads(app)


@pytest.fixture
def main_window(qapp: QApplication):
    """A fresh ``MainWindow``.

    It needs no explicit close: the per-test Qt cleanup above closes and deletes
    every top-level widget once the test finishes.
    """

    from mufinder.app.main_window import MainWindow

    return MainWindow()


@pytest.fixture
def shown_main_window(main_window):
    """The ``main_window`` for a test that shows it.

    Per-test Qt cleanup detaches theme hooks, releases mouse buttons, asks
    parented worker threads to quit, closes child top-level windows first, and
    hides the main window immediately before closing it so a shown window with
    a project open skips the save prompt without premature teardown races.
    """

    return main_window


@pytest.fixture
def tiny_read_pieces(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cut a stoppable CASTEP read into tiny pieces, so a small file is read in many.

    Every cut then lands inside lines and matches, and a fixture-sized output
    stands in for a large one.
    """

    from mufinder.castep_io import stoppable_read

    monkeypatch.setattr(stoppable_read, "CHARACTERS_PER_CHECK", 97)
    monkeypatch.setattr(stoppable_read, "LINES_PER_CHECK", 3)
    monkeypatch.setattr(stoppable_read, "LONGEST_MATCH_CHARACTERS", 500)


@pytest.fixture
def project_with_host(main_window, tmp_path):
    """``(window, service, document)`` for a project with the default host structure loaded.

    The host is :func:`tests.support.structures.host_structure`; reach it through
    ``document.project.host_structure_id``.
    """

    from tests.support.main_window import open_project_with_host

    service, document, _host = open_project_with_host(main_window, tmp_path)
    return main_window, service, document


@pytest.fixture(autouse=True)
def confirmed_destructive_actions(
    request: pytest.FixtureRequest,
) -> list[dict[str, str]]:
    """Answer every destructive-action confirmation with "go ahead", and record it.

    ``workflow_table_utils.confirm_destructive`` opens a modal dialog, which can
    never be right in a test: it would block until the per-test timeout. So it
    is replaced for every test with a stub that accepts. A test that cares
    requests this fixture to inspect the recorded prompts, or patches the
    function itself to decline.
    """

    prompts: list[dict[str, str]] = []
    if _is_pure_unit_item(request):
        return prompts

    from mufinder.app import workflow_table_utils

    monkeypatch = request.getfixturevalue("monkeypatch")

    def _accept(
        _parent,
        title,
        text,
        detail="",
        accept_label="Remove",
        reject_label="Cancel",
        *,
        detailed_text="",
    ) -> bool:
        prompt = {
            "title": title,
            "text": text,
            "detail": detail,
            "accept_label": accept_label,
            "reject_label": reject_label,
        }
        if detailed_text:
            prompt["detailed_text"] = detailed_text
        prompts.append(prompt)
        return True

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _accept)
    return prompts


@pytest.fixture(autouse=True)
def answered_choices(
    request: pytest.FixtureRequest,
) -> list[dict[str, object]]:
    """Answer every ``confirm_choice`` question with its default, and record it.

    Like :func:`confirm_destructive`, ``workflow_table_utils.confirm_choice``
    opens a modal dialog that would block a test. Each prompt is recorded with
    its ``choices``, ``default`` and ``escape`` keys; a test that needs another
    answer patches the function itself.
    """

    prompts: list[dict[str, object]] = []
    if _is_pure_unit_item(request):
        return prompts

    from mufinder.app import workflow_table_utils

    monkeypatch = request.getfixturevalue("monkeypatch")

    def _default(_parent, title, text, choices, *, default, escape, **kwargs) -> str:
        prompts.append(
            {
                "title": title,
                "text": text,
                "choices": list(choices),
                "default": default,
                "escape": escape,
                **kwargs,
            }
        )
        return default

    monkeypatch.setattr(workflow_table_utils, "confirm_choice", _default)
    return prompts


@pytest.fixture(autouse=True)
def _stop_unused_message_box_answers() -> Iterator[None]:
    """Stop an ``answer_next_message_box`` left waiting, so it cannot answer a later test's box."""

    yield
    if "tests.support.qt" in sys.modules:
        from tests.support.qt import stop_waiting_message_box_answers

        stop_waiting_message_box_answers()


@pytest.fixture(autouse=True)
def _record_mac_message_title(request: pytest.FixtureRequest) -> None:
    """macOS discards message-box titles. Capture what the application requested."""

    if sys.platform != "darwin" or _is_pure_unit_item(request):
        return

    from PySide6.QtWidgets import QMessageBox

    monkeypatch = request.getfixturevalue("monkeypatch")

    set_title = QMessageBox.setWindowTitle

    def record(box: QMessageBox, title: str) -> None:
        box.setProperty("requestedTitle", title)
        set_title(box, title)

    monkeypatch.setattr(QMessageBox, "setWindowTitle", record)


_QSETTINGS_COUNTER = itertools.count(1)


@pytest.fixture(scope="session", autouse=True)
def _isolate_qsettings_session(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Redirect QSettings for the whole session, so wider-scoped fixtures are covered."""

    root = tmp_path_factory.mktemp("qsettings-session")
    if not _is_harness_only_session(request.session) and _qt_core_available():
        from mufinder.settings import use_temporary_settings

        use_temporary_settings(root)
    return root


@pytest.fixture(autouse=True)
def _isolate_qsettings(
    request: pytest.FixtureRequest, _isolate_qsettings_session: Path
) -> Iterator[None]:
    """Give each GUI test its own QSettings store without eager ``tmp_path`` mkdirs.

    GUI tests that already request ``tmp_path`` keep using ``tmp_path`` as their
    settings root; other GUI tests bind a unique, non-materialized path
    ``_isolate_qsettings_session / f"t-{n}"`` via ``use_temporary_settings`` so
    zero directories are created unless ``QSettings`` actually flushes to disk.
    Pure ``unit`` tests share the worker's session temp store.

    ``_after_qt_cleanup`` depends on this fixture so Qt windows close, flush
    close-time settings, delete widgets, and run teardown GC before ``QSettings``
    switches back to the session root.
    """

    if _is_pure_unit_item(request) or not _qt_core_available():
        yield
        return

    from mufinder.settings import use_temporary_settings

    if "tmp_path" in request.fixturenames:
        settings_root = request.getfixturevalue("tmp_path")
    else:
        settings_root = _isolate_qsettings_session / f"t-{next(_QSETTINGS_COUNTER)}"
    use_temporary_settings(settings_root)
    try:
        yield
    finally:
        use_temporary_settings(_isolate_qsettings_session)


@pytest.fixture(autouse=True)
def _fake_pyvista_qt_backend(request: pytest.FixtureRequest) -> Iterator[None]:
    """Replace crash-prone QtInteractor widgets with lightweight Qt fakes during tests.

    The fakes use a patcher of their own rather than the test's ``monkeypatch``, so
    they outlive the test's patches and stay in place through the per-test Qt
    cleanup, which depends on this fixture.
    """

    if "qapp" not in request.fixturenames:
        yield
        return

    pv = pytest.importorskip("pyvista")

    from mufinder.app import atomic_structure_viewer as atomic_structure_viewer_module
    from tests.support.pyvista_fakes import FakePyVistaCanvas, FakePyVistaTriadCanvas

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(atomic_structure_viewer_module, "_pyvista_modules", lambda: (pv, object()))
        patch.setattr(atomic_structure_viewer_module, "_PyVistaCanvas", FakePyVistaCanvas)
        patch.setattr(atomic_structure_viewer_module, "_PyVistaTriadCanvas", FakePyVistaTriadCanvas)
        yield


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Record final status and perform last Qt cleanup before interpreter shutdown."""

    global _PYTEST_EXITSTATUS
    _PYTEST_EXITSTATUS = int(exitstatus)

    if sys.modules.get("PySide6.QtWidgets") is not None:
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is not None:
            _cleanup_qt_application(app)
    if _gc_incremental_count > 0 or gc.get_freeze_count() > 0:
        _collect_garbage(incremental=False)

    # pytest-split writes the cache at session finish before this trylast hook.
    # Only the controller sees the reports of all workers.
    config = session.config
    if config.getoption("store_durations", False) and not hasattr(config, "workerinput"):
        from tests.support.shard_durations import count_grouped_tests_once

        reporter = config.pluginmanager.get_plugin("terminalreporter")
        reports = (report for group in reporter.stats.values() for report in group)
        count_grouped_tests_once(Path(config.getoption("durations_path")), reports)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Auto-mark GUI tests for fast local selection and strict marker hygiene."""

    del config
    for item in items:
        marker_names = {marker.name for marker in item.iter_markers()}
        if marker_names & {"unit", "gui"}:
            continue
        fixturenames = set(getattr(item, "fixturenames", ()))
        path = getattr(item, "path", None)
        is_app_test = path is not None and "tests/app/" in path.as_posix()
        if "qapp" in fixturenames or is_app_test:
            item.add_marker(pytest.mark.gui)
        else:
            item.add_marker(pytest.mark.unit)


@atexit.register
def _force_exit_before_extension_teardown() -> None:
    """Bypass crash-prone C-extension finalization after pytest completes."""

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_PYTEST_EXITSTATUS)


@pytest.fixture
def real_muesr() -> None:
    """Skip a test unless the real muesr and muLFC engines import."""

    from mufinder.science.magnetic_fields import (
        MagneticFieldDependencyError,
        _load_muesr_engines,
    )

    try:
        _load_muesr_engines()
    except MagneticFieldDependencyError as exc:
        pytest.skip(str(exc))


@pytest.fixture
def long_tmp_path(tmp_path: Path) -> Path:
    """Exercise full seed lengths even when Windows limits ordinary paths to MAX_PATH."""

    if os.name != "nt":
        return tmp_path
    absolute = str(tmp_path.resolve(strict=True))
    if absolute.startswith("\\\\?\\"):
        return Path(absolute)
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)
