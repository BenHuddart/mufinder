"""Entrypoint tests for mufinder.main."""

from __future__ import annotations

from types import ModuleType
from types import SimpleNamespace
import os
import subprocess
import sys
from typing import Any

import pytest

import mufinder.native_threads as native_threads_module

pytestmark = pytest.mark.gui
main_module: Any = None


@pytest.fixture(scope="module", autouse=True)
def _import_main_module() -> None:
    """Import ``mufinder.main`` only when these GUI entrypoint tests execute."""

    global main_module
    import mufinder.main as imported

    main_module = imported


@pytest.fixture(autouse=True)
def _bare_command_line(monkeypatch):
    """Run every entry-point test as a bare ``mufinder``, not with pytest's arguments."""

    monkeypatch.setattr(sys, "argv", ["mufinder"])


@pytest.fixture(autouse=True)
def pyvista_imports(monkeypatch) -> list[str]:
    """Record each start of the background PyVista import instead of running it."""

    started: list[str] = []
    monkeypatch.setattr(
        main_module, "_start_pyvista_import", lambda: started.append("import started")
    )
    return started


@pytest.fixture(autouse=True)
def _unsized_thread_pools(monkeypatch):
    """Start every test with no thread-pool variables, and restore them afterwards."""

    for name in native_threads_module.THREAD_POOL_VARIABLES:
        # setenv first, so monkeypatch removes what run() sets even when the
        # variable was absent (delenv of an absent name records nothing to undo).
        monkeypatch.setenv(name, "1")
        monkeypatch.delenv(name)
    monkeypatch.setattr(native_threads_module, "_capped_variables", ())


class _FakeApp:
    # The command line after Qt has removed its own options; tests set it per run.
    cli_arguments: list[str] = []

    def __init__(self, argv):
        self.argv = argv
        self.app_name = None
        self.org_name = None
        self.window_icon = None
        self.events_processed = False

    def setApplicationName(self, value):
        self.app_name = value

    def setOrganizationName(self, value):
        self.org_name = value

    def setWindowIcon(self, icon):
        self.window_icon = icon

    def processEvents(self):
        self.events_processed = True

    def arguments(self):
        return ["mufinder", *self.cli_arguments]

    def exec(self):
        return 77


class _FakeWindow:
    def __init__(self):
        self.shown = False

    def show(self):
        self.shown = True


class _FakeSplash:
    def __init__(self):
        self.shown = False
        self.progress = []
        self.finished_with = None

    def show(self):
        self.shown = True

    def set_progress(self, value, message):
        self.progress.append((value, message))

    def finish(self, window):
        self.finished_with = window


def test_run_bootstraps_qt_and_returns_exit_code(monkeypatch):
    created = {}

    def fake_app(argv):
        app = _FakeApp(argv)
        created["app"] = app
        return app

    def fake_window_ctor():
        win = _FakeWindow()
        created["window"] = win
        return win

    monkeypatch.setattr(main_module, "QApplication", fake_app)
    monkeypatch.setattr(main_module, "_main_window_ctor", lambda: fake_window_ctor)
    monkeypatch.setattr(
        main_module, "_apply_saved_castep_environment", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(main_module, "_app_icon", lambda: "icon-object")
    monkeypatch.setattr(main_module, "_install_text_editing_shortcuts", lambda _app: None)
    monkeypatch.setattr(
        main_module,
        "_install_gui_garbage_collector",
        lambda app: created.setdefault("collected_by", app),
    )
    monkeypatch.setattr(
        main_module,
        "_theme_helpers",
        lambda: (
            lambda *_args, **_kwargs: "light",
            lambda _settings: "system",
        ),
    )
    monkeypatch.setattr(main_module, "_splash_screen_ctor", lambda: _FakeSplash)

    code = main_module.run()

    assert code == 77
    assert created["app"].app_name == "MuFinder"
    assert created["app"].org_name == "MuFinder"
    assert created["app"].window_icon == "icon-object"
    assert created["window"].shown is True
    assert created["app"].events_processed is True
    assert created["collected_by"] is created["app"]


def test_run_orders_the_splash_the_main_window_and_what_waits_for_it(monkeypatch):
    """The import blocks, so its message is drawn first; the rest waits for the window."""

    events = []
    window = _FakeWindow()
    window.show = lambda: events.append("window shown")

    class _RecordingSplash(_FakeSplash):
        def show(self):
            events.append("splash shown")

        def set_progress(self, _value, message):
            events.append(message)

    class _RecordingApp(_FakeApp):
        def processEvents(self, *_args):
            events.append("drawn")

    def main_window_ctor():
        events.append("window imported")
        return lambda: window

    monkeypatch.setattr(
        main_module, "_install_screen_tab_order", lambda _app: events.append("hook installed")
    )
    monkeypatch.setattr(
        main_module, "_start_pyvista_import", lambda: events.append("import started")
    )
    monkeypatch.setattr(main_module, "QApplication", _RecordingApp)
    monkeypatch.setattr(main_module, "_install_gui_garbage_collector", lambda _app: None)
    monkeypatch.setattr(main_module, "_main_window_ctor", main_window_ctor)
    monkeypatch.setattr(
        main_module, "_apply_saved_castep_environment", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(main_module, "_app_icon", lambda: "icon-object")
    monkeypatch.setattr(main_module, "_install_text_editing_shortcuts", lambda _app: None)
    monkeypatch.setattr(
        main_module,
        "_theme_helpers",
        lambda: (lambda *_args, **_kwargs: "light", lambda _settings: "system"),
    )
    monkeypatch.setattr(main_module, "_splash_screen_ctor", lambda: _RecordingSplash)

    assert main_module.run() == 77

    message = events.index("Building main window…")
    assert events[message : message + 3] == ["Building main window…", "drawn", "window imported"]
    order = ["splash shown", "window imported", "window shown", "hook installed", "import started"]
    assert [event for event in events if event in order] == order


class _ProjectWindow(_FakeWindow):
    """A window double that records the command-line project and page requests."""

    def __init__(self, *, opens=True):
        super().__init__()
        self.opens = opens
        self.calls = []

    def open_project(self, path):
        self.calls.append(("open", path, self.shown))
        return self.opens

    def show_page(self, route):
        self.calls.append(("page", route))
        return True


def _run_with_arguments(monkeypatch, arguments, window, *, app_factory=_FakeApp):
    """Run the entry point with ``arguments`` and return the deferred callbacks."""

    monkeypatch.setattr(_FakeApp, "cli_arguments", list(arguments))
    monkeypatch.setattr(main_module, "QApplication", app_factory)
    monkeypatch.setattr(main_module, "_install_gui_garbage_collector", lambda _app: None)
    monkeypatch.setattr(main_module, "_main_window_ctor", lambda: lambda: window)
    monkeypatch.setattr(
        main_module, "_apply_saved_castep_environment", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(main_module, "_app_icon", lambda: "icon-object")
    monkeypatch.setattr(main_module, "_install_text_editing_shortcuts", lambda _app: None)
    monkeypatch.setattr(
        main_module,
        "_theme_helpers",
        lambda: (
            lambda *_args, **_kwargs: "light",
            lambda _settings: "system",
        ),
    )
    monkeypatch.setattr(main_module, "_splash_screen_ctor", lambda: _FakeSplash)
    scheduled = []
    monkeypatch.setattr(
        main_module.QTimer,
        "singleShot",
        lambda delay, callback: scheduled.append(callback),
    )
    assert main_module.run() == 77
    return scheduled


def test_run_without_a_project_argument_opens_nothing(monkeypatch):
    window = _ProjectWindow()

    scheduled = _run_with_arguments(monkeypatch, [], window)

    assert scheduled == []
    assert window.calls == []


def test_run_opens_the_project_argument_after_the_window_is_shown(
    monkeypatch, tmp_path, pyvista_imports
):
    window = _ProjectWindow()
    project = tmp_path / "Example.mufinder"

    scheduled = _run_with_arguments(monkeypatch, [str(project), "--page", "uep"], window)

    # Nothing loads until the event loop runs the deferred open; PyVista is on its way.
    assert window.calls == []
    assert pyvista_imports == ["import started"]
    assert len(scheduled) == 1
    scheduled[0]()
    assert window.calls == [("open", project, True), ("page", "uep")]


def test_run_skips_the_page_when_the_project_fails_to_open(monkeypatch, tmp_path):
    window = _ProjectWindow(opens=False)
    project = tmp_path / "missing.mufinder"

    scheduled = _run_with_arguments(monkeypatch, [str(project), "--page", "uep"], window)
    scheduled[0]()

    # The window reported the failure itself; the app keeps running on the welcome page.
    assert window.calls == [("open", project, True)]


def _refuse_qt_startup(*_args):
    raise AssertionError("the command line must be checked before Qt starts")


def test_page_without_a_project_is_a_usage_error_before_qt_starts(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["mufinder", "--page", "uep"])
    monkeypatch.setattr(main_module, "QApplication", _refuse_qt_startup)

    with pytest.raises(SystemExit) as exit_info:
        main_module.run()

    assert exit_info.value.code == 2
    assert "--page needs a project" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [[], ["--no-drawing"]])
def test_self_test_runs_in_the_started_application_and_sets_the_exit_code(
    monkeypatch, tmp_path, pyvista_imports, extra
):
    import mufinder.app.self_test as self_test_module

    report = tmp_path / "report.txt"
    ran = []
    monkeypatch.setattr(
        self_test_module, "run_self_test", lambda path, *, draw: ran.append((path, draw)) or 3
    )
    exits = []
    monkeypatch.setattr(_FakeApp, "exit", lambda _app, code: exits.append(code), raising=False)
    window = _ProjectWindow()

    scheduled = _run_with_arguments(monkeypatch, ["--self-test", str(report), *extra], window)

    # Only the self-test is waiting: no project, no catalog prompt, no background import.
    assert len(scheduled) == 1 and pyvista_imports == []
    scheduled[0]()
    assert ran == [(report, not extra)]
    assert exits == [3]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--no-drawing"], "--no-drawing needs --self-test"),
        (["Example.mufinder", "--self-test", "report.txt"], "--self-test opens no project"),
    ],
)
def test_self_test_usage_errors_come_before_qt_starts(monkeypatch, capsys, arguments, message):
    monkeypatch.setattr(sys, "argv", ["mufinder", *arguments])
    monkeypatch.setattr(main_module, "QApplication", _refuse_qt_startup)

    with pytest.raises(SystemExit) as exit_info:
        main_module.run()

    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


def test_help_lists_the_project_argument_before_qt_starts(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["mufinder", "--help"])
    monkeypatch.setattr(main_module, "QApplication", _refuse_qt_startup)

    with pytest.raises(SystemExit) as exit_info:
        main_module.run()

    assert exit_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "project" in help_text
    assert "--page" in help_text
    assert "polarisation" not in main_module.PAGE_ROUTES
    assert "magnetic_fields" in main_module.PAGE_ROUTES


def test_qt_options_are_left_for_qt_before_it_starts(monkeypatch, tmp_path):
    window = _ProjectWindow()
    project = tmp_path / "Example.mufinder"
    # Qt removes ``-platform xcb`` before arguments() reaches the real parse.
    monkeypatch.setattr(sys, "argv", ["mufinder", "-platform", "xcb", str(project)])

    scheduled = _run_with_arguments(monkeypatch, [str(project)], window)
    scheduled[0]()

    assert window.calls == [("open", project, True)]


def test_run_applies_saved_castep_environment(monkeypatch):
    created = {}

    monkeypatch.setattr(main_module, "QApplication", lambda argv: _FakeApp(argv))
    monkeypatch.setattr(main_module, "_main_window_ctor", lambda: _FakeWindow)
    monkeypatch.setattr(main_module, "_app_icon", lambda: "icon-object")
    monkeypatch.setattr(main_module, "_install_text_editing_shortcuts", lambda _app: None)
    monkeypatch.setattr(main_module, "_install_gui_garbage_collector", lambda _app: None)
    monkeypatch.setattr(
        main_module,
        "_theme_helpers",
        lambda: (
            lambda *_args, **_kwargs: "light",
            lambda _settings: "system",
        ),
    )
    monkeypatch.setattr(main_module, "_splash_screen_ctor", lambda: _FakeSplash)

    def fake_apply(settings):
        created["settings"] = settings

    monkeypatch.setattr(main_module, "_apply_saved_castep_environment", fake_apply)

    main_module.run()

    assert created["settings"] is not None


def test_run_sets_windows_app_id_before_qt_startup(monkeypatch):
    called = []

    monkeypatch.setattr(main_module, "_set_windows_app_id", lambda: called.append("app-id"))
    monkeypatch.setattr(main_module, "QApplication", lambda argv: _FakeApp(argv))
    monkeypatch.setattr(main_module, "_main_window_ctor", lambda: _FakeWindow)
    monkeypatch.setattr(
        main_module, "_apply_saved_castep_environment", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(main_module, "_app_icon", lambda: "icon-object")
    monkeypatch.setattr(main_module, "_install_text_editing_shortcuts", lambda _app: None)
    monkeypatch.setattr(main_module, "_install_gui_garbage_collector", lambda _app: None)
    monkeypatch.setattr(
        main_module,
        "_theme_helpers",
        lambda: (
            lambda *_args, **_kwargs: "light",
            lambda _settings: "system",
        ),
    )
    monkeypatch.setattr(main_module, "_splash_screen_ctor", lambda: _FakeSplash)

    main_module.run()

    assert called == ["app-id"]


def test_set_windows_app_id_calls_shell32(monkeypatch):
    class _FakeShell32:
        def __init__(self):
            self.calls = []

        def SetCurrentProcessExplicitAppUserModelID(self, value):
            self.calls.append(value)

    fake_shell32 = _FakeShell32()
    monkeypatch.setattr(main_module.sys, "platform", "win32")
    monkeypatch.setattr(
        main_module.ctypes, "windll", SimpleNamespace(shell32=fake_shell32), raising=False
    )

    main_module._set_windows_app_id()

    assert fake_shell32.calls == ["io.github.benhuddart.mufinder"]


def test_set_windows_app_id_ignores_missing_windows_api(monkeypatch):
    monkeypatch.setattr(main_module.sys, "platform", "win32")
    monkeypatch.delattr(main_module.ctypes, "windll", raising=False)

    assert main_module._set_windows_app_id() is None


def _clear_platform_env(monkeypatch):
    monkeypatch.setattr(main_module.sys, "platform", "linux")
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    monkeypatch.delenv("XDG_SESSION_TYPE", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.delenv("DISPLAY", raising=False)


def test_force_x11_platform_sets_xcb_under_wayland(monkeypatch):
    _clear_platform_env(monkeypatch)
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setenv("DISPLAY", ":0")

    main_module._force_x11_platform_on_wayland()

    assert main_module.os.environ["QT_QPA_PLATFORM"] == "xcb"


def test_force_x11_platform_respects_existing_override(monkeypatch):
    _clear_platform_env(monkeypatch)
    monkeypatch.setenv("QT_QPA_PLATFORM", "wayland")
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setenv("DISPLAY", ":0")

    main_module._force_x11_platform_on_wayland()

    assert main_module.os.environ["QT_QPA_PLATFORM"] == "wayland"


def test_force_x11_platform_skips_without_xwayland_display(monkeypatch):
    _clear_platform_env(monkeypatch)
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")

    main_module._force_x11_platform_on_wayland()

    assert "QT_QPA_PLATFORM" not in main_module.os.environ


def test_force_x11_platform_skips_on_non_wayland(monkeypatch):
    _clear_platform_env(monkeypatch)
    monkeypatch.setenv("DISPLAY", ":0")

    main_module._force_x11_platform_on_wayland()

    assert "QT_QPA_PLATFORM" not in main_module.os.environ


def test_force_x11_platform_skips_off_linux(monkeypatch):
    _clear_platform_env(monkeypatch)
    monkeypatch.setattr(main_module.sys, "platform", "win32")
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setenv("DISPLAY", ":0")

    main_module._force_x11_platform_on_wayland()

    assert "QT_QPA_PLATFORM" not in main_module.os.environ


def test_helper_import_wrappers(monkeypatch):
    fake_main_window_module = ModuleType("mufinder.app.main_window")
    fake_main_window_module.MainWindow = object()
    fake_splash_module = ModuleType("mufinder.app.splash_screen")
    fake_splash_module.MuFinderSplashScreen = object()
    fake_theme_module = ModuleType("mufinder.app.theme")
    fake_theme_module.apply_theme = object()
    fake_theme_module.load_theme_mode = object()
    fake_branding_module = ModuleType("mufinder.branding")
    fake_branding_module.app_icon = lambda: "wrapped-icon"
    recorded = {}
    fake_castep_setup_module = ModuleType("mufinder.castep_setup")
    fake_collector_module = ModuleType("mufinder.app.gui_garbage_collector")
    fake_collector_module.install_gui_garbage_collector = lambda app: recorded.setdefault(
        "collector_app", app
    )

    def fake_apply_saved(settings):
        recorded["settings"] = settings

    fake_castep_setup_module.apply_saved_castep_environment = fake_apply_saved

    monkeypatch.setitem(sys.modules, "mufinder.app.main_window", fake_main_window_module)
    monkeypatch.setitem(sys.modules, "mufinder.app.splash_screen", fake_splash_module)
    monkeypatch.setitem(sys.modules, "mufinder.app.theme", fake_theme_module)
    monkeypatch.setitem(sys.modules, "mufinder.branding", fake_branding_module)
    monkeypatch.setitem(sys.modules, "mufinder.castep_setup", fake_castep_setup_module)
    monkeypatch.setitem(sys.modules, "mufinder.app.gui_garbage_collector", fake_collector_module)

    assert main_module._main_window_ctor() is fake_main_window_module.MainWindow
    assert main_module._splash_screen_ctor() is fake_splash_module.MuFinderSplashScreen
    assert main_module._theme_helpers() == (
        fake_theme_module.apply_theme,
        fake_theme_module.load_theme_mode,
    )
    assert main_module._app_icon() == "wrapped-icon"
    app = object()
    main_module._install_gui_garbage_collector(app)
    assert recorded["collector_app"] is app

    settings = object()
    main_module._apply_saved_castep_environment(settings)
    assert recorded["settings"] is settings


def test_prompt_for_keyword_catalog_is_deferred_to_the_event_loop(monkeypatch):
    scheduled = []
    monkeypatch.setattr(
        main_module.QTimer,
        "singleShot",
        lambda delay, callback: scheduled.append((delay, callback)),
    )
    prompted = []
    window = SimpleNamespace(prompt_for_keyword_catalog_if_needed=lambda: prompted.append(True))

    main_module._prompt_for_keyword_catalog(window)

    # Nothing is shown while run() is still tearing the splash screen down.
    assert prompted == []
    assert [delay for delay, _callback in scheduled] == [0]
    scheduled[0][1]()
    assert prompted == [True]

    # A window without the hook (the test doubles above) is left alone.
    main_module._prompt_for_keyword_catalog(_FakeWindow())
    assert len(scheduled) == 1


# The splash-exposure helpers below are driven directly: run() reaches them only
# with a real Qt splash screen, whose exposure timing a test cannot control.


def test_process_events_falls_back_when_the_timed_overload_is_missing():
    class AppWithoutTimedOverload:
        def __init__(self):
            self.calls = []

        def processEvents(self, *args):
            self.calls.append(args)
            if args:
                raise TypeError("overload not available")

    app = AppWithoutTimedOverload()
    main_module._process_events(app, max_ms=10)
    main_module._process_events(app, max_ms=None)
    main_module._process_events(object(), max_ms=10)

    assert app.calls == [
        (main_module.QEventLoop.ProcessEventsFlag.AllEvents, 10),
        (),
        (),
    ]


def test_splash_exposure_tolerates_missing_and_deleted_windows():
    class ExposedHandle:
        def isExposed(self):
            return True

    class ExposedSplash:
        def windowHandle(self):
            return ExposedHandle()

    class InvisibleSplash:
        def windowHandle(self):
            return None

        def isVisible(self):
            return False

    class DeletedSplash:
        def windowHandle(self):
            class _Handle:
                def isExposed(self):
                    raise RuntimeError("deleted")

            return _Handle()

        def isVisible(self):
            raise RuntimeError("deleted")

    assert main_module._is_splash_exposed(ExposedSplash()) is True
    assert main_module._is_splash_exposed(InvisibleSplash()) is False
    assert main_module._is_splash_exposed(DeletedSplash()) is False


def test_wait_for_splash_exposed_pumps_events_until_the_splash_is_shown(monkeypatch):
    class FakeTimer:
        def __init__(self):
            self._elapsed = -10

        def start(self):
            self._elapsed = 0

        def elapsed(self):
            self._elapsed += 10
            return self._elapsed

    exposures = iter([False, False, True])
    process_calls = []

    monkeypatch.setattr(main_module, "QElapsedTimer", FakeTimer)
    monkeypatch.setattr(main_module.QThread, "msleep", lambda _ms: None)
    monkeypatch.setattr(main_module, "_is_splash_exposed", lambda _splash: next(exposures))
    monkeypatch.setattr(
        main_module,
        "_process_events",
        lambda _app, *, max_ms=None: process_calls.append(max_ms),
    )

    main_module._wait_for_splash_exposed(object(), object(), timeout_ms=40)

    assert process_calls == [25, 25, 10]


def test_run_caps_the_native_thread_pools_before_qt_starts(monkeypatch):
    seen_at_qt_start = {}

    def recording_app(argv):
        for name in native_threads_module.THREAD_POOL_VARIABLES:
            seen_at_qt_start[name] = os.environ.get(name)
        return _FakeApp(argv)

    _run_with_arguments(monkeypatch, [], _ProjectWindow(), app_factory=recording_app)

    assert seen_at_qt_start == {
        "OPENBLAS_NUM_THREADS": "4",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
    }
    assert native_threads_module.capped_thread_variables() == (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
    )


def test_run_keeps_thread_pool_sizes_the_user_set(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "12")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")

    _run_with_arguments(monkeypatch, [], _ProjectWindow())

    assert os.environ["OMP_NUM_THREADS"] == "12"
    assert os.environ["MKL_NUM_THREADS"] == "1"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "4"
    assert native_threads_module.capped_thread_variables() == ("OPENBLAS_NUM_THREADS",)


def test_nothing_before_the_splash_loads_a_numerical_library():
    """``run`` caps the pools and shows the splash first, so neither may load BLAS."""

    probe = (
        "import sys, mufinder.main as m\n"
        "slow = ('ase', 'matplotlib', 'numpy', 'scipy')\n"
        "loaded = lambda: sorted(n for n in slow if n in sys.modules)\n"
        "print(loaded())\n"
        "from PySide6.QtWidgets import QApplication\n"
        "app = QApplication([])\n"
        "m._install_gui_garbage_collector(app)\n"
        "m._app_icon()\n"
        "m._install_text_editing_shortcuts(app)\n"
        "splash = m._splash_screen_ctor()()\n"
        "print(loaded(), flush=True)\n"
        # Skip interpreter teardown, which this probe does not test.
        "import os; os._exit(0)\n"
    )
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in native_threads_module.THREAD_POOL_VARIABLES
    }
    environment["QT_QPA_PLATFORM"] = "offscreen"
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        env=environment,
    )

    assert completed.stdout.split() == ["[]", "[]"]


def test_building_the_main_window_imports_no_slow_library_it_does_not_need(tmp_path):
    """Viewers import PyVista and VTK when first shown, and calculations most of SciPy and ASE."""

    probe = (
        "import sys\n"
        "slow = ('pyvista', 'pyvistaqt', 'vtk', 'ase.build', 'ase.io', 'ase.mep',\n"
        "        'ase.neighborlist', 'scipy.cluster', 'scipy.fft', 'scipy.linalg', 'scipy.ndimage',\n"
        "        'scipy.optimize', 'scipy.sparse', 'scipy.spatial', 'scipy.special', 'scipy.stats')\n"
        "loaded = lambda: sorted(n for n in slow if n in sys.modules)\n"
        "import mufinder.app.main_window as m\n"
        "print(loaded())\n"
        "from PySide6.QtWidgets import QApplication\n"
        "app = QApplication([])\n"
        "from pathlib import Path\n"
        "from mufinder.settings import use_temporary_settings\n"
        "root = Path(sys.argv[1]).resolve()\n"
        "use_temporary_settings(root)\n"
        "window = m.MainWindow()\n"
        "assert Path(window._settings.fileName()).resolve().is_relative_to(root)\n"
        "print(loaded(), flush=True)\n"
        # Skip interpreter teardown, which this probe does not test.
        "import os; os._exit(0)\n"
    )
    environment = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    for variable in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "MPLCONFIGDIR"):
        environment[variable] = str(tmp_path / variable.lower())
    completed = subprocess.run(
        [sys.executable, "-c", probe, str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
        env=environment,
        timeout=120,
    )

    assert completed.stdout.split() == ["[]", "[]"]


def test_run_ends_the_process_at_once_when_closing_gave_up_on_a_worker(monkeypatch):
    from mufinder.app import cluster_controller

    window = _ProjectWindow()
    ended: list[int] = []
    synced: list[bool] = []
    monkeypatch.setattr(cluster_controller, "worker_threads_abandoned", lambda: True)
    monkeypatch.setattr(main_module.os, "_exit", ended.append)
    monkeypatch.setattr(main_module.QSettings, "sync", lambda _self: synced.append(True))

    _run_with_arguments(monkeypatch, [], window)

    assert ended == [77]
    assert synced == [True]


def test_run_ends_the_process_at_once_while_a_connection_check_still_connects(monkeypatch):
    """A cancelled connection check's connect cannot be stopped and may outlive the window."""

    from mufinder.app import cluster_connection_check

    window = _ProjectWindow()
    ended: list[int] = []
    synced: list[bool] = []
    monkeypatch.setattr(cluster_connection_check, "connection_attempts_running", lambda: True)
    monkeypatch.setattr(main_module.os, "_exit", ended.append)
    monkeypatch.setattr(main_module.QSettings, "sync", lambda _self: synced.append(True))

    _run_with_arguments(monkeypatch, [], window)

    assert ended == [77]
    assert synced == [True]


def test_run_ends_the_process_at_once_when_closing_gave_up_on_a_uep_worker(monkeypatch):
    from mufinder.app import uep_wizard

    window = _ProjectWindow()
    ended: list[int] = []
    synced: list[bool] = []
    monkeypatch.setattr(uep_wizard, "uep_worker_threads_abandoned", lambda: True)
    monkeypatch.setattr(main_module.os, "_exit", ended.append)
    monkeypatch.setattr(main_module.QSettings, "sync", lambda _self: synced.append(True))

    _run_with_arguments(monkeypatch, [], window)

    assert ended == [77]
    assert synced == [True]


def test_run_returns_normally_when_every_worker_stopped(monkeypatch):
    ended: list[int] = []
    monkeypatch.setattr(main_module.os, "_exit", ended.append)

    _run_with_arguments(monkeypatch, [], _ProjectWindow())

    assert ended == []


def test_run_installs_and_uninstalls_unexpected_error_hook_around_event_loop(monkeypatch):
    original_hook = sys.excepthook
    hook_active_during_exec: list[bool] = []

    class _ObservingApp(_FakeApp):
        def exec(self):
            hook_active_during_exec.append(sys.excepthook is not original_hook)
            return 0

    monkeypatch.setattr(main_module, "QApplication", _ObservingApp)
    monkeypatch.setattr(main_module, "_main_window_ctor", lambda: _ProjectWindow)
    monkeypatch.setattr(main_module, "_splash_screen_ctor", lambda: _FakeSplash)
    monkeypatch.setattr(main_module, "_apply_saved_castep_environment", lambda *_a, **_kw: None)
    monkeypatch.setattr(main_module, "_app_icon", lambda: "icon")
    monkeypatch.setattr(main_module, "_install_text_editing_shortcuts", lambda _app: None)
    monkeypatch.setattr(main_module, "_install_screen_tab_order", lambda _app: None)
    monkeypatch.setattr(main_module, "_install_gui_garbage_collector", lambda _app: None)
    monkeypatch.setattr(
        main_module, "_theme_helpers", lambda: (lambda *_a, **_kw: "light", lambda _s: "system")
    )
    monkeypatch.setattr(main_module, "_end_now_if_a_worker_is_stuck", lambda *_a: None)

    assert main_module.run() == 0
    assert hook_active_during_exec == [True]
    assert sys.excepthook is original_hook
