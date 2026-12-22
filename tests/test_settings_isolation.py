"""Guard that tests never resolve the developer's real MuFinder settings file.

``tests/conftest.py`` redirects every file-backed ``QSettings`` store to a
session-temporary root for all tests, switches GUI tests that request
``tmp_path`` to that ``tmp_path``, and gives every other GUI test a unique,
non-materialized ``t-<n>`` path under the session root. Write-isolation probes
assert that ``QSettings.fileName()`` resolves inside the session temp root
before writing, so a regression cannot itself touch the real file.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
import subprocess
import sys

import pytest
from PySide6.QtCore import QSettings

from mufinder.settings import application_settings

# macOS and Windows keep native settings in preferences and the registry, which
# QSettings.setPath cannot redirect; on Linux the native format is an INI file.
_native_is_a_file = pytest.mark.skipif(
    sys.platform in {"darwin", "win32"}, reason="native settings are not a file here"
)

_SETTINGS_FACTORIES = [
    pytest.param(application_settings, id="application"),
    pytest.param(
        lambda: QSettings("MuFinder", "MuFinder"), id="native-user", marks=_native_is_a_file
    ),
    pytest.param(
        lambda: QSettings(
            QSettings.Format.NativeFormat, QSettings.Scope.SystemScope, "MuFinder", "MuFinder"
        ),
        id="native-system",
        marks=_native_is_a_file,
    ),
    pytest.param(
        lambda: QSettings(
            QSettings.Format.IniFormat, QSettings.Scope.UserScope, "MuFinder", "MuFinder"
        ),
        id="ini-user",
    ),
    pytest.param(
        lambda: QSettings(
            QSettings.Format.IniFormat, QSettings.Scope.SystemScope, "MuFinder", "MuFinder"
        ),
        id="ini-system",
    ),
]


@pytest.mark.parametrize("factory", _SETTINGS_FACTORIES)
def test_gui_settings_resolve_under_the_test_temp_dir(
    qapp, factory: Callable[[], QSettings], tmp_path: Path
) -> None:
    del qapp
    resolved = Path(factory().fileName()).resolve()

    assert resolved.is_relative_to(tmp_path.resolve()), resolved


@pytest.mark.parametrize("factory", _SETTINGS_FACTORIES)
def test_unit_settings_resolve_under_the_session_temp_dir(
    factory: Callable[[], QSettings], _isolate_qsettings_session: Path
) -> None:
    resolved = Path(factory().fileName()).resolve()

    assert resolved.is_relative_to(_isolate_qsettings_session.resolve()), resolved


def test_catalog_has_its_own_empty_directory_per_test(tmp_path, tmp_path_factory):
    from mufinder.castep_setup import managed_keywords_json_path

    directory = managed_keywords_json_path().parent.resolve()
    assert directory.is_relative_to(tmp_path_factory.getbasetemp().resolve())
    assert not directory.is_relative_to(tmp_path.resolve())
    assert not list(directory.iterdir())


def test_catalog_directory_is_allocated_lazily(_catalog_root: Path) -> None:
    before = set(_catalog_root.iterdir())
    # Pure tests that never ask for the app-data directory do not allocate one.
    assert set(_catalog_root.iterdir()) == before

    from mufinder.castep_setup import managed_keywords_json_path

    created = managed_keywords_json_path().parent.resolve()
    assert created.is_relative_to(_catalog_root.resolve())
    assert len(set(_catalog_root.iterdir()) - before) == 1


class TestNonFlushingQSettings:
    """Verify non-flushing GUI tests without ``tmp_path`` create 0 settings directories."""

    @pytest.fixture(scope="class")
    def _after_function_teardown(self) -> Iterator[list[Callable[[], None]]]:
        """Run callbacks right after function-scoped fixtures (including ``_isolate_qsettings``)."""

        callbacks: list[Callable[[], None]] = []
        yield callbacks
        for callback in callbacks:
            callback()

    def test_gui_test_without_tmp_path_or_flush_creates_no_settings_directories(
        self,
        qapp,
        request: pytest.FixtureRequest,
        _isolate_qsettings_session: Path,
        _after_qt_cleanup,
        _after_function_teardown: list[Callable[[], None]],
    ) -> None:
        """A GUI test without ``tmp_path`` that does not flush ``QSettings`` creates 0 directories."""

        del qapp
        assert "tmp_path" not in request.fixturenames
        before = set(_isolate_qsettings_session.iterdir())
        settings = application_settings()
        resolved = Path(settings.fileName()).resolve()
        session_root = _isolate_qsettings_session.resolve()
        assert resolved.is_relative_to(session_root)
        rel_parts = resolved.relative_to(session_root).parts
        assert rel_parts[0].startswith("t-")
        test_settings_root = session_root / rel_parts[0]
        assert not test_settings_root.exists()
        assert settings.value("isolation_probe/nonexistent") is None
        assert not test_settings_root.exists()
        assert set(_isolate_qsettings_session.iterdir()) == before

        @_after_qt_cleanup.callback
        def _check_zero_dirs_after_qt_cleanup() -> None:
            assert not test_settings_root.exists()
            assert set(_isolate_qsettings_session.iterdir()) == before

        def _check_absent_after_isolate_qsettings_teardown() -> None:
            assert not test_settings_root.exists()

        _after_function_teardown.append(_check_absent_after_isolate_qsettings_teardown)


_UNSYNCED_WRITE_STATE: dict[str, Path] = {}


@pytest.mark.xdist_group("qsettings-unsynced-isolation")
def test_unsynced_qsettings_write_isolated_step1(
    qapp, request: pytest.FixtureRequest, _isolate_qsettings_session: Path
) -> None:
    """An unsynchronised ``QSettings`` write relies on destructor flush into this test's ``t-<n>``."""

    del qapp
    assert "tmp_path" not in request.fixturenames
    settings = application_settings()
    settings_file = Path(settings.fileName()).resolve()
    assert settings_file.is_relative_to(_isolate_qsettings_session.resolve())
    assert settings_file.relative_to(_isolate_qsettings_session.resolve()).parts[0].startswith("t-")
    settings.setValue("isolation_probe/unsynced", "from-step1")
    _UNSYNCED_WRITE_STATE["file"] = settings_file


@pytest.mark.xdist_group("qsettings-unsynced-isolation")
def test_unsynced_qsettings_write_isolated_step2(
    qapp, request: pytest.FixtureRequest, _isolate_qsettings_session: Path
) -> None:
    """An unsynchronised ``QSettings`` write from the prior test does not leak into the next test."""

    del qapp
    assert "tmp_path" not in request.fixturenames
    settings = application_settings()
    settings_file = Path(settings.fileName()).resolve()
    assert settings.value("isolation_probe/unsynced") is None
    if "file" in _UNSYNCED_WRITE_STATE:
        step1_file = _UNSYNCED_WRITE_STATE["file"]
        assert settings_file != step1_file
        assert step1_file.exists()
        step1_reader = QSettings(str(step1_file), QSettings.Format.IniFormat)
        assert step1_reader.value("isolation_probe/unsynced") == "from-step1"
    session_ini = _isolate_qsettings_session / "UserScope" / "MuFinder" / "MuFinder.ini"
    assert not session_ini.exists()


_WINDOW_CLOSE_WRITE_STATE: dict[str, object] = {}


@pytest.mark.xdist_group("qsettings-window-close-isolation")
def test_main_window_close_settings_write_lands_in_test_dir_step1(
    qapp,
    request: pytest.FixtureRequest,
    _isolate_qsettings_session: Path,
    _after_qt_cleanup,
) -> None:
    """Close-time ``QMainWindow`` geometry/settings writes during teardown stay in test 1's dir."""

    from PySide6.QtWidgets import QMainWindow

    del qapp
    assert "tmp_path" not in request.fixturenames
    expected_file = Path(application_settings().fileName()).resolve()
    assert expected_file.is_relative_to(_isolate_qsettings_session.resolve())
    assert expected_file.relative_to(_isolate_qsettings_session.resolve()).parts[0].startswith("t-")

    closed_during_teardown: list[bool] = []

    class _GeometryWritingWindow(QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self._settings = application_settings()

        def closeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
            closed_during_teardown.append(True)
            self._settings.setValue("main_window/geometry", self.saveGeometry())
            fresh = application_settings()
            assert Path(fresh.fileName()).resolve() == expected_file
            fresh.setValue("isolation_probe/close_fresh", "from-close-event")
            super().closeEvent(event)

    window = _GeometryWritingWindow()
    window.resize(910, 620)
    window.show()
    # Keep the Python wrapper alive until _cleanup_qt_state_per_test closes and
    # deletes the top-level window, then release the reference inside _after_qt_cleanup
    # while _isolate_qsettings is still pointing at this test's t-<n> path.
    holder = [window]
    _after_qt_cleanup.callback(holder.clear)
    assert closed_during_teardown == []
    _WINDOW_CLOSE_WRITE_STATE["file"] = expected_file
    _WINDOW_CLOSE_WRITE_STATE["closed"] = closed_during_teardown


@pytest.mark.xdist_group("qsettings-window-close-isolation")
def test_main_window_close_settings_write_lands_in_test_dir_step2(
    qapp, request: pytest.FixtureRequest, _isolate_qsettings_session: Path
) -> None:
    """Close-time window writes from test 1 flushed to test 1's path and do not leak to test 2."""

    del qapp
    assert "tmp_path" not in request.fixturenames
    settings = application_settings()
    settings_file = Path(settings.fileName()).resolve()
    assert settings.value("main_window/geometry") is None
    assert settings.value("isolation_probe/close_fresh") is None
    if "file" in _WINDOW_CLOSE_WRITE_STATE:
        step1_file = _WINDOW_CLOSE_WRITE_STATE["file"]
        assert isinstance(step1_file, Path)
        assert _WINDOW_CLOSE_WRITE_STATE["closed"] == [True]
        assert settings_file != step1_file
        assert step1_file.exists()
        step1_reader = QSettings(str(step1_file), QSettings.Format.IniFormat)
        assert step1_reader.value("main_window/geometry") is not None
        assert step1_reader.value("isolation_probe/close_fresh") == "from-close-event"
    session_ini = _isolate_qsettings_session / "UserScope" / "MuFinder" / "MuFinder.ini"
    assert not session_ini.exists()


_CATALOG_ISOLATION_STATE: dict[str, Path] = {}


@pytest.mark.xdist_group("catalog-isolation-seq")
def test_catalog_directory_isolated_across_consecutive_tests_step1(
    request: pytest.FixtureRequest, _catalog_root: Path
) -> None:
    """Pure-unit catalog isolation avoids ``monkeypatch`` and lazily creates one dir per test."""

    import mufinder.castep_setup as castep_setup_module

    assert "monkeypatch" not in request.fixturenames
    before = set(_catalog_root.iterdir())
    assert set(_catalog_root.iterdir()) == before

    first = castep_setup_module._app_data_directory().resolve()
    second = castep_setup_module._app_data_directory().resolve()
    assert first == second
    assert first.is_relative_to(_catalog_root.resolve())
    assert len(set(_catalog_root.iterdir()) - before) == 1
    (first / "marker.txt").write_text("from-step1", encoding="utf-8")
    _CATALOG_ISOLATION_STATE["step1_dir"] = first


@pytest.mark.xdist_group("catalog-isolation-seq")
def test_catalog_directory_isolated_across_consecutive_tests_step2(
    request: pytest.FixtureRequest, _catalog_root: Path
) -> None:
    """The next pure-unit test sees a fresh lazy catalog directory without the prior test's files."""

    import mufinder.castep_setup as castep_setup_module

    assert "monkeypatch" not in request.fixturenames
    before = set(_catalog_root.iterdir())
    assert set(_catalog_root.iterdir()) == before

    directory = castep_setup_module._app_data_directory().resolve()
    assert directory.is_relative_to(_catalog_root.resolve())
    assert len(set(_catalog_root.iterdir()) - before) == 1
    assert not (directory / "marker.txt").exists()
    if "step1_dir" in _CATALOG_ISOLATION_STATE:
        assert directory != _CATALOG_ISOLATION_STATE["step1_dir"]


@pytest.mark.xdist_group("catalog-isolation-seq")
def test_catalog_directory_allows_per_test_monkeypatch_step1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _catalog_root: Path
) -> None:
    """A test can monkeypatch ``castep_setup._app_data_directory`` cleanly without allocating."""

    import mufinder.castep_setup as castep_setup_module

    before = set(_catalog_root.iterdir())
    custom = tmp_path / "custom-app-data"
    monkeypatch.setattr(castep_setup_module, "_app_data_directory", lambda: custom)

    assert castep_setup_module._app_data_directory() == custom
    assert castep_setup_module.managed_keywords_json_path() == custom / "castep_keywords.json"
    assert set(_catalog_root.iterdir()) == before
    _CATALOG_ISOLATION_STATE["custom_dir"] = custom


@pytest.mark.xdist_group("catalog-isolation-seq")
def test_catalog_directory_allows_per_test_monkeypatch_step2(_catalog_root: Path) -> None:
    """After a monkeypatched test finishes, the session lazy catalog wrapper is active again."""

    import mufinder.castep_setup as castep_setup_module

    before = set(_catalog_root.iterdir())
    directory = castep_setup_module._app_data_directory().resolve()
    assert directory.is_relative_to(_catalog_root.resolve())
    assert len(set(_catalog_root.iterdir()) - before) == 1
    if "custom_dir" in _CATALOG_ISOLATION_STATE:
        assert directory != _CATALOG_ISOLATION_STATE["custom_dir"].resolve()


def _run_unit_qtwidgets_check(
    targets: list[str], *, import_qtwidgets: bool = False
) -> subprocess.CompletedProcess[str]:
    inject = (
        "class _Inject:\n"
        "    def pytest_runtest_setup(self, item):\n"
        "        import PySide6.QtWidgets  # noqa: F401\n"
        "plugins.append(_Inject())\n"
        if import_qtwidgets
        else ""
    )
    # Check inside pytest_sessionfinish (tryfirst) and exit via os._exit(1) on
    # violation so tests/conftest.py's atexit _force_exit_before_extension_teardown
    # cannot replace a post-pytest AssertionError with pytest's 0 exit status.
    script = (
        "import os, sys, pytest\n"
        "class _NoQtWidgets:\n"
        "    @pytest.hookimpl(tryfirst=True)\n"
        "    def pytest_sessionfinish(self, session, exitstatus):\n"
        "        if 'PySide6.QtWidgets' in sys.modules:\n"
        "            sys.stdout.flush()\n"
        "            sys.stderr.write('PySide6.QtWidgets was imported in unit run\\n')\n"
        "            sys.stderr.flush()\n"
        "            os._exit(1)\n"
        "plugins = [_NoQtWidgets()]\n"
        f"{inject}"
        f"code = pytest.main(['-q', '--no-cov', '-o', 'addopts=', '-m', 'unit', *{targets!r}], "
        "plugins=plugins)\n"
        "if code != 0:\n"
        "    sys.stdout.flush()\n"
        "    sys.stderr.flush()\n"
        "    os._exit(int(code))\n"
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_unit_worker_does_not_import_qtwidgets() -> None:
    """Running pure unit tests through ``tests/conftest.py`` does not load ``PySide6.QtWidgets``."""

    completed = _run_unit_qtwidgets_check(
        [
            "tests/test_settings_isolation.py::test_unit_settings_resolve_under_the_session_temp_dir",
            "tests/services/test_local_runner.py::test_local_runner_rejects_missing_executable",
            "tests/docs/test_docs_gdru2si2.py::test_the_principal_zpes_the_example_reports",
        ]
    )
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr


def test_unit_qtwidgets_guard_fails_when_qtwidgets_is_imported() -> None:
    """Importing ``PySide6.QtWidgets`` in a unit worker must fail with a non-zero exit code."""

    completed = _run_unit_qtwidgets_check(
        ["tests/test_settings_isolation.py::test_unit_settings_resolve_under_the_session_temp_dir"],
        import_qtwidgets=True,
    )
    assert completed.returncode != 0, (
        "Expected non-zero exit when PySide6.QtWidgets is imported; got 0.\n"
        + completed.stdout
        + "\n"
        + completed.stderr
    )
    assert "PySide6.QtWidgets was imported" in completed.stderr


def test_harness_run_does_not_import_qt_or_scientific_runtime_modules() -> None:
    """Standalone ``tests/test_agent_harness.py`` runs with zero Qt/scientific/app runtime imports."""

    forbidden = (
        "PySide6",
        "PySide6.QtCore",
        "PySide6.QtWidgets",
        "numpy",
        "scipy",
        "ase",
        "mufinder.app",
    )
    script = (
        "import os, sys, pytest\n"
        f"FORBIDDEN = {forbidden!r}\n"
        "class _NoRuntimeImports:\n"
        "    @pytest.hookimpl(tryfirst=True)\n"
        "    def pytest_sessionfinish(self, session, exitstatus):\n"
        "        loaded = sorted(m for m in FORBIDDEN if sys.modules.get(m) is not None)\n"
        "        if loaded:\n"
        "            sys.stdout.flush()\n"
        "            sys.stderr.write(f'Forbidden runtime imports in harness: {loaded}\\n')\n"
        "            sys.stderr.flush()\n"
        "            os._exit(1)\n"
        "code = pytest.main(\n"
        "    ['-q', '--no-cov', '-o', 'addopts=', 'tests/test_agent_harness.py'],\n"
        "    plugins=[_NoRuntimeImports()],\n"
        ")\n"
        "if code != 0:\n"
        "    sys.stdout.flush()\n"
        "    sys.stderr.flush()\n"
        "    os._exit(int(code))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
