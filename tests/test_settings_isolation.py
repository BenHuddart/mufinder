"""Guard that tests never resolve the developer's real MuFinder settings file.

``tests/conftest.py`` redirects every file-backed ``QSettings`` store to a
session-temporary root for all tests, and switches GUI tests per test to their
``tmp_path``. These tests only read ``QSettings.fileName()``; they never write
a value, so a regression cannot itself touch the real file.
"""

from __future__ import annotations

from collections.abc import Callable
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
