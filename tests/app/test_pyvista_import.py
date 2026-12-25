"""The background import of PyVista that keeps the first 3D view from freezing the window."""

from __future__ import annotations

from collections.abc import Iterator
import sys
import threading

from PySide6.QtCore import QObject
import pytest
import shiboken6

from mufinder.app import pyvista_import as mod
from tests.support.pyvista_fakes import held_pyvista_import
from tests.support.qt import pump_until


@pytest.fixture(autouse=True)
def _import_ended(qapp) -> Iterator[None]:
    yield
    assert pump_until(lambda: not mod.pyvista_import_running())


def test_waiting_calls_run_once_on_the_gui_thread_when_the_import_ends(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    finish_import = held_pyvista_import(monkeypatch)
    worker = mod._import[0]
    mod.start_pyvista_import()
    assert mod._import[0] is worker  # A second start keeps the import under way.
    assert worker.daemon  # Closing the application does not wait for it.
    owner, other, deleted = QObject(), QObject(), QObject()
    called: list[tuple[str, bool]] = []

    def record(name: str) -> None:
        called.append((name, threading.current_thread() is threading.main_thread()))

    mod.call_after_pyvista_import(owner, lambda: record("owner"))
    mod.call_after_pyvista_import(owner, lambda: record("owner again"))
    mod.call_after_pyvista_import(other, lambda: record("other"))
    mod.call_after_pyvista_import(deleted, lambda: record("deleted"))
    shiboken6.delete(deleted)
    for _ in range(3):
        qapp.processEvents()
    assert called == []
    assert mod.pyvista_import_running()

    finish_import()

    assert pump_until(lambda: len(called) == 2)
    assert called == [("owner", True), ("other", True)]


@pytest.mark.parametrize("missing", ["pyvista", "pyvistaqt"])
def test_a_failed_import_ends_and_releases_what_waits(
    qapp, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    monkeypatch.setitem(sys.modules, missing, None)
    owner = QObject()
    called: list[bool] = []

    mod.start_pyvista_import()
    mod.call_after_pyvista_import(owner, lambda: called.append(mod.pyvista_import_running()))

    assert pump_until(lambda: called == [False], timeout=30)
