"""Import PyVista, pyvistaqt and VTK in the background, so no 3D view freezes the window.

The import takes seconds, and far longer the first time after an install.
:func:`start_pyvista_import` runs it on a worker thread once the main window shows.
Structure viewers and the cell survey wait for it with
:func:`call_after_pyvista_import`. Anything else that imports PyVista on the GUI
thread meanwhile, such as the demagnetising sample preview or Photo mode, blocks
there until the worker is done.

The thread only imports modules. Widgets and OpenGL contexts are made on the GUI
thread, where a timer also notices that the import ended, so the thread touches no
Qt object. A failed import ends like any other: the first 3D view imports PyVista
again and reports the failure itself.
"""

from __future__ import annotations

from collections.abc import Callable
import logging
import threading

from PySide6.QtCore import QObject, QTimer
from PySide6.QtWidgets import QApplication
import shiboken6

_LOGGER = logging.getLogger(__name__)

#: How often the GUI thread checks whether the import has ended, in milliseconds.
_CHECK_INTERVAL_MS = 25

# The worker and the timer watching it, from the start of the import until the GUI
# thread has seen it end.
_import: tuple[threading.Thread, QTimer] | None = None
_waiting: list[tuple[QObject, Callable[[], object]]] = []


def _import_pyvista() -> None:
    try:
        import pyvista  # noqa: F401
        import pyvistaqt  # noqa: F401
    except Exception:  # noqa: BLE001 - a 3D view reports it when it needs PyVista.
        _LOGGER.debug("PyVista could not be imported in the background", exc_info=True)


def start_pyvista_import() -> None:
    """Start importing PyVista on a worker thread, unless that is already under way.

    Call it on the GUI thread with the main window showing. The thread is a daemon,
    so closing MuFinder does not wait for the import.
    """

    global _import
    if _import is not None:
        return
    worker = threading.Thread(target=_import_pyvista, name="mufinder-pyvista-import", daemon=True)
    timer = QTimer(QApplication.instance())
    timer.setInterval(_CHECK_INTERVAL_MS)
    timer.timeout.connect(_finish_if_imported)
    _import = (worker, timer)
    worker.start()
    timer.start()


def pyvista_import_running() -> bool:
    """Whether the background import has yet to end, so a 3D view must wait for it."""

    return _import is not None


def call_after_pyvista_import(owner: QObject, callback: Callable[[], object]) -> None:
    """Call ``callback`` on the GUI thread once the running import ends, however it ends.

    The call is bound to ``owner`` and dropped if ``owner`` is deleted first. An owner
    waits once however often it asks.
    """

    if not any(waiting is owner for waiting, _callback in _waiting):
        _waiting.append((owner, callback))


def _finish_if_imported() -> None:
    global _import
    if _import is None or _import[0].is_alive():
        return
    timer = _import[1]
    _import = None
    timer.stop()
    timer.deleteLater()
    waiting = list(_waiting)
    _waiting.clear()
    for owner, callback in waiting:
        if shiboken6.isValid(owner):
            QTimer.singleShot(0, owner, callback)
