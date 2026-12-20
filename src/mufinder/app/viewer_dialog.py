"""Dialogs that show a 3D structure viewer and release it when they finish.

A structure viewer holds a VTK render window, which has to be shut down before
the dialog's widgets are destroyed. :class:`StructureViewerDialog` does that
once, when the dialog finishes (``done``: accept, reject, Escape) or is closed,
for every viewer registered with :meth:`StructureViewerDialog.hold_viewer`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, TypeVar

import shiboken6
from PySide6.QtCore import QObject
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QDialog, QWidget


class _ShutsDown(Protocol):
    def shutdown(self) -> None: ...


ViewerT = TypeVar("ViewerT", bound=_ShutsDown)
DialogT = TypeVar("DialogT")
ResultT = TypeVar("ResultT")


class StructureViewerDialog(QDialog):
    """A dialog that shuts its structure viewers down once, when it finishes or closes."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._held_viewers: list[_ShutsDown] = []
        self._viewers_shut_down = False

    def hold_viewer(self, viewer: ViewerT) -> ViewerT:
        """Shut ``viewer`` down with the dialog; returns ``viewer``."""

        self._held_viewers.append(viewer)
        return viewer

    def viewers_shut_down(self) -> bool:
        """Whether the held viewers have been shut down."""

        return self._viewers_shut_down

    def shutdown_viewers(self) -> None:
        """Shut every held viewer down; later calls do nothing.

        A viewer whose Qt side is already gone raises ``RuntimeError``; it has
        nothing left to release, so that is ignored. Any other error is raised
        once every other viewer has been shut down.
        """

        if self._viewers_shut_down:
            return
        self._viewers_shut_down = True
        failure: Exception | None = None
        for viewer in self._held_viewers:
            try:
                viewer.shutdown()
            except RuntimeError:
                pass
            except Exception as exc:  # noqa: BLE001 - re-raised below, after the other viewers.
                failure = failure or exc
        if failure is not None:
            raise failure

    def done(self, result: int) -> None:  # noqa: D401 - Qt API override.
        """Finish the dialog after releasing viewer resources."""

        self.shutdown_viewers()
        super().done(result)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API naming.
        self.shutdown_viewers()
        super().closeEvent(event)


def release_viewer_dialog(dialog: object) -> None:
    """Shut down held viewers and schedule deferred Qt deletion for ``dialog``.

    Safe to call on test doubles that lack ``shutdown_viewers`` or ``deleteLater``,
    and on Qt dialogs whose C++ object has already been destroyed.
    """

    if dialog is None:
        return
    if isinstance(dialog, QObject) and not shiboken6.isValid(dialog):
        return
    try:
        shutdown = getattr(dialog, "shutdown_viewers", None)
        if callable(shutdown):
            shutdown()
    except RuntimeError:
        pass
    finally:
        if not isinstance(dialog, QObject) or shiboken6.isValid(dialog):
            schedule_delete = getattr(dialog, "deleteLater", None)
            if callable(schedule_delete):
                try:
                    schedule_delete()
                except RuntimeError:
                    pass


def consume_viewer_dialog(
    dialog: DialogT | None,
    consume: Callable[[DialogT], ResultT],
) -> ResultT | None:
    """Pass ``dialog`` to ``consume`` when present, then always release it."""

    if dialog is None:
        return None
    try:
        return consume(dialog)
    finally:
        release_viewer_dialog(dialog)
