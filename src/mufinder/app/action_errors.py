"""Shared unexpected-error reporting for user-triggered UI actions.

PySide6 catches Python exceptions raised inside Qt slots, prints them via
``sys.excepthook`` and returns to the event loop, leaving the user with no
indication that an action failed. This module is the one home for turning an
unexpected exception during a user action into a logged traceback and a
resizable warning dialog naming the action that failed while keeping the
application usable:

- :func:`report_unexpected_action_error` logs the exception with its traceback
  and, on the GUI thread, shows a single warning dialog with expandable
  details (guarded against re-entrancy so a second error while a box is open
  never stacks dialogs).
- :func:`run_guarded_action` and :func:`guard_action` wrap shared action
  dispatchers (row context menus, delete shortcuts, workflow-table buttons and
  the Job Dashboard) with the human-readable name of the action.
- :func:`install_unexpected_error_hook` installs an application-level
  ``sys.excepthook`` fallback in :func:`mufinder.main.run` for any other Qt
  slot whose error escapes directly to Qt, and :meth:`UnexpectedErrorHook.uninstall`
  restores the previous hook when the event loop finishes.
"""

from __future__ import annotations

from collections.abc import Callable
import inspect
import logging
import re
import sys
import traceback
from types import TracebackType
from typing import Any, TypeVar

import shiboken6
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication, QMainWindow, QWidget

from mufinder.app.blocking_call import BlockingCallCancelled

_LOG = logging.getLogger(__name__)
_T = TypeVar("_T")

#: True while an unexpected-error box is open, preventing stacked modal dialogs.
_showing_error_dialog = False
#: Active named user actions on the GUI thread, innermost last.
_action_stack: list[str] = []

_MNEMONIC_RE = re.compile(r"&(?!&)")
_PARTIAL_COUNT_RE = re.compile(r"\s+\(\d+ of \d+\)$")

#: Window title of the unexpected-error dialog.
UNEXPECTED_ERROR_TITLE = "Unexpected error"
#: Informative guidance shown under the action summary.
UNEXPECTED_ERROR_GUIDANCE = (
    "The action did not complete, and MuFinder remains usable. Open Details to inspect the error."
)


def action_label_from_text(text: str) -> str:
    """Turn a Qt button or menu label into a sentence phrase naming the action."""

    cleaned = _MNEMONIC_RE.sub("", text).replace("&&", "&").strip()
    cleaned = _PARTIAL_COUNT_RE.sub("", cleaned).strip()
    cleaned = cleaned.rstrip("…").strip()
    if not cleaned:
        return "running the action"
    return f"running '{cleaned}'"


def active_action() -> str | None:
    """Return the innermost named user action currently running, or ``None``."""

    return _action_stack[-1] if _action_stack else None


def _resolve_dialog_parent(
    parent: QWidget | Callable[[], QWidget | None] | None,
) -> QWidget | None:
    widget: QWidget | None
    if callable(parent):
        try:
            widget = parent()
        except Exception:
            widget = None
    else:
        widget = parent
    if widget is not None and shiboken6.isValid(widget):
        return widget
    active = QApplication.activeWindow()
    if active is not None and shiboken6.isValid(active):
        return active
    for top_level in QApplication.topLevelWidgets():
        if (
            isinstance(top_level, QMainWindow)
            and shiboken6.isValid(top_level)
            and top_level.isVisible()
        ):
            return top_level
    return None


def report_unexpected_action_error(
    action: str | None,
    exc: BaseException,
    *,
    parent: QWidget | Callable[[], QWidget | None] | None = None,
    logger: logging.Logger | None = None,
    exc_tb: TracebackType | None = None,
) -> None:
    """Log ``exc`` with its traceback and show a warning dialog naming ``action``.

    User cancellations (:class:`~mufinder.app.blocking_call.BlockingCallCancelled`)
    are ignored silently. Calls made without a ``QApplication`` or off the GUI
    thread log the traceback without touching Qt widgets. A second error while a
    dialog is already open is logged without opening another dialog.
    """

    global _showing_error_dialog

    if isinstance(exc, BlockingCallCancelled):
        return

    log = logger or _LOG
    label = (action or "").strip()
    tb = exc_tb if exc_tb is not None else exc.__traceback__
    exc_info = (type(exc), exc, tb)
    if label:
        log.error("Unexpected error while %s.", label, exc_info=exc_info)
    else:
        log.error("Unexpected error in user action.", exc_info=exc_info)

    app = QApplication.instance()
    if app is None or QThread.currentThread() is not app.thread():
        return
    if _showing_error_dialog:
        return

    _showing_error_dialog = True
    try:
        resolved_parent = _resolve_dialog_parent(parent)
        summary = (
            f"An unexpected error occurred while {label}."
            if label
            else "An unexpected error occurred."
        )
        details = "".join(traceback.format_exception(type(exc), exc, tb)).strip()
        from mufinder.app.cluster_ui_utils import show_detailed_warning

        show_detailed_warning(
            resolved_parent,
            UNEXPECTED_ERROR_TITLE,
            summary,
            informative_text=UNEXPECTED_ERROR_GUIDANCE,
            details=details,
        )
    finally:
        _showing_error_dialog = False


def run_guarded_action(
    action: str,
    callback: Callable[..., _T],
    *args: Any,
    parent: QWidget | Callable[[], QWidget | None] | None = None,
    **kwargs: Any,
) -> _T | None:
    """Invoke ``callback(*args, **kwargs)``, reporting any unexpected exception.

    Returns the callback's return value on success, or ``None`` if it raised an
    unexpected exception (or :class:`~mufinder.app.blocking_call.BlockingCallCancelled`).
    """

    _action_stack.append(action)
    try:
        return callback(*args, **kwargs)
    except BlockingCallCancelled:
        return None
    except Exception as exc:
        report_unexpected_action_error(action, exc, parent=parent)
        return None
    finally:
        _action_stack.pop()


def _max_positional_args(callback: Callable[..., Any]) -> int | None:
    """Return how many positional arguments ``callback`` accepts, or ``None`` if unbounded."""

    try:
        signature = inspect.signature(callback)
    except (TypeError, ValueError):
        return None
    count = 0
    for parameter in signature.parameters.values():
        if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            return None
        if parameter.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            count += 1
    return count


def guard_action(
    action: str,
    callback: Callable[..., Any],
    *,
    parent: QWidget | Callable[[], QWidget | None] | None = None,
) -> Callable[..., Any]:
    """Return a slot wrapper that runs ``callback`` through :func:`run_guarded_action`.

    Trims excess positional arguments when ``callback`` accepts fewer (for
    example Qt's ``clicked(bool)`` signal connected to a zero-argument slot),
    matching Qt's own slot-binding rule.
    """

    max_positional = _max_positional_args(callback)

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        trimmed = args if max_positional is None else args[:max_positional]
        return run_guarded_action(action, callback, *trimmed, parent=parent, **kwargs)

    return wrapped


class UnexpectedErrorHook:
    """Application-level ``sys.excepthook`` that reports uncaught GUI-thread exceptions."""

    def __init__(self, app: object) -> None:
        self._app = app
        self._previous = sys.excepthook
        self._hook_fn: (
            Callable[[type[BaseException], BaseException, TracebackType | None], None] | None
        ) = None
        self._about_to_quit: Any = None
        self._installed = False

    def install(self) -> None:
        """Install this hook on ``sys.excepthook`` if not already active."""

        if self._installed:
            return
        self._previous = sys.excepthook
        self._hook_fn = self._handle
        sys.excepthook = self._hook_fn
        about_to_quit = getattr(self._app, "aboutToQuit", None)
        if about_to_quit is not None and hasattr(about_to_quit, "connect"):
            about_to_quit.connect(self.uninstall)
            self._about_to_quit = about_to_quit
        self._installed = True

    def uninstall(self) -> None:
        """Restore the previous ``sys.excepthook`` when this hook is active."""

        about_to_quit, self._about_to_quit = self._about_to_quit, None
        if about_to_quit is not None and hasattr(about_to_quit, "disconnect"):
            try:
                about_to_quit.disconnect(self.uninstall)
            except (RuntimeError, TypeError):
                pass
        if not self._installed:
            return
        if sys.excepthook is self._hook_fn:
            sys.excepthook = self._previous
        self._hook_fn = None
        self._installed = False

    def _handle(
        self,
        exc_type: type[BaseException],
        exc_value: BaseException,
        exc_tb: TracebackType | None,
    ) -> None:
        if issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
            self._previous(exc_type, exc_value, exc_tb)
            return
        if issubclass(exc_type, BlockingCallCancelled):
            return
        app = QApplication.instance()
        on_gui_thread = app is not None and QThread.currentThread() is app.thread()
        action = active_action() if on_gui_thread else None
        report_unexpected_action_error(action, exc_value, exc_tb=exc_tb)
        if not on_gui_thread:
            self._previous(exc_type, exc_value, exc_tb)


def install_unexpected_error_hook(app: object) -> UnexpectedErrorHook:
    """Install and return an :class:`UnexpectedErrorHook` for ``app``.

    When ``app`` exposes ``aboutToQuit``, the hook automatically uninstalls
    itself before the application exits.
    """

    hook = UnexpectedErrorHook(app)
    hook.install()
    return hook


__all__ = [
    "UNEXPECTED_ERROR_GUIDANCE",
    "UNEXPECTED_ERROR_TITLE",
    "UnexpectedErrorHook",
    "action_label_from_text",
    "active_action",
    "guard_action",
    "install_unexpected_error_hook",
    "report_unexpected_action_error",
    "run_guarded_action",
]
