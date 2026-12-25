"""Shared helpers for workflow job, result and asset tables."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from time import monotonic
from typing import Callable
from uuid import UUID
import weakref

import shiboken6
from PySide6.QtCore import (
    QEvent,
    QItemSelectionModel,
    QMetaObject,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    QPoint,
    QSignalBlocker,
    QSize,
    QTimer,
    SIGNAL,
    Qt,
)
from PySide6.QtGui import QAction, QColor, QContextMenuEvent, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QGridLayout,
    QHeaderView,
    QLabel,
    QLayout,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizeGrip,
    QSizePolicy,
    QStatusBar,
    QStyle,
    QStyleOptionHeader,
    QStyleOptionViewItem,
    QStyledItemDelegate,
    QTabBar,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QToolTip,
    QTreeWidget,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.action_errors import (
    action_label_from_text,
    guard_action,
    run_guarded_action,
)
from mufinder.app.table_keyboard import TabStopTable
from mufinder.app.adapter_common import coerce_supercell_matrix, supercell_label
from mufinder.app.relaxation_adapter import suggested_grid_for_row
from mufinder.app.relaxation_types import SupercellMatrix
from mufinder.app.screen_utils import available_screen_area, clamp_to_screen
from mufinder.app.selection_snapshot import SelectionSnapshotComboBox, resolve_target_keys
from mufinder.app.theme import (
    mark_main_action,
    reading_scroll_area,
    scaled_to_text,
    status_brush,
    table_gridline,
    use_square_top_table_corners,
    use_tabbed_table_corners,
)
from mufinder.app.workflow_submission import (
    CONFIGURABLE_WORKFLOW_ROW_STATUSES,
    READY_WORKFLOW_ROW_STATUSES,
    UNSUBMITTED_WORKFLOW_ROW_STATUSES,
)
from mufinder.castep_io.types import ValueWithUnit
from mufinder.domain.text import format_whole_mev, grid_text, plural
from mufinder.science.kpoint_grids import spacing_from_grid
from mufinder.services.quantum_results import WARNING_MARK

#: What a results cell shows while a value does not exist yet.
NO_VALUE_TEXT = "–"


def marked_result_value(text: str, warnings: Sequence[str]) -> str:
    """Return a result cell's text, marked with ``⚠`` when its row carries a warning."""

    return f"{text} {WARNING_MARK}" if warnings and text != NO_VALUE_TEXT else text


def format_energy_mev(energy_ev: float | None, *, signed: bool = False) -> str:
    """Format an energy in eV as whole meV for a results table.

    ``None`` or a non-finite value (a diverged band image) gives a dash, and ``0`` has
    no sign.
    """

    return format_whole_mev(energy_ev, signed=signed, missing=NO_VALUE_TEXT)


#: Values at most this large are shown as ``0`` by :func:`format_table_number`.
DISPLAY_ZERO_ABSOLUTE_TOLERANCE = 1e-12

#: Values at most this fraction of their row's scale are shown as ``0``.
DISPLAY_ZERO_RELATIVE_TOLERANCE = 1e-9


def format_table_number(
    value: float,
    *,
    scale: float = 0.0,
    absolute_tolerance: float = DISPLAY_ZERO_ABSOLUTE_TOLERANCE,
    relative_tolerance: float = DISPLAY_ZERO_RELATIVE_TOLERANCE,
) -> str:
    """Format a number for a results table with six significant figures.

    A value no larger than ``absolute_tolerance``, or than ``relative_tolerance``
    times ``scale`` (the magnitude of the row it belongs to), is rounding noise
    and shows as ``0``. No cell ever shows ``-0``.
    """

    number = float(value)
    threshold = max(absolute_tolerance, relative_tolerance * abs(float(scale)))
    if abs(number) <= threshold:
        number = 0.0
    return f"{number + 0.0:.6g}"


def format_three_figures(value: float, *, scale: float = 0.0) -> str:
    """Format a number to three significant figures, keeping trailing zeros.

    Rounding noise shows as ``0``, judged as in :func:`format_table_number`.
    """

    number = float(value)
    threshold = max(
        DISPLAY_ZERO_ABSOLUTE_TOLERANCE, DISPLAY_ZERO_RELATIVE_TOLERANCE * abs(float(scale))
    )
    if abs(number) <= threshold:
        return "0"
    return f"{number:#.3g}".rstrip(".")


def format_vector_components(values: Sequence[float], *, scale: float = 0.0) -> tuple[str, ...]:
    """Format each component of a vector with :func:`format_table_number`.

    Components are judged against the larger of the vector's norm and
    ``scale``, so noise in a component that should vanish shows as ``0``.
    """

    numbers = [float(value) for value in values]
    norm = sum(number * number for number in numbers) ** 0.5
    row_scale = max(norm, abs(float(scale)))
    return tuple(format_table_number(number, scale=row_scale) for number in numbers)


def bind_delete_shortcuts(
    widget: QWidget,
    slot: Callable[[], None],
    *,
    context: Qt.ShortcutContext = Qt.ShortcutContext.WidgetWithChildrenShortcut,
    action: str = "removing the selected item",
) -> tuple[QShortcut, QShortcut]:
    """Bind a delete/remove ``slot`` to both Delete and Backspace on ``widget``.

    macOS delivers the physical Delete key as ``Qt.Key.Key_Backspace``, so
    AGENTS.md requires every delete/remove/cancel/reset shortcut to bind both
    ``QKeySequence.StandardKey.Delete`` and ``Qt.Key.Key_Backspace`` — binding
    only the standard "Delete" key sequence leaves macOS users unable to
    trigger the action from the keyboard. Returns the two ``QShortcut``
    instances so callers can keep references alive (Qt shortcuts are owned by
    their parent widget, but callers historically stash them on ``self`` as
    well).
    """

    guarded = guard_action(action, slot, parent=widget)
    delete_shortcut = QShortcut(QKeySequence.StandardKey.Delete, widget)
    delete_shortcut.setContext(context)
    delete_shortcut.activated.connect(guarded)
    backspace_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Backspace), widget)
    backspace_shortcut.setContext(context)
    backspace_shortcut.activated.connect(guarded)
    return delete_shortcut, backspace_shortcut


#: Qt's ``QWIDGETSIZE_MAX``, used to clear ``QMessageBox``'s fixed-size lock.
_UNCONSTRAINED_WIDGET_SIZE = QSize(16_777_215, 16_777_215)
_RESIZABLE_FILTER_PROPERTY = "mufinderResizableMessageBoxFilter"
_MESSAGE_TEXT_SCROLL_NAME = "mufinderMessageTextScrollArea"

#: The details toggle of a message box, closed and open (Qt's own reads ``Show Details...``).
SHOW_DETAILS_TEXT = "Show details…"
HIDE_DETAILS_TEXT = "Hide details"
_DETAILS_TOGGLE_PROPERTY = "mufinderDetailsToggle"
_MESSAGE_BOX_FILTER_EVENTS = frozenset(
    (
        QEvent.Type.Show,
        QEvent.Type.Resize,
        QEvent.Type.LayoutRequest,
        QEvent.Type.Move,
        QEvent.Type.WindowActivate,
    )
)


def _reserve_size_grip_margin(box: QMessageBox) -> int:
    """Keep a resizable box's size grip below its bottom row; return any added margin."""

    if not box.isSizeGripEnabled():
        return 0
    layout = box.layout()
    grip = box.findChild(QSizeGrip)
    if layout is None or grip is None:
        return 0
    margins = layout.contentsMargins()
    grip_height = grip.sizeHint().height()
    if grip.isVisible():
        grip_height = max(grip_height, grip.height())
    if margins.bottom() >= grip_height:
        return 0
    added = grip_height - margins.bottom()
    margins.setBottom(grip_height)
    layout.setContentsMargins(margins)
    return added


class _ResizableMessageBoxFilter(QObject):
    """Manage a ``QMessageBox``'s sizing, grip clearance, details toggle and screen fit.

    Qt's ``QMessageBox`` re-locks ``minimumSize == maximumSize`` and snaps back
    to its default width when shown and whenever its Details pane is toggled.
    This filter releases that lock when resizing is enabled, reserves bottom
    margin so the size grip never overlaps a button, keeps a user-chosen width
    through Details toggles, names the Details toggle in MuFinder's words, and
    keeps every box — even one whose main and informative text exceed a short
    screen — inside the screen's available area with its buttons reachable.
    """

    def __init__(self, box: QMessageBox, *, resizable: bool) -> None:
        super().__init__(box)
        self._box_ref = weakref.ref(box)
        self._resizable = resizable
        self._pending = False
        self._settled = False
        self._settling = False
        self._settled_width: int | None = None
        self._user_width: int | None = None

    def _box(self) -> QMessageBox | None:
        if not shiboken6.isValid(self):
            return None
        ref = getattr(self, "_box_ref", None)
        box = ref() if ref is not None else None
        if not isinstance(box, QMessageBox) or not shiboken6.isValid(box):
            return None
        return box

    def _details_toggle(self, box: QMessageBox) -> QPushButton | None:
        for button in box.buttons():
            if (
                isinstance(button, QPushButton)
                and shiboken6.isValid(button)
                and button.property(_DETAILS_TOGGLE_PROPERTY)
            ):
                return button
        return None

    def enable_resizing(self) -> None:
        self._resizable = True

    def attach_details_toggle(self, toggle: QPushButton) -> None:
        if toggle.property(_DETAILS_TOGGLE_PROPERTY):
            return
        toggle.setProperty(_DETAILS_TOGGLE_PROPERTY, True)
        toggle.clicked.connect(self._after_toggle_press)
        self.name_toggle()

    def _details_open(self, box: QMessageBox) -> bool:
        view = box.findChild(QTextEdit)
        holder = view.parentWidget() if view is not None else None
        return holder is not None and not holder.isHidden()

    def name_toggle(self, box: QMessageBox | None = None) -> None:
        target = box if box is not None else self._box()
        if target is None:
            return
        toggle = self._details_toggle(target)
        if toggle is not None:
            text = HIDE_DETAILS_TEXT if self._details_open(target) else SHOW_DETAILS_TEXT
            toggle.setText(text)
            toggle.setAccessibleName(text)

    def _unlock_text_edits(self, box: QMessageBox) -> None:
        for text_edit in box.findChildren(QTextEdit):
            if (
                shiboken6.isValid(text_edit)
                and text_edit.maximumSize() != _UNCONSTRAINED_WIDGET_SIZE
            ):
                text_edit.setMaximumSize(_UNCONSTRAINED_WIDGET_SIZE)

    def _schedule_settle(self) -> None:
        if not self._pending:
            self._pending = True
            QTimer.singleShot(0, self, self._settle)

    def _after_toggle_press(self) -> None:
        box = self._box()
        if box is None:
            return
        self.name_toggle(box)
        self._schedule_settle()

    def _restore_user_width(self, box: QMessageBox) -> None:
        if not self._resizable or self._user_width is None:
            return
        target_width = self._user_width
        screen = box.screen()
        if screen is not None:
            frame_w = box.frameGeometry().width() - box.width()
            max_width = max(1, available_screen_area(screen).width() - frame_w)
            target_width = min(target_width, max_width)
        target_width = max(target_width, box.minimumWidth())
        if box.width() != target_width:
            box.resize(target_width, box.height())
            layout = box.layout()
            if layout is not None:
                layout.activate()

    def _make_message_text_scrollable(
        self, box: QMessageBox, avail_width: int, room: int
    ) -> QScrollArea | None:
        existing = box.findChild(QScrollArea, _MESSAGE_TEXT_SCROLL_NAME)
        if existing is not None:
            return existing
        grid = box.layout()
        if not isinstance(grid, QGridLayout):
            return None
        labels = [
            label
            for name in ("qt_msgbox_label", "qt_msgbox_informativelabel")
            if (label := box.findChild(QLabel, name)) is not None
        ]
        positions = [
            grid.getItemPosition(index) for label in labels if (index := grid.indexOf(label)) >= 0
        ]
        if not positions:
            return None
        top_row = min(pos[0] for pos in positions)
        bottom_row = max(pos[0] + pos[2] for pos in positions)
        col = positions[0][1]
        col_span = max(pos[3] for pos in positions)
        text_width = max(label.width() for label in labels)
        box_width = box.width()
        area = reading_scroll_area(box)
        area.setObjectName(_MESSAGE_TEXT_SCROLL_NAME)
        area.setAccessibleName("Message")
        area.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        area.setMinimumHeight(min(3 * box.fontMetrics().lineSpacing(), max(1, room // 3)))
        scroll_bar = area.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent, None, area)
        gutter = area.viewportMargins()
        frame_w = box.frameGeometry().width() - box_width
        non_text_w = max(0, box_width - text_width)
        max_box_w = max(1, avail_width - frame_w)
        max_area_w = max(1, max_box_w - non_text_w)
        area.setMinimumWidth(
            min(text_width + scroll_bar + gutter.left() + gutter.right(), max_area_w)
        )
        content = QWidget(area)
        vbox = QVBoxLayout(content)
        vbox.setContentsMargins(0, 0, 0, 0)
        if grid.verticalSpacing() >= 0:
            vbox.setSpacing(grid.verticalSpacing())
        for label in labels:
            grid.removeWidget(label)
            label.setParent(content)
            label.setWordWrap(True)
            vbox.addWidget(label)
        vbox.addStretch(1)
        area.setWidget(content)
        grid.addWidget(area, top_row, col, bottom_row - top_row, col_span)
        grid.setRowStretch(top_row, 1)
        # Show the newly added scroll area immediately so layout.minimumSize() includes
        # its minimum width on the very first pass instead of ignoring a hidden child.
        if box.isVisible():
            area.show()
        return area

    def _fit_screen_height(self, box: QMessageBox) -> None:
        """Keep ``box`` no taller than the screen's available area."""

        screen = box.screen()
        if screen is None:
            return
        avail = available_screen_area(screen)
        frame_h = box.frameGeometry().height() - box.height()
        room = max(1, avail.height() - frame_h)

        layout = box.layout()
        view = box.findChild(QTextEdit)
        details_open = view is not None and self._details_open(box)
        area = box.findChild(QScrollArea, _MESSAGE_TEXT_SCROLL_NAME)
        if isinstance(layout, QGridLayout) and area is not None and layout.rowCount() > 3:
            # Give the details row stretch only while open; a hidden row with stretch
            # still claims vertical space in QGridLayout.
            layout.setRowStretch(3, 1 if details_open else 0)
        if area is not None and box.height() < room:
            # After Qt's updateSize() collapses a scrolled message box down to the
            # scroll area's minimum height, expand back up to the screen limit so
            # the message text uses the available vertical room.
            if layout is not None:
                layout.activate()
            content = area.widget()
            viewport_w = area.viewport().width()
            content_h = (
                content.heightForWidth(viewport_w)
                if content is not None and content.hasHeightForWidth() and viewport_w > 0
                else (content.sizeHint().height() if content is not None else 0)
            )
            gutter = area.viewportMargins()
            wanted_area_h = content_h + gutter.top() + gutter.bottom() + 2 * area.frameWidth()
            extra = wanted_area_h - area.height()
            if extra > 0:
                box.resize(box.width(), min(room, box.height() + extra))
                if layout is not None:
                    layout.activate()

        if max(box.height(), box.minimumHeight()) <= room:
            return

        if layout is not None:
            layout.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        if not self._resizable:
            box.setMaximumSize(_UNCONSTRAINED_WIDGET_SIZE)

        if details_open and view is not None:
            # The details scroll, so they give up height first, down to a few lines.
            excess = max(box.height(), box.minimumHeight()) - room
            lines = 3 * view.fontMetrics().lineSpacing()
            current = max(view.minimumHeight(), view.height())
            view.setMinimumHeight(max(lines, current - excess))

        if layout is not None:
            layout.activate()
            height_for_width = layout.totalHeightForWidth(box.width())
            if details_open and view is not None:
                # totalHeightForWidth counts the details view at its preferred sizeHint;
                # subtract what it can give up down to its minimumHeight.
                spare_details = max(0, view.sizeHint().height() - view.minimumHeight())
                needed = max(layout.minimumSize().height(), height_for_width - spare_details)
            else:
                needed = max(layout.minimumSize().height(), height_for_width)
        else:
            needed = box.minimumHeight()

        if needed > room:
            area = self._make_message_text_scrollable(box, avail.width(), room)
            if isinstance(layout, QGridLayout) and area is not None and layout.rowCount() > 3:
                layout.setRowStretch(3, 1 if details_open else 0)
            if layout is not None:
                layout.invalidate()
                layout.activate()
                min_size = layout.minimumSize()
                needed = min_size.height()
                frame_w = box.frameGeometry().width() - box.width()
                max_box_w = max(1, avail.width() - frame_w)
                box.setMinimumWidth(min(box.minimumWidth(), max(min_size.width(), 1), max_box_w))
                target_w = min(max(box.width(), min_size.width()), max_box_w)
                if target_w != box.width():
                    box.resize(target_w, box.height())
                    layout.activate()

        box.setMinimumHeight(min(box.minimumHeight(), needed, room))
        if box.height() > room:
            box.resize(box.width(), room)
            if layout is not None:
                layout.activate()

    def _settle(self) -> None:
        box = self._box()
        if box is None:
            return
        self._pending = False
        self._settling = True
        try:
            self.name_toggle(box)
            added_margin = 0
            if self._resizable:
                added_margin = _reserve_size_grip_margin(box)
                self._unlock_text_edits(box)
                layout = box.layout()
                if layout is not None:
                    layout.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
                box.setMaximumSize(_UNCONSTRAINED_WIDGET_SIZE)
                if added_margin > 0 and box.isVisible():
                    box.resize(box.width(), box.height() + added_margin)
            if box.isVisible():
                self._restore_user_width(box)
                self._fit_screen_height(box)
                clamp_to_screen(box)
                self._settled = True
                self._settled_width = box.width()
        finally:
            self._settling = False

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API.
        kind = event.type()
        if kind == QEvent.Type.DeferredDelete:
            box = self._box()
            if box is not None and watched is box:
                box.removeEventFilter(self)
            return False
        if kind not in _MESSAGE_BOX_FILTER_EVENTS:
            return False
        box = self._box()
        if box is None or watched is not box:
            return False
        if kind == QEvent.Type.Show:
            if self._resizable:
                _reserve_size_grip_margin(box)
            self._schedule_settle()
        elif kind == QEvent.Type.Resize:
            if self._resizable and box.maximumSize() != _UNCONSTRAINED_WIDGET_SIZE:
                self._schedule_settle()
            elif (
                self._resizable
                and self._settled
                and not self._settling
                and box.isVisible()
                and (self._user_width is not None or box.width() != self._settled_width)
            ):
                self._user_width = box.width()
        elif kind == QEvent.Type.LayoutRequest:
            if self._resizable:
                self._unlock_text_edits(box)
            if box.maximumSize() == _UNCONSTRAINED_WIDGET_SIZE:
                # While already unlocked (e.g. a user resize re-wraps informative
                # text, or a short screen put long text in a scroll area), activate
                # the layout directly so QMessageBox::event() does not run
                # updateSize() and snap the dialog back to a fixed size.
                layout = box.layout()
                if layout is not None:
                    layout.activate()
                return True
            if self._resizable:
                self._schedule_settle()
        elif kind in (QEvent.Type.Move, QEvent.Type.WindowActivate):
            if self._settled and not self._settling and box.isVisible():
                screen = box.screen()
                if (
                    screen is not None
                    and box.frameGeometry().height() > available_screen_area(screen).height()
                ):
                    self._schedule_settle()
        return False


def _message_box_filter(box: QMessageBox, *, resizable: bool) -> _ResizableMessageBoxFilter:
    existing = box.findChild(_ResizableMessageBoxFilter)
    if existing is not None:
        if resizable:
            existing.enable_resizing()
        return existing
    event_filter = _ResizableMessageBoxFilter(box, resizable=resizable)
    box.installEventFilter(event_filter)
    box.setProperty(_RESIZABLE_FILTER_PROPERTY, True)
    return event_filter


def make_message_box_resizable(box: QMessageBox) -> QMessageBox:
    """Allow a QMessageBox with details to be resized by the user.

    Qt's ``QMessageBox`` re-locks ``minimumSize == maximumSize`` when shown and
    whenever its Details pane is toggled; the installed filter releases that
    lock afterwards so the size grip and window edges resize the dialog freely,
    keeps the size grip clear of the buttons, and keeps a user-chosen width
    through Details toggles.
    """

    box.setSizeGripEnabled(True)
    box.setWindowFlag(Qt.WindowType.MSWindowsFixedSizeDialogHint, False)
    if isinstance(box, QMessageBox):
        _reserve_size_grip_margin(box)
        _message_box_filter(box, resizable=True)
    return box


def set_message_box_details(box: QMessageBox, text: str) -> None:
    """Put ``text`` behind ``box``'s details toggle: the one way a box shows details.

    The toggle reads ``Show details…`` and ``Hide details``. It is never the
    default button, so Enter presses the box's default from it and Space opens
    and closes the details. The details wrap at the box's width and scroll in an
    area of bounded height; the box can be resized, keeps a user-chosen width
    through toggles, and never opens or expands taller than the screen's
    available area.
    """

    before = set(box.buttons())
    box.setDetailedText(text)
    make_message_box_resizable(box)
    added = [button for button in box.buttons() if button not in before]
    if box.property(_DETAILS_TOGGLE_PROPERTY) or not added:
        return
    toggle = added[0]
    if not isinstance(toggle, QPushButton):
        return
    toggle.setAutoDefault(False)
    box_filter = _message_box_filter(box, resizable=True)
    box_filter.attach_details_toggle(toggle)
    box.setProperty(_DETAILS_TOGGLE_PROPERTY, True)


def _message_box(
    parent: QWidget,
    icon: QMessageBox.Icon,
    title: str,
    text: str,
    detail: str,
    detailed_text: str,
) -> QMessageBox:
    """Return a message box with its text set and no buttons yet.

    ``text`` may be rich text (a charge badge); ``detail`` is always plain, so a
    job label holding ``<`` or ``&`` shows as typed and line breaks stay.
    """

    box = QMessageBox(parent)
    box.setIcon(icon)
    box.setWindowTitle(title)
    box.setText(text)
    if detail:
        box.setInformativeText(detail)
        if (informative := box.findChild(QLabel, "qt_msgbox_informativelabel")) is not None:
            informative.setTextFormat(Qt.TextFormat.PlainText)
    if detailed_text:
        set_message_box_details(box, detailed_text)
    else:
        _message_box_filter(box, resizable=False)
    return box


def confirm_destructive(
    parent: QWidget,
    title: str,
    text: str,
    detail: str = "",
    accept_label: str = "Remove",
    reject_label: str = "Cancel",
    *,
    detailed_text: str = "",
) -> bool:
    """Ask the user to confirm an action that removes, cancels, or discards something.

    Every delete, remove, cancel or dismiss prompt in the app goes
    through this one dialog, whichever way it was triggered (row control,
    button, menu, or Delete/Backspace), so the question always looks the same.
    The safe choice is the default button and the one Escape maps to. Buttons
    carry action labels (``Delete supercell`` / ``Cancel``) rather than Yes/No,
    and "Cancel" is replaced (by :data:`DONT_CANCEL_TEXT` for jobs) when the
    action being confirmed is itself a cancellation. ``detailed_text`` goes
    behind the box's ``Show details…`` toggle. A question with more than two answers
    uses :func:`confirm_choice`.

    Kept as a module-level function so tests replace it instead of driving a
    modal dialog; callers must look it up on the module at call time.
    """

    box = _message_box(parent, QMessageBox.Icon.Warning, title, text, detail, detailed_text)
    accept_button = box.addButton(accept_label, QMessageBox.ButtonRole.DestructiveRole)
    reject_button = box.addButton(reject_label, QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(reject_button)
    box.setEscapeButton(reject_button)
    box.exec()
    return box.clickedButton() is accept_button


def confirm_choice(
    parent: QWidget,
    title: str,
    text: str,
    choices: Sequence[tuple[str, str]],
    *,
    default: str,
    escape: str,
    detail: str = "",
    detailed_text: str = "",
    destructive: Sequence[str] = (),
    icon: QMessageBox.Icon = QMessageBox.Icon.Question,
) -> str:
    """Ask a question whose answers are named actions, and return the chosen key.

    The non-destructive sibling of :func:`confirm_destructive`, also used for a
    destructive question with more than two answers. ``choices`` lists
    ``(key, label)`` pairs (the platform lays the buttons out by role, so
    this is not necessarily the order shown); each label names what the button
    does (``Save`` / ``Don't save`` / ``Cancel``), never Yes/No. ``default`` is
    the key of the default button and ``escape`` the key Escape and closing the
    box answer with; both must be in ``choices``. Keys in ``destructive`` get
    the destructive button role, the ``escape`` key the reject role.

    Kept as a module-level function so tests replace it instead of driving a
    modal dialog; callers must look it up on the module at call time.
    """

    keys = [key for key, _label in choices]
    for name, key in (("default", default), ("escape", escape)):
        if key not in keys:
            raise ValueError(f"{name} choice {key!r} is not one of {keys}")
    box = _message_box(parent, icon, title, text, detail, detailed_text)
    buttons: dict[str, QPushButton] = {}
    for key, label in choices:
        if key == escape:
            role = QMessageBox.ButtonRole.RejectRole
        elif key in destructive:
            role = QMessageBox.ButtonRole.DestructiveRole
        else:
            role = QMessageBox.ButtonRole.AcceptRole
        buttons[key] = box.addButton(label, role)
    box.setDefaultButton(buttons[default])
    box.setEscapeButton(buttons[escape])
    box.exec()
    clicked = box.clickedButton()
    for key, button in buttons.items():
        if clicked is button:
            return key
    return escape


def reserve_button_width(button: QPushButton, *sample_labels: str) -> None:
    """Fix ``button``'s minimum width to fit every label in ``sample_labels``.

    Keeps a dialog's dynamic accept button (such as ``Generate 6 cutoffs``)
    from shifting neighbouring buttons or resizing the dialog as its count
    changes. Measures ``sizeHint()`` under the active style and font rather
    than hardcoding pixel widths.
    """

    button.setMinimumWidth(0)
    current = button.text()
    widest = button.sizeHint().width()
    for label in sample_labels:
        button.setText(label)
        widest = max(widest, button.sizeHint().width())
    button.setText(current)
    button.setMinimumWidth(widest)


class _TextPromptDialog(QDialog):
    """Single-line text prompt whose accept button names its action."""

    def __init__(
        self,
        parent: QWidget | None,
        title: str,
        label: str,
        *,
        accept_label: str,
        text: str = "",
        echo_mode: QLineEdit.EchoMode = QLineEdit.EchoMode.Normal,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        layout = QVBoxLayout(self)

        prompt_label = QLabel(label, self)
        prompt_label.setWordWrap(True)
        self._input = QLineEdit(text, self)
        self._input.setEchoMode(echo_mode)
        self._input.setMinimumWidth(scaled_to_text(280))
        prompt_label.setBuddy(self._input)
        layout.addWidget(prompt_label)
        layout.addWidget(self._input)

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        ok_button = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_button is not None:
            ok_button.setText(accept_label)
            ok_button.setDefault(True)
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        layout.addWidget(self._buttons)

        self._input.selectAll()
        self._input.setFocus()

    def text_value(self) -> str:
        """Return the text currently entered in the prompt field."""

        return self._input.text()


def prompt_text(
    parent: QWidget | None,
    title: str,
    label: str,
    *,
    accept_label: str,
    text: str = "",
    echo_mode: QLineEdit.EchoMode = QLineEdit.EchoMode.Normal,
) -> tuple[str, bool]:
    """Ask for one line of text with an action-named accept button.

    Replaces ``QInputDialog.getText``, whose accept button reads ``OK``.
    ``accept_label`` names the action (``Rename``, ``Create workspace``,
    ``Connect``) and stays the dialog's default button so Enter accepts and
    Escape cancels. Returns ``(text, accepted)``.

    Kept as a module-level function so tests replace it instead of driving a
    modal dialog; callers must look it up on the module at call time.
    """

    dialog = _TextPromptDialog(
        parent,
        title,
        label,
        accept_label=accept_label,
        text=text,
        echo_mode=echo_mode,
    )
    result = dialog.exec()
    if not shiboken6.isValid(dialog):
        return "", False
    accepted = result == QDialog.DialogCode.Accepted
    value = dialog.text_value() if accepted else ""
    dialog.deleteLater()
    return value, accepted


def cancelled_jobs_text(count: int) -> str:
    """Say that ``count`` queued or running jobs will be cancelled; ``""`` for none.

    The one wording of a removal's cancellations, in its confirmation and in
    the question a row's remove button asks when several rows are selected.
    """

    if count <= 0:
        return ""
    return f"{plural(count, 'job is', 'jobs are')} queued or running and will be cancelled."


def submitted_jobs_text(count: int) -> str:
    """Say that ``count`` submitted jobs will be removed; ``""`` for none.

    The one wording for settled submitted jobs a removal deletes beyond what
    the current table shows, in its confirmation and in the scope question.
    """

    if count <= 0:
        return ""
    return f"{plural(count, 'submitted job')} will be removed."


def kept_jobs_text(*, by_name_count: int = 0, for_another_sweep_count: int = 0) -> str:
    """Say how many jobs a removal leaves in the project; ``""`` for none.

    The one wording for jobs a convergence removal leaves alone, in row and
    sweep confirmations and in the row-removal scope question: first jobs
    found by name alone (a sweep saved before job mappings), then jobs
    another listed sweep also shows.
    """

    parts: list[str] = []
    if by_name_count > 0:
        kept = plural(by_name_count, "job stays", "jobs stay")
        parts.append(f"{kept} in the project, on the Job Dashboard.")
    if for_another_sweep_count > 0:
        kept = plural(
            for_another_sweep_count,
            "job another sweep also shows stays",
            "jobs another sweep also shows stay",
        )
        parts.append(f"{kept} in the project.")
    return " ".join(parts)


def confirm_row_removal(
    parent: QWidget,
    count: int,
    *,
    noun: tuple[str, str] = ("row", "rows"),
    submitted_count: int = 0,
    cancelling_count: int = 0,
    kept_by_name_count: int = 0,
    kept_for_another_sweep_count: int = 0,
    count_settled_as_jobs: bool = False,
    note: str = "",
) -> bool:
    """Confirm removing ``count`` rows from a workflow table.

    ``submitted_count`` is how many of them already have a job behind them, and
    ``cancelling_count`` how many of those jobs are still queued or running and
    will be cancelled by the removal; both are reported so the prompt says what
    is at stake rather than just how many rows. When ``count_settled_as_jobs``
    is true (a row may hold jobs on other source structures that the current
    table does not show), the non-cancelling jobs are reported as submitted
    jobs rather than rows. ``kept_by_name_count`` is how
    many distinct jobs the rows found by name alone, which the removal leaves
    in the project (a convergence sweep written before job mappings), and
    ``kept_for_another_sweep_count`` how many distinct jobs another listed
    convergence sweep also shows, which the removal leaves to it; their rows
    count in neither of the first two. ``note`` is a sentence the detail ends
    with, for what the removal does beyond the rows and their jobs (a
    relaxation analysis whose grouping it clears).
    """

    if count <= 0:
        return False
    details: list[str] = []
    if cancelling_count:
        details.append(cancelled_jobs_text(cancelling_count))
    settled = submitted_count - cancelling_count
    if settled > 0:
        if count_settled_as_jobs:
            details.append(submitted_jobs_text(settled))
        else:
            details.append(
                f"{plural(settled, *noun)} already {'has' if settled == 1 else 'have'} a submitted job."
            )
    if kept := kept_jobs_text(
        by_name_count=kept_by_name_count,
        for_another_sweep_count=kept_for_another_sweep_count,
    ):
        details.append(kept)
    if note:
        details.append(note)
    return confirm_destructive(
        parent,
        f"Remove {noun[0] if count == 1 else noun[1]}",
        f"Remove {plural(count, *noun)}?",
        " ".join(details),
        f"Remove {plural(count, *noun)}",
    )


#: Room a content-sized column keeps beside its widest cell.
PADDED_CELL_HORIZONTAL_PADDING = 10

#: Standard row height for padded workflow and analysis tables.
PADDED_TABLE_ROW_HEIGHT = 32


class PaddedCellDelegate(QStyledItemDelegate):
    """Widens every cell's size hint, so a content-sized column does not crowd its text."""

    def sizeHint(  # noqa: N802 - Qt API naming.
        self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> QSize:
        return super().sizeHint(option, index) + QSize(PADDED_CELL_HORIZONTAL_PADDING, 0)


#: Shown after a right-aligned number, cell and header, so it keeps clear of the
#: left-aligned text of the next column. Only the display carries it: the item's
#: text, copying and tooltips do not. Two no-break spaces are about 6 px at the
#: designed text size, and Qt measures, draws and elides them with the text.
NUMBER_TRAILING_GAP = "\u00a0\u00a0"
_NUMBER_ALIGNMENT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter


def with_number_gap(text: str) -> str:
    """Return ``text`` as a right-aligned number shows it: each line ends in the gap."""

    return "\n".join(line + NUMBER_TRAILING_GAP for line in text.split("\n"))


class _NumberCellDelegate(QStyledItemDelegate):
    """Right-aligns a column of numbers, keeping the table's own cell padding.

    The text ends ``NUMBER_TRAILING_GAP`` in from the right edge, room the
    column's measured width includes, unless a narrow table has given the gap
    up (``gap_given_up``); an editor opens right-aligned too.
    """

    gap_given_up = False

    def initStyleOption(  # noqa: N802 - Qt API naming.
        self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> None:
        super().initStyleOption(option, index)
        option.displayAlignment = _NUMBER_ALIGNMENT
        if option.text and not self.gap_given_up:
            option.text = with_number_gap(option.text)

    def _padding(self) -> int:
        view = self.parent()
        if isinstance(view, QAbstractItemView) and isinstance(
            view.itemDelegate(), PaddedCellDelegate
        ):
            return PADDED_CELL_HORIZONTAL_PADDING
        return 0

    def sizeHint(  # noqa: N802 - Qt API naming.
        self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> QSize:
        size = super().sizeHint(option, index) + QSize(self._padding(), 0)
        if self.gap_given_up:
            # The column is measured with its gap, whether shown or not.
            size.setWidth(size.width() + option.fontMetrics.horizontalAdvance(NUMBER_TRAILING_GAP))
        return size

    def createEditor(  # noqa: N802 - Qt API naming.
        self,
        parent: QWidget,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> QWidget:
        editor = super().createEditor(parent, option, index)
        if isinstance(editor, QLineEdit):
            editor.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return editor


class WorkflowTableHeader(QHeaderView):
    """The horizontal header of a workflow table.

    A right-aligned label ends ``NUMBER_TRAILING_GAP`` in from the right, as its
    cells do, unless its column has given the gap up (``gapless``); Qt draws
    every label itself.
    """

    gapless: frozenset[int] = frozenset()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        # As the header a QTableView makes for itself.
        self.setSectionsClickable(True)
        self.setHighlightSections(True)

    def right_aligned(self, logical_index: int) -> bool:
        model = self.model()
        if model is None:
            return False
        alignment = model.headerData(
            logical_index, self.orientation(), Qt.ItemDataRole.TextAlignmentRole
        )
        return alignment is not None and bool(
            Qt.AlignmentFlag(int(alignment)) & Qt.AlignmentFlag.AlignRight
        )

    def initStyleOptionForIndex(  # noqa: N802 - Qt API naming.
        self, option: QStyleOptionHeader, logical_index: int
    ) -> None:
        super().initStyleOptionForIndex(option, logical_index)
        if option.text and logical_index not in self.gapless and self.right_aligned(logical_index):
            option.text = with_number_gap(option.text)

    def sectionSizeFromContents(self, logical_index: int) -> QSize:  # noqa: N802 - Qt API.
        # Qt measures a section without initStyleOptionForIndex, so the gap a
        # right-aligned label is painted with is added here.
        size = super().sectionSizeFromContents(logical_index)
        if self.right_aligned(logical_index):
            size.setWidth(size.width() + self.fontMetrics().horizontalAdvance(NUMBER_TRAILING_GAP))
        return size


def apply_padded_table_rows(
    table: QTableWidget, *, row_height: int = PADDED_TABLE_ROW_HEIGHT
) -> None:
    """Install MuFinder's padded cell delegate and standard row height on ``table``."""

    table.setItemDelegate(PaddedCellDelegate(table))
    table.verticalHeader().setDefaultSectionSize(row_height)
    table.verticalHeader().setMinimumSectionSize(row_height)


class _MaximumHeightTable(TabStopTable):
    """Table that asks a layout for its maximum height instead of Qt's default hint."""

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API naming.
        return QSize(super().sizeHint().width(), self.maximumHeight())


def create_workflow_table(
    headers: tuple[str, ...],
    *,
    resize_to_contents_columns: tuple[int, ...] = (),
    selection_mode: QAbstractItemView.SelectionMode = QAbstractItemView.SelectionMode.ExtendedSelection,
    selection_behavior: QAbstractItemView.SelectionBehavior = QAbstractItemView.SelectionBehavior.SelectRows,
    editable: bool = False,
    show_vertical_header: bool = False,
    corner_style: str = "square",
    stretch_last_section: bool = True,
    default_resize_mode: QHeaderView.ResizeMode = QHeaderView.ResizeMode.Stretch,
    accessible_name: str = "",
    prefer_maximum_height: bool = False,
    parent: QWidget | None = None,
) -> QTableWidget:
    """Build a table with MuFinder's shared chrome.

    All keyword-only options default to the historical behavior of the
    original ``create_workflow_table`` (no-frame, alternating rows,
    row-selection, no-edit, hidden vertical header, elide-middle, square top
    corners, stretch-to-fill columns), so existing callers are unaffected.

    ``selection_mode``/``selection_behavior`` let sites that need multi-row
    selection (``ExtendedSelection``, the default) opt into single-row or
    no-selection behavior instead. ``editable`` flips the default
    ``NoEditTriggers`` to Qt's standard edit triggers for tables with
    user-editable cells. ``show_vertical_header`` keeps the row-number
    column visible for tables that use it (e.g. as a stable row index).
    ``corner_style`` selects between the default ``"square"`` top-corner
    treatment and ``"tabbed"`` (used inside tab panes). ``stretch_last_section``
    and ``default_resize_mode`` let sites that want every column sized to its
    contents (rather than stretched to fill) opt out of the stretch default.
    ``accessible_name`` is what a screen reader announces for the table: the
    title of the group or dialog that shows it, in Title Case. With
    ``prefer_maximum_height`` the table asks a layout for its maximum height, which
    the caller sets to hold the rows it may show. A table made with its ``parent``
    takes its place in the Tab order where it is made; one made without joins it
    where a layout adopts it.
    """

    table = (_MaximumHeightTable if prefer_maximum_height else TabStopTable)(
        0, len(headers), parent
    )
    table.setHorizontalHeader(WorkflowTableHeader(table))
    if accessible_name:
        table.setAccessibleName(accessible_name)
    table.setHorizontalHeaderLabels(list(headers))
    table.setFrameShape(QFrame.Shape.NoFrame)
    # Long values (file paths, labels) must elide instead of wrapping, so
    # resizeRowsToContents() cannot balloon row heights.
    table.setWordWrap(False)
    table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
    table.setAlternatingRowColors(True)
    table.setSelectionBehavior(selection_behavior)
    table.setSelectionMode(selection_mode)
    if not editable:
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.verticalHeader().setVisible(show_vertical_header)
    table.horizontalHeader().setSectionResizeMode(default_resize_mode)
    for column in resize_to_contents_columns:
        if 0 <= column < len(headers):
            table.horizontalHeader().setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents
            )
    table.horizontalHeader().setStretchLastSection(stretch_last_section)
    if corner_style == "tabbed":
        use_tabbed_table_corners(table)
    else:
        use_square_top_table_corners(table)
    return table


class _TreeRowDelegate(QStyledItemDelegate):
    """Gives a tree's rows the height a table's rows have.

    A table's row, sized to its contents, is as tall as its one-line row header.
    """

    def sizeHint(  # noqa: N802 - Qt API naming.
        self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> QSize:
        header = self.parent().header()
        label = QStyleOptionHeader()
        label.initFrom(header)
        label.text = "1"
        section = header.style().sizeFromContents(
            QStyle.ContentsType.CT_HeaderSection, label, QSize(), header
        )
        return super().sizeHint(option, index).expandedTo(QSize(0, section.height()))


class _GridTree(QTreeWidget):
    """A tree with the lines between its cells that Qt draws only for a table."""

    def drawRow(  # noqa: N802 - Qt API naming.
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        super().drawRow(painter, option, index)
        line = QColor(table_gridline())
        row = option.rect
        header = self.header()
        height = row.height()
        if self.selectionModel().isSelected(index):
            height -= 1  # A selected row has its own underline.
        else:
            width = min(header.length() - header.offset(), self.viewport().width())
            painter.fillRect(0, row.bottom(), width, 1, line)
        if self.isFirstColumnSpanned(index.row(), index.parent()):
            return
        # The focused cell has an outline of its own.
        focused = self.currentIndex() if self.hasFocus() else QModelIndex()
        for column in range(header.count()):
            if header.isSectionHidden(column) or index.siblingAtColumn(column) == focused:
                continue
            right = header.sectionViewportPosition(column) + header.sectionSize(column) - 1
            painter.fillRect(right, row.top(), 1, height, line)


def create_tree_table(
    headers: Sequence[str],
    *,
    accessible_name: str = "",
    corner_style: str = "square",
    editable: bool = False,
    parent: QWidget | None = None,
) -> QTreeWidget:
    """Build a table whose rows are grouped under others, looking as ``create_workflow_table``'s do.

    It has a table's striped rows, row height and lines between cells, and selects
    whole rows, several at once. ``accessible_name``, ``corner_style`` and
    ``editable`` are those of ``create_workflow_table``.
    """

    tree = _GridTree(parent)
    if accessible_name:
        tree.setAccessibleName(accessible_name)
    tree.setHeaderLabels(list(headers))
    tree.setItemDelegate(_TreeRowDelegate(tree))
    tree.setAlternatingRowColors(True)
    tree.setUniformRowHeights(True)
    tree.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    if not editable:
        tree.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    if corner_style == "tabbed":
        use_tabbed_table_corners(tree)
    else:
        use_square_top_table_corners(tree)
    return tree


def fit_table_height_to_rows(table: QTableWidget, *, minimum_rows: int, maximum_rows: int) -> None:
    """Size ``table`` to hold between ``minimum_rows`` and ``maximum_rows`` of its rows.

    With fewer rows than ``maximum_rows`` the table is no taller than its rows, so a
    table made with ``prefer_maximum_height`` leaves no empty band below them.
    """

    header_height = table.horizontalHeader().sizeHint().height()
    row_height = (
        table.rowHeight(0) if table.rowCount() else table.verticalHeader().defaultSectionSize()
    )
    chrome = header_height + 2 * table.frameWidth() + 6
    rows = max(1, table.rowCount())
    table.setMinimumHeight(chrome + min(rows, minimum_rows) * row_height)
    table.setMaximumHeight(chrome + min(rows, maximum_rows) * row_height)


def table_natural_width(table: QTableWidget, *, shortened: Mapping[int, int] | None = None) -> int:
    """Return the width that shows every column in full, without a horizontal scrollbar.

    It measures the contents, so it holds for a table that has not been shown yet and
    for a stretched column; a ``Fixed`` column counts at the width it was given. It
    reserves the vertical scrollbar whether or not the rows overflow today, because a
    shorter window must not then clip the last column. Columns managed by
    :func:`distribute_spare_column_width` or :func:`balance_table_columns` count at
    their base/content floor rather than their spare-expanded width. A column in ``shortened`` (column
    to width) counts at that width: a stretched column whose text elides below it.
    """

    header = table.horizontalHeader()
    shortened = shortened or {}
    distributor = _spare_width_distributor(table)
    width = sum(
        shortened[column]
        if column in shortened
        else distributor.column_floor(column)
        if distributor is not None and distributor.manages(column)
        else table.columnWidth(column)
        if header.sectionResizeMode(column) == QHeaderView.ResizeMode.Fixed
        else max(header.sectionSizeHint(column), table.sizeHintForColumn(column))
        for column in range(table.columnCount())
        if not table.isColumnHidden(column)
    )
    if not table.verticalHeader().isHidden():
        width += table.verticalHeader().sizeHint().width()
    return width + 2 * table.frameWidth() + table.verticalScrollBar().sizeHint().width()


#: The most width a column of text claims for its contents in a balanced table
#: (:func:`balance_table_columns`), at the designed text size: a longer cell is
#: shortened with ``…`` unless spare width reaches it, and its tooltip has it in full.
TEXT_COLUMN_MAXIMUM_FLOOR = 240


def _take_evenly(targets: dict[int, int], rooms: dict[int, int], amount: int) -> None:
    """Narrow the columns of ``rooms`` by ``amount`` in all, as evenly as their rooms allow."""

    # The columns with least to give go first, so the rest share what they
    # cannot cover.
    order = sorted(rooms, key=lambda column: (rooms[column], column))
    for position, column in enumerate(order):
        taken = min(rooms[column], -(-amount // (len(order) - position)))
        targets[column] -= taken
        amount -= taken


class _SpareColumnWidthDistributor(QObject):
    """Expands flex columns across spare viewport width without clipping.

    With ``flex_weights`` the named columns share the spare width by those
    weights. Without (a balanced table, :func:`balance_table_columns`) every
    column is managed: each is as wide as its contents, and the spare width is
    shared in proportion to them, the main column taking half.
    """

    def __init__(
        self,
        table: QTableWidget,
        flex_weights: dict[int, int] | None,
        *,
        main_column: int | None = None,
        extra_padding: int = 0,
        maximum_floors: Mapping[int, int] | None = None,
        cache_floors: bool = False,
    ) -> None:
        super().__init__(table)
        self._balanced = flex_weights is None
        self._flex_weights = dict(flex_weights or {})
        self._main_column = main_column
        self._extra_padding = max(0, int(extra_padding))
        self._maximum_floors = dict(maximum_floors or {})
        # With cache_floors, each measured column's content width (and whether
        # it holds cell widgets) until its data changes, rows come or go, or the
        # font or style changes.
        self._cache_floors = cache_floors
        self._measured: dict[int, tuple[int, bool]] = {}
        self._interactive_columns: set[int] = set()
        self._pending_initial_base: set[int] = set()
        self._original_modes: dict[int, QHeaderView.ResizeMode] = {}
        self._base_widths: dict[int, int] = {}
        self._user_resized: set[int] = set()
        self._applying = False
        self._pending = False
        self._pass = 0
        self._pending_after_drag = False
        self._connections: list[QMetaObject.Connection] = []

        header = table.horizontalHeader()
        self._header = header
        self._original_stretch_last = header.stretchLastSection()
        header.setStretchLastSection(False)
        min_section = header.minimumSectionSize()
        if self._balanced:
            # Every column can be dragged; a dragged width is kept (_user_resized).
            for column in range(table.columnCount()):
                self._original_modes[column] = header.sectionResizeMode(column)
                header.setSectionResizeMode(column, QHeaderView.ResizeMode.Interactive)
            table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
            # Measure every row, not a sample: a column is measured once per change.
            header.setResizeContentsPrecision(-1)
        for column in self._flex_weights:
            mode = header.sectionResizeMode(column)
            self._original_modes[column] = mode
            if mode == QHeaderView.ResizeMode.Interactive:
                self._interactive_columns.add(column)
                current_width = table.columnWidth(column)
                if table.isColumnHidden(column) or current_width <= 0:
                    self._pending_initial_base.add(column)
                    self._base_widths[column] = min_section
                else:
                    self._base_widths[column] = max(current_width, min_section)
            else:
                header.setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)

        model = table.model()
        if model is not None:
            self._connections.append(model.dataChanged.connect(self._on_data_changed))
            for signal in (
                model.rowsInserted,
                model.rowsRemoved,
                model.modelReset,
                model.columnsInserted,
                model.columnsRemoved,
                model.headerDataChanged,
            ):
                self._connections.append(signal.connect(self._on_model_changed))
        self._connections.append(header.sectionResized.connect(self._on_section_resized))

        table.viewport().installEventFilter(self)
        table.installEventFilter(self)
        header.viewport().installEventFilter(self)

        self._redistribute()

    def _table(self) -> QTableWidget | None:
        if not shiboken6.isValid(self):
            return None
        parent = self.parent()
        if not isinstance(parent, QTableWidget) or not shiboken6.isValid(parent):
            return None
        return parent

    def detach(self) -> None:
        table = self._table()
        if table is not None:
            table.removeEventFilter(self)
            viewport = table.viewport()
            if viewport is not None and shiboken6.isValid(viewport):
                viewport.removeEventFilter(self)
        if shiboken6.isValid(self._header):
            header_viewport = self._header.viewport()
            if header_viewport is not None and shiboken6.isValid(header_viewport):
                header_viewport.removeEventFilter(self)
        for connection in self._connections:
            QObject.disconnect(connection)
        self._connections.clear()
        self._pending = False
        self._pending_after_drag = False
        if table is not None and shiboken6.isValid(self._header):
            column_count = table.columnCount()
            self._header.setStretchLastSection(self._original_stretch_last)
            for column, mode in self._original_modes.items():
                if not (0 <= column < column_count):
                    continue
                self._header.setSectionResizeMode(column, mode)
                if (
                    column in self._interactive_columns
                    and column not in self._pending_initial_base
                    and not table.isColumnHidden(column)
                ):
                    table.setColumnWidth(column, self._base_widths[column])
        if shiboken6.isValid(self):
            self.setParent(None)
            self.deleteLater()

    def manages(self, column: int) -> bool:
        if self._balanced:
            table = self._table()
            return table is not None and 0 <= column < table.columnCount()
        return column in self._flex_weights

    def column_floor(self, column: int) -> int:
        table = self._table()
        if table is None or not (0 <= column < table.columnCount()):
            return 0
        header = table.horizontalHeader()
        if column in self._interactive_columns or (self._balanced and column in self._user_resized):
            return max(self._base_widths.get(column, 0), header.minimumSectionSize())
        content, holds_widgets = self._measure(table, column)
        cap = self._maximum_floors.get(column)
        if cap is None and self._balanced and not holds_widgets:
            cap = scaled_to_text(TEXT_COLUMN_MAXIMUM_FLOOR)
        if cap is not None:
            content = max(header.sectionSizeHint(column), min(content, cap))
        return max(content, header.minimumSectionSize()) + self._extra_padding

    def _content_width(self, table: QTableWidget, column: int) -> int:
        return self._measure(table, column)[0]

    def _measure(self, table: QTableWidget, column: int) -> tuple[int, bool]:
        """Return the width of the column's header and cells, and whether it holds widgets.

        Cell widgets count as contents. Measured once while cached.
        """

        if self._cache_floors and column in self._measured:
            return self._measured[column]
        header = table.horizontalHeader()
        widgets = (
            [table.cellWidget(row, column) for row in range(table.rowCount())]
            if self._balanced
            else []
        )
        holds_widgets = False
        for widget in widgets:
            if widget is not None:
                # Measure a new cell widget as it will be drawn, styled, so the
                # column is not sized again once it is shown.
                widget.ensurePolished()
                holds_widgets = True
        width = max(header.sectionSizeHint(column), table.sizeHintForColumn(column))
        if self._cache_floors:
            self._measured[column] = (width, holds_widgets)
        return width, holds_widgets

    def _on_data_changed(self, top_left: QModelIndex, bottom_right: QModelIndex, *_roles) -> None:
        for column in range(top_left.column(), bottom_right.column() + 1):
            self._measured.pop(column, None)
        self._schedule_redistribute()

    def _on_model_changed(self, *_args: object) -> None:
        self._measured.clear()
        self._schedule_redistribute()

    def _on_section_resized(self, logical_index: int, old_size: int, new_size: int) -> None:
        if self._applying:
            return
        table = self._table()
        if table is None:
            return
        header = table.horizontalHeader()
        if logical_index in self._pending_initial_base:
            if old_size == 0 and new_size > 0 and not table.isColumnHidden(logical_index):
                self._base_widths[logical_index] = max(new_size, header.minimumSectionSize())
                self._pending_initial_base.discard(logical_index)
            elif old_size > 0 and new_size == 0:
                self._base_widths[logical_index] = max(old_size, header.minimumSectionSize())
        elif (
            (self._balanced or logical_index in self._interactive_columns)
            and old_size > 0
            and new_size > 0
            and not table.isColumnHidden(logical_index)
        ):
            self._base_widths[logical_index] = max(new_size, header.minimumSectionSize())
            self._user_resized.add(logical_index)
            if QApplication.mouseButtons() & Qt.MouseButton.LeftButton:
                self._pending_after_drag = True
                return
        self._schedule_redistribute()

    def _schedule_redistribute(self, *, again: bool = False) -> None:
        """Size the columns once control returns to the event loop.

        ``again`` replaces a pass already scheduled with one that runs after the
        events posted since, such as the layout of a table just shown.
        """

        if self._pending_after_drag or not shiboken6.isValid(self):
            return
        if self._pending and not again:
            return
        self._pending = True
        self._pass += 1
        QTimer.singleShot(0, self, partial(self._run_scheduled, self._pass))

    def _run_scheduled(self, scheduled_pass: int) -> None:
        if scheduled_pass != self._pass:
            return
        self._pending = False
        self._redistribute()

    def _shares(self, table: QTableWidget, floors: Mapping[int, int], spare: int) -> dict[int, int]:
        """Return how much of the ``spare`` width each managed column ``floors`` names takes."""

        if self._balanced:
            # Columns of text share it; cell widgets and dragged columns keep their width.
            weights = {
                column: floor
                for column, floor in floors.items()
                if column not in self._user_resized and not self._measure(table, column)[1]
            }
        else:
            weights = {
                column: self._flex_weights[column]
                for column in self._flex_weights
                if column in floors and column not in self._user_resized
            }
        main = self._main_column if self._main_column in weights else None
        if spare <= 0 or not weights:
            return {}
        if main is None:
            # By weight; the integer remainder goes to the last column that grows.
            total = sum(weights.values())
            shares = {column: spare * weight // total for column, weight in weights.items()}
            shares[list(weights)[-1]] += spare - sum(shares.values())
            return shares
        # The main column takes half; the others share the other half by their
        # contents, each growing by at most half its contents; the rest is the main's.
        others = {column: weight for column, weight in weights.items() if column != main}
        total = sum(others.values())
        shares = {
            column: min(weight // 2, (spare // 2) * weight // total)
            for column, weight in others.items()
        }
        shares[main] = spare - sum(shares.values())
        return shares

    @staticmethod
    def _viewport_width(table: QTableWidget) -> int:
        """Return the viewport's width once the rows' vertical scroll bar has come or gone.

        Qt shows or hides that scroll bar after the rows change, so measuring the
        viewport then would size the columns twice, a scroll bar's width apart.
        """

        if not table.isVisible():
            return 0
        scroll_bar = table.verticalScrollBar()
        if table.verticalScrollBarPolicy() != Qt.ScrollBarPolicy.ScrollBarAsNeeded:
            return table.viewport().width()
        available = table.maximumViewportSize()
        if table.style().styleHint(QStyle.StyleHint.SH_ScrollBar_Transient, None, scroll_bar):
            return available.width()
        rows_overflow = table.verticalHeader().length() > available.height()
        return available.width() - (scroll_bar.sizeHint().width() if rows_overflow else 0)

    def _redistribute(self) -> None:
        if self._applying or self._pending_after_drag:
            return
        table = self._table()
        if table is None:
            return
        header = table.horizontalHeader()
        column_count = table.columnCount()
        min_section = header.minimumSectionSize()
        for column in list(self._pending_initial_base):
            if 0 <= column < column_count and not table.isColumnHidden(column):
                current_width = table.columnWidth(column)
                if current_width > 0:
                    self._base_widths[column] = max(current_width, min_section)
                    self._pending_initial_base.discard(column)
        floors: dict[int, int] = {}
        managed: dict[int, int] = {}
        for column in range(column_count):
            if table.isColumnHidden(column):
                continue
            if self.manages(column):
                floors[column] = managed[column] = self.column_floor(column)
            elif header.sectionResizeMode(column) == QHeaderView.ResizeMode.Fixed:
                floors[column] = table.columnWidth(column)
            else:
                floors[column] = self._content_width(table, column)
        if not managed:
            return

        total_floor = sum(floors.values())
        spare = max(0, self._viewport_width(table) - total_floor)

        targets = dict(managed)
        for column, share in self._shares(table, managed, spare).items():
            targets[column] += share
        if self._balanced:
            gapless = self._give_up_padding(
                table, targets, total_floor - self._viewport_width(table)
            )
            self._show_number_gaps(table, gapless)

        self._applying = True
        try:
            for column, target in targets.items():
                if table.columnWidth(column) != target:
                    table.setColumnWidth(column, target)
        finally:
            self._applying = False

    def _give_up_padding(
        self, table: QTableWidget, targets: dict[int, int], excess: int
    ) -> frozenset[int]:
        """Narrow columns of text into their padding when that saves a scroll bar.

        A column of text measures ``PADDED_CELL_HORIZONTAL_PADDING`` wider than its
        widest cell, so when the columns overflow the viewport by no more than that
        padding adds up to, the columns give it up evenly, and every text stays
        whole. When the padding is not enough, columns of numbers give up their
        trailing gap as well, cells and header. A larger overflow scrolls with
        every column whole. Returns the columns that gave up their gap.
        """

        if excess <= 0 or not isinstance(table.itemDelegate(), PaddedCellDelegate):
            return frozenset()
        header = table.horizontalHeader()
        slack: dict[int, int] = {}
        gaps: dict[int, int] = {}
        for column, target in targets.items():
            if column in self._user_resized or self._measure(table, column)[1]:
                continue
            room = min(PADDED_CELL_HORIZONTAL_PADDING, target - header.sectionSizeHint(column))
            if room > 0:
                slack[column] = room
            if isinstance(table.itemDelegateForColumn(column), _NumberCellDelegate):
                # Without its gap the label needs its width less the label's gap.
                label = header.sectionSizeHint(column)
                if isinstance(header, WorkflowTableHeader) and header.right_aligned(column):
                    label -= header.fontMetrics().horizontalAdvance(NUMBER_TRAILING_GAP)
                gap = min(
                    table.fontMetrics().horizontalAdvance(NUMBER_TRAILING_GAP),
                    target - max(room, 0) - label,
                )
                if gap > 0:
                    gaps[column] = gap
        if sum(slack.values()) >= excess:
            _take_evenly(targets, slack, excess)
            return frozenset()
        if sum(slack.values()) + sum(gaps.values()) < excess:
            return frozenset()
        for column, room in slack.items():
            targets[column] -= room
        _take_evenly(targets, gaps, excess - sum(slack.values()))
        return frozenset(gaps)

    @staticmethod
    def _show_number_gaps(table: QTableWidget, gapless: frozenset[int]) -> None:
        """Show a number's trailing gap in every column but those that gave it up."""

        changed = False
        for column in range(table.columnCount()):
            delegate = table.itemDelegateForColumn(column)
            if isinstance(delegate, _NumberCellDelegate):
                given_up = column in gapless
                changed |= delegate.gap_given_up != given_up
                delegate.gap_given_up = given_up
        header = table.horizontalHeader()
        if isinstance(header, WorkflowTableHeader) and header.gapless != gapless:
            header.gapless = gapless
            changed = True
        if changed:
            table.viewport().update()
            header.viewport().update()

    def _show_elided_text(self, table: QTableWidget, event: QEvent) -> bool:
        """Show a cell's full text as its tooltip when it is shortened and has none of its own."""

        index = table.indexAt(event.pos())
        if not index.isValid() or index.data(Qt.ItemDataRole.ToolTipRole):
            return False
        text = index.data(Qt.ItemDataRole.DisplayRole)
        rect = table.visualRect(index)
        needed = table.sizeHintForIndex(index).width()
        if isinstance(table.itemDelegate(), PaddedCellDelegate):
            needed -= PADDED_CELL_HORIZONTAL_PADDING
        delegate = table.itemDelegateForIndex(index)
        if isinstance(delegate, _NumberCellDelegate) and delegate.gap_given_up:
            needed -= table.fontMetrics().horizontalAdvance(NUMBER_TRAILING_GAP)
        if not text or needed <= rect.width():
            return False
        QToolTip.showText(event.globalPos(), str(text), table.viewport(), rect)
        return True

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API.
        table = self._table()
        if table is None:
            return False
        kind = event.type()
        if watched is table.viewport():
            if kind == QEvent.Type.Resize:
                # A cached table changing rows (a scroll bar coming or going)
                # waits for the pass already scheduled, so it measures once.
                if not (self._cache_floors and self._pending):
                    self._redistribute()
            elif kind == QEvent.Type.Show:
                # A balanced table waits for one pass after the layout has
                # given the newly shown table its size.
                if not self._balanced:
                    self._redistribute()
                self._schedule_redistribute(again=self._balanced)
            elif kind == QEvent.Type.LayoutRequest and self._balanced:
                # A cell widget's size changed: measure the widget columns again.
                for column in [
                    column for column, (_w, widgets) in self._measured.items() if widgets
                ]:
                    del self._measured[column]
                self._schedule_redistribute()
            elif kind == QEvent.Type.ToolTip and self._balanced:
                return self._show_elided_text(table, event)
        elif watched is table:
            if kind in (QEvent.Type.StyleChange, QEvent.Type.FontChange):
                self._measured.clear()
                self._schedule_redistribute()
        elif shiboken6.isValid(self._header) and watched is self._header.viewport():
            if self._pending_after_drag and kind in (
                QEvent.Type.MouseButtonRelease,
                QEvent.Type.UngrabMouse,
            ):
                self._pending_after_drag = False
                self._schedule_redistribute()
        return False


def _spare_width_distributor(table: QTableWidget) -> _SpareColumnWidthDistributor | None:
    return table.findChild(
        _SpareColumnWidthDistributor,
        options=Qt.FindChildOption.FindDirectChildrenOnly,
    )


def distribute_spare_column_width(
    table: QTableWidget,
    flex_columns: Mapping[int, int] | Sequence[int],
    *,
    extra_padding: int = 0,
    maximum_floors: Mapping[int, int] | None = None,
    cache_floors: bool = False,
) -> None:
    """Expand ``flex_columns`` across spare viewport width while enforcing content floors.

    ``flex_columns`` maps column indexes to positive integer weights, or lists
    column indexes that share spare width equally. Non-flex columns keep their
    resize modes (typically ``ResizeToContents`` or ``Fixed``). Flex columns
    already in ``Interactive`` mode remain user-draggable, keeping their
    starting width (or a user-dragged width) as their floor; other flex columns
    switch to ``Fixed`` with a dynamic floor equal to their natural content
    width. Passing an empty ``flex_columns`` detaches any active distributor and
    restores the columns' original resize modes and base widths.

    When the viewport is wider than the sum of every visible column's floor,
    spare pixels are distributed proportionally across non-user-resized visible
    flex columns (integer remainder to the last) so the rightmost column sits
    flush with the viewport edge. When the viewport is narrower than the total
    floor, every flex column returns to its floor and Qt's horizontal scrollbar
    takes over without clipping cell text.

    ``maximum_floors`` maps flex columns to the most width their contents may
    claim as a floor: a longer cell is shortened with ``…`` unless spare width
    reaches it. With ``cache_floors`` each column is measured once and again
    only when its data changes, rows come or go, or the table's font or style
    changes, so a table whose cells change often (a ticking clock, say) is not
    re-measured over every row on each change; a cell whose size changes
    without a change of data, such as a resized cell widget, is not seen.
    """

    if isinstance(flex_columns, Mapping):
        weights = {int(column): int(weight) for column, weight in flex_columns.items()}
    else:
        weights = {int(column): 1 for column in flex_columns}

    column_count = table.columnCount()
    for column, weight in weights.items():
        if not (0 <= column < column_count):
            raise ValueError(
                f"flex column index {column} is out of range for table with {column_count} columns"
            )
        if weight <= 0:
            raise ValueError(
                f"flex column weight for column {column} must be positive, got {weight}"
            )

    for column in maximum_floors or {}:
        if column not in weights:
            raise ValueError(f"maximum floor for column {column}, which is not a flex column")

    existing = _spare_width_distributor(table)
    if existing is not None:
        existing.detach()
    if not weights:
        return

    _SpareColumnWidthDistributor(
        table,
        weights,
        extra_padding=extra_padding,
        maximum_floors=maximum_floors,
        cache_floors=cache_floors,
    )


def align_number_columns(table: QTableWidget, columns: Sequence[int]) -> None:
    """Right-align the cells and headers of ``columns``, which hold numbers.

    A column of single numbers (an energy, a count, a runtime) is right-aligned so
    its digits line up, as is a number typed beside such columns and its editor;
    labels, IDs, grids such as ``4×4×4`` and vectors stay left-aligned. Only how the
    cells are drawn changes: their text, and so sorting, copying and exporting, stay
    as they are.
    """

    column_count = table.columnCount()
    for column in columns:
        if not (0 <= column < column_count):
            raise ValueError(
                f"column index {column} is out of range for table with {column_count} columns"
            )
        table.setItemDelegateForColumn(column, _NumberCellDelegate(table))
        header_item = table.horizontalHeaderItem(column)
        if header_item is not None:
            header_item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )


def balance_table_columns(
    table: QTableWidget,
    *,
    main_column: int | None = None,
    number_columns: Sequence[int] = (),
) -> None:
    """Size ``table``'s columns by the app's one rule for tables (``docs/architecture.rst``).

    Every column is at least as wide as its contents, cell widgets included,
    while the viewport has room; a column of text claims at most
    ``TEXT_COLUMN_MAXIMUM_FLOOR`` (at the designed text size) and a longer cell
    is shortened with ``…``, its full text in the tooltip. The spare width is
    shared by the columns of text in proportion to their contents, so short
    values stay near their contents; ``main_column`` takes as much as the rest
    together. Columns of cell widgets stay at their contents. A table narrower
    than its contents scrolls sideways by pixels. The user can drag any column,
    and a dragged width is kept. Columns are measured once and again only when
    their cells change.

    ``number_columns`` hold numbers, right-aligned by :func:`align_number_columns`.
    Call it once the table has its columns and header.
    """

    if main_column is not None and not (0 <= main_column < table.columnCount()):
        raise ValueError(
            f"column index {main_column} is out of range for table with "
            f"{table.columnCount()} columns"
        )
    align_number_columns(table, number_columns)
    existing = _spare_width_distributor(table)
    if existing is not None:
        existing.detach()
    _SpareColumnWidthDistributor(table, None, main_column=main_column, cache_floors=True)


def blank_row_name(row: int) -> str:
    """Return the 1-based placeholder name for a row with no label (``row N``)."""

    return f"row {int(row) + 1}"


def row_display_name(label: str, row: int, *, quoted: bool = False) -> str:
    """Return ``label`` (in single quotes when ``quoted``), or ``row N`` when blank.

    A label containing only whitespace counts as blank; non-blank labels keep
    their exact spacing when quoted, while unquoted control names strip outer
    whitespace. The ``row N`` placeholder is never quoted.
    """

    cleaned = label.strip()
    if not cleaned:
        return blank_row_name(row)
    return f"'{label}'" if quoted else cleaned


def name_row_control(
    control: QWidget | None,
    action: str,
    row_label: str,
    *,
    row: int | None = None,
) -> None:
    """Name a control in a table row ``"<action> <row label>"`` for screen readers.

    Every row has its own Remove, Configure and similar controls, so the name
    says which row each one acts on (``Remove mu1``, ``Supercell for mu1``).
    When ``row_label`` is blank and ``row`` (0-based) is given, the row is
    named ``row N`` (1-based: ``Remove row 2``). Call it again when the row's
    label or position changes.
    """

    if control is not None:
        target = row_display_name(row_label, row) if row is not None else row_label.strip()
        name = " ".join(part for part in (action, target) if part)
        if control.accessibleName() != name:
            control.setAccessibleName(name)


def set_workflow_table_item(table: QTableWidget, row: int, column: int, text: str) -> None:
    item = table.item(row, column)
    if item is None:
        item = QTableWidgetItem(text)
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        table.setItem(row, column, item)
        return
    item.setText(text)


def fill_workflow_table(table: QTableWidget, rows: Sequence[Sequence[str]]) -> None:
    """Replace ``table``'s rows with ``rows`` of display text, one tuple per row."""

    table.setRowCount(len(rows))
    for row_index, values in enumerate(rows):
        for column, value in enumerate(values):
            set_workflow_table_item(table, row_index, column, value)
    table.resizeRowsToContents()


def set_header_tooltips(table: QTableWidget, tooltips: dict[str, str]) -> None:
    """Give each header whose label ``tooltips`` names that tooltip."""

    for column in range(table.columnCount()):
        item = table.horizontalHeaderItem(column)
        if item is not None and item.text() in tooltips:
            item.setToolTip(tooltips[item.text()])


def workflow_row_status_text(table: QTableWidget, row: int, column: int) -> str:
    """Return the normalized status string a workflow table row is displaying.

    Menu gates compare against lowercased status values, so the cell text is
    stripped and lowercased here rather than at each call site.
    """

    item = table.item(row, column)
    if item is None:
        return ""
    return item.text().strip().lower()


def reapply_status_column_colors(table: QTableWidget, status_column: int) -> None:
    """Re-apply ``status_brush`` to every populated cell in ``status_column``."""

    with QSignalBlocker(table):
        for row in range(table.rowCount()):
            item = table.item(row, status_column)
            if item is not None:
                item.setForeground(status_brush(item.text()))


def partial_count_suffix(eligible: int, selected: int) -> str:
    """Return the " (2 of 5)" suffix a menu entry carries for a mixed selection.

    Empty when the action applies to every selected row or to none, so the
    count appears only when it tells the user something: that the entry will
    act on some of what is highlighted and skip the rest.
    """

    return f" ({eligible} of {selected})" if 0 < eligible < selected else ""


@dataclass(frozen=True)
class RowMenuAction:
    """One entry of a workflow table's row menu (see :func:`bind_row_context_menu`).

    The shared core comes from :func:`standard_row_actions`; a table adds its
    own entries (for example "Continue relaxation…" on the two relaxation
    tables) after it.

    ``is_enabled``/``trigger`` both receive the resolved key list: one entry
    per selected row that yielded a non-``None`` key from ``key_for_row``, in
    row order. An action that (like Continue relaxation) only ever makes sense
    for one row at a time should start its ``is_enabled`` with a
    ``len(keys) == 1`` check rather than assume the caller enforces single
    selection.
    """

    text: str
    is_enabled: Callable[[Sequence[object]], bool]
    trigger: Callable[[Sequence[object]], None]
    #: Pass the selected table row indexes to ``is_enabled``/``trigger`` instead
    #: of submission keys. The standard actions built by
    #: :func:`standard_row_actions` use this, since configuring or removing a
    #: row has to work for a row that has no key yet.
    on_rows: bool = False
    #: Draw a separator above this action, to set table-specific actions apart
    #: from the shared core.
    separator_before: bool = False
    #: For an ``on_rows`` action: whether the action applies to a given row.
    #: When set, the action is offered for a mixed selection as long as one
    #: row qualifies, receives only the qualifying rows, and shows how many
    #: ("Cancel (2 of 5)"). ``is_enabled`` is then asked about those rows.
    applies_to_row: Callable[[int], bool] | None = None
    #: Tooltip for the action, from the same keys ``is_enabled`` gets; used to
    #: say why a disabled action does not apply. An ``on_rows`` action's gets
    #: every selected row, ``applies_to_row`` or not, so it can say why none
    #: applies. An empty string sets none.
    tooltip_for: Callable[[Sequence[object]], str] | None = None
    #: Show the action as a submenu of these actions instead of a single entry.
    #: ``is_enabled`` and ``tooltip_for`` then apply to the submenu entry, each
    #: child is added with the same keys, and ``trigger`` is never called.
    submenu: tuple[RowMenuAction, ...] = ()


#: Shared menu texts, so every job table names the same action identically.
RUN_LOCAL_ACTION_TEXT = "Run local"
RUN_CLUSTER_ACTION_TEXT = "Run on cluster"
CANCEL_ACTION_TEXT = "Cancel"
#: The safe answer of a prompt that confirms cancelling jobs. It is not
#: "Cancel", the action's own word, and holds whether the jobs are queued,
#: running or anywhere between.
DONT_CANCEL_TEXT = "Don't cancel"
INSPECT_FAILURE_ACTION_TEXT = "Inspect failure"
CONFIGURE_ACTION_TEXT = "Configure…"
REMOVE_ACTION_TEXT = "Remove"
EXPORT_RELAXED_STRUCTURE_ACTION_TEXT = "Export relaxed structure"

#: The status words of an active job; ``active`` is one whose activity is not known.
_ACTIVE_ROW_STATUSES = frozenset({"active", "submitting", "queued", "running", "retrieving"})
_INSPECTABLE_ROW_STATUSES = frozenset({"failed", "stopped"})

#: Why the run buttons are disabled on a table with no rows.
NO_ROWS_TO_RUN_TOOLTIP = "There are no rows to run."
#: The order a run reason names the statuses that cannot run in; others follow.
_BLOCKED_STATUS_ORDER = ("submitting", "queued", "running", "retrieving", "active", "completed")


def confirm_cancel_calculations(parent: QWidget | None, count: int) -> bool:
    """Ask before cancelling ``count`` rows' calculations, as a row menu's Cancel does."""

    phrase = plural(count, "calculation", "calculations")
    return confirm_destructive(
        parent,
        "Cancel calculations",
        f"Cancel {phrase}?",
        "",
        f"Cancel {phrase}",
        DONT_CANCEL_TEXT,
    )


def row_status_can_run(status: str) -> bool:
    """Whether the row menu offers Run for a row with ``status``.

    Run follows the submit filter, which accepts rows whose job ended: the
    submit cycle runs the job again.
    """

    return not status or status in READY_WORKFLOW_ROW_STATUSES


def row_status_can_cancel(status: str) -> bool:
    """Whether the row menu offers Cancel for a row with ``status``: its job is active."""

    return status in _ACTIVE_ROW_STATUSES


def row_status_can_inspect(status: str) -> bool:
    """Whether the row menu offers Inspect failure for a row with ``status``."""

    return status in _INSPECTABLE_ROW_STATUSES


_status_can_run = row_status_can_run


def run_blocked_reason_for_rows(
    rows: Sequence[int],
    *,
    status_for_row: Callable[[int], str],
    page_reason: Callable[[Sequence[int]], str] | None = None,
    selected: bool = True,
    noun: str = "row",
) -> str:
    """Return why none of ``rows`` can run, or an empty string when one can.

    The one run rule of a job table: its run buttons and its row menu's Run
    entries are disabled while this is not empty, with it as their tooltip. A
    row can run when its status is blank or one the submit filter accepts
    (:data:`~mufinder.app.workflow_submission.READY_WORKFLOW_ROW_STATUSES`).
    When none can, the reason names the statuses that stop them, as the rows
    show them ("Every selected row is running or completed."). Otherwise
    ``page_reason``, the
    page's own rule, is given the rows that can and returns why none of them
    can run after all, or an empty string; the sweep tables use it for blank,
    invalid and repeated values.

    ``selected`` says whether ``rows`` are the selection, which the reason
    names, or every row of the table (the run buttons with nothing selected).
    ``noun`` is what the reason calls a row (the Job Dashboard's are jobs).
    No rows at all give :data:`NO_ROWS_TO_RUN_TOOLTIP`.
    """

    if not rows:
        return NO_ROWS_TO_RUN_TOOLTIP
    statuses = [status_for_row(row) for row in rows]
    ready = [row for row, status in zip(rows, statuses, strict=True) if _status_can_run(status)]
    if ready:
        return page_reason(ready) if page_reason is not None else ""
    order = {word: index for index, word in enumerate(_BLOCKED_STATUS_ORDER)}
    ordered = sorted(dict.fromkeys(statuses), key=lambda word: order.get(word, len(order)))
    listed = ordered[0] if len(ordered) == 1 else f"{', '.join(ordered[:-1])} or {ordered[-1]}"
    if not selected:
        subject = f"Every {noun}"
    elif len(rows) == 1:
        subject = f"The selected {noun}"
    else:
        subject = f"Every selected {noun}"
    return f"{subject} is {listed}."


def standard_row_actions(
    *,
    status_for_row: Callable[[int], str],
    run_local: Callable[[Sequence[int]], None] | None = None,
    run_cluster: Callable[[Sequence[int]], None] | None = None,
    cancel: Callable[[Sequence[int]], None] | None = None,
    inspect: Callable[[Sequence[int]], None] | None = None,
    configure: Callable[[Sequence[int]], None] | None = None,
    remove: Callable[[Sequence[int]], None] | None = None,
    confirm_parent: QWidget | None = None,
    run_blocked_reason: Callable[[Sequence[int]], str] | None = None,
    configurable_row: Callable[[int], bool] | None = None,
    not_configurable_reason: str | Callable[[Sequence[int]], str] = "",
) -> tuple[RowMenuAction, ...]:
    """Build the shared core of a job table's row menu.

    Returns the actions for :func:`bind_row_context_menu`, giving every table
    the same order: Run Local, Run on Cluster, Cancel, Inspect Failure,
    Configure..., Remove. A table omits an action by leaving its callback
    ``None``. Callbacks receive the selected table rows.

    Run, Cancel and Inspect are offered when at least one selected row is in a
    state the action applies to. They receive only those rows, and for a mixed
    selection the entry says how many ("Cancel (2 of 5)"). Configure and Remove
    apply to every selected row, unless ``configurable_row`` says which rows
    Configure applies to; it is then offered as Cancel is, and disabled with
    ``not_configurable_reason`` as tooltip when no row qualifies. Cancel asks for confirmation first (it needs
    ``confirm_parent``); Remove is expected to confirm in the table's own
    removal path, which already knows what each row has at stake.

    The run callbacks of the workflow tables act on the table selection rather
    than on the rows they are handed; that is equivalent, because the
    submission step drops rows that are not ready and reports how many.

    Both Run entries follow :func:`run_blocked_reason_for_rows`: disabled, with
    the reason as tooltip, when no selected row can run. ``run_blocked_reason``
    is the page's own rule, its ``page_reason``: given the rows Run would act
    on, it returns why none of them can run, or an empty string when one can.
    It judges those rows only: an enabled entry's callback can still refuse,
    as the sweep tables' run buttons do when another row of the table is
    invalid or a repeat.
    """

    def _status_is(predicate: Callable[[str], bool]) -> Callable[[int], bool]:
        return lambda row: predicate(status_for_row(row))

    def _confirmed_cancel(rows: Sequence[object]) -> None:
        if confirm_parent is not None and not confirm_cancel_calculations(
            confirm_parent, len(rows)
        ):
            return
        assert cancel is not None
        cancel([int(row) for row in rows])

    def _rows(callback: Callable[[Sequence[int]], None]) -> Callable[[Sequence[object]], None]:
        return lambda rows: callback([int(row) for row in rows])

    is_ready = _status_is(_status_can_run)

    def _can_run(rows: Sequence[object]) -> bool:
        if not rows:
            return False
        return run_blocked_reason is None or not run_blocked_reason([int(row) for row in rows])

    def run_tooltip(rows: Sequence[object]) -> str:
        return run_blocked_reason_for_rows(
            [int(row) for row in rows],
            status_for_row=status_for_row,
            page_reason=run_blocked_reason,
        )

    actions: list[RowMenuAction] = []
    for text, callback in (
        (RUN_LOCAL_ACTION_TEXT, run_local),
        (RUN_CLUSTER_ACTION_TEXT, run_cluster),
    ):
        if callback is not None:
            actions.append(
                RowMenuAction(
                    text,
                    _can_run,
                    _rows(callback),
                    on_rows=True,
                    applies_to_row=is_ready,
                    tooltip_for=run_tooltip,
                )
            )
    if cancel is not None:
        actions.append(
            RowMenuAction(
                CANCEL_ACTION_TEXT,
                bool,
                _confirmed_cancel,
                on_rows=True,
                applies_to_row=_status_is(row_status_can_cancel),
            )
        )
    if inspect is not None:
        actions.append(
            RowMenuAction(
                INSPECT_FAILURE_ACTION_TEXT,
                bool,
                _rows(inspect),
                on_rows=True,
                applies_to_row=_status_is(row_status_can_inspect),
            )
        )

    if configure is not None:
        actions.append(
            RowMenuAction(
                CONFIGURE_ACTION_TEXT,
                bool,
                _rows(configure),
                on_rows=True,
                applies_to_row=configurable_row,
                tooltip_for=(
                    None
                    if configurable_row is None
                    else lambda rows: (
                        ""
                        if any(configurable_row(int(row)) for row in rows)
                        else (
                            not_configurable_reason([int(row) for row in rows])
                            if callable(not_configurable_reason)
                            else not_configurable_reason
                        )
                    )
                ),
            )
        )
    if remove is not None:
        actions.append(RowMenuAction(REMOVE_ACTION_TEXT, bool, _rows(remove), on_rows=True))
    return tuple(actions)


def add_row_menu_action(
    menu: QMenu,
    *,
    keys: Sequence[object],
    action: RowMenuAction,
    rows: Sequence[int] = (),
) -> QAction:
    """Append one :class:`RowMenuAction` to ``menu``, gated on ``keys`` (or ``rows``)."""

    text = action.text
    # Submenu entries resolve their own keys or rows from the originals.
    child_keys = keys
    tooltip_keys = keys
    if action.on_rows:
        keys = tooltip_keys = list(rows)
        if action.applies_to_row is not None:
            keys = [row for row in rows if action.applies_to_row(row)]
    enabled = action.is_enabled(keys)
    if action.on_rows and action.applies_to_row is not None and enabled:
        # A greyed-out entry acts on no row, so it carries no count.
        text += partial_count_suffix(len(keys), len(rows))
    if action.separator_before:
        menu.addSeparator()
    if action.submenu:
        submenu = menu.addMenu(text)
        qt_action = submenu.menuAction()
        for child in action.submenu:
            add_row_menu_action(submenu, keys=child_keys, action=child, rows=rows)
    else:
        qt_action = menu.addAction(text)
        action_name = action_label_from_text(action.text)
        parent_widget = menu.parentWidget() if hasattr(menu, "parentWidget") else None
        qt_action.triggered.connect(
            lambda _checked=False, selected=list(keys), trigger=action.trigger, name=action_name, parent=parent_widget: (
                run_guarded_action(name, trigger, selected, parent=parent)
            )
        )
    qt_action.setEnabled(enabled)
    if action.tooltip_for is not None and (tooltip := action.tooltip_for(tooltip_keys)):
        qt_action.setToolTip(tooltip)
        menu.setToolTipsVisible(True)
    return qt_action


def open_row_context_menu(
    table: QTableWidget,
    position,
    *,
    key_for_row: Callable[[int], object | None],
    actions: Sequence[RowMenuAction],
) -> QMenu | None:
    """Open a row menu of ``actions`` on the workflow row under ``position``.

    Right-clicking a row outside the current selection selects that row alone
    first, so the menu always describes what the user is pointing at. A row whose
    ``key_for_row`` returns ``None`` (a half-built or unlabeled row)
    contributes no key; actions that act on rows (``on_rows``) still see it.

    Returns the menu (for tests) or ``None`` when the click missed every row.
    """

    row = table.rowAt(position.y())
    if row < 0:
        return None

    selected_rows = selected_table_rows(table)
    if row not in selected_rows:
        select_only_row(table, row, max(table.currentColumn(), 0))
        selected_rows = (row,)

    keys = [key for row_index in selected_rows if (key := key_for_row(row_index)) is not None]

    menu = QMenu(table)
    for action in actions:
        add_row_menu_action(menu, keys=keys, action=action, rows=selected_rows)
    menu.exec(table.viewport().mapToGlobal(position))
    # An action may have taken the table, and its menu, with it.
    if shiboken6.isValid(menu):
        menu.deleteLater()
    return menu


def bind_row_context_menu(
    table: QTableWidget,
    *,
    key_for_row: Callable[[int], object | None],
    actions: Sequence[RowMenuAction],
) -> QMetaObject.Connection:
    """Install :func:`open_row_context_menu` with ``actions`` as ``table``'s row menu.

    The menu opens on a right-click and, through :class:`KeyboardRowMenu`, on
    the Menu key and Shift+F10 at the current row. Returns the menu's
    connection, which ``QObject.disconnect`` takes to remove the menu again.
    """

    table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
    KeyboardRowMenu.install(table)
    return table.customContextMenuRequested.connect(
        lambda position: open_row_context_menu(
            table, position, key_for_row=key_for_row, actions=actions
        )
    )


def select_only_row(table: QAbstractItemView, row: int, column: int = 0) -> None:
    """Make ``row`` the whole selection and the current row, at ``column``.

    Not ``selectRow``: that extends the selection while Shift is held, as it is
    for Shift+F10.
    """

    table.selectionModel().setCurrentIndex(
        table.model().index(row, column),
        QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows,
    )


def asks_for_context_menu(event: QEvent) -> bool:
    """Return whether ``event`` is the keyboard asking for a context menu.

    That is the Menu key or Shift+F10, or a context-menu event the platform
    raised from the keyboard. One key can arrive both ways;
    :data:`KEYBOARD_MENU_ECHO` tells the second from a new request.
    """

    if event.type() == QEvent.Type.ContextMenu:
        return event.reason() == QContextMenuEvent.Reason.Keyboard
    if event.type() != QEvent.Type.KeyPress:
        return False
    return _is_menu_key_press(event) or (
        event.key() == Qt.Key.Key_F10
        and _plain_modifiers(event) == Qt.KeyboardModifier.ShiftModifier
    )


def _plain_modifiers(event: QEvent) -> Qt.KeyboardModifier:
    return event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier


def _is_menu_key_press(event: QEvent) -> bool:
    return (
        event.type() == QEvent.Type.KeyPress
        and event.key() == Qt.Key.Key_Menu
        and _plain_modifiers(event) == Qt.KeyboardModifier.NoModifier
    )


#: How long after a keyboard-opened menu closes the other half of its key
#: may still arrive and be taken for that key.
KEYBOARD_MENU_ECHO_SECONDS = 0.3


class KeyboardMenuEcho:
    """One key opens one menu, on every job table and the Job Dashboard.

    A key can ask for a context menu twice, as a key press and as a keyboard
    context-menu event. On X11, Qt raises the Menu key's event before its
    press, and the press can arrive only once the menu the event opened has
    closed, wherever focus then is; a keypress-only platform sends the press
    alone, and a platform may raise the event after a press it saw handled.

    So, app-wide (:data:`KEYBOARD_MENU_ECHO`): while a keyboard-opened menu is
    open, every further request is ignored. After it closes, the other half of
    the key that opened it (a Menu key press after a context-menu event, a
    keyboard context-menu event after a key press) is that key's echo, if it
    comes within :data:`KEYBOARD_MENU_ECHO_SECONDS` and before any other key
    press. Owners call :meth:`is_echo` before acting on an event, and open
    their menu through :meth:`open_menu`.
    """

    def __init__(self) -> None:
        self.forget()

    def forget(self) -> None:
        """Forget the last menu, as if none had been opened."""

        self._open = False
        self._answered: QEvent.Type | None = None
        self._closed_at = 0.0

    def is_echo(self, event: QEvent) -> bool:
        """Return whether ``event`` is to be ignored as part of a key already answered."""

        kind = event.type()
        if kind == QEvent.Type.ContextMenu:
            if event.reason() != QContextMenuEvent.Reason.Keyboard:
                return False
        elif kind != QEvent.Type.KeyPress:
            return False
        if self._open:
            return asks_for_context_menu(event)
        answered, self._answered = self._answered, None
        if answered is None or monotonic() - self._closed_at > KEYBOARD_MENU_ECHO_SECONDS:
            return False
        if kind == QEvent.Type.KeyPress:
            # Any modifier: a context-menu event does not say which were held.
            return answered == QEvent.Type.ContextMenu and event.key() == Qt.Key.Key_Menu
        return answered == QEvent.Type.KeyPress

    def open_menu(self, event: QEvent, open_menu: Callable[[], bool]) -> bool:
        """Run ``open_menu`` for ``event``, which says whether it opened a menu."""

        kind = event.type()
        self._open = True
        try:
            opened = open_menu()
        finally:
            self._open = False
        if opened:
            self._answered = kind
            self._closed_at = monotonic()
        return opened


#: The one :class:`KeyboardMenuEcho` of the application.
KEYBOARD_MENU_ECHO = KeyboardMenuEcho()


#: Cell editors with a context menu of their own, which keep the Menu key.
_TEXT_INPUTS = (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit)


class KeyboardRowMenu(QObject):
    """Opens a table's row menu from the keyboard, at the current row.

    The Menu key and Shift+F10, pressed on the focused table or on a row
    control in it, and a keyboard context-menu event that reaches the table,
    ask for the table's custom context menu (``customContextMenuRequested``).
    The menu is about the row of the focused row control, else the current
    row, else the first selected row (hidden rows skipped). A text field in a
    cell keeps the Menu key for its own menu.

    One key opens one menu: a request raised while a keyboard menu is open
    and the second half of a key (see :class:`KeyboardMenuEcho`) are consumed
    and ignored. A keyboard context-menu event is always consumed, so Qt never
    opens a menu at the event's own position, even when no menu opens: when
    nothing is connected to the request or there is no row to open the menu
    on. A key press that opens nothing goes on. :meth:`remove` takes the
    keyboard menu off the table again, as :meth:`JobTableWiring.unwire` does.
    """

    OBJECT_NAME = "keyboardRowMenu"

    @classmethod
    def install(cls, table: QTableWidget) -> KeyboardRowMenu:
        """Give ``table`` its keyboard row menu, once however often it is asked."""

        existing = table.findChild(
            QObject, cls.OBJECT_NAME, Qt.FindChildOption.FindDirectChildrenOnly
        )
        if isinstance(existing, KeyboardRowMenu):
            return existing
        return cls(table)

    @classmethod
    def remove(cls, table: QTableWidget) -> None:
        """Take ``table``'s keyboard row menu off it, if it has one."""

        existing = table.findChild(
            QObject, cls.OBJECT_NAME, Qt.FindChildOption.FindDirectChildrenOnly
        )
        if isinstance(existing, KeyboardRowMenu):
            table.removeEventFilter(existing)
            existing._viewport.removeEventFilter(existing)
            existing.setParent(None)
            existing.deleteLater()

    def __init__(self, table: QTableWidget) -> None:
        super().__init__(table)
        self.setObjectName(self.OBJECT_NAME)
        self._table = table
        # Cell controls are the viewport's children: their unhandled
        # context-menu events reach the viewport, not the table.
        self._viewport = table.viewport()
        table.installEventFilter(self)
        self._viewport.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API naming.
        # The event first: while the table is torn down, its parts are gone.
        if event.type() not in (QEvent.Type.KeyPress, QEvent.Type.ContextMenu):
            return False
        table = self._table
        if watched is not table and watched is not self._viewport:
            return False
        if table.contextMenuPolicy() != Qt.ContextMenuPolicy.CustomContextMenu:
            return False
        if KEYBOARD_MENU_ECHO.is_echo(event):
            return True
        if not asks_for_context_menu(event):
            return False
        key_press = event.type() == QEvent.Type.KeyPress
        if _is_menu_key_press(event) and isinstance(QApplication.focusWidget(), _TEXT_INPUTS):
            return False
        # The menu may take the table, and this object, with it.
        opened = KEYBOARD_MENU_ECHO.open_menu(event, self._request_menu)
        return opened or not key_press

    def _request_menu(self) -> bool:
        """Ask for the menu at the row it is about; False when there is none."""

        table = self._table
        if table.receivers(SIGNAL("customContextMenuRequested(QPoint)")) == 0:
            return False
        shown = [
            row
            for row in (
                self._focused_cell_row(),
                table.currentRow(),
                *selected_table_rows(table),
            )
            if row >= 0 and not table.isRowHidden(row)
        ]
        if not shown:
            return False
        row = shown[0]
        column = table.currentColumn()
        if column < 0 or table.isColumnHidden(column):
            column = next((c for c in range(table.columnCount()) if not table.isColumnHidden(c)), 0)
        table.scrollTo(table.model().index(row, column))
        position = QPoint(
            max(table.columnViewportPosition(column), 0),
            table.rowViewportPosition(row) + table.rowHeight(row) // 2,
        )
        table.customContextMenuRequested.emit(position)
        return True

    def _focused_cell_row(self) -> int:
        """The row of the cell control that has focus, or -1."""

        table = self._table
        focus = QApplication.focusWidget()
        viewport = self._viewport
        if focus is None or focus is table or not viewport.isAncestorOf(focus):
            return -1
        return table.rowAt(focus.mapTo(viewport, focus.rect().center()).y())


def selected_table_asset_id(table: QTableWidget, id_column: int) -> UUID | None:
    """Read the selected asset's UUID, or return None for no row or an invalid ID."""

    selected = table.selectedItems()
    if not selected:
        return None
    item = table.item(selected[0].row(), id_column)
    if item is None:
        return None
    try:
        return UUID(item.text())
    except ValueError:
        return None


def restore_asset_selection(table: QTableWidget, id_column: int, asset_id: UUID | None) -> None:
    """Select the saved asset or clear both selection and current item for a missing row."""

    if asset_id is not None:
        target = str(asset_id)
        for row in range(table.rowCount()):
            item = table.item(row, id_column)
            if item is not None and item.text() == target:
                table.selectRow(row)
                return
    table.clearSelection()
    table.setCurrentItem(None)


def selected_table_rows(table: QTableWidget) -> tuple[int, ...]:
    """Return the table's fully selected rows, in row order."""

    selection_model = table.selectionModel()
    if selection_model is None:
        return ()
    return tuple(sorted(index.row() for index in selection_model.selectedRows()))


#: Dynamic property set on a row control that will act on the whole selection;
#: the theme draws it with an accent border.
MULTI_ROW_TARGET_PROPERTY = "multiRowTarget"

RUN_ALL_LOCAL_TEXT = "Run all locally"
RUN_SELECTED_LOCAL_TEXT = "Run selected locally"
RUN_ALL_CLUSTER_TEXT = "Run all on cluster"
RUN_SELECTED_CLUSTER_TEXT = "Run selected on cluster"
REMOVE_SELECTED_TEXT = "Remove selected"


def selection_count_text(count: int) -> str:
    """Return the short count shown beside a table's buttons (empty for none)."""

    return f"{count} selected" if count > 0 else ""


class SelectionFeedback(QObject):
    """Keeps a job table's selection visible in the controls around it.

    Row text never changes with the selection (tables have to stay usable on a
    small screen), so everything that tells the user what a click will affect
    lives outside the rows and is kept current here:

    - ``count_label`` shows "N selected";
    - ``multi_row_hint`` is shown, with its text from ``multi_row_hint_text``,
      only while two or more rows are selected;
    - the run buttons read "Run All ..." with nothing selected and "Run
      Selected ..." otherwise, and follow :func:`run_blocked_reason_for_rows`
      for the rows they act on (the selection, else every row) with the
      table's ``status_for_row`` and its own ``run_blocked_reason``: disabled,
      with the reason as tooltip, when none of those rows can run. A change
      to the rows (added, removed or edited, a status included) is judged once
      control returns to the event loop, after the page has finished
      rebuilding the table; a selection change and :meth:`refresh` at once;
    - ``run_cluster_button`` is marked as the page's main action
      (:func:`~mufinder.app.theme.mark_main_action`);
    - ``selection_buttons`` are enabled only while rows are selected;
    - row controls that will act on the whole selection carry
      :data:`MULTI_ROW_TARGET_PROPERTY` while two or more rows are selected.

    Call :meth:`refresh` after rebuilding a table's cell widgets, since new
    widgets start without the property. Once the table has been deleted (as
    when the app quits), :meth:`refresh` does nothing.

    Where several tables share one set of buttons (one table per tab), give
    each its own instance with ``is_active`` saying whether it is the table on
    show; only the active one drives the shared label and buttons, and
    :meth:`refresh` should be called on every instance when the tab changes.
    """

    def __init__(
        self,
        table: QTableWidget,
        *,
        count_label: QLabel | None = None,
        multi_row_hint: QLabel | None = None,
        multi_row_hint_text: Callable[[int], str] | None = None,
        run_local_button: QPushButton | None = None,
        run_cluster_button: QPushButton | None = None,
        selection_buttons: Sequence[QPushButton] = (),
        is_active: Callable[[], bool] | None = None,
        status_for_row: Callable[[int], str] | None = None,
        run_blocked_reason: Callable[[Sequence[int]], str] | None = None,
    ) -> None:
        super().__init__(table)
        if status_for_row is None and (run_local_button or run_cluster_button):
            raise ValueError("Run buttons need status_for_row to know whether a row can run.")
        self._table = table
        self._is_active = is_active
        self._count_label = count_label
        self._multi_row_hint = multi_row_hint
        self._multi_row_hint_text = multi_row_hint_text
        self._run_local_button = run_local_button
        self._run_cluster_button = run_cluster_button
        self._selection_buttons = tuple(selection_buttons)
        self._status_for_row = status_for_row
        self._run_blocked_reason = run_blocked_reason

        self._released = False
        self._reserving_run_widths = False
        # A change to the rows is followed by many more while a page rebuilds
        # its table, and the rows settle only once it is done, so the run
        # buttons follow them once, when control returns to the event loop.
        self._run_buttons_timer = QTimer(self)
        self._run_buttons_timer.setSingleShot(True)
        self._run_buttons_timer.setInterval(0)
        self._run_buttons_timer.timeout.connect(self._on_rows_settled)
        if run_cluster_button is not None:
            mark_main_action(run_cluster_button)
        self._reserve_run_button_widths()
        for button in (run_local_button, run_cluster_button):
            if button is not None:
                button.installEventFilter(self)
        self._connections: list[QMetaObject.Connection] = []
        selection_model = table.selectionModel()
        if selection_model is not None:
            self._connections.append(
                selection_model.selectionChanged.connect(self._on_selection_changed)
            )
        model = table.model()
        self._connections.append(model.rowsInserted.connect(self._on_rows_changed))
        self._connections.append(model.rowsRemoved.connect(self._on_rows_changed))
        self._connections.append(model.modelReset.connect(self._on_rows_changed))
        self._connections.append(model.dataChanged.connect(self._on_data_changed))
        self.refresh()

    def _on_selection_changed(self, *_args: object) -> None:
        self.refresh()

    def _on_rows_changed(self, *_args: object) -> None:
        self._refresh(run_buttons_now=False)

    def _on_data_changed(self, *_args: object) -> None:
        self._run_buttons_timer.start()

    def release(self) -> None:
        """Stop following the table and schedule this object for deletion.

        Row controls lose the multi-row mark; afterwards the table no longer
        drives the label and buttons, and :meth:`refresh` does nothing.
        Calling it again does nothing.
        """

        if self._released:
            return
        if shiboken6.isValid(self._table):
            # Row controls marked as acting on the selection lose the mark.
            self._refresh_row_controls(set())
        self._released = True
        for button in (self._run_local_button, self._run_cluster_button):
            if button is not None and shiboken6.isValid(button):
                button.removeEventFilter(self)
        for connection in self._connections:
            QObject.disconnect(connection)
        self._connections.clear()
        if shiboken6.isValid(self):
            self._run_buttons_timer.stop()
            self.deleteLater()

    def refresh(self) -> None:
        self._refresh(run_buttons_now=True)

    def _refresh(self, *, run_buttons_now: bool) -> None:
        # The table's model is an older child than this object, so while the
        # table is being destroyed its model is torn down (emitting
        # ``modelReset``) before this object is disconnected.
        if self._released or not shiboken6.isValid(self._table):
            return
        rows = set(selected_table_rows(self._table))
        count = len(rows)
        self._refresh_row_controls(rows)
        if self._is_active is not None and not self._is_active():
            return

        if self._count_label is not None:
            self._count_label.setText(selection_count_text(count))
        if self._multi_row_hint is not None:
            if count >= 2 and self._multi_row_hint_text is not None:
                self._multi_row_hint.setText(self._multi_row_hint_text(count))
            self._multi_row_hint.setVisible(count >= 2)

        if self._run_local_button is not None:
            self._run_local_button.setText(RUN_SELECTED_LOCAL_TEXT if count else RUN_ALL_LOCAL_TEXT)
        if self._run_cluster_button is not None:
            self._run_cluster_button.setText(
                RUN_SELECTED_CLUSTER_TEXT if count else RUN_ALL_CLUSTER_TEXT
            )
        if run_buttons_now:
            self._run_buttons_timer.stop()
            self._refresh_run_buttons(sorted(rows))
        else:
            self._run_buttons_timer.start()
        for button in self._selection_buttons:
            button.setEnabled(count > 0)

    def _on_rows_settled(self) -> None:
        # A row's status or value changed: only whether it can run follows.
        if self._released or not shiboken6.isValid(self._table):
            return
        if self._is_active is None or self._is_active():
            self._refresh_run_buttons(list(selected_table_rows(self._table)))

    def _reserve_run_button_widths(self) -> None:
        """Keep the run buttons wide enough for ``Run selected…`` so selection never grows them."""

        if self._reserving_run_widths:
            return
        self._reserving_run_widths = True
        try:
            if self._run_local_button is not None and shiboken6.isValid(self._run_local_button):
                reserve_button_width(
                    self._run_local_button, RUN_ALL_LOCAL_TEXT, RUN_SELECTED_LOCAL_TEXT
                )
            if self._run_cluster_button is not None and shiboken6.isValid(self._run_cluster_button):
                reserve_button_width(
                    self._run_cluster_button, RUN_ALL_CLUSTER_TEXT, RUN_SELECTED_CLUSTER_TEXT
                )
        finally:
            self._reserving_run_widths = False

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API naming.
        if (
            not self._released
            and watched in (self._run_local_button, self._run_cluster_button)
            and event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange)
        ):
            self._reserve_run_button_widths()
        return super().eventFilter(watched, event)

    def _refresh_run_buttons(self, selected: Sequence[int]) -> None:
        buttons = [
            button
            for button in (self._run_local_button, self._run_cluster_button)
            if button is not None
        ]
        if not buttons:
            return
        assert self._status_for_row is not None
        reason = run_blocked_reason_for_rows(
            selected or range(self._table.rowCount()),
            status_for_row=self._status_for_row,
            page_reason=self._run_blocked_reason,
            selected=bool(selected),
        )
        if reason and QApplication.focusWidget() in buttons:
            # Disabling a focused run button otherwise advances Qt focus onto the
            # next control in the window (the Job Dashboard tray toggle); keep it
            # on this page's table instead.
            if self._table.isVisible() and self._table.isEnabled():
                self._table.setFocus(Qt.FocusReason.OtherFocusReason)
        for button in buttons:
            button.setEnabled(not reason)
            button.setToolTip(reason)

    def _refresh_row_controls(self, rows: set[int]) -> None:
        multi = len(rows) >= 2
        for row in range(self._table.rowCount()):
            for column in range(self._table.columnCount()):
                cell = self._table.cellWidget(row, column)
                if cell is None:
                    continue
                for widget in getattr(cell, "row_controls", (cell,)):
                    if not getattr(widget, "propagates_to_selection", False):
                        continue
                    targeted = multi and row in rows
                    if bool(widget.property(MULTI_ROW_TARGET_PROPERTY)) == targeted:
                        continue
                    widget.setProperty(MULTI_ROW_TARGET_PROPERTY, targeted)
                    # A dynamic property only restyles the widget once repolished.
                    widget.style().unpolish(widget)
                    widget.style().polish(widget)


class JobTableWiring:
    """What :func:`wire_job_table` connected for one table; :meth:`unwire` removes it."""

    def __init__(
        self,
        table: QTableWidget,
        feedback: SelectionFeedback,
        *,
        previous_menu_policy: Qt.ContextMenuPolicy,
        connections: Sequence[QMetaObject.Connection],
    ) -> None:
        self.table = table
        self.feedback = feedback
        self._previous_menu_policy = previous_menu_policy
        self._connections = list(connections)
        self._wired = True

    def unwire(self) -> None:
        """Remove the table's row menu and stop it driving the shared controls.

        The label and buttons keep what they show until another table's
        feedback refreshes them. Calling it again does nothing.
        """

        if not self._wired:
            return
        self._wired = False
        for connection in self._connections:
            QObject.disconnect(connection)
        self._connections.clear()
        self.feedback.release()
        if shiboken6.isValid(self.table):
            self.table.setContextMenuPolicy(self._previous_menu_policy)
            KeyboardRowMenu.remove(self.table)


def wire_job_table(
    table: QTableWidget,
    *,
    key_for_row: Callable[[int], object | None],
    actions: Sequence[RowMenuAction],
    count_label: QLabel,
    run_local_button: QPushButton,
    run_cluster_button: QPushButton,
    selection_buttons: Sequence[QPushButton],
    on_selection_changed: Callable[[], None],
    status_for_row: Callable[[int], str],
    run_blocked_reason: Callable[[Sequence[int]], str] | None = None,
    is_active: Callable[[], bool] | None = None,
    selection_changed_first: bool = False,
) -> JobTableWiring:
    """Wire a job table into its page and return the handle that unwires it.

    Binds ``actions`` as the table's row menu (:func:`bind_row_context_menu`),
    gives it a :class:`SelectionFeedback` driving the page's ``count_label``,
    run buttons and ``selection_buttons``, and calls ``on_selection_changed``
    whenever its selection changes. The run buttons follow the table's one run
    rule, :func:`run_blocked_reason_for_rows`, from ``status_for_row`` and the
    page's ``run_blocked_reason``: pass ``standard_row_actions`` the same two,
    so the row menu's Run entries agree. Where several tables share one set of
    controls (one table per tab), ``is_active`` says whether this table is the
    one on show; only that one drives them. :meth:`JobTableWiring.unwire`
    removes all of it, so a table can join or leave a page while it is open.

    On a selection change the feedback runs before ``on_selection_changed``,
    or after it with ``selection_changed_first``; the order decides which of
    the buttons they disable loses focus first. The table's model must not be
    replaced while it is wired.
    """

    previous_menu_policy = table.contextMenuPolicy()
    connections = [bind_row_context_menu(table, key_for_row=key_for_row, actions=actions)]
    selection_model = table.selectionModel()

    def connect_selection_changed() -> None:
        if selection_model is not None:
            connections.append(
                selection_model.selectionChanged.connect(lambda *_: on_selection_changed())
            )

    if selection_changed_first:
        connect_selection_changed()
    feedback = SelectionFeedback(
        table,
        count_label=count_label,
        run_local_button=run_local_button,
        run_cluster_button=run_cluster_button,
        selection_buttons=selection_buttons,
        is_active=is_active,
        status_for_row=status_for_row,
        run_blocked_reason=run_blocked_reason,
    )
    if not selection_changed_first:
        connect_selection_changed()
    return JobTableWiring(
        table,
        feedback,
        previous_menu_policy=previous_menu_policy,
        connections=connections,
    )


#: Object name of every :class:`JobTableTabs`; the theme styles its tabs by it.
JOB_TABLE_TABS_OBJECT_NAME = "jobTableTabs"


class _CappedTabBar(QTabBar):
    """A tab bar whose tabs are at most about ``max_chars`` average characters wide."""

    def __init__(self, max_chars: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._max_chars = max_chars
        self.setElideMode(Qt.TextElideMode.ElideRight)
        self.setUsesScrollButtons(True)
        # A tab widget's own bar draws no base line; one set on it afterwards
        # would, as a light line above the tabs that are not on show.
        self.setDrawBase(False)

    def tabSizeHint(self, index: int) -> QSize:  # noqa: N802 - Qt API naming.
        hint = super().tabSizeHint(index)
        widest = self.fontMetrics().averageCharWidth() * self._max_chars
        hint.setWidth(min(hint.width(), widest))
        return hint

    def minimumTabSizeHint(self, index: int) -> QSize:  # noqa: N802 - Qt API naming.
        # Tabs that do not fit scroll rather than shrink: a short name stays whole.
        return self.tabSizeHint(index)


class JobTableTabs(QTabWidget):
    """The tabs of a page that shows one job table per tab.

    Each tab holds one table (:meth:`add_table`), drawn with the square top
    corners a table inside a tab pane takes. The page's shared controls act on
    the table on show (:meth:`active_table`); a table wired with
    :func:`wire_job_table` passes ``is_active=lambda: tabs.on_show(table)``, and
    the page refreshes its controls on ``currentChanged``.
    With ``max_tab_chars``, for tabs the user names, a tab is at most about that
    many characters wide: a longer label is cut short with "…" and the bar
    scrolls when the tabs do not fit.
    """

    def __init__(self, parent: QWidget | None = None, *, max_tab_chars: int | None = None) -> None:
        super().__init__(parent)
        self.setObjectName(JOB_TABLE_TABS_OBJECT_NAME)
        if max_tab_chars is not None:
            # Tabs named by the user: a long name is cut short with "…" at about
            # this many characters, and the bar scrolls when the tabs still do not fit.
            self.setTabBar(_CappedTabBar(max_tab_chars, self))

    def add_table(self, table: QTableWidget, label: str) -> int:
        """Add ``table`` as the last tab, labelled ``label``; return its index."""

        use_tabbed_table_corners(table)
        return self.addTab(table, label)

    def active_table(self) -> QTableWidget | None:
        """Return the table on show, or ``None`` when there is no tab."""

        current = self.currentWidget()
        return current if isinstance(current, QTableWidget) else None

    def on_show(self, table: QTableWidget) -> bool:
        """Return whether ``table`` is the table on show."""

        return self.currentWidget() is table


def show_status_message(widget: QWidget, text: str, timeout_ms: int = 6000) -> None:
    """Show ``text`` in the status bar of the main window ``widget`` lives in.

    Does nothing for a widget that is not inside a main window (as in a test),
    and never creates a status bar a window does not already have.
    """

    window = widget.window()
    if not isinstance(window, QMainWindow):
        return
    status_bar = window.findChild(QStatusBar)
    if status_bar is not None:
        status_bar.showMessage(text, timeout_ms)


def multi_row_outcome_text(action: str, applied: int, selected: int) -> str:
    """Describe a finished multi-row action, e.g. for the status bar.

    ``action`` is a past-tense phrase ("Supercell set on"); ``selected`` is how
    many rows were selected and ``applied`` how many the action reached.
    """

    text = f"{action} {plural(applied, 'row', 'rows')}"
    skipped = selected - applied
    if skipped > 0:
        text += f", {plural(skipped, 'row', 'rows')} skipped"
    return text


# Row statuses whose parameters, supercell and sweep value stay editable: a row
# with no status text yet, and every configurable status (no job yet, or one
# that failed, stopped or was cancelled, since running it again rebuilds its
# inputs). Active and completed rows are locked.
_UNLOCKED_ROW_STATUSES = frozenset({""}) | CONFIGURABLE_WORKFLOW_ROW_STATUSES


def workflow_row_is_locked(status: str) -> bool:
    """Return whether a workflow row with ``status`` is locked against edits.

    This is the one locked-row rule for every workflow table: a locked row's
    inline cells (supercell, sweep value) are read-only and its parameter dialog
    opens read-only. It agrees with the Configure dialogs' rule,
    ``CONFIGURABLE_WORKFLOW_ROW_STATUSES`` in ``workflow_submission``.
    """

    return str(status).strip().casefold() not in _UNLOCKED_ROW_STATUSES


def workflow_row_has_submitted_job(status: str) -> bool:
    """Return whether a workflow row with ``status`` has a job that was submitted.

    True for every status but those of a row with no job yet, so a removal
    confirmation can say how many rows have run (or are running) a job.
    """

    return str(status).strip().casefold() not in {""} | UNSUBMITTED_WORKFLOW_ROW_STATUSES


def style_workflow_configure_button(
    button: QPushButton,
    *,
    workflow_label: str,
    configured: bool,
    locked: bool,
    noun: str = "row",
    used: bool = False,
) -> None:
    """Apply the shared Configure/Configured text and tooltip to ``button``.

    ``noun`` names the per-row entity in the tooltip (default ``"row"``; e.g.
    ``"UEP source job"``). ``used`` selects the ``"parameters used for"`` phrasing
    of the locked (inspect) tooltip; the default ``"parameters for"`` phrasing is
    preserved for callers that do not opt in.
    """

    button.setText("Configured…" if configured or locked else "Configure…")
    inspect_phrase = (
        f"Inspect the {workflow_label} parameters used for this {noun}."
        if used
        else f"Inspect the {workflow_label} parameters for this {noun}."
    )
    button.setToolTip(
        inspect_phrase
        if locked
        else (
            f"Edit custom {workflow_label} parameters for this {noun}."
            if configured
            else f"Configure {workflow_label} parameters for this {noun}."
        )
    )


#: Last entry of every supercell combo; choosing it asks the window to open the
#: supercell manager instead of changing the row.
MANAGE_SUPERCELLS_TEXT = "Manage supercells…"


class SupercellColumn:
    """The supercell column of a workflow table, and the k-point grid it implies.

    One instance owns, for its widget, the project supercell options, each
    row's chosen matrix (``matrices``, keyed by row id) and the k-point
    reference (host lattice, project grid and the lattice that grid was
    converged on). It builds and refreshes the per-row combo, applies a combo
    choice to the targeted rows, and derives the suggested k-point grid and
    spacing for a row from the same state.

    Every combo lists ``Unit cell`` (data ``("matrix", None)``), each project
    option (``("matrix", matrix)``), the row's own matrix when it is not one of
    the options, and :data:`MANAGE_SUPERCELLS_TEXT` (``("create", None)``).

    The widget supplies its hooks: ``manage_requested(row_id)`` when the
    manager entry is chosen; after a choice is applied, ``normalize_rows()``
    (when given), ``refresh_rows()`` and ``state_changed()`` in that order.
    ``eligibility(row_id)`` filters a multi-row selection (default: every row).
    With a ``kpoint_message`` label the column also shows the k-point grid
    adjustment for the chosen row.
    """

    def __init__(
        self,
        parent: QWidget,
        *,
        column: int,
        manage_requested: Callable[[int], None],
        refresh_rows: Callable[[], None],
        state_changed: Callable[[], None],
        normalize_rows: Callable[[], None] | None = None,
        eligibility: Callable[[int], bool] | None = None,
        kpoint_message: QLabel | None = None,
    ) -> None:
        self._parent = parent
        self._column = column
        self._manage_requested = manage_requested
        self._refresh_rows = refresh_rows
        self._state_changed = state_changed
        self._normalize_rows = normalize_rows
        self._eligibility = eligibility or (lambda _row_id: True)
        self._kpoint_message = kpoint_message
        self.options: list[tuple[str, SupercellMatrix]] = []
        self.matrices: dict[int, SupercellMatrix | None] = {}
        self.host_lattice: list[list[float]] | None = None
        self.reference_lattice: list[list[float]] | None = None
        self.reference_grid: tuple[int, int, int] | None = None

    def set_options(self, options: Sequence[object]) -> None:
        """Replace the project supercell options from ``{"label", "matrix"}`` entries.

        Entries without a label or with a malformed matrix are skipped.
        """

        parsed: list[tuple[str, SupercellMatrix]] = []
        for entry in options:
            if not isinstance(entry, dict):
                continue
            label = str(entry.get("label", "")).strip()
            matrix = coerce_supercell_matrix(entry.get("matrix"))
            if label and matrix is not None:
                parsed.append((label, matrix))
        self.options = parsed

    def set_host_lattice(self, lattice_vectors: Sequence[Sequence[float]] | None) -> None:
        self.host_lattice = (
            [list(row) for row in lattice_vectors] if lattice_vectors is not None else None
        )

    def set_kpoint_reference(
        self,
        grid: tuple[int, int, int] | None,
        lattice: Sequence[Sequence[float]] | None,
    ) -> None:
        """Record the project k-point grid and the lattice it was converged on."""

        self.reference_grid = grid
        self.reference_lattice = [list(row) for row in lattice] if lattice else None

    def create_combo(self, table: QTableWidget, row_id: int) -> SelectionSnapshotComboBox:
        """Return a populated, connected supercell combo for ``row_id`` in ``table``."""

        combo = SelectionSnapshotComboBox(table)
        combo.selection_snapshot_key = row_id
        self.populate_combo(combo, row_id)
        combo.currentIndexChanged.connect(
            lambda _index, table=table, combo=combo, row_id=row_id: self._on_combo_changed(
                table, combo, row_id
            )
        )
        return combo

    def populate_combo(
        self,
        combo: QComboBox,
        row_id: int,
        *,
        matrix_override: SupercellMatrix | None = None,
        use_override: bool = False,
    ) -> None:
        """Rebuild ``combo``'s entries and select the row's stored matrix, without signals.

        When ``use_override`` is true, ``matrix_override`` (including ``None`` for
        the unit cell) is shown instead of ``self.matrices[row_id]`` without
        mutating the stored draft matrix.
        """

        current = matrix_override if use_override else self.matrices.get(row_id)
        previous = combo.blockSignals(True)
        combo.clear()
        combo.addItem("Unit cell", ("matrix", None))
        selected_index = 0
        for label, matrix in self.options:
            combo.addItem(label, ("matrix", matrix))
            if current is not None and matrix == current:
                selected_index = combo.count() - 1
        if current is not None and selected_index == 0:
            combo.addItem(supercell_label(current), ("matrix", current))
            selected_index = combo.count() - 1
        combo.addItem(MANAGE_SUPERCELLS_TEXT, ("create", None))
        combo.setCurrentIndex(selected_index)
        combo.blockSignals(previous)

    def suggested_grid(self, row_id: int) -> tuple[int, int, int] | None:
        """Return the project grid rescaled to the row's supercell, or ``None``."""

        if self.host_lattice is None:
            return None
        return suggested_grid_for_row(
            host_lattice=self.host_lattice,
            row_matrix=self.matrices.get(row_id),
            reference_lattice=self.reference_lattice,
            reference_grid=self.reference_grid,
        )

    def suggested_spacing(self) -> ValueWithUnit | None:
        """Return the project grid expressed as a k-point spacing, or ``None``.

        Seeds the configure dialog's spacing field when the user toggles to
        "Use spacing". A 1×1×1 grid or one without a reference lattice has no
        meaningful spacing.
        """

        if self.reference_grid is None or self.reference_lattice is None:
            return None
        if tuple(int(v) for v in self.reference_grid) == (1, 1, 1):
            return None
        try:
            spacing = spacing_from_grid(self.reference_lattice, self.reference_grid)
        except ValueError:
            return None
        return ValueWithUnit(float(spacing), "1/ang")

    def kpoint_adjustment_text(self, row_id: int) -> str:
        """Describe how the row's cell changes the project grid ("" when it does not)."""

        if self.reference_grid is None or self.host_lattice is None:
            return ""
        suggested = self.suggested_grid(row_id)
        if suggested is None or suggested == self.reference_grid:
            return ""
        reference = self.reference_grid
        return (
            f"K-point grid adjusted from {grid_text(reference)} to "
            f"{grid_text(suggested)} for equivalent density."
        )

    def update_kpoint_message(self, row_id: int, message: str | None = None) -> None:
        """Show ``message``, or the row's k-point adjustment, in the message label."""

        if self._kpoint_message is None:
            return
        text = message or self.kpoint_adjustment_text(row_id)
        self._kpoint_message.setText(text)
        self._kpoint_message.setVisible(bool(text))

    def _row_id_at(self, table: QTableWidget, row: int) -> int | None:
        key = getattr(table.cellWidget(row, self._column), "selection_snapshot_key", None)
        return key if isinstance(key, int) else None

    def _on_combo_changed(
        self, table: QTableWidget, combo: SelectionSnapshotComboBox, row_id: int
    ) -> None:
        if row_id not in self.matrices:
            return
        data = combo.currentData()
        if not isinstance(data, tuple) or len(data) != 2:
            return
        mode, payload = data
        if mode == "create":
            self._manage_requested(row_id)
            if shiboken6.isValid(combo):
                self.populate_combo(combo, row_id)
            return

        matrix = coerce_supercell_matrix(payload)
        snapshot_keys = [self._row_id_at(table, row) for row in combo.selection_snapshot_rows]
        target_row_ids = resolve_target_keys(
            combo,
            clicked_key=row_id,
            snapshot_keys=[key for key in snapshot_keys if key is not None],
            eligibility=self._eligibility,
            parent=self._parent,
            action="Set this supercell on",
        )
        if not target_row_ids:
            # Cancelled: put the combo back to the row's stored supercell.
            self.populate_combo(combo, row_id)
            return
        if len(target_row_ids) > 1:
            show_status_message(
                self._parent,
                multi_row_outcome_text("Supercell set on", len(target_row_ids), len(snapshot_keys)),
            )
        for target_row_id in target_row_ids:
            self.matrices[target_row_id] = matrix
        if self._normalize_rows is not None:
            self._normalize_rows()
        self._refresh_rows()
        self.update_kpoint_message(row_id)
        self._state_changed()
