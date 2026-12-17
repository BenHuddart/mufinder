"""Qt event-loop and widget-tree helpers shared by the app tests."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
import time
from typing import TypeVar

from PySide6.QtCore import QEvent, QItemSelectionModel, QPoint, QRect, QRectF, Qt
from PySide6.QtGui import QAccessible, QContextMenuEvent, QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QApplication,
    QDialogButtonBox,
    QLabel,
    QMessageBox,
    QStyleOptionViewItem,
    QTableView,
    QWidget,
)

from tests.support.ui_text import shown_text as shown_text

W = TypeVar("W", bound=QWidget)


def record_warnings(monkeypatch) -> list[tuple[str, str]]:
    """Answer every ``QMessageBox.warning`` at once and record its ``(title, text)``."""

    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, text, *_args, **_kwargs: warnings.append((title, text)),
    )
    return warnings


def release_keyboard_modifiers() -> None:
    """Put the application's keyboard modifiers back to none.

    ``QTest.keyClick`` with a modifier (Shift+Tab, say) sends the modifier's
    release carrying the modifier itself, so ``QApplication.keyboardModifiers()``
    still reports it held afterwards. Anything that reads the modifiers then
    behaves as if the key were down: ``QTableView.selectRow`` extends the
    selection instead of replacing it. One release with no modifiers, sent to a
    widget that is never shown, clears the record without reaching any other
    widget.
    """

    if QApplication.keyboardModifiers() == Qt.KeyboardModifier.NoModifier:
        return
    sink = QWidget()
    QTest.keyRelease(sink, Qt.Key.Key_Shift, Qt.KeyboardModifier.NoModifier)
    sink.deleteLater()


def pump_until(predicate: Callable[[], bool], *, timeout: float = 2.0) -> bool:
    """Pump the GUI event loop until ``predicate`` holds or ``timeout`` seconds elapse.

    Work that runs on a worker thread reports back through queued signals, which
    are only delivered while the event loop spins. Returns the final value of
    ``predicate`` so a test can ``assert pump_until(...)``.
    """

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        QApplication.processEvents()
        time.sleep(0.005)
    return predicate()


def click_button(button: QAbstractButton) -> None:
    """Click ``button`` with the mouse, as a user does, and let the click take effect."""

    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    QApplication.processEvents()


def click_header_section(table: QTableView, column: int) -> None:
    """Click the middle of ``table``'s header over ``column``, as a user does."""

    header = table.horizontalHeader()
    x = header.sectionViewportPosition(column) + header.sectionSize(column) // 2
    QTest.mouseClick(
        header.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        QPoint(x, header.height() // 2),
    )


def select_table_rows(
    table: QTableView, rows: Sequence[int], *, current: int | None = None
) -> None:
    """Make ``rows`` the whole selection of ``table``, and ``current`` its current row if given."""

    model = table.selectionModel()
    model.clearSelection()
    for row in rows:
        model.select(
            table.model().index(row, 0),
            QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
        )
    if current is not None:
        model.setCurrentIndex(
            table.model().index(current, 0), QItemSelectionModel.SelectionFlag.NoUpdate
        )


def focus_widget(widget: QWidget) -> bool:
    """Give ``widget`` keyboard focus; return whether it took it."""

    widget.setFocus(Qt.FocusReason.OtherFocusReason)
    QApplication.processEvents()
    return QApplication.focusWidget() is widget


def click_table_row(table: QTableView, row: int) -> None:
    """Click the first cell of ``row`` in ``table``, as a user does."""

    table.scrollTo(table.model().index(row, 0))
    QTest.mouseClick(
        table.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        table.visualRect(table.model().index(row, 0)).center(),
    )


def find_control(parent: QWidget, name: str, kind: type[W]) -> W:
    """The one ``kind`` control in ``parent`` that a user would know as ``name``.

    A control matches by its accessible name, by its text (a button or check
    box, ignoring ``&`` mnemonics), or by the text of the label it is the buddy
    of (a form-layout row label). Fails unless exactly one control matches, so a
    test reaches a page's controls the way a user or a screen reader does,
    without the page's private attributes.
    """

    matches: list[W] = []
    for widget in parent.findChildren(kind):
        text = shown_text(widget.text()) if isinstance(widget, QAbstractButton) else None
        if widget.accessibleName() == name or text == name:
            matches.append(widget)
    for label in parent.findChildren(QLabel):
        buddy = label.buddy()
        if label.text() == name and isinstance(buddy, kind) and buddy not in matches:
            matches.append(buddy)
    assert len(matches) == 1, f"{len(matches)} {kind.__name__} controls are named {name!r}"
    return matches[0]


def message_box_title(box: QMessageBox) -> str:
    """Return the requested title even where the platform omits it."""
    return box.property("requestedTitle") or box.windowTitle()


def answer_next_message_box(
    *, click: str | None = None, key: Qt.Key = Qt.Key.Key_Escape
) -> dict[str, object]:
    """Answer the next modal ``QMessageBox`` and record how it was laid out.

    Polls the event loop for the box, records its button labels and which
    button is the default and the Escape choice, then clicks the button labelled
    ``click`` or, when ``click`` is ``None``, presses ``key``: Escape unless
    told otherwise, and Return presses the default button. The returned dict
    fills in once the box has been answered: ``buttons``, ``default``,
    ``escape``, ``text``, ``informative`` and ``parent``.
    """

    from PySide6.QtCore import QTimer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMessageBox

    seen: dict[str, object] = {}
    timer = QTimer()
    timer.setInterval(10)

    def _poll() -> None:
        box = QApplication.activeModalWidget()
        if not isinstance(box, QMessageBox) or not box.isVisible():
            return
        timer.stop()
        default = box.defaultButton()
        escape = box.escapeButton()
        seen["title"] = message_box_title(box)
        seen["buttons"] = [button.text() for button in box.buttons()]
        seen["default"] = default.text() if default is not None else None
        seen["escape"] = escape.text() if escape is not None else None
        seen["text"] = box.text()
        seen["informative"] = box.informativeText()
        seen["detailed_text"] = box.detailedText()
        seen["parent"] = box.parentWidget()
        for button in box.buttons():
            if click is not None and button.text() == click:
                button.click()
                return
        if click is not None:
            # An exception raised in a slot would leave the box open and hang the
            # test, so record the miss and dismiss the box instead.
            seen["missing"] = click
            QTest.keyClick(box, Qt.Key.Key_Escape)
            return
        QTest.keyClick(box, key)

    timer.timeout.connect(_poll)
    timer.start()
    seen["_timer"] = timer
    _waiting_answers.append(timer)
    return seen


#: Every timer ``answer_next_message_box`` started; the test teardown stops them.
_waiting_answers: list[object] = []


def stop_waiting_message_box_answers() -> None:
    """Stop every ``answer_next_message_box`` still waiting for a box that never opened.

    A timer left polling would answer the next test's message box. ``tests/conftest.py``
    calls this after every test.
    """

    import shiboken6

    while _waiting_answers:
        timer = _waiting_answers.pop()
        if shiboken6.isValid(timer):
            timer.stop()
            # The connected poll holds the timer and its record; let both go.
            timer.timeout.disconnect()


def send_keyboard_context_menu(widget: QWidget) -> None:
    """Send ``widget`` the keyboard context-menu event Qt delivers for the Menu key.

    Qt delivers it to the focus widget at the centre of its input cursor
    rectangle, and not to a disabled widget; it goes on to the parents while
    no widget takes it.
    """

    if not widget.isEnabled():
        return
    rect = widget.inputMethodQuery(Qt.InputMethodQuery.ImCursorRectangle)
    pos = QRectF(rect if isinstance(rect, (QRect, QRectF)) else QRect()).center().toPoint()
    QApplication.sendEvent(
        widget,
        QContextMenuEvent(QContextMenuEvent.Reason.Keyboard, pos, widget.mapToGlobal(pos)),
    )


def press_menu_key_as_on_x11() -> QWidget | None:
    """Press the Menu key on the focused widget as Qt's X11 platform delivers it.

    Its keyboard context-menu event first, then the key press and release, all
    before Qt's event loop turns; return the new focus.
    """

    target = QApplication.focusWidget()
    assert target is not None, "nothing has keyboard focus"
    send_keyboard_context_menu(target)
    target = QApplication.focusWidget() or target
    for kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
        QApplication.sendEvent(
            target, QKeyEvent(kind, Qt.Key.Key_Menu, Qt.KeyboardModifier.NoModifier)
        )
    QApplication.processEvents()
    return QApplication.focusWidget()


def press_key(
    key: Qt.Key, modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier
) -> QWidget | None:
    """Press ``key`` on whatever has keyboard focus, as a user would; return the new focus.

    The modifier is let go before anything reads it, as a real key would be.
    The key comes as a key press alone; :func:`press_menu_key_as_on_x11` sends
    the Menu key the way Qt's X11 platform does.
    """

    target = QApplication.focusWidget()
    assert target is not None, "nothing has keyboard focus"
    QTest.keyClick(target, key, modifiers)
    release_keyboard_modifiers()
    QApplication.processEvents()
    return QApplication.focusWidget()


def open_and_take_focus(window: QWidget) -> QWidget | None:
    """Show ``window``, wait until it is active, and return the control it opened on."""

    window.show()
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window)
    QApplication.processEvents()
    return QApplication.focusWidget()


def type_into_cell(table: QTableView, row: int, column: int, text: str) -> None:
    """Open the cell editor of ``(row, column)``, replace its text with ``text`` and press Enter.

    The table's window must be active (:func:`open_and_take_focus`). A box the
    commit opens must already be answered (:func:`answer_next_message_box`).
    """

    index = table.model().index(row, column)
    table.setCurrentIndex(index)
    table.edit(index)
    editor = QApplication.focusWidget()
    assert editor is not None and editor is not table, "the cell editor did not open"
    QTest.keyClick(editor, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    QTest.keyClicks(editor, text)
    QTest.keyClick(editor, Qt.Key.Key_Return)
    QApplication.processEvents()


def shown_alignment(table: QTableView, row: int, column: int) -> Qt.AlignmentFlag:
    """Return the horizontal alignment a cell's text is drawn with, delegate included."""

    index = table.model().index(row, column)
    option = QStyleOptionViewItem()
    table.itemDelegateForIndex(index).initStyleOption(option, index)
    return option.displayAlignment & Qt.AlignmentFlag.AlignHorizontal_Mask


def selected_text(widget: QWidget | None) -> str:
    """The text selected in ``widget``, or nothing when it holds no selectable text."""

    selected = getattr(widget, "selectedText", None)
    return selected() if callable(selected) else ""


def buttons_left_to_right(box: QDialogButtonBox) -> list[QAbstractButton]:
    """The shown buttons of ``box`` in the order the style lays them out on screen."""

    shown = [button for button in box.buttons() if button.isVisible()]
    return sorted(shown, key=lambda button: button.mapTo(box, QPoint(0, 0)).x())


def assert_tab_leaves_table(table, *, presses: int = 12) -> list[QWidget]:
    """Real Tab and Shift+Tab presses take keyboard focus out of ``table``.

    ``table`` is shown in its active window first, with the tab, stack page or hidden
    group holding it brought forward. A table with no rows gets three rows of text,
    since a table with none has no cells to walk. Tab may visit the current row's
    controls on the way; Shift+Tab from the table leaves at once. Returns the
    controls in the table that Tab stopped on, in order.
    """

    from PySide6.QtWidgets import QStackedWidget, QTableWidgetItem, QTabWidget

    from mufinder.app.table_keyboard import TabStopTable

    assert isinstance(table, TabStopTable)
    if table.rowCount() == 0:
        table.setRowCount(3)
        for row in range(3):
            for column in range(table.columnCount()):
                table.setItem(row, column, QTableWidgetItem(f"{row}.{column}"))
    widget = table
    while not widget.isWindow():
        parent = widget.parentWidget()
        if isinstance(parent, QStackedWidget):
            # A tab widget's pages sit in a stack of its own; switch through the tab
            # widget, as a click on the tab does, so a page built on first show is built.
            tabs = parent.parentWidget()
            (tabs if isinstance(tabs, QTabWidget) else parent).setCurrentWidget(widget)
        if widget.isHidden():
            widget.show()
        widget = parent
    window = table.window()
    window.show()
    window.activateWindow()
    QTest.qWaitForWindowActive(window)
    if table.currentRow() < 0:
        column = next(c for c in range(table.columnCount()) if not table.isColumnHidden(c))
        table.setCurrentCell(0, column)
    QApplication.processEvents()
    assert table.isVisible()

    def _inside(focus: QWidget | None) -> bool:
        return focus is table or (focus is not None and table.isAncestorOf(focus))

    table.setFocus(Qt.FocusReason.OtherFocusReason)
    QApplication.processEvents()
    assert QApplication.focusWidget() is table
    stops = []
    for _ in range(presses):
        stops.append(press_key(Qt.Key.Key_Tab))
        if not _inside(stops[-1]):
            break
    assert not _inside(stops[-1]), f"{presses} Tab presses stayed in {table.accessibleName()!r}"
    # The controls in the rows are off the window's Tab path: back from the control
    # after the table never lands on a control in some row. (It is the table itself
    # unless that control keeps Shift+Tab, as a label's links do, or the window's
    # tab order runs another way.)
    back = press_key(Qt.Key.Key_Tab, Qt.KeyboardModifier.ShiftModifier)
    assert back is table or not _inside(back)

    table.setFocus(Qt.FocusReason.OtherFocusReason)
    QApplication.processEvents()
    focus = press_key(Qt.Key.Key_Tab, Qt.KeyboardModifier.ShiftModifier)
    assert not _inside(focus), f"Shift+Tab stayed in {table.accessibleName()!r}"
    return stops[:-1]


@contextmanager
def accessibility_active() -> Iterator[None]:
    """Run with Qt accessibility on, as a desktop with a screen reader bridge has it.

    Accessibility updates make an item view lay out its rows at once, so a
    view given a current row before it is shown and polished keeps the bare
    font height between rows. Offscreen runs have it off unless set here.
    """

    was_active = QAccessible.isActive()
    QAccessible.setActive(True)
    try:
        yield
    finally:
        QAccessible.setActive(was_active)


def assert_rows_laid_out_at_their_height(view: QAbstractItemView, rows: int) -> None:
    """Each row starts right after the one above and is as tall as its size hint."""

    rects = [view.visualRect(view.model().index(row, 0)) for row in range(rows)]
    for row, rect in enumerate(rects):
        assert rect.height() == view.sizeHintForRow(row), (row, rect, view.sizeHintForRow(row))
        if row:
            assert rect.top() == rects[row - 1].bottom() + 1, (row, rects)
