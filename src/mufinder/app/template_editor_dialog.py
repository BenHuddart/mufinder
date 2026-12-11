"""The job script template editor: template text beside the script it makes.

``TemplateEditorDialog`` edits the template text of a SLURM profile or one of
its queues. Its toolbar runs along the top; under it three columns share a
splitter: the variables a template can use, the template itself and a
preview of the script, line for line beside the template. The messages under
them say what stops the text being used, what it may have missed and which
lines the preview left out. Everything they compute comes from
``mufinder.services.script_template``; ``Detect variables…`` offers the
changes ``mufinder.services.script_template_detect`` finds in a review list.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import re

from PySide6.QtCore import QEvent, QRect, QSize, QStringListModel, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFontDatabase,
    QKeyEvent,
    QPainter,
    QPaintEvent,
    QResizeEvent,
    QSyntaxHighlighter,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCompleter,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTextEdit,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from mufinder.app import workflow_table_utils
from mufinder.app.detect_variables_dialog import DetectVariablesDialog
from mufinder.app.file_dialogs import RememberedFileDialogs
from mufinder.app.table_keyboard import set_screen_tab_order
from mufinder.app.theme import (
    SPACING,
    controls_scroll_area,
    is_theme_change_event,
    style_error_text,
    style_hint_text,
    style_subsection_title,
    style_warning_text,
    template_editor_colours,
)
from mufinder.domain.cluster import ClusterConfig
from mufinder.services.script_template import (
    PREVIEW_SEED_NAME,
    TEMPLATE_VARIABLES,
    PreviewLine,
    TemplateEdit,
    find_template_variables,
    is_comment_line,
    omitted_line_reason,
    preview_template_lines,
    preview_template_values,
    read_template_file,
    template_line_spans,
    template_text_advice,
    template_text_lines,
    template_variable,
    validate_template_text,
)
from mufinder.services.script_template_detect import detect_template_variables

#: The settings context the template file dialog remembers its folder under.
TEMPLATE_FILE_CONTEXT = "cluster_job_template"
#: How long typing pauses before the preview and messages catch up, in ms.
_REFRESH_DELAY_MS = 250
#: The default size, which fits a 1366 × 768 screen, and the smallest that keeps
#: the three columns and the messages readable.
_DEFAULT_SIZE = QSize(1100, 640)
_MINIMUM_SIZE = QSize(800, 480)
#: Columns' starting widths: variables, template, preview.
_COLUMN_WIDTHS = (230, 430, 430)
#: How many message rows show before the messages scroll, at least and at most.
_MESSAGE_ROWS = (2, 4)
#: ``{{`` and the part of a name typed after it, just before the cursor.
_COMPLETION_PREFIX_RE = re.compile(r"\{\{\s*([A-Za-z0-9_]*)$")
_CLOSING_BRACES_RE = re.compile(r"^\s*\}\}")
_NAME_REST_RE = re.compile(r"[A-Za-z0-9_]*")


def _qt_index(text: str, index: int) -> int:
    """Where Python index ``index`` of ``text`` is in Qt's UTF-16 positions."""

    return len(text[:index].encode("utf-16-le")) // 2


def _python_index(text: str, position: int) -> int:
    """Where Qt's UTF-16 ``position`` in ``text`` is as a Python index."""

    units = 0
    for index, character in enumerate(text):
        if units >= position:
            return index
        units += 2 if ord(character) > 0xFFFF else 1
    return len(text)


def _set_span_format(
    highlighter: QSyntaxHighlighter, text: str, start: int, end: int, fmt: QTextCharFormat
) -> None:
    """Format Python span ``start``:``end`` of ``text``, in Qt's positions."""

    first = _qt_index(text, start)
    highlighter.setFormat(first, _qt_index(text, end) - first, fmt)


# ----------------------------------------------------------------- text views


class _LineNumbers(QWidget):
    """The gutter a ``TemplateTextView`` draws its line numbers in."""

    def __init__(self, view: TemplateTextView) -> None:
        super().__init__(view)
        self._view = view

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API naming.
        return QSize(self._view.line_number_width(), 0)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 - Qt API naming.
        self._view.paint_line_numbers(self, event)


class TemplateTextView(QPlainTextEdit):
    """A fixed-width text view with line numbers that scrolls instead of wrapping."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setTabChangesFocus(True)
        self._line_numbers = _LineNumbers(self)
        self.blockCountChanged.connect(lambda *_: self._fit_line_numbers())
        self.updateRequest.connect(self._scroll_line_numbers)
        self._fit_line_numbers()

    def line_number_width(self) -> int:
        digits = len(str(max(1, self.blockCount())))
        return self.fontMetrics().horizontalAdvance("9") * digits + 2 * SPACING.sm

    def _fit_line_numbers(self) -> None:
        self.setViewportMargins(self.line_number_width(), 0, 0, 0)

    def _scroll_line_numbers(self, rect: QRect, dy: int) -> None:
        if dy:
            self._line_numbers.scroll(0, dy)
        else:
            self._line_numbers.update(0, rect.y(), self._line_numbers.width(), rect.height())
        if rect.contains(self.viewport().rect()):
            self._fit_line_numbers()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 - Qt API naming.
        super().resizeEvent(event)
        contents = self.contentsRect()
        self._line_numbers.setGeometry(
            QRect(contents.left(), contents.top(), self.line_number_width(), contents.height())
        )

    def paint_line_numbers(self, gutter: QWidget, event: QPaintEvent) -> None:
        colours = template_editor_colours()
        painter = QPainter(gutter)
        painter.fillRect(event.rect(), QColor(colours.gutter_fill))
        painter.setPen(QColor(colours.line_number))
        painter.setFont(self.font())
        block = self.firstVisibleBlock()
        top = round(self.blockBoundingGeometry(block).translated(self.contentOffset()).top())
        width = gutter.width() - SPACING.sm
        height = self.fontMetrics().height()
        while block.isValid() and top <= event.rect().bottom():
            bottom = top + round(self.blockBoundingRect(block).height())
            if block.isVisible() and bottom >= event.rect().top():
                painter.drawText(
                    0,
                    top,
                    width,
                    height,
                    Qt.AlignmentFlag.AlignRight,
                    str(block.blockNumber() + 1),
                )
            block = block.next()
            top = bottom
        painter.end()

    def go_to_line(self, line: int) -> None:
        """Put the cursor at the start of ``line`` (from 1), show it and take focus."""

        block = self.document().findBlockByNumber(max(0, line - 1))
        if not block.isValid():
            block = self.document().lastBlock()
        cursor = QTextCursor(block)
        self.setTextCursor(cursor)
        self.centerCursor()
        self.setFocus(Qt.FocusReason.OtherFocusReason)


def _format(*, foreground: str = "", background: str = "", underline: str = "") -> QTextCharFormat:
    fmt = QTextCharFormat()
    if foreground:
        fmt.setForeground(QColor(foreground))
    if background:
        fmt.setBackground(QColor(background))
    if underline:
        fmt.setUnderlineStyle(QTextCharFormat.UnderlineStyle.SingleUnderline)
        fmt.setUnderlineColor(QColor(underline))
    return fmt


class _TemplateHighlighter(QSyntaxHighlighter):
    """Tint known variables, underline unknown ones and mute shell comments."""

    def highlightBlock(self, text: str) -> None:  # noqa: N802 - Qt API naming.
        colours = template_editor_colours()
        if is_comment_line(text):
            _set_span_format(self, text, 0, len(text), _format(foreground=colours.comment))
        for span in template_line_spans(text):
            if span.kind == "variable":
                fmt = _format(background=colours.variable_fill)
            else:
                fmt = _format(foreground=colours.unknown, underline=colours.unknown)
            _set_span_format(self, text, span.start, span.end, fmt)


class _PreviewHighlighter(QSyntaxHighlighter):
    """Tint filled-in values, mark unknown variables and strike out left-out lines."""

    def __init__(self, document: QTextDocument) -> None:
        super().__init__(document)
        self.lines: list[PreviewLine] = []

    def highlightBlock(self, text: str) -> None:  # noqa: N802 - Qt API naming.
        number = self.currentBlock().blockNumber()
        if not 0 <= number < len(self.lines):
            return
        line = self.lines[number]
        colours = template_editor_colours()
        if line.omitted:
            fmt = _format(foreground=colours.omitted)
            fmt.setFontStrikeOut(True)
            _set_span_format(self, text, 0, len(text), fmt)
            return
        for span in line.spans:
            if span.kind == "value":
                fmt = _format(background=colours.value_fill)
            else:
                fmt = _format(foreground=colours.unknown, underline=colours.unknown)
            _set_span_format(self, text, span.start, span.end, fmt)


class TemplateEditor(TemplateTextView):
    """The template text: highlighted, with variable tooltips and ``{{`` completion.

    Every change it makes itself (an inserted variable, a fix, a reset) goes
    through a text cursor, so Undo and Redo take it back like typing.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._highlighter = _TemplateHighlighter(self.document())
        self._values: Mapping[str, str] = {}
        names = QStringListModel([variable.name for variable in TEMPLATE_VARIABLES], self)
        self._completer = QCompleter(names, self)
        self._completer.setWidget(self)
        self._completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self._completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self._completer.activated.connect(self.insert_completion)
        self._completer.popup().setAccessibleName("Template variables")
        self.cursorPositionChanged.connect(self._close_stale_completion)

    def completer(self) -> QCompleter:
        return self._completer

    def rehighlight(self) -> None:
        self._highlighter.rehighlight()

    def set_preview_values(self, values: Mapping[str, str]) -> None:
        """Keep the values the preview fills in, for the variable tooltips."""

        self._values = dict(values)

    # ------------------------------------------------------------- tooltips

    def tooltip_at(self, line: int, column: int) -> str:
        """Describe the ``{{…}}`` at character ``column`` of ``line`` (from 1), or ``""``."""

        block = self.document().findBlockByNumber(line - 1)
        if not block.isValid():
            return ""
        for span in template_line_spans(block.text()):
            if span.start <= column < span.end:
                return self._describe(block.text()[span.start : span.end])
        return ""

    def _describe(self, written: str) -> str:
        name = written.strip("{} ")
        variable = template_variable(name)
        if variable is None:
            if not written.endswith("}}"):
                return "{{ is not closed with }} on this line."
            return f"{written} is not a template variable."
        value = self._values.get(name, "")
        shown = (
            f"In the preview: {value}"
            if value
            else "In the preview: no value, so its line is left out."
        )
        return f"{variable.label} ({{{{{name}}}}})\n{variable.description}\n{shown}"

    def viewportEvent(self, event: QEvent) -> bool:  # noqa: N802 - Qt API naming.
        if event.type() == QEvent.Type.ToolTip:
            cursor = self.cursorForPosition(event.pos())
            column = _python_index(cursor.block().text(), self._column_under(event.pos()))
            text = self.tooltip_at(cursor.blockNumber() + 1, column)
            if text:
                QToolTip.showText(event.globalPos(), text, self.viewport())
            else:
                QToolTip.hideText()
            return True
        return super().viewportEvent(event)

    def _column_under(self, position) -> int:  # noqa: ANN001
        """The Qt column of the character under ``position``, not the gap nearest it."""

        cursor = self.cursorForPosition(position)
        column = cursor.positionInBlock()
        if self.cursorRect(cursor).center().x() > position.x() and column > 0:
            column -= 1
        return column

    # ----------------------------------------------------------- completion

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt API naming.
        popup = self._completer.popup()
        if popup.isVisible() and event.key() in (
            Qt.Key.Key_Return,
            Qt.Key.Key_Enter,
            Qt.Key.Key_Escape,
            Qt.Key.Key_Tab,
            Qt.Key.Key_Backtab,
        ):
            event.ignore()
            return
        super().keyPressEvent(event)
        if event.text() or event.key() == Qt.Key.Key_Backspace:
            self._offer_completion()

    def _typed_prefix(self) -> str | None:
        cursor = self.textCursor()
        text = cursor.block().text()
        before = text[: _python_index(text, cursor.positionInBlock())]
        match = _COMPLETION_PREFIX_RE.search(before)
        return match.group(1) if match else None

    def _offer_completion(self) -> None:
        prefix = self._typed_prefix()
        popup = self._completer.popup()
        if prefix is None:
            popup.hide()
            return
        self._completer.setCompletionPrefix(prefix)
        if self._completer.completionCount() == 0:
            popup.hide()
            return
        popup.setCurrentIndex(self._completer.completionModel().index(0, 0))
        rect = self.cursorRect()
        rect.setWidth(popup.sizeHintForColumn(0) + popup.verticalScrollBar().sizeHint().width())
        self._completer.complete(rect)

    def insert_completion(self, name: str) -> None:
        """Finish the ``{{`` being typed with ``name``, closing it unless it is closed."""

        prefix = self._typed_prefix()
        if prefix is None:
            # The caret has left the ``{{`` the list was offered for.
            self._completer.popup().hide()
            return
        cursor = self.textCursor()
        text = cursor.block().text()
        after = text[_python_index(text, cursor.positionInBlock()) :]
        # Completing inside a name replaces all of it, not just the part before the caret.
        rest = _NAME_REST_RE.match(after).group()
        position = cursor.position()
        cursor.beginEditBlock()
        cursor.setPosition(position - len(prefix))
        cursor.setPosition(position + len(rest), QTextCursor.MoveMode.KeepAnchor)
        closed = bool(_CLOSING_BRACES_RE.match(after[len(rest) :]))
        cursor.insertText(name if closed else f"{name}}}}}")
        cursor.endEditBlock()
        self.setTextCursor(cursor)
        self._completer.popup().hide()

    def _close_stale_completion(self) -> None:
        popup = self._completer.popup()
        if popup.isVisible() and self._typed_prefix() is None:
            popup.hide()

    # ---------------------------------------------------------------- edits

    def insert_variable(self, name: str) -> None:
        """Write ``{{name}}`` at the cursor, in place of any selection."""

        cursor = self.textCursor()
        cursor.beginEditBlock()
        cursor.insertText(f"{{{{{name}}}}}")
        cursor.endEditBlock()
        self.setTextCursor(cursor)
        self.setFocus(Qt.FocusReason.OtherFocusReason)

    def apply_edits(self, edits: Sequence[TemplateEdit]) -> None:
        """Make ``edits`` as one step Undo takes back, and put the cursor after the first."""

        document = self.document()
        cursor = QTextCursor(document)
        cursor.beginEditBlock()
        landing = -1
        for edit in sorted(edits, key=lambda e: (e.line, e.start), reverse=True):
            block = document.findBlockByNumber(edit.line - 1)
            if not block.isValid():
                continue
            text = block.text()
            cursor.setPosition(block.position() + _qt_index(text, edit.start))
            cursor.setPosition(
                block.position() + _qt_index(text, edit.end), QTextCursor.MoveMode.KeepAnchor
            )
            cursor.insertText(edit.text)
            landing = cursor.position()
        cursor.endEditBlock()
        if landing >= 0:
            shown = self.textCursor()
            shown.setPosition(landing)
            self.setTextCursor(shown)

    def replace_text(self, text: str) -> None:
        """Replace all the text as one step Undo takes back."""

        cursor = QTextCursor(self.document())
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.insertText(text)

    def highlight_uses(self, name: str) -> None:
        """Tint every use of the variable ``name``; ``""`` clears the tint."""

        selections: list[QTextEdit.ExtraSelection] = []
        if name:
            fill = QColor(template_editor_colours().use_fill)
            block = self.document().firstBlock()
            uses = []
            while block.isValid():
                text = block.text()
                uses += [
                    (block, _qt_index(text, use.start), _qt_index(text, use.end))
                    for use in find_template_variables(text)
                    if use.name == name
                ]
                block = block.next()
            for block, start, end in uses:
                cursor = QTextCursor(block)
                cursor.setPosition(block.position() + start)
                cursor.setPosition(block.position() + end, QTextCursor.MoveMode.KeepAnchor)
                fmt = QTextCharFormat()
                fmt.setBackground(fill)
                selection = QTextEdit.ExtraSelection()
                selection.cursor = cursor
                selection.format = fmt
                selections.append(selection)
        self.setExtraSelections(selections)


class TemplatePreview(TemplateTextView):
    """The script a template makes, one line beside each template line."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self._highlighter = _PreviewHighlighter(self.document())

    def lines(self) -> list[PreviewLine]:
        return list(self._highlighter.lines)

    def set_lines(self, lines: list[PreviewLine]) -> None:
        """Show ``lines``, keeping where the view is scrolled to."""

        vertical = self.verticalScrollBar().value()
        horizontal = self.horizontalScrollBar().value()
        self._highlighter.lines = list(lines)
        self.setPlainText("\n".join(line.text for line in lines))
        self.verticalScrollBar().setValue(vertical)
        self.horizontalScrollBar().setValue(horizontal)

    def rehighlight(self) -> None:
        self._highlighter.rehighlight()


# --------------------------------------------------------------------- dialog


@dataclass(frozen=True, slots=True)
class _Message:
    """One row of the messages: its kind, line (``0`` for none), text and fix."""

    kind: str
    line: int
    text: str
    fix_label: str = ""
    fix: TemplateEdit | None = None
    #: What the message's button does when it is not an edit.
    action: Callable[[], None] | None = None


_KIND_LABELS = {"error": "Error", "warning": "Warning", "note": "Note"}


def _fixes(text: str) -> list[tuple[str, TemplateEdit]]:
    """Every fix the messages offer for ``text``, with its label, in message order."""

    return [
        (message.fix_label, message.fix)
        for message in (*validate_template_text(text), *template_text_advice(text))
        if message.fix is not None
    ]


@dataclass(frozen=True, slots=True)
class _FixTarget:
    """What a message's fix changes: found again in text edited since it was shown.

    ``line_text`` is the fix's line as it read then; ``twin`` counts the
    earlier fixes with the same label, line text and edit, and ``twins``
    all of them.
    """

    label: str
    edit: TemplateEdit
    line_text: str
    twin: int
    twins: int

    def _matches(self, label: str, edit: TemplateEdit, lines: list[str]) -> bool:
        return (
            label == self.label
            and (edit.start, edit.end, edit.text)
            == (self.edit.start, self.edit.end, self.edit.text)
            and 0 < edit.line <= len(lines)
            and lines[edit.line - 1] == self.line_text
        )

    def find(self, text: str) -> TemplateEdit | None:
        """The fix in ``text``: on the same line if it still reads the same, else by its text.

        A fix found only by its line's text is used when as many such fixes
        remain as were shown, so none of them was fixed by hand meanwhile.
        """

        lines = template_text_lines(text)
        alike = [edit for label, edit in _fixes(text) if self._matches(label, edit, lines)]
        for edit in alike:
            if edit.line == self.edit.line:
                return edit
        return alike[self.twin] if len(alike) == self.twins else None


def _fix_targets(text: str, messages: Sequence[_Message]) -> dict[int, _FixTarget]:
    """Name what each message's fix changes in ``text``, by the message's row."""

    lines = template_text_lines(text)
    keys: dict[int, tuple[str, int, int, str, str]] = {}
    for row, message in enumerate(messages):
        fix = message.fix
        if fix is not None and 0 < fix.line <= len(lines):
            keys[row] = (message.fix_label, fix.start, fix.end, fix.text, lines[fix.line - 1])
    targets: dict[int, _FixTarget] = {}
    for row, key in keys.items():
        same = [other for other, other_key in keys.items() if other_key == key]
        fix = messages[row].fix
        assert fix is not None
        targets[row] = _FixTarget(key[0], fix, key[4], same.index(row), len(same))
    return targets


class TemplateEditorDialog(QDialog):
    """Edit a SLURM job script template's text beside a preview of its script.

    ``text`` is the stored text, ``""`` for none, and ``starting_text`` what
    the editor starts from without it (the built-in template, or a queue's
    profile template) and what ``Reset`` puts back; ``reset_label`` names that
    button. The preview fills the variables with the defaults of ``config``
    on ``queue_name`` (its default queue when ``None``).

    After ``OK``, :meth:`stored_text` is the text to store. Code that offers
    more ways to change the text adds a toolbar button with
    :meth:`add_toolbar_button` and changes the text with :meth:`apply_edits`.
    """

    def __init__(
        self,
        *,
        text: str,
        starting_text: str,
        config: ClusterConfig,
        settings,  # noqa: ANN001
        queue_name: str | None = None,
        reset_label: str = "Reset to built-in",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._had_text = bool(text.strip())
        self._starting_text = starting_text
        self._opening_text = text if self._had_text else starting_text
        self._values = preview_template_values(config, queue_name)
        self._queue_name = (config.default_queue_name if queue_name is None else queue_name).strip()
        self._messages: tuple[_Message, ...] | None = None
        # Set when discarding the changes needs no question (the docs renderer).
        self._discard_confirmed = False
        self._syncing_scroll = False
        # Set when a loaded file has values detection can find, until the
        # review list is opened or the text is reset.
        self._offer_detection = False

        self.setWindowTitle("Job script template")
        self.setMinimumSize(_MINIMUM_SIZE)
        self.resize(_DEFAULT_SIZE)

        layout = QVBoxLayout(self)
        layout.addLayout(self._build_toolbar(reset_label))
        self._columns = QSplitter(Qt.Orientation.Horizontal, self)
        self._columns.setChildrenCollapsible(False)
        self._columns.addWidget(self._build_variables_column())
        self._columns.addWidget(self._build_template_column())
        self._columns.addWidget(self._build_preview_column())
        self._columns.setCollapsible(0, True)
        for index, stretch in enumerate((0, 1, 1)):
            self._columns.setStretchFactor(index, stretch)
        self._columns.setSizes(list(_COLUMN_WIDTHS))
        layout.addWidget(self._columns, 1)
        layout.addWidget(self._build_messages())
        self._button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        layout.addWidget(self._button_box)

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(_REFRESH_DELAY_MS)
        self._refresh_timer.timeout.connect(self.refresh)
        self._connect_signals()

        self._editor.setPlainText(self._opening_text)
        self._editor.set_preview_values(self._values)
        self.refresh()
        self._editor.setFocus(Qt.FocusReason.OtherFocusReason)

    # ---------------------------------------------------------------- layout

    def _build_toolbar(self, reset_label: str) -> QHBoxLayout:
        toolbar = QHBoxLayout()
        self._toolbar = toolbar
        self._load_button = QPushButton("Load from file…", self)
        self._load_button.setToolTip("Replace the template with a job script from a file.")
        toolbar.addWidget(self._load_button)
        self._reset_button = QPushButton(reset_label, self)
        self._reset_button.setToolTip("Put back the template this editor started from.")
        toolbar.addWidget(self._reset_button)
        self._detect_button = QPushButton("Detect variables…", self)
        self._detect_button.setToolTip(
            "Find values in the script that MuFinder can fill in, and choose which to replace."
        )
        toolbar.addWidget(self._detect_button)
        toolbar.addStretch(1)
        self._variables_toggle = QPushButton(self)
        self._variables_toggle.setCheckable(True)
        self._variables_toggle.setChecked(True)
        self._variables_toggle.setToolTip("Show or hide the list of template variables.")
        self._name_variables_toggle(True)
        toolbar.addWidget(self._variables_toggle)
        return toolbar

    def _column(self, title: str) -> tuple[QWidget, QVBoxLayout]:
        column = QWidget(self)
        column_layout = QVBoxLayout(column)
        column_layout.setContentsMargins(0, 0, 0, 0)
        heading = QLabel(title, column)
        style_subsection_title(heading)
        column_layout.addWidget(heading)
        return column, column_layout

    def _build_variables_column(self) -> QWidget:
        column, column_layout = self._column("Variables")
        self._variables_column = column
        self._variables_list = QListWidget(column)
        self._variables_list.setAccessibleName("Variables")
        self._variables_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._variables_list.setWordWrap(True)
        self._variables_list.installEventFilter(self)
        for variable in TEMPLATE_VARIABLES:
            item = QListWidgetItem(self._variables_list)
            item.setData(Qt.ItemDataRole.UserRole, variable.name)
            item.setToolTip(
                f"{variable.description}\nExample: {variable.example}\n"
                "Double-click or press Enter to insert it."
            )
        column_layout.addWidget(self._variables_list, 1)
        self._insert_button = QPushButton("Insert at cursor", column)
        self._insert_button.setToolTip("Write the selected variable into the template.")
        column_layout.addWidget(self._insert_button)
        return column

    def _build_template_column(self) -> QWidget:
        column, column_layout = self._column("Template")
        self._editor = TemplateEditor(column)
        self._editor.setAccessibleName("Template")
        column_layout.addWidget(self._editor, 1)
        # Captions go under the panes, so the two panes' lines start level.
        self._template_hint = QLabel(
            "Type {{ to choose a variable; hover one to see its value.", column
        )
        self._template_hint.setWordWrap(True)
        style_hint_text(self._template_hint)
        column_layout.addWidget(self._template_hint)
        return column

    def _build_preview_column(self) -> QWidget:
        column, column_layout = self._column("Preview")
        self._preview = TemplatePreview(column)
        self._preview.setAccessibleName("Preview")
        column_layout.addWidget(self._preview, 1)
        self._preview_caption = QLabel(self._caption(), column)
        self._preview_caption.setWordWrap(True)
        style_hint_text(self._preview_caption)
        column_layout.addWidget(self._preview_caption)
        return column

    def _caption(self) -> str:
        queue = f"on the queue {self._queue_name}" if self._queue_name else "and no queue"
        return f"Rendered with this profile's defaults {queue}, for the seed {PREVIEW_SEED_NAME}."

    def _name_variables_toggle(self, shown: bool) -> None:
        """Name the toggle by what a click does: hide the list when it shows."""

        text = "Hide variables" if shown else "Show variables"
        self._variables_toggle.setText(text)
        self._variables_toggle.setAccessibleName(text)

    def _build_messages(self) -> QWidget:
        self._messages_area = controls_scroll_area(self)
        self._messages_area.setAccessibleName("Messages")
        self._messages_widget = QWidget(self._messages_area)
        self._messages_layout = QVBoxLayout(self._messages_widget)
        self._messages_layout.setContentsMargins(0, 0, 0, 0)
        self._messages_area.setWidget(self._messages_widget)
        row_height = self._load_button.sizeHint().height() + SPACING.xs
        self._messages_rows_height = (row_height * _MESSAGE_ROWS[0], row_height * _MESSAGE_ROWS[1])
        self._messages_area.setMinimumHeight(self._messages_rows_height[0])
        self._messages_area.setMaximumHeight(self._messages_rows_height[1])
        return self._messages_area

    def _connect_signals(self) -> None:
        self._load_button.clicked.connect(self._load_from_file)
        self._reset_button.clicked.connect(self._reset)
        self._detect_button.clicked.connect(self.detect_variables)
        self._variables_toggle.toggled.connect(self._variables_column.setVisible)
        self._variables_toggle.toggled.connect(self._name_variables_toggle)
        self._columns.splitterMoved.connect(
            lambda *_: self._variables_toggle.setChecked(self._columns.sizes()[0] > 0)
        )
        self._variables_list.itemDoubleClicked.connect(lambda *_: self._insert_selected())
        self._variables_list.currentItemChanged.connect(lambda *_: self._on_variable_selected())
        self._insert_button.clicked.connect(self._insert_selected)
        self._editor.textChanged.connect(self._refresh_timer.start)
        self._editor.verticalScrollBar().valueChanged.connect(
            lambda value: self._sync_scroll(self._preview, value)
        )
        self._preview.verticalScrollBar().valueChanged.connect(
            lambda value: self._sync_scroll(self._editor, value)
        )
        for view in (self._editor, self._preview):
            view.horizontalScrollBar().rangeChanged.connect(
                lambda *_: self._match_horizontal_bars()
            )
        self._captions = (self._template_hint, self._preview_caption)
        for caption in self._captions:
            caption.installEventFilter(self)
        self._button_box.accepted.connect(self.accept)
        self._button_box.rejected.connect(self.reject)

    # --------------------------------------------------------------- public

    def editor(self) -> TemplateEditor:
        return self._editor

    def preview(self) -> TemplatePreview:
        return self._preview

    def template_text(self) -> str:
        """The text in the editor now, with any no-break spaces kept as written."""

        return self._editor.document().toRawText().replace("\u2029", "\n")

    def stored_text(self) -> str:
        """The text to store: ``""`` when nothing was stored and the start is untouched."""

        text = self.template_text()
        if not self._had_text and text == self._starting_text:
            return ""
        return text

    def detect_variables(self) -> None:
        """Offer the values detection finds as ``{{name}}`` changes, applied if ticked.

        With nothing found it says so and changes nothing. The ticked changes
        are one step Undo takes back.
        """

        self._offer_detection = False
        suggestions = detect_template_variables(self.template_text())
        if not suggestions:
            self.refresh()
            QMessageBox.information(self, "Detect variables", "No values to replace were found.")
            return
        review = DetectVariablesDialog(suggestions, self)
        try:
            accepted = review.exec() == QDialog.DialogCode.Accepted
            chosen = review.chosen_suggestions()
        finally:
            review.deleteLater()
        if accepted and chosen:
            self.apply_edits([TemplateEdit(s.line, s.start, s.end, s.replacement) for s in chosen])
        else:
            self.refresh()

    def add_toolbar_button(self, button: QPushButton) -> None:
        """Put ``button`` in the toolbar after the editor's own text buttons."""

        button.setParent(self)
        self._toolbar.insertWidget(self._toolbar.indexOf(self._reset_button) + 1, button)
        set_screen_tab_order(self)

    def apply_edits(self, edits: Sequence[TemplateEdit]) -> None:
        """Change the template text by ``edits``, as one step Undo takes back."""

        self._editor.apply_edits(edits)
        self.refresh()

    def messages(self) -> list[str]:
        """The messages shown, each as ``Kind: Line N: text``, for tests and logs."""

        return [
            f"{_KIND_LABELS[m.kind]}: " + (f"Line {m.line}: " if m.line else "") + m.text
            for m in self._messages or ()
        ]

    def refresh(self) -> None:
        """Bring the preview, the variable marks and the messages up to the text."""

        self._refresh_timer.stop()
        text = self.template_text()
        # Rebuilding the preview scrolls it; that must not scroll the editor.
        position = self._editor.verticalScrollBar().value()
        self._syncing_scroll = True
        try:
            self._preview.set_lines(preview_template_lines(text, self._values))
        finally:
            self._syncing_scroll = False
        self._sync_scroll(self._preview, position)
        self._refresh_variable_marks(text)
        self._show_messages(self._collect_messages(text))
        self._on_variable_selected()

    # ------------------------------------------------------------ variables

    def _refresh_variable_marks(self, text: str) -> None:
        used = {use.name for use in find_template_variables(text)}
        for row in range(self._variables_list.count()):
            item = self._variables_list.item(row)
            variable = template_variable(item.data(Qt.ItemDataRole.UserRole))
            marks = [
                mark
                for mark, shown in (
                    ("optional", variable.optional),
                    ("used", variable.name in used),
                )
                if shown
            ]
            label = f"{variable.label} ({', '.join(marks)})" if marks else variable.label
            wanted = f"{label}\n{{{{{variable.name}}}}}"
            if item.text() != wanted:
                item.setText(wanted)

    def _selected_variable(self) -> str:
        item = self._variables_list.currentItem()
        return str(item.data(Qt.ItemDataRole.UserRole)) if item is not None else ""

    def _on_variable_selected(self) -> None:
        name = self._selected_variable()
        self._insert_button.setEnabled(bool(name))
        self._editor.highlight_uses(name)

    def _insert_selected(self) -> None:
        name = self._selected_variable()
        if name:
            self._editor.insert_variable(name)

    def eventFilter(self, watched, event) -> bool:  # noqa: ANN001, N802 - Qt API naming.
        # Watched from before the captions exist, for the variable list's keys.
        if watched in getattr(self, "_captions", ()) and event.type() == QEvent.Type.Resize:
            self._match_caption_heights()
        # Enter in the variable list inserts the variable rather than pressing OK.
        if (
            watched is self._variables_list
            and event.type() == QEvent.Type.KeyPress
            and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            and self._selected_variable()
        ):
            self._insert_selected()
            return True
        return super().eventFilter(watched, event)

    # ------------------------------------------------------------- messages

    def _collect_messages(self, text: str) -> tuple[_Message, ...]:
        messages: list[_Message] = []
        # The way into detection comes first, so it shows without scrolling.
        if self._offer_detection and detect_template_variables(text):
            messages.append(
                _Message(
                    "note",
                    0,
                    "This script has values MuFinder can fill in.",
                    "Detect variables…",
                    action=self.detect_variables,
                )
            )
        messages += [
            _Message("error", problem.line, problem.message, problem.fix_label, problem.fix)
            for problem in validate_template_text(text)
        ]
        messages += [
            _Message("warning", advice.line, advice.message, advice.fix_label, advice.fix)
            for advice in template_text_advice(text)
        ]
        messages += [
            _Message(
                "note", number, f"Left out of the script: {omitted_line_reason(line.omitted)}."
            )
            for number, line in enumerate(self._preview.lines(), start=1)
            if line.omitted
        ]
        return tuple(messages)

    def _show_messages(self, messages: tuple[_Message, ...]) -> None:
        self._button_box.button(QDialogButtonBox.StandardButton.Ok).setEnabled(
            not any(message.kind == "error" for message in messages)
        )
        if messages == self._messages:
            return
        self._messages = messages
        while self._messages_layout.count():
            item = self._messages_layout.takeAt(0)
            row = item.widget()
            if row is not None:
                # Hidden at once, so Tab skips it until it is deleted.
                row.hide()
                row.deleteLater()
        if messages:
            # One grid for every row, so the texts start in one column whether
            # or not a row has a ``Line N`` button.
            table = QWidget(self._messages_widget)
            grid = QGridLayout(table)
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setColumnStretch(2, 1)
            targets = _fix_targets(self.template_text(), messages)
            for row, message in enumerate(messages):
                self._add_message_row(grid, row, message, target=targets.get(row))
            self._messages_layout.addWidget(table)
        else:
            empty = QLabel("No problems found.", self._messages_widget)
            style_hint_text(empty)
            self._messages_layout.addWidget(empty)
        self._messages_layout.addStretch(1)
        self._fit_messages_height()
        # Rows added to a shown dialog show only once events run; measure again then.
        QTimer.singleShot(0, self, self._fit_messages_height)
        set_screen_tab_order(self)

    def _fit_messages_height(self) -> None:
        """Make the messages tall enough for every row, up to the most rows.

        Rows are measured as laid out (a ``Line N`` button makes a row
        taller), so the last one is not cut off where the list need not
        scroll.
        """

        least, most = self._messages_rows_height
        # Polished first, so the rows measure with their styled fonts and padding.
        for widget in self._messages_widget.findChildren(QWidget):
            widget.ensurePolished()
        self._messages_layout.invalidate()
        self._messages_layout.activate()
        content = self._messages_widget.sizeHint().height()
        if self._messages:
            most = max(most, round(content / len(self._messages) * _MESSAGE_ROWS[1]))
        self._messages_area.setMaximumHeight(most)
        self._messages_area.setMinimumHeight(max(least, min(most, content)))

    def _add_message_row(
        self,
        grid: QGridLayout,
        row: int,
        message: _Message,
        *,
        target: _FixTarget | None = None,
    ) -> None:
        """Lay out one message: kind, ``Line N`` button, text and its button, in columns.

        ``target`` names the text the message's fix changes, so its button
        makes this message's own fix.
        """

        parent = grid.parentWidget()
        kind = QLabel(_KIND_LABELS[message.kind], parent)
        {"error": style_error_text, "warning": style_warning_text, "note": style_hint_text}[
            message.kind
        ](kind)
        grid.addWidget(kind, row, 0)
        if message.line:
            go = QPushButton(f"Line {message.line}", parent)
            go.setToolTip(f"Move the cursor to line {message.line}.")
            go.clicked.connect(lambda *_, line=message.line: self._editor.go_to_line(line))
            grid.addWidget(go, row, 1)
        # Text and its button share the text column: the button follows the
        # text, and the spare width goes after the button. The text grows to
        # one line when there is room and wraps when there is not.
        line = QHBoxLayout()
        text = QLabel(message.text, parent)
        text.setTextFormat(Qt.TextFormat.PlainText)
        text.setWordWrap(True)
        text.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        frame = text.contentsMargins()
        text.setMaximumWidth(
            text.fontMetrics().horizontalAdvance(message.text)
            + frame.left()
            + frame.right()
            + 2 * text.margin()
            + 2
        )
        line.addWidget(text, 1)
        button: QPushButton | None = None
        if message.fix is not None:
            button = QPushButton(message.fix_label, parent)
            button.setToolTip(
                f"Change the template as this {_KIND_LABELS[message.kind].lower()} suggests."
            )
            button.clicked.connect(lambda *_, target=target: self._apply_fix(target))
        elif message.action is not None:
            button = QPushButton(message.fix_label, parent)
            button.setToolTip("Review the values MuFinder can fill in.")
            button.clicked.connect(lambda *_, action=message.action: action())
        if button is not None:
            line.addWidget(button)
        line.addStretch(0)
        grid.addLayout(line, row, 2)

    def _apply_fix(self, target: _FixTarget | None) -> None:
        """Make the fix ``target`` names, worked out from the text as it is now.

        The messages lag typing by the refresh delay, so the fix is found
        again: on its own line if that line is unchanged, else by its line's
        text when lines typed above have moved it. A fix that can no longer
        be told apart from the others only refreshes.
        """

        text = self.template_text()
        fix = None if target is None else target.find(text)
        if fix is not None:
            self.apply_edits([fix])
        else:
            self.refresh()

    # ----------------------------------------------------------- text sources

    def _has_own_text(self) -> bool:
        """Whether the text holds something ``Reset`` or a load would discard."""

        text = self.template_text()
        return bool(text.strip()) and text != self._starting_text

    def _reset(self) -> None:
        if self._has_own_text() and not workflow_table_utils.confirm_destructive(
            self,
            self._reset_button.text(),
            "Discard the template text?",
            "The template goes back to the one this editor started from. Undo brings the "
            "text back while the editor is open.",
            accept_label=self._reset_button.text(),
        ):
            return
        self._offer_detection = False
        self._editor.replace_text(self._starting_text)
        self.refresh()

    def _load_from_file(self) -> None:
        if self._has_own_text() and not workflow_table_utils.confirm_destructive(
            self,
            "Load from file",
            "Discard the template text?",
            "The template is replaced by the file's text.",
            accept_label="Load from file",
        ):
            return
        path, _ = RememberedFileDialogs(self._settings, self).get_open_file_name(
            "Load job script template",
            "Shell scripts (*.sh);;All files (*)",
            TEMPLATE_FILE_CONTEXT,
        )
        if not path:
            return
        try:
            text = read_template_file(path)
        except (OSError, UnicodeDecodeError) as exc:
            QMessageBox.warning(
                self, "Template not loaded", f"MuFinder could not read {path}:\n{exc}"
            )
            return
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        self._editor.setPlainText(text)
        self._offer_detection = bool(detect_template_variables(text))
        self.refresh()

    # ---------------------------------------------------------------- close

    def accept(self) -> None:
        if validate_template_text(self.template_text()):
            self.refresh()
            return
        super().accept()

    def done(self, result: int) -> None:
        self._refresh_timer.stop()
        super().done(result)

    def reject(self) -> None:
        # A hidden editor (one being torn down) has no one to ask.
        changed = (
            self.isVisible()
            and not self._discard_confirmed
            and self.template_text() != self._opening_text
        )
        if changed and not (
            workflow_table_utils.confirm_destructive(
                self,
                "Discard changes",
                "Discard your changes to the template?",
                accept_label="Discard changes",
                reject_label="Keep editing",
            )
        ):
            return
        super().reject()

    # ---------------------------------------------------------------- views

    def _sync_scroll(self, other: TemplateTextView, value: int) -> None:
        """Scroll ``other`` to the same line, so the panes stay side by side."""

        if self._syncing_scroll:
            return
        self._syncing_scroll = True
        try:
            other.verticalScrollBar().setValue(value)
        finally:
            self._syncing_scroll = False

    def _match_caption_heights(self) -> None:
        """Give the captions under both panes one height, so the panes stay level.

        A caption that wraps to more lines than the other would make its
        pane shorter, and the two panes' scroll ranges would then differ.
        """

        # A label's height for a width counts its own minimum, so measure the text.
        height = max(
            caption.fontMetrics()
            .boundingRect(
                QRect(0, 0, max(caption.contentsRect().width(), 1), 100_000),
                Qt.TextFlag.TextWordWrap,
                caption.text(),
            )
            .height()
            + caption.height()
            - caption.contentsRect().height()
            for caption in self._captions
        )
        for caption in self._captions:
            if caption.minimumHeight() != height:
                caption.setMinimumHeight(height)

    def _match_horizontal_bars(self) -> None:
        """Show a horizontal scroll bar on both panes when either is too wide.

        The panes then have viewports of the same height, so their vertical
        ranges agree and the last lines stay side by side.
        """

        views = (self._editor, self._preview)
        wide = any(view.horizontalScrollBar().maximum() > 0 for view in views)
        policy = (
            Qt.ScrollBarPolicy.ScrollBarAlwaysOn if wide else Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        for view in views:
            if view.horizontalScrollBarPolicy() != policy:
                view.setHorizontalScrollBarPolicy(policy)

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        super().changeEvent(event)
        if is_theme_change_event(event):
            self._editor.rehighlight()
            self._preview.rehighlight()
            self._on_variable_selected()
