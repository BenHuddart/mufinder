"""The review list of values a job script template could fill in.

``DetectVariablesDialog`` shows the suggestions of
:func:`mufinder.services.script_template_detect.detect_template_variables`,
one row each: a tick box, the line, the line before the change above the line
after it, and why. The template editor opens it from ``Detect variables…`` and applies the
ticked rows itself, so the dialog changes no text.
"""

from __future__ import annotations

from collections.abc import Sequence
import html

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.theme import (
    controls_scroll_area,
    is_theme_change_event,
    style_hint_text,
    template_editor_colours,
)
from mufinder.domain.text import plural
from mufinder.services.script_template_detect import TemplateSuggestion

#: The dialog's narrowest starting width and the most rows it shows before scrolling.
_DEFAULT_WIDTH = 860
_SHOWN_ROWS = 8
#: The fewest rows the list keeps room for at the dialog's smallest.
_LEAST_ROWS = 3
#: The longest line, in characters, the dialog widens to show without scrolling sideways.
_WIDEST_SHOWN_LINE = 100


def _tinted(text: str, colour: str) -> str:
    return f'<span style="background-color:{colour}">{html.escape(text)}</span>'


def change_html(suggestion: TemplateSuggestion) -> str:
    """The line before ``suggestion`` above the line after, as rich text, the changed parts tinted.

    Both lines are kept as written and start in one column, so in a fixed
    font the replaced value sits above its ``{{name}}``. The value gets the
    preview's filled-in tint and ``{{name}}`` the editor's variable tint, so
    the review reads like the editor beside it.
    """

    colours = template_editor_colours()
    line, start, end = suggestion.line_before.rstrip("\r"), suggestion.start, suggestion.end
    before = (
        html.escape(line[:start])
        + _tinted(suggestion.original, colours.value_fill)
        + html.escape(line[end:])
    )
    after = (
        html.escape(line[:start])
        + _tinted(suggestion.replacement, colours.variable_fill)
        + html.escape(line[end:])
    )
    paragraph = '<p style="margin:0; white-space:pre">{}</p>'
    return paragraph.format(before) + paragraph.format(after)


class DetectVariablesDialog(QDialog):
    """Tick which hard-coded values of a job script become ``{{name}}`` variables.

    Rows start ticked when the suggestion is ``preselected``. After ``Apply``,
    :meth:`chosen_suggestions` holds the ticked ones in reading order.
    """

    def __init__(
        self, suggestions: Sequence[TemplateSuggestion], parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._suggestions = tuple(suggestions)
        self.setWindowTitle("Detect variables")

        layout = QVBoxLayout(self)
        intro = QLabel(
            "Tick the values MuFinder should fill in. Ticked rows are the ones it is sure "
            "of; check the others before ticking them. Nothing changes until you click Apply, "
            "and Undo in the editor takes it all back.",
            self,
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self._area = controls_scroll_area(self, framed=True)
        self._area.setAccessibleName("Suggested changes")
        rows = QWidget(self._area)
        grid = QGridLayout(rows)
        grid.setColumnStretch(2, 1)
        self._boxes: list[QCheckBox] = []
        self._changes: list[QLabel] = []
        fixed = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        for row, suggestion in enumerate(self._suggestions):
            box = QCheckBox(rows)
            box.setChecked(suggestion.preselected)
            box.setAccessibleName(
                f"Line {suggestion.line}: {suggestion.original} → {suggestion.replacement}"
            )
            box.setToolTip(suggestion.reason)
            box.toggled.connect(self._update_apply)
            self._boxes.append(box)
            number = QLabel(f"Line {suggestion.line}", rows)
            number.setBuddy(box)
            change = QLabel(change_html(suggestion), rows)
            change.setTextFormat(Qt.TextFormat.RichText)
            change.setFont(fixed)
            self._changes.append(change)
            reason = QLabel(suggestion.reason, rows)
            reason.setWordWrap(True)
            style_hint_text(reason)
            cell = QVBoxLayout()
            cell.addWidget(change)
            cell.addWidget(reason)
            grid.addWidget(box, row, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(number, row, 1, Qt.AlignmentFlag.AlignTop)
            grid.addLayout(cell, row, 2)
        grid.setRowStretch(len(self._suggestions), 1)
        self._area.setWidget(rows)
        layout.addWidget(self._area, 1)

        buttons = QHBoxLayout()
        self._select_all = QPushButton("Select all", self)
        self._select_all.setAutoDefault(False)
        self._select_all.clicked.connect(lambda: self._tick_all(True))
        buttons.addWidget(self._select_all)
        self._select_none = QPushButton("Select none", self)
        self._select_none.setAutoDefault(False)
        self._select_none.clicked.connect(lambda: self._tick_all(False))
        buttons.addWidget(self._select_none)
        buttons.addStretch(1)
        self._button_box = QDialogButtonBox(self)
        self._apply = self._button_box.addButton("Apply", QDialogButtonBox.ButtonRole.AcceptRole)
        self._apply.setDefault(True)
        self._button_box.addButton(QDialogButtonBox.StandardButton.Cancel)
        self._button_box.accepted.connect(self.accept)
        self._button_box.rejected.connect(self.reject)
        buttons.addWidget(self._button_box)
        layout.addLayout(buttons)

        self._update_apply()
        self._fit_size(rows)
        # Enter applies straight away: some desktop themes (GTK's) let Enter
        # toggle a focused tick box, so the dialog opens on Apply instead.
        cancel = self._button_box.button(QDialogButtonBox.StandardButton.Cancel)
        (self._apply if self._apply.isEnabled() else cancel).setFocus(
            Qt.FocusReason.OtherFocusReason
        )

    def _fit_size(self, rows: QWidget) -> None:
        """Start wide enough for the lines and tall enough for up to ``_SHOWN_ROWS`` rows.

        The width shows every row whose line is at most ``_WIDEST_SHOWN_LINE``
        characters without a sideways scroll, never narrower than
        ``_DEFAULT_WIDTH`` and no wider than the screen.
        """

        # Polished first, so the rows measure in their styled fonts.
        for widget in (self, *self.findChildren(QWidget)):
            widget.ensurePolished()
        rows.layout().invalidate()
        rows.layout().activate()
        content = rows.sizeHint().height()
        row_height = content // max(1, len(self._suggestions))
        # Room for the sideways bar a long line brings, so it covers no row.
        frame = self._area.frameWidth() * 2 + self._area.horizontalScrollBar().sizeHint().height()
        least = min(content, row_height * _LEAST_ROWS) + frame
        self._area.setMinimumHeight(least)
        width = self._starting_width(rows)
        height = (
            self.sizeHint().height()
            - self._area.sizeHint().height()
            + min(content, row_height * _SHOWN_ROWS)
            + frame
        )
        screen = self.screen()
        if screen is not None:
            width = min(width, screen.availableGeometry().width())
            height = min(height, screen.availableGeometry().height())
        self.resize(width, max(height, self.minimumSizeHint().height()))

    def _starting_width(self, rows: QWidget) -> int:
        """The width that shows rows for lines up to ``_WIDEST_SHOWN_LINE`` characters whole."""

        # Each row as laid out, scaled down when the script's line is longer
        # than ``_WIDEST_SHOWN_LINE``: the label is measured, as the rich text
        # sets it wider than the font's own advance. A row whose line fits is
        # shown whole, its longer ``{{name}}`` line included.
        widths = [change.sizeHint().width() for change in self._changes]
        shown = [
            width * min(1.0, _WIDEST_SHOWN_LINE / max(1, len(suggestion.line_before.rstrip("\r"))))
            for width, suggestion in zip(widths, self._suggestions, strict=True)
        ]
        excess = max(widths, default=0) - round(max(shown, default=0))
        margins = self.layout().contentsMargins()
        wanted = (
            rows.sizeHint().width()
            - max(0, excess)
            + self._area.frameWidth() * 2
            + self._area.verticalScrollBar().sizeHint().width()
            + margins.left()
            + margins.right()
        )
        return max(_DEFAULT_WIDTH, self.sizeHint().width(), wanted)

    # --------------------------------------------------------------- public

    def suggestions(self) -> tuple[TemplateSuggestion, ...]:
        return self._suggestions

    def check_boxes(self) -> list[QCheckBox]:
        """The tick boxes, one per suggestion, in reading order."""

        return list(self._boxes)

    def apply_button(self) -> QPushButton:
        return self._apply

    def chosen_suggestions(self) -> list[TemplateSuggestion]:
        """The ticked suggestions, in reading order."""

        return [s for s, box in zip(self._suggestions, self._boxes, strict=True) if box.isChecked()]

    # ------------------------------------------------------------- behaviour

    def _tick_all(self, ticked: bool) -> None:
        for box in self._boxes:
            box.setChecked(ticked)

    def _update_apply(self) -> None:
        count = len(self.chosen_suggestions())
        self._apply.setText(f"Apply {plural(count, 'change')}" if count else "Apply")
        self._apply.setEnabled(bool(count))

    def accept(self) -> None:
        if not self.chosen_suggestions():
            return
        super().accept()

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        super().changeEvent(event)
        if is_theme_change_event(event):
            for suggestion, change in zip(self._suggestions, self._changes, strict=True):
                change.setText(change_html(suggestion))
