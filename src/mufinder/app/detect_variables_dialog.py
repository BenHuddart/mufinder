"""The review list of values a job script template could fill in.

``DetectVariablesDialog`` shows the suggestions of
:func:`mufinder.services.script_template_detect.detect_template_variables`,
one row each: a tick box, the line, the line before and after the change and
why. The template editor opens it from ``Detect variables…`` and applies the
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

#: The dialog's starting width and the most rows it shows before scrolling.
_DEFAULT_WIDTH = 860
_SHOWN_ROWS = 8


def _tinted(text: str, colour: str) -> str:
    return f'<span style="background-color:{colour}">{html.escape(text)}</span>'


def change_html(suggestion: TemplateSuggestion) -> str:
    """The line before and after ``suggestion`` as rich text, the changed parts tinted.

    The replaced value gets the preview's filled-in tint and ``{{name}}`` the
    editor's variable tint, so the review reads like the editor beside it.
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
    return f'<span style="white-space:pre">{before} → {after}</span>'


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
        """Start wide enough for typical lines and tall enough for a few rows."""

        shown = min(len(self._suggestions), _SHOWN_ROWS)
        row_height = rows.sizeHint().height() // max(1, len(self._suggestions))
        # Room for the sideways bar a long line brings, so it covers no row.
        frame = self._area.frameWidth() * 2 + self._area.horizontalScrollBar().sizeHint().height()
        self._area.setMinimumHeight(min(rows.sizeHint().height(), row_height * shown) + frame)
        self.resize(max(_DEFAULT_WIDTH, self.sizeHint().width()), self.sizeHint().height())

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
