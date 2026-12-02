"""Labels and a combo box that elide or wrap instead of clipping or widening."""

from __future__ import annotations

from collections.abc import Callable
import re

from PySide6.QtCore import QSize, Qt, QTextBoundaryFinder
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QComboBox,
    QLabel,
    QStyle,
    QStyleOptionComboBox,
    QStylePainter,
    QWidget,
)

#: A point where a line may break, drawn as nothing.
ZERO_WIDTH_SPACE = "\u200b"


def breakable(text: str, fits: Callable[[str], bool]) -> str:
    """Return ``text`` with break points inside each word that ``fits`` rejects.

    A word-wrapped label breaks a line only between words, so a word too long
    for one line runs past the label's edge. Each word for which ``fits`` is
    false gets a :data:`ZERO_WIDTH_SPACE` between its characters, so it wraps
    inside itself; every other word stays whole and moves to the next line
    instead. A character drawn from several code points (a letter and its
    accent, an emoji sequence, a flag) is never split. Words are split at the
    spaces a label breaks at, so a run joined by a no-break space is measured
    whole. The spacing between words is kept as it is.
    """

    return re.sub(
        r"[^ \t\r\n]+",
        lambda word: (
            word.group(0)
            if fits(word.group(0))
            else ZERO_WIDTH_SPACE.join(_characters(word.group(0)))
        ),
        text,
    )


def _characters(word: str) -> list[str]:
    """Split ``word`` into the characters a reader sees (grapheme clusters)."""

    # Qt counts UTF-16 code units; Python indexes code points.
    units = [0]
    for point in word:
        units.append(units[-1] + (2 if ord(point) > 0xFFFF else 1))
    point_at = {unit: index for index, unit in enumerate(units)}
    finder = QTextBoundaryFinder(QTextBoundaryFinder.BoundaryType.Grapheme, word)
    characters: list[str] = []
    start = 0
    while (boundary := finder.toNextBoundary()) != -1:
        end = point_at[boundary]
        characters.append(word[start:end])
        start = end
    return characters


class ElidingLabel(QLabel):
    """Single-line label that elides with an ellipsis instead of widening its parent.

    A plain ``QLabel`` reports its whole text as its minimum width, so a long
    text would stop whatever holds it from shrinking. ``text()`` still returns
    the full text, always shown as plain text. With word wrap on, it is a plain
    wrapping ``QLabel``. The ellipsis goes at the end unless ``elide_mode`` says
    otherwise; a path keeps both its ends with ``ElideMiddle``.
    """

    def __init__(
        self,
        text: str = "",
        parent: QWidget | None = None,
        *,
        elide_mode: Qt.TextElideMode = Qt.TextElideMode.ElideRight,
    ) -> None:
        super().__init__(text, parent)
        self._elide_mode = elide_mode
        # Eliding paints the characters as they are; wrapping must not read them as HTML.
        self.setTextFormat(Qt.TextFormat.PlainText)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API naming.
        hint = super().minimumSizeHint()
        return hint if self.wordWrap() else QSize(0, hint.height())

    def displayed_text(self) -> str:
        """Return the text as painted: whole if it fits or wraps, else elided."""

        if self.wordWrap():
            return self.text()
        return self.fontMetrics().elidedText(
            self.text(), self._elide_mode, self.contentsRect().width()
        )

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        if self.wordWrap():
            super().paintEvent(event)
            return
        rect = self.contentsRect()
        text = self.displayed_text()
        painter = QPainter(self)
        self.style().drawItemText(
            painter,
            rect,
            int(self.alignment()),
            self.palette(),
            self.isEnabled(),
            text,
            self.foregroundRole(),
        )


class ElidingComboBox(QComboBox):
    """Combo box whose current text ends in an ellipsis when it does not fit.

    Qt clips a long current text at the edit field, part-way through a letter.
    ``currentText()`` still returns the full text; :meth:`displayed_text` is what
    is painted. The width stays whatever the size-adjust policy gives, so use
    ``AdjustToMinimumContentsLengthWithIcon`` to stop a long item widening the
    parent, and put the full text somewhere reachable such as the tooltip.
    """

    def _style_option(self) -> QStyleOptionComboBox:
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        return option

    def displayed_text(self) -> str:
        """Return the current text as painted: whole if it fits, else elided."""

        option = self._style_option()
        field = self.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox,
            option,
            QStyle.SubControl.SC_ComboBoxEditField,
            self,
        )
        return self.fontMetrics().elidedText(
            option.currentText, Qt.TextElideMode.ElideRight, field.width()
        )

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        del event
        painter = QStylePainter(self)
        option = self._style_option()
        painter.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, option)
        option.currentText = self.displayed_text()
        painter.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, option)
