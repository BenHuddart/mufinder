"""The parts every navigator page shares: its header.

A page lays its content out with ``page_margins()`` and puts :class:`PageHeader`
first, so every page's title and subtitle sit at the same place. The title is
the page's navigator entry, read from the stage catalogue
(``mufinder.domain.workflows``) rather than typed again.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from mufinder.app.theme import SPACING, style_section_subtitle, style_section_title


class PageHeader(QWidget):
    """A page's title over its subtitle, with an optional widget on the right.

    The text sits at the top of the header however tall the page makes it, so
    a page that has little to show keeps its title at the top. ``trailing`` (a project-defaults strip,
    a row of controls) is aligned with the top of the title.
    """

    def __init__(
        self,
        title: str,
        subtitle: str = "",
        *,
        trailing: QWidget | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("pageHeader")

        self.title_label = QLabel(title, self)
        style_section_title(self.title_label)
        self.subtitle_label = QLabel(subtitle, self)
        self.subtitle_label.setWordWrap(True)
        style_section_subtitle(self.subtitle_label)
        self.subtitle_label.setVisible(bool(subtitle))

        # The title's line already leaves room under it, so the subtitle follows with no gap.
        text = QVBoxLayout()
        text.setContentsMargins(0, 0, 0, 0)
        text.setSpacing(0)
        text.addWidget(self.title_label)
        text.addWidget(self.subtitle_label)
        # Height the header has to spare (beside a taller trailing widget) goes to the
        # subtitle, or to the title when there is none; both draw their text at the top.
        for label in (self.title_label, self.subtitle_label):
            label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        policy = self.subtitle_label.sizePolicy()
        policy.setVerticalStretch(1)
        self.subtitle_label.setSizePolicy(policy)

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(SPACING.md)
        row.addLayout(text, 1)
        if trailing is not None:
            row.addWidget(trailing, 0, Qt.AlignmentFlag.AlignTop)

    def set_subtitle(self, subtitle: str) -> None:
        """Show ``subtitle`` under the title, or no subtitle when it is empty."""

        self.subtitle_label.setText(subtitle)
        self.subtitle_label.setVisible(bool(subtitle))
