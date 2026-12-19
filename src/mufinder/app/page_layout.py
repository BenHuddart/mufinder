"""The navigator's page stack, page headers and a job page's ``Run jobs`` box.

A page lays its content out with ``page_margins()`` and puts :class:`PageHeader`
first, so every page's title and subtitle sit at the same place. The title is
the page's navigator entry, read from the stage catalogue
(``mufinder.domain.workflows``) rather than typed again. A page that runs jobs
puts its run buttons in :func:`run_jobs_box`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.theme import (
    SPACING,
    card_margins,
    form_spacing,
    scaled_to_text,
    style_section_subtitle,
    style_section_title,
)

RUN_JOBS_TITLE = "Run jobs"
JOB_NAME_PREFIX_TEXT = "Job name prefix"

_Page = TypeVar("_Page", bound=QWidget)


class PageStack(QStackedWidget):
    """Build each page under its final parent so insertion avoids a subtree restyle.

    ``minimum_page_size`` sets a scaled minimum-size floor (in design pixels) so
    the main window keeps a stable minimum size before lazy workflow pages are
    constructed.
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        minimum_page_size: tuple[int, int] | None = None,
    ) -> None:
        super().__init__(parent)
        self._minimum_page_size = minimum_page_size

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API naming.
        hint = super().minimumSizeHint()
        if self._minimum_page_size is None:
            return hint
        width, height = self._minimum_page_size
        return hint.expandedTo(QSize(scaled_to_text(width), scaled_to_text(height)))

    def add_page(
        self, factory: Callable[[QWidget], _Page], *, before: QWidget | None = None
    ) -> _Page:
        page = factory(self)
        if before is None:
            self.addWidget(page)
        else:
            self.insertWidget(self.indexOf(before), page)
        return page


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


def run_jobs_box(
    buttons: Sequence[QPushButton],
    *,
    name_prefix: QLineEdit | None = None,
    leading: Sequence[QWidget] = (),
    below: Sequence[QWidget] = (),
    parent: QWidget | None = None,
) -> QGroupBox:
    """Return a job page's ``Run jobs`` box: its run ``buttons`` on the right of one row.

    ``name_prefix``, when the page names its jobs, takes the rest of the row with
    its ``Job name prefix`` label on the left. ``leading`` sits at the left of
    the row ahead of ``name_prefix`` or the stretch. ``below`` (a warning about
    the prefix) goes under the row. Tab goes through the row left to right.
    """

    box = QGroupBox(RUN_JOBS_TITLE, parent)
    layout = QVBoxLayout(box)
    layout.setContentsMargins(card_margins())
    layout.setSpacing(form_spacing())
    row = QHBoxLayout()
    row.setSpacing(form_spacing())
    for widget in leading:
        row.addWidget(widget)
    if name_prefix is not None:
        label = QLabel(JOB_NAME_PREFIX_TEXT, box)
        label.setBuddy(name_prefix)
        row.addWidget(label)
        row.addWidget(name_prefix, 1)
    else:
        row.addStretch(1)
    for button in buttons:
        row.addWidget(button)
    layout.addLayout(row)
    for widget in below:
        layout.addWidget(widget)
    return box
