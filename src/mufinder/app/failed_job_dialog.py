"""Say why failed or stopped jobs did not finish, and offer what to do next.

Opened by the dashboard's ``Inspect`` and a workflow table's ``Inspect
Failure``. For one job the dialog shows, in order, its headline (see
:func:`~mufinder.services.failure_diagnosis.failure_headline`), its facts as
label and value rows, what to do next, and a ``Details`` section collapsed at
first. For several jobs it lists the jobs under each headline, and ``Details``
holds each job's report under its name. The dialog performs no I/O beyond
opening the output folder: the caller builds the reports (in
:mod:`mufinder.services.failure_diagnosis`) and acts on
:meth:`FailedJobDialog.action`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import StrEnum
from pathlib import Path

import shiboken6
from PySide6.QtCore import QSize, QTimer, Qt
from PySide6.QtGui import QFontDatabase, QTextOption
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.icons import disclosure_icon
from mufinder.app.screen_utils import available_screen_area, clamp_to_screen
from mufinder.app.theme import (
    SPACING,
    form_spacing,
    reading_scroll_area,
    style_hint_text,
    style_section_title,
)
from mufinder.domain.text import plural, quote_control
from mufinder.services.failure_diagnosis import FailedJobReport, group_reports_by_headline

#: Job lines listed under one cause before the rest are counted.
JOB_LINES_PER_CAUSE = 8

#: Job lines listed under all causes together, so that many jobs with
#: different causes still fit the screen; causes past it are counted.
JOB_LINES_IN_ALL = 12

#: Causes listed for several jobs; the jobs with other causes are counted.
CAUSES_SHOWN = 6

#: Characters of a cause shown above its jobs; the whole of it is in Details.
CAUSE_CHARACTERS = 70

DETAILS_TEXT = "Details"

# The list of jobs takes spare height before open details do, up to its full
# height (its maximum), so it scrolls only when the screen is too short for both.
_LIST_STRETCH = 100
RESUBMIT_TEXT = "Resubmit…"
CONTINUE_RELAXATION_TEXT = "Continue relaxation…"
OPEN_FOLDER_TEXT = "Open folder"


class FailedJobAction(StrEnum):
    """The follow-up the user chose; the dialog closes on either."""

    RESUBMIT = "resubmit"
    CONTINUE_RELAXATION = "continue_relaxation"


def failure_title(reports: Sequence[FailedJobReport]) -> str:
    """Return ``"<label> failed"`` for one job, ``"3 jobs stopped"`` for several."""

    statuses = {report.status for report in reports}
    if statuses == {"stopped"}:
        verb = "stopped"
    elif statuses == {"failed"}:
        verb = "failed"
    else:
        verb = "failed or stopped"
    if len(reports) == 1:
        return f"{reports[0].label} {verb}"
    return f"{plural(len(reports), 'job')} {verb}"


class FailedJobDialog(QDialog):
    """Headline, facts, next steps and details for failed jobs, with the next actions.

    ``can_resubmit`` offers ``Resubmit…`` and ``can_continue`` offers
    ``Continue relaxation…``; either closes the dialog with that
    :meth:`action`. ``Open Folder`` is offered for one job whose output folder
    exists and calls ``open_folder`` without closing the dialog.
    """

    def __init__(
        self,
        reports: Sequence[FailedJobReport],
        *,
        can_resubmit: bool,
        can_continue: bool,
        open_folder: Callable[[Path], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if not reports:
            raise ValueError("FailedJobDialog needs at least one report")
        self._reports = list(reports)
        self._action: FailedJobAction | None = None
        self.setWindowTitle("Failed job" if len(reports) == 1 else "Failed jobs")
        self.setMinimumWidth(480)

        layout = QVBoxLayout(self)
        self._job_list: QScrollArea | None = None
        title = QLabel(failure_title(self._reports))
        style_hint_text(title)
        layout.addWidget(title)
        if len(self._reports) == 1:
            self._add_single_job(layout, self._reports[0])
        else:
            self._add_job_groups(layout)

        self._details_toggle: QToolButton | None = None
        self._details_view: QPlainTextEdit | None = None
        details = self._details_text()
        if details:
            self._add_details(layout, details)

        # Made with its parent: a box made without one and adopted by the layout later
        # can leave its added buttons out of the dialog's Tab path.
        buttons = QDialogButtonBox(self)
        self.resubmit_button: QPushButton | None = None
        self.continue_button: QPushButton | None = None
        self.open_folder_button: QPushButton | None = None
        if can_resubmit:
            self.resubmit_button = buttons.addButton(
                RESUBMIT_TEXT, QDialogButtonBox.ButtonRole.ActionRole
            )
            self.resubmit_button.clicked.connect(lambda: self._finish(FailedJobAction.RESUBMIT))
        if can_continue:
            self.continue_button = buttons.addButton(
                CONTINUE_RELAXATION_TEXT, QDialogButtonBox.ButtonRole.ActionRole
            )
            self.continue_button.clicked.connect(
                lambda: self._finish(FailedJobAction.CONTINUE_RELAXATION)
            )
        folder = self._reports[0].output_directory if len(self._reports) == 1 else None
        if folder is not None:
            self.open_folder_button = buttons.addButton(
                OPEN_FOLDER_TEXT, QDialogButtonBox.ButtonRole.ActionRole
            )
            self.open_folder_button.setToolTip(f"Open {folder} in the file manager.")
            self.open_folder_button.clicked.connect(lambda: open_folder(folder))
        self.close_button = buttons.addButton(QDialogButtonBox.StandardButton.Close)
        self.close_button.setDefault(True)
        buttons.rejected.connect(self.reject)
        for button in buttons.buttons():
            button.setAccessibleName(button.text().replace("&", "").rstrip("…"))
        # Spare height goes below the text, not between its lines; once the
        # details are shown they take the spare height instead.
        self._spacer_index = layout.count()
        layout.addStretch(self._spare_stretch(details_shown=False))
        layout.addWidget(buttons)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt override
        """Size the dialog for its wrapped text at its real width, never taller than the screen."""

        width = max(self.minimumWidth(), super().sizeHint().width())
        return QSize(width, self._fitted_height(width))

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        self._fit_to_screen()
        # A window manager may report the real frame height right after Show;
        # settle once the event loop runs so the frame never overflows the screen.
        QTimer.singleShot(0, self, self._fit_to_screen)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().resizeEvent(event)
        # A narrower dialog wraps the text onto more lines.
        self._fit_minimum_height()

    def moveEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().moveEvent(event)
        # On X11/GNOME the window manager may attach the title-bar frame after Show
        # and deliver a Move event; re-fit if the frame now exceeds the screen.
        screen = self.screen()
        if (
            self.isVisible()
            and screen is not None
            and self.frameGeometry().height() > available_screen_area(screen).height()
        ):
            self._fit_to_screen()

    def _fit_to_screen(self) -> None:
        if not (shiboken6.isValid(self) and self.isVisible()):
            return
        self._fit_minimum_height()
        clamp_to_screen(self)

    def _fitted_height(self, width: int) -> int:
        """Return the height needed at ``width``, capped at the screen's available height."""

        needed = self._natural_height(width)
        screen = self.screen()
        if screen is not None:
            # The title bar and frame share the screen with the dialog's contents.
            frame = self.frameGeometry().height() - self.height()
            needed = min(needed, max(1, available_screen_area(screen).height() - frame))
        return needed

    def _fit_minimum_height(self) -> None:
        """Keep room for the wrapped text at the current width, so lines never overlap.

        Never more than the screen's height less the window frame, so the
        buttons stay reachable on a short screen or at a large text scale.
        """

        self.setMinimumHeight(self._fitted_height(self.width()))

    def _spare_stretch(self, *, details_shown: bool) -> int:
        """Return the stretch of the space above the buttons.

        It takes the spare height only while nothing else wants it: open
        details take it, and so does a list of jobs up to its full height.
        """

        return 0 if details_shown or self._job_list is not None else 1

    def _natural_height(self, width: int) -> int:
        """Return the height that shows all the text at ``width`` without scrolling."""

        layout = self.layout()
        if self._job_list is None:
            return layout.totalHeightForWidth(width)
        area = self._job_list
        wanted = _list_height(area)
        # Capped at what the list needs, so spare height goes below it, not into it.
        area.setMaximumHeight(wanted)
        # Never narrower than its lines, with room for the scroll bar it may show,
        # so it never scrolls sideways.
        area.setMinimumWidth(_list_width(area))
        # The rest of the dialog wraps no text, so its height is its size hint.
        item = layout.itemAt(layout.indexOf(area))
        given = max(item.sizeHint().height(), item.minimumSize().height())
        return layout.sizeHint().height() - given + wanted

    def action(self) -> FailedJobAction | None:
        """Return the follow-up chosen, or ``None`` when the dialog was closed."""

        return self._action

    def _finish(self, action: FailedJobAction) -> None:
        self._action = action
        self.accept()

    def _add_single_job(self, layout: QVBoxLayout, report: FailedJobReport) -> None:
        headline = _wrapped_label(report.headline)
        style_section_title(headline)
        headline.setAccessibleName(f"Cause: {report.headline}")
        layout.addWidget(headline)
        if report.facts:
            facts = QGridLayout()
            facts.setHorizontalSpacing(SPACING.md)
            facts.setVerticalSpacing(form_spacing())
            facts.setColumnStretch(1, 1)
            # A label stays level with the first line of a value that wraps.
            top = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
            for row, (name, value) in enumerate(report.facts):
                label = QLabel(name)
                style_hint_text(label)
                facts.addWidget(label, row, 0, top)
                facts.addWidget(_wrapped_label(value), row, 1)
            layout.addSpacing(SPACING.sm)
            layout.addLayout(facts)
        if report.next_steps:
            layout.addSpacing(SPACING.sm)
            if report.next_steps_lead:
                layout.addWidget(_wrapped_label(report.next_steps_lead))
            layout.addWidget(_wrapped_label("\n".join(f"• {step}" for step in report.next_steps)))

    def _add_job_groups(self, outer: QVBoxLayout) -> None:
        # The list gives way and scrolls on a screen too short for it, so the
        # title, Details and the buttons stay in view; it never scrolls where
        # the whole list fits (see _list_height).
        area = reading_scroll_area(self)
        area.setAccessibleName("Failed jobs by cause")
        area.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Ignored)
        area.setMinimumHeight(2 * self.fontMetrics().lineSpacing())
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget(area)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        area.setWidget(content)
        outer.addWidget(area, _LIST_STRETCH)
        self._job_list = area
        groups = group_reports_by_headline(self._reports)
        budget = JOB_LINES_IN_ALL
        shown_groups = 0
        for headline, reports in groups[:CAUSES_SHOWN]:
            if budget <= 0:
                break
            # One line each, cut to length: the list's height never depends on its width.
            cause = _plain_label(_shortened(headline, CAUSE_CHARACTERS))
            font = cause.font()
            font.setBold(True)
            cause.setFont(font)
            layout.addSpacing(SPACING.xs)
            layout.addWidget(cause)
            shown = reports[: min(JOB_LINES_PER_CAUSE, budget)]
            budget -= len(shown)
            shown_groups += 1
            lines = [f"• {report.label}" for report in shown]
            hidden = len(reports) - len(shown)
            if hidden > 0:
                lines.append(f"…and {plural(hidden, 'more job')}")
            layout.addWidget(_plain_label("\n".join(lines)))
        others = sum(len(reports) for _headline, reports in groups[shown_groups:])
        if others:
            rest = _plain_label(
                f"…and {plural(others, 'more job')} with other causes, "
                f"listed under {quote_control(DETAILS_TEXT)}"
            )
            style_hint_text(rest)
            layout.addSpacing(SPACING.xs)
            layout.addWidget(rest)
        layout.addStretch(1)

    def _details_text(self) -> str:
        if len(self._reports) == 1:
            return _sections_text(self._reports[0].details)
        # Several jobs list only their labels above, so each job's whole
        # report is in Details under its name.
        return "\n\n".join(_job_details_text(report) for report in self._reports)

    def _add_details(self, layout: QVBoxLayout, text: str) -> None:
        toggle = QToolButton(self)
        toggle.setText(DETAILS_TEXT)
        toggle.setAccessibleName("Show details")
        toggle.setCheckable(True)
        toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toggle.setIcon(disclosure_icon(False))
        toggle.setAutoRaise(True)

        view = QPlainTextEdit()
        view.setReadOnly(True)
        view.setAccessibleName(DETAILS_TEXT)
        # Lines wrap at the view's width, a long path anywhere, so nothing scrolls sideways.
        view.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        view.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        view.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        view.setPlainText(text)
        view.setMinimumHeight(220)
        view.setVisible(False)

        def show_details(shown: bool) -> None:
            toggle.setIcon(disclosure_icon(shown))
            view.setVisible(shown)
            layout.setStretch(self._spacer_index, self._spare_stretch(details_shown=shown))
            width = (
                max(self.width(), self.minimumWidth())
                if self.isVisible()
                else self.sizeHint().width()
            )
            height = self._fitted_height(width)
            self.setMinimumHeight(height)
            self.resize(width, height)
            # Opening the details grows the dialog downwards; keep all of it on screen.
            if self.isVisible():
                clamp_to_screen(self)

        toggle.toggled.connect(show_details)
        layout.addSpacing(SPACING.sm)
        layout.addWidget(toggle)
        layout.addWidget(view, 1)
        self._details_toggle = toggle
        self._details_view = view

    @property
    def details_toggle(self) -> QToolButton | None:
        """The ``Details`` disclosure button, ``None`` when there is nothing to show."""

        return self._details_toggle

    @property
    def details_view(self) -> QPlainTextEdit | None:
        """The read-only details, ``None`` when there is nothing to show."""

        return self._details_view


def _list_width(area: QScrollArea) -> int:
    """Return the width ``area`` needs to show its lines whole beside a vertical scroll bar."""

    gutter = area.viewportMargins()
    frame = 2 * area.frameWidth()
    scroll_bar = area.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent, None, area)
    return area.widget().sizeHint().width() + gutter.left() + gutter.right() + frame + scroll_bar


def _list_height(area: QScrollArea) -> int:
    """Return the height ``area`` needs to show all of its content."""

    gutter = area.viewportMargins()
    frame = 2 * area.frameWidth()
    return area.widget().sizeHint().height() + gutter.top() + gutter.bottom() + frame


def _sections_text(sections: Sequence[tuple[str, str]]) -> str:
    """Return ``(label, text)`` sections as plain text, each text under its label."""

    return "\n\n".join(f"{label}\n{text}" for label, text in sections)


def _job_details_text(report: FailedJobReport) -> str:
    """Return one job's whole report as plain text, for the details of several jobs."""

    summary = [report.headline, *(f"{name}: {value}" for name, value in report.facts)]
    if report.next_steps_lead:
        summary.append(report.next_steps_lead)
    summary.extend(f"• {step}" for step in report.next_steps)
    parts = [f"=== {report.label} ===\n" + "\n".join(summary)]
    if report.details:
        parts.append(_sections_text(report.details))
    return "\n\n".join(parts)


def _shortened(text: str, limit: int) -> str:
    """Return ``text`` cut to at most ``limit`` characters, ending in ``…`` when cut."""

    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _wrapped_label(text: str) -> QLabel:
    label = _plain_label(text)
    label.setWordWrap(True)
    return label


def _plain_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label
