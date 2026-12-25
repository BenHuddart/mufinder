"""The Job Dashboard: the table of active and ended jobs, its actions and menus.

``JobDashboard`` is the content of the main window's Job Dashboard tray
(:mod:`mufinder.app.job_dashboard_tray`), which puts its ``Show dismissed`` box,
selection hint and job summary in the tray's header strip. It draws the jobs of
the open project, only those in the states it is filtered by when the summary's
counts are ticked (``set_state_filter``), keeps the running jobs' runtime cells
current, and offers each row's action buttons, the table's context menu and the
Delete and Backspace keys. It decides which action applies to which job and
confirms Cancel and Dismiss before anything happens; it never changes a job
itself. A confirmed action leaves as ``action_requested(kind,
job_ids)`` (or ``cancel_and_dismiss_requested`` for the Delete keys) for the
window to carry out (see :doc:`/job_lifecycle`, Dashboard).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Protocol
from html import escape
from uuid import UUID

from PySide6.QtCore import (
    QEvent,
    QObject,
    QPoint,
    QSignalBlocker,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QBrush, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QStyle,
    QStyleOptionButton,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QHeaderView,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mufinder.app import workflow_table_utils
from mufinder.app.geometry_progress_dialog import (
    STATUS_COLUMN_TOOLTIP,
    progress_status_text,
    progress_tooltip,
)
from mufinder.app.icons import icon
from mufinder.app.selection_snapshot import (
    RowControlsCell,
    RowControlsTable,
    SelectionSnapshotPushButton,
    resolve_target_keys,
)
from mufinder.app.theme import (
    SPACING,
    charge_badge_icon,
    current_palette,
    is_theme_change_event,
    muted_text_brush,
    scaled_to_text,
    status_brush,
    use_square_top_table_corners,
)
from mufinder.app.workflow_submission import (
    RESUBMITTABLE_JOB_STATES,
    job_charge_summary,
    job_confirmation_label,
    job_display_label,
)
from mufinder.app.workflow_table_utils import (
    KEYBOARD_MENU_ECHO,
    SelectionFeedback,
    WorkflowTableHeader,
    align_number_columns,
    asks_for_context_menu,
    blank_row_name,
    distribute_spare_column_width,
    name_row_control,
    partial_count_suffix,
    run_blocked_reason_for_rows,
    select_only_row,
)
from mufinder.castep_io.geometry_progress import GeometryProgress
from mufinder.domain.charge_states import (
    CHARGE_STATE_BADGES,
    muon_charge_state_label,
)
from mufinder.domain.enums import EndReason, JobActivity, JobStatus
from mufinder.domain.models import Job, as_aware_utc, utc_now
from mufinder.domain.text import plural, quote_control, wrap_tooltip_text
from mufinder.services.failure_diagnosis import failure_status_reason, failure_tooltip
from mufinder.services.job_monitoring import (
    active_submission_cut_off,
    awaits_cluster_answer,
    check_now_reason,
    job_scheduler_id_text,
    job_status_counts,
    job_status_word,
    job_where_text,
    jobs_in_states,
    offers_check_now,
    parse_scheduler_elapsed_seconds,
    last_check_message_text,
    last_check_source_text,
    unretrieved_output_note,
)
from mufinder.services.job_progress import JobProgressMonitor, job_reports_geometry_progress
from mufinder.services.project_document import ProjectDocument
from mufinder.services.source_candidates import job_charge_states
from mufinder.services.project_summary import job_stage_key, job_stage_name

#: The job states the dashboard lists.
VISIBLE_DASHBOARD_STATES = frozenset({JobStatus.ACTIVE, JobStatus.ENDED})


def _set_item_text(item: QTableWidgetItem, text: str) -> bool:
    """Set ``item``'s text only when it differs; return whether it was written."""

    if item.text() == text:
        return False
    item.setText(text)
    return True


def _set_item_tooltip(item: QTableWidgetItem, tooltip: str) -> None:
    """Set ``item``'s tooltip only when it differs."""

    if item.toolTip() != tooltip:
        item.setToolTip(tooltip)


def _set_item_foreground(item: QTableWidgetItem, brush: QBrush) -> None:
    """Set ``item``'s foreground brush only when it differs."""

    if item.foreground() != brush:
        item.setForeground(brush)


class JobRows(Protocol):
    """What the dashboard asks about the jobs' workflow rows (the jobs controller)."""

    def can_resubmit(self, job: Job) -> bool:
        """Whether ``Resubmit…`` can run the job's workflow row (it has one)."""

    def answering_rows_once(self) -> AbstractContextManager[object]:
        """A block in which :meth:`can_resubmit` reads each page's rows once, for a redraw."""

    def memory_field(self, job: Job) -> str:
        """The submission dialog's memory field on the job's cluster profile, or ``""``."""


@dataclass(frozen=True)
class JobDashboardDeps:
    """What the dashboard reads about jobs beyond the document, late-bound by its owner."""

    #: The open project, or ``None``.
    document: Callable[[], ProjectDocument | None]
    #: Why the job's status may be out of date, or ``None``.
    staleness: Callable[[Job, datetime], str | None]
    #: The jobs' workflow rows: whether ``Resubmit…`` applies, read once per redraw.
    job_rows: Callable[[], JobRows]
    #: The widget confirmations and prompts are parented to (the main window).
    dialog_parent: Callable[[], QWidget]


def _as_uuid(value: object) -> UUID | None:
    """``value`` as a job id, or ``None`` when it is not one."""

    try:
        return value if isinstance(value, UUID) else UUID(str(value))
    except (TypeError, ValueError, AttributeError):
        return None


#: Each action's label on a row button and in the context menu.
ACTION_TEXTS = {
    "cancel": "Cancel",
    "resubmit": "Resubmit…",
    "inspect": "Inspect…",
    "check_now": "Check now",
    "dismiss": "Dismiss",
}

#: The actions each of a row's three slots can show. Slot 0 runs or stops the
#: job, slot 1 looks at it and slot 2 dismisses it.
ROW_SLOTS: tuple[tuple[str, ...], ...] = (
    ("cancel", "resubmit"),
    ("inspect", "check_now"),
    ("dismiss",),
)

DISMISS_TOOLTIP = (
    f"Dismiss this job from the dashboard. {quote_control('Show dismissed')} lists it again."
)


class RowSlotButton(SelectionSnapshotPushButton):
    """One slot of a dashboard row, as wide as the widest action its slot can show.

    The buttons of a slot therefore line up down the table whatever each row
    shows, and a slot that shows nothing on a row keeps its space blank.
    """

    def __init__(self, slot_texts: Sequence[str]) -> None:
        super().__init__()
        self.slot_texts = tuple(slot_texts)
        #: The action the button runs now (a key of ``ACTION_TEXTS``).
        self.dashboard_action = ""
        policy = self.sizePolicy()
        policy.setHorizontalPolicy(QSizePolicy.Policy.Fixed)
        policy.setRetainSizeWhenHidden(True)
        self.setSizePolicy(policy)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API naming.
        hint = super().sizeHint()
        if not self.slot_texts:
            return hint
        # QPushButton's own measure, taken for each label the slot can show.
        option = QStyleOptionButton()
        self.initStyleOption(option)
        metrics = self.fontMetrics()
        width = hint.width() if self.text() else 0
        for text in self.slot_texts:
            option.text = text
            size = metrics.size(Qt.TextFlag.TextShowMnemonic, text)
            contents = self.style().sizeFromContents(
                QStyle.ContentsType.CT_PushButton, option, size, self
            )
            width = max(width, contents.width())
        return QSize(width, hint.height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API naming.
        return self.sizeHint()


class _JobLabelDelegate(QStyledItemDelegate):
    """Use the native decoration slot so text elision, selection and focus stay native."""

    CHARGE_ROLE = Qt.ItemDataRole.UserRole + 4

    def __init__(self, table: QWidget) -> None:
        super().__init__(table)
        self._icons: dict[tuple[str, str, str], tuple[QIcon, QSize]] = {}

    def initStyleOption(self, option: QStyleOptionViewItem, index) -> None:  # noqa: N802
        super().initStyleOption(option, index)
        charge = index.data(self.CHARGE_ROLE)
        if charge not in CHARGE_STATE_BADGES:
            return
        key = (current_palette().mode, option.font.key(), charge)
        if key not in self._icons:
            self._icons[key] = charge_badge_icon(charge, option.font)
        option.icon, option.decorationSize = self._icons[key]
        option.features |= QStyleOptionViewItem.ViewItemFeature.HasDecoration


class JobDashboard(QWidget):
    """The Job Dashboard dock's contents: the jobs table and its actions."""

    #: A confirmed action for jobs: ``(kind, job_ids)``. Kinds are ``cancel``,
    #: ``inspect``, ``check_now``, ``resubmit``, ``dismiss`` and ``open``.
    action_requested = Signal(str, object)
    #: Delete or Backspace, confirmed: ``(job_ids to cancel, job_ids to dismiss)``.
    cancel_and_dismiss_requested = Signal(object, object)
    #: ``Show dismissed`` was ticked or unticked.
    show_dismissed_toggled = Signal(bool)
    #: The listed jobs counted by state, ``(word, count)`` pairs, after each refresh.
    #: They count every listed job, whatever the state filter, and give each
    #: state the table is filtered by a pair even at count 0.
    summary_changed = Signal(object)
    #: The states the table is filtered by changed: the new ``state_filter()``.
    state_filter_changed = Signal(object)
    #: The height the rows need (``rows_height_hint``) may have changed: rows came
    #: or went, a row was resized, or the horizontal scroll bar showed or hid.
    rows_height_changed = Signal()

    LABEL_COLUMN = 0
    STAGE_COLUMN = 1
    STATUS_COLUMN = 2
    WHERE_COLUMN = 3
    JOB_ID_COLUMN = 4
    RUNTIME_COLUMN = 5
    CORES_COLUMN = 6
    ACTION_COLUMN = 7
    # Columns sized to their contents by fit_columns.
    CONTENT_SIZED_COLUMNS = (RUNTIME_COLUMN, CORES_COLUMN, ACTION_COLUMN)
    # The columns that share the spare width, and their shares; Job takes most.
    FLEX_COLUMN_WEIGHTS = {
        LABEL_COLUMN: 3,
        STAGE_COLUMN: 1,
        STATUS_COLUMN: 1,
        WHERE_COLUMN: 1,
        JOB_ID_COLUMN: 1,
    }
    # The most width a status asks for, at the designed text size: enough for
    # ``failed · SCF did not converge in 100 cycles``. A longer reason is
    # shortened with ``…`` unless spare width reaches it; its tooltip has it in full.
    STATUS_MAXIMUM_WIDTH = 320
    # The status item's record of whether it carries the stale icon.
    _STALE_ROLE = Qt.ItemDataRole.UserRole + 1
    # The status item's canonical status word (without any " · detail" suffix).
    _STATUS_WORD_ROLE = Qt.ItemDataRole.UserRole + 2
    # The label item's record of whether its job is dismissed.
    _DISMISSED_ROLE = Qt.ItemDataRole.UserRole + 3

    #: Context-menu entries, before the final "Open in <stage>".
    MENU_ACTIONS = tuple(
        (ACTION_TEXTS[kind], kind)
        for kind in ("cancel", "inspect", "check_now", "resubmit", "dismiss")
    )

    def __init__(
        self,
        deps: JobDashboardDeps,
        progress: JobProgressMonitor,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._deps = deps
        self._progress = progress
        # Whether the dock is actually visible to the user. Driven by the dock's
        # visibilityChanged, which (unlike isHidden()) also reports False on
        # window minimize / tabbed-dock obscuring. Defaults True so an as-yet-
        # unshown window still arms the timer.
        self._visible_to_user = True
        # True while _sync_rows reconciles the rows.
        self._syncing = False
        # Per cluster job: the scheduler's elapsed seconds and when the check
        # that reported them ran (``None`` when it gave no time).
        self._cluster_elapsed_by_job: dict[UUID, tuple[int, datetime | None]] = {}
        # The status words the table is filtered by, in the summary's order; none lists all.
        self._state_filter: tuple[str, ...] = ()
        # The ids of the jobs currently listed by the dashboard (before state filtering).
        self._listed_job_ids: frozenset[UUID] = frozenset()

        self.runtime_timer = QTimer(self)
        self.runtime_timer.setInterval(1000)
        self.runtime_timer.timeout.connect(self.refresh_runtime_cells)

        self._charges: dict[UUID, str] = {}
        self.table = RowControlsTable(0, 8)
        self.table.setHorizontalHeader(WorkflowTableHeader(self.table))
        self.table.setItemDelegateForColumn(self.LABEL_COLUMN, _JobLabelDelegate(self.table))
        # Named, as every table is, after the title of what holds it: the tray.
        self.table.setAccessibleName("Job Dashboard")
        self.table.setHorizontalHeaderLabels(
            ["Job", "Stage", "Status", "Where", "Job ID", "Runtime", "Cores", "Action"]
        )
        align_number_columns(self.table, (self.RUNTIME_COLUMN, self.CORES_COLUMN))
        self.table.horizontalHeaderItem(self.STATUS_COLUMN).setToolTip(STATUS_COLUMN_TOOLTIP)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        # A column wider than the viewport (a very long label) scrolls by pixels,
        # so its end can be reached.
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.doubleClicked.connect(self._on_double_clicked)
        use_square_top_table_corners(self.table)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self.open_context_menu)
        # The context-menu key and Shift+F10 open the menu on the current row,
        # from the table or from a row's buttons (see eventFilter), once per key.
        self.table.installEventFilter(self)
        self.table.verticalHeader().sectionResized.connect(
            lambda *_args: self.rows_height_changed.emit()
        )
        self.table.horizontalScrollBar().installEventFilter(self)
        # Shown only while two or more rows are selected; it is what tells the
        # user a row button acts on them all. The tray's header strip holds it.
        self.selection_hint = QLabel("", self)
        self.selection_hint.setObjectName("hintText")
        self.selection_hint.setContentsMargins(SPACING.sm, 0, SPACING.sm, 0)
        self.selection_hint.hide()
        self._selection_feedback = SelectionFeedback(
            self.table,
            multi_row_hint=self.selection_hint,
            multi_row_hint_text=lambda count: (
                f"{count} selected · row actions apply to all selected"
            ),
        )
        self._configure_columns()
        # The runtime tick updates only the rows in view, so bring rows that
        # scroll into view current at once rather than on the next tick.
        self.table.verticalScrollBar().valueChanged.connect(
            lambda _value: self.refresh_runtime_cells()
        )

        # The tray's header strip holds it, so it stays usable while the tray is collapsed.
        self.show_dismissed_box = QCheckBox("Show dismissed", self)
        self.show_dismissed_box.setAccessibleName("Show dismissed jobs")
        self.show_dismissed_box.setToolTip(
            "Show the jobs dismissed from the dashboard, greyed, with their actions."
        )
        self.show_dismissed_box.toggled.connect(self.show_dismissed_toggled)

        # The tray sets the table's height from rows_height_hint, and lets it be
        # dragged down to nothing, so the table asks for no minimum height.
        policy = self.table.sizePolicy()
        policy.setVerticalPolicy(QSizePolicy.Policy.Ignored)
        self.table.setSizePolicy(policy)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.table, 1)

        self.delete_shortcut: QShortcut | None = None
        self.backspace_shortcut: QShortcut | None = None

        self._progress.progress_changed.connect(self._on_progress_changed)

    def bind_delete_keys(self, owner: QWidget) -> None:
        """Bind Delete and Backspace to :meth:`delete_selected` while focus is inside ``owner``.

        The window passes the dock, so the keys also work from the dock's own
        title-bar controls. macOS delivers Delete as Backspace, so both are bound.
        """

        self.delete_shortcut = QShortcut(QKeySequence.StandardKey.Delete, owner)
        self.delete_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.delete_shortcut.activated.connect(self.delete_selected)
        self.backspace_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Backspace), owner)
        self.backspace_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.backspace_shortcut.activated.connect(self.delete_selected)

    # ------------------------------------------------------------------ table

    def listed_job_ids(self) -> frozenset[UUID]:
        """Return the ids of the jobs listed by the dashboard on its latest refresh."""

        return self._listed_job_ids

    def refresh(self) -> None:
        """Redraw the rows from the open project, or empty the table when none is open."""

        document = self._deps.document()
        if document is None:
            self._charges.clear()
            self._listed_job_ids = frozenset()
            self._progress.follow(())
            had_rows = self.table.rowCount() > 0
            self.table.setRowCount(0)
            self.runtime_timer.stop()
            self.clear_cluster_elapsed()
            self.summary_changed.emit(job_status_counts((), always=self._state_filter))
            if had_rows:
                self.rows_height_changed.emit()
            return

        now = utc_now()
        listed_jobs = [
            job
            for job in document.jobs.values()
            if job.status in VISIBLE_DASHBOARD_STATES
            and (job.dismissed_at is None or self.show_dismissed_box.isChecked())
        ]
        self._listed_job_ids = frozenset(job.id for job in listed_jobs)
        # Progress is followed for every listed job: an open progress dialog shows
        # it whether or not the filter shows the job's row.
        self._progress.follow(listed_jobs)
        self._charges = job_charge_states(document, listed_jobs)
        # A job the state filter leaves out has no row, so nothing that acts on
        # rows (the selection, the row buttons, the menu, the Delete keys) reaches it.
        # The redraw asks every ended job for its row and changes none.
        with self._deps.job_rows().answering_rows_once():
            rows_changed = self._sync_rows(jobs_in_states(listed_jobs, self._state_filter), now=now)
        self.sync_runtime_timer()
        self.summary_changed.emit(job_status_counts(listed_jobs, always=self._state_filter))
        if rows_changed:
            self.rows_height_changed.emit()

    def rows_height_hint(self) -> int:
        """Return the height the table needs to show every row, and at least one.

        That is its header, its rows, its frame and its horizontal scroll bar
        while that shows; the tray fits itself to it.
        """

        table = self.table
        header = table.horizontalHeader()
        header_height = 0 if header.isHidden() else header.sizeHint().height()
        rows = table.verticalHeader()
        rows_height = rows.length() if table.rowCount() else rows.defaultSectionSize()
        scroll_bar = table.horizontalScrollBar()
        bar_height = scroll_bar.sizeHint().height() if scroll_bar.isVisibleTo(table) else 0
        return header_height + rows_height + bar_height + 2 * table.frameWidth()

    def hide_dismissed(self) -> None:
        """Untick ``Show dismissed`` without redrawing, as a newly opened project starts."""

        with QSignalBlocker(self.show_dismissed_box):
            self.show_dismissed_box.setChecked(False)

    def state_filter(self) -> tuple[str, ...]:
        """Return the status words the table is filtered by, in the summary's order.

        The table lists only the jobs in one of these states; with none it lists
        every job. The words are those of ``job_status_word``.
        """

        return self._state_filter

    def set_state_filter(self, words: Iterable[str]) -> None:
        """List only the jobs in the states ``words`` name, or every job when it is empty.

        The rows are redrawn and ``state_filter_changed`` emitted when the filter
        changes. Rows that stay keep their selection; the rows the filter hides
        leave it, and no row is current once the current row is hidden.
        """

        ordered = tuple(word for word, _count in job_status_counts((), always=words))
        if ordered == self._state_filter:
            return
        self._state_filter = ordered
        self.state_filter_changed.emit(ordered)
        current = self.job_id_at_row(self.table.currentRow())
        self.refresh()
        shown = self._job_ids_at_rows(range(self.table.rowCount()))
        if current is not None and current not in shown:
            # Qt makes a neighbouring row current, which the Delete keys and the
            # menu key would then act on with no row selected.
            self.table.selectionModel().clearCurrentIndex()

    def clear_state_filter(self) -> None:
        """List every job again, without redrawing, as a newly opened project starts.

        ``state_filter_changed`` is emitted; the rows follow on the next refresh.
        """

        if not self._state_filter:
            return
        self._state_filter = ()
        self.state_filter_changed.emit(())

    def slot_actions(self, job: Job) -> tuple[str | None, str | None, str | None]:
        """Return the action each of a row's three slots shows for ``job``, or ``None``.

        Slot 0 is ``Cancel`` on an active job and ``Resubmit…`` on an ended one,
        enabled as the context menu's ``Resubmit…`` would be for that job alone
        (see :meth:`_apply_slot_actions`). Slot 1 is ``Check now`` on a job whose
        output may still be on the cluster, else ``Inspect…`` where it applies.
        Slot 2 is Dismiss on an ended job not yet dismissed. A slot with no
        action is left blank rather than showing a button that does nothing;
        a greyed-out ``Resubmit…`` is the one button shown that may do nothing,
        so that its tooltip can say why.
        """

        if job.status == JobStatus.ACTIVE:
            run = "cancel"
        else:
            run = "resubmit" if job.status in RESUBMITTABLE_JOB_STATES else None
        look = next(
            (kind for kind in ("check_now", "inspect") if self.action_applies(kind, job)), None
        )
        dismiss = "dismiss" if self.action_applies("dismiss", job) else None
        return run, look, dismiss

    @staticmethod
    def row_job_id(label_item) -> UUID | None:
        """Return the job id stashed on a label item's UserRole, or ``None``."""

        if label_item is None:
            return None
        try:
            return UUID(str(label_item.data(Qt.ItemDataRole.UserRole)))
        except (TypeError, ValueError, AttributeError):
            return None

    def job_id_at_row(self, row: int) -> UUID | None:
        """Return the job id shown on ``row``, or ``None``."""

        return self.row_job_id(self.table.item(row, self.LABEL_COLUMN))

    def _sync_rows(self, desired_jobs: list[Job], *, now) -> bool:
        """Reconcile visible rows against ``desired_jobs`` by job id; return whether rows came or went.

        Rows whose job disappeared are removed; brand-new jobs get a freshly
        built row inserted at the correct position; rows whose job id is
        unchanged are updated in place so their ``QTableWidgetItem`` and
        ``QPushButton`` cell widgets are never recreated (no widget churn, no
        stale button closures). A row is never repurposed for a different job
        id — mismatches are removed and re-inserted so each button's captured
        job id stays correct. An inserted row starts unselected, even between
        selected rows (Qt splits a selected range around it), so a row the state
        filter shows again is not selected.
        """

        desired_ids = [job.id for job in desired_jobs]
        desired_id_set = set(desired_ids)
        table = self.table
        rows_changed = False
        changed_columns: set[int] = set()

        # One repaint for the whole pass, however many rows change.
        self._syncing = True
        table.setUpdatesEnabled(False)
        try:
            # Remove rows whose job is no longer desired. Iterate bottom-up so
            # row indexes stay valid as we delete.
            for row in range(table.rowCount() - 1, -1, -1):
                existing_id = self.job_id_at_row(row)
                if existing_id is None or existing_id not in desired_id_set:
                    table.removeRow(row)
                    rows_changed = True

            # Walk the desired order; align each row to the expected job id,
            # inserting new rows as needed. A row is never reused for a
            # different job id, so each button's captured job id stays correct.
            for target_row, job in enumerate(desired_jobs):
                current_id = self.job_id_at_row(target_row)
                if current_id == job.id:
                    changed_columns |= self._update_row(target_row, job, now=now)
                    continue
                self._insert_row(target_row, job, now=now)
                rows_changed = True

            # Trim any trailing rows left over (reordered leftovers the removal
            # pass above could not have caught).
            while table.rowCount() > len(desired_jobs):
                table.removeRow(table.rowCount() - 1)
                rows_changed = True

            self.fit_columns(self.CONTENT_SIZED_COLUMNS if rows_changed else changed_columns)
        finally:
            table.setUpdatesEnabled(True)
            self._syncing = False
        return rows_changed

    def _insert_row(self, row: int, job: Job, *, now) -> None:
        """Insert a fully built row for ``job`` at ``row``.

        Creates every ``QTableWidgetItem`` and action ``QPushButton`` once. Each
        button captures ``job.id`` in its click closure, so this row must only
        ever be used for this job (callers guarantee that via id-keyed
        reconciliation).
        """

        self.table.insertRow(row)

        label_item = QTableWidgetItem(job.label)
        label_item.setData(Qt.ItemDataRole.UserRole, str(job.id))
        self._apply_label_cell(label_item, job, row=row, now=now)
        self.table.setItem(row, self.LABEL_COLUMN, label_item)
        self.table.setItem(
            row, self.STAGE_COLUMN, QTableWidgetItem(job_stage_name(job.workflow_stage))
        )

        # Asked once per row: the status tooltip and the Resubmit slot both follow it.
        can_resubmit = self.action_applies("resubmit", job)
        status_item = QTableWidgetItem()
        self._apply_status_cell(status_item, job, now=now, can_resubmit=can_resubmit)
        self.table.setItem(row, self.STATUS_COLUMN, status_item)

        self.table.setItem(row, self.WHERE_COLUMN, QTableWidgetItem(job_where_text(job)))
        self.table.setItem(row, self.JOB_ID_COLUMN, QTableWidgetItem(job_scheduler_id_text(job)))
        self.table.setItem(row, self.RUNTIME_COLUMN, QTableWidgetItem(self._runtime_text(job)))
        self.table.setItem(
            row,
            self.CORES_COLUMN,
            QTableWidgetItem("" if job.num_processes is None else str(job.num_processes)),
        )
        self.table.setCellWidget(
            row, self.ACTION_COLUMN, self._make_action_cell(job, row=row, can_resubmit=can_resubmit)
        )

    def _make_action_cell(self, job: Job, *, row: int, can_resubmit: bool) -> RowControlsCell:
        """Build a row's three action slots (see :meth:`slot_actions`)."""

        buttons: list[RowSlotButton] = []
        for kinds in ROW_SLOTS:
            if kinds == ("dismiss",):
                button = RowSlotButton(())
                button.setObjectName("jobRowDismissButton")
                button.setIcon(icon("dismiss"))
                button.setToolTip(DISMISS_TOOLTIP)
            else:
                button = RowSlotButton([ACTION_TEXTS[kind] for kind in kinds])
            button.selection_snapshot_key = job.id
            # Outside a dialog a push button takes Return and Enter only when told to.
            button.setAutoDefault(True)
            button.installEventFilter(self)
            button.clicked.connect(
                lambda _checked=False, jid=job.id, btn=button: self.dispatch_action(
                    btn, jid, btn.dashboard_action
                )
            )
            buttons.append(button)
        cell = RowControlsCell(*buttons)
        self._apply_slot_actions(cell, job, row=row, can_resubmit=can_resubmit)
        return cell

    def _apply_slot_actions(
        self, cell: RowControlsCell, job: Job, *, row: int, can_resubmit: bool
    ) -> None:
        """Show in each of a row's slots the action ``job``'s state calls for, or nothing.

        ``Resubmit…`` follows the context menu's rule for ``job`` alone
        (:meth:`action_applies`): where it does not apply it is greyed out, with
        the menu's reason (:meth:`resubmit_blocked_reason`) as its tooltip;
        ``can_resubmit`` is that rule's answer, asked once per row for this slot
        and the status tooltip. A slot keeps its width whatever it shows, so the
        column's width never changes.
        """

        for button, kind in zip(cell.row_controls, self.slot_actions(job), strict=True):
            if kind is not None:
                button.dashboard_action = kind
                text = "" if kind == "dismiss" else ACTION_TEXTS[kind]
                if button.text() != text:
                    button.setText(text)
                name_row_control(
                    button,
                    ACTION_TEXTS[kind].rstrip("…"),
                    self._row_label(job, row),
                    row=row,
                )
            if kind in {"cancel", "resubmit"}:
                applies = kind == "cancel" or can_resubmit
                reason = "" if applies else self.resubmit_blocked_reason([job])
                if button.isEnabled() != applies:
                    button.setEnabled(applies)
                if button.toolTip() != reason:
                    button.setToolTip(reason)
            if button.isHidden() != (kind is None):
                button.setHidden(kind is None)

    def _update_row(self, row: int, job: Job, *, now) -> set[int]:
        """Refresh an existing row in place without recreating items or widgets.

        Updates cell texts, the status cell and the action slots, writing only
        the values that changed. The label item's job-id UserRole and the
        action cell's buttons (with their captured job id) are left untouched,
        so clicks keep dispatching the correct job. Returns the content-sized
        columns whose contents changed, for the caller to fit once.
        """

        table = self.table
        before = {
            column: item.text()
            for column in self.CONTENT_SIZED_COLUMNS
            if (item := table.item(row, column)) is not None
        }

        self._set_row_item_text(row, self.LABEL_COLUMN, job.label)
        label_item = table.item(row, self.LABEL_COLUMN)
        if label_item is not None:
            self._apply_label_cell(label_item, job, row=row, now=now)
        self._set_row_item_text(row, self.STAGE_COLUMN, job_stage_name(job.workflow_stage))

        can_resubmit = self.action_applies("resubmit", job)
        status_item = table.item(row, self.STATUS_COLUMN)
        if status_item is not None:
            self._apply_status_cell(status_item, job, now=now, can_resubmit=can_resubmit)

        self._set_row_item_text(row, self.WHERE_COLUMN, job_where_text(job))
        self._set_row_item_text(row, self.JOB_ID_COLUMN, job_scheduler_id_text(job))
        self._set_row_item_text(row, self.RUNTIME_COLUMN, self._runtime_text(job))
        self._set_row_item_text(
            row,
            self.CORES_COLUMN,
            "" if job.num_processes is None else str(job.num_processes),
        )

        changed = {
            column
            for column, old_text in before.items()
            if table.item(row, column).text() != old_text
        }
        action_cell = table.cellWidget(row, self.ACTION_COLUMN)
        if action_cell is not None:
            self._apply_slot_actions(action_cell, job, row=row, can_resubmit=can_resubmit)
        return changed

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        """Re-apply palette-derived status and dismissed-row foregrounds on a theme change."""

        super().changeEvent(event)
        if is_theme_change_event(event):
            self._reapply_dashboard_colors()

    def _reapply_dashboard_colors(self) -> None:
        """Refresh status and dismissed-label foreground brushes for the active palette."""

        table = getattr(self, "table", None)
        if table is None:
            return
        with QSignalBlocker(table):
            for row in range(table.rowCount()):
                label_item = table.item(row, self.LABEL_COLUMN)
                if label_item is not None:
                    dismissed = bool(label_item.data(self._DISMISSED_ROLE))
                    _set_item_foreground(label_item, muted_text_brush() if dismissed else QBrush())
                status_item = table.item(row, self.STATUS_COLUMN)
                if status_item is not None:
                    word = status_item.data(self._STATUS_WORD_ROLE)
                    if not isinstance(word, str) or not word:
                        word = status_item.text().split(" · ", 1)[0]
                    _set_item_foreground(status_item, status_brush(word))

    def _row_label(self, job: Job, row: int | None, *, badge: bool = False) -> str:
        """Keep the visible row number when qualifying a job with no name."""

        if row is not None and job.id in self._charges and not job.label.strip():
            job = replace(job, label=blank_row_name(row))
        formatter = job_confirmation_label if badge else job_display_label
        return formatter(job, self._charges)

    def _apply_label_cell(self, item: QTableWidgetItem, job: Job, *, row: int, now) -> None:
        """Grey a dismissed job's label, shown with ``Show dismissed``, and say when."""

        dismissed = job.dismissed_at is not None
        if bool(item.data(self._DISMISSED_ROLE)) != dismissed:
            item.setData(self._DISMISSED_ROLE, dismissed)
        _set_item_foreground(item, muted_text_brush() if dismissed else QBrush())
        tooltip = (
            f"Dismissed {self.format_relative_age(job.dismissed_at, now=now)}" if dismissed else ""
        )
        charge = self._charges.get(job.id)
        if item.data(_JobLabelDelegate.CHARGE_ROLE) != charge:
            item.setData(_JobLabelDelegate.CHARGE_ROLE, charge)
        accessible = self._row_label(job, row) if charge else None
        if item.data(Qt.ItemDataRole.AccessibleTextRole) != accessible:
            item.setData(Qt.ItemDataRole.AccessibleTextRole, accessible)
        if charge:
            tooltip = "\n".join(
                filter(None, (muon_charge_state_label(charge).capitalize(), tooltip))
            )
        _set_item_tooltip(item, tooltip)

    def _set_row_item_text(self, row: int, column: int, text: str) -> None:
        """Set a cell's text in place when it differs, or create the item if it is missing."""

        item = self.table.item(row, column)
        if item is None:
            self.table.setItem(row, column, QTableWidgetItem(text))
        else:
            _set_item_text(item, text)

    def _configure_columns(self) -> None:
        """Size every column to its contents and share the spare width.

        Every column is ``Fixed``, never ``ResizeToContents``: Qt re-measures a
        ``ResizeToContents`` column over every row on each cell change, which
        stalls a dashboard of a few hundred rows. ``fit_columns`` sizes
        ``Runtime``, ``Cores`` and ``Action``; the shared spare-width helper
        sizes the rest and gives them the spare width, ``Job`` the largest
        share, with ``Status`` asking for at most ``STATUS_MAXIMUM_WIDTH``.
        Each is measured at most once per refresh: every column when rows were
        added or removed, otherwise only the columns whose cells changed, so a
        runtime tick measures only ``Runtime``.
        """

        header = self.table.horizontalHeader()
        for column in range(self.table.columnCount()):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)
        self.fit_columns(self.CONTENT_SIZED_COLUMNS)
        distribute_spare_column_width(
            self.table,
            self.FLEX_COLUMN_WEIGHTS,
            maximum_floors={self.STATUS_COLUMN: scaled_to_text(self.STATUS_MAXIMUM_WIDTH)},
            cache_floors=True,
        )

    def fit_columns(self, columns=CONTENT_SIZED_COLUMNS) -> None:
        """Size each of ``columns`` to its contents (and header) once."""

        for column in columns:
            self.table.resizeColumnToContents(column)

    # ----------------------------------------------------------- status cell

    def _apply_status_cell(
        self, item: QTableWidgetItem, job: Job, *, now, can_resubmit: bool
    ) -> None:
        """Show the job's state with its reason or progress inline.

        The cell reads ``failed · SCF did not converge``, ``stopped · walltime``
        or ``running · step 12 of 100``. Its tooltip gives a failure's cause and
        at most one next step (:func:`failure_tooltip`), then the last check's
        age and source; an active cluster job whose
        status may be out of date gets a small icon, with the reason in the
        tooltip.
        """

        detail = ""
        tooltip_parts: list[str] = []
        progress = None
        reason = check_now_reason(job)
        if job.status == JobStatus.ENDED and job.end_reason != EndReason.CANCELLED:
            detail = failure_status_reason(job.end_reason, job.error_message)
            # Only out-of-memory advice names it, and reading it reads the settings.
            memory_field = (
                self._deps.job_rows().memory_field(job)
                if job.end_reason == EndReason.OUT_OF_MEMORY
                else ""
            )
            tooltip_parts.append(
                failure_tooltip(job, can_resubmit=can_resubmit, memory_field=memory_field)
            )
        elif job.activity == JobActivity.RUNNING:
            progress = self._progress.progress_for(job.id)
            detail = progress_status_text(progress)
        if reason:
            tooltip_parts.append(reason)
        stale_reason = self._deps.staleness(job, now)
        check_lines = self._last_check_lines(
            job,
            stale_reason,
            now=now,
            stamp_explained=bool(reason)
            and (awaits_cluster_answer(job) or active_submission_cut_off(job)),
        )
        if check_lines:
            tooltip_parts.append("\n".join(check_lines))
        tooltip = wrap_tooltip_text("\n\n".join(tooltip_parts))
        if progress is not None:
            # The progress tooltip is rich text, so the plain lines join it as such.
            tooltip = "<br>".join(
                part
                for part in (progress_tooltip(progress), escape(tooltip).replace("\n", "<br>"))
                if part
            )

        word = job_status_word(job)
        if item.data(self._STATUS_WORD_ROLE) != word:
            item.setData(self._STATUS_WORD_ROLE, word)
        _set_item_text(item, f"{word} · {detail}" if detail else word)
        _set_item_tooltip(item, tooltip)
        _set_item_foreground(item, status_brush(word))
        is_stale = stale_reason is not None
        if bool(item.data(self._STALE_ROLE)) != is_stale:
            item.setData(self._STALE_ROLE, is_stale)
            item.setIcon(icon("stale") if is_stale else QIcon())

    def _last_check_lines(
        self, job: Job, stale_reason: str | None, *, now, stamp_explained: bool = False
    ) -> list[str]:
        """Return the status tooltip's lines on when and how the job was last checked.

        The source and message are in words (:func:`last_check_source_text`,
        :func:`last_check_message_text`). ``stamp_explained`` leaves them out
        when the tooltip already says in words what that stamp means.
        """

        lines: list[str] = []
        if job.last_checked_at is not None:
            checked = f"Last checked: {self.format_relative_age(job.last_checked_at, now=now)}"
            source = "" if stamp_explained else last_check_source_text(job)
            lines.append(f"{checked}, {source}" if source else checked)
        if not stamp_explained and job.last_status_message:
            lines.append(last_check_message_text(job.last_status_message))
        if stale_reason is not None:
            lines.append(f"Stale: {stale_reason}")
        return lines

    def refresh_job_status(self, job_id: UUID) -> None:
        """Redraw the status cell of ``job_id``'s row, if it has one and is active.

        Progress shows only beside an active job. An ended job's progress is
        cleared by the refresh that follows it, which redraws the whole row.
        """

        document = self._deps.document()
        job = document.jobs.get(job_id) if document is not None else None
        if job is None or job.status != JobStatus.ACTIVE:
            return
        for row in range(self.table.rowCount()):
            if self.job_id_at_row(row) == job_id:
                item = self.table.item(row, self.STATUS_COLUMN)
                if item is not None:
                    # An active job is never resubmitted, so the rule is not asked.
                    self._apply_status_cell(item, job, now=utc_now(), can_resubmit=False)
                break

    def _on_progress_changed(self, job_id: UUID, _progress: GeometryProgress | None) -> None:
        self.refresh_job_status(job_id)

    @staticmethod
    def format_relative_age(then, *, now) -> str:
        """Render a compact relative age such as ``just now`` / ``2 min ago``."""

        if then is None:
            return "—"
        stamp = then if then.tzinfo is not None else then.replace(tzinfo=UTC)
        seconds = max(0, int((now - stamp).total_seconds()))
        if seconds < 45:
            return "just now"
        minutes = seconds // 60
        if minutes < 60:
            return f"{max(1, minutes)} min ago"
        hours = minutes // 60
        if hours < 24:
            return f"{hours} hr ago"
        days = hours // 24
        return f"{days} day{'s' if days != 1 else ''} ago"

    # ---------------------------------------------------------------- runtime

    def set_cluster_elapsed(
        self,
        elapsed_by_job_id: Mapping[object, object] | None,
        checked_at: object,
        *,
        checked_job_ids: Iterable[object] | None = None,
    ) -> None:
        """Take the scheduler's elapsed time per job from a queue check.

        ``elapsed_by_job_id`` maps job ids to the scheduler's ``[D-]H:M:S`` text;
        ``None`` keeps the times already known. A running cluster job's runtime
        cell counts on from its elapsed time at ``checked_at``, the time of the
        check that reported it.

        ``checked_job_ids`` names the jobs the check looked at. Only their times
        change: each is set from the check, or forgotten when the check gave
        none, and every other job keeps the time its own last check gave.
        ``None`` means the check covered every job, so the times are replaced.
        """

        if not isinstance(elapsed_by_job_id, Mapping):
            return
        stamp = checked_at if isinstance(checked_at, datetime) else None
        reported: dict[UUID, tuple[int, datetime | None]] = {}
        for job_id, elapsed in elapsed_by_job_id.items():
            normalized_job_id = _as_uuid(job_id)
            seconds = parse_scheduler_elapsed_seconds(str(elapsed))
            if normalized_job_id is not None and seconds is not None:
                reported[normalized_job_id] = (seconds, stamp)
        if checked_job_ids is None:
            self._cluster_elapsed_by_job = reported
            return
        for job_id in checked_job_ids:
            if (normalized_job_id := _as_uuid(job_id)) is not None:
                self._cluster_elapsed_by_job.pop(normalized_job_id, None)
        self._cluster_elapsed_by_job.update(reported)

    def clear_cluster_elapsed(self) -> None:
        """Forget the scheduler's elapsed times, as when the cluster disconnects."""

        self._cluster_elapsed_by_job = {}

    def refresh_runtime_cells(self) -> None:
        """Advance the runtime cells of the running jobs the user can see.

        Runs every second while a job is running, so it reads only the rows in
        the viewport and writes only the runtime cells of running or
        retrieving jobs whose text changed; scrolling brings newly shown rows
        current. The rest of the table is redrawn by ``refresh``.
        It writes a handful of cells, so it leaves repaint batching to Qt.
        """

        document = self._deps.document()
        if document is None:
            self.runtime_timer.stop()
            return
        if self._syncing:
            # A row pass is under way (a removal clamped the scroll bar); it
            # writes every runtime cell itself.
            return

        table = self.table
        runtime_grew = False
        for row in self._viewport_rows():
            runtime_item = table.item(row, self.RUNTIME_COLUMN)
            job_id = self.job_id_at_row(row)
            job = document.jobs.get(job_id) if job_id is not None else None
            if (
                runtime_item is None
                or job is None
                or job.activity not in {JobActivity.RUNNING, JobActivity.RETRIEVING}
            ):
                continue
            old_text = runtime_item.text()
            if _set_item_text(runtime_item, self._runtime_text(job)):
                runtime_grew = runtime_grew or len(runtime_item.text()) > len(old_text)
        if runtime_grew:
            self.fit_columns((self.RUNTIME_COLUMN,))

        if not self._has_live_runtime(document):
            self.runtime_timer.stop()

    def _viewport_rows(self) -> range:
        """Return the rows inside the table's viewport.

        Every row while the table is hidden (the tray is closed, collapsed or
        not shown yet), so an update made then is not lost.
        """

        table = self.table
        count = table.rowCount()
        if count == 0:
            return range(0)
        if not table.isVisible():
            return range(count)
        height = table.viewport().height()
        first = table.rowAt(0)
        last = table.rowAt(height - 1) if height > 0 else -1
        if first < 0:
            first = 0
        if last < 0:
            last = count - 1
        return range(first, last + 1)

    def _job_has_live_runtime(self, job: Job) -> bool:
        """Return True when the job's runtime cell advances with the clock."""

        return job.activity in {JobActivity.RUNNING, JobActivity.RETRIEVING} and (
            job.started_at is not None or self._scheduler_elapsed(job) is not None
        )

    def _scheduler_elapsed(self, job: Job) -> tuple[int, datetime | None] | None:
        """The scheduler's elapsed time for cluster ``job``'s current run, and when it was read.

        A time read before the job's latest submission belongs to an earlier
        run: a job leaves the checks once it ends, so its last time stays known
        when it is submitted again.
        """

        if job.execution_target == "local":
            return None
        known = self._cluster_elapsed_by_job.get(job.id)
        if known is None:
            return None
        _seconds, checked_at = known
        if (
            checked_at is not None
            and job.submitted_at is not None
            and as_aware_utc(checked_at) < as_aware_utc(job.submitted_at)
        ):
            return None
        return known

    def _has_live_runtime(self, document: ProjectDocument) -> bool:
        # The jobs with a row: a running job the state filter hides has no cell to tick.
        listed = (job for job in document.jobs.values() if job.status in VISIBLE_DASHBOARD_STATES)
        return any(
            self._job_has_live_runtime(job) for job in jobs_in_states(listed, self._state_filter)
        )

    def sync_runtime_timer(self) -> None:
        """Tick once a second while a running job is in view, and not otherwise."""

        document = self._deps.document()
        if document is None:
            self.runtime_timer.stop()
            return
        # No point ticking once a second to update a table the user cannot see;
        # set_visible_to_user re-arms it when the dock returns.
        if self._has_live_runtime(document) and self._visible_to_user:
            if not self.runtime_timer.isActive():
                self.runtime_timer.start()
        else:
            self.runtime_timer.stop()

    def set_visible_to_user(self, visible: bool, *, rows_shown: bool = True) -> None:
        """Follow whether the dashboard is seen: read progress while it is, tick while its rows are.

        ``visible`` is false while the tray is closed, obscured or minimised.
        ``rows_shown`` is false while the tray is collapsed to its header strip:
        the runtimes then stop ticking, but progress is still read, since an open
        progress dialog shows it.
        """

        self._progress.set_enabled(bool(visible))
        self._visible_to_user = bool(visible) and bool(rows_shown)
        # On becoming visible, bring the (possibly stale) runtime cells current
        # before re-arming. sync_runtime_timer stops the timer when hidden.
        if self._visible_to_user:
            self.refresh_runtime_cells()
        self.sync_runtime_timer()

    @staticmethod
    def _format_runtime_seconds(elapsed_seconds: int) -> str:
        elapsed_seconds = max(0, int(elapsed_seconds))
        hours, remainder = divmod(elapsed_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return f"{hours:d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"

    def _runtime_text(self, job: Job) -> str:
        if (
            job.activity in {JobActivity.RUNNING, JobActivity.RETRIEVING}
            and (known := self._scheduler_elapsed(job)) is not None
        ):
            base_elapsed, checked_at = known
            if checked_at is None:
                return self._format_runtime_seconds(base_elapsed)
            delta_seconds = max(0, int((utc_now() - checked_at).total_seconds()))
            return self._format_runtime_seconds(base_elapsed + delta_seconds)
        if job.started_at is None:
            return ""
        end_time = job.completed_at or utc_now()
        elapsed_seconds = max(0, int((end_time - job.started_at).total_seconds()))
        return self._format_runtime_seconds(elapsed_seconds)

    # ---------------------------------------------------------------- actions

    def action_applies(self, kind: str, job: Job) -> bool:
        """Return whether action ``kind`` can act on ``job``.

        Single source of truth for the row controls' multi-row prompt and both
        menus.
        """

        if kind == "resubmit":
            # Resubmit runs the job's workflow row, so a job without one has none.
            return job.status in RESUBMITTABLE_JOB_STATES and self._deps.job_rows().can_resubmit(
                job
            )
        if kind == "open":
            return True
        if kind == "check_now":
            # Offered on ended cluster jobs with state left to fetch, active
            # cluster jobs stuck retrieving, and active cut-off submissions.
            # A cluster that is not connected is connected to first.
            return offers_check_now(job)
        if kind == "inspect" and job.status == JobStatus.ACTIVE:
            if job.activity != JobActivity.RUNNING:
                return False
            # A running geometry optimisation opens its convergence progress.
            return job_reports_geometry_progress(job)
        if kind == "inspect":
            # A failed or stopped job opens its failure; a cancelled one has none.
            return job.status == JobStatus.ENDED and job.end_reason != EndReason.CANCELLED
        eligible_statuses = {
            "cancel": {JobStatus.ACTIVE},
            "dismiss": {JobStatus.ENDED},
        }
        if kind == "dismiss" and job.dismissed_at is not None:
            return False
        return job.status in eligible_statuses[kind]

    def resubmit_blocked_reason(self, jobs: Sequence[Job]) -> str:
        """Return why ``Resubmit…`` applies to none of ``jobs``, which it does not.

        The job tables' run rule (:func:`run_blocked_reason_for_rows`) on the
        jobs' status words: an active job does not run again. Resubmit runs a
        job's workflow row, so an ended job it does not apply to was imported
        or has no row on show (it was removed, or its sweep is not the one on
        show); that is named after the statuses.
        """

        def no_row(indexes: Sequence[int]) -> str:
            if len(jobs) == 1:
                return "The selected job is imported or has no workflow row on show."
            if len(indexes) == len(jobs):
                return "Every selected job is imported or has no workflow row on show."
            # The others are active: name both, so neither is blamed on the other.
            return "Every selected job is in progress, imported or has no workflow row on show."

        return run_blocked_reason_for_rows(
            range(len(jobs)),
            status_for_row=lambda index: job_status_word(jobs[index]),
            page_reason=no_row,
            noun="job",
        )

    def dispatch_action(self, button: SelectionSnapshotPushButton, job_id: UUID, kind: str) -> None:
        """Run a row button's action on the jobs it targets."""

        document = self._deps.document()
        if document is None:
            return

        snapshot_keys = self._job_ids_at_rows(button.selection_snapshot_rows)
        clicked_job = document.jobs.get(job_id)

        # Asked of every selected job before any prompt, in one read of each page's rows.
        with self._deps.job_rows().answering_rows_once():
            eligible = {
                uid
                for uid in (snapshot_keys if job_id in snapshot_keys else ())
                if (job := document.jobs.get(uid)) is not None and self.action_applies(kind, job)
            }
            clicked_applies = (
                job_id in eligible
                if job_id in snapshot_keys
                else (clicked_job is not None and self.action_applies(kind, clicked_job))
            )

        if not clicked_applies:
            button.selection_snapshot_rows = ()
            button.selection_snapshot_key = None
            return

        def eligibility(uid: UUID) -> bool:
            return uid in eligible

        actions = {
            "resubmit": "Resubmit",
            "check_now": "Check",
            "cancel": "Cancel",
            "inspect": "Inspect",
            "dismiss": "Dismiss",
        }

        # Cancel and Dismiss act immediately, so a single-row click is confirmed
        # here; on a multi-row selection the three-way prompt is the
        # confirmation.
        clicked_row = self._row_for_job_id(job_id)
        clicked_label = (
            self._row_label(clicked_job, clicked_row, badge=True) if clicked_job is not None else ""
        )

        def consequence(keys: tuple[UUID, ...]) -> str:
            if len(keys) == 1:
                charge = self._charges.get(keys[0])
                if not charge or clicked_row is None:
                    return ""
                return (
                    f"the job is {blank_row_name(clicked_row)} ({muon_charge_state_label(charge)})."
                )
            summary = job_charge_summary([document.jobs[key] for key in keys], self._charges)
            return f"the selection includes {summary}." if summary else ""

        single_confirmations = {
            "cancel": lambda: self.confirm_cancel_and_dismiss(
                [clicked_label], [], cancel_rows=[clicked_row]
            ),
            "dismiss": lambda: self.confirm_cancel_and_dismiss(
                [],
                [clicked_label],
                dismiss_rows=[clicked_row],
                unretrieved_note=unretrieved_output_note(
                    [clicked_job] if clicked_job is not None else []
                ),
            ),
        }

        target_ids = resolve_target_keys(
            button,
            clicked_key=job_id,
            snapshot_keys=snapshot_keys,
            eligibility=eligibility,
            parent=self._deps.dialog_parent(),
            action=actions[kind],
            noun=("job", "jobs"),
            confirm_unprompted=single_confirmations.get(kind),
            consequence=consequence if kind in {"cancel", "dismiss", "resubmit"} else None,
            cancel_label=(workflow_table_utils.DONT_CANCEL_TEXT if kind == "cancel" else "Cancel"),
        )
        if not target_ids:
            return

        self.action_requested.emit(kind, list(target_ids))

    def _job_ids_at_rows(self, rows: Iterable[int]) -> list[UUID]:
        """Return the job ids of ``rows``."""

        job_ids = (self.job_id_at_row(row) for row in rows)
        return [job_id for job_id in job_ids if job_id is not None]

    def open_context_menu(self, position: QPoint) -> QMenu | None:
        """Offer the actions for the selected jobs, at ``position`` in the table's viewport.

        A right-click on a row outside the selection selects it first, so the
        menu always describes what is highlighted. Each action is enabled when
        it applies to at least one selected job and acts on those jobs only;
        for a mixed selection the entry says how many ("Dismiss (2 of 3)").
        Open needs the selected jobs to share a page.
        """

        row = self.table.rowAt(position.y())
        if row < 0:
            return None
        return self._open_context_menu_on_row(row, self.table.viewport().mapToGlobal(position))

    def open_context_menu_from_keyboard(self, anchor: QWidget | None = None) -> QMenu | None:
        """Open the context menu as the context-menu key or Shift+F10 does.

        ``anchor`` is the row button that has focus, if any: the menu is about
        its row and opens below it. Otherwise it is about the current row and
        opens below that row's ``Job`` cell.
        """

        table = self.table
        row = table.currentRow()
        if anchor is not None:
            row = next(
                (
                    candidate
                    for candidate in range(table.rowCount())
                    if anchor
                    in getattr(table.cellWidget(candidate, self.ACTION_COLUMN), "row_controls", ())
                ),
                row,
            )
        if row < 0:
            return None
        if anchor is not None:
            where = anchor.mapToGlobal(anchor.rect().bottomLeft())
        else:
            rect = table.visualRect(table.model().index(row, self.LABEL_COLUMN))
            where = table.viewport().mapToGlobal(rect.bottomLeft())
        return self._open_context_menu_on_row(row, where)

    def _open_context_menu_on_row(self, row: int, global_position: QPoint) -> QMenu | None:
        """Open the context menu for the selection, selecting ``row`` first when outside it."""

        if self._deps.document() is None:
            return None
        selection_model = self.table.selectionModel()
        selected_rows = {index.row() for index in selection_model.selectedRows()}
        if row not in selected_rows:
            select_only_row(self.table, row, self.LABEL_COLUMN)
        jobs = self.selected_jobs()
        if not jobs:
            return None

        menu = QMenu(self.table)
        menu.setToolTipsVisible(True)
        with self._deps.job_rows().answering_rows_once():
            eligible = {
                kind: [job.id for job in jobs if self.action_applies(kind, job)]
                for _text, kind in self.MENU_ACTIONS
            }
        for text, kind in self.MENU_ACTIONS:
            eligible_ids = eligible[kind]
            action = menu.addAction(text + partial_count_suffix(len(eligible_ids), len(jobs)))
            action.setEnabled(bool(eligible_ids))
            if kind == "resubmit" and not eligible_ids:
                action.setToolTip(self.resubmit_blocked_reason(jobs))
            action.triggered.connect(
                lambda _checked=False, k=kind, ids=eligible_ids: self.run_menu_action(k, ids)
            )
        menu.addSeparator()
        stages = {job.workflow_stage for job in jobs}
        one_stage = len({job_stage_key(stage) for stage in stages}) == 1
        open_action = menu.addAction(
            f"Open in {job_stage_name(jobs[0].workflow_stage)}" if one_stage else "Open in stage"
        )
        open_action.setEnabled(one_stage)
        if not one_stage:
            open_action.setToolTip("The selected jobs belong to different stages.")
        open_action.triggered.connect(
            lambda _checked=False, ids=[job.id for job in jobs]: self.run_menu_action("open", ids)
        )
        menu.exec(global_position)
        menu.deleteLater()
        return menu

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API naming.
        """Open the context menu from the keyboard, on the table or on a row's button.

        Also report the horizontal scroll bar showing or hiding, which changes the
        height the rows need.
        """

        if watched is self.table.horizontalScrollBar() and event.type() in (
            QEvent.Type.Show,
            QEvent.Type.Hide,
        ):
            self.rows_height_changed.emit()
            return False
        on_table = watched is self.table or isinstance(watched, RowSlotButton)
        if on_table and KEYBOARD_MENU_ECHO.is_echo(event):
            return True
        if on_table and asks_for_context_menu(event):
            anchor = None if watched is self.table else watched
            KEYBOARD_MENU_ECHO.open_menu(
                event, lambda: self.open_context_menu_from_keyboard(anchor) is not None
            )
            return True
        return super().eventFilter(watched, event)

    def _on_double_clicked(self, index) -> None:
        job_id = self.row_job_id(self.table.item(index.row(), 0))
        if job_id is not None:
            self.action_requested.emit("open", [job_id])

    def run_menu_action(self, kind: str, job_ids: list[UUID]) -> None:
        """Run a context-menu entry on ``job_ids``, confirming Cancel and Dismiss first.

        A job whose row went while the menu was open (it left the dashboard, or
        the states the table is filtered by) is left out: the menu acts on the
        rows shown.
        """

        shown = set(self._job_ids_at_rows(range(self.table.rowCount())))
        job_ids = [job_id for job_id in job_ids if job_id in shown]
        if not job_ids:
            return
        # Cancel and Dismiss act immediately, so they are confirmed here;
        # Resubmit asks its own questions, each with a Cancel.
        document = self._deps.document()
        if kind in {"cancel", "dismiss"} and document is not None:
            jobs = [job for job_id in job_ids if (job := document.jobs.get(job_id)) is not None]
            rows = (
                [self._row_for_job_id(jobs[0].id)]
                if len(jobs) == 1 and not jobs[0].label.strip()
                else ()
            )
            labels = self._confirmation_labels(jobs, rows)
            confirmed = (
                self.confirm_cancel_and_dismiss(
                    labels,
                    [],
                    cancel_rows=rows,
                    cancel_summary=job_charge_summary(jobs, self._charges),
                )
                if kind == "cancel"
                else self.confirm_cancel_and_dismiss(
                    [],
                    labels,
                    dismiss_rows=rows,
                    dismiss_summary=job_charge_summary(jobs, self._charges),
                    unretrieved_note=unretrieved_output_note(jobs),
                )
            )
            if not confirmed:
                return
        self.action_requested.emit(kind, list(job_ids))

    def _row_for_job_id(self, job_id: UUID) -> int | None:
        """Return the visible table row showing ``job_id``, or ``None``."""

        for row in range(self.table.rowCount()):
            if self.job_id_at_row(row) == job_id:
                return row
        return None

    def delete_selected(self) -> None:
        """Apply Delete/Backspace to the selected jobs.

        Active jobs are cancelled and failed, stopped and cancelled ones are
        dismissed. One summary states both before anything happens, so a
        single refusal leaves every selected job untouched.
        """

        if self.table.isHidden():
            # The tray is collapsed: no row is in sight to be the one meant.
            return
        jobs = self.selected_jobs()
        active_jobs = [job for job in jobs if job.status == JobStatus.ACTIVE]
        dismissable_jobs = [job for job in jobs if self.action_applies("dismiss", job)]
        if not active_jobs and not dismissable_jobs:
            return
        cancel_rows = (
            [self._row_for_job_id(active_jobs[0].id)]
            if len(active_jobs) == 1 and not dismissable_jobs and not active_jobs[0].label.strip()
            else ()
        )
        dismiss_rows = (
            [self._row_for_job_id(dismissable_jobs[0].id)]
            if len(dismissable_jobs) == 1
            and not active_jobs
            and not dismissable_jobs[0].label.strip()
            else ()
        )
        if not self.confirm_cancel_and_dismiss(
            self._confirmation_labels(active_jobs, cancel_rows),
            self._confirmation_labels(dismissable_jobs, dismiss_rows),
            cancel_summary=job_charge_summary(active_jobs, self._charges),
            dismiss_summary=job_charge_summary(dismissable_jobs, self._charges),
            cancel_rows=cancel_rows,
            dismiss_rows=dismiss_rows,
            unretrieved_note=unretrieved_output_note(
                dismissable_jobs, prompt_job_count=len(active_jobs) + len(dismissable_jobs)
            ),
        ):
            return
        self.cancel_and_dismiss_requested.emit(
            [job.id for job in active_jobs], [job.id for job in dismissable_jobs]
        )

    def _confirmation_labels(self, jobs: Sequence[Job], rows: Sequence[int | None]) -> list[str]:
        if len(jobs) == 1:
            return [self._row_label(jobs[0], rows[0] if rows else None, badge=True)]
        return [job.label for job in jobs]

    def confirm_cancel_and_dismiss(
        self,
        cancel_labels: Sequence[str],
        dismiss_labels: Sequence[str],
        *,
        cancel_summary: str = "",
        dismiss_summary: str = "",
        cancel_rows: Sequence[int | None] = (),
        dismiss_rows: Sequence[int | None] = (),
        unretrieved_note: str = "",
    ) -> bool:
        """Ask once before cancelling and dismissing jobs; a lone job is named.

        ``unretrieved_note`` warns that some of the jobs to dismiss have output
        still on the cluster (:func:`~mufinder.services.job_monitoring.unretrieved_output_note`).
        """

        parent = self._deps.dialog_parent()

        def with_note(detail: str) -> str:
            return f"{detail}\n\n{unretrieved_note}" if unretrieved_note else detail

        def single_job_phrase(label: str, row: int | None) -> str:
            if label.strip():
                return f"job '{label}'"
            if row is not None:
                return f"job {blank_row_name(row)}"
            return "this job"

        if len(cancel_labels) + len(dismiss_labels) == 1:
            if cancel_labels:
                row = cancel_rows[0] if cancel_rows else None
                return workflow_table_utils.confirm_destructive(
                    parent,
                    "Cancel job",
                    f"Cancel {single_job_phrase(cancel_labels[0], row)}?",
                    "",
                    "Cancel job",
                    workflow_table_utils.DONT_CANCEL_TEXT,
                )
            row = dismiss_rows[0] if dismiss_rows else None
            return workflow_table_utils.confirm_destructive(
                parent,
                "Dismiss job",
                f"Dismiss {single_job_phrase(dismiss_labels[0], row)} from the dashboard?",
                with_note(
                    f"The job stays in the project. Show it again with "
                    f"{quote_control('Show dismissed')}."
                ),
                "Dismiss job",
            )
        if cancel_summary:
            cancel_summary = f"Cancel {cancel_summary}."
        if dismiss_summary:
            dismiss_summary = f"Dismiss {dismiss_summary}."
        cancel_phrase = plural(len(cancel_labels), "job")
        dismiss_phrase = plural(len(dismiss_labels), "job")
        dismiss_note = (
            f"Dismissed jobs stay in the project. Show them again with "
            f"{quote_control('Show dismissed')}."
        )
        if not dismiss_labels:
            return workflow_table_utils.confirm_destructive(
                parent,
                "Cancel jobs",
                f"Cancel {cancel_phrase}?",
                cancel_summary,
                f"Cancel {cancel_phrase}",
                workflow_table_utils.DONT_CANCEL_TEXT,
            )
        dismiss_note = "\n".join(filter(None, (cancel_summary, dismiss_summary, dismiss_note)))
        if not cancel_labels:
            return workflow_table_utils.confirm_destructive(
                parent,
                "Dismiss jobs",
                f"Dismiss {dismiss_phrase} from the dashboard?",
                with_note(dismiss_note),
                f"Dismiss {dismiss_phrase}",
            )
        return workflow_table_utils.confirm_destructive(
            parent,
            "Cancel and dismiss jobs",
            f"Cancel {cancel_phrase} and dismiss {dismiss_phrase} from the dashboard?",
            with_note(dismiss_note),
            f"Cancel {len(cancel_labels)}, dismiss {len(dismiss_labels)}",
            "Keep them",
        )

    def selected_jobs(self) -> list[Job]:
        """Return the selected rows' jobs, or the current row's when none is selected."""

        document = self._deps.document()
        if document is None:
            return []

        selection_model = self.table.selectionModel()
        if selection_model is None:
            return []

        selected_rows = selection_model.selectedRows()
        if not selected_rows and self.table.currentRow() >= 0:
            selected_rows = [self.table.model().index(self.table.currentRow(), 0)]

        selected: list[Job] = []
        seen: set[UUID] = set()
        for index in selected_rows:
            job_id = self.job_id_at_row(index.row())
            if job_id is None:
                continue
            job = document.jobs.get(job_id)
            if job is None or job.id in seen:
                continue
            selected.append(job)
            seen.add(job.id)
        return selected


class ClusterQueueStatus:
    """The status bar's cluster widgets: the connection, the last queue check and Refresh Queue.

    The window adds each widget to its status bar; the jobs controller keeps
    them current. They show only while the project has cluster jobs to follow.
    """

    def __init__(self, parent: QWidget) -> None:
        self.connection_label = QLabel(parent)
        self.queue_checked_label = QLabel("Queue last checked: never", parent)
        self.refresh_button = QPushButton("Refresh queue", parent)

    def widgets(self) -> tuple[QWidget, ...]:
        """Return the widgets in the order they sit in the status bar."""

        return (self.connection_label, self.queue_checked_label, self.refresh_button)
