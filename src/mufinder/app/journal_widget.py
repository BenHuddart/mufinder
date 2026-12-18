"""Branded Journal view for project provenance."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import datetime

from PySide6.QtCore import QCoreApplication, QEvent, QSignalBlocker, QTimer, Qt, Signal
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.eliding_label import ElidingLabel
from mufinder.app.export_dialogs import (
    MARKDOWN_FORMAT,
    TEXT_FORMAT,
    ask_save_path,
    write_export,
    report_export_saved,
)
from mufinder.app.icons import IconLabel, disclosure_icon
from mufinder.app.table_keyboard import set_screen_tab_order
from mufinder.app.theme import (
    INLINE_HELP_ICON_SIZE,
    ROUND_RADIUS,
    SPACING,
    card_margins,
    make_empty_state_label,
    page_margins,
    reading_scroll_area,
    scaled_to_text,
    style_section_title,
)
from mufinder.app.workflow_table_utils import create_workflow_table, fill_workflow_table
from mufinder.services.journal import (
    JournalDetails,
    JournalDocument,
    JournalEntry,
    build_journal,
    entry_details,
    entry_meta_text,
    export_journal,
    findings_only,
    stamp_label,
)
from mufinder.domain.models import ProvenanceRecord

#: Left of the title and the lines under it: the stamp dot and the gap after it.
_TEXT_INDENT = 2 * ROUND_RADIUS.journal_stamp + SPACING.sm
#: What the page says when it has nothing to show, by whether ``Findings only`` is ticked.
_NO_ENTRIES_TEXT = "No journal entries have been recorded for this project yet."
_NO_FINDINGS_TEXT = "No findings have been recorded for this project yet."


class _JournalCard(QFrame):
    """One entry: a header line and a summary line, expanding to its details.

    Clicking the header, or Enter or Space while the card has focus, toggles it.
    The details are built on first expansion, so a page of collapsed cards costs
    only their two lines.
    """

    open_requested = Signal(str)
    expanded_changed = Signal(bool)

    def __init__(
        self,
        entry: JournalEntry,
        route_exists: Callable[[str], bool],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._entry = entry
        self._route_exists = route_exists
        self._expanded = False
        self._details: QWidget | None = None
        self._open_button: QPushButton | None = None

        self.setObjectName("journalEntryCard")
        self.setProperty("stampKind", entry.stamp_kind)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(f"{stamp_label(entry.stamp_kind)}: {entry.title}")
        self._sync_accessible_description()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(card_margins())
        layout.setSpacing(SPACING.xs)

        self._header = QWidget(self)
        self._header.setObjectName("journalCardHeader")
        self._header.setCursor(Qt.CursorShape.PointingHandCursor)
        header = QHBoxLayout(self._header)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(SPACING.sm)

        stamp = QLabel(self._header)
        stamp.setObjectName("journalStamp")
        stamp.setProperty("stampKind", entry.stamp_kind)
        stamp.setToolTip(stamp_label(entry.stamp_kind))
        stamp.setAccessibleName(stamp_label(entry.stamp_kind))
        header.addWidget(stamp, 0, Qt.AlignmentFlag.AlignVCenter)

        self._title = ElidingLabel(entry.title, self._header)
        self._title.setObjectName("journalEntryTitle")
        header.addWidget(self._title, 1)

        meta = QLabel(entry_meta_text(entry), self._header)
        meta.setObjectName("journalWorkflowLabel")
        header.addWidget(meta, 0, Qt.AlignmentFlag.AlignVCenter)

        self._chevron = IconLabel(
            disclosure_icon(False, quiet=True), scaled_to_text(INLINE_HELP_ICON_SIZE), self._header
        )
        self._chevron.setObjectName("journalChevron")
        self._chevron.setAccessibleName("Collapsed")
        header.addWidget(self._chevron, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self._header)

        self._body = ElidingLabel(entry.card_summary, self)
        self._body.setObjectName("journalEntryBody")
        self._body.setContentsMargins(_TEXT_INDENT, 0, 0, 0)
        layout.addWidget(self._body)

    @property
    def entry(self) -> JournalEntry:
        return self._entry

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        """Show or hide the details; the title and summary wrap while they show."""

        if expanded == self._expanded:
            return
        self._expanded = expanded
        if expanded and self._details is None:
            self._details = self._build_details(entry_details(self._entry))
            self.layout().addWidget(self._details)
        if self._details is not None:
            self._details.setVisible(expanded)
        if expanded:
            self.refresh_open_button()
        self._title.setWordWrap(expanded)
        self._body.setWordWrap(expanded)
        self._chevron.set_icon(disclosure_icon(expanded, quiet=True))
        self._chevron.setAccessibleName("Expanded" if expanded else "Collapsed")
        self._sync_accessible_description()
        self.expanded_changed.emit(expanded)

    def refresh_open_button(self) -> None:
        """Hide the link when the page it opens no longer exists."""

        if self._open_button is not None and self._entry.route is not None:
            self._open_button.setVisible(self._route_exists(self._entry.route))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt API naming.
        if event.button() == Qt.MouseButton.LeftButton and self._header.geometry().contains(
            event.position().toPoint()
        ):
            self.set_expanded(not self._expanded)
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt API naming.
        # A key a child ignored also arrives here, and it is not a toggle.
        focus = QApplication.focusWidget()
        child_has_focus = focus is not None and focus is not self and self.isAncestorOf(focus)
        if (
            not child_has_focus
            and not event.isAutoRepeat()
            and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space)
            and not event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        ):
            self.set_expanded(not self._expanded)
            return
        super().keyPressEvent(event)

    def _sync_accessible_description(self) -> None:
        state = "Expanded" if self._expanded else "Collapsed"
        self.setAccessibleDescription(f"{state}. {self._entry.card_summary}")

    def _build_details(self, details: JournalDetails) -> QWidget:
        block = QWidget(self)
        block.setObjectName("journalEntryDetails")
        layout = QVBoxLayout(block)
        layout.setContentsMargins(_TEXT_INDENT, SPACING.xs, 0, 0)
        layout.setSpacing(SPACING.sm)

        for text in details.lines:
            layout.addWidget(self._detail_label(text, "journalDetailLine", block))
        if details.job_table is not None:
            layout.addWidget(self._build_job_table(details, block))
        layout.addWidget(self._detail_label(details.exact_time, "journalDetailTime", block))

        if self._entry.route is not None and self._entry.open_label is not None:
            route = self._entry.route
            self._open_button = QPushButton(self._entry.open_label, block)
            self._open_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            # Outside a dialog a button ignores Return unless it is an auto default.
            self._open_button.setAutoDefault(True)
            self._open_button.clicked.connect(lambda: self.open_requested.emit(route))
            layout.addWidget(self._open_button)
        return block

    @staticmethod
    def _detail_label(text: str, object_name: str, parent: QWidget) -> QLabel:
        label = QLabel(text, parent)
        label.setObjectName(object_name)
        label.setWordWrap(True)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        return label

    def _build_job_table(self, details: JournalDetails, parent: QWidget) -> QTableWidget:
        job_table = details.job_table
        table = create_workflow_table(
            job_table.headers,
            resize_to_contents_columns=tuple(range(1, len(job_table.headers))),
            selection_mode=QAbstractItemView.SelectionMode.NoSelection,
            stretch_last_section=False,
            accessible_name=job_table.name,
        )
        table.setParent(parent)
        fill_workflow_table(table, job_table.rows)
        for row in range(table.rowCount()):
            for column in range(job_table.first_number_column, table.columnCount()):
                table.item(row, column).setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
        table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # The page scrolls, not the table: it is as tall as its rows.
        table.ensurePolished()
        table.resizeRowsToContents()
        height = table.horizontalHeader().sizeHint().height() + 2 * table.frameWidth()
        height += sum(table.rowHeight(row) for row in range(table.rowCount()))
        table.setFixedHeight(height)
        # And it never clips a column: a narrow page scrolls sideways instead.
        table.setMinimumWidth(
            sum(
                max(
                    table.horizontalHeader().sectionSizeHint(column),
                    table.sizeHintForColumn(column),
                )
                for column in range(table.columnCount())
            )
            + 2 * table.frameWidth()
        )
        return table


class JournalWidget(QWidget):
    """Scrollable journal view derived from structured provenance, newest first.

    The newest day is on top and the newest entry first within a day; the
    service keeps time order and the widget reverses it. Each entry is a
    compact card that expands to its logged details and, when the entry's page
    exists (see :meth:`set_route_checker`), a link that emits
    ``open_route_requested``. ``Findings only`` shows only the findings
    (:func:`~mufinder.services.journal.findings_only`), for this session; the
    export follows it.

    The provenance stream is append-only, so the widget keeps the stream it last
    built from and its length: a refresh with the same, unchanged stream does
    nothing, and a grown stream touches only the cards it changes (a new record
    can add a card at the top of its day, a new day on top, or update its
    batch's card in place). A reader scrolled down keeps their place while cards
    are added above. While the widget is hidden (another page of the main stack
    is shown), ``set_records`` only marks the view stale; it is brought up to
    date when it is shown.
    """

    open_route_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._route_checker: Callable[[str], bool] | None = None
        self._card_to_reveal: _JournalCard | None = None
        self._expanded_entries: set[tuple[datetime, str]] = set()
        self._reveal_timer = QTimer(self)
        self._reveal_timer.setSingleShot(True)
        self._reveal_timer.setInterval(0)
        self._reveal_timer.timeout.connect(self._reveal_expanded_card)
        self._journal = JournalDocument(project_name="")
        # What the page shows: the journal, or its findings only; in time order.
        self._shown = self._journal
        self._project_name = ""
        self._records: Sequence[ProvenanceRecord] = ()
        self._built_records: Sequence[ProvenanceRecord] | None = None
        self._built_count = 0
        self._built_last: ProvenanceRecord | None = None
        self._stale = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(SPACING.md)

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(SPACING.sm)

        title = QLabel("Journal", self)
        style_section_title(title)
        controls.addWidget(title)
        controls.addStretch(1)

        self._findings_only = QCheckBox("Findings only", self)
        self._findings_only.setAccessibleName("Findings only")
        self._findings_only.setToolTip(
            "Show and export only the findings: the results that conclude a step of a study."
        )
        self._findings_only.toggled.connect(self._on_findings_only_toggled)
        controls.addWidget(self._findings_only)

        self._export_button = QPushButton("Export…", self)
        self._export_button.setAccessibleName("Export journal")
        self._export_button.setEnabled(False)
        self._export_button.clicked.connect(self._export_journal)
        controls.addWidget(self._export_button)
        layout.addLayout(controls)

        self._scroll = reading_scroll_area(self, always_tab_stop=True)
        self._scroll.setObjectName("journalScrollArea")
        layout.addWidget(self._scroll, 1)

        self._content = QWidget(self._scroll)
        self._content.setObjectName("journalContent")
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(0, 0, 0, 0)
        self._content_layout.setSpacing(SPACING.md)
        self._scroll.setWidget(self._content)

        self._empty_label = make_empty_state_label(
            _NO_ENTRIES_TEXT,
            object_name="journalEmptyState",
            alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
            parent=self,
        )
        self._empty_label.hide()

    def set_route_checker(self, route_exists: Callable[[str], bool]) -> None:
        """Set what says whether a route's page exists; without it no card shows a link."""

        self._route_checker = route_exists

    def set_records(self, project_name: str, records: Sequence[ProvenanceRecord]) -> None:
        """Show the journal for ``records``, the project's append-only provenance stream.

        Passing the same sequence again after records were appended to it updates
        only the cards that changed; a different sequence (another project) rebuilds
        the view. A hidden widget defers the work until it is shown.
        """

        self._project_name = project_name
        self._records = records
        self._stale = True
        if records is not self._built_records:
            # Another stream rebuilds anyway; do not keep the old one alive meanwhile.
            self._built_records = None
            self._expanded_entries.clear()
            # Another project opens on all its entries, so it never reads as empty.
            # Quietly: the refresh of the new stream builds it unfiltered.
            with QSignalBlocker(self._findings_only):
                self._findings_only.setChecked(False)
        if not self.isHidden():
            self._refresh()

    def _refresh_open_buttons(self) -> None:
        """Show or hide each card's ``Open in`` button against the current routes."""

        for card in self._cards():
            card.refresh_open_button()

    def setVisible(self, visible: bool) -> None:  # noqa: N802 - Qt API naming.
        # QStackedWidget shows its current page through setVisible, also while
        # the window itself is not shown yet, so the stale build runs here
        # rather than in showEvent.
        super().setVisible(visible)
        if visible and self._stale:
            self._refresh()
        elif visible:
            # A table deleted while another page showed takes its link with it.
            self._refresh_open_buttons()

    def _refresh(self) -> None:
        self._stale = False
        records = self._records
        count = len(records)
        # The stream is append-only, so its identity and length fingerprint what
        # was built; the last record's identity also catches a replaced tail.
        same_stream = (
            records is self._built_records
            and count >= self._built_count
            and (not self._built_count or records[self._built_count - 1] is self._built_last)
        )
        if same_stream and count == self._built_count:
            if self._journal.project_name != self._project_name:
                self._journal = replace(self._journal, project_name=self._project_name)
                self._shown = replace(self._shown, project_name=self._project_name)
            self._refresh_open_buttons()
            self._sync_export_button()
            return
        journal = build_journal(self._project_name, records)
        shown = self._filtered(journal)
        updated = same_stream and self._update_cards(shown)
        self._journal = journal
        self._shown = shown
        if not updated:
            self._rebuild_view()
        else:
            self._refresh_open_buttons()
        set_screen_tab_order(self)
        self._sync_export_button()
        self._mark_built(records)

    def _filtered(self, journal: JournalDocument) -> JournalDocument:
        return findings_only(journal) if self._findings_only.isChecked() else journal

    def _sync_export_button(self) -> None:
        """Export is offered while there is something on the page to export."""

        self._export_button.setEnabled(bool(self._shown.project_name and self._shown.days))

    def _on_findings_only_toggled(self, _checked: bool) -> None:
        if self._stale:
            self._refresh()
        self._shown = self._filtered(self._journal)
        self._rebuild_view()
        # Another list: the reader starts at its top rather than at a place in the old one.
        self._scroll.verticalScrollBar().setValue(0)
        set_screen_tab_order(self)
        self._sync_export_button()

    def _mark_built(self, records: Sequence[ProvenanceRecord]) -> None:
        self._built_records = records
        self._built_count = len(records)
        self._built_last = records[-1] if records else None

    def _update_cards(self, shown: JournalDocument) -> bool:
        """Bring the cards up to ``shown``; ``False`` if that needs a rebuild.

        Updating works when the days and entries shown so far keep their places
        and anything new comes after them in time, so it goes above them on the
        page: at the top of the newest day, or as a new day on top. A changed
        entry replaces its card where it is.
        """

        days = self._shown.days
        if not days:
            return not shown.days
        if len(shown.days) < len(days):
            return False
        for index, day in enumerate(days):
            new_day = shown.days[index]
            if new_day.date_label != day.date_label or len(new_day.entries) < len(day.entries):
                return False
            if index < len(days) - 1 and len(new_day.entries) != len(day.entries):
                return False

        # Where a reader scrolled down is, before any card changes above them.
        anchor = self._scroll_anchor()
        # The page lists days and entries newest first: each day's header, then
        # its entries from the newest.
        changed: list[QWidget] = []
        position = 0
        for day, new_day in zip(reversed(days), reversed(shown.days[: len(days)])):
            position += 1  # The day header.
            for index in reversed(range(len(day.entries))):
                if new_day.entries[index] != day.entries[index]:
                    changed.append(self._replace_card(position, new_day.entries[index]))
                position += 1

        newest = len(days) - 1
        added_entries = shown.days[newest].entries[len(days[newest].entries) :]
        added_days = shown.days[len(days) :]
        # The newest day's header is first, so its new entries go right under it.
        inserted: list[QWidget] = []
        for entry in added_entries:
            inserted.append(self._build_entry_card(entry))
            self._content_layout.insertWidget(1, inserted[-1])
        for day in added_days:
            inserted.append(self._build_day_header(day.date_label))
            self._content_layout.insertWidget(0, inserted[-1])
            for entry in day.entries:
                inserted.append(self._build_entry_card(entry))
                self._content_layout.insertWidget(1, inserted[-1])
        if anchor is not None and (changed or inserted):
            self._restore_scroll_anchor(*anchor, [*changed, *inserted])
        return True

    def _scroll_anchor(self) -> tuple[tuple[object, ...], int] | None:
        """What a reader scrolled down sees first, by what it shows, and its offset.

        The key names a day header by its date or a card by its entry
        (:meth:`_entry_key`), so the same item is found after cards around it
        were replaced or put in. ``None`` at the top of the page, where new
        cards are meant to come into view; the newest day's header is never the
        anchor, so a card added under it moves what the reader sees.
        """

        value = self._scroll.verticalScrollBar().value()
        if value <= 0:
            return None
        for index in range(1, self._content_layout.count()):
            widget = self._content_layout.itemAt(index).widget()
            if widget is not None and widget.geometry().bottom() >= value:
                key = self._anchor_key(widget)
                return (key, widget.y() - value) if key is not None else None
        return None

    def _anchor_key(self, widget: QWidget) -> tuple[object, ...] | None:
        if isinstance(widget, _JournalCard):
            return ("entry", *self._entry_key(widget.entry))
        if isinstance(widget, QLabel) and widget.objectName() == "journalDayHeader":
            return ("day", widget.text())
        return None

    def _restore_scroll_anchor(
        self, key: tuple[object, ...], offset: int, added: list[QWidget]
    ) -> None:
        """Lay out the cards now and scroll so the item ``key`` names sits at ``offset`` again.

        ``added`` are the widgets put in since the anchor was taken, new or replacing others.
        """

        # A layout shows a widget added to it later, and a hidden one takes no
        # room. Then the content lays itself out on its layout request, and the
        # scroll area fits it and its scroll bar on theirs.
        for widget in added:
            widget.show()
        QCoreApplication.sendPostedEvents(self._content, QEvent.Type.LayoutRequest)
        QCoreApplication.sendPostedEvents(self._scroll.viewport(), QEvent.Type.LayoutRequest)
        QCoreApplication.sendPostedEvents(self._scroll, QEvent.Type.LayoutRequest)
        for index in range(self._content_layout.count()):
            widget = self._content_layout.itemAt(index).widget()
            if widget is not None and self._anchor_key(widget) == key:
                self._scroll.verticalScrollBar().setValue(widget.y() - offset)
                return

    def _replace_card(self, position: int, entry: JournalEntry) -> _JournalCard:
        old_card = self._content_layout.takeAt(position).widget()
        focus = QApplication.focusWidget()
        had_focus = focus is old_card or (focus is not None and old_card.isAncestorOf(focus))
        card = self._build_entry_card(entry)
        if self._card_to_reveal is old_card:
            self._card_to_reveal = None
        old_card.hide()
        old_card.deleteLater()
        self._content_layout.insertWidget(position, card)
        if had_focus:
            # Focus only lands on a shown widget, and the layout shows a new one later.
            card.show()
            card.setFocus()
        return card

    def _rebuild_view(self) -> None:
        self._card_to_reveal = None
        while self._content_layout.count():
            item = self._content_layout.takeAt(0)
            widget = item.widget()
            if widget is self._empty_label:
                # The empty-state label lives for the widget's lifetime; detach it only.
                widget.hide()
            elif widget is not None:
                widget.hide()
                widget.deleteLater()

        if not self._shown.days:
            self._empty_label.setText(
                _NO_FINDINGS_TEXT if self._findings_only.isChecked() else _NO_ENTRIES_TEXT
            )
            self._content_layout.addWidget(self._empty_label)
            self._empty_label.show()
            self._content_layout.addStretch(1)
            return

        for day in reversed(self._shown.days):
            self._content_layout.addWidget(self._build_day_header(day.date_label))
            for entry in reversed(day.entries):
                self._content_layout.addWidget(self._build_entry_card(entry))

        self._content_layout.addStretch(1)

    def _build_day_header(self, date_label: str) -> QLabel:
        day_label = QLabel(date_label, self._content)
        day_label.setObjectName("journalDayHeader")
        return day_label

    def _build_entry_card(self, entry: JournalEntry) -> _JournalCard:
        card = _JournalCard(entry, self._route_exists, self._content)
        card.open_requested.connect(self.open_route_requested)
        # A card that was open comes back open, without pulling the page back to it.
        if self._entry_key(entry) in self._expanded_entries:
            card.set_expanded(True)
        card.expanded_changed.connect(self._on_card_expanded)
        return card

    @staticmethod
    def _entry_key(entry: JournalEntry) -> tuple[datetime, str]:
        """What stays the same when a card is rebuilt, as when its batch gains a completion."""

        return (entry.timestamp, entry.title)

    def _route_exists(self, route: str) -> bool:
        return self._route_checker is not None and self._route_checker(route)

    def _on_card_expanded(self, expanded: bool) -> None:
        """Bring a card that opened into view once the page has laid it out."""

        card = self.sender()
        if not isinstance(card, _JournalCard):
            return
        key = self._entry_key(card.entry)
        if expanded:
            self._expanded_entries.add(key)
            set_screen_tab_order(self)
            self._card_to_reveal = card
            self._reveal_timer.start()
        else:
            self._expanded_entries.discard(key)

    def _reveal_expanded_card(self) -> None:
        if self._card_to_reveal is not None:
            self._scroll.ensureWidgetVisible(self._card_to_reveal, 0, 0)
            self._card_to_reveal = None

    def _cards(self) -> list[_JournalCard]:
        return [
            item.widget()
            for index in range(self._content_layout.count())
            if isinstance((item := self._content_layout.itemAt(index)).widget(), _JournalCard)
        ]

    def _export_journal(self) -> None:
        """Save what the page shows, oldest first, as the file type chosen in the save dialog."""

        if self._stale:
            self._refresh()
        shown = self._shown
        if not (shown.project_name and shown.days):
            return
        path = ask_save_path(
            self,
            "Export journal",
            f"{self._safe_name(shown.project_name)}-journal{TEXT_FORMAT.suffix}",
            (TEXT_FORMAT, MARKDOWN_FORMAT),
        )
        if path is None:
            return
        # Records may have come in while the dialog was open; save what the page shows now.
        shown = self._shown
        format_name = "markdown" if path.suffix.lower() == MARKDOWN_FORMAT.suffix else "text"
        if not write_export(
            self, path, lambda target: export_journal(shown, target, format_name=format_name)
        ):
            return

        report_export_saved(self, path)

    @staticmethod
    def _safe_name(project_name: str) -> str:
        cleaned = "".join(
            character if character.isalnum() or character in {"-", "_"} else "_"
            for character in project_name.strip()
        )
        return cleaned.strip("_") or "project"
