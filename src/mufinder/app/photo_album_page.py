"""The ``Photo album`` page: the project's photos, and what can be done with them."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from PySide6.QtCore import QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QListView,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.page_layout import PageHeader
from mufinder.app.theme import SPACING, make_empty_state_label, page_margins
from mufinder.app.workflow_table_utils import bind_delete_shortcuts
from mufinder.app.wrapping_layout import WrappingRowLayout

#: The size thumbnails are listed at, in pixels; they are kept at twice it.
THUMBNAIL_PX = 200


@dataclass(frozen=True, slots=True)
class PhotoCard:
    """What the page shows of one photo."""

    id: UUID
    name: str
    source_name: str
    date: str
    thumbnail: QPixmap
    #: Whether it is out of date or its source is gone, in a few words.
    warning: str = ""


class PhotoAlbumPage(QWidget):
    """Thumbnails of the photos over their names, and buttons for the ones selected."""

    open_requested = Signal(object)
    rename_requested = Signal(object)
    export_requested = Signal(object)
    source_requested = Signal(object)
    #: Lists of photos' ids.
    duplicate_requested = Signal(list)
    delete_requested = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._cards: dict[UUID, PhotoCard] = {}
        self._empty = make_empty_state_label(
            "No photos yet. Open a structure in Photo mode with the camera button of its "
            "viewer, and choose Save to album."
        )
        self.list = QListWidget()
        self.list.setAccessibleName("Photos")
        self.list.setViewMode(QListView.ViewMode.IconMode)
        self.list.setMovement(QListView.Movement.Static)
        self.list.setResizeMode(QListView.ResizeMode.Adjust)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setWordWrap(True)
        self.list.setIconSize(QSize(THUMBNAIL_PX, THUMBNAIL_PX))
        self.list.setSpacing(SPACING.md)
        self.list.itemDoubleClicked.connect(lambda _item: self._ask_one(self.open_requested))
        for key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            shortcut = QShortcut(QKeySequence(key), self.list)
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
            shortcut.activated.connect(lambda: self._ask_one(self.open_requested))
        bind_delete_shortcuts(self.list, self._ask_delete, action="deleting photos")
        self.list.itemSelectionChanged.connect(self._show_what_is_possible)

        one = (
            ("Open", "Open the photo in Photo mode.", self.open_requested),
            ("Rename…", "Give the photo another name.", self.rename_requested),
            ("Export…", "Save the photo as a PDF, SVG, PNG or TIFF file.", self.export_requested),
            (
                "Open source page",
                "Show the page that the photo was made from.",
                self.source_requested,
            ),
        )
        self._open, self._rename, self._export, self._source = (
            self._button(text, tip, lambda signal=signal: self._ask_one(signal))
            for text, tip, signal in one
        )
        self._duplicate = self._button(
            "Duplicate",
            "Make a copy of each photo selected.",
            lambda: self.duplicate_requested.emit(self.selected_ids()),
        )
        self._delete = self._button("Delete", "Delete the photos selected.", self._ask_delete)

        actions = WrappingRowLayout(spacing=SPACING.sm)
        for button in (
            self._open,
            self._rename,
            self._duplicate,
            self._export,
            self._source,
            self._delete,
        ):
            actions.addWidget(button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(SPACING.md)
        layout.addWidget(
            PageHeader("Photo album", "Figures of structures made in Photo mode and kept here.")
        )
        layout.addLayout(actions)
        layout.addWidget(self._empty, 1)
        layout.addWidget(self.list, 1)
        self.set_photos([])

    def set_photos(self, cards: Sequence[PhotoCard]) -> None:
        """List ``cards``, keeping the selection."""

        selected = set(self.selected_ids())
        self._cards = {card.id: card for card in cards}
        with QSignalBlocker(self.list):
            self.list.clear()
            for card in cards:
                lines = [card.name, *filter(None, [card.source_name, card.date, card.warning])]
                picture = QIcon(card.thumbnail)
                # A selected photo keeps its colours; its name is marked instead.
                picture.addPixmap(card.thumbnail, QIcon.Mode.Selected)
                item = QListWidgetItem(picture, "\n".join(lines))
                item.setData(Qt.ItemDataRole.UserRole, card.id)
                item.setData(Qt.ItemDataRole.AccessibleTextRole, ", ".join(lines))
                item.setToolTip(card.name)
                item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
                self.list.addItem(item)
                item.setSelected(card.id in selected)
        self._empty.setVisible(not cards)
        self.list.setVisible(bool(cards))
        self._show_what_is_possible()

    def selected_ids(self) -> list[UUID]:
        """The photos selected, in the order they are listed."""

        items = (self.list.item(row) for row in range(self.list.count()))
        return [item.data(Qt.ItemDataRole.UserRole) for item in items if item.isSelected()]

    def select(self, photo_ids: Sequence[UUID]) -> None:
        for row in range(self.list.count()):
            item = self.list.item(row)
            chosen = item.data(Qt.ItemDataRole.UserRole) in photo_ids
            item.setSelected(chosen)
            if chosen:
                self.list.scrollToItem(item)

    def _button(self, text: str, tooltip: str, act) -> QPushButton:
        button = QPushButton(text)
        button.setToolTip(tooltip)
        button.clicked.connect(lambda _checked=False: act())
        return button

    def _ask_one(self, signal) -> None:
        selected = self.selected_ids()
        if len(selected) == 1:
            signal.emit(selected[0])

    def _ask_delete(self) -> None:
        if selected := self.selected_ids():
            self.delete_requested.emit(selected)

    def _show_what_is_possible(self) -> None:
        selected = self.selected_ids()
        for button in (self._open, self._rename, self._export):
            button.setEnabled(len(selected) == 1)
        self._source.setEnabled(len(selected) == 1 and bool(self._cards[selected[0]].source_name))
        for button in (self._duplicate, self._delete):
            button.setEnabled(bool(selected))
