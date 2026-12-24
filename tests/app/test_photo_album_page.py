"""The ``Photo album`` page: what it lists, and what its buttons ask for."""

from __future__ import annotations

from uuid import uuid4

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtTest import QTest
import pytest

from mufinder.app.photo_album_page import PhotoAlbumPage, PhotoCard

_CARDS: list[PhotoCard] = []


@pytest.fixture
def page(qapp, monkeypatch):
    # A picture needs the application to be running.
    picture = QPixmap(20, 20)
    cards = [
        PhotoCard(uuid4(), "Sites", "Host Structure", "2026-12-24", picture),
        PhotoCard(uuid4(), "Preview", "", "2026-12-23", picture),
    ]
    monkeypatch.setitem(globals(), "_CARDS", cards)
    page = PhotoAlbumPage()
    page.resize(700, 500)
    page.show()
    yield page
    page.close()


def _enabled(page) -> list[str]:
    buttons = (page._open, page._rename, page._duplicate, page._export, page._source, page._delete)
    return [button.text() for button in buttons if button.isEnabled()]


def test_the_page_lists_photos_and_says_how_to_make_one_when_there_are_none(page) -> None:
    assert page._empty.isVisible() and not page.list.isVisible()
    assert _enabled(page) == []
    page.set_photos(_CARDS)
    assert page.list.isVisible() and not page._empty.isVisible()
    assert page.list.item(0).text() == "Sites\nHost Structure\n2026-12-24"
    assert page.list.item(1).text() == "Preview\n2026-12-23"


def test_the_buttons_follow_the_selection_which_outlives_a_refresh(page) -> None:
    page.set_photos(_CARDS)
    page.select([_CARDS[0].id])
    every = ["Open", "Rename…", "Duplicate", "Export…", "Open source page", "Delete"]
    assert _enabled(page) == every
    page.set_photos(_CARDS[::-1])
    assert page.selected_ids() == [_CARDS[0].id]
    page.select([_CARDS[1].id])
    assert _enabled(page) == [name for name in every if name != "Open source page"]
    page.select([card.id for card in _CARDS])
    assert _enabled(page) == ["Duplicate", "Delete"]


@pytest.mark.parametrize(
    ("signal", "press"),
    [
        ("open_requested", lambda page: page._open.click()),
        ("open_requested", lambda page: page.list.itemDoubleClicked.emit(page.list.item(0))),
        ("open_requested", lambda page: QTest.keyClick(page.list, Qt.Key.Key_Return)),
        ("rename_requested", lambda page: page._rename.click()),
        ("export_requested", lambda page: page._export.click()),
        ("source_requested", lambda page: page._source.click()),
    ],
)
def test_one_photo_is_asked_for(qapp, page, signal, press) -> None:
    page.set_photos(_CARDS)
    page.select([_CARDS[0].id])
    page.activateWindow()
    page.list.setFocus()
    qapp.processEvents()
    asked = []
    getattr(page, signal).connect(asked.append)
    press(page)
    assert asked == [_CARDS[0].id]


@pytest.mark.parametrize("key", [Qt.Key.Key_Delete, Qt.Key.Key_Backspace, None])
def test_every_photo_selected_is_deleted(qapp, page, key) -> None:
    page.set_photos(_CARDS)
    page.select([card.id for card in _CARDS])
    page.activateWindow()
    page.list.setFocus()
    qapp.processEvents()
    asked = []
    page.delete_requested.connect(asked.append)
    if key is None:
        page._delete.click()
    else:
        QTest.keyClick(page.list, key)
    assert asked == [[card.id for card in _CARDS]]
