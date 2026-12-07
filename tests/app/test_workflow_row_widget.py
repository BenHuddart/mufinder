"""The relaxed-site source table shared by Hyperfine Coupling and Quantum Corrections.

Both pages list the sites chosen for them with ``Add sites…``: an empty-table
text names the button, the Site cell is read-only, a chosen site that went
stale is greyed with the reason, and a chosen site that has not run is removed
after confirming, by Delete, Backspace or the row menu.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from mufinder.app import workflow_table_utils
from mufinder.app.hyperfine_coupling_widget import HyperfineCouplingWidget, HyperfineSourceRow
from mufinder.app.quantum_corrections_widget import QuantumCorrectionsWidget, QuantumSourceRow
from mufinder.app.theme import muted_text_brush
from mufinder.app.workflow_row_widget import (
    NO_SITES_TEXT,
    STALE_NOT_CONFIGURABLE_TEXT,
    STALE_REMOVAL_DETAIL_TEXT,
    RelaxedSiteSourceTableWidget,
)
from tests.support.qt import open_and_take_focus
from tests.support.row_menu import install_fake_menu, open_row_menu, trigger

STALE_REASON = "Its relaxation was run again, so this site no longer stands."


def _hyperfine_row(key: str, status: str = "ready", **fields) -> HyperfineSourceRow:
    values = {
        "key": key,
        "label": f"8c · {key}",
        "charge_state": "positive muon",
        "source_job": f"relax_{key}",
        "status": status,
    }
    return HyperfineSourceRow(**{**values, **fields})


def _quantum_row(key: str, status: str = "ready", **fields) -> QuantumSourceRow:
    values = {
        "key": key,
        "label": f"8c · {key}",
        "charge_state": "positive muon",
        "relative_energy": "0.000",
        "displacements": "9",
        "source_job": f"relax_{key}",
        "num_farms_display": "1",
        "status": status,
    }
    return QuantumSourceRow(**{**values, **fields})


PAGES: dict[str, tuple[type[RelaxedSiteSourceTableWidget], Callable[..., object], str]] = {
    "hyperfine": (HyperfineCouplingWidget, _hyperfine_row, "Hyperfine Coupling"),
    "quantum": (QuantumCorrectionsWidget, _quantum_row, "Quantum Corrections"),
}


@pytest.fixture(params=sorted(PAGES))
def page(request, qapp):
    widget_type, make_row, title = PAGES[request.param]
    widget = widget_type()
    yield widget, make_row, title
    widget.close()


def _remove_like_the_controller(widget: RelaxedSiteSourceTableWidget) -> list[list[str]]:
    """Record each removal and take the rows off, as the page's controller does."""

    removed: list[list[str]] = []

    def _remove(keys: list[str]) -> None:
        removed.append(list(keys))
        widget.set_sources([row for row in widget._source_rows if row.key not in keys])

    widget.remove_requested.connect(_remove)
    return removed


def test_an_empty_page_names_add_sites_in_place_of_the_table(page) -> None:
    widget, make_row, _title = page

    assert widget._sources_table.isHidden()
    assert not widget._empty_sites_label.isHidden()
    assert widget._empty_sites_label.text() == NO_SITES_TEXT

    widget.set_sources([make_row("a")])
    assert not widget._sources_table.isHidden()
    assert widget._empty_sites_label.isHidden()

    widget.set_sources([])
    assert widget._sources_table.isHidden()


def test_add_sites_asks_for_the_catalogue(page) -> None:
    widget, _make_row, _title = page
    requested: list[bool] = []
    widget.add_sites_requested.connect(lambda: requested.append(True))

    assert widget._add_sites_button.text() == "Add sites…"
    assert widget._add_sites_button.accessibleName() == "Add sites"
    widget._add_sites_button.click()

    assert requested == [True]


def test_the_site_cell_is_read_only(page) -> None:
    widget, make_row, _title = page
    widget.set_sources([make_row("a")])
    table = widget._sources_table

    assert table.editTriggers() == table.EditTrigger.NoEditTriggers
    assert not table.item(0, 0).flags() & Qt.ItemFlag.ItemIsEditable


@pytest.mark.parametrize("key", [Qt.Key.Key_Delete, Qt.Key.Key_Backspace])
def test_delete_keys_remove_a_chosen_site_that_has_not_run_after_confirming(
    page, key: Qt.Key, confirmed_destructive_actions
) -> None:
    widget, make_row, title = page
    widget.set_sources([make_row("a", removable=True), make_row("b", removable=True)])
    removed = _remove_like_the_controller(widget)

    open_and_take_focus(widget)
    widget._sources_table.selectRow(0)
    widget._sources_table.setFocus()
    QApplication.processEvents()
    QTest.keyClick(widget._sources_table, key)

    assert confirmed_destructive_actions == [
        {
            "title": "Remove site",
            "text": f"Remove 1 site from {title}?",
            "detail": "A removed site stays in the Site catalogue and can be added again.",
            "accept_label": "Remove 1 site",
            "reject_label": "Cancel",
        }
    ]
    assert removed == [["a"]]
    assert [row.key for row in widget._source_rows] == ["b"]
    assert widget._sources_table.hasFocus()


def test_removing_several_sites_counts_them_and_keeps_a_row_with_a_job(
    page, monkeypatch: pytest.MonkeyPatch, confirmed_destructive_actions
) -> None:
    widget, make_row, title = page
    widget.set_sources(
        [
            make_row("a", removable=True),
            make_row("b", "completed"),
            make_row("c", removable=True),
        ]
    )
    removed = _remove_like_the_controller(widget)
    install_fake_menu(monkeypatch)
    widget._sources_table.selectAll()

    trigger(open_row_menu(widget._sources_table), "Remove")

    assert confirmed_destructive_actions[0]["title"] == "Remove sites"
    assert confirmed_destructive_actions[0]["text"] == f"Remove 2 sites from {title}?"
    assert removed == [["a", "c"]]
    assert [row.key for row in widget._source_rows] == ["b"]


def test_declining_the_removal_changes_nothing(page, monkeypatch: pytest.MonkeyPatch) -> None:
    widget, make_row, _title = page
    widget.set_sources([make_row("a", removable=True)])
    removed = _remove_like_the_controller(widget)
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: False)
    open_and_take_focus(widget)
    widget._sources_table.selectRow(0)
    widget._sources_table.setFocus()
    QApplication.processEvents()

    QTest.keyClick(widget._sources_table, Qt.Key.Key_Delete)

    assert removed == []
    assert [row.key for row in widget._source_rows] == ["a"]


def test_the_row_menu_removes_the_site_it_opened_on_after_the_rows_reorder(
    page, monkeypatch: pytest.MonkeyPatch, confirmed_destructive_actions
) -> None:
    widget, make_row, _title = page
    widget.set_sources([make_row("a", removable=True), make_row("b", removable=True)])
    removed = _remove_like_the_controller(widget)
    install_fake_menu(monkeypatch)
    widget._sources_table.selectRow(0)
    menu = open_row_menu(widget._sources_table)

    # A refresh while the menu is open puts another site on the row it opened on.
    widget.set_sources([make_row("b", removable=True), make_row("a", removable=True)])
    trigger(menu, "Remove")

    assert removed == [["a"]]
    assert [row.key for row in widget._source_rows] == ["b"]


def test_a_row_with_a_job_is_not_removed_and_nothing_is_asked(
    page, monkeypatch: pytest.MonkeyPatch, confirmed_destructive_actions
) -> None:
    widget, make_row, _title = page
    widget.set_sources([make_row("a", "completed")])
    removed = _remove_like_the_controller(widget)
    open_and_take_focus(widget)
    widget._sources_table.selectRow(0)
    widget._sources_table.setFocus()
    QApplication.processEvents()

    QTest.keyClick(widget._sources_table, Qt.Key.Key_Delete)
    install_fake_menu(monkeypatch)
    menu = open_row_menu(widget._sources_table)

    assert confirmed_destructive_actions == []
    assert removed == []
    remove = menu.action("Remove")
    assert remove is not None and remove.enabled is False
    assert remove.tooltip == "Only a site that has not been run can be removed."


def test_the_row_menu_removes_a_chosen_site(page, monkeypatch, confirmed_destructive_actions):
    widget, make_row, _title = page
    widget.set_sources([make_row("a", removable=True)])
    removed = _remove_like_the_controller(widget)
    install_fake_menu(monkeypatch)
    widget._sources_table.selectRow(0)

    trigger(open_row_menu(widget._sources_table), "Remove")

    assert removed == [["a"]]


def test_configure_never_targets_a_stale_site(page) -> None:
    widget, make_row, _title = page
    widget.set_sources([make_row("a"), make_row("b", STALE_REASON, stale=True, removable=True)])
    requested: list[list[str]] = []
    widget.configure_requested.connect(lambda keys: requested.append(list(keys)))
    button = widget._batch_configure_button

    widget._sources_table.selectRow(1)
    assert not button.isEnabled()

    widget._sources_table.selectAll()
    assert button.isEnabled()
    button.click()

    assert requested == [["a"]]


def test_the_row_menu_configures_no_stale_site(page, monkeypatch: pytest.MonkeyPatch) -> None:
    widget, make_row, _title = page
    widget.set_sources([make_row("a"), make_row("b", STALE_REASON, stale=True, removable=True)])
    requested: list[list[str]] = []
    widget.configure_requested.connect(lambda keys: requested.append(list(keys)))
    install_fake_menu(monkeypatch)

    widget._sources_table.selectRow(1)
    configure = open_row_menu(widget._sources_table, row=1).action("Configure…")
    assert configure is not None and configure.enabled is False
    assert configure.tooltip == STALE_NOT_CONFIGURABLE_TEXT

    widget._sources_table.selectAll()
    trigger(open_row_menu(widget._sources_table), "Configure… (1 of 2)")
    assert requested == [["a"]]


def test_removing_a_stale_site_says_it_may_leave_the_catalogue(
    page, confirmed_destructive_actions
) -> None:
    widget, make_row, _title = page
    widget.set_sources([make_row("a", STALE_REASON, stale=True, removable=True)])
    _remove_like_the_controller(widget)
    widget._sources_table.selectRow(0)

    widget._remove_selected_sources()

    assert confirmed_destructive_actions[0]["detail"] == STALE_REMOVAL_DETAIL_TEXT


def test_the_selection_follows_its_sites_when_rows_are_added_ahead(page) -> None:
    widget, make_row, _title = page
    widget.set_sources([make_row("b"), make_row("c")])
    widget._sources_table.selectRow(1)

    widget.set_sources([make_row("a"), make_row("b"), make_row("c")])

    assert widget.selected_source_keys() == ["c"]


def test_a_stale_chosen_site_is_greyed_with_the_reason(page) -> None:
    widget, make_row, _title = page
    widget.set_sources([make_row("a"), make_row("b", STALE_REASON, stale=True, removable=True)])
    table = widget._sources_table
    muted = muted_text_brush().color().name()

    for column in range(table.columnCount()):
        item = table.item(1, column)
        if item is not None:
            assert item.toolTip().startswith(STALE_REASON)
            assert item.foreground().color().name() == muted
        cell = table.cellWidget(1, column)
        if cell is not None:
            assert not cell.isEnabled()
    assert STALE_REASON in [
        table.item(1, c).text() for c in range(table.columnCount()) if table.item(1, c)
    ]
