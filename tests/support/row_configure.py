"""A check that a job table's row Configure button opens its own row only.

Every job table offers three ways to configure rows: a row's own Configure
button, ``Configure Selected Parameters…`` and the row menu's ``Configure…``.
The row button opens its row alone, whatever is selected, without asking; the
other two open the selection. A row's remove button still asks whether to act
on the selection. :func:`check_row_configure_targets` drives all of that
through clicks, as the user would, for one table.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence

import pytest
from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractButton, QApplication, QTableWidget

from mufinder.app import selection_snapshot
from mufinder.app.selection_snapshot import SelectionScope
from mufinder.app.workflow_table_utils import CONFIGURE_ACTION_TEXT
from tests.support.row_menu import install_fake_menu, open_row_menu, trigger


def select_rows(table: QTableWidget, rows: Sequence[int]) -> None:
    """Make ``rows`` the table's selection."""

    model = table.selectionModel()
    model.clearSelection()
    for row in rows:
        model.select(
            table.model().index(row, 0),
            QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
        )


def selected_rows(table: QTableWidget) -> list[int]:
    return sorted(index.row() for index in table.selectionModel().selectedRows())


def _click(button: QAbstractButton) -> None:
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    QApplication.processEvents()


def check_row_configure_targets(
    monkeypatch: pytest.MonkeyPatch,
    table: QTableWidget,
    *,
    configure_column: int,
    batch_button: QAbstractButton,
    opened: list[set[Hashable]],
    key_at_row: Callable[[int], Hashable],
    remove_column: int | None = None,
    rows: Sequence[int] = (0, 1, 2),
    clicked_row: int = 1,
) -> None:
    """Check the three Configure entry points, and that remove still asks.

    ``table`` must be shown, with ``rows`` in it. ``opened`` collects the set
    of row keys each parameter dialog (or configure request) is opened for;
    the caller records into it from its own dialog hook.
    """

    asked: list[str] = []

    def _ask(_parent, title, *_args, **_kwargs) -> SelectionScope:
        asked.append(title)
        return SelectionScope.CANCEL

    monkeypatch.setattr(selection_snapshot, "ask_selection_scope", _ask)
    selection = [key_at_row(row) for row in rows]

    # A row's own Configure: that row alone, no question, selection kept.
    select_rows(table, rows)
    _click(table.cellWidget(clicked_row, configure_column))
    assert asked == []
    assert opened == [{key_at_row(clicked_row)}]
    assert selected_rows(table) == sorted(rows)

    # Configure Selected Parameters…: the selection.
    opened.clear()
    _click(batch_button)
    assert asked == []
    assert opened == [set(selection)]

    # The row menu's Configure…: the selection.
    opened.clear()
    select_rows(table, rows)
    install_fake_menu(monkeypatch)
    trigger(open_row_menu(table, row=clicked_row), CONFIGURE_ACTION_TEXT)
    assert asked == []
    assert opened == [set(selection)]

    if remove_column is None:
        return
    # A row's remove button on the selection still asks; cancelling keeps every row.
    opened.clear()
    select_rows(table, rows)
    count = table.rowCount()
    _click(table.cellWidget(clicked_row, remove_column))
    assert len(asked) == 1
    assert table.rowCount() == count
    assert opened == []
