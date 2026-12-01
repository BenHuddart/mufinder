"""Reading the line a parameter dialog opens with, as shown and as a screen reader hears it.

Every parameter dialog opened from a job table names the rows it applies to in
its intro line (``included_rows_text`` in ``mufinder.app.workflow_dialogs``).
:func:`record_parameter_dialog_intros` cancels each dialog as it opens and
records that line, so a test can open the dialog through the page's own
buttons and check what it said.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QAccessible, QTextDocumentFragment
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractButton, QApplication, QDialog, QLabel, QTableWidget

from mufinder.app.eliding_label import ZERO_WIDTH_SPACE
from mufinder.app.param_dialog import ParameterDialog
from tests.support.qt import select_table_rows


@dataclass(frozen=True)
class DialogIntro:
    """A parameter dialog's intro line: its text, accessible name and tooltip.

    The tooltip is empty unless the line is cut short.
    """

    text: str
    accessible_name: str
    tooltip: str = ""


def dialog_intro(dialog: ParameterDialog) -> DialogIntro:
    """Return ``dialog``'s intro line as it reads; it must have one.

    The text drops the zero-width spaces that let a long name wrap.
    """

    label = dialog.findChild(QLabel, "parameterDialogIntro")
    assert label is not None, "the parameter dialog has no intro line"
    interface = QAccessible.queryAccessibleInterface(label)
    assert interface is not None
    tooltip = QTextDocumentFragment.fromHtml(label.toolTip()).toPlainText()
    return DialogIntro(
        label.text().replace(ZERO_WIDTH_SPACE, ""),
        interface.text(QAccessible.Text.Name),
        tooltip.strip("\n"),
    )


def record_parameter_dialog_intros(monkeypatch: pytest.MonkeyPatch) -> list[DialogIntro]:
    """Cancel every parameter dialog as it opens, recording its intro line."""

    opened: list[DialogIntro] = []

    def _exec(dialog: ParameterDialog) -> QDialog.DialogCode:
        opened.append(dialog_intro(dialog))
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(ParameterDialog, "exec", _exec)
    return opened


def check_dialog_names_rows(
    monkeypatch: pytest.MonkeyPatch,
    table: QTableWidget,
    *,
    configure_column: int,
    batch_button: QAbstractButton,
    one: str,
    several: str,
    rows: Sequence[int] = (0, 1, 2),
) -> None:
    """Check a job table's parameter dialog names the rows it opens for.

    A row's own Configure button opens the dialog for that row (the first of
    ``rows``), whose first line must be ``one``; ``Configure Selected
    Parameters…`` with ``rows`` selected must open with ``several``. The
    accessible name carries the same line. ``table`` must be shown.
    """

    opened = record_parameter_dialog_intros(monkeypatch)

    QTest.mouseClick(table.cellWidget(rows[0], configure_column), Qt.MouseButton.LeftButton)
    QApplication.processEvents()
    select_table_rows(table, rows)
    QTest.mouseClick(batch_button, Qt.MouseButton.LeftButton)
    QApplication.processEvents()

    assert len(opened) == 2
    for intro, expected in zip(opened, (one, several), strict=True):
        assert intro.text.split("\n")[0] == expected, intro.text
        assert intro.accessible_name.split("\n")[0] == expected, intro.accessible_name
