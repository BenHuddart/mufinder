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
from PySide6.QtGui import QAccessible, QTextDocumentFragment
from PySide6.QtWidgets import QAbstractButton, QLabel, QTableWidget

from mufinder.app.eliding_label import ZERO_WIDTH_SPACE
from mufinder.app.param_dialog import ParameterDialog
from tests.support.job_tables import answer_parameter_dialogs
from tests.support.qt import click_button, pump_until, select_table_rows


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

    The text and the tooltip drop the zero-width spaces that let a long name wrap.
    """

    label = dialog.findChild(QLabel, "parameterDialogIntro")
    assert label is not None, "the parameter dialog has no intro line"
    interface = QAccessible.queryAccessibleInterface(label)
    assert interface is not None
    tooltip = QTextDocumentFragment.fromHtml(label.toolTip()).toPlainText()
    return DialogIntro(
        label.text().replace(ZERO_WIDTH_SPACE, ""),
        interface.text(QAccessible.Text.Name),
        tooltip.strip("\n").replace(ZERO_WIDTH_SPACE, ""),
    )


def record_parameter_dialog_intros(monkeypatch: pytest.MonkeyPatch) -> list[DialogIntro]:
    """Cancel every parameter dialog as it opens, recording its intro line."""

    opened: list[DialogIntro] = []
    answer_parameter_dialogs(
        monkeypatch, on_open=lambda dialog: opened.append(dialog_intro(dialog)), accept=False
    )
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

    click_button(table.cellWidget(rows[0], configure_column))
    select_table_rows(table, rows)
    click_button(batch_button)

    assert len(opened) == 2
    for intro, expected in zip(opened, (one, several), strict=True):
        assert intro.text.split("\n")[0] == expected, intro.text
        assert intro.accessible_name.split("\n")[0] == expected, intro.accessible_name


#: Dialog widths, from the narrowest a dialog allows, at which a test makes it as short as it can be.
SHORTEST_WIDTHS = (141, 220, 300, 480, 600)


def overlaps_at_the_shortest(dialog: ParameterDialog) -> list[str]:
    """Return what the intro line overlaps at each of :data:`SHORTEST_WIDTHS`, made as short as it goes.

    The dialog is shown and resized to each width with a height of 1, which the
    window raises to the least it allows; at each, every visible item of the
    dialog's own layout is compared with the intro line. An empty list means
    the line never overlaps another widget.
    """

    dialog.show()
    found: list[str] = []
    for width in SHORTEST_WIDTHS:
        for _ in range(2):
            dialog.resize(width, 1)
            pump_until(lambda: False, timeout=0.05)
        found.extend(
            f"at {dialog.width()}x{dialog.height()}: {clash}" for clash in _intro_overlaps(dialog)
        )
    return found


def _intro_overlaps(dialog: ParameterDialog) -> list[str]:
    label = dialog.findChild(QLabel, "parameterDialogIntro")
    assert label is not None, "the parameter dialog has no intro line"
    layout = dialog.layout()
    clashes = []
    for index in range(layout.count()):
        item = layout.itemAt(index)
        widget = item.widget()
        if widget is label or (widget is not None and not widget.isVisible()):
            continue
        area = item.geometry()
        if area.height() > 0 and area.intersects(label.geometry()):
            name = widget.objectName() or type(widget).__name__ if widget is not None else "row"
            clashes.append(f"{name} {area.getRect()} under the line {label.geometry().getRect()}")
    return clashes
