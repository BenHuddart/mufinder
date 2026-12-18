"""The accessible-name count shared by the page census and the job-table baseline.

A control counts as unnamed when it is a button whose text is empty or one
character, a line edit, combo box, spin box, item view or slider, and it has no
accessible name and no ``QLabel`` buddy. Line edits inside a combo or spin box,
table headers and an item view's own corner button are not counted.
"""

from __future__ import annotations

from collections.abc import Iterator

from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QAbstractSpinBox,
    QComboBox,
    QHeaderView,
    QLabel,
    QLineEdit,
    QSlider,
    QWidget,
)

from tests.support.keyboard import address

_COUNTED_KINDS = (
    QAbstractButton,
    QLineEdit,
    QComboBox,
    QAbstractSpinBox,
    QAbstractItemView,
    QSlider,
)


def counted_controls(area: QWidget) -> Iterator[QWidget]:
    """The visible controls under ``area`` that the count considers."""

    for widget in area.findChildren(QWidget):
        if not isinstance(widget, _COUNTED_KINDS) or not widget.isVisible():
            continue
        if isinstance(widget, QLineEdit) and isinstance(
            widget.parent(), (QComboBox, QAbstractSpinBox)
        ):
            continue
        if isinstance(widget, QHeaderView) and isinstance(widget.parent(), QAbstractItemView):
            # A view's own header is part of the view, which carries the name.
            continue
        if type(widget).__name__ == "QAbstractButton" and isinstance(
            widget.parent(), QAbstractItemView
        ):
            continue
        yield widget


def buddy_addresses(parent: QWidget) -> set[int]:
    """The address of every widget that a ``QLabel`` under ``parent`` labels as its buddy."""

    return {address(label.buddy()) for label in parent.findChildren(QLabel) if label.buddy()}


def is_unnamed(widget: QWidget, buddies: set[int]) -> bool:
    """Whether a screen reader could announce ``widget`` only by its kind."""

    text = widget.text().strip() if isinstance(widget, QAbstractButton) else ""
    return len(text) <= 1 and not widget.accessibleName() and address(widget) not in buddies


def describe_unnamed(widget: QWidget) -> str:
    """An unnamed control in a failure message: its kind, text and tooltip."""

    text = widget.text() if isinstance(widget, QAbstractButton) else ""
    return f"{type(widget).__name__}(text={text!r}, tooltip={widget.toolTip()[:60]!r})"


def unnamed_controls(area: QWidget, buddies: set[int] = frozenset()) -> list[str]:
    """Each unnamed control under ``area``, described."""

    return [describe_unnamed(w) for w in counted_controls(area) if is_unnamed(w, buddies)]
