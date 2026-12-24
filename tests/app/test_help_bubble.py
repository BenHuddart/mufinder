"""The help icon's keys: what Enter does on a page and in a dialog."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog, QPushButton, QToolButton, QVBoxLayout, QWidget
import pytest

from mufinder.app.help_bubble import HelpButton


class _GnomeToolButton(QToolButton):
    """A tool button that, as on a GNOME desktop, presses itself on Return and Enter."""

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.click()
            return
        super().keyPressEvent(event)


class _GnomeHelpButton(HelpButton, _GnomeToolButton):
    """The help icon on a tool button with GNOME's keys."""


@pytest.mark.parametrize(
    ("window_class", "key", "opens_help"),
    [
        (QWidget, Qt.Key.Key_Return, True),
        (QDialog, Qt.Key.Key_Return, False),
        (QDialog, Qt.Key.Key_Space, True),
    ],
    ids=["enter on a page", "enter in a dialog", "space in a dialog"],
)
def test_enter_is_left_to_a_dialogs_default_button(qapp, window_class, key, opens_help) -> None:
    """The dialog has no button box, so the theme's own Enter filter leaves it alone."""

    window = window_class()
    icon = _GnomeHelpButton("Drag to rotate", accessible_name="About the view")
    use = QPushButton("Use")
    layout = QVBoxLayout(window)
    layout.addWidget(icon)
    layout.addWidget(use)
    pressed: list[bool] = []
    use.clicked.connect(lambda: pressed.append(True))
    if window_class is QDialog:
        use.setDefault(True)
    window.show()
    qapp.processEvents()
    try:
        icon.setFocus()
        QTest.keyClick(icon, key)
        assert (icon.bubble() is not None) is opens_help
        assert bool(pressed) is not opens_help
    finally:
        if icon.bubble() is not None:
            icon.bubble().close()
        window.close()
        window.deleteLater()
