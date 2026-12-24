"""The spin arrows' tab in Photo mode's side panel."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QListWidget,
    QListWidgetItem,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.photo_style_panel import (
    ColourButton,
    on_edit,
    panel_button,
    panel_field,
    panel_form,
    panel_row,
    panel_title,
    set_number,
    with_unit,
)
from mufinder.app.theme import SPACING, STRUCTURE_OVERLAY_COLOURS, page_margins
from mufinder.domain.photos import SpinStyle
from mufinder.science.photo_spins import default_spin_length, spin_groups
from mufinder.services.photo_editing import PhotoEditor

_LENGTHS = (0.01, 100.0)
_RADII = (0.01, 1.0)


class PhotoSpinPanel(QWidget):
    """Edits the spin arrows of ``editor``'s figure, and says so with ``edited``."""

    edited = Signal()

    def __init__(self, editor: PhotoEditor, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._editor = editor
        self.show_spins = QCheckBox("Show")
        self.show_spins.setAccessibleName("Show spin arrows")
        self.show_spins.clicked.connect(lambda on: self._change(show_spins=on))
        self.groups = QListWidget()
        self.groups.setAccessibleName("Atoms with spin arrows")
        self.groups.setToolTip("Tick the kinds of atom to draw arrows on.")
        self.groups.setSizeAdjustPolicy(QListWidget.SizeAdjustPolicy.AdjustToContents)
        self.groups.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self.groups.itemChanged.connect(self._tick)
        self.length = panel_field("Arrow length in Å for each μB", _LENGTHS, self._length)
        self.radius = panel_field(
            "Arrow shaft radius in Å", _RADII, lambda: editor.edits.spins.radius
        )
        on_edit(self.length, lambda value: self._style(length=value))
        on_edit(self.radius, lambda value: self._style(radius=value))
        self.split = QCheckBox("Colour by direction")
        self.split.setToolTip("Give spins that point against the others a colour of their own.")
        self.split.clicked.connect(lambda on: self._style(split=on))
        self.colour = ColourButton("Spin colour")
        self.against_colour = ColourButton("Colour of opposite spins")
        self.colour.chosen.connect(lambda colour: self._style(color=colour))
        self.against_colour.chosen.connect(lambda colour: self._style(against_color=colour))
        self.default = panel_button("Default style", "Draw the arrows as at first.")
        self.default.clicked.connect(lambda: self._change(spins=SpinStyle()))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(SPACING.sm)
        layout.addWidget(panel_title("Spin arrows"))
        layout.addWidget(self.show_spins)
        layout.addWidget(self.groups)
        layout.addLayout(
            panel_form(
                ("Length", with_unit(self.length, "Å per μB")),
                ("Shaft radius", with_unit(self.radius, "Å")),
            )
        )
        layout.addWidget(self.split)
        layout.addLayout(
            panel_form(
                ("Colour", panel_row(self.colour)),
                ("Opposite", panel_row(self.against_colour)),
            )
        )
        layout.addLayout(panel_row(self.default))
        layout.addStretch(1)
        self.refresh()

    def refresh(self) -> None:
        """Show the arrows as the edits now have them."""

        style, shown = self._editor.edits.spins, self._editor.edits.show_spins
        self.show_spins.setChecked(shown)
        kinds = spin_groups(self._editor.scene)
        with QSignalBlocker(self.groups):
            if [self.groups.item(row).text() for row in range(self.groups.count())] != kinds:
                self.groups.clear()
                self.groups.addItems(kinds)
            for row, kind in enumerate(kinds):
                self.groups.item(row).setCheckState(
                    Qt.CheckState.Unchecked if kind in style.left_out else Qt.CheckState.Checked
                )
        set_number(self.length, self._length())
        set_number(self.radius, style.radius)
        self.split.setChecked(style.split)
        for button, colour, name in (
            (self.colour, style.color, STRUCTURE_OVERLAY_COLOURS.spin_up),
            (self.against_colour, style.against_color, STRUCTURE_OVERLAY_COLOURS.spin_down),
        ):
            button.set_colour(colour or QColor(name).getRgbF()[:3])
        for control in (self.groups, self.length, self.radius, self.split, self.colour):
            control.setEnabled(shown)
        self.against_colour.setEnabled(shown and style.split)
        self.default.setEnabled(style != SpinStyle())

    def _length(self) -> float:
        length = self._editor.edits.spins.length
        return default_spin_length(self._editor.scene) if length is None else length

    def _tick(self, item: QListWidgetItem) -> None:
        left_out = self._editor.edits.spins.left_out
        shown = item.checkState() == Qt.CheckState.Checked
        self._style(left_out=left_out - {item.text()} if shown else left_out | {item.text()})

    def _style(self, **parts: object) -> None:
        self._editor.style_spins(**parts)
        self.edited.emit()

    def _change(self, **parts: object) -> None:
        self._editor.change(**parts)
        self.edited.emit()
