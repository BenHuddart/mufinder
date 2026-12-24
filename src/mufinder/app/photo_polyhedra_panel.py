"""The coordination polyhedra's tab in Photo mode's side panel."""

from __future__ import annotations

from dataclasses import fields

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QLabel, QVBoxLayout, QWidget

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
from mufinder.app.theme import SPACING, page_margins, style_hint_text
from mufinder.domain.photos import PolyhedraStyle, Vector
from mufinder.domain.text import plural
from mufinder.science.photo_polyhedra import centre_groups
from mufinder.science.photo_scene import as_styled
from mufinder.services.photo_editing import PhotoEditor

_LENGTHS = (0.1, 10.0)
_OPACITIES = (5.0, 100.0)


class PhotoPolyhedraPanel(QWidget):
    """Edits the polyhedra of ``editor``'s figure, and says so with ``edited``."""

    edited = Signal()

    def __init__(self, editor: PhotoEditor, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._editor = editor
        self.centres = QComboBox()
        self.centres.setAccessibleName("Atoms at the centres")
        self.centres.activated.connect(lambda _row: self.refresh())
        self.shown = QCheckBox("Show")
        self.shown.setAccessibleName("Show polyhedra about these atoms")
        self.shown.clicked.connect(lambda on: self._style(shown=on))
        self.neighbours = QComboBox()
        self.neighbours.setAccessibleName("Atoms at the corners")
        self.neighbours.activated.connect(
            lambda _row: self._style(neighbour=self.neighbours.currentText())
        )
        self.longest = panel_field(
            "Longest distance from centre to corner in Å", _LENGTHS, lambda: self._now().longest
        )
        on_edit(self.longest, lambda value: self._style(longest=value))
        self.like_atom = QCheckBox("Same as the centre")
        self.like_atom.setAccessibleName("Colour the polyhedra as the atoms at their centres")
        self.like_atom.clicked.connect(
            lambda on: self._style(color=None if on else self._centre_colour())
        )
        self.colour = ColourButton("Polyhedra colour")
        self.colour.chosen.connect(lambda colour: self._style(color=colour))
        self.opacity = panel_field(
            "Polyhedra opacity in percent", _OPACITIES, lambda: 100.0 * self._now().opacity
        )
        on_edit(self.opacity, lambda value: self._style(opacity=value / 100.0))
        self.edges = QCheckBox("Edges")
        self.edges.setAccessibleName("Show the edges of the polyhedra")
        self.edges.setToolTip("Draw edges as wide as the unit cell's.")
        self.edges.clicked.connect(lambda on: self._style(edges=on))
        self.default = panel_button("Default style", "Draw these polyhedra as at first.")
        self.default.clicked.connect(self._restore)
        self.note = QLabel()
        self.note.setWordWrap(True)
        style_hint_text(self.note)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(SPACING.sm)
        layout.addWidget(panel_title("Coordination polyhedra"))
        layout.addLayout(panel_form(("Centres", panel_row(self.centres))))
        layout.addWidget(self.shown)
        layout.addLayout(
            panel_form(
                ("Corners", panel_row(self.neighbours)),
                ("Up to", with_unit(self.longest, "Å from the centre")),
                ("Colour", panel_row(self.colour, self.like_atom)),
                ("Opacity", with_unit(self.opacity, "%")),
            )
        )
        layout.addWidget(self.edges)
        layout.addLayout(panel_row(self.default))
        layout.addWidget(self.note)
        layout.addStretch(1)
        self.refresh()

    def refresh(self) -> None:
        """Show the chosen polyhedra as the edits now have them."""

        groups = centre_groups(self._editor.scene)
        for choice in (self.centres, self.neighbours):
            if [choice.itemText(row) for row in range(choice.count())] != groups:
                chosen = choice.currentText()
                choice.clear()
                choice.addItems(groups)
                choice.setCurrentIndex(max(0, choice.findText(chosen)))
        if not groups:
            return
        style = self._now()
        self.shown.setChecked(style.shown)
        self.neighbours.setCurrentIndex(self.neighbours.findText(style.neighbour))
        set_number(self.longest, style.longest)
        self.like_atom.setChecked(style.color is None)
        self.colour.set_colour(style.color or self._centre_colour())
        set_number(self.opacity, 100.0 * style.opacity)
        self.edges.setChecked(style.edges)
        for control in (
            self.neighbours,
            self.longest,
            self.like_atom,
            self.colour,
            self.opacity,
            self.edges,
        ):
            control.setEnabled(style.shown)
        self.default.setEnabled(style.shown and style != self._default())
        self.note.setText(self._found(style))

    def _found(self, style: PolyhedraStyle) -> str:
        if not style.shown:
            return ""
        centre = self.centres.currentText()
        count = sum(shape.group == centre for shape in self._editor.drawing().polyhedra)
        if count:
            return f"{plural(count, 'polyhedron', 'polyhedra')} in the figure."
        return (
            f"No {centre} in the figure has three or more {style.neighbour} atoms, not in a "
            f"line, within {style.longest:g} Å."
        )

    def _centre_colour(self) -> Vector:
        centre = self.centres.currentText()
        atom = next(atom for atom in self._editor.scene.atoms if atom.group == centre)
        return as_styled(atom, self._editor.edits).color

    def _now(self) -> PolyhedraStyle:
        """The style of the chosen polyhedra, or the one they would start with."""

        return self._editor.polyhedra(self.centres.currentText())

    def _default(self) -> PolyhedraStyle:
        return self._editor.default_polyhedra(self.centres.currentText())

    def _style(self, **parts: object) -> None:
        self._editor.style_polyhedra(self.centres.currentText(), **parts)
        self.edited.emit()

    def _restore(self) -> None:
        start = self._default()
        self._style(**{part.name: getattr(start, part.name) for part in fields(start)})
