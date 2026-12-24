"""The isosurfaces' tab in Photo mode's side panel."""

from __future__ import annotations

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
from mufinder.domain.photos import SurfaceStyle, Vector
from mufinder.services.photo_editing import PhotoEditor

_OPACITIES = (5.0, 100.0)


class PhotoSurfacePanel(QWidget):
    """Edits the isosurfaces of ``editor``'s figure, and says so with ``edited``."""

    edited = Signal()

    def __init__(self, editor: PhotoEditor, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._editor = editor
        self.surfaces = QComboBox()
        self.surfaces.setAccessibleName("Isosurface to style")
        self.surfaces.addItems([surface.name for surface in editor.scene.surfaces])
        self.surfaces.activated.connect(lambda _row: self.refresh())
        self.shown = QCheckBox("Show")
        self.shown.setAccessibleName("Show this isosurface")
        self.shown.clicked.connect(lambda on: self._style(shown=on))
        self.colour = ColourButton("Isosurface colour")
        self.colour.chosen.connect(lambda colour: self._style(color=colour))
        self.opacity = panel_field(
            "Isosurface opacity in percent", _OPACITIES, lambda: 100.0 * self._now()[1]
        )
        on_edit(self.opacity, lambda value: self._style(opacity=value / 100.0))
        self.default = panel_button("Default style", "Draw this isosurface as at first.")
        self.default.clicked.connect(self._clear)
        hint = QLabel("Choose levels in the UEP window, then open Photo mode from there.")
        hint.setWordWrap(True)
        style_hint_text(hint)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(SPACING.sm)
        layout.addWidget(panel_title("Isosurfaces"))
        layout.addWidget(self.surfaces)
        layout.addWidget(self.shown)
        layout.addLayout(
            panel_form(
                ("Colour", panel_row(self.colour)),
                ("Opacity", with_unit(self.opacity, "%")),
            )
        )
        layout.addLayout(panel_row(self.default))
        layout.addWidget(hint)
        layout.addStretch(1)
        self.refresh()

    def refresh(self) -> None:
        """Show the chosen isosurface as the edits now have it."""

        row = self.surfaces.currentIndex()
        if row < 0:
            return
        style = self._editor.edits.surfaces.get(row, SurfaceStyle())
        colour, opacity = self._now()
        self.shown.setChecked(style.shown)
        self.colour.set_colour(colour)
        set_number(self.opacity, 100.0 * opacity)
        self.colour.setEnabled(style.shown)
        self.opacity.setEnabled(style.shown)
        self.default.setEnabled(row in self._editor.edits.surfaces)

    def _now(self) -> tuple[Vector, float]:
        """The colour and opacity of the chosen isosurface."""

        row = self.surfaces.currentIndex()
        surface = self._editor.scene.surfaces[row]
        style = self._editor.edits.surfaces.get(row, SurfaceStyle())
        return (
            style.color or surface.color,
            surface.opacity if style.opacity is None else style.opacity,
        )

    def _style(self, **parts: object) -> None:
        self._editor.style_surface(self.surfaces.currentIndex(), **parts)
        self.edited.emit()

    def _clear(self) -> None:
        self._editor.clear_surface(self.surfaces.currentIndex())
        self.edited.emit()
