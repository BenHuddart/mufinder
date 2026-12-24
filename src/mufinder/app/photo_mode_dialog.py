"""Photo mode: the window that lays a structure out as a figure for a paper."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractButton,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.decimal_input import DecimalLineEdit
from mufinder.app.export_dialogs import (
    PNG_FORMAT,
    ask_save_path,
    report_export_saved,
    write_export,
)
from mufinder.app.help_bubble import help_button
from mufinder.app.photo_canvas import TRIAD_SIDES_MM, PhotoCanvas
from mufinder.app.photo_renderer import PhotoRenderer
from mufinder.app.screen_utils import clamped_size
from mufinder.app.theme import SPACING, page_margins, style_viewer_toggle_button
from mufinder.app.viewer_dialog import StructureViewerDialog
from mufinder.app.wrapping_layout import WrappingRowLayout
from mufinder.domain.photos import PhotoCamera, PhotoScene
from mufinder.science.photo_scene import looking_along

#: The page a figure starts on: one column of a journal wide.
_FIRST_PAGE_MM = (86.0, 70.0)
_PAGE_SIDES_MM = (20.0, 400.0)
_EXPORT_DPI = 600.0
_MOUSE_HELP = """\
Right-drag to rotate the structure
Middle-drag to move it on the page
Scroll to zoom the structure
Drag the axes to move them, or their corner to resize them
Pinch, or hold {key} and scroll, to look closer at the page"""


class PhotoModeDialog(StructureViewerDialog):
    """Lay ``scene`` out on a page, starting from ``camera``'s side, and export it."""

    def __init__(
        self, scene: PhotoScene, camera: PhotoCamera, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Photo mode")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self._scene = scene
        self._first_camera = camera
        renderer = self.hold_viewer(PhotoRenderer())
        self._canvas = PhotoCanvas(renderer, scene, camera, _FIRST_PAGE_MM, self)

        self._cell = _toggle("Cell", "Show or hide the unit-cell outline.", scene.show_cell)
        self._bonds = _toggle("Bonds", "Show or hide nearest-neighbour bonds.", scene.show_bonds)
        self._axes = _toggle("Axes", "Show or hide the lattice axes.", True)
        for toggle in (self._cell, self._bonds, self._axes):
            toggle.toggled.connect(self._show_parts)

        self._views = [self._view_button(axis, name) for axis, name in enumerate("abc")]
        self._reset = _button(
            "Reset view", "Look from where Photo mode opened, fitted to the page."
        )
        self._reset.clicked.connect(lambda: self._canvas.look(self._first_camera))

        self._width = self._mm_field(
            "Page width in mm", lambda: self._canvas.page_mm()[0], _PAGE_SIDES_MM
        )
        self._height = self._mm_field(
            "Page height in mm", lambda: self._canvas.page_mm()[1], _PAGE_SIDES_MM
        )
        for field in (self._width, self._height):
            field.editingFinished.connect(self._resize_page)
        self._axes_size = self._mm_field(
            "Axes size in mm", self._canvas.triad_side_mm, TRIAD_SIDES_MM
        )
        self._axes_size.editingFinished.connect(self._resize_axes)
        self._canvas.triad_side_changed.connect(self._show_axes_size)

        self._zoom_out = _button("Zoom out", "Look at the page from further away.")
        self._zoom_in = _button("Zoom in", "Look closer at the page. The figure does not change.")
        self._fit_page = _button("Fit page", "Show the whole page.")
        self._actual_size = _button("Actual size", "Show the page at its size on paper.")
        self._zoom_label = QLabel()
        self._zoom_label.setAccessibleName("Page zoom")
        self._zoom_label.setMinimumWidth(self._zoom_label.fontMetrics().horizontalAdvance("1600%"))
        self._zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._canvas.page_zoom_changed.connect(
            lambda zoom: self._zoom_label.setText(f"{100.0 * zoom:.0f}%")
        )
        for button, act, keys in (
            (self._zoom_out, self._canvas.zoom_page_out, QKeySequence.StandardKey.ZoomOut),
            (self._zoom_in, self._canvas.zoom_page_in, QKeySequence.StandardKey.ZoomIn),
            (self._fit_page, self._canvas.fit_page, QKeySequence("Ctrl+0")),
            (self._actual_size, lambda: self._canvas.set_page_zoom(1.0), QKeySequence("Ctrl+1")),
        ):
            button.clicked.connect(lambda _checked=False, act=act: act())
            shortcut = QShortcut(self)
            shortcut.setKeys(keys)
            shortcut.activated.connect(act)

        self._export = _button(
            "Export PNG…", "Save the page as a PNG at 600 dpi with a transparent background."
        )
        self._export.clicked.connect(self._export_png)
        self._close = _button("Close", "Close Photo mode. The figure is not kept.")
        self._close.clicked.connect(self.reject)

        self._build_layout()
        self.resize(clamped_size(self, 1200, 900))

    def _build_layout(self) -> None:
        above = WrappingRowLayout(spacing=SPACING.md)
        above.addWidget(self._group(self._cell, self._bonds, self._axes))
        above.addWidget(self._group(*self._views, self._reset))
        above.addWidget(
            self._group(QLabel("Page"), self._width, QLabel("×"), self._height, QLabel("mm"))
        )
        above.addWidget(self._group(QLabel("Axes size"), self._axes_size, QLabel("mm")))
        key = QKeySequence(Qt.KeyboardModifier.ControlModifier).toString(
            QKeySequence.SequenceFormat.NativeText
        )
        above.addWidget(
            help_button(
                _MOUSE_HELP.format(key=key.rstrip("+")),
                accessible_name="About the mouse controls",
                parent=self,
            )
        )
        below = QHBoxLayout()
        below.setSpacing(SPACING.xs)
        for widget in (
            self._zoom_out,
            self._zoom_label,
            self._zoom_in,
            self._fit_page,
            self._actual_size,
        ):
            below.addWidget(widget)
        below.addStretch(1)
        below.addWidget(self._export)
        below.addWidget(self._close)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(SPACING.sm)
        layout.addLayout(above)
        layout.addWidget(self._canvas, stretch=1)
        layout.addLayout(below)

    def _group(self, *widgets: QWidget) -> QWidget:
        group = QWidget(self)
        row = QHBoxLayout(group)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(SPACING.xs)
        for widget in widgets:
            row.addWidget(widget)
        return group

    def _view_button(self, axis: int, name: str) -> QPushButton:
        button = _button(name, f"Look along the {name} lattice vector.")
        button.setAccessibleName(f"Look along {name}")
        button.setFixedWidth(button.fontMetrics().horizontalAdvance(name) + 28)
        button.clicked.connect(lambda: self._canvas.look(looking_along(self._scene, axis)))
        return button

    def _mm_field(
        self, name: str, current: Callable[[], float], limits: tuple[float, float]
    ) -> DecimalLineEdit:
        """A size in mm; a blank field goes back to the ``current`` one."""

        field = DecimalLineEdit(
            self,
            text=f"{current():g}",
            minimum=limits[0],
            maximum=limits[1],
            decimals=1,
            standard_notation=True,
            restore_value=current,
        )
        field.setAccessibleName(name)
        field.setToolTip(f"{name}, from {limits[0]:g} to {limits[1]:g}.")
        field.set_width_for_values("400.0", "400.0")
        return field

    def _show_parts(self) -> None:
        self._canvas.show_parts(
            cell=self._cell.isChecked(),
            bonds=self._bonds.isChecked(),
            triad=self._axes.isChecked(),
        )

    def _resize_page(self) -> None:
        self._canvas.set_page_mm(self._width.value(), self._height.value())

    def _resize_axes(self) -> None:
        self._canvas.set_triad_side_mm(self._axes_size.value())
        self._show_axes_size(self._canvas.triad_side_mm())

    def _show_axes_size(self, side: float) -> None:
        self._axes_size.setText(f"{side:.1f}".removesuffix(".0"))

    def _export_png(self) -> None:
        path = ask_save_path(self, "Export figure as PNG", "figure.png", (PNG_FORMAT,))
        if path is None:
            return

        def write(target: Path) -> None:
            if not self._canvas.figure_image(_EXPORT_DPI).save(str(target), "PNG"):
                raise OSError("the image could not be written")

        if write_export(self, path, write):
            report_export_saved(self, path)


def _button(text: str, tooltip: str) -> QPushButton:
    button = QPushButton(text)
    button.setToolTip(tooltip)
    # Enter in a page-size field sets the size and presses nothing.
    button.setAutoDefault(False)
    return button


def _toggle(text: str, tooltip: str, checked: bool) -> QAbstractButton:
    button = _button(text, tooltip)
    button.setCheckable(True)
    button.setChecked(checked)
    style_viewer_toggle_button(button)
    return button
