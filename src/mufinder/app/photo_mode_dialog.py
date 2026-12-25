"""Photo mode: the window that lays a structure out as a figure for a paper."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QCloseEvent, QColor, QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractButton,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mufinder.app import workflow_table_utils
from mufinder.app.decimal_input import DecimalLineEdit
from mufinder.app.help_bubble import help_button
from mufinder.app.icons import icon
from mufinder.app.photo_canvas import PAGE_SIDES_MM, TRIAD_SIDES_MM, PhotoCanvas
from mufinder.app.photo_export import FigureExport, export_figure
from mufinder.app.photo_notes import MM_PER_INCH
from mufinder.app.photo_renderer import PhotoRenderer
from mufinder.app.photo_polyhedra_panel import PhotoPolyhedraPanel
from mufinder.app.photo_spin_panel import PhotoSpinPanel
from mufinder.app.photo_surface_panel import PhotoSurfacePanel
from mufinder.app.photo_style_panel import PhotoStylePanel
from mufinder.app.photo_text_panel import PhotoTextPanel
from mufinder.app.screen_utils import clamped_size
from mufinder.app.theme import (
    PAPER_COLOURS,
    SPACING,
    controls_scroll_area,
    page_margins,
    style_icon_button,
    style_tab_widget,
    style_viewer_toggle_button,
)
from mufinder.app.viewer_dialog import StructureViewerDialog
from mufinder.app.workflow_table_utils import bind_delete_shortcuts
from mufinder.app.wrapping_layout import WrappingRowLayout
from mufinder.domain.photos import (
    PhotoCamera,
    PhotoEdits,
    PhotoFigure,
    PhotoLabel,
    PhotoScene,
    PhotoState,
)
from mufinder.domain.text import listed, plural
from mufinder.science.photo_labels import name_of
from mufinder.science.photo_polyhedra import centre_groups
from mufinder.science.photo_spins import spin_groups
from mufinder.science.photo_scene import (
    at_angles,
    looking_along,
    rolled,
    turned,
    view_angles,
)
from mufinder.services.photo_editing import PhotoEditor
from mufinder.services.photo_sources import PhotoUpdate, SourceCheck

#: The page a figure starts on: one column of a journal wide.
_FIRST_PAGE_MM = (86.0, 70.0)
#: The page widths journals print at, in mm.
_WIDTHS = (("Other width", None), ("One column", 86.0), ("Two columns", 178.0))
#: The angles that may be typed, and the steps the turn buttons may take, in degrees.
_ANGLES_DEG = (-360.0, 360.0)
_TURN_STEPS_DEG = (0.1, 90.0)
_FIRST_TURN_STEP_DEG = 1.0
_MOUSE_HELP = """\
Click an atom, a bond or a text to select it
Shift-click to add it to the selection or take it away
Right-drag to rotate the structure
Middle-drag to move it on the page
Scroll to zoom the structure
Drag the axes, the legend or a label to move it, or the axes' corner to resize them
Arrow keys nudge the selected text, and with Shift by less
Double-click a label to change its text
Pinch, or hold {key} and scroll, to look closer at the page"""


#: How many of the changes lost in an update the question names.
_LOST_NAMED = 3
#: The longest side of the picture kept of a photo, in pixels.
_THUMBNAIL_PX = 400


@dataclass(frozen=True, slots=True)
class PhotoKeeper:
    """Where Photo mode saves a figure.

    ``save`` takes its name, the figure and a small picture of it, and says whether it was
    saved. ``name`` is the photo's, or for a new one the name to suggest. ``saved`` is the
    figure to open, or ``None`` for a new one.

    ``check`` says how a scene stands to what the project has now. ``update`` brings one up
    to date with its edits, or raises ``ValueError``.
    """

    save: Callable[[str, PhotoFigure, QImage], bool]
    name: str
    check: Callable[[PhotoScene], SourceCheck]
    update: Callable[[PhotoScene, PhotoEdits], PhotoUpdate]
    saved: PhotoFigure | None = None


class PhotoModeDialog(StructureViewerDialog):
    """Lay ``scene`` out on a page, starting from ``camera``'s side, to export or keep it."""

    def __init__(
        self,
        scene: PhotoScene,
        camera: PhotoCamera,
        parent: QWidget | None = None,
        *,
        keeper: PhotoKeeper | None = None,
    ) -> None:
        super().__init__(parent)
        self._keeper = keeper
        saved = keeper.saved if keeper is not None else None
        self._name = keeper.name if keeper is not None and saved is not None else None
        self._show_name()
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self._first_camera = camera
        renderer = self.hold_viewer(PhotoRenderer())
        self._editor = PhotoEditor(scene, saved.edits if saved is not None else None)
        page_mm = saved.page_mm if saved is not None else _FIRST_PAGE_MM
        self._canvas = PhotoCanvas(renderer, self._editor.drawing(), camera, page_mm, self)
        if saved is not None:
            self._canvas.set_camera(saved.camera)
            self._canvas.place_triad(saved.axes_side_mm, saved.axes_corner_mm)
            self._canvas.show_triad(saved.show_axes)
        self._panel = PhotoStylePanel(self._editor, self)
        self._panel.edited.connect(self._show_edits)
        self._panel.selection_wanted.connect(self._canvas.select)
        self._canvas.selection_changed.connect(
            lambda: self._panel.set_selection(
                self._canvas.selected_atoms(), self._canvas.selected_bonds()
            )
        )
        self._polyhedra_panel = PhotoPolyhedraPanel(self._editor, self)
        self._polyhedra_panel.edited.connect(self._show_edits)
        self._spin_panel = PhotoSpinPanel(self._editor, self)
        self._spin_panel.edited.connect(self._show_edits)
        self._surface_panel = PhotoSurfacePanel(self._editor, self)
        self._surface_panel.edited.connect(self._show_edits)
        self._text_panel = PhotoTextPanel(self._editor, self)
        self._text_panel.edited.connect(self._show_edits)
        self._text_panel.labels_wanted.connect(self._canvas.select_labels)
        self._text_panel.atom_labels_wanted.connect(self._label_atoms)
        self._text_panel.align_wanted.connect(self._canvas.align_notes)
        self._text_panel.set_atoms_selected(0)
        self._canvas.selection_changed.connect(
            lambda: self._text_panel.set_atoms_selected(len(self._canvas.selected_atoms()))
        )
        self._canvas.notes_selected.connect(self._notes_selected)
        self._canvas.notes_moved.connect(self._notes_moved)
        self._canvas.label_opened.connect(self._open_label)
        bind_delete_shortcuts(
            self._canvas, self._delete_pressed, action="hiding atoms or removing labels"
        )

        edits = self._editor.edits
        self._cell = _toggle("Cell", "Show or hide the unit-cell outline.", edits.show_cell)
        self._bonds = _toggle("Bonds", "Show or hide nearest-neighbour bonds.", edits.show_bonds)
        self._axes = _toggle(
            "Axes", "Show or hide the lattice axes.", self._canvas.triad_is_shown()
        )
        self._cell.clicked.connect(lambda shown: self._show_part(show_cell=shown))
        self._bonds.clicked.connect(lambda shown: self._show_part(show_bonds=shown))
        self._axes.toggled.connect(self._canvas.show_triad)
        self._legend = _toggle("Legend", "Show or hide the legend.", False)
        self._legend.clicked.connect(self._show_legend)

        self._undo = _button("Undo", "Take back the last change to the figure.")
        self._redo = _button("Redo", "Make the change taken back again.")
        for button, act, keys in (
            (self._undo, self._editor.undo, QKeySequence.StandardKey.Undo),
            (self._redo, self._editor.redo, QKeySequence.StandardKey.Redo),
        ):
            button.setEnabled(False)
            button.clicked.connect(lambda _checked=False, act=act: self._step(act))
            shortcut = QShortcut(self)
            shortcut.setKeys(keys)
            shortcut.activated.connect(lambda act=act: self._step(act))

        self._views = [self._view_button(axis, name) for axis, name in enumerate("abc")]
        self._reset = _button(
            "Reset view", "Look from where Photo mode opened, fitted to the page."
        )
        self._reset.clicked.connect(lambda: self._canvas.look(self._first_camera))

        self._angles = view_angles(self._canvas.camera)
        self._angle_fields = [self._angle_field(axis, name) for axis, name in enumerate("xyz")]
        self._show_angles()
        self._canvas.view_turned.connect(self._read_angles)
        self._turn_step = self._number_field(
            "Turn step in degrees",
            lambda: self._turn_step.value(),
            _TURN_STEPS_DEG,
            text=f"{_FIRST_TURN_STEP_DEG:g}",
            widest="90.0",
        )
        self._turns = [
            self._turn_button(name, tooltip, role, turn)
            for name, tooltip, role, turn in (
                (
                    "Turn left",
                    "Turn the side facing you to the left.",
                    "chevron_left",
                    lambda camera, step: turned(camera, -step, 0.0),
                ),
                (
                    "Turn right",
                    "Turn the side facing you to the right.",
                    "chevron_right",
                    lambda camera, step: turned(camera, step, 0.0),
                ),
                (
                    "Turn up",
                    "Turn the side facing you upwards.",
                    "chevron_up",
                    lambda camera, step: turned(camera, 0.0, step),
                ),
                (
                    "Turn down",
                    "Turn the side facing you downwards.",
                    "chevron_down",
                    lambda camera, step: turned(camera, 0.0, -step),
                ),
                (
                    "Roll anticlockwise",
                    "Turn the structure anticlockwise on the page.",
                    "rotate_anticlockwise",
                    rolled,
                ),
                (
                    "Roll clockwise",
                    "Turn the structure clockwise on the page.",
                    "rotate_clockwise",
                    lambda camera, step: rolled(camera, -step),
                ),
            )
        ]

        self._width = self._number_field(
            "Page width in mm", lambda: self._canvas.page_mm()[0], PAGE_SIDES_MM
        )
        self._height = self._number_field(
            "Page height in mm", lambda: self._canvas.page_mm()[1], PAGE_SIDES_MM
        )
        for field in (self._width, self._height):
            field.editingFinished.connect(self._resize_page)
        self._width_preset = QComboBox()
        self._width_preset.setAccessibleName("Page width preset")
        self._width_preset.setToolTip("Give the page a width that journals print figures at.")
        for name, width in _WIDTHS:
            self._width_preset.addItem(name if width is None else f"{name} ({width:g} mm)", width)
        self._width_preset.activated.connect(self._choose_width)
        self._trim = _button(
            "Fit page to figure", "Trim the page to what is drawn, with a margin of 2 mm."
        )
        self._trim.clicked.connect(self._canvas.fit_page_to_figure)
        self._canvas.page_resized.connect(self._show_page_size)
        self._show_page_size()
        self._axes_size = self._number_field(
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

        self._source_note = QLabel()
        self._source_note.setAccessibleName("Figure and project")
        self._source_note.setWordWrap(True)
        self._update = _button(
            "Update figure", "Move the atoms and sites to where the project has them now."
        )
        self._update.clicked.connect(self._update_scene)
        self._checked: PhotoScene | None = None

        self._last_export = FigureExport()
        self._export = _button("Export…", "Save the page as a PDF, SVG, PNG or TIFF file.")
        self._export.clicked.connect(self._export_figure)
        self._save = _button("Save to album", "Keep the figure in the project's Photo album.")
        self._save.clicked.connect(self.save_to_album)
        if keeper is None:
            self._save.setEnabled(False)
            self._save.setToolTip("Open a project to keep figures in its Photo album.")
        save_keys = QShortcut(QKeySequence.StandardKey.Save, self)
        save_keys.activated.connect(self._save.click)
        self._close = _button("Close", "Close Photo mode.")
        self._close.clicked.connect(self.reject)

        self._build_layout()
        self._show_edits()
        self._kept = self.figure()
        undo_filter = _UndoPassesThrough(self)
        for field in self.findChildren(QLineEdit):
            field.installEventFilter(undo_filter)
        self.resize(clamped_size(self, 1200, 900))

    def _build_layout(self) -> None:
        above = WrappingRowLayout(spacing=SPACING.md)
        above.addWidget(self._group(self._cell, self._bonds, self._axes, self._legend))
        above.addWidget(self._group(*self._views, self._reset))
        above.addWidget(self._group(self._undo, self._redo))
        above.addWidget(
            self._group(
                QLabel("Page"),
                self._width,
                QLabel("×"),
                self._height,
                QLabel("mm"),
                self._width_preset,
                self._trim,
            )
        )
        above.addWidget(self._group(QLabel("Axes size"), self._axes_size, QLabel("mm")))
        angles: list[QWidget] = [QLabel("Rotation")]
        for name, field in zip("xyz", self._angle_fields, strict=True):
            angles += [QLabel(name), field]
        above.addWidget(self._group(*angles, QLabel("°")))
        above.addWidget(self._group(QLabel("Turn by"), self._turn_step, QLabel("°"), *self._turns))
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
        below.addWidget(self._save)
        below.addWidget(self._export)
        below.addWidget(self._close)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(SPACING.sm)
        layout.addLayout(above)
        source = QHBoxLayout()
        source.setSpacing(SPACING.sm)
        source.addWidget(self._source_note, stretch=1)
        source.addWidget(self._update)
        layout.addLayout(source)
        self._tabs = QTabWidget()
        style_tab_widget(self._tabs)
        self._tabs.setAccessibleName("Figure settings")
        panels = (
            ("Structure", self._panel),
            ("Text", self._text_panel),
            ("Polyhedra", self._polyhedra_panel),
            ("Spins", self._spin_panel),
            ("Isosurfaces", self._surface_panel),
        )
        for name, panel in panels:
            scroll = controls_scroll_area(self)
            scroll.setWidget(panel)
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self._tabs.addTab(scroll, name)
        # The theme's tabs are wider than plain ones: measure them as they are drawn.
        self._tabs.tabBar().ensurePolished()
        self._tabs.setFixedWidth(
            max(
                max(panel.minimumSizeHint().width() for _name, panel in panels)
                + scroll.verticalScrollBar().sizeHint().width()
                + SPACING.md,
                self._tabs.tabBar().sizeHint().width() + SPACING.md,
            )
        )
        middle = QHBoxLayout()
        middle.setSpacing(SPACING.sm)
        middle.addWidget(self._canvas, stretch=1)
        middle.addWidget(self._tabs)
        layout.addLayout(middle, stretch=1)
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
        button.clicked.connect(lambda: self._canvas.look(looking_along(self._editor.scene, axis)))
        return button

    def _turn_button(
        self,
        name: str,
        tooltip: str,
        icon_role: str,
        turn: Callable[[PhotoCamera, float], PhotoCamera],
    ) -> QPushButton:
        """A button that turns the view by the step, again and again while it is held."""

        def act() -> None:
            self._finish_typing()
            self._canvas.set_camera(turn(self._canvas.camera, self._turn_step.value()))

        button = _button("", tooltip)
        button.setIcon(icon(icon_role))
        button.setAccessibleName(name)
        button.setAutoRepeat(True)
        style_icon_button(button)
        side = self._reset.sizeHint().height()
        button.setFixedSize(side, side)
        button.clicked.connect(act)
        return button

    def _angle_field(self, axis: int, name: str) -> DecimalLineEdit:
        field = self._number_field(
            f"Rotation about {name} in degrees",
            lambda: self._angles[axis],
            _ANGLES_DEG,
            decimals=2,
            widest="-360.00",
        )
        field.editingFinished.connect(lambda: self._take_angle(axis))
        return field

    def _take_angle(self, axis: int) -> None:
        """Turn the structure to the angle typed, keeping the other two."""

        field = self._angle_fields[axis]
        if _angle_text(field.value()) != _angle_text(self._angles[axis]):
            x, y, z = (
                field.value() if row == axis else angle for row, angle in enumerate(self._angles)
            )
            self._canvas.set_camera(at_angles(self._canvas.camera, (x, y, z)))
            # Other angles can give the same view; the fields keep the ones typed.
            self._angles = (x, y, z)
        self._show_angles()

    def _read_angles(self) -> None:
        self._angles = view_angles(self._canvas.camera)
        self._show_angles()

    def _show_angles(self) -> None:
        for field, angle in zip(self._angle_fields, self._angles, strict=True):
            field.setText(_angle_text(angle))

    def _number_field(
        self,
        name: str,
        current: Callable[[], float],
        limits: tuple[float, float],
        *,
        text: str | None = None,
        decimals: int = 1,
        widest: str = "400.0",
    ) -> DecimalLineEdit:
        """A field for a number always in use; left blank, it goes back to the ``current`` one."""

        field = DecimalLineEdit(
            self,
            text=f"{current():g}" if text is None else text,
            minimum=limits[0],
            maximum=limits[1],
            decimals=decimals,
            standard_notation=True,
            restore_value=current,
        )
        field.setAccessibleName(name)
        field.setToolTip(f"{name}, from {limits[0]:g} to {limits[1]:g}.")
        field.set_width_for_values(widest, widest)
        return field

    def _show_part(self, **parts: bool) -> None:
        self._editor.change(**parts)
        self._show_edits()

    def _step(self, act: Callable[[], None]) -> None:
        act()
        self._show_edits()

    def _show_edits(self) -> None:
        """Show the figure, and every control, as the edits now have them."""

        self._canvas.set_drawing(self._editor.drawing())
        self._canvas.set_notes(self._editor.drawn_notes())
        self._panel.refresh()
        self._text_panel.refresh()
        self._spin_panel.refresh()
        self._surface_panel.refresh()
        self._polyhedra_panel.refresh()
        self._tabs.setTabVisible(2, bool(centre_groups(self._editor.scene)))
        self._tabs.setTabVisible(3, bool(spin_groups(self._editor.scene)))
        self._tabs.setTabVisible(4, bool(self._editor.scene.surfaces))
        self._legend.setChecked(self._editor.edits.notes.legend.shown)
        self._cell.setChecked(self._editor.edits.show_cell)
        self._bonds.setChecked(self._editor.edits.show_bonds)
        self._undo.setEnabled(self._editor.can_undo())
        self._redo.setEnabled(self._editor.can_redo())
        self._check_sources()

    def _check_sources(self) -> None:
        """Say how the figure stands to the project, once for each scene shown."""

        scene = self._editor.scene
        if self._checked is scene:
            return
        self._checked = scene
        text, can_update = "", False
        if self._keeper is not None:
            check = self._keeper.check(scene)
            text, can_update = _source_text(check, scene), check.can_update
        self._source_note.setText(text)
        self._source_note.setVisible(bool(text))
        self._update.setVisible(can_update)

    def _update_scene(self) -> None:
        """Bring the figure up to date, once what would be lost is confirmed."""

        if self._keeper is None:
            return
        self._finish_typing()
        try:
            update = self._keeper.update(self._editor.scene, self._editor.edits)
        except ValueError as exc:
            QMessageBox.warning(self, "Figure not updated", f"It stays as it is: {exc}.")
            return
        named, more = list(update.lost[:_LOST_NAMED]), len(update.lost) - _LOST_NAMED
        if more > 0:
            named.append(f"{more} more")
        if update.lost and not workflow_table_utils.confirm_destructive(
            self,
            "Update figure",
            "Update the figure and lose the changes made to atoms that are gone?",
            f"This leaves out {listed(named)}.",
            accept_label="Update figure",
            detailed_text="\n".join(update.lost) if more > 0 else "",
        ):
            return
        self._editor.replace_scene(update.scene, update.edits)
        self._show_edits()

    def _show_legend(self, shown: bool) -> None:
        self._editor.change_legend(shown=shown)
        self._show_edits()

    def _notes_selected(self) -> None:
        labels = self._canvas.selected_labels()
        self._text_panel.set_selection(labels, legend=self._canvas.legend_is_selected())
        if labels or self._canvas.legend_is_selected():
            self._tabs.setCurrentIndex(1)

    def _notes_moved(self, labels: object, legend: object, held: bool) -> None:
        self._editor.place_notes(labels, legend, held=held)
        self._show_edits()

    def _label_atoms(self) -> None:
        """Label each selected atom beside it, and select the new labels."""

        chosen = self._canvas.selected_atoms()
        edits = self._editor.edits
        added = self._editor.add_labels(
            [
                PhotoLabel(
                    None, self._canvas.beside(atom, name_of(atom.styled_as, edits)), atom.key
                )
                for atom in self._editor.drawing().atoms
                if atom.key in chosen
            ]
        )
        self._show_edits()
        self._canvas.select_labels(added)

    def _open_label(self, number: int) -> None:
        self._canvas.select_labels([number])
        self._tabs.setCurrentIndex(1)
        self._text_panel.edit_text()

    def _delete_pressed(self) -> None:
        if self._canvas.selected_labels():
            self._text_panel.remove_selected()
        else:
            self._panel.hide_selected()

    def _resize_page(self) -> None:
        self._canvas.set_page_mm(self._width.value(), self._height.value())
        self._show_page_size()

    def _choose_width(self, _row: int) -> None:
        width = self._width_preset.currentData()
        if width is not None:
            self._canvas.set_page_mm(width, self._canvas.page_mm()[1])
        self._show_page_size()

    def _show_page_size(self) -> None:
        for field, side in zip((self._width, self._height), self._canvas.page_mm(), strict=True):
            field.setText(f"{side:.1f}".removesuffix(".0"))
        widths = [width for _name, width in _WIDTHS]
        width = self._canvas.page_mm()[0]
        self._width_preset.setCurrentIndex(widths.index(width) if width in widths else 0)

    def _resize_axes(self) -> None:
        self._canvas.set_triad_side_mm(self._axes_size.value())
        self._show_axes_size(self._canvas.triad_side_mm())

    def _show_axes_size(self, side: float) -> None:
        self._axes_size.setText(f"{side:.1f}".removesuffix(".0"))

    def _export_figure(self) -> None:
        self.export_figure(self)

    def export_figure(self, parent: QWidget) -> None:
        """Ask how and where to export the figure, over ``parent``."""

        self._finish_typing()
        name = self._name or "figure"
        self._last_export = export_figure(parent, self._canvas, self._last_export, name)

    def figure(self) -> PhotoFigure:
        """The figure as it is now."""

        return PhotoFigure(
            self._editor.scene,
            self._editor.edits,
            self._canvas.camera,
            self._first_camera,
            self._canvas.page_mm(),
            self._canvas.triad_side_mm(),
            self._canvas.triad_corner_mm(),
            self._canvas.triad_is_shown(),
        )

    def save_to_album(self) -> bool:
        """Keep the figure, asking for a name the first time. Whether it was kept."""

        if self._keeper is None:
            return False
        self._finish_typing()
        name = self._name
        if name is None:
            entered, accepted = workflow_table_utils.prompt_text(
                self, "Save to album", "Name", accept_label="Save", text=self._keeper.name
            )
            if not accepted:
                return False
            name = entered.strip() or self._keeper.name
        figure = self.figure()
        longest = max(figure.page_mm)
        picture = self._canvas.figure_image(
            _THUMBNAIL_PX * MM_PER_INCH / longest, paper=QColor(PAPER_COLOURS.paper)
        )
        if not self._keeper.save(name, figure, picture):
            QMessageBox.warning(self, "Photo not saved", "The project could not be saved.")
            return False
        self._name = name
        self._kept = figure
        self._show_name()
        return True

    def _finish_typing(self) -> None:
        """Take what is typed in a field that still has the focus.

        A shortcut does not take the focus from it, nor does a click on a button on macOS.
        """

        field = self.focusWidget()
        if isinstance(field, QLineEdit) and field.isModified() and field.hasAcceptableInput():
            field.editingFinished.emit()

    def _show_name(self) -> None:
        self.setWindowTitle(f"Photo mode – {self._name}" if self._name else "Photo mode")

    def _may_close(self) -> bool:
        """Ask what to do with changes not saved. Whether to close."""

        self._finish_typing()
        if self._keeper is None or self.figure() == self._kept:
            return True
        answer = workflow_table_utils.confirm_choice(
            self,
            "Save figure",
            "Save the figure to the Photo album?",
            [("save", "Save"), ("discard", "Discard"), ("keep", "Keep editing")],
            default="save",
            escape="keep",
            detail="Without that, the changes since it was last saved are lost."
            if self._name
            else "Without that, the figure is lost.",
            destructive=("discard",),
        )
        return answer == "discard" or (answer == "save" and self.save_to_album())

    def reject(self) -> None:
        if self._may_close():
            super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API naming.
        # Asked first, as closing gives up the renderer; a closed dialog is then rejected.
        if self.isVisible() and not self._may_close():
            event.ignore()
            return
        self._keeper = None
        super().closeEvent(event)


def _source_text(check: SourceCheck, scene: PhotoScene) -> str:
    if check.state is PhotoState.NOT_LINKED:
        return (
            "Not linked to the project: it has nothing saved that matches this structure, so "
            "Photo mode cannot tell when the figure is out of date."
        )
    texts = {
        PhotoState.CURRENT: "",
        PhotoState.OUT_OF_DATE: "Out of date: the project's atoms or sites have changed since "
        "this figure was made.",
        PhotoState.SOURCE_DELETED: "Source deleted: a structure or site this figure was made "
        "from is no longer in the project.",
    }
    not_checked = (
        f"Not linked to the project, and not checked: {plural(check.unlinked, 'atom')} or markers."
        if check.unlinked
        else ""
    )
    surfaces = "Isosurfaces are not checked, and stay as they are." if scene.surfaces else ""
    return " ".join(filter(None, [texts[check.state], not_checked, surfaces]))


class _UndoPassesThrough(QObject):
    """Let the window's undo and redo keys work from a field with nothing of its own to undo.

    A line edit claims both keys whenever it has the focus.
    """

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API naming.
        if event.type() == QEvent.Type.ShortcutOverride and isinstance(watched, QLineEdit):
            if (event.matches(QKeySequence.StandardKey.Undo) and not watched.isUndoAvailable()) or (
                event.matches(QKeySequence.StandardKey.Redo) and not watched.isRedoAvailable()
            ):
                event.ignore()
                return True
        return super().eventFilter(watched, event)


def _angle_text(angle: float) -> str:
    # Adding zero makes -0 plain 0.
    return f"{round(angle, 2) + 0.0:g}"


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
