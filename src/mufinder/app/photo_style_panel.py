"""The side panel of Photo mode: what the figure shows, how it is drawn, and what is hidden."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.decimal_input import DecimalLineEdit
from mufinder.app.theme import (
    PAPER_COLOURS,
    SPACING,
    page_margins,
    style_hint_text,
    style_slider,
    style_subsection_title,
)
from mufinder.domain.photos import (
    AtomKey,
    AtomPair,
    BondStyle,
    PhotoAtom,
    Vector,
)
from mufinder.domain.text import listed, plural
from mufinder.science.photo_scene import (
    bonded_groups,
    default_bond_radii,
    default_longest,
    as_styled,
)
from mufinder.services.photo_editing import FARTHEST_CELL, PhotoEditor

_ATOM_RADII = (0.05, 5.0)
_BOND_RADII = (0.01, 1.0)
_BOND_LENGTHS = (0.1, 10.0)
_OPACITIES = (5.0, 100.0)
_LINE_WIDTHS_PT = (0.1, 5.0)
_MOVES = (0.0, 10.0)
#: The entry of the atoms list that stands for the selected atoms, not for a group.
_SELECTION = ""
_ACROSS = (
    ("Stop at the boundary", "stop"),
    ("Add the bonded atoms", "neighbours"),
    ("Complete the molecules", "molecules"),
)


class PhotoStylePanel(QWidget):
    """Edits ``editor``'s figure, and says so with ``edited``.

    The figure's selection belongs to the canvas: the panel is told of it with
    ``set_selection`` and asks for another with ``selection_wanted``.
    """

    edited = Signal()
    selection_wanted = Signal(object)

    def __init__(self, editor: PhotoEditor, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._editor = editor
        self._selected_atoms: frozenset[AtomKey] = frozenset()
        self._selected_bonds: frozenset[AtomPair] = frozenset()
        self._hidden_atoms: list[AtomKey] = []
        self._hidden_bonds: list[AtomPair] = []

        self.selection_label = QLabel()
        self.selection_label.setWordWrap(True)
        style_hint_text(self.selection_label)
        self.hide_button = panel_button("Hide selected", "Leave the selected atoms and bonds out.")
        self.hide_button.clicked.connect(self.hide_selected)

        self.ranges = [self._range_fields(axis, name) for axis, name in enumerate("abc")]
        self.across = QComboBox()
        self.across.setAccessibleName("Bonds across the boundary")
        self.across.setToolTip("What to do where a bond leaves the range shown.")
        for text, across in _ACROSS:
            self.across.addItem(text, across)
        self.across.activated.connect(lambda _row: self._change(across=self.across.currentData()))
        self.boundary_note = QLabel()
        self.boundary_note.setWordWrap(True)
        style_hint_text(self.boundary_note)

        self.undistorted = QWidget()
        self.undistorted.setVisible(any(atom.undistorted for atom in editor.scene.atoms))
        self.show_undistorted = QCheckBox("Show")
        self.show_undistorted.setAccessibleName("Show undistorted positions")
        self.show_undistorted.setToolTip("Show where the atoms were before they relaxed.")
        self.show_undistorted.clicked.connect(lambda on: self._change(show_undistorted=on))
        self.undistorted_opacity = QSlider(Qt.Orientation.Horizontal)
        self.undistorted_opacity.setAccessibleName("Opacity of undistorted positions")
        self.undistorted_opacity.setRange(*(int(limit) for limit in _OPACITIES))
        style_slider(self.undistorted_opacity)
        self.undistorted_opacity.sliderPressed.connect(editor.stop_following)
        self.undistorted_opacity.valueChanged.connect(self._set_undistorted_opacity)
        self.undistorted_percent = QLabel()
        self.least_move = panel_field(
            "Least distance moved in Å", _MOVES, lambda: editor.edits.least_move
        )
        self.least_move.setToolTip("Show an undistorted position only if its atom moved this far.")
        on_edit(self.least_move, lambda value: self._change(least_move=value))

        self.atoms = QComboBox()
        self.atoms.setAccessibleName("Atoms to style")
        self.atoms.activated.connect(self.refresh)
        self.atom_radius = panel_field("Atom radius in Å", _ATOM_RADII, lambda: self._atom().radius)
        self.atom_opacity = panel_field(
            "Atom opacity in percent", _OPACITIES, lambda: 100.0 * self._atom().opacity
        )
        self.atom_colour = ColourButton("Atom colour")
        self.select_group = panel_button("Select all", "Select every atom of this kind.")
        self.atom_default = panel_button("Default style", "Draw these atoms as at first.")
        on_edit(self.atom_radius, lambda value: self._style_atoms(radius=value))
        on_edit(self.atom_opacity, lambda value: self._style_atoms(opacity=value / 100.0))
        self.atom_colour.chosen.connect(lambda colour: self._style_atoms(color=colour))
        self.select_group.clicked.connect(self._select_group)
        self.atom_default.clicked.connect(self._clear_atoms)

        self.bonds = QComboBox()
        self.bonds.setAccessibleName("Bonds to style")
        self._bonds_listed: object = None
        self.bonds.activated.connect(self.refresh)
        self.bond_radius = panel_field("Bond radius in Å", _BOND_RADII, self._bond_radius)
        self.bond_split = QCheckBox("Split between the atoms")
        self.bond_split.setAccessibleName("Split the bond colour between the atoms")
        self.bond_colour = ColourButton("Bond colour")
        self.bond_auto = QCheckBox("Automatic")
        self.bond_auto.setAccessibleName("Automatic longest bond")
        self.bond_auto.setToolTip("Bond atoms by their covalent radii.")
        self.bond_longest = panel_field("Longest bond in Å", _BOND_LENGTHS, self._longest_bond)
        self.bond_default = panel_button("Default style", "Draw these bonds as at first.")
        on_edit(self.bond_radius, lambda value: self._style_bonds(radius=value))
        self.bond_split.clicked.connect(self._split_bonds)
        self.bond_colour.chosen.connect(lambda colour: self._style_bonds(color=colour))
        self.bond_auto.clicked.connect(self._set_automatic_length)
        on_edit(self.bond_longest, lambda value: self._style_bonds(longest=value))
        self.bond_default.clicked.connect(self._clear_bonds)

        self.cell_width = panel_field(
            "Cell line width in pt", _LINE_WIDTHS_PT, lambda: editor.edits.cell_line_pt
        )
        self.cell_colour = ColourButton("Cell colour")
        on_edit(self.cell_width, lambda value: self._change(cell_line_pt=value))
        self.cell_colour.chosen.connect(lambda colour: self._change(cell_color=colour))

        self.finish = QComboBox()
        self.finish.setAccessibleName("Finish")
        self.finish.addItem("Matt", False)
        self.finish.addItem("Glossy", True)
        self.finish.activated.connect(lambda _row: self._change(glossy=self.finish.currentData()))

        self.hidden = QListWidget()
        self.hidden.setAccessibleName("Hidden atoms and bonds")
        self.hidden.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.hidden.itemSelectionChanged.connect(self._sync_show_buttons)
        self.show_button = panel_button("Show", "Bring the chosen atoms and bonds back.")
        self.show_all = panel_button("Show all", "Bring every hidden atom and bond back.")
        self.show_button.clicked.connect(
            lambda: self._show([index.row() for index in self.hidden.selectedIndexes()])
        )
        self.show_all.clicked.connect(lambda: self._show(range(self.hidden.count())))

        self._build_layout()
        self.refresh()

    def _build_layout(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(SPACING.sm)
        layout.addWidget(self.selection_label)
        layout.addLayout(panel_row(self.hide_button))
        layout.addWidget(panel_title("Boundary"))
        layout.addLayout(
            panel_form(
                *(
                    (name, panel_row(low, QLabel("to"), high))
                    for name, (low, high) in zip("abc", self.ranges, strict=True)
                )
            )
        )
        layout.addWidget(QLabel("Bonds across the boundary"))
        layout.addWidget(self.across)
        layout.addWidget(self.boundary_note)
        layout.addWidget(self.undistorted)
        undistorted = QVBoxLayout(self.undistorted)
        undistorted.setContentsMargins(0, 0, 0, 0)
        undistorted.setSpacing(SPACING.sm)
        undistorted.addWidget(panel_title("Undistorted positions"))
        undistorted.addWidget(self.show_undistorted)
        opacity = QHBoxLayout()
        opacity.setSpacing(SPACING.xs)
        opacity.addWidget(self.undistorted_opacity, stretch=1)
        opacity.addWidget(self.undistorted_percent)
        undistorted.addLayout(
            panel_form(
                ("Opacity", opacity),
                ("Moved at least", with_unit(self.least_move, "Å")),
            )
        )
        layout.addWidget(panel_title("Atoms"))
        layout.addWidget(self.atoms)
        layout.addLayout(
            panel_form(
                ("Radius", with_unit(self.atom_radius, "Å")),
                ("Colour", panel_row(self.atom_colour)),
                ("Opacity", with_unit(self.atom_opacity, "%")),
            )
        )
        layout.addLayout(panel_row(self.select_group, self.atom_default))
        layout.addWidget(panel_title("Bonds"))
        layout.addWidget(self.bonds)
        layout.addLayout(
            panel_form(
                ("Radius", with_unit(self.bond_radius, "Å")),
                ("Colour", panel_row(self.bond_colour, self.bond_split)),
                ("Longest", with_unit(self.bond_longest, "Å", self.bond_auto)),
            )
        )
        layout.addLayout(panel_row(self.bond_default))
        layout.addWidget(panel_title("Cell"))
        layout.addLayout(
            panel_form(
                ("Line width", with_unit(self.cell_width, "pt")),
                ("Colour", panel_row(self.cell_colour)),
            )
        )
        layout.addWidget(panel_title("Atoms and bonds"))
        layout.addLayout(panel_form(("Finish", panel_row(self.finish))))
        layout.addWidget(panel_title("Hidden"))
        layout.addWidget(self.hidden, stretch=1)
        layout.addLayout(panel_row(self.show_button, self.show_all))

    def _range_fields(self, axis: int, name: str) -> tuple[DecimalLineEdit, DecimalLineEdit]:
        """Where the range shown along a lattice vector starts and ends, in cells."""

        fields = []
        for end, (word, move) in enumerate(
            (("Start", self._editor.set_low), ("End", self._editor.set_high))
        ):
            field = panel_field(
                f"{word} of the range along {name}",
                (-FARTHEST_CELL, FARTHEST_CELL),
                lambda end=end: self._editor.edits.boundary[axis][end],
            )
            on_edit(field, lambda value, move=move: self._set_range(move, axis, value))
            fields.append(field)
        return fields[0], fields[1]

    # -- What the panel shows ----------------------------------------------------------

    def set_selection(self, atoms: frozenset[AtomKey], bonds: frozenset[AtomPair]) -> None:
        """Show what is selected in the figure, and style it when it holds atoms."""

        newly = bool(atoms) and atoms != self._selected_atoms
        self._selected_atoms, self._selected_bonds = atoms, bonds
        self._list_atoms(_SELECTION if newly else self.atoms.currentData())
        self.refresh()

    def _list_atoms(self, wanted: str | None) -> None:
        """List the groups, after the selected atoms if there are any."""

        counts = dict.fromkeys((atom.styled_as for atom in self._editor.scene.atoms), 0)
        for atom in self._editor.drawing().atoms:
            counts[atom.styled_as] += 1
        self.atoms.clear()
        if self._selected_atoms:
            self.atoms.addItem(f"Selected atoms ({len(self._selected_atoms)})", _SELECTION)
        for group, count in counts.items():
            self.atoms.addItem(f"{group} ({count})", group)
        self.atoms.setCurrentIndex(max(self.atoms.findData(wanted), 0))

    def refresh(self, *_args: object) -> None:
        """Show the figure as its edits now have it."""

        self._list_atoms(self.atoms.currentData())
        editor, edits = self._editor, self._editor.edits
        parts = []
        if self._selected_atoms:
            parts.append(plural(len(self._selected_atoms), "atom"))
        if self._selected_bonds:
            parts.append(plural(len(self._selected_bonds), "bond"))
        self.selection_label.setText(
            f"{' and '.join(parts)} selected" if parts else "Click an atom or a bond to select it"
        )
        self.hide_button.setEnabled(bool(parts))

        for fields, limits in zip(self.ranges, edits.boundary, strict=True):
            for field, limit in zip(fields, limits, strict=True):
                set_number(field, limit)
        self.across.setCurrentIndex(self.across.findData(edits.across))
        endless = editor.drawing().endless
        self._show_boundary_note(
            f"No molecule to complete: the bonds between {listed(endless)} go on without end."
            if endless
            else ""
        )

        self.show_undistorted.setChecked(edits.show_undistorted)
        percent = round(100.0 * edits.undistorted_opacity)
        with QSignalBlocker(self.undistorted_opacity):
            self.undistorted_opacity.setValue(percent)
        self.undistorted_percent.setText(f"{percent}%")
        for control in (self.undistorted_opacity, self.least_move):
            control.setEnabled(edits.show_undistorted)
        set_number(self.least_move, edits.least_move)

        if self._bonds_listed is not editor.scene:
            self._bonds_listed = editor.scene
            kept = self.bonds.currentText()
            self.bonds.clear()
            for groups in bonded_groups(editor.scene):
                self.bonds.addItem("–".join(groups), groups)
            self.bonds.setCurrentIndex(max(self.bonds.findText(kept), 0))
        has_atoms = bool(editor.scene.atoms)
        for control in (self.atoms, self.atom_radius, self.atom_opacity, self.atom_colour):
            control.setEnabled(has_atoms)
        if has_atoms:
            atom = self._atom()
            set_number(self.atom_radius, atom.radius)
            set_number(self.atom_opacity, 100.0 * atom.opacity)
            self.atom_colour.set_colour(atom.color)
        group = self.atoms.currentData()
        self.select_group.setEnabled(bool(group))
        names = {atom.key.name for atom in editor.scene.atoms if atom.styled_as == group}
        own = [
            key
            for key in edits.atoms
            if (key.name in names if group else key in self._selected_atoms)
        ]
        self.atom_default.setEnabled(bool(own) or group in edits.groups)

        groups = self.bonds.currentData()
        for control in (self.bonds, self.bond_radius, self.bond_split, self.bond_auto):
            control.setEnabled(groups is not None)
        style = edits.bonds.get(groups, BondStyle())
        self.bond_split.setChecked(style.color is None)
        self.bond_auto.setChecked(style.longest is None)
        self.bond_colour.setEnabled(style.color is not None)
        self.bond_longest.setEnabled(style.longest is not None)
        self.bond_default.setEnabled(groups in edits.bonds)
        if groups is not None:
            set_number(self.bond_radius, self._bond_radius())
            set_number(self.bond_longest, self._longest_bond())
            self.bond_colour.set_colour(style.color or self._group_atom(groups[0]).color)

        set_number(self.cell_width, edits.cell_line_pt)
        self.cell_colour.set_colour(edits.cell_color or _vector(QColor(PAPER_COLOURS.cell)))
        self.finish.setCurrentIndex(self.finish.findData(edits.glossy))

        self.hidden.clear()
        order = {atom.key.name: row for row, atom in enumerate(editor.scene.atoms)}

        def place(key: AtomKey) -> tuple[int, tuple[int, int, int]]:
            return order[key.name], key.cell

        self._hidden_atoms = sorted(edits.hidden_atoms, key=place)
        bonds = [(min(keys, key=place), max(keys, key=place)) for keys in edits.hidden_bonds]
        self._hidden_bonds = sorted(bonds, key=lambda keys: (place(keys[0]), place(keys[1])))
        self.hidden.addItems([str(key) for key in self._hidden_atoms])
        self.hidden.addItems([f"{one} – {other}" for one, other in self._hidden_bonds])
        self._sync_show_buttons()

    def _show_boundary_note(self, text: str) -> None:
        self.boundary_note.setText(text)
        self.boundary_note.setVisible(bool(text))

    def _sync_show_buttons(self) -> None:
        self.show_button.setEnabled(bool(self.hidden.selectedItems()))
        self.show_all.setEnabled(self.hidden.count() > 0)

    def _atom(self) -> PhotoAtom:
        """An atom drawn as those being styled are: the first selected, or the group's."""

        group = self.atoms.currentData()
        if group:
            return self._group_atom(group)
        key = min(self._selected_atoms)
        atom = next(atom for atom in self._editor.scene.atoms if atom.key.name == key.name)
        return as_styled(atom, self._editor.edits, self._editor.edits.atoms.get(key))

    def _group_atom(self, group: str) -> PhotoAtom:
        atom = next(
            atom for atom in self._editor.scene.atoms if group in (atom.styled_as, atom.group)
        )
        return as_styled(atom, self._editor.edits)

    def _bond_radius(self) -> float:
        groups = self.bonds.currentData()
        radius = self._editor.edits.bonds.get(groups, BondStyle()).radius
        if radius is not None:
            return radius
        return float(default_bond_radii(*(self._group_atom(group).radius for group in groups)))

    def _longest_bond(self) -> float:
        groups = self.bonds.currentData()
        longest = self._editor.edits.bonds.get(groups, BondStyle()).longest
        return default_longest(self._editor.scene, groups) if longest is None else longest

    # -- Edits -------------------------------------------------------------------------

    def hide_selected(self) -> None:
        """Leave the selected atoms and bonds out of the figure."""

        if self._selected_atoms or self._selected_bonds:
            self._editor.hide(self._selected_atoms, self._selected_bonds)
            self.edited.emit()

    def _show(self, rows: Sequence[int]) -> None:
        """Bring back the entries of the hidden list in ``rows``."""

        atoms = len(self._hidden_atoms)
        self._editor.show(
            atoms=[self._hidden_atoms[row] for row in rows if row < atoms],
            bonds=[self._hidden_bonds[row - atoms] for row in rows if row >= atoms],
        )
        self.edited.emit()

    def _set_range(self, move: Callable[[int, float], None], axis: int, value: float) -> None:
        try:
            move(axis, value)
        except ValueError as refusal:
            self.refresh()
            self._show_boundary_note(str(refusal))
        else:
            self.edited.emit()

    def _change(self, **parts: object) -> None:
        self._editor.change(**parts)
        self.edited.emit()

    def _set_undistorted_opacity(self, percent: int) -> None:
        """Follow the slider, with one drag of it one step to undo."""

        if not self.undistorted_opacity.isSliderDown():
            self._editor.stop_following()
        self._editor.follow("undistorted opacity", undistorted_opacity=percent / 100.0)
        self.edited.emit()

    def _style_atoms(self, **parts: object) -> None:
        group = self.atoms.currentData()
        if group:
            self._editor.style_group(group, **parts)
        else:
            self._editor.style_atoms(self._selected_atoms, **parts)
        self.edited.emit()

    def _clear_atoms(self) -> None:
        group = self.atoms.currentData()
        if group:
            self._editor.clear_group(group)
        else:
            self._editor.clear_atoms(self._selected_atoms)
        self.edited.emit()

    def _select_group(self) -> None:
        group = self.atoms.currentData()
        self.selection_wanted.emit(
            [atom.key for atom in self._editor.drawing().atoms if atom.styled_as == group]
        )

    def _style_bonds(self, **parts: object) -> None:
        self._editor.style_bonds(self.bonds.currentData(), **parts)
        self.edited.emit()

    def _clear_bonds(self) -> None:
        self._editor.clear_bonds(self.bonds.currentData())
        self.edited.emit()

    def _split_bonds(self, split: bool) -> None:
        colour = self._group_atom(self.bonds.currentData()[0]).color
        self._style_bonds(color=None if split else colour)

    def _set_automatic_length(self, automatic: bool) -> None:
        # Shown to 2 decimals, so set to 2: typing the same number again changes nothing.
        self._style_bonds(longest=None if automatic else round(self._longest_bond(), 2))


class ColourButton(QPushButton):
    """A button showing a colour; a press asks for another and ``chosen`` gives it."""

    chosen = Signal(object)

    def __init__(self, name: str, parent: QWidget | None = None) -> None:
        super().__init__("Choose…", parent)
        self.setAccessibleName(name)
        self.setAutoDefault(False)
        self._name = name
        self._colour = QColor()
        self.clicked.connect(self._ask)

    def set_colour(self, colour: Vector) -> None:
        self._colour = QColor.fromRgbF(*colour)
        swatch = QPixmap(self.iconSize())
        swatch.fill(self._colour)
        self.setIcon(QIcon(swatch))
        self.setToolTip(f"{self._name}: {self._colour.name()}")

    def _ask(self) -> None:
        colour = QColorDialog.getColor(self._colour, self.window(), self._name)
        if colour.isValid():
            self.chosen.emit(_vector(colour))


def _vector(colour: QColor) -> Vector:
    return (colour.redF(), colour.greenF(), colour.blueF())


def panel_button(text: str, tooltip: str) -> QPushButton:
    button = QPushButton(text)
    button.setToolTip(tooltip)
    button.setAutoDefault(False)
    return button


def panel_field(
    name: str, limits: tuple[float, float], current: Callable[[], float]
) -> DecimalLineEdit:
    field = DecimalLineEdit(
        text="",
        minimum=limits[0],
        maximum=limits[1],
        decimals=2,
        standard_notation=True,
        restore_value=current,
    )
    field.setAccessibleName(name)
    field.setToolTip(f"{name}, from {limits[0]:g} to {limits[1]:g}.")
    field.set_width_for_values("10.00", "10.00")
    return field


def on_edit(field: DecimalLineEdit, act: Callable[[float], None]) -> None:
    """Call ``act`` with a number the user has typed, not when the field is only left."""

    field.editingFinished.connect(lambda: act(field.value()) if field.isModified() else None)


def set_number(field: DecimalLineEdit, value: float) -> None:
    field.setText(f"{value:.2f}".rstrip("0").rstrip("."))


def panel_title(text: str) -> QLabel:
    label = QLabel(text)
    style_subsection_title(label)
    return label


def panel_row(*widgets: QWidget) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(SPACING.xs)
    for widget in widgets:
        row.addWidget(widget)
    row.addStretch(1)
    return row


def with_unit(field: QWidget, unit: str, *others: QWidget) -> QHBoxLayout:
    return panel_row(field, QLabel(unit), *others)


def panel_form(*rows: tuple[str, QHBoxLayout]) -> QFormLayout:
    form = QFormLayout()
    form.setHorizontalSpacing(SPACING.sm)
    form.setVerticalSpacing(SPACING.xs)
    for text, row in rows:
        form.addRow(text, row)
    return form
