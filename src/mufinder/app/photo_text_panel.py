"""The side panel of Photo mode for the figure's text: its font, the legend and labels."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QFontInfo
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFontComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QVBoxLayout,
    QWidget,
)

from mufinder.app import workflow_table_utils
from mufinder.app.photo_notes import figure_font
from mufinder.app.photo_style_panel import (
    ColourButton,
    panel_button,
    panel_field,
    panel_form,
    panel_row,
    panel_title,
    on_edit,
    set_number,
    with_unit,
)
from mufinder.app.theme import SPACING, page_margins, style_hint_text
from mufinder.app.workflow_table_utils import bind_delete_shortcuts
from mufinder.domain.figure_text import plain_text
from mufinder.domain.photos import PhotoLabel
from mufinder.domain.text import plural
from mufinder.science.photo_labels import legend_kinds, name_of
from mufinder.services.photo_editing import PhotoEditor

_TEXT_SIZES_PT = (3.0, 72.0)
_EDGES = (
    ("Left edges", "left"),
    ("Centres", "centre"),
    ("Right edges", "right"),
    ("Top edges", "top"),
    ("Middles", "middle"),
    ("Bottom edges", "bottom"),
)
_NEW_TEXT = "Text"
#: How tall the lists grow before they scroll.
_LIST_LINES = 9


class PhotoTextPanel(QWidget):
    """Edits the text of ``editor``'s figure, and says so with ``edited``.

    Which labels are selected belongs to the page, which is told with ``labels_wanted``.
    """

    edited = Signal()
    labels_wanted = Signal(object)
    atom_labels_wanted = Signal()
    align_wanted = Signal(str)

    def __init__(self, editor: PhotoEditor, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._editor = editor
        self._selected: frozenset[int] = frozenset()
        self._legend_selected = False
        self._kinds_by_name: dict[str, str] = {}
        self._kinds_of: object = None

        self.font_family = QFontComboBox()
        self.font_family.setAccessibleName("Font")
        self.font_family.setEditable(False)
        self.font_family.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.font_family.setMinimumContentsLength(16)
        self.font_family.textActivated.connect(lambda name: self._change(font=name))
        self.text_size = panel_field(
            "Text size in pt", _TEXT_SIZES_PT, lambda: editor.edits.notes.size_pt
        )
        on_edit(self.text_size, lambda size: self._change(size_pt=size))

        self.show_legend = QCheckBox("Show")
        self.show_legend.setAccessibleName("Show the legend")
        self.show_legend.clicked.connect(lambda on: self._change_legend(shown=on))
        self.legend_layout = QComboBox()
        self.legend_layout.setAccessibleName("Legend layout")
        self.legend_layout.addItem("One below another", False)
        self.legend_layout.addItem("Side by side", True)
        self.legend_layout.activated.connect(
            lambda _row: self._change_legend(across=self.legend_layout.currentData())
        )
        self.kinds = QListWidget()
        self.kinds.setAccessibleName("Legend entries")
        self.kinds.setToolTip("Untick a kind of atom to leave it out of the legend.")
        self.kinds.itemChanged.connect(self._tick)
        self.kinds.currentRowChanged.connect(lambda _row: self._sync_kind())
        self.kind_name = MarkupEdit("Name in the legend")
        self.kind_name.edited.connect(self._name_kind)
        self.move_up = panel_button("Move up", "Move this entry towards the start.")
        self.move_down = panel_button("Move down", "Move this entry towards the end.")
        self.move_up.clicked.connect(lambda: self._move_kind(-1))
        self.move_down.clicked.connect(lambda: self._move_kind(1))

        self.add_text = panel_button("Add text", "Put a line of text on the page.")
        self.add_text.clicked.connect(self._add_text)
        self.label_atoms = panel_button(
            "Label selected atoms", "Name each selected atom beside it, as in the legend."
        )
        self.label_atoms.clicked.connect(self.atom_labels_wanted)
        self.labels = QListWidget()
        self.labels.setAccessibleName("Labels")
        self.labels.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.labels.itemSelectionChanged.connect(self._select_in_figure)
        bind_delete_shortcuts(self.labels, self.remove_selected, action="removing the labels")
        self.label_text = MarkupEdit("Text of the label")
        self.label_text.edited.connect(lambda text: self._change_labels(text=text))
        self.like_legend = QCheckBox("Same as in the legend")
        self.like_legend.setToolTip("Name the atom as the legend does, and follow its name.")
        self.like_legend.clicked.connect(self._follow_legend)
        self.label_size = panel_field(
            "Label size in pt", _TEXT_SIZES_PT, lambda: self._first().size_pt or self._size()
        )
        on_edit(self.label_size, lambda size: self._change_labels(size_pt=size))
        self.bold = QCheckBox("Bold")
        self.bold.clicked.connect(lambda on: self._change_labels(bold=on))
        self.label_colour = ColourButton("Label colour")
        self.label_colour.chosen.connect(lambda colour: self._change_labels(color=colour))
        self.like_atom = QCheckBox("Same as the atom")
        self.like_atom.clicked.connect(lambda on: self._change_labels(like_atom=on))
        self.arrow = QCheckBox("Arrow to the atom")
        self.arrow.clicked.connect(lambda on: self._change_labels(arrow=on))
        self.align = panel_button(
            "Align", "Line the selected text up with each other, or one by itself with the page."
        )
        edges = QMenu(self.align)
        for text, edge in _EDGES:
            edges.addAction(text, lambda edge=edge: self.align_wanted.emit(edge))
        self.align.setMenu(edges)
        self.remove = panel_button("Remove label", "Take the selected labels off the figure.")
        self.remove.clicked.connect(self.remove_selected)

        self._build_layout()
        self.refresh()

    def _build_layout(self) -> None:
        for shown in (self.kinds, self.labels):
            shown.setMaximumHeight(_LIST_LINES * shown.fontMetrics().height())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(SPACING.sm)
        layout.addWidget(panel_title("Text"))
        layout.addLayout(
            panel_form(
                ("Font", panel_row(self.font_family)),
                ("Size", with_unit(self.text_size, "pt")),
            )
        )
        layout.addWidget(panel_title("Legend"))
        layout.addLayout(panel_row(self.show_legend, self.legend_layout))
        layout.addWidget(self.kinds)
        layout.addWidget(self.kind_name)
        layout.addLayout(panel_row(self.move_up, self.move_down))
        layout.addWidget(panel_title("Labels"))
        layout.addLayout(panel_row(self.add_text, self.label_atoms))
        layout.addWidget(self.labels)
        layout.addWidget(self.label_text)
        layout.addWidget(self.like_legend)
        layout.addLayout(
            panel_form(
                ("Size", with_unit(self.label_size, "pt", self.bold)),
                ("Colour", panel_row(self.label_colour, self.like_atom)),
            )
        )
        layout.addWidget(self.arrow)
        layout.addLayout(panel_row(self.align, self.remove))
        hint = QLabel("^ raises and _ lowers what follows: Ru_2, μ^+, CO_{12}. *Stars* slant it.")
        hint.setWordWrap(True)
        style_hint_text(hint)
        layout.addWidget(hint)
        layout.addStretch(1)

    # -- What the panel shows ----------------------------------------------------------

    def set_selection(self, labels: frozenset[int], *, legend: bool = False) -> None:
        """Show which labels are selected on the page, and whether the legend is."""

        self._selected, self._legend_selected = labels, legend
        self._sync_selection()

    def set_atoms_selected(self, count: int) -> None:
        self.label_atoms.setEnabled(count > 0)

    def edit_text(self) -> None:
        """Put the cursor in the selected label's text, to type another."""

        self.label_text.line.setFocus()
        self.label_text.line.selectAll()

    def refresh(self) -> None:
        """Show the figure's text as the edits now have it."""

        editor, notes = self._editor, self._editor.edits.notes
        if self._kinds_of is not editor.scene:
            self._kinds_of = editor.scene
            self._kinds_by_name = {atom.key.name: atom.styled_as for atom in editor.scene.atoms}
        with QSignalBlocker(self.font_family):
            font = notes.font or QFontInfo(figure_font("", 100)).family()
            self.font_family.setCurrentIndex(self.font_family.findText(font))
        set_number(self.text_size, notes.size_pt)

        self.show_legend.setChecked(notes.legend.shown)
        self.legend_layout.setCurrentIndex(self.legend_layout.findData(notes.legend.across))
        self.legend_layout.setEnabled(notes.legend.shown)
        kept = self._kind()
        kinds = legend_kinds(editor.scene, editor.edits, editor.drawing())
        with QSignalBlocker(self.kinds):
            _fill(
                self.kinds,
                {kind: plain_text(name_of(kind, editor.edits)) or kind for kind in kinds},
            )
            for row, kind in enumerate(kinds):
                left_out = kind in notes.legend.left_out
                self.kinds.item(row).setCheckState(
                    Qt.CheckState.Unchecked if left_out else Qt.CheckState.Checked
                )
            if kinds:
                self.kinds.setCurrentRow(kinds.index(kept) if kept in kinds else 0)
        self._sync_kind()

        drawn = editor.drawn_notes().labels
        with QSignalBlocker(self.labels):
            _fill(
                self.labels,
                {n: self._title_of(label, shown=n in drawn) for n, label in notes.labels.items()},
            )
        self._sync_selection()

    def _sync_selection(self) -> None:
        with QSignalBlocker(self.labels):
            for row in range(self.labels.count()):
                item = self.labels.item(row)
                item.setSelected(item.data(Qt.ItemDataRole.UserRole) in self._selected)
        self._sync_label()

    def _title_of(self, label: PhotoLabel, *, shown: bool) -> str:
        text = label.text
        if text is None:
            text = name_of(self._kind_of(label), self._editor.edits)
        title = plain_text(text) or "No text"
        if label.atom is not None:
            title = f"{title} – {label.atom}"
        return title if shown else f"{title} (atom not shown)"

    def _kind_of(self, label: PhotoLabel) -> str:
        """The kind of the atom a label follows."""

        assert label.atom is not None
        return self._kinds_by_name[label.atom.name]

    def _kind(self) -> str | None:
        item = self.kinds.currentItem()
        return None if item is None else item.data(Qt.ItemDataRole.UserRole)

    def _sync_kind(self) -> None:
        kind, row = self._kind(), self.kinds.currentRow()
        self.kind_name.setEnabled(kind is not None)
        self.kind_name.set_markup("" if kind is None else name_of(kind, self._editor.edits))
        self.move_up.setEnabled(row > 0)
        self.move_down.setEnabled(0 <= row < self.kinds.count() - 1)

    def _labels_chosen(self) -> list[int]:
        return [number for number in self._editor.edits.notes.labels if number in self._selected]

    def _first(self) -> PhotoLabel:
        chosen = self._labels_chosen()
        return self._editor.edits.notes.labels[chosen[0]] if chosen else PhotoLabel("")

    def _size(self) -> float:
        return self._editor.edits.notes.size_pt

    def _sync_label(self) -> None:
        chosen = self._labels_chosen()
        labels = [self._editor.edits.notes.labels[number] for number in chosen]
        first = self._first()
        of_atoms = bool(labels) and all(label.atom is not None for label in labels)
        for control in (self.label_text, self.label_size, self.bold, self.remove):
            control.setEnabled(bool(chosen))
        for control in (self.like_legend, self.like_atom, self.arrow):
            control.setEnabled(of_atoms)
        self.align.setEnabled(bool(chosen) or self._legend_selected)
        text = first.text
        if text is None:
            text = name_of(self._kind_of(first), self._editor.edits)
        self.label_text.set_markup(text)
        self.like_legend.setChecked(of_atoms and first.text is None)
        set_number(self.label_size, first.size_pt or self._size())
        self.bold.setChecked(first.bold)
        self.like_atom.setChecked(of_atoms and first.like_atom)
        self.label_colour.setEnabled(bool(chosen) and not (of_atoms and first.like_atom))
        self.label_colour.set_colour(first.color or (0.0, 0.0, 0.0))
        self.arrow.setChecked(of_atoms and first.arrow)

    # -- Edits -------------------------------------------------------------------------

    def _change(self, **parts: object) -> None:
        self._editor.change_notes(**parts)
        self.edited.emit()

    def _change_legend(self, **parts: object) -> None:
        self._editor.change_legend(**parts)
        self.edited.emit()

    def _tick(self, item: QListWidgetItem) -> None:
        kind = item.data(Qt.ItemDataRole.UserRole)
        left_out = self._editor.edits.notes.legend.left_out
        shown = item.checkState() == Qt.CheckState.Checked
        self._change_legend(left_out=left_out - {kind} if shown else left_out | {kind})

    def _name_kind(self, name: str) -> None:
        kind = self._kind()
        if kind is not None:
            self._editor.name_kind(kind, name)
            self.edited.emit()

    def _move_kind(self, by: int) -> None:
        kind = self._kind()
        if kind is not None:
            self._editor.move_in_legend(kind, by)
            self.edited.emit()

    def _add_text(self) -> None:
        added = self._editor.add_labels([PhotoLabel(_NEW_TEXT)])
        self.edited.emit()
        self.labels_wanted.emit(added)
        self.edit_text()

    def _change_labels(self, **parts: object) -> None:
        self._editor.change_labels(self._labels_chosen(), **parts)
        self.edited.emit()

    def _follow_legend(self, follow: bool) -> None:
        self._editor.follow_legend(self._labels_chosen(), follow)
        self.edited.emit()

    def remove_selected(self) -> None:
        """Take the selected labels off the figure, once confirmed."""

        chosen = self._labels_chosen()
        if chosen and workflow_table_utils.confirm_destructive(
            self,
            "Remove label" if len(chosen) == 1 else "Remove labels",
            f"Remove {plural(len(chosen), 'label')} from the figure?",
            "Undo brings them back until Photo mode closes."
            if len(chosen) > 1
            else "Undo brings it back until Photo mode closes.",
            accept_label="Remove label" if len(chosen) == 1 else "Remove labels",
        ):
            self._editor.remove_labels(chosen)
            self.edited.emit()

    def _select_in_figure(self) -> None:
        self.labels_wanted.emit(
            [item.data(Qt.ItemDataRole.UserRole) for item in self.labels.selectedItems()]
        )


def _fill(shown: QListWidget, rows: Mapping[str, str] | Mapping[int, str]) -> None:
    """Show the texts of ``rows``, keyed by what each item stands for.

    Items for the same things are kept: a list may be filled while it handles a click on
    one of them.
    """

    keys = [shown.item(row).data(Qt.ItemDataRole.UserRole) for row in range(shown.count())]
    if keys != list(rows):
        shown.clear()
        for key in rows:
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, key)
            shown.addItem(item)
    for row, text in enumerate(rows.values()):
        shown.item(row).setText(text)


class MarkupEdit(QWidget):
    """A line of marked-up text, with buttons that mark what is selected in it."""

    #: The user has typed or marked something, and this is all of it.
    edited = Signal(str)

    def __init__(self, name: str) -> None:
        super().__init__()
        self.line = QLineEdit()
        self.line.setAccessibleName(name)
        self.line.editingFinished.connect(self._finish)
        self.italic = self._mark_button("Italic", "*{}*")
        self.raised = self._mark_button("Superscript", "^{{{}}}")
        self.lowered = self._mark_button("Subscript", "_{{{}}}")
        for button in (self.italic, self.raised, self.lowered):
            button.setAccessibleName(f"{button.text()} in {name[0].lower()}{name[1:]}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(SPACING.xs)
        layout.addWidget(self.line)
        row: QHBoxLayout = panel_row(self.italic, self.raised, self.lowered)
        layout.addLayout(row)

    def _mark_button(self, text: str, mark: str):
        button = panel_button(text, f"{text} for the characters selected in the text.")
        # The text keeps its selection only while it keeps the focus.
        button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        button.clicked.connect(self._marker(mark))
        return button

    def _marker(self, mark: str) -> Callable[[], None]:
        def apply() -> None:
            line = self.line
            start, chosen = line.selectionStart(), line.selectedText()
            if not chosen:
                start, chosen = line.cursorPosition(), ""
            line.insert(mark.format(chosen))
            if chosen:
                self._finish()
            else:
                # Between the marks, to type what goes there.
                line.setCursorPosition(start + mark.format("\0").index("\0"))
                line.setFocus()

        return apply

    def set_markup(self, markup: str) -> None:
        """Show ``markup``, unless it is there already: that would move the cursor."""

        if self.line.text() != markup:
            self.line.setText(markup)
        self.line.setModified(False)

    def _finish(self) -> None:
        if self.line.isModified():
            self.line.setModified(False)
            self.edited.emit(self.line.text())
