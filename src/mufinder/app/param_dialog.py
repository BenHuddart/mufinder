"""Standalone CASTEP parameter dialog with progressive advanced controls."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from html import escape
from typing import Any, Iterable

from PySide6.QtCore import QEvent, QMargins, QModelIndex, QRect, QSize, Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mufinder.app import workflow_table_utils
from mufinder.app.eliding_label import breakable
from mufinder.app.help_dialog import ParameterHelpDialog
from mufinder.app.icons import icon
from mufinder.app.param_widgets import ParamEditorBase, create_param_editor
from mufinder.app.screen_utils import clamped_size
from mufinder.castep_io.gui_metadata import (
    gui_flag_is_explicitly_off,
    gui_flag_is_unset,
    gui_value_is_active,
    infer_task,
    is_optional_bool_spec,
    keyword_category_label,
    keyword_locked_in_workflow,
    keyword_visible_for_task,
    keyword_visible_in_workflow,
    normalize_gui_value,
    validate_gui_values,
)
from mufinder.app.keyword_catalog_notice import CATALOG_SETUP_HINT
from mufinder.app.table_keyboard import (
    is_tab_stop,
    keep_tab_on_chosen_option,
    set_screen_tab_order,
)
from mufinder.app.theme import (
    controls_scroll_area,
    reading_scroll_area,
    scaled_to_text,
    track_item_view_corners,
)
from mufinder.castep_io.schema import KeywordSpec, keyword_catalog_status
from mufinder.domain.text import plural

_ALWAYS_VISIBLE_ADVANCED_NAMES = ("spin_polarized",)
# Fallback preference order when the caller has not supplied a
# preferred_exclusive hint via set_values.  When both halves of an exclusive
# pair are pre-filled for UX toggle convenience, callers must pass the hint;
# this constant is consulted only when they do not (e.g. neither member has
# been configured yet and the dialog should default to a sensible choice).
_PREFERRED_EXCLUSIVE_NAMES = ("cut_off_energy", "kpoint_mp_grid")

#: The task in words, as the dialog shows it; any other task shows as its keyword value.
_TASK_WORDS = {
    "SINGLEPOINT": "Single-point energy",
    "GEOMETRYOPTIMIZATION": "Geometry optimisation",
    "TRANSITIONSTATESEARCH": "Transition-state search",
    "MAGRES": "Magnetic resonance",
    "PHONON": "Phonons",
}

#: Object names of the button beside a parameter's name that opens its
#: information, and of the button that removes an added parameter.
INFO_BUTTON_NAME = "parameterInfoButton"
REMOVE_BUTTON_NAME = "parameterRemoveButton"

#: What the "mixed" marker beside a value says, and what it says once Reset gives each row its own default.
MIXED_VALUE_TOOLTIP = (
    "The selected rows have different values for this parameter. "
    "Each row keeps its own value unless you change it here."
)
_OWN_DEFAULTS_TOOLTIP = "Each selected row goes back to its own default, and the defaults differ."


@dataclass(slots=True)
class _DialogRow:
    spec: KeywordSpec
    editor: ParamEditorBase | None
    radio: QRadioButton | None
    locked: bool
    advanced: bool
    # The widgets the search filter shows or hides: the row's name and value
    # cells, which the two keywords of an either-or pair share.
    cells: tuple[QWidget, ...] = ()
    # The keyword's own editor with its remove button, shown while it is chosen.
    member: QWidget | None = None


@dataclass(frozen=True, slots=True)
class WorkflowTableRow:
    """A table row of a parameter dialog that holds no keyword.

    It sits directly below the row of the keyword ``after``, or last when that
    keyword has no row, and keeps its widgets when the rows are rebuilt. The
    search shows it while the query occurs in ``search_text``; without one it
    follows the row of ``after``.
    """

    after: str
    label: QWidget
    value: QWidget
    search_text: str | None = None


class _AdvancedSelectionDialog(QDialog):
    """Dialog that allows selecting one or more advanced parameters to add.

    Parameters are grouped under their category heading, both sorted by name,
    with the description wrapped in a second column.
    """

    def __init__(self, specs: list[KeywordSpec], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add advanced parameters")
        self.resize(640, 560)

        layout = QVBoxLayout(self)

        blurb = QLabel("Select one or more advanced parameters to add.")
        blurb.setWordWrap(True)
        layout.addWidget(blurb)

        self._search = QLineEdit(self)
        self._search.setPlaceholderText("Search by name, keyword, description, or group")
        self._search.setAccessibleName("Search parameters")
        self._search.textChanged.connect(self._apply_filter)
        layout.addWidget(self._search)

        self._tree = QTreeWidget(self)
        self._tree.setAccessibleName("Parameters to add")
        self._tree.setColumnCount(2)
        self._tree.setHeaderLabels(["Parameter", "Description"])
        self._tree.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._tree.setRootIsDecorated(False)
        self._tree.setItemsExpandable(False)
        self._tree.setUniformRowHeights(False)
        self._tree.setWordWrap(True)
        self._tree.setTextElideMode(Qt.TextElideMode.ElideNone)
        self._tree.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        header = self._tree.header()
        header.setStretchLastSection(True)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self._tree.setItemDelegate(_WrappedRowDelegate(self._tree))
        # Row heights follow the description column's width; a resize drag
        # re-wraps the rows once it settles, not on every pixel.
        self._relayout_timer = QTimer(self)
        self._relayout_timer.setSingleShot(True)
        self._relayout_timer.setInterval(0)
        self._relayout_timer.timeout.connect(self._tree.doItemsLayout)
        header.sectionResized.connect(self._on_section_resized)
        track_item_view_corners(self._tree)

        groups: dict[str, list[KeywordSpec]] = {}
        for spec in specs:
            groups.setdefault(keyword_category_label(spec.category), []).append(spec)
        heading_font = QFont(self._tree.font())
        heading_font.setBold(True)
        for heading in sorted(groups, key=str.casefold):
            group = QTreeWidgetItem([heading])
            group.setFlags(Qt.ItemFlag.ItemIsEnabled)
            group.setFont(0, heading_font)
            self._tree.addTopLevelItem(group)
            group.setFirstColumnSpanned(True)
            for spec in sorted(groups[heading], key=_spec_display_key):
                label = spec.label or spec.name.upper()
                item = QTreeWidgetItem([label, spec.description or ""])
                item.setData(0, Qt.ItemDataRole.UserRole, spec.name)
                item.setData(
                    0,
                    Qt.ItemDataRole.UserRole + 1,
                    " ".join(
                        [
                            spec.name,
                            *(spec.aliases or ()),
                            label,
                            spec.description or "",
                            heading,
                        ]
                    ).lower(),
                )
                item.setToolTip(0, spec.name.upper())
                item.setFlags(
                    Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsUserCheckable
                    | Qt.ItemFlag.ItemNeverHasChildren
                )
                item.setCheckState(0, Qt.CheckState.Unchecked)
                group.addChild(item)
        self._tree.expandAll()
        layout.addWidget(self._tree, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        self._accept_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if self._accept_button is not None:
            self._accept_button.setText("Add parameters")
            self._accept_button.setDefault(True)
            workflow_table_utils.reserve_button_width(
                self._accept_button,
                "Add parameters",
                f"Add {plural(max(len(specs), 999), 'parameter')}",
            )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._tree.itemChanged.connect(self._refresh_accept_button)
        self._refresh_accept_button()

    def _refresh_accept_button(self) -> None:
        if self._accept_button is None:
            return
        count = len(self.selected_names())
        self._accept_button.setText(
            f"Add {plural(count, 'parameter')}" if count else "Add parameters"
        )

    def _on_section_resized(self, logical_index: int, old_size: int, new_size: int) -> None:
        if logical_index == 1 and old_size != new_size:
            self._relayout_timer.start()

    def _parameter_items(self) -> Iterator[QTreeWidgetItem]:
        for group_index in range(self._tree.topLevelItemCount()):
            group = self._tree.topLevelItem(group_index)
            for child_index in range(group.childCount()):
                yield group.child(child_index)

    def selected_names(self) -> tuple[str, ...]:
        selected: list[str] = []
        for item in self._parameter_items():
            if item.checkState(0) != Qt.CheckState.Checked:
                continue
            name = item.data(0, Qt.ItemDataRole.UserRole)
            if isinstance(name, str):
                selected.append(name)
        return tuple(selected)

    def _apply_filter(self) -> None:
        query = self._search.text().strip().lower()
        for group_index in range(self._tree.topLevelItemCount()):
            group = self._tree.topLevelItem(group_index)
            any_visible = False
            for child_index in range(group.childCount()):
                item = group.child(child_index)
                haystack = str(item.data(0, Qt.ItemDataRole.UserRole + 1) or "")
                hidden = bool(query) and query not in haystack
                item.setHidden(hidden)
                any_visible = any_visible or not hidden
            group.setHidden(not any_visible)


class _WrappedRowDelegate(QStyledItemDelegate):
    """Size picker rows to the wrapped description and a whole check box.

    The default delegate sizes a row to one line of text, so a long description
    is cut short and the themed check box is clipped at the top and bottom.
    """

    def __init__(self, tree: QTreeWidget) -> None:
        super().__init__(tree)
        self._tree = tree

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        hint = super().sizeHint(option, index)
        style = self._tree.style()
        indicator_width = style.pixelMetric(QStyle.PixelMetric.PM_IndicatorWidth, None, self._tree)
        indicator_height = style.pixelMetric(
            QStyle.PixelMetric.PM_IndicatorHeight, None, self._tree
        )
        width = hint.width()
        height = max(hint.height(), indicator_height + _ROW_PADDING)
        if index.column() == 0 and index.parent().isValid():
            # Measured: without this the themed check box pushes the longest
            # names into an ellipsis under ResizeToContents.
            width += indicator_width
        elif index.column() == 1:
            text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
            available = max(self._tree.header().sectionSize(1) - 2 * _ROW_PADDING, 1)
            bounds = option.fontMetrics.boundingRect(
                QRect(0, 0, available, 1_000_000), int(Qt.TextFlag.TextWordWrap), text
            )
            height = max(height, bounds.height() + _ROW_PADDING)
        return QSize(width, height)


_ROW_PADDING = 6


class _IntroLabel(QLabel):
    """The dialog's opening lines: plain text that wraps between words first.

    A word-wrapped label breaks only at spaces, so a word wider than the whole
    line (a long row name with no space in it) would run past the dialog's edge.
    Such a word alone gets break points between its characters (``breakable``),
    so it wraps inside itself; every word that fits on a line keeps whole and
    moves to the next line instead. The line never sets the dialog's width. The
    break points, and the height the line keeps, follow the width and the font.
    """

    def __init__(self, text: str, parent: QWidget) -> None:
        super().__init__(parent)
        self._typed = text
        self._full: str | None = None
        self._tooltip_text: str | None = None
        # Row names are shown as typed: a name with markup in it stays text.
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setWordWrap(True)
        policy = QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        super().setText(text)
        self.setAccessibleName(text)

    def setText(self, text: str) -> None:  # noqa: N802 - Qt API naming.
        self._typed = text
        if self._full is None:
            self.setAccessibleName(text)
        if self.isVisible():
            self._refit(self.width())
        else:
            super().setText(text)
            self._refit_tooltip(self._layout_width())

    def set_full_text(self, text: str) -> None:
        """Make ``text`` the accessible name and, when it says more, the tooltip."""

        self._full = text
        self._tooltip_text = None
        self.setAccessibleName(text)
        self._refit_tooltip(self._layout_width())

    def set_tooltip_text(self, text: str) -> None:
        """Show ``text`` as an escaped, word-wrapped tooltip without changing accessible name."""

        self._tooltip_text = text
        self._refit_tooltip(self._layout_width())

    def _layout_width(self) -> int:
        if self.isVisible():
            return self.width()
        parent = self.parentWidget()
        return max(self.width(), parent.width()) if parent is not None else self.width()

    def _text_width(self, width: int) -> int:
        margins = self.contentsMargins()
        return max(1, width - margins.left() - margins.right() - 2 * self.margin())

    def _fitted(self, text: str, width: int) -> str:
        """Return ``text`` with break points inside each word wider than ``width``."""

        metrics = self.fontMetrics()
        room = self._text_width(width)
        return breakable(text, lambda word: metrics.horizontalAdvance(word) <= room)

    def _refit_tooltip(self, width: int) -> None:
        tooltip_source = self._tooltip_text
        if tooltip_source is None and self._full is not None:
            tooltip_source = self._full if self._full != self._typed else ""
        if tooltip_source is not None:
            # As rich text the tooltip word-wraps (plain text would run on as one
            # line), keeping each name's spacing; a name too long for the line
            # breaks there as it does here.
            self.setToolTip(
                f'<p style="white-space: pre-wrap">{escape(self._fitted(tooltip_source, width))}</p>'
                if tooltip_source
                else ""
            )

    def _refit(self, width: int) -> None:
        fitted = self._fitted(self._typed, width)
        if fitted != self.text():
            super().setText(fitted)
        self._refit_tooltip(width)

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API naming.
        margins = self.contentsMargins()
        bounds = self.fontMetrics().boundingRect(
            QRect(0, 0, self._text_width(width), 1_000_000),
            # As QLabel draws it: a tab pasted into a row label opens out.
            int(Qt.TextFlag.TextWordWrap | Qt.TextFlag.TextExpandTabs),
            self._fitted(self._typed, width),
        )
        return bounds.height() + margins.top() + margins.bottom() + 2 * self.margin()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        self._refit(event.size().width())
        super().resizeEvent(event)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().showEvent(event)
        self._refit(self.width())

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            if self.isVisible():
                self._refit(self.width())
            else:
                self._refit_tooltip(self._layout_width())


def _tab_stops_in(widget: QWidget) -> list[QWidget]:
    """The controls in ``widget`` that take Tab focus, in the order they were created.

    A control is taken whole, without its inner widgets (``is_tab_stop``). Hidden
    and disabled controls are kept, since Tab skips them until the search shows
    them again. It walks ``children()``, as ``table_keyboard`` does, not
    ``findChildren``.
    """

    if is_tab_stop(widget):
        return [widget]
    return [
        control
        for child in widget.children()
        if isinstance(child, QWidget) and not child.isWindow()
        for control in _tab_stops_in(child)
    ]


def _spec_display_key(spec: KeywordSpec) -> tuple[str, str]:
    return ((spec.label or spec.name).casefold(), spec.name)


class ParameterDialog(QDialog):
    """Table-style parameter editor dialog with workflow constraints."""

    def __init__(
        self,
        *,
        specs: list[KeywordSpec],
        workflow_stage: str,
        locked_values: dict[str, str] | None = None,
        intro_text: str | None = None,
        intro_full_text: str | None = None,
        read_only: bool = False,
        editable_names: Iterable[str] | None = None,
        blocked_names: Iterable[str] = (),
        species_options: Sequence[str] = (),
        values: dict[str, Any] | None = None,
        preferred_exclusive: str | None = None,
        advanced_names: Iterable[str] | None = None,
        mixed_names: Iterable[str] | None = None,
        defaults: Mapping[str, Any] | None = None,
        mixed_defaults: Iterable[str] = (),
        parent: QWidget | None = None,
    ) -> None:
        """Build the dialog and its rows once.

        ``values`` (with ``preferred_exclusive``), ``advanced_names`` and
        ``mixed_names`` are applied as :meth:`set_values`,
        :meth:`set_advanced_names` and :meth:`set_mixed_names` apply them, in
        that order, and the rows are then built once. ``intro_full_text`` is
        ``intro_text`` with every row named (see :meth:`set_intro_full_text`).
        Each exclusive group's
        choice therefore comes from the seed alone, never from the defaults of
        editors built along the way.

        ``defaults`` are the values a row with none of its own takes, which
        Reset puts back (the keyword's own default for a parameter not in it);
        an either-or pair goes back to whichever of its two is in it, or to
        neither. Without ``defaults`` Reset puts back what the dialog opened
        with. ``mixed_defaults`` names the parameters whose default differs
        between the rows being edited: resetting one gives each row its own.
        """

        super().__init__(parent)
        # Rows are built once, at the end of __init__, after every seed is applied.
        self._rows_deferred = True
        self.setWindowTitle("CASTEP parameters")
        self.resize(clamped_size(self, 900, 720))

        self._workflow_stage = workflow_stage
        self._locked_values = dict(locked_values or {})
        locked_task = str(self._locked_values.get("task", "")).strip().upper()
        self._task = locked_task or infer_task(workflow_stage)
        self._read_only = bool(read_only)
        self._editable_names = (
            None
            if editable_names is None
            else {str(name).strip() for name in editable_names if str(name).strip()}
        )
        self._extra_blocked_names = frozenset(
            str(name).strip().lower() for name in blocked_names if str(name).strip()
        )
        self._species_options = tuple(species_options)
        self._task_spec: KeywordSpec | None = None
        self._task_editor: ParamEditorBase | None = None

        self._specs_by_name: dict[str, KeywordSpec] = {}
        self._order: dict[str, int] = {}
        for index, spec in enumerate(specs):
            if spec.name == "task":
                self._task_spec = spec
                continue
            if spec.name in self._specs_by_name:
                continue
            self._specs_by_name[spec.name] = spec
            self._order[spec.name] = index

        self._blocked_names = self._compute_blocked_names()
        self._values: dict[str, Any] = {}
        self._seeded_from_values = False
        self._added_advanced: set[str] = set()
        self._rows: dict[str, _DialogRow] = {}
        self._row_default_values: dict[str, object] = {}
        self._exclusive_groups: dict[tuple[str, ...], set[str]] = {}
        self._exclusive_selection: dict[tuple[str, ...], str | None] = {}
        self._just_added_advanced: set[str] = set()
        # QButtonGroups handle Qt-level mutual exclusion across radios that
        # live in different parent widgets (each row's radio is parented to
        # its own label container, so Qt's auto-exclusivity does not span
        # rows by itself). Keyed by the same group_key used for selection.
        self._exclusive_button_groups: dict[tuple[str, ...], QButtonGroup] = {}
        # Name that should take priority in exclusive-group selection when
        # set by the caller via set_values(..., preferred_exclusive=...).
        self._preferred_exclusive: str | None = None
        # Parameters whose value differs between the rows being edited and that
        # the user has not touched yet (see set_mixed_names). Their "mixed"
        # marker labels are kept so they can be hidden as soon as one is edited.
        self._mixed_names: set[str] = set()
        self._mixed_markers: dict[str, QLabel] = {}
        # What each mixed parameter's editor showed before it was touched.
        self._mixed_shown: dict[str, Any] = {}
        self._reset_names: set[str] = set()
        self._defaults_given = defaults is not None
        self._reset_values: dict[str, Any] = dict(defaults or {})
        self._mixed_defaults = frozenset(mixed_defaults)
        # Without given defaults, the pair choices the dialog opened with.
        self._default_choices: frozenset[str] | None = None
        self._reset_buttons: dict[str, QPushButton] = {}

        root = QVBoxLayout(self)

        catalog_status = keyword_catalog_status()
        if catalog_status.is_starter:
            self._catalog_notice = QLabel(
                "Only MuFinder's limited built-in keyword set is available, so some CASTEP parameters are "
                f"not offered here. {CATALOG_SETUP_HINT}"
            )
            self._catalog_notice.setWordWrap(True)
            self._catalog_notice.setObjectName("catalogFallbackNotice")
            root.addWidget(self._catalog_notice)

        self._intro_label: _IntroLabel | None = None
        if intro_text:
            self._intro_label = self._make_wrapped_label(intro_text)
            self._intro_label.setObjectName("parameterDialogIntro")
            root.addWidget(self._intro_label)
            if intro_full_text is not None:
                self.set_intro_full_text(intro_full_text)

        self._mixed_notice = QLabel(
            "Parameters marked 'mixed' differ between the selected rows. Each row keeps its "
            "own value for them unless you change the parameter here.",
            self,
        )
        self._mixed_notice.setWordWrap(True)
        self._mixed_notice.setObjectName("hintText")
        self._mixed_notice.hide()
        root.addWidget(self._mixed_notice)

        task_row = QHBoxLayout()
        task_row.addWidget(QLabel("Task"))
        task_control: QWidget
        if self._task_spec is not None and not self._task_locked():
            self._task_editor = create_param_editor(
                self._task_spec,
                self,
                species_options=self._species_options,
            )
            self._task_editor.set_value(self._task)
            self._task_editor.value_changed.connect(self._on_task_changed)
            if self._read_only or not self._is_name_editable("task"):
                self._task_editor.setEnabled(False)
            task_row.addWidget(self._task_editor, 1)
            task_control = self._task_editor
        else:
            # A task the dialog cannot change reads as words, not as a field.
            self._task_display = QLabel(_TASK_WORDS.get(self._task, self._task), self)
            self._task_display.setAccessibleName("Task")
            self._task_display.setToolTip(f"TASK : {self._task}")
            task_row.addWidget(self._task_display, 1)
            task_control = self._task_display
        root.addLayout(task_row)

        search_row = QHBoxLayout()
        search_row.addWidget(QLabel("Search"))
        self._search_input = QLineEdit(self)
        self._search_input.setPlaceholderText("Filter by name, alias, description, or category")
        self._search_input.setAccessibleName("Search")
        # The search only hides rows; every parameter stays in the dialog's
        # state, so hidden values are still collected and validated.
        self._search_input.textChanged.connect(lambda *_: self._apply_search_filter())
        search_row.addWidget(self._search_input, 1)
        root.addLayout(search_row)

        # A read-only dialog's editors are disabled, so nothing else can carry the keyboard.
        make_scroll_area = reading_scroll_area if self._read_only else controls_scroll_area
        self._scroll_area = make_scroll_area(self, framed=True)
        self._table_widget = QWidget(self._scroll_area)
        self._table_layout = QGridLayout(self._table_widget)
        self._table_layout.setContentsMargins(0, 0, 0, 0)
        self._table_layout.setColumnStretch(0, 2)
        self._table_layout.setColumnStretch(1, 4)
        self._table_layout.setColumnStretch(2, 0)
        self._scroll_area.setWidget(self._table_widget)
        # QScrollArea handles its content widget's LayoutRequest internally without
        # propagating it to the dialog; observe it so in-table width changes keep
        # the dialog's minimum width in sync.
        self._table_widget.installEventFilter(self)
        root.addWidget(self._scroll_area, 1)
        self._workflow_rows = self._build_workflow_rows()

        controls_row = QHBoxLayout()
        self._add_advanced_button = QPushButton("+ Add parameter", self)
        self._add_advanced_button.clicked.connect(self._open_add_advanced_dialog)
        controls_row.addWidget(self._add_advanced_button)
        controls_row.addStretch(1)
        root.addLayout(controls_row)

        if self._read_only:
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, parent=self)
            buttons.rejected.connect(self.reject)
        else:
            buttons = QDialogButtonBox(
                QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
                parent=self,
            )
            buttons.accepted.connect(self._accept_if_valid)
            buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        if values is not None:
            self.set_values(values, preferred_exclusive=preferred_exclusive)
        if advanced_names is not None:
            self.set_advanced_names(advanced_names)
        if mixed_names is not None:
            self.set_mixed_names(mixed_names)
        self._mixed_notice.setVisible(self._has_mixed_values())
        self._task_control = task_control
        self._rows_deferred = False
        self._rebuild_rows(preserve_current=False)
        self._capture_opening_defaults()

    def _build_workflow_rows(self) -> tuple[WorkflowTableRow, ...]:
        """Return this dialog's rows that hold no keyword, parented to the table widget.

        Called once from the constructor, before any row is built.
        """

        return ()

    def set_values(
        self,
        values: dict[str, Any],
        *,
        preferred_exclusive: str | None = None,
    ) -> None:
        """Apply externally supplied values to known rows.

        ``preferred_exclusive`` names the member of an exclusive group that
        should be selected, overriding the built-in preference order.  Use
        this when the caller has pre-filled both halves of a mutually exclusive
        pair for UX toggling convenience and needs to preserve which half was
        the true active choice (e.g. ``"kpoint_mp_spacing"`` vs
        ``"kpoint_mp_grid"``).
        """

        self._seeded_from_values = True
        self._reset_names.clear()
        self._mixed_shown.clear()
        for name, value in values.items():
            if name == "task":
                if self._task_editor is not None:
                    self._task_editor.set_value(value)
                    self._task = str(self._task_editor.value()).strip().upper()
                continue
            if name not in self._specs_by_name or name in self._extra_blocked_names:
                continue
            self._values[name] = value
            if self._is_advanced_name(name) and name not in _ALWAYS_VISIBLE_ADVANCED_NAMES:
                self._added_advanced.add(name)

        # Recompute exclusive defaults from newly provided values.
        self._preferred_exclusive = preferred_exclusive
        self._exclusive_selection.clear()
        if not self._defaults_given:
            self._reset_values = dict(self._values)
        self._rebuild_rows(preserve_current=False)
        self._capture_opening_defaults()

    def _capture_opening_defaults(self) -> None:
        """Without given defaults, make the pair choices the dialog shows now Reset's."""

        if self._rows_deferred or self._defaults_given:
            return
        self._default_choices = frozenset(
            name for name in self._exclusive_selection.values() if name is not None
        )
        self._refresh_reset_buttons()

    def _has_mixed_values(self) -> bool:
        """Return whether any parameter or workflow control opened in a mixed state."""

        return bool(self._mixed_names)

    def set_mixed_names(self, names: Iterable[str]) -> None:
        """Mark parameters whose value differs between the rows being edited.

        Call after :meth:`set_values` when one dialog edits several rows. A
        mixed parameter is shown with a "mixed" marker and is left out of
        :meth:`collect_values` until the user changes it, so the caller can keep
        each row's own value (see :meth:`untouched_mixed_names`). Editing it,
        resetting it, or switching the choice in its exclusive group clears the
        marker, and its value is then collected and applies to every row.
        """

        self._mixed_names = {
            str(name)
            for name in names
            if str(name) in self._specs_by_name and str(name) not in self._extra_blocked_names
        }
        self._mixed_notice.setVisible(self._has_mixed_values())
        self._rebuild_rows()

    def set_intro_full_text(self, text: str) -> None:
        """Give the opening lines, when cut short, ``text`` in full.

        ``text`` is the intro with every row named. It becomes the line's
        accessible name and, when it says more than the line shows, its tooltip.
        """

        if self._intro_label is not None and text:
            self._intro_label.set_full_text(text)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().resizeEvent(event)
        self._fit_height()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().showEvent(event)
        self._fit_height()
        frame_extra = max(0, self.frameGeometry().width() - self.geometry().width())
        max_client = (
            clamped_size(self, self.width() + frame_extra, 1, fraction=1.0).width() - frame_extra
        )
        if self.width() > max_client >= self.minimumWidth():
            self.resize(max_client, self.height())

    def event(self, event: QEvent) -> bool:
        handled = super().event(event)
        if event.type() == QEvent.Type.LayoutRequest:
            self._fit_height()
        return handled

    def eventFilter(self, watched, event: QEvent) -> bool:  # noqa: N802 - Qt API naming.
        if (
            not self._rows_deferred
            and watched is self._table_widget
            and event.type() == QEvent.Type.LayoutRequest
        ):
            self._fit_height()
        return super().eventFilter(watched, event)

    def _make_wrapped_label(self, text: str) -> _IntroLabel:
        """Build a plain-text wrapped label that breaks long words without widening the dialog."""

        return _IntroLabel(text, self)

    def _scroll_area_minimum_width(self) -> int:
        """Width that keeps every visible parameter-row control inside the viewport.

        Reserves the vertical scroll bar's width even while the bar is hidden,
        so shrinking the dialog vertically never steals width from the table and
        pushes ``Reset`` or ``Info`` behind a sideways scroll. Capped to the
        available screen width so the dialog never grows past the screen.
        """

        table_width = max(
            self._table_layout.totalMinimumSize().width(),
            self._table_widget.minimumSizeHint().width(),
        )
        style = self._scroll_area.style()
        margins = self._scroll_area.contentsMargins()
        viewport_margins = self._scroll_area.viewportMargins()
        vbar = self._scroll_area.verticalScrollBar()
        scrollbar_width = max(
            vbar.sizeHint().width(),
            style.pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent, None, self._scroll_area),
        )
        scrollbar_spacing = max(
            0,
            style.pixelMetric(
                QStyle.PixelMetric.PM_ScrollView_ScrollBarSpacing, None, self._scroll_area
            ),
        )
        needed = (
            table_width
            + 2 * self._scroll_area.frameWidth()
            + margins.left()
            + margins.right()
            + viewport_margins.left()
            + viewport_margins.right()
            + scrollbar_width
            + scrollbar_spacing
        )
        root = self.layout()
        root_margins = root.contentsMargins() if root is not None else QMargins()
        dialog_margins = self.contentsMargins()
        dialog_chrome = (
            root_margins.left()
            + root_margins.right()
            + dialog_margins.left()
            + dialog_margins.right()
        )
        frame_extra = (
            max(0, self.frameGeometry().width() - self.geometry().width())
            if self.isVisible()
            else 0
        )
        total_chrome = dialog_chrome + frame_extra
        capped_dialog = clamped_size(self, needed + total_chrome, 1, fraction=1.0).width()
        return max(0, capped_dialog - total_chrome)

    def _sync_scroll_area_minimum_width(self) -> None:
        needed = self._scroll_area_minimum_width()
        if needed != self._scroll_area.minimumWidth():
            self._scroll_area.setMinimumWidth(needed)

    def _fit_height(self) -> None:
        """Keep room for every row control and every wrapped line at the dialog's width.

        A window's minimum size leaves out both the parameter table inside its
        scroll area and how tall its wrapped labels grow as it narrows, so made
        narrow enough the table's ``Reset`` and ``Info`` buttons would scroll
        out of sight and made short enough the layout would squeeze wrapped
        labels under the widgets below. The minimum width therefore follows the
        table (capped to the screen), and the minimum height is the layout's
        least height at the current width: a short dialog shrinks the parameter
        rows, and nothing is drawn over anything else.
        """

        if self._rows_deferred:
            return
        layout = self.layout()
        if layout is None:
            return
        self._sync_scroll_area_minimum_width()
        # The width as the layout would set it, which setting the height stops it doing.
        least = layout.totalMinimumSize()
        if layout.hasHeightForWidth():
            # Without a wrapped line shown, Qt answers -1 here.
            width = max(self.width(), least.width())
            least.setHeight(max(least.height(), layout.totalMinimumHeightForWidth(width)))
        minimum = least
        if minimum != self.minimumSize():
            self.setMinimumSize(minimum)

    def untouched_mixed_names(self) -> set[str]:
        """Return the mixed parameters the user left alone.

        Includes the other members of an exclusive group that has an untouched
        mixed member (for example ``kpoint_mp_spacing`` when ``kpoint_mp_grid``
        is mixed): the rows may differ in which member they use, so the group
        as a whole is left as it is on each row.
        """

        return {
            name
            for name in self._specs_by_name
            if name not in self._extra_blocked_names and self._is_untouched_mixed(name)
        }

    def reset_names(self) -> frozenset[str]:
        """Return parameters the user explicitly reset and has not edited since.

        When one dialog edits several rows whose per-row defaults differ,
        callers resolve each reset parameter back to each row's own default
        rather than copying the dialog's fallback value to every row.
        """

        return frozenset(self._reset_names)

    def _exclusive_partners(self, name: str) -> set[str]:
        """Return the parameters that cannot be set together with ``name``."""

        spec = self._specs_by_name.get(name)
        if spec is None:
            return set()
        partners: set[str] = set()
        for other_name, other in self._specs_by_name.items():
            if other_name == name:
                continue
            if (
                (spec.exclusive_group and other.exclusive_group == spec.exclusive_group)
                or other_name in spec.mutually_exclusive_with
                or name in other.mutually_exclusive_with
            ):
                partners.add(other_name)
        return partners

    def _is_untouched_mixed(self, name: str) -> bool:
        if not self._mixed_names:
            return False
        return name in self._mixed_names or bool(self._exclusive_partners(name) & self._mixed_names)

    def _mark_edited(self, name: str) -> None:
        """Record that the user set ``name``, so it now applies to every row."""

        if not self._is_untouched_mixed(name):
            return
        cleared = {name, *self._exclusive_partners(name)}
        self._mixed_names -= cleared
        for cleared_name in cleared:
            row = self._rows.get(cleared_name)
            if row is not None and row.editor is not None:
                row.editor.set_mixed(False)
        self._refresh_mixed_markers()

    def _refresh_mixed_markers(self) -> None:
        for name, marker in self._mixed_markers.items():
            marker.setVisible(self._is_untouched_mixed(name))

    def collect_values(self) -> dict[str, Any]:
        """Collect structured values for currently active rows.

        Rows hidden by the search filter are still collected. A mixed parameter
        the user did not touch is left out (see :meth:`set_mixed_names`). An
        unchecked flag is left out unless it is on by default; then it is
        collected as ``False``, so the workflow default does not turn it back on.
        """

        values: dict[str, Any] = {"task": self._task}
        for name, row in self._rows.items():
            if row.editor is None:
                continue
            if self._is_untouched_mixed(name):
                continue
            if self._in_inactive_exclusive_choice(name):
                continue
            value = row.editor.value()
            if value in (None, ""):
                continue
            if gui_flag_is_unset(row.spec, value):
                continue
            values[name] = value
        return values

    def validate(self) -> list[str]:
        """Validate field-level and cross-field constraints."""

        return validate_gui_values(
            self.collect_values(),
            self._specs_by_name,
            task=self._task,
            mixed_names=self._mixed_names,
        )

    def set_advanced_names(self, names: Iterable[str]) -> None:
        """Set the advanced rows that should be visible in the dialog."""

        candidates = {
            name
            for name in names
            if name in self._specs_by_name
            and self._is_advanced_name(name)
            and name not in _ALWAYS_VISIBLE_ADVANCED_NAMES
            and name not in self._blocked_names
        }
        for name, value in self._values.items():
            if (
                name in self._specs_by_name
                and self._is_advanced_name(name)
                and name not in _ALWAYS_VISIBLE_ADVANCED_NAMES
                and name not in self._blocked_names
                and (
                    gui_value_is_active(self._specs_by_name[name], value)
                    # Only a row collects a value: without one, a flag stored
                    # as off would go back to its enabled default.
                    or gui_flag_is_explicitly_off(self._specs_by_name[name], value)
                )
            ):
                candidates.add(name)
        self._added_advanced = candidates
        self._rebuild_rows()

    def advanced_names(self) -> tuple[str, ...]:
        """Return currently visible, user-selected advanced row names."""

        return tuple(sorted(self._added_advanced, key=lambda name: self._order.get(name, 10_000)))

    def _accept_if_valid(self) -> None:
        errors = self.validate()
        if errors:
            QMessageBox.warning(self, "Invalid parameters", "\n".join(errors))
            return
        self.accept()

    def _is_basic_name(self, name: str) -> bool:
        spec = self._specs_by_name[name]
        if not keyword_visible_for_task(spec, task=self._task):
            return False
        return keyword_visible_in_workflow(
            spec,
            workflow_stage=self._workflow_stage,
            include_advanced=False,
        )

    def _is_advanced_name(self, name: str) -> bool:
        spec = self._specs_by_name[name]
        if not keyword_visible_for_task(spec, task=self._task):
            return False
        visible_basic = keyword_visible_in_workflow(
            spec,
            workflow_stage=self._workflow_stage,
            include_advanced=False,
        )
        visible_advanced = keyword_visible_in_workflow(
            spec,
            workflow_stage=self._workflow_stage,
            include_advanced=True,
        )
        return visible_advanced and not visible_basic

    def _is_locked_name(self, name: str) -> bool:
        if name in self._locked_values:
            return True
        spec = self._specs_by_name[name]
        return keyword_locked_in_workflow(spec, workflow_stage=self._workflow_stage)

    def _is_name_editable(self, name: str) -> bool:
        if self._read_only:
            return False
        if self._editable_names is None:
            return True
        return name in self._editable_names

    def _task_locked(self) -> bool:
        if self._task_spec is None:
            return True
        if "task" in self._locked_values:
            return True
        return keyword_locked_in_workflow(self._task_spec, workflow_stage=self._workflow_stage)

    def _compute_blocked_names(self) -> set[str]:
        locked_names = {
            name
            for name in self._specs_by_name
            if name in self._locked_values
            or keyword_locked_in_workflow(
                self._specs_by_name[name], workflow_stage=self._workflow_stage
            )
        }

        blocked = set(self._extra_blocked_names)
        for name, spec in self._specs_by_name.items():
            if name in locked_names:
                continue
            if any(conflict in locked_names for conflict in spec.mutually_exclusive_with):
                blocked.add(name)
        return blocked

    def _visible_names(self) -> list[str]:
        """Return the parameters the dialog holds a row for, in display order.

        Independent of the search filter, which only hides rows (see
        :meth:`_displayed_names`).
        """

        names: list[str] = []
        for name in self._specs_by_name:
            if name in self._blocked_names:
                continue
            if self._is_basic_name(name):
                names.append(name)

        for name in self._specs_by_name:
            if name in self._blocked_names or name in names:
                continue
            if self._is_locked_name(name) and keyword_visible_in_workflow(
                self._specs_by_name[name],
                workflow_stage=self._workflow_stage,
                include_advanced=True,
            ):
                names.append(name)

        for name in self._added_advanced:
            if name in self._blocked_names or name in names:
                continue
            names.append(name)

        for name in _ALWAYS_VISIBLE_ADVANCED_NAMES:
            spec = self._specs_by_name.get(name)
            if (
                spec is None
                or name in self._blocked_names
                or name in names
                or not keyword_visible_for_task(spec, task=self._task)
                or not keyword_visible_in_workflow(
                    spec,
                    workflow_stage=self._workflow_stage,
                    include_advanced=True,
                )
            ):
                continue
            names.append(name)

        names.sort(key=lambda item: self._order.get(item, 10_000))
        return names

    def _row_matches_search(self, name: str) -> bool:
        query = self._search_input.text().strip().lower()
        return not query or self._matches_search(self._specs_by_name[name], query)

    def _row_shown(self, name: str) -> bool:
        """Whether the search shows ``name``'s row: a pair's while either keyword matches."""

        return any(
            self._row_matches_search(member) for member in self._group_key_for_name(name) or (name,)
        )

    def _displayed_names(self) -> list[str]:
        """Return the rows currently shown, i.e. those matching the search."""

        return [name for name in self._rows if self._row_shown(name)]

    def _apply_search_filter(self) -> None:
        # Hidden grid rows collapse to no height, so filtered rows leave no gap.
        for name, row in self._rows.items():
            shown = self._row_shown(name)
            for widget in row.cells:
                widget.setVisible(shown)
        self._refresh_reset_buttons()
        query = self._search_input.text().strip().lower()
        for workflow_row in self._workflow_rows:
            if workflow_row.search_text is not None:
                shown = not query or query in workflow_row.search_text.lower()
            else:
                shown = workflow_row.after not in self._rows or self._row_matches_search(
                    workflow_row.after
                )
            workflow_row.label.setVisible(shown)
            workflow_row.value.setVisible(shown)
        if not self._rows_deferred:
            self._table_layout.invalidate()
            self._fit_height()

    def _group_key_for_name(self, name: str) -> tuple[str, ...] | None:
        for group_key, names in self._exclusive_groups.items():
            if name in names:
                return group_key
        return None

    def _in_inactive_exclusive_choice(self, name: str) -> bool:
        group_key = self._group_key_for_name(name)
        if group_key is None:
            return False
        selected = self._exclusive_selection.get(group_key)
        return selected != name

    def _detach_layout_item(self, item) -> None:
        widget = item.widget()
        if widget is not None:
            if any(widget in (row.label, row.value) for row in self._workflow_rows):
                return
            widget.hide()
            widget.setParent(None)
            widget.deleteLater()
            return

        nested_layout = item.layout()
        if nested_layout is None:
            return

        while nested_layout.count():
            nested_item = nested_layout.takeAt(0)
            self._detach_layout_item(nested_item)

    def _first_control(self) -> QWidget:
        """The task control, or the search box when the task cannot be changed."""

        return next(
            (control for control in _tab_stops_in(self._task_control) if control.isEnabled()),
            self._search_input,
        )

    def _rebuild_rows(self, *, preserve_current: bool = True) -> None:
        if self._rows_deferred:
            return
        if preserve_current:
            self._capture_editor_values()
        focused = QApplication.focusWidget()
        focused_here = focused is not None and self.isAncestorOf(focused)

        previous_row_count = self._table_layout.rowCount()
        while self._table_layout.count():
            item = self._table_layout.takeAt(0)
            self._detach_layout_item(item)

        for row_index in range(previous_row_count + 2):
            self._table_layout.setRowStretch(row_index, 0)

        self._rows.clear()
        self._row_default_values.clear()
        self._mixed_markers.clear()
        # Detach and discard any prior button groups; new ones are created
        # below as rows are rebuilt. Reparenting to None lets Qt clean them
        # up alongside the rest of the row widgets.
        for button_group in self._exclusive_button_groups.values():
            button_group.setParent(None)
        self._exclusive_button_groups.clear()
        visible_names = self._visible_names()
        self._build_exclusive_groups(visible_names)

        parameter_header = QLabel("Parameter")
        parameter_header.setObjectName("parameterHeader")
        value_header = QLabel("Value")
        value_header.setObjectName("valueHeader")

        self._table_layout.addWidget(parameter_header, 0, 0)
        self._table_layout.addWidget(value_header, 0, 1)

        self._reset_buttons.clear()
        row_indexes, workflow_row_indexes, row_count = self._table_row_indexes(visible_names)
        # The name and value cells of each table row; an either-or pair shares one.
        shared_cells: dict[int, tuple[QWidget, QVBoxLayout, QWidget, QHBoxLayout]] = {}
        for name in visible_names:
            row_index = row_indexes[name]
            spec = self._specs_by_name[name]
            group_key = self._group_key_for_name(name)
            label_text = spec.label or spec.name.upper()
            first_in_row = row_index not in shared_cells
            if first_in_row:
                # A pair's two names stand one above the other, each with its info button.
                name_cell = QWidget(self._table_widget)
                name_layout = QVBoxLayout(name_cell)
                name_layout.setContentsMargins(0, 0, 0, 0)
                value_cell = QWidget(self._table_widget)
                value_layout = QHBoxLayout(value_cell)
                value_layout.setContentsMargins(0, 0, 0, 0)
                shared_cells[row_index] = (name_cell, name_layout, value_cell, value_layout)
                self._table_layout.addWidget(name_cell, row_index, 0)
                self._table_layout.addWidget(value_cell, row_index, 1)
            name_cell, name_layout, value_cell, value_layout = shared_cells[row_index]

            radio: QRadioButton | None = None
            if group_key is not None:
                radio = QRadioButton(label_text, name_cell)
                radio.setAccessibleName(label_text)
                radio.setChecked(self._exclusive_selection.get(group_key) == name)
                radio.setEnabled(self._is_name_editable(name))
                radio.toggled.connect(
                    lambda checked, g=group_key, n=name: self._on_exclusive_toggled(g, n, checked)
                )
                # The radios of a pair have no shared layout of their own, so a
                # QButtonGroup makes choosing one unchoose the other.
                button_group = self._exclusive_button_groups.get(group_key)
                if button_group is None:
                    button_group = QButtonGroup(self)
                    button_group.setExclusive(True)
                    self._exclusive_button_groups[group_key] = button_group
                button_group.addButton(radio)
                name_widget: QWidget = radio
            else:
                name_widget = QLabel(label_text, name_cell)
            # The information on the parameter is one button beside its name.
            info_button = QToolButton(name_cell)
            info_button.setObjectName(INFO_BUTTON_NAME)
            info_button.setIcon(icon("info"))
            info_button.setAutoRaise(True)
            info_button.setAccessibleName(f"Info on {label_text}")
            info_button.setToolTip(f"Info on {label_text}")
            info_button.clicked.connect(
                lambda _checked=False, row_spec=spec: self._show_help(row_spec)
            )
            name_line = QHBoxLayout()
            name_line.addWidget(name_widget)
            name_line.addWidget(info_button)
            name_line.addStretch(1)
            name_layout.addLayout(name_line)

            locked = self._is_locked_name(name)
            editor: ParamEditorBase | None = None
            if (
                self._read_only
                and self._seeded_from_values
                and not locked
                and name not in self._values
                and not self._is_untouched_mixed(name)
            ):
                value_widget: QWidget = QLabel("Unknown", self._table_widget)
            elif locked:
                raw_locked = self._locked_values.get(name, "Variable (set by workflow)")
                if isinstance(raw_locked, bool):
                    value_text = "TRUE" if raw_locked else "FALSE"
                else:
                    value_text = str(raw_locked)
                value_widget = QLabel(value_text, self._table_widget)
                value_widget.setEnabled(False)
            else:
                editor = create_param_editor(
                    spec,
                    self._table_widget,
                    species_options=self._species_options,
                )
                self._row_default_values[name] = self._reset_editor_value(editor)
                if name in self._values:
                    try:
                        editor.set_value(self._values[name])
                    except (TypeError, ValueError):
                        # Persisted/project-provided values can become stale if
                        # runtime metadata changes shape. Keep the dialog usable
                        # by leaving that editor at its current default.
                        pass
                elif self._seeded_from_values and is_optional_bool_spec(spec):
                    editor.set_value(None)
                if self._is_untouched_mixed(name):
                    editor.set_mixed(True)
                    self._mixed_shown.setdefault(name, editor.value())
                editor.value_changed.connect(lambda param=name: self._on_row_edited(param))
                if self._in_inactive_exclusive_choice(name):
                    editor.setEnabled(False)
                elif not self._is_name_editable(name):
                    editor.setEnabled(False)
                value_widget = editor
                if self._mixed_names or self._mixed_defaults:
                    # The editor cannot show several values at once, so a
                    # marker beside it says the rows differ; it is hidden once
                    # the parameter is edited.
                    value_widget = QWidget(self._table_widget)
                    marked_layout = QHBoxLayout(value_widget)
                    marked_layout.setContentsMargins(0, 0, 0, 0)
                    marked_layout.addWidget(editor, 1)
                    marker = QLabel("mixed", value_widget)
                    marker.setObjectName("mixedValueMarker")
                    marker.setToolTip(MIXED_VALUE_TOOLTIP)
                    marker.setVisible(self._is_untouched_mixed(name))
                    marked_layout.addWidget(marker)
                    self._mixed_markers[name] = marker

            # The keyword's value with its remove button; of a pair, only the
            # chosen keyword's shows.
            member = QWidget(value_cell)
            member_layout = QHBoxLayout(member)
            member_layout.setContentsMargins(0, 0, 0, 0)
            value_widget.setParent(member)
            member_layout.addWidget(value_widget, 1)
            remove_button = QToolButton(member)
            remove_button.setObjectName(REMOVE_BUTTON_NAME)
            remove_button.setIcon(icon("remove"))
            remove_button.setAutoRaise(True)
            remove_button.setAccessibleName(f"Remove {label_text}")
            can_remove = (
                self._is_name_editable(name)
                and self._is_advanced_name(name)
                and name in self._added_advanced
                and not locked
            )
            remove_button.setEnabled(can_remove)
            remove_button.setVisible(can_remove)
            if can_remove:
                remove_button.clicked.connect(
                    lambda _checked=False, param=name: self._remove_advanced(param)
                )
            member_layout.addWidget(remove_button)
            value_layout.addWidget(member, 1)

            if self._is_name_editable(name) and not locked and editor is not None:
                if first_in_row:
                    reset_button = QPushButton("Reset", self._table_widget)
                    reset_button.setAccessibleName(f"Reset {label_text}")
                    reset_button.setMaximumWidth(scaled_to_text(58))
                    reset_button.clicked.connect(
                        lambda _checked=False, param=name: self._reset_parameter(param)
                    )
                    self._table_layout.addWidget(reset_button, row_index, 2)
                    self._reset_buttons[name] = reset_button
                elif group_key is not None and group_key[0] in self._reset_buttons:
                    # One Reset puts the whole pair back.
                    reset_button = self._reset_buttons[group_key[0]]
                    reset_button.setAccessibleName(
                        f"{reset_button.accessibleName()} or {label_text}"
                    )

            self._rows[name] = _DialogRow(
                spec=spec,
                editor=editor,
                radio=radio,
                locked=locked,
                advanced=self._is_advanced_name(name),
                cells=(name_cell, value_cell),
                member=member,
            )

        for group_key in self._exclusive_groups:
            self._show_chosen(group_key)
        for button_group in self._exclusive_button_groups.values():
            keep_tab_on_chosen_option(button_group)
        self._place_workflow_rows(workflow_row_indexes)
        # The rows are made anew, after the dialog may already be open: their places
        # in the Tab order come from the layout (``set_screen_tab_order``).
        set_screen_tab_order(self)
        self._table_layout.setRowStretch(row_count, 1)
        self._apply_search_filter()
        self._refresh_add_button_state()
        if focused_here and QApplication.focusWidget() is not focused:
            # The rebuild removed the focused control, and Qt passed focus on along
            # the Tab order, which can reach the dialog's buttons. It goes back to
            # the dialog's first control instead, passed on as Tab passes it.
            self._first_control().setFocus(Qt.FocusReason.TabFocusReason)

    def _table_row_indexes(self, visible_names: list[str]) -> tuple[dict[str, int], list[int], int]:
        """Return the grid rows of the keywords and workflow rows, and the first free row."""

        below: dict[str, list[int]] = {}
        last: list[int] = []
        for position, workflow_row in enumerate(self._workflow_rows):
            if workflow_row.after in visible_names:
                below.setdefault(workflow_row.after, []).append(position)
            else:
                last.append(position)

        row_indexes: dict[str, int] = {}
        workflow_row_indexes = [0] * len(self._workflow_rows)
        next_index = 1
        for name in visible_names:
            # The two keywords of an either-or pair share one row.
            partner = next(
                (
                    member
                    for member in self._group_key_for_name(name) or ()
                    if member in row_indexes
                ),
                None,
            )
            if partner is not None:
                row_indexes[name] = row_indexes[partner]
            else:
                row_indexes[name] = next_index
                next_index += 1
            for position in below.get(name, ()):
                workflow_row_indexes[position] = next_index
                next_index += 1
        for position in last:
            workflow_row_indexes[position] = next_index
            next_index += 1
        return row_indexes, workflow_row_indexes, next_index

    def _place_workflow_rows(self, row_indexes: list[int]) -> None:
        for workflow_row, row_index in zip(self._workflow_rows, row_indexes, strict=True):
            self._table_layout.addWidget(workflow_row.label, row_index, 0)
            self._table_layout.addWidget(workflow_row.value, row_index, 1, 1, 2)

    def _show_help(self, spec: KeywordSpec) -> None:
        dialog = ParameterHelpDialog(spec, self)
        dialog.exec()

    def _default_editor_value(self, spec: KeywordSpec) -> object:
        if spec.default_value is not None:
            try:
                return normalize_gui_value(spec, spec.default_value)
            except (TypeError, ValueError):
                pass

        probe_editor = create_param_editor(spec, self, species_options=self._species_options)
        try:
            return probe_editor.value()
        finally:
            probe_editor.setParent(None)
            probe_editor.deleteLater()

    def _unselect_exclusive_group(self, group_key: tuple[str, ...]) -> None:
        """Clear selection on an unseeded exclusive group, restore defaults and disable editors."""

        self._exclusive_selection[group_key] = None
        for member in group_key:
            member_row = self._rows.get(member)
            if (
                member_row is not None
                and member_row.editor is not None
                and member in self._row_default_values
            ):
                previous = member_row.editor.blockSignals(True)
                try:
                    member_row.editor.set_value(self._row_default_values[member])
                except (TypeError, ValueError):
                    pass
                finally:
                    member_row.editor.blockSignals(previous)
            self._values.pop(member, None)

        button_group = self._exclusive_button_groups.get(group_key)
        if button_group is not None:
            button_group.setExclusive(False)
            try:
                for member in group_key:
                    member_row = self._rows.get(member)
                    if member_row is not None and member_row.radio is not None:
                        member_row.radio.setChecked(False)
            finally:
                button_group.setExclusive(True)

        for member in group_key:
            member_row = self._rows.get(member)
            if member_row is not None and member_row.editor is not None:
                member_row.editor.setEnabled(False)

    def _reset_editor_value(self, editor: ParamEditorBase) -> object:
        """Return the value Reset gives ``editor``, read back from it, leaving it as it was.

        The row's default when there is one (see ``defaults``), else the keyword's.
        """

        name = editor.spec.name
        if name not in self._reset_values:
            return self._default_editor_value(editor.spec)
        shown = editor.value()
        try:
            editor.set_value(self._reset_values[name])
            default = editor.value()
            editor.set_value(shown)
        except (TypeError, ValueError):
            return self._default_editor_value(editor.spec)
        return default

    def _default_member(self, group_key: tuple[str, ...]) -> str | None:
        """The keyword of an either-or pair that Reset chooses, or ``None`` for neither."""

        if self._default_choices is not None:
            return next((name for name in group_key if name in self._default_choices), None)
        return next(
            (
                name
                for name in group_key
                if name in self._reset_values or name in self._mixed_defaults
            ),
            None,
        )

    def _differs_from_default(self, name: str) -> bool:
        """Whether Reset would change ``name``'s row, a pair's choice included."""

        group_key = self._group_key_for_name(name)
        members = group_key or (name,)
        if any(self._is_untouched_mixed(member) for member in members):
            # The rows differ; after Reset each already holds its own default.
            return not self._reset_names.intersection(members) and not any(
                member in self._mixed_defaults for member in members
            )
        if group_key is not None:
            chosen = self._exclusive_selection.get(group_key)
            if chosen != self._default_member(group_key):
                return True
            if chosen is None:
                return False
            name = chosen
        if name in self._mixed_defaults:
            # One value set for rows whose defaults differ changes some of them.
            return name not in self._reset_names
        editor = self._rows[name].editor
        return editor is not None and editor.value() != self._row_default_values.get(name)

    def _refresh_reset_buttons(self) -> None:
        """Show each row's Reset only while Reset would change the row.

        A hidden Reset keeps its room while its row shows, so the rows never
        move as it comes and goes.
        """

        for name, button in self._reset_buttons.items():
            shown = self._row_shown(name)
            policy = button.sizePolicy()
            policy.setRetainSizeWhenHidden(shown)
            button.setSizePolicy(policy)
            button.setVisible(shown and self._differs_from_default(name))

    def _show_chosen(self, group_key: tuple[str, ...]) -> None:
        """Show the editor of a pair's chosen keyword, or of its first when neither is."""

        chosen = self._exclusive_selection.get(group_key) or group_key[0]
        for member in group_key:
            row = self._rows.get(member)
            if row is not None and row.member is not None:
                row.member.setVisible(member == chosen)

    def _reset_parameter(self, name: str) -> None:
        """Put ``name``'s row back to its default; a pair's goes back as a whole."""

        group_key = self._group_key_for_name(name)
        members = group_key or (name,)
        if any(
            self._rows.get(member) is None or self._rows[member].editor is None
            for member in members
        ):
            return
        chosen = name if group_key is None else self._default_member(group_key)

        if group_key is not None and chosen is None:
            # The default is neither of the pair, so Reset clears the choice.
            if self._is_untouched_mixed(name) or self._exclusive_selection.get(group_key):
                group_labels = ", ".join(
                    self._specs_by_name[member].label or member.upper() for member in group_key
                )
                if self._is_untouched_mixed(name):
                    title = "Reset mixed parameters"
                    text = "Reset these parameters for every selected row?"
                    detail = (
                        f"The selected rows hold different settings for {group_labels}. "
                        "Resetting clears row overrides for this group so workflow defaults apply."
                    )
                else:
                    title = "Reset parameter group"
                    text = "Reset these parameters to workflow defaults?"
                    detail = (
                        f"Resetting clears settings for {group_labels} and restores the "
                        "workflow default."
                    )
                if not workflow_table_utils.confirm_destructive(
                    self,
                    title,
                    text,
                    detail,
                    accept_label="Reset",
                    reject_label="Keep current values",
                ):
                    return
            self._unselect_exclusive_group(group_key)
            self._reset_names.update(group_key)
            self._mark_edited(name)
            self._show_chosen(group_key)
            self._refresh_reset_buttons()
            return

        assert chosen is not None
        row = self._rows[chosen]
        assert row.editor is not None
        if row.radio is not None:
            row.radio.setChecked(True)
        self._mark_edited(chosen)
        if chosen in self._mixed_defaults:
            # Each row goes back to its own default, so the rows differ again
            # and the editor shows what an untouched mixed parameter shows.
            shown = self._mixed_shown.get(chosen, self._default_editor_value(row.spec))
            try:
                row.editor.set_value(shown)
            except (TypeError, ValueError):
                pass
            self._values[chosen] = row.editor.value()
            self._mixed_names.add(chosen)
            row.editor.set_mixed(True)
            marker = self._mixed_markers.get(chosen)
            if marker is not None:
                marker.setToolTip(_OWN_DEFAULTS_TOOLTIP)
            self._refresh_mixed_markers()
        else:
            try:
                row.editor.set_value(self._row_default_values[chosen])
            except (TypeError, ValueError):
                return
            self._values[chosen] = row.editor.value()
        # Resetting is a deliberate choice of the default for every row, even
        # when the editor already showed it and so emitted no change. When the
        # chosen member has per-row defaults, include its exclusive partners
        # (e.g. a previously removed kpoints_list) so callers drop those
        # conflicting overrides instead of restoring them from untouched mixed.
        self._reset_names.update(members)
        if chosen in self._mixed_defaults:
            self._reset_names.update(self._exclusive_partners(chosen))
        self._refresh_reset_buttons()

    def _build_exclusive_groups(self, visible_names: list[str]) -> None:
        editable_names = [name for name in visible_names if not self._is_locked_name(name)]
        visible_set = set(editable_names)

        adjacency: dict[str, set[str]] = {name: set() for name in editable_names}
        for name in editable_names:
            spec = self._specs_by_name[name]
            if spec.exclusive_group:
                for candidate in editable_names:
                    if candidate == name:
                        continue
                    if self._specs_by_name[candidate].exclusive_group == spec.exclusive_group:
                        adjacency[name].add(candidate)
                        adjacency[candidate].add(name)
            for conflict in spec.mutually_exclusive_with:
                if conflict in visible_set and not self._is_locked_name(conflict):
                    adjacency[name].add(conflict)
                    adjacency[conflict].add(name)

        old_selection = self._exclusive_selection
        new_selection: dict[tuple[str, ...], str | None] = {}
        self._exclusive_groups = {}
        visited: set[str] = set()
        for name in editable_names:
            if name in visited:
                continue
            stack = [name]
            component: set[str] = set()
            while stack:
                current = stack.pop()
                if current in visited:
                    continue
                visited.add(current)
                component.add(current)
                stack.extend(adjacency[current] - visited)

            if len(component) <= 1:
                continue

            group_key = tuple(sorted(component, key=lambda item: self._order.get(item, 10_000)))
            self._exclusive_groups[group_key] = set(component)

            overlapping = [
                (old_key, old_sel)
                for old_key, old_sel in old_selection.items()
                if component & set(old_key)
            ]
            just_added = next(
                (member for member in group_key if member in self._just_added_advanced), None
            )
            preserved = next(
                (old_sel for _old_key, old_sel in overlapping if old_sel in component),
                None,
            )
            had_unselected = any(old_sel is None for _old_key, old_sel in overlapping)

            if preserved is not None:
                selected: str | None = preserved
            elif just_added is not None:
                selected = just_added
            elif had_unselected:
                selected = None
            elif (
                overlapping and self._defaults_given and self._preferred_exclusive not in group_key
            ):
                # Removing the active member of an exclusive group (such as
                # clicking Remove on kpoints_list) falls back to the group's
                # default rather than a pre-filled inactive sibling. When the
                # default itself varies across rows, leave the group unselected
                # so each row restores its own default on accept.
                default_member = self._default_member(group_key)
                if default_member is None or default_member in self._mixed_defaults:
                    selected = None
                else:
                    if default_member not in self._values and default_member in self._reset_values:
                        self._values[default_member] = self._reset_values[default_member]
                    selected = default_member
            else:
                selected = self._default_selection_for_group(group_key)

            new_selection[group_key] = selected

        self._exclusive_selection = new_selection

    def _default_selection_for_group(self, group_key: tuple[str, ...]) -> str | None:
        # Caller-provided hint takes priority. When members of a mutually
        # exclusive group are pre-filled for UX toggling convenience, the caller
        # uses preferred_exclusive to name the true active choice so that the
        # built-in preference order (kpoint_mp_grid over kpoint_mp_spacing)
        # does not override the user's actual selection — including when every
        # row uses that choice with different values (so it is in _mixed_names).
        hint = self._preferred_exclusive
        if (
            hint is not None
            and hint in group_key
            and (
                (
                    hint in self._values
                    and gui_value_is_active(self._specs_by_name[hint], self._values[hint])
                )
                or hint in self._mixed_names
            )
        ):
            return hint

        # When rows disagree on this group and no uniform active choice was
        # hinted above, leave the group unselected so pre-filled inactive toggle
        # seeds (e.g. a suggested grid or spacing) are not checked on open.
        if any(self._is_untouched_mixed(member) for member in group_key):
            return None

        for preferred in _PREFERRED_EXCLUSIVE_NAMES:
            if preferred not in group_key or preferred not in self._values:
                continue
            preferred_spec = self._specs_by_name[preferred]
            preferred_value = self._values[preferred]
            if gui_value_is_active(preferred_spec, preferred_value):
                return preferred

        for name in group_key:
            if name not in self._values:
                continue
            spec = self._specs_by_name[name]
            value = self._values[name]
            if gui_value_is_active(spec, value) and not self._is_default_value(spec, value):
                return name

        for name in group_key:
            if name in self._values and gui_value_is_active(
                self._specs_by_name[name], self._values[name]
            ):
                return name

        if self._seeded_from_values:
            for name in group_key:
                if name in self._just_added_advanced:
                    return name
            return None

        return group_key[0]

    @staticmethod
    def _is_default_value(spec: KeywordSpec, value: object) -> bool:
        return spec.default_value == value

    def _capture_editor_values(self) -> None:
        for name, row in self._rows.items():
            if row.editor is None or self._is_untouched_mixed(name):
                continue
            if self._in_inactive_exclusive_choice(name):
                continue
            self._values[name] = row.editor.value()

    def _on_row_edited(self, name: str) -> None:
        self._reset_names.discard(name)
        self._mark_edited(name)
        self._on_editor_changed()
        self._refresh_reset_buttons()

    def _on_editor_changed(self) -> None:
        self._capture_editor_values()

    def _on_exclusive_toggled(self, group_key: tuple[str, ...], name: str, checked: bool) -> None:
        if not checked:
            return

        self._exclusive_selection[group_key] = name
        self._reset_names.difference_update(group_key)
        # Choosing which member of the group is active is a choice for every row.
        self._mark_edited(name)
        for candidate in self._exclusive_groups.get(group_key, set()):
            row = self._rows.get(candidate)
            if row is None or row.editor is None:
                continue
            row.editor.setEnabled(candidate == name and self._is_name_editable(candidate))
        self._show_chosen(group_key)
        self._refresh_reset_buttons()

    def _available_advanced_specs(self) -> list[KeywordSpec]:
        shown = set(self._visible_names())
        specs: list[KeywordSpec] = []
        for name in sorted(self._specs_by_name, key=lambda item: self._order.get(item, 10_000)):
            if name in self._blocked_names or name in shown:
                continue
            if not self._is_name_editable(name):
                continue
            if not self._is_advanced_name(name):
                continue
            spec = self._specs_by_name[name]
            # Internal keywords stay valid in files but are never offered.
            if not spec.user_visible:
                continue
            specs.append(spec)
        return specs

    def _matches_search(self, spec: KeywordSpec, query: str) -> bool:
        haystacks = [
            spec.name,
            *(spec.aliases or ()),
            spec.label or "",
            spec.description or "",
            spec.category or "",
            keyword_category_label(spec.category),
        ]
        return any(query in candidate.lower() for candidate in haystacks if candidate)

    def _on_task_changed(self) -> None:
        if self._read_only:
            return
        if self._task_editor is None:
            return
        self._task = str(self._task_editor.value()).strip().upper()
        self._prune_incompatible_values()
        self._rebuild_rows()

    def _prune_incompatible_values(self) -> None:
        incompatible = {
            name
            for name, spec in self._specs_by_name.items()
            if not keyword_visible_for_task(spec, task=self._task)
        }
        if not incompatible:
            return
        for name in incompatible:
            self._values.pop(name, None)
            self._added_advanced.discard(name)

    def _open_add_advanced_dialog(self) -> None:
        if self._read_only:
            return
        available = self._available_advanced_specs()
        if not available:
            return

        dialog = _AdvancedSelectionDialog(available, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        selected = set(dialog.selected_names())
        if not selected:
            return

        self._added_advanced.update(selected)
        self._just_added_advanced = set(selected)
        try:
            self._rebuild_rows()
        finally:
            self._just_added_advanced.clear()

    def _remove_advanced(self, name: str) -> None:
        if self._read_only:
            return
        # Removing the row removes the parameter from every row being edited.
        self._mark_edited(name)
        self._added_advanced.discard(name)
        self._rebuild_rows()

    def _refresh_add_button_state(self) -> None:
        self._add_advanced_button.setEnabled(
            not self._read_only and bool(self._available_advanced_specs())
        )
