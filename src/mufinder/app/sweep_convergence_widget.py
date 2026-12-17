"""Sweep-keyed row tables for the cutoff and k-point convergence widgets.

A convergence sweep stages one CASTEP singlepoint per sweep point. The table
row is identified by its sweep value, typed into the key column: a cutoff
energy for the cutoff sweep, a Monkhorst-Pack grid for the k-point sweep. The
row is submitted, tracked and removed under that key.

:class:`SweepConvergenceWidget` owns everything the two sweeps share: the
simulation-cell picker, one tab per sweep with ``New Sweep…`` and the tab menu
(``Rename…``, ``Remove Sweep``; :class:`SweepNameDialog` asks for a name), the
table of each tab and its row scaffold (key, status, total
energy, max force, Configure and remove cells), the selection, the row menu
and delete shortcuts, row remove targeting, removal with its
confirmation, the parameter dialog, runtime-state refresh and the Examine
button, config validation and submission, and the form-state round trip.

A subclass declares its key codec, wording and persisted field names as class
attributes and implements three public hooks: :meth:`next_key` (the key a new
row starts from), :meth:`prompt_new_key` (what the Add button asks for) and
:meth:`generate_keys` (the range or spacing generator). Behaviour only one
sweep has is an override of a private base method with a default.

The generator only adds values that are not listed yet, and the rows are put
in order of sweep value (the codec's ``order``) after Add and after the
generator. Editing a row's value in place leaves the row where it is until then.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field as dataclass_field
from typing import Any
from uuid import UUID

from PySide6.QtCore import (
    QEvent,
    QItemSelection,
    QItemSelectionModel,
    QObject,
    QPoint,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import QContextMenuEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import shiboken6

from mufinder.app import workflow_table_utils
from mufinder.app.action_errors import guard_action, run_guarded_action
from mufinder.app.convergence_types import (
    ROWS_FROM_DEFINITION_FIELD,
    SWEEP_FORMS_FIELD,
    ConvergenceConfig,
    SweepKeyCodec,
    SweepPointRunState,
    SweepTab,
    group_sweep_overrides,
    shared_sweep_params,
)
from mufinder.app.eliding_label import ElidingComboBox
from mufinder.app.export_dialogs import JobFilesMenu
from mufinder.app.project_defaults_widget import ProjectDefaultsStrip
from mufinder.app.selection_snapshot import (
    focus_table_after_removal,
    SelectionSnapshotPushButton,
    SelectionSnapshotToolButton,
    resolve_target_keys,
    select_and_reveal_table_rows,
)
from mufinder.app.table_keyboard import cell_position
from mufinder.app.theme import (
    is_theme_change_event,
    status_brush,
    style_hint_text,
    style_section_subtitle,
    style_section_title,
    style_warning_text,
)
from mufinder.app.workflow_dialogs import (
    RowParameterRequest,
    included_rows_text,
    run_row_parameter_dialog,
)
from mufinder.app.workflow_parameters import (
    STRUCTURE_CONTROLLED_CELL_KEYWORDS,
    reorder_workflow_parameter_specs,
    sanitize_parameter_mapping,
    seed_xc_functional_default,
    workflow_default_params,
)
from mufinder.app.workflow_table_utils import (
    REMOVE_SELECTED_TEXT,
    JobTableTabs,
    JobTableWiring,
    bind_delete_shortcuts,
    blank_row_name,
    cancelled_jobs_text,
    confirm_row_removal,
    create_workflow_table,
    kept_jobs_text,
    name_row_control,
    reapply_status_column_colors,
    selected_table_rows,
    standard_row_actions,
    style_workflow_configure_button,
    workflow_row_is_locked,
    workflow_row_status_text,
    wire_job_table,
)
from mufinder.app.workflow_submission import ACTIVE_WORKFLOW_ROW_STATUSES
from mufinder.castep_io.gui_metadata import (
    get_gui_keyword_specs_for_files,
    infer_task,
    keyword_locked_in_workflow,
    validate_gui_values,
)
from mufinder.domain.text import plural
from mufinder.services.convergence_sweeps import (
    FIRST_SWEEP_NAME,
    next_sweep_name,
    sweep_name_problem,
)

_PROGRESSED_JOB_STATUSES = ACTIVE_WORKFLOW_ROW_STATUSES | {
    "stopped",
    "completed",
    "failed",
    "cancelled",
}
_EMPTY_STATUS = "not generated"
#: About how many characters of a sweep's name its tab shows before cutting it short.
_TAB_LABEL_CHARS = 24
#: About how many characters of a cell's name a simulation-cell choice shows.
_CELL_COMBO_CHARS = 32
#: Why the simulation-cell selector is disabled for a sweep that holds a job, one
#: sentence a line as the page's other long tooltips are.
_CELL_LOCKED_TOOLTIP = (
    "A sweep keeps its simulation cell once one of its rows has a job.\n"
    "Use 'New sweep…' for another cell."
)


class _SweepKeyItem(QTableWidgetItem):
    """The key cell of a sweep row, sorted by the sweep's order, not by its text.

    ``read`` turns the cell's text into its key and raises ``ValueError`` for
    an invalid value, which sorts after every valid one.

    ``owner`` is the value the cell held when it last changed, ``None`` when
    it did not parse. ``kept`` holds the parameters and added advanced
    keywords of a row whose value does not parse, until it parses again.
    ``holds`` is the value whose job the row showed when it was last
    refreshed, ``None`` while it showed none: of two rows with that value,
    this one keeps showing the job wherever it is in the table.
    """

    def __init__(self, codec: SweepKeyCodec[Any], read: Callable[[str], Any], text: str) -> None:
        super().__init__(text)
        self._codec = codec
        self._read = read
        self.owner: Any | None = None
        self.kept: tuple[dict[str, Any] | None, set[str] | None] = (None, None)
        self.holds: Any | None = None

    def _order(self) -> tuple[Any, ...]:
        try:
            return (0, self._codec.order(self._read(self.text().strip())))
        except ValueError:
            return (1,)

    def __lt__(self, other: QTableWidgetItem) -> bool:
        if not isinstance(other, _SweepKeyItem):
            return super().__lt__(other)
        return self._order() < other._order()


class GeneratorCountLabel(QLabel):
    """A generator dialog's line saying how many values it adds and how many are listed.

    ``noun`` is one value's singular and plural (``("cutoff", "cutoffs")``) and
    ``listed`` the values the table holds. :meth:`follow` recounts as the
    dialog's fields change. The line's text is also its accessible name, so a
    screen reader reads the count as it changes.

    The line always takes the same room: wide enough for any count on one
    line and two lines high, so a longer note wraps without the dialog
    changing size or anything being cut.
    """

    _LINES = 2

    def __init__(
        self,
        noun: tuple[str, str],
        listed: Iterable[Hashable] = (),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._singular, self._plural = noun
        self._listed = frozenset(listed)
        self._values: Callable[[], Iterable[Hashable]] = tuple
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        style_hint_text(self)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API naming.
        # Measured from the current font, so a theme or text-scale change holds.
        metrics = self.fontMetrics()
        margins = self.contentsMargins()
        widest = f"Adds nothing: 9999 {self._plural} are already listed."
        return QSize(
            metrics.horizontalAdvance(widest) + margins.left() + margins.right() + 2,
            self._LINES * metrics.lineSpacing() + margins.top() + margins.bottom(),
        )

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API naming.
        return self.sizeHint()

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API naming.
        # The height is fixed at two lines, whatever the text.
        return False

    def follow(self, fields: Iterable[QLineEdit], values: Callable[[], Iterable[Hashable]]) -> None:
        """Count ``values()`` now and whenever one of ``fields`` changes.

        ``values`` raises ``ValueError`` when the fields generate nothing; its
        message is shown instead of a count.
        """

        self._values = values
        for field in fields:
            field.textChanged.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        """Count the values the dialog's fields generate now."""

        try:
            values = tuple(self._values())
        except ValueError as exc:
            self.show_problem(str(exc))
            return
        self.show_values(values)

    def show_values(self, values: Iterable[Hashable]) -> None:
        """Say how many of ``values`` are new and how many are listed already."""

        distinct = tuple(dict.fromkeys(values))
        new = sum(1 for value in distinct if value not in self._listed)
        already = len(distinct) - new
        if not new:
            listed = plural(already, f"{self._singular} is", f"{self._plural} are")
            self._show(f"Adds nothing: {listed} already listed.")
        elif already:
            self._show(
                f"Adds {plural(new, self._singular, self._plural)}; "
                f"{plural(already, 'is', 'are')} already listed."
            )
        else:
            self._show(f"Adds {plural(new, self._singular, self._plural)}.")

    def show_problem(self, message: str) -> None:
        """Say why the dialog's values generate nothing."""

        self._show(message)

    def _show(self, text: str) -> None:
        self.setText(text)
        self.setAccessibleName(text)


class SweepNameDialog(QDialog):
    """Ask for a sweep's name, and for a new sweep its cell and whether to copy the sweep on show.

    ``taken`` are the names of the page's other sweeps. A name
    :func:`~mufinder.services.convergence_sweeps.sweep_name_problem` refuses is
    explained under the field and the dialog stays open. ``cells``, the page's
    simulation cells as ``(label, saved supercell id or None)``, adds a
    ``Simulation cell`` choice under the name, on ``cell`` to start with. With
    ``copy_from``, the name of the sweep on show, two choices follow: copy that
    sweep's values and row parameters (the default) or start empty.
    """

    def __init__(
        self,
        *,
        title: str,
        name: str,
        taken: Iterable[str],
        accept_text: str,
        copy_from: str | None = None,
        cells: Sequence[tuple[str, str | None]] = (),
        cell: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self._taken = tuple(taken)

        self._name = QLineEdit(name, self)
        self._name.setAccessibleName("Sweep name")
        self._name.selectAll()

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.addRow("Name", self._name)
        self._cell: QComboBox | None = None
        if cells:
            self._cell = ElidingComboBox(self)
            self._cell.setAccessibleName("Simulation cell")
            # As the page's selector: a long name is cut short, its tooltip whole.
            self._cell.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            self._cell.setMinimumContentsLength(_CELL_COMBO_CHARS)
            self._cell.currentTextChanged.connect(self._cell.setToolTip)
            for label, structure_id in cells:
                self._cell.addItem(label, structure_id)
                self._cell.setItemData(self._cell.count() - 1, label, Qt.ItemDataRole.ToolTipRole)
            chosen = next((index for index, (_label, data) in enumerate(cells) if data == cell), 0)
            self._cell.setCurrentIndex(chosen)
            self._cell.setToolTip(self._cell.currentText())
            form.addRow("Simulation cell", self._cell)
        layout.addLayout(form)

        self._copy: QRadioButton | None = None
        if copy_from is not None:
            self._copy = QRadioButton(f"Copy the values and row parameters of '{copy_from}'", self)
            empty = QRadioButton("Start empty", self)
            self._copy.setChecked(True)
            choices = QButtonGroup(self)
            choices.addButton(self._copy)
            choices.addButton(empty)
            layout.addWidget(self._copy)
            layout.addWidget(empty)
            note = QLabel("Results and jobs are never copied.", self)
            style_hint_text(note)
            layout.addWidget(note)

        self._problem = QLabel("", self)
        self._problem.setWordWrap(True)
        style_warning_text(self._problem)
        self._problem.hide()
        layout.addWidget(self._problem)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel, parent=self)
        self._accept_button = buttons.addButton(accept_text, QDialogButtonBox.ButtonRole.AcceptRole)
        self._accept_button.setDefault(True)
        layout.addWidget(buttons)
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)

    def name(self) -> str:
        """Return the name as typed, without surrounding spaces."""

        return self._name.text().strip()

    def copies(self) -> bool:
        """Return whether the new sweep copies the sweep on show."""

        return self._copy is not None and self._copy.isChecked()

    def cell(self) -> str | None:
        """Return the saved supercell id of the cell chosen, ``None`` for the unit cell or no choice."""

        if self._cell is None:
            return None
        data = self._cell.currentData()
        return str(data) if data else None

    def problem_text(self) -> str:
        """Return why the name was refused, or an empty string."""

        return self._problem.text() if not self._problem.isHidden() else ""

    def _accept_if_valid(self) -> None:
        problem = sweep_name_problem(self.name(), self._taken)
        if problem is None:
            self._problem.hide()
            self.accept()
            return
        self._problem.setText(problem)
        self._problem.setAccessibleName(problem)
        self._problem.show()
        self._name.setFocus()
        self._name.selectAll()


@dataclass(eq=False)
class _SweepTabState:
    """One tab of a sweep page: its sweep, its table and the table's rows' own state."""

    table: QTableWidget
    name: str
    sweep_id: UUID | None = None
    renamable: bool = True
    job_count: int = 0
    active_job_count: int = 0
    jobs_found_by_name: bool = False
    shared_job_count: int = 0
    parameter_values: dict[Hashable, dict[str, Any]] = dataclass_field(default_factory=dict)
    added_advanced: dict[Hashable, set[str]] = dataclass_field(default_factory=dict)
    runtime_states: dict[Hashable, SweepPointRunState] = dataclass_field(default_factory=dict)
    wiring: JobTableWiring | None = None


class SweepConvergenceWidget(QWidget):
    """Base for a convergence widget that stages one job per sweep value.

    Class attributes a subclass sets:

    - ``_CODEC``, the :class:`~mufinder.app.convergence_types.SweepKeyCodec`
      that parses, formats and normalises the row key;
    - ``_WORKFLOW_STAGE`` and ``_SWEEP_PARAMETER`` (the keyword the sweep
      varies, locked in the parameter dialog);
    - the persisted field names ``_KEYS_STATE_FIELD`` (the key list),
      ``_ROWS_STATE_FIELD`` (the configured rows) and ``_ROW_KEY_FIELD`` (the
      key inside one configured row) and
      ``_DEFAULT_RANGE_STATE`` (the generator dialog's remembered values, all
      floats);
    - ``_REMOVE_SIGNAL``, the name of the subclass's own removal signal;
    - the wording: ``_TITLE``, ``_SUBTITLE``, ``_SWEEP_GROUP_TITLE`` (also the tab bar's name), ``_TABLE_NOUN`` (a tab's table is named ``<sweep> <noun>``),
      ``_KEY_COLUMN_LABEL``, the button texts, the Examine tooltips, the row
      nouns (``_ROW_NOUN`` also names each row's Remove and Configure buttons
      for screen readers), the dialog subject (the parameter dialog is titled
      ``Configure <subject>`` or ``Inspect <subject>``, for one row or a
      selection) and intro, and the warning messages.

    Behaviour one sweep alone has is a private override: the cutoff sweep
    repairs task-only rows (``_is_legacy_default_row``) and restores legacy
    shared/override state (``_restore_legacy_parameters``).
    """

    configure_requested = Signal(object)
    submit_local_requested = Signal(object)
    submit_cluster_requested = Signal(object)
    cancel_requested = Signal(object)
    inspect_failed_requested = Signal(object)
    examine_requested = Signal()
    form_state_changed = Signal(dict)
    simulation_cell_create_requested = Signal()
    simulation_cell_selection_requested = Signal(object)
    simulation_cell_use_unit_cell_requested = Signal()
    #: The user showed another sweep's tab: its sweep id (``None`` before one is stored).
    sweep_shown = Signal(object)
    #: ``New Sweep…`` was accepted: the name, the new sweep's rows (empty, or
    #: copied) and its cell (a saved supercell id, ``None`` for the unit cell).
    new_sweep_requested = Signal(str, dict, object)
    #: ``Rename…`` was accepted for a stored sweep: its id and the new name.
    rename_sweep_requested = Signal(object, str)
    #: ``Remove Sweep`` was confirmed: the sweep id.
    remove_sweep_requested = Signal(object)

    _KEY_COLUMN = 0
    _STATUS_COLUMN = 1
    _TOTAL_ENERGY_COLUMN = 2
    _MAX_FORCE_COLUMN = 3
    _CONFIGURE_COLUMN = 4
    _REMOVE_COLUMN = 5
    _ROW_HEIGHT = 32
    _KEY_COLUMN_WIDTH = 132
    _CONFIGURE_COLUMN_MIN_WIDTH = 136
    _REMOVE_COLUMN_WIDTH = 34
    _SIMULATION_CELL_COMBO_CHARS = _CELL_COMBO_CHARS

    _CODEC: SweepKeyCodec[Any]
    _WORKFLOW_STAGE = ""
    _SWEEP_PARAMETER = ""
    _KEYS_STATE_FIELD = ""
    _ROWS_STATE_FIELD = ""
    _ROW_KEY_FIELD = ""
    _DEFAULT_RANGE_STATE: Mapping[str, object] = {}
    _REMOVE_SIGNAL = ""

    _TITLE = ""
    _SUBTITLE = ""
    _SWEEP_GROUP_TITLE = ""
    _TABLE_NOUN = ""
    _KEY_COLUMN_LABEL = ""
    _ADD_BUTTON_TEXT = ""
    _GENERATE_BUTTON_TEXT = ""
    _EXAMINE_BUTTON_TEXT = ""
    _EXAMINE_READY_TOOLTIP = ""
    _EXAMINE_WAITING_TOOLTIP = ""
    _LOCKED_KEY_TOOLTIP = ""
    #: The value cell's tooltip on a row whose job has not run to completion.
    _HELD_KEY_TOOLTIP = ""
    _REMOVE_ROW_TOOLTIP = ""
    _ROW_NOUN = ""
    _CONFIGURE_NOUN = "row"
    _REMOVAL_NOUN: tuple[str, str] = ("row", "rows")
    _DIALOG_SUBJECT = "parameters"
    _DIALOG_ROW_NOUN = "rows"
    _INVALID_PARAMETERS_PREFIX = "Row"
    _NO_SELECTION_MESSAGE = ("No rows selected", "Select one or more rows first.")
    _INVALID_KEYS_MESSAGE = ("Invalid sweep", "Sweep values are not valid.")
    _NO_KEYS_MESSAGE = ("No rows", "Add one or more rows first.")
    _DUPLICATE_KEYS_MESSAGE = ("Duplicate rows", "Sweep values must be unique.")
    _REPEATED_VALUE_MESSAGE = (
        "Repeated value",
        "Another row already holds this value. Change it before configuring this row.",
    )
    _INVALID_VALUE_MESSAGE = (
        "Invalid value",
        "This row's value is not valid. Change it before configuring this row.",
    )
    _NO_HIGHER_VALUE_MESSAGE = (
        "No higher value",
        "The next value would be above the highest a sweep accepts.",
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        #: Open Containing Folder / Export Inputs/Outputs… in the row menu.
        self.job_files_menu = JobFilesMenu()
        self._add_button = QPushButton(self._ADD_BUTTON_TEXT)
        self._generate_button = QPushButton(self._GENERATE_BUTTON_TEXT)
        self._batch_configure_button = QPushButton("Configure selected parameters…")
        self._batch_configure_button.setEnabled(False)
        self._remove_selected_button = QPushButton(REMOVE_SELECTED_TEXT)
        self._selection_count_label = QLabel("")
        style_hint_text(self._selection_count_label)
        self._examine_button = QPushButton(self._EXAMINE_BUTTON_TEXT)
        self._examine_button.setEnabled(False)
        # SelectionFeedback sets the run buttons' text ("Run All ..." / "Run
        # Selected ...") from the selection.
        self._run_local_button = QPushButton()
        self._run_cluster_button = QPushButton()
        self._new_sweep_button = QPushButton("New sweep…")
        self._new_sweep_button.setToolTip(
            "Add a sweep to this page, empty or with the values of the sweep on show."
        )
        self.project_defaults_strip = ProjectDefaultsStrip()

        self._range_state: dict[str, object] = dict(self._DEFAULT_RANGE_STATE)
        self._parameter_species_options: tuple[str, ...] = ()
        self._restoring_form_state = False
        # The key cells of the rows a removal in progress drops alongside its
        # keys (``_request_removals``), which go with them (``remove_keys``).
        self._rows_going_alongside: list[QTableWidgetItem | None] = []
        # Say what removing some rows, or a sweep, does beyond them and their
        # jobs (``set_removal_note_providers``).
        self._removal_note_provider: Callable[[Sequence[Any]], str] | None = None
        self._sweep_removal_note_provider: Callable[[UUID], str] | None = None
        self._updating_simulation_cell = False
        # What the selector last showed (``set_simulation_cell_options``).
        self._simulation_cell_shown: tuple[Any, ...] | None = None
        # One tab per sweep; there is always at least one.
        self._sweep_tabs = JobTableTabs(max_tab_chars=_TAB_LABEL_CHARS)
        self._sweep_tabs.setAccessibleName(self._SWEEP_GROUP_TITLE)
        self._sweep_tabs.tabBar().setAccessibleName(self._SWEEP_GROUP_TITLE)
        self._sweep_tabs.setCornerWidget(self._new_sweep_button, Qt.Corner.TopRightCorner)
        self._tab_states: list[_SweepTabState] = []
        # The tab the row code works on instead of the one on show, while set.
        self._working_tab: _SweepTabState | None = None
        self._updating_tabs = False

        self._simulation_cell_combo = ElidingComboBox()
        self._simulation_cell_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._simulation_cell_combo.setMinimumContentsLength(self._SIMULATION_CELL_COMBO_CHARS)
        self._simulation_cell_create_button = QPushButton("Manage supercells…")
        # Under the row, only while a saved supercell has fallen back to the unit cell.
        self._simulation_cell_warning = QLabel("")
        self._simulation_cell_warning.setWordWrap(True)
        style_warning_text(self._simulation_cell_warning)
        self._simulation_cell_warning.hide()

        specs = get_gui_keyword_specs_for_files(
            files=("param", "cell"),
            workflow_stage=self._WORKFLOW_STAGE,
            include_advanced=True,
        )
        self._specs = reorder_workflow_parameter_specs(
            [spec for spec in specs if spec.name not in {"task", "spin_polarised"}]
        )
        self._specs_by_name = {spec.name: spec for spec in self._specs}
        self._default_params = workflow_default_params(
            self._specs,
            workflow_stage=self._WORKFLOW_STAGE,
            locked_names=set(self._shared_locked_values()),
        )
        self._schema_xc_functional = self._default_params.get("xc_functional")

        self._build_layout()
        self._connect_signals()
        self._add_tab(FIRST_SWEEP_NAME, None)
        self._delete_shortcut, self._backspace_shortcut = bind_delete_shortcuts(
            self, self._remove_selected_or_current
        )

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        """Re-apply palette-derived status colours across every sweep tab."""

        super().changeEvent(event)
        if is_theme_change_event(event):
            self._reapply_sweep_status_colors()

    def _reapply_sweep_status_colors(self) -> None:
        """Colour every Status cell across all sweep tabs with the current palette."""

        tabs = getattr(self, "_tab_states", None)
        if not tabs:
            return
        for tab in tabs:
            reapply_status_column_colors(tab.table, self._STATUS_COLUMN)

    # -- Hooks -----------------------------------------------------------------

    def next_key(self, previous: Any | None) -> Any:
        """Return the key a new row starts from, given the highest listed key.

        A subclass may also read the table, to step past keys already listed.
        """

        raise NotImplementedError

    def prompt_new_key(self) -> Any | None:
        """Return the key the Add button adds, or ``None`` to add nothing.

        By default the next key after the highest listed key, without asking.
        """

        return self.next_key(self._highest_key())

    def generate_keys(self) -> tuple[Any, ...] | None:
        """Run the generator dialog; return the keys it generates.

        ``None`` adds nothing (the dialog was cancelled or generation failed).
        Of the keys returned, only those not listed yet are added. The dialog's
        values are remembered in ``_range_state`` either way.
        """

        raise NotImplementedError

    def _is_default_parameter_set(self, values: Mapping[str, Any]) -> bool:
        """Return whether sanitised ``values`` mean "this row uses the defaults"."""

        return values == self._default_params or self._is_legacy_default_row(values)

    def _is_legacy_default_row(self, values: Mapping[str, Any]) -> bool:
        """Return whether sanitised saved ``values`` are what an older build
        wrote for a row using the defaults. Default: no values are."""

        del values
        return False

    def _restore_legacy_parameters(self, state: Mapping[str, Any], keys: tuple[Any, ...]) -> None:
        """Restore rows from a state that has no ``_ROWS_STATE_FIELD`` but
        carries ``shared_params`` / ``overrides``. Default: nothing to restore."""

        del state, keys

    # -- Sweep tabs ----------------------------------------------------------------

    def _tab(self) -> _SweepTabState:
        """Return the tab the row code works on: the one on show, unless another is set."""

        if self._working_tab is not None:
            return self._working_tab
        return self._shown_tab()

    def _shown_tab(self) -> _SweepTabState:
        """Return the tab on show."""

        shown = self._sweep_tabs.active_table()
        for tab in self._tab_states:
            if tab.table is shown:
                return tab
        return self._tab_states[0]

    @contextmanager
    def _on_tab(self, tab: _SweepTabState) -> Iterator[None]:
        """Let the row code work on ``tab`` while it stays hidden."""

        previous = self._working_tab
        self._working_tab = tab
        try:
            yield
        finally:
            self._working_tab = previous

    @property
    def _table(self) -> QTableWidget:
        return self._tab().table

    @property
    def _parameter_values(self) -> dict[Hashable, dict[str, Any]]:
        return self._tab().parameter_values

    @_parameter_values.setter
    def _parameter_values(self, values: dict[Hashable, dict[str, Any]]) -> None:
        self._tab().parameter_values = values

    @property
    def _added_advanced(self) -> dict[Hashable, set[str]]:
        return self._tab().added_advanced

    @_added_advanced.setter
    def _added_advanced(self, values: dict[Hashable, set[str]]) -> None:
        self._tab().added_advanced = values

    @property
    def _runtime_states(self) -> dict[Hashable, SweepPointRunState]:
        return self._tab().runtime_states

    @_runtime_states.setter
    def _runtime_states(self, states: dict[Hashable, SweepPointRunState]) -> None:
        self._tab().runtime_states = states

    def shown_sweep_id(self) -> UUID | None:
        """Return the id of the sweep on show; ``None`` before the project stores one."""

        return self._shown_tab().sweep_id

    def shown_sweep_name(self) -> str:
        """Return the name of the sweep on show."""

        return self._shown_tab().name

    def sweep_tab_names(self) -> list[str]:
        """Return the name of every sweep's tab, in tab order."""

        return [tab.name for tab in self._tab_states]

    def shown_rows_state(self) -> dict[str, Any]:
        """Return the rows of the sweep on show, as a new sweep copying it starts with."""

        return self._rows_state(self._shown_tab())

    def _add_tab(self, name: str, sweep_id: UUID | None) -> _SweepTabState:
        table = self._create_table()
        tab = _SweepTabState(table=table, name=name, sweep_id=sweep_id)
        self._tab_states.append(tab)
        # The first tab added becomes the one on show; that is no choice of the user's.
        updating, self._updating_tabs = self._updating_tabs, True
        try:
            self._sweep_tabs.add_table(table, name)
        finally:
            self._updating_tabs = updating
        self._name_tab(tab)
        self._wire_tab(tab)
        # A table made after the page goes where it is drawn in the Tab order:
        # after the tab bar and the New Sweep button above it.
        QWidget.setTabOrder(self._sweep_tabs.tabBar(), self._new_sweep_button)
        QWidget.setTabOrder(self._new_sweep_button, table)
        return tab

    def _drop_tab(self, tab: _SweepTabState) -> None:
        if tab.wiring is not None:
            tab.wiring.unwire()
        index = self._sweep_tabs.indexOf(tab.table)
        if index >= 0:
            self._sweep_tabs.removeTab(index)
        self._tab_states.remove(tab)
        tab.table.deleteLater()

    def _name_tab(self, tab: _SweepTabState) -> None:
        index = self._sweep_tabs.indexOf(tab.table)
        if index >= 0:
            # A name is shown as typed: ``&`` would otherwise mark a mnemonic.
            self._sweep_tabs.setTabText(index, tab.name.replace("&", "&&"))
            # The tab may show the name cut short; its tooltip and accessible name
            # give it whole.
            self._sweep_tabs.setTabToolTip(
                index, f"{tab.name}\nRight-click to rename or remove the sweep."
            )
            self._sweep_tabs.tabBar().setAccessibleTabName(index, tab.name)
        tab.table.setAccessibleName(f"{tab.name} {self._TABLE_NOUN}")

    def set_sweeps(
        self,
        sweeps: Sequence[SweepTab],
        shown: UUID | None,
        *,
        states: Mapping[UUID, Mapping[str, Any]] | None = None,
        reset: bool = False,
    ) -> None:
        """Show one tab per sweep of ``sweeps``, in order, with ``shown``'s on show.

        A tab already on the page keeps its rows; a tab the page has no sweep
        for goes. The page's sweep with no stored id becomes the first listed
        sweep the page has no tab for, so the rows of a sweep the project just
        stored stay. Any other new tab takes its rows from ``states`` (empty
        without an entry). ``reset`` drops every tab first, as for another
        project. A change to the tabs is saved with the form state.
        """

        if not sweeps:
            sweeps = (SweepTab(sweep_id=None, name=FIRST_SWEEP_NAME),)
        states = states or {}
        before = (
            [(tab.sweep_id, tab.name) for tab in self._tab_states],
            self._shown_tab().sweep_id,
        )
        self._updating_tabs = True
        try:
            if reset:
                fresh = self._add_tab(sweeps[0].name, sweeps[0].sweep_id)
                for tab in [tab for tab in self._tab_states if tab is not fresh]:
                    self._drop_tab(tab)
            existing = {tab.sweep_id: tab for tab in self._tab_states}
            unstored = existing.pop(None, None)
            ordered: list[_SweepTabState] = []
            for sweep in sweeps:
                tab = existing.pop(sweep.sweep_id, None)
                if tab is None and unstored is not None:
                    tab, unstored = unstored, None
                    tab.sweep_id = sweep.sweep_id
                created = tab is None
                if tab is None:
                    tab = self._add_tab(sweep.name, sweep.sweep_id)
                tab.name = sweep.name
                tab.renamable = sweep.renamable
                tab.job_count = sweep.job_count
                tab.active_job_count = sweep.active_job_count
                tab.jobs_found_by_name = sweep.jobs_found_by_name
                tab.shared_job_count = sweep.shared_job_count
                self._name_tab(tab)
                if sweep.sweep_id is not None and (created or reset) and sweep.sweep_id in states:
                    self._restore_tab_rows(tab, states[sweep.sweep_id])
                ordered.append(tab)
            for tab in [*existing.values(), *([unstored] if unstored is not None else [])]:
                self._drop_tab(tab)
            bar = self._sweep_tabs.tabBar()
            for index, tab in enumerate(ordered):
                current = self._sweep_tabs.indexOf(tab.table)
                if current != index:
                    bar.moveTab(current, index)
            self._tab_states = ordered
            target = next((tab for tab in ordered if tab.sweep_id == shown), ordered[0])
            self._sweep_tabs.setCurrentWidget(target.table)
        finally:
            self._updating_tabs = False
        self._refresh_shown_tab()
        after = (
            [(tab.sweep_id, tab.name) for tab in self._tab_states],
            self._shown_tab().sweep_id,
        )
        if after != before or (states and not reset):
            self._emit_state()

    def _on_tab_changed(self, _index: int) -> None:
        if self._updating_tabs:
            return
        self._refresh_shown_tab()
        self.sweep_shown.emit(self._shown_tab().sweep_id)
        self._emit_state()

    def _refresh_shown_tab(self) -> None:
        """Make the shared controls follow the table on show."""

        for tab in self._tab_states:
            if tab.wiring is not None:
                tab.wiring.feedback.refresh()
        self._refresh_batch_button_state()
        self._refresh_examine_button_state()

    def sweep_tab_menu(self, index: int) -> QMenu:
        """Return the menu of the tab at ``index``: ``Rename…`` and ``Remove Sweep``."""

        tab = self._tab_states[index] if 0 <= index < len(self._tab_states) else self._shown_tab()
        menu = QMenu(tab.name, self)
        menu.setToolTipsVisible(True)
        rename = menu.addAction("Rename…")
        rename.setEnabled(tab.renamable)
        if not tab.renamable:
            rename.setToolTip(
                "A sweep keeps its name once one of its rows has a job, as its jobs are named after it."
            )
        rename.triggered.connect(
            guard_action(
                "renaming a sweep", lambda _checked=False: self._rename_tab(tab), parent=self
            )
        )
        remove = menu.addAction("Remove sweep")
        last = len(self._tab_states) <= 1
        remove.setEnabled(not last)
        if last:
            remove.setToolTip(
                "The last sweep on a page cannot be removed. Remove its rows to empty it."
            )
        remove.triggered.connect(
            guard_action(
                "removing a sweep", lambda _checked=False: self._remove_tab(tab), parent=self
            )
        )
        return menu

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API.
        bar = self._sweep_tabs.tabBar()
        if watched is bar and event.type() == QEvent.Type.ContextMenu:
            assert isinstance(event, QContextMenuEvent)
            index = (
                bar.currentIndex()
                if event.reason() == QContextMenuEvent.Reason.Keyboard
                else bar.tabAt(event.pos())
            )
            if index < 0:
                index = bar.currentIndex()
            self._exec_tab_menu(self.sweep_tab_menu(index), event.globalPos())
            return True
        return super().eventFilter(watched, event)

    def _exec_tab_menu(self, menu: QMenu, position: QPoint) -> None:
        menu.exec(position)
        menu.deleteLater()

    def _rename_tab(self, tab: _SweepTabState) -> None:
        if tab not in self._tab_states or not tab.renamable:
            return
        dialog = SweepNameDialog(
            title="Rename sweep",
            name=tab.name,
            taken=[other.name for other in self._tab_states if other is not tab],
            accept_text="Rename",
            parent=self,
        )
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        name = dialog.name()
        dialog.deleteLater()
        if not accepted or name == tab.name or tab not in self._tab_states:
            return
        if tab.sweep_id is None:
            # The project stores no sweep yet: the name is kept with the form state.
            tab.name = name
            self._name_tab(tab)
            self._refresh_all_rows()
            self._emit_state()
            return
        self.rename_sweep_requested.emit(tab.sweep_id, name)

    def _remove_tab(self, tab: _SweepTabState) -> None:
        if tab not in self._tab_states or len(self._tab_states) <= 1:
            return
        if not tab.job_count:
            held = "It holds no jobs."
        elif tab.jobs_found_by_name:
            # A sweep written before job mappings: its jobs are found by name and stay.
            kept = plural(tab.job_count, "job stays", "jobs stay")
            held = f"Its {kept} in the project, on the Job Dashboard."
        else:
            held = f"It holds {plural(tab.job_count, 'job')}."
            if kept := kept_jobs_text(for_another_sweep_count=tab.shared_job_count):
                held += f" {kept}"
        cancelled = f" {cancelled_jobs_text(tab.active_job_count)}" if tab.active_job_count else ""
        provider = self._sweep_removal_note_provider
        note = provider(tab.sweep_id) if provider is not None and tab.sweep_id is not None else ""
        unretrieved = f" {note}" if note else ""
        if not workflow_table_utils.confirm_destructive(
            self,
            "Remove sweep",
            f"Remove sweep '{tab.name}'?",
            held + cancelled + unretrieved,
            "Remove sweep",
        ):
            return
        if tab.sweep_id is not None and tab in self._tab_states:
            self.remove_sweep_requested.emit(tab.sweep_id)

    def _on_new_sweep_clicked(self) -> None:
        names = self.sweep_tab_names()
        shown = self._shown_tab()
        combo = self._simulation_cell_combo
        # The page's cells, on the cell of the sweep on show to start with.
        cells = [
            (combo.itemText(index), combo.itemData(index) or None) for index in range(combo.count())
        ]
        dialog = SweepNameDialog(
            title="New sweep",
            name=next_sweep_name(names),
            taken=names,
            accept_text="Add sweep",
            copy_from=shown.name,
            cells=cells,
            cell=combo.currentData() or None,
            parent=self,
        )
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        name, copies, cell = dialog.name(), dialog.copies(), dialog.cell()
        dialog.deleteLater()
        if not accepted:
            return
        self.new_sweep_requested.emit(name, self._rows_state(shown) if copies else {}, cell)

    # -- Layout and wiring -------------------------------------------------------

    def _create_table(self) -> QTableWidget:
        table = create_workflow_table(
            (
                self._KEY_COLUMN_LABEL,
                "Status",
                "Total Energy (eV)",
                "Max |Force| (eV/Ang)",
                "Parameters",
                "",
            ),
            accessible_name=self._TABLE_NOUN,
        )
        # Per-widget settings the shared helper does not cover (or that this
        # editable table overrides): extended multi-select, in-place editing,
        # a fixed row height, per-column resize modes, and a non-stretching
        # last (Remove) column.
        table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
            | QAbstractItemView.EditTrigger.SelectedClicked
        )
        table.verticalHeader().setDefaultSectionSize(self._ROW_HEIGHT)
        header = table.horizontalHeader()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(self._KEY_COLUMN, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(self._STATUS_COLUMN, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(self._TOTAL_ENERGY_COLUMN, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(self._MAX_FORCE_COLUMN, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(self._CONFIGURE_COLUMN, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(self._REMOVE_COLUMN, QHeaderView.ResizeMode.Fixed)
        table.setColumnWidth(self._KEY_COLUMN, self._KEY_COLUMN_WIDTH)
        table.setColumnWidth(self._CONFIGURE_COLUMN, self._CONFIGURE_COLUMN_MIN_WIDTH)
        table.setColumnWidth(self._REMOVE_COLUMN, self._REMOVE_COLUMN_WIDTH)
        return table

    def _build_layout(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(10)
        title_column = QVBoxLayout()
        title_column.setContentsMargins(0, 0, 0, 0)
        title_column.setSpacing(3)
        title = QLabel(self._TITLE)
        style_section_title(title)
        title_column.addWidget(title)
        subtitle = QLabel(self._SUBTITLE)
        style_section_subtitle(subtitle)
        subtitle.setWordWrap(True)
        title_column.addWidget(subtitle)
        header_row.addLayout(title_column, 1)
        header_row.addWidget(self.project_defaults_strip, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(header_row)

        simulation_row = QHBoxLayout()
        simulation_row.setSpacing(8)
        simulation_cell_label = QLabel("Simulation cell")
        simulation_cell_label.setBuddy(self._simulation_cell_combo)
        simulation_row.addWidget(simulation_cell_label)
        simulation_row.addWidget(self._simulation_cell_combo)
        simulation_row.addWidget(self._simulation_cell_create_button)
        simulation_row.addStretch(1)
        layout.addLayout(simulation_row)
        layout.addWidget(self._simulation_cell_warning)

        sweep_group = QGroupBox(self._SWEEP_GROUP_TITLE)
        sweep_layout = QVBoxLayout(sweep_group)
        sweep_layout.setContentsMargins(10, 8, 10, 8)
        sweep_layout.setSpacing(6)
        sweep_layout.addWidget(self._sweep_tabs)

        controls_row = QHBoxLayout()
        controls_row.setSpacing(6)
        controls_row.addWidget(self._add_button)
        controls_row.addWidget(self._generate_button)
        controls_row.addStretch(1)
        controls_row.addWidget(self._selection_count_label)
        controls_row.addWidget(self._remove_selected_button)
        controls_row.addWidget(self._batch_configure_button)
        controls_row.addWidget(self._examine_button)
        sweep_layout.addLayout(controls_row)
        layout.addWidget(sweep_group, 1)

        run_group = QGroupBox("Run Jobs")
        run_layout = QVBoxLayout(run_group)
        run_layout.setContentsMargins(10, 8, 10, 8)
        run_layout.setSpacing(6)
        run_row = QHBoxLayout()
        run_row.setSpacing(8)
        run_row.addStretch(1)
        run_row.addWidget(self._run_local_button)
        run_row.addWidget(self._run_cluster_button)
        run_layout.addLayout(run_row)
        layout.addWidget(run_group)

    def _connect_signals(self) -> None:
        self._add_button.clicked.connect(
            guard_action("adding a sweep row", self._on_add_clicked, parent=self)
        )
        self._generate_button.clicked.connect(
            guard_action("generating sweep values", self._open_generator_dialog, parent=self)
        )
        self._batch_configure_button.clicked.connect(
            guard_action("configuring selected rows", self._configure_selected, parent=self)
        )
        self._remove_selected_button.clicked.connect(
            guard_action("removing rows", self._remove_selected_or_current, parent=self)
        )
        self._new_sweep_button.clicked.connect(
            guard_action("adding a sweep", self._on_new_sweep_clicked, parent=self)
        )
        self._sweep_tabs.currentChanged.connect(self._on_tab_changed)
        tab_bar = self._sweep_tabs.tabBar()
        # The menu is opened from the context-menu event, which says whether the
        # keyboard asked for it: then it is the current tab's.
        tab_bar.installEventFilter(self)

        self._examine_button.clicked.connect(
            guard_action(
                "opening the convergence examiner", self.examine_requested.emit, parent=self
            )
        )
        self._run_local_button.clicked.connect(
            guard_action("running local jobs", self._run_local_selected, parent=self)
        )
        self._run_cluster_button.clicked.connect(
            guard_action("running cluster jobs", self._run_cluster_selected, parent=self)
        )

        self._simulation_cell_combo.currentIndexChanged.connect(
            self._on_simulation_cell_combo_changed
        )
        self._simulation_cell_combo.activated.connect(self._on_simulation_cell_combo_activated)
        self._simulation_cell_create_button.clicked.connect(
            self.simulation_cell_create_requested.emit
        )

    def _wire_tab(self, tab: _SweepTabState) -> None:
        """Give ``tab``'s table its row menu and let it drive the shared controls while on show."""

        table = tab.table
        table.itemChanged.connect(
            lambda item, bound=tab: self._on_table_changed(item) if bound is self._tab() else None
        )
        table.setToolTip(
            "Right-click selected rows to run, cancel, inspect, configure, or remove them."
        )
        # A right-click makes the rows under it the selection, so the menu's
        # run/configure/remove entries reuse the selection-based handlers.
        core_actions = standard_row_actions(
            status_for_row=self._row_status,
            run_local=lambda _rows: self._run_local_selected(),
            run_cluster=lambda _rows: self._run_cluster_selected(),
            cancel=lambda rows: self.cancel_requested.emit(self._keys_at_rows(rows)),
            inspect=lambda rows: self.inspect_failed_requested.emit(self._keys_at_rows(rows)),
            configure=lambda _rows: self._configure_selected(),
            remove=lambda _rows: self._remove_selected_or_current(),
            confirm_parent=self,
            run_blocked_reason=self._run_blocked_reason,
        )

        def on_this_tab(judge: Callable[[Any], Any]) -> Callable[[Any], Any]:
            # The run buttons judge this table's rows even while row code is
            # working on another tab.
            def judged(arg: Any) -> Any:
                with self._on_tab(tab):
                    return judge(arg)

            return judged

        tab.wiring = wire_job_table(
            table,
            key_for_row=lambda row: self._key_at_row(row, strict=False),
            actions=(*core_actions, *self.job_files_menu.row_actions(self)),
            count_label=self._selection_count_label,
            run_local_button=self._run_local_button,
            run_cluster_button=self._run_cluster_button,
            selection_buttons=(self._remove_selected_button,),
            on_selection_changed=lambda bound=tab: (
                self._refresh_batch_button_state() if bound is self._tab() else None
            ),
            status_for_row=on_this_tab(self._row_status),
            run_blocked_reason=on_this_tab(self._run_blocked_reason),
            is_active=lambda: self._sweep_tabs.on_show(table),
            selection_changed_first=True,
        )

    # -- Project state pushed in -------------------------------------------------

    def set_xc_functional_default(self, xc_functional: str | None) -> None:
        """Use the project default XC functional for rows without their own value."""

        seed_xc_functional_default(
            self._default_params,
            xc_functional,
            schema_default=self._schema_xc_functional,
        )

    def set_simulation_cell_options(
        self,
        *,
        summary: str,
        assets: list[dict[str, str]],
        selected_structure_id: str | None,
        enabled: bool,
        fallback_warning: str = "",
        locked: bool = False,
    ) -> None:
        """Show the cell choices, the cell on show and whether it can change.

        ``enabled`` is false without a host structure: then the selector and
        ``Manage Supercells…`` are both disabled. ``locked`` disables the
        selector alone, for a sweep that keeps its cell; its tooltip says why.
        """

        shown = (
            summary,
            [dict(asset) for asset in assets],
            selected_structure_id,
            enabled,
            fallback_warning,
            locked,
        )
        if shown == self._simulation_cell_shown and (
            self._simulation_cell_combo.currentData() or None
        ) == (selected_structure_id or None):
            # Unchanged: rebuilding the list would close it under the user.
            return
        self._simulation_cell_shown = shown
        self._simulation_cell_warning.setText(fallback_warning)
        self._simulation_cell_warning.setVisible(bool(fallback_warning))
        self._updating_simulation_cell = True
        try:
            # The combo shows the cell; the tooltip keeps what the choice cannot
            # say: a long cell's full name, or why it is disabled.
            self._simulation_cell_combo.setToolTip(
                f"{summary.rstrip('.')}.\n{_CELL_LOCKED_TOOLTIP}" if locked and enabled else summary
            )
            self._simulation_cell_combo.clear()
            self._simulation_cell_combo.addItem("Single unit cell", None)
            for asset in assets:
                label = str(asset.get("label", "")).strip() or "Saved supercell"
                structure_id = str(asset.get("structure_id", "")).strip()
                self._simulation_cell_combo.addItem(label, structure_id)
                self._simulation_cell_combo.setItemData(
                    self._simulation_cell_combo.count() - 1, label, Qt.ItemDataRole.ToolTipRole
                )

            selected_index = 0
            if selected_structure_id:
                matched = self._simulation_cell_combo.findData(str(selected_structure_id))
                if matched >= 0:
                    selected_index = matched
            self._simulation_cell_combo.setCurrentIndex(selected_index)

            self._simulation_cell_combo.setEnabled(enabled and not locked)
            self._simulation_cell_create_button.setEnabled(enabled)
        finally:
            self._updating_simulation_cell = False

    def set_parameter_species_options(self, species_options: Sequence[str]) -> None:
        self._parameter_species_options = tuple(
            dict.fromkeys(option for item in species_options if (option := str(item).strip()))
        )

    def set_removal_note_providers(
        self,
        rows: Callable[[Sequence[Any]], str] | None,
        sweep: Callable[[UUID], str] | None,
    ) -> None:
        """End each removal's confirmation with what the controller says, asked as it opens.

        ``rows(keys)`` for a row removal, ``keys`` the stored values of the
        rows being removed as the removal signal carries them (the
        controller's ``removal_note``); ``sweep(sweep_id)`` for Remove sweep
        (its ``sweep_removal_note``).
        """

        self._removal_note_provider = rows
        self._sweep_removal_note_provider = sweep

    def set_runtime_states(self, states: Mapping[Any, SweepPointRunState]) -> None:
        """Update the rows of the tab on show from project job state: status, energy and force."""

        shown = self._shown_tab()
        shown.runtime_states = {
            key: value
            for raw, value in states.items()
            if (key := self._CODEC.coerce(raw)) is not None
        }
        with self._on_tab(shown):
            self._refresh_all_rows()
        self._refresh_examine_button_state()

    def _on_simulation_cell_combo_changed(self, index: int) -> None:
        if self._updating_simulation_cell:
            return
        data = self._simulation_cell_combo.itemData(index)
        if not data:
            self.simulation_cell_use_unit_cell_requested.emit()
            return
        self.simulation_cell_selection_requested.emit(str(data))

    def _on_simulation_cell_combo_activated(self, index: int) -> None:
        # After a fallback the combo already reads "Single unit cell", so choosing
        # it changes no index; it still accepts the unit cell and clears the warning.
        if self._simulation_cell_warning.isHidden():
            return
        if not self._simulation_cell_combo.itemData(index):
            self.simulation_cell_use_unit_cell_requested.emit()

    def _shared_locked_values(self) -> dict[str, str]:
        locked: dict[str, str] = {}
        for spec in self._specs:
            if keyword_locked_in_workflow(spec, workflow_stage=self._WORKFLOW_STAGE):
                locked[spec.name] = "Variable (set by workflow)"
        if self._SWEEP_PARAMETER in {spec.name for spec in self._specs}:
            locked[self._SWEEP_PARAMETER] = "Variable (set by sweep)"
        return locked

    # -- Rows and keys -----------------------------------------------------------

    def _read_key(self, text: str) -> Any:
        """Return the key ``text`` spells; ``ValueError`` when it is not a valid value.

        A value outside the codec's range is invalid, like text, unless its row
        is locked by a job (queued, running or completed): that row keeps its
        job and is never run again.
        """

        key = self._CODEC.parse(text)
        if not self._CODEC.in_range(key):
            runtime = self._runtime_states.get(key)
            if (
                runtime is None
                or runtime.job_id is None
                or not workflow_row_is_locked(runtime.status.strip().lower())
            ):
                raise ValueError(f"{text} is outside the range a sweep accepts.")
        return key

    def _stored_key_at_row(self, row: int) -> Any | None:
        """The row's value if it parses, out of range or not; ``None`` otherwise."""

        item = self._table.item(row, self._KEY_COLUMN)
        if item is None:
            return None
        try:
            return self._CODEC.parse(item.text().strip())
        except ValueError:
            return None

    def _key_at_row(self, row: int, *, strict: bool) -> Any | None:
        item = self._table.item(row, self._KEY_COLUMN)
        if item is None:
            return None
        text = item.text().strip()
        if not text:
            return None
        try:
            return self._read_key(text)
        except ValueError:
            if strict:
                raise
            return None

    def _stored_keys(self) -> tuple[Any, ...]:
        """Every row's value that parses, out-of-range ones included, for the saved state.

        An out-of-range value is kept, so a row saved with one reopens as it was.
        """

        keys = (self._stored_key_at_row(row) for row in range(self._table.rowCount()))
        return tuple(key for key in keys if key is not None)

    def _highest_key(self) -> Any | None:
        """Return the highest listed key in the sweep's order, or ``None``."""

        keys = self._collect_keys(strict=False)
        return max(keys, key=self._CODEC.order) if keys else None

    def _collect_keys(self, *, strict: bool = True) -> tuple[Any, ...]:
        values: list[Any] = []
        for row in range(self._table.rowCount()):
            value = self._key_at_row(row, strict=strict)
            if value is not None:
                values.append(value)
        return tuple(values)

    def _keys_at_rows(self, rows: Sequence[int]) -> list[Any]:
        return [key for row in rows if (key := self._key_at_row(row, strict=False)) is not None]

    def _rows_for_keys(self, keys: Sequence[Any]) -> tuple[int, ...]:
        return tuple(
            row
            for row in range(self._table.rowCount())
            if self._key_at_row(row, strict=False) in keys
        )

    def select_rows_for_keys(self, keys: Sequence[Any]) -> bool:
        """Select the rows with ``keys``, bringing them into view; False when there are none."""

        return select_and_reveal_table_rows(self._table, self._rows_for_keys(keys))

    def _selected_rows(self) -> tuple[int, ...]:
        return selected_table_rows(self._table)

    def _selected_keys(self) -> tuple[Any, ...]:
        return tuple(self._keys_at_rows(self._selected_rows()))

    def _selected_or_all_keys(self) -> tuple[Any, ...]:
        """Return the keys the run buttons act on: the selection, else every row.

        The buttons read "Run Selected ..." or "Run All ..." to match, so what
        they run is always stated on the button. A selection of rows with no
        valid value gives no keys, never every row's.
        """

        if self._selected_rows():
            return self._selected_keys()
        return self._collect_keys(strict=False)

    def _row_status(self, row: int) -> str:
        return workflow_row_status_text(self._table, row, self._STATUS_COLUMN)

    def _value_rows(self) -> dict[Any, int]:
        """The row of each value as typed (out of range or not) that shows the value's job.

        The row that showed the job when the rows were last refreshed keeps it,
        wherever it is in the table (``holds``): a row edited to a value another
        row holds is a repeat even above that row, so a job never moves to it.
        Otherwise the first row with the value.
        """

        rows: dict[Any, int] = {}
        for row in range(self._table.rowCount()):
            typed = self._stored_key_at_row(row)
            if typed is None:
                continue
            item = self._table.item(row, self._KEY_COLUMN)
            holds = isinstance(item, _SweepKeyItem) and item.holds == typed
            if typed not in rows:
                rows[typed] = row
            elif holds:
                first = self._table.item(rows[typed], self._KEY_COLUMN)
                if not (isinstance(first, _SweepKeyItem) and first.holds == typed):
                    rows[typed] = row
        return rows

    def _repeat_rows(self) -> frozenset[int]:
        """The rows whose value another row holds; that row shows the job (:meth:`_value_rows`)."""

        owners = self._value_rows()
        return frozenset(
            row
            for row in range(self._table.rowCount())
            if self._key_at_row(row, strict=False) is not None
            and owners.get(self._stored_key_at_row(row)) != row
        )

    def _run_blocked_reason(self, rows: Sequence[int]) -> str:
        """Why none of ``rows`` can run: each is invalid or a repeat; empty when one can.

        The reasons are those the run buttons give for the whole list.
        """

        repeats = self._repeat_rows()
        invalid = [row for row in rows if self._key_at_row(row, strict=False) is None]
        repeated = [row for row in rows if row in repeats]
        if not rows or len(invalid) + len(repeated) < len(rows):
            return ""
        reasons = []
        if invalid:
            reasons.append(self._INVALID_KEYS_MESSAGE[1])
        if repeated:
            reasons.append(self._DUPLICATE_KEYS_MESSAGE[1])
        return " ".join(reasons)

    def _runtime_status_at_row(self, row: int, repeats: frozenset[int]) -> str:
        """The status of the job behind ``row``; empty for one of ``repeats``, which has none."""

        # By the value as typed, so an invalid row's own job still counts.
        key = self._stored_key_at_row(row)
        if key is None or row in repeats:
            return ""
        runtime = self._runtime_states.get(key)
        return (runtime.status if runtime is not None else "").strip().lower()

    def _make_item(self, text: str, *, editable: bool) -> QTableWidgetItem:
        item = QTableWidgetItem(text)
        flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if editable:
            flags |= Qt.ItemFlag.ItemIsEditable
        item.setFlags(flags)
        return item

    def _insert_row(self, key: Any) -> None:
        row = self._table.rowCount()
        self._table.insertRow(row)
        key_item = _SweepKeyItem(self._CODEC, self._read_key, self._CODEC.format(key))
        key_item.setFlags(
            Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEditable
        )
        self._table.setItem(row, self._KEY_COLUMN, key_item)
        key_item.owner = self._stored_key_at_row(row)
        self._table.setItem(
            row, self._STATUS_COLUMN, self._make_item(_EMPTY_STATUS, editable=False)
        )
        self._table.setItem(row, self._TOTAL_ENERGY_COLUMN, self._make_item("", editable=False))
        self._table.setItem(row, self._MAX_FORCE_COLUMN, self._make_item("", editable=False))

        # The buttons find their row when clicked, so they act on the row they
        # sit in whatever its value has been edited to since.
        configure_button = SelectionSnapshotPushButton(self._table)
        configure_button.propagates_to_selection = False
        self._style_configure_button(configure_button)
        configure_button.clicked.connect(
            lambda _checked=False, btn=configure_button: run_guarded_action(
                "configuring row parameters", self._configure_button_clicked, btn, parent=self
            )
        )
        self._table.setCellWidget(row, self._CONFIGURE_COLUMN, configure_button)

        remove_button = SelectionSnapshotToolButton(self._table)
        remove_button.setText("x")
        remove_button.setAutoRaise(True)
        remove_button.setToolTip(self._REMOVE_ROW_TOOLTIP)
        remove_button.clicked.connect(
            lambda _checked=False, btn=remove_button: run_guarded_action(
                "removing rows", self._remove_button_clicked, btn, parent=self
            )
        )
        self._table.setCellWidget(row, self._REMOVE_COLUMN, remove_button)
        # Every caller refreshes all rows next, which settles a repeated value.
        self._refresh_row(row, first=True)

    def _style_configure_button(self, button: QPushButton) -> None:
        metrics = button.fontMetrics()
        label_width = max(
            metrics.horizontalAdvance("Configure…"),
            metrics.horizontalAdvance("Configured…"),
        )
        button.setSizePolicy(QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.Fixed)
        button.setMinimumWidth(max(self._CONFIGURE_COLUMN_MIN_WIDTH, label_width + 24))
        button.setMinimumHeight(max(24, metrics.height() + 10))

    def _set_keys(self, keys: tuple[Any, ...]) -> None:
        self._table.blockSignals(True)
        self._table.setRowCount(0)
        for key in keys:
            self._insert_row(key)
        self._table.blockSignals(False)
        self._prune_configs()
        self._refresh_all_rows()
        self._refresh_batch_button_state()

    def _add_row(self, key: Any | None = None) -> None:
        """Add a row for ``key``, or for :meth:`next_key` after the highest key."""

        target = self.next_key(self._highest_key()) if key is None else self._CODEC.normalize(key)
        self._add_rows((target,))

    def _add_rows(self, keys: Sequence[Any]) -> None:
        """Add a row for each of ``keys``, put every row in order and show the first added."""

        self._table.blockSignals(True)
        start = self._table.rowCount()
        for key in keys:
            self._insert_row(key)
        added = [self._table.item(row, self._KEY_COLUMN) for row in range(start, start + len(keys))]
        self._sort_rows()
        self._table.blockSignals(False)
        self._refresh_all_rows()
        self._refresh_batch_button_state()
        if added:
            self._table.scrollToItem(min(added, key=lambda item: item.row()))
        self._emit_state()

    def _sort_rows(self) -> None:
        """Put the rows in order of sweep value, keeping the selection and current cell.

        The sort is stable, so of two rows with the same value the first stays
        first; the cells move with their rows, so the one that shows the job
        keeps it (:meth:`_value_rows`). Each row's Configure and
        remove buttons move with it. A row whose value does not parse goes last.
        """

        table = self._table
        selected = [table.item(row, self._KEY_COLUMN) for row in self._selected_rows()]
        current_column = table.currentColumn()
        current = (
            table.item(table.currentRow(), self._KEY_COLUMN) if table.currentRow() >= 0 else None
        )
        table.sortItems(self._KEY_COLUMN, Qt.SortOrder.AscendingOrder)

        model = table.selectionModel()
        if model is None:
            return
        index = table.model().index
        last_column = table.columnCount() - 1
        selection = QItemSelection()
        for item in selected:
            selection.select(index(item.row(), 0), index(item.row(), last_column))
        model.select(selection, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        if current is not None:
            model.setCurrentIndex(
                index(current.row(), max(current_column, 0)),
                QItemSelectionModel.SelectionFlag.NoUpdate,
            )

    def _on_add_clicked(self) -> None:
        if not self._CODEC.in_range(self.next_key(self._highest_key())):
            QMessageBox.information(self, *self._NO_HIGHER_VALUE_MESSAGE)
            return
        key = self.prompt_new_key()
        if key is not None:
            self._add_row(key)

    def _open_generator_dialog(self) -> None:
        generated = self.generate_keys()
        if generated is None:
            return
        # Compared as the key column shows them, so a value typed with more
        # digits than the column keeps counts as listed.
        listed = {self._CODEC.format(key) for key in self._collect_keys(strict=False)}
        new = [key for key in dict.fromkeys(generated) if self._CODEC.format(key) not in listed]
        if new:
            self._add_rows(new)
        else:
            # Nothing to add: the rows stay as they are, but the dialog's values
            # (and a k-point sweep's generation record) are saved.
            self._emit_state()

    def _listed_as_shown(self) -> tuple[Any, ...]:
        """The listed keys as the key column formats them, for a generator dialog's count."""

        format_, parse = self._CODEC.format, self._CODEC.parse
        return tuple(parse(format_(key)) for key in self._collect_keys(strict=False))

    def _carry_parameters(self, item: QTableWidgetItem) -> None:
        """Keep the parameters of the row whose value ``item`` was just edited to.

        The parameters move to the new value, or are copied when a repeat
        below still shares the old one. A value that does not parse takes them
        out of the sweep and keeps them with the row until its value parses
        again. A repeat has no parameters of its own, as before: a value
        another row holds makes the row a repeat, which shares that row's,
        and a repeat edited to a new value starts from the defaults. Nothing
        is merged or overwritten.
        """

        if not isinstance(item, _SweepKeyItem):
            return
        row = item.row()
        old, new = item.owner, self._stored_key_at_row(row)
        if new == old:
            return
        if old is not None:
            # A repeat of the old value: another row holds it, by showing its job,
            # else by coming first.
            others = [
                other
                for other in range(self._table.rowCount())
                if other != row and self._stored_key_at_row(other) == old
            ]
            was_repeat = any(other < row for other in others) or any(
                isinstance(held := self._table.item(other, self._KEY_COLUMN), _SweepKeyItem)
                and held.holds == old
                for other in others
            )
            item.kept = (
                (None, None)
                if was_repeat
                else (self._parameter_values.get(old), self._added_advanced.get(old))
            )
        item.owner = new
        if new is None:
            return
        values, advanced = item.kept
        item.kept = (None, None)
        if new in self._stored_keys_other_than(item.row()):
            return
        if values is not None:
            self._parameter_values[new] = dict(values)
        if advanced is not None:
            self._added_advanced[new] = set(advanced)

    def _stored_keys_other_than(self, row: int) -> set[Any]:
        return {
            key
            for other in range(self._table.rowCount())
            if other != row and (key := self._stored_key_at_row(other)) is not None
        }

    def _kept_parameters_at_row(self, row: int) -> bool:
        """Whether ``row``, whose value does not parse, keeps parameters of its own."""

        item = self._table.item(row, self._KEY_COLUMN)
        return isinstance(item, _SweepKeyItem) and item.kept != (None, None)

    def _prune_configs(self) -> None:
        available = set(self._stored_keys())
        for key in [key for key in self._parameter_values if key not in available]:
            self._parameter_values.pop(key, None)
            self._added_advanced.pop(key, None)
        for key in [key for key in self._added_advanced if key not in available]:
            self._added_advanced.pop(key, None)

    def _on_table_changed(self, item: QTableWidgetItem) -> None:
        if item.column() != self._KEY_COLUMN:
            return
        self._carry_parameters(item)
        self._prune_configs()
        self._refresh_all_rows()
        self._emit_state()

    # -- Refresh -----------------------------------------------------------------

    def _refresh_all_rows(self) -> None:
        self._table.blockSignals(True)
        owners = self._value_rows()
        for row in range(self._table.rowCount()):
            typed = self._stored_key_at_row(row)
            shows = typed is None or owners.get(typed) == row
            holds_job = self._refresh_row(row, first=shows, first_typed=shows)
            item = self._table.item(row, self._KEY_COLUMN)
            if isinstance(item, _SweepKeyItem):
                item.holds = typed if holds_job else None
        self._table.blockSignals(False)

    def _refresh_row(self, row: int, *, first: bool, first_typed: bool = True) -> bool:
        """Show ``row``'s state; return whether it shows a job, which locks its value.

        ``first`` says the row is the one showing its value's job (no other row
        holds the value: :meth:`_value_rows`); ``first_typed`` says the same of
        its value as typed, out of range or not: only that row's value is
        locked by the job behind it. A repeat shows no job, so it stays
        editable and can be corrected.
        """

        key = self._key_at_row(row, strict=False)
        stored = key if key is not None else self._stored_key_at_row(row)
        runtime = self._runtime_states.get(key) if first and key is not None else None

        status_text = _EMPTY_STATUS
        energy_text = ""
        force_text = ""
        if runtime is not None:
            if runtime.status:
                status_text = runtime.status
            if runtime.total_energy is not None:
                energy_text = f"{runtime.total_energy:.12g}"
            if runtime.max_force is not None:
                force_text = f"{runtime.max_force:.12g}"
        locked = workflow_row_is_locked(status_text.strip().lower())
        # A row that holds a job whatever its state (failed, stopped, cancelled or
        # just defined) keeps its value too, so no job is ever bound to a value no
        # row shows; its parameters stay editable. By the value as typed, so an
        # out-of-range row's own job counts.
        held = self._runtime_states.get(stored) if stored is not None and first_typed else None
        holds_job = held is not None and held.job_id is not None

        key_item = self._table.item(row, self._KEY_COLUMN)
        if key_item is not None:
            flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
            if locked:
                key_item.setToolTip(self._LOCKED_KEY_TOOLTIP)
            elif holds_job:
                key_item.setToolTip(self._HELD_KEY_TOOLTIP)
            else:
                flags |= Qt.ItemFlag.ItemIsEditable
                key_item.setToolTip("")
            key_item.setFlags(flags)
            key_text = key_item.text().strip()
            row_label = f"{self._ROW_NOUN} {key_text}" if key_text else blank_row_name(row)
            name_row_control(self._table.cellWidget(row, self._REMOVE_COLUMN), "Remove", row_label)
            name_row_control(
                self._table.cellWidget(row, self._CONFIGURE_COLUMN), "Configure", row_label
            )

        for column, text in (
            (self._STATUS_COLUMN, status_text),
            (self._TOTAL_ENERGY_COLUMN, energy_text),
            (self._MAX_FORCE_COLUMN, force_text),
        ):
            item = self._table.item(row, column)
            if item is None:
                item = self._make_item(text, editable=False)
                self._table.setItem(row, column, item)
            else:
                item.setText(text)
            if column == self._STATUS_COLUMN:
                item.setForeground(status_brush(status_text))

        configure_button = self._table.cellWidget(row, self._CONFIGURE_COLUMN)
        if isinstance(configure_button, QPushButton):
            style_workflow_configure_button(
                configure_button,
                workflow_label="CASTEP",
                # An invalid value's parameters are kept, so it shows them too,
                # and so does a value being corrected, which keeps the row's.
                configured=(
                    self._is_customized(stored)
                    if stored is not None
                    else self._kept_parameters_at_row(row)
                ),
                locked=locked,
                noun=self._CONFIGURE_NOUN,
                used=True,
            )
        return holds_job

    def _refresh_batch_button_state(self) -> None:
        # Enabled for any selection, so a selection of invalid values is told why.
        with self._on_tab(self._shown_tab()):
            self._batch_configure_button.setEnabled(bool(self._selected_rows()))

    def _refresh_examine_button_state(self) -> None:
        with self._on_tab(self._shown_tab()):
            self._refresh_examine_button()

    def _refresh_examine_button(self) -> None:
        completed_with_results = sum(
            1
            for runtime in self._runtime_states.values()
            if runtime.status.strip().lower() == "completed"
            and runtime.total_energy is not None
            and runtime.max_force is not None
        )
        enabled = completed_with_results >= 2
        self._examine_button.setEnabled(enabled)
        self._examine_button.setToolTip(
            self._EXAMINE_READY_TOOLTIP if enabled else self._EXAMINE_WAITING_TOOLTIP
        )

    # -- Parameters --------------------------------------------------------------

    def _sanitize(self, values: Mapping[str, Any]) -> dict[str, Any]:
        return sanitize_parameter_mapping(
            dict(values),
            self._specs_by_name,
            keep=("task",),
            drop=STRUCTURE_CONTROLLED_CELL_KEYWORDS,
        )

    def _effective_params_for_key(self, key: Any, *, ran_with: bool = True) -> dict[str, Any]:
        """Return the parameters row ``key`` runs with.

        A running or completed row keeps those its job ran with, which the
        runtime state carries from the sweep's stored configuration, whatever
        the defaults or the row's own values say now, unless ``ran_with`` is
        false. Any other row takes its own values, or the defaults.
        """

        runtime = self._runtime_states.get(key)
        if (
            ran_with
            and runtime is not None
            and runtime.parameters is not None
            and workflow_row_is_locked(runtime.status.strip().lower())
        ):
            return self._sanitize(runtime.parameters)
        values = self._parameter_values.get(key)
        return dict(self._default_params) if values is None else dict(values)

    def _set_parameter_values(
        self,
        key: Any,
        values: Mapping[str, Any],
        advanced_names: set[str],
        *,
        as_saved: bool = False,
    ) -> None:
        """Give row ``key`` its own ``values``, or the defaults when they mean them.

        Values equal to the page's defaults mean the defaults, unless
        ``as_saved``: a saved row is restored as it was saved, whatever the
        defaults are now, so only an older build's way of writing the defaults
        (:meth:`_is_legacy_default_row`) means them.
        """

        normalized = self._sanitize(values)
        uses_defaults = (
            self._is_legacy_default_row(normalized)
            if as_saved
            else self._is_default_parameter_set(normalized)
        )
        # Advanced keywords already supplied by the page's defaults (such as
        # cut_off_energy on K-Point once a project cutoff is adopted) do not
        # make an untouched row configured.
        extra_advanced = advanced_names - set(self._default_params)
        if uses_defaults and not extra_advanced:
            self._parameter_values.pop(key, None)
            self._added_advanced.pop(key, None)
            return
        self._parameter_values[key] = dict(normalized)
        if advanced_names:
            self._added_advanced[key] = set(advanced_names)
        else:
            self._added_advanced.pop(key, None)

    def _common_params(self, maps: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return shared_sweep_params(
            maps, defaults=self._default_params, workflow_stage=self._WORKFLOW_STAGE
        )

    def _is_customized(self, key: Any) -> bool:
        return key in self._parameter_values or key in self._added_advanced

    def _parameters_locked(self, keys: tuple[Any, ...]) -> bool:
        return any(
            workflow_row_is_locked(
                ""
                if (runtime := self._runtime_states.get(key)) is None
                else runtime.status.strip().lower()
            )
            for key in keys
        )

    def _button_row(self, button: QWidget) -> int | None:
        """Return the row whose cell holds ``button``."""

        position = cell_position(self._table, button)
        return position[0] if position is not None else None

    def _target_rows(
        self,
        button: SelectionSnapshotPushButton | SelectionSnapshotToolButton,
        *,
        action: str,
        confirm_unprompted: Callable[[int], bool] | None = None,
        consequence: Callable[[tuple[int, ...]], str] | None = None,
    ) -> tuple[int, ...]:
        """Return the rows a row's remove button acts on: its own row, or the selection after asking.

        The rows are tracked by their key cells while the prompt is open, so a
        table that changes under the prompt never sends the action to another row.
        """

        row = self._button_row(button)
        if row is None:
            return ()
        table = self._table
        own = table.item(row, self._KEY_COLUMN)
        snapshot = [table.item(index, self._KEY_COLUMN) for index in button.selection_snapshot_rows]

        def _item_rows(selected: Sequence[QTableWidgetItem | None]) -> tuple[int, ...]:
            return tuple(
                sorted(
                    {
                        item.row()
                        for item in selected
                        if item is not None
                        and shiboken6.isValid(item)
                        and item.tableWidget() is table
                    }
                )
            )

        items = resolve_target_keys(
            button,
            clicked_key=own,
            snapshot_keys=[item for item in snapshot if item is not None],
            eligibility=lambda _item: True,
            parent=self,
            action=action,
            confirm_unprompted=(
                None if confirm_unprompted is None else lambda: confirm_unprompted(row)
            ),
            consequence=(
                None if consequence is None else lambda selected: consequence(_item_rows(selected))
            ),
        )
        return _item_rows(items)

    def _configure_button_clicked(self, button: SelectionSnapshotPushButton) -> None:
        """Open the parameter dialog for the button's own row, whatever is selected.

        The selection is configured from ``Configure Selected Parameters…`` and the
        row menu. A click on a selected row leaves the selection as it is.
        """

        row = self._button_row(button)
        if row is None:
            return
        if row in self._repeat_rows():
            # A repeat shares its value's parameters with the first row; editing
            # them here would change that row's.
            QMessageBox.information(self, *self._REPEATED_VALUE_MESSAGE)
            return
        keys = tuple(self._keys_at_rows((row,)))
        if not keys:
            QMessageBox.information(self, *self._INVALID_VALUE_MESSAGE)
            return
        self._open_parameter_dialog(keys)

    def _configure_selected(self) -> None:
        """Open the selected rows' parameters, leaving out repeats and invalid values.

        With nothing else selected, say why those rows cannot be configured.
        """

        selected = self._selected_rows()
        repeats = self._repeat_rows()
        keys = tuple(dict.fromkeys(self._keys_at_rows([r for r in selected if r not in repeats])))
        if keys:
            self._open_parameter_dialog(keys)
        elif not selected:
            QMessageBox.information(self, *self._NO_SELECTION_MESSAGE)
        elif all(row in repeats for row in selected):
            QMessageBox.information(self, *self._REPEATED_VALUE_MESSAGE)
        else:
            QMessageBox.information(self, *self._INVALID_VALUE_MESSAGE)

    def _open_parameter_dialog(self, keys: tuple[Any, ...]) -> None:
        if not keys:
            return
        # Named in the table's order, so the rows the line counts are its last.
        in_table = list(
            dict.fromkeys(self._key_at_row(row, strict=False) for row in self._rows_for_keys(keys))
        )
        named = in_table + sorted(key for key in keys if key not in in_table)
        names = [self._CODEC.describe(key) for key in named]
        result = run_row_parameter_dialog(
            RowParameterRequest(
                specs=self._specs,
                workflow_stage=self._WORKFLOW_STAGE,
                subject=self._DIALOG_SUBJECT,
                values=self._common_params([self._effective_params_for_key(key) for key in keys]),
                row_values={key: self._effective_params_for_key(key) for key in keys},
                row_advanced={key: self._added_advanced.get(key, set()) for key in keys},
                sanitize=self._sanitize,
                locked_values=self._shared_locked_values(),
                read_only=self._parameters_locked(keys),
                intro_text=included_rows_text(self._DIALOG_ROW_NOUN, names),
                intro_full_text=included_rows_text(self._DIALOG_ROW_NOUN, names, every=True),
                species_options=self._parameter_species_options,
                row_defaults={key: dict(self._default_params) for key in keys},
            ),
            parent=self,
        )
        if result is None:
            return
        for key, values in result.row_values.items():
            self._set_parameter_values(key, values, result.row_advanced[key])
        self._refresh_all_rows()
        self._emit_state()

    # -- Removal -----------------------------------------------------------------

    def _kept_job_at_row(
        self, row: int, repeats: frozenset[int]
    ) -> tuple[UUID, SweepPointRunState] | None:
        """The job behind ``row`` that its removal leaves, with the row's state; else ``None``.

        A job found by its name alone, or one another listed sweep also shows,
        stays in the project when the row goes.
        """

        key = self._stored_key_at_row(row)
        runtime = self._runtime_states.get(key) if key is not None and row not in repeats else None
        if runtime is None or runtime.job_id is None:
            return None
        if runtime.found_by_name or runtime.shown_by_another_sweep:
            return runtime.job_id, runtime
        return None

    def _kept_jobs(
        self, rows: Sequence[int], *, repeats: frozenset[int] | None = None
    ) -> tuple[set[UUID], set[UUID]]:
        """The distinct jobs behind ``rows`` that their removal leaves.

        First the jobs found by name, then those another listed sweep also shows.
        """

        if repeats is None:
            repeats = self._repeat_rows()
        by_name: set[UUID] = set()
        shared: set[UUID] = set()
        for row in rows:
            kept = self._kept_job_at_row(row, repeats)
            if kept is not None:
                (by_name if kept[1].found_by_name else shared).add(kept[0])
        return by_name, shared

    def _removal_note(self, rows: Sequence[int], repeats: frozenset[int]) -> str:
        """What the provider says removing ``rows`` does beyond them (``set_removal_note_providers``)."""

        if self._removal_note_provider is None:
            return ""
        keys = list(
            dict.fromkeys(
                key
                for row in rows
                if row not in repeats and (key := self._stored_key_at_row(row)) is not None
            )
        )
        return self._removal_note_provider(keys) if keys else ""

    def _removal_consequence(self, rows: Sequence[int]) -> str:
        """Say what removing ``rows`` cancels or leaves in the project, for the scope question."""

        repeats = self._repeat_rows()
        cancelling = sum(
            self._runtime_status_at_row(row, repeats) in ACTIVE_WORKFLOW_ROW_STATUSES
            for row in rows
            if self._kept_job_at_row(row, repeats) is None
        )
        by_name, shared = self._kept_jobs(rows, repeats=repeats)
        parts = (
            cancelled_jobs_text(cancelling),
            kept_jobs_text(by_name_count=len(by_name), for_another_sweep_count=len(shared)),
            self._removal_note(rows, repeats),
        )
        said = " ".join(part for part in parts if part)
        # It follows "With 'This row only', ", so a note that starts it starts in lower case.
        return said[:1].lower() + said[1:]

    def _confirm_removal(self, rows: Sequence[int]) -> bool:
        repeats = self._repeat_rows()
        statuses = [
            self._runtime_status_at_row(row, repeats)
            for row in rows
            if self._kept_job_at_row(row, repeats) is None
        ]
        by_name, shared = self._kept_jobs(rows, repeats=repeats)
        return confirm_row_removal(
            self,
            len(rows),
            noun=self._REMOVAL_NOUN,
            submitted_count=sum(status in _PROGRESSED_JOB_STATUSES for status in statuses),
            cancelling_count=sum(status in ACTIVE_WORKFLOW_ROW_STATUSES for status in statuses),
            kept_by_name_count=len(by_name),
            kept_for_another_sweep_count=len(shared),
            note=self._removal_note(rows, repeats),
        )

    def _remove_button_clicked(self, button: SelectionSnapshotToolButton) -> None:
        rows = self._target_rows(
            button,
            action="Remove",
            confirm_unprompted=lambda row: self._confirm_removal((row,)),
            consequence=self._removal_consequence,
        )
        if rows:
            # Either the three-way prompt (which names what each choice cancels
            # or leaves) or the single-row confirmation already confirmed this.
            self._request_removals(rows, confirmed=True)

    def _request_removals(self, rows: tuple[int, ...], *, confirmed: bool = False) -> None:
        """Remove ``rows`` after one confirmation covering the whole batch.

        The confirmation says how many rows have a job still queued or running,
        so nothing is cancelled unannounced; the page cancels nothing itself.
        The rows with a value of their own are emitted on the removal signal,
        and the controller asks about their files, cancels their jobs once the
        removal is going ahead, and removes them by value through
        :meth:`remove_keys`. A row whose key does not parse, and a repeat of a
        value an earlier row holds (it has no job of its own), goes with them
        in that :meth:`remove_keys` call, so the form state the window saves
        after it holds none of them, unless no row went (the removal was
        cancelled at a file question, or no row's files could be updated), which
        keeps every row. With no row of a value of its own they go here.
        The signal carries how many of these rows there are, so the file
        questions and the status count them among the rows being removed.
        ``confirmed`` skips the prompt for a caller that has already asked.
        """

        if not rows:
            return
        if not confirmed and not self._confirm_removal(rows):
            return

        # By the value as typed: an out-of-range row may have a job of its own
        # that the window removes with it.
        repeats = self._repeat_rows()
        stored = {row: self._stored_key_at_row(row) for row in rows}
        local_rows = [row for row in rows if stored[row] is None or row in repeats]
        keys = list(dict.fromkeys(stored[row] for row in rows if row not in local_rows))
        table = self._table
        count = table.rowCount()
        # Tracked by their key cells: the removal below moves rows.
        local_items = [table.item(row, self._KEY_COLUMN) for row in local_rows]
        if keys:
            # They go with the keys' rows (remove_keys), before the window saves the page.
            self._rows_going_alongside = local_items
            try:
                getattr(self, self._REMOVE_SIGNAL).emit(keys, len(local_rows))
            finally:
                self._rows_going_alongside = []
            if table.rowCount() == count:
                # Cancelled at a file question (or nothing could go): every row stays.
                return
        else:
            self._remove_rows_of_items(local_items)
        if table.rowCount() < count:
            focus_table_after_removal(table, min(rows))

    def _rows_of_items(self, items: Sequence[QTableWidgetItem | None]) -> list[int]:
        """Return the rows of the table holding ``items`` (key cells) now, last first."""

        table = self._table
        return sorted(
            {
                row
                for item in items
                if item is not None
                and shiboken6.isValid(item)
                and item.tableWidget() is table
                and (row := table.row(item)) >= 0
            },
            reverse=True,
        )

    def _remove_rows_of_items(self, items: Sequence[QTableWidgetItem | None]) -> None:
        """Remove the rows holding ``items`` (key cells) and forget their parameters."""

        rows = self._rows_of_items(items)
        for row in rows:
            self._table.removeRow(row)
        if rows:
            self._refresh_all_rows()
            self._after_rows_removed()

    def _remove_selected_or_current(self) -> None:
        if self._table.state() == QAbstractItemView.State.EditingState:
            return
        if self._sweep_tabs.tabBar().hasFocus():
            # Delete and Backspace on the tab bar remove neither a row nor a sweep.
            return
        selected_rows = self._selected_rows()
        if selected_rows:
            self._request_removals(selected_rows)
            return
        current_row = self._table.currentRow()
        if current_row >= 0:
            self._request_removals((current_row,))

    def remove_keys(self, keys: Sequence[Any], *, sweep_id: UUID | None = None) -> None:
        """Remove the row for each of ``keys`` and forget its parameters.

        From the sweep ``sweep_id``'s tab, or the tab on show without one. Only
        the first row holding a value goes (the one that shows its job); a
        repeat of it stays, as an ordinary row that keeps the value's parameters,
        unless the removal request on show takes it alongside
        (:meth:`_request_removals`): the repeated and unreadable rows that
        request selected go in the same call, on the tab on show.
        """

        if sweep_id is not None and sweep_id != self._tab().sweep_id:
            tab = next((tab for tab in self._tab_states if tab.sweep_id == sweep_id), None)
            if tab is not None:
                # The rows a removal on show takes alongside stay for its own call.
                pending, self._rows_going_alongside = self._rows_going_alongside, []
                try:
                    with self._on_tab(tab):
                        self.remove_keys(keys)
                finally:
                    self._rows_going_alongside = pending
            return
        targets = {key for raw in keys if (key := self._CODEC.coerce(raw)) is not None}
        # A removal from the page (_request_removals) drops its repeated and
        # unreadable rows here too, so the state the window then saves holds none.
        rows = set(self._rows_of_items(self._rows_going_alongside))
        self._rows_going_alongside = []
        if not targets and not rows:
            return
        for row in range(self._table.rowCount()):
            # By the value as typed: a row whose out-of-range value its job
            # kept valid is invalid once that job is gone, and still goes.
            key = self._stored_key_at_row(row)
            if key in targets:
                targets.discard(key)
                rows.add(row)
        for row in sorted(rows, reverse=True):
            self._table.removeRow(row)
        # _after_rows_removed forgets the parameters of every value no row holds now.
        if rows:
            self._refresh_all_rows()
            self._after_rows_removed()

    def _after_rows_removed(self) -> None:
        self._prune_configs()
        self._refresh_batch_button_state()
        self._emit_state()

    # -- Config and submission ---------------------------------------------------

    def build_config(self, *, ran_with: bool = True) -> ConvergenceConfig | None:
        try:
            keys = self._collect_keys()
        except ValueError:
            QMessageBox.warning(self, *self._INVALID_KEYS_MESSAGE)
            return None
        if not keys:
            QMessageBox.warning(self, *self._NO_KEYS_MESSAGE)
            return None
        if len(set(keys)) != len(keys):
            QMessageBox.warning(self, *self._DUPLICATE_KEYS_MESSAGE)
            return None

        effective = {key: self._effective_params_for_key(key, ran_with=ran_with) for key in keys}
        for key, values in effective.items():
            task = str(values.get("task", infer_task(self._WORKFLOW_STAGE)))
            errors = validate_gui_values(values, self._specs_by_name, task=task)
            if errors:
                QMessageBox.warning(
                    self,
                    "Invalid parameters",
                    f"{self._INVALID_PARAMETERS_PREFIX} {self._CODEC.describe(key)}:\n"
                    + "\n".join(errors),
                )
                return None

        shared_params = self._common_params(list(effective.values()))
        return ConvergenceConfig(
            sweep_parameter=self._SWEEP_PARAMETER,
            sweep_values=keys,
            shared_params=shared_params,
            overrides=group_sweep_overrides(keys, effective, shared_params),
            name_prefix=self._name_prefix_text(),
        )

    def _run_local_selected(self) -> None:
        self._submit_selected(self.submit_local_requested)

    def _run_cluster_selected(self) -> None:
        self._submit_selected(self.submit_cluster_requested)

    def _submit_selected(self, signal: Any) -> None:
        config = self.build_config()
        if config is None:
            return
        selected = tuple(dict.fromkeys(self._selected_or_all_keys()))
        if not selected:
            # build_config found a valid value, so the selection holds only
            # rows whose value is blank or invalid.
            QMessageBox.warning(self, *self._INVALID_KEYS_MESSAGE)
            return
        self.configure_requested.emit(config)
        signal.emit(list(selected))
        self._emit_state()

    # -- Form state --------------------------------------------------------------

    def _name_prefix_text(self) -> str:
        """The name of the sweep on show, which names its jobs."""

        return self._tab().name

    def _emit_state(self) -> None:
        if self._restoring_form_state:
            return
        self.form_state_changed.emit(self.collect_state())

    def _rows_state(self, tab: _SweepTabState) -> dict[str, Any]:
        """Return ``tab``'s rows: its values and each configured row's parameters."""

        to_state = self._CODEC.to_state
        with self._on_tab(tab):
            return {
                self._KEYS_STATE_FIELD: [to_state(key) for key in self._stored_keys()],
                self._ROWS_STATE_FIELD: [
                    {
                        self._ROW_KEY_FIELD: to_state(key),
                        "params": dict(self._parameter_values[key]),
                        "added_advanced": sorted(self._added_advanced.get(key, set())),
                    }
                    for key in sorted(self._parameter_values)
                ],
            }

    def collect_state(self) -> dict[str, Any]:
        """Return the page's form state.

        The top-level fields are the sweep on show's, as one sweep's page saved
        them: its name as ``name_prefix``, its values and configured rows.
        ``sweep_forms`` holds the rows of every stored sweep, by sweep id.
        """

        shown = self._shown_tab()
        return {
            "mode": "manual",
            "name_prefix": shown.name,
            "range": dict(self._range_state),
            **self._rows_state(shown),
            SWEEP_FORMS_FIELD: {
                str(tab.sweep_id): self._rows_state(tab)
                for tab in self._tab_states
                if tab.sweep_id is not None
            },
        }

    def _restore_range_state(self, raw: object) -> None:
        # Only the dialog's own fields are read: a saved ``replace_existing``
        # flag (docs/compatibility_policy.rst) is ignored and not written back.
        self._range_state = dict(self._DEFAULT_RANGE_STATE)
        if not isinstance(raw, dict):
            return
        for name, default in self._DEFAULT_RANGE_STATE.items():
            try:
                self._range_state[name] = float(raw.get(name, default))
            except (TypeError, ValueError):
                continue

    def _restore_rows(self, state: Mapping[str, Any]) -> None:
        """Fill the tab the row code works on with the rows ``state`` lists.

        Each value is read as the key column shows it, the form a row is saved
        under, so a value saved in a longer form keeps its row's parameters.
        A configured row keeps the parameters it was saved with, even where
        they equal the page's defaults, so it reopens as it was saved whichever
        project the page showed before. Rows a sweep's definition gives
        (``ROWS_FROM_DEFINITION_FIELD``) list every value with parameters, so
        there a row equal to the defaults reads as using them.
        """

        as_saved = not state.get(ROWS_FROM_DEFINITION_FIELD)

        self._parameter_values = {}
        self._added_advanced = {}
        coerce = self._CODEC.coerce_shown
        raw_keys = state.get(self._KEYS_STATE_FIELD, [])
        raw_rows = state.get(self._ROWS_STATE_FIELD, [])
        rows = (
            [entry for entry in raw_rows if isinstance(entry, dict)]
            if isinstance(raw_rows, list)
            else []
        )
        listed = [coerce(raw) for raw in raw_keys] if isinstance(raw_keys, list) else []
        configured = [coerce(entry.get(self._ROW_KEY_FIELD)) for entry in rows]
        keys = tuple(dict.fromkeys(key for key in (*listed, *configured) if key is not None))
        self._set_keys(keys)

        if rows:
            for entry, key in zip(rows, configured, strict=True):
                if key is None:
                    continue
                raw_params = entry.get("params", {})
                params = self._sanitize(
                    {
                        str(name): raw
                        for name, raw in (
                            raw_params.items() if isinstance(raw_params, dict) else ()
                        )
                    }
                )
                advanced_names = {
                    str(name) for name in entry.get("added_advanced", []) if isinstance(name, str)
                }
                self._set_parameter_values(key, params, advanced_names, as_saved=as_saved)
        elif "shared_params" in state or "overrides" in state:
            self._restore_legacy_parameters(state, keys)
        self._refresh_all_rows()

    def _restore_tab_rows(self, tab: _SweepTabState, state: Mapping[str, Any]) -> None:
        restoring, self._restoring_form_state = self._restoring_form_state, True
        try:
            with self._on_tab(tab):
                self._restore_rows(state)
        finally:
            self._restoring_form_state = restoring

    def set_form_state(self, state: dict[str, Any]) -> None:
        """Restore the page's form state, as :meth:`collect_state` writes it.

        Each stored sweep's tab takes its rows from ``sweep_forms``; the tab on
        show without an entry there takes the top-level rows, as one sweep's
        page saved them. Other tabs keep theirs. While the project stores no
        sweep, the saved ``name_prefix`` names the page's one sweep.
        """

        self._restoring_form_state = True
        try:
            state = state or {}
            self._restore_range_state(state.get("range"))
            raw_forms = state.get(SWEEP_FORMS_FIELD)
            forms = raw_forms if isinstance(raw_forms, dict) else {}
            shown = self._shown_tab()
            for tab in self._tab_states:
                saved = forms.get(str(tab.sweep_id)) if tab.sweep_id is not None else None
                if isinstance(saved, dict):
                    self._restore_tab_rows(tab, saved)
                elif tab is shown:
                    self._restore_tab_rows(tab, state)
            name = str(state.get("name_prefix", "")).strip()
            if shown.sweep_id is None and name and sweep_name_problem(name, ()) is None:
                shown.name = name
                self._name_tab(shown)
            self._refresh_all_rows()
            self._refresh_shown_tab()
        finally:
            self._restoring_form_state = False

        self._emit_state()


__all__ = ["GeneratorCountLabel", "SweepConvergenceWidget"]
