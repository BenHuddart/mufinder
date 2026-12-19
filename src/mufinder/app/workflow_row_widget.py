"""Row-table widget bases for the job-staging workflow widgets.

Pristine relaxation, muon relaxation and UEP each stage one CASTEP job per
table row. A row is identified by an integer row id stored in its label item's
``UserRole``, and submitted under its *submission key*: its label, or for muon
relaxation the label qualified by the row's charge state.

:class:`RowTableWidget` owns everything those widgets share: the table and its
row scaffold (label, supercell, status, Configure and remove cells), row ids,
labels and keys, the selection, the row menu and delete shortcuts, the
parameter dialog, removal, runtime-state refresh, config validation and
submission, the form-state plumbing and the page layout.
:class:`RelaxationRowTableWidget` adds the geometry-relaxation parameter
surface, the row parameters stored as a diff from the implicit defaults, and
the "Continue relaxation…" row action.

A subclass declares its columns and wording as class attributes and supplies
the workflow-specific parts through three public hooks, as the controller base
does: :meth:`RowTableWidget.create_row_cells` and
:meth:`RowTableWidget.refresh_row_cells` for its own columns, and
:meth:`RowTableWidget.config_for_rows` for its run configuration. It keeps its
own ``collect_state`` / ``set_form_state``, built from the shared helpers here.

:class:`SourceTableWidget` is the base for quantum corrections and energy
barriers, whose rows are project sources keyed by a source key rather than
staged labelled rows. It owns the key lookups, run and Configure targeting,
the row menu, the table fill with the per-row Configure button and the
action-state refresh; a subclass adds its own cells and actions through the
public hooks :meth:`SourceTableWidget.source_row_values`,
:meth:`SourceTableWidget.create_source_row_cells` and
:meth:`SourceTableWidget.refresh_source_actions`.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, is_dataclass, replace
from typing import Any, Protocol

import shiboken6
from PySide6.QtCore import (
    QEvent,
    QItemSelectionModel,
    QSignalBlocker,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QBrush
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.action_errors import guard_action, run_guarded_action
from mufinder.app.export_dialogs import STRUCTURE_FORMATS, JobFilesMenu, export_relaxed_structure
from mufinder.app.adapter_common import coerce_supercell_matrix
from mufinder.app.icons import icon
from mufinder.app.page_layout import PageHeader, run_jobs_box
from mufinder.app.param_dialog import ParameterDialog
from mufinder.app.project_defaults_widget import ProjectDefaultsStrip
from mufinder.app.relaxation_types import SupercellMatrix
from mufinder.app.selection_snapshot import (
    focus_table_after_removal,
    focus_table_cell,
    SelectionSnapshotPushButton,
    SelectionSnapshotToolButton,
    resolve_target_keys,
    select_and_reveal_table_rows,
)
from mufinder.app.theme import (
    card_margins,
    form_spacing,
    is_theme_change_event,
    make_empty_state_label,
    muted_text_brush,
    page_margins,
    status_brush,
    style_hint_text,
    style_warning_text,
)
from mufinder.app.workflow_dialogs import (
    RowParameterRequest,
    included_rows_text,
    run_row_parameter_dialog,
)
from mufinder.app.workflow_parameters import (
    drop_default_conflicts,
    drop_explicit_conflicts,
    geometry_relaxation_parameter_specs,
    has_kpoint_sampling,
    sanitize_parameter_mapping,
    seed_cutoff_energy_default,
    seed_xc_functional_default,
    shared_parameter_values,
    with_parameter_defaults,
    without_unset_optional_bools,
    workflow_default_params,
)
from mufinder.app import workflow_table_utils
from mufinder.app.workflow_table_utils import (
    EXPORT_RELAXED_STRUCTURE_ACTION_TEXT,
    PaddedCellDelegate,
    REMOVE_ACTION_TEXT,
    REMOVE_SELECTED_TEXT,
    RowMenuAction,
    SelectionFeedback,
    SupercellColumn,
    apply_padded_table_rows,
    balance_table_columns,
    bind_delete_shortcuts,
    bind_row_context_menu,
    cancelled_jobs_text,
    confirm_row_removal,
    create_workflow_table,
    name_row_control,
    reapply_status_column_colors,
    row_display_name,
    selected_table_rows,
    set_header_tooltips,
    set_workflow_table_item,
    standard_row_actions,
    style_workflow_configure_button,
    submitted_jobs_text,
    workflow_row_has_submitted_job,
    workflow_row_is_locked,
    workflow_row_status_text,
    wire_job_table,
)
from mufinder.app.workflow_submission import ACTIVE_WORKFLOW_ROW_STATUSES
from mufinder.castep_io.gui_metadata import infer_task, is_optional_bool_spec, validate_gui_values
from mufinder.castep_io.schema import KeywordSpec
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.text import plural
from mufinder.services.structure_export import NOT_COMPLETED_REASON, RelaxedStructureExport
from mufinder.services.supercell_assets import ROW_SUPERCELL_FORM_KEYS
from mufinder.workflow.naming import (
    job_name_length_problem,
    labels_share_seed_name,
    normalized_seed_label,
)

_LOCKED_LABEL_TOOLTIP = "Job label is locked once this row has been queued for execution."

#: Re-exported for sibling workflow tables that still import the legacy private name.
_PaddedCellDelegate = PaddedCellDelegate


#: The label a row's label cell last held, so a refused edit can put it back.
_ACCEPTED_LABEL_ROLE = Qt.ItemDataRole.UserRole + 1

#: Sentinel meaning a caller did not pass a row's already-fetched runtime state.
_UNSET_RUNTIME: Any = object()


class RowRemover(Protocol):
    """Removes a table's rows with their jobs (a workflow controller)."""

    def remove_keys(self, keys: Sequence[object], rows_alongside: int = 0) -> None:
        """Remove the rows of ``keys``, taking each row that goes off the table.

        ``keys`` has one key per row (a key two rows share comes twice), and
        ``rows_alongside`` counts the rows with no key, which go once any row does.
        """

    def cancelled_job_count(self, keys: Sequence[object]) -> int:
        """Return how many queued or running jobs removing the rows of ``keys`` cancels."""

    def submitted_job_count(self, keys: Sequence[object]) -> int:
        """Return how many submitted jobs removing the rows of ``keys`` deletes."""

    def removal_note(self, keys: Sequence[object]) -> str:
        """Return a sentence on what removing the rows of ``keys`` does beyond them, or ``""``."""


class LabelledRowRemover(RowRemover, Protocol):
    """A row table's remover, which also knows the row keys its jobs are bound to."""

    def binds_job(self, key: str) -> bool:
        """Return whether a definition of the page still binds the row key ``key`` to a job."""

    def colliding_bound_label(
        self,
        key: str,
        *,
        ignore_key: str | None = None,
        moving_from: tuple[str, Any, Sequence[Any]] | None = None,
    ) -> str | None:
        """Return the label of a bound job colliding with ``key``'s key or CASTEP seed name, or ``None``."""

    def rename_row(self, old_key: str, new_key: str, row: Any, kept: Sequence[Any] = ()) -> None:
        """Move the jobs of a renamed row from ``old_key`` to ``new_key``.

        ``row`` is the row as a configuration row under its old label, and
        ``kept`` the rows that keep that label (a repeat in a saved form).
        """

    def row_takes_jobs(self, key: str, row: Any, kept: Sequence[Any] = ()) -> bool:
        """Return whether renaming ``row`` away from ``key`` would take jobs with it."""


def _displayed_submitted_count(statuses: Sequence[str], cancelling: int) -> int:
    """Return how many submitted jobs the visible row statuses (plus cancellations) already imply."""

    return max(
        cancelling
        + sum(
            workflow_row_has_submitted_job(status) and status not in ACTIVE_WORKFLOW_ROW_STATUSES
            for status in statuses
        ),
        sum(workflow_row_has_submitted_job(status) for status in statuses),
    )


def confirm_removal_with_jobs(
    parent: QWidget,
    count: int,
    statuses: Sequence[str],
    cancelling: int,
    *,
    noun: tuple[str, str] = ("row", "rows"),
    submitted_jobs: int | None = None,
    note: str = "",
) -> bool:
    """Confirm removing ``count`` rows through a :class:`RowRemover`.

    ``statuses`` are the statuses of the rows the removal names (one per
    key), ``cancelling`` is how many queued or running jobs the remover
    cancels (``RowRemover.cancelled_job_count``), and ``submitted_jobs`` is how
    many submitted jobs in total the remover deletes across every definition
    (``RowRemover.submitted_job_count``), including jobs on other source
    structures that the current table does not display. ``note`` ends the
    detail (``RowRemover.removal_note``).
    """

    displayed_submitted = _displayed_submitted_count(statuses, cancelling)
    if submitted_jobs is None:
        return confirm_row_removal(
            parent,
            count,
            noun=noun,
            submitted_count=displayed_submitted,
            cancelling_count=cancelling,
            note=note,
        )
    total_submitted = max(displayed_submitted, submitted_jobs, cancelling)
    return confirm_row_removal(
        parent,
        count,
        noun=noun,
        submitted_count=total_submitted,
        cancelling_count=cancelling,
        count_settled_as_jobs=submitted_jobs > displayed_submitted,
        note=note,
    )


@dataclass(frozen=True)
class RowEntry:
    """One row of a row table that has a row id: where it is and its label."""

    table: QTableWidget
    row: int
    row_id: int
    label: str


class RowTableWidget(QWidget):
    """Base for a workflow widget that stages one labelled job per table row.

    Class attributes a subclass sets:

    - the column indexes ``_STATUS_COLUMN``, ``_CONFIGURE_COLUMN`` and
      ``_REMOVE_COLUMN`` (label and supercell are columns 0 and 1) and the
      ``_COLUMN_HEADERS``;
    - ``_WORKFLOW_STAGE`` (its CASTEP task follows from it) and
      ``_PINNED_PARAMS``, values every row carries whatever the dialog says;
    - the parameter dialog's ``_DIALOG_SUBJECT``, ``_LOCKED_DIALOG_VALUES``,
      ``_DIALOG_ROW_NOUN`` (what its first line calls the rows it names) and
      ``_DIALOG_INTRO``, a note shown below those names (default: none);
    - ``_EMPTY_STATUS`` for a row with no job, ``_CONFIGURE_NOUN``,
      ``_ROW_LABEL_TEMPLATE``, ``_NAME_PREFIX_DEFAULT`` (``None``: no job-name
      prefix field), ``_ADD_ROW_TEXT`` (``None``: no Add button),
      ``_NO_ROWS_MESSAGE``, ``_EMPTY_ROWS_TEXT`` (``None``: an empty table stays
      on show; otherwise this hint takes its place), ``_TABLE_TOOLTIP`` and
      ``_READ_ONLY_ROW_TOOLTIP``.

    A subclass implements :meth:`create_row_cells`, :meth:`refresh_row_cells`,
    :meth:`config_for_rows`, ``collect_state`` and ``set_form_state``, plus the
    parameter surface (``_build_parameter_specs``, ``_initial_default_params``,
    ``_effective_params_for_row`` and ``set_project_defaults``) unless it
    inherits :class:`RelaxationRowTableWidget`'s. Its ``__init__`` calls
    ``super().__init__()``, builds its own widgets, then :meth:`_build_layout`
    and :meth:`_connect_signals`.
    """

    configure_requested = Signal(object)
    submit_local_requested = Signal(object)
    submit_cluster_requested = Signal(object)
    cancel_requested = Signal(object)
    inspect_failed_requested = Signal(object)
    remove_requested = Signal(object)
    row_supercell_edit_requested = Signal(object)
    form_state_changed = Signal(dict)

    _LABEL_COLUMN = 0
    _SUPERCELL_COLUMN = 1
    _STATUS_COLUMN: int
    _CONFIGURE_COLUMN: int
    _REMOVE_COLUMN: int
    _COLUMN_HEADERS: tuple[str, ...] = ()
    #: Columns of numbers, right-aligned (:func:`balance_table_columns`).
    _NUMBER_COLUMNS: tuple[int, ...] = ()

    _WORKFLOW_STAGE = ""
    _PINNED_PARAMS: Mapping[str, object] = {}
    _DIALOG_SUBJECT = "parameters"
    _DIALOG_ROW_NOUN = "rows"
    _DIALOG_INTRO: str | None = None
    _LOCKED_DIALOG_VALUES: Mapping[str, str] = {}

    _EMPTY_STATUS = "not generated"
    _CONFIGURE_NOUN = "row"
    _ROW_LABEL_TEMPLATE = "row_{number}"
    _NAME_PREFIX_DEFAULT: str | None = None
    _ADD_ROW_TEXT: str | None = "Add job"
    _NO_ROWS_MESSAGE = "Add one or more rows first."
    _EMPTY_ROWS_TEXT: str | None = None
    _TABLE_TOOLTIP = "Right-click selected rows to run, cancel, inspect, configure, or remove them."
    _READ_ONLY_ROW_TOOLTIP = ""
    #: Whether :meth:`sync_supercell_matrices` updates a locked row's underlying
    #: draft matrix when it displays recorded settings (``True`` on UEP, whose
    #: shared draft stays separate from per-source recorded runs; ``False`` on
    #: relaxations, whose locked rows freeze their matrix in place).
    _SYNCS_LOCKED_DRAFT_SUPERCELL = False

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        #: Open Containing Folder / Export Inputs/Outputs… in every row menu.
        self.job_files_menu = JobFilesMenu()
        self._restoring_form_state = False
        self._suppress_state_emission = False
        self._batch_depth = 0
        self._pending_normalize = False
        self._pending_row_refresh = False
        self._pending_batch_button_refresh = False
        #: Removes labelled rows with their jobs (:meth:`set_row_remover`);
        #: ``None``: the table removes them itself after ``remove_requested``.
        self._row_remover: LabelledRowRemover | None = None
        #: The rows of the removal the remover is running, by key (``None``
        #: for the unlabelled ones, which go with the first rows it drops):
        #: :meth:`remove_rows_for_keys` drops only these.
        self._rows_going: dict[str | None, list[int]] | None = None
        self._next_row_id = 1
        self._row_parameter_values: dict[int, dict[str, object]] = {}
        self._row_added_advanced: dict[int, set[str]] = {}
        self._runtime_states: dict[str, Any] = {}
        #: Each table's rows by label while every row is refreshed (``None`` otherwise).
        self._rows_by_label_cache: dict[int, dict[str, list[int]]] | None = None
        self._parameter_species_options: tuple[str, ...] = ()
        self._selection_feedbacks: list[SelectionFeedback] = []
        self._configure_failed: bool = False

        self.project_defaults_strip = ProjectDefaultsStrip()
        self._kpoint_message = QLabel("")
        self._kpoint_message.setWordWrap(True)
        style_hint_text(self._kpoint_message)
        self._kpoint_message.hide()
        self._supercells = SupercellColumn(
            self,
            column=self._SUPERCELL_COLUMN,
            manage_requested=self.row_supercell_edit_requested.emit,
            normalize_rows=self._normalize_all_row_parameter_values,
            refresh_rows=self._refresh_all_rows,
            state_changed=self._emit_state,
            eligibility=self._row_is_editable,
            kpoint_message=self._kpoint_message,
        )

        self._tables = self._create_tables()

        self._name_prefix = (
            QLineEdit(self._NAME_PREFIX_DEFAULT) if self._NAME_PREFIX_DEFAULT is not None else None
        )
        self._name_prefix_warning: QLabel | None = None
        if self._name_prefix is not None:
            self._name_prefix_warning = QLabel("")
            self._name_prefix_warning.setWordWrap(True)
            style_warning_text(self._name_prefix_warning)
            self._name_prefix_warning.hide()
        self._add_row_button = QPushButton(self._ADD_ROW_TEXT) if self._ADD_ROW_TEXT else None
        self._batch_configure_button = QPushButton("Configure selected parameters…")
        self._batch_configure_button.setEnabled(False)
        self._remove_selected_button = QPushButton(REMOVE_SELECTED_TEXT)
        self._selection_count_label = QLabel("")
        style_hint_text(self._selection_count_label)
        # SelectionFeedback sets the run buttons' text ("Run All ..." / "Run
        # Selected ...") from the selection.
        self._run_local_button = QPushButton()
        self._run_cluster_button = QPushButton()

        self._specs = self._build_parameter_specs()
        self._specs_by_name = {spec.name: spec for spec in self._specs}
        self._default_params = self._initial_default_params()

        self._delete_shortcut, self._backspace_shortcut = bind_delete_shortcuts(
            self, self._delete_selected_rows
        )

    # -- Hooks ---------------------------------------------------------------

    def create_row_cells(self, table: QTableWidget, row: int, row_id: int) -> None:
        """Fill the workflow's own cells of a newly inserted row."""

        raise NotImplementedError

    def refresh_row_cells(
        self,
        table: QTableWidget,
        row: int,
        row_id: int,
        runtime: Any,
        *,
        status: str,
        locked: bool,
    ) -> None:
        """Show ``runtime`` (``None`` before the row has a job) in the workflow's own cells."""

        raise NotImplementedError

    def config_for_rows(self, rows: Sequence[RowEntry]) -> object:
        """Return the run configuration for ``rows``, already validated."""

        return self.build_config_for_rows(rows, use_recorded=True)

    def shown_config_row(self, key: object) -> object | None:
        """Return row ``key`` as :meth:`config_for_rows` builds it for ``Run``, or ``None``.

        An edit made on the page and not run since is part of it. ``None`` when
        the page does not list the row.
        """

        location = self._row_location_for_key(str(key))
        if location is None:
            return None
        table, row = location
        row_id = self._row_id_at(row, table=table)
        if row_id is None:
            return None
        entry = RowEntry(table, row, row_id, self._label_at_row(row, table=table))
        rows = getattr(self.config_for_rows([entry]), "rows", ())
        return rows[0] if rows else None

    def ownership_config_for_rows(self, rows: Sequence[RowEntry]) -> object:
        """Return configuration rows used for duplicate-label ownership and rename checks.

        Uses each row's editable draft settings so duplicate labels remain
        distinguishable even when a locked row displays recorded ran-with
        settings.
        """

        return self.build_config_for_rows(rows, use_recorded=False)

    def build_config_for_rows(self, rows: Sequence[RowEntry], *, use_recorded: bool) -> object:
        """Return the workflow configuration for ``rows``, using recorded or draft fields."""

        raise NotImplementedError

    def _row_config_fields(
        self, entry: RowEntry, *, use_recorded: bool
    ) -> tuple[SupercellMatrix | None, set[str], Any]:
        """Return ``(supercell_matrix, added_advanced, runtime)`` for ``entry``.

        With ``use_recorded``, locked rows carrying recorded runtime settings
        use their recorded supercell matrix and advanced parameter names;
        without it, every row uses its draft values (for
        :meth:`ownership_config_for_rows`).
        """

        if use_recorded:
            runtime = self._runtime_state_at(entry.row, table=entry.table)
            use_override, matrix_override = self._display_supercell_matrix(
                entry.row_id, runtime=runtime
            )
            matrix = (
                matrix_override if use_override else self._supercells.matrices.get(entry.row_id)
            )
            added_advanced = self._added_advanced_for_row(entry.row_id, runtime=runtime)
            return matrix, added_advanced, runtime
        return (
            self._supercells.matrices.get(entry.row_id),
            set(self._row_added_advanced.get(entry.row_id, set())),
            None,
        )

    def job_seed_prefix(self, *, table: QTableWidget) -> str:
        """Return the CASTEP job-name prefix used for rows in ``table``."""

        del table
        return self._name_prefix_text()

    def collect_state(self) -> dict[str, Any]:
        raise NotImplementedError

    def _build_parameter_specs(self) -> list[KeywordSpec]:
        raise NotImplementedError

    def _initial_default_params(self) -> dict[str, object]:
        raise NotImplementedError

    def _draft_params_for_row(
        self, row_id: int, own: Mapping[str, object] | None = None
    ) -> dict[str, object]:
        """Return the parameters row ``row_id`` would run with now.

        ``own`` stands in for the row's own values; ``{}`` gives its defaults.
        """

        raise NotImplementedError

    def _effective_params_for_row(
        self, row_id: int, *, runtime: Any = _UNSET_RUNTIME
    ) -> dict[str, object]:
        locked = self._locked_runtime_for_row(row_id, runtime=runtime)
        if locked is not None and locked.ran_parameters is not None:
            effective = sanitize_parameter_mapping(
                dict(locked.ran_parameters),
                self._specs_by_name,
                keep_unknown=self._row_is_read_only(row_id),
            )
            effective.update(self._pinned_params())
            return effective
        return self._draft_params_for_row(row_id)

    def _stored_row_values(self, row_id: int, values: Mapping[str, object]) -> dict[str, object]:
        """Return what a row stores for ``values`` returned by the parameter dialog.

        By default the row keeps the dialog's values with the pinned ones.
        """

        del row_id
        return {**values, **self._pinned_params()}

    def _normalize_all_row_parameter_values(self) -> None:
        """Re-derive every row's stored values after the implicit defaults moved.

        Deferred while :meth:`batch_updates` is open; subclasses override
        :meth:`_normalize_all_row_parameter_values_now`.
        """

        if self._batch_depth > 0:
            self._pending_normalize = True
            return
        self._normalize_all_row_parameter_values_now()

    def _normalize_all_row_parameter_values_now(self) -> None:
        """Apply parameter normalisation immediately; nothing to do on base tables."""

    def _row_is_read_only(self, row_id: int) -> bool:
        """Return whether the row records a run that already happened (never edited)."""

        del row_id
        return False

    def _configurable_row_ids(self, row_ids: tuple[int, ...]) -> tuple[int, ...]:
        """Return the selected rows the batch Configure action may edit."""

        return row_ids

    def _removable_row_ids(self, row_ids: tuple[int, ...]) -> tuple[int, ...]:
        """Return the rows the table may remove itself."""

        return row_ids

    def _forget_row(self, row_id: int) -> None:
        """Drop the per-row state of a removed row."""

        self._supercells.matrices.pop(row_id, None)
        self._row_parameter_values.pop(row_id, None)
        self._row_added_advanced.pop(row_id, None)

    def _extra_row_actions(self) -> tuple[RowMenuAction, ...]:
        """Return the workflow's row-menu actions after the shared core."""

        return ()

    def _dialog_locked_values(self, row_ids: tuple[int, ...]) -> dict[str, str]:
        del row_ids
        return dict(self._LOCKED_DIALOG_VALUES)

    def _row_display_label(self, row: int, *, table: QTableWidget, quoted: bool = False) -> str:
        """Return how the row is named in controls, dialogs and warnings.

        A blank label is named by its 1-based place in ``table`` (``row N``).
        With ``quoted``, a non-blank label goes in single quotes; ``row N`` is
        never quoted.
        """

        return row_display_name(self._label_at_row(row, table=table), row, quoted=quoted)

    def _submission_key_at_row(self, row: int, *, table: QTableWidget | None = None) -> str:
        """Return the key the row's job is submitted and tracked under."""

        target = table or self._table
        return self._key_for_label(self._label_at_row(row, table=target), table=target)

    def _key_for_label(self, label: str, *, table: QTableWidget) -> str:
        """Return the key a row of ``table`` labelled ``label`` is tracked under: the label."""

        del table
        return label

    # -- Tables ----------------------------------------------------------------

    def _create_tables(self) -> tuple[QTableWidget, ...]:
        self._table = self._create_table()
        return (self._table,)

    def _create_table(
        self,
        header_factory: Callable[[QTableWidget], QHeaderView] | None = None,
    ) -> QTableWidget:
        """Return an editable job table with the workflow's columns.

        The columns follow the app's rule for tables (:func:`balance_table_columns`),
        the label column the main one. ``header_factory`` installs a custom
        horizontal header.
        """

        headers = self._COLUMN_HEADERS
        table = create_workflow_table(headers)
        if header_factory is not None:
            table.setHorizontalHeader(header_factory(table))
            table.setHorizontalHeaderLabels(list(headers))
        # Per-widget settings the shared helper does not cover (or that this
        # editable table overrides): extended multi-select, in-place editing
        # and a fixed row height.
        apply_padded_table_rows(table)
        table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
            | QAbstractItemView.EditTrigger.SelectedClicked
        )
        balance_table_columns(
            table, main_column=self._LABEL_COLUMN, number_columns=self._NUMBER_COLUMNS
        )
        return table

    def _all_tables(self) -> tuple[QTableWidget, ...]:
        return self._tables

    def _active_table(self) -> QTableWidget:
        return self._table

    # -- Layout and wiring -------------------------------------------------------

    def _build_layout(
        self,
        *,
        title: str,
        subtitle: str,
        table_group_title: str,
        preamble: Sequence[QWidget] = (),
        table_view: QWidget | None = None,
        control_leading: QWidget | None = None,
        control_extras: Sequence[QWidget] = (),
    ) -> None:
        """Lay out the page: header, ``preamble``, job table with controls, run row.

        The controls row holds ``control_leading`` (default: the Add button),
        ``control_extras``, the selection count, Remove Selected and Configure
        Selected Parameters. The ``Run Jobs`` box under the table holds the
        job-name prefix (when the widget has one) and the run buttons.
        """

        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(form_spacing())
        layout.addWidget(PageHeader(title, subtitle, trailing=self.project_defaults_strip))

        for widget in preamble:
            layout.addWidget(widget)
        layout.addWidget(self._kpoint_message)

        for table in self._all_tables():
            if not table.accessibleName():
                table.setAccessibleName(table_group_title)
        table_group = QGroupBox(table_group_title)
        table_layout = QVBoxLayout(table_group)
        table_layout.setContentsMargins(10, 8, 10, 8)
        table_layout.addWidget(table_view if table_view is not None else self._table)
        self._empty_rows_label: QLabel | None = None
        if self._EMPTY_ROWS_TEXT is not None:
            self._empty_rows_label = make_empty_state_label(self._EMPTY_ROWS_TEXT)
            table_layout.addWidget(self._empty_rows_label, 1)
            self._refresh_empty_rows_state()

        control_row = QHBoxLayout()
        leading = control_leading if control_leading is not None else self._add_row_button
        if leading is not None:
            control_row.addWidget(leading)
        for widget in control_extras:
            control_row.addWidget(widget)
        control_row.addStretch(1)
        control_row.addWidget(self._selection_count_label)
        control_row.addWidget(self._remove_selected_button)
        control_row.addWidget(self._batch_configure_button)
        table_layout.addLayout(control_row)

        layout.addWidget(table_group, 1)
        layout.addWidget(
            run_jobs_box(
                (self._run_local_button, self._run_cluster_button),
                name_prefix=self._name_prefix,
                below=() if self._name_prefix_warning is None else (self._name_prefix_warning,),
            )
        )

    def _connect_signals(self) -> None:
        for table in self._all_tables():
            table.itemChanged.connect(self._on_table_item_changed)
            table.setToolTip(self._TABLE_TOOLTIP)
            # A right-click makes the rows under it the selection in that
            # table, so the run/configure/remove entries reuse the
            # selection-based handlers. Each table binds its own menu with the
            # table captured: it acts on the rows it was raised over.
            core_actions = standard_row_actions(
                status_for_row=lambda row, bound=table: self._row_status(row, table=bound),
                run_local=lambda _rows: self._run_local_selected_rows(),
                run_cluster=lambda _rows: self._run_cluster_selected_rows(),
                cancel=lambda rows, bound=table: self.cancel_requested.emit(
                    self._submission_keys_at_rows(rows, table=bound)
                ),
                inspect=lambda rows, bound=table: self.inspect_failed_requested.emit(
                    self._submission_keys_at_rows(rows, table=bound)
                ),
                configure=lambda _rows: self._configure_selected_rows(),
                remove=lambda _rows, bound=table: self._delete_selected_rows(bound),
                confirm_parent=self,
            )
            # The count label and run/remove buttons are shared by every table;
            # whichever is on show drives them.
            wiring = wire_job_table(
                table,
                key_for_row=lambda row, bound=table: self._labelled_key_at_row(row, table=bound),
                actions=(
                    *core_actions,
                    *self._extra_row_actions(),
                    *self.job_files_menu.row_actions(self),
                ),
                count_label=self._selection_count_label,
                run_local_button=self._run_local_button,
                run_cluster_button=self._run_cluster_button,
                selection_buttons=(self._remove_selected_button,),
                on_selection_changed=lambda: self._refresh_batch_button_state(),
                status_for_row=lambda row, bound=table: self._row_status(row, table=bound),
                is_active=lambda bound=table: self._active_table() is bound,
            )
            self._selection_feedbacks.append(wiring.feedback)

        if self._add_row_button is not None:
            self._add_row_button.clicked.connect(
                guard_action("adding a job", lambda: self._add_row(), parent=self)
            )
        if self._name_prefix is not None:
            self._name_prefix.textChanged.connect(lambda *_: self._on_name_prefix_changed())
        self._batch_configure_button.clicked.connect(
            guard_action(
                "configuring selected rows", lambda: self._configure_selected_rows(), parent=self
            )
        )
        self._remove_selected_button.clicked.connect(
            guard_action("removing rows", lambda: self._delete_selected_rows(), parent=self)
        )
        self._run_local_button.clicked.connect(
            guard_action("running local jobs", lambda: self._run_local_selected_rows(), parent=self)
        )
        self._run_cluster_button.clicked.connect(
            guard_action(
                "running cluster jobs", lambda: self._run_cluster_selected_rows(), parent=self
            )
        )

    # -- Project state pushed in -------------------------------------------------

    def set_host_lattice(self, lattice_vectors: list[list[float]] | None) -> None:
        self._supercells.set_host_lattice(lattice_vectors)
        self._normalize_all_row_parameter_values()
        self._refresh_all_rows()

    def set_runtime_states(self, states: Mapping[str, Any]) -> None:
        self._runtime_states = {str(key): state for key, state in states.items()}
        self._refresh_all_rows()

    def set_supercell_options(self, options: list[dict[str, object]]) -> None:
        self._supercells.set_options(options)
        self._refresh_all_rows()

    def sync_supercell_matrices(self, ui_state: Mapping[str, Any] | None) -> None:
        """Apply updated ``supercell_matrix`` values from ``ui_state`` to draft row matrices."""

        if not isinstance(ui_state, Mapping):
            return
        try:
            form_key = ROW_SUPERCELL_FORM_KEYS.get(WorkflowStage(self._WORKFLOW_STAGE))
        except ValueError:
            return
        if form_key is None:
            return
        form = ui_state.get(form_key)
        if not isinstance(form, Mapping):
            return
        raw_rows = form.get("rows")
        if not isinstance(raw_rows, list):
            return
        entries = list(self._row_entries())
        if len(raw_rows) != len(entries):
            return
        changed = False
        for entry, raw_row in zip(entries, raw_rows, strict=True):
            if not isinstance(raw_row, Mapping) or "supercell_matrix" not in raw_row:
                continue
            if self._row_is_read_only(entry.row_id):
                continue
            if not self._row_is_editable(entry.row_id) and not (
                self._SYNCS_LOCKED_DRAFT_SUPERCELL
                and self._row_uses_recorded_settings(entry.row_id)
            ):
                continue
            matrix = coerce_supercell_matrix(raw_row.get("supercell_matrix"))
            if self._supercells.matrices.get(entry.row_id) != matrix:
                self._supercells.matrices[entry.row_id] = matrix
                changed = True
        if changed:
            self._normalize_all_row_parameter_values()
            self._refresh_all_rows()
            self._emit_state()

    def set_parameter_species_options(self, species_options: Sequence[str]) -> None:
        self._parameter_species_options = tuple(
            dict.fromkeys(option for item in species_options if (option := str(item).strip()))
        )

    def row_supercell_matrix(self, row_id: int) -> SupercellMatrix | None:
        return self._supercells.matrices.get(int(row_id))

    def set_row_supercell(
        self,
        row_id: int,
        matrix: SupercellMatrix | None,
        *,
        message: str | None = None,
    ) -> None:
        self._supercells.matrices[int(row_id)] = matrix
        location = self._row_location_for_id(int(row_id))
        if location is not None:
            table, row = location
            self._refresh_row(row, table=table)
        self._supercells.update_kpoint_message(int(row_id), message)
        self._emit_state()

    def clear_kpoint_message(self) -> None:
        self._kpoint_message.hide()
        self._kpoint_message.setText("")

    # -- Row lookup ------------------------------------------------------------

    def _row_id_at(self, row: int, *, table: QTableWidget | None = None) -> int | None:
        item = (table or self._table).item(row, self._LABEL_COLUMN)
        if item is None:
            return None
        try:
            return int(item.data(Qt.ItemDataRole.UserRole))
        except (TypeError, ValueError):
            return None

    def _label_at_row(self, row: int, *, table: QTableWidget | None = None) -> str:
        item = (table or self._table).item(row, self._LABEL_COLUMN)
        return item.text().strip() if item is not None else ""

    def _row_location_for_id(self, row_id: int) -> tuple[QTableWidget, int] | None:
        for table in self._all_tables():
            for row in range(table.rowCount()):
                if self._row_id_at(row, table=table) == int(row_id):
                    return table, row
        return None

    def _row_location_for_key(self, key: str) -> tuple[QTableWidget, int] | None:
        for table in self._all_tables():
            for row in range(table.rowCount()):
                if (
                    self._label_at_row(row, table=table)
                    and self._submission_key_at_row(row, table=table) == key
                ):
                    return table, row
        return None

    def _row_entries(self) -> Iterator[RowEntry]:
        for table in self._all_tables():
            for row in range(table.rowCount()):
                row_id = self._row_id_at(row, table=table)
                if row_id is not None:
                    yield RowEntry(table, row, row_id, self._label_at_row(row, table=table))

    def _submission_keys_at_rows(self, rows: Sequence[int], *, table: QTableWidget) -> list[str]:
        return [
            self._submission_key_at_row(row, table=table)
            for row in rows
            if self._label_at_row(row, table=table)
        ]

    def _labelled_key_at_row(self, row: int, *, table: QTableWidget | None = None) -> str | None:
        """Return the row's submission key, or ``None`` for an unlabeled row."""

        if not self._label_at_row(row, table=table):
            return None
        return self._submission_key_at_row(row, table=table)

    def _row_status(self, row: int, *, table: QTableWidget | None = None) -> str:
        return workflow_row_status_text(table or self._table, row, self._STATUS_COLUMN)

    def _new_row_label(self, number: int | None = None, *, skip_held: bool = False) -> str:
        """Return the label ``number`` gives; without one, the first the table has no row with.

        The count starts after the table's rows, so Add job never repeats a
        label or collides with an existing row's normalised CASTEP seed name.
        ``skip_held`` (Add job) checks normalised seed-name collisions against
        the table and existing jobs (:meth:`_label_is_taken`); a restored row
        without a label (``skip_held=False``) only avoids exact repeats in the
        table, so it gets back the exact label its job is bound under.
        """

        if number is not None:
            return self._ROW_LABEL_TEMPLATE.format(number=int(number))
        number = self._table.rowCount() + 1
        if skip_held:
            while self._label_is_taken(
                label := self._ROW_LABEL_TEMPLATE.format(number=number),
                table=self._table,
                skip_held=True,
            ):
                number += 1
            return label
        taken = {self._label_at_row(row) for row in range(self._table.rowCount())}
        while (label := self._ROW_LABEL_TEMPLATE.format(number=number)) in taken:
            number += 1
        return label

    def _colliding_row_label(
        self, label: str, *, table: QTableWidget, exclude_row: int | None = None
    ) -> str | None:
        """Return the label of another row in ``table`` colliding with ``label``, or ``None``.

        Checks exact equality first and then normalised CASTEP seed-name
        equality (:func:`~mufinder.workflow.naming.labels_share_seed_name`).
        """

        if not label:
            return None
        normalized_match: str | None = None
        for other in range(table.rowCount()):
            if other == exclude_row:
                continue
            other_label = self._label_at_row(other, table=table)
            if other_label == label:
                return other_label
            if normalized_match is None and labels_share_seed_name(label, other_label):
                normalized_match = other_label
        return normalized_match

    def _colliding_bound_label(
        self,
        label: str,
        *,
        table: QTableWidget,
        ignore_key: str | None = None,
        moving_from: tuple[str, Any, Sequence[Any]] | None = None,
    ) -> str | None:
        """Return the label of a bound job in ``table``'s scope colliding with ``label``.

        No row need show that job: a project saved by an older build can keep
        a renamed row's old label bound. A row given a colliding label would
        share the job's key or CASTEP seed name, so a new or renamed row never
        takes it. The row remover (:meth:`set_row_remover`) knows the
        bindings; without one, no label is held.
        """

        if not label or self._row_remover is None:
            return None
        return self._row_remover.colliding_bound_label(
            self._key_for_label(label, table=table),
            ignore_key=ignore_key,
            moving_from=moving_from,
        )

    def _label_is_taken(self, label: str, *, table: QTableWidget, skip_held: bool = True) -> bool:
        """Return whether ``label`` collides with a row of ``table`` or (with ``skip_held``) a bound job."""

        return self._colliding_row_label(label, table=table) is not None or (
            skip_held and self._colliding_bound_label(label, table=table) is not None
        )

    # -- Runtime state and locking ---------------------------------------------

    def _runtime_state_at(self, row: int, *, table: QTableWidget) -> Any:
        state = self._runtime_states.get(self._submission_key_at_row(row, table=table))
        if state is None:
            state = self._runtime_states.get(self._label_at_row(row, table=table))
        return state

    def _runtime_status(self, runtime: Any) -> str:
        return (runtime.status if runtime is not None else "") or self._EMPTY_STATUS

    def _row_status_for_id(self, row_id: int) -> str:
        location = self._row_location_for_id(row_id)
        if location is None:
            return self._EMPTY_STATUS
        table, row = location
        return self._runtime_status(self._runtime_state_at(row, table=table))

    def _row_is_editable(self, row_id: int) -> bool:
        """Return whether the row's inline cells (supercell, row controls) may change."""

        if self._row_location_for_id(row_id) is None or self._row_is_read_only(row_id):
            return False
        return not workflow_row_is_locked(self._row_status_for_id(row_id))

    def _row_parameters_locked(self, row_ids: tuple[int, ...]) -> bool:
        return any(
            self._row_is_read_only(row_id)
            or workflow_row_is_locked(self._row_status_for_id(row_id))
            for row_id in row_ids
        )

    # -- Rows ------------------------------------------------------------------

    def _allocate_row_id(self) -> int:
        row_id = self._next_row_id
        self._next_row_id += 1
        self._supercells.matrices[row_id] = None
        self._row_parameter_values[row_id] = {}
        self._row_added_advanced[row_id] = set()
        return row_id

    @contextmanager
    def batch_updates(self) -> Iterator[None]:
        """Coalesce repeated normalisations and full-table refreshes inside the block.

        Suspends table painting while open; any deferred normalisation, row
        refresh and selection-feedback refresh run once as the outermost block
        exits.
        """

        self._batch_depth += 1
        previous_updates: list[tuple[QTableWidget, bool]] = []
        if self._batch_depth == 1:
            for table in self._all_tables():
                previous_updates.append((table, table.updatesEnabled()))
                table.setUpdatesEnabled(False)
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            self._batch_depth -= 1
            if self._batch_depth == 0:
                try:
                    if not failed:
                        if self._pending_normalize:
                            self._pending_normalize = False
                            self._normalize_all_row_parameter_values()
                        if self._pending_row_refresh:
                            self._pending_row_refresh = False
                            self._refresh_all_rows()
                        if self._pending_batch_button_refresh:
                            self._pending_batch_button_refresh = False
                            self._refresh_batch_button_state()
                finally:
                    self._pending_normalize = False
                    self._pending_row_refresh = False
                    self._pending_batch_button_refresh = False
                    for table, enabled in previous_updates:
                        table.setUpdatesEnabled(enabled)

    def _insert_row(
        self,
        row_id: int,
        label: str,
        *,
        table: QTableWidget | None = None,
        row: int | None = None,
    ) -> int:
        """Populate row ``row`` (or append a new row) for ``row_id`` in ``table`` and return its index."""

        target = table or self._table
        previous = target.blockSignals(True)
        try:
            if row is None:
                row = target.rowCount()
                target.insertRow(row)
            label_item = QTableWidgetItem(label)
            label_item.setData(Qt.ItemDataRole.UserRole, row_id)
            label_item.setData(_ACCEPTED_LABEL_ROLE, label.strip())
            target.setItem(row, self._LABEL_COLUMN, label_item)
            target.setCellWidget(
                row, self._SUPERCELL_COLUMN, self._supercells.create_combo(target, row_id)
            )
            set_workflow_table_item(target, row, self._STATUS_COLUMN, self._EMPTY_STATUS)
            self.create_row_cells(target, row, row_id)

            configure_button = SelectionSnapshotPushButton("Configure…", target)
            configure_button.propagates_to_selection = False
            configure_button.setSizePolicy(
                QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.Fixed
            )
            configure_button.clicked.connect(
                lambda _checked=False, btn=configure_button: run_guarded_action(
                    "configuring row parameters",
                    self._dispatch_row_action,
                    btn,
                    row_id,
                    "configure",
                    target,
                    parent=self,
                )
            )
            target.setCellWidget(row, self._CONFIGURE_COLUMN, configure_button)

            remove_button = SelectionSnapshotToolButton(target)
            remove_button.selection_snapshot_key = row_id
            remove_button.setIcon(icon("remove"))
            remove_button.setAutoRaise(True)
            remove_button.clicked.connect(
                lambda _checked=False, btn=remove_button: run_guarded_action(
                    "removing rows",
                    self._dispatch_row_action,
                    btn,
                    row_id,
                    "remove",
                    target,
                    parent=self,
                )
            )
            target.setCellWidget(row, self._REMOVE_COLUMN, remove_button)

            if not self._restoring_form_state:
                self._refresh_row(row, table=target)
        finally:
            target.blockSignals(previous)
        if not self._restoring_form_state:
            self._refresh_batch_button_state()
            self._refresh_name_prefix_warning()
        return row

    def _add_row(self) -> None:
        """Add a row with the next default label (the Add button)."""

        row_id = self._allocate_row_id()
        self._insert_row(row_id, self._new_row_label(skip_held=True))
        self._emit_state()

    def _set_float_item(
        self,
        row: int,
        column: int,
        value: float | None,
        *,
        formatter: str = ".8g",
        table: QTableWidget | None = None,
    ) -> None:
        text = "" if value is None else format(float(value), formatter)
        set_workflow_table_item(table or self._table, row, column, text)

    def _set_status_item(self, row: int, status: str, *, table: QTableWidget | None = None) -> None:
        target = table or self._table
        set_workflow_table_item(target, row, self._STATUS_COLUMN, status)
        item = target.item(row, self._STATUS_COLUMN)
        if item is not None:
            item.setForeground(status_brush(status))

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        """Re-apply palette-derived status colours across every table on a theme change."""

        super().changeEvent(event)
        if is_theme_change_event(event):
            self._reapply_row_status_colors()
            self._on_theme_reapplied()

    def _on_theme_reapplied(self) -> None:
        """Hook called after a palette/theme change refreshes status colours."""

    def _row_is_configured(self, row_id: int) -> bool:
        """Return whether ``row_id`` carries non-default row configuration."""

        return bool(self._row_parameter_values.get(row_id, {}))

    def _row_configure_tooltip_suffix(self, row_id: int, *, runtime: Any, status: str) -> str:
        """Return extra tooltip lines appended to a row's Configure button, or ``""``."""

        del row_id, runtime, status
        return ""

    def _reapply_row_status_colors(self) -> None:
        """Colour every Status cell across all tables with the current palette."""

        if not getattr(self, "_tables", None):
            return
        for table in self._all_tables():
            reapply_status_column_colors(table, self._STATUS_COLUMN)

    def _locked_runtime(self, runtime: Any) -> Any | None:
        if (
            runtime is not None
            and getattr(runtime, "ran_parameters", None) is not None
            and workflow_row_is_locked(self._runtime_status(runtime))
        ):
            return runtime
        return None

    def _locked_runtime_for_row(self, row_id: int, *, runtime: Any = _UNSET_RUNTIME) -> Any | None:
        """Return ``row_id``'s recorded runtime state when it locks the row."""

        if runtime is not _UNSET_RUNTIME:
            return self._locked_runtime(runtime)
        if not self._runtime_states:
            return None
        location = self._row_location_for_id(row_id)
        if location is None:
            return None
        table, row = location
        return self._locked_runtime(self._runtime_state_at(row, table=table))

    def _display_supercell_matrix(
        self, row_id: int, *, runtime: Any = _UNSET_RUNTIME
    ) -> tuple[bool, SupercellMatrix | None]:
        """Return ``(use_override, matrix)`` for ``row_id``'s supercell combo."""

        locked = self._locked_runtime_for_row(row_id, runtime=runtime)
        if locked is not None:
            return True, locked.ran_supercell_matrix
        return False, None

    def _added_advanced_for_row(self, row_id: int, *, runtime: Any = _UNSET_RUNTIME) -> set[str]:
        """Return the advanced parameter names shown for ``row_id``."""

        locked = self._locked_runtime_for_row(row_id, runtime=runtime)
        if locked is not None:
            return set(locked.ran_added_advanced)
        return set(self._row_added_advanced.get(row_id, set()))

    def _row_uses_recorded_settings(self, row_id: int, *, runtime: Any = _UNSET_RUNTIME) -> bool:
        """Return whether ``row_id`` shows recorded ran-with settings instead of its draft."""

        return self._locked_runtime_for_row(row_id, runtime=runtime) is not None

    def _refresh_row(self, row: int, *, table: QTableWidget | None = None) -> None:
        target = table or self._table
        row_id = self._row_id_at(row, table=target)
        if row_id is None:
            return
        runtime = self._runtime_state_at(row, table=target)
        status = self._runtime_status(runtime)
        read_only = self._row_is_read_only(row_id)
        locked = read_only or workflow_row_is_locked(status)
        supercell_combo = target.cellWidget(row, self._SUPERCELL_COLUMN)
        if isinstance(supercell_combo, QComboBox):
            use_override, matrix_override = self._display_supercell_matrix(row_id, runtime=runtime)
            self._supercells.populate_combo(
                supercell_combo,
                row_id,
                matrix_override=matrix_override,
                use_override=use_override,
            )

        label_item = target.item(row, self._LABEL_COLUMN)
        if label_item is not None:
            flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
            if not locked or (not read_only and self._repeat_may_be_renamed(row, table=target)):
                flags |= Qt.ItemFlag.ItemIsEditable
                label_item.setToolTip("")
            elif read_only:
                label_item.setToolTip(f"{label_item.text()}\n{self._READ_ONLY_ROW_TOOLTIP}")
            else:
                label_item.setToolTip(_LOCKED_LABEL_TOOLTIP)
            label_item.setFlags(flags)
            # A read-only row is marked by style rather than by text: the label
            # text is read back as the row's identity.
            font = label_item.font()
            font.setItalic(read_only)
            label_item.setFont(font)
        row_label = self._row_display_label(row, table=target)
        if isinstance(supercell_combo, QComboBox):
            supercell_combo.setEnabled(not locked)
            name_row_control(supercell_combo, "Supercell for", row_label)
            supercell_combo.setToolTip(
                "\n".join(
                    text
                    for text in (
                        supercell_combo.currentText(),
                        self._kpoint_tooltip(row_id, runtime=runtime),
                    )
                    if text
                )
            )
        remove_button = target.cellWidget(row, self._REMOVE_COLUMN)
        if isinstance(remove_button, QToolButton):
            name_row_control(remove_button, "Remove", row_label)
            remove_button.setEnabled(not read_only)
            remove_button.setToolTip(
                self._READ_ONLY_ROW_TOOLTIP if read_only else "Remove this row."
            )

        self._set_status_item(row, status, table=target)
        self.refresh_row_cells(target, row, row_id, runtime, status=status, locked=locked)

        configure_button = target.cellWidget(row, self._CONFIGURE_COLUMN)
        if isinstance(configure_button, QPushButton):
            name_row_control(configure_button, "Configure", row_label)
            style_workflow_configure_button(
                configure_button,
                workflow_label="CASTEP",
                configured=self._row_is_configured(row_id),
                locked=locked,
                noun=self._CONFIGURE_NOUN,
                used=True,
            )
            extra_tip = self._row_configure_tooltip_suffix(row_id, runtime=runtime, status=status)
            if extra_tip:
                base_tip = configure_button.toolTip().strip()
                configure_button.setToolTip(f"{base_tip}\n{extra_tip}" if base_tip else extra_tip)

    def _kpoint_tooltip(self, row_id: int, *, runtime: Any = _UNSET_RUNTIME) -> str:
        """Name the grid the project's k-point default gives a row, when it is rescaled."""

        row_values = self._row_parameter_values.get(row_id, {})
        if (
            self._row_is_read_only(row_id)
            or self._row_uses_recorded_settings(row_id, runtime=runtime)
            or has_kpoint_sampling(row_values)
        ):
            return ""
        return self._supercells.kpoint_adjustment_text(row_id)

    def _refresh_all_rows(self) -> None:
        if self._batch_depth > 0:
            self._pending_row_refresh = True
            return
        self._rows_by_label_cache = {}
        try:
            for table in self._all_tables():
                previous = table.blockSignals(True)
                try:
                    for row in range(table.rowCount()):
                        self._refresh_row(row, table=table)
                finally:
                    table.blockSignals(previous)
        finally:
            self._rows_by_label_cache = None
        self._refresh_name_prefix_warning()

    def _rows_labelled(self, label: str, *, table: QTableWidget) -> list[int]:
        """Return the rows of ``table`` labelled ``label``, in order."""

        cache = self._rows_by_label_cache
        rows_by_label = cache.get(id(table)) if cache is not None else None
        if rows_by_label is None:
            rows_by_label = {}
            for row in range(table.rowCount()):
                rows_by_label.setdefault(self._label_at_row(row, table=table), []).append(row)
            if cache is not None:
                cache[id(table)] = rows_by_label
        return rows_by_label.get(label, [])

    def _config_rows(self, rows: Sequence[int], label: str, *, table: QTableWidget) -> list[Any]:
        """Return ``rows`` of ``table`` as configuration rows labelled ``label``."""

        entries = tuple(
            RowEntry(table, row, row_id, label)
            for row in rows
            if (row_id := self._row_id_at(row, table=table)) is not None
        )
        return list(self.ownership_config_for_rows(entries).rows) if entries else []

    def _row_takes_jobs(self, row: int, label: str, *, table: QTableWidget) -> bool:
        """Return whether renaming the row, labelled ``label``, would take jobs with it.

        The other rows labelled ``label`` (a repeat in a saved form) keep their
        label; the remover's ``row_takes_jobs`` says whose jobs go.
        """

        if self._row_remover is None or not label:
            return False
        config_rows = self._config_rows([row], label, table=table)
        others = [other for other in self._rows_labelled(label, table=table) if other != row]
        return bool(config_rows) and self._row_remover.row_takes_jobs(
            self._key_for_label(label, table=table),
            config_rows[0],
            self._config_rows(others, label, table=table),
        )

    def _repeat_may_be_renamed(self, row: int, *, table: QTableWidget) -> bool:
        """Return whether a locked row that repeats another row's label may still be renamed.

        A saved form can hold two rows with one label, which share the jobs its
        key binds. When renaming this one would take none of them
        (``remover.row_takes_jobs``: the other row has the settings they ran
        with), it may take another label although a job locks it; the jobs
        stay with the other row.
        """

        label = self._label_at_row(row, table=table)
        if not label or not any(other != row for other in self._rows_labelled(label, table=table)):
            return False
        return self._row_remover is not None and not self._row_takes_jobs(row, label, table=table)

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() != self._LABEL_COLUMN:
            return
        if not self._accept_label_edit(item):
            return
        self._refresh_all_rows()
        self._emit_state()

    def _accept_label_edit(self, item: QTableWidgetItem) -> bool:
        """Keep a label edit, or refuse a label colliding with another row or an existing job.

        Rows are told apart by label and normalised CASTEP seed name within a
        table (one table per charge state on Muon Relaxations), so a repeat or
        seed-name collision is refused when it is typed, and so is a label an
        existing job still holds or collides with
        (:meth:`_colliding_bound_label`): the row keeps its label and a box
        says why. So is a blank label for a row whose rename would take jobs,
        which a blank row could not keep. An edit that stands takes the row's
        jobs to its new label (:meth:`_move_jobs_with_row`). Returns whether
        the edit stands.
        """

        table = item.tableWidget()
        label = item.text().strip()
        accepted = item.data(_ACCEPTED_LABEL_ROLE)
        if table is None or label == accepted:
            return True
        row = item.row()
        old_label = str(accepted or "")
        title, reason = "Duplicate label", None
        if label:
            length_problem = job_name_length_problem(self.job_seed_prefix(table=table), label)
            if length_problem is not None:
                title, reason = "Label too long", length_problem
            else:
                colliding_row = self._colliding_row_label(label, table=table, exclude_row=row)
                if colliding_row == label:
                    reason = f"Another row already has the job label '{label}'."
                elif colliding_row is not None:
                    reason = (
                        f"The label '{label}' uses the same CASTEP seed name as "
                        f"another row ('{colliding_row}')."
                    )
                else:
                    moving_from: tuple[str, Any, Sequence[Any]] | None = None
                    if old_label:
                        config_rows = self._config_rows([row], old_label, table=table)
                        if config_rows:
                            others = [
                                other
                                for other in self._rows_labelled(old_label, table=table)
                                if other != row
                            ]
                            moving_from = (
                                self._key_for_label(old_label, table=table),
                                config_rows[0],
                                self._config_rows(others, old_label, table=table),
                            )
                    colliding_bound = self._colliding_bound_label(
                        label, table=table, moving_from=moving_from
                    )
                    if colliding_bound == label:
                        reason = f"An existing job already has the job label '{label}'."
                    elif colliding_bound is not None:
                        reason = (
                            f"The label '{label}' uses the same CASTEP seed name as "
                            f"an existing job ('{colliding_bound}')."
                        )
        elif self._row_takes_jobs(row, old_label, table=table):
            # A blank row has no key, so its jobs could follow it nowhere.
            title, reason = "Invalid label", "Job labels must not be empty."
        if reason is not None:
            previous = table.blockSignals(True)
            try:
                item.setText(str(accepted or ""))
            finally:
                table.blockSignals(previous)
            # Read before the box takes the activation: a commit made by leaving
            # MuFinder for another application does not bring it back.
            was_active = self.window().isActiveWindow()
            kept = (
                f"The row keeps its label '{old_label}'." if old_label else "Its label stays blank."
            )
            QMessageBox.warning(self, title, f"{reason} {kept}")
            # The box opened while the cell editor was committing; once the
            # editor has closed, the table takes the focus back on that cell.
            QTimer.singleShot(0, self, lambda: self._focus_label_cell(item, activate=was_active))
            return False
        if old_label and label:
            self._move_jobs_with_row(row, old_label, label, table=table)
        previous = table.blockSignals(True)
        try:
            item.setData(_ACCEPTED_LABEL_ROLE, label)
        finally:
            table.blockSignals(previous)
        return True

    def _move_jobs_with_row(
        self, row: int, old_label: str, new_label: str, *, table: QTableWidget
    ) -> None:
        """Move the jobs ``old_label`` binds to ``new_label``: the renamed row keeps them.

        Through the remover's ``rename_row``, so the old label is free and the
        row's removal takes its jobs. Other rows that still have ``old_label``
        (a repeat in a saved form) are passed along: a job whose settings one
        of them has stays with the label.
        """

        remover = self._row_remover
        config_rows = self._config_rows([row], old_label, table=table)
        if remover is None or not config_rows:
            return
        others = [other for other in self._rows_labelled(old_label, table=table) if other != row]
        remover.rename_row(
            self._key_for_label(old_label, table=table),
            self._key_for_label(new_label, table=table),
            config_rows[0],
            self._config_rows(others, old_label, table=table),
        )

    def _focus_label_cell(self, item: QTableWidgetItem, *, activate: bool) -> None:
        """Give ``item``'s table the focus with ``item``'s label cell current."""

        if shiboken6.isValid(item) and (table := item.tableWidget()) is not None:
            focus_table_cell(table, table.row(item), self._LABEL_COLUMN, activate=activate)

    # -- Selection -------------------------------------------------------------

    def _selected_row_ids(self) -> tuple[int, ...]:
        table = self._active_table()
        return tuple(
            row_id
            for row in selected_table_rows(table)
            if (row_id := self._row_id_at(row, table=table)) is not None
        )

    def _selected_keys(self) -> list[str]:
        table = self._active_table()
        return self._submission_keys_at_rows(selected_table_rows(table), table=table)

    def _selected_or_all_keys(self) -> list[str]:
        table = self._active_table()
        rows = selected_table_rows(table) or tuple(range(table.rowCount()))
        return self._submission_keys_at_rows(rows, table=table)

    def select_rows_for_keys(self, keys: Collection[object]) -> bool:
        """Make the rows with ``keys`` the selection of every table; False when there are none.

        Rows can span tables (one per charge state); the first table holding one
        is left on show, and a table holding none loses any earlier selection.
        With no match at all, nothing changes.
        """

        rows_by_table = [
            (
                table,
                [
                    row
                    for row in range(table.rowCount())
                    if self._label_at_row(row, table=table)
                    and self._submission_key_at_row(row, table=table) in keys
                ],
            )
            for table in self._all_tables()
        ]
        if not any(rows for _table, rows in rows_by_table):
            return False
        # Reversed, so the first table with a match is revealed last.
        for table, rows in reversed(rows_by_table):
            if rows:
                select_and_reveal_table_rows(table, rows)
            else:
                table.clearSelection()
        return True

    def _refresh_empty_rows_state(self) -> None:
        if self._empty_rows_label is None:
            return
        has_rows = self._table.rowCount() > 0
        self._table.setVisible(has_rows)
        self._empty_rows_label.setVisible(not has_rows)

    def _refresh_batch_button_state(self) -> None:
        if self._batch_depth > 0:
            self._pending_batch_button_refresh = True
            return
        self._refresh_empty_rows_state()
        self._batch_configure_button.setEnabled(bool(self._selected_row_ids()))
        for feedback in self._selection_feedbacks:
            feedback.refresh()

    # -- Row actions -----------------------------------------------------------

    def _dispatch_row_action(
        self,
        widget: SelectionSnapshotPushButton | SelectionSnapshotToolButton,
        row_id: int,
        kind: str,
        table: QTableWidget,
    ) -> None:
        if kind == "configure":
            # A row's own Configure opens that row alone, whatever is selected;
            # the selection is configured from the batch button and the row menu.
            self._open_parameter_dialog((row_id,))
        elif kind == "remove":
            snapshot_keys = [
                key
                for row in widget.selection_snapshot_rows
                if (key := self._row_id_at(row, table=table)) is not None
            ]
            target_row_ids = resolve_target_keys(
                widget,
                clicked_key=row_id,
                snapshot_keys=snapshot_keys,
                eligibility=lambda _rid: True,
                parent=self,
                action="Remove",
                confirm_unprompted=lambda: self._confirm_removal((row_id,)),
                consequence=self._removal_consequence,
            )
            if target_row_ids:
                self._remove_rows_by_id(target_row_ids)

    def _configure_selected_rows(self) -> None:
        row_ids = self._selected_row_ids()
        if not row_ids:
            QMessageBox.information(self, "No rows selected", "Select one or more rows first.")
            return
        row_ids = self._configurable_row_ids(row_ids)
        if row_ids:
            self._open_parameter_dialog(row_ids)

    def _confirm_removal(
        self, row_ids: tuple[int, ...], *, parent: QWidget | None = None, note: str = ""
    ) -> bool:
        """Ask before removing ``row_ids``, over ``parent`` (the page by default).

        ``note`` ends the question's detail, after what the page says itself.
        """

        parent = parent or self
        if self._splits_a_repeated_label(row_ids):
            return False
        if self._row_remover is None:
            statuses = [self._row_status_for_id(row_id) for row_id in row_ids]
            submitted = sum(workflow_row_has_submitted_job(status) for status in statuses)
            return confirm_row_removal(parent, len(row_ids), submitted_count=submitted, note=note)
        # The row remover cancels the rows' queued or running jobs, and
        # counts them, since a row need not show its job.
        rows_by_key = self._first_row_per_key(row_ids)
        keys = list(rows_by_key)
        statuses = [
            self._runtime_status(self._runtime_state_at(entry.row, table=entry.table))
            for entry in rows_by_key.values()
        ]
        # A read-only row stays (it leaves through its own route), and so do its jobs.
        remover_note = self._row_remover.removal_note(
            list(
                self._first_row_per_key(
                    [row_id for row_id in row_ids if not self._row_is_read_only(row_id)]
                )
            )
        )
        return confirm_removal_with_jobs(
            parent,
            len(row_ids),
            statuses,
            self._row_remover.cancelled_job_count(keys),
            submitted_jobs=self._row_remover.submitted_job_count(keys),
            note=" ".join(part for part in (remover_note, note) if part),
        )

    def _removal_consequence(self, row_ids: Sequence[int]) -> str:
        """Say what removing ``row_ids`` cancels, removes off-screen or clears, for the scope question.

        Nothing for a removal that would be refused (it splits a repeated label),
        and nothing for a read-only row, which the removal leaves.
        """

        if self._row_remover is None or self._splits_a_repeated_label(row_ids, warn=False):
            return ""
        going = [row_id for row_id in row_ids if not self._row_is_read_only(row_id)]
        if not going:
            return ""
        rows_by_key = self._first_row_per_key(going)
        keys = list(rows_by_key)
        cancelling = self._row_remover.cancelled_job_count(keys)
        submitted_jobs = self._row_remover.submitted_job_count(keys)
        statuses = [
            self._runtime_status(self._runtime_state_at(entry.row, table=entry.table))
            for entry in rows_by_key.values()
        ]
        displayed_submitted = _displayed_submitted_count(statuses, cancelling)
        parts = [cancelled_jobs_text(cancelling)]
        if submitted_jobs > displayed_submitted:
            parts.append(submitted_jobs_text(submitted_jobs - cancelling))
        parts.append(self._row_remover.removal_note(keys))
        said = " ".join(part for part in parts if part)
        # It follows "With 'This row only', ", so a note that starts it starts in lower case.
        return said[:1].lower() + said[1:]

    def _delete_selected_rows(self, table: QTableWidget | None = None) -> None:
        target = table or self._active_table()
        if target.state() == QAbstractItemView.State.EditingState:
            return
        rows = selected_table_rows(target)
        if not rows and target.currentRow() >= 0:
            rows = (target.currentRow(),)
        row_ids = tuple(
            row_id for row in rows if (row_id := self._row_id_at(row, table=target)) is not None
        )
        if not row_ids or not self._confirm_removal(row_ids):
            return
        self._remove_rows_by_id(row_ids)

    def set_row_remover(self, remover: LabelledRowRemover) -> None:
        """Remove labelled rows through ``remover`` instead of on their own.

        A confirmed removal's labelled rows stay listed and their keys, in
        table order, go to ``remover.remove_keys`` (a controller's
        ``remove_keys``), which drops each row that goes with
        :meth:`remove_rows_for_keys`. A row it does not drop stays as it was,
        so a removal cancelled at a question leaves the table untouched.
        ``remove_requested`` is then not emitted. The confirmation says how
        many jobs the removal cancels (``remover.cancelled_job_count``), and
        a new or renamed row never takes a label colliding with a key
        ``remover.colliding_bound_label`` finds (:meth:`_colliding_bound_label`).
        """

        self._row_remover = remover

    def _first_row_per_key(self, row_ids: Sequence[int]) -> dict[str, RowEntry]:
        """Return each labelled key of ``row_ids``, with the first row entry that has it."""

        # One pass over the tables, not one per row: the scope question asks this
        # of every selected row before it opens.
        locations: dict[int, RowEntry] = {}
        for entry in self._row_entries():
            locations.setdefault(entry.row_id, entry)
        first_by_key: dict[str, RowEntry] = {}
        for row_id in row_ids:
            location = locations.get(int(row_id))
            if location is None:
                continue
            key = self._labelled_key_at_row(location.row, table=location.table)
            if key is not None:
                first_by_key.setdefault(key, location)
        return first_by_key

    def _splits_a_repeated_label(self, row_ids: Sequence[int], *, warn: bool = True) -> bool:
        """Refuse a removal that takes some but not all rows of one label; say so.

        A table refuses a repeated label when it is typed, but a loaded form
        may hold one. Its rows share one job, which a removal of one of them
        would take from the other. A read-only row never goes this way, so it
        counts as one left. ``warn=False`` only checks, without the warning.
        """

        going = {row_id for row_id in row_ids if not self._row_is_read_only(row_id)}
        kept = {
            key
            for entry in self._row_entries()
            if entry.row_id not in going
            and (key := self._labelled_key_at_row(entry.row, table=entry.table)) is not None
        }
        split = [
            entry.label
            for key, entry in self._first_row_per_key(sorted(going)).items()
            if key in kept
        ]
        if split and warn:
            QMessageBox.warning(
                self,
                "Duplicate label",
                f"Another row also has the job label '{split[0]}'. "
                "Rename one of them, or remove them together.",
            )
        return bool(split)

    def _remove_rows_by_id(self, row_ids: tuple[int, ...]) -> None:
        """Remove the rows ``row_ids``, then put the focus on the table.

        With a row remover (:meth:`set_row_remover`) the labelled rows go
        through it, and the unlabelled ones (with no job behind them) go with
        the first rows it drops; the remover counts them among the rows being
        removed. Otherwise ``remove_requested`` announces the labelled rows and
        every row goes.
        """

        if self._splits_a_repeated_label(row_ids):
            return
        removable: list[int] = []
        going: dict[str | None, list[int]] = {}
        for row_id in self._removable_row_ids(tuple(row_ids)):
            location = self._row_location_for_id(row_id)
            if location is None:
                continue
            table, row = location
            key = self._labelled_key_at_row(row, table=table)
            going.setdefault(key, []).append(row_id)
            removable.append(row_id)
        # One per labelled row: a saved repeat's rows share a key, which goes once.
        removed_keys = [key for key, ids in going.items() if key is not None for _id in ids]
        if not removable:
            return
        table, first_row = min(
            (location for row_id in removable if (location := self._row_location_for_id(row_id))),
            key=lambda location: location[1],
        )
        rows_before = table.rowCount()
        if removed_keys and self._row_remover is not None:
            self._rows_going = going
            try:
                # The unlabelled rows, with no job of their own, go with the first that does.
                self._row_remover.remove_keys(removed_keys, rows_alongside=len(going.get(None, [])))
            finally:
                self._rows_going = None
        else:
            if removed_keys:
                self.remove_requested.emit(list(dict.fromkeys(removed_keys)))
            self._drop_rows(removable)
        if table.rowCount() < rows_before:
            focus_table_after_removal(table, first_row)

    def remove_rows_for_keys(self, keys: Collection[str]) -> None:
        """Drop the labelled rows whose keys are ``keys``.

        For the row remover (:meth:`set_row_remover`), once their jobs and
        files are dealt with: during its removal only the rows that removal
        named go (a row repeating a key stays), with its unlabelled rows.
        Otherwise every labelled row with one of ``keys``, in every table.
        """

        wanted = {str(key) for key in keys}
        going = self._rows_going
        if going is not None:
            row_ids = [row_id for key in wanted for row_id in going.pop(key, [])]
            row_ids.extend(going.pop(None, []))
        else:
            row_ids = [
                entry.row_id
                for entry in self._row_entries()
                if entry.label
                and self._submission_key_at_row(entry.row, table=entry.table) in wanted
            ]
        self._drop_rows(row_ids)

    def _drop_rows(self, row_ids: Sequence[int]) -> None:
        dropped = False
        for row_id in row_ids:
            location = self._row_location_for_id(row_id)
            if location is None:
                continue
            table, row = location
            table.removeRow(row)
            self._forget_row(row_id)
            dropped = True
        if dropped:
            self._refresh_all_rows()
            self._refresh_batch_button_state()
            self._emit_state()

    # -- Parameters ------------------------------------------------------------

    def _pinned_params(self) -> dict[str, object]:
        return {"task": infer_task(self._WORKFLOW_STAGE), **self._PINNED_PARAMS}

    def _common_params_for_rows(self, row_ids: tuple[int, ...]) -> dict[str, object]:
        if not row_ids:
            return dict(self._default_params)
        effective_rows = [self._effective_params_for_row(row_id) for row_id in row_ids]
        common = shared_parameter_values(effective_rows)
        common.update(self._pinned_params())
        if any(
            self._row_is_read_only(row_id) or self._row_uses_recorded_settings(row_id)
            for row_id in row_ids
        ):
            # No pre-fill for a read-only row or one displaying recorded
            # ran-with settings: the suggested spacing comes from the project
            # reference, not from what the row's run used, and the read-only
            # dialog reports only what the run did use.
            return common
        # Configure-dialog seeding only: pre-fill inactive members of the
        # kpoint_mp_grid / kpoint_mp_spacing / kpoints_list group so the editor
        # for whichever radio the user toggles to shows a value derived from
        # the project default. Only seed kpoint_mp_grid when every selected row
        # shares the same default grid so multi-cell edits never turn one row's
        # rescaled grid into an override for another. The dialog drops inactive
        # choices in collect_values(), so this never reaches the rendered .cell
        # or validation.
        all_grid = all(row.get("kpoint_mp_grid") is not None for row in effective_rows)
        all_spacing = all(row.get("kpoint_mp_spacing") is not None for row in effective_rows)
        any_grid = any(row.get("kpoint_mp_grid") is not None for row in effective_rows)
        any_spacing = any(row.get("kpoint_mp_spacing") is not None for row in effective_rows)
        any_list = any(row.get("kpoints_list") is not None for row in effective_rows)
        if not all_spacing and (any_grid or any_list) and common.get("kpoint_mp_spacing") is None:
            suggested_spacing = self._supercells.suggested_spacing()
            if suggested_spacing is not None:
                common["kpoint_mp_spacing"] = suggested_spacing
        if not all_grid and (any_spacing or any_list) and common.get("kpoint_mp_grid") is None:
            default_grids = {
                self._draft_params_for_row(row_id, {}).get("kpoint_mp_grid") for row_id in row_ids
            }
            if len(default_grids) == 1:
                suggested_grid = next(iter(default_grids))
                if suggested_grid is not None:
                    common["kpoint_mp_grid"] = suggested_grid
        return common

    def _dialog_row_names(self, row_ids: tuple[int, ...]) -> list[str]:
        """Name the rows with ``row_ids``, in that order, as the parameter dialog does.

        A row is named by its label in single quotes (``'relax_1'``), with
        whatever the page adds after it; one whose label is blank by its place
        in its table (``row 3``). The tables are read once.
        """

        wanted = {int(row_id) for row_id in row_ids}
        names = {
            entry.row_id: self._row_display_label(entry.row, table=entry.table, quoted=True)
            for entry in self._row_entries()
            if entry.row_id in wanted
        }
        return [names[int(row_id)] for row_id in row_ids if int(row_id) in names]

    def _dialog_intro_text(self, names: Sequence[str], *, every: bool = False) -> str:
        line = included_rows_text(self._DIALOG_ROW_NOUN, names, every=every)
        return "\n".join(part for part in (line, self._DIALOG_INTRO) if part)

    def _row_default_overrides(self, row_id: int) -> dict[str, object]:
        """Return defaults the workflow applies to ``row_id`` unless it says otherwise."""

        del row_id
        return {}

    def _dialog_default_overrides(self, row_ids: tuple[int, ...]) -> dict[str, object]:
        """Return spec default overrides shared by every row in ``row_ids``."""

        return shared_parameter_values(self._row_default_overrides(row_id) for row_id in row_ids)

    def _has_parameter_dialog_extras(self, row_ids: tuple[int, ...]) -> bool:
        """Return whether this workflow attaches extra controls to the row ParameterDialog."""

        del row_ids
        return False

    def _attach_parameter_dialog_extras(
        self,
        dialog: ParameterDialog,
        row_ids: tuple[int, ...],
        *,
        read_only: bool,
    ) -> Any:
        """Attach workflow-specific controls to ``dialog`` and return an opaque handle."""

        del dialog, row_ids, read_only
        return None

    def _apply_parameter_dialog_extras(self, handle: Any, row_ids: tuple[int, ...]) -> None:
        """Apply workflow-specific controls from ``handle`` after ``dialog`` is accepted."""

        del handle, row_ids

    def _snapshot_parameter_dialog_extras(self, handle: Any) -> Any:
        """Read widget values out of ``handle`` before ``dialog.deleteLater()``."""

        return handle

    def _open_parameter_dialog(
        self, row_ids: tuple[int, ...], *, parent: QWidget | None = None
    ) -> bool:
        """Open the parameter dialog for ``row_ids``; return whether it was accepted.

        ``parent`` parents the dialog, the page by default.
        """

        names = self._dialog_row_names(row_ids)
        read_only = self._row_parameters_locked(row_ids)
        has_extras = self._has_parameter_dialog_extras(row_ids)
        row_defaults = {row_id: self._draft_params_for_row(row_id, {}) for row_id in row_ids}
        request = RowParameterRequest(
            specs=with_parameter_defaults(self._specs, self._dialog_default_overrides(row_ids)),
            workflow_stage=self._WORKFLOW_STAGE,
            subject=self._DIALOG_SUBJECT,
            values=self._common_params_for_rows(row_ids),
            row_values={row_id: self._effective_params_for_row(row_id) for row_id in row_ids},
            row_advanced={row_id: self._added_advanced_for_row(row_id) for row_id in row_ids},
            sanitize=lambda values: sanitize_parameter_mapping(values, self._specs_by_name),
            locked_values=self._dialog_locked_values(row_ids),
            read_only=read_only,
            intro_text=self._dialog_intro_text(names),
            intro_full_text=self._dialog_intro_text(names, every=True),
            species_options=self._parameter_species_options,
            row_defaults=row_defaults,
            attach_extras=(
                (
                    lambda dialog: self._attach_parameter_dialog_extras(
                        dialog, row_ids, read_only=read_only
                    )
                )
                if has_extras
                else None
            ),
            snapshot_extras=(self._snapshot_parameter_dialog_extras if has_extras else None),
        )
        result = run_row_parameter_dialog(request, parent=parent or self)
        if result is None:
            return False
        for row_id, values in result.row_values.items():
            # A parameter reset to the row's default is no longer the row's own.
            self._row_parameter_values[row_id] = {
                name: value
                for name, value in self._row_parameter_values.get(row_id, {}).items()
                if name not in result.reset_names
            }
            self._row_parameter_values[row_id] = {
                name: value
                for name, value in self._stored_row_values(row_id, values).items()
                if name not in result.reset_names or value != row_defaults[row_id].get(name)
            }
            self._row_added_advanced[row_id] = result.row_advanced[row_id]
        if result.extras is not None:
            self._apply_parameter_dialog_extras(result.extras, row_ids)
        self._refresh_all_rows()
        self._emit_state()
        return True

    # -- One row by its key, for a page that drives it from elsewhere -----------

    def _row_id_for_key(self, key: object) -> int | None:
        location = self._row_location_for_key(str(key))
        return None if location is None else self._row_id_at(location[1], table=location[0])

    def has_row(self, key: object) -> bool:
        """Whether the page lists a labelled row with submission key ``key``."""

        return self._row_id_for_key(key) is not None

    def configure_row(self, key: object, *, parent: QWidget | None = None) -> bool:
        """Open row ``key``'s parameter dialog, as its own ``Configure…`` button does.

        The same dialog, read-only for a row whose job is queued, running or
        completed; ``parent`` parents it (the page by default). Returns whether
        it was accepted, which stores the row's parameters as the button does;
        ``False`` for a row the page does not list.
        """

        row_id = self._row_id_for_key(key)
        if row_id is None:
            return False
        return self._open_parameter_dialog((row_id,), parent=parent)

    def remove_row(self, key: object, *, parent: QWidget | None = None, note: str = "") -> bool:
        """Remove row ``key`` as its own remove button does, after the same confirmation.

        The question shows over ``parent`` (the page by default) and its detail
        ends with ``note``. Returns whether the row is gone; ``False`` for a row
        the page does not list, or a removal declined at a question.
        """

        row_id = self._row_id_for_key(key)
        if row_id is None or not self._confirm_removal((row_id,), parent=parent, note=note):
            return False
        self._remove_rows_by_id((row_id,))
        return not self.has_row(key)

    def submission_config(self, keys: Sequence[object]) -> object | None:
        """The configuration to submit ``keys`` with, after the checks ``Run`` makes.

        Each failed check warns, as running the selection does, and returns ``None``.
        """

        return self._build_config_or_warn(target_keys=[str(key) for key in keys])

    # -- Config and submission ---------------------------------------------------

    def _build_config_or_warn(self, *, target_keys: Collection[str] | None = None) -> object | None:
        if not any(table.rowCount() for table in self._all_tables()):
            QMessageBox.warning(self, "No jobs", self._NO_ROWS_MESSAGE)
            return None
        task = str(self._pinned_params()["task"])
        rows: list[RowEntry] = []
        seen: set[str] = set()
        seen_seeds: dict[tuple[int, str], tuple[RowEntry, bool]] = {}
        target_set = set(target_keys) if target_keys is not None else None
        for entry in self._row_entries():
            if not entry.label:
                QMessageBox.warning(self, "Invalid label", "Job labels must not be empty.")
                return None
            key = self._submission_key_at_row(entry.row, table=entry.table)
            if key in seen:
                name = self._row_display_label(entry.row, table=entry.table)
                QMessageBox.warning(self, "Duplicate label", f"Duplicate job label '{name}'.")
                return None
            seen.add(key)
            # A read-only row describes a run that already happened and is
            # never submitted, so validating it against today's schema or seed
            # rules could only block the runnable rows.
            if not self._row_is_read_only(entry.row_id):
                entry_locked = workflow_row_is_locked(
                    self._row_status(entry.row, table=entry.table)
                )
                in_target = target_set is None or key in target_set
                if not entry_locked and in_target:
                    prefix = self.job_seed_prefix(table=entry.table)
                    if self._name_prefix is not None:
                        if (prefix_problem := job_name_length_problem(prefix)) is not None:
                            QMessageBox.warning(
                                self,
                                "Job name too long",
                                f"{prefix_problem} Shorten the job name prefix before running.",
                            )
                            return None
                    length_problem = job_name_length_problem(prefix, entry.label)
                    if length_problem is not None:
                        current_name = self._row_display_label(
                            entry.row, table=entry.table, quoted=True
                        )
                        hint = (
                            "Shorten the row label or job name prefix before running."
                            if self._name_prefix is not None
                            else "Shorten the row label before running."
                        )
                        QMessageBox.warning(
                            self,
                            "Job name too long",
                            f"Row {current_name}: {length_problem} {hint}",
                        )
                        return None
                seed_key = (id(entry.table), normalized_seed_label(entry.label))
                if seed_key in seen_seeds:
                    first, first_locked = seen_seeds[seed_key]
                    # Two locked (completed or active) legacy rows cannot be
                    # edited in place and are not submitted as new runs; allow
                    # them to coexist so unrelated valid rows can still run.
                    if not (first_locked and entry_locked):
                        current_name = self._row_display_label(
                            entry.row, table=entry.table, quoted=True
                        )
                        first_name = self._row_display_label(
                            first.row, table=first.table, quoted=True
                        )
                        QMessageBox.warning(
                            self,
                            "Duplicate label",
                            f"The job label {current_name} uses the same CASTEP seed name as {first_name}.",
                        )
                        return None
                else:
                    seen_seeds[seed_key] = (entry, entry_locked)
                # Locked (active/completed) rows are never submitted, so keep
                # their recorded on-disk parameters out of submission validation
                # and validate only runnable rows' draft parameters.
                if not entry_locked:
                    values = self._draft_params_for_row(entry.row_id)
                    try:
                        errors = validate_gui_values(
                            values,
                            self._specs_by_name,
                            task=task,
                            check_geometry_iterations=in_target,
                        )
                    except ValueError as exc:
                        errors = [str(exc)]
                    if errors:
                        QMessageBox.warning(
                            self,
                            "Invalid parameters",
                            f"Row '{entry.label}':\n" + "\n".join(errors),
                        )
                        return None
            rows.append(entry)
        # Refuse an unlocked row whose restored label collides with a hidden
        # bound job in a definition (no visible row shows that label).
        if self._row_remover is not None:
            unlocked = [
                (entry, self._key_for_label(entry.label, table=entry.table))
                for entry in rows
                if not self._row_is_read_only(entry.row_id)
                and not workflow_row_is_locked(self._row_status(entry.row, table=entry.table))
            ]
            batch_collision = getattr(self._row_remover, "first_colliding_bound_label", None)
            if callable(batch_collision):
                hit = batch_collision([key for _entry, key in unlocked])
                if hit is not None:
                    hit_key, colliding_bound = hit
                    hit_entry = next(entry for entry, key in unlocked if key == hit_key)
                    current_name = self._row_display_label(
                        hit_entry.row, table=hit_entry.table, quoted=True
                    )
                    QMessageBox.warning(
                        self,
                        "Duplicate label",
                        f"The job label {current_name} uses the same CASTEP seed name as "
                        f"an existing job ('{colliding_bound}').",
                    )
                    return None
            else:
                for entry, own_key in unlocked:
                    colliding_bound = self._colliding_bound_label(
                        entry.label, table=entry.table, ignore_key=own_key
                    )
                    if colliding_bound is not None:
                        current_name = self._row_display_label(
                            entry.row, table=entry.table, quoted=True
                        )
                        QMessageBox.warning(
                            self,
                            "Duplicate label",
                            f"The job label {current_name} uses the same CASTEP seed name as "
                            f"an existing job ('{colliding_bound}').",
                        )
                        return None
        return self.config_for_rows(tuple(rows))

    def _run_local_selected_rows(self) -> None:
        self._submit_selected_rows(self.submit_local_requested)

    def _run_cluster_selected_rows(self) -> None:
        self._submit_selected_rows(self.submit_cluster_requested)

    def note_configure_failed(self) -> None:
        """Record that the synchronous ``configure_requested`` handler rejected the config."""

        self._configure_failed = True

    def _submit_selected_rows(self, signal: Any) -> None:
        keys = self._selected_or_all_keys()
        config = self.submission_config(keys)
        if config is None:
            return
        if not keys:
            QMessageBox.information(self, "No jobs selected", "Select one or more rows first.")
            return
        self._configure_failed = False
        self.configure_requested.emit(config)
        if self._configure_failed:
            return
        signal.emit(keys)
        self._emit_state()

    # -- Form state ------------------------------------------------------------

    def _on_name_prefix_changed(self) -> None:
        self._refresh_name_prefix_warning()
        self._emit_state()

    def _refresh_name_prefix_warning(self) -> None:
        if self._name_prefix is None or self._name_prefix_warning is None:
            return
        prefix = self.job_seed_prefix(table=self._table)
        warning = ""
        if (prefix_problem := job_name_length_problem(prefix)) is not None:
            warning = f"{prefix_problem} Shorten the job name prefix before running."
        else:
            for entry in self._row_entries():
                if (
                    not entry.label
                    or self._row_is_read_only(entry.row_id)
                    or workflow_row_is_locked(self._row_status(entry.row, table=entry.table))
                ):
                    continue
                if (row_problem := job_name_length_problem(prefix, entry.label)) is not None:
                    row_name = self._row_display_label(entry.row, table=entry.table, quoted=True)
                    warning = (
                        f"Row {row_name}: {row_problem} "
                        "Shorten the job name prefix or row label before running."
                    )
                    break
        self._name_prefix_warning.setText(warning)
        self._name_prefix_warning.setAccessibleName(warning)
        self._name_prefix_warning.setVisible(bool(warning))

    def _name_prefix_text(self) -> str:
        if self._name_prefix is None:
            return ""
        return self._name_prefix.text().strip() or str(self._NAME_PREFIX_DEFAULT or "")

    def _set_name_prefix(self, text: str) -> None:
        if self._name_prefix is None:
            return
        previous = self._name_prefix.blockSignals(True)
        self._name_prefix.setText(text)
        self._name_prefix.blockSignals(previous)
        if not self._restoring_form_state:
            self._refresh_name_prefix_warning()

    def _supercell_matrix_state(self, row_id: int) -> list[list[int]] | None:
        matrix = self._supercells.matrices.get(row_id)
        return [list(line) for line in matrix] if matrix is not None else None

    def _restore_row_fields(
        self,
        row_id: int,
        entry: Mapping[str, object],
        *,
        params_key: str,
        keep_unknown: bool = False,
    ) -> None:
        """Restore a persisted row's supercell, parameter values and advanced names."""

        self._supercells.matrices[row_id] = coerce_supercell_matrix(entry.get("supercell_matrix"))
        params = entry.get(params_key, {})
        if isinstance(params, dict):
            self._row_parameter_values[row_id] = sanitize_parameter_mapping(
                {str(name): value for name, value in params.items()},
                self._specs_by_name,
                keep_unknown=keep_unknown,
            )
        added = entry.get("added_advanced", [])
        if isinstance(added, list):
            self._row_added_advanced[row_id] = {name for name in added if isinstance(name, str)}

    def _clear_rows(self) -> None:
        for row_id in tuple(self._row_parameter_values):
            self._forget_row(row_id)
        for table in self._all_tables():
            table.setRowCount(0)
        self._supercells.matrices.clear()
        self._next_row_id = 1

    @contextmanager
    def _restoring_form(self) -> Iterator[None]:
        """Rebuild every row from persisted state without emitting state.

        Clears the rows first; afterwards re-normalises the stored values,
        refreshes the rows, and emits the restored state once.
        """

        self._restoring_form_state = True
        previous = [table.blockSignals(True) for table in self._all_tables()]
        with self.batch_updates():
            try:
                self._clear_rows()
                yield
                self._pending_normalize = False
                self._normalize_all_row_parameter_values_now()
                self._pending_row_refresh = True
                self._pending_batch_button_refresh = True
            finally:
                for table, blocked in zip(self._all_tables(), previous, strict=True):
                    table.blockSignals(blocked)
                self._restoring_form_state = False
        self._emit_state()

    @contextmanager
    def _suspend_state_emission(self) -> Iterator[None]:
        previous = self._suppress_state_emission
        self._suppress_state_emission = True
        try:
            yield
        finally:
            self._suppress_state_emission = previous

    def _emit_state(self) -> None:
        if self._restoring_form_state or self._suppress_state_emission:
            return
        self.form_state_changed.emit(self.collect_state())


class RelaxationRowTableWidget(RowTableWidget):
    """Row table for a geometry-relaxation workflow.

    Adds the relaxation parameter surface (the convergence keywords plus the
    geometry keywords, without ``_EXCLUDED_PARAMETER_NAMES``, starting from
    ``_PARAMETER_DEFAULT_OVERRIDES``), project-default seeding, row values
    stored as the diff from the row's implicit defaults, and the "Continue
    relaxation…" row action.

    A row's effective parameters are the defaults, then
    :meth:`_row_default_overrides`, then the row's own values (which win over
    a mutually exclusive default), the pinned task, and the row's suggested
    k-point grid when it chose no k-point sampling of its own. A read-only row
    shows its stored values only.
    """

    #: Emits the row's submission key when "Continue relaxation…" is chosen
    #: from the row context menu. See :meth:`set_continuable_predicate` for how
    #: the menu decides whether that action is enabled for a given row.
    continue_relaxation_requested = Signal(object)

    _EXCLUDED_PARAMETER_NAMES: frozenset[str] = frozenset({"task", "fix_all_cell"})
    # Starting values that differ from the schema default in this workflow.
    _PARAMETER_DEFAULT_OVERRIDES: Mapping[str, object] = {
        "geom_max_iter": 300,
        "continuation": "DEFAULT",
    }
    _TABLE_TOOLTIP = (
        "Right-click selected rows to run, cancel, inspect, configure, or remove "
        "them, or a completed/failed/stopped/cancelled row to continue its relaxation."
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        # Injected by the controller wiring (see MainWindow's
        # ``set_continuable_predicate`` call): resolves a row's job through the
        # controller and checks its real status, never the row's displayed
        # status text (see the "Continue relaxation…" menu-gating rule in
        # ``mufinder.app.workflow_table_utils.RowMenuAction``). Defaults to
        # "never continuable" so an unwired widget (e.g. in a test) never
        # offers an action it cannot fulfil.
        self._continuable_predicate: Callable[[object], bool] = lambda _key: False
        # Injected like the predicate above, with the controller's
        # ``relaxed_structure_export``. Unwired, no row has a structure to export.
        self._relaxed_structure_export: Callable[[object], RelaxedStructureExport] = lambda _key: (
            RelaxedStructureExport(None, NOT_COMPLETED_REASON)
        )

    def _build_parameter_specs(self) -> list[KeywordSpec]:
        return geometry_relaxation_parameter_specs(
            workflow_stage=self._WORKFLOW_STAGE,
            excluded_names=self._EXCLUDED_PARAMETER_NAMES,
            default_overrides=self._PARAMETER_DEFAULT_OVERRIDES,
        )

    def _initial_default_params(self) -> dict[str, object]:
        # cut_off_energy, kpoint_mp_grid and kpoint_mp_spacing are
        # project-default-aware: set_project_defaults seeds cut_off_energy
        # from the project default (falling back to basis_precision: FINE when
        # none is set), and _effective_params_for_row injects the row's
        # suggested grid from the adopted project grid, so the dialog reflects
        # the project defaults rather than bare schema defaults.
        defaults = drop_default_conflicts(
            workflow_default_params(
                self._specs,
                workflow_stage=self._WORKFLOW_STAGE,
                locked_names={"task"},
                skip_names=("cut_off_energy", "kpoint_mp_grid", "kpoint_mp_spacing"),
            ),
            self._specs_by_name,
            locked_names={"task"},
        )
        self._schema_xc_functional = defaults.get("xc_functional")
        self._page_default_params = dict(defaults)
        return defaults

    def set_project_defaults(
        self,
        *,
        cutoff_energy: float | None,
        kpoint_grid: tuple[int, int, int] | None,
        kpoint_reference_lattice: list[list[float]] | None,
        xc_functional: str | None = None,
    ) -> None:
        """Seed row defaults from the project defaults (shown by the strip)."""

        seed_xc_functional_default(
            self._default_params,
            xc_functional,
            schema_default=self._schema_xc_functional,
        )
        self._supercells.set_kpoint_reference(kpoint_grid, kpoint_reference_lattice)
        seed_cutoff_energy_default(
            self._default_params,
            cutoff_energy,
            page_defaults=self._page_default_params,
            specs_by_name=self._specs_by_name,
        )
        self._default_params = drop_default_conflicts(
            self._default_params, self._specs_by_name, locked_names={"task"}
        )
        self._normalize_all_row_parameter_values()
        self._refresh_all_rows()

    def set_continuable_predicate(self, predicate: Callable[[object], bool]) -> None:
        """Inject the live "can this row's job be continued?" check.

        Called by the controller wiring with the controller's
        ``row_is_continuable``. Evaluated fresh every time a row context menu
        opens, not cached, so a status change since the last refresh (e.g. a
        run started from the dashboard) is always reflected in whether
        "Continue relaxation…" is enabled.
        """

        self._continuable_predicate = predicate

    def set_relaxed_structure_export_provider(
        self, provider: Callable[[object], RelaxedStructureExport]
    ) -> None:
        """Inject how a row key resolves to its exportable relaxed structure.

        Asked fresh each time a row menu opens, like
        :meth:`set_continuable_predicate`, to enable "Export Relaxed Structure…"
        and to say why it is disabled.
        """

        self._relaxed_structure_export = provider

    def _export_tooltip(self, keys: Sequence[object]) -> str:
        if len(keys) != 1:
            return "Select one completed relaxation to export its relaxed structure."
        export = self._relaxed_structure_export(keys[0])
        if export.structure is None:
            return export.unavailable_reason or ""
        return "Save the relaxed supercell as CIF or as a CASTEP .cell file."

    def continue_relaxation_dialog_seed(self, key: object) -> dict[str, object] | None:
        """Return the ``ContinueRelaxationDialog`` seed kwargs for one row.

        ``key`` is the row's submission key. Mirrors the parameter dialog's
        single-row seeding (the row's effective parameter values, its
        added-advanced set and the same locked keywords). MainWindow supplies
        everything this widget cannot know (the checkpoint probe, the rendered
        old/new ``.param`` text, and the job's execution target/directory)
        alongside these kwargs. Returns ``None`` when ``key`` does not resolve
        to a row.
        """

        location = self._row_location_for_key(str(key))
        if location is None:
            return None
        table, row = location
        row_id = self._row_id_at(row, table=table)
        if row_id is None:
            return None
        return {
            "specs": self._specs,
            "workflow_stage": self._WORKFLOW_STAGE,
            "parameter_values": self._effective_params_for_row(row_id),
            "added_advanced": tuple(sorted(self._added_advanced_for_row(row_id))),
            "locked_values": self._dialog_locked_values((row_id,)),
            "species_options": self._parameter_species_options,
        }

    def row_values_to_store(
        self, key: object, values: Mapping[str, object]
    ) -> dict[str, object] | None:
        """Return what the row ``key`` would store for ``values``, without storing it.

        The same normalisation an applied edit goes through (implicit project
        defaults stripped), so a preview renders what the edit would run.
        ``None`` when ``key`` does not resolve to a row.
        """

        location = self._row_location_for_key(str(key))
        if location is None:
            return None
        table, row = location
        row_id = self._row_id_at(row, table=table)
        if row_id is None:
            return None
        return self._stored_row_values(row_id, values)

    def _extra_row_actions(self) -> tuple[RowMenuAction, ...]:
        return (
            RowMenuAction(
                text="Continue relaxation…",
                is_enabled=lambda keys: len(keys) == 1 and self._continuable_predicate(keys[0]),
                trigger=lambda keys: self.continue_relaxation_requested.emit(keys[0]),
                separator_before=True,
            ),
            RowMenuAction(
                text=EXPORT_RELAXED_STRUCTURE_ACTION_TEXT,
                is_enabled=lambda keys: (
                    len(keys) == 1 and self._relaxed_structure_export(keys[0]).structure is not None
                ),
                trigger=lambda _keys: None,
                tooltip_for=self._export_tooltip,
                submenu=tuple(
                    RowMenuAction(
                        text=fmt.menu_text,
                        is_enabled=lambda keys: len(keys) == 1,
                        trigger=lambda keys, chosen=fmt: export_relaxed_structure(
                            self, self._relaxed_structure_export(keys[0]), chosen
                        ),
                    )
                    for fmt in STRUCTURE_FORMATS
                ),
            ),
        )

    def _row_default_overrides(self, row_id: int) -> dict[str, object]:
        """Return defaults the adapter applies to this row unless it says otherwise.

        They are shown as the row's values and never stripped from what it
        stores.
        """

        del row_id
        return {}

    def _draft_params_for_row(
        self, row_id: int, own: Mapping[str, object] | None = None
    ) -> dict[str, object]:
        if self._row_is_read_only(row_id):
            # A read-only row shows what its run used and nothing else.
            # Layering today's defaults underneath would present parameters the
            # run never used as though it had, and the suggested grid would
            # overwrite the grid recovered from the run's own output.
            values = sanitize_parameter_mapping(
                dict(self._row_parameter_values.get(row_id, {})),
                self._specs_by_name,
                keep_unknown=True,
            )
            values.update(self._pinned_params())
            return values

        # The effective values are what would land in the rendered .cell: at
        # most ONE of kpoint_mp_grid / kpoint_mp_spacing / kpoints_list, never
        # more than one, since they are mutually exclusive in CASTEP. The
        # configure dialog renders active choices with a radio toggle and drops
        # inactive choices in collect_values(), so a row's stored values are
        # single-choice too. With none set the row gets its suggested grid
        # (matching the radio default).
        values = dict(self._default_params)
        values.update(self._row_default_overrides(row_id))
        row_values = self._row_parameter_values.get(row_id, {}) if own is None else own
        values.update(row_values)
        values = without_unset_optional_bools(values, self._specs_by_name)
        drop_explicit_conflicts(values, self._specs_by_name, explicit_names=set(row_values))
        values.update(self._pinned_params())
        if not has_kpoint_sampling(values):
            suggested = self._supercells.suggested_grid(row_id)
            if suggested is not None:
                values["kpoint_mp_grid"] = suggested
        return drop_default_conflicts(values, self._specs_by_name, locked_names={"task"})

    def _implicit_params_for_row(self, row_id: int) -> dict[str, object]:
        implicit = dict(self._default_params)
        for name in self._row_default_overrides(row_id):
            # Never strip an overridden default: an explicit value is the only
            # way to turn the adapter's default off, and one stored before the
            # default was shown must survive normalisation or the row's
            # signature stops matching its definition.
            implicit.pop(name, None)
        implicit.update(self._pinned_params())
        suggested = self._supercells.suggested_grid(row_id)
        if suggested is not None:
            implicit["kpoint_mp_grid"] = suggested
        return drop_default_conflicts(implicit, self._specs_by_name, locked_names={"task"})

    def _stored_row_values(
        self,
        row_id: int,
        values: Mapping[str, object],
        *,
        record_unset_overrides: bool = True,
    ) -> dict[str, object]:
        """Return ``values`` as the diff from the row's implicit defaults.

        A read-only row records a run that already happened, so what it stores
        must be a pure function of the import. Stripping compares against the
        *current* project defaults and suggested grid, and it is re-run over
        every row whenever those change, while the row's definition is a
        frozen snapshot; the day a project default came to equal an imported
        value, stripping would remove it here but not there, the row signature
        would stop matching, and a completed import would render as "ready".
        Coerce, never strip.

        When ``record_unset_overrides`` is true (a complete parameter set from a
        dialog), an optional boolean listed in :meth:`_row_default_overrides`
        that is absent from ``values`` is stored as ``None`` so the row keeps
        ``Unspecified`` instead of reverting to the adapter's default.
        """

        if self._row_is_read_only(row_id):
            return sanitize_parameter_mapping(values, self._specs_by_name, keep_unknown=True)
        cleaned = sanitize_parameter_mapping(values, self._specs_by_name)
        implicit = self._implicit_params_for_row(row_id)
        previous = self._row_parameter_values.get(row_id, {})
        # Keep an explicit Basis precision when the row already stored a basis
        # choice (FINE picked over a project cutoff, a saved completed job, or a
        # switch from a custom cutoff/PRECISE to FINE), while still leaving an
        # untouched default row unconfigured so it follows a later project cutoff.
        previous_has_basis = "basis_precision" in previous or "cut_off_energy" in previous
        stored = {
            name: value
            for name, value in cleaned.items()
            if not (
                name in implicit
                and value == implicit[name]
                and not (name == "basis_precision" and previous_has_basis)
            )
        }
        if record_unset_overrides:
            for name, override_value in self._row_default_overrides(row_id).items():
                spec = self._specs_by_name.get(name)
                if (
                    spec is not None
                    and is_optional_bool_spec(spec)
                    and override_value is not None
                    and name not in cleaned
                ):
                    stored[name] = None
        return stored

    def _row_has_locked_job_elsewhere(self, row_id: int) -> bool:
        """Return whether ``row_id``'s submission key is bound to an active/completed job on any host."""

        remover = self._row_remover
        check = getattr(remover, "has_locked_job", None)
        if not callable(check):
            return False
        location = self._row_location_for_id(row_id)
        if location is None:
            return False
        table, row = location
        key = self._labelled_key_at_row(row, table=table)
        return key is not None and bool(check(key))

    def _normalize_all_row_parameter_values_now(self) -> None:
        candidates: list[tuple[int, str | None]] = []
        for entry in self._row_entries():
            row_id = entry.row_id
            if not self._row_parameter_values.get(row_id) or self._row_is_read_only(row_id):
                continue
            status = self._runtime_status(self._runtime_state_at(entry.row, table=entry.table))
            if workflow_row_is_locked(status):
                continue
            key = self._key_for_label(entry.label, table=entry.table) if entry.label else None
            candidates.append((row_id, key))
        if not candidates:
            return
        locked_keys: set[str] = set()
        remover = self._row_remover
        candidate_keys = {key for _row_id, key in candidates if key is not None}
        if remover is not None and candidate_keys:
            batch_check = getattr(remover, "locked_job_keys", None)
            if callable(batch_check):
                locked_keys = set(batch_check(candidate_keys))
            else:
                single_check = getattr(remover, "has_locked_job", None)
                if callable(single_check):
                    locked_keys = {key for key in candidate_keys if single_check(key)}
        for row_id, key in candidates:
            if key is not None and key in locked_keys:
                continue
            self._row_parameter_values[row_id] = self._stored_row_values(
                row_id,
                self._row_parameter_values.get(row_id, {}),
                record_unset_overrides=False,
            )


class SourceTableWidget(QWidget):
    """Base for a workflow widget whose table lists sources keyed by a source key.

    Quantum corrections and energy barriers do not stage labelled rows: each
    row is a source read from the project (a relaxed site, a diffusion path;
    see ``mufinder.services.source_candidates``), shown in table order from
    ``_source_rows`` and submitted, configured and tracked under that row's
    ``key``. A source row is a frozen dataclass with at least ``key`` and
    ``status``, and ``configured`` when the table has a Configure column.

    The base owns the key lookups (``selected_source_keys`` and the
    row-to-key helpers), the run and Configure targeting (the selection, else
    every row), the source table's row menu, its fill with the status colour
    and any per-row Configure button, and the action-state refresh.

    Class attributes a subclass sets:

    - ``_SOURCE_STATUS_COLUMN`` and ``_SOURCE_CONFIGURE_COLUMN``, the latter
      ``None`` when the rows are configured from the selection only;
    - ``_SOURCE_WORKFLOW_LABEL``, the workflow named on the Configure button;
    - ``_CONFIGURE_SIGNAL``, ``_SUBMIT_LOCAL_SIGNAL`` and
      ``_SUBMIT_CLUSTER_SIGNAL``, the names of its own signals.

    The subclass also declares ``cancel_requested`` and
    ``inspect_failed_requested``, builds ``_sources_table``,
    ``_batch_configure_button`` and ``_sources_feedback`` in its ``__init__``
    (connecting the table's ``itemSelectionChanged`` to ``_update_actions``),
    calls :meth:`_bind_source_row_menu`, and implements the public hooks
    :meth:`source_row_values`, :meth:`create_source_row_cells` and
    :meth:`refresh_source_actions` for what only it has.
    """

    _SOURCE_STATUS_COLUMN: int
    _SOURCE_CONFIGURE_COLUMN: int | None
    _SOURCE_WORKFLOW_LABEL = ""
    _CONFIGURE_SIGNAL = ""
    _SUBMIT_LOCAL_SIGNAL = ""
    _SUBMIT_CLUSTER_SIGNAL = ""

    _sources_table: QTableWidget
    _batch_configure_button: QPushButton
    _sources_feedback: SelectionFeedback

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._source_rows: list[Any] = []
        #: Open Containing Folder / Export Inputs/Outputs… in the row menu.
        self.job_files_menu = JobFilesMenu()

    # -- hooks -------------------------------------------------------------

    def source_row_values(self, row: Any) -> Sequence[str]:
        """Return the text of ``row``'s leading columns, from column 0."""

        raise NotImplementedError

    def source_row_label(self, row: Any) -> str:
        """Return how the row's own controls name it for screen readers: its first cell."""

        return str(self.source_row_values(row)[0])

    def create_source_row_cells(self, row_index: int, row: Any) -> None:
        """Add the workflow's own cells to a filled row (default: none)."""

    def source_row_is_configurable(self, row: Any) -> bool:
        """Return whether ``row`` can be included in batch configuration (default: True)."""

        return bool(getattr(row, "key", ""))

    def reapply_source_row_colors(self) -> None:
        """Apply workflow-specific cell colours after the shared Status colours run."""

    def refresh_source_actions(self, selected_rows: Sequence[Any]) -> None:
        """Enable the workflow's own actions for the selected source rows."""

    # -- keys --------------------------------------------------------------

    def selected_source_keys(self) -> list[str]:
        """Return selected source keys in table order."""

        return [row.key for row in self._selected_source_rows()]

    def _selected_source_rows(self) -> list[Any]:
        indexes = sorted({index.row() for index in self._sources_table.selectedIndexes()})
        return [self._source_rows[row] for row in indexes if 0 <= row < len(self._source_rows)]

    def _selected_or_all_source_keys(self) -> list[str]:
        """Return the rows the run buttons act on: the selection, else every row."""

        return self.selected_source_keys() or [row.key for row in self._source_rows if row.key]

    def select_rows_for_keys(self, keys: Collection[object]) -> bool:
        """Select the source rows with ``keys``, showing their table; False when there are none."""

        rows = [index for index, row in enumerate(self._source_rows) if row.key in keys]
        return select_and_reveal_table_rows(self._sources_table, rows)

    def _source_key_at_row(self, row: int) -> str | None:
        if not (0 <= row < len(self._source_rows)):
            return None
        return self._source_rows[row].key or None

    def _source_keys_at_rows(self, rows: Sequence[int]) -> list[str]:
        return [key for row in rows if (key := self._source_key_at_row(row))]

    def _source_row_status(self, row: int) -> str:
        return workflow_row_status_text(self._sources_table, row, self._SOURCE_STATUS_COLUMN)

    # -- actions -----------------------------------------------------------

    def _emit_submit_local(self) -> None:
        run_guarded_action(
            "running local jobs",
            lambda: getattr(self, self._SUBMIT_LOCAL_SIGNAL).emit(
                self._selected_or_all_source_keys()
            ),
            parent=self,
        )

    def _emit_submit_cluster(self) -> None:
        run_guarded_action(
            "running cluster jobs",
            lambda: getattr(self, self._SUBMIT_CLUSTER_SIGNAL).emit(
                self._selected_or_all_source_keys()
            ),
            parent=self,
        )

    def _emit_batch_configure(self) -> None:
        def _configure() -> None:
            keys = [
                row.key
                for row in self._selected_source_rows()
                if self.source_row_is_configurable(row)
            ]
            if keys:
                getattr(self, self._CONFIGURE_SIGNAL).emit(keys)

        run_guarded_action("configuring selected rows", _configure, parent=self)

    def _update_actions(self) -> None:
        selected_rows = self._selected_source_rows()
        # The run buttons follow the selection through SelectionFeedback.
        self._batch_configure_button.setEnabled(
            any(self.source_row_is_configurable(row) for row in selected_rows)
        )
        self.refresh_source_actions(selected_rows)

    def _bind_source_row_menu(
        self,
        *,
        remove: Callable[[Sequence[int]], None] | None = None,
        extra_actions: Sequence[RowMenuAction] = (),
    ) -> None:
        """Bind the source table's right-click menu.

        A right-click makes the rows under it the selection, so the run,
        Configure and Remove entries reuse the selection-based handlers.
        ``extra_actions`` follow the shared entries.
        """

        core_actions = standard_row_actions(
            status_for_row=self._source_row_status,
            run_local=lambda _rows: self._emit_submit_local(),
            run_cluster=lambda _rows: self._emit_submit_cluster(),
            cancel=lambda rows: self.cancel_requested.emit(self._source_keys_at_rows(rows)),
            inspect=lambda rows: self.inspect_failed_requested.emit(
                self._source_keys_at_rows(rows)
            ),
            configure=lambda _rows: self._emit_batch_configure(),
            remove=remove,
            confirm_parent=self,
            **self._configure_menu_rule(),
        )
        bind_row_context_menu(
            self._sources_table,
            key_for_row=self._source_key_at_row,
            actions=(*core_actions, *extra_actions, *self.job_files_menu.row_actions(self)),
        )

    def _configure_menu_rule(self) -> dict[str, Any]:
        """Which rows the row menu's Configure applies to; default: every selected row."""

        return {}

    # -- table -------------------------------------------------------------

    def _set_source_rows(self, rows: Sequence[Any]) -> None:
        """Rebuild the source table from ``rows`` and refresh the actions."""

        self._source_rows = list(rows)
        self._fill_source_table()
        self._update_actions()
        # The rebuild replaced every row's cell widgets.
        self._sources_feedback.refresh()

    def _fill_source_table(self) -> None:
        table = self._sources_table
        rows = self._source_rows
        previous = table.blockSignals(True)
        try:
            table.setRowCount(len(rows))
            for row_index, row in enumerate(rows):
                for column, value in enumerate(self.source_row_values(row)):
                    set_workflow_table_item(table, row_index, column, value)
                if self._SOURCE_CONFIGURE_COLUMN is not None:
                    self._create_source_configure_button(row_index, row)
                self.create_source_row_cells(row_index, row)
            self._reapply_source_status_colors()
            table.resizeRowsToContents()
        finally:
            table.blockSignals(previous)

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        """Re-apply palette-derived status colours on a theme change."""

        super().changeEvent(event)
        if is_theme_change_event(event):
            self._reapply_source_status_colors()

    def _reapply_source_status_colors(self) -> None:
        """Colour each Status cell with the project-standard per-status palette."""

        table = getattr(self, "_sources_table", None)
        if table is None:
            return
        with QSignalBlocker(table):
            for row_index, row in enumerate(getattr(self, "_source_rows", ())):
                status_item = table.item(row_index, self._SOURCE_STATUS_COLUMN)
                if status_item is not None:
                    status_item.setForeground(status_brush(row.status))
        self.reapply_source_row_colors()

    def _create_source_configure_button(self, row_index: int, row: Any) -> None:
        table = self._sources_table
        button = SelectionSnapshotPushButton(table)
        button.propagates_to_selection = False
        name_row_control(button, "Configure", self.source_row_label(row), row=row_index)
        style_workflow_configure_button(
            button,
            workflow_label=self._SOURCE_WORKFLOW_LABEL,
            configured=row.configured,
            # A stale row never ran: it reads as configured only when it was.
            locked=not getattr(row, "stale", False) and workflow_row_is_locked(row.status),
        )

        def _on_configure_clicked(_checked: bool = False, key: str = row.key) -> None:
            # The row's own Configure opens that row alone, whatever is selected.
            run_guarded_action(
                "configuring row parameters",
                lambda: getattr(self, self._CONFIGURE_SIGNAL).emit([key]),
                parent=self,
            )

        button.clicked.connect(_on_configure_clicked)
        table.setCellWidget(row_index, self._SOURCE_CONFIGURE_COLUMN, button)


#: The button that opens the Site catalogue to choose sites for a relaxed-site page.
ADD_SITES_TEXT = "Add sites…"
#: What a relaxed-site page's table says while it lists no site.
NO_SITES_TEXT = "No sites yet. Choose Add sites… to pick relaxed sites."
#: What removing chosen sites from a relaxed-site page does to the Site catalogue.
REMOVAL_DETAIL_TEXT = "A removed site stays in the Site catalogue and can be added again."
#: What removing chosen stale sites that stay in the Site catalogue does to it.
STALE_REMOVAL_DETAIL_TEXT = "A removed stale site stays in the Site catalogue."


def _row_charge_label(row: Any) -> str:
    charge = str(getattr(row, "charge_state", "") or "").strip()
    return "" if charge in ("", "-", "–", "—") else charge


def _ambiguous_labels(rows: Sequence[Any]) -> set[str]:
    charges_by_label: dict[str, set[str]] = {}
    for row in rows:
        charge = _row_charge_label(row)
        if charge:
            charges_by_label.setdefault(row.label, set()).add(charge)
    return {label for label, charges in charges_by_label.items() if len(charges) > 1}


def _leaving_site_name(row: Any, ambiguous: set[str]) -> str:
    charge = _row_charge_label(row)
    if row.label in ambiguous and charge:
        return f"'{row.label}' ({charge})"
    return f"'{row.label}'"


def removal_detail_text(rows: Sequence[Any], *, all_rows: Sequence[Any] | None = None) -> str:
    """Say what removing ``rows`` from a relaxed-site page does to the Site catalogue.

    A row's ``leaves_catalogue`` (from
    :func:`~mufinder.services.stopping_sites.keys_leaving_catalogue`) says
    whether its site leaves: a stale site no grouping or relaxation backs and
    no other page uses. Every other site stays, though a stale site cannot be
    selected in ``Add sites…`` again while stale.

    ``all_rows`` is the page's full row list (defaulting to ``rows``); when a
    site name appears in more than one charge state across ``all_rows`` and
    ``rows``, leaving sites with that name are qualified by charge state
    (``'4d · site 2' (positive muon)``).
    """

    leaving = [row for row in rows if getattr(row, "leaves_catalogue", False)]
    staying_rows = [row for row in rows if not getattr(row, "leaves_catalogue", False)]
    stale_staying = sum(1 for row in staying_rows if getattr(row, "stale", False))
    live_staying = len(staying_rows) - stale_staying

    if not leaving:
        if not stale_staying:
            return REMOVAL_DETAIL_TEXT
        if not live_staying:
            return STALE_REMOVAL_DETAIL_TEXT
        stale = "The stale site stays" if stale_staying == 1 else "The stale sites stay"
        live = "The other site stays" if live_staying == 1 else "The other sites stay"
        return (
            f"{stale} in the Site catalogue. {live} in the Site catalogue and can be added again."
        )

    scope = rows if all_rows is None else (*all_rows, *rows)
    ambiguous = _ambiguous_labels(scope)
    names = [_leaving_site_name(row, ambiguous) for row in leaving]
    listed = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    if len(leaving) == 1:
        text = (
            f"{listed} leaves the Site catalogue with its name and notes: it is stale and "
            "no other page uses it."
        )
    else:
        text = (
            f"{listed} leave the Site catalogue with their names and notes: they are stale "
            "and no other page uses them."
        )
    if stale_staying and live_staying:
        stale = "The other stale site stays" if stale_staying == 1 else "The other stale sites stay"
        live = "The remaining site stays" if live_staying == 1 else "The remaining sites stay"
        text += (
            f" {stale} in the Site catalogue. {live} in the Site catalogue and can be added again."
        )
    elif stale_staying:
        stale = "The other stale site stays" if stale_staying == 1 else "The other stale sites stay"
        text += f" {stale} in the Site catalogue."
    elif live_staying:
        live = "The other site stays" if live_staying == 1 else "The other sites stay"
        text += f" {live} in the Site catalogue and can be added again."
    return text


#: How the run and row actions read a chosen site that went stale
#: ("The selected row is stale.").
STALE_ROW_STATUS = "stale"
#: Why Configure does not apply to a chosen site that went stale.
STALE_NOT_CONFIGURABLE_TEXT = "A stale site has no relaxation to configure from."
#: Why Configure does not apply to a read-only result whose source site is no longer eligible.
READ_ONLY_NOT_CONFIGURABLE_TEXT = "No eligible site stands behind this result."


class RelaxedSiteSourceTableWidget(SourceTableWidget):
    """Base for a workflow whose source rows are relaxed muon sites, one job each.

    Quantum Corrections and Hyperfine Coupling list the sites chosen for them
    with the same table behaviour on top of :class:`SourceTableWidget`: an
    ``Add sites…`` button (:attr:`add_sites_requested`), an empty-table text
    that names it, a read-only Site cell (a site is renamed in the Site
    catalogue), a chosen site that went stale greyed with the reason, and
    confirmed row removal (``Remove`` in the row menu, Delete, Backspace, and
    optionally a per-row remove button and :class:`RowRemover`).

    When :attr:`_ALLOWS_JOB_REMOVAL` is false, only chosen sites not yet run
    are removed (emitting :attr:`remove_requested`); when true, every row —
    unsubmitted, with a job, stale or read-only — can be removed through the
    wired :class:`RowRemover` (:meth:`set_row_remover`) after confirming with
    :func:`confirm_removal_with_jobs`.
    """

    add_sites_requested = Signal()
    remove_requested = Signal(list)

    _source_label: QLabel
    #: The page's name in the removal question (``Hyperfine Coupling``).
    _PAGE_TITLE = ""
    #: Optional fixed-width column holding the per-row ``x`` remove button.
    _SOURCE_REMOVE_COLUMN: int | None = None
    #: Whether rows with jobs can be removed through :meth:`set_row_remover`.
    _ALLOWS_JOB_REMOVAL: bool = False

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        # Flush-path guard: the last-rendered rows, so set_sources skips an
        # unchanged rebuild (and keeps the selection across dashboard flushes).
        self._source_rows_valid = False
        self._empty_sites_label: QLabel | None = None
        #: Removes rows with their jobs (:meth:`set_row_remover`); ``None`` emits ``remove_requested``.
        self._row_remover: RowRemover | None = None

    def set_row_remover(self, remover: RowRemover) -> None:
        """Remove rows with their jobs through ``remover`` (the controller's ``remove_keys``)."""

        self._row_remover = remover

    def _build_unified_jobs_layout(
        self,
        *,
        title: str,
        subtitle: str,
        jobs_group_title: str,
        columns: Sequence[tuple[str, str]],
        number_columns: Sequence[int],
        primary_action_factory: Callable[[QWidget], QPushButton] | None = None,
    ) -> None:
        """Build the standard header, ``Jobs`` table groupbox and bottom ``Run Jobs`` bar."""

        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(form_spacing())

        layout.addWidget(PageHeader(title, subtitle))

        sources_group = QGroupBox(jobs_group_title)
        sources_layout = QVBoxLayout(sources_group)
        sources_layout.setContentsMargins(card_margins())
        sources_layout.setSpacing(form_spacing())

        self._sources_table = create_workflow_table(
            tuple(header for header, _tip in columns),
            accessible_name=jobs_group_title,
        )
        apply_padded_table_rows(self._sources_table)
        set_header_tooltips(
            self._sources_table,
            {header_text: tip for header_text, tip in columns if tip},
        )
        balance_table_columns(self._sources_table, main_column=0, number_columns=number_columns)
        self._sources_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._sources_table.itemSelectionChanged.connect(self._update_actions)
        self._sources_table.setToolTip(
            "Right-click selected rows to run, cancel, inspect, configure, or remove them."
        )
        sources_layout.addWidget(self._sources_table, 1)
        sources_layout.addWidget(self._make_empty_sites_label(sources_group), 1)

        actions = QHBoxLayout()
        actions.setSpacing(form_spacing())
        actions.addWidget(self._make_add_sites_button(sources_group))
        if primary_action_factory is not None:
            actions.addWidget(primary_action_factory(sources_group))
        actions.addStretch(1)
        self._selection_count_label = QLabel("", sources_group)
        style_hint_text(self._selection_count_label)
        actions.addWidget(self._selection_count_label)
        self._remove_selected_button = QPushButton(REMOVE_SELECTED_TEXT, sources_group)
        self._remove_selected_button.clicked.connect(
            guard_action("removing sites", self._remove_selected_sources, parent=self)
        )
        actions.addWidget(self._remove_selected_button)
        self._batch_configure_button = QPushButton("Configure selected parameters…", sources_group)
        self._batch_configure_button.clicked.connect(self._emit_batch_configure)
        actions.addWidget(self._batch_configure_button)
        sources_layout.addLayout(actions)
        layout.addWidget(sources_group, 1)

        self._submit_local_button = QPushButton()
        self._submit_cluster_button = QPushButton()
        self._submit_local_button.clicked.connect(self._emit_submit_local)
        self._submit_cluster_button.clicked.connect(self._emit_submit_cluster)
        layout.addWidget(
            run_jobs_box((self._submit_local_button, self._submit_cluster_button), parent=self)
        )

        self._bind_source_row_menu(extra_actions=(self._remove_action(),))
        self._bind_remove_keys()
        self._sources_feedback = SelectionFeedback(
            self._sources_table,
            count_label=self._selection_count_label,
            run_local_button=self._submit_local_button,
            run_cluster_button=self._submit_cluster_button,
            status_for_row=self._source_row_status,
            selection_buttons=(self._remove_selected_button,),
        )
        self.set_sources([])

    def _make_add_sites_button(self, parent: QWidget) -> QPushButton:
        """Return the ``Add sites…`` button, for the subclass to place in its controls."""

        button = QPushButton(ADD_SITES_TEXT, parent)
        button.setAccessibleName("Add sites")
        button.setToolTip("Choose relaxed sites for this page in the Site catalogue.")
        button.clicked.connect(
            lambda: run_guarded_action("adding sites", self.add_sites_requested.emit, parent=self)
        )
        self._add_sites_button = button
        return button

    def _make_empty_sites_label(self, parent: QWidget) -> QLabel:
        """Return the text shown in place of the table while it lists no site."""

        self._empty_sites_label = make_empty_state_label(NO_SITES_TEXT, parent=parent)
        self._empty_sites_label.setVisible(False)
        return self._empty_sites_label

    def _remove_action(self) -> RowMenuAction:
        """The row menu's ``Remove``, keyed so reordering while open keeps the target."""

        # Keyed, not row-indexed: the table can rebuild while the menu is open
        # (a relaxation finishing reorders it), and the keys still name the sites.
        if self._ALLOWS_JOB_REMOVAL:
            return RowMenuAction(
                REMOVE_ACTION_TEXT,
                bool,
                lambda keys: self._remove_source_keys([str(key) for key in keys]),
            )
        return RowMenuAction(
            REMOVE_ACTION_TEXT,
            lambda keys: any(self._key_is_removable(str(key)) for key in keys),
            lambda keys: self._remove_source_keys([str(key) for key in keys]),
            tooltip_for=lambda keys: (
                ""
                if any(self._key_is_removable(str(key)) for key in keys)
                else "Only a site that has not been run can be removed."
            ),
        )

    def _bind_remove_keys(self) -> None:
        self._delete_shortcut, self._backspace_shortcut = bind_delete_shortcuts(
            self._sources_table, self._remove_selected_sources, action="removing sites"
        )

    def _row_is_configurable_target(self, row: Any) -> bool:
        return bool(
            row.key and not getattr(row, "stale", False) and not getattr(row, "read_only", False)
        )

    def _configure_menu_rule(self) -> dict[str, Any]:
        return {
            "configurable_row": lambda row: (
                0 <= row < len(self._source_rows)
                and self._row_is_configurable_target(self._source_rows[row])
            ),
            "not_configurable_reason": lambda rows: (
                READ_ONLY_NOT_CONFIGURABLE_TEXT
                if rows
                and all(
                    0 <= row < len(self._source_rows)
                    and getattr(self._source_rows[row], "read_only", False)
                    for row in rows
                )
                else STALE_NOT_CONFIGURABLE_TEXT
            ),
        }

    def _update_actions(self) -> None:
        super()._update_actions()
        # A stale or read-only row has no eligible relaxation to configure from.
        selected = self._selected_source_rows()
        if selected and not any(self._row_is_configurable_target(row) for row in selected):
            self._batch_configure_button.setEnabled(False)

    def _emit_batch_configure(self) -> None:
        def _configure() -> None:
            keys = [
                row.key
                for row in self._selected_source_rows()
                if self._row_is_configurable_target(row)
            ]
            if keys:
                getattr(self, self._CONFIGURE_SIGNAL).emit(keys)

        run_guarded_action("configuring selected rows", _configure, parent=self)

    def _focused_source_cell(self) -> tuple[str, int] | None:
        """Return ``(row.key, column)`` when keyboard focus sits on a row cell widget."""

        window = self.window()
        focused = window.focusWidget() if window is not None else None
        if focused is None:
            return None
        table = self._sources_table
        if not table.isAncestorOf(focused):
            return None
        for row_index, row in enumerate(self._source_rows):
            if not row.key:
                continue
            for column in range(table.columnCount()):
                cell = table.cellWidget(row_index, column)
                if cell is not None and (cell is focused or cell.isAncestorOf(focused)):
                    return (row.key, column)
        return None

    def set_sources(self, rows: Sequence[Any]) -> None:
        """Replace the displayed source rows, skipping the rebuild when unchanged.

        Rows are frozen dataclasses, so list equality is an exact value compare.
        """

        if self._source_rows_valid and list(rows) == self._source_rows:
            return
        self._source_rows_valid = True
        selected = {row.key for row in self._selected_source_rows() if row.key}
        focused_cell = self._focused_source_cell()
        self._set_source_rows(rows)
        if selected:
            # Rows added or reordered move the sites: the selection follows the
            # sites, never the row places, so an action targets what was selected.
            self._select_source_keys(selected)
        self._update_source_label(len(rows))
        if self._empty_sites_label is not None:
            self._sources_table.setVisible(bool(rows))
            self._empty_sites_label.setVisible(not rows)
        if focused_cell is not None and self._sources_table.isVisible():
            focused_key, focused_column = focused_cell
            for row_index, row in enumerate(self._source_rows):
                if row.key == focused_key:
                    cell = self._sources_table.cellWidget(row_index, focused_column)
                    if cell is not None and cell.isEnabled():
                        cell.setFocus(Qt.FocusReason.OtherFocusReason)
                    elif self._sources_table.isEnabled():
                        self._sources_table.setFocus(Qt.FocusReason.OtherFocusReason)
                    break

    def _select_source_keys(self, keys: Collection[str]) -> None:
        table = self._sources_table
        model = table.selectionModel()
        rows = [index for index, row in enumerate(self._source_rows) if row.key in keys]
        if [index.row() for index in model.selectedRows()] == rows:
            return
        model.clearSelection()
        for row in rows:
            model.select(
                table.model().index(row, 0),
                QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
            )

    def _update_source_label(self, count: int) -> None:
        if hasattr(self, "_source_label"):
            self._source_label.setText(f"Sites ({count})")

    def create_source_row_cells(self, row_index: int, row: Any) -> None:
        # A chosen site that went stale is greyed, with the reason in every cell's
        # tooltip. The table reuses its items, so a row that is not stale clears
        # the reason a stale row left in its place.
        table = self._sources_table
        stale = bool(getattr(row, "stale", False))
        read_only = bool(getattr(row, "read_only", False))
        for column in range(table.columnCount()):
            item = table.item(row_index, column)
            if item is not None:
                item.setToolTip(row.status if stale else "")
            if column == self._SOURCE_REMOVE_COLUMN:
                continue
            widget = table.cellWidget(row_index, column)
            if widget is not None and (stale or read_only):
                widget.setEnabled(False)
                if read_only and column == self._SOURCE_CONFIGURE_COLUMN:
                    widget.setToolTip(READ_ONLY_NOT_CONFIGURABLE_TEXT)
        if self._SOURCE_REMOVE_COLUMN is not None:
            self._create_source_remove_button(row_index, row)

    def _create_source_remove_button(self, row_index: int, row: Any) -> None:
        table = self._sources_table
        remove_button = SelectionSnapshotToolButton(table)
        remove_button.selection_snapshot_key = row.key
        remove_button.setIcon(icon("remove"))
        remove_button.setAutoRaise(True)
        name_row_control(remove_button, "Remove", self.source_row_label(row), row=row_index)
        remove_button.setToolTip(f"Remove this site from {self._PAGE_TITLE}.")
        remove_button.clicked.connect(
            lambda _checked=False, btn=remove_button, key=row.key: run_guarded_action(
                "removing sites", self._remove_button_clicked, btn, key, parent=self
            )
        )
        assert self._SOURCE_REMOVE_COLUMN is not None
        table.setCellWidget(row_index, self._SOURCE_REMOVE_COLUMN, remove_button)

    def _reapply_source_status_colors(self) -> None:
        super()._reapply_source_status_colors()
        table = getattr(self, "_sources_table", None)
        if table is None:
            return
        with QSignalBlocker(table):
            for row_index, row in enumerate(getattr(self, "_source_rows", ())):
                stale = bool(getattr(row, "stale", False))
                for column in range(table.columnCount()):
                    item = table.item(row_index, column)
                    if item is not None and stale:
                        item.setForeground(muted_text_brush())
                    elif item is not None and column != self._SOURCE_STATUS_COLUMN:
                        # A reused item drops the grey a stale row gave it.
                        item.setForeground(QBrush())

    def _source_row_status(self, row: int) -> str:
        # A stale row's Status cell holds its reason; the actions read it as one word.
        if 0 <= row < len(self._source_rows) and getattr(self._source_rows[row], "stale", False):
            return STALE_ROW_STATUS
        return super()._source_row_status(row)

    def _key_is_removable(self, key: str) -> bool:
        if self._ALLOWS_JOB_REMOVAL:
            return any(row.key == key for row in self._source_rows)
        return any(
            row.key == key and bool(getattr(row, "removable", False)) for row in self._source_rows
        )

    def _remove_selected_sources(self) -> None:
        rows = sorted({index.row() for index in self._sources_table.selectedIndexes()})
        self._remove_source_keys(self._source_keys_at_rows(rows))

    def _remove_button_clicked(self, button: SelectionSnapshotToolButton, key: str) -> None:
        snapshot_keys = [
            k
            for row in button.selection_snapshot_rows
            if (k := self._source_key_at_row(row)) is not None
        ]
        target_keys = resolve_target_keys(
            button,
            clicked_key=key,
            snapshot_keys=snapshot_keys,
            eligibility=self._key_is_removable,
            parent=self,
            action="Remove",
            confirm_unprompted=lambda: self._confirm_removal([key]),
            consequence=self._removal_consequence,
        )
        if target_keys:
            self._execute_removal(target_keys)

    def _selected_or_all_source_keys(self) -> list[str]:
        """Return the rows the run buttons act on: non-read-only selected rows, else all non-read-only rows."""

        selected_rows = self._selected_source_rows()
        rows = selected_rows if selected_rows else self._source_rows
        return [row.key for row in rows if row.key and not getattr(row, "read_only", False)]

    def _removal_catalogue_note(self, rows: Sequence[Any]) -> str:
        batch_leaving: set[str] | None = None
        checker = getattr(self._row_remover, "keys_leaving_catalogue_for_removal", None)
        if callable(checker):
            batch_leaving = set(checker([row.key for row in rows]))
        effective_rows = [
            replace(row, leaves_catalogue=row.key in batch_leaving)
            if batch_leaving is not None and is_dataclass(row) and hasattr(row, "leaves_catalogue")
            else row
            for row in rows
        ]
        site_rows = [
            row
            for row in effective_rows
            if not getattr(row, "read_only", False) or getattr(row, "leaves_catalogue", False)
        ]
        return removal_detail_text(site_rows, all_rows=self._source_rows) if site_rows else ""

    def _removal_statuses(self, matched: Sequence[tuple[int, Any]]) -> list[str]:
        # A stale chosen site or a standalone result without a job has no job;
        # map it to "ready" so removal prompts do not claim a submitted job exists.
        return [
            "ready"
            if getattr(row, "stale", False) or getattr(row, "has_job", None) is False
            else self._source_row_status(index)
            for index, row in matched
        ]

    def _confirm_removal(self, keys: Sequence[str]) -> bool:
        rows_by_key = {row.key: (index, row) for index, row in enumerate(self._source_rows)}
        matched = [rows_by_key[key] for key in keys if key in rows_by_key]
        if not matched:
            return False
        note = self._removal_catalogue_note([row for _index, row in matched])
        statuses = self._removal_statuses(matched)
        if self._row_remover is not None:
            remover_note = self._row_remover.removal_note(keys)
            return confirm_removal_with_jobs(
                self,
                len(matched),
                statuses,
                self._row_remover.cancelled_job_count(keys),
                noun=("site", "sites"),
                submitted_jobs=self._row_remover.submitted_job_count(keys),
                note=" ".join(part for part in (note, remover_note) if part),
            )
        submitted = sum(workflow_row_has_submitted_job(status) for status in statuses)
        return confirm_row_removal(
            self,
            len(matched),
            noun=("site", "sites"),
            submitted_count=submitted,
            note=note,
        )

    def _removal_consequence(self, keys: Sequence[str]) -> str:
        """Say what removing ``keys`` cancels, deletes or removes from the catalogue."""

        rows_by_key = {row.key: (index, row) for index, row in enumerate(self._source_rows)}
        matched = [rows_by_key[key] for key in keys if key in rows_by_key]
        if not matched:
            return ""
        parts: list[str] = []
        statuses = self._removal_statuses(matched)
        if self._row_remover is not None:
            cancelling = self._row_remover.cancelled_job_count(keys)
            submitted_jobs = self._row_remover.submitted_job_count(keys)
            displayed_submitted = _displayed_submitted_count(statuses, cancelling)
            parts.append(cancelled_jobs_text(cancelling))
            settled = max(submitted_jobs, displayed_submitted) - cancelling
            if settled > 0:
                parts.append(submitted_jobs_text(settled))
        else:
            submitted = sum(workflow_row_has_submitted_job(status) for status in statuses)
            if submitted > 0:
                parts.append(submitted_jobs_text(submitted))
        parts.append(self._removal_catalogue_note([row for _index, row in matched]))
        if self._row_remover is not None:
            parts.append(self._row_remover.removal_note(keys))
        said = " ".join(part for part in parts if part)
        if not said or said.startswith("'"):
            return said
        return said[:1].lower() + said[1:]

    def _execute_removal(self, keys: Sequence[str]) -> None:
        rows_by_key = {row.key: index for index, row in enumerate(self._source_rows)}
        targets = [(rows_by_key[key], key) for key in dict.fromkeys(keys) if key in rows_by_key]
        if not targets:
            return
        target_keys = [key for _row, key in targets]
        if self._row_remover is not None:
            self._row_remover.remove_keys(target_keys)
        else:
            self.remove_requested.emit(target_keys)
        remaining = {row.key for row in self._source_rows}
        gone = [row for row, key in targets if key not in remaining]
        if gone:
            focus_table_after_removal(self._sources_table, gone[0])

    def _remove_source_keys(self, keys: Sequence[str]) -> None:
        """Remove the sites ``keys`` name after confirming.

        With :attr:`_ALLOWS_JOB_REMOVAL`, every listed row can be removed
        (including rows with jobs and read-only completed results). Otherwise
        only chosen sites that have not run are removed.
        """

        rows_by_key = {row.key: index for index, row in enumerate(self._source_rows)}
        keys = [key for key in dict.fromkeys(keys) if self._key_is_removable(key)]
        removable = [rows_by_key[key] for key in keys]
        if not keys:
            return
        if self._ALLOWS_JOB_REMOVAL:
            if not self._confirm_removal(keys):
                return
            self._execute_removal(keys)
            return
        count = plural(len(keys), "site")
        if not workflow_table_utils.confirm_destructive(
            self,
            "Remove site" if len(keys) == 1 else "Remove sites",
            f"Remove {count} from {self._PAGE_TITLE}?",
            removal_detail_text(
                [self._source_rows[row] for row in removable], all_rows=self._source_rows
            ),
            f"Remove {count}",
        ):
            return
        current_rows_by_key = {row.key: index for index, row in enumerate(self._source_rows)}
        targets = [
            (current_rows_by_key[key], key)
            for key in keys
            if key in current_rows_by_key and self._key_is_removable(key)
        ]
        if not targets:
            return
        self.remove_requested.emit([key for _row, key in targets])
        remaining = {row.key for row in self._source_rows}
        gone = [row for row, key in targets if key not in remaining]
        if gone:
            focus_table_after_removal(self._sources_table, gone[0])
