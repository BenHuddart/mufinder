"""UEP source-job configuration panel and completed-source launch controls.

The row scaffold is :class:`~mufinder.app.workflow_row_widget.RowTableWidget`;
this module adds the source-structure selector, the UEP parameter surface, the
result columns and the per-row analysis wizard button.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.selection_snapshot import SelectionSnapshotPushButton
from mufinder.app.theme import style_hint_text
from mufinder.app.uep_types import SupercellMatrix, UepConfig, UepRunState, UepSourceRow
from mufinder.app.workflow_parameters import (
    STRUCTURE_CONTROLLED_CELL_KEYWORDS,
    clone_spec_for_workflow,
    drop_explicit_conflicts,
    reorder_workflow_parameter_specs,
    sanitize_parameter_mapping,
    seed_cutoff_energy_default,
    seed_xc_functional_default,
    workflow_default_params,
)
from mufinder.app.workflow_row_widget import _UNSET_RUNTIME, RowEntry, RowTableWidget
from mufinder.app.workflow_table_utils import (
    name_row_control,
    set_workflow_table_item,
    workflow_row_is_locked,
)
from mufinder.castep_io.gui_metadata import get_gui_keyword_specs_for_files
from mufinder.castep_io.schema import KeywordSpec


#: The shared rows whose schema default a row without its own value writes:
#: ``basis_precision`` (until the project has a default cutoff) and
#: ``elec_energy_tol``. The cutoff and the k-point grid come from the project.
_SCHEMA_DEFAULT_NAMES = frozenset({"basis_precision", "elec_energy_tol"})


def _normalize_uep_name_prefix(value: object) -> str:
    prefix = str(value).strip() or "uep"
    return "uep" if prefix == "uep_source" else prefix


class UEPWidget(RowTableWidget):
    """UI for configuring UEP source CASTEP jobs and launching analysis for completed rows.

    A UEP row stores the parameter dialog's values with the source-job task and
    the formatted-density flag pinned, rather than the diff from its defaults,
    except that Basis Precision and SCF Energy Tolerance left at the page
    default are not stored unless the row already stores them, so a row left at
    ``FINE`` still takes a project cutoff adopted later.
    """

    _LABEL_COLUMN = 0
    _SUPERCELL_COLUMN = 1
    _STATUS_COLUMN = 2
    _TOTAL_ENERGY_COLUMN = 3
    _CONFIGURE_COLUMN = 4
    _WIZARD_COLUMN = 5
    _REMOVE_COLUMN = 6
    _COLUMN_HEADERS = (
        "Label",
        "Supercell",
        "Status",
        "Total Energy (eV)",
        "Parameters",
        "Analysis",
        "",
    )
    _FLEX_COLUMN_WEIGHTS = {
        _LABEL_COLUMN: 3,
        _SUPERCELL_COLUMN: 3,
        _TOTAL_ENERGY_COLUMN: 3,
    }

    _WORKFLOW_STAGE = "uep"
    _PINNED_PARAMS = {"write_formatted_density": True}
    _DIALOG_SUBJECT = "UEP parameters"
    _DIALOG_ROW_NOUN = "UEP source jobs"
    _DIALOG_INTRO = (
        "UEP source jobs are CASTEP single-point calculations. "
        "Formatted density output stays enabled because the UEP analysis requires `.den_fmt`."
    )
    _LOCKED_DIALOG_VALUES = {
        "task": "SINGLEPOINT",
        "write_formatted_density": "TRUE (required for UEP source analysis)",
    }
    _EMPTY_STATUS = "ready"
    _CONFIGURE_NOUN = "UEP source job"
    _ROW_LABEL_TEMPLATE = "source_{number:02d}"
    _NAME_PREFIX_DEFAULT = "uep"
    _NO_ROWS_MESSAGE = "Add at least one UEP source job."

    source_structure_selection_requested = Signal(object)
    wizard_requested = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._source_structure_options: list[tuple[str, str]] = []
        self._updating_source_structure = False
        self._source_structure_summary = QLabel("Using the host structure.")
        self._source_structure_summary.setWordWrap(True)
        style_hint_text(self._source_structure_summary)
        self._source_structure_combo = QComboBox()

        source_group = QGroupBox("Source Structure")
        source_layout = QVBoxLayout(source_group)
        source_layout.setContentsMargins(10, 8, 10, 8)
        selector_row = QHBoxLayout()
        source_structure_label = QLabel("Structure")
        source_structure_label.setBuddy(self._source_structure_combo)
        selector_row.addWidget(source_structure_label)
        selector_row.addWidget(self._source_structure_combo, 1)
        source_layout.addLayout(selector_row)
        source_layout.addWidget(self._source_structure_summary)

        self._build_layout(
            title="UEP",
            subtitle=(
                "Create CASTEP single-point source jobs that write formatted densities for "
                "unperturbed electrostatic potential analysis."
            ),
            table_group_title="UEP Source Jobs",
            preamble=(source_group,),
            separate_run_group=False,
        )
        self._connect_signals()
        self._source_structure_combo.currentIndexChanged.connect(self._on_source_structure_changed)

    def _build_parameter_specs(self) -> list[KeywordSpec]:
        adjusted: list[KeywordSpec] = []
        for spec in get_gui_keyword_specs_for_files(
            files=("param", "cell"),
            workflow_stage="uep",
            include_advanced=True,
        ):
            if spec.file == "cell" and spec.name in STRUCTURE_CONTROLLED_CELL_KEYWORDS:
                continue
            # write_formatted_density is locked on but shown; kpoint_mp_grid /
            # kpoint_mp_spacing render as a mutually exclusive radio pair, so
            # both sit in the basic view, as in the relaxation workflows.
            if spec.name in ("write_formatted_density", "kpoint_mp_grid", "kpoint_mp_spacing"):
                adjusted.append(
                    clone_spec_for_workflow(spec, workflow_stage="uep", basic=True, advanced=True)
                )
                continue
            adjusted.append(spec)
        return reorder_workflow_parameter_specs(adjusted)

    def _initial_default_params(self) -> dict[str, object]:
        return {
            **workflow_default_params(
                [spec for spec in self._specs if spec.name in _SCHEMA_DEFAULT_NAMES],
                workflow_stage="uep",
            ),
            "task": "SINGLEPOINT",
            "symmetry_generate": True,
            "write_formatted_density": True,
        }

    def set_project_defaults(
        self,
        *,
        cutoff_energy: float | None,
        kpoint_grid: tuple[int, int, int] | None,
        kpoint_reference_lattice: list[list[float]] | None = None,
        xc_functional: str | None = None,
    ) -> None:
        """Seed row defaults from the project defaults (shown by the strip)."""
        with self._suspend_state_emission():
            seed_xc_functional_default(self._default_params, xc_functional, schema_default=None)
            self._supercells.set_kpoint_reference(kpoint_grid, kpoint_reference_lattice)
            seed_cutoff_energy_default(
                self._default_params,
                cutoff_energy,
                page_defaults=self._initial_default_params(),
                specs_by_name=self._specs_by_name,
            )
            if kpoint_grid is not None:
                self._default_params["kpoint_mp_grid"] = tuple(int(value) for value in kpoint_grid)
            else:
                self._default_params.pop("kpoint_mp_grid", None)
            self._refresh_all_rows()

    def set_source_structure_options(
        self,
        options: list[dict[str, object]],
        *,
        selected_id: str | None = None,
        summary: str | None = None,
    ) -> None:
        with self._suspend_state_emission():
            self._source_structure_options = []
            self._updating_source_structure = True
            try:
                self._source_structure_combo.clear()
                for option in options:
                    identifier = str(option.get("id", "")).strip()
                    label = str(option.get("label", "")).strip()
                    if not identifier or not label:
                        continue
                    self._source_structure_options.append((identifier, label))
                    self._source_structure_combo.addItem(label, identifier)
                index = 0
                if selected_id:
                    found = self._source_structure_combo.findData(selected_id)
                    if found >= 0:
                        index = found
                if self._source_structure_combo.count():
                    self._source_structure_combo.setCurrentIndex(index)
            finally:
                self._updating_source_structure = False

            self._source_structure_combo.setEnabled(self._source_structure_combo.count() > 0)
            self._source_structure_summary.setText(summary or "Using the host structure.")

    def selected_source_structure_id(self) -> str | None:
        data = self._source_structure_combo.currentData()
        if isinstance(data, str) and data.strip():
            return data.strip()
        return None

    def _stored_row_values(self, row_id: int, values: Mapping[str, object]) -> dict[str, object]:
        # A page default the dialog hands back untouched is left to the page,
        # so it follows the project cutoff; one the row already stores stays.
        previous = self._row_parameter_values.get(row_id, {})
        stored = super()._stored_row_values(row_id, values)
        for name in _SCHEMA_DEFAULT_NAMES:
            if (
                name in stored
                and name not in previous
                and stored[name] == self._default_params.get(name)
            ):
                del stored[name]
        return stored

    def _locked_runtime(self, runtime: Any) -> UepRunState | None:
        if (
            isinstance(runtime, UepRunState)
            and runtime.ran_parameters is not None
            and workflow_row_is_locked(self._runtime_status(runtime))
        ):
            return runtime
        return None

    def _locked_runtime_for_row(
        self, row_id: int, *, runtime: Any = _UNSET_RUNTIME
    ) -> UepRunState | None:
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
        locked = self._locked_runtime_for_row(row_id, runtime=runtime)
        if locked is not None:
            return True, locked.ran_supercell_matrix
        return False, None

    def _added_advanced_for_row(self, row_id: int, *, runtime: Any = _UNSET_RUNTIME) -> set[str]:
        locked = self._locked_runtime_for_row(row_id, runtime=runtime)
        if locked is not None:
            return set(locked.ran_added_advanced)
        return super()._added_advanced_for_row(row_id)

    def _row_uses_recorded_settings(self, row_id: int, *, runtime: Any = _UNSET_RUNTIME) -> bool:
        return self._locked_runtime_for_row(row_id, runtime=runtime) is not None

    def _kpoint_tooltip(self, row_id: int, *, runtime: Any = _UNSET_RUNTIME) -> str:
        if self._row_uses_recorded_settings(row_id, runtime=runtime):
            return ""
        return super()._kpoint_tooltip(row_id, runtime=runtime)

    def _draft_params_for_row(self, row_id: int) -> dict[str, object]:
        # The row's effective values reflect what would land in the rendered
        # .cell: only ONE of kpoint_mp_grid / kpoint_mp_spacing, never both.
        # The defaults carry the project grid; a row that chose spacing drops
        # it, and a supercell row without its own choice gets the grid rescaled
        # to its supercell.
        effective = dict(self._default_params)
        row_values = self._row_parameter_values.get(row_id, {})
        effective.update(row_values)
        # A row's own cutoff or basis precision wins over the other's default.
        drop_explicit_conflicts(effective, self._specs_by_name, explicit_names=set(row_values))
        if "kpoint_mp_spacing" in row_values:
            effective.pop("kpoint_mp_grid", None)
        elif "kpoint_mp_grid" in row_values:
            effective.pop("kpoint_mp_spacing", None)
        elif (
            self._supercells.matrices.get(row_id) is not None
            and (suggested := self._supercells.suggested_grid(row_id)) is not None
        ):
            effective["kpoint_mp_grid"] = suggested
        effective.update(self._pinned_params())
        return effective

    def _effective_params_for_row(
        self, row_id: int, *, runtime: Any = _UNSET_RUNTIME
    ) -> dict[str, object]:
        # A locked row carrying recorded settings from the active source
        # structure's definition shows what its job actually ran with, without
        # mutating the shared draft used on other source structures.
        locked = self._locked_runtime_for_row(row_id, runtime=runtime)
        if locked is not None and locked.ran_parameters is not None:
            effective = sanitize_parameter_mapping(dict(locked.ran_parameters), self._specs_by_name)
            effective.update(self._pinned_params())
            return effective
        return self._draft_params_for_row(row_id)

    def create_row_cells(self, table: QTableWidget, row: int, row_id: int) -> None:
        set_workflow_table_item(table, row, self._TOTAL_ENERGY_COLUMN, "")
        wizard_button = SelectionSnapshotPushButton("Open wizard", table)
        wizard_button.selection_snapshot_key = row_id
        # The wizard runs on one row at a time, so it is never a multi-row target.
        wizard_button.propagates_to_selection = False
        wizard_button.clicked.connect(
            lambda _checked=False, btn=wizard_button: self._open_wizard(btn, row_id)
        )
        table.setCellWidget(row, self._WIZARD_COLUMN, wizard_button)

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
        del row_id, locked
        name_row_control(
            table.cellWidget(row, self._WIZARD_COLUMN),
            "Open wizard for",
            self._row_display_label(row, table=table),
        )
        self._set_float_item(
            row,
            self._TOTAL_ENERGY_COLUMN,
            None if runtime is None else runtime.total_energy,
            formatter=".6f",
            table=table,
        )
        wizard_button = table.cellWidget(row, self._WIZARD_COLUMN)
        if isinstance(wizard_button, QPushButton):
            wizard_button.setEnabled(
                status == "completed" and runtime is not None and bool(runtime.density_available)
            )
            wizard_button.setToolTip(
                ""
                if wizard_button.isEnabled()
                else "Complete the source job and ensure `.den_fmt`/`.castep` outputs are available first."
            )

    def _open_wizard(self, button: SelectionSnapshotPushButton, row_id: int) -> None:
        # The wizard runs on one row at a time, so it always opens for the
        # clicked row and never asks about the rest of the selection.
        button.selection_snapshot_rows = ()
        button.selection_snapshot_key = None
        location = self._row_location_for_id(row_id)
        if location is not None:
            table, row = location
            self.wizard_requested.emit(self._label_at_row(row, table=table))

    def _build_uep_config(self, rows: Sequence[RowEntry], *, use_recorded: bool) -> UepConfig:
        config_rows: list[UepSourceRow] = []
        for entry in rows:
            if use_recorded:
                runtime = self._runtime_state_at(entry.row, table=entry.table)
                use_override, matrix_override = self._display_supercell_matrix(
                    entry.row_id, runtime=runtime
                )
                matrix = (
                    matrix_override if use_override else self._supercells.matrices.get(entry.row_id)
                )
                params = self._effective_params_for_row(entry.row_id, runtime=runtime)
                added_advanced = self._added_advanced_for_row(entry.row_id, runtime=runtime)
            else:
                matrix = self._supercells.matrices.get(entry.row_id)
                params = self._draft_params_for_row(entry.row_id)
                added_advanced = set(self._row_added_advanced.get(entry.row_id, set()))
            config_rows.append(
                UepSourceRow(
                    label=entry.label,
                    supercell_matrix=matrix,
                    parameter_values=params,
                    added_advanced=tuple(sorted(added_advanced)),
                )
            )
        return UepConfig(
            name_prefix=_normalize_uep_name_prefix(self._name_prefix.text()),
            rows=tuple(config_rows),
        )

    def config_for_rows(self, rows: Sequence[RowEntry]) -> UepConfig:
        return self._build_uep_config(rows, use_recorded=True)

    def ownership_config_for_rows(self, rows: Sequence[RowEntry]) -> UepConfig:
        return self._build_uep_config(rows, use_recorded=False)

    def job_seed_prefix(self, *, table: QTableWidget) -> str:
        del table
        return _normalize_uep_name_prefix(self._name_prefix.text())

    def collect_state(self) -> dict[str, Any]:
        return {
            "name_prefix": _normalize_uep_name_prefix(self._name_prefix.text()),
            "rows": [
                {
                    "label": entry.label,
                    "supercell_matrix": self._supercell_matrix_state(entry.row_id),
                    "parameter_values": dict(self._row_parameter_values.get(entry.row_id, {})),
                    "added_advanced": sorted(self._row_added_advanced.get(entry.row_id, set())),
                }
                for entry in self._row_entries()
            ],
            "selected_source_structure_id": self.selected_source_structure_id(),
        }

    def set_form_state(self, state: dict[str, Any]) -> None:
        with self._restoring_form():
            self._set_name_prefix(_normalize_uep_name_prefix(state.get("name_prefix", "uep")))
            rows_payload = state.get("rows", [])
            for entry in rows_payload if isinstance(rows_payload, list) else []:
                if not isinstance(entry, dict):
                    continue
                row_id = self._allocate_row_id()
                default_label = self._new_row_label(row_id)
                label = str(entry.get("label", default_label)).strip() or default_label
                self._restore_row_fields(row_id, entry, params_key="parameter_values")
                self._insert_row(row_id, label)

            selected_source_structure_id = state.get("selected_source_structure_id")
            if isinstance(selected_source_structure_id, str) and selected_source_structure_id:
                index = self._source_structure_combo.findData(selected_source_structure_id)
                if index >= 0:
                    self._source_structure_combo.setCurrentIndex(index)

    def _on_source_structure_changed(self) -> None:
        if self._updating_source_structure:
            return
        selected = self.selected_source_structure_id()
        if selected is not None:
            self.source_structure_selection_requested.emit(selected)
        self._emit_state()
