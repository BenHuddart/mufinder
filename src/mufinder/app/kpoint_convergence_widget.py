"""K-point convergence configuration panel with workflow-aware CASTEP settings."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QIntValidator
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.convergence_types import KPOINT_GRID_AXIS_RANGE, KPOINT_GRID_CODEC, KPointGrid
from mufinder.app.decimal_input import DecimalLineEdit
from mufinder.app.sweep_convergence_widget import GeneratorCountLabel, SweepConvergenceWidget
from mufinder.castep_io.types import ValueWithUnit
from mufinder.science.kpoint_grids import (
    format_kpoint_grid,
    generate_kpoint_grids,
    grid_from_spacing,
    lattice_matches,
)

_DEFAULT_KPOINT_SPACING = 0.04
# The count line lists the grids on every keystroke; past this many k-points
# along one axis it says so instead.
_COUNTED_AXIS_LIMIT = 1000
#: The values a grid axis may take, as messages write them (``1 to 9999``).
_GRID_AXIS_RANGE_TEXT = f"{KPOINT_GRID_AXIS_RANGE[0]} to {KPOINT_GRID_AXIS_RANGE[1]}"
_SPACING_RANGE_MESSAGE = "Type a minimum spacing between 0.001 and 10 Å⁻¹."
_FIRST_GRID: KPointGrid = (1, 1, 1)


def _grid_up(grid: KPointGrid) -> KPointGrid:
    """One more k-point along every axis, short of the most an axis may take."""

    top = KPOINT_GRID_AXIS_RANGE[1]
    return (min(grid[0] + 1, top), min(grid[1] + 1, top), min(grid[2] + 1, top))


class KPointSpacingDialog(QDialog):
    """Dialog for generating Monkhorst-Pack grids from a spacing target.

    Given the cell's ``lattice`` and the ``listed`` grids, a line under the
    field says how many of the grids for the typed spacing are new and how many
    are listed already; without a lattice the line is hidden.
    """

    def __init__(
        self,
        defaults: Mapping[str, object] | None = None,
        parent: QWidget | None = None,
        *,
        lattice: Sequence[Sequence[float]] | None = None,
        listed: Iterable[KPointGrid] = (),
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Generate K-Point Grids")

        defaults = defaults or {}
        spacing = float(defaults.get("spacing", _DEFAULT_KPOINT_SPACING))

        self._spacing = DecimalLineEdit(self)
        self._spacing.setDecimals(4)
        self._spacing.setRange(0.001, 10.0)
        self._spacing.setSingleStep(0.01)
        self._spacing.setValue(spacing)
        self._spacing.setToolTip(
            "Minimum KPOINT_MP_SPACING for the sweep, in Å⁻¹. The generator "
            "walks CASTEP's spacing curve and emits every distinct grid from "
            "(1, 1, 1) up to the grid CASTEP would produce at this spacing."
        )

        self._count = GeneratorCountLabel(("grid", "grids"), listed, self)
        self._count.setVisible(lattice is not None)

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.addRow("Minimum spacing (Å⁻¹)", self._spacing)
        layout.addLayout(form)
        layout.addWidget(self._count)
        layout.addWidget(self._buttons)

        self._buttons.accepted.connect(self._accept_typed_spacing)
        self._buttons.rejected.connect(self.reject)
        if lattice is not None:
            self._count.follow((self._spacing,), lambda: self._typed_grids(lattice))

    def spacing(self) -> float:
        return float(self._spacing.value())

    def defaults_state(self) -> dict[str, object]:
        return {"spacing": float(self._spacing.value())}

    def _typed_spacing(self) -> float | None:
        """The spacing as typed, or ``None`` when it is not a number in range."""

        try:
            typed = float(self._spacing.text().strip())
        except ValueError:
            return None
        if not self._spacing.minimum() <= typed <= self._spacing.maximum():
            return None
        return typed

    def _accept_typed_spacing(self) -> None:
        if self._typed_spacing() is None:
            QMessageBox.warning(self, "Invalid spacing", _SPACING_RANGE_MESSAGE)
            return
        self.accept()

    def _typed_grids(self, lattice: Sequence[Sequence[float]]) -> tuple[KPointGrid, ...]:
        """The grids for the spacing as typed, for the count line.

        Counted from the text itself, not the field's clamped value, so a
        spacing still being typed is not counted as another one. Raises
        ``ValueError`` for a spacing out of range, or one so fine that listing
        its grids on every keystroke would stall the dialog.
        """

        typed = self._typed_spacing()
        if typed is None:
            raise ValueError(_SPACING_RANGE_MESSAGE)
        largest = grid_from_spacing(lattice, typed)
        if max(largest) > _COUNTED_AXIS_LIMIT:
            raise ValueError(f"Grids up to {format_kpoint_grid(largest)}: too many to count here.")
        return generate_kpoint_grids(lattice, typed)


class KPointGridDialog(QDialog):
    """Small helper dialog for entering one Monkhorst-Pack grid triplet."""

    def __init__(self, grid: KPointGrid = _FIRST_GRID, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add K-Point Grid")

        validator = QIntValidator(*KPOINT_GRID_AXIS_RANGE, self)

        self._nx = QLineEdit(str(int(grid[0])), self)
        self._ny = QLineEdit(str(int(grid[1])), self)
        self._nz = QLineEdit(str(int(grid[2])), self)
        for field in (self._nx, self._ny, self._nz):
            field.setValidator(validator)
            field.setMaxLength(len(str(KPOINT_GRID_AXIS_RANGE[1])))
            field.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Enter Monkhorst-Pack grid integers", self))

        row = QHBoxLayout()
        row.addWidget(self._nx)
        row.addWidget(QLabel("x", self))
        row.addWidget(self._ny)
        row.addWidget(QLabel("x", self))
        row.addWidget(self._nz)
        layout.addLayout(row)
        layout.addWidget(self._buttons)

        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        self._nx.textChanged.connect(self._refresh_ok_state)
        self._ny.textChanged.connect(self._refresh_ok_state)
        self._nz.textChanged.connect(self._refresh_ok_state)

        self._refresh_ok_state()

    def _refresh_ok_state(self) -> None:
        ok_button = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_button is None:
            return
        ok_button.setEnabled(
            bool(self._nx.hasAcceptableInput())
            and bool(self._ny.hasAcceptableInput())
            and bool(self._nz.hasAcceptableInput())
        )

    def grid(self) -> KPointGrid:
        return (int(self._nx.text()), int(self._ny.text()), int(self._nz.text()))


class KPointConvergenceWidget(SweepConvergenceWidget):
    """UI for configuring k-point convergence sweeps and per-grid parameters."""

    remove_grid_requested = Signal(object)

    _CODEC = KPOINT_GRID_CODEC
    _WORKFLOW_STAGE = "convergence_kpoint"
    _SWEEP_PARAMETER = "kpoint_mp_grid"
    _KEYS_STATE_FIELD = "kpoint_grids"
    _ROWS_STATE_FIELD = "kpoint_parameter_rows"
    _ROW_KEY_FIELD = "grid"
    _DEFAULT_RANGE_STATE = {"spacing": _DEFAULT_KPOINT_SPACING}
    _REMOVE_SIGNAL = "remove_grid_requested"
    _KEY_COLUMN_WIDTH = 128

    _TITLE = "K-Point Convergence"
    _SUBTITLE = "Refine k-point sampling so energies and forces are stable."
    _SWEEP_GROUP_TITLE = "K-Point Grid Sweeps"
    _TABLE_NOUN = "K-Point Grids"
    _KEY_COLUMN_LABEL = "K-Point Grid"
    _ADD_BUTTON_TEXT = "Add Grid"
    _GENERATE_BUTTON_TEXT = "Generate From Spacing…"
    _EXAMINE_BUTTON_TEXT = "Examine K-Point Convergence"
    _EXAMINE_READY_TOOLTIP = "Analyse completed k-point energy and force trends."
    _EXAMINE_WAITING_TOOLTIP = (
        "Need at least two completed grids with both total energy and max-force results."
    )
    _LOCKED_KEY_TOOLTIP = (
        "K-point grid is locked once this row has been queued for execution or has entered "
        "execution history."
    )
    _REMOVE_ROW_TOOLTIP = "Remove this k-point grid"
    _ROW_NOUN = "K-Point Grid"
    _CONFIGURE_NOUN = "grid"
    _REMOVAL_NOUN = ("grid", "grids")
    _DIALOG_SUBJECT = "K-Point Parameters"
    _DIALOG_INTRO_PREFIX = "Included grids: "
    _INVALID_PARAMETERS_PREFIX = "Grid"
    _NO_SELECTION_MESSAGE = ("No grids selected", "Select one or more k-point rows first.")
    _INVALID_KEYS_MESSAGE = (
        "Invalid grid list",
        f"K-point grids must be three whole numbers from {_GRID_AXIS_RANGE_TEXT}.",
    )
    _NO_KEYS_MESSAGE = ("No grids", "Add one or more k-point grids first.")
    _DUPLICATE_KEYS_MESSAGE = ("Duplicate grids", "K-point grids must be unique.")
    _REPEATED_VALUE_MESSAGE = (
        "Repeated grid",
        "Another row already holds this grid. Change it before configuring this row.",
    )
    _INVALID_VALUE_MESSAGE = (
        "Invalid grid",
        f"This row's grid is not three whole numbers from {_GRID_AXIS_RANGE_TEXT}. "
        "Change it before configuring this row.",
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        # The cell the workflow uses now. The cell a sweep's grids were generated
        # for is kept with that sweep's tab; a mismatch shows the regenerate warning.
        self._current_cell_id: str | None = None
        self._current_lattice: list[list[float]] | None = None
        self._sweep_tabs.currentChanged.connect(lambda *_: self._refresh_generation_warning())

    def _table_added(self, table: QTableWidget) -> None:
        # The warning follows the rows of the sweep on show: it hides while its
        # table is empty.
        model = table.model()
        model.rowsInserted.connect(
            lambda *_: (
                self._refresh_generation_warning() if self._sweep_tabs.on_show(table) else None
            )
        )
        model.rowsRemoved.connect(lambda *_: self._on_rows_removed(table))

    def _on_rows_removed(self, table: QTableWidget) -> None:
        # With every grid of a sweep gone nothing generated is listed, so its
        # record goes too: grids added by hand next are not taken for another
        # cell's.
        tab = next((tab for tab in self._tab_states if tab.table is table), None)
        if tab is not None and table.rowCount() == 0:
            tab.extra.pop("generated_for_cell_id", None)
            tab.extra.pop("generated_for_lattice", None)
        self._refresh_generation_warning()

    @property
    def _generation_cell_id(self) -> str | None:
        """The cell the grids of the sweep the row code works on were generated for."""

        return self._tab().extra.get("generated_for_cell_id")

    @_generation_cell_id.setter
    def _generation_cell_id(self, value: str | None) -> None:
        self._tab().extra["generated_for_cell_id"] = value

    @property
    def _generation_lattice(self) -> list[list[float]] | None:
        return self._tab().extra.get("generated_for_lattice")

    @_generation_lattice.setter
    def _generation_lattice(self, value: list[list[float]] | None) -> None:
        self._tab().extra["generated_for_lattice"] = value

    # -- Sweep hooks -------------------------------------------------------------

    def next_key(self, previous: KPointGrid | None) -> KPointGrid:
        """Return the next grid up from ``previous`` that is not listed yet.

        One more k-point along every axis, repeated past any grid already in
        the table, so accepting it never adds a duplicate.
        """

        listed = set(self._collect_keys(strict=False))
        grid = _FIRST_GRID if previous is None else _grid_up(previous)
        while grid in listed and _grid_up(grid) != grid:
            grid = _grid_up(grid)
        return grid

    def prompt_new_key(self) -> KPointGrid | None:
        dialog = KPointGridDialog(grid=self.next_key(self._highest_key()), parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return dialog.grid()

    def generate_keys(self) -> tuple[KPointGrid, ...] | None:
        if self._current_lattice is None:
            QMessageBox.warning(
                self, "No simulation cell", "Select or create a simulation cell first."
            )
            return None

        dialog = KPointSpacingDialog(
            self._range_state,
            self,
            lattice=self._current_lattice,
            listed=self._listed_as_shown(),
        )
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        self._range_state = dialog.defaults_state()
        spacing = dialog.spacing()
        dialog.deleteLater()
        if not accepted:
            return None
        try:
            generated = generate_kpoint_grids(self._current_lattice, spacing)
        except ValueError as exc:
            QMessageBox.warning(self, "Grid generation failed", str(exc))
            return None

        # The list is recorded as generated for this cell only when it holds no
        # grids generated for another one: those stay listed, so the warning
        # stays until they are removed and the grids are generated again.
        if (
            self._generation_lattice is None
            or lattice_matches(self._generation_lattice, self._current_lattice)
            or not self._collect_keys(strict=False)
        ):
            self._generation_cell_id = self._current_cell_id
            self._generation_lattice = [list(row) for row in self._current_lattice]
        self._refresh_generation_warning()
        return generated

    # -- Project state pushed in -------------------------------------------------

    def set_cutoff_default(self, cutoff_energy: float | None) -> None:
        if cutoff_energy is None:
            self._default_params.pop("cut_off_energy", None)
        else:
            self._default_params["cut_off_energy"] = ValueWithUnit(float(cutoff_energy), "eV")
            self._drop_shared_default_conflicts("cut_off_energy")

    def _drop_shared_default_conflicts(self, explicit_name: str) -> None:
        """Drop shared defaults that are mutually exclusive with ``explicit_name``.

        Once a value is explicitly determined for a keyword (e.g. the
        project's cutoff energy convergence result), any other shared
        default that CASTEP treats as mutually exclusive with it (e.g. the
        ``basis_precision`` schema default) must be removed. Otherwise every
        unconfigured grid row inherits both values and fails validation with
        a "conflicts with" error until the user manually opens and confirms
        the row's Configure dialog.
        """
        spec = self._specs_by_name.get(explicit_name)
        if spec is None:
            return
        for conflict in spec.mutually_exclusive_with:
            self._default_params.pop(conflict, None)

    def set_generation_context(
        self,
        *,
        structure_id: str | None,
        lattice_vectors: list[list[float]] | None,
    ) -> None:
        self._current_cell_id = structure_id
        self._current_lattice = lattice_vectors
        self._refresh_generation_warning()

    def _refresh_generation_warning(self) -> None:
        with self._on_tab(self._shown_tab()):
            self._refresh_generation_warning_of_shown_sweep()

    def _refresh_generation_warning_of_shown_sweep(self) -> None:
        # With no grids listed there is nothing to warn about.
        if (
            self._shown_tab().table.rowCount() == 0
            or self._generation_lattice is None
            or self._current_lattice is None
        ):
            self._warning_label.hide()
            return
        if lattice_matches(self._generation_lattice, self._current_lattice):
            self._warning_label.hide()
            return

        self._warning_label.setText(
            "K-point grids were generated for a different simulation cell. Remove the old "
            "grids and generate them again before running new jobs."
        )
        self._warning_label.show()

    # -- Form state --------------------------------------------------------------

    def _extra_state(self) -> dict[str, Any]:
        return {
            "generated_for_cell_id": self._generation_cell_id,
            "generated_for_lattice": self._generation_lattice,
        }

    def _restore_extra_state(self, state: Mapping[str, Any]) -> None:
        generated_cell = state.get("generated_for_cell_id")
        self._generation_cell_id = str(generated_cell) if isinstance(generated_cell, str) else None

        generated_lattice = state.get("generated_for_lattice")
        if isinstance(generated_lattice, list) and len(generated_lattice) == 3:
            self._generation_lattice = [
                list(row) for row in generated_lattice if isinstance(row, list)
            ]
        else:
            self._generation_lattice = None
        self._refresh_generation_warning()
