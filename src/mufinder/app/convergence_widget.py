"""Cutoff-convergence configuration panel with workflow-aware CASTEP settings."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.convergence_types import CUTOFF_KEY_CODEC, CUTOFF_RANGE_EV
from mufinder.app.decimal_input import DecimalLineEdit
from mufinder.app.sweep_convergence_widget import GeneratorCountLabel, SweepConvergenceWidget
from mufinder.app.workflow_table_utils import reserve_button_width
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.text import plural
from mufinder.domain.workflows import stage_spec
from mufinder.castep_io.gui_metadata import infer_task

_DEFAULT_CUTOFF_RANGE: Mapping[str, object] = {
    "start": 300.0,
    "stop": 1400.0,
    "step": 100.0,
}
_FIRST_CUTOFF = 300.0
_CUTOFF_STEP = 20.0
_MAX_GENERATED_CUTOFFS = 5000
#: The cutoffs a sweep accepts, as messages write them (``1 to 10000 eV``).
_CUTOFF_RANGE_TEXT = f"{CUTOFF_RANGE_EV[0]:g} to {CUTOFF_RANGE_EV[1]:g} eV"
_RANGE_FIELDS_MESSAGE = f"Start and stop must be {_CUTOFF_RANGE_TEXT} and step 1 to 5000 eV."


class CutoffRangeDialog(QDialog):
    """Compact dialog for generating cutoff rows from a numeric range.

    ``listed`` are the cutoffs the table holds; a line under the fields says
    how many of the range's values are new and how many are listed already.
    """

    def __init__(
        self,
        defaults: Mapping[str, object] | None = None,
        parent: QWidget | None = None,
        *,
        listed: Iterable[float] = (),
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Generate cutoffs from range")

        defaults = defaults or {}
        start = float(defaults.get("start", 300.0))
        stop = float(defaults.get("stop", 1400.0))
        step = float(defaults.get("step", 100.0))

        self._start = DecimalLineEdit(self)
        self._start.setRange(*CUTOFF_RANGE_EV)
        self._start.setValue(start)

        self._stop = DecimalLineEdit(self)
        self._stop.setRange(*CUTOFF_RANGE_EV)
        self._stop.setValue(stop)

        self._step = DecimalLineEdit(self)
        self._step.setRange(1.0, 5000.0)
        self._step.setValue(step)

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        ok_button = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_button is not None:
            ok_button.setText("Generate cutoffs")
            ok_button.setDefault(True)
            reserve_button_width(ok_button, "Generate cutoffs", "Generate 9999 cutoffs")

        def _update_accept_button(count: int | None) -> None:
            if ok_button is None:
                return
            ok_button.setText(
                f"Generate {plural(count, 'cutoff')}" if count else "Generate cutoffs"
            )

        self._count = GeneratorCountLabel(
            ("cutoff", "cutoffs"),
            listed,
            self,
            on_new_count=_update_accept_button,
        )

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.addRow("Start (eV)", self._start)
        form.addRow("Stop (eV)", self._stop)
        form.addRow("Step (eV)", self._step)
        layout.addLayout(form)
        layout.addWidget(self._count)
        layout.addWidget(self._buttons)

        self._buttons.accepted.connect(self._accept_if_valid)
        self._buttons.rejected.connect(self.reject)
        self._count.follow((self._start, self._stop, self._step), self._checked_values)

    def values(self) -> tuple[float, ...]:
        """Return the generated cutoff list implied by the current controls.

        Each value is what its row's text reads back as, so it equals a listed
        cutoff with the same text.
        """
        start = self._start.value()
        stop = self._stop.value()
        step = self._step.value()

        values: list[float] = []
        current = start
        while current <= stop + (step * 1e-6):
            # The tolerance lets in a last value a rounding error past stop;
            # it is stop itself, so no value is beyond the range.
            last = min(current, stop)
            values.append(CUTOFF_KEY_CODEC.parse(CUTOFF_KEY_CODEC.format(last)))
            current += step
            if len(values) > _MAX_GENERATED_CUTOFFS:
                raise ValueError(f"Generated range exceeded {_MAX_GENERATED_CUTOFFS} rows.")
        return tuple(values)

    def defaults_state(self) -> dict[str, object]:
        """Persistable dialog state for later reopenings."""
        return {
            "start": self._start.value(),
            "stop": self._stop.value(),
            "step": self._step.value(),
        }

    def _problem(self) -> tuple[str, str] | None:
        """Return the title and text of what is wrong with the range, or ``None``.

        The fields are read as typed, so a blank or out-of-range field is not
        counted, or generated, as the last value the field held.
        """
        for field in (self._start, self._stop, self._step):
            try:
                typed = float(field.text().strip())
            except ValueError:
                typed = math.nan
            if not field.minimum() <= typed <= field.maximum():
                return "Invalid range", _RANGE_FIELDS_MESSAGE
        if self._step.value() <= 0:
            return "Invalid range", "Step must be positive."
        if self._stop.value() < self._start.value():
            return "Invalid range", "Stop must be greater than or equal to start."
        try:
            self.values()
        except ValueError as exc:
            return "Range too large", str(exc)
        return None

    def _checked_values(self) -> tuple[float, ...]:
        """Return :meth:`values`; raise ``ValueError`` saying what is wrong with the range."""
        problem = self._problem()
        if problem is not None:
            raise ValueError(problem[1])
        return self.values()

    def _accept_if_valid(self) -> None:
        problem = self._problem()
        if problem is not None:
            QMessageBox.warning(self, *problem)
            return
        self.accept()


class CutoffConvergenceWidget(SweepConvergenceWidget):
    """UI for configuring cutoff convergence sweeps and per-cutoff parameters."""

    #: The rows' keys and how many rows go with them (:meth:`_request_removals`).
    remove_cutoff_requested = Signal(object, int)

    _CODEC = CUTOFF_KEY_CODEC
    _WORKFLOW_STAGE = "convergence_cutoff"
    _SWEEP_PARAMETER = "cut_off_energy"
    _KEYS_STATE_FIELD = "cutoff_energies"
    _ROWS_STATE_FIELD = "cutoff_parameter_rows"
    _ROW_KEY_FIELD = "cutoff"
    _DEFAULT_RANGE_STATE = _DEFAULT_CUTOFF_RANGE
    _REMOVE_SIGNAL = "remove_cutoff_requested"

    _TITLE = stage_spec(WorkflowStage.CONVERGENCE_CUTOFF).title
    _SUBTITLE = "Check whether cutoff settings are accurate enough before production runs."
    _SWEEP_GROUP_TITLE = "Cutoff sweeps"
    _TABLE_NOUN = "Cutoffs"
    _KEY_COLUMN_LABEL = "Cutoff energy (eV)"
    _ADD_BUTTON_TEXT = "Add cutoff"
    _GENERATE_BUTTON_TEXT = "Generate from range…"
    _EXAMINE_BUTTON_TEXT = "Examine cutoff convergence"
    _EXAMINE_READY_TOOLTIP = "Analyse completed cutoff energy and force trends."
    _EXAMINE_WAITING_TOOLTIP = (
        "Need at least two completed cutoffs with both total energy and max-force results."
    )
    _LOCKED_KEY_TOOLTIP = (
        "Cutoff value is locked once this row has been queued for execution or has entered "
        "execution history."
    )
    _HELD_KEY_TOOLTIP = (
        "Cutoff value is locked once this row has a job.\n"
        "To change it, remove the row and add the value again."
    )
    _REMOVE_ROW_TOOLTIP = "Remove this cutoff"
    _ROW_NOUN = "Cutoff"
    _CONFIGURE_NOUN = "cutoff"
    _REMOVAL_NOUN = ("cutoff", "cutoffs")
    _DIALOG_SUBJECT = "cutoff parameters"
    _DIALOG_ROW_NOUN = "cutoffs"
    _INVALID_PARAMETERS_PREFIX = "Cutoff"
    _NO_SELECTION_MESSAGE = ("No cutoffs selected", "Select one or more cutoff rows first.")
    _INVALID_KEYS_MESSAGE = (
        "Invalid cutoff list",
        f"Cutoff values must be numbers from {_CUTOFF_RANGE_TEXT}.",
    )
    _NO_KEYS_MESSAGE = ("No cutoffs", "Add one or more cutoff energies first.")
    _DUPLICATE_KEYS_MESSAGE = ("Duplicate cutoffs", "Cutoff energies must be unique.")
    _REPEATED_VALUE_MESSAGE = (
        "Repeated cutoff",
        "Another row already holds this cutoff. Change it before configuring this row.",
    )
    _NO_HIGHER_VALUE_MESSAGE = (
        "No higher cutoff",
        f"The next cutoff would be above {CUTOFF_RANGE_EV[1]:g} eV, the highest a sweep accepts.",
    )
    _INVALID_VALUE_MESSAGE = (
        "Invalid cutoff",
        f"This row's cutoff is not a number from {_CUTOFF_RANGE_TEXT}. "
        "Change it before configuring this row.",
    )

    # -- Sweep hooks -------------------------------------------------------------

    def next_key(self, previous: float | None) -> float:
        return _FIRST_CUTOFF if previous is None else previous + _CUTOFF_STEP

    def generate_keys(self) -> tuple[float, ...] | None:
        dialog = CutoffRangeDialog(self._range_state, self, listed=self._listed_as_shown())
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        self._range_state = dialog.defaults_state()
        values = dialog.values() if accepted else None
        dialog.deleteLater()
        return values

    # -- Cutoff-only behaviour ---------------------------------------------------

    def _is_legacy_default_row(self, values: Mapping[str, Any]) -> bool:
        # A task-only mapping is what the legacy-restore path used to write for
        # a default row; the parameter dialog cannot produce one. Reading it
        # back as "defaults" repairs rows saved that way, so they match the
        # definition their jobs ran under again.
        task_only = {"task": self._default_params.get("task", infer_task(self._WORKFLOW_STAGE))}
        return values == task_only

    def _restore_legacy_parameters(self, state: Mapping[str, Any], keys: tuple[Any, ...]) -> None:
        # Only a legacy state (or a definition's configuration) carries
        # shared_params/overrides. A current state whose rows all use the
        # defaults has no cutoff_parameter_rows and no shared_params, so it
        # never reaches here: reading it as legacy would pin every row to an
        # explicit task-only parameter set, so the rows would stop matching the
        # definition their jobs ran under and be submitted again.
        shared = state.get("shared_params", {})
        shared_clean = (
            self._sanitize({str(name): raw for name, raw in shared.items()})
            if isinstance(shared, dict)
            else dict(self._default_params)
        )
        if "task" not in shared_clean:
            shared_clean["task"] = infer_task(self._WORKFLOW_STAGE)
        shared_advanced = {
            str(name) for name in state.get("shared_added_advanced", []) if isinstance(name, str)
        }

        overrides_by_cutoff: dict[float, dict[str, object]] = {}
        override_advanced: dict[float, set[str]] = {}
        for entry in state.get("overrides", []):
            if not isinstance(entry, dict):
                continue
            params = self._sanitize(
                {str(name): raw for name, raw in dict(entry.get("params", {})).items()}
            )
            advanced = {
                name for name in params if name in self._specs_by_name and params[name] is not None
            }
            for raw_cutoff in entry.get("cutoffs", []):
                cutoff = self._CODEC.coerce_shown(raw_cutoff)
                if cutoff is None:
                    continue
                overrides_by_cutoff[cutoff] = dict(params)
                override_advanced[cutoff] = set(advanced)

        for cutoff in keys:
            merged = dict(shared_clean)
            merged.update(overrides_by_cutoff.get(cutoff, {}))
            advanced_names = set(shared_advanced).union(override_advanced.get(cutoff, set()))
            self._set_parameter_values(cutoff, merged, advanced_names)


# Public import alias with no in-repo caller; see docs/compatibility_policy.rst.
ConvergenceWidget = CutoffConvergenceWidget
