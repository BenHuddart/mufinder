"""Magnetic Fields dialogs for manual muon sites, contact shells, and row parameters.

Provides:
- :class:`ContactShellDialog`: nearest-neighbour contact-shell ``nnn`` and ``rcont`` override
  with live tie warnings.
- :class:`ManualMuonSiteDialog`: compact entry dialog for adding a manual host-cell fractional
  muon site with live Cartesian coordinates, nearest-host-atom distance, and ``< 0.5 Å``
  clearance validation.
- :class:`HyperfineResultPickerDialog`: chooser when multiple completed Hyperfine Coupling
  results match a row's stopping site.
- :class:`MagneticFieldConfigureDialog`: single-row and ``<mixed>`` multi-row parameter
  editor enforcing the ``relaxed_structure`` invariant on distortion corrections, offering
  Hyperfine Coupling prefill, and validating measured bulk magnetisation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
import math
from typing import Any
from uuid import UUID

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.decimal_input import DecimalLineEdit, VectorInput
from mufinder.app.screen_utils import clamped_size
from mufinder.app.theme import (
    SPACING,
    card_margins,
    controls_scroll_area,
    form_spacing,
    page_margins,
    style_hint_text,
    style_inline_group,
    style_warning_text,
)
from mufinder.app.workflow_dialogs import included_rows_text
from mufinder.domain.models import (
    DEFAULT_CONTACT_COUPLING_UNIT,
    MagneticFieldRow,
    SavedSample,
    Structure,
    canonical_contact_coupling_unit,
)
from mufinder.domain.text import plural
from mufinder.science.ase_bridge import reduced_formula
from mufinder.science.magnetic_fields import (
    CONTACT_COUPLING_UNIT_OPTIONS,
    MagneticFieldOptions,
    contact_coupling_to_angstrom_minus3,
    contact_shell_tie_checker,
    muon_site_clearance_error,
    nearest_host_atom,
)
from mufinder.science.magnetic_structure import MagneticStructureError
from mufinder.services.hyperfine_results import (
    HANDOFF_COUPLING_UNIT,
    HyperfinePrefillCandidate,
    hyperfine_prefill_candidates_for_row,
)
from mufinder.services.magnetic_field_results import is_unrelaxed_site_source
from mufinder.services.magnetic_field_rows import (
    MagneticFieldConfigurePatchOutcome,
    MagneticFieldRowPatch,
    apply_magnetic_field_configure_patch,
    list_magnetic_field_rows,
    row_fractional_position,
    row_has_relaxed_structure,
    row_site_source,
)
from mufinder.services.magnetic_field_settings import (
    CONTACT_RADIUS_DECIMALS,
    MAX_CONTACT_NEIGHBOURS,
    MAX_CONTACT_RADIUS_ANG,
    MIN_CONTACT_RADIUS_ANG,
    MagneticFieldCalculationSettings,
    contact_rcont_or_default,
)
from mufinder.services.magnetic_field_sites import site_cartesian_position
from mufinder.services.magnetic_structures import magnetic_structure_model
from mufinder.services.project_document import ProjectDocument, active_host_structure

_DEFAULT_FIELD_OPTIONS = MagneticFieldOptions()
_MIXED_TEXT = "<mixed>"
_SAMPLE_SHAPE_LABELS: dict[str, str] = {
    "sphere": "Sphere",
    "infinite_plate": "Infinite plate",
    "plate": "Infinite plate",
    "ellipsoid": "Ellipsoid",
    "rectangular_prism": "Rectangular prism",
    "image_plate": "Plate from photo",
    "voxel_grid": "Voxel grid",
}
_VECTOR_BOX_OPTIONS: dict[str, Any] = {
    "text": "",
    "minimum": -1_000.0,
    "maximum": 1_000.0,
    "decimals": 6,
    "box_width": 84,
    "stretch": False,
}


def _default_manual_site_label(
    document: ProjectDocument | None,
    host_structure_id: UUID | None,
    existing_labels: Sequence[str] = (),
) -> str:
    taken = {str(label).strip().casefold() for label in existing_labels if str(label).strip()}
    if document is not None:
        taken.update(
            row.label.strip().casefold()
            for row in list_magnetic_field_rows(document, host_structure_id=host_structure_id)
            if row.label.strip()
        )
    number = 1
    while f"Manual site {number}".casefold() in taken:
        number += 1
    return f"Manual site {number}"


def _parse_decimal_edit(edit: DecimalLineEdit) -> float | None:
    text = edit.text().strip()
    if not text or not edit.hasAcceptableInput():
        return None
    try:
        parsed = float(text)
    except ValueError:
        return None
    if not math.isfinite(parsed):
        return None
    if not (edit.minimum() <= parsed <= edit.maximum()):
        return None
    return parsed


def _fractional_edits_error(edits: Sequence[DecimalLineEdit]) -> str | None:
    for edit in edits:
        text = edit.text().strip()
        if not text:
            return "Enter finite fractional coordinates (fx, fy, fz)."
        try:
            parsed = float(text)
        except ValueError:
            return "Enter finite fractional coordinates (fx, fy, fz)."
        if not math.isfinite(parsed):
            return "Enter finite fractional coordinates (fx, fy, fz)."
        if parsed < edit.minimum() or parsed > edit.maximum():
            return (
                "Fractional coordinates (fx, fy, fz) must be between "
                f"{edit.minimum():g} and {edit.maximum():g}."
            )
        if not edit.hasAcceptableInput():
            return "Enter valid fractional coordinates (fx, fy, fz)."
    return None


def _parse_fractional_edits(
    edits: Sequence[DecimalLineEdit],
) -> tuple[float, float, float] | None:
    values: list[float] = []
    for edit in edits:
        parsed = _parse_decimal_edit(edit)
        if parsed is None:
            return None
        values.append(parsed)
    return (values[0], values[1], values[2])


def _sample_summary_label(saved_sample: SavedSample) -> str:
    shape_key = str(saved_sample.sample.get("shape", "")).strip().lower()
    shape_label = _SAMPLE_SHAPE_LABELS.get(shape_key, shape_key.replace("_", " ").capitalize())
    name = saved_sample.name.strip() or "Sample"
    if shape_label and shape_label.casefold() not in name.casefold():
        return f"{name} ({shape_label})"
    return name


def _format_for_decimal_edit(value: float, *, decimals: int) -> str:
    """Format ``value`` so it satisfies ``DecimalLineEdit(..., decimals=decimals)``."""

    numeric = float(value)
    if not math.isfinite(numeric):
        return ""
    if numeric == 0.0:
        return "0"
    plain = f"{numeric:g}"
    mantissa = plain.lower().split("e", 1)[0]
    if "." not in mantissa or len(mantissa.split(".", 1)[1]) <= decimals:
        return plain
    sci = f"{numeric:.{decimals}e}"
    mant, exp = sci.split("e", 1)
    if "." in mant:
        mant = mant.rstrip("0").rstrip(".")
    return f"{mant}e{exp}"


def _format_text_for_decimal_edit(
    edit: DecimalLineEdit, text: str, numeric: float, *, decimals: int
) -> str:
    """Keep ``text`` when it satisfies ``edit``'s validator, else reformat ``numeric``."""

    stripped = text.strip()
    if stripped:
        mantissa = stripped.lower().split("e", 1)[0]
        if "." not in mantissa or len(mantissa.split(".", 1)[1]) <= decimals:
            try:
                parsed = float(stripped)
            except ValueError:
                parsed = float("nan")
            if math.isfinite(parsed) and edit.minimum() <= parsed <= edit.maximum():
                return stripped
    return _format_for_decimal_edit(numeric, decimals=decimals)


def _format_triplet(values: Sequence[float], *, decimals: int = 4) -> str:
    return f"({values[0]:.{decimals}f}, {values[1]:.{decimals}f}, {values[2]:.{decimals}f})"


class ContactShellDialog(QDialog):
    """Dialog for the nearest-neighbour contact-shell parameters."""

    def __init__(
        self,
        settings: MagneticFieldCalculationSettings = MagneticFieldCalculationSettings(),
        *,
        contact_tie_check: Callable[[int, float], Sequence[str]] | None = None,
        nnn_mixed: bool = False,
        rcont_mixed: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        """``contact_tie_check`` returns the contact-shell tie warnings for a
        Contact neighbours and radius pair; without it no warning is shown."""

        super().__init__(parent)
        self.setWindowTitle("Contact shell")
        self._contact_tie_check = contact_tie_check
        self._settings = settings
        self._nnn_mixed = bool(nnn_mixed)
        self._rcont_mixed = bool(rcont_mixed)
        self._nnn_edited = False
        self._rcont_edited = False

        layout = QVBoxLayout(self)
        if self._nnn_mixed or self._rcont_mixed:
            if self._nnn_mixed and self._rcont_mixed:
                notice = (
                    "Contact neighbours and contact radius differ across the selected rows. "
                    "Only values you change here will be updated."
                )
            elif self._nnn_mixed:
                notice = (
                    "Contact neighbours (nnn) differs across the selected rows. Leave it "
                    "unchanged to keep each row's value."
                )
            else:
                notice = (
                    "Contact radius (rcont) differs across the selected rows. Leave it "
                    "unchanged to keep each row's value."
                )
            self._mixed_hint = QLabel(notice, self)
            self._mixed_hint.setWordWrap(True)
            style_hint_text(self._mixed_hint)
            layout.addWidget(self._mixed_hint)
        else:
            self._mixed_hint = None

        form = QFormLayout()
        self._contact_nnn = QSpinBox(self)
        self._contact_nnn.setAccessibleName("Contact neighbours")
        if self._nnn_mixed:
            self._contact_nnn.setRange(0, MAX_CONTACT_NEIGHBOURS)
            self._contact_nnn.setSpecialValueText(_MIXED_TEXT)
            self._contact_nnn.setValue(0)
        else:
            self._contact_nnn.setRange(1, MAX_CONTACT_NEIGHBOURS)
            self._contact_nnn.setValue(int(settings.contact_nnn))
        self._contact_nnn.setToolTip(
            "Number of nearest magnetic ions whose 1/r³-weighted mean moment sets the contact "
            "field. Used only when a hyperfine coupling is set."
        )
        self._contact_rcont = QDoubleSpinBox(self)
        self._contact_rcont.setAccessibleName("Contact radius")
        self._contact_rcont.setDecimals(CONTACT_RADIUS_DECIMALS)
        self._contact_rcont.setSingleStep(0.5)
        if self._rcont_mixed:
            self._contact_rcont.setRange(0.0, MAX_CONTACT_RADIUS_ANG)
            self._contact_rcont.setSpecialValueText(_MIXED_TEXT)
            self._contact_rcont.setValue(0.0)
        else:
            self._contact_rcont.setRange(MIN_CONTACT_RADIUS_ANG, MAX_CONTACT_RADIUS_ANG)
            self._contact_rcont.setValue(float(settings.contact_rcont))
        self._contact_rcont.setToolTip(
            "Only magnetic ions closer than this to the muon enter the contact shell. "
            "Used only when a hyperfine coupling is set."
        )
        form.addRow("Contact neighbours (nnn)", self._contact_nnn)
        form.addRow("Contact radius (Å)", self._contact_rcont)
        layout.addLayout(form)

        self._contact_tie_warning = QLabel(self)
        self._contact_tie_warning.setWordWrap(True)
        style_warning_text(self._contact_tie_warning)
        layout.addWidget(self._contact_tie_warning)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self._ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._contact_nnn.setKeyboardTracking(False)
        self._contact_rcont.setKeyboardTracking(False)
        self._contact_nnn.valueChanged.connect(self._on_nnn_changed)
        self._contact_rcont.valueChanged.connect(self._on_rcont_changed)
        if (nnn_line := self._contact_nnn.lineEdit()) is not None:
            nnn_line.textEdited.connect(self._on_nnn_text_edited)
        if (rcont_line := self._contact_rcont.lineEdit()) is not None:
            rcont_line.textEdited.connect(self._on_rcont_text_edited)
        self._refresh_contact_tie_warning()

    def _on_nnn_changed(self, _value: int) -> None:
        self._nnn_edited = True
        self._refresh_contact_tie_warning()

    def _on_nnn_text_edited(self, _text: str) -> None:
        self._nnn_edited = True

    def _on_rcont_changed(self, _value: float) -> None:
        self._rcont_edited = True
        self._refresh_contact_tie_warning()

    def _on_rcont_text_edited(self, _text: str) -> None:
        self._rcont_edited = True
        if self._rcont_mixed:
            rcont_error = self._rcont_validation_error()
            if self._ok_button is not None:
                self._ok_button.setEnabled(rcont_error is None)
            if rcont_error is not None:
                self._contact_tie_warning.setText(rcont_error)
                self._contact_tie_warning.setVisible(True)
            elif self._contact_tie_check is None:
                self._contact_tie_warning.setText("")
                self._contact_tie_warning.setVisible(False)

    def _rcont_validation_error(self) -> str | None:
        if not self._rcont_mixed:
            return None
        rcont_val = float(self._contact_rcont.value())
        if (rcont_line := self._contact_rcont.lineEdit()) is not None:
            raw_text = rcont_line.text().strip()
            if raw_text and raw_text != _MIXED_TEXT:
                try:
                    typed = float(raw_text)
                except ValueError:
                    typed = None
                if typed is not None and math.isfinite(typed):
                    rcont_val = typed
        if 1e-9 < rcont_val < MIN_CONTACT_RADIUS_ANG - 1e-9:
            return (
                f"Contact radius must be at least {MIN_CONTACT_RADIUS_ANG:g} Å "
                f"(or left as '{_MIXED_TEXT}')."
            )
        return None

    def nnn_edited(self) -> bool:
        """Return whether the user changed ``contact_nnn`` to a concrete value."""

        self._contact_nnn.interpretText()
        if self._nnn_mixed and int(self._contact_nnn.value()) < 1:
            return False
        return self._nnn_edited

    def rcont_edited(self) -> bool:
        """Return whether the user changed ``contact_rcont`` to a concrete value."""

        self._contact_rcont.interpretText()
        rcont_val = float(self._contact_rcont.value())
        if self._rcont_mixed and rcont_val <= 1e-9:
            return False
        if rcont_val < MIN_CONTACT_RADIUS_ANG - 1e-9:
            return False
        return self._rcont_edited

    def _refresh_contact_tie_warning(self) -> None:
        """Show radius validation errors or contact-shell tie warnings."""

        rcont_error = self._rcont_validation_error()
        if self._ok_button is not None:
            self._ok_button.setEnabled(rcont_error is None)
        if rcont_error is not None:
            self._contact_tie_warning.setText(rcont_error)
            self._contact_tie_warning.setVisible(True)
            return

        nnn_val = int(self._contact_nnn.value())
        rcont_val = float(self._contact_rcont.value())
        has_concrete = nnn_val >= 1 and rcont_val >= MIN_CONTACT_RADIUS_ANG - 1e-9
        warnings = (
            tuple(self._contact_tie_check(nnn_val, rcont_val))
            if self._contact_tie_check is not None and has_concrete
            else ()
        )
        text = ""
        if warnings:
            text = warnings[0]
            if len(warnings) > 1:
                others = len(warnings) - 1
                text += f" The same holds at {others} more {'site' if others == 1 else 'sites'}."
        self._contact_tie_warning.setText(text)
        self._contact_tie_warning.setVisible(bool(text))

    def accept(self) -> None:
        self._contact_nnn.interpretText()
        self._contact_rcont.interpretText()
        rcont_error = self._rcont_validation_error()
        if rcont_error is not None:
            self._contact_tie_warning.setText(rcont_error)
            self._contact_tie_warning.setVisible(True)
            if self._ok_button is not None:
                self._ok_button.setEnabled(False)
            return
        super().accept()

    def settings(self) -> MagneticFieldCalculationSettings:
        """The contact-shell settings as the dialog shows them."""

        self._contact_nnn.interpretText()
        self._contact_rcont.interpretText()
        nnn_val = int(self._contact_nnn.value())
        rcont_val = float(self._contact_rcont.value())
        return replace(
            self._settings,
            contact_nnn=nnn_val if nnn_val >= 1 else int(self._settings.contact_nnn),
            contact_rcont=(
                contact_rcont_or_default(rcont_val)
                if rcont_val >= MIN_CONTACT_RADIUS_ANG - 1e-9
                else float(self._settings.contact_rcont)
            ),
        )


class ManualMuonSiteDialog(QDialog):
    """Compact dialog for entering a manual host-cell fractional muon site."""

    def __init__(
        self,
        host_structure: Structure,
        *,
        document: ProjectDocument | None = None,
        default_label: str | None = None,
        initial_position: Sequence[float] = (0.0, 0.0, 0.0),
        existing_labels: Sequence[str] = (),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add manual muon site")
        self.setMinimumWidth(460)
        self._host_structure = host_structure
        self._taken_labels = {
            str(label).strip().casefold() for label in existing_labels if str(label).strip()
        }
        if document is not None:
            self._taken_labels.update(
                row.label.strip().casefold()
                for row in list_magnetic_field_rows(document, host_structure_id=host_structure.id)
                if row.label.strip()
            )
        resolved_default = (
            str(default_label).strip()
            if default_label is not None and str(default_label).strip()
            else _default_manual_site_label(document, host_structure.id, existing_labels)
        )

        self._label_edit = QLineEdit(resolved_default, self)
        self._label_edit.setAccessibleName("Site label")
        self._label_edit.setPlaceholderText("Manual site 1")
        self._label_edit.setMaxLength(80)

        init_vals = tuple(float(v) for v in initial_position)
        self._fx_edit, self._fy_edit, self._fz_edit = (
            DecimalLineEdit(
                self,
                text=_format_for_decimal_edit(val, decimals=6),
                minimum=-10.0,
                maximum=10.0,
                decimals=6,
                placeholder="0.0",
                caption=axis,
            )
            for axis, val in zip(("fx", "fy", "fz"), init_vals, strict=True)
        )
        for axis, edit in zip(
            ("fx", "fy", "fz"), (self._fx_edit, self._fy_edit, self._fz_edit), strict=True
        ):
            edit.setAccessibleName(f"Fractional {axis}")
            edit.setToolTip(f"Host-cell fractional coordinate {axis}.")
            edit.set_width_for_values("0.0000", "-0.000000")

        self._cartesian_label = QLabel("-", self)
        self._nearest_atom_label = QLabel("-", self)
        self._nearest_atom_label.setWordWrap(True)

        self._warning_label = QLabel("", self)
        self._warning_label.setWordWrap(True)
        style_warning_text(self._warning_label)
        self._warning_label.setVisible(False)

        self._button_box = QDialogButtonBox(self)
        self._add_button = self._button_box.addButton(
            "Add site", QDialogButtonBox.ButtonRole.AcceptRole
        )
        self._add_button.setDefault(True)
        self._button_box.addButton(QDialogButtonBox.StandardButton.Cancel)
        self._button_box.accepted.connect(self.accept)
        self._button_box.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(form_spacing())

        form = QFormLayout()
        form.setSpacing(form_spacing())
        label_caption = QLabel("Label", self)
        label_caption.setBuddy(self._label_edit)
        form.addRow(label_caption, self._label_edit)

        coords_container = QWidget(self)
        style_inline_group(coords_container)
        coords_row = QHBoxLayout(coords_container)
        coords_row.setContentsMargins(0, 0, 0, 0)
        coords_row.setSpacing(SPACING.sm)
        for edit in (self._fx_edit, self._fy_edit, self._fz_edit):
            coords_row.addWidget(edit)
        coords_row.addStretch(1)
        form.addRow("Fractional position", coords_container)
        form.addRow("Cartesian position", self._cartesian_label)
        form.addRow("Nearest host atom", self._nearest_atom_label)
        layout.addLayout(form)
        layout.addWidget(self._warning_label)
        layout.addWidget(self._button_box)

        self._label_edit.textChanged.connect(self._update_readout)
        for edit in (self._fx_edit, self._fy_edit, self._fz_edit):
            edit.textChanged.connect(self._update_readout)
        self._update_readout()

    def site_label(self) -> str:
        """Return the trimmed site label entered by the user."""

        return self._label_edit.text().strip()

    def fractional_position(self) -> tuple[float, float, float]:
        """Return the entered host-cell fractional coordinates."""

        parsed = _parse_fractional_edits((self._fx_edit, self._fy_edit, self._fz_edit))
        if parsed is None:
            raise ValueError("Enter finite fractional coordinates (fx, fy, fz).")
        return parsed

    def cartesian_position(self) -> tuple[float, float, float] | None:
        """Return the Cartesian position in Å, or ``None`` if coordinates are invalid."""

        parsed = _parse_fractional_edits((self._fx_edit, self._fy_edit, self._fz_edit))
        if parsed is None or not self._host_structure.lattice_vectors:
            return None
        return site_cartesian_position(parsed, self._host_structure)

    def _validation_error(self) -> str | None:
        label = self.site_label()
        if not label:
            return "Enter a label for the manual muon site."
        if label.casefold() in self._taken_labels:
            return f"A calculation row named '{label}' already exists for this host."
        edits = (self._fx_edit, self._fy_edit, self._fz_edit)
        coord_error = _fractional_edits_error(edits)
        if coord_error is not None:
            return coord_error
        parsed = _parse_fractional_edits(edits)
        if parsed is None:
            return "Enter finite fractional coordinates (fx, fy, fz)."
        if self._host_structure.species and self._host_structure.lattice_vectors:
            clearance = muon_site_clearance_error(self._host_structure, parsed, label=label)
            if clearance is not None:
                return clearance
        return None

    def _update_readout(self) -> None:
        parsed = _parse_fractional_edits((self._fx_edit, self._fy_edit, self._fz_edit))
        if parsed is None or not self._host_structure.lattice_vectors:
            self._cartesian_label.setText("-")
            self._nearest_atom_label.setText("-")
        else:
            cart = site_cartesian_position(parsed, self._host_structure)
            self._cartesian_label.setText(f"{_format_triplet(cart, decimals=4)} Å")
            nearest = (
                nearest_host_atom(self._host_structure, parsed)
                if self._host_structure.species
                else None
            )
            if nearest is None:
                self._nearest_atom_label.setText("No host atoms")
            else:
                self._nearest_atom_label.setText(
                    f"{nearest.distance_ang:.3f} Å from {nearest.species} (atom {nearest.index + 1})"
                )
        error = self._validation_error()
        self._warning_label.setText(error or "")
        self._warning_label.setVisible(bool(error))
        self._add_button.setEnabled(error is None)

    def accept(self) -> None:
        error = self._validation_error()
        if error is not None:
            self._warning_label.setText(error)
            self._warning_label.setVisible(True)
            self._add_button.setEnabled(False)
            return
        super().accept()


class HyperfineResultPickerDialog(QDialog):
    """Choose one completed Hyperfine Coupling result when several match a site."""

    def __init__(
        self,
        candidates: Sequence[HyperfinePrefillCandidate],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Choose hyperfine result")
        self._candidates = tuple(candidates)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(form_spacing())

        form = QFormLayout()
        form.setSpacing(form_spacing())
        self._combo = QComboBox(self)
        self._combo.setAccessibleName("Hyperfine result")
        for candidate in self._candidates:
            self._combo.addItem(candidate.label, candidate)
        label = QLabel("Hyperfine result", self)
        label.setBuddy(self._combo)
        form.addRow(label, self._combo)
        layout.addLayout(form)

        self._warning_label = QLabel("", self)
        self._warning_label.setWordWrap(True)
        style_warning_text(self._warning_label)
        self._warning_label.setVisible(False)
        layout.addWidget(self._warning_label)

        buttons = QDialogButtonBox(self)
        accept_button = buttons.addButton("Use coupling", QDialogButtonBox.ButtonRole.AcceptRole)
        accept_button.setDefault(True)
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._combo.currentIndexChanged.connect(self._sync_warning)
        self._sync_warning()

    def selected_candidate(self) -> HyperfinePrefillCandidate | None:
        data = self._combo.currentData()
        return data if isinstance(data, HyperfinePrefillCandidate) else None

    def _sync_warning(self) -> None:
        candidate = self.selected_candidate()
        warning = candidate.warning if candidate is not None else ""
        self._warning_label.setText(warning)
        self._warning_label.setVisible(bool(warning))


class MagneticFieldConfigureDialog(QDialog):
    """Per-row and ``<mixed>`` multi-row configuration dialog for Magnetic Fields rows."""

    def __init__(
        self,
        document: ProjectDocument,
        rows: Sequence[MagneticFieldRow],
        *,
        read_only: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        if not rows:
            raise ValueError("MagneticFieldConfigureDialog requires at least one row.")
        super().__init__(parent)
        self._document = document
        self._rows = tuple(rows)
        self._read_only = bool(read_only)
        self._host_structure = self._resolve_host()
        self._touched: set[str] = set()
        self._single_manual_row = len(self._rows) == 1 and self._rows[0].stopping_site_id is None

        self.setWindowTitle(
            "Inspect magnetic field parameters"
            if self._read_only
            else "Configure magnetic field parameters"
        )
        self.resize(clamped_size(self, 680, 560))

        # Relaxed-structure invariant across the targeted rows.
        relaxed_flags = [row_has_relaxed_structure(document, row) for row in self._rows]
        if all(relaxed_flags):
            self._relaxed_status = "TRUE"
        elif not any(relaxed_flags):
            self._relaxed_status = "FALSE"
        else:
            self._relaxed_status = "Mixed"

        # Contact-shell state (effective nnn and rcont tracked independently).
        effective_nnn = {
            _DEFAULT_FIELD_OPTIONS.nnn if row.contact_nnn is None else int(row.contact_nnn)
            for row in self._rows
        }
        effective_rcont = {
            float(_DEFAULT_FIELD_OPTIONS.rcont)
            if row.contact_rcont is None
            else float(row.contact_rcont)
            for row in self._rows
        }
        self._nnn_mixed = len(effective_nnn) > 1
        self._rcont_mixed = len(effective_rcont) > 1
        self._contact_nnn = (
            next(iter(effective_nnn)) if not self._nnn_mixed else _DEFAULT_FIELD_OPTIONS.nnn
        )
        self._contact_rcont = (
            next(iter(effective_rcont))
            if not self._rcont_mixed
            else float(_DEFAULT_FIELD_OPTIONS.rcont)
        )

        # Coupling & unit initial mixed state.
        coupling_values = {float(row.contact_coupling) for row in self._rows}
        self._coupling_mixed = len(coupling_values) > 1
        unit_values = {
            canonical_contact_coupling_unit(row.contact_coupling_unit, strict=False)
            for row in self._rows
        }
        self._unit_mixed = len(unit_values) > 1

        # Equivalent sites & distortion initial mixed state.
        equiv_values = {bool(row.include_equivalent_sites) for row in self._rows}
        self._equiv_mixed = len(equiv_values) > 1
        distortion_values = {bool(row.include_distortion) for row in self._rows}
        self._distortion_mixed = self._relaxed_status == "TRUE" and len(distortion_values) > 1

        # Sample & measured magnetisation initial mixed state (scoped to sampled rows).
        self._sample_ids = {row.sample_id for row in self._rows}
        self._sampled_rows = tuple(row for row in self._rows if row.sample_id is not None)
        self._unsampled_rows = tuple(row for row in self._rows if row.sample_id is None)
        self._has_any_sample = bool(self._sampled_rows)
        use_meas_values = {bool(row.use_measured_magnetization) for row in self._sampled_rows}
        self._use_measured_mixed = len(use_meas_values) > 1
        self._measured_comp_mixed: list[bool] = [False, False, False]
        self._measured_comp_common: list[float | None] = [None, None, None]
        self._touched_measured_components: set[int] = set()
        for axis in range(3):
            axis_values = {
                None
                if row.measured_magnetization is None
                else float(row.measured_magnetization[axis])
                for row in self._sampled_rows
            }
            if len(axis_values) > 1:
                self._measured_comp_mixed[axis] = True
            elif len(axis_values) == 1:
                self._measured_comp_common[axis] = next(iter(axis_values))

        self._prefill_candidates: list[HyperfinePrefillCandidate] = []
        self._prefill_unavailable_reason = ""
        self._prefill_warning = ""
        self._prefilled_hyperfine_result_id: UUID | None = None
        self._prefill_stale_error = ""

        # Header widgets.
        quoted_names = [f"'{row.label}'" if row.label.strip() else "" for row in self._rows]
        self._intro_label = QLabel(included_rows_text("rows", quoted_names), self)
        self._intro_label.setObjectName("parameterDialogIntro")
        self._intro_label.setWordWrap(True)
        full_intro = included_rows_text("rows", quoted_names, every=True)
        self._intro_label.setToolTip(full_intro)
        self._intro_label.setAccessibleName(full_intro)

        self._mixed_notice = QLabel(
            f"Parameters marked '{_MIXED_TEXT}' differ between the selected rows. Each row keeps "
            "its own value for them unless you change the parameter here.",
            self,
        )
        self._mixed_notice.setWordWrap(True)
        style_hint_text(self._mixed_notice)
        any_mixed = (
            self._equiv_mixed
            or self._distortion_mixed
            or self._coupling_mixed
            or self._unit_mixed
            or self._nnn_mixed
            or self._rcont_mixed
            or self._use_measured_mixed
            or any(self._measured_comp_mixed)
        )
        self._mixed_notice.setVisible(any_mixed)

        # Manual site fractional edits (created when configuring a single manual row).
        self._manual_fx: DecimalLineEdit | None = None
        self._manual_fy: DecimalLineEdit | None = None
        self._manual_fz: DecimalLineEdit | None = None
        self._manual_readout: QLabel | None = None
        self._site_summary_label: QLabel | None = None

        if self._single_manual_row:
            pos = self._rows[0].manual_fractional_position or (0.0, 0.0, 0.0)
            edits = tuple(
                DecimalLineEdit(
                    self,
                    text=_format_for_decimal_edit(val, decimals=6),
                    minimum=-10.0,
                    maximum=10.0,
                    decimals=6,
                    placeholder="0.0",
                    caption=axis,
                )
                for axis, val in zip(("fx", "fy", "fz"), pos, strict=True)
            )
            self._manual_fx, self._manual_fy, self._manual_fz = edits
            for axis, edit in zip(("fx", "fy", "fz"), edits, strict=True):
                edit.setAccessibleName(f"Manual site {axis}")
                edit.setToolTip(f"Host-cell fractional coordinate {axis}.")
                edit.set_width_for_values("0.0000", "-0.000000")
                edit.setEnabled(not self._read_only)
                edit.textEdited.connect(self._on_manual_position_edited)
            self._manual_readout = QLabel("", self)
            self._manual_readout.setWordWrap(True)
            style_hint_text(self._manual_readout)
        else:
            self._site_summary_label = QLabel(self._build_site_summary_text(), self)
            self._site_summary_label.setWordWrap(True)
            self._site_summary_label.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )

        self._relaxed_structure_label = QLabel(self._relaxed_status, self)
        self._relaxed_structure_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        self._equiv_checkbox = QCheckBox("Include symmetry-equivalent positions", self)
        self._equiv_checkbox.setToolTip(
            "Calculate internal fields for all symmetry-equivalent positions of the muon site, "
            "grouped by unique |B|."
        )
        if self._equiv_mixed:
            self._equiv_checkbox.setTristate(True)
            self._equiv_checkbox.setCheckState(Qt.CheckState.PartiallyChecked)
        else:
            self._equiv_checkbox.setTristate(False)
            self._equiv_checkbox.setChecked(next(iter(equiv_values)))
        self._equiv_checkbox.setEnabled(not self._read_only)
        self._equiv_checkbox.stateChanged.connect(self._on_equiv_state_changed)

        self._distortion_checkbox = QCheckBox(
            "Correct local field for muon-induced displacements", self
        )
        if self._relaxed_status == "TRUE":
            self._distortion_checkbox.setToolTip(
                "Adds the finite-cell change in the dipolar field, and in the contact field when "
                "a hyperfine coupling is set, from the host-ion displacements in the relaxed "
                "structure."
            )
            if self._distortion_mixed:
                self._distortion_checkbox.setTristate(True)
                self._distortion_checkbox.setCheckState(Qt.CheckState.PartiallyChecked)
            else:
                self._distortion_checkbox.setTristate(False)
                self._distortion_checkbox.setChecked(next(iter(distortion_values)))
            self._distortion_checkbox.setEnabled(not self._read_only)
        else:
            self._distortion_checkbox.setTristate(False)
            self._distortion_checkbox.setChecked(False)
            self._distortion_checkbox.setEnabled(False)
            self._distortion_checkbox.setToolTip(
                "Only available for sites from a structural relaxation with a relaxed structure."
                if self._relaxed_status == "FALSE"
                else "Requires a relaxed structure on every selected row. Deselect unrelaxed rows "
                "to change this setting."
            )
        self._distortion_checkbox.stateChanged.connect(self._on_distortion_state_changed)

        # Contact hyperfine coupling controls.
        initial_coupling_text = (
            ""
            if self._coupling_mixed
            else _format_for_decimal_edit(next(iter(coupling_values)), decimals=8)
        )
        self._coupling_edit = DecimalLineEdit(
            self,
            text=initial_coupling_text,
            minimum=-1_000_000.0,
            maximum=1_000_000.0,
            decimals=8,
            placeholder=_MIXED_TEXT if self._coupling_mixed else "0.0",
        )
        self._coupling_edit.setAccessibleName("Contact hyperfine coupling")
        self._coupling_edit.setToolTip(
            "Contact hyperfine coupling that sets the Fermi contact field. Set to 0 to omit."
        )
        self._coupling_edit.set_width_for_values("0.0000", "-123456.78")
        self._coupling_edit.setEnabled(not self._read_only)
        self._coupling_edit.textEdited.connect(self._on_coupling_edited)

        self._unit_combo = QComboBox(self)
        self._unit_combo.setAccessibleName("Contact hyperfine coupling units")
        if self._unit_mixed:
            self._unit_combo.addItem(_MIXED_TEXT, None)
        for unit_key, unit_label in CONTACT_COUPLING_UNIT_OPTIONS:
            self._unit_combo.addItem(unit_label, unit_key)
        if not self._unit_mixed:
            unit_key = next(iter(unit_values))
            index = self._unit_combo.findData(unit_key)
            if index >= 0:
                self._unit_combo.setCurrentIndex(index)
        self._unit_combo.setEnabled(not self._read_only)
        self._unit_combo.currentIndexChanged.connect(self._on_unit_changed)

        self._fill_hyperfine_button = QPushButton("Fill from Hyperfine Coupling", self)
        self._fill_hyperfine_button.setAutoDefault(False)
        self._fill_hyperfine_button.clicked.connect(self._on_fill_from_hyperfine)

        self._shell_button = QPushButton("Shell…", self)
        self._shell_button.setAutoDefault(False)
        self._shell_button.setToolTip(
            "Configure the nearest magnetic ions averaged for the contact hyperfine field."
        )
        self._shell_button.setEnabled(not self._read_only)
        self._shell_button.clicked.connect(self._on_open_contact_shell)

        self._shell_summary_label = QLabel("", self)
        style_hint_text(self._shell_summary_label)

        # Demagnetizing field controls.
        self._sample_summary_label = QLabel(self._build_sample_summary_text(), self)
        self._sample_summary_label.setWordWrap(True)
        self._sample_summary_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        self._use_measured_checkbox = QCheckBox("Measured bulk magnetisation", self)
        if self._has_any_sample:
            self._use_measured_checkbox.setToolTip(
                "Use a measured bulk magnetisation, for example from magnetometry, for the "
                "demagnetizing field instead of the model's uniform moment."
            )
            if self._use_measured_mixed:
                self._use_measured_checkbox.setTristate(True)
                self._use_measured_checkbox.setCheckState(Qt.CheckState.PartiallyChecked)
            else:
                self._use_measured_checkbox.setTristate(False)
                self._use_measured_checkbox.setChecked(next(iter(use_meas_values)))
            self._use_measured_checkbox.setEnabled(not self._read_only)
        else:
            self._use_measured_checkbox.setTristate(False)
            self._use_measured_checkbox.setChecked(False)
            self._use_measured_checkbox.setEnabled(False)
            self._use_measured_checkbox.setToolTip(
                "Assign a sample to enable measured bulk magnetisation."
            )
        self._use_measured_checkbox.stateChanged.connect(self._on_use_measured_state_changed)

        self._sample_scope_hint = QLabel("", self)
        self._sample_scope_hint.setWordWrap(True)
        style_hint_text(self._sample_scope_hint)
        if self._sampled_rows and self._unsampled_rows:
            self._sample_scope_hint.setText(
                f"Measured bulk magnetisation applies only to the "
                f"{plural(len(self._sampled_rows), 'row')} with an assigned sample; "
                f"{plural(len(self._unsampled_rows), 'row')} without a sample will be skipped."
            )
            self._sample_scope_hint.setVisible(True)
        else:
            self._sample_scope_hint.setVisible(False)

        self._measured_mag_input = VectorInput(
            name="Measured bulk magnetisation",
            tooltip=lambda axis: (
                f"Cartesian {axis} component of the measured bulk magnetisation, "
                "in μB per formula unit."
            ),
            **_VECTOR_BOX_OPTIONS,
        )
        for axis, edit in enumerate(self._measured_mag_input.edits):
            if self._measured_comp_mixed[axis]:
                edit.setText("")
                edit.setPlaceholderText(_MIXED_TEXT)
            elif self._measured_comp_common[axis] is not None:
                edit.setText(_format_for_decimal_edit(self._measured_comp_common[axis], decimals=6))
                edit.setPlaceholderText("")
            else:
                edit.setText("")
                edit.setPlaceholderText("")
            edit.textEdited.connect(lambda _text, ax=axis: self._on_measured_component_edited(ax))

        formula = (
            ""
            if self._host_structure is None or not self._host_structure.species
            else reduced_formula(self._host_structure.species)[0]
        )
        self._measured_unit_label = QLabel(
            f"μB per {formula} (Cartesian x, y, z)"
            if formula
            else "μB per formula unit (Cartesian x, y, z)",
            self,
        )
        style_hint_text(self._measured_unit_label)

        self._warning_label = QLabel("", self)
        self._warning_label.setWordWrap(True)
        style_warning_text(self._warning_label)
        self._warning_label.setVisible(False)

        if self._read_only:
            self._button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
            self._button_box.rejected.connect(self.reject)
            self._ok_button: QPushButton | None = None
        else:
            self._button_box = QDialogButtonBox(
                QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
                self,
            )
            self._ok_button = self._button_box.button(QDialogButtonBox.StandardButton.Ok)
            if self._ok_button is not None:
                self._ok_button.setDefault(True)
            self._button_box.accepted.connect(self.accept)
            self._button_box.rejected.connect(self.reject)

        self._assemble_layout()
        self._refresh_shell_summary()
        self._refresh_hyperfine_prefill_state()
        self._refresh_measured_mag_enabled()
        self._refresh_manual_readout_and_warnings()

    def _resolve_host(self) -> Structure | None:
        host_ids = {
            row.host_structure_id for row in self._rows if row.host_structure_id is not None
        }
        if len(host_ids) == 1:
            host = self._document.structures.get(next(iter(host_ids)))
            if host is not None:
                return host
        return active_host_structure(self._document)

    def _build_site_summary_text(self) -> str:
        if len(self._rows) == 1:
            row = self._rows[0]
            pos = row_fractional_position(self._document, row)
            pos_text = _format_triplet(pos, decimals=4) if pos is not None else "unavailable"
            if row.stopping_site_id is not None:
                site = self._document.stopping_sites.get(row.stopping_site_id)
                name = site.name if site is not None and site.name else row.label or "Stopping site"
                suffix = (
                    " (unrelaxed UEP estimate)"
                    if is_unrelaxed_site_source(row_site_source(self._document, row))
                    else ""
                )
                return f"{name} at {pos_text}{suffix}"
            return f"{row.label or 'Manual site'} at {pos_text}"
        site_ids = {row.stopping_site_id for row in self._rows}
        if len(site_ids) == 1 and next(iter(site_ids)) is not None:
            site = self._document.stopping_sites.get(next(iter(site_ids)))
            if site is not None:
                pos = row_fractional_position(self._document, self._rows[0])
                pos_text = _format_triplet(pos, decimals=4) if pos is not None else ""
                return f"{site.name} at {pos_text}".strip()
        return f"Mixed ({len(self._rows)} rows)"

    def _build_sample_summary_text(self) -> str:
        if len(self._sample_ids) == 1:
            sample_id = next(iter(self._sample_ids))
            if sample_id is None:
                return "None"
            saved = self._document.magnetic_samples.get(sample_id)
            if saved is None:
                return "Missing sample"
            return _sample_summary_label(saved)
        return "Mixed"

    def _assemble_layout(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(page_margins())
        root.setSpacing(form_spacing())
        root.addWidget(self._intro_label)
        root.addWidget(self._mixed_notice)

        scroll = controls_scroll_area(self)
        content = QWidget(scroll)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(SPACING.md)

        # Group 1: Muon site and contact field
        site_group = QGroupBox("Muon site and contact field", content)
        site_form = QFormLayout(site_group)
        site_form.setContentsMargins(card_margins())
        site_form.setSpacing(form_spacing())

        if self._single_manual_row:
            assert self._manual_fx is not None
            assert self._manual_fy is not None
            assert self._manual_fz is not None
            assert self._manual_readout is not None
            pos_widget = QWidget(site_group)
            style_inline_group(pos_widget)
            pos_layout = QVBoxLayout(pos_widget)
            pos_layout.setContentsMargins(0, 0, 0, 0)
            pos_layout.setSpacing(SPACING.xs)
            coords_row = QHBoxLayout()
            coords_row.setContentsMargins(0, 0, 0, 0)
            coords_row.setSpacing(SPACING.sm)
            coords_row.addWidget(self._manual_fx)
            coords_row.addWidget(self._manual_fy)
            coords_row.addWidget(self._manual_fz)
            coords_row.addStretch(1)
            pos_layout.addLayout(coords_row)
            pos_layout.addWidget(self._manual_readout)
            site_form.addRow("Site (fractional)", pos_widget)
        else:
            assert self._site_summary_label is not None
            site_form.addRow("Site", self._site_summary_label)

        site_form.addRow("Relaxed structure", self._relaxed_structure_label)
        site_form.addRow("", self._equiv_checkbox)
        site_form.addRow("", self._distortion_checkbox)

        coupling_widget = QWidget(site_group)
        style_inline_group(coupling_widget)
        coupling_layout = QVBoxLayout(coupling_widget)
        coupling_layout.setContentsMargins(0, 0, 0, 0)
        coupling_layout.setSpacing(SPACING.xs)

        coupling_row = QHBoxLayout()
        coupling_row.setContentsMargins(0, 0, 0, 0)
        coupling_row.setSpacing(SPACING.sm)
        coupling_row.addWidget(self._coupling_edit)
        coupling_row.addWidget(self._unit_combo)
        coupling_row.addWidget(self._shell_button)
        coupling_row.addStretch(1)
        coupling_layout.addLayout(coupling_row)

        prefill_row = QHBoxLayout()
        prefill_row.setContentsMargins(0, 0, 0, 0)
        prefill_row.setSpacing(SPACING.sm)
        prefill_row.addWidget(self._fill_hyperfine_button)
        prefill_row.addWidget(self._shell_summary_label, 1)
        coupling_layout.addLayout(prefill_row)

        coupling_label = QLabel("Contact hyperfine coupling", site_group)
        coupling_label.setBuddy(self._coupling_edit)
        site_form.addRow(coupling_label, coupling_widget)
        content_layout.addWidget(site_group)

        # Group 2: Demagnetizing field
        demag_group = QGroupBox("Demagnetizing field", content)
        demag_form = QFormLayout(demag_group)
        demag_form.setContentsMargins(card_margins())
        demag_form.setSpacing(form_spacing())
        demag_form.addRow("Sample", self._sample_summary_label)
        if self._sampled_rows and self._unsampled_rows:
            demag_form.addRow("", self._sample_scope_hint)
        demag_form.addRow("", self._use_measured_checkbox)

        vector_widget = QWidget(demag_group)
        style_inline_group(vector_widget)
        vector_row = QHBoxLayout(vector_widget)
        vector_row.setContentsMargins(0, 0, 0, 0)
        vector_row.setSpacing(SPACING.sm)
        vector_row.addWidget(self._measured_mag_input)
        vector_row.addWidget(self._measured_unit_label, 1)
        demag_form.addRow("Bulk magnetisation", vector_widget)
        content_layout.addWidget(demag_group)

        content_layout.addStretch(1)
        scroll.setWidget(content)
        root.addWidget(scroll, 1)

        root.addWidget(self._warning_label)
        root.addWidget(self._button_box)

    # --- Event handlers -----------------------------------------------------

    def _on_manual_position_edited(self, _text: str) -> None:
        self._touched.add("manual_fractional_position")
        self._refresh_manual_readout_and_warnings()

    def _on_equiv_state_changed(self, state: int) -> None:
        if state == Qt.CheckState.PartiallyChecked.value:
            return
        self._touched.add("include_equivalent_sites")
        if self._equiv_checkbox.isTristate():
            with QSignalBlocker(self._equiv_checkbox):
                checked = state == Qt.CheckState.Checked.value
                self._equiv_checkbox.setTristate(False)
                self._equiv_checkbox.setChecked(checked)

    def _on_distortion_state_changed(self, state: int) -> None:
        if not self._distortion_checkbox.isEnabled():
            return
        if state == Qt.CheckState.PartiallyChecked.value:
            return
        self._touched.add("include_distortion")
        if self._distortion_checkbox.isTristate():
            with QSignalBlocker(self._distortion_checkbox):
                checked = state == Qt.CheckState.Checked.value
                self._distortion_checkbox.setTristate(False)
                self._distortion_checkbox.setChecked(checked)

    def _on_coupling_edited(self, _text: str) -> None:
        self._touched.add("contact_coupling")
        self._prefilled_hyperfine_result_id = None
        self._prefill_stale_error = ""
        self._prefill_warning = ""
        self._coupling_edit.setPlaceholderText("0.0")
        self._refresh_manual_readout_and_warnings()

    def _on_unit_changed(self, _index: int) -> None:
        data = self._unit_combo.currentData()
        if data is None:
            return
        self._touched.add("contact_coupling_unit")
        self._refresh_manual_readout_and_warnings()

    def _on_use_measured_state_changed(self, state: int) -> None:
        if not self._use_measured_checkbox.isEnabled():
            return
        if state != Qt.CheckState.PartiallyChecked.value:
            self._touched.add("use_measured_magnetization")
            if self._use_measured_checkbox.isTristate():
                with QSignalBlocker(self._use_measured_checkbox):
                    checked = state == Qt.CheckState.Checked.value
                    self._use_measured_checkbox.setTristate(False)
                    self._use_measured_checkbox.setChecked(checked)
            if state == Qt.CheckState.Unchecked.value:
                self._touched_measured_components.clear()
                self._touched.discard("measured_magnetization")
        self._refresh_measured_mag_enabled()
        self._refresh_manual_readout_and_warnings()

    def _on_measured_component_edited(self, axis: int) -> None:
        self._touched.add("measured_magnetization")
        self._touched_measured_components.add(axis)
        if self._measured_comp_mixed[axis]:
            self._measured_comp_mixed[axis] = False
            self._measured_mag_input.edits[axis].setPlaceholderText("")
        self._refresh_manual_readout_and_warnings()

    def _apply_hyperfine_candidate(self, chosen: HyperfinePrefillCandidate) -> None:
        formatted = _format_text_for_decimal_edit(
            self._coupling_edit,
            chosen.coupling_text,
            chosen.coupling_angstrom3,
            decimals=8,
        )
        with QSignalBlocker(self._coupling_edit):
            self._coupling_edit.setPlaceholderText("0.0")
            self._coupling_edit.setText(formatted)
        unit_index = self._unit_combo.findData(HANDOFF_COUPLING_UNIT)
        if unit_index >= 0:
            with QSignalBlocker(self._unit_combo):
                self._unit_combo.setCurrentIndex(unit_index)
        self._touched.update({"contact_coupling", "contact_coupling_unit"})
        self._prefilled_hyperfine_result_id = chosen.result_id
        self._prefill_stale_error = ""
        self._prefill_warning = chosen.warning

    def _on_open_contact_shell(self) -> None:
        seed = MagneticFieldCalculationSettings(
            contact_nnn=self._contact_nnn,
            contact_rcont=self._contact_rcont,
        )
        dialog = ContactShellDialog(
            seed,
            contact_tie_check=self._contact_tie_checker(),
            nnn_mixed=self._nnn_mixed,
            rcont_mixed=self._rcont_mixed,
            parent=self,
        )
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            updated = dialog.settings()
            nnn_edited = dialog.nnn_edited()
            rcont_edited = dialog.rcont_edited()
        finally:
            dialog.deleteLater()
        if nnn_edited:
            self._contact_nnn = int(updated.contact_nnn)
            self._nnn_mixed = False
            self._touched.add("contact_nnn")
        if rcont_edited:
            self._contact_rcont = float(updated.contact_rcont)
            self._rcont_mixed = False
            self._touched.add("contact_rcont")
        self._refresh_shell_summary()
        self._refresh_hyperfine_prefill_state()
        if (nnn_edited or rcont_edited) and self._prefilled_hyperfine_result_id is not None:
            matched = next(
                (
                    cand
                    for cand in self._prefill_candidates
                    if cand.result_id == self._prefilled_hyperfine_result_id
                ),
                None,
            )
            if matched is not None:
                self._apply_hyperfine_candidate(matched)
            else:
                self._prefilled_hyperfine_result_id = None
                self._prefill_warning = ""
                reason = self._prefill_unavailable_reason.strip()
                self._prefill_stale_error = (
                    "The contact shell changed after filling from Hyperfine Coupling"
                    + (f" ({reason.rstrip('.')})" if reason else "")
                    + ". Refill from Hyperfine Coupling or enter a contact coupling before "
                    "applying."
                )
        self._refresh_manual_readout_and_warnings()

    def _on_fill_from_hyperfine(self) -> None:
        self._refresh_hyperfine_prefill_state()
        if not self._prefill_candidates:
            return
        chosen: HyperfinePrefillCandidate | None
        if len(self._prefill_candidates) == 1:
            chosen = self._prefill_candidates[0]
        else:
            picker = HyperfineResultPickerDialog(self._prefill_candidates, parent=self)
            try:
                if picker.exec() != QDialog.DialogCode.Accepted:
                    return
                chosen = picker.selected_candidate()
            finally:
                picker.deleteLater()
        if chosen is None:
            return
        self._apply_hyperfine_candidate(chosen)
        self._refresh_manual_readout_and_warnings()

    # --- Internal refresh & validation --------------------------------------

    def _contact_tie_checker(self) -> Callable[[int, float], tuple[str, ...]] | None:
        if self._host_structure is None or len(self._rows) != 1:
            return None
        row = self._rows[0]
        coupling_val = self._parsed_coupling_value()
        if coupling_val is None or abs(coupling_val) <= 1e-15:
            return None
        if row.magnetic_structure_id is None:
            return None
        saved_struct = self._document.magnetic_structures.get(row.magnetic_structure_id)
        if saved_struct is None:
            return None
        try:
            model = magnetic_structure_model(saved_struct)
        except (MagneticStructureError, TypeError, ValueError):
            return None
        if self._single_manual_row:
            assert self._manual_fx is not None
            assert self._manual_fy is not None
            assert self._manual_fz is not None
            pos = _parse_fractional_edits((self._manual_fx, self._manual_fy, self._manual_fz))
        else:
            pos = row_fractional_position(self._document, row)
        if pos is None:
            return None
        if (
            self._host_structure.species
            and self._host_structure.lattice_vectors
            and muon_site_clearance_error(self._host_structure, pos) is not None
        ):
            return None
        try:
            return contact_shell_tie_checker(
                self._host_structure,
                model,
                [pos],
                find_equivalent_sites=self._equiv_checkbox.isChecked(),
            )
        except ValueError:
            return None

    def _refresh_shell_summary(self) -> None:
        if self._nnn_mixed and self._rcont_mixed:
            self._shell_summary_label.setText(f"Contact shell: {_MIXED_TEXT}")
            return
        if self._nnn_mixed:
            self._shell_summary_label.setText(
                f"Shell: nnn = {_MIXED_TEXT}, rcont = {self._contact_rcont:g} Å"
            )
            return
        if self._rcont_mixed:
            self._shell_summary_label.setText(
                f"Shell: nnn = {self._contact_nnn}, rcont = {_MIXED_TEXT}"
            )
            return
        default_nnn = _DEFAULT_FIELD_OPTIONS.nnn
        default_rcont = float(_DEFAULT_FIELD_OPTIONS.rcont)
        is_default = self._contact_nnn == default_nnn and math.isclose(
            self._contact_rcont, default_rcont, abs_tol=1e-6
        )
        prefix = "Default shell" if is_default else "Shell"
        self._shell_summary_label.setText(
            f"{prefix}: nnn = {self._contact_nnn}, rcont = {self._contact_rcont:g} Å"
        )

    def _refresh_hyperfine_prefill_state(self) -> None:
        self._fill_hyperfine_button.setText("Fill from Hyperfine Coupling")
        if self._read_only:
            self._prefill_candidates = []
            self._prefill_unavailable_reason = "Read-only inspection."
            self._fill_hyperfine_button.setEnabled(False)
            self._fill_hyperfine_button.setToolTip(self._prefill_unavailable_reason)
            return
        site_ids = {row.stopping_site_id for row in self._rows}
        if len(site_ids) != 1 or next(iter(site_ids)) is None:
            self._prefill_candidates = []
            self._prefill_unavailable_reason = (
                "Fill from Hyperfine Coupling is only available for sites from a structural "
                "relaxation."
                if len(self._rows) == 1
                else "Select rows for the same relaxed stopping site to fill from Hyperfine "
                "Coupling."
            )
            self._fill_hyperfine_button.setEnabled(False)
            self._fill_hyperfine_button.setToolTip(self._prefill_unavailable_reason)
            return
        if self._nnn_mixed or self._rcont_mixed:
            self._prefill_candidates = []
            self._prefill_unavailable_reason = (
                "Selected rows use different contact shells. Set a common contact shell via "
                "'Shell…' before filling from Hyperfine Coupling."
            )
            self._fill_hyperfine_button.setEnabled(False)
            self._fill_hyperfine_button.setToolTip(self._prefill_unavailable_reason)
            return
        candidates, reason = hyperfine_prefill_candidates_for_row(
            self._document,
            self._rows[0],
            contact_nnn=self._contact_nnn,
            contact_rcont=self._contact_rcont,
        )
        self._prefill_candidates = candidates
        self._prefill_unavailable_reason = reason
        self._fill_hyperfine_button.setEnabled(bool(candidates))
        if len(candidates) > 1:
            self._fill_hyperfine_button.setText("Fill from Hyperfine Coupling…")
        if candidates:
            tooltip = (
                f"Fill the contact coupling from completed Hyperfine Coupling result "
                f"({candidates[0].label})."
                if len(candidates) == 1
                else f"Choose from {len(candidates)} completed Hyperfine Coupling results "
                "for this site."
            )
            self._fill_hyperfine_button.setToolTip(tooltip)
        else:
            self._fill_hyperfine_button.setToolTip(
                reason or "No completed Hyperfine Coupling results match this site."
            )

    def _refresh_measured_mag_enabled(self) -> None:
        enabled = (
            not self._read_only
            and self._has_any_sample
            and self._use_measured_checkbox.checkState() != Qt.CheckState.Unchecked
        )
        self._measured_mag_input.setEnabled(enabled)

    def _parsed_coupling_value(self) -> float | None:
        text = self._coupling_edit.text().strip()
        if not text:
            return None if "contact_coupling" not in self._touched and self._coupling_mixed else 0.0
        return _parse_decimal_edit(self._coupling_edit)

    def _parse_measured_component(self, axis: int) -> tuple[float | None, str | None]:
        edit = self._measured_mag_input.edits[axis]
        axis_name = ("x", "y", "z")[axis]
        text = edit.text().strip()
        if not text:
            return None, None
        try:
            value = float(text)
        except ValueError:
            return None, f"Measured bulk magnetisation {axis_name} must be a finite number."
        if not math.isfinite(value):
            return None, f"Measured bulk magnetisation {axis_name} must be a finite number."
        if value < edit.minimum() or value > edit.maximum():
            return (
                None,
                f"Measured bulk magnetisation {axis_name} must be between "
                f"{edit.minimum():g} and {edit.maximum():g}.",
            )
        if not edit.hasAcceptableInput():
            return None, f"Measured bulk magnetisation {axis_name} must be a valid number."
        return value, None

    def _validation_error(self) -> str | None:
        if self._read_only:
            return None
        if self._single_manual_row and "manual_fractional_position" in self._touched:
            assert self._manual_fx is not None
            assert self._manual_fy is not None
            assert self._manual_fz is not None
            edits = (self._manual_fx, self._manual_fy, self._manual_fz)
            coord_error = _fractional_edits_error(edits)
            if coord_error is not None:
                return coord_error
            parsed = _parse_fractional_edits(edits)
            if parsed is None:
                return "Enter finite fractional coordinates (fx, fy, fz)."
            if (
                self._host_structure is not None
                and self._host_structure.species
                and self._host_structure.lattice_vectors
            ):
                clearance = muon_site_clearance_error(
                    self._host_structure,
                    parsed,
                    label=self._rows[0].label or "The muon site",
                )
                if clearance is not None:
                    return clearance

        if self._prefill_stale_error:
            return self._prefill_stale_error

        if "contact_coupling" in self._touched:
            coupling_val = self._parsed_coupling_value()
            if coupling_val is None:
                return "Contact hyperfine coupling must be a finite number."
            unit_data = self._unit_combo.currentData()
            if abs(coupling_val) > 1e-15 and unit_data is None:
                return "Choose a unit for the contact hyperfine coupling."
            if abs(coupling_val) > 1e-15 and unit_data is not None:
                # Verify unit conversion is valid.
                try:
                    contact_coupling_to_angstrom_minus3(coupling_val, str(unit_data))
                except ValueError as exc:
                    return str(exc)

        if (
            self._has_any_sample
            and self._use_measured_checkbox.checkState() != Qt.CheckState.Unchecked
        ):
            for axis in sorted(self._touched_measured_components):
                val, err = self._parse_measured_component(axis)
                if err is not None:
                    return err
                if val is None:
                    axis_name = ("x", "y", "z")[axis]
                    return f"Enter a finite value for measured bulk magnetisation {axis_name}."

            use_meas_override: bool | None = None
            if (
                "use_measured_magnetization" in self._touched
                and self._use_measured_checkbox.checkState() != Qt.CheckState.PartiallyChecked
            ):
                use_meas_override = (
                    self._use_measured_checkbox.checkState() == Qt.CheckState.Checked
                )

            for row in self._sampled_rows:
                will_use = (
                    use_meas_override
                    if use_meas_override is not None
                    else bool(row.use_measured_magnetization)
                )
                if not will_use:
                    continue
                for axis in range(3):
                    if axis in self._touched_measured_components:
                        val, err = self._parse_measured_component(axis)
                        if err is not None:
                            return err
                        if val is None:
                            return (
                                "Enter all three measured bulk magnetisation components "
                                "(Mx, My, Mz)."
                            )
                    elif self._measured_comp_mixed[axis]:
                        if row.measured_magnetization is None:
                            return (
                                "Enter all three measured bulk magnetisation components "
                                "(Mx, My, Mz)."
                            )
                    else:
                        val, err = self._parse_measured_component(axis)
                        if err is not None:
                            return err
                        if val is None and row.measured_magnetization is None:
                            return (
                                "Enter all three measured bulk magnetisation components "
                                "(Mx, My, Mz)."
                            )

        return None

    def _refresh_manual_readout_and_warnings(self) -> None:
        if self._single_manual_row and self._manual_readout is not None:
            assert self._manual_fx is not None
            assert self._manual_fy is not None
            assert self._manual_fz is not None
            parsed = _parse_fractional_edits((self._manual_fx, self._manual_fy, self._manual_fz))
            if (
                parsed is None
                or self._host_structure is None
                or not self._host_structure.lattice_vectors
            ):
                self._manual_readout.setText("Cartesian: -")
            else:
                cart = site_cartesian_position(parsed, self._host_structure)
                nearest = (
                    nearest_host_atom(self._host_structure, parsed)
                    if self._host_structure.species
                    else None
                )
                nearest_text = (
                    f"; nearest atom {nearest.distance_ang:.3f} Å ({nearest.species} {nearest.index + 1})"
                    if nearest is not None
                    else ""
                )
                self._manual_readout.setText(
                    f"Cartesian: {_format_triplet(cart, decimals=4)} Å{nearest_text}"
                )

        error = self._validation_error()
        banner = error or self._prefill_warning
        self._warning_label.setText(banner)
        self._warning_label.setVisible(bool(banner))
        if self._ok_button is not None:
            self._ok_button.setEnabled(error is None)

    # --- Public results API -------------------------------------------------

    def relaxed_structure_status(self) -> str:
        """Return the read-only ``Relaxed structure`` indicator (``TRUE`` / ``FALSE`` / ``Mixed``)."""

        return self._relaxed_status

    def patch(self) -> MagneticFieldRowPatch:
        """Return a :class:`MagneticFieldRowPatch` containing only fields the user changed."""

        if self._read_only:
            return MagneticFieldRowPatch()

        changed: set[str] = set()
        manual_pos: tuple[float, float, float] | None = None
        if self._single_manual_row and "manual_fractional_position" in self._touched:
            assert self._manual_fx is not None
            assert self._manual_fy is not None
            assert self._manual_fz is not None
            manual_pos = _parse_fractional_edits(
                (self._manual_fx, self._manual_fy, self._manual_fz)
            )
            if manual_pos is not None:
                changed.add("manual_fractional_position")

        include_equiv: bool | None = None
        if (
            "include_equivalent_sites" in self._touched
            and self._equiv_checkbox.checkState() != Qt.CheckState.PartiallyChecked
        ):
            include_equiv = self._equiv_checkbox.checkState() == Qt.CheckState.Checked
            changed.add("include_equivalent_sites")

        include_dist: bool | None = None
        if (
            self._relaxed_status == "TRUE"
            and self._distortion_checkbox.isEnabled()
            and "include_distortion" in self._touched
            and self._distortion_checkbox.checkState() != Qt.CheckState.PartiallyChecked
        ):
            include_dist = self._distortion_checkbox.checkState() == Qt.CheckState.Checked
            changed.add("include_distortion")

        coupling: float | None = None
        if "contact_coupling" in self._touched:
            parsed_coupling = self._parsed_coupling_value()
            if parsed_coupling is not None:
                coupling = float(parsed_coupling)
                changed.add("contact_coupling")

        unit: str | None = None
        if "contact_coupling_unit" in self._touched:
            raw_unit = self._unit_combo.currentData()
            if raw_unit is not None:
                unit = canonical_contact_coupling_unit(raw_unit, strict=True)
                changed.add("contact_coupling_unit")
        elif "contact_coupling" in changed and not self._unit_mixed:
            raw_unit = self._unit_combo.currentData()
            if raw_unit is not None:
                unit = canonical_contact_coupling_unit(raw_unit, strict=False)
                changed.add("contact_coupling_unit")

        contact_nnn: int | None = None
        contact_rcont: float | None = None
        if "contact_nnn" in self._touched:
            contact_nnn = int(self._contact_nnn)
            changed.add("contact_nnn")
        if "contact_rcont" in self._touched:
            contact_rcont = float(self._contact_rcont)
            changed.add("contact_rcont")

        use_measured: bool | None = None
        if (
            self._has_any_sample
            and "use_measured_magnetization" in self._touched
            and self._use_measured_checkbox.checkState() != Qt.CheckState.PartiallyChecked
        ):
            use_measured = self._use_measured_checkbox.checkState() == Qt.CheckState.Checked
            changed.add("use_measured_magnetization")

        measured_vec: tuple[float, float, float] | None = None
        measured_components: tuple[float | None, float | None, float | None] = (
            None,
            None,
            None,
        )
        if self._has_any_sample and self._touched_measured_components:
            comps: list[float | None] = [None, None, None]
            for axis in sorted(self._touched_measured_components):
                val, err = self._parse_measured_component(axis)
                if err is None and val is not None:
                    comps[axis] = val
            if any(comp is not None for comp in comps):
                measured_components = (comps[0], comps[1], comps[2])
                if comps[0] is not None and comps[1] is not None and comps[2] is not None:
                    measured_vec = (comps[0], comps[1], comps[2])
                changed.add("measured_magnetization")

        return MagneticFieldRowPatch(
            manual_fractional_position=manual_pos,
            include_equivalent_sites=include_equiv,
            include_distortion=include_dist,
            contact_coupling=coupling,
            contact_coupling_unit=unit or DEFAULT_CONTACT_COUPLING_UNIT
            if "contact_coupling_unit" in changed
            else None,
            contact_nnn=contact_nnn,
            contact_rcont=contact_rcont,
            use_measured_magnetization=use_measured,
            measured_magnetization=measured_vec,
            measured_magnetization_components=measured_components,
            changed_fields=frozenset(changed),
        )

    def accept(self) -> None:
        if self._read_only:
            super().reject()
            return
        error = self._validation_error()
        if error is not None:
            self._warning_label.setText(error)
            self._warning_label.setVisible(True)
            if self._ok_button is not None:
                self._ok_button.setEnabled(False)
            return
        super().accept()


__all__ = [
    "ContactShellDialog",
    "HyperfineResultPickerDialog",
    "MagneticFieldConfigureDialog",
    "MagneticFieldConfigurePatchOutcome",
    "MagneticFieldRowPatch",
    "ManualMuonSiteDialog",
    "apply_magnetic_field_configure_patch",
]
