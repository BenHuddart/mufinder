"""Magnetic Structure Builder component, atom-phase and q-basis dialogs and shared helpers.

The unified component dialog, the atom-phase dialog, the propagation-vector
basis dialog, the reusable ``AtomTargetCombo`` selector, the component table,
the q-basis table, the direction and decimal inputs, and the labels of atom
selectors, components and moments.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from html import escape

import numpy as np
from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtGui import QColor, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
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
    QTextBrowser,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from mufinder.app import workflow_table_utils
from mufinder.app.decimal_input import DecimalLineEdit
from mufinder.app.eliding_label import ElidingComboBox
from mufinder.app.icons import icon
from mufinder.app.screen_utils import clamp_to_screen, clamped_size
from mufinder.app.table_keyboard import TabStopTable
from mufinder.app.theme import (
    card_margins,
    controls_scroll_area,
    current_palette,
    feature_dialog_stylesheet,
    form_spacing,
    page_margins,
    scaled_to_text,
    style_help_button,
    style_hint_text,
    style_inline_group,
    style_section_title,
    track_item_view_corners,
)
from mufinder.app.workflow_table_utils import create_workflow_table, format_table_number
from mufinder.domain.models import Structure
from mufinder.domain.text import plural
from mufinder.persistence.codec import float_triplet
from mufinder.science.magnetic_structure import (
    AtomSelector,
    MagneticComponent,
    MagneticStructureError,
    MagneticStructureModel,
    build_collinear_component,
    build_conical_component,
    build_cycloid_component,
    build_helix_component,
    build_spin_density_wave_component,
    component_propagation_rlu,
    conical_component_geometry,
    constrained_secondary_direction,
    crystal_axis_direction,
    default_preset_reference_axis,
    is_texture_component,
    nonzero_unit_direction,
    perpendicular_unit_direction,
    propagation_direction,
    q_basis_combination_rlu,
    q_basis_slots,
    q_cartesian_direction,
    q_coeff_expression,
    reciprocal_axis_length,
    reciprocal_axis_q_rlu,
    reference_direction_perpendicular_to,
    resolve_atom_selector,
    rotation_handedness,
    set_q_basis_vector,
    unit_direction_or,
    unit_q_coeff,
    viable_atom_selectors,
    wavevector_rlu_from_inverse_angstrom,
)

_Q_BASIS_HEADERS = ("Row", "q (r.l.u.)", "Used by")
_AXIS_MATCH_TOLERANCE = 1e-9


#: The x, y and z fields of a direction or vector.
DecimalTriple = tuple[DecimalLineEdit, DecimalLineEdit, DecimalLineEdit]


def atom_target_label(selector: AtomSelector, structure: Structure | None = None) -> str:
    """Format ``selector`` clearly for :class:`AtomTargetCombo` entries and tooltips."""

    if selector.kind == "all":
        return "All atoms"
    if selector.kind == "species":
        return "Element: " + ", ".join(str(value) for value in selector.values)
    if selector.kind == "indices":
        if not selector.values:
            return "Selected atoms (none)"
        raw = [int(value) for value in selector.values]
        index_text = ", ".join(str(value + 1) for value in raw)
        if structure is not None and any(
            value < 0 or value >= len(structure.species) for value in raw
        ):
            return f"Selected atoms: {index_text} (out of range)"
        return f"Selected atoms: {index_text}"
    if selector.kind == "symmetry_equivalent" and selector.values:
        representative = int(selector.values[0])
        if structure is not None and 0 <= representative < len(structure.species):
            species = str(structure.species[representative])
            position = _fractional_position_label(structure.fractional_positions[representative])
            try:
                indices = resolve_atom_selector(structure, selector)
            except ValueError:
                indices = (representative,)
            index_label = ", ".join(str(index + 1) for index in indices)
            return (
                f"Equivalent site: {species} at ({position}), "
                f"{plural(len(indices), 'atom')} ({index_label})"
            )
        return f"Equivalent site: atom {representative + 1}"
    return selector.kind.replace("_", " ").title()


def resolve_atom_target(structure: Structure, selector: AtomSelector) -> tuple[int, ...]:
    """Resolve ``selector`` on ``structure`` and reject selectors matching zero atoms."""

    indices = resolve_atom_selector(structure, selector)
    if not indices:
        raise ValueError(
            f"'{atom_target_label(selector, structure)}' matches no atoms in the host structure"
        )
    return indices


class AtomTargetCombo(ElidingComboBox):
    """Reusable eliding combo box over a structure's viable :class:`AtomSelector` options."""

    def __init__(
        self,
        structure: Structure,
        *,
        selected_indices: Sequence[int] = (),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._structure = structure
        atom_count = len(structure.species)
        valid_selected = tuple(
            sorted({int(index) for index in selected_indices if 0 <= int(index) < atom_count})
        )
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumWidth(scaled_to_text(160))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName("Apply to")

        for selector in viable_atom_selectors(structure, selected_indices=valid_selected):
            self._append_selector(selector)

        if valid_selected:
            self.setCurrentIndex(self.count() - 1)
        else:
            first_species = next(
                (
                    index
                    for index in range(self.count())
                    if isinstance(self.itemData(index), AtomSelector)
                    and self.itemData(index).kind == "species"
                ),
                None,
            )
            self.setCurrentIndex(first_species if first_species is not None else 0)

        self.currentTextChanged.connect(self.setToolTip)
        self.setToolTip(self.currentText())

    def _append_selector(self, selector: AtomSelector) -> int:
        label = atom_target_label(selector, self._structure)
        self.addItem(label, selector)
        index = self.count() - 1
        self.setItemData(index, label, Qt.ItemDataRole.ToolTipRole)
        return index

    def selector(self) -> AtomSelector:
        """Return the currently selected :class:`AtomSelector`."""

        value = self.currentData()
        return value if isinstance(value, AtomSelector) else AtomSelector.all()

    def set_selector(self, selector: AtomSelector) -> None:
        """Select the entry matching ``selector``, adding it when valid and not yet listed."""

        if selector.kind == "all":
            self.setCurrentIndex(0)
            self.setToolTip(self.currentText())
            return

        if selector.kind == "indices":
            atom_count = len(self._structure.species)
            raw_indices = tuple(int(value) for value in selector.values)
            if not raw_indices or any(value < 0 or value >= atom_count for value in raw_indices):
                for index in range(self.count()):
                    if self.itemData(index) == selector:
                        self.setCurrentIndex(index)
                        self.setToolTip(self.currentText())
                        return
                self.setCurrentIndex(self._append_selector(selector))
                self.setToolTip(self.currentText())
                return
            wanted = tuple(sorted(set(raw_indices)))
            normalized = AtomSelector.indices(wanted)
            for index in range(self.count()):
                candidate = self.itemData(index)
                if isinstance(candidate, AtomSelector) and candidate.kind == "indices":
                    candidate_raw = tuple(int(value) for value in candidate.values)
                    if (
                        candidate_raw
                        and all(0 <= value < atom_count for value in candidate_raw)
                        and tuple(sorted(set(candidate_raw))) == wanted
                    ):
                        self.setCurrentIndex(index)
                        self.setToolTip(self.currentText())
                        return
            self.setCurrentIndex(self._append_selector(normalized))
            self.setToolTip(self.currentText())
            return

        for index in range(self.count()):
            candidate = self.itemData(index)
            if candidate == selector:
                self.setCurrentIndex(index)
                self.setToolTip(self.currentText())
                return

        if selector.kind == "symmetry_equivalent" and selector.values:
            try:
                target_indices = resolve_atom_selector(self._structure, selector)
            except ValueError:
                target_indices = ()
            if target_indices:
                for index in range(self.count()):
                    candidate = self.itemData(index)
                    if (
                        isinstance(candidate, AtomSelector)
                        and candidate.kind == "symmetry_equivalent"
                    ):
                        try:
                            if resolve_atom_selector(self._structure, candidate) == target_indices:
                                self.setCurrentIndex(index)
                                self.setToolTip(self.currentText())
                                return
                        except ValueError:
                            continue
            self.setCurrentIndex(self._append_selector(selector))
            self.setToolTip(self.currentText())
            return

        if selector.kind == "species" and selector.values:
            self.setCurrentIndex(self._append_selector(selector))
            self.setToolTip(self.currentText())
            return

        self.setCurrentIndex(0)
        self.setToolTip(self.currentText())


class QBasisDialog(QDialog):
    """Focused dialog for editing a model's three-row propagation-vector basis."""

    _VECTOR_COLUMN = 1

    def __init__(
        self,
        model: MagneticStructureModel,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._model = model
        self._updating = False
        self._committing_for_accept = False
        self._reject_accept = False
        self._suppress_next_ok_press = False

        self.setWindowTitle("Edit propagation-vector basis")
        self.resize(clamped_size(self, 620, 260))
        self.setStyleSheet(feature_dialog_stylesheet())

        self._table = create_q_basis_table(editable=True)
        self._table.setAccessibleName("Propagation-vector basis")
        self._updating = True
        configure_editable_q_basis_table(self._table, self._model)
        self._table.resizeRowsToContents()
        workflow_table_utils.fit_table_height_to_rows(self._table, minimum_rows=3, maximum_rows=3)
        self._table.setCurrentCell(0, self._VECTOR_COLUMN)
        self._updating = False
        self._table.itemChanged.connect(self._on_basis_row_changed)

        self._build_layout()

    def _build_layout(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(form_spacing())

        title = QLabel("Edit propagation-vector basis", self)
        style_section_title(title)
        layout.addWidget(title)

        hint = QLabel(
            "Double-click a q vector to edit it; every component using that row follows it. "
            "Rows used by a texture change through 'Edit…'.",
            self,
        )
        hint.setWordWrap(True)
        style_hint_text(hint)
        layout.addWidget(hint)
        layout.addWidget(self._table)
        layout.addStretch(1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self._ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if self._ok_button is not None:
            self._ok_button.installEventFilter(self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API naming.
        if (
            watched is self._ok_button
            and event.type() == QEvent.Type.MouseButtonPress
            and self._suppress_next_ok_press
        ):
            self._suppress_next_ok_press = False
            return True
        return super().eventFilter(watched, event)

    def _on_basis_row_changed(self, item: QTableWidgetItem) -> None:
        if self._updating or item.column() != self._VECTOR_COLUMN:
            return
        # On platforms where QPushButton takes click focus, QApplication::notify focuses OK
        # (triggering editor FocusOut and this slot) before delivering MouseButtonPress to OK.
        ok_clicked_to_commit = (
            self._ok_button is not None
            and QApplication.focusWidget() is self._ok_button
            and bool(QApplication.mouseButtons() & Qt.MouseButton.LeftButton)
        )
        self._model, _changed, valid = apply_q_basis_table_edit(
            self._table, item, self._model, self
        )
        if not valid:
            if self._committing_for_accept:
                self._reject_accept = True
            elif ok_clicked_to_commit:
                self._suppress_next_ok_press = True
        else:
            self._reject_accept = False
            self._suppress_next_ok_press = False

    def accept(self) -> None:  # noqa: D401 - Qt API override.
        """Accept only when no pending or just-committed basis cell edit failed validation."""

        if self._table.state() == QAbstractItemView.State.EditingState:
            editor = self._table.focusWidget()
            if editor is not None and self._table.viewport().isAncestorOf(editor):
                self._committing_for_accept = True
                try:
                    editor.clearFocus()
                finally:
                    self._committing_for_accept = False
        if self._reject_accept:
            self._reject_accept = False
            return
        super().accept()

    def model(self) -> MagneticStructureModel:
        """Return the model with any validated propagation-vector edits applied."""

        return self._model


class MagneticComponentDialog(QDialog):
    """Unified, adaptive dialog for creating or editing a propagation-vector component."""

    _DELTA_LIMIT_RLU = 4.0
    _Q_SOURCE_NONE = "none"
    _Q_SOURCE_VECTOR = "vector"
    _Q_SOURCE_COMBINATION = "combination"
    _DIRECTION_CUSTOM = "custom"
    _TEXTURE_KINDS = {
        "Collinear": "collinear",
        "Spin-density wave": "spin_density_wave",
        "Helix": "helix",
        "Cycloid": "cycloid",
        "Conical": "conical",
    }
    _COLLINEAR_DIRECTIONS = (
        ("Along +a", "+a"),
        ("Along −a", "-a"),
        ("Along +b", "+b"),
        ("Along −b", "-b"),
        ("Along +c", "+c"),
        ("Along −c", "-c"),
        ("Custom vector (x, y, z)", _DIRECTION_CUSTOM),
    )
    _MODULATED_DIRECTIONS = (
        ("Crystal axis a", "a"),
        ("Crystal axis b", "b"),
        ("Crystal axis c", "c"),
        ("Custom vector (x, y, z)", _DIRECTION_CUSTOM),
    )

    def __init__(
        self,
        structure: Structure,
        *,
        selected_indices: tuple[int, ...] = (),
        component: MagneticComponent | None = None,
        q_vector: tuple[float, float, float] | None = None,
        model: MagneticStructureModel | None = None,
        q_coeff: Sequence[float] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._title_text = (
            "Edit magnetic component" if component is not None else "Add magnetic component"
        )
        self.setWindowTitle(self._title_text)
        self._structure = structure
        self._model = model if model is not None else MagneticStructureModel()
        self._selected_indices = tuple(
            sorted(
                {
                    int(index)
                    for index in selected_indices
                    if 0 <= int(index) < len(structure.species)
                }
            )
        )
        self._editing_component_id = component.component_id if component is not None else None
        self._loading = False
        self._label_edited = component is not None
        self._direction_chosen = component is not None
        self._propagation_chosen = component is not None
        # Exact value and pre-conversion validity behind the text a unit switch wrote,
        # so rounding the display text neither moves a valid q nor hides an out-of-range value.
        self._converted_wavevector: tuple[str, float, bool] | None = None
        self._resolved_target_cache: (
            tuple[AtomSelector, tuple[int, ...] | None, str | None] | None
        ) = None
        self._last_direction_choice: str | None = "+c"
        self._stored_q_rows = tuple(
            slot
            for slot in q_basis_slots(self._model)
            if not np.allclose(slot.q_rlu, 0.0, atol=1e-12)
        )
        self._atom_phase_turns: dict[int, float] = (
            dict(component.atom_phase_turns) if component is not None else {}
        )
        self.setStyleSheet(feature_dialog_stylesheet(include_scroll_area=True))

        # Controls are created in top-to-bottom, left-to-right layout order so natural Tab order matches.
        self._kind_combo = QComboBox()
        self._kind_combo.setAccessibleName("Type")
        for label, kind in self._TEXTURE_KINDS.items():
            self._kind_combo.addItem(label, kind)

        self._component_info_button = QToolButton()
        style_help_button(self._component_info_button)
        self._component_info_button.setIcon(icon("help"))
        self._component_info_button.setIconSize(QSize(22, 22))
        self._component_info_button.setAccessibleName("Info on component representation")
        self._component_info_button.setToolTip(
            "Explain this component in the propagation-vector formalism."
        )
        self._component_info_button.clicked.connect(self._show_component_info)

        self._target_combo = AtomTargetCombo(structure, selected_indices=self._selected_indices)

        self._amplitude = DecimalLineEdit(
            standard_notation=True, text="1.0", minimum=0.0, maximum=1000.0, placeholder="1.0"
        )
        self._amplitude.setAccessibleName("Moment")

        self._direction_row_label = QLabel("Direction")
        self._direction_combo = QComboBox()
        self._direction_combo.setAccessibleName("Direction")
        self._populate_direction_options("collinear", preferred="+c")

        self._custom_direction_row_label = QLabel("Vector (x, y, z)")
        self._primary_direction = direction_inputs((0.0, 0.0, 1.0))
        for edit, axis in zip(self._primary_direction, "xyz", strict=True):
            edit.setAccessibleName(f"Direction {axis}")
        self._custom_direction_group = direction_group(self._primary_direction)
        self._custom_direction_group.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )

        self._q_source_combo = QComboBox()
        self._q_source_combo.setAccessibleName("Propagation")
        self._populate_propagation_options("collinear", preferred=self._Q_SOURCE_NONE)

        self._wavevector_row_label = QLabel("Wavevector δ (r.l.u.)")
        self._wavevector = DecimalLineEdit(
            standard_notation=True,
            text="0.25",
            minimum=-self._DELTA_LIMIT_RLU,
            maximum=self._DELTA_LIMIT_RLU,
            placeholder="δ",
        )
        self._wavevector.setAccessibleName("Wavevector")
        self._wavevector_unit = QComboBox()
        self._wavevector_unit.addItem("r.l.u.", "rlu")
        self._wavevector_unit.addItem("Å⁻¹", "inverse_angstrom")
        self._wavevector_unit.setAccessibleName("Wavevector unit")
        self._wavevector_group = QWidget()
        style_inline_group(self._wavevector_group)
        self._wavevector_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        wavevector_layout = QHBoxLayout(self._wavevector_group)
        wavevector_layout.setContentsMargins(0, 0, 0, 0)
        wavevector_layout.setSpacing(form_spacing())
        wavevector_layout.addWidget(self._wavevector, 1)
        wavevector_layout.addWidget(self._wavevector_unit)

        self._typed_q_row_label = QLabel("q (r.l.u.)")
        self._typed_q = direction_inputs(
            (0.0, 0.0, 0.0),
            minimum=-self._DELTA_LIMIT_RLU,
            maximum=self._DELTA_LIMIT_RLU,
            placeholders=("qx", "qy", "qz"),
        )
        for edit, axis in zip(self._typed_q, "xyz", strict=True):
            edit.setAccessibleName(f"q{axis} in r.l.u.")
        self._q_x, self._q_y, self._q_z = self._typed_q
        self._typed_q_group = direction_group(self._typed_q)
        self._typed_q_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self._q_coeff_row_label = QLabel("Basis coefficients")
        self._q_coeff_inputs = tuple(
            DecimalLineEdit(
                standard_notation=True,
                text="0",
                minimum=-self._DELTA_LIMIT_RLU,
                maximum=self._DELTA_LIMIT_RLU,
                placeholder=f"n{index + 1}",
            )
            for index in range(3)
        )
        for index, edit in enumerate(self._q_coeff_inputs):
            stored = any(slot.index == index for slot in self._stored_q_rows)
            edit.setEnabled(stored)
            edit.setAccessibleName(f"q{index + 1} coefficient")
            edit.setToolTip(
                f"Multiple of q{index + 1}."
                if stored
                else f"q{index + 1} holds no propagation vector."
            )
        self._q_coeff_group = QWidget()
        style_inline_group(self._q_coeff_group)
        self._q_coeff_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        coeff_layout = QHBoxLayout(self._q_coeff_group)
        coeff_layout.setContentsMargins(0, 0, 0, 0)
        coeff_layout.setSpacing(form_spacing())
        for index, edit in enumerate(self._q_coeff_inputs):
            coeff_layout.addWidget(edit)
            coeff_layout.addWidget(QLabel(f"q{index + 1}" + (" +" if index < 2 else "")))

        self._q_expression = QLabel("")
        self._q_expression.setWordWrap(True)
        style_hint_text(self._q_expression)

        self._handedness_row_label = QLabel("Handedness")
        self._handedness_combo = QComboBox()
        self._handedness_combo.setAccessibleName("Handedness")
        self._handedness_combo.addItem("Right-handed", 1)
        self._handedness_combo.addItem("Left-handed", -1)

        self._cone_angle_row_label = QLabel("Cone angle (degrees)")
        self._cone_angle = DecimalLineEdit(
            standard_notation=True, text="45.0", minimum=0.0, maximum=180.0, placeholder="45"
        )
        self._cone_angle.setAccessibleName("Cone angle (degrees)")

        self._phase = DecimalLineEdit(
            standard_notation=True, text="0.0", minimum=-10.0, maximum=10.0, placeholder="0.0"
        )
        self._phase.setAccessibleName("Phase (turns)")
        self._atom_phase_button = QPushButton("Per-atom phases…")
        self._atom_phase_button.setToolTip(
            "Give single atoms an extra phase in turns, added to the component's phase."
        )
        self._atom_phase_button.clicked.connect(self._edit_atom_phases)
        self._atom_phase_summary = QLabel("")
        self._atom_phase_summary.setWordWrap(True)
        style_hint_text(self._atom_phase_summary)

        self._label_edit = QLineEdit()
        self._label_edit.setAccessibleName("Label")

        self._summary = QLabel("")
        self._summary.setWordWrap(True)
        style_hint_text(self._summary)
        self._summary.setMinimumHeight(self._summary.fontMetrics().lineSpacing() * 2)

        self._build_layout()

        self._kind_combo.currentIndexChanged.connect(self._on_kind_changed)
        self._target_combo.currentIndexChanged.connect(self._on_target_changed)
        self._amplitude.textChanged.connect(lambda *_: self._refresh_component_form())
        self._direction_combo.activated.connect(self._on_direction_activated)
        self._direction_combo.currentIndexChanged.connect(self._on_direction_changed)
        for edit in self._primary_direction:
            edit.textEdited.connect(self._on_direction_activated)
            edit.textChanged.connect(lambda *_: self._refresh_component_form())
        self._q_source_combo.activated.connect(self._on_propagation_activated)
        self._q_source_combo.currentIndexChanged.connect(self._on_propagation_changed)
        self._wavevector.textChanged.connect(self._on_wavevector_text_changed)
        self._wavevector_unit.currentIndexChanged.connect(self._on_wavevector_unit_changed)
        for edit in self._typed_q:
            edit.textChanged.connect(self._on_typed_q_changed)
        for edit in self._q_coeff_inputs:
            edit.textChanged.connect(self._on_q_coeff_changed)
        self._handedness_combo.currentIndexChanged.connect(
            lambda *_: self._refresh_component_form()
        )
        self._cone_angle.textChanged.connect(lambda *_: self._refresh_component_form())
        self._phase.textChanged.connect(lambda *_: self._refresh_component_form())
        self._label_edit.textEdited.connect(self._on_label_edited)

        if component is not None:
            self._load_component(component, q_vector or (0.0, 0.0, 0.0), q_coeff)
        self._refresh_component_form()
        self._refresh_atom_phase_summary()
        self.resize(clamped_size(self, 660, 480))

    def _build_layout(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(form_spacing())

        self._dialog_title = QLabel(self._title_text, self)
        style_section_title(self._dialog_title)
        layout.addWidget(self._dialog_title)

        scroll_content = QWidget(self)
        content_layout = QVBoxLayout(scroll_content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(form_spacing())

        form_group = QGroupBox("Component", scroll_content)
        form_group.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        form = QFormLayout(form_group)
        form.setContentsMargins(card_margins())
        form.setSpacing(form_spacing())
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._form = form

        type_group = QWidget()
        style_inline_group(type_group)
        type_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        type_layout = QHBoxLayout(type_group)
        type_layout.setContentsMargins(0, 0, 0, 0)
        type_layout.setSpacing(form_spacing())
        type_layout.addWidget(self._kind_combo, 1)
        type_layout.addWidget(self._component_info_button)
        form.addRow("Type", type_group)

        form.addRow("Apply to", self._target_combo)

        moment_group = QWidget()
        style_inline_group(moment_group)
        moment_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        moment_layout = QHBoxLayout(moment_group)
        moment_layout.setContentsMargins(0, 0, 0, 0)
        moment_layout.setSpacing(form_spacing())
        moment_layout.addWidget(self._amplitude, 1)
        bohr_label = QLabel("μ<sub>B</sub>")
        bohr_label.setTextFormat(Qt.TextFormat.RichText)
        moment_layout.addWidget(bohr_label)
        form.addRow("Moment", moment_group)

        form.addRow(self._direction_row_label, self._direction_combo)
        form.addRow(self._custom_direction_row_label, self._custom_direction_group)

        form.addRow("Propagation", self._q_source_combo)
        form.addRow(self._wavevector_row_label, self._wavevector_group)
        form.addRow(self._typed_q_row_label, self._typed_q_group)
        form.addRow(self._q_coeff_row_label, self._q_coeff_group)
        form.addRow("", self._q_expression)

        form.addRow(self._handedness_row_label, self._handedness_combo)
        form.addRow(self._cone_angle_row_label, self._cone_angle)

        phase_group = QWidget()
        style_inline_group(phase_group)
        phase_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        phase_layout = QHBoxLayout(phase_group)
        phase_layout.setContentsMargins(0, 0, 0, 0)
        phase_layout.setSpacing(form_spacing())
        phase_layout.addWidget(self._phase, 1)
        phase_layout.addWidget(self._atom_phase_button)
        form.addRow("Phase (turns)", phase_group)
        form.addRow("", self._atom_phase_summary)

        form.addRow("Label", self._label_edit)

        content_layout.addWidget(form_group)
        content_layout.addWidget(self._summary)
        content_layout.addStretch(1)

        self._scroll_content = scroll_content
        self._scroll_area = controls_scroll_area(self)
        self._scroll_area.setWidget(scroll_content)
        layout.addWidget(self._scroll_area, 1)

        self._button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        ok_button = self._button_box.button(QDialogButtonBox.StandardButton.Ok)
        if ok_button is not None:
            ok_button.setText(
                "Save component" if self._editing_component_id is not None else "Add component"
            )
            ok_button.setDefault(True)
        self._button_box.accepted.connect(self.accept)
        self._button_box.rejected.connect(self.reject)
        layout.addWidget(self._button_box)

    def _kind(self) -> str:
        value = self._kind_combo.currentData()
        if isinstance(value, str):
            return value
        return self._TEXTURE_KINDS.get(self._kind_combo.currentText(), "collinear")

    def _populate_direction_options(self, kind: str, *, preferred: str | None = None) -> None:
        options = self._COLLINEAR_DIRECTIONS if kind == "collinear" else self._MODULATED_DIRECTIONS
        self._direction_combo.blockSignals(True)
        self._direction_combo.clear()
        for label, data in options:
            self._direction_combo.addItem(label, data)
        if preferred is not None:
            index = self._direction_combo.findData(preferred)
            if index >= 0:
                self._direction_combo.setCurrentIndex(index)
        self._direction_combo.blockSignals(False)
        self._last_direction_choice = str(self._direction_combo.currentData())

    def _populate_propagation_options(self, kind: str, *, preferred: object = None) -> None:
        self._q_source_combo.blockSignals(True)
        self._q_source_combo.clear()
        if kind == "collinear":
            self._q_source_combo.addItem("None (q = 0)", self._Q_SOURCE_NONE)
        for axis in ("a", "b", "c"):
            self._q_source_combo.addItem(f"Along {axis}*", f"{axis}*")
        self._q_source_combo.addItem("Enter a vector (r.l.u.)", self._Q_SOURCE_VECTOR)
        for slot in self._stored_q_rows:
            self._q_source_combo.addItem(
                f"{slot.label} = ({q_vector_text(slot.q_rlu)})", slot.index
            )
        if self._stored_q_rows:
            self._q_source_combo.addItem("Combination of basis rows", self._Q_SOURCE_COMBINATION)
        if preferred is not None:
            index = self._q_source_combo.findData(preferred)
            if index >= 0:
                self._q_source_combo.setCurrentIndex(index)
        self._q_source_combo.blockSignals(False)

    def _on_kind_changed(self, *_args: object) -> None:
        if self._loading:
            return
        kind = self._kind()
        try:
            current_vec = self._raw_unit_direction()
        except (MagneticStructureError, ValueError):
            current_vec = None

        self._populate_direction_options(kind, preferred="+c" if kind == "collinear" else "a")
        self._direction_combo.blockSignals(True)
        try:
            if current_vec is not None:
                matched = self._matching_signed_axis(kind, current_vec)
                if matched is not None:
                    self._select_direction_data(matched)
                else:
                    for edit in self._primary_direction:
                        edit.blockSignals(True)
                    set_direction_inputs(self._primary_direction, current_vec)
                    for edit in self._primary_direction:
                        edit.blockSignals(False)
                    self._select_direction_data(self._DIRECTION_CUSTOM)
            else:
                self._select_direction_data(self._DIRECTION_CUSTOM)
        finally:
            self._direction_combo.blockSignals(False)

        previous_propagation = self._q_source()
        if kind == "collinear":
            preferred_propagation = (
                self._Q_SOURCE_NONE if not self._propagation_chosen else previous_propagation
            )
            self._populate_propagation_options(kind, preferred=preferred_propagation)
            if self._q_source_combo.currentIndex() < 0:
                self._q_source_combo.setCurrentIndex(0)
        else:
            preferred_propagation = (
                "c*" if previous_propagation == self._Q_SOURCE_NONE else previous_propagation
            )
            self._populate_propagation_options(kind, preferred=preferred_propagation)
            if self._q_source_combo.findData(preferred_propagation) < 0:
                self._q_source_combo.setCurrentIndex(self._q_source_combo.findData("c*"))

        self._auto_pick_reference_axis_if_needed()
        self._refresh_component_form()

    def _matching_signed_axis(self, kind: str, vector: np.ndarray) -> str | None:
        lattice = self._structure.lattice_vectors
        for axis in ("a", "b", "c"):
            try:
                axis_vec = crystal_axis_direction(lattice, axis)
            except MagneticStructureError:
                continue
            if kind == "collinear":
                if np.allclose(vector, axis_vec, atol=_AXIS_MATCH_TOLERANCE, rtol=0.0):
                    return f"+{axis}"
                if np.allclose(vector, -axis_vec, atol=_AXIS_MATCH_TOLERANCE, rtol=0.0):
                    return f"-{axis}"
            elif np.allclose(vector, axis_vec, atol=_AXIS_MATCH_TOLERANCE, rtol=0.0):
                return axis
        return None

    def _on_target_changed(self, *_args: object) -> None:
        if self._loading:
            return
        self._resolved_target_cache = None
        self._refresh_atom_phase_summary()
        self._refresh_component_form()

    def _on_direction_activated(self, *_args: object) -> None:
        if not self._loading:
            self._direction_chosen = True

    def _on_direction_changed(self, *_args: object) -> None:
        if self._loading:
            return
        current = str(self._direction_combo.currentData() or "")
        previous = self._last_direction_choice
        self._last_direction_choice = current
        if (
            current == self._DIRECTION_CUSTOM
            and previous is not None
            and previous != self._DIRECTION_CUSTOM
        ):
            axis_vec = self._crystal_axis_vector(previous)
            if axis_vec is not None:
                for edit in self._primary_direction:
                    edit.blockSignals(True)
                set_direction_inputs(self._primary_direction, axis_vec)
                for edit in self._primary_direction:
                    edit.blockSignals(False)
        self._refresh_component_form()

    def _on_propagation_activated(self, *_args: object) -> None:
        if not self._loading:
            self._propagation_chosen = True

    def _on_propagation_changed(self, *_args: object) -> None:
        if self._loading:
            return
        self._converted_wavevector = None
        self._direction_chosen = False
        self._auto_pick_reference_axis_if_needed()
        self._refresh_component_form()

    def _on_typed_q_changed(self, *_args: object) -> None:
        if self._loading:
            return
        self._auto_pick_reference_axis_if_needed()
        self._refresh_component_form()

    def _on_q_coeff_changed(self, *_args: object) -> None:
        if self._loading:
            return
        self._auto_pick_reference_axis_if_needed()
        self._refresh_component_form()

    def _on_label_edited(self, *_args: object) -> None:
        if not self._loading:
            self._label_edited = bool(self._label_edit.text().strip())

    def _auto_pick_reference_axis_if_needed(self) -> None:
        if (
            self._loading
            or self._direction_chosen
            or self._kind() not in {"helix", "cycloid", "conical"}
            or self._direction_combo.currentData() == self._DIRECTION_CUSTOM
        ):
            return
        self._set_wavevector_range()
        try:
            axis_source = self._axis_source()
            q_rlu = (
                reciprocal_axis_q_rlu(axis_source, 1.0)
                if axis_source is not None
                else self.q_vector()
            )
            axis = default_preset_reference_axis(self._structure.lattice_vectors, q_rlu)
        except (MagneticStructureError, ValueError):
            return
        index = self._direction_combo.findData(axis)
        if index >= 0:
            self._direction_combo.blockSignals(True)
            self._direction_combo.setCurrentIndex(index)
            self._direction_combo.blockSignals(False)
            self._last_direction_choice = axis

    def _crystal_axis_vector(self, choice: str) -> np.ndarray | None:
        if not choice or choice == self._DIRECTION_CUSTOM:
            return None
        sign = -1.0 if choice.startswith("-") else 1.0
        axis_name = choice.lstrip("+-")
        try:
            return sign * crystal_axis_direction(self._structure.lattice_vectors, axis_name)
        except MagneticStructureError:
            return None

    def _axis_source(self) -> str | None:
        """Return ``'a*'``, ``'b*'`` or ``'c*'`` when propagating along a reciprocal axis."""

        source = self._q_source()
        if isinstance(source, str) and source in {"a*", "b*", "c*"}:
            return source
        return None

    def _q_source(self) -> object:
        return self._q_source_combo.currentData()

    def _wavevector_in_inverse_angstrom(self) -> bool:
        return self._wavevector_unit.currentData() == "inverse_angstrom"

    def _wavevector_value(self, label: str) -> float:
        converted = self._converted_wavevector
        if converted is not None and converted[0] == self._wavevector.text():
            exact_value = converted[1]
            was_in_range = converted[2]
            minimum = self._wavevector.minimum()
            maximum = self._wavevector.maximum()
            if not np.isfinite(exact_value):
                raise ValueError(f"{label} must be between {minimum:g} and {maximum:g}")
            # Allow floating-point round-off at the boundary only when the value was already
            # in range before conversion; an out-of-range input must stay rejected.
            tolerance = abs(maximum) * 1e-12 if was_in_range else 0.0
            if exact_value < minimum - tolerance or exact_value > maximum + tolerance:
                raise ValueError(f"{label} must be between {minimum:g} and {maximum:g}")
            return exact_value
        return decimal_value(self._wavevector, label)

    def _wavevector_value_in_previous_unit(self) -> tuple[float, bool]:
        text = self._wavevector.text().strip()
        converted = self._converted_wavevector
        minimum = self._wavevector.minimum()
        maximum = self._wavevector.maximum()
        if converted is not None and converted[0] == text:
            exact = converted[1]
            tolerance = abs(maximum) * 1e-12 if converted[2] else 0.0
            in_range = np.isfinite(exact) and (minimum - tolerance <= exact <= maximum + tolerance)
            return exact, in_range
        value = float(text)
        return value, (np.isfinite(value) and minimum <= value <= maximum)

    def _on_wavevector_text_changed(self, *_args: object) -> None:
        if self._loading:
            return
        self._converted_wavevector = None
        self._refresh_component_form()

    def _on_wavevector_unit_changed(self, *_args: object) -> None:
        """Convert the typed wavevector to the new unit, so q stays exact."""

        if self._loading:
            return
        inverse_angstrom = self._wavevector_in_inverse_angstrom()
        axis = self._axis_source()
        previous: float | None = None
        previous_in_range = False
        if axis is not None:
            try:
                previous, previous_in_range = self._wavevector_value_in_previous_unit()
                axis_length = reciprocal_axis_length(self._structure.lattice_vectors, axis)
            except (MagneticStructureError, ValueError):
                previous = None
        if previous is not None:
            converted = previous * axis_length if inverse_angstrom else previous / axis_length
            text = f"{converted:.6g}"
            self._wavevector.blockSignals(True)
            self._wavevector.setText(text)
            self._wavevector.blockSignals(False)
            self._converted_wavevector = (text, converted, previous_in_range)
        else:
            self._converted_wavevector = None
        self._refresh_component_form()

    def _set_wavevector_range(self) -> None:
        """δ spans ±4 r.l.u.; k spans the same wavevectors, ±4 |a*| along the chosen axis."""

        limit = self._DELTA_LIMIT_RLU
        axis = self._axis_source()
        if self._wavevector_in_inverse_angstrom() and axis is not None:
            try:
                limit *= reciprocal_axis_length(self._structure.lattice_vectors, axis)
            except MagneticStructureError:
                pass
        self._wavevector.setRange(-limit, limit, keep_text=True)

    def _load_component(
        self,
        component: MagneticComponent,
        q_vector: tuple[float, float, float],
        q_coeff: Sequence[float] | None,
    ) -> None:
        self._loading = True
        try:
            self._label_edited = True
            self._direction_chosen = True
            self._propagation_chosen = True
            self._label_edit.setText(component.label)
            kind_label = next(
                (label for label, kind in self._TEXTURE_KINDS.items() if kind == component.kind),
                "Collinear",
            )
            self._kind_combo.setCurrentText(kind_label)
            kind = self._kind()
            self._populate_direction_options(kind, preferred="+c" if kind == "collinear" else "a")
            self._populate_propagation_options(
                kind, preferred=self._Q_SOURCE_NONE if kind == "collinear" else "c*"
            )
            self._target_combo.set_selector(component.selector)
            self._phase.setText(f"{float(component.phase_turns):.8g}")
            self._load_propagation(kind, q_vector, q_coeff)
            self._load_component_vectors(component, kind)
        finally:
            self._loading = False

    def _load_propagation(
        self,
        kind: str,
        q_vector: tuple[float, float, float],
        q_coeff: Sequence[float] | None,
    ) -> None:
        q_vec = float_triplet(q_vector)
        for edit, value in zip(self._typed_q, q_vec, strict=True):
            edit.setText(f"{float(value):.8g}")

        coeff = tuple(float(value) for value in tuple(q_coeff)[:3]) if q_coeff is not None else None
        coeff_is_zero = coeff is None or np.allclose(coeff, 0.0, atol=1e-12)
        q_is_zero = np.allclose(q_vec, 0.0, atol=1e-12)

        if kind == "collinear" and q_is_zero and coeff_is_zero:
            row = self._q_source_combo.findData(self._Q_SOURCE_NONE)
            if row >= 0:
                self._q_source_combo.setCurrentIndex(row)
            return

        if coeff is not None and not coeff_is_zero:
            used = [index for index, value in enumerate(coeff) if abs(value) > 1e-12]
            if len(used) == 1 and abs(coeff[used[0]] - 1.0) <= 1e-12:
                row = self._q_source_combo.findData(used[0])
                if row >= 0:
                    self._q_source_combo.setCurrentIndex(row)
                    return
            combo_row = self._q_source_combo.findData(self._Q_SOURCE_COMBINATION)
            if combo_row >= 0:
                for edit, value in zip(self._q_coeff_inputs, coeff, strict=True):
                    edit.setText(f"{value:.8g}")
                self._q_source_combo.setCurrentIndex(combo_row)
                return

        vector_row = self._q_source_combo.findData(self._Q_SOURCE_VECTOR)
        if vector_row >= 0:
            self._q_source_combo.setCurrentIndex(vector_row)

    def _load_component_vectors(self, component: MagneticComponent, kind: str) -> None:
        if not component.terms:
            return
        if kind == "conical" and len(component.terms) >= 2:
            q_direction = self._q_cartesian_direction(allow_fallback=True)
            amplitude, cone_angle, real_direction, imag_direction, axis = (
                conical_component_geometry(component, q_direction)
            )
            self._amplitude.setText(f"{amplitude:.8g}")
            self._cone_angle.setText(f"{cone_angle:.8g}")
            rotating = component.terms[1].coefficient
            rotating_norm = max(
                float(np.linalg.norm(np.asarray(rotating.real, dtype=float))),
                float(np.linalg.norm(np.asarray(rotating.imaginary, dtype=float))),
            )
            parallel_reference = (
                axis is not None
                and float(np.linalg.norm(real_direction - float(real_direction @ axis) * axis))
                <= 1e-6
            )
            if rotating_norm <= 1e-12 or parallel_reference:
                # A 0 deg or 180 deg cone has zero rotating term, so pick a perpendicular
                # reference axis rather than leaving the fallback z vector parallel to q.
                self._set_handedness(1)
                try:
                    default_axis = default_preset_reference_axis(
                        self._structure.lattice_vectors, self.q_vector()
                    )
                except (MagneticStructureError, ValueError):
                    default_axis = None
                if default_axis is not None:
                    self._select_direction_data(default_axis)
                else:
                    fallback = perpendicular_unit_direction(
                        axis if axis is not None else (0.0, 0.0, 1.0)
                    )
                    set_direction_inputs(self._primary_direction, fallback)
                    self._select_direction_data(self._DIRECTION_CUSTOM)
                return
            self._set_handedness_from_axes(real_direction, imag_direction, axis)
            self._select_matching_direction(kind, real_direction, axis)
            return

        coefficient = component.terms[0].coefficient
        real = np.asarray(coefficient.real, dtype=float)
        imag = np.asarray(coefficient.imaginary, dtype=float)
        real_norm = float(np.linalg.norm(real))
        imag_norm = float(np.linalg.norm(imag))
        primary = np.asarray(unit_direction_or(real, (0.0, 0.0, 1.0)), dtype=float)
        if kind in {"helix", "cycloid"}:
            self._amplitude.setText(f"{(0.5 * (real_norm + imag_norm)):.8g}")
            q_direction = self._q_cartesian_direction(allow_fallback=True)
            if q_direction is not None:
                if kind == "cycloid":
                    self._set_handedness(1 if float(np.dot(imag, q_direction)) >= 0.0 else -1)
                else:
                    self._set_handedness_from_axes(
                        primary,
                        np.asarray(unit_direction_or(imag, (1.0, 0.0, 0.0)), dtype=float),
                        q_direction,
                    )
            self._select_matching_direction(kind, primary, q_direction)
            return

        self._amplitude.setText(f"{real_norm:.8g}")
        self._select_matching_direction(kind, primary, None)

    def _select_matching_direction(
        self, kind: str, primary: np.ndarray, q_direction: np.ndarray | None
    ) -> None:
        lattice = self._structure.lattice_vectors
        if kind == "collinear":
            for axis in ("a", "b", "c"):
                try:
                    axis_vec = crystal_axis_direction(lattice, axis)
                except MagneticStructureError:
                    continue
                if np.allclose(primary, axis_vec, atol=_AXIS_MATCH_TOLERANCE, rtol=0.0):
                    self._select_direction_data(f"+{axis}")
                    return
                if np.allclose(primary, -axis_vec, atol=_AXIS_MATCH_TOLERANCE, rtol=0.0):
                    self._select_direction_data(f"-{axis}")
                    return
        elif kind == "spin_density_wave":
            for axis in ("a", "b", "c"):
                try:
                    axis_vec = crystal_axis_direction(lattice, axis)
                except MagneticStructureError:
                    continue
                if np.allclose(primary, axis_vec, atol=_AXIS_MATCH_TOLERANCE, rtol=0.0):
                    self._select_direction_data(axis)
                    return
        elif q_direction is not None:
            for axis in ("a", "b", "c"):
                try:
                    axis_vec = crystal_axis_direction(lattice, axis)
                except MagneticStructureError:
                    continue
                # Skip axes parallel to q: reference_direction_perpendicular_to falls back there.
                projected = axis_vec - float(axis_vec @ q_direction) * q_direction
                if float(np.linalg.norm(projected)) <= 1e-6:
                    continue
                candidate = reference_direction_perpendicular_to(axis_vec, q_direction)
                if np.allclose(primary, candidate, atol=_AXIS_MATCH_TOLERANCE, rtol=0.0):
                    self._select_direction_data(axis)
                    return

        set_direction_inputs(self._primary_direction, primary)
        self._select_direction_data(self._DIRECTION_CUSTOM)

    def _select_direction_data(self, data: str) -> None:
        index = self._direction_combo.findData(data)
        if index >= 0:
            self._direction_combo.setCurrentIndex(index)
            self._last_direction_choice = data

    def _set_handedness(self, sign: int) -> None:
        target = 1 if int(sign) >= 0 else -1
        index = self._handedness_combo.findData(target)
        if index >= 0:
            self._handedness_combo.setCurrentIndex(index)

    def _handedness_sign(self) -> int:
        value = self._handedness_combo.currentData()
        try:
            return 1 if int(value) >= 0 else -1
        except (TypeError, ValueError):
            return 1

    def _set_handedness_from_axes(
        self,
        primary: Sequence[float],
        secondary: Sequence[float],
        q_direction: Sequence[float],
    ) -> None:
        self._set_handedness(rotation_handedness(primary, secondary, q_direction))

    def _q_cartesian_direction(self, *, allow_fallback: bool = False) -> np.ndarray | None:
        try:
            q_rlu = self.q_vector()
        except (MagneticStructureError, ValueError):
            return None
        return propagation_direction(
            self._structure.lattice_vectors, q_rlu, allow_fallback=allow_fallback
        )

    def q_basis_coefficients(self) -> tuple[float, float, float] | None:
        """Return the chosen combination of q-basis rows, or ``None`` for a new or zero q."""

        source = self._q_source()
        if isinstance(source, int):
            return unit_q_coeff(source)
        if source == self._Q_SOURCE_COMBINATION:
            values = tuple(
                decimal_value(edit, f"q{index + 1} coefficient") if edit.isEnabled() else 0.0
                for index, edit in enumerate(self._q_coeff_inputs)
            )
            return (values[0], values[1], values[2])
        return None

    def q_vector(self) -> tuple[float, float, float]:
        """Return the current propagation vector in reciprocal lattice units."""

        source = self._q_source()
        if source == self._Q_SOURCE_NONE:
            return (0.0, 0.0, 0.0)
        if isinstance(source, int):
            return float_triplet(self._model.q_basis_rlu[source])
        if source == self._Q_SOURCE_COMBINATION:
            coeff = self.q_basis_coefficients() or (0.0, 0.0, 0.0)
            q_rlu = q_basis_combination_rlu(self._model, coeff)
            return (float(q_rlu[0]), float(q_rlu[1]), float(q_rlu[2]))
        if source == self._Q_SOURCE_VECTOR:
            return direction_value(self._typed_q, "q")
        try:
            if self._wavevector_in_inverse_angstrom():
                return wavevector_rlu_from_inverse_angstrom(
                    self._structure.lattice_vectors,
                    self._wavevector_value("k"),
                    reciprocal_axis_q_rlu(str(source), 1.0),
                )
            return reciprocal_axis_q_rlu(str(source), self._wavevector_value("δ"))
        except MagneticStructureError as exc:
            raise ValueError(str(exc)) from None

    def selector(self) -> AtomSelector:
        """Return the currently selected :class:`AtomSelector`."""

        return self._target_combo.selector()

    def _raw_unit_direction(self) -> np.ndarray:
        choice = str(self._direction_combo.currentData() or self._DIRECTION_CUSTOM)
        if choice == self._DIRECTION_CUSTOM:
            return unit_direction(self._primary_direction, "direction")
        axis_vec = self._crystal_axis_vector(choice)
        if axis_vec is None:
            raise ValueError("choose a valid direction")
        return axis_vec

    def _constrained_component_directions(
        self, kind: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q_rlu = self.q_vector()
        q_direction = q_cartesian_direction(self._structure.lattice_vectors, q_rlu)
        raw = self._raw_unit_direction()
        projected = raw - float(raw @ q_direction) * q_direction
        norm = float(np.linalg.norm(projected))
        if norm <= 1e-6:
            choice = str(self._direction_combo.currentData() or self._DIRECTION_CUSTOM)
            if choice == self._DIRECTION_CUSTOM:
                raise MagneticStructureError(
                    "the reference direction is parallel to q; choose a direction that is not"
                )
            raise MagneticStructureError(
                f"axis {choice} is parallel to q; choose a reference axis that is not"
            )
        primary = projected / norm
        secondary = constrained_secondary_direction(
            kind, q_direction, primary, float(self._handedness_sign())
        )
        return primary, secondary, q_direction

    def _moment_value(self, kind: str) -> float:
        moment = decimal_value(self._amplitude, "moment")
        if kind != "collinear" and moment <= 0.0:
            raise ValueError("moment must be positive")
        return moment

    def _propagation_text(self) -> str:
        source = self._q_source()
        if source == self._Q_SOURCE_NONE:
            return "q = 0"
        if isinstance(source, int):
            return f"q{source + 1}"
        if source == self._Q_SOURCE_COMBINATION:
            try:
                coeff = self.q_basis_coefficients() or (0.0, 0.0, 0.0)
                expr = q_coeff_expression(coeff)
                return expr if expr != "0" else "a basis combination"
            except ValueError:
                return "a basis combination"
        if source == self._Q_SOURCE_VECTOR:
            try:
                return f"({q_vector_text(self.q_vector())})"
            except ValueError:
                return "a typed q"
        return str(source)

    def _direction_short_text(self) -> str:
        choice = str(self._direction_combo.currentData() or self._DIRECTION_CUSTOM)
        if choice == self._DIRECTION_CUSTOM:
            try:
                raw = self._raw_unit_direction()
                return f"({q_vector_text(raw)})"
            except ValueError:
                return self._direction_display(self._primary_direction)
        if choice.startswith("-"):
            return f"−{choice[1:]}"
        return choice

    def _default_label(self) -> str:
        kind = self._kind()
        if kind == "collinear":
            selector = self.selector()
            species_part = (
                " " + ", ".join(str(value) for value in selector.values)
                if selector.kind == "species" and selector.values
                else ""
            )
            return f"Collinear{species_part} along {self._direction_short_text()}"
        return f"{self._kind_combo.currentText()} along {self._propagation_text()}"

    def _refresh_component_form(self) -> None:
        if self._loading:
            return
        kind = self._kind()
        rotating = kind in {"helix", "cycloid", "conical"}
        conical = kind == "conical"
        direction_label = "Reference direction" if rotating else "Direction"
        self._direction_row_label.setText(direction_label)
        self._direction_combo.setAccessibleName(direction_label)

        custom_direction = self._direction_combo.currentData() == self._DIRECTION_CUSTOM
        self._form.setRowVisible(self._custom_direction_group, custom_direction)

        source = self._q_source()
        from_axis = self._axis_source() is not None
        typed = source == self._Q_SOURCE_VECTOR
        combination = source == self._Q_SOURCE_COMBINATION
        self._form.setRowVisible(self._wavevector_group, from_axis)
        self._form.setRowVisible(self._typed_q_group, typed)
        self._form.setRowVisible(self._q_coeff_group, combination)
        self._form.setRowVisible(self._q_expression, combination)

        inverse_angstrom = self._wavevector_in_inverse_angstrom()
        wavevector_label = "Wavevector k (Å⁻¹)" if inverse_angstrom else "Wavevector δ (r.l.u.)"
        self._wavevector_row_label.setText(wavevector_label)
        self._wavevector.setPlaceholderText("k" if inverse_angstrom else "δ")
        self._wavevector.setAccessibleName(wavevector_label)
        self._set_wavevector_range()

        if combination:
            try:
                coeff = self.q_basis_coefficients() or (0.0, 0.0, 0.0)
                q_rlu = q_basis_combination_rlu(self._model, coeff)
                self._q_expression.setText(
                    f"q = {q_coeff_expression(coeff)} = ({q_vector_text(q_rlu)}); "
                    "the component follows these rows if they are edited."
                )
            except (MagneticStructureError, ValueError) as exc:
                self._q_expression.setText(_ensure_period(str(exc)))
        else:
            self._q_expression.setText("")

        self._form.setRowVisible(self._handedness_combo, rotating)
        self._form.setRowVisible(self._cone_angle, conical)

        if not self._label_edited:
            self._label_edit.setText(self._default_label())

        self._refresh_summary(kind)
        self._ensure_height_fits()

    def _preferred_dialog_height(self, width: int) -> int:
        self._form.invalidate()
        self._scroll_content.layout().invalidate()
        self._scroll_content.layout().activate()
        margins = self.layout().contentsMargins()
        vp_margins = self._scroll_area.viewportMargins()
        frame = 2 * self._scroll_area.frameWidth()
        content_width = max(
            1,
            width
            - margins.left()
            - margins.right()
            - vp_margins.left()
            - vp_margins.right()
            - frame,
        )
        content_height = self._scroll_content.layout().totalHeightForWidth(content_width)
        chrome = (
            margins.top()
            + margins.bottom()
            + self._dialog_title.sizeHint().height()
            + self._button_box.sizeHint().height()
            + 2 * self.layout().spacing()
            + vp_margins.top()
            + vp_margins.bottom()
            + frame
        )
        return chrome + content_height

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API naming.
        width = max(
            self._scroll_content.sizeHint().width()
            + self.layout().contentsMargins().left()
            + self.layout().contentsMargins().right(),
            560,
        )
        return QSize(width, self._preferred_dialog_height(width))

    def _ensure_height_fits(self) -> None:
        if not self.isVisible():
            return
        needed = self._preferred_dialog_height(self.width())
        clamped = clamped_size(self, self.width(), needed)
        if clamped.height() > self.height():
            self.resize(self.width(), clamped.height())
            clamp_to_screen(self)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().showEvent(event)
        self._ensure_height_fits()

    def _refresh_summary(self, kind: str) -> None:
        try:
            q_rlu, _component = self._validated_state()
        except (MagneticStructureError, ValueError) as exc:
            self._summary.setText(_ensure_period(f"Cannot build this component: {exc}"))
            return

        choice = str(self._direction_combo.currentData() or self._DIRECTION_CUSTOM)
        if choice == self._DIRECTION_CUSTOM:
            direction_desc = f"({q_vector_text(self._raw_unit_direction())})"
        else:
            axis_display = f"−{choice[1:]}" if choice.startswith("-") else choice
            direction_desc = f"axis {axis_display}"

        source = self._q_source()
        if isinstance(source, int):
            q_text = f"q = q{source + 1} = ({q_vector_text(q_rlu)})"
        elif source == self._Q_SOURCE_COMBINATION:
            coeff = self.q_basis_coefficients() or (0.0, 0.0, 0.0)
            q_text = f"q = {q_coeff_expression(coeff)} = ({q_vector_text(q_rlu)})"
        else:
            q_text = f"q = ({q_vector_text(q_rlu)})"

        handed = "right-handed" if self._handedness_sign() > 0 else "left-handed"
        if kind == "collinear":
            moment_text = f"{decimal_value(self._amplitude, 'moment'):.6g}"
            if np.allclose(q_rlu, 0.0, atol=1e-12):
                text = f"Uniform {moment_text} μB moment along {direction_desc} (q = 0)."
            else:
                text = (
                    f"Collinear {moment_text} μB moment along {direction_desc}, "
                    f"modulated by {q_text}."
                )
        elif kind == "spin_density_wave":
            text = f"Moments along {direction_desc} are modulated in size with {q_text}."
        elif kind == "helix":
            text = (
                f"Moments rotate ({handed}) in the plane perpendicular to {q_text}, "
                f"starting along {direction_desc}, projected into it."
            )
        elif kind == "cycloid":
            text = (
                f"Moments rotate ({handed}) in the plane that holds {q_text} and {direction_desc}."
            )
        else:
            angle_text = f"{decimal_value(self._cone_angle, 'cone angle'):.6g}"
            text = (
                f"Moments precess ({handed}, {angle_text}°) on a cone about {q_text}; "
                f"the rotating part starts along {direction_desc}, projected perpendicular to q."
            )
        self._summary.setText(text)

    def _resolved_target_indices(self) -> tuple[int, ...]:
        """Resolve the current atom target on the host structure, caching per selector."""

        selector = self.selector()
        cached = self._resolved_target_cache
        if cached is not None and cached[0] == selector:
            indices, error = cached[1], cached[2]
            if error is not None:
                raise ValueError(error)
            assert indices is not None
            return indices
        try:
            indices = resolve_atom_target(self._structure, selector)
        except (MagneticStructureError, ValueError) as exc:
            self._resolved_target_cache = (selector, None, str(exc))
            raise
        self._resolved_target_cache = (selector, indices, None)
        return indices

    def _target_atom_phases(self) -> dict[int, float]:
        """Return the non-zero per-atom phases on the atoms the current target selects."""

        if not self._atom_phase_turns:
            return {}
        try:
            targeted = set(self._resolved_target_indices())
        except (MagneticStructureError, ValueError):
            return {}
        return {
            int(index): float(phase)
            for index, phase in self._atom_phase_turns.items()
            if int(index) in targeted and float(phase) != 0.0
        }

    def _refresh_atom_phase_summary(self) -> None:
        try:
            self._resolved_target_indices()
        except (MagneticStructureError, ValueError):
            self._atom_phase_button.setEnabled(False)
            self._atom_phase_button.setToolTip(
                "Choose a valid atom target before editing per-atom phases."
            )
            self._atom_phase_summary.setText("")
            self._form.setRowVisible(self._atom_phase_summary, False)
            self._ensure_height_fits()
            return
        self._atom_phase_button.setEnabled(True)
        self._atom_phase_button.setToolTip(
            "Give single atoms an extra phase in turns, added to the component's phase."
        )
        phases = self._target_atom_phases()
        if phases:
            self._atom_phase_summary.setText(f"Per-atom: {_atom_phase_text(phases)}")
            self._form.setRowVisible(self._atom_phase_summary, True)
        else:
            self._atom_phase_summary.setText("")
            self._form.setRowVisible(self._atom_phase_summary, False)
        self._ensure_height_fits()

    def _edit_atom_phases(self) -> None:
        try:
            targeted = self._resolved_target_indices()
        except (MagneticStructureError, ValueError) as exc:
            QMessageBox.warning(self, "Invalid atom target", str(exc))
            return
        dialog = AtomPhaseDialog(self._structure, targeted, self._target_atom_phases(), parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        targeted_set = set(targeted)
        kept = {
            index: phase
            for index, phase in self._atom_phase_turns.items()
            if index not in targeted_set
        }
        self._atom_phase_turns = {**kept, **dialog.atom_phase_turns()}
        self._refresh_atom_phase_summary()

    def component(self, q_coeff: Sequence[float]) -> MagneticComponent:
        """Build the configured :class:`MagneticComponent` with ``q_coeff``."""

        self._resolved_target_indices()
        return replace(
            self._component_without_atom_phases(q_coeff),
            atom_phase_turns=self._target_atom_phases(),
        )

    def _component_without_atom_phases(self, q_coeff: Sequence[float]) -> MagneticComponent:
        kind = self._kind()
        amplitude = self._moment_value(kind)
        label = self._label_edit.text().strip() or self._default_label()
        selector = self.selector()
        phase_turns = decimal_value(self._phase, "phase")
        kwargs = {
            "label": label,
            "selector": selector,
            "q_coeff": q_coeff,
            "phase_turns": phase_turns,
            "component_id": self._editing_component_id,
        }
        if kind == "collinear":
            primary_direction = self._raw_unit_direction()
            return build_collinear_component(moment=amplitude * primary_direction, **kwargs)
        if kind == "spin_density_wave":
            q_cartesian_direction(self._structure.lattice_vectors, self.q_vector())
            primary_direction = self._raw_unit_direction()
            return build_spin_density_wave_component(
                amplitude_vector=amplitude * primary_direction, **kwargs
            )
        primary_direction, secondary_direction, q_direction = (
            self._constrained_component_directions(kind)
        )
        primary = amplitude * primary_direction
        secondary = amplitude * secondary_direction
        if kind == "helix":
            return build_helix_component(
                real_axis_vector=primary, imaginary_axis_vector=secondary, **kwargs
            )
        if kind == "cycloid":
            return build_cycloid_component(
                real_axis_vector=primary, imaginary_axis_vector=secondary, **kwargs
            )
        return build_conical_component(
            total_moment=amplitude,
            real_axis_direction=primary_direction,
            imaginary_axis_direction=secondary_direction,
            static_axis_direction=q_direction,
            cone_angle_degrees=decimal_value(self._cone_angle, "cone angle"),
            **kwargs,
        )

    def _validated_state(self) -> tuple[tuple[float, float, float], MagneticComponent]:
        self._resolved_target_indices()
        coeff = self.q_basis_coefficients()
        if coeff is not None:
            q_basis_combination_rlu(self._model, coeff)
        q_rlu = self.q_vector()
        effective_coeff = (
            coeff
            if coeff is not None
            else ((0.0, 0.0, 0.0) if np.allclose(q_rlu, 0.0, atol=1e-12) else (1.0, 0.0, 0.0))
        )
        return q_rlu, self.component(effective_coeff)

    def _show_component_info(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Component representation")
        dialog.resize(clamped_size(dialog, 720, 620))
        dialog.setStyleSheet(feature_dialog_stylesheet())

        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(form_spacing())
        title = QLabel("Propagation-vector representation", dialog)
        style_section_title(title)
        layout.addWidget(title)

        browser = QTextBrowser(dialog)
        browser.setOpenExternalLinks(False)
        browser.setHtml(self._component_help_html())
        layout.addWidget(browser, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, dialog)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()

    def _component_help_html(self) -> str:
        kind_label = self._kind_combo.currentText()
        kind = self._kind()
        amplitude = escape(self._amplitude.text().strip() or "A")
        try:
            q_rlu = self.q_vector()
            q_display = escape(f"({q_vector_text(q_rlu)})")
        except (MagneticStructureError, ValueError):
            q_display = escape(self._direction_display(self._typed_q))

        try:
            if kind in {"helix", "cycloid", "conical"}:
                primary_vec, secondary_vec, _q_dir = self._constrained_component_directions(kind)
            else:
                primary_vec = self._raw_unit_direction()
                secondary_vec = np.asarray((1.0, 0.0, 0.0), dtype=float)
            primary = escape(f"({q_vector_text(primary_vec)})")
            secondary = escape(f"({q_vector_text(secondary_vec)})")
        except (MagneticStructureError, ValueError):
            q_dir = self._q_cartesian_direction(allow_fallback=True)
            fallback_raw = np.asarray((1.0, 0.0, 0.0), dtype=float)
            if q_dir is not None and kind in {"helix", "cycloid", "conical"}:
                primary_vec = reference_direction_perpendicular_to(fallback_raw, q_dir)
                secondary_vec = constrained_secondary_direction(
                    kind, q_dir, primary_vec, float(self._handedness_sign())
                )
                primary = escape(f"({q_vector_text(primary_vec)})")
                secondary = escape(f"({q_vector_text(secondary_vec)})")
            else:
                primary = escape(self._direction_display(self._primary_direction))
                secondary = "(1, 0, 0)"

        phase = escape(self._phase.text().strip() or "0")
        selector = escape(atom_target_label(self.selector(), self._structure))

        if kind == "spin_density_wave":
            coefficient = (
                f"<b>S</b> = {amplitude} μ<sub>B</sub> <b>u</b><sub>1</sub>, "
                f"where <b>u</b><sub>1</sub> = {primary}"
            )
            real_space = (
                f"<b>m</b>(<b>r</b>) = {amplitude} μ<sub>B</sub> "
                f"cos[2π(<b>q</b>·<b>r</b> + {phase})] <b>u</b><sub>1</sub>"
            )
            example = (
                f"If <b>q</b> = (0, 0, 1/2), neighbouring cells along c alternate between "
                f"+{amplitude} μ<sub>B</sub> and −{amplitude} μ<sub>B</sub> along {primary}."
            )
        elif kind == "helix":
            coefficient = (
                f"<b>S</b> = {amplitude} μ<sub>B</sub> "
                f"(<b>u</b><sub>1</sub> + i <b>u</b><sub>2</sub>), where "
                f"<b>u</b><sub>1</sub> = {primary} and <b>u</b><sub>2</sub> = {secondary}"
            )
            real_space = (
                f"<b>m</b>(<b>r</b>) = {amplitude} μ<sub>B</sub> "
                "[cos θ <b>u</b><sub>1</sub> + sin θ <b>u</b><sub>2</sub>]"
            )
            example = (
                "The spin keeps constant size and rotates in the plane perpendicular to "
                "<b>q</b>. MuFinder projects the reference direction into this plane, then derives "
                "the second axis from <b>q</b> and the selected handedness."
            )
        elif kind == "cycloid":
            coefficient = (
                f"<b>S</b> = {amplitude} μ<sub>B</sub> "
                f"(<b>u</b><sub>1</sub> + i <b>u</b><sub>2</sub>), where "
                f"<b>u</b><sub>1</sub> = {primary} and <b>u</b><sub>2</sub> = {secondary}"
            )
            real_space = (
                f"<b>m</b>(<b>r</b>) = {amplitude} μ<sub>B</sub> "
                "[cos θ <b>u</b><sub>1</sub> + sin θ <b>u</b><sub>2</sub>]"
            )
            example = (
                "The cycloidal rotation plane contains <b>q</b>. MuFinder projects the reference "
                "direction perpendicular to <b>q</b> and uses the propagation direction as the second "
                "axis, with sign set by handedness."
            )
        elif kind == "conical":
            cone_angle = escape(self._cone_angle.text().strip() or "α")
            coefficient = (
                f"<b>S</b><sub>0</sub> = {amplitude} cos({cone_angle}°) μ<sub>B</sub> "
                f"<b>u</b><sub>3</sub>, and <b>S</b><sub>q</sub> = {amplitude} sin({cone_angle}°) "
                f"μ<sub>B</sub> (<b>u</b><sub>1</sub> + i <b>u</b><sub>2</sub>)"
            )
            real_space = (
                f"<b>m</b>(<b>r</b>) = {amplitude} cos({cone_angle}°) μ<sub>B</sub> <b>u</b><sub>3</sub> + "
                f"{amplitude} sin({cone_angle}°) μ<sub>B</sub> "
                "[cos θ <b>u</b><sub>1</sub> + sin θ <b>u</b><sub>2</sub>]"
            )
            example = (
                "This is stored as two Fourier terms in one component: a uniform q=0 moment along "
                "the cone axis and a finite-q helix in the perpendicular plane. MuFinder fixes the "
                "cone axis parallel to <b>q</b> and derives the second transverse axis from handedness."
            )
        else:
            coefficient = (
                f"<b>S</b> = {amplitude} μ<sub>B</sub> <b>u</b><sub>1</sub>, "
                f"where <b>u</b><sub>1</sub> = {primary}"
            )
            real_space = (
                f"<b>m</b>(<b>r</b>) = {amplitude} μ<sub>B</sub> "
                f"cos[2π(<b>q</b>·<b>r</b> + {phase})] <b>u</b><sub>1</sub>"
            )
            example = (
                f"For <b>q</b> = (0, 0, 0), every selected atom has the same moment: "
                f"{amplitude} μ<sub>B</sub> along {primary}, shifted only by the phase."
            )

        return f"""
        <html>
        <body style="font-size: 13px;">
          <h2>{escape(kind_label)}</h2>
          <p>
            This component is applied to <b>{selector}</b>. The propagation vector in the dialog is
          </p>
          <p style="text-align: center; font-size: 15px;">
            <b>q</b> = {q_display} in reciprocal lattice units.
          </p>
          <p>
            MuFinder stores the component as a complex Fourier coefficient. For a selected atom at fractional
            position <b>r</b>, and for translated copies in a preview supercell, the displayed moment is
          </p>
          <p style="text-align: center; font-size: 15px;">
            <b>m</b>(<b>r</b>) = Re[ <b>S</b> exp(-2πi(<b>q</b>·<b>r</b> + φ)) ].
          </p>
          <p>
            The phase parameter is φ = <b>{phase}</b> turns. One turn is a full period, so 0.25 is a quarter-period
            shift and 0.5 reverses a cosine component.
          </p>
          <p>
            Directions are chosen along crystal axes or entered as Cartesian x, y, z components and normalised
            before the moment is applied. For helical, cycloidal, and conical components, MuFinder constrains
            these directions using the propagation-vector geometry before storing the Cartesian moment vector
            in μ<sub>B</sub>.
          </p>
          <h3>Coefficient stored for this component</h3>
          <p style="text-align: center; font-size: 15px;">{coefficient}</p>
          <h3>Equivalent real-space form</h3>
          <p style="text-align: center; font-size: 15px;">{real_space}</p>
          <p>
            Here θ = -2π(<b>q</b>·<b>r</b> + {phase}). The sign convention matches the complex exponential used by
            the internal model and by the field-calculation export path.
          </p>
          <h3>Example</h3>
          <p>{example}</p>
        </body>
        </html>
        """

    @staticmethod
    def _direction_display(inputs: DecimalTriple) -> str:
        return "(" + ", ".join(edit.text().strip() or "0" for edit in inputs) + ")"

    def accept(self) -> None:  # noqa: D401 - Qt API override.
        """Accept the dialog only when the component builds cleanly."""

        try:
            self._validated_state()
        except (MagneticStructureError, ValueError) as exc:
            QMessageBox.warning(self, "Invalid magnetic component", str(exc))
            return
        super().accept()


class AtomPhaseDialog(QDialog):
    """Table of the atoms a component targets, each with an editable extra phase in turns."""

    _PHASE_COLUMN = 3
    _PHASE_LIMIT = 10.0

    def __init__(
        self,
        structure: Structure,
        atom_indices: Sequence[int],
        phases: Mapping[int, float],
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Per-atom phases")
        self.resize(clamped_size(self, 620, 460))
        self.setStyleSheet(feature_dialog_stylesheet())
        self._atom_indices = tuple(int(index) for index in atom_indices)

        self._table = create_workflow_table(
            ("Atom", "Species", "Position (fractional)", "Extra phase (turns)"),
            resize_to_contents_columns=(0, 1),
            editable=True,
            selection_behavior=QAbstractItemView.SelectionBehavior.SelectItems,
            accessible_name="Per-atom phases",
        )
        self._table.setRowCount(len(self._atom_indices))
        for row, index in enumerate(self._atom_indices):
            labels = (
                str(index + 1),
                str(structure.species[index]),
                _fractional_position_label(structure.fractional_positions[index]),
            )
            for column, text in enumerate(labels):
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self._table.setItem(row, column, item)
            phase = float(phases.get(index, 0.0))
            self._table.setItem(
                row, self._PHASE_COLUMN, QTableWidgetItem(f"{phase:.8g}" if phase else "")
            )

        if self._atom_indices:
            self._table.setCurrentCell(0, self._PHASE_COLUMN)
        self._clear_button = QPushButton("Clear phases")
        self._clear_button.clicked.connect(self._clear_phases)
        self._build_layout()

    def _build_layout(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(form_spacing())
        title = QLabel("Per-atom phases", self)
        style_section_title(title)
        layout.addWidget(title)
        intro = QLabel(
            "An extra phase in turns for single atoms, added to the component's phase and to "
            "the q · r phase of the atom's position. A blank cell is 0. Only the atoms the "
            "component applies to are listed."
        )
        intro.setWordWrap(True)
        style_hint_text(intro)
        layout.addWidget(intro)
        layout.addWidget(self._table, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.addButton(self._clear_button, QDialogButtonBox.ButtonRole.ResetRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def atom_phase_turns(self) -> dict[int, float]:
        """Return the non-zero phases by unit-cell atom index, raising ``ValueError`` for a bad cell."""

        phases: dict[int, float] = {}
        for row, index in enumerate(self._atom_indices):
            item = self._table.item(row, self._PHASE_COLUMN)
            text = item.text().strip() if item is not None else ""
            if not text:
                continue
            value = _bounded_decimal(
                text, f"the phase of atom {index + 1}", -self._PHASE_LIMIT, self._PHASE_LIMIT
            )
            if value != 0.0:
                phases[index] = value
        return phases

    def _clear_phases(self) -> None:
        if not workflow_table_utils.confirm_destructive(
            self,
            "Clear per-atom phases",
            "Clear the phase of every atom in this table?",
            "Nothing changes until you click OK.",
            "Clear phases",
        ):
            return
        for row in range(self._table.rowCount()):
            self._table.setItem(row, self._PHASE_COLUMN, QTableWidgetItem(""))

    def accept(self) -> None:  # noqa: D401 - Qt API override.
        """Accept only when every phase cell holds a valid number."""

        try:
            self.atom_phase_turns()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid per-atom phase", str(exc))
            return
        super().accept()


class MagneticComponentTable(TabStopTable):
    """Component table with platform-aware deletion keys."""

    def __init__(
        self,
        rows: int,
        columns: int,
        *,
        delete_callback: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(rows, columns, parent)
        self._delete_callback = delete_callback
        track_item_view_corners(self)
        self.viewport().installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API naming.
        if watched is self.viewport() and event.type() == QEvent.Type.KeyPress:
            if self._handle_delete_key(event):
                return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        if self._handle_delete_key(event):
            return
        super().keyPressEvent(event)

    def _handle_delete_key(self, event) -> bool:
        if not (
            event.matches(QKeySequence.StandardKey.Delete) or event.key() == Qt.Key.Key_Backspace
        ):
            return False
        if self.state() == QAbstractItemView.State.EditingState:
            return False
        if self._delete_callback is not None:
            self._delete_callback()
        event.accept()
        return True


def direction_inputs(
    values: Sequence[float],
    *,
    minimum: float = -100.0,
    maximum: float = 100.0,
    placeholders: Sequence[str] = ("x", "y", "z"),
) -> DecimalTriple:
    """Three decimal fields for a direction's components, showing ``values``."""

    x, y, z = (
        DecimalLineEdit(
            standard_notation=True,
            text=f"{float(value):g}",
            minimum=minimum,
            maximum=maximum,
            placeholder=placeholder,
        )
        for value, placeholder in zip(values, placeholders, strict=True)
    )
    return (x, y, z)


def inline_group(widgets: Sequence[QWidget]) -> QWidget:
    """Lay ``widgets`` out in one compact row with no margins of its own."""

    group = QWidget()
    style_inline_group(group)
    layout = QHBoxLayout(group)
    layout.setContentsMargins(0, 0, 0, 0)
    for widget in widgets:
        layout.addWidget(widget)
    return group


def direction_group(inputs: DecimalTriple) -> QWidget:
    return inline_group(inputs)


def decimal_value(edit: DecimalLineEdit, label: str) -> float:
    """The required value of ``edit``, inside its range, naming ``label`` on error."""

    text = edit.text().strip()
    if not text:
        raise ValueError(f"{label} is required")
    return _bounded_decimal(text, label, edit.minimum(), edit.maximum())


def direction_value(inputs: DecimalTriple, label: str) -> tuple[float, float, float]:
    """The three required components of a direction, naming ``label`` on error."""

    x, y, z = (decimal_value(edit, f"{label} component") for edit in inputs)
    return (x, y, z)


def unit_direction(inputs: DecimalTriple, label: str) -> np.ndarray:
    """The direction ``inputs`` give, as a unit vector; a zero direction is refused."""

    return nonzero_unit_direction(direction_value(inputs, label), label)


def set_direction_inputs(inputs: DecimalTriple, values: Sequence[float]) -> None:
    """Show ``values`` in ``inputs``, leaving a field whose text already matches untouched."""

    for edit, value in zip(inputs, values, strict=True):
        text = f"{float(value):.8g}"
        if edit.text() != text:
            edit.setText(text)


def _bounded_decimal(text: str, label: str, minimum: float, maximum: float) -> float:
    """Parse ``text`` as a finite decimal between ``minimum`` and ``maximum``, naming ``label`` on error."""

    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"{label} must be a decimal number") from exc
    if not np.isfinite(value) or value < minimum or value > maximum:
        raise ValueError(f"{label} must be between {minimum:g} and {maximum:g}")
    return value


def _ensure_period(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return ""
    return stripped if stripped.endswith((".", "!", "?")) else f"{stripped}."


def _atom_phase_text(phases: Mapping[int, float]) -> str:
    """List per-atom phases as ``atom 2 +0.5 turns, atom 4 +0.5 turns``, atoms numbered from 1."""

    return ", ".join(
        f"atom {index + 1} {phase:+.8g} turns" for index, phase in sorted(phases.items())
    )


_MAX_TOOLTIP_ATOMS = 24
_MAX_TOOLTIP_TERMS = 12
_COMPONENT_KIND_LABELS: dict[str, str] = {
    "legacy_moment": "Moment",
    "collinear": "Collinear",
    "spin_density_wave": "Spin-density wave",
    "helix": "Helix",
    "cycloid": "Cycloid",
    "conical": "Conical",
    "texture": "Texture",
}
_TEXTURE_MODE_LABELS: dict[str, str] = {
    "hexagonal_skyrmion": "Hexagonal skyrmion",
    "square_skyrmion": "Square skyrmion",
    "custom": "Custom texture",
}


def selector_label(
    selector: AtomSelector,
    structure: Structure | None = None,
    *,
    compact: bool = False,
) -> str:
    """Format ``selector`` for display in tables (``compact=True``) or combo boxes."""

    if selector.kind == "all":
        return "All atoms"
    if selector.kind == "species":
        return "Element: " + ", ".join(str(value) for value in selector.values)
    if selector.kind == "indices":
        return _indices_selector_label(selector, structure)
    if selector.kind == "symmetry_equivalent" and selector.values:
        if compact:
            return _compact_equivalent_selector_label(selector, structure)
        if structure is not None:
            return _equivalent_selector_label(selector, structure)
        return f"Equivalent site containing atom {int(selector.values[0]) + 1}"
    return selector.kind.replace("_", " ").capitalize()


def selector_tooltip(selector: AtomSelector, structure: Structure | None = None) -> str:
    """Return a detailed tooltip for ``selector`` with fractional coordinates and atom numbers."""

    if selector.kind == "all":
        if structure is None:
            return "Applies to all atoms in the unit cell."
        indices = tuple(range(len(structure.species)))
        header = f"All atoms ({plural(len(indices), 'atom')})"
        details = _atom_detail_lines(structure, indices)
        return f"{header}\n{details}" if details else header
    if selector.kind == "species":
        species_names = ", ".join(str(value) for value in selector.values)
        if structure is None:
            return f"Element: {species_names}"
        try:
            indices = resolve_atom_selector(structure, selector)
        except ValueError:
            indices = ()
        header = f"Element: {species_names} ({plural(len(indices), 'atom')})"
        details = _atom_detail_lines(structure, indices)
        return f"{header}\n{details}" if details else header
    if selector.kind == "indices":
        indices = tuple(int(value) for value in selector.values)
        if not indices:
            return "No atoms selected."
        if structure is None:
            return ", ".join(f"Atom {index + 1}" for index in indices)
        if len(indices) == 1:
            return _atom_detail_line(structure, indices[0])
        header = plural(len(indices), "selected atom")
        details = _atom_detail_lines(structure, indices)
        return f"{header}\n{details}" if details else header
    if selector.kind == "symmetry_equivalent" and selector.values:
        representative = int(selector.values[0])
        if structure is not None and 0 <= representative < len(structure.species):
            species = str(structure.species[representative])
            position = _fractional_position_label(structure.fractional_positions[representative])
            try:
                indices = resolve_atom_selector(structure, selector)
            except ValueError:
                indices = (representative,)
            header = f"Equivalent site: {species} at ({position}) ({plural(len(indices), 'atom')})"
            details = _atom_detail_lines(structure, indices)
            return f"{header}\n{details}" if details else header
        return f"Equivalent site containing atom {representative + 1}."
    return selector_label(selector, structure)


def _indices_selector_label(selector: AtomSelector, structure: Structure | None) -> str:
    indices = [int(value) for value in selector.values]
    if not indices:
        return "No atoms"
    if len(indices) == 1:
        index = indices[0]
        if structure is not None and 0 <= index < len(structure.species):
            return f"Atom {index + 1} ({structure.species[index]})"
        return f"Atom {index + 1}"
    entries = [
        f"{structure.species[index]} {index + 1}"
        if structure is not None and 0 <= index < len(structure.species)
        else str(index + 1)
        for index in indices
    ]
    if len(entries) <= 3:
        shown = ", ".join(entries)
    else:
        shown = ", ".join(entries[:2]) + ", …"
    return f"{plural(len(indices), 'atom')} ({shown})"


def _compact_equivalent_selector_label(selector: AtomSelector, structure: Structure | None) -> str:
    representative = int(selector.values[0])
    if structure is None or not (0 <= representative < len(structure.species)):
        return f"Equivalent site (atom {representative + 1})"
    species = str(structure.species[representative])
    try:
        indices = resolve_atom_selector(structure, selector)
    except ValueError:
        indices = (representative,)
    return f"{species} site ({plural(len(indices), 'atom')})"


def _structure_atom_labels(structure: Structure) -> Sequence[object] | None:
    raw_labels = structure.properties.get("atom_labels")
    if isinstance(raw_labels, Sequence) and not isinstance(raw_labels, (str, bytes)):
        return raw_labels
    magnetic_meta = structure.properties.get("magnetic_structure")
    if isinstance(magnetic_meta, Mapping):
        nested_labels = magnetic_meta.get("atom_labels")
        if isinstance(nested_labels, Sequence) and not isinstance(nested_labels, (str, bytes)):
            return nested_labels
    return None


def _atom_detail_line(structure: Structure, index: int) -> str:
    if not (0 <= index < len(structure.species)):
        return f"Atom {index + 1} (out of range)"
    species = str(structure.species[index])
    position = _fractional_position_label(structure.fractional_positions[index])
    raw_labels = _structure_atom_labels(structure)
    label = (
        str(raw_labels[index]).strip() if raw_labels is not None and index < len(raw_labels) else ""
    )
    if label and label != species:
        return f"Atom {index + 1} ({species}, {label}) at ({position})"
    return f"Atom {index + 1} ({species}) at ({position})"


def _atom_detail_lines(structure: Structure, indices: Sequence[int]) -> str:
    lines = [_atom_detail_line(structure, index) for index in indices[:_MAX_TOOLTIP_ATOMS]]
    remaining = len(indices) - len(lines)
    if remaining > 0:
        lines.append(f"… and {plural(remaining, 'more atom')}")
    return "\n".join(lines)


def _equivalent_selector_label(selector: AtomSelector, structure: Structure) -> str:
    representative = int(selector.values[0])
    atom_count = len(structure.species)
    if representative < 0 or representative >= atom_count:
        return f"Equivalent site containing atom {representative + 1}"

    species = str(structure.species[representative])
    position = _fractional_position_label(structure.fractional_positions[representative])
    try:
        indices = resolve_atom_selector(structure, selector)
    except ValueError:
        indices = (representative,)
    count = len(indices)
    index_label = ", ".join(str(index + 1) for index in indices)
    atom_word = "atom" if count == 1 else "atoms"
    return (
        f"{species} site: atom {representative + 1} at ({position}); "
        f"{count} equivalent {atom_word} ({index_label})"
    )


def _fractional_position_label(position: object) -> str:
    values = np.asarray(position, dtype=float).reshape(3)
    return ", ".join(_compact_float(value) for value in values)


def _compact_float(value: float) -> str:
    if abs(value) < 5e-13:
        value = 0.0
    return f"{float(value):.5g}"


def component_kind_label(component: MagneticComponent) -> str:
    """The name a component's stored ``kind`` is shown under."""

    return _COMPONENT_KIND_LABELS.get(component.kind, component.kind.replace("_", " ").capitalize())


def component_q_label(model: MagneticStructureModel, component: MagneticComponent) -> str:
    """List each distinct q a component uses as its q-basis combination and its r.l.u. vector."""

    values: list[str] = []
    for term in component.terms:
        vector = q_vector_text(model.q_coeff_to_rlu(term.q_coeff))
        expression = q_coeff_expression(term.q_coeff)
        value = f"({vector})" if expression == "0" else f"{expression} = ({vector})"
        if value not in values:
            values.append(value)
    return "; ".join(values) or "-"


def create_q_basis_table(*, editable: bool) -> QTableWidget:
    """Build the three-row ``Row`` / ``q (r.l.u.)`` / ``Used by`` table that shows a model's q basis."""

    table = create_workflow_table(
        _Q_BASIS_HEADERS,
        resize_to_contents_columns=(0,),
        selection_mode=QAbstractItemView.SelectionMode.NoSelection,
        editable=editable,
    )
    table.setRowCount(3)
    table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.setSizeAdjustPolicy(QAbstractItemView.SizeAdjustPolicy.AdjustToContents)
    table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    return table


def fill_q_basis_table(table: QTableWidget, model: MagneticStructureModel) -> None:
    """Show each q-basis row, its vector and the components that use it, all read-only."""

    components = {component.component_id: component for component in model.components}
    for slot in q_basis_slots(model):
        users = [
            components[component_id].label
            + ("" if components[component_id].enabled else " (disabled)")
            for component_id in slot.component_ids
        ]
        users_item = QTableWidgetItem(", ".join(users) if users else "Unused")
        users_item.setToolTip("\n".join(users) if users else "No component references this row.")
        if not users:
            users_item.setForeground(QColor(current_palette().text_muted))
        for column, item in enumerate(
            (QTableWidgetItem(slot.label), QTableWidgetItem(q_vector_text(slot.q_rlu)), users_item)
        ):
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            table.setItem(slot.index, column, item)


def configure_editable_q_basis_table(table: QTableWidget, model: MagneticStructureModel) -> None:
    """Populate ``table`` with ``model``'s q basis, editability flags and slot-specific tooltips."""

    fill_q_basis_table(table, model)
    for slot in q_basis_slots(model):
        vector_item = table.item(slot.index, 1)
        if not slot.texture_component_ids:
            vector_item.setFlags(vector_item.flags() | Qt.ItemFlag.ItemIsEditable)
        if slot.texture_component_ids:
            vector_item.setToolTip(
                "Used by a texture, whose moment directions follow its q vectors: edit the texture to change it."
            )
        elif slot.direction_component_ids:
            vector_item.setToolTip(
                "Double-click to change the wavelength: a helix, cycloid or conical component uses this row, "
                "so only edits that keep its wavevector directions are accepted."
            )
        elif slot.in_use:
            vector_item.setToolTip(
                "Double-click to edit; every component that uses this row changes wavevector with it."
            )
        else:
            vector_item.setToolTip(
                "Unused: double-click to edit. Adding a component with a new q fills an unused row."
            )


def apply_q_basis_table_edit(
    table: QTableWidget,
    item: QTableWidgetItem,
    model: MagneticStructureModel,
    parent: QWidget | None,
) -> tuple[MagneticStructureModel, bool, bool]:
    """Validate an edited q-basis cell, warn on error, and normalise or revert the cell text.

    Returns ``(updated_model, changed, valid)``. Writes ``item``'s text back
    with ``table`` signals blocked so re-entrant ``itemChanged`` signals do not fire.
    """

    index = item.row()
    changed = False
    valid = True
    updated = model
    try:
        q_rlu = parse_q_vector_text(item.text())
        if not np.allclose(q_rlu, model.q_basis_rlu[index], atol=1e-12, rtol=0.0):
            updated = set_q_basis_vector(model, index, q_rlu)
            changed = True
    except (MagneticStructureError, ValueError) as exc:
        valid = False
        QMessageBox.warning(parent, "Invalid propagation vector", str(exc))
    blocked = table.blockSignals(True)
    try:
        item.setText(q_vector_text(updated.q_basis_rlu[index]))
    finally:
        table.blockSignals(blocked)
    return updated, changed, valid


def parse_q_vector_text(text: str) -> tuple[float, float, float]:
    """Read ``h, k, l`` (commas, spaces and surrounding brackets are all accepted)."""

    parts = text.strip().strip("()[]").replace(",", " ").split()
    if len(parts) != 3:
        raise ValueError(
            "Enter three numbers h, k, l in reciprocal-lattice units, for example 0.25, 0, 0."
        )
    try:
        return (float(parts[0]), float(parts[1]), float(parts[2]))
    except ValueError:
        raise ValueError(f"'{text.strip()}' is not three numbers h, k, l.") from None


def q_vector_text(values: Sequence[float]) -> str:
    return ", ".join(
        format_table_number(value, absolute_tolerance=5e-13, relative_tolerance=0.0)
        for value in values
    )


def component_moment_label(
    component: MagneticComponent,
    structure: Structure | None = None,
    model: MagneticStructureModel | None = None,
) -> str:
    """Return a concise, human-readable summary of ``component``'s moment."""

    if not component.terms:
        return "-"
    if is_texture_component(component):
        return f"{_texture_mode_label(component)} ({plural(len(component.terms), 'term')})"
    if component.kind == "conical" and len(component.terms) >= 2:
        return _conical_moment_label(component, structure, model)
    if component.kind in {"helix", "cycloid"}:
        coefficient = component.terms[0].coefficient
        real_norm = float(np.linalg.norm(np.asarray(coefficient.real, dtype=float)))
        imag_norm = float(np.linalg.norm(np.asarray(coefficient.imaginary, dtype=float)))
        amplitude = 0.5 * (real_norm + imag_norm)
        handedness = _rotating_handedness(component, structure, model)
        if handedness is not None:
            return f"{_format_moment_magnitude(amplitude)}, {_handedness_word(handedness)}"
        return _format_moment_magnitude(amplitude)
    if component.kind == "spin_density_wave":
        coefficient = component.terms[0].coefficient
        real = np.asarray(coefficient.real, dtype=float)
        imag = np.asarray(coefficient.imaginary, dtype=float)
        real_norm = float(np.linalg.norm(real))
        imag_norm = float(np.linalg.norm(imag))
        magnitude = (
            real_norm if imag_norm <= 1e-12 else float(np.linalg.norm(coefficient.to_array()))
        )
        if magnitude <= 1e-12:
            return "0 μB (SDW)"
        axis_vec = real if real_norm >= imag_norm else imag
        axis_norm = float(np.linalg.norm(axis_vec))
        direction = _moment_direction_label(axis_vec / axis_norm, structure, signed=False)
        return f"{_format_moment_magnitude(magnitude)} along {direction} (SDW)"

    return _single_term_moment_label(component, structure, model)


def _conical_moment_label(
    component: MagneticComponent,
    structure: Structure | None,
    model: MagneticStructureModel | None,
) -> str:
    static_coeff = component.terms[0].coefficient.to_array()
    rotating = component.terms[1].coefficient
    rotating_norm = 0.5 * (
        float(np.linalg.norm(np.asarray(rotating.real, dtype=float)))
        + float(np.linalg.norm(np.asarray(rotating.imaginary, dtype=float)))
    )
    q_direction = _component_q_direction(component, structure, model)
    axis: np.ndarray | None = None
    handedness: str | None = None
    if q_direction is not None:
        _, _, real_dir, imag_dir, axis = conical_component_geometry(component, q_direction)
        if rotating_norm > 1e-12:
            handedness = _handedness_word(rotation_handedness(real_dir, imag_dir, axis))

    phases = _target_phase_turns(component, structure, model)
    axial_moments = [np.real(static_coeff * np.exp(-2j * np.pi * phase)) for phase in phases]
    first = axial_moments[0]
    if all(np.allclose(moment, first, atol=1e-9, rtol=0.0) for moment in axial_moments[1:]):
        static_component = float(first @ axis) if axis is not None else float(np.linalg.norm(first))
        amplitude = float(np.hypot(static_component, rotating_norm))
        angle = float(np.degrees(np.arctan2(rotating_norm, static_component)))
        parts = [_format_moment_magnitude(amplitude), f"cone {_compact_moment_value(angle)}°"]
        if handedness is not None:
            parts.append(handedness)
        return ", ".join(parts)

    if all(
        np.allclose(moment, first, atol=1e-9, rtol=0.0)
        or np.allclose(moment, -first, atol=1e-9, rtol=0.0)
        for moment in axial_moments[1:]
    ):
        axial_norm = float(np.linalg.norm(first))
        amplitude = float(np.hypot(axial_norm, rotating_norm))
        angle = float(np.degrees(np.arctan2(rotating_norm, axial_norm)))
        parts = [_format_moment_magnitude(amplitude), f"cone {_compact_moment_value(angle)}°"]
        if handedness is not None:
            parts.append(handedness)
        return f"{', '.join(parts)} (phased)"

    if rotating_norm > 1e-12:
        parts = [f"{_format_moment_magnitude(rotating_norm)} rotating"]
        if handedness is not None:
            parts.append(handedness)
        return f"{', '.join(parts)} (phased)"
    return f"{_format_moment_magnitude(float(np.linalg.norm(static_coeff)))} (phased)"


def _is_zero_q_term(term: object, model: MagneticStructureModel | None) -> bool:
    q_coeff = getattr(term, "q_coeff", (0.0, 0.0, 0.0))
    if model is not None:
        return bool(np.allclose(model.q_coeff_to_rlu(q_coeff), 0.0, atol=1e-12))
    return all(abs(float(value)) <= 1e-12 for value in q_coeff)


def _target_phase_turns(
    component: MagneticComponent,
    structure: Structure | None,
    model: MagneticStructureModel | None,
) -> tuple[float, ...]:
    base_phase = (0.0 if model is None else float(model.global_phase_turns)) + float(
        component.phase_turns
    )
    if structure is not None:
        try:
            indices = resolve_atom_selector(structure, component.selector)
        except (MagneticStructureError, ValueError):
            indices = ()
        if indices:
            return tuple(
                base_phase + float(component.atom_phase_turns.get(int(index), 0.0))
                for index in indices
            )
    if component.selector.kind == "indices" and component.selector.values:
        return tuple(
            base_phase + float(component.atom_phase_turns.get(int(index), 0.0))
            for index in component.selector.values
        )
    if not component.atom_phase_turns:
        return (base_phase,)
    return (
        base_phase,
        *(base_phase + float(phase) for phase in component.atom_phase_turns.values()),
    )


def _canonical_axis_unit(unit_vec: np.ndarray) -> np.ndarray:
    for value in unit_vec:
        if abs(float(value)) > 1e-9:
            return -unit_vec if float(value) < 0.0 else unit_vec
    return unit_vec


def _zero_q_moment_label(
    component: MagneticComponent,
    structure: Structure | None,
    model: MagneticStructureModel | None,
) -> str:
    coefficient = component.terms[0].coefficient.to_array()
    phases = _target_phase_turns(component, structure, model)
    moments = [np.real(coefficient * np.exp(-2j * np.pi * phase)) for phase in phases]
    first = moments[0]
    if all(np.allclose(moment, first, atol=1e-9, rtol=0.0) for moment in moments[1:]):
        norm = float(np.linalg.norm(first))
        if norm <= 1e-12:
            return "0 μB"
        direction = _moment_direction_label(first / norm, structure, signed=True)
        return f"{_format_moment_magnitude(norm)} along {direction}"

    nonzero = [moment for moment in moments if float(np.linalg.norm(moment)) > 1e-12]
    if not nonzero:
        return "0 μB"
    ref = nonzero[0]
    ref_norm = float(np.linalg.norm(ref))
    ref_unit = _canonical_axis_unit(ref / ref_norm)
    if all(
        np.allclose(moment, ref, atol=1e-9, rtol=0.0)
        or np.allclose(moment, -ref, atol=1e-9, rtol=0.0)
        for moment in moments
    ):
        direction = _moment_direction_label(ref_unit, structure, signed=False)
        return f"{_format_moment_magnitude(ref_norm)} along ±{direction}"

    amplitude = float(np.linalg.norm(coefficient))
    if all(
        float(np.linalg.norm(np.cross(moment / float(np.linalg.norm(moment)), ref_unit))) <= 1e-6
        for moment in nonzero
    ):
        direction = _moment_direction_label(ref_unit, structure, signed=False)
        return f"{_format_moment_magnitude(amplitude)} along {direction} (phased)"
    return f"{_format_moment_magnitude(amplitude)} (phased)"


def _single_term_moment_label(
    component: MagneticComponent,
    structure: Structure | None,
    model: MagneticStructureModel | None,
) -> str:
    term = component.terms[0]
    if len(component.terms) == 1 and _is_zero_q_term(term, model):
        return _zero_q_moment_label(component, structure, model)

    coefficient = term.coefficient
    real = np.asarray(coefficient.real, dtype=float)
    imag = np.asarray(coefficient.imaginary, dtype=float)
    real_norm = float(np.linalg.norm(real))
    imag_norm = float(np.linalg.norm(imag))
    if imag_norm <= 1e-12:
        if real_norm <= 1e-12:
            return "0 μB"
        direction = _moment_direction_label(
            _canonical_axis_unit(real / real_norm), structure, signed=False
        )
        return f"{_format_moment_magnitude(real_norm)} along {direction}"
    magnitude = float(np.linalg.norm(coefficient.to_array()))
    if magnitude <= 1e-12:
        return "0 μB"
    if real_norm <= 1e-12 or float(np.linalg.norm(np.cross(real, imag))) <= (
        1e-6 * real_norm * imag_norm
    ):
        axis_vec = real if real_norm >= imag_norm else imag
        axis_norm = float(np.linalg.norm(axis_vec))
        direction = _moment_direction_label(
            _canonical_axis_unit(axis_vec / axis_norm), structure, signed=False
        )
        return f"{_format_moment_magnitude(magnitude)} along {direction}"
    return f"{_format_moment_magnitude(magnitude)} (complex)"


def component_moment_tooltip(
    component: MagneticComponent,
    structure: Structure | None = None,
    model: MagneticStructureModel | None = None,
) -> str:
    """Return a full mathematical tooltip for ``component``'s Fourier vectors and phases."""

    if not component.terms:
        return "No Fourier terms."
    lines: list[str] = []
    if is_texture_component(component):
        magnitudes = [
            float(np.linalg.norm(term.coefficient.to_array())) for term in component.terms
        ]
        lines.append(
            f"{_texture_mode_label(component)} ({plural(len(component.terms), 'Fourier term')})"
        )
        lines.append(
            f"Largest Fourier coefficient norm: {_format_moment_magnitude(max(magnitudes))}"
        )
        for term in component.terms[:_MAX_TOOLTIP_TERMS]:
            expr = q_coeff_expression(term.q_coeff)
            lines.append(f"{expr}: {_format_fourier_vector(term.coefficient)}")
        remaining = len(component.terms) - _MAX_TOOLTIP_TERMS
        if remaining > 0:
            lines.append(f"… and {plural(remaining, 'more term')}")
    elif component.kind == "conical" and len(component.terms) >= 2:
        static = float(np.linalg.norm(np.asarray(component.terms[0].coefficient.real, dtype=float)))
        rotating = component.terms[1].coefficient
        rotating_norm = 0.5 * (
            float(np.linalg.norm(np.asarray(rotating.real, dtype=float)))
            + float(np.linalg.norm(np.asarray(rotating.imaginary, dtype=float)))
        )
        summary = component_moment_label(component, structure, model)
        lines.append(
            f"Conical: {summary} "
            f"(static {_format_moment_magnitude(static)}, "
            f"rotating {_format_moment_magnitude(rotating_norm)})"
        )
        lines.append(f"Static (q = 0): {_format_fourier_vector(component.terms[0].coefficient)}")
        lines.append(f"Rotating: {_format_fourier_vector(component.terms[1].coefficient)}")
    elif component.kind in {"helix", "cycloid"}:
        summary = component_moment_label(component, structure, model)
        lines.append(f"{component_kind_label(component)}: {summary}")
        lines.append(f"Fourier vector: {_format_fourier_vector(component.terms[0].coefficient)}")
    else:
        if len(component.terms) == 1:
            lines.append(
                f"Fourier vector: {_format_fourier_vector(component.terms[0].coefficient)}"
            )
        else:
            for term in component.terms[:_MAX_TOOLTIP_TERMS]:
                expr = q_coeff_expression(term.q_coeff)
                lines.append(f"{expr}: {_format_fourier_vector(term.coefficient)}")
            remaining = len(component.terms) - _MAX_TOOLTIP_TERMS
            if remaining > 0:
                lines.append(f"… and {plural(remaining, 'more term')}")

    if model is not None and abs(float(model.global_phase_turns)) > 1e-12:
        lines.append(f"Global phase: {float(model.global_phase_turns):.8g} turns")
    if abs(float(component.phase_turns)) > 1e-12:
        lines.append(f"Phase: {float(component.phase_turns):.8g} turns")
    if component.atom_phase_turns:
        lines.append(f"Per-atom phases: {_atom_phase_text(component.atom_phase_turns)}")
    return "\n".join(lines)


def _texture_mode_label(component: MagneticComponent) -> str:
    mode = str(component.metadata.get("texture_mode", "custom")).strip()
    if mode in _TEXTURE_MODE_LABELS:
        return _TEXTURE_MODE_LABELS[mode]
    cleaned = mode.replace("_", " ").strip()
    return cleaned.capitalize() if cleaned else "Custom texture"


def _handedness_word(sign: int) -> str:
    return "right-handed" if int(sign) >= 0 else "left-handed"


def _component_q_direction(
    component: MagneticComponent,
    structure: Structure | None,
    model: MagneticStructureModel | None,
) -> np.ndarray | None:
    if structure is None or model is None or not structure.lattice_vectors:
        return None
    q_rlu = component_propagation_rlu(model, component)
    if np.allclose(q_rlu, 0.0, atol=1e-12):
        return None
    try:
        return propagation_direction(
            structure.lattice_vectors,
            q_rlu,
            allow_fallback=False,
        )
    except (MagneticStructureError, ValueError):
        return None


def _rotating_handedness(
    component: MagneticComponent,
    structure: Structure | None,
    model: MagneticStructureModel | None,
) -> int | None:
    q_direction = _component_q_direction(component, structure, model)
    if q_direction is None or not component.terms:
        return None
    coefficient = component.terms[0].coefficient
    real = np.asarray(coefficient.real, dtype=float)
    imag = np.asarray(coefficient.imaginary, dtype=float)
    if float(np.linalg.norm(real)) <= 1e-12 or float(np.linalg.norm(imag)) <= 1e-12:
        return None
    if component.kind == "cycloid":
        return 1 if float(np.dot(imag, q_direction)) >= 0.0 else -1
    primary = np.asarray(unit_direction_or(real, (0.0, 0.0, 1.0)), dtype=float)
    secondary = np.asarray(unit_direction_or(imag, (1.0, 0.0, 0.0)), dtype=float)
    return rotation_handedness(primary, secondary, q_direction)


def _moment_direction_label(
    unit_vec: np.ndarray,
    structure: Structure | None,
    *,
    signed: bool,
) -> str:
    if structure is not None and structure.lattice_vectors:
        for axis in ("a", "b", "c"):
            try:
                axis_vec = crystal_axis_direction(structure.lattice_vectors, axis)
            except MagneticStructureError:
                continue
            if np.allclose(unit_vec, axis_vec, atol=1e-6, rtol=0.0):
                return f"+{axis}" if signed else axis
            if np.allclose(unit_vec, -axis_vec, atol=1e-6, rtol=0.0):
                return f"−{axis}" if signed else axis
    else:
        for axis, basis in (
            ("x", (1.0, 0.0, 0.0)),
            ("y", (0.0, 1.0, 0.0)),
            ("z", (0.0, 0.0, 1.0)),
        ):
            basis_arr = np.asarray(basis, dtype=float)
            if np.allclose(unit_vec, basis_arr, atol=1e-6, rtol=0.0):
                return f"+{axis}" if signed else axis
            if np.allclose(unit_vec, -basis_arr, atol=1e-6, rtol=0.0):
                return f"−{axis}" if signed else axis
    coords = ", ".join(_compact_moment_value(value) for value in unit_vec)
    return f"({coords})"


def _format_fourier_vector(coefficient: object) -> str:
    real_values = getattr(coefficient, "real", (0.0, 0.0, 0.0))
    imag_values = getattr(coefficient, "imaginary", (0.0, 0.0, 0.0))
    real = ", ".join(_compact_moment_value(value) for value in real_values)
    if any(abs(float(value)) > 1e-12 for value in imag_values):
        imag = ", ".join(_compact_moment_value(value) for value in imag_values)
        return f"Re [{real}], Im [{imag}] μB"
    return f"[{real}] μB"


def _compact_moment_value(value: float) -> str:
    scalar = float(value)
    if abs(scalar) < 5e-13:
        scalar = 0.0
    return f"{scalar:.3g}"


def _format_moment_magnitude(value: float) -> str:
    return f"{_compact_moment_value(value)} μB"
