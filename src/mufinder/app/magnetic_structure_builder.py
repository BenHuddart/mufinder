"""Magnetic Structure Builder editor panel and 3D spin preview."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from PySide6.QtCore import QEvent, QItemSelection, QItemSelectionModel, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mufinder.app import workflow_table_utils
from mufinder.app.atomic_structure_viewer import AtomicStructureViewer
from mufinder.app.eliding_label import ElidingLabel
from mufinder.app.magnetic_component_dialogs import (
    MagneticComponentDialog,
    MagneticComponentTable,
    QBasisDialog,
    component_kind_label,
    component_moment_label,
    component_moment_tooltip,
    component_q_label,
    inline_group,
    q_vector_text,
    selector_label,
    selector_tooltip,
)
from mufinder.app.magnetic_texture_dialog import MagneticTextureDialog
from mufinder.app.structure_render_guard import ViewerStructureCheck
from mufinder.app.theme import (
    current_palette,
    form_spacing,
    scaled_to_text,
    style_hint_text,
    use_square_top_table_corners,
)
from mufinder.domain.models import Structure
from mufinder.domain.text import grid_text, plural
from mufinder.science.magnetic_fields import classify_magnetic_model
from mufinder.science.magnetic_structure import (
    MagneticComponent,
    MagneticStructureError,
    MagneticStructureModel,
    allocate_q_basis_row,
    allocate_texture_q_basis_rows,
    atom_phases_for_selection,
    component_propagation_coeff,
    component_propagation_rlu,
    duplicate_magnetic_components,
    enabled_magnetic_components,
    is_texture_component,
    magnetic_model_for_host,
    moments_in_supercell,
    q_basis_slots,
    set_magnetic_components_enabled,
    snap_model_wavevectors,
    tiled_supercell_structure,
)
from mufinder.services.project_document import active_host_structure
from mufinder.services.project_service import ProjectDocument


class MagneticStructureBuilderPanel(QWidget):
    """Reusable editor panel and 3D spin viewer for a :class:`MagneticStructureModel`."""

    model_changed = Signal()

    _COMPONENT_ID_ROLE = int(Qt.ItemDataRole.UserRole) + 1
    _COMPONENT_HEADERS = ("Enabled", "Component", "Type", "Apply to", "q", "Moment")
    _ENABLED_COLUMN = 0
    _LABEL_COLUMN = 1
    _TYPE_COLUMN = 2
    _APPLY_TO_COLUMN = 3
    _Q_COLUMN = 4
    _MOMENT_COLUMN = 5

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._document: ProjectDocument | None = None
        self._host_structure: Structure | None = None
        self._model = MagneticStructureModel()
        self._updating = False
        self._preview_atom_indices = np.empty((0,), dtype=int)

        # Controls are created in top-to-bottom, left-to-right screen order for natural Tab flow.
        self._add_component_button = QPushButton("Add component…")
        self._add_component_button.setToolTip(
            "Add a collinear, spin-density-wave, helical, cycloidal or conical component."
        )
        self._add_component_button.clicked.connect(self._add_component)

        self._add_texture_button = QPushButton("Add texture…")
        self._add_texture_button.setToolTip(
            "Add a multi-q spin texture such as a skyrmion lattice."
        )
        self._add_texture_button.clicked.connect(self._add_texture)

        self._edit_button = QPushButton("Edit…")
        self._edit_button.setToolTip("Edit the selected component.")
        self._edit_button.clicked.connect(self._edit_selected_component)

        self._duplicate_button = QPushButton("Duplicate")
        self._duplicate_button.setToolTip(
            "Add a copy of each selected component below its original."
        )
        self._duplicate_button.clicked.connect(self._duplicate_selected_components)

        self._remove_button = QPushButton("Remove")
        self._remove_button.setToolTip("Remove the selected components.")
        self._remove_button.clicked.connect(self._remove_selected_components)

        self._preview_status = QLabel("Preview: -")
        self._classification = QLabel("Structure type: -")

        self._component_table = MagneticComponentTable(
            0,
            len(self._COMPONENT_HEADERS),
            delete_callback=self._remove_selected_components,
        )
        self._component_table.setAccessibleName("Magnetic components")
        self._component_table.setHorizontalHeaderLabels(list(self._COMPONENT_HEADERS))
        self._component_table.verticalHeader().setVisible(False)
        self._component_table.setMinimumHeight(scaled_to_text(72))
        self._component_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._component_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._component_table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self._component_table.itemSelectionChanged.connect(self._on_component_selection_changed)
        self._component_table.itemChanged.connect(self._on_component_item_changed)
        self._component_table.cellDoubleClicked.connect(self._on_component_cell_double_clicked)
        self._component_table.viewport().installEventFilter(self)
        self._configure_component_table_columns()
        use_square_top_table_corners(self._component_table)

        self._preview_filter_strip = QWidget()
        self._preview_filter_hint = ElidingLabel("")
        self._preview_filter_hint.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        style_hint_text(self._preview_filter_hint)
        self._show_all_preview_button = QPushButton("Show all")
        self._show_all_preview_button.setAccessibleName("Show all components in preview")
        self._show_all_preview_button.setToolTip(
            "Clear component selection and preview the full magnetic structure."
        )
        self._show_all_preview_button.clicked.connect(self._clear_component_selection)
        self._preview_filter_strip.setVisible(False)

        self._q_basis_strip = QWidget()
        self._q_basis_label = ElidingLabel("")
        self._q_basis_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        self._edit_q_basis_button = QPushButton("Edit q basis…")
        self._edit_q_basis_button.setToolTip("Edit the model's propagation-vector basis rows.")
        self._edit_q_basis_button.clicked.connect(self._edit_q_basis)
        self._q_basis_strip.setVisible(False)

        self._viewer = AtomicStructureViewer()
        # What the viewer was last given: the host, and the cells it was tiled over.
        self._viewer_check = ViewerStructureCheck()
        self._viewer_repeats: tuple[int, int, int] | None = None
        self._viewer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._repeat_a = self._repeat_spinbox("a")
        self._repeat_b = self._repeat_spinbox("b")
        self._repeat_c = self._repeat_spinbox("c")
        for spinbox in (self._repeat_a, self._repeat_b, self._repeat_c):
            spinbox.valueChanged.connect(lambda *_: self._refresh_preview())
        self._viewer.add_control_widget(
            inline_group(
                (
                    QLabel("Preview cells (a × b × c)"),
                    self._repeat_a,
                    QLabel("×"),
                    self._repeat_b,
                    QLabel("×"),
                    self._repeat_c,
                )
            )
        )

        self._splitter = QSplitter(Qt.Orientation.Vertical)
        self._build_layout()
        self._sync_enabled_state()

    def viewer(self) -> AtomicStructureViewer:
        """Return the embedded 3D spin viewer so an enclosing dialog can shut it down."""

        return self._viewer

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API naming.
        if (
            watched is self._component_table.viewport()
            and event.type() == QEvent.Type.MouseButtonPress
            and event.button() == Qt.MouseButton.LeftButton
            and not self._component_table.indexAt(event.position().toPoint()).isValid()
        ):
            self._clear_component_selection()
        return super().eventFilter(watched, event)

    def _clear_component_selection(self) -> None:
        self._component_table.clearSelection()
        self._component_table.setCurrentItem(None)

    def _build_layout(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(form_spacing())

        action_row = QHBoxLayout()
        action_row.setSpacing(form_spacing())
        action_row.addWidget(self._add_component_button)
        action_row.addWidget(self._add_texture_button)
        action_row.addWidget(self._edit_button)
        action_row.addWidget(self._duplicate_button)
        action_row.addWidget(self._remove_button)
        action_row.addStretch(1)
        layout.addLayout(action_row)

        info_panel = QWidget()
        info_layout = QVBoxLayout(info_panel)
        info_layout.setContentsMargins(0, 0, 0, 0)
        info_layout.setSpacing(form_spacing())

        status_row = QHBoxLayout()
        status_row.setSpacing(form_spacing())
        status_row.addWidget(self._preview_status, 1)
        status_row.addWidget(self._classification)
        info_layout.addLayout(status_row)

        info_layout.addWidget(self._component_table, 1)

        filter_layout = QHBoxLayout(self._preview_filter_strip)
        filter_layout.setContentsMargins(0, 0, 0, 0)
        filter_layout.setSpacing(form_spacing())
        filter_layout.addWidget(self._preview_filter_hint, 1)
        filter_layout.addWidget(self._show_all_preview_button)
        info_layout.addWidget(self._preview_filter_strip)

        strip_layout = QHBoxLayout(self._q_basis_strip)
        strip_layout.setContentsMargins(0, 0, 0, 0)
        strip_layout.setSpacing(form_spacing())
        strip_layout.addWidget(self._q_basis_label, 1)
        strip_layout.addWidget(self._edit_q_basis_button)
        info_layout.addWidget(self._q_basis_strip)

        self._splitter.addWidget(info_panel)
        self._splitter.addWidget(self._viewer)
        self._splitter.setChildrenCollapsible(False)
        self._splitter.setStretchFactor(0, 2)
        self._splitter.setStretchFactor(1, 5)
        self._splitter.setSizes([165, 390])
        layout.addWidget(self._splitter, 1)

    def set_document(self, document: ProjectDocument | None) -> None:
        self._document = document
        self._host_structure = None if document is None else active_host_structure(document)
        self._preview_atom_indices = np.empty((0,), dtype=int)
        self._model = magnetic_model_for_host(
            None if document is None else document.project.magnetic_structure,
            self._host_structure,
        )
        self._populate_components()
        self._sync_enabled_state()
        self._refresh_preview()

    def set_context(
        self,
        host_structure: Structure | None,
        model: MagneticStructureModel | None,
        *,
        selected_indices: tuple[int, ...] = (),
    ) -> None:
        self._document = None
        self._host_structure = host_structure
        self._preview_atom_indices = np.empty((0,), dtype=int)
        self._model = model if model is not None else MagneticStructureModel()
        self._populate_components()
        self._sync_enabled_state()
        self._refresh_preview()
        # Also clears atoms selected for the last model, which the kept view leaves selected.
        wanted = {int(value) for value in selected_indices}
        self._viewer.select_atoms(
            [
                index
                for index, base_index in enumerate(self._preview_atom_indices)
                if int(base_index) in wanted
            ]
        )

    def model(self) -> MagneticStructureModel:
        return self._model

    def snap_wavevectors(
        self, *, refresh: bool = True
    ) -> tuple[MagneticStructureModel, tuple[str, ...]]:
        """Snap near-rational wavevectors on the current model.

        Pass ``refresh=False`` when the enclosing dialog is closing immediately
        to avoid rebuilding tables and re-rendering the 3D viewer right before
        shutdown.
        """

        snapped_model, notes = snap_model_wavevectors(self._model)
        if notes or snapped_model != self._model:
            if refresh:
                self._set_model(snapped_model, emit=False)
            else:
                self._model = snapped_model
        return snapped_model, notes

    @staticmethod
    def _repeat_spinbox(axis: str) -> QSpinBox:
        spinbox = QSpinBox()
        spinbox.setAccessibleName(f"Preview cells along {axis}")
        spinbox.setRange(1, 12)
        spinbox.setValue(1)
        spinbox.setKeyboardTracking(False)
        return spinbox

    def _sync_enabled_state(self) -> None:
        has_host = self._host_structure is not None
        self._add_component_button.setEnabled(has_host)
        self._add_texture_button.setEnabled(has_host)
        selected_ids = self._selected_component_ids() if has_host else ()
        self._edit_button.setEnabled(has_host and len(selected_ids) == 1)
        self._duplicate_button.setEnabled(has_host and bool(selected_ids))
        self._remove_button.setEnabled(has_host and bool(selected_ids))
        self._component_table.setEnabled(has_host)
        self._edit_q_basis_button.setEnabled(has_host)

    def _configure_component_table_columns(self) -> None:
        header = self._component_table.horizontalHeader()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(self._ENABLED_COLUMN, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(self._TYPE_COLUMN, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(self._Q_COLUMN, QHeaderView.ResizeMode.ResizeToContents)
        workflow_table_utils.distribute_spare_column_width(
            self._component_table,
            {
                self._LABEL_COLUMN: 2,
                self._APPLY_TO_COLUMN: 1,
                self._MOMENT_COLUMN: 2,
            },
        )

    def _populate_components(self) -> None:
        self._updating = True
        self._component_table.setRowCount(0)
        for component in self._model.components:
            row = self._component_table.rowCount()
            self._component_table.insertRow(row)
            enabled_item = QTableWidgetItem()
            enabled_item.setData(self._COMPONENT_ID_ROLE, component.component_id)
            enabled_item.setFlags(
                Qt.ItemFlag.ItemIsUserCheckable
                | Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
            )
            self._component_table.setItem(row, self._ENABLED_COLUMN, enabled_item)
            self._set_item(
                row,
                self._LABEL_COLUMN,
                component.label,
                component.component_id,
                editable=True,
                tooltip=f"{component.label} (double-click to rename).",
            )
            self._set_item(row, self._TYPE_COLUMN, component_kind_label(component))
            self._set_item(
                row,
                self._APPLY_TO_COLUMN,
                selector_label(component.selector, self._host_structure, compact=True),
                tooltip=selector_tooltip(component.selector, self._host_structure),
            )
            q_text = component_q_label(self._model, component)
            self._set_item(row, self._Q_COLUMN, q_text, tooltip=q_text)
            self._set_item(
                row,
                self._MOMENT_COLUMN,
                component_moment_label(component, self._host_structure, self._model),
                tooltip=component_moment_tooltip(component, self._host_structure, self._model),
            )
            self._style_component_row(row, component.enabled)
        self._component_table.resizeRowsToContents()
        self._refresh_q_basis_strip()
        self._update_preview_filter_hint()
        self._updating = False

    def _refresh_q_basis_strip(self) -> None:
        """Show a single-line summary of active q-basis rows, hidden when all components have q = 0."""

        active_slots = [slot for slot in q_basis_slots(self._model) if slot.in_use]
        if not active_slots:
            self._q_basis_strip.setVisible(False)
            self._q_basis_label.setText("")
            self._q_basis_label.setToolTip("")
            return

        selected = set(self._selected_component_ids())
        components_by_id = {
            component.component_id: component for component in self._model.components
        }
        summary_parts: list[str] = []
        tooltip_lines: list[str] = []
        for slot in active_slots:
            vector = q_vector_text(slot.q_rlu)
            summary_parts.append(f"{slot.label} = ({vector})")
            users: list[str] = []
            for component_id in slot.component_ids:
                component = components_by_id.get(component_id)
                if component is None:
                    continue
                suffixes: list[str] = []
                if component_id in selected:
                    suffixes.append("selected")
                if not component.enabled:
                    suffixes.append("disabled")
                suffix = f" ({', '.join(suffixes)})" if suffixes else ""
                users.append(f"{component.label}{suffix}")
            user_text = ", ".join(users)
            tooltip_lines.append(
                f"{slot.label} = ({vector}): {user_text}"
                if user_text
                else f"{slot.label} = ({vector})"
            )

        self._q_basis_label.setText("Propagation vectors: " + "; ".join(summary_parts))
        self._q_basis_label.setToolTip("\n".join(tooltip_lines))
        self._q_basis_strip.setVisible(True)

    def _update_preview_filter_hint(self) -> None:
        selected_ids = self._selected_component_ids()
        filtered = (
            self._host_structure is not None and bool(self._model.components) and bool(selected_ids)
        )
        if filtered:
            self._preview_filter_hint.setText(
                f"Previewing {plural(len(selected_ids), 'selected component')}"
            )
            self._preview_filter_strip.setVisible(True)
        else:
            self._preview_filter_hint.setText("")
            self._preview_filter_strip.setVisible(False)

    def _edit_q_basis(self) -> None:
        if self._host_structure is None:
            return
        dialog = QBasisDialog(self._model, parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        updated = dialog.model()
        if updated != self._model:
            self._set_model(updated, selected_ids=self._selected_component_ids())

    def _style_component_row(self, row: int, enabled: bool) -> None:
        """Show the row's enabled state on its checkbox and mute a disabled row's text."""

        enabled_item = self._component_table.item(row, self._ENABLED_COLUMN)
        if enabled_item is not None:
            enabled_item.setCheckState(
                Qt.CheckState.Checked if enabled else Qt.CheckState.Unchecked
            )
            enabled_item.setToolTip(
                "Included in the magnetic structure."
                if enabled
                else "Disabled: excluded from the preview, moments and fields."
            )
        muted = QColor(current_palette().text_muted)
        for column in range(self._LABEL_COLUMN, self._component_table.columnCount()):
            item = self._component_table.item(row, column)
            if item is None:
                continue
            if enabled:
                item.setData(Qt.ItemDataRole.ForegroundRole, None)
            else:
                item.setForeground(muted)

    def _set_item(
        self,
        row: int,
        column: int,
        text: str,
        component_id: str | None = None,
        *,
        editable: bool = False,
        tooltip: str | None = None,
    ) -> None:
        item = QTableWidgetItem(text)
        if component_id is not None:
            item.setData(self._COMPONENT_ID_ROLE, component_id)
        if not editable:
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        if tooltip is not None:
            item.setToolTip(tooltip)
        self._component_table.setItem(row, column, item)

    def _on_component_cell_double_clicked(self, row: int, column: int) -> None:
        if column in (self._ENABLED_COLUMN, self._LABEL_COLUMN):
            return
        if not (0 <= row < self._component_table.rowCount()):
            return
        self._component_table.selectRow(row)
        self._edit_selected_component()

    def _on_component_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating or item.column() not in (self._ENABLED_COLUMN, self._LABEL_COLUMN):
            return
        component_id = item.data(self._COMPONENT_ID_ROLE)
        if not isinstance(component_id, str):
            return
        if item.column() == self._ENABLED_COLUMN:
            self._set_component_enabled(
                item.row(), component_id, item.checkState() == Qt.CheckState.Checked
            )
            return
        label = item.text().strip()
        existing = next(
            (
                component
                for component in self._model.components
                if component.component_id == component_id
            ),
            None,
        )
        if existing is None:
            return
        if not label:
            self._updating = True
            item.setText(existing.label)
            self._updating = False
            return
        if label == existing.label:
            return
        components = tuple(
            replace(component, label=label) if component.component_id == component_id else component
            for component in self._model.components
        )
        self._model = replace(self._model, components=components)
        self._updating = True
        item.setToolTip(f"{label} (double-click to rename).")
        self._updating = False
        self._refresh_q_basis_strip()
        self._refresh_preview()
        self._sync_enabled_state()
        self.model_changed.emit()

    def _set_component_enabled(self, row: int, component_id: str, enabled: bool) -> None:
        # Restyle the row in place: rebuilding the table from inside its own itemChanged signal is unsafe.
        self._model = set_magnetic_components_enabled(self._model, (component_id,), enabled)
        self._updating = True
        self._style_component_row(row, enabled)
        self._updating = False
        self._refresh_q_basis_strip()
        self._refresh_preview()
        self._sync_enabled_state()
        self.model_changed.emit()

    def _on_component_selection_changed(self) -> None:
        self._refresh_q_basis_strip()
        self._update_preview_filter_hint()
        self._refresh_preview()
        self._sync_enabled_state()

    def _add_component(self) -> None:
        if self._host_structure is None:
            return
        dialog = MagneticComponentDialog(
            self._host_structure,
            selected_indices=self._selected_base_atom_indices(),
            model=self._model,
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._append_dialog_component(dialog)

    def _append_dialog_component(self, dialog: MagneticComponentDialog) -> None:
        resolved = self._dialog_q_coefficients(dialog)
        if resolved is None:
            return
        q_basis, q_coeff = resolved
        try:
            component = dialog.component(q_coeff)
        except (MagneticStructureError, ValueError) as exc:
            QMessageBox.warning(self, "Invalid magnetic component", str(exc))
            return
        self._add_to_model(component, q_basis)

    def _add_to_model(
        self, component: MagneticComponent, q_basis: tuple[tuple[float, float, float], ...]
    ) -> None:
        # The new component has taken the selected atoms: the next one starts without them.
        self._viewer.select_atoms([])
        self._set_model(
            replace(
                self._model, q_basis_rlu=q_basis, components=(*self._model.components, component)
            )
        )

    def _dialog_q_coefficients(
        self,
        dialog: MagneticComponentDialog,
        *,
        ignored_component_ids: set[str] | None = None,
    ) -> tuple[tuple[tuple[float, float, float], ...], tuple[float, float, float]] | None:
        """Return the q basis and q coefficients for a dialog's q, warning when no basis row is free."""

        coeff = dialog.q_basis_coefficients()
        if coeff is not None:
            return tuple(self._model.q_basis_rlu), coeff
        q_basis, q_coeff = self._q_basis_for(
            dialog.q_vector(), ignored_component_ids=ignored_component_ids
        )
        if q_coeff is None:
            QMessageBox.warning(
                self,
                "No q-basis slot available",
                "This builder can store up to three independent propagation-vector basis directions.",
            )
            return None
        return q_basis, q_coeff

    def _add_texture(self) -> None:
        if self._host_structure is None:
            return
        dialog = MagneticTextureDialog(
            self._host_structure,
            selected_indices=self._selected_base_atom_indices(),
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        q_basis, transform = self._q_basis_for_texture(dialog.q_basis_vectors())
        if transform is None:
            QMessageBox.warning(
                self,
                "No q-basis slot available",
                "This texture needs more independent propagation-vector basis directions than are available.",
            )
            return
        component = dialog.component(transform, q_basis)
        self._add_to_model(component, q_basis)

    def _edit_selected_component(self) -> None:
        if self._host_structure is None:
            return
        selected_ids = self._selected_component_ids()
        if len(selected_ids) != 1:
            return
        component_id = selected_ids[0]
        component = next(
            (
                candidate
                for candidate in self._model.components
                if candidate.component_id == component_id
            ),
            None,
        )
        if component is None:
            return
        if is_texture_component(component):
            self._edit_selected_texture_component(component)
            return
        dialog = MagneticComponentDialog(
            self._host_structure,
            selected_indices=self._selected_base_atom_indices(),
            component=component,
            q_vector=component_propagation_rlu(self._model, component),
            model=self._model,
            q_coeff=component_propagation_coeff(component),
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        resolved = self._dialog_q_coefficients(dialog, ignored_component_ids={component_id})
        if resolved is None:
            return
        q_basis, q_coeff = resolved
        updated = replace(dialog.component(q_coeff), enabled=component.enabled)
        components = tuple(
            updated if candidate.component_id == component_id else candidate
            for candidate in self._model.components
        )
        self._set_model(replace(self._model, q_basis_rlu=q_basis, components=components))

    def _edit_selected_texture_component(self, component: MagneticComponent) -> None:
        if self._host_structure is None:
            return
        dialog = MagneticTextureDialog(
            self._host_structure,
            selected_indices=self._selected_base_atom_indices(),
            component=component,
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        q_basis, transform = self._q_basis_for_texture(
            dialog.q_basis_vectors(),
            ignored_component_ids={component.component_id},
        )
        if transform is None:
            QMessageBox.warning(
                self,
                "No q-basis slot available",
                "This texture needs more independent propagation-vector basis directions than are available.",
            )
            return
        updated = _with_kept_atom_phases(
            self._host_structure,
            replace(dialog.component(transform, q_basis), enabled=component.enabled),
            component,
        )
        components = tuple(
            updated if candidate.component_id == component.component_id else candidate
            for candidate in self._model.components
        )
        self._set_model(replace(self._model, q_basis_rlu=q_basis, components=components))

    def _q_basis_for(
        self,
        q_vector: tuple[float, float, float],
        *,
        ignored_component_ids: set[str] | None = None,
    ) -> tuple[tuple[tuple[float, float, float], ...], tuple[float, float, float] | None]:
        return allocate_q_basis_row(
            self._model, q_vector, ignored_component_ids=ignored_component_ids
        )

    def _q_basis_for_texture(
        self,
        q_vectors: Sequence[Sequence[float]],
        *,
        ignored_component_ids: set[str] | None = None,
    ) -> tuple[
        tuple[tuple[float, float, float], ...], tuple[tuple[float, float, float], ...] | None
    ]:
        return allocate_texture_q_basis_rows(
            self._model, q_vectors, ignored_component_ids=ignored_component_ids
        )

    def _remove_selected_components(self) -> None:
        selected_ids = self._selected_component_ids()
        if not selected_ids:
            return
        if not workflow_table_utils.confirm_row_removal(
            self, len(selected_ids), noun=("component", "components")
        ):
            return
        components = tuple(
            component
            for component in self._model.components
            if component.component_id not in selected_ids
        )
        self._set_model(replace(self._model, components=components))

    def _duplicate_selected_components(self) -> None:
        selected_ids = self._selected_component_ids()
        if not selected_ids:
            return
        model, copy_ids = duplicate_magnetic_components(self._model, selected_ids)
        self._set_model(model, selected_ids=copy_ids)

    def _selected_component_rows(self) -> tuple[int, ...]:
        return tuple(
            sorted(index.row() for index in self._component_table.selectionModel().selectedRows())
        )

    def _selected_component_ids(self) -> tuple[str, ...]:
        ids: list[str] = []
        for row in self._selected_component_rows():
            item = self._component_table.item(row, self._LABEL_COLUMN)
            if item is None:
                continue
            component_id = item.data(self._COMPONENT_ID_ROLE)
            if isinstance(component_id, str):
                ids.append(component_id)
        return tuple(ids)

    def _select_components(self, component_ids: Sequence[str]) -> None:
        wanted = set(component_ids)
        table = self._component_table
        selection = QItemSelection()
        for row in range(table.rowCount()):
            item = table.item(row, self._LABEL_COLUMN)
            if item is not None and item.data(self._COMPONENT_ID_ROLE) in wanted:
                selection.select(
                    table.model().index(row, 0), table.model().index(row, table.columnCount() - 1)
                )
        table.selectionModel().select(selection, QItemSelectionModel.SelectionFlag.ClearAndSelect)

    def _set_model(
        self,
        model: MagneticStructureModel,
        *,
        selected_ids: Sequence[str] = (),
        emit: bool = True,
    ) -> None:
        self._model = model
        self._populate_components()
        if selected_ids:
            self._updating = True
            self._select_components(selected_ids)
            self._updating = False
            self._refresh_q_basis_strip()
            self._update_preview_filter_hint()
        self._sync_enabled_state()
        self._refresh_preview()
        if emit:
            self.model_changed.emit()

    def _supercell_repeats(self) -> tuple[int, int, int]:
        return (
            int(self._repeat_a.value()),
            int(self._repeat_b.value()),
            int(self._repeat_c.value()),
        )

    def _selected_base_atom_indices(self) -> tuple[int, ...]:
        selected: list[int] = []
        for preview_index in self._viewer.selected_atom_indices():
            if 0 <= int(preview_index) < len(self._preview_atom_indices):
                selected.append(int(self._preview_atom_indices[int(preview_index)]))
        return tuple(sorted(set(selected)))

    def _refresh_preview(self) -> None:
        if self._updating or self._host_structure is None:
            if self._host_structure is None:
                self._preview_atom_indices = np.empty((0,), dtype=int)
                self._viewer.set_structure(None)
                self._viewer_check.forget()
            return
        # One viewer render for the supercell and its moment arrows.
        with self._viewer.batch_update():
            self._show_preview_structure()

    def _load_preview_structure(
        self, preview_structure: Structure, repeats: tuple[int, int, int]
    ) -> None:
        """Give the viewer the tiled host only when it changed, keeping what it can of the view."""

        change = self._viewer_check.change(self._host_structure)
        if change.geometry:
            self._viewer.set_structure(preview_structure)
        elif repeats != self._viewer_repeats:
            self._viewer.set_structure_preserving_angle(preview_structure)
        elif not (change.unchanged or change.spins_only):
            # The host's own spins are not drawn here: the model's moments replace them.
            self._viewer.set_structure_preserving_view(preview_structure)
        self._viewer_check.remember(self._host_structure)
        self._viewer_repeats = repeats

    def _show_preview_structure(self) -> None:
        component_ids = self._selected_component_ids() or None
        try:
            repeats = self._supercell_repeats()
            preview_structure, preview_atom_indices = tiled_supercell_structure(
                self._host_structure, repeats
            )
            self._preview_atom_indices = preview_atom_indices
            self._load_preview_structure(preview_structure, repeats)
            if not self._model.components:
                self._viewer.set_moment_vectors(None)
                self._preview_status.setText("Preview: empty magnetic structure")
                self._classification.setText("Structure type: -")
                return
            enabled_ids = {
                component.component_id for component in enabled_magnetic_components(self._model)
            }
            if not enabled_ids:
                self._viewer.set_moment_vectors(None)
                self._preview_status.setText("Preview: every component is disabled")
                self._classification.setText("Structure type: -")
                return
            if component_ids is not None and enabled_ids.isdisjoint(component_ids):
                self._viewer.set_moment_vectors(None)
                self._preview_status.setText("Preview: the selected components are disabled")
            else:
                _positions, moments, _atom_indices = moments_in_supercell(
                    self._host_structure,
                    self._model,
                    repeats,
                    component_ids=component_ids,
                )
                self._viewer.set_moment_vectors(moments)
                mode = (
                    "selected components"
                    if component_ids is not None
                    else "full magnetic structure"
                )
                self._preview_status.setText(f"Preview: {mode} ({grid_text(repeats)})")
            classification = classify_magnetic_model(self._host_structure, self._model)
            self._classification.setText(f"Structure type: {classification.replace('_', ' ')}")
        except ValueError as exc:
            self._viewer.set_moment_vectors(None)
            self._preview_status.setText(f"Preview unavailable: {exc}")
            self._classification.setText("Structure type: -")


def _with_kept_atom_phases(
    structure: Structure, updated: MagneticComponent, original: MagneticComponent
) -> MagneticComponent:
    """Return ``updated`` with ``original``'s atom phases on the atoms it still selects."""

    if not original.atom_phase_turns:
        return updated
    return replace(
        updated,
        atom_phase_turns=atom_phases_for_selection(
            structure, original.atom_phase_turns, updated.selector
        ),
    )
