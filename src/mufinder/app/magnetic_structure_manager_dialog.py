"""Magnetic Structure Manager dialog: create, name, preview and manage saved magnetic structures."""

from __future__ import annotations

from uuid import UUID

from PySide6.QtCore import QMargins, QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QKeyEvent, QShowEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mufinder.app import workflow_table_utils
from mufinder.app.magnetic_structure_builder import MagneticStructureBuilderPanel
from mufinder.app.screen_utils import clamped_size
from mufinder.app.theme import (
    SPACING,
    form_spacing,
    magnetic_structure_builder_stylesheet,
    page_margins,
    scaled_to_text,
    style_section_subtitle,
    style_section_title,
)
from mufinder.app.viewer_dialog import StructureViewerDialog
from mufinder.app.workflow_table_utils import (
    apply_padded_table_rows,
    bind_delete_shortcuts,
    create_workflow_table,
)
from mufinder.app.wrapping_layout import WrappingRowLayout
from mufinder.domain.models import SavedMagneticStructure, Structure
from mufinder.domain.text import plural
from mufinder.science.magnetic_fields import classify_magnetic_model
from mufinder.science.magnetic_structure import (
    MagneticStructureError,
    MagneticStructureModel,
    enabled_magnetic_components,
    magnetic_model_from_host_spins,
    snap_model_wavevectors,
)
from mufinder.services.magnetic_field_rows import (
    MagneticFieldRowStatus,
    magnetic_field_row_status,
)
from mufinder.services.magnetic_structures import (
    build_magnetic_structure_from_host_spins,
    canonical_magnetic_structure_model,
    create_magnetic_structure,
    delete_magnetic_structure,
    duplicate_magnetic_structure,
    list_magnetic_structures,
    magnetic_structure_model,
    rename_magnetic_structure,
    rows_using_magnetic_structure,
    unique_magnetic_structure_name,
    update_magnetic_structure,
)
from mufinder.services.project_document import ProjectDocument, active_host_structure
from mufinder.services.project_service import host_entry


def _structure_order_label(host_structure: Structure | None, model: MagneticStructureModel) -> str:
    """Return ``commensurate``, ``incommensurate``, or ``empty`` for a magnetic structure."""

    if not model.components or not enabled_magnetic_components(model):
        return "empty"
    if host_structure is None:
        return "empty"
    try:
        return classify_magnetic_model(host_structure, model)
    except (MagneticStructureError, ValueError):
        return "empty"


def _snap_status_suffix(notes: tuple[str, ...]) -> str:
    if not notes:
        return ""
    noun = "wavevector" if len(notes) == 1 else "wavevectors"
    return f"; snapped near-rational {noun}: {'; '.join(notes)}"


class MagneticStructureManagerDialog(StructureViewerDialog):
    """Manage saved project magnetic structures for one host crystal."""

    _ID_COLUMN = 0
    _NAME_COLUMN = 1
    _ORDER_COLUMN = 2
    _COMPONENTS_COLUMN = 3
    _USAGE_COLUMN = 4

    def __init__(
        self,
        *,
        document: ProjectDocument,
        source_structure: Structure | None = None,
        initial_structure_id: UUID | None = None,
        select_mode: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Magnetic structure manager")
        self.resize(clamped_size(self, 1220, 780))
        self.setMinimumSize(960, 620)

        self._document = document
        self._host_structure = (
            source_structure if source_structure is not None else active_host_structure(document)
        )
        self._host_has_moments = self._check_host_has_moments()
        self._select_mode = bool(select_mode)
        self._selected_magnetic_structure_id: UUID | None = None
        self._current_asset_id: UUID | None = None
        self._updating_table = False
        self._closing = False
        self._discard_confirmed = False
        self._draft_name = ""
        self._draft_model_payload = canonical_magnetic_structure_model(MagneticStructureModel())

        self._title = QLabel("Magnetic structure manager")
        style_section_title(self._title)
        if self._host_structure is not None:
            host = host_entry(document, self._host_structure.id)
            host_label = host.label if host is not None else self._host_structure.label
            subtitle_text = f"Magnetic structures for {host_label}"
        else:
            subtitle_text = "Load a host structure to manage magnetic structures"
        self._subtitle = QLabel(subtitle_text)
        self._subtitle.setTextFormat(Qt.TextFormat.PlainText)
        style_section_subtitle(self._subtitle)
        self._subtitle.setWordWrap(True)

        # Left pane controls (created in screen order for natural Tab traversal).
        self._asset_table = create_workflow_table(
            ("Id", "Name", "Order", "Components", "Usage"),
            selection_mode=QAbstractItemView.SelectionMode.SingleSelection,
            stretch_last_section=False,
            accessible_name="Saved magnetic structures",
        )
        apply_padded_table_rows(self._asset_table)
        self._asset_table.setColumnHidden(self._ID_COLUMN, True)
        self._asset_table.itemSelectionChanged.connect(self._on_asset_selection_changed)
        self._configure_asset_table_columns()
        self._delete_shortcuts = bind_delete_shortcuts(
            self._asset_table,
            self._delete_from_keyboard,
            action="deleting the selected magnetic structure",
        )

        self._new_button = QPushButton("New")
        self._duplicate_button = QPushButton("Duplicate")
        self._delete_button = QPushButton("Delete")
        self._from_host_button = QPushButton("From host spins")

        # Right pane controls.
        self._name_edit = QLineEdit()
        self._name_edit.setPlaceholderText("Magnetic structure name")
        self._name_edit.setAccessibleName("Magnetic structure name")
        self._name_edit.textChanged.connect(self._refresh_action_state)
        self._save_button = QPushButton("Save")
        self._save_as_button = QPushButton("Save as")

        self._builder = MagneticStructureBuilderPanel()
        self._viewer = self.hold_viewer(self._builder.viewer())
        self._builder.model_changed.connect(self._on_builder_model_changed)

        # Bottom row controls.
        self._status_label = QLabel("")
        self._status_label.setTextFormat(Qt.TextFormat.PlainText)
        self._status_label.setWordWrap(True)
        self._use_button = QPushButton("Use selected")
        self._close_button = QPushButton("Close")

        self._new_button.clicked.connect(self._new_asset)
        self._duplicate_button.clicked.connect(self._duplicate_current)
        self._from_host_button.clicked.connect(self._create_from_host_spins)
        self._delete_button.clicked.connect(self._delete_current)
        self._save_button.clicked.connect(self._save_current)
        self._save_as_button.clicked.connect(self._save_as_asset)
        self._use_button.clicked.connect(self._use_selected)
        self._close_button.clicked.connect(self.reject)
        self._use_button.setVisible(self._select_mode)

        self.setStyleSheet(magnetic_structure_builder_stylesheet())
        self._build_layout()
        # Keep autoDefault off so focusing New or Delete never steals Enter's default button.
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)

        self._open_initial_asset(initial_structure_id)

    def selected_magnetic_structure_id(self) -> UUID | None:
        """Return the saved magnetic structure chosen in select mode."""

        return self._selected_magnetic_structure_id

    def current_structure_id(self) -> UUID | None:
        """Return the saved magnetic structure currently selected in the table."""

        return self._current_asset_id

    def model(self) -> MagneticStructureModel:
        """Return the magnetic structure model currently loaded in the editor."""

        return self._builder.model()

    def _configure_asset_table_columns(self) -> None:
        header = self._asset_table.horizontalHeader()
        header.setSectionResizeMode(self._ID_COLUMN, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(self._NAME_COLUMN, QHeaderView.ResizeMode.Interactive)
        self._asset_table.setColumnWidth(self._NAME_COLUMN, scaled_to_text(90))
        for column in (self._ORDER_COLUMN, self._COMPONENTS_COLUMN, self._USAGE_COLUMN):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        workflow_table_utils.distribute_spare_column_width(
            self._asset_table, {self._NAME_COLUMN: 1}
        )

    def _build_layout(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(page_margins())
        outer.setSpacing(form_spacing())
        outer.addWidget(self._title)
        outer.addWidget(self._subtitle)

        self._splitter = QSplitter(Qt.Orientation.Horizontal)

        library_panel = QWidget()
        library_layout = QVBoxLayout(library_panel)
        library_layout.setContentsMargins(QMargins(0, 0, SPACING.sm, 0))
        library_layout.setSpacing(form_spacing())
        library_title = QLabel("Saved magnetic structures")
        style_section_subtitle(library_title)
        library_layout.addWidget(library_title)
        library_layout.addWidget(self._asset_table, 1)
        list_actions = WrappingRowLayout(spacing=form_spacing())
        list_actions.addWidget(self._new_button)
        list_actions.addWidget(self._duplicate_button)
        list_actions.addWidget(self._delete_button)
        list_actions.addWidget(self._from_host_button)
        library_layout.addLayout(list_actions)
        library_panel.setMinimumWidth(scaled_to_text(270))
        self._library_panel = library_panel

        editor_panel = QWidget()
        editor_layout = QVBoxLayout(editor_panel)
        editor_layout.setContentsMargins(QMargins(SPACING.sm, 0, 0, 0))
        editor_layout.setSpacing(form_spacing())

        name_row = QHBoxLayout()
        name_row.setSpacing(form_spacing())
        name_label = QLabel("Name")
        name_label.setBuddy(self._name_edit)
        name_row.addWidget(name_label)
        name_row.addWidget(self._name_edit, 1)
        name_row.addWidget(self._save_button)
        name_row.addWidget(self._save_as_button)
        editor_layout.addLayout(name_row)
        editor_layout.addWidget(self._builder, 1)
        self._editor_panel = editor_panel

        self._splitter.addWidget(library_panel)
        self._splitter.addWidget(editor_panel)
        self._splitter.setChildrenCollapsible(False)
        self._splitter.setStretchFactor(0, 3)
        self._splitter.setStretchFactor(1, 7)
        self._splitter.setSizes([380, 820])
        outer.addWidget(self._splitter, 1)

        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(form_spacing())
        bottom_row.addWidget(self._status_label, 1)
        bottom_row.addWidget(self._use_button)
        bottom_row.addWidget(self._close_button)
        outer.addLayout(bottom_row)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt API naming.
        if event.key() not in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            super().keyPressEvent(event)
            return
        if event.isAutoRepeat():
            event.accept()
            return
        focused = self.focusWidget()
        if isinstance(focused, QPushButton) and focused.isEnabled():
            focused.click()
            event.accept()
            return
        for button in (
            self._use_button,
            self._save_button,
            self._save_as_button,
            self._close_button,
        ):
            if button.isDefault() and button.isVisible() and button.isEnabled():
                button.click()
                event.accept()
                return
        event.accept()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 - Qt API naming.
        super().showEvent(event)
        QTimer.singleShot(0, self._name_edit.deselect)

    def reject(self) -> None:
        if not self._confirm_discard_unsaved_changes():
            return
        self._discard_confirmed = True
        super().reject()

    def done(self, result: int) -> None:  # noqa: D401 - Qt API override.
        """Finish the dialog after releasing viewer resources."""

        self._discard_confirmed = True
        self._closing = True
        super().done(result)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API naming.
        if (
            self.isVisible()
            and not self._discard_confirmed
            and not self._closing
            and not self._confirm_discard_unsaved_changes()
        ):
            event.ignore()
            return
        self._discard_confirmed = True
        self._closing = True
        super().closeEvent(event)

    def _check_host_has_moments(self) -> bool:
        if self._host_structure is None:
            return False
        try:
            return bool(magnetic_model_from_host_spins(self._host_structure).components)
        except (MagneticStructureError, TypeError, ValueError):
            return False

    def _host_id(self) -> UUID | None:
        return None if self._host_structure is None else self._host_structure.id

    def _default_name(self) -> str:
        host_id = self._host_id()
        if host_id is None:
            return "Magnetic structure"
        return unique_magnetic_structure_name(
            self._document,
            host_structure_id=host_id,
            base_name="Magnetic structure",
        )

    def _open_initial_asset(self, initial_structure_id: UUID | None) -> None:
        entries = list_magnetic_structures(self._document, host_structure_id=self._host_id())
        target: SavedMagneticStructure | None = None
        if initial_structure_id is not None:
            target = next((item for item in entries if item.id == initial_structure_id), None)
        if target is None and entries:
            target = entries[0]
        if target is not None:
            self._refresh_assets(select_id=target.id)
            self._load_entry(target)
        else:
            self._refresh_assets()
            self._load_new_draft()
        self._name_edit.setFocus()

    def _asset_usage(self, structure_id: UUID) -> tuple[str, str]:
        rows = rows_using_magnetic_structure(self._document, structure_id)
        if not rows:
            return "Not used", "Not assigned to any calculation row."
        text = f"Used by {plural(len(rows), 'row')}"
        names = ", ".join(row.label or "Untitled row" for row in rows)
        return text, f"Assigned to: {names}."

    def _refresh_assets(self, *, select_id: UUID | None = None) -> None:
        if select_id is None:
            select_id = self._current_asset_id
        entries = list_magnetic_structures(self._document, host_structure_id=self._host_id())
        self._updating_table = True
        try:
            self._asset_table.setRowCount(0)
            selected_row = -1
            for entry in entries:
                row = self._asset_table.rowCount()
                self._asset_table.insertRow(row)
                self._asset_table.setItem(row, self._ID_COLUMN, QTableWidgetItem(str(entry.id)))
                name_item = QTableWidgetItem(entry.name)
                name_item.setToolTip(entry.name)
                self._asset_table.setItem(row, self._NAME_COLUMN, name_item)

                try:
                    model = magnetic_structure_model(entry)
                except (MagneticStructureError, TypeError, ValueError):
                    model = MagneticStructureModel()
                order_label = _structure_order_label(self._host_structure, model)
                self._asset_table.setItem(row, self._ORDER_COLUMN, QTableWidgetItem(order_label))

                total_components = len(model.components)
                enabled_count = len(enabled_magnetic_components(model))
                count_item = QTableWidgetItem(str(total_components))
                if total_components and enabled_count != total_components:
                    count_item.setToolTip(
                        f"{plural(total_components, 'component')} ({enabled_count} enabled)."
                    )
                else:
                    count_item.setToolTip(f"{plural(total_components, 'component')}.")
                self._asset_table.setItem(row, self._COMPONENTS_COLUMN, count_item)

                usage_text, usage_tooltip = self._asset_usage(entry.id)
                usage_item = QTableWidgetItem(usage_text)
                usage_item.setToolTip(usage_tooltip)
                self._asset_table.setItem(row, self._USAGE_COLUMN, usage_item)
                if entry.id == select_id:
                    selected_row = row
            if selected_row >= 0:
                self._current_asset_id = select_id
                self._asset_table.selectRow(selected_row)
            else:
                self._clear_table_selection()
                if select_id is not None:
                    self._current_asset_id = None
        finally:
            self._updating_table = False
        self._refresh_action_state()

    def _clear_table_selection(self) -> None:
        was_updating = self._updating_table
        self._updating_table = True
        try:
            self._asset_table.clearSelection()
            self._asset_table.setCurrentItem(None)
        finally:
            self._updating_table = was_updating

    def _restore_table_selection(self, asset_id: UUID | None) -> None:
        self._updating_table = True
        try:
            if asset_id is None:
                self._clear_table_selection()
                return
            for row in range(self._asset_table.rowCount()):
                item = self._asset_table.item(row, self._ID_COLUMN)
                if item is not None and item.text() == str(asset_id):
                    self._asset_table.selectRow(row)
                    return
            self._clear_table_selection()
        finally:
            self._updating_table = False

    def _selected_table_asset_id(self) -> UUID | None:
        selected = self._asset_table.selectedItems()
        if not selected:
            return None
        row = selected[0].row()
        item = self._asset_table.item(row, self._ID_COLUMN)
        if item is None:
            return None
        try:
            return UUID(item.text())
        except ValueError:
            return None

    def _load_entry(self, entry: SavedMagneticStructure) -> None:
        try:
            model = magnetic_structure_model(entry)
        except (MagneticStructureError, TypeError, ValueError):
            model = MagneticStructureModel()
        with QSignalBlocker(self._name_edit):
            self._name_edit.setText(entry.name)
        self._builder.set_context(self._host_structure, model)
        self._refresh_action_state()

    def _load_new_draft(self) -> None:
        self._clear_table_selection()
        self._current_asset_id = None
        default_name = self._default_name()
        empty_model = MagneticStructureModel()
        self._draft_name = default_name
        self._draft_model_payload = canonical_magnetic_structure_model(empty_model)
        with QSignalBlocker(self._name_edit):
            self._name_edit.setText(default_name)
        self._builder.set_context(self._host_structure, empty_model)
        self._refresh_action_state()

    def _has_unsaved_changes(self) -> bool:
        try:
            current_payload = canonical_magnetic_structure_model(self._builder.model())
        except (MagneticStructureError, TypeError, ValueError):
            return True
        current_name = self._name_edit.text().strip()
        if self._current_asset_id is not None:
            entry = self._document.magnetic_structures.get(self._current_asset_id)
            if entry is None:
                return False
            return current_name != entry.name or current_payload != entry.model
        return current_name != self._draft_name or current_payload != self._draft_model_payload

    def _confirm_discard_unsaved_changes(self) -> bool:
        if self._discard_confirmed or not self._has_unsaved_changes():
            return True
        return workflow_table_utils.confirm_destructive(
            self,
            "Discard unsaved changes",
            "Discard unsaved changes to this magnetic structure?",
            detail="Your edits have not been saved yet.",
            accept_label="Discard changes",
            reject_label="Keep editing",
        )

    def _on_asset_selection_changed(self) -> None:
        if self._updating_table:
            return
        asset_id = self._selected_table_asset_id()
        if asset_id == self._current_asset_id:
            self._refresh_action_state()
            return
        if not self._confirm_discard_unsaved_changes():
            self._restore_table_selection(self._current_asset_id)
            return
        if asset_id is None:
            self._load_new_draft()
            self._status_label.setText("")
            return
        self._current_asset_id = asset_id
        entry = self._document.magnetic_structures.get(asset_id)
        if entry is None:
            self._refresh_action_state()
            return
        self._load_entry(entry)

    def _on_builder_model_changed(self) -> None:
        self._refresh_action_state()

    def _matches_selected_asset(self) -> bool:
        if self._current_asset_id is None:
            return False
        entry = self._document.magnetic_structures.get(self._current_asset_id)
        if entry is None:
            return False
        if self._name_edit.text().strip() != entry.name:
            return False
        try:
            current_payload = canonical_magnetic_structure_model(self._builder.model())
        except (MagneticStructureError, TypeError, ValueError):
            return False
        return current_payload == entry.model

    def _update_default_button(self) -> None:
        if self._select_mode and self._use_button.isEnabled():
            default_button = self._use_button
        elif self._save_button.isEnabled():
            default_button = self._save_button
        else:
            default_button = self._close_button
        for button in (
            self._use_button,
            self._save_button,
            self._save_as_button,
            self._close_button,
        ):
            button.setDefault(button is default_button)

    def _refresh_action_state(self) -> None:
        has_host = self._host_structure is not None
        has_asset = self._current_asset_id is not None and (
            self._current_asset_id in self._document.magnetic_structures
        )
        has_name = bool(self._name_edit.text().strip())
        dirty = self._has_unsaved_changes()

        self._new_button.setEnabled(has_host)
        self._duplicate_button.setEnabled(has_host and has_asset)
        self._delete_button.setEnabled(has_host and has_asset)

        self._from_host_button.setEnabled(has_host and self._host_has_moments)
        if not has_host:
            self._from_host_button.setToolTip(
                "Load a host structure before saving magnetic structures."
            )
        elif not self._host_has_moments:
            self._from_host_button.setToolTip("The host structure has no magnetic moments.")
        else:
            self._from_host_button.setToolTip(
                "Create a saved magnetic structure from the host structure's magnetic moments."
            )

        if not has_host:
            self._save_button.setEnabled(False)
            self._save_button.setToolTip("Load a host structure before saving magnetic structures.")
            self._save_as_button.setEnabled(False)
            self._save_as_button.setToolTip(
                "Load a host structure before saving magnetic structures."
            )
        elif not has_asset:
            self._save_button.setEnabled(has_name)
            self._save_button.setToolTip(
                "" if has_name else "Enter a name to save this magnetic structure."
            )
            self._save_as_button.setEnabled(False)
            self._save_as_button.setToolTip("Save this new magnetic structure first.")
        else:
            self._save_button.setEnabled(dirty and has_name)
            if not dirty:
                self._save_button.setToolTip("No unsaved changes.")
            elif not has_name:
                self._save_button.setToolTip("Enter a name to save this magnetic structure.")
            else:
                self._save_button.setToolTip("")

            self._save_as_button.setEnabled(has_name)
            self._save_as_button.setToolTip("" if has_name else "Enter a name to save a copy.")

        matches = has_host and self._matches_selected_asset()
        self._use_button.setEnabled(matches)
        if not has_host:
            self._use_button.setToolTip(
                "Load a host structure before selecting a magnetic structure."
            )
        elif has_asset and not matches:
            self._use_button.setToolTip("Save changes before using this magnetic structure.")
        elif not has_asset:
            self._use_button.setToolTip("Save this magnetic structure before using it.")
        else:
            self._use_button.setToolTip("")
        self._update_default_button()

    def _new_asset(self) -> None:
        if not self._confirm_discard_unsaved_changes():
            return
        self._load_new_draft()
        self._status_label.setText("")
        self._name_edit.setFocus()

    def _confirm_completed_row_invalidation(
        self, entry: SavedMagneticStructure, updated_model: MagneticStructureModel
    ) -> bool:
        completed_rows = [
            row
            for row in rows_using_magnetic_structure(self._document, entry.id)
            if magnetic_field_row_status(self._document, row) == MagneticFieldRowStatus.COMPLETED
        ]
        if not completed_rows:
            return True
        count = len(completed_rows)
        if not enabled_magnetic_components(updated_model):
            return workflow_table_utils.confirm_destructive(
                self,
                "Update magnetic structure",
                f"Update '{entry.name}' and mark {plural(count, 'completed row')} as incomplete?",
                detail=(
                    f"{plural(count, 'completed calculation row uses', 'completed calculation rows use')} "
                    "this magnetic structure. Because it has no enabled components, "
                    f"{plural(count, 'that row', 'those rows')} will become incomplete and cannot "
                    "be recalculated until a component is enabled or another magnetic structure is "
                    f"assigned. Use 'Save as' to keep '{entry.name}' unchanged and save a new copy instead."
                ),
                accept_label="Save changes",
            )
        return workflow_table_utils.confirm_destructive(
            self,
            "Update magnetic structure",
            f"Update '{entry.name}' and mark {plural(count, 'completed row')} as edited?",
            detail=(
                f"{plural(count, 'completed calculation row uses', 'completed calculation rows use')} "
                "this magnetic structure and will need to be recalculated after saving. "
                f"Use 'Save as' to keep '{entry.name}' unchanged and save a new copy instead."
            ),
            accept_label="Save changes",
        )

    def _create_structure_from_editor(
        self, *, disambiguate_same_as: SavedMagneticStructure | None = None
    ) -> SavedMagneticStructure | None:
        if self._closing or self.viewers_shut_down() or self._host_structure is None:
            return None
        label = self._name_edit.text().strip()
        if (
            disambiguate_same_as is not None
            and label
            and label.casefold() == disambiguate_same_as.name.casefold()
        ):
            label = unique_magnetic_structure_name(
                self._document,
                host_structure_id=self._host_structure.id,
                base_name=label,
                copy_style=True,
            )
        try:
            snapped_model, snap_notes = snap_model_wavevectors(self._builder.model())
            saved = create_magnetic_structure(
                self._document,
                name=label,
                model=snapped_model,
                host_structure_id=self._host_structure.id,
                disambiguate_name=False,
            )
        except (MagneticStructureError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot save magnetic structure", str(exc))
            return None

        if snap_notes or snapped_model != self._builder.model():
            self._builder._set_model(snapped_model, emit=False)
        self._current_asset_id = saved.id
        with QSignalBlocker(self._name_edit):
            self._name_edit.setText(saved.name)
        self._refresh_assets(select_id=saved.id)
        self._status_label.setText(f"Saved '{saved.name}'{_snap_status_suffix(snap_notes)}")
        return saved

    def _save_current(self) -> SavedMagneticStructure | None:
        if self._closing or self.viewers_shut_down() or self._host_structure is None:
            return None
        if self._current_asset_id is None:
            return self._create_structure_from_editor()
        entry = self._document.magnetic_structures.get(self._current_asset_id)
        if entry is None:
            return self._create_structure_from_editor()
        label = self._name_edit.text().strip()
        current_model = self._builder.model()
        try:
            canonical_current = canonical_magnetic_structure_model(current_model)
        except (MagneticStructureError, TypeError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot save magnetic structure", str(exc))
            return None

        # Compare the unsnapped editor model first so rename-only saves never alter stored vectors.
        if canonical_current == entry.model:
            try:
                saved = rename_magnetic_structure(self._document, entry.id, name=label)
            except (MagneticStructureError, ValueError) as exc:
                QMessageBox.warning(self, "Cannot save magnetic structure", str(exc))
                return None
            self._current_asset_id = saved.id
            with QSignalBlocker(self._name_edit):
                self._name_edit.setText(saved.name)
            self._refresh_assets(select_id=saved.id)
            self._status_label.setText(f"Saved '{saved.name}'")
            return saved

        try:
            snapped_model, snap_notes = snap_model_wavevectors(current_model)
            canonical_new = canonical_magnetic_structure_model(snapped_model)
        except (MagneticStructureError, TypeError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot save magnetic structure", str(exc))
            return None

        model_changed = canonical_new != entry.model
        if model_changed and not self._confirm_completed_row_invalidation(entry, snapped_model):
            return None

        try:
            if model_changed:
                saved = update_magnetic_structure(
                    self._document,
                    entry.id,
                    model=snapped_model,
                    name=label,
                )
            else:
                saved = rename_magnetic_structure(self._document, entry.id, name=label)
        except (MagneticStructureError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot save magnetic structure", str(exc))
            return None

        if snap_notes or snapped_model != current_model:
            self._builder._set_model(snapped_model, emit=False)
        self._current_asset_id = saved.id
        with QSignalBlocker(self._name_edit):
            self._name_edit.setText(saved.name)
        self._refresh_assets(select_id=saved.id)
        self._status_label.setText(f"Saved '{saved.name}'{_snap_status_suffix(snap_notes)}")
        return saved

    def _save_as_asset(self) -> SavedMagneticStructure | None:
        entry = (
            None
            if self._current_asset_id is None
            else self._document.magnetic_structures.get(self._current_asset_id)
        )
        return self._create_structure_from_editor(disambiguate_same_as=entry)

    def _duplicate_current(self) -> SavedMagneticStructure | None:
        if self._current_asset_id is None:
            return None
        if not self._confirm_discard_unsaved_changes():
            return None
        try:
            duplicate = duplicate_magnetic_structure(self._document, self._current_asset_id)
        except ValueError as exc:
            QMessageBox.warning(self, "Duplicate magnetic structure", str(exc))
            return None
        self._current_asset_id = duplicate.id
        self._refresh_assets(select_id=duplicate.id)
        self._load_entry(duplicate)
        self._status_label.setText(f"Duplicated as '{duplicate.name}'")
        return duplicate

    def _create_from_host_spins(self) -> SavedMagneticStructure | None:
        if self._host_structure is None:
            return None
        if not self._confirm_discard_unsaved_changes():
            return None
        try:
            created = build_magnetic_structure_from_host_spins(
                self._document,
                host_structure_id=self._host_structure.id,
                save=True,
            )
        except (MagneticStructureError, ValueError) as exc:
            QMessageBox.warning(self, "Host spins unavailable", str(exc))
            return None
        self._current_asset_id = created.id
        self._refresh_assets(select_id=created.id)
        self._load_entry(created)
        self._status_label.setText(f"Created '{created.name}' from host spins")
        return created

    def _delete_from_keyboard(self) -> None:
        """Delete or Backspace on the saved list triggers the confirmed delete."""

        if self._delete_button.isEnabled():
            self._delete_current()

    def _delete_current(self) -> None:
        if self._current_asset_id is None:
            return
        entry = self._document.magnetic_structures.get(self._current_asset_id)
        if entry is None:
            return
        dependents = rows_using_magnetic_structure(self._document, entry.id)
        detail = ""
        if dependents:
            count = len(dependents)
            detail = (
                f"{plural(count, 'calculation row uses', 'calculation rows use')} this magnetic "
                "structure. Deleting it clears the magnetic structure assignment on "
                f"{plural(count, 'that row', 'those rows')}."
            )
        if not workflow_table_utils.confirm_destructive(
            self,
            "Delete magnetic structure",
            f"Delete saved magnetic structure '{entry.name}'?",
            detail=detail,
            accept_label="Delete magnetic structure",
        ):
            return
        try:
            removed = delete_magnetic_structure(
                self._document,
                entry.id,
                clear_in_use=bool(dependents),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Magnetic structure in use", str(exc))
            return

        self._current_asset_id = None
        self._refresh_assets()
        self._load_new_draft()
        if dependents:
            self._status_label.setText(
                f"Deleted '{removed.name}'; cleared {plural(len(dependents), 'row')}"
            )
        else:
            self._status_label.setText(f"Deleted '{removed.name}'")

    def _use_selected(self) -> None:
        if (
            self._closing
            or self.viewers_shut_down()
            or not self._use_button.isEnabled()
            or self._current_asset_id is None
        ):
            return
        self._selected_magnetic_structure_id = self._current_asset_id
        self.accept()
