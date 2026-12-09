"""Sample Editor dialog: create, name, preview and manage saved demagnetizing samples."""

from __future__ import annotations

from contextlib import ExitStack
import copy
from dataclasses import replace
import threading
from uuid import UUID

import numpy as np
from PySide6.QtCore import QMargins, QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QKeyEvent, QResizeEvent, QShowEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mufinder.app import demagnetizing_dialogs, workflow_table_utils
from mufinder.app.blocking_call import BlockingCallCancelled, run_blocking_call
from mufinder.app.demagnetizing_dialogs import (
    DEMAG_ORIENTATION_OPTIONS,
    DEMAG_SAVED_ROTATION_OPTION,
    DEMAG_VOXEL_GRID_OPTION,
    demag_sample_summary,
)
from mufinder.app.magnetic_component_dialogs import DecimalTriple, direction_group, direction_inputs
from mufinder.app.sample_photo_dialog import (
    PREVIEW_DEBOUNCE_MS,
    SamplePhotoDialog,
    demag_length_input,
    narrow_outline_warning,
)
from mufinder.app.screen_utils import clamped_size
from mufinder.app.theme import (
    SPACING,
    card_margins,
    controls_scroll_area,
    form_spacing,
    page_margins,
    scaled_to_text,
    style_hint_text,
    style_section_subtitle,
    style_section_title,
    style_transparent_surface,
)
from mufinder.app.viewer_dialog import StructureViewerDialog
from mufinder.app.workflow_table_utils import (
    DONT_CANCEL_TEXT,
    NO_VALUE_TEXT,
    apply_padded_table_rows,
    bind_delete_shortcuts,
    create_workflow_table,
)
from mufinder.domain.models import SavedSample, Structure
from mufinder.domain.text import plural
from mufinder.science.demagnetization import (
    DemagnetizationError,
    DemagnetizingSample,
    FourierDemagnetizingResult,
    SampleOrientation,
    fourier_demagnetizing_result,
    infinite_plate_in_plane_uvw,
    principal_demagnetizing_tensor,
    sample_orientation,
)
from mufinder.services.magnetic_field_rows import (
    MagneticFieldRowStatus,
    magnetic_field_row_status,
)
from mufinder.services.magnetic_samples import (
    canonical_sample_payload,
    create_sample,
    delete_sample,
    demagnetizing_sample,
    duplicate_sample,
    list_samples,
    rename_sample,
    rows_using_sample,
    unique_sample_name,
    update_sample,
)
from mufinder.services.project_document import ProjectDocument, active_host_structure
from mufinder.services.project_service import host_entry

SAMPLE_SHAPE_OPTIONS: tuple[tuple[str, str], ...] = (
    ("sphere", "Sphere"),
    ("infinite_plate", "Infinite plate"),
    ("ellipsoid", "Ellipsoid"),
    ("rectangular_prism", "Rectangular prism"),
    ("image_plate", "Plate from photo"),
)

_SHAPE_LABELS: dict[str, str] = {
    **dict(SAMPLE_SHAPE_OPTIONS),
    DEMAG_VOXEL_GRID_OPTION[0]: DEMAG_VOXEL_GRID_OPTION[1],
}

_PLATE_NORMAL_OPTIONS: tuple[tuple[str, str], ...] = (
    ("c", "Cartesian z"),
    ("a", "Cartesian x"),
    ("b", "Cartesian y"),
    ("directions", "Crystal plane (h k l)"),
)

_AXIS_TO_CANONICAL = {"a": "a", "x": "a", "b": "b", "y": "b", "c": "c", "z": "c"}
_AXIS_TO_CARTESIAN = {"a": "x", "x": "x", "b": "y", "y": "y", "c": "z", "z": "z"}


def _format_triplet(values: tuple[float, float, float]) -> str:
    return " ".join(f"{float(v):g}" for v in values)


def _infinite_plate_needs_saved_rotation(sample: DemagnetizingSample) -> bool:
    """Return whether an ``infinite_plate`` carries a legacy rotation not captured by a single normal."""

    shape = str(sample.shape).strip().lower()
    if shape not in ("infinite_plate", "plate") or not sample.is_oriented:
        return False
    if sample.normal_hkl is None:
        return True
    canonical_axis = _AXIS_TO_CANONICAL.get(
        str(sample.plate_normal_axis or "c").strip().lower(), "c"
    )
    return canonical_axis != "c"


def sample_shape_label(shape: str) -> str:
    """Return the user-facing display label for a saved sample shape key."""

    key = str(shape).strip().lower()
    if key == "plate":
        key = "infinite_plate"
    return _SHAPE_LABELS.get(key, key.replace("_", " ").capitalize() or NO_VALUE_TEXT)


def sample_orientation_label(sample: DemagnetizingSample) -> tuple[str, str]:
    """Return ``(cell_text, tooltip)`` describing a sample's orientation."""

    shape = str(sample.shape).strip().lower()
    if shape == "sphere":
        return "Isotropic", "Isotropic sphere; orientation does not affect N."
    if shape in ("infinite_plate", "plate"):
        if _infinite_plate_needs_saved_rotation(sample):
            return "Saved rotation", "Plate follows a saved rotation."
        if sample.normal_hkl is not None:
            hkl = _format_triplet(sample.normal_hkl)
            return f"({hkl})", f"Plate normal perpendicular to ({hkl})."
        cartesian = _AXIS_TO_CARTESIAN.get(
            str(sample.plate_normal_axis or "c").strip().lower(), "z"
        )
        return f"Cartesian {cartesian}", f"Plate normal along Cartesian {cartesian}."
    if not sample.is_oriented:
        return "Cartesian", "Sample axes a, b and c lie along Cartesian x, y and z."
    if sample.normal_hkl is not None and sample.in_plane_uvw is not None:
        hkl = _format_triplet(sample.normal_hkl)
        uvw = _format_triplet(sample.in_plane_uvw)
        return (
            f"({hkl})",
            f"Normal to ({hkl}), in-plane axis along [{uvw}].",
        )
    return "Saved rotation", "Sample axes follow a saved rotation matrix."


def _triple_length_row(
    boxes: tuple[QWidget, QWidget, QWidget],
    *,
    parent: QWidget | None = None,
) -> QWidget:
    """Build one compact row holding ``a``, ``b`` and ``c`` length inputs."""

    container = QWidget(parent)
    style_transparent_surface(container)
    row = QHBoxLayout(container)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(form_spacing())
    for axis, box in zip(("a", "b", "c"), boxes, strict=True):
        label = QLabel(axis, container)
        label.setBuddy(box)
        box.setParent(container)
        box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        row.addWidget(label)
        row.addWidget(box, 1)
    return container


class SampleEditorDialog(StructureViewerDialog):
    """Manage saved project demagnetizing samples for one host crystal."""

    _ID_COLUMN = 0
    _NAME_COLUMN = 1
    _SHAPE_COLUMN = 2
    _USAGE_COLUMN = 3

    def __init__(
        self,
        *,
        document: ProjectDocument,
        source_structure: Structure | None = None,
        initial_sample_id: UUID | None = None,
        select_mode: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Sample editor")
        self.resize(clamped_size(self, 1160, 700))
        self.setMinimumSize(960, 620)

        self._document = document
        self._host_structure = (
            source_structure if source_structure is not None else active_host_structure(document)
        )
        self._lattice_vectors = (
            None
            if self._host_structure is None or not self._host_structure.lattice_vectors
            else [list(row) for row in self._host_structure.lattice_vectors]
        )
        self._select_mode = bool(select_mode)
        self._selected_sample_id: UUID | None = None
        self._current_asset_id: UUID | None = None
        self._updating_table = False
        self._closing = False
        self._discard_confirmed = False
        self._sample_valid = False
        self._resolved_sample: DemagnetizingSample | None = None
        self._last_auto_name: str | None = None
        self._draft_name = ""
        self._draft_sample_payload = canonical_sample_payload(DemagnetizingSample(shape="sphere"))
        self._loaded_entry_sample: dict[str, object] | None = None
        self._geometry_dirty = False
        self._loaded_semi_axes: tuple[float, float, float] | None = None
        self._loaded_prism_lengths: tuple[float, float, float] | None = None
        self._loaded_normal_hkl: tuple[float, float, float] | None = None
        self._loaded_in_plane_uvw: tuple[float, float, float] | None = None
        self._ellipsoid_dirty = [False, False, False]
        self._prism_dirty = [False, False, False]
        self._normal_dirty = [False, False, False]
        self._in_plane_dirty = [False, False, False]
        self._active_fft_stop: threading.Event | None = None
        self._sync_generation = 0

        self._seed = DemagnetizingSample(shape="sphere")
        self._loaded_plate_axis = "c"
        self._plate_sample = DemagnetizingSample(shape="image_plate")
        self._voxel_sample: DemagnetizingSample | None = None
        self._principal: tuple[DemagnetizingSample, np.ndarray] | None = None
        self._fourier_result: FourierDemagnetizingResult | None = None
        self._cancelled_shape: DemagnetizingSample | None = None

        self._pending_preview: DemagnetizingSample | None = None
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(PREVIEW_DEBOUNCE_MS)
        self._preview_timer.timeout.connect(self._draw_pending_preview)

        self._title = QLabel("Sample editor")
        style_section_title(self._title)
        if self._host_structure is not None:
            host = host_entry(document, self._host_structure.id)
            host_label = host.label if host is not None else self._host_structure.label
            subtitle_text = f"Samples for {host_label}"
        else:
            subtitle_text = "Load a host structure to manage samples"
        self._subtitle = QLabel(subtitle_text)
        self._subtitle.setTextFormat(Qt.TextFormat.PlainText)
        style_section_subtitle(self._subtitle)
        self._subtitle.setWordWrap(True)

        # Left pane controls (created in screen order for natural Tab traversal).
        self._asset_table = create_workflow_table(
            ("Id", "Name", "Shape", "Usage"),
            selection_mode=QAbstractItemView.SelectionMode.SingleSelection,
            stretch_last_section=False,
            accessible_name="Saved samples",
        )
        apply_padded_table_rows(self._asset_table)
        self._asset_table.setColumnHidden(self._ID_COLUMN, True)
        self._asset_table.itemSelectionChanged.connect(self._on_asset_selection_changed)
        self._configure_asset_table_columns()
        self._delete_shortcuts = bind_delete_shortcuts(
            self._asset_table,
            self._delete_from_keyboard,
            action="deleting the selected sample",
        )

        self._new_button = QPushButton("New")
        self._duplicate_button = QPushButton("Duplicate")
        self._delete_button = QPushButton("Delete")

        # Right pane controls (created in screen order).
        self._name_edit = QLineEdit()
        self._name_edit.setPlaceholderText("Sample name")
        self._name_edit.setAccessibleName("Sample name")
        self._name_edit.textChanged.connect(self._refresh_action_state)
        self._save_button = QPushButton("Save")
        self._save_as_button = QPushButton("Save as")

        self._shape = QComboBox()
        self._shape.setAccessibleName("Sample shape")
        for key, label in SAMPLE_SHAPE_OPTIONS:
            self._shape.addItem(label, key)

        self._sphere_hint = QLabel(
            "Isotropic sphere: N = diag(1/3, 1/3, 1/3), independent of size and orientation."
        )
        self._sphere_hint.setWordWrap(True)
        self._sphere_hint.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        style_hint_text(self._sphere_hint)

        self._plate_normal_combo = QComboBox()
        self._plate_normal_combo.setAccessibleName("Plate normal")
        for key, label in _PLATE_NORMAL_OPTIONS:
            self._plate_normal_combo.addItem(label, key)
        self._plate_normal_combo.setCurrentIndex(self._plate_normal_combo.findData("c"))
        self._configure_plate_normal_availability()

        self._ellipsoid_a = demag_length_input(1.0)
        self._ellipsoid_b = demag_length_input(1.0)
        self._ellipsoid_c = demag_length_input(1.0)
        for box, name in zip(
            (self._ellipsoid_a, self._ellipsoid_b, self._ellipsoid_c),
            ("Semi-axis a", "Semi-axis b", "Semi-axis c"),
            strict=True,
        ):
            box.setAccessibleName(name)
        self._ellipsoid_row = _triple_length_row(
            (self._ellipsoid_a, self._ellipsoid_b, self._ellipsoid_c)
        )

        self._prism_a = demag_length_input(1.0)
        self._prism_b = demag_length_input(1.0)
        self._prism_c = demag_length_input(1.0)
        for box, name in zip(
            (self._prism_a, self._prism_b, self._prism_c),
            ("Length a", "Length b", "Length c"),
            strict=True,
        ):
            box.setAccessibleName(name)
        self._prism_row = _triple_length_row((self._prism_a, self._prism_b, self._prism_c))

        self._relative_lengths_hint = QLabel("Relative lengths; only ratios affect N.")
        self._relative_lengths_hint.setWordWrap(True)
        self._relative_lengths_hint.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        style_hint_text(self._relative_lengths_hint)

        self._plate_summary = QLabel("")
        self._plate_summary.setWordWrap(True)
        self._plate_summary.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        style_hint_text(self._plate_summary)
        self._photo_button = QPushButton("From photo…")
        self._photo_button.clicked.connect(self._open_photo_dialog)
        self._photo_row = QWidget()
        style_transparent_surface(self._photo_row)
        photo_layout = QHBoxLayout(self._photo_row)
        photo_layout.setContentsMargins(0, 0, 0, 0)
        photo_layout.setSpacing(form_spacing())
        photo_layout.addWidget(self._plate_summary, 1)
        photo_layout.addWidget(self._photo_button)

        self._voxel_summary = QLabel("")
        self._voxel_summary.setWordWrap(True)
        self._voxel_summary.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        style_hint_text(self._voxel_summary)

        self._orientation_mode = QComboBox()
        self._orientation_mode.setAccessibleName("Sample axes")
        for key, label in DEMAG_ORIENTATION_OPTIONS:
            self._orientation_mode.addItem(label, key)

        self._normal_inputs = direction_inputs((0.0, 0.0, 1.0), placeholders="hkl")
        self._in_plane_inputs = direction_inputs((1.0, 0.0, 0.0), placeholders="uvw")
        for edit, name in zip(
            (*self._normal_inputs, *self._in_plane_inputs),
            ("Normal h", "Normal k", "Normal l", "In-plane u", "In-plane v", "In-plane w"),
            strict=True,
        ):
            edit.setAccessibleName(name)
        self._normal_group = direction_group(self._normal_inputs)
        self._in_plane_label = QLabel("In-plane [u v w]")
        self._in_plane_group = direction_group(self._in_plane_inputs)
        self._directions_row = QWidget()
        style_transparent_surface(self._directions_row)
        directions_layout = QHBoxLayout(self._directions_row)
        directions_layout.setContentsMargins(0, 0, 0, 0)
        directions_layout.setSpacing(form_spacing())
        directions_layout.addWidget(self._normal_group, 1)
        directions_layout.addWidget(self._in_plane_label)
        directions_layout.addWidget(self._in_plane_group, 1)

        self._orientation_hint = QLabel("")
        self._orientation_hint.setWordWrap(True)
        self._orientation_hint.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        style_hint_text(self._orientation_hint)

        self._tensor_cells: list[list[QLabel]] = []
        self._tensor_readout = QLabel("")
        self._tensor_readout.setWordWrap(True)
        self._tensor_readout.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        style_hint_text(self._tensor_readout)

        self._preview: QWidget
        try:
            self._preview = self.hold_viewer(demagnetizing_dialogs.create_sample_preview_canvas())
        except RuntimeError as exc:
            fallback = QLabel(str(exc))
            fallback.setWordWrap(True)
            fallback.setMinimumSize(220, 200)
            style_hint_text(fallback)
            self._preview = fallback

        # Bottom row controls.
        self._status_label = QLabel("")
        self._status_label.setTextFormat(Qt.TextFormat.PlainText)
        self._status_label.setWordWrap(True)
        self._use_button = QPushButton("Use selected")
        self._close_button = QPushButton("Close")

        self._new_button.clicked.connect(self._new_asset)
        self._duplicate_button.clicked.connect(self._duplicate_current)
        self._delete_button.clicked.connect(self._delete_current)
        self._save_button.clicked.connect(self._save_current)
        self._save_as_button.clicked.connect(self._save_as_asset)
        self._use_button.clicked.connect(self._use_selected)
        self._close_button.clicked.connect(self.reject)
        self._use_button.setVisible(self._select_mode)

        self._geometry_group: QGroupBox
        self._geometry_form: QFormLayout
        self._geometry_scroll = controls_scroll_area()
        self._tensor_group: QGroupBox
        self._bottom_splitter: QSplitter
        self._editor_panel: QWidget
        self._build_layout()
        # Keep autoDefault off so focusing New or Delete never steals Enter's default button.
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)

        self._picked_shape_index = self._shape.currentIndex()
        self._shape.currentIndexChanged.connect(self._on_shape_changed)
        self._shape.activated.connect(self._on_shape_picked)
        self._plate_normal_combo.currentIndexChanged.connect(self._on_geometry_control_changed)
        for index, widget in enumerate((self._ellipsoid_a, self._ellipsoid_b, self._ellipsoid_c)):
            widget.valueChanged.connect(
                lambda *_args, axis=index: self._on_dimension_changed("ellipsoid", axis)
            )
        for index, widget in enumerate((self._prism_a, self._prism_b, self._prism_c)):
            widget.valueChanged.connect(
                lambda *_args, axis=index: self._on_dimension_changed("prism", axis)
            )
        self._orientation_mode.currentIndexChanged.connect(self._on_geometry_control_changed)
        for index, edit in enumerate(self._normal_inputs):
            edit.textChanged.connect(
                lambda *_args, axis=index: self._on_direction_changed("normal", axis)
            )
        for index, edit in enumerate(self._in_plane_inputs):
            edit.textChanged.connect(
                lambda *_args, axis=index: self._on_direction_changed("in_plane", axis)
            )

        self._open_initial_asset(initial_sample_id)
        self._draw_pending_preview()

    def selected_sample_id(self) -> UUID | None:
        """Return the saved sample chosen in select mode."""

        return self._selected_sample_id

    def current_sample_id(self) -> UUID | None:
        """Return the saved sample currently selected in the table."""

        return self._current_asset_id

    def current_sample(self) -> DemagnetizingSample:
        """Return the currently configured sample, raising on invalid geometry or orientation."""

        return self._resolve()[0]

    def _is_closed(self) -> bool:
        return self._closing or self.viewers_shut_down()

    def _configure_plate_normal_availability(self) -> None:
        model = self._plate_normal_combo.model()
        dir_index = self._plate_normal_combo.findData("directions")
        if dir_index >= 0 and hasattr(model, "item"):
            item = model.item(dir_index)
            if item is not None:
                item.setEnabled(self._lattice_vectors is not None)

    def _configure_asset_table_columns(self) -> None:
        header = self._asset_table.horizontalHeader()
        header.setSectionResizeMode(self._ID_COLUMN, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(self._NAME_COLUMN, QHeaderView.ResizeMode.Stretch)
        for column in (self._SHAPE_COLUMN, self._USAGE_COLUMN):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)

    def _build_geometry_group(self) -> QGroupBox:
        group = QGroupBox("Geometry and orientation")
        group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        form = QFormLayout(group)
        form.setContentsMargins(card_margins())
        form.setSpacing(form_spacing())
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        form.addRow("Shape", self._shape)
        form.addRow(self._sphere_hint)
        form.addRow("Plate normal", self._plate_normal_combo)
        form.addRow("Semi-axes", self._ellipsoid_row)
        form.addRow("Lengths", self._prism_row)
        form.addRow("", self._relative_lengths_hint)
        form.addRow("Outline", self._photo_row)
        form.addRow("Voxels", self._voxel_summary)
        form.addRow("Sample axes", self._orientation_mode)
        form.addRow("Normal (h k l)", self._directions_row)
        form.addRow(self._orientation_hint)

        self._geometry_form = form
        return group

    def _build_tensor_group(self) -> QGroupBox:
        group = QGroupBox("Demagnetizing tensor N")
        group.setMinimumWidth(scaled_to_text(245))
        group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(group)
        layout.setContentsMargins(card_margins())
        layout.setSpacing(form_spacing())

        grid = QGridLayout()
        grid.setHorizontalSpacing(form_spacing())
        grid.setVerticalSpacing(SPACING.xs)
        axes = ("x", "y", "z")
        for col, axis in enumerate(axes, start=1):
            header = QLabel(axis)
            header.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            style_hint_text(header)
            grid.addWidget(header, 0, col)
            grid.setColumnStretch(col, 1)

        self._tensor_cells = []
        for row_idx, axis in enumerate(axes):
            row_header = QLabel(axis)
            style_hint_text(row_header)
            grid.addWidget(row_header, row_idx + 1, 0)
            row_cells: list[QLabel] = []
            for col_idx in range(3):
                cell = QLabel(NO_VALUE_TEXT)
                cell.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                cell.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                grid.addWidget(cell, row_idx + 1, col_idx + 1)
                row_cells.append(cell)
            self._tensor_cells.append(row_cells)

        layout.addLayout(grid)
        layout.addWidget(self._tensor_readout)
        layout.addStretch(1)
        return group

    def _build_layout(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(page_margins())
        outer.setSpacing(form_spacing())
        outer.addWidget(self._title)
        outer.addWidget(self._subtitle)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        library_panel = QWidget()
        library_layout = QVBoxLayout(library_panel)
        library_layout.setContentsMargins(QMargins(0, 0, SPACING.sm, 0))
        library_layout.setSpacing(form_spacing())
        library_title = QLabel("Saved samples")
        style_section_subtitle(library_title)
        library_layout.addWidget(library_title)
        library_layout.addWidget(self._asset_table, 1)
        list_actions = QHBoxLayout()
        list_actions.setSpacing(form_spacing())
        list_actions.addWidget(self._new_button)
        list_actions.addWidget(self._duplicate_button)
        list_actions.addWidget(self._delete_button)
        list_actions.addStretch(1)
        library_layout.addLayout(list_actions)
        library_layout.activate()
        library_panel.setMinimumWidth(
            max(list_actions.minimumSize().width() + SPACING.sm, min(scaled_to_text(340), 340))
        )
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

        self._geometry_group = self._build_geometry_group()
        self._geometry_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._geometry_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        style_transparent_surface(self._geometry_scroll)
        style_transparent_surface(self._geometry_scroll.viewport())
        self._geometry_scroll.setWidget(self._geometry_group)
        self._geometry_scroll.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        editor_layout.addWidget(self._geometry_scroll, 10)

        self._tensor_group = self._build_tensor_group()
        self._preview.setMinimumSize(220, 200)
        self._preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        bottom_splitter = QSplitter(Qt.Orientation.Horizontal)
        bottom_splitter.addWidget(self._tensor_group)
        bottom_splitter.addWidget(self._preview)
        bottom_splitter.setChildrenCollapsible(False)
        bottom_splitter.setStretchFactor(0, 4)
        bottom_splitter.setStretchFactor(1, 5)
        bottom_splitter.setSizes([310, 450])
        self._bottom_splitter = bottom_splitter
        editor_layout.addWidget(bottom_splitter, 1)
        self._editor_panel = editor_panel

        splitter.addWidget(library_panel)
        splitter.addWidget(editor_panel)
        splitter.setChildrenCollapsible(False)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 7)
        splitter.setSizes([380, 780])
        splitter.splitterMoved.connect(lambda *_args: self._refresh_geometry_layout())
        outer.addWidget(splitter, 1)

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
        self._refresh_geometry_layout()
        QTimer.singleShot(0, self._name_edit.deselect)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 - Qt API naming.
        super().resizeEvent(event)
        self._refresh_geometry_layout()

    def reject(self) -> None:
        if not self._confirm_discard_unsaved_changes():
            return
        self._discard_confirmed = True
        super().reject()

    def _abort_active_fft(self) -> None:
        stop = self._active_fft_stop
        if stop is not None:
            stop.set()

    def done(self, result: int) -> None:  # noqa: D401 - Qt API override.
        """Finish the dialog after stopping any queued preview redraw and shutting down PyVista."""

        self._discard_confirmed = True
        self._closing = True
        self._abort_active_fft()
        self._preview_timer.stop()
        self._pending_preview = None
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
        self._abort_active_fft()
        self._preview_timer.stop()
        self._pending_preview = None
        super().closeEvent(event)

    def _host_id(self) -> UUID | None:
        return None if self._host_structure is None else self._host_structure.id

    def _default_name(self, shape: str | None = None) -> str:
        base = sample_shape_label(shape or str(self._shape.currentData() or "sphere"))
        host_id = self._host_id()
        if host_id is None:
            return base
        return unique_sample_name(self._document, host_structure_id=host_id, base_name=base)

    def _open_initial_asset(self, initial_sample_id: UUID | None) -> None:
        entries = list_samples(self._document, host_structure_id=self._host_id())
        target: SavedSample | None = None
        if initial_sample_id is not None:
            target = next((item for item in entries if item.id == initial_sample_id), None)
        if target is None and entries:
            target = entries[0]
        if target is not None:
            self._refresh_assets(select_id=target.id)
            self._load_entry(target)
        else:
            self._refresh_assets()
            self._load_new_draft()
        self._name_edit.setFocus()

    def _asset_usage(self, sample_id: UUID) -> tuple[str, str]:
        rows = rows_using_sample(self._document, sample_id)
        if not rows:
            return "Not used", "Not assigned to any calculation row."
        text = f"Used by {plural(len(rows), 'row')}"
        names = ", ".join(row.label or "Untitled row" for row in rows)
        return text, f"Assigned to: {names}."

    def _refresh_assets(self, *, select_id: UUID | None = None) -> None:
        if select_id is None:
            select_id = self._current_asset_id
        entries = list_samples(self._document, host_structure_id=self._host_id())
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
                    sample = demagnetizing_sample(entry)
                except (DemagnetizationError, TypeError, ValueError):
                    sample = DemagnetizingSample(shape=str(entry.sample.get("shape", "sphere")))
                shape_label = sample_shape_label(sample.shape)
                _orient_text, orient_tooltip = sample_orientation_label(sample)
                shape_item = QTableWidgetItem(shape_label)
                shape_item.setToolTip(f"{shape_label}: {orient_tooltip}")
                self._asset_table.setItem(row, self._SHAPE_COLUMN, shape_item)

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

    def _sync_dynamic_combo_items(self, sample: DemagnetizingSample) -> None:
        voxel_index = self._shape.findData(DEMAG_VOXEL_GRID_OPTION[0])
        if sample.shape == DEMAG_VOXEL_GRID_OPTION[0]:
            if voxel_index < 0:
                self._shape.addItem(DEMAG_VOXEL_GRID_OPTION[1], DEMAG_VOXEL_GRID_OPTION[0])
        elif voxel_index >= 0:
            self._shape.removeItem(voxel_index)

        saved_rot_index = self._orientation_mode.findData(DEMAG_SAVED_ROTATION_OPTION[0])
        needs_saved_rot = sample.rotation is not None and sample.normal_hkl is None
        if needs_saved_rot:
            if saved_rot_index < 0:
                self._orientation_mode.addItem(
                    DEMAG_SAVED_ROTATION_OPTION[1], DEMAG_SAVED_ROTATION_OPTION[0]
                )
        elif saved_rot_index >= 0:
            self._orientation_mode.removeItem(saved_rot_index)

        plate_saved_index = self._plate_normal_combo.findData(DEMAG_SAVED_ROTATION_OPTION[0])
        if _infinite_plate_needs_saved_rotation(sample):
            if plate_saved_index < 0:
                self._plate_normal_combo.addItem(
                    DEMAG_SAVED_ROTATION_OPTION[1], DEMAG_SAVED_ROTATION_OPTION[0]
                )
        elif plate_saved_index >= 0:
            self._plate_normal_combo.removeItem(plate_saved_index)
        self._configure_plate_normal_availability()

    def _apply_sample(self, sample: DemagnetizingSample) -> None:
        self._seed = sample
        self._loaded_plate_axis = str(sample.plate_normal_axis or "c").strip().lower()
        self._plate_sample = (
            sample if sample.shape == "image_plate" else DemagnetizingSample(shape="image_plate")
        )
        self._voxel_sample = sample if sample.shape == DEMAG_VOXEL_GRID_OPTION[0] else None
        self._cancelled_shape = None
        self._geometry_dirty = False
        self._loaded_semi_axes = tuple(float(v) for v in sample.semi_axes)
        self._loaded_prism_lengths = tuple(float(v) for v in sample.prism_lengths)
        self._loaded_normal_hkl = (
            None if sample.normal_hkl is None else tuple(float(v) for v in sample.normal_hkl)
        )
        self._loaded_in_plane_uvw = (
            None if sample.in_plane_uvw is None else tuple(float(v) for v in sample.in_plane_uvw)
        )
        self._ellipsoid_dirty = [False, False, False]
        self._prism_dirty = [False, False, False]
        self._normal_dirty = [False, False, False]
        self._in_plane_dirty = [False, False, False]

        widgets = (
            self._shape,
            self._plate_normal_combo,
            self._ellipsoid_a,
            self._ellipsoid_b,
            self._ellipsoid_c,
            self._prism_a,
            self._prism_b,
            self._prism_c,
            self._orientation_mode,
            *self._normal_inputs,
            *self._in_plane_inputs,
        )
        with ExitStack() as blocked:
            for widget in widgets:
                blocked.enter_context(QSignalBlocker(widget))
            self._sync_dynamic_combo_items(sample)
            shape_key = str(sample.shape).strip().lower()
            if shape_key == "plate":
                shape_key = "infinite_plate"
            shape_idx = self._shape.findData(shape_key)
            self._shape.setCurrentIndex(shape_idx if shape_idx >= 0 else 0)
            self._picked_shape_index = self._shape.currentIndex()

            if _infinite_plate_needs_saved_rotation(sample):
                plate_key = DEMAG_SAVED_ROTATION_OPTION[0]
            elif shape_key == "infinite_plate" and sample.normal_hkl is not None:
                plate_key = "directions"
            else:
                plate_key = _AXIS_TO_CANONICAL.get(self._loaded_plate_axis, "c")
            plate_idx = self._plate_normal_combo.findData(plate_key)
            self._plate_normal_combo.setCurrentIndex(plate_idx if plate_idx >= 0 else 0)

            self._ellipsoid_a.setValue(float(sample.semi_axes[0]))
            self._ellipsoid_b.setValue(float(sample.semi_axes[1]))
            self._ellipsoid_c.setValue(float(sample.semi_axes[2]))
            self._prism_a.setValue(float(sample.prism_lengths[0]))
            self._prism_b.setValue(float(sample.prism_lengths[1]))
            self._prism_c.setValue(float(sample.prism_lengths[2]))

            if sample.rotation is not None and sample.normal_hkl is None:
                orient_key = DEMAG_SAVED_ROTATION_OPTION[0]
            elif sample.normal_hkl is not None:
                orient_key = "directions"
            else:
                orient_key = "aligned"
            orient_idx = self._orientation_mode.findData(orient_key)
            self._orientation_mode.setCurrentIndex(orient_idx if orient_idx >= 0 else 0)

            normal = sample.normal_hkl or (0.0, 0.0, 1.0)
            in_plane = sample.in_plane_uvw or (1.0, 0.0, 0.0)
            for edit, value in zip(self._normal_inputs, normal, strict=True):
                edit.setText(f"{float(value):.15g}")
            for edit, value in zip(self._in_plane_inputs, in_plane, strict=True):
                edit.setText(f"{float(value):.15g}")

        self._sync_editor()

    def _load_entry(self, entry: SavedSample) -> None:
        self._last_auto_name = None
        self._loaded_entry_sample = copy.deepcopy(entry.sample)
        with QSignalBlocker(self._name_edit):
            self._name_edit.setText(entry.name)
        try:
            sample = demagnetizing_sample(entry, host_structure=self._host_structure)
        except (DemagnetizationError, TypeError, ValueError):
            sample = DemagnetizingSample.from_json(entry.sample)
        self._apply_sample(sample)

    def _load_new_draft(self) -> None:
        self._clear_table_selection()
        self._current_asset_id = None
        self._loaded_entry_sample = None
        default_name = self._default_name("sphere")
        default_sample = DemagnetizingSample(shape="sphere")
        self._last_auto_name = default_name
        self._draft_name = default_name
        self._draft_sample_payload = canonical_sample_payload(default_sample)
        with QSignalBlocker(self._name_edit):
            self._name_edit.setText(default_name)
        self._apply_sample(default_sample)

    def _has_unsaved_changes(self) -> bool:
        current_name = self._name_edit.text().strip()
        if self._current_asset_id is not None:
            entry = self._document.magnetic_samples.get(self._current_asset_id)
            if entry is None:
                return False
            if current_name != entry.name:
                return True
            if not self._geometry_dirty:
                return False
            if not self._sample_valid or self._resolved_sample is None:
                return True
            try:
                return self._payload_for_persistence(self._resolved_sample) != entry.sample
            except (DemagnetizationError, TypeError, ValueError):
                return True
        if current_name != self._draft_name:
            return True
        if not self._geometry_dirty:
            return False
        if not self._sample_valid or self._resolved_sample is None:
            return True
        try:
            return canonical_sample_payload(self._resolved_sample) != self._draft_sample_payload
        except (DemagnetizationError, TypeError, ValueError):
            return True

    def _confirm_discard_unsaved_changes(self) -> bool:
        if self._discard_confirmed or not self._has_unsaved_changes():
            return True
        return workflow_table_utils.confirm_destructive(
            self,
            "Discard unsaved changes",
            "Discard unsaved changes to this sample?",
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
        entry = self._document.magnetic_samples.get(asset_id)
        if entry is None:
            self._refresh_action_state()
            return
        self._load_entry(entry)

    def _orientation_key(self) -> str:
        return str(self._orientation_mode.currentData() or "aligned")

    def _plate_normal_key(self) -> str:
        return str(self._plate_normal_combo.currentData() or "c")

    def _current_plate_axis(self) -> str:
        selected = self._plate_normal_key()
        if selected not in ("a", "b", "c"):
            return "c"
        if _AXIS_TO_CANONICAL.get(self._loaded_plate_axis) == selected:
            return self._loaded_plate_axis
        return selected

    def _shape_sample(self) -> DemagnetizingSample:
        shape = str(self._shape.currentData() or "sphere")
        if shape == "image_plate":
            return replace(self._plate_sample, rotation=None, normal_hkl=None, in_plane_uvw=None)
        if shape == DEMAG_VOXEL_GRID_OPTION[0] and self._voxel_sample is not None:
            return replace(self._voxel_sample, rotation=None, normal_hkl=None, in_plane_uvw=None)
        ellipsoid_boxes = (self._ellipsoid_a, self._ellipsoid_b, self._ellipsoid_c)
        semi_axes = (
            float(ellipsoid_boxes[0].value())
            if self._ellipsoid_dirty[0] or self._loaded_semi_axes is None
            else self._loaded_semi_axes[0],
            float(ellipsoid_boxes[1].value())
            if self._ellipsoid_dirty[1] or self._loaded_semi_axes is None
            else self._loaded_semi_axes[1],
            float(ellipsoid_boxes[2].value())
            if self._ellipsoid_dirty[2] or self._loaded_semi_axes is None
            else self._loaded_semi_axes[2],
        )
        prism_boxes = (self._prism_a, self._prism_b, self._prism_c)
        prism_lengths = (
            float(prism_boxes[0].value())
            if self._prism_dirty[0] or self._loaded_prism_lengths is None
            else self._loaded_prism_lengths[0],
            float(prism_boxes[1].value())
            if self._prism_dirty[1] or self._loaded_prism_lengths is None
            else self._loaded_prism_lengths[1],
            float(prism_boxes[2].value())
            if self._prism_dirty[2] or self._loaded_prism_lengths is None
            else self._loaded_prism_lengths[2],
        )
        return DemagnetizingSample(
            shape=shape,
            semi_axes=semi_axes,
            prism_lengths=prism_lengths,
            plate_normal_axis=self._current_plate_axis(),
        )

    @staticmethod
    def _index_values(inputs: DecimalTriple, name: str) -> tuple[float, float, float]:
        try:
            h, k, l_ = (float(edit.text().strip()) for edit in inputs)
        except ValueError as exc:
            raise DemagnetizationError(f"enter three numbers for the {name}") from exc
        return (h, k, l_)

    def _direction_values(self, kind: str, name: str) -> tuple[float, float, float]:
        if kind == "normal":
            inputs, dirty, loaded = self._normal_inputs, self._normal_dirty, self._loaded_normal_hkl
        else:
            inputs, dirty, loaded = (
                self._in_plane_inputs,
                self._in_plane_dirty,
                self._loaded_in_plane_uvw,
            )
        parsed = self._index_values(inputs, name)
        if loaded is None:
            return parsed
        return (
            parsed[0] if dirty[0] else loaded[0],
            parsed[1] if dirty[1] else loaded[1],
            parsed[2] if dirty[2] else loaded[2],
        )

    def _payload_for_persistence(self, sample: DemagnetizingSample) -> dict[str, object]:
        """Return canonical JSON payload, preserving ``rotation: None`` when matching a loaded entry."""

        if (
            self._loaded_entry_sample is not None
            and self._loaded_entry_sample.get("rotation") is None
            and sample.normal_hkl is not None
            and sample.in_plane_uvw is not None
        ):
            unrotated = canonical_sample_payload(replace(sample, rotation=None))
            if unrotated == self._loaded_entry_sample:
                return unrotated
        return canonical_sample_payload(sample)

    def _resolve(self) -> tuple[DemagnetizingSample, SampleOrientation | None]:
        # Preserve exact API-saved dimensions and legacy plate payloads until a geometry edit occurs.
        if not self._geometry_dirty and self._loaded_entry_sample is not None:
            loaded = DemagnetizingSample.from_json(self._loaded_entry_sample)
            if (
                loaded.shape != "sphere"
                and loaded.normal_hkl is not None
                and loaded.in_plane_uvw is not None
            ):
                if self._lattice_vectors is not None:
                    orientation = sample_orientation(
                        self._lattice_vectors, loaded.normal_hkl, loaded.in_plane_uvw
                    )
                    return replace(loaded, rotation=orientation.rotation), orientation
            return loaded, None

        sample = self._shape_sample()
        if sample.shape == "sphere":
            return sample, None
        if sample.shape == "infinite_plate":
            plate_mode = self._plate_normal_key()
            if plate_mode in ("a", "b", "c"):
                return sample, None
            seed = self._seed
            if plate_mode == DEMAG_SAVED_ROTATION_OPTION[0] or self._lattice_vectors is None:
                preserved = replace(
                    sample,
                    plate_normal_axis=seed.plate_normal_axis,
                    rotation=seed.rotation,
                    normal_hkl=seed.normal_hkl,
                    in_plane_uvw=seed.in_plane_uvw,
                )
                if (
                    preserved.rotation is None
                    and preserved.normal_hkl is not None
                    and preserved.in_plane_uvw is not None
                    and self._lattice_vectors is not None
                ):
                    preserved = preserved.resolve_orientation(self._lattice_vectors)
                return preserved, None
            normal = self._direction_values("normal", "normal (h k l)")
            seed_is_c_plate = (
                str(seed.shape).strip().lower() in ("infinite_plate", "plate")
                and _AXIS_TO_CANONICAL.get(str(seed.plate_normal_axis or "c").strip().lower(), "c")
                == "c"
            )
            if (
                seed_is_c_plate
                and seed.normal_hkl is not None
                and seed.in_plane_uvw is not None
                and np.allclose(normal, seed.normal_hkl, atol=1e-12, rtol=0.0)
            ):
                in_plane = seed.in_plane_uvw
                plate_axis = seed.plate_normal_axis
            else:
                in_plane = infinite_plate_in_plane_uvw(normal)
                plate_axis = "c"
            orientation = sample_orientation(self._lattice_vectors, normal, in_plane)
            return (
                replace(
                    sample,
                    plate_normal_axis=plate_axis,
                    rotation=orientation.rotation,
                    normal_hkl=normal,
                    in_plane_uvw=in_plane,
                ),
                orientation,
            )

        mode = self._orientation_key()
        if mode == "aligned":
            return sample, None
        seed = self._seed
        if mode == DEMAG_SAVED_ROTATION_OPTION[0] or self._lattice_vectors is None:
            return (
                replace(
                    sample,
                    rotation=seed.rotation,
                    normal_hkl=seed.normal_hkl,
                    in_plane_uvw=seed.in_plane_uvw,
                ),
                None,
            )
        normal = self._direction_values("normal", "normal (h k l)")
        in_plane = self._direction_values("in_plane", "in-plane axis [u v w]")
        orientation = sample_orientation(self._lattice_vectors, normal, in_plane)
        return (
            replace(
                sample, rotation=orientation.rotation, normal_hkl=normal, in_plane_uvw=in_plane
            ),
            orientation,
        )

    def _orientation_text(self, shape: str, orientation: SampleOrientation | None) -> str:
        if shape == "sphere":
            return ""
        if shape == "infinite_plate":
            plate_mode = self._plate_normal_key()
            if plate_mode in ("a", "b", "c"):
                cartesian = _AXIS_TO_CARTESIAN[plate_mode]
                text = (
                    f"Plate normal lies along Cartesian {cartesian}; "
                    "in-plane orientation does not affect N."
                )
                if self._lattice_vectors is None:
                    text += " Crystal plane (h k l) needs a host structure."
                return text
            if plate_mode == DEMAG_SAVED_ROTATION_OPTION[0]:
                return (
                    "The plate follows a saved rotation. Choose a Cartesian axis or "
                    "Crystal plane (h k l) to replace it."
                )
            if self._lattice_vectors is None:
                return "The saved crystal plane is kept; editing it needs a host structure."
            return (
                "Plate normal is perpendicular to (h k l); in-plane orientation does not affect N."
            )

        mode = self._orientation_key()
        if mode == "aligned":
            text = "Sample axes a, b and c lie along Cartesian x, y and z."
            if self._lattice_vectors is None:
                text += " Orienting by crystal directions needs a host structure."
            return text
        if mode == DEMAG_SAVED_ROTATION_OPTION[0]:
            return (
                "Sample axes follow a rotation saved without crystal directions. Choose "
                "Crystal directions to set them by (h k l) and [u v w]."
            )
        if self._lattice_vectors is None:
            return "The saved crystal directions are kept; editing them needs a host structure."
        text = "Sample c is normal to (h k l) and a lies along [u v w]."
        if orientation is not None and not orientation.orthogonal:
            text += (
                f" [u v w] is {orientation.angle_deg:.2f}° from the normal, so a "
                "follows its component in the plane."
            )
        return text

    def _refresh_geometry_layout(self) -> None:
        self._geometry_form.invalidate()
        self._geometry_group.updateGeometry()
        editor_width = self._editor_panel.contentsRect().width()
        min_side_by_side = (
            max(self._tensor_group.minimumWidth(), self._tensor_group.minimumSizeHint().width())
            + 220
            + self._bottom_splitter.handleWidth()
        )
        if editor_width > 0 and editor_width < min_side_by_side:
            if self._bottom_splitter.orientation() != Qt.Orientation.Vertical:
                self._bottom_splitter.setOrientation(Qt.Orientation.Vertical)
            self._preview.setMinimumSize(160, 110)
        else:
            if self._bottom_splitter.orientation() != Qt.Orientation.Horizontal:
                self._bottom_splitter.setOrientation(Qt.Orientation.Horizontal)
            self._preview.setMinimumSize(220, 200)

        viewport_width = self._geometry_scroll.viewport().width()
        if viewport_width <= 0:
            viewport_width = max(self._geometry_group.minimumSizeHint().width(), 1)
        needed_h = (
            self._geometry_group.heightForWidth(viewport_width)
            if self._geometry_group.hasHeightForWidth()
            else self._geometry_group.sizeHint().height()
        )
        needed_h = max(needed_h, self._geometry_group.minimumSizeHint().height())
        if (
            self._geometry_scroll.horizontalScrollBar().isVisible()
            or self._geometry_group.minimumSizeHint().width() > viewport_width
        ):
            needed_h += self._geometry_scroll.horizontalScrollBar().sizeHint().height()
        min_scroll_h = (
            scaled_to_text(80)
            if self._bottom_splitter.orientation() == Qt.Orientation.Vertical
            else scaled_to_text(110)
        )
        self._geometry_scroll.setMinimumHeight(min(needed_h, min_scroll_h))
        self._geometry_scroll.setMaximumHeight(needed_h)
        editor_layout = self._editor_panel.layout()
        if editor_layout is not None:
            editor_layout.invalidate()
            editor_layout.activate()

    def _update_geometry_visibility(self, shape: str) -> None:
        form = self._geometry_form
        is_sphere = shape == "sphere"
        is_plate = shape == "infinite_plate"
        is_ellipsoid = shape == "ellipsoid"
        is_prism = shape == "rectangular_prism"
        is_photo = shape == "image_plate"
        is_voxel = shape == DEMAG_VOXEL_GRID_OPTION[0]
        uses_sample_axes = is_ellipsoid or is_prism or is_photo or is_voxel

        form.setRowVisible(self._sphere_hint, is_sphere)
        form.setRowVisible(self._plate_normal_combo, is_plate)
        form.setRowVisible(self._ellipsoid_row, is_ellipsoid)
        form.setRowVisible(self._prism_row, is_prism)
        form.setRowVisible(self._relative_lengths_hint, is_ellipsoid or is_prism)
        form.setRowVisible(self._photo_row, is_photo)
        form.setRowVisible(self._voxel_summary, is_voxel)
        form.setRowVisible(self._orientation_mode, uses_sample_axes)

        show_plate_normal_hkl = is_plate and self._plate_normal_key() == "directions"
        show_crystal_directions = uses_sample_axes and self._orientation_key() == "directions"
        show_directions = show_plate_normal_hkl or show_crystal_directions
        form.setRowVisible(self._directions_row, show_directions)
        self._in_plane_label.setVisible(show_crystal_directions)
        self._in_plane_group.setVisible(show_crystal_directions)

        has_lattice = self._lattice_vectors is not None
        self._orientation_mode.setEnabled(uses_sample_axes and has_lattice)
        self._normal_group.setEnabled(show_directions and has_lattice)
        self._in_plane_group.setEnabled(show_crystal_directions and has_lattice)
        form.setRowVisible(self._orientation_hint, not is_sphere)
        self._refresh_geometry_layout()

    def _confirm_cancel_tensor_calculation(self, parent: QWidget) -> bool:
        if self._is_closed():
            return True
        return workflow_table_utils.confirm_destructive(
            parent,
            "Cancel tensor calculation",
            "Cancel the demagnetizing tensor calculation?",
            detail="The tensor will remain unavailable until another shape is chosen or tried again.",
            accept_label="Cancel calculation",
            reject_label=DONT_CANCEL_TEXT,
        )

    def _principal_tensor(self, sample: DemagnetizingSample) -> np.ndarray:
        shape = replace(sample, rotation=None, normal_hkl=None, in_plane_uvw=None)
        if shape == self._cancelled_shape:
            raise BlockingCallCancelled("the tensor of this shape was cancelled")
        if self._principal is None or self._principal[0] != shape:
            stop = threading.Event()
            previous_stop = self._active_fft_stop
            self._active_fft_stop = stop
            try:
                result = (
                    run_blocking_call(
                        self,
                        lambda: fourier_demagnetizing_result(shape, should_cancel=stop.is_set),
                        title="Sample editor",
                        description="Calculating the demagnetizing tensor…",
                        cancellable=True,
                        cancel_event=stop,
                        confirm_cancel=self._confirm_cancel_tensor_calculation,
                    )
                    if shape.uses_fourier_method
                    else None
                )
            except BlockingCallCancelled:
                if not self._is_closed():
                    self._cancelled_shape = shape
                raise
            finally:
                if self._active_fft_stop is stop:
                    self._active_fft_stop = previous_stop
            self._fourier_result = result
            self._principal = (
                shape,
                principal_demagnetizing_tensor(shape) if result is None else result.tensor,
            )
        return self._principal[1]

    def _set_tensor_grid(self, tensor: np.ndarray | None) -> None:
        if tensor is None:
            for row in self._tensor_cells:
                for cell in row:
                    cell.setText(NO_VALUE_TEXT)
            return
        cleaned = np.where(np.abs(tensor) < 5e-6, 0.0, tensor)
        for row_idx in range(3):
            for col_idx in range(3):
                self._tensor_cells[row_idx][col_idx].setText(f"{cleaned[row_idx, col_idx]:.5f}")

    def _sync_voxel_summaries(self) -> None:
        self._plate_summary.setText(demag_sample_summary(self._plate_sample))
        self._photo_button.setText(
            "From photo…" if self._plate_sample.plate_mask is None else "Edit outline…"
        )
        if self._voxel_sample is not None:
            self._voxel_summary.setText(
                demag_sample_summary(self._voxel_sample)
                + ". A voxel grid is set through the Python API and cannot be edited here."
            )

    def _on_dimension_changed(self, kind: str, axis: int) -> None:
        if kind == "ellipsoid":
            self._ellipsoid_dirty[axis] = True
        else:
            self._prism_dirty[axis] = True
        self._geometry_dirty = True
        self._sync_editor()

    def _on_direction_changed(self, kind: str, axis: int) -> None:
        if kind == "normal":
            self._normal_dirty[axis] = True
        else:
            self._in_plane_dirty[axis] = True
        self._geometry_dirty = True
        self._sync_editor()

    def _on_geometry_control_changed(self, *_args: object) -> None:
        self._geometry_dirty = True
        self._sync_editor()

    def _on_shape_changed(self, *_args: object) -> None:
        self._cancelled_shape = None
        self._geometry_dirty = True
        if self._current_asset_id is None and self._last_auto_name is not None:
            if self._name_edit.text() == self._last_auto_name:
                next_name = self._default_name()
                self._last_auto_name = next_name
                with QSignalBlocker(self._name_edit):
                    self._name_edit.setText(next_name)
        self._sync_editor()

    def _on_shape_picked(self, index: int) -> None:
        picked_again = index == self._picked_shape_index
        self._picked_shape_index = index
        if picked_again and self._cancelled_shape is not None:
            self._on_shape_changed()

    def _open_photo_dialog(self) -> None:
        dialog = SamplePhotoDialog(self._plate_sample, self)
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            self._plate_sample = dialog.selected_sample()
        finally:
            dialog.deleteLater()
        self._cancelled_shape = None
        self._geometry_dirty = True
        self._sync_editor()

    def _sync_editor(self, *_args: object) -> None:
        if self._is_closed():
            return
        self._sync_generation += 1
        generation = self._sync_generation
        shape = str(self._shape.currentData() or "sphere")
        self._sync_voxel_summaries()
        self._update_geometry_visibility(shape)

        base_sample = self._shape_sample()
        self._sample_valid = False
        self._resolved_sample = None
        try:
            sample, orientation = self._resolve()
            self._orientation_hint.setText(self._orientation_text(shape, orientation))
        except DemagnetizationError as exc:
            self._orientation_hint.setText(f"Orientation unavailable: {exc}")
            self._refresh_geometry_layout()
            self._set_tensor_grid(None)
            self._tensor_readout.setText("Tensor unavailable until the orientation is valid.")
            self._schedule_preview(base_sample)
            self._refresh_action_state()
            return
        self._refresh_geometry_layout()

        try:
            principal = self._principal_tensor(sample)
        except BlockingCallCancelled:
            if self._is_closed() or generation != self._sync_generation:
                return
            self._set_tensor_grid(None)
            self._tensor_readout.setText("Tensor unavailable: its calculation was cancelled.")
        except DemagnetizationError as exc:
            if self._is_closed() or generation != self._sync_generation:
                return
            self._set_tensor_grid(None)
            self._tensor_readout.setText(f"Tensor unavailable: {exc}")
        else:
            if self._is_closed() or generation != self._sync_generation:
                return
            tensor = principal if sample.shape == "sphere" else sample.rotate(principal)
            self._set_tensor_grid(tensor)
            trace = float(np.trace(tensor))
            if self._fourier_result is not None and sample.uses_fourier_method:
                result = self._fourier_result
                box = " x ".join(str(n) for n in result.box_shape)
                readout = (
                    f"Tr N = {result.trace:.5f} from {plural(result.voxel_count, 'voxel')} in a "
                    f"{box} FFT box."
                )
                if shape == "image_plate":
                    warning = narrow_outline_warning(sample)
                    if warning:
                        readout += f"\n{warning}"
            else:
                readout = f"Tr N = {trace:.5f}"
            self._tensor_readout.setText(readout)
            self._sample_valid = True
            self._resolved_sample = sample

        if self._is_closed():
            return
        self._schedule_preview(sample)
        self._refresh_action_state()

    def _schedule_preview(self, sample: DemagnetizingSample) -> None:
        if self._is_closed():
            return
        self._pending_preview = sample
        self._preview_timer.start()

    def _draw_pending_preview(self) -> None:
        self._preview_timer.stop()
        sample, self._pending_preview = self._pending_preview, None
        if self._is_closed():
            return
        if sample is not None and hasattr(self._preview, "set_sample"):
            self._preview.set_sample(sample, self._lattice_vectors)

    def _matches_selected_asset(self) -> bool:
        if (
            self._current_asset_id is None
            or not self._sample_valid
            or self._resolved_sample is None
        ):
            return False
        entry = self._document.magnetic_samples.get(self._current_asset_id)
        if entry is None:
            return False
        if self._name_edit.text().strip() != entry.name:
            return False
        if not self._geometry_dirty:
            return True
        try:
            current_payload = self._payload_for_persistence(self._resolved_sample)
        except (DemagnetizationError, TypeError, ValueError):
            return False
        return current_payload == entry.sample

    def _update_default_button(self) -> None:
        if self._select_mode and self._use_button.isEnabled():
            default_button = self._use_button
        elif self._has_unsaved_changes() and self._save_button.isEnabled():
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
            self._current_asset_id in self._document.magnetic_samples
        )
        dirty = self._has_unsaved_changes()

        self._new_button.setEnabled(has_host)
        self._duplicate_button.setEnabled(has_host and has_asset)
        self._delete_button.setEnabled(has_host and has_asset)

        if not has_host:
            self._save_button.setEnabled(False)
            self._save_button.setToolTip("Load a host structure before saving samples.")
            self._save_as_button.setEnabled(False)
            self._save_as_button.setToolTip("Load a host structure before saving samples.")
        elif not has_asset:
            self._save_button.setEnabled(self._sample_valid)
            self._save_button.setToolTip(
                "" if self._sample_valid else "Fix the sample shape or orientation before saving."
            )
            self._save_as_button.setEnabled(False)
            self._save_as_button.setToolTip(
                "Save this new sample first, or select a saved sample to save a copy."
            )
        else:
            self._save_button.setEnabled(dirty and self._sample_valid)
            if not self._sample_valid:
                self._save_button.setToolTip("Fix the sample shape or orientation before saving.")
            elif not dirty:
                self._save_button.setToolTip("No unsaved changes.")
            else:
                self._save_button.setToolTip("")

            self._save_as_button.setEnabled(self._sample_valid)
            self._save_as_button.setToolTip(
                "" if self._sample_valid else "Fix the sample shape or orientation before saving."
            )

        matches = has_host and self._matches_selected_asset()
        self._use_button.setEnabled(matches)
        if has_asset and not matches:
            self._use_button.setToolTip("Save changes before using this sample.")
        elif not has_asset:
            self._use_button.setToolTip("Save this sample before using it.")
        else:
            self._use_button.setToolTip("")
        self._update_default_button()

    def _new_asset(self) -> None:
        if not self._confirm_discard_unsaved_changes():
            return
        self._load_new_draft()
        self._status_label.setText("")
        self._name_edit.setFocus()

    def _confirm_completed_row_invalidation(self, entry: SavedSample) -> bool:
        completed_rows = [
            row
            for row in rows_using_sample(self._document, entry.id)
            if magnetic_field_row_status(self._document, row) == MagneticFieldRowStatus.COMPLETED
        ]
        if not completed_rows:
            return True
        count = len(completed_rows)
        return workflow_table_utils.confirm_destructive(
            self,
            "Update sample",
            f"Update '{entry.name}' and mark {plural(count, 'completed row')} as edited?",
            detail=(
                f"{plural(count, 'completed calculation row uses', 'completed calculation rows use')} "
                "this sample and will need to be recalculated after saving. "
                f"Use 'Save as' to keep '{entry.name}' unchanged and save a new copy instead."
            ),
            accept_label="Save changes",
        )

    def _validated_sample_for_save(self) -> DemagnetizingSample | None:
        if not self._sample_valid or self._resolved_sample is None:
            try:
                sample, _orientation = self._resolve()
                canonical_sample_payload(sample)
                return sample
            except (DemagnetizationError, ValueError) as exc:
                QMessageBox.warning(self, "Cannot save sample", str(exc))
                return None
        return self._resolved_sample

    def _sync_loaded_baseline(self, saved: SavedSample) -> None:
        self._last_auto_name = None
        self._geometry_dirty = False
        self._loaded_entry_sample = copy.deepcopy(saved.sample)
        try:
            parsed = demagnetizing_sample(saved, host_structure=self._host_structure)
        except (DemagnetizationError, TypeError, ValueError):
            parsed = DemagnetizingSample.from_json(saved.sample)
        self._seed = parsed
        self._loaded_plate_axis = str(parsed.plate_normal_axis or "c").strip().lower()
        self._loaded_semi_axes = tuple(float(v) for v in parsed.semi_axes)
        self._loaded_prism_lengths = tuple(float(v) for v in parsed.prism_lengths)
        self._loaded_normal_hkl = (
            None if parsed.normal_hkl is None else tuple(float(v) for v in parsed.normal_hkl)
        )
        self._loaded_in_plane_uvw = (
            None if parsed.in_plane_uvw is None else tuple(float(v) for v in parsed.in_plane_uvw)
        )
        self._ellipsoid_dirty = [False, False, False]
        self._prism_dirty = [False, False, False]
        self._normal_dirty = [False, False, False]
        self._in_plane_dirty = [False, False, False]
        with ExitStack() as blocked:
            for combo in (self._shape, self._plate_normal_combo, self._orientation_mode):
                blocked.enter_context(QSignalBlocker(combo))
            self._sync_dynamic_combo_items(parsed)

    def _create_sample_from_editor(self) -> SavedSample | None:
        if self._is_closed() or self._host_structure is None:
            return None
        sample = self._validated_sample_for_save()
        if sample is None:
            return None
        label = self._name_edit.text().strip()
        try:
            saved = create_sample(
                self._document,
                name=label,
                sample=sample,
                host_structure_id=self._host_structure.id,
                disambiguate_name=False,
            )
        except (DemagnetizationError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot save sample", str(exc))
            return None

        self._sync_loaded_baseline(saved)
        self._current_asset_id = saved.id
        with QSignalBlocker(self._name_edit):
            self._name_edit.setText(saved.name)
        self._refresh_assets(select_id=saved.id)
        self._status_label.setText(f"Saved '{saved.name}'")
        return saved

    def _save_current(self) -> SavedSample | None:
        if self._is_closed() or self._host_structure is None:
            return None
        if self._current_asset_id is None:
            return self._create_sample_from_editor()
        entry = self._document.magnetic_samples.get(self._current_asset_id)
        if entry is None:
            return self._create_sample_from_editor()
        label = self._name_edit.text().strip()

        # When the user only edited the name, preserve the exact saved sample payload.
        if not self._geometry_dirty:
            try:
                saved = rename_sample(self._document, entry.id, name=label)
            except (DemagnetizationError, ValueError) as exc:
                QMessageBox.warning(self, "Cannot save sample", str(exc))
                return None
            self._sync_loaded_baseline(saved)
            self._current_asset_id = saved.id
            with QSignalBlocker(self._name_edit):
                self._name_edit.setText(saved.name)
            self._refresh_assets(select_id=saved.id)
            self._status_label.setText(f"Saved '{saved.name}'")
            return saved

        sample = self._validated_sample_for_save()
        if sample is None:
            return None
        try:
            canonical_new = self._payload_for_persistence(sample)
        except (DemagnetizationError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot save sample", str(exc))
            return None

        sample_changed = canonical_new != entry.sample
        if sample_changed and not self._confirm_completed_row_invalidation(entry):
            return None

        try:
            if sample_changed:
                saved = update_sample(self._document, entry.id, sample=sample, name=label)
            else:
                saved = rename_sample(self._document, entry.id, name=label)
        except (DemagnetizationError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot save sample", str(exc))
            return None

        self._sync_loaded_baseline(saved)
        self._current_asset_id = saved.id
        with QSignalBlocker(self._name_edit):
            self._name_edit.setText(saved.name)
        self._refresh_assets(select_id=saved.id)
        self._status_label.setText(f"Saved '{saved.name}'")
        return saved

    def _save_as_asset(self) -> SavedSample | None:
        return self._create_sample_from_editor()

    def _duplicate_current(self) -> SavedSample | None:
        if self._current_asset_id is None:
            return None
        if not self._confirm_discard_unsaved_changes():
            return None
        try:
            duplicate = duplicate_sample(self._document, self._current_asset_id)
        except ValueError as exc:
            QMessageBox.warning(self, "Duplicate sample", str(exc))
            return None
        self._current_asset_id = duplicate.id
        self._refresh_assets(select_id=duplicate.id)
        self._load_entry(duplicate)
        self._status_label.setText(f"Duplicated as '{duplicate.name}'")
        return duplicate

    def _delete_from_keyboard(self) -> None:
        """Delete or Backspace on the saved list triggers the confirmed delete."""

        if self._delete_button.isEnabled():
            self._delete_current()

    def _delete_current(self) -> None:
        if self._current_asset_id is None:
            return
        entry = self._document.magnetic_samples.get(self._current_asset_id)
        if entry is None:
            return
        dependents = rows_using_sample(self._document, entry.id)
        detail = ""
        if dependents:
            count = len(dependents)
            detail = (
                f"{plural(count, 'calculation row uses', 'calculation rows use')} this sample. "
                "Deleting it removes the sample assignment on "
                f"{plural(count, 'that row', 'those rows')}."
            )
        if not workflow_table_utils.confirm_destructive(
            self,
            "Delete sample",
            f"Delete saved sample '{entry.name}'?",
            detail=detail,
            accept_label="Delete sample",
        ):
            return
        try:
            removed = delete_sample(
                self._document,
                entry.id,
                clear_in_use=bool(dependents),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Sample in use", str(exc))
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
        if self._is_closed() or not self._use_button.isEnabled() or self._current_asset_id is None:
            return
        self._selected_sample_id = self._current_asset_id
        self.accept()
