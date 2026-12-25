"""Muon site generation panel."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from PySide6.QtCore import QEvent, QItemSelectionModel, QPoint, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.atomic_structure_viewer import (
    MUON_VIEWER_RADIUS_ANG,
    AtomicStructureViewer,
    viewer_atomic_spins,
)
from mufinder.app.decimal_input import DecimalLineEdit
from mufinder.app.icons import disclosure_icon
from mufinder.app.muon_generation_support import host_geometry_snapshot
from mufinder.app.page_layout import PageHeader
from mufinder.app.structure_render_guard import ViewerStructureCheck
from mufinder.app.table_keyboard import keep_tab_on_chosen_option
from mufinder.app.theme import (
    SPACING,
    STRUCTURE_OVERLAY_COLOURS,
    card_margins,
    mark_main_action,
    page_margins,
    refresh_widget_style,
    set_progress_bar_state,
    style_section_subtitle,
    style_section_title,
    style_warning_text,
)
from mufinder.app.workflow_table_utils import (
    bind_delete_shortcuts,
    create_workflow_table,
    distribute_spare_column_width,
)
from mufinder.domain.charge_states import (
    CHARGE_STATE_BADGES,
    MUONIUM_CHARGE_STATE,
    POSITIVE_MUON_CHARGE_STATE,
    canonical_charge_state,
)
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import GENERATION_METHOD_LABELS, Structure
from mufinder.domain.text import plural
from mufinder.domain.workflows import stage_spec
from mufinder.science.site_generation import (
    DEFAULT_MIN_MUON_ATOM_DISTANCE_ANG,
    DEFAULT_MUONS_PER_ATOM,
    DEFAULT_RANDOM_MAX_ATTEMPTS,
    PreparedClusterOrbits,
    SiteGenerationError,
    estimate_muon_muon_separation_for_count,
    lattice_frac_to_cart,
    prepare_cluster_orbits,
    tied_cluster_orbits_for_anchor,
)
from mufinder.science.spglib_compat import host_symmetry

#: Item role of a run header row's group: its ``title``, ``description`` and ``site_ids``.
_RUN_GROUP_ROLE = Qt.ItemDataRole.UserRole + 1
#: Context-menu action that copies a run's methods-section description.
COPY_RUN_DESCRIPTION_TEXT = "Copy description"
#: Staging button label when no site rows are selected (stages all unstaged active-host starts).
CREATE_JOBS_ALL_TEXT = "Create relaxation jobs…"
#: Staging button label when one or more site rows are selected.
CREATE_JOBS_SELECTED_TEXT = "Create jobs from selected…"
#: Canonical charge-state display order for the State column.
_CHARGE_STATE_ORDER = (POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE)
#: Spare-width weights for the generated-site table columns: Site, Method, State, fX, fY, fZ.
_SITE_TABLE_FLEX_WEIGHTS = {0: 3, 1: 2, 2: 1, 3: 1, 4: 1, 5: 1}
#: Spare-width weights for the UEP sites picker: Source, Site, Size, E (eV), fX, fY, fZ.
_UEP_TABLE_FLEX_WEIGHTS = {0: 3, 1: 1, 2: 1, 3: 2, 4: 1, 5: 1, 6: 1}
#: Extra breathing room (px) added to content floors so numeric columns never clip.
_TABLE_FLOOR_PADDING_PX = 6


class _ClusterPositionsDialog(QDialog):
    """Collect the fractional anchor used to cluster selected muon positions."""

    def __init__(
        self,
        site_rows: list[dict[str, Any]],
        parent: QWidget | None = None,
        *,
        host_structure: Structure | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("clusterPositionsDialog")
        self.setWindowTitle("Cluster positions")
        self.setMinimumWidth(440)
        self._host_structure = host_structure
        self._site_labels: list[str] = []
        self._site_positions: list[list[float]] = []
        self._prepared_orbits: PreparedClusterOrbits | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(SPACING.sm)

        title = QLabel("Cluster positions", self)
        style_section_title(title)
        layout.addWidget(title)

        subtitle = QLabel(
            "Specify an anchor in fractional coordinates. Selected muon sites will be replaced by their "
            "symmetry-equivalent site that is closest to the anchor.",
            self,
        )
        style_section_subtitle(subtitle)
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        card = QWidget(self)
        card.setObjectName("clusterPositionsCard")
        card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(card_margins())
        card_layout.setSpacing(SPACING.sm)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(SPACING.sm)
        form.setVerticalSpacing(SPACING.sm)
        self._anchor_source = QComboBox(self)
        self._anchor_source.addItem("Manual anchor", None)
        for row in site_rows:
            fractional = row.get("fractional_position", row.get("fractional"))
            if not isinstance(fractional, (list, tuple)) or len(fractional) != 3:
                continue
            label = str(row.get("label", "Muon position")).strip() or "Muon position"
            coords = [float(value) for value in fractional[:3]]
            self._anchor_source.addItem(label, coords)
            if self._is_movable_site_row(row):
                self._site_labels.append(label)
                self._site_positions.append(coords)
        form.addRow("Anchor", self._anchor_source)

        if (
            host_structure is not None
            and host_structure.lattice_vectors
            and host_structure.species
            and self._site_positions
        ):
            try:
                self._prepared_orbits = prepare_cluster_orbits(
                    self._site_positions,
                    lattice_vectors=host_structure.lattice_vectors,
                    host_species=host_structure.species,
                    host_positions_frac=host_structure.fractional_positions,
                )
            except SiteGenerationError:
                self._prepared_orbits = None

        self._anchor_x = DecimalLineEdit()
        self._anchor_y = DecimalLineEdit()
        self._anchor_z = DecimalLineEdit()
        for control in (self._anchor_x, self._anchor_y, self._anchor_z):
            control.setRange(-10000.0, 10000.0)
            control.setDecimals(6)
        form.addRow("fX", self._anchor_x)
        form.addRow("fY", self._anchor_y)
        form.addRow("fZ", self._anchor_z)
        card_layout.addLayout(form)
        layout.addWidget(card)

        self._tie_warning = QLabel(self)
        self._tie_warning.setWordWrap(True)
        self._tie_warning.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        style_warning_text(self._tie_warning)
        self._tie_warning.setAccessibleName("Cluster anchor tie warning")
        self._tie_warning.hide()
        layout.addWidget(self._tie_warning)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Cluster positions")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._anchor_source.currentIndexChanged.connect(self._on_anchor_source_changed)
        self._anchor_x.valueChanged.connect(self._update_tie_warning)
        self._anchor_y.valueChanged.connect(self._update_tie_warning)
        self._anchor_z.valueChanged.connect(self._update_tie_warning)
        self._update_tie_warning()
        self.resize(440, max(290, self.sizeHint().height()))

    @staticmethod
    def _is_movable_site_row(row: dict[str, Any]) -> bool:
        """Return whether clustering will move ``row`` (staged/relaxed rows are skipped)."""

        status = str(row.get("status", "")).strip().lower()
        return status in {"", "generated", "candidate"}

    def _on_anchor_source_changed(self) -> None:
        fractional = self._anchor_source.currentData()
        if isinstance(fractional, (list, tuple)) and len(fractional) == 3:
            with (
                QSignalBlocker(self._anchor_x),
                QSignalBlocker(self._anchor_y),
                QSignalBlocker(self._anchor_z),
            ):
                for control, value in zip(
                    (self._anchor_x, self._anchor_y, self._anchor_z),
                    fractional,
                    strict=True,
                ):
                    control.setValue(float(value))
        self._update_tie_warning()

    def _sync_dialog_height(self) -> None:
        layout = self.layout()
        if layout is not None:
            layout.activate()
        hint_height = self.sizeHint().height()
        if hint_height > 0:
            self.setMinimumHeight(hint_height)
            if self.height() < hint_height:
                self.resize(max(self.width(), 440), hint_height)

    def _update_tie_warning(self) -> None:
        if self._prepared_orbits is None:
            self._tie_warning.clear()
            self._tie_warning.hide()
            self._sync_dialog_height()
            return
        tied = tied_cluster_orbits_for_anchor(
            self._prepared_orbits,
            anchor_frac=self.anchor_fractional(),
        )
        if not tied:
            self._tie_warning.clear()
            self._tie_warning.hide()
            self._sync_dialog_height()
            return
        if len(tied) == 1:
            entry = tied[0]
            label = self._site_labels[entry.index]
            message = (
                f"For this anchor, {entry.tied_count} symmetry-equivalent copies of '{label}' "
                f"lie at equal distance ({entry.min_distance_ang:.2f} Å). Move the anchor "
                "slightly to avoid an arbitrary tie-break."
            )
        else:
            message = (
                f"For this anchor, "
                f"{plural(len(tied), 'selected site has', 'selected sites have')} tied "
                "symmetry-equivalent copies at equal distance. Move the anchor slightly to "
                "avoid an arbitrary tie-break."
            )
        self._tie_warning.setText(message)
        self._tie_warning.show()
        self._sync_dialog_height()

    def anchor_fractional(self) -> list[float]:
        return [self._anchor_x.value(), self._anchor_y.value(), self._anchor_z.value()]


class MuonGenerationWidget(QWidget):
    """Form-based UI for generated muon sites."""

    generate_requested = Signal(str, dict)
    cancel_generation_requested = Signal()
    cluster_positions_requested = Signal(object)
    delete_candidates_requested = Signal(object)
    create_jobs_requested = Signal(object)
    form_state_changed = Signal(dict)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._host_structure: Structure | None = None
        self._active_host: Structure | None = None
        self._site_rows: list[dict[str, Any]] = []
        self._site_groups: list[dict[str, Any]] = []
        self._uep_cluster_rows: list[dict[str, Any]] = []
        # What the viewer was last given, so an unchanged refresh draws nothing.
        self._viewer_check = ViewerStructureCheck()
        self._restoring_form_state = False

        self._build_layout()
        self._site_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._site_table.customContextMenuRequested.connect(self._open_site_table_menu)
        self._connect_signals()
        self._style_random_mode_rows()
        self._apply_generation_progress_style(completed=False)
        self._update_create_jobs_button_state()

    def _build_layout(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        header = PageHeader(
            stage_spec(WorkflowStage.MUON_GENERATION).title,
            "Generate initial muon site positions using a suite of generation methods.",
            parent=self,
        )
        layout.addWidget(header)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setChildrenCollapsible(False)
        left_panel = QWidget(splitter)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(SPACING.sm)

        self._build_form(left_panel)
        left_layout.addWidget(self._form_box)
        action_row = QHBoxLayout()
        action_row.setContentsMargins(0, 0, 0, 0)
        action_row.setSpacing(SPACING.sm)
        self._generate_btn = QPushButton("Generate sites", left_panel)
        self._generate_btn.clicked.connect(self._emit_generate)
        action_row.addWidget(self._generate_btn)
        # Shown only while a random or element-attached run is in progress.
        self._cancel_generation_btn = QPushButton("Cancel generation", left_panel)
        self._cancel_generation_btn.setObjectName("muonGenerationCancelButton")
        self._cancel_generation_btn.setToolTip("Stop the running generation and discard its sites.")
        self._cancel_generation_btn.setVisible(False)
        self._cancel_generation_btn.clicked.connect(self.cancel_generation_requested)
        action_row.addWidget(self._cancel_generation_btn)
        self._cluster_btn = QPushButton("Cluster positions…", left_panel)
        self._cluster_btn.setEnabled(False)
        self._cluster_btn.clicked.connect(self._open_cluster_positions_dialog)
        action_row.addWidget(self._cluster_btn)
        self._delete_btn = QPushButton("Remove selected", left_panel)
        self._delete_btn.setEnabled(False)
        self._delete_btn.clicked.connect(self._emit_delete_selected)
        action_row.addWidget(self._delete_btn)
        self._create_jobs_btn = QPushButton(CREATE_JOBS_ALL_TEXT, left_panel)
        mark_main_action(self._create_jobs_btn)
        self._create_jobs_btn.setEnabled(False)
        action_row.addWidget(self._create_jobs_btn)
        action_row.addStretch(1)

        self._generation_progress = QProgressBar(left_panel)
        self._generation_progress.setObjectName("muonGenerationProgress")
        self._generation_progress.setRange(0, 1)
        self._generation_progress.setValue(0)
        self._generation_progress.setFormat("Ready")
        self._generation_progress.setTextVisible(True)
        self._generation_progress.setVisible(False)

        left_layout.addLayout(action_row)
        left_layout.addWidget(self._generation_progress)
        self._coordinate_warning = QLabel(left_panel)
        self._coordinate_warning.setWordWrap(True)
        style_warning_text(self._coordinate_warning)
        self._coordinate_warning.hide()
        left_layout.addWidget(self._coordinate_warning)

        self._build_site_table(left_panel)
        left_layout.addWidget(self._site_table, 1)

        # The viewer follows the form and the site table in the Tab order.
        viewer_panel = QWidget(splitter)
        viewer_layout = QVBoxLayout(viewer_panel)
        viewer_layout.setContentsMargins(0, 0, 0, 0)
        viewer_label = QLabel("Preview muon sites", viewer_panel)
        style_section_subtitle(viewer_label)
        viewer_layout.addWidget(viewer_label)
        self._viewer = AtomicStructureViewer(viewer_panel)
        viewer_layout.addWidget(self._viewer, 1)
        splitter.addWidget(left_panel)
        splitter.addWidget(viewer_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)

    def _build_form(self, left_panel: QWidget) -> None:
        form_box = QGroupBox("Generation setup", left_panel)
        form_box.setObjectName("muonGenerationSetupCard")
        form_box.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self._form_box = form_box
        form_layout = QFormLayout(form_box)
        form_layout.setContentsMargins(card_margins())
        form_layout.setHorizontalSpacing(SPACING.sm)
        form_layout.setVerticalSpacing(SPACING.xs)
        self._method_combo = QComboBox(form_box)
        for method, method_label in GENERATION_METHOD_LABELS.items():
            self._method_combo.addItem(method_label, method)
        self._param_stack = QStackedWidget(form_box)
        self._param_stack.setObjectName("muonGenerationParamStack")
        form_layout.addRow("Method", self._method_combo)
        form_layout.addRow(self._param_stack)

        self._build_random_page()
        self._build_near_page()
        self._build_manual_page()
        self._build_uep_page()
        self._on_random_advanced_toggled(False)

    def _build_random_page(self) -> None:
        random_page = QWidget(self._param_stack)
        random_page.setObjectName("muonGenerationRandomPage")
        random_layout = QFormLayout(random_page)
        self._random_layout = random_layout
        self._compact_form_layout(random_layout)
        self._random_separation_row = QWidget(random_page)
        self._random_count_row = QWidget(random_page)
        self._random_by_separation = QRadioButton(
            "Muon-muon separation (Å)", self._random_separation_row
        )
        self._random_by_count = QRadioButton("Number of initial positions", self._random_count_row)
        self._random_mode_group = QButtonGroup(self)
        self._random_mode_group.setExclusive(True)
        self._random_mode_group.addButton(self._random_by_separation)
        self._random_mode_group.addButton(self._random_by_count)
        self._random_by_separation.setChecked(True)
        keep_tab_on_chosen_option(self._random_mode_group)

        self._random_count = QSpinBox(self._random_count_row)
        self._random_count.setRange(1, 2000)
        self._random_count.setValue(24)
        self._random_count.setEnabled(False)

        self._random_min_muon_muon = DecimalLineEdit(self._random_separation_row)
        self._random_min_muon_muon.setRange(0.1, 10.0)
        self._random_min_muon_muon.setSingleStep(0.1)
        self._random_min_muon_muon.setValue(0.8)

        self._random_min_muon_atom = DecimalLineEdit(random_page)
        self._random_min_muon_atom.setRange(0.1, 10.0)
        self._random_min_muon_atom.setSingleStep(0.1)
        self._random_min_muon_atom.setValue(DEFAULT_MIN_MUON_ATOM_DISTANCE_ANG)

        self._random_advanced_toggle = QToolButton(random_page)
        self._random_advanced_toggle.setObjectName("sectionToggleButton")
        self._random_advanced_toggle.setText("Advanced")
        self._random_advanced_toggle.setAccessibleName("Advanced random generation settings")
        self._random_advanced_toggle.setCheckable(True)
        self._random_advanced_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._random_advanced_toggle.setIcon(disclosure_icon(False))

        self._random_max_attempts = QSpinBox(random_page)
        self._random_max_attempts.setRange(100, 1_000_000)
        self._random_max_attempts.setSingleStep(100)
        self._random_max_attempts.setValue(DEFAULT_RANDOM_MAX_ATTEMPTS)

        self._build_random_choice_row(
            self._random_separation_row,
            "randomSeparationChoice",
            self._random_by_separation,
            self._random_min_muon_muon,
        )
        self._build_random_choice_row(
            self._random_count_row,
            "randomCountChoice",
            self._random_by_count,
            self._random_count,
        )
        random_layout.addRow(self._random_separation_row)
        random_layout.addRow(self._random_count_row)
        random_layout.addRow("Min muon-atom distance (Å)", self._random_min_muon_atom)
        random_layout.addRow(self._random_advanced_toggle)
        random_layout.addRow("Max attempts", self._random_max_attempts)
        self._param_stack.addWidget(random_page)

    def _build_near_page(self) -> None:
        near_page = QWidget(self._param_stack)
        near_page.setObjectName("muonGenerationNearPage")
        near_layout = QFormLayout(near_page)
        self._compact_form_layout(near_layout)
        self._near_element = QComboBox(near_page)
        self._near_element.setEditable(False)
        self._near_muons_per_atom = QSpinBox(near_page)
        self._near_muons_per_atom.setRange(1, 24)
        self._near_muons_per_atom.setValue(DEFAULT_MUONS_PER_ATOM)

        self._near_bond_distance = DecimalLineEdit(near_page)
        self._near_bond_distance.setRange(0.1, 5.0)
        self._near_bond_distance.setSingleStep(0.1)
        self._near_bond_distance.setValue(1.0)

        self._near_min_muon_atom = DecimalLineEdit(near_page)
        self._near_min_muon_atom.setRange(0.1, 10.0)
        self._near_min_muon_atom.setSingleStep(0.1)
        self._near_min_muon_atom.setValue(DEFAULT_MIN_MUON_ATOM_DISTANCE_ANG)

        near_layout.addRow("Element", self._near_element)
        near_layout.addRow("Muons per atom", self._near_muons_per_atom)
        near_layout.addRow("Muon-element distance (Å)", self._near_bond_distance)
        near_layout.addRow("Min muon-atom distance (Å)", self._near_min_muon_atom)
        self._param_stack.addWidget(near_page)

    def _build_manual_page(self) -> None:
        manual_page = QWidget(self._param_stack)
        manual_page.setObjectName("muonGenerationManualPage")
        manual_layout = QFormLayout(manual_page)
        self._compact_form_layout(manual_layout)
        self._manual_coord_system = QComboBox(manual_page)
        self._manual_coord_system.addItems(["fractional", "cartesian"])
        self._manual_x = DecimalLineEdit(manual_page)
        self._manual_y = DecimalLineEdit(manual_page)
        self._manual_z = DecimalLineEdit(manual_page)
        for control in (self._manual_x, self._manual_y, self._manual_z):
            control.setRange(-10000.0, 10000.0)
            control.setDecimals(6)
        self._manual_x_label = QLabel("fX", manual_page)
        self._manual_y_label = QLabel("fY", manual_page)
        self._manual_z_label = QLabel("fZ", manual_page)

        manual_layout.addRow("Coordinate system", self._manual_coord_system)
        manual_layout.addRow(self._manual_x_label, self._manual_x)
        manual_layout.addRow(self._manual_y_label, self._manual_y)
        manual_layout.addRow(self._manual_z_label, self._manual_z)
        self._param_stack.addWidget(manual_page)

    def _build_uep_page(self) -> None:
        uep_page = QWidget(self._param_stack)
        uep_page.setObjectName("muonGenerationUepPage")
        uep_layout = QVBoxLayout(uep_page)
        uep_layout.setContentsMargins(0, 0, 0, 0)
        uep_layout.setSpacing(SPACING.xs)
        uep_hint = QLabel("Select UEP sites to add as generated sites.", uep_page)
        uep_hint.setWordWrap(True)
        style_section_subtitle(uep_hint)
        uep_layout.addWidget(uep_hint)
        self._uep_cluster_table = create_workflow_table(
            ("Source", "Site", "Size", "E (eV)", "fX", "fY", "fZ"),
            default_resize_mode=QHeaderView.ResizeMode.ResizeToContents,
            stretch_last_section=False,
            accessible_name="UEP sites",
            parent=uep_page,
        )
        self._configure_uep_table_columns()
        self._uep_cluster_table.setFixedHeight(128)
        self._uep_cluster_table.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        uep_layout.addWidget(self._uep_cluster_table, 1)
        self._param_stack.addWidget(uep_page)

    def _build_site_table(self, left_panel: QWidget) -> None:
        self._site_table = create_workflow_table(
            ("Site", "Method", "State", "fX", "fY", "fZ"),
            default_resize_mode=QHeaderView.ResizeMode.ResizeToContents,
            stretch_last_section=False,
            accessible_name="Candidate Sites",
            parent=left_panel,
        )
        self._site_table.horizontalHeaderItem(0).setToolTip("Site label")
        self._site_table.horizontalHeaderItem(1).setToolTip("Generation method")
        self._site_table.horizontalHeaderItem(2).setToolTip("Workflow state")
        self._configure_site_table_columns()
        self._delete_shortcut, self._backspace_shortcut = bind_delete_shortcuts(
            self._site_table, self._emit_delete_selected
        )
        self._clear_selection_shortcut = QShortcut(
            QKeySequence(Qt.Key.Key_Escape), self._site_table
        )
        self._clear_selection_shortcut.activated.connect(self._clear_site_selection)

    @staticmethod
    def _compact_form_layout(layout: QFormLayout) -> None:
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setHorizontalSpacing(SPACING.sm)
        layout.setVerticalSpacing(SPACING.xs)

    def _configure_site_table_columns(self) -> None:
        distribute_spare_column_width(
            self._site_table,
            _SITE_TABLE_FLEX_WEIGHTS,
            extra_padding=_TABLE_FLOOR_PADDING_PX,
        )

    def _configure_uep_table_columns(self) -> None:
        distribute_spare_column_width(
            self._uep_cluster_table,
            _UEP_TABLE_FLEX_WEIGHTS,
            extra_padding=_TABLE_FLOOR_PADDING_PX,
        )

    def _update_param_stack_height(self) -> None:
        page = self._param_stack.currentWidget()
        if page is None:
            return
        page_layout = page.layout()
        if page_layout is not None:
            page_layout.activate()
        self._param_stack.setFixedHeight(page.sizeHint().height())
        self._param_stack.updateGeometry()
        if hasattr(self, "_form_box"):
            form_layout = self._form_box.layout()
            if form_layout is not None:
                form_layout.activate()
            self._form_box.updateGeometry()
            parent = self._form_box.parentWidget()
            if parent is not None and parent.layout() is not None:
                parent.layout().activate()

    def _on_random_advanced_toggled(self, shown: bool) -> None:
        self._random_advanced_toggle.setIcon(disclosure_icon(shown))
        self._random_layout.setRowVisible(self._random_max_attempts, shown)
        self._update_param_stack_height()

    @staticmethod
    def _build_random_choice_row(
        row: QWidget, row_name: str, radio: QRadioButton, editor: QWidget
    ) -> None:
        row.setObjectName(row_name)
        row.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        radio.setMinimumWidth(170)
        radio.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        editor.setMinimumWidth(110)
        editor.setMaximumWidth(135)
        editor.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        # The radio button is the editor's visible label.
        editor.setAccessibleName(radio.text())
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(SPACING.sm, SPACING.xs, SPACING.sm, SPACING.xs)
        row_layout.setSpacing(SPACING.sm)
        row_layout.addWidget(radio, 1)
        row_layout.addWidget(editor)

    def _connect_signals(self) -> None:
        self._method_combo.currentIndexChanged.connect(self._on_method_changed)
        self._method_combo.currentIndexChanged.connect(self._emit_state)

        self._random_by_separation.toggled.connect(self._on_random_mode_changed)
        self._random_by_count.toggled.connect(self._emit_state)
        self._random_count.valueChanged.connect(self._emit_state)
        self._random_count.valueChanged.connect(self._sync_random_count_spacing)
        self._random_min_muon_muon.valueChanged.connect(self._emit_state)
        self._random_min_muon_atom.valueChanged.connect(self._emit_state)
        self._random_min_muon_atom.valueChanged.connect(self._sync_random_count_spacing)
        self._random_advanced_toggle.toggled.connect(self._on_random_advanced_toggled)
        self._random_max_attempts.valueChanged.connect(self._emit_state)
        self._near_element.currentTextChanged.connect(self._emit_state)
        self._near_muons_per_atom.valueChanged.connect(self._emit_state)
        self._near_bond_distance.valueChanged.connect(self._emit_state)
        self._near_min_muon_atom.valueChanged.connect(self._emit_state)

        self._manual_coord_system.currentIndexChanged.connect(self._emit_state)
        self._manual_coord_system.currentIndexChanged.connect(self._sync_manual_coordinate_labels)
        self._manual_x.valueChanged.connect(self._emit_state)
        self._manual_y.valueChanged.connect(self._emit_state)
        self._manual_z.valueChanged.connect(self._emit_state)
        self._manual_coord_system.currentIndexChanged.connect(self._sync_viewer_overlays)
        # The marker follows each keystroke; the view refits, if it must, only once
        # the coordinate is entered, so a half-typed value never moves the camera.
        for manual_edit in (self._manual_x, self._manual_y, self._manual_z):
            manual_edit.valueChanged.connect(self._redraw_manual_marker)
            manual_edit.editingFinished.connect(self._sync_viewer_overlays)
        self._site_table.viewport().installEventFilter(self)
        self._uep_cluster_table.viewport().installEventFilter(self)
        self._site_table.itemSelectionChanged.connect(self._sync_viewer_overlays)
        self._site_table.itemSelectionChanged.connect(self._update_cluster_button_state)
        self._site_table.itemSelectionChanged.connect(self._update_delete_button_state)
        self._site_table.itemSelectionChanged.connect(self._update_create_jobs_button_state)
        self._uep_cluster_table.itemSelectionChanged.connect(self._sync_viewer_overlays)
        self._create_jobs_btn.clicked.connect(self._emit_create_jobs_selected)

    def _on_method_changed(self) -> None:
        self._param_stack.setCurrentIndex(self._method_combo.currentIndex())
        self._update_param_stack_height()
        self._sync_viewer_overlays()

    def eventFilter(self, watched: object, event: QEvent) -> bool:
        if watched is self._site_table.viewport() and event.type() == QEvent.Type.MouseButtonPress:
            position_getter = getattr(event, "position", None)
            position = position_getter().toPoint() if callable(position_getter) else event.pos()
            item = self._site_table.itemAt(position)
            if item is None:
                self._clear_site_selection()
            elif self._site_table.selectionModel().isRowSelected(
                item.row(), self._site_table.rootIndex()
            ):
                self._deselect_site_row(item.row())
                return True
        if (
            watched is self._uep_cluster_table.viewport()
            and event.type() == QEvent.Type.MouseButtonPress
        ):
            position_getter = getattr(event, "position", None)
            position = position_getter().toPoint() if callable(position_getter) else event.pos()
            item = self._uep_cluster_table.itemAt(position)
            modifiers = getattr(event, "modifiers", lambda: Qt.KeyboardModifier.NoModifier)()
            if item is not None and modifiers == Qt.KeyboardModifier.NoModifier:
                self._toggle_uep_cluster_row(item.row())
                return True
        return super().eventFilter(watched, event)

    def _sync_manual_coordinate_labels(self) -> None:
        labels = (
            ("X (Å)", "Y (Å)", "Z (Å)")
            if self._manual_coord_system.currentText() == "cartesian"
            else ("fX", "fY", "fZ")
        )
        for label, text in zip(
            (self._manual_x_label, self._manual_y_label, self._manual_z_label),
            labels,
            strict=True,
        ):
            label.setText(text)

    def _current_method(self) -> str:
        method = self._method_combo.currentData()
        return str(method if method is not None else self._method_combo.currentText())

    def _set_current_method(self, method: str) -> None:
        index = self._method_combo.findData(self._normalize_method_key(method))
        if index >= 0:
            self._method_combo.setCurrentIndex(index)

    @staticmethod
    def _normalize_method_key(method: str) -> str:
        key = str(method).strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "random_generation": "random",
            "attach_muon_to_element": "near_element",
            "attach_to_element": "near_element",
            "custom_coordinates": "manual",
            "custom": "manual",
            "uep_cluster": "uep_clusters",
        }
        return aliases.get(key, key)

    def _on_random_mode_changed(self) -> None:
        by_separation = self._random_by_separation.isChecked()
        self._random_min_muon_muon.setEnabled(by_separation)
        self._random_count.setEnabled(not by_separation)
        self._style_random_mode_rows()
        self._sync_random_count_spacing()
        self._emit_state()

    def _style_random_mode_rows(self) -> None:
        for row, active in (
            (self._random_separation_row, self._random_by_separation.isChecked()),
            (self._random_count_row, self._random_by_count.isChecked()),
        ):
            row.setProperty("active", "true" if active else "false")
            refresh_widget_style(row)
            for child in row.findChildren(QWidget):
                refresh_widget_style(child)

    def _sync_random_count_spacing(self, *, emit_state: bool = True) -> None:
        if (
            self._restoring_form_state
            or not self._random_by_count.isChecked()
            or self._host_structure is None
        ):
            return
        try:
            spacing = estimate_muon_muon_separation_for_count(
                lattice_vectors=self._host_structure.lattice_vectors,
                host_positions_frac=self._host_structure.fractional_positions,
                host_species=self._host_structure.species,
                target_count=self._random_count.value(),
                min_muon_atom=self._random_min_muon_atom.value(),
                include_symmetry_equivalents=True,
            )
        except SiteGenerationError:
            return
        self.set_random_muon_muon_distance(spacing, emit_state=emit_state)

    def _apply_generation_progress_style(self, *, completed: bool) -> None:
        set_progress_bar_state(self._generation_progress, "complete" if completed else "active")

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if (
            event.type() in {QEvent.Type.PaletteChange, QEvent.Type.StyleChange}
            and hasattr(self, "_random_separation_row")
            and hasattr(self, "_generation_progress")
        ):
            self._style_random_mode_rows()
            self._apply_generation_progress_style(
                completed=self._generation_progress.value() >= self._generation_progress.maximum()
                and self._generation_progress.maximum() > 0
                and self._generation_progress.format() != "Ready"
            )
            # Stale-row foreground colours are palette-derived. set_sites now
            # skips rebuilds when rows are unchanged, so re-apply the styling on
            # a theme flip rather than relying on a table rebuild to refresh it.
            if hasattr(self, "_site_table"):
                self._apply_stale_row_styling()
            if hasattr(self, "_param_stack"):
                self._update_param_stack_height()

    def set_generation_busy(self, busy: bool, message: str = "Generating sites…") -> None:
        """Show or clear the generation progress indicator."""
        if busy:
            self._apply_generation_progress_style(completed=False)
            self._generation_progress.setRange(0, 0)
            self._generation_progress.setFormat(message)
        else:
            self._apply_generation_progress_style(completed=False)
            self._generation_progress.setRange(0, 1)
            self._generation_progress.setValue(0)
            self._generation_progress.setFormat(message or "Ready")
        self.set_generation_controls_enabled(not busy)

    def set_generation_controls_enabled(self, enabled: bool) -> None:
        """Enable the generation controls, or disable them and offer Cancel while a run is busy."""
        self._generate_btn.setEnabled(enabled)
        self._cancel_generation_btn.setVisible(not enabled)
        self._cancel_generation_btn.setEnabled(not enabled)
        self._generation_progress.setVisible(not enabled)
        self._cluster_btn.setEnabled(enabled and bool(self._selected_site_ids()))
        self._delete_btn.setEnabled(enabled and bool(self._selected_site_ids()))
        self._update_create_jobs_button_state()

    def set_generation_progress(
        self, generated: int, expected: int, message: str = "Generated %v/%m sites"
    ) -> None:
        """Show determinate generation progress as accepted muon-site count."""
        bounded_expected = max(int(expected), 1)
        bounded_generated = max(0, int(generated))
        if bounded_generated > bounded_expected:
            bounded_expected = bounded_generated
        self._apply_generation_progress_style(completed=bounded_generated >= bounded_expected)
        self._generation_progress.setRange(0, bounded_expected)
        self._generation_progress.setValue(min(bounded_generated, bounded_expected))
        self._generation_progress.setFormat(message)

    def set_random_muon_muon_distance(self, distance: float, *, emit_state: bool = True) -> None:
        """Reflect the random-generation spacing used by the service in the UI."""
        previous = self._random_min_muon_muon.blockSignals(True)
        self._random_min_muon_muon.setValue(float(distance))
        self._random_min_muon_muon.blockSignals(previous)
        if emit_state:
            self._emit_state()

    def _emit_generate(self) -> None:
        method = self._current_method()
        payload = self._collect_method_parameters(method)
        self.generate_requested.emit(method, payload)

    def _open_cluster_positions_dialog(self) -> None:
        site_rows = self._selected_site_rows()
        site_ids = self._selected_site_ids()
        if not site_ids:
            QMessageBox.information(
                self, "No positions selected", "Select one or more generated muon positions first."
            )
            return
        if (
            self._host_structure is not None
            and self._host_structure.lattice_vectors
            and self._host_structure.species
        ):
            symmetry = host_symmetry(self._host_structure)
            if symmetry.operation_count <= 1:
                if symmetry.symbol is None:
                    message = (
                        "Host symmetry could not be detected, so the host is treated as P1 "
                        "with no non-trivial symmetry operations to cluster positions."
                    )
                else:
                    message = (
                        "The active host structure has P1 symmetry, so there are no non-trivial "
                        "symmetry operations to cluster positions."
                    )
                QMessageBox.information(self, "Host has P1 symmetry", message)
                return

        expected_host_snapshot = host_geometry_snapshot(self._host_structure)
        dialog = _ClusterPositionsDialog(
            site_rows,
            self,
            host_structure=self._host_structure,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        if (
            expected_host_snapshot is not None
            and host_geometry_snapshot(self._host_structure) != expected_host_snapshot
        ):
            QMessageBox.information(
                self,
                "Host structure changed",
                "The active host structure changed while Cluster positions was open, so no "
                "positions were moved. Reopen Cluster positions… to cluster against the updated "
                "host structure.",
            )
            return
        payload: dict[str, Any] = {
            "site_ids": site_ids,
            "anchor_fractional": dialog.anchor_fractional(),
        }
        if expected_host_snapshot is not None:
            payload["expected_host_snapshot"] = expected_host_snapshot
        self.cluster_positions_requested.emit(payload)

    def _emit_delete_selected(self) -> None:
        site_ids = self._selected_site_ids()
        if site_ids:
            self.delete_candidates_requested.emit(site_ids)

    def _emit_create_jobs_selected(self) -> None:
        site_ids = self._selected_site_ids() or self._unstaged_active_host_site_ids()
        if site_ids:
            self.create_jobs_requested.emit(site_ids)

    def _clear_site_selection(self) -> None:
        self._site_table.clearSelection()
        self._sync_viewer_overlays()
        self._update_cluster_button_state()
        self._update_delete_button_state()
        self._update_create_jobs_button_state()

    def _deselect_site_row(self, row: int) -> None:
        for column in range(self._site_table.columnCount()):
            item = self._site_table.item(row, column)
            if item is not None:
                item.setSelected(False)
        self._sync_viewer_overlays()
        self._update_cluster_button_state()
        self._update_delete_button_state()
        self._update_create_jobs_button_state()

    def _toggle_uep_cluster_row(self, row: int) -> None:
        index = self._uep_cluster_table.model().index(row, 0)
        self._uep_cluster_table.selectionModel().select(
            index,
            QItemSelectionModel.SelectionFlag.Toggle | QItemSelectionModel.SelectionFlag.Rows,
        )
        self._sync_viewer_overlays()

    def _collect_method_parameters(self, method: str) -> dict[str, Any]:
        if method == "random":
            mode = "separation" if self._random_by_separation.isChecked() else "count"
            payload = {
                "selection_mode": mode,
                "min_muon_muon": self._random_min_muon_muon.value(),
                "min_muon_atom": self._random_min_muon_atom.value(),
                "max_attempts": self._random_max_attempts.value(),
                "include_symmetry_equivalents": True,
            }
            if mode == "count":
                payload["count"] = self._random_count.value()
            return payload
        if method == "near_element":
            return {
                "element": self._near_element.currentText().strip(),
                "strategy": "attached",
                "muons_per_atom": self._near_muons_per_atom.value(),
                "bond_distance": self._near_bond_distance.value(),
                "min_muon_atom": self._near_min_muon_atom.value(),
            }
        if method == "uep_clusters":
            return {"selections": self._selected_uep_cluster_rows()}
        return {
            "coord_system": self._manual_coord_system.currentText(),
            "x": self._manual_x.value(),
            "y": self._manual_y.value(),
            "z": self._manual_z.value(),
        }

    def _emit_state(self) -> None:
        if self._restoring_form_state:
            return
        self.form_state_changed.emit(self.collect_state())

    def collect_state(self) -> dict[str, Any]:
        """Collect all form values for project persistence."""
        return {
            "method": self._current_method(),
            "random": {
                "selection_mode": (
                    "separation" if self._random_by_separation.isChecked() else "count"
                ),
                "count": self._random_count.value(),
                "min_muon_muon": self._random_min_muon_muon.value(),
                "min_muon_atom": self._random_min_muon_atom.value(),
                "max_attempts": self._random_max_attempts.value(),
            },
            "near_element": {
                "element": self._near_element.currentText(),
                "muons_per_atom": self._near_muons_per_atom.value(),
                "bond_distance": self._near_bond_distance.value(),
                "min_muon_atom": self._near_min_muon_atom.value(),
            },
            "manual": {
                "coord_system": self._manual_coord_system.currentText(),
                "x": self._manual_x.value(),
                "y": self._manual_y.value(),
                "z": self._manual_z.value(),
            },
            "uep_clusters": {},
        }

    def set_form_state(self, state: dict[str, Any]) -> None:
        """Apply saved form values when a project is loaded."""
        if not state:
            with QSignalBlocker(self._random_max_attempts):
                self._random_max_attempts.setValue(DEFAULT_RANDOM_MAX_ATTEMPTS)
            self._random_advanced_toggle.setChecked(False)
            return

        random_state = state.get("random", {})
        near_state = state.get("near_element", {})
        manual_state = state.get("manual", {})

        self._restoring_form_state = True
        try:
            self._random_count.setValue(int(random_state.get("count", self._random_count.value())))
            self._random_min_muon_muon.setValue(
                float(random_state.get("min_muon_muon", self._random_min_muon_muon.value()))
            )
            self._random_min_muon_atom.setValue(
                float(random_state.get("min_muon_atom", self._random_min_muon_atom.value()))
            )
            max_attempts = int(random_state.get("max_attempts", DEFAULT_RANDOM_MAX_ATTEMPTS))
            self._random_max_attempts.setValue(max_attempts)
            self._random_advanced_toggle.setChecked(max_attempts != DEFAULT_RANDOM_MAX_ATTEMPTS)
            random_mode = (
                str(random_state.get("selection_mode", random_state.get("mode", "")))
                .strip()
                .lower()
            )
            if random_mode in {"count", "number", "target_count"}:
                self._random_by_count.setChecked(True)
            else:
                self._random_by_separation.setChecked(True)
            self._on_random_mode_changed()
        finally:
            self._restoring_form_state = False

        saved_element = str(near_state.get("element", self._near_element.currentText()))
        if saved_element and self._near_element.findText(saved_element) < 0:
            self._near_element.addItem(saved_element)
        self._near_element.setCurrentText(saved_element)
        self._near_muons_per_atom.setValue(
            int(
                near_state.get(
                    "muons_per_atom",
                    near_state.get(
                        "max_candidates_per_atom",
                        near_state.get("count", self._near_muons_per_atom.value()),
                    ),
                )
            )
        )
        self._near_bond_distance.setValue(
            float(
                near_state.get(
                    "bond_distance", near_state.get("shell_min", self._near_bond_distance.value())
                )
            )
        )
        self._near_min_muon_atom.setValue(
            float(near_state.get("min_muon_atom", self._near_min_muon_atom.value()))
        )

        self._manual_coord_system.setCurrentText(
            str(manual_state.get("coord_system", self._manual_coord_system.currentText()))
        )
        self._manual_x.setValue(float(manual_state.get("x", self._manual_x.value())))
        self._manual_y.setValue(float(manual_state.get("y", self._manual_y.value())))
        self._manual_z.setValue(float(manual_state.get("z", self._manual_z.value())))

        method = str(state.get("method", "random"))
        self._set_current_method(method)
        self._on_method_changed()

    def set_sites(
        self,
        rows: list[dict[str, Any]],
        groups: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        """Render generated sites in the table, under one header row per generation run.

        Each of ``groups`` has a ``title`` (the header row's text), a
        ``description`` (the sentence ``Copy description`` copies) and the
        ``site_ids`` of its rows, in order. A group with none of ``rows`` gets
        no header; rows in no group follow the groups without one.

        Skips the full table rebuild (and the overlay resync it triggers) when
        the row and group payloads are unchanged. They are plain dicts, so an
        ``==`` compare against the stored copy is exact and cheap. Skipping the
        rebuild also preserves the user's current row selection across
        dashboard flushes, which the rebuild would otherwise clear. Stale-row
        styling depends on the active host, not on the rows, and is re-applied
        by :meth:`set_active_host` whenever the host changes, so it is safe to
        skip here when the rows themselves have not changed.
        """
        group_list = [dict(group) for group in groups or ()]
        if rows == self._site_rows and group_list == self._site_groups:
            return
        warnings = list(
            dict.fromkeys(
                str(row["coordinate_warning"]) for row in rows if row.get("coordinate_warning")
            )
        )
        self._coordinate_warning.setText("\n".join(warnings))
        self._coordinate_warning.setVisible(bool(warnings))
        self._site_rows = [dict(row) for row in rows]
        self._site_groups = group_list
        self._site_table.clearSpans()
        self._site_table.setRowCount(0)
        rows_by_id = {str(row.get("id", "")): row for row in self._site_rows}
        placed: set[str] = set()
        for group in self._site_groups:
            members = [
                rows_by_id[str(site_id)]
                for site_id in group.get("site_ids", [])
                if str(site_id) in rows_by_id and str(site_id) not in placed
            ]
            if not members:
                continue
            self._insert_run_header(group)
            for row_data in members:
                placed.add(str(row_data.get("id", "")))
                self._insert_site_row(row_data)
        for row_data in self._site_rows:
            if str(row_data.get("id", "")) not in placed:
                self._insert_site_row(row_data)
        self._apply_stale_row_styling()
        self._update_delete_button_state()
        self._update_cluster_button_state()
        self._update_create_jobs_button_state()
        self._sync_viewer_overlays()

    def _insert_run_header(self, group: dict[str, Any]) -> None:
        """Add a header row, spanning the table, that states one generation run's parameters."""

        row = self._site_table.rowCount()
        self._site_table.insertRow(row)
        item = QTableWidgetItem(str(group.get("title", "")))
        # Enabled but not selectable: selecting starts never selects a header.
        item.setFlags(Qt.ItemFlag.ItemIsEnabled)
        item.setData(_RUN_GROUP_ROLE, group)
        item.setToolTip(str(group.get("description", "")))
        font = item.font()
        font.setBold(True)
        item.setFont(font)
        self._site_table.setItem(row, 0, item)
        self._site_table.setSpan(row, 0, 1, self._site_table.columnCount())

    def _insert_site_row(self, row_data: dict[str, Any]) -> None:
        row = self._site_table.rowCount()
        self._site_table.insertRow(row)
        for column, value in enumerate(
            [
                str(row_data.get("label", "")),
                self._display_generation_method(row_data.get("method", "")),
                self._display_site_status(
                    row_data.get("status", ""),
                    row_data.get("staged_charge_states", ()),
                ),
            ]
        ):
            item = QTableWidgetItem(value)
            item.setData(Qt.ItemDataRole.UserRole, row_data)
            self._site_table.setItem(row, column, item)
        frac = row_data.get("fractional", [0.0, 0.0, 0.0])
        for offset, value in enumerate(frac[:3], start=3):
            item = QTableWidgetItem(f"{float(value):.4f}")
            item.setData(Qt.ItemDataRole.UserRole, row_data)
            self._site_table.setItem(row, offset, item)

    def run_header_titles(self) -> list[str]:
        """Return the header line of each generation run shown in the table, in order."""

        titles: list[str] = []
        for row in range(self._site_table.rowCount()):
            item = self._site_table.item(row, 0)
            group = item.data(_RUN_GROUP_ROLE) if item is not None else None
            if isinstance(group, dict):
                titles.append(str(group.get("title", "")))
        return titles

    def _open_site_table_menu(self, position: QPoint) -> None:
        """Offer ``Copy description`` on a generation run's header row."""

        item = self._site_table.item(self._site_table.rowAt(position.y()), 0)
        group = item.data(_RUN_GROUP_ROLE) if item is not None else None
        if not isinstance(group, dict):
            return
        description = str(group.get("description", ""))
        menu = QMenu(self)
        action = menu.addAction(COPY_RUN_DESCRIPTION_TEXT)
        action.setEnabled(bool(description))
        action.triggered.connect(
            lambda _checked=False, text=description: QApplication.clipboard().setText(text)
        )
        menu.exec(self._site_table.viewport().mapToGlobal(position))

    def _apply_stale_row_styling(self) -> None:
        """Dim rows whose source_structure_id doesn't match the active host."""
        active_host_id = str(self._active_host.id) if self._active_host is not None else None
        muted_color = self.palette().color(self.palette().ColorRole.PlaceholderText)
        default_color = self.palette().color(self.palette().ColorRole.Text)
        for row in range(self._site_table.rowCount()):
            item0 = self._site_table.item(row, 0)
            if item0 is None:
                continue
            row_data = item0.data(Qt.ItemDataRole.UserRole)
            if not isinstance(row_data, dict):
                # A generation run's header row.
                continue
            source_id = str(row_data.get("source_structure_id", ""))
            stale = active_host_id is not None and source_id and source_id != active_host_id
            for col in range(self._site_table.columnCount()):
                item = self._site_table.item(row, col)
                if item is None:
                    continue
                item.setForeground(muted_color if stale else default_color)
                if col == 0 and stale:
                    original_label = str(row_data.get("label", ""))
                    if not original_label.endswith(" (stale)"):
                        item.setText(original_label + " (stale)")
                    item.setToolTip(
                        "Generated for a different host structure. Regenerate or switch active host."
                    )
                elif col == 0:
                    item.setText(str(row_data.get("label", "")))
                    item.setToolTip(str(row_data.get("coordinate_warning", "")))

    def select_site_ids(self, site_ids: list[str]) -> None:
        """Restore selection for generated-site table rows by id."""
        wanted = {str(site_id).strip() for site_id in site_ids if str(site_id).strip()}
        if not wanted:
            self._clear_site_selection()
            return

        selection_model = self._site_table.selectionModel()
        previous = self._site_table.blockSignals(True)
        self._site_table.clearSelection()
        for row in range(self._site_table.rowCount()):
            item = self._site_table.item(row, 0)
            payload = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
            if not isinstance(payload, dict):
                continue
            raw_id = str(payload.get("id", "")).strip()
            if raw_id not in wanted:
                continue
            index = self._site_table.model().index(row, 0)
            selection_model.select(
                index,
                QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
            )
        self._site_table.blockSignals(previous)
        self._sync_viewer_overlays()
        self._update_cluster_button_state()
        self._update_delete_button_state()
        self._update_create_jobs_button_state()

    def set_active_host(self, structure: Structure | None) -> None:
        """Store the active host and re-apply stale-row styling."""
        self._active_host = structure
        self._apply_stale_row_styling()
        self._update_create_jobs_button_state()

    def set_host_structure(self, structure: Structure | None) -> None:
        """Render the active host structure in the preview viewer.

        No-op (beyond storing the reference) when nothing the viewer draws has
        changed since the last render (``ViewerStructureCheck``), so a dashboard
        flush does not rebuild the scene. A spin edit hands the viewer the new
        spins (drawn in place while it shows, once on show otherwise) and keeps
        the user's Spins choice; another property edit reloads the viewer keeping
        the camera and markers; a new geometry reloads it, the element list and
        the markers.
        """
        change = self._viewer_check.change(structure)
        self._host_structure = structure
        self._update_create_jobs_button_state()
        if change.unchanged:
            return
        if change.spins_only:
            self._viewer.set_spins(
                viewer_atomic_spins(structure), keep_spins_choice=change.had_spins
            )
            self._viewer_check.remember(structure)
            return
        if not change.geometry:
            with self._viewer.batch_update():
                self._viewer.set_structure_preserving_view(structure)
                self._sync_viewer_overlays()
            self._viewer_check.remember(structure)
            return
        current = self._near_element.currentText()
        elements = sorted(
            {
                str(symbol).strip()
                for symbol in (structure.species if structure else [])
                if str(symbol).strip()
            }
        )
        previous = self._near_element.blockSignals(True)
        self._near_element.clear()
        self._near_element.addItems(elements)
        if current and self._near_element.findText(current) >= 0:
            self._near_element.setCurrentText(current)
        elif elements:
            self._near_element.setCurrentIndex(0)
        self._near_element.blockSignals(previous)
        with self._viewer.batch_update():
            self._viewer.set_structure(structure)
            self._sync_random_count_spacing(emit_state=False)
            self._sync_viewer_overlays()
        self._viewer_check.remember(structure)

    def setVisible(self, visible: bool) -> None:  # noqa: N802 - Qt API naming.
        if visible and not self.isVisible():
            # The host is edited in place (spins on Host Structure) without a
            # refresh of this page; checking it before the viewer shows lets its
            # first draw use the edit.
            self.set_host_structure(self._host_structure)
        super().setVisible(visible)

    def set_uep_cluster_sources(self, rows: list[dict[str, Any]]) -> None:
        """Render available clustered UEP results that can become generated sites.

        Skips the table rebuild and overlay resync when the row payloads are
        unchanged (see :meth:`set_sites` for the rationale); the rows are plain
        dicts compared by value.
        """
        if rows == self._uep_cluster_rows:
            return
        self._uep_cluster_rows = [dict(row) for row in rows]
        self._uep_cluster_table.setRowCount(0)
        for row_data in self._uep_cluster_rows:
            row = self._uep_cluster_table.rowCount()
            self._uep_cluster_table.insertRow(row)
            frac = row_data.get("fractional_position", row_data.get("fractional", [0.0, 0.0, 0.0]))
            values = [
                row_data.get("source_job_label", ""),
                row_data.get("cluster_index", ""),
                row_data.get("cluster_size", ""),
                self._format_optional_float(row_data.get("classical_energy_ev")),
                f"{float(frac[0]):.4f}",
                f"{float(frac[1]):.4f}",
                f"{float(frac[2]):.4f}",
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setData(Qt.ItemDataRole.UserRole, row_data)
                self._uep_cluster_table.setItem(row, column, item)
        self._sync_viewer_overlays()

    def _selected_uep_cluster_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        seen: set[int] = set()
        for item in self._uep_cluster_table.selectedItems():
            row_index = item.row()
            if row_index in seen:
                continue
            seen.add(row_index)
            payload = item.data(Qt.ItemDataRole.UserRole)
            if isinstance(payload, dict):
                rows.append(dict(payload))
        return rows

    @staticmethod
    def _format_optional_float(value: object) -> str:
        if value is None or value == "":
            return ""
        try:
            return f"{float(value):.6g}"
        except (TypeError, ValueError):
            return ""

    @staticmethod
    def _display_site_status(status: object, staged_charge_states: Sequence[object] = ()) -> str:
        value = str(status or "").strip().lower()
        if value == "relaxed":
            return "Relaxed"
        normalized_charges = {
            canonical_charge_state(str(item))
            for item in (staged_charge_states or ())
            if item is not None and str(item).strip()
        }
        ordered_charges = [charge for charge in _CHARGE_STATE_ORDER if charge in normalized_charges]
        if ordered_charges:
            badges = ", ".join(CHARGE_STATE_BADGES[charge] for charge in ordered_charges)
            return f"Staged ({badges})"
        if not value:
            return ""
        labels = {
            "candidate": "Generated",
            "generated": "Generated",
            "staged": "Staged",
            "relaxed": "Relaxed",
        }
        return labels.get(value, value.replace("_", " ").capitalize())

    @staticmethod
    def _display_generation_method(method: object) -> str:
        value = str(method or "").strip()
        if not value:
            return ""
        labels = {
            "random": "Random",
            "near_element": "Near element",
            "manual": "Manual",
            "uep_cluster": "UEP site",
            "uep_cluster_member": "UEP site",
            "uep_batch_cluster": "UEP site",
            "uep_clusters": "UEP site",
            "imported_legacy": "Imported",
        }
        return labels.get(value, value.replace("_", " ").capitalize())

    def _cartesian_from_row(self, row_data: dict[str, Any]) -> list[float] | None:
        cartesian = row_data.get("cartesian_position", row_data.get("cartesian"))
        if isinstance(cartesian, (list, tuple)) and len(cartesian) == 3:
            return [float(value) for value in cartesian]
        fractional = row_data.get("fractional_position", row_data.get("fractional"))
        if (
            self._host_structure is not None
            and isinstance(fractional, (list, tuple))
            and len(fractional) == 3
        ):
            return lattice_frac_to_cart(
                [float(value) for value in fractional], self._host_structure.lattice_vectors
            )
        return None

    def _selected_site_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        seen: set[int] = set()
        for item in self._site_table.selectedItems():
            row_index = item.row()
            if row_index in seen:
                continue
            seen.add(row_index)
            payload = item.data(Qt.ItemDataRole.UserRole)
            if isinstance(payload, dict):
                rows.append(dict(payload))
        return rows

    def _selected_site_ids(self) -> list[str]:
        ids: list[str] = []
        seen: set[str] = set()
        for row_data in self._selected_site_rows():
            raw_id = str(row_data.get("id", "")).strip()
            if raw_id and raw_id not in seen:
                seen.add(raw_id)
                ids.append(raw_id)
        return ids

    def _update_delete_button_state(self) -> None:
        self._delete_btn.setEnabled(
            self._generate_btn.isEnabled() and bool(self._selected_site_ids())
        )

    def _update_cluster_button_state(self) -> None:
        self._cluster_btn.setEnabled(
            self._generate_btn.isEnabled() and bool(self._selected_site_ids())
        )

    def _active_host_site_rows(self) -> list[dict[str, Any]]:
        active_host = self._active_host or self._host_structure
        if active_host is None:
            return []
        active_host_id = str(active_host.id)
        rows: list[dict[str, Any]] = []
        for row in range(self._site_table.rowCount()):
            item = self._site_table.item(row, 0)
            payload = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
            if not isinstance(payload, dict):
                continue
            source_id = str(payload.get("source_structure_id", "") or "").strip()
            if source_id != active_host_id:
                continue
            rows.append(payload)
        return rows

    def _unstaged_active_host_site_ids(self) -> list[str]:
        ids: list[str] = []
        seen: set[str] = set()
        for payload in self._active_host_site_rows():
            raw_id = str(payload.get("id", "")).strip()
            if not raw_id or raw_id in seen:
                continue
            status = str(payload.get("status", "")).strip().lower()
            staged_charges = payload.get("staged_charge_states", ())
            if status not in {"generated", "candidate"} or staged_charges:
                continue
            seen.add(raw_id)
            ids.append(raw_id)
        return ids

    def _update_create_jobs_button_state(self) -> None:
        selected = self._selected_site_ids()
        controls_enabled = self._generate_btn.isEnabled()
        if selected:
            self._create_jobs_btn.setText(CREATE_JOBS_SELECTED_TEXT)
            self._create_jobs_btn.setAccessibleName(CREATE_JOBS_SELECTED_TEXT)
            self._create_jobs_btn.setToolTip(
                f"Create muon relaxation jobs from {plural(len(selected), 'selected position')}."
            )
            self._create_jobs_btn.setEnabled(controls_enabled)
            return
        unstaged = self._unstaged_active_host_site_ids()
        self._create_jobs_btn.setText(CREATE_JOBS_ALL_TEXT)
        self._create_jobs_btn.setAccessibleName(CREATE_JOBS_ALL_TEXT)
        if unstaged:
            self._create_jobs_btn.setToolTip(
                f"Create muon relaxation jobs for all {plural(len(unstaged), 'unstaged position')} "
                "on the active host."
            )
            self._create_jobs_btn.setEnabled(controls_enabled)
            return
        if self._active_host_site_rows():
            self._create_jobs_btn.setToolTip(
                "All positions for the active host are already staged. "
                "Select rows to stage them in another charge state."
            )
        else:
            self._create_jobs_btn.setToolTip("Generate initial muon positions first.")
        self._create_jobs_btn.setEnabled(False)

    def _manual_preview_row(self) -> dict[str, Any] | None:
        if self._host_structure is None:
            return None
        values = [self._manual_x.value(), self._manual_y.value(), self._manual_z.value()]
        if self._manual_coord_system.currentText() == "cartesian":
            return {"cartesian": values}
        return {"fractional": values}

    def _redraw_manual_marker(self) -> None:
        self._sync_viewer_overlays(keep_in_view=False)

    def _sync_viewer_overlays(self, *, keep_in_view: bool = True) -> None:
        if self._host_structure is None:
            return
        method = self._current_method()
        rows = self._selected_site_rows()
        if method == "uep_clusters":
            rows.extend(self._selected_uep_cluster_rows())
        elif method == "manual":
            manual_row = self._manual_preview_row()
            if manual_row is not None:
                rows.append(manual_row)
        placed = [
            (cart, row.get("id"))
            for row in rows
            if (cart := self._cartesian_from_row(row)) is not None
        ]
        positions = [cart for cart, _site_id in placed]
        if not positions:
            self._viewer.set_point_overlays([])
            return
        self._viewer.set_point_overlays(
            [
                {
                    "positions": positions,
                    "colors": STRUCTURE_OVERLAY_COLOURS.muon,
                    "radii": [MUON_VIEWER_RADIUS_ANG] * len(positions),
                    "alpha": 0.96,
                    "sources": [
                        ("muon_site", str(site_id)) if site_id else None
                        for _cart, site_id in placed
                    ],
                }
            ]
        )
        if keep_in_view:
            # A zoom or pan the user made stays while it shows every marked site.
            self._viewer.keep_in_view(positions)
