"""Three-stage modal configuration dialog for Polarisation simulations.

Provides :class:`PolarisationConfigureDialog`, used for creating new
polarisation simulations and editing existing ones across three clickable
stages:

1. **Field sources**: 6-column weighted source picker with live normalised
   percentage shares and provenance/legacy warnings.
2. **Experiment**: laboratory-frame geometry (ZF/LF/TF), scalar applied field
   along the beam, sample type (polycrystal or single crystal), and crystal
   orientation vectors with a live plain-English lab-frame summary.
3. **Relaxation and window**: static nuclear dipolar field inclusion with
   cached per-source width summaries, mutually exclusive dynamics selection
   with live grain-field isotropy warnings, end time with automatic-numerics
   guidance, and an optional simulation label.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import math
from typing import Literal

import numpy as np
from PySide6.QtCore import QLocale, QSignalBlocker, Qt
from PySide6.QtGui import QCloseEvent, QDoubleValidator
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mufinder.app import workflow_table_utils
from mufinder.app.decimal_input import VectorInput
from mufinder.app.eliding_label import ElidingLabel
from mufinder.app.result_notes import older_method_results_note, unrelaxed_results_note
from mufinder.app.screen_utils import clamped_size
from mufinder.app.table_keyboard import keep_tab_on_chosen_option, set_screen_tab_order
from mufinder.app.theme import (
    SPACING,
    card_margins,
    controls_scroll_area,
    form_spacing,
    page_margins,
    refresh_widget_style,
    style_hint_text,
    style_inline_group,
    style_tab_widget,
    style_warning_text,
)
from mufinder.app.workflow_table_utils import (
    apply_padded_table_rows,
    create_workflow_table,
    distribute_spare_column_width,
    name_row_control,
    set_header_tooltips,
    set_workflow_table_item,
)
from mufinder.domain.models import Structure
from mufinder.domain.text import plural
from mufinder.science.nuclear_relaxation import (
    NuclearRelaxationError,
    NuclearSigmaSummary,
    isotopes_for_element,
    nuclear_sigma_summary,
    structure_to_atoms,
)
from mufinder.science.polarisation import FieldResult, PolarisationError
from mufinder.science.polarisation_simulation import (
    DynamicsModel,
    PolarisationGeometry,
    PolarisationSettings,
    crystal_rotation_from_beam,
    dynamics_supported,
)
from mufinder.services.magnetic_field_results import (
    MAGNETIC_FIELD_RESULT_TYPE,
    OLDER_METHOD_RESULTS_NOTE,
    canonical_magnetic_field_owner,
    field_result_uses_older_method,
    magnetic_field_owner_form,
    magnetic_field_owner_model,
    magnetic_field_result,
    owner_host_moments_moved,
)
from mufinder.services.polarisation_simulations import (
    FieldSource,
    SimulationSource,
    default_simulation_title,
    field_results_for_source,
    field_sources,
    format_experiment_summary,
    format_relaxation_summary,
    sources_applied_field_summary,
    sources_grain_isotropy_warning,
)
from mufinder.services.project_document import ProjectDocument, active_host_structure

SubmitMode = Literal["create", "update", "save_as_new"]

_OWNER_ROLE = int(Qt.ItemDataRole.UserRole) + 1
_DEFAULT_APPLIED_FIELD_MT = 100.0
_MAX_INLINE_SHARE_SOURCES = 3
_DEFAULT_BEAM_UVW: tuple[float, float, float] = (0.0, 0.0, 1.0)
_DEFAULT_SPIN_UVW: tuple[float, float, float] = (1.0, 0.0, 0.0)
_AUTOMATIC_NUMERICS_CAPTION = (
    "Time grid, powder sphere quadrature, exact dynamics, and ×4 zero-padded "
    "baseline-subtracted spectra are chosen automatically."
)
_STRONG_COLLISION_UNAVAILABLE_TEXT = (
    "Strong-collision dynamics require a polycrystal in zero field or longitudinal field."
)
_STRONG_COLLISION_AUTO_SWITCHED_TEXT = (
    "Switched dynamics to 'None (static)': strong-collision dynamics require a polycrystal "
    "in zero field or longitudinal field."
)

_SOURCE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("Use", "Include this field calculation in the simulation."),
    ("Field calculation", "Completed field calculation from Magnetic Fields."),
    ("Site", "Muon stopping site and fractional coordinates."),
    ("Magnetic structure", "Magnetic structure used for this field calculation."),
    ("|B| (T)", "Calculated local field magnitude or distribution summary in tesla."),
    ("Weight", "Relative weight shared equally among the source's equivalent sites."),
)
_USE_COL, _CALC_COL, _SITE_COL, _STRUCT_COL, _FIELD_COL, _WEIGHT_COL = range(6)


def _applied_field_text(value: float) -> str:
    return "0" if value == 0.0 else f"{float(value):.15g}"


def _format_uvw(vector: tuple[float, float, float]) -> str:
    return f"[{vector[0]:g} {vector[1]:g} {vector[2]:g}]"


def _format_share_percent(weight: float, total_weight: float) -> str:
    pct = 100.0 * weight / total_weight if total_weight > 0.0 else 0.0
    if abs(pct - round(pct)) < 0.05:
        return f"{round(pct):.0f}%"
    return f"{pct:.1f}%"


def _bounded_items_text(
    items: Sequence[str], *, limit: int = _MAX_INLINE_SHARE_SOURCES
) -> tuple[str, str]:
    """Return ``(inline_text, full_text)`` capping inline items to ``limit`` plus ``+ N more``."""

    full = ", ".join(items)
    if len(items) <= limit:
        return full, full
    shown = ", ".join(items[:limit])
    return f"{shown}, + {len(items) - limit} more", full


def _resolve_host_nuclear_error(host: Structure | None, *, has_document: bool) -> str | None:
    """Fast host nuclear-isotope check (zero lattice sums)."""

    if host is None:
        if has_document:
            return "Nuclear dipolar fields require an active host structure."
        return None
    try:
        atoms = structure_to_atoms(host, skip_muon=True)
        for symbol in sorted(set(atoms.get_chemical_symbols())):
            isotopes_for_element(symbol)
    except NuclearRelaxationError as exc:
        message = str(exc).strip()
        return message if message.endswith(".") else f"{message}."
    return None


def _format_sigma_value(value: float, value_range: tuple[float, float]) -> str:
    lo, hi = value_range
    if hi - lo > 1e-3 * max(1.0, hi):
        return f"{lo:.3g}–{hi:.3g} μs⁻¹"
    return f"{value:.3g} μs⁻¹"


def _rate_spinbox(tooltip: str, accessible_name: str, parent: QWidget) -> QDoubleSpinBox:
    spin = QDoubleSpinBox(parent)
    spin.setRange(0.0, 1_000.0)
    spin.setDecimals(4)
    spin.setSingleStep(0.1)
    spin.setSuffix(" μs⁻¹")
    spin.setFixedWidth(138)
    spin.setToolTip(tooltip)
    spin.setAccessibleName(accessible_name)
    return spin


class PolarisationConfigureDialog(QDialog):
    """Modal 3-stage configuration dialog for creating or editing a polarisation simulation."""

    _FLEX_COLUMN_WEIGHTS = {
        _CALC_COL: 3,
        _SITE_COL: 4,
        _STRUCT_COL: 2,
        _FIELD_COL: 2,
    }
    _STARTING_COLUMN_WIDTHS = {
        _CALC_COL: 108,
        _SITE_COL: 128,
        _STRUCT_COL: 124,
        _FIELD_COL: 70,
    }
    _WEIGHT_COLUMN_WIDTH = 104

    def __init__(
        self,
        document: ProjectDocument | None = None,
        *,
        sources: Sequence[FieldSource] | None = None,
        host: Structure | None = None,
        lattice_vectors: Sequence[Sequence[float]] | None = None,
        field_results_by_source: Mapping[str, Sequence[FieldResult]] | None = None,
        older_method_source_ids: Iterable[str] | None = None,
        initial_sources: Sequence[SimulationSource] | None = None,
        selected_source_ids: Sequence[str] | None = None,
        weights: Mapping[str, float] | None = None,
        settings: PolarisationSettings | None = None,
        title: str = "",
        edit_mode: bool = False,
        edit_label: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._document = document
        self._edit_mode = bool(edit_mode)
        self._submit_mode: SubmitMode = "update" if self._edit_mode else "create"
        self._sources: list[FieldSource] = (
            list(sources)
            if sources is not None
            else (field_sources(document) if document is not None else [])
        )
        self._sources_by_owner: dict[str, FieldSource] = {
            source.owner: source for source in self._sources
        }
        self._host: Structure | None = (
            host
            if host is not None
            else (active_host_structure(document) if document is not None else None)
        )
        raw_lattice = (
            lattice_vectors
            if lattice_vectors is not None
            else (
                self._host.lattice_vectors
                if self._host is not None and self._host.lattice_vectors
                else None
            )
        )
        self._lattice_vectors: tuple[tuple[float, float, float], ...] | None = (
            tuple((float(row[0]), float(row[1]), float(row[2])) for row in raw_lattice)
            if raw_lattice is not None and len(raw_lattice) == 3
            else None
        )
        self._field_results_cache: dict[str, tuple[FieldResult, ...]] = {}
        if field_results_by_source is not None:
            for owner, results in field_results_by_source.items():
                self._field_results_cache[self._canonical_owner(owner)] = tuple(results)

        self._older_method_owners = self._resolve_older_method_owners(older_method_source_ids)
        self._host_nuclear_error: str | None = _resolve_host_nuclear_error(
            self._host, has_document=self._document is not None
        )
        self._nuclear_summary_cache: dict[tuple[str, str], NuclearSigmaSummary | str] = {}
        self._nuclear_errors_by_source: dict[tuple[str, str], str] = {}
        self._isotropy_cache_key: tuple[object, ...] | None = None
        self._isotropy_warning_cached: str | None = None
        self._strong_auto_switched = False
        self._stage2_auto_switch_notice_visible = False
        self._discard_confirmed = False
        self._closing = False
        self._updating = False

        initial_settings = settings if settings is not None else PolarisationSettings()
        self._previous_geometry: PolarisationGeometry = initial_settings.geometry
        self._has_applied_field_value: bool = (
            initial_settings.geometry != "zero_field" or initial_settings.applied_field_mT > 0.0
        )
        self._last_valid_settings: PolarisationSettings = initial_settings

        initial_checked, initial_weights, self._missing_source_names = (
            self._resolve_initial_selection(initial_sources, selected_source_ids, weights)
        )

        if self._edit_mode:
            title_label = (edit_label if edit_label is not None else title).strip()
            self.setWindowTitle(
                f"Configure polarisation simulation — {title_label}"
                if title_label
                else "Configure polarisation simulation"
            )
        else:
            self.setWindowTitle("New polarisation simulation")
        self.resize(clamped_size(self, 820, 600))
        self.setMinimumSize(648, 480)

        root = QVBoxLayout(self)
        root.setContentsMargins(page_margins())
        root.setSpacing(form_spacing())

        self._tabs = QTabWidget(self)
        style_tab_widget(self._tabs)
        self._tabs.setAccessibleName("Polarisation simulation stages")
        self._stage1_page = self._build_stage1_sources(initial_checked, initial_weights)
        self._stage2_scroll, self._stage2_content = self._build_stage2_experiment()
        self._stage3_scroll, self._stage3_content = self._build_stage3_relaxation()
        self._tabs.addTab(self._stage1_page, "1. Field sources")
        self._tabs.addTab(self._stage2_scroll, "2. Experiment")
        self._tabs.addTab(self._stage3_scroll, "3. Relaxation and window")
        root.addWidget(self._tabs, 1)

        self._summary_label = ElidingLabel("", self)
        self._summary_label.setAccessibleName("Simulation summary")
        style_hint_text(self._summary_label)
        root.addWidget(self._summary_label)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(SPACING.sm)

        self._back_button = QPushButton("← Back", self)
        self._back_button.setAutoDefault(False)
        self._back_button.setToolTip("Go to the previous stage.")
        self._back_button.clicked.connect(self._go_back)
        footer.addWidget(self._back_button)

        self._next_button = QPushButton("Next →", self)
        self._next_button.setAutoDefault(False)
        self._next_button.setToolTip("Go to the next stage.")
        self._next_button.clicked.connect(self._go_next)
        footer.addWidget(self._next_button)

        footer.addStretch(1)

        self._button_box = QDialogButtonBox(self)
        self._cancel_button = self._button_box.addButton(QDialogButtonBox.StandardButton.Cancel)
        self._cancel_button.setAccessibleName("Cancel")
        self._cancel_button.setAutoDefault(False)
        self._save_as_new_button: QPushButton | None = None
        if self._edit_mode:
            self._save_as_new_button = self._button_box.addButton(
                "Save as new", QDialogButtonBox.ButtonRole.ActionRole
            )
            self._save_as_new_button.setAccessibleName("Save as new")
            self._save_as_new_button.setAutoDefault(False)
            self._save_as_new_button.setToolTip(
                "Create a new polarisation simulation with these settings without modifying "
                "the original."
            )
            self._save_as_new_button.clicked.connect(self._on_save_as_new)
        primary_label = "Update simulation" if self._edit_mode else "Simulate"
        self._primary_button = self._button_box.addButton(
            primary_label, QDialogButtonBox.ButtonRole.AcceptRole
        )
        self._primary_button.setAccessibleName(primary_label)
        self._primary_button.setDefault(True)
        self._button_box.accepted.connect(self._on_primary_submit)
        self._button_box.rejected.connect(self.reject)
        footer.addWidget(self._button_box)
        root.addLayout(footer)

        self._apply_initial_settings(initial_settings, title=title)
        self._connect_signals()
        self._sync_navigation()
        self._refresh_all(update_tab_order=False)
        self._initial_snapshot = self._draft_snapshot()
        set_screen_tab_order(self)

    # ------------------------------------------------------------------ public API

    def selected_sources(self) -> list[tuple[FieldSource, float]]:
        """Return ticked ``(FieldSource, weight)`` pairs in table order."""

        selected: list[tuple[FieldSource, float]] = []
        for row in range(self._sources_table.rowCount()):
            item = self._sources_table.item(row, _USE_COL)
            if item is None or item.checkState() != Qt.CheckState.Checked:
                continue
            owner = str(item.data(_OWNER_ROLE) or "")
            source = self._sources_by_owner.get(owner)
            if source is None:
                continue
            weight_widget = self._sources_table.cellWidget(row, _WEIGHT_COL)
            weight = (
                float(weight_widget.value()) if isinstance(weight_widget, QDoubleSpinBox) else 1.0
            )
            selected.append((source, weight))
        return selected

    def simulation_sources(self) -> list[SimulationSource]:
        """Return ticked sources as :class:`SimulationSource` entries for the service layer."""

        return [
            SimulationSource(source.owner, source.record_id, source.title, weight)
            for source, weight in self.selected_sources()
        ]

    def selected_source_ids(self) -> list[str]:
        """Return ticked source owner identifiers in table order."""

        return [source.owner for source, _weight in self.selected_sources()]

    def source_weights(self) -> dict[str, float]:
        """Return ``{owner: weight}`` for ticked field sources."""

        return {source.owner: weight for source, weight in self.selected_sources()}

    def settings(self) -> PolarisationSettings:
        """Return validated :class:`PolarisationSettings`; raises on invalid inputs."""

        geometry = self._selected_geometry()
        polycrystalline = self._is_polycrystalline()
        applied_mT = 0.0 if geometry == "zero_field" else self._parse_applied_field_mT()
        if geometry != "zero_field" and applied_mT == 0.0:
            summary = sources_applied_field_summary([s for s, _ in self.selected_sources()])
            if summary.status == "mixed":
                raise ValueError(
                    "Selected field calculations carry different legacy applied fields; "
                    "enter a positive applied field in mT."
                )
            if summary.status == "none":
                raise ValueError("Enter a positive applied field in mT.")

        along_beam = self._direction_value(
            "Crystal [uvw] along beam",
            self._along_beam,
            strict=not polycrystalline,
            default=_DEFAULT_BEAM_UVW,
        )
        along_spin = self._direction_value(
            "Crystal [uvw] along spin",
            self._along_spin,
            strict=(not polycrystalline and geometry == "transverse"),
            default=_DEFAULT_SPIN_UVW,
        )
        if not polycrystalline and geometry == "transverse":
            lattice = (
                self._lattice_vectors
                if self._lattice_vectors is not None
                else np.eye(3, dtype=float)
            )
            try:
                crystal_rotation_from_beam(lattice, along_beam, along_spin)
            except PolarisationError as exc:
                raise PolarisationError(
                    "Crystal [uvw] along beam and [uvw] along spin must not be parallel."
                ) from exc

        dynamics_model = self._selected_dynamics_model()
        if dynamics_model == "strong_collision" and not dynamics_supported(
            geometry, polycrystalline
        ):
            dynamics_model = "none"
        sigma = float(self._sigma_spin.value()) if dynamics_model == "phenomenological" else 0.0
        lambda_z = (
            float(self._lambda_z_spin.value()) if dynamics_model == "phenomenological" else 0.0
        )
        collision_rate = (
            float(self._collision_rate_spin.value())
            if dynamics_model == "strong_collision"
            else 0.0
        )
        return PolarisationSettings(
            geometry=geometry,
            applied_field_mT=applied_mT,
            polycrystalline=polycrystalline,
            crystal_along_beam_uvw=along_beam,
            crystal_along_spin_uvw=along_spin,
            include_nuclear_fields=self._include_nuclear_check.isChecked(),
            dynamics_model=dynamics_model,
            lambda_z_per_us=lambda_z,
            sigma_per_us=sigma,
            collision_rate_per_us=collision_rate,
            end_time_us=float(self._end_time_spin.value()),
        )

    def raw_title(self) -> str:
        """Return the trimmed user-entered label text, or ``""`` when left blank."""

        return self._label_edit.text().strip()

    def title(self) -> str:
        """Return the entered label, or the automatic default simulation title."""

        entered = self.raw_title()
        return entered if entered else self._default_title()

    def submit_mode(self) -> SubmitMode:
        """Return the chosen submit action (``"create"``, ``"update"``, or ``"save_as_new"``)."""

        return self._submit_mode

    def current_stage(self) -> int:
        """Return the active stage index (0, 1, or 2)."""

        return int(self._tabs.currentIndex())

    def set_current_stage(self, index: int) -> None:
        """Switch to stage ``index`` (clamped to ``0..2``)."""

        clamped = max(0, min(self._tabs.count() - 1, int(index)))
        self._tabs.setCurrentIndex(clamped)

    def accept(self) -> None:  # noqa: N802 - Qt API naming.
        self._submit_with_mode("update" if self._edit_mode else "create")

    def reject(self) -> None:  # noqa: N802 - Qt API naming.
        if not self._confirm_discard_unsaved_changes():
            return
        self._discard_confirmed = True
        super().reject()

    def done(self, result: int) -> None:  # noqa: N802 - Qt API naming.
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

    # ------------------------------------------------------------------ stage builders

    def _build_stage1_sources(
        self,
        initial_checked: set[str],
        initial_weights: dict[str, float],
    ) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(form_spacing())

        intro = QLabel(
            "Choose one or more completed field calculations and assign relative weights. "
            "Each source's weight is shared equally among its symmetry-equivalent sites.",
            page,
        )
        intro.setWordWrap(True)
        style_hint_text(intro)
        layout.addWidget(intro)

        self._sources_table = create_workflow_table(
            tuple(header for header, _tip in _SOURCE_COLUMNS),
            default_resize_mode=QHeaderView.ResizeMode.ResizeToContents,
            stretch_last_section=False,
            selection_mode=QAbstractItemView.SelectionMode.SingleSelection,
            accessible_name="Field sources",
            parent=page,
        )
        apply_padded_table_rows(self._sources_table)
        header = self._sources_table.horizontalHeader()
        for col, width in self._STARTING_COLUMN_WIDTHS.items():
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self._sources_table.setColumnWidth(col, width)
        header.setSectionResizeMode(_WEIGHT_COL, QHeaderView.ResizeMode.Fixed)
        self._sources_table.setColumnWidth(_WEIGHT_COL, self._WEIGHT_COLUMN_WIDTH)
        set_header_tooltips(
            self._sources_table,
            {header_text: tip for header_text, tip in _SOURCE_COLUMNS if tip},
        )
        distribute_spare_column_width(self._sources_table, self._FLEX_COLUMN_WEIGHTS)
        self._populate_sources_table(initial_checked, initial_weights)
        layout.addWidget(self._sources_table, 1)

        self._share_label = QLabel("", page)
        self._share_label.setAccessibleName("Selected sources share")
        self._share_label.setWordWrap(True)
        style_hint_text(self._share_label)
        layout.addWidget(self._share_label)

        self._missing_sources_note = QLabel("", page)
        self._missing_sources_note.setAccessibleName("Missing sources note")
        self._missing_sources_note.setWordWrap(True)
        style_warning_text(self._missing_sources_note)
        self._missing_sources_note.setVisible(False)
        layout.addWidget(self._missing_sources_note)

        self._unrelaxed_note = unrelaxed_results_note(page)
        self._unrelaxed_note.setAccessibleName("Unrelaxed estimate note")
        layout.addWidget(self._unrelaxed_note)

        self._older_method_note = older_method_results_note(page)
        self._older_method_note.setAccessibleName("Older field method note")
        layout.addWidget(self._older_method_note)

        self._legacy_applied_note = QLabel("", page)
        self._legacy_applied_note.setAccessibleName("Legacy applied field note")
        self._legacy_applied_note.setWordWrap(True)
        style_hint_text(self._legacy_applied_note)
        self._legacy_applied_note.setVisible(False)
        layout.addWidget(self._legacy_applied_note)

        return page

    def _populate_sources_table(
        self,
        initial_checked: set[str],
        initial_weights: dict[str, float],
    ) -> None:
        table = self._sources_table
        with QSignalBlocker(table):
            table.setRowCount(0)
            for row, source in enumerate(self._sources):
                table.insertRow(row)
                display_name = source.title.strip() or source.label

                use_item = QTableWidgetItem("")
                use_item.setFlags(
                    Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsSelectable
                    | Qt.ItemFlag.ItemIsUserCheckable
                )
                use_item.setCheckState(
                    Qt.CheckState.Checked
                    if source.owner in initial_checked
                    else Qt.CheckState.Unchecked
                )
                use_item.setData(_OWNER_ROLE, source.owner)
                use_item.setData(Qt.ItemDataRole.AccessibleTextRole, f"Use {display_name}")
                table.setItem(row, _USE_COL, use_item)

                set_workflow_table_item(table, row, _CALC_COL, display_name)
                calc_item = table.item(row, _CALC_COL)
                if calc_item is not None:
                    calc_item.setToolTip(source.label)

                site_text = source.site_text.strip() or (
                    ", ".join(source.site_labels) if source.site_labels else "–"
                )
                set_workflow_table_item(table, row, _SITE_COL, site_text)
                site_item = table.item(row, _SITE_COL)
                if site_item is not None and source.site_labels:
                    site_item.setToolTip(", ".join(source.site_labels))

                struct_text = source.magnetic_structure_name.strip() or "–"
                set_workflow_table_item(table, row, _STRUCT_COL, struct_text)

                field_text = source.field_summary.strip() or "–"
                set_workflow_table_item(table, row, _FIELD_COL, field_text)

                weight_spin = QDoubleSpinBox(table)
                weight_spin.setRange(0.0, 1_000.0)
                weight_spin.setDecimals(2)
                weight_spin.setSingleStep(0.5)
                weight_spin.setFixedWidth(96)
                weight_spin.setValue(max(0.0, float(initial_weights.get(source.owner, 1.0))))
                weight_spin.setToolTip(
                    f"Relative weight for {display_name} (shared across its equivalent sites)."
                )
                name_row_control(weight_spin, "Weight for", display_name, row=row)
                weight_spin.valueChanged.connect(self._on_sources_or_weights_changed)
                table.setCellWidget(row, _WEIGHT_COL, weight_spin)

        if table.rowCount() > 0:
            table.setCurrentCell(0, _USE_COL)

    def _build_stage2_experiment(self) -> tuple[QWidget, QWidget]:
        scroll = controls_scroll_area(self)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget(scroll)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(form_spacing())

        # Geometry and applied field group.
        geom_group = QGroupBox("Field geometry", content)
        self._geom_form = QFormLayout(geom_group)
        self._geom_form.setContentsMargins(card_margins())
        self._geom_form.setSpacing(form_spacing())
        self._geom_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        geom_container = QWidget(geom_group)
        style_inline_group(geom_container)
        geom_radios_layout = QVBoxLayout(geom_container)
        geom_radios_layout.setContentsMargins(0, 0, 0, 0)
        geom_radios_layout.setSpacing(SPACING.xs)

        self._zf_radio = QRadioButton("Zero field (ZF)", geom_container)
        self._zf_radio.setToolTip(
            "No applied field; initial muon spin and detector lie along the beam (lab +z)."
        )
        self._lf_radio = QRadioButton("Longitudinal field (LF)", geom_container)
        self._lf_radio.setToolTip(
            "Applied field, initial muon spin, and detector all lie along the beam (lab +z)."
        )
        self._tf_radio = QRadioButton("Transverse field (TF)", geom_container)
        self._tf_radio.setToolTip(
            "Applied field lies along the beam (lab +z); initial muon spin and detector lie "
            "perpendicular to the beam (lab +x)."
        )
        self._geometry_group = QButtonGroup(self)
        self._geometry_group.setExclusive(True)
        for radio in (self._zf_radio, self._lf_radio, self._tf_radio):
            self._geometry_group.addButton(radio)
            geom_radios_layout.addWidget(radio)
        keep_tab_on_chosen_option(self._geometry_group)
        self._geom_form.addRow("Geometry", geom_container)

        self._applied_field_row = QWidget(geom_group)
        style_inline_group(self._applied_field_row)
        applied_layout = QHBoxLayout(self._applied_field_row)
        applied_layout.setContentsMargins(0, 0, 0, 0)
        applied_layout.setSpacing(SPACING.sm)

        self._applied_field_edit = QLineEdit(self._applied_field_row)
        self._applied_field_validator = QDoubleValidator(self._applied_field_edit)
        self._applied_field_validator.setBottom(0.0)
        self._applied_field_validator.setNotation(QDoubleValidator.Notation.ScientificNotation)
        self._applied_field_validator.setLocale(QLocale.c())
        self._applied_field_edit.setValidator(self._applied_field_validator)
        self._applied_field_edit.setFixedWidth(120)
        self._applied_field_edit.setAccessibleName("Applied field (mT)")
        self._applied_field_edit.setToolTip(
            "Applied magnetic field magnitude along the beam (lab +z) in mT."
        )
        applied_unit = QLabel("mT", self._applied_field_row)
        self._applied_field_hint = QLabel("", self._applied_field_row)
        self._applied_field_hint.setAccessibleName("Applied field hint")
        self._applied_field_hint.setWordWrap(True)
        style_hint_text(self._applied_field_hint)
        applied_layout.addWidget(self._applied_field_edit)
        applied_layout.addWidget(applied_unit)
        applied_layout.addWidget(self._applied_field_hint, 1)
        self._geom_form.addRow("Applied field", self._applied_field_row)
        layout.addWidget(geom_group)

        # Sample and crystal orientation group.
        sample_group = QGroupBox("Sample and orientation", content)
        self._sample_form = QFormLayout(sample_group)
        self._sample_form.setContentsMargins(card_margins())
        self._sample_form.setSpacing(form_spacing())
        self._sample_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        sample_container = QWidget(sample_group)
        style_inline_group(sample_container)
        sample_radios_layout = QHBoxLayout(sample_container)
        sample_radios_layout.setContentsMargins(0, 0, 0, 0)
        sample_radios_layout.setSpacing(SPACING.lg)

        self._polycrystal_radio = QRadioButton("Polycrystal", sample_container)
        self._polycrystal_radio.setToolTip("Powder average over all crystal grain orientations.")
        self._single_crystal_radio = QRadioButton("Single crystal", sample_container)
        self._single_crystal_radio.setToolTip(
            "Fixed crystal orientation specified by lattice directions [uvw]."
        )
        self._sample_group = QButtonGroup(self)
        self._sample_group.setExclusive(True)
        for radio in (self._polycrystal_radio, self._single_crystal_radio):
            self._sample_group.addButton(radio)
            sample_radios_layout.addWidget(radio)
        sample_radios_layout.addStretch(1)
        keep_tab_on_chosen_option(self._sample_group)
        self._sample_form.addRow("Sample", sample_container)

        self._along_beam = VectorInput(
            _DEFAULT_BEAM_UVW,
            name="Crystal [uvw] along beam",
            tooltip="Lattice direction [uvw] along the beam (lab +z).",
            parent=sample_group,
        )
        self._along_spin = VectorInput(
            _DEFAULT_SPIN_UVW,
            name="Crystal [uvw] along spin",
            tooltip="Lattice direction [uvw] projected onto the transverse-field spin (lab +x).",
            parent=sample_group,
        )
        self._sample_form.addRow("[uvw] along beam", self._along_beam)
        self._sample_form.addRow("[uvw] along spin", self._along_spin)
        layout.addWidget(sample_group)

        self._lab_frame_hint = QLabel("", content)
        self._lab_frame_hint.setAccessibleName("Laboratory frame summary")
        self._lab_frame_hint.setWordWrap(True)
        style_hint_text(self._lab_frame_hint)
        layout.addWidget(self._lab_frame_hint)

        self._stage2_dynamics_notice = QLabel("", content)
        self._stage2_dynamics_notice.setAccessibleName("Dynamics auto-switch notice")
        self._stage2_dynamics_notice.setWordWrap(True)
        style_warning_text(self._stage2_dynamics_notice)
        self._stage2_dynamics_notice.setVisible(False)
        layout.addWidget(self._stage2_dynamics_notice)

        self._experiment_warning = QLabel("", content)
        self._experiment_warning.setAccessibleName("Experiment validation warning")
        self._experiment_warning.setWordWrap(True)
        style_warning_text(self._experiment_warning)
        self._experiment_warning.setVisible(False)
        layout.addWidget(self._experiment_warning)

        layout.addStretch(1)
        scroll.setWidget(content)
        return scroll, content

    def _build_stage3_relaxation(self) -> tuple[QWidget, QWidget]:
        scroll = controls_scroll_area(self)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget(scroll)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(form_spacing())

        # Static nuclear dipolar fields section.
        nuclear_group = QGroupBox("Static nuclear dipolar fields", content)
        nuclear_layout = QVBoxLayout(nuclear_group)
        nuclear_layout.setContentsMargins(card_margins())
        nuclear_layout.setSpacing(SPACING.xs)

        self._include_nuclear_check = QCheckBox("Include nuclear dipolar fields", nuclear_group)
        self._include_nuclear_check.setToolTip(
            "Include host nuclear dipolar fields at each muon site (3D Gaussian convolution "
            "in ZF and LF; secular Van Vleck broadening in TF)."
        )
        nuclear_layout.addWidget(self._include_nuclear_check)

        self._nuclear_sigma_label = QLabel("", nuclear_group)
        self._nuclear_sigma_label.setAccessibleName("Nuclear sigma summary")
        self._nuclear_sigma_label.setWordWrap(True)
        self._nuclear_sigma_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        style_hint_text(self._nuclear_sigma_label)
        nuclear_layout.addWidget(self._nuclear_sigma_label)
        layout.addWidget(nuclear_group)

        # Mutually exclusive dynamics section.
        dynamics_group = QGroupBox("Dynamics", content)
        dynamics_layout = QVBoxLayout(dynamics_group)
        dynamics_layout.setContentsMargins(card_margins())
        dynamics_layout.setSpacing(SPACING.xs)

        self._dynamics_none_radio = QRadioButton("None (static)", dynamics_group)
        self._dynamics_none_radio.setToolTip(
            "Static polarisation with no additional phenomenological damping or fluctuations."
        )
        self._dynamics_phenom_radio = QRadioButton("Phenomenological rates", dynamics_group)
        self._dynamics_phenom_radio.setToolTip(
            "Apply phenomenological Gaussian broadening σ and longitudinal relaxation λz."
        )

        self._phenom_panel = QWidget(dynamics_group)
        style_inline_group(self._phenom_panel)
        phenom_form = QFormLayout(self._phenom_panel)
        phenom_form.setContentsMargins(SPACING.lg, SPACING.xs, 0, SPACING.xs)
        phenom_form.setSpacing(form_spacing())
        self._sigma_spin = _rate_spinbox(
            "Phenomenological Gaussian width σ of the oscillating component.",
            "Gaussian width σ (μs⁻¹)",
            self._phenom_panel,
        )
        self._lambda_z_spin = _rate_spinbox(
            "Phenomenological longitudinal relaxation rate λz.",
            "Longitudinal relaxation rate λz (μs⁻¹)",
            self._phenom_panel,
        )
        phenom_form.addRow("σ", self._sigma_spin)
        phenom_form.addRow("λ<sub>z</sub>", self._lambda_z_spin)

        self._dynamics_strong_radio = QRadioButton("Strong collision", dynamics_group)
        self._dynamics_strong_radio.setToolTip(
            "Strong-collision dynamics redrawing the local field from the powder distribution "
            "at fluctuation rate ν."
        )

        self._strong_unavailable_note = QLabel("", dynamics_group)
        self._strong_unavailable_note.setAccessibleName("Strong collision availability note")
        self._strong_unavailable_note.setWordWrap(True)
        style_hint_text(self._strong_unavailable_note)
        self._strong_unavailable_note.setVisible(False)

        self._strong_panel = QWidget(dynamics_group)
        style_inline_group(self._strong_panel)
        strong_layout = QVBoxLayout(self._strong_panel)
        strong_layout.setContentsMargins(SPACING.lg, SPACING.xs, 0, SPACING.xs)
        strong_layout.setSpacing(SPACING.xs)
        strong_form = QFormLayout()
        strong_form.setContentsMargins(0, 0, 0, 0)
        strong_form.setSpacing(form_spacing())
        self._collision_rate_spin = _rate_spinbox(
            "Strong-collision fluctuation rate ν (redraws to a random field direction); 0 is static.",
            "Collision rate ν (μs⁻¹)",
            self._strong_panel,
        )
        strong_form.addRow("Collision rate ν", self._collision_rate_spin)
        strong_layout.addLayout(strong_form)

        self._isotropy_warning_label = QLabel("", self._strong_panel)
        self._isotropy_warning_label.setAccessibleName("Grain field isotropy warning")
        self._isotropy_warning_label.setWordWrap(True)
        style_warning_text(self._isotropy_warning_label)
        self._isotropy_warning_label.setVisible(False)
        strong_layout.addWidget(self._isotropy_warning_label)

        self._dynamics_group = QButtonGroup(self)
        self._dynamics_group.setExclusive(True)
        self._dynamics_group.addButton(self._dynamics_none_radio)
        self._dynamics_group.addButton(self._dynamics_phenom_radio)
        self._dynamics_group.addButton(self._dynamics_strong_radio)
        keep_tab_on_chosen_option(self._dynamics_group)

        dynamics_layout.addWidget(self._dynamics_none_radio)
        dynamics_layout.addWidget(self._dynamics_phenom_radio)
        dynamics_layout.addWidget(self._phenom_panel)
        dynamics_layout.addWidget(self._dynamics_strong_radio)
        dynamics_layout.addWidget(self._strong_unavailable_note)
        dynamics_layout.addWidget(self._strong_panel)
        layout.addWidget(dynamics_group)

        # Time window and optional label section.
        window_group = QGroupBox("Time window and label", content)
        window_form = QFormLayout(window_group)
        window_form.setContentsMargins(card_margins())
        window_form.setSpacing(form_spacing())
        window_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self._end_time_spin = QDoubleSpinBox(window_group)
        self._end_time_spin.setRange(0.001, 1_000.0)
        self._end_time_spin.setDecimals(3)
        self._end_time_spin.setSingleStep(1.0)
        self._end_time_spin.setSuffix(" μs")
        self._end_time_spin.setFixedWidth(138)
        self._end_time_spin.setAccessibleName("End time (μs)")
        self._end_time_spin.setToolTip("Duration of the simulated polarisation trace in μs.")
        window_form.addRow("End time", self._end_time_spin)

        self._numerics_caption = QLabel(_AUTOMATIC_NUMERICS_CAPTION, window_group)
        self._numerics_caption.setAccessibleName("Automatic numerics note")
        self._numerics_caption.setWordWrap(True)
        self._numerics_caption.setMinimumWidth(0)
        style_hint_text(self._numerics_caption)
        window_form.addRow(self._numerics_caption)

        self._label_edit = QLineEdit(window_group)
        self._label_edit.setAccessibleName("Simulation label")
        self._label_edit.setToolTip(
            "Optional custom name for this simulation. Leave blank to use the automatic label."
        )
        window_form.addRow("Label", self._label_edit)
        layout.addWidget(window_group)

        layout.addStretch(1)
        scroll.setWidget(content)
        return scroll, content

    # ------------------------------------------------------------------ initialization helpers

    def _canonical_owner(self, owner: str) -> str:
        if self._document is not None:
            return canonical_magnetic_field_owner(self._document, owner)
        return str(owner)

    def _resolve_older_method_owners(self, explicit: Iterable[str] | None) -> frozenset[str]:
        if explicit is not None:
            return frozenset(self._canonical_owner(owner) for owner in explicit)
        if self._document is None:
            return frozenset()
        older: set[str] = set()
        for source in self._sources:
            record = magnetic_field_result(self._document, source.owner, MAGNETIC_FIELD_RESULT_TYPE)
            data = record.data if record is not None and isinstance(record.data, Mapping) else None
            if data is None:
                continue
            if field_result_uses_older_method(
                data,
                magnetic_field_owner_form(self._document, source.owner),
                magnetic_field_owner_model(self._document, source.owner),
                host_moments_moved=owner_host_moments_moved(self._document, source.owner),
            ):
                older.add(source.owner)
        return frozenset(older)

    def _resolve_initial_selection(
        self,
        initial_sources: Sequence[SimulationSource] | None,
        selected_source_ids: Sequence[str] | None,
        weights: Mapping[str, float] | None,
    ) -> tuple[set[str], dict[str, float], list[str]]:
        available = set(self._sources_by_owner)
        missing_names: list[str] = []
        resolved_weights: dict[str, float] = {}
        if initial_sources is not None:
            for item in initial_sources:
                owner = self._canonical_owner(item.owner)
                resolved_weights[owner] = float(item.weight)
                if owner not in available:
                    name = item.title.strip() or item.owner
                    if name not in missing_names:
                        missing_names.append(name)
        if weights is not None:
            for owner, weight in weights.items():
                resolved_weights[self._canonical_owner(owner)] = float(weight)

        if selected_source_ids is not None:
            checked = {self._canonical_owner(owner) for owner in selected_source_ids}
            for owner in selected_source_ids:
                canon = self._canonical_owner(owner)
                if canon not in available and canon not in missing_names:
                    missing_names.append(canon)
        elif initial_sources is not None:
            checked = {self._canonical_owner(item.owner) for item in initial_sources}
        elif self._sources:
            checked = {self._sources[0].owner}
        else:
            checked = set()

        return checked & available, resolved_weights, missing_names

    def _apply_initial_settings(self, settings: PolarisationSettings, *, title: str) -> None:
        self._updating = True
        try:
            if settings.geometry == "longitudinal":
                self._lf_radio.setChecked(True)
            elif settings.geometry == "transverse":
                self._tf_radio.setChecked(True)
            else:
                self._zf_radio.setChecked(True)
            self._applied_field_edit.setText(_applied_field_text(settings.applied_field_mT))

            if settings.polycrystalline:
                self._polycrystal_radio.setChecked(True)
            else:
                self._single_crystal_radio.setChecked(True)
            self._along_beam.set_value(settings.crystal_along_beam_uvw)
            self._along_spin.set_value(settings.crystal_along_spin_uvw)

            self._include_nuclear_check.setChecked(bool(settings.include_nuclear_fields))
            if settings.dynamics_model == "phenomenological":
                self._dynamics_phenom_radio.setChecked(True)
            elif settings.dynamics_model == "strong_collision" and dynamics_supported(
                settings.geometry, settings.polycrystalline
            ):
                self._dynamics_strong_radio.setChecked(True)
            else:
                self._dynamics_none_radio.setChecked(True)
            self._sigma_spin.setValue(float(settings.sigma_per_us))
            self._lambda_z_spin.setValue(float(settings.lambda_z_per_us))
            self._collision_rate_spin.setValue(float(settings.collision_rate_per_us))
            self._end_time_spin.setValue(float(settings.end_time_us))
            self._label_edit.setText(str(title).strip())
        finally:
            self._updating = False

    def _connect_signals(self) -> None:
        self._tabs.currentChanged.connect(self._on_tab_changed)
        self._sources_table.itemChanged.connect(self._on_source_item_changed)
        self._geometry_group.buttonToggled.connect(self._on_geometry_toggled)
        self._applied_field_edit.textChanged.connect(self._on_applied_field_text_changed)
        self._sample_group.buttonToggled.connect(self._on_sample_toggled)
        self._along_beam.textChanged.connect(self._on_setting_changed)
        self._along_spin.textChanged.connect(self._on_setting_changed)
        self._include_nuclear_check.toggled.connect(self._on_setting_changed)
        self._dynamics_group.buttonToggled.connect(self._on_dynamics_toggled)
        self._sigma_spin.valueChanged.connect(self._on_setting_changed)
        self._lambda_z_spin.valueChanged.connect(self._on_setting_changed)
        self._collision_rate_spin.valueChanged.connect(self._on_setting_changed)
        self._end_time_spin.valueChanged.connect(self._on_setting_changed)
        self._label_edit.textChanged.connect(self._on_label_changed)

    # ------------------------------------------------------------------ navigation & submit

    def _go_back(self) -> None:
        self.set_current_stage(self._tabs.currentIndex() - 1)

    def _go_next(self) -> None:
        self.set_current_stage(self._tabs.currentIndex() + 1)

    def _on_tab_changed(self, index: int) -> None:
        self._sync_navigation()
        if index == 2:
            if self._stage2_auto_switch_notice_visible:
                self._stage2_auto_switch_notice_visible = False
                self._stage2_dynamics_notice.setVisible(False)
            self._refresh_nuclear_sigma_readout()
            self._refresh_stage3_isotropy_warning()
            self._refresh_summary_and_buttons()
        set_screen_tab_order(self)

    def _sync_navigation(self) -> None:
        index = self._tabs.currentIndex()
        self._back_button.setEnabled(index > 0)
        self._next_button.setEnabled(index < self._tabs.count() - 1)

    def _on_primary_submit(self) -> None:
        self.accept()

    def _on_save_as_new(self) -> None:
        self._submit_with_mode("save_as_new")

    def _submit_with_mode(self, mode: SubmitMode) -> None:
        self._interpret_spinboxes()
        if self._validation_error() is not None:
            self._refresh_all(update_tab_order=False)
            return
        self._submit_mode = mode
        super().accept()

    def _draft_snapshot(self) -> tuple[object, ...]:
        rows_state: list[tuple[str, bool, str]] = []
        for row in range(self._sources_table.rowCount()):
            item = self._sources_table.item(row, _USE_COL)
            owner = str(item.data(_OWNER_ROLE) or "") if item is not None else ""
            checked = item is not None and item.checkState() == Qt.CheckState.Checked
            weight_widget = self._sources_table.cellWidget(row, _WEIGHT_COL)
            weight_text = (
                weight_widget.text().strip() if isinstance(weight_widget, QDoubleSpinBox) else ""
            )
            rows_state.append((owner, checked, weight_text))
        geometry = self._selected_geometry()
        polycrystalline = self._is_polycrystalline()
        applied_text = "" if geometry == "zero_field" else self._applied_field_edit.text().strip()
        beam_texts = (
            None
            if polycrystalline
            else tuple(edit.text().strip() for edit in self._along_beam.edits)
        )
        spin_texts = (
            None
            if polycrystalline or geometry != "transverse"
            else tuple(edit.text().strip() for edit in self._along_spin.edits)
        )
        dynamics_model = self._selected_dynamics_model()
        sigma_text = self._sigma_spin.text().strip() if dynamics_model == "phenomenological" else ""
        lambda_text = (
            self._lambda_z_spin.text().strip() if dynamics_model == "phenomenological" else ""
        )
        nu_text = (
            self._collision_rate_spin.text().strip() if dynamics_model == "strong_collision" else ""
        )
        return (
            tuple(rows_state),
            geometry,
            applied_text,
            polycrystalline,
            beam_texts,
            spin_texts,
            self._include_nuclear_check.isChecked(),
            dynamics_model,
            sigma_text,
            lambda_text,
            nu_text,
            self._end_time_spin.text().strip(),
            self._label_edit.text().strip(),
        )

    def _is_dirty(self) -> bool:
        return self._draft_snapshot() != self._initial_snapshot

    def _confirm_discard_unsaved_changes(self) -> bool:
        if self._discard_confirmed or not self._is_dirty():
            return True
        choice = workflow_table_utils.confirm_choice(
            self,
            "Discard unsaved changes",
            "Discard your changes to this polarisation simulation?",
            (("discard", "Discard changes"), ("keep", "Keep editing")),
            default="keep",
            escape="keep",
            detail="Your edits to the simulation configuration have not been run yet.",
            destructive=("discard",),
            icon=QMessageBox.Icon.Warning,
        )
        return choice == "discard"

    def _interpret_spinboxes(self) -> None:
        for row in range(self._sources_table.rowCount()):
            widget = self._sources_table.cellWidget(row, _WEIGHT_COL)
            if isinstance(widget, QDoubleSpinBox):
                widget.interpretText()
        for spin in (
            self._sigma_spin,
            self._lambda_z_spin,
            self._collision_rate_spin,
            self._end_time_spin,
        ):
            spin.interpretText()

    # ------------------------------------------------------------------ event handlers

    def _on_source_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == _USE_COL and not self._updating:
            self._refresh_all(update_tab_order=False)

    def _on_sources_or_weights_changed(self, *_args: object) -> None:
        if not self._updating:
            self._refresh_all(update_tab_order=False)

    def _on_geometry_toggled(self, _button: object, checked: bool) -> None:
        if not checked or self._updating:
            return
        new_geometry = self._selected_geometry()
        if self._previous_geometry == "zero_field" and new_geometry != "zero_field":
            ticked = [source for source, _weight in self.selected_sources()]
            applied_summary = sources_applied_field_summary(ticked) if ticked else None
            if (
                self._applied_field_is_zero_or_empty()
                and not self._has_applied_field_value
                and (applied_summary is None or applied_summary.status != "uniform")
            ):
                with QSignalBlocker(self._applied_field_edit):
                    self._applied_field_edit.setText(_applied_field_text(_DEFAULT_APPLIED_FIELD_MT))
        self._previous_geometry = new_geometry
        self._refresh_all(update_tab_order=True)

    def _on_applied_field_text_changed(self, text: str) -> None:
        if self._updating:
            return
        self._has_applied_field_value = bool(text.strip())
        self._refresh_all(update_tab_order=False)

    def _on_sample_toggled(self, _button: object, checked: bool) -> None:
        if not checked or self._updating:
            return
        self._refresh_all(update_tab_order=True)

    def _on_dynamics_toggled(self, _button: object, checked: bool) -> None:
        if not checked or self._updating:
            return
        self._strong_auto_switched = False
        self._stage2_auto_switch_notice_visible = False
        self._refresh_all(update_tab_order=True)

    def _on_setting_changed(self, *_args: object) -> None:
        if not self._updating:
            self._refresh_all(update_tab_order=False)

    def _on_label_changed(self, _text: str) -> None:
        if not self._updating:
            self._refresh_summary_and_buttons()

    # ------------------------------------------------------------------ control readers

    def _selected_geometry(self) -> PolarisationGeometry:
        if self._lf_radio.isChecked():
            return "longitudinal"
        if self._tf_radio.isChecked():
            return "transverse"
        return "zero_field"

    def _is_polycrystalline(self) -> bool:
        return not self._single_crystal_radio.isChecked()

    def _selected_dynamics_model(self) -> DynamicsModel:
        if self._dynamics_phenom_radio.isChecked():
            return "phenomenological"
        if self._dynamics_strong_radio.isChecked():
            return "strong_collision"
        return "none"

    def _applied_field_is_zero_or_empty(self) -> bool:
        text = self._applied_field_edit.text().strip()
        if not text:
            return True
        try:
            value = float(text)
        except ValueError:
            return False
        return math.isfinite(value) and value == 0.0

    def _parse_applied_field_mT(self) -> float:
        text = self._applied_field_edit.text().strip()
        if not text:
            return 0.0
        state, _validated, _pos = self._applied_field_validator.validate(text, 0)
        if "_" in text or state != QDoubleValidator.State.Acceptable:
            raise ValueError("Applied field must be a non-negative decimal number in mT.")
        try:
            value = float(text)
        except ValueError as exc:
            raise ValueError("Applied field must be a non-negative decimal number in mT.") from exc
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("Applied field must be a non-negative decimal number in mT.")
        return value

    @staticmethod
    def _direction_value(
        name: str,
        box: VectorInput,
        *,
        strict: bool,
        default: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        try:
            value = box.value(name)
        except ValueError:
            if strict:
                raise
            return default
        if not any(value):
            if strict:
                raise ValueError(f"{name} must be non-zero.")
            return default
        return value

    # ------------------------------------------------------------------ live state refresh

    def _refresh_all(self, *, update_tab_order: bool) -> None:
        self._refresh_stage1_readouts()
        self._refresh_stage2_visibility_and_hints()
        self._refresh_stage3_controls_and_readouts()
        self._refresh_summary_and_buttons()
        if update_tab_order:
            set_screen_tab_order(self)

    def _refresh_stage1_readouts(self) -> None:
        selected = self.selected_sources()
        ticked_sources = [source for source, _weight in selected]
        total_weight = sum(weight for _source, weight in selected)

        if not self._sources:
            self._share_label.setText(
                "No completed field calculations are available for the active host. "
                "Calculate fields on Magnetic Fields first."
            )
            self._share_label.setToolTip("")
        elif not selected:
            self._share_label.setText("No field calculations selected.")
            self._share_label.setToolTip("")
        elif total_weight <= 0.0:
            text = (
                f"{plural(len(selected), 'field calculation')} selected "
                "(total weight is 0; set a positive weight for at least one)."
            )
            self._share_label.setText(text)
            self._share_label.setToolTip(text)
        else:
            share_entries = [
                f"{source.title.strip() or source.label} "
                f"({_format_share_percent(weight, total_weight)})"
                for source, weight in selected
            ]
            inline_shares, full_shares = _bounded_items_text(share_entries)
            prefix = f"{plural(len(selected), 'field calculation')} selected"
            self._share_label.setText(f"{prefix}: {inline_shares}.")
            self._share_label.setToolTip(f"{prefix}: {full_shares}.")

        if self._missing_source_names:
            inline_missing, full_missing = _bounded_items_text(self._missing_source_names)
            self._missing_sources_note.setText(
                f"Previously used field calculations are no longer available: {inline_missing}."
            )
            self._missing_sources_note.setToolTip(
                f"Previously used field calculations are no longer available: {full_missing}."
            )
            self._missing_sources_note.setVisible(True)
        else:
            self._missing_sources_note.setVisible(False)

        self._unrelaxed_note.setVisible(any(source.estimate for source in ticked_sources))

        older_selected = [
            source.title.strip() or source.label
            for source in ticked_sources
            if source.owner in self._older_method_owners
        ]
        if older_selected:
            inline_older, full_older = _bounded_items_text(older_selected)
            self._older_method_note.setText(
                f"Older field method on {inline_older}. {OLDER_METHOD_RESULTS_NOTE}"
            )
            self._older_method_note.setToolTip(
                f"Older field method on {full_older}. {OLDER_METHOD_RESULTS_NOTE}"
            )
            self._older_method_note.setVisible(True)
        else:
            self._older_method_note.setVisible(False)

        applied_summary = sources_applied_field_summary(ticked_sources) if ticked_sources else None
        if applied_summary is None or applied_summary.status == "none":
            self._legacy_applied_note.setVisible(False)
        elif applied_summary.status == "uniform":
            mag_mT = applied_summary.magnitude_T * 1e3
            self._set_label_style(self._legacy_applied_note, warning=False)
            self._legacy_applied_note.setText(
                f"Selected field results carry a legacy applied field of {mag_mT:g} mT; "
                "it is stripped from internal fields and adopted in LF/TF if the applied field "
                "is left at 0 mT."
            )
            self._legacy_applied_note.setVisible(True)
        else:
            self._set_label_style(self._legacy_applied_note, warning=True)
            self._legacy_applied_note.setText(
                "Selected field results carry differing legacy applied fields; "
                "enter an explicit applied field in mT for longitudinal or transverse geometry."
            )
            self._legacy_applied_note.setVisible(True)

    def _refresh_stage2_visibility_and_hints(self) -> None:
        geometry = self._selected_geometry()
        polycrystalline = self._is_polycrystalline()
        show_applied = geometry != "zero_field"
        show_beam = not polycrystalline
        show_spin = (not polycrystalline) and geometry == "transverse"

        self._geom_form.setRowVisible(self._applied_field_row, show_applied)
        self._sample_form.setRowVisible(self._along_beam, show_beam)
        self._sample_form.setRowVisible(self._along_spin, show_spin)

        ticked = [source for source, _weight in self.selected_sources()]
        applied_summary = sources_applied_field_summary(ticked) if ticked else None
        if not show_applied:
            self._applied_field_hint.setText("")
        elif applied_summary is not None and applied_summary.status == "uniform":
            mag_mT = applied_summary.magnitude_T * 1e3
            self._applied_field_hint.setText(
                f"Along the beam (legacy results carry {mag_mT:g} mT if left at 0 mT)."
            )
        elif applied_summary is not None and applied_summary.status == "mixed":
            self._applied_field_hint.setText(
                "Along the beam; enter a positive value to override differing legacy fields."
            )
        else:
            self._applied_field_hint.setText("Along the beam (lab +z).")

        self._lab_frame_hint.setText(self._build_lab_frame_summary(geometry, polycrystalline))

        exp_error = self._stage2_validation_error()
        self._experiment_warning.setText(exp_error or "")
        self._experiment_warning.setVisible(bool(exp_error))

    def _build_lab_frame_summary(
        self, geometry: PolarisationGeometry, polycrystalline: bool
    ) -> str:
        ticked = [source for source, _weight in self.selected_sources()]
        applied_summary = sources_applied_field_summary(ticked) if ticked else None
        field_phrase = ""
        if geometry != "zero_field":
            try:
                val = self._parse_applied_field_mT()
            except ValueError:
                field_phrase = "along the beam (lab +z)"
            else:
                if val > 0.0:
                    field_phrase = f"of {val:g} mT along the beam (lab +z)"
                elif applied_summary is not None and applied_summary.status == "uniform":
                    field_phrase = (
                        f"of {applied_summary.magnitude_T * 1e3:g} mT "
                        "(from legacy field results) along the beam (lab +z)"
                    )
                else:
                    field_phrase = "along the beam (lab +z)"

        if polycrystalline:
            if geometry == "zero_field":
                return (
                    "Zero field (no applied field). Initial muon spin and detector lie along "
                    "the beam (lab +z), powder-averaged over all crystal orientations."
                )
            if geometry == "longitudinal":
                return (
                    f"Longitudinal field {field_phrase}. Initial muon spin and detector lie "
                    "along +z, powder-averaged over all crystal orientations."
                )
            return (
                f"Transverse field {field_phrase}. Initial muon spin and detector lie "
                "perpendicular to the beam (lab +x), powder-averaged over all crystal orientations."
            )

        beam_text = _format_uvw(self._along_beam.value_or_zero())
        if geometry == "zero_field":
            return (
                "Zero field (no applied field). Initial muon spin and detector lie along the "
                f"beam (lab +z), aligned with crystal direction {beam_text}."
            )
        if geometry == "longitudinal":
            return (
                f"Longitudinal field {field_phrase}, aligned with crystal direction "
                f"{beam_text}. Initial muon spin and detector lie along +z."
            )
        spin_text = _format_uvw(self._along_spin.value_or_zero())
        return (
            f"Transverse field {field_phrase}, aligned with crystal direction {beam_text}. "
            f"Initial muon spin and detector lie along lab +x, with crystal direction "
            f"{spin_text} projected onto +x."
        )

    def _refresh_stage3_controls_and_readouts(self) -> None:
        geometry = self._selected_geometry()
        polycrystalline = self._is_polycrystalline()
        strong_allowed = dynamics_supported(geometry, polycrystalline)

        if not strong_allowed and self._dynamics_strong_radio.isChecked():
            self._strong_auto_switched = True
            if self._tabs.currentIndex() != 2:
                self._stage2_auto_switch_notice_visible = True
            self._updating = True
            try:
                self._dynamics_none_radio.setChecked(True)
            finally:
                self._updating = False
        elif strong_allowed:
            self._strong_auto_switched = False
            self._stage2_auto_switch_notice_visible = False

        self._stage2_dynamics_notice.setText(
            _STRONG_COLLISION_AUTO_SWITCHED_TEXT if self._stage2_auto_switch_notice_visible else ""
        )
        self._stage2_dynamics_notice.setVisible(self._stage2_auto_switch_notice_visible)

        self._dynamics_strong_radio.setEnabled(strong_allowed)
        self._dynamics_strong_radio.setToolTip(
            "Strong-collision dynamics redrawing the local field from the powder distribution "
            "at fluctuation rate ν."
            if strong_allowed
            else _STRONG_COLLISION_UNAVAILABLE_TEXT
        )
        if not strong_allowed:
            self._strong_unavailable_note.setText(
                _STRONG_COLLISION_AUTO_SWITCHED_TEXT
                if self._strong_auto_switched
                else _STRONG_COLLISION_UNAVAILABLE_TEXT
            )
            self._strong_unavailable_note.setVisible(True)
        else:
            self._strong_unavailable_note.setVisible(False)

        active_model = self._selected_dynamics_model()
        self._phenom_panel.setVisible(active_model == "phenomenological")
        self._strong_panel.setVisible(active_model == "strong_collision" and strong_allowed)

        self._refresh_nuclear_sigma_readout()
        self._refresh_stage3_isotropy_warning()

    def _refresh_nuclear_sigma_readout(self) -> None:
        included = self._include_nuclear_check.isChecked()
        selected = self.selected_sources()
        if not included:
            self._set_label_style(self._nuclear_sigma_label, warning=False)
            self._nuclear_sigma_label.setText("Nuclear dipolar fields are excluded.")
            return
        if not selected:
            self._set_label_style(self._nuclear_sigma_label, warning=False)
            self._nuclear_sigma_label.setText(
                "Select at least one field calculation to preview nuclear dipolar widths."
            )
            return
        if self._host_nuclear_error is not None:
            self._set_label_style(self._nuclear_sigma_label, warning=True)
            self._nuclear_sigma_label.setText(f"Nuclear σ unavailable: {self._host_nuclear_error}")
            return
        if self._host is None or not self._host.species or not self._host.lattice_vectors:
            self._set_label_style(self._nuclear_sigma_label, warning=False)
            self._nuclear_sigma_label.setText(
                "Nuclear σ unavailable (no host structure with atoms and lattice)."
            )
            return
        if self._tabs.currentIndex() != 2:
            # Defer cold lattice sums until Stage 3 is open with nuclear fields checked.
            return

        has_error = False
        lines: list[str] = []
        for source, _weight in selected:
            name = source.title.strip() or source.label
            summary_or_msg = self._cached_nuclear_summary(source)
            if isinstance(summary_or_msg, str):
                has_error = has_error or (
                    (source.owner, source.record_id) in self._nuclear_errors_by_source
                )
                lines.append(f"{name}: {summary_or_msg}")
            elif summary_or_msg.zf_sigma_per_us < 1e-9 and summary_or_msg.tf_sigma_per_us < 1e-9:
                lines.append(f"{name}: 0 μs⁻¹ (host has no nuclear spins)")
            else:
                zf_text = _format_sigma_value(
                    summary_or_msg.zf_sigma_per_us, summary_or_msg.zf_sigma_range_per_us
                )
                tf_text = _format_sigma_value(
                    summary_or_msg.tf_sigma_per_us, summary_or_msg.tf_sigma_range_per_us
                )
                lines.append(f"{name}: ZF {zf_text}, TF {tf_text}")

        self._set_label_style(self._nuclear_sigma_label, warning=has_error)
        prefix = "Nuclear σ (polycrystal)"
        if len(lines) == 1:
            self._nuclear_sigma_label.setText(f"{prefix}: {lines[0]}.")
        else:
            self._nuclear_sigma_label.setText(f"{prefix}:\n" + "\n".join(lines))

    def _cached_nuclear_summary(self, source: FieldSource) -> NuclearSigmaSummary | str:
        cache_key = (source.owner, source.record_id)
        if cache_key in self._nuclear_summary_cache:
            return self._nuclear_summary_cache[cache_key]
        assert self._host is not None
        positions = self._positions_for_source(source)
        if not positions:
            result: NuclearSigmaSummary | str = "muon positions unavailable"
        else:
            try:
                result = nuclear_sigma_summary(self._host, positions)
            except NuclearRelaxationError as exc:
                message = str(exc).strip()
                formatted = message if message.endswith(".") else f"{message}."
                self._nuclear_errors_by_source[cache_key] = formatted
                result = formatted
            else:
                self._nuclear_errors_by_source.pop(cache_key, None)
        self._nuclear_summary_cache[cache_key] = result
        return result

    def _positions_for_source(self, source: FieldSource) -> tuple[tuple[float, float, float], ...]:
        if source.muon_positions:
            return source.muon_positions
        results = self._field_results_for_source(source.owner)
        if not results:
            return ()
        positions: list[tuple[float, float, float]] = []
        for entry in results:
            members = getattr(entry, "members", ())
            if members:
                for member in members:
                    pos = getattr(member, "muon_position", None)
                    if pos is not None:
                        positions.append((float(pos[0]), float(pos[1]), float(pos[2])))
            else:
                pos = getattr(entry, "muon_position", None)
                if pos is not None:
                    positions.append((float(pos[0]), float(pos[1]), float(pos[2])))
        return tuple(positions)

    def _field_results_for_source(self, owner: str) -> tuple[FieldResult, ...]:
        canon = self._canonical_owner(owner)
        if canon in self._field_results_cache:
            return self._field_results_cache[canon]
        if self._document is None:
            return ()
        try:
            decoded = tuple(field_results_for_source(self._document, canon))
        except PolarisationError:
            decoded = ()
        self._field_results_cache[canon] = decoded
        return decoded

    def _refresh_stage3_isotropy_warning(self) -> None:
        if self._tabs.currentIndex() != 2:
            return
        active_model = self._selected_dynamics_model()
        strong_allowed = dynamics_supported(self._selected_geometry(), self._is_polycrystalline())
        nu = float(self._collision_rate_spin.value())
        selected = self.selected_sources()
        total_weight = sum(weight for _source, weight in selected)
        if (
            active_model != "strong_collision"
            or not strong_allowed
            or nu <= 0.0
            or not selected
            or total_weight <= 0.0
        ):
            self._isotropy_warning_label.setText("")
            self._isotropy_warning_label.setVisible(False)
            return

        include_nuclear = self._include_nuclear_check.isChecked()
        cache_key = (
            tuple((source.owner, source.record_id, weight) for source, weight in selected),
            include_nuclear,
        )
        if cache_key != self._isotropy_cache_key:
            self._isotropy_warning_cached = self._compute_isotropy_warning(
                selected, include_nuclear=include_nuclear
            )
            self._isotropy_cache_key = cache_key

        warning = self._isotropy_warning_cached
        self._isotropy_warning_label.setText(warning or "")
        self._isotropy_warning_label.setVisible(bool(warning))

    def _compute_isotropy_warning(
        self,
        selected: Sequence[tuple[FieldSource, float]],
        *,
        include_nuclear: bool,
    ) -> str | None:
        weighted_entries: list[tuple[float, Sequence[FieldResult]]] = []
        for source, weight in selected:
            if weight <= 0.0:
                continue
            entries = self._field_results_for_source(source.owner)
            if entries:
                weighted_entries.append((float(weight), entries))
        if not weighted_entries:
            return None
        try:
            return sources_grain_isotropy_warning(
                weighted_entries,
                include_nuclear_fields=include_nuclear and self._host_nuclear_error is None,
                host=self._host,
            )
        except (PolarisationError, NuclearRelaxationError, ValueError):
            return None

    # ------------------------------------------------------------------ validation & summary

    def _stage1_validation_error(self) -> str | None:
        selected = self.selected_sources()
        if not selected:
            return "Select at least one field calculation."
        if sum(weight for _source, weight in selected) <= 0.0:
            return "Set a positive weight for at least one selected field calculation."
        return None

    def _stage2_validation_error(self) -> str | None:
        geometry = self._selected_geometry()
        polycrystalline = self._is_polycrystalline()
        if geometry != "zero_field":
            try:
                applied_mT = self._parse_applied_field_mT()
            except ValueError as exc:
                return str(exc)
            if applied_mT == 0.0:
                ticked = [source for source, _weight in self.selected_sources()]
                summary = sources_applied_field_summary(ticked) if ticked else None
                if summary is not None and summary.status == "mixed":
                    return (
                        "Selected field calculations carry different legacy applied fields; "
                        "enter a positive applied field in mT."
                    )
                if summary is None or summary.status == "none":
                    return "Enter a positive applied field in mT."

        if not polycrystalline:
            try:
                along_beam = self._direction_value(
                    "Crystal [uvw] along beam",
                    self._along_beam,
                    strict=True,
                    default=_DEFAULT_BEAM_UVW,
                )
            except ValueError as exc:
                return str(exc)
            if geometry == "transverse":
                try:
                    along_spin = self._direction_value(
                        "Crystal [uvw] along spin",
                        self._along_spin,
                        strict=True,
                        default=_DEFAULT_SPIN_UVW,
                    )
                except ValueError as exc:
                    return str(exc)
                lattice = (
                    self._lattice_vectors
                    if self._lattice_vectors is not None
                    else np.eye(3, dtype=float)
                )
                try:
                    crystal_rotation_from_beam(lattice, along_beam, along_spin)
                except PolarisationError:
                    return "Crystal [uvw] along beam and [uvw] along spin must not be parallel."
        return None

    def _stage3_validation_error(self) -> str | None:
        if not self._include_nuclear_check.isChecked():
            return None
        if self._host_nuclear_error is not None:
            return self._host_nuclear_error
        for source, _weight in self.selected_sources():
            error = self._nuclear_errors_by_source.get((source.owner, source.record_id))
            if error is not None:
                return error
        return None

    def _validation_error(self) -> str | None:
        stage1 = self._stage1_validation_error()
        if stage1 is not None:
            return stage1
        stage2 = self._stage2_validation_error()
        if stage2 is not None:
            return stage2
        stage3 = self._stage3_validation_error()
        if stage3 is not None:
            return stage3
        try:
            self.settings()
        except (ValueError, PolarisationError) as exc:
            return str(exc)
        return None

    def _default_title(self) -> str:
        ticked = [source for source, _weight in self.selected_sources()]
        try:
            current = self.settings()
            self._last_valid_settings = current
        except (ValueError, PolarisationError):
            current = self._last_valid_settings
        return default_simulation_title(ticked, current)

    def _refresh_summary_and_buttons(self) -> None:
        placeholder = self._default_title()
        if self._label_edit.placeholderText() != placeholder:
            self._label_edit.setPlaceholderText(placeholder)

        error = self._validation_error()
        valid = error is None
        self._primary_button.setEnabled(valid)
        if self._save_as_new_button is not None:
            self._save_as_new_button.setEnabled(valid)

        if error is not None:
            self._set_label_style(self._summary_label, warning=True)
            self._summary_label.setText(error)
            self._summary_label.setToolTip(error)
            return

        current_settings = self.settings()
        self._last_valid_settings = current_settings
        selected = self.selected_sources()
        if len(selected) == 1:
            sources_part = selected[0][0].title.strip() or selected[0][0].label
            sources_tip = sources_part
        else:
            total_weight = sum(weight for _s, weight in selected)
            sources_part = plural(len(selected), "source")
            shares = ", ".join(
                f"{source.title.strip() or source.label} "
                f"({_format_share_percent(weight, total_weight)})"
                for source, weight in selected
            )
            sources_tip = f"{sources_part} ({shares})"

        exp_part = format_experiment_summary(current_settings)
        relax_part = format_relaxation_summary(current_settings)
        time_part = f"{current_settings.end_time_us:g} μs"
        summary_text = f"{sources_part} · {exp_part} · {relax_part} · {time_part}"
        tooltip_text = f"{sources_tip} · {exp_part} · {relax_part} · {time_part}"
        self._set_label_style(self._summary_label, warning=False)
        self._summary_label.setText(summary_text)
        self._summary_label.setToolTip(tooltip_text)

    @staticmethod
    def _set_label_style(label: QLabel, *, warning: bool) -> None:
        target = "warningText" if warning else "hintText"
        if label.objectName() == target:
            return
        if warning:
            style_warning_text(label)
        else:
            style_hint_text(label)
        refresh_widget_style(label)
