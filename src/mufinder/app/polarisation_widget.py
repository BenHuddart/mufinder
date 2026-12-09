"""The Polarisation page: simulate muon polarisation from stored field results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
from PySide6.QtCore import QEvent, QLocale, Qt, Signal
from PySide6.QtGui import QDoubleValidator, QStandardItemModel
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QStyle,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mufinder.app import workflow_table_utils
from mufinder.app.blocking_call import BlockingCallCancelled, run_blocking_call
from mufinder.app.decimal_input import VectorInput
from mufinder.app.export_dialogs import (
    DATA_TEXT_FORMATS,
    ask_save_path,
    write_export,
    report_export_saved,
)
from mufinder.app.result_notes import older_method_results_note, unrelaxed_results_note
from mufinder.app.plot_canvas import PlotFrame, create_plot_canvas
from mufinder.app.theme import (
    categorical_colour,
    controls_scroll_area,
    current_palette,
    is_theme_change_event,
    plot_series_colours,
    style_hint_text,
    style_inline_group,
    style_plot_axes,
    style_plot_legend,
    style_section_subtitle,
    style_section_title,
    style_warning_text,
)
from mufinder.app.workflow_table_utils import (
    bind_delete_shortcuts,
    create_workflow_table,
    name_row_control,
)
from mufinder.domain.constants import MUON_GAMMA_OVER_2PI_MHZ_T
from mufinder.domain.text import plural
from mufinder.science.polarisation import PolarisationError
from mufinder.science.polarisation_simulation import (
    MAX_PADDING_FACTOR,
    MAX_SPHERE_POINTS,
    MAX_TIME_POINTS,
    PolarisationSettings,
    dynamics_supported,
)
from mufinder.services.magnetic_field_results import (
    UNRELAXED_RESULTS_NOTE,
    canonical_magnetic_field_owner,
)
from mufinder.services.polarisation_simulations import (
    FieldSource,
    PolarisationSimulationRecord,
    SimulationSource,
    field_sources,
    older_method_sources,
    polarisation_simulation,
    polarisation_simulation_summaries,
    prepare_polarisation_simulation,
    remove_polarisation_simulation,
    removed_sources,
    run_prepared_polarisation_simulation,
    simulation_source_job_ids,
    source_host_lattice_vectors,
    sources_applied_field_summary,
    stale_sources,
    store_polarisation_simulation,
)
from mufinder.services.project_document import ProjectDocument
from mufinder.services.tabular_export import (
    ExportProvenance,
    TableColumn,
    TableExport,
    TableSection,
    export_provenance,
    write_table_export,
)

GEOMETRY_OPTIONS: tuple[tuple[str, str], ...] = (
    ("zero_field", "Zero field"),
    ("longitudinal", "Longitudinal field"),
    ("transverse", "Transverse field"),
)
SAMPLE_OPTIONS: tuple[tuple[bool, str], ...] = (
    (True, "Polycrystal"),
    (False, "Single crystal"),
)
DYNAMICS_MODEL_OPTIONS: tuple[tuple[str, str], ...] = (
    ("none", "None (static)"),
    ("phenomenological", "Phenomenological rates"),
    ("strong_collision", "Strong collision"),
)
DYNAMICS_OPTIONS: tuple[tuple[str, str], ...] = (
    ("exact", "Exact recursion"),
    ("fft", "FFT (long grids)"),
)
# Above this many sites the per-site traces are drawn without a legend entry each.
_MAX_LEGEND_SITES = 8
# Sources-table columns.
_USE_COLUMN, _SOURCE_COLUMN, _WEIGHT_COLUMN = range(3)
_OWNER_ROLE = int(Qt.ItemDataRole.UserRole) + 1
# The source and simulation tables stop growing at about five rows, then scroll.
_TABLE_MAX_HEIGHT = 150
_SIMULATION_ROLE = int(Qt.ItemDataRole.UserRole) + 2


class PolarisationWidget(QWidget):
    """Simulate the muon polarisation and its spectrum from stored field results.

    The page lists the field results of the Magnetic Fields page and its
    saved workspaces as sources, runs simulations of a weighted selection of
    them and keeps every simulation in the project. Selecting a simulation
    shows its traces and loads its settings and sources into the form.
    """

    form_state_changed = Signal(dict)
    simulations_changed = Signal()
    open_magnetic_fields_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._document: ProjectDocument | None = None
        self._sources: list[FieldSource] = []
        self._restoring = False
        # The selected simulation, decoded, by id, with the id of the stored record
        # it was decoded from; it is dropped once its record changes or goes, or
        # another simulation is decoded.
        self._record_cache: dict[str, tuple[str, PolarisationSimulationRecord]] = {}
        # The stored record id of each listed simulation.
        self._result_ids: dict[str, str] = {}
        # The last settings the form held that were valid, saved while a box is not.
        self._last_valid_settings = PolarisationSettings()

        title = QLabel("Polarisation", self)
        style_section_title(title)
        subtitle = QLabel(
            "Simulate the muon polarisation P(t) and its spectrum from the field results of "
            "Magnetic Fields and its saved workspaces.",
            self,
        )
        subtitle.setWordWrap(True)
        style_section_subtitle(subtitle)

        self._sources_table = create_workflow_table(
            ("Use", "Field result", "Weight"),
            resize_to_contents_columns=(_USE_COLUMN, _WEIGHT_COLUMN),
            stretch_last_section=False,
            accessible_name="Field Results",
            parent=self,
        )
        self._sources_table.horizontalHeader().setSectionResizeMode(
            _SOURCE_COLUMN, QHeaderView.ResizeMode.Stretch
        )
        self._sources_table.itemChanged.connect(self._on_source_item_changed)
        self._sources_hint = QLabel(self)
        self._sources_hint.setWordWrap(True)
        style_hint_text(self._sources_hint)
        self._open_fields_button = QPushButton("Go to Magnetic Fields →", self)
        self._open_fields_button.clicked.connect(self.open_magnetic_fields_requested.emit)

        self._build_settings_controls()

        self._simulations_table = create_workflow_table(
            ("Simulation", "Geometry", "Sample", "Sources", "Status"),
            resize_to_contents_columns=(0, 1, 2, 4),
            stretch_last_section=False,
            accessible_name="Simulations",
            parent=self,
        )
        self._simulations_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        for table in (self._sources_table, self._simulations_table):
            table.setMaximumHeight(_TABLE_MAX_HEIGHT)
        # Only Sources gives way on a narrow page: the Field Results table beside it
        # lists them, and the simulation's name and status stay whole.
        self._simulations_table.horizontalHeader().setSectionResizeMode(
            3, QHeaderView.ResizeMode.Stretch
        )
        self._simulations_table.itemSelectionChanged.connect(self._on_simulation_selected)
        self._delete_shortcuts = bind_delete_shortcuts(
            self._simulations_table, self._remove_selected_simulation
        )

        self._add_button = QPushButton("Add simulation", self)
        self._add_button.setToolTip("Simulate the selected field results with these settings.")
        self._add_button.clicked.connect(self._add_simulation)
        self._recalculate_button = QPushButton("Recalculate", self)
        self._recalculate_button.setToolTip(
            "Run the selected simulation again with these settings and the current fields."
        )
        self._recalculate_button.clicked.connect(self._recalculate_simulation)
        self._remove_button = QPushButton("Delete…", self)
        self._remove_button.clicked.connect(self._remove_selected_simulation)
        self._export_button = QPushButton("Export data…", self)
        self._export_button.clicked.connect(self._export_data)

        self._status = QLabel("", self)
        self._status.setWordWrap(True)
        style_hint_text(self._status)
        self._stale_note = QLabel("", self)
        self._stale_note.setWordWrap(True)
        style_warning_text(self._stale_note)
        self._stale_note.setVisible(False)
        self._older_method_note = older_method_results_note(self)
        self._warning_note = QLabel("", self)
        self._warning_note.setWordWrap(True)
        style_warning_text(self._warning_note)
        self._warning_note.setVisible(False)
        self._estimate_note = unrelaxed_results_note(self)

        palette = current_palette()
        self._figure, self._canvas = create_plot_canvas(
            figsize=(7.0, 6.4), facecolor=palette.bg_surface, minimum_size=(420, 420)
        )
        self._plot_frame = PlotFrame(self._canvas, title="Polarisation and spectrum", parent=self)

        self._time_axis: Axes | None = None
        self._spectrum_axis: Axes | None = None
        self._field_axis: Axes | None = None
        self._empty_text: Text | None = None
        self._site_lines: list[Line2D] = []
        self._static_line: Line2D | None = None
        self._dynamic_line: Line2D | None = None
        self._spectrum_line: Line2D | None = None
        self._spectrum_fill: Any | None = None
        self._has_dynamic = False

        self._build_layout(title, subtitle)
        self._show_settings(PolarisationSettings())
        self._draw(None)
        # What the plot shows: the stored record (None for none) and the palette.
        self._drawn: tuple[str | None, object] | None = (None, current_palette())

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        """Restyle the polarisation figure in place when the application theme changes."""

        super().changeEvent(event)
        if not is_theme_change_event(event) or not hasattr(self, "_drawn"):
            return
        if self._drawn is None:
            self._show_selected_simulation()
        elif self._drawn[1] != current_palette():
            self._restyle_plot()

    # --- Public API -------------------------------------------------------------

    def set_document(
        self,
        document: ProjectDocument | None,
        form_state: Mapping[str, object] | None = None,
    ) -> None:
        """Show ``document``'s field results and simulations.

        ``form_state``, when given, is the form to show with them, restored as
        :meth:`set_form_state` does, so the plot is drawn once, for the
        simulation the form selects.
        """

        if document is not self._document:
            self._record_cache.clear()
            self._drawn = None
        self._document = document
        self._refresh_sources()
        if form_state is None:
            self._refresh_simulations()
        else:
            self._refresh_simulations(show=False)
            self.set_form_state(form_state)

    def refresh(self) -> None:
        """Re-read the field results and simulations, keeping the selection and checks."""

        self._refresh_sources()
        self._refresh_simulations(keep=self.selected_simulation_id())

    def select_sources(self, owners: Sequence[str]) -> None:
        """Use exactly the field results of ``owners`` and clear the simulation selection."""

        resolved = (
            {canonical_magnetic_field_owner(self._document, owner) for owner in owners}
            if self._document is not None
            else set(owners)
        )
        self._simulations_table.clearSelection()
        self._set_checked_owners(resolved)
        self._emit_form_state()

    def selected_simulation_id(self) -> str | None:
        rows = workflow_table_utils.selected_table_rows(self._simulations_table)
        if not rows:
            return None
        item = self._simulations_table.item(rows[0], 0)
        value = item.data(_SIMULATION_ROLE) if item is not None else None
        return str(value) if value else None

    def collect_state(self) -> dict[str, Any]:
        """The form: settings text, the checked sources and weights, the selection."""

        try:
            self._last_valid_settings = self.settings()
        except (ValueError, PolarisationError):
            pass
        return {
            "title": self._title_edit.text(),
            "settings": self._last_valid_settings.to_json(),
            "sources": [source.to_json() for source in self._checked_sources()],
            "selected_simulation": self.selected_simulation_id(),
        }

    def set_form_state(self, state: Mapping[str, object] | None) -> None:
        """Restore a form saved by :meth:`collect_state`; malformed parts take defaults."""

        state = state if isinstance(state, Mapping) else {}
        self._restoring = True
        load_warnings: tuple[str, ...] = ()
        try:
            raw_sources = state.get("sources")
            if isinstance(raw_sources, list):
                sources = []
                for item in raw_sources:
                    try:
                        sources.append(SimulationSource.from_json(item))
                    except (KeyError, TypeError, ValueError):
                        continue
            else:
                # A form never saved starts with the first field result ticked.
                sources = [
                    SimulationSource(source.owner, source.record_id, source.title)
                    for source in self._sources[:1]
                ]
            raw_settings = state.get("settings")
            lattice = (
                None
                if self._document is None
                else source_host_lattice_vectors(self._document, sources)
            )
            try:
                if isinstance(raw_settings, Mapping):
                    settings, load_warnings = PolarisationSettings.from_json_with_warnings(
                        raw_settings, lattice_vectors=lattice
                    )
                else:
                    settings = PolarisationSettings()
            except PolarisationError:
                settings = PolarisationSettings()
            self._show_settings(settings)
            self._last_valid_settings = settings
            self._title_edit.setText(str(state.get("title") or ""))
            self._fill_sources(sources)
            selected = state.get("selected_simulation")
            self._simulations_table.clearSelection()
            if selected:
                self._select_simulation(str(selected))
        finally:
            self._restoring = False
        self._show_selected_simulation()
        if load_warnings:
            self._status.setText(" ".join(load_warnings))

    def settings(self) -> PolarisationSettings:
        """The settings in the form; raises ``ValueError`` or ``PolarisationError`` when invalid."""

        geometry = self._geometry.currentData()
        polycrystalline = bool(self._sample.currentData())
        applied_mT = 0.0 if geometry == "zero_field" else self._applied_field_value()
        along_beam = self._direction(
            "crystal direction along beam",
            self._along_beam,
            strict=not polycrystalline,
            default=(0.0, 0.0, 1.0),
        )
        along_spin = self._direction(
            "crystal direction along spin",
            self._along_spin,
            strict=(not polycrystalline and geometry == "transverse"),
            default=(1.0, 0.0, 0.0),
        )
        dynamics_model = self._dynamics_model.currentData()
        if dynamics_model == "strong_collision" and not dynamics_supported(
            geometry, polycrystalline
        ):
            dynamics_model = "none"
        lambda_z = float(self._lambda_z.value()) if dynamics_model == "phenomenological" else 0.0
        sigma = float(self._sigma.value()) if dynamics_model == "phenomenological" else 0.0
        collision_rate = (
            float(self._collision_rate.value()) if dynamics_model == "strong_collision" else 0.0
        )
        return PolarisationSettings(
            geometry=geometry,
            applied_field_mT=applied_mT,
            polycrystalline=polycrystalline,
            crystal_along_beam_uvw=along_beam,
            crystal_along_spin_uvw=along_spin,
            include_nuclear_fields=self._include_nuclear_fields.isChecked(),
            dynamics_model=dynamics_model,
            lambda_z_per_us=lambda_z,
            sigma_per_us=sigma,
            collision_rate_per_us=collision_rate,
            sphere_points=int(self._sphere_points.value()),
            end_time_us=float(self._end_time.value()),
            time_points=int(self._time_points.value()),
            dynamics_method=self._dynamics_method.currentData(),
            subtract_baseline=self._subtract_baseline.isChecked(),
            apodisation_sigma_us=_optional_positive(self._apodisation_sigma, "apodisation σ"),
            apodisation_lambda_us=_optional_positive(self._apodisation_lambda, "apodisation λ"),
            padding_factor=int(self._padding.value()),
        )

    @staticmethod
    def _direction(
        name: str,
        box: VectorInput,
        *,
        strict: bool,
        default: tuple[float, float, float] = (0.0, 0.0, 1.0),
    ) -> tuple[float, float, float]:
        """The direction in ``box``; when the geometry ignores it, a bad one takes ``default``."""

        try:
            value = box.value(name)
        except ValueError:
            if strict:
                raise
            return default
        if not strict and not any(value):
            return default
        return value

    def _applied_field_value(self) -> float:
        text = self._applied_field.text().strip()
        if not text:
            return 0.0
        try:
            return float(text)
        except ValueError as exc:
            raise ValueError("applied field must be a decimal number of mT") from exc

    # --- Layout -------------------------------------------------------------------

    def _build_settings_controls(self) -> None:
        self._title_edit = QLineEdit(self)
        self._title_edit.setPlaceholderText("Simulation")
        self._title_edit.setMaxLength(80)

        self._geometry = QComboBox(self)
        for key, label in GEOMETRY_OPTIONS:
            self._geometry.addItem(label, key)
        self._geometry.setToolTip(
            "Zero field: spin along the beam (lab z). Longitudinal: applied field and spin "
            "along the beam. Transverse: applied field along the beam, spin along lab x."
        )
        self._applied_field = QLineEdit(self)
        applied_validator = QDoubleValidator(self._applied_field)
        applied_validator.setBottom(0.0)
        applied_validator.setNotation(QDoubleValidator.Notation.ScientificNotation)
        applied_validator.setLocale(QLocale.c())
        self._applied_field.setValidator(applied_validator)
        self._applied_field.setMaximumWidth(110)
        self._applied_field.setAccessibleName("Applied field (mT)")
        self._applied_field.setToolTip("Applied magnetic field along the beam (lab z) in mT.")
        self._applied_summary = QLabel("", self)
        self._applied_summary.setAccessibleName("Applied field summary")
        self._applied_summary.setWordWrap(True)
        style_hint_text(self._applied_summary)

        self._sample = QComboBox(self)
        self._sample.setAccessibleName("Sample")
        for polycrystalline, label in SAMPLE_OPTIONS:
            self._sample.addItem(label, polycrystalline)
        self._sphere_points = QSpinBox(self)
        self._sphere_points.setRange(1, MAX_SPHERE_POINTS)
        self._sphere_points.setFixedWidth(103)
        self._sphere_points.setToolTip(
            "Orientations of the applied field in a polycrystal; the zero-field average is exact."
        )
        self._along_beam = VectorInput(
            (0.0, 0.0, 1.0),
            name="Crystal [uvw] along beam",
            tooltip="Lattice direction [uvw] along the beam (lab z)",
            parent=self,
        )
        self._along_spin = VectorInput(
            (1.0, 0.0, 0.0),
            name="Crystal [uvw] along spin",
            tooltip="Lattice direction [uvw] along the transverse-field spin (lab x)",
            parent=self,
        )

        self._include_nuclear_fields = QCheckBox("Include nuclear dipolar fields", self)
        self._include_nuclear_fields.setToolTip(
            "Sum the nuclear dipolar widths of the host at each muon position."
        )
        self._dynamics_model = QComboBox(self)
        self._dynamics_model.setAccessibleName("Dynamics")
        for key, label in DYNAMICS_MODEL_OPTIONS:
            self._dynamics_model.addItem(label, key)
        self._dynamics_model.setToolTip(
            "Choose at most one relaxation model: static, phenomenological rates, or "
            "strong-collision fluctuations to a random field direction."
        )

        self._lambda_z = _rate_input("Longitudinal relaxation rate λ_z", self)
        # The form label is rich text (λ<sub>z</sub>), which a buddy would read out as markup.
        self._lambda_z.setAccessibleName("λz")
        self._sigma = _rate_input("Gaussian width σ of the oscillating part", self)
        self._sigma.setAccessibleName("σ")

        self._end_time = QDoubleSpinBox(self)
        self._end_time.setRange(0.001, 1_000.0)
        self._end_time.setDecimals(3)
        self._end_time.setSuffix(" μs")
        self._end_time.setMaximumWidth(130)
        self._end_time.setAccessibleName("End Time")
        self._time_points = QSpinBox(self)
        self._time_points.setRange(2, MAX_TIME_POINTS)
        self._time_points.setMaximumWidth(100)

        self._collision_rate = _rate_input(
            "Strong-collision fluctuation rate ν (redraws to a random field direction); 0 is static",
            self,
        )
        self._collision_rate.setAccessibleName("Collision Rate ν")
        self._dynamics_method = QComboBox(self)
        self._dynamics_method.setAccessibleName("Dynamics Method")
        for key, label in DYNAMICS_OPTIONS:
            self._dynamics_method.addItem(label, key)

        self._subtract_baseline = QCheckBox("Subtract baseline", self)
        self._apodisation_sigma = _optional_time_input("Gaussian apodisation time", self)
        self._apodisation_lambda = _optional_time_input("Exponential apodisation time", self)
        self._apodisation_sigma.setAccessibleName("Apodisation σ")
        self._apodisation_lambda.setAccessibleName("Apodisation λ")
        self._padding = QSpinBox(self)
        self._padding.setRange(1, MAX_PADDING_FACTOR)
        self._padding.setPrefix("× ")
        self._padding.setMaximumWidth(90)

        for combo in (self._geometry, self._sample, self._dynamics_model, self._dynamics_method):
            combo.currentIndexChanged.connect(self._on_setting_changed)
        for check in (self._include_nuclear_fields, self._subtract_baseline):
            check.toggled.connect(self._on_setting_changed)
        for spin in (
            self._sphere_points,
            self._lambda_z,
            self._sigma,
            self._end_time,
            self._time_points,
            self._collision_rate,
            self._padding,
        ):
            spin.valueChanged.connect(self._on_setting_changed)
        for edit in (
            self._title_edit,
            self._applied_field,
            self._apodisation_sigma,
            self._apodisation_lambda,
            self._along_beam,
            self._along_spin,
        ):
            edit.textChanged.connect(self._on_setting_changed)

    def _build_layout(self, title: QLabel, subtitle: QLabel) -> None:
        sources_group = QGroupBox("Field Results", self)
        sources_layout = QVBoxLayout(sources_group)
        sources_layout.addWidget(self._sources_table)
        hint_row = QHBoxLayout()
        hint_row.addWidget(self._sources_hint, 1)
        hint_row.addWidget(self._open_fields_button)
        sources_layout.addLayout(hint_row)

        settings_group = QGroupBox("Settings", self)
        form = QFormLayout(settings_group)
        form.addRow("Name", self._title_edit)
        form.addRow("Geometry", self._geometry)
        applied_row = QWidget(settings_group)
        style_inline_group(applied_row)
        applied_layout = QHBoxLayout(applied_row)
        applied_layout.setContentsMargins(0, 0, 0, 0)
        applied_layout.addWidget(self._applied_field)
        applied_layout.addWidget(QLabel("mT", applied_row))
        applied_layout.addWidget(self._applied_summary, 1)
        form.addRow("Applied field", applied_row)
        sample_row = QWidget(settings_group)
        style_inline_group(sample_row)
        sample_layout = QHBoxLayout(sample_row)
        sample_layout.setContentsMargins(0, 0, 0, 0)
        sample_layout.addWidget(self._sample)
        sphere_points_label = QLabel("Sphere points", sample_row)
        sphere_points_label.setBuddy(self._sphere_points)
        sample_layout.addWidget(sphere_points_label)
        sample_layout.addWidget(self._sphere_points)
        sample_layout.addStretch(1)
        form.addRow("Sample", sample_row)
        form.addRow("[uvw] along beam", self._along_beam)
        form.addRow("[uvw] along spin", self._along_spin)
        form.addRow("Nuclear fields", self._include_nuclear_fields)
        form.addRow("Dynamics", self._dynamics_model)
        form.addRow("λ<sub>z</sub>", self._lambda_z)
        form.addRow("σ", self._sigma)
        dynamics_row = QWidget(settings_group)
        style_inline_group(dynamics_row)
        dynamics_layout = QHBoxLayout(dynamics_row)
        dynamics_layout.setContentsMargins(0, 0, 0, 0)
        dynamics_layout.addWidget(self._collision_rate)
        dynamics_layout.addWidget(self._dynamics_method)
        dynamics_layout.addStretch(1)
        form.addRow("Collision rate ν", dynamics_row)
        time_row = QWidget(settings_group)
        style_inline_group(time_row)
        time_layout = QHBoxLayout(time_row)
        time_layout.setContentsMargins(0, 0, 0, 0)
        time_layout.addWidget(self._end_time)
        time_points_label = QLabel("Points", time_row)
        time_points_label.setBuddy(self._time_points)
        time_layout.addWidget(time_points_label)
        time_layout.addWidget(self._time_points)
        time_layout.addStretch(1)
        form.addRow("End time", time_row)
        form.addRow("Spectrum", self._subtract_baseline)
        apodisation_row = QWidget(settings_group)
        style_inline_group(apodisation_row)
        apodisation_layout = QHBoxLayout(apodisation_row)
        apodisation_layout.setContentsMargins(0, 0, 0, 0)
        apodisation_layout.addWidget(QLabel("σ", apodisation_row))
        apodisation_layout.addWidget(self._apodisation_sigma)
        apodisation_layout.addWidget(QLabel("λ", apodisation_row))
        apodisation_layout.addWidget(self._apodisation_lambda)
        apodisation_layout.addStretch(1)
        form.addRow("Apodisation (μs)", apodisation_row)
        form.addRow("Zero padding", self._padding)

        simulations_group = QGroupBox("Simulations", self)
        simulations_layout = QVBoxLayout(simulations_group)
        simulations_layout.addWidget(self._simulations_table)
        button_row = QHBoxLayout()
        for button in (
            self._add_button,
            self._recalculate_button,
            self._remove_button,
            self._export_button,
        ):
            button_row.addWidget(button)
        button_row.addStretch(1)
        simulations_layout.addLayout(button_row)
        simulations_layout.addWidget(self._status)
        simulations_layout.addWidget(self._stale_note)
        simulations_layout.addWidget(self._older_method_note)
        simulations_layout.addWidget(self._warning_note)
        simulations_layout.addWidget(self._estimate_note)
        simulations_layout.addWidget(self._plot_frame, 1)

        left = QWidget(self)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(sources_group)
        left_layout.addWidget(settings_group)
        left_layout.addStretch(1)
        left_scroll = controls_scroll_area(self)
        left_scroll.setWidget(left)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scrollbar_width = left_scroll.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent)
        left_scroll.setMinimumWidth(left.minimumSizeHint().width() + scrollbar_width + 4)

        body = QHBoxLayout()
        body.addWidget(left_scroll, 1)
        body.addWidget(simulations_group, 1)

        layout = QVBoxLayout(self)
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addLayout(body, 1)

    # --- Sources --------------------------------------------------------------------

    def _refresh_sources(self) -> None:
        checked = {source.owner: source.weight for source in self._checked_sources()}
        first_fill = self._sources_table.rowCount() == 0 and not checked
        self._sources = field_sources(self._document) if self._document is not None else []
        self._fill_sources(
            [
                SimulationSource(source.owner, source.record_id, source.title, weight)
                for source in self._sources
                if (weight := checked.get(source.owner)) is not None
            ]
            if not first_fill
            else [
                SimulationSource(source.owner, source.record_id, source.title)
                for source in self._sources[:1]
            ]
        )
        if self._document is None:
            text = "Open a project to simulate its polarisation."
        elif not self._sources:
            text = "No field results yet. Calculate fields on the Magnetic Fields page or in a saved workspace."
        else:
            text = "Tick the field results to simulate together; weights are shared among each result's equivalent sites."
        self._sources_hint.setText(text)
        self._open_fields_button.setVisible(self._document is not None and not self._sources)
        self._sync_controls()

    def _fill_sources(self, checked: Sequence[SimulationSource]) -> None:
        weights = {
            (
                canonical_magnetic_field_owner(self._document, source.owner)
                if self._document is not None
                else source.owner
            ): source.weight
            for source in checked
        }
        table = self._sources_table
        table.blockSignals(True)
        try:
            table.setRowCount(0)
            for row, source in enumerate(self._sources):
                table.insertRow(row)
                use = QTableWidgetItem()
                use.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
                use.setCheckState(
                    Qt.CheckState.Checked if source.owner in weights else Qt.CheckState.Unchecked
                )
                use.setData(_OWNER_ROLE, source.owner)
                table.setItem(row, _USE_COLUMN, use)
                label = QTableWidgetItem(source.label)
                label.setFlags(Qt.ItemFlag.ItemIsEnabled)
                label.setToolTip(", ".join(source.site_labels))
                table.setItem(row, _SOURCE_COLUMN, label)
                weight = QDoubleSpinBox(table)
                weight.setRange(0.0, 1_000.0)
                weight.setDecimals(2)
                weight.setMaximumWidth(90)
                weight.setValue(float(weights.get(source.owner, 1.0)))
                weight.valueChanged.connect(self._on_setting_changed)
                name_row_control(weight, "Weight for", source.label, row=row)
                table.setCellWidget(row, _WEIGHT_COLUMN, weight)
        finally:
            table.blockSignals(False)
        self._sync_applied_field()

    def _set_checked_owners(self, owners: set[str]) -> None:
        self._fill_sources(
            [
                SimulationSource(source.owner, source.record_id, source.title)
                for source in self._sources
                if source.owner in owners
            ]
        )

    def _checked_sources(self) -> list[SimulationSource]:
        sources = []
        by_owner = {source.owner: source for source in self._sources}
        for row in range(self._sources_table.rowCount()):
            item = self._sources_table.item(row, _USE_COLUMN)
            if item is None or item.checkState() != Qt.CheckState.Checked:
                continue
            owner = str(item.data(_OWNER_ROLE))
            source = by_owner.get(owner)
            if source is None:
                continue
            widget = self._sources_table.cellWidget(row, _WEIGHT_COLUMN)
            weight = float(widget.value()) if isinstance(widget, QDoubleSpinBox) else 1.0
            sources.append(SimulationSource(owner, source.record_id, source.title, weight))
        return sources

    def _on_source_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == _USE_COLUMN:
            self._sync_applied_field()
            self._on_setting_changed()

    def _sync_applied_field(self) -> None:
        """Describe the beam-axis applied field and any legacy field carried by checked sources."""

        by_owner = {source.owner: source for source in self._sources}
        checked = [by_owner[source.owner] for source in self._checked_sources()]
        zero_field = self._geometry.currentData() == "zero_field"
        if not checked:
            text = "Select field results."
        elif zero_field:
            text = "Not used in zero field."
        else:
            summary = sources_applied_field_summary(checked)
            if summary.status == "uniform":
                text = (
                    f"Along the beam (legacy results carry {summary.magnitude_T * 1e3:g} mT "
                    "if left at 0 mT)."
                )
            elif summary.status == "none":
                text = "Along the beam (lab z)."
            else:
                text = "Along the beam (lab z); enter a value to override legacy fields."
        self._applied_summary.setText(text)

    # --- Simulations --------------------------------------------------------------

    def _refresh_simulations(self, keep: str | None = None, *, show: bool = True) -> None:
        records = (
            polarisation_simulation_summaries(self._document) if self._document is not None else []
        )
        self._result_ids = {record.simulation_id: record.result_id for record in records}
        # Keep each decoded simulation whose stored record is unchanged.
        self._record_cache = {
            simulation_id: entry
            for simulation_id, entry in self._record_cache.items()
            if self._result_ids.get(simulation_id) == entry[0]
        }
        table = self._simulations_table
        table.blockSignals(True)
        try:
            table.setRowCount(0)
            for row, record in enumerate(records):
                table.insertRow(row)
                stale = self._document is not None and bool(stale_sources(self._document, record))
                status = "Stale" if stale else "Current"
                if older_method_sources(record, self._document):
                    status += ", older method"
                if record.estimate:
                    status += ", estimate"
                cells = (
                    record.title,
                    dict(GEOMETRY_OPTIONS)[record.settings.geometry],
                    dict(SAMPLE_OPTIONS)[record.settings.polycrystalline],
                    ", ".join(source.title for source in record.sources),
                    status,
                )
                for column, text in enumerate(cells):
                    item = QTableWidgetItem(text)
                    item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                    if column == 0:
                        item.setData(_SIMULATION_ROLE, record.simulation_id)
                    table.setItem(row, column, item)
            if keep:
                self._select_simulation(keep)
        finally:
            table.blockSignals(False)
        if show:
            self._show_selected_simulation()

    def _select_simulation(self, simulation_id: str) -> None:
        for row in range(self._simulations_table.rowCount()):
            item = self._simulations_table.item(row, 0)
            if item is not None and item.data(_SIMULATION_ROLE) == simulation_id:
                self._simulations_table.selectRow(row)
                return

    def _selected_record(self) -> PolarisationSimulationRecord | None:
        simulation_id = self.selected_simulation_id()
        if self._document is None or simulation_id is None:
            return None
        result_id = self._result_ids.get(simulation_id, "")
        cached = self._record_cache.get(simulation_id)
        if cached is not None and cached[0] == result_id:
            return cached[1]
        record = polarisation_simulation(self._document, simulation_id)
        if record is not None:
            self._record_cache = {simulation_id: (result_id, record)}
        return record

    def _on_simulation_selected(self) -> None:
        record = self._selected_record()
        if record is not None and not self._restoring:
            self._restoring = True
            try:
                self._show_settings(record.settings)
                self._title_edit.setText(record.title)
                self._fill_sources(record.sources)
            finally:
                self._restoring = False
        self._show_selected_simulation()
        self._emit_form_state()

    def _show_selected_simulation(self) -> None:
        record = self._selected_record()
        # Redraw only when the plot would change: another record, or another theme.
        drawn = (
            None if record is None else self._result_ids.get(record.simulation_id),
            current_palette(),
        )
        if drawn != self._drawn:
            self._draw(record)
            self._drawn = drawn
        stale = stale_sources(self._document, record) if record and self._document else []
        removed = removed_sources(self._document, record) if record and self._document else []
        self._stale_note.setText(_stale_fields_note(stale, removed))
        self._stale_note.setVisible(bool(stale))
        older = older_method_sources(record, self._document) if record else []
        self._older_method_note.setText(_older_fields_note(older, stale, removed))
        self._older_method_note.setVisible(bool(older))
        warnings = record.simulation.warnings if record is not None else ()
        self._warning_note.setText("\n".join(warnings))
        self._warning_note.setVisible(bool(warnings))
        self._estimate_note.setVisible(record is not None and record.estimate)
        self._sync_controls()

    def _add_simulation(self) -> None:
        self._run(simulation_id=None)

    def _recalculate_simulation(self) -> None:
        simulation_id = self.selected_simulation_id()
        if simulation_id is not None:
            self._run(simulation_id=simulation_id)

    def _run(self, *, simulation_id: str | None) -> None:
        document = self._document
        if document is None:
            return
        try:
            settings = self.settings()
        except (ValueError, PolarisationError) as exc:
            self._status.setText(f"Invalid settings: {exc}")
            return
        sources = self._checked_sources()
        title = self._title_edit.text().strip() or self._unused_title()
        try:
            # The worker simulates a copy of what it needs and never reads the
            # project, which may change, or be closed, once the run is cancelled.
            request = prepare_polarisation_simulation(
                document,
                title=title,
                settings=settings,
                sources=sources,
                simulation_id=simulation_id,
            )
            record = run_blocking_call(
                self,
                lambda: run_prepared_polarisation_simulation(request),
                title="Polarisation",
                description="Simulating the muon polarisation…",
                cancellable=True,
            )
        except BlockingCallCancelled:
            self._status.setText("Simulation cancelled.")
            return
        except (PolarisationError, ValueError) as exc:
            self._status.setText(f"Simulation failed: {exc}")
            return
        store_polarisation_simulation(document, record)
        self._status.setText(
            f"{record.title}: simulated {plural(len(record.simulation.static.site_labels), 'site')}."
        )
        self._refresh_simulations(keep=record.simulation_id)
        # The form first, so the save that follows carries it.
        self._emit_form_state()
        self.simulations_changed.emit()

    def _unused_title(self) -> str:
        """``Simulation N`` with the smallest N no simulation is called."""

        titles = {
            self._simulations_table.item(row, 0).text()
            for row in range(self._simulations_table.rowCount())
        }
        number = 1
        while f"Simulation {number}" in titles:
            number += 1
        return f"Simulation {number}"

    def _remove_selected_simulation(self) -> None:
        record = self._selected_record()
        if self._document is None or record is None:
            return
        if not workflow_table_utils.confirm_destructive(
            self,
            "Delete simulation",
            f"Delete the simulation '{record.title}'?",
            "Its traces and settings are deleted from the project.",
            "Delete simulation",
        ):
            return
        remove_polarisation_simulation(self._document, record.simulation_id)
        self._status.setText(f"Deleted '{record.title}'")
        self._refresh_simulations()
        # The form first, so the save that follows carries it.
        self._emit_form_state()
        self.simulations_changed.emit()

    # --- Settings -------------------------------------------------------------------

    def _show_settings(self, settings: PolarisationSettings) -> None:
        widgets: list[QWidget] = [
            self._geometry,
            self._applied_field,
            self._sample,
            self._include_nuclear_fields,
            self._dynamics_model,
            self._dynamics_method,
            self._subtract_baseline,
            self._sphere_points,
            self._lambda_z,
            self._sigma,
            self._end_time,
            self._time_points,
            self._collision_rate,
            self._padding,
        ]
        previous = [widget.blockSignals(True) for widget in widgets]
        try:
            self._geometry.setCurrentIndex(self._geometry.findData(settings.geometry))
            self._applied_field.setText(_applied_field_text(settings.applied_field_mT))
            self._sample.setCurrentIndex(self._sample.findData(settings.polycrystalline))
            self._along_beam.set_value(settings.crystal_along_beam_uvw)
            self._along_spin.set_value(settings.crystal_along_spin_uvw)
            self._sphere_points.setValue(settings.sphere_points)
            self._include_nuclear_fields.setChecked(settings.include_nuclear_fields)
            self._dynamics_model.setCurrentIndex(
                self._dynamics_model.findData(settings.dynamics_model)
            )
            self._lambda_z.setValue(settings.lambda_z_per_us)
            self._sigma.setValue(settings.sigma_per_us)
            self._end_time.setValue(settings.end_time_us)
            self._time_points.setValue(settings.time_points)
            self._collision_rate.setValue(settings.collision_rate_per_us)
            self._dynamics_method.setCurrentIndex(
                self._dynamics_method.findData(settings.dynamics_method)
            )
            self._subtract_baseline.setChecked(settings.subtract_baseline)
            self._apodisation_sigma.setText(_optional_text(settings.apodisation_sigma_us))
            self._apodisation_lambda.setText(_optional_text(settings.apodisation_lambda_us))
            self._padding.setValue(settings.padding_factor)
        finally:
            for widget, blocked in zip(widgets, previous, strict=True):
                widget.blockSignals(blocked)
        self._sync_controls()

    def _on_setting_changed(self, *_args: object) -> None:
        self._sync_controls()
        self._emit_form_state()

    def _sync_controls(self) -> None:
        geometry = self._geometry.currentData()
        zero_field = geometry == "zero_field"
        polycrystalline = bool(self._sample.currentData())
        self._applied_field.setEnabled(not zero_field)
        self._sync_applied_field()
        self._along_beam.setEnabled(not polycrystalline)
        self._along_spin.setEnabled(not polycrystalline and geometry == "transverse")
        self._sphere_points.setEnabled(polycrystalline and not zero_field)

        strong_allowed = dynamics_supported(geometry, polycrystalline)
        strong_index = self._dynamics_model.findData("strong_collision")
        model = self._dynamics_model.model()
        if isinstance(model, QStandardItemModel) and strong_index >= 0:
            item = model.item(strong_index)
            if item is not None:
                item.setEnabled(strong_allowed)
        if not strong_allowed and self._dynamics_model.currentData() == "strong_collision":
            previous = self._dynamics_model.blockSignals(True)
            try:
                self._dynamics_model.setCurrentIndex(self._dynamics_model.findData("none"))
            finally:
                self._dynamics_model.blockSignals(previous)

        active_model = self._dynamics_model.currentData()
        phenom = active_model == "phenomenological"
        strong = active_model == "strong_collision" and strong_allowed
        self._lambda_z.setEnabled(phenom)
        self._sigma.setEnabled(phenom)
        self._collision_rate.setEnabled(strong)
        self._collision_rate.setToolTip(
            "Strong-collision fluctuation rate ν (redraws to a random field direction); 0 is static."
            if strong_allowed
            else "Strong-collision dynamics need a polycrystal in zero field "
            "or in a longitudinal field."
        )
        self._dynamics_method.setEnabled(strong and self._collision_rate.value() > 0.0)
        has_sources = bool(self._sources)
        selected = self.selected_simulation_id() is not None
        self._add_button.setEnabled(self._document is not None and has_sources)
        self._recalculate_button.setEnabled(self._document is not None and selected)
        self._remove_button.setEnabled(selected)
        self._export_button.setEnabled(selected)

    def _emit_form_state(self) -> None:
        if not self._restoring:
            self.form_state_changed.emit(self.collect_state())

    # --- Plot -------------------------------------------------------------------------

    def _restyle_plot(self) -> None:
        """Recolour the current polarisation axes and artists in place, preserving zoom."""

        if self._time_axis is None or self._spectrum_axis is None:
            self._show_selected_simulation()
            return
        palette = current_palette()
        series = plot_series_colours()
        self._figure.set_facecolor(palette.bg_surface)
        for axis in (self._time_axis, self._spectrum_axis):
            style_plot_axes(axis)
        if self._field_axis is not None:
            self._field_axis.xaxis.label.set_color(palette.text_primary)
            self._field_axis.tick_params(which="both", colors=palette.text_primary)
            for spine in self._field_axis.spines.values():
                spine.set_color(palette.border)
        if self._empty_text is not None:
            self._empty_text.set_color(palette.text_muted)
        else:
            for index, line in enumerate(self._site_lines):
                line.set_color(categorical_colour(index))
            if self._static_line is not None:
                self._static_line.set_color(series.reference if self._has_dynamic else series.total)
            if self._dynamic_line is not None:
                self._dynamic_line.set_color(series.total)
            if self._spectrum_line is not None:
                self._spectrum_line.set_color(series.total)
            if self._spectrum_fill is not None:
                self._spectrum_fill.set_facecolor(to_rgba(series.total, 0.12))
                self._spectrum_fill.set_edgecolor(to_rgba(series.total, 0.12))
            if self._time_axis.get_legend() is not None:
                style_plot_legend(self._time_axis.legend(loc="upper right", fontsize="small"))
        if self._drawn is not None:
            self._drawn = (self._drawn[0], palette)
        self._canvas.draw_idle()

    def _draw(self, record: PolarisationSimulationRecord | None) -> None:
        palette = current_palette()
        self._figure.set_facecolor(palette.bg_surface)
        self._figure.clear()
        self._empty_text = None
        self._site_lines = []
        self._static_line = None
        self._dynamic_line = None
        self._spectrum_line = None
        self._spectrum_fill = None
        self._has_dynamic = False
        time_axis, spectrum_axis = self._figure.subplots(2, 1)
        self._time_axis = time_axis
        self._spectrum_axis = spectrum_axis
        for axis in (time_axis, spectrum_axis):
            style_plot_axes(axis)
        time_axis.set_xlabel(r"$t$ ($\mu$s)")
        time_axis.set_ylabel(r"$P(t)$")
        spectrum_axis.set_xlabel(r"$f$ (MHz)")
        spectrum_axis.set_ylabel("Amplitude (MHz⁻¹)")
        field_axis = spectrum_axis.secondary_xaxis(
            "top",
            functions=(
                lambda f: f / MUON_GAMMA_OVER_2PI_MHZ_T * 1e3,
                lambda b: b * MUON_GAMMA_OVER_2PI_MHZ_T / 1e3,
            ),
        )
        self._field_axis = field_axis
        field_axis.set_xlabel(r"$B$ (mT)", color=palette.text_primary)
        field_axis.tick_params(which="both", colors=palette.text_primary)
        for spine in field_axis.spines.values():
            spine.set_color(palette.border)
        if record is None:
            self._empty_text = time_axis.text(
                0.5,
                0.5,
                "Select or add a simulation.",
                ha="center",
                va="center",
                color=palette.text_muted,
                transform=time_axis.transAxes,
            )
            self._canvas.draw_idle()
            return

        series = plot_series_colours()
        static = record.simulation.static
        times = static.times_us
        sites = np.atleast_2d(static.site_polarisations)
        many = sites.shape[0] > _MAX_LEGEND_SITES
        if sites.shape[0] > 1:
            for index, (label, trace) in enumerate(zip(static.site_labels, sites, strict=True)):
                self._site_lines.append(
                    time_axis.plot(
                        times,
                        trace,
                        color=categorical_colour(index),
                        linewidth=0.6,
                        alpha=0.18 if many else 0.3,
                        label=None if many else label,
                    )[0]
                )
        dynamic = record.simulation.dynamic
        if dynamic is not None:
            self._has_dynamic = True
            self._static_line = time_axis.plot(
                times,
                static.polarisation,
                linestyle="--",
                linewidth=1.0,
                alpha=0.7,
                color=series.reference,
                label="static average",
            )[0]
            self._dynamic_line = time_axis.plot(
                times,
                dynamic.polarisation,
                linewidth=2.2,
                color=series.total,
                label=f"dynamic, ν = {dynamic.collision_rate_per_us:g} μs⁻¹",
            )[0]
        else:
            self._static_line = time_axis.plot(
                times,
                static.polarisation,
                linewidth=2.2,
                color=series.total,
                label="weighted average" if sites.shape[0] > 1 else static.site_labels[0],
            )[0]
        time_axis.set_xlim(float(times[0]), float(times[-1]))
        time_axis.set_ylim(-1.05, 1.05)
        style_plot_legend(time_axis.legend(loc="upper right", fontsize="small"))

        spectrum = record.simulation.spectrum
        nyquist = float(spectrum.frequencies_MHz[-1]) if spectrum.frequencies_MHz.size else 1.0
        self._spectrum_line = spectrum_axis.plot(
            spectrum.frequencies_MHz, spectrum.amplitudes, linewidth=1.6, color=series.total
        )[0]
        self._spectrum_fill = spectrum_axis.fill_between(
            spectrum.frequencies_MHz, spectrum.amplitudes, color=series.total, alpha=0.12
        )
        spectrum_axis.set_xlim(
            0.0, _spectrum_upper_limit(spectrum.frequencies_MHz, spectrum.amplitudes, nyquist)
        )
        spectrum_axis.set_ylim(bottom=0.0)
        self._canvas.draw_idle()

    # --- Export -----------------------------------------------------------------------

    def _export_data(self) -> None:
        record = self._selected_record()
        if record is None:
            return
        path = ask_save_path(
            self,
            "Export polarisation",
            f"{_safe_name(record.title)}.dat",
            DATA_TEXT_FORMATS,
        )
        if path is None:
            return
        document = self._document

        def _write(target: Path) -> None:
            export = export_table(
                record,
                provenance=export_provenance(
                    document, simulation_source_job_ids(document, record) if document else ()
                ),
                stale=stale_sources(document, record) if document else [],
                removed=removed_sources(document, record) if document else [],
                older=older_method_sources(record, document),
            )
            write_table_export(export, target)

        if not write_export(self, path, _write):
            return
        report_export_saved(self, path)


#: Said of a simulation while a field result it needs is missing, when Recalculate would fail.
_UNTIL_FIELDS_EXIST = "It cannot be recalculated until the removed fields exist again."


def _older_fields_note(
    older: Sequence[SimulationSource],
    stale: Sequence[SimulationSource],
    removed: Sequence[SimulationSource],
) -> str:
    """The note for a simulation that ran from the ``older`` sources' fields.

    A source also in ``stale`` has had its fields replaced or removed, so only the
    simulation is left to run again, once every source in ``removed`` has fields.
    """

    names = ", ".join(source.title for source in older)
    if removed:
        update = _UNTIL_FIELDS_EXIST
    elif all(source in stale for source in older):
        update = "Recalculate it to update."
    else:
        update = "Calculate them to update, then recalculate this simulation."
    return f"This simulation used fields of {names} calculated with an older method. {update}"


def _stale_fields_note(
    stale: Sequence[SimulationSource], removed: Sequence[SimulationSource]
) -> str:
    """The note for a simulation whose ``stale`` sources' fields were replaced or removed."""

    replaced = [source for source in stale if source not in removed]
    changes = [
        f"the fields of {', '.join(source.title for source in sources)} were {change}"
        for sources, change in ((replaced, "recalculated"), (removed, "removed"))
        if sources
    ]
    update = _UNTIL_FIELDS_EXIST if removed else "Recalculate it to use the current fields."
    return f"Stale: {' and '.join(changes)} since this simulation ran. {update}"


def export_table(
    record: PolarisationSimulationRecord,
    *,
    provenance: ExportProvenance = ExportProvenance(),
    stale: Sequence[SimulationSource] = (),
    removed: Sequence[SimulationSource] = (),
    older: Sequence[SimulationSource] = (),
) -> TableExport:
    """The simulation as a table export: its settings as notes, the time block, the spectrum block.

    ``stale`` are the sources whose fields were replaced or removed since the simulation
    ran, and ``removed`` those of them with no fields now.
    """

    static = record.simulation.static
    notes = [
        f"Simulation: {record.title}",
        f"Sources: {', '.join(f'{s.title} (weight {s.weight:g})' for s in record.sources)}",
    ]
    if record.estimate:
        notes.append(f"Estimate: {UNRELAXED_RESULTS_NOTE}")
    if older:
        notes.append(f"Older method: {_older_fields_note(older, stale, removed)}")
    for key, value in record.settings.to_json().items():
        notes.append(f"{key}: {value}")
    for warning in record.simulation.warnings:
        notes.append(f"Warning: {warning}")
    labels = _unique_column_labels(static.site_labels)
    time_columns = [
        TableColumn("t_us", static.times_us, unit="μs"),
        *(
            TableColumn(f"P_{label}", values)
            for label, values in zip(labels, np.atleast_2d(static.site_polarisations), strict=True)
        ),
        TableColumn("P_average", static.polarisation),
    ]
    if record.simulation.dynamic is not None:
        time_columns.append(TableColumn("P_dynamic", record.simulation.dynamic.polarisation))
    spectrum = record.simulation.spectrum
    spectrum_columns = (
        TableColumn("f_MHz", spectrum.frequencies_MHz, unit="MHz"),
        TableColumn("B_T", spectrum.fields_T, unit="T"),
        TableColumn("amplitude_per_MHz", spectrum.amplitudes, unit="MHz⁻¹"),
    )
    return TableExport(
        title="MuFinder polarisation export",
        sections=(
            TableSection(time_columns, title="Time domain"),
            TableSection(spectrum_columns, title="Spectrum"),
        ),
        provenance=provenance,
        notes=notes,
    )


def _spectrum_upper_limit(frequencies: np.ndarray, amplitudes: np.ndarray, nyquist: float) -> float:
    """Show the spectrum up to a little past its last significant amplitude."""

    if amplitudes.size == 0 or not np.any(amplitudes > 0.0):
        return max(nyquist, 1e-6)
    significant = np.nonzero(amplitudes >= 0.03 * float(np.max(amplitudes)))[0]
    upper = float(frequencies[significant[-1]]) * 1.15
    return min(max(upper, 1e-6), nyquist) if nyquist > 0.0 else upper


def _rate_input(tooltip: str, parent: QWidget) -> QDoubleSpinBox:
    spin = QDoubleSpinBox(parent)
    spin.setRange(0.0, 1_000.0)
    spin.setDecimals(4)
    spin.setSuffix(" μs⁻¹")
    spin.setToolTip(tooltip)
    spin.setFixedWidth(132)
    return spin


def _optional_time_input(tooltip: str, parent: QWidget) -> QLineEdit:
    edit = QLineEdit(parent)
    edit.setValidator(QDoubleValidator(0.0, 1_000_000.0, 6, edit))
    edit.setPlaceholderText("none")
    edit.setMaximumWidth(90)
    edit.setToolTip(f"{tooltip} in μs; leave empty for none.")
    return edit


def _optional_positive(edit: QLineEdit, name: str) -> float | None:
    text = edit.text().strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"{name} must be a decimal number of μs") from exc
    if not value > 0.0:
        raise ValueError(f"{name} must be > 0, or empty for none")
    return value


def _optional_text(value: float | None) -> str:
    return "" if value is None else f"{value:g}"


def _applied_field_text(value: float) -> str:
    return "0" if value == 0.0 else f"{float(value):.15g}"


def _unique_column_labels(labels: Sequence[str]) -> list[str]:
    """Column-safe site labels, numbered ``_2``, ``_3``… where two would read the same."""

    unique: list[str] = []
    for index, label in enumerate(labels, start=1):
        base = _column_label(label) or f"site{index}"
        name, count = base, 1
        while name in unique:
            count += 1
            name = f"{base}_{count}"
        unique.append(name)
    return unique


def _column_label(label: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in label).strip("_")


def _safe_name(title: str) -> str:
    return _column_label(title) or "polarisation"
