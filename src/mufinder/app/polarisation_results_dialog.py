"""Non-modal Polarisation results window for one stored simulation.

Displays a stored polarisation simulation:
- :class:`~mufinder.app.fact_card.FactCard` header with ``Sources``, ``Experiment``,
  ``Relaxation``, and ``Window and numerics`` (end time, automatic time-grid count,
  powder sphere quadrature when applicable, and zero-padding factor).
- Bounded scrollable conditional warning banners for stale or removed field sources,
  older-method field sources, unrelaxed UEP estimates, and simulation warnings (such as
  grain-field anisotropy, time-point cap, sphere-quadrature convergence, or legacy load
  notes).
- Embedded :class:`~mufinder.app.plot_canvas.PlotFrame` rendering ``P(t)`` (top,
  opening on ~20 periods of the dominant oscillation when applicable with a checkable
  ``Full window`` toggle synced to the live ``P(t)`` x-limits) and Fourier amplitude vs
  ``f`` (MHz) with a secondary ``B`` (mT) axis (bottom), supporting in-place light/dark
  theme restyling that preserves user zoom and navigation-toolbar history.
- Footer bar with ``Configure…``, ``Recalculate``, ``Export data…``, and ``Close``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from pathlib import Path
from typing import Any

from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
import numpy as np
from PySide6.QtCore import QEvent, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QCloseEvent, QResizeEvent
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.export_dialogs import (
    DATA_TEXT_FORMATS,
    ask_save_path,
    report_export_saved,
    write_export,
)
from mufinder.app.fact_card import Fact, FactCard
from mufinder.app.plot_canvas import PlotFrame, create_plot_canvas
from mufinder.app.result_notes import older_method_results_note, unrelaxed_results_note
from mufinder.app.screen_utils import clamped_size
from mufinder.app.table_keyboard import set_screen_tab_order
from mufinder.app.theme import (
    SPACING,
    categorical_colour,
    current_palette,
    form_spacing,
    is_theme_change_event,
    make_empty_state_label,
    page_margins,
    plot_series_colours,
    reading_scroll_area,
    scaled_to_text,
    style_hint_text,
    style_plot_axes,
    style_plot_legend,
    style_small_checked_tool_button,
    style_subsection_title,
    style_transparent_surface,
    style_warning_text,
)
from mufinder.app.workflow_table_utils import NO_VALUE_TEXT
from mufinder.domain.constants import MUON_GAMMA_OVER_2PI_MHZ_T
from mufinder.services.polarisation_simulations import (
    PolarisationSimulationRecord,
    SimulationSource,
    SimulationSummary,
    format_experiment_summary,
    format_relaxation_summary,
    older_fields_note,
    older_method_sources,
    out_of_date_sources,
    polarisation_export_table,
    polarisation_simulation,
    polarisation_simulation_summaries,
    recommended_initial_time_limit_us,
    removed_sources,
    simulation_source_job_ids,
    source_host_lattice_vectors,
    stale_fields_note,
    stale_sources,
)
from mufinder.services.project_document import ProjectDocument
from mufinder.services.tabular_export import export_provenance, write_table_export

# Above this many sites, per-site traces collapse into one legend entry.
_MAX_LEGEND_SITES = 4
# Scrollable warning banners height bounds at 1x text scale (keeps plot unclipped at 860x540).
_MIN_BANNERS_HEIGHT = 44
_MAX_BANNERS_HEIGHT = 96


def _safe_filename_stem(label: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in label.strip())
    return cleaned.strip("_") or "polarisation"


def _format_sources_summary(sources: Sequence[SimulationSource]) -> str:
    """Format simulation source titles, adding normalised percentage weights when multiple."""

    if not sources:
        return NO_VALUE_TEXT
    if len(sources) == 1:
        source = sources[0]
        return source.title.strip() or source.owner
    weights = [max(0.0, float(source.weight)) for source in sources]
    total = sum(weights)
    parts: list[str] = []
    for source, weight in zip(sources, weights, strict=True):
        label = source.title.strip() or source.owner
        if total > 0.0:
            pct = 100.0 * weight / total
            pct_text = f"{round(pct)}%" if abs(pct - round(pct)) < 0.05 else f"{pct:.1f}%"
            parts.append(f"{label} ({pct_text})")
        else:
            parts.append(label)
    return ", ".join(parts)


def _format_numerics_summary(record: PolarisationSimulationRecord) -> str:
    """Format end time and recorded automatic numerical parameters for the header FactCard."""

    params = record.simulation.numerical_parameters
    parts = [f"{record.settings.end_time_us:g} μs"]
    raw_points = params.get("time_points")
    if isinstance(raw_points, (int, np.integer)) and not isinstance(raw_points, bool):
        count = int(raw_points)
        parts.append(f"{count:,} {'point' if count == 1 else 'points'}")
    raw_sphere = params.get("sphere_points")
    if isinstance(raw_sphere, (int, np.integer)) and not isinstance(raw_sphere, bool):
        sphere_count = int(raw_sphere)
        parts.append(f"{sphere_count:,} sphere {'point' if sphere_count == 1 else 'points'}")
    raw_padding = params.get("padding_factor")
    if isinstance(raw_padding, (int, np.integer)) and not isinstance(raw_padding, bool):
        parts.append(f"{int(raw_padding)}× padding")
    return " · ".join(parts)


def _format_time_number(value: float) -> str:
    """Format a time coordinate in microseconds concisely without trailing zeros."""

    if abs(value) < 1e-12:
        return "0"
    mag = abs(value)
    if mag >= 10.0:
        text = f"{value:.1f}".rstrip("0").rstrip(".")
    elif mag >= 0.1:
        text = f"{value:.2f}".rstrip("0").rstrip(".")
    else:
        text = f"{value:.3g}"
    return "0" if text in {"-0", "-0.0"} else text


def _format_zoom_time_us(value: float) -> str:
    """Format a computed initial zoom bound concisely in microseconds."""

    return f"{_format_time_number(value)} μs"


def _spectrum_upper_limit(frequencies: np.ndarray, amplitudes: np.ndarray, nyquist: float) -> float:
    """Show the spectrum up to a little past its last significant amplitude."""

    if amplitudes.size == 0 or not np.any(amplitudes > 0.0):
        return max(nyquist, 1e-6)
    significant = np.nonzero(amplitudes >= 0.03 * float(np.max(amplitudes)))[0]
    upper = float(frequencies[significant[-1]]) * 1.15
    if upper <= 0.0:
        return max(nyquist, 1e-6)
    return min(upper, nyquist) if nyquist > 0.0 else upper


def _same_plotted_simulation(
    first: PolarisationSimulationRecord | None,
    second: PolarisationSimulationRecord,
) -> bool:
    """Return whether ``first`` and ``second`` hold identical plotted traces and spectrum."""

    if first is None:
        return False
    a = first.simulation
    b = second.simulation
    if a.static.site_labels != b.static.site_labels:
        return False
    if not (
        np.array_equal(a.static.times_us, b.static.times_us)
        and np.array_equal(a.static.site_polarisations, b.static.site_polarisations)
        and np.array_equal(a.static.polarisation, b.static.polarisation)
    ):
        return False
    if (a.dynamic is None) != (b.dynamic is None):
        return False
    if a.dynamic is not None and b.dynamic is not None:
        if a.dynamic.collision_rate_per_us != b.dynamic.collision_rate_per_us:
            return False
        if not np.array_equal(a.dynamic.polarisation, b.dynamic.polarisation):
            return False
    return bool(
        np.array_equal(a.spectrum.frequencies_MHz, b.spectrum.frequencies_MHz)
        and np.array_equal(a.spectrum.amplitudes, b.spectrum.amplitudes)
    )


def _simulation_decode_key(
    document: ProjectDocument,
    summary: SimulationSummary,
) -> tuple[object, ...]:
    """Return a cache key sensitive to both stored record identity and host-lattice context."""

    host_struct = (
        document.structures.get(summary.host_structure_id)
        if summary.host_structure_id is not None
        else None
    )
    lattice = (
        host_struct.lattice_vectors
        if host_struct is not None and host_struct.lattice_vectors
        else source_host_lattice_vectors(document, summary.sources)
    )
    lattice_key = (
        tuple(tuple(float(val) for val in row) for row in lattice) if lattice is not None else None
    )
    return (summary.result_id, summary.host_structure_id, summary.settings, lattice_key)


class PolarisationResultsDialog(QDialog):
    """Non-modal plot and results window for one stored polarisation simulation."""

    configure_requested = Signal(object)
    recalculate_requested = Signal(object)

    def __init__(
        self,
        document: ProjectDocument,
        simulation_id: str,
        parent: QWidget | None = None,
        *,
        on_configure: Callable[[str], None] | None = None,
        on_recalculate: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("polarisationResultsDialog")
        self.setModal(False)
        self._document: ProjectDocument | None = document
        self._simulation_id = str(simulation_id)
        self._record: PolarisationSimulationRecord | None = None
        self._cached_decode_key: tuple[object, ...] | None = None
        self._drawn_palette: object | None = None
        self._time_start_us = 0.0
        self._time_end_us = 10.0
        self._initial_time_limit_us: float | None = None

        self._time_axis: Axes | None = None
        self._time_xlim_cid: int | None = None
        self._spectrum_axis: Axes | None = None
        self._field_axis: Axes | None = None
        self._figure_legend: Legend | None = None
        self._site_lines: list[Line2D] = []
        self._static_line: Line2D | None = None
        self._dynamic_line: Line2D | None = None
        self._spectrum_line: Line2D | None = None
        self._spectrum_fill: Any | None = None
        self._has_dynamic = False

        if on_configure is not None:
            self.configure_requested.connect(on_configure)
        if on_recalculate is not None:
            self.recalculate_requested.connect(on_recalculate)

        self.setMinimumSize(860, 540)
        self.resize(clamped_size(self, 1120, 760))

        self._fact_card = FactCard(accessible_name="Polarisation simulation summary", parent=self)

        self._banners_scroll = reading_scroll_area(self)
        self._banners_scroll.setObjectName("polarisationWarningsScrollArea")
        self._banners_scroll.setAccessibleName("Simulation warnings")
        self._banners_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._banners_scroll.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        self._banners_container = QWidget(self._banners_scroll)
        style_transparent_surface(self._banners_container)
        banners_layout = QVBoxLayout(self._banners_container)
        banners_layout.setContentsMargins(0, 0, 0, 0)
        banners_layout.setSpacing(SPACING.xs)

        self._stale_banner = QLabel("", self._banners_container)
        self._stale_banner.setTextFormat(Qt.TextFormat.PlainText)
        self._stale_banner.setWordWrap(True)
        style_warning_text(self._stale_banner)
        self._stale_banner.setVisible(False)

        self._older_method_banner = older_method_results_note(self._banners_container)
        self._older_method_banner.setTextFormat(Qt.TextFormat.PlainText)
        self._estimate_banner = unrelaxed_results_note(self._banners_container)
        self._estimate_banner.setTextFormat(Qt.TextFormat.PlainText)

        self._warning_banner = QLabel("", self._banners_container)
        self._warning_banner.setTextFormat(Qt.TextFormat.PlainText)
        self._warning_banner.setWordWrap(True)
        style_warning_text(self._warning_banner)
        self._warning_banner.setVisible(False)

        self._banners: tuple[QLabel, ...] = (
            self._stale_banner,
            self._older_method_banner,
            self._estimate_banner,
            self._warning_banner,
        )
        for banner in self._banners:
            banners_layout.addWidget(banner)
        self._banners_scroll.setWidget(self._banners_container)
        self._banners_scroll.setVisible(False)

        self._stack = QStackedWidget(self)
        self._empty_page = self._build_empty_page()
        self._plot_page = self._build_plot_page()
        self._stack.addWidget(self._empty_page)
        self._stack.addWidget(self._plot_page)

        # Footer controls.
        self._configure_button = QPushButton("Configure…", self)
        self._configure_button.setAutoDefault(False)
        self._configure_button.setToolTip(
            "Edit sources, experiment geometry, relaxation, or time window for this simulation."
        )
        self._configure_button.clicked.connect(self._emit_configure)

        self._recalculate_button = QPushButton("Recalculate", self)
        self._recalculate_button.setAutoDefault(False)
        self._recalculate_button.setToolTip(
            "Run this simulation again with the current field results."
        )
        self._recalculate_button.clicked.connect(self._emit_recalculate)

        self._export_button = QPushButton("Export data…", self)
        self._export_button.setAutoDefault(False)
        self._export_button.setToolTip(
            "Export the polarisation traces and Fourier spectrum as DAT or text."
        )
        self._export_button.clicked.connect(self._export_data)

        self._button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        self._button_box.rejected.connect(self.reject)
        close_button = self._button_box.button(QDialogButtonBox.StandardButton.Close)
        if close_button is not None:
            close_button.setDefault(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(page_margins())
        root.setSpacing(form_spacing())
        root.addWidget(self._fact_card)
        root.addWidget(self._banners_scroll)
        root.addWidget(self._stack, 1)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(SPACING.sm)
        footer.addWidget(self._configure_button)
        footer.addWidget(self._recalculate_button)
        footer.addWidget(self._export_button)
        footer.addStretch(1)
        footer.addWidget(self._button_box)
        root.addLayout(footer)

        self.refresh(document)

    @property
    def simulation_id(self) -> str:
        """Return the ``simulation_id`` displayed by this window."""

        return self._simulation_id

    # --- Lifecycle & theme events -------------------------------------------

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        """Restyle the polarisation figure in place when the application theme changes."""

        super().changeEvent(event)
        if not is_theme_change_event(event):
            return
        palette = current_palette()
        if self._drawn_palette is None or palette == self._drawn_palette:
            return
        self._restyle_plot()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 - Qt API naming.
        super().resizeEvent(event)
        self._update_banners_height()

    def done(self, result: int) -> None:
        self._release_popped_out_plot()
        super().done(result)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API naming.
        self._release_popped_out_plot()
        super().closeEvent(event)

    def _release_popped_out_plot(self) -> None:
        if hasattr(self, "_plot_frame"):
            self._plot_frame.show_here()

    # --- Page builders ------------------------------------------------------

    def _build_empty_page(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        self._empty_label = make_empty_state_label(
            "This simulation is no longer in the project.", parent=page
        )
        layout.addWidget(self._empty_label, 1)
        return page

    def _build_plot_page(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(SPACING.xs)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(SPACING.sm)
        heading = QLabel("Polarisation and spectrum", page)
        style_subsection_title(heading)
        self._window_hint_label = QLabel("", page)
        self._window_hint_label.setTextFormat(Qt.TextFormat.PlainText)
        style_hint_text(self._window_hint_label)
        self._full_window_button = QToolButton(page)
        style_small_checked_tool_button(self._full_window_button)
        self._full_window_button.setText("Full window")
        self._full_window_button.setAccessibleName("Full window")
        self._full_window_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self._full_window_button.setCheckable(True)
        self._full_window_button.setAutoRaise(False)
        self._full_window_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._full_window_button.toggled.connect(self._on_full_window_toggled)

        header.addWidget(heading)
        header.addWidget(self._window_hint_label, 1)
        header.addWidget(self._full_window_button)
        layout.addLayout(header)

        palette = current_palette()
        self._figure, self._canvas = create_plot_canvas(
            figsize=(7.6, 5.4),
            facecolor=palette.bg_surface,
            minimum_size=(400, 280),
        )
        self._plot_frame = PlotFrame(self._canvas, title="Polarisation and spectrum", parent=page)
        layout.addWidget(self._plot_frame, 1)
        return page

    # --- Live refresh -------------------------------------------------------

    def refresh(self, document: ProjectDocument | None) -> None:
        """Reload simulation metadata, banners, buttons, and plots from ``document``."""

        self._document = document
        summary = (
            next(
                (
                    item
                    for item in polarisation_simulation_summaries(document, all_hosts=True)
                    if item.simulation_id == self._simulation_id
                ),
                None,
            )
            if document is not None
            else None
        )
        if document is None or summary is None:
            self._show_unavailable_state()
            return

        decode_key = _simulation_decode_key(document, summary)
        if decode_key == self._cached_decode_key and self._record is not None:
            record = self._record
            traces_changed = False
        else:
            decoded = polarisation_simulation(document, self._simulation_id)
            if decoded is None:
                self._show_unavailable_state()
                return
            traces_changed = not _same_plotted_simulation(self._record, decoded)
            record = decoded
            self._record = record
            self._cached_decode_key = decode_key

        label = record.title.strip() or "Simulation"
        self.setWindowTitle(f"Polarisation simulation — {label}")
        popped = self._plot_frame.popped_out_window
        if popped is not None:
            popped.setWindowTitle(f"{self.windowTitle()} - {self._plot_frame.title}")

        input_facts: list[Fact] = [
            ("Sources", _format_sources_summary(record.sources)),
            ("Experiment", format_experiment_summary(record.settings)),
            ("Relaxation", format_relaxation_summary(record.settings)),
        ]
        numerics_facts: list[Fact] = [("Window and numerics", _format_numerics_summary(record))]
        self._fact_card.set_groups([input_facts, numerics_facts])
        self._fact_card.setVisible(True)

        stale = stale_sources(document, record)
        removed = removed_sources(document, record)
        out_of_date = out_of_date_sources(document, record)
        if stale or removed or out_of_date:
            self._stale_banner.setText(stale_fields_note(stale, removed, out_of_date=out_of_date))
            self._stale_banner.setVisible(True)
        else:
            self._stale_banner.setText("")
            self._stale_banner.setVisible(False)

        older = older_method_sources(record, document)
        if older:
            self._older_method_banner.setText(older_fields_note(older, stale, removed))
            self._older_method_banner.setVisible(True)
        else:
            self._older_method_banner.setVisible(False)

        self._estimate_banner.setVisible(record.estimate)

        warnings = [str(item).strip() for item in record.simulation.warnings if str(item).strip()]
        if warnings:
            self._warning_banner.setText("\n".join(warnings))
            self._warning_banner.setVisible(True)
        else:
            self._warning_banner.setText("")
            self._warning_banner.setVisible(False)

        self._update_banners_height()

        self._configure_button.setEnabled(True)
        self._configure_button.setToolTip(
            "Edit sources, experiment geometry, relaxation, or time window for this simulation."
        )
        if removed:
            removed_names = ", ".join(source.title.strip() or source.owner for source in removed)
            self._recalculate_button.setEnabled(False)
            self._recalculate_button.setToolTip(
                f"Cannot recalculate because the field results of {removed_names} were removed."
            )
        elif out_of_date:
            edited_names = ", ".join(source.title.strip() or source.owner for source in out_of_date)
            self._recalculate_button.setEnabled(False)
            self._recalculate_button.setToolTip(
                f"Cannot recalculate because the local-field inputs of {edited_names} were edited. "
                "Recalculate them on Local fields first."
            )
        else:
            self._recalculate_button.setEnabled(True)
            self._recalculate_button.setToolTip(
                "Run this simulation again with the current field results."
            )
        self._export_button.setEnabled(True)

        self._stack.setCurrentWidget(self._plot_page)
        if traces_changed or self._time_axis is None:
            self._draw_plot(record)
        elif self._drawn_palette != current_palette():
            self._restyle_plot()

        set_screen_tab_order(self)

    def _update_banners_height(self) -> None:
        visible_banners = [banner for banner in self._banners if not banner.isHidden()]
        if not visible_banners:
            self._banners_scroll.setVisible(False)
            self._banners_scroll.setMinimumHeight(0)
            self._banners_scroll.setMaximumHeight(0)
            return

        self._banners_scroll.setVisible(True)
        margins = page_margins()
        vm = self._banners_scroll.viewportMargins()
        frame_px = 2 * self._banners_scroll.frameWidth()
        fallback_w = self.width() - margins.left() - margins.right() - vm.left() - vm.right()
        avail_w = max(self._banners_scroll.viewport().width(), fallback_w, 200)
        content_h = 0
        for index, banner in enumerate(visible_banners):
            if index:
                content_h += SPACING.xs
            label_h = banner.heightForWidth(avail_w)
            content_h += label_h if label_h > 0 else banner.sizeHint().height()
        needed = content_h + vm.top() + vm.bottom() + frame_px

        min_cap = scaled_to_text(_MIN_BANNERS_HEIGHT)
        max_cap = scaled_to_text(_MAX_BANNERS_HEIGHT)
        fact_w = max(self.width() - margins.left() - margins.right(), 200)
        fact_h = (
            self._fact_card.heightForWidth(fact_w)
            if self._fact_card.hasHeightForWidth()
            else self._fact_card.sizeHint().height()
        )
        header_h = max(
            self._full_window_button.sizeHint().height(),
            self._window_hint_label.sizeHint().height(),
        )
        footer_h = max(
            self._configure_button.sizeHint().height(),
            self._button_box.sizeHint().height(),
        )
        chrome_h = (
            margins.top()
            + margins.bottom()
            + max(fact_h, 0)
            + header_h
            + footer_h
            + 4 * form_spacing()
            + SPACING.xs
        )
        room = self.height() - chrome_h - self._canvas.minimumHeight()
        effective_max = min(max_cap, max(min_cap, room))
        self._banners_scroll.setMinimumHeight(min(needed, min_cap))
        self._banners_scroll.setMaximumHeight(min(needed, effective_max))

    def _show_unavailable_state(self) -> None:
        self._plot_frame.show_here()
        self.setWindowTitle("Polarisation simulation")
        self._fact_card.setVisible(False)
        self._stale_banner.setText("")
        self._stale_banner.setVisible(False)
        self._older_method_banner.setVisible(False)
        self._estimate_banner.setVisible(False)
        self._warning_banner.setText("")
        self._warning_banner.setVisible(False)
        self._update_banners_height()
        self._record = None
        self._cached_decode_key = None
        self._initial_time_limit_us = None
        self._clear_plot_artists()
        self._figure.clear()
        self._drawn_palette = None
        self._empty_label.setText("This simulation is no longer in the project.")
        self._stack.setCurrentWidget(self._empty_page)
        self._configure_button.setEnabled(False)
        self._configure_button.setToolTip("This simulation is no longer in the project.")
        self._recalculate_button.setEnabled(False)
        self._recalculate_button.setToolTip("This simulation is no longer in the project.")
        self._export_button.setEnabled(False)
        set_screen_tab_order(self)

    # --- Plot rendering & zoom ----------------------------------------------

    def _clear_plot_artists(self) -> None:
        if self._time_axis is not None and self._time_xlim_cid is not None:
            self._time_axis.callbacks.disconnect(self._time_xlim_cid)
        if self._figure_legend is not None:
            self._figure_legend.remove()
        self._figure_legend = None
        self._time_xlim_cid = None
        self._time_axis = None
        self._spectrum_axis = None
        self._field_axis = None
        self._site_lines = []
        self._static_line = None
        self._dynamic_line = None
        self._spectrum_line = None
        self._spectrum_fill = None
        self._has_dynamic = False

    def _draw_plot(self, record: PolarisationSimulationRecord) -> None:
        palette = current_palette()
        series = plot_series_colours()
        self._figure.set_facecolor(palette.bg_surface)
        self._clear_plot_artists()
        self._figure.clear()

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

        static = record.simulation.static
        times = np.asarray(static.times_us, dtype=float)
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
                label="Static average",
            )[0]
            self._dynamic_line = time_axis.plot(
                times,
                dynamic.polarisation,
                linewidth=2.2,
                color=series.total,
                label=f"Dynamic, ν = {dynamic.collision_rate_per_us:g} μs⁻¹",
            )[0]
        else:
            first_label = static.site_labels[0] if static.site_labels else "P(t)"
            self._static_line = time_axis.plot(
                times,
                static.polarisation,
                linewidth=2.2,
                color=series.total,
                label="Weighted average" if sites.shape[0] > 1 else first_label,
            )[0]

        if times.size >= 2:
            self._time_start_us = float(times[0])
            self._time_end_us = float(times[-1])
        else:
            self._time_start_us = 0.0
            self._time_end_us = max(float(record.settings.end_time_us), 1e-6)

        self._initial_time_limit_us = recommended_initial_time_limit_us(record.simulation)
        if self._initial_time_limit_us is not None:
            zoom_end = min(self._time_start_us + self._initial_time_limit_us, self._time_end_us)
            time_axis.set_xlim(self._time_start_us, zoom_end)
            with QSignalBlocker(self._full_window_button):
                self._full_window_button.setVisible(True)
                self._full_window_button.setEnabled(True)
        else:
            time_axis.set_xlim(self._time_start_us, self._time_end_us)
            with QSignalBlocker(self._full_window_button):
                self._full_window_button.setChecked(True)
                self._full_window_button.setEnabled(False)
                self._full_window_button.setVisible(False)
                self._full_window_button.setToolTip("Already showing the full time window.")

        self._time_xlim_cid = time_axis.callbacks.connect(
            "xlim_changed", self._on_time_xlim_changed
        )
        self._sync_time_window_state()
        time_axis.set_ylim(-1.05, 1.05)
        self._apply_time_legend()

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
        self._drawn_palette = palette
        if self._canvas.toolbar is not None and hasattr(self._canvas.toolbar, "update"):
            self._canvas.toolbar.update()
        self._canvas.draw_idle()

    def _on_full_window_toggled(self, checked: bool) -> None:
        if self._time_axis is None:
            return
        if checked or self._initial_time_limit_us is None:
            x_upper = self._time_end_us
        else:
            x_upper = min(self._time_start_us + self._initial_time_limit_us, self._time_end_us)
        self._time_axis.set_xlim(self._time_start_us, x_upper)
        self._sync_time_window_state()
        self._canvas.draw_idle()

    def _on_time_xlim_changed(self, _axis: Axes) -> None:
        self._sync_time_window_state()

    def _sync_time_window_state(self) -> None:
        if self._time_axis is None:
            return
        x0, x1 = self._time_axis.get_xlim()
        lo, hi = (min(float(x0), float(x1)), max(float(x0), float(x1)))
        span = max(self._time_end_us - self._time_start_us, 1e-12)
        tol = max(1e-4 * span, 1e-9)
        is_full = math.isclose(lo, self._time_start_us, abs_tol=tol) and math.isclose(
            hi, self._time_end_us, abs_tol=tol
        )

        if self._initial_time_limit_us is not None:
            with QSignalBlocker(self._full_window_button):
                self._full_window_button.setChecked(is_full)
            self._full_window_button.setToolTip(
                "Return P(t) to the first ~20 periods of the dominant oscillation."
                if is_full
                else "Show the full simulated time window on P(t)."
            )

        end_text = f"{self._time_end_us:g} μs"
        if is_full:
            self._window_hint_label.setText(f"Showing full {end_text} time window.")
            return

        if self._initial_time_limit_us is not None:
            zoom_end = min(self._time_start_us + self._initial_time_limit_us, self._time_end_us)
            is_initial = math.isclose(lo, self._time_start_us, abs_tol=tol) and math.isclose(
                hi, zoom_end, abs_tol=tol
            )
            if is_initial:
                self._window_hint_label.setText(
                    f"Showing first {_format_zoom_time_us(zoom_end)} (~20 periods) of {end_text}."
                )
                return

        self._window_hint_label.setText(
            f"Showing {_format_time_number(lo)}–{_format_time_number(hi)} μs of {end_text}."
        )

    def _restyle_plot(self) -> None:
        """Recolour axes, artists, legend, and secondary B axis in place without clearing."""

        palette = current_palette()
        if self._time_axis is None or self._spectrum_axis is None:
            self._drawn_palette = palette
            return
        series = plot_series_colours()
        self._figure.set_facecolor(palette.bg_surface)
        for axis in (self._time_axis, self._spectrum_axis):
            style_plot_axes(axis)
        if self._field_axis is not None:
            self._field_axis.xaxis.label.set_color(palette.text_primary)
            self._field_axis.tick_params(which="both", colors=palette.text_primary)
            for spine in self._field_axis.spines.values():
                spine.set_color(palette.border)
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
        if self._figure_legend is not None:
            self._apply_time_legend()
        self._drawn_palette = palette
        self._canvas.draw_idle()

    def _apply_time_legend(self) -> None:
        if self._time_axis is None:
            return
        # A legend replaced on axes that stay keeps its size, as their labels do.
        text_size = None
        if self._figure_legend is not None:
            text_size = self._figure_legend.get_texts()[0].get_fontsize()
            self._figure_legend.remove()
            self._figure_legend = None

        handles: list[Line2D] = []
        labels: list[str] = []
        if len(self._site_lines) > _MAX_LEGEND_SITES:
            handles.append(
                Line2D(
                    [],
                    [],
                    color=current_palette().text_muted,
                    linewidth=0.9,
                    alpha=0.7,
                )
            )
            labels.append(f"{len(self._site_lines)} individual sites")
        else:
            for line in self._site_lines:
                label = str(line.get_label())
                if label and not label.startswith("_"):
                    handles.append(line)
                    labels.append(label)
        for line in (self._static_line, self._dynamic_line):
            if line is None:
                continue
            label = str(line.get_label())
            if label and not label.startswith("_"):
                handles.append(line)
                labels.append(label)
        if not handles:
            return
        ncol = len(labels) if len(labels) <= 4 else 3
        self._figure_legend = self._figure.legend(
            handles,
            labels,
            loc="outside lower center",
            ncol=ncol,
            fontsize=text_size,
        )
        style_plot_legend(self._figure_legend)

    # --- Actions & exports --------------------------------------------------

    def _emit_configure(self) -> None:
        if self._record is not None:
            self.configure_requested.emit(self._simulation_id)

    def _emit_recalculate(self) -> None:
        if self._record is not None:
            self.recalculate_requested.emit(self._simulation_id)

    def _export_data(self) -> None:
        record = self._record
        if record is None:
            return
        path = ask_save_path(
            self,
            "Export polarisation",
            f"{_safe_filename_stem(record.title)}.dat",
            DATA_TEXT_FORMATS,
        )
        if path is None:
            return
        document = self._document

        def _write(target: Path) -> None:
            export = polarisation_export_table(
                record,
                provenance=export_provenance(
                    document,
                    simulation_source_job_ids(document, record) if document is not None else (),
                ),
                stale=stale_sources(document, record) if document is not None else (),
                removed=removed_sources(document, record) if document is not None else (),
                older=older_method_sources(record, document),
            )
            write_table_export(export, target)

        if not write_export(self, path, _write):
            return
        report_export_saved(self, path)


__all__ = ["PolarisationResultsDialog"]
