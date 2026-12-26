"""Geometry-optimisation progress on the Job Dashboard: its cell, tooltip and dialog.

The dashboard's Progress column stays narrow for small screens: it reads
``14 · 3/4`` (latest iteration · convergence criteria met / criteria tested).
Its tooltip spells out each criterion against its tolerance, and Inspect on a
running geometry optimisation opens :class:`GeometryProgressDialog`, which plots
each criterion over the iterations against its tolerance.
"""

from __future__ import annotations

from html import escape
import math
from typing import Any

from PySide6.QtCore import QEvent, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QLabel,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mufinder.castep_io.gui_metadata import unit_display_text
from mufinder.app.table_keyboard import TabStopTable
from mufinder.app.plot_canvas import PlotFrame, create_plot_canvas
from mufinder.app.screen_utils import clamped_size
from mufinder.app.theme import (
    MuFinderPalette,
    categorical_colour,
    current_palette,
    is_theme_change_event,
    plot_series_colours,
    plot_text_sizes,
    style_hint_text,
    style_plot_axes,
    use_square_top_table_corners,
)
from mufinder.castep_io.geometry_progress import GeometryIteration, GeometryProgress

STATUS_COLUMN_TOOLTIP = (
    "Where each job is, with the reason a job failed or the step a relaxation has reached.\n"
    "Hold the pointer over a cell for the details."
)


def _criterion_colour(name: str, index: int) -> str:
    """Return a CASTEP criterion's series colour, falling back to its place in the grid."""

    series = plot_series_colours()
    roles = {
        "dE/ion": series.energy,
        "|F|max": series.force,
        "|G|max": series.force,
        "|dR|max": series.displacement,
        "Smax": series.stress,
    }
    return roles.get(name, categorical_colour(index))


def progress_status_text(progress: GeometryProgress | None) -> str:
    """Return the progress shown beside a running job's status, e.g. ``step 12 of 100``."""

    if progress is None:
        return ""
    latest = progress.latest
    if latest is None:
        return "starting"
    if progress.max_iterations is not None:
        return f"step {latest.iteration} of {progress.max_iterations}"
    return f"step {latest.iteration}"


def _format_value(value: float) -> str:
    return f"{value:.2e}" if value and not 1e-2 <= abs(value) < 1e3 else f"{value:.3g}"


def progress_heading(progress: GeometryProgress) -> str:
    """Return one line naming the method, iteration, step limit and restart."""

    latest = progress.latest
    parts = [progress.method or "Geometry optimisation"]
    if latest is None:
        parts.append("waiting for the first iteration")
    elif progress.max_iterations is not None:
        parts.append(f"iteration {latest.iteration} of at most {progress.max_iterations}")
    else:
        parts.append(f"iteration {latest.iteration}")
    if progress.restart:
        parts.append(f"restart {progress.restart}")
    if progress.converged is True:
        parts.append("converged")
    elif progress.converged is False:
        parts.append("stopped without converging")
    return " · ".join(parts)


def progress_tooltip(progress: GeometryProgress | None) -> str:
    """Return the Progress cell's tooltip: each criterion against its tolerance."""

    if progress is None:
        return ""
    rows = "".join(
        "<tr>"
        f"<td>{escape(criterion.name)}</td>"
        f"<td align='right'>{_format_value(criterion.value)}</td>"
        f"<td>/ {_format_value(criterion.tolerance)} {escape(unit_display_text(criterion.unit))}</td>"
        f"<td>{'✓' if criterion.converged else '✗'}</td>"
        "</tr>"
        for criterion in (progress.latest.criteria if progress.latest is not None else ())
    )
    table = f"<table cellspacing='4'>{rows}</table>" if rows else ""
    return f"<b>{escape(progress_heading(progress))}</b>{table}"


class GeometryProgressDialog(QDialog):
    """Plot a running geometry optimisation's convergence criteria over its iterations."""

    #: Asks the window to read the job's output again now.
    refresh_requested = Signal()

    def __init__(
        self, job_label: str, progress: GeometryProgress | None, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Geometry progress - {job_label}")
        self.resize(clamped_size(self, 820, 640))

        self._heading = QLabel(self)
        self._heading.setWordWrap(True)
        hint = QLabel(
            "Each plot follows one convergence criterion over the iterations; the dashed line is its "
            "tolerance. CASTEP stops once every criterion is at or below its tolerance.",
            self,
        )
        style_hint_text(hint)
        hint.setWordWrap(True)

        self._table = TabStopTable(0, 4, self)
        self._table.setHorizontalHeaderLabels(["Criterion", "Value", "Tolerance", "Met"])
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._table.verticalHeader().setVisible(False)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        use_square_top_table_corners(self._table)

        palette = current_palette()
        self._figure, self._canvas = create_plot_canvas(
            figsize=(7.6, 4.4),
            facecolor=palette.bg_surface,
            minimum_size=(420, 300),
        )
        self._plot_frame = PlotFrame(self._canvas, title="Convergence history", parent=self)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        self._refresh_button = buttons.addButton("Refresh", QDialogButtonBox.ButtonRole.ActionRole)
        self._refresh_button.clicked.connect(self.refresh_requested)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(self._heading)
        layout.addWidget(hint)
        layout.addWidget(self._table)
        layout.addWidget(self._plot_frame, 1)
        layout.addWidget(buttons)

        self._progress: GeometryProgress | None = None
        self._drawn_palette: MuFinderPalette | None = None
        self._plotted_criteria: list[tuple[Any, str, Any, Any]] = []
        self._empty_text_artist: Any | None = None
        self.set_progress(progress)

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        """Re-apply palette-derived table foregrounds and plot styling on theme change."""

        super().changeEvent(event)
        if is_theme_change_event(event):
            self._reapply_progress_theme()

    def _reapply_progress_theme(self) -> None:
        if not hasattr(self, "_progress"):
            return
        palette = current_palette()
        latest = self._progress.latest if self._progress is not None else None
        criteria = latest.criteria if latest is not None else ()
        with QSignalBlocker(self._table):
            for row, criterion in enumerate(criteria):
                met_item = self._table.item(row, 3)
                if met_item is not None:
                    met_item.setForeground(
                        QColor(palette.success if criterion.converged else palette.danger)
                    )
        if palette != self._drawn_palette:
            self._restyle_plot()

    def _restyle_plot(self) -> None:
        """Recolour existing plot axes and artists in place, preserving zoom and history."""

        palette = current_palette()
        self._drawn_palette = palette
        self._figure.set_facecolor(palette.bg_surface)
        if self._empty_text_artist is not None:
            self._empty_text_artist.set_color(palette.text_muted)
        else:
            reference_color = plot_series_colours().reference
            for index, (axis, name, value_line, tolerance_line) in enumerate(
                self._plotted_criteria
            ):
                style_plot_axes(axis)
                value_line.set_color(_criterion_colour(name, index))
                tolerance_line.set_color(reference_color)
        self._canvas.draw_idle()

    @property
    def progress(self) -> GeometryProgress | None:
        return self._progress

    def set_progress(self, progress: GeometryProgress | None) -> None:
        self._progress = progress
        if progress is None:
            self._heading.setText(
                "No geometry-optimisation progress has been read from this job's output yet."
            )
        else:
            self._heading.setText(progress_heading(progress))
        self._fill_table(progress.latest if progress is not None else None)
        self._draw(progress)

    def _fill_table(self, latest: GeometryIteration | None) -> None:
        criteria = latest.criteria if latest is not None else ()
        palette = current_palette()
        self._table.setRowCount(len(criteria))
        for row, criterion in enumerate(criteria):
            met = QTableWidgetItem("Yes" if criterion.converged else "No")
            met.setForeground(QColor(palette.success if criterion.converged else palette.danger))
            cells = (
                QTableWidgetItem(criterion.name),
                QTableWidgetItem(
                    f"{_format_value(criterion.value)} {unit_display_text(criterion.unit)}"
                ),
                QTableWidgetItem(
                    f"{_format_value(criterion.tolerance)} {unit_display_text(criterion.unit)}"
                ),
                met,
            )
            for column, item in enumerate(cells):
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self._table.setItem(row, column, item)
        header_height = self._table.horizontalHeader().sizeHint().height()
        row_height = self._table.verticalHeader().defaultSectionSize()
        self._table.ensurePolished()  # The frame's width comes from the stylesheet.
        frame = 2 * self._table.frameWidth()
        self._table.setFixedHeight(header_height + row_height * max(1, len(criteria)) + frame)

    def _draw(self, progress: GeometryProgress | None) -> None:
        palette = current_palette()
        self._drawn_palette = palette
        self._plotted_criteria = []
        self._empty_text_artist = None
        self._figure.set_facecolor(palette.bg_surface)
        self._figure.clear()
        iterations = progress.iterations if progress is not None else ()
        names: list[str] = []
        for iteration in iterations:
            names.extend(
                criterion.name for criterion in iteration.criteria if criterion.name not in names
            )
        if not names:
            axis = self._figure.add_subplot(111)
            axis.set_axis_off()
            self._empty_text_artist = axis.text(
                0.5, 0.5, "No iterations yet", ha="center", va="center", color=palette.text_muted
            )
            self._canvas.draw_idle()
            return

        columns = 2 if len(names) > 1 else 1
        rows = math.ceil(len(names) / columns)
        for index, name in enumerate(names):
            axis = self._figure.add_subplot(rows, columns, index + 1)
            points = [
                (iteration.iteration, criterion)
                for iteration in iterations
                for criterion in iteration.criteria
                if criterion.name == name
            ]
            steps = [step for step, _criterion in points]
            unit = unit_display_text(points[-1][1].unit)
            style_plot_axes(axis, tick_labelsize=plot_text_sizes().caption)
            # dE/ion is 0 at iteration 0 and a log axis cannot show it, so
            # non-positive values are masked rather than drawn at the axis edge.
            axis.set_yscale("log", nonpositive="mask")
            (value_line,) = axis.plot(
                steps,
                [criterion.value for _step, criterion in points],
                marker="o",
                markersize=3,
                linewidth=1.4,
                color=_criterion_colour(name, index),
            )
            (tolerance_line,) = axis.plot(
                steps,
                [criterion.tolerance for _step, criterion in points],
                linestyle="--",
                linewidth=1.2,
                color=plot_series_colours().reference,
            )
            self._plotted_criteria.append((axis, name, value_line, tolerance_line))
            axis.set_title(f"{name} ({unit})" if unit else name, fontsize=plot_text_sizes().body)
            if index >= len(names) - columns:
                axis.set_xlabel("Iteration", fontsize=plot_text_sizes().caption)
            axis.xaxis.get_major_locator().set_params(integer=True)
        self._canvas.draw_idle()
