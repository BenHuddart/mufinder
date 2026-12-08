"""Magnetic Fields field-distribution plot and its data export."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from matplotlib.ticker import ScalarFormatter
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QVBoxLayout, QWidget

from mufinder.app.export_dialogs import (
    DATA_TEXT_FORMATS,
    ask_save_path,
    report_export_saved,
    write_export,
)
from mufinder.app.plot_canvas import create_plot_canvas
from mufinder.app.theme import (
    categorical_colour,
    current_palette,
    plot_series_colours,
    style_plot_axes,
    style_plot_legend,
)
from mufinder.persistence.codec import float_triplet
from mufinder.science.field_histograms import (
    DistributionSeries,
    averaged_density_intervals,
    common_binned_series,
    density_steps_with_zero_baseline,
    distribution_series,
    field_axis_limits,
    histogram_edges_from_centres,
    interval_steps_with_zero_baseline,
    merge_identical_curves,
    merge_identical_single_valued,
    partition_single_valued_series,
    unique_column_names,
)
from mufinder.science.magnetic_fields import MagneticFieldError
from mufinder.services.magnetic_field_results import (
    OLDER_METHOD_RESULTS_NOTE,
    UNRELAXED_SITE_NOTE,
)
from mufinder.services.tabular_export import (
    ExportProvenance,
    TableColumn,
    TableExport,
    TableSection,
    write_table_export,
)


class MagneticFieldDistributionDialog(QDialog):
    """Plot an incommensurate magnetic-field magnitude probability density."""

    def __init__(
        self,
        results: object | Sequence[object],
        parent: QWidget | None = None,
        *,
        estimate: bool = False,
        older_method: bool = False,
        provenance: ExportProvenance = ExportProvenance(),
    ) -> None:
        super().__init__(parent)
        self._results = self._coerce_results(results)
        self._estimate = estimate
        self._older_method = older_method
        self._provenance = provenance
        self._series_error: str | None = None
        label = self._title_label()
        self.setWindowTitle(f"Field distribution - {label}")
        self.resize(760, 520)

        palette = current_palette()
        self._figure, self._canvas = create_plot_canvas(
            figsize=(7.2, 4.6),
            facecolor=palette.bg_surface,
            minimum_size=(400, 280),
        )

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        self._export_button = buttons.addButton(
            "Export data…", QDialogButtonBox.ButtonRole.ActionRole
        )
        self._export_button.clicked.connect(self._export_data)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(self._canvas, 1)
        layout.addWidget(buttons)

        self._draw_plot()
        self._export_button.setEnabled(self._series_error is None)

    def _draw_plot(self) -> None:
        palette = current_palette()
        self._figure.clear()
        axis = self._figure.add_subplot(111)
        style_plot_axes(axis)
        axis.set_xlabel(r"$B$ (T)")
        axis.set_ylabel(r"$p(B)$ ($\mathrm{T}^{-1}$)")
        # Wrapped: constrained layout makes room for the lines, and the title stays whole.
        axis.set_title(self._title_label(), wrap=True)
        x_formatter = ScalarFormatter(useOffset=False)
        x_formatter.set_scientific(False)
        axis.xaxis.set_major_formatter(x_formatter)

        try:
            series = self._distribution_series()
        except MagneticFieldError as exc:
            # Samples binned here (no stored histogram) may hold a non-finite field.
            series = []
            self._series_error = str(exc)

        if not series:
            axis.text(
                0.5,
                0.5,
                "No distribution samples available."
                if self._series_error is None
                else f"Distribution unavailable: {self._series_error}.",
                ha="center",
                va="center",
                color=palette.text_muted,
                transform=axis.transAxes,
            )
            self._canvas.draw_idle()
            return

        total_sites = len(series)
        continuous, single_valued = partition_single_valued_series(series)
        common_edges: np.ndarray | None = None
        if len(continuous) > 1:
            common = common_binned_series(continuous)
            if common is not None:
                continuous, common_edges = common

        x_limits = [
            field_axis_limits(centres, magnitudes)
            for centres, _densities, magnitudes, _label in series
        ]
        low = min(limit[0] for limit in x_limits)
        high = max(limit[1] for limit in x_limits)
        if common_edges is None:
            for centres, _densities, _magnitudes, _label in continuous:
                edges = histogram_edges_from_centres(centres, low, high)
                low = min(low, float(edges[0]))
                high = max(high, float(edges[-1]))

        merged_curves = merge_identical_curves(continuous)
        merged_lines = merge_identical_single_valued(single_valued)

        y_max = 0.0
        colour_index = 0
        for curve in merged_curves:
            if common_edges is None:
                plot_x, plot_y = density_steps_with_zero_baseline(
                    curve.centres_T, curve.densities_per_T, low, high
                )
            else:
                plot_x, plot_y = interval_steps_with_zero_baseline(
                    common_edges, curve.densities_per_T, low, high
                )
            line = axis.plot(
                plot_x,
                plot_y,
                linewidth=1.8,
                color=categorical_colour(colour_index),
                label=curve.merged_label,
            )[0]
            fill_alpha = 0.24 if total_sites == 1 else 0.06
            axis.fill_between(plot_x, plot_y, color=line.get_color(), alpha=fill_alpha)
            if curve.densities_per_T.size:
                y_max = max(y_max, float(np.max(curve.densities_per_T)))
            colour_index += 1

        show_average = (
            total_sites > 1 and bool(continuous) and (len(merged_curves) > 1 or bool(merged_lines))
        )
        if show_average:
            if common_edges is None:
                avg_edges, _values_list, avg_values = averaged_density_intervals(
                    continuous, low, high, total_sites=total_sites
                )
            else:
                avg_edges = common_edges
                avg_values = np.sum(
                    [densities for _centres, densities, _magnitudes, _label in continuous],
                    axis=0,
                ) / float(total_sites)
            avg_x, avg_y = interval_steps_with_zero_baseline(avg_edges, avg_values, low, high)
            avg_line = axis.plot(
                avg_x,
                avg_y,
                linewidth=2.4,
                color=plot_series_colours().total,
                label="Site average",
            )[0]
            axis.fill_between(avg_x, avg_y, color=avg_line.get_color(), alpha=0.16)
            if avg_values.size:
                y_max = max(y_max, float(np.max(avg_values)))

        if merged_lines:
            if not merged_curves:
                axis.set_ylabel("Site weight")
                y_top = 1.15
                for entry in merged_lines:
                    weight = entry.count / float(total_sites)
                    weight_text = f", {entry.count}/{total_sites}" if total_sites > 1 else ""
                    label = f"{entry.merged_label} ({entry.field_T:.4g} T{weight_text})"
                    axis.plot(
                        [entry.field_T, entry.field_T],
                        [0.0, weight],
                        linestyle="--",
                        linewidth=1.8,
                        marker="o",
                        markevery=[1],
                        color=categorical_colour(colour_index),
                        label=label,
                    )
                    colour_index += 1
            else:
                y_top = max(y_max * 1.08, 1e-6)
                marker_height = 0.85 * y_top
                for entry in merged_lines:
                    label = (
                        f"{entry.merged_label} ({entry.field_T:.4g} T, {entry.count}/{total_sites})"
                    )
                    axis.plot(
                        [entry.field_T, entry.field_T],
                        [0.0, marker_height],
                        linestyle="--",
                        linewidth=1.8,
                        marker="o",
                        markevery=[1],
                        color=categorical_colour(colour_index),
                        label=label,
                    )
                    colour_index += 1
        else:
            y_top = max(y_max * 1.08, 1e-6)

        axis.set_xlim(low, high)
        axis.set_ylim(0.0, y_top)
        if total_sites > 1 or bool(merged_lines):
            style_plot_legend(axis.legend(loc="best", frameon=True))
        self._canvas.draw_idle()

    @staticmethod
    def _coerce_results(results: object | Sequence[object]) -> tuple[object, ...]:
        if isinstance(results, Sequence) and not isinstance(results, (str, bytes, bytearray)):
            return tuple(results)
        return (results,)

    def _title_label(self) -> str:
        if len(self._results) == 1:
            label = str(getattr(self._results[0], "site_label", "Field distribution"))
        else:
            label = f"{len(self._results)} field distributions"
        marks = [
            mark
            for mark, applies in (
                ("unrelaxed estimate", self._estimate),
                ("older method", self._older_method),
            )
            if applies
        ]
        return f"{label} ({', '.join(marks)})" if marks else label

    def _distribution_series(self) -> list[DistributionSeries]:
        return distribution_series(self._results)

    def _export_data(self) -> None:
        path = ask_save_path(
            self, "Export field distribution", "field_distribution.dat", DATA_TEXT_FORMATS
        )
        if path is None:
            return
        if not write_export(
            self, path, lambda target: write_table_export(self._table_export(), target)
        ):
            return
        report_export_saved(self, path)

    def _table_export(self) -> TableExport:
        """The plotted distributions as columns: field centres, each site's density and their average."""

        series = self._distribution_series()
        total_sites = len(series)
        continuous, single_valued = partition_single_valued_series(series)
        common_edges: np.ndarray | None = None
        if len(continuous) > 1:
            common = common_binned_series(continuous)
            if common is not None:
                continuous, common_edges = common
        notes = self._export_notes(series, single_valued=single_valued, total_sites=total_sites)
        export = TableExport(
            title="MuFinder field distribution export",
            sections=(),
            provenance=self._provenance,
            notes=notes,
        )
        if not series:
            return export
        if not continuous:
            fields = np.asarray([value for value, _label in single_valued], dtype=float)
            weights = np.full(len(single_valued), 1.0 / float(total_sites), dtype=float)
            columns = [
                TableColumn("B_T", fields, unit="T"),
                TableColumn("weight", weights),
            ]
            return TableExport(
                title=export.title,
                sections=(TableSection(columns),),
                provenance=export.provenance,
                notes=export.notes,
            )

        low = min(
            field_axis_limits(centres, magnitudes)[0]
            for centres, _densities, magnitudes, _label in continuous
        )
        high = max(
            field_axis_limits(centres, magnitudes)[1]
            for centres, _densities, magnitudes, _label in continuous
        )
        if common_edges is None:
            interval_edges, values_list, avg_values = averaged_density_intervals(
                continuous, low, high, total_sites=total_sites
            )
        else:
            interval_edges = common_edges
            values_list = [densities for _centres, densities, _magnitudes, _label in continuous]
            avg_values = np.sum(values_list, axis=0) / float(total_sites)
        centres = 0.5 * (interval_edges[:-1] + interval_edges[1:])
        raw_labels = [f"p_{label}" for _c, _d, _m, label in continuous]
        reserved = ("B_T", "p_average") if total_sites > 1 else ("B_T",)
        col_names = unique_column_names(raw_labels, reserved=reserved)
        columns = [TableColumn("B_T", centres, unit="T")]
        columns.extend(
            TableColumn(name, values, unit="T^-1")
            for name, values in zip(col_names, values_list, strict=True)
        )
        if total_sites > 1:
            columns.append(TableColumn("p_average", avg_values, unit="T^-1"))
        return TableExport(
            title=export.title,
            sections=(TableSection(columns),),
            provenance=export.provenance,
            notes=export.notes,
        )

    def _export_notes(
        self,
        series: Sequence[DistributionSeries],
        *,
        single_valued: Sequence[tuple[float, str]] = (),
        total_sites: int = 0,
    ) -> list[str]:
        lines = [f"Distributions: {len(series)}"]
        if self._estimate:
            lines.append(f"Estimate: {UNRELAXED_SITE_NOTE}")
        if self._older_method:
            lines.append(f"Older method: {OLDER_METHOD_RESULTS_NOTE}")
        for field_T, label in single_valued:
            weight = f" (weight 1/{total_sites})" if total_sites > 1 else ""
            lines.append(f"Single-valued site: {label} B_T = {field_T:.12g} T{weight}")
        for index, result in enumerate(self._results, start=1):
            label = str(getattr(result, "site_label", f"site {index}"))
            position = getattr(result, "muon_position", None)
            if position is not None:
                try:
                    x, y, z = float_triplet(position)
                    lines.append(f"{label} muon_position_fractional: {x:.12g} {y:.12g} {z:.12g}")
                except (TypeError, ValueError):
                    pass
            params = getattr(result, "calculation_parameters", None)
            if isinstance(params, Mapping) and params:
                lines.append(f"{label} calculation_parameters:")
                for key in sorted(params):
                    lines.append(f"  {key}: {params[key]}")
        if not any("calculation_parameters" in line for line in lines):
            lines.append("Calculation parameters: unavailable for this result")
        return lines
