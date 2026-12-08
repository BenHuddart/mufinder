"""Magnetic Fields field-distribution plot and its data export."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import ScalarFormatter
from PySide6.QtCore import QEvent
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
    is_theme_change_event,
    plot_series_colours,
    style_plot_axes,
    style_plot_legend,
)
from mufinder.persistence.codec import float_triplet
from mufinder.science.field_histograms import (
    DistributionSeries,
    density_steps_with_zero_baseline,
    distribution_series_with_multiplicities,
    interval_steps_with_zero_baseline,
    prepare_distribution_plot,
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


def coerce_distribution_results(results: object | Sequence[object]) -> tuple[object, ...]:
    """Normalize a single distribution result or sequence into a tuple."""

    if isinstance(results, Sequence) and not isinstance(results, (str, bytes, bytearray)):
        return tuple(results)
    return (results,)


def distribution_title_label(
    results: Sequence[object],
    *,
    estimate: bool = False,
    older_method: bool = False,
) -> str:
    """Return the plot title label for ``results``, marking unrelaxed/older-method notes."""

    if len(results) == 1:
        first = results[0]
        raw = (
            first.get("site_label")
            if isinstance(first, Mapping)
            else getattr(first, "site_label", None)
        )
        label = str(raw or "Field distribution")
    else:
        label = f"{len(results)} field distributions"
    marks = [
        mark
        for mark, applies in (
            ("unrelaxed estimate", estimate),
            ("older method", older_method),
        )
        if applies
    ]
    return f"{label} ({', '.join(marks)})" if marks else label


_COLOUR_ROLE_ATTR = "_mufinder_distribution_colour_role"


def _tag_colour_role(artist: object, kind: str, index: int = 0) -> None:
    setattr(artist, _COLOUR_ROLE_ATTR, (kind, index))


def restyle_distribution_plot(figure: Figure, canvas: object) -> None:
    """Restyle an already-drawn distribution figure in place for the current theme.

    Updates figure/axis/artist/legend colours without calling ``figure.clear()``,
    preserving the ``Axes`` instance, current zoom/pan limits, and any
    ``NavigationToolbar2QT`` Home/Back/Forward history stack.
    """

    palette = current_palette()
    series_colours = plot_series_colours()
    figure.set_facecolor(palette.bg_surface)
    if not figure.axes:
        canvas.draw_idle()  # type: ignore[attr-defined]
        return
    axis = figure.axes[0]
    style_plot_axes(axis)

    for line in axis.lines:
        role = getattr(line, _COLOUR_ROLE_ATTR, None)
        if not isinstance(role, tuple) or len(role) != 2:
            continue
        kind, idx = role
        if kind == "categorical":
            line.set_color(categorical_colour(int(idx)))
        elif kind == "total":
            line.set_color(series_colours.total)

    for collection in axis.collections:
        role = getattr(collection, _COLOUR_ROLE_ATTR, None)
        if not isinstance(role, tuple) or len(role) != 2:
            continue
        kind, idx = role
        if kind == "categorical":
            colour = categorical_colour(int(idx))
            collection.set_facecolor(colour)
            collection.set_edgecolor(colour)
        elif kind == "total":
            colour = series_colours.total
            collection.set_facecolor(colour)
            collection.set_edgecolor(colour)

    for text in axis.texts:
        role = getattr(text, _COLOUR_ROLE_ATTR, None)
        if isinstance(role, tuple) and role and role[0] == "muted":
            text.set_color(palette.text_muted)

    if axis.get_legend() is not None:
        style_plot_legend(axis.legend(loc="best", frameon=True))

    canvas.draw_idle()  # type: ignore[attr-defined]


def draw_distribution_plot(
    figure: Figure,
    canvas: object,
    results: Sequence[object],
    *,
    title: str,
    preserve_limits: bool = False,
) -> str | None:
    """Render ``results`` as a normalised ``p(|B|)`` density plot onto ``figure``/``canvas``.

    When ``preserve_limits`` is true and an axis is already drawn, keeps its current
    x/y view limits (preserving user zoom/pan across theme changes). Returns the error
    text if binning failed (for example on a non-finite sample), or ``None`` on success.
    """

    previous_limits: tuple[tuple[float, float], tuple[float, float]] | None = None
    if preserve_limits and figure.axes:
        prev_axis = figure.axes[0]
        if prev_axis.lines:
            previous_limits = (prev_axis.get_xlim(), prev_axis.get_ylim())

    palette = current_palette()
    figure.set_facecolor(palette.bg_surface)
    figure.clear()
    axis = figure.add_subplot(111)
    style_plot_axes(axis)
    axis.set_xlabel(r"$B$ (T)")
    axis.set_ylabel(r"$p(B)$ ($\mathrm{T}^{-1}$)")
    # Wrapped: constrained layout makes room for the lines, and the title stays whole.
    axis.set_title(title, wrap=True)
    x_formatter = ScalarFormatter(useOffset=False)
    x_formatter.set_scientific(False)
    axis.xaxis.set_major_formatter(x_formatter)

    series_error: str | None = None
    try:
        series, multiplicities = distribution_series_with_multiplicities(results)
    except MagneticFieldError as exc:
        # Samples binned here (no stored histogram) may hold a non-finite field.
        series = []
        multiplicities = []
        series_error = str(exc)

    if not series:
        empty_text = axis.text(
            0.5,
            0.5,
            "No distribution samples available."
            if series_error is None
            else f"Distribution unavailable: {series_error}.",
            ha="center",
            va="center",
            color=palette.text_muted,
            transform=axis.transAxes,
        )
        _tag_colour_role(empty_text, "muted")
        canvas.draw_idle()  # type: ignore[attr-defined]
        return series_error

    prepared = prepare_distribution_plot(
        series,
        multiplicities=multiplicities if any(m > 1 for m in multiplicities) else None,
    )
    total_sites = prepared.total_sites
    low, high = prepared.plot_low, prepared.plot_high

    y_max = 0.0
    colour_index = 0
    for curve in prepared.merged_curves:
        if prepared.common_edges is None:
            plot_x, plot_y = density_steps_with_zero_baseline(
                curve.centres_T, curve.densities_per_T, low, high
            )
        else:
            plot_x, plot_y = interval_steps_with_zero_baseline(
                prepared.common_edges, curve.densities_per_T, low, high
            )
        line = axis.plot(
            plot_x,
            plot_y,
            linewidth=1.8,
            color=categorical_colour(colour_index),
            label=curve.merged_label,
        )[0]
        _tag_colour_role(line, "categorical", colour_index)
        fill_alpha = 0.24 if total_sites == 1 else 0.06
        fill = axis.fill_between(plot_x, plot_y, color=line.get_color(), alpha=fill_alpha)
        _tag_colour_role(fill, "categorical", colour_index)
        if curve.densities_per_T.size:
            y_max = max(y_max, float(np.max(curve.densities_per_T)))
        colour_index += 1

    if prepared.show_average:
        avg_x, avg_y = interval_steps_with_zero_baseline(
            prepared.interval_edges, prepared.average_density, low, high
        )
        avg_line = axis.plot(
            avg_x,
            avg_y,
            linewidth=2.4,
            color=plot_series_colours().total,
            label="Site average",
        )[0]
        _tag_colour_role(avg_line, "total")
        avg_fill = axis.fill_between(avg_x, avg_y, color=avg_line.get_color(), alpha=0.16)
        _tag_colour_role(avg_fill, "total")
        if prepared.average_density.size:
            y_max = max(y_max, float(np.max(prepared.average_density)))

    if prepared.merged_lines:
        if not prepared.merged_curves:
            axis.set_ylabel("Site weight")
            y_top = 1.15
            for entry in prepared.merged_lines:
                weight = entry.count / float(total_sites)
                weight_text = f", {entry.count}/{total_sites}" if total_sites > 1 else ""
                label = f"{entry.merged_label} ({entry.field_T:.4g} T{weight_text})"
                marker_line = axis.plot(
                    [entry.field_T, entry.field_T],
                    [0.0, weight],
                    linestyle="--",
                    linewidth=1.8,
                    marker="o",
                    markevery=[1],
                    color=categorical_colour(colour_index),
                    label=label,
                )[0]
                _tag_colour_role(marker_line, "categorical", colour_index)
                colour_index += 1
        else:
            y_top = max(y_max * 1.08, 1e-6)
            marker_height = 0.85 * y_top
            for entry in prepared.merged_lines:
                label = f"{entry.merged_label} ({entry.field_T:.4g} T, {entry.count}/{total_sites})"
                marker_line = axis.plot(
                    [entry.field_T, entry.field_T],
                    [0.0, marker_height],
                    linestyle="--",
                    linewidth=1.8,
                    marker="o",
                    markevery=[1],
                    color=categorical_colour(colour_index),
                    label=label,
                )[0]
                _tag_colour_role(marker_line, "categorical", colour_index)
                colour_index += 1
    else:
        y_top = max(y_max * 1.08, 1e-6)

    if previous_limits is not None:
        axis.set_xlim(*previous_limits[0])
        axis.set_ylim(*previous_limits[1])
    else:
        axis.set_xlim(low, high)
        axis.set_ylim(0.0, y_top)
    if total_sites > 1 or bool(prepared.merged_lines):
        style_plot_legend(axis.legend(loc="best", frameon=True))
    canvas.draw_idle()  # type: ignore[attr-defined]
    return None


def _distribution_export_notes(
    results: Sequence[object],
    series: Sequence[DistributionSeries],
    *,
    estimate: bool = False,
    older_method: bool = False,
    extra_notes: Sequence[str] = (),
    single_valued: Sequence[tuple[float, str]] = (),
    single_valued_multiplicities: Sequence[int] = (),
    continuous_columns: Sequence[tuple[str, str, int]] = (),
    total_sites: int = 0,
) -> list[str]:
    lines = [f"Distributions: {len(series)}"]
    if total_sites > len(series):
        lines.append(f"Total equivalent sites: {total_sites}")
    if estimate:
        lines.append(f"Estimate: {UNRELAXED_SITE_NOTE}")
    if older_method:
        lines.append(f"Older method: {OLDER_METHOD_RESULTS_NOTE}")
    for note in extra_notes:
        cleaned = str(note).strip()
        if cleaned:
            lines.append(cleaned)
    for col_name, label, mult in continuous_columns:
        if total_sites > 1 or mult > 1:
            lines.append(
                f"Continuous distribution: {col_name} ({label}, multiplicity {mult}, "
                f"weight {mult}/{total_sites})"
            )
    sv_mults = (
        list(single_valued_multiplicities)
        if len(single_valued_multiplicities) == len(single_valued)
        else [1] * len(single_valued)
    )
    for (field_T, label), mult in zip(single_valued, sv_mults, strict=True):
        weight = f" (weight {mult}/{total_sites})" if total_sites > 1 else ""
        lines.append(f"Single-valued site: {label} B_T = {field_T:.12g} T{weight}")
    for index, result in enumerate(results, start=1):
        label = str(
            result.get("site_label", f"site {index}")
            if isinstance(result, Mapping)
            else getattr(result, "site_label", f"site {index}")
        )
        position = (
            result.get("muon_position")
            if isinstance(result, Mapping)
            else getattr(result, "muon_position", None)
        )
        if position is not None:
            try:
                x, y, z = float_triplet(position)
                lines.append(f"{label} muon_position_fractional: {x:.12g} {y:.12g} {z:.12g}")
            except (TypeError, ValueError):
                pass
        params = (
            result.get("calculation_parameters")
            if isinstance(result, Mapping)
            else getattr(result, "calculation_parameters", None)
        )
        if isinstance(params, Mapping) and params:
            lines.append(f"{label} calculation_parameters:")
            for key in sorted(params):
                lines.append(f"  {key}: {params[key]}")
    if not any("calculation_parameters" in line for line in lines):
        lines.append("Calculation parameters: unavailable for this result")
    return lines


def build_distribution_table_export(
    results: Sequence[object],
    *,
    estimate: bool = False,
    older_method: bool = False,
    extra_notes: Sequence[str] = (),
    provenance: ExportProvenance = ExportProvenance(),
) -> TableExport:
    """Build the plotted distributions as a :class:`TableExport`."""

    series, multiplicities = distribution_series_with_multiplicities(results)
    prepared = prepare_distribution_plot(
        series,
        multiplicities=multiplicities if any(m > 1 for m in multiplicities) else None,
    )
    total_sites = prepared.total_sites
    if not series:
        notes = _distribution_export_notes(
            results,
            series,
            estimate=estimate,
            older_method=older_method,
            extra_notes=extra_notes,
            total_sites=total_sites,
        )
        return TableExport(
            title="MuFinder field distribution export",
            sections=(),
            provenance=provenance,
            notes=notes,
        )
    if not prepared.continuous:
        notes = _distribution_export_notes(
            results,
            series,
            estimate=estimate,
            older_method=older_method,
            extra_notes=extra_notes,
            single_valued=prepared.single_valued,
            single_valued_multiplicities=prepared.single_valued_multiplicities,
            total_sites=total_sites,
        )
        fields = np.asarray([value for value, _label in prepared.single_valued], dtype=float)
        sv_mults = (
            prepared.single_valued_multiplicities
            if len(prepared.single_valued_multiplicities) == len(prepared.single_valued)
            else (1,) * len(prepared.single_valued)
        )
        weights = np.asarray(sv_mults, dtype=float) / float(total_sites)
        columns = [
            TableColumn("B_T", fields, unit="T"),
            TableColumn("weight", weights),
        ]
        return TableExport(
            title="MuFinder field distribution export",
            sections=(TableSection(columns),),
            provenance=provenance,
            notes=notes,
        )

    centres = 0.5 * (prepared.interval_edges[:-1] + prepared.interval_edges[1:])
    raw_labels = [f"p_{label}" for _c, _d, _m, label in prepared.continuous]
    reserved_base: list[str] = ["B_T"]
    columns = [TableColumn("B_T", centres, unit="T")]
    if not prepared.bins_are_uniform:
        reserved_base.extend(["B_low", "B_high"])
        columns.append(TableColumn("B_low", prepared.interval_edges[:-1], unit="T"))
        columns.append(TableColumn("B_high", prepared.interval_edges[1:], unit="T"))
    if total_sites > 1:
        reserved_base.append("p_average")
    col_names = unique_column_names(raw_labels, reserved=tuple(reserved_base))
    cont_mults = (
        prepared.continuous_multiplicities
        if len(prepared.continuous_multiplicities) == len(prepared.continuous)
        else (1,) * len(prepared.continuous)
    )
    continuous_meta = [
        (col_name, label, int(mult))
        for col_name, (_c, _d, _m, label), mult in zip(
            col_names, prepared.continuous, cont_mults, strict=True
        )
    ]
    notes = _distribution_export_notes(
        results,
        series,
        estimate=estimate,
        older_method=older_method,
        extra_notes=extra_notes,
        single_valued=prepared.single_valued,
        single_valued_multiplicities=prepared.single_valued_multiplicities,
        continuous_columns=continuous_meta,
        total_sites=total_sites,
    )
    columns.extend(
        TableColumn(name, values, unit="T^-1")
        for name, values in zip(col_names, prepared.site_densities, strict=True)
    )
    if total_sites > 1:
        columns.append(TableColumn("p_average", prepared.average_density, unit="T^-1"))
    return TableExport(
        title="MuFinder field distribution export",
        sections=(TableSection(columns),),
        provenance=provenance,
        notes=notes,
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

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        super().changeEvent(event)
        if is_theme_change_event(event):
            restyle_distribution_plot(self._figure, self._canvas)

    def _draw_plot(self, *, preserve_limits: bool = False) -> None:
        self._series_error = draw_distribution_plot(
            self._figure,
            self._canvas,
            self._results,
            title=self._title_label(),
            preserve_limits=preserve_limits,
        )

    @staticmethod
    def _coerce_results(results: object | Sequence[object]) -> tuple[object, ...]:
        return coerce_distribution_results(results)

    def _title_label(self) -> str:
        return distribution_title_label(
            self._results, estimate=self._estimate, older_method=self._older_method
        )

    def _distribution_series_with_multiplicities(
        self,
    ) -> tuple[list[DistributionSeries], list[int]]:
        return distribution_series_with_multiplicities(self._results)

    def _distribution_series(self) -> list[DistributionSeries]:
        series, _multiplicities = self._distribution_series_with_multiplicities()
        return series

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

        return build_distribution_table_export(
            self._results,
            estimate=self._estimate,
            older_method=self._older_method,
            provenance=self._provenance,
        )

    def _export_notes(
        self,
        series: Sequence[DistributionSeries],
        *,
        single_valued: Sequence[tuple[float, str]] = (),
        single_valued_multiplicities: Sequence[int] = (),
        continuous_columns: Sequence[tuple[str, str, int]] = (),
        total_sites: int = 0,
    ) -> list[str]:
        return _distribution_export_notes(
            self._results,
            series,
            estimate=self._estimate,
            older_method=self._older_method,
            single_valued=single_valued,
            single_valued_multiplicities=single_valued_multiplicities,
            continuous_columns=continuous_columns,
            total_sites=total_sites,
        )
