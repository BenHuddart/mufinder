"""Step curves and densities for plotting and exporting muon field-magnitude distributions.

A distribution series is ``(centres, densities, magnitudes, label)``: the
histogram bin centres in tesla, each bin's probability density in ``T^-1``
(integrating to 1 over the bins), the sampled field magnitudes and the site
label. These helpers turn one or more series into step curves on a zero
baseline, separate single-valued sites from continuous distributions, merge
identical curves for legends, compute site-average densities and disambiguate
export column names.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re

import numpy as np

from mufinder.science.magnetic_fields import (
    FIELD_GROUP_TOLERANCE_T,
    automatic_histogram_bins,
    field_magnitude_histogram,
)

#: One distribution: bin centres (T), probability densities (T^-1), sampled magnitudes (T), label.
DistributionSeries = tuple[np.ndarray, np.ndarray, np.ndarray, str]

_TRAILING_INT_RE = re.compile(r"^(.*?)(\d+)$")


@dataclass(frozen=True, slots=True)
class MergedContinuousCurve:
    """One or more identical continuous distribution curves merged for legend display."""

    centres_T: np.ndarray
    densities_per_T: np.ndarray
    labels: tuple[str, ...]
    merged_label: str
    multiplicity: int | None = None

    @property
    def count(self) -> int:
        return len(self.labels) if self.multiplicity is None else int(self.multiplicity)


@dataclass(frozen=True, slots=True)
class MergedSingleValuedLine:
    """One or more single-valued sites sharing the same field magnitude."""

    field_T: float
    labels: tuple[str, ...]
    merged_label: str
    multiplicity: int | None = None

    @property
    def count(self) -> int:
        return len(self.labels) if self.multiplicity is None else int(self.multiplicity)


@dataclass(frozen=True, slots=True)
class PreparedDistributionPlot:
    """Prepared densities, merged legend groups and site average shared by plotting and export."""

    total_sites: int
    continuous: tuple[DistributionSeries, ...]
    single_valued: tuple[tuple[float, str], ...]
    merged_curves: tuple[MergedContinuousCurve, ...]
    merged_lines: tuple[MergedSingleValuedLine, ...]
    plot_low: float
    plot_high: float
    common_edges: np.ndarray | None
    interval_edges: np.ndarray
    site_densities: tuple[np.ndarray, ...]
    average_density: np.ndarray
    show_average: bool
    bins_are_uniform: bool = True
    continuous_multiplicities: tuple[int, ...] = ()
    single_valued_multiplicities: tuple[int, ...] = ()


def field_magnitudes(result: object) -> np.ndarray:
    """Return the magnitudes of a distribution result's sampled ``fields_T``, or none when malformed."""

    fields = np.asarray(getattr(result, "fields_T", []), dtype=float)
    if fields.ndim != 2 or fields.shape[1] != 3:
        return np.asarray([], dtype=float)
    return np.linalg.norm(fields, axis=1)


def normalized_density(counts: np.ndarray, widths: np.ndarray) -> np.ndarray:
    """Return probability density in ``T^-1`` so ``sum(density * widths) == 1``."""

    counts_arr = np.asarray(counts, dtype=float)
    widths_arr = np.asarray(widths, dtype=float)
    total = float(np.sum(counts_arr))
    if (
        counts_arr.size == 0
        or widths_arr.shape != counts_arr.shape
        or total <= 0.0
        or np.any(widths_arr <= 0.0)
    ):
        return np.zeros_like(counts_arr, dtype=float)
    return counts_arr / (total * widths_arr)


def single_valued_field(centres: np.ndarray, magnitudes: np.ndarray) -> float | None:
    """Return the field magnitude (T) when all values coincide within relative ``1e-6``, else ``None``."""

    source = magnitudes if magnitudes.size else centres
    finite = np.asarray(source[np.isfinite(source)], dtype=float)
    if finite.size == 0:
        return None
    data_min = float(np.min(finite))
    data_max = float(np.max(finite))
    centre = 0.5 * (data_min + data_max)
    min_span = max(abs(centre) * 1e-6, 1e-9)
    if data_max - data_min <= min_span:
        return float(np.mean(finite))
    return None


def _result_multiplicity(result: object) -> int:
    raw = (
        result.get("multiplicity", 1)
        if isinstance(result, Mapping)
        else getattr(result, "multiplicity", 1)
    )
    if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
        return 1
    return max(1, int(raw))


def _distribution_entries(results: Sequence[object]) -> list[tuple[DistributionSeries, int]]:
    entries: list[tuple[DistributionSeries, int]] = []
    for index, result in enumerate(results):
        centres = np.asarray(
            result.get("histogram_centres_T", [])
            if isinstance(result, Mapping)
            else getattr(result, "histogram_centres_T", []),
            dtype=float,
        )
        counts = np.asarray(
            result.get("histogram_counts", [])
            if isinstance(result, Mapping)
            else getattr(result, "histogram_counts", []),
            dtype=float,
        )
        magnitudes = field_magnitudes(result)
        if centres.size == 0 or counts.size != centres.size:
            if magnitudes.size == 0:
                continue
            bins = automatic_histogram_bins(magnitudes.size)
            centres, counts = field_magnitude_histogram(magnitudes, bins=bins)
        if not centres.size or not counts.size:
            continue
        low, high = field_axis_limits(centres, magnitudes)
        edges = histogram_edges_from_centres(centres, low, high)
        densities = normalized_density(counts, np.diff(edges))
        raw_label = (
            result.get("site_label")
            if isinstance(result, Mapping)
            else getattr(result, "site_label", None)
        )
        label = str(raw_label if raw_label is not None else f"site {index + 1}")
        entries.append(((centres, densities, magnitudes, label), _result_multiplicity(result)))
    return entries


def distribution_series_with_multiplicities(
    results: Sequence[object],
) -> tuple[list[DistributionSeries], list[int]]:
    """Return ``(series, multiplicities)`` from a single pass over ``results``."""

    entries = _distribution_entries(results)
    return (
        [series for series, _multiplicity in entries],
        [multiplicity for _series, multiplicity in entries],
    )


def distribution_series(results: Sequence[object]) -> list[DistributionSeries]:
    """Return one probability-density series (T^-1) per distribution result with a histogram or samples.

    A result's stored ``histogram_centres_T`` and ``histogram_counts`` are used
    when they match in length; otherwise its sampled fields are binned with
    :func:`~mufinder.science.magnetic_fields.field_magnitude_histogram` using
    :func:`~mufinder.science.magnetic_fields.automatic_histogram_bins`. A result
    with neither is left out. Raises
    :class:`~mufinder.science.magnetic_fields.MagneticFieldError` when the
    samples it bins include a non-finite magnitude.
    """

    series, _multiplicities = distribution_series_with_multiplicities(results)
    return series


def series_multiplicities(results: Sequence[object]) -> list[int]:
    """Return the multiplicity weight matching each entry of :func:`distribution_series`."""

    _series, multiplicities = distribution_series_with_multiplicities(results)
    return multiplicities


def partition_single_valued_series(
    series: Sequence[DistributionSeries],
) -> tuple[list[DistributionSeries], list[tuple[float, str]]]:
    """Split ``series`` into continuous distributions and ``(field_T, label)`` single-valued sites."""

    continuous: list[DistributionSeries] = []
    single_valued: list[tuple[float, str]] = []
    for item in series:
        centres, _densities, magnitudes, label = item
        value = single_valued_field(centres, magnitudes)
        if value is not None:
            single_valued.append((value, label))
        else:
            continuous.append(item)
    return continuous, single_valued


def common_binned_series(
    series: Sequence[DistributionSeries],
) -> tuple[list[DistributionSeries], np.ndarray] | None:
    """Re-bin every series onto shared edges spanning all their samples as densities in ``T^-1``.

    Returns the re-binned series and the shared edges, or ``None`` when ``series``
    is empty or any series lacks finite samples to re-bin.
    """

    if not series:
        return None
    finite_magnitudes = [
        magnitudes[np.isfinite(magnitudes)]
        for _centres, _densities, magnitudes, _label in series
        if magnitudes.size
    ]
    if len(finite_magnitudes) != len(series):
        return None
    all_magnitudes = np.concatenate(finite_magnitudes)
    if all_magnitudes.size == 0:
        return None
    data_min = float(np.min(all_magnitudes))
    data_max = float(np.max(all_magnitudes))
    if data_max <= data_min:
        low, high = field_axis_limits(np.asarray([], dtype=float), all_magnitudes)
    else:
        low, high = data_min, data_max
    bins = max(10, max(len(centres) for centres, _densities, _magnitudes, _label in series))
    common_edges = np.linspace(low, high, int(bins) + 1, dtype=float)
    widths = np.diff(common_edges)
    common_centres = common_edges[:-1] + 0.5 * widths
    out: list[DistributionSeries] = []
    for _centres, _densities, magnitudes, label in series:
        counts, _edges = np.histogram(magnitudes[np.isfinite(magnitudes)], bins=common_edges)
        out.append((common_centres, normalized_density(counts, widths), magnitudes, label))
    return out, common_edges


def histogram_edges_from_centres(centres: np.ndarray, low: float, high: float) -> np.ndarray:
    """Return bin edges halfway between ``centres``, the outer two mirrored about the end centres.

    A single centre gets a narrow bin scaled to the centre and to the
    ``low``-``high`` window.
    """

    centres = np.asarray(centres, dtype=float)
    if centres.size == 1:
        half_width = 0.5 * max(abs(float(centres[0])) * 1e-6, (high - low) * 1e-4, 1e-9)
        return np.asarray([centres[0] - half_width, centres[0] + half_width], dtype=float)
    midpoints = 0.5 * (centres[:-1] + centres[1:])
    first_edge = centres[0] - (midpoints[0] - centres[0])
    last_edge = centres[-1] + (centres[-1] - midpoints[-1])
    return np.concatenate(([first_edge], midpoints, [last_edge])).astype(float)


def interval_steps_with_zero_baseline(
    edges: np.ndarray,
    values: np.ndarray,
    low: float,
    high: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the step curve of ``values`` on the bins ``edges``, clipped to ``low``-``high``.

    The curve is zero outside the bins, so it rises from and falls back to the
    baseline inside the window.
    """

    x_values: list[float] = []
    y_values: list[float] = []
    if low < edges[0]:
        x_values.extend([float(low), float(min(edges[0], high))])
        y_values.extend([0.0, 0.0])
    for index, density in enumerate(values):
        left = max(float(edges[index]), float(low))
        right = min(float(edges[index + 1]), float(high))
        if right <= left:
            continue
        if x_values and not np.isclose(x_values[-1], left):
            x_values.append(left)
            y_values.append(y_values[-1])
        x_values.extend([left, right])
        y_values.extend([float(density), float(density)])
    if not x_values:
        return np.asarray([low, high], dtype=float), np.asarray([0.0, 0.0], dtype=float)
    if high > edges[-1]:
        edge = max(float(edges[-1]), float(low))
        if not np.isclose(x_values[-1], edge):
            x_values.append(edge)
            y_values.append(y_values[-1])
        x_values.extend([edge, float(high)])
        y_values.extend([0.0, 0.0])
    return np.asarray(x_values, dtype=float), np.asarray(y_values, dtype=float)


def density_steps_with_zero_baseline(
    centres: np.ndarray,
    densities: np.ndarray,
    low: float,
    high: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the step curve of one series on the bins around its ``centres``.

    See :func:`interval_steps_with_zero_baseline`. Mismatched or empty input,
    or an empty window, is returned unchanged.
    """

    centres = np.asarray(centres, dtype=float)
    densities = np.asarray(densities, dtype=float)
    if centres.size == 0 or densities.size != centres.size or high <= low:
        return centres, densities
    edges = histogram_edges_from_centres(centres, low, high)
    return interval_steps_with_zero_baseline(edges, densities, low, high)


def averaged_density_intervals(
    series: Sequence[DistributionSeries],
    low: float,
    high: float,
    *,
    total_sites: int | None = None,
    weights: Sequence[float] | None = None,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Split ``low``-``high`` at every series' bin edges and read each series on the pieces.

    Returns the interval edges, one density array per input series (preserving
    order even when labels collide) and the site-average density divided by
    ``total_sites`` (defaulting to ``sum(weights)`` or ``len(series)``).
    """

    source_edges = [
        histogram_edges_from_centres(centres, low, high)
        for centres, _densities, _magnitudes, _label in series
    ]
    raw_edges = np.concatenate(
        ([low, high], *(np.clip(edges, low, high) for edges in source_edges))
    )
    edges = np.unique(raw_edges[np.isfinite(raw_edges)])
    edges.sort()
    if edges.size < 2:
        edges = np.asarray([low, high], dtype=float)
    midpoints = 0.5 * (edges[:-1] + edges[1:])
    values_list: list[np.ndarray] = []
    for (_centres, densities, _magnitudes, _label), edges_for_series in zip(
        series, source_edges, strict=True
    ):
        values = np.zeros_like(midpoints, dtype=float)
        for index, density in enumerate(densities):
            left = edges_for_series[index]
            right = edges_for_series[index + 1]
            if index == len(densities) - 1:
                mask = (midpoints >= left) & (midpoints <= right)
            else:
                mask = (midpoints >= left) & (midpoints < right)
            values[mask] = float(density)
        values_list.append(values)
    weight_values = (
        [float(w) for w in weights]
        if weights is not None and len(weights) == len(values_list)
        else [1.0] * len(values_list)
    )
    denom = float(total_sites if total_sites is not None else max(sum(weight_values), 1.0))
    if values_list and denom > 0.0:
        weighted_sum = sum(
            weight * values for weight, values in zip(weight_values, values_list, strict=True)
        )
        average_values = weighted_sum / denom
    else:
        average_values = np.zeros_like(midpoints)
    return edges, values_list, average_values


def merged_series_label(labels: Sequence[str], *, count: int | None = None) -> str:
    """Format a compact legend label for one or more identical curves."""

    items = [str(label) for label in labels]
    if not items:
        return ""
    effective_count = len(items) if count is None else max(len(items), int(count))
    if len(items) == 1:
        if effective_count > 1 and not items[0].endswith(f"(×{effective_count})"):
            return f"{items[0]} (×{effective_count})"
        return items[0]
    parsed = [_TRAILING_INT_RE.match(label) for label in items]
    if all(match is not None for match in parsed):
        prefixes = {match.group(1) for match in parsed if match is not None}
        numbers = [int(match.group(2)) for match in parsed if match is not None]
        if len(prefixes) == 1 and numbers == list(range(numbers[0], numbers[0] + len(numbers))):
            prefix = prefixes.pop()
            return f"{prefix}{numbers[0]}–{numbers[-1]} (×{effective_count})"
    if len(items) <= 3:
        return f"{', '.join(items)} (×{effective_count})"
    return f"{items[0]} + {len(items) - 1} identical (×{effective_count})"


def _histogram_cdf_on_edges(
    centres: np.ndarray,
    densities: np.ndarray,
    edges: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(bin_edges, cdf_at_edges)`` with ``cdf[0] = 0`` and ``cdf[-1]`` near 1."""

    if edges is not None and edges.size == centres.size + 1:
        bin_edges = np.asarray(edges, dtype=float)
    else:
        low, high = field_axis_limits(centres, np.asarray([], dtype=float))
        bin_edges = histogram_edges_from_centres(centres, low, high)
    masses = np.maximum(np.asarray(densities, dtype=float), 0.0) * np.diff(bin_edges)
    total = float(np.sum(masses))
    if total > 0.0:
        masses = masses / total
    cdf = np.concatenate(([0.0], np.cumsum(masses)))
    return bin_edges, cdf


def _piecewise_linear_abs_integral(edges: np.ndarray, signed_diff: np.ndarray) -> float:
    """Return the exact integral of ``|d(x)|`` for a piecewise-linear ``d`` over ``edges``.

    On any interval where ``signed_diff`` crosses zero (``d0 * d1 < 0``), splits
    the interval at the zero crossing into two triangles rather than integrating
    the linear envelope of ``|d|``.
    """

    dx = np.diff(edges)
    d0 = signed_diff[:-1]
    d1 = signed_diff[1:]
    abs0 = np.abs(d0)
    abs1 = np.abs(d1)
    crossing = (d0 * d1) < 0.0
    denom = abs0 + abs1
    same_sign_area = 0.5 * (abs0 + abs1) * dx
    crossing_area = np.where(
        crossing & (denom > 0.0),
        0.5 * (d0 * d0 + d1 * d1) / np.where(denom > 0.0, denom, 1.0) * dx,
        same_sign_area,
    )
    return float(np.sum(crossing_area))


def _histogram_cdfs_agree(
    centres_a: np.ndarray,
    densities_a: np.ndarray,
    centres_b: np.ndarray,
    densities_b: np.ndarray,
    *,
    common_edges: np.ndarray | None,
    cdf_tol: float,
    w1_tol: float,
) -> bool:
    """Return whether two histogram densities have matching CDFs and supports."""

    if centres_a.size == 0 or centres_b.size == 0:
        return centres_a.size == centres_b.size
    edges_a, cdf_a = _histogram_cdf_on_edges(centres_a, densities_a, common_edges)
    edges_b, cdf_b = _histogram_cdf_on_edges(centres_b, densities_b, common_edges)
    union = np.unique(np.concatenate((edges_a, edges_b)))
    if union.size < 2:
        return True
    interp_a = np.interp(union, edges_a, cdf_a, left=0.0, right=float(cdf_a[-1]))
    interp_b = np.interp(union, edges_b, cdf_b, left=0.0, right=float(cdf_b[-1]))
    signed_diff = interp_a - interp_b
    if float(np.max(np.abs(signed_diff))) > cdf_tol:
        return False
    nz_a = np.flatnonzero(densities_a > 0.0)
    nz_b = np.flatnonzero(densities_b > 0.0)
    if nz_a.size and nz_b.size:
        min_a, max_a = float(edges_a[nz_a[0]]), float(edges_a[nz_a[-1] + 1])
        min_b, max_b = float(edges_b[nz_b[0]]), float(edges_b[nz_b[-1] + 1])
        span = max(max_a - min_a, max_b - min_b, 1e-12)
        scale = max(abs(min_a), abs(max_a), abs(min_b), abs(max_b), 1.0)
        bin_step = max(
            float(np.max(np.diff(edges_a))) if edges_a.size > 1 else 0.0,
            float(np.max(np.diff(edges_b))) if edges_b.size > 1 else 0.0,
        )
        support_tol = max(1.5 * bin_step, 2e-3 * span, 1e-6 * scale)
        if abs(min_a - min_b) > support_tol or abs(max_a - max_b) > support_tol:
            return False
    else:
        span = max(float(union[-1] - union[0]), 1e-12)
    w1 = _piecewise_linear_abs_integral(union, signed_diff)
    return w1 <= w1_tol * span


@dataclass(frozen=True, slots=True)
class PreparedDistributionComparison:
    """Cached sorted magnitudes, moments and grid-resolution metrics for one distribution."""

    centres_T: np.ndarray
    densities_per_T: np.ndarray
    single_valued_T: float | None
    sorted_magnitudes_T: np.ndarray
    bounds_T: tuple[float, float] | None
    mean_T: float
    rms_T: float
    grid_resolution: tuple[float, float, float, float]


def _grid_resolution(finite: np.ndarray, span: float) -> tuple[float, float, float, float]:
    """Return ``(edge_low, edge_high, max_gap, mean_half_gap)`` for a sorted magnitude grid.

    Captures the quadrature step size of a finite phase grid (including the case
    where one axis cancels on a 2D/3D grid so many samples repeat a smaller set
    of distinct values) while returning zeros for genuinely discrete distributions
    with fewer than 16 distinct values or large interior gaps.
    """

    if finite.size < 16 or span <= 0.0:
        return (0.0, 0.0, 0.0, 0.0)
    unique, counts = np.unique(np.round(finite, 12), return_counts=True)
    if unique.size < 16:
        return (0.0, 0.0, 0.0, 0.0)
    diffs = np.diff(unique)
    max_gap = float(np.max(diffs))
    if max_gap > 0.1 * span:
        return (0.0, 0.0, 0.0, 0.0)
    edge_low = float(diffs[0])
    edge_high = float(diffs[-1])
    local_gap = np.empty_like(unique)
    local_gap[0] = diffs[0]
    local_gap[-1] = diffs[-1]
    local_gap[1:-1] = np.maximum(diffs[:-1], diffs[1:])
    mean_half_gap = 0.5 * float(np.sum(counts * local_gap) / finite.size)
    return (edge_low, edge_high, max_gap, mean_half_gap)


def prepare_distribution_comparison(
    centres: np.ndarray,
    densities: np.ndarray,
    magnitudes: np.ndarray,
) -> PreparedDistributionComparison:
    """Precompute sorted magnitudes, support bounds, moments and grid resolution once."""

    centres_arr = np.asarray(centres, dtype=float)
    densities_arr = np.asarray(densities, dtype=float)
    mags_arr = np.asarray(magnitudes, dtype=float)
    single = single_valued_field(centres_arr, mags_arr)
    finite = (
        np.sort(mags_arr[np.isfinite(mags_arr)]) if mags_arr.size else np.asarray([], dtype=float)
    )
    if finite.size:
        bounds: tuple[float, float] | None = (float(finite[0]), float(finite[-1]))
        span = max(bounds[1] - bounds[0], 1e-12)
        mean_val = float(np.mean(finite))
        rms_val = float(np.sqrt(np.mean(finite * finite)))
        resolution = _grid_resolution(finite, span) if single is None else (0.0, 0.0, 0.0, 0.0)
    else:
        bounds = None
        mean_val = 0.0
        rms_val = 0.0
        resolution = (0.0, 0.0, 0.0, 0.0)
    return PreparedDistributionComparison(
        centres_T=centres_arr,
        densities_per_T=densities_arr,
        single_valued_T=single,
        sorted_magnitudes_T=finite,
        bounds_T=bounds,
        mean_T=mean_val,
        rms_T=rms_val,
        grid_resolution=resolution,
    )


def _sorted_quantiles_agree_prepared(
    prep_a: PreparedDistributionComparison,
    prep_b: PreparedDistributionComparison,
) -> bool:
    """Return whether two prepared magnitude distributions match phase-insensitively."""

    if prep_a.bounds_T is None or prep_b.bounds_T is None:
        return True
    min_a, max_a = prep_a.bounds_T
    min_b, max_b = prep_b.bounds_T
    span = max(max_a - min_a, max_b - min_b, 1e-12)
    scale = max(abs(min_a), abs(max_a), abs(min_b), abs(max_b), 1.0)
    el_a, eh_a, mg_a, mhg_a = prep_a.grid_resolution
    el_b, eh_b, mg_b, mhg_b = prep_b.grid_resolution
    low_tol = max(1e-3 * span, 1e-6 * scale, 0.75 * max(el_a, el_b))
    high_tol = max(1e-3 * span, 1e-6 * scale, 0.75 * max(eh_a, eh_b))
    if abs(min_a - min_b) > low_tol or abs(max_a - max_b) > high_tol:
        return False
    moment_tol = max(5e-4 * span, 1e-6 * scale)
    if abs(prep_a.mean_T - prep_b.mean_T) > moment_tol:
        return False
    if abs(prep_a.rms_T - prep_b.rms_T) > moment_tol:
        return False
    finite_a = prep_a.sorted_magnitudes_T
    finite_b = prep_b.sorted_magnitudes_T
    if finite_a.size == finite_b.size:
        diff = np.abs(finite_a - finite_b)
    else:
        n_q = min(max(finite_a.size, finite_b.size, 64), 2048)
        u = np.linspace(0.0, 1.0, n_q)
        qa = np.interp(u, np.linspace(0.0, 1.0, finite_a.size), finite_a)
        qb = np.interp(u, np.linspace(0.0, 1.0, finite_b.size), finite_b)
        diff = np.abs(qa - qb)
    w1 = float(np.mean(diff))
    max_q = float(np.max(diff))
    w1_tol = max(5e-4 * span, 1e-6 * scale, 1.25 * max(mhg_a, mhg_b))
    max_q_tol = max(2e-3 * span, 1e-6 * scale, 0.75 * max(mg_a, mg_b))
    return w1 <= w1_tol and max_q <= max_q_tol


def distributions_agree_prepared(
    prep_a: PreparedDistributionComparison,
    prep_b: PreparedDistributionComparison,
    *,
    common_edges: np.ndarray | None = None,
    single_valued_tol_T: float = FIELD_GROUP_TOLERANCE_T,
    cdf_tol: float = 5e-3,
    w1_tol: float = 2e-3,
) -> bool:
    """Compare two :class:`PreparedDistributionComparison` objects phase-insensitively."""

    if prep_a.single_valued_T is not None or prep_b.single_valued_T is not None:
        if prep_a.single_valued_T is None or prep_b.single_valued_T is None:
            return False
        return abs(prep_a.single_valued_T - prep_b.single_valued_T) <= float(single_valued_tol_T)
    if prep_a.bounds_T is not None and prep_b.bounds_T is not None:
        return _sorted_quantiles_agree_prepared(prep_a, prep_b)
    return _histogram_cdfs_agree(
        prep_a.centres_T,
        prep_a.densities_per_T,
        prep_b.centres_T,
        prep_b.densities_per_T,
        common_edges=common_edges,
        cdf_tol=cdf_tol,
        w1_tol=w1_tol,
    )


def distributions_agree(
    centres_a: np.ndarray,
    densities_a: np.ndarray,
    magnitudes_a: np.ndarray,
    centres_b: np.ndarray,
    densities_b: np.ndarray,
    magnitudes_b: np.ndarray,
    *,
    single_valued_tol_T: float = FIELD_GROUP_TOLERANCE_T,
    cdf_tol: float = 5e-3,
    w1_tol: float = 2e-3,
) -> bool:
    """Return whether two field-magnitude distributions agree phase-insensitively.

    Single-valued distributions agree when their field magnitudes lie within
    ``single_valued_tol_T``; a single-valued distribution never agrees with a
    continuous one; continuous distributions agree via grid-resolution-aware
    sorted quantile / moment comparison when raw magnitudes are available, or
    histogram CDF comparison for histogram-only payloads.
    """

    return distributions_agree_prepared(
        prepare_distribution_comparison(centres_a, densities_a, magnitudes_a),
        prepare_distribution_comparison(centres_b, densities_b, magnitudes_b),
        single_valued_tol_T=single_valued_tol_T,
        cdf_tol=cdf_tol,
        w1_tol=w1_tol,
    )


def merge_identical_curves(
    series: Sequence[DistributionSeries],
    *,
    common_edges: np.ndarray | None = None,
    cdf_tol: float = 5e-3,
    w1_tol: float = 2e-3,
    multiplicities: Sequence[int] | None = None,
) -> list[MergedContinuousCurve]:
    """Group continuous curves whose distributions agree phase-insensitively.

    Comparison uses grid-resolution-aware empirical quantile / Wasserstein-1
    distance and moments when raw magnitudes are available, and histogram CDF
    agreement for histogram-only series, so symmetry-equivalent sites with
    shifted phase origins on a finite grid merge cleanly while genuinely
    distinct distributions remain separate.
    """

    weights = (
        [max(1, int(m)) for m in multiplicities]
        if multiplicities is not None
        else [1] * len(series)
    )
    prepared_items = [
        prepare_distribution_comparison(centres, densities, magnitudes)
        for centres, densities, magnitudes, _label in series
    ]

    groups: list[
        tuple[
            DistributionSeries,
            PreparedDistributionComparison,
            list[tuple[np.ndarray, int]],
            list[str],
            list[int],
        ]
    ] = []
    for item, weight, prep in zip(series, weights, prepared_items, strict=True):
        centres, densities, _magnitudes, label = item
        placed = False
        for (
            ref_item,
            ref_prep,
            group_densities,
            group_labels,
            group_weights,
        ) in groups:
            ref_centres = ref_item[0]
            if not distributions_agree_prepared(
                ref_prep,
                prep,
                common_edges=common_edges,
                cdf_tol=cdf_tol,
                w1_tol=w1_tol,
            ):
                continue
            group_labels.append(label)
            group_weights.append(weight)
            if ref_centres.shape == centres.shape and np.allclose(
                ref_centres, centres, rtol=1e-6, atol=1e-9
            ):
                group_densities.append((densities, weight))
            placed = True
            break
        if not placed:
            groups.append((item, prep, [(densities, weight)], [label], [weight]))
    out: list[MergedContinuousCurve] = []
    for ref_item, _ref_prep, group_densities, labels, group_weights in groups:
        total_weight = sum(group_weights)
        density_weight_sum = float(sum(w for _d, w in group_densities))
        mean_density = (
            sum(d * float(w) for d, w in group_densities) / density_weight_sum
            if density_weight_sum > 0.0
            else ref_item[1]
        )
        out.append(
            MergedContinuousCurve(
                centres_T=ref_item[0],
                densities_per_T=mean_density,
                labels=tuple(labels),
                merged_label=merged_series_label(labels, count=total_weight),
                multiplicity=total_weight if multiplicities is not None else None,
            )
        )
    return out


def _edges_are_uniform(edges: np.ndarray) -> bool:
    widths = np.diff(edges)
    if widths.size <= 1:
        return True
    return bool(np.allclose(widths, widths[0], rtol=1e-6, atol=1e-12))


def prepare_distribution_plot(
    series: Sequence[DistributionSeries],
    *,
    multiplicities: Sequence[int] | None = None,
) -> PreparedDistributionPlot:
    """Prepare binned densities, merged curves/lines and site average for plotting and export.

    Both the distribution plot dialog and its tabular export consume this helper
    so the plotted site average and exported ``p_average`` column always match.
    ``interval_edges`` covers the unpadded histogram support (never adding
    wide plot-padding bins to the density table). When ``multiplicities`` are
    provided, each series is weighted by its orbit multiplicity.
    """

    if multiplicities is not None and len(multiplicities) != len(series):
        raise ValueError("multiplicities must have the same length as series")
    mults = (
        [max(1, int(m)) for m in multiplicities]
        if multiplicities is not None
        else [1] * len(series)
    )
    total_sites = sum(mults)
    if total_sites == 0:
        empty = np.asarray([], dtype=float)
        return PreparedDistributionPlot(
            total_sites=0,
            continuous=(),
            single_valued=(),
            merged_curves=(),
            merged_lines=(),
            plot_low=0.0,
            plot_high=1.0,
            common_edges=None,
            interval_edges=empty,
            site_densities=(),
            average_density=empty,
            show_average=False,
            bins_are_uniform=True,
        )

    continuous: list[DistributionSeries] = []
    continuous_mults: list[int] = []
    single_valued: list[tuple[float, str]] = []
    single_valued_mults: list[int] = []
    for item, weight in zip(series, mults, strict=True):
        centres, _densities, magnitudes, label = item
        value = single_valued_field(centres, magnitudes)
        if value is not None:
            single_valued.append((value, label))
            single_valued_mults.append(weight)
        else:
            continuous.append(item)
            continuous_mults.append(weight)

    common_edges: np.ndarray | None = None
    if len(continuous) > 1:
        common = common_binned_series(continuous)
        if common is not None:
            continuous, common_edges = common

    x_limits = [
        field_axis_limits(centres, magnitudes) for centres, _densities, magnitudes, _label in series
    ]
    plot_low = min(limit[0] for limit in x_limits)
    plot_high = max(limit[1] for limit in x_limits)
    if common_edges is None:
        for centres, _densities, _magnitudes, _label in continuous:
            edges = histogram_edges_from_centres(centres, plot_low, plot_high)
            plot_low = min(plot_low, float(edges[0]))
            plot_high = max(plot_high, float(edges[-1]))

    use_mults = multiplicities is not None
    merged_curves = tuple(
        merge_identical_curves(
            continuous,
            common_edges=common_edges,
            multiplicities=continuous_mults if use_mults else None,
        )
    )
    merged_lines = tuple(
        merge_identical_single_valued(
            single_valued,
            multiplicities=single_valued_mults if use_mults else None,
        )
    )
    show_average = (
        total_sites > 1 and bool(continuous) and (len(merged_curves) > 1 or bool(merged_lines))
    )

    if not continuous:
        empty = np.asarray([], dtype=float)
        interval_edges = empty
        site_densities: tuple[np.ndarray, ...] = ()
        average_density = empty
        bins_are_uniform = True
    elif common_edges is not None:
        interval_edges = common_edges
        site_densities = tuple(densities for _c, densities, _m, _l in continuous)
        weighted = sum(
            float(weight) * densities
            for weight, densities in zip(continuous_mults, site_densities, strict=True)
        )
        average_density = weighted / float(total_sites)
        bins_are_uniform = True
    elif len(continuous) == 1:
        centres, densities, _m, _l = continuous[0]
        interval_edges = histogram_edges_from_centres(centres, plot_low, plot_high)
        site_densities = (densities,)
        average_density = densities * (float(continuous_mults[0]) / float(total_sites))
        bins_are_uniform = _edges_are_uniform(interval_edges)
    else:
        native_edges = [
            histogram_edges_from_centres(centres, plot_low, plot_high)
            for centres, _densities, _magnitudes, _label in continuous
        ]
        data_low = min(float(edges[0]) for edges in native_edges)
        data_high = max(float(edges[-1]) for edges in native_edges)
        interval_edges, values_list, average_density = averaged_density_intervals(
            continuous,
            data_low,
            data_high,
            total_sites=total_sites,
            weights=continuous_mults,
        )
        site_densities = tuple(values_list)
        bins_are_uniform = _edges_are_uniform(interval_edges)

    return PreparedDistributionPlot(
        total_sites=total_sites,
        continuous=tuple(continuous),
        single_valued=tuple(single_valued),
        merged_curves=merged_curves,
        merged_lines=merged_lines,
        plot_low=plot_low,
        plot_high=plot_high,
        common_edges=common_edges,
        interval_edges=interval_edges,
        site_densities=site_densities,
        average_density=average_density,
        show_average=show_average,
        bins_are_uniform=bins_are_uniform,
        continuous_multiplicities=tuple(continuous_mults),
        single_valued_multiplicities=tuple(single_valued_mults),
    )


def merge_identical_single_valued(
    items: Sequence[tuple[float, str]],
    *,
    rtol: float = 1e-6,
    atol: float = 1e-9,
    multiplicities: Sequence[int] | None = None,
) -> list[MergedSingleValuedLine]:
    """Group single-valued sites whose field magnitudes agree within tolerance."""

    weights = (
        [max(1, int(m)) for m in multiplicities] if multiplicities is not None else [1] * len(items)
    )
    groups: list[tuple[list[float], list[str], list[int]]] = []
    for (field_T, label), weight in zip(items, weights, strict=True):
        placed = False
        for fields, labels, group_weights in groups:
            ref = fields[0]
            if abs(field_T - ref) <= max(abs(ref) * rtol, atol):
                fields.append(field_T)
                labels.append(label)
                group_weights.append(weight)
                placed = True
                break
        if not placed:
            groups.append(([field_T], [label], [weight]))
    out: list[MergedSingleValuedLine] = []
    for fields, labels, group_weights in groups:
        total_weight = sum(group_weights)
        mean_field = (
            sum(f * float(w) for f, w in zip(fields, group_weights, strict=True))
            / float(total_weight)
            if total_weight > 0
            else float(np.mean(fields))
        )
        out.append(
            MergedSingleValuedLine(
                field_T=mean_field,
                labels=tuple(labels),
                merged_label=merged_series_label(labels, count=total_weight),
                multiplicity=total_weight if multiplicities is not None else None,
            )
        )
    return out


def sanitize_column_name(label: str) -> str:
    """Turn a label into an identifier safe for whitespace-delimited data tables."""

    return "".join(char if char.isalnum() or char in {"_", "-"} else "_" for char in label)


def unique_column_names(raw_names: Sequence[str], *, reserved: Sequence[str] = ()) -> list[str]:
    """Sanitize ``raw_names`` and append ``_2``, ``_3``, ... to disambiguate any collision."""

    used = set(reserved)
    result: list[str] = []
    for raw in raw_names:
        base = sanitize_column_name(raw) or "col"
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        result.append(candidate)
    return result


def field_axis_limits(centres: np.ndarray, magnitudes: np.ndarray) -> tuple[float, float]:
    """Return the field window to plot: the samples (else the centres) with 8 % padding.

    A narrow distribution gets a window at least 4 % of its centre wide, and a
    window never starts below zero when every field is non-negative. With no
    finite value the window is 0 to 1 T.
    """

    source = magnitudes if magnitudes.size else centres
    finite = np.asarray(source[np.isfinite(source)], dtype=float)
    if finite.size == 0:
        return (0.0, 1.0)
    data_min = float(np.min(finite))
    data_max = float(np.max(finite))
    centre = 0.5 * (data_min + data_max)
    span = data_max - data_min
    scale = max(abs(centre), 1.0)
    min_window = max(abs(centre) * 0.04, scale * 1e-4)
    if span < min_window:
        half_window = 0.5 * min_window
        low = centre - half_window
        high = centre + half_window
    else:
        padding = max(0.08 * span, scale * 1e-5)
        low = data_min - padding
        high = data_max + padding
    if data_min >= 0.0:
        low = max(0.0, low)
    if high <= low:
        high = low + max(scale * 1e-4, 1e-6)
    return (low, high)
