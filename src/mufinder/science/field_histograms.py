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

from collections.abc import Sequence
from dataclasses import dataclass
import re

import numpy as np

from mufinder.science.magnetic_fields import automatic_histogram_bins, field_magnitude_histogram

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

    @property
    def count(self) -> int:
        return len(self.labels)


@dataclass(frozen=True, slots=True)
class MergedSingleValuedLine:
    """One or more single-valued sites sharing the same field magnitude."""

    field_T: float
    labels: tuple[str, ...]
    merged_label: str

    @property
    def count(self) -> int:
        return len(self.labels)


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

    series: list[DistributionSeries] = []
    for index, result in enumerate(results):
        centres = np.asarray(getattr(result, "histogram_centres_T", []), dtype=float)
        counts = np.asarray(getattr(result, "histogram_counts", []), dtype=float)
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
        label = str(getattr(result, "site_label", f"site {index + 1}"))
        series.append((centres, densities, magnitudes, label))
    return series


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
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Split ``low``-``high`` at every series' bin edges and read each series on the pieces.

    Returns the interval edges, one density array per input series (preserving
    order even when labels collide) and the site-average density divided by
    ``total_sites`` (defaulting to ``len(series)``).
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
            mask = (midpoints >= left) & (midpoints < right)
            if index == len(densities) - 1:
                mask = mask | np.isclose(midpoints, right)
            values[mask] = float(density)
        values_list.append(values)
    denom = float(total_sites if total_sites is not None else max(len(series), 1))
    average_values = (
        np.sum(values_list, axis=0) / denom
        if values_list and denom > 0.0
        else np.zeros_like(midpoints)
    )
    return edges, values_list, average_values


def merged_series_label(labels: Sequence[str]) -> str:
    """Format a compact legend label for one or more identical curves."""

    items = [str(label) for label in labels]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    parsed = [_TRAILING_INT_RE.match(label) for label in items]
    if all(match is not None for match in parsed):
        prefixes = {match.group(1) for match in parsed if match is not None}
        numbers = [int(match.group(2)) for match in parsed if match is not None]
        if len(prefixes) == 1 and numbers == list(range(numbers[0], numbers[0] + len(numbers))):
            prefix = prefixes.pop()
            return f"{prefix}{numbers[0]}–{numbers[-1]} (×{len(items)})"
    if len(items) <= 3:
        return f"{', '.join(items)} (×{len(items)})"
    return f"{items[0]} + {len(items) - 1} identical (×{len(items)})"


def merge_identical_curves(
    series: Sequence[DistributionSeries],
    *,
    rtol: float = 1e-4,
    atol: float = 1e-6,
) -> list[MergedContinuousCurve]:
    """Group continuous curves with matching centres and agreeing densities."""

    groups: list[tuple[np.ndarray, np.ndarray, list[str]]] = []
    for centres, densities, _magnitudes, label in series:
        placed = False
        for ref_centres, ref_densities, group_labels in groups:
            if ref_centres.shape != centres.shape or ref_densities.shape != densities.shape:
                continue
            scale_x = max(float(np.max(np.abs(ref_centres))) if ref_centres.size else 1.0, 1.0)
            scale_y = max(float(np.max(np.abs(ref_densities))) if ref_densities.size else 1.0, 1.0)
            if np.allclose(centres, ref_centres, rtol=1e-6, atol=1e-9 * scale_x) and np.allclose(
                densities, ref_densities, rtol=rtol, atol=atol * scale_y
            ):
                group_labels.append(label)
                placed = True
                break
        if not placed:
            groups.append((centres, densities, [label]))
    return [
        MergedContinuousCurve(
            centres_T=centres,
            densities_per_T=densities,
            labels=tuple(labels),
            merged_label=merged_series_label(labels),
        )
        for centres, densities, labels in groups
    ]


def merge_identical_single_valued(
    items: Sequence[tuple[float, str]],
    *,
    rtol: float = 1e-6,
    atol: float = 1e-9,
) -> list[MergedSingleValuedLine]:
    """Group single-valued sites whose field magnitudes agree within tolerance."""

    groups: list[tuple[list[float], list[str]]] = []
    for field_T, label in items:
        placed = False
        for fields, labels in groups:
            ref = fields[0]
            if abs(field_T - ref) <= max(abs(ref) * rtol, atol):
                fields.append(field_T)
                labels.append(label)
                placed = True
                break
        if not placed:
            groups.append(([field_T], [label]))
    return [
        MergedSingleValuedLine(
            field_T=float(np.mean(fields)),
            labels=tuple(labels),
            merged_label=merged_series_label(labels),
        )
        for fields, labels in groups
    ]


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
