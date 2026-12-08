"""Tests for the field-distribution probability density curves."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from mufinder.science.field_histograms import (
    averaged_density_intervals,
    common_binned_series,
    density_steps_with_zero_baseline,
    distribution_series,
    field_axis_limits,
    field_magnitudes,
    histogram_edges_from_centres,
    interval_steps_with_zero_baseline,
    merge_identical_curves,
    merge_identical_single_valued,
    merged_series_label,
    normalized_density,
    partition_single_valued_series,
    sanitize_column_name,
    single_valued_field,
    unique_column_names,
)
from mufinder.science.magnetic_fields import MagneticFieldError


def _distribution(label, fields, centres=(), counts=()):
    return SimpleNamespace(
        site_label=label,
        fields_T=np.asarray(fields, dtype=float),
        histogram_centres_T=np.asarray(centres, dtype=float),
        histogram_counts=np.asarray(counts, dtype=float),
    )


def test_zero_padding_uses_bin_edges() -> None:
    x_values, y_values = density_steps_with_zero_baseline(
        np.asarray([1.0, 2.0]), np.asarray([1.0, 0.5]), 0.0, 3.0
    )

    assert x_values == pytest.approx([0.0, 0.5, 0.5, 1.5, 1.5, 2.5, 2.5, 3.0])
    assert y_values == pytest.approx([0.0, 0.0, 1.0, 1.0, 0.5, 0.5, 0.0, 0.0])


def test_steps_of_mismatched_input_are_returned_unchanged() -> None:
    centres = np.asarray([1.0, 2.0])
    densities = np.asarray([1.0])

    x_values, y_values = density_steps_with_zero_baseline(centres, densities, 0.0, 3.0)

    assert x_values is not None and list(x_values) == [1.0, 2.0]
    assert list(y_values) == [1.0]


def test_interval_steps_clip_to_the_window() -> None:
    x_values, y_values = interval_steps_with_zero_baseline(
        np.asarray([0.0, 1.0, 2.0]), np.asarray([0.5, 1.0]), 0.5, 1.5
    )

    assert x_values == pytest.approx([0.5, 1.0, 1.0, 1.5])
    assert y_values == pytest.approx([0.5, 0.5, 1.0, 1.0])


def test_interval_steps_outside_the_window_are_a_flat_baseline() -> None:
    x_values, y_values = interval_steps_with_zero_baseline(
        np.asarray([5.0, 6.0]), np.asarray([1.0]), 0.0, 1.0
    )

    assert x_values == pytest.approx([0.0, 1.0])
    assert y_values == pytest.approx([0.0, 0.0])


def test_edges_from_one_centre_make_a_narrow_bin() -> None:
    edges = histogram_edges_from_centres(np.asarray([2.0]), 0.0, 4.0)

    assert edges[0] < 2.0 < edges[1]
    assert edges[1] - edges[0] == pytest.approx(4e-4)


def test_edges_from_centres_sit_halfway_and_mirror_at_the_ends() -> None:
    edges = histogram_edges_from_centres(np.asarray([1.0, 2.0, 4.0]), 0.0, 5.0)

    assert edges == pytest.approx([0.5, 1.5, 3.0, 5.0])


def test_normalized_density_integrates_to_one() -> None:
    counts = np.asarray([2.0, 4.0, 2.0])
    edges = np.asarray([0.0, 0.5, 1.5, 2.0])
    widths = np.diff(edges)

    density = normalized_density(counts, widths)

    assert np.sum(density * widths) == pytest.approx(1.0)
    assert normalized_density(np.asarray([0.0, 0.0]), np.asarray([1.0, 1.0])) == pytest.approx(
        [0.0, 0.0]
    )


def test_series_uses_the_stored_histogram_normalised_to_density() -> None:
    result = _distribution("site 1", [[0, 0, 1], [0, 0, 3]], centres=[1.0, 3.0], counts=[4, 2])

    ((centres, density, magnitudes, label),) = distribution_series([result])

    edges = histogram_edges_from_centres(centres, 0.0, 4.0)
    assert label == "site 1"
    assert centres == pytest.approx([1.0, 3.0])
    assert np.sum(density * np.diff(edges)) == pytest.approx(1.0)
    assert density == pytest.approx([1.0 / 3.0, 1.0 / 6.0])
    assert magnitudes == pytest.approx([1.0, 3.0])


def test_series_bins_the_samples_without_a_stored_histogram() -> None:
    fields = [[0.0, 0.0, value] for value in np.linspace(1.0, 2.0, 100)]
    result = _distribution("site 1", fields, centres=[1.0], counts=[])

    ((centres, density, _magnitudes, _label),) = distribution_series([result])

    edges = histogram_edges_from_centres(centres, 0.0, 3.0)
    assert centres.size == 64
    assert np.sum(density * np.diff(edges)) == pytest.approx(1.0)


def test_series_leaves_out_a_result_with_neither_histogram_nor_samples() -> None:
    malformed = _distribution("malformed", [[1.0, 2.0]])
    unlabelled = SimpleNamespace(
        fields_T=[[0.0, 0.0, 1.0]], histogram_centres_T=[1.0], histogram_counts=[1.0]
    )

    series = distribution_series([malformed, unlabelled])

    assert [label for *_values, label in series] == ["site 2"]


def test_magnitudes_of_no_samples_are_empty() -> None:
    assert field_magnitudes(SimpleNamespace()).size == 0


def test_single_valued_field_detects_constant_magnitudes_and_single_bin_histograms() -> None:
    constant = _distribution("site 1", [[0.0, 0.0, 0.2]] * 100)
    spread = _distribution("site 2", [[0.0, 0.0, 0.2], [0.0, 0.0, 0.4]])
    series = distribution_series([constant, spread])

    assert single_valued_field(series[0][0], series[0][2]) == pytest.approx(0.2)
    assert single_valued_field(series[1][0], series[1][2]) is None

    continuous, singles = partition_single_valued_series(series)
    assert [label for *_rest, label in continuous] == ["site 2"]
    assert singles == [(pytest.approx(0.2), "site 1")]


def test_series_raises_for_a_non_finite_sample_it_has_to_bin() -> None:
    result = _distribution("site 1", [[0.0, 0.0, 0.2], [0.0, 0.0, np.nan]])

    with pytest.raises(MagneticFieldError, match="non-finite"):
        distribution_series([result])


def test_common_bins_span_every_series_and_integrate_to_one() -> None:
    first = _distribution("a", [[0, 0, 1.0], [0, 0, 1.2]], centres=[1.0, 1.2], counts=[1, 1])
    second = _distribution("b", [[0, 0, 2.0], [0, 0, 2.2]], centres=[2.0, 2.2], counts=[1, 1])
    series = distribution_series([first, second])

    common = common_binned_series(series)

    assert common is not None
    rebinned, edges = common
    assert len(edges) == 11
    assert edges[0] == pytest.approx(1.0) and edges[-1] == pytest.approx(2.2)
    assert [label for *_values, label in rebinned] == ["a", "b"]
    assert all(np.array_equal(centres, rebinned[0][0]) for centres, *_rest in rebinned)
    widths = np.diff(edges)
    for _centres, density, _magnitudes, _label in rebinned:
        assert np.sum(density * widths) == pytest.approx(1.0)


def test_common_bins_need_samples_in_every_series() -> None:
    sampled = _distribution("a", [[0, 0, 1.0]], centres=[1.0], counts=[1])
    stored_only = (np.asarray([1.0]), np.asarray([1.0]), np.asarray([], dtype=float), "b")

    assert common_binned_series([*distribution_series([sampled]), stored_only]) is None


def test_averaged_density_intervals_integrates_to_continuous_site_fraction() -> None:
    series = [
        (np.asarray([1.0, 2.0]), np.asarray([0.6, 0.4]), np.asarray([]), "a"),
        (np.asarray([2.0, 3.0]), np.asarray([0.4, 0.6]), np.asarray([]), "b"),
    ]

    edges, values, average = averaged_density_intervals(series, 0.0, 4.0)

    assert edges == pytest.approx([0.0, 0.5, 1.5, 2.5, 3.5, 4.0])
    assert values[0] == pytest.approx([0.0, 0.6, 0.4, 0.0, 0.0])
    assert values[1] == pytest.approx([0.0, 0.0, 0.4, 0.6, 0.0])
    assert average == pytest.approx([0.0, 0.3, 0.4, 0.3, 0.0])
    assert np.sum(average * np.diff(edges)) == pytest.approx(1.0)

    # With 1 single-valued site out of 3 total sites, the continuous average integrates to 2/3.
    edges_3, _values_3, average_3 = averaged_density_intervals(series, 0.0, 4.0, total_sites=3)
    assert np.sum(average_3 * np.diff(edges_3)) == pytest.approx(2.0 / 3.0)


def test_merge_identical_curves_and_single_valued_sites() -> None:
    centres = np.asarray([0.1, 0.2, 0.3])
    density = np.asarray([2.0, 6.0, 2.0])
    distinct = np.asarray([1.0, 8.0, 1.0])
    merged = merge_identical_curves(
        [
            (centres, density, np.asarray([]), "mu1 equiv 2"),
            (centres, density + 1e-12, np.asarray([]), "mu1 equiv 3"),
            (centres, distinct, np.asarray([]), "mu2"),
            (centres, density, np.asarray([]), "mu1 equiv 4"),
        ]
    )
    assert [(item.labels, item.merged_label, item.densities_per_T.tolist()) for item in merged] == [
        (("mu1 equiv 2", "mu1 equiv 3", "mu1 equiv 4"), "mu1 equiv 2–4 (×3)", density.tolist()),
        (("mu2",), "mu2", distinct.tolist()),
    ]
    assert merged_series_label(["a", "b", "c", "d"]) == "a + 3 identical (×4)"

    singles = merge_identical_single_valued([(0.088, "s1"), (0.12, "s2"), (0.088 + 1e-9, "s3")])
    assert [(item.labels, item.field_T) for item in singles] == [
        (("s1", "s3"), pytest.approx(0.088)),
        (("s2",), pytest.approx(0.12)),
    ]


def test_unique_column_names_disambiguates_collisions_and_reserved_names() -> None:
    assert sanitize_column_name("Site 1 (a)") == "Site_1__a_"
    assert sanitize_column_name("") == ""
    names = unique_column_names(
        ["p_Site 1", "p_Site_1", "p_Site:1", "p_average"], reserved=("B_T", "p_average")
    )
    assert names == ["p_Site_1", "p_Site_1_2", "p_Site_1_3", "p_average_2"]


@pytest.mark.parametrize(
    ("centres", "magnitudes", "expected"),
    [
        ([], [], (0.0, 1.0)),
        ([], [1.0, 2.0], (0.92, 2.08)),
        ([], [2.0, 2.0], (1.96, 2.04)),
        ([1.0, 3.0], [], (0.84, 3.16)),
        ([], [-1.0, 1.0], (-1.16, 1.16)),
        ([], [0.0, 0.5], (0.0, 0.54)),
    ],
)
def test_field_axis_limits(centres, magnitudes, expected) -> None:
    limits = field_axis_limits(
        np.asarray(centres, dtype=float), np.asarray(magnitudes, dtype=float)
    )

    assert limits == pytest.approx(expected)
