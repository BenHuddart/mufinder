"""Tests for demagnetizing tensor helpers."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import re

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import j1

from mufinder.science import demagnetization
from mufinder.science.sample_image import segment_plate_image
from tests.support.cancellation import CancelAfter
from mufinder.science.demagnetization import (
    PLATE_FOURIER_GRID,
    PLATE_FOURIER_PADDING,
    DemagnetizationError,
    DemagnetizingSample,
    DemagnetizationCancelled,
    PlatePhoto,
    VoxelMask,
    demagnetizing_factors_ellipsoid,
    demagnetizing_factors_rectangular_prism,
    demagnetizing_tensor,
    fourier_box_shape,
    fourier_demagnetizing_result,
    infinite_plate_in_plane_uvw,
    magnetometric_rectangular_prism_tensor,
    principal_demagnetizing_tensor,
    sample_fourier_box,
    sample_orientation,
    voxel_demagnetizing_tensor,
)
from mufinder.science.lattice import reciprocal_to_cartesian

_CUBIC = np.eye(3) * 4.0
_HEXAGONAL = np.array([[3.0, 0.0, 0.0], [-1.5, 1.5 * np.sqrt(3.0), 0.0], [0.0, 0.0, 5.0]])
_MONOCLINIC = np.array(
    [
        [5.1, 0.0, 0.0],
        [0.0, 4.2, 0.0],
        [6.3 * np.cos(np.radians(107.5)), 0.0, 6.3 * np.sin(np.radians(107.5))],
    ]
)
_TRICLINIC = np.array(
    [
        [4.8, 0.0, 0.0],
        [5.3 * np.cos(np.radians(73.0)), 5.3 * np.sin(np.radians(73.0)), 0.0],
        [1.1, -1.7, 5.9],
    ]
)


def _prolate_closed_form(a: float, c: float) -> tuple[float, float, float]:
    e = np.sqrt(1.0 - (a / c) ** 2)
    nz = (1.0 - e * e) / (2.0 * e**3) * (np.log((1.0 + e) / (1.0 - e)) - 2.0 * e)
    return (0.5 * (1.0 - nz), 0.5 * (1.0 - nz), nz)


def _oblate_closed_form(a: float, c: float) -> tuple[float, float, float]:
    eta = np.sqrt((a / c) ** 2 - 1.0)
    nz = (1.0 + eta * eta) / eta**3 * (eta - np.arctan(eta))
    return (0.5 * (1.0 - nz), 0.5 * (1.0 - nz), nz)


def _rotation_about_z(angle_deg: float) -> np.ndarray:
    t = np.radians(angle_deg)
    return np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]])


def _prism(shape: str) -> DemagnetizingSample:
    return DemagnetizingSample(shape=shape, prism_lengths=(1.0, 1.0, 2.0))


@pytest.fixture
def _fresh_tensor_cache():
    # Its key does not include a patched grid, and cache/bad-trace tests must really calculate.
    demagnetization.clear_fourier_cache()
    yield
    demagnetization.clear_fourier_cache()


# demagnetizing_tensor: shape dispatch


def test_demagnetizing_tensor_supports_simple_limits() -> None:
    np.testing.assert_allclose(
        demagnetizing_tensor(DemagnetizingSample(shape="sphere")), np.eye(3) / 3.0
    )
    np.testing.assert_allclose(
        demagnetizing_tensor(DemagnetizingSample(shape="infinite_plate", plate_normal_axis="b")),
        np.diag([0.0, 1.0, 0.0]),
    )


@pytest.mark.parametrize("shape", ["none", "", "OFF", "no demag"])
def test_demagnetizing_tensor_no_demag_aliases_return_zeros(shape: str) -> None:
    np.testing.assert_array_equal(
        demagnetizing_tensor(DemagnetizingSample(shape=shape)), np.zeros((3, 3))
    )


@pytest.mark.parametrize("shape", ["Plate", "infiniteplate", "infinite plate"])
def test_demagnetizing_tensor_plate_aliases_select_infinite_plate(shape: str) -> None:
    np.testing.assert_allclose(
        demagnetizing_tensor(DemagnetizingSample(shape=shape, plate_normal_axis="c")),
        np.diag([0.0, 0.0, 1.0]),
    )


@pytest.mark.parametrize(
    ("axis", "index"),
    [("a", 0), ("x", 0), ("B", 1), ("y", 1), ("c", 2), ("Z", 2)],
)
def test_infinite_plate_normal_accepts_lattice_and_cartesian_axes(axis: str, index: int) -> None:
    expected = np.zeros((3, 3))
    expected[index, index] = 1.0

    tensor = demagnetizing_tensor(DemagnetizingSample(shape="plate", plate_normal_axis=axis))

    np.testing.assert_allclose(tensor, expected)


def test_infinite_plate_rejects_unknown_normal_axis() -> None:
    with pytest.raises(DemagnetizationError, match="plate_normal_axis"):
        demagnetizing_tensor(DemagnetizingSample(shape="plate", plate_normal_axis="q"))


def test_demagnetizing_tensor_ellipsoid_branch_diagonal() -> None:
    sample = DemagnetizingSample(shape="ellipsoid", semi_axes=(1.0, 1.0, 4.0))
    tensor = demagnetizing_tensor(sample)

    # An aligned ellipsoid has a diagonal tensor of unit trace.
    np.testing.assert_allclose(tensor - np.diag(np.diag(tensor)), 0.0, atol=1e-12)
    assert float(np.trace(tensor)) == pytest.approx(1.0)


def test_demagnetizing_tensor_rejects_ellipsoid_without_three_semi_axes() -> None:
    with pytest.raises(DemagnetizationError, match="semi_axes must contain three numbers"):
        demagnetizing_tensor(DemagnetizingSample(shape="ellipsoid", semi_axes=(1.0, 2.0)))  # type: ignore[arg-type]


def test_demagnetizing_tensor_rejects_non_positive_semi_axes() -> None:
    with pytest.raises(DemagnetizationError, match="semi_axes values must be positive"):
        demagnetizing_tensor(DemagnetizingSample(shape="ellipsoid", semi_axes=(1.0, -2.0, 3.0)))


def test_demagnetizing_tensor_rectangular_prism_branch_is_the_aharoni_diagonal() -> None:
    sample = DemagnetizingSample(shape="rectangular_prism", prism_lengths=(3.0, 2.0, 0.5))
    tensor = demagnetizing_tensor(sample)

    np.testing.assert_allclose(
        tensor, np.diag(demagnetizing_factors_rectangular_prism((3.0, 2.0, 0.5))), atol=1e-15
    )
    assert float(np.trace(tensor)) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("shape", ["Box", "cuboid", "Rectangular"])
def test_demagnetizing_tensor_prism_aliases_select_rectangular_prism(shape: str) -> None:
    np.testing.assert_allclose(
        demagnetizing_tensor(_prism(shape)), demagnetizing_tensor(_prism("rectangular_prism"))
    )


def test_demagnetizing_tensor_rejects_unknown_shape() -> None:
    with pytest.raises(DemagnetizationError, match="unknown"):
        demagnetizing_tensor(DemagnetizingSample(shape="unknown_shape"))


# demagnetizing_factors_ellipsoid


def test_ellipsoid_sphere_factors_are_one_third() -> None:
    np.testing.assert_allclose(
        demagnetizing_factors_ellipsoid(2.0, 2.0, 2.0), (1.0 / 3.0,) * 3, rtol=0.0, atol=1e-15
    )


@pytest.mark.parametrize("c", [1.0001, 1.5, 4.0, 100.0])
def test_ellipsoid_prolate_spheroid_matches_closed_form(c: float) -> None:
    np.testing.assert_allclose(
        demagnetizing_factors_ellipsoid(1.0, 1.0, c), _prolate_closed_form(1.0, c), atol=1e-12
    )


@pytest.mark.parametrize("a", [1.0001, 1.5, 5.0, 100.0])
def test_ellipsoid_oblate_spheroid_matches_closed_form(a: float) -> None:
    np.testing.assert_allclose(
        demagnetizing_factors_ellipsoid(a, a, 1.0), _oblate_closed_form(a, 1.0), atol=1e-12
    )


@pytest.mark.parametrize(
    "axes",
    [(1.0, 2.0, 4.0), (3.0, 0.2, 7.0), (1e-6, 1.0, 1e6), (1e9, 2e9, 3e9)],
    ids=["triaxial", "flat-needle", "extreme", "large"],
)
def test_ellipsoid_factors_sum_to_one_without_renormalisation(
    axes: tuple[float, float, float],
) -> None:
    factors = demagnetizing_factors_ellipsoid(*axes)

    assert abs(sum(factors) - 1.0) <= 1e-12
    assert all(0.0 <= f <= 1.0 for f in factors)


def test_ellipsoid_triaxial_factor_is_largest_along_the_shortest_axis() -> None:
    factors = demagnetizing_factors_ellipsoid(1.0, 2.0, 4.0)

    assert factors[0] > factors[1] > factors[2]


def test_ellipsoid_two_infinite_axes_gives_plate_limit() -> None:
    # Two infinite axes -> finite axis carries the full factor of 1.
    factors = demagnetizing_factors_ellipsoid(np.inf, np.inf, 1.0)
    np.testing.assert_allclose(factors, (0.0, 0.0, 1.0))


def test_ellipsoid_single_infinite_axis_raises() -> None:
    with pytest.raises(DemagnetizationError, match="infinite axes"):
        demagnetizing_factors_ellipsoid(np.inf, 1.0, 1.0)


@pytest.mark.parametrize("axis", [0.0, np.nan], ids=["zero", "nan"])
def test_ellipsoid_invalid_axis_raises(axis: float) -> None:
    with pytest.raises(DemagnetizationError, match="positive"):
        demagnetizing_factors_ellipsoid(axis, 1.0, 1.0)


# Sample orientation


def test_aligned_sample_tensor_is_the_principal_tensor() -> None:
    sample = DemagnetizingSample(shape="ellipsoid", semi_axes=(1.0, 2.0, 4.0))

    assert not sample.is_oriented
    np.testing.assert_array_equal(
        demagnetizing_tensor(sample), np.diag(demagnetizing_factors_ellipsoid(1.0, 2.0, 4.0))
    )


def test_spheroid_along_110_matches_aligned_spheroid_with_direction_rotated_back() -> None:
    aligned = DemagnetizingSample(shape="ellipsoid", semi_axes=(1.0, 1.0, 3.0))
    oriented = DemagnetizingSample.oriented(
        _CUBIC, (1.0, 1.0, 0.0), (0.0, 0.0, 1.0), shape="ellipsoid", semi_axes=(1.0, 1.0, 3.0)
    )
    rotation = oriented.rotation_matrix()
    np.testing.assert_allclose(rotation[:, 2], np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0))
    np.testing.assert_allclose(rotation[:, 0], (0.0, 0.0, 1.0), atol=1e-15)

    tensor = demagnetizing_tensor(oriented)
    aligned_tensor = demagnetizing_tensor(aligned)
    for m in ((1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.3, -0.4, 0.8)):
        m_hat = np.asarray(m) / np.linalg.norm(m)
        np.testing.assert_allclose(
            tensor @ m_hat, rotation @ (aligned_tensor @ (rotation.T @ m_hat)), atol=1e-14
        )
    # Along the long axis the effective factor is the small axial one.
    assert oriented.effective_demagnetizing_factor((1.0, 1.0, 0.0)) == pytest.approx(
        demagnetizing_factors_ellipsoid(1.0, 1.0, 3.0)[2], abs=1e-14
    )
    np.testing.assert_allclose(tensor, tensor.T)
    assert tensor[0, 1] != pytest.approx(0.0)


@pytest.mark.parametrize(
    ("normal_hkl", "in_plane_uvw", "reciprocal_row"),
    [((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 2), ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0)],
    ids=["001", "100"],
)
def test_plate_normal_to_hkl_of_hexagonal_cell_has_factor_one_along_reciprocal_vector(
    normal_hkl: tuple[float, float, float],
    in_plane_uvw: tuple[float, float, float],
    reciprocal_row: int,
) -> None:
    plate = DemagnetizingSample.oriented(
        _HEXAGONAL, normal_hkl, in_plane_uvw, shape="infinite_plate", plate_normal_axis="c"
    )
    reciprocal = np.linalg.inv(_HEXAGONAL).T[reciprocal_row]

    assert plate.effective_demagnetizing_factor(reciprocal) == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(np.trace(demagnetizing_tensor(plate)), 1.0)
    # The in-plane lattice direction carries no demagnetizing field.
    in_plane = np.asarray(in_plane_uvw) @ _HEXAGONAL
    assert plate.effective_demagnetizing_factor(in_plane) == pytest.approx(0.0, abs=1e-14)


def test_hexagonal_100_normal_is_not_along_the_a_lattice_vector() -> None:
    plate = DemagnetizingSample.oriented(
        _HEXAGONAL, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), shape="infinite_plate"
    )

    # a* is 30 degrees from a in a hexagonal cell, so N along a is cos^2(30).
    assert plate.effective_demagnetizing_factor(_HEXAGONAL[0]) == pytest.approx(0.75)


def test_sample_orientation_reports_angle_of_non_orthogonal_pair() -> None:
    orientation = sample_orientation(_CUBIC, (1.0, 1.0, 0.0), (1.0, 0.0, 0.0))

    assert orientation.angle_deg == pytest.approx(45.0)
    assert not orientation.orthogonal
    rotation = np.asarray(orientation.rotation)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-15)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    np.testing.assert_allclose(rotation[:, 0], np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0))


def test_sample_orientation_of_orthogonal_pair_is_orthogonal() -> None:
    orientation = sample_orientation(_HEXAGONAL, (0.0, 0.0, 1.0), (1.0, 1.0, 0.0))

    assert orientation.angle_deg == pytest.approx(90.0)
    assert orientation.orthogonal


def test_sample_orientation_rejects_parallel_directions() -> None:
    with pytest.raises(DemagnetizationError, match="parallel"):
        sample_orientation(_CUBIC, (1.0, 1.0, 0.0), (2.0, 2.0, 0.0))


@pytest.mark.parametrize(
    ("normal_hkl", "in_plane_uvw", "match"),
    [
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), "normal"),
        ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), "in-plane"),
        ((0.0, np.nan, 1.0), (1.0, 0.0, 0.0), "finite"),
        ((0.0, 1.0), (1.0, 0.0, 0.0), "three numbers"),
    ],
    ids=["zero-normal", "zero-in-plane", "nan", "two-values"],
)
def test_sample_orientation_rejects_unusable_indices(
    normal_hkl: object, in_plane_uvw: object, match: str
) -> None:
    with pytest.raises(DemagnetizationError, match=match):
        sample_orientation(_CUBIC, normal_hkl, in_plane_uvw)  # type: ignore[arg-type]


def test_sample_orientation_rejects_singular_lattice() -> None:
    with pytest.raises(DemagnetizationError, match="singular"):
        sample_orientation(np.zeros((3, 3)), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))


@pytest.mark.parametrize(
    ("normal_hkl", "expected_uvw"),
    [
        ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        ((0.0, 2.0, -3.0), (1.0, 0.0, 0.0)),
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ((2.0, 0.0, 5.0), (0.0, 1.0, 0.0)),
        ((1.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        ((1.0, 1.0, 1.0), (-1.0, 1.0, 0.0)),
        ((1.0, 2.0, 3.0), (-3.0, 0.0, 1.0)),
        ((-2.0, 3.0, -1.0), (-3.0, -2.0, 0.0)),
    ],
)
def test_infinite_plate_in_plane_uvw_returns_exact_zone_direction(
    normal_hkl: tuple[float, float, float], expected_uvw: tuple[float, float, float]
) -> None:
    uvw = infinite_plate_in_plane_uvw(normal_hkl)

    assert uvw == expected_uvw
    assert sum(a * b for a, b in zip(normal_hkl, uvw, strict=True)) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize(
    ("normal_hkl", "expected_uvw", "check_canonical"),
    [
        ((1e-13, 1e-13, 1.0), (-1.0, 0.0, 1e-13), True),
        ((1e-13, 1e-13, 1e-13), (-1.0, 1.0, 0.0), False),
        ((1e-7, 2e-7, 3e-7), (-1.0, 0.0, 1.0 / 3.0), True),
    ],
    ids=["dominant-l", "all-tiny", "small-fractional"],
)
def test_infinite_plate_in_plane_uvw_scales_tiny_fractional_normals_for_persistence(
    normal_hkl: tuple[float, float, float],
    expected_uvw: tuple[float, float, float],
    check_canonical: bool,
) -> None:
    from mufinder.services.magnetic_samples import canonical_sample_payload

    uvw = infinite_plate_in_plane_uvw(normal_hkl)
    assert uvw == pytest.approx(expected_uvw, rel=1e-12, abs=1e-15)
    assert max(abs(v) for v in uvw) >= 1.0

    orientation = sample_orientation(_TRICLINIC, normal_hkl, uvw)
    assert orientation.orthogonal
    assert orientation.angle_deg == pytest.approx(90.0, abs=1e-12)

    plate = DemagnetizingSample.oriented(
        _TRICLINIC, normal_hkl, uvw, shape="infinite_plate", plate_normal_axis="c"
    )
    normal = np.asarray(reciprocal_to_cartesian(normal_hkl, _TRICLINIC.tolist()), dtype=float)
    n_hat = normal / np.linalg.norm(normal)
    assert float(np.max(np.abs(demagnetizing_tensor(plate) - np.outer(n_hat, n_hat)))) < 1e-12
    if check_canonical:
        payload = canonical_sample_payload(plate)
        assert payload["shape"] == "infinite_plate"


@pytest.mark.parametrize(
    "lattice",
    [_CUBIC, _HEXAGONAL, _MONOCLINIC, _TRICLINIC],
    ids=["cubic", "hexagonal", "monoclinic", "triclinic"],
)
@pytest.mark.parametrize(
    "normal_hkl",
    [
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (1.0, 1.0, 0.0),
        (1.0, 0.0, 1.0),
        (0.0, 1.0, 1.0),
        (1.0, 1.0, 1.0),
        (1.0, 2.0, 3.0),
        (-2.0, 3.0, -1.0),
        (0.5, -1.5, 2.5),
    ],
)
def test_infinite_plate_in_plane_uvw_gives_exact_orthogonal_plate_tensor_for_every_crystal_system(
    lattice: np.ndarray, normal_hkl: tuple[float, float, float]
) -> None:
    uvw = infinite_plate_in_plane_uvw(normal_hkl)
    orientation = sample_orientation(lattice, normal_hkl, uvw)

    assert orientation.orthogonal
    assert orientation.angle_deg == pytest.approx(90.0, abs=1e-12)

    plate = DemagnetizingSample.oriented(
        lattice, normal_hkl, uvw, shape="infinite_plate", plate_normal_axis="c"
    )
    normal = np.asarray(reciprocal_to_cartesian(normal_hkl, lattice.tolist()), dtype=float)
    n_hat = normal / np.linalg.norm(normal)
    expected = np.outer(n_hat, n_hat)
    tensor = demagnetizing_tensor(plate)

    assert float(np.max(np.abs(tensor - expected))) < 1e-12
    assert float(np.trace(tensor)) == pytest.approx(1.0, abs=1e-12)
    assert plate.effective_demagnetizing_factor(n_hat) == pytest.approx(1.0, abs=1e-12)

    # Choosing another non-parallel in-plane direction produces the exact same N = n_hat @ n_hat.T.
    alt_uvw = (0.0, 1.0, 1.0) if abs(normal_hkl[0]) > 0.0 else (1.0, -normal_hkl[2], normal_hkl[1])
    alt_plate = DemagnetizingSample.oriented(
        lattice, normal_hkl, alt_uvw, shape="infinite_plate", plate_normal_axis="c"
    )
    assert float(np.max(np.abs(demagnetizing_tensor(alt_plate) - tensor))) < 1e-12


@pytest.mark.parametrize(
    ("normal_hkl", "match"),
    [
        ((0.0, 0.0, 0.0), "non-zero"),
        ((np.nan, 0.0, 1.0), "finite"),
        ((np.inf, 0.0, 1.0), "finite"),
        ((1.0, 2.0), "three numbers"),
    ],
    ids=["zero", "nan", "inf", "two-values"],
)
def test_infinite_plate_in_plane_uvw_rejects_invalid_normal(normal_hkl: object, match: str) -> None:
    with pytest.raises(DemagnetizationError, match=match):
        infinite_plate_in_plane_uvw(normal_hkl)  # type: ignore[arg-type]


def test_sample_accepts_an_explicit_proper_rotation() -> None:
    rotation = _rotation_about_z(30.0)
    sample = DemagnetizingSample(
        shape="ellipsoid", semi_axes=(1.0, 2.0, 2.0), rotation=rotation.tolist()
    )

    expected = rotation @ np.diag(demagnetizing_factors_ellipsoid(1.0, 2.0, 2.0)) @ rotation.T
    np.testing.assert_allclose(demagnetizing_tensor(sample), expected, atol=1e-15)


def test_sample_rejects_non_orthogonal_rotation() -> None:
    shear = np.array([[1.0, 0.2, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    with pytest.raises(DemagnetizationError, match="orthonormal"):
        DemagnetizingSample(shape="sphere", rotation=shear.tolist())


def test_sample_rejects_left_handed_rotation() -> None:
    mirror = np.diag([1.0, 1.0, -1.0])
    with pytest.raises(DemagnetizationError, match="left-handed"):
        DemagnetizingSample(shape="sphere", rotation=mirror.tolist())


@pytest.mark.parametrize(
    "rotation", [[[1.0, 0.0], [0.0, 1.0]], "rotation", np.full((3, 3), np.nan).tolist()]
)
def test_sample_rejects_malformed_rotation(rotation: object) -> None:
    with pytest.raises(DemagnetizationError, match="3x3"):
        DemagnetizingSample(shape="sphere", rotation=rotation)  # type: ignore[arg-type]


def test_sample_rejects_zero_miller_indices() -> None:
    with pytest.raises(DemagnetizationError, match="non-zero"):
        DemagnetizingSample(shape="sphere", normal_hkl=(0, 0, 1), in_plane_uvw=(0, 0, 0))


def test_principal_tensor_ignores_rotation_and_rotate_applies_it() -> None:
    rotation = _rotation_about_z(30.0)
    sample = DemagnetizingSample(
        shape="ellipsoid", semi_axes=(1.0, 2.0, 2.0), rotation=rotation.tolist()
    )
    principal = principal_demagnetizing_tensor(sample)

    np.testing.assert_array_equal(
        principal, np.diag(demagnetizing_factors_ellipsoid(1.0, 2.0, 2.0))
    )
    np.testing.assert_allclose(sample.rotate(principal), demagnetizing_tensor(sample))
    aligned = DemagnetizingSample(shape="sphere")
    assert aligned.rotate(principal) is principal


def test_sample_needs_both_crystallographic_directions() -> None:
    with pytest.raises(DemagnetizationError, match="both"):
        DemagnetizingSample(shape="sphere", normal_hkl=(0.0, 0.0, 1.0))


def test_unresolved_crystallographic_orientation_raises_for_tensor() -> None:
    sample = DemagnetizingSample(
        shape="sphere", normal_hkl=(0.0, 0.0, 1.0), in_plane_uvw=(1.0, 0.0, 0.0)
    )

    with pytest.raises(DemagnetizationError, match="resolved"):
        demagnetizing_tensor(sample)


def test_resolve_orientation_recomputes_rotation_for_a_new_lattice() -> None:
    sample = DemagnetizingSample.oriented(
        _CUBIC, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), shape="infinite_plate"
    )
    resolved = sample.resolve_orientation(_HEXAGONAL)

    np.testing.assert_allclose(sample.rotation_matrix()[:, 2], (1.0, 0.0, 0.0), atol=1e-15)
    np.testing.assert_allclose(
        resolved.rotation_matrix()[:, 2], (np.sqrt(3.0) / 2.0, 0.5, 0.0), atol=1e-15
    )
    aligned = DemagnetizingSample(shape="sphere")
    assert aligned.resolve_orientation(_HEXAGONAL) is aligned


@pytest.mark.parametrize("direction", [(0.0, 0.0, 0.0), (1.0, 2.0), (np.inf, 0.0, 0.0)])
def test_effective_demagnetizing_factor_rejects_unusable_direction(direction: object) -> None:
    with pytest.raises(DemagnetizationError, match="direction"):
        DemagnetizingSample(shape="sphere").effective_demagnetizing_factor(direction)  # type: ignore[arg-type]


# Rectangular prism: Aharoni's closed form


def test_aharoni_cube_factors_are_one_third() -> None:
    np.testing.assert_allclose(
        demagnetizing_factors_rectangular_prism((2.0, 2.0, 2.0)), np.full(3, 1.0 / 3.0), atol=1e-14
    )


def test_aharoni_factors_tend_to_the_plate_limit() -> None:
    factors = demagnetizing_factors_rectangular_prism((1.0, 1.0, 1e-5))

    np.testing.assert_allclose(factors, (0.0, 0.0, 1.0), atol=1e-4)


@pytest.mark.parametrize("ratio", [1e-5, 1e-8, 1e-150])
def test_aharoni_factors_stay_exact_for_extreme_aspect_ratios(ratio: float) -> None:
    # The factors are accurate to about 1e-40 absolute, whatever the ratio.
    needle = demagnetizing_factors_rectangular_prism((1.0, ratio, ratio))
    plate = demagnetizing_factors_rectangular_prism((1.0, 1.0, ratio))

    for factors in (needle, plate):
        assert sum(factors) == pytest.approx(1.0, abs=1e-14)
        assert min(factors) >= 0.0
    np.testing.assert_allclose(needle, (0.0, 0.5, 0.5), atol=10 * ratio + 1e-30)
    assert needle[1] == needle[2]
    np.testing.assert_allclose(plate, (0.0, 0.0, 1.0), atol=10 * ratio + 1e-30)
    assert plate[0] == plate[1]


def test_aharoni_needle_factor_falls_in_proportion_to_its_width() -> None:
    # Along a long square rod the factor is proportional to width / length.
    wide = demagnetizing_factors_rectangular_prism((1.0, 1e-5, 1e-5))[0]
    narrow = demagnetizing_factors_rectangular_prism((1.0, 1e-8, 1e-8))[0]

    assert narrow / wide == pytest.approx(1e-3, rel=1e-3)


def test_aharoni_factors_tend_to_the_needle_limit() -> None:
    factors = demagnetizing_factors_rectangular_prism((1.0, 1.0, 1e5))

    np.testing.assert_allclose(factors, (0.5, 0.5, 0.0), atol=1e-4)


@pytest.mark.parametrize("lengths", [(3.0, 1.0, 0.2), (1.0, 7.0, 2.0), (50.0, 1.0, 1.0)])
def test_aharoni_factors_sum_to_one_and_follow_the_edges(lengths: tuple[float, ...]) -> None:
    factors = demagnetizing_factors_rectangular_prism(lengths)

    assert sum(factors) == pytest.approx(1.0, abs=1e-12)
    # The shortest edge carries the largest factor.
    assert np.argmax(factors) == np.argmin(lengths)
    np.testing.assert_allclose(
        demagnetizing_factors_rectangular_prism(lengths[::-1]), factors[::-1], atol=1e-14
    )


@pytest.mark.parametrize("lengths", [(0.0, 1.0, 1.0), (1.0, -1.0, 1.0), (1.0, np.inf, 1.0)])
def test_aharoni_factors_reject_unusable_lengths(lengths: tuple[float, ...]) -> None:
    with pytest.raises(DemagnetizationError, match="prism_lengths"):
        demagnetizing_factors_rectangular_prism(lengths)


def test_magnetometric_prism_tensor_is_the_diagonal_of_the_factors() -> None:
    np.testing.assert_array_equal(
        magnetometric_rectangular_prism_tensor((10.0, 10.0, 0.25)),
        np.diag(demagnetizing_factors_rectangular_prism((10.0, 10.0, 0.25))),
    )


def test_magnetometric_prism_tensor_warns_that_grid_arguments_are_ignored() -> None:
    with pytest.warns(DeprecationWarning, match="ignored"):
        tensor = magnetometric_rectangular_prism_tensor((1.0, 1.0, 1.0), grid_size=4, padding=1.0)

    np.testing.assert_allclose(tensor, np.eye(3) / 3.0, atol=1e-14)


# Fourier method for voxel shapes


def _full_spectrum_tensor(embedded: np.ndarray, spacing, sample_volume: float) -> np.ndarray:
    """Eq. 11 of Beleggia and De Graef summed over the whole FFT spectrum, as a reference."""

    voxel_volume = float(np.prod(spacing))
    amplitude = np.fft.fftn(embedded) * voxel_volume
    k = np.meshgrid(
        *(
            2.0 * np.pi * np.fft.fftfreq(n, d=step)
            for n, step in zip(embedded.shape, spacing, strict=True)
        ),
        indexing="ij",
    )
    k2 = k[0] ** 2 + k[1] ** 2 + k[2] ** 2
    valid = k2 > 0.0
    power = np.abs(amplitude) ** 2
    box_volume = float(np.prod([n * step for n, step in zip(embedded.shape, spacing, strict=True)]))
    prefactor = 1.0 / (sample_volume * box_volume)
    tensor = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            tensor[i, j] = prefactor * float(
                np.sum(power[valid] * k[i][valid] * k[j][valid] / k2[valid])
            )
    return tensor + np.eye(3) * prefactor * float(np.sum(power[~valid])) / 3.0


def test_voxel_cube_tensor_is_isotropic_with_unit_trace() -> None:
    # Cubic symmetry makes the three diagonal elements equal and the mirror planes
    # remove the off-diagonal ones, so the tensor is exactly 1/3 times the identity.
    result = voxel_demagnetizing_tensor(np.ones((8, 8, 8), dtype=bool), 0.25, padding=2.0)

    np.testing.assert_allclose(result.tensor, np.eye(3) / 3.0, atol=1e-12)


def test_voxel_tensor_matches_the_full_spectrum_sum() -> None:
    mask = np.ones((4, 4, 2), dtype=bool)
    mask[0, 0, 0] = False
    spacing = (0.5, 0.75, 0.2)
    box = fourier_box_shape(mask.shape, spacing, 2.0)
    embedded = np.zeros(box)
    embedded[: mask.shape[0], : mask.shape[1], : mask.shape[2]] = mask
    tensor = _full_spectrum_tensor(embedded, spacing, float(mask.sum()) * float(np.prod(spacing)))

    voxel = voxel_demagnetizing_tensor(mask, spacing, padding=2.0).tensor

    # The full-spectrum sum counts each even-length axis's unpaired Nyquist
    # plane in the off-diagonal elements; the voxel path leaves it out.
    np.testing.assert_allclose(np.diag(voxel), np.diag(tensor), atol=1e-12)
    assert voxel[0, 1] == pytest.approx(tensor[0, 1], abs=2e-3)


def test_mirror_symmetric_voxel_shape_has_no_off_diagonal_elements() -> None:
    mask = np.zeros((7, 6, 4), dtype=bool)
    mask[1:6, :, :] = True
    mask[0, 2:4, 1:3] = True
    mask[6, 2:4, 1:3] = True
    tensor = voxel_demagnetizing_tensor(mask, (0.5, 0.75, 0.2), padding=2.0).tensor

    np.testing.assert_allclose(tensor - np.diag(np.diag(tensor)), 0.0, atol=1e-14)


def _voxel_sphere(n: int) -> np.ndarray:
    x = (np.arange(n) + 0.5) / n * 2.0 - 1.0
    return x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2 <= 1.0


def test_voxel_sphere_tensor_is_one_third_at_48_cubed() -> None:
    # By exact cubic symmetry of the voxel sphere and padded box, N = (1/3) I to machine precision.
    result = voxel_demagnetizing_tensor(_voxel_sphere(48), 1.0 / 24.0, padding=2.0)

    np.testing.assert_allclose(result.tensor, np.eye(3) / 3.0, rtol=0.0, atol=1e-12)
    assert result.box_shape == (96, 96, 96)


@pytest.mark.parametrize(
    ("lengths", "voxels"),
    [
        ((1.0, 1.0, 1.0), (16, 16, 16)),
        ((4.0, 4.0, 1.0), (32, 32, 4)),
        ((20.0, 20.0, 1.0), (64, 64, 2)),
        ((1.0, 1.0, 4.0), (8, 8, 32)),
    ],
    ids=["aspect-1", "plate-4", "plate-20", "needle-4"],
)
def test_voxel_prism_with_anisotropic_voxels_matches_aharoni(
    lengths: tuple[float, float, float], voxels: tuple[int, int, int]
) -> None:
    spacing = tuple(length / count for length, count in zip(lengths, voxels, strict=True))
    result = voxel_demagnetizing_tensor(np.ones(voxels, dtype=bool), spacing, padding=2.0)

    np.testing.assert_allclose(
        np.diag(result.tensor), demagnetizing_factors_rectangular_prism(lengths), rtol=0.02
    )
    np.testing.assert_allclose(result.tensor - np.diag(np.diag(result.tensor)), 0.0, atol=1e-12)


def test_voxel_needle_of_aspect_20_matches_aharoni() -> None:
    lengths = (1.0, 1.0, 20.0)
    result = voxel_demagnetizing_tensor(
        np.ones((6, 6, 60), dtype=bool), (1.0 / 6.0, 1.0 / 6.0, 1.0 / 3.0), padding=2.0
    )

    # The small factor along the needle is resolved to 1e-3 rather than 2 %.
    np.testing.assert_allclose(
        np.diag(result.tensor), demagnetizing_factors_rectangular_prism(lengths), atol=1e-3
    )


def test_voxel_tensor_trace_is_one() -> None:
    result = voxel_demagnetizing_tensor(_voxel_sphere(12), (1.0, 2.0, 0.5), padding=3.0)

    assert result.trace == pytest.approx(1.0, abs=1e-12)


def test_padding_sets_the_box_on_every_axis_from_the_longest_edge() -> None:
    # A plate 64 x 64 x 2 voxels of 20 x 20 x 1: the box spans 2 x 20 along every
    # axis, so 80 voxels through the 1-thick plate, not 2 x 2.
    assert fourier_box_shape((64, 64, 2), (20 / 64, 20 / 64, 0.5), 2.0) == (128, 128, 80)
    assert fourier_box_shape((64, 64, 2), (20 / 64, 20 / 64, 0.5), 3.0)[2] == 120


def test_padding_changes_the_tensor_of_a_plate() -> None:
    mask = np.ones((16, 16, 2), dtype=bool)
    spacing = (0.25, 0.25, 0.25)
    loose = voxel_demagnetizing_tensor(mask, spacing, padding=2.0).tensor
    tight = voxel_demagnetizing_tensor(mask, spacing, padding=4.0).tensor

    assert loose[2, 2] != pytest.approx(tight[2, 2], abs=1e-6)
    assert tight[2, 2] == pytest.approx(
        demagnetizing_factors_rectangular_prism((4.0, 4.0, 0.5))[2], rel=0.01
    )


def test_voxel_tensor_ignores_empty_margins() -> None:
    mask = np.ones((4, 4, 2), dtype=bool)
    padded = np.zeros((9, 7, 5), dtype=bool)
    padded[3:7, 1:5, 2:4] = True

    np.testing.assert_allclose(
        voxel_demagnetizing_tensor(padded, 1.0, padding=2.0).tensor,
        voxel_demagnetizing_tensor(mask, 1.0, padding=2.0).tensor,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"padding": 1.5}, "padding must be at least 2"),
        ({"spacing": 0.0}, "spacing"),
    ],
)
def test_voxel_tensor_rejects_unusable_settings(kwargs: dict[str, float], match: str) -> None:
    options = {"spacing": 1.0, "padding": 2.0, **kwargs}
    spacing = options.pop("spacing")
    with pytest.raises(DemagnetizationError, match=match):
        voxel_demagnetizing_tensor(np.ones((2, 2, 2), dtype=bool), spacing, **options)


def test_voxel_tensor_rejects_empty_and_flat_masks() -> None:
    with pytest.raises(DemagnetizationError, match="empty"):
        voxel_demagnetizing_tensor(np.zeros((3, 3, 3), dtype=bool), 1.0)
    with pytest.raises(DemagnetizationError, match="3-D"):
        voxel_demagnetizing_tensor(np.ones((3, 3), dtype=bool), 1.0)


def test_sample_fourier_box_matches_the_calculation_and_checks_its_size() -> None:
    plate = DemagnetizingSample.image_plate(np.ones((30, 20), dtype=bool), (6.0, 4.0), 0.5)

    assert sample_fourier_box(plate) == fourier_demagnetizing_result(plate).box_shape
    with pytest.raises(DemagnetizationError, match="too thin"):
        sample_fourier_box(replace(plate, plate_thickness=1e-5))
    with pytest.raises(DemagnetizationError, match="closed-form"):
        sample_fourier_box(DemagnetizingSample(shape="sphere"))


def test_voxel_tensor_rejects_a_box_too_large_to_hold() -> None:
    with pytest.raises(DemagnetizationError, match=r"\(limit 268\.4 million\); use coarser voxels"):
        voxel_demagnetizing_tensor(np.ones((64, 64, 1), dtype=bool), (1.0, 1.0, 1e-3))


@pytest.mark.usefixtures("_fresh_tensor_cache")
@pytest.mark.parametrize("transform", ["rfftn", "rfft2"])
def test_running_out_of_memory_is_a_refusal_rather_than_a_crash(
    transform: str, monkeypatch
) -> None:
    def no_memory(*_args: object, **_kwargs: object) -> None:
        raise MemoryError

    monkeypatch.setattr(demagnetization.scipy_fft, transform, no_memory)

    with pytest.raises(DemagnetizationError, match="not enough memory"):
        if transform == "rfftn":
            voxel_demagnetizing_tensor(np.ones((4, 4, 4), dtype=bool), 1.0)
        else:
            fourier_demagnetizing_result(
                DemagnetizingSample.image_plate(np.ones((8, 8), dtype=bool), (3.1, 2.9), 0.17)
            )


# Voxel-grid and image-plate samples


def _disc(n: int) -> np.ndarray:
    x = (np.arange(n) + 0.5) / n * 2.0 - 1.0
    return x[:, None] ** 2 + x[None, :] ** 2 <= 1.0


def _cylinder_axial_factor(height_over_diameter: float) -> float:
    """The exact magnetometric axial factor of a circular cylinder.

    The Beleggia and De Graef integral with its ``k_z`` part done analytically:
    ``N_z = (2R/d) int_0^inf J1(q)^2 (1 - exp(-q d/R)) / q^2 dq``.
    """

    d_over_r = 2.0 * height_over_diameter

    def integrand(q: float) -> float:
        return j1(q) ** 2 * -np.expm1(-q * d_over_r) / q**2

    edges = np.arange(0.0, 410.0, 10.0)
    total = sum(quad(integrand, lo, hi, limit=200)[0] for lo, hi in zip(edges, edges[1:]))
    # Beyond the last edge J1(q)^2 averages 1 / (pi q); in v = 1 / (q d) the rest is smooth.
    tail = quad(lambda v: -np.expm1(-1.0 / v) * v, 0.0, 1.0 / (edges[-1] * d_over_r))[0]
    return 2.0 / d_over_r * (total + d_over_r**2 / np.pi * tail)


def test_cylinder_reference_has_the_known_limits_and_values() -> None:
    assert _cylinder_axial_factor(1.0) == pytest.approx(0.3116, abs=1e-4)
    # A thin disc: 1 - N = (2 t / pi) (ln(4 / t) - 1 / 2).
    for thin in (1e-3, 1e-4):
        expected = 1.0 - 2.0 * thin / np.pi * (np.log(4.0 / thin) - 0.5)
        assert _cylinder_axial_factor(thin) == pytest.approx(expected, abs=2e-5)
    assert _cylinder_axial_factor(50.0) == pytest.approx(8.0 / (3.0 * np.pi * 100.0), rel=0.01)


def test_photo_plate_of_a_thin_square_is_within_five_thousandths_of_a_percent_of_aharoni() -> None:
    grey = np.full((300, 300), 220, dtype=np.uint8)
    grey[50:250, 50:250] = 40
    outline = segment_plate_image(grey).in_plane_mask()

    result = fourier_demagnetizing_result(DemagnetizingSample.image_plate(outline, (5.0, 5.0), 0.1))

    exact = demagnetizing_factors_rectangular_prism((5.0, 5.0, 0.1))
    assert exact[2] == pytest.approx(0.94086, abs=1e-5)
    np.testing.assert_allclose(result.tensor[2, 2], exact[2], rtol=0.00005)
    assert result.trace == pytest.approx(1.0, abs=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("thickness", [0.001, 0.004, 0.02, 0.2, 10.0, 100.0], ids=str)
def test_photo_plates_of_any_proportions_match_their_closed_forms(thickness: float) -> None:
    square = principal_demagnetizing_tensor(
        DemagnetizingSample.image_plate(np.ones((128, 128), dtype=bool), (1.0, 1.0), thickness)
    )
    disc = principal_demagnetizing_tensor(
        DemagnetizingSample.image_plate(_disc(256), (1.0, 1.0), thickness)
    )

    np.testing.assert_allclose(
        np.diag(square),
        demagnetizing_factors_rectangular_prism((1.0, 1.0, thickness)),
        rtol=0.0,
        atol=0.0006,
    )
    axial = _cylinder_axial_factor(thickness)
    np.testing.assert_allclose(
        np.diag(disc), (0.5 * (1.0 - axial), 0.5 * (1.0 - axial), axial), rtol=0.0, atol=0.0006
    )
    assert np.trace(disc) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(
    ("thickness", "square_error", "disc_error"),
    [(0.5, 0.0002, 0.0001), (1.0, 1e-5, 0.00012), (1.5, 0.00015, 0.00022)],
    ids=str,
)
def test_compact_photo_plates_are_not_limited_by_their_images(
    thickness: float, square_error: float, disc_error: float
) -> None:
    square = fourier_demagnetizing_result(
        DemagnetizingSample.image_plate(np.ones((128, 128), dtype=bool), (1.0, 1.0), thickness)
    ).tensor
    disc = fourier_demagnetizing_result(
        DemagnetizingSample.image_plate(_disc(256), (1.0, 1.0), thickness)
    ).tensor

    exact = demagnetizing_factors_rectangular_prism((1.0, 1.0, thickness))
    assert np.max(np.abs(np.diag(square) - exact)) < square_error
    axial = _cylinder_axial_factor(thickness)
    disc_exact = (0.5 * (1.0 - axial), 0.5 * (1.0 - axial), axial)
    assert np.max(np.abs(np.diag(disc) - disc_exact)) < disc_error
    assert np.trace(disc) == pytest.approx(1.0, abs=1e-12)


def test_photo_plate_box_is_four_longest_edges_and_a_voxel_grid_s_is_two_and_a_half() -> None:
    plate = DemagnetizingSample.image_plate(np.ones((64, 64), dtype=bool), (5.0, 5.0), 0.5)
    grid = DemagnetizingSample.voxel_grid(np.ones((32, 32, 4), dtype=bool), (0.125, 0.125, 0.25))

    assert sample_fourier_box(plate) == (1024, 1024, 1050)
    assert sample_fourier_box(grid) == (80, 80, 40)


def _odd_outline() -> np.ndarray:
    # An L, which has an off-diagonal element in the plane.
    outline = np.zeros((40, 30), dtype=bool)
    outline[3:37, 2:10] = True
    outline[3:9, 2:28] = True
    return outline


@pytest.mark.usefixtures("_fresh_tensor_cache")
@pytest.mark.parametrize(
    ("outline", "size", "thickness"),
    [
        (np.ones((64, 64), dtype=bool), (1.0, 1.0), 0.004),
        (np.ones((64, 64), dtype=bool), (1.0, 1.0), 0.1),
        (np.ones((64, 64), dtype=bool), (1.0, 0.6), 0.2),
        (_disc(64), (1.0, 1.0), 0.1),
        (_disc(64), (1.0, 1.0), 0.8),
        (_odd_outline(), (1.0, 0.75), 0.05),
    ],
    ids=["one-layer", "layers", "rectangle", "disc", "thick", "asymmetric"],
)
def test_photo_plate_sum_is_the_fft_of_the_whole_box(
    outline: np.ndarray, size: tuple[float, float], thickness: float, monkeypatch
) -> None:
    # A coarser grid, so that the whole box fits in a test.
    monkeypatch.setattr(demagnetization, "PLATE_FOURIER_GRID", 48)
    plate = DemagnetizingSample.image_plate(outline, size, thickness)

    two_dimensional = fourier_demagnetizing_result(plate)
    model = plate.voxel_model()
    whole_box = voxel_demagnetizing_tensor(model.mask, model.spacing, padding=PLATE_FOURIER_PADDING)

    assert two_dimensional.box_shape == whole_box.box_shape
    assert two_dimensional.voxel_count == whole_box.voxel_count
    np.testing.assert_allclose(two_dimensional.tensor, whole_box.tensor, rtol=0.0, atol=1e-13)


@pytest.mark.usefixtures("_fresh_tensor_cache")
def test_photo_plate_needs_no_more_memory_than_its_outline(monkeypatch) -> None:
    monkeypatch.setattr(demagnetization, "PLATE_FOURIER_GRID", 32)
    transforms = []
    transform = demagnetization.scipy_fft.rfft2
    monkeypatch.setattr(
        demagnetization.scipy_fft,
        "rfft2",
        lambda data, **kw: transforms.append(data.shape) or transform(data, **kw),
    )

    def no_whole_box(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the plate took the FFT of the whole box")

    monkeypatch.setattr(demagnetization.scipy_fft, "rfftn", no_whole_box)

    result = fourier_demagnetizing_result(
        DemagnetizingSample.image_plate(np.ones((64, 64), dtype=bool), (1.0, 1.0), 1.0 / 2345.0)
    )

    assert transforms == [(128, 128)]
    assert result.box_shape[2] > 5000


def test_voxel_cylinder_matches_its_exact_factors() -> None:
    n = 16
    mask = np.broadcast_to(_disc(n)[:, :, None], (n, n, 5 * n))

    tensor = voxel_demagnetizing_tensor(mask, 1.0 / n).tensor

    axial = _cylinder_axial_factor(5.0)
    assert tensor[2, 2] == pytest.approx(axial, abs=2e-3)
    assert tensor[0, 0] == pytest.approx(0.5 * (1.0 - axial), abs=2e-3)


def test_voxel_ellipsoid_converges_to_osborn() -> None:
    # A voxelised sphere is 1/3 by its cubic symmetry alone; this shape is not.
    exact = np.array(demagnetizing_factors_ellipsoid(1.0, 0.5, 0.25))

    def largest_error(n: int) -> float:
        a, b, c = ((np.arange(m) + 0.5) / m * 2.0 - 1.0 for m in (n, n // 2, n // 4))
        mask = a[:, None, None] ** 2 + b[None, :, None] ** 2 + c[None, None, :] ** 2 <= 1.0
        return float(
            np.max(np.abs(np.diag(voxel_demagnetizing_tensor(mask, 2.0 / n).tensor) - exact))
        )

    coarse, fine = largest_error(32), largest_error(64)
    assert fine < 0.5 * coarse
    assert fine < 0.007


@pytest.mark.parametrize(
    ("size", "thickness", "voxels"),
    [
        ((5.0, 5.0), 0.1, (256, 256, 5)),
        ((5.0, 5.0), 0.005, (256, 256, 1)),
        ((5.0, 5.0), 0.5, (256, 256, 26)),
        ((5.0, 5.0), 5.0, (256, 256, 256)),
        ((2.0, 8.0), 1.0, (64, 256, 32)),
        ((1.0, 1.0), 10.0, (26, 26, 256)),
        ((1.0, 1.0), 100.0, (3, 3, 256)),
    ],
    ids=["thin", "foil", "tenth", "cube", "elongated", "rod", "long-rod"],
)
def test_photo_plate_has_256_voxels_along_its_longest_edge(
    size: tuple[float, float], thickness: float, voxels: tuple[int, int, int]
) -> None:
    model = DemagnetizingSample.image_plate(
        np.ones((64, 64), dtype=bool), size, thickness
    ).voxel_model()

    assert model.mask.shape == voxels
    assert max(voxels) == PLATE_FOURIER_GRID
    assert model.lengths == pytest.approx((*size, thickness))
    # Rounding moves an edge by half a voxel at most, so voxels are near cubes once it spans 2.
    if min(voxels) > 1:
        assert max(model.spacing) / min(model.spacing) <= 1.5


def test_photo_plate_outline_model_draws_one_layer_through_the_thickness() -> None:
    plate = DemagnetizingSample.image_plate(np.ones((64, 64), dtype=bool), (5.0, 5.0), 2.0)

    model = plate.plate_outline_model()

    assert model.mask.shape == (256, 256, 1)
    assert model.lengths == pytest.approx((5.0, 5.0, 2.0))


@pytest.mark.parametrize(
    ("size", "cells"),
    [((1.0, 1.0), 256), ((1.0, 0.03), 8), ((1.0, 0.02), 5), ((1.0, 0.001), 1)],
    ids=["square", "eight", "five", "one"],
)
def test_photo_plate_reports_how_many_voxels_its_narrow_side_spans(
    size: tuple[float, float], cells: int
) -> None:
    plate = DemagnetizingSample.image_plate(np.ones((64, 64), dtype=bool), size, 0.001)

    assert plate.plate_cells_across() == cells


@pytest.mark.parametrize("thickness", [0.99e-4, 1e-5, 1e-9], ids=str)
def test_photo_plate_too_thin_is_refused_naming_the_infinite_plate(thickness: float) -> None:
    plate = DemagnetizingSample.image_plate(np.ones((64, 64), dtype=bool), (1.0, 1.0), thickness)

    with pytest.raises(
        DemagnetizationError, match="Choose Infinite plate.*within .*Rectangular prism"
    ):
        sample_fourier_box(plate)
    with pytest.raises(DemagnetizationError, match="Choose Infinite plate"):
        fourier_demagnetizing_result(plate)


@pytest.mark.parametrize(
    ("size", "figure"), [((1.0, 1.0), "0.0006"), ((1.0, 0.1), "0.003")], ids=["square", "ribbon"]
)
def test_refusal_gives_the_infinite_plate_s_error_for_the_plate_in_hand(
    size: tuple[float, float], figure: str
) -> None:
    plate = DemagnetizingSample.image_plate(np.ones((64, 64), dtype=bool), size, 0.8e-4)

    with pytest.raises(DemagnetizationError, match=f"within {figure} .*Rectangular prism"):
        sample_fourier_box(plate)


@pytest.mark.parametrize(
    "size",
    [(5.0, 5.0), (5.0, 3.54), (1.0, 1.0), (1.0, 0.1), (2.0, 0.7)],
    ids=["5x5", "5x3.54", "1x1", "ribbon", "2x0.7"],
)
def test_refusal_figure_is_rounded_up_so_within_holds(size: tuple[float, float]) -> None:
    thickness = max(size) / 12_000.0
    plate = DemagnetizingSample.image_plate(np.ones((64, 64), dtype=bool), size, thickness)
    true_error = 1.0 - demagnetizing_factors_rectangular_prism((*size, thickness))[2]

    with pytest.raises(DemagnetizationError, match=r"within ([0-9.e-]+) for") as refused:
        sample_fourier_box(plate)

    stated = float(re.search(r"within ([0-9.e-]+) for", str(refused.value)).group(1))
    assert true_error <= stated <= 2.0 * true_error


def test_extreme_saved_values_are_refusals_rather_than_other_errors() -> None:
    plate = DemagnetizingSample.from_json(
        {
            **DemagnetizingSample.image_plate(
                np.ones((8, 8), dtype=bool), (1.0, 1.0), 0.1
            ).to_json(),
            "plate_size": [1e308, 1e308],
            "plate_thickness": 1e-308,
        }
    )
    with pytest.raises(DemagnetizationError, match="too thin"):
        sample_fourier_box(plate)

    for spacing in ([float("nan"), 1.0, 1.0], [float("inf"), 1.0, 1.0]):
        grid = DemagnetizingSample.from_json(
            {
                **DemagnetizingSample.voxel_grid(np.ones((2, 2, 2), dtype=bool), 1.0).to_json(),
                "voxel_spacing": spacing,
            }
        )
        with pytest.raises(DemagnetizationError, match="spacing"):
            sample_fourier_box(grid)


def test_plate_at_the_thin_limit_is_not_refused_for_rounding_its_edges() -> None:
    outline = np.ones((64, 64), dtype=bool)

    for height in (1.0, 0.996, 0.5, 0.1, 0.0059):
        assert sample_fourier_box(DemagnetizingSample.image_plate(outline, (1.0, height), 1e-4))


@pytest.mark.parametrize(
    ("size", "thickness"),
    [
        ((1.0, 1.0), 2e4),
        ((1.0, 1.0), 1e6),
        ((1.0, 1.0), 1e18),
        ((1.0, 1.0), 1e308),
        ((1.0, 5e-4), 5e-4),
    ],
    ids=["rod", "spin-box-top", "beyond-int64", "huge", "needle"],
)
def test_photo_needle_too_long_is_refused_naming_the_prism_before_any_voxels_are_built(
    size: tuple[float, float], thickness: float, monkeypatch
) -> None:
    def no_extrusion(*_args: object) -> None:
        raise AssertionError("the plate was extruded")

    monkeypatch.setattr(demagnetization, "extrude_plate", no_extrusion)
    plate = DemagnetizingSample.image_plate(np.ones((64, 64), dtype=bool), size, thickness)

    with pytest.raises(DemagnetizationError, match="Rectangular prism"):
        sample_fourier_box(plate)
    with pytest.raises(DemagnetizationError, match="Rectangular prism"):
        fourier_demagnetizing_result(plate)


def test_photo_plate_limits_are_the_ones_the_refusal_names() -> None:
    outline = np.ones((64, 64), dtype=bool)

    assert sample_fourier_box(DemagnetizingSample.image_plate(outline, (1.0, 1.0), 1e-4))
    # There is no limit on thickness as such: a rod from an end-on photo works.
    assert sample_fourier_box(DemagnetizingSample.image_plate(outline, (1.0, 1.0), 1000.0))
    # The time limit lets a needle about 2000 widths long through, and refuses a longer one.
    assert sample_fourier_box(DemagnetizingSample.image_plate(outline, (1.0, 6e-4), 6e-4))
    with pytest.raises(DemagnetizationError, match="Rectangular prism"):
        sample_fourier_box(DemagnetizingSample.image_plate(outline, (1.0, 5e-4), 5e-4))


@pytest.mark.usefixtures("_fresh_tensor_cache")
def test_fourier_tensor_whose_trace_is_off_by_over_a_percent_raises(monkeypatch) -> None:
    transform = demagnetization.scipy_fft.rfftn
    monkeypatch.setattr(
        demagnetization.scipy_fft, "rfftn", lambda *args, **kw: 0.99 * transform(*args, **kw)
    )

    with pytest.raises(DemagnetizationError, match=r"trace 0\.9801 rather than 1"):
        voxel_demagnetizing_tensor(np.ones((4, 4, 4), dtype=bool), 1.0)


@pytest.mark.usefixtures("_fresh_tensor_cache")
def test_photo_plate_whose_trace_is_off_by_over_a_percent_raises(monkeypatch) -> None:
    transform = demagnetization.scipy_fft.rfft2
    monkeypatch.setattr(
        demagnetization.scipy_fft, "rfft2", lambda *args, **kw: 0.99 * transform(*args, **kw)
    )
    plate = DemagnetizingSample.image_plate(np.ones((8, 8), dtype=bool), (3.3, 2.1), 0.19)

    with pytest.raises(DemagnetizationError, match=r"trace 0\.9801 rather than 1"):
        fourier_demagnetizing_result(plate)


@pytest.mark.usefixtures("_fresh_tensor_cache")
def test_fourier_tensor_whose_trace_is_not_a_number_raises(monkeypatch) -> None:
    transform = demagnetization.scipy_fft.rfftn
    monkeypatch.setattr(
        demagnetization.scipy_fft, "rfftn", lambda *args, **kw: np.nan * transform(*args, **kw)
    )

    with pytest.raises(DemagnetizationError, match="trace nan rather than 1"):
        voxel_demagnetizing_tensor(np.ones((4, 4, 4), dtype=bool), 1.0)


@pytest.mark.usefixtures("_fresh_tensor_cache")
def test_fourier_tensor_whose_trace_is_within_a_percent_is_used(monkeypatch) -> None:
    transform = demagnetization.scipy_fft.rfftn
    monkeypatch.setattr(
        demagnetization.scipy_fft, "rfftn", lambda *args, **kw: 0.999 * transform(*args, **kw)
    )

    result = voxel_demagnetizing_tensor(np.ones((4, 4, 4), dtype=bool), 1.0)

    assert result.trace == pytest.approx(0.998, abs=1e-3)


def test_voxel_grid_sample_uses_the_fourier_tensor() -> None:
    mask = np.ones((8, 8, 2), dtype=bool)
    sample = DemagnetizingSample.voxel_grid(mask, (0.5, 0.5, 0.25))

    assert sample.shape == "voxel_grid"
    assert sample.uses_fourier_method
    np.testing.assert_allclose(
        principal_demagnetizing_tensor(sample),
        voxel_demagnetizing_tensor(mask, (0.5, 0.5, 0.25)).tensor,
    )


def test_voxel_grid_sample_is_rotated_like_any_shape() -> None:
    sample = DemagnetizingSample.voxel_grid(
        np.ones((8, 4, 2), dtype=bool), 1.0, rotation=_rotation_about_z(90.0)
    )
    principal = principal_demagnetizing_tensor(sample)

    np.testing.assert_allclose(demagnetizing_tensor(sample)[0, 0], principal[1, 1], atol=1e-12)


def test_image_plate_of_a_thin_disc_is_a_plate_along_its_normal() -> None:
    sample = DemagnetizingSample.image_plate(_disc(64), (5.0, 5.0), 0.05)
    tensor = demagnetizing_tensor(sample)

    assert tensor[2, 2] > 0.95
    assert tensor[0, 0] == pytest.approx(tensor[1, 1], abs=1e-3)
    assert fourier_demagnetizing_result(sample).trace == pytest.approx(1.0, abs=1e-12)


def test_image_plate_of_a_rectangle_matches_aharoni() -> None:
    sample = DemagnetizingSample.image_plate(
        np.ones((30, 20), dtype=bool),
        (6.0, 4.0),
        1.0,
    )

    np.testing.assert_allclose(
        np.diag(principal_demagnetizing_tensor(sample)),
        demagnetizing_factors_rectangular_prism((6.0, 4.0, 1.0)),
        rtol=0.02,
    )


def test_image_plate_voxels_follow_the_grid_and_thickness() -> None:
    sample = DemagnetizingSample.image_plate(np.ones((40, 20), dtype=bool), (8.0, 4.0), 0.3)
    model = sample.voxel_model()

    assert model.mask.shape == (256, 128, 10)
    np.testing.assert_allclose(model.spacing, (0.03125, 0.03125, 0.03))
    np.testing.assert_allclose(model.lengths, (8.0, 4.0, 0.3))


def test_image_plate_stores_a_large_outline_at_256_cells() -> None:
    sample = DemagnetizingSample.image_plate(np.ones((1024, 512), dtype=bool), (2.0, 1.0), 0.1)

    assert sample.plate_mask is not None
    assert sample.plate_mask.shape == (256, 128)


@pytest.mark.usefixtures("_fresh_tensor_cache")
def test_fourier_tensor_is_cached_per_shape_and_ignores_orientation() -> None:
    sample = DemagnetizingSample.voxel_grid(np.ones((4, 4, 2), dtype=bool), 1.0)
    rotated = DemagnetizingSample.voxel_grid(
        np.ones((4, 4, 2), dtype=bool), 1.0, rotation=_rotation_about_z(30.0)
    )

    assert fourier_demagnetizing_result(sample) is fourier_demagnetizing_result(rotated)
    with pytest.raises(ValueError, match="read-only"):
        fourier_demagnetizing_result(sample).tensor[0, 0] = 1.0


# Cancelling a Fourier calculation


def _cancellable_plate() -> DemagnetizingSample:
    return DemagnetizingSample.image_plate(np.ones((8, 8), dtype=bool), (1.0, 1.0), 0.5)


def _cancellable_voxels() -> DemagnetizingSample:
    return DemagnetizingSample.voxel_grid(np.ones((6, 4, 3), dtype=bool), 1.0)


@pytest.mark.usefixtures("_fresh_tensor_cache")
@pytest.mark.parametrize("make_sample", [_cancellable_plate, _cancellable_voxels])
def test_cancelled_fourier_tensor_stops_at_the_next_stage(make_sample, monkeypatch) -> None:
    sample = make_sample()
    whole = CancelAfter(None)
    fourier_demagnetizing_result(sample, should_cancel=whole)
    demagnetization.clear_fourier_cache()
    checked = []
    monkeypatch.setattr(
        demagnetization,
        "_checked_result",
        lambda *args: checked.append(1) or pytest.fail("a cancelled sum was finished"),
    )
    stop = CancelAfter(whole.calls // 2)

    with pytest.raises(DemagnetizationCancelled):
        fourier_demagnetizing_result(sample, should_cancel=stop)

    # It stopped at the first check that said yes, not after the remaining stages.
    assert whole.calls > 2
    assert stop.calls == whole.calls // 2
    assert checked == []


@pytest.mark.usefixtures("_fresh_tensor_cache")
def test_plate_tensor_checks_for_cancel_between_its_kz_terms() -> None:
    sample = _cancellable_plate()
    whole = CancelAfter(None)

    result = fourier_demagnetizing_result(sample, should_cancel=whole)

    # The kz loop is the longest stage of a plate, so it is checked at every term.
    assert whole.calls > result.box_shape[2] // 2


@pytest.mark.usefixtures("_fresh_tensor_cache")
@pytest.mark.parametrize("make_sample", [_cancellable_plate, _cancellable_voxels])
def test_uncancelled_fourier_tensor_is_bit_identical_to_one_without_a_cancel_check(
    make_sample,
) -> None:
    sample = make_sample()
    reference = fourier_demagnetizing_result(sample)
    demagnetization.clear_fourier_cache()

    checked = fourier_demagnetizing_result(sample, should_cancel=lambda: False)

    assert checked is not reference
    assert np.array_equal(checked.tensor, reference.tensor)
    assert checked.tensor.dtype == reference.tensor.dtype
    assert checked.trace == reference.trace
    assert checked.box_shape == reference.box_shape
    assert checked.voxel_count == reference.voxel_count


@pytest.mark.usefixtures("_fresh_tensor_cache")
@pytest.mark.parametrize("make_sample", [_cancellable_plate, _cancellable_voxels])
def test_cancelled_fourier_tensor_keeps_no_result_and_a_later_one_runs_normally(
    make_sample,
) -> None:
    sample = make_sample()
    reference = fourier_demagnetizing_result(sample)
    demagnetization.clear_fourier_cache()

    with pytest.raises(DemagnetizationCancelled):
        fourier_demagnetizing_result(sample, should_cancel=CancelAfter(2))

    # Nothing partial was cached: the next call calculates the whole tensor again.
    again = CancelAfter(None)
    result = fourier_demagnetizing_result(sample, should_cancel=again)
    assert again.calls > 2
    assert np.array_equal(result.tensor, reference.tensor)
    assert fourier_demagnetizing_result(sample) is result


@pytest.mark.usefixtures("_fresh_tensor_cache")
def test_cancelling_a_finished_fourier_tensor_is_harmless() -> None:
    sample = _cancellable_plate()
    result = fourier_demagnetizing_result(sample)

    assert fourier_demagnetizing_result(sample, should_cancel=lambda: True) is result


def test_voxel_demagnetizing_tensor_can_be_cancelled() -> None:
    mask = np.ones((6, 4, 3), dtype=bool)

    with pytest.raises(DemagnetizationCancelled):
        voxel_demagnetizing_tensor(mask, 1.0, should_cancel=lambda: True)
    assert np.array_equal(
        voxel_demagnetizing_tensor(mask, 1.0, should_cancel=lambda: False).tensor,
        voxel_demagnetizing_tensor(mask, 1.0).tensor,
    )


@pytest.mark.parametrize(
    ("sample", "match"),
    [
        (DemagnetizingSample(shape="voxel_grid"), "no voxels"),
        (DemagnetizingSample(shape="image_plate"), "no outline"),
        (
            DemagnetizingSample(
                shape="image_plate",
                plate_mask=VoxelMask.from_array(np.ones((4, 4), dtype=bool)),
                plate_thickness=0.0,
            ),
            "thickness must be positive",
        ),
    ],
    ids=["no-voxels", "no-outline", "zero-thickness"],
)
def test_voxel_samples_report_what_is_missing(sample: DemagnetizingSample, match: str) -> None:
    with pytest.raises(DemagnetizationError, match=match):
        demagnetizing_tensor(sample)


def test_image_plate_rejects_an_empty_outline() -> None:
    with pytest.raises(DemagnetizationError, match="sample in it"):
        DemagnetizingSample.image_plate(np.zeros((4, 4), dtype=bool), (1.0, 1.0), 0.1)


def test_closed_form_shape_has_no_fourier_result() -> None:
    with pytest.raises(DemagnetizationError, match="closed-form"):
        fourier_demagnetizing_result(DemagnetizingSample(shape="sphere"))
    with pytest.raises(DemagnetizationError, match="not made of voxels"):
        DemagnetizingSample(shape="sphere").voxel_model()


def test_voxel_mask_round_trips_and_rejects_non_boolean_values() -> None:
    values = np.random.default_rng(3).random((5, 7, 3)) > 0.5
    mask = VoxelMask.from_array(values)

    np.testing.assert_array_equal(mask.array(), values)
    assert VoxelMask.from_json(mask.to_json()) == mask
    assert mask.count == int(values.sum())
    with pytest.raises(DemagnetizationError, match="true and false"):
        VoxelMask.from_array(np.full((2, 2), 0.5))


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {"shape": [2, 2]},
        {"shape": [2, 2], "bits": "not base64!"},
        {"shape": [2, 2, 2, 2], "bits": "AA=="},
        {"shape": [4, 4], "bits": "AA=="},
    ],
    ids=["missing", "no-bits", "bad-base64", "four-dimensional", "wrong-length"],
)
def test_voxel_mask_from_json_reads_unusable_payloads_as_none(payload: object) -> None:
    assert VoxelMask.from_json(payload) is None


# DemagnetizingSample JSON


def test_demagnetizing_sample_round_trips_json() -> None:
    sample = DemagnetizingSample(
        shape="rectangular_prism",
        semi_axes=(1.0, 2.0, 3.0),
        prism_lengths=(4.0, 5.0, 6.0),
    )

    assert DemagnetizingSample.from_json(sample.to_json()) == sample


def test_oriented_sample_round_trips_json() -> None:
    sample = DemagnetizingSample.oriented(
        _HEXAGONAL, (1.0, 0.0, 1.0), (0.0, 1.0, 0.0), shape="ellipsoid", semi_axes=(1.0, 2.0, 3.0)
    )
    payload = sample.to_json()

    assert payload["normal_hkl"] == [1.0, 0.0, 1.0]
    assert payload["in_plane_uvw"] == [0.0, 1.0, 0.0]
    restored = DemagnetizingSample.from_json(payload)
    assert restored == sample
    np.testing.assert_array_equal(demagnetizing_tensor(restored), demagnetizing_tensor(sample))


def test_sample_from_json_without_orientation_is_aligned() -> None:
    sample = DemagnetizingSample.from_json({"shape": "ellipsoid", "semi_axes": [1.0, 2.0, 3.0]})

    assert sample.rotation is None
    assert sample.normal_hkl is None
    assert not sample.is_oriented


@pytest.mark.parametrize(
    "orientation",
    [
        {"rotation": np.diag([1.0, 1.0, -1.0]).tolist()},
        {"rotation": "not-a-matrix"},
        {"normal_hkl": [0.0, 0.0, 1.0]},
        {"normal_hkl": [0.0, 0.0, 1.0], "in_plane_uvw": ["x", 0.0, 0.0]},
        {"normal_hkl": [0.0, 0.0, 0.0], "in_plane_uvw": [1.0, 0.0, 0.0]},
    ],
    ids=["left-handed", "unconvertible", "half-spec", "bad-index", "zero-index"],
)
def test_sample_from_json_reads_unusable_orientation_as_aligned(
    orientation: dict[str, object],
) -> None:
    sample = DemagnetizingSample.from_json(
        {"shape": "ellipsoid", "semi_axes": [1.0, 2.0, 3.0], **orientation}
    )

    assert sample == DemagnetizingSample(shape="ellipsoid", semi_axes=(1.0, 2.0, 3.0))


def test_image_plate_sample_round_trips_json() -> None:
    sample = DemagnetizingSample.image_plate(
        _disc(40),
        (5.0, 4.0),
        0.1,
        photo=PlatePhoto(path="/data/crystal.png", threshold=97.5, invert=True, fill_holes=False),
    )
    restored = DemagnetizingSample.from_json(sample.to_json())

    assert restored == sample
    np.testing.assert_array_equal(demagnetizing_tensor(restored), demagnetizing_tensor(sample))


def test_voxel_grid_sample_round_trips_json() -> None:
    sample = DemagnetizingSample.voxel_grid(np.ones((3, 4, 2), dtype=bool), (1.0, 0.5, 0.25))

    assert DemagnetizingSample.from_json(sample.to_json()) == sample


def test_sample_from_json_without_voxel_fields_reads_defaults() -> None:
    sample = DemagnetizingSample.from_json({"shape": "image_plate"})

    assert sample.plate_mask is None
    assert sample.photo is None
    assert sample.plate_size == (1.0, 1.0)


def test_sample_from_json_reads_unusable_voxel_fields_as_defaults() -> None:
    sample = DemagnetizingSample.from_json(
        {
            "shape": "image_plate",
            "plate_mask": {"shape": [2, 2], "bits": 7},
            "plate_size": [1.0],
            "plate_thickness": "thin",
            "photo": {"path": "a.png", "threshold": "dark", "invert": 1},
        }
    )

    assert sample.plate_mask is None
    assert sample.plate_size == (1.0, 1.0)
    assert sample.plate_thickness == 0.1
    assert sample.photo == PlatePhoto(path="a.png", threshold=None, invert=True)


def test_sample_saved_with_the_retired_settings_loads_and_ignores_them() -> None:
    plate = DemagnetizingSample.image_plate(_disc(40), (5.0, 5.0), 0.1)
    saved = {
        **plate.to_json(),
        "fourier_grid": 128,
        "thickness_voxels": 7,
        "padding": 4.0,
        "smoothing": 2.0,
    }

    restored = DemagnetizingSample.from_json(saved)

    assert restored == plate
    # A thin plate is never smoothed: 2 voxels of the old filter gave N_c = 0.10.
    tensor = demagnetizing_tensor(restored)
    assert tensor[2, 2] > 0.9
    assert np.trace(tensor) == pytest.approx(1.0, abs=1e-12)
    for key in ("fourier_grid", "thickness_voxels", "padding", "smoothing"):
        assert key not in restored.to_json()


def test_summary_json_names_each_mask_by_its_digest() -> None:
    plate = DemagnetizingSample.image_plate(_disc(40), (5.0, 4.0), 0.1)
    voxels = DemagnetizingSample.voxel_grid(np.ones((3, 4, 2), dtype=bool), 1.0)

    summary = plate.summary_json()
    assert summary["plate_mask"] == {
        "shape": [40, 40],
        "sha256": hashlib.sha256(plate.plate_mask.bits).hexdigest(),
    }
    assert summary["plate_size"] == [5.0, 4.0]
    assert voxels.summary_json()["voxels"]["shape"] == [3, 4, 2]
    assert "bits" not in str(summary)
    sphere = DemagnetizingSample(shape="sphere")
    assert sphere.summary_json() == sphere.to_json()


def test_sample_from_json_non_mapping_returns_default() -> None:
    assert DemagnetizingSample.from_json(["not", "a", "mapping"]) == DemagnetizingSample()


def test_sample_from_json_fills_defaults_for_falsy_values() -> None:
    sample = DemagnetizingSample.from_json({"shape": "  ", "plate_normal_axis": ""})
    assert sample.shape == "none"
    assert sample.plate_normal_axis == "c"


@pytest.mark.parametrize(
    "semi_axes",
    [None, [1.0, 2.0], "not-a-number"],
    ids=["missing", "two-values", "unconvertible"],
)
def test_sample_from_json_falls_back_to_unit_axes_for_unusable_triplets(semi_axes: object) -> None:
    sample = DemagnetizingSample.from_json({"shape": "ellipsoid", "semi_axes": semi_axes})

    assert sample.semi_axes == (1.0, 1.0, 1.0)


def test_sample_from_json_reads_valid_triplets() -> None:
    sample = DemagnetizingSample.from_json(
        {"shape": "ellipsoid", "semi_axes": [1.5, 2.5, 3.5], "prism_lengths": ["4", "5", "6"]}
    )

    assert sample.semi_axes == (1.5, 2.5, 3.5)
    assert sample.prism_lengths == (4.0, 5.0, 6.0)
