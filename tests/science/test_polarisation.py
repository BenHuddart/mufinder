"""Tests for muon-spin polarisation functions, powder averages and spectra."""

from __future__ import annotations

import json

import numpy as np
import pytest

from mufinder.domain.models import Structure
from mufinder.science.magnetic_fields import (
    MagneticFieldDistributionResult,
    calculate_incommensurate_field_distributions,
)
from mufinder.science.nuclear_relaxation import (
    cached_nuclear_width_tensors,
    calculate_nuclear_width_tensors,
    clear_nuclear_width_tensors_cache,
)
from mufinder.science.polarisation import (
    MAX_MAGNITUDE_BINS,
    NUCLEAR_CONVOLUTION_SAMPLES,
    PolarisationError,
    PolarisationResult,
    calculate_lf_polarisation,
    calculate_polarisation,
    calculate_spectrum,
    calculate_tf_polarisation,
    fibonacci_sphere,
)
from tests.support.codata import MUON_GAMMA_RAD_S_T
from tests.support.field_results import field_result
from tests.support.mnsi import MNSI_MUON, mnsi_helix, mnsi_options, mnsi_structure
from tests.support.structures import fcc_cu_host

GAMMA = MUON_GAMMA_RAD_S_T * 1e-6  # rad μs⁻¹ T⁻¹
ZERO = (0.0, 0.0, 0.0)
TIMES = np.linspace(0.0, 10.0, 1001)


_field = field_result


def _distribution(fields, applied=None, label: str = "site 1") -> MagneticFieldDistributionResult:
    return MagneticFieldDistributionResult(
        site_label=label,
        muon_position=ZERO,
        fields_T=np.asarray(fields, dtype=float),
        histogram_centres_T=np.zeros(1),
        histogram_counts=np.zeros(1),
        applied_T=applied,
    )


def _samples(count: int = 10_000, seed: int = 254) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(count, 3)) * 0.02 + np.array([0.01, 0.05, 0.03])


def _direct(fields, times, spin, detector, *, lambda_z=0.0, sigma=0.0) -> np.ndarray:
    """The kernel summed sample by sample, the reference for the histogram evaluation."""

    spin = np.asarray(spin, dtype=float) / np.linalg.norm(spin)
    detector = np.asarray(detector, dtype=float) / np.linalg.norm(detector)
    magnitudes = np.linalg.norm(fields, axis=1)
    directions = fields / magnitudes[:, None]
    constant = (directions @ detector) * (directions @ spin)
    cosine = spin @ detector - constant
    sine = np.einsum("j,ij->i", detector, np.cross(spin, directions))
    phase = np.outer(GAMMA * magnitudes, times)
    oscillation = np.mean(cosine[:, None] * np.cos(phase) + sine[:, None] * np.sin(phase), axis=0)
    return np.mean(constant) * np.exp(-lambda_z * times) + oscillation * np.exp(
        -0.5 * sigma**2 * times**2
    )


# --- The single-field kernel -----------------------------------------------------------


def test_a_field_along_the_spin_only_relaxes_longitudinally() -> None:
    result = calculate_polarisation(_field((0.0, 0.0, 0.1)), TIMES, lambda_z=0.3, sigma_nuclear=0.5)

    np.testing.assert_allclose(result.polarisation, np.exp(-0.3 * TIMES), atol=1e-6)
    assert result.label == "P"


def test_a_field_across_the_spin_gives_a_damped_cosine_at_the_larmor_frequency() -> None:
    result = calculate_polarisation(_field((0.1, 0.0, 0.0)), TIMES, lambda_z=0.3, sigma_nuclear=0.2)
    spectrum = calculate_spectrum(TIMES, result.polarisation, padding_factor=8)

    expected = np.cos(GAMMA * 0.1 * TIMES) * np.exp(-0.5 * 0.2**2 * TIMES**2)
    np.testing.assert_allclose(result.polarisation, expected, atol=1e-6)
    peak = spectrum.frequencies_MHz[np.argmax(spectrum.amplitudes)]
    assert peak == pytest.approx(GAMMA * 0.1 / (2.0 * np.pi), abs=0.02)
    assert spectrum.fields_T[np.argmax(spectrum.amplitudes)] == pytest.approx(0.1, abs=2e-4)


def test_a_detector_across_the_spin_and_the_field_sees_a_pure_sine() -> None:
    result = calculate_polarisation(
        _field((0.0, 0.0, 0.1)),
        TIMES,
        polarisation_direction=(1.0, 0.0, 0.0),
        detector_direction=(0.0, 1.0, 0.0),
    )

    # dS/dt = γ S × B turns a spin along x towards −y in a field along z.
    np.testing.assert_allclose(result.polarisation, -np.sin(GAMMA * 0.1 * TIMES), atol=1e-6)


def test_a_vanishing_field_leaves_the_projection_of_the_spin_on_the_detector() -> None:
    result = calculate_polarisation(
        _field(ZERO), TIMES, polarisation_direction=(1.0, 0.0, 1.0), sigma_nuclear=0.1
    )

    np.testing.assert_allclose(result.polarisation, np.exp(-0.005 * TIMES**2), atol=1e-6)


# --- Distributions, sites and frames ---------------------------------------------------


@pytest.mark.parametrize("times", [TIMES, np.linspace(0.0, 30.0, 601)])
def test_histogram_evaluation_matches_the_direct_sum(times: np.ndarray) -> None:
    fields = _samples()
    result = calculate_polarisation(
        _distribution(fields),
        times,
        polarisation_direction=(1.0, 1.0, 0.0),
        detector_direction=(0.0, 1.0, 1.0),
        lambda_z=0.1,
        sigma_nuclear=0.1,
    )
    direct = _direct(fields, times, (1.0, 1.0, 0.0), (0.0, 1.0, 1.0), lambda_z=0.1, sigma=0.1)

    np.testing.assert_allclose(result.polarisation, direct, atol=1e-4)
    assert result.parameters["magnitude_bins"] >= 2048
    assert result.parameters["max_in_bin_phase_rad"] <= 0.1


def test_the_bin_count_stops_at_its_limit_and_records_the_phase_it_allows() -> None:
    # 1 T of spread over 100 μs would need about 425 000 bins for 0.1 rad.
    fields = np.array([[0.0, 0.0, 0.01], [0.0, 0.0, 1.01]])
    times = np.linspace(0.0, 100.0, 11)

    result = calculate_polarisation(_distribution(fields), times, polarisation_direction=(1, 0, 0))

    assert result.parameters["magnitude_bins"] == MAX_MAGNITUDE_BINS
    assert result.parameters["max_in_bin_phase_rad"] > 0.1


def test_translated_rows_of_a_site_count_equally_with_no_new_weights() -> None:
    rows = [
        _field((0.0, 0.1, 0.0), label="Mu + (0, 0, 0)"),
        _field((0.0, 0.2, 0.0), label="Mu + (1, 0, 0)"),
        _field((0.0, 0.3, 0.0), label="Mu + (2, 0, 0)"),
    ]

    result = calculate_polarisation(rows, TIMES)

    expected = np.mean([np.cos(GAMMA * b * TIMES) for b in (0.1, 0.2, 0.3)], axis=0)
    np.testing.assert_allclose(result.polarisation, expected, atol=5e-4)


def test_sites_are_averaged_with_their_weights() -> None:
    sites = [_field((0.0, 0.0, 0.1), label="along"), _field((0.1, 0.0, 0.0), label="across")]

    equal = calculate_polarisation(sites, TIMES)
    weighted = calculate_polarisation(sites, TIMES, site_weights=(3.0, 1.0))

    np.testing.assert_allclose(equal.polarisation, equal.site_polarisations.mean(axis=0))
    np.testing.assert_allclose(
        weighted.polarisation, 0.75 + 0.25 * np.cos(GAMMA * 0.1 * TIMES), atol=1e-6
    )
    assert weighted.site_labels == ("along", "across")
    np.testing.assert_allclose(weighted.site_weights, (0.75, 0.25))


def test_the_crystal_rotation_turns_the_fields_into_the_laboratory_frame() -> None:
    fields = _samples(2000)
    angle = 0.7
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )
    options = {"polarisation_direction": (1.0, 0.0, 0.2), "detector_direction": (0.0, 1.0, 0.0)}

    rotated = calculate_polarisation(
        _distribution(fields), TIMES, crystal_rotation=rotation, **options
    )
    in_lab = calculate_polarisation(_distribution(fields @ rotation.T), TIMES, **options)

    np.testing.assert_allclose(rotated.polarisation, in_lab.polarisation, atol=1e-6)


def test_auto_nuclear_width_damps_each_tf_field_direction_to_1e_10() -> None:
    from mufinder.domain.constants import MUON_GAMMA_RAD_US_T

    host = Structure(
        label="H",
        lattice_vectors=[[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]],
        species=["H"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    tensors = calculate_nuclear_width_tensors(host, (0.3, 0.4, 0.2))
    # Pure applied fields along x and y in TF: exact secular Van Vleck width along each axis.
    for axis, spin in (((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)), ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0))):
        applied = tuple(0.1 * v for v in axis)
        result = calculate_tf_polarisation(
            _field(ZERO),
            TIMES,
            applied_field=applied,
            polarisation_direction=spin,
            sigma_nuclear="auto",
            nuclear_width_tensors=[tensors],
        )
        sigma_squared = tensors.tf_sigma_squared(axis)
        expected = np.cos(MUON_GAMMA_RAD_US_T * 0.1 * TIMES) * np.exp(
            -0.5 * sigma_squared * TIMES**2
        )
        np.testing.assert_allclose(result.polarisation, expected, rtol=0.0, atol=1e-10)
        assert result.parameters["sigma_nuclear"] == "auto"
        assert result.parameters["nuclear_model"] == "secular_tf"


def test_auto_tf_nuclear_width_damps_each_sample_even_within_one_magnitude_bin() -> None:
    # Total fields of one size in every direction share a |B| bin but not a nuclear width.
    host = Structure(
        label="H",
        lattice_vectors=[[3.4, 0.0, 0.0], [0.0, 4.5, 0.0], [0.0, 0.0, 5.5]],
        species=["H"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    # Midway between two protons 3.4 Å apart: σ²_TF runs from 0.0005 to 0.48 μs⁻².
    tensors = calculate_nuclear_width_tensors(host, (0.5, 0.0, 0.0))
    directions = fibonacci_sphere(4000)
    applied = np.array([0.0, 0.0, 0.02])
    internal = 0.1 * directions - applied[None, :]
    times = np.linspace(0.0, 4.0, 401)
    widths = tensors.tf_sigma_squared(directions)
    assert widths.max() > 100.0 * widths.min()

    result = calculate_tf_polarisation(
        _distribution(internal),
        times,
        applied_field=applied,
        polarisation_direction=(1.0, 0.0, 0.0),
        sigma_nuclear="auto",
        nuclear_width_tensors=[tensors],
    )

    # The kernel sample by sample, each with its own secular TF width along total field.
    along = directions[:, 0]
    oscillation = (
        (1.0 - along**2)[:, None]
        * np.cos(GAMMA * 0.1 * times)
        * np.exp(-0.5 * np.outer(widths, times**2))
    )
    direct = np.mean(along**2) + np.mean(oscillation, axis=0)
    np.testing.assert_allclose(result.polarisation, direct, atol=1e-4)
    # One mean width per bin would damp the trace differently.
    lumped = np.mean(along**2) + np.mean(1.0 - along**2) * np.cos(GAMMA * 0.1 * times) * np.exp(
        -0.5 * np.average(widths, weights=1.0 - along**2) * times**2
    )
    assert np.max(np.abs(lumped - direct)) > 1e-2
    assert result.parameters["width_levels"] > 1


def test_zf_and_lf_nuclear_convolution_reproduces_kubo_toyabe_and_decoupling() -> None:
    from mufinder.science.relaxation_functions import (
        static_gaussian_kubo_toyabe,
        static_gaussian_kubo_toyabe_lf,
    )

    cu = fcc_cu_host()
    tensors = calculate_nuclear_width_tensors(cu, (0.5, 0.5, 0.5))
    delta = float(np.sqrt(tensors.zf_polycrystal_sigma_squared))
    zero_site = _field(ZERO, position=(0.5, 0.5, 0.5))
    ref_zf = static_gaussian_kubo_toyabe(TIMES, delta)

    for poly in (True, False):
        zf = calculate_polarisation(
            zero_site,
            TIMES,
            polycrystalline=poly,
            sigma_nuclear="auto",
            nuclear_width_tensors=[tensors],
        )
        assert np.max(np.abs(zf.polarisation - ref_zf)) < 2e-3
        assert zf.parameters["nuclear_model"] == "convolution"

    for field_mT in (1.0, 3.0, 10.0):
        field_T = field_mT * 1e-3
        ref_lf = static_gaussian_kubo_toyabe_lf(TIMES, delta, field_T)
        for poly in (False, True):
            lf = calculate_lf_polarisation(
                zero_site,
                TIMES,
                applied_field=(0.0, 0.0, field_T),
                polycrystalline=poly,
                sphere_points=200,
                sigma_nuclear="auto",
                nuclear_width_tensors=[tensors],
            )
            assert np.max(np.abs(lf.polarisation - ref_lf)) < 2e-3


def test_non_cubic_single_crystal_zf_nuclear_convolution_reflects_anisotropic_covariance() -> None:
    from scipy.stats import norm
    from scipy.stats.qmc import Sobol
    from tests.support.magnetic_field_sites import cof2_host

    cof2 = cof2_host()
    tensors = calculate_nuclear_width_tensors(cof2, (0.5, 0.0, 0.0))
    cov = tensors.zf_covariance_us2()
    # CoF2 4c has distinct transverse widths along [100] and [001].
    sigma_x = float(tensors.zf_sigma_squared((1.0, 0.0, 0.0)))
    sigma_z = float(tensors.zf_sigma_squared((0.0, 0.0, 1.0)))
    assert abs(sigma_z - sigma_x) > 0.05

    # High-resolution reference directly from Σ_ZF, accumulated in chunks to bound memory.
    evals, evecs = np.linalg.eigh(cov)
    u_ref = np.clip(Sobol(d=3, scramble=True, seed=999).random_base2(16), 1e-12, 1.0 - 1e-12)
    z_ref = np.vstack((norm.ppf(u_ref), -norm.ppf(u_ref)))
    sqrt_cov = (evecs * np.sqrt(np.maximum(evals, 0.0))[None, :]) @ evecs.T
    omega_ref = z_ref @ sqrt_cov
    w_mag = np.linalg.norm(omega_ref, axis=1)
    times = np.linspace(0.0, 8.0, 401)
    chunk_size = 4096

    for axis in ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)):
        ax = np.asarray(axis, dtype=float)
        res = calculate_polarisation(
            _field(ZERO, position=(0.5, 0.0, 0.0)),
            times,
            polarisation_direction=axis,
            polycrystalline=False,
            sigma_nuclear="auto",
            nuclear_width_tensors=[tensors],
        )
        ref = np.zeros_like(times)
        for start in range(0, w_mag.size, chunk_size):
            stop = min(start + chunk_size, w_mag.size)
            c2 = ((omega_ref[start:stop] @ ax) / w_mag[start:stop]) ** 2
            ref += np.sum(
                c2[:, None] + (1.0 - c2)[:, None] * np.cos(np.outer(w_mag[start:stop], times)),
                axis=0,
            )
        ref /= float(w_mag.size)
        assert np.max(np.abs(res.polarisation - ref)) < 3e-3
        # Short-time curvature matches 1 - σ⊥²(p̂) t² to high accuracy.
        early = times[1:5]
        sigma_perp_sq = float(tensors.zf_sigma_squared(axis))
        np.testing.assert_allclose(res.polarisation[1:5], 1.0 - sigma_perp_sq * early**2, atol=2e-3)

    # Distinct axes give genuinely distinct single-crystal ZF traces.
    px = calculate_polarisation(
        _field(ZERO, position=(0.5, 0.0, 0.0)),
        times,
        polarisation_direction=(1.0, 0.0, 0.0),
        sigma_nuclear="auto",
        nuclear_width_tensors=[tensors],
    ).polarisation
    pz = calculate_polarisation(
        _field(ZERO, position=(0.5, 0.0, 0.0)),
        times,
        polarisation_direction=(0.0, 0.0, 1.0),
        sigma_nuclear="auto",
        nuclear_width_tensors=[tensors],
    ).polarisation
    assert float(np.max(np.abs(px - pz))) > 0.05


def test_spinless_host_and_nonzero_distributions_convolve_without_sobol_correlation() -> None:
    from scipy.stats.qmc import Sobol

    # 1. Spinless host (Ce has zero natural-abundance nuclear spin) is an exact no-op.
    ce = Structure(
        label="Ce",
        lattice_vectors=[[5.16, 0.0, 0.0], [0.0, 5.16, 0.0], [0.0, 0.0, 5.16]],
        species=["Ce"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    t_ce = calculate_nuclear_width_tensors(ce, (0.5, 0.5, 0.5))
    on = calculate_polarisation(
        _field((0.1, 0.0, 0.0)), TIMES, sigma_nuclear="auto", nuclear_width_tensors=[t_ce]
    )
    off = calculate_polarisation(_field((0.1, 0.0, 0.0)), TIMES)
    np.testing.assert_array_equal(on.polarisation, off.polarisation)

    # 2. Nonzero distributions across small (N=4), large 3D Sobol-ordered multi-q (N=32768),
    # and large odd (N=NUCLEAR_CONVOLUTION_SAMPLES + 1) sizes match the exact chunked analytic
    # isotropic-Gaussian convolution formula (verifying zero magnetic-nuclear Sobol correlation).
    cu = fcc_cu_host()
    t_cu = calculate_nuclear_width_tensors(cu, (0.5, 0.5, 0.5))
    delta = float(np.sqrt(t_cu.zf_polycrystal_sigma_squared))
    times = np.linspace(0.0, 10.0, 201)

    def exact_chunked_zf_poly_reference(magnetic_fields: np.ndarray) -> np.ndarray:
        # Exact ZF powder average of B_k + B_nuc for B_nuc ~ N(0, (Δ / γ_μ)^2 I_3):
        # 1/3 + 2/3 [cos(ω_k t) - (Δ t)^2 sinc(ω_k t / π)] exp(-Δ^2 t^2 / 2).
        w0 = np.linalg.norm(magnetic_fields, axis=1) * GAMMA
        acc = np.zeros_like(times)
        env = np.exp(-0.5 * (delta * times) ** 2)
        for start in range(0, w0.size, 4096):
            w = w0[start : start + 4096, None]
            wt = w * times[None, :]
            term = np.cos(wt) - (delta * times[None, :]) ** 2 * np.sinc(wt / np.pi)
            acc += np.sum(1.0 / 3.0 + (2.0 / 3.0) * term * env[None, :], axis=0)
        return acc / float(w0.size)

    # Small power-of-2 distribution (N = 4) with B_mag ~ B_nuc.
    small = np.array([[6e-4, 0.0, 0.0], [0.0, 7e-4, 0.0], [-5e-4, 2e-4, 1e-4], [1e-4, -6e-4, 3e-4]])
    res_small = calculate_polarisation(
        _distribution(small),
        times,
        polycrystalline=True,
        sigma_nuclear="auto",
        nuclear_width_tensors=[t_cu],
    )
    ref_small = exact_chunked_zf_poly_reference(small)
    assert float(np.max(np.abs(res_small.polarisation - ref_small))) < 2e-3

    # 3D Sobol-ordered multi-q magnetic distribution (N = 32768) with B_mag comparable to B_nuc:
    # unpermuted nuclear Sobol draws correlate strongly with sin(2π·phase_0) (~0.15 trace error).
    phases = Sobol(d=3, scramble=True, rng=7).random_base2(15)
    multi_q = np.column_stack(
        [
            6e-4 * np.cos(2.0 * np.pi * phases[:, 0]) + 3e-4 * np.sin(2.0 * np.pi * phases[:, 1]),
            8e-4 * np.sin(2.0 * np.pi * phases[:, 0]) + 2e-4 * np.cos(2.0 * np.pi * phases[:, 2]),
            5e-4 * np.cos(2.0 * np.pi * phases[:, 1]) + 4e-4 * np.sin(2.0 * np.pi * phases[:, 2]),
        ]
    )
    res_multi_q = calculate_polarisation(
        _distribution(multi_q),
        times,
        polycrystalline=True,
        sigma_nuclear="auto",
        nuclear_width_tensors=[t_cu],
    )
    ref_multi_q = exact_chunked_zf_poly_reference(multi_q)
    assert float(np.max(np.abs(res_multi_q.polarisation - ref_multi_q))) < 5e-3

    # Large odd distribution (N = NUCLEAR_CONVOLUTION_SAMPLES + 1).
    odd_count = NUCLEAR_CONVOLUTION_SAMPLES + 1
    odd_fields = multi_q[:odd_count]
    res_odd = calculate_polarisation(
        _distribution(odd_fields),
        times,
        polycrystalline=True,
        sigma_nuclear="auto",
        nuclear_width_tensors=[t_cu],
    )
    ref_odd = exact_chunked_zf_poly_reference(odd_fields)
    assert np.all(np.isfinite(res_odd.polarisation))
    assert float(np.max(np.abs(res_odd.polarisation - ref_odd))) < 1.5e-2


def test_isotropic_cu_nuclear_convolution_is_invariant_to_cache_warm_order() -> None:
    # Principal symmetric square root Σ^{1/2} keeps isotropic cubic hosts independent of
    # arbitrary eigenvector orientation caused by roundoff after symmetry rotation.
    cu = fcc_cu_host()
    equivalents = [(0.5, 0.5, 0.5), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5)]
    times = np.linspace(0.0, 10.0, 201)
    traces = []
    try:
        for seed_pos in equivalents:
            clear_nuclear_width_tensors_cache()
            cached_nuclear_width_tensors(cu, [seed_pos])
            target_tensor = cached_nuclear_width_tensors(cu, [(0.5, 0.5, 0.5)])[0]
            trace = calculate_polarisation(
                _field(ZERO, position=(0.5, 0.5, 0.5)),
                times,
                polycrystalline=False,
                polarisation_direction=(0.0, 0.0, 1.0),
                sigma_nuclear="auto",
                nuclear_width_tensors=[target_tensor],
            ).polarisation
            traces.append(trace)
    finally:
        clear_nuclear_width_tensors_cache()

    for other in traces[1:]:
        assert float(np.max(np.abs(other - traces[0]))) < 1e-13


# --- Powder averages -----------------------------------------------------------------


def test_zero_field_powder_is_one_third_plus_two_thirds_per_sample() -> None:
    fields = _samples(5000)
    magnitudes = np.linalg.norm(fields, axis=1)

    powder = calculate_polarisation(
        _distribution(fields), TIMES, polycrystalline=True, lambda_z=0.2, sigma_nuclear=0.1
    )
    crossed = calculate_polarisation(
        _distribution(fields),
        TIMES,
        polycrystalline=True,
        polarisation_direction=(1.0, 0.0, 0.0),
        detector_direction=(0.0, 1.0, 0.0),
    )

    oscillation = np.mean(np.cos(np.outer(GAMMA * magnitudes, TIMES)), axis=0)
    expected = np.exp(-0.2 * TIMES) / 3.0 + 2.0 / 3.0 * oscillation * np.exp(-0.005 * TIMES**2)
    np.testing.assert_allclose(powder.polarisation, expected, atol=1e-5)
    # With the detector across the spin a powder shows nothing: the sine term averages away.
    np.testing.assert_allclose(crossed.polarisation, 0.0, atol=1e-6)
    assert powder.polycrystalline


def test_longitudinal_field_powder_tends_to_zero_field_and_to_full_decoupling() -> None:
    fields = _samples(2000)
    zero_field = calculate_polarisation(_distribution(fields), TIMES, polycrystalline=True)

    weak = calculate_lf_polarisation(
        _distribution(fields), TIMES, applied_field=(0.0, 0.0, 1e-7), polycrystalline=True
    )
    strong = calculate_lf_polarisation(
        _distribution(fields),
        TIMES,
        applied_field=(0.0, 0.0, 100.0),
        polycrystalline=True,
        lambda_z=0.2,
    )

    np.testing.assert_allclose(weak.polarisation, zero_field.polarisation, atol=2e-3)
    np.testing.assert_allclose(strong.polarisation, np.exp(-0.2 * TIMES), atol=1e-3)
    assert strong.label == "P_z"
    assert strong.polarisation_direction == pytest.approx((0.0, 0.0, 1.0))
    assert strong.applied_field_T == (0.0, 0.0, 100.0)


def test_transverse_field_powder_precesses_at_the_applied_field() -> None:
    weak_internal = _samples(500) * 1e-6

    result = calculate_tf_polarisation(
        _distribution(weak_internal), TIMES, applied_field=(0.0, 0.0, 0.02), polycrystalline=True
    )

    np.testing.assert_allclose(result.polarisation, np.cos(GAMMA * 0.02 * TIMES), atol=1e-4)
    assert result.label == "P_x"
    assert result.polarisation_direction == pytest.approx((1.0, 0.0, 0.0))
    assert result.detector_direction == result.polarisation_direction


def test_the_applied_field_in_a_result_equals_one_passed_with_a_zero_field_result() -> None:
    fields = _samples(1000)
    applied = (0.0, 0.0, 0.05)

    carried = calculate_lf_polarisation(
        _distribution(fields + np.asarray(applied), applied=applied),
        TIMES,
        polycrystalline=True,
        sphere_points=100,
    )
    added = calculate_lf_polarisation(
        _distribution(fields), TIMES, applied_field=applied, polycrystalline=True, sphere_points=100
    )

    np.testing.assert_allclose(carried.polarisation, added.polarisation, atol=1e-6)


def test_a_transverse_spin_may_be_chosen_across_the_field() -> None:
    result = calculate_tf_polarisation(
        _field((0.1, 0.0, 0.0), applied=(0.1, 0.0, 0.0)),
        TIMES,
        polarisation_direction=(0.0, 0.0, 2.0),
    )

    np.testing.assert_allclose(result.polarisation, np.cos(GAMMA * 0.1 * TIMES), atol=1e-6)
    assert result.polarisation_direction == (0.0, 0.0, 1.0)


def test_fibonacci_sphere_points_are_unit_vectors_averaging_to_zero() -> None:
    points = fibonacci_sphere(600)

    np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1.0)
    np.testing.assert_allclose(points.mean(axis=0), 0.0, atol=1e-3)
    np.testing.assert_allclose(points.T @ points / 600, np.eye(3) / 3.0, atol=1e-3)
    with pytest.raises(PolarisationError, match="sphere_points"):
        fibonacci_sphere(0)


# --- Validation ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"applied_field": (0.0, 0.0, 0.1)}, "already include an applied field"),
        ({"lambda_z": -1.0}, "lambda_z"),
        ({"sigma_nuclear": -1.0}, "sigma_nuclear"),
        ({"sigma_nuclear": "zf"}, "sigma_nuclear"),
        ({"sigma_nuclear": "auto"}, "nuclear_width_tensors"),
        ({"polarisation_direction": ZERO}, "non-zero"),
        ({"detector_direction": (1.0, 0.0)}, "three finite"),
        ({"crystal_rotation": np.diag((1.0, 1.0, -1.0))}, "rotation"),
        ({"crystal_rotation": np.ones((3, 3))}, "rotation"),
        ({"site_weights": (1.0, 2.0)}, "one weight per"),
        ({"site_weights": (-1.0,)}, "non-negative"),
        ({"magnitude_bins": 0}, "magnitude_bins"),
        ({"sphere_points": 0}, "sphere_points"),
    ],
)
def test_bad_options_are_refused(options: dict, message: str) -> None:
    with pytest.raises(PolarisationError, match=message):
        calculate_polarisation(_field((0.1, 0.0, 0.1), applied=(0.0, 0.0, 0.1)), TIMES, **options)


def test_bad_inputs_are_refused() -> None:
    with pytest.raises(PolarisationError, match="no field results"):
        calculate_polarisation([], TIMES)
    with pytest.raises(PolarisationError, match="expected magnetic-field results"):
        calculate_polarisation([{"total_T": [0, 0, 1]}], TIMES)
    with pytest.raises(PolarisationError, match="times_us"):
        calculate_polarisation(_field((0.0, 0.0, 0.1)), np.zeros((2, 2)))
    with pytest.raises(PolarisationError, match="no field samples"):
        calculate_polarisation(_distribution(np.zeros((0, 3))), TIMES)
    with pytest.raises(PolarisationError, match="different applied fields"):
        calculate_polarisation(
            [_field((0.0, 0.0, 0.1), applied=(0.0, 0.0, 0.1)), _field((0.0, 0.0, 0.1))], TIMES
        )
    with pytest.raises(PolarisationError, match="three finite"):
        calculate_polarisation(_field((0.0, 0.0, 0.1)), TIMES, applied_field=(0.0, 0.1))
    with pytest.raises(PolarisationError, match="needs an applied field"):
        calculate_lf_polarisation(_field((0.0, 0.0, 0.1)), TIMES)
    with pytest.raises(PolarisationError, match="P_z sets detector_direction"):
        calculate_lf_polarisation(
            _field((0.0, 0.0, 0.1), applied=(0.0, 0.0, 0.1)),
            TIMES,
            detector_direction=(1.0, 0.0, 0.0),
        )
    with pytest.raises(PolarisationError, match="P_x sets label"):
        calculate_tf_polarisation(
            _field((0.0, 0.0, 0.1), applied=(0.0, 0.0, 0.1)), TIMES, label="P"
        )
    with pytest.raises(PolarisationError, match="perpendicular"):
        calculate_tf_polarisation(
            _field((0.0, 0.0, 0.1)),
            TIMES,
            applied_field=(0.0, 0.0, 0.1),
            polarisation_direction=(0.0, 1.0, 1.0),
        )


def test_a_distribution_saved_without_its_applied_field_counts_as_zero_field() -> None:
    result = calculate_polarisation(
        _distribution([(0.1, 0.0, 0.0)]), TIMES, applied_field=(0.0, 0.0, 0.0)
    )

    np.testing.assert_allclose(result.polarisation, np.cos(GAMMA * 0.1 * TIMES), atol=1e-6)


# --- Persistence ---------------------------------------------------------------------


def test_a_result_round_trips_through_json() -> None:
    result = calculate_polarisation(
        [_field((0.0, 0.05, 0.1), label="I"), _distribution(_samples(100), label="II")],
        TIMES,
        site_weights=(1.0, 3.0),
        lambda_z=0.1,
    )

    restored = PolarisationResult.from_json(json.loads(json.dumps(result.to_json())))

    np.testing.assert_allclose(restored.polarisation, result.polarisation)
    np.testing.assert_allclose(restored.site_polarisations, result.site_polarisations)
    np.testing.assert_allclose(restored.site_weights, result.site_weights)
    assert restored.site_labels == ("I", "II")
    assert restored.parameters == result.parameters
    assert restored.polarisation_direction == result.polarisation_direction
    with pytest.raises(PolarisationError, match="malformed"):
        PolarisationResult.from_json({"times_us": [0.0]})


# --- Spectra -------------------------------------------------------------------------


def test_the_spectrum_integrates_to_the_oscillating_fraction() -> None:
    trace = 1.0 / 3.0 + 2.0 / 3.0 * np.cos(2.0 * np.pi * 5.0 * TIMES) * np.exp(-0.05 * TIMES)

    spectrum = calculate_spectrum(TIMES, trace, apodisation_sigma_us=4.0, padding_factor=4)
    raw = calculate_spectrum(TIMES, trace, subtract_baseline=False, apodisation_lambda_us=3.0)

    step = spectrum.frequencies_MHz[1] - spectrum.frequencies_MHz[0]
    baseline = np.mean(trace[-101:])
    assert np.sum(spectrum.amplitudes) * step == pytest.approx(trace[0] - baseline)
    assert spectrum.frequencies_MHz[np.argmax(spectrum.amplitudes)] == pytest.approx(5.0, abs=0.03)
    assert spectrum.frequencies_MHz.size == 4 * 1001 // 2 + 1
    np.testing.assert_allclose(
        spectrum.fields_T * GAMMA / (2.0 * np.pi), spectrum.frequencies_MHz, rtol=1e-8
    )
    # Without the baseline subtracted the constant third shows as a line at zero frequency.
    assert np.argmax(raw.amplitudes) == 0
    assert np.iscomplexobj(raw.spectrum)


def test_a_flat_trace_has_an_empty_spectrum() -> None:
    spectrum = calculate_spectrum(TIMES, np.ones_like(TIMES))

    np.testing.assert_array_equal(spectrum.amplitudes, 0.0)


@pytest.mark.parametrize(
    ("times", "values", "options", "message"),
    [
        (TIMES, TIMES[:-1], {}, "same length"),
        (TIMES**2, TIMES, {}, "uniform"),
        (TIMES[::-1], TIMES, {}, "uniform"),
        (TIMES, np.where(TIMES > 5.0, np.nan, TIMES), {}, "finite"),
        (TIMES, TIMES, {"padding_factor": 0}, "padding_factor"),
        (TIMES, TIMES, {"padding_factor": 1.5}, "padding_factor"),
        (TIMES, TIMES, {"apodisation_sigma_us": 0.0}, "apodisation_sigma_us"),
        (TIMES, TIMES, {"apodisation_lambda_us": -1.0}, "apodisation_lambda_us"),
    ],
)
def test_bad_spectrum_inputs_are_refused(times, values, options: dict, message: str) -> None:
    with pytest.raises(PolarisationError, match=message):
        calculate_spectrum(times, values, **options)


# --- MnSi, the incommensurate-helix worked example (tests/support/mnsi.py) ------------


def test_worked_example_mnsi_spectrum_has_its_two_edges_at_90_and_207_mT(real_muesr) -> None:
    sites = calculate_incommensurate_field_distributions(
        mnsi_structure(), mnsi_helix(), [MNSI_MUON], options=mnsi_options()
    )
    times = np.linspace(0.0, 16.0, 4001)

    result = calculate_polarisation(sites, times, polycrystalline=True)
    spectrum = calculate_spectrum(
        times, result.polarisation, apodisation_sigma_us=6.0, padding_factor=4
    )

    fields_mT = spectrum.fields_T * 1e3
    amplitudes = spectrum.amplitudes
    step = spectrum.frequencies_MHz[1] - spectrum.frequencies_MHz[0]
    assert np.sum(amplitudes) * step == pytest.approx(
        result.polarisation[0] - np.mean(result.polarisation[-401:]), rel=1e-9
    )
    # The strongest peak is the lower edge at 90 mT, with site I's line at 88 mT beside it.
    assert fields_mT[np.argmax(amplitudes)] == pytest.approx(89.0, abs=2.0)
    # The upper edge, at 207 mT, is the second horn.
    upper = (fields_mT > 150.0) & (fields_mT < 250.0)
    assert fields_mT[upper][np.argmax(amplitudes[upper])] == pytest.approx(206.6, abs=2.0)
    # Outside the two edges only the window's wings remain.
    outside = (fields_mT < 70.0) | (fields_mT > 230.0)
    assert np.max(amplitudes[outside]) < 0.02 * np.max(amplitudes)


def test_public_polarisation_api_weights_grouped_results_and_preserves_distinct_frequencies() -> (
    None
):
    from mufinder.science.magnetic_fields import (
        MagneticFieldOptions,
        MagneticFieldResult,
        calculate_commensurate_fields,
        group_commensurate_field_results,
    )
    from mufinder.science.polarisation_simulation import PolarisationSettings, simulate_polarisation
    from tests.support.magnetic_field_sites import cof2_antiferromagnet, cof2_host

    # 1. Two distinct frequencies within 0.25 mT (0.2000 T and 0.2002 T) beat over 0-10 us:
    #    ZF powder must expand members rather than collapsing to one representative trace.
    zero = (0.0, 0.0, 0.0)
    r1 = MagneticFieldResult("s equiv 1", (0.1, 0.0, 0.0), (0.0, 0.0, 0.2000), zero, zero, zero)
    r2 = MagneticFieldResult("s equiv 2", (0.2, 0.0, 0.0), (0.0, 0.0, 0.2002), zero, zero, zero)
    (grouped_pair,) = group_commensurate_field_results([r1, r2])
    times_long = np.linspace(0.0, 10.0, 1001)
    p_grp = calculate_polarisation([grouped_pair], times_long, polycrystalline=True)
    p_raw = calculate_polarisation([r1, r2], times_long, polycrystalline=True)
    np.testing.assert_allclose(p_grp.polarisation, p_raw.polarisation, atol=1e-14)

    # 2. Public API automatically weights grouped orbits (4:2) without explicit site_weights.
    g_x4 = MagneticFieldResult(
        "oct group 1", (0.5, 0.0, 0.0), (0.0, 0.0, -0.2), zero, zero, zero, multiplicity=4
    )
    g_x2 = MagneticFieldResult(
        "oct group 2", (0.0, 0.0, 0.5), (0.0, 0.0, 2.6), zero, zero, zero, multiplicity=2
    )
    times = np.linspace(0.0, 1.0, 201)
    p_weighted = calculate_polarisation([g_x4, g_x2], times, polycrystalline=True)
    p_explicit = calculate_polarisation(
        [g_x4, g_x2], times, polycrystalline=True, site_weights=[4.0, 2.0]
    )
    np.testing.assert_allclose(p_weighted.site_weights, [4.0 / 6.0, 2.0 / 6.0])
    np.testing.assert_allclose(p_weighted.polarisation, p_explicit.polarisation, atol=1e-15)

    # 3. Single-crystal TF on grouped CoF2 (4c, +/-Bz members) via calculate_tf_polarisation and
    #    simulate_polarisation preserves both opposite-vector precession frequencies.
    cof2 = cof2_host()
    model = cof2_antiferromagnet()
    cof2_grp = calculate_commensurate_fields(
        cof2, model, [(0.5, 0.0, 0.0)], options=MagneticFieldOptions(radius=25.0)
    )
    cof2_raw = calculate_commensurate_fields(
        cof2,
        model,
        [(0.5, 0.0, 0.0)],
        options=MagneticFieldOptions(radius=25.0, group_equivalent_sites=False),
    )
    tf_grp = calculate_tf_polarisation(
        cof2_grp, times, applied_field=(0.0, 0.0, 0.1), polycrystalline=False
    )
    tf_raw = calculate_tf_polarisation(
        cof2_raw, times, applied_field=(0.0, 0.0, 0.1), polycrystalline=False
    )
    np.testing.assert_allclose(tf_grp.polarisation, tf_raw.polarisation, atol=1e-14)

    sim_settings = PolarisationSettings(
        geometry="transverse",
        polycrystalline=False,
        applied_field_mT=100.0,
        include_nuclear_fields=False,
        end_time_us=1.0,
    )
    sim_grp = simulate_polarisation(sim_settings, cof2_grp, lattice_vectors=cof2.lattice_vectors)
    sim_raw = simulate_polarisation(sim_settings, cof2_raw, lattice_vectors=cof2.lattice_vectors)
    np.testing.assert_allclose(sim_grp.static.polarisation, sim_raw.static.polarisation, atol=1e-14)


def test_grouped_distributions_zf_powder_beating_and_member_expansion_and_auto_sigma() -> None:
    from mufinder.science.magnetic_fields import (
        FieldHarmonicDecomposition,
        MagneticFieldDistributionResult,
        MagneticFieldOptions,
        calculate_commensurate_fields,
        distribution_fields_from_json,
        group_incommensurate_field_distributions,
    )
    from mufinder.science.nuclear_relaxation import calculate_nuclear_width_tensors
    from mufinder.science.polarisation import PolarisationError, expand_grouped_field_results
    from tests.support.magnetic_field_sites import cof2_antiferromagnet, cof2_host

    # 1. Two constant-magnitude distributions at 0.2000 T and 0.2002 T grouped within 0.25 mT
    #    beat over 0-10 us in ZF powder and must expand rather than collapsing to one trace.
    f1 = np.tile(np.asarray([[0.0, 0.0, 0.2000]]), (8, 1))
    f2 = np.tile(np.asarray([[0.0, 0.0, 0.2002]]), (8, 1))
    d1 = MagneticFieldDistributionResult(
        "d1", (0.1, 0.0, 0.0), f1, np.asarray([0.2000]), np.asarray([8.0])
    )
    d2 = MagneticFieldDistributionResult(
        "d2", (0.2, 0.0, 0.0), f2, np.asarray([0.2002]), np.asarray([8.0])
    )
    (d_grp,) = group_incommensurate_field_distributions([d1, d2])
    times_long = np.linspace(0.0, 10.0, 1001)
    p_grp = calculate_polarisation([d_grp], times_long, polycrystalline=True).polarisation
    p_raw = calculate_polarisation([d1, d2], times_long, polycrystalline=True).polarisation
    np.testing.assert_allclose(p_grp, p_raw, atol=1e-14)

    # 2. Regrouped x3 + x1 distributions preserve 3:1 weights in vector-sensitive Polarisation.
    d3 = MagneticFieldDistributionResult(
        "d3", (0.1, 0.0, 0.0), f1, np.asarray([0.2000]), np.asarray([8.0]), multiplicity=3
    )
    d1_neg = MagneticFieldDistributionResult(
        "d1_neg", (0.2, 0.0, 0.0), -f1, np.asarray([0.2000]), np.asarray([8.0]), multiplicity=1
    )
    (regrouped,) = group_incommensurate_field_distributions([d3, d1_neg])
    times = np.linspace(0.0, 1.0, 201)
    tf_regrouped = calculate_tf_polarisation(
        [regrouped], times, applied_field=(0.0, 0.0, 0.1), polycrystalline=False
    )
    tf_explicit = calculate_tf_polarisation(
        [d3, d1_neg],
        times,
        applied_field=(0.0, 0.0, 0.1),
        polycrystalline=False,
        site_weights=[3.0, 1.0],
    )
    np.testing.assert_allclose(tf_regrouped.polarisation, tf_explicit.polarisation, atol=1e-14)

    # 3. Expanding a cross-calculation member replaces parent sampling keys (no stale grid key)
    #    and rebuilds the member's histogram from its own reconstructed fields.
    params_grid = {
        "phase_sampling": "grid",
        "resolved_phase_sampling": "grid",
        "phase_sampling_seed": 1,
        "phase_sample_count": 64,
        "phase_basis_rlu": [[0.11, 0.0, 0.0]],
        "component_phase_coefficients": [[1.0]],
        "listed_phase_q_rlu": [],
    }
    params_sobol = {
        "phase_sampling": "sobol",
        "phase_sampling_seed": 7,
        "phase_sample_count": 64,
        "phase_basis_rlu": [[0.11, 0.0, 0.0]],
        "component_phase_coefficients": [[1.0]],
        "listed_phase_q_rlu": [],
    }
    h_grid = FieldHarmonicDecomposition(
        offset_T=(0.0, 0.0, 0.0),
        continuous_cos_T=np.asarray([[0.2, 0.0, 0.0]]),
        continuous_sin_T=np.asarray([[0.0, 0.2, 0.0]]),
        listed_cos_T=np.zeros((0, 3)),
        listed_sin_T=np.zeros((0, 3)),
    )
    h_sobol = FieldHarmonicDecomposition(
        offset_T=(0.0, 0.0, 0.0),
        continuous_cos_T=np.asarray([[0.0, 0.2001, 0.0]]),
        continuous_sin_T=np.asarray([[-0.2001, 0.0, 0.0]]),
        listed_cos_T=np.zeros((0, 3)),
        listed_sin_T=np.zeros((0, 3)),
    )
    fg = distribution_fields_from_json(
        {"fields_T_harmonics": h_grid.to_json(), "calculation_parameters": params_grid}
    )
    fs = distribution_fields_from_json(
        {"fields_T_harmonics": h_sobol.to_json(), "calculation_parameters": params_sobol}
    )
    dg = MagneticFieldDistributionResult(
        "g",
        (0.1, 0.0, 0.0),
        fg,
        np.asarray([0.2]),
        np.asarray([64.0]),
        params_grid,
        fields_T_harmonics=h_grid,
    )
    ds = MagneticFieldDistributionResult(
        "s",
        (0.2, 0.0, 0.0),
        fs,
        np.asarray([0.2001]),
        np.asarray([64.0]),
        params_sobol,
        fields_T_harmonics=h_sobol,
    )
    (cross_grp,) = group_incommensurate_field_distributions([dg, ds])
    expanded, _weights, _tensors = expand_grouped_field_results([cross_grp], polycrystalline=False)
    assert len(expanded) == 2
    sobol_expanded = next(item for item in expanded if item.site_label == "s")
    assert "resolved_phase_sampling" not in sobol_expanded.calculation_parameters
    assert sobol_expanded.calculation_parameters["phase_sampling"] == "sobol"
    assert sobol_expanded.histogram_centres_T[0] == pytest.approx(0.2001, abs=1e-6)

    # 4. Public API refuses to broadcast a single nuclear width tensor across distinct orbit members.
    cof2 = cof2_host()
    cof2_grp = calculate_commensurate_fields(
        cof2, cof2_antiferromagnet(), [(0.5, 0.0, 0.0)], options=MagneticFieldOptions(radius=20.0)
    )
    single_tensor = calculate_nuclear_width_tensors(cof2, cof2_grp[0].muon_position)
    with pytest.raises(PolarisationError, match="one nuclear width tensor per symmetry-equivalent"):
        calculate_polarisation(
            cof2_grp,
            times,
            sigma_nuclear="auto",
            nuclear_width_tensors=[single_tensor],
        )


def test_stored_applied_field_and_strip_applied_field_handle_commensurate_and_distributions() -> (
    None
):
    from mufinder.science.magnetic_fields import (
        DistributionConvergenceCheck,
        FieldHarmonicDecomposition,
        FieldTermStatistics,
        MagneticFieldDistributionMember,
        MagneticFieldGroupMember,
        MagneticFieldResult,
        distribution_member_fields,
    )
    from mufinder.science.polarisation import (
        stored_applied_field_T,
        stored_applied_magnitudes_T,
        strip_applied_field,
    )

    member = MagneticFieldGroupMember(
        site_label="s1",
        muon_position=(0.1, 0.0, 0.0),
        dipolar=(0.0, 0.0, 0.15),
        lorentz=ZERO,
        contact=ZERO,
        demag=ZERO,
        applied=(0.0, 0.0, 0.05),
    )
    member_zero = MagneticFieldGroupMember(
        site_label="s2",
        muon_position=(0.2, 0.0, 0.0),
        dipolar=(0.0, 0.0, 0.2),
        lorentz=ZERO,
        contact=ZERO,
        demag=ZERO,
        applied=ZERO,
    )
    comm = MagneticFieldResult(
        site_label="s1",
        muon_position=(0.1, 0.0, 0.0),
        dipolar=(0.0, 0.0, 0.15),
        lorentz=ZERO,
        contact=ZERO,
        demag=ZERO,
        applied=(0.0, 0.0, 0.05),
        multiplicity=2,
        members=(member, member_zero),
    )
    assert stored_applied_field_T(comm) == (0.0, 0.0, 0.05)
    assert stored_applied_field_T(comm.to_json()) == (0.0, 0.0, 0.05)
    assert stored_applied_field_T({}) == ZERO
    # stored_applied_magnitudes_T inspects grouped members, including omitted zero applied_T in JSON.
    assert stored_applied_magnitudes_T(comm) == pytest.approx((0.05, 0.05, 0.0))
    assert stored_applied_magnitudes_T(comm.to_json()) == pytest.approx((0.05, 0.05, 0.0))

    stripped_comm = strip_applied_field(comm)
    assert stored_applied_field_T(stripped_comm) == ZERO
    assert stripped_comm.total == pytest.approx((0.0, 0.0, 0.15))
    assert stripped_comm.members[0].total == pytest.approx((0.0, 0.0, 0.15))
    assert strip_applied_field(stripped_comm) is stripped_comm

    harmonics = FieldHarmonicDecomposition(
        offset_T=(0.0, 0.0, 0.05),
        continuous_cos_T=np.asarray([[0.1, 0.0, 0.0]]),
        continuous_sin_T=np.asarray([[0.0, 0.1, 0.0]]),
        listed_cos_T=np.zeros((0, 3)),
        listed_sin_T=np.zeros((0, 3)),
    )
    params = {
        "phase_sampling": "grid",
        "phase_sampling_seed": 1,
        "phase_sample_count": 8,
        "phase_basis_rlu": [[0.11, 0.0, 0.0]],
        "component_phase_coefficients": [[1.0]],
        "listed_phase_q_rlu": [],
    }
    applied_stat = FieldTermStatistics((0.0, 0.0, 0.05), 0.05)
    dipolar_stat = FieldTermStatistics(ZERO, 0.1)
    # Distribution consisting solely of applied_T: stripping must zero total_rms_T and histogram.
    pure_applied_fields = np.tile(np.asarray([[0.0, 0.0, 0.05]]), (8, 1))
    dist_member = MagneticFieldDistributionMember(
        site_label="d1",
        muon_position=(0.1, 0.0, 0.0),
        mean_T=(0.0, 0.0, 0.05),
        std_T=(0.07, 0.07, 0.0),
        total_rms_T=float(np.hypot(0.1, 0.05)),
        terms={"dipolar": dipolar_stat, "applied": applied_stat},
        fields_T_harmonics=harmonics,
        calculation_parameters=params,
    )
    dist = MagneticFieldDistributionResult(
        site_label="d1",
        muon_position=(0.1, 0.0, 0.0),
        fields_T=pure_applied_fields,
        histogram_centres_T=np.asarray([0.05]),
        histogram_counts=np.asarray([8.0]),
        calculation_parameters=params,
        convergence=(
            DistributionConvergenceCheck(
                setting="phase_sample_count",
                label="Phase samples",
                converged=True,
                metric=0.001,
                message="Converged",
            ),
        ),
        terms={"applied": applied_stat},
        total_rms_T=0.05,
        applied_T=(0.0, 0.0, 0.05),
        fields_T_harmonics=harmonics,
        members=(dist_member,),
    )
    assert stored_applied_field_T(dist) == (0.0, 0.0, 0.05)
    stripped_dist = strip_applied_field(dist)
    assert stored_applied_field_T(stripped_dist) == ZERO
    assert stripped_dist.convergence == ()
    np.testing.assert_allclose(stripped_dist.fields_T, 0.0, atol=1e-15)
    assert stripped_dist.total_rms_T == pytest.approx(0.0, abs=1e-15)
    assert np.max(stripped_dist.histogram_centres_T) == pytest.approx(0.0, abs=1e-9)
    assert "applied" not in stripped_dist.terms
    assert stripped_dist.fields_T_harmonics is not None
    assert stripped_dist.fields_T_harmonics.offset_T == pytest.approx(ZERO)
    stripped_member = stripped_dist.members[0]
    assert stripped_member.mean_T == pytest.approx(ZERO, abs=1e-15)
    assert stripped_member.total_rms_T == pytest.approx(0.1, abs=1e-12)
    assert "applied" not in stripped_member.terms
    member_fields = distribution_member_fields(stripped_dist, stripped_member)
    assert member_fields is not None
    np.testing.assert_allclose(np.mean(member_fields, axis=0), ZERO, atol=1e-12)


def test_grouped_result_with_conflicting_or_nonzero_member_applied_fields_is_refused() -> None:
    from mufinder.science.magnetic_fields import MagneticFieldGroupMember, MagneticFieldResult
    from mufinder.science.polarisation import expand_grouped_field_results

    times = np.linspace(0.0, 1.0, 51)
    m_with_field = MagneticFieldGroupMember(
        "m1", (0.1, 0.0, 0.0), (0.0, 0.0, 0.1), ZERO, ZERO, ZERO, applied=(0.0, 0.0, 0.05)
    )
    m_other_field = MagneticFieldGroupMember(
        "m2", (0.2, 0.0, 0.0), (0.0, 0.0, 0.1), ZERO, ZERO, ZERO, applied=(0.0, 0.0, 0.02)
    )
    m_zero_field = MagneticFieldGroupMember(
        "m3", (0.3, 0.0, 0.0), (0.0, 0.0, 0.1), ZERO, ZERO, ZERO, applied=ZERO
    )

    mixed_members = MagneticFieldResult(
        "mixed",
        (0.1, 0.0, 0.0),
        (0.0, 0.0, 0.1),
        ZERO,
        ZERO,
        ZERO,
        applied=(0.0, 0.0, 0.05),
        multiplicity=2,
        members=(m_with_field, m_other_field),
    )
    for polycrystalline in (False, True):
        with pytest.raises(PolarisationError, match="different applied fields"):
            calculate_polarisation([mixed_members], times, polycrystalline=polycrystalline)
        with pytest.raises(PolarisationError, match="different applied fields"):
            expand_grouped_field_results([mixed_members], polycrystalline=polycrystalline)

    hidden_member_applied = MagneticFieldResult(
        "hidden",
        (0.1, 0.0, 0.0),
        (0.0, 0.0, 0.1),
        ZERO,
        ZERO,
        ZERO,
        applied=ZERO,
        multiplicity=2,
        members=(m_zero_field, m_with_field),
    )
    with pytest.raises(PolarisationError, match="already include an applied field"):
        calculate_polarisation([hidden_member_applied], times, applied_field=(0.0, 0.0, 0.05))
    with pytest.raises(PolarisationError, match="already include an applied field"):
        expand_grouped_field_results([hidden_member_applied], applied_field=(0.0, 0.0, 0.05))


def test_time_chunked_trace_evaluation_is_exact_and_low_memory_at_65536_points(
    monkeypatch,
) -> None:
    import tracemalloc

    from mufinder.domain.constants import MUON_GAMMA_RAD_US_T
    from mufinder.science import polarisation as pol_mod
    from mufinder.science.polarisation import _polarisation

    field_t = 0.25
    sigma = 0.4
    lambda_z = 0.15
    times = np.linspace(0.0, 10.0, 65_536)
    site = _field((0.0, 0.0, field_t))

    tracemalloc.start()
    try:
        result = _polarisation(
            [site],
            times,
            polycrystalline=True,
            lambda_z=lambda_z,
            sigma_nuclear=sigma,
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    expected = (1.0 / 3.0) * np.exp(-lambda_z * times) + (2.0 / 3.0) * np.exp(
        -0.5 * (sigma * times) ** 2
    ) * np.cos(MUON_GAMMA_RAD_US_T * field_t * times)
    np.testing.assert_allclose(result.polarisation, expected, atol=1e-10)
    # Time-chunked evaluation avoids allocating a full (65536, 512) complex table (512 MiB).
    assert peak_bytes < 120 * 1024 * 1024

    # Verify exact (< 1e-14) numerical equivalence between chunked and unchunked time evaluation.
    short_times = np.linspace(0.0, 4.0, 3000)
    chunked = _polarisation(
        [site], short_times, polycrystalline=True, lambda_z=lambda_z, sigma_nuclear=sigma
    )
    monkeypatch.setattr(pol_mod, "_TIME_CHUNK", 5000)
    unchunked = _polarisation(
        [site], short_times, polycrystalline=True, lambda_z=lambda_z, sigma_nuclear=sigma
    )
    np.testing.assert_allclose(chunked.polarisation, unchunked.polarisation, atol=1e-14, rtol=0.0)


def test_single_site_static_run_cancels_promptly_during_trace_evaluation() -> None:
    from mufinder.science.polarisation import PolarisationCancelledError, _polarisation

    times = np.linspace(0.0, 10.0, 65_536)
    site = _field((0.0, 0.0, 0.25))
    calls = 0

    def stop_mid_trace() -> bool:
        nonlocal calls
        calls += 1
        # Allow entry, site-build, and histogram entry checks, then trip inside time-chunk loops.
        return calls >= 6

    with pytest.raises(PolarisationCancelledError):
        _polarisation([site], times, polycrystalline=True, should_stop=stop_mid_trace)
    assert calls == 6
