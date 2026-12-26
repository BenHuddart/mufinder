"""Muon-spin polarisation functions and spectra from local-field results.

A muon spin that starts along ``p̂`` in a static local field ``B``, with
``n̂ = B/|B|`` and ``ω = γ_μ|B|``, precesses about ``n̂`` (``dS/dt = γ_μ S × B``).
Measured along a detector axis ``d̂`` its polarisation is

    P_d(t) = (d̂·n̂)(p̂·n̂) e^{−λ_z t}
           + {[d̂·p̂ − (d̂·n̂)(p̂·n̂)] cos ωt + d̂·(p̂ × n̂) sin ωt} e^{−σ² t²/2}.

With ``d̂ = p̂`` this is the familiar ``cos²θ e^{−λt} + sin²θ e^{−σ²t²/2} cos ωt``
(Dalmas de Réotier et al., Phys. Rev. B 93, 144419 (2016), Eq. 14). ``λ_z`` is a
phenomenological longitudinal rate and ``σ`` is a Gaussian transverse damping
width—either phenomenological or, in transverse-field ``"auto"`` mode, the
secular Van Vleck nuclear width ``σ_TF(b̂)`` from
:class:`~mufinder.science.nuclear_relaxation.NuclearWidthTensors`. In zero- and
longitudinal-field ``"auto"`` mode, host nuclear dipolar fields are included
directly by convolving each site's crystal-frame internal field samples with 3D
Gaussian nuclear fields drawn from ``N(0, Σ_ZF / γ_μ²)`` (reproducing
Kubo–Toyabe relaxation and longitudinal-field decoupling).

The trace depends on the field samples only through weighted histograms of
``|B|`` (and, in secular transverse-field ``"auto"`` mode, of ``σ²``), so
evaluation costs ``O(N_samples)`` per geometry plus ``O(N_bins × N_times)``,
never ``O(N_samples × N_times)``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
import math
from typing import Any, Literal

import numpy as np

from mufinder.domain.constants import MUON_GAMMA_OVER_2PI_MHZ_T, MUON_GAMMA_RAD_US_T
from mufinder.science.magnetic_fields import (
    MagneticFieldDistributionMember,
    MagneticFieldDistributionResult,
    MagneticFieldGroupMember,
    MagneticFieldResult,
    automatic_histogram_bins,
    distribution_member_fields,
    effective_distribution_member_parameters,
    field_magnitude_histogram,
)
from mufinder.science.nuclear_relaxation import NuclearWidthTensors

FieldResult = MagneticFieldResult | MagneticFieldDistributionResult
NuclearModel = Literal["convolve", "secular_tf"]

# Largest phase, in radians, a sample may sit from its bin centre at the last time.
_MAX_IN_BIN_PHASE = 0.1
# Upper limit on the number of |B| bins the in-bin phase limit may ask for.
MAX_MAGNITUDE_BINS = 1 << 16
# Occupied bins evaluated together, which bounds the memory of the time evaluation.
_BIN_CHUNK = 512
# Time samples evaluated together so trace evaluation stays bounded in memory on large grids.
_TIME_CHUNK = 2048
# Fraction of the trace, at its end, whose mean is the spectrum baseline.
_BASELINE_FRACTION = 0.1
# Tolerance for "perpendicular", "orthogonal" and "uniform" checks.
_TOLERANCE = 1e-6
#: Target sample count for 3D nuclear dipolar field convolution (8192 Owen-scrambled
#: Sobol points paired with their exact antithetic ``-z`` counterparts for zero mean).
NUCLEAR_CONVOLUTION_SAMPLES = 16_384
# Fixed seed for deterministic Owen-scrambled 3D Sobol draws in nuclear convolution.
_NUCLEAR_SOBOL_SEED = 0
# Fixed seed for deterministically permuting nuclear draws against magnetic sample order.
_NUCLEAR_PERM_SEED = 1
# Clamping margin keeping Sobol coordinates strictly inside (0, 1) before norm.ppf.
_SOBOL_CLIP = 1e-12


# Poll interval (in powder orientations) for cooperative cancellation checks.
_ORIENTATION_STOP_POLL_INTERVAL = 64


class PolarisationError(ValueError):
    """Raised when polarisation or spectrum inputs are invalid."""


class PolarisationCancelledError(Exception):
    """Raised when a polarisation calculation is stopped via ``should_stop``."""


def _check_stop(should_stop: Callable[[], bool] | None) -> None:
    if should_stop is not None and should_stop():
        raise PolarisationCancelledError("polarisation calculation cancelled")


@dataclass(frozen=True, slots=True)
class PolarisationResult:
    """A muon-spin polarisation trace and the per-site traces it averages.

    ``polarisation`` is the ``site_weights``-weighted mean of the rows of
    ``site_polarisations``. The directions are unit vectors in the laboratory
    frame; ``applied_field_T`` is the applied field in the crystal frame, as the
    field calculation stores it. ``parameters`` records the remaining inputs.
    """

    times_us: np.ndarray
    polarisation: np.ndarray
    site_labels: tuple[str, ...]
    site_polarisations: np.ndarray
    site_weights: np.ndarray
    polarisation_direction: tuple[float, float, float]
    detector_direction: tuple[float, float, float]
    polycrystalline: bool
    applied_field_T: tuple[float, float, float]
    label: str = "P"
    parameters: dict[str, object] = field(default_factory=dict)

    def to_json(self) -> dict[str, object]:
        return {
            "times_us": np.asarray(self.times_us, dtype=float).tolist(),
            "polarisation": np.asarray(self.polarisation, dtype=float).tolist(),
            "site_labels": list(self.site_labels),
            "site_polarisations": np.asarray(self.site_polarisations, dtype=float).tolist(),
            "site_weights": np.asarray(self.site_weights, dtype=float).tolist(),
            "polarisation_direction": list(self.polarisation_direction),
            "detector_direction": list(self.detector_direction),
            "polycrystalline": bool(self.polycrystalline),
            "applied_field_T": list(self.applied_field_T),
            "label": self.label,
            "parameters": dict(self.parameters),
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> PolarisationResult:
        try:
            times = np.asarray(payload["times_us"], dtype=float)
            sites = np.asarray(payload["site_polarisations"], dtype=float).reshape(-1, times.size)
            raw_parameters = payload.get("parameters")
            return cls(
                times_us=times,
                polarisation=np.asarray(payload["polarisation"], dtype=float),
                site_labels=tuple(str(label) for label in payload["site_labels"]),
                site_polarisations=sites,
                site_weights=np.asarray(payload["site_weights"], dtype=float),
                polarisation_direction=_tuple3(payload["polarisation_direction"]),
                detector_direction=_tuple3(payload["detector_direction"]),
                polycrystalline=bool(payload["polycrystalline"]),
                applied_field_T=_tuple3(payload["applied_field_T"]),
                label=str(payload.get("label", "P")),
                parameters=dict(raw_parameters) if isinstance(raw_parameters, Mapping) else {},
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise PolarisationError(f"malformed polarisation result: {exc}") from exc


@dataclass(frozen=True, slots=True)
class SpectrumResult:
    """The Fourier spectrum of a polarisation trace.

    ``fields_T`` is the frequency axis as a field, ``f / (γ_μ/2π)``.
    ``amplitudes`` is ``|spectrum|`` as a density per MHz whose integral over
    frequency equals the oscillating fraction, the processed trace's value at
    its first time. ``spectrum`` is the complex transform in μs.
    """

    frequencies_MHz: np.ndarray
    fields_T: np.ndarray
    amplitudes: np.ndarray
    spectrum: np.ndarray


def calculate_polarisation(
    field_results: FieldResult | Sequence[FieldResult],
    times_us: Sequence[float] | np.ndarray,
    *,
    polarisation_direction: Sequence[float] = (0.0, 0.0, 1.0),
    detector_direction: Sequence[float] | None = None,
    crystal_rotation: Sequence[Sequence[float]] | np.ndarray | None = None,
    applied_field: Sequence[float] | None = None,
    lambda_z: float = 0.0,
    sigma_nuclear: float | Literal["auto"] = 0.0,
    nuclear_width_tensors: Sequence[NuclearWidthTensors] | None = None,
    polycrystalline: bool = False,
    sphere_points: int = 600,
    site_weights: Sequence[float] | None = None,
    magnitude_bins: int = 2048,
) -> PolarisationResult:
    """Return the polarisation along ``detector_direction`` from stored field results.

    Each result is one site: a :class:`MagneticFieldResult` is a single field,
    a :class:`MagneticFieldDistributionResult` a set of equally weighted field
    samples. Sites are averaged with ``site_weights``, equal by default, which
    is right for equivalent sites and approximant translations.

    ``polarisation_direction`` (the initial muon spin) and ``detector_direction``
    (default: the same) are laboratory-frame directions. ``crystal_rotation`` is
    the rotation matrix taking crystal-frame Cartesian vectors, the frame of
    the fields, to the laboratory frame (default: identity).

    The applied field is part of the field results. ``applied_field`` (T, in
    the crystal frame) adds one to results that carry none, so a zero-field
    calculation serves a longitudinal-field scan; it is refused when a result
    already carries an applied field.

    ``lambda_z`` (μs⁻¹) damps the non-oscillating part and ``sigma_nuclear``
    (μs⁻¹) the oscillating part. With ``sigma_nuclear="auto"`` and one
    :class:`~mufinder.science.nuclear_relaxation.NuclearWidthTensors` per field
    result, each site's crystal-frame internal field samples are convolved with
    deterministic quasi-random 3D Gaussian nuclear dipolar field vectors drawn
    from the exact Cartesian covariance ``N(0, Σ_ZF / γ_μ²)`` (a no-op on
    spinless hosts with ``Σ_ZF = 0``), approximating zero- and
    longitudinal-field Kubo–Toyabe relaxation and decoupling (to within
    ``~1e-3`` for Gaussian nuclear fields). Use
    :func:`calculate_tf_polarisation` for transverse-field secular Van Vleck
    damping along each sample's total field direction.

    ``polycrystalline`` averages over grain orientations. In zero applied field
    this is exact: each sample gives ``(d̂·p̂)[⅓ e^{−λt} + ⅔ e^{−σ²t²/2} cos ωt]``.
    With an applied field, the field's direction in the crystal frame runs over
    ``sphere_points`` points of a Fibonacci sphere, and the rotation of the
    instrument about the applied field is averaged analytically.

    The oscillating part is binned in ``|B|`` on at least ``magnitude_bins``
    bins, more if needed to keep each sample within 0.1 rad of its bin centre
    at the last time (up to :data:`MAX_MAGNITUDE_BINS`); offsets within a bin are
    corrected to second order. ``parameters["max_in_bin_phase_rad"]`` records
    the largest in-bin phase the bins allow, which exceeds 0.1 rad only at
    that limit. In secular TF mode with ``"auto"``, the samples are binned in
    σ² as well, on up to :data:`MAX_WIDTH_LEVELS` levels
    (``parameters["width_levels"]``), with the same second-order correction, so
    each keeps its own damping.
    """

    return _polarisation(
        field_results,
        times_us,
        polarisation_direction=polarisation_direction,
        detector_direction=detector_direction,
        crystal_rotation=crystal_rotation,
        applied_field=applied_field,
        lambda_z=lambda_z,
        sigma_nuclear=sigma_nuclear,
        nuclear_width_tensors=nuclear_width_tensors,
        nuclear_model="convolve",
        polycrystalline=polycrystalline,
        sphere_points=sphere_points,
        site_weights=site_weights,
        magnitude_bins=magnitude_bins,
        label="P",
    )


def calculate_lf_polarisation(
    field_results: FieldResult | Sequence[FieldResult],
    times_us: Sequence[float] | np.ndarray,
    *,
    crystal_rotation: Sequence[Sequence[float]] | np.ndarray | None = None,
    applied_field: Sequence[float] | None = None,
    **options: Any,
) -> PolarisationResult:
    """Return ``P_z``, the longitudinal-field polarisation: spin and detector along the field.

    ``applied_field`` (T) is a crystal-frame vector; when rotating a single
    crystal relative to a laboratory-frame beam and applied field, use
    :func:`~mufinder.science.polarisation_simulation.simulate_polarisation`
    (which places the scalar applied field along laboratory ``+z``). The applied
    field comes from the results or ``applied_field`` and must be non-zero.
    With ``sigma_nuclear="auto"``, applies 3D Gaussian nuclear dipolar field
    convolution (reproducing LF Kubo–Toyabe decoupling). Other keywords are
    those of :func:`calculate_polarisation`.
    """

    _refuse_fixed_options(
        options, ("polarisation_direction", "detector_direction", "label", "nuclear_model"), "P_z"
    )
    results = _as_results(field_results)
    rotation = _rotation(crystal_rotation)
    axis = _applied_axis(results, rotation, applied_field)
    return _polarisation(
        results,
        times_us,
        polarisation_direction=axis,
        detector_direction=axis,
        crystal_rotation=rotation,
        applied_field=applied_field,
        nuclear_model="convolve",
        label="P_z",
        **options,
    )


def calculate_tf_polarisation(
    field_results: FieldResult | Sequence[FieldResult],
    times_us: Sequence[float] | np.ndarray,
    *,
    polarisation_direction: Sequence[float] | None = None,
    crystal_rotation: Sequence[Sequence[float]] | np.ndarray | None = None,
    applied_field: Sequence[float] | None = None,
    **options: Any,
) -> PolarisationResult:
    """Return ``P_x``, the transverse-field polarisation: spin and detector across the field.

    ``applied_field`` (T) is a crystal-frame vector; for the laboratory-frame
    experiment model (applied field along laboratory ``+z``, spin always along
    laboratory ``+x``), use
    :func:`~mufinder.science.polarisation_simulation.simulate_polarisation`.
    ``polarisation_direction`` must be perpendicular to the applied field in
    the laboratory frame; by default it is the laboratory x axis, or y when
    the field lies along x, made perpendicular to the field. With
    ``sigma_nuclear="auto"`` and ``nuclear_width_tensors``, applies the exact
    secular Van Vleck width ``σ_TF(b̂)`` along each sample's total field
    direction. Other keywords are those of :func:`calculate_polarisation`.
    """

    _refuse_fixed_options(options, ("detector_direction", "label", "nuclear_model"), "P_x")
    results = _as_results(field_results)
    rotation = _rotation(crystal_rotation)
    axis = _applied_axis(results, rotation, applied_field)
    if polarisation_direction is None:
        seed = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        spin = seed - (seed @ axis) * axis
        spin = spin / np.linalg.norm(spin)
    else:
        spin = _unit(polarisation_direction, "polarisation_direction")
        if abs(float(spin @ axis)) > _TOLERANCE:
            raise PolarisationError(
                "a transverse-field polarisation_direction must be perpendicular to the applied field"
            )
    return _polarisation(
        results,
        times_us,
        polarisation_direction=spin,
        detector_direction=spin,
        crystal_rotation=rotation,
        applied_field=applied_field,
        nuclear_model="secular_tf",
        label="P_x",
        **options,
    )


def calculate_spectrum(
    times_us: Sequence[float] | np.ndarray,
    polarisation: Sequence[float] | np.ndarray,
    *,
    subtract_baseline: bool = True,
    apodisation_sigma_us: float | None = None,
    apodisation_lambda_us: float | None = None,
    padding_factor: int = 1,
) -> SpectrumResult:
    """Return the Fourier spectrum of ``polarisation`` on a uniform time grid.

    The baseline, the mean of the last 10 % of points, is subtracted unless
    ``subtract_baseline`` is false. The trace is then multiplied by a Gaussian
    window ``exp(−(t−t₀)²/2τ²)`` with ``τ = apodisation_sigma_us`` and an
    exponential window ``exp(−(t−t₀)/τ)`` with ``τ = apodisation_lambda_us``,
    each when given, zero-padded to ``padding_factor`` times its length and
    transformed with a real FFT.

    For a simulated trace the spectrum is the field histogram convolved with
    the window; its value is in processing the simulation the way the data
    are processed.
    """

    times = np.asarray(times_us, dtype=float)
    values = np.asarray(polarisation, dtype=float)
    if times.ndim != 1 or values.shape != times.shape or times.size < 2:
        raise PolarisationError("times and polarisation must be 1D arrays of the same length ≥ 2")
    if not np.all(np.isfinite(times)) or not np.all(np.isfinite(values)):
        raise PolarisationError("times and polarisation must be finite")
    steps = np.diff(times)
    step = float(steps[0])
    if step <= 0.0 or not np.allclose(steps, step, rtol=_TOLERANCE, atol=0.0):
        raise PolarisationError("the spectrum needs a uniform, increasing time grid")
    if int(padding_factor) != padding_factor or padding_factor < 1:
        raise PolarisationError("padding_factor must be a positive integer")
    for name, value in (
        ("apodisation_sigma_us", apodisation_sigma_us),
        ("apodisation_lambda_us", apodisation_lambda_us),
    ):
        if value is not None and not value > 0.0:
            raise PolarisationError(f"{name} must be > 0")

    signal = values.copy()
    if subtract_baseline:
        tail = max(1, int(math.ceil(_BASELINE_FRACTION * signal.size)))
        signal -= float(np.mean(signal[-tail:]))
    elapsed = times - times[0]
    if apodisation_sigma_us is not None:
        signal *= np.exp(-(elapsed**2) / (2.0 * apodisation_sigma_us**2))
    if apodisation_lambda_us is not None:
        signal *= np.exp(-elapsed / apodisation_lambda_us)

    length = signal.size * int(padding_factor)
    spectrum = np.fft.rfft(signal, n=length) * step
    frequencies = np.fft.rfftfreq(length, d=step)
    magnitude = np.abs(spectrum)
    total = float(np.sum(magnitude)) / (length * step)
    amplitudes = magnitude * (abs(signal[0]) / total) if total > 0.0 else np.zeros_like(magnitude)
    return SpectrumResult(
        frequencies_MHz=frequencies,
        fields_T=frequencies / MUON_GAMMA_OVER_2PI_MHZ_T,
        amplitudes=amplitudes,
        spectrum=spectrum,
    )


def fibonacci_sphere(count: int) -> np.ndarray:
    """Return ``count`` near-uniform unit vectors on the sphere (a Fibonacci lattice)."""

    if count < 1:
        raise PolarisationError("sphere_points must be ≥ 1")
    index = np.arange(count, dtype=float)
    z = 1.0 - (2.0 * index + 1.0) / count
    radius = np.sqrt(np.clip(1.0 - z * z, 0.0, None))
    angle = index * math.pi * (3.0 - math.sqrt(5.0))
    return np.column_stack((radius * np.cos(angle), radius * np.sin(angle), z))


# --- Implementation ---------------------------------------------------------------


@dataclass(slots=True)
class _Site:
    label: str
    # Field samples in the crystal frame (T) without the applied field.
    internal: np.ndarray
    tensors: NuclearWidthTensors | None
    # |internal|² per sample, reused by every powder orientation.
    internal_squared: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.internal_squared = np.einsum("ij,ij->i", self.internal, self.internal)


@dataclass(slots=True)
class _Geometry:
    """Per-sample |B| and kernel amplitudes for one orientation of one site."""

    magnitudes: np.ndarray
    constant: np.ndarray
    cosine: np.ndarray
    sine: np.ndarray
    # The crystal-frame applied field of this orientation, added to the site's samples.
    applied: np.ndarray


@lru_cache(maxsize=16)
def _sobol_normal_base(count: int) -> np.ndarray:
    """Return ``count`` deterministic Owen-scrambled 3D standard-normal Sobol vectors."""

    if count <= 0:
        empty = np.zeros((0, 3), dtype=float)
        empty.setflags(write=False)
        return empty
    # scipy.stats is slow to import, and startup loads this module.
    from scipy.stats import norm
    from scipy.stats.qmc import Sobol

    power = max(1, math.ceil(math.log2(count)))
    sampler = Sobol(d=3, scramble=True, seed=_NUCLEAR_SOBOL_SEED)
    uniform = np.clip(sampler.random_base2(power)[:count], _SOBOL_CLIP, 1.0 - _SOBOL_CLIP)
    normal = np.asarray(norm.ppf(uniform), dtype=float)
    normal.setflags(write=False)
    return normal


@lru_cache(maxsize=16)
def _nuclear_permutation(size: int) -> np.ndarray:
    """Return a deterministic read-only permutation of ``range(size)``."""

    perm = np.random.default_rng(_NUCLEAR_PERM_SEED).permutation(int(size))
    perm.setflags(write=False)
    return perm


def _convolve_nuclear_fields(
    internal: np.ndarray,
    tensors: NuclearWidthTensors,
) -> np.ndarray:
    """Convolve crystal-frame internal field samples with 3D Gaussian nuclear fields ``N(0, Σ_ZF / γ_μ²)``.

    Uses the basis-independent principal symmetric square root of ``Σ_ZF`` so
    repeated eigenvalues (isotropic hosts) never depend on eigenvector choice.
    Spinless hosts (``Σ_ZF = 0``) return ``internal`` unchanged without
    expanding samples. Single commensurate fields expand to
    :data:`NUCLEAR_CONVOLUTION_SAMPLES` antithetic samples; smaller
    distributions repeat in contiguous balanced Sobol blocks assigned by a
    deterministic permutation with exact ``±B_nuc`` antithetic pairs per
    original sample up to at least :data:`NUCLEAR_CONVOLUTION_SAMPLES`;
    distributions at or above that size receive one deterministically permuted
    antithetic draw per sample so Sobol-ordered multi-q magnetic phases never
    correlate with the nuclear Sobol sequence.
    """

    cov = tensors.zf_covariance_us2()
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    if float(np.max(eigvals)) <= 0.0:
        return internal
    # Principal symmetric square root Σ^{1/2} / γ_μ = (U diag(√λ) U^T) / γ_μ:
    # continuous and basis-independent even at degenerate eigenvalues.
    sqrt_cov = (eigvecs * np.sqrt(eigvals)[None, :]) @ eigvecs.T
    transform = (0.5 * (sqrt_cov + sqrt_cov.T)) / MUON_GAMMA_RAD_US_T
    n_samples = int(internal.shape[0])
    if n_samples == 1:
        half_count = NUCLEAR_CONVOLUTION_SAMPLES // 2
        b_nuc_half = _sobol_normal_base(half_count) @ transform
        return np.vstack((internal + b_nuc_half, internal - b_nuc_half))
    if n_samples < NUCLEAR_CONVOLUTION_SAMPLES:
        half_repeats = max(1, math.ceil(NUCLEAR_CONVOLUTION_SAMPLES / (2 * n_samples)))
        half_total = half_repeats * n_samples
        # Repeat contiguously and permute block assignment across samples so each
        # original sample gets a balanced Sobol sub-block with exact ±B_nuc zero mean
        # without correlating with any Sobol ordering of ``internal``.
        z_blocks = _sobol_normal_base(half_total).reshape(n_samples, half_repeats, 3)
        z_half = z_blocks[_nuclear_permutation(n_samples)].reshape(half_total, 3)
        b_nuc_half = z_half @ transform
        repeated = np.repeat(internal, half_repeats, axis=0)
        return np.vstack((repeated + b_nuc_half, repeated - b_nuc_half))
    half = n_samples // 2
    remainder = n_samples % 2
    z_base = _sobol_normal_base(half + remainder)
    z_all = np.empty((n_samples, 3), dtype=float)
    z_all[:half] = z_base[:half]
    z_all[half : 2 * half] = -z_base[:half]
    if remainder:
        z_all[-1] = z_base[-1]
    b_nuc = z_all[_nuclear_permutation(n_samples)] @ transform
    return internal + b_nuc


def _polarisation(
    field_results: FieldResult | Sequence[FieldResult],
    times_us: Sequence[float] | np.ndarray,
    *,
    polarisation_direction: Sequence[float] | np.ndarray = (0.0, 0.0, 1.0),
    detector_direction: Sequence[float] | np.ndarray | None = None,
    crystal_rotation: Sequence[Sequence[float]] | np.ndarray | None = None,
    applied_field: Sequence[float] | None = None,
    lambda_z: float = 0.0,
    sigma_nuclear: float | str = 0.0,
    extra_sigma: float = 0.0,
    nuclear_width_tensors: Sequence[NuclearWidthTensors] | None = None,
    nuclear_model: NuclearModel = "convolve",
    polycrystalline: bool = False,
    sphere_points: int = 600,
    adaptive_sphere_points: tuple[Sequence[int], float] | None = None,
    should_stop: Callable[[], bool] | None = None,
    site_weights: Sequence[float] | None = None,
    magnitude_bins: int = 2048,
    label: str = "P",
) -> PolarisationResult:
    _check_stop(should_stop)
    results = _as_results(field_results)
    times = np.asarray(times_us, dtype=float)
    if times.ndim != 1 or times.size == 0 or not np.all(np.isfinite(times)):
        raise PolarisationError("times_us must be a non-empty 1D array of finite times")
    spin = _unit(polarisation_direction, "polarisation_direction")
    detector = (
        spin if detector_direction is None else _unit(detector_direction, "detector_direction")
    )
    rotation = _rotation(crystal_rotation)
    if not lambda_z >= 0.0:
        raise PolarisationError("lambda_z must be ≥ 0")
    if not math.isfinite(float(extra_sigma)) or float(extra_sigma) < 0.0:
        raise PolarisationError("extra_sigma must be finite and ≥ 0")
    if int(magnitude_bins) != magnitude_bins or magnitude_bins < 1:
        raise PolarisationError("magnitude_bins must be a positive integer")
    if int(sphere_points) != sphere_points or sphere_points < 1:
        raise PolarisationError("sphere_points must be a positive integer")
    adaptive_steps: tuple[int, ...] | None = None
    adaptive_tol = 0.0
    if adaptive_sphere_points is not None:
        raw_steps, raw_tol = adaptive_sphere_points
        parsed_steps = tuple(int(step) for step in raw_steps)
        if not parsed_steps or any(step < 1 for step in parsed_steps):
            raise PolarisationError("adaptive_sphere_points steps must be positive integers")
        adaptive_tol = float(raw_tol)
        if not math.isfinite(adaptive_tol) or adaptive_tol <= 0.0:
            raise PolarisationError("adaptive_sphere_points tolerance must be finite and > 0")
        adaptive_steps = parsed_steps
    if nuclear_model not in ("convolve", "secular_tf"):
        raise PolarisationError(f"unknown nuclear_model {nuclear_model!r}")
    auto_sigma = isinstance(sigma_nuclear, str)
    if auto_sigma and sigma_nuclear != "auto":
        raise PolarisationError("sigma_nuclear must be a width in μs⁻¹ or 'auto'")
    if not auto_sigma and not float(sigma_nuclear) >= 0.0:
        raise PolarisationError("sigma_nuclear must be ≥ 0")
    if auto_sigma and (nuclear_width_tensors is None or len(nuclear_width_tensors) != len(results)):
        raise PolarisationError(
            "sigma_nuclear='auto' needs nuclear_width_tensors, one per field result"
        )
    applied = _applied_field(results, applied_field)
    results, weights, expanded_tensors = expand_grouped_field_results(
        results,
        site_weights=site_weights,
        applied_field=applied_field,
        polycrystalline=polycrystalline,
        expand_for_nuclear_widths=auto_sigma,
        nuclear_width_tensors=nuclear_width_tensors if auto_sigma else None,
    )
    convolve_nuclear = auto_sigma and nuclear_model == "convolve"
    secular_nuclear = auto_sigma and nuclear_model == "secular_tf"

    def _build_site(index: int) -> _Site:
        result = results[index]
        internal = _field_samples(result) - _stored_applied(result)
        site_tensors = expanded_tensors[index] if auto_sigma and expanded_tensors else None
        if convolve_nuclear and site_tensors is not None:
            internal = _convolve_nuclear_fields(internal, site_tensors)
        return _Site(
            label=result.site_label,
            internal=internal,
            tensors=site_tensors if secular_nuclear else None,
        )

    fixed_sigma_squared = 0.0 if auto_sigma else float(sigma_nuclear) ** 2
    extra_sigma_squared = float(extra_sigma) ** 2

    applied_size = float(np.linalg.norm(applied))
    powder_field = applied_size if polycrystalline else 0.0
    axis_lab = rotation @ applied / applied_size if powder_field > 0.0 else np.zeros(3)
    spin_c, detector_c = rotation.T @ spin, rotation.T @ detector

    # Stream one site at a time (both samples and histograms) so peak memory stays O(1 site).
    single_site: _Site | None = None
    if len(results) == 1:
        _check_stop(should_stop)
        single_site = _build_site(0)
        low, high = _site_magnitude_bounds(single_site, applied, powder_field)
    else:
        low = float("inf")
        high = 0.0
        for index in range(len(results)):
            _check_stop(should_stop)
            site = _build_site(index)
            site_low, site_high = _site_magnitude_bounds(site, applied, powder_field)
            low = min(low, site_low)
            high = max(high, site_high)
    max_field_T = high
    edges = _magnitude_edges_from_bounds(low, high, times, int(magnitude_bins))
    centres = 0.5 * (edges[:-1] + edges[1:]) * MUON_GAMMA_RAD_US_T
    trace_context = _prepare_trace_context(
        centres, times, lambda_z, extra_sigma_squared=extra_sigma_squared
    )

    width_cache: dict[int, tuple[np.ndarray, float]] = {}
    max_width_levels = 1

    def _evaluate_for_orientations(
        orientations: np.ndarray, *, keep_single_site: bool
    ) -> np.ndarray:
        nonlocal max_width_levels, single_site
        if powder_field > 0.0:

            def geometries(site: _Site) -> Iterator[_Geometry]:
                for axis in orientations:
                    yield _powder_geometry(site, spin, detector, axis_lab, axis, powder_field)

        else:

            def geometries(site: _Site) -> Iterator[_Geometry]:
                yield _single_geometry(site, spin_c, detector_c, applied, polycrystalline)

        step_traces = np.empty((len(results), times.size), dtype=float)
        for index in range(len(results)):
            _check_stop(should_stop)
            site = single_site if single_site is not None else _build_site(index)
            if not keep_single_site:
                single_site = None
            cached_widths = width_cache.get(index)
            if cached_widths is None:
                cached_widths = _width_levels(
                    site, fixed_sigma_squared, times, applied=applied, powder_field=powder_field
                )
                if keep_single_site or adaptive_steps is not None:
                    width_cache[index] = cached_widths
            widths, width_floor = cached_widths
            histogram = _site_histogram(
                geometries(site),
                len(orientations),
                site,
                edges,
                centres,
                widths,
                width_floor,
                should_stop=should_stop,
            )
            max_width_levels = max(max_width_levels, int(histogram.widths.size))
            step_traces[index] = _evaluate_site_trace(
                histogram, trace_context, should_stop=should_stop
            )
            del histogram
            if not keep_single_site:
                del site
        return step_traces

    chosen_sphere_points: int | None
    sphere_points_converged: bool | None = None
    sphere_points_max_diff: float | None = None
    if powder_field > 0.0 and adaptive_steps is not None:
        traces = np.empty((len(results), times.size), dtype=float)
        total_trace = np.empty(times.size, dtype=float)
        prev_total: np.ndarray | None = None
        prev_traces: np.ndarray | None = None
        chosen_sphere_points = adaptive_steps[0]
        if len(adaptive_steps) == 1:
            sphere_points_converged = True
            sphere_points_max_diff = 0.0
        else:
            sphere_points_converged = False
        for step_index, step_count in enumerate(adaptive_steps):
            _check_stop(should_stop)
            orientations = fibonacci_sphere(step_count)
            keep_single = len(results) == 1 and step_index < len(adaptive_steps) - 1
            traces = _evaluate_for_orientations(orientations, keep_single_site=keep_single)
            total_trace = weights @ traces
            chosen_sphere_points = step_count
            if prev_total is not None and prev_traces is not None:
                total_diff = float(np.max(np.abs(total_trace - prev_total)))
                site_diff = float(np.max(np.abs(traces - prev_traces)))
                sphere_points_max_diff = max(total_diff, site_diff)
                if sphere_points_max_diff < adaptive_tol:
                    sphere_points_converged = True
                    break
            prev_total = total_trace
            prev_traces = traces
        single_site = None
    elif powder_field > 0.0:
        _check_stop(should_stop)
        orientations = fibonacci_sphere(int(sphere_points))
        traces = _evaluate_for_orientations(orientations, keep_single_site=False)
        total_trace = weights @ traces
        chosen_sphere_points = int(sphere_points)
    else:
        _check_stop(should_stop)
        traces = _evaluate_for_orientations(np.zeros((1, 3)), keep_single_site=False)
        total_trace = weights @ traces
        chosen_sphere_points = None if adaptive_steps is not None else int(sphere_points)

    parameters: dict[str, object] = {
        "lambda_z": float(lambda_z),
        "sigma_nuclear": "auto" if auto_sigma else float(sigma_nuclear),
        "crystal_rotation": rotation.tolist(),
        "sphere_points": chosen_sphere_points,
        "magnitude_bins": int(edges.size - 1),
        "max_in_bin_phase_rad": _max_in_bin_phase(edges, times),
        "max_field_T": float(max_field_T),
        "width_levels": max_width_levels,
    }
    if sphere_points_converged is not None:
        parameters["sphere_points_converged"] = sphere_points_converged
    if sphere_points_max_diff is not None:
        parameters["sphere_points_max_diff"] = float(sphere_points_max_diff)
    if auto_sigma:
        parameters["nuclear_model"] = "secular_tf" if secular_nuclear else "convolution"
    if extra_sigma > 0.0:
        parameters["extra_sigma"] = float(extra_sigma)
    return PolarisationResult(
        times_us=times,
        polarisation=total_trace,
        site_labels=tuple(result.site_label for result in results),
        site_polarisations=traces,
        site_weights=weights,
        polarisation_direction=_tuple3(spin),
        detector_direction=_tuple3(detector),
        polycrystalline=bool(polycrystalline),
        applied_field_T=_tuple3(applied),
        label=label,
        parameters=parameters,
    )


def _single_geometry(
    site: _Site,
    spin: np.ndarray,
    detector: np.ndarray,
    applied: np.ndarray,
    polycrystalline: bool,
) -> _Geometry:
    fields = site.internal + applied
    magnitudes, directions = _magnitudes_and_directions(fields)
    overlap = float(spin @ detector)
    if polycrystalline:
        # The sphere average of (d̂·n̂)(p̂·n̂) is (d̂·p̂)/3, and of d̂·(p̂ × n̂) zero.
        constant = np.full(magnitudes.shape, overlap / 3.0)
        sine = np.zeros_like(magnitudes)
    else:
        constant = (directions @ detector) * (directions @ spin)
        sine = directions @ np.cross(detector, spin)
    return _Geometry(magnitudes, constant, overlap - constant, sine, applied)


def _powder_geometry(
    site: _Site,
    spin: np.ndarray,
    detector: np.ndarray,
    axis_lab: np.ndarray,
    axis_crystal: np.ndarray,
    applied_size: float,
) -> _Geometry:
    """One grain orientation, with the applied field along ``axis_crystal`` in the crystal.

    Averaging over the rotation of the instrument about the applied field
    axis ``b̂`` keeps, of ``M = p̂ d̂ᵀ``, only ``b̂ᵀMb̂``, half its trace across
    ``b̂`` and the component of ``d̂ × p̂`` along ``b̂``. The amplitudes then
    depend on a sample only through ``u·n̂``, with ``u`` the field axis in
    the crystal.
    """

    # |B|² = |B_int|² + 2 B (B_int·u) + B², so no per-sample vectors are formed.
    projection = site.internal @ axis_crystal
    magnitudes = np.sqrt(
        np.maximum(site.internal_squared + applied_size * (2.0 * projection + applied_size), 0.0)
    )
    safe = np.where(magnitudes > 0.0, magnitudes, 1.0)
    along = np.where(magnitudes > 0.0, (projection + applied_size) / safe, 0.0)
    overlap = float(spin @ detector)
    parallel = float(axis_lab @ spin) * float(axis_lab @ detector)
    across = 0.5 * (overlap - parallel)
    handed = float(np.cross(detector, spin) @ axis_lab)
    constant = parallel * along**2 + across * (1.0 - along**2)
    sine = handed * along
    return _Geometry(magnitudes, constant, overlap - constant, sine, applied_size * axis_crystal)


# Orders (i, j) of the in-bin moments Σ z δⁱ εʲ: δ the frequency offset from the
# |B| bin centre, ε the σ² offset from the width level, to second order overall.
_MOMENT_ORDERS = ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (0, 2))
# Upper limit on the number of σ² levels of one site.
MAX_WIDTH_LEVELS = 64


@dataclass(slots=True)
class _Histogram:
    """One site's kernel amplitudes binned in |B| and in nuclear width.

    ``moments[k, l, b]`` is the sum of ``z δⁱ εʲ`` over the samples in |B|
    bin ``b`` and width level ``l``, for ``(i, j) = _MOMENT_ORDERS[k]``, with
    ``z = C − iS``. ``widths`` holds each level's σ² (μs⁻²); a site with one
    width has one level and no ``ε`` moments.
    """

    constant: float
    moments: np.ndarray
    widths: np.ndarray


def _width_levels(
    site: _Site,
    fixed_sigma_squared: float,
    times: np.ndarray,
    *,
    applied: np.ndarray,
    powder_field: float,
) -> tuple[np.ndarray, float]:
    """Return a site's σ² level centres and the lowest level's lower edge.

    For a single crystal, spans only the actual ``σ²_TF`` values of the site's
    total field samples (exact single level with zero Taylor offset when every
    sample shares one field direction). For a powder in an applied field, spans
    ``σ²_TF`` over the sphere of directions, in as many levels as keep
    ``½ t² |ε|`` below :data:`_MAX_IN_BIN_PHASE` at the last time, up to
    :data:`MAX_WIDTH_LEVELS`.
    """

    if site.tensors is None:
        return np.array([fixed_sigma_squared]), fixed_sigma_squared
    if powder_field == 0.0:
        fields = site.internal + applied
        magnitudes, axes = _magnitudes_and_directions(fields)
        axes[magnitudes == 0.0] = (0.0, 0.0, 1.0)
        widths = np.asarray(site.tensors.tf_sigma_squared(axes), dtype=float)
    else:
        widths = np.asarray(site.tensors.tf_sigma_squared(fibonacci_sphere(2000)), dtype=float)
    low, high = float(np.min(widths)), float(np.max(widths))
    if high - low <= 1e-15 * max(1.0, high):
        centre = 0.5 * (low + high)
        return np.array([centre]), centre
    longest = 0.5 * float(np.max(np.abs(times))) ** 2
    count = int(math.ceil(longest * (high - low) / (2.0 * _MAX_IN_BIN_PHASE)))
    count = min(max(count, 1), MAX_WIDTH_LEVELS)
    step = (high - low) / count
    return low + step * (np.arange(count) + 0.5), low


def _site_histogram(
    geometries: Iterable[_Geometry],
    orientation_count: int,
    site: _Site,
    edges: np.ndarray,
    centres: np.ndarray,
    widths: np.ndarray,
    width_floor: float,
    *,
    should_stop: Callable[[], bool] | None = None,
) -> _Histogram:
    """Bin one site's samples, over all its orientations, in |B| and in σ².

    Each sample keeps its own nuclear width to second order: it joins the
    width level nearest its σ², and its offset ``ε`` from that level enters
    the moments, as its frequency offset ``δ`` from the bin centre does.
    """

    bins = centres.size
    levels = widths.size
    step = 2.0 * (widths[0] - width_floor)
    orders = _MOMENT_ORDERS if site.tensors is not None else _MOMENT_ORDERS[:3]
    constant = 0.0
    moments = np.zeros((len(_MOMENT_ORDERS), levels * bins), dtype=complex)
    for orientation_index, geometry in enumerate(geometries):
        if (
            should_stop is not None
            and orientation_index > 0
            and orientation_index % _ORIENTATION_STOP_POLL_INTERVAL == 0
        ):
            _check_stop(should_stop)
        weight = 1.0 / (orientation_count * geometry.magnitudes.size)
        constant += weight * float(np.sum(geometry.constant))
        scaled = (geometry.magnitudes - edges[0]) * (bins / (edges[-1] - edges[0]))
        index = np.clip(scaled.astype(np.intp), 0, bins - 1)
        offset = geometry.magnitudes * MUON_GAMMA_RAD_US_T - centres[index]
        if site.tensors is not None:
            sigma_squared = site.tensors.tf_sigma_squared(_field_axes(site, geometry))
            level = (
                np.clip(((sigma_squared - width_floor) / step).astype(np.intp), 0, levels - 1)
                if step > 0.0
                else np.zeros(index.shape, dtype=np.intp)
            )
            excess = sigma_squared - widths[level]
            index = level * bins + index
        else:
            excess = np.zeros_like(offset)
        # z = C − iS, so that Re[z e^{iωt}] = C cos ωt + S sin ωt; S often vanishes.
        parts = (geometry.cosine, -geometry.sine) if np.any(geometry.sine) else (geometry.cosine,)
        for row, (i, j) in enumerate(orders):
            factor = weight * offset**i * excess**j
            for part, values in enumerate(parts):
                summed = np.bincount(index, weights=values * factor, minlength=levels * bins)
                moments[row] += summed if part == 0 else 1j * summed
    return _Histogram(constant, moments.reshape(len(_MOMENT_ORDERS), levels, bins), widths)


@dataclass(frozen=True, slots=True)
class _TraceContext:
    """Shared time-grid metadata reused across sites."""

    centres: np.ndarray
    times: np.ndarray
    step: float
    decay: np.ndarray
    extra_sigma_squared: float
    small_half_squared: np.ndarray | None
    small_factors: np.ndarray | None
    small_table: np.ndarray | None


def _time_moment_factors(time: np.ndarray, half_squared: np.ndarray) -> np.ndarray:
    """Return the ``(t_len, 6, 1)`` time-factor array in ``_MOMENT_ORDERS`` order."""

    return np.stack(
        [
            np.ones_like(time),
            1j * time,
            -half_squared,
            -half_squared,
            -1j * time * half_squared,
            0.5 * half_squared**2,
        ],
        axis=1,
    )


def _prepare_trace_context(
    centres: np.ndarray,
    times: np.ndarray,
    lambda_z: float,
    *,
    extra_sigma_squared: float = 0.0,
) -> _TraceContext:
    """Prepare shared time metadata (precomputing chunk tables only for short grids)."""

    decay = np.exp(-lambda_z * times)
    step = float(centres[1] - centres[0]) if centres.size > 1 else 0.0
    small_half_squared: np.ndarray | None = None
    small_factors: np.ndarray | None = None
    small_table: np.ndarray | None = None
    if times.size <= _TIME_CHUNK:
        time = times[:, None]
        small_half_squared = 0.5 * time**2
        small_factors = _time_moment_factors(time, small_half_squared)
        small_table = np.exp(1j * time * (step * np.arange(min(_BIN_CHUNK, centres.size))))
    return _TraceContext(
        centres=centres,
        times=times,
        step=step,
        decay=decay,
        extra_sigma_squared=float(extra_sigma_squared),
        small_half_squared=small_half_squared,
        small_factors=small_factors,
        small_table=small_table,
    )


def _evaluate_site_trace(
    histogram: _Histogram,
    context: _TraceContext,
    *,
    should_stop: Callable[[], bool] | None = None,
) -> np.ndarray:
    """Evaluate one site's trace from its binned moments in bounded-memory time/bin chunks.

    For a sample at ``ω_b + δ`` with width ``σ_l² + ε``,
    ``z e^{iωt − σ²t²/2} ≈ z e^{iω_b t − σ_l² t²/2} (1 + iδt − δ²t²/2)(1 − xε + x²ε²/2)``
    with ``x = t²/2``, kept to second order. Both the bin axis (``_BIN_CHUNK``)
    and the time axis (``_TIME_CHUNK``) are chunked so peak working memory stays
    small even on ``65 536``-point automatic time grids with 64 width levels.
    """

    _check_stop(should_stop)
    orders, levels, _ = histogram.moments.shape
    occupied = np.any(histogram.moments != 0.0, axis=(0, 1))
    occupied_chunks: list[tuple[int, int, np.ndarray]] = []
    for start in range(0, context.centres.size, _BIN_CHUNK):
        stop = min(start + _BIN_CHUNK, context.centres.size)
        occ_idx = np.flatnonzero(occupied[start:stop])
        if occ_idx.size:
            occupied_chunks.append((start, stop, occ_idx))
    if not occupied_chunks:
        _check_stop(should_stop)
        return histogram.constant * context.decay

    max_chunk_width = max(int(occ_idx[-1]) + 1 for _, _, occ_idx in occupied_chunks)
    k_offsets = context.step * np.arange(max_chunk_width, dtype=float)
    oscillation = np.zeros(context.times.size, dtype=complex)
    width_terms = histogram.widths + context.extra_sigma_squared

    for t_start in range(0, context.times.size, _TIME_CHUNK):
        _check_stop(should_stop)
        t_stop = min(t_start + _TIME_CHUNK, context.times.size)
        t_block = context.times[t_start:t_stop]
        if (
            context.small_table is not None
            and context.small_half_squared is not None
            and context.small_factors is not None
            and t_start == 0
            and t_stop == context.times.size
        ):
            half_squared = context.small_half_squared
            factors = context.small_factors
            table = context.small_table[:, :max_chunk_width]
        else:
            time = t_block[:, None]
            half_squared = 0.5 * time**2
            factors = _time_moment_factors(time, half_squared)
            table = np.exp(1j * time * k_offsets)

        envelopes = np.exp(-half_squared * width_terms)
        block_osc = np.zeros(t_block.size, dtype=complex)
        for start, stop, occ_idx in occupied_chunks:
            _check_stop(should_stop)
            width = stop - start
            if occ_idx.size == width:
                sub_table = table[:, :width]
                chunk = histogram.moments[:, :, start:stop].reshape(orders * levels, width)
            else:
                sub_table = table[:, occ_idx]
                chunk = histogram.moments[:, :, start + occ_idx].reshape(
                    orders * levels, occ_idx.size
                )
            phases = np.exp(1j * t_block * context.centres[start])[:, None] * sub_table
            summed = (phases @ chunk.T).reshape(t_block.size, orders, levels)
            block_osc += np.sum(np.sum(summed * factors, axis=1) * envelopes, axis=1)
        oscillation[t_start:t_stop] = block_osc

    _check_stop(should_stop)
    return histogram.constant * context.decay + oscillation.real


def _field_axes(site: _Site, geometry: _Geometry) -> np.ndarray:
    """Directions for the nuclear width: the field direction, or z where the field vanishes."""

    _, axes = _magnitudes_and_directions(site.internal + geometry.applied)
    axes[geometry.magnitudes == 0.0] = (0.0, 0.0, 1.0)
    return axes


def _site_magnitude_bounds(
    site: _Site,
    applied: np.ndarray,
    powder_field: float,
) -> tuple[float, float]:
    """Return ``(low, high)`` total-field magnitudes (T) reachable by one site."""

    if powder_field > 0.0:
        internal = np.sqrt(site.internal_squared)
        return max(0.0, float(internal.min()) - powder_field), float(internal.max()) + powder_field
    magnitudes = np.linalg.norm(site.internal + applied, axis=1)
    return float(magnitudes.min()), float(magnitudes.max())


def _magnitude_edges_from_bounds(
    low: float,
    high: float,
    times: np.ndarray,
    magnitude_bins: int,
) -> np.ndarray:
    """Return |B| bin edges spanning ``[low, high]`` within the in-bin phase limit.

    The bin count rises above ``magnitude_bins`` until no sample sits more than
    :data:`_MAX_IN_BIN_PHASE` from its bin centre at the last time, up to
    :data:`MAX_MAGNITUDE_BINS`.
    """

    pad = 1e-9 * max(1.0, high)
    if high - low < pad:
        low, high = max(0.0, low - pad), high + pad
    span = MUON_GAMMA_RAD_US_T * (high - low) * float(np.max(np.abs(times)))
    needed = int(math.ceil(span / (2.0 * _MAX_IN_BIN_PHASE)))
    bins = max(magnitude_bins, min(needed, MAX_MAGNITUDE_BINS))
    return np.linspace(low, high, bins + 1)


def _max_in_bin_phase(edges: np.ndarray, times: np.ndarray) -> float:
    """The largest phase, in radians, a sample can sit from its bin centre at the last time.

    It stays below 0.1 rad unless the bin count reached :data:`MAX_MAGNITUDE_BINS`;
    the second-order in-bin correction is accurate while it is well below 1.
    """

    half_width = 0.5 * MUON_GAMMA_RAD_US_T * (edges[1] - edges[0])
    return float(half_width * np.max(np.abs(times)))


def _magnitudes_and_directions(fields: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    magnitudes = np.sqrt(np.einsum("ij,ij->i", fields, fields))
    safe = np.where(magnitudes > 0.0, magnitudes, 1.0)
    return magnitudes, fields / safe[:, None]


def _as_results(field_results: FieldResult | Sequence[FieldResult]) -> list[FieldResult]:
    if isinstance(field_results, (MagneticFieldResult, MagneticFieldDistributionResult)):
        return [field_results]
    results = list(field_results)
    if not results:
        raise PolarisationError("no field results to evaluate")
    for result in results:
        if not isinstance(result, (MagneticFieldResult, MagneticFieldDistributionResult)):
            raise PolarisationError(f"expected magnetic-field results, got {type(result).__name__}")
    return results


def _field_samples(result: FieldResult) -> np.ndarray:
    if isinstance(result, MagneticFieldResult):
        return np.asarray(result.total, dtype=float).reshape(1, 3)
    fields = np.asarray(result.fields_T, dtype=float)
    if fields.ndim != 2 or fields.shape[1] != 3 or fields.shape[0] == 0:
        raise PolarisationError(f"site {result.site_label!r} has no field samples")
    return fields


def stored_applied_field_T(result: FieldResult | Mapping[str, Any]) -> tuple[float, float, float]:
    """Return the crystal-frame applied field (T) stored on a field result or JSON payload."""

    if isinstance(result, MagneticFieldResult):
        return _tuple3(result.applied)
    if isinstance(result, MagneticFieldDistributionResult):
        return (0.0, 0.0, 0.0) if result.applied_T is None else _tuple3(result.applied_T)
    if isinstance(result, Mapping):
        raw = result.get("applied_T")
        return (0.0, 0.0, 0.0) if raw is None else _tuple3(raw)
    raise PolarisationError(
        f"expected magnetic-field result or payload, got {type(result).__name__}"
    )


def stored_applied_magnitudes_T(result: FieldResult | Mapping[str, Any]) -> tuple[float, ...]:
    """Return all legacy stored applied-field magnitudes (T) carried by ``result`` and its members."""

    if isinstance(result, MagneticFieldResult):
        magnitudes = [float(np.linalg.norm(np.asarray(result.applied, dtype=float)))]
        magnitudes.extend(
            float(np.linalg.norm(np.asarray(member.applied, dtype=float)))
            for member in result.members
        )
        return tuple(magnitudes)
    if isinstance(result, MagneticFieldDistributionResult):
        return (float(np.linalg.norm(np.asarray(stored_applied_field_T(result), dtype=float))),)
    if isinstance(result, Mapping):
        magnitudes = [
            float(np.linalg.norm(np.asarray(stored_applied_field_T(result), dtype=float)))
        ]
        raw_members = result.get("members")
        if isinstance(raw_members, Sequence) and not isinstance(raw_members, (str, bytes)):
            for member in raw_members:
                if isinstance(member, Mapping) and ("applied_T" in member or "dipolar_T" in member):
                    magnitudes.append(
                        float(
                            np.linalg.norm(np.asarray(stored_applied_field_T(member), dtype=float))
                        )
                    )
        return tuple(magnitudes)
    raise PolarisationError(
        f"expected magnetic-field result or payload, got {type(result).__name__}"
    )


def strip_applied_field(result: FieldResult) -> FieldResult:
    """Return ``result`` with any legacy stored applied field removed, leaving internal fields only.

    For a :class:`MagneticFieldDistributionResult`, recomputes the histogram,
    total RMS, and per-member mean/RMS statistics and clears stale convergence
    checks so every derived field stays consistent with the stripped internal
    samples.
    """

    if isinstance(result, MagneticFieldResult):
        if not any(value != 0.0 for value in result.applied) and all(
            not any(value != 0.0 for value in member.applied) for member in result.members
        ):
            return result
        return replace(
            result,
            applied=(0.0, 0.0, 0.0),
            members=tuple(replace(member, applied=(0.0, 0.0, 0.0)) for member in result.members),
        )
    stored = np.asarray(stored_applied_field_T(result), dtype=float)
    if not np.any(stored != 0.0):
        return result

    def _strip_harmonics(harmonics: Any) -> Any:
        if harmonics is None:
            return None
        offset = np.asarray(harmonics.offset_T, dtype=float) - stored
        return replace(harmonics, offset_T=_tuple3(offset))

    def _strip_factors(
        factors: tuple[np.ndarray, np.ndarray] | None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        if factors is None:
            return None
        return (np.asarray(factors[0], dtype=float) - stored, np.asarray(factors[1], dtype=float))

    stripped_fields = np.asarray(result.fields_T, dtype=float) - stored
    magnitudes = np.linalg.norm(stripped_fields, axis=1)
    if magnitudes.size > 0:
        centres, counts = field_magnitude_histogram(
            magnitudes, bins=automatic_histogram_bins(magnitudes.size)
        )
        total_rms_T = float(np.sqrt(np.mean(magnitudes * magnitudes)))
    else:
        centres, counts = np.zeros(0, dtype=float), np.zeros(0, dtype=float)
        total_rms_T = 0.0
    stripped_terms = {key: value for key, value in result.terms.items() if key != "applied"}

    preliminary_parent = replace(
        result,
        fields_T=stripped_fields,
        histogram_centres_T=centres,
        histogram_counts=counts,
        convergence=(),
        terms=stripped_terms,
        total_rms_T=None if result.total_rms_T is None else total_rms_T,
        applied_T=(0.0, 0.0, 0.0),
        fields_T_harmonics=_strip_harmonics(result.fields_T_harmonics),
        fields_T_factors=_strip_factors(result.fields_T_factors),
        members=(),
    )

    stored_sq = float(np.dot(stored, stored))
    stripped_members: list[MagneticFieldDistributionMember] = []
    for member in result.members:
        old_mean = np.asarray(member.mean_T, dtype=float)
        stripped_member = replace(
            member,
            mean_T=_tuple3(old_mean - stored),
            terms={key: value for key, value in member.terms.items() if key != "applied"},
            fields_T=None
            if member.fields_T is None
            else np.asarray(member.fields_T, dtype=float) - stored,
            fields_T_harmonics=_strip_harmonics(member.fields_T_harmonics),
            fields_T_factors=_strip_factors(member.fields_T_factors),
        )
        if member.total_rms_T is not None:
            rebuilt_fields = distribution_member_fields(preliminary_parent, stripped_member)
            if rebuilt_fields is not None and rebuilt_fields.shape[0] > 0:
                member_rms = float(
                    np.sqrt(np.mean(np.einsum("ij,ij->i", rebuilt_fields, rebuilt_fields)))
                )
            else:
                rms_sq = (
                    float(member.total_rms_T) ** 2
                    - 2.0 * float(np.dot(old_mean, stored))
                    + stored_sq
                )
                member_rms = float(math.sqrt(max(0.0, rms_sq)))
            stripped_member = replace(stripped_member, total_rms_T=member_rms)
        stripped_members.append(stripped_member)

    return replace(preliminary_parent, members=tuple(stripped_members))


def _stored_applied(result: FieldResult) -> np.ndarray:
    """The applied field a result carries; none (zero) for a distribution saved without it."""

    return np.asarray(stored_applied_field_T(result), dtype=float)


def _applied_field(
    results: Sequence[FieldResult], applied_field: Sequence[float] | None
) -> np.ndarray:
    stored: list[np.ndarray] = []
    for result in results:
        stored.append(_stored_applied(result))
        if isinstance(result, MagneticFieldResult):
            stored.extend(np.asarray(member.applied, dtype=float) for member in result.members)
    if applied_field is not None:
        if any(np.any(vector != 0.0) for vector in stored):
            raise PolarisationError(
                "the field results already include an applied field; "
                "leave applied_field unset or recalculate the fields without it"
            )
        vector = np.asarray(applied_field, dtype=float)
        if vector.shape != (3,) or not np.all(np.isfinite(vector)):
            raise PolarisationError("applied_field must be three finite components in T")
        return vector
    if any(not np.allclose(vector, stored[0], rtol=0.0, atol=1e-12) for vector in stored[1:]):
        raise PolarisationError("the field results carry different applied fields")
    return stored[0]


def _applied_axis(
    results: Sequence[FieldResult],
    rotation: np.ndarray,
    applied_field: Sequence[float] | None,
) -> np.ndarray:
    """The laboratory-frame direction of the applied field."""

    applied = rotation @ _applied_field(results, applied_field)
    size = float(np.linalg.norm(applied))
    if size == 0.0:
        raise PolarisationError("a longitudinal or transverse geometry needs an applied field")
    return applied / size


def _refuse_fixed_options(options: Mapping[str, Any], fixed: Sequence[str], label: str) -> None:
    clashes = sorted(set(options) & set(fixed))
    if clashes:
        raise PolarisationError(f"{label} sets {', '.join(clashes)} itself; leave them out")


def _rotation(rotation: Sequence[Sequence[float]] | np.ndarray | None) -> np.ndarray:
    if rotation is None:
        return np.eye(3)
    matrix = np.asarray(rotation, dtype=float)
    if (
        matrix.shape != (3, 3)
        or not np.allclose(matrix @ matrix.T, np.eye(3), rtol=0.0, atol=_TOLERANCE)
        or np.linalg.det(matrix) <= 0.0
    ):
        raise PolarisationError("crystal_rotation must be a proper 3 x 3 rotation matrix")
    return matrix


#: Maximum member ``|B|`` spread (T) for taking the ZF-powder single-trace multiplicity shortcut.
_ZF_POWDER_EXACT_MAGNITUDE_TOL_T = 1e-9
#: Maximum member vector difference (T) for treating commensurate members as vector-identical.
_EXACT_VECTOR_TOL_T = 1e-12


def _entry_multiplicity(entry: FieldResult) -> int:
    raw = getattr(entry, "multiplicity", 1)
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
        return raw
    members = getattr(entry, "members", ())
    return len(members) if members else 1


def _commensurate_members_same_vector(members: Sequence[MagneticFieldGroupMember]) -> bool:
    if len(members) <= 1:
        return True
    ref = np.asarray(members[0].total, dtype=float)
    return all(
        float(np.linalg.norm(np.asarray(member.total, dtype=float) - ref)) <= _EXACT_VECTOR_TOL_T
        for member in members[1:]
    )


def _commensurate_members_same_magnitude(members: Sequence[MagneticFieldGroupMember]) -> bool:
    if len(members) <= 1:
        return True
    magnitudes = [member.magnitude for member in members]
    return max(magnitudes) - min(magnitudes) <= _ZF_POWDER_EXACT_MAGNITUDE_TOL_T


def _members_share_home_cell_position(
    members: Sequence[MagneticFieldGroupMember | MagneticFieldDistributionMember],
) -> bool:
    if len(members) <= 1:
        return True
    ref = np.mod(np.asarray(members[0].muon_position, dtype=float), 1.0)
    for member in members[1:]:
        pos = np.mod(np.asarray(member.muon_position, dtype=float), 1.0)
        delta = pos - ref
        delta -= np.round(delta)
        if np.any(np.abs(delta) > 1e-9):
            return False
    return True


def _distribution_members_same_magnitudes(member_fields: Sequence[np.ndarray]) -> bool:
    """Return whether reconstructed member field arrays share identical ``|B|`` distributions."""

    if len(member_fields) <= 1:
        return True
    mag_arrays = [np.linalg.norm(fields, axis=1) for fields in member_fields]
    means = [float(np.mean(mags)) for mags in mag_arrays]
    rmss = [float(np.sqrt(np.mean(mags * mags))) for mags in mag_arrays]
    mins = [float(np.min(mags)) for mags in mag_arrays]
    maxs = [float(np.max(mags)) for mags in mag_arrays]
    tol = _ZF_POWDER_EXACT_MAGNITUDE_TOL_T
    if (
        max(means) - min(means) > tol
        or max(rmss) - min(rmss) > tol
        or max(mins) - min(mins) > tol
        or max(maxs) - min(maxs) > tol
    ):
        return False
    span = max(maxs) - min(mins)
    if span <= tol:
        return True
    ref_sorted = np.sort(mag_arrays[0])
    for other in mag_arrays[1:]:
        other_sorted = np.sort(other)
        if ref_sorted.size == other_sorted.size:
            w1 = float(np.mean(np.abs(ref_sorted - other_sorted)))
        else:
            n_q = min(max(ref_sorted.size, other_sorted.size, 64), 2048)
            u = np.linspace(0.0, 1.0, n_q)
            qa = np.interp(u, np.linspace(0.0, 1.0, ref_sorted.size), ref_sorted)
            qb = np.interp(u, np.linspace(0.0, 1.0, other_sorted.size), other_sorted)
            w1 = float(np.mean(np.abs(qa - qb)))
        if w1 > 5e-4 * span:
            return False
    return True


def _expand_distribution_member(
    parent: MagneticFieldDistributionResult,
    member: MagneticFieldDistributionMember,
    *,
    fields: np.ndarray | None = None,
) -> MagneticFieldDistributionResult | None:
    member_fields = fields if fields is not None else distribution_member_fields(parent, member)
    if member_fields is None or member_fields.shape[0] == 0:
        return None
    params = effective_distribution_member_parameters(
        parent.calculation_parameters, member.calculation_parameters
    )
    magnitudes = np.linalg.norm(member_fields, axis=1)
    centres, counts = field_magnitude_histogram(
        magnitudes, bins=automatic_histogram_bins(magnitudes.size)
    )
    rms_T = float(np.sqrt(np.mean(magnitudes * magnitudes)))
    return MagneticFieldDistributionResult(
        site_label=member.site_label,
        muon_position=member.muon_position,
        fields_T=member_fields,
        histogram_centres_T=centres,
        histogram_counts=counts,
        calculation_parameters=params,
        terms=dict(member.terms),
        total_rms_T=rms_T,
        applied_T=parent.applied_T,
        demag_T=parent.demag_T,
        dipolar_lorentz=member.dipolar_lorentz,
        fields_T_harmonics=member.fields_T_harmonics,
        fields_T_factors=member.fields_T_factors,
        multiplicity=1,
    )


def expand_grouped_field_results(
    field_results: Sequence[FieldResult],
    *,
    site_weights: Sequence[float] | None = None,
    applied_field: Sequence[float] | None = None,
    polycrystalline: bool = False,
    expand_for_nuclear_widths: bool = False,
    nuclear_width_tensors: Sequence[NuclearWidthTensors] | None = None,
) -> tuple[list[FieldResult], np.ndarray, list[NuclearWidthTensors] | None]:
    """Resolve grouped field results into weighted simulation inputs.

    When ``site_weights`` is ``None``, each entry is weighted by its
    ``multiplicity`` (so grouped orbits weight automatically by site count);
    when ``site_weights`` is supplied, it sets the total weight of each entry.

    Entries with multiple ``members`` remain unexpanded (a single trace weighted
    by multiplicity) whenever that is exact: in zero-field powder mode without
    per-site nuclear widths when member ``|B|`` values (or ``|B|``
    distributions) agree within ``1e-9 T``, or in vector-sensitive modes when
    all commensurate member vectors agree within ``1e-12 T``. Otherwise
    ``members`` are expanded (weighted by member multiplicity) so distinct
    frequencies and distinct field directions are preserved without error.

    When ``expand_for_nuclear_widths`` is set and per-group
    ``nuclear_width_tensors`` are supplied, raises :class:`PolarisationError`
    if any grouped entry contains symmetry-related members at distinct home-cell
    positions rather than broadcasting one anisotropic tensor across rotated
    sites.
    """

    results = list(field_results)
    if not results:
        raise PolarisationError("provide at least one field result")
    if site_weights is None:
        base_weights = np.asarray(
            [float(_entry_multiplicity(entry)) for entry in results], dtype=float
        )
        base_weights = base_weights / base_weights.sum()
    else:
        base_weights = _site_weights(site_weights, len(results))
    if nuclear_width_tensors is not None and len(nuclear_width_tensors) != len(results):
        raise PolarisationError("nuclear_width_tensors must have one entry per field result")

    applied = _applied_field(results, applied_field)
    vector_sensitive = (not polycrystalline) or bool(np.any(applied != 0.0))

    expanded_results: list[FieldResult] = []
    expanded_weights: list[float] = []
    expanded_tensors: list[NuclearWidthTensors] | None = (
        [] if nuclear_width_tensors is not None else None
    )

    for index, (entry, entry_weight) in enumerate(zip(results, base_weights, strict=True)):
        tensor = nuclear_width_tensors[index] if nuclear_width_tensors is not None else None
        if (
            expand_for_nuclear_widths
            and tensor is not None
            and len(entry.members) > 1
            and not _members_share_home_cell_position(entry.members)
        ):
            raise PolarisationError(
                "sigma_nuclear='auto' needs one nuclear width tensor per symmetry-equivalent "
                "member; expand grouped field results with expand_grouped_field_results first "
                "and supply per-member tensors"
            )
        if isinstance(entry, MagneticFieldResult) and len(entry.members) > 1:
            should_expand = (
                expand_for_nuclear_widths
                or (vector_sensitive and not _commensurate_members_same_vector(entry.members))
                or (
                    not vector_sensitive and not _commensurate_members_same_magnitude(entry.members)
                )
            )
            if should_expand:
                member_weight = float(entry_weight) / float(len(entry.members))
                for member in entry.members:
                    expanded_results.append(
                        MagneticFieldResult(
                            site_label=member.site_label,
                            muon_position=member.muon_position,
                            dipolar=member.dipolar,
                            lorentz=member.lorentz,
                            contact=member.contact,
                            demag=member.demag,
                            applied=member.applied,
                            distortion=member.distortion,
                            calculation_parameters=dict(entry.calculation_parameters),
                        )
                    )
                    expanded_weights.append(member_weight)
                    if expanded_tensors is not None and tensor is not None:
                        expanded_tensors.append(tensor)
                continue
        elif isinstance(entry, MagneticFieldDistributionResult) and len(entry.members) > 1:
            raw_fields = [distribution_member_fields(entry, member) for member in entry.members]
            can_reconstruct = all(
                fields is not None and fields.shape[0] > 0 for fields in raw_fields
            )
            if can_reconstruct:
                fields_list = [fields for fields in raw_fields if fields is not None]
                should_expand_dist = (
                    vector_sensitive
                    or expand_for_nuclear_widths
                    or not _distribution_members_same_magnitudes(fields_list)
                )
                if should_expand_dist:
                    member_mults = [max(1, int(member.multiplicity)) for member in entry.members]
                    total_member_mult = float(sum(member_mults))
                    for member, fields, m_mult in zip(
                        entry.members, fields_list, member_mults, strict=True
                    ):
                        rebuilt = _expand_distribution_member(entry, member, fields=fields)
                        assert rebuilt is not None
                        expanded_results.append(rebuilt)
                        expanded_weights.append(
                            float(entry_weight) * float(m_mult) / total_member_mult
                        )
                        if expanded_tensors is not None and tensor is not None:
                            expanded_tensors.append(tensor)
                    continue

        expanded_results.append(entry)
        expanded_weights.append(float(entry_weight))
        if expanded_tensors is not None and tensor is not None:
            expanded_tensors.append(tensor)

    weights_arr = np.asarray(expanded_weights, dtype=float)
    weights_arr = weights_arr / weights_arr.sum()
    return expanded_results, weights_arr, expanded_tensors


def _site_weights(weights: Sequence[float] | None, count: int) -> np.ndarray:
    if weights is None:
        return np.full(count, 1.0 / count)
    values = np.asarray(weights, dtype=float)
    if values.shape != (count,):
        raise PolarisationError(f"site_weights needs one weight per field result ({count})")
    if np.any(values < 0.0) or not np.all(np.isfinite(values)) or values.sum() <= 0.0:
        raise PolarisationError("site_weights must be non-negative with a positive sum")
    return values / values.sum()


def _unit(vector: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(vector, dtype=float)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise PolarisationError(f"{name} must have three finite components")
    size = float(np.linalg.norm(values))
    if size == 0.0:
        raise PolarisationError(f"{name} must be non-zero")
    return values / size


def _tuple3(values: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    x, y, z = (float(value) for value in values)
    return (x, y, z)
