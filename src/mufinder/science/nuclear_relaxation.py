"""Nuclear dipolar relaxation helpers for MuFinder."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from configparser import ConfigParser
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from importlib import resources
import math
import threading
from typing import Literal

from ase import Atoms
import numpy as np

from mufinder.domain.constants import (
    HBAR_J_S,
    METRES_PER_ANGSTROM,
    MU0_OVER_4PI_T_M_PER_A,
    MUON_GAMMA_RAD_S_T,
    NUCLEAR_MAGNETON_J_PER_T,
)
from mufinder.domain.models import Structure
from mufinder.science.ase_bridge import element_symbol, is_muon_label, structure_to_ase_atoms
from mufinder.science.lattice import (
    MUON_FRACTIONAL_SNAP_TOLERANCE,
    cartesian_to_fractional,
    cell_volume,
    lattice_plane_heights,
    nearest_image_distance_matrix,
    reduced_lattice,
    wrap_fractional,
)
from mufinder.science.muon_distortion import MuonDistortion, map_muon_distortion
from mufinder.science.spglib_compat import (
    SYMMETRY_TOLERANCE_ANG,
    operation_images,
    spglib_cell,
    symmetry_operations,
)

SEC2_TO_US2 = 1e-12

#: Radius (Å) of the explicit lattice sum around the muon. The nuclei beyond it
#: enter through the analytic continuum tail (:func:`_tail_moments`).
NUCLEAR_SUM_RADIUS_A = 20.0
#: Each element's sum reaches at least this many mean spacings of its nuclei, which holds
#: its continuum tail to about 0.05 % in σ when they are too sparse for 20 Å (one Cu in 16 Å).
_SUM_RADIUS_MIN_SPACINGS = 5.0
#: Maximum entries kept in the bounded LRU cache of :func:`cached_nuclear_width_tensors`.
MAX_CACHED_NUCLEAR_WIDTH_TENSORS = 512
#: Cartesian periodic distance tolerance (Å) for exact symmetry orbit matching.
_ORBIT_MATCH_TOLERANCE_ANG = 1e-8
#: Cartesian periodic distance tolerance (Å) for verifying exact host atomic symmetry.
_EXACT_SYMMETRY_TOLERANCE_ANG = 1e-8
#: Tolerance for verifying orthogonality ``R @ R.T ≈ I_3`` of public rotation matrices.
_ORTHOGONAL_TOLERANCE = 1e-6
#: Tight orthogonality tolerance for admitting exact host symmetry rotations into the cache.
_EXACT_ORTHOGONAL_TOLERANCE = 1e-8
#: Relative boundary margin on the summation cutoff sphere so shells sitting exactly on ``R``
#: are included consistently across symmetry-equivalent positions despite float64 rounding.
_CUTOFF_BOUNDARY_RTOL = 1e-11
#: 27 periodic unit-cell shifts covering nearest neighbours for wrapped ``[0, 1)^3`` coordinates.
_PERIODIC_SHIFTS_27 = np.array(
    [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
    dtype=float,
)

NuclearRelaxationMode = Literal[
    "tf_single_crystal",
    "zf_single_crystal",
    "tf_polycrystal",
    "zf_polycrystal",
]

_ALLOWED_MODES = {
    "tf_single_crystal",
    "zf_single_crystal",
    "tf_polycrystal",
    "zf_polycrystal",
}


class NuclearRelaxationError(ValueError):
    """Raised when nuclear relaxation inputs are invalid."""


@dataclass(frozen=True, slots=True)
class Isotope:
    """Nuclear isotope data used for second-moment calculations."""

    element: str
    mass_number: int | None
    abundance: float
    spin: float
    moment_mu_n: float
    quadrupole_1e28_m2: float
    gamma_rad_s_t: float

    def to_json(self) -> dict[str, object]:
        return {
            "element": self.element,
            "mass_number": self.mass_number,
            "abundance": self.abundance,
            "spin": self.spin,
            "moment_mu_n": self.moment_mu_n,
            "quadrupole_1e28_m2": self.quadrupole_1e28_m2,
            "gamma_rad_s_t": self.gamma_rad_s_t,
        }


@dataclass(frozen=True, slots=True)
class NuclearRelaxationOptions:
    """Options for nuclear second-moment calculations."""

    mode: NuclearRelaxationMode = "zf_polycrystal"
    direction: tuple[float, float, float] = (0.0, 0.0, 1.0)
    include_quadrupolar: bool = False
    elements: tuple[str, ...] | None = None
    use_distortion_correction: bool = False

    def to_json(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "direction": list(self.direction),
            "include_quadrupolar": self.include_quadrupolar,
            "elements": None if self.elements is None else list(self.elements),
            "use_distortion_correction": self.use_distortion_correction,
        }


@dataclass(frozen=True, slots=True)
class NuclearRelaxationResult:
    """Main nuclear relaxation result for one muon site."""

    site_label: str
    muon_position: tuple[float, float, float]
    sigma: float
    sigma_squared: float
    m2: float
    delta_field_t: float
    mode: str
    convergence_radius_a: float
    n_nuclei_summed: int
    per_element_sigma_squared: dict[str, float]
    sigma_perp_squared: float | None = None
    sigma_parallel_squared: float | None = None
    distortion_correction: "DistortionCorrectionResult | None" = None

    def to_json(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "site_label": self.site_label,
            "muon_position": list(self.muon_position),
            "sigma": self.sigma,
            "sigma_squared": self.sigma_squared,
            "m2": self.m2,
            "delta_field_t": self.delta_field_t,
            "mode": self.mode,
            "convergence_radius_a": self.convergence_radius_a,
            "n_nuclei_summed": self.n_nuclei_summed,
            "per_element_sigma_squared": dict(self.per_element_sigma_squared),
            "sigma_perp_squared": self.sigma_perp_squared,
            "sigma_parallel_squared": self.sigma_parallel_squared,
        }
        if self.distortion_correction is not None:
            payload["distortion_correction"] = self.distortion_correction.to_json()
        return payload


@dataclass(frozen=True, slots=True)
class DistortionCorrectionResult:
    """Diagnostic payload for muon-induced distortion corrections."""

    mode: str
    supercell_matrix: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]
    sigma_squared_undistorted: float
    sigma_squared_pristine_supercell: float
    sigma_squared_distorted_supercell: float
    distortion_correction_sigma_squared: float
    sigma_squared_corrected: float
    sigma_corrected: float
    n_atoms_unwrapped: int
    undistorted_result: NuclearRelaxationResult
    pristine_supercell_result: NuclearRelaxationResult
    distorted_supercell_result: NuclearRelaxationResult

    def to_json(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "supercell_matrix": [list(row) for row in self.supercell_matrix],
            "sigma_squared_undistorted": self.sigma_squared_undistorted,
            "sigma_squared_pristine_supercell": self.sigma_squared_pristine_supercell,
            "sigma_squared_distorted_supercell": self.sigma_squared_distorted_supercell,
            "distortion_correction_sigma_squared": self.distortion_correction_sigma_squared,
            "sigma_squared_corrected": self.sigma_squared_corrected,
            "sigma_corrected": self.sigma_corrected,
            "n_atoms_unwrapped": self.n_atoms_unwrapped,
            "undistorted_result": self.undistorted_result.to_json(),
            "pristine_supercell_result": self.pristine_supercell_result.to_json(),
            "distorted_supercell_result": self.distorted_supercell_result.to_json(),
        }


@dataclass(frozen=True, slots=True)
class NuclearWidthTensors:
    """Moment tensors of a nuclear lattice sum, giving the widths along any direction.

    The single-crystal widths are polynomials in the direction: the ZF widths
    are quadratic in it and the TF width quartic. One sum of
    ``S = Σ w / r⁶``, ``M_ij = Σ w r̂_i r̂_j / r⁶`` and
    ``M_ijkl = Σ w r̂_i r̂_j r̂_k r̂_l / r⁶`` over the nuclei, with ``w`` the
    isotope-weighted ``γ² I(I+1)``, therefore gives every direction at once.
    Each tensor already carries the prefactor ``(μ₀/4π)² ħ² γ_μ² / 3``, so the
    widths come out in μs⁻² without further factors.

    ``isotropic``, ``quadratic`` and ``quartic`` use the plain weights, for the
    TF width; ``zf_isotropic`` and ``zf_quadratic`` use the quadrupolar
    weights when ``include_quadrupolar`` is set, and equal the plain ones
    otherwise.
    """

    site_label: str
    muon_position: tuple[float, float, float]
    isotropic: float
    quadratic: np.ndarray
    quartic: np.ndarray
    zf_isotropic: float
    zf_quadratic: np.ndarray
    include_quadrupolar: bool
    convergence_radius_a: float
    n_nuclei_summed: int

    def tf_sigma_squared(self, direction: Sequence[float] | np.ndarray) -> np.ndarray | float:
        """Return σ²_TF (μs⁻²) for a field along ``direction``, or along each row of an array.

        This is the secular second moment of the nuclear field components
        along the field, ``9 n n n n M₄ − 6 n n M₂ + S``.
        """

        n, scalar = _unit_directions(direction)
        quadratic = np.einsum("...i,ij,...j->...", n, self.quadratic, n)
        quartic = np.einsum("ijkl,...k,...l->...ij", self.quartic, n, n)
        quartic = np.einsum("...i,...ij,...j->...", n, quartic, n)
        values = 9.0 * quartic - 6.0 * quadratic + self.isotropic
        return float(values) if scalar else values

    def zf_sigma_squared(self, direction: Sequence[float] | np.ndarray) -> np.ndarray | float:
        """Return the zero-field Kubo-Toyabe σ⊥² (μs⁻²) for polarisation along ``direction``."""

        n, scalar = _unit_directions(direction)
        quadratic = np.einsum("...i,ij,...j->...", n, self.zf_quadratic, n)
        values = 0.5 * (5.0 * self.zf_isotropic - 3.0 * quadratic)
        return float(values) if scalar else values

    def zf_parallel_sigma_squared(
        self, direction: Sequence[float] | np.ndarray
    ) -> np.ndarray | float:
        """Return σ∥² (μs⁻²), the field variance along a polarisation ``direction``."""

        n, scalar = _unit_directions(direction)
        quadratic = np.einsum("...i,ij,...j->...", n, self.zf_quadratic, n)
        values = 3.0 * quadratic + self.zf_isotropic
        return float(values) if scalar else values

    def zf_covariance_us2(self) -> np.ndarray:
        """Return the symmetric 3×3 Cartesian ZF nuclear-field covariance Σ_ZF (μs⁻²).

        Defined as ``3 * zf_quadratic + zf_isotropic * I_3``, so that
        ``n @ Σ_ZF @ n == zf_parallel_sigma_squared(n)`` for every unit vector ``n``
        and ``Tr(Σ_ZF) == 6 * zf_isotropic == 3 * zf_polycrystal_sigma_squared``.
        """

        cov = 3.0 * np.asarray(self.zf_quadratic, dtype=float) + float(self.zf_isotropic) * np.eye(
            3, dtype=float
        )
        return 0.5 * (cov + cov.T)

    @property
    def tf_polycrystal_sigma_squared(self) -> float:
        """The sphere average of σ²_TF, the TF polycrystal width (μs⁻²)."""

        return 0.8 * self.isotropic

    @property
    def zf_polycrystal_sigma_squared(self) -> float:
        """The sphere average of σ⊥², the ZF polycrystal width (μs⁻²)."""

        return 2.0 * self.zf_isotropic

    def to_json(self) -> dict[str, object]:
        return {
            "site_label": self.site_label,
            "muon_position": list(self.muon_position),
            "isotropic": float(self.isotropic),
            "quadratic": np.asarray(self.quadratic, dtype=float).tolist(),
            "quartic": np.asarray(self.quartic, dtype=float).tolist(),
            "zf_isotropic": float(self.zf_isotropic),
            "zf_quadratic": np.asarray(self.zf_quadratic, dtype=float).tolist(),
            "include_quadrupolar": bool(self.include_quadrupolar),
            "convergence_radius_a": float(self.convergence_radius_a),
            "n_nuclei_summed": int(self.n_nuclei_summed),
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> NuclearWidthTensors:
        try:
            quadratic = np.asarray(payload["quadratic"], dtype=float).reshape(3, 3)
            quartic = np.asarray(payload["quartic"], dtype=float).reshape(3, 3, 3, 3)
            zf_quadratic = np.asarray(payload["zf_quadratic"], dtype=float).reshape(3, 3)
            position = np.asarray(payload["muon_position"], dtype=float).reshape(3)
            return cls(
                site_label=str(payload.get("site_label", "")),
                muon_position=(float(position[0]), float(position[1]), float(position[2])),
                isotropic=float(payload["isotropic"]),
                quadratic=quadratic,
                quartic=quartic,
                zf_isotropic=float(payload["zf_isotropic"]),
                zf_quadratic=zf_quadratic,
                include_quadrupolar=bool(payload.get("include_quadrupolar", False)),
                convergence_radius_a=float(payload.get("convergence_radius_a", 0.0)),
                n_nuclei_summed=int(payload.get("n_nuclei_summed", 0)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise NuclearRelaxationError(f"malformed nuclear width tensors: {exc}") from exc


def gyromagnetic_ratio_from_moment(moment_mu_n: float, spin: float) -> float:
    """Return nuclear gyromagnetic ratio in rad/(s*T)."""

    if spin <= 0.0:
        return 0.0
    return (float(moment_mu_n) * NUCLEAR_MAGNETON_J_PER_T) / (HBAR_J_S * float(spin))


@lru_cache(maxsize=1)
def load_isotopes() -> dict[str, list[Isotope]]:
    """Load bundled natural-abundance isotope data."""

    text = resources.files("mufinder.data").joinpath("isotopes.ini").read_text(encoding="utf-8")
    parser = ConfigParser()
    parser.optionxform = str
    parser.read_string(text)
    data: dict[str, list[Isotope]] = {}
    for element in parser.sections():
        values = parser[element]
        abundances = _parse_csv_numbers(values.get("abundances", ""))
        spins = _parse_csv_numbers(values.get("I", ""))
        moments = _parse_csv_numbers(values.get("moments", ""))
        quadrupoles = _parse_csv_numbers(values.get("Q", ""))
        masses = _parse_csv_ints(values.get("masses", ""))

        n_iso = max(len(abundances), len(spins), len(moments), len(quadrupoles), len(masses))
        if n_iso == 0:
            data[element] = []
            continue
        abundances = _pad(abundances, n_iso, 0.0)
        spins = _pad(spins, n_iso, 0.0)
        moments = _pad(moments, n_iso, 0.0)
        quadrupoles = _pad(quadrupoles, n_iso, 0.0)
        masses = _pad(masses, n_iso, None)

        isotopes: list[Isotope] = []
        for index in range(n_iso):
            spin = float(spins[index])
            moment = float(moments[index])
            isotopes.append(
                Isotope(
                    element=element,
                    mass_number=masses[index],
                    abundance=float(abundances[index]) / 100.0,
                    spin=spin,
                    moment_mu_n=moment,
                    quadrupole_1e28_m2=float(quadrupoles[index]),
                    gamma_rad_s_t=gyromagnetic_ratio_from_moment(moment, spin),
                )
            )
        data[element] = isotopes
    return data


def isotopes_for_element(element: str) -> list[Isotope]:
    """Return isotope entries for one element symbol."""

    key = element_symbol(element, error=NuclearRelaxationError)
    try:
        return load_isotopes()[key]
    except KeyError as exc:
        raise NuclearRelaxationError(f"No isotope data available for element '{key}'") from exc


def weighted_spin_factor(
    isotopes: Iterable[Isotope], *, include_quadrupolar: bool = False
) -> float:
    """Return abundance-weighted gamma^2 I(I+1) for one element."""

    total = 0.0
    for iso in isotopes:
        if iso.spin <= 0.0 or iso.abundance <= 0.0:
            continue
        factor = 1.0
        if include_quadrupolar and iso.spin > 0.5:
            if abs(iso.spin - round(iso.spin)) < 1e-12:
                factor = 2.0 / 3.0
            else:
                i = float(iso.spin)
                factor = (16.0 * i * (i + 1.0) + 3.0 * (2.0 * i + 1.0)) / (24.0 * i * (i + 1.0))
        total += iso.abundance * factor * (iso.gamma_rad_s_t**2) * iso.spin * (iso.spin + 1.0)
    return float(total)


def calculate_nuclear_relaxation(
    structure: Structure,
    muon_position: Sequence[float],
    *,
    site_label: str = "site 1",
    options: NuclearRelaxationOptions | None = None,
) -> NuclearRelaxationResult:
    """Calculate an undistorted periodic nuclear relaxation width."""

    opts = options or NuclearRelaxationOptions()
    atoms = structure_to_atoms(structure, skip_muon=True)
    return _calculate_second_moment(
        atoms,
        muon_position,
        opts.mode,
        site_label=site_label,
        field_direction=opts.direction,
        polarisation_direction=opts.direction,
        muon_position_fractional=True,
        include_quadrupolar=opts.include_quadrupolar,
        elements=opts.elements,
    )


def calculate_nuclear_width_tensors(
    structure: Structure,
    muon_position: Sequence[float],
    *,
    site_label: str = "site 1",
    include_quadrupolar: bool = False,
    elements: Sequence[str] | None = None,
) -> NuclearWidthTensors:
    """Sum the nuclear moment tensors at a fractional ``muon_position`` once.

    The sum runs over the undistorted periodic host, like
    :func:`calculate_nuclear_relaxation`: explicitly to
    :data:`NUCLEAR_SUM_RADIUS_A`, or further for sparse nuclei, plus the isotropic
    continuum tail beyond it.
    """

    atoms = structure_to_atoms(structure, skip_muon=True)
    selected = _selected_elements(elements)
    muon_cart = _muon_position_cartesian(atoms, muon_position, True)
    radii = _sum_radii(atoms, muon_cart, selected)
    vectors, distances, symbols = _nuclear_vectors_within(atoms, muon_cart, radii)
    isotropic, quadratic, quartic, zf_isotropic, zf_quadratic = _moment_tensors(
        vectors, distances * METRES_PER_ANGSTROM, symbols, include_quadrupolar
    )
    prefactor = _prefactor_sigma_squared() * SEC2_TO_US2
    tail = prefactor * sum(_tail_moments(atoms, radii).values())
    zf_tail = (
        prefactor * sum(_tail_moments(atoms, radii, include_quadrupolar=True).values())
        if include_quadrupolar
        else tail
    )
    return NuclearWidthTensors(
        site_label=site_label,
        muon_position=tuple(
            wrap_fractional(
                np.asarray(muon_position, dtype=float).reshape(3),
                snap_tolerance=MUON_FRACTIONAL_SNAP_TOLERANCE,
            )
        ),
        isotropic=isotropic + tail,
        quadratic=quadratic + tail * _ISOTROPIC_QUADRATIC,
        quartic=quartic + tail * _ISOTROPIC_QUARTIC,
        zf_isotropic=zf_isotropic + zf_tail,
        zf_quadratic=zf_quadratic + zf_tail * _ISOTROPIC_QUADRATIC,
        include_quadrupolar=include_quadrupolar,
        convergence_radius_a=max(radii.values()),
        n_nuclei_summed=int(distances.size),
    )


@dataclass(frozen=True, slots=True)
class NuclearSigmaSummary:
    """Cached polycrystal ZF and TF nuclear dipolar widths (μs⁻¹) across one or more positions.

    ``zf_sigma_per_us`` and ``tf_sigma_per_us`` are the root-mean-square
    polycrystal ZF (``Δ_ZF``) and TF (``σ_TF``) widths across the requested
    positions (identical to every site's width when all positions belong to one
    symmetry orbit). ``zf_sigma_range_per_us`` and ``tf_sigma_range_per_us``
    give ``(min, max)`` across the positions, and ``per_site_*`` list each
    position's width in input order.
    """

    zf_sigma_per_us: float
    tf_sigma_per_us: float
    zf_sigma_range_per_us: tuple[float, float]
    tf_sigma_range_per_us: tuple[float, float]
    per_site_zf_sigma_per_us: tuple[float, ...]
    per_site_tf_sigma_per_us: tuple[float, ...]
    include_quadrupolar: bool = False


def rotate_nuclear_width_tensors(
    tensors: NuclearWidthTensors,
    rotation_cart: Sequence[Sequence[float]] | np.ndarray,
    *,
    muon_position: Sequence[float] | None = None,
    site_label: str | None = None,
) -> NuclearWidthTensors:
    """Rotate ``tensors`` by an orthogonal Cartesian symmetry matrix ``rotation_cart``.

    Supports both proper (``det = +1``) and improper (``det = -1``) symmetry
    operations: rank-2 tensors transform as ``R @ M @ R.T``, the rank-4 tensor
    as ``einsum('ai,bj,ck,dl,ijkl->abcd', R, R, R, R, quartic)``, and scalar
    moments stay invariant.
    """

    try:
        rot = np.asarray(rotation_cart, dtype=float)
    except (TypeError, ValueError) as exc:
        raise NuclearRelaxationError("rotation_cart must be an orthogonal 3 x 3 matrix") from exc
    if (
        rot.shape != (3, 3)
        or not np.all(np.isfinite(rot))
        or not np.allclose(rot @ rot.T, np.eye(3), rtol=0.0, atol=_ORTHOGONAL_TOLERANCE)
    ):
        raise NuclearRelaxationError("rotation_cart must be an orthogonal 3 x 3 matrix")

    wrapped_pos = (
        tensors.muon_position
        if muon_position is None
        else _presentation_muon_position(_exact_wrapped_position(muon_position))
    )
    label = tensors.site_label if site_label is None else str(site_label)
    quadratic = rot @ np.asarray(tensors.quadratic, dtype=float) @ rot.T
    quadratic = 0.5 * (quadratic + quadratic.T)
    zf_quadratic = rot @ np.asarray(tensors.zf_quadratic, dtype=float) @ rot.T
    zf_quadratic = 0.5 * (zf_quadratic + zf_quadratic.T)
    quartic = np.einsum(
        "ai,bj,ck,dl,ijkl->abcd",
        rot,
        rot,
        rot,
        rot,
        np.asarray(tensors.quartic, dtype=float),
        optimize=True,
    )
    return NuclearWidthTensors(
        site_label=label,
        muon_position=wrapped_pos,
        isotropic=float(tensors.isotropic),
        quadratic=quadratic,
        quartic=quartic,
        zf_isotropic=float(tensors.zf_isotropic),
        zf_quadratic=zf_quadratic,
        include_quadrupolar=bool(tensors.include_quadrupolar),
        convergence_radius_a=float(tensors.convergence_radius_a),
        n_nuclei_summed=int(tensors.n_nuclei_summed),
    )


@dataclass(frozen=True, slots=True)
class _CachedTensorEntry:
    """One cached tensor together with its exact wrapped position and provenance."""

    tensors: NuclearWidthTensors
    exact_position: tuple[float, float, float]
    direct: bool


_HostFingerprint = tuple[
    tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
    tuple[tuple[str, tuple[float, float, float]], ...],
]
_TensorCacheKey = tuple[_HostFingerprint, tuple[float, float, float], bool]

_TENSOR_CACHE_LOCK = threading.Lock()
_TENSOR_CACHE: OrderedDict[_TensorCacheKey, _CachedTensorEntry] = OrderedDict()


def clear_nuclear_width_tensors_cache() -> None:
    """Clear the bounded LRU cache of :func:`cached_nuclear_width_tensors`."""

    with _TENSOR_CACHE_LOCK:
        _TENSOR_CACHE.clear()
    _cached_exact_symmetry_operations.cache_clear()


def cached_nuclear_width_tensors(
    host: Structure,
    positions: Sequence[Sequence[float]] | np.ndarray,
    *,
    site_labels: Sequence[str] | None = None,
    include_quadrupolar: bool = False,
) -> list[NuclearWidthTensors]:
    """Return nuclear width tensors for ``positions`` using a bounded LRU cache and host symmetry.

    Resolves host symmetry operations via :mod:`mufinder.science.spglib_compat`,
    keeps only operations that map every host atom onto a same-element host atom
    within ``1e-8 Å`` with orthogonal Cartesian rotation, groups uncached
    positions into exact symmetry orbits anchored on directly summed
    representatives, runs one explicit lattice sum
    (:func:`calculate_nuclear_width_tensors`) per uncached symmetry orbit, and
    rotates the tensors onto every symmetry-equivalent position via
    :func:`rotate_nuclear_width_tensors`. Returned objects hold fresh array
    copies and the caller's ``site_labels``.
    """

    position_count = len(positions)
    if site_labels is not None and len(site_labels) != position_count:
        raise NuclearRelaxationError(
            f"site_labels needs one label per position ({position_count}), got {len(site_labels)}."
        )
    if position_count == 0:
        return []

    labels = (
        [f"site {index + 1}" for index in range(position_count)]
        if site_labels is None
        else [str(label) for label in site_labels]
    )
    exact_positions = [_exact_wrapped_position(position) for position in positions]
    presentation_positions = [_presentation_muon_position(pos) for pos in exact_positions]
    pos_keys = exact_positions
    quad = bool(include_quadrupolar)

    host_key, lattice, _host_symbols, _host_frac = _host_geometry_fingerprint(host)

    resolved: dict[tuple[float, float, float], _CachedTensorEntry] = {}
    missing: list[tuple[tuple[float, float, float], tuple[float, float, float], str]] = []
    seen_missing: set[tuple[float, float, float]] = set()
    seeded_entries: list[_CachedTensorEntry] = []

    with _TENSOR_CACHE_LOCK:
        for pos_key, exact_pos, label in zip(pos_keys, exact_positions, labels, strict=True):
            cache_key: _TensorCacheKey = (host_key, pos_key, quad)
            cached = _TENSOR_CACHE.get(cache_key)
            if cached is not None:
                _TENSOR_CACHE.move_to_end(cache_key)
                resolved[pos_key] = cached
            elif pos_key not in seen_missing:
                seen_missing.add(pos_key)
                missing.append((pos_key, exact_pos, label))
        if missing:
            # Seed orbit searches only from directly summed representatives so
            # sequential lookups can never accumulate chain drift across hops.
            for (cached_host, _cached_pos, cached_quad), entry in _TENSOR_CACHE.items():
                if cached_host == host_key and cached_quad == quad and entry.direct:
                    seeded_entries.append(entry)

    if missing:
        # Defer host symmetry discovery on a cold single-site request where no orbit reuse
        # can happen yet (avoiding spglib/verification cost on large supercells).
        need_symmetry = len(missing) > 1 or bool(seeded_entries)
        sym_ops = _cached_exact_symmetry_operations(host_key) if need_symmetry else None
        orbit_reps: list[tuple[_CachedTensorEntry, np.ndarray]] = []
        if sym_ops is not None:
            rotations, translations, r_carts = sym_ops
            for entry in seeded_entries:
                images = operation_images(entry.exact_position, rotations, translations)
                orbit_reps.append((entry, images))
        else:
            rotations = translations = r_carts = None

        newly_computed: list[tuple[_TensorCacheKey, _CachedTensorEntry]] = []
        for pos_key, exact_pos, label in missing:
            if pos_key in resolved:
                continue
            matched: NuclearWidthTensors | None = None
            if sym_ops is not None and orbit_reps:
                assert r_carts is not None
                target = np.asarray(exact_pos, dtype=float).reshape(1, 3)
                best_dist = float("inf")
                best_rep: _CachedTensorEntry | None = None
                best_index = -1
                for rep_entry, images in orbit_reps:
                    distances = nearest_image_distance_matrix(target, images, lattice)[0]
                    idx = int(np.argmin(distances))
                    dist = float(distances[idx])
                    if dist < best_dist:
                        best_dist = dist
                        best_rep = rep_entry
                        best_index = idx
                if best_rep is not None and best_dist <= _ORBIT_MATCH_TOLERANCE_ANG:
                    matched = rotate_nuclear_width_tensors(
                        best_rep.tensors,
                        r_carts[best_index],
                        muon_position=exact_pos,
                        site_label="",
                    )

            if matched is None:
                if sym_ops is not None:
                    assert (
                        rotations is not None and translations is not None and r_carts is not None
                    )
                    canon_pos, r_from_canon, is_canonical = _canonical_orbit_representative(
                        exact_pos, rotations, translations, r_carts, lattice
                    )
                else:
                    canon_pos, r_from_canon, is_canonical = exact_pos, np.eye(3), True

                computed = calculate_nuclear_width_tensors(
                    host,
                    canon_pos,
                    site_label=label if is_canonical else "",
                    include_quadrupolar=quad,
                )
                canon_entry = _CachedTensorEntry(
                    tensors=_freeze_tensors(computed),
                    exact_position=canon_pos,
                    direct=True,
                )
                if sym_ops is not None:
                    assert rotations is not None and translations is not None
                    images = operation_images(canon_pos, rotations, translations)
                    orbit_reps.append((canon_entry, images))
                if is_canonical:
                    entry = canon_entry
                else:
                    resolved[canon_pos] = canon_entry
                    newly_computed.append(((host_key, canon_pos, quad), canon_entry))
                    rotated = rotate_nuclear_width_tensors(
                        canon_entry.tensors,
                        r_from_canon,
                        muon_position=exact_pos,
                        site_label="",
                    )
                    entry = _CachedTensorEntry(
                        tensors=_freeze_tensors(rotated),
                        exact_position=exact_pos,
                        direct=False,
                    )
            else:
                entry = _CachedTensorEntry(
                    tensors=_freeze_tensors(matched),
                    exact_position=exact_pos,
                    direct=False,
                )

            resolved[pos_key] = entry
            newly_computed.append(((host_key, pos_key, quad), entry))

        with _TENSOR_CACHE_LOCK:
            for cache_key, entry in newly_computed:
                _TENSOR_CACHE[cache_key] = entry
                _TENSOR_CACHE.move_to_end(cache_key)
                while len(_TENSOR_CACHE) > MAX_CACHED_NUCLEAR_WIDTH_TENSORS:
                    _TENSOR_CACHE.popitem(last=False)

    return [
        _copy_tensors(resolved[pos_key].tensors, site_label=label, muon_position=display_pos)
        for pos_key, display_pos, label in zip(
            pos_keys, presentation_positions, labels, strict=True
        )
    ]


def nuclear_sigma_summary(
    host: Structure,
    positions: Sequence[Sequence[float]] | np.ndarray,
    *,
    include_quadrupolar: bool = False,
) -> NuclearSigmaSummary:
    """Return cached polycrystal ZF and TF nuclear widths (μs⁻¹) across ``positions``."""

    if len(positions) == 0:
        raise NuclearRelaxationError("Provide at least one muon position.")
    tensors = cached_nuclear_width_tensors(host, positions, include_quadrupolar=include_quadrupolar)
    zf_sq = [max(float(item.zf_polycrystal_sigma_squared), 0.0) for item in tensors]
    tf_sq = [max(float(item.tf_polycrystal_sigma_squared), 0.0) for item in tensors]
    per_site_zf = tuple(math.sqrt(val) for val in zf_sq)
    per_site_tf = tuple(math.sqrt(val) for val in tf_sq)
    return NuclearSigmaSummary(
        zf_sigma_per_us=math.sqrt(sum(zf_sq) / len(zf_sq)),
        tf_sigma_per_us=math.sqrt(sum(tf_sq) / len(tf_sq)),
        zf_sigma_range_per_us=(min(per_site_zf), max(per_site_zf)),
        tf_sigma_range_per_us=(min(per_site_tf), max(per_site_tf)),
        per_site_zf_sigma_per_us=per_site_zf,
        per_site_tf_sigma_per_us=per_site_tf,
        include_quadrupolar=bool(include_quadrupolar),
    )


def _exact_wrapped_position(position: Sequence[float]) -> tuple[float, float, float]:
    """Validate and wrap a fractional position modulo 1 without boundary snapping."""

    try:
        arr = np.asarray(position, dtype=float).reshape(3)
    except (TypeError, ValueError) as exc:
        raise NuclearRelaxationError(f"muon_position must have 3 components: {exc}") from exc
    if not np.all(np.isfinite(arr)):
        raise NuclearRelaxationError("muon_position must be finite.")
    coords: list[float] = []
    for value in arr:
        wrapped = float(value) % 1.0
        if wrapped == 1.0 or wrapped == 0.0:
            wrapped = 0.0
        coords.append(wrapped)
    return (coords[0], coords[1], coords[2])


def _presentation_muon_position(position: Sequence[float]) -> tuple[float, float, float]:
    """Wrap a fractional position with boundary snapping for display/metadata parity."""

    wrapped = wrap_fractional(
        np.asarray(position, dtype=float).reshape(3),
        snap_tolerance=MUON_FRACTIONAL_SNAP_TOLERANCE,
    )
    return (float(wrapped[0]), float(wrapped[1]), float(wrapped[2]))


def _canonical_orbit_representative(
    exact_pos: tuple[float, float, float],
    rotations: np.ndarray,
    translations: np.ndarray,
    r_carts: np.ndarray,
    lattice: np.ndarray,
) -> tuple[tuple[float, float, float], np.ndarray, bool]:
    """Return ``(canon_pos, r_from_canon, is_already_canonical)`` for ``exact_pos``.

    Picks the exact-wrapped image of ``exact_pos`` with the lexicographically
    smallest rounded key across the host symmetry orbit, making the summed orbit
    representative independent of batch or request order.
    """

    raw_images = operation_images(exact_pos, rotations, translations)
    wrapped = np.mod(raw_images, 1.0)
    wrapped[wrapped == 1.0] = 0.0
    rounded = np.mod(np.round(wrapped, 7), 1.0)
    rounded[rounded == 1.0] = 0.0
    target = np.asarray(exact_pos, dtype=float).reshape(1, 3)
    dists_to_self = nearest_image_distance_matrix(target, wrapped, lattice)[0]
    best_idx = min(
        range(len(wrapped)),
        key=lambda i: (
            float(rounded[i, 0]),
            float(rounded[i, 1]),
            float(rounded[i, 2]),
            float(dists_to_self[i]),
        ),
    )
    if float(dists_to_self[best_idx]) <= _ORBIT_MATCH_TOLERANCE_ANG:
        return exact_pos, np.eye(3, dtype=float), True
    canon = tuple(0.0 if float(v) == 0.0 else float(v) for v in wrapped[best_idx])
    return (canon[0], canon[1], canon[2]), r_carts[best_idx].T, False


def _host_geometry_fingerprint(
    host: Structure,
) -> tuple[_HostFingerprint, np.ndarray, list[str], np.ndarray]:
    # Validate the structure and reject empty/malformed hosts consistently with lattice sums.
    structure_to_atoms(host, skip_muon=True)
    lattice = np.asarray(host.lattice_vectors, dtype=float)
    if not np.all(np.isfinite(lattice)) or abs(float(np.linalg.det(lattice))) <= 1e-12:
        raise NuclearRelaxationError(
            "Host structure lattice vectors must be finite and invertible."
        )
    symbols: list[str] = []
    positions: list[tuple[float, float, float]] = []
    for raw_label, raw_pos in zip(host.species, host.fractional_positions, strict=True):
        if is_muon_label(raw_label):
            continue
        pos = (float(raw_pos[0]), float(raw_pos[1]), float(raw_pos[2]))
        if not all(math.isfinite(value) for value in pos):
            raise NuclearRelaxationError("Host atom positions must be finite.")
        symbols.append(element_symbol(raw_label, error=NuclearRelaxationError))
        positions.append(pos)
    lattice_key = (
        (float(lattice[0, 0]), float(lattice[0, 1]), float(lattice[0, 2])),
        (float(lattice[1, 0]), float(lattice[1, 1]), float(lattice[1, 2])),
        (float(lattice[2, 0]), float(lattice[2, 1]), float(lattice[2, 2])),
    )
    fingerprint: _HostFingerprint = (
        lattice_key,
        tuple(zip(symbols, positions, strict=True)),
    )
    return fingerprint, lattice, symbols, np.asarray(positions, dtype=float).reshape(-1, 3)


def _filter_operations_preserving_host_atoms(
    lattice: np.ndarray,
    inv_lattice_cols: np.ndarray,
    species_positions: Mapping[str, np.ndarray],
    rotations: np.ndarray,
    translations: np.ndarray,
) -> np.ndarray:
    """Return a boolean mask of operations permuting every species's atoms within 1e-8 Å."""

    from scipy.spatial import cKDTree

    op_count = len(rotations)
    alive = np.ones(op_count, dtype=bool)
    max_frac_step = (
        float(np.max(np.sum(np.abs(inv_lattice_cols), axis=1))) * _EXACT_SYMMETRY_TOLERANCE_ANG
    )
    use_kdtree = max_frac_step < 0.25

    for coords in species_positions.values():
        active_indices = np.flatnonzero(alive)
        if active_indices.size == 0:
            break
        n_sp = int(coords.shape[0])
        active_rots = rotations[active_indices]
        active_trans = translations[active_indices]
        mapped_frac = np.mod(
            np.einsum("mij,nj->mni", active_rots, coords) + active_trans[:, None, :],
            1.0,
        )
        if use_kdtree:
            images_cart = (coords[None, :, :] + _PERIODIC_SHIFTS_27[:, None, :]).reshape(
                -1, 3
            ) @ lattice
            tree = cKDTree(images_cart)
            mapped_cart = (mapped_frac @ lattice).reshape(-1, 3)
            dists, idxs = tree.query(mapped_cart, k=1)
            dists = np.asarray(dists, dtype=float).reshape(active_indices.size, n_sp)
            idxs = (np.asarray(idxs, dtype=np.intp) % n_sp).reshape(active_indices.size, n_sp)
            species_ok = np.max(dists, axis=1) <= _EXACT_SYMMETRY_TOLERANCE_ANG
            if np.any(species_ok):
                ok_rows = np.flatnonzero(species_ok)
                sorted_idxs = np.sort(idxs[ok_rows], axis=1)
                bijective = np.all(sorted_idxs == np.arange(n_sp, dtype=np.intp)[None, :], axis=1)
                species_ok[ok_rows] = bijective
            alive[active_indices] = species_ok
        else:
            expected_range = np.arange(n_sp, dtype=np.intp)
            for row, op_idx in enumerate(active_indices):
                dists = nearest_image_distance_matrix(mapped_frac[row], coords, lattice)
                nearest_idx = np.argmin(dists, axis=1)
                nearest_dist = dists[expected_range, nearest_idx]
                if (
                    float(np.max(nearest_dist)) > _EXACT_SYMMETRY_TOLERANCE_ANG
                    or np.unique(nearest_idx).size != n_sp
                ):
                    alive[op_idx] = False
    return alive


@lru_cache(maxsize=64)
def _cached_exact_symmetry_operations(
    host_key: _HostFingerprint,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    lattice_key, atom_entries = host_key
    lattice = np.asarray(lattice_key, dtype=float)
    symbols = [entry[0] for entry in atom_entries]
    fractional_positions = np.asarray([entry[1] for entry in atom_entries], dtype=float).reshape(
        -1, 3
    )
    return _cartesian_symmetry_operations(lattice, symbols, fractional_positions)


def _cartesian_symmetry_operations(
    lattice: np.ndarray,
    symbols: Sequence[str],
    fractional_positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    cell = spglib_cell(
        lattice_vectors=lattice,
        species=symbols,
        fractional_positions=fractional_positions,
    )
    if cell is None:
        return None
    operations = symmetry_operations(cell, symprec=SYMMETRY_TOLERANCE_ANG)
    if operations is None:
        return None
    rotations, translations = operations
    lattice_cols = lattice.T
    inv_lattice_cols = np.linalg.inv(lattice_cols)
    r_carts = lattice_cols @ rotations @ inv_lattice_cols
    orth_err = np.max(
        np.abs(np.einsum("mij,mkj->mik", r_carts, r_carts) - np.eye(3)),
        axis=(1, 2),
    )
    orth_mask = orth_err <= _EXACT_ORTHOGONAL_TOLERANCE
    if not np.any(orth_mask):
        return None
    cand_rots = rotations[orth_mask]
    cand_trans = translations[orth_mask]
    cand_carts = r_carts[orth_mask]

    species_positions: dict[str, np.ndarray] = {}
    for sym in dict.fromkeys(symbols):
        mask = [item == sym for item in symbols]
        species_positions[sym] = np.mod(fractional_positions[mask], 1.0)
    atom_mask = _filter_operations_preserving_host_atoms(
        lattice, inv_lattice_cols, species_positions, cand_rots, cand_trans
    )
    if not np.any(atom_mask):
        return None
    rots_arr = np.ascontiguousarray(cand_rots[atom_mask], dtype=float)
    trans_arr = np.ascontiguousarray(cand_trans[atom_mask], dtype=float)
    carts_arr = np.ascontiguousarray(cand_carts[atom_mask], dtype=float)
    rots_arr.setflags(write=False)
    trans_arr.setflags(write=False)
    carts_arr.setflags(write=False)
    return rots_arr, trans_arr, carts_arr


def _freeze_tensors(tensors: NuclearWidthTensors) -> NuclearWidthTensors:
    quadratic = np.array(tensors.quadratic, dtype=float, copy=True)
    quartic = np.array(tensors.quartic, dtype=float, copy=True)
    zf_quadratic = np.array(tensors.zf_quadratic, dtype=float, copy=True)
    quadratic.setflags(write=False)
    quartic.setflags(write=False)
    zf_quadratic.setflags(write=False)
    return NuclearWidthTensors(
        site_label="",
        muon_position=tensors.muon_position,
        isotropic=float(tensors.isotropic),
        quadratic=quadratic,
        quartic=quartic,
        zf_isotropic=float(tensors.zf_isotropic),
        zf_quadratic=zf_quadratic,
        include_quadrupolar=bool(tensors.include_quadrupolar),
        convergence_radius_a=float(tensors.convergence_radius_a),
        n_nuclei_summed=int(tensors.n_nuclei_summed),
    )


def _copy_tensors(
    tensors: NuclearWidthTensors,
    *,
    site_label: str,
    muon_position: tuple[float, float, float],
) -> NuclearWidthTensors:
    return NuclearWidthTensors(
        site_label=site_label,
        muon_position=muon_position,
        isotropic=float(tensors.isotropic),
        quadratic=np.array(tensors.quadratic, dtype=float, copy=True),
        quartic=np.array(tensors.quartic, dtype=float, copy=True),
        zf_isotropic=float(tensors.zf_isotropic),
        zf_quadratic=np.array(tensors.zf_quadratic, dtype=float, copy=True),
        include_quadrupolar=bool(tensors.include_quadrupolar),
        convergence_radius_a=float(tensors.convergence_radius_a),
        n_nuclei_summed=int(tensors.n_nuclei_summed),
    )


#: Sphere averages of ``r̂_i r̂_j`` and ``r̂_i r̂_j r̂_k r̂_l``, a tail's share of each tensor.
_ISOTROPIC_QUADRATIC = np.eye(3) / 3.0
_ISOTROPIC_QUARTIC = (
    np.einsum("ij,kl->ijkl", np.eye(3), np.eye(3))
    + np.einsum("ik,jl->ijkl", np.eye(3), np.eye(3))
    + np.einsum("il,jk->ijkl", np.eye(3), np.eye(3))
) / 15.0


def _moment_tensors(
    vectors_a: np.ndarray,
    distances_m: np.ndarray,
    symbols: np.ndarray,
    include_quadrupolar: bool,
) -> tuple[float, np.ndarray, np.ndarray, float, np.ndarray]:
    unit = vectors_a / np.linalg.norm(vectors_a, axis=1)[:, None]
    base = _prefactor_sigma_squared() * SEC2_TO_US2 / distances_m**6
    weights = np.zeros_like(base)
    zf_weights = np.zeros_like(base)
    for element in np.unique(symbols):
        mask = symbols == element
        isotopes = isotopes_for_element(str(element))
        weights[mask] = weighted_spin_factor(isotopes)
        zf_weights[mask] = weighted_spin_factor(isotopes, include_quadrupolar=include_quadrupolar)
    terms = weights * base
    zf_terms = zf_weights * base
    return (
        float(np.sum(terms)),
        np.einsum("k,ki,kj->ij", terms, unit, unit),
        np.einsum("k,ki,kj,kl,km->ijlm", terms, unit, unit, unit, unit),
        float(np.sum(zf_terms)),
        np.einsum("k,ki,kj->ij", zf_terms, unit, unit),
    )


def calculate_nuclear_relaxation_with_distortion(
    pristine_structure: Structure,
    distorted_structure: Structure,
    muon_position: Sequence[float],
    *,
    site_label: str = "site 1",
    options: NuclearRelaxationOptions | None = None,
    coordinate_frame: Literal["host", "raw", "auto"] | None = None,
) -> NuclearRelaxationResult:
    """Calculate nuclear relaxation with a local distortion correction."""

    opts = options or NuclearRelaxationOptions(use_distortion_correction=True)
    correction = calculate_distortion_correction(
        pristine_structure,
        distorted_structure,
        muon_position,
        site_label=site_label,
        options=opts,
        coordinate_frame=coordinate_frame,
    )
    base = correction.undistorted_result
    corrected_parallel = None
    if (
        opts.mode == "zf_single_crystal"
        and base.sigma_parallel_squared is not None
        and correction.distorted_supercell_result.sigma_parallel_squared is not None
        and correction.pristine_supercell_result.sigma_parallel_squared is not None
    ):
        corrected_parallel = (
            base.sigma_parallel_squared
            + correction.distorted_supercell_result.sigma_parallel_squared
            - correction.pristine_supercell_result.sigma_parallel_squared
        )
    return NuclearRelaxationResult(
        site_label=base.site_label,
        muon_position=base.muon_position,
        sigma=correction.sigma_corrected,
        sigma_squared=correction.sigma_squared_corrected,
        m2=correction.sigma_squared_corrected
        if opts.mode.startswith("tf")
        else 2.0 * correction.sigma_squared_corrected,
        delta_field_t=float((correction.sigma_corrected * 1e6) / MUON_GAMMA_RAD_S_T),
        mode=opts.mode,
        convergence_radius_a=base.convergence_radius_a,
        n_nuclei_summed=base.n_nuclei_summed,
        per_element_sigma_squared=dict(base.per_element_sigma_squared),
        sigma_perp_squared=correction.sigma_squared_corrected
        if opts.mode == "zf_single_crystal"
        else None,
        sigma_parallel_squared=corrected_parallel,
        distortion_correction=correction,
    )


def calculate_distortion_correction(
    pristine_structure: Structure,
    distorted_structure: Structure,
    muon_position: Sequence[float],
    *,
    site_label: str = "site 1",
    options: NuclearRelaxationOptions | None = None,
    coordinate_frame: Literal["host", "raw", "auto"] | None = None,
) -> DistortionCorrectionResult:
    """Calculate a finite-supercell correction for muon-induced distortions."""

    opts = options or NuclearRelaxationOptions()
    if coordinate_frame is None:
        host_atom_count = sum(
            1 for label in distorted_structure.species if not is_muon_label(label)
        )
        if host_atom_count <= 1:
            try:
                distortion = map_muon_distortion(
                    pristine_structure,
                    distorted_structure,
                    muon_position,
                    coordinate_frame="host",
                    error=NuclearRelaxationError,
                )
            except NuclearRelaxationError:
                distortion = map_muon_distortion(
                    pristine_structure,
                    distorted_structure,
                    muon_position,
                    coordinate_frame="auto",
                    error=NuclearRelaxationError,
                )
        else:
            distortion = map_muon_distortion(
                pristine_structure,
                distorted_structure,
                muon_position,
                coordinate_frame="auto",
                error=NuclearRelaxationError,
            )
    else:
        distortion = map_muon_distortion(
            pristine_structure,
            distorted_structure,
            muon_position,
            coordinate_frame=coordinate_frame,
            error=NuclearRelaxationError,
        )
    muon_unit = distortion.muon_fractional
    distorted_cell = _finite_cell_atoms(distortion, distortion.distorted_vectors)
    pristine_cell = _finite_cell_atoms(distortion, distortion.pristine_vectors)

    finite_opts = NuclearRelaxationOptions(
        mode=opts.mode,
        direction=opts.direction,
        include_quadrupolar=opts.include_quadrupolar,
        elements=opts.elements,
        use_distortion_correction=False,
    )
    distorted_supercell_result = _calculate_second_moment_finite_cell(
        distorted_cell,
        (0.5, 0.5, 0.5),
        finite_opts.mode,
        site_label=f"{site_label} distorted supercell",
        field_direction=finite_opts.direction,
        polarisation_direction=finite_opts.direction,
        include_quadrupolar=finite_opts.include_quadrupolar,
        elements=finite_opts.elements,
    )
    pristine_supercell_result = _calculate_second_moment_finite_cell(
        pristine_cell,
        (0.5, 0.5, 0.5),
        finite_opts.mode,
        site_label=f"{site_label} pristine supercell",
        field_direction=finite_opts.direction,
        polarisation_direction=finite_opts.direction,
        include_quadrupolar=finite_opts.include_quadrupolar,
        elements=finite_opts.elements,
    )
    undistorted_result = calculate_nuclear_relaxation(
        pristine_structure,
        muon_unit,
        site_label=site_label,
        options=finite_opts,
    )

    correction_sigma2 = (
        distorted_supercell_result.sigma_squared - pristine_supercell_result.sigma_squared
    )
    corrected_sigma2 = undistorted_result.sigma_squared + correction_sigma2
    corrected_sigma = float(np.sqrt(max(corrected_sigma2, 0.0)))

    return DistortionCorrectionResult(
        mode=opts.mode,
        supercell_matrix=distortion.supercell_matrix,
        sigma_squared_undistorted=undistorted_result.sigma_squared,
        sigma_squared_pristine_supercell=pristine_supercell_result.sigma_squared,
        sigma_squared_distorted_supercell=distorted_supercell_result.sigma_squared,
        distortion_correction_sigma_squared=correction_sigma2,
        sigma_squared_corrected=corrected_sigma2,
        sigma_corrected=corrected_sigma,
        n_atoms_unwrapped=distortion.n_atoms_unwrapped,
        undistorted_result=undistorted_result,
        pristine_supercell_result=pristine_supercell_result,
        distorted_supercell_result=distorted_supercell_result,
    )


def structure_to_atoms(structure: Structure, *, skip_muon: bool = True) -> Atoms:
    """Convert a MuFinder structure to ASE Atoms with sanitized element labels.

    Compatibility wrapper over :func:`mufinder.science.ase_bridge.structure_to_ase_atoms`
    that keeps this module's muon-skipping default and error type.
    """

    atoms = structure_to_ase_atoms(
        structure,
        skip_muon=skip_muon,
        sanitize_symbols=True,
        record_species_labels=True,
        error=NuclearRelaxationError,
    )
    if len(atoms) == 0:
        raise NuclearRelaxationError("Structure does not contain any host atoms.")
    return atoms


def _calculate_second_moment(
    atoms: Atoms,
    muon_position: Sequence[float],
    mode: str,
    *,
    site_label: str,
    field_direction: Sequence[float] = (0.0, 0.0, 1.0),
    polarisation_direction: Sequence[float] = (0.0, 0.0, 1.0),
    muon_position_fractional: bool = True,
    include_quadrupolar: bool = False,
    elements: Sequence[str] | None = None,
) -> NuclearRelaxationResult:
    _validate_mode(mode, include_quadrupolar=include_quadrupolar)
    field_dir = _unit_vector(field_direction, "direction") if mode == "tf_single_crystal" else None
    pol_dir = (
        _unit_vector(polarisation_direction, "direction") if mode == "zf_single_crystal" else None
    )
    selected = _selected_elements(elements)
    muon_cart = _muon_position_cartesian(atoms, muon_position, muon_position_fractional)
    radii = _sum_radii(atoms, muon_cart, selected)
    vectors, distances, symbols = _nuclear_vectors_within(atoms, muon_cart, radii)
    sigma2, sigma2_parallel, per_element = _evaluate_mode(
        mode,
        vectors * METRES_PER_ANGSTROM,
        distances * METRES_PER_ANGSTROM,
        symbols,
        field_dir,
        pol_dir,
        include_quadrupolar,
    )
    # Every mode's angular factor averages over the sphere to its polycrystal
    # prefactor, so the isotropic tail adds the same amount to each width of a mode.
    prefactor = _polycrystal_prefactor(mode) * SEC2_TO_US2
    for element, moment in _tail_moments(
        atoms, radii, include_quadrupolar=include_quadrupolar
    ).items():
        tail = prefactor * moment
        sigma2 += tail
        if sigma2_parallel is not None:
            sigma2_parallel += tail
        per_element[element] = per_element.get(element, 0.0) + tail
    return _result_from_sigma(
        site_label=site_label,
        muon_position=tuple(
            wrap_fractional(
                np.asarray(muon_position, dtype=float).reshape(3),
                snap_tolerance=MUON_FRACTIONAL_SNAP_TOLERANCE,
            )
        )
        if muon_position_fractional
        else tuple(float(v) for v in muon_position),
        mode=mode,
        sigma_squared=sigma2,
        sigma_squared_parallel=sigma2_parallel,
        per_element=per_element,
        convergence_radius_a=max(radii.values()),
        n_nuclei_summed=int(distances.size),
    )


def _calculate_second_moment_finite_cell(
    atoms: Atoms,
    muon_position: Sequence[float],
    mode: str,
    *,
    site_label: str,
    field_direction: Sequence[float] = (0.0, 0.0, 1.0),
    polarisation_direction: Sequence[float] = (0.0, 0.0, 1.0),
    include_quadrupolar: bool = False,
    elements: Sequence[str] | None = None,
) -> NuclearRelaxationResult:
    _validate_mode(mode, include_quadrupolar=include_quadrupolar)
    field_dir = _unit_vector(field_direction, "direction") if mode == "tf_single_crystal" else None
    pol_dir = (
        _unit_vector(polarisation_direction, "direction") if mode == "zf_single_crystal" else None
    )
    muon_cart = _muon_position_cartesian(atoms, muon_position, True)
    selected = _selected_elements(elements)
    vecs_a, dists_a, symbols = _iter_nuclear_vectors_finite_cell(atoms, muon_cart, selected)
    if dists_a.size == 0:
        raise NuclearRelaxationError("No nuclei found in the selected finite cell.")
    sigma2, sigma2_parallel, per_element = _evaluate_mode(
        mode,
        vecs_a * METRES_PER_ANGSTROM,
        dists_a * METRES_PER_ANGSTROM,
        symbols,
        field_dir,
        pol_dir,
        include_quadrupolar,
    )
    return _result_from_sigma(
        site_label=site_label,
        muon_position=tuple(float(v) for v in muon_position),
        mode=mode,
        sigma_squared=sigma2,
        sigma_squared_parallel=sigma2_parallel,
        per_element=per_element,
        convergence_radius_a=float(np.max(dists_a)),
        n_nuclei_summed=int(dists_a.size),
    )


def _evaluate_mode(
    mode: str,
    vectors_m: np.ndarray,
    distances_m: np.ndarray,
    symbols: np.ndarray,
    field_direction: np.ndarray | None,
    polarisation_direction: np.ndarray | None,
    include_quadrupolar: bool,
) -> tuple[float, float | None, dict[str, float]]:
    if mode == "tf_single_crystal":
        assert field_direction is not None
        sigma2, per_element = _compute_tf_single(vectors_m, distances_m, symbols, field_direction)
        return sigma2, None, per_element
    if mode == "tf_polycrystal":
        sigma2, per_element = _compute_tf_poly(distances_m, symbols)
        return sigma2, None, per_element
    if mode == "zf_single_crystal":
        assert polarisation_direction is not None
        sigma2_perp, sigma2_parallel, per_element = _compute_zf_single(
            vectors_m,
            distances_m,
            symbols,
            polarisation_direction,
            include_quadrupolar,
        )
        return sigma2_perp, sigma2_parallel, per_element
    sigma2, per_element = _compute_zf_poly(distances_m, symbols, include_quadrupolar)
    return sigma2, None, per_element


def _compute_tf_single(
    vectors_m: np.ndarray,
    distances_m: np.ndarray,
    symbols: np.ndarray,
    field_direction: np.ndarray,
) -> tuple[float, dict[str, float]]:
    cos2 = (vectors_m @ field_direction) ** 2 / (distances_m**2)
    angular = (3.0 * cos2 - 1.0) ** 2
    pref = _prefactor_sigma_squared()
    return _sum_elements(symbols, pref * angular / (distances_m**6), include_quadrupolar=False)


def _compute_tf_poly(
    distances_m: np.ndarray, symbols: np.ndarray
) -> tuple[float, dict[str, float]]:
    pref = _polycrystal_prefactor("tf_polycrystal")
    return _sum_elements(symbols, pref / (distances_m**6), include_quadrupolar=False)


def _compute_zf_single(
    vectors_m: np.ndarray,
    distances_m: np.ndarray,
    symbols: np.ndarray,
    polarisation_direction: np.ndarray,
    include_quadrupolar: bool,
) -> tuple[float, float, dict[str, float]]:
    cos2 = (vectors_m @ polarisation_direction) ** 2 / (distances_m**2)
    pref = _prefactor_sigma_squared()
    # Kubo-Toyabe per-component convention: the transverse width entering the
    # ZF Gaussian envelope is sigma_perp^2 = gamma_mu^2 <B_x^2 + B_y^2> / 2,
    # i.e. half of the full transverse variance. With this normalization the
    # orientational (powder) average of sigma_perp^2 equals the zf_polycrystal
    # width of Hayano et al., PRB 20, 850 (1979).
    sigma_perp, per_element = _sum_elements(
        symbols,
        0.5 * pref * (5.0 - 3.0 * cos2) / (distances_m**6),
        include_quadrupolar=include_quadrupolar,
    )
    sigma_parallel, _parallel = _sum_elements(
        symbols,
        pref * (3.0 * cos2 + 1.0) / (distances_m**6),
        include_quadrupolar=include_quadrupolar,
    )
    return sigma_perp, sigma_parallel, per_element


def _compute_zf_poly(
    distances_m: np.ndarray,
    symbols: np.ndarray,
    include_quadrupolar: bool,
) -> tuple[float, dict[str, float]]:
    pref = _polycrystal_prefactor("zf_polycrystal")
    return _sum_elements(symbols, pref / (distances_m**6), include_quadrupolar=include_quadrupolar)


def _sum_elements(
    symbols: np.ndarray,
    base_terms_s: np.ndarray,
    *,
    include_quadrupolar: bool,
) -> tuple[float, dict[str, float]]:
    sigma2_s = 0.0
    per_element: dict[str, float] = {}
    for sym in np.unique(symbols):
        element = str(sym)
        mask = symbols == element
        weight = weighted_spin_factor(
            isotopes_for_element(element), include_quadrupolar=include_quadrupolar
        )
        contrib = weight * float(np.sum(base_terms_s[mask]))
        sigma2_s += contrib
        per_element[element] = contrib * SEC2_TO_US2
    return sigma2_s * SEC2_TO_US2, per_element


def _result_from_sigma(
    *,
    site_label: str,
    muon_position: Sequence[float],
    mode: str,
    sigma_squared: float,
    sigma_squared_parallel: float | None,
    per_element: dict[str, float],
    convergence_radius_a: float,
    n_nuclei_summed: int,
) -> NuclearRelaxationResult:
    sigma = float(np.sqrt(max(sigma_squared, 0.0)))
    return NuclearRelaxationResult(
        site_label=site_label,
        muon_position=tuple(float(v) for v in muon_position),
        sigma=sigma,
        sigma_squared=float(sigma_squared),
        m2=float(sigma_squared if mode.startswith("tf") else 2.0 * sigma_squared),
        delta_field_t=float((sigma * 1e6) / MUON_GAMMA_RAD_S_T),
        mode=mode,
        convergence_radius_a=float(convergence_radius_a),
        n_nuclei_summed=int(n_nuclei_summed),
        per_element_sigma_squared={str(k): float(v) for k, v in per_element.items()},
        sigma_perp_squared=float(sigma_squared) if mode == "zf_single_crystal" else None,
        sigma_parallel_squared=None
        if sigma_squared_parallel is None
        else float(sigma_squared_parallel),
    )


def _prefactor_sigma_squared() -> float:
    return ((MU0_OVER_4PI_T_M_PER_A**2) * (HBAR_J_S**2) * (MUON_GAMMA_RAD_S_T**2)) / 3.0


def _polycrystal_prefactor(mode: str) -> float:
    """Return the prefactor of ``w / r⁶`` in a polycrystal width, TF or ZF as ``mode`` says."""

    return _prefactor_sigma_squared() * (0.8 if mode.startswith("tf") else 2.0)


def _selected_elements(elements: Sequence[str] | None) -> set[str] | None:
    if elements is None:
        return None
    return {element_symbol(element, error=NuclearRelaxationError) for element in elements}


def _sum_radii(atoms: Atoms, muon_cart: np.ndarray, elements: set[str] | None) -> dict[str, float]:
    """Return the explicit sum's radius (Å) for each selected element of the host.

    It is the fixed radius unless that element's nuclei are too sparse for its tail,
    whatever else the host holds. A muon far from all of them, in the vacuum of a slab
    cell, reaches twice as far as the nearest, since a mean density says nothing about
    its surroundings. An element with no nuclear spin adds nothing and stays at the
    fixed radius.
    """

    symbols = np.asarray(atoms.get_chemical_symbols())
    cell = atoms.cell.array
    muon = cartesian_to_fractional(muon_cart, cell).reshape(1, 3)
    scaled = atoms.get_scaled_positions(wrap=False)
    radii: dict[str, float] = {}
    for symbol in np.unique(symbols):
        element = str(symbol)
        if elements is not None and element not in elements:
            continue
        radii[element] = NUCLEAR_SUM_RADIUS_A
        if weighted_spin_factor(isotopes_for_element(element)) <= 0.0:
            continue
        nuclei = symbols == element
        spacing = (cell_volume(cell.tolist()) / int(np.sum(nuclei))) ** (1.0 / 3.0)
        nearest = float(nearest_image_distance_matrix(muon, scaled[nuclei], cell).min())
        radii[element] = max(
            NUCLEAR_SUM_RADIUS_A, _SUM_RADIUS_MIN_SPACINGS * spacing, 2.0 * nearest
        )
    if not radii:
        raise NuclearRelaxationError(
            f"No nuclei found within {NUCLEAR_SUM_RADIUS_A:g} Å of the muon."
        )
    return radii


def _tail_moments(
    atoms: Atoms,
    radii: Mapping[str, float],
    *,
    include_quadrupolar: bool = False,
) -> dict[str, float]:
    """Return each element's ``Σ w / r⁶`` over its nuclei beyond its radius in ``radii``.

    They are treated as a uniform continuum of weight density ``n_w``, whose
    integral from ``R`` outwards is ``4π n_w / (3 R³)``.
    """

    volume_m3 = cell_volume(atoms.cell.array.tolist()) * METRES_PER_ANGSTROM**3
    symbols = atoms.get_chemical_symbols()
    moments: dict[str, float] = {}
    for element, radius_a in radii.items():
        weight = weighted_spin_factor(
            isotopes_for_element(element), include_quadrupolar=include_quadrupolar
        )
        radius_m = radius_a * METRES_PER_ANGSTROM
        moments[element] = (
            4.0 * np.pi * weight * symbols.count(element) / (3.0 * volume_m3 * radius_m**3)
        )
    return moments


def _nuclear_vectors_within(
    atoms: Atoms,
    muon_cart: np.ndarray,
    radii: Mapping[str, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return vectors and distances (Å) to the nuclei within their radii, and their symbols.

    A point within ``R`` of the muon has a fractional coordinate of at most
    ``R / h`` along each axis, with ``h`` the spacing of the lattice planes
    normal to it, and folding an atom next to the muon adds at most ½, so the
    translation grid holds every such nucleus in a cell of any shape. The grid
    runs over a reduced basis of the lattice, whose plane heights do not shrink
    with a shear of the input cell, so its size depends on the lattice alone.
    """

    reach = max(radii.values()) * (1.0 + _CUTOFF_BOUNDARY_RTOL)
    basis, _transform = reduced_lattice(atoms.cell.array, error=NuclearRelaxationError)
    limits = np.ceil(
        reach / lattice_plane_heights(basis, error=NuclearRelaxationError) + 0.5
    ).astype(int)
    grid = np.meshgrid(*(np.arange(-limit, limit + 1) for limit in limits), indexing="ij")
    translations = np.stack(grid, axis=-1).reshape(-1, 3) @ basis
    folded = np.linalg.solve(basis.T, (atoms.get_positions() - muon_cart).T).T
    offsets = (folded - np.round(folded)) @ basis
    vectors: list[np.ndarray] = []
    symbols: list[np.ndarray] = []
    for symbol, offset in zip(atoms.get_chemical_symbols(), offsets, strict=True):
        if symbol not in radii:
            continue
        candidates = translations + offset
        squared = np.einsum("ij,ij->i", candidates, candidates)
        cutoff = radii[symbol] * (1.0 + _CUTOFF_BOUNDARY_RTOL)
        within = candidates[(squared <= cutoff * cutoff) & (squared >= 1e-20)]
        vectors.append(within)
        symbols.append(np.full(len(within), symbol, dtype=object))
    if not any(len(block) for block in vectors):
        raise NuclearRelaxationError(f"No nuclei found within {reach:g} Å of the muon.")
    stacked = np.concatenate(vectors)
    return stacked, np.linalg.norm(stacked, axis=1), np.concatenate(symbols)


def _iter_nuclear_vectors_finite_cell(
    atoms: Atoms,
    muon_cart: np.ndarray,
    elements: set[str] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vecs: list[np.ndarray] = []
    dists: list[float] = []
    syms: list[str] = []
    for sym, pos in zip(atoms.get_chemical_symbols(), atoms.get_positions(), strict=False):
        if elements is not None and str(sym) not in elements:
            continue
        dr = np.asarray(pos, dtype=float) - muon_cart
        dist = float(np.linalg.norm(dr))
        if dist < 1e-10:
            continue
        vecs.append(dr)
        dists.append(dist)
        syms.append(str(sym))
    if not vecs:
        return np.zeros((0, 3), dtype=float), np.zeros(0, dtype=float), np.array([], dtype=object)
    return (
        np.asarray(vecs, dtype=float),
        np.asarray(dists, dtype=float),
        np.asarray(syms, dtype=object),
    )


def _finite_cell_atoms(distortion: MuonDistortion, vectors: np.ndarray) -> Atoms:
    """Place host ions at ``vectors`` from a muon at the centre of the correction cell."""

    cell = np.asarray(distortion.supercell_lattice, dtype=float)
    centre = np.full(3, 0.5) @ cell
    return Atoms(symbols=list(distortion.symbols), positions=centre + vectors, cell=cell, pbc=True)


def _muon_position_cartesian(
    atoms: Atoms, muon_position: Sequence[float], fractional: bool
) -> np.ndarray:
    pos = np.asarray(muon_position, dtype=float).reshape(3)
    if fractional:
        return np.asarray(atoms.cell.cartesian_positions(pos.reshape(1, 3))[0], dtype=float)
    return pos


def _unit_vector(vec: Sequence[float], name: str) -> np.ndarray:
    unit, _ = _unit_directions(np.asarray(vec, dtype=float).reshape(3), name)
    return unit


def _unit_directions(
    direction: Sequence[float] | np.ndarray, name: str = "direction"
) -> tuple[np.ndarray, bool]:
    """Return ``direction`` as unit rows and whether it was a single vector."""

    arr = np.asarray(direction, dtype=float)
    if arr.shape[-1:] != (3,):
        raise NuclearRelaxationError(f"{name} must have 3 components, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    if np.any(norms == 0.0):
        raise NuclearRelaxationError(f"{name} must be non-zero.")
    return arr / norms, arr.ndim == 1


def _validate_mode(mode: str, *, include_quadrupolar: bool) -> None:
    if mode not in _ALLOWED_MODES:
        raise NuclearRelaxationError(f"Unsupported mode '{mode}'.")
    if include_quadrupolar and mode.startswith("tf"):
        raise NuclearRelaxationError("Quadrupolar correction is only supported in ZF modes.")


def _parse_number_token(token: str) -> float:
    token = token.strip()
    if not token:
        raise ValueError("empty numeric token")
    if "/" in token:
        return float(Fraction(token))
    return float(token)


def _parse_csv_numbers(raw: str) -> list[float]:
    if raw.strip() == "":
        return []
    return [_parse_number_token(part) for part in raw.split(",")]


def _parse_csv_ints(raw: str) -> list[int | None]:
    if raw.strip() == "":
        return []
    return [int(part.strip()) for part in raw.split(",")]


def _pad(values: list, count: int, fill) -> list:
    if len(values) >= count:
        return values
    return [*values, *([fill] * (count - len(values)))]
