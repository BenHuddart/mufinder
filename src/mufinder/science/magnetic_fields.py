"""Magnetic field calculation helpers for MuFinder."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
import math
from typing import Any
import warnings

import numpy as np

from mufinder.domain.constants import (
    BOHR_MAGNETON_J_PER_T,
    METRES_PER_ANGSTROM,
    MU0_OVER_4PI_T_M_PER_A,
    MU0_T_M_PER_A,
    MUON_GAMMA_OVER_2PI_MHZ_T,
)
from mufinder.domain.models import MuonSite, Structure
from mufinder.science.ase_bridge import reduced_formula
from mufinder.science.lattice import (
    MUON_FRACTIONAL_SNAP_TOLERANCE,
    NEAR_TIE_RTOL,
    lattice_plane_heights,
    nearest_image_distance,
    nearest_image_distance_matrix,
    reduced_lattice,
    sphere_summation_cells,
    wrap_fractional,
)
from mufinder.science.spglib_compat import (
    SYMMETRY_TOLERANCE_ANG,
    operation_images,
    spglib_cell,
    symmetry_operations,
    symmetry_orbit,
)
from mufinder.science.demagnetization import (
    DemagnetizationCancelled,
    DemagnetizingSample,
    ShouldCancel,
    demagnetizing_tensor,
    principal_demagnetizing_tensor,
)
from mufinder.science._muesr_compat import muesr_imports
from mufinder.science.magnetic_structure import (
    AtomSelector,
    MagneticStructureModel,
    MuesrModelData,
    enabled_magnetic_components,
    get_muesr_model_data,
    resolve_atom_selector,
)
from mufinder.science.muon_distortion import (
    MuonDistortion,
    equivalent_site_distortion,
    map_muon_distortion,
)

CONTACT_FIELD_T_PER_ANGSTROM_MINUS3_PER_MUB = (
    (2.0 * MU0_T_M_PER_A / 3.0) * BOHR_MAGNETON_J_PER_T / (METRES_PER_ANGSTROM**3)
)
# muesr returns dipolar tensors as the lattice sum of (3 r̂ r̂ - 1) / r^3 in Å^-3;
# this factor, mu0 mu_B / (4 pi Å^3), turns that sum into T per mu_B.
DIPOLAR_TENSOR_T_PER_MUB_PER_ANGSTROM_MINUS3 = (
    MU0_OVER_4PI_T_M_PER_A * BOHR_MAGNETON_J_PER_T / (METRES_PER_ANGSTROM**3)
)
# mu0 M, in T, of a magnetisation of 1 mu_B per Å^3.
MAGNETIZATION_FIELD_T_PER_MUB_PER_ANGSTROM_MINUS3 = (
    MU0_T_M_PER_A * BOHR_MAGNETON_J_PER_T / (METRES_PER_ANGSTROM**3)
)
CONTACT_COUPLING_UNIT_OPTIONS: tuple[tuple[str, str], ...] = (
    ("angstrom^-3", "Å⁻³"),
    ("T_per_muB", "T/μB"),
    ("MHz_per_muB", "MHz/μB"),
)
_CONTACT_COUPLING_FACTORS_TO_ANGSTROM_MINUS3 = {
    "angstrom^-3": 1.0,
    "a^-3": 1.0,
    "ang^-3": 1.0,
    "T_per_muB": 1.0 / CONTACT_FIELD_T_PER_ANGSTROM_MINUS3_PER_MUB,
    "MHz_per_muB": (
        (1.0 / MUON_GAMMA_OVER_2PI_MHZ_T) / CONTACT_FIELD_T_PER_ANGSTROM_MINUS3_PER_MUB
    ),
}


class MagneticFieldError(ValueError):
    """Raised when magnetic field calculation inputs are invalid."""


class MagneticFieldDependencyError(ImportError):
    """Raised when the optional muesr backend is unavailable."""


class MagneticFieldCancelled(Exception):
    """Raised when a field calculation stops because its ``should_cancel`` returned ``True``.

    It is not a :class:`MagneticFieldError`, so no caller shows a cancel as a refusal.
    """


def _stop_if_cancelled(should_cancel: ShouldCancel | None) -> None:
    if should_cancel is not None and should_cancel():
        raise MagneticFieldCancelled


def _each_unless_cancelled[T](
    items: Iterable[T], should_cancel: ShouldCancel | None
) -> Iterator[T]:
    """Yield ``items`` in order, asking ``should_cancel`` before each one."""

    for item in items:
        _stop_if_cancelled(should_cancel)
        yield item


#: Fixed dipolar summation sphere radius, in Å. The enclosing cell box is sized
#: from the lattice plane heights with a full-cell margin (:func:`sphere_summation_cells`).
DEFAULT_SPHERE_RADIUS_ANG = 100.0
#: Uniform phase-grid sample count for a 1D incommensurate phase space (2^15).
PHASE_GRID_1D_SAMPLES = 2**15
#: Points per phase axis for a 2D incommensurate phase space (512^2 = 2^18).
PHASE_GRID_2D_AXIS = 512
#: Scrambled Sobol sample count for >=3D incommensurate phase spaces (2^18).
PHASE_SOBOL_SAMPLES = 2**18
#: Maximum total points on a deterministic phase grid (2^18).
MAX_GRID_SAMPLES = 2**18
#: Upper bound on reconstructed sample counts for compact harmonic payloads (2^20).
MAX_HARMONIC_SAMPLE_COUNT = 2**20
#: Upper bound on phase-space dimensions for compact harmonic payloads.
MAX_HARMONIC_PHASE_DIM = 16
#: Upper bound on period when locking rational fundamentals with half-turn harmonics.
_MAX_RATIONAL_LOCKED_PERIOD = 4096
#: Minimum grid points per harmonic cycle on the half-resolution grid (8 -> 16 on full grid).
_MIN_GRID_STEPS_PER_HARMONIC_CYCLE = 16
#: Bounds on automatic distribution histogram bin counts.
MIN_HISTOGRAM_BINS = 64
MAX_HISTOGRAM_BINS = 1024

#: The longest period of a wavevector whose translations are listed as separate fields. The
#: period of ``q`` is the smallest ``n`` that makes ``n q`` a reciprocal lattice vector, which is
#: the number of distinct phases ``q . T``. Beyond it the phases are sampled as a distribution.
MAX_LISTED_TRANSLATION_PERIOD = 12
#: The most translations a commensurate result lists. One wavevector has at most
#: :data:`MAX_LISTED_TRANSLATION_PERIOD`; independent wavevectors multiply.
MAX_LISTED_TRANSLATIONS = 512


#: Nearest-image Cartesian distance (Angstrom) within which symmetry images of a
#: muon site merge into one orbit position without snapping the supplied site.
ORBIT_MERGE_TOLERANCE_ANG = 0.05
#: Field-magnitude difference (Tesla, 0.25 mT) within which symmetry-equivalent
#: commensurate site/translation results are grouped into one unique ``|B|`` entry.
FIELD_GROUP_TOLERANCE_T = 2.5e-4


def automatic_histogram_bins(sample_count: int) -> int:
    """Return the automatic histogram bin count ``clip(N // 50, 64, 1024)``."""

    return max(MIN_HISTOGRAM_BINS, min(MAX_HISTOGRAM_BINS, int(sample_count) // 50))


@dataclass(frozen=True, slots=True)
class MagneticFieldOptions:
    """Calculation options for a magnetic field run.

    The dipolar lattice sum runs over a sphere of ``radius`` Å (100 Å by default)
    inside an odd cell box derived from the lattice plane heights with a full-cell
    margin (:func:`~mufinder.science.lattice.sphere_summation_cells`). A wavevector
    counts as commensurate up to ``commensurate_max_period``, so its translations
    are listed as separate fields; a longer period is sampled as a distribution
    with dimension-matched automatic sampling.

    By default ``find_equivalent_sites`` is ``True`` (expanding each muon site's
    symmetry orbit, merging near-coincident images within
    ``orbit_merge_tolerance_ang`` without snapping the supplied coordinate) and
    ``group_equivalent_sites`` is ``True`` (grouping orbit/translation results
    whose ``|B|`` agrees within ``field_group_tolerance_T``).
    """

    radius: float = DEFAULT_SPHERE_RADIUS_ANG
    include_lorentz: bool = True
    demag_shape: str = "none"
    plate_normal_axis: str = "c"
    demag_sample: DemagnetizingSample | None = None
    # Measured bulk magnetisation in mu_B per formula unit, Cartesian; None takes it from the model.
    measured_magnetization: tuple[float, float, float] | None = None
    nnn: int = 2
    rcont: float = 10.0
    contact_coupling: float | None = None
    applied_field: tuple[float, float, float] = (0.0, 0.0, 0.0)
    find_equivalent_sites: bool = True
    equivalent_tolerance: float = 1e-3
    commensurate_tolerance: float = 1e-8
    commensurate_max_period: int = MAX_LISTED_TRANSLATION_PERIOD
    random_seed: int | None = None
    orbit_merge_tolerance_ang: float = ORBIT_MERGE_TOLERANCE_ANG
    group_equivalent_sites: bool = True
    field_group_tolerance_T: float = FIELD_GROUP_TOLERANCE_T


#: The closest a muon site may sit to any host atom, in Angstrom. The dipolar and
#: contact sums diverge as the muon approaches an ion, so a site nearer than this is
#: refused rather than calculated.
MIN_MUON_ATOM_DISTANCE_ANG = 0.5


@dataclass(frozen=True, slots=True)
class NearestHostAtom:
    """The host atom closest to a muon site, over every periodic image."""

    index: int
    species: str
    distance_ang: float


def nearest_host_atom(
    structure: Structure, muon_position: Sequence[float]
) -> NearestHostAtom | None:
    """Return the host atom nearest ``muon_position`` (fractional), or ``None`` for an empty cell."""

    nearest: NearestHostAtom | None = None
    for index, (species, position) in enumerate(
        zip(structure.species, structure.fractional_positions, strict=True)
    ):
        distance = nearest_image_distance(muon_position, position, structure.lattice_vectors)
        if nearest is None or distance < nearest.distance_ang:
            nearest = NearestHostAtom(index=index, species=str(species), distance_ang=distance)
    return nearest


def muon_site_clearance_error(
    structure: Structure, muon_position: Sequence[float], *, label: str = "The muon site"
) -> str | None:
    """Return why ``muon_position`` is too close to a host atom, or ``None`` when it is clear.

    A site is refused when it lies within :data:`MIN_MUON_ATOM_DISTANCE_ANG` of any
    periodic image of a host atom; the message names that atom (numbered from 1)
    and its distance.
    """

    nearest = nearest_host_atom(structure, muon_position)
    if nearest is None or nearest.distance_ang >= MIN_MUON_ATOM_DISTANCE_ANG:
        return None
    return (
        f"{label} is {nearest.distance_ang:.2f} Å from {nearest.species} (atom {nearest.index + 1}); "
        f"a muon site must be at least {MIN_MUON_ATOM_DISTANCE_ANG:g} Å from every atom."
    )


# A distribution counts as converged in a setting when halving that setting moves its
# cumulative distribution of |B| by less than this fraction (Kolmogorov-Smirnov distance).
CONVERGENCE_TOLERANCE = 0.01
# Fewer samples than this per occupied histogram bin leave p(|B|) noise-limited.
MIN_SAMPLES_PER_OCCUPIED_BIN = 20.0


def contact_coupling_to_angstrom_minus3(value: float, unit: str) -> float:
    """Convert a contact hyperfine coupling value to muesr's ACont unit."""

    unit_key = str(unit).strip()
    factor = _CONTACT_COUPLING_FACTORS_TO_ANGSTROM_MINUS3.get(unit_key)
    if factor is None:
        raise MagneticFieldError(f"unknown contact coupling unit '{unit}'")
    return float(value) * factor


def _parse_multiplicity(raw: object, *, default: int = 1) -> int:
    if raw is None:
        return int(default)
    if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
        raise ValueError("multiplicity must be a positive integer")
    value = int(raw)
    if value < 1:
        raise ValueError("multiplicity must be ≥ 1")
    return value


@dataclass(frozen=True, slots=True)
class MagneticFieldGroupMember:
    """One symmetry/translation image inside a grouped :class:`MagneticFieldResult`."""

    site_label: str
    muon_position: tuple[float, float, float]
    dipolar: tuple[float, float, float]
    lorentz: tuple[float, float, float]
    contact: tuple[float, float, float]
    demag: tuple[float, float, float]
    applied: tuple[float, float, float] = (0.0, 0.0, 0.0)
    distortion: tuple[float, float, float] | None = None

    @property
    def total(self) -> tuple[float, float, float]:
        total = (
            np.asarray(self.dipolar, dtype=float)
            + np.asarray(self.lorentz, dtype=float)
            + np.asarray(self.contact, dtype=float)
            + np.asarray(self.demag, dtype=float)
            + np.asarray(self.applied, dtype=float)
        )
        if self.distortion is not None:
            total = total + np.asarray(self.distortion, dtype=float)
        return _tuple3(total)

    @property
    def magnitude(self) -> float:
        return float(np.linalg.norm(np.asarray(self.total, dtype=float)))

    @property
    def terms(self) -> dict[str, tuple[float, float, float]]:
        out: dict[str, tuple[float, float, float]] = {
            "dipolar": self.dipolar,
            "lorentz": self.lorentz,
            "contact": self.contact,
            "demag": self.demag,
        }
        if self.distortion is not None:
            out["distortion"] = self.distortion
        if any(value != 0.0 for value in self.applied):
            out["applied"] = self.applied
        return out

    def to_json(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "site_label": self.site_label,
            "muon_position": list(self.muon_position),
            "dipolar_T": list(self.dipolar),
            "lorentz_T": list(self.lorentz),
            "contact_T": list(self.contact),
            "demag_T": list(self.demag),
            "total_T": list(self.total),
            "magnitude_T": self.magnitude,
        }
        if any(value != 0.0 for value in self.applied):
            payload["applied_T"] = list(self.applied)
        if self.distortion is not None:
            payload["distortion_T"] = list(self.distortion)
        return payload

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> MagneticFieldGroupMember:
        distortion = payload.get("distortion_T")
        applied = payload.get("applied_T")
        return cls(
            site_label=str(payload.get("site_label", "")),
            muon_position=_tuple3(payload["muon_position"]),
            dipolar=_tuple3(payload["dipolar_T"]),
            lorentz=_tuple3(payload["lorentz_T"]),
            contact=_tuple3(payload["contact_T"]),
            demag=_tuple3(payload["demag_T"]),
            applied=(0.0, 0.0, 0.0) if applied is None else _tuple3(applied),
            distortion=None if distortion is None else _tuple3(distortion),
        )


@dataclass(frozen=True, slots=True)
class MagneticFieldResult:
    """One vector magnetic-field result (or grouped unique-``|B|`` entry) in Tesla.

    ``calculation_parameters`` records the contact coupling and contact shell
    (``nnn``, ``rcont``) the contact term used; a result saved without them has
    an empty mapping. ``multiplicity`` is the count of symmetry/translation
    images represented by this entry (``1`` for an ungrouped result), and
    ``members`` holds each member image's full vector and term breakdown.
    """

    site_label: str
    muon_position: tuple[float, float, float]
    dipolar: tuple[float, float, float]
    lorentz: tuple[float, float, float]
    contact: tuple[float, float, float]
    demag: tuple[float, float, float]
    applied: tuple[float, float, float] = (0.0, 0.0, 0.0)
    distortion: tuple[float, float, float] | None = None
    calculation_parameters: dict[str, object] = field(default_factory=dict)
    multiplicity: int = 1
    members: tuple[MagneticFieldGroupMember, ...] = ()

    @property
    def total(self) -> tuple[float, float, float]:
        total = (
            np.asarray(self.dipolar, dtype=float)
            + np.asarray(self.lorentz, dtype=float)
            + np.asarray(self.contact, dtype=float)
            + np.asarray(self.demag, dtype=float)
            + np.asarray(self.applied, dtype=float)
        )
        if self.distortion is not None:
            total = total + np.asarray(self.distortion, dtype=float)
        return _tuple3(total)

    @property
    def magnitude(self) -> float:
        """Magnitude ``|total|`` of this representative field vector in Tesla."""

        return float(np.linalg.norm(np.asarray(self.total, dtype=float)))

    @property
    def group_mean_magnitude(self) -> float:
        """Mean ``|B|`` across grouped ``members`` (equals :attr:`magnitude` when ungrouped)."""

        if self.members:
            return float(np.mean([member.magnitude for member in self.members]))
        return self.magnitude

    @property
    def group_magnitude_spread(self) -> float:
        """Full ``max(|B|) - min(|B|)`` spread across grouped ``members`` in Tesla."""

        if len(self.members) <= 1:
            return 0.0
        magnitudes = [member.magnitude for member in self.members]
        return float(max(magnitudes) - min(magnitudes))

    def to_json(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "site_label": self.site_label,
            "muon_position": list(self.muon_position),
            "dipolar_T": list(self.dipolar),
            "lorentz_T": list(self.lorentz),
            "contact_T": list(self.contact),
            "demag_T": list(self.demag),
            "applied_T": list(self.applied),
            "total_T": list(self.total),
            "magnitude_T": self.magnitude,
        }
        if self.distortion is not None:
            payload["distortion_T"] = list(self.distortion)
        if self.calculation_parameters:
            payload["calculation_parameters"] = dict(self.calculation_parameters)
        if self.multiplicity != 1 or self.members:
            payload["multiplicity"] = int(self.multiplicity)
        if self.members:
            payload["members"] = [member.to_json() for member in self.members]
            if self.group_magnitude_spread > 1e-9:
                payload["group_mean_magnitude_T"] = self.group_mean_magnitude
        return payload

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> MagneticFieldResult:
        """Rebuild a result from :meth:`to_json` output; ``total_T`` and ``magnitude_T`` are derived."""

        distortion = payload.get("distortion_T")
        raw_applied = payload.get("applied_T")
        raw_parameters = payload.get("calculation_parameters")
        raw_members = payload.get("members")
        members: tuple[MagneticFieldGroupMember, ...] = ()
        if isinstance(raw_members, Sequence) and not isinstance(raw_members, (str, bytes)):
            members = tuple(
                MagneticFieldGroupMember.from_json(item)
                for item in raw_members
                if isinstance(item, Mapping)
            )
        multiplicity = _parse_multiplicity(
            payload.get("multiplicity"),
            default=len(members) if members else 1,
        )
        return cls(
            site_label=str(payload.get("site_label", "")),
            muon_position=_tuple3(payload["muon_position"]),
            dipolar=_tuple3(payload["dipolar_T"]),
            lorentz=_tuple3(payload["lorentz_T"]),
            contact=_tuple3(payload["contact_T"]),
            demag=_tuple3(payload["demag_T"]),
            applied=(0.0, 0.0, 0.0) if raw_applied is None else _tuple3(raw_applied),
            distortion=None if distortion is None else _tuple3(distortion),
            calculation_parameters=(
                dict(raw_parameters) if isinstance(raw_parameters, Mapping) else {}
            ),
            multiplicity=multiplicity,
            members=members,
        )


@dataclass(frozen=True, slots=True)
class DistributionConvergenceCheck:
    """How sensitive one sampled ``p(|B|)`` distribution is to one numerical setting.

    ``setting`` names the parameter checked (``phase_sample_count`` or
    ``histogram_bins``). For ``phase_sample_count``, ``metric`` is the largest
    difference between the cumulative distributions of ``|B|`` with the full
    sample set and with half of it (the Kolmogorov-Smirnov distance); for
    ``histogram_bins`` it is the mean number of samples per occupied bin.
    """

    setting: str
    label: str
    converged: bool
    metric: float
    message: str

    def to_json(self) -> dict[str, object]:
        return {
            "setting": self.setting,
            "label": self.label,
            "converged": bool(self.converged),
            "metric": float(self.metric),
            "message": self.message,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> DistributionConvergenceCheck:
        return cls(
            setting=str(payload.get("setting", "")),
            label=str(payload.get("label", "")),
            converged=bool(payload.get("converged", False)),
            metric=float(payload.get("metric", 0.0)),
            message=str(payload.get("message", "")),
        )


# Field terms of a distribution, in the order they are reported.
INTERNAL_DISTRIBUTION_FIELD_TERMS = ("dipolar", "lorentz", "contact", "demag")
DISTRIBUTION_FIELD_TERMS = (*INTERNAL_DISTRIBUTION_FIELD_TERMS, "applied")


@dataclass(frozen=True, slots=True)
class FieldTermStatistics:
    """Mean vector and RMS magnitude, in T, of one field term over the phase samples.

    The RMS is ``sqrt(<|B_term|^2>)``. For a helix the dipolar mean is near zero
    while every sample carries a large dipolar field; the RMS shows that size.
    """

    mean_T: tuple[float, float, float]
    rms_T: float

    def to_json(self) -> dict[str, object]:
        return {"mean_T": list(self.mean_T), "rms_T": float(self.rms_T)}

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> FieldTermStatistics:
        return cls(mean_T=_tuple3(payload["mean_T"]), rms_T=float(payload["rms_T"]))


@dataclass(frozen=True, slots=True)
class FieldHarmonicDecomposition:
    """Compact exact Fourier representation of one site's sampled field distribution.

    Each sample is evaluated as::

        offset_T
        + sum_j (cos(2 pi theta_j) * continuous_cos_T[j] + sin(2 pi theta_j) * continuous_sin_T[j])
        + sum_k (cos(2 pi psi_k) * listed_cos_T[k] + sin(2 pi psi_k) * listed_sin_T[k])

    where ``theta_j = phases_turns @ component_phase_coefficients[j]`` and
    ``psi_k = listed_phases_turns[:, k]``, both regenerated deterministically
    from ``calculation_parameters``.
    """

    offset_T: tuple[float, float, float]
    continuous_cos_T: np.ndarray
    continuous_sin_T: np.ndarray
    listed_cos_T: np.ndarray
    listed_sin_T: np.ndarray

    def to_json(self) -> dict[str, object]:
        return {
            "offset_T": list(self.offset_T),
            "continuous_cos_T": np.asarray(self.continuous_cos_T, dtype=float)
            .reshape(-1, 3)
            .tolist(),
            "continuous_sin_T": np.asarray(self.continuous_sin_T, dtype=float)
            .reshape(-1, 3)
            .tolist(),
            "listed_cos_T": np.asarray(self.listed_cos_T, dtype=float).reshape(-1, 3).tolist(),
            "listed_sin_T": np.asarray(self.listed_sin_T, dtype=float).reshape(-1, 3).tolist(),
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> FieldHarmonicDecomposition:
        if "offset_T" not in payload:
            raise ValueError("fields_T_harmonics is missing offset_T")
        try:
            offset = _tuple3(payload["offset_T"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"fields_T_harmonics offset_T is malformed: {exc}") from exc
        arrays = {}
        for key in ("continuous_cos_T", "continuous_sin_T", "listed_cos_T", "listed_sin_T"):
            if key not in payload:
                raise ValueError(f"fields_T_harmonics is missing {key}")
            raw = payload[key]
            try:
                arr = np.asarray(raw, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"fields_T_harmonics {key} is malformed: {exc}") from exc
            if arr.size == 0:
                arr = np.zeros((0, 3), dtype=float)
            elif arr.ndim != 2 or arr.shape[1] != 3:
                raise ValueError(
                    f"fields_T_harmonics {key} must have shape (n, 3), got {arr.shape}"
                )
            arrays[key] = arr
        if arrays["continuous_cos_T"].shape != arrays["continuous_sin_T"].shape:
            raise ValueError(
                "fields_T_harmonics continuous_cos_T and continuous_sin_T shapes differ"
            )
        if arrays["listed_cos_T"].shape != arrays["listed_sin_T"].shape:
            raise ValueError("fields_T_harmonics listed_cos_T and listed_sin_T shapes differ")
        return cls(
            offset_T=offset,
            continuous_cos_T=arrays["continuous_cos_T"],
            continuous_sin_T=arrays["continuous_sin_T"],
            listed_cos_T=arrays["listed_cos_T"],
            listed_sin_T=arrays["listed_sin_T"],
        )


#: Keys in ``calculation_parameters`` required to regenerate harmonic phase samples.
_HARMONIC_SAMPLING_KEYS: tuple[str, ...] = (
    "phase_sampling",
    "resolved_phase_sampling",
    "phase_sampling_seed",
    "phase_sample_count",
    "phase_basis_rlu",
    "component_phase_coefficients",
    "listed_phase_q_rlu",
    "listed_phase_max_period",
    "commensurate_max_period",
    "commensurate_tolerance",
)


def _sampling_parameters(params: Mapping[str, object]) -> dict[str, object]:
    return {key: params[key] for key in _HARMONIC_SAMPLING_KEYS if key in params}


def effective_distribution_member_parameters(
    parent_params: Mapping[str, object],
    member_params: Mapping[str, object],
) -> dict[str, object]:
    """Return effective ``calculation_parameters`` for one member, replacing sampling keys."""

    if not member_params:
        return dict(parent_params)
    merged = {
        key: value for key, value in parent_params.items() if key not in _HARMONIC_SAMPLING_KEYS
    }
    merged.update(member_params)
    return merged


@dataclass(frozen=True, slots=True)
class MagneticFieldDistributionMember:
    """One symmetry image (or weighted sub-group) inside a grouped distribution."""

    site_label: str
    muon_position: tuple[float, float, float]
    mean_T: tuple[float, float, float]
    std_T: tuple[float, float, float]
    total_rms_T: float | None = None
    terms: Mapping[str, FieldTermStatistics] = field(default_factory=dict)
    dipolar_lorentz: FieldTermStatistics | None = None
    fields_T_harmonics: FieldHarmonicDecomposition | None = None
    fields_T_factors: tuple[np.ndarray, np.ndarray] | None = None
    fields_T: np.ndarray | None = None
    calculation_parameters: Mapping[str, object] = field(default_factory=dict)
    multiplicity: int = 1

    def to_json(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "site_label": self.site_label,
            "muon_position": list(self.muon_position),
            "mean_T": list(self.mean_T),
            "std_T": list(self.std_T),
        }
        if self.total_rms_T is not None:
            payload["total_rms_T"] = float(self.total_rms_T)
        if self.terms:
            payload["terms"] = {name: term.to_json() for name, term in self.terms.items()}
        if self.dipolar_lorentz is not None:
            payload["dipolar_lorentz"] = self.dipolar_lorentz.to_json()
        if self.fields_T_harmonics is not None:
            payload["fields_T_harmonics"] = self.fields_T_harmonics.to_json()
        elif self.fields_T_factors is not None:
            continuous, listed = self.fields_T_factors
            payload["fields_T_factors"] = {
                "continuous_T": np.asarray(continuous, dtype=float).tolist(),
                "listed_T": np.asarray(listed, dtype=float).tolist(),
            }
        elif self.fields_T is not None and np.asarray(self.fields_T, dtype=float).size > 0:
            payload["fields_T"] = np.asarray(self.fields_T, dtype=float).tolist()
        if self.calculation_parameters:
            payload["calculation_parameters"] = dict(self.calculation_parameters)
        if self.multiplicity != 1:
            payload["multiplicity"] = int(self.multiplicity)
        return payload

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> MagneticFieldDistributionMember:
        harmonics = _field_harmonics_from_json(payload)
        factors = _field_factors_from_json(payload) if harmonics is None else None
        raw_fields = (
            payload.get("fields_T")
            if harmonics is None and factors is None and "fields_T" in payload
            else None
        )
        fields: np.ndarray | None = None
        if raw_fields is not None:
            arr = np.asarray(raw_fields, dtype=float)
            if arr.size > 0:
                if arr.ndim != 2 or arr.shape[1] != 3:
                    raise ValueError(f"member fields_T must have shape (n, 3), got {arr.shape}")
                fields = arr
        raw_params = payload.get("calculation_parameters")
        return cls(
            site_label=str(payload.get("site_label", "")),
            muon_position=_tuple3(payload.get("muon_position", (0.0, 0.0, 0.0))),
            mean_T=_tuple3(payload.get("mean_T", (0.0, 0.0, 0.0))),
            std_T=_tuple3(payload.get("std_T", (0.0, 0.0, 0.0))),
            total_rms_T=(
                None if payload.get("total_rms_T") is None else float(payload["total_rms_T"])
            ),
            terms=_terms_from_json(payload.get("terms")),
            dipolar_lorentz=_optional_term_from_json(payload.get("dipolar_lorentz")),
            fields_T_harmonics=harmonics,
            fields_T_factors=factors,
            fields_T=fields,
            calculation_parameters=dict(raw_params) if isinstance(raw_params, Mapping) else {},
            multiplicity=_parse_multiplicity(payload.get("multiplicity"), default=1),
        )


def distribution_member_fields(
    parent: MagneticFieldDistributionResult,
    member: MagneticFieldDistributionMember,
) -> np.ndarray | None:
    """Reconstruct ``(n, 3)`` field samples for one member of a grouped distribution, or ``None``."""

    if member.fields_T_harmonics is not None:
        params = effective_distribution_member_parameters(
            parent.calculation_parameters, member.calculation_parameters
        )
        return distribution_fields_from_json(
            {
                "fields_T_harmonics": member.fields_T_harmonics.to_json(),
                "calculation_parameters": params,
            }
        )
    if member.fields_T_factors is not None:
        return _expand_field_factors(*member.fields_T_factors)
    if member.fields_T is not None and np.asarray(member.fields_T, dtype=float).size > 0:
        return np.asarray(member.fields_T, dtype=float)
    return None


@dataclass(frozen=True, slots=True)
class CommensurateGroupSummary:
    """Direction-variation and group-mean summary for a grouped commensurate entry."""

    directions_vary: bool
    group_mean_magnitude_T: float | None


def summarize_commensurate_group(
    entry: MagneticFieldResult | Mapping[str, object],
    *,
    spread_tolerance_T: float = 1e-9,
) -> CommensurateGroupSummary:
    """Return direction variation and optional group mean ``|B|`` for a commensurate group."""

    if isinstance(entry, MagneticFieldResult):
        vectors = [member.total for member in entry.members]
        directions_vary = len(vectors) > 1 and field_directions_vary(vectors)
        mean_mag = (
            entry.group_mean_magnitude
            if entry.group_magnitude_spread > spread_tolerance_T
            else None
        )
        return CommensurateGroupSummary(
            directions_vary=directions_vary,
            group_mean_magnitude_T=mean_mag,
        )

    raw_members = entry.get("members")
    vectors_list: list[np.ndarray] = []
    member_mags: list[float] = []
    if isinstance(raw_members, Sequence) and not isinstance(raw_members, (str, bytes)):
        for member in raw_members:
            if isinstance(member, Mapping):
                vec = np.asarray(member.get("total_T", ()), dtype=float)
                if vec.shape == (3,) and np.all(np.isfinite(vec)):
                    vectors_list.append(vec)
                    member_mags.append(float(np.linalg.norm(vec)))
    directions_vary = len(vectors_list) > 1 and field_directions_vary(vectors_list)
    raw_group_mean = entry.get("group_mean_magnitude_T")
    mean_mag: float | None = None
    if isinstance(raw_group_mean, (int, float)) and not isinstance(raw_group_mean, bool):
        mean_mag = float(raw_group_mean)
    elif len(member_mags) > 1 and max(member_mags) - min(member_mags) > spread_tolerance_T:
        mean_mag = float(np.mean(member_mags))
    return CommensurateGroupSummary(
        directions_vary=directions_vary,
        group_mean_magnitude_T=mean_mag,
    )


def field_directions_vary(
    vectors: Sequence[Sequence[float]],
    *,
    cos_tolerance: float = 1e-6,
    zero_tolerance_T: float = 1e-12,
) -> bool:
    """Return whether 3D field vectors have differing unit directions (with zero-field handling).

    Parallel vectors of slightly different magnitudes return ``False``; antiparallel
    or non-collinear vectors (even with tiny magnitudes above ``zero_tolerance_T``)
    return ``True``; mixing zero and non-zero vectors returns ``True``; all-zero
    vectors return ``False``.
    """

    unit_vectors: list[np.ndarray] = []
    saw_zero = False
    for raw in vectors:
        vec = np.asarray(raw, dtype=float)
        if vec.shape != (3,) or not np.all(np.isfinite(vec)):
            continue
        norm = float(np.linalg.norm(vec))
        if norm <= zero_tolerance_T:
            saw_zero = True
        else:
            unit_vectors.append(vec / norm)
    if not unit_vectors:
        return False
    if saw_zero:
        return True
    ref = unit_vectors[0]
    return any(float(np.dot(unit, ref)) < 1.0 - cos_tolerance for unit in unit_vectors[1:])


@dataclass(frozen=True, slots=True)
class MagneticFieldDistributionResult:
    """Field distribution for an incommensurate magnetic structure.

    ``terms`` maps each name in :data:`DISTRIBUTION_FIELD_TERMS` (or
    :data:`INTERNAL_DISTRIBUTION_FIELD_TERMS`) to its
    statistics over the samples, and ``total_rms_T`` is the RMS of ``|B|``.
    ``applied_T`` and ``demag_T`` are the constant applied and demagnetizing
    vectors included in every row of ``fields_T``. ``dipolar_lorentz`` is the
    statistics of the dipolar and Lorentz terms summed sample by sample: for a
    modulated structure (``calculation_parameters["modulated"]``) only that sum
    is independent of the sphere radius. A result saved before the breakdown
    existed has empty ``terms`` and ``None`` for the rest.

    ``fields_T_harmonics`` stores the compact Fourier harmonic coefficients
    from which ``fields_T`` is evaluated bit for bit on load using the
    deterministic phase-sampling metadata in ``calculation_parameters``. Legacy
    ``fields_T_factors`` and raw ``fields_T`` payloads remain readable through
    :func:`distribution_fields_from_json`.

    ``multiplicity`` is the count of symmetry images sharing this ``|B|``
    distribution (``1`` for an ungrouped result), and ``members`` holds each
    member image's metadata and compact harmonics.
    """

    site_label: str
    muon_position: tuple[float, float, float]
    fields_T: np.ndarray
    histogram_centres_T: np.ndarray
    histogram_counts: np.ndarray
    calculation_parameters: dict[str, object] = field(default_factory=dict)
    convergence: tuple[DistributionConvergenceCheck, ...] = ()
    terms: Mapping[str, FieldTermStatistics] = field(default_factory=dict)
    total_rms_T: float | None = None
    applied_T: tuple[float, float, float] | None = None
    demag_T: tuple[float, float, float] | None = None
    dipolar_lorentz: FieldTermStatistics | None = None
    fields_T_factors: tuple[np.ndarray, np.ndarray] | None = None
    fields_T_harmonics: FieldHarmonicDecomposition | None = None
    multiplicity: int = 1
    members: tuple[MagneticFieldDistributionMember, ...] = ()

    @property
    def magnitudes_T(self) -> np.ndarray:
        return np.linalg.norm(self.fields_T, axis=1)

    def to_json(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "site_label": self.site_label,
            "muon_position": list(self.muon_position),
            **_fields_payload(self.fields_T, self.fields_T_factors, self.fields_T_harmonics),
            "histogram_centres_T": np.asarray(self.histogram_centres_T, dtype=float).tolist(),
            "histogram_counts": np.asarray(self.histogram_counts, dtype=float).tolist(),
            "mean_T": np.mean(self.fields_T, axis=0).tolist(),
            "std_T": np.std(self.fields_T, axis=0).tolist(),
            "calculation_parameters": dict(self.calculation_parameters),
            "convergence": [check.to_json() for check in self.convergence],
        }
        if self.terms:
            payload["terms"] = {name: term.to_json() for name, term in self.terms.items()}
        if self.total_rms_T is not None:
            payload["total_rms_T"] = float(self.total_rms_T)
        if self.applied_T is not None:
            payload["applied_T"] = list(self.applied_T)
        if self.demag_T is not None:
            payload["demag_T"] = list(self.demag_T)
        if self.dipolar_lorentz is not None:
            payload["dipolar_lorentz"] = self.dipolar_lorentz.to_json()
        if self.multiplicity != 1 or self.members:
            payload["multiplicity"] = int(self.multiplicity)
        if self.members:
            payload["members"] = [member.to_json() for member in self.members]
        return payload

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> MagneticFieldDistributionResult:
        """Rebuild a result from :meth:`to_json` output, including one saved without a breakdown."""

        harmonics = _field_harmonics_from_json(payload)
        factors = _field_factors_from_json(payload)
        fields = distribution_fields_from_json(payload)
        terms = _terms_from_json(payload.get("terms"))
        raw_parameters = payload.get("calculation_parameters")
        raw_checks = payload.get("convergence")
        raw_members = payload.get("members")
        members: tuple[MagneticFieldDistributionMember, ...] = ()
        if isinstance(raw_members, Sequence) and not isinstance(raw_members, (str, bytes)):
            members = tuple(
                MagneticFieldDistributionMember.from_json(item)
                for item in raw_members
                if isinstance(item, Mapping)
            )
        multiplicity = _parse_multiplicity(
            payload.get("multiplicity"),
            default=len(members) if members else 1,
        )
        return cls(
            site_label=str(payload.get("site_label", "")),
            muon_position=_tuple3(payload.get("muon_position", (0.0, 0.0, 0.0))),
            fields_T=fields,
            histogram_centres_T=np.asarray(payload.get("histogram_centres_T", []), dtype=float),
            histogram_counts=np.asarray(payload.get("histogram_counts", []), dtype=float),
            calculation_parameters=(
                dict(raw_parameters) if isinstance(raw_parameters, Mapping) else {}
            ),
            convergence=tuple(
                DistributionConvergenceCheck.from_json(check)
                for check in (raw_checks if isinstance(raw_checks, Sequence) else ())
                if isinstance(check, Mapping)
            ),
            terms=terms,
            total_rms_T=(
                None if payload.get("total_rms_T") is None else float(payload["total_rms_T"])
            ),
            applied_T=None if payload.get("applied_T") is None else _tuple3(payload["applied_T"]),
            demag_T=None if payload.get("demag_T") is None else _tuple3(payload["demag_T"]),
            dipolar_lorentz=_optional_term_from_json(payload.get("dipolar_lorentz")),
            fields_T_factors=factors,
            fields_T_harmonics=harmonics,
            multiplicity=multiplicity,
            members=members,
        )


def _fields_payload(
    fields: np.ndarray,
    factors: tuple[np.ndarray, np.ndarray] | None,
    harmonics: FieldHarmonicDecomposition | None = None,
) -> dict[str, object]:
    if harmonics is not None:
        return {"fields_T_harmonics": harmonics.to_json()}
    if factors is None:
        return {"fields_T": np.asarray(fields, dtype=float).tolist()}
    continuous, listed = factors
    return {
        "fields_T_factors": {
            "continuous_T": np.asarray(continuous, dtype=float).tolist(),
            "listed_T": np.asarray(listed, dtype=float).tolist(),
        }
    }


def _field_harmonics_from_json(payload: Mapping[str, Any]) -> FieldHarmonicDecomposition | None:
    raw = payload.get("fields_T_harmonics")
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("fields_T_harmonics must be a mapping")
    return FieldHarmonicDecomposition.from_json(raw)


def _field_factors_from_json(payload: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    raw = payload.get("fields_T_factors")
    if raw is None:
        return None
    if not isinstance(raw, Mapping) or "continuous_T" not in raw or "listed_T" not in raw:
        raise ValueError("fields_T_factors must hold continuous_T and listed_T")
    continuous = np.asarray(raw["continuous_T"], dtype=float)
    listed = np.asarray(raw["listed_T"], dtype=float)
    for name, rows in (("continuous_T", continuous), ("listed_T", listed)):
        if rows.ndim != 2 or rows.shape[1] != 3 or rows.shape[0] == 0:
            raise ValueError(f"fields_T_factors {name} must have shape (n, 3), got {rows.shape}")
    return continuous, listed


def _expand_field_factors(continuous: np.ndarray, listed: np.ndarray) -> np.ndarray:
    """Return ``continuous[i] + listed[k]`` for every pair, the listed rows varying fastest."""

    return np.repeat(continuous, listed.shape[0], axis=0) + np.tile(
        listed, (continuous.shape[0], 1)
    )


def _evaluate_harmonic_fields(
    harmonics: FieldHarmonicDecomposition,
    phases_turns: np.ndarray,
    component_phase_coefficients: np.ndarray,
    listed_phases_turns: np.ndarray,
) -> np.ndarray:
    """Evaluate exact fields from harmonic coefficients and sampled phases in turns.

    Uses an explicit fixed-order float64 elementwise accumulation rather than BLAS
    matrix multiplication so reconstructed fields are bit-for-bit identical on the
    same platform/math runtime and deterministic to float64 machine precision
    (``< 1e-15 T``) across CPU/libm math dispatches.
    """

    sample_count = int(phases_turns.shape[0])
    total = np.broadcast_to(
        np.asarray(harmonics.offset_T, dtype=np.float64), (sample_count, 3)
    ).copy()
    n_dim = int(phases_turns.shape[1]) if phases_turns.ndim == 2 else 0
    two_pi = 2.0 * np.pi
    for comp_idx in range(harmonics.continuous_cos_T.shape[0]):
        phase = np.zeros(sample_count, dtype=np.float64)
        coeffs = component_phase_coefficients[comp_idx]
        for axis in range(n_dim):
            coeff = float(coeffs[axis])
            if coeff != 0.0:
                phase += coeff * phases_turns[:, axis]
        angles = two_pi * phase
        total += np.cos(angles)[:, np.newaxis] * harmonics.continuous_cos_T[comp_idx]
        total += np.sin(angles)[:, np.newaxis] * harmonics.continuous_sin_T[comp_idx]
    for listed_idx in range(harmonics.listed_cos_T.shape[0]):
        angles = two_pi * listed_phases_turns[:, listed_idx]
        total += np.cos(angles)[:, np.newaxis] * harmonics.listed_cos_T[listed_idx]
        total += np.sin(angles)[:, np.newaxis] * harmonics.listed_sin_T[listed_idx]
    return total


def distribution_fields_from_json(payload: Mapping[str, Any]) -> np.ndarray:
    """Return the sampled fields, shape ``(n, 3)``, of a saved distribution entry.

    Supports compact harmonic entries (``fields_T_harmonics``), legacy
    factorised entries (``fields_T_factors``) and legacy raw ``fields_T`` arrays,
    rebuilding every sample bit for bit on the same math runtime and to float64
    machine precision across platforms. Raises :class:`ValueError` for a
    malformed entry.
    """

    harmonics = _field_harmonics_from_json(payload)
    if harmonics is not None:
        raw_params = payload.get("calculation_parameters")
        if not isinstance(raw_params, Mapping):
            raise ValueError("fields_T_harmonics requires calculation_parameters")
        _sample_count, n_continuous, n_listed = _validate_phase_sampling_params(
            raw_params, max_sample_count=MAX_HARMONIC_SAMPLE_COUNT
        )
        if harmonics.continuous_cos_T.shape[0] != n_continuous:
            raise ValueError(
                "fields_T_harmonics continuous component count does not match "
                "component_phase_coefficients"
            )
        if harmonics.listed_cos_T.shape[0] != n_listed:
            raise ValueError(
                "fields_T_harmonics listed component count does not match listed_phase_q_rlu"
            )
        regenerated = _regenerate_phase_samples_from_params(
            raw_params, max_sample_count=MAX_HARMONIC_SAMPLE_COUNT
        )
        return _evaluate_harmonic_fields(
            harmonics,
            regenerated.phases_turns,
            regenerated.component_phase_coefficients,
            regenerated.listed_phases_turns,
        )
    factors = _field_factors_from_json(payload)
    if factors is not None:
        return _expand_field_factors(*factors)
    fields = np.asarray(payload.get("fields_T", []), dtype=float)
    if fields.size == 0:
        return np.zeros((0, 3), dtype=float)
    if fields.ndim != 2 or fields.shape[1] != 3:
        raise ValueError(f"fields_T must have shape (n, 3), got {fields.shape}")
    return fields


def distribution_has_samples(payload: Mapping[str, Any]) -> bool:
    """Return whether a saved distribution entry holds valid samples without expanding large arrays."""

    if "fields_T_harmonics" in payload:
        try:
            harmonics = _field_harmonics_from_json(payload)
            raw_params = payload.get("calculation_parameters")
            if harmonics is None or not isinstance(raw_params, Mapping):
                return False
            sample_count, n_continuous, n_listed = _validate_phase_sampling_params(
                raw_params, max_sample_count=MAX_HARMONIC_SAMPLE_COUNT
            )
            return (
                sample_count > 0
                and harmonics.continuous_cos_T.shape[0] == n_continuous
                and harmonics.listed_cos_T.shape[0] == n_listed
            )
        except (MagneticFieldError, TypeError, ValueError):
            return False
    if "fields_T_factors" in payload:
        try:
            factors = _field_factors_from_json(payload)
            return factors is not None and factors[0].shape[0] * factors[1].shape[0] > 0
        except (TypeError, ValueError):
            return False
    if "fields_T" not in payload or not (
        isinstance(payload["fields_T"], list) and payload["fields_T"]
    ):
        return False
    try:
        return distribution_fields_from_json(payload).shape[0] > 0
    except (TypeError, ValueError):
        return False


def _optional_term_from_json(raw_term: object) -> FieldTermStatistics | None:
    if not isinstance(raw_term, Mapping):
        return None
    try:
        return FieldTermStatistics.from_json(raw_term)
    except (KeyError, TypeError, ValueError):
        return None


def _terms_from_json(raw_terms: object) -> dict[str, FieldTermStatistics]:
    """Return the saved term statistics, or none unless every term is present and well formed.

    Accepts both internal-only breakdowns (:data:`INTERNAL_DISTRIBUTION_FIELD_TERMS`)
    and breakdowns including ``applied`` (:data:`DISTRIBUTION_FIELD_TERMS`).
    A partial breakdown would not sum to the total, so a missing, unknown or
    malformed term drops it whole and the result reads as one saved without a
    breakdown.
    """

    if not isinstance(raw_terms, Mapping):
        return {}
    keys = set(raw_terms)
    if keys == set(DISTRIBUTION_FIELD_TERMS):
        order: tuple[str, ...] = DISTRIBUTION_FIELD_TERMS
    elif keys == set(INTERNAL_DISTRIBUTION_FIELD_TERMS):
        order = INTERNAL_DISTRIBUTION_FIELD_TERMS
    else:
        return {}
    try:
        return {name: FieldTermStatistics.from_json(raw_terms[name]) for name in order}
    except (KeyError, TypeError, ValueError):
        return {}


@dataclass(frozen=True, slots=True)
class RegeneratedPhaseSamples:
    """The phase sampling of a distribution, rebuilt from its calculation parameters.

    ``phases_turns`` has shape ``(n_samples, n_active_q)``: each row is one
    sampled phase per independent incommensurate wavevector, in turns.
    ``component_phase_coefficients`` has one row per backend component, giving
    the phase of that component's lookup table as a combination of those phases.
    ``listed_phases_turns`` has shape ``(n_samples, n_listed)``: the exact phase
    ``q . T`` of each component in ``listed_phase_q_rlu`` at each sample.
    """

    phases_turns: np.ndarray
    component_phase_coefficients: np.ndarray
    listed_phases_turns: np.ndarray


def regenerate_phase_samples(
    result: MagneticFieldDistributionResult,
) -> RegeneratedPhaseSamples:
    """Rebuild the phase samples a distribution was evaluated at, bit for bit.

    A grid is a function of the sample count, the number of independent
    wavevectors and the listed wavevectors; scrambled Sobol and legacy Monte Carlo
    samples come from the recorded ``phase_sampling_seed``. Raises
    :class:`MagneticFieldError` for a result saved before the seed and phase
    coefficients were recorded.
    """

    return _regenerate_phase_samples_from_params(result.calculation_parameters)


def _validate_phase_sampling_params(
    params: Mapping[str, Any],
    *,
    max_sample_count: int | None = None,
) -> tuple[int, int, int]:
    """Validate phase-sampling metadata without generating large arrays.

    Returns ``(sample_count, n_continuous, n_listed)``. When ``max_sample_count``
    is provided (compact ``fields_T_harmonics`` payloads), rejects sample counts
    above that budget before allocation; legacy ``regenerate_phase_samples`` calls
    leave ``max_sample_count`` unbounded. Grid geometry and seed validity are
    checked here so :func:`distribution_has_samples` and
    :func:`_regenerate_phase_samples_from_params` agree.
    """

    if "phase_sampling_seed" not in params or "component_phase_coefficients" not in params:
        raise MagneticFieldError(
            "this distribution was saved without its phase sampling; recalculate it"
        )
    sampling = (
        str(params.get("resolved_phase_sampling", params.get("phase_sampling", ""))).strip().lower()
    )
    if sampling not in {"grid", "sobol", "montecarlo", "monte_carlo", "random"}:
        raise MagneticFieldError(f"unknown phase sampling method {sampling!r}")
    try:
        n_dim = len(params.get("phase_basis_rlu") or [])
        if max_sample_count is not None and n_dim > MAX_HARMONIC_PHASE_DIM:
            raise ValueError(f"phase dimension {n_dim} exceeds maximum {MAX_HARMONIC_PHASE_DIM}")
        raw_coefficients = list(params["component_phase_coefficients"])
        coefficients = np.asarray(raw_coefficients, dtype=float).reshape(
            len(raw_coefficients), n_dim
        )
        raw_count = params["phase_sample_count"]
        if isinstance(raw_count, bool):
            raise ValueError("phase_sample_count must be an integer")
        sample_count = int(raw_count)
        if sample_count < 1:
            raise ValueError("phase_sample_count must be positive")
        if max_sample_count is not None and sample_count > max_sample_count:
            raise ValueError(
                f"phase_sample_count {sample_count} exceeds maximum {max_sample_count}"
            )
        rationals = _listed_phase_rationals(params)
        if not rationals and n_dim == 0:
            if sample_count != 1:
                raise ValueError(
                    f"{sample_count} samples do not match a zero-dimensional phase space"
                )
        elif sampling == "grid":
            if not rationals:
                set_count = 1
            else:
                sets = _listed_phase_sets(rationals, limit=max(sample_count, 1))
                if sets is None or len(sets) == 0:
                    raise ValueError(
                        f"{sample_count} grid samples do not match the listed phase sets"
                    )
                set_count = len(sets)
            if sample_count % set_count != 0:
                raise ValueError(
                    f"{sample_count} grid samples do not form a {n_dim}-dimensional phase grid"
                )
            points = sample_count // set_count
            if n_dim == 0:
                if points != 1:
                    raise ValueError(
                        f"{sample_count} grid samples do not match the {set_count} listed phase sets"
                    )
            else:
                axis_count = int(round(points ** (1.0 / n_dim)))
                if axis_count < 1 or axis_count**n_dim != points:
                    raise ValueError(
                        f"{sample_count} grid samples do not form a {n_dim}-dimensional phase grid"
                    )
        else:
            raw_seed = params["phase_sampling_seed"]
            if raw_seed is None or isinstance(raw_seed, bool):
                raise ValueError("phase_sampling_seed is required")
            int(raw_seed)
    except MagneticFieldError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise MagneticFieldError(f"this distribution's phase sampling is malformed: {exc}") from exc
    return sample_count, coefficients.shape[0], len(rationals)


def _regenerate_phase_samples_from_params(
    params: Mapping[str, Any],
    *,
    max_sample_count: int | None = None,
) -> RegeneratedPhaseSamples:
    _validate_phase_sampling_params(params, max_sample_count=max_sample_count)
    sampling = (
        str(params.get("resolved_phase_sampling", params.get("phase_sampling", ""))).strip().lower()
    )
    grid = sampling == "grid"
    n_dim = len(params.get("phase_basis_rlu") or [])
    raw_coefficients = list(params["component_phase_coefficients"])
    coefficients = np.asarray(raw_coefficients, dtype=float).reshape(len(raw_coefficients), n_dim)
    sample_count = int(params["phase_sample_count"])
    rationals = _listed_phase_rationals(params)
    seed = None if grid or (n_dim == 0 and not rationals) else int(params["phase_sampling_seed"])
    if not rationals and n_dim == 0:
        phases = np.zeros((1, 0), dtype=float)
        listed = np.zeros((1, 0), dtype=float)
    elif grid:
        sets = (
            np.zeros((1, 0), dtype=float)
            if not rationals
            else _listed_phase_sets(rationals, limit=max(sample_count, 1))
        )
        points = sample_count // len(sets) if sets is not None and len(sets) else 0
        axis_count = int(round(points ** (1.0 / n_dim))) if n_dim else 1
        if sets is None or points * len(sets) != sample_count or axis_count**n_dim != points:
            raise MagneticFieldError(
                f"{sample_count} grid samples do not form a {n_dim}-dimensional phase grid"
            )
        continuous = _phase_grid(axis_count, n_dim) if n_dim else np.zeros((1, 0), dtype=float)
        phases, listed = _grid_with_listed_sets(continuous, sets)
    elif sampling == "sobol":
        phases, listed = _sobol_phase_samples(int(seed), sample_count, n_dim, rationals)
    elif sampling in {"montecarlo", "monte_carlo", "random"}:
        phases, listed = _monte_carlo_phase_samples(int(seed), sample_count, n_dim, rationals)
    else:
        raise MagneticFieldError(f"unknown phase sampling method {sampling!r}")
    return RegeneratedPhaseSamples(
        phases_turns=phases, component_phase_coefficients=coefficients, listed_phases_turns=listed
    )


def _listed_phase_rationals(params: Mapping[str, Any]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the exact wavevectors of a distribution's listed components, from its parameters."""

    raw_listed = params.get("listed_phase_q_rlu") or []
    if not raw_listed:
        return []
    raw_max_period = params.get(
        "listed_phase_max_period",
        params.get("commensurate_max_period", MAX_LISTED_TRANSLATION_PERIOD),
    )
    if isinstance(raw_max_period, bool):
        raise MagneticFieldError("listed_phase_max_period must be an integer")
    max_period = int(raw_max_period)
    if max_period < 1 or max_period > _MAX_RATIONAL_LOCKED_PERIOD:
        raise MagneticFieldError(
            f"listed_phase_max_period {max_period} is outside 1..{_MAX_RATIONAL_LOCKED_PERIOD}"
        )
    rationals = []
    for q_rlu in raw_listed:
        rational = _rational_propagation_vector(
            q_rlu,
            tolerance=float(params.get("commensurate_tolerance", 1e-8)),
            max_period=max_period,
        )
        if rational is None:
            raise MagneticFieldError(
                f"listed wavevector {list(q_rlu)} has no period up to the recorded maximum"
            )
        rationals.append(rational)
    return rationals


@dataclass(frozen=True, slots=True)
class DipolarTensorResult:
    """One dipolar tensor result in T/mu_B."""

    site_label: str
    muon_position: tuple[float, float, float]
    tensor_T_per_muB: tuple[
        tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]
    ]

    def to_json(self) -> dict[str, object]:
        return {
            "site_label": self.site_label,
            "muon_position": list(self.muon_position),
            "dipolar_tensor_T_per_muB": [list(row) for row in self.tensor_T_per_muB],
        }


def assigned_magnetic_atom_indices(
    structure: Structure,
    model: MagneticStructureModel,
) -> tuple[int, ...]:
    """Return unit-cell atom indices targeted by enabled, non-zero magnetic components."""

    atom_indices: set[int] = set()
    for component in model.components:
        if not component.enabled or not component.terms:
            continue
        if all(np.allclose(term.coefficient.to_array(), 0.0) for term in component.terms):
            continue
        atom_indices.update(resolve_atom_selector(structure, component.selector))
    return tuple(sorted(atom_indices))


def is_commensurate_propagation_vector(
    k_rlu: Sequence[float],
    *,
    tolerance: float = 1e-8,
    max_period: int = MAX_LISTED_TRANSLATION_PERIOD,
) -> bool:
    """Return whether a propagation vector is commensurate within a bounded period."""

    k = _as_vector(k_rlu, "k_rlu")
    for period in range(1, int(max_period) + 1):
        values = period * k
        if np.all(np.abs(values - np.rint(values)) <= float(tolerance)):
            return True
    return False


def classify_magnetic_model(
    structure: Structure,
    model: MagneticStructureModel,
    *,
    tolerance: float = 1e-8,
    max_period: int = MAX_LISTED_TRANSLATION_PERIOD,
) -> str:
    """Classify a model as commensurate or incommensurate.

    A period above ``max_period`` counts as incommensurate, whether or not ``q`` is a fraction,
    because it is sampled as a distribution rather than listed. So does an order whose
    wavevectors together give more than :data:`MAX_LISTED_TRANSLATIONS` distinct sets of phases,
    such as three independent ones of period 9.
    """

    models = get_muesr_model_data(structure, model, merge_equivalent_k=False)
    if not models:
        raise MagneticFieldError("magnetic structure has no non-zero Fourier components")
    rationals = [
        _rational_propagation_vector(m.k_rlu, tolerance=tolerance, max_period=max_period)
        if is_commensurate_propagation_vector(m.k_rlu, tolerance=tolerance, max_period=max_period)
        else None
        for m in models
    ]
    if any(rational is None for rational in rationals):
        return "incommensurate"
    if _distinct_phase_translations(rationals, limit=MAX_LISTED_TRANSLATIONS) is None:
        return "incommensurate"
    return "commensurate"


def has_short_period_modulation(
    model: MagneticStructureModel,
    *,
    tolerance: float = 1e-8,
    max_period: int = MAX_LISTED_TRANSLATION_PERIOD,
) -> bool:
    """Return whether an enabled, non-zero term of ``model`` has ``q != 0`` of period up to ``max_period``.

    In a distribution such a term is sampled at the phases its translations take
    (:func:`calculate_incommensurate_field_distributions`). The model needs no host: the
    wavevector of a term is its combination of the model's q-basis rows.
    """

    for component in enabled_magnetic_components(model):
        for term in component.terms:
            if not np.any(term.coefficient.to_array()):
                continue
            q_rlu = model.q_coeff_to_rlu(term.q_coeff)
            if not _is_uniform_wavevector(q_rlu) and is_commensurate_propagation_vector(
                q_rlu, tolerance=tolerance, max_period=max_period
            ):
                return True
    return False


def has_reciprocal_phase_aliases(
    model: MagneticStructureModel,
    *,
    tolerance: float = 1e-8,
    max_period: int = MAX_LISTED_TRANSLATION_PERIOD,
) -> bool:
    """Return whether long-period terms share a signed q modulo a nonzero reciprocal vector.

    Such terms share a translation phase, including when they depend on another phase axis.
    This detects distributions that need the reciprocal phase-basis correction.
    """

    vectors = [
        model.q_coeff_to_rlu(term.q_coeff)
        for component in enabled_magnetic_components(model)
        for term in component.terms
        if np.any(term.coefficient.to_array())
    ]
    vectors = [
        q
        for q in vectors
        if not is_commensurate_propagation_vector(q, tolerance=tolerance, max_period=max_period)
    ]
    return any(
        not np.allclose(original, representative, atol=float(tolerance), rtol=0.0)
        for original, representative in zip(
            vectors,
            _reciprocal_phase_representatives(vectors, tolerance=tolerance, max_period=max_period),
            strict=True,
        )
    )


#: Default value of deprecated ``MagneticFieldOptions.equivalent_tolerance`` (fractional).
_DEFAULT_EQUIVALENT_TOLERANCE = 1e-3


def _mod1_position(position: Sequence[float]) -> np.ndarray:
    """Wrap fractional coordinates into ``[0, 1)`` without cell-face snapping.

    Uses ``1e-12`` only to fold IEEE-754 wrap-around roundoff (such as ``-1e-16 % 1``)
    back to ``0.0`` while keeping physical near-face coordinates (e.g. ``-5e-7``)
    unsnapped so orbit generation commutes with centring translations.
    """

    return np.asarray(
        wrap_fractional(np.asarray(position, dtype=float).reshape(3), snap_tolerance=1e-12),
        dtype=float,
    )


def _orbit_position_key(
    position: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    return (
        (round(float(position[0]), 8), round(float(position[1]), 8), round(float(position[2]), 8)),
        position,
    )


def _equivalent_muon_site_images(
    structure: Structure,
    muon_position: Sequence[float],
    *,
    merge_tolerance_ang: float = ORBIT_MERGE_TOLERANCE_ANG,
) -> tuple[tuple[tuple[float, float, float], np.ndarray, np.ndarray], ...]:
    """Return ``(position, rotation, translation)`` for each canonical merged orbit image.

    Wraps inputs and symmetry images modulo 1 without cell-face snapping so
    orbit generation commutes with centring translations and preserves exact
    ``op(mu) == target (mod Z^3)``. Single-linkage connected components within
    ``merge_tolerance_ang`` Å each select their lexicographically smallest
    wrapped fractional coordinate, and all components are sorted by that same
    canonical key so coordinates, order and labels are strictly invariant to
    which symmetry image was supplied.
    """

    tol = float(merge_tolerance_ang)
    if not math.isfinite(tol) or tol < 0.0:
        raise MagneticFieldError("merge_tolerance_ang must be finite and ≥ 0")
    mu = _mod1_position(muon_position)
    cell = spglib_cell(structure)
    if cell is None:
        raise MagneticFieldError(
            "spglib could not determine symmetry operations: a species is not an element"
        )
    operations = symmetry_operations(cell, symprec=SYMMETRY_TOLERANCE_ANG)
    if operations is None:
        raise MagneticFieldError("spglib could not determine symmetry operations")
    rotations, translations = operations
    raw_images = operation_images(mu, rotations, translations)

    # Deduplicate exact wrapped positions while preserving each position's generating (R, t).
    unique_entries: dict[tuple[float, float, float], tuple[np.ndarray, np.ndarray]] = {
        _tuple3(mu): (np.eye(3, dtype=float), np.zeros(3, dtype=float))
    }
    for image, rot, trans in zip(raw_images, rotations, translations, strict=True):
        wrapped = _tuple3(_mod1_position(image))
        if wrapped not in unique_entries:
            unique_entries[wrapped] = (
                np.asarray(rot, dtype=float),
                np.asarray(trans, dtype=float),
            )
    unique_raw = list(unique_entries.keys())
    if len(unique_raw) <= 1:
        pos = unique_raw[0]
        rot, trans = unique_entries[pos]
        return ((pos, rot, trans),)

    lattice = structure.lattice_vectors
    distances = nearest_image_distance_matrix(unique_raw, unique_raw, lattice)
    effective_tol = max(tol, 1e-12)
    within = distances <= effective_tol
    tie_slack = abs(effective_tol) * NEAR_TIE_RTOL
    for left, right in np.argwhere(np.abs(distances - effective_tol) <= tie_slack):
        if left < right:
            close = (
                nearest_image_distance(unique_raw[left], unique_raw[right], lattice)
                <= effective_tol
            )
            within[left, right] = close
            within[right, left] = close
    within |= within.T

    visited = [False] * len(unique_raw)
    representatives: list[tuple[tuple[float, float, float], np.ndarray, np.ndarray]] = []
    for start in range(len(unique_raw)):
        if visited[start]:
            continue
        queue = deque([start])
        visited[start] = True
        component: list[tuple[float, float, float]] = []
        while queue:
            current = queue.popleft()
            component.append(unique_raw[current])
            for neighbour in np.flatnonzero(within[current]):
                idx = int(neighbour)
                if not visited[idx]:
                    visited[idx] = True
                    queue.append(idx)
        chosen = min(component, key=_orbit_position_key)
        rot, trans = unique_entries[chosen]
        representatives.append((chosen, rot, trans))
    representatives.sort(key=lambda entry: _orbit_position_key(entry[0]))
    return tuple(representatives)


def _equivalent_muon_site_images_fractional(
    structure: Structure,
    muon_position: Sequence[float],
    *,
    tolerance: float,
) -> tuple[tuple[tuple[float, float, float], np.ndarray, np.ndarray], ...]:
    """Legacy fractional-tolerance orbit deduplication carrying generating ``(R, t)``."""

    tol = float(tolerance)
    if not math.isfinite(tol) or tol < 0.0:
        raise MagneticFieldError("equivalent_tolerance must be finite and ≥ 0")
    mu = _mod1_position(muon_position)
    cell = spglib_cell(structure)
    if cell is None:
        raise MagneticFieldError(
            "spglib could not determine symmetry operations: a species is not an element"
        )
    operations = symmetry_operations(cell, symprec=SYMMETRY_TOLERANCE_ANG)
    if operations is None:
        raise MagneticFieldError("spglib could not determine symmetry operations")
    rotations, translations = operations
    raw_images = operation_images(mu, rotations, translations)
    unique_entries: dict[tuple[float, float, float], tuple[np.ndarray, np.ndarray]] = {
        _tuple3(mu): (np.eye(3, dtype=float), np.zeros(3, dtype=float))
    }
    for image, rot, trans in zip(raw_images, rotations, translations, strict=True):
        wrapped = _tuple3(_mod1_position(image))
        if wrapped not in unique_entries:
            unique_entries[wrapped] = (
                np.asarray(rot, dtype=float),
                np.asarray(trans, dtype=float),
            )
    unique_raw = list(unique_entries.keys())
    if len(unique_raw) <= 1:
        pos = unique_raw[0]
        rot, trans = unique_entries[pos]
        return ((pos, rot, trans),)
    coords = np.asarray(unique_raw, dtype=float)
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    diff -= np.round(diff)
    frac_dist = np.linalg.norm(diff, axis=2)
    within = frac_dist <= max(tol, 1e-12)
    within |= within.T
    visited = [False] * len(unique_raw)
    representatives: list[tuple[tuple[float, float, float], np.ndarray, np.ndarray]] = []
    for start in range(len(unique_raw)):
        if visited[start]:
            continue
        queue = deque([start])
        visited[start] = True
        component: list[tuple[float, float, float]] = []
        while queue:
            current = queue.popleft()
            component.append(unique_raw[current])
            for neighbour in np.flatnonzero(within[current]):
                idx = int(neighbour)
                if not visited[idx]:
                    visited[idx] = True
                    queue.append(idx)
        chosen = min(component, key=_orbit_position_key)
        rot, trans = unique_entries[chosen]
        representatives.append((chosen, rot, trans))
    representatives.sort(key=lambda entry: _orbit_position_key(entry[0]))
    return tuple(representatives)


def find_equivalent_muon_sites(
    structure: Structure,
    muon_position: Sequence[float],
    *,
    merge_tolerance_ang: float | None = None,
    tolerance: float | None = None,
) -> tuple[tuple[float, float, float], ...]:
    """Return unique symmetry-equivalent fractional muon positions.

    Images closer than ``merge_tolerance_ang`` (nearest-image Cartesian distance,
    default :data:`ORBIT_MERGE_TOLERANCE_ANG` = ``0.05`` Å) are merged via
    single-linkage connected components without snapping onto special positions.
    Each component selects a starting-image-independent canonical representative
    (its lexicographically smallest wrapped fractional coordinate), so both the
    orbit size and every returned coordinate are invariant to which symmetry
    image was supplied.

    The legacy ``tolerance`` keyword (fractional-coordinate distance) is
    deprecated and retained only for backward compatibility; pass
    ``merge_tolerance_ang`` instead.
    """

    if tolerance is not None:
        if merge_tolerance_ang is not None:
            raise MagneticFieldError(
                "specify merge_tolerance_ang or deprecated fractional tolerance, not both"
            )
        frac_tol = float(tolerance)
        if not math.isfinite(frac_tol) or frac_tol < 0.0:
            raise MagneticFieldError("tolerance must be finite and ≥ 0")
        warnings.warn(
            "The tolerance keyword of find_equivalent_muon_sites is deprecated; "
            "use merge_tolerance_ang (in Å) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        mu = _muon_home_cell_position(muon_position)
        cell = spglib_cell(structure)
        if cell is None:
            raise MagneticFieldError(
                "spglib could not determine symmetry operations: a species is not an element"
            )
        operations = symmetry_operations(cell, symprec=SYMMETRY_TOLERANCE_ANG)
        if operations is None:
            raise MagneticFieldError("spglib could not determine symmetry operations")
        unique = symmetry_orbit(mu, operations, lattice_vectors=None, tolerance=frac_tol)
        return tuple(_tuple3(_muon_home_cell_position(value)) for value in unique)

    effective_tol = (
        ORBIT_MERGE_TOLERANCE_ANG if merge_tolerance_ang is None else merge_tolerance_ang
    )
    return tuple(
        position
        for position, _rot, _trans in _equivalent_muon_site_images(
            structure, muon_position, merge_tolerance_ang=float(effective_tol)
        )
    )


def _strip_orbit_suffix(label: str) -> str:
    base = str(label).strip()
    if " + (" in base:
        base = base.split(" + (", 1)[0].strip()
    if " equiv " in base:
        prefix, suffix = base.rsplit(" equiv ", 1)
        if suffix.isdigit():
            base = prefix.strip()
    return base or str(label)


def _member_from_commensurate(result: MagneticFieldResult) -> MagneticFieldGroupMember:
    return MagneticFieldGroupMember(
        site_label=result.site_label,
        muon_position=result.muon_position,
        dipolar=result.dipolar,
        lorentz=result.lorentz,
        contact=result.contact,
        demag=result.demag,
        applied=result.applied,
        distortion=result.distortion,
    )


def _canonical_position_key(position: Sequence[float]) -> tuple[float, float, float]:
    return (
        round(float(position[0]), 6),
        round(float(position[1]), 6),
        round(float(position[2]), 6),
    )


def _merged_contact_warnings(sources: Sequence[Mapping[str, object]]) -> list[str]:
    seen: list[str] = []
    for params in sources:
        raw = params.get("contact_shell_warnings")
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            for warning in raw:
                if isinstance(warning, str) and warning not in seen:
                    seen.append(warning)
    return seen


def _merged_convergence_checks(
    items: Sequence[MagneticFieldDistributionResult],
) -> tuple[DistributionConvergenceCheck, ...]:
    if not items:
        return ()
    by_setting: dict[str, DistributionConvergenceCheck] = {}
    order: list[str] = []
    for item in items:
        for check in item.convergence:
            if check.setting not in by_setting:
                by_setting[check.setting] = check
                order.append(check.setting)
            elif by_setting[check.setting].converged and not check.converged:
                by_setting[check.setting] = check
    return tuple(by_setting[setting] for setting in order)


def group_commensurate_field_results(
    results: Sequence[MagneticFieldResult],
    *,
    base_label: str | None = None,
    tolerance_T: float = FIELD_GROUP_TOLERANCE_T,
) -> tuple[MagneticFieldResult, ...]:
    """Group commensurate field results whose ``|B|`` spans at most ``tolerance_T``.

    Uses deterministic bounded-diameter clustering on sorted ``|B|``
    (``max(|B|) - min(|B|) <= tolerance_T``) so transitive chaining cannot merge
    distant fields and groups and their ordering (ascending ``|B|`` with
    canonical position tie-break) are invariant to which symmetry image was
    supplied. Each group carries its ``multiplicity`` and full per-image
    ``members`` breakdown.
    """

    tol = float(tolerance_T)
    if not math.isfinite(tol) or tol < 0.0:
        raise MagneticFieldError("tolerance_T must be finite and ≥ 0")
    if not results:
        return ()

    raw_items: list[tuple[MagneticFieldGroupMember, MagneticFieldResult]] = []
    for result in results:
        if result.members:
            for member in result.members:
                raw_items.append((member, result))
        else:
            member = _member_from_commensurate(result)
            count = max(1, int(result.multiplicity))
            for _ in range(count):
                raw_items.append((member, result))

    sorted_items = sorted(
        raw_items,
        key=lambda item: (
            item[0].magnitude,
            _canonical_position_key(item[0].muon_position),
            item[0].site_label,
        ),
    )

    clusters: list[list[tuple[MagneticFieldGroupMember, MagneticFieldResult]]] = [[sorted_items[0]]]
    for item in sorted_items[1:]:
        if item[0].magnitude - clusters[-1][0][0].magnitude <= tol:
            clusters[-1].append(item)
        else:
            clusters.append([item])

    label_root = (
        base_label if base_label is not None else _strip_orbit_suffix(results[0].site_label)
    )

    # Sort each cluster's members deterministically by canonical position (independent of orbit order),
    # then order clusters by mean |B| ascending with canonical position tie-break.
    ordered_clusters: list[
        tuple[
            float,
            tuple[float, float, float],
            list[tuple[MagneticFieldGroupMember, MagneticFieldResult]],
        ]
    ] = []
    for cluster in clusters:
        members_sorted = sorted(
            cluster,
            key=lambda item: (
                _canonical_position_key(item[0].muon_position),
                tuple(round(float(v), 6) for v in item[0].total),
                item[0].site_label,
            ),
        )
        mean_mag = float(np.mean([item[0].magnitude for item in members_sorted]))
        pos_key = _canonical_position_key(members_sorted[0][0].muon_position)
        ordered_clusters.append((mean_mag, pos_key, members_sorted))
    ordered_clusters.sort(key=lambda entry: (entry[0], entry[1]))

    grouped: list[MagneticFieldResult] = []
    multiple_groups = len(ordered_clusters) > 1
    for group_index, (_mean_mag, _pos_key, members_sorted) in enumerate(ordered_clusters, start=1):
        rep_member, rep_source = members_sorted[0]
        group_label = f"{label_root} group {group_index}" if multiple_groups else label_root
        members_tuple = tuple(member for member, _source in members_sorted)
        merged_params = dict(rep_source.calculation_parameters)
        merged_warnings = _merged_contact_warnings(
            [source.calculation_parameters for _member, source in members_sorted]
        )
        if merged_warnings:
            merged_params["contact_shell_warnings"] = merged_warnings
        grouped.append(
            MagneticFieldResult(
                site_label=group_label,
                muon_position=rep_member.muon_position,
                dipolar=rep_member.dipolar,
                lorentz=rep_member.lorentz,
                contact=rep_member.contact,
                demag=rep_member.demag,
                applied=rep_member.applied,
                distortion=rep_member.distortion,
                calculation_parameters=merged_params,
                multiplicity=len(members_tuple),
                members=members_tuple,
            )
        )
    return tuple(grouped)


def _member_from_distribution(
    result: MagneticFieldDistributionResult,
    *,
    parent_sampling_params: Mapping[str, object] | None = None,
) -> MagneticFieldDistributionMember:
    fields = np.asarray(result.fields_T, dtype=float)
    mean = _tuple3(np.mean(fields, axis=0)) if fields.size else (0.0, 0.0, 0.0)
    std = _tuple3(np.std(fields, axis=0)) if fields.size else (0.0, 0.0, 0.0)
    harmonics = result.fields_T_harmonics
    factors = result.fields_T_factors if harmonics is None else None
    raw_fields = (
        fields.copy() if harmonics is None and factors is None and fields.size > 0 else None
    )
    member_sampling = (
        _sampling_parameters(result.calculation_parameters) if harmonics is not None else {}
    )
    if parent_sampling_params is not None and member_sampling == dict(parent_sampling_params):
        member_sampling = {}
    return MagneticFieldDistributionMember(
        site_label=result.site_label,
        muon_position=result.muon_position,
        mean_T=mean,
        std_T=std,
        total_rms_T=result.total_rms_T,
        terms=dict(result.terms),
        dipolar_lorentz=result.dipolar_lorentz,
        fields_T_harmonics=harmonics,
        fields_T_factors=factors,
        fields_T=raw_fields,
        calculation_parameters=member_sampling,
        multiplicity=max(1, int(result.multiplicity)),
    )


def _compatible_applied_T(
    left: tuple[float, float, float] | None,
    right: tuple[float, float, float] | None,
    *,
    tol_T: float = 1e-12,
) -> bool:
    vec_left = np.zeros(3, dtype=float) if left is None else np.asarray(left, dtype=float)
    vec_right = np.zeros(3, dtype=float) if right is None else np.asarray(right, dtype=float)
    return bool(np.allclose(vec_left, vec_right, rtol=0.0, atol=tol_T))


def group_incommensurate_field_distributions(
    results: Sequence[MagneticFieldDistributionResult],
    *,
    base_label: str | None = None,
    tolerance_T: float = FIELD_GROUP_TOLERANCE_T,
    should_cancel: ShouldCancel | None = None,
) -> tuple[MagneticFieldDistributionResult, ...]:
    """Group incommensurate distributions whose ``|B|`` distributions agree phase-insensitively.

    Reuses the phase-insensitive distribution comparison helpers in
    :mod:`mufinder.science.field_histograms`. Precomputes sorted magnitudes,
    bounds and grid resolution once per site, polls ``should_cancel`` between
    comparisons, preserves lossless member samples for both harmonic and legacy
    raw/factorised inputs, and retains per-member sampling parameters whenever
    grouped distributions come from different sampling grids.
    """

    from mufinder.science.field_histograms import (
        distributions_agree_prepared,
        field_axis_limits,
        histogram_edges_from_centres,
        normalized_density,
        prepare_distribution_comparison,
    )

    tol = float(tolerance_T)
    if not math.isfinite(tol) or tol < 0.0:
        raise MagneticFieldError("tolerance_T must be finite and ≥ 0")
    if not results:
        return ()

    items = list(results)
    n = len(items)
    prepared = []
    for item in items:
        _stop_if_cancelled(should_cancel)
        centres = np.asarray(item.histogram_centres_T, dtype=float)
        counts = np.asarray(item.histogram_counts, dtype=float)
        magnitudes = item.magnitudes_T
        if centres.size == 0 or counts.size != centres.size:
            if magnitudes.size:
                centres, counts = field_magnitude_histogram(
                    magnitudes, bins=automatic_histogram_bins(magnitudes.size)
                )
        if centres.size and counts.size == centres.size:
            low, high = field_axis_limits(centres, magnitudes)
            edges = histogram_edges_from_centres(centres, low, high)
            densities = normalized_density(counts, np.diff(edges))
        else:
            densities = np.asarray([], dtype=float)
        prepared.append(prepare_distribution_comparison(centres, densities, magnitudes))

    within = np.eye(n, dtype=bool)
    for i in range(n):
        _stop_if_cancelled(should_cancel)
        prep_i = prepared[i]
        applied_i = items[i].applied_T
        for j in range(i + 1, n):
            if _compatible_applied_T(
                applied_i, items[j].applied_T
            ) and distributions_agree_prepared(prep_i, prepared[j], single_valued_tol_T=tol):
                within[i, j] = True
                within[j, i] = True

    # Deterministic complete-linkage (clique) clustering over canonically ordered indices so
    # every pair in a group satisfies the agreement criterion without transitive chaining.
    canonical_order = sorted(
        range(n),
        key=lambda idx: (
            prepared[idx].mean_T,
            prepared[idx].rms_T,
            _canonical_position_key(items[idx].muon_position),
            items[idx].site_label,
        ),
    )
    index_groups: list[list[int]] = []
    for idx in canonical_order:
        placed = False
        for group in index_groups:
            if all(within[idx, member_idx] for member_idx in group):
                group.append(idx)
                placed = True
                break
        if not placed:
            index_groups.append([idx])
    components = [[items[idx] for idx in group] for group in index_groups]

    label_root = base_label if base_label is not None else _strip_orbit_suffix(items[0].site_label)

    ordered_components: list[
        tuple[float, float, tuple[float, float, float], list[MagneticFieldDistributionResult]]
    ] = []
    for component in components:
        sorted_comp = sorted(
            component,
            key=lambda item: (
                _canonical_position_key(item.muon_position),
                item.site_label,
            ),
        )
        mean_mag = float(
            np.mean(
                [
                    float(np.mean(item.magnitudes_T)) if item.magnitudes_T.size else 0.0
                    for item in sorted_comp
                ]
            )
        )
        mean_rms = float(
            np.mean(
                [
                    float(item.total_rms_T) if item.total_rms_T is not None else 0.0
                    for item in sorted_comp
                ]
            )
        )
        pos_key = _canonical_position_key(sorted_comp[0].muon_position)
        ordered_components.append((mean_mag, mean_rms, pos_key, sorted_comp))
    ordered_components.sort(key=lambda entry: (entry[0], entry[1], entry[2]))

    grouped: list[MagneticFieldDistributionResult] = []
    multiple_groups = len(ordered_components) > 1
    for group_index, (_mean_mag, _mean_rms, _pos_key, sorted_comp) in enumerate(
        ordered_components, start=1
    ):
        rep = sorted_comp[0]
        rep_sampling = _sampling_parameters(rep.calculation_parameters)
        group_label = f"{label_root} group {group_index}" if multiple_groups else label_root
        member_list: list[MagneticFieldDistributionMember] = []
        total_mult = 0
        for item in sorted_comp:
            if item.members:
                item_sampling = _sampling_parameters(item.calculation_parameters)
                member_mult_sum = 0
                for member in item.members:
                    if member.fields_T_harmonics is not None:
                        effective_sampling = (
                            dict(member.calculation_parameters)
                            if member.calculation_parameters
                            else item_sampling
                        )
                        if effective_sampling != rep_sampling:
                            member = replace(member, calculation_parameters=effective_sampling)
                        elif member.calculation_parameters:
                            member = replace(member, calculation_parameters={})
                    member_list.append(member)
                    member_mult_sum += max(1, int(member.multiplicity))
                total_mult += max(int(item.multiplicity), member_mult_sum)
            else:
                member_list.append(
                    _member_from_distribution(item, parent_sampling_params=rep_sampling)
                )
                total_mult += max(1, int(item.multiplicity))
        merged_params = dict(rep.calculation_parameters)
        merged_warnings = _merged_contact_warnings(
            [item.calculation_parameters for item in sorted_comp]
        )
        if merged_warnings:
            merged_params["contact_shell_warnings"] = merged_warnings
        grouped.append(
            replace(
                rep,
                site_label=group_label,
                calculation_parameters=merged_params,
                convergence=_merged_convergence_checks(sorted_comp),
                multiplicity=total_mult,
                members=tuple(member_list),
            )
        )
    return tuple(grouped)


def calculate_finite_dipolar_field(
    positions_cart_ang: Sequence[Sequence[float]],
    moments_mu_b: Sequence[Sequence[float]],
    muon_cart_ang: Sequence[float],
) -> tuple[float, float, float]:
    """Calculate the finite-cell dipolar field in Tesla without muesr."""

    positions = np.asarray(positions_cart_ang, dtype=float)
    moments = np.asarray(moments_mu_b, dtype=float)
    muon = _as_vector(muon_cart_ang, "muon_cart_ang")
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise MagneticFieldError("positions_cart_ang must have shape (n, 3)")
    if moments.shape != positions.shape:
        raise MagneticFieldError("moments_mu_b must match positions_cart_ang shape")

    r_cart = muon[np.newaxis, :] - positions
    r_norm_ang = np.linalg.norm(r_cart, axis=1)
    mask = r_norm_ang > 1e-10
    if not np.any(mask):
        return (0.0, 0.0, 0.0)
    r_cart = r_cart[mask]
    moments = moments[mask]
    r_norm_m = r_norm_ang[mask] * METRES_PER_ANGSTROM
    r_hat = r_cart / r_norm_ang[mask, np.newaxis]
    m_si = moments * BOHR_MAGNETON_J_PER_T
    inv_r3 = 1.0 / (r_norm_m**3)
    mdotr = np.sum(m_si * r_hat, axis=1)
    terms = (3.0 * mdotr[:, np.newaxis] * r_hat - m_si) * inv_r3[:, np.newaxis]
    return _tuple3(MU0_OVER_4PI_T_M_PER_A * np.sum(terms, axis=0))


def calculate_distortion_field_correction(
    structure: Structure,
    model: MagneticStructureModel,
    distortion: MuonDistortion,
) -> tuple[float, float, float]:
    """Return the dipolar-field change in Tesla from muon-induced host-ion displacements.

    The correction is the finite-cell difference between the field of the
    displaced ions and the field of the same ions at their pristine sites. Each
    ion keeps the moment of its pristine site, evaluated from ``model``.
    """

    total = np.zeros(3, dtype=float)
    for model_data in get_muesr_model_data(structure, model, merge_equivalent_k=True):
        dipolar, _contact = _component_distortion_changes(model_data, distortion, None)
        total += dipolar.real
    return _tuple3(total)


def _component_distortion_changes(
    model_data: MuesrModelData,
    distortion: MuonDistortion,
    contact_options: MagneticFieldOptions | None,
    magnetic_atoms: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return one Fourier component's complex dipolar and contact changes, in T.

    Each displaced ion carries its pristine site's coefficient advanced to its
    cell, ``F exp(-2 pi i q . L)``, so the change in field when the component's
    order is shifted by a phase ``theta`` (in turns) is
    ``Re[exp(-2 pi i theta) dB]``, matching moments ``Re[F exp(-2 pi i q . R)]``.
    The contact change is zero unless ``contact_options`` sets a contact coupling.
    It follows the backend's contact rule (:func:`contact_shell_mean`) over the
    ions of ``magnetic_atoms``, a mask over the pristine structure's atoms that
    holds every atom with a moment in any component; without it, the atoms
    with a non-zero coefficient in ``model_data``.
    """

    fc = np.asarray(model_data.fc, dtype=complex)[distortion.atom_indices]
    q_rlu = np.asarray(model_data.k_rlu, dtype=float).reshape(3)
    coefficients = fc * np.exp(-2j * np.pi * (distortion.cell_offsets @ q_rlu))[:, np.newaxis]
    origin = np.zeros(3, dtype=float)
    dipolar = np.zeros(3, dtype=complex)
    for part, scale in ((coefficients.real, 1.0), (coefficients.imag, 1j)):
        if not np.any(part):
            continue
        displaced = calculate_finite_dipolar_field(distortion.distorted_vectors, part, origin)
        pristine = calculate_finite_dipolar_field(distortion.pristine_vectors, part, origin)
        dipolar += scale * (np.asarray(displaced) - np.asarray(pristine))
    contact = np.zeros(3, dtype=complex)
    if contact_options is not None and contact_options.contact_coupling is not None:
        if magnetic_atoms is None:
            magnetic = _magnetic_atom_mask([model_data], len(model_data.fc))[
                distortion.atom_indices
            ]
        else:
            magnetic = np.asarray(magnetic_atoms, dtype=bool)[distortion.atom_indices]
        reach = contact_shell_reach_limit(distortion.supercell_lattice)
        shells = [
            contact_shell_mean(
                vectors,
                coefficients,
                magnetic,
                nnn=int(contact_options.nnn),
                rcont=float(contact_options.rcont),
                reach_limit=reach,
            )
            for vectors in (distortion.distorted_vectors, distortion.pristine_vectors)
        ]
        contact = (
            float(contact_options.contact_coupling)
            * CONTACT_FIELD_T_PER_ANGSTROM_MINUS3_PER_MUB
            * (shells[0] - shells[1])
        )
    return dipolar, contact


def contact_shell_mean(
    vectors: np.ndarray,
    coefficients: np.ndarray,
    magnetic: np.ndarray,
    *,
    nnn: int,
    rcont: float,
    reach_limit: float,
) -> np.ndarray:
    """Return muLFC's contact average of ``coefficients`` over the muon's nearest magnetic ions.

    The ions are the ``nnn`` nearest magnetic ions closer than ``rcont``,
    weighted by ``1 / r^3`` and normalised by the sum of those weights. When
    ions tie for the last place the shell keeps the first in ``vectors`` order,
    as arbitrary a choice as the backend's; :func:`contact_shell_tie` reports
    such a tie. The relaxed supercell holds every ion only within
    ``reach_limit`` of the muon, so a shell that reaches further could miss a
    nearer periodic image.
    """

    if int(nnn) < 1:
        return np.zeros(np.shape(coefficients)[1:], dtype=complex)
    distances = np.linalg.norm(vectors, axis=1)
    shell = _contact_shell_order(distances, magnetic, rcont)[: int(nnn)]
    reach = float(distances[shell[-1]]) if shell.size == int(nnn) else rcont
    if reach >= reach_limit:
        remedy = (
            "fewer Contact neighbours or a smaller Contact radius"
            if shell.size == int(nnn)
            else f"a smaller Contact radius (only {shell.size} magnetic ions lie within it, "
            f"fewer than its {int(nnn)} Contact neighbours, so the shell reaches the radius)"
        )
        raise MagneticFieldError(
            f"the contact shell reaches {reach:.2f} Å from the muon but the relaxed supercell only holds "
            f"every ion within {reach_limit:.2f} Å; use a larger relaxed supercell, or {remedy} in "
            "Contact shell"
        )
    return _weighted_shell_mean(distances[shell], np.asarray(coefficients)[shell])


#: Distance difference, in Å, within which magnetic ions tie for a place in the contact shell.
CONTACT_SHELL_TIE_TOLERANCE_ANG = 1e-3


@dataclass(frozen=True, slots=True)
class ContactShellTie:
    """A contact shell whose last places split a set of tied ions with different moments.

    ``ion_labels`` names every tied ion (species and atom number, an ion
    repeated for each of its periodic images); ``kept`` of them fit in the
    shell's ``nnn`` places, and ``nnn_including_all`` places hold them all.
    """

    nnn: int
    distance_ang: float
    ion_labels: tuple[str, ...]
    kept: int
    nnn_including_all: int

    def message(self) -> str:
        counts: dict[str, int] = {}
        for label in sorted(self.ion_labels, key=_ion_label_order):
            counts[label] = counts.get(label, 0) + 1
        names = ", ".join(
            label if count == 1 else f"{count} × {label}" for label, count in counts.items()
        )
        return (
            f"Contact neighbours (nnn) = {self.nnn} keeps {self.kept} of the "
            f"{len(self.ion_labels)} magnetic ions that tie at {self.distance_ang:.3f} Å from "
            f"the muon ({names}), whose moments are not all equal, so the contact field "
            f"depends on which of them the lattice sum keeps; nnn = {self.nnn_including_all} "
            "includes them all."
        )


def _ion_label_order(label: str) -> tuple[int, str]:
    """Order ion labels such as ``"Mn 3"`` by their number, then their name."""

    head, _, number = label.rpartition(" ")
    return (int(number), head) if number.isdigit() else (0, label)


def contact_shell_tie(
    vectors: np.ndarray,
    coefficients: np.ndarray,
    magnetic: np.ndarray,
    labels: Sequence[str],
    *,
    nnn: int,
    rcont: float,
    tolerance: float = CONTACT_SHELL_TIE_TOLERANCE_ANG,
) -> ContactShellTie | None:
    """Return the tie the ``nnn``-ion contact shell splits, or ``None`` when it splits none.

    ``vectors`` run from the muon to each ion, ``coefficients`` hold each ion's
    Fourier coefficients (one row per ion, every component side by side) and
    ``labels`` name each ion. Ions within ``tolerance`` of the shell's last
    place tie for it. A split tie matters only when the tied moments differ:
    the backend then keeps an arbitrary subset, which changes with the size of
    the lattice sum.
    """

    if int(nnn) < 1:
        return None
    distances = np.linalg.norm(vectors, axis=1)
    ordered = _contact_shell_order(distances, magnetic, rcont)
    if ordered.size <= int(nnn):
        return None
    edge = float(distances[ordered[int(nnn) - 1]])
    tied_places = np.flatnonzero(np.abs(distances[ordered] - edge) <= float(tolerance))
    tied = ordered[tied_places]
    if int(tied_places[-1]) < int(nnn):
        return None
    rows = np.asarray(coefficients, dtype=complex).reshape(len(distances), -1)[tied]
    scale = max(float(np.max(np.abs(rows))), 1.0)
    if np.allclose(rows, rows[0], atol=1e-8 * scale, rtol=0.0):
        return None
    return ContactShellTie(
        nnn=int(nnn),
        distance_ang=float(np.mean(distances[tied])),
        ion_labels=tuple(str(labels[index]) for index in tied),
        kept=int(np.count_nonzero(tied_places < int(nnn))),
        nnn_including_all=int(tied_places[-1]) + 1,
    )


def _contact_shell_order(distances: np.ndarray, magnetic: np.ndarray, rcont: float) -> np.ndarray:
    """Return the magnetic ions closer than ``rcont``, nearest first, in a stable order."""

    candidates = np.flatnonzero(np.asarray(magnetic, dtype=bool) & (distances < float(rcont)))
    return candidates[np.argsort(distances[candidates], kind="stable")]


def _weighted_shell_mean(distances: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """Return the ``1 / r^3``-weighted mean of ``coefficients`` (zero for an empty shell)."""

    coefficients = np.asarray(coefficients, dtype=complex)
    if not len(distances):
        return np.zeros(coefficients.shape[1:], dtype=complex)
    weights = np.asarray(distances, dtype=float) ** -3
    return np.tensordot(weights, coefficients, axes=1) / np.sum(weights)


def _magnetic_atom_mask(models: Sequence[MuesrModelData], n_atoms: int) -> np.ndarray:
    """Return which atoms carry a moment in any of ``models``.

    muesr drops an atom from a lattice sum when its coefficients are all close to zero.
    """

    magnetic = np.zeros(int(n_atoms), dtype=bool)
    for model_data in models:
        magnetic |= ~np.all(np.abs(np.asarray(model_data.fc, dtype=complex)) <= 1e-8, axis=1)
    return magnetic


@dataclass(frozen=True, slots=True)
class _HostContactIons:
    """Periodic images of the host's magnetic ions about one muon site, nearest first."""

    atom_indices: np.ndarray
    cell_offsets: np.ndarray
    vectors: np.ndarray


def _host_contact_ions(
    structure: Structure,
    magnetic: np.ndarray,
    muon_fractional: Sequence[float],
    *,
    nnn: int,
    rcont: float,
) -> _HostContactIons:
    """Return the magnetic ion images that can enter the ``nnn``-ion contact shell.

    The images run out from the muon until they hold the shell and every ion
    that ties with its last place, or to ``rcont``, whichever is nearer; the
    lattice sum sees the same ions in the same distance order. Each image is
    named by its atom and its cell offset from the muon's own cell.
    """

    # The tie checks and the settings dialog ask again for every value typed, so the
    # search is cached on its inputs.
    return _cached_host_contact_ions(
        tuple(tuple(float(v) for v in row) for row in structure.lattice_vectors),
        tuple(tuple(float(v) for v in row) for row in structure.fractional_positions),
        tuple(bool(v) for v in np.asarray(magnetic, dtype=bool)),
        tuple(float(v) for v in muon_fractional),
        int(nnn),
        float(rcont),
    )


@lru_cache(maxsize=512)
def _cached_host_contact_ions(
    lattice_rows: tuple[tuple[float, ...], ...],
    fractional_rows: tuple[tuple[float, ...], ...],
    magnetic: tuple[bool, ...],
    muon_fractional: tuple[float, ...],
    nnn: int,
    rcont: float,
) -> _HostContactIons:
    """Search the magnetic ion images of :func:`_host_contact_ions`; the arrays are read-only."""

    lattice = np.asarray(lattice_rows, dtype=float)
    fractional = np.asarray(fractional_rows, dtype=float)
    muon = np.asarray(muon_fractional, dtype=float)
    atoms = np.flatnonzero(np.asarray(magnetic, dtype=bool))
    empty = _HostContactIons(
        np.zeros(0, dtype=int), np.zeros((0, 3), dtype=int), np.zeros((0, 3), dtype=float)
    )
    if not atoms.size or int(nnn) < 1:
        return empty
    spacings = lattice_plane_heights(lattice)
    radius = min(float(rcont), 2.0 * float(np.max(spacings)))
    while True:
        low = np.floor(muon - radius / spacings).astype(int) - 1
        high = np.ceil(muon + radius / spacings).astype(int) + 1
        cells = np.stack(
            np.meshgrid(*(np.arange(lo, hi + 1) for lo, hi in zip(low, high)), indexing="ij"),
            axis=-1,
        ).reshape(-1, 3)
        atom_index = np.repeat(atoms, len(cells))
        offsets = np.tile(cells, (len(atoms), 1))
        vectors = (fractional[atom_index] + offsets - muon) @ lattice
        distances = np.linalg.norm(vectors, axis=1)
        inside = distances < radius
        order = np.flatnonzero(inside)[np.argsort(distances[inside], kind="stable")]
        if radius >= float(rcont) or (
            order.size > int(nnn)
            and distances[order[int(nnn) - 1]] + 2.0 * CONTACT_SHELL_TIE_TOLERANCE_ANG < radius
        ):
            ions = _HostContactIons(atom_index[order], offsets[order], vectors[order])
            for array in (ions.atom_indices, ions.cell_offsets, ions.vectors):
                array.setflags(write=False)
            return ions
        radius = min(float(rcont), 2.0 * radius)


def _host_contact_coefficients(
    ions: _HostContactIons, models: Sequence[MuesrModelData]
) -> list[np.ndarray]:
    """Return each model's Fourier coefficient at every ion image, ``F exp(-2 pi i (q . L + phi))``."""

    out = []
    for model_data in models:
        fc = np.asarray(model_data.fc, dtype=complex)[ions.atom_indices]
        phi = np.asarray(model_data.phi, dtype=float)[ions.atom_indices]
        turns = ions.cell_offsets @ np.asarray(model_data.k_rlu, dtype=float).reshape(3) + phi
        out.append(fc * np.exp(-2j * np.pi * turns)[:, np.newaxis])
    return out


def _host_contact_shell_ties(
    structure: Structure,
    models: Sequence[MuesrModelData],
    magnetic: np.ndarray,
    muon_fractional: Sequence[float],
    *,
    nnn: int,
    rcont: float,
) -> ContactShellTie | None:
    """Return the tie the lattice sum's contact shell splits at one muon site, if any."""

    ions = _host_contact_ions(structure, magnetic, muon_fractional, nnn=nnn, rcont=rcont)
    if not ions.atom_indices.size:
        return None
    coefficients = np.concatenate(_host_contact_coefficients(ions, models), axis=1)
    labels = [f"{structure.species[index]} {index + 1}" for index in ions.atom_indices]
    return contact_shell_tie(
        ions.vectors,
        coefficients,
        np.ones(len(ions.atom_indices), dtype=bool),
        labels,
        nnn=nnn,
        rcont=rcont,
    )


def _distortion_contact_shell_tie(
    structure: Structure,
    models: Sequence[MuesrModelData],
    magnetic: np.ndarray,
    distortion: MuonDistortion,
    *,
    nnn: int,
    rcont: float,
) -> ContactShellTie | None:
    """Return the tie the contact shell splits among the displaced ions of the relaxed supercell."""

    coefficients = np.concatenate(
        [
            np.asarray(model_data.fc, dtype=complex)[distortion.atom_indices]
            * np.exp(
                -2j
                * np.pi
                * (distortion.cell_offsets @ np.asarray(model_data.k_rlu, dtype=float).reshape(3))
            )[:, np.newaxis]
            for model_data in models
        ],
        axis=1,
    )
    labels = [f"{structure.species[index]} {index + 1}" for index in distortion.atom_indices]
    return contact_shell_tie(
        distortion.distorted_vectors,
        coefficients,
        np.asarray(magnetic, dtype=bool)[distortion.atom_indices],
        labels,
        nnn=nnn,
        rcont=rcont,
    )


def _contact_shell_warnings(
    structure: Structure,
    models: Sequence[MuesrModelData],
    muon_fractional: Sequence[float],
    options: MagneticFieldOptions,
    distortion: MuonDistortion | None = None,
) -> list[str]:
    """Return the contact-shell tie warnings of one muon site; none without a contact coupling."""

    if options.contact_coupling is None or not models:
        return []
    magnetic = _magnetic_atom_mask(models, len(structure.species))
    warnings = []
    tie = _host_contact_shell_ties(
        structure,
        models,
        magnetic,
        muon_fractional,
        nnn=int(options.nnn),
        rcont=float(options.rcont),
    )
    if tie is not None:
        warnings.append(tie.message())
    if distortion is not None:
        relaxed = _distortion_contact_shell_tie(
            structure,
            models,
            magnetic,
            distortion,
            nnn=int(options.nnn),
            rcont=float(options.rcont),
        )
        if relaxed is not None:
            warnings.append(f"In the relaxed supercell, {relaxed.message()}")
    return warnings


def _with_contact_warnings(
    parameters: Mapping[str, object], warnings: Sequence[str]
) -> dict[str, object]:
    """Return ``parameters`` with ``contact_shell_warnings`` set when there are any."""

    out = dict(parameters)
    if warnings:
        out["contact_shell_warnings"] = list(warnings)
    return out


def contact_shell_tie_checker(
    structure: Structure,
    model: MagneticStructureModel,
    muon_sites: Sequence[MuonSite | Sequence[float]],
    *,
    find_equivalent_sites: bool,
) -> Callable[[int, float], tuple[str, ...]]:
    """Return a check of the lattice-sum contact shell for Contact neighbours and radius values.

    The returned callable takes ``nnn`` and ``rcont`` and returns one warning
    per muon site (every symmetry-equivalent site when
    ``find_equivalent_sites`` is set) whose shell splits a tie of ions with
    different moments, so a settings dialog can warn as the values change. The
    sites and the order are resolved once.
    """

    options = MagneticFieldOptions(find_equivalent_sites=bool(find_equivalent_sites))
    # The same Fourier entries as the calculation the order takes: a commensurate
    # sum merges components at one wavevector, a distribution keeps them apart.
    models = get_muesr_model_data(structure, model, merge_equivalent_k=False)
    if models and classify_magnetic_model(structure, model) == "commensurate":
        models = get_muesr_model_data(structure, model, merge_equivalent_k=True)
    muons = _expanded_muon_positions(structure, muon_sites, options) if models else []
    magnetic = _magnetic_atom_mask(models, len(structure.species))
    prefix = len(muons) > 1

    def check(nnn: int, rcont: float) -> tuple[str, ...]:
        warnings = []
        for label, position in muons:
            tie = _host_contact_shell_ties(
                structure, models, magnetic, position, nnn=int(nnn), rcont=float(rcont)
            )
            if tie is not None:
                warnings.append(f"{label}: {tie.message()}" if prefix else tie.message())
        return tuple(warnings)

    return check


def _needs_shared_contact_shell(entries: Sequence[object]) -> bool:
    """Return whether the contact average must be taken once over several backend calls.

    The backend averages its contact shell over the ions of one call, so an
    order summed in several calls (components at different wavevectors, the
    separately sampled components of a distribution, or one component split
    into circular helices) needs one shell over every magnetic ion, averaged
    once, instead of one full average per call.
    """

    return len(entries) > 1


def _shared_contact_coefficients(
    structure: Structure,
    models: Sequence[MuesrModelData],
    muon_fractional: Sequence[float],
    options: MagneticFieldOptions,
) -> list[np.ndarray]:
    """Return each model's complex contact field, in T, from one shell over every model's ions.

    The shell is the backend's: the ``nnn`` nearest magnetic ions closer than
    ``rcont``, weighted by ``1 / r^3`` and normalised once over the shell. The
    field of a model at an order phase ``theta`` is ``Re[exp(-2 pi i theta) B]``.
    """

    magnetic = _magnetic_atom_mask(models, len(structure.species))
    ions = _host_contact_ions(
        structure, magnetic, muon_fractional, nnn=int(options.nnn), rcont=float(options.rcont)
    )
    shell = slice(0, int(options.nnn))
    distances = np.linalg.norm(ions.vectors[shell], axis=1)
    scale = float(options.contact_coupling) * CONTACT_FIELD_T_PER_ANGSTROM_MINUS3_PER_MUB
    return [
        scale * _weighted_shell_mean(distances, coefficients[shell])
        for coefficients in _host_contact_coefficients(ions, models)
    ]


def contact_shell_reach_limit(supercell_lattice: np.ndarray) -> float:
    """Return the radius of the largest sphere about the muon that the wrapped relaxed supercell holds."""

    return 0.5 * float(np.min(lattice_plane_heights(supercell_lattice)))


def _resolve_sphere_and_cells(
    structure: Structure, options: MagneticFieldOptions
) -> tuple[float, tuple[int, int, int]]:
    """Return ``(radius_ang, cells)`` for the lattice-sum sphere with full-cell box margin."""

    radius = float(options.radius)
    if not math.isfinite(radius) or radius <= 0.0:
        raise MagneticFieldError("sphere radius must be a positive finite number")
    cells = sphere_summation_cells(structure.lattice_vectors, radius, error=MagneticFieldError)
    return radius, cells


def _phase_shifted_fields(change: np.ndarray, phases_turns: np.ndarray) -> np.ndarray:
    """Return ``Re[exp(-2 pi i theta) change]`` for each phase ``theta`` in turns, shape ``(n, 3)``."""

    factors = np.exp(-2j * np.pi * np.asarray(phases_turns, dtype=float))
    return (factors[:, np.newaxis] * np.asarray(change, dtype=complex)[np.newaxis, :]).real


def _distortion_changes(
    models: Sequence[MuesrModelData],
    distortion: MuonDistortion,
    options: MagneticFieldOptions,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return each commensurate component's propagation vector and complex dipolar plus contact change."""

    changes = []
    magnetic = _magnetic_atom_mask(models, len(models[0].fc)) if models else None
    for model_data in models:
        dipolar, contact = _component_distortion_changes(model_data, distortion, options, magnetic)
        changes.append((np.asarray(model_data.k_rlu, dtype=float), dipolar + contact))
    return changes


def _distortion_correction(
    changes: Sequence[tuple[np.ndarray, np.ndarray]], translation: Sequence[int]
) -> tuple[float, float, float]:
    """Return the distortion correction, in T, at the site translated by ``translation``.

    Translating the muon by ``T`` shifts each commensurate component's order by
    the phase ``q . T``.
    """

    total = np.zeros(3, dtype=float)
    for q_rlu, change in changes:
        phase = float(np.dot(q_rlu, translation))
        total += _phase_shifted_fields(change, np.array([phase]))[0]
    return _tuple3(total)


def calculate_commensurate_fields(
    structure: Structure,
    model: MagneticStructureModel,
    muon_sites: Sequence[MuonSite | Sequence[float]],
    *,
    options: MagneticFieldOptions | None = None,
    distorted_structures: Sequence[Structure | None] | None = None,
    should_cancel: ShouldCancel | None = None,
) -> tuple[MagneticFieldResult, ...]:
    """Calculate commensurate vector fields with the optional muesr backend.

    One result is returned per muon position and per lattice translation ``T``
    that gives a distinct set of magnetic phases ``q . T``
    (:func:`_translated_field_results`), so a ``q = 0`` structure gives one result
    per position and a helix of period 3 gives three. The positions are the muon
    sites and, when ``options.find_equivalent_sites`` is set, their symmetry images.
    Each listed translation stands for the same number of translation-equivalent
    sites, so the list carries equal weights.

    ``distorted_structures`` optionally gives, per entry of ``muon_sites``, the
    relaxed supercell containing that muon. A site with one receives the
    muon-induced distortion correction
    (:func:`calculate_distortion_field_correction`), carried to every
    symmetry-equivalent site when ``options.find_equivalent_sites`` is set.

    ``should_cancel`` is asked before each stage: the sphere-radius search, the
    demagnetizing tensor (and between the stages of a Fourier-method one), each
    lattice sum and each muon position. When it returns ``True`` the calculation stops with
    :class:`MagneticFieldCancelled` and caches no Fourier tensor.
    """

    opts = options or MagneticFieldOptions()
    by_site, distortions = _resolve_sites_and_distortions(
        structure, muon_sites, distorted_structures, opts
    )
    models = get_muesr_model_data(structure, model, merge_equivalent_k=True)
    if not models:
        raise MagneticFieldError("magnetic structure has no non-zero Fourier components")
    noncomm = [
        m.k_rlu
        for m in models
        if not is_commensurate_propagation_vector(
            m.k_rlu,
            tolerance=opts.commensurate_tolerance,
            max_period=opts.commensurate_max_period,
        )
    ]
    if noncomm:
        raise MagneticFieldError("commensurate field calculation received an incommensurate model")
    rationals = [
        _rational_propagation_vector(
            model_data.k_rlu,
            tolerance=opts.commensurate_tolerance,
            max_period=opts.commensurate_max_period,
        )
        for model_data in models
    ]
    translations = _distinct_phase_translations(rationals, limit=MAX_LISTED_TRANSLATIONS)
    if translations is None:
        raise MagneticFieldError(
            f"these wavevectors give more than {MAX_LISTED_TRANSLATIONS} inequivalent "
            "translations, too many to list as separate fields"
        )
    return _translated_field_results(
        structure,
        models,
        rationals,
        translations,
        muon_sites,
        distortions,
        opts,
        should_cancel,
        by_site=by_site,
    )


def _translated_field_results(
    structure: Structure,
    models: Sequence[MuesrModelData],
    rationals: Sequence[tuple[np.ndarray, np.ndarray]],
    translations: Sequence[tuple[int, int, int]],
    muon_sites: Sequence[MuonSite | Sequence[float]],
    distortions: Sequence[MuonDistortion | None],
    options: MagneticFieldOptions,
    should_cancel: ShouldCancel | None = None,
    *,
    by_site: Sequence[tuple[str, Sequence[tuple[str, np.ndarray]]]] | None = None,
) -> tuple[MagneticFieldResult, ...]:
    """Return one result per muon position and translation of a rational-``q`` order.

    ``rationals`` holds each model's ``q`` as integer numerators and denominators, and
    ``translations`` one ``T`` per distinct set of phases. The field at ``r + T`` is the field
    at ``r`` of the order with every Fourier phase advanced by ``q . T``. A row's label names
    its translation when there is more than one, and its position is ``r + T``.
    """

    exact_models = [
        replace(model_data, k_rlu=numerators / denominators)
        for model_data, (numerators, denominators) in zip(models, rationals, strict=True)
    ]
    locfield, _find_largest_sphere, _dipten = _load_muesr_engines()
    resolved_by_site = (
        _expanded_muon_positions_by_site(structure, muon_sites, options)
        if by_site is None
        else by_site
    )
    muons = [entry for _base_label, entries in resolved_by_site for entry in entries]
    positions = [position for _label, position in muons]
    _stop_if_cancelled(should_cancel)
    radius, cells = _resolve_sphere_and_cells(structure, options)
    applied = _as_vector(options.applied_field, "applied_field")
    _stop_if_cancelled(should_cancel)
    demag = _demag_field(structure, exact_models, options, should_cancel)
    parameters = _contact_calculation_parameters(options, radius, cells)
    parameters["modulated"] = _has_modulated_component(exact_models)
    coefficients = _commensurate_field_coefficients(
        structure,
        exact_models,
        positions,
        options,
        cells,
        radius,
        locfield,
        should_cancel,
        only_half_turn=[True] * len(exact_models),
    )

    results: list[MagneticFieldResult] = []
    phases_by_translation = [
        [
            numerator / denominator
            for numerator, denominator in (
                _phase_numerator(numerators, denominators, translation)
                for numerators, denominators in rationals
            )
        ]
        for translation in translations
    ]
    raw_by_position: list[list[MagneticFieldResult]] = []
    for index, (label, position) in enumerate(muons):
        _stop_if_cancelled(should_cancel)
        changes = (
            None
            if distortions[index] is None
            else _distortion_changes(exact_models, distortions[index], options)
        )
        warnings = _contact_shell_warnings(
            structure, exact_models, position, options, distortions[index]
        )
        pos_results: list[MagneticFieldResult] = []
        for translation, phases in zip(translations, phases_by_translation, strict=True):
            dipolar, lorentz, contact = (
                sum(
                    (
                        _phase_shifted_fields(terms[term][index], np.array([phase]))[0]
                        for terms, phase in zip(coefficients, phases, strict=True)
                    ),
                    np.zeros(3, dtype=float),
                )
                for term in range(3)
            )
            site_label = label
            if len(translations) > 1:
                site_label = f"{label} + ({translation[0]}, {translation[1]}, {translation[2]})"
            pos_results.append(
                MagneticFieldResult(
                    site_label=site_label,
                    muon_position=_tuple3(
                        np.asarray(position, dtype=float) + np.asarray(translation, dtype=float)
                    ),
                    dipolar=_tuple3(dipolar),
                    lorentz=_tuple3(lorentz),
                    contact=_tuple3(contact),
                    demag=_tuple3(demag),
                    applied=_tuple3(applied),
                    distortion=(
                        None if changes is None else _distortion_correction(changes, translation)
                    ),
                    calculation_parameters=_with_contact_warnings(parameters, warnings),
                )
            )
        raw_by_position.append(pos_results)

    offset = 0
    for base_label, entries in resolved_by_site:
        site_raw = [
            item
            for pos_results in raw_by_position[offset : offset + len(entries)]
            for item in pos_results
        ]
        offset += len(entries)
        if options.group_equivalent_sites:
            if len(site_raw) > 1:
                results.extend(
                    group_commensurate_field_results(
                        site_raw,
                        base_label=base_label,
                        tolerance_T=float(options.field_group_tolerance_T),
                    )
                )
            elif site_raw:
                results.append(replace(site_raw[0], site_label=base_label))
        else:
            results.extend(site_raw)
    return tuple(results)


def _is_uniform_wavevector(k_rlu: Sequence[float]) -> bool:
    """Return whether ``k_rlu`` is a reciprocal lattice vector, so the mode is the same in every cell."""

    k = np.asarray(k_rlu, dtype=float)
    return bool(np.allclose(k, np.round(k), rtol=0.0, atol=1e-10))


def _long_wavelength_direction(structure: Structure, k_rlu: Sequence[float]) -> np.ndarray | None:
    """Return ``q̂ q̂`` for the shortest wavevector equivalent to ``k_rlu``, or ``None`` if uniform.

    ``k_rlu`` is in reciprocal lattice units of ``structure``. On the lattice
    sites a mode ``k`` is indistinguishable from ``k + G`` for every reciprocal
    lattice vector ``G``, so its long-wavelength part has the shortest of those
    wavevectors. The search folds ``k`` into a reduced reciprocal basis and
    tries the 27 cells around it, which finds the shortest one in a sheared
    cell too. At a zone-boundary point several shortest wavevectors tie; their
    ``q̂ q̂`` are averaged, so the result does not depend on rounding.
    """

    if _is_uniform_wavevector(k_rlu):
        return None
    # Rows are the reciprocal basis vectors (without 2 pi), so q = k @ reciprocal.
    reciprocal = np.linalg.inv(np.asarray(structure.lattice_vectors, dtype=float)).T
    reduced, _transform = reduced_lattice(reciprocal)
    q = np.asarray(k_rlu, dtype=float).reshape(3) @ reciprocal
    coordinates = q @ np.linalg.inv(reduced)
    offsets = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    candidates = (coordinates - np.rint(coordinates) - offsets) @ reduced
    lengths = np.linalg.norm(candidates, axis=1)
    shortest = candidates[lengths <= lengths.min() * (1.0 + 1e-9)]
    unit = shortest / np.linalg.norm(shortest, axis=1)[:, np.newaxis]
    return np.einsum("ni,nj->ij", unit, unit) / len(unit)


def _continuum_field_projector(structure: Structure, k_rlu: Sequence[float]) -> np.ndarray:
    """Return the matrix that turns the backend's Lorentz term into the full continuum field.

    The lattice sum runs over the ions inside a sphere of radius ``R``; the
    magnetisation outside it is treated as a continuum. For a Fourier mode
    ``M exp(i q . r)`` that continuum gives, at the sphere's centre,

    ``B_out = -mu0 (3 q̂ q̂ - 1) . M j1(qR) / (qR)``.

    The backend's Lorentz term is ``(mu0 / 3)`` times the mean moment density
    inside the sphere, which for the same mode is ``mu0 M j1(qR) / (qR)``: the
    ``+1`` part alone. So ``B_out = (1 - 3 q̂ q̂) . B_Lorentz``, and this returns
    ``1 - 3 q̂ q̂`` for the mode's shortest wavevector
    (:func:`_long_wavelength_direction`). A uniform mode returns the identity:
    its outside field is the demagnetizing term's, which depends on the sample
    shape.
    """

    direction = _long_wavelength_direction(structure, k_rlu)
    return np.eye(3) if direction is None else np.eye(3) - 3.0 * direction


def _has_modulated_component(models: Sequence[MuesrModelData]) -> bool:
    """Return whether any Fourier component has ``q != 0`` modulo a reciprocal lattice vector.

    For such a component the split between the lattice sum (``Dipolar``) and
    the continuum outside the sphere (``Lorentz``) depends on the sphere
    radius; only their sum is physical.
    """

    return any(not _is_uniform_wavevector(model_data.k_rlu) for model_data in models)


def _commensurate_field_coefficients(
    structure: Structure,
    models: Sequence[MuesrModelData],
    positions: Sequence[np.ndarray],
    options: MagneticFieldOptions,
    cells: tuple[int, int, int],
    radius: float,
    locfield,
    should_cancel: ShouldCancel | None = None,
    *,
    only_half_turn: Sequence[bool] | None = None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return each model's complex dipolar, Lorentz and contact fields at each position.

    Every field is linear in the moments, so advancing a model's Fourier phase by ``theta``
    turns gives ``Re[exp(-2 pi i theta) B] = cos(2 pi theta) C + sin(2 pi theta) S`` with
    ``B = C + i S = B(0) + i B(1/4)``. That evaluates every commensurate translation and
    every sampled incommensurate phase exactly without further lattice sums. A model at
    ``q = 0`` (modulo a reciprocal lattice vector) always takes one sum; a model with
    ``2 q`` integral takes one sum only when ``only_half_turn`` confirms the caller will
    evaluate it exclusively at half-turn phases ``0`` and ``1/2`` (never on a continuous
    harmonic phase). Each array has shape ``(n, 3)``. ``should_cancel`` is asked before
    each lattice sum.
    """

    half_turn_flags = [False] * len(models) if only_half_turn is None else list(only_half_turn)
    coefficients = []
    for index, model_data in enumerate(models):
        _stop_if_cancelled(should_cancel)
        real = _model_field_terms(
            structure, model_data, positions, options, cells, radius, locfield
        )
        k_rlu = np.asarray(model_data.k_rlu, dtype=float)
        if _is_uniform_wavevector(k_rlu) or (
            half_turn_flags[index] and _is_uniform_wavevector(2.0 * k_rlu)
        ):
            coefficients.append(tuple(np.asarray(term, dtype=complex) for term in real))
            continue
        quarter_turn = replace(model_data, fc=-1j * np.asarray(model_data.fc, dtype=complex))
        _stop_if_cancelled(should_cancel)
        imaginary = _model_field_terms(
            structure, quarter_turn, positions, options, cells, radius, locfield
        )
        coefficients.append(tuple(re + 1j * im for re, im in zip(real, imaginary, strict=True)))
    if options.contact_coupling is not None and _needs_shared_contact_shell(models):
        shared = [
            _shared_contact_coefficients(structure, models, position, options)
            for position in positions
        ]
        coefficients = [
            (dipolar, lorentz, np.array([site[model_index] for site in shared], dtype=complex))
            for model_index, (dipolar, lorentz, _contact) in enumerate(coefficients)
        ]
    return coefficients


def _model_field_terms(
    structure: Structure,
    model_data: MuesrModelData,
    positions: Sequence[np.ndarray],
    options: MagneticFieldOptions,
    cells: tuple[int, int, int],
    radius: float,
    locfield,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sum the dipolar, Lorentz and contact fields of one model at each position, shape ``(n, 3)``."""

    dipolar = np.zeros((len(positions), 3), dtype=float)
    lorentz = np.zeros((len(positions), 3), dtype=float)
    contact = np.zeros((len(positions), 3), dtype=float)
    continuum = _continuum_field_projector(structure, model_data.k_rlu)
    sample = _build_muesr_sample(structure, positions)
    sample.new_mm()
    sample.mm.k = model_data.k_rlu
    sample.mm.fc = _muesr_fourier_components(model_data, cells)
    sample.mm.phi = model_data.phi
    fields = locfield(
        sample,
        "s",
        list(cells),
        radius,
        nnn=int(options.nnn),
        rcont=float(options.rcont),
    )
    for index, local_field in enumerate(fields):
        if options.contact_coupling is not None:
            local_field.ACont = float(options.contact_coupling)
        dipolar[index] = _field_vector(local_field, "Dipolar", "D")
        if options.include_lorentz:
            lorentz[index] = continuum @ _field_vector(local_field, "Lorentz", "L")
        contact[index] = _field_vector(local_field, "Contact", "C")
    return dipolar, lorentz, contact


def _rational_propagation_vector(
    k_rlu: Sequence[float],
    *,
    tolerance: float,
    max_period: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return integer numerators and denominators approximating ``k_rlu`` axis by axis."""

    k = _as_vector(k_rlu, "k_rlu")
    numerators = np.zeros(3, dtype=int)
    denominators = np.ones(3, dtype=int)
    for axis, value in enumerate(k):
        for period in range(1, int(max_period) + 1):
            numerator = int(np.rint(value * period))
            if abs(value - numerator / period) <= float(tolerance) + 1e-12:
                divisor = math.gcd(numerator, period)
                numerators[axis] = numerator // divisor
                denominators[axis] = period // divisor
                break
        else:
            return None
    return numerators, denominators


def _distinct_phase_translations(
    rationals: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    limit: int,
) -> tuple[tuple[int, int, int], ...] | None:
    """Return one lattice translation per distinct set of approximant phases ``q . T``.

    The phase sets form the finite group generated by the phases of the three
    unit translations, so a breadth-first walk over that group, stepping one unit
    translation at a time, reaches each set once without enumerating the whole
    magnetic supercell. The first translation to reach a set represents it, and
    every set is reached by the same number of supercell translations. Returns
    ``None`` as soon as more than ``limit`` sets are found.
    """

    def phases(translation: tuple[int, int, int]) -> tuple[tuple[int, int], ...]:
        return tuple(
            _phase_numerator(numerators, denominators, translation)
            for numerators, denominators in rationals
        )

    origin = (0, 0, 0)
    representatives = {phases(origin): origin}
    queue = deque([origin])
    while queue:
        translation = queue.popleft()
        for axis in range(3):
            step = list(translation)
            step[axis] += 1
            candidate = (step[0], step[1], step[2])
            key = phases(candidate)
            if key in representatives:
                continue
            representatives[key] = candidate
            if len(representatives) > int(limit):
                return None
            queue.append(candidate)
    return tuple(sorted(representatives.values()))


def _phase_numerator(
    numerators: np.ndarray, denominators: np.ndarray, translation: Sequence[int]
) -> tuple[int, int]:
    """Return ``q . T mod 1`` exactly, as ``(numerator, denominator)`` over the lcm of q's denominators."""

    common = math.lcm(*(int(value) for value in denominators))
    total = sum(
        int(numerators[axis]) * int(translation[axis]) * (common // int(denominators[axis]))
        for axis in range(3)
    )
    return (total % common, common)


def calculate_dipolar_tensors_for_atoms(
    structure: Structure,
    muon_sites: Sequence[MuonSite | Sequence[float]],
    *,
    magnetic_ion_indices: Sequence[int] | None = None,
    magnetic_ion_selector: AtomSelector | None = None,
    options: MagneticFieldOptions | None = None,
) -> tuple[DipolarTensorResult, ...]:
    """Calculate dipolar tensors for explicitly selected magnetic ions."""

    opts = options or MagneticFieldOptions()
    indices = _resolve_magnetic_ion_indices(
        structure,
        magnetic_ion_indices=magnetic_ion_indices,
        magnetic_ion_selector=magnetic_ion_selector,
    )

    _locfield, _find_largest_sphere, dipten = _load_muesr_engines()
    muons = _expanded_muon_positions(structure, muon_sites, opts)
    radius, cells = _resolve_sphere_and_cells(structure, opts)
    sample = _build_muesr_sample(structure, [position for _label, position in muons])
    sample.new_mm()
    sample.mm.k = np.zeros(3, dtype=float)
    sample.mm.fc = _unit_tensor_fourier_components(structure, indices)
    sample.mm.phi = np.zeros(len(structure.species), dtype=float)
    tensors = [
        np.asarray(tensor, dtype=float) * DIPOLAR_TENSOR_T_PER_MUB_PER_ANGSTROM_MINUS3
        for tensor in dipten(sample, list(cells), radius)
    ]
    if len(tensors) != len(muons):
        raise MagneticFieldError("muesr returned an unexpected number of dipolar tensors")
    return tuple(
        DipolarTensorResult(
            site_label=label,
            muon_position=_tuple3(position),
            tensor_T_per_muB=_tensor3x3(tensor),
        )
        for (label, position), tensor in zip(muons, tensors)
    )


def calculate_incommensurate_field_distributions(
    structure: Structure,
    model: MagneticStructureModel,
    muon_sites: Sequence[MuonSite | Sequence[float]],
    *,
    options: MagneticFieldOptions | None = None,
    distorted_structures: Sequence[Structure | None] | None = None,
    should_cancel: ShouldCancel | None = None,
) -> tuple[MagneticFieldDistributionResult, ...]:
    """Calculate field distributions for incommensurate structures.

    Each Fourier component's exact complex field ``B = C + i S = B(0) + i B(1/4)``
    is summed once inside the fixed-radius sphere and evaluated exactly at every
    sampled phase as ``cos(2 pi theta) C + sin(2 pi theta) S``.

    The phases of independent incommensurate wavevectors are sampled automatically:
    a ``2^15`` uniform grid in 1D, ``512^2`` in 2D, and ``2^18`` scrambled Sobol
    points in 3D and above. Any short-period ``q != 0`` component that is not a
    whole multiple of the continuous basis is sampled at its exact translation
    phases ``q . T`` (:class:`_PhaseBasis`, :func:`_sample_phases`).

    ``distorted_structures`` works as for :func:`calculate_commensurate_fields`.
    Each component's complex distortion change ``dB`` is added to its dipolar and
    contact harmonic coefficients ``B``, so every sampled phase, term statistic
    and convergence check includes the correction.

    ``should_cancel`` is asked before each stage: each muon position's distortion
    changes and contact shell, each lattice sum, the demagnetizing tensor and
    each muon position's distribution. When it returns ``True`` the calculation
    stops with :class:`MagneticFieldCancelled` and caches no Fourier tensor.
    """

    opts = options or MagneticFieldOptions()
    locfield, _find_largest_sphere, _dipten = _load_muesr_engines()
    models = get_muesr_model_data(structure, model, merge_equivalent_k=False)
    if not models:
        raise MagneticFieldError("magnetic structure has no non-zero Fourier components")

    representatives = _reciprocal_phase_representatives(
        [entry.k_rlu for entry in models],
        tolerance=opts.commensurate_tolerance,
        max_period=opts.commensurate_max_period,
    )
    models = tuple(
        replace(entry, k_rlu=q_rlu) for entry, q_rlu in zip(models, representatives, strict=True)
    )

    by_site, distortions = _resolve_sites_and_distortions(
        structure, muon_sites, distorted_structures, opts
    )
    muons = [entry for _base_label, entries in by_site for entry in entries]
    _stop_if_cancelled(should_cancel)
    radius, cells = _resolve_sphere_and_cells(structure, opts)
    phase_basis = _active_phase_basis_and_coefficients(
        models,
        tolerance=opts.commensurate_tolerance,
        max_period=opts.commensurate_max_period,
    )
    phase_basis_rlu = phase_basis.basis_rlu
    n_dim = phase_basis_rlu.shape[0]
    listed_set = set(phase_basis.listed)
    listed_models = [models[index] for index in phase_basis.listed]
    continuous_indices = [index for index in range(len(models)) if index not in listed_set]
    listed_rationals = [
        _rational_propagation_vector(
            model_data.k_rlu,
            tolerance=opts.commensurate_tolerance,
            max_period=phase_basis.listed_max_period,
        )
        for model_data in listed_models
    ]
    active_q_indices = _active_component_q_indices(models)
    # Scrambled Sobol and seeded listed-translation draws record their seed so samples rebuild bit for bit.
    seed = (
        int(opts.random_seed)
        if opts.random_seed is not None
        else int(np.random.SeedSequence().entropy) % 2**63
    )
    component_phase_coeffs = [
        tuple(float(value) for value in phase_basis.coefficients[index])
        for index in continuous_indices
    ]
    component_phase_coeff_array = np.asarray(component_phase_coeffs, dtype=float).reshape(
        len(component_phase_coeffs), n_dim
    )
    samples = _sample_phases(
        n_dim=n_dim,
        listed_rationals=listed_rationals,
        random_seed=seed,
        component_phase_coefficients=component_phase_coeff_array,
    )
    resolved_sampling = samples.sampling
    phase_sampling_seed = None if resolved_sampling == "grid" else seed
    phase_samples_turns = samples.continuous_turns
    listed_phases_turns = samples.listed_turns
    sample_count = phase_samples_turns.shape[0]
    histogram_bins = automatic_histogram_bins(sample_count)

    calculation_parameters = _distribution_calculation_parameters(
        opts,
        radius,
        cells,
        sample_count=sample_count,
        phase_sampling=resolved_sampling,
        histogram_bins=histogram_bins,
    )
    calculation_parameters["modulated"] = _has_modulated_component(models)
    calculation_parameters["independent_q_indices"] = list(active_q_indices)
    calculation_parameters["phase_basis_rlu"] = phase_basis_rlu.tolist()
    calculation_parameters["listed_phase_q_rlu"] = [
        [float(value) for value in model_data.k_rlu] for model_data in listed_models
    ]
    if phase_basis.listed_max_period > opts.commensurate_max_period:
        calculation_parameters["listed_phase_max_period"] = phase_basis.listed_max_period
    calculation_parameters["resolved_phase_sampling"] = resolved_sampling
    calculation_parameters["phase_sampling_seed"] = phase_sampling_seed
    calculation_parameters["component_phase_coefficients"] = [
        list(coeff) for coeff in component_phase_coeffs
    ]

    # Distortion changes and contact-shell tie checks run before lattice sums.
    magnetic_atoms = _magnetic_atom_mask(models, len(structure.species))
    changes_by_site = [
        None
        if distortion is None
        else [
            _component_distortion_changes(entry, distortion, opts, magnetic_atoms)
            for entry in models
        ]
        for distortion in _each_unless_cancelled(distortions, should_cancel)
    ]
    contact_warnings_by_site = [
        _contact_shell_warnings(structure, models, position, opts, distortion)
        for (_label, position), distortion in _each_unless_cancelled(
            zip(muons, distortions, strict=True), should_cancel
        )
    ]
    positions = [position for _label, position in muons]
    # Exact complex harmonic coefficients B = C + i S for every component in one shared pass.
    # Only listed components (evaluated strictly at lattice translations q.T) may take the
    # 2q ∈ Z^3 one-sum shortcut; continuously sampled harmonics (e.g. 12*(1/24) = 1/2) visit
    # quarter turns and need both C and S.
    listed_index_set = set(phase_basis.listed)
    all_coefficients = _commensurate_field_coefficients(
        structure,
        models,
        positions,
        opts,
        cells,
        radius,
        locfield,
        should_cancel,
        only_half_turn=[index in listed_index_set for index in range(len(models))],
    )

    # The demagnetizing field depends only on the bulk magnetisation, so it is
    # the same at every sampled phase point.
    applied = _as_vector(opts.applied_field, "applied_field")
    _stop_if_cancelled(should_cancel)
    demag = _demag_field(structure, models, opts, should_cancel)
    offset = applied + demag
    half_selection = _half_resolution_selection(samples)
    results: list[MagneticFieldDistributionResult] = []
    for index, (label, position) in enumerate(muons):
        _stop_if_cancelled(should_cancel)
        site_changes = changes_by_site[index]
        term_coeffs: dict[str, list[np.ndarray]] = {"dipolar": [], "lorentz": [], "contact": []}
        for model_index, (dip_c, lor_c, con_c) in enumerate(all_coefficients):
            dip = dip_c[index]
            lor = lor_c[index]
            con = con_c[index]
            if site_changes is not None:
                dip = dip + site_changes[model_index][0]
                con = con + site_changes[model_index][1]
            term_coeffs["dipolar"].append(dip)
            term_coeffs["lorentz"].append(lor)
            term_coeffs["contact"].append(con)

        def _pack_harmonics(
            coeffs_by_model: Sequence[np.ndarray], *, base_offset: tuple[float, float, float]
        ) -> FieldHarmonicDecomposition:
            cont_c = (
                np.array([coeffs_by_model[i].real for i in continuous_indices], dtype=float)
                if continuous_indices
                else np.zeros((0, 3), dtype=float)
            )
            cont_s = (
                np.array([coeffs_by_model[i].imag for i in continuous_indices], dtype=float)
                if continuous_indices
                else np.zeros((0, 3), dtype=float)
            )
            list_c = (
                np.array([coeffs_by_model[i].real for i in phase_basis.listed], dtype=float)
                if phase_basis.listed
                else np.zeros((0, 3), dtype=float)
            )
            list_s = (
                np.array([coeffs_by_model[i].imag for i in phase_basis.listed], dtype=float)
                if phase_basis.listed
                else np.zeros((0, 3), dtype=float)
            )
            return FieldHarmonicDecomposition(
                offset_T=base_offset,
                continuous_cos_T=cont_c,
                continuous_sin_T=cont_s,
                listed_cos_T=list_c,
                listed_sin_T=list_s,
            )

        term_fields = {
            name: _evaluate_harmonic_fields(
                _pack_harmonics(coeffs, base_offset=(0.0, 0.0, 0.0)),
                phase_samples_turns,
                component_phase_coeff_array,
                listed_phases_turns,
            )
            for name, coeffs in term_coeffs.items()
        }
        total_model_coeffs = [
            term_coeffs["dipolar"][i] + term_coeffs["lorentz"][i] + term_coeffs["contact"][i]
            for i in range(len(models))
        ]
        harmonics = _pack_harmonics(total_model_coeffs, base_offset=_tuple3(offset))
        fields = _evaluate_harmonic_fields(
            harmonics,
            phase_samples_turns,
            component_phase_coeff_array,
            listed_phases_turns,
        )
        magnitudes = np.linalg.norm(fields, axis=1)
        terms = {name: _sampled_term_statistics(values) for name, values in term_fields.items()}
        terms["demag"] = _constant_term_statistics(demag)
        terms["applied"] = _constant_term_statistics(applied)
        centres, counts = field_magnitude_histogram(magnitudes, bins=histogram_bins)
        convergence = _distribution_convergence_checks(
            magnitudes,
            counts,
            half_sample_magnitudes=(
                magnitudes[half_selection] if half_selection is not None else None
            ),
            exact_sets=(
                samples.listed_set_count
                if resolved_sampling == "grid" and n_dim == 0 and phase_basis.listed
                else None
            ),
        )
        results.append(
            MagneticFieldDistributionResult(
                site_label=label,
                muon_position=_tuple3(position),
                fields_T=fields,
                histogram_centres_T=centres,
                histogram_counts=counts,
                calculation_parameters=_with_contact_warnings(
                    {
                        **calculation_parameters,
                        "distortion_corrected": site_changes is not None,
                    },
                    contact_warnings_by_site[index],
                ),
                convergence=convergence,
                terms={name: terms[name] for name in DISTRIBUTION_FIELD_TERMS},
                total_rms_T=float(np.sqrt(np.mean(magnitudes**2))),
                applied_T=_tuple3(applied),
                demag_T=_tuple3(demag),
                dipolar_lorentz=_sampled_term_statistics(
                    term_fields["dipolar"] + term_fields["lorentz"]
                ),
                fields_T_harmonics=harmonics,
            )
        )
    if not opts.group_equivalent_sites:
        return tuple(results)
    grouped: list[MagneticFieldDistributionResult] = []
    pos_offset = 0
    for base_label, entries in by_site:
        site_raw = results[pos_offset : pos_offset + len(entries)]
        pos_offset += len(entries)
        if len(site_raw) > 1:
            grouped.extend(
                group_incommensurate_field_distributions(
                    site_raw,
                    base_label=base_label,
                    tolerance_T=float(opts.field_group_tolerance_T),
                    should_cancel=should_cancel,
                )
            )
        elif site_raw:
            grouped.append(replace(site_raw[0], site_label=base_label))
    return tuple(grouped)


def _sampled_term_statistics(fields: np.ndarray) -> FieldTermStatistics:
    return FieldTermStatistics(
        mean_T=_tuple3(np.mean(fields, axis=0)),
        rms_T=float(np.sqrt(np.mean(np.sum(fields**2, axis=1)))),
    )


def _constant_term_statistics(vector: np.ndarray) -> FieldTermStatistics:
    return FieldTermStatistics(mean_T=_tuple3(vector), rms_T=float(np.linalg.norm(vector)))


def _half_resolution_selection(samples: _PhaseSamples) -> np.ndarray | None:
    """Return which samples make up half the sample budget, or ``None`` when nothing halves.

    A scrambled Sobol sequence keeps its first half (a complete ``2^(m-1)`` digital net).
    Monte Carlo keeps every other sample. A grid keeps every other point along each continuous
    phase axis, with every listed phase set at each; a grid of listed phase sets alone already
    holds every set, so it has no half.
    """

    phases = samples.continuous_turns
    n_dim = phases.shape[1]
    total = phases.shape[0]
    if total < 2:
        return None
    if samples.sampling == "sobol":
        return np.arange(0, total // 2)
    if samples.sampling != "grid":
        if n_dim == 0 and samples.listed_turns.shape[1] == 0:
            return None
        return np.arange(0, total, 2)
    if n_dim == 0:
        return None
    sets = int(samples.listed_set_count)
    points = total // sets
    axis_count = int(round(points ** (1.0 / n_dim)))
    if axis_count < 2 or axis_count**n_dim != points or points * sets != total:
        return None
    kept = np.arange(points).reshape((axis_count,) * n_dim)[(slice(None, None, 2),) * n_dim]
    return (kept.reshape(-1, 1) * sets + np.arange(sets)[np.newaxis, :]).reshape(-1)


def _distribution_convergence_checks(
    magnitudes: np.ndarray,
    counts: np.ndarray,
    *,
    half_sample_magnitudes: np.ndarray | None,
    exact_sets: int | None = None,
) -> tuple[DistributionConvergenceCheck, ...]:
    """Check a p(|B|) distribution against half the samples and its bin filling.

    ``exact_sets`` is the number of phase sets of a distribution that takes each of
    them once, which no further samples change: its histogram check passes and says
    it is exact.
    """

    checks: list[DistributionConvergenceCheck] = []
    tolerance_percent = 100.0 * CONVERGENCE_TOLERANCE
    if half_sample_magnitudes is not None:
        distance = _cdf_distance(magnitudes, half_sample_magnitudes)
        converged = distance <= CONVERGENCE_TOLERANCE
        checks.append(
            DistributionConvergenceCheck(
                setting="phase_sample_count",
                label="Distribution samples",
                converged=converged,
                metric=distance,
                message=(
                    f"Halving the samples to {int(half_sample_magnitudes.size)} shifts the |B| distribution "
                    f"by {100.0 * distance:.2g}%"
                    + ("." if converged else f" (more than {tolerance_percent:g}%).")
                ),
            )
        )
    occupied = int(np.count_nonzero(counts))
    per_bin = float(np.asarray(magnitudes).size) / float(max(occupied, 1))
    if exact_sets is not None:
        checks.append(
            DistributionConvergenceCheck(
                setting="histogram_bins",
                label="Histogram bins",
                converged=True,
                metric=per_bin,
                message=f"Exact: every one of the {exact_sets} sets of phases is a sample.",
            )
        )
        return tuple(checks)
    converged = per_bin >= MIN_SAMPLES_PER_OCCUPIED_BIN or occupied <= 1
    checks.append(
        DistributionConvergenceCheck(
            setting="histogram_bins",
            label="Histogram bins",
            converged=converged,
            metric=per_bin,
            message=(
                f"{per_bin:.0f} samples per occupied histogram bin"
                + ("." if converged else f" (fewer than {MIN_SAMPLES_PER_OCCUPIED_BIN:g}).")
            ),
        )
    )
    return tuple(checks)


def _cdf_distance(reference: np.ndarray, other: np.ndarray) -> float:
    """Return the Kolmogorov-Smirnov distance between two samples of field magnitudes."""

    first = np.sort(np.asarray(reference, dtype=float).ravel())
    second = np.sort(np.asarray(other, dtype=float).ravel())
    points = np.concatenate([first, second])
    first_cdf = np.searchsorted(first, points, side="right") / float(first.size)
    second_cdf = np.searchsorted(second, points, side="right") / float(second.size)
    return float(np.max(np.abs(first_cdf - second_cdf)))


@dataclass(frozen=True, slots=True)
class _PhaseBasis:
    """How each component of a distribution takes its phase at a sampled translation.

    ``basis_rlu`` holds the independent incommensurate wavevectors, each sampled as a continuous
    phase, and ``coefficients`` gives every component's phase as a combination of those. A
    component in ``listed`` has a period of at most ``max_period`` that is no whole multiple of
    the basis, so its phase is sampled exactly, at the phases ``q . T`` its translations take,
    independently of the continuous ones; its coefficients are zero. A ``q = 0`` component has
    zero coefficients and no phase.
    """

    basis_rlu: np.ndarray
    coefficients: list[tuple[float, ...]]
    listed: tuple[int, ...]
    listed_max_period: int = MAX_LISTED_TRANSLATION_PERIOD


def _active_phase_basis_and_coefficients(
    models: Sequence[object],
    *,
    tolerance: float,
    max_period: int,
) -> _PhaseBasis:
    """Build the independent physical phase basis used to combine lookup tables.

    A short-period component that is a whole multiple of the basis, such as a 1/12 harmonic
    of a 1/24 helix, keeps that multiple of the phase, as its translations do. When a
    half-turn harmonic (``2 q`` integral, such as ``1/2 = 12 * (1/24)``) is locked to a
    rational basis vector, sweeping a continuous phase would visit unphysical quarter-turn
    phases, so those locked rational axes and the components spanning them move into exact
    discrete translation sampling (:attr:`_PhaseBasis.listed`). Any other ``q != 0``
    component of period up to ``max_period`` is listed. Vectors differing by a reciprocal
    lattice vector share a phase; a vector equivalent to the negative of a basis vector
    takes the opposite phase, including q and 1 - q.
    """

    q_vectors: list[np.ndarray] = []
    for model_data in models:
        q_rlu = np.asarray(model_data.k_rlu, dtype=float).reshape(3)
        if is_commensurate_propagation_vector(q_rlu, tolerance=tolerance, max_period=max_period):
            continue
        if _rank_increases(q_vectors, q_rlu, tolerance=tolerance):
            q_vectors.append(q_rlu)

    basis = np.asarray(q_vectors, dtype=float).reshape(len(q_vectors), 3)
    coeffs: list[tuple[float, ...]] = []
    listed: list[int] = []
    for index, model_data in enumerate(models):
        q_rlu = np.asarray(model_data.k_rlu, dtype=float).reshape(3)
        zero = tuple(0.0 for _ in range(basis.shape[0]))
        if _is_uniform_wavevector(q_rlu):
            coeffs.append(zero)
            continue
        commensurate = is_commensurate_propagation_vector(
            q_rlu, tolerance=tolerance, max_period=max_period
        )
        solved = (
            np.linalg.lstsq(basis.T, q_rlu, rcond=None)[0]
            if basis.shape[0]
            else np.zeros(0, dtype=float)
        )
        in_span = basis.shape[0] > 0 and np.allclose(
            solved @ basis, q_rlu, atol=max(float(tolerance), 1e-10), rtol=0.0
        )
        if commensurate:
            if in_span and np.allclose(solved, np.rint(solved), atol=1e-9, rtol=0.0):
                coeffs.append(tuple(float(value) for value in np.rint(solved)))
            else:
                coeffs.append(zero)
                listed.append(index)
            continue
        if not in_span:
            raise MagneticFieldError(
                "could not express component q vector in the sampled phase basis"
            )
        coeffs.append(tuple(float(value) for value in solved))

    listed_max_period = int(max_period)
    if basis.shape[0] > 0:
        listed_set = set(listed)
        locked_axes: set[int] = set()
        for index, model_data in enumerate(models):
            if index in listed_set:
                continue
            q_rlu = np.asarray(model_data.k_rlu, dtype=float).reshape(3)
            if _is_uniform_wavevector(q_rlu) or not _is_uniform_wavevector(2.0 * q_rlu):
                continue
            for axis, value in enumerate(coeffs[index]):
                if abs(float(value)) > 1e-9:
                    locked_axes.add(axis)
        if locked_axes:
            locked_limit = max(int(max_period), _MAX_RATIONAL_LOCKED_PERIOD)
            move_components: list[int] = []
            needed_period = int(max_period)
            can_lock = True
            for axis in locked_axes:
                rat = _rational_propagation_vector(
                    basis[axis], tolerance=tolerance, max_period=locked_limit
                )
                if rat is None:
                    can_lock = False
                    break
                needed_period = max(needed_period, int(math.lcm(*(int(d) for d in rat[1]))))
            if can_lock:
                for index, model_data in enumerate(models):
                    if index in listed_set:
                        continue
                    row = coeffs[index]
                    if not any(abs(float(row[axis])) > 1e-9 for axis in locked_axes):
                        continue
                    if any(
                        abs(float(row[axis])) > 1e-9
                        for axis in range(basis.shape[0])
                        if axis not in locked_axes
                    ):
                        can_lock = False
                        break
                    rat = _rational_propagation_vector(
                        np.asarray(model_data.k_rlu, dtype=float).reshape(3),
                        tolerance=tolerance,
                        max_period=locked_limit,
                    )
                    if rat is None:
                        can_lock = False
                        break
                    needed_period = max(needed_period, int(math.lcm(*(int(d) for d in rat[1]))))
                    move_components.append(index)
            if can_lock and move_components:
                keep_axes = [axis for axis in range(basis.shape[0]) if axis not in locked_axes]
                basis = basis[keep_axes] if keep_axes else np.zeros((0, 3), dtype=float)
                move_set = set(move_components)
                listed = sorted(listed_set | move_set)
                listed_set = set(listed)
                zero_kept = tuple(0.0 for _ in keep_axes)
                coeffs = [
                    zero_kept
                    if index in listed_set
                    else tuple(float(row[axis]) for axis in keep_axes)
                    for index, row in enumerate(coeffs)
                ]
                listed_max_period = needed_period

    return _PhaseBasis(
        basis_rlu=basis,
        coefficients=coeffs,
        listed=tuple(listed),
        listed_max_period=listed_max_period,
    )


def _reciprocal_phase_representatives(
    q_vectors: Sequence[np.ndarray], *, tolerance: float, max_period: int
) -> list[np.ndarray]:
    """Align signed reciprocal aliases without breaking their existing harmonic relationships.

    muLFC's lookup row origin depends on q . mu. Matching signed representatives align
    those origins as well as phase coefficients. Atom-resolved amplitudes keep their
    original phases. A group's representative favours an integer combination of the
    existing phase basis, so q, 1 - 2q, 2q keeps coefficients 1, -2, 2 in either pair order.
    """

    representatives: list[np.ndarray] = []
    basis: list[np.ndarray] = []
    for candidate in q_vectors:
        representative = np.asarray(candidate, dtype=float)
        matched = False
        for previous in representatives:
            sign = _reciprocal_phase_sign(candidate, previous, tolerance=tolerance)
            if sign is not None:
                representative = sign * previous
                matched = True
                break
        if not matched and basis:
            best_norm = float("inf")
            for peer in q_vectors:
                sign = _reciprocal_phase_sign(candidate, peer, tolerance=tolerance)
                if sign is None:
                    continue
                proposed = sign * np.asarray(peer, dtype=float)
                solved = np.linalg.lstsq(np.asarray(basis).T, proposed, rcond=None)[0]
                rounded = np.rint(solved)
                if np.allclose(solved, rounded, atol=1e-9, rtol=0.0) and np.allclose(
                    rounded @ np.asarray(basis), proposed, atol=float(tolerance), rtol=0.0
                ):
                    norm = float(np.linalg.norm(rounded))
                    if norm < best_norm:
                        representative = proposed
                        best_norm = norm
        representatives.append(representative)
        if not is_commensurate_propagation_vector(
            representative, tolerance=tolerance, max_period=max_period
        ) and _rank_increases(basis, representative, tolerance=tolerance):
            basis.append(representative)
    return representatives


def _reciprocal_phase_sign(
    candidate: np.ndarray, reference: np.ndarray, *, tolerance: float
) -> float | None:
    """Return the shared phase's sign when candidate = ±reference + G."""

    for sign in (1.0, -1.0):
        difference = candidate - sign * reference
        if np.allclose(difference, np.rint(difference), atol=float(tolerance), rtol=0.0):
            return sign
    return None


def _rank_increases(
    existing: Sequence[np.ndarray], candidate: np.ndarray, *, tolerance: float
) -> bool:
    candidate = np.asarray(candidate, dtype=float).reshape(3)
    if float(np.linalg.norm(candidate)) <= float(tolerance):
        return False
    if not existing:
        return True
    before = np.linalg.matrix_rank(np.asarray(existing, dtype=float), tol=float(tolerance))
    after = np.linalg.matrix_rank(
        np.vstack([np.asarray(existing, dtype=float), candidate]), tol=float(tolerance)
    )
    return int(after) > int(before)


def _active_component_q_indices(
    models: Sequence[object], *, tolerance: float = 1e-12
) -> tuple[int, ...]:
    active: set[int] = set()
    for model_data in models:
        for q_coeff in getattr(model_data, "q_coeffs", ()) or ():
            coeff = np.asarray(q_coeff, dtype=float)
            if coeff.shape != (3,):
                continue
            active.update(int(index) for index in np.where(np.abs(coeff) > float(tolerance))[0])
    return tuple(sorted(active))


@dataclass(frozen=True, slots=True)
class _PhaseSamples:
    """The phases a distribution is evaluated at, one row per sample.

    ``continuous_turns`` holds the phase of each independent incommensurate wavevector and
    ``listed_turns`` the exact phase ``q . T`` of each listed component (:class:`_PhaseBasis`).
    A grid pairs every continuous point with each of its ``listed_set_count`` listed phase
    sets, so the two are sampled independently and every set equally often.
    """

    continuous_turns: np.ndarray
    listed_turns: np.ndarray
    sampling: str
    listed_set_count: int


def _even_axis_count(value: int) -> int:
    """Round ``value >= 2`` down to an even integer so grid halving stays exact."""

    count = max(1, int(value))
    return count - (count % 2) if count > 2 else count


def _grid_resolves_harmonics(
    axis_count: int, component_phase_coefficients: np.ndarray | None
) -> bool:
    """Return whether a uniform grid of ``axis_count`` per axis resolves every harmonic cleanly.

    A harmonic with phase multiplier ``m`` along an axis needs at least
    :data:`_MIN_GRID_STEPS_PER_HARMONIC_CYCLE` steps per cycle on the full grid
    (at least 8 per cycle on the half-resolution grid), avoiding aliasing such
    as a ``512*q1`` component landing on integer turns at every point of a
    ``512 x 512`` grid.
    """

    if component_phase_coefficients is None or component_phase_coefficients.size == 0:
        return True
    max_multiplier = float(np.max(np.abs(component_phase_coefficients)))
    if max_multiplier <= 1e-12:
        return True
    return float(axis_count) >= _MIN_GRID_STEPS_PER_HARMONIC_CYCLE * max_multiplier


def _sample_phases(
    *,
    n_dim: int,
    listed_rationals: Sequence[tuple[np.ndarray, np.ndarray]],
    random_seed: int,
    component_phase_coefficients: np.ndarray | None = None,
) -> _PhaseSamples:
    """Choose deterministic dimension-matched phase samples and pair any listed phase sets.

    - 0D continuous without listed phases: 1 point (``grid``).
    - 0D continuous with listed phases: exact listed sets (``grid``) up to ``MAX_GRID_SAMPLES``,
      otherwise ``PHASE_SOBOL_SAMPLES`` seeded uniform lattice translations (``montecarlo``).
    - 1D continuous: ``2^15`` uniform grid (or largest even grid paired with listed sets within
      ``MAX_GRID_SAMPLES``; falls back to ``sobol`` when harmonics would alias on the grid or
      there are too many listed sets).
    - 2D continuous: ``512^2`` uniform grid (or largest even 2D grid paired with listed sets
      within ``MAX_GRID_SAMPLES``; falls back to ``sobol`` when harmonics would alias on the grid
      or there are too many listed sets).
    - >=3D continuous: ``2^18`` scrambled Sobol sequence (``sobol``), paired with seeded uniform
      lattice translations when listed components are present.
    """

    n_dim = int(n_dim)
    if not listed_rationals:
        if n_dim == 0:
            return _PhaseSamples(
                continuous_turns=np.zeros((1, 0), dtype=float),
                listed_turns=np.zeros((1, 0), dtype=float),
                sampling="grid",
                listed_set_count=1,
            )
        if n_dim == 1 and _grid_resolves_harmonics(
            PHASE_GRID_1D_SAMPLES, component_phase_coefficients
        ):
            phases = _phase_grid(PHASE_GRID_1D_SAMPLES, 1)
            return _PhaseSamples(
                continuous_turns=phases,
                listed_turns=np.zeros((phases.shape[0], 0), dtype=float),
                sampling="grid",
                listed_set_count=1,
            )
        if n_dim == 2 and _grid_resolves_harmonics(
            PHASE_GRID_2D_AXIS, component_phase_coefficients
        ):
            phases = _phase_grid(PHASE_GRID_2D_AXIS, 2)
            return _PhaseSamples(
                continuous_turns=phases,
                listed_turns=np.zeros((phases.shape[0], 0), dtype=float),
                sampling="grid",
                listed_set_count=1,
            )
        phases = _sobol_phases(random_seed, PHASE_SOBOL_SAMPLES, n_dim)
        return _PhaseSamples(
            continuous_turns=phases,
            listed_turns=np.zeros((phases.shape[0], 0), dtype=float),
            sampling="sobol",
            listed_set_count=1,
        )

    if n_dim == 0:
        sets = _listed_phase_sets(listed_rationals, limit=MAX_GRID_SAMPLES)
        if sets is not None:
            continuous, listed = _grid_with_listed_sets(np.zeros((1, 0), dtype=float), sets)
            return _PhaseSamples(
                continuous_turns=continuous,
                listed_turns=listed,
                sampling="grid",
                listed_set_count=len(sets),
            )
        continuous, listed = _monte_carlo_phase_samples(
            random_seed, PHASE_SOBOL_SAMPLES, 0, listed_rationals
        )
        return _PhaseSamples(
            continuous_turns=continuous,
            listed_turns=listed,
            sampling="montecarlo",
            listed_set_count=1,
        )

    if n_dim in (1, 2):
        max_sets = MAX_GRID_SAMPLES // (2**n_dim)
        sets = _listed_phase_sets(listed_rationals, limit=max_sets)
        if sets is not None:
            if n_dim == 1:
                axis_count = _even_axis_count(
                    min(PHASE_GRID_1D_SAMPLES, MAX_GRID_SAMPLES // len(sets))
                )
            else:
                axis_count = _even_axis_count(
                    min(PHASE_GRID_2D_AXIS, math.isqrt(MAX_GRID_SAMPLES // len(sets)))
                )
            if _grid_resolves_harmonics(axis_count, component_phase_coefficients):
                continuous, listed = _grid_with_listed_sets(_phase_grid(axis_count, n_dim), sets)
                return _PhaseSamples(
                    continuous_turns=continuous,
                    listed_turns=listed,
                    sampling="grid",
                    listed_set_count=len(sets),
                )

    continuous, listed = _sobol_phase_samples(
        random_seed, PHASE_SOBOL_SAMPLES, n_dim, listed_rationals
    )
    return _PhaseSamples(
        continuous_turns=continuous,
        listed_turns=listed,
        sampling="sobol",
        listed_set_count=1,
    )


def _listed_phase_sets(
    rationals: Sequence[tuple[np.ndarray, np.ndarray]], *, limit: int
) -> np.ndarray | None:
    """Return every distinct set of phases ``q . T`` of ``rationals`` in turns, or ``None`` above ``limit``."""

    translations = _distinct_phase_translations(rationals, limit=limit)
    if translations is None:
        return None
    return np.array(
        [
            [
                numerator / denominator
                for numerator, denominator in (
                    _phase_numerator(numerators, denominators, translation)
                    for numerators, denominators in rationals
                )
            ]
            for translation in translations
        ],
        dtype=float,
    ).reshape(len(translations), len(rationals))


def _grid_with_listed_sets(
    continuous: np.ndarray, sets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pair every continuous grid point with every listed phase set, the sets varying fastest."""

    return (
        np.repeat(continuous, sets.shape[0], axis=0),
        np.tile(sets, (continuous.shape[0], 1)),
    )


def _seeded_listed_phases(
    seed: int,
    sample_count: int,
    rationals: Sequence[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Draw uniform lattice translations for ``rationals`` from stream ``(seed, 1)``."""

    if not rationals:
        return np.zeros((sample_count, 0), dtype=float)
    periods = [
        math.lcm(*(int(denominators[axis]) for _numerators, denominators in rationals))
        for axis in range(3)
    ]
    rng = np.random.default_rng((int(seed), 1))
    translations = rng.integers(0, periods, size=(sample_count, 3), dtype=np.int64)
    columns = []
    for numerators, denominators in rationals:
        common = math.lcm(*(int(value) for value in denominators))
        weights = np.array(
            [int(numerators[axis]) * (common // int(denominators[axis])) for axis in range(3)],
            dtype=np.int64,
        )
        columns.append(np.mod(translations @ weights, common) / float(common))
    return np.stack(columns, axis=1)


def _sobol_phases(seed: int, sample_count: int, n_dim: int) -> np.ndarray:
    """Return ``sample_count`` deterministic scrambled Sobol points in ``[0, 1)^n_dim``."""

    count = int(sample_count)
    if count <= 0:
        raise MagneticFieldError("phase_sample_count must be positive")
    if n_dim == 0:
        return np.zeros((count, 0), dtype=float)
    # scipy.stats is slow to import, and startup loads this module.
    from scipy.stats import qmc

    sampler = qmc.Sobol(d=int(n_dim), scramble=True, rng=int(seed))
    if (count & (count - 1)) == 0:
        return sampler.random_base2(m=count.bit_length() - 1)
    return sampler.random(n=count)


def _sobol_phase_samples(
    seed: int,
    sample_count: int,
    n_dim: int,
    rationals: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return scrambled Sobol continuous phases paired with seeded listed translations."""

    continuous = _sobol_phases(seed, sample_count, n_dim)
    listed = _seeded_listed_phases(seed, sample_count, rationals)
    return continuous, listed


def _monte_carlo_phase_samples(
    seed: int,
    sample_count: int,
    n_dim: int,
    rationals: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Draw pseudo-random continuous phases and uniform lattice translations for listed ones."""

    continuous = (
        _monte_carlo_phases(seed, sample_count, n_dim)
        if n_dim
        else np.zeros((sample_count, 0), dtype=float)
    )
    listed = _seeded_listed_phases(seed, sample_count, rationals)
    return continuous, listed


def _phase_grid(axis_count: int, n_dim: int) -> np.ndarray:
    """Return a uniform grid of ``axis_count`` phases, in turns, along each of ``n_dim`` axes."""

    axis_values = np.arange(axis_count, dtype=float) / float(axis_count)
    meshes = np.meshgrid(*([axis_values] * n_dim), indexing="ij")
    return np.stack([mesh.ravel() for mesh in meshes], axis=1)


def _monte_carlo_phases(seed: int | None, sample_count: int, n_dim: int) -> np.ndarray:
    count = int(sample_count)
    if count <= 0:
        raise MagneticFieldError("phase_sample_count must be positive")
    rng = np.random.default_rng(seed=seed)
    return rng.random((count, n_dim), dtype=float)


def field_magnitude_histogram(
    magnitudes: np.ndarray, *, bins: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the bin centres and counts of ``bins`` bins over the field magnitudes.

    The bins span the samples; when they all lie within about 1e-6 of their
    centre (a single field value), the bins span a window that wide around it,
    so the histogram is a narrow spike. Raises :class:`MagneticFieldError` for
    a non-positive bin count, no samples or a non-finite magnitude.
    """

    bins = int(bins)
    if bins < 1:
        raise MagneticFieldError("histogram_bins must be positive")
    values = np.asarray(magnitudes, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size != values.size:
        raise MagneticFieldError("field distribution contains non-finite magnitudes")
    if finite.size == 0:
        raise MagneticFieldError("field distribution contains no samples")

    data_min = float(np.min(finite))
    data_max = float(np.max(finite))
    centre = 0.5 * (data_min + data_max)
    span = data_max - data_min
    min_span = max(abs(centre) * 1e-6, 1e-9)
    hist_range = None
    if span < min_span:
        half_span = 0.5 * min_span
        low = centre - half_span
        high = centre + half_span
        if data_min >= 0.0:
            low = max(0.0, low)
            if high <= low:
                high = low + min_span
        hist_range = (low, high)

    try:
        counts, edges = np.histogram(finite, bins=bins, range=hist_range)
    except ValueError as exc:
        if "Too many bins" not in str(exc):
            raise
        half_span = 0.5 * max(abs(centre) * 1e-6, 1e-9)
        low = max(0.0, centre - half_span) if data_min >= 0.0 else centre - half_span
        high = max(low + 2.0 * half_span, centre + half_span)
        counts, edges = np.histogram(finite, bins=bins, range=(low, high))
    centres = edges[:-1] + 0.5 * np.diff(edges)
    return centres, counts


def _contact_calculation_parameters(
    options: MagneticFieldOptions,
    radius: float,
    cells: tuple[int, int, int],
) -> dict[str, object]:
    return {
        "radius_ang": float(radius),
        "cells": list(cells),
        "contact_coupling": (
            None if options.contact_coupling is None else float(options.contact_coupling)
        ),
        "nnn": int(options.nnn),
        "rcont": float(options.rcont),
    }


def _distribution_calculation_parameters(
    options: MagneticFieldOptions,
    radius: float,
    cells: tuple[int, int, int],
    *,
    sample_count: int,
    phase_sampling: str,
    histogram_bins: int,
) -> dict[str, object]:
    return {
        "radius_ang": float(radius),
        "cells": list(cells),
        "include_lorentz": bool(options.include_lorentz),
        "demag_shape": options.demag_shape,
        "plate_normal_axis": options.plate_normal_axis,
        "demag_sample": (
            None if options.demag_sample is None else options.demag_sample.summary_json()
        ),
        "measured_magnetization": _optional_list(
            _measured_magnetization_vector(options.measured_magnetization)
        ),
        "nnn": int(options.nnn),
        "rcont": float(options.rcont),
        "contact_coupling": (
            None if options.contact_coupling is None else float(options.contact_coupling)
        ),
        "applied_field": list(options.applied_field),
        "find_equivalent_sites": bool(options.find_equivalent_sites),
        "equivalent_tolerance": float(options.equivalent_tolerance),
        "commensurate_tolerance": float(options.commensurate_tolerance),
        "commensurate_max_period": int(options.commensurate_max_period),
        "phase_sample_count": int(sample_count),
        "phase_sampling": str(phase_sampling),
        "histogram_bins": int(histogram_bins),
    }


def _load_muesr_engines():
    try:
        with muesr_imports():
            from muesr.engines import find_largest_sphere, locfield
            from muesr.engines.clfc import dipten
    except ImportError:
        try:
            with muesr_imports():
                from muesr.engines.clfc import dipten, find_largest_sphere, locfield
        except ImportError as exc:
            raise MagneticFieldDependencyError(
                "muesr is required for periodic magnetic field calculations. "
                "Install muesr and muLFC to enable this workflow."
            ) from exc
    return locfield, find_largest_sphere, dipten


def _muesr_fourier_components(model_data: MuesrModelData, supercell: Sequence[int]) -> np.ndarray:
    """Return muesr Fourier components that measure the order from the muon's own cell.

    muesr places each muon in cell ``floor(supercell / 2)`` of its supercell but
    takes the Fourier phases ``k . R`` from the supercell origin, so its moments
    are those of MuFinder's convention translated by that cell. Multiplying every
    component by ``exp(2 pi i k . floor(supercell / 2))`` undoes the translation:
    the field at a muon site is the field at that site, whatever the supercell
    size. The phase goes into the components rather than ``mm.phi``, which keeps
    muLFC on its fully tested zero-phase path and keeps each circular helix
    circular.
    """

    muon_cell = np.floor(np.asarray(supercell, dtype=float) / 2.0)
    turns = float(np.dot(np.asarray(model_data.k_rlu, dtype=float), muon_cell))
    return np.asarray(model_data.fc, dtype=complex) * np.exp(2j * np.pi * turns)


def _build_muesr_sample(structure: Structure, muon_positions_frac: Sequence[Sequence[float]]):
    try:
        with muesr_imports():
            from muesr.core.atoms import Atoms as MuesrAtoms
            from muesr.core.sample import Sample as MuesrSample
    except ImportError as exc:
        raise MagneticFieldDependencyError(
            "muesr is required for periodic magnetic field calculations."
        ) from exc
    atoms = MuesrAtoms(
        symbols=list(structure.species),
        scaled_positions=np.asarray(structure.fractional_positions, dtype=float),
        cell=np.asarray(structure.lattice_vectors, dtype=float),
        pbc=[True, True, True],
    )
    sample = MuesrSample()
    sample.cell = atoms
    for position in muon_positions_frac:
        sample.add_muon(_muon_home_cell_position(position))
    return sample


def _resolve_orbit_images(
    structure: Structure,
    position: Sequence[float],
    options: MagneticFieldOptions,
) -> tuple[tuple[tuple[float, float, float], np.ndarray, np.ndarray], ...]:
    legacy_set = float(options.equivalent_tolerance) != _DEFAULT_EQUIVALENT_TOLERANCE
    merge_set = float(options.orbit_merge_tolerance_ang) != ORBIT_MERGE_TOLERANCE_ANG
    if legacy_set and merge_set:
        raise MagneticFieldError(
            "specify orbit_merge_tolerance_ang or deprecated fractional equivalent_tolerance, "
            "not both"
        )
    if legacy_set:
        return _equivalent_muon_site_images_fractional(
            structure,
            position,
            tolerance=float(options.equivalent_tolerance),
        )
    return _equivalent_muon_site_images(
        structure,
        position,
        merge_tolerance_ang=float(options.orbit_merge_tolerance_ang),
    )


def _expanded_muon_positions_by_site_with_operations(
    structure: Structure,
    muon_sites: Sequence[MuonSite | Sequence[float]],
    options: MagneticFieldOptions,
) -> list[tuple[str, list[tuple[str, np.ndarray, tuple[np.ndarray, np.ndarray]]]]]:
    identity = (np.eye(3, dtype=float), np.zeros(3, dtype=float))
    by_site: list[tuple[str, list[tuple[str, np.ndarray, tuple[np.ndarray, np.ndarray]]]]] = []
    for index, site in enumerate(muon_sites, start=1):
        if isinstance(site, MuonSite):
            label = site.label or f"site {index}"
            raw_position = site.current_fractional_position()
        else:
            label = f"site {index}"
            raw_position = site
        position = (
            _mod1_position(raw_position)
            if options.find_equivalent_sites
            else _muon_home_cell_position(raw_position)
        )
        clearance_error = muon_site_clearance_error(structure, position, label=label)
        if clearance_error is not None:
            raise MagneticFieldError(clearance_error)
        if not options.find_equivalent_sites:
            by_site.append((label, [(label, position, identity)]))
            continue
        equivalents = _resolve_orbit_images(structure, position, options)
        entries = [
            (f"{label} equiv {equiv_index}", np.asarray(equiv, dtype=float), (rot, trans))
            for equiv_index, (equiv, rot, trans) in enumerate(equivalents, start=1)
        ]
        by_site.append((label, entries))
    if not by_site or not any(entries for _label, entries in by_site):
        raise MagneticFieldError("no muon positions provided")
    return by_site


def _expanded_muon_positions_by_site(
    structure: Structure,
    muon_sites: Sequence[MuonSite | Sequence[float]],
    options: MagneticFieldOptions,
) -> list[tuple[str, list[tuple[str, np.ndarray]]]]:
    return [
        (base_label, [(label, pos) for label, pos, _op in entries])
        for base_label, entries in _expanded_muon_positions_by_site_with_operations(
            structure, muon_sites, options
        )
    ]


def _expanded_muon_positions(
    structure: Structure,
    muon_sites: Sequence[MuonSite | Sequence[float]],
    options: MagneticFieldOptions,
) -> list[tuple[str, np.ndarray]]:
    return [
        entry
        for _base_label, entries in _expanded_muon_positions_by_site(structure, muon_sites, options)
        for entry in entries
    ]


def _resolve_sites_and_distortions(
    structure: Structure,
    muon_sites: Sequence[MuonSite | Sequence[float]],
    distorted_structures: Sequence[Structure | None] | None,
    options: MagneticFieldOptions,
) -> tuple[
    list[tuple[str, list[tuple[str, np.ndarray]]]],
    list[MuonDistortion | None],
]:
    """Expand muon sites and pair each with its distortion in one consistent pristine host frame.

    When a site carries a distorted structure whose saved coordinates lie in the
    raw drifted cell frame, :func:`map_muon_distortion` maps the representative
    into the pristine host frame first; equivalent-site expansion, base pristine
    lattice sums, contact-shell checks, and distortion transport then all use
    that same corrected pristine representative.
    """

    if distorted_structures is None:
        by_site = _expanded_muon_positions_by_site(structure, muon_sites, options)
        total = sum(len(entries) for _base_label, entries in by_site)
        return by_site, [None] * total
    if len(distorted_structures) != len(muon_sites):
        raise MagneticFieldError("distorted_structures must have one entry per muon site")
    if not muon_sites:
        raise MagneticFieldError("no muon positions provided")

    by_site: list[tuple[str, list[tuple[str, np.ndarray]]]] = []
    distortions: list[MuonDistortion | None] = []
    snap_tol = 1e-12 if options.find_equivalent_sites else MUON_FRACTIONAL_SNAP_TOLERANCE
    for index, (site, distorted) in enumerate(
        zip(muon_sites, distorted_structures, strict=True), start=1
    ):
        label = (site.label or f"site {index}") if isinstance(site, MuonSite) else f"site {index}"
        if distorted is None:
            effective_site: MuonSite | Sequence[float] = (
                site
                if isinstance(site, MuonSite) and site.label
                else MuonSite(
                    label=label,
                    initial_fractional_position=list(
                        site.current_fractional_position() if isinstance(site, MuonSite) else site
                    ),
                )
            )
            site_groups = _expanded_muon_positions_by_site_with_operations(
                structure, [effective_site], options
            )
            for base_label, entries in site_groups:
                by_site.append(
                    (base_label, [(entry_label, pos) for entry_label, pos, _ in entries])
                )
                distortions.extend([None] * len(entries))
            continue

        representative = site.current_fractional_position() if isinstance(site, MuonSite) else site
        distortion = map_muon_distortion(
            structure,
            distorted,
            representative,
            snap_tolerance=snap_tol,
            error=MagneticFieldError,
        )
        corrected_site = MuonSite(
            label=label,
            initial_fractional_position=list(distortion.muon_fractional),
        )
        site_groups = _expanded_muon_positions_by_site_with_operations(
            structure, [corrected_site], options
        )
        for base_label, entries in site_groups:
            by_site.append((base_label, [(entry_label, pos) for entry_label, pos, _ in entries]))
            distortions.extend(
                equivalent_site_distortion(
                    structure,
                    distortion,
                    position,
                    tolerance=float(options.equivalent_tolerance),
                    operation=operation,
                    error=MagneticFieldError,
                )
                for _entry_label, position, operation in entries
            )
    return by_site, distortions


def _site_distortions(
    structure: Structure,
    muon_sites: Sequence[MuonSite | Sequence[float]],
    distorted_structures: Sequence[Structure | None] | None,
    options: MagneticFieldOptions,
) -> list[MuonDistortion | None]:
    """Return one distortion pairing (or ``None``) per expanded muon position."""

    _by_site, distortions = _resolve_sites_and_distortions(
        structure, muon_sites, distorted_structures, options
    )
    return distortions


def _resolve_magnetic_ion_indices(
    structure: Structure,
    *,
    magnetic_ion_indices: Sequence[int] | None,
    magnetic_ion_selector: AtomSelector | None,
) -> tuple[int, ...]:
    if magnetic_ion_indices is not None and magnetic_ion_selector is not None:
        raise MagneticFieldError(
            "provide either magnetic_ion_indices or magnetic_ion_selector, not both"
        )
    atom_count = len(structure.species)
    if magnetic_ion_selector is not None:
        indices = resolve_atom_selector(structure, magnetic_ion_selector)
    elif magnetic_ion_indices is not None:
        try:
            indices = tuple(sorted({int(index) for index in magnetic_ion_indices}))
        except (TypeError, ValueError) as exc:
            raise MagneticFieldError("magnetic ion indices must be integers") from exc
    else:
        indices = ()
    if not indices:
        raise MagneticFieldError(
            "choose at least one magnetic ion for the dipolar tensor calculation"
        )
    if any(index < 0 or index >= atom_count for index in indices):
        raise MagneticFieldError("magnetic ion selection contains an out-of-range atom index")
    return indices


def _unit_tensor_fourier_components(structure: Structure, indices: Sequence[int]) -> np.ndarray:
    fc = np.zeros((len(structure.species), 3), dtype=complex)
    fc[np.asarray(indices, dtype=int), 2] = 1.0 + 0.0j
    return fc


def _demag_field(
    structure: Structure,
    models: Sequence[MuesrModelData],
    options: MagneticFieldOptions,
    should_cancel: ShouldCancel | None = None,
) -> np.ndarray:
    """Return the demagnetizing field ``-mu0 N M_meas`` of the bulk magnetisation, in T.

    ``M_meas`` is ``options.measured_magnetization`` when it is set and the
    model's uniform moment otherwise.
    """

    measured = _measured_magnetization_field(structure, options.measured_magnetization)
    tensor = _demag_tensor(options, should_cancel)
    if tensor is None:
        return np.zeros(3, dtype=float)
    bulk = measured if measured is not None else _bulk_magnetization_field(structure, models)
    return -(tensor @ bulk)


def _measured_magnetization_field(
    structure: Structure, magnetization: Sequence[float] | None
) -> np.ndarray | None:
    """Return ``mu0 M`` in T for a measured magnetisation in mu_B per formula unit.

    The formula unit is the reduced formula of the structure's non-muon atoms,
    so a supercell gives the same field as its primitive cell.
    """

    moment = _measured_magnetization_vector(magnetization)
    if moment is None:
        return None
    _formula, formula_units = reduced_formula(structure.species)
    if formula_units <= 0:
        raise MagneticFieldError(
            "measured_magnetization needs a structure with at least one non-muon atom"
        )
    volume = abs(float(np.linalg.det(np.asarray(structure.lattice_vectors, dtype=float))))
    return MAGNETIZATION_FIELD_T_PER_MUB_PER_ANGSTROM_MINUS3 * moment * formula_units / volume


def _measured_magnetization_vector(magnetization: object) -> np.ndarray | None:
    """Return a validated measured magnetisation in mu_B per formula unit, or None."""

    if magnetization is None:
        return None
    try:
        moment = np.asarray(magnetization, dtype=float)
    except (TypeError, ValueError) as exc:
        raise MagneticFieldError(
            "measured_magnetization must be three numbers in mu_B per formula unit"
        ) from exc
    if moment.shape != (3,):
        raise MagneticFieldError(
            "measured_magnetization must be a three-vector in mu_B per formula unit"
        )
    if not np.all(np.isfinite(moment)):
        raise MagneticFieldError("measured_magnetization must be finite")
    return moment


def _optional_list(values: np.ndarray | None) -> list[float] | None:
    return None if values is None else [float(value) for value in values]


def _bulk_magnetization_field(structure: Structure, models: Sequence[MuesrModelData]) -> np.ndarray:
    """Return ``mu0 M`` in T for the moment per cell of the uniform part of the order.

    Only Fourier components whose wavevector is a reciprocal lattice vector give
    every cell the same moment; every other component averages to zero over the
    sample, so an antiferromagnet or a helix has no bulk magnetisation.
    """

    moment = np.zeros(3, dtype=float)
    for model_data in models:
        if _is_uniform_wavevector(model_data.k_rlu):
            moment += np.sum(np.asarray(model_data.fc, dtype=complex), axis=0).real
    volume = abs(float(np.linalg.det(np.asarray(structure.lattice_vectors, dtype=float))))
    return MAGNETIZATION_FIELD_T_PER_MUB_PER_ANGSTROM_MINUS3 * moment / volume


_PLATE_NORMAL_AXES = frozenset({"a", "b", "c", "x", "y", "z"})


def _demag_tensor(
    options: MagneticFieldOptions, should_cancel: ShouldCancel | None = None
) -> np.ndarray | None:
    if options.demag_sample is not None:
        try:
            return demagnetizing_tensor(options.demag_sample, should_cancel=should_cancel)
        except DemagnetizationCancelled:
            raise MagneticFieldCancelled from None
    shape = options.demag_shape.strip().lower()
    if shape in {"", "none"}:
        return None
    if shape == "sphere":
        return principal_demagnetizing_tensor(DemagnetizingSample(shape="sphere"))
    if shape in {"infinite_plate", "plate", "infinite plate"}:
        # An axis other than a, b, c, x, y or z falls back to c rather than raising.
        axis = options.plate_normal_axis.lower()
        return principal_demagnetizing_tensor(
            DemagnetizingSample(
                shape="infinite_plate",
                plate_normal_axis=axis if axis in _PLATE_NORMAL_AXES else "c",
            )
        )
    raise MagneticFieldError(f"unknown demagnetising shape '{options.demag_shape}'")


def _field_vector(local_field: object, primary: str, fallback: str) -> np.ndarray:
    value = getattr(local_field, primary, None)
    if value is None:
        value = getattr(local_field, fallback, None)
    if value is None:
        return np.zeros(3, dtype=float)
    arr = np.asarray(value, dtype=float)
    if arr.shape == (3,):
        return arr.astype(float, copy=False)
    if arr.shape == (1, 3):
        return arr[0].astype(float, copy=False)
    raise MagneticFieldError(f"muesr returned unexpected field shape {arr.shape}")


def _muon_home_cell_position(position: Sequence[float]) -> np.ndarray:
    """Return a muon's fractional position folded into the home cell, faces snapped to 0."""

    return np.asarray(
        wrap_fractional(
            _as_vector(position, "muon position"), snap_tolerance=MUON_FRACTIONAL_SNAP_TOLERANCE
        )
    )


def _as_vector(values: Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.shape != (3,):
        raise MagneticFieldError(f"{name} must be a three-vector")
    return arr


def _tuple3(values: Sequence[float]) -> tuple[float, float, float]:
    arr = _as_vector(values, "vector")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _tensor3x3(
    values: Sequence[Sequence[float]],
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]:
    arr = np.asarray(values, dtype=float)
    if arr.shape != (3, 3):
        raise MagneticFieldError(f"muesr returned unexpected dipolar tensor shape {arr.shape}")
    return (
        (float(arr[0, 0]), float(arr[0, 1]), float(arr[0, 2])),
        (float(arr[1, 0]), float(arr[1, 1]), float(arr[1, 2])),
        (float(arr[2, 0]), float(arr[2, 1]), float(arr[2, 2])),
    )
